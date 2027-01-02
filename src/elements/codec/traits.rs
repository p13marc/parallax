//! The trait a video encoder implements to sit behind
//! [`EncoderElement`](super::EncoderElement).
//!
//! There is no decoder twin: video decoders are elements in their own right
//! (#160). An encoder is behind a trait because the wrapper has real work to
//! share — the output arena, each frame's metadata kept until its packet
//! comes out, runtime control — and the trait is shaped so that none of it
//! costs a copy: frames come in as borrowed views, and packets go out
//! through a [`PacketSink`] that *is* the arena (#376).
//!
//! ```rust,ignore
//! impl VideoEncoder for MyEncoder {
//!     fn codec(&self) -> VideoCodec { VideoCodec::H264 }
//!
//!     fn encode(&mut self, frame: VideoFrameRef<'_>, id: FrameId, out: &mut dyn PacketSink) -> Result<()> {
//!         // Zero or more packets, each naming the frame it encodes.
//!     }
//!
//!     fn flush(&mut self, out: &mut dyn PacketSink) -> Result<()> {
//!         // Whatever is still inside, at end of stream.
//!     }
//!
//!     fn reset(&mut self) {
//!         // A seek: drop whatever is still inside, and take frames again.
//!     }
//! }
//! ```

use super::common::{FrameId, PacketSink, VideoFrameRef};
use crate::error::{Error, Result};

/// Frame type hint for encoded frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FrameType {
    /// Unknown frame type.
    #[default]
    Unknown,
    /// Keyframe (I-frame) - can be decoded independently.
    Key,
    /// Inter-frame (P-frame) - predicted from previous frames.
    Inter,
    /// Bidirectional (B-frame) - predicted from both previous and future frames.
    BiPred,
}

/// Trait for video encoders.
///
/// A video encoder takes raw frames and produces encoded packets — into
/// pipeline memory, through the [`PacketSink`] it is handed, never as
/// vectors of its own for someone else to copy (#376).
///
/// Due to buffering (lookahead, B-frames) there is no 1:1 correspondence
/// between input frames and output packets:
///
/// - `encode()` may produce nothing (the encoder is buffering);
/// - one packet (the typical case);
/// - several (a lookahead emptying);
/// - and `flush()` at EOS drains what is left.
///
/// Which is why every packet says which frame it is ([`PacketOf::frame`](super::PacketOf::frame)):
/// the element numbered the frame on its way in, and puts that frame's
/// timestamps and metadata on the packet when it comes out.
///
/// # Example
///
/// ```rust,ignore
/// fn encode(&mut self, frame: VideoFrameRef<'_>, id: FrameId, out: &mut dyn PacketSink) -> Result<()> {
///     self.inner.send(frame, id.0)?;
///     while let Some(packet) = self.inner.receive()? {
///         let of = PacketOf { frame: FrameId(packet.user_data), keyframe: Some(packet.is_key) };
///         out.copy(&packet.data, of)?;
///     }
///     Ok(())
/// }
/// ```
pub trait VideoEncoder: Send {
    /// Which codec this encoder produces (#236).
    ///
    /// [`EncoderElement`](super::EncoderElement) is generic and has no other
    /// way to name what came out of it, so it cannot stamp an honest
    /// `Metadata.format` without this. Not part of the plugin ABI — adding it
    /// needs no `PARALLAX_ABI_VERSION` bump.
    fn codec(&self) -> crate::format::VideoCodec;

    /// Encode a video frame.
    ///
    /// The frame is a borrowed view, so a pipeline buffer is fed without
    /// copying; an encoder that needs the data beyond the call copies it
    /// into its own structures (they all do anyway). `id` is the frame's
    /// number, to be said back with the packets made of it.
    ///
    /// Whatever packets are ready — none, one, several, and not necessarily
    /// this frame's — go to `out`.
    fn encode(
        &mut self,
        frame: VideoFrameRef<'_>,
        id: FrameId,
        out: &mut dyn PacketSink,
    ) -> Result<()>;

    /// Flush any buffered frames at end-of-stream, into `out`.
    ///
    /// Must be called after all frames have been sent to drain the
    /// encoder's internal buffers.
    fn flush(&mut self, out: &mut dyn PacketSink) -> Result<()>;

    /// Forget the stream so far: called when the pipeline flushes (a seek).
    ///
    /// Every frame and every packet still held belongs to the position being
    /// left and must be dropped here: nothing drains the encoder first, and a
    /// packet that comes out later names a frame the element has forgotten.
    /// Afterwards the encoder takes frames again, also when it was drained
    /// before — a seek back from the end of the stream resets an encoder
    /// whose [`flush`](Self::flush) has run. [`AudioEncoder::reset`] is the
    /// same hook for audio.
    ///
    /// There is no default, so that an encoder with a lookahead cannot
    /// inherit one that does nothing (#832); an encoder that holds nothing
    /// has an empty body. The first frame after the reset is a keyframe
    /// either way: `EncoderElement` asks for one through
    /// [`force_keyframe`](Self::force_keyframe).
    ///
    /// [`AudioEncoder::reset`]: super::AudioEncoder::reset
    fn reset(&mut self);

    /// Get codec-specific header data (optional).
    ///
    /// For H.264: SPS/PPS NAL units
    /// For AV1: Sequence header OBU
    /// For VP9: Nothing (headers in-band)
    fn codec_data(&self) -> Option<Vec<u8>> {
        None
    }

    /// Check if encoder has buffered frames.
    fn has_pending(&self) -> bool {
        false
    }

    /// Whether this encoder reads planes through
    /// [`VideoFrameRef::plane`](super::common::VideoFrameRef::plane) rather
    /// than assuming packed bytes.
    ///
    /// Default `false`, and deliberately not a silent capability: an encoder
    /// that ignores the layout would encode a strided frame's row padding as
    /// picture data. [`EncoderElement`](super::EncoderElement) advertises
    /// `MemoryCaps::external_or_cpu()` only when this answers `true`, so a
    /// packed-only encoder simply never gets offered such a frame.
    fn accepts_strided_input(&self) -> bool {
        false
    }

    /// Force the next encoded frame to be a keyframe (IDR).
    ///
    /// Default: no-op, for encoders without keyframe control. Encoders that
    /// support it (H.264, hardware encoders) override this; the
    /// [`EncoderElement`](super::EncoderElement) wrapper calls it when a
    /// [`KeyframeHandle`](super::KeyframeHandle) request or an in-band
    /// [`KEYFRAME_REQUEST`](super::KEYFRAME_REQUEST) metadata flag arrives.
    fn force_keyframe(&mut self) {}

    /// Set the target bitrate in bits per second, on a possibly-running encoder.
    ///
    /// `0` means "no bitrate target": encoders that support it fall back to
    /// quality-driven rate control.
    ///
    /// Default: `Err` — the encoder cannot change its bitrate. This is
    /// deliberately not a silent no-op: a caller lowering the bitrate to fit a
    /// congested link needs to know when nothing happened.
    fn set_bitrate(&mut self, bps: u32) -> Result<()> {
        let _ = bps;
        Err(unsupported("bitrate"))
    }

    /// Set the keyframe (IDR) interval in frames. `0` lets the encoder decide.
    ///
    /// Default: `Err` — see [`set_bitrate`](Self::set_bitrate).
    fn set_keyframe_interval(&mut self, frames: u32) -> Result<()> {
        let _ = frames;
        Err(unsupported("keyframe interval"))
    }

    /// Set the target quantization parameter (0-51, lower = better quality).
    ///
    /// Default: `Err` — see [`set_bitrate`](Self::set_bitrate).
    fn set_qp(&mut self, qp: u8) -> Result<()> {
        let _ = qp;
        Err(unsupported("QP"))
    }
}

/// The error returned by the default [`VideoEncoder`] parameter setters.
fn unsupported(parameter: &str) -> Error {
    Error::Config(format!(
        "this encoder does not support changing its {parameter} at runtime"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_frame_type_default() {
        assert_eq!(FrameType::default(), FrameType::Unknown);
    }
}
