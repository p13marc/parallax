//! Codec traits for audio encoders and decoders.
//!
//! This module defines standard traits that audio codecs must implement to work
//! with the pipeline element wrappers.
//!
//! # Overview
//!
//! - [`AudioEncoder`] - Trait for audio encoders (produce packets from samples)
//! - [`AudioDecoder`] - Trait for audio decoders (produce samples from packets)
//!
//! # Example: Implementing AudioEncoder
//!
//! ```rust,ignore
//! impl AudioEncoder for MyEncoder {
//!     type Packet = Vec<u8>;
//!
//!     fn encode(&mut self, samples: AudioSamplesRef<'_>) -> Result<Vec<Self::Packet>> {
//!         // Encode samples, may return 0 or more packets
//!     }
//!
//!     fn flush(&mut self) -> Result<Vec<Self::Packet>> {
//!         // Drain any buffered samples at EOS
//!     }
//! }
//! ```

use crate::error::Result;
use crate::format::SampleFormat;

/// Audio samples container for codec input/output.
///
/// Samples are stored interleaved: [L0, R0, L1, R1, ...] for stereo.
#[derive(Clone, Debug)]
pub struct AudioSamples {
    /// Raw sample data (interleaved).
    pub data: Vec<u8>,
    /// Sample format.
    pub format: SampleFormat,
    /// Number of channels (1 = mono, 2 = stereo).
    pub channels: u32,
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Number of samples per channel.
    pub samples_per_channel: usize,
    /// Presentation timestamp in nanoseconds.
    pub pts: i64,
}

impl AudioSamples {
    /// Create new audio samples container.
    pub fn new(
        data: Vec<u8>,
        format: SampleFormat,
        channels: u32,
        sample_rate: u32,
        samples_per_channel: usize,
    ) -> Self {
        Self {
            data,
            format,
            channels,
            sample_rate,
            samples_per_channel,
            pts: 0,
        }
    }

    /// Create audio samples from S16 data.
    pub fn from_s16(data: &[i16], channels: u32, sample_rate: u32) -> Self {
        let samples_per_channel = data.len() / channels as usize;
        let bytes: Vec<u8> = data.iter().flat_map(|s| s.to_le_bytes()).collect();
        Self::new(
            bytes,
            SampleFormat::S16Le,
            channels,
            sample_rate,
            samples_per_channel,
        )
    }

    /// Create audio samples from F32 data.
    pub fn from_f32(data: &[f32], channels: u32, sample_rate: u32) -> Self {
        let samples_per_channel = data.len() / channels as usize;
        let bytes: Vec<u8> = data.iter().flat_map(|s| s.to_le_bytes()).collect();
        Self::new(
            bytes,
            SampleFormat::F32Le,
            channels,
            sample_rate,
            samples_per_channel,
        )
    }

    /// Borrow these samples as the view type [`AudioEncoder::encode`] takes.
    pub fn as_view(&self) -> AudioSamplesRef<'_> {
        AudioSamplesRef {
            data: &self.data,
            format: self.format,
            channels: self.channels,
            sample_rate: self.sample_rate,
            samples_per_channel: self.samples_per_channel,
            pts: self.pts,
        }
    }

    /// Get samples as S16 slice (only valid if format is S16).
    pub fn as_s16(&self) -> Option<&[i16]> {
        self.as_view().as_s16()
    }

    /// Get samples as F32 slice (only valid if format is F32).
    pub fn as_f32(&self) -> Option<&[f32]> {
        self.as_view().as_f32()
    }

    /// Total frame size in bytes.
    pub fn frame_size(&self) -> usize {
        self.as_view().frame_size()
    }

    /// Duration in nanoseconds.
    pub fn duration_nanos(&self) -> u64 {
        self.as_view().duration_nanos()
    }
}

/// A borrowed view of interleaved PCM (see [`AudioSamples`] for the owned form).
///
/// This is what [`AudioEncoder::encode`] takes: `AudioEncoderElement` builds one
/// directly over the input buffer's bytes, so encoding copies nothing.
#[derive(Clone, Copy, Debug)]
pub struct AudioSamplesRef<'a> {
    /// Raw sample data (interleaved), borrowed from the producer.
    pub data: &'a [u8],
    /// Sample format.
    pub format: SampleFormat,
    /// Number of channels (1 = mono, 2 = stereo).
    pub channels: u32,
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Number of samples per channel.
    pub samples_per_channel: usize,
    /// Presentation timestamp in nanoseconds.
    pub pts: i64,
}

impl<'a> AudioSamplesRef<'a> {
    /// Get samples as S16 slice (only valid if format is S16).
    pub fn as_s16(&self) -> Option<&'a [i16]> {
        if self.format != SampleFormat::S16Le {
            return None;
        }
        // SAFETY: data is aligned and was created from i16 values
        Some(unsafe {
            std::slice::from_raw_parts(self.data.as_ptr() as *const i16, self.data.len() / 2)
        })
    }

    /// Get samples as F32 slice (only valid if format is F32).
    pub fn as_f32(&self) -> Option<&'a [f32]> {
        if self.format != SampleFormat::F32Le {
            return None;
        }
        // SAFETY: data is aligned and was created from f32 values
        Some(unsafe {
            std::slice::from_raw_parts(self.data.as_ptr() as *const f32, self.data.len() / 4)
        })
    }

    /// Total frame size in bytes.
    pub fn frame_size(&self) -> usize {
        self.samples_per_channel * self.channels as usize * self.format.bytes_per_sample()
    }

    /// Duration in nanoseconds.
    pub fn duration_nanos(&self) -> u64 {
        if self.sample_rate == 0 {
            return 0;
        }
        (self.samples_per_channel as u64 * 1_000_000_000) / self.sample_rate as u64
    }
}

/// Trait for audio encoders.
///
/// Audio encoders take raw PCM samples and produce encoded packets.
/// Due to frame buffering, there may not be a 1:1 correspondence between
/// input samples and output packets.
///
/// # Buffering Behavior
///
/// - `encode()` may return 0 packets (encoder is buffering)
/// - `encode()` may return 1 packet (typical case)
/// - `encode()` may return multiple packets (accumulated frames)
/// - `flush()` must be called at EOS to drain all remaining packets
///
/// # Example
///
/// ```rust,ignore
/// let mut encoder = OpusEncoder::new(48000, 2, 128000)?;
///
/// // Encode audio frames
/// for samples in audio_frames {
///     for packet in encoder.encode(samples.as_view())? {
///         // Process encoded packet
///     }
/// }
///
/// // Flush remaining frames at EOS
/// for packet in encoder.flush()? {
///     // Process remaining packets
/// }
/// ```
pub trait AudioEncoder: Send {
    /// Which codec this encoder produces.
    ///
    /// The element stamps it on every packet: an encoded packet that keeps
    /// its input's `AudioRaw` format tells whatever is downstream that it
    /// holds samples (the audio half of #236).
    fn codec(&self) -> crate::format::AudioCodec;

    /// Encode audio samples.
    ///
    /// Takes a borrowed view so callers can feed pipeline buffers without
    /// copying; an encoder that needs the samples beyond the call copies
    /// them into its own accumulator (they all do anyway).
    ///
    /// Whatever packets the samples complete — none while a frame is still
    /// filling, several when a buffer holds more than one frame — go to
    /// `out`, which is pipeline memory: see [`AudioPacketSink`].
    fn encode(&mut self, samples: AudioSamplesRef<'_>, out: &mut dyn AudioPacketSink)
    -> Result<()>;

    /// Flush any buffered samples at end-of-stream, into `out`.
    ///
    /// Must be called after all samples have been sent to drain the
    /// encoder's internal buffers.
    fn flush(&mut self, out: &mut dyn AudioPacketSink) -> Result<()>;

    /// Forget the stream so far: called when the pipeline flushes (a seek).
    ///
    /// Every sample and packet still held belongs to the position being
    /// left, and so does whatever the codec carries from one frame into the
    /// next: all of it must be dropped here, because nothing drains the
    /// encoder first, and kept samples would open the first packet after
    /// the seek. Afterwards the encoder takes samples again, also when it
    /// was drained before (a seek back from the end of the stream).
    /// [`AudioDecoder::reset`] is the same hook on the other side.
    ///
    /// The default does nothing, which is right only for an encoder that
    /// holds nothing between calls.
    fn reset(&mut self) {}

    /// Get the required frame size in samples per channel.
    ///
    /// Some codecs (like Opus) require specific frame sizes.
    /// Returns `None` if the encoder accepts any frame size.
    fn frame_size(&self) -> Option<usize> {
        None
    }

    /// Get codec-specific header data (optional).
    ///
    /// For Opus: OpusHead structure
    /// For AAC: AudioSpecificConfig
    fn codec_data(&self) -> Option<Vec<u8>> {
        None
    }

    /// Check if encoder has buffered samples.
    fn has_pending(&self) -> bool {
        false
    }

    /// Get the output sample rate (may differ from input for resampling encoders).
    fn output_sample_rate(&self) -> u32;

    /// Get the number of output channels.
    fn output_channels(&self) -> u32;
}

/// Where an audio encoder puts what it produces: straight into pipeline
/// memory. The audio twin of [`PacketSink`](super::PacketSink) (#381).
///
/// An audio packet is identified by what it holds, not by a frame number:
/// `samples` is how many samples per channel it encodes. The element keeps
/// a sample clock from that, and a packet's timestamp is the time of its
/// first sample — a count from where the stream was last anchored, never a
/// sum of rounded durations, and never "the timestamp of the buffer that
/// happened to be going in", which is what every packet used to get.
pub trait AudioPacketSink {
    /// Produce a packet of at most `capacity` bytes in place: `fill` is
    /// given that much pipeline memory and returns how much it used. Opus
    /// and FDK encode into memory they are handed, so for them this is no
    /// copy at all.
    ///
    /// `fill` returning 0 is "nothing came out" — an encoder priming its
    /// filter bank consumes a frame and emits none — and no packet is made.
    fn write(
        &mut self,
        capacity: usize,
        samples: usize,
        fill: &mut dyn FnMut(&mut [u8]) -> Result<usize>,
    ) -> Result<()>;

    /// Take a packet the encoder holds: copied once, here.
    fn copy(&mut self, data: &[u8], samples: usize) -> Result<()> {
        self.write(data.len(), samples, &mut |slot| {
            slot[..data.len()].copy_from_slice(data);
            Ok(data.len())
        })
    }
}

/// An [`AudioPacketSink`] that keeps packets as vectors: for an encoder
/// driven by hand, outside a pipeline. It is the allocation per packet a
/// pipeline does not make.
#[derive(Debug, Default)]
pub struct OwnedAudioPackets {
    /// What was produced, in order: samples per channel, and the bytes.
    pub packets: Vec<(usize, Vec<u8>)>,
}

impl OwnedAudioPackets {
    /// The packets' bytes, in order.
    pub fn into_bytes(self) -> Vec<Vec<u8>> {
        self.packets.into_iter().map(|(_, data)| data).collect()
    }
}

impl AudioPacketSink for OwnedAudioPackets {
    fn write(
        &mut self,
        capacity: usize,
        samples: usize,
        fill: &mut dyn FnMut(&mut [u8]) -> Result<usize>,
    ) -> Result<()> {
        let mut data = vec![0u8; capacity];
        let len = fill(&mut data)?;
        if len > 0 {
            data.truncate(len);
            self.packets.push((samples, data));
        }
        Ok(())
    }
}

/// Samples waiting to make whole frames: what an encoder with a fixed frame
/// size keeps between calls.
///
/// S16 interleaved, because that is what Opus and FDK take. Input in
/// another format is converted on its way in, sample by sample, with no
/// buffer in between; and a frame is encoded from where it lies. Once its
/// capacity has grown to a call's worth it asks the heap for nothing.
#[cfg_attr(
    not(all(feature = "opus", feature = "aac-encode")),
    allow(
        dead_code,
        reason = "used by the Opus and AAC encoders, either of which may not be compiled"
    )
)]
#[derive(Debug)]
pub(crate) struct S16Frames {
    pending: Vec<i16>,
    /// Samples in a frame, all channels.
    frame: usize,
}

#[cfg_attr(
    not(all(feature = "opus", feature = "aac-encode")),
    allow(
        dead_code,
        reason = "used by the Opus and AAC encoders, either of which may not be compiled"
    )
)]
impl S16Frames {
    /// For frames of `frame` samples (all channels).
    pub(crate) fn new(frame: usize) -> Self {
        Self {
            pending: Vec::with_capacity(frame * 4),
            frame,
        }
    }

    /// Change the frame length. What is pending stays.
    pub(crate) fn set_frame(&mut self, frame: usize) {
        self.frame = frame;
    }

    /// Whether nothing is waiting.
    pub(crate) fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Drop what is waiting. The room it took is kept.
    pub(crate) fn clear(&mut self) {
        self.pending.clear();
    }

    /// Take in `samples`, as S16.
    pub(crate) fn push(&mut self, samples: AudioSamplesRef<'_>) -> Result<()> {
        match samples.format {
            SampleFormat::S16Le => {
                let s16 = samples.as_s16().ok_or_else(|| {
                    crate::error::Error::Element("Failed to get S16 samples".to_string())
                })?;
                self.pending.extend_from_slice(s16);
            }
            SampleFormat::F32Le => {
                let f32s = samples.as_f32().ok_or_else(|| {
                    crate::error::Error::Element("Failed to get F32 samples".to_string())
                })?;
                self.pending
                    .extend(f32s.iter().map(|&s| (s.clamp(-1.0, 1.0) * 32767.0) as i16));
            }
            SampleFormat::S32Le => {
                let (words, _) = samples.data.as_chunks::<4>();
                self.pending.extend(
                    words
                        .iter()
                        .map(|bytes| (i32::from_le_bytes(*bytes) >> 16) as i16),
                );
            }
            other => {
                return Err(crate::error::Error::Element(format!(
                    "audio encoder: {other:?} samples are not taken; convert to S16Le, S32Le or F32Le first"
                )));
            }
        }
        Ok(())
    }

    /// Hand every whole frame to `encode`, in order. A frame `encode`
    /// refuses — no room for its packet just now — stays, with everything
    /// after it, for the next call.
    pub(crate) fn each_frame(
        &mut self,
        mut encode: impl FnMut(&[i16]) -> Result<()>,
    ) -> Result<()> {
        let mut done = 0;
        let mut result = Ok(());
        while self.pending.len() - done >= self.frame && self.frame > 0 {
            if let Err(e) = encode(&self.pending[done..done + self.frame]) {
                result = Err(e);
                break;
            }
            done += self.frame;
        }
        // Moves what is left to the front; allocates nothing.
        self.pending.drain(..done);
        result
    }

    /// At the end of the stream: fill the last, partial frame out with
    /// silence. `false` if there was nothing to fill out.
    pub(crate) fn pad(&mut self) -> bool {
        if self.pending.is_empty() || self.frame == 0 {
            return false;
        }
        let over = self.pending.len() % self.frame;
        if over > 0 {
            self.pending
                .extend(std::iter::repeat_n(0i16, self.frame - over));
        }
        true
    }
}

/// Trait for audio decoders.
///
/// Audio decoders take encoded packets and produce raw PCM samples.
///
/// # Example
///
/// ```rust,ignore
/// let mut decoder = OpusDecoder::new(48000, 2)?;
///
/// for packet in packets {
///     let samples = decoder.decode(&packet)?;
///     // Process decoded samples
/// }
///
/// // Flush at EOS
/// let remaining = decoder.flush()?;
/// ```
pub trait AudioDecoder: Send {
    /// The bitstream this decodes: what the element around it declares on
    /// its input (#481), so a pad carrying another codec is refused at
    /// `prepare()`.
    fn codec(&self) -> crate::format::AudioCodec;

    /// Decode an encoded packet.
    ///
    /// Returns decoded audio samples.
    fn decode(&mut self, packet: &[u8]) -> Result<AudioSamples>;

    /// Flush any buffered samples at end-of-stream.
    fn flush(&mut self) -> Result<Option<AudioSamples>>;

    /// Check if decoder has buffered samples.
    fn has_pending(&self) -> bool {
        false
    }

    /// Get the output sample rate.
    fn output_sample_rate(&self) -> u32;

    /// Get the number of output channels.
    fn output_channels(&self) -> u32;

    /// Get the output sample format.
    fn output_format(&self) -> SampleFormat;

    /// Hand a spent output buffer back for reuse.
    ///
    /// [`AudioDecoderElement`] calls this with the drained
    /// [`AudioSamples::data`] Vec after copying it into the arena slot, so
    /// a decoder that stores it and fills it again on the next
    /// [`decode`](Self::decode) runs allocation-free in steady state
    /// (#143). The default drops the buffer — correctness never depends on
    /// recycling.
    ///
    /// [`AudioDecoderElement`]: crate::elements::codec::AudioDecoderElement
    fn recycle(&mut self, _data: Vec<u8>) {}

    /// Drop whatever the decoder is carrying and start fresh.
    ///
    /// Called on `Event::FlushStart` — a seek abandoned the stream position
    /// the decoder's state belongs to, and decoding the new position against
    /// it produces artefacts at best. The same reasoning as `H264Decoder`
    /// rebuilding its openh264 instance on a flush; the audio wrappers never
    /// had a hook to do it through.
    ///
    /// Samples still held are dropped too: nothing drains the decoder first,
    /// and its next [`flush`](Self::flush) is the end of the stream.
    ///
    /// The default is a no-op, for a stateless decoder. Codecs with
    /// inter-packet state — Opus's overlap, Vorbis's MDCT priming, AAC's
    /// window — override it.
    fn reset(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sample_format_bytes() {
        assert_eq!(SampleFormat::S16Le.bytes_per_sample(), 2);
        assert_eq!(SampleFormat::S32Le.bytes_per_sample(), 4);
        assert_eq!(SampleFormat::F32Le.bytes_per_sample(), 4);
    }

    #[test]
    fn test_audio_samples_from_s16() {
        let data: Vec<i16> = vec![0, 100, -100, 32767, -32768, 0];
        let samples = AudioSamples::from_s16(&data, 2, 48000);

        assert_eq!(samples.channels, 2);
        assert_eq!(samples.sample_rate, 48000);
        assert_eq!(samples.samples_per_channel, 3);
        assert_eq!(samples.format, SampleFormat::S16Le);
        assert_eq!(samples.data.len(), 12); // 6 samples * 2 bytes
    }

    #[test]
    fn test_audio_samples_from_f32() {
        let data: Vec<f32> = vec![0.0, 0.5, -0.5, 1.0];
        let samples = AudioSamples::from_f32(&data, 2, 44100);

        assert_eq!(samples.channels, 2);
        assert_eq!(samples.sample_rate, 44100);
        assert_eq!(samples.samples_per_channel, 2);
        assert_eq!(samples.format, SampleFormat::F32Le);
        assert_eq!(samples.data.len(), 16); // 4 samples * 4 bytes
    }

    #[test]
    fn test_audio_samples_as_s16() {
        let original: Vec<i16> = vec![100, -100, 32767, -32768];
        let samples = AudioSamples::from_s16(&original, 2, 48000);

        let recovered = samples.as_s16().unwrap();
        assert_eq!(recovered, &original[..]);
    }

    #[test]
    fn test_audio_samples_duration() {
        // 48000 samples at 48000 Hz = 1 second = 1_000_000_000 ns
        let samples = AudioSamples::new(
            vec![0; 48000 * 2 * 2], // 48000 samples * 2 channels * 2 bytes
            SampleFormat::S16Le,
            2,
            48000,
            48000,
        );
        assert_eq!(samples.duration_nanos(), 1_000_000_000);
    }

    #[test]
    fn test_audio_samples_frame_size() {
        let samples = AudioSamples::new(
            vec![0; 1920 * 2 * 2], // 1920 samples * 2 channels * 2 bytes
            SampleFormat::S16Le,
            2,
            48000,
            1920, // 40ms at 48kHz
        );
        assert_eq!(samples.frame_size(), 1920 * 2 * 2);
    }
}
