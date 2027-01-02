//! Generic encoder element wrapper.
//!
//! This module provides [`EncoderElement`], a wrapper that adapts any
//! [`VideoEncoder`] to work as a pipeline element.
//!
//! # What it does for the encoder
//!
//! - hands it each frame as a borrowed view, and a place to put packets
//!   that *is* the pipeline's memory ([`PacketSink`]): a packet is written
//!   or copied once, into an arena slot, and never visits the heap (#376);
//! - numbers the frames and keeps what each said about itself, so a packet
//!   that comes out several frames later — a lookahead, a reorder — carries
//!   the timestamps of the frame it encodes and not of the one going in;
//! - says what every packet is: the codec, the coded size, and whether a
//!   decoder can start there (from the encoder when it knows, else from the
//!   bitstream);
//! - runtime control: bitrate, GOP, QP, keyframe requests;
//! - drains the encoder at end of stream.
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::elements::codec::{EncoderElement, V4l2M2mH264Encoder};
//!
//! let element = EncoderElement::new(encoder);
//! pipeline.add_transform("encoder", element);
//! ```

use super::Controllable;
use super::common::{FrameId, InFlight, PacketOf, PacketSink, VideoFrameRef};
use super::traits::VideoEncoder;
use crate::buffer::{Buffer, MemoryHandle};
use crate::element::{ExecutionHints, Output, Transform};
use crate::error::{Error, Result};
use crate::format::MediaFormat;
use crate::memory::{OutputArena, OutputBudget, defaults};

/// Wraps a [`VideoEncoder`] to work as a pipeline [`Transform`] element.
///
/// See the module docs for what it takes off the encoder's hands.
///
/// # Usage
///
/// ```rust,ignore
/// // Create encoder
/// let encoder = Rav1eEncoder::new(config)?;
///
/// // Wrap in EncoderElement
/// let element = EncoderElement::new(encoder);
///
/// // Add to pipeline
/// let node = pipeline.add_node(
///     "encoder",
///     DynAsyncElement::new_box(TransformAdapter::new(element)),
/// );
/// ```
pub struct EncoderElement<E: VideoEncoder> {
    /// The underlying encoder.
    encoder: E,
    /// Where the encoder's packets go: the output arena, and what each
    /// frame inside the encoder said about itself.
    packets: Packets,
    /// The number the next frame is handed to the encoder under.
    next_frame: u64,
    /// Whether flush is complete.
    flushed: bool,
    /// Current input format, learned from the first buffer's `Metadata` and
    /// re-learned whenever it changes.
    ///
    /// `None` until a buffer has declared one. It is deliberately not seeded
    /// from a constructor argument: a constructor value is a claim about data
    /// that has not arrived yet, and on any pipeline with a scaler in it that
    /// claim is a lie (#38).
    format: Option<crate::format::VideoFormat>,
    /// Statistics: frames received.
    frames_in: u64,
    /// Statistics: packets produced.
    packets_out: u64,
    /// Runtime control: keyframe requests plus bitrate/GOP/QP changes
    /// (shared with [`Self::control()`] and [`Self::keyframe_handle`]).
    control: super::EncoderControl,
    /// Frames, bytes, rate-control drops and encode time, readable while the
    /// element is inside its executor task (see [`Self::stats`]).
    stats: crate::control::EncoderStatsHandle,
    /// The control generation last applied to the encoder.
    applied_generation: u64,
}

/// The [`PacketSink`] an encoder is handed: packets become pipeline
/// buffers here, in one step.
struct Packets {
    /// Arena for output buffer allocation, sized from the first frame and
    /// from the executor's link-capacity budget.
    arena: OutputArena,
    /// What the frames inside the encoder said about themselves.
    frames: InFlight,
    /// What the packets are: the codec, and the coded size when known.
    codec: crate::format::VideoCodec,
    size: Option<(u32, u32)>,
    /// What this call produced. One packet is the ordinary case and takes
    /// no allocation to hold; more than one is a lookahead emptying.
    first: Option<Buffer>,
    more: Vec<Buffer>,
    /// Bytes in them, for the statistics.
    bytes: usize,
    /// Whether a packet has had to be matched to a frame by order.
    guessed: bool,
}

impl Packets {
    fn new(codec: crate::format::VideoCodec) -> Self {
        Self {
            arena: OutputArena::new(defaults::VIDEO_ENCODER_SLOT_COUNT),
            frames: InFlight::default(),
            codec,
            size: None,
            first: None,
            more: Vec::new(),
            bytes: 0,
            guessed: false,
        }
    }

    /// What was produced since the last call: how many packets, how many
    /// bytes, and the packets as an element's output.
    fn take(&mut self) -> (usize, usize, Output) {
        let bytes = std::mem::take(&mut self.bytes);
        let more = std::mem::take(&mut self.more);
        match (self.first.take(), more.is_empty()) {
            (None, _) => (0, bytes, Output::None),
            (Some(only), true) => (1, bytes, Output::Single(only)),
            (Some(first), false) => {
                let mut all = Vec::with_capacity(1 + more.len());
                all.push(first);
                all.extend(more);
                (all.len(), bytes, Output::Multiple(all))
            }
        }
    }
}

impl PacketSink for Packets {
    fn write(
        &mut self,
        capacity: usize,
        of: PacketOf,
        fill: &mut dyn FnMut(&mut [u8]) -> Result<usize>,
    ) -> Result<()> {
        let written = self
            .arena
            .acquire(capacity, "encoderelement")
            .and_then(|mut slot| {
                let len = fill(&mut slot.data_mut()[..capacity])?;
                if len > capacity {
                    return Err(Error::Element(format!(
                        "EncoderElement: the encoder reports a {len}-byte packet in {capacity} bytes"
                    )));
                }
                Ok((slot, len))
            });
        let (slot, len) = match written {
            Ok(written) => written,
            Err(e) => {
                // The packet is lost — no slot for it, most likely — and
                // what its frame said about itself has no further use. Left
                // waiting, it would be handed to some later packet that
                // names no frame.
                self.frames.claim(of.frame);
                return Err(e);
            }
        };

        // What the frame said about itself — its timestamps, its sequence
        // number, whatever else rode on its buffer.
        let mut metadata = match self.frames.claim(of.frame) {
            Some(metadata) => metadata,
            // A packet that names a frame which was never handed in: the
            // encoder does not echo the number (a V4L2 driver that does not
            // copy timestamps would do this). Such an encoder still emits
            // in order, so the frame that has waited longest is the best
            // answer there is — and it is said, once, that it is a guess.
            None => {
                if !std::mem::replace(&mut self.guessed, true) {
                    tracing::warn!(
                        "EncoderElement: a packet names frame {}, which was never handed \
                         in — packets are being matched to frames in order instead",
                        of.frame.0
                    );
                }
                self.frames.claim_oldest().unwrap_or_default()
            }
        };
        // Stamp what actually came out (#236) rather than what went in: the
        // codec, and the coded size — the encoder does not rescale.
        match self.size {
            Some((width, height)) if width > 0 && height > 0 => {
                metadata.set_coded_video_dims(self.codec, width, height);
            }
            _ => {
                metadata.format = Some(MediaFormat::Video(self.codec));
                metadata.planes = None;
            }
        }
        // `SYNC_POINT` says what the *packet* is (#344). The frame's own
        // flag says nothing: every raw frame is a sync point.
        let key = of
            .keyframe
            .unwrap_or_else(|| super::common::is_entry_point(self.codec, &slot.data()[..len]));
        metadata.flags = if key {
            metadata
                .flags
                .insert(crate::metadata::BufferFlags::SYNC_POINT)
        } else {
            metadata
                .flags
                .remove(crate::metadata::BufferFlags::SYNC_POINT)
        };

        self.bytes += len;
        let buffer = Buffer::new(MemoryHandle::with_len(slot, len), metadata);
        match self.first {
            None => self.first = Some(buffer),
            Some(_) => self.more.push(buffer),
        }
        Ok(())
    }
}

impl<E: VideoEncoder> EncoderElement<E> {
    /// Create a new encoder element wrapper.
    ///
    /// Takes **no format**: geometry and pixel layout travel in-band, in each
    /// buffer's [`Metadata`](crate::metadata::Metadata), and the wrapper reads
    /// them per frame. A buffer that declares no `VideoRaw` format is an
    /// error rather than an invitation to guess.
    ///
    /// Only planar/semi-planar YUV formats are encodable — packed or RGB input
    /// needs a `VideoConvert` upstream.
    pub fn new(encoder: E) -> Self {
        Self {
            packets: Packets::new(encoder.codec()),
            encoder,
            next_frame: 0,
            flushed: false,
            format: None,
            frames_in: 0,
            packets_out: 0,
            control: super::EncoderControl::new(),
            stats: crate::control::EncoderStatsHandle::default(),
            applied_generation: 0,
        }
    }

    /// The input format most recently declared by a buffer.
    ///
    /// `None` before the first frame arrives.
    pub fn format(&self) -> Option<crate::format::VideoFormat> {
        self.format
    }

    /// Get a cloneable handle for requesting keyframes at runtime.
    ///
    /// Clone this *before* the pipeline starts; a
    /// [`request()`](super::KeyframeHandle::request) makes the wrapper call
    /// [`VideoEncoder::force_keyframe`] before encoding its next frame.
    pub fn keyframe_handle(&self) -> super::KeyframeHandle {
        self.control.keyframe_handle()
    }

    /// Get the number of frames received.
    pub fn frames_in(&self) -> u64 {
        self.frames_in
    }

    /// A cloneable handle to this encoder's counters.
    ///
    /// Clone it *before* `executor.start()`: the element is moved into its
    /// executor task there, so the plain `&self` counters below can never be
    /// read while it is actually encoding. This handle can.
    pub fn stats(&self) -> crate::control::EncoderStatsHandle {
        self.stats.clone()
    }

    /// Get the number of packets produced.
    pub fn packets_out(&self) -> u64 {
        self.packets_out
    }

    /// Get a reference to the inner encoder.
    pub fn encoder(&self) -> &E {
        &self.encoder
    }

    /// Get a mutable reference to the inner encoder.
    pub fn encoder_mut(&mut self) -> &mut E {
        &mut self.encoder
    }

    /// View the input buffer as a frame, honoring format renegotiation.
    ///
    /// The buffer is authoritative about its own geometry and layout. If it
    /// declares nothing, this errors instead of reusing a stale value — the
    /// silent-corruption mode #38 exists to remove.
    ///
    /// The lifetime is named on purpose: the returned view borrows `buffer`,
    /// not `self`, so the caller can go on to `self.encoder.encode(frame)`
    /// while the view is live.
    fn buffer_to_frame<'a>(&mut self, buffer: &'a Buffer) -> Result<VideoFrameRef<'a>> {
        match buffer.metadata().format {
            Some(MediaFormat::VideoRaw(vf)) => {
                if self.format != Some(vf) {
                    match self.format {
                        Some(old) => tracing::debug!(
                            "encoder input renegotiated: {}x{} {:?} -> {}x{} {:?}",
                            old.width,
                            old.height,
                            old.pixel_format,
                            vf.width,
                            vf.height,
                            vf.pixel_format
                        ),
                        None => tracing::debug!(
                            "encoder input format: {}x{} {:?}",
                            vf.width,
                            vf.height,
                            vf.pixel_format
                        ),
                    }
                    self.format = Some(vf);
                    // The arena is sized from the frame; a new geometry needs a
                    // new one.
                    self.packets.arena.reset();
                }
            }
            _ => {
                return Err(Error::Element(
                    "EncoderElement: buffer carries no VideoRaw format metadata, so its \
                     geometry and pixel layout are unknown. Geometry travels in-band — \
                     set Metadata::set_video_dims() upstream, or insert an element that \
                     does (VideoScale, VideoConvert, a device source)."
                        .into(),
                ));
            }
        }

        let declared = self.format.expect("set immediately above");
        let format = map_pixel_format(declared.pixel_format)?;

        // Plane geometry comes from the buffer (#196): packed for an ordinary
        // arena frame, the producer's real strides for a codec-owned one.
        // Deriving it from width here is what the strided guard used to be
        // protecting against.
        let layout = buffer
            .metadata()
            .plane_layout()
            .expect("the VideoRaw arm above proved the buffer declares geometry");
        let need = layout.full_span_len(declared.pixel_format, declared.width, declared.height);
        if buffer.as_bytes().len() < need {
            return Err(Error::Element(format!(
                "EncoderElement: {}x{} {:?} needs {need} bytes for its declared plane \
                 layout, buffer has {}",
                declared.width,
                declared.height,
                declared.pixel_format,
                buffer.as_bytes().len()
            )));
        }

        Ok(VideoFrameRef {
            width: declared.width,
            height: declared.height,
            format,
            pts: buffer.metadata().pts.nanos() as i64,
            data: buffer.as_bytes(),
            layout,
        })
    }

    /// The output arena, created on first use and sized from the input frame.
    ///
    /// A compressed frame is smaller than its raw source, so the raw size is a
    /// safe upper bound. Sizing it lazily is what lets the constructor take no
    /// dimensions: there is nothing to size it from until a frame arrives.
    fn slot_ceiling(&self) -> usize {
        let (w, h) = self
            .format
            .map(|f| (f.width as usize, f.height as usize))
            .unwrap_or((0, 0));
        (w * h * 3).max(4096)
    }
}

impl<E: VideoEncoder> Controllable for EncoderElement<E> {
    type Control = super::EncoderControl;

    /// A handle for changing bitrate / keyframe interval / QP at runtime.
    ///
    /// Clone it *before* `executor.start()`. Changes are applied through
    /// [`VideoEncoder::set_bitrate`] and friends before the next frame is
    /// encoded; an encoder that cannot honor a parameter reports it, and the
    /// wrapper logs a warning and keeps encoding rather than failing the
    /// stream. See [`crate::control`].
    fn control(&self) -> super::EncoderControl {
        self.control.clone()
    }
}

/// The pixel formats an encoder can take as input.
///
/// Only planar/semi-planar YUV layouts are representable as encoder input;
/// packed YUV, RGB and grayscale need a `VideoConvert` upstream.
fn map_pixel_format(format: crate::format::PixelFormat) -> Result<crate::format::PixelFormat> {
    use crate::format::PixelFormat;
    Ok(match format {
        PixelFormat::I420
        | PixelFormat::I420_10Le
        | PixelFormat::I422
        | PixelFormat::I444
        | PixelFormat::Nv12 => format,
        other => {
            return Err(Error::InvalidCaps(format!(
                "encoder cannot take {other:?} input; insert VideoConvert upstream"
            )));
        }
    })
}

impl<E: VideoEncoder + 'static> EncoderElement<E> {
    /// Apply any parameter changes made through [`Self::control()`].
    ///
    /// A rejected parameter is logged, not propagated: an encoder that cannot
    /// change its bitrate should keep encoding at the old one, not tear the
    /// stream down.
    fn apply_pending_control(&mut self) {
        let Some(params) = self.control.poll(&mut self.applied_generation) else {
            return;
        };

        if let Some(bps) = params.bitrate_bps
            && let Err(e) = self.encoder.set_bitrate(bps)
        {
            tracing::warn!("encoder bitrate change to {bps} bps rejected: {e}");
        }
        if let Some(frames) = params.keyframe_interval
            && let Err(e) = self.encoder.set_keyframe_interval(frames)
        {
            tracing::warn!("encoder keyframe interval change to {frames} rejected: {e}");
        }
        if let Some(qp) = params.qp
            && let Err(e) = self.encoder.set_qp(qp)
        {
            tracing::warn!("encoder QP change to {qp} rejected: {e}");
        }
        // rate_control and skip_frames are OpenH264-specific knobs; the
        // VideoEncoder trait has no setter for them, so they are ignored here
        // rather than silently pretending to apply.
    }
}

impl<E: VideoEncoder + 'static> Transform for EncoderElement<E> {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.packets.arena.set_budget(budget);
    }

    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        // Admission control before the frame enters the encoder. This is not an
        // optimisation: a frame pushed into the GOP whose packet is then shed
        // leaves a hole the decoder cannot fill until the next IDR. Skipping the
        // input keeps the bitstream coherent and just lowers the frame rate,
        // which is what the existing `skip_frames` knob does deliberately.
        self.packets.arena.admit()?;

        // Runtime reconfiguration (bitrate / GOP / QP) from the control handle.
        self.apply_pending_control();

        // Runtime keyframe requests: from the shared handle or stamped
        // in-band on the buffer's metadata.
        if self.control.take_keyframe()
            || buffer
                .metadata()
                .get::<bool>(super::KEYFRAME_REQUEST)
                .copied()
                .unwrap_or(false)
        {
            self.encoder.force_keyframe();
        }

        // Convert buffer to frame (may renegotiate the input format)
        let frame = self.buffer_to_frame(&buffer)?;
        self.frames_in += 1;

        // Where the packets will go, and what they will be told they are.
        self.packets.codec = self.encoder.codec();
        self.packets.size = self.format.map(|format| (format.width, format.height));
        self.packets.arena.set_min_slot_size(self.slot_ceiling());
        // The frame goes in under a number, and what it says about itself
        // waits here for the packet that comes out under the same one —
        // which with a lookahead is not this call's.
        let id = FrameId(self.next_frame);
        self.next_frame += 1;
        self.packets.frames.push(id, buffer.metadata().clone());

        // Encode frame
        let started = std::time::Instant::now();
        self.encoder.encode(frame, id, &mut self.packets)?;
        // One clock read gives both the encode duration and the rate meters
        // their timestamp; taking a second would double the hot path's
        // clock cost for nothing.
        let finished = std::time::Instant::now();
        let elapsed_ns = finished.duration_since(started).as_nanos() as u64;

        let (count, bytes, output) = self.packets.take();
        // If no packets, the encoder is buffering (lookahead) or rate control
        // swallowed the frame. Either way nothing came out for this input.
        if count == 0 {
            self.stats.record_rc_drop_at(elapsed_ns, finished);
            return Ok(Output::None);
        }
        self.packets_out += count as u64;
        self.stats.record_frame_at(bytes, elapsed_ns, finished);
        Ok(output)
    }

    /// Everything the encoder still holds, in one output: this is called
    /// once at end of stream, and what it does not return is lost. (It used
    /// to hand back one packet per call, to a caller that calls once.)
    fn flush(&mut self) -> Result<Output> {
        if self.flushed {
            return Ok(Output::None);
        }
        self.flushed = true;
        self.packets.arena.set_min_slot_size(self.slot_ceiling());
        self.encoder.flush(&mut self.packets)?;
        let (count, _, output) = self.packets.take();
        self.packets_out += count as u64;
        Ok(output)
    }

    fn name(&self) -> &str {
        "EncoderElement"
    }

    /// A flush starts the encoder over (#565).
    ///
    /// As in `AudioEncoderElement`: the encoder's
    /// [`reset`](VideoEncoder::reset) drops what it holds, the frames waiting
    /// for their packets and any packets a failed drain left behind are
    /// forgotten, and the `flushed` latch is re-armed — a seek back from the
    /// end of the stream finds it set, and the next end needs its drain.
    ///
    /// And the first frame after it is a keyframe. The packets in flight
    /// were dropped by the seek, so a decoder downstream has lost what the
    /// next delta frame refers to; an encoder that keeps its GOP across a
    /// reset (openh264, V4L2 M2M) would otherwise send deltas until its next
    /// scheduled keyframe, which by default never comes.
    fn handle_downstream_event(
        &mut self,
        event: crate::event::Event,
    ) -> Option<crate::event::Event> {
        if matches!(event, crate::event::Event::FlushStart) {
            self.encoder.reset();
            self.packets.frames.clear();
            self.packets.first = None;
            self.packets.more.clear();
            self.packets.bytes = 0;
            self.control.request_keyframe();
            self.flushed = false;
        }
        Some(event)
    }

    /// A keyframe request terminates here (#213).
    ///
    /// This wrapper owns a real encoder, so it can satisfy the request and
    /// nothing upstream of it can. Other upstream events are left alone.
    fn handle_upstream_event(&mut self, event: &crate::event::Event) -> crate::event::EventResult {
        if let crate::event::Event::ForceKeyUnit(_) = event {
            self.control.request_keyframe();
            return crate::event::EventResult::handled();
        }
        crate::event::EventResult::NotHandled
    }

    fn input_media_caps(&self) -> crate::format::ElementMediaCaps {
        use crate::format::{
            CapsValue, ElementMediaCaps, FormatMemoryCap, MemoryCaps, PixelFormat, VideoFormatCaps,
        };
        // Pin the *pixel formats* the wrapped encoders can take, so negotiation
        // auto-inserts a VideoConvert for RGB or packed input instead of
        // failing at the first frame. This list mirrors `map_pixel_format`.
        //
        // Geometry is deliberately `Any`: the encoder does not constrain it —
        // it encodes whatever each buffer declares. Advertising a fixed size
        // here would be re-asserting the constructor dimensions that #38
        // removed, and would make a scaler upstream look like a caps conflict.
        let caps = VideoFormatCaps {
            pixel_format: CapsValue::List(vec![
                PixelFormat::I420,
                PixelFormat::I420_10Le,
                PixelFormat::I422,
                PixelFormat::I444,
                PixelFormat::Nv12,
            ]),
            ..VideoFormatCaps::any()
        };
        // #196: an encoder that reads planes through `VideoFrameRef::plane`
        // can take a codec-owned frame as it is; one that assumes packed
        // bytes must not be offered one.
        let memory = if self.encoder.accepts_strided_input() {
            MemoryCaps::external_or_cpu()
        } else {
            MemoryCaps::cpu_only()
        };
        ElementMediaCaps::new(vec![FormatMemoryCap::new(caps.into(), memory)])
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::cpu_intensive()
    }
}

impl<E: VideoEncoder> std::fmt::Debug for EncoderElement<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncoderElement")
            .field("format", &self.format)
            .field("frames_in", &self.frames_in)
            .field("packets_out", &self.packets_out)
            .field("in_encoder", &self.packets.frames.len())
            .field("flushed", &self.flushed)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{Framerate, PixelFormat, VideoFormat};
    use crate::memory::SharedArena;
    use crate::metadata::Metadata;

    /// A packet of frame `id`, from an encoder that does not say what kind:
    /// the element reads the bitstream, as it always did.
    fn unsaid(id: FrameId) -> PacketOf {
        PacketOf {
            frame: id,
            keyframe: None,
        }
    }

    /// A no-op encoder that records the frames it is given.
    struct RecordingEncoder {
        frames: Vec<(
            u32,
            u32,
            super::super::common::PixelFormat,
            Vec<(usize, usize)>,
        )>,
    }

    impl VideoEncoder for RecordingEncoder {
        fn codec(&self) -> crate::format::VideoCodec {
            crate::format::VideoCodec::H264
        }

        fn encode(
            &mut self,
            frame: VideoFrameRef<'_>,
            id: FrameId,
            out: &mut dyn PacketSink,
        ) -> Result<()> {
            let planes = (0..4)
                .filter_map(|i| frame.plane(i))
                .map(|p| (p.offset, p.stride))
                .collect();
            self.frames
                .push((frame.width, frame.height, frame.format, planes));
            out.copy(&[0xAB], unsaid(id))
        }
        fn flush(&mut self, _out: &mut dyn PacketSink) -> Result<()> {
            Ok(())
        }
        fn reset(&mut self) {}
        fn accepts_strided_input(&self) -> bool {
            true
        }
    }

    fn video_format(width: u32, height: u32, pixel_format: PixelFormat) -> VideoFormat {
        VideoFormat {
            width,
            height,
            pixel_format,
            framerate: Framerate { num: 30, den: 1 },
        }
    }

    /// A buffer that really holds the frame it claims to.
    ///
    /// `buffer_to_frame` validates the declared layout against the byte
    /// count (#196) — a 16-byte buffer claiming 640x480 is exactly the
    /// silent-corruption case it now refuses.
    fn frame_buffer(format: Option<VideoFormat>) -> Buffer {
        let size =
            format.map_or(16, |vf| {
                crate::format::PlaneLayout::packed(vf.pixel_format, vf.width, vf.height)
                    .required_len(vf.pixel_format, vf.width, vf.height)
            });
        let arena = SharedArena::new(size.max(16), 2).unwrap();
        let slot = arena.acquire().unwrap();
        let mut metadata = Metadata::from_sequence(0);
        metadata.format = format.map(MediaFormat::VideoRaw);
        Buffer::new(MemoryHandle::with_len(slot, size), metadata)
    }

    /// Emits an Annex-B IDR for the first frame and a non-IDR slice after.
    struct GopEncoder {
        frames: u32,
    }

    impl VideoEncoder for GopEncoder {
        fn codec(&self) -> crate::format::VideoCodec {
            crate::format::VideoCodec::H264
        }

        fn encode(
            &mut self,
            _frame: VideoFrameRef<'_>,
            id: FrameId,
            out: &mut dyn PacketSink,
        ) -> Result<()> {
            let nal = if self.frames == 0 { 0x65 } else { 0x41 };
            self.frames += 1;
            out.copy(&[0, 0, 0, 1, nal, 0x88], unsaid(id))
        }
        fn flush(&mut self, out: &mut dyn PacketSink) -> Result<()> {
            // A tail that belongs to no frame the element still knows of.
            out.copy(&[0, 0, 0, 1, 0x41, 0x88], unsaid(FrameId(u64::MAX)))
        }
        fn reset(&mut self) {}
    }

    /// `SYNC_POINT` on the output says what the *packet* is (#344).
    ///
    /// Every raw frame is a sync point and says so; the encoded packet used
    /// to inherit that along with the rest of the input's metadata, so every
    /// P-frame claimed to be a keyframe and a segmenter cutting on the flag
    /// cut anywhere.
    #[test]
    fn the_keyframe_flag_is_read_from_the_bitstream() {
        let mut element = EncoderElement::new(GopEncoder { frames: 0 });
        let mut flags = Vec::new();
        for _ in 0..3 {
            let mut input = frame_buffer(Some(video_format(64, 48, PixelFormat::I420)));
            // What `videotestsrc` and the capture sources do to every frame.
            let metadata = input.metadata_mut();
            *metadata = std::mem::take(metadata).keyframe();
            match element.transform(input).unwrap() {
                Output::Single(b) => flags.push(b.metadata().is_keyframe()),
                other => panic!("one packet per frame, got {other:?}"),
            }
        }
        assert_eq!(flags, [true, false, false]);

        // The drain tail is judged the same way, from no input metadata.
        match element.flush().unwrap() {
            Output::Single(b) => assert!(!b.metadata().is_keyframe()),
            other => panic!("one packet in the tail, got {other:?}"),
        }
    }

    /// Plane offsets and strides for a packed buffer come out of
    /// `PlaneLayout`, so NV12 is two planes with a full-width chroma plane —
    /// not three with a phantom `stride_v = 0`.
    #[test]
    fn planes_follow_pixel_format() {
        for (pf, expect) in [
            (
                PixelFormat::I420,
                vec![(0usize, 640usize), (307_200, 320), (384_000, 320)],
            ),
            (PixelFormat::Nv12, vec![(0, 640), (307_200, 640)]),
            (
                PixelFormat::I444,
                vec![(0, 640), (307_200, 640), (614_400, 640)],
            ),
            (
                PixelFormat::I420_10Le,
                vec![(0, 1280), (614_400, 640), (768_000, 640)],
            ),
        ] {
            let mut element = EncoderElement::new(RecordingEncoder { frames: vec![] });
            element
                .transform(frame_buffer(Some(video_format(640, 480, pf))))
                .unwrap();
            let (w, h, _, ref planes) = element.encoder().frames[0];
            assert_eq!((w, h), (640, 480));
            assert_eq!(*planes, expect, "planes for {pf:?}");
        }
    }

    #[test]
    fn metadata_renegotiates_format() {
        let mut element = EncoderElement::new(RecordingEncoder { frames: vec![] });
        element
            .transform(frame_buffer(Some(video_format(
                640,
                480,
                PixelFormat::I420,
            ))))
            .unwrap();
        element
            .transform(frame_buffer(Some(video_format(
                1280,
                720,
                PixelFormat::Nv12,
            ))))
            .unwrap();

        let frames = &element.encoder().frames;
        assert_eq!((frames[0].0, frames[0].1), (640, 480));
        assert_eq!((frames[1].0, frames[1].1), (1280, 720));
        assert_eq!(frames[1].2, super::super::common::PixelFormat::Nv12);
        assert_eq!(frames[1].3.len(), 2, "NV12 is two planes");
        assert_eq!(
            element.format().unwrap().width,
            1280,
            "format sticks after renegotiation"
        );
    }

    /// #38: geometry travels in-band, so a buffer that declares none is an
    /// error — never an invitation to reuse a stale value.
    #[test]
    fn a_buffer_without_format_metadata_errors() {
        let mut element = EncoderElement::new(RecordingEncoder { frames: vec![] });
        assert!(
            element.format().is_none(),
            "nothing known before the first frame"
        );

        let err = element.transform(frame_buffer(None)).unwrap_err();
        assert!(
            err.to_string().contains("no VideoRaw format metadata"),
            "the error must say what is missing, got: {err}"
        );
        assert!(element.encoder().frames.is_empty(), "nothing was encoded");
    }

    /// A format-less buffer *after* a good one is still an error: the previous
    /// frame's geometry says nothing about this one.
    #[test]
    fn a_stale_format_is_not_reused() {
        let mut element = EncoderElement::new(RecordingEncoder { frames: vec![] });
        element
            .transform(frame_buffer(Some(video_format(
                640,
                480,
                PixelFormat::I420,
            ))))
            .unwrap();
        assert!(element.transform(frame_buffer(None)).is_err());
        assert_eq!(element.encoder().frames.len(), 1);
    }

    #[test]
    fn unmappable_formats_error() {
        // RGB input needs a VideoConvert upstream. It is now caught on the
        // first buffer that declares it, rather than at construction.
        let mut element = EncoderElement::new(RecordingEncoder { frames: vec![] });
        assert!(
            element
                .transform(frame_buffer(Some(video_format(
                    640,
                    480,
                    PixelFormat::Rgb24
                ))))
                .is_err(),
            "RGB input must be rejected (needs VideoConvert)"
        );

        // Via renegotiation:
        let mut element = EncoderElement::new(RecordingEncoder { frames: vec![] });
        element
            .transform(frame_buffer(Some(video_format(
                640,
                480,
                PixelFormat::I420,
            ))))
            .unwrap();
        assert!(
            element
                .transform(frame_buffer(Some(video_format(
                    640,
                    480,
                    PixelFormat::Yuyv
                ))))
                .is_err(),
            "packed YUV renegotiation must be rejected"
        );
    }
    /// An encoder that reads planes gets a codec-owned frame as it is; one
    /// that assumes packed bytes never sees one.
    #[test]
    fn input_memory_caps_follow_the_encoder() {
        use crate::memory::MemoryType;

        struct PackedOnly;
        impl VideoEncoder for PackedOnly {
            fn codec(&self) -> crate::format::VideoCodec {
                crate::format::VideoCodec::H264
            }

            fn encode(
                &mut self,
                _frame: VideoFrameRef<'_>,
                _id: FrameId,
                _out: &mut dyn PacketSink,
            ) -> Result<()> {
                Ok(())
            }
            fn flush(&mut self, _out: &mut dyn PacketSink) -> Result<()> {
                Ok(())
            }
            fn reset(&mut self) {}
        }

        let strided = EncoderElement::new(RecordingEncoder { frames: vec![] });
        let caps = strided.input_media_caps();
        assert!(
            caps.iter()
                .any(|c| c.memory.lists_memory(MemoryType::External)),
            "a stride-reading encoder opts into External"
        );

        let packed = EncoderElement::new(PackedOnly);
        assert!(
            !packed
                .input_media_caps()
                .iter()
                .any(|c| c.memory.lists_memory(MemoryType::External)),
            "a packed-only encoder must never be offered a strided frame"
        );
    }

    /// A strided frame reaches the encoder with real plane offsets and
    /// strides — the layout it declared, not one derived from its width.
    #[test]
    fn a_strided_buffer_reaches_the_encoder_with_its_own_layout() {
        use crate::format::{PixelFormat, PlaneDesc, PlaneLayout};
        const W: u32 = 64;
        const H: u32 = 48;
        const PAD: usize = 16;

        let packed = PlaneLayout::packed(PixelFormat::I420, W, H);
        let mut descs = Vec::new();
        let mut offset = 0usize;
        for p in packed.resolved(PixelFormat::I420, W, H) {
            descs.push(PlaneDesc {
                offset,
                stride: p.stride + PAD,
            });
            offset += (p.stride + PAD) * p.rows;
        }
        let layout = PlaneLayout::from_planes(&descs);
        let len = layout.full_span_len(PixelFormat::I420, W, H);

        let arena = SharedArena::new(len, 2).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..len].fill(0x40);
        let mut metadata = Metadata::from_sequence(0);
        metadata.set_video_planes(W, H, PixelFormat::I420, layout);
        let buffer = Buffer::new(MemoryHandle::with_len(slot, len), metadata);

        let mut element = EncoderElement::new(RecordingEncoder { frames: vec![] });
        element.transform(buffer).unwrap();

        let (w, h, _, ref planes) = element.encoder().frames[0];
        assert_eq!((w, h), (W, H));
        assert_eq!(
            *planes,
            vec![
                (0usize, 64 + PAD),
                ((64 + PAD) * 48, 32 + PAD),
                ((64 + PAD) * 48 + (32 + PAD) * 24, 32 + PAD),
            ]
        );
    }

    /// Holds every frame until it is drained, and like rav1e takes no frame
    /// after a drain until it is reset.
    struct Lookahead {
        held: Vec<FrameId>,
        drained: bool,
        /// Keyframes asked for.
        forced: usize,
        /// The drain writes one packet, then fails (a V4L2 M2M drain that
        /// times out, an arena with no slot free).
        drain_fails: bool,
    }

    impl VideoEncoder for Lookahead {
        fn codec(&self) -> crate::format::VideoCodec {
            crate::format::VideoCodec::H264
        }
        fn encode(
            &mut self,
            _frame: VideoFrameRef<'_>,
            id: FrameId,
            _out: &mut dyn PacketSink,
        ) -> Result<()> {
            if self.drained {
                return Err(Error::Element("a frame after the drain".into()));
            }
            self.held.push(id);
            Ok(())
        }
        fn flush(&mut self, out: &mut dyn PacketSink) -> Result<()> {
            self.drained = true;
            for id in std::mem::take(&mut self.held) {
                let of = PacketOf {
                    frame: id,
                    keyframe: Some(true),
                };
                out.copy(&[0, 0, 0, 1, 0x65, 0x88], of)?;
                if self.drain_fails {
                    return Err(Error::Element("the drain timed out".into()));
                }
            }
            Ok(())
        }
        fn reset(&mut self) {
            self.held.clear();
            self.drained = false;
        }
        fn force_keyframe(&mut self) {
            self.forced += 1;
        }
    }

    fn lookahead() -> Lookahead {
        Lookahead {
            held: Vec::new(),
            drained: false,
            forced: 0,
            drain_fails: false,
        }
    }

    /// The first frame after a seek is a keyframe (#565, before review):
    /// the flush dropped the packets in flight, so a decoder downstream has
    /// lost what a delta frame would refer to.
    #[test]
    fn the_first_frame_after_a_seek_is_a_keyframe() {
        let mut element = EncoderElement::new(lookahead());
        let frame = || frame_buffer(Some(video_format(64, 48, PixelFormat::I420)));
        element.transform(frame()).unwrap();
        assert_eq!(element.encoder.forced, 0);
        element.handle_downstream_event(crate::event::Event::FlushStart);
        element.transform(frame()).unwrap();
        assert_eq!(element.encoder.forced, 1, "asked for at the first frame");
        element.transform(frame()).unwrap();
        assert_eq!(element.encoder.forced, 1, "and only that one");
    }

    /// Packets a drain wrote before it failed are not handed out after a seek
    /// back from that end of the stream (#565, before review): they carry
    /// times from before it.
    #[test]
    fn a_failed_drain_leaves_nothing_for_after_the_seek() {
        let mut element = EncoderElement::new(Lookahead {
            drain_fails: true,
            ..lookahead()
        });
        let frame = || frame_buffer(Some(video_format(64, 48, PixelFormat::I420)));
        for _ in 0..2 {
            assert!(element.transform(frame()).unwrap().is_empty());
        }
        assert!(element.flush().is_err(), "the drain wrote one, then failed");
        element.handle_downstream_event(crate::event::Event::FlushStart);
        assert!(
            element.transform(frame()).unwrap().is_empty(),
            "nothing from before the seek"
        );
    }

    /// The drain at the end of the stream gives the frames since the last
    /// seek, all of them and no others (#565, #832) — after a seek in the
    /// middle, where the encoder still holds a frame, and after one back from
    /// an end of the stream, which has drained it.
    #[test]
    fn a_seek_leaves_the_end_of_stream_drain_whole() {
        for from_the_end in [false, true] {
            let mut element = EncoderElement::new(lookahead());
            let frame = || frame_buffer(Some(video_format(64, 48, PixelFormat::I420)));
            assert!(element.transform(frame()).unwrap().is_empty());
            if from_the_end {
                assert_eq!(element.flush().unwrap().into_iter().count(), 1);
            }

            assert!(
                element
                    .handle_downstream_event(crate::event::Event::FlushStart)
                    .is_some(),
                "the flush goes on downstream"
            );

            for _ in 0..2 {
                assert!(
                    element
                        .transform(frame())
                        .expect("a frame after the seek")
                        .is_empty()
                );
            }
            assert_eq!(
                element.flush().unwrap().into_iter().count(),
                2,
                "the frames after the seek come out at the end"
            );
        }
    }

    /// Holds two frames and lets them go the other way round: what an
    /// encoder with B-frames does to the order, in miniature.
    struct Reordering {
        held: Vec<(FrameId, u8)>,
    }

    impl VideoEncoder for Reordering {
        fn codec(&self) -> crate::format::VideoCodec {
            crate::format::VideoCodec::H264
        }
        fn encode(
            &mut self,
            frame: VideoFrameRef<'_>,
            id: FrameId,
            out: &mut dyn PacketSink,
        ) -> Result<()> {
            // Which frame this is, read off its timestamp: 100 ms, 140 ms, …
            let mark = ((frame.pts / 1_000_000 - 100) / 40) as u8;
            self.held.push((id, mark));
            if self.held.len() == 2 {
                self.flush(out)?;
            }
            Ok(())
        }
        fn flush(&mut self, out: &mut dyn PacketSink) -> Result<()> {
            while let Some((id, mark)) = self.held.pop() {
                let of = PacketOf {
                    frame: id,
                    keyframe: Some(mark % 2 == 0),
                };
                out.copy(&[mark], of)?;
            }
            Ok(())
        }
        fn reset(&mut self) {
            self.held.clear();
        }
    }

    /// A packet that cannot be written takes its frame's description with
    /// it. Left waiting, the description would outlive the frame — and an
    /// encoder that names no frames would have it handed to a later packet.
    #[test]
    fn a_packet_that_is_lost_leaves_nothing_waiting() {
        struct Failing;
        impl VideoEncoder for Failing {
            fn codec(&self) -> crate::format::VideoCodec {
                crate::format::VideoCodec::H264
            }
            fn encode(
                &mut self,
                _frame: VideoFrameRef<'_>,
                id: FrameId,
                out: &mut dyn PacketSink,
            ) -> Result<()> {
                let of = PacketOf {
                    frame: id,
                    keyframe: None,
                };
                out.write(16, of, &mut |_| Err(Error::Element("no packet".into())))
            }
            fn flush(&mut self, _out: &mut dyn PacketSink) -> Result<()> {
                Ok(())
            }
            fn reset(&mut self) {}
        }

        let mut element = EncoderElement::new(Failing);
        let buffer = frame_buffer(Some(video_format(64, 48, PixelFormat::I420)));
        assert!(element.transform(buffer).is_err());
        assert_eq!(element.packets.frames.len(), 0);
    }

    /// A packet carries what *its* frame said — timestamps, sequence, the
    /// lot — however long the encoder kept the frame and in whatever order
    /// it let go of it (#376). The wrapper used to stamp every packet from
    /// the frame that happened to be going in, and to hand back one packet
    /// of the end-of-stream drain where it was asked, once, for all of them.
    #[test]
    fn a_packet_is_described_by_its_own_frame_in_any_order() {
        let mut element = EncoderElement::new(Reordering { held: Vec::new() });
        let frame = |n: u8| {
            let mut buffer = frame_buffer(Some(video_format(64, 48, PixelFormat::I420)));
            let metadata = buffer.metadata_mut();
            metadata.pts = crate::clock::ClockTime::from_millis(100 + u64::from(n) * 40);
            metadata.sequence = u64::from(n);
            buffer
        };
        let read = |output: Output| -> Vec<(u8, u64, u64, bool)> {
            let buffers = match output {
                Output::None => Vec::new(),
                Output::Single(buffer) => vec![buffer],
                Output::Multiple(buffers) => buffers,
            };
            buffers
                .iter()
                .map(|b| {
                    let m = b.metadata();
                    (b.as_bytes()[0], m.pts.millis(), m.sequence, m.is_keyframe())
                })
                .collect()
        };

        assert!(read(element.transform(frame(0)).unwrap()).is_empty());
        // Frame 1 goes in; frames 1 and 0 come out, in that order, each as
        // itself — and the encoder's word on which is a keyframe is taken.
        assert_eq!(
            read(element.transform(frame(1)).unwrap()),
            [(1, 140, 1, false), (0, 100, 0, true)]
        );
        assert!(read(element.transform(frame(2)).unwrap()).is_empty());
        // The end of the stream: what is left, all of it, in one answer.
        assert_eq!(read(element.flush().unwrap()), [(2, 180, 2, true)]);
        assert!(read(element.flush().unwrap()).is_empty());
        assert_eq!(element.packets_out(), 3);
    }
}
