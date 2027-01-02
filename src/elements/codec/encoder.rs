//! AV1 software encoder using rav1e.
//!
//! rav1e is an AV1 encoder written in Rust, known for its safety and quality.
//! It is pure Rust and does not require any system dependencies.
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::elements::codec::{Rav1eEncoder, Rav1eConfig};
//!
//! let config = Rav1eConfig::default()
//!     .dimensions(1920, 1080)
//!     .speed(6);
//! let encoder = Rav1eEncoder::new(config)?;
//! ```

use crate::buffer::{Buffer, MemoryHandle};
use crate::element::{ExecutionHints, Output, Transform};
use crate::error::{Error, Result};
use crate::memory::{OutputArena, OutputBudget, defaults};

use super::common::{FrameId, InFlight, PacketOf, PacketSink, PixelFormat, VideoFrameRef};
use super::traits::VideoEncoder;

/// Configuration for the rav1e AV1 encoder.
#[derive(Clone, Debug)]
///
/// Note there is **no width or height**: geometry travels in-band, in each
/// buffer's [`Metadata`](crate::metadata::Metadata), and the encoder builds its
/// rav1e context from the first frame it sees (#38). A default resolution here
/// would be a claim about data that has not arrived yet.
pub struct Rav1eConfig {
    /// Speed preset (0-10, higher = faster but lower quality).
    pub speed: usize,
    /// Quantizer (0-255, lower = higher quality).
    pub quantizer: usize,
    /// Bitrate in bits per second (0 = constant quality mode).
    pub bitrate: usize,
    /// Frames per second numerator.
    pub timebase_num: u64,
    /// Frames per second denominator.
    pub timebase_den: u64,
    /// Pixel format.
    pub pixel_format: PixelFormat,
    /// Bit depth (8 or 10).
    pub bit_depth: usize,
    /// The most frames between two key frames; 0 leaves it to rav1e (240).
    ///
    /// A key frame is where a decoder can start — a late viewer, a segment
    /// cut — so this is how long either may have to wait.
    pub keyframe_interval: u64,
    /// Encode each frame as it arrives, for a stream somebody is watching.
    ///
    /// Off, rav1e reorders: it holds a few frames, codes them out of order
    /// around a hidden reference, and looks tens of frames ahead to spend
    /// its bits well — so packets leave late and several at a time, which is
    /// the right trade for a file and wrong for a live picture (a viewer
    /// that draws the newest frame it has draws one in four). On, nothing is
    /// reordered and the lookahead is one frame: a packet out per frame in,
    /// for somewhat more bits at the same quality.
    pub low_latency: bool,
}

impl Default for Rav1eConfig {
    fn default() -> Self {
        Self {
            speed: 6,
            quantizer: 100,
            bitrate: 0,
            timebase_num: 1,
            timebase_den: 30,
            pixel_format: PixelFormat::I420,
            bit_depth: 8,
            keyframe_interval: 0,
            low_latency: false,
        }
    }
}

impl Rav1eConfig {
    /// Set speed preset (0-10).
    pub fn speed(mut self, speed: usize) -> Self {
        self.speed = speed.min(10);
        self
    }

    /// Set quantizer (0-255).
    pub fn quantizer(mut self, quantizer: usize) -> Self {
        self.quantizer = quantizer.min(255);
        self
    }

    /// Encode for a live viewer: no reordering, one frame of lookahead. See
    /// [`low_latency`](Self::low_latency).
    pub fn low_latency(mut self, on: bool) -> Self {
        self.low_latency = on;
        self
    }

    /// Set target bitrate in bits per second.
    pub fn bitrate(mut self, bitrate: usize) -> Self {
        self.bitrate = bitrate;
        self
    }

    /// Set frame rate.
    pub fn framerate(mut self, fps: u64) -> Self {
        self.timebase_num = 1;
        self.timebase_den = fps;
        self
    }

    /// Set fractional frame rate.
    pub fn framerate_rational(mut self, num: u64, den: u64) -> Self {
        self.timebase_num = num;
        self.timebase_den = den;
        self
    }

    /// Set bit depth (8 or 10).
    pub fn bit_depth(mut self, depth: usize) -> Self {
        self.bit_depth = if depth >= 10 { 10 } else { 8 };
        self
    }

    /// Set the most frames between two key frames (0: rav1e's default).
    pub fn keyframe_interval(mut self, frames: u64) -> Self {
        self.keyframe_interval = frames;
        self
    }
}

/// AV1 software encoder using rav1e.
///
/// rav1e is an AV1 encoder written in Rust, known for its safety and quality.
///
/// # Input
///
/// Expects raw video frames in I420 format.
///
/// # Output
///
/// Produces AV1 OBU bitstream packets.
///
/// # Example
///
/// ```rust,ignore
/// let config = Rav1eConfig::default()
///     .dimensions(1920, 1080)
///     .speed(6)
///     .bitrate(5_000_000);
///
/// let encoder = Rav1eEncoder::new(config)?;
/// pipeline.add_node("av1enc", DynAsyncElement::new_box(TransformAdapter::new(encoder)));
/// ```
pub struct Rav1eEncoder {
    /// Built on the first frame, from that frame's dimensions.
    ///
    /// rav1e fixes the resolution when the context is created, so a
    /// mid-stream resize means a new context — see [`Self::ensure_context`].
    context: Option<rav1e::Context<u8>>,
    /// The geometry `context` was built for.
    dims: Option<(usize, usize)>,
    config: Rav1eConfig,
    frame_count: u64,
    /// Arena for output buffer allocation.
    output: OutputArena,
    /// Packets that are out of rav1e and not yet handed on, oldest first:
    /// `transform` hands on one per call, `flush` the rest.
    ready: std::collections::VecDeque<Encoded>,
    /// What each frame sent to the current context said about itself, by
    /// the number rav1e knows it under (#354). A packet is the encoding of
    /// *one of these* — with a lookahead, of one sent some frames ago — and
    /// its description is that frame's, not the one that happened to be
    /// going in when it came out.
    inputs: InFlight,
    /// The same, for frames that came through [`VideoEncoder`]: the number
    /// the caller knows each by, under the number rav1e does.
    ids: std::collections::BTreeMap<u64, FrameId>,
    /// Frames sent to the current context: the next one's number.
    sent: u64,
    /// Whether frames are coming in with descriptions at all — they are as
    /// a `Transform`, and are not through `VideoEncoder`.
    described: bool,
    /// Whether the rav1e context has been flushed.
    flushed: bool,
}

/// One packet out of rav1e, and which frame it is.
struct Encoded {
    data: Vec<u8>,
    /// A key frame: a decoder can start here.
    key: bool,
    /// The geometry of the context that made it.
    dims: (usize, usize),
    /// The description of the frame it encodes, when the frame came in
    /// with one (the `VideoEncoder` path passes pictures, not buffers).
    input: Option<crate::metadata::Metadata>,
    /// The caller's number for that frame, when it came with one.
    id: Option<FrameId>,
}

impl Rav1eEncoder {
    /// Create a new rav1e encoder.
    ///
    /// The rav1e context itself is built from the first frame, because that is
    /// the first point at which the resolution is actually known.
    pub fn new(config: Rav1eConfig) -> Result<Self> {
        Ok(Self {
            context: None,
            dims: None,
            config,
            frame_count: 0,
            output: OutputArena::new(defaults::VIDEO_ENCODER_SLOT_COUNT)
                .with_min_slot_size(1024 * 1024),
            ready: std::collections::VecDeque::new(),
            inputs: InFlight::default(),
            ids: std::collections::BTreeMap::new(),
            sent: 0,
            described: false,
            flushed: false,
        })
    }

    fn build_config(config: &Rav1eConfig, width: usize, height: usize) -> Result<rav1e::Config> {
        let mut enc = rav1e::EncoderConfig {
            width,
            height,
            speed_settings: rav1e::config::SpeedSettings::from_preset(config.speed as u8),
            quantizer: config.quantizer,
            bitrate: config.bitrate as i32,
            time_base: rav1e::data::Rational::new(config.timebase_num, config.timebase_den),
            ..Default::default()
        };
        if config.low_latency {
            enc.low_latency = true;
            enc.speed_settings.rdo_lookahead_frames = 1;
        }
        if config.keyframe_interval > 0 {
            enc.max_key_frame_interval = config.keyframe_interval;
            // rav1e refuses a minimum above the maximum.
            enc.min_key_frame_interval = enc.min_key_frame_interval.min(config.keyframe_interval);
        }

        let cfg = rav1e::Config::new()
            .with_encoder_config(enc)
            .with_threads(0); // Auto-detect thread count

        Ok(cfg)
    }

    /// Ensure a context exists and matches `width`x`height`.
    ///
    /// On a resize, the old context is drained first so its lookahead is not
    /// silently lost — those packets join `ready`, ahead of anything the new
    /// context makes, and come out in order.
    fn ensure_context(&mut self, width: usize, height: usize) -> Result<()> {
        if self.dims == Some((width, height)) && self.context.is_some() {
            return Ok(());
        }

        if self.context.is_some() {
            tracing::debug!(
                "rav1e input resized {:?} -> {width}x{height}, rebuilding context",
                self.dims
            );
            self.drain_context()?;
        }

        let context = Self::build_config(&self.config, width, height)?
            .new_context()
            .map_err(|e| Error::Config(format!("Failed to create rav1e context: {:?}", e)))?;
        self.context = Some(context);
        self.dims = Some((width, height));
        // Frame numbers are the context's own, and start again with it.
        self.inputs.clear();
        self.ids.clear();
        self.sent = 0;
        self.flushed = false;
        Ok(())
    }

    /// Start over: a flush (a seek) left the stream the context was encoding.
    /// Its lookahead is of that stream, and a context drained at the end of
    /// the stream takes no more frames (#565), so the next frame builds a new
    /// one. What the old one made and nothing took is dropped with it.
    fn forget(&mut self) {
        self.context = None;
        self.dims = None;
        self.ready.clear();
        self.inputs.clear();
        self.ids.clear();
        self.sent = 0;
        self.flushed = false;
    }

    /// The context, or an error naming why there isn't one.
    fn context_mut(&mut self) -> Result<&mut rav1e::Context<u8>> {
        self.context
            .as_mut()
            .ok_or_else(|| Error::Element("Rav1eEncoder: no frame has been encoded yet".into()))
    }

    /// Get the configuration.
    pub fn config(&self) -> &Rav1eConfig {
        &self.config
    }

    /// Get the number of frames encoded.
    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// Copy one I420 frame into a rav1e frame and send it, then collect
    /// whatever packets that released into `ready`.
    ///
    /// Rows are read through the source's declared plane layout (#196), so a
    /// codec-owned strided frame needs no repack on the way in — rav1e's own
    /// planes have their own padding anyway, which is why this was already a
    /// row-by-row copy.
    ///
    /// `input` is what the frame's buffer said about it; it is kept until
    /// the packet that encodes this frame comes out, which with a lookahead
    /// is not now.
    fn encode_frame(
        &mut self,
        source: VideoFrameRef<'_>,
        input: Option<crate::metadata::Metadata>,
        id: Option<FrameId>,
    ) -> Result<()> {
        let (width, height) = (source.width as usize, source.height as usize);
        self.ensure_context(width, height)?;

        // Create rav1e frame
        let mut frame = self.context_mut()?.new_frame();

        let (Some(y_plane), Some(u_plane), Some(v_plane)) =
            (source.plane(0), source.plane(1), source.plane(2))
        else {
            return Err(Error::Element(format!(
                "Input buffer too small: {}x{} I420 does not fit in {} bytes",
                width,
                height,
                source.data.len()
            )));
        };

        for (index, src) in [y_plane, u_plane, v_plane].into_iter().enumerate() {
            for y in 0..src.rows {
                let dst_row = &mut frame.planes[index].rows_iter_mut().nth(y).unwrap();
                dst_row[..src.row_bytes].copy_from_slice(src.row(y));
            }
        }

        // Send frame to encoder
        self.context_mut()?
            .send_frame(frame)
            .map_err(|e| Error::Element(format!("rav1e send_frame failed: {:?}", e)))?;
        if let Some(input) = input {
            self.inputs.push(FrameId(self.sent), input);
            self.described = true;
        }
        if let Some(id) = id {
            self.ids.insert(self.sent, id);
        }
        self.sent += 1;

        self.receive(false)
    }

    /// Move every packet rav1e has finished into `ready`, each with the
    /// description of the frame it encodes. With `to_the_end`, after a
    /// `flush()`, until the encoder has nothing left.
    fn receive(&mut self, to_the_end: bool) -> Result<()> {
        let Some(dims) = self.dims else {
            return Ok(());
        };
        loop {
            match self.context_mut()?.receive_packet() {
                Ok(packet) => {
                    self.frame_count += 1;
                    let input = self.inputs.claim(FrameId(packet.input_frameno));
                    if input.is_none() && self.described {
                        // Every frame that went in was recorded under its
                        // number, so this is rav1e numbering them some
                        // other way than this code believes. The packet
                        // leaves unstamped; better known than silent.
                        tracing::warn!(
                            "rav1e: packet for frame {} matches no frame sent — \
                             it leaves without timestamps",
                            packet.input_frameno
                        );
                    }
                    self.ready.push_back(Encoded {
                        key: packet.frame_type == rav1e::prelude::FrameType::KEY,
                        dims,
                        input,
                        id: self.ids.remove(&packet.input_frameno),
                        data: packet.data,
                    });
                }
                // A frame was encoded and none is shown yet: ask again.
                Err(rav1e::EncoderStatus::Encoded) => continue,
                Err(rav1e::EncoderStatus::LimitReached) => return Ok(()),
                // Mid-stream this is "send more"; after a flush it is one
                // step of the drain.
                Err(rav1e::EncoderStatus::NeedMoreData) if to_the_end => continue,
                Err(rav1e::EncoderStatus::NeedMoreData) => return Ok(()),
                Err(e) => return Err(Error::Element(format!("rav1e encode failed: {:?}", e))),
            }
        }
    }

    /// Finish the current context: everything it still holds goes to
    /// `ready`. Nothing if no frame ever arrived.
    fn drain_context(&mut self) -> Result<()> {
        let Some(context) = self.context.as_mut() else {
            return Ok(());
        };
        context.flush();
        self.receive(true)
    }

    /// The packet at the head of `ready` as a buffer that says what it is.
    fn next_buffer(&mut self) -> Result<Option<Buffer>> {
        let Some(packet) = self.ready.front() else {
            return Ok(None);
        };
        // The slot first, the packet off the queue second: shed for want of
        // a slot, the packet is still there for the next call — a dropped
        // one would be a hole every later frame refers into.
        let mut slot = self.output.acquire(packet.data.len(), "rav1eencoder")?;
        let packet = self.ready.pop_front().expect("just looked at it");
        slot.data_mut()[..packet.data.len()].copy_from_slice(&packet.data);

        let mut metadata = packet.input.unwrap_or_default();
        // What came out, not what went in (#236): AV1 at this size, and a
        // sync point only where rav1e made a key frame. Every raw frame is a
        // sync point, so the input's flag says nothing about the packet.
        metadata.set_coded_video_dims(
            crate::format::VideoCodec::Av1,
            packet.dims.0 as u32,
            packet.dims.1 as u32,
        );
        metadata.flags = if packet.key {
            metadata
                .flags
                .insert(crate::metadata::BufferFlags::SYNC_POINT)
        } else {
            metadata
                .flags
                .remove(crate::metadata::BufferFlags::SYNC_POINT)
        };
        Ok(Some(Buffer::new(
            MemoryHandle::with_len(slot, packet.data.len()),
            metadata,
        )))
    }

    /// Hand the packets waiting in `ready` to `out`: the `VideoEncoder`
    /// shape. One copy each, from the `Vec` rav1e made into the slot — the
    /// `Vec` is rav1e's own, and there is no asking it to encode elsewhere.
    fn deliver(&mut self, out: &mut dyn PacketSink) -> Result<()> {
        while let Some(packet) = self.ready.front() {
            let Some(frame) = packet.id else {
                // A frame that came in as a buffer, not through the trait:
                // the two ways in are not for mixing on one encoder. The
                // packet is let go of, so that the error is this call's and
                // not every later one's.
                self.ready.pop_front();
                return Err(Error::Element(
                    "Rav1eEncoder: a packet for a frame that was not encoded through \
                     VideoEncoder — use it as an Element or through the trait, not both"
                        .into(),
                ));
            };
            let of = PacketOf {
                frame,
                keyframe: Some(packet.key),
            };
            out.copy(&packet.data, of)?;
            self.ready.pop_front();
        }
        Ok(())
    }
}

impl Transform for Rav1eEncoder {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    // No admission control on the input: rav1e holds a lookahead window,
    // so a skipped frame is not a skipped *output* — it desynchronises the
    // whole window. The output copy is shed instead.
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        let input = buffer.as_bytes();
        let pts = buffer.metadata().pts.nanos();

        // Geometry travels in-band. There is no constructor size to fall back
        // on, deliberately: a stale one would silently encode the wrong
        // rectangle the moment a scaler appeared upstream (#38).
        let (width, height) = buffer.metadata().video_dims().ok_or_else(|| {
            Error::Element(
                "Rav1eEncoder: buffer carries no video dimensions. Geometry travels \
                 in-band — set Metadata::set_video_dims() upstream, or insert an element \
                 that does (VideoScale, VideoConvert, a device source)."
                    .into(),
            )
        })?;

        // Geometry and plane layout both come from the buffer.
        let layout = buffer.metadata().plane_layout().ok_or_else(|| {
            Error::Element("Rav1eEncoder: buffer declares no plane layout".into())
        })?;
        let source = VideoFrameRef {
            width,
            height,
            format: crate::elements::codec::common::PixelFormat::I420,
            pts: pts as i64,
            data: input,
            layout,
        };

        self.encode_frame(source, Some(buffer.metadata().clone()), None)?;
        // One buffer per call is what this trait returns. rav1e gives one
        // packet per frame once its lookahead is full, so `ready` holds more
        // than one only after a resize drained the old context — and then
        // it empties at `flush`, in order.
        self.next_buffer().map(Output::from)
    }

    fn flush(&mut self) -> Result<Output> {
        Output::drain(|| self.flush_one())
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::cpu_intensive() // Pure Rust, memory-safe, CPU intensive
    }

    /// A flushing seek starts the encoder over (#565): the next frame builds
    /// a new context.
    fn handle_downstream_event(
        &mut self,
        event: crate::event::Event,
    ) -> Option<crate::event::Event> {
        if matches!(event, crate::event::Event::FlushStart) {
            self.forget();
        }
        Some(event)
    }
}

impl Rav1eEncoder {
    /// One buffer of what is still held; `None` when there is no more.
    fn flush_one(&mut self) -> Result<Option<Buffer>> {
        // rav1e buffers frames for lookahead; without draining here the
        // tail of the stream is silently lost at EOS. `flush` calls this
        // until it returns None.
        if !self.flushed {
            self.flushed = true;
            self.drain_context()?;
        }
        self.next_buffer()
    }
}

impl Drop for Rav1eEncoder {
    fn drop(&mut self) {
        // Flush is called automatically, but we ignore remaining packets
        let _ = self.drain_context();
    }
}

impl VideoEncoder for Rav1eEncoder {
    fn codec(&self) -> crate::format::VideoCodec {
        crate::format::VideoCodec::Av1
    }

    fn encode(
        &mut self,
        frame: VideoFrameRef<'_>,
        id: FrameId,
        out: &mut dyn PacketSink,
    ) -> Result<()> {
        // Validate frame format
        if frame.format != PixelFormat::I420 {
            return Err(Error::InvalidCaps(format!(
                "Rav1eEncoder only supports I420, got {:?}",
                frame.format
            )));
        }

        // No config dimensions to disagree with: the frame is authoritative,
        // and ensure_context rebuilds if it differs from the last one.
        // Nothing comes out while rav1e is still filling its lookahead.
        self.encode_frame(frame, None, Some(id))?;
        self.deliver(out)
    }

    fn flush(&mut self, out: &mut dyn PacketSink) -> Result<()> {
        self.drain_context()?;
        self.deliver(out)
    }

    fn reset(&mut self) {
        self.forget();
    }

    fn accepts_strided_input(&self) -> bool {
        // The copy into rav1e's own planes is row-by-row through
        // `VideoFrameRef::plane`.
        true
    }

    fn has_pending(&self) -> bool {
        // rav1e may have frames in lookahead buffer
        // We can't easily query this, so assume true if we've sent any frames
        self.frame_count > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rav1e_config_builder() {
        let config = Rav1eConfig::default().speed(8).quantizer(150).framerate(60);

        assert_eq!(config.speed, 8);
        assert_eq!(config.quantizer, 150);
        assert_eq!(config.timebase_den, 60);
    }

    /// #38: the encoder takes its geometry from the frame, and says so when
    /// the frame does not carry any.
    #[test]
    fn geometry_comes_from_the_buffer_not_the_config() {
        use crate::buffer::MemoryHandle;
        use crate::memory::SharedArena;
        use crate::metadata::Metadata;

        const W: u32 = 64;
        const H: u32 = 64;
        let frame_size = (W * H) as usize * 3 / 2;

        let mut encoder = Rav1eEncoder::new(Rav1eConfig::default().speed(10)).unwrap();

        // A frame with no declared geometry is an error, not a guess.
        let arena = SharedArena::new(frame_size, 4).unwrap();
        let bare = Buffer::new(
            MemoryHandle::with_len(arena.acquire().unwrap(), frame_size),
            Metadata::from_sequence(0),
        );
        let err = encoder.transform(bare).unwrap_err();
        assert!(
            err.to_string().contains("no video dimensions"),
            "expected a geometry complaint, got: {err}"
        );

        // With geometry in-band, it builds its context from the frame.
        let mut metadata = Metadata::from_sequence(1);
        metadata.set_video_dims(W, H, crate::format::PixelFormat::I420);
        let described = Buffer::new(
            MemoryHandle::with_len(arena.acquire().unwrap(), frame_size),
            metadata,
        );
        encoder
            .transform(described)
            .expect("encode with in-band dims")
            .into_single();
        assert_eq!(encoder.dims, Some((W as usize, H as usize)));
    }

    /// `count` frames of `side`×`side` I420, stamped 40 ms apart from
    /// `first` on: a picture that drifts a little, so nothing in it reads
    /// as a scene cut.
    fn frames(side: u32, first: u64, count: u64) -> Vec<Buffer> {
        use crate::clock::ClockTime;
        use crate::memory::SharedArena;
        use crate::metadata::Metadata;

        let size = (side * side) as usize * 3 / 2;
        let arena = SharedArena::new(size, count as usize).unwrap();
        (first..first + count)
            .map(|n| {
                let mut slot = arena.acquire().unwrap();
                for (i, byte) in slot.data_mut()[..size].iter_mut().enumerate() {
                    *byte = ((i as u64 % side as u64) * 2 + n) as u8;
                }
                let mut metadata = Metadata::from_sequence(n)
                    .with_pts(ClockTime::from_millis(1_000 + n * 40))
                    .with_duration(ClockTime::from_millis(40));
                metadata.set_video_dims(side, side, crate::format::PixelFormat::I420);
                // What every raw frame says of itself, and no packet may
                // repeat on its behalf.
                metadata.flags = metadata
                    .flags
                    .insert(crate::metadata::BufferFlags::SYNC_POINT);
                Buffer::new(MemoryHandle::with_len(slot, size), metadata)
            })
            .collect()
    }

    /// Everything the encoder makes of `input`, in the order it leaves:
    /// what `process` returned on the way, then the `flush` drain.
    fn encode_all(encoder: &mut Rav1eEncoder, input: Vec<Buffer>) -> (Vec<Buffer>, usize) {
        let mut out = Vec::new();
        for buffer in input {
            out.extend(encoder.transform(buffer).unwrap().into_single());
        }
        let before_flush = out.len();
        for buffer in Transform::flush(encoder).unwrap() {
            out.push(buffer);
        }
        (out, before_flush)
    }

    /// After a seek the encoder takes frames again, and the end of stream
    /// drains them and none from before it (#565, #832). A seek back from the
    /// end finds a drained context, which refuses frames from then on.
    #[test]
    fn a_seek_starts_the_encoder_over() {
        for from_the_end in [false, true] {
            let mut encoder = Rav1eEncoder::new(Rav1eConfig::default().speed(10)).unwrap();
            for buffer in frames(64, 0, 6) {
                encoder.transform(buffer).unwrap();
            }
            if from_the_end {
                let _ = Transform::flush(&mut encoder).unwrap();
            }
            assert!(
                Transform::handle_downstream_event(&mut encoder, crate::event::Event::FlushStart)
                    .is_some()
            );

            let (out, _) = encode_all(&mut encoder, frames(64, 100, 6));
            let sequences: Vec<u64> = out.iter().map(|b| b.metadata().sequence).collect();
            assert_eq!(sequences, (100..106).collect::<Vec<u64>>());
        }
    }

    /// Low latency is a packet out for (nearly) every frame in, in order:
    /// what a live viewer needs, and what the default — tens of frames of
    /// lookahead, reordered — cannot give.
    #[test]
    fn low_latency_does_not_hold_frames_back() {
        let held_at_the_end = |low_latency: bool| {
            let mut encoder =
                Rav1eEncoder::new(Rav1eConfig::default().speed(10).low_latency(low_latency))
                    .unwrap();
            let (out, before_flush) = encode_all(&mut encoder, frames(64, 0, 24));
            assert_eq!(out.len(), 24);
            let stamps: Vec<_> = out.iter().map(|b| b.metadata().pts).collect();
            assert!(stamps.is_sorted(), "{stamps:?}");
            24 - before_flush
        };
        // One frame of lookahead, and the few rav1e's scene detection reads
        // ahead whatever it is told: a handful, not most of a second.
        let (live, default) = (held_at_the_end(true), held_at_the_end(false));
        assert!(live <= 5, "low latency held {live} of 24 frames to the end");
        assert!(
            default >= 2 * live,
            "default held {default}, low latency {live}"
        );
    }

    /// #354: a packet is described by the frame it encodes. rav1e looks
    /// ahead, so the packet that comes out while frame N goes in is the
    /// encoding of an earlier one; stamped with N's metadata — which is what
    /// cloning the input's did — the whole stream was late by the lookahead,
    /// every packet called itself a keyframe (every raw frame is a sync
    /// point), and all of it was labelled raw video.
    #[test]
    fn a_packet_carries_the_description_of_the_frame_it_encodes() {
        use crate::format::{MediaFormat, VideoCodec};

        const COUNT: u64 = 60;
        let mut encoder = Rav1eEncoder::new(Rav1eConfig::default().speed(10)).unwrap();
        let (out, before_flush) = encode_all(&mut encoder, frames(64, 0, COUNT));

        assert_eq!(out.len() as u64, COUNT, "one packet per frame");
        // The case the bug lived in: packets leaving while later frames
        // arrive. (If rav1e ever held all sixty back, this test would be
        // checking only the drain.)
        assert!(
            (1..COUNT as usize).contains(&before_flush),
            "{before_flush} packets left before the flush"
        );
        for (n, buffer) in out.iter().enumerate() {
            let meta = buffer.metadata();
            assert_eq!(meta.pts.nanos() / 1_000_000, 1_000 + n as u64 * 40, "#{n}");
            assert_eq!(meta.sequence, n as u64, "#{n}");
            assert_eq!(meta.duration.nanos() / 1_000_000, 40, "#{n}");
            assert_eq!(meta.format, Some(MediaFormat::Video(VideoCodec::Av1)));
            assert_eq!(meta.coded_video_dims(), Some((64, 64)));
            assert_eq!(meta.video_dims(), None, "no planes in a bitstream");
            assert_eq!(
                meta.is_keyframe(),
                n == 0,
                "#{n}: only the first is a key frame"
            );
        }
    }

    /// A resize ends one rav1e context and starts another. What the old one
    /// still held leaves first, in order, described as what it was — it
    /// used to wait for the end of the stream, behind everything the new
    /// context made.
    #[test]
    fn a_resize_keeps_the_packets_in_order_and_starts_with_a_key_frame() {
        let mut encoder = Rav1eEncoder::new(Rav1eConfig::default().speed(10)).unwrap();
        let mut input = frames(64, 0, 10);
        input.extend(frames(32, 10, 10));
        let (out, _) = encode_all(&mut encoder, input);

        assert_eq!(out.len(), 20);
        for (n, buffer) in out.iter().enumerate() {
            let meta = buffer.metadata();
            assert_eq!(meta.sequence, n as u64, "in the order they went in");
            let side = if n < 10 { 64 } else { 32 };
            assert_eq!(meta.coded_video_dims(), Some((side, side)), "#{n}");
            assert_eq!(meta.is_keyframe(), n == 0 || n == 10, "#{n}");
        }
    }

    /// One buffer leaves per call, and rav1e releases packets in bursts —
    /// a mini-GOP at a time, and a whole lookahead's worth when a resize
    /// ends a context. Neither is a delay that stays: a burst is followed
    /// by as many calls that release nothing, and the tail of the old
    /// context leaves while the new one is still filling its lookahead.
    #[test]
    fn a_resize_leaves_no_standing_backlog() {
        let mut encoder = Rav1eEncoder::new(Rav1eConfig::default().speed(10)).unwrap();
        let mut input = frames(64, 0, 80);
        input.extend(frames(32, 80, 80));
        let mut waiting = Vec::new();
        let mut left = Vec::new();
        for buffer in input {
            left.push(encoder.transform(buffer).unwrap().into_single().is_some());
            waiting.push(encoder.ready.len());
        }
        let most = |calls: std::ops::Range<usize>| waiting[calls].iter().copied().max().unwrap();
        let steady = most(40..80);
        assert!(steady < 8, "a mini-GOP's worth at most: {waiting:?}");
        assert!(most(80..100) > steady, "the resize did release a tail");
        assert_eq!(most(120..160), steady, "and it is gone: {waiting:?}");
        // No call goes without a buffer once the stream is under way, on
        // either side of the resize or across it.
        assert!(left[40..].iter().all(|out| *out), "{left:?}");
    }

    /// `keyframe_interval` is the longest a decoder joining the stream has
    /// to wait, and the flag is on exactly those packets.
    #[test]
    fn key_frames_come_at_the_interval_asked_for() {
        let config = Rav1eConfig::default().speed(10).keyframe_interval(20);
        let mut encoder = Rav1eEncoder::new(config).unwrap();
        let (out, _) = encode_all(&mut encoder, frames(64, 0, 60));
        let keys: Vec<u64> = out
            .iter()
            .filter(|buffer| buffer.metadata().is_keyframe())
            .map(|buffer| buffer.metadata().sequence)
            .collect();
        assert_eq!(keys, [0, 20, 40]);
    }

    /// The other way in: behind `EncoderElement`, through `VideoEncoder`.
    /// The wrapper used to be handed bytes and nothing else, so it stamped
    /// each packet from the frame going in — late by the lookahead — and
    /// could not call any AV1 packet a keyframe (#376). The encoder now
    /// says which frame a packet is, and the wrapper puts that frame's
    /// description on it.
    #[test]
    fn behind_the_wrapper_a_packet_is_still_its_own_frames() {
        use crate::element::{Output, Transform};
        use crate::elements::codec::EncoderElement;
        use crate::format::{MediaFormat, VideoCodec};

        const COUNT: u64 = 60;
        let encoder = Rav1eEncoder::new(Rav1eConfig::default().speed(10)).unwrap();
        let mut element = EncoderElement::new(encoder);
        let mut out = Vec::new();
        let mut during = 0;
        let collect = |output: Output, out: &mut Vec<Buffer>| match output {
            Output::None => {}
            Output::Single(buffer) => out.push(buffer),
            Output::Multiple(buffers) => out.extend(buffers),
        };
        for frame in frames(64, 0, COUNT) {
            collect(element.transform(frame).unwrap(), &mut out);
            during = out.len();
        }
        // One call, everything that was left.
        collect(element.flush().unwrap(), &mut out);
        assert!(matches!(element.flush().unwrap(), Output::None));

        assert_eq!(out.len() as u64, COUNT);
        assert!(
            (1..COUNT as usize).contains(&during),
            "{during} packets left before the flush: the lookahead case"
        );
        for (n, buffer) in out.iter().enumerate() {
            let meta = buffer.metadata();
            assert_eq!(meta.pts.nanos() / 1_000_000, 1_000 + n as u64 * 40, "#{n}");
            assert_eq!(meta.sequence, n as u64, "#{n}");
            assert_eq!(meta.format, Some(MediaFormat::Video(VideoCodec::Av1)));
            assert_eq!(meta.coded_video_dims(), Some((64, 64)));
            assert_eq!(meta.is_keyframe(), n == 0, "#{n}");
        }
    }

    #[test]
    fn test_rav1e_config_clamp() {
        let config = Rav1eConfig::default().speed(100).quantizer(500);

        assert_eq!(config.speed, 10); // Clamped to max
        assert_eq!(config.quantizer, 255); // Clamped to max
    }
}
