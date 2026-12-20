//! VA-API hardware video decode (#193).
//!
//! Implements [`Transform`] directly, per the #160 codec-surface rule: a
//! wrapper cannot carry the input access unit's PTS and metadata through to
//! the frame it becomes, and that is the whole job of a decoder element.
//!
//! # What the hardware costs
//!
//! Decode itself moves to the GPU's fixed-function video engine, so the CPU
//! cost of a frame collapses to the readback — a plane copy out of the
//! linear frame the driver rendered into ([`VaFrame`]). That copy is the
//! reason the frames are pipeline-owned and linear: a driver-allocated
//! surface comes back tiled, and de-tiling on the CPU would give most of
//! the saving straight back.
//!
//! # Probe, then fall back
//!
//! [`VaapiDecoder::open`] (and `vp9()`, `vp8()`, `h264()`, which call it)
//! returns `Err` unless a display opens *and* advertises decode for the
//! codec. Callers are expected to fall back to
//! the software decoder on that error rather than treating it as fatal —
//! which codecs are available depends on the driver package, not just the
//! hardware (see [`crate::gpu::vaapi`]).

use std::collections::VecDeque;

use cros_codecs::Resolution;
use cros_codecs::backend::vaapi::decoder::VaapiDecodedHandle;
use cros_codecs::decoder::stateless::h264::H264;
use cros_codecs::decoder::stateless::vp8::Vp8;
use cros_codecs::decoder::stateless::vp9::Vp9;
use cros_codecs::decoder::stateless::{DecodeError, StatelessDecoder, StatelessVideoDecoder};
use cros_codecs::decoder::{BlockingMode, DecodedHandle, DecoderEvent};

use crate::buffer::{Buffer, MemoryHandle};
use crate::clock::ClockTime;
use crate::element::{Output, Transform};
use crate::error::{Error, Result};
use crate::event::Event;
use crate::format::{PixelFormat, PlaneLayout};
use crate::gpu::Codec;
use crate::gpu::vaapi::{VaDisplay, VaFrame, VaFrameFormat, VaFramePool};
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::Metadata;

use super::common::{FrameId, InFlight, SegmentClip};

/// How many decoded frames the pipeline may hold on top of what the codec
/// needs for its own references.
///
/// `StreamInfo::min_num_frames` covers references only. A frame is still
/// pinned while it travels the pipeline, so a pool sized to the codec's
/// minimum starves the decoder the moment anything downstream holds one.
const PIPELINE_FRAMES: usize = 6;

/// Cap on access units awaiting a decoded frame.
///
/// The same bound `Dav1dDecoder` uses. A decoder that reorders can hold
/// several AUs' metadata; an unbounded queue would grow without limit on a
/// stream that never produces output.
const MAX_PENDING_METADATA: usize = 64;

/// Cap on access units the decoder has not been able to swallow yet.
///
/// A stall is normally one `NotEnoughOutputBuffers` cleared by the next
/// `drain_events`, so this is never approached in a healthy pipeline. It is
/// a bound rather than an unbounded queue because the alternative to failing
/// is silently growing, and it is deliberately *not* handled by dropping:
/// a skipped access unit is a reference frame the decoder never sees, and
/// everything after it decodes wrong until the next keyframe.
///
/// When it fills because a pool of travelling frames is dry, the pool grows
/// instead of the run ending, up to [`MAX_POOL_GROWTH`] times what the budget
/// sized (#664, `VaapiDecoder::make_room`). A flush grows it the same way for
/// whatever is still queued, however little (#728).
const MAX_PENDING_INPUT: usize = 8;

/// The most a pool of travelling frames may grow to, as a multiple of what
/// the budget sized, when something downstream keeps more frames than the
/// graph declares (#664). A consumer that never lets a frame go would
/// otherwise grow it until memory ran out.
const MAX_POOL_GROWTH: usize = 2;

/// How many times an access unit may make no progress before its tail is
/// abandoned.
///
/// `decode` returning `Ok(0)` without an error is not something the wired
/// codecs do — VP9 reports the whole bitstream consumed, H.264 at least one
/// NAL unit — so this is a spin guard, not a code path with a purpose.
const MAX_ZERO_PROGRESS: u32 = 2;

/// Consecutive undecodable access units tolerated before giving up.
///
/// Matches `H264Decoder`'s policy for `dsRefLost`: after a seek into an
/// open GOP the leading pictures reference frames that were never decoded,
/// and refusing them is correct behaviour, not failure. Erring only after a
/// long run of them keeps a corrupt stream from looping forever.
const MAX_CONSECUTIVE_REFUSALS: u32 = 300;

/// The decoded-frame handle every codec's decoder produces.
///
/// All of them share one backend, so the handle type does not vary with the
/// codec — which is what lets one element drive any of them through a
/// trait object.
type Handle = std::rc::Rc<std::cell::RefCell<VaapiDecodedHandle<VaFrame>>>;

/// One access unit and how far into it the decoder has got.
struct PendingAu {
    buffer: Buffer,
    offset: usize,
    /// How many times in a row `decode` reported no progress on it.
    zero_progress: u32,
}

/// What [`drive_input`] managed to do with the queue.
#[derive(Debug, PartialEq, Eq)]
enum DriveOutcome {
    /// Every queued access unit was consumed.
    Drained,
    /// The decoder could take no more for now; the queue front is where to
    /// resume. Not an error: the caller drains events and tries again.
    Stalled,
}

/// Feed queued access units to `decode`, front first, until one stalls.
///
/// Split out from the element so the offset and queue bookkeeping — which is
/// where all three of the data-loss bugs lived — can be tested without a GPU.
/// `decode` is the raw call: bytes and PTS in, bytes-consumed out.
fn drive_input<F>(
    pending: &mut VecDeque<PendingAu>,
    refusals: &mut u32,
    mut decode: F,
) -> Result<DriveOutcome>
where
    F: FnMut(&[u8], u64) -> std::result::Result<usize, DecodeError>,
{
    while let Some(au) = pending.front_mut() {
        let pts = au.buffer.metadata().pts.nanos();
        let data = au.buffer.as_bytes();
        if au.offset >= data.len() {
            pending.pop_front();
            continue;
        }

        match decode(&data[au.offset..], pts) {
            Ok(0) => {
                au.zero_progress += 1;
                if au.zero_progress < MAX_ZERO_PROGRESS {
                    // Give it one more chance after the caller drains events;
                    // treating it as a stall keeps the unit queued.
                    return Ok(DriveOutcome::Stalled);
                }
                let left = data.len() - au.offset;
                tracing::warn!(
                    "vaapi: decoder made no progress on {left} bytes of an access unit;                      abandoning its tail"
                );
                pending.pop_front();
            }
            Ok(consumed) => {
                // Advance *before* anything can return: the whole first bug
                // was reporting a stall while forgetting how far we had got,
                // so the already-consumed prefix was submitted again.
                au.offset += consumed;
                au.zero_progress = 0;
                *refusals = 0;
                if au.offset >= data.len() {
                    pending.pop_front();
                }
            }
            Err(DecodeError::CheckEvents) | Err(DecodeError::NotEnoughOutputBuffers(_)) => {
                // Back-pressure, not failure. The failing call consumed
                // nothing, so resuming at `offset` re-offers exactly the unit
                // that was refused — which is what the trait asks for.
                return Ok(DriveOutcome::Stalled);
            }
            Err(e @ DecodeError::ParseFrameError(_)) => {
                // An access unit the parser cannot make sense of. After a
                // seek into an open GOP that is expected, not broken, so it
                // is skipped like `H264Decoder` skips a lost reference —
                // fatal only if it never stops.
                *refusals += 1;
                if *refusals >= MAX_CONSECUTIVE_REFUSALS {
                    return Err(Error::Element(format!(
                        "vaapi: {MAX_CONSECUTIVE_REFUSALS} consecutive access units                          could not be parsed; last error: {e}"
                    )));
                }
                if refusals.is_power_of_two() {
                    tracing::warn!("vaapi: skipping an unparseable access unit ({e})");
                }
                pending.pop_front();
            }
            Err(e) => return Err(Error::Element(format!("vaapi: decode failed: {e}"))),
        }
    }
    Ok(DriveOutcome::Drained)
}

/// How many frames the pool holds: the codec's references, plus what the
/// pipeline may hold.
///
/// When the frames themselves travel (a dma-buf link), the pipeline holds
/// as many as the executor's budget says the graph downstream can, the same
/// count every other output arena follows (#575). A fixed six ran out
/// before a 16-deep link filled, so the decoder never felt back-pressure,
/// its input queue reached `MAX_PENDING_INPUT`, and the run ended. With a
/// readback copy a frame is back in the pool once copied, and six covers
/// the decoder's own lag.
///
/// Not clamped by memory as an arena is (#575, before review). An arena
/// that runs out sheds a buffer; a decoder whose pool runs out cannot
/// decline its input, so a pool smaller than the graph downstream is the
/// failure this exists to remove. (A pool of travelling frames that runs dry
/// all the same grows, `VaapiDecoder::make_room`, but only once its input
/// queue has filled: a stall that many frames long, #664; or in a flush, for
/// what is queued at the end of the stream, #728.) An 8K NV12 frame is
/// 50 MB: the arenas' 512 MiB ceiling affords ten, fewer than a default
/// link holds. Past that ceiling the cost is said once
/// ([`pool_size_warning`]): a smaller `channel_capacity` lowers it.
fn pool_size(references: usize, frames_travel: bool, budget: Option<OutputBudget>) -> usize {
    let pipeline = match budget {
        Some(budget) if frames_travel => budget.slots().max(PIPELINE_FRAMES),
        _ => PIPELINE_FRAMES,
    };
    references + pipeline
}

/// What to say about a pool of `frames` frames of `frame_bytes`, when it
/// costs more than an output arena may.
fn pool_size_warning(frames: usize, frame_bytes: usize) -> Option<String> {
    let bytes = frames.saturating_mul(frame_bytes);
    (bytes > crate::memory::defaults::MAX_OUTPUT_ARENA_BYTES).then(|| {
        format!(
            "vaapidec: {frames} surfaces of {} MiB ({} MiB) are reserved, as many as the \
             graph downstream can hold; a smaller channel_capacity lowers that",
            frame_bytes >> 20,
            bytes >> 20
        )
    })
}

/// How many frame slots a flush's spill gets (#731): one for every frame
/// the flush can still hand over — each holds a frame of the pool, or is to
/// come of an access unit in the queue — but no more than an output arena
/// may cost ([`MAX_OUTPUT_ARENA_BYTES`](crate::memory::defaults::MAX_OUTPUT_ARENA_BYTES)).
/// An explicit slot count is not clamped by the arena, so the cap is here;
/// past it the flush hands over what it has.
fn spill_slots(pool_frames: usize, frame_bytes: usize) -> usize {
    let affordable = (crate::memory::defaults::MAX_OUTPUT_ARENA_BYTES / frame_bytes.max(1)).max(1);
    (pool_frames + MAX_PENDING_INPUT).min(affordable)
}

/// How many frames a dry pool grows to, or `None` when it may not grow
/// (#664).
///
/// Only a pool of travelling frames grows: with a readback copy a frame is
/// back in the pool once copied, so nothing downstream can keep one. It must
/// also be sized (the geometry is known), have no frame free, and be under
/// `cap`. It grows by the input queue's depth, so every access unit waiting
/// there can be decoded, and never past `cap`.
fn grow_to(frames: usize, free: usize, frames_travel: bool, cap: usize) -> Option<usize> {
    (frames_travel && frames > 0 && free == 0 && frames < cap)
        .then(|| (frames + MAX_PENDING_INPUT).min(cap))
}

/// A hardware video decoder, whatever codec it was built for.
pub struct VaapiDecoder {
    decoder: Box<dyn StatelessVideoDecoder<Handle = Handle>>,
    codec: Codec,
    pool: VaFramePool,
    /// What [`pool_size`] asked for at the last
    /// [`resize_pool`](Self::resize_pool). A dry pool of travelling frames
    /// grows to [`MAX_POOL_GROWTH`] times it, no further (#664).
    pool_target: usize,
    /// Output arena for the readback copy.
    output: OutputArena,
    /// A second readback arena, there only while a flush drains (#731).
    ///
    /// The drain keeps every frame it is handed until it returns, so each
    /// frame of a flush needs a slot of its own at once, while the frames
    /// still downstream keep theirs. A frame that finds `output` full takes a
    /// slot here instead. Built on the first such frame, with a slot for
    /// every frame the flush can still hand over, and dropped when the drain
    /// ends; the frames it handed over keep their slots alive.
    flush_spill: Option<OutputArena>,
    /// What the executor said the graph downstream can hold. The readback
    /// arena follows it, and so does the frame pool when the frames
    /// themselves travel (dma-buf, #575).
    budget: Option<OutputBudget>,
    /// Input metadata awaiting the frame it becomes, oldest first.
    pending_meta: InFlight,
    /// Frames the decoder has finished but we have not emitted yet.
    ready: VecDeque<Handle>,
    /// Access units the decoder has not finished swallowing, oldest first.
    ///
    /// A single slot is not enough: while one unit is stalled the executor
    /// keeps delivering, and there is nowhere to hand a buffer back to — the
    /// only recoverable error the executor knows, `PoolExhausted`, makes it
    /// *shed* the buffer, which for a decoder is the one thing that must
    /// never happen.
    pending_input: VecDeque<PendingAu>,
    /// Consecutive access units the decoder refused to parse.
    refusals: u32,
    /// Whether the end-of-stream drain has already been asked for this cycle.
    eos_drained: bool,
    /// Bits per sample the newest VP9 keyframe or intra-only frame declared
    /// (#665); 8 for the other codecs, whose 8-bit profiles are the only
    /// ones the crate decodes.
    ///
    /// Read from the bitstream because the decoder cannot say: its
    /// `stream_info` reports `NV12` whatever the stream is. A frame that
    /// changes the depth also changes the decoder's negotiation (profile and
    /// depth are part of it), so it is the unit in flight when
    /// `FormatChanged` arrives, and [`resize_pool`](Self::resize_pool) reads
    /// the depth it left here.
    stream_depth: u8,
    /// Whether the display decodes 10-bit VP9 (Profile 2) into P010; false
    /// for the other codecs. A GPU that decodes VP9 Profile 0 alone still
    /// opens a VP9 decoder.
    ten_bit: bool,
    /// Geometry and format of the last emitted frame; a change resets the
    /// arena.
    last_shape: Option<(u32, u32, PixelFormat)>,
    /// What the downstream link negotiated, once the executor has said.
    negotiated: Option<crate::memory::MemoryType>,
    clip: SegmentClip,
    frames_out: u64,
}

// SAFETY: `cros-codecs` keeps `Rc<Context>` internally, so the decoder is
// not `Send` by inference. It is owned entirely by one element task, never
// shared, and never touched from another thread — the same justification
// (and the same shape) as `VpxDecoder`'s FFI context.
unsafe impl Send for VaapiDecoder {}

impl VaapiDecoder {
    /// A hardware VP9 decoder, or the reason there isn't one.
    pub fn vp9() -> Result<Self> {
        Self::open(Codec::Vp9)
    }

    /// A hardware VP8 decoder, or the reason there isn't one.
    pub fn vp8() -> Result<Self> {
        Self::open(Codec::Vp8)
    }

    /// A hardware H.264 decoder, or the reason there isn't one.
    ///
    /// Note that H.264 is absent from patent-free driver builds even on
    /// hardware that has the engine — the error says so when that is why.
    pub fn h264() -> Result<Self> {
        Self::open(Codec::H264)
    }

    /// Open the hardware decoder for `codec`, or explain why it is
    /// unavailable.
    ///
    /// Every failure here is a reason to use the software decoder instead,
    /// not a reason to stop: no DRM device, no driver, or a driver built
    /// without this codec.
    ///
    /// Every decoder runs on the process's one VA display
    /// ([`VaDisplay::open`]), whichever thread builds it (#733).
    pub fn open(codec: Codec) -> Result<Self> {
        let display = VaDisplay::open().ok_or_else(|| {
            Error::Element(
                "vaapi: no VA display (no DRM render node, or no driver installed)".into(),
            )
        })?;
        Self::with_display(&display, codec)
    }

    /// Whether this decoder decodes a stream `bit_depth` bits a sample deep.
    ///
    /// Eight always. Ten for VP9 where the GPU decodes Profile 2, into P010
    /// (#201). A GPU that decodes VP9 Profile 0 alone opens a VP9 decoder all
    /// the same, and a 10-bit stream then fails at its first keyframe, so a
    /// caller that knows the stream is deep asks this before choosing the
    /// GPU over software.
    pub fn decodes_bit_depth(&self, bit_depth: u8) -> bool {
        match bit_depth {
            8 => true,
            10 => self.ten_bit,
            _ => false,
        }
    }

    /// Build a decoder on an already-open display.
    fn with_display(display: &VaDisplay, codec: Codec) -> Result<Self> {
        if !display.supports_decode(codec) {
            return Err(Error::Element(format!(
                "vaapi: {} decodes {:?}, not {codec} — falling back to software. \
                 Which codecs a driver offers is a packaging decision as much as a \
                 hardware one: patent-free builds omit H.264 and HEVC on silicon that \
                 has the engines. `vainfo` is the ground truth",
                display.vendor(),
                display.decodable(),
            )));
        }

        // Advertising a profile and building a config for it are different
        // questions, and only the second one is the one the decoder needs
        // answered. Asking it here keeps a driver that reports optimistically
        // from failing at the first frame instead of at construction, where a
        // caller can still choose software.
        if !display.decode_config_works(codec) {
            return Err(Error::Element(format!(
                "vaapi: {} advertises {codec} decode but will not create a config for it \
                 — falling back to software",
                display.vendor(),
            )));
        }

        // Not a question about `codec`: whatever we ask for, `VaapiBackend::new`
        // builds its init config from a hardcoded H.264 profile and panics if
        // the driver has none. A library must not abort its caller's process,
        // so ask first and hand back the fallback Err every caller here already
        // knows how to handle. Remove when #200 lands upstream.
        if codec != Codec::H264 && !display.supports_backend_init() {
            return Err(Error::Element(format!(
                "vaapi: {} decodes {codec}, but has no H.264 decode config and \
                 cros-codecs initialises every backend with one (#200) — falling back \
                 to software. RPM Fusion's intel-media-driver-freeworld carries the \
                 codecs a patent-free driver build omits",
                display.vendor(),
            )));
        }

        let init = |e| Error::Element(format!("vaapi: {codec} decoder init failed: {e:?}"));
        let decoder: Box<dyn StatelessVideoDecoder<Handle = Handle>> = match codec {
            Codec::Vp9 => Box::new(
                StatelessDecoder::<Vp9, _>::new_vaapi(display.handle(), BlockingMode::NonBlocking)
                    .map_err(init)?,
            ),
            Codec::H264 => Box::new(
                StatelessDecoder::<H264, _>::new_vaapi(display.handle(), BlockingMode::NonBlocking)
                    .map_err(init)?,
            ),
            Codec::Vp8 => Box::new(
                StatelessDecoder::<Vp8, _>::new_vaapi(display.handle(), BlockingMode::NonBlocking)
                    .map_err(init)?,
            ),
            // HEVC is absent on purpose, not unfinished: `cros-codecs`'
            // `h265` feature does not compile against its published release
            // (its constructor takes `Rc<Display>` where the backend wants
            // `Arc`, #200), and a type error is not something a runtime probe
            // can fall back from. Enabling it would break the build for every
            // consumer rather than only degrade it (#202).
            Codec::H265 => {
                return Err(Error::Element(
                    "vaapi: HEVC hardware decode is not built — cros-codecs' h265 \
                     feature does not compile against its published release (#200)"
                        .into(),
                ));
            }
            other => {
                return Err(Error::Element(format!(
                    "vaapi: no hardware decoder wired for {other} yet"
                )));
            }
        };

        Ok(Self {
            decoder,
            codec,
            pool: VaFramePool::new(
                Resolution::from((0, 0)),
                Resolution::from((0, 0)),
                VaFrameFormat::Nv12,
            ),
            pool_target: 0,
            output: OutputArena::new(defaults::VIDEO_DECODER_SLOT_COUNT),
            flush_spill: None,
            pending_meta: InFlight::new(MAX_PENDING_METADATA),
            ready: VecDeque::new(),
            pending_input: VecDeque::new(),
            refusals: 0,
            eos_drained: false,
            stream_depth: 8,
            ten_bit: codec == Codec::Vp9 && display.decodes_ten_bit(codec),
            last_shape: None,
            negotiated: None,
            budget: None,
            clip: SegmentClip::default(),
            frames_out: 0,
        })
    }

    /// Re-size the frame pool from what the decoder now says about the
    /// stream.
    fn resize_pool(&mut self) -> Result<()> {
        let Some(info) = self.decoder.stream_info() else {
            return Ok(());
        };
        // The frames are ours, so their format is ours to choose — and the
        // decoder's `info.format` is no guide, since it says `NV12` for every
        // stream. A 10-bit VP9 keyframe or intra-only frame asks for P010
        // (#201, #665); the driver renders whatever the surface it is handed
        // holds.
        let format = VaFrameFormat::for_bit_depth(self.stream_depth)
            .filter(|_| self.decodes_bit_depth(self.stream_depth))
            .ok_or_else(|| self.depth_refused())?;
        let coded = info.coded_resolution;
        let visible = info.display_resolution;
        if self.pool.geometry() != (coded, visible) || self.pool.format() != format {
            tracing::debug!(
                "vaapi: stream is {}x{} (coded {}x{}) {:?}, {} reference frames",
                visible.width,
                visible.height,
                coded.width,
                coded.height,
                format,
                info.min_num_frames
            );
            self.pool.reset(coded, visible, format);
            self.output.reset();
        }
        let frame_bytes =
            coded.width as usize * coded.height as usize * 3 / 2 * format.bytes_per_sample();
        let frames = pool_size(info.min_num_frames, self.frames_travel(), self.budget);
        if let Some(warning) = pool_size_warning(frames, frame_bytes) {
            tracing::warn!("{warning}");
        }
        self.pool_target = frames;
        self.pool.reserve(frames)
    }

    /// Drain everything the decoder has finished into `ready`.
    ///
    /// `FormatChanged` is not an error: the stream's geometry is now
    /// whatever `stream_info` says, and the pool follows it.
    fn drain_events(&mut self) -> Result<()> {
        let mut reformatted = false;
        while let Some(event) = self.decoder.next_event() {
            match event {
                DecoderEvent::FrameReady(handle) => self.ready.push_back(handle),
                DecoderEvent::FormatChanged => reformatted = true,
            }
        }
        if reformatted {
            self.resize_pool()?;
        }
        Ok(())
    }

    /// Add the one cause a bare driver error will not name itself.
    ///
    /// This element allocates 4:2:0 frames — NV12, and P010 for a 10-bit VP9
    /// stream, whose depth it reads from the keyframe or intra-only frame
    /// itself — so a stream it cannot read the shape of (H.264 High 10,
    /// VP9's 4:2:2 and 4:4:4 profiles 1 and 3) fails inside `decode` with
    /// the driver's bare "invalid parameter": it was handed surfaces of the
    /// wrong format. The decoder's own `stream_info` is no help — it reports
    /// `NV12` regardless — so that cause can only be offered as the likely
    /// one it is.
    fn explain(&self, e: Error) -> Error {
        if !self.decodes_bit_depth(self.stream_depth) {
            return Error::Element(format!("{} ({e})", self.depth_refused()));
        }
        Error::Element(format!(
            "{e}. If the stream is not 8-bit 4:2:0 (H.264 High 10, VP9 profiles 1 and \
             3), that is why: this element allocates 4:2:0 frames, 10-bit only for VP9"
        ))
    }

    /// The error for a stream deeper than this decoder decodes.
    fn depth_refused(&self) -> Error {
        Error::Element(if self.stream_depth == 10 && self.codec == Codec::Vp9 {
            "vaapi: the stream is 10-bit VP9 (Profile 2), which this GPU does not decode \
             — decode it in software"
                .to_string()
        } else {
            format!(
                "vaapi: the stream is {}-bit, and this element allocates 8-bit NV12 and \
                 10-bit P010 frames only — decode it in software",
                self.stream_depth
            )
        })
    }

    /// Push queued access units into the decoder until it stops taking them.
    ///
    /// Draining events between attempts is not bookkeeping — it is what
    /// releases the decoded frame the decoder is waiting for, so a stall that
    /// looks terminal often clears on the next pass. The loop stops as soon
    /// as a pass changes nothing, which is the only honest definition of "it
    /// really cannot take more right now".
    fn pump(&mut self) -> Result<()> {
        loop {
            let progress_marker = self
                .pending_input
                .front()
                .map(|au| (self.pending_input.len(), au.offset));

            // Borrow-splitting: the allocation closure needs the pool while
            // `decoder` is mutably borrowed, so they must be distinct fields.
            let (decoder, pool, depth) =
                (&mut self.decoder, &mut self.pool, &mut self.stream_depth);
            let codec = self.codec;
            let outcome = drive_input(&mut self.pending_input, &mut self.refusals, |data, pts| {
                if codec == Codec::Vp9
                    && let Some(header) = crate::codec::vpx::Vp9KeyframeHeader::find(data)
                {
                    *depth = header.bit_depth;
                }
                let mut alloc = || pool.acquire();
                decoder.decode(pts, data, &mut alloc)
            })
            .map_err(|e| self.explain(e))?;
            self.drain_events()?;

            if outcome == DriveOutcome::Drained {
                return Ok(());
            }
            let after = self
                .pending_input
                .front()
                .map(|au| (self.pending_input.len(), au.offset));
            if after == progress_marker {
                // The pass moved nothing, so another one would not either.
                // The queue keeps what it holds; the next `process` or
                // `flush` will try again once downstream has released a frame.
                return Ok(());
            }
        }
    }

    /// Copy one decoded frame out of GPU-written memory into an arena slot.
    ///
    /// The copy goes through [`VaFrame::read_plane`] because the driver
    /// renders **Y-tiled** frames whatever modifier it is asked for, so the
    /// bytes are not rows. De-tiling moves the same volume of data as a
    /// straight copy would and crops coded-to-visible on the way, which is
    /// why it is still worth doing here rather than downstream.
    fn handle_to_buffer(&mut self, handle: &Handle) -> Result<Buffer> {
        handle
            .sync()
            .map_err(|e| Error::Element(format!("vaapi: waiting for a frame failed: {e}")))?;

        let frame = handle.video_frame();
        let visible = handle.display_resolution();
        let (w, h) = (visible.width, visible.height);
        let format = frame.format().pixel_format();

        // A depth change at the same size changes the slot size too.
        if self.last_shape != Some((w, h, format)) {
            self.output.reset();
            if let Some(spill) = self.flush_spill.as_mut() {
                spill.reset();
            }
            self.last_shape = Some((w, h, format));
        }

        let packed = PlaneLayout::packed(format, w, h);
        let total = packed.required_len(format, w, h);
        let mut slot = self.readback_slot(total)?;

        let dst = &mut slot.data_mut()[..total];
        for (plane, out) in packed.resolved(format, w, h).enumerate() {
            frame.read_plane(
                plane,
                &mut dst[out.offset..],
                out.stride,
                out.rows,
                out.row_bytes,
            );
        }

        let mut metadata = self.claim_meta_for(handle.timestamp());
        metadata.pts = ClockTime::from_nanos(handle.timestamp());
        metadata.sequence = self.frames_out;
        metadata.set_video_dims(w, h, format);
        self.frames_out += 1;

        Ok(Buffer::new(MemoryHandle::with_len(slot, total), metadata))
    }

    /// A slot of `len` bytes for a readback copy: from the readback arena,
    /// or during a flush, from the spill when that arena is full (#731).
    ///
    /// `PoolExhausted` otherwise, before anything of the frame is claimed.
    fn readback_slot(&mut self, len: usize) -> Result<crate::memory::SharedSlotRef> {
        // `try_acquire`, not `acquire`, though this is no source: a full
        // readback arena is not the end of the frame here, the spill is
        // asked next, and only then is `PoolExhausted` the answer.
        if let Some(slot) = self.output.try_acquire(len, "vaapidecoder")? {
            return Ok(slot);
        }
        let Some(spill) = self.flush_spill.as_mut() else {
            return Err(Error::PoolExhausted);
        };
        if !spill.is_built() {
            spill.set_slots(spill_slots(self.pool.len(), len));
        }
        spill.acquire(len, "vaapidecoder")
    }

    /// Hand the decoded frame onward as a dma-buf, no copy at all.
    ///
    /// The frame is Y-tiled (see [`crate::gpu::vaapi`]), so this is only
    /// legal onto a link that negotiated `DmaBuf` and can *import* it — the
    /// bytes are not rows and nothing downstream may read them as such. What
    /// travels is the fd, the modifier, and the plane offsets and pitches;
    /// the GPU does the rest.
    ///
    /// Lifetime: the release hook holds the `VaFrame` clone, so the pool
    /// cannot reissue the slot until the last `Buffer` referencing it drops.
    /// That is the same `Arc::strong_count == 1` rule the readback path
    /// relies on, expressed through the hook because a `DmaBufSlot` has
    /// nowhere else to keep an owner.
    fn handle_to_dmabuf(&mut self, handle: &Handle) -> Result<Buffer> {
        handle
            .sync()
            .map_err(|e| Error::Element(format!("vaapi: waiting for a frame failed: {e}")))?;

        let frame = handle.video_frame();
        let visible = handle.display_resolution();
        let (w, h) = (visible.width, visible.height);
        // Nothing imports a P010 dma-buf: the presenter draws 8-bit NV12 and
        // I420, so a link negotiated as `DmaBuf` was negotiated for NV12, and
        // a 10-bit frame sent down it would be drawn as garbage. A 10-bit
        // stream needs the readback, onto a link a converter can take.
        if frame.format() != VaFrameFormat::Nv12 {
            return Err(Error::Element(format!(
                "vaapi: the stream is 10-bit ({:?}), and the link downstream takes \
                 dma-bufs, which nothing imports at that depth — link the decoder to a \
                 videoconvert, which reads its frames from memory",
                frame.format()
            )));
        }

        let fd = frame
            .dmabuf()
            .try_clone_to_owned()
            .map_err(|e| Error::Element(format!("vaapi: duplicating the frame fd failed: {e}")))?;
        let len = frame.as_bytes().len();
        let segment = crate::memory::DmaBufSegment::from_fd_readonly(fd, len)?;

        // The hook fires on the last `Arc<DmaBufSlot>` drop, and its only job
        // is to hold this clone alive until then.
        let pinned = std::sync::Arc::clone(&frame);
        let slot = crate::memory::DmaBufSlot::with_release(
            std::sync::Arc::new(segment),
            0,
            Box::new(move |_| {
                // The capture is the whole point: `pinned` is dropped along
                // with this closure, which happens on the last slot
                // reference — exactly when the pool may reissue the frame.
                let _held_until_now = &pinned;
            }),
        )
        .with_modifier(frame.modifier());

        let layout = PlaneLayout::from_planes(&[
            crate::format::PlaneDesc {
                offset: frame.offsets()[0],
                stride: frame.pitches()[0],
            },
            crate::format::PlaneDesc {
                offset: frame.offsets()[1],
                stride: frame.pitches()[1],
            },
        ]);

        let mut metadata = self.claim_meta_for(handle.timestamp());
        metadata.pts = ClockTime::from_nanos(handle.timestamp());
        metadata.sequence = self.frames_out;
        metadata.set_video_planes(w, h, PixelFormat::Nv12, layout);
        self.frames_out += 1;

        Ok(Buffer::new(
            MemoryHandle::from_dmabuf(std::sync::Arc::new(slot)),
            metadata,
        ))
    }

    /// The input metadata belonging to `pts`.
    ///
    /// VP9 has no reorder, so this is normally the front of the queue; the
    /// PTS match is what keeps it honest if that ever stops being true.
    fn claim_meta_for(&mut self, pts: u64) -> Metadata {
        self.pending_meta
            .claim(FrameId(pts))
            .or_else(|| self.pending_meta.claim_oldest())
            .unwrap_or_default()
    }

    /// The decoded frame `handle` holds, as the link takes it: the frame
    /// itself where frames travel, a copy in the readback arena otherwise.
    fn frame_out(&mut self, handle: &Handle) -> Result<Buffer> {
        if self.frames_travel() {
            self.handle_to_dmabuf(handle)
        } else {
            self.handle_to_buffer(handle)
        }
    }

    /// Emit the oldest decoded frame that the current segment wants.
    ///
    /// A frame that finds no readback slot goes back to the front of `ready`
    /// before the error goes out, as in [`ready_output`](Self::ready_output),
    /// rather than being lost with nothing recording it. In a flush that
    /// takes the spill to be full as well, and it is sized not to be (#731).
    fn next_output(&mut self) -> Result<Option<Buffer>> {
        while let Some(handle) = self.ready.pop_front() {
            let buffer = match self.frame_out(&handle) {
                Ok(buffer) => buffer,
                Err(Error::PoolExhausted) => {
                    self.ready.push_front(handle);
                    return Err(Error::PoolExhausted);
                }
                Err(e) => return Err(e),
            };
            if self.clip.clips(buffer.metadata().pts) {
                continue;
            }
            return Ok(Some(buffer));
        }
        Ok(None)
    }

    /// Every decoded frame the current segment wants, oldest first.
    ///
    /// All of them, not one a call (#664). After a stall the decoder finishes
    /// several frames at once, and handed over one a call they stayed in
    /// `ready` until the end of the stream: that many frames late, each
    /// holding a pool frame no budget counts.
    ///
    /// The readback arena may have fewer slots free than there are frames: an
    /// H.264 decoder gives up the frames waiting for reorder together, at an
    /// IDR. A frame that finds no slot after others have left goes back to
    /// the front of `ready` for the next call; dropped here, it would be lost
    /// with nothing recording it, since the executor sees no `PoolExhausted`
    /// to shed. Nothing of it is claimed yet (the slot is taken before its
    /// metadata). Only when no frame can leave at all does the error go out,
    /// and that frame is shed as before, so `ready` cannot grow behind a
    /// consumer that keeps every slot.
    ///
    /// Any other error ends the run, since only `PoolExhausted` is shed, and
    /// the frames collected in this call go with it, the one that failed too
    /// (#788). Handing them over first would mean holding the error for a
    /// later call, and that call can be the `flush` of a seek, whose error
    /// only reaches the log.
    fn ready_output(&mut self) -> Result<Output> {
        let mut out = Output::None;
        while let Some(handle) = self.ready.pop_front() {
            let frame = match self.frame_out(&handle) {
                Ok(frame) => frame,
                Err(Error::PoolExhausted) if !out.is_empty() => {
                    self.ready.push_front(handle);
                    break;
                }
                Err(e) => return Err(e),
            };
            if self.clip.clips(frame.metadata().pts) {
                continue;
            }
            out = match out {
                Output::None => Output::Single(frame),
                Output::Single(first) => Output::Multiple(vec![first, frame]),
                Output::Multiple(mut frames) => {
                    frames.push(frame);
                    Output::Multiple(frames)
                }
            };
        }
        Ok(out)
    }

    /// Make room in the input queue for one more access unit (#664).
    ///
    /// A full queue means the decoder found no frame to decode into for
    /// `MAX_PENDING_INPUT` access units. Downstream may have let frames go
    /// since the last call, so the decoder is offered the queue again first.
    /// Downstream lets them go on its own threads, so a frame may also come
    /// free between a pump that stalled and the look at the pool: a stall
    /// with a frame free is pumped once more before it counts.
    ///
    /// If the pool is still dry and its frames travel, something downstream
    /// keeps more decoded frames than the graph declared: the budget the pool
    /// follows is a floor, not a guarantee. The pool then grows rather than
    /// the run ending, since a decoder cannot decline its input and
    /// `PoolExhausted` would make the executor shed it. It grows to
    /// [`MAX_POOL_GROWTH`] times what the budget sized and no further, so a
    /// consumer that never lets a frame go ends the run instead of exhausting
    /// memory. With a readback copy a frame is back in the pool once copied,
    /// so a dry pool there is no consumer's doing, and it stays an error.
    fn make_room(&mut self) -> Result<()> {
        let mut pumped_with_a_free_frame = false;
        while self.pending_input.len() >= MAX_PENDING_INPUT {
            self.pump()?;
            if self.pending_input.len() < MAX_PENDING_INPUT {
                break;
            }
            let (from, free) = (self.pool.len(), self.pool.available());
            let cap = self.pool_cap();
            match grow_to(from, free, self.frames_travel(), cap) {
                Some(to) => {
                    tracing::warn!(
                        "vaapi: the decoder found no free frame for {MAX_PENDING_INPUT} access \
                         units: something downstream keeps more decoded frames than the graph \
                         declares (its retained_buffers()). The frame pool grows from {from} \
                         to {to} frames, at most {cap}"
                    );
                    self.pool.reserve(to)?;
                }
                None if free > 0 && !pumped_with_a_free_frame => pumped_with_a_free_frame = true,
                None => return Err(self.starved(cap)),
            }
        }
        Ok(())
    }

    /// The most frames a dry pool of travelling frames may grow to:
    /// [`MAX_POOL_GROWTH`] times what the budget sized (#664).
    fn pool_cap(&self) -> usize {
        self.pool_target.saturating_mul(MAX_POOL_GROWTH)
    }

    /// The error for an input queue that stays full: a dry pool grown to its
    /// `cap` says who holds the frames, anything else what the pool holds.
    fn starved(&self, cap: usize) -> Error {
        let (frames, free) = (self.pool.len(), self.pool.available());
        if self.frames_travel() && frames > 0 && free == 0 && frames >= cap {
            Error::Element(format!(
                "vaapi: {MAX_PENDING_INPUT} access units are queued and the decoder has \
                 taken none of them — the frame pool has grown to {frames} frames ({free} \
                 free), {MAX_POOL_GROWTH} times the {} sized for the codec's references and \
                 what the graph downstream declares it holds, and something downstream keeps \
                 more decoded frames than its retained_buffers() says",
                self.pool_target
            ))
        } else {
            Error::Element(format!(
                "vaapi: {MAX_PENDING_INPUT} access units are queued and the decoder has \
                 taken none of them, with the frame pool at {frames} frames ({free} free)"
            ))
        }
    }

    /// Whether the decoded frames themselves travel downstream (a link that
    /// negotiated dma-bufs), rather than a copy of them.
    fn frames_travel(&self) -> bool {
        self.negotiated == Some(crate::memory::MemoryType::DmaBuf)
    }

    /// How many frames the pool holds — diagnostics and tests.
    pub fn pool_size(&self) -> usize {
        self.pool.len()
    }
}

impl VaapiDecoder {
    /// Drop everything decoded or queued but not yet emitted, and put the
    /// decoder back to waiting for a keyframe.
    ///
    /// A seek lands on a keyframe and a discontinuity starts on one (#343),
    /// so in both cases nothing in flight is useful.
    fn discard_in_flight(&mut self) {
        let _ = self.decoder.flush();
        while self.decoder.next_event().is_some() {}
        self.ready.clear();
        self.pending_meta.clear();
        self.pending_input.clear();
        self.refusals = 0;
    }
}

impl Transform for VaapiDecoder {
    // The one bitstream this decodes (#481).
    fn input_media_caps(&self) -> crate::format::ElementMediaCaps {
        use crate::format::{
            ElementMediaCaps, FormatCaps, FormatMemoryCap, MemoryCaps, VideoCodec,
        };
        let codec = match self.codec {
            Codec::H264 => VideoCodec::H264,
            Codec::H265 => VideoCodec::H265,
            Codec::Av1 => VideoCodec::Av1,
            Codec::Vp9 => VideoCodec::Vp9,
            Codec::Vp8 => VideoCodec::Vp8,
        };
        ElementMediaCaps::single(FormatMemoryCap::new(
            FormatCaps::Video(codec),
            MemoryCaps::any(),
        ))
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
        self.budget = Some(budget);
    }

    fn set_negotiated_memory(&mut self, memory: crate::memory::MemoryType) {
        self.negotiated = Some(memory);
    }

    /// Access units are queued rather than dropped when the decoder stalls,
    /// so up to `MAX_PENDING_INPUT` upstream buffers can be pinned here.
    /// Declaring it is what sizes the *producer's* arena to survive it (#189).
    fn retained_buffers(&self) -> usize {
        MAX_PENDING_INPUT
    }

    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        // #343: a keyframe flagged `DISCONT` opens a new timeline. Frames
        // still in flight belong to the old one and must not come out under
        // the new segment — same rule, and same keyframe-only condition, as
        // `H264Decoder`.
        if buffer.metadata().is_discont() && buffer.metadata().is_keyframe() {
            self.discard_in_flight();
        }

        // No pool is reserved here on purpose. Frame geometry is not known
        // until the decoder has read a sequence header, and reserving before
        // that would ask for zero-sized frames. The decoder requests one only
        // after it reports `FormatChanged`, which `drain_events` turns into a
        // correctly-sized `resize_pool`; until then an allocation request
        // answers `None`, which is the ordinary back-pressure stall.

        self.make_room()?;

        self.push_meta(buffer.metadata().clone());
        self.pending_input.push_back(PendingAu {
            buffer,
            offset: 0,
            zero_progress: 0,
        });
        self.eos_drained = false;
        self.pump()?;
        self.ready_output()
    }

    fn flush(&mut self) -> Result<Output> {
        // The spill exists for the length of the drain, and is dropped
        // however the drain ends (#731). `readback_slot` sets its slot count
        // when it builds it, so the floor here is never read.
        self.flush_spill = Some(OutputArena::new(1));
        let out = Output::drain(|| self.flush_one());
        self.flush_spill = None;
        out
    }

    fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
        self.clip.observe(&event);
        if matches!(event, Event::FlushStart) {
            self.discard_in_flight();
            self.eos_drained = false;
        }
        Some(event)
    }

    fn output_media_caps(&self) -> crate::format::ElementMediaCaps {
        use crate::format::{
            CapsValue, ElementMediaCaps, FormatCaps, FormatMemoryCap, MemoryCaps, MemoryLayout,
            VideoFormatCaps,
        };
        let raw = |pixel_format| {
            FormatCaps::VideoRaw(VideoFormatCaps {
                width: CapsValue::Any,
                height: CapsValue::Any,
                pixel_format: CapsValue::Fixed(pixel_format),
                framerate: CapsValue::Any,
                layout: MemoryLayout::NONE,
            })
        };
        // DmaBuf first: the frames already *are* dma-bufs, so a sink that can
        // import one costs nothing at all, while Cpu costs a de-tiling copy.
        // A consumer that cannot import simply does not list DmaBuf and gets
        // the copy.
        let mut caps = vec![FormatMemoryCap::new(
            raw(PixelFormat::Nv12),
            MemoryCaps::dmabuf_preferred(),
        )];
        // A 10-bit VP9 stream decodes to P010 (#201) where the GPU decodes
        // Profile 2, and leaves through the readback only: nothing imports a
        // 10-bit dma-buf. No other codec here has a deeper profile the crate
        // decodes.
        if self.decodes_bit_depth(10) {
            caps.push(FormatMemoryCap::new(
                raw(PixelFormat::P010),
                MemoryCaps::cpu_only(),
            ));
        }
        ElementMediaCaps::new(caps)
    }

    fn name(&self) -> &str {
        match self.codec {
            Codec::Vp9 => "vaapivp9dec",
            Codec::H264 => "vaapih264dec",
            Codec::Vp8 => "vaapivp8dec",
            Codec::Av1 => "vaapiav1dec",
            // Unreachable: `with_display` refuses H.265 before a decoder
            // exists to be named. Spelled out rather than swept into a
            // catch-all so that wiring HEVC back up is a compile error here
            // instead of an element that names itself wrongly at runtime.
            Codec::H265 => "vaapih265dec",
        }
    }

    fn execution_hints(&self) -> crate::element::ExecutionHints {
        crate::element::ExecutionHints::cpu_intensive()
    }
}

impl VaapiDecoder {
    /// One buffer of what is still held; `None` when there is no more.
    fn flush_one(&mut self) -> Result<Option<Buffer>> {
        // Whatever is still queued has to reach the decoder before the drain,
        // or the tail of the stream is simply lost.
        self.pump()?;
        if self.ready.is_empty() && !self.pending_input.is_empty() {
            self.unstick_the_queue()?;
        }

        if !self.eos_drained && self.pending_input.is_empty() && self.ready.is_empty() {
            // Once per cycle: this is called repeatedly, until it answers
            // `None`, and asking the decoder to drain twice restarts it.
            self.eos_drained = true;
            let _ = self.decoder.flush();
            self.drain_events()?;
        }
        self.next_output()
    }

    /// Get the access units still queued into the decoder, in a flush where
    /// the pump took none of them and no frame is ready to go (#728).
    ///
    /// They wait for a free frame, and in a flush none comes free: the drain
    /// keeps every frame it hands over until it returns, so a dry pool of
    /// travelling frames stays dry. It grows as [`make_room`](Self::make_room)
    /// grows it for a full queue, to the same cap, and a frame that came free
    /// after the pump looked is offered once more. The growth is not warned
    /// about: the pool may be dry only because its frames are still on the
    /// link or held by the drain, which is no consumer's fault.
    ///
    /// What still cannot reach the decoder — a pool at its cap, a pool whose
    /// growth failed, or a readback pool, which nothing outside the decoder
    /// holds — is given up with a warning, and the flush goes on to drain the
    /// frames the decoder holds. Failing the flush instead would lose every
    /// frame it had drained.
    fn unstick_the_queue(&mut self) -> Result<()> {
        let mut pumped_with_a_free_frame = false;
        while self.ready.is_empty() && !self.pending_input.is_empty() {
            let (from, free) = (self.pool.len(), self.pool.available());
            let cap = self.pool_cap();
            match grow_to(from, free, self.frames_travel(), cap) {
                Some(to) => {
                    tracing::debug!(
                        "vaapi: {} access units wait for a free frame in the flush; the \
                         frame pool grows from {from} to {to} frames, at most {cap}",
                        self.pending_input.len()
                    );
                    if let Err(e) = self.pool.reserve(to) {
                        self.give_up_the_queue(format_args!(
                            "the frame pool could not grow from {from} to {to} frames: {e}"
                        ));
                        return Ok(());
                    }
                }
                None if free > 0 && !pumped_with_a_free_frame => pumped_with_a_free_frame = true,
                None => {
                    self.give_up_the_queue(format_args!(
                        "the decoder took none of them, with the frame pool at {from} frames \
                         ({free} free)"
                    ));
                    return Ok(());
                }
            }
            self.pump()?;
        }
        Ok(())
    }

    /// Give up the access units still queued in a flush, with a warning that
    /// counts them and says `why`, and claim their metadata, which no frame
    /// will come back for.
    fn give_up_the_queue(&mut self, why: std::fmt::Arguments<'_>) {
        tracing::warn!(
            "vaapi: {} access units never reached the decoder in the flush, and their \
             frames are lost: {why}",
            self.pending_input.len()
        );
        for au in self.pending_input.drain(..) {
            self.pending_meta
                .claim(FrameId(au.buffer.metadata().pts.nanos()));
        }
    }
}

impl VaapiDecoder {
    /// Record an access unit's metadata, bounded.
    fn push_meta(&mut self, metadata: Metadata) {
        // Under its timestamp: that is what the decoder hands back with the
        // picture.
        self.pending_meta
            .push(FrameId(metadata.pts.nanos()), metadata);
    }
}

impl std::fmt::Debug for VaapiDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VaapiDecoder")
            .field("codec", &self.codec)
            .field("pool", &self.pool.len())
            .field("ready", &self.ready.len())
            .field("frames_out", &self.frames_out)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames that travel downstream are reserved by the executor's budget
    /// (#575). The pool was references + 6 whatever the graph could hold:
    /// at the default link capacity a VP9 pool ran dry before the link
    /// filled, and the run ended on a full input queue.
    #[test]
    fn a_pool_of_travelling_frames_follows_the_budget() {
        let budget = OutputBudget::new(16, 3);
        let nv12_1080p = 1920 * 1088 * 3 / 2;
        assert_eq!(pool_size(8, true, Some(budget)), 8 + 19);
        // Copied out: six cover the decoder's lag, whatever the graph holds.
        assert_eq!(pool_size(8, false, Some(budget)), 8 + PIPELINE_FRAMES);
        // No budget yet, or a small one: never below six.
        assert_eq!(pool_size(8, true, None), 8 + PIPELINE_FRAMES);
        assert_eq!(
            pool_size(8, true, Some(OutputBudget::new(1, 1))),
            8 + PIPELINE_FRAMES
        );
        // Not clamped by memory (before review): an 8K pool at the default
        // link depth is what the graph can hold, though the arenas' ceiling
        // affords ten such frames. Short, the decoder could not decline its
        // input and the run ended. The cost is said instead.
        let nv12_8k = 7680 * 4320 * 3 / 2;
        let budget = OutputBudget::new(22, 4);
        assert_eq!(pool_size(12, true, Some(budget)), 12 + 26);
        assert!(pool_size_warning(38, nv12_8k).is_some());
        assert!(pool_size_warning(27, nv12_1080p).is_none());
    }

    /// A flush's spill takes a frame for each the flush can still hand over,
    /// but costs no more than an output arena may (batch PR #882's review):
    /// an 8K pool of 22 frames asked for 30 slots, 1.4 GiB of memfd.
    #[test]
    fn a_flush_spill_costs_no_more_than_an_output_arena() {
        let nv12_1080p = 1920 * 1088 * 3 / 2;
        assert_eq!(spill_slots(14, nv12_1080p), 14 + MAX_PENDING_INPUT);
        let nv12_8k = 7680 * 4320 * 3 / 2;
        let slots = spill_slots(22, nv12_8k);
        assert_eq!(slots, 10);
        assert!(slots * nv12_8k <= crate::memory::defaults::MAX_OUTPUT_ARENA_BYTES);
        // A frame larger than the whole ceiling still gets its one slot.
        assert_eq!(
            spill_slots(4, crate::memory::defaults::MAX_OUTPUT_ARENA_BYTES * 2),
            1
        );
    }

    /// A dry pool of travelling frames grows by the input queue's depth, to
    /// its cap and no further; nothing else grows (#664).
    #[test]
    fn only_a_dry_pool_of_travelling_frames_grows_and_only_to_its_cap() {
        let cap = MAX_POOL_GROWTH * 18;
        assert_eq!(grow_to(18, 0, true, cap), Some(18 + MAX_PENDING_INPUT));
        assert_eq!(
            grow_to(cap - 2, 0, true, cap),
            Some(cap),
            "the last step stops at the cap"
        );
        assert_eq!(grow_to(cap, 0, true, cap), None, "at the cap the run ends");
        assert_eq!(
            grow_to(18, 1, true, cap),
            None,
            "a frame is free: the stall is not the pool's"
        );
        assert_eq!(
            grow_to(18, 0, false, cap),
            None,
            "a read-back frame is in the pool again once copied"
        );
        assert_eq!(
            grow_to(0, 0, true, cap),
            None,
            "no geometry yet: nothing to grow"
        );
    }

    /// An access unit of `len` bytes, PTS `pts`.
    fn au(arena: &crate::memory::SharedArena, len: usize, pts: u64) -> PendingAu {
        let slot = arena.acquire().expect("arena not exhausted");
        let mut metadata = Metadata::default();
        metadata.pts = ClockTime::from_nanos(pts);
        PendingAu {
            buffer: Buffer::new(MemoryHandle::with_len(slot, len), metadata),
            offset: 0,
            zero_progress: 0,
        }
    }

    fn queue(arena: &crate::memory::SharedArena, lens: &[usize]) -> VecDeque<PendingAu> {
        lens.iter()
            .enumerate()
            .map(|(i, len)| au(arena, *len, i as u64))
            .collect()
    }

    /// A stall must not forget how far the decoder got.
    ///
    /// The original bug reported the stall without the offset, so the caller
    /// re-stashed the pre-call one and the already-consumed prefix was
    /// submitted again. For H.264 that means re-sending an SPS, which can
    /// itself provoke the next stall — a livelock, not just waste.
    #[test]
    fn a_stall_resumes_where_it_stopped() {
        let arena = crate::memory::SharedArena::new(4096, 4).unwrap();
        let mut pending = queue(&arena, &[100]);
        let mut refusals = 0;
        let mut calls = 0;

        let outcome = drive_input(&mut pending, &mut refusals, |_data, _pts| {
            calls += 1;
            match calls {
                1 => Ok(40),
                _ => Err(DecodeError::CheckEvents),
            }
        })
        .unwrap();

        assert_eq!(outcome, DriveOutcome::Stalled);
        assert_eq!(pending.len(), 1, "the unit is kept, not dropped");
        assert_eq!(
            pending.front().unwrap().offset,
            40,
            "progress is remembered"
        );

        // Resuming must offer only the remaining 60 bytes.
        let mut seen = 0;
        drive_input(&mut pending, &mut refusals, |data, _pts| {
            seen = data.len();
            Ok(data.len())
        })
        .unwrap();
        assert_eq!(seen, 60, "resumed at the offset, not from the start");
        assert!(pending.is_empty());
    }

    /// A unit arriving while another is stalled is queued behind it, in
    /// order, and neither is lost.
    ///
    /// This is the bug that could not be fixed by returning an error: the
    /// executor's only recoverable error, `PoolExhausted`, makes it *shed*
    /// the buffer.
    #[test]
    fn a_second_access_unit_waits_its_turn() {
        let arena = crate::memory::SharedArena::new(4096, 4).unwrap();
        let mut pending = queue(&arena, &[10, 20]);
        let mut refusals = 0;

        // Everything stalls at first.
        let outcome = drive_input(&mut pending, &mut refusals, |_, _| {
            Err(DecodeError::NotEnoughOutputBuffers(1))
        })
        .unwrap();
        assert_eq!(outcome, DriveOutcome::Stalled);
        assert_eq!(pending.len(), 2, "both units still queued");

        // Then everything drains, oldest first.
        let mut order = Vec::new();
        let outcome = drive_input(&mut pending, &mut refusals, |data, pts| {
            order.push((pts, data.len()));
            Ok(data.len())
        })
        .unwrap();
        assert_eq!(outcome, DriveOutcome::Drained);
        assert_eq!(order, vec![(0, 10), (1, 20)], "decode order preserved");
        assert!(pending.is_empty());
    }

    /// `Ok(0)` neither spins forever nor silently abandons the unit on the
    /// first try: it gets one more pass, then gives up loudly.
    #[test]
    fn no_progress_gives_up_rather_than_spinning() {
        let arena = crate::memory::SharedArena::new(4096, 4).unwrap();
        let mut pending = queue(&arena, &[64]);
        let mut refusals = 0;

        let outcome = drive_input(&mut pending, &mut refusals, |_, _| Ok(0)).unwrap();
        assert_eq!(outcome, DriveOutcome::Stalled, "first zero is a stall");
        assert_eq!(pending.len(), 1);

        let outcome = drive_input(&mut pending, &mut refusals, |_, _| Ok(0)).unwrap();
        assert_eq!(outcome, DriveOutcome::Drained);
        assert!(
            pending.is_empty(),
            "the unit is dropped, not retried forever"
        );
    }

    /// An unparseable unit is skipped like a lost reference, and only a long
    /// run of them is fatal.
    #[test]
    fn unparseable_units_are_skipped_then_eventually_fatal() {
        let arena = crate::memory::SharedArena::new(4096, 64).unwrap();
        let mut refusals = 0;

        let mut pending = queue(&arena, &[8]);
        let outcome = drive_input(&mut pending, &mut refusals, |_, _| {
            Err(DecodeError::ParseFrameError("bad NAL".to_string()))
        })
        .unwrap();
        assert_eq!(outcome, DriveOutcome::Drained);
        assert!(pending.is_empty());
        assert_eq!(refusals, 1);

        // A successful decode clears the count.
        let mut pending = queue(&arena, &[8]);
        drive_input(&mut pending, &mut refusals, |d, _| Ok(d.len())).unwrap();
        assert_eq!(refusals, 0, "one good unit resets the run");

        // A long enough run is fatal.
        refusals = MAX_CONSECUTIVE_REFUSALS - 1;
        let mut pending = queue(&arena, &[8]);
        let err = drive_input(&mut pending, &mut refusals, |_, _| {
            Err(DecodeError::ParseFrameError("bad NAL".to_string()))
        });
        assert!(
            err.is_err(),
            "a stream that never parses must not loop forever"
        );
    }

    /// Construction answers rather than panicking, whatever the machine.
    ///
    /// `VaapiBackend::new` panics when config creation fails, so this is
    /// really asserting that the capability probe runs first — for every
    /// codec, including ones this machine cannot decode.
    #[test]
    fn construction_answers_on_any_machine() {
        for codec in [Codec::Vp9, Codec::Vp8, Codec::H264, Codec::H265, Codec::Av1] {
            match VaapiDecoder::open(codec) {
                Ok(d) => eprintln!("vaapi {codec}: {d:?}"),
                Err(e) => eprintln!("vaapi {codec}: unavailable (expected fallback) — {e}"),
            }
        }
    }

    /// Element names are per codec, so a pipeline graph names what it is
    /// actually running.
    #[test]
    fn each_codec_has_its_own_element_name() {
        let Ok(d) = VaapiDecoder::vp9() else {
            eprintln!("skipping: no hardware VP9 decoder here");
            return;
        };
        assert_eq!(d.name(), "vaapivp9dec");
    }
}
