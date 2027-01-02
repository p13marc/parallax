//! MPEG Transport Stream demultiplexer.
//!
//! The parser — packets in, access units out — is [`parallax_media::ts`],
//! which knows nothing of arenas or pipelines. This module binds it to the
//! engine: [`TsDemux`] is that parser writing into an arena ([`ArenaStore`]), and
//! [`TsDemuxElement`] is the pipeline element (pads, seeking, audio
//! renditions).
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::elements::{TsDemux, TsStreamType};
//!
//! let mut demux = TsDemux::new();
//!
//! // Feed TS data, any size
//! while let Some(ts_data) = source.read().await? {
//!     for frame in demux.push(&ts_data)? {
//!         match frame.stream_type {
//!             TsStreamType::H264 => { /* video access unit */ },
//!             TsStreamType::AacAdts => { /* audio frame */ },
//!             _ => {}
//!         }
//!     }
//! }
//! ```

use crate::buffer::Buffer;
use crate::clock::ClockTime;
use crate::error::Result;
use crate::event::{
    Event, EventResult, SeekEvent, SeekFlags, SeekPosition, SeekType, SegmentFormat,
};
use crate::memory::{ArenaStore, OutputBudget};

pub use parallax_media::ts::{
    TS_PACKET_SIZE, TsByteIndex, TsDemuxStats, TsElementaryStream, TsProgram, TsStreamType,
};
use std::collections::VecDeque;

use crate::elements::streaming::m3u8::DISCONTINUITY_SEQUENCE;

/// The MPEG-TS parser, writing access units into an arena. See
/// [`parallax_media::ts::TsDemux`] for what it does.
pub type TsDemux = parallax_media::ts::TsDemux<ArenaStore>;

/// The packed-audio reader (an HLS audio rendition without a container),
/// writing frames into an arena. See
/// [`parallax_media::packed_audio::PackedAudio`].
pub type PackedAudio =
    parallax_media::packed_audio::PackedAudio<ArenaStore<crate::memory::PackedAudioProfile>>;

/// An access unit out of [`TsDemux`], as a [`Buffer`].
pub type TsFrame = parallax_media::ts::TsFrame<Buffer>;

// ============================================================================
// ============================================================================
// TsDemuxElement (pipeline Demuxer)
// ============================================================================

/// [`TsDemux`] as a pipeline element: 1 TS-byte input, routed A/V outputs.
///
/// Feed it from any byte source (`filesrc ! tsdemux`-style, programmatically):
///
/// ```rust,ignore
/// let src = pipeline.add_source("src", FileSrc::new("capture.ts"));
/// let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
/// pipeline.link(src, demux)?;
/// pipeline.link_pads(demux, "video", video_branch, "sink")?;
/// pipeline.link_pads(demux, "audio", audio_branch, "sink")?;
/// ```
///
/// Video PES streams route to the `"video"` pad, audio to `"audio"`, anything
/// else to `"data"`; a pad with no links drops its frames (the executor warns).
/// Frame metadata carries the PID as `stream_id` plus PTS/DTS.
///
/// # A second input: an HLS audio rendition
///
/// Input buffers whose `stream_id` is not zero are another stream, read
/// beside the transport stream — what `HlsSrc` sends when a presentation
/// keeps its audio in a rendition of its own (#360,
/// [`m3u8::AUDIO_RENDITION_STREAM`]). Its first bytes say what it is:
/// **packed audio** ([`PackedAudio`]) or an audio-only transport stream. Its
/// access units leave by the `"audio"` pad, and the transport stream's own
/// audio, if it has any, is dropped: the rendition replaces it.
///
/// The two are **merged by time**. The rendition's access units wait until
/// the transport stream's have passed them — compared by discontinuity
/// sequence first ([`m3u8::DISCONTINUITY_SEQUENCE`], carried on the first
/// buffer of each segment) and decode time second — and then leave
/// interleaved with them, so routing order is time order, as it is out of a
/// muxed stream. Timestamps of two timelines are never compared: across a
/// discontinuity they are unrelated. Being one node is the point: the two
/// streams share one segment, so whatever re-anchors one re-anchors both.
///
/// [`m3u8::AUDIO_RENDITION_STREAM`]: crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM
/// [`m3u8::DISCONTINUITY_SEQUENCE`]: crate::elements::streaming::m3u8::DISCONTINUITY_SEQUENCE
pub struct TsDemuxElement {
    demux: TsDemux,
    /// Said once: a rendition arrived and this demuxer takes no audio.
    rendition_refused: bool,
    outputs: Vec<(crate::element::PadId, crate::format::Caps)>,
    /// EOS drain state: the executor calls `produce()` until Eos.
    drained: bool,
    /// In-flight ACCURATE seek being iterated on (#173).
    refine: Option<RefineState>,
    /// A corrected seek staged for the executor's `take_upstream_event` poll.
    refined_out: Option<Event>,
    /// Whether anything has been routed since the last flush. Until
    /// something has, there is no outgoing segment for a discontinuity to
    /// replace — the executor anchors one at the first buffer anyway.
    started: bool,
    /// Access units of a new timeline, held until its origin is known and
    /// the segment that re-anchors on it can go out ahead of them (#343).
    held: Vec<TsFrame>,
    /// The list one call's access units are gathered in, kept between
    /// calls so that gathering them allocates nothing (#381).
    scratch: Vec<TsFrame>,
    /// A discontinuity was crossed and its segment has not been staged yet.
    reanchoring: bool,
    /// How many of the demuxer's discontinuities already have their
    /// segment. A break is crossed once, but its `DISCONT` flags arrive one
    /// PID at a time, and not necessarily in one call.
    anchored: u64,
    /// The re-anchoring segment, staged for `take_downstream_event`.
    staged_down: Option<Event>,
    /// What the source counts in, once one of its segments has said (#346).
    ///
    /// Bytes for a file, where a TIME seek becomes a byte estimate. Time
    /// for `HlsSrc` on a finished presentation, where a byte offset
    /// addresses nothing and a TIME seek is passed on as one. `None` until
    /// the first segment — before any data, so there is normally no index
    /// to estimate from either, and then the seek is passed on: a time
    /// source takes it, a byte source would have been refused anyway.
    source_axis: Option<SegmentFormat>,
    /// The second input, once one has arrived (#360).
    rendition: Option<Rendition>,
    /// The discontinuity sequence the transport stream's bytes are on, as
    /// its source last said.
    timeline: u64,
    /// How far the transport stream has got: the (timeline, decode time) of
    /// the furthest access unit out of it. The rendition's wait for it.
    frontier: Option<(u64, ClockTime)>,
    /// The rendition's access units, in order, waiting for the transport
    /// stream to pass them.
    waiting: VecDeque<Waiting>,
    /// What the executor budgeted the output arenas at, for a reader made
    /// after it said.
    budget: Option<OutputBudget>,
    /// A second kept list, for the merge: the transport stream's units are
    /// gathered in `scratch` and merged into this one (#381).
    spare: Vec<TsFrame>,
}

/// The second input of [`TsDemuxElement`]: an HLS audio rendition (#360).
struct Rendition {
    reader: RenditionReader,
    /// The discontinuity sequence its bytes are on.
    timeline: u64,
    /// The time of its last stamped access unit, which an unstamped one is
    /// placed at.
    last: ClockTime,
    /// Times it got further ahead than [`TsDemuxElement::MAX_WAITING`], for
    /// the warning's rate limit.
    overruns: u64,
    /// The list one call's units are read into, kept between calls.
    scratch: Vec<TsFrame>,
}

/// What reads the rendition's bytes.
enum RenditionReader {
    /// Nothing read yet: the first bytes decide.
    Unknown,
    /// ID3 + ADTS, RFC 8216 §3.4.
    Packed(Box<PackedAudio>),
    /// An audio-only transport stream.
    Ts(Box<TsDemux>),
}

impl RenditionReader {
    /// Slots the reader's arena has on top of the executor's budget.
    ///
    /// The budget counts what the graph downstream can hold; the rendition's
    /// units are also held *here*, waiting for the transport stream, up to a
    /// segment of them, and each input buffer's units share one slot. Short
    /// of slots the reader keeps its bytes until the next input, which for a
    /// rendition is the next segment: audio a segment late is a gap at the
    /// clock master. A packed audio slot is a few kilobytes written into a
    /// mapping the size of a frame, so the headroom costs address space,
    /// not memory.
    const HOLD_SLOTS: usize = 64;

    fn held(budget: OutputBudget) -> OutputBudget {
        OutputBudget::new(
            budget.downstream_capacity.saturating_add(Self::HOLD_SLOTS),
            budget.in_flight_margin,
        )
    }

    fn for_bytes(bytes: &[u8], budget: Option<OutputBudget>) -> Self {
        // A transport stream begins on a sync byte; packed audio on an ID3
        // tag or an ADTS header. Anything else is read as packed audio,
        // which resynchronises on the first frame it finds.
        let mut reader = if bytes.first() == Some(&0x47) {
            Self::Ts(Box::new(TsDemux::audio_only()))
        } else {
            Self::Packed(Box::default())
        };
        if let Some(budget) = budget {
            reader.set_output_budget(budget);
        }
        reader
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        let budget = Self::held(budget);
        match self {
            Self::Unknown => {}
            Self::Packed(packed) => packed.store_mut().set_budget(budget),
            Self::Ts(ts) => ts.store_mut().set_budget(budget),
        }
    }

    fn push_into(&mut self, bytes: &[u8], out: &mut Vec<TsFrame>) -> Result<()> {
        match self {
            Self::Unknown => Ok(()),
            Self::Packed(packed) => packed.push_into(bytes, out),
            Self::Ts(ts) => ts.push_into(bytes, out),
        }
    }

    /// What follows does not continue what came before.
    fn discontinuity(&mut self, out: &mut Vec<TsFrame>) {
        match self {
            Self::Unknown => {}
            Self::Packed(packed) => packed.discontinuity(),
            Self::Ts(ts) => out.append(&mut ts.discontinuity()),
        }
    }

    /// The stream ends: what is complete comes out.
    fn flush_into(&mut self, out: &mut Vec<TsFrame>) {
        match self {
            Self::Unknown => {}
            Self::Packed(packed) => packed.flush_into(out),
            Self::Ts(ts) => out.append(&mut ts.flush()),
        }
    }

    /// A flushing seek: forget the position, keep what is known.
    fn reset(&mut self) {
        match self {
            Self::Unknown => {}
            Self::Packed(packed) => packed.reset(),
            Self::Ts(ts) => {
                ts.flush();
                ts.reset_parser();
            }
        }
    }
}

/// One of the rendition's access units, and where it falls.
struct Waiting {
    /// (discontinuity sequence, time): compared with the transport stream's
    /// frontier.
    key: (u64, ClockTime),
    frame: TsFrame,
}

/// State of an [`SeekFlags::ACCURATE`] seek across refinement rounds (#173).
///
/// A single-shot linear estimate is exact for CBR and approximate for VBR.
/// With ACCURATE set, the demuxer keeps the seek in flight after forwarding:
/// each flush re-arms `awaiting_pts`, the first post-flush PTS is compared
/// against the target, and a miss beyond [`TsDemuxElement::REFINE_THRESHOLD`]
/// forwards a corrected BYTES seek — same seqnum, one refinement round
/// deeper — re-estimated from an index that now holds anchors observed at
/// the mis-landing. Bounded by `rounds_left`; the last landing is reported
/// regardless.
///
/// [`SeekFlags::ACCURATE`]: crate::event::SeekFlags::ACCURATE
#[derive(Debug)]
struct RefineState {
    /// The last BYTES seek forwarded (carries seqnum + current round).
    seek: SeekEvent,
    /// The TIME target the application asked for.
    target: ClockTime,
    /// Byte offset of the last estimate, to detect a stalled index.
    last_offset: u64,
    /// Corrections still allowed.
    rounds_left: u8,
    /// Armed by each flush: the next PTS seen is a landing to judge.
    awaiting_pts: bool,
}

impl TsDemuxElement {
    /// Wrap a fresh [`TsDemux`].
    pub fn new() -> Self {
        Self::with_demux(TsDemux::new())
    }

    /// Wrap a configured [`TsDemux`] (stream filters etc.).
    pub fn with_demux(demux: TsDemux) -> Self {
        use crate::element::PadId;
        use crate::format::Caps;
        Self {
            demux,
            outputs: vec![
                (PadId(0), Caps::any()),
                (PadId(1), Caps::any()),
                (PadId(2), Caps::any()),
            ],
            drained: false,
            rendition_refused: false,
            refine: None,
            refined_out: None,
            source_axis: None,
            started: false,
            anchored: 0,
            held: Vec::new(),
            scratch: Vec::new(),
            reanchoring: false,
            staged_down: None,
            rendition: None,
            timeline: 0,
            frontier: None,
            waiting: VecDeque::new(),
            budget: None,
            spare: Vec::new(),
        }
    }

    /// The wrapped demuxer.
    pub fn demux(&self) -> &TsDemux {
        &self.demux
    }

    fn pad_for(stream_type: TsStreamType) -> crate::element::PadId {
        use crate::element::PadId;
        if stream_type.is_video() {
            PadId(0)
        } else if stream_type.is_audio() {
            PadId(1)
        } else {
            PadId(2)
        }
    }

    fn route(mut frames: Vec<TsFrame>) -> crate::element::RoutedOutput {
        Self::route_from(&mut frames)
    }

    /// [`route`](Self::route), leaving the emptied list to be used again.
    fn route_from(frames: &mut Vec<TsFrame>) -> crate::element::RoutedOutput {
        // Exactly as long as it will be: two fit inline, and a longer list —
        // a picture and the rendition's sound it let through (#360) — is one
        // allocation, not a doubling series.
        let mut routed =
            crate::element::RoutedOutput(smallvec::SmallVec::with_capacity(frames.len()));
        for frame in frames.drain(..) {
            routed.push(Self::pad_for(frame.stream_type), frame.buffer);
        }
        routed
    }

    /// Order one call's access units around a discontinuity (#343).
    ///
    /// The demuxer flags the first access unit each PID emits on a new
    /// timeline `DISCONT`. Everything before the first such flag in a batch
    /// belongs to the old timeline and must reach downstream *under the old
    /// segment*; everything from it on needs a new one, anchored at the new
    /// timeline's first timestamp so running time carries on where the old
    /// one stopped.
    ///
    /// The executor emits a staged segment ahead of **the buffers of the
    /// call that staged it**, so the two halves cannot leave in one call.
    /// The old timeline's tail goes out now; the new timeline's head is held
    /// and leaves with its segment on the next call — one input buffer
    /// later, and only when a discontinuity is actually crossed. Holding
    /// until then is also what lets the origin be the *earliest* timestamp
    /// of the head, across pads, rather than whichever PID happened to emit
    /// first: audio a few milliseconds ahead of the keyframe would otherwise
    /// start below its own segment.
    ///
    /// `split` is where the new timeline starts in `frames`, if it does:
    /// [`merge`](Self::merge) says, because with a rendition beside the
    /// transport stream that is not simply the first `DISCONT` flag (a
    /// rendition's segment skipped on its own is flagged, and is no new
    /// timeline).
    fn sequence(
        &mut self,
        mut frames: Vec<TsFrame>,
        split: Option<usize>,
        end_of_stream: bool,
    ) -> Vec<TsFrame> {
        if !self.reanchoring {
            let Some(split) = split else {
                self.started |= !frames.is_empty();
                return frames;
            };
            let crossed = self.demux.discontinuities();
            // Nothing has gone out since the last flush, so there is no
            // segment to replace: the executor anchors its lazy one on this
            // very buffer. This is the first buffer after a seek the source
            // flagged `DISCONT`, or a stream that opens on one.
            if !self.started && split == 0 {
                self.started = true;
                self.anchored = crossed;
                return frames;
            }
            // A break that already has its segment: this is a PID reaching
            // the new timeline a call or more after the others did — audio
            // behind a long keyframe, a sparse data stream. It is the same
            // discontinuity, and takes the segment the first one staged. A
            // second, anchored at *this* frame, would move every pad's
            // origin again for a break that was crossed once.
            if crossed == self.anchored {
                return frames;
            }
            self.anchored = crossed;
            self.held = frames.split_off(split);
            self.reanchoring = true;
            self.started = true;
            if !frames.is_empty() {
                return frames;
            }
        } else {
            self.held.append(&mut frames);
        }

        // Release the head once it can say where the new timeline starts —
        // or, at end of stream, whatever it can or cannot say.
        let origin = self.held.iter().filter_map(|f| f.pts).min();
        if origin.is_none() && !end_of_stream {
            return Vec::new();
        }
        if let Some(origin) = origin {
            // `base` is left at zero for the executor to fill in with the
            // running time already consumed — the same hand-off `with_loop`
            // uses for its rewind (#265).
            self.staged_down = Some(Event::Segment(crate::event::SegmentEvent::new_time(
                origin, None,
            )));
        }
        self.reanchoring = false;
        std::mem::take(&mut self.held)
    }
}

impl Default for TsDemuxElement {
    fn default() -> Self {
        Self::new()
    }
}

impl TsDemuxElement {
    /// More of the rendition than this waiting, and the transport stream is
    /// presumed not to be coming: the oldest are let go, out of order, with
    /// a warning. Some forty seconds of AAC; a source that keeps the two in
    /// step holds a segment's worth.
    const MAX_WAITING: usize = 2048;

    /// The discontinuity sequence a buffer's segment is on, when the buffer
    /// is the first of one.
    fn timeline_of(buffer: &Buffer) -> Option<u64> {
        buffer
            .metadata()
            .get::<u64>(DISCONTINUITY_SEQUENCE)
            .copied()
    }

    /// One buffer of the transport stream.
    fn demux_main(&mut self, buffer: Buffer) -> Result<crate::element::RoutedOutput> {
        // A source that knows its timeline breaks here says so on the first
        // buffer after the break — `HlsSrc` after `#EXT-X-DISCONTINUITY`
        // (the precedent is `RtspSrc`'s resume, #206). The break is *before*
        // this buffer's bytes.
        let mut frames = std::mem::take(&mut self.scratch);
        if buffer.metadata().is_discont() {
            frames.append(&mut self.demux.discontinuity());
        }
        // What the break closed is on the timeline being left.
        let closed = frames.len();
        let left = self.timeline;
        if let Some(timeline) = Self::timeline_of(&buffer) {
            self.timeline = timeline;
        }
        if let Err(e) = self.demux.push_into(buffer.as_bytes(), &mut frames) {
            // The list goes back with whatever is in it: the access units
            // of a discontinuity crossed above are not this error's to lose.
            self.scratch = frames;
            return Err(e);
        }
        self.maybe_refine(&frames);
        let (out, split) = if self.rendition.is_none() {
            let split = frames.iter().position(|f| f.buffer.metadata().is_discont());
            (frames, split)
        } else {
            let mut merged = std::mem::take(&mut self.spare);
            let split = self.merge(&mut frames, left, closed, &mut merged);
            self.spare = frames;
            (merged, split)
        };
        let mut out = self.sequence(out, split, false);
        let routed = Self::route_from(&mut out);
        // Whichever list came back — this call's, emptied, when no timeline
        // is being crossed — is the next call's.
        self.scratch = out;
        Ok(routed)
    }

    /// One buffer of the rendition (#360).
    fn demux_rendition(&mut self, buffer: Buffer) -> Result<crate::element::RoutedOutput> {
        let bytes = buffer.as_bytes();
        let budget = self.budget;
        let rendition = self.rendition.get_or_insert_with(|| Rendition {
            reader: RenditionReader::Unknown,
            timeline: 0,
            last: ClockTime::ZERO,
            overruns: 0,
            scratch: Vec::new(),
        });
        if matches!(rendition.reader, RenditionReader::Unknown) {
            if bytes.is_empty() {
                return Ok(crate::element::RoutedOutput::new());
            }
            rendition.reader = RenditionReader::for_bytes(bytes, budget);
        }
        let mut frames = std::mem::take(&mut rendition.scratch);
        if buffer.metadata().is_discont() {
            rendition.reader.discontinuity(&mut frames);
        }
        let closed = frames.len();
        let left = rendition.timeline;
        if let Some(timeline) = Self::timeline_of(&buffer) {
            rendition.timeline = timeline;
        }
        let read = rendition.reader.push_into(bytes, &mut frames);
        // What was read before an error is kept, as the transport stream's
        // is: it is this stream's, not the error's.
        for (i, frame) in frames.drain(..).enumerate() {
            if !frame.stream_type.is_audio() {
                continue;
            }
            let timeline = if i < closed { left } else { rendition.timeline };
            // An unstamped unit goes with the one before it.
            let time = frame.pts.unwrap_or(rendition.last);
            rendition.last = time;
            self.waiting.push_back(Waiting {
                key: (timeline, time),
                frame,
            });
        }
        rendition.scratch = frames;
        read?;
        let mut out = std::mem::take(&mut self.spare);
        let split = self.release(&mut out, false);
        let mut out = self.sequence(out, split, false);
        let routed = Self::route_from(&mut out);
        self.spare = out;
        Ok(routed)
    }

    /// Put one call's access units of the transport stream — `frames`, the
    /// first `closed` of them on timeline `left` and the rest on the current
    /// one — into `out`, each preceded by the rendition's units it passes.
    /// Returns where in `out` a new timeline starts, if one does.
    fn merge(
        &mut self,
        frames: &mut Vec<TsFrame>,
        left: u64,
        closed: usize,
        out: &mut Vec<TsFrame>,
    ) -> Option<usize> {
        if self.rendition.is_none() {
            let split = frames.iter().position(|f| f.buffer.metadata().is_discont());
            out.append(frames);
            return split;
        }
        let mut split = None;
        for (i, frame) in frames.drain(..).enumerate() {
            let timeline = if i < closed { left } else { self.timeline };
            if let Some(time) = frame.dts.or(frame.pts) {
                let key = (timeline, time);
                if self.frontier.is_none() {
                    self.trim_lead(key);
                }
                while self.waiting.front().is_some_and(|w| w.key <= key) {
                    let waiting = self.waiting.pop_front().expect("just looked");
                    if split.is_none() && waiting.key.0 > left {
                        split = Some(out.len());
                    }
                    out.push(waiting.frame);
                }
                if self.frontier.is_none_or(|frontier| key > frontier) {
                    self.frontier = Some(key);
                }
            }
            // The rendition is this presentation's audio; whatever the
            // variant carries of its own is not played beside it. Its
            // timestamps still count above: they say how far the stream has
            // got, which is all a variant with no picture has to say.
            if frame.stream_type.is_audio() {
                continue;
            }
            if split.is_none() && frame.buffer.metadata().is_discont() {
                split = Some(out.len());
            }
            out.push(frame);
        }
        let released = self.release(out, false);
        split.or(released)
    }

    /// The transport stream's first unit since the start or a flush is at
    /// `first`: the rendition's sound that ends before it is let go.
    ///
    /// The source starts both streams at the same place in the playlist,
    /// but their segments need not be cut at the same places, and a live
    /// rendition may be joined a segment earlier than the picture. What
    /// precedes the first picture has nothing to be shown with, and
    /// leaving first it would open the stream's segment seconds early.
    fn trim_lead(&mut self, first: (u64, ClockTime)) {
        let before = self.waiting.len();
        self.waiting.retain(|w| {
            let end = w.key.1 + w.frame.buffer.metadata().duration;
            w.key.0 != first.0 || end > first.1
        });
        let dropped = before - self.waiting.len();
        if dropped > 0 {
            tracing::debug!(
                "tsdemux: {dropped} access unit(s) of the audio rendition precede the stream \
                 they go with, and are dropped"
            );
        }
    }

    /// Move the rendition's units the transport stream has passed — or, with
    /// `all`, every one — onto the end of `out`. Returns where in `out` the
    /// first of them on a timeline the transport stream had not reached
    /// before this call went, if any did.
    fn release(&mut self, out: &mut Vec<TsFrame>, all: bool) -> Option<usize> {
        let reached = self.timeline;
        let mut split = None;
        let mut take = |me: &mut Self, out: &mut Vec<TsFrame>| {
            let waiting = me.waiting.pop_front().expect("just looked");
            if split.is_none() && waiting.key.0 > reached {
                split = Some(out.len());
            }
            out.push(waiting.frame);
        };
        while let Some(front) = self.waiting.front() {
            let passed = self.frontier.is_some_and(|frontier| front.key <= frontier);
            if !(all || passed) {
                break;
            }
            take(self, out);
        }
        let over = self.waiting.len().saturating_sub(Self::MAX_WAITING);
        if over > 0 {
            if let Some(rendition) = &mut self.rendition {
                rendition.overruns += 1;
                let overruns = rendition.overruns;
                if overruns == 1 || overruns.is_power_of_two() {
                    tracing::warn!(
                        "tsdemux: the audio rendition is {} access units ahead of the \
                         stream it goes with, which has stopped or is on another \
                         timeline; letting it through out of step ({overruns} time(s))",
                        self.waiting.len()
                    );
                }
            }
            for _ in 0..over {
                take(self, out);
            }
        }
        split
    }
}

impl TsDemuxElement {
    /// A landing this far off an ACCURATE target triggers a correction.
    ///
    /// Half a second: comfortably above the jitter between a byte offset and
    /// the first PES PTS behind it (a GOP is typically shorter), and small
    /// enough that a VBR miss of seconds is always corrected.
    const REFINE_THRESHOLD: ClockTime = ClockTime::from_millis(500);
    /// Corrections per seek. Each costs a full flush round trip through the
    /// executor; past this the landing is reported as-is.
    const MAX_REFINE_ROUNDS: u8 = 3;

    /// Judge the first post-flush landing of an in-flight ACCURATE seek and
    /// stage a corrected BYTES seek when it missed (#173).
    fn maybe_refine(&mut self, frames: &[TsFrame]) {
        let Some(state) = &mut self.refine else {
            return;
        };
        if !state.awaiting_pts {
            return;
        }
        // The *video* landing, deliberately (#265). This took whichever
        // stream's PTS came first, which on an interleaved TS is normally
        // audio running ahead of video — so refinement converged on a
        // different instant from the one the segment and the picture are
        // driven by. A stream with no video at all falls back to whatever
        // there is.
        let pts = frames
            .iter()
            .find(|f| f.stream_type.is_video())
            .and_then(|f| f.pts)
            .or_else(|| frames.iter().find_map(|f| f.pts));
        let Some(pts) = pts else {
            return;
        };
        state.awaiting_pts = false;

        let err = ClockTime::from_nanos(pts.nanos().abs_diff(state.target.nanos()));
        if err <= Self::REFINE_THRESHOLD || state.rounds_left == 0 {
            tracing::debug!(
                "tsdemux: ACCURATE seek landed at {pts} for target {} (err {err}), done",
                state.target
            );
            self.refine = None;
            return;
        }
        // The index has been improving the whole time: the mis-landed round's
        // packets were observed at their true offsets, so the anchors now
        // bracket (or closely precede) the target.
        let next = self.demux.estimate_byte_offset(state.target);
        match next {
            Some(offset) if offset != state.last_offset => {
                state.rounds_left -= 1;
                state.last_offset = offset;
                let refined = state
                    .seek
                    .derive_refined(SegmentFormat::Bytes, SeekPosition::set(offset as i64));
                tracing::debug!(
                    "tsdemux: ACCURATE seek landed at {pts} for target {} (err {err}), \
                     round {} corrects to byte {offset}",
                    state.target,
                    refined.refine_round(),
                );
                state.seek = refined.clone();
                self.refined_out = Some(Event::Seek(refined));
            }
            _ => {
                // Same estimate again (or none): the index can do no better,
                // and repeating the seek would loop on the same landing.
                tracing::debug!(
                    "tsdemux: ACCURATE seek stuck at {pts} for target {} (err {err}), \
                     index cannot improve — reporting the landing",
                    state.target
                );
                self.refine = None;
            }
        }
    }
}

impl TsDemuxElement {
    /// A TIME seek, behind a source that takes TIME seeks (#346): passed on
    /// as it is, less one flag.
    ///
    /// The seek's target is a position in the content, and so is what the
    /// source counts in — the timestamps in the stream are neither, and the
    /// executor maps them onto the content from where the source says it
    /// landed (`stream_anchor`). So there is nothing to estimate and nothing
    /// to refine. It still goes through `forward`, for two reasons: the
    /// executor keeps the original's target, rate and stop for the pads'
    /// new segment, and `ACCURATE` comes off. With it, the source's own
    /// segment would start at the *request* rather than at its landing, and
    /// the landing is what the mapping needs. Accuracy is not lost: the
    /// pads' segment starts at the target whichever way it was asked.
    fn pass_on(&mut self, seek: &SeekEvent) -> EventResult {
        let mut passed = seek
            .derive(SegmentFormat::Time, seek.start.clone())
            .with_stop(seek.stop.clone());
        passed.flags = seek.flags.without(SeekFlags::ACCURATE);
        self.refine = None;
        self.refined_out = None;
        EventResult::forward(Event::Seek(passed))
    }
}

impl crate::element::Demuxer for TsDemuxElement {
    fn demux(&mut self, buffer: Buffer) -> Result<crate::element::RoutedOutput> {
        if buffer.metadata().stream_id != 0 {
            if !self.demux.takes_audio() {
                // A demuxer built to give no sound has no `audio` pad linked:
                // read, the rendition would be shed a frame at a time at the
                // pad, and counted as dropped by whoever counts (#419).
                if !std::mem::replace(&mut self.rendition_refused, true) {
                    tracing::warn!(
                        "TsDemuxElement: an audio rendition is arriving at a demuxer that \
                         takes no audio — it is not read. Ask the source for none \
                         (HlsSrcConfig::with_audio(AudioSelect::Off))"
                    );
                }
                return Ok(crate::element::RoutedOutput::new());
            }
            return self.demux_rendition(buffer);
        }
        self.demux_main(buffer)
    }

    fn produce(&mut self) -> Result<crate::element::DemuxerProduce> {
        // Reached at EOS: drain the trailing partial frames once, keeping
        // their routing, then report end of stream.
        if self.drained {
            return Ok(crate::element::DemuxerProduce::Eos);
        }
        self.drained = true;
        let mut tail = self.demux.flush();
        if let Some(rendition) = &mut self.rendition {
            let mut frames = Vec::new();
            rendition.reader.flush_into(&mut frames);
            let timeline = rendition.timeline;
            self.waiting
                .extend(
                    frames
                        .into_iter()
                        .filter(|f| f.stream_type.is_audio())
                        .map(|frame| Waiting {
                            key: (timeline, frame.pts.unwrap_or(ClockTime::MAX)),
                            frame,
                        }),
                );
        }
        let mut out = Vec::new();
        let timeline = self.timeline;
        let split = self.merge(&mut tail, timeline, 0, &mut out);
        // Nothing more is coming to pass what waits: all of it goes.
        let released = self.release(&mut out, true);
        Ok(crate::element::DemuxerProduce::Routed(Self::route(
            self.sequence(out, split.or(released), true),
        )))
    }

    fn pad_name(&self, pad: crate::element::PadId) -> String {
        match pad.0 {
            0 => "video".into(),
            1 => "audio".into(),
            _ => "data".into(),
        }
    }

    fn outputs(&self) -> &[(crate::element::PadId, crate::format::Caps)] {
        &self.outputs
    }

    fn on_pad_added(&mut self, _callback: crate::element::PadAddedCallback) {}

    fn name(&self) -> &str {
        "tsdemux"
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.demux.store_mut().set_budget(budget);
        if let Some(rendition) = &mut self.rendition {
            rendition.reader.set_output_budget(budget);
        }
        self.budget = Some(budget);
    }

    /// TIME in, BYTES out — the whole reason this element participates in
    /// seeking at all. Declared so `filesrc ! tsdemux` reports itself
    /// TIME-seekable before anyone tries.
    fn seek_translations(&self) -> Vec<crate::pipeline::seek::SeekTranslation> {
        vec![crate::pipeline::seek::SeekTranslation {
            from: crate::event::SegmentFormat::Time,
            to: crate::event::SegmentFormat::Bytes,
            // A fed TS demuxer never learns the duration: it sees a byte
            // stream from wherever the source happens to be, and the last PCR
            // it has seen is a floor, not a total.
            duration: None,
        }]
    }

    /// Translate a TIME seek into a BYTES seek on the source.
    ///
    /// Refuses (leaves the event to travel further upstream) when the index
    /// cannot answer — under ~200 ms of stream seen, or a stream with no
    /// usable PCR. Inventing an offset would land the source in the middle of
    /// a packet and desynchronise the parse.
    fn handle_upstream_event(&mut self, event: &Event) -> EventResult {
        let Event::Seek(seek) = event else {
            return EventResult::NotHandled;
        };
        if seek.format != SegmentFormat::Time {
            return EventResult::NotHandled;
        }
        // Only absolute targets: Current/End-relative would need a position
        // and a duration this element does not have.
        if seek.start.seek_type != SeekType::Set {
            return EventResult::NotHandled;
        }
        if self.source_axis == Some(SegmentFormat::Time) {
            return self.pass_on(seek);
        }
        let target = ClockTime::from_nanos(seek.start.position.max(0) as u64);
        let Some(offset) = self.demux.estimate_byte_offset(target) else {
            // Nothing has said what the source counts in — no segment yet,
            // so no data either, which is why there is no estimate. Pass
            // the seek on as it is: a source that counts in time takes it,
            // and one that counts in bytes refuses it, as this would have.
            if self.source_axis.is_none() {
                return self.pass_on(seek);
            }
            tracing::debug!(
                "tsdemux: byte index too thin ({} anchors) to place {target}",
                self.demux.index().len()
            );
            return EventResult::NotHandled;
        };
        tracing::debug!("tsdemux: TIME {target} estimated at byte {offset}");
        let derived = seek.derive(SegmentFormat::Bytes, SeekPosition::set(offset as i64));
        // ACCURATE (#173): keep the seek in flight — the first post-flush PTS
        // is judged in `maybe_refine`, which stages corrections through
        // `take_upstream_event`. A new seek (any flavour) supersedes an old
        // refinement: its epoch outranks every round of the previous seqnum.
        self.refine = if seek.flags.contains(SeekFlags::ACCURATE) {
            Some(RefineState {
                seek: derived.clone(),
                target,
                last_offset: offset,
                rounds_left: Self::MAX_REFINE_ROUNDS,
                awaiting_pts: false,
            })
        } else {
            None
        };
        self.refined_out = None;
        EventResult::forward(Event::Seek(derived))
    }

    /// Learn where the source landed, how big the stream is — and which
    /// axis the source counts on, which is what its next seek has to be in.
    fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
        if let Event::Segment(seg) = &event {
            self.source_axis = Some(seg.format);
            if seg.format == SegmentFormat::Bytes {
                self.demux.set_stream_position(seg.start.max(0) as u64);
                self.demux
                    .set_stream_total(u64::try_from(seg.stop).ok().filter(|_| seg.stop >= 0));
            }
        }
        if matches!(event, Event::FlushStart) {
            self.reset();
        }
        Some(event)
    }

    /// The access units still being assembled, each to its pad, and then a
    /// clean slate: a seek back from the end starts from it.
    fn flush(&mut self) -> Result<crate::element::RoutedOutput> {
        let routed = Self::route(self.demux.flush());
        self.reset();
        Ok(routed)
    }

    fn take_upstream_event(&mut self) -> Option<Event> {
        self.refined_out.take()
    }

    fn take_downstream_event(&mut self) -> Option<Event> {
        self.staged_down.take()
    }
}

impl TsDemuxElement {
    /// Drop the half-assembled access units and the PSI state, keeping the
    /// byte index — that index is what makes the *next* seek possible.
    fn reset(&mut self) {
        self.demux.reset_parser();
        // The rendition forgets its position with the stream it goes with,
        // and what waited is on the far side of the seek.
        if let Some(rendition) = &mut self.rendition {
            rendition.reader.reset();
        }
        self.waiting.clear();
        self.frontier = None;
        // A post-seek EOS must drain again.
        self.drained = false;
        // Each flush starts a fresh landing: the next PTS judges it (#173).
        if let Some(state) = &mut self.refine {
            state.awaiting_pts = true;
        }
        // Whatever timeline was being crossed into is abandoned with the
        // rest: the executor un-anchors every pad on the flush, and the
        // first buffer after it anchors them again.
        self.started = false;
        self.held.clear();
        self.reanchoring = false;
        self.staged_down = None;
        // And every break so far is behind the flush.
        self.anchored = self.demux.discontinuities();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::MemoryHandle;
    use crate::metadata::Metadata;

    // ========================================================================
    // Byte index / sync (#163 phase B)
    // ========================================================================

    /// Build a 188-byte packet on `pid` carrying `pcr` (90 kHz ticks) in its
    /// adaptation field. Payload is 0xFF so a stray 0x47 can never appear.
    fn pcr_packet(pid: u16, pcr: u64) -> Vec<u8> {
        let mut p = vec![0xFFu8; TS_PACKET_SIZE];
        p[0] = 0x47;
        p[1] = ((pid >> 8) as u8) & 0x1F;
        p[2] = (pid & 0xFF) as u8;
        p[3] = 0x20; // adaptation field only
        p[4] = (TS_PACKET_SIZE - 5) as u8;
        p[5] = 0x10; // PCR_flag
        p[6] = (pcr >> 25) as u8;
        p[7] = (pcr >> 17) as u8;
        p[8] = (pcr >> 9) as u8;
        p[9] = (pcr >> 1) as u8;
        p[10] = ((pcr & 1) as u8) << 7;
        p[11] = 0;
        p
    }

    /// A packet with no adaptation field, so no PCR.
    fn plain_packet(pid: u16) -> Vec<u8> {
        let mut p = vec![0xFFu8; TS_PACKET_SIZE];
        p[0] = 0x47;
        p[1] = ((pid >> 8) as u8) & 0x1F;
        p[2] = (pid & 0xFF) as u8;
        p[3] = 0x10; // payload only
        p
    }

    /// A program as a muxer writes it: video access units of every size
    /// from a few bytes to many packets, and a data stream beside them.
    fn muxed_program() -> Vec<u8> {
        use crate::elements::mux::{PesOptions, TsMux, TsMuxConfig, TsMuxStreamType, TsMuxTrack};
        let mut mux = TsMux::new(
            TsMuxConfig::new()
                .add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video())
                .add_track(TsMuxTrack::new(258, TsMuxStreamType::Klv).private_data()),
        );
        let mut stream = Vec::new();
        for n in 0..60usize {
            let len = [9, 150, 700, 3_000, 12_000][n % 5];
            let mut unit = vec![0, 0, 0, 1, 0x41];
            // Never a start code, and never a sync byte.
            unit.extend((0..len).map(|i| 0x80 | ((i + n) as u8 & 0x3f)));
            let pts = ClockTime::from_millis(1_000 + n as u64 * 40);
            let options = PesOptions {
                random_access: n % 10 == 0,
            };
            stream.extend(
                mux.write_pes_with(256, &unit, Some(pts), None, options)
                    .unwrap(),
            );
            if n % 3 == 0 {
                let data: Vec<u8> = (0..40).map(|i| 0x90 | ((i + n) as u8 & 0x0f)).collect();
                stream.extend(mux.write_pes(258, &data, Some(pts), None).unwrap());
            }
        }
        stream
    }

    /// What came out of a demuxer, as something two runs can be compared by.
    fn told(frames: &[TsFrame]) -> Vec<(u16, Option<ClockTime>, Vec<u8>)> {
        frames
            .iter()
            .map(|f| (f.pid, f.pts, f.buffer.as_bytes().to_vec()))
            .collect()
    }

    /// The input is read where it lies now (#381), and a packet cut in two
    /// by the end of a call is put back together on its own. However the
    /// stream is cut — on the packet grid, a byte off it, a byte at a time,
    /// at the sizes a socket delivers — the access units are the ones the
    /// whole stream gives in one call.
    #[test]
    fn however_the_stream_is_cut_the_access_units_are_the_same() {
        let stream = muxed_program();
        let whole = {
            let mut demux = TsDemux::new();
            let mut frames = demux.push(&stream).unwrap();
            frames.extend(demux.flush());
            told(&frames)
        };
        assert!(whole.len() > 70, "{} access units", whole.len());

        for cut in [1, 7, 187, 188, 189, 376, 1_000, 1_316, 4_096, 65_536] {
            let mut demux = TsDemux::new();
            // Told as they come and let go of: a consumer holding every
            // access unit of a stream holds every slot of the arena.
            let mut frames = Vec::new();
            for chunk in stream.chunks(cut) {
                frames.extend(told(&demux.push(chunk).unwrap()));
            }
            frames.extend(told(&demux.flush()));
            assert!(frames == whole, "cut every {cut} bytes");
            let stats = demux.stats();
            assert_eq!(stats.sync_errors, 0, "cut every {cut} bytes");
            assert_eq!(
                stats.bytes_processed,
                stream.len() as u64,
                "cut every {cut} bytes"
            );
        }
    }

    /// A packet's head is only joined to the bytes that follow when those
    /// bytes are its tail. If the stream slipped between two calls — bytes
    /// lost on the way — sync is found again as it is found the first
    /// time, and the stream carries on.
    #[test]
    fn a_stream_that_slips_between_two_calls_is_found_again() {
        let stream = muxed_program();
        let whole = {
            let mut demux = TsDemux::new();
            let mut frames = demux.push(&stream).unwrap();
            frames.extend(demux.flush());
            told(&frames)
        };

        // Sixty bytes into a packet, then fifty bytes that never arrive.
        let cut = 20 * TS_PACKET_SIZE + 60;
        let mut demux = TsDemux::new();
        let mut frames = told(&demux.push(&stream[..cut]).unwrap());
        frames.extend(told(&demux.push(&stream[cut + 50..]).unwrap()));
        frames.extend(told(&demux.flush()));

        assert!(demux.stats().sync_errors >= 1, "the slip was noticed");
        assert!(
            frames.len() + 3 >= whole.len(),
            "{} of {}",
            frames.len(),
            whole.len()
        );
        assert_eq!(frames.last(), whole.last(), "and the stream carried on");
    }

    /// Hand-build a routed frame carrying only what `maybe_refine` reads.
    fn frame_with_pts(pts: ClockTime) -> TsFrame {
        let arena = crate::memory::SharedArena::new(64, 2).unwrap();
        let slot = arena.acquire().unwrap();
        TsFrame {
            buffer: Buffer::new(MemoryHandle::with_len(slot, 8), Metadata::from_sequence(0)),
            pid: 0x100,
            stream_type: TsStreamType::H264,
            pts: Some(pts),
            dts: None,
        }
    }

    /// #173: an ACCURATE seek that lands off-target stages a corrected BYTES
    /// seek — same seqnum, next refinement round — from an index improved by
    /// the mis-landing itself, and stops once the landing is close enough.
    #[test]
    fn an_accurate_seek_stages_corrections_until_it_lands() {
        let mut el = TsDemuxElement::new();
        use crate::element::Demuxer;

        // A misleadingly slow start: anchors at (0s, 0) and (1s, packet 100).
        // Extrapolating 5s from these lands at packet 500 — far short on a
        // stream whose real rate ramps up.
        let mut head = pcr_packet(0x100, 0);
        for _ in 0..99 {
            head.extend(plain_packet(0x100));
        }
        head.extend(pcr_packet(0x100, 90_000));
        el.demux.push(&head).unwrap();

        let target = ClockTime::from_secs(5);
        let seek = SeekEvent::new_time(target)
            .with_flags(SeekFlags::FLUSH | SeekFlags::KEY_UNIT | SeekFlags::ACCURATE);
        let result = el.handle_upstream_event(&Event::Seek(seek.clone()));
        let EventResult::Forward(translated) = result else {
            panic!("expected a translated seek, got {result:?}");
        };
        let Event::Seek(bytes_seek) = &*translated else {
            panic!("expected a BYTES seek");
        };
        let first_offset = bytes_seek.start.position as u64;
        assert_eq!(first_offset, 500 * TS_PACKET_SIZE as u64);

        // The flush trio arrives; the demuxer arms itself to judge the next
        // PTS. The source's Segment reports where it actually resumed.
        el.handle_downstream_event(Event::FlushStart);
        el.handle_downstream_event(Event::Segment(crate::event::SegmentEvent::new_bytes(
            first_offset,
            None,
        )));
        // A PCR observed at the landing: the index learns (2s, packet 500).
        el.demux.push(&pcr_packet(0x100, 2 * 90_000)).unwrap();

        // The first post-flush frame says 2s — a 3-second miss.
        el.maybe_refine(&[frame_with_pts(ClockTime::from_secs(2))]);
        let refined = el.take_upstream_event().expect("a correction was staged");
        let Event::Seek(refined) = refined else {
            panic!("expected a refined seek");
        };
        assert_eq!(refined.seqnum(), seek.seqnum(), "same logical seek");
        assert_eq!(refined.refine_round(), 1);
        assert!(refined.epoch() > seek.epoch(), "the correction outranks");
        // Local slope at the landing: (1s, 100p) -> (2s, 500p) is 400 p/s, so
        // 5s ≈ packet 500 + 3 x 400 = 1700.
        assert_eq!(refined.start.position as u64, 1700 * TS_PACKET_SIZE as u64);
        assert!(el.take_upstream_event().is_none(), "staged exactly once");

        // Round 2 lands within the threshold: refinement ends, nothing more
        // is staged, and the executor is free to post SeekDone.
        el.handle_downstream_event(Event::FlushStart);
        el.maybe_refine(&[frame_with_pts(ClockTime::from_millis(4_800))]);
        assert!(el.take_upstream_event().is_none());
        assert!(el.refine.is_none(), "the seek is no longer in flight");
    }

    /// What the element tests below feed and watch.
    mod breaks {
        use super::*;
        use crate::codec::adts::AdtsConfig;
        use crate::element::Demuxer;
        use crate::elements::mux::{TsMux, TsMuxConfig, TsMuxStreamType, TsMuxTrack};
        use crate::memory::SharedArena;

        const VIDEO: u16 = 256;
        const AUDIO: u16 = 257;

        pub fn mux() -> TsMux {
            TsMux::new(
                TsMuxConfig::new()
                    .add_track(TsMuxTrack::new(VIDEO, TsMuxStreamType::H264).video())
                    .add_track(TsMuxTrack::new(AUDIO, TsMuxStreamType::AacAdts).audio()),
            )
        }

        /// One video access unit, as the packets that carry it.
        pub fn video(mux: &mut TsMux, ms: u64) -> Vec<u8> {
            let mut au = vec![0, 0, 0, 1, 0x65];
            au.resize(400, 0x11);
            mux.write_pes(VIDEO, &au, Some(ClockTime::from_millis(ms)), None)
                .unwrap()
        }

        /// One ADTS frame, as the packets that carry it.
        pub fn audio(mux: &mut TsMux, ms: u64) -> Vec<u8> {
            let config = AdtsConfig {
                object_type: 2,
                frequency_index: 3,
                channel_configuration: 2,
            };
            let mut frame = config.header(100).unwrap().to_vec();
            frame.resize(frame.len() + 100, 0x22);
            mux.write_pes(AUDIO, &frame, Some(ClockTime::from_millis(ms)), None)
                .unwrap()
        }

        /// What one call to the element produced.
        pub struct Call {
            /// `(is video, flagged DISCONT)` for each access unit out.
            pub units: Vec<(bool, bool)>,
            /// The segment the call staged, if it staged one.
            pub segment: Option<ClockTime>,
        }

        /// Feed `bytes` as one input buffer and report what came of it.
        pub fn feed(el: &mut TsDemuxElement, bytes: &[u8], discont: bool) -> Call {
            let arena = SharedArena::new(bytes.len().max(188), 1).unwrap();
            let mut slot = arena.acquire().unwrap();
            slot.data_mut()[..bytes.len()].copy_from_slice(bytes);
            let mut metadata = Metadata::from_sequence(0);
            if discont {
                metadata = metadata.discont();
            }
            let routed = el
                .demux(Buffer::new(
                    MemoryHandle::with_len(slot, bytes.len()),
                    metadata,
                ))
                .unwrap();
            let units = routed
                .0
                .iter()
                .map(|(pad, buffer)| (pad.0 == 0, buffer.metadata().is_discont()))
                .collect();
            let segment = el.take_downstream_event().map(|event| match event {
                Event::Segment(segment) => ClockTime::from_nanos(segment.start as u64),
                other => panic!("staged {other:?}"),
            });
            Call { units, segment }
        }

        /// One access unit out of the element, as the rendition tests see it.
        #[derive(Debug, Clone, Copy, PartialEq)]
        pub struct Unit {
            pub video: bool,
            /// Decode time where there is one, else presentation time: the
            /// order the merge keeps.
            pub at: ClockTime,
            pub stream_id: u32,
            pub discont: bool,
        }

        fn units(routed: &crate::element::RoutedOutput) -> Vec<Unit> {
            routed
                .0
                .iter()
                .map(|(pad, buffer)| {
                    let meta = buffer.metadata();
                    Unit {
                        video: pad.0 == 0,
                        at: meta.effective_dts(),
                        stream_id: meta.stream_id,
                        discont: meta.is_discont(),
                    }
                })
                .collect()
        }

        /// Feed `bytes` as one input buffer of stream `stream` — 0 for the
        /// transport stream, [`AUDIO_RENDITION_STREAM`] for the rendition —
        /// the first of a segment on timeline `dsn` when one is given.
        ///
        /// [`AUDIO_RENDITION_STREAM`]: crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM
        pub fn feed_from(
            el: &mut TsDemuxElement,
            bytes: &[u8],
            stream: u32,
            discont: bool,
            dsn: Option<u64>,
        ) -> (Vec<Unit>, Option<ClockTime>) {
            let arena = SharedArena::new(bytes.len().max(188), 1).unwrap();
            let mut slot = arena.acquire().unwrap();
            slot.data_mut()[..bytes.len()].copy_from_slice(bytes);
            let mut metadata = Metadata::from_sequence(0);
            metadata.stream_id = stream;
            if discont {
                metadata = metadata.discont();
            }
            if let Some(dsn) = dsn {
                metadata.set(DISCONTINUITY_SEQUENCE, dsn);
            }
            let routed = el
                .demux(Buffer::new(
                    MemoryHandle::with_len(slot, bytes.len()),
                    metadata,
                ))
                .unwrap();
            let segment = el.take_downstream_event().map(|event| match event {
                Event::Segment(segment) => ClockTime::from_nanos(segment.start as u64),
                other => panic!("staged {other:?}"),
            });
            (units(&routed), segment)
        }

        /// What the element lets out at end of stream.
        pub fn drain(el: &mut TsDemuxElement) -> (Vec<Unit>, Option<ClockTime>) {
            let mut out = Vec::new();
            loop {
                match el.produce().unwrap() {
                    crate::element::DemuxerProduce::Routed(routed) => out.extend(units(&routed)),
                    crate::element::DemuxerProduce::Eos => break,
                    other => panic!("at end of stream: {other:?}"),
                }
            }
            let segment = el.take_downstream_event().map(|event| match event {
                Event::Segment(segment) => ClockTime::from_nanos(segment.start as u64),
                other => panic!("staged {other:?}"),
            });
            (out, segment)
        }

        /// A packed audio segment: a timestamp tag for `ms`, then `count`
        /// ADTS frames.
        pub fn packed(ms: u64, count: usize) -> Vec<u8> {
            let config = AdtsConfig {
                object_type: 2,
                frequency_index: 3,
                channel_configuration: 2,
            };
            let mut bytes = crate::codec::id3::timestamp_tag(ms * 90);
            for _ in 0..count {
                bytes.extend_from_slice(&config.header(60).unwrap());
                bytes.extend(std::iter::repeat_n(0x33, 60));
            }
            bytes
        }

        /// Whether `units` leave in the order of their times, a rendition's
        /// sound ahead of a picture it ties with.
        pub fn in_time_order(units: &[Unit]) -> bool {
            units
                .windows(2)
                .all(|w| w[0].at < w[1].at || (w[0].at == w[1].at && (!w[0].video || w[1].video)))
        }
    }

    /// One break, one segment — however many calls its streams take to
    /// arrive on the far side of it.
    ///
    /// Each PID's first access unit on a new timeline is flagged, and they
    /// need not come out together: sound can trail a long keyframe by
    /// several input buffers. The second flag used to look like a second
    /// discontinuity, and staged a second segment anchored at *that* frame —
    /// every pad's origin moved twice for a break that was crossed once.
    #[test]
    fn a_break_is_anchored_once_however_late_its_other_streams_arrive() {
        use breaks::*;
        let mut el = TsDemuxElement::new();

        let mut old = mux();
        let mut calls = vec![
            feed(&mut el, &video(&mut old, 1_000), false),
            feed(&mut el, &audio(&mut old, 1_000), false),
            feed(&mut el, &video(&mut old, 1_040), false),
            feed(&mut el, &audio(&mut old, 1_021), false),
        ];
        assert!(calls.iter().all(|call| call.segment.is_none()));

        // Another encoder, another clock — and its sound starts three
        // pictures after its first picture.
        let mut new = mux();
        calls.clear();
        calls.push(feed(&mut el, &video(&mut new, 900_000), true));
        calls.push(feed(&mut el, &video(&mut new, 900_040), false));
        calls.push(feed(&mut el, &video(&mut new, 900_080), false));
        calls.push(feed(&mut el, &audio(&mut new, 900_100), false));
        calls.push(feed(&mut el, &audio(&mut new, 900_121), false));
        calls.push(feed(&mut el, &video(&mut new, 900_120), false));

        let staged: Vec<(usize, ClockTime)> = calls
            .iter()
            .enumerate()
            .filter_map(|(i, call)| call.segment.map(|at| (i, at)))
            .collect();
        assert_eq!(staged.len(), 1, "one segment for one break: {staged:?}");
        assert_eq!(staged[0].1, ClockTime::from_millis(900_000));

        // And the case really was the one described: the sound's first
        // access unit on the new timeline came out flagged, in a call after
        // the one that staged the segment.
        let late = calls
            .iter()
            .position(|call| call.units.contains(&(false, true)))
            .expect("the new timeline's first audio frame is flagged");
        assert!(
            late > staged[0].0,
            "audio at call {late}, segment at {}",
            staged[0].0
        );
        assert_eq!(el.demux().discontinuities(), 1);
    }

    /// A rendition's sound leaves interleaved with the pictures, by time,
    /// and the transport stream's own sound does not leave at all (#360).
    ///
    /// The source sends a segment of sound ahead of the pictures it goes
    /// with; out of the element it must not be a segment ahead, or a
    /// pipeline whose branches pace against each other stalls.
    #[test]
    fn a_rendition_leaves_interleaved_with_the_stream_by_time() {
        use crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM as RENDITION;
        use breaks::*;
        let mut el = TsDemuxElement::new();
        let mut out = Vec::new();

        // Six frames of sound, 1000 ms to 1106.7 ms, all at once.
        let (units, _) = feed_from(&mut el, &packed(1_000, 6), RENDITION, false, Some(0));
        assert!(units.is_empty(), "sound waits for the pictures: {units:?}");

        let mut ts = mux();
        let mut first = true;
        for ms in [1_000, 1_040, 1_080, 1_120] {
            let (units, _) = feed_from(&mut el, &video(&mut ts, ms), 0, false, first.then_some(0));
            first = false;
            out.extend(units);
            // The variant's own sound, which the rendition replaces — and
            // which says how far the stream has got.
            let (units, _) = feed_from(&mut el, &audio(&mut ts, ms), 0, false, None);
            out.extend(units);
        }
        out.extend(drain(&mut el).0);

        assert!(in_time_order(&out), "{out:#?}");
        let sound: Vec<_> = out.iter().filter(|u| !u.video).collect();
        assert_eq!(
            sound.len(),
            6,
            "every frame of the rendition, and only those"
        );
        assert!(
            sound
                .iter()
                .all(|u| u.stream_id == u32::from(PackedAudio::PID))
        );
        assert_eq!(out.iter().filter(|u| u.video).count(), 4);
        // A count of samples, not a sum of rounded frame lengths.
        let fifth = 5 * 1024 * 1_000_000_000 / 48_000;
        assert_eq!(sound[5].at, ClockTime::from_nanos(1_000_000_000 + fifth));
    }

    /// A demuxer built for pictures alone does not read a rendition: its
    /// `audio` pad is not linked, so every frame of it would be shed there,
    /// one at a time, and counted as a drop (#419).
    #[test]
    fn a_video_only_demuxer_does_not_read_a_rendition() {
        use crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM as RENDITION;
        use breaks::*;
        let mut el = TsDemuxElement::with_demux(TsDemux::video_only());
        let mut out = Vec::new();

        let (units, _) = feed_from(&mut el, &packed(1_000, 6), RENDITION, false, Some(0));
        out.extend(units);
        let mut ts = mux();
        let mut first = true;
        for ms in [1_000, 1_040, 1_080, 1_120] {
            let (units, _) = feed_from(&mut el, &video(&mut ts, ms), 0, false, first.then_some(0));
            first = false;
            out.extend(units);
            let (units, _) = feed_from(&mut el, &packed(ms + 200, 2), RENDITION, false, None);
            out.extend(units);
        }
        out.extend(drain(&mut el).0);

        assert_eq!(out.iter().filter(|u| u.video).count(), 4);
        assert!(out.iter().all(|u| u.video), "no sound at all: {out:#?}");
        assert!(el.rendition.is_none(), "and none kept waiting");
    }

    /// Across a discontinuity, timestamps are not compared: the rendition's
    /// sound on the far side waits for the pictures to get there, however
    /// small its timestamps — and the break is anchored once, for both.
    #[test]
    fn a_rendition_waits_for_the_stream_to_cross_a_break() {
        use crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM as RENDITION;
        use breaks::*;
        let mut el = TsDemuxElement::new();
        let mut out = Vec::new();
        let mut segments = Vec::new();
        let mut take = |(units, segment): (Vec<Unit>, Option<ClockTime>)| {
            out.extend(units);
            segments.extend(segment);
            out.clone()
        };

        let mut old = mux();
        take(feed_from(
            &mut el,
            &packed(1_000, 3),
            RENDITION,
            false,
            Some(0),
        ));
        take(feed_from(
            &mut el,
            &video(&mut old, 1_000),
            0,
            false,
            Some(0),
        ));
        take(feed_from(&mut el, &video(&mut old, 1_040), 0, false, None));

        // The advertisement: its sound comes first, on timeline 1, with a
        // clock that starts far below the programme's.
        let so_far = take(feed_from(
            &mut el,
            &packed(200, 3),
            RENDITION,
            true,
            Some(1),
        ));
        let before = so_far.len();
        assert!(
            so_far.iter().all(|u| u.at >= ClockTime::from_millis(1_000)),
            "the advertisement's sound waits for its pictures: {so_far:#?}"
        );

        let mut new = mux();
        for (i, ms) in [200, 240, 280].into_iter().enumerate() {
            let first = i == 0;
            take(feed_from(
                &mut el,
                &video(&mut new, ms),
                0,
                first,
                first.then_some(1),
            ));
        }
        take(drain(&mut el));
        drop(take);

        // Everything of the programme, then everything of the advertisement.
        let programme = |u: &Unit| u.at >= ClockTime::from_millis(1_000);
        let first_ad = out.iter().position(|u| !programme(u)).unwrap();
        assert!(first_ad >= before);
        assert!(out[..first_ad].iter().all(programme), "{out:#?}");
        assert!(out[first_ad..].iter().all(|u| !programme(u)), "{out:#?}");
        assert!(in_time_order(&out[first_ad..]), "{out:#?}");
        assert_eq!(out.iter().filter(|u| !u.video).count(), 6);

        // One break, one segment, at the earliest of either stream's first
        // unit beyond it — and each stream's first unit says it is one.
        assert_eq!(segments, [ClockTime::from_millis(200)]);
        let flagged: Vec<_> = out.iter().filter(|u| u.discont).collect();
        assert_eq!(flagged.len(), 2, "{flagged:#?}");
        assert!(flagged.iter().all(|u| u.at == ClockTime::from_millis(200)));
    }

    /// Sound from before the first picture has nothing to be shown with: a
    /// rendition joined a segment early does not open the stream early.
    #[test]
    fn sound_ahead_of_the_first_picture_is_let_go() {
        use crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM as RENDITION;
        use breaks::*;
        let mut el = TsDemuxElement::new();
        // Two seconds of sound before the picture starts, and some after.
        feed_from(&mut el, &packed(8_000, 100), RENDITION, false, Some(0));
        let mut ts = mux();
        let mut out = Vec::new();
        for ms in [10_000, 10_040] {
            out.extend(feed_from(&mut el, &video(&mut ts, ms), 0, false, None).0);
        }
        out.extend(drain(&mut el).0);
        let sound: Vec<_> = out.iter().filter(|u| !u.video).collect();
        // The frame that straddles the first picture stays.
        let first = sound[0].at;
        assert!(first <= ClockTime::from_millis(10_000), "{first:?}");
        assert!(first > ClockTime::from_millis(9_970), "{first:?}");
        assert!(in_time_order(&out), "{out:#?}");
    }

    /// A flushing seek leaves nothing of the rendition waiting: what waited
    /// was on the far side of the seek.
    #[test]
    fn a_flush_lets_go_of_the_waiting_sound() {
        use crate::element::Demuxer;
        use crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM as RENDITION;
        use breaks::*;
        let mut el = TsDemuxElement::new();
        // Not ahead of the first picture after the seek, where `trim_lead`
        // would let it go.
        feed_from(&mut el, &packed(5_020, 4), RENDITION, false, Some(0));
        el.handle_downstream_event(Event::FlushStart);
        let mut ts = mux();
        let mut out = feed_from(&mut el, &video(&mut ts, 5_000), 0, false, Some(0)).0;
        out.extend(feed_from(&mut el, &video(&mut ts, 5_040), 0, false, None).0);
        out.extend(drain(&mut el).0);
        assert!(out.iter().all(|u| u.video), "{out:#?}");
    }

    /// A seek drops the access unit still being assembled (#832): a picture
    /// has no end of its own, so one is always held, and it would come out
    /// after the seek, or at the end of the stream.
    #[test]
    fn a_seek_drops_the_unit_being_assembled() {
        use crate::element::Demuxer;
        use breaks::*;
        let held = |seek: bool| {
            let mut el = TsDemuxElement::new();
            let mut ts = mux();
            feed(&mut el, &video(&mut ts, 1_000), false);
            feed(&mut el, &video(&mut ts, 1_040), false);
            if seek {
                el.handle_downstream_event(Event::FlushStart);
            }
            el.flush().unwrap().0.len()
        };
        assert_eq!(held(false), 1, "the last picture is held until the end");
        assert_eq!(held(true), 0, "and not past a seek");
    }

    /// At end of stream whatever waits leaves, and sound the pictures never
    /// reached is not lost.
    #[test]
    fn at_the_end_the_waiting_sound_leaves() {
        use crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM as RENDITION;
        use breaks::*;
        let mut el = TsDemuxElement::new();
        let mut ts = mux();
        let mut out = feed_from(&mut el, &video(&mut ts, 1_000), 0, false, Some(0)).0;
        out.extend(feed_from(&mut el, &packed(1_000, 10), RENDITION, false, Some(0)).0);
        let (tail, segment) = drain(&mut el);
        out.extend(tail);
        assert_eq!(segment, None);
        assert_eq!(out.iter().filter(|u| !u.video).count(), 10);
        assert!(in_time_order(&out), "{out:#?}");
    }

    /// A stream that stops while its rendition goes on does not hold the
    /// sound for ever: past a bound the oldest leave, out of step.
    #[test]
    fn a_rendition_far_ahead_is_let_through() {
        use crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM as RENDITION;
        use breaks::*;
        let mut el = TsDemuxElement::new();
        let over = 40;
        let (out, _) = feed_from(
            &mut el,
            &packed(1_000, TsDemuxElement::MAX_WAITING + over),
            RENDITION,
            false,
            Some(0),
        );
        assert_eq!(out.len(), over);
        assert_eq!(out[0].at, ClockTime::from_millis(1_000));
        assert_eq!(el.waiting.len(), TsDemuxElement::MAX_WAITING);
    }

    /// A rendition may be a transport stream of its own: its first byte
    /// says so, and its sound is read and merged the same way.
    #[test]
    fn a_rendition_in_a_transport_stream_is_read_as_one() {
        use crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM as RENDITION;
        use breaks::*;
        let mut el = TsDemuxElement::new();
        let mut rendition = mux();
        let mut bytes = Vec::new();
        for ms in [1_000, 1_021, 1_042] {
            bytes.extend(audio(&mut rendition, ms));
        }
        assert_eq!(bytes[0], 0x47);
        let mut out = feed_from(&mut el, &bytes, RENDITION, false, Some(0)).0;
        let mut ts = mux();
        for ms in [1_000, 1_040, 1_080] {
            out.extend(feed_from(&mut el, &video(&mut ts, ms), 0, false, None).0);
        }
        out.extend(drain(&mut el).0);
        assert!(in_time_order(&out), "{out:#?}");
        assert_eq!(out.iter().filter(|u| !u.video).count(), 3);
        assert!(matches!(
            el.rendition.as_ref().unwrap().reader,
            RenditionReader::Ts(_)
        ));
    }

    /// A seek is not a discontinuity, even on a stream that has had one.
    ///
    /// A flush rebuilds the parser, and with it the collectors. They used to
    /// start out on timeline zero, so once any discontinuity had moved the
    /// stream on from zero, the first access unit of every PID after every
    /// later seek was flagged — restarting the decoders, and re-anchoring a
    /// timeline nothing had happened to.
    #[test]
    fn a_seek_after_a_discontinuity_flags_nothing() {
        use crate::element::Demuxer;
        use breaks::*;
        let mut el = TsDemuxElement::new();

        let mut old = mux();
        feed(&mut el, &video(&mut old, 1_000), false);
        feed(&mut el, &video(&mut old, 1_040), false);
        let mut new = mux();
        feed(&mut el, &video(&mut new, 900_000), true);
        feed(&mut el, &video(&mut new, 900_040), false);
        assert_eq!(el.demux().discontinuities(), 1);

        // The seek: a flush, then the same stream from somewhere else in it.
        // A fresh muxer stands in for "somewhere else": the tables again,
        // then pictures and sound arriving in different calls.
        el.handle_downstream_event(Event::FlushStart);
        let mut later = mux();
        let calls = [
            feed(&mut el, &video(&mut later, 950_000), false),
            feed(&mut el, &video(&mut later, 950_040), false),
            feed(&mut el, &audio(&mut later, 950_000), false),
            feed(&mut el, &audio(&mut later, 950_021), false),
            feed(&mut el, &video(&mut later, 950_080), false),
        ];
        let units: Vec<(bool, bool)> = calls.iter().flat_map(|c| c.units.clone()).collect();
        assert!(units.len() >= 3, "{units:?}");
        assert!(
            units.iter().all(|(_, discont)| !discont),
            "nothing after a seek is a discontinuity: {units:?}"
        );
        assert!(calls.iter().all(|call| call.segment.is_none()));
        assert_eq!(el.demux().discontinuities(), 1, "and none was counted");
    }

    /// A source that moves without a flush — a queued seek, a `SEGMENT`
    /// loop — says so with a byte segment and nothing else. The clock's leap
    /// across it is the seek, not a discontinuity; the same leap with no
    /// segment in front of it still is one.
    #[test]
    fn a_reposition_without_a_flush_is_not_a_discontinuity() {
        use crate::element::Demuxer;
        use breaks::*;
        let far = |el: &mut TsDemuxElement, announced: bool| {
            let mut mux = mux();
            feed(el, &video(&mut mux, 1_000), false);
            feed(el, &video(&mut mux, 1_040), false);
            if announced {
                el.handle_downstream_event(Event::Segment(crate::event::SegmentEvent::new_bytes(
                    1 << 20,
                    None,
                )));
            }
            // A minute on, on the same clock.
            let calls = [
                feed(el, &video(&mut mux, 61_000), false),
                feed(el, &video(&mut mux, 61_040), false),
                feed(el, &video(&mut mux, 61_080), false),
            ];
            (
                calls.iter().any(|call| call.segment.is_some()),
                calls
                    .iter()
                    .flat_map(|call| call.units.clone())
                    .any(|(_, discont)| discont),
            )
        };

        let mut el = TsDemuxElement::new();
        let (staged, flagged) = far(&mut el, true);
        assert_eq!(
            el.demux().discontinuities(),
            0,
            "the seek explains the leap"
        );
        assert!(!staged && !flagged);
        assert!(el.demux().index().len() >= 2, "the index kept its anchors");

        // Unannounced, the same minute is a break in the timeline.
        let mut el = TsDemuxElement::new();
        let (staged, flagged) = far(&mut el, false);
        assert_eq!(el.demux().discontinuities(), 1);
        assert!(staged && flagged);
    }

    /// Without ACCURATE nothing changes: one shot, no in-flight state.
    #[test]
    fn a_plain_seek_stages_no_corrections() {
        let mut el = TsDemuxElement::new();
        use crate::element::Demuxer;

        let mut head = pcr_packet(0x100, 0);
        for _ in 0..99 {
            head.extend(plain_packet(0x100));
        }
        head.extend(pcr_packet(0x100, 90_000));
        el.demux.push(&head).unwrap();

        let seek = SeekEvent::new_time(ClockTime::from_secs(5));
        assert!(matches!(
            el.handle_upstream_event(&Event::Seek(seek)),
            EventResult::Forward(_)
        ));
        el.handle_downstream_event(Event::FlushStart);
        el.maybe_refine(&[frame_with_pts(ClockTime::from_secs(2))]);
        assert!(el.take_upstream_event().is_none());
    }

    /// #346: what a TIME seek becomes depends on what the source counts in,
    /// and the source's segments are what say.
    #[test]
    fn a_time_seek_is_passed_on_unless_the_source_counts_in_bytes() {
        use crate::element::Demuxer;
        use crate::event::{SeekPosition, SegmentEvent};

        let seek = SeekEvent::new_time(ClockTime::from_secs(7))
            .with_flags(SeekFlags::FLUSH | SeekFlags::KEY_UNIT | SeekFlags::ACCURATE)
            .with_stop(SeekPosition::set(9_000_000_000));
        let passed = |answer: EventResult| match answer {
            EventResult::Forward(event) => match *event {
                Event::Seek(passed) => passed,
                other => panic!("forwarded a {}", other.name()),
            },
            _ => panic!("not passed on"),
        };
        let check = |passed: SeekEvent| {
            assert_eq!(passed.seqnum(), seek.seqnum());
            assert_eq!(passed.format, SegmentFormat::Time);
            assert_eq!(passed.start.position, 7_000_000_000);
            assert_eq!(passed.stop.position, 9_000_000_000);
            assert!(
                passed
                    .flags
                    .contains(SeekFlags::FLUSH | SeekFlags::KEY_UNIT)
            );
            // The source's segment has to start where it landed.
            assert!(!passed.flags.contains(SeekFlags::ACCURATE));
        };

        // Nothing said yet, and nothing to estimate from: passed on.
        let mut element = TsDemuxElement::new();
        check(passed(
            element.handle_upstream_event(&Event::Seek(seek.clone())),
        ));

        // A source that counts in time: passed on.
        let time = SegmentEvent::new_time(ClockTime::ZERO, Some(ClockTime::from_secs(60)));
        let _ = element.handle_downstream_event(Event::Segment(time));
        check(passed(
            element.handle_upstream_event(&Event::Seek(seek.clone())),
        ));
        assert!(element.take_upstream_event().is_none(), "nothing to refine");

        // A source that counts in bytes: a byte estimate or nothing — and
        // with no index, nothing.
        let bytes = SegmentEvent::new_bytes(0, Some(1 << 20));
        let _ = element.handle_downstream_event(Event::Segment(bytes));
        assert!(matches!(
            element.handle_upstream_event(&Event::Seek(seek.clone())),
            EventResult::NotHandled
        ));
    }
}
