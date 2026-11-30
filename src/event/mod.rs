//! Events and tagging system for pipelines.
//!
//! This module provides out-of-band events that flow through pipelines alongside
//! buffers, enabling features like seeking, flushing, stream metadata (tags),
//! and end-of-stream signaling.
//!
//! # Event Types
//!
//! Events are categorized by their flow direction:
//!
//! - **Downstream events**: Flow with data (EOS, segment, tags, stream-start)
//! - **Upstream events**: Flow against data (seek)
//! - **Bidirectional events**: Can flow either way (flush)
//!
//! # Serialization
//!
//! Events can be either:
//!
//! - **Serialized**: Respect buffer ordering (most events)
//! - **Non-serialized**: Bypass queues for immediate effect (flush)
//!
//! # Example
//!
//! ```rust
//! use parallax::event::{Event, TagList, TagsEvent, TagMergeMode};
//!
//! // Create stream tags
//! let mut tags = TagList::new();
//! tags.set_title("My Video");
//! tags.set("artist", "Parallax");
//!
//! let event = Event::Tags(TagsEvent {
//!     tags,
//!     mode: TagMergeMode::Append,
//! });
//!
//! assert!(event.is_downstream());
//! assert!(event.is_serialized());
//! ```

mod tags;

pub use tags::{TagList, TagMergeMode, TagValue};

use crate::buffer::Buffer;
use crate::clock::ClockTime;
use crate::format::MediaCaps;

// ============================================================================
// Event Enum
// ============================================================================

/// Events that flow through the pipeline.
///
/// Events provide out-of-band signaling for control flow, metadata,
/// and synchronization. They can flow downstream (with data) or
/// upstream (against data flow).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Event {
    // ========== Downstream Events ==========
    /// Start of a new stream.
    StreamStart(StreamStartEvent),

    /// Defines a playback segment (timeline).
    Segment(SegmentEvent),

    /// Stream tags (metadata like title, artist, duration).
    Tags(TagsEvent),

    /// End of stream - no more data will be produced.
    Eos,

    /// An upstream element failed. Terminal, like [`Eos`](Self::Eos), but
    /// carrying the reason — a sink that receives this must not report a clean
    /// end of stream to its consumer.
    Error(crate::pipeline::StreamError),

    /// Caps changed mid-stream.
    CapsChanged(CapsChangedEvent),

    /// Gap in data (silence, black frames).
    Gap(GapEvent),

    // ========== Upstream Events ==========
    /// Seek request.
    Seek(SeekEvent),

    /// Quality-of-service feedback, sink → sources (#184).
    ///
    /// Observe-and-forward: a consumer (encoder, throttle) acts on it and
    /// returns `NotHandled` so the event keeps travelling toward the
    /// sources — QoS is advice to everyone on the path, not a request one
    /// element owns. Origin-throttled (a sink emits at most ~1/s,
    /// aggregating between emissions); in a diamond graph a shared
    /// ancestor sees one delivery per path, so consumers should key on
    /// [`QosEvent::proportion`] (idempotent), not accumulate the counters.
    Qos(QosEvent),

    /// Request a decoder entry point from upstream (#213).
    ///
    /// The third upstream family, and deliberately not a [`QosEvent`]
    /// variant. QoS is a *rate advisory*: `proportion` is idempotent,
    /// consumers observe and forward it, and origins throttle it to about
    /// 1/s. A keyframe request is a discrete *imperative* with no
    /// proportion, which must not be aggregated the same way, and which the
    /// first encoder that sees it should **consume** rather than forward.
    /// Overloading `QosType` would have forced a "this one means something
    /// else" branch into every existing QoS consumer.
    ///
    /// Travels the same hop-by-hop upstream path as `Seek` and `Qos`, so it
    /// needs no new transport. Terminates at the first encoder, which sets its
    /// `KeyframeHandle` and answers `Handled` — nothing further upstream can
    /// act on it. An RTSP source answers `NotHandled` and that is honest:
    /// RTSP has no standard way to ask a camera for an IDR.
    ForceKeyUnit(ForceKeyUnitEvent),

    // ========== Bidirectional Events ==========
    /// Flush start - immediately discard buffered data.
    FlushStart,

    /// Flush stop - resume normal operation.
    FlushStop(FlushStopEvent),

    /// Runtime pause (`PipelineHandle::pause`). Executor-delivered straight to
    /// sink elements — never enters the data channels — so a device sink can
    /// silence its hardware buffer instead of letting it play out (AlsaSink:
    /// `snd_pcm_pause`, or drop where the hardware cannot pause).
    Pause,

    /// Runtime resume, the counterpart of [`Pause`](Self::Pause).
    Resume,

    /// Custom application event.
    Custom(CustomEvent),
}

impl Event {
    /// Check if this is a downstream event (flows with data).
    pub fn is_downstream(&self) -> bool {
        matches!(
            self,
            Event::StreamStart(_)
                | Event::Segment(_)
                | Event::Tags(_)
                | Event::Eos
                | Event::Error(_)
                | Event::CapsChanged(_)
                | Event::Gap(_)
        )
    }

    /// Check if this is an upstream event (flows against data).
    pub fn is_upstream(&self) -> bool {
        matches!(
            self,
            Event::Seek(_) | Event::Qos(_) | Event::ForceKeyUnit(_)
        )
    }

    /// Check if this is a bidirectional event.
    pub fn is_bidirectional(&self) -> bool {
        matches!(
            self,
            Event::FlushStart
                | Event::FlushStop(_)
                | Event::Pause
                | Event::Resume
                | Event::Custom(_)
        )
    }

    /// Check if this event should be serialized with buffers.
    ///
    /// Serialized events respect buffer ordering and go through queues.
    /// Non-serialized events (flush) still travel in-band and FIFO with
    /// buffers — their *immediacy* comes from the flush epoch instead: the
    /// seek handler stamps every pre-seek buffer stale, consumers shed the
    /// stale backlog at receive speed, and the flush pair right behind it
    /// reaches the elements with nothing queued in front.
    pub fn is_serialized(&self) -> bool {
        !matches!(self, Event::FlushStart | Event::FlushStop(_))
    }

    /// Get a human-readable name for this event type.
    pub fn name(&self) -> &str {
        match self {
            Event::StreamStart(_) => "stream-start",
            Event::Segment(_) => "segment",
            Event::Tags(_) => "tags",
            Event::Eos => "eos",
            Event::Error(_) => "error",
            Event::CapsChanged(_) => "caps-changed",
            Event::Gap(_) => "gap",
            Event::Seek(_) => "seek",
            Event::Qos(_) => "qos",
            Event::ForceKeyUnit(_) => "force-key-unit",
            Event::FlushStart => "flush-start",
            Event::FlushStop(_) => "flush-stop",
            Event::Pause => "pause",
            Event::Resume => "resume",
            Event::Custom(c) => &c.name,
        }
    }
}

// ============================================================================
// Stream Start Event
// ============================================================================

/// Stream start event - begins a new logical stream.
///
/// This event is sent at the beginning of a stream to establish
/// stream identity and properties.
#[derive(Debug, Clone)]
pub struct StreamStartEvent {
    /// Unique stream identifier.
    pub stream_id: String,
    /// Stream flags.
    pub flags: StreamFlags,
}

impl StreamStartEvent {
    /// Create a new stream start event.
    pub fn new(stream_id: impl Into<String>) -> Self {
        Self {
            stream_id: stream_id.into(),
            flags: StreamFlags::empty(),
        }
    }

    /// Create with flags.
    pub fn with_flags(stream_id: impl Into<String>, flags: StreamFlags) -> Self {
        Self {
            stream_id: stream_id.into(),
            flags,
        }
    }
}

/// Flags for stream start events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct StreamFlags(u32);

impl StreamFlags {
    /// No special flags.
    pub const NONE: Self = Self(0);
    /// Sparse stream (e.g., subtitles).
    pub const SPARSE: Self = Self(1 << 0);
    /// Should be selected by default.
    pub const SELECT: Self = Self(1 << 1);
    /// Should not be selected by default.
    pub const UNSELECT: Self = Self(1 << 2);

    /// Create empty flags.
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Check if empty.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Check if contains a flag.
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Union of flags.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

// ============================================================================
// Segment Event
// ============================================================================

/// Segment event - defines the playback timeline.
///
/// A segment describes a contiguous range of time or bytes in the stream.
/// It's used to synchronize playback and handle seeking.
#[derive(Debug, Clone)]
pub struct SegmentEvent {
    /// Segment format (time, bytes, etc.).
    pub format: SegmentFormat,
    /// Segment start position.
    pub start: i64,
    /// Segment stop position (-1 for none/unlimited).
    pub stop: i64,
    /// The **stream time** of `start`: where in the content the segment
    /// begins.
    ///
    /// Equal to `start` for every producer whose timestamps *are* positions
    /// in the content — a file demuxer's are. It differs where they are not:
    /// a transport stream's clock starts wherever the encoder's did, so an
    /// HLS presentation that begins at PTS 10 s is at position zero, and a
    /// seek to "one minute in" is a seek to PTS 70 s. The demuxer says so
    /// here ([`with_stream_time`](Self::with_stream_time)), and what the
    /// pipeline reports as its position is this axis, not the raw PTS
    /// (#346). Running time is unaffected: that is `start`, `rate` and
    /// `base`.
    pub position: i64,
    /// Playback rate (1.0 = normal speed).
    pub rate: f64,
    /// Applied rate for trick modes.
    pub applied_rate: f64,
    /// Base time for running time calculation.
    pub base: i64,
    /// Segment flags.
    pub flags: SegmentFlags,
}

impl SegmentEvent {
    /// Create a new time-based segment.
    pub fn new_time(start: ClockTime, stop: Option<ClockTime>) -> Self {
        Self {
            format: SegmentFormat::Time,
            start: start.nanos() as i64,
            stop: stop.map(|t| t.nanos() as i64).unwrap_or(-1),
            position: start.nanos() as i64,
            rate: 1.0,
            applied_rate: 1.0,
            base: 0,
            flags: SegmentFlags::empty(),
        }
    }

    /// Create a new byte-based segment.
    pub fn new_bytes(start: u64, stop: Option<u64>) -> Self {
        Self {
            format: SegmentFormat::Bytes,
            start: start as i64,
            stop: stop.map(|s| s as i64).unwrap_or(-1),
            position: start as i64,
            rate: 1.0,
            applied_rate: 1.0,
            base: 0,
            flags: SegmentFlags::empty(),
        }
    }

    /// Set the playback rate.
    pub fn with_rate(mut self, rate: f64) -> Self {
        self.rate = rate;
        self
    }

    /// Say where in the content `start` is, when that is not `start`
    /// itself. See [`position`](Self::position).
    pub fn with_stream_time(mut self, time: ClockTime) -> Self {
        self.position = time.nanos() as i64;
        self
    }

    /// What to add to a timestamp under this segment to get its stream
    /// time: zero unless [`with_stream_time`](Self::with_stream_time) said
    /// otherwise.
    pub fn stream_shift(&self) -> i64 {
        self.position.saturating_sub(self.start)
    }

    /// Set segment flags.
    pub fn with_flags(mut self, flags: SegmentFlags) -> Self {
        self.flags = flags;
        self
    }

    /// Set the running-time base — the running time already consumed under
    /// earlier segments (#165). A flushing seek restarts running time
    /// (base 0); a non-flushing seek accumulates so running time stays
    /// monotonic across the segment boundary.
    pub fn with_base(mut self, base: i64) -> Self {
        self.base = base;
        self
    }
}

impl Default for SegmentEvent {
    fn default() -> Self {
        Self::new_time(ClockTime::ZERO, None)
    }
}

impl SegmentEvent {
    /// Convert a buffer PTS to running time using this segment.
    ///
    /// Running time is the monotonic time since pipeline start, used for
    /// synchronization. After a seek, running time continues from where it
    /// left off (accumulated in `base`).
    ///
    /// Forward (`rate > 0`): `running_time = (pts - start) / |rate| + base`.
    ///
    /// Reverse (`rate < 0`, #165): playback runs the segment stop→start
    /// with forward-increasing running time, so
    /// `running_time = (stop - pts) / |rate| + base` — decreasing PTS map
    /// to increasing running time, which is why sink pacing needs no
    /// special casing. A reverse segment without a `stop` is unmappable
    /// (`NONE` for every PTS), and PTS outside `[start, stop]` are
    /// out-of-segment (`NONE`) in both directions.
    pub fn to_running_time(&self, pts: ClockTime) -> ClockTime {
        if pts == ClockTime::NONE || self.format != SegmentFormat::Time {
            return ClockTime::NONE;
        }
        let pts_ns = pts.nanos() as i64;
        if pts_ns < self.start {
            return ClockTime::NONE;
        }
        let elapsed = if self.rate < 0.0 {
            if self.stop < 0 || pts_ns > self.stop {
                return ClockTime::NONE;
            }
            (self.stop - pts_ns) as f64
        } else {
            (pts_ns - self.start) as f64
        };
        let scaled = (elapsed / self.rate.abs()) as i64;
        let result = scaled + self.base;
        if result < 0 {
            ClockTime::NONE
        } else {
            ClockTime::from_nanos(result as u64)
        }
    }

    /// Convert a buffer PTS to stream time using this segment.
    ///
    /// Stream time represents the position in the media content.
    ///
    /// Formula: `stream_time = (pts - start) * applied_rate + position`
    pub fn to_stream_time(&self, pts: ClockTime) -> ClockTime {
        if pts == ClockTime::NONE || self.format != SegmentFormat::Time {
            return ClockTime::NONE;
        }
        let pts_ns = pts.nanos() as i64;
        if pts_ns < self.start {
            return ClockTime::NONE;
        }
        let elapsed = (pts_ns - self.start) as f64;
        let scaled = (elapsed * self.applied_rate) as i64;
        let result = scaled + self.position;
        if result < 0 {
            ClockTime::NONE
        } else {
            ClockTime::from_nanos(result as u64)
        }
    }

    /// Convert running time back to buffer PTS using this segment.
    ///
    /// Inverse of [`to_running_time`](Self::to_running_time), including the
    /// reverse mapping (`rate < 0`: `pts = stop - elapsed * |rate|`).
    pub fn running_time_to_pts(&self, running_time: ClockTime) -> ClockTime {
        if running_time == ClockTime::NONE || self.format != SegmentFormat::Time {
            return ClockTime::NONE;
        }
        let rt = running_time.nanos() as i64;
        if rt < self.base {
            return ClockTime::NONE;
        }
        let elapsed = (rt - self.base) as f64;
        let scaled = (elapsed * self.rate.abs()) as i64;
        let result = if self.rate < 0.0 {
            if self.stop < 0 {
                return ClockTime::NONE;
            }
            self.stop - scaled
        } else {
            scaled + self.start
        };
        if result < self.start || result < 0 {
            ClockTime::NONE
        } else {
            ClockTime::from_nanos(result as u64)
        }
    }
}

/// Format of segment positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SegmentFormat {
    /// Positions in nanoseconds.
    #[default]
    Time,
    /// Positions in bytes.
    Bytes,
    /// Element-specific default format.
    Default,
}

/// Flags for segment events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SegmentFlags(u32);

impl SegmentFlags {
    /// No special flags.
    pub const NONE: Self = Self(0);
    /// Reset running time to 0.
    pub const RESET: Self = Self(1 << 0);
    /// Skip to position (don't play intermediate data).
    pub const SKIP: Self = Self(1 << 1);
    /// This is a segment seek.
    pub const SEGMENT: Self = Self(1 << 2);

    /// Create empty flags.
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Check if empty.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Check if contains a flag.
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Union of flags.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

// ============================================================================
// Tags Event
// ============================================================================

/// Tags event - stream metadata.
///
/// Contains metadata about the stream like title, artist, codec info, etc.
#[derive(Debug, Clone)]
pub struct TagsEvent {
    /// The tag list.
    pub tags: TagList,
    /// How to merge with existing tags.
    pub mode: TagMergeMode,
}

impl TagsEvent {
    /// Create a new tags event.
    pub fn new(tags: TagList) -> Self {
        Self {
            tags,
            mode: TagMergeMode::default(),
        }
    }

    /// Create with a specific merge mode.
    pub fn with_mode(tags: TagList, mode: TagMergeMode) -> Self {
        Self { tags, mode }
    }
}

// ============================================================================
// Seek Event
// ============================================================================

/// Seek event - request to jump to a position.
///
/// Sent upstream to request that sources seek to a new position.
#[derive(Debug, Clone)]
pub struct SeekEvent {
    /// Sequence number tying everything a seek causes back to it.
    ///
    /// Private on purpose: only the constructors assign it, from one global
    /// strictly-increasing counter — the flush-epoch mechanism *becomes*
    /// this value on a flushing seek (`fetch_max`), so monotonicity is a
    /// correctness requirement, not a convention. `Clone` keeps it: the
    /// executor's per-source fan-out of one seek shares the seqnum, which
    /// is what makes the epoch transition idempotent across sources, and
    /// `MessageKind::SeekDone` carries it so applications can tell which
    /// seek completed (GStreamer's seqnum discipline).
    seqnum: u64,
    /// Refinement round within this seqnum (#173).
    ///
    /// 0 for an application seek and for plain [`derive`](Self::derive);
    /// [`derive_refined`](Self::derive_refined) increments it. Private like
    /// `seqnum`, and for the same reason: it participates in
    /// [`epoch`](Self::epoch), so a same-seqnum refinement outranks its
    /// earlier rounds — passing the executor's newest-wins dedup and
    /// shedding the mis-landed round's in-flight data — without minting a
    /// seqnum, which would break SeekDone correlation.
    refine_round: u16,
    /// Seek rate (1.0 = normal, 2.0 = 2x speed, -1.0 = reverse).
    pub rate: f64,
    /// Format of start/stop positions.
    pub format: SegmentFormat,
    /// Seek flags.
    pub flags: SeekFlags,
    /// Start position.
    pub start: SeekPosition,
    /// Stop position.
    pub stop: SeekPosition,
}

/// Global seek seqnum source; starts at 1 so 0 stays "no seek yet" (the
/// flush epoch's initial value).
static SEEK_SEQNUM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl SeekEvent {
    /// A flushing seek with the given format and start position.
    ///
    /// The general constructor — `Current`/`End` relative positions come
    /// through here (`SeekEvent::new(format, SeekPosition::end(-1024))`).
    /// Flags default to [`SeekFlags::FLUSH`]; adjust with
    /// [`with_flags`](Self::with_flags).
    pub fn new(format: SegmentFormat, start: SeekPosition) -> Self {
        Self {
            seqnum: SEEK_SEQNUM.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            refine_round: 0,
            rate: 1.0,
            format,
            flags: SeekFlags::FLUSH,
            start,
            stop: SeekPosition::none(),
        }
    }

    /// Create a simple time-based seek to a position.
    pub fn new_time(position: ClockTime) -> Self {
        Self::new(
            SegmentFormat::Time,
            SeekPosition::set(position.nanos() as i64),
        )
        // KEY_UNIT describes what the container demuxers actually do: they
        // always snap to a keyframe, by default MP4 backward and MKV forward.
        // Add SNAP_BEFORE/SNAP_AFTER (both = nearest) to pick the direction
        // explicitly. Adding ACCURATE makes the segment start at the
        // REQUESTED time while data still starts at the snapped keyframe —
        // decoders decode-but-drop the gap, so the first shown frame is the
        // request itself (#165).
        .with_flags(SeekFlags::FLUSH | SeekFlags::KEY_UNIT)
    }

    /// Create a byte-based seek.
    pub fn new_bytes(position: u64) -> Self {
        Self::new(SegmentFormat::Bytes, SeekPosition::set(position as i64))
    }

    /// Create an instant rate change (#165): `rate` becomes the playback
    /// rate immediately, with no flush, no repositioning, and no new
    /// Segment — see [`SeekFlags::INSTANT_RATE_CHANGE`]. Position fields
    /// are ignored by every consumer.
    pub fn new_instant_rate(rate: f64) -> Self {
        Self::new(SegmentFormat::Time, SeekPosition::none())
            .with_rate(rate)
            .with_flags(SeekFlags::INSTANT_RATE_CHANGE)
    }

    /// The sequence number identifying this seek and everything it caused.
    pub fn seqnum(&self) -> u64 {
        self.seqnum
    }

    /// Set the seek rate.
    pub fn with_rate(mut self, rate: f64) -> Self {
        self.rate = rate;
        self
    }

    /// Set seek flags.
    pub fn with_flags(mut self, flags: SeekFlags) -> Self {
        self.flags = flags;
        self
    }

    /// Set the stop position.
    pub fn with_stop(mut self, stop: SeekPosition) -> Self {
        self.stop = stop;
        self
    }

    /// Retarget this seek into another format, keeping seqnum, rate and flags.
    ///
    /// The conversion primitive for push-mode demuxers, paired with
    /// [`EventResult::Forward`]: a TS demuxer turns a TIME seek into a BYTES
    /// seek on its upstream source. **Sharing the seqnum is the point** — it
    /// is what makes the flush epoch's `fetch_max` idempotent across the
    /// conversion and lets `SeekDone` correlate the two completions.
    ///
    /// `stop` resets to [`SeekPosition::none`]: converting a stop position
    /// needs a second estimate, so an element that can make one should chain
    /// [`with_stop`](Self::with_stop) explicitly.
    ///
    /// The private seqnum stops callers *minting* one, not propagating one —
    /// `SeekEvent` is `Clone` and its other fields are public, so this is
    /// sugar over something already possible, and it can only ever copy a
    /// seqnum that exists.
    pub fn derive(&self, format: SegmentFormat, start: SeekPosition) -> Self {
        Self {
            seqnum: self.seqnum,
            refine_round: self.refine_round,
            rate: self.rate,
            flags: self.flags,
            format,
            start,
            stop: SeekPosition::none(),
        }
    }

    /// [`derive`](Self::derive), one refinement round deeper (#173).
    ///
    /// For a push-mode demuxer iterating on an [`SeekFlags::ACCURATE`] seek:
    /// after observing where a translated seek actually landed, it forwards a
    /// corrected seek that keeps the seqnum — SeekDone still correlates, the
    /// flush epoch still converges — but carries a higher round, so
    /// [`epoch`](Self::epoch) outranks the mis-landed attempt and the
    /// executor treats that attempt's data as stale instead of dropping the
    /// correction as a duplicate.
    pub fn derive_refined(&self, format: SegmentFormat, start: SeekPosition) -> Self {
        let mut refined = self.derive(format, start);
        refined.refine_round = self.refine_round.saturating_add(1);
        refined
    }

    /// The refinement round (0 = the application's original request).
    pub fn refine_round(&self) -> u16 {
        self.refine_round
    }

    /// The flush-epoch ordinal this seek transitions the pipeline to.
    ///
    /// `seqnum` and `refine_round` folded into one monotonic value: any
    /// newer seek outranks any round of an older one, and within a seqnum
    /// each refinement round outranks the last. The executor's flush epoch
    /// and its newest-wins seek dedup both order by this. Rounds saturate at
    /// 15 — refinement is bounded at 2-3 rounds in practice, and a burst
    /// past 15 merely stops shedding between further rounds rather than
    /// breaking monotonicity.
    pub fn epoch(&self) -> u64 {
        self.seqnum
            .saturating_mul(16)
            .saturating_add(u64::from(self.refine_round.min(15)))
    }
}

/// Position in a seek event.
#[derive(Debug, Clone)]
pub struct SeekPosition {
    /// Type of seek.
    pub seek_type: SeekType,
    /// Position value (interpretation depends on seek_type).
    pub position: i64,
}

impl SeekPosition {
    /// Create an absolute position.
    pub fn set(position: i64) -> Self {
        Self {
            seek_type: SeekType::Set,
            position,
        }
    }

    /// Create a relative position (from current).
    pub fn current(offset: i64) -> Self {
        Self {
            seek_type: SeekType::Current,
            position: offset,
        }
    }

    /// Create a position relative to end.
    pub fn end(offset: i64) -> Self {
        Self {
            seek_type: SeekType::End,
            position: offset,
        }
    }

    /// No position change.
    pub fn none() -> Self {
        Self {
            seek_type: SeekType::None,
            position: -1,
        }
    }
}

/// Type of seek position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SeekType {
    /// Don't change this position.
    #[default]
    None,
    /// Absolute position.
    Set,
    /// Relative to current position.
    Current,
    /// Relative to end.
    End,
}

/// Flags for seek events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SeekFlags(u32);

impl SeekFlags {
    /// No special flags.
    pub const NONE: Self = Self(0);
    /// Flush pipeline before seek.
    pub const FLUSH: Self = Self(1 << 0);
    /// Seek to exact position (may be slower).
    pub const ACCURATE: Self = Self(1 << 1);
    /// Seek to nearest keyframe.
    pub const KEY_UNIT: Self = Self(1 << 2);
    /// Segment seek (#165): when playback reaches the seek's stop (or the
    /// natural end), the pipeline posts
    /// [`MessageKind::SegmentDone`](crate::pipeline::bus::MessageKind::SegmentDone)
    /// on the bus INSTEAD of delivering EOS — the producer stays alive
    /// awaiting the next seek. Respond with a non-flushing SEGMENT seek back
    /// to the start for a gapless loop (the queued segment accumulates
    /// `base`, so running time stays monotonic across laps). GStreamer's
    /// `SEEK_FLAG_SEGMENT`, same bit.
    pub const SEGMENT: Self = Self(1 << 3);
    /// Snap to position before target.
    pub const SNAP_BEFORE: Self = Self(1 << 4);
    /// Snap to position after target.
    pub const SNAP_AFTER: Self = Self(1 << 5);
    /// Instant rate change (#165): apply `seek.rate` as the new playback
    /// rate WITHOUT flushing, repositioning, or emitting a Segment — data
    /// flow is untouched, only the running-time mapping changes. Parallax's
    /// model is sink-terminated: every sink receives its own copy of the
    /// seek (the sink-inbox fan-out) and a pacing sink applies the rate to
    /// its own mapping immediately — no downstream event exists, because
    /// an in-band one would arrive a queue-depth late, defeating "instant".
    /// The seek never travels past the sinks (demuxers must not reposition
    /// or change trick filtering), start/stop are ignored, and the sign
    /// must match the current direction. One `SeekDone` is posted per
    /// applying sink. GStreamer's `SEEK_FLAG_INSTANT_RATE_CHANGE`, same
    /// bit; bits 6–8 stay free for its TRICKMODE family.
    pub const INSTANT_RATE_CHANGE: Self = Self(1 << 9);

    /// Create empty flags.
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Check if empty.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Check if contains a flag.
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Union of flags.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// These flags without `other`'s.
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// The snap direction requested by [`SNAP_BEFORE`](Self::SNAP_BEFORE) /
    /// [`SNAP_AFTER`](Self::SNAP_AFTER). `None` means neither bit is set and
    /// the handling element applies its own default (MP4 snaps before, MKV
    /// after); both bits request the nearest keyframe.
    pub const fn snap(self) -> Option<SeekSnap> {
        match (
            self.contains(Self::SNAP_BEFORE),
            self.contains(Self::SNAP_AFTER),
        ) {
            (true, true) => Some(SeekSnap::Nearest),
            (true, false) => Some(SeekSnap::Before),
            (false, true) => Some(SeekSnap::After),
            (false, false) => None,
        }
    }
}

impl std::ops::BitOr for SeekFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl std::ops::BitOrAssign for SeekFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = self.union(rhs);
    }
}

impl std::ops::BitAnd for SeekFlags {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

/// Direction a keyframe-snapping ([`KEY_UNIT`](SeekFlags::KEY_UNIT)) seek may
/// move the landing point, resolved from [`SeekFlags::snap`] (#166).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SeekSnap {
    /// Land on the last keyframe at or before the target.
    Before,
    /// Land on the first keyframe at or after the target.
    After,
    /// Land on whichever keyframe is closest to the target.
    Nearest,
}

// ============================================================================
// QoS Event (#184)
// ============================================================================

/// What kind of quality problem a [`QosEvent`] reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QosType {
    /// The consumer cannot keep up — frames arrive too late to present
    /// (the common case: a slow sink asking producers to degrade).
    Underflow,
    /// The consumer is being flooded faster than it can process.
    Overflow,
}

/// A request for the next decoder entry point (#213).
///
/// Raised by a consumer that cannot start — a subscriber joining a live
/// stream, a decoder that lost sync — and carried upstream to whoever can do
/// something about it.
#[derive(Debug, Clone)]
pub struct ForceKeyUnitEvent {
    /// When the request was raised, in running time. `ClockTime::NONE` when
    /// the origin has no clock.
    pub running_time: crate::clock::ClockTime,
    /// Whether the entry point must carry its parameter sets in band.
    ///
    /// A consumer joining a stream mid-flight needs them; an encoder that
    /// only emits them once must be told to repeat them.
    pub all_headers: bool,
    /// Monotonic per-origin counter, so a consumer can tell a repeated
    /// request from a retransmitted one.
    pub count: u32,
}

impl ForceKeyUnitEvent {
    /// A request for the next possible entry point, with parameter sets.
    pub fn new(count: u32) -> Self {
        Self {
            running_time: crate::clock::ClockTime::NONE,
            all_headers: true,
            count,
        }
    }
}

/// Quality-of-service feedback carried by [`Event::Qos`] (#184).
///
/// Originated by a sink (via `Sink::take_upstream_event` /
/// `AsyncSink::take_upstream_event`, polled by the executor after each
/// consume) and routed hop-by-hop toward the sources on the #163 upstream
/// transport. The executor mirrors each one onto the bus as
/// [`MessageKind::Qos`](crate::pipeline::bus::MessageKind::Qos).
///
/// Consumers act and forward (`EventResult::NotHandled`): the built-in
/// [`Throttle`](crate::elements::Throttle) scales its rate down by
/// `1/proportion`; the H.264 encoder turns on frame skipping under
/// sustained pressure. Decisions should key on `proportion` — the counters
/// are window totals that can double-count in diamond topologies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QosEvent {
    /// The kind of pressure being reported.
    pub qos_type: QosType,
    /// Required-vs-achieved rate over the window: `1.0` = keeping up,
    /// `2.0` = only half the frames were presentable in time. Computed by
    /// the origin as `(processed + dropped) / processed`.
    pub proportion: f64,
    /// Lateness of the triggering frame in running time (ns; negative =
    /// early). The worst observed in the window.
    pub jitter_ns: i64,
    /// Running time of the triggering frame ([`ClockTime::NONE`] when the
    /// origin has no clock).
    pub timestamp: ClockTime,
    /// Frames presented in the window since this origin's previous event.
    pub processed: u64,
    /// Frames dropped in the window since this origin's previous event.
    pub dropped: u64,
}

// ============================================================================
// Gap Event
// ============================================================================

/// Gap event - indicates no data for a period.
///
/// Used to signal silence in audio or black frames in video.
#[derive(Debug, Clone)]
pub struct GapEvent {
    /// Start of the gap.
    pub timestamp: ClockTime,
    /// Duration of the gap.
    pub duration: ClockTime,
}

impl GapEvent {
    /// Create a new gap event.
    pub fn new(timestamp: ClockTime, duration: ClockTime) -> Self {
        Self {
            timestamp,
            duration,
        }
    }
}

// ============================================================================
// Caps Changed Event
// ============================================================================

/// Caps changed event - format changed mid-stream.
///
/// Indicates that the stream format has changed and downstream
/// elements need to reconfigure.
#[derive(Debug, Clone)]
pub struct CapsChangedEvent {
    /// The new caps.
    pub new_caps: MediaCaps,
}

impl CapsChangedEvent {
    /// Create a new caps changed event.
    pub fn new(new_caps: MediaCaps) -> Self {
        Self { new_caps }
    }
}

// ============================================================================
// Flush Stop Event
// ============================================================================

/// Flush stop event - resume normal operation after flush.
#[derive(Debug, Clone)]
pub struct FlushStopEvent {
    /// Whether running time restarts at zero after this flush.
    ///
    /// True for a flushing seek, whose `Segment` carries `base = 0`. It is
    /// what tells a pacing sink that the origin must be re-anchored rather
    /// than carried over — see [`epoch`](Self::epoch).
    pub reset_time: bool,
    /// The seek epoch this flush belongs to — the *generation* every sink
    /// anchors the shared [`SyncBase`](crate::pipeline::SyncBase) for (#265).
    ///
    /// Carried in band so both branches of an A/V graph derive the same
    /// number from the same event, with no cross-task handshake. Epochs are
    /// monotonic ([`SeekEvent::epoch`]), so a late anchor from an older seek
    /// can never overwrite a newer one. Zero for a flush that no seek
    /// caused.
    pub epoch: u64,
}

impl FlushStopEvent {
    /// Create a new flush stop event, not attributed to any seek.
    pub fn new(reset_time: bool) -> Self {
        Self {
            reset_time,
            epoch: 0,
        }
    }

    /// Attribute this flush to a seek epoch — the sync generation.
    pub fn with_epoch(mut self, epoch: u64) -> Self {
        self.epoch = epoch;
        self
    }
}

impl Default for FlushStopEvent {
    fn default() -> Self {
        Self {
            reset_time: true,
            epoch: 0,
        }
    }
}

// ============================================================================
// Custom Event
// ============================================================================

/// Custom application event.
///
/// Allows applications to send custom events through the pipeline.
#[derive(Debug, Clone)]
pub struct CustomEvent {
    /// Event name.
    pub name: String,
    /// Event data as key-value pairs.
    pub data: std::collections::HashMap<String, TagValue>,
}

impl CustomEvent {
    /// Create a new custom event.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            data: std::collections::HashMap::new(),
        }
    }

    /// Add data to the event.
    pub fn with_data(mut self, key: impl Into<String>, value: impl Into<TagValue>) -> Self {
        self.data.insert(key.into(), value.into());
        self
    }

    /// Get a value from the event data.
    pub fn get(&self, key: &str) -> Option<&TagValue> {
        self.data.get(key)
    }
}

// ============================================================================
// Pipeline Item
// ============================================================================

/// Item that flows through the pipeline - either a buffer or an event.
///
/// This unified type allows buffers and events to flow through the same
/// channels, ensuring proper ordering of serialized events with data.
// Boxing the Buffer variant would put a heap allocation on every buffer
// hop — the exact cost the executor's data path is ratcheted to zero on
// (tests/media_alloc_tests.rs). The size gap is inherent: a Buffer embeds
// its arena handle by value so that clone/drop stay allocation-free.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum PipelineItem {
    /// A data buffer.
    Buffer(Buffer),
    /// An event.
    Event(Event),
}

impl PipelineItem {
    /// Check if this is a buffer.
    pub fn is_buffer(&self) -> bool {
        matches!(self, PipelineItem::Buffer(_))
    }

    /// Check if this is an event.
    pub fn is_event(&self) -> bool {
        matches!(self, PipelineItem::Event(_))
    }

    /// Get the buffer if this is a buffer.
    pub fn as_buffer(&self) -> Option<&Buffer> {
        match self {
            PipelineItem::Buffer(b) => Some(b),
            _ => None,
        }
    }

    /// Get the event if this is an event.
    pub fn as_event(&self) -> Option<&Event> {
        match self {
            PipelineItem::Event(e) => Some(e),
            _ => None,
        }
    }

    /// Take the buffer if this is a buffer.
    pub fn into_buffer(self) -> Option<Buffer> {
        match self {
            PipelineItem::Buffer(b) => Some(b),
            _ => None,
        }
    }

    /// Take the event if this is an event.
    pub fn into_event(self) -> Option<Event> {
        match self {
            PipelineItem::Event(e) => Some(e),
            _ => None,
        }
    }
}

impl From<Buffer> for PipelineItem {
    fn from(buffer: Buffer) -> Self {
        PipelineItem::Buffer(buffer)
    }
}

impl From<Event> for PipelineItem {
    fn from(event: Event) -> Self {
        PipelineItem::Event(event)
    }
}

// ============================================================================
// Event Result
// ============================================================================

/// Result of handling an event.
///
/// No longer `Copy`/`Eq`: [`Forward`](Self::Forward) carries a boxed
/// replacement event.
#[derive(Debug, Clone)]
pub enum EventResult {
    /// Event was handled, don't propagate.
    Handled {
        /// Where the element actually landed, in the event's format (ns for
        /// Time, offset for Bytes), when it knows. A keyframe-snapping
        /// demuxer reports the snapped position; the executor's synthesized
        /// `Segment` and `SeekDone` then tell the truth instead of echoing
        /// the requested target. `None` when the element cannot know (an
        /// MKV landing depends on the next keyframe found during produce).
        position: Option<i64>,
    },
    /// Consumed this event; send **this** one upstream instead (#163).
    ///
    /// The push-mode translation primitive: a fed demuxer converts a TIME
    /// seek into a BYTES seek on its upstream source, and the byte segment
    /// that comes back down is rewritten into its pads' Time domain.
    ///
    /// For a seek the replacement **must carry the original's seqnum** —
    /// build it with [`SeekEvent::derive`], never a fresh constructor. The
    /// seqnum is what keeps the flush epoch idempotent and lets `SeekDone`
    /// correlate across the conversion; the executor drops a replacement
    /// that renamed the seek, with a warning on the bus.
    Forward(Box<Event>),
    /// Event was not handled, propagate to next element.
    NotHandled,
    /// Event handling failed.
    Error,
}

impl EventResult {
    /// Handled, landing position unknown.
    pub fn handled() -> Self {
        EventResult::Handled { position: None }
    }

    /// Handled, landed exactly here (in the event's format).
    pub fn handled_at(position: i64) -> Self {
        EventResult::Handled {
            position: Some(position),
        }
    }

    /// Consumed, with `event` to be sent upstream in its place.
    pub fn forward(event: Event) -> Self {
        EventResult::Forward(Box::new(event))
    }

    /// Check if the event was handled.
    pub fn is_handled(&self) -> bool {
        matches!(self, EventResult::Handled { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::MemoryHandle;
    use crate::memory::SharedArena;
    use crate::metadata::Metadata;
    use std::sync::OnceLock;

    // Use a shared arena for tests
    fn test_arena() -> &'static SharedArena {
        static ARENA: OnceLock<SharedArena> = OnceLock::new();
        ARENA.get_or_init(|| SharedArena::new(64, 16).unwrap())
    }

    fn make_test_buffer() -> Buffer {
        let arena = test_arena();
        let slot = arena.acquire().unwrap();
        let handle = MemoryHandle::with_len(slot, 16);
        Buffer::new(handle, Metadata::from_sequence(0))
    }

    #[test]
    fn test_event_direction() {
        assert!(Event::Eos.is_downstream());
        assert!(Event::Seek(SeekEvent::new_time(ClockTime::ZERO)).is_upstream());
        assert!(Event::FlushStart.is_bidirectional());
    }

    #[test]
    fn seek_flags_resolve_the_snap_direction() {
        assert_eq!(SeekFlags::NONE.snap(), None, "unset = container default");
        assert_eq!(
            (SeekFlags::FLUSH | SeekFlags::KEY_UNIT).snap(),
            None,
            "unrelated bits don't imply a direction"
        );
        assert_eq!(SeekFlags::SNAP_BEFORE.snap(), Some(SeekSnap::Before));
        assert_eq!(SeekFlags::SNAP_AFTER.snap(), Some(SeekSnap::After));
        assert_eq!(
            (SeekFlags::SNAP_BEFORE | SeekFlags::SNAP_AFTER).snap(),
            Some(SeekSnap::Nearest),
            "both bits = nearest"
        );
    }

    #[test]
    fn derive_preserves_seqnum_rate_and_flags() {
        let original = SeekEvent::new_time(ClockTime::from_secs(5))
            .with_rate(2.0)
            .with_stop(SeekPosition::set(9_000));
        let derived = original.derive(SegmentFormat::Bytes, SeekPosition::set(4096));

        // The whole point: one logical seek, so one seqnum. It is what keeps
        // the flush epoch idempotent and correlates the two SeekDones.
        assert_eq!(derived.seqnum(), original.seqnum());
        assert_eq!(derived.rate, original.rate);
        assert_eq!(derived.flags, original.flags);

        assert_eq!(derived.format, SegmentFormat::Bytes);
        assert_eq!(derived.start.position, 4096);
        // stop does not survive a format change: converting it needs its own
        // estimate, so the caller must chain with_stop deliberately.
        assert_eq!(derived.stop.seek_type, SeekType::None);
    }

    #[test]
    fn refinement_rounds_share_the_seqnum_but_outrank_by_epoch() {
        let original = SeekEvent::new_time(ClockTime::from_secs(5));
        let round1 = original.derive_refined(SegmentFormat::Bytes, SeekPosition::set(1_000));
        let round2 = round1.derive_refined(SegmentFormat::Bytes, SeekPosition::set(2_000));

        // Same logical seek throughout — SeekDone still correlates.
        assert_eq!(round1.seqnum(), original.seqnum());
        assert_eq!(round2.seqnum(), original.seqnum());
        assert_eq!(original.refine_round(), 0);
        assert_eq!(round1.refine_round(), 1);
        assert_eq!(round2.refine_round(), 2);

        // Epoch strictly increases per round, so a correction passes the
        // executor's newest-wins dedup and sheds the mis-landed round.
        assert!(original.epoch() < round1.epoch());
        assert!(round1.epoch() < round2.epoch());

        // ...but any NEWER seek outranks every round of an older one.
        let newer = SeekEvent::new_time(ClockTime::from_secs(9));
        assert!(newer.epoch() > round2.epoch());

        // Plain derive stays within the current round: translation is not
        // refinement.
        let translated = round1.derive(SegmentFormat::Bytes, SeekPosition::set(3_000));
        assert_eq!(translated.refine_round(), 1);
        assert_eq!(translated.epoch(), round1.epoch());
    }

    #[test]
    fn seek_flags_operators_match_union() {
        let combined = SeekFlags::FLUSH | SeekFlags::KEY_UNIT | SeekFlags::SNAP_AFTER;
        assert!(combined.contains(SeekFlags::FLUSH));
        assert!(combined.contains(SeekFlags::KEY_UNIT));
        assert!(combined.contains(SeekFlags::SNAP_AFTER));
        assert!(!combined.contains(SeekFlags::SNAP_BEFORE));

        let mut flags = SeekFlags::FLUSH;
        flags |= SeekFlags::SNAP_BEFORE;
        assert_eq!(flags, SeekFlags::FLUSH | SeekFlags::SNAP_BEFORE);

        assert_eq!(combined & SeekFlags::FLUSH, SeekFlags::FLUSH);
        assert!((combined & SeekFlags::SNAP_BEFORE).is_empty());
    }

    #[test]
    fn test_event_serialization() {
        assert!(Event::Eos.is_serialized());
        assert!(Event::Tags(TagsEvent::new(TagList::new())).is_serialized());
        assert!(!Event::FlushStart.is_serialized());
        assert!(!Event::FlushStop(FlushStopEvent::default()).is_serialized());
    }

    #[test]
    fn test_stream_start() {
        let event = StreamStartEvent::new("stream-001");
        assert_eq!(event.stream_id, "stream-001");
        assert!(event.flags.is_empty());

        let event = StreamStartEvent::with_flags("stream-002", StreamFlags::SPARSE);
        assert!(event.flags.contains(StreamFlags::SPARSE));
    }

    #[test]
    fn test_segment() {
        let seg = SegmentEvent::new_time(ClockTime::from_secs(10), Some(ClockTime::from_secs(60)));
        assert_eq!(seg.format, SegmentFormat::Time);
        assert_eq!(seg.start, 10_000_000_000);
        assert_eq!(seg.stop, 60_000_000_000);
        assert_eq!(seg.rate, 1.0);
    }

    #[test]
    fn test_seek() {
        let seek = SeekEvent::new_time(ClockTime::from_secs(30));
        assert_eq!(seek.format, SegmentFormat::Time);
        assert!(seek.flags.contains(SeekFlags::FLUSH));
        assert!(seek.flags.contains(SeekFlags::KEY_UNIT));
        assert_eq!(seek.start.position, 30_000_000_000);
    }

    #[test]
    fn seek_seqnums_strictly_increase_and_clones_share_them() {
        // Monotonicity is a correctness requirement: the flush epoch
        // *becomes* the seqnum on a flushing seek (fetch_max).
        let a = SeekEvent::new_time(ClockTime::from_secs(1));
        let b = SeekEvent::new_bytes(0);
        let c = SeekEvent::new(SegmentFormat::Time, SeekPosition::end(-1));
        assert!(a.seqnum() < b.seqnum());
        assert!(b.seqnum() < c.seqnum());
        assert!(a.seqnum() > 0, "0 is reserved for 'no seek yet'");
        // The executor's per-source fan-out clones one seek; sharing the
        // seqnum is what makes the epoch transition idempotent.
        assert_eq!(c.clone().seqnum(), c.seqnum());
    }

    #[test]
    fn test_pipeline_item() {
        let buffer = make_test_buffer();
        let item: PipelineItem = buffer.into();
        assert!(item.is_buffer());

        let event = Event::Eos;
        let item: PipelineItem = event.into();
        assert!(item.is_event());
    }

    #[test]
    fn test_custom_event() {
        let event = CustomEvent::new("my-event")
            .with_data("key1", "value1")
            .with_data("key2", 42u64);

        assert_eq!(event.name, "my-event");
        assert!(event.get("key1").is_some());
        assert!(event.get("key2").is_some());
    }
}
