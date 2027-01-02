//! Placing a buffer in time: the shared running-time base, and the rules a
//! sink follows against it.
//!
//! One module because they are one contract, and a sink that disagreed with
//! its siblings on any part of it would put the pipeline out of sync:
//!
//! - [`SyncBase`] — the clock reading that means running time zero, shared
//!   and re-anchored on a flushing seek. [`SyncHandle`] is one element's view
//!   of it, carrying the [`SyncRole`] the graph gave it.
//! - [`AnchorGate`] — who fixes that origin for each flush generation, and
//!   what a sink does while it is not yet fixed ([`Anchor`]).
//! - [`schedule`] — wait, present, or drop-late, given a target and now.
//! - [`StallWatch`] — when to stop believing a clock that has stopped moving.
//! - [`clip_to_segment`] and [`realign`] — the audio side: what part of a
//!   buffer is in segment, and how to place it against the device's own
//!   write cursor.
//!
//! # Why this exists
//!
//! A pacing sink decides when to present a buffer by comparing the buffer's
//! *segment running time* — `(pts - segment.start) / |rate| + segment.base` —
//! against the pipeline clock. That comparison needs a third quantity: the
//! clock reading that corresponds to running time zero. GStreamer calls it
//! `base_time`, and recalculating it on a flushing seek is what keeps the
//! audio and video sinks agreeing about *now*.
//!
//! Parallax used to hand every element a `base_time` **copied by value** at
//! `Executor::start`, so nothing could re-anchor it afterwards. A flushing
//! seek emits one `Segment` per pad with `base = 0` — running time restarts —
//! while an audio-provided master clock keeps counting monotonically upward,
//! so the two numbers stop meaning the same thing the instant you seek.
//! `AutoVideoSink` worked around that with a private, arrival-time anchor:
//! whatever wall-clock instant its first post-seek frame happened to reach the
//! sink became "running time zero for video". `AlsaSink` had no anchor at all.
//! The resulting A/V offset was the arrival skew between the two branches, and
//! it was frozen in until the next seek.
//!
//! [`SyncBase`] replaces the copied value with one shared cell. Reads are a
//! single relaxed-ish atomic load on the hot path; the *decision* to re-anchor
//! is taken under a mutex, because it happens once per sink per seek and being
//! obviously correct matters more there than being fast.
//!
//! # The anchoring contract
//!
//! - **Generations.** Every anchor is taken *for a generation*. Generation 0
//!   is start-up; afterwards the generation is the seek's
//!   [`epoch`](crate::event::SeekEvent::epoch), delivered in band by
//!   [`FlushStopEvent::epoch`](crate::event::FlushStopEvent), so every sink
//!   derives the same number from the same event with no cross-task
//!   handshake. Epochs are monotonic by construction, so a late anchor from an
//!   older seek can never overwrite a newer one.
//! - **The master wins.** The sink whose element provided the selected clock
//!   (`AlsaSink`, priority 150) is the sync master: its clock *is* the
//!   timeline, so its answer is authoritative. It may override a non-master
//!   that anchored first, once per generation. Each element learns its role
//!   from the [`SyncHandle`] the executor hands it, so a caller cannot claim
//!   an authority it was not given.
//! - **Nobody stalls.** A non-master that has waited `ANCHOR_GRACE` without
//!   the master showing up anchors itself. A video-only pipeline has no master
//!   at all and every sink is first-come — which is exactly the old
//!   `PtsPacer` behaviour, except now it is shared rather than private.
//!
//! # A playout delay
//!
//! The origin of a generation can be fixed later than its first buffer
//! arrives ([`SyncBase::set_playout_delay`], set from
//! [`ExecutorConfig::with_playout_delay`](crate::pipeline::ExecutorConfig::with_playout_delay)).
//! [`AnchorGate::settle`] holds the sink that is to fix it for that long
//! before answering [`Anchor::Yours`]. That is the master, whose device has
//! not started on the generation yet, or the first sink there when the graph
//! has none. A slave waiting for the master waits the delay longer. Every
//! paced sink holds its first buffer meanwhile, and what arrives behind it
//! waits in the links and in the source. A live source at its edge delivers
//! data about when it is due, and that store is the reserve that lets a
//! frame the network delays still be on time.
//!
//! A buffer handled while a seek is in flight is not held. That is the
//! window between the seek's dispatch and the flush that opens its generation
//! at this sink. Such a buffer is pre-seek data the flush has not shed yet,
//! and the reserve belongs to the generation the seek opens. Holding it
//! would add a delay to the seek and then play what the seek abandoned.
//!
//! The origin itself is not moved. Moving it later would have the running
//! time sit before zero for the length of the delay, which [`ClockTime`]
//! cannot say: a frame due at zero would read as due, and [`StallWatch`]
//! would take the motionless running time for a stopped clock.
//!
//! # A seek while paused
//!
//! A flushing seek shows its picture without a resume (#950), and the master
//! is held then: it plays nothing, so it fixes no origin. A video sink does
//! not wait for it ([`AnchorGate::for_pictures`]). It fixes the origin itself
//! at the frozen clock reading, shows the one picture, and the master
//! overrides that origin when the resume brings its first buffer. An audio
//! sink keeps waiting: what it takes is heard.
//!
//! # Scope: one origin per pipeline
//!
//! The base is pipeline-wide, as GStreamer's `base_time` is. A flushing seek
//! that reaches only some of a multi-source graph's chains still moves the
//! origin for all of them — the chains that did not flush keep their own
//! accumulated `segment.base`, so their running time is continuous, but they
//! are measured against the new origin. Single-source graphs (every player,
//! every capture pipeline) are unaffected; a graph that seeks one of several
//! independent sources while pacing the others should not rely on this.
//!
//! # What re-anchoring does *not* touch
//!
//! The clock itself. It stays monotonic:
//! [`PausableClock`](crate::clock::PausableClock) still folds a pause span out
//! of `now()`, and `PlayedPosition::release` still lets the clock run at wall
//! rate after the audio stream ends. Only the origin moves.

use crate::clock::ClockTime;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// How long a non-master sink waits for the master to anchor a generation
/// before anchoring it itself.
///
/// Long enough to cover a decoder restart on the other branch, short enough
/// that a dead audio branch cannot visibly stall the picture.
pub const ANCHOR_GRACE: Duration = Duration::from_millis(250);

/// The generation used before any seek has happened.
pub const INITIAL_GENERATION: u64 = 0;

/// Whether an element may define running-time zero authoritatively.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncRole {
    /// The sink whose element provided the selected clock. Its device *is*
    /// the timeline, so its anchor overrides anyone else's for a generation.
    Master,
    /// Everyone else. May anchor a generation the master has not claimed —
    /// which is what keeps a pipeline with no master, or one whose master
    /// branch has stalled, from waiting forever.
    Slave,
}

/// Which anchor is currently installed.
#[derive(Debug)]
struct AnchorState {
    /// Generation the installed base was anchored for.
    generation: u64,
    /// Whether *any* anchor has been taken yet.
    anchored: bool,
    /// Whether the elected master took this generation's anchor.
    master_claimed: bool,
}

/// The clock reading that maps to running time zero, shared by every element.
///
/// See the [module docs](self) for the contract. Cheap to read, cheap to
/// clone (it lives behind an `Arc`), and safe to anchor from several sink
/// tasks at once.
#[derive(Debug)]
pub struct SyncBase {
    /// The base, in clock nanoseconds. [`ClockTime::NONE`]'s sentinel is
    /// stored verbatim, so a pipeline with no started clock reads back NONE
    /// and every derived running time is NONE too.
    base_ns: AtomicU64,
    /// `generation + 1` of the installed anchor; 0 means "never anchored".
    /// Separate from the mutex so [`Self::is_anchored`] is a plain load on
    /// the polling path.
    anchored_generation: AtomicU64,
    /// Whether the pipeline is deliberately paused.
    ///
    /// A paced sink waiting on a frozen clock has to know *why* it is frozen:
    /// a pause is meant to stall it indefinitely, a starved master is not.
    /// See [`StallWatch`].
    paused: AtomicBool,
    /// The epoch of the newest flushing seek to enter the graph.
    ///
    /// A sink inside a clock wait cannot reach its own loop head, so it
    /// cannot see the `FlushStart` queued behind the buffer it is holding —
    /// and that buffer belongs to a position the seek has abandoned. This is
    /// the one signal that reaches it in place: raised the moment the seek is
    /// dispatched, so the wait can be abandoned instead of run to term.
    /// GStreamer unschedules the sink's clock wait on flush for the same
    /// reason.
    flush_epoch: AtomicU64,
    /// The epoch of the newest seek a node has answered with a flush.
    ///
    /// Behind `flush_epoch` until a source, or a demuxer in the middle of
    /// the graph, has repositioned, and for good where the seek was refused.
    /// Once it rises a flush is on its way, and what a sink on its path
    /// still holds from before is abandoned for certain.
    flushed: AtomicU64,
    /// How many such answers there have been. Each source of the graph gives
    /// its own to one seek, and `flushed` rises with the first only: a
    /// subtitle file's, say, while the film's is still to come.
    answers: AtomicU64,
    /// The node index of the sync master, if the graph elected one.
    /// `None` means nobody is coming, so a slave anchors immediately instead
    /// of burning [`ANCHOR_GRACE`] first.
    master: Option<usize>,
    /// How long the sink that fixes a generation's origin holds its first
    /// buffer first, in nanoseconds ([`Self::set_playout_delay`]).
    playout_delay_ns: AtomicU64,
    state: Mutex<AnchorState>,
}

impl SyncBase {
    /// A base starting at `base_time`, not yet anchored by any sink.
    ///
    /// Pass [`ClockTime::NONE`] when the pipeline has no started clock; every
    /// running time derived from it is then NONE, which is the "consume as
    /// fast as buffers arrive" signal sinks already understand.
    /// `master` is the graph index of the node whose element provided the
    /// selected clock; `None` when no node did.
    pub fn new(base_time: ClockTime, master: Option<usize>) -> Self {
        Self {
            base_ns: AtomicU64::new(base_time.nanos()),
            anchored_generation: AtomicU64::new(0),
            paused: AtomicBool::new(false),
            flush_epoch: AtomicU64::new(0),
            flushed: AtomicU64::new(0),
            answers: AtomicU64::new(0),
            master,
            playout_delay_ns: AtomicU64::new(0),
            state: Mutex::new(AnchorState {
                generation: INITIAL_GENERATION,
                anchored: false,
                master_claimed: false,
            }),
        }
    }

    /// Fix the origin of every generation from now on `delay` after its
    /// first buffer reaches the sink that fixes it: every paced sink holds
    /// its first buffer of a generation that long (see the
    /// [module docs](self)). An origin already fixed stays where it is.
    pub fn set_playout_delay(&self, delay: Duration) {
        let nanos = u64::try_from(delay.as_nanos()).unwrap_or(u64::MAX);
        self.playout_delay_ns.store(nanos, Ordering::Release);
    }

    /// How long the sink that fixes a generation's origin holds its first
    /// buffer before it does.
    #[inline]
    pub fn playout_delay(&self) -> Duration {
        Duration::from_nanos(self.playout_delay_ns.load(Ordering::Acquire))
    }

    /// Record whether the pipeline is deliberately paused.
    #[inline]
    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Release);
    }

    /// Whether the pipeline is deliberately paused.
    #[inline]
    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Acquire)
    }

    /// A flushing seek is entering the graph. Idempotent and monotonic, so
    /// a duplicate dispatch cannot walk it backwards.
    #[inline]
    pub fn note_flush(&self, epoch: u64) {
        self.flush_epoch.fetch_max(epoch, Ordering::AcqRel);
    }

    /// The epoch of the newest flushing seek dispatched into the graph.
    #[inline]
    pub fn flush_epoch(&self) -> u64 {
        self.flush_epoch.load(Ordering::Acquire)
    }

    /// A node has answered the seek of `epoch` with a flush, which it is
    /// about to send. Monotonic, as [`note_flush`](Self::note_flush) is.
    pub(crate) fn note_flushed(&self, epoch: u64) {
        self.flushed.fetch_max(epoch, Ordering::AcqRel);
        // After: whoever reads the new count sees the epoch that goes with it.
        self.answers.fetch_add(1, Ordering::AcqRel);
    }

    /// Whether any element in this pipeline is the sync master.
    #[inline]
    pub fn has_master(&self) -> bool {
        self.master.is_some()
    }

    /// The role the node at graph index `node` holds.
    #[inline]
    pub fn role_for(&self, node: usize) -> SyncRole {
        match self.master {
            Some(master) if master == node => SyncRole::Master,
            _ => SyncRole::Slave,
        }
    }

    /// The clock time that currently maps to running time zero.
    #[inline]
    pub fn base_time(&self) -> ClockTime {
        ClockTime::from_nanos(self.base_ns.load(Ordering::Acquire))
    }

    /// Running time for a clock reading.
    ///
    /// NONE in, NONE out — and NONE out as well when the pipeline has no
    /// started clock, because the base is NONE then.
    #[inline]
    pub fn running_time(&self, now: ClockTime) -> ClockTime {
        now.saturating_sub(self.base_time())
    }

    /// Whether `generation` (or anything newer) has been anchored.
    #[inline]
    pub fn is_anchored(&self, generation: u64) -> bool {
        match self.anchored_generation.load(Ordering::Acquire) {
            0 => false,
            // `installed` is generation + 1, so this is `>= generation`.
            installed => installed > generation,
        }
    }

    /// The generation currently anchored, if any.
    #[inline]
    pub fn anchored_generation(&self) -> Option<u64> {
        self.anchored_generation
            .load(Ordering::Acquire)
            .checked_sub(1)
    }

    /// Anchor `generation` so that stream running time `rt` maps to clock
    /// reading `now`.
    ///
    /// Returns whether this call installed the anchor. Declines when a newer
    /// generation is already installed, or when this generation is installed
    /// and the caller has no authority to replace it (see the module docs:
    /// the master may override a non-master once).
    ///
    /// A NONE `now` or `rt` is refused rather than stored — an unmappable
    /// buffer must not redefine the timeline.
    pub fn anchor(&self, generation: u64, now: ClockTime, rt: ClockTime, role: SyncRole) -> bool {
        let master = role == SyncRole::Master;
        let (Some(now), Some(rt)) = (now.to_option(), rt.to_option()) else {
            return false;
        };
        // De-poison like the probe/tracer registries: one panicking sink must
        // not turn into a second failure in every other sink task.
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if state.anchored {
            if generation < state.generation {
                return false;
            }
            if generation == state.generation && (!master || state.master_claimed) {
                return false;
            }
        }

        // Publish the base before the generation, so a reader that observes
        // the new generation observes the base that goes with it.
        self.base_ns
            .store(now.nanos().saturating_sub(rt.nanos()), Ordering::Release);
        state.generation = generation;
        state.anchored = true;
        state.master_claimed = master;
        self.anchored_generation
            .store(generation.saturating_add(1), Ordering::Release);
        true
    }
}

impl Default for SyncBase {
    fn default() -> Self {
        Self::new(ClockTime::NONE, None)
    }
}

/// One element's view of the pipeline's [`SyncBase`], carrying the role the
/// executor gave it.
///
/// Handed to every element through `set_clock` and reachable from
/// `ProduceContext::sync` / `ConsumeContext::sync`. Cloning is an `Arc`
/// bump. The role is baked in so [`anchor`](Self::anchor) cannot be called
/// with an authority the element was not granted.
#[derive(Debug, Clone)]
pub struct SyncHandle {
    base: Arc<SyncBase>,
    role: SyncRole,
}

impl SyncHandle {
    /// Bind `base` to `role`.
    pub fn new(base: Arc<SyncBase>, role: SyncRole) -> Self {
        Self { base, role }
    }

    /// This element's role.
    #[inline]
    pub fn role(&self) -> SyncRole {
        self.role
    }

    /// Whether this element defines running-time zero authoritatively.
    #[inline]
    pub fn is_master(&self) -> bool {
        self.role == SyncRole::Master
    }

    /// Whether *any* element in the pipeline is the master — i.e. whether it
    /// is worth waiting [`ANCHOR_GRACE`] for one.
    #[inline]
    pub fn has_master(&self) -> bool {
        self.base.has_master()
    }

    /// The shared base itself.
    #[inline]
    pub fn base(&self) -> &Arc<SyncBase> {
        &self.base
    }

    /// The clock time that currently maps to running time zero.
    #[inline]
    pub fn base_time(&self) -> ClockTime {
        self.base.base_time()
    }

    /// Running time for a clock reading.
    #[inline]
    pub fn running_time(&self, now: ClockTime) -> ClockTime {
        self.base.running_time(now)
    }

    /// Whether `generation` (or anything newer) has been anchored.
    #[inline]
    pub fn is_anchored(&self, generation: u64) -> bool {
        self.base.is_anchored(generation)
    }

    /// Whether the pipeline is deliberately paused.
    #[inline]
    pub fn is_paused(&self) -> bool {
        self.base.is_paused()
    }

    /// The epoch of the newest flushing seek dispatched into the graph.
    #[inline]
    pub fn flush_epoch(&self) -> u64 {
        self.base.flush_epoch()
    }

    /// The epoch of the newest seek answered with a flush, anywhere in the
    /// graph. Always 0 in a hybrid run, which keeps no account of it.
    #[inline]
    pub(crate) fn flushed(&self) -> u64 {
        self.base.flushed.load(Ordering::Acquire)
    }

    /// How many answers of that kind there have been.
    fn answers(&self) -> u64 {
        self.base.answers.load(Ordering::Acquire)
    }

    /// The same base, bound to the role the node at graph index `node`
    /// holds. This is how the executor gives each element its handle without
    /// threading the master's identity through every spawn signature.
    pub fn for_node(&self, node: usize) -> Self {
        Self {
            base: Arc::clone(&self.base),
            role: self.base.role_for(node),
        }
    }

    /// Anchor `generation` with this handle's role. See
    /// [`SyncBase::anchor`].
    pub fn anchor(&self, generation: u64, now: ClockTime, rt: ClockTime) -> bool {
        self.base.anchor(generation, now, rt, self.role)
    }

    /// See [`SyncBase::playout_delay`].
    #[inline]
    pub fn playout_delay(&self) -> Duration {
        self.base.playout_delay()
    }
}

// ============================================================================
// Audio-side helpers shared by every sink that maps stream time to the clock
// ============================================================================
/// The frames of a buffer that fall inside the segment (#265).
///
/// A seek lands the audio track at or *before* the reference track's
/// keyframe — MP4 seeks every non-reference track with `SeekSnap::Before`
/// precisely so playback does not open with an audio gap — so the first
/// post-seek buffer routinely straddles `segment.start`. The video path has
/// clipped that pre-roll since #165 (`SegmentClip` in the decoders, and
/// `AutoVideoSink` as the last line); the audio path clipped it nowhere at
/// all, so the sink played samples the segment says are not in it and the
/// stream-time-to-clock mapping was wrong at its origin.
///
/// Returns `(skip, keep)` in frames: `skip` frames trimmed off the head,
/// `keep` frames written. `keep == 0` means the whole buffer is out of
/// segment. Pure integer arithmetic over the sink's own configured rate, so
/// it is testable without a device — same reasoning as `AlsaSink`'s `rebase_written`.
///
/// Reverse segments are passed through untouched: a PTS below `start` there
/// is the walk's own termination, not pre-roll, which is the same rule
/// `AutoVideoSink`'s own clip follows.
pub fn clip_to_segment(
    segment: &crate::event::SegmentEvent,
    pts: ClockTime,
    frames: usize,
    sample_rate: u32,
) -> (usize, usize) {
    let (Some(pts), true) = (pts.to_option(), segment.rate > 0.0) else {
        return (0, frames);
    };
    let rate = sample_rate.max(1) as u128;
    let pts_ns = pts.nanos() as i128;

    // Head: round *up*, so a frame straddling the boundary is dropped
    // rather than played early.
    let skip = if pts_ns < segment.start as i128 {
        let gap = (segment.start as i128 - pts_ns) as u128;
        let f = gap.saturating_mul(rate).div_ceil(1_000_000_000);
        (f.min(frames as u128)) as usize
    } else {
        0
    };

    // Tail: a seek with a `stop` ends playback there, so a buffer straddling
    // it keeps only the part below. Round *down* for the mirror reason.
    let mut keep = frames - skip;
    if segment.stop >= 0 {
        let first_ns = pts_ns + (skip as u128).saturating_mul(1_000_000_000).div_ceil(rate) as i128;
        if first_ns >= segment.stop as i128 {
            return (skip, 0);
        }
        let room = (segment.stop as i128 - first_ns) as u128;
        let f = room.saturating_mul(rate) / 1_000_000_000;
        keep = keep.min(f as usize);
    }
    (skip, keep)
}

/// How many frames of *running time* a buffer of `frames` occupies at `rate`.
///
/// A segment maps media time to running time by dividing by `|rate|`
/// ([`SegmentEvent::to_running_time`](crate::event::SegmentEvent::to_running_time)),
/// so a buffer holding N frames of media occupies `N / |rate|` of running
/// time. An audio sink whose clock is its own write cursor must advance that
/// cursor by this many frames, not by N, or the clock falls a factor of
/// `rate` behind where every paced branch needs it (#280).
///
/// A rate of zero or a non-finite one is treated as 1: the caller has already
/// declined such a seek, and inventing an infinity here would be worse than
/// playing on.
pub fn frames_at_rate(frames: usize, rate: f64) -> usize {
    let rate = rate.abs();
    if !rate.is_finite() || rate == 0.0 || rate == 1.0 {
        return frames;
    }
    (frames as f64 / rate).round() as usize
}

/// How many frames of *media* fill `frames` of running time at `rate`: the
/// inverse of [`frames_at_rate`].
///
/// [`realign`] measures in running time, the timeline the cursor is on, but
/// a buffer holds media. At 2x, an overlap of N frames of running time is 2N
/// frames of the buffer, and a sink that cut N would leave the cursor ahead
/// by the difference once it advanced over the rest.
///
/// A rate of zero or a non-finite one is treated as 1, as [`frames_at_rate`]
/// treats it.
pub fn media_frames_at_rate(frames: usize, rate: f64) -> usize {
    let rate = rate.abs();
    if !rate.is_finite() || rate == 0.0 || rate == 1.0 {
        return frames;
    }
    (frames as f64 * rate).round() as usize
}

/// How long `frames` last at `sample_rate`, in nanoseconds.
pub fn frames_to_nanos(frames: u64, sample_rate: u32) -> u64 {
    frames
        .saturating_mul(1_000_000_000)
        .checked_div(sample_rate.max(1) as u64)
        .unwrap_or(0)
}

/// How an audio sink should reconcile the buffer it has been handed with the
/// point its device has actually reached (#265).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Realign {
    /// Write it as it is.
    None,
    /// The stream skipped ahead: write this many frames of silence first, or
    /// the device plays the new content early and every later sample is off
    /// by the gap.
    Silence(usize),
    /// The stream overlaps what has already been written by this many
    /// frames of running time: drop that much off the head, converted to the
    /// buffer's media frames with [`media_frames_at_rate`].
    Trim(usize),
    /// The discontinuity is beyond anything worth papering over. Start the
    /// timeline again from this buffer.
    Restart,
}

impl Realign {
    /// Where the first sample actually written lands, given the buffer's
    /// running time and the cursor it was reconciled against.
    ///
    /// Worth stating separately because the arithmetic is easy to get wrong
    /// in exactly one place: filling a gap advances the device by the silence
    /// *as well as* the payload, so a cursor advanced by the payload alone
    /// ends up short by precisely the gap it had just closed — reintroducing
    /// the drift the fill existed to remove.
    pub fn placed_at(self, rt: ClockTime, expected: ClockTime) -> ClockTime {
        match self {
            // The gap is closed, so the payload starts where it claims to.
            Self::Silence(_) | Self::Restart => rt,
            // The trimmed head is exactly what was already written, so the
            // remainder starts at the cursor. Same for a no-op, whose
            // sub-tolerance offset is deliberately absorbed rather than
            // allowed to accumulate.
            Self::None | Self::Trim(_) => match expected.to_option() {
                Some(expected) => expected,
                None => rt,
            },
        }
    }
}

/// Decide how to place a buffer whose segment running time is `rt` when the
/// next sample written is due at `expected`.
///
/// An audio sink's clock is its own write cursor, so a gap in the stream —
/// a lost packet, a demuxer dropping a frame — moves the content without
/// moving the clock, and every branch pacing against that clock drifts by
/// the gap. Filling the gap keeps the mapping true; `tolerance` is the slack
/// below which it is not worth touching (one device period is the sensible
/// choice), and `max_gap` bounds how much silence a bogus timestamp can talk
/// the sink into writing before it gives up and re-anchors instead.
pub fn realign(
    rt: ClockTime,
    expected: ClockTime,
    sample_rate: u32,
    tolerance: Duration,
    max_gap: Duration,
) -> Realign {
    let (Some(rt), Some(expected)) = (rt.to_option(), expected.to_option()) else {
        return Realign::None;
    };
    let rate = sample_rate.max(1) as u128;
    let delta = rt.nanos() as i128 - expected.nanos() as i128;
    let magnitude = delta.unsigned_abs();
    if magnitude <= tolerance.as_nanos() {
        return Realign::None;
    }
    if magnitude > max_gap.as_nanos() {
        return Realign::Restart;
    }
    let frames = (magnitude.saturating_mul(rate) / 1_000_000_000) as usize;
    if frames == 0 {
        return Realign::None;
    }
    if delta > 0 {
        Realign::Silence(frames)
    } else {
        Realign::Trim(frames)
    }
}

/// How long a paced sink keeps waiting on a clock that is not moving before
/// giving up on it.
///
/// Long enough to sit through a flush gap or a slow decoder without
/// flinching; short enough that a starved pipeline recovers in well under a
/// second rather than never.
pub const STALL_LIMIT: Duration = Duration::from_millis(500);

/// Watches whether the clock is advancing while a sink waits on it.
///
/// A clock provided by a device only moves while that device consumes, and a
/// sink paced against it can be the reason it stops: the sink holds its
/// buffer, its link fills, the producer blocks feeding that link, and the
/// branch that would have advanced the clock is starved of data. Every
/// participant is then waiting for a consequence of its own wait. The link
/// depths make it unlikely — that is what `parallax-player`'s 24/96 are for —
/// but no depth rules it out, and `--loop` with repeated seeks finds it.
///
/// So a paced sink gives up on a clock that has stopped: it presents the
/// buffer, which drains its link and restarts everything. Pacing degrades to
/// blit-on-arrival, which is what a clockless pipeline does anyway, and it
/// self-heals the moment the clock moves again. A **deliberate** pause is
/// excluded — stalling there is the whole point.
#[derive(Debug)]
pub struct StallWatch {
    limit: Duration,
    last: ClockTime,
    since: Option<std::time::Instant>,
}

impl StallWatch {
    /// A watch that gives up after `limit` of a motionless clock.
    pub fn new(limit: Duration) -> Self {
        Self {
            limit,
            last: ClockTime::NONE,
            since: None,
        }
    }

    /// Feed the current running time. Returns true once the clock has been
    /// still for longer than the limit and the pipeline is not paused.
    ///
    /// The count starts when a reading is *first* seen, not when it is seen a
    /// second time, so the limit means what it says however coarsely the
    /// caller polls.
    pub fn stalled(&mut self, now: ClockTime, paused: bool) -> bool {
        self.stalled_at(now, paused, std::time::Instant::now())
    }

    /// [`stalled`](Self::stalled) with the wall-clock instant supplied, so a
    /// test can state exactly how long the clock has been still instead of
    /// sleeping and hoping the scheduler agrees — the same split as
    /// `RateMeter::add_at`.
    pub fn stalled_at(&mut self, now: ClockTime, paused: bool, at: std::time::Instant) -> bool {
        if paused {
            self.since = None;
            self.last = now;
            return false;
        }
        if now != self.last || self.since.is_none() {
            self.last = now;
            self.since = Some(at);
            return false;
        }
        self.since
            .is_some_and(|since| at.saturating_duration_since(since) >= self.limit)
    }
}

impl Default for StallWatch {
    fn default() -> Self {
        Self::new(STALL_LIMIT)
    }
}

/// What a sink should do about this generation's origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Anchor {
    /// The origin is fixed; pace against it.
    Ready,
    /// Nobody else is going to fix it — do it, with a clock reading taken
    /// *now*. The gate deliberately does not carry one: deciding can involve
    /// waiting, and a reading taken before the wait would be exactly that
    /// much wrong.
    Yours,
    /// A flushing seek superseded the buffer while we waited for the master.
    /// It belongs to a position nobody is playing any more.
    Superseded,
}

/// Drives one sink's part of the per-generation anchor handshake (#265).
///
/// Held by a pacing sink; see [`SyncBase`] for the contract. The rules it
/// encodes, in one place so every sink follows the same ones:
///
/// - the master anchors immediately — its device's progress *is* the clock;
/// - with no master in the graph, whoever gets there first anchors, which is
///   what a video-only pipeline wants and what the old private per-sink
///   anchor already did;
/// - otherwise wait for the master, but only for `grace`: a stalled or
///   absent audio branch must not freeze the picture;
/// - with a [playout delay](SyncBase::set_playout_delay), whoever is to
///   anchor holds that long first, and a slave waits that much longer for
///   the master. With no master, a sink that arrives during another's hold
///   plays as soon as that one anchors;
/// - a sink of pictures ([`for_pictures`](Self::for_pictures)) waits for
///   nobody while the pipeline is paused after a seek.
#[derive(Debug)]
pub struct AnchorGate {
    generation: u64,
    grace: Duration,
    /// How long this sink has waited for the master's anchor in this
    /// generation, time paused not counted: the master's hold does not count
    /// it either, so a pause during the hold must not run this wait out.
    waited: Duration,
    /// The generation this sink has already answered for, so the common path
    /// is an atomic load rather than the anchor's mutex on every buffer.
    claimed: Option<u64>,
    /// Whether the sink shows pictures, which it can do while paused.
    pictures: bool,
    /// The newest seek a buffer was given up for while paused
    /// ([`superseded`](Self::superseded)).
    given_up_for: u64,
    /// How many seeks had been answered with a flush, one source at a time,
    /// when a buffer was given up with the clock running. Apart from
    /// `given_up_for`: a buffer given up while paused leaves the next old
    /// one, after the resume, to be given up as well.
    given_up_at: u64,
    /// A picture of this generation went up while paused and left the
    /// playout delay to be held. The buffers behind it are for after the
    /// resume, and wait out a further pause.
    shown_early: bool,
}

impl Default for AnchorGate {
    fn default() -> Self {
        Self {
            generation: INITIAL_GENERATION,
            grace: ANCHOR_GRACE,
            waited: Duration::ZERO,
            claimed: None,
            pictures: false,
            given_up_for: INITIAL_GENERATION,
            given_up_at: 0,
            shown_early: false,
        }
    }
}

impl AnchorGate {
    /// A gate that waits at most `grace` for the master.
    pub fn with_grace(grace: Duration) -> Self {
        Self {
            grace,
            ..Self::default()
        }
    }

    /// The gate of a sink that shows pictures.
    ///
    /// The picture of a flushing seek goes up while the pipeline is paused
    /// (#950), when the master, which plays nothing, fixes no origin and no
    /// playout delay runs. So this gate does not wait then. Before the first
    /// seek it does: nobody has asked for a picture, and the resume shows
    /// the opening one in its turn.
    pub fn for_pictures() -> Self {
        Self {
            pictures: true,
            ..Self::default()
        }
    }

    /// How long this gate waits for the master.
    pub fn grace(&self) -> Duration {
        self.grace
    }

    /// Set how long this gate waits for the master.
    pub fn set_grace(&mut self, grace: Duration) {
        self.grace = grace;
    }

    /// The generation currently being anchored.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// A flush opened a new generation, named in band by `FlushStop`.
    pub fn open(&mut self, generation: u64) {
        self.generation = generation;
        self.waited = Duration::ZERO;
        self.claimed = None;
        self.shown_early = false;
    }

    /// Whether a flushing seek has abandoned the buffer this sink is
    /// handling, which it began at flush epoch `entered_at`
    /// ([`SyncHandle::flush_epoch`]). The sink then gives that buffer up. For
    /// a wait that is this sink's own: [`settle`](Self::settle) asks for
    /// itself.
    ///
    /// A seek dispatched since then has. While paused, so has one whose
    /// flush has not arrived yet, even if it was dispatched before the
    /// buffer was taken: the clock stands still, so a wait for it would keep
    /// the sink from the flush until the resume.
    ///
    /// That flush may never come: the seek was refused, or it went to a
    /// source this sink is not behind, or the way here is an RT bridge,
    /// which carries no flush. The epoch does not say which, and it stays
    /// ahead of this gate for the rest of the run. So a seek costs one
    /// buffer while paused and no more. One is enough: with that buffer out
    /// of its hands the sink is back in its task, which takes the flush
    /// whenever it comes.
    ///
    /// While the clock runs, a seek from before the buffer was taken counts
    /// once a source has answered it with a flush (#956), and not before: it
    /// may still be refused, and the buffer's time comes. Ask again at every
    /// slice of a wait, because that answer can arrive during it; the flush
    /// itself is queued behind the buffer. Here too one buffer is given up
    /// for each answer, which may be one whose flush never reaches this
    /// sink. For each, and not for each seek: of two sources, the one this
    /// sink is not behind may answer first. The older buffers behind it the
    /// executor drops, by the epoch they were made in.
    pub fn superseded(&mut self, sync: &SyncHandle, entered_at: u64) -> bool {
        let epoch = sync.flush_epoch();
        if !sync.is_paused() {
            let answers = sync.answers();
            let abandoned = epoch > entered_at
                || (answers > self.given_up_at && sync.flushed() > self.generation);
            if abandoned {
                self.given_up_at = answers;
            }
            return abandoned;
        }
        let abandoned =
            epoch > entered_at || (epoch > self.generation && epoch > self.given_up_for);
        if abandoned {
            self.given_up_for = epoch;
        }
        abandoned
    }

    /// What a sink of pictures does while the pipeline is paused after a
    /// seek (see [`for_pictures`](Self::for_pictures)), or `None` when that
    /// is not where things stand.
    fn while_paused(&mut self, sync: &SyncHandle) -> Option<Anchor> {
        if !self.pictures
            || self.generation == INITIAL_GENERATION
            || !sync.is_paused()
            || self.shown_early
            || sync.is_anchored(self.generation)
        {
            return None;
        }
        if sync.playout_delay().is_zero() {
            self.claimed = Some(self.generation);
            return Some(Anchor::Yours);
        }
        // Not claimed: the next buffer, after the resume, holds the delay
        // and fixes the origin, or waits for the master to.
        self.shown_early = true;
        Some(Anchor::Ready)
    }

    /// Decide what this sink should do about the current generation's origin.
    ///
    /// `entered_at` is the flush epoch the buffer began being handled under
    /// ([`SyncHandle::flush_epoch`]): a seek dispatched *after* it abandons
    /// the buffer, and waiting the grace out for an anchor nobody will
    /// publish would hold that seek up by however long is left.
    ///
    /// Deliberately narrow: only a seek arriving during this call supersedes.
    /// Comparing against the generation instead would look tidier and would
    /// be a trap — an element that declares seekability and then declines the
    /// seek leaves the epoch permanently ahead, and every buffer thereafter
    /// would be dropped. The exception is a gate of
    /// [pictures](Self::for_pictures): a seek from before the buffer
    /// supersedes too: once for each source that answers it with a flush,
    /// or while paused, once, if that flush has only not come yet
    /// ([`superseded`](Self::superseded)).
    pub async fn settle(&mut self, sync: &SyncHandle, entered_at: u64) -> Anchor {
        // Already dealt with by this sink: the common path, and the reason it
        // costs an atomic load rather than the anchor's mutex per buffer.
        if self.claimed == Some(self.generation) {
            return Anchor::Ready;
        }
        if let Some(answer) = self.while_paused(sync) {
            return answer;
        }
        // A seek is on its way that this gate has not opened the generation
        // of: the buffer is pre-seek data the flush has not shed yet, or the
        // stream going on after a seek someone declined. Either way the
        // playout delay is the next generation's to hold, not this buffer's
        // — holding it would add a delay to the seek and then play audio the
        // seek abandoned. Not a reason to drop it: see above.
        let seek_in_flight = sync.flush_epoch() > self.generation;
        if sync.is_master() || !sync.has_master() {
            self.claimed = Some(self.generation);
            if seek_in_flight {
                return Anchor::Yours;
            }
            return self.hold(sync, entered_at).await;
        }
        // The master holds the playout delay before it anchors, unless a
        // seek is in flight, when it does not. Time paused is not counted,
        // as the master's hold does not count it: a pause longer than the
        // grace during the hold would otherwise have this sink give up on
        // the master and fix an origin of its own, which the master's would
        // then override.
        let grace = if seek_in_flight {
            self.grace
        } else {
            self.grace.saturating_add(sync.playout_delay())
        };
        let mut last = tokio::time::Instant::now();
        loop {
            // Not claimed: the master may still override, and re-reading is
            // how this sink notices when it does.
            if sync.is_anchored(self.generation) {
                return Anchor::Ready;
            }
            if sync.flush_epoch() > entered_at {
                return Anchor::Superseded;
            }
            // A pause that lands during the wait stops the master too.
            if let Some(answer) = self.while_paused(sync) {
                return answer;
            }
            if self.pictures && self.superseded(sync, entered_at) {
                return Anchor::Superseded;
            }
            if self.waited >= grace {
                tracing::debug!(
                    "sync: no anchor for generation {} after {grace:?}; anchoring this branch itself",
                    self.generation,
                );
                self.claimed = Some(self.generation);
                return Anchor::Yours;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
            let now = tokio::time::Instant::now();
            if !sync.is_paused() {
                self.waited = self.waited.saturating_add(now - last);
            }
            last = now;
        }
    }

    /// Hold the buffer that is to fix the origin for the playout delay, then
    /// answer: [`Anchor::Yours`], or [`Anchor::Ready`] if another sink fixed
    /// it meanwhile, or [`Anchor::Superseded`] if a flushing seek arrived.
    /// Time spent paused is not counted: a pause is not a reserve filling.
    async fn hold(&mut self, sync: &SyncHandle, entered_at: u64) -> Anchor {
        let delay = sync.playout_delay();
        if delay.is_zero() {
            return Anchor::Yours;
        }
        let mut left = delay;
        let mut last = tokio::time::Instant::now();
        while !left.is_zero() {
            if sync.flush_epoch() > entered_at {
                // Answered for nothing: the next buffer starts over.
                self.claimed = None;
                return Anchor::Superseded;
            }
            // With no master, every sink that arrives before the origin is
            // fixed holds. The first to finish fixes it, and the others play
            // from then on, not from the end of their own hold: a sink that
            // arrived later would start that much late.
            if !sync.is_master() && sync.is_anchored(self.generation) {
                return Anchor::Ready;
            }
            // A pause that lands in the hold: a picture goes up now, and
            // the next buffer holds the delay from its beginning.
            if let Some(answer) = self.while_paused(sync) {
                self.claimed = None;
                return answer;
            }
            tokio::time::sleep(left.min(Duration::from_millis(10))).await;
            let now = tokio::time::Instant::now();
            if !sync.is_paused() {
                left = left.saturating_sub(now - last);
            }
            last = now;
        }
        if sync.flush_epoch() > entered_at {
            self.claimed = None;
            return Anchor::Superseded;
        }
        if !sync.is_master() && sync.is_anchored(self.generation) {
            return Anchor::Ready;
        }
        Anchor::Yours
    }
}

// ============================================================================
// Presentation pacing
// ============================================================================

/// Longest single wait a pacing sink will ask for.
///
/// A stream whose timestamps jump forward (a bad demuxer, a wrapped RTP
/// clock) must not park the sink for minutes. Past this the buffer is
/// presented instead.
pub const MAX_WAIT: Duration = Duration::from_secs(1);

/// What to do with a buffer whose presentation time is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pace {
    /// Show it now.
    Present,
    /// Show it after this long.
    Wait(Duration),
    /// Too late to be useful — drop it, `late_ns` past the deadline.
    DropLate {
        /// How far past `max_lateness` the buffer was (running time, ns).
        late_ns: u64,
    },
}

/// Decide what to do with a buffer whose segment running time is `target`,
/// given the clock now reads `now` in running time.
///
/// Both are measured against the same shared [`SyncBase`], which is what
/// makes two sinks on two branches agree. There is deliberately no state
/// here: the pacer used to carry a private anchor pinning its first buffer's
/// mapped time to whatever running time it happened to *arrive* at, which
/// silently discarded the segment's absolute mapping on every seek and made
/// the A/V offset the arrival skew between the branches.
pub fn schedule(target: ClockTime, now: ClockTime, max_lateness: Duration) -> Pace {
    let (Some(target), Some(now)) = (target.to_option(), now.to_option()) else {
        return Pace::Present;
    };
    let (target, now) = (target.nanos(), now.nanos());

    if target > now {
        let wait = Duration::from_nanos(target - now);
        return if wait > MAX_WAIT {
            Pace::Present
        } else {
            Pace::Wait(wait)
        };
    }

    let late_ns = now - target;
    if late_ns > max_lateness.as_nanos() as u64 {
        Pace::DropLate { late_ns }
    } else {
        Pace::Present
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(secs: u64) -> ClockTime {
        ClockTime::from_secs(secs)
    }

    fn delayed(master: Option<usize>, delay: Duration) -> Arc<SyncBase> {
        let base = Arc::new(SyncBase::new(ClockTime::ZERO, master));
        base.set_playout_delay(delay);
        base
    }

    /// The sink that fixes the origin holds its first buffer for the playout
    /// delay before it does; with no delay it answers at once (#347).
    #[tokio::test(start_paused = true)]
    async fn the_sink_that_anchors_holds_the_playout_delay_first() {
        for master in [Some(0), None] {
            let base = delayed(master, Duration::from_millis(500));
            let sync = SyncHandle::new(Arc::clone(&base), base.role_for(0));
            let mut gate = AnchorGate::default();
            let started = tokio::time::Instant::now();
            assert_eq!(gate.settle(&sync, 0).await, Anchor::Yours);
            assert_eq!(started.elapsed(), Duration::from_millis(500), "{master:?}");
            // Answered for: the next buffer of the generation passes.
            assert_eq!(gate.settle(&sync, 0).await, Anchor::Ready);
        }
        let base = delayed(Some(0), Duration::ZERO);
        let sync = SyncHandle::new(base, SyncRole::Master);
        let started = tokio::time::Instant::now();
        assert_eq!(AnchorGate::default().settle(&sync, 0).await, Anchor::Yours);
        assert_eq!(started.elapsed(), Duration::ZERO);
    }

    /// With no master, a second sink that arrives during the first one's
    /// hold plays as soon as the first fixes the origin, not at the end of
    /// a hold of its own, which would start it late by however much later
    /// it arrived.
    #[tokio::test(start_paused = true)]
    async fn with_no_master_a_later_sink_plays_when_the_first_anchors() {
        let base = delayed(None, Duration::from_millis(500));
        let first = SyncHandle::new(Arc::clone(&base), base.role_for(0));
        let second = SyncHandle::new(Arc::clone(&base), base.role_for(1));
        let anchoring = tokio::spawn(async move {
            let mut gate = AnchorGate::default();
            assert_eq!(gate.settle(&first, 0).await, Anchor::Yours);
            first.anchor(gate.generation(), t(1), ClockTime::ZERO);
        });
        tokio::time::sleep(Duration::from_millis(150)).await;
        let started = tokio::time::Instant::now();
        let mut gate = AnchorGate::default();
        assert_eq!(gate.settle(&second, 0).await, Anchor::Ready);
        let held = started.elapsed();
        assert!(
            held >= Duration::from_millis(350) && held <= Duration::from_millis(360),
            "held {held:?}: the first anchored 350 ms after the second arrived"
        );
        anchoring.await.unwrap();
        // A sink that arrives after the origin is fixed does not hold.
        let third = SyncHandle::new(Arc::clone(&base), base.role_for(2));
        let started = tokio::time::Instant::now();
        assert_eq!(AnchorGate::default().settle(&third, 0).await, Anchor::Ready);
        assert_eq!(started.elapsed(), Duration::ZERO);
    }

    /// A pause is not a reserve filling: time spent paused is not counted.
    #[tokio::test(start_paused = true)]
    async fn time_paused_does_not_count_towards_the_playout_delay() {
        let base = delayed(Some(0), Duration::from_millis(500));
        base.set_paused(true);
        let unpause = Arc::clone(&base);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(2)).await;
            unpause.set_paused(false);
        });
        let sync = SyncHandle::new(base, SyncRole::Master);
        let started = tokio::time::Instant::now();
        assert_eq!(AnchorGate::default().settle(&sync, 0).await, Anchor::Yours);
        let held = started.elapsed();
        assert!(
            held >= Duration::from_millis(2_500) && held < Duration::from_millis(2_550),
            "held {held:?}"
        );
    }

    /// A flushing seek during the hold supersedes the buffer, and the gate
    /// has answered for nothing: the next buffer holds again.
    #[tokio::test(start_paused = true)]
    async fn a_seek_during_the_hold_supersedes_the_buffer() {
        let base = delayed(Some(0), Duration::from_millis(500));
        let seek = Arc::clone(&base);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            seek.note_flush(16);
        });
        let sync = SyncHandle::new(base, SyncRole::Master);
        let mut gate = AnchorGate::default();
        assert_eq!(gate.settle(&sync, 0).await, Anchor::Superseded);
        gate.open(16);
        let started = tokio::time::Instant::now();
        assert_eq!(gate.settle(&sync, 16).await, Anchor::Yours);
        assert_eq!(started.elapsed(), Duration::from_millis(500));
    }

    /// A buffer that reaches the master after a seek was dispatched and
    /// before its flush has opened the next generation is pre-seek data, or
    /// the stream going on after a declined seek. It is not held: the
    /// delay is the next generation's.
    #[tokio::test(start_paused = true)]
    async fn a_buffer_handled_while_a_seek_is_in_flight_is_not_held() {
        let base = delayed(Some(0), Duration::from_millis(500));
        let sync = SyncHandle::new(Arc::clone(&base), SyncRole::Master);
        let mut gate = AnchorGate::default();
        // The hold of the first generation, superseded by a seek.
        let seek = Arc::clone(&base);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            seek.note_flush(16);
        });
        assert_eq!(gate.settle(&sync, 0).await, Anchor::Superseded);
        // The next buffer was queued before the flush: answered at once.
        let started = tokio::time::Instant::now();
        assert_eq!(gate.settle(&sync, 16).await, Anchor::Yours);
        assert_eq!(started.elapsed(), Duration::ZERO);
        // The flush arrives: the generation it opens holds the delay.
        gate.open(16);
        let started = tokio::time::Instant::now();
        assert_eq!(gate.settle(&sync, 16).await, Anchor::Yours);
        assert_eq!(started.elapsed(), Duration::from_millis(500));
    }

    /// A slave whose buffer arrives while a seek is in flight waits only its
    /// own grace: the master does not hold the delay then.
    #[tokio::test]
    async fn a_slave_does_not_wait_out_the_delay_while_a_seek_is_in_flight() {
        let base = delayed(Some(0), Duration::from_millis(500));
        base.note_flush(16);
        let slave = SyncHandle::new(base, SyncRole::Slave);
        let mut gate = AnchorGate::with_grace(Duration::from_millis(50));
        let started = std::time::Instant::now();
        assert_eq!(gate.settle(&slave, 16).await, Anchor::Yours);
        let waited = started.elapsed();
        assert!(
            waited < Duration::from_millis(300),
            "waited {waited:?}, the grace and the delay"
        );
    }

    /// A slave waits for the master for its grace plus the delay, since the
    /// master holds the delay before it anchors.
    #[tokio::test]
    async fn a_slave_waits_the_playout_delay_longer_for_the_master() {
        let base = delayed(Some(0), Duration::from_millis(150));
        let master = SyncHandle::new(Arc::clone(&base), SyncRole::Master);
        let slave = SyncHandle::new(base, SyncRole::Slave);
        let anchoring = tokio::spawn(async move {
            let mut gate = AnchorGate::default();
            assert_eq!(gate.settle(&master, 0).await, Anchor::Yours);
            master.anchor(gate.generation(), t(1), ClockTime::ZERO);
        });
        // A grace shorter than the delay: without the delay added the slave
        // would give up on the master and anchor itself.
        let mut gate = AnchorGate::with_grace(Duration::from_millis(50));
        assert_eq!(gate.settle(&slave, 0).await, Anchor::Ready);
        anchoring.await.unwrap();
    }

    /// A pause during the master's hold does not run out a slave's wait for
    /// it: neither counts time paused. Here the slave's grace and the delay
    /// make 550 ms, the hold is 500 ms of play around a two-second pause, and
    /// the slave plays from the master's origin rather than its own.
    #[tokio::test(start_paused = true)]
    async fn a_pause_during_the_hold_does_not_make_a_slave_anchor_itself() {
        let base = delayed(Some(0), Duration::from_millis(500));
        let master = SyncHandle::new(Arc::clone(&base), SyncRole::Master);
        let slave = SyncHandle::new(Arc::clone(&base), SyncRole::Slave);
        let anchoring = tokio::spawn(async move {
            let mut gate = AnchorGate::default();
            assert_eq!(gate.settle(&master, 0).await, Anchor::Yours);
            master.anchor(gate.generation(), t(1), ClockTime::ZERO);
        });
        let pause = Arc::clone(&base);
        let pausing = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            pause.set_paused(true);
            tokio::time::sleep(Duration::from_secs(2)).await;
            pause.set_paused(false);
        });
        let started = tokio::time::Instant::now();
        let mut gate = AnchorGate::with_grace(Duration::from_millis(50));
        assert_eq!(
            gate.settle(&slave, 0).await,
            Anchor::Ready,
            "the slave waited for the master's origin"
        );
        let waited = started.elapsed();
        assert!(
            waited >= Duration::from_millis(2_500),
            "the slave stopped waiting at {waited:?}"
        );
        anchoring.await.unwrap();
        pausing.await.unwrap();
    }

    /// A handle on `base` as a sink that is not the clock master sees it.
    fn slave_of(base: &Arc<SyncBase>) -> SyncHandle {
        SyncHandle::new(Arc::clone(base), SyncRole::Slave)
    }

    /// While paused after a seek, a sink of pictures waits for nobody, with
    /// a master in the graph or none, and whether the pause was there when
    /// the picture came or landed in its wait (#950).
    #[tokio::test(start_paused = true)]
    async fn a_picture_does_not_wait_for_the_master_while_paused() {
        for master in [Some(0), None] {
            for paused_after in [0, 50] {
                let base = delayed(master, Duration::ZERO);
                base.note_flush(16);
                let pause = Arc::clone(&base);
                let pausing = tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(paused_after)).await;
                    pause.set_paused(true);
                });
                if paused_after == 0 {
                    pausing.await.unwrap();
                }
                let sync = SyncHandle::new(Arc::clone(&base), base.role_for(1));
                let mut gate = AnchorGate::for_pictures();
                gate.open(16);
                let started = tokio::time::Instant::now();
                assert_eq!(gate.settle(&sync, 16).await, Anchor::Yours);
                assert!(started.elapsed() <= Duration::from_millis(60));
            }
        }
    }

    /// The origin a picture fixed while paused is the master's to replace,
    /// once, when the sound starts.
    #[tokio::test(start_paused = true)]
    async fn the_master_replaces_the_origin_of_a_picture_shown_while_paused() {
        let base = delayed(Some(0), Duration::ZERO);
        base.note_flush(16);
        base.set_paused(true);
        let slave = slave_of(&base);
        let mut pictures = AnchorGate::for_pictures();
        pictures.open(16);
        assert_eq!(pictures.settle(&slave, 16).await, Anchor::Yours);
        assert!(slave.anchor(16, t(5), ClockTime::ZERO));

        base.set_paused(false);
        let master = SyncHandle::new(Arc::clone(&base), SyncRole::Master);
        let mut sound = AnchorGate::default();
        sound.open(16);
        assert_eq!(sound.settle(&master, 16).await, Anchor::Yours);
        assert!(master.anchor(16, t(6), ClockTime::ZERO));
        assert_eq!(base.running_time(t(7)), t(1));
        assert!(!slave.anchor(16, t(9), ClockTime::ZERO));
        assert_eq!(pictures.settle(&slave, 16).await, Anchor::Ready);
    }

    /// With a playout delay the picture goes up, and the delay is still to
    /// be held by the buffer that starts playback, also when the pause
    /// landed in the hold.
    #[tokio::test(start_paused = true)]
    async fn a_picture_shown_while_paused_leaves_the_playout_delay_to_be_held() {
        let delay = Duration::from_millis(500);
        for paused_after in [0, 50] {
            let base = delayed(None, delay);
            base.note_flush(16);
            let pause = Arc::clone(&base);
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(paused_after)).await;
                pause.set_paused(true);
            });
            tokio::time::sleep(Duration::from_millis(1)).await;
            let sync = SyncHandle::new(Arc::clone(&base), base.role_for(0));
            let mut gate = AnchorGate::for_pictures();
            gate.open(16);
            let settled = tokio::time::timeout(delay, gate.settle(&sync, 16)).await;
            assert_eq!(settled.expect("shown while paused"), Anchor::Ready);
            assert!(!base.is_anchored(16));

            base.set_paused(false);
            let started = tokio::time::Instant::now();
            assert_eq!(gate.settle(&sync, 16).await, Anchor::Yours);
            assert_eq!(started.elapsed(), delay);
        }
    }

    /// One picture goes up while paused, whatever pauses follow in the hold:
    /// the one behind it waits, or it would be shown against the origin of
    /// the place before and dropped as late.
    #[tokio::test(start_paused = true)]
    async fn a_second_pause_in_the_playout_delay_shows_nothing_more() {
        let delay = Duration::from_millis(500);
        for master in [None, Some(0)] {
            let base = delayed(master, delay);
            base.note_flush(16);
            base.set_paused(true);
            let sync = SyncHandle::new(Arc::clone(&base), base.role_for(1));
            let mut gate = AnchorGate::for_pictures();
            gate.open(16);
            assert_eq!(gate.settle(&sync, 16).await, Anchor::Ready);

            base.set_paused(false);
            let pause = Arc::clone(&base);
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(50)).await;
                pause.set_paused(true);
                tokio::time::sleep(Duration::from_secs(60)).await;
                pause.set_paused(false);
            });
            let started = tokio::time::Instant::now();
            assert_eq!(gate.settle(&sync, 16).await, Anchor::Yours);
            assert!(started.elapsed() > Duration::from_secs(60), "{master:?}");
        }
    }

    /// Two that do wait while paused: a gate of a sink that shows nothing,
    /// and one of pictures before any seek asked for one.
    #[tokio::test(start_paused = true)]
    async fn a_pause_without_a_seek_or_a_picture_is_waited_out() {
        for (mut gate, generation) in [
            (AnchorGate::default(), 16),
            (AnchorGate::for_pictures(), INITIAL_GENERATION),
        ] {
            let base = delayed(Some(0), Duration::ZERO);
            base.note_flush(generation);
            base.set_paused(true);
            gate.open(generation);
            let sync = slave_of(&base);
            let wait = tokio::time::timeout(t(60).into(), gate.settle(&sync, generation));
            assert!(wait.await.is_err(), "{gate:?}");
        }
    }

    /// Which seeks abandon a buffer already in hand.
    #[test]
    fn a_seek_supersedes_a_wait_it_came_after_or_any_wait_while_paused() {
        let base = delayed(None, Duration::ZERO);
        let sync = slave_of(&base);
        let mut gate = AnchorGate::for_pictures();
        assert!(!gate.superseded(&sync, 0));
        base.note_flush(16);
        assert!(gate.superseded(&sync, 0), "dispatched since");
        assert!(!gate.superseded(&sync, 16), "the clock runs");
        base.set_paused(true);
        let mut opened = AnchorGate::for_pictures();
        opened.open(16);
        assert!(!opened.superseded(&sync, 16), "its flush has come");
        assert!(gate.superseded(&sync, 16), "its flush is still to come");

        // Resumed, and the source answers: the next old picture goes too,
        // although one was given up for this seek while paused.
        base.set_paused(false);
        assert!(!gate.superseded(&sync, 16), "nobody has answered");
        base.note_flushed(16);
        assert!(!opened.superseded(&sync, 16), "its flush has come");
        assert!(gate.superseded(&sync, 16), "its flush is on its way");
        assert!(!gate.superseded(&sync, 16), "one for each answer");
        base.note_flushed(16);
        assert!(!opened.superseded(&sync, 16), "its flush has come");
        assert!(
            gate.superseded(&sync, 16),
            "another source's may be its own"
        );
        assert!(!gate.superseded(&sync, 16));
        gate.open(16);
        assert!(!gate.superseded(&sync, 16));

        // Taken after the dispatch: kept until the answer.
        base.note_flush(32);
        assert!(!gate.superseded(&sync, 32));
        base.note_flushed(32);
        assert!(gate.superseded(&sync, 32));
    }

    /// The same while a slave waits for the master to fix the origin: a gate
    /// of pictures gives its buffer up when the source answers, not at the
    /// end of the grace.
    #[tokio::test(start_paused = true)]
    async fn a_wait_for_the_master_ends_when_the_source_answers() {
        let base = delayed(Some(0), Duration::ZERO);
        let sync = slave_of(&base);
        let mut gate = AnchorGate {
            pictures: true,
            ..AnchorGate::with_grace(Duration::from_secs(60))
        };
        base.note_flush(16);
        let answer = Arc::clone(&base);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            answer.note_flushed(16);
        });
        let started = tokio::time::Instant::now();
        assert_eq!(gate.settle(&sync, 16).await, Anchor::Superseded);
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    /// A seek whose flush never comes, refused or gone another way, costs
    /// one buffer. The epoch stays ahead of the gate for good, and every
    /// later pause used to cost one more.
    #[test]
    fn a_seek_that_brings_no_flush_costs_one_buffer() {
        let base = delayed(None, Duration::ZERO);
        let sync = slave_of(&base);
        let mut gate = AnchorGate::for_pictures();
        base.note_flush(16);
        let mut given_up = 0;
        for _pause in 0..3 {
            base.set_paused(true);
            given_up += usize::from(gate.superseded(&sync, 16));
            base.set_paused(false);
            given_up += usize::from(gate.superseded(&sync, 16));
        }
        assert_eq!(given_up, 1);

        // Dispatched while paused, with a buffer in hand: the same one.
        base.set_paused(true);
        base.note_flush(32);
        assert!(gate.superseded(&sync, 16));
        assert!(!gate.superseded(&sync, 32));
    }

    #[test]
    fn an_unanchored_base_reports_what_it_was_built_with() {
        let base = SyncBase::new(ClockTime::ZERO, Some(0));
        assert_eq!(base.base_time(), ClockTime::ZERO);
        assert_eq!(base.running_time(t(5)), t(5));
        assert!(!base.is_anchored(INITIAL_GENERATION));
    }

    #[test]
    fn a_none_base_makes_every_running_time_none() {
        let base = SyncBase::default();
        assert_eq!(base.running_time(t(5)), ClockTime::NONE);
    }

    #[test]
    fn anchoring_maps_the_given_running_time_onto_the_given_clock_reading() {
        let base = SyncBase::new(ClockTime::ZERO, Some(0));
        // The first post-seek sample, whose running time is 0, is committed
        // when the clock reads 12 s.
        assert!(base.anchor(16, t(12), ClockTime::ZERO, SyncRole::Master));
        assert_eq!(base.running_time(t(12)), ClockTime::ZERO);
        assert_eq!(base.running_time(t(14)), t(2));
        assert!(base.is_anchored(16));
    }

    #[test]
    fn a_newer_generation_replaces_an_older_one() {
        let base = SyncBase::new(ClockTime::ZERO, Some(0));
        assert!(base.anchor(16, t(12), ClockTime::ZERO, SyncRole::Master));
        assert!(base.anchor(32, t(20), ClockTime::ZERO, SyncRole::Master));
        assert_eq!(base.running_time(t(20)), ClockTime::ZERO);
    }

    #[test]
    fn an_older_generation_never_overwrites_a_newer_one() {
        // Overlapping seeks: the slow branch's anchor for seek N lands after
        // seek N+1 already re-anchored. It must be ignored.
        let base = SyncBase::new(ClockTime::ZERO, Some(0));
        assert!(base.anchor(32, t(20), ClockTime::ZERO, SyncRole::Master));
        assert!(!base.anchor(16, t(12), ClockTime::ZERO, SyncRole::Master));
        assert_eq!(base.running_time(t(20)), ClockTime::ZERO);
    }

    #[test]
    fn the_master_overrides_a_non_master_once_per_generation() {
        let base = SyncBase::new(ClockTime::ZERO, Some(0));
        // Video got there first.
        assert!(base.anchor(16, t(12), ClockTime::ZERO, SyncRole::Slave));
        assert_eq!(base.running_time(t(12)), ClockTime::ZERO);
        // Audio — the clock owner — corrects it.
        assert!(base.anchor(16, t(11), ClockTime::ZERO, SyncRole::Master));
        assert_eq!(base.running_time(t(11)), ClockTime::ZERO);
        // And is not itself overridable within the generation.
        assert!(!base.anchor(16, t(13), ClockTime::ZERO, SyncRole::Master));
        assert!(!base.anchor(16, t(13), ClockTime::ZERO, SyncRole::Slave));
        assert_eq!(base.running_time(t(11)), ClockTime::ZERO);
    }

    #[test]
    fn a_non_master_cannot_replace_a_non_master_within_a_generation() {
        let base = SyncBase::new(ClockTime::ZERO, Some(0));
        assert!(base.anchor(0, t(1), ClockTime::ZERO, SyncRole::Slave));
        assert!(!base.anchor(0, t(2), ClockTime::ZERO, SyncRole::Slave));
        assert_eq!(base.base_time(), t(1));
    }

    #[test]
    fn an_unmappable_anchor_is_refused_rather_than_stored() {
        let base = SyncBase::new(ClockTime::ZERO, Some(0));
        assert!(!base.anchor(0, ClockTime::NONE, ClockTime::ZERO, SyncRole::Master));
        assert!(!base.anchor(0, t(1), ClockTime::NONE, SyncRole::Master));
        assert!(!base.is_anchored(0));
        assert_eq!(base.base_time(), ClockTime::ZERO);
    }

    #[test]
    fn a_running_time_above_the_clock_reading_saturates_instead_of_wrapping() {
        // A sink anchoring a segment whose running time already exceeds the
        // clock (a stream starting mid-timeline against a fresh clock).
        let base = SyncBase::new(ClockTime::ZERO, Some(0));
        assert!(base.anchor(0, t(1), t(5), SyncRole::Master));
        assert_eq!(base.base_time(), ClockTime::ZERO);
    }

    #[test]
    fn is_anchored_answers_for_older_generations_too() {
        let base = SyncBase::new(ClockTime::ZERO, Some(0));
        assert!(base.anchor(48, t(1), ClockTime::ZERO, SyncRole::Master));
        assert!(base.is_anchored(16));
        assert!(base.is_anchored(48));
        assert!(!base.is_anchored(64));
        assert_eq!(base.anchored_generation(), Some(48));
    }
}

#[cfg(test)]
mod pacing_tests {
    use super::*;

    const LATE: Duration = Duration::from_millis(40);

    #[test]
    fn a_buffer_due_later_waits_exactly_that_long() {
        let pace = schedule(
            ClockTime::from_millis(100),
            ClockTime::from_millis(60),
            LATE,
        );
        assert_eq!(pace, Pace::Wait(Duration::from_millis(40)));
    }

    #[test]
    fn a_buffer_within_the_lateness_budget_is_presented() {
        assert_eq!(
            schedule(ClockTime::from_millis(60), ClockTime::from_millis(90), LATE),
            Pace::Present
        );
    }

    #[test]
    fn a_buffer_past_the_lateness_budget_is_dropped() {
        assert_eq!(
            schedule(
                ClockTime::from_millis(60),
                ClockTime::from_millis(200),
                LATE
            ),
            Pace::DropLate {
                late_ns: 140_000_000
            }
        );
    }

    #[test]
    fn an_absurd_wait_presents_instead_of_parking_the_sink() {
        assert_eq!(
            schedule(ClockTime::from_secs(3600), ClockTime::ZERO, LATE),
            Pace::Present
        );
    }

    #[test]
    fn an_unmappable_time_presents_rather_than_guessing() {
        assert_eq!(
            schedule(ClockTime::NONE, ClockTime::ZERO, LATE),
            Pace::Present
        );
        assert_eq!(
            schedule(ClockTime::ZERO, ClockTime::NONE, LATE),
            Pace::Present
        );
    }
}

#[cfg(test)]
mod clip_tests {
    use super::*;
    use crate::event::SegmentEvent;

    const RATE: u32 = 48_000;

    /// 480 frames = 10 ms at 48 kHz.
    fn ms(n: u64) -> ClockTime {
        ClockTime::from_millis(n)
    }

    #[test]
    fn a_buffer_wholly_inside_the_segment_is_untouched() {
        let seg = SegmentEvent::new_time(ms(1_000), None);
        assert_eq!(clip_to_segment(&seg, ms(1_000), 480, RATE), (0, 480));
        assert_eq!(clip_to_segment(&seg, ms(5_000), 480, RATE), (0, 480));
    }

    #[test]
    fn a_buffer_wholly_below_the_segment_is_dropped() {
        let seg = SegmentEvent::new_time(ms(1_000), None);
        // Ends exactly at the boundary: nothing of it is in segment.
        assert_eq!(clip_to_segment(&seg, ms(990), 480, RATE), (480, 0));
        assert_eq!(clip_to_segment(&seg, ms(500), 480, RATE), (480, 0));
    }

    #[test]
    fn a_straddling_buffer_is_trimmed_sample_accurately() {
        // MP4 seeks every non-reference track with SeekSnap::Before, so the
        // first post-seek audio buffer routinely starts below the segment.
        let seg = SegmentEvent::new_time(ms(1_000), None);
        // Starts 5 ms early: 240 frames of pre-roll, 240 kept.
        assert_eq!(clip_to_segment(&seg, ms(995), 480, RATE), (240, 240));
    }

    #[test]
    fn a_frame_straddling_the_boundary_is_dropped_not_played_early() {
        // 1 ns before the start: the first frame is partly out of segment,
        // so the ceiling drops it rather than playing it a hair early.
        let seg = SegmentEvent::new_time(ms(1_000), None);
        let pts = ClockTime::from_nanos(ms(1_000).nanos() - 1);
        assert_eq!(clip_to_segment(&seg, pts, 480, RATE), (1, 479));
    }

    #[test]
    fn a_segment_stop_ends_playback_inside_the_buffer() {
        // A seek with a stop (#165) really ends there.
        let seg = SegmentEvent::new_time(ms(1_000), Some(ms(1_005)));
        assert_eq!(clip_to_segment(&seg, ms(1_000), 480, RATE), (0, 240));
        // Entirely past the stop.
        assert_eq!(clip_to_segment(&seg, ms(1_005), 480, RATE), (0, 0));
    }

    #[test]
    fn head_and_tail_trims_compose() {
        let seg = SegmentEvent::new_time(ms(1_000), Some(ms(1_005)));
        // Starts 5 ms early and runs 5 ms past the stop: only the middle
        // 5 ms survives.
        assert_eq!(clip_to_segment(&seg, ms(995), 720, RATE), (240, 240));
    }

    #[test]
    fn an_unmappable_or_reverse_segment_clips_nothing() {
        let seg = SegmentEvent::new_time(ms(1_000), None);
        assert_eq!(clip_to_segment(&seg, ClockTime::NONE, 480, RATE), (0, 480));
        // Reverse: a PTS below start is the walk's own termination, the same
        // rule AutoVideoSink::clips_out_of_segment follows.
        let rev = SegmentEvent::new_time(ms(0), Some(ms(2_000))).with_rate(-1.0);
        assert_eq!(clip_to_segment(&rev, ms(500), 480, RATE), (0, 480));
    }

    #[test]
    fn frames_convert_to_nanos_without_dividing_by_zero() {
        assert_eq!(frames_to_nanos(48_000, RATE), 1_000_000_000);
        assert_eq!(frames_to_nanos(4_096, RATE), 85_333_333);
        assert_eq!(frames_to_nanos(0, RATE), 0);
        // A zero rate cannot happen (the device configured one), but it must
        // clamp rather than divide by zero.
        assert_eq!(frames_to_nanos(1, 0), 1_000_000_000);
    }
}

#[cfg(test)]
mod realign_tests {
    use super::*;

    const RATE: u32 = 48_000;
    const TOL: Duration = Duration::from_millis(2);
    const MAX: Duration = Duration::from_secs(1);

    fn ms(n: u64) -> ClockTime {
        ClockTime::from_millis(n)
    }

    #[test]
    fn a_contiguous_stream_is_left_alone() {
        assert_eq!(realign(ms(500), ms(500), RATE, TOL, MAX), Realign::None);
        // Inside the tolerance: rounding, not a discontinuity.
        assert_eq!(realign(ms(501), ms(500), RATE, TOL, MAX), Realign::None);
        assert_eq!(realign(ms(499), ms(500), RATE, TOL, MAX), Realign::None);
    }

    #[test]
    fn a_gap_is_filled_with_silence() {
        // 20 ms missing at 48 kHz = 960 frames.
        assert_eq!(
            realign(ms(520), ms(500), RATE, TOL, MAX),
            Realign::Silence(960)
        );
    }

    #[test]
    fn an_overlap_is_trimmed_off_the_head() {
        assert_eq!(
            realign(ms(480), ms(500), RATE, TOL, MAX),
            Realign::Trim(960)
        );
    }

    #[test]
    fn an_absurd_discontinuity_restarts_rather_than_writing_a_minute_of_silence() {
        assert_eq!(
            realign(ms(90_000), ms(500), RATE, TOL, MAX),
            Realign::Restart
        );
        assert_eq!(realign(ms(0), ms(90_000), RATE, TOL, MAX), Realign::Restart);
    }

    #[test]
    fn filling_a_gap_places_the_payload_where_it_claims_to_be() {
        // The bug this pins: advancing the cursor by the payload alone after
        // writing silence leaves it short by the gap, so the drift the fill
        // removed comes straight back.
        let r = realign(ms(520), ms(500), RATE, TOL, MAX);
        assert_eq!(r, Realign::Silence(960));
        assert_eq!(r.placed_at(ms(520), ms(500)), ms(520));
    }

    #[test]
    fn a_trim_places_the_remainder_at_the_cursor() {
        let r = realign(ms(480), ms(500), RATE, TOL, MAX);
        assert_eq!(r.placed_at(ms(480), ms(500)), ms(500));
    }

    #[test]
    fn an_untouched_buffer_absorbs_its_sub_tolerance_offset() {
        // Accumulating from the cursor, not from the buffer, is what keeps a
        // steady 1 ms of jitter from adding up into a real offset.
        let r = realign(ms(501), ms(500), RATE, TOL, MAX);
        assert_eq!(r, Realign::None);
        assert_eq!(r.placed_at(ms(501), ms(500)), ms(500));
    }

    #[test]
    fn a_restart_places_the_payload_at_its_own_time() {
        let r = realign(ms(90_000), ms(500), RATE, TOL, MAX);
        assert_eq!(r.placed_at(ms(90_000), ms(500)), ms(90_000));
        // And a cursor that was never set starts from the buffer.
        assert_eq!(Realign::None.placed_at(ms(42), ClockTime::NONE), ms(42));
    }

    #[test]
    fn an_unmappable_time_is_left_alone() {
        assert_eq!(
            realign(ClockTime::NONE, ms(500), RATE, TOL, MAX),
            Realign::None
        );
        assert_eq!(
            realign(ms(500), ClockTime::NONE, RATE, TOL, MAX),
            Realign::None
        );
    }
}

#[cfg(test)]
mod stall_tests {
    use super::*;
    use std::time::Instant;

    // No test here sleeps. They used to — 25 ms naps against a 30 ms limit —
    // which made "the clock has been still for less than the limit" a claim
    // about the CI runner's scheduler: with two thousand tests running beside
    // it a 25 ms sleep took over 30, and
    // `the_clock_moving_again_resets_the_count` failed on a change that had
    // not touched this file. `stalled_at` takes the instant, so each test
    // says how long the clock stood still and is right every time.
    const LIMIT: Duration = Duration::from_millis(30);

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn a_moving_clock_never_stalls() {
        let mut watch = StallWatch::new(LIMIT);
        let start = Instant::now();
        // A reading every 10 ms for a second: far past the limit in total,
        // never still for more than one step.
        for step in 0..100u64 {
            let at = start + ms(step * 10);
            assert!(!watch.stalled_at(ClockTime::from_millis(step), false, at));
        }
    }

    #[test]
    fn a_motionless_clock_stalls_after_the_limit() {
        let mut watch = StallWatch::new(LIMIT);
        let start = Instant::now();
        let frozen = ClockTime::from_millis(500);
        assert!(!watch.stalled_at(frozen, false, start), "not immediately");
        assert!(
            !watch.stalled_at(frozen, false, start + ms(29)),
            "not before it"
        );
        assert!(
            watch.stalled_at(frozen, false, start + ms(30)),
            "at the limit"
        );
        assert!(watch.stalled_at(frozen, false, start + ms(45)));
    }

    #[test]
    fn a_paused_pipeline_never_stalls() {
        // Stalling is exactly what a pause is for.
        let mut watch = StallWatch::new(LIMIT);
        let start = Instant::now();
        let frozen = ClockTime::from_millis(500);
        for step in 0..5u64 {
            assert!(!watch.stalled_at(frozen, true, start + ms(step * 20)));
        }
        // And resuming the *watch* after a pause starts the count afresh: a
        // hundred milliseconds of pause are not a hundred milliseconds stalled.
        let resumed = start + ms(100);
        assert!(!watch.stalled_at(frozen, false, resumed));
        assert!(!watch.stalled_at(frozen, false, resumed + ms(29)));
        assert!(
            watch.stalled_at(frozen, false, resumed + ms(45)),
            "…and then counts normally"
        );
    }

    #[test]
    fn the_clock_moving_again_resets_the_count() {
        let mut watch = StallWatch::new(LIMIT);
        let start = Instant::now();
        assert!(!watch.stalled_at(ClockTime::from_millis(500), false, start));
        assert!(
            !watch.stalled_at(ClockTime::from_millis(510), false, start + ms(25)),
            "it moved"
        );
        // 50 ms since the first reading — past the limit — but 25 ms since
        // the clock last moved.
        assert!(
            !watch.stalled_at(ClockTime::from_millis(510), false, start + ms(50)),
            "the count restarted at the move"
        );
        assert!(watch.stalled_at(ClockTime::from_millis(510), false, start + ms(55)));
    }

    /// The real-clock entry point still works: one sleep, with a limit so far
    /// below it that no scheduler can make the answer wrong.
    #[test]
    fn the_wall_clock_form_agrees() {
        let mut watch = StallWatch::new(Duration::from_millis(5));
        let frozen = ClockTime::from_millis(500);
        assert!(!watch.stalled(frozen, false));
        std::thread::sleep(Duration::from_millis(50));
        assert!(watch.stalled(frozen, false));
    }
}

#[cfg(test)]
mod rate_tests {
    use super::{
        ClockTime, Duration, Realign, frames_at_rate, frames_to_nanos, media_frames_at_rate,
        realign,
    };

    /// The arithmetic behind #280, on its own: a sink that plays at the
    /// hardware rate keeps the *clock* honest by writing this many frames.
    ///
    /// Tested here rather than against `AlsaSink` because that sink needs a
    /// sound card, and this is the part that has to be right — assert the
    /// clock arithmetic, not the audio.
    #[test]
    fn a_buffer_occupies_its_media_length_divided_by_the_rate() {
        const RATE: u32 = 48_000;

        // 1024 frames at 48 kHz is 21.33 ms of media. At 2x it occupies half
        // that of running time; at 0.5x, twice.
        assert_eq!(frames_at_rate(1024, 1.0), 1024);
        assert_eq!(frames_at_rate(1024, 2.0), 512);
        assert_eq!(frames_at_rate(1024, 0.5), 2048);
        // Direction does not change how much time passes.
        assert_eq!(frames_at_rate(1024, -2.0), 512);

        // Which is the point: one second of media at 2x must advance the
        // clock by half a second, so a video branch mapping the same second
        // into half a second of running time stays locked to it.
        let media = frames_to_nanos(RATE as u64, RATE);
        let running = frames_to_nanos(frames_at_rate(RATE as usize, 2.0) as u64, RATE);
        assert_eq!(media, 1_000_000_000);
        assert_eq!(running, 500_000_000);

        // A rate this sink should never see leaves the buffer alone rather
        // than dividing by nothing.
        assert_eq!(frames_at_rate(1024, 0.0), 1024);
        assert_eq!(frames_at_rate(1024, f64::NAN), 1024);
        assert_eq!(frames_at_rate(1024, f64::INFINITY), 1024);

        // Fast enough that a buffer rounds away entirely: the caller writes
        // nothing and leaves the cursor where it was.
        assert_eq!(frames_at_rate(1, 4.0), 0);
    }

    #[test]
    fn media_frames_undo_running_frames() {
        assert_eq!(media_frames_at_rate(512, 2.0), 1024);
        assert_eq!(media_frames_at_rate(2048, 0.5), 1024);
        assert_eq!(media_frames_at_rate(512, -2.0), 1024);
        assert_eq!(media_frames_at_rate(1024, 1.0), 1024);
        assert_eq!(media_frames_at_rate(1024, 0.0), 1024);
        assert_eq!(media_frames_at_rate(1024, f64::NAN), 1024);
        assert_eq!(media_frames_at_rate(frames_at_rate(4800, 2.0), 2.0), 4800);
    }

    /// What a sink does with a `Trim` at 2x, step by step, as `AlsaSink` and
    /// `PipeWireSink` do it: the overlap is running time, the buffer is media,
    /// and the cursor must end where the buffer ends.
    #[test]
    fn a_trim_at_a_rate_leaves_the_cursor_where_the_buffer_ends() {
        const RATE: u32 = 48_000;
        let ms = |v: u64| ClockTime::from_nanos(v * 1_000_000);
        let rate = 2.0;
        // 4800 frames of media at 2x occupy 50 ms of running time. The buffer
        // starts at 990 ms and the cursor is at 1000 ms: 10 ms overlap.
        let (rt, expected, media) = (ms(990), ms(1000), 4800usize);
        let end = rt.nanos() + frames_to_nanos(frames_at_rate(media, rate) as u64, RATE);

        let action = realign(
            rt,
            expected,
            RATE,
            Duration::from_millis(1),
            Duration::from_secs(1),
        );
        let Realign::Trim(overlap) = action else {
            panic!("expected a trim, got {action:?}");
        };
        assert_eq!(overlap, 480, "10 ms of running time");
        let cut = media_frames_at_rate(overlap, rate);
        assert_eq!(cut, 960, "10 ms of running time is 20 ms of media at 2x");

        let placed = frames_at_rate(media - cut, rate);
        let next = action.placed_at(rt, expected).nanos() + frames_to_nanos(placed as u64, RATE);
        assert_eq!(next, end, "the cursor ends where the buffer does");
    }
}
