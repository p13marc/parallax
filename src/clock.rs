//! Clock and time types for pipeline synchronization.
//!
//! This module provides:
//! - [`ClockTime`]: A nanosecond timestamp type (8 bytes, Copy)
//! - [`Clock`]: Trait for time sources
//! - [`SystemClock`]: Monotonic system clock
//! - [`PipelineClock`]: Pipeline timing context with base time

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub use parallax_core::clock::ClockTime;

// ============================================================================
// Clock Capabilities
// ============================================================================

/// Capabilities and characteristics of a clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct ClockFlags(u32);

impl ClockFlags {
    /// No flags set.
    pub const NONE: Self = Self(0);
    /// Clock can be used as pipeline master (provides timing reference).
    pub const CAN_BE_MASTER: Self = Self(1 << 0);
    /// Clock can slave to another clock (adjust its rate).
    pub const CAN_SET_MASTER: Self = Self(1 << 1);
    /// Clock provides hardware timestamps (more accurate than software).
    pub const HARDWARE: Self = Self(1 << 2);
    /// Clock is from a network source (PTP, NTP).
    pub const NETWORK: Self = Self(1 << 3);
    /// Clock is real-time (audio device, maintains constant rate).
    pub const REALTIME: Self = Self(1 << 4);

    /// Check if a flag is set.
    #[inline]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) != 0
    }

    /// Set a flag.
    #[inline]
    pub const fn insert(self, flag: Self) -> Self {
        Self(self.0 | flag.0)
    }

    /// Clear a flag.
    #[inline]
    pub const fn remove(self, flag: Self) -> Self {
        Self(self.0 & !flag.0)
    }

    /// Combine flags using bitwise OR.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl std::ops::BitOr for ClockFlags {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for ClockFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl std::ops::BitAnd for ClockFlags {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl std::ops::BitAndAssign for ClockFlags {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

// ============================================================================
// Clock Trait
// ============================================================================

/// A clock that provides the current time.
///
/// Implementations should provide monotonic time (never goes backwards).
/// Clocks are used to synchronize media playback and capture.
///
/// # Clock Selection Priority
///
/// When multiple clocks are available, the pipeline selects one based on
/// priority (see `ClockProvider::clock_priority()`):
/// - 0-99: Software clocks (system monotonic)
/// - 100-199: Hardware clocks (audio devices)
/// - 200-299: Network clocks (NTP)
/// - 300+: Precision clocks (PTP)
pub trait Clock: Send + Sync {
    /// Get the current time.
    fn now(&self) -> ClockTime;

    /// Get clock capabilities.
    fn flags(&self) -> ClockFlags {
        ClockFlags::CAN_BE_MASTER
    }

    /// Get clock resolution in nanoseconds.
    ///
    /// Returns 0 if resolution is unknown.
    fn resolution(&self) -> u64 {
        0
    }

    /// Get a human-readable name for the clock.
    fn name(&self) -> &str {
        "unknown"
    }
}

// ============================================================================
// Clock Provider Trait
// ============================================================================

/// Elements that can provide a clock for pipeline synchronization.
///
/// Some elements (particularly audio sinks) can provide a clock that
/// represents the rate at which media is being consumed. This clock
/// can be used as the pipeline's master clock for synchronization.
///
/// # Example
///
/// The audio sinks provide an [`AudioClock`] reading what their device has
/// played, through an [`AudioClockProvider`]:
///
/// ```rust,ignore
/// let position = Arc::new(PlayedPosition::new(48_000));
/// let provider = AudioClockProvider::new(Arc::new(AudioClock::new(
///     Arc::clone(&position),
///     "my-audio-clock",
/// )));
/// // The sink publishes `position.update(frames_played, Instant::now())`
/// // as its device plays, and answers `as_clock_provider()` with `&provider`.
/// ```
pub trait ClockProvider: Send + Sync {
    /// Return a clock if this element can provide one.
    ///
    /// Returns `None` if this element cannot provide a clock.
    fn provide_clock(&self) -> Option<Arc<dyn Clock>>;

    /// Priority for clock selection (higher = preferred).
    ///
    /// Priority ranges:
    /// - 0-99: Software clocks (system monotonic) - default
    /// - 100-199: Hardware clocks (audio devices)
    /// - 200-299: Network clocks (NTP)
    /// - 300+: Precision clocks (PTP)
    fn clock_priority(&self) -> u32 {
        0
    }
}

// ============================================================================
// SystemClock
// ============================================================================

/// System monotonic clock.
///
/// Uses `std::time::Instant` for monotonic time measurement.
/// Time is relative to when the clock was created.
pub struct SystemClock {
    epoch: Instant,
    name: String,
}

impl SystemClock {
    /// Create a new system clock with the current instant as epoch.
    pub fn new() -> Self {
        Self {
            epoch: Instant::now(),
            name: "system-monotonic".to_string(),
        }
    }

    /// Create a system clock with a custom name.
    pub fn with_name(name: impl Into<String>) -> Self {
        Self {
            epoch: Instant::now(),
            name: name.into(),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    #[inline]
    fn now(&self) -> ClockTime {
        ClockTime::from_nanos(self.epoch.elapsed().as_nanos() as u64)
    }

    fn flags(&self) -> ClockFlags {
        ClockFlags::CAN_BE_MASTER
    }

    fn name(&self) -> &str {
        &self.name
    }
}

// ============================================================================
// PipelineClock
// ============================================================================

/// A clock wrapper that can freeze and resume without a gap.
///
/// Wraps the pipeline's selected clock so `PipelineHandle::pause()` can stop
/// time for **every** element at once. The wrapper is what makes runtime
/// pause possible at all: `Executor::start` hands each element the raw
/// `Arc<dyn Clock>` plus a *copied* base time, so rebasing `PipelineClock`
/// after start is invisible to them — the freeze has to live inside the
/// shared clock itself.
///
/// While paused, [`now`](Clock::now) returns the instant of the pause; on
/// resume the paused span is folded into an offset, so observers see time
/// continue exactly where it stopped — monotonic, gap-free. Sinks pacing
/// presentation against running time therefore stall naturally while paused
/// and pick up without a burst of late frames.
pub struct PausableClock {
    inner: Arc<dyn Clock>,
    /// One lock for all of it (#537): as separate atomics, a reading that
    /// fell inside a `resume` could take the frozen time with the grown
    /// offset (time from before the pause), and two resumes both folded the
    /// paused span in. `now` took a lock already, for `detached`.
    ///
    /// The inner clock is read under this lock, so its `now` must not wait,
    /// nor take a lock that is held around a reading of this clock. Every
    /// clock in the tree is atomics (`SystemClock`, the `AudioClock` the
    /// audio sinks provide).
    state: std::sync::Mutex<PauseState>,
}

#[derive(Debug, Default)]
struct PauseState {
    /// Inner-clock time at which the freeze began.
    paused_at: Option<ClockTime>,
    /// Total time spent paused so far, subtracted from the inner clock.
    offset: ClockTime,
    /// Set when the pipeline is winding down: `(wall instant, reading)` at
    /// the moment it detached. See [`detach`](PausableClock::detach).
    detached: Option<(std::time::Instant, ClockTime)>,
}

impl PausableClock {
    /// Wrap a clock. Starts running (not paused).
    pub fn new(inner: Arc<dyn Clock>) -> Self {
        Self {
            inner,
            state: std::sync::Mutex::new(PauseState::default()),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, PauseState> {
        // This module's unit tests only, compiled out of every other build:
        // a thread that asked is told the lock is held elsewhere, so a test
        // can tell a pause that waits on it from a slow one (#785).
        #[cfg(test)]
        tests::before_lock(&self.state);
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Freeze the clock at the current instant. Idempotent: a second pause
    /// keeps the first freeze point.
    ///
    /// An inner clock with no reading yet (`NONE`) has no instant to freeze
    /// at, and the pause does nothing: frozen at `NONE`, the resume folded
    /// `NONE` into the offset and the clock read `NONE` for good.
    pub fn pause(&self) {
        let mut state = self.state();
        if state.paused_at.is_none() {
            let now = self.inner.now();
            if now.is_some() {
                state.paused_at = Some(now);
            }
        }
    }

    /// Resume a frozen clock, folding the paused span into the offset so
    /// observed time continues gap-free. Idempotent.
    ///
    /// An inner clock with no reading at the resume folds nothing in: the
    /// clock goes on from the inner clock's next reading, a jump forward by
    /// the paused span rather than `NONE` for good. The inner clock is read
    /// before the pause is cleared, so a panic there leaves it paused.
    pub fn resume(&self) {
        let mut state = self.state();
        let Some(paused_at) = state.paused_at else {
            return;
        };
        let now = self.inner.now();
        state.paused_at = None;
        if now.is_some() {
            state.offset = state.offset.saturating_add(now.saturating_sub(paused_at));
        }
    }

    /// Whether the clock is currently frozen.
    pub fn is_paused(&self) -> bool {
        self.state().paused_at.is_some()
    }

    /// The pipeline is winding down: run at wall rate from here, whatever the
    /// inner clock does. Idempotent.
    ///
    /// A pipeline clock provided by a device stops when the device does.
    /// That is right during playback — it is what keeps a paced video sink
    /// honest against the audio actually being heard — and wrong during
    /// teardown, where it deadlocks: the video sink waits for a stream time
    /// the clock will never reach, its link fills, the demuxer blocks
    /// sending to it, the audio branch is starved of the data that would
    /// advance the clock, and nothing ever reaches the EOS that would
    /// release it.
    ///
    /// `AlsaSink` already does exactly this at EOS, for exactly this reason
    /// ("the stream *ending* is not a stall"); detaching generalises it to
    /// every clock and to the cooperative stop, which reaches no sink at all
    /// while a producer is blocked. `Shutdown::begin` calls it alongside the
    /// un-pause, which exists for the same reason.
    ///
    /// The reported time never goes backwards: it is the max of the detached
    /// wall-rate reading and whatever the inner clock still reports, so a
    /// device that keeps playing out its buffer still wins.
    pub fn detach(&self) {
        let mut state = self.state();
        if state.detached.is_none() {
            let now = self.reading(&state);
            state.detached = Some((std::time::Instant::now(), now));
        }
    }

    /// The time `state` says it is. The inner clock is read under the
    /// lock: read before it, a `resume` in between would subtract a paused
    /// span longer than the time it read had seen.
    fn reading(&self, state: &PauseState) -> ClockTime {
        let raw = state.paused_at.unwrap_or_else(|| self.inner.now());
        let reading = raw.saturating_sub(state.offset);
        match state.detached {
            Some((at, base)) => reading
                .max(base.saturating_add(ClockTime::from_nanos(at.elapsed().as_nanos() as u64))),
            None => reading,
        }
    }
}

impl Clock for PausableClock {
    fn now(&self) -> ClockTime {
        self.reading(&self.state())
    }

    fn flags(&self) -> ClockFlags {
        self.inner.flags()
    }

    fn resolution(&self) -> u64 {
        self.inner.resolution()
    }

    fn name(&self) -> &str {
        self.inner.name()
    }
}

/// Pipeline timing context.
///
/// Manages pipeline time with a base time (when the pipeline started).
/// Provides running time calculation and synchronization helpers.
///
/// # Running Time vs Clock Time
///
/// - **Clock time**: Absolute time from the clock
/// - **Base time**: Clock time when the pipeline started
/// - **Running time**: Clock time - Base time (time since pipeline start)
///
/// # Example
///
/// ```rust
/// use parallax::clock::{PipelineClock, ClockTime};
///
/// let clock = PipelineClock::system();
/// clock.start();
///
/// // ... later ...
/// let running = clock.running_time();
/// println!("Pipeline has been running for {}", running);
/// ```
pub struct PipelineClock {
    /// The underlying clock.
    clock: Arc<dyn Clock>,
    /// Base time (clock time when pipeline started).
    /// u64::MAX means not started.
    base_time: AtomicU64,
}

impl PipelineClock {
    /// Create a new pipeline clock with the given clock source.
    pub fn new(clock: Arc<dyn Clock>) -> Self {
        Self {
            clock,
            base_time: AtomicU64::new(u64::MAX),
        }
    }

    /// Create a pipeline clock using the system monotonic clock.
    pub fn system() -> Self {
        Self::new(Arc::new(SystemClock::new()))
    }

    /// Start the pipeline clock (set base time to now).
    pub fn start(&self) {
        self.base_time
            .store(self.clock.now().nanos(), Ordering::Release);
    }

    /// Reset the pipeline clock (clear base time).
    pub fn reset(&self) {
        self.base_time.store(u64::MAX, Ordering::Release);
    }

    /// Check if the pipeline clock has been started.
    #[inline]
    pub fn is_started(&self) -> bool {
        self.base_time.load(Ordering::Acquire) != u64::MAX
    }

    /// Get the base time (when pipeline started).
    ///
    /// Returns `ClockTime::NONE` if not started.
    #[inline]
    pub fn base_time(&self) -> ClockTime {
        ClockTime::from_nanos(self.base_time.load(Ordering::Acquire))
    }

    /// Get a reference to the underlying clock.
    #[inline]
    pub fn clock(&self) -> Arc<dyn Clock> {
        self.clock.clone()
    }

    /// Get the current clock time.
    #[inline]
    pub fn clock_time(&self) -> ClockTime {
        self.clock.now()
    }

    /// Get the running time (time since pipeline start).
    ///
    /// Returns `ClockTime::NONE` if not started.
    #[inline]
    pub fn running_time(&self) -> ClockTime {
        let base = self.base_time.load(Ordering::Acquire);
        if base == u64::MAX {
            return ClockTime::NONE;
        }
        self.clock.now().saturating_sub(ClockTime::from_nanos(base))
    }

    /// Convert a running time to a clock time.
    ///
    /// Returns `ClockTime::NONE` if not started.
    #[inline]
    pub fn to_clock_time(&self, running: ClockTime) -> ClockTime {
        let base = self.base_time.load(Ordering::Acquire);
        if base == u64::MAX || running.is_none() {
            return ClockTime::NONE;
        }
        ClockTime::from_nanos(base).saturating_add(running)
    }

    /// Convert a clock time to a running time.
    ///
    /// Returns `ClockTime::NONE` if not started or if clock_time < base_time.
    #[inline]
    pub fn to_running_time(&self, clock_time: ClockTime) -> ClockTime {
        let base = self.base_time.load(Ordering::Acquire);
        if base == u64::MAX || clock_time.is_none() {
            return ClockTime::NONE;
        }
        clock_time.saturating_sub(ClockTime::from_nanos(base))
    }

    /// Wait until the running time reaches the target.
    ///
    /// Returns immediately if:
    /// - The pipeline is not started
    /// - The target is NONE
    /// - The target has already passed
    pub async fn wait_until(&self, target: ClockTime) {
        if target.is_none() {
            return;
        }

        loop {
            let now = self.running_time();
            if now.is_none() || now >= target {
                break;
            }

            let wait = target.saturating_sub(now);
            if wait.is_none() || wait == ClockTime::ZERO {
                break;
            }

            // Sleep in small increments to handle clock adjustments
            let sleep_duration = Duration::from(wait).min(Duration::from_millis(10));
            tokio::time::sleep(sleep_duration).await;
        }
    }

    /// Wait for a duration from now.
    pub async fn wait_for(&self, duration: ClockTime) {
        if duration.is_none() || duration == ClockTime::ZERO {
            return;
        }

        let target = self.running_time().saturating_add(duration);
        self.wait_until(target).await;
    }
}

// ============================================================================
// What an audio device has played (#67, #330)
// ============================================================================

/// How far the clock may extrapolate past its last position report, at
/// least: a device that reports less often raises it for itself
/// ([`PlayedPosition::set_report_interval`]).
///
/// Between two position reports (`AlsaSink`'s writes, `PipeWireSink`'s graph
/// cycles) nothing updates the position, so the clock interpolates with
/// elapsed wall time to stay smooth. That is only honest for
/// about a period; beyond it the device may have stopped, and a clock that
/// kept running would drift away from the audio actually being heard.
const MAX_INTERPOLATION: Duration = Duration::from_millis(100);

/// What an audio device has played, shared between a sink and its clock.
///
/// The sink publishes how many frames the device has actually played —
/// `AlsaSink` from frames written minus `snd_pcm_delay`, `PipeWireSink` from
/// the stream's time report each graph cycle — and [`AudioClock`] reads it: a
/// handful of atomics across the gap rather than a shared device handle, which
/// neither sink could hand over anyway (`alsa::PCM` is `!Sync`, and a PipeWire
/// stream belongs to its loop's thread).
///
/// All arithmetic here is plain integers over an injected `Instant`, so the
/// behaviour under underrun and stall is unit-testable without a sound card.
#[derive(Debug)]
pub struct PlayedPosition {
    /// Frames the device reports as played.
    frames_played: AtomicU64,
    /// Nanoseconds since `epoch` when that count was published, plus one.
    ///
    /// Zero means "no report yet", which is not the same as "reported zero at
    /// the epoch": without the distinction a device that has never played a
    /// sample would interpolate a full window off its start and hand
    /// `PipelineClock::start` a non-zero base time.
    updated_at_nanos: AtomicU64,
    /// Highest time ever reported, so the clock cannot run backwards.
    last_reported_nanos: AtomicU64,
    /// How far past a report the clock may interpolate, in nanoseconds:
    /// [`MAX_INTERPOLATION`], or twice the device's report interval when that
    /// is longer.
    max_interpolation_nanos: AtomicU64,
    /// Reference instant for the two nanosecond fields above.
    epoch: std::time::Instant,
    /// Configured sample rate, for frames → time.
    sample_rate: u32,
    /// Nanoseconds since `epoch` when the stream ended, plus one (0 = live).
    ///
    /// After release the clock continues at wall rate from where the device
    /// left off. The stream *ending* is not a stall: paced sinks on other
    /// branches still need time to advance to present their tail, and a
    /// frozen master clock would park them forever.
    released_at_nanos: AtomicU64,
    /// The derived playback time captured at release.
    released_base_nanos: AtomicU64,
    /// Whether the device is stopped and holds nothing (a flush).
    ///
    /// While set, [`now_at`](Self::now_at) reports the last published
    /// position instead of interpolating with wall time. The interpolation
    /// exists so the clock stays smooth *between* writes; across a seek the
    /// device genuinely is not playing, and letting it run would fold up to
    /// `MAX_INTERPOLATION` of playback that never happened into the base a
    /// sink anchors from. Cleared by the next `update`.
    stalled: std::sync::atomic::AtomicBool,
    /// The playback time captured at pause, plus one (0 = live).
    ///
    /// While frozen the clock reports exactly this value: a paused device
    /// consumes nothing, so its clock must hold still — that is what makes
    /// `PausableClock`'s pause-span fold match reality instead of absorbing
    /// seconds of queued audio the card kept playing (#156).
    frozen_nanos: AtomicU64,
}

impl PlayedPosition {
    /// A position that has not seen any playback yet.
    pub fn new(sample_rate: u32) -> Self {
        Self {
            frames_played: AtomicU64::new(0),
            updated_at_nanos: AtomicU64::new(0),
            last_reported_nanos: AtomicU64::new(0),
            max_interpolation_nanos: AtomicU64::new(MAX_INTERPOLATION.as_nanos() as u64),
            epoch: std::time::Instant::now(),
            sample_rate: sample_rate.max(1),
            released_at_nanos: AtomicU64::new(0),
            released_base_nanos: AtomicU64::new(0),
            stalled: std::sync::atomic::AtomicBool::new(false),
            frozen_nanos: AtomicU64::new(0),
        }
    }

    /// Pause: pin the clock to the playback time as of `at`.
    ///
    /// Idempotent — the first freeze wins, so repeated Pause events cannot
    /// creep the pinned value forward by interpolation.
    pub fn freeze(&self, at: std::time::Instant) {
        let now = self.now_at(at).nanos();
        let _ = self.frozen_nanos.compare_exchange(
            0,
            now.saturating_add(1),
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    /// Resume: let the clock run again from where it was pinned.
    ///
    /// Re-publishes the current frame count at `at`, so interpolation
    /// restarts from the resume instant instead of counting the paused wall
    /// span as elapsed playback.
    pub fn unfreeze(&self, at: std::time::Instant) {
        self.update(self.frames_played(), at);
        self.frozen_nanos.store(0, Ordering::Release);
    }

    /// End-of-stream: freeze the device-derived time base and continue at
    /// wall rate from it. Idempotent — the first release wins.
    pub fn release(&self, at: std::time::Instant) {
        // Capture the base *before* claiming the flag, so the winning value
        // is computed from live-device time. The claim decides idempotency;
        // a reader racing between claim and base-store sees base 0, and the
        // monotonic fetch_max in `now_at` absorbs it — `now_at` here has
        // already pushed `last_reported_nanos` to at least `base`.
        let base = self.now_at(at).nanos();
        let at_nanos =
            (at.saturating_duration_since(self.epoch).as_nanos() as u64).saturating_add(1);
        if self
            .released_at_nanos
            .compare_exchange(0, at_nanos, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.released_base_nanos.store(base, Ordering::Release);
        }
    }

    /// The device stopped and holds nothing: hold the clock still rather
    /// than interpolating over a gap it is not playing through (#265).
    ///
    /// Cleared by the next [`update`](Self::update).
    pub fn stall(&self) {
        self.stalled.store(true, Ordering::Release);
    }

    /// Undo [`release`](Self::release), so a device that is playing again
    /// drives the clock again.
    ///
    /// `release` is a one-shot latch — after EOS the clock free-runs at wall
    /// rate so other paced branches can present their tail. A seek *after*
    /// EOS (looping, scrubbing back from the end) restarts real playback,
    /// and without this the master clock would stay wall-rate forever.
    ///
    /// Returns where the released clock had got to as of `at`, if it was
    /// released. The device's count must go on from there: the clock never
    /// runs backwards, so a count left where the device stopped would hold
    /// it still until the count caught up, for as long as the stream sat past
    /// its end. Each sink rebases its own count to the answer.
    pub fn unrelease(&self, at: std::time::Instant) -> Option<ClockTime> {
        if self.released_at_nanos.load(Ordering::Acquire) == 0 {
            return None;
        }
        let reached = self.now_at(at);
        self.released_at_nanos.store(0, Ordering::Release);
        self.released_base_nanos.store(0, Ordering::Release);
        Some(reached)
    }

    /// `time` as a count of frames at this position's rate.
    pub fn frames_at(&self, time: ClockTime) -> u64 {
        let frames = u128::from(time.nanos()) * u128::from(self.sample_rate) / 1_000_000_000;
        u64::try_from(frames).unwrap_or(u64::MAX)
    }

    /// Publish a new device position, observed at `at`.
    pub fn update(&self, frames_played: u64, at: std::time::Instant) {
        self.stalled.store(false, Ordering::Release);
        self.frames_played.store(frames_played, Ordering::Release);
        self.updated_at_nanos.store(
            (at.saturating_duration_since(self.epoch).as_nanos() as u64).saturating_add(1),
            Ordering::Release,
        );
    }

    /// How long the device goes between two reports.
    ///
    /// The interpolation cap (`MAX_INTERPOLATION`, 100 ms) was sized for an
    /// ALSA period. A PipeWire graph can run a quantum of 8192 frames, about
    /// 170 ms at 48 kHz, and a clock that stopped interpolating 100 ms into
    /// each cycle would stand still for the rest of it and then jump: paced
    /// video stutters every cycle. So the cap becomes twice the interval,
    /// which leaves room for a late report, and never less than 100 ms.
    pub fn set_report_interval(&self, interval: Duration) {
        let nanos = (interval.as_nanos() as u64)
            .saturating_mul(2)
            .max(MAX_INTERPOLATION.as_nanos() as u64);
        self.max_interpolation_nanos.store(nanos, Ordering::Relaxed);
    }

    /// The device's playback time as of `at`.
    ///
    /// Between reports this interpolates with elapsed wall time, capped at
    /// `MAX_INTERPOLATION` so a stalled device stops the clock rather than
    /// letting it run away. The result never decreases: an underrun makes the
    /// reported position jump, and a clock that went backwards would send every
    /// PTS-paced sink into an unrecoverable drop loop.
    pub fn now_at(&self, at: std::time::Instant) -> ClockTime {
        // A frozen (paused) clock holds still: the device is consuming
        // nothing, and time that passes here must not count as playback.
        if let Some(frozen) = self.frozen_nanos.load(Ordering::Acquire).checked_sub(1) {
            let previous = self.last_reported_nanos.fetch_max(frozen, Ordering::AcqRel);
            return ClockTime::from_nanos(frozen.max(previous));
        }

        // A released clock runs at wall rate from the point playback ended.
        if let Some(released_at) = self
            .released_at_nanos
            .load(Ordering::Acquire)
            .checked_sub(1)
        {
            let base = self.released_base_nanos.load(Ordering::Acquire);
            let now_nanos = at.saturating_duration_since(self.epoch).as_nanos() as u64;
            let time = base.saturating_add(now_nanos.saturating_sub(released_at));
            let previous = self.last_reported_nanos.fetch_max(time, Ordering::AcqRel);
            return ClockTime::from_nanos(time.max(previous));
        }

        let frames = self.frames_played.load(Ordering::Acquire);
        if self.stalled.load(Ordering::Acquire) {
            let played = frames
                .saturating_mul(1_000_000_000)
                .checked_div(self.sample_rate as u64)
                .unwrap_or(0);
            let previous = self.last_reported_nanos.fetch_max(played, Ordering::AcqRel);
            return ClockTime::from_nanos(played.max(previous));
        }
        let Some(updated_at) = self.updated_at_nanos.load(Ordering::Acquire).checked_sub(1) else {
            // Nothing has played yet. Report zero rather than interpolating
            // off the epoch — see `updated_at_nanos`.
            return ClockTime::ZERO;
        };

        let played_nanos = frames
            .saturating_mul(1_000_000_000)
            .checked_div(self.sample_rate as u64)
            .unwrap_or(0);

        let now_nanos = at.saturating_duration_since(self.epoch).as_nanos() as u64;
        let since_update = now_nanos.saturating_sub(updated_at);
        let cap = self.max_interpolation_nanos.load(Ordering::Relaxed);
        let interpolated = played_nanos.saturating_add(since_update.min(cap));

        // fetch_max, not a load-then-store: two threads may read the clock at
        // once, and the loser must not publish a stale maximum.
        let previous = self
            .last_reported_nanos
            .fetch_max(interpolated, Ordering::AcqRel);
        ClockTime::from_nanos(interpolated.max(previous))
    }

    /// Frames the device has reported playing.
    pub fn frames_played(&self) -> u64 {
        self.frames_played.load(Ordering::Acquire)
    }
}

/// The clock an audio sink provides: what its device has played.
///
/// The time base is what the *device* has consumed — not wall time. That is
/// what makes it usable as the A/V master clock: when the sound card runs
/// slightly fast or slow, or stalls, video paced against this clock follows
/// the audio rather than drifting away from it.
///
/// Until #67 `AlsaSink`'s was `Instant::elapsed()` wearing a `HARDWARE`
/// badge; since #330 `PipeWireSink` provides one too.
pub struct AudioClock {
    position: Arc<PlayedPosition>,
    name: &'static str,
}

impl AudioClock {
    /// A clock reading `position`, called `name` (`alsa-audio-clock`,
    /// `pipewire-audio-clock`).
    pub fn new(position: Arc<PlayedPosition>, name: &'static str) -> Self {
        Self { position, name }
    }

    /// The position cell this clock reads.
    pub fn position(&self) -> &Arc<PlayedPosition> {
        &self.position
    }
}

impl Clock for AudioClock {
    fn now(&self) -> ClockTime {
        self.position.now_at(std::time::Instant::now())
    }

    fn flags(&self) -> ClockFlags {
        ClockFlags::CAN_BE_MASTER | ClockFlags::HARDWARE
    }

    /// One sample period: 1/sample_rate seconds (~20.8 µs at 48 kHz).
    fn resolution(&self) -> u64 {
        1_000_000_000u64 / self.position.sample_rate as u64
    }

    fn name(&self) -> &str {
        self.name
    }
}

/// An audio sink's [`ClockProvider`]: its [`AudioClock`], at priority 150
/// (hardware audio).
///
/// A separate value rather than the sink itself, because the sink is not
/// `Sync` (`AlsaSink` holds an `alsa::PCM`) and `ClockProvider` must be.
pub struct AudioClockProvider {
    clock: Arc<AudioClock>,
}

impl AudioClockProvider {
    /// The priority both audio sinks provide their clock at.
    pub const PRIORITY: u32 = 150;

    /// Provide `clock`.
    pub fn new(clock: Arc<AudioClock>) -> Self {
        Self { clock }
    }

    /// The clock provided.
    pub fn clock(&self) -> &Arc<AudioClock> {
        &self.clock
    }
}

impl ClockProvider for AudioClockProvider {
    fn provide_clock(&self) -> Option<Arc<dyn Clock>> {
        Some(self.clock.clone())
    }

    fn clock_priority(&self) -> u32 {
        Self::PRIORITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clock_time_creation() {
        assert_eq!(ClockTime::from_nanos(1_000).nanos(), 1_000);
        assert_eq!(ClockTime::from_micros(1_000).nanos(), 1_000_000);
        assert_eq!(ClockTime::from_millis(1_000).nanos(), 1_000_000_000);
        assert_eq!(ClockTime::from_secs(1).nanos(), 1_000_000_000);
    }

    #[test]
    fn test_clock_time_conversions() {
        let t = ClockTime::from_secs(2);
        assert_eq!(t.secs(), 2);
        assert_eq!(t.millis(), 2_000);
        assert_eq!(t.micros(), 2_000_000);
        assert_eq!(t.nanos(), 2_000_000_000);
    }

    #[test]
    fn test_clock_time_subsec() {
        let t = ClockTime::from_secs_nanos(1, 500_000_000);
        assert_eq!(t.secs(), 1);
        assert_eq!(t.subsec_nanos(), 500_000_000);
        assert_eq!(t.millis(), 1500);
    }

    #[test]
    fn test_clock_time_none() {
        assert!(ClockTime::NONE.is_none());
        assert!(!ClockTime::NONE.is_some());
        assert!(!ClockTime::ZERO.is_none());
        assert!(ClockTime::ZERO.is_some());
    }

    #[test]
    fn test_clock_time_arithmetic() {
        let t1 = ClockTime::from_secs(1);
        let t2 = ClockTime::from_millis(500);

        assert_eq!((t1 + t2).millis(), 1500);
        assert_eq!((t1 - t2).millis(), 500);
    }

    #[test]
    fn test_clock_time_none_arithmetic() {
        let t = ClockTime::from_secs(1);
        let none = ClockTime::NONE;

        assert!((t + none).is_none());
        assert!((none + t).is_none());
        assert!((t - none).is_none());
        assert!((none - t).is_none());
    }

    #[test]
    fn test_clock_time_saturating() {
        let t = ClockTime::from_secs(1);

        // Subtraction saturates to zero
        let result = ClockTime::from_millis(100) - t;
        assert_eq!(result, ClockTime::ZERO);

        // Addition saturates to MAX
        let big = ClockTime::MAX;
        let result = big + t;
        assert_eq!(result, ClockTime::MAX);
    }

    #[test]
    fn test_clock_time_display() {
        assert_eq!(format!("{}", ClockTime::from_millis(1500)), "1.500s");
        assert_eq!(format!("{}", ClockTime::from_secs(0)), "0.000s");
        assert_eq!(format!("{}", ClockTime::NONE), "NONE");
    }

    #[test]
    fn test_clock_time_duration_conversion() {
        let t = ClockTime::from_millis(1500);
        let d: Duration = t.into();
        assert_eq!(d, Duration::from_millis(1500));

        let d2 = Duration::from_secs(2);
        let t2: ClockTime = d2.into();
        assert_eq!(t2.secs(), 2);
    }

    #[test]
    fn test_system_clock() {
        let clock = SystemClock::new();
        let t1 = clock.now();
        std::thread::sleep(Duration::from_millis(10));
        let t2 = clock.now();
        assert!(t2 > t1);
    }

    #[test]
    fn test_pipeline_clock_not_started() {
        let clock = PipelineClock::system();
        assert!(!clock.is_started());
        assert!(clock.running_time().is_none());
        assert!(clock.base_time().is_none());
    }

    #[test]
    fn test_pipeline_clock_started() {
        let clock = PipelineClock::system();
        clock.start();

        assert!(clock.is_started());
        assert!(clock.running_time().is_some());
        assert!(clock.base_time().is_some());

        // Running time should be very small
        let running = clock.running_time();
        assert!(running.millis() < 100);
    }

    #[test]
    fn test_pipeline_clock_reset() {
        let clock = PipelineClock::system();
        clock.start();
        assert!(clock.is_started());

        clock.reset();
        assert!(!clock.is_started());
        assert!(clock.running_time().is_none());
    }

    #[test]
    fn test_pipeline_clock_time_conversion() {
        let clock = PipelineClock::system();
        clock.start();

        let running = ClockTime::from_millis(100);
        let clock_time = clock.to_clock_time(running);
        assert!(clock_time.is_some());

        let back = clock.to_running_time(clock_time);
        assert_eq!(back, running);
    }

    /// A clock the test can move by hand.
    struct ManualClock(AtomicU64);

    impl Clock for ManualClock {
        fn now(&self) -> ClockTime {
            ClockTime::from_nanos(self.0.load(Ordering::Acquire))
        }
    }

    /// A clock that takes its time answering, as one that asks a device
    /// does: long enough for two threads to be inside `resume` together.
    struct SlowClock(AtomicU64);

    impl Clock for SlowClock {
        fn now(&self) -> ClockTime {
            std::thread::sleep(Duration::from_millis(20));
            ClockTime::from_nanos(self.0.load(Ordering::Acquire))
        }
    }

    /// Two resumes fold the paused span in once (#537). A user's resume
    /// against `Shutdown::begin`'s un-pause both added it, and the clock
    /// stayed behind by the pause for good.
    #[test]
    fn two_resumes_at_once_fold_the_pause_in_once() {
        let inner = Arc::new(SlowClock(AtomicU64::new(100)));
        let clock = Arc::new(PausableClock::new(inner.clone()));
        clock.pause();
        inner.0.store(300, Ordering::Release);
        let start = Arc::new(std::sync::Barrier::new(2));
        let resumes: Vec<_> = (0..2)
            .map(|_| {
                let (clock, start) = (clock.clone(), start.clone());
                std::thread::spawn(move || {
                    start.wait();
                    clock.resume();
                })
            })
            .collect();
        for resume in resumes {
            resume.join().unwrap();
        }
        assert_eq!(
            clock.now(),
            ClockTime::from_nanos(100),
            "the clock continues where it was paused"
        );
    }

    /// A clock that can hold its next reader up after it has read the time,
    /// as the scheduler can: the reader has its time and has not finished.
    struct ParkingClock {
        value: AtomicU64,
        park_next: std::sync::atomic::AtomicBool,
        parked: std::sync::Barrier,
        release: std::sync::Barrier,
    }

    impl Clock for ParkingClock {
        fn now(&self) -> ClockTime {
            let value = self.value.load(Ordering::Acquire);
            if self.park_next.swap(false, Ordering::AcqRel) {
                self.parked.wait();
                self.release.wait();
            }
            ClockTime::from_nanos(value)
        }
    }

    /// What a thread that overtakes a reading says first.
    #[derive(Debug, PartialEq)]
    enum Overtaker {
        /// It asked for the clock's lock, found it held, and waits for it.
        Waits,
        /// Its pause and its resume are done.
        Finished,
    }

    thread_local! {
        /// Where `PausableClock::state` tells this thread that the lock it
        /// is about to take is held. Only the thread that wants to know
        /// sets it, so the tests that run beside it are left alone.
        static TELL_HELD: std::cell::RefCell<Option<std::sync::mpsc::Sender<Overtaker>>> =
            const { std::cell::RefCell::new(None) };
    }

    /// The seam `PausableClock::state` calls before it locks (#785). From
    /// outside, a thread that waits on a held lock looks like a slow one;
    /// asked first with `try_lock`, the lock says which it is.
    ///
    /// Every `PausableClock` in this crate's unit tests goes through it, so
    /// it must never fail: `try_with` leaves it inert on a thread whose
    /// thread-locals are being torn down, where `with_borrow` would panic
    /// (and a panic in a thread-local's destructor aborts the test binary).
    pub(super) fn before_lock(state: &std::sync::Mutex<PauseState>) {
        let _ = TELL_HELD.try_with(|tell| {
            let tell = tell.borrow();
            let Some(tell) = tell.as_ref() else { return };
            // The guard an `Ok` carries is dropped here, before the lock.
            let held = matches!(state.try_lock(), Err(std::sync::TryLockError::WouldBlock));
            if held {
                let _ = tell.send(Overtaker::Waits);
            }
        });
    }

    /// A reading that a pause and a resume overtake never goes back (#537,
    /// #684). Its inner time and its offset have to come from the same side
    /// of a resume. A reading that took the inner time, then the offset a
    /// resume had grown in between, took away a pause its time had not
    /// seen, and read earlier than where the clock froze.
    ///
    /// The reader is held between the two. Then a pause and a resume run
    /// on another thread, which here wait for the reading, as they must.
    /// The test goes on at whichever that thread says first: that its
    /// pause waits on the clock's lock, or that the pause and the resume
    /// are done. Where they do not wait, they finish, and the reading goes
    /// back to zero. One of the two always comes, however busy the
    /// machine (#785): the test used to give them 100 ms instead, and a
    /// machine too slow to finish them in that time passed with the bug.
    #[test]
    fn a_reading_a_resume_overtakes_does_not_go_back() {
        let inner = Arc::new(ParkingClock {
            value: AtomicU64::new(1_000_000_000),
            park_next: std::sync::atomic::AtomicBool::new(false),
            parked: std::sync::Barrier::new(2),
            release: std::sync::Barrier::new(2),
        });
        let clock = Arc::new(PausableClock::new(inner.clone()));
        let froze_at = clock.now();

        inner.park_next.store(true, Ordering::Release);
        let reader = {
            let clock = clock.clone();
            std::thread::spawn(move || clock.now())
        };
        inner.parked.wait();
        let (tell, told) = std::sync::mpsc::channel();
        let overtaker = {
            let (clock, inner) = (clock.clone(), inner.clone());
            std::thread::spawn(move || {
                TELL_HELD.set(Some(tell.clone()));
                clock.pause();
                inner.value.store(3_000_000_000, Ordering::Release);
                clock.resume();
                let _ = tell.send(Overtaker::Finished);
            })
        };
        // Not a time the outcome depends on: one of the two answers always
        // comes. The bound only keeps a hang from lasting for ever.
        let first = told
            .recv_timeout(Duration::from_secs(60))
            .expect("the overtaker neither waited on the lock nor finished");
        inner.release.wait();
        let reading = reader.join().unwrap();
        overtaker.join().unwrap();

        assert!(
            reading >= froze_at,
            "the reading went back by the paused span: {reading} < {froze_at}"
        );
        assert_eq!(
            first,
            Overtaker::Waits,
            "the pause did not wait for the reading inside the inner clock"
        );
        assert_eq!(clock.now(), froze_at, "the clock goes on where it froze");
    }

    /// An inner clock with no reading leaves the offset alone (#537, before
    /// review): a pause frozen at `NONE` folded `NONE` into the offset at
    /// the resume, and the clock read `NONE` from then on.
    #[test]
    fn an_inner_clock_without_a_reading_does_not_stop_this_one_for_good() {
        let none = ClockTime::NONE.nanos();
        let (inner, clock) = manual(none);
        clock.pause();
        assert!(!clock.is_paused(), "nothing to freeze at");
        inner.0.store(500, Ordering::Release);
        clock.resume();
        assert_eq!(clock.now(), ClockTime::from_nanos(500));

        // A resume that finds no reading folds nothing in.
        clock.pause();
        inner.0.store(none, Ordering::Release);
        clock.resume();
        assert!(!clock.is_paused());
        inner.0.store(800, Ordering::Release);
        assert_eq!(clock.now(), ClockTime::from_nanos(800));
    }

    fn manual(start: u64) -> (Arc<ManualClock>, PausableClock) {
        let inner = Arc::new(ManualClock(AtomicU64::new(start)));
        let pausable = PausableClock::new(inner.clone());
        (inner, pausable)
    }

    #[test]
    fn pausable_clock_follows_inner_while_running() {
        let (inner, clock) = manual(1_000);
        assert_eq!(clock.now(), ClockTime::from_nanos(1_000));
        inner.0.store(5_000, Ordering::Release);
        assert_eq!(clock.now(), ClockTime::from_nanos(5_000));
        assert!(!clock.is_paused());
    }

    #[test]
    fn pausable_clock_freezes_and_resumes_gap_free() {
        let (inner, clock) = manual(1_000);

        clock.pause();
        assert!(clock.is_paused());
        inner.0.store(9_000, Ordering::Release);
        assert_eq!(
            clock.now(),
            ClockTime::from_nanos(1_000),
            "frozen at the pause instant"
        );

        clock.resume();
        assert!(!clock.is_paused());
        // 8_000 ticks passed while paused; observed time continues from 1_000.
        assert_eq!(clock.now(), ClockTime::from_nanos(1_000));
        inner.0.store(12_000, Ordering::Release);
        assert_eq!(clock.now(), ClockTime::from_nanos(4_000));
    }

    #[test]
    fn pausable_clock_pause_and_resume_are_idempotent() {
        let (inner, clock) = manual(1_000);

        clock.pause();
        inner.0.store(2_000, Ordering::Release);
        clock.pause(); // must keep the first freeze point
        assert_eq!(clock.now(), ClockTime::from_nanos(1_000));

        clock.resume();
        clock.resume(); // second resume must not grow the offset again
        assert_eq!(clock.now(), ClockTime::from_nanos(1_000));
        inner.0.store(3_000, Ordering::Release);
        assert_eq!(clock.now(), ClockTime::from_nanos(2_000));
    }

    #[test]
    fn pausable_clock_accumulates_pauses_monotonically() {
        let (inner, clock) = manual(0);
        let mut last = ClockTime::ZERO;
        for round in 1..=3u64 {
            inner.0.store(round * 1_000, Ordering::Release);
            clock.pause();
            inner.0.store(round * 1_000 + 500, Ordering::Release);
            clock.resume();
            let now = clock.now();
            assert!(now >= last, "went backwards: {now} < {last}");
            last = now;
        }
        // 3 pauses x 500 ticks paused; 3_500 raw - 1_500 offset.
        assert_eq!(clock.now(), ClockTime::from_nanos(2_000));
    }

    // ------------------------------------------------------------------
    // The clock follows the device, not a stopwatch (#67)
    // ------------------------------------------------------------------

    /// A fixed reference instant, so tests inject time instead of sleeping.
    fn at(position: &PlayedPosition, millis: u64) -> std::time::Instant {
        position.epoch + Duration::from_millis(millis)
    }

    #[test]
    fn a_silent_device_leaves_the_clock_at_zero() {
        // The old clock was `Instant::elapsed()`, so it ran whether or not a
        // single sample had been played.
        let position = PlayedPosition::new(48_000);
        assert_eq!(position.now_at(at(&position, 5_000)), ClockTime::ZERO);
    }

    #[test]
    fn the_clock_advances_with_frames_the_device_consumed() {
        let position = PlayedPosition::new(48_000);

        // Half a second of audio played, reported at t=500ms.
        position.update(24_000, at(&position, 500));
        assert_eq!(
            position.now_at(at(&position, 500)),
            ClockTime::from_nanos(500_000_000)
        );

        // A device running 10% slow: twice the wall time, only 1.5x the audio.
        position.update(36_000, at(&position, 1_000));
        assert_eq!(
            position.now_at(at(&position, 1_000)),
            ClockTime::from_nanos(750_000_000),
            "the clock must follow the device, not the wall"
        );
    }

    #[test]
    fn between_reports_the_clock_interpolates() {
        let position = PlayedPosition::new(48_000);
        position.update(48_000, at(&position, 1_000));

        // 20 ms after the report, with no new one: smooth, not frozen.
        assert_eq!(
            position.now_at(at(&position, 1_020)),
            ClockTime::from_nanos(1_020_000_000)
        );
    }

    #[test]
    fn a_device_that_reports_less_often_interpolates_further() {
        // A PipeWire graph at 8192 frames reports every 170 ms. Capped at
        // MAX_INTERPOLATION, the clock would stand still for the last 70 ms of
        // every cycle.
        let position = PlayedPosition::new(48_000);
        position.set_report_interval(Duration::from_millis(170));
        position.update(48_000, at(&position, 1_000));
        assert_eq!(
            position.now_at(at(&position, 1_160)),
            ClockTime::from_millis(1_160),
            "still running 160 ms after the report"
        );
        // It is still a cap: twice the interval, and the clock stops there.
        assert_eq!(
            position.now_at(at(&position, 2_000)),
            ClockTime::from_millis(1_340)
        );

        // A short interval never lowers the cap below MAX_INTERPOLATION.
        let position = PlayedPosition::new(48_000);
        position.set_report_interval(Duration::from_millis(5));
        position.update(48_000, at(&position, 1_000));
        assert_eq!(
            position.now_at(at(&position, 2_000)),
            ClockTime::from_nanos(1_000_000_000 + MAX_INTERPOLATION.as_nanos() as u64)
        );
    }

    #[test]
    fn a_stalled_device_stops_the_clock_rather_than_running_away() {
        let position = PlayedPosition::new(48_000);
        position.update(48_000, at(&position, 1_000));

        // Ten seconds with no further report — the device is gone. The clock
        // may extrapolate one interpolation window and no further, otherwise a
        // paced sink would drop every remaining frame as hopelessly late.
        let stalled = position.now_at(at(&position, 11_000));
        assert_eq!(
            stalled,
            ClockTime::from_nanos(1_000_000_000 + MAX_INTERPOLATION.as_nanos() as u64)
        );
    }

    #[test]
    fn a_released_clock_keeps_running_at_wall_rate() {
        // End of stream is not a stall: the device played its last frame, and
        // other paced branches (video presenting its buffered tail) still
        // need time to advance — a frozen master clock parks them forever.
        let position = PlayedPosition::new(48_000);
        position.update(48_000, at(&position, 1_000));
        position.release(at(&position, 1_000));

        assert_eq!(
            position.now_at(at(&position, 1_500)),
            ClockTime::from_nanos(1_500_000_000),
            "wall rate from the release point"
        );
        assert_eq!(
            position.now_at(at(&position, 11_000)),
            ClockTime::from_nanos(11_000_000_000),
            "no interpolation cap after release"
        );
    }

    #[test]
    fn release_is_idempotent_and_monotonic() {
        let position = PlayedPosition::new(48_000);
        position.update(48_000, at(&position, 1_000));
        let before = position.now_at(at(&position, 1_000));

        position.release(at(&position, 1_000));
        position.release(at(&position, 1_050)); // second release: no effect

        // Still anchored at the first release: wall rate from t=1000, not a
        // re-anchor at t=1050. (Queries only ever move forward — the
        // monotonic guard makes an out-of-order query sticky by design.)
        let after = position.now_at(at(&position, 1_100));
        assert!(after >= before, "release rewound the clock");
        assert_eq!(after, ClockTime::from_nanos(1_100_000_000));
    }

    #[test]
    fn a_frozen_clock_holds_still_and_resumes_without_the_paused_span() {
        let position = PlayedPosition::new(48_000);

        // 480 frames at 48 kHz = 10 ms of playback, reported at t=10ms.
        position.update(480, at(&position, 10));
        assert_eq!(position.now_at(at(&position, 10)).nanos(), 10_000_000);

        // Pause at t=20ms: the clock pins at 10ms played + 10ms interpolation.
        position.freeze(at(&position, 20));
        let frozen = position.now_at(at(&position, 20)).nanos();
        assert_eq!(frozen, 20_000_000);

        // Five seconds of wall time later it still reads exactly the same —
        // this is what keeps PausableClock's fold honest (#156).
        assert_eq!(position.now_at(at(&position, 5_020)).nanos(), frozen);

        // A second freeze while frozen must not creep the value forward.
        position.freeze(at(&position, 5_020));
        assert_eq!(position.now_at(at(&position, 5_020)).nanos(), frozen);

        // Resume at t=5_020ms: interpolation restarts from the resume
        // instant, so 5 ms later the clock has advanced 5 ms, not 5 s.
        position.unfreeze(at(&position, 5_020));
        let after = position.now_at(at(&position, 5_025)).nanos();
        assert!(
            (frozen..=frozen + 5_000_000).contains(&after),
            "paused wall span leaked into the clock: {after}"
        );
    }

    #[test]
    fn an_underrun_does_not_rewind_the_clock() {
        let position = PlayedPosition::new(48_000);
        position.update(48_000, at(&position, 1_000));
        let before = position.now_at(at(&position, 1_000));

        // An underrun drains the queue, so written-minus-delay can jump about;
        // here the recovery reports a *smaller* played count than before.
        position.update(40_000, at(&position, 1_010));
        let after = position.now_at(at(&position, 1_010));

        assert!(
            after >= before,
            "clock went backwards across an underrun: {before:?} then {after:?}"
        );
    }

    #[test]
    fn playback_resumes_forward_after_an_underrun() {
        let position = PlayedPosition::new(48_000);
        position.update(48_000, at(&position, 1_000));
        position.update(40_000, at(&position, 1_010)); // underrun, clamped
        position.update(96_000, at(&position, 2_000)); // recovered and ahead

        assert_eq!(
            position.now_at(at(&position, 2_000)),
            ClockTime::from_nanos(2_000_000_000),
            "once the device is genuinely ahead again the clamp must let go"
        );
    }

    #[test]
    fn the_clock_reports_the_position_it_was_built_from() {
        let position = Arc::new(PlayedPosition::new(48_000));
        let clock = AudioClock::new(Arc::clone(&position), "alsa-audio-clock");

        position.update(48_000, std::time::Instant::now());

        assert!(clock.now() >= ClockTime::from_nanos(1_000_000_000));
        assert_eq!(clock.name(), "alsa-audio-clock");
        assert!(clock.flags().contains(ClockFlags::HARDWARE));
        assert!(clock.flags().contains(ClockFlags::CAN_BE_MASTER));
        // One sample at 48 kHz.
        assert_eq!(clock.resolution(), 20_833);
        assert_eq!(position.frames_played(), 48_000);
    }

    // ------------------------------------------------------------------
    // Clock honesty across a flush (#265)
    // ------------------------------------------------------------------

    const RATE: u32 = 48_000;

    #[test]
    fn a_stalled_clock_holds_still_instead_of_interpolating() {
        // Across a flush the device is stopped and empty. Interpolation
        // exists to keep the clock smooth *between* writes; letting it run
        // here folds up to MAX_INTERPOLATION of playback that never happened
        // into the base the next anchor is taken against.
        let position = PlayedPosition::new(RATE);
        let t0 = std::time::Instant::now();
        position.update(48_000, t0); // one second played
        assert_eq!(position.now_at(t0), ClockTime::from_secs(1));

        position.stall();
        for after in [10, 50, 100, 500] {
            assert_eq!(
                position.now_at(t0 + Duration::from_millis(after)),
                ClockTime::from_secs(1),
                "stalled clock moved after {after} ms"
            );
        }

        // Fresh audio clears the stall and time runs again.
        position.update(96_000, t0 + Duration::from_millis(500));
        assert_eq!(
            position.now_at(t0 + Duration::from_millis(500)),
            ClockTime::from_secs(2)
        );
    }

    #[test]
    fn a_flush_after_eos_lets_the_device_drive_the_clock_again() {
        // `release` is a one-shot latch: after EOS the clock free-runs at
        // wall rate so other paced branches can present their tail. A seek
        // back into the stream restarts real playback, and without
        // `unrelease` the master clock would stay wall-rate forever.
        let position = PlayedPosition::new(RATE);
        let t0 = std::time::Instant::now();
        position.update(48_000, t0);
        position.release(t0);
        let free_running = position.now_at(t0 + Duration::from_millis(400));
        assert!(
            free_running > ClockTime::from_secs(1),
            "a released clock runs at wall rate"
        );

        assert!(
            position
                .unrelease(t0 + Duration::from_millis(400))
                .is_some()
        );
        position.update(96_000, t0 + Duration::from_millis(400));
        assert_eq!(
            position.now_at(t0 + Duration::from_millis(400)),
            ClockTime::from_secs(2),
            "the device drives the clock again"
        );
        // Not released any more: nothing to hand back.
        assert_eq!(position.unrelease(t0 + Duration::from_millis(500)), None);
    }

    #[test]
    fn a_seek_long_after_eos_goes_on_from_where_the_clock_got_to() {
        // The device played 1 s and the stream ended; the clock ran on at
        // wall rate for 5 s while the picture sat on its last frame. A seek
        // back must not leave the clock held at 6 s until the device has
        // counted 5 more seconds: the sink rebases its count to the reading
        // `unrelease` hands back, and the device drives it from there.
        let position = PlayedPosition::new(RATE);
        let t0 = std::time::Instant::now();
        position.update(48_000, t0);
        position.release(t0);
        let later = t0 + Duration::from_secs(5);
        let reached = position.unrelease(later).expect("it was released");
        assert_eq!(reached, ClockTime::from_secs(6));

        let rebased = position.frames_at(reached);
        assert_eq!(rebased, 6 * 48_000);
        position.update(rebased, later);
        position.update(rebased + 4_800, later + Duration::from_millis(100));
        assert_eq!(
            position.now_at(later + Duration::from_millis(100)),
            ClockTime::from_millis(6_100),
            "the device's 100 ms move the clock at once"
        );
    }
}
