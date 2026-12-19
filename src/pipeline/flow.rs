//! Flow control for pipeline backpressure management.
//!
//! In a task-per-element engine the link channel is the queue, so flow
//! signals are produced by the **executor** from link-channel occupancy
//! (see [`Pipeline::monitor_link`](crate::pipeline::Pipeline::monitor_link))
//! and consumed by live sources polling a shared [`FlowStateHandle`]:
//!
//! ```text
//! Producer ──link channel──> Consumer
//!     ^            │occupancy sampled each send/recv
//!     │            v
//!     └── FlowStateHandle (Busy/Ready, watermark hysteresis)
//! ```
//!
//! A source that received a handle via `set_flow_state` checks
//! `should_produce()` before doing capture work and skips the frame while
//! the signal is [`FlowSignal::Busy`] — cheaper than `LinkPolicy::DropNewest`
//! alone, which can only discard the frame *after* it was captured and
//! copied. At the low watermark the signal returns to
//! [`FlowSignal::Ready`] and production resumes.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Flow control signal from downstream to upstream.
///
/// These signals propagate backward through the pipeline to inform
/// producers about the state of downstream consumers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum FlowSignal {
    /// Normal operation - continue producing data.
    #[default]
    Ready = 0,

    /// Downstream is busy - skip or defer production until Ready.
    Busy = 1,
}

impl FlowSignal {
    /// Check if production should continue.
    #[inline]
    pub fn should_produce(&self) -> bool {
        matches!(self, FlowSignal::Ready)
    }

    /// Check if the signal indicates backpressure.
    #[inline]
    pub fn is_backpressure(&self) -> bool {
        matches!(self, FlowSignal::Busy)
    }
}

impl From<u8> for FlowSignal {
    fn from(value: u8) -> Self {
        match value {
            1 => FlowSignal::Busy,
            _ => FlowSignal::Ready, // Safe default
        }
    }
}

impl From<FlowSignal> for u8 {
    fn from(signal: FlowSignal) -> Self {
        signal as u8
    }
}

/// Shared flow state for thread-safe signal passing.
///
/// This is used when flow signals need to be passed between threads
/// (e.g., from executor to source task).
#[derive(Debug)]
pub struct SharedFlowState {
    /// Current flow signal (atomic for lock-free access).
    signal: AtomicU32,
    /// Frames dropped counter.
    frames_dropped: AtomicU64,
    /// Backpressure events counter.
    backpressure_events: AtomicU64,
}

impl Default for SharedFlowState {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedFlowState {
    /// Create new shared flow state.
    pub fn new() -> Self {
        Self {
            signal: AtomicU32::new(FlowSignal::Ready as u32),
            frames_dropped: AtomicU64::new(0),
            backpressure_events: AtomicU64::new(0),
        }
    }

    /// Get the current flow signal.
    #[inline]
    pub fn signal(&self) -> FlowSignal {
        FlowSignal::from(self.signal.load(Ordering::Acquire) as u8)
    }

    /// Set the flow signal.
    ///
    /// A move into `Busy` is counted as a backpressure event *before* it is
    /// published (#632). Counted after, a reader that saw `Busy` could read
    /// the count as 0. The count stands only if this call is the one that
    /// moves the signal; a call that loses the race takes its count back.
    /// A later move back to `Ready` does not take it back, which is why
    /// [`backpressure_events`](Self::backpressure_events) can over-count.
    #[inline]
    pub fn set_signal(&self, signal: FlowSignal) {
        if signal != FlowSignal::Busy {
            self.signal.store(signal as u32, Ordering::Release);
            return;
        }
        self.enter_busy(self.signal.load(Ordering::Acquire));
    }

    /// The move into `Busy`, by a setter that last read the signal as
    /// `current`.
    ///
    /// Split from [`set_signal`](Self::set_signal) so that a test can replay
    /// a setter that read `Ready` before another setter published `Busy`: its
    /// exchange fails, and it takes its count back (#634). A weak exchange can
    /// also fail with the signal unchanged; the count is then taken back and
    /// added again on the next turn, so it still ends one up.
    #[inline]
    fn enter_busy(&self, mut current: u32) {
        let busy = FlowSignal::Busy as u32;
        while current != busy {
            self.backpressure_events.fetch_add(1, Ordering::Relaxed);
            match self.signal.compare_exchange_weak(
                current,
                busy,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(now) => {
                    self.backpressure_events.fetch_sub(1, Ordering::Relaxed);
                    current = now;
                }
            }
        }
    }

    /// Check if production should continue.
    #[inline]
    pub fn should_produce(&self) -> bool {
        self.signal().should_produce()
    }

    /// Record a dropped frame.
    pub fn record_drop(&self) {
        self.frames_dropped.fetch_add(1, Ordering::Relaxed);
    }

    /// Get the number of dropped frames.
    pub fn frames_dropped(&self) -> u64 {
        self.frames_dropped.load(Ordering::Relaxed)
    }

    /// Get the number of backpressure events: the moves of the signal into
    /// `Busy`.
    ///
    /// Read it as an upper bound on how often the link backed up, not an
    /// exact count. Every move into `Busy` counts, including one taken back
    /// at once: on a monitored link, a side that decided `Busy` on a stale
    /// reading reads the link again after its write and returns the signal
    /// to `Ready` (#534). That `Busy` stays counted, because a gated source
    /// may have seen it and skipped a frame, and whoever sees `Busy` sees
    /// its event counted (#632).
    pub fn backpressure_events(&self) -> u64 {
        self.backpressure_events.load(Ordering::Relaxed)
    }
}

/// Handle to shared flow state.
pub type FlowStateHandle = Arc<SharedFlowState>;

/// Create a new flow state handle.
pub fn new_flow_state() -> FlowStateHandle {
    Arc::new(SharedFlowState::new())
}

/// Watermark-driven [`FlowSignal`] production for one monitored link.
///
/// The executor samples the link channel's occupancy on **both** sides —
/// after every send and after every receive — and folds it through the
/// hysteresis below into the shared [`FlowStateHandle`] that
/// [`Pipeline::monitor_link`](crate::pipeline::Pipeline::monitor_link)
/// returned. Sender-only sampling would deadlock the Ready transition: a
/// gated source stops sending, so occupancy would never be re-sampled.
#[derive(Debug)]
pub(crate) struct LinkFlowMonitor {
    marks: WaterMarks,
    state: FlowStateHandle,
}

impl LinkFlowMonitor {
    pub(crate) fn new(marks: WaterMarks, state: FlowStateHandle) -> Self {
        Self { marks, state }
    }

    /// Fold the link's occupancy into the signal: Ready → Busy at the high
    /// mark, Busy → Ready at the low mark, hysteresis in between.
    ///
    /// `occupancy` reads the link now; it is called again after every
    /// transition, and the loop ends only on a reading that agrees with the
    /// signal. The two sides of a link sample it independently, so the
    /// reading that decides a transition can be stale by the time the signal
    /// is written: a sender that read a full link, then lost the CPU while the
    /// receiver drained it and sampled (still Ready, nothing to do), would set
    /// Busy on an empty link. A source gated on the signal then sends nothing,
    /// the receiver has nothing to receive, nobody samples again, and the link
    /// is Busy for good (#534). Read again after its own write, the sender
    /// sees the drain and takes the signal back. The `Busy` it takes back
    /// stays counted (see [`SharedFlowState::backpressure_events`]).
    ///
    /// The fences make the two sides' store-then-read sequences (the channel
    /// operation then the signal, the signal then the channel) see at least
    /// one of each other's stores. Each turn of the loop costs two `SeqCst`
    /// fences, so a send or receive (an empty `try_recv` included) on a
    /// monitored link pays two, one that changes the signal four, and a
    /// `Busy` taken back six. That is little next to the channel operation
    /// itself; a link nobody monitors has no monitor and pays nothing.
    ///
    /// The loop ends: a second turn needs the occupancy to have crossed the
    /// whole band between the marks since the reading before, which takes
    /// the other side `high - low` sends or receives in the few instructions
    /// between two readings. It ends on the first reading that agrees.
    pub(crate) fn update(&self, occupancy: impl Fn() -> usize) {
        loop {
            std::sync::atomic::fence(Ordering::SeqCst);
            let level = occupancy();
            std::sync::atomic::fence(Ordering::SeqCst);
            match self.state.signal() {
                FlowSignal::Ready if self.marks.is_high(level) => {
                    self.state.set_signal(FlowSignal::Busy);
                }
                FlowSignal::Busy if self.marks.is_low(level) => {
                    self.state.set_signal(FlowSignal::Ready);
                }
                _ => return,
            }
        }
    }
}

/// Water mark configuration for queue-based flow control.
#[derive(Debug, Clone, Copy)]
pub struct WaterMarks {
    /// High water mark - trigger backpressure when reached.
    pub high: usize,
    /// Low water mark - release backpressure when reached.
    pub low: usize,
}

impl WaterMarks {
    /// Create water marks with explicit high and low values.
    pub fn new(high: usize, low: usize) -> Self {
        Self { high, low }
    }

    /// Create water marks from a capacity.
    ///
    /// High = 80% of capacity, Low = 20% of capacity.
    pub fn from_capacity(capacity: usize) -> Self {
        Self {
            high: (capacity * 80) / 100,
            low: (capacity * 20) / 100,
        }
    }

    /// Create water marks with custom percentages.
    pub fn with_percentages(capacity: usize, high_percent: usize, low_percent: usize) -> Self {
        Self {
            high: (capacity * high_percent) / 100,
            low: (capacity * low_percent) / 100,
        }
    }

    /// Check if level is at or above high water mark.
    #[inline]
    pub fn is_high(&self, level: usize) -> bool {
        level >= self.high
    }

    /// Check if level is at or below low water mark.
    #[inline]
    pub fn is_low(&self, level: usize) -> bool {
        level <= self.low
    }
}

impl Default for WaterMarks {
    fn default() -> Self {
        Self::from_capacity(32) // Sensible default
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn test_flow_signal_conversions() {
        assert_eq!(FlowSignal::from(0u8), FlowSignal::Ready);
        assert_eq!(FlowSignal::from(1u8), FlowSignal::Busy);
        assert_eq!(FlowSignal::from(255u8), FlowSignal::Ready); // Invalid -> default
    }

    #[test]
    fn test_flow_signal_properties() {
        assert!(FlowSignal::Ready.should_produce());
        assert!(!FlowSignal::Busy.should_produce());

        assert!(!FlowSignal::Ready.is_backpressure());
        assert!(FlowSignal::Busy.is_backpressure());
    }

    #[test]
    fn test_shared_flow_state() {
        let state = SharedFlowState::new();

        assert_eq!(state.signal(), FlowSignal::Ready);
        assert!(state.should_produce());

        state.set_signal(FlowSignal::Busy);
        assert_eq!(state.signal(), FlowSignal::Busy);
        assert!(!state.should_produce());
        assert_eq!(state.backpressure_events(), 1);

        // Setting Busy again shouldn't increment
        state.set_signal(FlowSignal::Busy);
        assert_eq!(state.backpressure_events(), 1);

        state.set_signal(FlowSignal::Ready);
        state.set_signal(FlowSignal::Busy);
        assert_eq!(state.backpressure_events(), 2);

        state.record_drop();
        state.record_drop();
        assert_eq!(state.frames_dropped(), 2);
    }

    /// Wait until `ready` holds: spin for a while, then yield. When two
    /// threads that wait on each other with a bare spin share a core, each
    /// handover waits for the spinner's timeslice to end: 20 000 rounds of
    /// `busy_is_seen_with_its_event_counted` took over three minutes on one
    /// core (#634). With a core each, the handover comes within the spins
    /// and the wait stays as tight as a bare spin.
    fn wait_until(ready: impl Fn() -> bool) {
        const SPINS: u32 = 1 << 10;
        let mut spins = 0;
        while !ready() {
            if spins < SPINS {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    /// Whoever sees `Busy` sees its event counted (#632). The signal was
    /// published first and counted after, so a reader in between read
    /// `Busy` with no event: a flaky `backpressure_tests` assertion.
    #[test]
    fn busy_is_seen_with_its_event_counted() {
        const ROUNDS: usize = 20_000;
        let states: Arc<Vec<SharedFlowState>> =
            Arc::new((0..ROUNDS).map(|_| SharedFlowState::new()).collect());
        let reader_at = Arc::new(AtomicUsize::new(0));

        let writer = {
            let (states, reader_at) = (states.clone(), reader_at.clone());
            std::thread::spawn(move || {
                for (i, state) in states.iter().enumerate() {
                    // Publish while the reader is already watching this one.
                    wait_until(|| reader_at.load(Ordering::Acquire) >= i);
                    state.set_signal(FlowSignal::Busy);
                }
            })
        };
        let mut uncounted = 0;
        for (i, state) in states.iter().enumerate() {
            reader_at.store(i, Ordering::Release);
            wait_until(|| state.signal() == FlowSignal::Busy);
            if state.backpressure_events() == 0 {
                uncounted += 1;
            }
        }
        writer.join().unwrap();
        assert_eq!(uncounted, 0, "Busy seen before its event was counted");
    }

    /// A setter that loses the race into `Busy` takes its count back (#634).
    /// It read `Ready`, and another setter published `Busy` before its
    /// exchange, so the exchange fails; if the count stayed, one move into
    /// `Busy` would count twice. Replayed here without threads, so it does
    /// not depend on the race being hit.
    #[test]
    fn a_setter_that_loses_the_race_into_busy_takes_its_count_back() {
        let state = SharedFlowState::new();
        // The winner.
        state.set_signal(FlowSignal::Busy);
        // The loser, which read the signal before the winner published.
        state.enter_busy(FlowSignal::Ready as u32);

        assert_eq!(state.signal(), FlowSignal::Busy);
        assert_eq!(
            state.backpressure_events(),
            1,
            "one move into Busy, counted once"
        );
    }

    /// Two setters released into `Busy` together count one event (#634):
    /// both may read `Ready` and count, one exchange wins, and the loser
    /// takes its count back. Whether a round races depends on the cores;
    /// the replay above is the guard that does not.
    #[test]
    fn setters_racing_into_busy_count_one_event() {
        const ROUNDS: usize = 2_000;
        let states: Arc<Vec<SharedFlowState>> =
            Arc::new((0..ROUNDS).map(|_| SharedFlowState::new()).collect());
        // `go` releases both setters into round `go - 1` at once; `done`
        // counts the setters that have finished a round.
        let go = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicUsize::new(0));

        let setters: Vec<_> = (0..2)
            .map(|_| {
                let (states, go, done) = (states.clone(), go.clone(), done.clone());
                std::thread::spawn(move || {
                    for (i, state) in states.iter().enumerate() {
                        wait_until(|| go.load(Ordering::Acquire) > i);
                        state.set_signal(FlowSignal::Busy);
                        done.fetch_add(1, Ordering::Release);
                    }
                })
            })
            .collect();
        for round in 1..=ROUNDS {
            go.store(round, Ordering::Release);
            wait_until(|| done.load(Ordering::Acquire) == 2 * round);
        }
        for setter in setters {
            setter.join().unwrap();
        }
        let miscounted = states
            .iter()
            .filter(|state| state.backpressure_events() != 1)
            .count();
        assert_eq!(
            miscounted, 0,
            "rounds whose move into Busy did not count once, of {ROUNDS}"
        );
    }

    #[test]
    fn test_water_marks() {
        let wm = WaterMarks::from_capacity(100);
        assert_eq!(wm.high, 80);
        assert_eq!(wm.low, 20);

        assert!(!wm.is_high(79));
        assert!(wm.is_high(80));
        assert!(wm.is_high(100));

        assert!(wm.is_low(20));
        assert!(wm.is_low(0));
        assert!(!wm.is_low(21));

        let custom = WaterMarks::with_percentages(100, 90, 10);
        assert_eq!(custom.high, 90);
        assert_eq!(custom.low, 10);
    }

    #[test]
    fn link_flow_monitor_hysteresis() {
        let state = new_flow_state();
        let monitor = LinkFlowMonitor::new(WaterMarks::new(8, 2), state.clone());

        // Climbing through the band keeps Ready until the high mark.
        monitor.update(|| 5);
        assert_eq!(state.signal(), FlowSignal::Ready);
        monitor.update(|| 8);
        assert_eq!(state.signal(), FlowSignal::Busy);

        // Draining through the band keeps Busy until the low mark.
        monitor.update(|| 5);
        assert_eq!(state.signal(), FlowSignal::Busy);
        monitor.update(|| 2);
        assert_eq!(state.signal(), FlowSignal::Ready);

        // One backpressure event counted for the single Ready→Busy edge.
        assert_eq!(state.backpressure_events(), 1);
    }

    /// #534: the reading that decides a transition is stale by the time the
    /// signal is written. A sender reads a full link; before it writes Busy,
    /// the receiver drains the link and samples it, finds Ready and nothing to
    /// do. The sender's Busy then lands on an empty link, and a source gated
    /// on the signal never sends again, so nothing samples again either. The
    /// sender reads the link again after its own write and takes Busy back.
    #[test]
    fn a_transition_decided_on_a_stale_reading_is_taken_back() {
        use std::cell::Cell;
        let state = new_flow_state();
        let monitor = LinkFlowMonitor::new(WaterMarks::new(8, 2), state.clone());

        let level = Cell::new(8);
        let receiver_sampled = Cell::new(false);
        // The sender's reading: the first is the full link it saw; between
        // that reading and its write, the receiver drains the link and
        // samples it.
        monitor.update(|| {
            let seen = level.get();
            if !receiver_sampled.get() {
                receiver_sampled.set(true);
                level.set(0);
                monitor.update(|| level.get());
                assert_eq!(
                    state.signal(),
                    FlowSignal::Ready,
                    "the receiver had nothing to do"
                );
            }
            seen
        });
        assert!(receiver_sampled.get());
        assert_eq!(
            state.signal(),
            FlowSignal::Ready,
            "an empty link must not be left Busy"
        );
        // The Busy that was taken back still counts as an event: the count
        // is an upper bound (`SharedFlowState::backpressure_events`).
        assert_eq!(state.backpressure_events(), 1);
    }

    #[test]
    fn test_flow_state_handle() {
        let handle1 = new_flow_state();
        let handle2 = Arc::clone(&handle1);

        handle1.set_signal(FlowSignal::Busy);
        assert_eq!(handle2.signal(), FlowSignal::Busy);

        handle2.set_signal(FlowSignal::Ready);
        assert_eq!(handle1.signal(), FlowSignal::Ready);
    }
}
