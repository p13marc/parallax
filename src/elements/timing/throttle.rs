//! The throttle element: drops buffers that arrive too soon.

use crate::buffer::Buffer;
use crate::element::{Output, Transform};
use crate::error::Result;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Cloneable handle to change a running [`Throttle`]'s rate.
///
/// Framerate is the third bandwidth lever (after bitrate and resolution), and
/// the one to combine with a bitrate cut: fewer frames sharing the same budget
/// keeps each of them watchable.
///
/// Like the other runtime control handles, clone it from the element **before**
/// `executor.start()` — elements are moved into their executor tasks at start.
///
/// # Example
///
/// ```rust,ignore
/// let throttle = Throttle::rate(30.0);
/// let rate = throttle.control();      // BEFORE start
/// pipeline.add_transform("rate", throttle);
/// let handle = executor.start(&mut pipeline)?;
///
/// rate.set_rate(10.0);   // drop to 10 fps
/// ```
#[derive(Clone, Debug)]
pub struct ThrottleControl(Arc<AtomicU64>);

/// A rate of zero means "pass nothing": an interval no clock will ever reach.
const DROP_EVERYTHING_NS: u64 = u64::MAX;

impl ThrottleControl {
    /// Limit to `buffers_per_second`.
    ///
    /// A rate of zero (or negative) drops every buffer — the throttle becomes a
    /// closed valve rather than dividing by zero.
    pub fn set_rate(&self, buffers_per_second: f64) {
        let nanos = if buffers_per_second > 0.0 {
            (1e9 / buffers_per_second).round() as u64
        } else {
            DROP_EVERYTHING_NS
        };
        self.0.store(nanos, Ordering::Release);
    }

    /// Set the minimum interval between passed buffers directly.
    pub fn set_min_interval(&self, interval: Duration) {
        self.0.store(
            interval.as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Release,
        );
    }

    /// The current minimum interval between passed buffers.
    pub fn min_interval(&self) -> Duration {
        Duration::from_nanos(self.0.load(Ordering::Acquire))
    }

    /// The current rate in buffers per second (0.0 when dropping everything).
    pub fn rate(&self) -> f64 {
        match self.0.load(Ordering::Acquire) {
            0 => f64::INFINITY,
            DROP_EVERYTHING_NS => 0.0,
            nanos => 1e9 / nanos as f64,
        }
    }
}

/// A throttle element that limits the rate of buffer flow.
///
/// Drops buffers if they arrive too quickly. Different from RateLimiter
/// which delays rather than drops — dropping is what you want ahead of a live
/// source, where delaying would back-pressure the camera.
///
/// The rate can be changed on a running pipeline through
/// [`control`](Self::control).
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::Throttle;
/// use std::time::Duration;
///
/// // Allow at most 1 buffer per 100ms
/// let throttle = Throttle::new(Duration::from_millis(100));
/// ```
pub struct Throttle {
    name: String,
    /// Minimum interval between passed buffers, in nanoseconds. Shared with
    /// [`ThrottleControl`] handles, so it can change while the pipeline runs.
    min_interval_ns: Arc<AtomicU64>,
    last_passed: Option<Instant>,
    passed: AtomicU64,
    dropped: AtomicU64,
}

impl Throttle {
    /// Create a new throttle element.
    pub fn new(min_interval: Duration) -> Self {
        let throttle = Self {
            name: "throttle".to_string(),
            min_interval_ns: Arc::new(AtomicU64::new(0)),
            last_passed: None,
            passed: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
        };
        throttle.control().set_min_interval(min_interval);
        throttle
    }

    /// Create from milliseconds.
    pub fn from_millis(millis: u64) -> Self {
        Self::new(Duration::from_millis(millis))
    }

    /// Create limiting to a specific rate (buffers per second).
    ///
    /// A rate of zero drops everything (see [`ThrottleControl::set_rate`]).
    pub fn rate(buffers_per_second: f64) -> Self {
        let throttle = Self::new(Duration::ZERO);
        throttle.control().set_rate(buffers_per_second);
        throttle
    }

    /// Get a cloneable handle for changing the rate at runtime.
    ///
    /// Clone it *before* the pipeline starts — see [`ThrottleControl`].
    pub fn control(&self) -> ThrottleControl {
        ThrottleControl(Arc::clone(&self.min_interval_ns))
    }

    /// The current minimum interval between passed buffers.
    pub fn min_interval(&self) -> Duration {
        Duration::from_nanos(self.min_interval_ns.load(Ordering::Relaxed))
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Get statistics.
    pub fn stats(&self) -> ThrottleStats {
        ThrottleStats {
            passed: self.passed.load(Ordering::Relaxed),
            dropped: self.dropped.load(Ordering::Relaxed),
        }
    }
}

impl crate::control::Controllable for Throttle {
    type Control = ThrottleControl;

    fn control(&self) -> ThrottleControl {
        ThrottleControl(Arc::clone(&self.min_interval_ns))
    }
}

impl Transform for Throttle {
    // #189: may forward the input buffer — the upstream producer's arena
    // budget accumulates through this element.
    fn passthrough(&self) -> bool {
        true
    }

    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        let now = Instant::now();
        // One relaxed load per buffer; the rate may have been changed by a
        // ThrottleControl handle since the last one.
        let min_interval_ns = self.min_interval_ns.load(Ordering::Relaxed);

        let should_pass = if min_interval_ns == DROP_EVERYTHING_NS {
            false
        } else {
            match self.last_passed {
                None => true,
                Some(last) => now.duration_since(last).as_nanos() >= min_interval_ns as u128,
            }
        };

        if should_pass {
            self.last_passed = Some(now);
            self.passed.fetch_add(1, Ordering::Relaxed);
            Ok(Output::single(buffer))
        } else {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            Ok(Output::none())
        }
    }

    fn name(&self) -> &str {
        &self.name
    }

    /// QoS consumer (#184): an `Underflow` report scales the interval up by
    /// the reported proportion (i.e. the pass rate down by 1/proportion),
    /// floored at 1 fps so a burst of pressure cannot close the valve
    /// entirely. Observe-and-forward: returns `NotHandled` so the event
    /// keeps travelling — QoS is advice to everyone on the path.
    ///
    /// Reduction-only: recovery is application policy, driven through
    /// [`ThrottleControl::set_rate`] — sinks report pressure, not relief.
    /// An unconfigured throttle (interval 0, pass-everything) does not
    /// react; it has no rate to scale.
    fn handle_upstream_event(&mut self, event: &crate::event::Event) -> crate::event::EventResult {
        use crate::event::{Event, QosType};

        if let Event::Qos(qos) = event
            && qos.qos_type == QosType::Underflow
            && qos.proportion > 1.0
        {
            let current = self.min_interval_ns.load(Ordering::Acquire);
            if current > 0 && current != DROP_EVERYTHING_NS {
                const ONE_FPS_NS: u64 = 1_000_000_000;
                let scaled = ((current as f64 * qos.proportion) as u64)
                    .min(ONE_FPS_NS)
                    .max(current);
                self.min_interval_ns.store(scaled, Ordering::Release);
                tracing::info!(
                    "throttle '{}': QoS underflow (proportion {:.2}), interval {} -> {} ns",
                    self.name,
                    qos.proportion,
                    current,
                    scaled
                );
            }
        }
        crate::event::EventResult::NotHandled
    }
}

/// Statistics for Throttle element.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct ThrottleStats {
    /// Buffers that passed through.
    pub passed: u64,
    /// Buffers that were dropped due to rate limiting.
    pub dropped: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::MemoryHandle;
    use crate::memory::SharedArena;
    use crate::metadata::Metadata;
    use std::sync::OnceLock;

    fn test_arena() -> &'static SharedArena {
        static ARENA: OnceLock<SharedArena> = OnceLock::new();
        ARENA.get_or_init(|| SharedArena::new(64, 64).unwrap())
    }

    fn create_test_buffer(seq: u64) -> Buffer {
        let arena = test_arena();
        // Reclaim first: the arena is shared across the module's tests and has
        // 64 slots, so a test that runs more buffers than that through a
        // dropping element would otherwise exhaust it.
        arena.reclaim();
        let slot = arena.acquire().expect("test arena slot");
        let handle = MemoryHandle::new(slot);
        Buffer::new(handle, Metadata::from_sequence(seq))
    }

    // Throttle tests

    #[test]
    fn test_throttle_first_passes() {
        let mut throttle = Throttle::from_millis(100);

        let result = throttle
            .transform(create_test_buffer(0))
            .unwrap()
            .into_single();
        assert!(result.is_some());
    }

    #[test]
    fn test_throttle_drops_rapid() {
        let mut throttle = Throttle::from_millis(100);

        // First passes
        let r1 = throttle
            .transform(create_test_buffer(0))
            .unwrap()
            .into_single();
        assert!(r1.is_some());

        // Immediate second should be dropped
        let r2 = throttle
            .transform(create_test_buffer(1))
            .unwrap()
            .into_single();
        assert!(r2.is_none());

        let stats = throttle.stats();
        assert_eq!(stats.passed, 1);
        assert_eq!(stats.dropped, 1);
    }

    #[test]
    fn test_throttle_passes_after_interval() {
        let mut throttle = Throttle::from_millis(30);

        throttle
            .transform(create_test_buffer(0))
            .unwrap()
            .into_single();

        std::thread::sleep(Duration::from_millis(40));

        let result = throttle
            .transform(create_test_buffer(1))
            .unwrap()
            .into_single();
        assert!(result.is_some());

        assert_eq!(throttle.stats().passed, 2);
    }

    #[test]
    fn test_throttle_rate() {
        let throttle = Throttle::rate(10.0); // 10 per second = 100ms interval
        assert!(throttle.min_interval() >= Duration::from_millis(99));
        assert!(throttle.min_interval() <= Duration::from_millis(101));
    }

    // ========================================================================
    // Runtime rate control (#30)
    // ========================================================================

    #[test]
    fn rate_change_takes_effect_immediately() {
        let mut throttle = Throttle::from_millis(100);
        let control = throttle.control();

        // First passes, second is too soon at 100ms.
        assert!(
            throttle
                .transform(create_test_buffer(0))
                .unwrap()
                .into_single()
                .is_some()
        );
        assert!(throttle.transform(create_test_buffer(1)).unwrap().is_none());

        // Raising the rate applies to the very next buffer.
        control.set_min_interval(Duration::ZERO);
        assert!(
            throttle
                .transform(create_test_buffer(2))
                .unwrap()
                .into_single()
                .is_some(),
            "a raised rate must apply to the next buffer, not the next interval"
        );
    }

    #[test]
    fn lowering_the_rate_does_not_stall() {
        let mut throttle = Throttle::from_millis(1);
        let control = throttle.control();

        throttle
            .transform(create_test_buffer(0))
            .unwrap()
            .into_single();
        control.set_rate(1.0); // one per second

        // The next buffer is dropped (too soon)...
        assert!(throttle.transform(create_test_buffer(1)).unwrap().is_none());
        // ...but the throttle recovers once the new interval elapses, rather
        // than wedging itself shut.
        control.set_min_interval(Duration::from_millis(5));
        std::thread::sleep(Duration::from_millis(10));
        assert!(
            throttle
                .transform(create_test_buffer(2))
                .unwrap()
                .into_single()
                .is_some()
        );
    }

    #[test]
    fn zero_rate_drops_everything() {
        // Previously this panicked: 1.0/0.0 is infinite and
        // Duration::from_secs_f64(inf) is not representable.
        let mut throttle = Throttle::rate(0.0);
        let control = throttle.control();
        assert_eq!(control.rate(), 0.0);

        for i in 0..5 {
            assert!(
                throttle.transform(create_test_buffer(i)).unwrap().is_none(),
                "a rate of zero passes nothing"
            );
        }
        assert_eq!(throttle.stats().passed, 0);
        assert_eq!(throttle.stats().dropped, 5);

        // ...and it reopens.
        control.set_rate(1000.0);
        assert!(
            throttle
                .transform(create_test_buffer(9))
                .unwrap()
                .into_single()
                .is_some()
        );
    }

    #[test]
    fn control_reports_the_current_rate() {
        let throttle = Throttle::rate(25.0);
        let control = throttle.control();
        assert!((control.rate() - 25.0).abs() < 0.01);

        control.set_rate(5.0);
        assert!((control.rate() - 5.0).abs() < 0.01);
        assert_eq!(control.min_interval(), Duration::from_millis(200));
    }

    #[test]
    fn halving_the_rate_halves_the_output() {
        // The bandwidth claim: half the framerate, half the frames on the wire.
        let count_passed = |fps: f64| -> u64 {
            let mut throttle = Throttle::rate(fps);
            // Feed for ~200ms at a much higher rate than the throttle allows.
            let deadline = Instant::now() + Duration::from_millis(200);
            let mut seq = 0;
            while Instant::now() < deadline {
                throttle
                    .transform(create_test_buffer(seq))
                    .unwrap()
                    .into_single();
                seq += 1;
                std::thread::sleep(Duration::from_millis(2));
            }
            throttle.stats().passed
        };

        let fast = count_passed(50.0); // ~10 in 200ms
        let slow = count_passed(25.0); // ~5 in 200ms

        assert!(
            slow < fast,
            "halving the rate must halve the frames passed (got {slow} vs {fast})"
        );
    }
}
