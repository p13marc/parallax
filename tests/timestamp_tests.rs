//! Tests for timestamp (PTS/DTS) preservation through the pipeline.

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::clock::ClockTime;
use parallax::element::{
    ConsumeContext, Output, ProduceContext, ProduceResult, Sink, Source, Transform,
};
use parallax::error::Result;
use parallax::memory::SharedArena;
use parallax::metadata::Metadata;
use parallax::pipeline::{Executor, Pipeline};
use std::sync::OnceLock;
use std::sync::{Arc, Mutex};

fn test_arena() -> &'static SharedArena {
    static ARENA: OnceLock<SharedArena> = OnceLock::new();
    ARENA.get_or_init(|| SharedArena::new(1024, 64).unwrap())
}

/// Source that produces buffers with known PTS values.
struct TimestampedSource {
    count: u32,
    max: u32,
    pts_interval_ns: u64,
}

impl TimestampedSource {
    fn new(max: u32, pts_interval_ns: u64) -> Self {
        Self {
            count: 0,
            max,
            pts_interval_ns,
        }
    }
}

impl Source for TimestampedSource {
    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        if self.count >= self.max {
            return Ok(ProduceResult::Eos);
        }

        let pts = ClockTime::from_nanos(self.count as u64 * self.pts_interval_ns);
        let arena = test_arena();
        let mut slot = arena.acquire().unwrap();
        // Write frame number as data
        slot.data_mut()[..4].copy_from_slice(&self.count.to_le_bytes());

        let mut metadata = Metadata::new();
        metadata.pts = pts;
        metadata.sequence = self.count as u64;

        self.count += 1;

        let handle = MemoryHandle::with_len(slot, 4);
        Ok(ProduceResult::OwnBuffer(Buffer::new(handle, metadata)))
    }

    fn name(&self) -> &str {
        "TimestampedSource"
    }
}

/// Transform that verifies and passes through PTS.
struct PtsPassthroughTransform;

impl Transform for PtsPassthroughTransform {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        // Verify PTS is set (allow ZERO for first frame)
        let pts = buffer.metadata().pts;
        assert!(pts != ClockTime::NONE, "Expected valid PTS, got {:?}", pts);

        // Create new buffer with same metadata (simulates transform behavior)
        let arena = test_arena();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..buffer.len()].copy_from_slice(buffer.as_bytes());

        let handle = MemoryHandle::with_len(slot, buffer.len());
        // CRITICAL: Preserve metadata including PTS
        Ok(Output::single(Buffer::new(
            handle,
            buffer.metadata().clone(),
        )))
    }

    fn name(&self) -> &str {
        "PtsPassthroughTransform"
    }
}

/// Sink that records all received PTS values for verification.
struct PtsRecordingSink {
    received_pts: Arc<Mutex<Vec<u64>>>,
}

impl PtsRecordingSink {
    fn new(received_pts: Arc<Mutex<Vec<u64>>>) -> Self {
        Self { received_pts }
    }
}

impl Sink for PtsRecordingSink {
    fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
        let pts = ctx.buffer().metadata().pts;
        self.received_pts.lock().unwrap().push(pts.nanos());
        Ok(())
    }

    fn name(&self) -> &str {
        "PtsRecordingSink"
    }
}

/// Test that PTS flows through a simple source -> sink pipeline.
#[tokio::test]
async fn test_pts_preservation_source_to_sink() {
    let received_pts = Arc::new(Mutex::new(Vec::new()));

    let mut pipeline = Pipeline::new();

    // 10 frames at 33ms interval (30fps)
    let src = pipeline.add_source(
        "src",
        TimestampedSource::new(10, 33_333_333), // 33.33ms in nanoseconds
    );
    let sink = pipeline.add_sink("sink", PtsRecordingSink::new(received_pts.clone()));

    pipeline.link(src, sink).unwrap();

    let executor = Executor::new();
    executor.run(&mut pipeline).await.unwrap();

    // Verify all PTS values were received correctly
    let pts_values = received_pts.lock().unwrap();
    assert_eq!(pts_values.len(), 10, "Should have received 10 buffers");

    for (i, &pts) in pts_values.iter().enumerate() {
        let expected = i as u64 * 33_333_333;
        assert_eq!(
            pts, expected,
            "Buffer {} should have PTS {} but got {}",
            i, expected, pts
        );
    }
}

/// Test that PTS flows through a pipeline with a transform element.
#[tokio::test]
async fn test_pts_preservation_through_transform() {
    let received_pts = Arc::new(Mutex::new(Vec::new()));

    let mut pipeline = Pipeline::new();

    // 5 frames at 40ms interval (25fps)
    let src = pipeline.add_source(
        "src",
        TimestampedSource::new(5, 40_000_000), // 40ms in nanoseconds
    );
    let transform = pipeline.add_transform("transform", PtsPassthroughTransform);
    let sink = pipeline.add_sink("sink", PtsRecordingSink::new(received_pts.clone()));

    pipeline.link(src, transform).unwrap();
    pipeline.link(transform, sink).unwrap();

    let executor = Executor::new();
    executor.run(&mut pipeline).await.unwrap();

    // Verify all PTS values were received correctly
    let pts_values = received_pts.lock().unwrap();
    assert_eq!(pts_values.len(), 5, "Should have received 5 buffers");

    for (i, &pts) in pts_values.iter().enumerate() {
        let expected = i as u64 * 40_000_000;
        assert_eq!(
            pts, expected,
            "Buffer {} should have PTS {} but got {}",
            i, expected, pts
        );
    }
}

/// Test that PTS flows through multiple chained transforms.
#[tokio::test]
async fn test_pts_preservation_through_chain() {
    let received_pts = Arc::new(Mutex::new(Vec::new()));

    let mut pipeline = Pipeline::new();

    let src = pipeline.add_source(
        "src",
        TimestampedSource::new(3, 100_000_000), // 100ms
    );
    let t1 = pipeline.add_transform("t1", PtsPassthroughTransform);
    let t2 = pipeline.add_transform("t2", PtsPassthroughTransform);
    let t3 = pipeline.add_transform("t3", PtsPassthroughTransform);
    let sink = pipeline.add_sink("sink", PtsRecordingSink::new(received_pts.clone()));

    pipeline.link(src, t1).unwrap();
    pipeline.link(t1, t2).unwrap();
    pipeline.link(t2, t3).unwrap();
    pipeline.link(t3, sink).unwrap();

    let executor = Executor::new();
    executor.run(&mut pipeline).await.unwrap();

    // Verify
    let pts_values = received_pts.lock().unwrap();
    assert_eq!(pts_values.len(), 3);
    assert_eq!(pts_values[0], 0);
    assert_eq!(pts_values[1], 100_000_000);
    assert_eq!(pts_values[2], 200_000_000);
}

/// Test that clock is provided to sources via ProduceContext.
#[tokio::test]
async fn test_clock_provided_to_source() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let clock_was_available = Arc::new(AtomicBool::new(false));
    let clock_check = clock_was_available.clone();

    /// Source that checks if clock is available.
    struct ClockCheckSource {
        clock_available: Arc<AtomicBool>,
        produced: bool,
    }

    impl Source for ClockCheckSource {
        fn produce(&mut self, ctx: &mut ProduceContext) -> Result<ProduceResult> {
            if self.produced {
                return Ok(ProduceResult::Eos);
            }

            // Check if clock is available
            if ctx.clock().is_some() {
                self.clock_available.store(true, Ordering::SeqCst);
            }

            self.produced = true;

            let arena = test_arena();
            let slot = arena.acquire().unwrap();
            let handle = MemoryHandle::with_len(slot, 4);
            Ok(ProduceResult::OwnBuffer(Buffer::new(
                handle,
                Metadata::new(),
            )))
        }

        fn name(&self) -> &str {
            "ClockCheckSource"
        }
    }

    let mut pipeline = Pipeline::new();

    let src = pipeline.add_source(
        "src",
        ClockCheckSource {
            clock_available: clock_check,
            produced: false,
        },
    );
    let sink = pipeline.add_sink("sink", parallax::elements::NullSink::new());

    pipeline.link(src, sink).unwrap();

    let executor = Executor::new();
    executor.run(&mut pipeline).await.unwrap();

    assert!(
        clock_was_available.load(Ordering::SeqCst),
        "Clock should be available in ProduceContext"
    );
}

/// Test that a custom clock can be set on a pipeline.
#[tokio::test]
async fn test_custom_clock_on_pipeline() {
    use parallax::clock::{Clock, ClockFlags};
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A test clock with controllable time.
    struct TestClock {
        time_nanos: AtomicU64,
    }

    impl TestClock {
        fn new() -> Self {
            Self {
                time_nanos: AtomicU64::new(0),
            }
        }

        fn advance(&self, nanos: u64) {
            self.time_nanos.fetch_add(nanos, Ordering::SeqCst);
        }
    }

    impl Clock for TestClock {
        fn now(&self) -> ClockTime {
            ClockTime::from_nanos(self.time_nanos.load(Ordering::SeqCst))
        }

        fn flags(&self) -> ClockFlags {
            ClockFlags::CAN_BE_MASTER
        }

        fn resolution(&self) -> u64 {
            1 // 1 nanosecond resolution
        }

        fn name(&self) -> &str {
            "test-clock"
        }
    }

    let clock = Arc::new(TestClock::new());
    let clock_clone = clock.clone();

    // Verify clock starts at 0
    assert_eq!(clock.now(), ClockTime::ZERO);

    // Advance clock
    clock.advance(1_000_000_000); // 1 second
    assert_eq!(clock.now(), ClockTime::from_secs(1));

    // Use custom clock in pipeline
    let mut pipeline = Pipeline::with_clock(clock_clone);

    let src = pipeline.add_source("src", parallax::elements::NullSource::new(5));
    let sink = pipeline.add_sink("sink", parallax::elements::NullSink::new());
    pipeline.link(src, sink).unwrap();

    let executor = Executor::new();
    executor.run(&mut pipeline).await.unwrap();

    // Clock should still be accessible after pipeline run
    assert!(clock.now().nanos() >= 1_000_000_000);
}

/// Test ClockFlags bitwise operations.
#[test]
fn test_clock_flags_operations() {
    use parallax::clock::ClockFlags;

    // Test individual flags
    assert!(ClockFlags::CAN_BE_MASTER.contains(ClockFlags::CAN_BE_MASTER));
    assert!(!ClockFlags::CAN_BE_MASTER.contains(ClockFlags::HARDWARE));

    // Test combining flags with |
    let combined = ClockFlags::CAN_BE_MASTER | ClockFlags::HARDWARE;
    assert!(combined.contains(ClockFlags::CAN_BE_MASTER));
    assert!(combined.contains(ClockFlags::HARDWARE));
    assert!(!combined.contains(ClockFlags::NETWORK));

    // Test union method
    let union = ClockFlags::REALTIME.union(ClockFlags::NETWORK);
    assert!(union.contains(ClockFlags::REALTIME));
    assert!(union.contains(ClockFlags::NETWORK));

    // Test insert
    let inserted = ClockFlags::NONE.insert(ClockFlags::CAN_BE_MASTER);
    assert!(inserted.contains(ClockFlags::CAN_BE_MASTER));

    // Test remove
    let removed = combined.remove(ClockFlags::HARDWARE);
    assert!(removed.contains(ClockFlags::CAN_BE_MASTER));
    assert!(!removed.contains(ClockFlags::HARDWARE));
}

/// Test ClockTime arithmetic operations.
#[test]
fn test_clock_time_arithmetic() {
    let t1 = ClockTime::from_millis(100);
    let t2 = ClockTime::from_millis(50);

    // Addition
    let sum = t1 + t2;
    assert_eq!(sum, ClockTime::from_millis(150));

    // Subtraction
    let diff = t1 - t2;
    assert_eq!(diff, ClockTime::from_millis(50));

    // Saturating subtraction (no underflow)
    let sat_diff = t2 - t1;
    assert_eq!(sat_diff, ClockTime::ZERO);

    // Comparison
    assert!(t1 > t2);
    assert!(t2 < t1);
    assert_eq!(t1, ClockTime::from_nanos(100_000_000));

    // Conversions
    assert_eq!(ClockTime::from_secs(1).millis(), 1000);
    assert_eq!(ClockTime::from_millis(1000).secs(), 1);
    assert_eq!(ClockTime::from_nanos(1_000_000).micros(), 1000);
}

/// Test NONE sentinel value behavior.
#[test]
fn test_clock_time_none() {
    let none = ClockTime::NONE;
    let zero = ClockTime::ZERO;
    let some_time = ClockTime::from_millis(100);

    // NONE is distinct from ZERO
    assert_ne!(none, zero);

    // NONE has special u64::MAX value
    assert_eq!(none.nanos(), u64::MAX);

    // is_none() check
    assert!(none.is_none());
    assert!(!zero.is_none());
    assert!(!some_time.is_none());

    // is_some() check
    assert!(!none.is_some());
    assert!(zero.is_some());
    assert!(some_time.is_some());
}

// ============================================================================
// Auto Clock Selection Tests
// ============================================================================

/// A test clock provider with configurable priority.
struct TestClockProviderSink {
    provider: TestProvider,
}

struct TestProvider {
    clock: Arc<dyn parallax::clock::Clock>,
    priority: u32,
}

impl parallax::clock::ClockProvider for TestProvider {
    fn provide_clock(&self) -> Option<Arc<dyn parallax::clock::Clock>> {
        Some(self.clock.clone())
    }

    fn clock_priority(&self) -> u32 {
        self.priority
    }
}

impl TestClockProviderSink {
    fn new(name: &'static str, priority: u32) -> Self {
        use parallax::clock::{Clock, ClockFlags};
        use std::sync::atomic::{AtomicU64, Ordering};

        struct NamedClock {
            name: &'static str,
            counter: AtomicU64,
        }

        impl Clock for NamedClock {
            fn now(&self) -> ClockTime {
                ClockTime::from_nanos(self.counter.fetch_add(1_000_000, Ordering::Relaxed))
            }
            fn flags(&self) -> ClockFlags {
                ClockFlags::CAN_BE_MASTER | ClockFlags::HARDWARE
            }
            fn name(&self) -> &str {
                self.name
            }
        }

        Self {
            provider: TestProvider {
                clock: Arc::new(NamedClock {
                    name,
                    counter: AtomicU64::new(0),
                }),
                priority,
            },
        }
    }
}

impl Sink for TestClockProviderSink {
    fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
        Ok(())
    }

    fn name(&self) -> &str {
        "test-clock-provider-sink"
    }

    fn as_clock_provider(&self) -> Option<&dyn parallax::clock::ClockProvider> {
        Some(&self.provider)
    }
}

/// Pipeline without clock providers keeps SystemClock.
#[test]
fn test_select_clock_default_system() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", parallax::elements::NullSource::new(5));
    let sink = pipeline.add_sink("sink", parallax::elements::NullSink::new());
    pipeline.link(src, sink).unwrap();

    pipeline.select_clock();

    // Should still be the system clock (default)
    assert_eq!(pipeline.clock().clock().name(), "system-monotonic");
}

/// Pipeline with a clock provider auto-selects it.
#[test]
fn test_select_clock_picks_provider() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", parallax::elements::NullSource::new(5));
    let sink = pipeline.add_sink("sink", TestClockProviderSink::new("hw-audio", 150));
    pipeline.link(src, sink).unwrap();

    pipeline.select_clock();

    assert_eq!(pipeline.clock().clock().name(), "hw-audio");
}

/// Pipeline with multiple clock providers picks highest priority.
#[test]
fn test_select_clock_highest_priority_wins() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", parallax::elements::NullSource::new(5));

    // Add low-priority sink
    let low = pipeline.add_sink("low", TestClockProviderSink::new("low-clock", 50));

    // Add high-priority sink
    let _high = pipeline.add_sink("high", TestClockProviderSink::new("high-clock", 200));

    pipeline.link(src, low).unwrap();
    // high is unlinked but still in the graph — select_clock iterates all nodes

    pipeline.select_clock();

    assert_eq!(pipeline.clock().clock().name(), "high-clock");
}

/// Manual set_clock() after select_clock() overrides auto-selection.
#[test]
fn test_manual_clock_overrides_auto() {
    use parallax::clock::{Clock, ClockFlags};

    struct ManualClock;
    impl Clock for ManualClock {
        fn now(&self) -> ClockTime {
            ClockTime::ZERO
        }
        fn flags(&self) -> ClockFlags {
            ClockFlags::CAN_BE_MASTER
        }
        fn name(&self) -> &str {
            "manual-clock"
        }
    }

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", parallax::elements::NullSource::new(5));
    let sink = pipeline.add_sink("sink", TestClockProviderSink::new("hw-audio", 150));
    pipeline.link(src, sink).unwrap();

    // Auto-select picks hw-audio
    pipeline.select_clock();
    assert_eq!(pipeline.clock().clock().name(), "hw-audio");

    // Manual override
    pipeline.set_clock(Arc::new(ManualClock));
    assert_eq!(pipeline.clock().clock().name(), "manual-clock");
}

// ---------------------------------------------------------------------------
// The pipeline clock reaches sinks (#65)
// ---------------------------------------------------------------------------

/// Sink that records what the clock said while each buffer was consumed.
struct ClockObservingSink {
    /// `(running_time, clock_time)` per buffer, in arrival order.
    readings: Arc<Mutex<Vec<(ClockTime, ClockTime)>>>,
    /// The clock's name, if the sink saw one at all.
    clock_name: Arc<Mutex<Option<String>>>,
}

impl ClockObservingSink {
    fn new() -> Self {
        Self {
            readings: Arc::new(Mutex::new(Vec::new())),
            clock_name: Arc::new(Mutex::new(None)),
        }
    }
}

impl Sink for ClockObservingSink {
    fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
        if let Some(clock) = ctx.clock() {
            *self.clock_name.lock().unwrap() = Some(clock.name().to_string());
        }
        self.readings
            .lock()
            .unwrap()
            .push((ctx.running_time(), ctx.clock_time()));
        // Enough that the monotonic clock has to move between buffers.
        std::thread::sleep(std::time::Duration::from_millis(2));
        Ok(())
    }

    fn name(&self) -> &str {
        "ClockObservingSink"
    }
}

/// A sink can read the pipeline clock during `consume`, and it advances.
#[tokio::test(flavor = "multi_thread")]
async fn a_sink_sees_the_pipeline_clock_advance() {
    let sink = ClockObservingSink::new();
    let readings = Arc::clone(&sink.readings);
    let clock_name = Arc::clone(&sink.clock_name);

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", TimestampedSource::new(5, 10_000_000));
    let dst = pipeline.add_sink("sink", sink);
    pipeline.link(src, dst).unwrap();

    let executor = Executor::new();
    let handle = executor.start(&mut pipeline).unwrap();
    handle.wait().await.unwrap();

    assert_eq!(
        clock_name.lock().unwrap().as_deref(),
        Some("system-monotonic"),
        "the sink never saw a clock"
    );

    let readings = readings.lock().unwrap();
    assert_eq!(readings.len(), 5);

    for (running, absolute) in readings.iter() {
        assert!(running.is_some(), "running time must be known");
        assert!(absolute.is_some(), "clock time must be known");
    }
    // Base time is the clock reading at start, so running time is small and
    // strictly increasing across buffers.
    for pair in readings.windows(2) {
        assert!(
            pair[1].0 > pair[0].0,
            "running time did not advance: {:?} then {:?}",
            pair[0].0,
            pair[1].0
        );
    }
}

/// The clock the executor selected — not just any clock — is what the sink sees.
#[tokio::test(flavor = "multi_thread")]
async fn a_sink_sees_the_selected_clock_not_the_default() {
    let sink = ClockObservingSink::new();
    let clock_name = Arc::clone(&sink.clock_name);

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", TimestampedSource::new(3, 10_000_000));
    let dst = pipeline.add_sink("sink", sink);
    pipeline.link(src, dst).unwrap();
    // A provider on a second branch of the same source wins clock selection.
    let provider = pipeline.add_sink("provider", TestClockProviderSink::new("hw-audio", 150));
    pipeline.link(src, provider).unwrap();

    let executor = Executor::new();
    let handle = executor.start(&mut pipeline).unwrap();
    handle.wait().await.unwrap();

    assert_eq!(clock_name.lock().unwrap().as_deref(), Some("hw-audio"));
}
