//! Integration tests for the RT scheduling system.
//!
//! These tests verify the complete RT path: graph partitioning,
//! bridge creation, data thread spawning, and end-to-end data flow
//! through hybrid pipelines mixing async and RT elements.
//!
//! This file also contains a tracking allocator to verify RT-safe
//! elements do not allocate during processing.

use parallax::buffer::Buffer;
use parallax::element::{AsyncElementDyn, ExecutionHints, Output, Transform};
use parallax::elements::{Gain, NullSink, NullSource, PassThrough};
use parallax::error::Result;
use parallax::pipeline::rt_scheduler::{ActivationRecord, RtConfig, RtScheduler, SchedulingMode};
use parallax::pipeline::{Executor, ExecutorConfig, Pipeline};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

// ============================================================================
// Tracking allocator for allocation-free verification
// ============================================================================

use std::alloc::{GlobalAlloc, Layout, System};

/// A global allocator that counts allocations per thread.
struct TrackingAllocator;

// Thread-local allocation counter. Only counts when tracking is enabled.
std::thread_local! {
    static ALLOC_TRACKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ALLOC_COUNT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_TRACKING.with(|tracking| {
            if tracking.get() {
                ALLOC_COUNT.with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: TrackingAllocator = TrackingAllocator;

/// Start tracking allocations on the current thread. Returns the count at start.
fn start_alloc_tracking() -> u64 {
    ALLOC_COUNT.with(|c| {
        let current = c.get();
        ALLOC_TRACKING.with(|t| t.set(true));
        current
    })
}

/// Stop tracking and return the number of allocations since tracking started.
fn stop_alloc_tracking(start_count: u64) -> u64 {
    ALLOC_TRACKING.with(|t| t.set(false));
    ALLOC_COUNT.with(|c| c.get() - start_count)
}

// ============================================================================
// Helper: RT-safe test element that records processing
// ============================================================================

/// An RT-safe element that doubles each byte and counts buffers processed.
struct RtDoubler {
    count: Arc<AtomicU64>,
    name: String,
}

impl RtDoubler {
    fn new(name: &str, count: Arc<AtomicU64>) -> Self {
        Self {
            count,
            name: name.to_string(),
        }
    }
}

impl Transform for RtDoubler {
    fn transform(&mut self, mut buffer: Buffer) -> Result<Output> {
        self.count.fetch_add(1, Ordering::Relaxed);
        // Double each byte (wrapping)
        for byte in buffer
            .as_bytes_mut()
            .expect("nothing else holds this buffer")
        {
            *byte = byte.wrapping_mul(2);
        }
        Ok(Output::single(buffer))
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::rt_safe()
    }
}

/// A non-RT-safe element for testing that the async path works alongside RT.
struct AsyncCounter {
    count: Arc<AtomicU64>,
    name: String,
}

impl AsyncCounter {
    fn new(name: &str, count: Arc<AtomicU64>) -> Self {
        Self {
            count,
            name: name.to_string(),
        }
    }
}

impl Transform for AsyncCounter {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        self.count.fetch_add(1, Ordering::Relaxed);
        Ok(Output::single(buffer))
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::default()
    }
}

/// F32-silence source stamping `MediaFormat::AudioRaw` per buffer — the
/// metadata `Gain` requires since it became format-aware (#159).
struct AudioNullSource {
    count: u64,
    max: u64,
    arena: Arc<parallax::memory::SharedArena>,
}

impl AudioNullSource {
    fn new(max: u64) -> Self {
        Self {
            count: 0,
            max,
            arena: Arc::new(parallax::memory::SharedArena::new(64, 64).unwrap()),
        }
    }
}

impl parallax::element::Source for AudioNullSource {
    fn produce(
        &mut self,
        _ctx: &mut parallax::element::ProduceContext,
    ) -> Result<parallax::element::ProduceResult> {
        use parallax::buffer::MemoryHandle;
        use parallax::format::{AudioFormat, MediaFormat, SampleFormat};
        use parallax::metadata::Metadata;
        if self.count >= self.max {
            return Ok(parallax::element::ProduceResult::Eos);
        }
        self.arena.reclaim();
        let Some(slot) = self.arena.acquire() else {
            return Ok(parallax::element::ProduceResult::WouldBlock);
        };
        let mut metadata = Metadata::from_sequence(self.count);
        metadata.format = Some(MediaFormat::AudioRaw(AudioFormat::new(
            48_000,
            2,
            SampleFormat::F32Le,
        )));
        let buffer = Buffer::new(MemoryHandle::with_len(slot, 64), metadata);
        self.count += 1;
        Ok(parallax::element::ProduceResult::OwnBuffer(buffer))
    }
}

/// Counting sink that records the total number of buffers received.
struct CountingSink {
    count: Arc<AtomicU64>,
}

impl CountingSink {
    fn new(count: Arc<AtomicU64>) -> Self {
        Self { count }
    }
}

impl parallax::element::Sink for CountingSink {
    fn consume(&mut self, _ctx: &parallax::element::ConsumeContext) -> Result<()> {
        self.count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn name(&self) -> &str {
        "counting_sink"
    }
}

// ============================================================================
// Test: Activation Record basics
// ============================================================================

#[test]
fn test_activation_record_dependency_tracking() {
    let activation = ActivationRecord::new().unwrap();

    // No dependencies → immediately ready
    activation.set_required(0);
    activation.reset_pending();
    assert!(activation.is_ready());

    // 3 dependencies → not ready until all satisfied
    activation.set_required(3);
    activation.reset_pending();
    assert!(!activation.is_ready());

    assert!(!activation.decrement_pending()); // 3→2
    assert!(!activation.is_ready());

    assert!(!activation.decrement_pending()); // 2→1
    assert!(!activation.is_ready());

    assert!(activation.decrement_pending()); // 1→0 → ready!
    assert!(activation.is_ready());
}

#[test]
fn test_activation_record_reset_between_cycles() {
    let activation = ActivationRecord::new().unwrap();
    activation.set_required(2);

    // Cycle 1
    activation.reset_pending();
    assert!(!activation.decrement_pending());
    assert!(activation.decrement_pending());
    assert!(activation.is_ready());

    // Cycle 2 — reset should restore pending
    activation.reset_pending();
    assert!(!activation.is_ready());
    assert!(!activation.decrement_pending());
    assert!(activation.decrement_pending());
    assert!(activation.is_ready());
}

// ============================================================================
// Test: Graph partitioning
// ============================================================================

#[tokio::test]
async fn test_partition_all_async() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(10));
    let pt = pipeline.add_transform("pt", PassThrough::new());
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, pt).unwrap();
    pipeline.link(pt, sink).unwrap();

    // In Async mode, all nodes should be async even if RT-safe
    let scheduler = RtScheduler::new(RtConfig {
        mode: SchedulingMode::Async,
        ..Default::default()
    });
    let partition = scheduler.partition_graph(&pipeline).unwrap();

    assert!(!partition.has_rt_nodes());
    assert!(!partition.has_boundaries());
    assert_eq!(partition.async_nodes.len(), 3);
}

#[tokio::test]
async fn test_partition_hybrid_with_rt_element() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(10));
    let rt_elem = pipeline.add_transform("rt", RtDoubler::new("rt", Arc::new(AtomicU64::new(0))));
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, rt_elem).unwrap();
    pipeline.link(rt_elem, sink).unwrap();

    let scheduler = RtScheduler::new(RtConfig::hybrid());
    let partition = scheduler.partition_graph(&pipeline).unwrap();

    // RT element should be in RT partition
    assert!(partition.has_rt_nodes());
    assert_eq!(partition.rt_nodes.len(), 1);
    // Source + sink should be async
    assert_eq!(partition.async_nodes.len(), 2);
    // Two boundaries: src→rt (AsyncToRt) and rt→sink (RtToAsync)
    assert_eq!(partition.boundary_edges.len(), 2);
}

#[tokio::test]
async fn test_partition_mixed_pipeline() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(10));
    let async_elem = pipeline.add_transform(
        "async_filter",
        AsyncCounter::new("async_filter", Arc::new(AtomicU64::new(0))),
    );
    let rt_elem = pipeline.add_transform("rt", RtDoubler::new("rt", Arc::new(AtomicU64::new(0))));
    let pt = pipeline.add_transform("pt", PassThrough::new()); // RT-safe + low latency
    let sink = pipeline.add_sink("sink", NullSink::new());

    pipeline.link(src, async_elem).unwrap();
    pipeline.link(async_elem, rt_elem).unwrap();
    pipeline.link(rt_elem, pt).unwrap();
    pipeline.link(pt, sink).unwrap();

    let scheduler = RtScheduler::new(RtConfig::hybrid());
    let partition = scheduler.partition_graph(&pipeline).unwrap();

    // rt_elem is RT-safe + low latency → RT
    // PassThrough is RT-safe + low latency → RT
    assert_eq!(partition.rt_nodes.len(), 2);
    // src + async_filter + sink → async
    assert_eq!(partition.async_nodes.len(), 3);
    assert!(partition.has_boundaries());
}

// ============================================================================
// Test: Bridge creation and data flow
// ============================================================================

#[tokio::test]
async fn test_bridge_creation_for_boundaries() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(10));
    let rt_elem = pipeline.add_transform("rt", RtDoubler::new("rt", Arc::new(AtomicU64::new(0))));
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, rt_elem).unwrap();
    pipeline.link(rt_elem, sink).unwrap();

    let mut scheduler = RtScheduler::new(RtConfig::hybrid());
    let partition = scheduler.partition_graph(&pipeline).unwrap();
    scheduler.create_bridges(&partition).unwrap();

    // Should have 2 bridges (one per boundary edge)
    assert_eq!(scheduler.bridges().len(), 2);

    // Bridges should be accessible by edge endpoints
    for edge in &partition.boundary_edges {
        assert!(
            scheduler.get_bridge(edge.source, edge.sink).is_some(),
            "bridge should exist for edge {:?} → {:?}",
            edge.source,
            edge.sink
        );
    }
}

// ============================================================================
// Test: Processing order computation
// ============================================================================

#[tokio::test]
async fn test_processing_order_respects_topology() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(10));
    let rt1 = pipeline.add_transform("rt1", RtDoubler::new("rt1", Arc::new(AtomicU64::new(0))));
    let rt2 = pipeline.add_transform("rt2", RtDoubler::new("rt2", Arc::new(AtomicU64::new(0))));
    let sink = pipeline.add_sink("sink", NullSink::new());

    pipeline.link(src, rt1).unwrap();
    pipeline.link(rt1, rt2).unwrap();
    pipeline.link(rt2, sink).unwrap();

    let mut scheduler = RtScheduler::new(RtConfig::hybrid());
    let partition = scheduler.partition_graph(&pipeline).unwrap();
    scheduler
        .compute_processing_order(&partition, &pipeline)
        .unwrap();

    let order = scheduler.processing_order();
    assert_eq!(order.len(), 2); // rt1, rt2

    // rt1 must come before rt2
    let pos_rt1 = order.iter().position(|&id| id == rt1).unwrap();
    let pos_rt2 = order.iter().position(|&id| id == rt2).unwrap();
    assert!(
        pos_rt1 < pos_rt2,
        "rt1 (pos {}) must be processed before rt2 (pos {})",
        pos_rt1,
        pos_rt2
    );
}

// ============================================================================
// Test: Downstream map
// ============================================================================

#[tokio::test]
async fn test_downstream_map() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(10));
    let rt1 = pipeline.add_transform("rt1", RtDoubler::new("rt1", Arc::new(AtomicU64::new(0))));
    let rt2 = pipeline.add_transform("rt2", RtDoubler::new("rt2", Arc::new(AtomicU64::new(0))));
    let sink = pipeline.add_sink("sink", NullSink::new());

    pipeline.link(src, rt1).unwrap();
    pipeline.link(rt1, rt2).unwrap();
    pipeline.link(rt2, sink).unwrap();

    let scheduler = RtScheduler::new(RtConfig::hybrid());
    let partition = scheduler.partition_graph(&pipeline).unwrap();
    let downstream_map = scheduler.build_downstream_map(&partition, &pipeline);

    // rt1 should have rt2 as downstream
    assert_eq!(downstream_map.get(&rt1).unwrap(), &vec![rt2]);
    // rt2 should have no RT downstream (sink is async)
    assert!(downstream_map.get(&rt2).unwrap().is_empty());
}

// ============================================================================
// Test: End-to-end hybrid pipeline (data flows through RT thread)
// ============================================================================

#[tokio::test]
async fn test_hybrid_pipeline_data_flow() {
    let rt_count = Arc::new(AtomicU64::new(0));
    let sink_count = Arc::new(AtomicU64::new(0));
    let num_buffers = 20u64;

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(num_buffers));
    let rt_elem = pipeline.add_transform("rt", RtDoubler::new("rt", rt_count.clone()));
    let sink = pipeline.add_sink("sink", CountingSink::new(sink_count.clone()));

    pipeline.link(src, rt_elem).unwrap();
    pipeline.link(rt_elem, sink).unwrap();

    let config = ExecutorConfig::hybrid();
    let executor = Executor::with_config(config);

    // Run with a timeout to avoid hanging on failure
    let result = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        executor.run(&mut pipeline).await
    })
    .await;

    match result {
        Ok(Ok(())) => {
            // RT element should have processed all buffers
            assert_eq!(
                rt_count.load(Ordering::Relaxed),
                num_buffers,
                "RT element should have processed {} buffers",
                num_buffers
            );
            // Sink should have received all buffers
            assert_eq!(
                sink_count.load(Ordering::Relaxed),
                num_buffers,
                "Sink should have received {} buffers",
                num_buffers
            );
        }
        Ok(Err(e)) => panic!("Pipeline error: {}", e),
        Err(_) => panic!("Pipeline timed out after 10 seconds"),
    }
}

/// A transform on the RT thread that makes three buffers from each input
/// sends all three across the bridge before it takes the next input (#463).
#[tokio::test]
async fn test_rt_transform_with_several_outputs_per_input() {
    use parallax::element::{Output, Transform};

    /// `self.0` buffers for each input.
    struct RtFanOut(usize);
    impl Transform for RtFanOut {
        fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            Ok(Output::from(vec![buffer; self.0]))
        }
        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }

    async fn delivered(inputs: u64, per_input: usize) -> u64 {
        let sink_count = Arc::new(AtomicU64::new(0));
        let mut pipeline = Pipeline::new();
        let src = pipeline.add_source("src", NullSource::new(inputs));
        let rt = pipeline.add_transform("rt", RtFanOut(per_input));
        let sink = pipeline.add_sink("sink", CountingSink::new(sink_count.clone()));
        pipeline.link(src, rt).unwrap();
        pipeline.link(rt, sink).unwrap();

        let executor = Executor::with_config(ExecutorConfig::hybrid());
        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            executor.run(&mut pipeline),
        )
        .await
        .expect("the pipeline ends")
        .unwrap();
        sink_count.load(Ordering::Relaxed)
    }

    assert_eq!(delivered(10, 3).await, 30);
    // More from one input than the bridge holds (16): what does not fit
    // waits and crosses on later cycles and at the end of the stream.
    assert_eq!(delivered(3, 100).await, 300);
}

/// The same with a sink slower than the RT cycle: the bridge stays full, so
/// what the transform made waits — and while the bridge is full the node
/// takes no input. Taking one would push what it answered at a full bridge,
/// which drops it (159 of 160 before the node waited).
#[tokio::test]
async fn test_rt_multi_output_transform_with_a_slow_sink_loses_none() {
    use parallax::element::{AsyncSink, ConsumeContext, Output, Transform};

    struct RtFanOut(usize);
    impl Transform for RtFanOut {
        fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            Ok(Output::from(vec![buffer; self.0]))
        }
        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }

    struct SlowSink(Arc<AtomicU64>);
    impl AsyncSink for SlowSink {
        async fn consume(&mut self, _ctx: &ConsumeContext<'_>) -> Result<()> {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    let seen = Arc::new(AtomicU64::new(0));
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(4));
    let rt = pipeline.add_transform("rt", RtFanOut(40));
    let sink = pipeline.add_async_sink("sink", SlowSink(seen.clone()));
    pipeline.link(src, rt).unwrap();
    pipeline.link(rt, sink).unwrap();

    let executor = Executor::with_config(ExecutorConfig::hybrid());
    tokio::time::timeout(
        std::time::Duration::from_secs(20),
        executor.run(&mut pipeline),
    )
    .await
    .expect("the pipeline ends")
    .unwrap();
    assert_eq!(seen.load(Ordering::Relaxed), 4 * 40);
}

/// #467: a transform that makes several buffers from each input, with
/// another RT node after it. The edge between two RT nodes holds one buffer,
/// so the transform hands them on one a cycle — and is given no input until
/// the last has gone. Before, it was fed every cycle regardless: its queue
/// grew by `per_input - 1` a cycle for as long as the stream ran, and what
/// was still queued when the stream ended never left.
#[tokio::test]
async fn test_rt_multi_output_transform_before_another_rt_node() {
    use parallax::element::{Output, Transform};

    /// `per` buffers for each input, counting the inputs it was given.
    struct RtFanOut {
        per: usize,
        taken: Arc<AtomicU64>,
    }
    impl Transform for RtFanOut {
        fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            self.taken.fetch_add(1, Ordering::Relaxed);
            Ok(Output::from(vec![buffer; self.per]))
        }
        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }

    /// Passes buffers on, recording the most the transform before it was
    /// ever ahead: buffers it had made that had not arrived here yet.
    struct RtWatch {
        per: u64,
        taken: Arc<AtomicU64>,
        seen: u64,
        backlog: Arc<AtomicU64>,
    }
    impl Transform for RtWatch {
        fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            self.seen += 1;
            let made = self.taken.load(Ordering::Relaxed) * self.per;
            self.backlog
                .fetch_max(made.saturating_sub(self.seen), Ordering::Relaxed);
            Ok(Output::single(buffer))
        }
        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }

    async fn run(inputs: u64, per: usize) -> (u64, u64) {
        let taken = Arc::new(AtomicU64::new(0));
        let backlog = Arc::new(AtomicU64::new(0));
        let sink_count = Arc::new(AtomicU64::new(0));
        let mut pipeline = Pipeline::new();
        let src = pipeline.add_source("src", NullSource::new(inputs));
        let fan = pipeline.add_transform(
            "fan",
            RtFanOut {
                per,
                taken: taken.clone(),
            },
        );
        let watch = pipeline.add_transform(
            "watch",
            RtWatch {
                per: per as u64,
                taken,
                seen: 0,
                backlog: backlog.clone(),
            },
        );
        let sink = pipeline.add_sink("sink", CountingSink::new(sink_count.clone()));
        pipeline.link(src, fan).unwrap();
        pipeline.link(fan, watch).unwrap();
        pipeline.link(watch, sink).unwrap();

        let executor = Executor::with_config(ExecutorConfig::hybrid());
        tokio::time::timeout(
            std::time::Duration::from_secs(20),
            executor.run(&mut pipeline),
        )
        .await
        .expect("the pipeline ends")
        .unwrap();
        (
            sink_count.load(Ordering::Relaxed),
            backlog.load(Ordering::Relaxed),
        )
    }

    let (delivered, backlog) = run(200, 4).await;
    assert_eq!(delivered, 800, "every buffer arrives, the last ones too");
    assert!(
        backlog < 8,
        "the transform ran {backlog} buffers ahead of its reader: it was fed while it had output waiting"
    );

    // More from one input than a bridge holds.
    let (delivered, _) = run(3, 100).await;
    assert_eq!(delivered, 300);
}

/// #467: the RT thread flushes its elements when the stream ends, upstream
/// first, and what one gives up goes through the RT nodes after it — which
/// are flushed in turn. Two transforms that pair buffers up, one after the
/// other on the RT thread, each left with an odd one at the end.
#[tokio::test]
async fn test_the_rt_thread_flushes_its_elements_at_the_end() {
    use parallax::element::{Output, Transform};

    /// Hands buffers on two at a time; the odd one out leaves at `flush`.
    struct RtPairs(Vec<Buffer>);
    impl Transform for RtPairs {
        fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            self.0.push(buffer);
            if self.0.len() == 2 {
                Ok(Output::from(std::mem::take(&mut self.0)))
            } else {
                Ok(Output::none())
            }
        }
        fn flush(&mut self) -> Result<Output> {
            Ok(Output::from(std::mem::take(&mut self.0)))
        }
        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }

    async fn delivered(inputs: u64, stages: usize) -> u64 {
        let sink_count = Arc::new(AtomicU64::new(0));
        let mut pipeline = Pipeline::new();
        let mut last = pipeline.add_source("src", NullSource::new(inputs));
        for n in 0..stages {
            let stage = pipeline.add_transform(format!("pairs{n}"), RtPairs(Vec::new()));
            pipeline.link(last, stage).unwrap();
            last = stage;
        }
        let sink = pipeline.add_sink("sink", CountingSink::new(sink_count.clone()));
        pipeline.link(last, sink).unwrap();

        let executor = Executor::with_config(ExecutorConfig::hybrid());
        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            executor.run(&mut pipeline),
        )
        .await
        .expect("the pipeline ends")
        .unwrap();
        sink_count.load(Ordering::Relaxed)
    }

    assert_eq!(
        delivered(7, 1).await,
        7,
        "one RT node: its odd buffer leaves"
    );
    assert_eq!(delivered(7, 2).await, 7, "two: the second sees the first's");
    assert_eq!(delivered(9, 3).await, 9);
}

/// An RT transform that writes every buffer in place, and counts the ones
/// whose slot was shared, which it may not write (#541).
struct RtWriter {
    refused: Arc<AtomicU64>,
}

impl Transform for RtWriter {
    fn transform(&mut self, mut buffer: Buffer) -> Result<Output> {
        match buffer.as_bytes_mut() {
            Some(bytes) => bytes.iter_mut().for_each(|b| *b = b.wrapping_add(1)),
            None => {
                self.refused.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(Output::single(buffer))
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::rt_safe()
    }
}

/// What an RT node gives up at the end of the stream reaches the RT reader
/// after it as that reader's alone: the hand-out kept the buffer until the
/// reader had run, so the reader found it shared every time.
#[tokio::test]
async fn an_rt_reader_may_write_what_is_flushed_to_it() {
    /// Keeps every buffer until the end of the stream.
    struct RtHoldAll(Vec<Buffer>);
    impl Transform for RtHoldAll {
        fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            self.0.push(buffer);
            Ok(Output::none())
        }
        fn flush(&mut self) -> Result<Output> {
            Ok(Output::from(std::mem::take(&mut self.0)))
        }
        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }

    let refused = Arc::new(AtomicU64::new(0));
    let delivered = Arc::new(AtomicU64::new(0));
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(5));
    let hold = pipeline.add_transform("hold", RtHoldAll(Vec::new()));
    let rt = pipeline.add_transform(
        "rt",
        RtWriter {
            refused: refused.clone(),
        },
    );
    let sink = pipeline.add_sink("sink", CountingSink::new(delivered.clone()));
    pipeline.link(src, hold).unwrap();
    pipeline.link(hold, rt).unwrap();
    pipeline.link(rt, sink).unwrap();

    let executor = Executor::with_config(ExecutorConfig::hybrid());
    tokio::time::timeout(
        std::time::Duration::from_secs(10),
        executor.run(&mut pipeline),
    )
    .await
    .expect("the pipeline ends")
    .unwrap();
    assert_eq!(delivered.load(Ordering::Relaxed), 5);
    assert_eq!(
        refused.load(Ordering::Relaxed),
        0,
        "every flushed buffer was the reader's alone"
    );
}

/// A sink that fails mid-stream leaves the RT node's output bridge full with
/// nobody to empty it. The node holds its input back on a full bridge, so
/// this is the case that must not turn into a hang: the run ends with the
/// sink's error.
#[tokio::test]
async fn test_a_failed_sink_after_an_rt_node_ends_the_run() {
    use parallax::element::{AsyncSink, ConsumeContext};

    struct FailsAfter(u32);
    impl AsyncSink for FailsAfter {
        async fn consume(&mut self, _ctx: &ConsumeContext<'_>) -> Result<()> {
            if self.0 == 0 {
                return Err(parallax::error::Error::Element("the sink gave up".into()));
            }
            self.0 -= 1;
            Ok(())
        }
    }

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(100_000));
    let rt = pipeline.add_transform("rt", PassThrough::new());
    let sink = pipeline.add_async_sink("sink", FailsAfter(3));
    pipeline.link(src, rt).unwrap();
    pipeline.link(rt, sink).unwrap();

    let executor = Executor::with_config(ExecutorConfig::hybrid());
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        executor.run(&mut pipeline),
    )
    .await
    .expect("the run ends when its sink fails");
    assert!(result.is_err(), "the sink's error is the run's");
}

/// Test that PassThrough (RT-safe + low latency) runs in the RT thread
/// when the executor is in Hybrid mode.
#[tokio::test]
async fn test_passthrough_in_hybrid_mode() {
    let sink_count = Arc::new(AtomicU64::new(0));
    let num_buffers = 15u64;

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(num_buffers));
    let pt = pipeline.add_transform("pt", PassThrough::new());
    let sink = pipeline.add_sink("sink", CountingSink::new(sink_count.clone()));

    pipeline.link(src, pt).unwrap();
    pipeline.link(pt, sink).unwrap();

    let config = ExecutorConfig::hybrid();
    let executor = Executor::with_config(config);

    let result = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        executor.run(&mut pipeline).await
    })
    .await;

    match result {
        Ok(Ok(())) => {
            assert_eq!(
                sink_count.load(Ordering::Relaxed),
                num_buffers,
                "Sink should have received {} buffers",
                num_buffers
            );
        }
        Ok(Err(e)) => panic!("Pipeline error: {}", e),
        Err(_) => panic!("Pipeline timed out after 10 seconds"),
    }
}

// ============================================================================
// Test: Gain element in hybrid pipeline
// ============================================================================

#[tokio::test]
async fn test_gain_hybrid_pipeline() {
    let sink_count = Arc::new(AtomicU64::new(0));
    let num_buffers = 10u64;

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", AudioNullSource::new(num_buffers));
    let gain = pipeline.add_transform("gain", Gain::new(2.0));
    let sink = pipeline.add_sink("sink", CountingSink::new(sink_count.clone()));

    pipeline.link(src, gain).unwrap();
    pipeline.link(gain, sink).unwrap();

    // Gain declares is_rt_safe()=true with Low latency hint and CpuBound processing,
    // so auto_strategy should detect it as RT
    let config = ExecutorConfig {
        auto_strategy: true,
        ..Default::default()
    };
    let executor = Executor::with_config(config);

    let result = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        executor.run(&mut pipeline).await
    })
    .await;

    match result {
        Ok(Ok(())) => {
            assert_eq!(
                sink_count.load(Ordering::Relaxed),
                num_buffers,
                "Sink should have received {} buffers through Gain in hybrid mode",
                num_buffers
            );
        }
        Ok(Err(e)) => panic!("Pipeline error: {}", e),
        Err(_) => panic!("Pipeline timed out after 10 seconds"),
    }
}

// ============================================================================
// Test: Mixed pipeline — 3 async elements + 2 RT elements
// ============================================================================

#[tokio::test]
async fn test_mixed_async_rt_pipeline() {
    let async_count = Arc::new(AtomicU64::new(0));
    let rt1_count = Arc::new(AtomicU64::new(0));
    let rt2_count = Arc::new(AtomicU64::new(0));
    let sink_count = Arc::new(AtomicU64::new(0));
    let num_buffers = 10u64;

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(num_buffers));
    let async_elem = pipeline.add_transform(
        "async_filter",
        AsyncCounter::new("async_filter", async_count.clone()),
    );
    let rt1 = pipeline.add_transform("rt1", RtDoubler::new("rt1", rt1_count.clone()));
    let rt2 = pipeline.add_transform("rt2", RtDoubler::new("rt2", rt2_count.clone()));
    let sink = pipeline.add_sink("sink", CountingSink::new(sink_count.clone()));

    pipeline.link(src, async_elem).unwrap();
    pipeline.link(async_elem, rt1).unwrap();
    pipeline.link(rt1, rt2).unwrap();
    pipeline.link(rt2, sink).unwrap();

    let config = ExecutorConfig::hybrid();
    let executor = Executor::with_config(config);

    let result = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        executor.run(&mut pipeline).await
    })
    .await;

    match result {
        Ok(Ok(())) => {
            assert_eq!(
                async_count.load(Ordering::Relaxed),
                num_buffers,
                "Async element should have processed all buffers"
            );
            assert_eq!(
                rt1_count.load(Ordering::Relaxed),
                num_buffers,
                "RT1 should have processed all buffers"
            );
            assert_eq!(
                rt2_count.load(Ordering::Relaxed),
                num_buffers,
                "RT2 should have processed all buffers"
            );
            assert_eq!(
                sink_count.load(Ordering::Relaxed),
                num_buffers,
                "Sink should have received all buffers"
            );
        }
        Ok(Err(e)) => panic!("Pipeline error: {}", e),
        Err(_) => panic!("Pipeline timed out after 10 seconds"),
    }
}

// ============================================================================
// Test: RT thread is actually spawned (thread name check)
// ============================================================================

#[tokio::test]
async fn test_rt_thread_name() {
    use std::sync::Mutex;

    // We'll check that a thread named "parallax-rt-*" exists during execution
    let thread_found = Arc::new(Mutex::new(false));
    let thread_found_clone = thread_found.clone();

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(100));
    let rt_elem = pipeline.add_transform("rt", RtDoubler::new("rt", Arc::new(AtomicU64::new(0))));
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, rt_elem).unwrap();
    pipeline.link(rt_elem, sink).unwrap();

    let config = ExecutorConfig::hybrid();
    let executor = Executor::with_config(config);

    let handle = executor.start(&mut pipeline).unwrap();

    // Give the RT thread time to start
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    // Check /proc for threads with our naming pattern
    if let Ok(entries) = std::fs::read_dir("/proc/self/task") {
        for entry in entries.flatten() {
            if let Ok(comm) = std::fs::read_to_string(entry.path().join("comm")) {
                let comm = comm.trim();
                if comm.starts_with("parallax-rt") {
                    *thread_found_clone.lock().unwrap() = true;
                    break;
                }
            }
        }
    }

    // Abort to avoid waiting for all buffers
    handle.abort();

    assert!(
        *thread_found.lock().unwrap(),
        "Expected to find a thread named 'parallax-rt-*' in /proc/self/task"
    );
}

// ============================================================================
// Test: a sync transform is dispatched inline
// ============================================================================

#[test]
fn test_a_sync_transform_dispatches_inline() {
    use parallax::element::{DynAsyncElement, TransformAdapter};

    let passthrough = PassThrough::new();
    let adapter = DynAsyncElement::new_box(TransformAdapter::new(passthrough));

    // A sync author trait is called inline: that is the call the RT data
    // thread makes, with no runtime and no boxed future.
    assert!(
        adapter.dispatches_inline(),
        "a sync transform should be dispatched inline"
    );
}

// ============================================================================
// Test: Dependency setup in activations
// ============================================================================

#[tokio::test]
async fn test_dependency_setup() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(10));
    let rt1 = pipeline.add_transform("rt1", RtDoubler::new("rt1", Arc::new(AtomicU64::new(0))));
    let rt2 = pipeline.add_transform("rt2", RtDoubler::new("rt2", Arc::new(AtomicU64::new(0))));
    let sink = pipeline.add_sink("sink", NullSink::new());

    pipeline.link(src, rt1).unwrap();
    pipeline.link(rt1, rt2).unwrap();
    pipeline.link(rt2, sink).unwrap();

    let mut scheduler = RtScheduler::new(RtConfig::hybrid());
    let partition = scheduler.partition_graph(&pipeline).unwrap();
    scheduler.setup_activations(&partition).unwrap();
    scheduler.setup_dependencies(&partition, &pipeline).unwrap();

    // rt1 has 0 RT→RT dependencies (its input comes from async bridge, not an RT node)
    let rt1_activation = scheduler.get_activation(rt1).unwrap();
    assert_eq!(
        rt1_activation.required.load(Ordering::Relaxed),
        0,
        "rt1 should have 0 RT dependencies (bridge inputs are polled, not activation-tracked)"
    );

    // rt2 has 1 RT dependency (rt1) → required=1
    let rt2_activation = scheduler.get_activation(rt2).unwrap();
    assert_eq!(
        rt2_activation.required.load(Ordering::Relaxed),
        1,
        "rt2 should have 1 dependency (from rt1)"
    );
}

// ============================================================================
// Test: Auto-strategy detection
// ============================================================================

#[tokio::test]
async fn test_auto_strategy_detects_rt_elements() {
    let sink_count = Arc::new(AtomicU64::new(0));
    let rt_count = Arc::new(AtomicU64::new(0));
    let num_buffers = 5u64;

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(num_buffers));
    let rt_elem = pipeline.add_transform("rt", RtDoubler::new("rt", rt_count.clone()));
    let sink = pipeline.add_sink("sink", CountingSink::new(sink_count.clone()));

    pipeline.link(src, rt_elem).unwrap();
    pipeline.link(rt_elem, sink).unwrap();

    // Use auto_strategy — should detect the RT element and use hybrid
    let config = ExecutorConfig {
        auto_strategy: true,
        ..Default::default()
    };
    let executor = Executor::with_config(config);

    let result = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        executor.run(&mut pipeline).await
    })
    .await;

    match result {
        Ok(Ok(())) => {
            assert_eq!(rt_count.load(Ordering::Relaxed), num_buffers);
            assert_eq!(sink_count.load(Ordering::Relaxed), num_buffers);
        }
        Ok(Err(e)) => panic!("Pipeline error: {}", e),
        Err(_) => panic!("Pipeline timed out"),
    }
}

// ============================================================================
// Test: Pure async fallback (no RT elements)
// ============================================================================

#[tokio::test]
async fn test_hybrid_falls_back_to_async_when_no_rt() {
    let sink_count = Arc::new(AtomicU64::new(0));
    let num_buffers = 10u64;

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(num_buffers));
    let async_elem = pipeline.add_transform(
        "async_filter",
        AsyncCounter::new("async_filter", Arc::new(AtomicU64::new(0))),
    );
    let sink = pipeline.add_sink("sink", CountingSink::new(sink_count.clone()));

    pipeline.link(src, async_elem).unwrap();
    pipeline.link(async_elem, sink).unwrap();

    // Hybrid mode with no RT elements should fall back to pure async
    let config = ExecutorConfig::hybrid();
    let executor = Executor::with_config(config);

    let result = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        executor.run(&mut pipeline).await
    })
    .await;

    match result {
        Ok(Ok(())) => {
            assert_eq!(sink_count.load(Ordering::Relaxed), num_buffers);
        }
        Ok(Err(e)) => panic!("Pipeline error: {}", e),
        Err(_) => panic!("Pipeline timed out"),
    }
}

// ============================================================================
// Test: SchedulingMode::RealTime is actually applied (#6)
// ============================================================================

/// `RtConfig::realtime()` takes any RT-safe node, without also requiring a low
/// latency hint the way `hybrid()` does.
#[tokio::test]
async fn realtime_mode_takes_every_rt_safe_node() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(10));
    let rt_elem = pipeline.add_transform("rt", RtDoubler::new("rt", Arc::new(AtomicU64::new(0))));
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, rt_elem).unwrap();
    pipeline.link(rt_elem, sink).unwrap();

    let scheduler = RtScheduler::new(RtConfig::realtime());
    let partition = scheduler.partition_graph(&pipeline).unwrap();

    assert_eq!(partition.rt_nodes.len(), 1, "RT-safe filter belongs in RT");
    assert_eq!(partition.async_nodes.len(), 2, "source and sink stay async");
}

/// Regression for #6: `with_scheduling(RealTime)` alone must be enough.
///
/// The executor reads its partition from `RtConfig::mode`, which
/// `with_scheduling` does not touch — so before the fix, this configuration
/// left `rt.mode` at its `Async` default, every node was classified async, the
/// partition came back empty, and the pipeline silently ran fully async no
/// matter how many RT-safe elements it held. Nothing observable failed, which
/// is what made it a trap.
#[tokio::test]
async fn realtime_scheduling_does_not_need_rt_config_set_separately() {
    let rt_count = Arc::new(AtomicU64::new(0));
    let sink_count = Arc::new(AtomicU64::new(0));
    let num_buffers = 20;

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(num_buffers));
    let rt_elem = pipeline.add_transform("rt", RtDoubler::new("rt", rt_count.clone()));
    let sink = pipeline.add_sink("sink", CountingSink::new(sink_count.clone()));
    pipeline.link(src, rt_elem).unwrap();
    pipeline.link(rt_elem, sink).unwrap();

    // Note: only `scheduling` is set. `rt` is left at its default.
    let config = ExecutorConfig::default().with_scheduling(SchedulingMode::RealTime);
    let executor = Executor::with_config(config);

    let result = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        executor.run(&mut pipeline).await
    })
    .await;

    match result {
        Ok(Ok(())) => {
            assert_eq!(
                sink_count.load(Ordering::Relaxed),
                num_buffers,
                "every buffer should still reach the sink"
            );
            assert_eq!(
                rt_count.load(Ordering::Relaxed),
                num_buffers,
                "the RT element should have processed every buffer"
            );
        }
        Ok(Err(e)) => panic!("Pipeline error: {}", e),
        Err(_) => panic!("Pipeline timed out"),
    }
}

/// `RealTime` with nothing RT-safe to schedule still runs — it does not error.
///
/// The executor logs a warning and falls back to async. The doc comment on
/// `SchedulingMode::RealTime` used to claim non-RT-safe nodes "will cause an
/// error", which was never true; this pins the behaviour the docs now
/// describe.
#[tokio::test]
async fn realtime_with_no_rt_safe_nodes_still_runs() {
    let async_count = Arc::new(AtomicU64::new(0));
    let sink_count = Arc::new(AtomicU64::new(0));
    let num_buffers = 10;

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(num_buffers));
    // AsyncCounter reports default hints, i.e. not RT-safe.
    let filter =
        pipeline.add_transform("async_filter", AsyncCounter::new("f", async_count.clone()));
    let sink = pipeline.add_sink("sink", CountingSink::new(sink_count.clone()));
    pipeline.link(src, filter).unwrap();
    pipeline.link(filter, sink).unwrap();

    let config = ExecutorConfig::default().with_scheduling(SchedulingMode::RealTime);
    let executor = Executor::with_config(config);

    let result = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        executor.run(&mut pipeline).await
    })
    .await;

    match result {
        Ok(Ok(())) => {
            assert_eq!(sink_count.load(Ordering::Relaxed), num_buffers);
            assert_eq!(async_count.load(Ordering::Relaxed), num_buffers);
        }
        Ok(Err(e)) => panic!("RealTime with no RT-safe node must fall back, not error: {e}"),
        Err(_) => panic!("Pipeline timed out"),
    }
}

// ============================================================================
// Test: ManualDriver gated processing
// ============================================================================

/// Verify that the RT data thread only processes when the driver fires.
///
/// This uses `spawn_data_thread` directly with a ManualDriver's eventfd,
/// pushes buffers into the input bridge, fires the driver a specific number
/// of times, and verifies the output bridge receives the expected data.
#[test]
fn test_manual_driver_gated_processing() {
    use parallax::buffer::MemoryHandle;
    use parallax::memory::SharedArena;
    use parallax::metadata::Metadata;
    use parallax::pipeline::rt_scheduler::spawn_data_thread;
    use parallax::pipeline::{AsyncRtBridge, BridgeConfig, DriverConfig, ManualDriver};
    use std::collections::HashMap;

    let arena = SharedArena::new(1024, 64).unwrap();

    // Build a pipeline to get valid NodeIds, then extract the RT element
    let mut pipeline = Pipeline::new();
    let _src = pipeline.add_source("src", NullSource::new(100));
    let rt_node = pipeline.add_transform("rt", PassThrough::new());
    let _sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(_src, rt_node).unwrap();
    pipeline.link(rt_node, _sink).unwrap();

    // Extract the RT element from the pipeline
    let node = pipeline.get_node_mut(rt_node).unwrap();
    let element = node.take_element().unwrap();

    let mut elements = HashMap::new();
    elements.insert(rt_node, element);

    // Create activation record (0 RT deps — input comes from bridge)
    let activation = Arc::new(ActivationRecord::new().unwrap());
    activation.set_required(0);
    let mut activations = HashMap::new();
    activations.insert(rt_node, activation);

    // Create input and output bridges
    let input_bridge = Arc::new(AsyncRtBridge::new(BridgeConfig::with_capacity(16)).unwrap());
    let output_bridge = Arc::new(AsyncRtBridge::new(BridgeConfig::with_capacity(16)).unwrap());

    let mut input_bridges = HashMap::new();
    input_bridges.insert(rt_node, vec![input_bridge.clone()]);
    let mut output_bridges = HashMap::new();
    output_bridges.insert(rt_node, vec![output_bridge.clone()]);

    // Create driver
    let driver = ManualDriver::new(DriverConfig::default()).unwrap();
    let driver_trigger = driver.eventfd().clone();

    // Spawn the data thread
    let handle = spawn_data_thread(
        "test-manual-driver".to_string(),
        RtConfig::hybrid(),
        vec![rt_node],
        activations,
        elements,
        input_bridges,
        output_bridges,
        HashMap::new(), // no downstream RT nodes
        driver_trigger,
        parallax::pipeline::RtReport::detached(),
    )
    .unwrap();

    // Push 5 buffers into the input bridge
    for i in 0..5u64 {
        let slot = arena.acquire().unwrap();
        let mem_handle = MemoryHandle::with_len(slot, 64);
        let buffer = Buffer::new(mem_handle, Metadata::from_sequence(i));
        input_bridge.try_push(buffer).unwrap();
    }

    // Before firing the driver, output should be empty
    assert!(
        output_bridge.is_empty(),
        "Output bridge should be empty before driver fires"
    );

    // Wait for the data thread to reach `want` buffers, or give up.
    //
    // A fixed sleep per cycle is what made this test flaky: it asserted that
    // the RT thread gets scheduled inside 10 ms, which on a loaded runner it
    // does not, and CI failed with "got 1" while nothing was wrong. What is
    // under test is that each trigger yields one cycle, not how promptly the
    // scheduler runs it — so wait on the count and let a busy machine take
    // longer.
    let settle = |want: usize| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while output_bridge.len() < want && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };

    // Fire the driver exactly 3 times — each cycle should process one buffer.
    //
    // One trigger at a time, each awaited: the trigger is an eventfd, and
    // firing three back-to-back lets the wakeups coalesce into fewer cycles.
    for n in 1..=3 {
        driver.trigger().unwrap();
        settle(n);
    }

    // Should have ~3 buffers in output (one per cycle)
    let output_count = output_bridge.len();
    assert!(
        (2..=4).contains(&output_count),
        "Expected ~3 buffers in output after 3 driver cycles, got {output_count}"
    );

    // Fire 2 more times to drain remaining
    for n in 4..=5 {
        driver.trigger().unwrap();
        settle(n);
    }

    // Now signal EOS on input bridge and fire driver to let thread notice.
    // Nothing more reaches the output, so there is no count to wait on — the
    // `join` below is what actually proves the thread saw it.
    input_bridge.signal_eos();
    driver.trigger().unwrap();

    // Drain remaining output and count total
    let mut total = 0;
    while output_bridge.try_pop().is_some() {
        total += 1;
    }
    assert_eq!(total, 5, "All 5 buffers should have been processed");

    // Stop the data thread
    handle.signal_stop();
    // Fire driver once more to unblock the thread's wait
    // (ignore error if eventfd was already consumed)
    let _ = driver.trigger();
    handle.join().unwrap();

    // Verify driver stats
    let stats = driver.stats();
    assert!(
        stats.cycles >= 6,
        "Expected at least 6 driver cycles, got {}",
        stats.cycles
    );
}

// ============================================================================
// Test: RT processing is allocation-free
// ============================================================================

/// Verify that the inline call the RT data thread makes on an RT-safe
/// transform (`process_inline`) does not allocate.
///
/// This uses the tracking allocator to count heap allocations during
/// that call for PassThrough, Gain and a test doubler.
#[test]
fn test_rt_processing_allocation_free() {
    use parallax::buffer::MemoryHandle;
    use parallax::element::{DynAsyncElement, TransformAdapter};
    use parallax::memory::SharedArena;
    use parallax::metadata::Metadata;

    // Use 512 slots: each test section does 1 warmup + 50 iterations,
    // and slots require reclaim() to reuse after drop.
    let arena = SharedArena::new(1024, 512).unwrap();

    // --- Test PassThrough ---
    {
        let passthrough = PassThrough::new();
        let mut adapter = DynAsyncElement::new_box(TransformAdapter::new(passthrough));
        assert!(adapter.dispatches_inline());

        // Warm up: first call may do lazy initialization
        let slot = arena.acquire().unwrap();
        let handle = MemoryHandle::with_len(slot, 64);
        let warmup = Buffer::new(handle, Metadata::from_sequence(0));
        let _ = adapter.process_inline(Some(warmup));

        // Now measure: process 50 buffers and count allocations
        let start = start_alloc_tracking();
        for i in 1..=50u64 {
            let slot = arena.acquire().unwrap();
            let handle = MemoryHandle::with_len(slot, 64);
            let buffer = Buffer::new(handle, Metadata::from_sequence(i));
            let result = adapter.process_inline(Some(buffer));
            assert!(result.is_ok());
            drop(result);
        }
        let allocs = stop_alloc_tracking(start);

        assert_eq!(
            allocs, 0,
            "PassThrough's inline call allocated {} times in 50 calls (expected 0)",
            allocs
        );
    }

    // --- Test Gain ---
    {
        use parallax::format::{AudioFormat, MediaFormat, SampleFormat};

        // Gain requires per-buffer AudioRaw metadata (#159); the stamp is a
        // Copy struct inside the enum, so it must not cost an allocation —
        // that is part of what this test now guards.
        let audio_meta = |seq: u64| {
            let mut m = Metadata::from_sequence(seq);
            m.format = Some(MediaFormat::AudioRaw(AudioFormat::new(
                48_000,
                2,
                SampleFormat::F32Le,
            )));
            m
        };

        let gain = Gain::new(2.0);
        let mut adapter = DynAsyncElement::new_box(TransformAdapter::new(gain));
        assert!(adapter.dispatches_inline());

        // Warm up
        let slot = arena.acquire().unwrap();
        let handle = MemoryHandle::with_len(slot, 64);
        let warmup = Buffer::new(handle, audio_meta(0));
        let _ = adapter.process_inline(Some(warmup));

        // Measure
        let start = start_alloc_tracking();
        for i in 1..=50u64 {
            let slot = arena.acquire().unwrap();
            let handle = MemoryHandle::with_len(slot, 64);
            let buffer = Buffer::new(handle, audio_meta(i));
            let result = adapter.process_inline(Some(buffer));
            assert!(result.is_ok());
            drop(result);
        }
        let allocs = stop_alloc_tracking(start);

        assert_eq!(
            allocs, 0,
            "Gain's inline call allocated {} times in 50 calls (expected 0)",
            allocs
        );
    }

    // --- Test RtDoubler (custom RT element) ---
    {
        let doubler = RtDoubler::new("test", Arc::new(AtomicU64::new(0)));
        let mut adapter = DynAsyncElement::new_box(TransformAdapter::new(doubler));
        assert!(adapter.dispatches_inline());

        // Warm up
        let slot = arena.acquire().unwrap();
        let handle = MemoryHandle::with_len(slot, 64);
        let warmup = Buffer::new(handle, Metadata::from_sequence(0));
        let _ = adapter.process_inline(Some(warmup));

        // Measure
        let start = start_alloc_tracking();
        for i in 1..=50u64 {
            let slot = arena.acquire().unwrap();
            let handle = MemoryHandle::with_len(slot, 64);
            let buffer = Buffer::new(handle, Metadata::from_sequence(i));
            let result = adapter.process_inline(Some(buffer));
            assert!(result.is_ok());
            drop(result);
        }
        let allocs = stop_alloc_tracking(start);

        assert_eq!(
            allocs, 0,
            "RtDoubler's inline call allocated {} times in 50 calls (expected 0)",
            allocs
        );
    }
}

/// #756: a hybrid pipeline in the error state starts nothing. `start()`
/// used to spawn the tasks, the RT thread and the task that drives it
/// before `activate()` refused the state, and nothing held a handle to the
/// driver task: an interval loop that never ends. The RT element had gone
/// to the thread, so the pipeline could not be started again.
#[tokio::test(flavor = "current_thread")]
async fn test_a_hybrid_start_in_the_error_state_spawns_nothing() {
    let rt_count = Arc::new(AtomicU64::new(0));
    let sink_count = Arc::new(AtomicU64::new(0));
    let num_buffers = 20u64;

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(num_buffers));
    let rt_elem = pipeline.add_transform("rt", RtDoubler::new("rt", rt_count.clone()));
    let sink = pipeline.add_sink("sink", CountingSink::new(sink_count.clone()));
    pipeline.link(src, rt_elem).unwrap();
    pipeline.link(rt_elem, sink).unwrap();
    pipeline.set_error();

    let executor = Executor::with_config(ExecutorConfig::hybrid());
    assert!(executor.start(&mut pipeline).is_err());
    // Time for a task that had been spawned to run, and to end if it can.
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    assert_eq!(
        tokio::runtime::Handle::current()
            .metrics()
            .num_alive_tasks(),
        0,
        "a task outlived the refused start"
    );
    assert!(
        pipeline.get_element::<RtDoubler>("rt").is_some(),
        "the RT element was taken out of the pipeline"
    );

    // Suspended, it starts, and runs the whole stream through the RT thread.
    pipeline.suspend().unwrap();
    tokio::time::timeout(
        std::time::Duration::from_secs(10),
        executor.run(&mut pipeline),
    )
    .await
    .expect("the recovered pipeline never finished")
    .unwrap();
    assert_eq!(rt_count.load(Ordering::Relaxed), num_buffers);
    assert_eq!(sink_count.load(Ordering::Relaxed), num_buffers);
}

/// A source and a sink that go to the RT thread in every mode but `Async`,
/// and the count of what reaches the sink.
fn rt_safe_pipeline() -> (Pipeline, Arc<AtomicU64>) {
    let seen = Arc::new(AtomicU64::new(0));
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "src",
        RtSource(parallax::memory::SharedArena::new(64, 16).unwrap()),
    );
    let sink = pipeline.add_sink("sink", RtSink(Arc::clone(&seen), Arc::default()));
    pipeline.link(src, sink).unwrap();
    (pipeline, seen)
}

/// Run the pipeline until something has reached its sink, then stop it.
async fn run_a_little(executor: &Executor, pipeline: &mut Pipeline, seen: &AtomicU64) {
    let handle = executor.start(pipeline).unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while seen.load(Ordering::Relaxed) == 0 {
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
        handle.stop();
        handle.wait().await
    })
    .await
    .expect("the run delivers, and ends when stopped")
    .unwrap();
}

/// #798: a run moves the elements out of the pipeline, so one that has run
/// is refused a second start, and before the start does anything: after a
/// `suspend()` it used to prepare the empty pipeline, and to say so on the
/// bus, before it came to the first missing element.
#[tokio::test]
async fn test_a_pipeline_that_has_run_is_not_started_again() {
    use parallax::pipeline::PipelineState;

    for mode in [
        SchedulingMode::RealTime,
        SchedulingMode::Hybrid,
        SchedulingMode::Async,
    ] {
        let (mut pipeline, seen) = rt_safe_pipeline();
        let mut bus = pipeline.take_bus().unwrap();
        let executor = Executor::with_config(ExecutorConfig::default().with_scheduling(mode));
        run_a_little(&executor, &mut pipeline, &seen).await;

        // As the run left it, and in the two states below that one.
        for state in [
            PipelineState::Running,
            PipelineState::Idle,
            PipelineState::Suspended,
        ] {
            match state {
                PipelineState::Idle => pipeline.pause().unwrap(),
                PipelineState::Suspended => pipeline.suspend().unwrap(),
                _ => {}
            }
            assert_eq!(pipeline.state(), state);
            while bus.poll().is_some() {}

            let Err(e) = executor.start(&mut pipeline) else {
                panic!("{mode:?}, {state:?}: a second start was accepted");
            };
            assert_eq!(
                pipeline.state(),
                state,
                "{mode:?}: a refused start moved it"
            );
            let said = bus.poll();
            assert!(said.is_none(), "{mode:?}, {state:?}: posted {said:?}");
            let e = e.to_string();
            assert!(
                e.contains("'src'") && e.contains("earlier start()"),
                "{mode:?}, {state:?}: {e}"
            );
        }
    }
}

/// The documented `prepare()`, `activate()` and then a run: the pipeline is
/// `Running` before `start()`, with every element still in it.
#[tokio::test]
async fn test_an_activated_pipeline_runs() {
    for mode in [SchedulingMode::Async, SchedulingMode::RealTime] {
        let (mut pipeline, seen) = rt_safe_pipeline();
        pipeline.prepare().unwrap();
        pipeline.activate().unwrap();
        let executor = Executor::with_config(ExecutorConfig::default().with_scheduling(mode));
        run_a_little(&executor, &mut pipeline, &seen).await;
    }
}

/// #859: a hybrid run whose handle is dropped leaves no task behind: the one
/// that drives the RT thread is an interval loop that never ends by itself.
#[tokio::test(flavor = "current_thread")]
async fn test_a_dropped_hybrid_handle_stops_the_rt_driver() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(5));
    let rt_elem = pipeline.add_transform("rt", RtDoubler::new("rt", Arc::new(AtomicU64::new(0))));
    let sink = pipeline.add_sink("sink", CountingSink::new(Arc::new(AtomicU64::new(0))));
    pipeline.link(src, rt_elem).unwrap();
    pipeline.link(rt_elem, sink).unwrap();
    let handle = Executor::with_config(ExecutorConfig::hybrid())
        .start(&mut pipeline)
        .unwrap();
    let alive = || {
        tokio::runtime::Handle::current()
            .metrics()
            .num_alive_tasks()
    };
    assert!(alive() > 0);
    drop(handle);

    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while alive() > 0 {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("a task outlived the dropped handle");
}

/// #480: an element that fails on the RT thread ends the run with its error,
/// as it would from a task — it used to be a log line, and the run ended as
/// a clean end of stream.
#[tokio::test]
async fn test_an_error_on_the_rt_thread_ends_the_run() {
    use parallax::pipeline::EndReason;

    /// Passes three buffers, then fails.
    struct FailsOnTheFourth(u32);
    impl Transform for FailsOnTheFourth {
        fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            self.0 += 1;
            if self.0 == 4 {
                return Err(parallax::error::Error::Element("the fourth buffer".into()));
            }
            Ok(Output::from(buffer))
        }
        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(1000));
    let bad = pipeline.add_transform("bad", FailsOnTheFourth(0));
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, bad).unwrap();
    pipeline.link(bad, sink).unwrap();

    let executor = Executor::with_config(ExecutorConfig::hybrid());
    let handle = executor.start(&mut pipeline).unwrap();
    let ended = handle.ended();
    let reason = tokio::time::timeout(std::time::Duration::from_secs(10), ended)
        .await
        .expect("the run ends");
    match reason {
        EndReason::Error(error) => {
            assert!(
                error.message().contains("the fourth buffer"),
                "the element's own error: {error:?}"
            );
            assert_eq!(error.node(), Some("bad"), "attributed to the element");
        }
        other => panic!("the run ended as {other:?}, not with the element's error"),
    }
    let _ = tokio::time::timeout(std::time::Duration::from_secs(10), handle.wait())
        .await
        .expect("and winds down");
}

/// #480: a sink on the RT thread is told how the run ended, once, as a sink
/// in a task is.
#[tokio::test]
async fn test_a_sink_on_the_rt_thread_gets_its_finish() {
    use parallax::element::{ConsumeContext, Sink};
    use parallax::pipeline::EndReason;
    use std::sync::Mutex;

    struct RtSink {
        seen: Arc<AtomicU64>,
        goodbyes: Arc<Mutex<Vec<EndReason>>>,
    }
    impl Sink for RtSink {
        fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
            self.seen.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        fn finish(&mut self, reason: EndReason) -> Result<()> {
            self.goodbyes.lock().unwrap().push(reason);
            Ok(())
        }
        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }

    let seen = Arc::new(AtomicU64::new(0));
    let goodbyes = Arc::new(Mutex::new(Vec::new()));
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(50));
    let sink = pipeline.add_sink(
        "sink",
        RtSink {
            seen: seen.clone(),
            goodbyes: goodbyes.clone(),
        },
    );
    pipeline.link(src, sink).unwrap();

    let executor = Executor::with_config(ExecutorConfig::hybrid());
    tokio::time::timeout(
        std::time::Duration::from_secs(10),
        executor.run(&mut pipeline),
    )
    .await
    .expect("the pipeline ends")
    .unwrap();

    let goodbyes = goodbyes.lock().unwrap();
    assert_eq!(goodbyes.len(), 1, "one goodbye: {goodbyes:?}");
    assert!(matches!(goodbyes[0], EndReason::Eos), "{goodbyes:?}");
    assert_eq!(
        seen.load(Ordering::Relaxed),
        50,
        "after every buffer: the tasks ending does not cut the thread's tail"
    );
}

/// The data thread hands a source no buffer: it brings its own.
struct RtSource(parallax::memory::SharedArena);
impl parallax::element::Source for RtSource {
    fn produce(
        &mut self,
        _ctx: &mut parallax::element::ProduceContext,
    ) -> Result<parallax::element::ProduceResult> {
        self.0.reclaim();
        let Some(mut slot) = self.0.acquire() else {
            return Ok(parallax::element::ProduceResult::WouldBlock);
        };
        slot.data_mut()[..8].fill(7);
        Ok(parallax::element::ProduceResult::OwnBuffer(Buffer::new(
            parallax::buffer::MemoryHandle::with_len(slot, 8),
            parallax::metadata::Metadata::default(),
        )))
    }
    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::rt_safe()
    }
}

/// Counts what it consumes and records each goodbye.
struct RtSink(
    Arc<AtomicU64>,
    Arc<std::sync::Mutex<Vec<parallax::pipeline::EndReason>>>,
);
impl parallax::element::Sink for RtSink {
    fn consume(&mut self, _ctx: &parallax::element::ConsumeContext) -> Result<()> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn finish(&mut self, reason: parallax::pipeline::EndReason) -> Result<()> {
        self.1.lock().unwrap().push(reason);
        Ok(())
    }
    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::rt_safe()
    }
}

/// #480: a data thread with no input bridge — its source is on it — runs
/// until its source ends or the run stops it, and a clean stop is not an
/// abort: the sink there is told `Eos`, and after an `abort()` `Aborted`.
#[tokio::test]
async fn test_a_fully_rt_sink_is_told_how_the_run_was_stopped() {
    use parallax::pipeline::EndReason;
    use std::sync::Mutex;

    async fn goodbyes(abort: bool) -> Vec<EndReason> {
        let seen = Arc::new(AtomicU64::new(0));
        let said = Arc::new(Mutex::new(Vec::new()));
        let mut pipeline = Pipeline::new();
        let src = pipeline.add_source(
            "src",
            RtSource(parallax::memory::SharedArena::new(64, 16).unwrap()),
        );
        let sink = pipeline.add_sink("sink", RtSink(seen.clone(), said.clone()));
        pipeline.link(src, sink).unwrap();

        let config = ExecutorConfig::default().with_scheduling(SchedulingMode::RealTime);
        let handle = Executor::with_config(config).start(&mut pipeline).unwrap();
        // Until the thread has run the sink, so the test is about a live one.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while seen.load(Ordering::Relaxed) == 0 && std::time::Instant::now() < deadline {
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
        assert!(
            seen.load(Ordering::Relaxed) > 0,
            "the RT thread runs the sink"
        );
        let ended = async {
            if abort {
                handle.abort_and_wait().await;
            } else {
                // The source never ends by itself: a cooperative stop ends
                // it, and what is in flight still reaches the sink.
                handle.stop();
                let _ = handle.wait().await;
            }
        };
        tokio::time::timeout(std::time::Duration::from_secs(10), ended)
            .await
            .expect("the run winds down");
        let said = said.lock().unwrap();
        said.clone()
    }

    let clean = goodbyes(false).await;
    assert_eq!(clean.len(), 1, "{clean:?}");
    assert!(matches!(clean[0], EndReason::Eos), "{clean:?}");

    let cut = goodbyes(true).await;
    assert_eq!(cut.len(), 1, "{cut:?}");
    assert!(matches!(cut[0], EndReason::Aborted), "{cut:?}");
}

/// #514: an abort that a data thread sees as a stop is still an abort.
///
/// `abort()` raises the cut and the stop before it tells the thread to stop,
/// so a tick can land in between. That tick used to read the stop as a
/// cooperative one: it ended the sources, flushed, and told the sink `Eos` —
/// a flake in the test above, once in CI. Here the window is held open: the
/// flags go up, the tick comes, and only then is the thread stopped.
#[test]
fn test_an_abort_seen_between_its_flags_and_the_thread_stop_is_an_abort() {
    use parallax::pipeline::rt_scheduler::spawn_data_thread;
    use parallax::pipeline::{DriverConfig, EndReason, ManualDriver, RtReport};
    use std::collections::HashMap;
    use std::sync::Mutex;

    let seen = Arc::new(AtomicU64::new(0));
    let said = Arc::new(Mutex::new(Vec::new()));
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "src",
        RtSource(parallax::memory::SharedArena::new(64, 16).unwrap()),
    );
    let sink = pipeline.add_sink("sink", RtSink(seen.clone(), said.clone()));
    pipeline.link(src, sink).unwrap();
    let mut elements = HashMap::new();
    for id in [src, sink] {
        let element = pipeline.get_node_mut(id).unwrap().take_element().unwrap();
        elements.insert(id, element);
    }
    let mut activations = HashMap::new();
    for (id, deps) in [(src, 0), (sink, 1)] {
        let activation = Arc::new(ActivationRecord::new().unwrap());
        activation.set_required(deps);
        activations.insert(id, activation);
    }

    let stop = Arc::new(AtomicBool::new(false));
    let cut = Arc::new(AtomicBool::new(false));
    let outcome = Arc::new(Mutex::new(None::<EndReason>));
    // `RtReport` is `#[non_exhaustive]` (#648): built from `detached()`.
    let mut report = RtReport::detached();
    report.outcome = {
        let outcome = outcome.clone();
        Box::new(move || outcome.lock().unwrap().clone())
    };
    report.stop = stop.clone();
    report.cut = cut.clone();
    let driver = ManualDriver::new(DriverConfig::default()).unwrap();
    let handle = spawn_data_thread(
        "test-abort-window".to_string(),
        RtConfig::hybrid(),
        vec![src, sink],
        activations,
        elements,
        HashMap::new(),
        HashMap::new(),
        HashMap::from([(src, vec![sink])]),
        driver.eventfd().clone(),
        report,
    )
    .unwrap();

    // A live run first: ticks until the sink has consumed something.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while seen.load(Ordering::Relaxed) == 0 && std::time::Instant::now() < deadline {
        driver.trigger().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(seen.load(Ordering::Relaxed) > 0, "the thread runs the sink");

    // What `PipelineHandle::cut` does, in its order, then a tick before the
    // thread's own stop.
    *outcome.lock().unwrap() = Some(EndReason::Aborted);
    cut.store(true, Ordering::Release);
    stop.store(true, Ordering::Release);
    driver.trigger().unwrap();
    // The thread ends on that tick, by itself; give it the time to, then
    // stop it (as `cut` does) in case it has not.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while said.lock().unwrap().is_empty() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    handle.signal_stop();
    let _ = driver.trigger();
    handle.join().unwrap();

    let said = said.lock().unwrap();
    assert_eq!(said.len(), 1, "one goodbye: {said:?}");
    assert!(matches!(said[0], EndReason::Aborted), "{said:?}");
}

/// Keeps what it is given, then gives up `gives` buffers when the stream
/// ends, once `open` is raised. On the RT thread.
struct RtHoarder {
    first: Option<Buffer>,
    gives: usize,
    flushing: Arc<AtomicBool>,
    open: Arc<AtomicBool>,
}
impl Transform for RtHoarder {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        self.first.get_or_insert(buffer);
        Ok(Output::None)
    }
    fn flush(&mut self) -> Result<Output> {
        self.flushing.store(true, Ordering::Release);
        while !self.open.load(Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let buffer = self.first.take().expect("the stream had a buffer");
        Ok(Output::from(vec![buffer; self.gives]))
    }
    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::rt_safe()
    }
}

/// Passes buffers on, counting them, and says when it is flushed.
struct RtTail {
    seen: Arc<AtomicU64>,
    flushed: Arc<AtomicBool>,
}
impl Transform for RtTail {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        self.seen.fetch_add(1, Ordering::Release);
        Ok(Output::from(buffer))
    }
    fn flush(&mut self) -> Result<Output> {
        self.flushed.store(true, Ordering::Release);
        Ok(Output::None)
    }
    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::rt_safe()
    }
}

/// Takes one buffer and waits for ever in it, in a task. Says when it has
/// been dropped, which an abort does after it has raised the cut.
struct StuckSink {
    taken: Arc<AtomicU64>,
    dropped: Arc<AtomicBool>,
}
impl parallax::element::AsyncSink for StuckSink {
    async fn consume(&mut self, _ctx: &parallax::element::ConsumeContext<'_>) -> Result<()> {
        self.taken.fetch_add(1, Ordering::Release);
        std::future::pending().await
    }
}
impl Drop for StuckSink {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Release);
    }
}

async fn until(flag: impl Fn() -> bool, what: &str) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !flag() {
        assert!(std::time::Instant::now() < deadline, "timed out: {what}");
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
}

/// #795: an abort that lands while the RT thread is at the end of its
/// stream ends it there. The thread looked at the cut only before it fed a
/// sink of its own, so one that fed tasks went on delivering and flushing,
/// and waited out `end_of_stream_drain` for room in a bridge whose reader
/// the abort had cancelled, with `abort_and_wait()` waiting on the thread.
///
/// The drain is far above the bound asserted, so a slow machine does not
/// fail this and a thread that waits it out does.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_abort_inside_the_end_of_the_stream_does_not_wait_out_the_drain() {
    use std::time::{Duration, Instant};

    const DRAIN: Duration = Duration::from_secs(20);
    const BOUND: Duration = Duration::from_secs(8);

    /// Where the abort finds the thread: inside an element's flush, or
    /// waiting for room in the bridge with what the flush gave up.
    async fn run(inside_the_flush: bool) -> (Duration, u64, u64, bool) {
        let flushing = Arc::new(AtomicBool::new(false));
        let open = Arc::new(AtomicBool::new(!inside_the_flush));
        let seen = Arc::new(AtomicU64::new(0));
        let flushed = Arc::new(AtomicBool::new(false));
        let taken = Arc::new(AtomicU64::new(0));
        let dropped = Arc::new(AtomicBool::new(false));

        let mut pipeline = Pipeline::new();
        let src = pipeline.add_source("src", NullSource::new(1));
        let hoarder = pipeline.add_transform(
            "hoarder",
            RtHoarder {
                first: None,
                gives: 8,
                flushing: flushing.clone(),
                open: open.clone(),
            },
        );
        let tail = pipeline.add_transform(
            "tail",
            RtTail {
                seen: seen.clone(),
                flushed: flushed.clone(),
            },
        );
        let sink = pipeline.add_async_sink(
            "sink",
            StuckSink {
                taken: taken.clone(),
                dropped: dropped.clone(),
            },
        );
        pipeline.link(src, hoarder).unwrap();
        pipeline.link(hoarder, tail).unwrap();
        pipeline.link(tail, sink).unwrap();

        let mut config = ExecutorConfig::hybrid();
        config.rt.bridge_capacity = 2;
        config.rt.end_of_stream_drain = DRAIN;
        let handle = Executor::with_config(config).start(&mut pipeline).unwrap();

        if inside_the_flush {
            until(|| flushing.load(Ordering::Acquire), "the flush").await;
        } else {
            // One buffer in the sink and two in the bridge: the fourth is
            // the one the thread has to wait with.
            until(
                || taken.load(Ordering::Acquire) == 1 && seen.load(Ordering::Acquire) == 4,
                "the bridge to fill",
            )
            .await;
        }

        // The abort joins the thread, which blocks the task it is called
        // from, so the flush is let go from a thread of its own, once the
        // cut is up: the sink is dropped after that.
        let opener = std::thread::spawn({
            let (open, dropped) = (open.clone(), dropped.clone());
            move || {
                let deadline = Instant::now() + Duration::from_secs(10);
                while !dropped.load(Ordering::Acquire) && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(1));
                }
                open.store(true, Ordering::Release);
                dropped.load(Ordering::Acquire)
            }
        });
        let start = Instant::now();
        handle.abort_and_wait().await;
        let took = start.elapsed();
        assert!(opener.join().unwrap(), "the abort cancelled the sink");
        (
            took,
            seen.load(Ordering::Acquire),
            taken.load(Ordering::Acquire),
            flushed.load(Ordering::Acquire),
        )
    }

    let (took, seen, taken, flushed) = run(true).await;
    assert!(took < BOUND, "the abort waited {took:?} inside a flush");
    assert_eq!(seen, 0, "what the flush gave up was not handed on");
    assert_eq!(taken, 0, "and nothing reached the sink");
    assert!(!flushed, "the element after it was not flushed");

    let (took, seen, taken, flushed) = run(false).await;
    assert!(took < BOUND, "the abort waited {took:?} on a full bridge");
    assert_eq!(seen, 4, "nothing was handed on after the abort");
    assert_eq!(taken, 1, "and nothing more reached the sink");
    assert!(!flushed, "the element after it was not flushed");
}

/// #795: an abort inside the very last flush, one that gives up nothing, is
/// an abort too. No step is left after it to see the cut, so the sinks on
/// the thread heard `Eos` for a run that was `Aborted`.
///
/// The thread is driven by hand for the order of its nodes: the flush that
/// the abort lands in has to be the last.
#[test]
fn an_abort_inside_the_last_flush_is_no_end_of_the_stream() {
    use parallax::pipeline::rt_bridge::{BridgeConfig, shared_bridge};
    use parallax::pipeline::rt_scheduler::spawn_data_thread;
    use parallax::pipeline::{DriverConfig, EndReason, ManualDriver, RtReport};
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// Is aborted while it is being flushed.
    struct CutInFlush(Arc<AtomicBool>);
    impl Transform for CutInFlush {
        fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            Ok(Output::from(buffer))
        }
        fn flush(&mut self) -> Result<Output> {
            self.0.store(true, Ordering::Release);
            Ok(Output::None)
        }
        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }

    let cut = Arc::new(AtomicBool::new(false));
    let said = Arc::new(Mutex::new(Vec::new()));
    let mut pipeline = Pipeline::new();
    let sink = pipeline.add_sink("sink", RtSink(Arc::new(AtomicU64::new(0)), said.clone()));
    let last = pipeline.add_transform("last", CutInFlush(cut.clone()));
    let mut elements = HashMap::new();
    let mut activations = HashMap::new();
    let mut inputs = HashMap::new();
    for id in [sink, last] {
        let element = pipeline.get_node_mut(id).unwrap().take_element().unwrap();
        elements.insert(id, element);
        activations.insert(id, Arc::new(ActivationRecord::new().unwrap()));
        let bridge = shared_bridge(BridgeConfig::default()).unwrap();
        bridge.signal_eos();
        inputs.insert(id, vec![bridge]);
    }
    let output = shared_bridge(BridgeConfig::default()).unwrap();

    let mut report = RtReport::detached();
    report.outcome = Box::new(|| Some(EndReason::Aborted));
    report.cut = cut.clone();
    let driver = ManualDriver::new(DriverConfig::default()).unwrap();
    let handle = spawn_data_thread(
        "test-abort-last".to_string(),
        RtConfig::hybrid(),
        vec![sink, last],
        activations,
        elements,
        inputs,
        HashMap::from([(last, vec![output.clone()])]),
        HashMap::new(),
        driver.eventfd().clone(),
        report,
    )
    .unwrap();
    driver.trigger().unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while said.lock().unwrap().is_empty() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    handle.signal_stop();
    handle.join().unwrap();

    assert!(cut.load(Ordering::Acquire), "the last node was flushed");
    let said = said.lock().unwrap();
    assert_eq!(said.len(), 1, "one goodbye: {said:?}");
    assert!(matches!(said[0], EndReason::Aborted), "{said:?}");
    assert!(
        !output.is_eos(),
        "the reader was told of an end of the stream"
    );
}

/// #795: what an abort cuts short on the RT thread is not the end of the
/// stream for the sink in a task behind it. The thread ended its bridges
/// however it came to stop, and a sink inside `consume` at the abort found
/// its bridge empty and over when it came out: it heard `Eos` and
/// `finish(Eos)`, on which a muxer completes a file that is not complete.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_abort_at_the_end_of_an_rt_thread_is_no_eos_for_the_task_behind_it() {
    use parallax::element::{ConsumeContext, Sink};
    use parallax::pipeline::EndReason;
    use std::sync::Mutex;

    /// Passes buffers on. Its flush waits for the abort, and its drop says
    /// that the thread is over.
    struct AbortedInFlush {
        flushing: Arc<AtomicBool>,
        cut: Arc<AtomicBool>,
        gone: Arc<AtomicBool>,
    }
    impl Transform for AbortedInFlush {
        fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            Ok(Output::from(buffer))
        }
        fn flush(&mut self) -> Result<Output> {
            self.flushing.store(true, Ordering::Release);
            wait_for(&self.cut);
            Ok(Output::None)
        }
        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }
    impl Drop for AbortedInFlush {
        fn drop(&mut self) {
            self.gone.store(true, Ordering::Release);
        }
    }

    /// Stays in `consume` until the RT thread is over.
    struct BusySink {
        busy: Arc<AtomicBool>,
        thread_gone: Arc<AtomicBool>,
        said: Arc<Mutex<Vec<EndReason>>>,
    }
    impl Sink for BusySink {
        fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
            self.busy.store(true, Ordering::Release);
            // The worker's other tasks, the source's among them, go on.
            tokio::task::block_in_place(|| wait_for(&self.thread_gone));
            Ok(())
        }
        fn finish(&mut self, reason: EndReason) -> Result<()> {
            self.said.lock().unwrap().push(reason);
            Ok(())
        }
    }

    /// Bounded, so that a failure is an assertion and not a hang.
    fn wait_for(flag: &AtomicBool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while !flag.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    let flushing = Arc::new(AtomicBool::new(false));
    let cut = Arc::new(AtomicBool::new(false));
    let gone = Arc::new(AtomicBool::new(false));
    let busy = Arc::new(AtomicBool::new(false));
    let said = Arc::new(Mutex::new(Vec::new()));
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(1));
    let pass = pipeline.add_transform(
        "pass",
        AbortedInFlush {
            flushing: flushing.clone(),
            cut: cut.clone(),
            gone: gone.clone(),
        },
    );
    let sink = pipeline.add_sink(
        "sink",
        BusySink {
            busy: busy.clone(),
            thread_gone: gone.clone(),
            said: said.clone(),
        },
    );
    // Only for its drop, which says that the cut is up.
    let marker = pipeline.add_async_sink(
        "marker",
        StuckSink {
            taken: Arc::new(AtomicU64::new(0)),
            dropped: cut.clone(),
        },
    );
    pipeline.link(src, pass).unwrap();
    pipeline.link(pass, sink).unwrap();
    pipeline.link(src, marker).unwrap();
    let handle = Executor::with_config(ExecutorConfig::hybrid())
        .start(&mut pipeline)
        .unwrap();
    until(
        || flushing.load(Ordering::Acquire) && busy.load(Ordering::Acquire),
        "the flush, with the sink at work",
    )
    .await;
    handle.abort_and_wait().await;

    assert!(cut.load(Ordering::Acquire) && gone.load(Ordering::Acquire));
    let said = said.lock().unwrap();
    assert!(said.is_empty(), "a cut sink has no goodbye: {said:?}");
}

/// #796: a sink on the RT thread hears the end of the stream as an event
/// before its goodbye, as a sink in a task does. The thread called `finish`
/// alone, so a sink that acts on `Event::Eos` or `Event::Error`, to let go
/// of a consumer of its own, did not when it was scheduled there.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sink_on_the_rt_thread_hears_the_end_before_its_finish() {
    use parallax::element::{ConsumeContext, Sink};
    use parallax::event::Event;
    use parallax::pipeline::EndReason;
    use std::sync::Mutex;

    type Log = Arc<Mutex<Vec<String>>>;

    /// What the logging sink does with its third buffer.
    #[derive(Clone, Copy)]
    enum Third {
        Takes,
        Fails,
        Quits,
    }

    struct LoggingSink {
        seen: Arc<AtomicU64>,
        log: Log,
        third: Third,
    }
    impl Sink for LoggingSink {
        fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
            if self.seen.fetch_add(1, Ordering::Release) + 1 == 3 {
                match self.third {
                    Third::Takes => {}
                    Third::Fails => {
                        return Err(parallax::error::Error::Element("the sink's own".into()));
                    }
                    Third::Quits => return Err(parallax::error::Error::Shutdown),
                }
            }
            Ok(())
        }
        fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
            let entry = match &event {
                Event::Error(e) => format!("error: {}", e.message()),
                other => other.name().to_string(),
            };
            self.log.lock().unwrap().push(entry);
            Some(event)
        }
        fn finish(&mut self, reason: EndReason) -> Result<()> {
            let entry = match reason {
                EndReason::Eos => "finish: eos",
                EndReason::Error(_) => "finish: error",
                EndReason::Aborted => "finish: aborted",
            };
            self.log.lock().unwrap().push(entry.into());
            Ok(())
        }
        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }

    struct FailsOnTheFourth(u32);
    impl Transform for FailsOnTheFourth {
        fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            self.0 += 1;
            if self.0 == 4 {
                return Err(parallax::error::Error::Element("the fourth buffer".into()));
            }
            Ok(Output::from(buffer))
        }
        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }

    async fn run(third: Third, bad_transform: bool) -> Vec<String> {
        let log = Log::default();
        let mut pipeline = Pipeline::new();
        let src = pipeline.add_source("src", NullSource::new(50));
        let sink = pipeline.add_sink(
            "sink",
            LoggingSink {
                seen: Arc::new(AtomicU64::new(0)),
                log: log.clone(),
                third,
            },
        );
        if bad_transform {
            let bad = pipeline.add_transform("bad", FailsOnTheFourth(0));
            pipeline.link(src, bad).unwrap();
            pipeline.link(bad, sink).unwrap();
        } else {
            pipeline.link(src, sink).unwrap();
        }
        let handle = Executor::with_config(ExecutorConfig::hybrid())
            .start(&mut pipeline)
            .unwrap();
        // The log is what is tested; how the run ends is tested elsewhere.
        let _ = tokio::time::timeout(std::time::Duration::from_secs(30), handle.wait())
            .await
            .expect("the run ends");
        log.lock().unwrap().clone()
    }

    assert_eq!(run(Third::Takes, false).await, ["eos", "finish: eos"]);

    let log = run(Third::Takes, true).await;
    assert_eq!(log.len(), 2, "{log:?}");
    assert!(
        log[0].starts_with("error: ") && log[0].contains("the fourth buffer"),
        "the failure of the element before it: {log:?}"
    );
    assert_eq!(log[1], "finish: error");

    // A sink that ended the run itself is not told of it, as in a task.
    assert_eq!(run(Third::Fails, false).await, ["finish: error"]);
    assert_eq!(run(Third::Quits, false).await, ["finish: eos"]);

    // An abort has no event of its own.
    let log = Log::default();
    let seen = Arc::new(AtomicU64::new(0));
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "src",
        RtSource(parallax::memory::SharedArena::new(64, 16).unwrap()),
    );
    let sink = pipeline.add_sink(
        "sink",
        LoggingSink {
            seen: seen.clone(),
            log: log.clone(),
            third: Third::Takes,
        },
    );
    pipeline.link(src, sink).unwrap();
    let handle = Executor::with_config(ExecutorConfig::hybrid())
        .start(&mut pipeline)
        .unwrap();
    until(|| seen.load(Ordering::Acquire) > 3, "the sink to run").await;
    handle.abort_and_wait().await;
    assert_eq!(*log.lock().unwrap(), ["finish: aborted"]);
}

/// The CPU time a thread of this process has used, in clock ticks (USER_HZ,
/// 100 a second on Linux), found by its name.
fn thread_cpu_ticks(name: &str) -> Option<u64> {
    for task in std::fs::read_dir("/proc/self/task").ok()? {
        let dir = task.ok()?.path();
        let comm = std::fs::read_to_string(dir.join("comm")).unwrap_or_default();
        if comm.trim_end() != name {
            continue;
        }
        let stat = std::fs::read_to_string(dir.join("stat")).ok()?;
        // Fields after the command, which is in parentheses and may hold
        // spaces: state is field 3, utime 14 and stime 15.
        let rest = &stat[stat.rfind(')')? + 2..];
        let fields: Vec<&str> = rest.split_whitespace().collect();
        let utime: u64 = fields.get(11)?.parse().ok()?;
        let stime: u64 = fields.get(12)?.parse().ok()?;
        return Some(utime + stime);
    }
    None
}

/// #532: between two driver ticks the data thread sleeps. It used to spin
/// on a non-blocking read of the driver's eventfd, a core at 100% for the
/// whole run, at real-time priority where one was granted. With no tick for
/// 300 ms the thread now uses next to no CPU time, and a stop that comes
/// with no tick still ends it.
#[test]
fn test_the_data_thread_sleeps_between_ticks() {
    use parallax::pipeline::rt_scheduler::spawn_data_thread;
    use parallax::pipeline::{DriverConfig, ManualDriver, RtReport};
    use std::collections::HashMap;
    use std::sync::Mutex;

    // Fifteen characters at most: what `comm` keeps of a thread's name.
    const NAME: &str = "rt-idle-532";
    let seen = Arc::new(AtomicU64::new(0));
    let said = Arc::new(Mutex::new(Vec::new()));
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "src",
        RtSource(parallax::memory::SharedArena::new(64, 16).unwrap()),
    );
    let sink = pipeline.add_sink("sink", RtSink(seen.clone(), said.clone()));
    pipeline.link(src, sink).unwrap();
    let mut elements = HashMap::new();
    for id in [src, sink] {
        let element = pipeline.get_node_mut(id).unwrap().take_element().unwrap();
        elements.insert(id, element);
    }
    let mut activations = HashMap::new();
    for (id, deps) in [(src, 0), (sink, 1)] {
        let activation = Arc::new(ActivationRecord::new().unwrap());
        activation.set_required(deps);
        activations.insert(id, activation);
    }
    let driver = ManualDriver::new(DriverConfig::default()).unwrap();
    let handle = spawn_data_thread(
        NAME.to_string(),
        RtConfig::hybrid(),
        vec![src, sink],
        activations,
        elements,
        HashMap::new(),
        HashMap::new(),
        HashMap::from([(src, vec![sink])]),
        driver.eventfd().clone(),
        RtReport::detached(),
    )
    .unwrap();

    std::thread::sleep(std::time::Duration::from_millis(300));
    let ticks = thread_cpu_ticks(NAME).expect("the data thread is running");
    // A spin is about 30 ticks here; a sleeping thread, none or one.
    assert!(
        ticks <= 10,
        "the data thread used {ticks} ticks of CPU in 300 ms with no driver tick"
    );
    assert_eq!(seen.load(Ordering::Relaxed), 0, "no tick, no cycle");

    // Stopped with no tick: the thread notices within its wait's bound.
    let asked = std::time::Instant::now();
    handle.signal_stop();
    handle.join().unwrap();
    assert!(
        asked.elapsed() < std::time::Duration::from_secs(1),
        "the stop took {:?}",
        asked.elapsed()
    );
}

/// #486: a graph that is real-time from end to end reaches its own end of stream:
/// the source on the data thread says it is over, what is in flight arrives,
/// the sink gets its goodbye and the run ends — with nothing to stop it from
/// outside. It used to run until stopped: the thread could not tell a
/// source's end from a cycle with nothing to give.
#[tokio::test]
async fn test_a_fully_rt_graph_reaches_its_own_end_of_stream() {
    use parallax::element::{ConsumeContext, ProduceContext, ProduceResult, Sink, Source};
    use parallax::pipeline::EndReason;
    use std::sync::Mutex;

    struct Counted(parallax::memory::SharedArena, u64);
    impl Source for Counted {
        fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
            if self.1 == 0 {
                return Ok(ProduceResult::Eos);
            }
            self.0.reclaim();
            let Some(mut slot) = self.0.acquire() else {
                return Ok(ProduceResult::WouldBlock);
            };
            self.1 -= 1;
            slot.data_mut()[..8].fill(7);
            Ok(ProduceResult::OwnBuffer(Buffer::new(
                parallax::buffer::MemoryHandle::with_len(slot, 8),
                parallax::metadata::Metadata::default(),
            )))
        }
        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }

    struct RtSink(Arc<AtomicU64>, Arc<Mutex<Vec<EndReason>>>);
    impl Sink for RtSink {
        fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        fn finish(&mut self, reason: EndReason) -> Result<()> {
            self.1.lock().unwrap().push(reason);
            Ok(())
        }
        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }

    let seen = Arc::new(AtomicU64::new(0));
    let said = Arc::new(Mutex::new(Vec::new()));
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "src",
        Counted(parallax::memory::SharedArena::new(64, 16).unwrap(), 300),
    );
    let through = Arc::new(AtomicU64::new(0));
    let pt = pipeline.add_transform("pt", RtDoubler::new("pt", through.clone()));
    let sink = pipeline.add_sink("sink", RtSink(seen.clone(), said.clone()));
    pipeline.link(src, pt).unwrap();
    pipeline.link(pt, sink).unwrap();

    let config = ExecutorConfig::default().with_scheduling(SchedulingMode::RealTime);
    let handle = Executor::with_config(config).start(&mut pipeline).unwrap();
    let ended = handle.ended();
    tokio::time::timeout(std::time::Duration::from_secs(20), handle.wait())
        .await
        .expect("the run ends by itself")
        .unwrap();

    // Exact, because nothing here is slow: a source on the RT thread drops
    // what it makes when the slot after it is still full, and each cycle
    // settles the transform's and the sink's before the source runs again.
    assert_eq!(seen.load(Ordering::Relaxed), 300, "every buffer arrived");
    assert_eq!(
        through.load(Ordering::Relaxed),
        300,
        "through the RT transform"
    );
    let said = said.lock().unwrap().clone();
    assert_eq!(said.len(), 1, "{said:?}");
    assert!(matches!(said[0], EndReason::Eos), "{said:?}");
    assert!(matches!(ended.await, EndReason::Eos));
}

/// #486: `wait()` waits for a thread with sources for as long as its stream
/// lasts, so something has to end a source that never ends by itself when
/// what it feeds has gone. A sink in a task that asks to quit
/// (`Error::Shutdown`) winds the run down — the same stop flag `stop()`
/// raises — and the source on the RT thread ends with it.
#[tokio::test]
async fn test_a_sink_that_quits_ends_an_endless_rt_source() {
    use parallax::element::{ConsumeContext, ProduceContext, ProduceResult, Sink, Source};
    use parallax::error::Error;

    struct Endless(parallax::memory::SharedArena);
    impl Source for Endless {
        fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
            self.0.reclaim();
            let Some(mut slot) = self.0.acquire() else {
                return Ok(ProduceResult::WouldBlock);
            };
            slot.data_mut()[..8].fill(7);
            Ok(ProduceResult::OwnBuffer(Buffer::new(
                parallax::buffer::MemoryHandle::with_len(slot, 8),
                parallax::metadata::Metadata::default(),
            )))
        }
        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }

    /// Runs in a task (no RT hint), and has had enough after ten buffers.
    struct Quits(u32);
    impl Sink for Quits {
        fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
            self.0 += 1;
            if self.0 >= 10 {
                return Err(Error::Shutdown);
            }
            Ok(())
        }
    }

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "src",
        Endless(parallax::memory::SharedArena::new(64, 16).unwrap()),
    );
    let sink = pipeline.add_sink("sink", Quits(0));
    pipeline.link(src, sink).unwrap();

    let config = ExecutorConfig::default().with_scheduling(SchedulingMode::Hybrid);
    let handle = Executor::with_config(config).start(&mut pipeline).unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(20), handle.wait())
        .await
        .expect("the run ends when the sink quits")
        .unwrap();
}

/// The same from the RT thread itself: a sink there that asks to quit ends
/// the thread — its endless source with it — and winds the run down, so
/// `wait()` returns although no source ever said it was over.
#[tokio::test]
async fn test_an_rt_sink_that_quits_ends_the_run() {
    use parallax::element::{ConsumeContext, ProduceContext, ProduceResult, Sink, Source};
    use parallax::error::Error;
    use parallax::pipeline::EndReason;

    struct Endless(parallax::memory::SharedArena);
    impl Source for Endless {
        fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
            self.0.reclaim();
            let Some(mut slot) = self.0.acquire() else {
                return Ok(ProduceResult::WouldBlock);
            };
            slot.data_mut()[..8].fill(7);
            Ok(ProduceResult::OwnBuffer(Buffer::new(
                parallax::buffer::MemoryHandle::with_len(slot, 8),
                parallax::metadata::Metadata::default(),
            )))
        }
        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }

    struct Quits(u32);
    impl Sink for Quits {
        fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
            self.0 += 1;
            if self.0 >= 10 {
                return Err(Error::Shutdown);
            }
            Ok(())
        }
        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "src",
        Endless(parallax::memory::SharedArena::new(64, 16).unwrap()),
    );
    let sink = pipeline.add_sink("sink", Quits(0));
    pipeline.link(src, sink).unwrap();

    let config = ExecutorConfig::default().with_scheduling(SchedulingMode::RealTime);
    let handle = Executor::with_config(config).start(&mut pipeline).unwrap();
    let ended = handle.ended();
    tokio::time::timeout(std::time::Duration::from_secs(20), handle.wait())
        .await
        .expect("the run ends when the RT sink quits")
        .unwrap();
    assert!(matches!(ended.await, EndReason::Eos));
}

// ============================================================================
// Fan-out and chains around the real-time thread (#529, #530)
// ============================================================================

/// A counting sink the scheduler puts on the real-time thread.
struct RtCountingSink {
    count: Arc<AtomicU64>,
}

impl parallax::element::Sink for RtCountingSink {
    fn consume(&mut self, _ctx: &parallax::element::ConsumeContext) -> Result<()> {
        self.count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn name(&self) -> &str {
        "rt_counting_sink"
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::rt_safe()
    }
}

/// A real-time muxer that does not tell its inputs apart: each buffer
/// leaves as it came, counted.
struct RtFunnel {
    count: Arc<AtomicU64>,
    pads: Vec<(parallax::element::PadId, parallax::format::Caps)>,
}

impl RtFunnel {
    /// One with no pads: its inputs are all one.
    fn new(count: Arc<AtomicU64>) -> Self {
        Self {
            count,
            pads: Vec::new(),
        }
    }
}

impl parallax::element::Muxer for RtFunnel {
    fn mux(&mut self, input: parallax::element::MuxerInput) -> Result<Option<Buffer>> {
        self.count.fetch_add(1, Ordering::Relaxed);
        Ok(Some(input.buffer))
    }

    fn name(&self) -> &str {
        "rt_funnel"
    }

    fn inputs(&self) -> &[(parallax::element::PadId, parallax::format::Caps)] {
        &self.pads
    }

    fn on_pad_added(&mut self, _callback: parallax::element::PadAddedCallback) {}

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::rt_safe()
    }
}

/// Run `pipeline` hybrid, failing the test on an error or after 10 s.
async fn run_hybrid(pipeline: &mut Pipeline) {
    let executor = Executor::with_config(ExecutorConfig::hybrid());
    match tokio::time::timeout(std::time::Duration::from_secs(10), executor.run(pipeline)).await {
        Ok(Ok(())) => {}
        Ok(Err(e)) => panic!("pipeline error: {e}"),
        Err(_) => panic!("pipeline timed out after 10 seconds"),
    }
}

/// Two async producers into one real-time node: only the last bridge into
/// a node was read, so the other producer filled its bridge and waited for
/// ever (#530). Now every buffer of both arrives, and the run ends when
/// both have.
#[tokio::test]
async fn async_producers_feed_one_rt_node() {
    let counts: [Arc<AtomicU64>; 2] = Default::default();
    let mut pipeline = Pipeline::new();
    let a = pipeline.add_source("a", NullSource::new(20));
    let b = pipeline.add_source("b", NullSource::new(30));
    let funnel = pipeline.add_muxer("funnel", RtFunnel::new(counts[0].clone()));
    let sink = pipeline.add_sink("sink", CountingSink::new(counts[1].clone()));
    pipeline.link(a, funnel).unwrap();
    pipeline.link(b, funnel).unwrap();
    pipeline.link(funnel, sink).unwrap();

    let scheduler = RtScheduler::new(RtConfig::hybrid());
    let partition = scheduler.partition_graph(&pipeline).unwrap();
    assert_eq!(
        partition.rt_nodes,
        [funnel],
        "the funnel is on the RT thread"
    );

    run_hybrid(&mut pipeline).await;
    let seen = counts.each_ref().map(|c| c.load(Ordering::Relaxed));
    assert_eq!(
        seen,
        [50, 50],
        "the funnel and the sink, both sources whole"
    );
}

/// A muxer that tells its pads apart is routed by pad, which the RT thread
/// does not do: it stays async, however real-time its hints.
#[test]
fn a_muxer_with_pads_stays_async() {
    let mut pipeline = Pipeline::new();
    let a = pipeline.add_source("a", NullSource::new(1));
    let b = pipeline.add_source("b", NullSource::new(1));
    let mut muxer = RtFunnel::new(Arc::default());
    muxer.pads = vec![
        (parallax::element::PadId(0), parallax::format::Caps::any()),
        (parallax::element::PadId(1), parallax::format::Caps::any()),
    ];
    let mux = pipeline.add_muxer("mux", muxer);
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(a, mux).unwrap();
    pipeline.link(b, mux).unwrap();
    pipeline.link(mux, sink).unwrap();

    let scheduler = RtScheduler::new(RtConfig::hybrid());
    let partition = scheduler.partition_graph(&pipeline).unwrap();
    assert!(partition.rt_nodes.is_empty(), "{:?}", partition.rt_nodes);
}

/// An async chain behind a real-time node: the link between the two async
/// nodes after the bridge was never made, and the run ended `Ok` with the
/// sink given nothing (#529).
#[tokio::test]
async fn an_async_chain_after_the_rt_thread_is_linked() {
    let counts: [Arc<AtomicU64>; 3] = Default::default();
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(20));
    let rt = pipeline.add_transform("rt", RtDoubler::new("rt", counts[0].clone()));
    let io = pipeline.add_transform("io", AsyncCounter::new("io", counts[1].clone()));
    let sink = pipeline.add_sink("sink", CountingSink::new(counts[2].clone()));
    pipeline.link(src, rt).unwrap();
    pipeline.link(rt, io).unwrap();
    pipeline.link(io, sink).unwrap();

    run_hybrid(&mut pipeline).await;
    let seen = counts.each_ref().map(|c| c.load(Ordering::Relaxed));
    assert_eq!(seen, [20, 20, 20], "rt, the async transform and the sink");
}

/// A real-time node with two async consumers fed one of them, and the
/// other waited for ever (#530).
#[tokio::test]
async fn an_rt_node_feeds_every_async_consumer() {
    let counts: [Arc<AtomicU64>; 3] = Default::default();
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(20));
    let rt = pipeline.add_transform("rt", RtDoubler::new("rt", counts[0].clone()));
    let a = pipeline.add_sink("a", CountingSink::new(counts[1].clone()));
    let b = pipeline.add_sink("b", CountingSink::new(counts[2].clone()));
    pipeline.link(src, rt).unwrap();
    pipeline.link(rt, a).unwrap();
    pipeline.link(rt, b).unwrap();

    run_hybrid(&mut pipeline).await;
    let seen = counts.each_ref().map(|c| c.load(Ordering::Relaxed));
    assert_eq!(seen, [20, 20, 20], "rt, sink a and sink b");
}

/// The same fan-out inside the real-time thread: only the first RT reader
/// was ever given a buffer.
#[tokio::test]
async fn an_rt_node_feeds_every_rt_reader() {
    let counts: [Arc<AtomicU64>; 3] = Default::default();
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(20));
    let rt = pipeline.add_transform("rt", RtDoubler::new("rt", counts[0].clone()));
    let a = pipeline.add_sink(
        "a",
        RtCountingSink {
            count: counts[1].clone(),
        },
    );
    let b = pipeline.add_sink(
        "b",
        RtCountingSink {
            count: counts[2].clone(),
        },
    );
    pipeline.link(src, rt).unwrap();
    pipeline.link(rt, a).unwrap();
    pipeline.link(rt, b).unwrap();

    run_hybrid(&mut pipeline).await;
    let seen = counts.each_ref().map(|c| c.load(Ordering::Relaxed));
    assert_eq!(seen, [20, 20, 20], "rt, sink a and sink b");
}

/// One RT reader and one async consumer: the bridge took every buffer and
/// the RT neighbour none.
#[tokio::test]
async fn an_rt_node_feeds_an_rt_reader_and_an_async_consumer() {
    let counts: [Arc<AtomicU64>; 3] = Default::default();
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(20));
    let rt = pipeline.add_transform("rt", RtDoubler::new("rt", counts[0].clone()));
    let on_rt = pipeline.add_sink(
        "on_rt",
        RtCountingSink {
            count: counts[1].clone(),
        },
    );
    let on_task = pipeline.add_sink("on_task", CountingSink::new(counts[2].clone()));
    pipeline.link(src, rt).unwrap();
    pipeline.link(rt, on_rt).unwrap();
    pipeline.link(rt, on_task).unwrap();

    run_hybrid(&mut pipeline).await;
    let seen = counts.each_ref().map(|c| c.load(Ordering::Relaxed));
    assert_eq!(seen, [20, 20, 20], "rt, the RT sink and the async sink");
}
