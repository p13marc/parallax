//! The executor's unit tests.

use super::*;
use crate::buffer::MemoryHandle;
use crate::element::Transform;

mod segment_tracker {
    use super::super::SegmentTracker;
    use crate::clock::ClockTime;
    use crate::event::SegmentEvent;

    #[test]
    fn no_segment_means_base_zero() {
        let t = SegmentTracker::default();
        assert_eq!(t.accumulated_base(), 0);
    }

    #[test]
    fn accumulates_running_time_of_last_pts() {
        let mut t = SegmentTracker::default();
        t.installed(&SegmentEvent::new_time(ClockTime::from_nanos(1_000), None));
        t.observe(ClockTime::from_nanos(4_000));
        // (4000 - 1000) / 1.0 + 0
        assert_eq!(t.accumulated_base(), 3_000);
    }

    #[test]
    fn nothing_played_falls_back_to_current_base() {
        let mut t = SegmentTracker::default();
        t.installed(&SegmentEvent::new_time(ClockTime::from_nanos(0), None).with_base(7_000));
        // Two queued seeks back to back: the second inherits the
        // first's base rather than resetting to 0.
        assert_eq!(t.accumulated_base(), 7_000);
    }

    #[test]
    fn rate_scales_the_accumulation() {
        let mut t = SegmentTracker::default();
        t.installed(&SegmentEvent::new_time(ClockTime::from_nanos(0), None).with_rate(2.0));
        t.observe(ClockTime::from_nanos(10_000));
        // 10_000 elapsed at 2x = 5_000 of running time.
        assert_eq!(t.accumulated_base(), 5_000);
    }

    #[test]
    fn observe_keeps_the_max() {
        let mut t = SegmentTracker::default();
        t.installed(&SegmentEvent::new_time(ClockTime::ZERO, None));
        t.observe(ClockTime::from_nanos(5_000));
        t.observe(ClockTime::from_nanos(2_000)); // B-frame style regression
        assert_eq!(t.accumulated_base(), 5_000);
    }

    #[test]
    fn bytes_segments_are_ignored() {
        let mut t = SegmentTracker::default();
        t.installed(&SegmentEvent::new_bytes(0, None));
        assert!(t.current.is_none());
        assert_eq!(t.accumulated_base(), 0);
    }

    #[test]
    fn install_resets_last_pts() {
        let mut t = SegmentTracker::default();
        t.installed(&SegmentEvent::new_time(ClockTime::ZERO, None));
        t.observe(ClockTime::from_nanos(9_000));
        t.installed(&SegmentEvent::new_time(ClockTime::from_nanos(20_000), None).with_base(9_000));
        // Nothing observed under the new segment yet.
        assert_eq!(t.accumulated_base(), 9_000);
    }
}
use crate::element::{
    ConsumeContext, DynAsyncElement, ProduceContext, ProduceResult, Sink, SinkAdapter, Source,
    SourceAdapter,
};
use crate::memory::SharedArena;
use crate::metadata::Metadata;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

fn test_arena() -> &'static SharedArena {
    static ARENA: OnceLock<SharedArena> = OnceLock::new();
    ARENA.get_or_init(|| SharedArena::new(64, 64).unwrap())
}

struct CountingSource {
    count: u64,
    max: u64,
}

impl Source for CountingSource {
    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        if self.count >= self.max {
            return Ok(ProduceResult::Eos);
        }
        let arena = test_arena();
        let slot = arena.acquire().unwrap();
        let handle = MemoryHandle::new(slot);
        let buffer = Buffer::new(handle, Metadata::from_sequence(self.count));
        self.count += 1;
        Ok(ProduceResult::OwnBuffer(buffer))
    }
}

struct CountingSink {
    received: Arc<AtomicU64>,
}

impl Sink for CountingSink {
    fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
        self.received.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

#[test]
fn test_executor_config_defaults() {
    let config = ExecutorConfig::default();
    assert_eq!(config.scheduling, SchedulingMode::Async);
    assert_eq!(config.channel_capacity, 16);
    assert!(config.driver.is_none());
}

#[test]
fn test_executor_config_presets() {
    let config = ExecutorConfig::hybrid();
    assert_eq!(config.scheduling, SchedulingMode::Hybrid);

    let config = ExecutorConfig::low_latency_audio();
    assert_eq!(config.scheduling, SchedulingMode::Hybrid);
    assert!(config.driver.is_some());

    let config = ExecutorConfig::video(60);
    assert!(config.driver.is_some());
}

#[tokio::test]
async fn test_unified_executor() {
    let mut pipeline = Pipeline::new();

    let src = pipeline.add_node(
        "src",
        DynAsyncElement::new_box(SourceAdapter::new(CountingSource { count: 0, max: 5 })),
    );
    let received = Arc::new(AtomicU64::new(0));
    let sink = pipeline.add_node(
        "sink",
        DynAsyncElement::new_box(SinkAdapter::new(CountingSink {
            received: received.clone(),
        })),
    );
    pipeline.link(src, sink).unwrap();

    let executor = Executor::new();
    executor.run(&mut pipeline).await.unwrap();

    assert_eq!(received.load(Ordering::Relaxed), 5);
    assert_eq!(pipeline.state(), PipelineState::Running);
}

#[tokio::test]
async fn test_unified_executor_with_config() {
    let mut pipeline = Pipeline::new();

    let src = pipeline.add_node(
        "src",
        DynAsyncElement::new_box(SourceAdapter::new(CountingSource { count: 0, max: 3 })),
    );
    let received = Arc::new(AtomicU64::new(0));
    let sink = pipeline.add_node(
        "sink",
        DynAsyncElement::new_box(SinkAdapter::new(CountingSink {
            received: received.clone(),
        })),
    );
    pipeline.link(src, sink).unwrap();

    let config = ExecutorConfig::default().with_channel_capacity(32);
    let executor = Executor::with_config(config);
    executor.run(&mut pipeline).await.unwrap();

    assert_eq!(received.load(Ordering::Relaxed), 3);
}

#[test]
fn test_determine_element_strategy_defaults() {
    let hints = ExecutionHints::default();

    // Default hints -> Async
    let strategy = determine_element_strategy(&hints);
    assert_eq!(strategy, ElementStrategy::Async);
}

#[test]
fn test_determine_element_strategy_rt_safe() {
    // RT-safe profile (rt_safe + low latency) -> RealTime
    let hints = ExecutionHints::rt_safe();
    let strategy = determine_element_strategy(&hints);
    assert_eq!(strategy, ElementStrategy::RealTime);

    // RT-safe but normal latency -> Async (RT needs low latency)
    let hints = ExecutionHints::default().with_rt_safe(true);
    let strategy = determine_element_strategy(&hints);
    assert_eq!(strategy, ElementStrategy::Async);
}

#[test]
fn test_determine_element_strategy_low_latency() {
    // Low latency + RT-safe -> RealTime
    let hints = ExecutionHints::low_latency().with_rt_safe(true);
    let strategy = determine_element_strategy(&hints);
    assert_eq!(strategy, ElementStrategy::RealTime);

    // Low latency but NOT RT-safe -> Async
    let hints = ExecutionHints::low_latency().with_rt_safe(false);
    let strategy = determine_element_strategy(&hints);
    assert_eq!(strategy, ElementStrategy::Async);
}

#[test]
fn test_determine_element_strategy_io_bound() {
    let hints = ExecutionHints::io_bound();

    // I/O-bound -> always Async
    let strategy = determine_element_strategy(&hints);
    assert_eq!(strategy, ElementStrategy::Async);
}

#[test]
fn test_execution_plan_analysis() {
    let mut pipeline = Pipeline::new();

    // Add a simple source and sink
    let src = pipeline.add_node(
        "src",
        DynAsyncElement::new_box(SourceAdapter::new(CountingSource { count: 0, max: 5 })),
    );
    let sink = pipeline.add_node(
        "sink",
        DynAsyncElement::new_box(SinkAdapter::new(CountingSink {
            received: Arc::new(AtomicU64::new(0)),
        })),
    );
    pipeline.link(src, sink).unwrap();

    // Analyze the pipeline
    let plan = analyze_pipeline(&pipeline);

    // Default elements should be async
    assert!(!plan.needs_rt);
    assert_eq!(plan.async_nodes.len(), 2);
    assert_eq!(plan.rt_nodes.len(), 0);
}

#[test]
fn test_executor_config_auto_strategy() {
    // Default config should have auto_strategy enabled
    let config = ExecutorConfig::default();
    assert!(config.auto_strategy);

    // Preset configs should disable auto_strategy
    let config = ExecutorConfig::async_only();
    assert!(!config.auto_strategy);

    let config = ExecutorConfig::hybrid();
    assert!(!config.auto_strategy);

    // without_auto_strategy should disable it
    let config = ExecutorConfig::default().without_auto_strategy();
    assert!(!config.auto_strategy);
}

// ---- ShedTracker ------------------------------------------------------

#[test]
fn the_warning_ladder_is_powers_of_ten() {
    let on: Vec<u64> = (0..=1000).filter(|&n| is_power_of_ten(n)).collect();
    assert_eq!(on, vec![1, 10, 100, 1000]);
    assert!(!is_power_of_ten(0), "zero sheds is not a shed");
}

#[test]
fn shedding_is_not_fatal_by_default() {
    let tracers = TracerRegistry::new();
    let mut shed = ShedTracker::new(None);
    for _ in 0..10_000 {
        shed.record("t", &tracers)
            .expect("shedding must never fail by default");
    }
    assert_eq!(shed.total, 10_000);
}

#[test]
fn shed_fatal_after_fires_on_consecutive_sheds_only() {
    let tracers = TracerRegistry::new();
    let mut shed = ShedTracker::new(Some(3));

    assert!(shed.record("t", &tracers).is_ok());
    assert!(shed.record("t", &tracers).is_ok());
    // A buffer got through: the burst is over and the count restarts.
    shed.reset();

    assert!(shed.record("t", &tracers).is_ok());
    assert!(shed.record("t", &tracers).is_ok());
    let err = shed
        .record("t", &tracers)
        .expect_err("3 in a row should trip the limit");
    assert!(format!("{err}").contains("shed"), "unhelpful: {err}");
    assert_eq!(
        shed.total, 5,
        "the total counts every shed, not just the run"
    );
}

// ---- output_slot_budget ----------------------------------------------

/// A source, and `branches` sinks hanging off its single src pad with the
/// given per-link capacities.
fn fan_out(capacities: &[Option<usize>]) -> (Pipeline, NodeId) {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", CountingSource { count: 0, max: 0 });
    for (i, capacity) in capacities.iter().enumerate() {
        let sink = pipeline.add_sink(
            format!("sink{i}"),
            CountingSink {
                received: Arc::new(AtomicU64::new(0)),
            },
        );
        pipeline
            .link_pads_full(src, "src", sink, "sink", LinkPolicy::Block, *capacity)
            .unwrap();
    }
    (pipeline, src)
}

#[test]
fn a_sink_gets_no_downstream_capacity() {
    let (pipeline, src) = fan_out(&[None]);
    let executor = Executor::new();
    let sink = pipeline.node_ids().into_iter().find(|&n| n != src).unwrap();

    let budget = executor.output_slot_budget(&pipeline, sink, 0, &HoldSnapshot::default());
    assert_eq!(budget.downstream_capacity, 0);
    assert_eq!(budget.in_flight_margin, defaults::IN_FLIGHT_MARGIN);
}

#[test]
fn one_link_takes_the_configured_channel_capacity() {
    let (pipeline, src) = fan_out(&[None]);
    let executor = Executor::with_config(ExecutorConfig::default().with_channel_capacity(64));

    assert_eq!(
        executor
            .output_slot_budget(&pipeline, src, 0, &HoldSnapshot::default())
            .slots(),
        64 + defaults::IN_FLIGHT_MARGIN
    );
}

#[test]
fn a_per_link_capacity_override_is_honoured() {
    let (pipeline, src) = fan_out(&[Some(128)]);
    let executor = Executor::new();

    assert_eq!(
        executor
            .output_slot_budget(&pipeline, src, 0, &HoldSnapshot::default())
            .slots(),
        128 + defaults::IN_FLIGHT_MARGIN
    );
}

#[test]
fn fan_out_on_one_pad_takes_the_max_not_the_sum() {
    // Three branches off the same src pad share each buffer — a clone is a
    // refcount bump on the same slot — so the deepest link bounds the pad.
    // Summing would ask for 8 + 64 + 16 = 88 slots for 64 slots of work.
    let (pipeline, src) = fan_out(&[Some(8), Some(64), Some(16)]);
    let executor = Executor::new();

    let budget = executor.output_slot_budget(&pipeline, src, 0, &HoldSnapshot::default());
    assert_eq!(budget.downstream_capacity, 64);
    assert_eq!(budget.slots(), 64 + defaults::IN_FLIGHT_MARGIN);
}

#[test]
fn a_bridged_edge_adds_the_bridge_capacity() {
    let (pipeline, src) = fan_out(&[Some(8)]);
    let executor = Executor::new();
    let bridge_capacity = executor.config.rt.bridge_capacity;

    let budget = executor.output_slot_budget(&pipeline, src, 1, &HoldSnapshot::default());
    assert_eq!(budget.downstream_capacity, 8 + bridge_capacity);
}

#[test]
fn a_retaining_consumer_grows_the_budget_by_its_hold() {
    // #189: a consumer that keeps buffers past delivery (display queue,
    // app pull queue) pins that many producer slots on top of the
    // channel. The snapshot in `Executor::start` fills the map from
    // `retained_buffers()`; here we hand it in directly.
    let (pipeline, src) = fan_out(&[Some(8)]);
    let executor = Executor::new();
    let sink = pipeline.node_ids().into_iter().find(|&n| n != src).unwrap();

    let holds = HoldSnapshot {
        retained: HashMap::from([(sink, 5)]),
        ..Default::default()
    };
    let budget = executor.output_slot_budget(&pipeline, src, 0, &holds);
    assert_eq!(budget.downstream_capacity, 8 + 5);
}

#[test]
fn hold_snapshot_reads_the_elements_before_start() {
    // The end-to-end half: retention and passthrough declarations are
    // picked up from the nodes, per the same path `Executor::start` uses.
    struct HoldingSink;
    impl crate::element::Sink for HoldingSink {
        fn consume(&mut self, _ctx: &crate::element::ConsumeContext<'_>) -> Result<()> {
            Ok(())
        }
        fn retained_buffers(&self) -> usize {
            7
        }
    }
    struct Forwarder;
    impl Transform for Forwarder {
        fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            Ok(Output::single(buffer))
        }
        fn passthrough(&self) -> bool {
            true
        }
    }

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", CountingSource { count: 0, max: 0 });
    let fwd = pipeline.add_transform("fwd", Forwarder);
    let sink = pipeline.add_sink("sink", HoldingSink);
    pipeline
        .link_pads_full(src, "src", fwd, "sink", LinkPolicy::Block, Some(4))
        .unwrap();
    pipeline
        .link_pads_full(fwd, "src", sink, "sink", LinkPolicy::Block, Some(3))
        .unwrap();

    let holds = HoldSnapshot::capture(&pipeline);
    assert_eq!(holds.retained.get(&sink), Some(&7));
    assert!(holds.passthrough.contains(&fwd));

    let executor = Executor::new();
    // src's budget accumulates through the passthrough: its own link
    // (4), the one in fwd's hand, fwd's downstream link (3), and the
    // sink's retention (7).
    let budget = executor.output_slot_budget(&pipeline, src, 0, &holds);
    assert_eq!(budget.downstream_capacity, 4 + 1 + 3 + 7);
    // fwd itself (were it to allocate) only sees its own downstream.
    let budget = executor.output_slot_budget(&pipeline, fwd, 0, &holds);
    assert_eq!(budget.downstream_capacity, 3 + 7);
}

#[test]
fn a_passthrough_chain_accumulates_every_hop() {
    // The audio-tail shape that shed in the field (#189): decoder →
    // downmix → gain → sink, all passthrough, all default-capacity
    // links. The decoder's arena must cover every channel in the chain,
    // and the buffer each forwarder holds while it waits to send (#360).
    struct Forwarder;
    impl Transform for Forwarder {
        fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            Ok(Output::single(buffer))
        }
        fn passthrough(&self) -> bool {
            true
        }
    }

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", CountingSource { count: 0, max: 0 });
    let a = pipeline.add_transform("a", Forwarder);
    let b = pipeline.add_transform("b", Forwarder);
    let sink = pipeline.add_sink(
        "sink",
        CountingSink {
            received: Arc::new(AtomicU64::new(0)),
        },
    );
    pipeline
        .link_pads_full(src, "src", a, "sink", LinkPolicy::Block, Some(4))
        .unwrap();
    pipeline
        .link_pads_full(a, "src", b, "sink", LinkPolicy::Block, Some(4))
        .unwrap();
    pipeline
        .link_pads_full(b, "src", sink, "sink", LinkPolicy::Block, Some(4))
        .unwrap();

    let holds = HoldSnapshot::capture(&pipeline);
    let executor = Executor::new();
    let budget = executor.output_slot_budget(&pipeline, src, 0, &holds);
    assert_eq!(budget.downstream_capacity, 4 + 1 + 4 + 1 + 4);
}

#[test]
fn a_deep_link_outgrows_the_codec_floor() {
    // The point of the whole exercise: the arena must track the channel, so
    // a consumer holding a full channel cannot starve the producer.
    let (pipeline, src) = fan_out(&[None]);
    let executor = Executor::with_config(ExecutorConfig::default().with_channel_capacity(256));

    let slots = executor
        .output_slot_budget(&pipeline, src, 0, &HoldSnapshot::default())
        .resolve(defaults::MIN_OUTPUT_SLOT_COUNT, 4096);
    assert!(
        slots > 256,
        "{slots} slots cannot outlive a 256-deep channel"
    );
}

/// `Sending` gives the last place the buffer itself, so the consumer behind
/// a lone bridge holds its slot alone and may write it (#541), however soon
/// it runs. A source kept its own copy until after the push, and an RT
/// element behind it sometimes found the slot shared. With two bridges the
/// two consumers share it, which is what fan-out is.
#[tokio::test]
async fn a_buffer_delivered_across_one_bridge_is_its_consumers_alone() {
    use crate::pipeline::rt_bridge::{AsyncRtBridge, BridgeConfig};

    let arena = SharedArena::new(64, 4).unwrap();
    let buffer = |seq| {
        Buffer::new(
            MemoryHandle::new(arena.acquire().unwrap()),
            Metadata::from_sequence(seq),
        )
    };
    let bridge = || {
        Arc::new(
            AsyncRtBridge::new(BridgeConfig {
                capacity: 4,
                name: "test".into(),
            })
            .unwrap(),
        )
    };
    let tracers = TracerRegistry::new();

    let one = [bridge()];
    let sending = Sending::new(&[], Outbound::Buffer(buffer(0), 0)).bridges(&one);
    assert!(sending.complete(&tracers).await);
    let mut crossed = one[0].try_pop().expect("the buffer crossed");
    assert!(
        crossed.as_bytes_mut().is_some(),
        "the one consumer holds the slot alone"
    );

    let two = [bridge(), bridge()];
    let sending = Sending::new(&[], Outbound::Buffer(buffer(1), 0)).bridges(&two);
    assert!(sending.complete(&tracers).await);
    let (mut first, second) = (two[0].try_pop().unwrap(), two[1].try_pop().unwrap());
    assert!(first.as_bytes_mut().is_none(), "two consumers share it");
    drop(second);
    assert!(
        first.as_bytes_mut().is_some(),
        "and nothing else holds it once the other lets go"
    );
}

// ---- Sending: a send that reads the inbox (#606) -----------------------

/// A `Block` branch on a channel of `capacity`, and its receiver.
fn block_branch(capacity: usize) -> (OutputBranch, MsgReceiver<Message>) {
    let (tx, rx) = message_channel(capacity);
    let branch = OutputBranch {
        tx: BranchTx::Mpsc(tx),
        policy: LinkPolicy::Block,
        sink_name: "sink".into(),
        flow: None,
    };
    (branch, rx)
}

/// The PTS of every buffer waiting in `rx`, and whether anything else is.
fn drain_pts(rx: &mut MsgReceiver<Message>) -> (Vec<u64>, usize) {
    let (mut pts, mut other) = (Vec::new(), 0);
    while let Ok(msg) = rx.try_recv() {
        match msg {
            Message::Buffer(buffer, _) => pts.push(buffer.metadata().pts.nanos()),
            _ => other += 1,
        }
    }
    (pts, other)
}

fn buffer_at(arena: &SharedArena, pts: u64) -> Buffer {
    let mut metadata = Metadata::new();
    metadata.pts = ClockTime::from_nanos(pts);
    Buffer::new(MemoryHandle::new(arena.acquire().unwrap()), metadata)
}

/// A message with room is sent before an upstream event that is already
/// waiting: the inbox is read only while a send waits. A flushing seek that
/// came up while a source's produced buffer was in hand used to be handled
/// ahead of it, and `hls_src`'s `the_opening_segment_is_not_taken_for_a_seeks_answer`,
/// whose source answers the seek only once that buffer is down, waited out
/// its ten seconds (batch PR #906's CI).
#[tokio::test]
async fn a_send_with_room_goes_before_a_waiting_upstream_event() {
    let arena = SharedArena::new(64, 4).unwrap();
    let (free, mut free_rx) = block_branch(1);
    let branches = [free];
    let (up_tx, up_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut inbox = Inbox::new(Some(up_rx));
    let tracers = TracerRegistry::new();
    up_tx.send(Event::FlushStart).unwrap();

    let mut sending = Sending::new(&branches, Outbound::Buffer(buffer_at(&arena, 7), 0));
    match sending.step(&mut inbox, &tracers).await {
        Step::Done(connected) => assert!(connected),
        Step::Upstream(_) => panic!("the buffer had room: it goes first"),
    }
    assert_eq!(drain_pts(&mut free_rx), (vec![7], 0));
    assert!(
        matches!(inbox.try_recv(), Some(Event::FlushStart)),
        "the event waits in the inbox, for the task's loop"
    );
}

/// A fan-out send that an upstream event interrupts goes on to the branches
/// still owed the buffer, and only to those: the free branch took it before
/// the event came, the full one takes it once it has room, and neither gets
/// it twice.
#[tokio::test]
async fn an_interrupted_fan_out_delivers_once_to_each_branch() {
    let arena = SharedArena::new(64, 4).unwrap();
    let (full, mut full_rx) = block_branch(1);
    let (free, mut free_rx) = block_branch(1);
    let BranchTx::Mpsc(tx) = &full.tx else {
        unreachable!()
    };
    tx.try_send(Message::Eos).unwrap();
    let branches = [full, free];
    let (up_tx, up_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut inbox = Inbox::new(Some(up_rx));
    let tracers = TracerRegistry::new();

    let mut sending = Sending::new(&branches, Outbound::Buffer(buffer_at(&arena, 7), 0));
    {
        let step = sending.step(&mut inbox, &tracers);
        let mut step = std::pin::pin!(step);
        assert!(
            futures::poll!(step.as_mut()).is_pending(),
            "one branch has no room"
        );
        up_tx.send(Event::FlushStart).unwrap();
        match step.await {
            Step::Upstream(Event::FlushStart) => {}
            _ => panic!("the event comes up while the full branch waits"),
        }
    }
    assert!(sending.holds(), "the full branch is still owed the buffer");
    assert_eq!(drain_pts(&mut free_rx), (vec![7], 0));
    assert_eq!(drain_pts(&mut full_rx), (vec![], 1), "only what filled it");

    match sending.step(&mut inbox, &tracers).await {
        Step::Done(connected) => assert!(connected),
        Step::Upstream(_) => panic!("nothing else came up"),
    }
    assert_eq!(
        drain_pts(&mut full_rx),
        (vec![7], 0),
        "the full branch got it"
    );
    assert_eq!(
        drain_pts(&mut free_rx),
        (vec![], 0),
        "and the free one not again"
    );
}

/// A queued (non-flushing) seek that comes while a send waits does not
/// interrupt it, and neither does what comes up behind it: the send reads on
/// — here up to the inbox's close — but holds what it reads behind the seek,
/// and hands nothing over, in that send or the next (the rest of the same
/// input). The task takes it all, in the order it came, once it is back at
/// its loop: the queued seek rides behind every output of the input, as it
/// did in the inbox before #606, and what came up behind it keeps its place.
/// The send used to stop reading at the seek, so a flushing seek behind it
/// was never seen (#892, the test below).
#[tokio::test]
async fn a_queued_seek_waits_for_the_whole_input() {
    use crate::event::{QosEvent, QosType, SeekEvent, SeekFlags};

    let arena = SharedArena::new(64, 4).unwrap();
    let (full, mut full_rx) = block_branch(1);
    let BranchTx::Mpsc(tx) = &full.tx else {
        unreachable!()
    };
    tx.try_send(Message::Eos).unwrap();
    let branches = [full];
    let (up_tx, up_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut inbox = Inbox::new(Some(up_rx));
    let tracers = TracerRegistry::new();
    let queued = SeekEvent::new_time(ClockTime::from_nanos(5)).with_flags(SeekFlags::KEY_UNIT);
    let second = SeekEvent::new_time(ClockTime::from_nanos(6)).with_flags(SeekFlags::KEY_UNIT);
    let qos = Event::Qos(QosEvent {
        qos_type: QosType::Underflow,
        proportion: 2.0,
        jitter_ns: 0,
        timestamp: ClockTime::NONE,
        processed: 1,
        dropped: 1,
    });
    up_tx.send(Event::Seek(queued.clone())).unwrap();

    // The input's first output.
    let mut sending = Sending::new(&branches, Outbound::Buffer(buffer_at(&arena, 9), 0));
    {
        let step = sending.step(&mut inbox, &tracers);
        let mut step = std::pin::pin!(step);
        assert!(
            futures::poll!(step.as_mut()).is_pending(),
            "the queued seek does not interrupt the send"
        );
        up_tx.send(qos).unwrap();
        up_tx.send(Event::Seek(second.clone())).unwrap();
        drop(up_tx);
        assert!(
            futures::poll!(step.as_mut()).is_pending(),
            "nor does what comes up behind it"
        );
        assert_eq!(drain_pts(&mut full_rx), (vec![], 1), "room is made");
        assert!(matches!(step.await, Step::Done(true)));
    }
    assert!(!sending.holds());

    // Its second, sent with the link full again: still nothing goes over.
    let mut sending = Sending::new(&branches, Outbound::Buffer(buffer_at(&arena, 10), 0));
    {
        let step = sending.step(&mut inbox, &tracers);
        let mut step = std::pin::pin!(step);
        assert!(
            futures::poll!(step.as_mut()).is_pending(),
            "the next send of the input hands nothing over either"
        );
        assert_eq!(drain_pts(&mut full_rx), (vec![9], 0));
        assert!(matches!(step.await, Step::Done(true)));
    }
    assert_eq!(drain_pts(&mut full_rx), (vec![10], 0));

    // Back at its loop, the task reads the inbox in its order.
    match inbox.try_recv() {
        Some(Event::Seek(seek)) => assert_eq!(seek.seqnum(), queued.seqnum()),
        _ => panic!("the queued seek is first"),
    }
    assert!(
        matches!(inbox.try_recv(), Some(Event::Qos(_))),
        "then what came up behind it"
    );
    match inbox.try_recv() {
        Some(Event::Seek(seek)) => assert_eq!(seek.seqnum(), second.seqnum()),
        _ => panic!("in the order it came"),
    }
    assert!(inbox.try_recv().is_none());
    assert!(
        !inbox.is_open(),
        "the sends read on behind the queued seek, up to the inbox's close"
    );
}

/// #892: a flushing seek that comes up behind a queued one goes over at
/// once, with what is held ahead of it, in the order they came — the queued
/// seek, what came between, the flushing seek — one per `step`, while the
/// branch is still full: nothing is sent meanwhile, and the message still
/// waits. Held for the task's loop with the rest, the flushing seek waited
/// for room that only its own flush makes while paused, and a pause made
/// both seeks wait for the resume. Then nothing is held, and the send goes
/// on.
#[tokio::test]
async fn a_flushing_seek_behind_a_queued_one_goes_over_at_once() {
    use crate::event::{QosEvent, QosType, SeekEvent, SeekFlags};

    let arena = SharedArena::new(64, 4).unwrap();
    let (full, mut full_rx) = block_branch(1);
    let BranchTx::Mpsc(tx) = &full.tx else {
        unreachable!()
    };
    tx.try_send(Message::Eos).unwrap();
    let branches = [full];
    let (up_tx, up_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut inbox = Inbox::new(Some(up_rx));
    let tracers = TracerRegistry::new();
    let queued = SeekEvent::new_time(ClockTime::from_nanos(5)).with_flags(SeekFlags::KEY_UNIT);
    let flushing = SeekEvent::new_time(ClockTime::from_nanos(6));
    up_tx.send(Event::Seek(queued.clone())).unwrap();

    let mut sending = Sending::new(&branches, Outbound::Buffer(buffer_at(&arena, 9), 0));
    {
        let step = sending.step(&mut inbox, &tracers);
        let mut step = std::pin::pin!(step);
        assert!(
            futures::poll!(step.as_mut()).is_pending(),
            "the queued seek alone does not interrupt the send"
        );
        up_tx
            .send(Event::Qos(QosEvent {
                qos_type: QosType::Underflow,
                proportion: 2.0,
                jitter_ns: 0,
                timestamp: ClockTime::NONE,
                processed: 1,
                dropped: 1,
            }))
            .unwrap();
        up_tx.send(Event::Seek(flushing.clone())).unwrap();
        match futures::poll!(step.as_mut()) {
            std::task::Poll::Ready(Step::Upstream(Event::Seek(seek))) => {
                assert_eq!(seek.seqnum(), queued.seqnum(), "the queued seek goes first")
            }
            _ => panic!("a flushing seek behind the queued one lets it go, with the branch full"),
        }
    }
    {
        let step = sending.step(&mut inbox, &tracers);
        let mut step = std::pin::pin!(step);
        assert!(
            matches!(
                futures::poll!(step.as_mut()),
                std::task::Poll::Ready(Step::Upstream(Event::Qos(_)))
            ),
            "then what came between"
        );
    }
    {
        let step = sending.step(&mut inbox, &tracers);
        let mut step = std::pin::pin!(step);
        match futures::poll!(step.as_mut()) {
            std::task::Poll::Ready(Step::Upstream(Event::Seek(seek))) => {
                assert_eq!(seek.seqnum(), flushing.seqnum(), "then the flushing seek")
            }
            _ => panic!("the flushing seek goes over last, with the branch still full"),
        }
    }
    assert!(sending.holds(), "the buffer still waits");
    assert!(inbox.try_recv().is_none(), "nothing is left held");
    assert_eq!(
        drain_pts(&mut full_rx),
        (vec![], 1),
        "nothing was sent meanwhile"
    );

    // Room: the send goes on.
    assert!(matches!(
        sending.step(&mut inbox, &tracers).await,
        Step::Done(true)
    ));
    assert_eq!(drain_pts(&mut full_rx), (vec![9], 0));
}

/// A node that handles a flushing seek while it passes on a `FlushStart` to
/// two branches, one of them full: the free branch has the forwarded start
/// ahead of the node's own flush, the full one behind it — the `Sending` doc
/// says why that is harmless. What matters here: each branch gets every
/// flush event once, and nothing else comes between them.
#[tokio::test]
async fn a_flush_handled_while_forwarding_one_reaches_every_branch_once() {
    let tracers = TracerRegistry::new();
    let (full, mut full_rx) = block_branch(1);
    let (free, mut free_rx) = block_branch(4);
    let BranchTx::Mpsc(tx) = &full.tx else {
        unreachable!()
    };
    tx.try_send(Message::Eos).unwrap();
    let branches = [full, free];
    let (up_tx, up_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut inbox = Inbox::new(Some(up_rx));

    let mut sending = Sending::new(&branches, Outbound::Event(Event::FlushStart));
    {
        let step = sending.step(&mut inbox, &tracers);
        let mut step = std::pin::pin!(step);
        assert!(futures::poll!(step.as_mut()).is_pending());
        up_tx
            .send(Event::Seek(crate::event::SeekEvent::new_time(
                ClockTime::from_nanos(6),
            )))
            .unwrap();
        assert!(matches!(step.await, Step::Upstream(Event::Seek(_))));
    }
    // The node answers it with its own flush, which waits plainly; the full
    // branch's room is made by its sink (a paused one discards, a flush
    // being on its way).
    let names = |rx: &mut MsgReceiver<Message>| {
        std::iter::from_fn(|| rx.try_recv().ok())
            .map(|msg| match msg {
                Message::Event(event) => event.name().to_string(),
                Message::Eos => "eos".to_string(),
                _ => "other".to_string(),
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(names(&mut full_rx), ["eos"]);
    broadcast_event(&branches, &Event::FlushStart).await;
    let own_stop = Event::FlushStop(crate::event::FlushStopEvent::new(true));
    let full_tail = {
        let stop = broadcast_event(&branches, &own_stop);
        let mut stop = std::pin::pin!(stop);
        assert!(futures::poll!(stop.as_mut()).is_pending());
        let first = names(&mut full_rx);
        stop.await;
        first
    };
    // Its own flush supersedes what it was sending, but not a flush event.
    sending.superseded();
    let rest = {
        let step = sending.step(&mut inbox, &tracers);
        let mut step = std::pin::pin!(step);
        assert!(futures::poll!(step.as_mut()).is_pending());
        let first = names(&mut full_rx);
        assert!(matches!(step.await, Step::Done(true)));
        first
    };
    let full_seen: Vec<String> = full_tail
        .into_iter()
        .chain(rest)
        .chain(names(&mut full_rx))
        .collect();
    assert_eq!(
        names(&mut free_rx),
        ["flush-start", "flush-start", "flush-stop"],
        "the free branch: the forwarded start, then the node's flush"
    );
    assert_eq!(
        full_seen,
        ["flush-start", "flush-stop", "flush-start"],
        "the full branch: the node's flush, then the forwarded start"
    );
}

/// What a node that handled a flushing seek mid-send drops, and what it
/// still sends: the buffer and the lazy segment ahead of it go; a flush
/// event it was passing on, which pairs with another, and an end of
/// stream, stay.
#[tokio::test]
async fn a_flush_handled_mid_send_drops_only_what_it_supersedes() {
    let arena = SharedArena::new(64, 4).unwrap();
    let tracers = TracerRegistry::new();
    let (branch, mut rx) = block_branch(4);
    let branches = [branch];
    let segment = Event::Segment(crate::event::SegmentEvent::new_time(ClockTime::ZERO, None));

    let mut sending =
        Sending::new(&branches, Outbound::Buffer(buffer_at(&arena, 1), 0)).preceded_by(segment);
    sending.superseded();
    assert!(!sending.holds(), "the buffer and its segment are dropped");
    assert!(
        sending.complete(&tracers).await,
        "and the branch still counts"
    );
    assert_eq!(drain_pts(&mut rx), (vec![], 0));

    for kept in [Outbound::Event(Event::FlushStart), Outbound::Eos] {
        let mut sending = Sending::new(&branches, kept);
        sending.superseded();
        assert!(sending.holds());
        assert!(sending.complete(&tracers).await);
        assert_eq!(drain_pts(&mut rx), (vec![], 1));
    }
}

// ---- Pause transitions (#668) -----------------------------------------

/// A running pipeline whose source ends at once: the pause state lives in
/// the handle, so these tests need it started but need nothing to flow.
fn started_handle() -> PipelineHandle {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_node(
        "src",
        DynAsyncElement::new_box(SourceAdapter::new(CountingSource { count: 0, max: 0 })),
    );
    let sink = pipeline.add_node(
        "sink",
        DynAsyncElement::new_box(SinkAdapter::new(CountingSink {
            received: Arc::new(AtomicU64::new(0)),
        })),
    );
    pipeline.link(src, sink).unwrap();
    Executor::new().start(&mut pipeline).unwrap()
}

/// The `to` of the last `StateChanged` the handle sent.
fn last_state_change(events: &mut crate::pipeline::EventReceiver) -> Option<PipelineState> {
    std::iter::from_fn(|| events.try_recv())
        .filter_map(|event| match event {
            PipelineEvent::StateChanged { to, .. } => Some(to),
            _ => None,
        })
        .last()
}

/// A waker that, the first time it is woken, lets another thread go and
/// waits for it to finish. Whatever woke it stands still meanwhile, at the
/// point where it wakes the gate's watchers.
struct Interject {
    go: std::sync::Mutex<Option<std::sync::mpsc::Sender<()>>>,
    done: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
}

impl std::task::Wake for Interject {
    fn wake(self: Arc<Self>) {
        let go = self.go.lock().unwrap().take();
        if let Some(go) = go {
            let _ = go.send(());
            let _ = self
                .done
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(2));
        }
    }
}

/// A `pause()` on another thread that lands inside a `resume()` leaves the
/// gate, the clock, `SyncBase` and the last `StateChanged` saying the same
/// thing (#668). `resume()` opened the gate, then resumed the clock: a
/// pause in between found the gate open, paused a clock that was still
/// frozen (nothing), and closed the gate; the resume then ran the clock.
/// The sinks were held while the clock ran, and the next resume released
/// them late by the whole span.
///
/// The pause is made to land there, not hoped for: a watcher of the gate is
/// woken by the resume when it opens the gate, and its waker runs the pause
/// to its end before it lets the resume go on.
#[tokio::test]
async fn a_pause_inside_a_resume_leaves_the_gate_and_the_clock_agreeing() {
    let handle = started_handle();
    handle.pause();
    let mut events = handle.subscribe();

    let (go_tx, go_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let waker = std::task::Waker::from(Arc::new(Interject {
        go: std::sync::Mutex::new(Some(go_tx)),
        done: std::sync::Mutex::new(done_rx),
    }));
    let mut gate = handle.pause.watch_gate();
    let mut changed = std::pin::pin!(gate.changed());
    assert!(
        changed
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending(),
        "nothing has changed the gate yet"
    );

    let interjected = std::thread::scope(|scope| {
        let handle = &handle;
        let pauser = scope.spawn(move || {
            if go_rx.recv_timeout(Duration::from_secs(5)).is_err() {
                return false;
            }
            handle.pause();
            let _ = done_tx.send(());
            true
        });
        handle.resume();
        pauser.join().unwrap()
    });
    assert!(interjected, "the resume never woke the gate's watcher");

    // The pause came last, so the pipeline is paused, all of it.
    assert!(handle.is_paused(), "the gate is open after the last pause");
    assert_eq!(
        handle.pause.clock_is_paused(),
        Some(true),
        "the gate says paused and the clock runs"
    );
    assert_eq!(
        handle.pause.sync_is_paused(),
        Some(true),
        "the gate says paused and SyncBase says it is not"
    );
    assert_eq!(
        last_state_change(&mut events),
        Some(PipelineState::Idle),
        "the last StateChanged does not say paused"
    );
    handle.abort_and_wait().await;
}

/// A run `stop()` winds down is never paused (#668). The wind-down
/// un-pauses, so nothing on the way down waits against a frozen clock
/// (#191); a `pause()` after it froze the clock again, the hang that
/// un-pause is there to prevent.
#[tokio::test]
async fn a_pause_after_stop_does_nothing() {
    let handle = started_handle();
    let mut events = handle.subscribe();
    handle.stop();
    handle.pause();

    assert!(!handle.is_paused(), "a stopping run was paused");
    assert_eq!(
        handle.pause.clock_is_paused(),
        Some(false),
        "a stopping run's clock was frozen"
    );
    assert_eq!(handle.pause.sync_is_paused(), Some(false));
    assert_eq!(
        last_state_change(&mut events),
        None,
        "a pause that did nothing said it did"
    );
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("the stopped run ends")
        .unwrap();
}

/// The wind-down's un-pause says so, as every un-pause does (#745).
/// `stop()` on a paused run opens the gate and plays the tail out, but it
/// posted nothing: the last `StateChanged` said `Idle` while `is_paused()`
/// said the run was not paused, and a player that follows the bus showed
/// "paused" for a run that was ending.
#[tokio::test]
async fn a_stop_while_paused_posts_the_resume() {
    let handle = started_handle();
    let mut events = handle.subscribe();
    handle.pause();
    assert_eq!(last_state_change(&mut events), Some(PipelineState::Idle));

    handle.stop();
    assert!(!handle.is_paused(), "a stopping run is still paused");
    assert_eq!(
        last_state_change(&mut events),
        Some(PipelineState::Running),
        "the wind-down opened the gate and said nothing"
    );
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("the stopped run ends")
        .unwrap();
}

/// An abort un-pauses through the same transition, and says so (#745).
#[tokio::test]
async fn an_abort_while_paused_posts_the_resume() {
    let handle = started_handle();
    let mut events = handle.subscribe();
    handle.pause();
    handle.abort_and_wait().await;
    assert_eq!(
        last_state_change(&mut events),
        Some(PipelineState::Running),
        "the abort opened the gate and said nothing"
    );
}

/// A fatal error on a paused run says on the bus that the run left `Idle`
/// before it says what failed (#745): the un-pause is the first step of the
/// wind-down the error starts, so its `StateChanged` comes before the
/// bus's `Error`. (On the event channel the failing task sends its own
/// `Error` before it returns, and so before the outcome is recorded: there
/// the `Error` comes first.)
#[tokio::test]
async fn a_fatal_error_while_paused_posts_the_resume_before_the_error() {
    let mut handle = started_handle();
    let mut bus = handle.take_bus().unwrap();
    handle.pause();
    // Nothing has yielded to the runtime, so the run has not ended on its
    // own: this error is the outcome, and it starts the wind-down.
    handle
        .outcome
        .fail("sink", &Error::Pipeline("the device went away".into()));
    assert!(!handle.is_paused(), "a failed run is still paused");

    let tail: Vec<String> = std::iter::from_fn(|| bus.poll())
        .filter_map(|msg| match msg.kind {
            crate::pipeline::bus::MessageKind::StateChanged { old, new } => {
                Some(format!("{old:?} -> {new:?}"))
            }
            crate::pipeline::bus::MessageKind::Error { .. } => Some("Error".to_string()),
            _ => None,
        })
        .collect();
    assert!(
        tail.ends_with(&[
            "Running -> Idle".to_string(),
            "Idle -> Running".to_string(),
            "Error".to_string(),
        ]),
        "the bus did not say the run left Idle before it failed: {tail:?}"
    );
    handle.abort_and_wait().await;
}

/// A `Stopper` kept after the run holds neither of the run's channels
/// open, and an `Ended` does not hold the event channel. Both reach
/// `PauseControl`, which posts every pause transition (#745); strong
/// senders there left an `EventReceiver` looping on `recv()`, and a `Bus`
/// on `next()`, waiting for as long as either lived, after the tasks, the
/// handle and the pipeline were gone.
#[tokio::test]
async fn a_kept_stopper_holds_neither_channel_open() {
    let mut handle = started_handle();
    let mut events = handle.subscribe();
    let mut bus = handle.take_bus().unwrap();
    let stopper = handle.stopper();
    let ended = handle.ended();
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("the run ends")
        .unwrap();

    let drained = tokio::time::timeout(Duration::from_secs(1), async {
        while events.recv().await.is_some() {}
    })
    .await;
    assert!(
        drained.is_ok(),
        "a kept Stopper and Ended held the event channel open"
    );
    let mut last = None;
    let drained = tokio::time::timeout(Duration::from_secs(1), async {
        while let Some(message) = bus.next().await {
            last = Some(message.kind);
        }
    })
    .await;
    assert!(
        drained.is_ok(),
        "a kept Stopper and Ended held the bus open (#793)"
    );
    assert!(
        matches!(last, Some(crate::pipeline::bus::MessageKind::Eos)),
        "the run's end reached the bus: {last:?}"
    );
    assert_eq!(ended.await, EndReason::Eos);
    drop(stopper);
}

// ---- A held sink and the stop flag (#746) -----------------------------

/// `total` buffers from an arena of its own, numbered 0, 1, … in their
/// sequence field; `made` counts what it has made.
struct Numbered {
    arena: SharedArena,
    made: Arc<AtomicU64>,
    total: u64,
}

impl Source for Numbered {
    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        let made = self.made.load(Ordering::Relaxed);
        if made == self.total {
            return Ok(ProduceResult::Eos);
        }
        self.arena.reclaim();
        let Some(slot) = self.arena.acquire() else {
            return Ok(ProduceResult::WouldBlock);
        };
        self.made.fetch_add(1, Ordering::Relaxed);
        Ok(ProduceResult::OwnBuffer(Buffer::new(
            MemoryHandle::new(slot),
            Metadata::from_sequence(made),
        )))
    }
}

/// Logs each buffer (`buf:<sequence>`) and each event (`ev:<name>`), and
/// waits in its first consume until the test lets go, without holding a
/// worker.
struct ParkedSink {
    log: Arc<std::sync::Mutex<Vec<String>>>,
    release: Option<Arc<tokio::sync::Notify>>,
}

impl crate::element::AsyncSink for ParkedSink {
    async fn consume(&mut self, ctx: &ConsumeContext<'_>) -> Result<()> {
        let sequence = ctx.metadata().sequence;
        self.log.lock().unwrap().push(format!("buf:{sequence}"));
        if let Some(release) = self.release.take() {
            release.notified().await;
        }
        Ok(())
    }

    fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
        self.log
            .lock()
            .unwrap()
            .push(format!("ev:{}", event.name()));
        Some(event)
    }
}

/// The buffers, the pause and the resume a [`ParkedSink`] logged, in order.
fn held_log(log: &std::sync::Mutex<Vec<String>>) -> Vec<String> {
    log.lock()
        .unwrap()
        .iter()
        .filter(|e| e.starts_with("buf:") || *e == "ev:pause" || *e == "ev:resume")
        .cloned()
        .collect()
}

/// Bounded by the clock. Timers are safe here: the sinks in these tests
/// wait without holding a worker.
async fn wait_until(mut cond: impl FnMut() -> bool, what: &str) {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !cond() {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for {what}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// A sink holding a buffer for a pause ends its hold once the run winds
/// down, whether the gate opens or not (#746). It left the hold only when
/// the gate opened, and while it held a buffer it read nothing behind it:
/// not the end of the stream, and not the stop flag. Every wind-down that
/// goes through `Shutdown::begin` opens the gate, and #668 keeps a pause
/// from closing it again, but the sink was only as safe as that. Here the
/// flag goes up and the gate stays closed, which is what any path that
/// raises the flag without the un-pause leaves.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_held_sink_ends_its_hold_on_the_stop_flag() {
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let made = Arc::new(AtomicU64::new(0));
    let release = Arc::new(tokio::sync::Notify::new());
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "src",
        Numbered {
            arena: SharedArena::new(64, 8).unwrap(),
            made: made.clone(),
            total: 3,
        },
    );
    let sink = pipeline.add_async_sink(
        "sink",
        ParkedSink {
            log: log.clone(),
            release: Some(release.clone()),
        },
    );
    pipeline.link(src, sink).unwrap();
    let handle = Executor::new().start(&mut pipeline).unwrap();

    // The sink waits in its first buffer; the other two queue behind it,
    // and the end of the stream behind them.
    wait_until(
        || made.load(Ordering::Relaxed) == 3 && held_log(&log).contains(&"buf:0".to_string()),
        "the sink to take its first buffer",
    )
    .await;
    handle.pause();
    release.notify_one();
    wait_until(
        || held_log(&log).contains(&"ev:pause".to_string()),
        "the sink to hold for the pause",
    )
    .await;

    // A wind-down that left the gate closed.
    handle.shutdown.stop.store(true, Ordering::Release);
    assert!(handle.is_paused());
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("the held sink waited for the gate after the stop flag: the run never ended")
        .unwrap();
    assert_eq!(
        held_log(&log),
        ["buf:0", "ev:pause", "ev:resume", "buf:1", "buf:2"],
        "the held buffer and the rest of the stream play out after one resume"
    );
}

/// The bridge path's twin (#746): a sink holding for a pause in front of
/// a full RT bridge ends its hold on the stop flag, gate open or not. It
/// waited for the gate or the bridge's eventfd only, and with the bridge
/// full, the RT thread's transform held back by it and the source waiting
/// for room in front of that, neither ever came.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sink_held_behind_a_full_bridge_ends_its_hold_on_the_stop_flag() {
    /// A pass-through on the RT thread.
    struct RtForward;

    impl Transform for RtForward {
        fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            Ok(Output::single(buffer))
        }

        fn execution_hints(&self) -> ExecutionHints {
            ExecutionHints::rt_safe()
        }
    }

    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let release = Arc::new(tokio::sync::Notify::new());
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "src",
        Numbered {
            arena: SharedArena::new(64, 32).unwrap(),
            made: Arc::new(AtomicU64::new(0)),
            total: 24,
        },
    );
    let rt = pipeline.add_transform("rt", RtForward);
    let sink = pipeline.add_async_sink(
        "sink",
        ParkedSink {
            log: log.clone(),
            release: Some(release.clone()),
        },
    );
    pipeline.link(src, rt).unwrap();
    pipeline.link(rt, sink).unwrap();
    let mut config = ExecutorConfig::hybrid();
    config.rt.bridge_capacity = 4;
    let handle = Executor::with_config(config).start(&mut pipeline).unwrap();

    // The sink waits in its first buffer; behind it both bridges fill, the
    // RT transform holds a buffer it has no room for, and the source waits
    // to push the next.
    wait_until(
        || {
            held_log(&log).contains(&"buf:0".to_string())
                && handle.bridges.len() == 2
                && handle.bridges.iter().all(|bridge| bridge.is_full())
        },
        "the bridges to fill",
    )
    .await;
    handle.pause();
    release.notify_one();
    wait_until(
        || held_log(&log).contains(&"ev:pause".to_string()),
        "the sink to hold for the pause",
    )
    .await;

    // A wind-down that left the gate closed.
    handle.shutdown.stop.store(true, Ordering::Release);
    assert!(handle.is_paused());
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("the held sink waited for the gate after the stop flag: the run never ended")
        .unwrap();
    let log = held_log(&log);
    assert_eq!(log[..3], ["buf:0", "ev:pause", "ev:resume"], "{log:?}");
    // What was in flight plays out in order: the two bridges, the buffer
    // the RT transform held, and the one the source was pushing.
    let played: Vec<u64> = log[3..]
        .iter()
        .map(|e| e.strip_prefix("buf:").unwrap().parse().unwrap())
        .collect();
    assert!(played.len() >= 9, "the tail was lost: {log:?}");
    assert_eq!(
        played,
        (1..=played.len() as u64).collect::<Vec<_>>(),
        "the tail was reordered or has a gap: {log:?}"
    );
}
