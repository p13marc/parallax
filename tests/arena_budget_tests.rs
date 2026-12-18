//! Regression tests for #84: a slow consumer must not kill the pipeline.
//!
//! An element that allocates its own output buffers pins one arena slot per
//! buffer in flight. When those arenas were hard-coded to 16 slots behind a
//! 16-deep channel, a consumer that paused for a moment filled the channel, the
//! next `acquire()` found nothing, and the element returned a fatal error — on a
//! live-video path, where the correct answer is to wait or to shed.
//!
//! These use a purpose-built element rather than `JpegEncoder`, which is what
//! the issue reported: `elements::codec` does not compile under default
//! features, so a test written against it would not run in the default CI job.
//! `ArenaTransform` reproduces the same shape — lazy arena, budget-sized,
//! `Error::PoolExhausted` on exhaustion.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::element::{
    ConsumeContext, Output, ProduceContext, ProduceResult, Sink, Source, Transform,
};
use parallax::error::Result;
use parallax::memory::{OutputArena, OutputBudget, SharedArena, defaults};
use parallax::metadata::Metadata;
use parallax::pipeline::{EndReason, Executor, ExecutorConfig, LinkPolicy, Pipeline};

/// Emits `count` small buffers from its own arena, then EOS.
struct CountingSource {
    arena: SharedArena,
    emitted: u64,
    count: u64,
}

impl CountingSource {
    fn new(count: u64) -> Self {
        Self {
            // Deliberately roomy: this test is about the *transform's* arena.
            arena: SharedArena::new(64, 512).unwrap(),
            emitted: 0,
            count,
        }
    }
}

impl Source for CountingSource {
    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        if self.emitted >= self.count {
            return Ok(ProduceResult::Eos);
        }
        self.arena.reclaim();
        let Some(slot) = self.arena.acquire() else {
            return Ok(ProduceResult::WouldBlock);
        };
        let buffer = Buffer::new(
            MemoryHandle::with_len(slot, 8),
            Metadata::from_sequence(self.emitted),
        );
        self.emitted += 1;
        Ok(ProduceResult::OwnBuffer(buffer))
    }

    fn name(&self) -> &str {
        "counting-source"
    }
}

/// The shape every codec element has: an output arena built on the first frame,
/// sized by the executor, reporting exhaustion as `Error::PoolExhausted`.
struct ArenaTransform {
    output: OutputArena,
    /// Slot count of the arena once built, so the test can assert the sizing.
    built_slots: Arc<AtomicUsize>,
    explicit: Option<usize>,
}

impl ArenaTransform {
    fn new() -> Self {
        Self {
            output: OutputArena::new(defaults::MIN_OUTPUT_SLOT_COUNT),
            built_slots: Arc::new(AtomicUsize::new(0)),
            explicit: None,
        }
    }

    fn with_output_slots(mut self, slots: usize) -> Self {
        self.explicit = Some(slots);
        self.output.set_slots(slots);
        self
    }

    fn built_slots(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.built_slots)
    }
}

impl Transform for ArenaTransform {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        let mut slot = self.output.acquire(64, "arenatransform")?;
        slot.data_mut()[..8].copy_from_slice(&[0u8; 8]);

        if let Some(arena) = self.output.arena() {
            self.built_slots
                .store(arena.slot_count(), Ordering::Relaxed);
        }

        Ok(Output::single(Buffer::new(
            MemoryHandle::with_len(slot, 8),
            buffer.metadata().clone(),
        )))
    }

    fn name(&self) -> &str {
        "arena-transform"
    }
}

/// The "slow consumer" from the issue, made deterministic.
///
/// Retains the first `hold_first` buffers — pinning their arena slots exactly
/// as an application sitting on what it pulled would — then releases everything
/// and keeps up from there. Gating on the buffer count rather than the clock
/// matters: these pipelines finish in microseconds, so any wall-clock gate
/// races the run instead of shaping it.
///
/// `hold_first == usize::MAX` is the pathological consumer that never lets go.
struct GatedSink {
    held: Vec<Buffer>,
    hold_first: usize,
    received: Arc<AtomicUsize>,
    goodbye: Goodbye,
}

/// How a sink was told its run ended (`Sink::finish`), if it was.
type Goodbye = Arc<std::sync::Mutex<Option<EndReason>>>;

impl GatedSink {
    fn holding(hold_first: usize) -> Self {
        Self {
            held: Vec::new(),
            hold_first,
            received: Arc::new(AtomicUsize::new(0)),
            goodbye: Goodbye::default(),
        }
    }

    /// A consumer that keeps up: nothing is retained.
    fn prompt() -> Self {
        Self::holding(0)
    }
}

impl Sink for GatedSink {
    fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
        let n = self.received.fetch_add(1, Ordering::SeqCst) + 1;
        if n <= self.hold_first {
            self.held.push(ctx.buffer().clone());
        } else {
            self.held.clear();
        }
        Ok(())
    }

    fn finish(&mut self, reason: EndReason) -> Result<()> {
        *self.goodbye.lock().unwrap() = Some(reason);
        Ok(())
    }

    fn name(&self) -> &str {
        "gated-sink"
    }
}

/// The headline regression, in the exact shape the issue describes: a consumer
/// momentarily holding a full channel's worth of buffers.
///
/// With the old hard-coded 16 slots behind a 16-deep channel, the 17th
/// `acquire()` found nothing and killed the pipeline. The budget makes the
/// arena strictly deeper than the channel, so this is now unreachable — no
/// shedding, no error, every frame delivered.
#[tokio::test]
async fn a_full_channel_no_longer_exhausts_the_arena() {
    let capacity = ExecutorConfig::default().channel_capacity;
    // Two past the old cliff: enough to prove the inequality holds, few enough
    // that no legitimate shedding can occur.
    let frames = capacity as u64 + 2;

    // Retain every one of them: this is the consumer holding a full
    // channel's worth, which is what used to be fatal.
    let sink = GatedSink::holding(frames as usize);
    let received = Arc::clone(&sink.received);
    let transform = ArenaTransform::new();
    let slots = transform.built_slots();

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", CountingSource::new(frames));
    let xfm = pipeline.add_transform("xfm", transform);
    let snk = pipeline.add_sink("sink", sink);
    pipeline.link(src, xfm).unwrap();
    pipeline.link(xfm, snk).unwrap();

    let executor = Executor::with_config(ExecutorConfig::default());
    let handle = executor.start(&mut pipeline).unwrap();

    let result = tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("pipeline hung");

    assert!(
        result.is_ok(),
        "a consumer holding one channel's worth of buffers killed the pipeline: {:?}",
        result.err()
    );
    assert_eq!(
        received.load(Ordering::SeqCst) as u64,
        frames,
        "frames were shed even though the arena should outsize the channel"
    );
    assert!(
        slots.load(Ordering::Relaxed) > capacity,
        "the arena ({} slots) must outgrow the {capacity}-deep channel it feeds",
        slots.load(Ordering::Relaxed)
    );
}

/// Forwards every buffer as it came, and says so (`passthrough`): the
/// producer's slot travels on through this element's links too.
struct Forwarder;

impl Transform for Forwarder {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        Ok(Output::single(buffer))
    }

    fn passthrough(&self) -> bool {
        true
    }
}

/// Takes its time over the first buffer, then keeps up.
struct PausingSink {
    received: Arc<AtomicUsize>,
}

impl parallax::element::AsyncSink for PausingSink {
    async fn consume(&mut self, _ctx: &ConsumeContext<'_>) -> Result<()> {
        if self.received.fetch_add(1, Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        Ok(())
    }
}

/// The player's audio tail (#360): a decoder, then downmix → conform →
/// volume, each forwarding the decoder's buffers, then the device.
///
/// While the device is busy the chain fills, and full it holds every slot
/// in its links *plus one in the hand of each element waiting to send* —
/// a hand per hop, where the in-flight margin counts one consumer's. Four
/// hops is where the two came out equal: the decoder found no slot for its
/// next frame, and instead of waiting on its full output link it threw the
/// frame away, over and over, while two seconds of input queued behind it.
/// Every one of those was a gap in the sound, at the clock master.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_full_passthrough_chain_does_not_exhaust_the_arena_feeding_it() {
    let frames = 200;
    let received = Arc::new(AtomicUsize::new(0));
    let transform = ArenaTransform::new();
    let slots = transform.built_slots();

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", CountingSource::new(frames));
    let xfm = pipeline.add_transform("xfm", transform);
    let downmix = pipeline.add_transform("downmix", Forwarder);
    let conform = pipeline.add_transform("conform", Forwarder);
    let volume = pipeline.add_transform("volume", Forwarder);
    let snk = pipeline.add_async_sink(
        "sink",
        PausingSink {
            received: Arc::clone(&received),
        },
    );
    pipeline.link(src, xfm).unwrap();
    for (from, to) in [
        (xfm, downmix),
        (downmix, conform),
        (conform, volume),
        (volume, snk),
    ] {
        pipeline
            .link_pads_full(from, "src", to, "sink", LinkPolicy::Block, Some(4))
            .unwrap();
    }

    let executor = Executor::with_config(ExecutorConfig::default());
    let handle = executor.start(&mut pipeline).unwrap();
    let result = tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("pipeline hung");
    assert!(result.is_ok(), "{:?}", result.err());

    assert_eq!(
        received.load(Ordering::SeqCst) as u64,
        frames,
        "frames were shed while the chain was full, where the transform should have waited"
    );
    // Four links of four, and a buffer in the hand of each of the four
    // elements behind the transform: twenty, and the transform needs one
    // more to have something to wait with.
    assert!(
        slots.load(Ordering::Relaxed) > 4 * 4 + 4,
        "an arena of {} slots cannot outlast a full chain",
        slots.load(Ordering::Relaxed)
    );
}

/// Retention beyond the in-flight margin *does* shed — and then the pipeline
/// recovers, which is the property that matters.
///
/// The budget covers what the channels hold; an application sitting on buffers
/// it has already pulled is invisible to the executor and can pin arbitrarily
/// many slots (see the module docs on `OutputBudget`). So a consumer that hoards
/// a full channel's worth loses frames — deliberately. What must not happen is
/// the pipeline dying, or staying broken once the consumer catches up.
#[tokio::test]
async fn a_consumer_that_hoards_then_recovers_sheds_but_keeps_running() {
    let capacity = ExecutorConfig::default().channel_capacity;
    let frames = 200u64;
    let hold = capacity + 2;

    let sink = GatedSink::holding(hold);
    let received = Arc::clone(&sink.received);

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", CountingSource::new(frames));
    let xfm = pipeline.add_transform("xfm", ArenaTransform::new());
    let snk = pipeline.add_sink("sink", sink);
    pipeline.link(src, xfm).unwrap();
    pipeline.link(xfm, snk).unwrap();

    let executor = Executor::with_config(ExecutorConfig::default());
    let handle = executor.start(&mut pipeline).unwrap();

    let result = tokio::time::timeout(Duration::from_secs(15), handle.wait())
        .await
        .expect("pipeline hung");

    assert!(
        result.is_ok(),
        "hoarding must shed, not kill the pipeline: {:?}",
        result.err()
    );

    // Recovery is the assertion: the run continued well past the burst rather
    // than wedging at the point the arena first ran dry.
    let got = received.load(Ordering::SeqCst) as u64;
    assert!(
        got > hold as u64 + 50,
        "only {got} of {frames} frames arrived — the pipeline never recovered \
         from the burst"
    );
}

/// The case no budget can bound: the consumer never lets go. The pipeline must
/// degrade to shedding, not die.
#[tokio::test]
async fn a_consumer_that_never_releases_sheds_instead_of_dying() {
    // Never lets go of anything: no budget can bound this.
    let sink = GatedSink::holding(usize::MAX);
    let received = Arc::clone(&sink.received);

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", CountingSource::new(200));
    let xfm = pipeline.add_transform("xfm", ArenaTransform::new());
    let snk = pipeline.add_sink("sink", sink);
    pipeline.link(src, xfm).unwrap();
    pipeline.link(xfm, snk).unwrap();

    let executor = Executor::with_config(ExecutorConfig::default());
    let handle = executor.start(&mut pipeline).unwrap();

    let result = tokio::time::timeout(Duration::from_secs(15), handle.wait())
        .await
        .expect("pipeline hung instead of shedding");

    assert!(
        result.is_ok(),
        "arena exhaustion should shed, not fail the pipeline: {:?}",
        result.err()
    );
    // Some frames were shed — that is the point — but the run completed and the
    // sink saw real work rather than an immediate error.
    let got = received.load(Ordering::SeqCst);
    assert!(got > 0, "the sink received nothing at all");
    assert!(
        got < 200,
        "expected some shedding with a consumer holding every buffer, got all {got}"
    );
}

/// `shed_fatal_after` is the opt-in for work where silent degradation is worse
/// than stopping.
#[tokio::test]
async fn shed_fatal_after_turns_shedding_back_into_a_failure() {
    let sink = GatedSink::holding(usize::MAX);
    let goodbye = sink.goodbye.clone();

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", CountingSource::new(500));
    let xfm = pipeline.add_transform("xfm", ArenaTransform::new());
    let snk = pipeline.add_sink("sink", sink);
    pipeline.link(src, xfm).unwrap();
    pipeline.link(xfm, snk).unwrap();

    let executor = Executor::with_config(ExecutorConfig::default().with_shed_fatal_after(5));
    let handle = executor.start(&mut pipeline).unwrap();

    let result = tokio::time::timeout(Duration::from_secs(15), handle.wait())
        .await
        .expect("pipeline hung");

    let err = result.expect_err("shed_fatal_after(5) should have failed the run");
    assert!(format!("{err}").contains("shed"), "unhelpful error: {err}");
    // #535: the transform's limit is an error like any other. The sink below
    // is told why the stream ended; it used to see its link close and be
    // told `Aborted`.
    let goodbye = goodbye.lock().unwrap().clone();
    assert!(
        matches!(&goodbye, Some(EndReason::Error(e)) if e.to_string().contains("shed")),
        "the sink was told {goodbye:?}"
    );
}

/// A sink whose allocation fails for the first `fail_first` buffers — the
/// shape of an encoder-backed sink whose output arena is momentarily full.
struct ExhaustedSink {
    fail_first: usize,
    seen: usize,
    consumed: Arc<AtomicUsize>,
    goodbye: Goodbye,
}

impl ExhaustedSink {
    fn failing(fail_first: usize) -> Self {
        Self {
            fail_first,
            seen: 0,
            consumed: Arc::new(AtomicUsize::new(0)),
            goodbye: Goodbye::default(),
        }
    }

    fn consumed(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.consumed)
    }
}

impl Sink for ExhaustedSink {
    fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
        self.seen += 1;
        if self.seen <= self.fail_first {
            return Err(parallax::error::Error::PoolExhausted);
        }
        self.consumed.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn finish(&mut self, reason: EndReason) -> Result<()> {
        *self.goodbye.lock().unwrap() = Some(reason);
        Ok(())
    }

    fn name(&self) -> &str {
        "exhausted-sink"
    }
}

/// #174: `PoolExhausted` from a *sink* must shed the frame, not kill the run —
/// the same contract transforms have had since #84.
#[tokio::test]
async fn a_sink_that_cannot_allocate_sheds_instead_of_dying() {
    let sink = ExhaustedSink::failing(10);
    let consumed = sink.consumed();

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", CountingSource::new(50));
    let snk = pipeline.add_sink("sink", sink);
    pipeline.link(src, snk).unwrap();

    let executor = Executor::with_config(ExecutorConfig::default());
    let handle = executor.start(&mut pipeline).unwrap();

    let result = tokio::time::timeout(Duration::from_secs(15), handle.wait())
        .await
        .expect("pipeline hung");

    assert!(
        result.is_ok(),
        "sink exhaustion should shed, not fail the pipeline: {:?}",
        result.err()
    );
    let got = consumed.load(Ordering::SeqCst);
    assert_eq!(
        got, 40,
        "the 10 exhausted frames should shed and the remaining 40 arrive"
    );
}

/// `shed_fatal_after` applies to the sink arm too — the policy is uniform.
#[tokio::test]
async fn sink_shedding_respects_shed_fatal_after() {
    let sink = ExhaustedSink::failing(usize::MAX);
    let goodbye = sink.goodbye.clone();

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", CountingSource::new(500));
    let snk = pipeline.add_sink("sink", sink);
    pipeline.link(src, snk).unwrap();

    let executor = Executor::with_config(ExecutorConfig::default().with_shed_fatal_after(5));
    let handle = executor.start(&mut pipeline).unwrap();

    let result = tokio::time::timeout(Duration::from_secs(15), handle.wait())
        .await
        .expect("pipeline hung");

    let err = result.expect_err("shed_fatal_after(5) should have failed the run");
    assert!(format!("{err}").contains("shed"), "unhelpful error: {err}");
    // #535: the sink's own limit still gives it its goodbye, with the
    // reason. That exit used to skip `finish` (an `Mp4FileSink` wrote no
    // `moov`).
    let goodbye = goodbye.lock().unwrap().clone();
    assert!(
        matches!(&goodbye, Some(EndReason::Error(e)) if e.to_string().contains("shed")),
        "the sink was told {goodbye:?}"
    );
}

/// The arena tracks the channel it feeds, whatever the channel's depth.
#[tokio::test]
async fn the_arena_scales_with_the_channel_capacity() {
    for capacity in [4usize, 64, 128] {
        let transform = ArenaTransform::new();
        let slots = transform.built_slots();

        let mut pipeline = Pipeline::new();
        let src = pipeline.add_source("src", CountingSource::new(4));
        let xfm = pipeline.add_transform("xfm", transform);
        let snk = pipeline.add_sink("sink", GatedSink::prompt());
        pipeline.link(src, xfm).unwrap();
        pipeline.link(xfm, snk).unwrap();

        let executor =
            Executor::with_config(ExecutorConfig::default().with_channel_capacity(capacity));
        let handle = executor.start(&mut pipeline).unwrap();
        tokio::time::timeout(Duration::from_secs(10), handle.wait())
            .await
            .expect("pipeline hung")
            .unwrap();

        let built = slots.load(Ordering::Relaxed);
        assert!(
            built > capacity,
            "capacity {capacity} got only {built} slots — the inequality this \
             whole mechanism exists to maintain is broken"
        );
    }
}

/// Fan-out shares slots, so the budget follows the deepest branch rather than
/// the sum. Summing would over-allocate by up to N×.
#[tokio::test]
async fn fan_out_sizes_from_the_deepest_branch_not_the_total() {
    let transform = ArenaTransform::new();
    let slots = transform.built_slots();

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", CountingSource::new(4));
    let xfm = pipeline.add_transform("xfm", transform);
    let a = pipeline.add_sink("a", GatedSink::prompt());
    let b = pipeline.add_sink("b", GatedSink::prompt());
    pipeline.link(src, xfm).unwrap();
    pipeline
        .link_pads_full(xfm, "src", a, "sink", LinkPolicy::Block, Some(8))
        .unwrap();
    pipeline
        .link_pads_full(xfm, "src", b, "sink", LinkPolicy::Block, Some(64))
        .unwrap();

    let executor = Executor::with_config(ExecutorConfig::default());
    let handle = executor.start(&mut pipeline).unwrap();
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("pipeline hung")
        .unwrap();

    let built = slots.load(Ordering::Relaxed);
    let margin = defaults::IN_FLIGHT_MARGIN;
    assert_eq!(
        built,
        64 + margin,
        "expected max(8, 64) + {margin}; a sum would have given {}",
        8 + 64 + margin
    );
}

/// An explicit slot count wins over the executor's, even when it is too small.
#[tokio::test]
async fn an_explicit_slot_count_overrides_the_budget() {
    let transform = ArenaTransform::new().with_output_slots(3);
    let slots = transform.built_slots();

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", CountingSource::new(4));
    let xfm = pipeline.add_transform("xfm", transform);
    let snk = pipeline.add_sink("sink", GatedSink::prompt());
    pipeline.link(src, xfm).unwrap();
    pipeline.link(xfm, snk).unwrap();

    let executor = Executor::with_config(ExecutorConfig::default());
    let handle = executor.start(&mut pipeline).unwrap();
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("pipeline hung")
        .unwrap();

    assert_eq!(slots.load(Ordering::Relaxed), 3);
}

// ---------------------------------------------------------------------------
// #91: the same budget, for the element kinds that could not receive one.
//
// `set_output_budget` lived only on `Element`/`Transform`, so a `Source`, an
// `AsyncSource` and a `Muxer` all ran on whatever slot count they hard-coded.
// And a source cannot use the transform's answer to exhaustion: nothing sheds a
// source's `PoolExhausted`, so it has to stall via `try_acquire` -> `WouldBlock`
// instead.
// ---------------------------------------------------------------------------

/// Slots for the stalling source's arena. Small enough that the sink below can
/// exhaust it by holding, big enough that holding still leaves one in flight.
const SOURCE_SLOTS: usize = 4;

/// A `Source` with its own `OutputArena`, pinned small so exhaustion is
/// reachable, that stalls rather than failing when the arena is full.
struct StallingSource {
    output: OutputArena,
    emitted: u64,
    count: u64,
    stalls: Arc<AtomicUsize>,
    built_slots: Arc<AtomicUsize>,
}

impl StallingSource {
    fn new(count: u64) -> Self {
        Self {
            output: OutputArena::new(defaults::MIN_OUTPUT_SLOT_COUNT),
            emitted: 0,
            count,
            stalls: Arc::new(AtomicUsize::new(0)),
            built_slots: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn with_output_slots(mut self, slots: usize) -> Self {
        self.output.set_slots(slots);
        self
    }
}

impl Source for StallingSource {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        if self.emitted >= self.count {
            return Ok(ProduceResult::Eos);
        }

        let Some(slot) = self.output.try_acquire(64, "stalling-source")? else {
            self.stalls.fetch_add(1, Ordering::Relaxed);
            return Ok(ProduceResult::WouldBlock);
        };
        if let Some(arena) = self.output.arena() {
            self.built_slots
                .store(arena.slot_count(), Ordering::Relaxed);
        }

        // The sequence advances only once the slot is secured. Incrementing
        // before the stall would leave a hole for a frame never emitted.
        let buffer = Buffer::new(
            MemoryHandle::with_len(slot, 8),
            Metadata::from_sequence(self.emitted),
        );
        self.emitted += 1;
        Ok(ProduceResult::OwnBuffer(buffer))
    }

    fn name(&self) -> &str {
        "stalling-source"
    }
}

/// Records the sequence number of everything it receives, and holds on to the
/// buffers so the source's arena really does run dry.
struct SequenceSink {
    held: Vec<Buffer>,
    seen: Arc<std::sync::Mutex<Vec<u64>>>,
}

impl SequenceSink {
    fn new() -> Self {
        Self {
            held: Vec::new(),
            seen: Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }
}

impl Sink for SequenceSink {
    fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
        self.seen
            .lock()
            .unwrap()
            .push(ctx.buffer().metadata().sequence);
        // Hold all but one of the source's slots, then let go. The source
        // runs dry while the sink is holding and recovers when it clears —
        // strictly fewer than the arena has, or neither side can progress.
        if self.held.len() < SOURCE_SLOTS - 1 {
            self.held.push(ctx.buffer().clone());
        } else {
            self.held.clear();
        }
        Ok(())
    }

    fn name(&self) -> &str {
        "sequence-sink"
    }
}

/// The #91 headline for sources: a full arena must stall, not kill the run —
/// and stalling must not skip a sequence number.
#[tokio::test]
async fn a_source_with_a_full_arena_stalls_instead_of_dying() {
    let frames = 40u64;
    // Small enough that the sink's hold guarantees exhaustion.
    let source = StallingSource::new(frames).with_output_slots(SOURCE_SLOTS);
    let stalls = Arc::clone(&source.stalls);

    let sink = SequenceSink::new();
    let seen = Arc::clone(&sink.seen);

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", source);
    let snk = pipeline.add_sink("sink", sink);
    pipeline.link(src, snk).unwrap();

    let executor = Executor::with_config(ExecutorConfig::default());
    let handle = executor.start(&mut pipeline).unwrap();
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("a stalled source hung the pipeline")
        .expect("a full source arena killed the pipeline");

    assert!(
        stalls.load(Ordering::Relaxed) > 0,
        "the arena never ran dry, so this test proves nothing"
    );

    let seen = seen.lock().unwrap();
    let expected: Vec<u64> = (0..frames).collect();
    assert_eq!(
        *seen, expected,
        "stalling lost or skipped a sequence number"
    );
}

/// The proof that `SourceAdapter` forwards the budget: a plain `Source` must
/// end up with an arena deeper than the channel it feeds.
#[tokio::test]
async fn the_budget_reaches_a_plain_source() {
    let capacity = 64;
    let source = StallingSource::new(4);
    let built = Arc::clone(&source.built_slots);

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", source);
    let snk = pipeline.add_sink("sink", GatedSink::prompt());
    pipeline
        .link_pads_full(src, "src", snk, "sink", LinkPolicy::Block, Some(capacity))
        .unwrap();

    let executor = Executor::with_config(ExecutorConfig::default());
    let handle = executor.start(&mut pipeline).unwrap();
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("pipeline hung")
        .unwrap();

    assert_eq!(
        built.load(Ordering::Relaxed),
        capacity + defaults::IN_FLIGHT_MARGIN,
        "the budget never reached the Source"
    );
}

/// An element whose output size follows its input has no ceiling to enforce.
/// Before `grow_to_fit` the hand-rolled version of this indexed straight into a
/// too-small slot and panicked — which is what all eleven RTP pay/depayloaders
/// did behind a fixed 256 KiB slot.
struct GrowingTransform {
    output: OutputArena,
}

impl GrowingTransform {
    fn new(grow: bool) -> Self {
        let mut output = OutputArena::new(defaults::MIN_OUTPUT_SLOT_COUNT).with_min_slot_size(1024);
        output.set_grow_to_fit(grow);
        Self { output }
    }
}

impl Transform for GrowingTransform {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        // Output grows with the sequence number: buffer N is (N + 1) KiB.
        let want = (buffer.metadata().sequence as usize + 1) * 1024;
        let mut slot = self.output.acquire(want, "growing-transform")?;
        slot.data_mut()[..want].fill(0xAB);
        Ok(Output::single(Buffer::new(
            MemoryHandle::with_len(slot, want),
            buffer.metadata().clone(),
        )))
    }

    fn name(&self) -> &str {
        "growing-transform"
    }
}

async fn run_growing(grow: bool) -> Result<()> {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", CountingSource::new(8));
    let xfm = pipeline.add_transform("xfm", GrowingTransform::new(grow));
    let snk = pipeline.add_sink("sink", GatedSink::prompt());
    pipeline.link(src, xfm).unwrap();
    pipeline.link(xfm, snk).unwrap();

    let executor = Executor::with_config(ExecutorConfig::default());
    let handle = executor.start(&mut pipeline).unwrap();
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("pipeline hung")
}

#[tokio::test]
async fn an_oversized_payload_grows_the_arena_rather_than_panicking() {
    run_growing(true)
        .await
        .expect("grow_to_fit must widen the arena, not fail");
}

/// The strict half: without growth an oversized payload is a plain error naming
/// the cause, never a panic indexing off the end of a slot.
#[tokio::test]
async fn without_grow_to_fit_an_oversized_payload_is_an_error_not_a_panic() {
    let err = run_growing(false)
        .await
        .expect_err("a fixed-size arena must reject a payload it cannot hold");
    let msg = err.to_string();
    assert!(
        msg.contains("output slot") && msg.contains("needs"),
        "expected a slot-size error, got: {msg}"
    );
    assert!(
        !msg.contains("panicked"),
        "an oversized payload must not panic: {msg}"
    );
}
