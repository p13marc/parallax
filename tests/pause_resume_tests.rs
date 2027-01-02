//! Integration tests for runtime pause/resume/position (#71).

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::clock::ClockTime;
use parallax::elements::{AppSrc, NullSink, NullSource};
use parallax::memory::SharedArena;
use parallax::metadata::Metadata;
use parallax::pipeline::bus::MessageKind;
use parallax::pipeline::probe::{PadRef, ProbeReturn, ProbeType};
use parallax::pipeline::{Executor, Pipeline, PipelineState};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

fn arena() -> &'static SharedArena {
    static ARENA: OnceLock<SharedArena> = OnceLock::new();
    ARENA.get_or_init(|| SharedArena::new(64, 512).unwrap())
}

fn buffer_with_pts(pts_ns: u64) -> Buffer {
    // Endless producers (CountingDemux) cycle far more buffers than the
    // arena has slots; reclaim returns the released ones first.
    arena().reclaim();
    let slot = arena().acquire().expect("test arena exhausted");
    let mut metadata = Metadata::new();
    metadata.pts = ClockTime::from_nanos(pts_ns);
    Buffer::new(MemoryHandle::with_len(slot, 8), metadata)
}

async fn wait_until(mut cond: impl FnMut() -> bool, what: &str) {
    // Bounded by the clock, not by an iteration count. `for _ in 0..2000` with
    // a 5 ms sleep is ten seconds only while timers fire on time; under
    // starvation each sleep costs far more and the real ceiling is unbounded,
    // so an overrun gets killed by nextest's terminate-after with no output at
    // all rather than panicking with `what`. That is how a hang in this file
    // cost three CI rounds to identify.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !cond() {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for {what}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// Wait until a paused graph has wedged (#531): the link in front of the
/// sink full, and nothing consumed across three looks spaced well past one
/// of `SlowSink`'s 20 ms buffers. Bounded by the clock, as `wait_until` is.
async fn wait_for_wedge(
    consumed: &std::sync::Mutex<Vec<u64>>,
    in_front: &parallax::pipeline::flow::FlowStateHandle,
) {
    use parallax::pipeline::flow::FlowSignal;
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let mut last = usize::MAX;
    let mut steady = 0;
    loop {
        let now = consumed.lock().unwrap().len();
        if in_front.signal() == FlowSignal::Busy && now == last {
            steady += 1;
        } else {
            steady = 0;
        }
        if steady == 3 {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for the paused graph to wedge: link full, sink idle"
        );
        last = now;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Pause stops delivery; resume restarts it; the counters prove both.
#[tokio::test(flavor = "multi_thread")]
async fn pause_stops_the_stream_and_resume_restarts_it() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(u64::MAX));
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, sink).unwrap();

    let delivered = Arc::new(AtomicU64::new(0));
    let delivered_probe = delivered.clone();
    let _ = pipeline.add_probe(PadRef::sink(sink), ProbeType::BUFFER, move |_| {
        delivered_probe.fetch_add(1, Ordering::Relaxed);
        ProbeReturn::Ok
    });

    let executor = Executor::new();
    let handle = executor.start(&mut pipeline).unwrap();

    wait_until(|| delivered.load(Ordering::Relaxed) > 0, "first delivery").await;

    handle.pause();
    assert!(handle.is_paused());
    // Let the gated source's in-flight buffers drain, then the count must
    // hold still.
    tokio::time::sleep(Duration::from_millis(100)).await;
    let frozen = delivered.load(Ordering::Relaxed);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(
        delivered.load(Ordering::Relaxed),
        frozen,
        "buffers were delivered while paused"
    );

    handle.resume();
    assert!(!handle.is_paused());
    wait_until(
        || delivered.load(Ordering::Relaxed) > frozen,
        "delivery after resume",
    )
    .await;

    handle.stop();
    handle.wait().await.unwrap();
}

/// Pause/resume post the matching StateChanged transitions on the bus.
#[tokio::test(flavor = "multi_thread")]
async fn pause_and_resume_post_state_changes() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(u64::MAX));
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, sink).unwrap();

    let executor = Executor::new();
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();

    handle.pause();
    handle.pause(); // idempotent: must not post a second transition
    handle.resume();

    handle.stop();
    handle.wait().await.unwrap();

    let mut transitions = Vec::new();
    while let Some(msg) = bus.poll() {
        if let MessageKind::StateChanged { old, new } = msg.kind {
            transitions.push((old, new));
        }
    }
    // Startup itself posts Suspended→Idle and Idle→Running, so anchor on the
    // pause transition and count from there.
    let paused = (PipelineState::Running, PipelineState::Idle);
    let resumed = (PipelineState::Idle, PipelineState::Running);
    assert_eq!(
        transitions.iter().filter(|t| **t == paused).count(),
        1,
        "exactly one pause transition (second pause() was a no-op): {transitions:?}"
    );
    let pause_at = transitions.iter().position(|t| *t == paused).unwrap();
    assert_eq!(
        transitions[pause_at + 1..]
            .iter()
            .filter(|t| **t == resumed)
            .count(),
        1,
        "exactly one resume transition after the pause: {transitions:?}"
    );
}

/// `stop()` on a paused run tells the bus the run left `Idle`, and has
/// told it by the time it returns (#745). The wind-down opens the gate and
/// plays the tail out; it used to post nothing, so the last `StateChanged`
/// a player saw said the run was paused while it played out and ended.
///
/// What is on the bus when `stop()` returns is checked, not the order
/// against the `Eos`: a paused source leaves its hold as soon as it sees
/// the stop flag, which `stop()` raises before it opens the gate (#668),
/// so on a loaded machine the run could in principle end in between.
#[tokio::test(flavor = "multi_thread")]
async fn a_stop_while_paused_posts_the_resume_before_it_returns() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(u64::MAX));
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, sink).unwrap();

    let mut handle = Executor::new().start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();
    handle.pause();
    handle.stop();
    assert!(!handle.is_paused(), "a stopping run is still paused");
    let at_stop: Vec<MessageKind> = std::iter::from_fn(|| bus.poll()).map(|m| m.kind).collect();
    let transitions: Vec<(PipelineState, PipelineState)> = at_stop
        .iter()
        .filter_map(|kind| match kind {
            MessageKind::StateChanged { old, new } => Some((*old, *new)),
            _ => None,
        })
        .collect();
    assert!(
        transitions.ends_with(&[
            (PipelineState::Running, PipelineState::Idle),
            (PipelineState::Idle, PipelineState::Running),
        ]),
        "the stop opened the gate and said nothing: {transitions:?}"
    );

    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("stop() while paused must not hang")
        .unwrap();
    let after: Vec<MessageKind> = std::iter::from_fn(|| bus.poll()).map(|m| m.kind).collect();
    assert!(
        !after
            .iter()
            .any(|kind| matches!(kind, MessageKind::StateChanged { .. })),
        "the run changed state again after the stop: {after:?}"
    );
    assert!(
        at_stop
            .iter()
            .chain(&after)
            .any(|kind| matches!(kind, MessageKind::Eos)),
        "the stopped run posted no Eos: {at_stop:?} {after:?}"
    );
}

/// Pause gates a *source-style demuxer* — the topology where it used to gate
/// nothing at all (#156): the player's only producer is `add_demuxer`, and
/// `spawn_demuxer_task` had no pause_rx.
#[tokio::test(flavor = "multi_thread")]
async fn pause_gates_a_source_style_demuxer() {
    use parallax::element::{Demuxer, DemuxerProduce, PadAddedCallback, PadId, RoutedOutput};
    use parallax::format::Caps;

    /// Endless one-pad demuxer that owns its "reader" (a counter).
    struct CountingDemux {
        seq: u64,
        outputs: Vec<(PadId, Caps)>,
    }

    impl Demuxer for CountingDemux {
        fn demux(&mut self, _buffer: Buffer) -> parallax::error::Result<RoutedOutput> {
            unreachable!("source-style: driven through produce()")
        }

        fn produce(&mut self) -> parallax::error::Result<DemuxerProduce> {
            let buffer = buffer_with_pts(self.seq * 1_000);
            self.seq += 1;
            Ok(DemuxerProduce::Routed(RoutedOutput::single(
                PadId(0),
                buffer,
            )))
        }

        fn pad_name(&self, _pad: PadId) -> String {
            "data".into()
        }

        fn outputs(&self) -> &[(PadId, Caps)] {
            &self.outputs
        }

        fn on_pad_added(&mut self, _callback: PadAddedCallback) {}
    }

    let mut pipeline = Pipeline::new();
    let node = pipeline.add_demuxer(
        "demux",
        CountingDemux {
            seq: 0,
            outputs: vec![(PadId(0), Caps::any())],
        },
    );
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link_pads(node, "data", sink, "sink").unwrap();

    let delivered = Arc::new(AtomicU64::new(0));
    let delivered_probe = delivered.clone();
    let _ = pipeline.add_probe(PadRef::sink(sink), ProbeType::BUFFER, move |_| {
        delivered_probe.fetch_add(1, Ordering::Relaxed);
        ProbeReturn::Ok
    });

    let executor = Executor::new();
    let handle = executor.start(&mut pipeline).unwrap();

    wait_until(|| delivered.load(Ordering::Relaxed) > 0, "first delivery").await;

    handle.pause();
    // Drain the in-flight tail, then the count must hold still — before the
    // fix the demuxer kept producing and this grew by thousands.
    tokio::time::sleep(Duration::from_millis(100)).await;
    let frozen = delivered.load(Ordering::Relaxed);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(
        delivered.load(Ordering::Relaxed),
        frozen,
        "a paused source-style demuxer kept delivering"
    );

    handle.resume();
    wait_until(
        || delivered.load(Ordering::Relaxed) > frozen,
        "delivery after resume",
    )
    .await;

    handle.stop();
    handle.wait().await.unwrap();
}

/// A paused sink delivers Pause/Resume to its element exactly once per
/// transition, holds (not drops) the buffer it stashed while paused, and
/// replays everything in order on resume.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_paused_sink_delivers_pause_resume_and_replays_the_stash() {
    use parallax::element::{ConsumeContext, Sink};
    use parallax::event::Event;
    use std::sync::Mutex;

    /// Records every consume and every downstream event, in arrival order.
    struct LoggingSink {
        log: Arc<Mutex<Vec<String>>>,
        first: bool,
    }

    impl Sink for LoggingSink {
        fn consume(&mut self, ctx: &ConsumeContext) -> parallax::error::Result<()> {
            let pts = ctx.metadata().pts.nanos();
            self.log.lock().unwrap().push(format!("buf:{pts}"));
            // The first consume is long enough that the test's pause() —
            // issued a few ms after "buf:1000" appears — deterministically
            // lands while this buffer is in flight and the rest of the burst
            // is still queued: what this test is about is the stash.
            if self.first {
                self.first = false;
                std::thread::sleep(Duration::from_millis(150));
            } else {
                std::thread::sleep(Duration::from_millis(10));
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

    let log = Arc::new(Mutex::new(Vec::new()));
    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(32);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let sink = pipeline.add_sink(
        "sink",
        LoggingSink {
            log: log.clone(),
            first: true,
        },
    );
    pipeline.link(src, sink).unwrap();

    let executor = Executor::new();
    let handle = executor.start(&mut pipeline).unwrap();

    // A burst of five; the sink is chewing on the first when pause() lands.
    for pts in [1_000u64, 2_000, 3_000, 4_000, 5_000] {
        src_handle.push_buffer(buffer_with_pts(pts)).await.unwrap();
    }
    // Poll with yield_now, not a timer: the sink's deliberately *blocking*
    // consume can stall the tokio time driver, and a timer-based wait would
    // wake only after the whole burst has drained — pause() must land inside
    // the first consume's window.
    let t0 = std::time::Instant::now();
    while !log.lock().unwrap().iter().any(|e| e == "buf:1000") {
        assert!(
            t0.elapsed() < Duration::from_secs(10),
            "first consume never came"
        );
        tokio::task::yield_now().await;
    }
    handle.pause();
    handle.pause(); // idempotent: must not deliver a second Pause event

    // Wait for the sink to actually observe the gate before sampling.
    //
    // The margin here used to be zero: `pause()` lands microseconds into the
    // sink's deliberate 150 ms block, the sink can only see the gate when that
    // `consume` returns — at ~t+150 ms — and the old code sampled `frozen`
    // after its own `sleep(150ms)`, the same instant. A few milliseconds of
    // contention put "ev:pause" on the wrong side of the sample and the
    // assertion fired. `yield_now`, not a timer, because the sink's blocking
    // consume is exactly the case CLAUDE.md warns about.
    let t1 = std::time::Instant::now();
    while !log.lock().unwrap().iter().any(|e| e == "ev:pause") {
        assert!(
            t1.elapsed() < Duration::from_secs(10),
            "the sink never saw the pause: {:?}",
            log.lock().unwrap()
        );
        tokio::task::yield_now().await;
    }

    // While paused nothing more is consumed (the stash is held, not played).
    let frozen = log.lock().unwrap().len();
    tokio::time::sleep(Duration::from_millis(200)).await;
    // Snapshot once. Locking twice inside `assert_eq!` deadlocks the test
    // against itself: the macro expands to `match (&$left, &$right)`, and a
    // temporary in a match scrutinee lives to the end of the match — so the
    // guard from the left operand is still held when the failure arm formats
    // the message. `std::sync::Mutex` is not reentrant, so the failure path
    // hung for 120 s and printed nothing, which is why this took three CI
    // rounds to find.
    let (len, snapshot) = {
        let guard = log.lock().unwrap();
        (guard.len(), guard.clone())
    };
    assert_eq!(
        len, frozen,
        "the sink kept working while paused: {snapshot:?}"
    );

    handle.resume();
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "buf:5000"),
        "the full burst after resume",
    )
    .await;

    src_handle.end_stream();
    // Bounded, like `pause_with_full_block_links_resumes_to_eos` below: an
    // unbounded join here turns any regression into a silent 120 s kill.
    tokio::time::timeout(Duration::from_secs(30), handle.wait())
        .await
        .expect("the pipeline never finished")
        .unwrap();

    let log = log.lock().unwrap();
    let buffers: Vec<&String> = log.iter().filter(|e| e.starts_with("buf:")).collect();
    assert_eq!(
        buffers,
        ["buf:1000", "buf:2000", "buf:3000", "buf:4000", "buf:5000"],
        "pause lost or reordered buffers: {log:?}"
    );
    assert_eq!(
        log.iter().filter(|e| *e == "ev:pause").count(),
        1,
        "exactly one Pause event: {log:?}"
    );
    assert_eq!(
        log.iter().filter(|e| *e == "ev:resume").count(),
        1,
        "exactly one Resume event: {log:?}"
    );
    let pause_at = log.iter().position(|e| e == "ev:pause").unwrap();
    let resume_at = log.iter().position(|e| e == "ev:resume").unwrap();
    assert!(pause_at < resume_at, "Pause precedes Resume: {log:?}");
    assert!(
        !log[pause_at..resume_at]
            .iter()
            .any(|e| e.starts_with("buf:")),
        "a buffer was consumed between Pause and Resume: {log:?}"
    );
}

/// #615: a sink parked on an idle channel holds for a pause too. It saw the
/// gate only with the next message, and consumed that message first: a
/// buffer still in a transform when the pipeline paused (the first picture
/// after a seek that landed while paused, in the player) was presented
/// while paused.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_idle_sink_holds_what_arrives_while_paused() {
    use parallax::element::{AsyncTransform, ConsumeContext, Output, Sink};
    use parallax::event::Event;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;

    /// Says when it has a buffer, and holds it until the test lets go.
    /// Awaiting, not blocking: a blocked worker can stall the runtime's
    /// timers, and the test's own waits with them.
    struct Held {
        busy: Arc<AtomicBool>,
        release: Arc<tokio::sync::Notify>,
    }

    impl AsyncTransform for Held {
        async fn transform(&mut self, buffer: Buffer) -> parallax::error::Result<Output> {
            self.busy.store(true, Ordering::Release);
            self.release.notified().await;
            Ok(Output::single(buffer))
        }
    }

    struct LoggingSink(Arc<Mutex<Vec<String>>>);

    impl Sink for LoggingSink {
        fn consume(&mut self, ctx: &ConsumeContext) -> parallax::error::Result<()> {
            let pts = ctx.metadata().pts.nanos();
            self.0.lock().unwrap().push(format!("buf:{pts}"));
            Ok(())
        }

        fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
            self.0.lock().unwrap().push(format!("ev:{}", event.name()));
            Some(event)
        }
    }

    let log = Arc::new(Mutex::new(Vec::new()));
    let busy = Arc::new(AtomicBool::new(false));
    let release = Arc::new(tokio::sync::Notify::new());
    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(4);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let slow = pipeline.add_async_transform(
        "held",
        Held {
            busy: busy.clone(),
            release: release.clone(),
        },
    );
    let sink = pipeline.add_sink("sink", LoggingSink(log.clone()));
    pipeline.link(src, slow).unwrap();
    pipeline.link(slow, sink).unwrap();
    // The transform's src pad: its probe runs as the buffer goes onto the
    // sink's link, which is what the window below has to start after.
    let sent = Arc::new(AtomicU64::new(0));
    let sent_probe = sent.clone();
    let _ = pipeline.add_probe(PadRef::src(slow), ProbeType::BUFFER, move |_| {
        sent_probe.fetch_add(1, Ordering::Relaxed);
        ProbeReturn::Ok
    });
    let handle = Executor::new().start(&mut pipeline).unwrap();

    // The sink is idle, parked on an empty channel, while the one buffer is
    // in the transform; the pause lands then.
    src_handle
        .push_buffer(buffer_with_pts(1_000))
        .await
        .unwrap();
    wait_until(
        || busy.load(Ordering::Acquire),
        "the transform takes the buffer",
    )
    .await;
    handle.pause();
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "ev:pause"),
        "the idle sink sees the pause",
    )
    .await;
    // The transform lets go and sends while paused: held, not consumed.
    // The window starts once the buffer is on its way to the sink (#706):
    // a bare sleep passed on a loaded runner whenever the buffer had not
    // got there yet, hold or no hold.
    release.notify_one();
    wait_until(
        || sent.load(Ordering::Relaxed) == 1,
        "the buffer to leave the transform for the sink's link",
    )
    .await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    let seen = |log: &[String]| -> Vec<String> {
        log.iter()
            .filter(|e| e.starts_with("buf:") || *e == "ev:pause" || *e == "ev:resume")
            .cloned()
            .collect()
    };
    let snapshot = seen(&log.lock().unwrap());
    assert_eq!(snapshot, ["ev:pause"], "consumed while paused");

    handle.resume();
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "buf:1000"),
        "the buffer after resume",
    )
    .await;
    src_handle.end_stream();
    tokio::time::timeout(Duration::from_secs(30), handle.wait())
        .await
        .expect("the pipeline never finished")
        .unwrap();
    let log = seen(&log.lock().unwrap());
    assert_eq!(log, ["ev:pause", "ev:resume", "buf:1000"]);
}

/// Poll with `yield_now`, not a timer, for as long as a sink's blocking
/// `consume` may be holding a worker: such a consume can stall the tokio
/// time driver, and a timer-based wait would wake only once it is over.
async fn poll_until(mut cond: impl FnMut() -> bool, what: &str) {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !cond() {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for {what}"
        );
        tokio::task::yield_now().await;
    }
}

/// A pass-through that runs on the RT thread in a hybrid graph, counting
/// what it moves: the count says a buffer has crossed the thread, into the
/// bridge in front of the sink.
struct RtCounter(Arc<AtomicU64>);

impl parallax::element::Transform for RtCounter {
    fn transform(&mut self, buffer: Buffer) -> parallax::error::Result<parallax::element::Output> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(parallax::element::Output::single(buffer))
    }

    fn execution_hints(&self) -> parallax::element::ExecutionHints {
        parallax::element::ExecutionHints::rt_safe()
    }
}

/// A source on the RT thread in a hybrid graph: `total` buffers, PTS 1000,
/// 2000, …, then the end. `made` counts what it has made.
struct RtCountingSource {
    arena: SharedArena,
    made: Arc<AtomicU64>,
    total: u64,
}

impl parallax::element::Source for RtCountingSource {
    fn produce(
        &mut self,
        _ctx: &mut parallax::element::ProduceContext,
    ) -> parallax::error::Result<parallax::element::ProduceResult> {
        use parallax::element::ProduceResult;
        let made = self.made.load(Ordering::Relaxed);
        if made == self.total {
            return Ok(ProduceResult::Eos);
        }
        self.arena.reclaim();
        let Some(slot) = self.arena.acquire() else {
            return Ok(ProduceResult::WouldBlock);
        };
        let mut metadata = Metadata::new();
        metadata.pts = ClockTime::from_nanos((made + 1) * 1_000);
        self.made.fetch_add(1, Ordering::Relaxed);
        Ok(ProduceResult::OwnBuffer(Buffer::new(
            MemoryHandle::with_len(slot, 8),
            metadata,
        )))
    }

    fn execution_hints(&self) -> parallax::element::ExecutionHints {
        parallax::element::ExecutionHints::rt_safe()
    }
}

/// Records every consume (`buf:<pts>`) and every downstream event
/// (`ev:<name>`), in arrival order. The first consume blocks for
/// `first_block`, so a pause can be made to land while it is in flight.
struct RecordingSink {
    log: Arc<std::sync::Mutex<Vec<String>>>,
    first_block: Option<Duration>,
}

impl parallax::element::Sink for RecordingSink {
    fn consume(&mut self, ctx: &parallax::element::ConsumeContext) -> parallax::error::Result<()> {
        let pts = ctx.metadata().pts.nanos();
        self.log.lock().unwrap().push(format!("buf:{pts}"));
        if let Some(block) = self.first_block.take() {
            std::thread::sleep(block);
        }
        Ok(())
    }

    fn handle_downstream_event(
        &mut self,
        event: parallax::event::Event,
    ) -> Option<parallax::event::Event> {
        self.log
            .lock()
            .unwrap()
            .push(format!("ev:{}", event.name()));
        Some(event)
    }
}

/// One look at a shared log. Locked once, outside any `assert!`: a guard
/// taken in an assert's operand lives through its failure arm, which locks
/// again to format the message (see above).
fn snapshot(log: &std::sync::Mutex<Vec<String>>) -> Vec<String> {
    log.lock().unwrap().clone()
}

/// What a pause must leave in a log: every buffer in order, one `Pause`
/// and one `Resume`, and no buffer consumed between them.
fn assert_held_once(log: &[String], buffers: &[String]) {
    let consumed: Vec<&String> = log.iter().filter(|e| e.starts_with("buf:")).collect();
    let expected: Vec<&String> = buffers.iter().collect();
    assert_eq!(
        consumed, expected,
        "pause lost or reordered buffers: {log:?}"
    );
    assert_eq!(
        log.iter().filter(|e| *e == "ev:pause").count(),
        1,
        "exactly one Pause event: {log:?}"
    );
    assert_eq!(
        log.iter().filter(|e| *e == "ev:resume").count(),
        1,
        "exactly one Resume event: {log:?}"
    );
    let pause_at = log.iter().position(|e| e == "ev:pause").unwrap();
    let resume_at = log.iter().position(|e| e == "ev:resume").unwrap();
    assert!(pause_at < resume_at, "Pause precedes Resume: {log:?}");
    assert!(
        !log[pause_at..resume_at]
            .iter()
            .any(|e| e.starts_with("buf:")),
        "a buffer was consumed between Pause and Resume: {log:?}"
    );
}

/// A `RecordingSink` scheduled on the RT thread in a hybrid graph: RT-safe,
/// with the low latency `rt_safe()` declares.
struct RtSink(RecordingSink);

impl parallax::element::Sink for RtSink {
    fn consume(&mut self, ctx: &parallax::element::ConsumeContext) -> parallax::error::Result<()> {
        self.0.consume(ctx)
    }

    fn handle_downstream_event(
        &mut self,
        event: parallax::event::Event,
    ) -> Option<parallax::event::Event> {
        self.0.handle_downstream_event(event)
    }

    fn execution_hints(&self) -> parallax::element::ExecutionHints {
        parallax::element::ExecutionHints::rt_safe()
    }
}

/// #658: a sink fed by an RT bridge holds for a pause. Its loop had no gate:
/// it never told its element `Pause`, and what was queued in the bridge
/// played out after `pause()` — the seconds of audio #156 gated the channel
/// path's sinks against.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sink_behind_an_rt_bridge_holds_while_paused() {
    use parallax::pipeline::ExecutorConfig;

    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let moved = Arc::new(AtomicU64::new(0));
    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(32);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let rt = pipeline.add_transform("rt", RtCounter(moved.clone()));
    let sink = pipeline.add_sink(
        "sink",
        RecordingSink {
            log: log.clone(),
            first_block: Some(Duration::from_millis(150)),
        },
    );
    pipeline.link(src, rt).unwrap();
    pipeline.link(rt, sink).unwrap();
    let handle = Executor::with_config(ExecutorConfig::hybrid())
        .start(&mut pipeline)
        .unwrap();

    // A burst of five; the sink is chewing on the first when pause() lands.
    for pts in [1_000u64, 2_000, 3_000, 4_000, 5_000] {
        src_handle.push_buffer(buffer_with_pts(pts)).await.unwrap();
    }
    poll_until(
        || log.lock().unwrap().iter().any(|e| e == "buf:1000"),
        "the first consume",
    )
    .await;
    handle.pause();
    poll_until(
        || log.lock().unwrap().iter().any(|e| e == "ev:pause"),
        "the sink behind the bridge to see the pause",
    )
    .await;

    // The other four have crossed the RT thread, so they are in the bridge
    // in front of the sink: the window below tests the hold, not a race
    // with the RT thread (#706).
    wait_until(
        || moved.load(Ordering::Relaxed) == 5,
        "the burst to cross the RT thread",
    )
    .await;
    let frozen = snapshot(&log);
    tokio::time::sleep(Duration::from_millis(200)).await;
    let now = snapshot(&log);
    assert_eq!(now, frozen, "the sink kept working while paused");

    handle.resume();
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "buf:5000"),
        "the full burst after resume",
    )
    .await;
    src_handle.end_stream();
    tokio::time::timeout(Duration::from_secs(30), handle.wait())
        .await
        .expect("the pipeline never finished")
        .unwrap();

    let expected: Vec<String> = (1..=5).map(|i| format!("buf:{}", i * 1_000)).collect();
    assert_held_once(&snapshot(&log), &expected);
}

/// #658, the idle case (#615's, on the bridge path): a sink parked on an
/// empty RT bridge waits on its eventfd, and saw nothing of a pause until
/// data or the end arrived — and then it consumed the data.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_idle_sink_behind_an_rt_bridge_holds_what_arrives_while_paused() {
    use parallax::element::{AsyncTransform, Output};
    use parallax::pipeline::ExecutorConfig;
    use std::sync::atomic::AtomicBool;

    /// Says when it has a buffer, and holds it until the test lets go.
    struct Held {
        busy: Arc<AtomicBool>,
        release: Arc<tokio::sync::Notify>,
    }

    impl AsyncTransform for Held {
        async fn transform(&mut self, buffer: Buffer) -> parallax::error::Result<Output> {
            self.busy.store(true, Ordering::Release);
            self.release.notified().await;
            Ok(Output::single(buffer))
        }
    }

    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let moved = Arc::new(AtomicU64::new(0));
    let busy = Arc::new(AtomicBool::new(false));
    let release = Arc::new(tokio::sync::Notify::new());
    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(4);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let held = pipeline.add_async_transform(
        "held",
        Held {
            busy: busy.clone(),
            release: release.clone(),
        },
    );
    let rt = pipeline.add_transform("rt", RtCounter(moved.clone()));
    let sink = pipeline.add_sink(
        "sink",
        RecordingSink {
            log: log.clone(),
            first_block: None,
        },
    );
    pipeline.link(src, held).unwrap();
    pipeline.link(held, rt).unwrap();
    pipeline.link(rt, sink).unwrap();
    let handle = Executor::with_config(ExecutorConfig::hybrid())
        .start(&mut pipeline)
        .unwrap();

    // The sink is idle, parked on an empty bridge, while the one buffer is
    // in the transform in front of the RT thread; the pause lands then.
    src_handle
        .push_buffer(buffer_with_pts(1_000))
        .await
        .unwrap();
    wait_until(
        || busy.load(Ordering::Acquire),
        "the transform to take the buffer",
    )
    .await;
    handle.pause();
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "ev:pause"),
        "the idle sink behind the bridge to see the pause",
    )
    .await;

    // The transform lets go while paused. Transforms are not gated, on the
    // RT thread or off it: the buffer crosses into the bridge, and is held
    // there, not consumed.
    release.notify_one();
    wait_until(
        || moved.load(Ordering::Relaxed) == 1,
        "the buffer to cross the RT thread",
    )
    .await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(snapshot(&log), ["ev:pause"], "consumed while paused");

    handle.resume();
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "buf:1000"),
        "the buffer after resume",
    )
    .await;
    src_handle.end_stream();
    tokio::time::timeout(Duration::from_secs(30), handle.wait())
        .await
        .expect("the pipeline never finished")
        .unwrap();
    let log: Vec<String> = snapshot(&log)
        .into_iter()
        .filter(|e| e.starts_with("buf:") || e == "ev:pause" || e == "ev:resume")
        .collect();
    assert_eq!(log, ["ev:pause", "ev:resume", "buf:1000"]);
}

/// #658, the producer side: a source on the RT thread makes nothing while
/// the pipeline is paused, as a source in a task does not. Left running, it
/// filled the bridge in front of the holding sink and then dropped what it
/// made, one buffer a cycle.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_paused_pipeline_holds_its_rt_sources() {
    use parallax::pipeline::ExecutorConfig;

    const TOTAL: u64 = 100;
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let made = Arc::new(AtomicU64::new(0));
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "src",
        RtCountingSource {
            arena: SharedArena::new(64, 32).unwrap(),
            made: made.clone(),
            total: TOTAL,
        },
    );
    let sink = pipeline.add_sink(
        "sink",
        RecordingSink {
            log: log.clone(),
            first_block: None,
        },
    );
    pipeline.link(src, sink).unwrap();
    let handle = Executor::with_config(ExecutorConfig::hybrid())
        .start(&mut pipeline)
        .unwrap();

    wait_until(
        || {
            log.lock()
                .unwrap()
                .iter()
                .filter(|e| e.starts_with("buf:"))
                .count()
                >= 3
        },
        "the first buffers",
    )
    .await;
    handle.pause();
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "ev:pause"),
        "the sink to see the pause",
    )
    .await;

    // The data thread reads the gate once a cycle: wait for the count to
    // settle (three looks, a few cycles apart), which it does at once when
    // the source is held, and only at its end when it is not.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let mut last = u64::MAX;
    let mut steady = 0;
    while steady < 3 {
        let now = made.load(Ordering::Relaxed);
        steady = if now == last { steady + 1 } else { 0 };
        last = now;
        assert!(
            std::time::Instant::now() < deadline,
            "the RT source never settled while paused"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let at_pause = made.load(Ordering::Relaxed);
    assert!(
        at_pause < TOTAL,
        "the RT source ran to its end while paused ({at_pause} of {TOTAL})"
    );
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(
        made.load(Ordering::Relaxed),
        at_pause,
        "the RT source kept making buffers while paused"
    );

    handle.resume();
    tokio::time::timeout(Duration::from_secs(30), handle.wait())
        .await
        .expect("the pipeline never finished")
        .unwrap();

    let expected: Vec<String> = (1..=TOTAL).map(|i| format!("buf:{}", i * 1_000)).collect();
    assert_held_once(&snapshot(&log), &expected);
}

/// Records as `RecordingSink` does, and waits in its first consume until
/// the test lets go, without holding a worker.
struct ParkedSink {
    log: Arc<std::sync::Mutex<Vec<String>>>,
    release: Option<Arc<tokio::sync::Notify>>,
}

impl parallax::element::AsyncSink for ParkedSink {
    async fn consume(
        &mut self,
        ctx: &parallax::element::ConsumeContext<'_>,
    ) -> parallax::error::Result<()> {
        let pts = ctx.metadata().pts.nanos();
        self.log.lock().unwrap().push(format!("buf:{pts}"));
        if let Some(release) = self.release.take() {
            release.notified().await;
        }
        Ok(())
    }

    fn handle_downstream_event(
        &mut self,
        event: parallax::event::Event,
    ) -> Option<parallax::event::Event> {
        self.log
            .lock()
            .unwrap()
            .push(format!("ev:{}", event.name()));
        Some(event)
    }
}

/// `RtCounter`, stopping in its `at`th buffer until `open` is raised: the
/// RT thread waits there, before it hands that buffer on.
struct RtLatch {
    through: Arc<AtomicU64>,
    at: u64,
    open: Arc<std::sync::atomic::AtomicBool>,
}

impl parallax::element::Transform for RtLatch {
    fn transform(&mut self, buffer: Buffer) -> parallax::error::Result<parallax::element::Output> {
        if self.through.fetch_add(1, Ordering::AcqRel) + 1 == self.at {
            while !self.open.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        Ok(parallax::element::Output::single(buffer))
    }

    fn execution_hints(&self) -> parallax::element::ExecutionHints {
        parallax::element::ExecutionHints::rt_safe()
    }
}

/// #658: a pause across the end of a hybrid stream loses nothing. Once its
/// inputs are over, the RT thread pushes what it still has into the bridge
/// in front of the sink, waiting for room, and took a bridge that stayed
/// full for `RtConfig::end_of_stream_drain` for one nobody reads. With the
/// sink holding for a pause, that dropped the thread's last buffer.
///
/// The bound is set to 100 ms here and the pause outlasts it (#784: at its
/// two-second default, the test waited three seconds). The wait for room
/// starts only once the pause has landed — the last transform holds the
/// buffer until then — so the test does not race the bound.
/// `a_bridge_full_past_the_end_of_stream_drain_is_given_up` shows the bound
/// is the one set.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pause_across_the_end_of_a_hybrid_stream_loses_nothing() {
    use parallax::pipeline::ExecutorConfig;
    use std::sync::atomic::AtomicBool;

    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let through_last = Arc::new(AtomicU64::new(0));
    let open = Arc::new(AtomicBool::new(false));
    let release = Arc::new(tokio::sync::Notify::new());
    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(32);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    // Two RT transforms: the second's input slot keeps a buffer on the
    // thread while the bridge after it is full. The second stops in its
    // sixth buffer, the one the end of the stream pushes.
    let first = pipeline.add_transform("first", RtCounter(Arc::new(AtomicU64::new(0))));
    let last = pipeline.add_transform(
        "last",
        RtLatch {
            through: through_last.clone(),
            at: 6,
            open: open.clone(),
        },
    );
    let sink = pipeline.add_async_sink(
        "sink",
        ParkedSink {
            log: log.clone(),
            release: Some(release.clone()),
        },
    );
    pipeline.link(src, first).unwrap();
    pipeline.link(first, last).unwrap();
    pipeline.link(last, sink).unwrap();
    let mut config = ExecutorConfig::hybrid();
    config.rt.bridge_capacity = 4;
    config.rt.end_of_stream_drain = Duration::from_millis(100);
    let handle = Executor::with_config(config).start(&mut pipeline).unwrap();

    // The sink takes the first buffer and stays in it.
    src_handle
        .push_buffer(buffer_with_pts(1_000))
        .await
        .unwrap();
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "buf:1000"),
        "the first consume",
    )
    .await;
    // Five more and the end: four fill the bridge in front of the parked
    // sink, the fifth stays on the RT thread, and its input runs out, so
    // the thread reaches the end of its stream with a buffer still to push.
    // `last` runs on that one only then, and holds it.
    for pts in [2_000u64, 3_000, 4_000, 5_000, 6_000] {
        src_handle.push_buffer(buffer_with_pts(pts)).await.unwrap();
    }
    src_handle.end_stream();
    wait_until(
        || through_last.load(Ordering::Acquire) == 6,
        "the end of the stream to reach the last transform",
    )
    .await;

    handle.pause();
    release.notify_one();
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "ev:pause"),
        "the sink to see the pause",
    )
    .await;
    // The RT thread now waits for room, paused, for longer than its bound.
    open.store(true, Ordering::Release);
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(
        snapshot(&log),
        ["buf:1000", "ev:pause"],
        "consumed while paused"
    );
    handle.resume();
    tokio::time::timeout(Duration::from_secs(30), handle.wait())
        .await
        .expect("the pipeline never finished")
        .unwrap();

    let expected: Vec<String> = (1..=6).map(|i| format!("buf:{}", i * 1_000)).collect();
    assert_held_once(&snapshot(&log), &expected);
}

/// #784: the RT thread's wait for room at the end of the stream is
/// `RtConfig::end_of_stream_drain`. A bridge that stays full that long, with
/// nothing paused, is taken for one nobody reads, and what was still meant
/// for it is dropped. The wait was a fixed two seconds; a test could reach
/// it only by waiting it out, and the test above, which shortens it, would
/// pass whether or not the bound it sets were the one in use.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_bridge_full_past_the_end_of_stream_drain_is_given_up() {
    use parallax::pipeline::ExecutorConfig;

    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let through_last = Arc::new(AtomicU64::new(0));
    let release = Arc::new(tokio::sync::Notify::new());
    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(32);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let first = pipeline.add_transform("first", RtCounter(Arc::new(AtomicU64::new(0))));
    let last = pipeline.add_transform("last", RtCounter(through_last.clone()));
    let sink = pipeline.add_async_sink(
        "sink",
        ParkedSink {
            log: log.clone(),
            release: Some(release.clone()),
        },
    );
    pipeline.link(src, first).unwrap();
    pipeline.link(first, last).unwrap();
    pipeline.link(last, sink).unwrap();
    let mut config = ExecutorConfig::hybrid();
    config.rt.bridge_capacity = 4;
    config.rt.end_of_stream_drain = Duration::from_millis(50);
    let handle = Executor::with_config(config).start(&mut pipeline).unwrap();

    // As above: the sink parked in the first buffer, four in the bridge in
    // front of it, and the sixth pushed by the end of the stream.
    src_handle
        .push_buffer(buffer_with_pts(1_000))
        .await
        .unwrap();
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "buf:1000"),
        "the first consume",
    )
    .await;
    for pts in [2_000u64, 3_000, 4_000, 5_000, 6_000] {
        src_handle.push_buffer(buffer_with_pts(pts)).await.unwrap();
    }
    src_handle.end_stream();
    wait_until(
        || through_last.load(Ordering::Relaxed) == 6,
        "the end of the stream to push the last buffer",
    )
    .await;
    // Ten times the bound, not paused: the bridge is given up on. At the
    // two-second default, the sink's release would make room in time.
    tokio::time::sleep(Duration::from_millis(500)).await;
    release.notify_one();
    tokio::time::timeout(Duration::from_secs(30), handle.wait())
        .await
        .expect("the pipeline never finished")
        .unwrap();

    let consumed: Vec<String> = snapshot(&log)
        .into_iter()
        .filter(|e| e.starts_with("buf:"))
        .collect();
    let expected: Vec<String> = (1..=5).map(|i| format!("buf:{}", i * 1_000)).collect();
    assert_eq!(consumed, expected, "the buffer past the bound was dropped");
}

/// Three buffers left on the RT thread's input bridge by tasks that have all
/// ended, in front of a latch that is still shut, with `RtConfig::tail` set.
/// For the two tests below.
struct Tail {
    handle: parallax::pipeline::PipelineHandle,
    log: Arc<std::sync::Mutex<Vec<String>>>,
    open: Arc<std::sync::atomic::AtomicBool>,
}

async fn a_tail_on_the_rt_thread(tail: Duration) -> Tail {
    use parallax::pipeline::{ExecutorConfig, PipelineEvent};
    use std::sync::atomic::AtomicBool;

    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let through = Arc::new(AtomicU64::new(0));
    let open = Arc::new(AtomicBool::new(false));
    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(32);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let latch = pipeline.add_transform(
        "latch",
        RtLatch {
            through: through.clone(),
            at: 1,
            open: open.clone(),
        },
    );
    let sink = pipeline.add_sink(
        "sink",
        RtSink(RecordingSink {
            log: log.clone(),
            first_block: None,
        }),
    );
    pipeline.link(src, latch).unwrap();
    pipeline.link(latch, sink).unwrap();
    let mut config = ExecutorConfig::hybrid();
    config.rt.tail = tail;
    let handle = Executor::with_config(config).start(&mut pipeline).unwrap();

    let mut events = handle.subscribe();
    for pts in [1_000u64, 2_000, 3_000] {
        src_handle.push_buffer(buffer_with_pts(pts)).await.unwrap();
    }
    src_handle.end_stream();
    wait_until(
        || through.load(Ordering::Acquire) == 1,
        "the RT thread to take the first buffer",
    )
    .await;
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            if let PipelineEvent::NodeFinished { node, .. } =
                events.recv().await.expect("the run is still going")
                && node == "src"
            {
                return;
            }
        }
    })
    .await
    .expect("the source never finished");
    Tail { handle, log, open }
}

/// #797, for #722: `wait()` gives an RT thread `RtConfig::tail` for what the
/// ended tasks left it, and a pause does not use that time up. Counting it
/// stopped the thread under a sink holding for the pause, which lost what
/// was left. The allowance was a fixed five seconds, and nobody waits out a
/// pause longer than that in a test.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pause_longer_than_the_rt_tail_loses_nothing() {
    use parallax::pipeline::EndReason;

    // Above what a busy machine needs for three buffers after the resume.
    const TAIL: Duration = Duration::from_millis(500);

    let Tail { handle, log, open } = a_tail_on_the_rt_thread(TAIL).await;
    handle.pause();
    open.store(true, Ordering::Release);
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "ev:pause"),
        "the sink on the RT thread to see the pause",
    )
    .await;

    let stopper = handle.stopper();
    let ended = handle.ended();
    let wait = tokio::spawn(handle.wait());
    tokio::time::sleep(TAIL * 2).await;
    assert!(!wait.is_finished(), "the run ended while paused");
    stopper.stop();
    tokio::time::timeout(Duration::from_secs(30), wait)
        .await
        .expect("the pipeline never finished")
        .unwrap()
        .unwrap();

    assert_eq!(ended.await, EndReason::Eos);
    let expected: Vec<String> = (1..=3).map(|i| format!("buf:{}", i * 1_000)).collect();
    assert_held_once(&snapshot(&log), &expected);
}

/// #797: the allowance is the one set. Not paused, a thread still at work
/// past it is stopped, and what it had not reached is dropped; without this,
/// the test above would pass if the field were read by nobody.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_rt_thread_past_its_tail_is_stopped() {
    let Tail { handle, log, open } = a_tail_on_the_rt_thread(Duration::from_millis(50)).await;

    let wait = tokio::spawn(handle.wait());
    // Twenty times the tail. At the five-second default the thread would be
    // let go in time to reach the rest.
    tokio::time::sleep(Duration::from_secs(1)).await;
    open.store(true, Ordering::Release);
    tokio::time::timeout(Duration::from_secs(30), wait)
        .await
        .expect("the pipeline never finished")
        .unwrap()
        .unwrap();

    let consumed: Vec<String> = snapshot(&log)
        .into_iter()
        .filter(|e| e.starts_with("buf:"))
        .collect();
    assert_eq!(consumed, ["buf:1000"], "what was past the tail was dropped");
}

/// #797: a tail with no end to it, for a caller who never wants the thread
/// stopped. Added to the time now, it overflowed, and `wait()` panicked.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_rt_tail_without_end_is_waited_for() {
    let Tail { handle, log, open } = a_tail_on_the_rt_thread(Duration::MAX).await;
    open.store(true, Ordering::Release);
    tokio::time::timeout(Duration::from_secs(30), handle.wait())
        .await
        .expect("the pipeline never finished")
        .unwrap();
    assert_eq!(
        snapshot(&log),
        ["buf:1000", "buf:2000", "buf:3000", "ev:eos"]
    );
}

/// #722: a sink scheduled on the RT thread holds for a pause, as a sink fed
/// by an RT bridge does (#658). The thread handed it its input with no look
/// at the gate: it was never told `Pause`, and what was queued in the bridge
/// in front of it played out after `pause()`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sink_on_the_rt_thread_holds_while_paused() {
    use parallax::pipeline::ExecutorConfig;

    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(32);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let sink = pipeline.add_sink(
        "sink",
        RtSink(RecordingSink {
            log: log.clone(),
            first_block: Some(Duration::from_millis(150)),
        }),
    );
    pipeline.link(src, sink).unwrap();
    let handle = Executor::with_config(ExecutorConfig::hybrid())
        .start(&mut pipeline)
        .unwrap();

    // A burst of five; the sink is chewing on the first, on the RT thread,
    // when pause() lands, and the other four wait in the bridge.
    for pts in [1_000u64, 2_000, 3_000, 4_000, 5_000] {
        src_handle.push_buffer(buffer_with_pts(pts)).await.unwrap();
    }
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "buf:1000"),
        "the first consume",
    )
    .await;
    handle.pause();
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "ev:pause"),
        "the sink on the RT thread to see the pause",
    )
    .await;
    let frozen = snapshot(&log);
    tokio::time::sleep(Duration::from_millis(200)).await;
    let now = snapshot(&log);
    assert_eq!(
        now, frozen,
        "the sink on the RT thread kept working while paused"
    );

    handle.resume();
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "buf:5000"),
        "the full burst after resume",
    )
    .await;
    src_handle.end_stream();
    tokio::time::timeout(Duration::from_secs(30), handle.wait())
        .await
        .expect("the pipeline never finished")
        .unwrap();

    let expected: Vec<String> = (1..=5).map(|i| format!("buf:{}", i * 1_000)).collect();
    assert_held_once(&snapshot(&log), &expected);
}

/// #722: a sink behind a source on the RT thread is paused, not starved.
/// The source stopped for the pause (#658) and the sink went on without
/// input: never told `Pause`, a device sink there underran instead.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sink_behind_an_rt_source_pauses_rather_than_starves() {
    use parallax::pipeline::ExecutorConfig;

    // A buffer per 5 ms cycle: long enough for the pause to land first.
    const TOTAL: u64 = 100;
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "src",
        RtCountingSource {
            arena: SharedArena::new(64, 32).unwrap(),
            made: Arc::new(AtomicU64::new(0)),
            total: TOTAL,
        },
    );
    let sink = pipeline.add_sink(
        "sink",
        RtSink(RecordingSink {
            log: log.clone(),
            first_block: None,
        }),
    );
    pipeline.link(src, sink).unwrap();
    let handle = Executor::with_config(ExecutorConfig::hybrid())
        .start(&mut pipeline)
        .unwrap();

    wait_until(
        || {
            log.lock()
                .unwrap()
                .iter()
                .filter(|e| e.starts_with("buf:"))
                .count()
                >= 3
        },
        "the first buffers",
    )
    .await;
    handle.pause();
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "ev:pause"),
        "the sink on the RT thread to see the pause",
    )
    .await;
    // The sink is told at the top of the cycle that holds it.
    let frozen = snapshot(&log);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(snapshot(&log), frozen, "consumed while paused");

    handle.resume();
    tokio::time::timeout(Duration::from_secs(30), handle.wait())
        .await
        .expect("the pipeline never finished")
        .unwrap();

    let expected: Vec<String> = (1..=TOTAL).map(|i| format!("buf:{}", i * 1_000)).collect();
    assert_held_once(&snapshot(&log), &expected);
}

/// Keeps every buffer until the end of the stream, and gives them up once
/// `open` is raised. RT-safe, so a hybrid graph runs it on the RT thread,
/// where its flush is part of that thread's end of the stream.
struct Hoarder {
    kept: Vec<Buffer>,
    held: Arc<AtomicU64>,
    flushing: Arc<std::sync::atomic::AtomicBool>,
    open: Arc<std::sync::atomic::AtomicBool>,
}

impl parallax::element::Transform for Hoarder {
    fn transform(&mut self, buffer: Buffer) -> parallax::error::Result<parallax::element::Output> {
        self.kept.push(buffer);
        self.held.fetch_add(1, Ordering::Release);
        Ok(parallax::element::Output::none())
    }

    fn flush(&mut self) -> parallax::error::Result<parallax::element::Output> {
        self.flushing.store(true, Ordering::Release);
        while !self.open.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(parallax::element::Output::from(std::mem::take(
            &mut self.kept,
        )))
    }

    fn execution_hints(&self) -> parallax::element::ExecutionHints {
        parallax::element::ExecutionHints::rt_safe()
    }
}

/// #722, at the end of the stream: what the RT thread still has for a sink
/// there waits for the resume, as what is left in a held sink's bridge does.
/// The end of the stream fed its sinks straight through, paused or not.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_end_of_the_stream_waits_for_a_held_rt_sink_to_resume() {
    use parallax::pipeline::ExecutorConfig;
    use std::sync::atomic::AtomicBool;

    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let held = Arc::new(AtomicU64::new(0));
    let flushing = Arc::new(AtomicBool::new(false));
    let open = Arc::new(AtomicBool::new(false));
    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(32);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let hoarder = pipeline.add_transform(
        "hoarder",
        Hoarder {
            kept: Vec::new(),
            held: held.clone(),
            flushing: flushing.clone(),
            open: open.clone(),
        },
    );
    let sink = pipeline.add_sink(
        "sink",
        RtSink(RecordingSink {
            log: log.clone(),
            first_block: None,
        }),
    );
    pipeline.link(src, hoarder).unwrap();
    pipeline.link(hoarder, sink).unwrap();
    let handle = Executor::with_config(ExecutorConfig::hybrid())
        .start(&mut pipeline)
        .unwrap();

    for pts in [1_000u64, 2_000, 3_000] {
        src_handle.push_buffer(buffer_with_pts(pts)).await.unwrap();
    }
    src_handle.end_stream();
    wait_until(
        || flushing.load(Ordering::Acquire),
        "the end of the stream to reach the hoarder",
    )
    .await;
    assert_eq!(held.load(Ordering::Acquire), 3);

    // Paused while the RT thread is inside the end of the stream: what the
    // flush gives up is for the sink, which is told `Pause` and holds.
    handle.pause();
    open.store(true, Ordering::Release);
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "ev:pause"),
        "the sink on the RT thread to see the pause",
    )
    .await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(snapshot(&log), ["ev:pause"], "consumed while paused");

    handle.resume();
    tokio::time::timeout(Duration::from_secs(30), handle.wait())
        .await
        .expect("the pipeline never finished")
        .unwrap();
    assert_eq!(
        snapshot(&log),
        [
            "ev:pause",
            "ev:resume",
            "buf:1000",
            "buf:2000",
            "buf:3000",
            "ev:eos"
        ]
    );
}

/// Passes buffers on, and holds the end of the stream until the test lets
/// go. An async transform, so it runs in a task; transforms are not gated,
/// so the end crosses into the RT thread during a pause.
struct HoldsTheEnd {
    flushing: Arc<std::sync::atomic::AtomicBool>,
    release: Arc<tokio::sync::Notify>,
}

impl parallax::element::AsyncTransform for HoldsTheEnd {
    async fn transform(
        &mut self,
        buffer: Buffer,
    ) -> parallax::error::Result<parallax::element::Output> {
        Ok(parallax::element::Output::single(buffer))
    }

    async fn flush(&mut self) -> parallax::error::Result<parallax::element::Output> {
        self.flushing.store(true, Ordering::Release);
        self.release.notified().await;
        Ok(parallax::element::Output::none())
    }
}

/// #722: the end of the stream ends a hold when nothing is left for the
/// sink, as on the other sink paths: a paused run whose stream is over
/// ends, and the sink on the RT thread hears the resume before its goodbye.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_held_rt_sink_with_nothing_left_ends_with_the_stream() {
    use parallax::pipeline::ExecutorConfig;
    use std::sync::atomic::AtomicBool;

    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let flushing = Arc::new(AtomicBool::new(false));
    let release = Arc::new(tokio::sync::Notify::new());
    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(32);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let gate = pipeline.add_async_transform(
        "holds-the-end",
        HoldsTheEnd {
            flushing: flushing.clone(),
            release: release.clone(),
        },
    );
    let sink = pipeline.add_sink(
        "sink",
        RtSink(RecordingSink {
            log: log.clone(),
            first_block: None,
        }),
    );
    pipeline.link(src, gate).unwrap();
    pipeline.link(gate, sink).unwrap();
    let handle = Executor::with_config(ExecutorConfig::hybrid())
        .start(&mut pipeline)
        .unwrap();

    src_handle
        .push_buffer(buffer_with_pts(1_000))
        .await
        .unwrap();
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "buf:1000"),
        "the first consume",
    )
    .await;
    src_handle.end_stream();
    wait_until(
        || flushing.load(Ordering::Acquire),
        "the end of the stream to leave the source",
    )
    .await;
    handle.pause();
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "ev:pause"),
        "the sink on the RT thread to see the pause",
    )
    .await;

    // The end crosses into the RT thread, which has nothing more for the
    // sink: the run ends, still paused.
    release.notify_one();
    assert!(handle.is_paused());
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("a paused run whose stream is over did not end")
        .unwrap();
    assert_eq!(
        snapshot(&log),
        ["buf:1000", "ev:pause", "ev:resume", "ev:eos"]
    );
}

/// #722: an abort that lands while the RT thread is inside the end of the
/// stream, with its sink holding for a pause, is not taken for a resume. An
/// abort raises the cut and then un-pauses; a thread inside a flush saw only
/// the un-pause once the flush returned, so it fed the held sink what the
/// flush gave up after the abort, flushed on, and told the sink `Eos`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_abort_inside_the_end_of_the_stream_is_no_resume_for_a_held_rt_sink() {
    use parallax::pipeline::{EndReason, ExecutorConfig};
    use std::sync::atomic::AtomicBool;

    /// An `RtSink` that also records its goodbye.
    struct GoodbyeRtSink {
        inner: RtSink,
        goodbye: Arc<std::sync::Mutex<Option<EndReason>>>,
    }

    impl parallax::element::Sink for GoodbyeRtSink {
        fn consume(
            &mut self,
            ctx: &parallax::element::ConsumeContext,
        ) -> parallax::error::Result<()> {
            self.inner.consume(ctx)
        }

        fn handle_downstream_event(
            &mut self,
            event: parallax::event::Event,
        ) -> Option<parallax::event::Event> {
            self.inner.handle_downstream_event(event)
        }

        fn finish(&mut self, reason: EndReason) -> parallax::error::Result<()> {
            *self.goodbye.lock().unwrap() = Some(reason);
            Ok(())
        }

        fn execution_hints(&self) -> parallax::element::ExecutionHints {
            self.inner.execution_hints()
        }
    }

    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let goodbye = Arc::new(std::sync::Mutex::new(None));
    let held = Arc::new(AtomicU64::new(0));
    let leaving = Arc::new(AtomicBool::new(false));
    let release = Arc::new(tokio::sync::Notify::new());
    let flushing = Arc::new(AtomicBool::new(false));
    let open = Arc::new(AtomicBool::new(false));
    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(32);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let gate = pipeline.add_async_transform(
        "holds-the-end",
        HoldsTheEnd {
            flushing: leaving.clone(),
            release: release.clone(),
        },
    );
    let hoarder = pipeline.add_transform(
        "hoarder",
        Hoarder {
            kept: Vec::new(),
            held: held.clone(),
            flushing: flushing.clone(),
            open: open.clone(),
        },
    );
    let sink = pipeline.add_sink(
        "sink",
        GoodbyeRtSink {
            inner: RtSink(RecordingSink {
                log: log.clone(),
                first_block: None,
            }),
            goodbye: goodbye.clone(),
        },
    );
    pipeline.link(src, gate).unwrap();
    pipeline.link(gate, hoarder).unwrap();
    pipeline.link(hoarder, sink).unwrap();
    let handle = Executor::with_config(ExecutorConfig::hybrid())
        .start(&mut pipeline)
        .unwrap();

    for pts in [1_000u64, 2_000, 3_000] {
        src_handle.push_buffer(buffer_with_pts(pts)).await.unwrap();
    }
    wait_until(
        || held.load(Ordering::Acquire) == 3,
        "the hoarder to keep every buffer",
    )
    .await;
    src_handle.end_stream();
    wait_until(
        || leaving.load(Ordering::Acquire),
        "the end of the stream to leave the source",
    )
    .await;

    // Paused while the RT thread still runs its cycles: its sink is told
    // `Pause` there, before the end of the stream starts.
    handle.pause();
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "ev:pause"),
        "the sink on the RT thread to see the pause",
    )
    .await;

    // The end crosses during the pause, and the RT thread's end of the
    // stream waits inside the hoarder's flush.
    release.notify_one();
    wait_until(
        || flushing.load(Ordering::Acquire),
        "the end of the stream to reach the hoarder",
    )
    .await;

    // The abort lands while the thread is inside the flush, which gives its
    // buffers up only after the abort has resumed the run: `abort` records
    // its outcome first, then raises the cut and un-pauses, all before it
    // joins the thread. A thread of its own lets go, because the join
    // blocks the task that aborts.
    let ended = handle.ended();
    let opener = std::thread::spawn({
        let open = open.clone();
        move || {
            let reason = futures::executor::block_on(ended);
            std::thread::sleep(Duration::from_millis(50));
            open.store(true, Ordering::Release);
            reason
        }
    });
    handle.abort_and_wait().await;
    assert_eq!(opener.join().unwrap(), EndReason::Aborted);

    assert_eq!(
        snapshot(&log),
        ["ev:pause", "ev:resume"],
        "the held sink was fed after the abort"
    );
    let told = goodbye.lock().unwrap().clone();
    assert_eq!(told, Some(EndReason::Aborted), "the sink's goodbye");
}

/// On the RT thread: stays in its first buffer until the test says
/// quit, then asks the run to wind down.
struct Quitter {
    busy: Arc<std::sync::atomic::AtomicBool>,
    quit: Arc<std::sync::atomic::AtomicBool>,
}

impl parallax::element::Sink for Quitter {
    fn consume(&mut self, _ctx: &parallax::element::ConsumeContext) -> parallax::error::Result<()> {
        self.busy.store(true, Ordering::Release);
        while !self.quit.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
        Err(parallax::error::Error::Shutdown)
    }

    fn execution_hints(&self) -> parallax::element::ExecutionHints {
        parallax::element::ExecutionHints::rt_safe()
    }
}

/// #746: an element on the RT thread asks to quit (`Error::Shutdown`) while a
/// sink in a task holds a buffer for the pause. The sink reads nothing
/// behind that buffer, so the end of the stream the source sends on seeing
/// the stop flag waited there, and the run never ended. The wind-down ends
/// the hold, and what was held is delivered.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_held_sink_ends_when_an_rt_element_quits_while_paused() {
    use parallax::pipeline::ExecutorConfig;
    use std::sync::atomic::AtomicBool;

    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let busy = Arc::new(AtomicBool::new(false));
    let quit = Arc::new(AtomicBool::new(false));
    let release = Arc::new(tokio::sync::Notify::new());
    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(32);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let quitter = pipeline.add_sink(
        "quitter",
        Quitter {
            busy: busy.clone(),
            quit: quit.clone(),
        },
    );
    let held = pipeline.add_async_sink(
        "held",
        ParkedSink {
            log: log.clone(),
            release: Some(release.clone()),
        },
    );
    pipeline.link(src, quitter).unwrap();
    pipeline.link(src, held).unwrap();
    let handle = Executor::with_config(ExecutorConfig::hybrid())
        .start(&mut pipeline)
        .unwrap();

    // Both sinks take the first buffer and stay in it; the second queues
    // in front of the sink in the task, whenever the source sends it.
    for pts in [1_000u64, 2_000] {
        src_handle.push_buffer(buffer_with_pts(pts)).await.unwrap();
    }
    wait_until(
        || busy.load(Ordering::Acquire) && log.lock().unwrap().iter().any(|e| e == "buf:1000"),
        "both sinks to take the first buffer",
    )
    .await;
    handle.pause();
    release.notify_one();
    wait_until(
        || log.lock().unwrap().iter().any(|e| e == "ev:pause"),
        "the sink in the task to hold for the pause",
    )
    .await;

    // The RT sink quits while the pipeline is paused.
    quit.store(true, Ordering::Release);
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("the held sink kept holding: the run never ended")
        .unwrap();
    let log: Vec<String> = snapshot(&log)
        .into_iter()
        .filter(|e| e.starts_with("buf:") || e == "ev:pause" || e == "ev:resume")
        .collect();
    assert_eq!(log, ["buf:1000", "ev:pause", "ev:resume", "buf:2000"]);
}

/// #794: an element on the RT thread that asks to quit winds the run down as
/// one in a task does: the pause is lifted, and says so, and the clock is
/// detached. It only raised the stop flag, which a sink pacing against the
/// clock does not read: such a sink waited for a `resume()` nobody was going
/// to call. The clock here stands still, as a device's does once it stops,
/// so the un-pause alone would not free the sink either.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_rt_element_that_quits_while_paused_resumes_the_run() {
    use parallax::clock::Clock;
    use parallax::pipeline::ExecutorConfig;
    use std::sync::atomic::AtomicBool;

    struct StoppedClock;
    impl Clock for StoppedClock {
        fn now(&self) -> ClockTime {
            ClockTime::from_secs(1)
        }
    }

    /// Once the test lets go, presents its buffer 5 ms of clock time later.
    struct Paced {
        entered: Arc<AtomicBool>,
        release: Arc<tokio::sync::Notify>,
        pacing: Arc<AtomicBool>,
    }
    impl parallax::element::AsyncSink for Paced {
        async fn consume(
            &mut self,
            ctx: &parallax::element::ConsumeContext<'_>,
        ) -> parallax::error::Result<()> {
            self.entered.store(true, Ordering::Release);
            self.release.notified().await;
            let due = ctx.clock_time() + ClockTime::from_millis(5);
            self.pacing.store(true, Ordering::Release);
            while ctx.clock_time() < due {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            Ok(())
        }
    }

    let [busy, quit, entered, pacing] = [(); 4].map(|()| Arc::new(AtomicBool::new(false)));
    let release = Arc::new(tokio::sync::Notify::new());
    let mut pipeline = Pipeline::new();
    pipeline.set_clock(Arc::new(StoppedClock));
    let appsrc = AppSrc::with_max_buffers(32);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let quitter = pipeline.add_sink(
        "quitter",
        Quitter {
            busy: busy.clone(),
            quit: quit.clone(),
        },
    );
    let paced = pipeline.add_async_sink(
        "paced",
        Paced {
            entered: entered.clone(),
            release: release.clone(),
            pacing: pacing.clone(),
        },
    );
    pipeline.link(src, quitter).unwrap();
    pipeline.link(src, paced).unwrap();
    let mut bus = pipeline.take_bus().unwrap();
    let handle = Executor::with_config(ExecutorConfig::hybrid())
        .start(&mut pipeline)
        .unwrap();

    // Both sinks are inside the one buffer, and the pause comes before the
    // paced one reads the clock: it waits against a frozen one.
    src_handle
        .push_buffer(buffer_with_pts(1_000))
        .await
        .unwrap();
    wait_until(
        || busy.load(Ordering::Acquire) && entered.load(Ordering::Acquire),
        "both sinks to take the buffer",
    )
    .await;
    handle.pause();
    release.notify_one();
    wait_until(|| pacing.load(Ordering::Acquire), "the sink to pace").await;
    assert!(handle.is_paused());
    while bus.poll().is_some() {}

    quit.store(true, Ordering::Release);
    wait_until(|| !handle.is_paused(), "the wind-down to lift the pause").await;
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("the paced sink still waits on the clock: the run never ended")
        .unwrap();
    let mut changes = Vec::new();
    while let Some(message) = bus.poll() {
        if let MessageKind::StateChanged { old, new } = message.kind {
            changes.push((old, new));
        }
    }
    assert_eq!(changes, [(PipelineState::Idle, PipelineState::Running)]);
}

/// Pausing a pipeline whose Block links are completely full must not
/// deadlock: resume un-parks every blocked send and the run reaches EOS.
#[tokio::test(flavor = "multi_thread")]
async fn pause_with_full_block_links_resumes_to_eos() {
    use parallax::pipeline::LinkPolicy;

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(50));
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline
        .link_pads_full(src, "src", sink, "sink", LinkPolicy::Block, Some(2))
        .unwrap();

    let executor = Executor::new();
    let handle = executor.start(&mut pipeline).unwrap();

    tokio::time::sleep(Duration::from_millis(50)).await;
    handle.pause();
    tokio::time::sleep(Duration::from_millis(100)).await;
    handle.resume();

    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("paused-then-resumed pipeline reached EOS")
        .unwrap();
}

/// position() follows the last-presented PTS monotonically, holds across a
/// pause, and is re-anchored backwards by a flushing seek's Segment.
#[tokio::test(flavor = "multi_thread")]
async fn position_tracks_presented_pts_and_seeks() {
    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(32);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, sink).unwrap();

    let executor = Executor::new();
    let handle = executor.start(&mut pipeline).unwrap();

    for pts in [10_000u64, 20_000, 30_000] {
        src_handle.push_buffer(buffer_with_pts(pts)).await.unwrap();
    }
    wait_until(
        || handle.position() == ClockTime::from_nanos(30_000),
        "position to reach the last PTS",
    )
    .await;

    // Paused: nothing is presented, so the position holds still.
    handle.pause();
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(handle.position(), ClockTime::from_nanos(30_000));
    handle.resume();

    // A flushing seek re-anchors the position at the segment start, and the
    // first post-seek buffer advances it from there — backwards moves work
    // because FlushStop reset the max().
    assert!(handle.seek_time(ClockTime::from_nanos(5_000)).await);
    wait_until(
        || handle.position() == ClockTime::from_nanos(5_000),
        "position at the segment start",
    )
    .await;

    src_handle
        .push_buffer(buffer_with_pts(6_000))
        .await
        .unwrap();
    wait_until(
        || handle.position() == ClockTime::from_nanos(6_000),
        "position at the post-seek PTS",
    )
    .await;

    src_handle.end_stream();
    handle.wait().await.unwrap();
}

/// A seek lands WHILE paused (#71): since #163 the seek's path runs through
/// the (gated) sink, which must keep draining its upstream inbox during the
/// hold — otherwise the seek would wedge until resume.
#[tokio::test(flavor = "multi_thread")]
async fn seek_lands_while_paused() {
    use parallax::pipeline::bus::MessageKind;

    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(32);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, sink).unwrap();

    let executor = Executor::new();
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();

    src_handle
        .push_buffer(buffer_with_pts(10_000))
        .await
        .unwrap();
    wait_until(
        || handle.position() == ClockTime::from_nanos(10_000),
        "first buffer presented",
    )
    .await;

    handle.pause();
    assert!(handle.seek_time(ClockTime::from_nanos(500)).await);

    // The seek completes during the pause: SeekDone posts without a resume.
    let mut seek_done = false;
    for _ in 0..400 {
        while let Some(msg) = bus.poll() {
            if matches!(msg.kind, MessageKind::SeekDone { .. }) {
                seek_done = true;
            }
        }
        if seek_done {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(seek_done, "seek must land while paused");
    assert!(handle.is_paused());

    handle.resume();
    src_handle.end_stream();
    handle.wait().await.unwrap();
}

/// A sink that takes its time over every buffer, so the links in front of
/// it stay full, and logs the PTS of what it consumed, in nanoseconds.
struct SlowSink(Arc<std::sync::Mutex<Vec<u64>>>);

impl parallax::element::AsyncSink for SlowSink {
    async fn consume(
        &mut self,
        ctx: &parallax::element::ConsumeContext<'_>,
    ) -> parallax::Result<()> {
        tokio::time::sleep(Duration::from_millis(20)).await;
        self.0.lock().unwrap().push(ctx.metadata().pts.nanos());
        Ok(())
    }
}

/// A seek while paused lands when a transform in front of the sink is
/// parked on a full link (#531). The paused sink stopped draining at its
/// first fresh buffer. The transform, waiting for room, never read its
/// inbox, so the seek reached the source only after `resume()`. Every
/// player graph (demuxer → decoder → sink) has this shape;
/// `seek_lands_while_paused` above has no transform, and no backlog.
#[tokio::test(flavor = "multi_thread")]
async fn seek_lands_while_paused_behind_a_parked_transform() {
    use parallax::elements::PassThrough;
    use parallax::pipeline::ExecutorConfig;
    use parallax::pipeline::flow::WaterMarks;

    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(64);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let pass = pipeline.add_transform("pass", PassThrough::new());
    let consumed = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = pipeline.add_async_sink("sink", SlowSink(consumed.clone()));
    pipeline.link(src, pass).unwrap();
    let to_sink = pipeline.link(pass, sink).unwrap();
    // Busy when the link in front of the sink is full, Ready once empty.
    let in_front = pipeline
        .monitor_link_with(to_sink, WaterMarks::new(2, 0))
        .unwrap();

    let executor = Executor::with_config(ExecutorConfig::default().with_channel_capacity(2));
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();

    for i in 1..=30 {
        src_handle
            .push_buffer(buffer_with_pts(i * 10_000))
            .await
            .unwrap();
    }
    // The pause gates the source, so the links have to be full before it:
    // a few buffers through a 20 ms sink is long enough for the transform
    // to be parked on the full link in front of it.
    wait_until(
        || consumed.lock().unwrap().len() >= 3,
        "the links in front of the slow sink filled",
    )
    .await;

    handle.pause();
    // The seek must find the graph wedged, not on its way there: the sink
    // has finished the buffer in hand, stashed the next and stopped
    // draining, and the transform has filled the link again and parked on
    // it. Observed rather than waited for: the link full, and nothing
    // consumed across three looks spaced past one 20 ms buffer.
    wait_for_wedge(&consumed, &in_front).await;
    // Two seeks, the second sent before the first one's flush is back: a
    // user scrubbing. Both land.
    assert!(handle.seek_time(ClockTime::from_nanos(500)).await);
    assert!(handle.seek_time(ClockTime::from_nanos(900)).await);

    let mut landed = std::collections::HashSet::new();
    for _ in 0..600 {
        while let Some(msg) = bus.poll() {
            if let MessageKind::SeekDone { seqnum, .. } = msg.kind {
                landed.insert(seqnum);
            }
        }
        if landed.len() == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        landed.len(),
        2,
        "both seeks land within 3 s, without a resume"
    );
    assert!(handle.is_paused());

    // What the source sends after the seeks reaches the sink, all of it:
    // nothing is left discarding once the flush is back. (These are no
    // pictures, so the sink asks for none and the pause gates the source:
    // none of it arrives before the resume. What a sink of pictures gets
    // while paused is `paused_seek_tests`' subject.)
    // And nothing from before the seeks does: the
    // buffer it held and the links' backlog went with the flush. (Most of
    // the 30 pushed above never left `AppSrc`'s own queue; that it drops
    // them on a seek is `AppSrc`'s doing, not this fix's.)
    let before = consumed.lock().unwrap().len();
    let after: Vec<u64> = (1..=5).map(|i| 2_000_000 + i * 10_000).collect();
    for &pts in &after {
        src_handle.push_buffer(buffer_with_pts(pts)).await.unwrap();
    }
    handle.resume();
    src_handle.end_stream();
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("the run ends")
        .unwrap();
    assert_eq!(consumed.lock().unwrap()[before..], after);
}

/// Forwards every buffer and refuses every seek, counting the refusals: a
/// mid-graph element that cannot map a target (a demuxer without an index,
/// say).
struct RefusesSeeks(Arc<AtomicU64>);

impl parallax::element::Transform for RefusesSeeks {
    fn transform(&mut self, buffer: Buffer) -> parallax::Result<parallax::element::Output> {
        Ok(parallax::element::Output::single(buffer))
    }

    fn passthrough(&self) -> bool {
        true
    }

    fn handle_upstream_event(
        &mut self,
        event: &parallax::event::Event,
    ) -> parallax::event::EventResult {
        match event {
            parallax::event::Event::Seek(_) => {
                self.0.fetch_add(1, Ordering::SeqCst);
                parallax::event::EventResult::Error
            }
            _ => parallax::event::EventResult::NotHandled,
        }
    }
}

/// A seek refused while paused loses nothing (#606). The transform in front
/// of the sink is parked on a full link when the seek reaches it, and refuses
/// it. Since #531 the sink discarded what reached it from the moment it sent
/// the seek on, so the backlog in front of the refusal was lost: the
/// transform read the seek only once it had room. Now a task parked on a
/// full link reads its inbox, and the sink discards only once a flush is on
/// its way back to it, which a refusal never starts: after the resume, every
/// buffer pushed plays, once and in order.
#[tokio::test(flavor = "multi_thread")]
async fn a_seek_refused_while_paused_loses_nothing() {
    use parallax::pipeline::ExecutorConfig;
    use parallax::pipeline::flow::WaterMarks;

    const PUSHED: u64 = 30;
    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(64);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let refusals = Arc::new(AtomicU64::new(0));
    let refuse = pipeline.add_transform("refuse", RefusesSeeks(refusals.clone()));
    let consumed = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = pipeline.add_async_sink("sink", SlowSink(consumed.clone()));
    pipeline.link(src, refuse).unwrap();
    let to_sink = pipeline.link(refuse, sink).unwrap();
    let in_front = pipeline
        .monitor_link_with(to_sink, WaterMarks::new(2, 0))
        .unwrap();

    let executor = Executor::with_config(ExecutorConfig::default().with_channel_capacity(2));
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();
    for i in 1..=PUSHED {
        src_handle
            .push_buffer(buffer_with_pts(i * 10_000))
            .await
            .unwrap();
    }
    wait_until(
        || consumed.lock().unwrap().len() >= 3,
        "the links in front of the slow sink filled",
    )
    .await;

    handle.pause();
    // Wedged, as in the test above: the link full, the sink idle.
    wait_for_wedge(&consumed, &in_front).await;
    assert!(handle.seek_time(ClockTime::from_nanos(500)).await);
    // The transform refuses it while paused, and nothing lands.
    let mut refused = false;
    for _ in 0..600 {
        while let Some(msg) = bus.poll() {
            if matches!(msg.kind, MessageKind::SeekDone { .. }) {
                panic!("a refused seek landed");
            }
        }
        refused = refusals.load(Ordering::SeqCst) == 1;
        if refused {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(refused, "the transform refuses the seek while paused");
    assert!(handle.is_paused());

    handle.resume();
    src_handle.end_stream();
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("the run ends")
        .unwrap();

    let expected: Vec<u64> = (1..=PUSHED).map(|i| i * 10_000).collect();
    assert_eq!(
        *consumed.lock().unwrap(),
        expected,
        "every buffer plays once and in order: a refused seek discards nothing"
    );
}

/// Forwards every buffer and answers every seek by sending on a translation
/// of it that does not flush, counting the seeks it translates.
struct TranslatesWithoutFlush(Arc<AtomicU64>);

impl parallax::element::Transform for TranslatesWithoutFlush {
    fn transform(&mut self, buffer: Buffer) -> parallax::Result<parallax::element::Output> {
        Ok(parallax::element::Output::single(buffer))
    }

    fn passthrough(&self) -> bool {
        true
    }

    fn handle_upstream_event(
        &mut self,
        event: &parallax::event::Event,
    ) -> parallax::event::EventResult {
        use parallax::event::{Event, EventResult, SeekFlags};
        match event {
            Event::Seek(seek) => {
                self.0.fetch_add(1, Ordering::SeqCst);
                let onward = seek
                    .derive(seek.format, seek.start.clone())
                    .with_flags(SeekFlags::KEY_UNIT);
                EventResult::Forward(Box::new(Event::Seek(onward)))
            }
            _ => EventResult::NotHandled,
        }
    }
}

/// #600 review, then #606: a seek passed on as one that does not flush
/// starts no paused discard. Here the transform in front of the sink passes
/// the seek on translated into one that does not flush, so no flush comes
/// back, and the sink, which discards only while a flush is on its way,
/// holds what it has: after the resume, every buffer pushed plays, in
/// order, and the run ends.
#[tokio::test(flavor = "multi_thread")]
async fn a_seek_translated_to_one_that_does_not_flush_starts_no_paused_discard() {
    use parallax::pipeline::ExecutorConfig;
    use parallax::pipeline::flow::WaterMarks;

    const PUSHED: u64 = 30;
    const LATER: u64 = 10;
    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(64);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let translated = Arc::new(AtomicU64::new(0));
    let translate = pipeline.add_transform("translate", TranslatesWithoutFlush(translated.clone()));
    let consumed = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = pipeline.add_async_sink("sink", SlowSink(consumed.clone()));
    pipeline.link(src, translate).unwrap();
    let to_sink = pipeline.link(translate, sink).unwrap();
    let in_front = pipeline
        .monitor_link_with(to_sink, WaterMarks::new(2, 0))
        .unwrap();

    let executor = Executor::with_config(ExecutorConfig::default().with_channel_capacity(2));
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();
    for i in 1..=PUSHED {
        src_handle
            .push_buffer(buffer_with_pts(i * 10_000))
            .await
            .unwrap();
    }
    wait_until(
        || consumed.lock().unwrap().len() >= 3,
        "the links in front of the slow sink filled",
    )
    .await;

    handle.pause();
    // Wedged, as in the tests above: the link full, the sink idle.
    wait_for_wedge(&consumed, &in_front).await;
    let before = consumed.lock().unwrap().len();
    assert!(handle.seek_time(ClockTime::from_nanos(500)).await);
    wait_until(
        || translated.load(Ordering::SeqCst) == 1,
        "the transform reads the seek while paused",
    )
    .await;
    assert!(handle.is_paused());

    handle.resume();
    // The source takes the translated seek once it has sent what it was
    // sending when the seek came, which may be after the resume: a seek that
    // does not flush rides behind the data (#606). An `AppSrc` drops what is
    // queued when it takes it, so the buffers pushed from here are pushed
    // after it has, and only they are sure to play.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    'answered: loop {
        while let Some(msg) = bus.poll() {
            if matches!(msg.kind, MessageKind::SeekDone { .. }) {
                break 'answered;
            }
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the source answers the translated seek"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    for i in PUSHED + 1..=PUSHED + LATER {
        src_handle
            .push_buffer(buffer_with_pts(i * 10_000))
            .await
            .unwrap();
    }
    src_handle.end_stream();
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("the run ends")
        .unwrap();

    let all = consumed.lock().unwrap().clone();
    let after = &all[before..];
    assert!(after.windows(2).all(|w| w[0] < w[1]), "in order: {after:?}");
    let later: Vec<u64> = (PUSHED + 1..=PUSHED + LATER).map(|i| i * 10_000).collect();
    assert!(
        after.ends_with(&later),
        "every buffer pushed after the resume plays: {after:?}"
    );
}

/// Wait for the first `SeekDone` on the bus, for at most `within`.
async fn seek_done_within(bus: &mut parallax::pipeline::bus::Bus, within: Duration) -> bool {
    let deadline = std::time::Instant::now() + within;
    while std::time::Instant::now() < deadline {
        while let Some(msg) = bus.poll() {
            if matches!(msg.kind, MessageKind::SeekDone { .. }) {
                return true;
            }
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    false
}

/// #606, with nothing paused: a seek reaches the source past a transform
/// parked on a full link. The transform fans out to two sinks; one of them
/// stops in its first consume until the test lets go, so the transform
/// waits for room on that branch, and the other sink, idle, takes the seek
/// in and sends it on. The transform read no inbox while it waited, so the
/// seek reached the source only once the stopped sink went on. It now
/// lands while that sink is still stopped. The idle sink, which took the
/// buffer before the seek interrupted the send, is not sent it again; the
/// stopped one is sent it once it has room, and may shed it, the seek having
/// flushed it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_seek_reaches_the_source_past_a_transform_parked_on_a_full_link() {
    use parallax::elements::PassThrough;
    use parallax::pipeline::{ExecutorConfig, LinkPolicy};

    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(64);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let pass = pipeline.add_transform("pass", PassThrough::new());
    let stopped_log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let release = Arc::new(tokio::sync::Notify::new());
    let stopped = pipeline.add_async_sink(
        "stopped",
        ParkedSink {
            log: stopped_log.clone(),
            release: Some(release.clone()),
        },
    );
    let idle_log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let idle = pipeline.add_sink(
        "idle",
        RecordingSink {
            log: idle_log.clone(),
            first_block: None,
        },
    );
    // Room in front of the transform for what the source sends and for the
    // flush it answers the seek with: the source is never the one parked.
    pipeline
        .link_pads_full(src, "src", pass, "sink", LinkPolicy::Block, Some(16))
        .unwrap();
    pipeline.link(pass, stopped).unwrap();
    pipeline.link(pass, idle).unwrap();

    let executor = Executor::with_config(ExecutorConfig::default().with_channel_capacity(1));
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();
    for i in 1..=6u64 {
        src_handle
            .push_buffer(buffer_with_pts(i * 10_000))
            .await
            .unwrap();
    }
    // The stopped sink holds the first buffer, its link the second, and the
    // transform the third, which the idle sink has taken.
    wait_until(
        || snapshot(&idle_log).contains(&"buf:30000".to_string()),
        "the idle sink took the buffer the transform waits to send",
    )
    .await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        snapshot(&stopped_log)
            .iter()
            .filter(|e| e.starts_with("buf:"))
            .count(),
        1,
        "the stopped sink is still in its first consume"
    );

    assert!(handle.seek_time(ClockTime::from_nanos(500)).await);
    let landed = seek_done_within(&mut bus, Duration::from_secs(3)).await;
    release.notify_one();
    assert!(
        landed,
        "the seek lands while the transform waits for room in front of the stopped sink"
    );

    src_handle.end_stream();
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("the run ends")
        .unwrap();
    for (sink, log) in [
        ("idle", snapshot(&idle_log)),
        ("stopped", snapshot(&stopped_log)),
    ] {
        let buffers: Vec<&String> = log.iter().filter(|e| e.starts_with("buf:")).collect();
        let once: HashSet<&String> = buffers.iter().copied().collect();
        assert_eq!(
            buffers.len(),
            once.len(),
            "{sink} got a buffer twice: {log:?}"
        );
    }
    let idle_log = snapshot(&idle_log);
    assert_eq!(
        idle_log.iter().filter(|e| *e == "buf:30000").count(),
        1,
        "the idle sink got the buffer the seek interrupted, once: {idle_log:?}"
    );
}

/// Makes eight buffers of every input (PTS `p`, `p + 1`, …, `p + 7`), and
/// handles every seek itself, as a buffering element does: the flush starts
/// here, and the seek goes no further.
struct FansOutAndHandlesSeeks;

impl parallax::element::Transform for FansOutAndHandlesSeeks {
    fn transform(&mut self, buffer: Buffer) -> parallax::Result<parallax::element::Output> {
        let pts = buffer.metadata().pts.nanos();
        Ok(parallax::element::Output::Multiple(
            (0..8).map(|j| buffer_with_pts(pts + j)).collect(),
        ))
    }

    fn handle_upstream_event(
        &mut self,
        event: &parallax::event::Event,
    ) -> parallax::event::EventResult {
        match event {
            parallax::event::Event::Seek(_) => parallax::event::EventResult::handled(),
            _ => parallax::event::EventResult::NotHandled,
        }
    }
}

/// #606: a transform that handles a seek while it waits for room sends
/// nothing it made before it after its flush. It is parked part way through
/// the eight buffers one input made; the seek reaches it there (the sink is
/// paused, holding one), and it flushes. What it was sending, and the rest
/// of that input's buffers, are from before the flush. They must not follow
/// it out of the transform — its src pad sees, after the `FlushStart`, only
/// whole inputs from their first buffer — nor reach the sink after the
/// `FlushStop`. (What waits in front of the transform is the next input,
/// which a buffering element keeps across its own flush, so it plays.)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_transform_that_flushes_while_parked_sends_nothing_from_before_it() {
    use parallax::pipeline::ExecutorConfig;
    use parallax::pipeline::flow::{FlowSignal, WaterMarks};

    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(64);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let fans = pipeline.add_transform("fans", FansOutAndHandlesSeeks);
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let release = Arc::new(tokio::sync::Notify::new());
    let sink = pipeline.add_async_sink(
        "sink",
        ParkedSink {
            log: log.clone(),
            release: Some(release.clone()),
        },
    );
    pipeline.link(src, fans).unwrap();
    let to_sink = pipeline.link(fans, sink).unwrap();
    let in_front = pipeline
        .monitor_link_with(to_sink, WaterMarks::new(2, 0))
        .unwrap();
    // What leaves the transform, as its src pad sees it.
    let sent = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sent_probe = sent.clone();
    let _ = pipeline.add_probe(
        PadRef::src(fans),
        ProbeType::BUFFER
            .union(ProbeType::EVENT_DOWN)
            .union(ProbeType::EVENT_FLUSH),
        move |data| {
            use parallax::pipeline::probe::ProbeData;
            let entry = match data {
                ProbeData::Buffer(buffer) => format!("buf:{}", buffer.metadata().pts.nanos()),
                ProbeData::BufferMut(buffer) => format!("buf:{}", buffer.metadata().pts.nanos()),
                ProbeData::Event(event) => format!("ev:{}", event.name()),
                ProbeData::Idle => return ProbeReturn::Ok,
            };
            sent_probe.lock().unwrap().push(entry);
            ProbeReturn::Ok
        },
    );

    let executor = Executor::with_config(ExecutorConfig::default().with_channel_capacity(2));
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();
    for i in 1..=3u64 {
        src_handle
            .push_buffer(buffer_with_pts(i * 1_000))
            .await
            .unwrap();
    }
    wait_until(
        || snapshot(&log).contains(&"buf:1000".to_string()),
        "the sink is in its first consume",
    )
    .await;
    // Paused before the sink goes on: it keeps the next buffer, two more
    // fill its link, and the transform waits with the rest of the first
    // input's eight.
    handle.pause();
    release.notify_one();
    wait_until(
        || {
            snapshot(&log).contains(&"ev:pause".to_string())
                && in_front.signal() == FlowSignal::Busy
        },
        "the paused sink holds a buffer and its link is full",
    )
    .await;
    tokio::time::sleep(Duration::from_millis(50)).await;

    assert!(handle.seek_time(ClockTime::from_nanos(500)).await);
    assert!(
        seek_done_within(&mut bus, Duration::from_secs(3)).await,
        "the transform handles the seek while paused"
    );
    handle.resume();
    src_handle.end_stream();
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("the run ends")
        .unwrap();

    let whole_inputs = (2..=3u64)
        .flat_map(|i| (0..8).map(move |j| i * 1_000 + j))
        .collect::<Vec<_>>();
    let sent = snapshot(&sent);
    let start = sent
        .iter()
        .position(|e| e == "ev:flush-start")
        .expect("the transform flushed");
    let sent_after: Vec<u64> = sent[start..]
        .iter()
        .filter_map(|e| e.strip_prefix("buf:"))
        .map(|pts| pts.parse().unwrap())
        .collect();
    assert_eq!(
        sent_after, whole_inputs,
        "after its flush the transform sends only whole inputs: {sent:?}"
    );

    let log = snapshot(&log);
    let stop = log
        .iter()
        .position(|e| e == "ev:flush-stop")
        .expect("the flush reached the sink");
    let after: Vec<u64> = log[stop..]
        .iter()
        .filter_map(|e| e.strip_prefix("buf:"))
        .map(|pts| pts.parse().unwrap())
        .collect();
    assert!(
        after.iter().all(|pts| pts / 1_000 >= 2),
        "a buffer of the input the transform was sending followed its flush: {log:?}"
    );
    assert_eq!(
        after, whole_inputs,
        "the inputs behind the flush play whole and in order: {log:?}"
    );
}

/// #606 review: a seek that does not flush, read by a transform parked part
/// way through one input's outputs, is handled once all of them have gone.
/// The transform answers it with a `Segment`, so where it handles the seek
/// is where that segment goes. The seek used to be handed back as soon as
/// the buffer it interrupted had gone, and the segment went out ahead of the
/// rest of that input's eight buffers — data from before the seek, under the
/// seek's segment. Before #606 it waited in the inbox until the whole input
/// had left, and it does again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_seek_that_does_not_flush_waits_for_the_whole_input() {
    use parallax::event::{Event, SeekEvent, SeekFlags};
    use parallax::pipeline::ExecutorConfig;
    use parallax::pipeline::flow::{FlowSignal, WaterMarks};
    use parallax::pipeline::probe::ProbeData;

    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(64);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let fans = pipeline.add_transform("fans", FansOutAndHandlesSeeks);
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let release = Arc::new(tokio::sync::Notify::new());
    let sink = pipeline.add_async_sink(
        "sink",
        ParkedSink {
            log: log.clone(),
            release: Some(release.clone()),
        },
    );
    pipeline.link(src, fans).unwrap();
    let to_sink = pipeline.link(fans, sink).unwrap();
    let in_front = pipeline
        .monitor_link_with(to_sink, WaterMarks::new(2, 0))
        .unwrap();
    // The paused sink passing the seek on, up to the transform.
    let passed_on = Arc::new(AtomicU64::new(0));
    let passed_on_probe = passed_on.clone();
    let _ = pipeline.add_probe(PadRef::sink(sink), ProbeType::EVENT_UP, move |data| {
        if let ProbeData::Event(Event::Seek(_)) = data {
            passed_on_probe.fetch_add(1, Ordering::SeqCst);
        }
        ProbeReturn::Ok
    });

    let executor = Executor::with_config(ExecutorConfig::default().with_channel_capacity(2));
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();
    for i in 1..=2u64 {
        src_handle
            .push_buffer(buffer_with_pts(i * 1_000))
            .await
            .unwrap();
    }
    wait_until(
        || snapshot(&log).contains(&"buf:1000".to_string()),
        "the sink is in its first consume",
    )
    .await;
    // Paused before the sink goes on: it keeps the next buffer, two more
    // fill its link, and the transform waits with the rest of the first
    // input's eight.
    handle.pause();
    release.notify_one();
    wait_until(
        || {
            snapshot(&log).contains(&"ev:pause".to_string())
                && in_front.signal() == FlowSignal::Busy
        },
        "the paused sink holds a buffer and its link is full",
    )
    .await;
    tokio::time::sleep(Duration::from_millis(50)).await;

    let queued = SeekEvent::new_time(ClockTime::from_nanos(500)).with_flags(SeekFlags::KEY_UNIT);
    assert!(handle.seek(queued).await);
    wait_until(
        || passed_on.load(Ordering::SeqCst) == 1,
        "the paused sink passes the seek on",
    )
    .await;
    // Time for the transform, parked, to read it.
    tokio::time::sleep(Duration::from_millis(100)).await;
    handle.resume();
    assert!(
        seek_done_within(&mut bus, Duration::from_secs(5)).await,
        "the transform answers the seek"
    );
    src_handle.end_stream();
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("the run ends")
        .unwrap();

    let log = snapshot(&log);
    let segments: Vec<usize> = log
        .iter()
        .enumerate()
        .filter(|(_, e)| *e == "ev:segment")
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        segments.len(),
        2,
        "the stream's segment and the seek's: {log:?}"
    );
    let at = |entry: &str| {
        log.iter()
            .position(|e| e == entry)
            .unwrap_or_else(|| panic!("{entry} reached the sink: {log:?}"))
    };
    assert!(
        at("buf:1007") < segments[1],
        "the seek's segment follows every buffer of the input the transform was \
         sending: {log:?}"
    );
    assert!(
        segments[1] < at("buf:2000"),
        "and comes ahead of the next input's: {log:?}"
    );
    let buffers: Vec<u64> = log
        .iter()
        .filter_map(|e| e.strip_prefix("buf:"))
        .map(|pts| pts.parse().unwrap())
        .collect();
    let expected: Vec<u64> = (1..=2u64)
        .flat_map(|i| (0..8).map(move |j| i * 1_000 + j))
        .collect();
    assert_eq!(buffers, expected, "nothing is lost or reordered: {log:?}");
}

/// #606, the end of the stream: a seek while paused reaches the source past
/// a transform parked on a full link with the end of the stream in hand.
/// Since #531 the sink's discard made room for it; the sink now discards only
/// once a flush is coming, so the transform has to read the seek while it
/// waits to send the end, as it does while it waits to send a buffer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_seek_while_paused_passes_a_transform_parked_on_the_end_of_the_stream() {
    use parallax::elements::PassThrough;
    use parallax::pipeline::ExecutorConfig;
    use parallax::pipeline::flow::{FlowSignal, WaterMarks};

    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(64);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let pass = pipeline.add_transform("pass", PassThrough::new());
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let release = Arc::new(tokio::sync::Notify::new());
    let sink = pipeline.add_async_sink(
        "sink",
        ParkedSink {
            log: log.clone(),
            release: Some(release.clone()),
        },
    );
    pipeline.link(src, pass).unwrap();
    let to_sink = pipeline.link(pass, sink).unwrap();
    let in_front = pipeline
        .monitor_link_with(to_sink, WaterMarks::new(1, 0))
        .unwrap();

    let executor = Executor::with_config(ExecutorConfig::default().with_channel_capacity(1));
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();
    // Three buffers and the end: the sink in its first consume, then (once
    // paused) holding the second, the third in its link, and the transform
    // waiting to send the end behind it.
    for i in 1..=3u64 {
        src_handle
            .push_buffer(buffer_with_pts(i * 10_000))
            .await
            .unwrap();
    }
    src_handle.end_stream();
    wait_until(
        || snapshot(&log).contains(&"buf:10000".to_string()),
        "the sink is in its first consume",
    )
    .await;
    handle.pause();
    release.notify_one();
    wait_until(
        || {
            snapshot(&log).contains(&"ev:pause".to_string())
                && in_front.signal() == FlowSignal::Busy
        },
        "the paused sink holds a buffer and its link is full",
    )
    .await;
    tokio::time::sleep(Duration::from_millis(50)).await;

    assert!(handle.seek_time(ClockTime::from_nanos(500)).await);
    assert!(
        seek_done_within(&mut bus, Duration::from_secs(3)).await,
        "the seek lands while paused, past the transform holding the end"
    );
    // The stream it reopened has nothing more to play, so the run may end
    // before the resume does.
    handle.resume();
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("the run ends")
        .unwrap();
}

/// #892: a flushing seek sent behind a queued (non-flushing) one lands while
/// paused, past a transform parked on a full link in front of the paused
/// sink. The transform read the queued seek while it waited for room and
/// held it, as a seek that does not flush waits behind the data (#606), and
/// read nothing behind it: the flushing seek waited there for room that,
/// while paused, only its own flush makes — the sink discards once a node
/// has answered a seek with a flush, and no node had seen it. Both waited
/// for the resume. Until #606 the sink discarded as soon as the flushing
/// seek was asked for, and both went through while paused; they do again,
/// the queued one first, and what plays after the resume starts from the
/// flushing seek.
///
/// `source_parked`: whether the source, which answers both seeks, waits for
/// room too. Then the segment it answers the queued seek with waits for room
/// behind the transform, and the flushing seek has to be handled while that
/// segment waits. Otherwise the link in front of the transform has room for
/// everything pushed, and the source answers both from its paused loop.
async fn queued_then_flushing_seek_lands_while_paused(source_parked: bool) {
    use parallax::elements::PassThrough;
    use parallax::event::{Event, SeekEvent, SeekFlags};
    use parallax::pipeline::flow::WaterMarks;
    use parallax::pipeline::probe::ProbeData;
    use parallax::pipeline::{ExecutorConfig, LinkPolicy};

    const PUSHED: u64 = 30;
    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(64);
    let src_handle = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let pass = pipeline.add_transform("pass", PassThrough::new());
    let consumed = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = pipeline.add_async_sink("sink", SlowSink(consumed.clone()));
    if source_parked {
        pipeline.link(src, pass).unwrap();
    } else {
        pipeline
            .link_pads_full(src, "src", pass, "sink", LinkPolicy::Block, Some(64))
            .unwrap();
    }
    let to_sink = pipeline.link(pass, sink).unwrap();
    let in_front = pipeline
        .monitor_link_with(to_sink, WaterMarks::new(2, 0))
        .unwrap();
    // Where each segment that reaches the sink starts.
    let segments = Arc::new(std::sync::Mutex::new(Vec::new()));
    let segments_probe = segments.clone();
    let _ = pipeline.add_probe(PadRef::sink(sink), ProbeType::EVENT_DOWN, move |data| {
        if let ProbeData::Event(Event::Segment(segment)) = data {
            segments_probe.lock().unwrap().push(segment.start);
        }
        ProbeReturn::Ok
    });

    let executor = Executor::with_config(ExecutorConfig::default().with_channel_capacity(2));
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();
    for i in 1..=PUSHED {
        src_handle
            .push_buffer(buffer_with_pts(i * 10_000))
            .await
            .unwrap();
    }
    wait_until(
        || consumed.lock().unwrap().len() >= 3,
        "the links in front of the slow sink filled",
    )
    .await;

    handle.pause();
    // Wedged: the link in front of the sink full, the sink idle, and the
    // transform parked on it.
    wait_for_wedge(&consumed, &in_front).await;
    let queued = SeekEvent::new_time(ClockTime::from_nanos(500)).with_flags(SeekFlags::KEY_UNIT);
    let flushing = SeekEvent::new_time(ClockTime::from_nanos(900));
    let (queued_seqnum, flushing_seqnum) = (queued.seqnum(), flushing.seqnum());
    assert!(handle.seek(queued).await);
    assert!(handle.seek(flushing).await);

    // Both land without a resume, the queued one first.
    let mut landed = Vec::new();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while !landed.contains(&flushing_seqnum) {
        while let Some(msg) = bus.poll() {
            if let MessageKind::SeekDone { seqnum, .. } = msg.kind {
                landed.push(seqnum);
            }
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the flushing seek lands within 5 s, without a resume (landed: {landed:?})"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        landed,
        [queued_seqnum, flushing_seqnum],
        "both seeks land, in the order they were sent"
    );
    // Its flush reaches the paused sink, and the segment behind it.
    wait_until(
        || segments.lock().unwrap().contains(&900),
        "the flushing seek's segment reaches the paused sink",
    )
    .await;
    assert!(handle.is_paused());

    // After the resume, what the source sends from the flushing seek on
    // plays, all of it, under that seek's segment; nothing from before the
    // seeks does — the buffer the sink held and the links' backlog went with
    // the flush. (`AppSrc` drops what it still had queued when it takes a
    // seek, so only what is pushed from here is sent.)
    let before = consumed.lock().unwrap().len();
    let after: Vec<u64> = (1..=5).map(|i| 2_000_000 + i * 10_000).collect();
    for &pts in &after {
        src_handle.push_buffer(buffer_with_pts(pts)).await.unwrap();
    }
    handle.resume();
    src_handle.end_stream();
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("the run ends")
        .unwrap();
    assert_eq!(consumed.lock().unwrap()[before..], after);
    assert_eq!(
        segments.lock().unwrap().last(),
        Some(&900),
        "the stream plays on under the flushing seek's segment"
    );
}

/// #892, as review found it: only the transform is parked, and the source
/// answers both seeks from its paused loop.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_flushing_seek_behind_a_queued_one_passes_a_parked_transform_while_paused() {
    queued_then_flushing_seek_lands_while_paused(false).await;
}

/// #892 with every link full, the player's shape: the source answering the
/// seeks is parked too, and the segment that answers the queued one waits for
/// room behind the transform.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_flushing_seek_behind_a_queued_one_lands_while_paused_with_every_link_full() {
    queued_then_flushing_seek_lands_while_paused(true).await;
}
