//! Integration tests for runtime pause/resume/position (#71).

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::clock::ClockTime;
use parallax::elements::{AppSrc, NullSink, NullSource};
use parallax::memory::SharedArena;
use parallax::metadata::Metadata;
use parallax::pipeline::bus::MessageKind;
use parallax::pipeline::probe::{PadRef, ProbeReturn, ProbeType};
use parallax::pipeline::{Executor, Pipeline, PipelineState};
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
    release.notify_one();
    tokio::time::sleep(Duration::from_millis(300)).await;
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
    // nothing is left discarding once the flush is back. (The pause gates
    // the source, so none of it arrives before the resume; whether the sink
    // stopped discarding while still paused is not observable from here.)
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

/// The cost of the paused discard (#531), pinned down. A seek sent while
/// paused, with the transform in front of the sink parked on a full link, is
/// refused by that transform. The sink discards what is in front of it from
/// the moment it forwards the seek: the transform reads the seek only once
/// it has room, so the refusal comes after the discard. No flush follows.
/// What plays after the resume is the stream from where the transform had
/// got, every buffer once and in order, with the backlog in front of the
/// transform missing. Holding that backlog instead keeps the links full,
/// and the seek then waits for the resume — the wedge this change removes.
#[tokio::test(flavor = "multi_thread")]
async fn a_seek_refused_while_paused_loses_only_the_backlog_in_front_of_the_refusal() {
    use parallax::pipeline::ExecutorConfig;
    use parallax::pipeline::flow::WaterMarks;

    const PUSHED: u64 = 30;
    const CAPACITY: usize = 2;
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

    let executor = Executor::with_config(ExecutorConfig::default().with_channel_capacity(CAPACITY));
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
    let before = consumed.lock().unwrap().clone();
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

    let all = consumed.lock().unwrap().clone();
    let after = &all[before.len()..];
    // Everything after the resume is the stream going on: in order, each
    // buffer once, through to the last one pushed.
    assert!(after.windows(2).all(|w| w[0] < w[1]), "in order: {after:?}");
    assert_eq!(after.last(), Some(&(PUSHED * 10_000)), "played to the end");
    // What is missing is the backlog the sink discarded before the refusal:
    // the link in front of it and the buffer it held, plus the buffer the
    // transform was parked with. Bounded by the links, not by the stream:
    // twice that, for whatever the scheduler lets through meanwhile.
    let lost = PUSHED as usize - all.len();
    let bound = 2 * (CAPACITY + 2);
    assert!(lost >= 1, "the discard happened: {after:?}");
    assert!(
        lost <= bound,
        "lost {lost}, more than the {bound} the links in front of the refusal account for"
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

/// #600 review: the paused discard ends when the ledger settles without a
/// flush, whatever settles it. Here the transform in front of the sink
/// passes the seek on translated into one that does not flush, so no flush
/// comes back. The sink discards only until the transform has answered:
/// after the resume, every buffer pushed plays, in order, and the run ends.
#[tokio::test(flavor = "multi_thread")]
async fn a_seek_translated_to_one_that_does_not_flush_ends_the_paused_discard() {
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
    // The source takes the translated seek when its task next reads its
    // inbox, which may be after the resume (#606), and an `AppSrc` drops
    // what is queued when it does: the buffers pushed from here are pushed
    // after it has, so the discard is all this test measures.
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
