//! Regression tests for cooperative stop (#23): a live (infinite) source has
//! no natural EOS, and `abort()` alone cannot end a produce loop that never
//! reaches an await point. `PipelineHandle::stop()` must end the loop
//! gracefully — EOS reaches the sink and `wait()` returns `Ok` — and
//! `abort()` must also raise the flag so live sources exit.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::element::{ProduceContext, ProduceResult, Source};
use parallax::elements::{AppSink, AppSinkHandle, EndReason};
use parallax::error::{Error, Result};
use parallax::memory::SharedArena;
use parallax::metadata::Metadata;
use parallax::pipeline::{Executor, Pipeline};

/// A live source: produces small buffers forever, never EOS on its own.
/// Counts produce() calls so tests can observe whether the loop still runs.
struct InfiniteSource {
    sequence: u64,
    calls: Arc<AtomicU64>,
    arena: SharedArena,
}

impl InfiniteSource {
    fn new(calls: Arc<AtomicU64>) -> Self {
        Self {
            sequence: 0,
            calls,
            arena: SharedArena::new(64, 256).unwrap(),
        }
    }
}

impl Source for InfiniteSource {
    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.arena.reclaim();
        let slot = self
            .arena
            .acquire()
            .ok_or_else(|| Error::Element("arena exhausted".into()))?;
        let buffer = Buffer::new(
            MemoryHandle::with_len(slot, 64),
            Metadata::from_sequence(self.sequence),
        );
        self.sequence += 1;
        Ok(ProduceResult::OwnBuffer(buffer))
    }

    fn name(&self) -> &str {
        "infinite-source"
    }
}

/// Wait for the sink to learn the stream ended, and assert it ended cleanly.
///
/// `end_reason()`, not `ended()`: nobody pulls in these tests, so the queue
/// never drains and `ended()` — which waits for that, so a `select!` consumer
/// loses nothing — would never fire. Knowing *that* it stopped and waiting
/// until everything has been consumed are different questions.
async fn wait_for_eos(handle: &AppSinkHandle, what: &str) {
    let deadline = Instant::now() + Duration::from_secs(10);
    let reason = loop {
        if let Some(reason) = handle.end_reason() {
            break reason;
        }
        assert!(
            Instant::now() < deadline,
            "sink never terminated after {what}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert_eq!(
        reason,
        EndReason::Eos,
        "a cooperative stop should read as a clean end of stream"
    );
}

/// Assert the source's produce loop goes quiet within a bound.
async fn wait_for_source_exit(calls: &Arc<AtomicU64>, what: &str) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let before = calls.load(Ordering::Relaxed);
        tokio::time::sleep(Duration::from_millis(100)).await;
        if calls.load(Ordering::Relaxed) == before {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "live source still producing after {what}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stop_ends_live_source_with_clean_eos() {
    let calls = Arc::new(AtomicU64::new(0));
    // Live-video shape: bounded sink that sheds frames instead of
    // back-pressuring the pipeline (nobody pulls in this test).
    let sink = AppSink::with_max_buffers(4).drop_on_full(true);
    let handle = sink.handle();

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", InfiniteSource::new(calls.clone()));
    let snk = pipeline.add_async_sink("sink", sink);
    pipeline.link(src, snk).unwrap();

    let executor = Executor::new();
    let pipeline_handle = executor.start(&mut pipeline).unwrap();

    // Let it actually run first.
    let started = Instant::now();
    while calls.load(Ordering::Relaxed) < 3 {
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "live source never started producing"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    pipeline_handle.stop();

    wait_for_eos(&handle, "stop()").await;
    assert!(
        pipeline_handle.wait().await.is_ok(),
        "cooperative stop is a clean shutdown, not an error"
    );
    wait_for_source_exit(&calls, "stop()+wait()").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn abort_also_ends_live_source() {
    let calls = Arc::new(AtomicU64::new(0));
    let sink = AppSink::with_max_buffers(4).drop_on_full(true);

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", InfiniteSource::new(calls.clone()));
    let snk = pipeline.add_async_sink("sink", sink);
    pipeline.link(src, snk).unwrap();

    let executor = Executor::new();
    let pipeline_handle = executor.start(&mut pipeline).unwrap();

    let started = Instant::now();
    while calls.load(Ordering::Relaxed) < 3 {
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "live source never started producing"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    pipeline_handle.abort();

    wait_for_source_exit(&calls, "abort()").await;
}

/// A sink that takes its time over every buffer, and says when it is gone.
struct SlowSink {
    consumed: Arc<AtomicU64>,
    dropped: Arc<std::sync::atomic::AtomicBool>,
}

impl parallax::element::Sink for SlowSink {
    fn consume(&mut self, _ctx: &parallax::element::ConsumeContext) -> Result<()> {
        // A sound card playing out, at a frame every 20 ms. In place, so the
        // runtime hands the worker's other duties — its timers among them —
        // to another thread: a plain sleep stalls the timer that paces the
        // RT thread, and its bridge would never fill.
        tokio::task::block_in_place(|| std::thread::sleep(Duration::from_millis(20)));
        self.consumed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

impl Drop for SlowSink {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::SeqCst);
    }
}

/// `abort_and_wait` (#400) ends a run now — what is queued in front of a
/// slow sink is not played out, as `stop()` would — and returns only once
/// the sink is gone: a player about to open the same device again needs
/// to know that it has been released.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn abort_and_wait_returns_with_the_elements_dropped_and_the_tail_unplayed() {
    let calls = Arc::new(AtomicU64::new(0));
    let consumed = Arc::new(AtomicU64::new(0));
    let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("live", InfiniteSource::new(calls.clone()));
    let sink = pipeline.add_sink(
        "slow",
        SlowSink {
            consumed: consumed.clone(),
            dropped: dropped.clone(),
        },
    );
    pipeline.link(src, sink).unwrap();
    let executor = Executor::with_config(
        parallax::pipeline::ExecutorConfig::default().with_channel_capacity(64),
    );
    let handle = executor.start(&mut pipeline).unwrap();
    let ended = handle.ended();

    // Let the link fill: 64 buffers is over a second of playing out.
    let deadline = Instant::now() + Duration::from_secs(5);
    while calls.load(Ordering::Relaxed) < 64 {
        assert!(
            Instant::now() < deadline,
            "the source never filled the link"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let before = consumed.load(Ordering::Relaxed);

    // A guard against a hang, not a measure: the count below is the proof.
    tokio::time::timeout(Duration::from_secs(5), handle.abort_and_wait())
        .await
        .expect("abort_and_wait returned");
    assert!(
        dropped.load(Ordering::SeqCst),
        "the sink is gone when it returns"
    );
    // The link held 64; a few may go between taking the count and the cut
    // on a slow machine, a play-out is all of them.
    assert!(
        consumed.load(Ordering::Relaxed) <= before + 5,
        "{} consumed after the abort",
        consumed.load(Ordering::Relaxed) - before
    );
    assert!(matches!(ended.await, EndReason::Aborted));
}

/// A live source for the RT thread: never ends, counts what it made.
struct RtLiveSource {
    made: Arc<AtomicU64>,
    sequence: u64,
    arena: SharedArena,
}

impl Source for RtLiveSource {
    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        self.arena.reclaim();
        let Some(slot) = self.arena.acquire() else {
            return Ok(ProduceResult::WouldBlock);
        };
        self.made.fetch_add(1, Ordering::Relaxed);
        let buffer = Buffer::new(
            MemoryHandle::with_len(slot, 64),
            Metadata::from_sequence(self.sequence),
        );
        self.sequence += 1;
        Ok(ProduceResult::OwnBuffer(buffer))
    }

    fn name(&self) -> &str {
        "rt-live"
    }

    fn execution_hints(&self) -> parallax::element::ExecutionHints {
        parallax::element::ExecutionHints::rt_safe()
    }
}

/// The same cut for a sink fed across an RT bridge (#400's review). That
/// path drains the bridge without ever waiting, so a cancellation never
/// lands in it: before the cut was checked there, an abort played out
/// everything the RT thread had queued.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn abort_and_wait_cuts_a_sink_fed_from_an_rt_bridge() {
    let made = Arc::new(AtomicU64::new(0));
    let consumed = Arc::new(AtomicU64::new(0));
    let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "rt-live",
        RtLiveSource {
            made: made.clone(),
            sequence: 0,
            arena: SharedArena::new(64, 128).unwrap(),
        },
    );
    let sink = pipeline.add_sink(
        "slow",
        SlowSink {
            consumed: consumed.clone(),
            dropped: dropped.clone(),
        },
    );
    pipeline.link(src, sink).unwrap();
    let executor = Executor::with_config(parallax::pipeline::ExecutorConfig::hybrid());
    let handle = executor.start(&mut pipeline).unwrap();

    // The RT thread runs ahead of a sink taking 20 ms a buffer.
    let deadline = Instant::now() + Duration::from_secs(5);
    while made.load(Ordering::Relaxed) < consumed.load(Ordering::Relaxed) + 32 {
        assert!(
            Instant::now() < deadline,
            "the RT source never got ahead: {} made, {} consumed",
            made.load(Ordering::Relaxed),
            consumed.load(Ordering::Relaxed)
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let before = consumed.load(Ordering::Relaxed);

    tokio::time::timeout(Duration::from_secs(5), handle.abort_and_wait())
        .await
        .expect("abort_and_wait returned");
    assert!(
        dropped.load(Ordering::SeqCst),
        "the sink is gone when it returns"
    );
    // The bridge held 16: a play-out is all of them.
    assert!(
        consumed.load(Ordering::Relaxed) <= before + 5,
        "{} consumed after the abort ({} made since the count was taken)",
        consumed.load(Ordering::Relaxed) - before,
        made.load(Ordering::Relaxed) - before
    );
}
