//! A seek and the end of the stream travelling past each other (#391).
//!
//! A seek enters at the sinks and travels upstream; the end of the stream
//! leaves the source and travels down. When the source has already said
//! "that was all" by the time the seek reaches it, the seek still has to
//! happen: for whoever asked, the stream was still playing.

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::clock::ClockTime;
use parallax::element::{Output, ProduceContext, ProduceResult, Source, Transform};
use parallax::elements::{AppSink, Pulled};
use parallax::error::Result;
use parallax::event::{Event, EventResult, SeekEvent, SeekFlags};
use parallax::memory::SharedArena;
use parallax::metadata::Metadata;
use parallax::pipeline::bus::MessageKind;
use parallax::pipeline::{EndReason, Executor, ExecutorConfig, Pipeline};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

/// A seekable source of `total` buffers, 10 ms apart, that can be sent back
/// to any of them.
struct ShortClip {
    arena: SharedArena,
    next: u64,
    total: u64,
    ended: Arc<AtomicBool>,
    seeks: Arc<AtomicU64>,
    /// Claims to seek and then declines every seek, as a source can.
    declines: bool,
}

impl ShortClip {
    fn new(total: u64) -> (Self, Arc<AtomicBool>, Arc<AtomicU64>) {
        let ended = Arc::new(AtomicBool::new(false));
        let seeks = Arc::new(AtomicU64::new(0));
        let clip = Self {
            arena: SharedArena::new(64, 32).unwrap(),
            next: 0,
            total,
            ended: ended.clone(),
            seeks: seeks.clone(),
            declines: false,
        };
        (clip, ended, seeks)
    }

    fn declining(mut self) -> Self {
        self.declines = true;
        self
    }
}

impl Source for ShortClip {
    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        if self.next >= self.total {
            self.ended.store(true, Ordering::SeqCst);
            return Ok(ProduceResult::Eos);
        }
        self.arena.reclaim();
        let Some(slot) = self.arena.acquire() else {
            return Ok(ProduceResult::WouldBlock);
        };
        let pts = ClockTime::from_millis(self.next * 10);
        self.next += 1;
        Ok(ProduceResult::OwnBuffer(Buffer::new(
            MemoryHandle::with_len(slot, 8),
            Metadata::from_pts(pts),
        )))
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn handle_upstream_event(&mut self, event: &Event) -> EventResult {
        let Event::Seek(seek) = event else {
            return EventResult::NotHandled;
        };
        self.seeks.fetch_add(1, Ordering::SeqCst);
        if self.declines {
            return EventResult::NotHandled;
        }
        let position = seek.start.position.max(0) as u64;
        self.next = position / 10_000_000;
        EventResult::handled_at(seek.start.position)
    }
}

/// Hands every buffer on.
struct Pass;

impl Transform for Pass {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        Ok(Output::Single(buffer))
    }
}

/// What a run looked like from the far end.
struct Run {
    pts: Vec<u64>,
    reason: EndReason,
    done: Vec<Option<u64>>,
    warnings: Vec<String>,
}

/// Build `clip [→ pass] → appsink`, let the clip end with everything in the
/// links, ask for `seek`, then take what comes.
async fn seek_after_the_end(clip: ShortClip, through: bool, seek: SeekEvent) -> Run {
    let ended = clip.ended.clone();
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("clip", clip);
    // One buffer and the sink is inside `consume`, waiting for room: it
    // reads its inbox only once a pull makes some.
    let appsink = AppSink::with_max_buffers(1);
    let pull = appsink.handle();
    let sink = pipeline.add_async_sink("sink", appsink);
    if through {
        let pass = pipeline.add_transform("pass", Pass);
        pipeline.link(src, pass).unwrap();
        pipeline.link(pass, sink).unwrap();
    } else {
        pipeline.link(src, sink).unwrap();
    }

    let executor = Executor::with_config(ExecutorConfig::default().with_channel_capacity(16));
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();

    wait_until(|| ended.load(Ordering::SeqCst), "the clip to end").await;
    // Long enough for the end to pass every task but the sink.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(handle.dispatch_seek(seek));

    let mut pts = Vec::new();
    let reason = loop {
        match pull.pull_buffer().await {
            Pulled::Buffer(buffer) => pts.push(buffer.metadata().pts.millis()),
            Pulled::Flushing | Pulled::Empty => tokio::task::yield_now().await,
            Pulled::Ended(reason) => break reason,
        }
    };
    tokio::time::timeout(Duration::from_secs(5), handle.wait())
        .await
        .expect("the run winds down once the sink has ended")
        .unwrap();

    let mut done = Vec::new();
    let mut warnings = Vec::new();
    while let Some(message) = bus.poll() {
        match message.kind {
            MessageKind::SeekDone { position, .. } => done.push(position),
            MessageKind::Warning { warning, .. } => warnings.push(warning),
            _ => {}
        }
    }
    Run {
        pts,
        reason,
        done,
        warnings,
    }
}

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

/// The whole clip is already in the link when the seek is asked for: the
/// source has produced its end and its task has said so. The seek still
/// lands — the sink sees the flush and the clip again from where it was
/// sent — and the run ends at the end of *that*.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_seek_that_reaches_a_source_after_its_end_still_lands() {
    let (clip, _ended, seeks) = ShortClip::new(4);
    let run =
        seek_after_the_end(clip, false, SeekEvent::new_time(ClockTime::from_millis(20))).await;
    assert_eq!(
        seeks.load(Ordering::SeqCst),
        1,
        "the seek reached the source"
    );
    assert_eq!(run.done, [Some(20_000_000)], "and was answered");
    assert_eq!(
        run.pts
            .iter()
            .rev()
            .take(2)
            .rev()
            .copied()
            .collect::<Vec<_>>(),
        [20, 30],
        "the stream ends with what the seek asked for again: {:?}",
        run.pts
    );
    assert!(matches!(run.reason, EndReason::Eos), "{:?}", run.reason);
}

/// The same, with a task between them that has passed the end on too: it
/// takes the seek up, and the flush back down, and carries on.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_task_that_has_passed_the_end_on_still_carries_the_seek_and_the_flush() {
    let (clip, _ended, seeks) = ShortClip::new(4);
    let run = seek_after_the_end(
        clip,
        true,
        SeekEvent::new_time(ClockTime::from_millis(10)).with_flags(SeekFlags::FLUSH),
    )
    .await;
    assert_eq!(seeks.load(Ordering::SeqCst), 1);
    assert_eq!(run.done, [Some(10_000_000)]);
    assert_eq!(
        run.pts
            .iter()
            .rev()
            .take(3)
            .rev()
            .copied()
            .collect::<Vec<_>>(),
        [10, 20, 30],
        "{:?}",
        run.pts
    );
    assert!(matches!(run.reason, EndReason::Eos), "{:?}", run.reason);
}

/// A source that takes the seek and declines it: the sink was holding the
/// end for an answer, and this is one — the run ends, and says why.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_declined_seek_ends_the_run_and_says_so() {
    let (clip, _ended, seeks) = ShortClip::new(4);
    let seek = SeekEvent::new_time(ClockTime::ZERO).with_flags(SeekFlags::FLUSH);
    let seqnum = seek.seqnum();
    let run = seek_after_the_end(clip.declining(), true, seek).await;
    assert_eq!(seeks.load(Ordering::SeqCst), 1, "it reached the source");
    assert!(run.done.is_empty());
    assert_eq!(run.pts, [0, 10, 20, 30], "the stream as it was");
    assert!(matches!(run.reason, EndReason::Eos), "{:?}", run.reason);
    assert!(
        run.warnings
            .iter()
            .any(|w| w.contains("cannot seek") && w.contains(&format!("seek {seqnum} "))),
        "{:?}",
        run.warnings
    );
}

/// Without a flush, the end already sent would stand in front of whatever
/// the source sent next: the seek is refused, and the run ends.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_seek_without_flush_cannot_restart_an_ended_stream() {
    let (clip, _ended, seeks) = ShortClip::new(4);
    let seek = SeekEvent::new_time(ClockTime::ZERO).with_flags(SeekFlags::NONE);
    let seqnum = seek.seqnum();
    let run = seek_after_the_end(clip, true, seek).await;
    assert_eq!(seeks.load(Ordering::SeqCst), 0, "the element was not asked");
    assert!(run.done.is_empty());
    assert_eq!(run.pts, [0, 10, 20, 30]);
    assert!(matches!(run.reason, EndReason::Eos), "{:?}", run.reason);
    assert!(
        run.warnings
            .iter()
            .any(|w| w.contains("end of the stream") && w.contains(&format!("seek {seqnum}"))),
        "{:?}",
        run.warnings
    );
}
