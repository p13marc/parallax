//! A source that waits inside `produce` — a camera read, a sleep to its frame
//! rate — must have each buffer delivered when it is made, not when the link
//! behind it fills.
//!
//! It used not to. The send wakes the consumer into the sending worker's LIFO
//! slot, which no other worker steals from, and such a source goes straight
//! back into its wait without awaiting anything. So the consumer ran once per
//! link-full: at 30 fps, four frames every 133 ms through a link of four,
//! sixteen every 533 ms through the default — a link's capacity of latency
//! on every frame, and a wall-clock `Throttle` behind it passing one frame
//! per burst.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use parallax::buffer::Buffer;
use parallax::element::{SimpleSink, Snk};
use parallax::elements::VideoTestSrc;
use parallax::elements::flow::Valve;
use parallax::pipeline::{ExecutorConfig, Pipeline};

struct Arrivals(Arc<Mutex<Vec<Instant>>>);

impl SimpleSink for Arrivals {
    fn consume(&mut self, _buffer: &Buffer) -> parallax::error::Result<()> {
        self.0.lock().unwrap().push(Instant::now());
        Ok(())
    }
}

/// The gaps between arrivals at a sink `hops` passthrough elements away from
/// a 30 fps source that sleeps in `produce`.
async fn arrival_gaps(config: ExecutorConfig, hops: usize) -> Vec<Duration> {
    let seen = Arc::new(Mutex::new(Vec::new()));

    let mut pipeline = Pipeline::new();
    let mut last = pipeline.add_source(
        "src",
        VideoTestSrc::new()
            .with_resolution(64, 64)
            .with_framerate(30, 1)
            .with_num_frames(45)
            .live(true),
    );
    for i in 0..hops {
        let hop = pipeline.add_filter(format!("hop{i}"), Valve::new());
        pipeline.link(last, hop).unwrap();
        last = hop;
    }
    let sink = pipeline.add_element("sink", Snk(Arrivals(seen.clone())));
    pipeline.link(last, sink).unwrap();
    pipeline
        .start_with_config(config)
        .unwrap()
        .wait()
        .await
        .unwrap();

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 45);
    seen.windows(2).map(|w| w[1] - w[0]).collect()
}

/// Bursts show in the median: delivered as made, it is a frame period;
/// delivered a link-full at a time, it is zero. A median, not a maximum,
/// because one stall on a busy runner says nothing about the executor.
///
/// The count of arrivals on each other's heels is the second measure. The
/// source sleeps to absolute deadlines, so a stall on the runner is followed
/// by catch-up frames that do arrive together; a quarter leaves room for
/// those and none for a burst, where a link of four delivered at once is
/// three gaps in four at zero. If this ever flakes, widen it — do not
/// `#[ignore]` it.
fn assert_delivered_as_made(gaps: &[Duration], what: &str) {
    let mut sorted = gaps.to_vec();
    sorted.sort();
    let median = sorted[sorted.len() / 2];
    assert!(
        (Duration::from_millis(20)..=Duration::from_millis(50)).contains(&median),
        "{what}: the median gap between arrivals is {median:?}, not a frame period \
         (33 ms) — gaps in ms: {:?}",
        gaps.iter().map(Duration::as_millis).collect::<Vec<_>>()
    );
    let together = gaps
        .iter()
        .filter(|gap| **gap < Duration::from_millis(5))
        .count();
    assert!(
        together <= gaps.len() / 4,
        "{what}: {together} of {} buffers arrived with the one before",
        gaps.len()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sleeping_source_is_delivered_frame_by_frame() {
    for hops in [0, 2] {
        let gaps = arrival_gaps(ExecutorConfig::live_video(), hops).await;
        assert_delivered_as_made(&gaps, &format!("link capacity 4, {hops} hops"));

        let gaps = arrival_gaps(ExecutorConfig::default(), hops).await;
        assert_delivered_as_made(&gaps, &format!("default links, {hops} hops"));
    }
}

/// `is-live` is how a pipeline string asks for that pacing: a stand-in camera
/// for a live sink, instead of every frame at once.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn is_live_paces_a_parsed_test_source() {
    async fn run(source: &str) -> Duration {
        let started = Instant::now();
        Pipeline::parse(&format!(
            "{source} num-buffers=11 framerate=50 width=32 height=32 ! nullsink"
        ))
        .unwrap()
        .run()
        .await
        .unwrap();
        started.elapsed()
    }

    // Eleven frames at 50 fps are ten intervals: a fifth of a second.
    let live = run("videotestsrc is-live=true").await;
    assert!(live >= Duration::from_millis(180), "{live:?}");
    let flat_out = run("videotestsrc").await;
    assert!(flat_out < live / 2, "{flat_out:?} against {live:?}");
}
