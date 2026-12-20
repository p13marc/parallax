//! `PipeWireSink` is the pipeline's clock (#330).
//!
//! Needs a PipeWire daemon and a sink it may play to, named by
//! `PARALLAX_PIPEWIRE_SINK`. Use a null sink, never a speaker:
//!
//! ```text
//! pw-cli create-node adapter '{ factory.name=support.null-audio-sink
//!   node.name=parallax-smoke media.class=Audio/Sink object.linger=true
//!   audio.position=[FL FR] priority.session=1 priority.driver=1 }'
//! PARALLAX_PIPEWIRE_SINK=parallax-smoke cargo test --features pipewire \
//!   --test pipewire_clock_tests -- --ignored
//! pw-cli destroy <id>
//! ```
//!
//! Run them at a coarse quantum too, with `node.force-quantum=8192` added to
//! the null sink's props: a 170 ms graph cycle at 48 kHz, where a clock that
//! counts silence as content, or audio played out after a pause, is several
//! video frames out and shows as late frames (#611).
//!
//! The tests are `#[ignore]`d, so a run without a sink reports them as
//! ignored rather than passed; asked for with `--ignored` and no variable,
//! they fail saying so. The audio is silence, and the sink is told not to
//! fall back to another output.
//!
//! The null sink must not be the default output. WirePlumber sets a stream
//! it has linked to the default to follow the default instead, and destroys
//! one that may not fall back: every test fails with "defined target not
//! found". Where it is the only sink, make a second, at a higher priority,
//! to take the default.
//!
//! CI's `libcamera` job asks for them, against a PipeWire daemon and null
//! sinks of its own (#766), and picks them by name (`$PIPEWIRE_TESTS`,
//! `test(/pipewire|screen_capture/)`): every test here says `pipewire` in
//! its name, or CI never runs it.
//!
//! The video branch is the paced stand-in from `support/sync.rs`, running
//! the same anchor and schedule code `AutoVideoSink` runs, so what it
//! records is what a picture paced against the PipeWire clock would do.

// Only the paced video stand-in is used here; the rest serves `av_sync_tests`.
#[allow(dead_code)]
#[path = "support/sync.rs"]
mod sync;

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::clock::{AudioClock, Clock, ClockTime};
use parallax::element::{AsyncSource, ProduceContext, ProduceResult, Source};
use parallax::elements::{PipeWireSink, VideoTestSrc};
use parallax::error::Result;
use parallax::format::{AudioFormat, MediaFormat, SampleFormat};
use parallax::memory::SharedArena;
use parallax::metadata::Metadata;
use parallax::pipeline::{Executor, ExecutorConfig, LinkPolicy, Pipeline};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use sync::{LogHandle, PacedVideoSink};

/// 10 ms of 48 kHz stereo S16 per audio buffer.
const AUDIO_FRAMES: usize = 480;
const AUDIO_BYTES: usize = AUDIO_FRAMES * 2 * 2;
const AUDIO_NS: u64 = 10_000_000;
/// 30 fps video.
const FPS: u32 = 30;

/// The sink to play to. Only an `--ignored` run gets here, so a missing
/// variable is a mistake in the invocation, not a reason to pass.
fn target() -> String {
    std::env::var("PARALLAX_PIPEWIRE_SINK")
        .ok()
        .filter(|name| !name.is_empty())
        .expect("PARALLAX_PIPEWIRE_SINK must name a sink to play to (a null sink)")
}

fn arena() -> &'static SharedArena {
    static ARENA: OnceLock<SharedArena> = OnceLock::new();
    ARENA.get_or_init(|| SharedArena::new(AUDIO_BYTES, 64).unwrap())
}

/// `seconds` of stereo silence in 10 ms buffers, as fast as the sink takes
/// them: the sink's queue is what paces it.
struct Silence {
    sent: u64,
    total: u64,
}

impl Silence {
    fn lasting(seconds: u64) -> Self {
        Self {
            sent: 0,
            total: seconds * 1_000_000_000 / AUDIO_NS,
        }
    }
}

impl Silence {
    /// The next 10 ms, stamped where it belongs.
    fn next(&mut self) -> ProduceResult {
        if self.sent >= self.total {
            return ProduceResult::Eos;
        }
        arena().reclaim();
        let Some(mut slot) = arena().acquire() else {
            return ProduceResult::WouldBlock;
        };
        slot.data_mut().fill(0);
        let mut metadata = Metadata::default();
        metadata.pts = ClockTime::from_nanos(self.sent * AUDIO_NS);
        metadata.duration = ClockTime::from_nanos(AUDIO_NS);
        metadata.format = Some(MediaFormat::AudioRaw(AudioFormat {
            sample_rate: 48_000,
            channels: 2,
            sample_format: SampleFormat::S16Le,
        }));
        self.sent += 1;
        ProduceResult::OwnBuffer(Buffer::new(
            MemoryHandle::with_len(slot, AUDIO_BYTES),
            metadata,
        ))
    }
}

impl Source for Silence {
    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        Ok(self.next())
    }
}

/// [`Silence`] that stops feeding the sink for `stall` once it has sent
/// `stall_at` of media — an underrun, the timestamps unbroken — and reads the
/// sink's clock as it starts again.
struct Starved {
    silence: Silence,
    stall_at: Duration,
    stall: Duration,
    clock: Arc<AudioClock>,
    reading: Arc<Mutex<Option<ClockTime>>>,
    /// Once only: a `WouldBlock` right after the stall leaves `sent` where it
    /// was, and must not stall again.
    stalled: bool,
}

impl AsyncSource for Starved {
    async fn produce(&mut self, _ctx: &mut ProduceContext<'_>) -> Result<ProduceResult> {
        if !self.stalled && self.silence.sent * AUDIO_NS == self.stall_at.as_nanos() as u64 {
            self.stalled = true;
            tokio::time::sleep(self.stall).await;
            *self.reading.lock().unwrap() = Some(self.clock.now());
        }
        Ok(self.silence.next())
    }
}

/// Silence to the PipeWire sink, `seconds` of 30 fps video to the paced
/// stand-in; returns the pipeline and the video log.
fn av_pipeline(sink: &str, seconds: u64) -> (Pipeline, LogHandle) {
    let mut pipeline = Pipeline::new();
    let audio = pipeline.add_source("silence", Silence::lasting(seconds));
    let speaker = pipeline.add_async_sink(
        "speaker",
        PipeWireSink::audio(Some(sink)).expect("the PipeWire daemon"),
    );
    pipeline.link(audio, speaker).unwrap();

    let video = pipeline.add_source(
        "video",
        VideoTestSrc::new()
            .with_resolution(64, 36)
            .with_framerate(FPS, 1)
            .with_num_frames(seconds * u64::from(FPS)),
    );
    let paced = PacedVideoSink::new();
    let log = paced.log();
    let display = pipeline.add_async_sink("display", paced);
    pipeline.link(video, display).unwrap();
    (pipeline, log)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs PARALLAX_PIPEWIRE_SINK: a PipeWire sink to play to"]
async fn the_picture_is_paced_by_the_pipewire_clock() {
    let sink = target();
    const SECONDS: u64 = 6;
    let (mut pipeline, log) = av_pipeline(&sink, SECONDS);
    let started = Instant::now();
    let handle = Executor::with_config(ExecutorConfig::default())
        .start(&mut pipeline)
        .unwrap();
    assert_eq!(
        pipeline.clock().clock().name(),
        "pipewire-audio-clock",
        "the PipeWire sink's clock is the one selected"
    );
    tokio::time::timeout(Duration::from_secs(SECONDS + 10), handle.wait())
        .await
        .expect("the run ends")
        .expect("the run ends without an error");
    let took = started.elapsed();

    let log = log.lock().unwrap();
    let presented = log.presented.len() as u64;
    eprintln!(
        "presented {presented}, late {}, stalled {}, took {took:?}",
        log.late, log.stalled
    );
    assert_eq!(log.stalled, 0, "the clock never stopped");
    assert!(
        log.late <= 1,
        "frames are on time against the device clock: {} late",
        log.late
    );
    assert!(
        presented >= SECONDS * u64::from(FPS) - 2,
        "every frame shown: {presented}"
    );
    // The picture waited for the device: the run took the media's length,
    // not the moment the decoder could push it all.
    assert!(
        took >= Duration::from_millis(SECONDS * 1000 - 200),
        "the run raced the clock: {took:?}"
    );
    assert!(
        took < Duration::from_millis(SECONDS * 1000 + 1500),
        "the clock dragged: {took:?}"
    );
    // The frames sit on one timeline: the clock reading each was shown at,
    // less where the stream says it belongs, stays put (to within the
    // 40 ms lateness budget the pacer allows).
    let bases: Vec<i128> = log.presented.iter().map(|p| p.implied_base_ns()).collect();
    let (lo, hi) = (bases.iter().min().unwrap(), bases.iter().max().unwrap());
    assert!(
        hi - lo < 45_000_000,
        "the picture drifted against the clock by {} ms",
        (hi - lo) / 1_000_000
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs PARALLAX_PIPEWIRE_SINK: a PipeWire sink to play to"]
async fn a_pause_stops_the_pipewire_clock_and_resume_goes_on() {
    let sink = target();
    const SECONDS: u64 = 4;
    let (mut pipeline, log) = av_pipeline(&sink, SECONDS);
    let started = Instant::now();
    let handle = Executor::with_config(ExecutorConfig::default())
        .start(&mut pipeline)
        .unwrap();
    let clock = pipeline.clock().clock();

    tokio::time::sleep(Duration::from_millis(1500)).await;
    handle.pause();
    tokio::time::sleep(Duration::from_millis(200)).await;
    let frozen = clock.now();
    tokio::time::sleep(Duration::from_millis(1000)).await;
    let still = clock.now();
    handle.resume();

    tokio::time::timeout(Duration::from_secs(SECONDS + 10), handle.wait())
        .await
        .expect("the run ends")
        .expect("the run ends without an error");
    let took = started.elapsed();
    let log = log.lock().unwrap();
    eprintln!(
        "paused at {frozen}, a second later {still}; presented {}, late {}, took {took:?}",
        log.presented.len(),
        log.late
    );
    assert!(
        frozen >= ClockTime::from_millis(1000),
        "the clock ran before the pause: {frozen}"
    );
    assert_eq!(frozen, still, "the clock held still while paused");
    assert!(log.late <= 1, "{} frames late across the pause", log.late);
    assert!(
        took >= Duration::from_millis(SECONDS * 1000 + 1000),
        "the pause did not hold the run up: {took:?}"
    );
    assert!(
        took < Duration::from_millis(SECONDS * 1000 + 2500),
        "the clock dragged after the resume: {took:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs PARALLAX_PIPEWIRE_SINK: a PipeWire sink to play to"]
async fn an_underrun_stops_the_pipewire_clock_instead_of_moving_the_audio_later() {
    let sink = target();
    const SECONDS: u64 = 4;
    const STALL_AT: Duration = Duration::from_secs(2);
    // Longer than what stands between the source and the device — two
    // buffers of link, the sink's 100 ms queue, the graph — so the device
    // really runs dry, for about a quarter of a second; shorter than the
    // half second after which the paced picture stops waiting for a clock.
    const STALL: Duration = Duration::from_millis(400);

    let mut pipeline = Pipeline::new();
    let speaker = PipeWireSink::audio(Some(&sink)).expect("the PipeWire daemon");
    let reading = Arc::new(Mutex::new(None));
    let audio = pipeline.add_async_source(
        "starved",
        Starved {
            silence: Silence::lasting(SECONDS),
            stall_at: STALL_AT,
            stall: STALL,
            clock: speaker.clock(),
            reading: Arc::clone(&reading),
            stalled: false,
        },
    );
    let speaker = pipeline.add_async_sink("speaker", speaker);
    pipeline
        .link_pads_full(audio, "src", speaker, "sink", LinkPolicy::Block, Some(2))
        .unwrap();
    let video = pipeline.add_source(
        "video",
        VideoTestSrc::new()
            .with_resolution(64, 36)
            .with_framerate(FPS, 1)
            .with_num_frames(SECONDS * u64::from(FPS)),
    );
    let paced = PacedVideoSink::new();
    let log = paced.log();
    let display = pipeline.add_async_sink("display", paced);
    pipeline.link(video, display).unwrap();

    let started = Instant::now();
    let handle = Executor::with_config(ExecutorConfig::default())
        .start(&mut pipeline)
        .unwrap();
    tokio::time::timeout(Duration::from_secs(SECONDS + 10), handle.wait())
        .await
        .expect("the run ends")
        .expect("the run ends without an error");
    let took = started.elapsed();

    // The device played the two seconds it had been given and then padding
    // the stream never sent. Counting the padding would have the clock read
    // about 2.25 s here, and every sample after the gap would be heard that
    // much after the picture showing it — for the rest of the run.
    let reading = reading.lock().unwrap().expect("the source stalled");
    let log = log.lock().unwrap();
    eprintln!(
        "clock after the gap {reading}; presented {}, late {}, stalled {}, took {took:?}",
        log.presented.len(),
        log.late,
        log.stalled
    );
    assert!(
        reading >= ClockTime::from_millis(1850),
        "the queued audio was played during the gap: {reading}"
    );
    assert!(
        reading <= ClockTime::from_millis(2050),
        "the clock counted the padding: {reading}"
    );
    // The picture waited with the sound.
    assert!(
        took >= Duration::from_millis(SECONDS * 1000 + 150),
        "the gap did not hold the run up: {took:?}"
    );
    assert!(log.late <= 1, "{} frames late across the gap", log.late);
}

/// A playout delay (#347) holds `PipeWireSink`'s first buffer before it
/// fixes the running-time origin, as it holds `AlsaSink`'s: the picture
/// waits for that origin, so the first frame shows the delay after the start,
/// the run takes the delay longer, and nothing is late.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs PARALLAX_PIPEWIRE_SINK: a PipeWire sink to play to"]
async fn a_playout_delay_holds_the_pipewire_sink_first() {
    let sink = target();
    const SECONDS: u64 = 3;
    const DELAY: Duration = Duration::from_secs(1);
    let (mut pipeline, log) = av_pipeline(&sink, SECONDS);
    let started = Instant::now();
    let handle = Executor::with_config(ExecutorConfig::default().with_playout_delay(DELAY))
        .start(&mut pipeline)
        .unwrap();

    let first_frame = loop {
        if !log.lock().unwrap().presented.is_empty() {
            break started.elapsed();
        }
        assert!(
            started.elapsed() < DELAY * 3,
            "no frame was shown within three delays"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    };
    tokio::time::timeout(Duration::from_secs(SECONDS + 10), handle.wait())
        .await
        .expect("the run ends")
        .expect("the run ends without an error");
    let took = started.elapsed();

    let log = log.lock().unwrap();
    eprintln!(
        "first frame after {first_frame:?}; presented {}, late {}, stalled {}, took {took:?}",
        log.presented.len(),
        log.late,
        log.stalled
    );
    assert!(
        first_frame >= DELAY - Duration::from_millis(50),
        "the picture did not wait for the held origin: {first_frame:?}"
    );
    assert!(log.late <= 1, "{} frames late after the hold", log.late);
    assert!(
        log.presented.len() as u64 >= SECONDS * u64::from(FPS) - 2,
        "every frame shown: {}",
        log.presented.len()
    );
    assert!(
        took >= Duration::from_millis(SECONDS * 1000) + DELAY - Duration::from_millis(200),
        "the run did not hold the delay: {took:?}"
    );
    assert!(
        took < Duration::from_millis(SECONDS * 1000) + DELAY + Duration::from_millis(1500),
        "the clock dragged after the hold: {took:?}"
    );
}
