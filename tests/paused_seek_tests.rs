//! A flushing seek while paused shows its picture (#950).
//!
//! A paused film whose viewer steps a frame, or clicks the seek bar, used to
//! move its position and keep the old picture until the resume: the source
//! made nothing while paused, and the sink kept what did reach it. Now each
//! raw-video sink takes one picture for each flush that reaches it while
//! paused, the source makes just enough for that, and everything holds
//! again: the clock stands still, no sound is played, and the resume loses
//! nothing and repeats nothing.
//!
//! The host is a task that does what a redraw loop does, and the sound card
//! is `support/sync.rs`'s [`ClockAudioSink`].

#[allow(dead_code)]
#[path = "support/sync.rs"]
mod sync;

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::clock::{Clock, ClockTime};
use parallax::element::{
    AsyncSink, AsyncTransform, ConsumeContext, Demuxer, DemuxerProduce, Output, PadAddedCallback,
    PadId, ProduceContext, ProduceResult, RoutedOutput, Source, Transform,
};
use parallax::elements::AppVideoSink;
use parallax::error::{Error, Result};
use parallax::event::{Event, EventResult, SeekEvent, SeekFlags, SeekType};
use parallax::format::{
    AudioFormat, Caps, ElementMediaCaps, Framerate, MediaFormat, PixelFormat, SampleFormat,
    VideoCodec, VideoFormat,
};
use parallax::memory::SharedArena;
use parallax::metadata::Metadata;
use parallax::pipeline::bus::{Bus, MessageKind};
use parallax::pipeline::probe::{PadRef, ProbeData, ProbeReturn, ProbeType};
use parallax::pipeline::{
    EndReason, Executor, ExecutorConfig, LinkPolicy, NodeId, Pipeline, PipelineHandle,
};
use parallax::video::FrameMailbox;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use sync::{ClockAudioSink, LogHandle, PacedVideoSink, SlowRestart};

/// 25 fps.
const FRAME: u64 = 40;
/// A keyframe every ten pictures, 400 ms.
const GOP: u64 = 10;

const PICTURE: VideoFormat = VideoFormat::new(16, 16, PixelFormat::Rgba, Framerate::FPS_25);

/// Nothing here may take longer than this, on however slow a machine.
const LONG: Duration = Duration::from_secs(20);

fn ms(at: u64) -> ClockTime {
    ClockTime::from_millis(at)
}

async fn until(mut cond: impl FnMut() -> bool, what: &str) {
    let deadline = std::time::Instant::now() + LONG;
    while !cond() {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for {what}"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

/// Raw pictures at 25 fps, stamped from zero, from a "container" that seeks
/// to the keyframe before the target and sends what follows it as it is: no
/// decoder in front of the sink drops the lead-in of an ACCURATE seek.
struct Film {
    arena: SharedArena,
    next: u64,
    pictures: u64,
    seekable: bool,
    /// Says it can seek, and answers no seek.
    refuses: bool,
    refusals: Arc<AtomicU64>,
    made: Arc<AtomicU64>,
}

impl Film {
    fn new(pictures: u64) -> Self {
        Self {
            arena: SharedArena::new(16 * 16 * 4, 200).unwrap(),
            next: 0,
            pictures,
            seekable: true,
            refuses: false,
            refusals: Arc::default(),
            made: Arc::default(),
        }
    }

    fn refusing(mut self) -> Self {
        self.refuses = true;
        self
    }

    fn unseekable(mut self) -> Self {
        self.seekable = false;
        self
    }
}

fn picture(arena: &SharedArena, pts: ClockTime) -> Option<Buffer> {
    arena.reclaim();
    let slot = arena.acquire()?;
    let mut meta = Metadata::new();
    meta.pts = pts;
    meta.format = Some(MediaFormat::VideoRaw(PICTURE));
    Some(Buffer::new(MemoryHandle::with_len(slot, 16 * 16 * 4), meta))
}

impl Source for Film {
    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        if self.next >= self.pictures {
            return Ok(ProduceResult::Eos);
        }
        let Some(buffer) = picture(&self.arena, ms(self.next * FRAME)) else {
            return Ok(ProduceResult::WouldBlock);
        };
        self.next += 1;
        self.made.fetch_add(1, Ordering::Relaxed);
        Ok(ProduceResult::OwnBuffer(buffer))
    }

    fn output_media_caps(&self) -> ElementMediaCaps {
        Caps::new(MediaFormat::VideoRaw(PICTURE)).into()
    }

    fn is_seekable(&self) -> bool {
        self.seekable
    }

    fn handle_upstream_event(&mut self, event: &Event) -> EventResult {
        if !self.seekable || self.refuses {
            self.refusals.fetch_add(1, Ordering::Relaxed);
            return EventResult::NotHandled;
        }
        let Some(target) = target_ms(event) else {
            return EventResult::NotHandled;
        };
        let picture = target / FRAME;
        self.next = picture - picture % GOP;
        EventResult::handled_at((self.next * FRAME * 1_000_000) as i64)
    }
}

fn target_ms(event: &Event) -> Option<u64> {
    match event {
        Event::Seek(seek) if seek.start.seek_type == SeekType::Set => {
            Some(seek.start.position.max(0) as u64 / 1_000_000)
        }
        _ => None,
    }
}

const RATE: u32 = 48_000;
/// 10 ms of sound to a buffer, stamped 5 ms off the pictures, so that one of
/// them straddles every picture's time as a real packet does.
const SOUND: u64 = 10;
const SOUND_BYTES: usize = 480 * 2 * 2;

const VIDEO: PadId = PadId(0);
const OTHER: PadId = PadId(1);

/// What the second pad of an [`AvFilm`] carries.
#[derive(Clone, Copy, PartialEq)]
enum Second {
    Sound,
    /// The pictures again, as packets: one per picture, with its stamp.
    Packets,
}

/// Pictures and a second stream from one task, interleaved by timestamp, as
/// a container demuxer sends them.
struct AvFilm {
    arena: SharedArena,
    sound: SharedArena,
    second: Second,
    gop: u64,
    /// The next picture and how many there are.
    picture: u64,
    pictures: u64,
    /// The same, for the second pad.
    other: u64,
    others: u64,
    made: Arc<AtomicU64>,
    outputs: Vec<(PadId, Caps)>,
}

impl AvFilm {
    fn new(pictures: u64) -> Self {
        Self::with_second(pictures, Second::Sound)
    }

    fn with_second(pictures: u64, second: Second) -> Self {
        let other = match second {
            Second::Sound => MediaFormat::AudioRaw(AudioFormat::new(RATE, 2, SampleFormat::S16Le)),
            Second::Packets => MediaFormat::Video(VideoCodec::H264),
        };
        Self {
            arena: SharedArena::new(16 * 16 * 4, 200).unwrap(),
            sound: SharedArena::new(SOUND_BYTES, 1_500).unwrap(),
            second,
            gop: GOP,
            picture: 0,
            pictures,
            other: 0,
            others: match second {
                Second::Sound => pictures * FRAME / SOUND,
                Second::Packets => pictures,
            },
            made: Arc::default(),
            outputs: vec![
                (VIDEO, Caps::new(MediaFormat::VideoRaw(PICTURE))),
                (OTHER, Caps::new(other)),
            ],
        }
    }

    fn other_at(&self, index: u64) -> u64 {
        match self.second {
            Second::Sound => index * SOUND + SOUND / 2,
            Second::Packets => index * FRAME,
        }
    }

    fn make_other(&self) -> Option<Buffer> {
        self.sound.reclaim();
        let slot = self.sound.acquire()?;
        let mut meta = Metadata::new();
        meta.pts = ms(self.other_at(self.other));
        meta.format = self.outputs[1].1.formats().first().cloned();
        Some(Buffer::new(MemoryHandle::with_len(slot, SOUND_BYTES), meta))
    }
}

impl Demuxer for AvFilm {
    fn demux(&mut self, _buffer: Buffer) -> Result<RoutedOutput> {
        unreachable!("driven through produce()")
    }

    fn produce(&mut self) -> Result<DemuxerProduce> {
        let picture_left = self.picture < self.pictures;
        let other_left = self.other < self.others;
        if !picture_left && !other_left {
            return Ok(DemuxerProduce::Eos);
        }
        let other_first = self.other_at(self.other) <= self.picture * FRAME;
        let (pad, buffer) = if other_left && (other_first || !picture_left) {
            (OTHER, self.make_other())
        } else {
            (VIDEO, picture(&self.arena, ms(self.picture * FRAME)))
        };
        let Some(buffer) = buffer else {
            return Ok(DemuxerProduce::WouldBlock);
        };
        if pad == VIDEO {
            self.picture += 1;
        } else {
            self.other += 1;
        }
        self.made.fetch_add(1, Ordering::Relaxed);
        Ok(DemuxerProduce::Routed(RoutedOutput::single(pad, buffer)))
    }

    fn outputs(&self) -> &[(PadId, Caps)] {
        &self.outputs
    }

    fn on_pad_added(&mut self, _callback: PadAddedCallback) {}

    fn pad_name(&self, pad: PadId) -> String {
        if pad == VIDEO { "video" } else { "other" }.into()
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn handle_upstream_event(&mut self, event: &Event) -> EventResult {
        let Some(target) = target_ms(event) else {
            return EventResult::NotHandled;
        };
        let picture = target / FRAME;
        self.picture = picture - picture % self.gop;
        let at = self.picture * FRAME;
        self.other = match self.second {
            // The packet the keyframe's time falls in, which starts before it.
            Second::Sound => (at / SOUND).saturating_sub(1),
            Second::Packets => self.picture,
        };
        EventResult::handled_at((at * 1_000_000) as i64)
    }
}

/// An [`AppVideoSink`] that keeps a log of what it was given and told.
struct Logging {
    inner: AppVideoSink,
    log: Arc<Mutex<Vec<String>>>,
}

impl Logging {
    fn new(inner: AppVideoSink) -> (Self, Arc<Mutex<Vec<String>>>) {
        let log: Arc<Mutex<Vec<String>>> = Arc::default();
        let sink = Self {
            inner,
            log: Arc::clone(&log),
        };
        (sink, log)
    }
}

impl AsyncSink for Logging {
    async fn consume(&mut self, ctx: &ConsumeContext<'_>) -> Result<()> {
        let pts = ctx.metadata().pts.nanos() / 1_000_000;
        self.log.lock().unwrap().push(pts.to_string());
        self.inner.consume(ctx).await
    }

    fn input_media_caps(&self) -> ElementMediaCaps {
        self.inner.input_media_caps()
    }

    fn retained_buffers(&self) -> usize {
        self.inner.retained_buffers()
    }

    fn handle_upstream_event(&mut self, event: &Event) -> EventResult {
        self.inner.handle_upstream_event(event)
    }

    fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
        match &event {
            Event::Pause => self.log.lock().unwrap().push("pause".into()),
            Event::Resume => self.log.lock().unwrap().push("resume".into()),
            Event::FlushStop(_) => self.log.lock().unwrap().push("flush".into()),
            _ => {}
        }
        self.inner.handle_downstream_event(event)
    }

    async fn finish(&mut self, reason: EndReason) -> Result<()> {
        self.inner.finish(reason).await
    }
}

/// An ACCURATE flushing seek: what the player sends for a step.
fn step_to(at: u64) -> SeekEvent {
    let mut seek = SeekEvent::new_time(ms(at));
    seek.flags = SeekFlags::FLUSH | SeekFlags::ACCURATE;
    seek
}

/// What a host took from its mailbox.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Shown {
    /// In milliseconds.
    pts: u64,
    /// Whether the clock was held when it was taken.
    paused: bool,
    /// The clock reading that means running time zero, going by this
    /// picture, in nanoseconds.
    origin: i128,
}

type Screen = Arc<Mutex<Vec<Shown>>>;

fn pts_of(shown: &[Shown]) -> Vec<u64> {
    shown.iter().map(|s| s.pts).collect()
}

/// A redraw loop at 200 Hz or so, for as long as the test runs: a window
/// goes on after the last picture, and a seek can bring more.
fn host(mailbox: Arc<FrameMailbox>) -> Screen {
    let screen = Screen::default();
    let into = Arc::clone(&screen);
    tokio::spawn(async move {
        loop {
            if let Some(clock) = mailbox.clock() {
                while let Some(paced) = mailbox.take_due(clock.now(), Duration::from_millis(40)) {
                    into.lock().unwrap().push(Shown {
                        pts: paced.frame.data.metadata().pts.nanos() / 1_000_000,
                        paused: clock.is_paused(),
                        origin: clock.clock_time().nanos() as i128 - paced.target.nanos() as i128,
                    });
                }
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    });
    screen
}

fn on(screen: &Screen) -> Vec<Shown> {
    screen.lock().unwrap().clone()
}

fn landed(bus: &mut Bus) -> usize {
    std::iter::from_fn(|| bus.poll())
        .filter(|m| matches!(m.kind, MessageKind::SeekDone { .. }))
        .count()
}

/// Seek while paused and wait for the picture; returns what was shown. The
/// caller says what it should have been.
async fn paused_seek(handle: &PipelineHandle, screen: &Screen, seek: SeekEvent) -> Vec<Shown> {
    assert!(handle.is_paused());
    let before = on(screen).len();
    assert!(handle.seek(seek).await, "the seek was dispatched");
    until(|| on(screen).len() > before, "a picture while paused").await;
    // Long enough for a second one, were there to be one.
    tokio::time::sleep(Duration::from_millis(100)).await;
    on(screen)[before..].to_vec()
}

/// Pause, and wait until what the sink had in hand is dealt with.
async fn pause(handle: &PipelineHandle) {
    handle.pause();
    tokio::time::sleep(Duration::from_millis(100)).await;
}

/// The seek must land at all: a sink waiting for its host to make room in a
/// full mailbox used to wait for as long as the clock stood still, with no
/// look at the seek behind it. A host that takes nothing keeps it there.
#[tokio::test(flavor = "multi_thread")]
async fn a_seek_reaches_a_sink_that_waits_for_its_host_while_paused() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("film", Film::new(500));
    let sink = AppVideoSink::new()
        .with_sync(true)
        .with_shed_after(Duration::from_secs(60));
    let mailbox = sink.mailbox();
    let display = pipeline.add_async_sink("display", sink);
    pipeline.link(src, display).unwrap();

    let mut handle = Executor::new().start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();
    until(
        || mailbox.stats().queued == mailbox.capacity(),
        "the mailbox to fill",
    )
    .await;
    // The sink has the next picture in hand by now, and no room for it.
    tokio::time::sleep(Duration::from_millis(50)).await;
    pause(&handle).await;

    assert!(handle.seek_time(ms(8_000)).await);
    let mut done = 0;
    until(
        || {
            done += landed(&mut bus);
            done == 1
        },
        "the seek to land while paused",
    )
    .await;
    until(
        || {
            mailbox.stats().dropped_stale as usize > mailbox.capacity()
                && mailbox.stats().queued == 1
        },
        "the mailbox to be emptied, and to hold the seek's picture",
    )
    .await;
    let held = mailbox
        .take_due(mailbox.clock().unwrap().now(), Duration::from_millis(40))
        .expect("the seek's picture is due at once");
    assert_eq!(held.frame.data.metadata().pts, ms(8_000));
    assert!(handle.is_paused());
    handle.abort_and_wait().await;
}

/// One picture, and everything holds again.
#[tokio::test(flavor = "multi_thread")]
async fn a_paused_seek_shows_one_picture() {
    let film = Film::new(500);
    let made = Arc::clone(&film.made);
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("film", film);
    let sink = AppVideoSink::new().with_sync(true);
    let mailbox = sink.mailbox();
    let display = pipeline.add_async_sink("display", sink);
    pipeline.link(src, display).unwrap();

    let handle = Executor::new().start(&mut pipeline).unwrap();
    let screen = host(Arc::clone(&mailbox));
    until(|| on(&screen).len() >= 3, "playback").await;
    pause(&handle).await;

    let clock = mailbox.clock().unwrap();
    let (at, presented) = (clock.clock_time(), mailbox.stats().presented);
    let shown = paused_seek(&handle, &screen, SeekEvent::new_time(ms(8_000))).await;
    assert_eq!(pts_of(&shown), [8_000]);
    assert_eq!(handle.position(), ms(8_000), "position is what is shown");

    let count = made.load(Ordering::Relaxed);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(mailbox.stats().presented, presented + 1, "just the one");
    assert_eq!(clock.clock_time(), at, "the clock never moved");
    assert_eq!(
        made.load(Ordering::Relaxed),
        count,
        "the source stopped once the picture was taken"
    );
    assert!(handle.is_paused());
    handle.abort_and_wait().await;
}

/// An ACCURATE seek lands on the keyframe and asks for a picture after it.
/// With no decoder in between, the sink is what tells the two apart.
#[tokio::test(flavor = "multi_thread")]
async fn an_accurate_paused_seek_shows_the_picture_asked_for() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("film", Film::new(500));
    let sink = AppVideoSink::new().with_sync(true);
    let mailbox = sink.mailbox();
    let display = pipeline.add_async_sink("display", sink);
    pipeline.link(src, display).unwrap();

    let handle = Executor::new().start(&mut pipeline).unwrap();
    let screen = host(Arc::clone(&mailbox));
    until(|| on(&screen).len() >= 3, "playback").await;
    pause(&handle).await;

    // 8 280 ms is the seventh picture after the keyframe at 8 000.
    let shown = paused_seek(&handle, &screen, step_to(8_280)).await;
    assert_eq!(pts_of(&shown), [8_280]);
    assert_eq!(handle.position(), ms(8_280));
    handle.abort_and_wait().await;
}

/// What the resume brings follows what was shown while paused, nothing lost
/// and nothing twice, and the element hears of one pause and one resume
/// however many pictures it was given in between.
#[tokio::test(flavor = "multi_thread")]
async fn a_resume_after_paused_seeks_goes_on_from_the_picture_shown() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("film", Film::new(500));
    let sink = AppVideoSink::new().with_sync(true);
    let mailbox = sink.mailbox();
    let (sink, log) = Logging::new(sink);
    let display = pipeline.add_async_sink("display", sink);
    pipeline.link(src, display).unwrap();

    let handle = Executor::new().start(&mut pipeline).unwrap();
    let screen = host(Arc::clone(&mailbox));
    until(|| on(&screen).len() >= 3, "playback").await;
    pause(&handle).await;
    for at in [4_000, 2_000, 8_040] {
        let shown = paused_seek(&handle, &screen, step_to(at)).await;
        assert_eq!(pts_of(&shown), [at]);
    }
    handle.resume();
    let entries = || log.lock().unwrap().clone();
    let resumed = || {
        let log = entries();
        let at = log.iter().position(|e| e == "resume")?;
        Some(log[at + 1..].to_vec())
    };
    until(
        || resumed().is_some_and(|after| after.len() >= 10),
        "playback after the resume",
    )
    .await;
    handle.pause();
    let log = entries();
    let paused_at = log.iter().position(|e| e == "pause").unwrap();
    assert_eq!(
        log[paused_at..paused_at + 8],
        [
            "pause", "flush", "4000", "flush", "2000", "flush", "8040", "resume"
        ]
    );
    let expected: Vec<String> = (1..=10).map(|n| (8_040 + n * FRAME).to_string()).collect();
    assert_eq!(resumed().unwrap()[..10], expected);
    handle.abort_and_wait().await;
}

/// `.` and `,`, again and again, each with its own picture; and of two seeks
/// sent back to back, the last one's picture is the one that stays.
#[tokio::test(flavor = "multi_thread")]
async fn a_paused_film_can_be_stepped_through_both_ways() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("film", Film::new(500));
    let sink = AppVideoSink::new().with_sync(true);
    let mailbox = sink.mailbox();
    let display = pipeline.add_async_sink("display", sink);
    pipeline.link(src, display).unwrap();

    let handle = Executor::new().start(&mut pipeline).unwrap();
    let screen = host(Arc::clone(&mailbox));
    until(|| on(&screen).len() >= 3, "playback").await;
    pause(&handle).await;
    let forward = (0..10).map(|n| 4_000 + n * FRAME);
    let back = (0..10).rev().map(|n| 4_000 + n * FRAME);
    for at in forward.chain(back) {
        let shown = paused_seek(&handle, &screen, step_to(at)).await;
        assert_eq!(pts_of(&shown), [at]);
        assert!(shown[0].paused);
    }

    assert!(handle.seek(step_to(12_000)).await);
    let shown = paused_seek(&handle, &screen, step_to(1_360)).await;
    assert_eq!(pts_of(&shown).last(), Some(&1_360));
    assert_eq!(handle.position(), ms(1_360));
    handle.abort_and_wait().await;
}

/// An [`AvFilm`] into the two stand-in sinks and an [`AppVideoSink`], as a
/// player links them, with links of `depth`.
struct AvGraph {
    pipeline: Pipeline,
    made: Arc<AtomicU64>,
    audio: LogHandle,
    paced: LogHandle,
    mailbox: Arc<FrameMailbox>,
    screen: Screen,
}

fn av_graph(film: AvFilm, depth: usize) -> AvGraph {
    let made = Arc::clone(&film.made);
    let mut pipeline = Pipeline::new();
    let demux = pipeline.add_demuxer("demux", film);
    let audio = ClockAudioSink::new(RATE, 2, 2);
    let audio_log = audio.log();
    let paced = PacedVideoSink::new();
    let paced_log = paced.log();
    let app = AppVideoSink::new().with_sync(true);
    let mailbox = app.mailbox();
    let decode =
        pipeline.add_async_transform("decode", SlowRestart::new(Duration::from_millis(30)));
    let speaker = pipeline.add_async_sink("speaker", audio);
    let display = pipeline.add_async_sink("display", paced);
    let window = pipeline.add_async_sink("window", app);
    let mut link = |from: NodeId, pad: &str, to: NodeId| {
        pipeline
            .link_pads_full(from, pad, to, "sink", LinkPolicy::Block, Some(depth))
            .unwrap();
    };
    link(demux, "video", decode);
    link(demux, "other", speaker);
    link(decode, "src", display);
    link(decode, "src", window);
    let screen = host(Arc::clone(&mailbox));
    AvGraph {
        pipeline,
        made,
        audio: audio_log,
        paced: paced_log,
        mailbox,
        screen,
    }
}

impl AvGraph {
    /// When each buffer of sound played began, in milliseconds.
    fn heard(&self) -> Vec<u64> {
        let log = self.audio.lock().unwrap();
        log.presented
            .iter()
            .map(|p| p.pts.nanos() / 1_000_000)
            .collect()
    }

    /// What the stand-in for a window put up.
    fn seen(&self) -> Vec<u64> {
        let log = self.paced.lock().unwrap();
        log.presented
            .iter()
            .map(|p| p.pts.nanos() / 1_000_000)
            .collect()
    }

    /// Seek while paused: one picture in each sink, and silence.
    async fn step(&self, handle: &PipelineHandle, at: u64) {
        let (heard, seen) = (self.heard().len(), self.seen().len());
        let clock = self.mailbox.clock().unwrap();
        let clock_at = clock.clock_time();
        let shown = paused_seek(handle, &self.screen, step_to(at)).await;
        assert_eq!(pts_of(&shown), [at]);
        until(|| self.seen().len() > seen, "the paced sink's picture").await;
        assert_eq!(self.seen()[seen..], [at]);
        assert_eq!(self.heard().len(), heard, "no sound while paused");
        assert_eq!(clock.clock_time(), clock_at, "the clock stood still");
        assert_eq!(handle.position(), ms(at));
        assert!(handle.is_paused());
    }

    /// Resume, and check that the sound goes on from `at`, every sample of
    /// it once, and the pictures with it.
    async fn resume_from(&self, handle: &PipelineHandle, at: u64) {
        let heard = self.heard().len();
        handle.resume();
        until(|| self.heard().len() >= heard + 40, "sound").await;
        let expected: Vec<u64> = std::iter::once(at)
            .chain((0..39).map(|n| at + SOUND / 2 + n * SOUND))
            .collect();
        assert_eq!(self.heard()[heard..heard + 40], expected);
        // Origins of what was shown last, against the sound's.
        let origin = {
            let log = self.audio.lock().unwrap();
            log.presented.last().unwrap().implied_base_ns()
        };
        until(
            || {
                let paced = self.paced.lock().unwrap();
                let shown = on(&self.screen);
                let last = [
                    paced.presented.last().unwrap().implied_base_ns(),
                    shown.last().unwrap().origin,
                ];
                last.iter().all(|o| (o - origin).abs() < 25_000_000)
            },
            "the pictures to be on the sound's timeline",
        )
        .await;
    }
}

/// With sound: a picture while paused in both kinds of video sink, not one
/// sample heard, and the resume plays the sound from the seek's place whole.
#[tokio::test(flavor = "multi_thread")]
async fn a_paused_seek_with_sound_plays_none_of_it_and_loses_none() {
    let mut graph = av_graph(AvFilm::new(500), 96);
    let handle = Executor::new().start(&mut graph.pipeline).unwrap();
    until(|| on(&graph.screen).len() >= 3, "playback").await;
    pause(&handle).await;
    graph.step(&handle, 8_280).await;
    graph.step(&handle, 8_320).await;
    graph.step(&handle, 4_120).await;
    graph.resume_from(&handle, 4_120).await;
    // And again, from playback that began at a seek.
    pause(&handle).await;
    graph.step(&handle, 12_000).await;
    graph.resume_from(&handle, 12_000).await;
    handle.abort_and_wait().await;
}

/// The way from the keyframe to the target is many times what the links
/// hold, in sound as in pictures. A held sound sink that kept the first of
/// it would stop the demuxer before the picture was made.
#[tokio::test(flavor = "multi_thread")]
async fn a_long_lead_in_fits_through_short_links() {
    let mut film = AvFilm::new(1_000);
    film.gop = 400;
    let mut graph = av_graph(film, 4);
    let handle = Executor::new().start(&mut graph.pipeline).unwrap();
    until(|| on(&graph.screen).len() >= 3, "playback").await;
    pause(&handle).await;
    let target = (400 + 300) * FRAME;
    graph.step(&handle, target).await;
    let made = graph.made.load(Ordering::Relaxed);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(graph.made.load(Ordering::Relaxed), made);
    graph.resume_from(&handle, target).await;
    handle.abort_and_wait().await;
}

/// Past the end there is no picture: the run neither ends in front of its
/// viewer nor plays on. A seek back finds everything still there, and the
/// resume ends a run that is at its end.
#[tokio::test(flavor = "multi_thread")]
async fn a_paused_seek_past_the_end_waits_for_the_resume() {
    let mut graph = av_graph(AvFilm::new(250), 96);
    let handle = Executor::new().start(&mut graph.pipeline).unwrap();
    until(|| on(&graph.screen).len() >= 3, "playback").await;
    pause(&handle).await;

    let shown = on(&graph.screen).len();
    assert!(handle.seek(step_to(60_000)).await);
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(handle.is_paused());
    assert_eq!(handle.end_reason(), None);
    assert_eq!(on(&graph.screen).len(), shown, "there is nothing to show");

    graph.step(&handle, 2_040).await;
    graph.resume_from(&handle, 2_040).await;

    pause(&handle).await;
    assert!(handle.seek(step_to(60_000)).await);
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(handle.end_reason(), None);
    handle.resume();
    let ended = tokio::time::timeout(LONG, handle.ended()).await;
    assert_eq!(ended.expect("the run ends"), EndReason::Eos);
    handle.wait().await.unwrap();
}

/// A decoder with a picture of delay: the last one comes out only of its
/// `flush`, and a seek drops it.
struct OneBehind(Option<Buffer>);

impl Transform for OneBehind {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        Ok(self.0.replace(buffer).into())
    }

    fn flush(&mut self) -> Result<Output> {
        Ok(self.0.take().into())
    }

    fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
        if matches!(event, Event::FlushStart) {
            self.0 = None;
        }
        Some(event)
    }
}

/// A step to the last picture shows it, although only the end of the stream
/// brings it out of the decoder, and that end does not close the film.
#[tokio::test(flavor = "multi_thread")]
async fn a_step_to_the_last_picture_shows_it_and_does_not_end_the_run() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("film", Film::new(100));
    let decode = pipeline.add_transform("decode", OneBehind(None));
    let sink = PacedVideoSink::new();
    let log = sink.log();
    let app = AppVideoSink::new().with_sync(true);
    let mailbox = app.mailbox();
    let display = pipeline.add_async_sink("display", app);
    let second = pipeline.add_async_sink("second", sink);
    pipeline.link(src, decode).unwrap();
    pipeline.link(decode, display).unwrap();
    pipeline.link(decode, second).unwrap();

    let handle = Executor::new().start(&mut pipeline).unwrap();
    let screen = host(mailbox);
    until(|| on(&screen).len() >= 3, "playback").await;
    pause(&handle).await;
    // Forward to it, back from it, and to it again.
    for at in [3_920, 3_960, 3_920, 3_960] {
        let shown = paused_seek(&handle, &screen, step_to(at)).await;
        assert_eq!(pts_of(&shown), [at]);
        assert_eq!(handle.end_reason(), None);
    }
    assert!(handle.is_paused());
    handle.resume();
    let ended = tokio::time::timeout(LONG, handle.ended()).await;
    assert_eq!(ended.expect("the run ends"), EndReason::Eos);
    let last = log.lock().unwrap().presented.last().unwrap().pts;
    assert_eq!(last, ms(3_960));
}

/// A film whose sound stops short of the picture asked for: the sound's end
/// is not the sound sink's, and a seek back has sound again.
#[tokio::test(flavor = "multi_thread")]
async fn a_paused_seek_past_the_end_of_the_sound_keeps_the_sound_sink() {
    let mut film = AvFilm::new(500);
    film.others = 300;
    let mut graph = av_graph(film, 96);
    let handle = Executor::new().start(&mut graph.pipeline).unwrap();
    until(|| on(&graph.screen).len() >= 3, "playback").await;
    pause(&handle).await;
    graph.step(&handle, 8_000).await;
    graph.step(&handle, 1_000).await;
    graph.resume_from(&handle, 1_000).await;
    handle.abort_and_wait().await;
}

/// Paused in the last pictures of a film with sound. The window's sink has
/// the end of its stream by then, with pictures still queued in front of the
/// viewer, and the sound has a while to go. A step back finds the sink all
/// the same, and so does a seek while the rest of the sound plays.
#[tokio::test(flavor = "multi_thread")]
async fn the_last_pictures_of_a_film_with_sound_can_be_stepped_back_from() {
    for ahead in [0, 3] {
        let mut film = AvFilm::new(100);
        film.others += 50;
        let mut graph = av_graph(film, 96);
        let handle = Executor::new().start(&mut graph.pipeline).unwrap();
        until(|| on(&graph.screen).len() >= 3, "playback").await;
        assert!(handle.seek(step_to(3_600)).await);
        let on_screen = (99 - ahead) * FRAME;
        until(
            || on(&graph.screen).last().unwrap().pts == on_screen,
            "the last pictures",
        )
        .await;
        if ahead == 0 {
            // The sink has had its end. With pictures still ahead the pause
            // may come first, and it is held.
            until(|| graph.mailbox.end_reason().is_some(), "the end").await;
        }
        pause(&handle).await;
        assert_eq!(handle.end_reason(), None);
        graph.step(&handle, 2_040).await;
        graph.step(&handle, 2_000).await;
        graph.resume_from(&handle, 2_000).await;

        // And without a pause, in what the sound has left.
        assert!(handle.seek(step_to(3_600)).await);
        until(
            || graph.mailbox.end_reason() == Some(EndReason::Eos),
            "the end of the pictures",
        )
        .await;
        let (before, seen) = (on(&graph.screen).len(), graph.seen().len());
        assert!(handle.seek(step_to(1_000)).await);
        until(
            || on(&graph.screen).len() >= before + 5 && graph.seen().len() >= seen + 5,
            "pictures after a seek back",
        )
        .await;
        assert_eq!(on(&graph.screen)[before].pts, 1_000);
        assert_eq!(graph.mailbox.end_reason(), None);

        // The run ends when both have, and not before.
        assert!(handle.seek(step_to(3_600)).await);
        let ended = tokio::time::timeout(LONG, handle.ended()).await;
        assert_eq!(ended.expect("the run ends"), EndReason::Eos);
        assert_eq!(graph.heard().last(), Some(&(4_500 - SOUND / 2)));
        handle.wait().await.unwrap();
    }
}

/// A stream whose end comes through when the test says so, as a decoder's
/// takes a moment to.
struct LateEnd(Arc<tokio::sync::Semaphore>);

impl AsyncTransform for LateEnd {
    async fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        Ok(Output::single(buffer))
    }

    async fn flush(&mut self) -> Result<Output> {
        let _released = self.0.acquire().await;
        Ok(Output::None)
    }
}

/// A seek past the end, and a pause between the window's end and the
/// speaker's. The speaker keeps its end for the resume, so it is not at its
/// end, and the window stays for the seek back.
#[tokio::test(flavor = "multi_thread")]
async fn a_pause_between_the_ends_keeps_the_window() {
    let mut pipeline = Pipeline::new();
    let demux = pipeline.add_demuxer("demux", AvFilm::new(500));
    let app = AppVideoSink::new().with_sync(true);
    let mailbox = app.mailbox();
    let window = pipeline.add_async_sink("window", app);
    let release = Arc::new(tokio::sync::Semaphore::new(0));
    let late = pipeline.add_async_transform("late", LateEnd(Arc::clone(&release)));
    let speaker = pipeline.add_async_sink("speaker", ClockAudioSink::new(RATE, 2, 2));
    pipeline.link_pads(demux, "video", window, "sink").unwrap();
    pipeline.link_pads(demux, "other", late, "sink").unwrap();
    pipeline.link(late, speaker).unwrap();
    let handle = Executor::new().start(&mut pipeline).unwrap();
    let screen = host(Arc::clone(&mailbox));
    until(|| on(&screen).len() >= 3, "playback").await;

    let before = mailbox.generation();
    assert!(handle.seek(step_to(60_000)).await);
    until(|| mailbox.generation() > before, "the window's flush").await;
    until(|| mailbox.end_reason().is_some(), "the window's end").await;
    pause(&handle).await;
    release.add_permits(1);
    tokio::time::sleep(Duration::from_millis(300)).await;
    let shown = paused_seek(&handle, &screen, step_to(2_000)).await;
    assert_eq!(pts_of(&shown), [2_000]);
    handle.resume();
    until(|| on(&screen).last().unwrap().pts > 2_200, "playback").await;
    handle.abort_and_wait().await;
}

/// A sink with no raw video to show, what it was given and told.
#[derive(Default)]
struct Recording {
    log: Arc<Mutex<Recorded>>,
}

#[derive(Default)]
struct Recorded {
    /// In milliseconds.
    pts: Vec<u64>,
    /// `Event::Eos`.
    ends: usize,
    finished: Vec<EndReason>,
}

impl AsyncSink for Recording {
    async fn consume(&mut self, ctx: &ConsumeContext<'_>) -> Result<()> {
        let pts = ctx.metadata().pts.nanos() / 1_000_000;
        self.log.lock().unwrap().pts.push(pts);
        Ok(())
    }

    fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
        if matches!(event, Event::Eos) {
            self.log.lock().unwrap().ends += 1;
        }
        Some(event)
    }

    async fn finish(&mut self, reason: EndReason) -> Result<()> {
        self.log.lock().unwrap().finished.push(reason);
        Ok(())
    }
}

/// A sink of sound or packets is at its end while the pictures still play. A
/// seek back then finds it, as it finds a window (#953), and its `finish`
/// comes once, when every sink is at its end.
#[tokio::test(flavor = "multi_thread")]
async fn a_seek_back_reaches_a_sink_that_had_ended() {
    for second in [Second::Packets, Second::Sound] {
        let mut pipeline = Pipeline::new();
        // Room for the whole film, which the recording sink takes at once
        // and the window at 25 pictures a second.
        let film = AvFilm::with_second(180, second);
        let others = film.others;
        let demux = pipeline.add_demuxer("demux", film);
        let window = PacedVideoSink::new();
        let shown = window.log();
        let window = pipeline.add_async_sink("window", window);
        let recording = Recording::default();
        let log = Arc::clone(&recording.log);
        let recording = pipeline.add_async_sink("recording", recording);
        for (pad, sink) in [("video", window), ("other", recording)] {
            pipeline
                .link_pads_full(demux, pad, sink, "sink", LinkPolicy::Block, Some(500))
                .unwrap();
        }
        let handle = Executor::new().start(&mut pipeline).unwrap();
        let pictures = || shown.lock().unwrap().presented.len();
        until(|| log.lock().unwrap().ends == 1, "the recording sink's end").await;
        assert_eq!(log.lock().unwrap().pts.len() as u64, others);
        // Long enough for a sink that leaves at its end to have left.
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(log.lock().unwrap().finished, []);

        let seen = pictures();
        assert!(handle.seek(step_to(2_000)).await);
        until(|| log.lock().unwrap().ends == 2, "its end after the seek").await;
        {
            let log = log.lock().unwrap();
            let from = log.pts[others as usize];
            assert!((1_990..=2_000).contains(&from), "from {from}");
            assert_eq!(log.finished, [], "the pictures still play");
        }
        until(|| pictures() > seen + 5, "pictures after the seek").await;

        assert!(handle.seek(step_to(7_000)).await);
        let ended = tokio::time::timeout(LONG, handle.ended()).await;
        assert_eq!(ended.expect("the run ends"), EndReason::Eos);
        handle.wait().await.unwrap();
        let log = log.lock().unwrap();
        assert_eq!((log.ends, &log.finished[..]), (3, &[EndReason::Eos][..]));
    }
}

/// The sound goes on for longer than a seek has to be answered (10 s): the
/// first seek after that is not taken for one nobody answered.
#[tokio::test(flavor = "multi_thread")]
async fn a_seek_long_after_the_last_picture_is_not_warned_about() {
    let mut film = AvFilm::new(5);
    film.others += 1_300;
    // Room for all of the sound, so that the pictures can end first.
    let mut graph = av_graph(film, 1_400);
    let mut handle = Executor::new().start(&mut graph.pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();
    let ended = || graph.mailbox.end_reason().is_some();
    until(ended, "the end of the pictures").await;
    tokio::time::sleep(Duration::from_millis(10_500)).await;
    let before = on(&graph.screen).len();
    assert!(handle.seek(step_to(0)).await);
    until(|| on(&graph.screen).len() > before, "a picture").await;
    while let Some(message) = bus.poll() {
        assert!(
            !matches!(message.kind, MessageKind::Warning { .. }),
            "{message:?}"
        );
    }
    handle.abort_and_wait().await;
}

/// A clock the test moves. A reading also moves it on by a nanosecond: it is
/// never taken for one that has stopped, and brings nothing closer.
#[derive(Default)]
struct HandClock(AtomicU64);

impl HandClock {
    fn set(&self, at: ClockTime) {
        self.0.fetch_max(at.nanos(), Ordering::AcqRel);
    }
}

impl Clock for HandClock {
    fn now(&self) -> ClockTime {
        ClockTime::from_nanos(self.0.fetch_add(1, Ordering::AcqRel))
    }
}

/// Passes so many buffers on, and holds the next until it is let go. Its
/// task reads no seek meanwhile, so the source's answer comes when the test
/// wants it.
struct Hold {
    pass: usize,
    release: Arc<tokio::sync::Semaphore>,
}

impl AsyncTransform for Hold {
    async fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        if self.pass == 0 {
            let _released = self.release.acquire().await;
        } else {
            self.pass -= 1;
        }
        Ok(Output::single(buffer))
    }
}

/// A film whose clock the test moves, into a [`PacedVideoSink`], over short
/// links with a stand-in for a decoder between: `film ! hold ! decode !
/// display`. Old pictures are in hand, in the links, and in a decoder that
/// waits for room, each due some time ahead.
struct LateAnswer {
    handle: PipelineHandle,
    clock: Arc<HandClock>,
    log: LogHandle,
    /// The pictures given to the sink, in milliseconds.
    taken: Arc<Mutex<Vec<u64>>>,
    release: Arc<tokio::sync::Semaphore>,
}

impl LateAnswer {
    /// Plays the first picture, and has the sink take the second in hand.
    /// `more` adds to the graph; it is given the source.
    async fn playing(film: Film, more: impl FnOnce(&mut Pipeline, NodeId)) -> Self {
        let mut pipeline = Pipeline::new();
        let clock = Arc::new(HandClock::default());
        pipeline.set_clock(Arc::clone(&clock) as Arc<dyn Clock>);
        let src = pipeline.add_source("film", film);
        let release = Arc::new(tokio::sync::Semaphore::new(0));
        let hold = Hold {
            pass: 10,
            release: Arc::clone(&release),
        };
        let hold = pipeline.add_async_transform("hold", hold);
        let decode = pipeline.add_async_transform("decode", SlowRestart::new(Duration::ZERO));
        let sink = PacedVideoSink::new();
        let log = sink.log();
        let display = pipeline.add_async_sink("display", sink);
        for (from, to) in [(src, hold), (hold, decode), (decode, display)] {
            pipeline
                .link_pads_full(from, "src", to, "sink", LinkPolicy::Block, Some(4))
                .unwrap();
        }
        let taken: Arc<Mutex<Vec<u64>>> = Arc::default();
        let into = Arc::clone(&taken);
        let _ = pipeline.add_probe(PadRef::sink(display), ProbeType::BUFFER, move |data| {
            if let ProbeData::Buffer(buffer) = data {
                let pts = buffer.metadata().pts.nanos() / 1_000_000;
                into.lock().unwrap().push(pts);
            }
            ProbeReturn::Ok
        });
        more(&mut pipeline, src);
        let handle = Executor::new().start(&mut pipeline).unwrap();
        until(|| taken.lock().unwrap().len() == 2, "a picture in hand").await;
        Self {
            handle,
            clock,
            log,
            taken,
            release,
        }
    }

    /// [`playing`](Self::playing), then seeks to `target`. The sink gives up
    /// the picture it holds at the dispatch and takes the next, all before
    /// the source hears of the seek.
    async fn sought(film: Film, target: u64, lose_flush_stop: bool) -> Self {
        let run =
            Self::playing(film, |pipeline, src| {
                if lose_flush_stop {
                    let _ = pipeline.add_probe(PadRef::src(src), ProbeType::EVENT_FLUSH, |data| {
                        match data {
                            ProbeData::Event(Event::FlushStop(_)) => ProbeReturn::Drop,
                            _ => ProbeReturn::Ok,
                        }
                    });
                }
            })
            .await;
        assert!(run.handle.seek_time(ms(target)).await);
        until(
            || run.taken.lock().unwrap().len() == 3,
            "the next one in hand",
        )
        .await;
        assert_eq!(*run.taken.lock().unwrap(), [0, 40, 80]);
        // Long enough for a sink that gives this one up as well.
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            run.log.lock().unwrap().superseded,
            1,
            "the one at the dispatch"
        );
        run
    }

    /// Lets the seek through to the source.
    fn answer(&self) {
        self.release.add_permits(1);
    }

    fn shown(&self) -> Vec<u64> {
        let log = self.log.lock().unwrap();
        log.presented
            .iter()
            .map(|p| p.pts.nanos() / 1_000_000)
            .collect()
    }
}

/// A seek while playing (#956): the sink takes an old picture after the
/// dispatch, and lets it go when the source answers. It used to hold it until
/// its time, the next one too, and the flush waited behind them.
#[tokio::test(flavor = "multi_thread")]
async fn a_running_sink_lets_an_old_picture_go_when_the_source_answers() {
    let run = LateAnswer::sought(Film::new(1_000), 8_000, false).await;
    run.answer();
    // The clock has not moved: no old picture is ever due.
    until(|| run.shown().len() == 2, "the new place's picture").await;
    assert_eq!(run.shown(), [0, 8_000]);
    assert_eq!(run.taken.lock().unwrap()[..4], [0, 40, 80, 8_000]);
    assert_eq!(run.log.lock().unwrap().superseded, 2);
    run.handle.abort_and_wait().await;
}

/// Another source of the run answers first, one this sink is not behind, as
/// a subtitle file beside a film does. The sink may give a picture up for
/// that, and takes the next; when its own source answers, that one goes too.
#[tokio::test(flavor = "multi_thread")]
async fn an_old_picture_goes_at_each_source_that_answers() {
    let beside = PacedVideoSink::new();
    let beside_log = beside.log();
    let run = LateAnswer::playing(Film::new(1_000), |pipeline, _| {
        let src = pipeline.add_source("beside", Film::new(1_000));
        let sink = pipeline.add_async_sink("beside-sink", beside);
        pipeline.link(src, sink).unwrap();
    })
    .await;
    assert!(run.handle.seek_time(ms(8_000)).await);
    until(
        || beside_log.lock().unwrap().generations.len() == 1,
        "the other source's flush",
    )
    .await;
    // Long enough for the sink to take the next picture in hand.
    tokio::time::sleep(Duration::from_millis(50)).await;
    run.answer();
    // The clock has not moved: no old picture is ever due.
    until(|| run.shown().len() == 2, "the new place's picture").await;
    assert_eq!(run.shown(), [0, 8_000]);
    run.handle.abort_and_wait().await;
}

/// A refused seek brings no flush, and the picture taken after it was sent
/// keeps its place, with every one behind it.
#[tokio::test(flavor = "multi_thread")]
async fn a_refused_seek_while_playing_costs_only_the_picture_in_hand() {
    let film = Film::new(1_000).refusing();
    let refusals = Arc::clone(&film.refusals);
    let run = LateAnswer::sought(film, 8_000, false).await;
    run.answer();
    until(|| refusals.load(Ordering::Relaxed) == 1, "the refusal").await;
    let mut expected = vec![0];
    for at in (80..2_000).step_by(FRAME as usize) {
        run.clock.set(ms(at + 1));
        expected.push(at);
        until(|| run.shown().len() == expected.len(), "the next picture").await;
    }
    assert_eq!(run.shown(), expected);
    assert_eq!(run.log.lock().unwrap().superseded, 1);
    run.handle.abort_and_wait().await;
}

/// A probe takes the `FlushStop`, so the sink never hears that the flush is
/// over. It discards what was made before the seek, and nothing made after.
#[tokio::test(flavor = "multi_thread")]
async fn a_flush_that_never_arrives_costs_no_buffer_made_after_the_seek() {
    let run = LateAnswer::sought(Film::new(1_000), 8_000, true).await;
    run.answer();
    let mut expected = vec![0];
    for at in (8_000..10_000).step_by(FRAME as usize) {
        run.clock.set(ms(at - 8_000 + 1));
        expected.push(at);
        until(|| run.shown().len() == expected.len(), "the next picture").await;
    }
    assert_eq!(run.shown(), expected);
    assert!(
        run.log.lock().unwrap().generations.is_empty(),
        "it was lost"
    );
    run.handle.abort_and_wait().await;
}

/// How many pictures are missing from `shown`, in which each should be
/// `FRAME` after the one before.
fn missing(shown: &[u64]) -> u64 {
    shown
        .windows(2)
        .map(|pair| (pair[1] - pair[0]) / FRAME - 1)
        .sum()
}

/// A seek nobody took brings no flush. A pause after it, however many there
/// are, loses at most the one picture given up for that seek.
#[tokio::test(flavor = "multi_thread")]
async fn pauses_after_a_refused_seek_lose_no_pictures() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("film", Film::new(1_000).refusing());
    let app = AppVideoSink::new().with_sync(true);
    let mailbox = app.mailbox();
    let window = pipeline.add_async_sink("window", app);
    let paced = PacedVideoSink::new();
    let log = paced.log();
    let paced = pipeline.add_async_sink("paced", paced);
    pipeline.link(src, window).unwrap();
    pipeline.link(src, paced).unwrap();
    let handle = Executor::new().start(&mut pipeline).unwrap();
    until(|| mailbox.stats().queued >= 1, "playback").await;
    let presented = Arc::new(Mutex::new(Vec::new()));
    let into = Arc::clone(&presented);
    let taken = Arc::clone(&mailbox);
    tokio::spawn(async move {
        loop {
            if let Some(clock) = taken.clock() {
                while let Some(paced) = taken.take_due(clock.now(), Duration::from_secs(5)) {
                    let pts = paced.frame.data.metadata().pts.nanos() / 1_000_000;
                    into.lock().unwrap().push(pts);
                }
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    });
    assert!(handle.seek(step_to(8_000)).await, "it was dispatched");
    tokio::time::sleep(Duration::from_millis(200)).await;
    // What the seek itself cost, while playing, is behind us.
    let from = presented.lock().unwrap().len();
    let gave_up = || log.lock().unwrap().superseded;
    let before = gave_up();
    for _ in 0..6 {
        pause(&handle).await;
        handle.resume();
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
    let shown = presented.lock().unwrap()[from..].to_vec();
    assert!(shown.len() > 10, "{shown:?}");
    assert!(missing(&shown) <= 1, "{shown:?}");
    assert!(gave_up() - before <= 1, "gave up {}", gave_up() - before);
    handle.abort_and_wait().await;
}

/// Behind an RT thread no flush arrives, for a seek that landed either: the
/// sinks there are not told of one, and lose nothing.
#[tokio::test(flavor = "multi_thread")]
async fn pauses_after_a_seek_in_a_hybrid_run_lose_no_pictures() {
    struct Pass;
    impl Transform for Pass {
        fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            Ok(Output::single(buffer))
        }

        fn execution_hints(&self) -> parallax::element::ExecutionHints {
            parallax::element::ExecutionHints::rt_safe()
        }
    }

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("film", Film::new(1_000));
    let rt = pipeline.add_transform("rt", Pass);
    let paced = PacedVideoSink::new();
    let log = paced.log();
    let paced = pipeline.add_async_sink("paced", paced);
    pipeline.link(src, rt).unwrap();
    pipeline.link(rt, paced).unwrap();
    let handle = Executor::with_config(ExecutorConfig::hybrid())
        .start(&mut pipeline)
        .unwrap();
    let seen = || log.lock().unwrap().presented.len();
    until(|| seen() >= 3, "playback").await;
    // Back to the start, so that what it brings is due.
    assert!(handle.seek(step_to(0)).await);
    for _ in 0..4 {
        let before = seen();
        until(|| seen() >= before + 3, "playback").await;
        pause(&handle).await;
        handle.resume();
    }
    assert_eq!(log.lock().unwrap().superseded, 0);
    handle.abort_and_wait().await;
}

/// A sink that fails over the picture it was given while paused, or asks to
/// quit, hears `Resume` before its goodbye, as every other sink does.
#[tokio::test(flavor = "multi_thread")]
async fn a_sink_that_fails_over_a_paused_picture_hears_the_resume_first() {
    struct Fails {
        inner: PacedVideoSink,
        quit: bool,
        paused: bool,
        log: Arc<Mutex<Vec<&'static str>>>,
    }
    impl AsyncSink for Fails {
        async fn consume(&mut self, ctx: &ConsumeContext<'_>) -> Result<()> {
            if !self.paused {
                return self.inner.consume(ctx).await;
            }
            self.log.lock().unwrap().push("picture");
            Err(if self.quit {
                Error::Shutdown
            } else {
                Error::Element("no screen".into())
            })
        }

        fn input_media_caps(&self) -> ElementMediaCaps {
            self.inner.input_media_caps()
        }

        fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
            match &event {
                Event::Pause => {
                    self.paused = true;
                    self.log.lock().unwrap().push("pause");
                }
                Event::Resume => self.log.lock().unwrap().push("resume"),
                _ => {}
            }
            self.inner.handle_downstream_event(event)
        }

        async fn finish(&mut self, _reason: EndReason) -> Result<()> {
            self.log.lock().unwrap().push("finish");
            Ok(())
        }
    }

    for quit in [false, true] {
        let log: Arc<Mutex<Vec<&'static str>>> = Arc::default();
        let mut pipeline = Pipeline::new();
        let src = pipeline.add_source("film", Film::new(500));
        let inner = PacedVideoSink::new();
        let seen = inner.log();
        let sink = Fails {
            inner,
            quit,
            paused: false,
            log: Arc::clone(&log),
        };
        let sink = pipeline.add_async_sink("sink", sink);
        pipeline.link(src, sink).unwrap();
        let handle = Executor::new().start(&mut pipeline).unwrap();
        until(|| seen.lock().unwrap().presented.len() >= 3, "playback").await;
        pause(&handle).await;
        assert!(handle.seek(step_to(8_000)).await);
        let ended = tokio::time::timeout(LONG, handle.ended()).await;
        let ended = ended.expect("it ends the run");
        assert_eq!(matches!(ended, EndReason::Error(_)), !quit, "{ended:?}");
        assert_eq!(
            *log.lock().unwrap(),
            ["pause", "picture", "resume", "finish"]
        );
    }
}

/// How a run ends, or goes on, while the picture is still being made.
#[tokio::test(flavor = "multi_thread")]
async fn a_picture_in_the_making_holds_nothing_up() {
    /// Takes its time over the first buffer after a flush, then fails if it
    /// was asked to.
    struct Slow {
        first: bool,
        fail: Arc<std::sync::atomic::AtomicBool>,
    }
    impl parallax::element::AsyncTransform for Slow {
        async fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            if std::mem::take(&mut self.first) {
                tokio::time::sleep(Duration::from_millis(400)).await;
                if self.fail.load(Ordering::Relaxed) {
                    return Err(Error::Element("the decoder broke".into()));
                }
            }
            Ok(Output::single(buffer))
        }

        fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
            self.first |= matches!(event, Event::FlushStart);
            Some(event)
        }
    }

    async fn start(fail: bool) -> (PipelineHandle, Screen) {
        let failing = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut pipeline = Pipeline::new();
        let src = pipeline.add_source("film", Film::new(500));
        let slow = Slow {
            first: false,
            fail: Arc::clone(&failing),
        };
        let decode = pipeline.add_async_transform("decode", slow);
        let app = AppVideoSink::new().with_sync(true);
        let mailbox = app.mailbox();
        let display = pipeline.add_async_sink("display", app);
        pipeline.link(src, decode).unwrap();
        pipeline.link(decode, display).unwrap();
        let handle = Executor::new().start(&mut pipeline).unwrap();
        let screen = host(mailbox);
        until(|| on(&screen).len() >= 3, "playback").await;
        pause(&handle).await;
        failing.store(fail, Ordering::Relaxed);
        assert!(handle.seek(step_to(8_000)).await);
        tokio::time::sleep(Duration::from_millis(100)).await;
        (handle, screen)
    }

    // Resumed: an ordinary seek from here on.
    let (handle, screen) = start(false).await;
    let before = on(&screen).len();
    handle.resume();
    until(|| on(&screen).len() >= before + 5, "playback").await;
    let shown = on(&screen)[before..].to_vec();
    assert_eq!(shown[0].pts, 8_000);
    assert!(shown.iter().all(|s| !s.paused));
    handle.abort_and_wait().await;

    let (handle, _) = start(false).await;
    let ended = handle.ended();
    handle.stop();
    tokio::time::timeout(LONG, handle.wait())
        .await
        .expect("a stop ends it")
        .unwrap();
    assert_eq!(ended.await, EndReason::Eos);

    let (handle, _) = start(false).await;
    let ended = handle.ended();
    tokio::time::timeout(LONG, handle.abort_and_wait())
        .await
        .expect("an abort ends it");
    assert_eq!(ended.await, EndReason::Aborted);

    let (handle, _) = start(true).await;
    let ended = tokio::time::timeout(LONG, handle.ended())
        .await
        .expect("a failure ends it");
    assert!(matches!(ended, EndReason::Error(_)), "{ended:?}");
}

/// With no pictures to show, linked nowhere, nothing is made: what a paused
/// seek did before.
#[tokio::test(flavor = "multi_thread")]
async fn a_paused_seek_makes_nothing_for_a_graph_without_pictures() {
    let film = AvFilm::new(500);
    let made = Arc::clone(&film.made);
    let mut pipeline = Pipeline::new();
    let demux = pipeline.add_demuxer("demux", film);
    let audio = ClockAudioSink::new(RATE, 2, 2);
    let log = audio.log();
    let speaker = pipeline.add_async_sink("speaker", audio);
    pipeline.link_pads(demux, "other", speaker, "sink").unwrap();
    let mut handle = Executor::new().start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();
    let heard = || log.lock().unwrap().presented.len();
    until(|| heard() >= 5, "playback").await;
    pause(&handle).await;
    let (count, before) = (made.load(Ordering::Relaxed), heard());
    assert!(handle.seek_time(ms(8_000)).await);
    let mut done = 0;
    until(
        || {
            done += landed(&mut bus);
            done == 1
        },
        "the seek",
    )
    .await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(made.load(Ordering::Relaxed), count);
    assert_eq!(heard(), before);
    handle.resume();
    until(|| heard() > before + 5, "sound").await;
    assert_eq!(log.lock().unwrap().presented[before].pts, ms(8_000));
    handle.abort_and_wait().await;
}

/// A seek of one chain leaves the source of another held.
#[tokio::test(flavor = "multi_thread")]
async fn a_source_of_another_chain_stays_held() {
    let other = Film::new(500).unseekable();
    let made = Arc::clone(&other.made);
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("film", Film::new(500));
    let app = AppVideoSink::new().with_sync(true);
    let mailbox = app.mailbox();
    let display = pipeline.add_async_sink("display", app);
    pipeline.link(src, display).unwrap();
    let camera = pipeline.add_source("camera", other);
    let preview = PacedVideoSink::new();
    let log = preview.log();
    let preview = pipeline.add_async_sink("preview", preview);
    pipeline.link(camera, preview).unwrap();

    let handle = Executor::new().start(&mut pipeline).unwrap();
    let screen = host(mailbox);
    until(|| on(&screen).len() >= 3, "playback").await;
    pause(&handle).await;
    let count = made.load(Ordering::Relaxed);
    let previewed = log.lock().unwrap().presented.len();
    for at in [8_000, 4_120] {
        let shown = paused_seek(&handle, &screen, step_to(at)).await;
        assert_eq!(pts_of(&shown), [at]);
    }
    assert_eq!(made.load(Ordering::Relaxed), count);
    assert_eq!(log.lock().unwrap().presented.len(), previewed);
    handle.abort_and_wait().await;
}

/// Two windows on one film, one of them slower to get its picture.
#[tokio::test(flavor = "multi_thread")]
async fn every_picture_sink_gets_its_picture() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("film", Film::new(500));
    let near = AppVideoSink::new().with_sync(true);
    let far = AppVideoSink::new().with_sync(true);
    let screens = [near.mailbox(), far.mailbox()].map(host);
    let near = pipeline.add_async_sink("near", near);
    let late = pipeline.add_async_transform("late", SlowRestart::new(Duration::from_millis(60)));
    let far = pipeline.add_async_sink("far", far);
    pipeline.link(src, near).unwrap();
    pipeline.link(src, late).unwrap();
    pipeline.link(late, far).unwrap();
    let handle = Executor::new().start(&mut pipeline).unwrap();
    until(|| screens.iter().all(|s| on(s).len() >= 3), "playback").await;
    pause(&handle).await;
    for at in [8_280, 4_000] {
        let before = screens.each_ref().map(|s| on(s).len());
        assert!(handle.seek(step_to(at)).await);
        until(
            || (0..2).all(|n| on(&screens[n]).len() > before[n]),
            "a picture in both",
        )
        .await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        for n in 0..2 {
            assert_eq!(pts_of(&on(&screens[n])[before[n]..]), [at]);
        }
    }
    handle.abort_and_wait().await;
}

/// A decoder that makes nothing of the stream: the source reads to the end
/// and no further, nothing ends, and a stop or a resume is heard.
#[tokio::test(flavor = "multi_thread")]
async fn a_decoder_that_yields_nothing_does_not_keep_the_run() {
    /// Swallows everything once told to.
    struct Swallow(Arc<std::sync::atomic::AtomicBool>);
    impl Transform for Swallow {
        fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            Ok((!self.0.load(Ordering::Relaxed)).then_some(buffer).into())
        }
    }

    for resume in [true, false] {
        let swallowing = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let film = Film::new(500);
        let made = Arc::clone(&film.made);
        let mut pipeline = Pipeline::new();
        let src = pipeline.add_source("film", film);
        let decode = pipeline.add_transform("decode", Swallow(Arc::clone(&swallowing)));
        let app = AppVideoSink::new().with_sync(true);
        let mailbox = app.mailbox();
        let display = pipeline.add_async_sink("display", app);
        pipeline.link(src, decode).unwrap();
        pipeline.link(decode, display).unwrap();
        let handle = Executor::new().start(&mut pipeline).unwrap();
        let screen = host(mailbox);
        until(|| on(&screen).len() >= 3, "playback").await;
        pause(&handle).await;
        swallowing.store(true, Ordering::Relaxed);
        let count = made.load(Ordering::Relaxed);
        assert!(handle.seek(step_to(18_000)).await);
        until(|| made.load(Ordering::Relaxed) == count + 50, "the rest").await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(made.load(Ordering::Relaxed), count + 50);
        assert_eq!(handle.end_reason(), None, "the end waits for the resume");
        if resume {
            handle.resume();
        } else {
            handle.stop();
        }
        let ended = tokio::time::timeout(LONG, handle.ended()).await;
        assert_eq!(ended.expect("it ends"), EndReason::Eos);
    }
}

/// A picture a probe takes away was the picture: the source does not go
/// through the whole film for one the probe lets by.
#[tokio::test(flavor = "multi_thread")]
async fn a_probe_that_takes_the_picture_settles_it() {
    let film = Film::new(500);
    let made = Arc::clone(&film.made);
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("film", film);
    let app = AppVideoSink::new().with_sync(true);
    let mailbox = app.mailbox();
    let display = pipeline.add_async_sink("display", app);
    pipeline.link(src, display).unwrap();
    let dropping = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let drop_now = Arc::clone(&dropping);
    let _ = pipeline.add_probe(PadRef::sink(display), ProbeType::BUFFER, move |_| {
        if drop_now.load(Ordering::Relaxed) {
            ProbeReturn::Drop
        } else {
            ProbeReturn::Ok
        }
    });
    let mut handle = Executor::new().start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();
    let screen = host(mailbox);
    until(|| on(&screen).len() >= 3, "playback").await;
    pause(&handle).await;
    dropping.store(true, Ordering::Relaxed);
    let count = made.load(Ordering::Relaxed);
    assert!(handle.seek_time(ms(4_000)).await);
    let mut done = 0;
    until(
        || {
            done += landed(&mut bus);
            done == 1 && made.load(Ordering::Relaxed) > count
        },
        "the seek",
    )
    .await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    // The picture, and what the source sent before it heard: a link-full at
    // the very most.
    let after = made.load(Ordering::Relaxed);
    assert!(after - count < 50, "made {}", after - count);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(made.load(Ordering::Relaxed), after);
    handle.abort_and_wait().await;
}

/// A pause that lands between a playing seek and its picture: the viewer
/// asked for that place, and sees it.
#[tokio::test(flavor = "multi_thread")]
async fn a_pause_before_a_seeks_picture_still_shows_it() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("film", Film::new(500));
    let late = pipeline.add_async_transform("late", SlowRestart::new(Duration::from_millis(300)));
    let app = AppVideoSink::new().with_sync(true);
    let mailbox = app.mailbox();
    let display = pipeline.add_async_sink("display", app);
    pipeline.link(src, late).unwrap();
    pipeline.link(late, display).unwrap();
    let mut handle = Executor::new().start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();
    let screen = host(mailbox);
    until(|| on(&screen).len() >= 3, "playback").await;
    assert!(handle.seek(step_to(8_280)).await);
    let mut done = 0;
    until(
        || {
            done += landed(&mut bus);
            done == 1
        },
        "the seek",
    )
    .await;
    handle.pause();
    // The seek is reported done before its flush gets here: a picture from
    // before it may still come up.
    let after = || {
        let mut shown = on(&screen);
        shown.retain(|shown| shown.pts >= 8_000);
        shown
    };
    until(|| !after().is_empty(), "the picture").await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    let shown = after();
    assert_eq!(pts_of(&shown), [8_280]);
    assert!(shown[0].paused);
    handle.abort_and_wait().await;
}

/// The same, with sound that was heard before the pause.
#[tokio::test(flavor = "multi_thread")]
async fn a_pause_before_a_seeks_picture_shows_it_with_sound_too() {
    let mut graph = av_graph(AvFilm::new(500), 96);
    let handle = Executor::new().start(&mut graph.pipeline).unwrap();
    until(|| on(&graph.screen).len() >= 3, "playback").await;
    for at in [8_280, 4_000, 12_120] {
        assert!(handle.seek(step_to(at)).await);
        handle.pause();
        until(
            || on(&graph.screen).last().unwrap().pts == at && graph.seen().last() == Some(&at),
            "the picture in both",
        )
        .await;
        assert!(handle.is_paused());
        handle.resume();
        until(
            || on(&graph.screen).last().unwrap().pts > at + 3 * FRAME,
            "playback",
        )
        .await;
    }
    handle.abort_and_wait().await;
}

/// Packets are not clipped: one from before the start is what a decoder or a
/// file still needs, a keyframe among them.
#[tokio::test(flavor = "multi_thread")]
async fn packets_from_before_the_target_are_kept() {
    #[derive(Clone, Default)]
    struct Recorder(Arc<Mutex<Vec<String>>>);
    impl AsyncSink for Recorder {
        async fn consume(&mut self, ctx: &ConsumeContext<'_>) -> Result<()> {
            let pts = ctx.metadata().pts.nanos() / 1_000_000;
            self.0.lock().unwrap().push(pts.to_string());
            Ok(())
        }

        fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
            if matches!(event, Event::FlushStop(_)) {
                self.0.lock().unwrap().push("flush".into());
            }
            Some(event)
        }
    }

    let mut pipeline = Pipeline::new();
    let demux = pipeline.add_demuxer("demux", AvFilm::with_second(500, Second::Packets));
    let app = AppVideoSink::new().with_sync(true);
    let mailbox = app.mailbox();
    let display = pipeline.add_async_sink("display", app);
    let recorder = Recorder::default();
    let log = Arc::clone(&recorder.0);
    let file = pipeline.add_async_sink("file", recorder);
    pipeline.link_pads(demux, "video", display, "sink").unwrap();
    pipeline.link_pads(demux, "other", file, "sink").unwrap();
    let handle = Executor::new().start(&mut pipeline).unwrap();
    let screen = host(mailbox);
    until(|| on(&screen).len() >= 3, "playback").await;
    pause(&handle).await;
    let shown = paused_seek(&handle, &screen, step_to(8_280)).await;
    assert_eq!(pts_of(&shown), [8_280]);
    assert_eq!(log.lock().unwrap().last().unwrap(), "flush");
    handle.resume();
    let recorded = || {
        let log = log.lock().unwrap();
        let flush = log.iter().rposition(|e| e == "flush").unwrap();
        log[flush + 1..].to_vec()
    };
    until(|| recorded().len() >= 12, "packets").await;
    let expected: Vec<String> = (0..12).map(|n| (8_000 + n * FRAME).to_string()).collect();
    assert_eq!(recorded()[..12], expected);
    handle.abort_and_wait().await;
}

/// A playout delay is a reserve for playback: the picture does not wait for
/// it, and playback after the resume still has it.
#[tokio::test(flavor = "multi_thread")]
async fn a_paused_seek_does_not_wait_for_the_playout_delay() {
    let delay = Duration::from_millis(400);
    let mut graph = av_graph(AvFilm::new(500), 96);
    let config = ExecutorConfig::default().with_playout_delay(delay);
    let handle = Executor::with_config(config)
        .start(&mut graph.pipeline)
        .unwrap();
    until(|| on(&graph.screen).len() >= 3, "playback").await;
    pause(&handle).await;
    graph.step(&handle, 8_280).await;
    let heard = graph.heard().len();
    let resumed = std::time::Instant::now();
    handle.resume();
    until(|| graph.heard().len() > heard, "sound").await;
    assert!(
        resumed.elapsed() >= delay,
        "the first sound came after {:?}",
        resumed.elapsed()
    );
    assert_eq!(graph.heard()[heard], 8_280);
    handle.abort_and_wait().await;
}

/// Nor does it when the pause comes while the delay is being held, by the
/// only sink there is.
#[tokio::test(flavor = "multi_thread")]
async fn a_pause_in_the_playout_delay_shows_the_seeks_picture() {
    let delay = Duration::from_secs(2);
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("film", Film::new(500));
    let app = AppVideoSink::new().with_sync(true);
    let mailbox = app.mailbox();
    let display = pipeline.add_async_sink("display", app);
    pipeline.link(src, display).unwrap();
    let config = ExecutorConfig::default().with_playout_delay(delay);
    let handle = Executor::with_config(config).start(&mut pipeline).unwrap();
    let screen = host(mailbox);
    until(|| on(&screen).len() >= 3, "playback").await;
    assert!(handle.seek(step_to(8_280)).await);
    tokio::time::sleep(Duration::from_millis(200)).await;
    handle.pause();
    let paused = std::time::Instant::now();
    // What was playing until the seek is not this test's.
    let after = || {
        let mut shown = pts_of(&on(&screen));
        shown.retain(|pts| *pts >= 8_000);
        shown
    };
    until(|| !after().is_empty(), "the picture").await;
    assert!(paused.elapsed() < Duration::from_secs(1));
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(after(), [8_280]);
    handle.abort_and_wait().await;
}

/// Real containers and a real decoder, with pictures that decode in another
/// order than they show: every picture of the film can be stepped to, both
/// ways, and is the one that comes up.
#[cfg(all(feature = "h264", feature = "mp4-demux", feature = "mkv-demux"))]
mod films {
    use super::*;
    use parallax::elements::{H264Decoder, MkvDemux, Mp4Demux, Mp4DemuxSource, NullSink};
    use std::io::Cursor;

    const MP4: &[u8] = include_bytes!("fixtures/tiny_h264_bframes.mp4");
    const MKV: &[u8] = include_bytes!("fixtures/tiny_h264_gop5_bframes.mkv");

    /// The film's demuxer, linked to a decoder.
    fn film(mkv: bool) -> (Pipeline, NodeId) {
        let mut pipeline = Pipeline::new();
        let demux = if mkv {
            pipeline.add_demuxer("demux", MkvDemux::new(Cursor::new(MKV)).unwrap())
        } else {
            let mp4 = Mp4Demux::new(Cursor::new(MP4), MP4.len() as u64).unwrap();
            pipeline.add_demuxer("demux", Mp4DemuxSource::new(mp4))
        };
        let decode = pipeline.add_transform("decode", H264Decoder::new().unwrap());
        pipeline.link_pads(demux, "video", decode, "sink").unwrap();
        (pipeline, decode)
    }

    async fn step_through(mkv: bool) {
        let (mut pipeline, decode) = film(mkv);
        let sink = pipeline.add_sink("count", NullSink::new());
        pipeline.link(decode, sink).unwrap();
        let stamps: Arc<Mutex<Vec<ClockTime>>> = Arc::default();
        let into = Arc::clone(&stamps);
        let _ = pipeline.add_probe(PadRef::sink(sink), ProbeType::BUFFER, move |data| {
            if let ProbeData::Buffer(buffer) = data {
                into.lock().unwrap().push(buffer.metadata().pts);
            }
            ProbeReturn::Ok
        });
        pipeline.run().await.unwrap();
        let stamps = stamps.lock().unwrap().clone();
        assert!(stamps.len() >= 5, "{stamps:?}");
        assert!(stamps.is_sorted());

        let (mut pipeline, decode) = film(mkv);
        let sink = AppVideoSink::new().with_sync(true);
        let mailbox = sink.mailbox();
        let display = pipeline.add_async_sink("display", sink);
        pipeline.link(decode, display).unwrap();
        let handle = Executor::new().start(&mut pipeline).unwrap();
        let screen = host(Arc::clone(&mailbox));
        until(|| !on(&screen).is_empty(), "playback").await;
        pause(&handle).await;
        for &at in stamps.iter().chain(stamps.iter().rev()) {
            let mut seek = SeekEvent::new_time(at);
            // An MKV goes to the cue after the time unless told otherwise.
            seek.flags = SeekFlags::FLUSH | SeekFlags::ACCURATE | SeekFlags::SNAP_BEFORE;
            let shown = paused_seek(&handle, &screen, seek).await;
            assert_eq!(shown.len(), 1, "for {at}");
            let last = mailbox.last_presented().unwrap();
            assert_eq!(last.frame.data.metadata().pts, at);
            assert_eq!(handle.position(), at);
        }
        assert_eq!(handle.end_reason(), None);
        handle.abort_and_wait().await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_mp4_can_be_stepped_through_while_paused() {
        step_through(false).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_mkv_can_be_stepped_through_while_paused() {
        step_through(true).await;
    }
}
