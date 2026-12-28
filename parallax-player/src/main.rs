//! A video player built on parallax and Iced.
//!
//! The engine does the hard parts — demux, decode, A/V sync, seeking — and
//! this is the front end: a window, a video surface, and the transport.
//!
//! ```text
//! demux ─┬─ video ─▶ decode ─▶ AppVideoSink ⇄ mailbox ⇄ VideoView (this)
//!        └─ audio ─▶ decode ─▶ downmix ─▶ gain ─▶ AlsaSink (the clock)
//! ```

mod abloop;
mod chapters;
mod dialog;
mod dnd;
mod engine;
mod feeds;
mod folder;
mod following;
mod headless;
mod inhibit;
mod instance;
mod location;
mod mpris;
mod playlist;
mod rebuffer;
mod recent;
mod secret;
mod settings;
mod sidecar;
mod signin;
mod snapshot;
mod stream;
mod thumbnail;
mod twitch;
mod ui;
mod youtube;

mod accounts;
mod cli;
mod playback;
mod remote;
mod seeking;
mod shortcuts;

use cli::*;
use shortcuts::*;

use location::Location;

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::Parser;
use iced::keyboard::{self, Key, Modifiers, key::Named};
use iced::widget::{center, container, stack};
use iced::{Animation, Element, Size, Subscription, Task, Theme};

use parallax::clock::ClockTime;
use parallax::elements::streaming::HlsMaster;
use parallax::event::{Event, SeekEvent, SeekFlags, SeekPosition, SegmentFormat};
use parallax::pipeline::MessageKind;
use parallax::video::FrameMailbox;

use engine::{Engine, HwDec, Options, Probed, SourceDescription};
use playlist::{Playlist, Shown};
use sidecar::Subtitle;

/// How long a press on the picture waits to be sure it is not the first
/// half of a double-click — Iced's own interval, which decides what a
/// double-click is.
const DOUBLE_CLICK: Duration = Duration::from_millis(300);

/// Long enough to swallow a held arrow key's repeats, short enough that a
/// single press still feels immediate.
const SEEK_DEBOUNCE: Duration = Duration::from_millis(120);

/// How long a newer target waits for the outstanding seek's `SeekDone` before
/// going out anyway.
///
/// `SeekDone` normally lands within a frame, so this only fires when one is
/// lost or a demuxer is genuinely stuck — and then a superseding seek is the
/// right answer, not an unresponsive transport.
const SEEK_SUPERSEDE: Duration = Duration::from_secs(1);

/// How soon after one jump to the live edge another is taken. Each is a
/// playlist fetched and a pipeline flushed, and a held key repeats thirty
/// times a second.
const LIVE_JUMP_EVERY: Duration = Duration::from_secs(2);

/// How often the interface re-reads position, drops and the bus.
const TICK: Duration = Duration::from_millis(50);

/// How long the controls stay up after the last thing the user did.
const CONTROLS_LINGER: Duration = Duration::from_secs(2);

/// How long the chrome takes to fade in or out — quick enough to read as a
/// response to the pointer, not as an animation to sit through.
const CHROME_FADE: Duration = Duration::from_millis(150);

/// The window the player opens with, and the smallest it may be made — 16:9,
/// and wide enough that the bottom bar's buttons still fit beside a title.
const WINDOW_SIZE: Size = Size::new(1280.0, 720.0);

/// How long a key's readout stays on screen.
const OSD_FOR: Duration = Duration::from_millis(1200);

/// How long an open may take before the player says what it is doing: a local
/// file is there sooner, and should not flash a readout.
const OPENING_SAID_AFTER: Duration = Duration::from_millis(400);

/// How long the settings must be still before they are written.
const SETTINGS_SETTLE: Duration = Duration::from_secs(1);

/// How often the resume point is written while a film plays.
const POSITION_SAVE_EVERY: Duration = Duration::from_secs(30);
const WINDOW_MIN: Size = Size::new(360.0, 202.0);

/// A popover the chrome can open. One at a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Menu {
    /// Mute and level, from the speaker button.
    Volume,
    /// Speed, quality, sound, subtitles and output, from ⚙: a page of it.
    Options(Page),
    /// Open, queue, snapshot, statistics and the rest, from ☰.
    Main,
    /// Minimise, maximise, full screen and close: what a right-click on
    /// the title band opens where the desktop offers no menu of its own
    /// (X11 — #325).
    Window,
}

/// A page of the ⚙ menu (#933).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Page {
    /// What can be chosen, and what is in force.
    Root,
    /// The chapters, to go to one (#935).
    Chapters,
    /// The speeds.
    Speed,
    /// A stream's qualities.
    Quality,
    /// Its languages, or a file's audio tracks; `all` of them, or the ones
    /// this viewer is likely to want.
    Audio { all: bool },
    /// The subtitles; `all` as for the audio.
    Subtitles { all: bool },
    /// Where the sound goes; `all` with each card's layouts.
    Output { all: bool },
}

impl Page {
    /// The page this one was opened from.
    fn parent(self) -> Option<Self> {
        match self {
            Self::Root => None,
            Self::Audio { all: true } => Some(Self::Audio { all: false }),
            Self::Subtitles { all: true } => Some(Self::Subtitles { all: false }),
            Self::Output { all: true } => Some(Self::Output { all: false }),
            _ => Some(Self::Root),
        }
    }
}

/// The speeds `s` cycles through, in that order; the ⚙ menu shows them
/// sorted.
///
/// No reverse: an `INSTANT_RATE_CHANGE` cannot flip the sign — that needs a
/// real seek, and no demuxer in the tree plays backwards.
const SPEEDS: [f64; 5] = [1.0, 1.25, 1.5, 2.0, 0.5];

/// How long a passing notice stays on screen.
///
/// Long enough to read a sentence, short enough that a stream posting one a
/// second does not bury the picture.
const NOTICE_LINGER: Duration = Duration::from_secs(8);

/// How many notices are kept at once. The oldest goes first.
const NOTICE_LIMIT: usize = 4;

/// How bad the news is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    /// Something happened worth saying once.
    Info,
    /// Something is wrong but playback continues.
    Warning,
    /// The run is over.
    Error,
}

/// One thing the pipeline said, with the time it said it.
#[derive(Debug, Clone)]
pub struct Notice {
    text: String,
    level: Level,
    at: Instant,
}

/// Whether a notice has been on screen long enough.
///
/// Errors never expire: the run is over, and a message that vanishes before
/// it is read is the same as no message. Everything else is passing news, and
/// the picture is what the user came for.
fn notice_expired(level: Level, age: Duration) -> bool {
    level != Level::Error && age >= NOTICE_LINGER
}

/// One request to put a file on screen.
///
/// The seqnum is what lets a probe that answers a superseded request be
/// dropped rather than built: an Iced `Task` cannot be cancelled, so the
/// answer always arrives and something has to decide it is stale.
#[derive(Debug, Clone)]
struct Request {
    seq: u64,
    location: Location,
    /// For a network stream, the quality to ask for: the entry's own choice
    /// if it has one, else the command line's.
    quality: Option<String>,
    /// `--low-latency`.
    low_latency: bool,
    /// For a rebuild of the stream that is playing: the playlist it was
    /// opened from, so that it is opened in the same viewing session
    /// ([`stream::StreamOptions::session`]).
    session: Option<HlsMaster>,
    /// `--no-audio`: a stream's separate audio rendition is not fetched.
    no_audio: bool,
    /// For a network stream, the audio rendition to play, by name: the
    /// entry's own choice, if it has one.
    audio: Option<String>,
    /// The languages the viewer understands, best first.
    languages: Vec<String>,
    /// Whose session the service is asked as (#506).
    sign_in: Option<signin::SignIn>,
    /// Signed in to Twitch: ask with the keyring's session (#507).
    twitch: bool,
    /// Whether to offer to resume where the file was left last time.
    ///
    /// Only when the user chose this file: an auto-advance or a rebuild for
    /// a track change must not stop and ask a question.
    offer: bool,
}

/// Where the open chain is.
///
/// The invariant the type exists to hold: an `Engine` exists only in
/// `Playing`, exactly one teardown is in flight in `TearingDown`, and exactly
/// one probe is outstanding in `Probing`.
#[derive(Debug, Default)]
enum Stage {
    /// Nothing open.
    #[default]
    Idle,
    /// The previous pipeline is winding down; this is what follows it.
    TearingDown { next: Option<Request> },
    /// A file is being read for what it contains.
    Probing(Request),
    /// An engine is running.
    Playing,
}

/// What opening a file does next, given where the chain already is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Open {
    /// Wind the running pipeline down first.
    Teardown,
    /// Nothing is running; read the file.
    Probe,
    /// A teardown is already in flight — wait for it, and let it pick this
    /// up. Spawning a second one is how two pipelines end up alive at once.
    Wait,
}

impl Stage {
    /// What to do about a request arriving here.
    fn open(&self) -> Open {
        match self {
            Self::Playing => Open::Teardown,
            Self::TearingDown { .. } => Open::Wait,
            Self::Probing(_) | Self::Idle => Open::Probe,
        }
    }

    /// Whether a probe answering `seq` is still the one being waited for.
    fn accepts_probe(&self, seq: u64) -> bool {
        matches!(self, Self::Probing(request) if request.seq == seq)
    }
}

/// Where a step of `frames` from `from` lands, in nanoseconds.
///
/// Clamped at both ends, and the far end matters: a duration of `NONE` means
/// *unknown* — an MKV with no Segment Duration — not an empty file, so it
/// must not clamp to zero. That is the same trap `seek_relative` documents.
fn step_target(from: i64, frame: Duration, frames: i32, duration: ClockTime) -> u64 {
    let step = frame.as_nanos() as i64 * i64::from(frames);
    let mut target = from.saturating_add(step).max(0);
    if let Some(total) = duration.to_option() {
        target = target.min(total.nanos().saturating_sub(1) as i64);
    }
    target as u64
}

/// How far one scroll gesture moves the volume, in dB.
///
/// A notch of a wheel is one step of the arrow keys, so the two agree. A
/// touchpad reports pixels instead, and its own idea of how many make a
/// notch, so those are scaled and clamped: an inertial flick should not swing
/// the volume through its whole range.
fn volume_step(delta: iced::mouse::ScrollDelta) -> f32 {
    const PIXELS_PER_NOTCH: f32 = 50.0;
    const STEP_DB: f32 = 2.0;
    let notches = match delta {
        iced::mouse::ScrollDelta::Lines { y, .. } => y,
        iced::mouse::ScrollDelta::Pixels { y, .. } => y / PIXELS_PER_NOTCH,
    };
    (notches * STEP_DB).clamp(-STEP_DB * 3.0, STEP_DB * 3.0)
}

/// Whether to stop skipping past files that will not open.
///
/// A full lap of the list with nothing playable is the end of it; anything
/// less keeps going, because one bad file in a directory is normal.
fn give_up(failures: usize, entries: usize) -> bool {
    entries > 1 && failures >= entries
}

/// The shapes `x` goes through, after "as the film says".
const ASPECTS: [(u32, u32); 3] = [(16, 9), (4, 3), (235, 100)];

/// The shape after `current`: through [`ASPECTS`] and back to the film's.
fn next_aspect(current: Option<(u32, u32)>) -> Option<(u32, u32)> {
    match current {
        None => ASPECTS.first().copied(),
        Some(shape) => ASPECTS
            .iter()
            .position(|&s| s == shape)
            .and_then(|at| ASPECTS.get(at + 1))
            .copied(),
    }
}

/// `Home` or `End`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Edge {
    Start,
    End,
}

/// Subtitle files apart from everything else. Only a file can be one.
fn split_subtitles(items: Vec<Location>) -> (Vec<PathBuf>, Vec<Location>) {
    let mut subtitles = Vec::new();
    let mut films = Vec::new();
    for item in items {
        match item {
            Location::File(path) if sidecar::is_subtitle(&path) => subtitles.push(path),
            other => films.push(other),
        }
    }
    (subtitles, films)
}

/// A probe result exactly one reader may take.
///
/// An Iced `Message` must be `Clone`, and a probe result is not: it owns an
/// open demuxer. A cloned message therefore finds the cell empty and does
/// nothing, which is the right answer — the alternative, `Arc::try_unwrap`,
/// turns a harmless duplicate into a failed open.
#[derive(Debug, Clone)]
struct ProbeCell(Arc<std::sync::Mutex<Option<Result<Probed, String>>>>);

impl ProbeCell {
    fn new(result: Result<Probed, String>) -> Self {
        Self(Arc::new(std::sync::Mutex::new(Some(result))))
    }

    fn take(&self) -> Option<Result<Probed, String>> {
        self.0.lock().ok()?.take()
    }
}

/// What the address line was given, if anything. A path by its whole name, as
/// on the command line: what is opened is remembered.
fn typed_location(text: &str) -> Option<Location> {
    (!text.trim().is_empty()).then(|| Location::parse(text).absolute())
}

/// What Ctrl+V opens: the first line of the clipboard with something on it,
/// when that is an address, or a file or folder that is there. Unlike a typed
/// path, any other text is not an attempt to open something.
fn pasted_location(text: &str) -> Option<Location> {
    let line = text.lines().find(|line| !line.trim().is_empty())?;
    typed_location(line).filter(|location| match location {
        Location::Url(_) => true,
        Location::File(path) => path.is_file() || path.is_dir(),
    })
}

/// List the folders among what was opened on a blocking thread, then go on
/// with `then` (#325). `seq` orders the answers, which come back in the
/// order they finish.
fn list(
    items: Vec<Location>,
    then: Then,
    seq: u64,
    sign_in: Option<signin::SignIn>,
) -> Task<Message> {
    Task::perform(
        async move {
            let mut listed = tokio::task::spawn_blocking(move || folder::expand(items))
                .await
                .map_err(|e| format!("listing what was opened failed: {e}"))?;
            feeds::expand(&mut listed, sign_in).await;
            Ok(listed)
        },
        move |listed| Message::Listed(then, seq, listed),
    )
}

/// Read a file — or open an address — for what it contains, off the
/// interface's thread.
///
/// An MP4 index parse on a large file is 100 ms and more; an address is a
/// round trip or three to somebody else's server.
fn probe(request: Request) -> Task<Message> {
    let seq = request.seq;
    let stream = stream::StreamOptions {
        quality: request.quality.clone(),
        low_latency: request.low_latency,
        session: request.session.clone(),
        no_audio: request.no_audio,
        audio: request.audio.clone(),
        languages: request.languages.clone(),
        sign_in: request.sign_in.clone(),
        twitch: request.twitch,
    };
    Task::perform(
        async move {
            engine::probe_location(request.location, stream)
                .await
                .map_err(|e| format!("{e:#}"))
        },
        move |result| Message::Probed(seq, ProbeCell::new(result)),
    )
}

/// What the pipeline last said about itself, for the diagnostics panel.
///
/// All of it arrives on the bus and all of it used to land in `_ => {}`.
#[derive(Debug, Default)]
struct Diagnostics {
    /// Network buffering, 0-100.
    buffering: Option<u32>,
    /// Downloaded bytes and the total, when a download-mode queue says.
    downloaded: Option<(u64, Option<u64>)>,
    /// The last QoS advisory: required-vs-achieved rate, and worst lateness.
    qos: Option<(f64, i64)>,
    /// The clock the pipeline elected.
    clock: Option<String>,
    /// Iced's adapter and backend — the only honest answer to "which GPU is
    /// drawing", since `wgpu::Device` cannot name its own adapter and the
    /// custom-primitive path is handed nothing else.
    graphics: Option<(String, String)>,
}

/// The one machine-readable summary line, printed by both hosts.
///
/// `position_ns` and `dropped` stay adjacent and in that order:
/// `scripts/decode_matrix.py` parses exactly that pair, and #270 extends the
/// same script rather than replacing it. One function rather than two format
/// strings, because a windowed run and a headless one that disagreed about
/// the shape of this line would make the matrix silently unreadable.
fn stats_line(position: ClockTime, dropped: u64, stats: &parallax::video::FrameStats) -> String {
    format!(
        "stats: position_ns={} dropped={} presented={} queued={} late={} full={} stale={} clipped={}",
        position.to_option().map(|p| p.nanos()).unwrap_or(0),
        dropped,
        stats.presented,
        stats.queued,
        stats.dropped_late,
        stats.dropped_full,
        stats.dropped_stale,
        stats.clipped,
    )
}

/// A second summary line, for a network stream: what the source fetched
/// and how far behind the broadcast it ended up (#347).
///
/// Its own line rather than more fields on `stats:` — that one is parsed,
/// and a file has none of this to report.
fn stream_line(hls: &parallax::elements::HlsSrcHandle, waits: &rebuffer::Rebuffer) -> String {
    let latency = match hls.live_latency() {
        Some(behind) => behind.as_millis().to_string(),
        None => "-".into(),
    };
    format!(
        "stream: live={} segments={} prefetched={} skipped={} retried={} reloads={} latency_ms={latency} {}",
        hls.is_live(),
        hls.segments_fetched(),
        hls.segments_prefetched(),
        hls.segments_skipped(),
        hls.segments_retried(),
        hls.reloads(),
        waits.summary(),
    )
}

fn main() -> anyhow::Result<()> {
    // Logs go to stderr so that stdout carries the `stats:` line and nothing
    // else: `scripts/decode_matrix.py` parses that stream, and
    // `tracing_subscriber::fmt()` writes to stdout by default.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(log_filter(std::env::var("RUST_LOG").ok().as_deref()))
        .init();

    let args = Args::parse();

    if args.audio_device == "list" {
        for device in parallax::elements::AlsaSink::enumerate_devices()? {
            println!("{}\t{}", device.name, device.description);
        }
        return Ok(());
    }

    if let Some(address) = &args.resolve {
        let stream = args.stream_options(&settings::load());
        return resolve(address, args.low_latency, &stream);
    }

    if args.headless {
        let code = headless::run(args)?;
        if code != 0 {
            std::process::exit(code);
        }
        return Ok(());
    }

    // The session bus and the idle portal want a runtime that lives as long
    // as the window, and the name has to be settled *before* there is one:
    // a launch that hands its files over must not flash a window first.
    // Iced brings its own runtime, but only once `run` is called. One worker
    // is plenty — this carries a handful of D-Bus messages.
    let bus_runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .thread_name("player-bus")
        .enable_all()
        .build()?;
    let _instance = if args.exit_after.is_some() {
        None
    } else if args.new_window {
        instance::stand_by(&bus_runtime)
    } else {
        match instance::claim(&bus_runtime, &args.files) {
            instance::Claim::Primary(connection) => Some(connection),
            instance::Claim::Forwarded => {
                tracing::info!("handed over to the running player");
                return Ok(());
            }
            instance::Claim::Alone(why) => {
                tracing::debug!("running on our own: {why}");
                None
            }
        }
    };
    inhibit::start(&bus_runtime);
    mpris::start(&bus_runtime);
    let saved = settings::load();
    let window_size = saved
        .window
        .map(|(w, h)| Size::new(w, h))
        .unwrap_or(WINDOW_SIZE);

    // `view` goes through a closure: as a bare method reference its elided
    // lifetime does not satisfy Iced's higher-ranked `ViewFn` bound.
    let run = iced::application(
        move || Player::boot(args.clone(), Some(saved.clone())),
        Player::update,
        Player::view,
    )
    .subscription(Player::subscription)
    .title(Player::title)
    // The argument type is annotated because Iced's `ThemeFn` is
    // higher-ranked over the state's lifetime and cannot infer it from `_`.
    .theme(|_: &Player| Theme::Dark)
    .window(iced::window::Settings {
        size: window_size,
        min_size: Some(WINDOW_MIN),
        // Borderless, as Showtime is: the picture runs to the window's edge,
        // and the top band of the chrome is the title bar — it drags, it
        // maximises, it closes (`ui::chrome::top`), and thin grips along the
        // edges resize (`ui::chrome::resize_edges`).
        decorations: false,
        // Closing goes through `Message::Quit`, which saves where the file
        // was left first — and stops the drag-and-drop thread while the
        // display it reads is still there (#417). Iced must not exit on
        // its own: `dnd::shutdown` would not have run.
        exit_on_close_request: false,
        // Without it the Wayland `app_id` and the X11 `WM_CLASS` were empty
        // and the desktop could not match the window to its desktop file:
        // wrong icon, a second dock entry (#313).
        platform_specific: iced::window::settings::PlatformSpecific {
            application_id: instance::APP_ID.to_string(),
            ..Default::default()
        },
        ..iced::window::Settings::default()
    })
    .run();
    if let Err(e) = run {
        // From the dock, stderr goes nowhere: a player that cannot open a
        // window must say so somewhere a person will see (#317).
        instance::notify_failure(
            &bus_runtime,
            "Parallax Player could not start",
            &format!("{e}"),
        );
        return Err(e.into());
    }
    Ok(())
}

/// What to do with what was opened once its folders are listed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Then {
    /// Play the first of it now (`Open`).
    Play,
    /// Queue it, playing the first only if nothing is (`Enqueue`).
    Queue,
}

#[derive(Debug, Clone)]
enum Message {
    /// The periodic re-read of position, drops and the bus.
    Tick,
    /// A frame landed on an idle mailbox.
    Frame,
    /// A file finished probing, answering this request.
    Probed(u64, ProbeCell),
    /// The previous engine finished tearing down; start whatever waits.
    TornDown,
    /// Add files to the playlist, playing the first if nothing is.
    Enqueue(Vec<Location>),
    /// Add files to the playlist and play the first of them now — what
    /// "Open…" and a drop mean, whatever is already playing.
    Open(Vec<Location>),
    /// What `Open` or `Enqueue` was given, its folders listed on a blocking
    /// thread (#325), with the number `list` was given.
    Listed(Then, u64, Result<folder::Listed, String>),
    /// Queue the next page of the last YouTube list opened (#510).
    QueueMore,
    /// Queue what comes after the playing video in the playlist its
    /// address says it was opened from (#510: `watch?v=…&list=…`).
    QueueRestOfPlaylist,
    /// Show or hide the followed Twitch channels that are live (#509).
    ToggleFollowing,
    /// What ask `.0` for them found.
    Following(u64, Result<Vec<twitch::Followed>, String>),
    /// Play the playlist entry at this index.
    PlayIndex(usize),
    /// Drop the playlist entry at this index.
    Remove(usize),
    /// Play the next file.
    Next,
    /// Play the previous file.
    Previous,
    /// Step through off / all / one.
    CycleRepeat,
    /// The A–B loop key: mark the start, mark the end and loop, let go.
    LoopMark,
    /// Turn the picture a quarter clockwise.
    Turn,
    /// Show the picture whole, or filling the window.
    ToggleZoom,
    /// The next shape to show the picture at: as declared, 16:9, 4:3, 2.35:1.
    CycleAspect,
    /// Show or hide the playlist.
    TogglePlaylist,
    /// Play through this ALSA device from the next build on.
    AudioDevice(String),
    /// Play this track of the current file instead.
    SelectTrack(engine::TrackKind, u64),
    /// The next track of this kind (`a`, `j`): sound goes round its tracks,
    /// subtitles go through theirs and then off.
    CycleTrack(engine::TrackKind),
    /// Play a network stream at this quality, by the name its menu gives
    /// it — or, with `None`, at the best there is ("Auto").
    SelectQuality(Option<String>),
    /// Play a network stream's sound from this audio rendition, by the
    /// name its menu gives it — another language, most often.
    SelectAudio(String),
    /// Open another window, a player of its own beside this one.
    NewWindow,
    /// "Open Location…": show (or put away) the line an address is typed in.
    OpenLocation,
    /// Ctrl+V: read the clipboard, and open what is on it. The only thing
    /// that reads it.
    Paste,
    /// What was on the clipboard, if it was text.
    Pasted(Option<String>),
    /// The address being typed.
    LocationEdited(String),
    /// Enter, in the address line.
    LocationSubmitted,
    /// ⚙ → Audio, or Subtitles → Languages I Understand… (#929).
    EditLanguages,
    /// A keystroke in it.
    LanguagesEdited(String),
    /// Enter in it.
    LanguagesSubmitted,
    /// Play/pause.
    TogglePause,
    /// Seek by a number of seconds, relative to where the transport is headed.
    SeekBy(i64),
    /// Seek by a number of seconds and land on the very frame (Shift+←/→):
    /// a small step would otherwise snap back to the keyframe it started
    /// from (#325).
    SeekFine(i64),
    /// To the start of the file (`Home`) or its end (`End`).
    JumpTo(Edge),
    /// To the next chapter (`true`) or back a chapter (#327).
    Chapter(bool),
    /// To the start of a chapter, by its place in the list (#935).
    ToChapter(usize),
    /// Step by a number of frames, pausing first.
    StepBy(i32),
    /// Seek to a fraction of the duration — the scrubber, and `0` to `9`.
    SeekTo(f32),
    /// Set the volume in dB — the slider.
    VolumeTo(f32),
    /// The pointer moved or a key was pressed: keep the controls up.
    Activity,
    /// Step the volume in dB.
    VolumeBy(f32),
    /// Mute/unmute.
    ToggleMute,
    /// Enter or leave fullscreen.
    ToggleFullscreen,
    /// Close the nearest thing: a menu, a sheet, fullscreen.
    Escape,
    /// A press on the picture. It is a pause only once it is known not to be
    /// the first half of a double-click (#325).
    VideoPressed,
    /// The double-click interval passed since press `n` with no second
    /// press: it was a click.
    ClickSettled(u64),
    /// A double-click on the picture.
    VideoDoubleClicked,
    /// Show or hide the About sheet.
    ToggleAbout,
    /// Show or hide the Accounts panel (#506).
    ToggleAccounts,
    /// The browsers with a cookie store here, found when the panel opened.
    BrowsersFound(Vec<signin::SignIn>),
    /// Sign in through this browser or file; `None` signs out.
    SignInWith(Option<signin::SignIn>),
    /// Ask the desktop for a `cookies.txt` to sign in with.
    PickCookies,
    /// The `cookies.txt` chosen, or why there is none.
    CookiesChosen(Result<Vec<PathBuf>, String>),
    /// Ask again whether YouTube sees the sign-in.
    CheckSignIn,
    /// What check `.0` found: signed in, or why not.
    SignInChecked(u64, Result<(), String>),
    /// Sign in to Twitch as the chosen browser is (#507).
    TwitchSignIn,
    /// Whom sign-in `.0` found, or why it did not work.
    TwitchSignedIn(u64, Result<twitch::Viewer, String>),
    /// Sign out of Twitch.
    TwitchSignOut,
    /// Whether sign-out `.0` made the keyring forget the session.
    TwitchSignedOut(u64, Result<(), String>),
    /// Ask the desktop for files to play.
    OpenDialog,
    /// The desktop could not be asked, and why.
    DialogFailed(String),
    /// Show or hide the diagnostics panel.
    ToggleStats,
    /// Write the running graph out as GraphViz.
    DumpGraph,
    /// Save the frame on screen as a PNG.
    Snapshot,
    /// Grow or shrink the subtitles.
    SubtitleSize(f32),
    /// A snapshot finished, for better or worse.
    Snapshotted(Result<PathBuf, String>),
    /// Dismiss the notice at this index.
    Dismiss(usize),
    /// What Iced's renderer is running on.
    Graphics(Box<iced::system::Information>),
    /// The cursor moved over the seek bar, `x` pixels along it (#282).
    ScrubHover(f32),
    /// The cursor left the seek bar.
    ScrubLeave,
    /// The seek bar reported its own size, which is the only way an x offset
    /// becomes a fraction of the file.
    ScrubberSized(iced::Size),
    /// A preview finished decoding: generation, instant, and whether the
    /// thumbnailer was already open when it started.
    Previewed(u64, u64, bool, Result<thumbnail::Thumb, String>),
    /// Step through the playback speeds.
    CycleSpeed,
    /// Set the playback speed directly.
    SpeedTo(f64),
    /// A frame of the chrome's fade.
    Animate(Instant),
    /// Open this popover, or close it if it is the one open.
    OpenMenu(Menu),
    /// Close whatever popover is open.
    CloseMenu,
    /// Move the keyboard's row in the open menu down (or, negative, up),
    /// round the ends.
    MenuMove(i32),
    /// Put the keyboard on the first or the last row of the open menu.
    MenuEdge(Edge),
    /// Choose the row the keyboard is on.
    MenuActivate,
    /// → in a menu: open the page behind the keyboard's row, if it has one.
    MenuInto,
    /// ← in a menu: back to the page before, if there is one.
    MenuBack,
    /// Turn to a page of the ⚙ menu.
    OpenPage(Page),
    /// The subtitles button: off, or on again.
    ToggleSubtitles,
    /// A menu entry was chosen: close the menu, then do this.
    FromMenu(Box<Message>),
    /// The pointer entered or left the bottom bar.
    ChromeHover(bool),
    /// Show the length, or what is left of it.
    ToggleRemaining,
    /// Start moving the window — the borderless window's title bar.
    WindowDrag,
    /// Start resizing the window from this edge or corner.
    WindowResize(iced::window::Direction),
    /// Maximise, or restore.
    ToggleMaximize,
    /// The compositor's window menu, as a title bar's right-click offers.
    WindowMenu,
    /// Take the window off the screen, to the desktop's task list.
    WindowMinimize,
    /// The window changed size.
    Resized(Size),
    /// The window opened, at this size.
    WindowOpened(Size),
    /// The window's Wayland display, when it is on Wayland (drops need it).
    WaylandDisplay(Option<dnd::Display>),
    /// Another launch asked this instance to come to the front.
    Raise,
    /// A sidecar finished parsing (#316).
    SidecarLoaded(Subtitle, Result<Arc<sidecar::Sidecar>, String>),
    /// Show this sidecar over the current entry.
    ShowSidecar(PathBuf),
    /// Show one of the service's own subtitles over the current entry, by
    /// its id (#930).
    ShowCaption(String),
    /// ⚙ → Subtitles → Load from File….
    LoadSubtitles,
    /// The subtitle dialog answered.
    SubtitlesChosen(Result<Vec<PathBuf>, String>),
    /// Show no track of this kind.
    TrackOff(engine::TrackKind),
    /// Show or hide the keyboard shortcuts.
    ToggleShortcuts,
    /// A file is being dragged over the window, or stopped being.
    DropHover(bool),
    /// Open the playing file's folder in the file manager.
    ShowInFiles,
    /// The file manager was asked, for better or worse.
    ShownInFiles(Result<(), String>),
    /// Answer the resume prompt: from where it was left (`true`), or from the
    /// start.
    Resume(bool),
    /// The desktop's media controls asked for this (#318).
    Remote(mpris::Command),
    /// Quit.
    Quit,
}

/// Where a seek is, between the keypress and the `SeekDone`.
#[derive(Debug, Default)]
struct SeekState {
    /// Where the transport is headed, accumulated across presses.
    ///
    /// Not read back from `position()`: until the seek's `Segment` lands that
    /// still reports the *old* position, so a second press would walk from
    /// there and undo the first.
    pending: Option<u64>,
    /// When the debounce expires.
    due: Option<Instant>,
    /// The seek that has been dispatched: `(seqnum, target)`.
    in_flight: Option<(u64, u64)>,
    /// When it went out, for the supersede timeout.
    sent: Option<Instant>,
    /// The mailbox's generation when it went out: a picture from the new
    /// place carries a later one.
    left_generation: u64,
    /// Where the last seek reported done went. The report comes before
    /// anything from there does, and until something has, `position()` is the
    /// old place, then a count from zero.
    landed: Option<u64>,
    /// Where the picture on screen was when the last step was asked for. A
    /// step that brings up no earlier one, or none at all, is told by it
    /// ([`Player::place`], [`Player::step_origin`]).
    stepped_from: Option<u64>,
    /// Whether the pending seek must land on the frame asked for (#281).
    ///
    /// A scrub wants the nearest keyframe — it is faster and nobody can see
    /// the difference at scrubbing speed. A frame step wants the frame it
    /// named, which is what `ACCURATE` buys: the segment starts at the
    /// request while data starts at the keyframe, and the decoder
    /// decodes-but-drops the gap.
    accurate: bool,
    /// How far ahead of the pending target to aim, for the picture *at* the
    /// target: half a frame. A target counted in frame durations is a hair
    /// off the time the container wrote, which Matroska rounds to a
    /// millisecond, and a target a hair late names the picture after. Zero
    /// when the frame rate is not known. Only the event carries it: what the
    /// transport shows and counts from is the target.
    early: Duration,
}

impl SeekState {
    /// Where the transport is headed, if anywhere.
    fn target(&self) -> Option<u64> {
        self.pending.or(self.in_flight.map(|(_, t)| t))
    }
}

/// Where a rebuilt pipeline picks up, and whether it plays from there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ResumeAt {
    at: u64,
    play: bool,
}

struct Player {
    options: Options,
    /// What to ask of a network stream: which quality (#350), whose
    /// session (#506).
    stream: stream::StreamOptions,
    /// The sign-in the Accounts panel chose, which is what is remembered —
    /// `stream.sign_in` is that, or the command line's for this run.
    sign_in: Option<signin::SignIn>,
    /// The Accounts panel (#506): open or not, the browsers found, and what
    /// the last check said.
    accounts: accounts::Accounts,
    /// Whom Twitch sees, by the name the site shows, when signed in to it
    /// (#507). The session itself is the keyring's.
    twitch: Option<String>,
    /// The address being typed into "Open Location…", while it is open.
    location_input: Option<String>,
    /// What is being typed into "Languages I Understand…", while it is up
    /// (#929).
    languages_input: Option<String>,
    /// The languages remembered: what the next run starts from. The ones in
    /// use are `stream.languages` — the command line's, or the system's
    /// when these are none.
    languages: Vec<String>,
    /// `--audio-lang`: in use until some are typed in the player, and again
    /// when what was typed is cleared.
    audio_lang: Vec<String>,
    engine: Option<Engine>,
    /// Where the open chain is. `Engine` exists only in `Stage::Playing`.
    stage: Stage,
    /// Monotonic request number, so a stale probe can be recognised.
    seq: u64,
    /// What to play, and what to play next.
    playlist: Playlist,
    /// Consecutive files that failed to open, reset when one actually plays.
    failures: usize,
    /// Whether the playlist panel is on screen.
    show_playlist: bool,
    /// Files opened lately, newest first, with where each was left — the
    /// empty screen's only content, and the resume prompt's memory.
    recent: Vec<recent::Entry>,
    /// The cues on screen right now, re-read on the tick (#279).
    ///
    /// Polled rather than pushed: `VideoView::update` deliberately never
    /// publishes a message — Iced rebuilds the whole interface when a redraw
    /// produces one — and a cue boundary is comfortably inside the 50 ms
    /// tick's tolerance.
    cues: Vec<parallax::subtitle::Cue>,
    /// How large to draw them.
    subtitle_size: f32,
    /// Output devices, read once when someone first asks to see them.
    audio_devices: Vec<parallax::elements::AlsaDeviceInfo>,
    /// Where to resume after a rebuild that was not a track change.
    ///
    /// Changing the output device means building a new pipeline, and a
    /// pipeline that restarted from the beginning would be a worse answer
    /// than not offering the choice.
    resume_at: Option<ResumeAt>,
    /// The file played to its end and nothing follows (#315): the engine is
    /// kept so the last frame stays up, the transport shows Play, and Space
    /// or a seek rebuilds it at the target.
    ended: bool,
    /// Where the run was when it failed, which ended it too (#939): Space
    /// tries again from there. `None` for one with no place to go back to.
    broke_at: Option<ClockTime>,
    /// The transient readout a key press leaves, and when (#317).
    osd: Option<(String, Instant)>,
    /// A stream that ran dry, paused until it has enough to go on.
    rebuffer: rebuffer::Rebuffer,
    /// What is said meanwhile, where the readout goes.
    buffering: Option<String>,
    /// Whether this player remembers its settings; off in the tests.
    persist: bool,
    /// The settings as last observed, saved and changed — saving waits until
    /// they have been still for `SETTINGS_SETTLE`, so dragging the volume or
    /// the window writes once, not per tick.
    settings_seen: settings::Settings,
    settings_saved: settings::Settings,
    settings_touched: Instant,
    /// The window's size the last time it was a window, not fullscreen.
    windowed_size: Option<Size>,
    /// When the resume position was last written; it is written every
    /// `POSITION_SAVE_EVERY` while playing, not only on quit (#317).
    position_saved: Instant,
    /// Parsed subtitles (#316), a service's among them (#930).
    sidecars: HashMap<Subtitle, Arc<sidecar::Sidecar>>,

    position: ClockTime,
    paused: bool,
    /// Playback speed (#280). Audio is muted away from 1x — see
    /// [`Player::set_speed`].
    speed: f64,
    seek: SeekState,

    /// Volume lives here rather than in the `Gain` handle: the handle knows a
    /// linear factor, the interface thinks in dB, and a mute has to remember
    /// the level it will restore.
    volume_db: f32,
    muted: bool,

    fullscreen: bool,
    show_stats: bool,
    /// Whether the keyboard shortcuts are on screen.
    show_shortcuts: bool,
    /// Whether the About sheet is up.
    show_about: bool,
    /// How many listings of what was opened have been asked for, and the
    /// newest of them that has played (#325).
    listings: u64,
    played_listing: u64,
    /// The rest of the last YouTube list opened, when it has more (#510),
    /// and the listing that said so: answers come back in the order they
    /// finish, and an older one must not replace a newer list's rest.
    more: Option<feeds::More>,
    more_listing: u64,
    /// The followed Twitch channels that are live (#509).
    following: following::Following,
    /// The newest press on the picture, while it may still become a
    /// double-click; and how many there have been, to tell them apart.
    pending_click: Option<u64>,
    clicks: u64,
    /// When the user last did anything, for the auto-hiding controls.
    last_activity: Instant,
    /// The chrome's fade. Its target is `chrome_shown`.
    chrome: Animation<bool>,
    /// Whether the chrome is (heading to be) on screen.
    chrome_shown: bool,
    /// The instant the view interpolates the fade at — updated on every
    /// message, so `view()` stays a pure function of state.
    now: Instant,
    /// The open popover.
    menu: Option<Menu>,
    /// The row of a menu the keyboard is on, and which menu that was — so
    /// a cursor left behind by a menu that closed means nothing in the next.
    menu_cursor: Option<(Menu, usize)>,
    /// Whether the pointer is over the bottom bar, which holds the chrome up.
    chrome_hovered: bool,
    /// Whether the end label shows what is left rather than the length.
    show_remaining: bool,
    /// Whether a file is being dragged over the window.
    drop_hover: bool,
    /// The window's Wayland connection, once known — the drop listener runs
    /// on it (`dnd.rs`). `None` on X11, where winit delivers drops itself.
    wayland: Option<dnd::Display>,
    /// The window's size, for the bar's margins.
    window_size: Size,
    /// The point the resume prompt is offering, while it is on screen.
    resume_offer: Option<u64>,
    /// A resume seek in flight: playback starts when its `SeekDone` lands,
    /// or after `SEEK_SUPERSEDE` if it never does.
    resume_after: Option<(u64, Instant)>,
    /// The playlist the next request is to be opened from, and the address
    /// it is that address's playlist of: set by a rebuild of what is
    /// playing, and taken — used or not — by the next attempt to play
    /// anything. It is only ever used for the address it came from: a
    /// session is one stream's, and opened under another entry's name it
    /// would play the wrong stream with nothing to say so.
    session: Option<(Location, HlsMaster)>,
    /// When a live stream was last sent to its live edge.
    live_jump: Option<Instant>,
    /// The A–B loop (#327), and what it was marked in: a mark is a position
    /// in one film and means nothing in the next.
    ab: abloop::AbLoop,
    ab_of: Option<Location>,
    /// The wrap that is on its way, so it is asked for once.
    ab_wrap: abloop::Wrapper,
    /// How the viewer turned, reshaped or zoomed the picture (#327), and the
    /// film that was for: the next one is shown as it declares itself.
    view: parallax::video::fit::ViewAdjust,
    view_of: Option<Location>,
    status: String,
    /// When the open that is on its way was asked for.
    opening_since: Instant,
    /// What the pipeline has said lately, newest last.
    notices: VecDeque<Notice>,
    /// What it has said about itself.
    diagnostics: Diagnostics,

    /// Seek-bar previews: the second decoder, its cache, and what is on
    /// screen (#282).
    previews: thumbnail::Previews,

    /// When to quit, for `--exit-after`.
    deadline: Option<Instant>,

    /// Which file is open, as a serial that changes with each one built —
    /// the media controls' track id (#318).
    track_serial: u64,
    /// How many seeks have landed, and the last one's target in
    /// microseconds: each landing is a `Seeked` for the media controls.
    seeks_landed: (u64, i64),
}

impl Player {
    /// `saved` is what the last run left (#317); `None` is a player that
    /// neither reads nor writes it, which is what the tests use.
    fn boot(args: Args, saved: Option<settings::Settings>) -> (Self, Task<Message>) {
        let persist = saved.is_some();
        let saved = saved.unwrap_or_default();
        let mut playlist = Playlist::default();
        playlist.repeat = saved.repeat;
        // The command line wins over what was remembered.
        if args.repeat {
            playlist.repeat = playlist::Repeat::One;
        }
        let player = Self {
            options: args.options(),
            stream: args.stream_options(&saved),
            twitch: saved.twitch.clone(),
            sign_in: saved.sign_in.clone(),
            accounts: accounts::Accounts::default(),
            location_input: None,
            languages_input: None,
            languages: saved.languages.clone(),
            audio_lang: args.audio_lang.clone(),
            engine: None,
            stage: Stage::Idle,
            seq: 0,
            playlist,
            failures: 0,
            show_playlist: false,
            recent: recent::load(),
            cues: Vec::new(),
            subtitle_size: saved.subtitle_size,
            audio_devices: Vec::new(),
            resume_at: None,
            ended: false,
            broke_at: None,
            osd: None,
            rebuffer: rebuffer::Rebuffer::default(),
            buffering: None,
            persist,
            settings_seen: saved.clone(),
            settings_saved: saved.clone(),
            settings_touched: Instant::now(),
            windowed_size: saved.window.map(|(w, h)| Size::new(w, h)),
            position_saved: Instant::now(),
            sidecars: HashMap::new(),
            position: ClockTime::ZERO,
            paused: false,
            speed: saved.speed,
            seek: SeekState::default(),
            volume_db: saved.volume_db,
            muted: saved.muted,
            fullscreen: false,
            show_stats: false,
            show_shortcuts: false,
            show_about: false,
            listings: 0,
            played_listing: 0,
            more: None,
            more_listing: 0,
            following: following::Following::default(),
            pending_click: None,
            clicks: 0,
            last_activity: Instant::now(),
            chrome: Animation::new(true).duration(CHROME_FADE),
            chrome_shown: true,
            now: Instant::now(),
            menu: None,
            menu_cursor: None,
            chrome_hovered: false,
            show_remaining: false,
            drop_hover: false,
            wayland: None,
            window_size: WINDOW_SIZE,
            resume_offer: None,
            resume_after: None,
            session: None,
            live_jump: None,
            ab: abloop::AbLoop::Off,
            ab_of: None,
            ab_wrap: abloop::Wrapper::default(),
            view: Default::default(),
            view_of: None,
            status: "no file open".into(),
            opening_since: Instant::now(),
            notices: VecDeque::new(),
            diagnostics: Diagnostics::default(),
            previews: thumbnail::Previews::default(),
            deadline: args
                .exit_after
                .map(|s| Instant::now() + Duration::from_secs(s)),
            track_serial: 0,
            seeks_landed: (0, 0),
        };
        let files = args.to_open();
        let task = if files.is_empty() {
            Task::none()
        } else {
            Task::done(Message::Enqueue(files))
        };
        (player, task)
    }

    /// The film's name, then the application's — not codec details (#317).
    fn title(&self) -> String {
        match &self.engine {
            Some(_) => format!("{} — Parallax Player", self.media_title()),
            None => "Parallax Player".into(),
        }
    }

    /// The readout on screen now, if one is: a key press's while it is
    /// fresh, else a wait for the stream, or for what is being opened.
    pub fn osd_label(&self) -> Option<&str> {
        self.osd
            .as_ref()
            .filter(|(_, at)| self.now.saturating_duration_since(*at) < OSD_FOR)
            .map(|(label, _)| label.as_str())
            .or(self.buffering.as_deref())
            .or_else(|| self.opening())
    }

    /// What is being opened, once it has taken long enough to wonder about.
    fn opening(&self) -> Option<&str> {
        let under_way = matches!(
            self.stage,
            Stage::Probing(_) | Stage::TearingDown { next: Some(_) }
        );
        let waited = self.now.saturating_duration_since(self.opening_since);
        (under_way && waited >= OPENING_SAID_AFTER).then_some(self.status.as_str())
    }

    fn flash(&mut self, label: impl Into<String>) {
        self.osd = Some((label.into(), Instant::now()));
    }

    fn flash_volume(&mut self) {
        let label = if self.muted {
            "Muted".to_string()
        } else {
            format!(
                "Volume {:.0} %",
                volume_factor(false, self.volume_db) * 100.0
            )
        };
        self.flash(label);
    }

    /// What the next run starts from.
    fn settings(&self) -> settings::Settings {
        settings::Settings {
            volume_db: self.volume_db,
            muted: self.muted,
            speed: self.speed,
            subtitle_size: self.subtitle_size,
            repeat: self.playlist.repeat,
            window: self.windowed_size.map(|s| (s.width, s.height)),
            sign_in: self.sign_in.clone(),
            twitch: self.twitch.clone(),
            languages: self.languages.clone(),
        }
    }

    /// Save the settings once they have stopped changing — or now, on the
    /// way out.
    fn remember_settings(&mut self, now: bool) {
        if !self.persist {
            return;
        }
        let current = self.settings();
        if current != self.settings_seen {
            self.settings_seen = current.clone();
            self.settings_touched = Instant::now();
            if !now {
                return;
            }
        }
        if current != self.settings_saved
            && (now || self.settings_touched.elapsed() >= SETTINGS_SETTLE)
        {
            settings::save(&current, &self.settings_saved);
            self.settings_saved = current;
        }
    }

    /// The running pipeline, for the diagnostics panel.
    fn engine(&self) -> Option<&Engine> {
        self.engine.as_ref()
    }

    fn has_audio(&self) -> bool {
        self.engine.as_ref().is_some_and(|e| e.has_audio())
    }

    /// Keep the demuxer's gapless loop in step with the repeat mode.
    ///
    /// On exactly when the next file would be this one again, so repeating a
    /// single video rewinds in place instead of tearing the pipeline down.
    fn sync_loop(&self) {
        if let Some(engine) = &self.engine {
            engine.set_looping(self.playlist.loops_current());
        }
    }

    /// Keep the controls up for a while longer.
    fn activity(&mut self) {
        self.last_activity = Instant::now();
    }

    /// Whether the transport is on screen.
    ///
    /// Also held up while a menu is open, while the pointer rests on the
    /// bottom bar, and while the resume prompt waits for an answer — each is
    /// the user in the middle of using it.
    fn controls_visible(&self) -> bool {
        controls_visible(
            self.engine.is_some(),
            self.paused,
            self.last_activity.elapsed(),
        ) || self.menu.is_some()
            || self.chrome_hovered
            || self.resume_offer.is_some()
    }

    /// How opaque the chrome is right now: 0 is gone (and unmounted), 1 is
    /// fully up.
    fn chrome_alpha(&self) -> f32 {
        self.chrome.interpolate(0.0, 1.0, self.now)
    }

    /// Point the fade at whatever `controls_visible` says now.
    ///
    /// Run after every message, so a pointer movement brings the chrome back
    /// at once rather than on the next tick.
    fn refresh_chrome(&mut self) {
        let now = Instant::now();
        self.now = now;
        let shown = self.controls_visible();
        if shown != self.chrome_shown {
            self.chrome_shown = shown;
            self.chrome.go_mut(shown, now);
        }
    }

    /// What the bottom bar calls the file: its name, without the extension.
    fn media_title(&self) -> String {
        if let Some(name) = self.source().and_then(|source| source.about.name()) {
            return name;
        }
        self.source()
            .map(|source| match &source.location {
                location::Location::File(path) => path
                    .file_stem()
                    .map(|stem| stem.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string()),
                // An address has no extension to take off.
                address => address.label(),
            })
            .unwrap_or_default()
    }

    /// The output devices, read the first time anyone looks.
    ///
    /// Enumerating opens no PCM — it walks ALSA's hint list — but it is still
    /// work nobody who never opens the menu should pay for.
    fn ensure_audio_devices(&mut self) {
        if self.audio_devices.is_empty() {
            self.audio_devices =
                parallax::elements::AlsaSink::enumerate_devices().unwrap_or_default();
        }
    }

    /// Remember where the playing file was left, for the resume prompt.
    ///
    /// Not while the prompt is still asking: the pipeline is held at zero
    /// then, and saving zero would forget the very point on offer.
    fn save_position(&mut self) {
        if self.resume_offer.is_some() {
            return;
        }
        if self.engine.is_none() {
            return;
        }
        if let Some((location, keep)) = self.position_to_save() {
            recent::set_position(&location, keep);
        }
        self.recent = recent::load();
    }

    /// What [`save_position`](Self::save_position) records: where, and the
    /// position worth offering (`None`: nothing to resume). `None` for
    /// what has no position to come back to.
    ///
    /// A file, or a finished recording opened from its service's page
    /// (#505) — seekable in time, like a file. Not a live stream, nor a
    /// playlist's own address, which expires with its token.
    fn position_to_save(&self) -> Option<(Location, Option<u64>)> {
        let engine = self.engine.as_ref()?;
        let location = &engine.source.location;
        if location.path().is_none() && !(location.is_a_recording() && !engine.is_live()) {
            return None;
        }
        let at = self
            .seek
            .target()
            .or_else(|| self.position.to_option().map(|p| p.nanos()));
        let keep = at.and_then(|at| recent::worth_resuming(at, self.duration()));
        Some((location.clone(), keep))
    }

    /// Start playing after the resume seek, now that it has landed.
    fn release_resume(&mut self) {
        self.resume_after = None;
        if let Some(engine) = &self.engine {
            engine.handle().resume();
        }
        self.paused = false;
    }

    /// Hold the new pipeline, seek it to `at`, and start it only once the
    /// seek has landed, so that nothing of the opening is seen or heard. With
    /// `play` false it is not started at all: the seek itself puts the
    /// picture at `at` on screen (#950), which is why it is sent for the very
    /// start too. What cannot be sought stays paused all the same. The resume
    /// prompt and every rebuild go through here (#315).
    fn seek_held(&mut self, at: u64, play: bool) {
        let Some(engine) = &self.engine else {
            return;
        };
        engine.handle().pause();
        self.paused = true;
        if at == 0 && play {
            self.release_resume();
            return;
        }
        self.seek = SeekState {
            pending: Some(at),
            // The place itself, not a keyframe near it (#937): Matroska's is
            // the one after, and a change of language would skip to it.
            accurate: true,
            early: if play {
                Duration::ZERO
            } else {
                self.half_a_frame()
            },
            ..SeekState::default()
        };
        self.dispatch_seek();
        match self.seek.in_flight {
            Some((seqnum, _)) if play => self.resume_after = Some((seqnum, Instant::now())),
            None if play => self.release_resume(),
            _ => {}
        }
    }

    /// `at`, or the picture on screen if that is earlier. The sound may have
    /// run on past the last picture, and a rebuild that stays paused there
    /// would find none to show, end, and open the next film. Not behind HLS,
    /// whose timestamps are not places in the recording, nor for a picture
    /// from before a seek.
    fn up_to_the_picture(&self, at: u64) -> u64 {
        self.picture_at().map_or(at, |shown| at.min(shown))
    }

    /// The time of the picture on screen, if it belongs to where the film is
    /// now, and if it is a place in it.
    fn picture_at(&self) -> Option<u64> {
        let engine = self.engine.as_ref().filter(|e| e.hls.is_none())?;
        let paced = engine.mailbox.last_presented()?;
        let shown = paced.frame.data.metadata().pts.to_option()?;
        (paced.generation == engine.mailbox.generation()).then(|| shown.nanos())
    }

    /// After the end, a seek rebuilds at its target instead of being sent to
    /// a pipeline whose tasks have finished ("this source cannot seek").
    fn restart_if_ended(&mut self, play: bool) -> Task<Message> {
        if !self.ended {
            return Task::none();
        }
        let Some(at) = self.seek.pending.take() else {
            return Task::none();
        };
        self.seek = SeekState::default();
        self.restart_at(at, play)
    }

    /// Rebuild the file that ended, at `at` (#315).
    fn restart_at(&mut self, at: u64, play: bool) -> Task<Message> {
        let Some(index) = self.playlist.current() else {
            return Task::none();
        };
        self.ended = false;
        self.resume_at = Some(ResumeAt { at, play });
        self.play(index)
    }

    /// Read `subtitle` off the interface thread, unless it already is: a
    /// file is parsed, a service's is downloaded first.
    fn load_subtitle(&mut self, subtitle: Subtitle) -> Task<Message> {
        if self.sidecars.contains_key(&subtitle) {
            return Task::none();
        }
        match &subtitle {
            Subtitle::File(path) => {
                let path = path.clone();
                let read = async move {
                    tokio::task::spawn_blocking(move || sidecar::load(&path))
                        .await
                        .unwrap_or_else(|e| Err(format!("the subtitle reader panicked: {e}")))
                };
                Task::perform(read, move |parsed| {
                    Message::SidecarLoaded(subtitle.clone(), parsed)
                })
            }
            Subtitle::Caption(id) => {
                let caption = self
                    .playlist
                    .current_entry()
                    .and_then(|entry| entry.about.captions.iter().find(|c| c.id == *id))
                    .cloned();
                match caption {
                    Some(caption) => Task::perform(caption.load(), move |parsed| {
                        Message::SidecarLoaded(subtitle.clone(), parsed)
                    }),
                    // Asked again, the service no longer has it.
                    None => Task::done(Message::SidecarLoaded(
                        subtitle,
                        Err("The subtitles chosen are not offered any more".into()),
                    )),
                }
            }
        }
    }

    /// The subtitles the service has for what is playing, in the order to
    /// offer them (#930).
    fn captions(&self) -> Vec<&youtube::Caption> {
        self.playlist
            .current_entry()
            .map_or_else(Vec::new, |entry| {
                youtube::in_order_for(&entry.about.captions, &self.stream.languages)
            })
    }

    /// The chapters of what is playing.
    fn chapters(&self) -> &[parallax::elements::demux::Chapter] {
        self.source().map_or(&[], |source| &source.chapters)
    }

    /// The position the interface shows. While a seek is in flight that is
    /// where the transport is *heading*, not where it is: `position()` does
    /// not move until the seek's Segment lands, and a bar that snaps back
    /// under the user's finger is worse than one that leads.
    fn shown_ns(&self) -> u64 {
        let position = self.position.to_option().map_or(0, |p| p.nanos());
        self.seek.target().unwrap_or(position)
    }

    /// The chapter at the position shown; none before the first.
    fn chapter_now(&self) -> Option<usize> {
        let at = ClockTime::from_nanos(self.shown_ns());
        parallax::elements::demux::Chapter::at(self.chapters(), at)
    }

    /// Whether the viewer understands `language`.
    fn understands(&self, language: &str) -> bool {
        self.stream
            .languages
            .iter()
            .any(|tag| stream::same_language(tag, language))
    }

    /// The tracks of `kind` in what is playing.
    fn tracks(&self, kind: engine::TrackKind) -> impl Iterator<Item = &engine::TrackChoice> {
        self.source()
            .into_iter()
            .flat_map(|source| &source.tracks)
            .filter(move |track| track.kind == kind)
    }

    /// The track of `kind` that plays: the one asked for if this file has
    /// it, else its default.
    fn track_in_force(&self, kind: engine::TrackKind) -> Option<u64> {
        let chosen = match kind {
            engine::TrackKind::Video => self.options.video_track,
            engine::TrackKind::Audio => self.options.audio_track,
            engine::TrackKind::Subtitle => self.options.subtitle_track,
        };
        let ids: Vec<u64> = self.tracks(kind).map(|track| track.id).collect();
        let default = self.tracks(kind).find(|track| track.selected);
        current_track(&ids, chosen, default.map(|track| track.id))
    }

    /// The subtitles on screen, if any are chosen.
    fn subtitles_on(&self) -> Option<Shown> {
        let entry = self.playlist.current_entry()?;
        if let Some(own) = &entry.subtitle {
            return Some(Shown::Own(own.clone()));
        }
        // A choice left over from another file is not among this one's.
        let id = self.options.subtitle_track?;
        self.tracks(engine::TrackKind::Subtitle)
            .any(|track| track.id == id)
            .then_some(Shown::Track(id))
    }

    /// Every subtitle there is for what is playing, in the order the menu
    /// lists them: its own tracks, its service's, the files beside it.
    fn subtitles_offered(&self) -> Vec<Shown> {
        let tracks = self
            .tracks(engine::TrackKind::Subtitle)
            .map(|track| Shown::Track(track.id));
        let captions = self
            .captions()
            .into_iter()
            .map(|caption| Shown::Own(Subtitle::Caption(caption.id.clone())));
        let files = self
            .playlist
            .current_entry()
            .into_iter()
            .flat_map(|entry| &entry.sidecars)
            .map(|path| Shown::Own(Subtitle::File(path.clone())));
        tracks.chain(captions).chain(files).collect()
    }

    /// What to call `shown`.
    fn subtitle_label(&self, shown: &Shown) -> String {
        let entry = self.playlist.current_entry();
        match shown {
            Shown::Track(id) => self
                .tracks(engine::TrackKind::Subtitle)
                .find(|track| track.id == *id)
                .map(|track| track.label.clone()),
            Shown::Own(Subtitle::Caption(id)) => entry
                .and_then(|entry| entry.about.captions.iter().find(|c| c.id == *id))
                .map(youtube::Caption::label),
            Shown::Own(Subtitle::File(path)) => Some(sidecar::label(
                path,
                entry.and_then(|entry| entry.location.path()),
            )),
        }
        .unwrap_or_else(|| "on".into())
    }

    /// The message that puts `shown` on screen.
    fn show_subtitles(shown: Shown) -> Message {
        match shown {
            Shown::Track(id) => Message::SelectTrack(engine::TrackKind::Subtitle, id),
            Shown::Own(Subtitle::Caption(id)) => Message::ShowCaption(id),
            Shown::Own(Subtitle::File(path)) => Message::ShowSidecar(path),
        }
    }

    /// The next of the service's subtitles after the one on screen, and off
    /// after the last. Only those in the viewer's languages, where there
    /// are any: a video may have a hundred.
    fn cycle_caption(&mut self) -> Task<Message> {
        let mut offered = self.captions();
        let theirs = |caption: &&youtube::Caption| self.understands(&caption.language);
        if offered.iter().any(theirs) {
            offered.retain(theirs);
        }
        let shown = self
            .playlist
            .current_entry()
            .and_then(|entry| entry.subtitle.as_ref());
        let at = offered
            .iter()
            .position(|c| shown == Some(&Subtitle::Caption(c.id.clone())));
        let next = offered
            .get(at.map_or(0, |at| at + 1))
            .map(|caption| (caption.id.clone(), caption.label()));
        match next {
            Some((id, label)) => {
                self.note(Level::Info, format!("Subtitles: {label}"));
                self.handle(Message::ShowCaption(id))
            }
            None => {
                self.note(Level::Info, "Subtitles: off".to_string());
                self.handle(Message::TrackOff(engine::TrackKind::Subtitle))
            }
        }
    }

    /// Route the subtitle files out of `paths` (#315, #316): attached to the
    /// entry at `target` — the first new film, else the one playing — and
    /// shown. What is left are films.
    fn attach_subtitles(&mut self, paths: Vec<PathBuf>, target: Option<usize>) -> Task<Message> {
        let mut tasks = Vec::new();
        for path in paths {
            let index = target.or(self.playlist.current());
            match index.and_then(|i| self.playlist.entry_mut(i)) {
                Some(entry) => {
                    entry.attach(path.clone());
                    // A container track and a sidecar at once would draw
                    // both; the sidecar is what was just asked for.
                    if self.options.subtitle_track.take().is_some()
                        && index == self.playlist.current()
                    {
                        tasks.push(self.reopen_current());
                    }
                    tasks.push(self.load_subtitle(Subtitle::File(path)));
                }
                None => self.note(
                    Level::Warning,
                    format!("{}: open a video first, then its subtitles", path.display()),
                ),
            }
        }
        Task::batch(tasks)
    }

    fn source(&self) -> Option<&SourceDescription> {
        self.engine.as_ref().map(|e| &e.source)
    }

    /// Whether what is playing is a live stream (#350): no length, nowhere
    /// to seek, and a rate that is the broadcaster's.
    fn live(&self) -> bool {
        self.engine.as_ref().is_some_and(Engine::is_live)
    }

    /// Refuse something a live stream cannot do, saying why. `true` when it
    /// was refused.
    ///
    /// A key that does nothing looks like a broken key; the seek keys on a
    /// live stream would otherwise be exactly that.
    fn refuse_live(&mut self, what: &str) -> bool {
        if !self.live() {
            return false;
        }
        self.note(Level::Info, format!("This is a live stream — {what}"));
        true
    }

    /// The qualities what is playing comes in, for the options menu: a
    /// network stream's variants, or the files a service offers (a Twitch
    /// clip's, #504). Empty for a file, and for a stream that is a single
    /// playlist.
    fn qualities(&self) -> Vec<engine::Quality> {
        let Some(engine) = self.engine.as_ref() else {
            return Vec::new();
        };
        match engine.hls.as_ref() {
            Some(hls) => hls
                .variants()
                .iter()
                .map(|variant| engine::Quality {
                    name: variant.name.clone(),
                    height: variant.resolution.map(|(_, height)| height),
                    playing: variant.selected,
                })
                .collect(),
            None => engine.source.about.qualities.clone(),
        }
    }

    /// The audio renditions a network stream offers — its languages, for
    /// the options menu — with the one playing marked. Empty for a file,
    /// and for a stream whose sound is in its own segments.
    fn audio_renditions(&self) -> &[parallax::elements::streaming::HlsRenditionInfo] {
        self.engine
            .as_ref()
            .and_then(|e| e.hls.as_ref())
            .map_or(&[], |hls| hls.audio_renditions())
    }

    /// Whether the stream is playing at "the best there is" rather than at
    /// a quality somebody picked: nothing was chosen, or Auto was.
    fn quality_is_auto(&self) -> bool {
        let chosen = self
            .playlist
            .current_entry()
            .and_then(|entry| entry.quality.as_deref())
            .or(self.stream.quality.as_deref());
        matches!(chosen, None | Some("best" | "auto" | "source"))
    }

    /// What stands where the seek bar would be on a live stream: that it is
    /// live, and how far behind the broadcaster when the stream says.
    fn live_badge(&self) -> Option<String> {
        let hls = self.engine.as_ref()?.hls.as_ref().filter(|h| h.is_live())?;
        Some(match hls.live_latency() {
            Some(behind) => format!("● LIVE · {:.0} s behind", behind.as_secs_f64()),
            None => "● LIVE".to_string(),
        })
    }

    fn duration(&self) -> ClockTime {
        self.source().map(|s| s.duration).unwrap_or(ClockTime::NONE)
    }

    /// The open file's length in nanoseconds, or zero when it never said.
    fn duration_ns(&self) -> u64 {
        self.duration().to_option().map(|d| d.nanos()).unwrap_or(0)
    }

    /// Decode one seek-bar preview, off the interface's thread (#282).
    ///
    /// The first call for a file also opens the second demuxer and decoder,
    /// which is why this is on `spawn_blocking` and not merely "fast enough":
    /// an MP4 index parse is 100 ms and more.
    fn preview(&mut self, request: thumbnail::Request) -> Task<Message> {
        let thumbnail::Request::Decode { at_ns, generation } = request else {
            return Task::none();
        };
        let Some(path) = self.previews.path().map(PathBuf::from) else {
            return Task::none();
        };
        let slot = self.previews.decoder_slot();

        Task::perform(
            async move {
                tokio::task::spawn_blocking(move || thumbnail::decode(&slot, &path, at_ns))
                    .await
                    .unwrap_or_else(|e| (true, Err(format!("the preview task panicked: {e}"))))
            },
            move |(opened, result)| Message::Previewed(generation, at_ns, opened, result),
        )
    }

    fn mailbox(&self) -> Option<Arc<FrameMailbox>> {
        self.engine.as_ref().map(|e| Arc::clone(&e.mailbox))
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        let task = self.handle(message);
        self.refresh_chrome();
        inhibit::want(self.keeps_screen_awake());
        let position_us = self
            .position
            .to_option()
            .map_or(0, |p| (p.nanos() / 1000) as i64);
        mpris::publish(self.remote_state(), position_us);
        task
    }

    /// Whether a film is actually playing: not paused, not waiting on the
    /// resume prompt, not between files (#312).
    fn keeps_screen_awake(&self) -> bool {
        matches!(self.stage, Stage::Playing) && !self.paused && self.resume_offer.is_none()
    }

    fn handle(&mut self, message: Message) -> Task<Message> {
        // Anything that moves the transport answers the resume prompt as
        // "no, thanks": the user has started using the file. The end and a
        // part of the film are nowhere to go in a file of unknown length:
        // refused below, they answer nothing, or the place would be lost.
        if self.resume_offer.is_some()
            && match message {
                Message::SeekBy(_)
                | Message::SeekFine(_)
                | Message::JumpTo(Edge::Start)
                | Message::StepBy(_) => true,
                Message::JumpTo(Edge::End) | Message::SeekTo(_) => {
                    self.duration().to_option().is_some()
                }
                _ => false,
            }
        {
            self.resume_offer = None;
        }
        match message {
            Message::Enqueue(items) => {
                self.activity();
                // A drop ends the drag: no separate "left" event follows it.
                self.drop_hover = false;
                self.listings += 1;
                list(
                    items,
                    Then::Queue,
                    self.listings,
                    self.stream.sign_in.clone(),
                )
            }
            Message::Open(items) => {
                self.activity();
                self.drop_hover = false;
                // What was opened is what is wanted on screen: the live
                // list's panel, a channel opened from it, steps aside.
                self.following.open = false;
                self.listings += 1;
                list(
                    items,
                    Then::Play,
                    self.listings,
                    self.stream.sign_in.clone(),
                )
            }
            Message::Listed(then, seq, listed) => {
                let mut listed = match listed {
                    Ok(listed) => listed,
                    Err(why) => {
                        self.note(Level::Warning, why);
                        return Task::none();
                    }
                };
                for dir in &listed.empty {
                    self.note(Level::Warning, format!("no videos in {}", dir.display()));
                }
                for list in &listed.empty_lists {
                    self.note(Level::Warning, format!("no videos in {list}"));
                }
                for why in &listed.refused {
                    self.note(Level::Warning, why.clone());
                }
                // The menu offers the rest of the last list opened: a listing
                // that expanded one says what that is, none included, and
                // so does one that hands the rest back. Files alone leave
                // it be.
                if (!listed.lists.is_empty() || listed.more.is_some()) && seq >= self.more_listing {
                    self.more = listed.more.take();
                    self.more_listing = seq;
                }
                let (about, lists) = (
                    std::mem::take(&mut listed.about),
                    std::mem::take(&mut listed.lists),
                );
                let videos = about.len();
                // A slow folder opened first can be listed after a file
                // opened next. What was opened last is what plays; the one
                // it overtook is queued, not lost.
                let opened = match then {
                    Then::Play if seq > self.played_listing => {
                        self.played_listing = seq;
                        self.play_now(listed.items)
                    }
                    Then::Play | Then::Queue => self.enqueue(listed.items),
                };
                // What a list said of its videos, for the queue to show
                // before each is opened; a fresh answer replaces it then.
                self.playlist.describe(about);
                if !lists.is_empty() && videos > 0 {
                    self.note(
                        Level::Info,
                        format!("{videos} videos from {}", lists.join(", ")),
                    );
                }
                opened
            }
            Message::QueueMore => {
                self.activity();
                let Some(more) = self.more.take() else {
                    return Task::none();
                };
                self.listings += 1;
                let seq = self.listings;
                Task::perform(
                    feeds::more(more, self.stream.sign_in.clone()),
                    move |listed| Message::Listed(Then::Queue, seq, Ok(listed)),
                )
            }
            Message::QueueRestOfPlaylist => {
                self.activity();
                let Some(Location::Url(address)) = self
                    .playlist
                    .current_entry()
                    .map(|entry| entry.location.clone())
                else {
                    return Task::none();
                };
                self.listings += 1;
                let seq = self.listings;
                Task::perform(
                    feeds::rest_of(address, self.stream.sign_in.clone()),
                    move |listed| Message::Listed(Then::Queue, seq, Ok(listed)),
                )
            }
            Message::SidecarLoaded(subtitle, parsed) => {
                match parsed {
                    Ok(sidecar) => {
                        tracing::info!("{} cues from {subtitle:?}", sidecar.len());
                        self.sidecars.insert(subtitle, sidecar);
                    }
                    // A missing or malformed sidecar loses the subtitles, not
                    // the film.
                    Err(reason) => {
                        self.note(Level::Warning, reason);
                        if let Some(entry) = self.playlist.current_entry_mut()
                            && entry.subtitle.as_ref() == Some(&subtitle)
                        {
                            entry.subtitle = None;
                        }
                    }
                }
                Task::none()
            }
            Message::ShowSidecar(path) => {
                self.activity();
                self.menu = None;
                self.attach_subtitles(vec![path], None)
            }
            Message::ShowCaption(id) => {
                self.activity();
                let shown = Subtitle::Caption(id);
                if let Some(entry) = self.playlist.current_entry_mut() {
                    entry.subtitle = Some(shown.clone());
                }
                self.load_subtitle(shown)
            }
            Message::LoadSubtitles => {
                self.menu = None;
                Task::perform(dialog::open_subtitles(), Message::SubtitlesChosen)
            }
            Message::SubtitlesChosen(result) => match result {
                Ok(paths) => self.attach_subtitles(paths, None),
                Err(reason) => {
                    self.note(Level::Warning, reason);
                    Task::none()
                }
            },
            Message::PlayIndex(index) => {
                self.activity();
                self.failures = 0;
                self.open(index)
            }
            Message::Remove(index) => {
                self.activity();
                let removed_current = self.playlist.remove(index);
                self.sync_loop();
                if removed_current {
                    // What was playing is gone; stop rather than jump to
                    // whatever slid into its index.
                    self.stop_playback()
                } else {
                    Task::none()
                }
            }
            Message::Next => {
                self.activity();
                self.failures = 0;
                match self.playlist.next() {
                    Some(index) => self.open(index),
                    None => Task::none(),
                }
            }
            Message::Previous => {
                self.activity();
                self.failures = 0;
                match self.playlist.previous() {
                    Some(index) => self.open(index),
                    None => Task::none(),
                }
            }
            Message::Turn | Message::ToggleZoom | Message::CycleAspect if self.engine.is_none() => {
                Task::none()
            }
            Message::Turn => {
                self.activity();
                self.adjust_view(|view| {
                    view.turn = view.turn.then(parallax::format::Rotation::Cw90);
                });
                self.flash(match self.view.turn.degrees() {
                    0 => "Not turned".to_string(),
                    degrees => format!("Turned {degrees}°"),
                });
                Task::none()
            }
            Message::ToggleZoom => {
                use parallax::video::fit::Zoom;
                self.activity();
                self.adjust_view(|view| {
                    view.zoom = match view.zoom {
                        Zoom::Fit => Zoom::Fill,
                        Zoom::Fill => Zoom::Fit,
                    };
                });
                self.flash(match self.view.zoom {
                    Zoom::Fit => "Whole picture",
                    Zoom::Fill => "Fill the window",
                });
                Task::none()
            }
            Message::CycleAspect => {
                self.activity();
                self.adjust_view(|view| view.aspect = next_aspect(view.aspect));
                self.flash(match self.view.aspect {
                    None => "Shape: as the film says".to_string(),
                    Some((235, 100)) => "Shape: 2.35:1".to_string(),
                    Some((w, h)) => format!("Shape: {w}:{h}"),
                });
                Task::none()
            }
            Message::LoopMark => {
                self.activity();
                self.loop_mark();
                self.restart_if_ended(true)
            }
            Message::CycleRepeat => {
                self.activity();
                self.playlist.repeat = self.playlist.repeat.next();
                self.sync_loop();
                self.flash(self.playlist.repeat.label());
                Task::none()
            }
            Message::TogglePlaylist => {
                self.activity();
                self.show_playlist = !self.show_playlist;
                Task::none()
            }
            Message::SelectQuality(name) => {
                self.activity();
                self.menu = None;
                // A different quality is a different playlist, possibly a
                // different codec: a rebuild, like a track change (#278).
                // The choice is this entry's and goes no further — a
                // variant's name is one stream's own word for it. "Auto" is
                // written down as `best` rather than as nothing, so that it
                // also undoes a `--quality` given on the command line.
                if let Some(entry) = self.playlist.current_entry_mut() {
                    entry.quality = Some(name.unwrap_or_else(|| "best".into()));
                }
                self.reopen_current()
            }
            Message::SelectAudio(name) => {
                self.activity();
                self.menu = None;
                // Another rendition is another lane of downloads beside the
                // picture: a rebuild, as a quality change is, and the
                // entry's choice for the same reason — a rendition's name
                // is one stream's own word for it.
                if let Some(entry) = self.playlist.current_entry_mut() {
                    entry.audio = Some(name);
                }
                self.reopen_current()
            }
            Message::NewWindow => {
                self.activity();
                if let Err(e) = instance::open_window() {
                    self.note(Level::Error, format!("Could not open a new window: {e}"));
                }
                Task::none()
            }
            Message::OpenLocation => {
                self.activity();
                self.menu = None;
                self.languages_input = None;
                self.location_input = match self.location_input {
                    Some(_) => None,
                    None => Some(String::new()),
                };
                match self.location_input {
                    Some(_) => iced::widget::operation::focus(ui::LOCATION_INPUT),
                    None => Task::none(),
                }
            }
            Message::Paste => {
                self.activity();
                self.menu = None;
                iced::clipboard::read().map(Message::Pasted)
            }
            Message::Pasted(text) => match text.as_deref().and_then(pasted_location) {
                Some(location) => self.handle(Message::Open(vec![location])),
                // Without quoting it: a clipboard may hold a password.
                None => {
                    self.note(
                        Level::Info,
                        "The clipboard holds no address or file to open",
                    );
                    Task::none()
                }
            },
            Message::LocationEdited(text) => {
                if self.location_input.is_some() {
                    self.location_input = Some(text);
                }
                Task::none()
            }
            Message::LocationSubmitted => {
                let Some(text) = self.location_input.take() else {
                    return Task::none();
                };
                match typed_location(&text) {
                    Some(location) => self.handle(Message::Open(vec![location])),
                    None => Task::none(),
                }
            }
            Message::EditLanguages => {
                self.activity();
                self.menu = None;
                self.location_input = None;
                self.languages_input = match self.languages_input {
                    Some(_) => None,
                    None => Some(self.languages.join(", ")),
                };
                match self.languages_input {
                    Some(_) => iced::widget::operation::focus(ui::LANGUAGES_INPUT),
                    None => Task::none(),
                }
            }
            Message::LanguagesEdited(text) => {
                if self.languages_input.is_some() {
                    self.languages_input = Some(text);
                }
                Task::none()
            }
            Message::LanguagesSubmitted => {
                let Some(text) = self.languages_input.as_deref() else {
                    return Task::none();
                };
                match stream::read_languages(text) {
                    Ok(languages) => {
                        self.languages_input = None;
                        // What was just typed is what is wanted now, over
                        // the command line's, as a sign-in chosen in the
                        // Accounts panel is.
                        self.stream.languages =
                            stream::languages_in_use([&languages, &self.audio_lang]);
                        self.languages = languages;
                        self.remember_settings(true);
                    }
                    // The line stays up, to be put right.
                    Err(why) => self.note(Level::Warning, why),
                }
                Task::none()
            }
            Message::SelectTrack(kind, id) => {
                self.activity();
                let slot = match kind {
                    engine::TrackKind::Video => &mut self.options.video_track,
                    engine::TrackKind::Audio => &mut self.options.audio_track,
                    engine::TrackKind::Subtitle => &mut self.options.subtitle_track,
                };
                // Choosing the track already playing turns it off, which is
                // how "no subtitles" is reachable without a separate control.
                *slot = if *slot == Some(id) { None } else { Some(id) };
                if kind == engine::TrackKind::Subtitle
                    && let Some(entry) = self.playlist.current_entry_mut()
                {
                    entry.subtitle = None;
                }
                self.reopen_current()
            }
            Message::CycleTrack(kind) => {
                self.activity();
                // A stream's languages are its audio renditions, not tracks
                // of its transport stream: `a` goes round those, as the
                // menu offers them.
                let renditions = self.audio_renditions();
                if kind == engine::TrackKind::Audio && renditions.len() >= 2 {
                    let playing = renditions.iter().position(|r| r.selected);
                    let next = playing.map_or(0, |i| (i + 1) % renditions.len());
                    let name = renditions[next].name.clone();
                    self.note(Level::Info, format!("Audio: {name}"));
                    return self.handle(Message::SelectAudio(name));
                }
                if kind == engine::TrackKind::Subtitle && !self.captions().is_empty() {
                    return self.cycle_caption();
                }
                let Some(source) = self.source() else {
                    return Task::none();
                };
                let tracks: Vec<(u64, String)> = source
                    .tracks
                    .iter()
                    .filter(|t| t.kind == kind)
                    .map(|t| (t.id, t.label.clone()))
                    .collect();
                let ids: Vec<u64> = tracks.iter().map(|(id, _)| *id).collect();
                let (ends_off, what) = match kind {
                    engine::TrackKind::Audio => (false, "Audio"),
                    engine::TrackKind::Subtitle => (true, "Subtitles"),
                    engine::TrackKind::Video => return Task::none(),
                };
                let current = self.track_in_force(kind);
                match next_track(&ids, current, ends_off) {
                    None => {
                        let why = match (kind, ids.len()) {
                            (engine::TrackKind::Subtitle, _) => "No subtitle tracks in this file",
                            (_, 0) => "No audio tracks in this file",
                            _ => "This file has one audio track",
                        };
                        self.note(Level::Info, why.to_string());
                        Task::none()
                    }
                    Some(None) => {
                        self.note(Level::Info, format!("{what}: off"));
                        self.handle(Message::TrackOff(kind))
                    }
                    Some(Some(id)) => {
                        let label = tracks
                            .iter()
                            .find(|(track, _)| *track == id)
                            .map_or_else(String::new, |(_, label)| label.clone());
                        self.note(Level::Info, format!("{what}: {label}"));
                        self.handle(Message::SelectTrack(kind, id))
                    }
                }
            }
            Message::TrackOff(kind) => {
                self.activity();
                if kind == engine::TrackKind::Subtitle
                    && let Some(on) = self.subtitles_on()
                    && let Some(entry) = self.playlist.current_entry_mut()
                {
                    entry.last_subtitles = Some(on);
                }
                let slot = match kind {
                    engine::TrackKind::Video => &mut self.options.video_track,
                    engine::TrackKind::Audio => &mut self.options.audio_track,
                    engine::TrackKind::Subtitle => &mut self.options.subtitle_track,
                };
                let had_track = slot.take().is_some();
                if kind == engine::TrackKind::Subtitle
                    && let Some(entry) = self.playlist.current_entry_mut()
                {
                    entry.subtitle = None;
                }
                if !had_track {
                    return Task::none();
                }
                self.reopen_current()
            }
            Message::AudioDevice(device) => {
                self.activity();
                if self.options.audio_device == device {
                    return Task::none();
                }
                self.options.audio_device = device;
                // The graph has no dynamic re-link, and an ALSA sink is
                // opened once for a fixed device — so this is a rebuild, and
                // it resumes where it was rather than starting the file over.
                self.reopen_current()
            }
            Message::TornDown => self.torn_down(),
            Message::Probed(seq, result) => self.build(seq, result),
            Message::Tick => {
                self.remember_settings(false);
                // A crash or a logout used to lose where the film was: the
                // position was written only on quit or on a switch (#317).
                if matches!(self.stage, Stage::Playing)
                    && !self.paused
                    && self.position_saved.elapsed() >= POSITION_SAVE_EVERY
                {
                    self.position_saved = Instant::now();
                    self.save_position();
                }
                let task = self.poll();
                if self.deadline.is_some_and(|at| Instant::now() >= at) {
                    self.report();
                    dnd::shutdown();
                    return iced::exit();
                }
                Task::batch([task, self.ask_following_if_due()])
            }
            // The subscription's only job is to wake an interface that had
            // nothing queued; the widget reads the mailbox itself.
            Message::Frame => Task::none(),
            Message::TogglePause => {
                self.activity();
                if self.resume_offer.is_some() {
                    return self.handle(Message::Resume(false));
                }
                if self.ended {
                    let at = self.broke_at.map_or(0, |at| at.nanos());
                    return self.restart_at(at, true);
                }
                if let Some(engine) = &self.engine {
                    if self.paused {
                        engine.handle().resume();
                    } else {
                        engine.handle().pause();
                    }
                    self.paused = !self.paused;
                }
                Task::none()
            }
            Message::SeekFine(secs) => {
                self.activity();
                self.seek_relative(secs);
                // Only a seek that was aimed: on a live stream there is none.
                if self.seek.pending.is_some() {
                    self.seek.accurate = true;
                }
                self.restart_if_ended(true)
            }
            Message::JumpTo(edge) => {
                self.activity();
                self.jump_to(edge)
            }
            Message::ToChapter(index) => {
                self.activity();
                self.go_to_chapter(index)
            }
            Message::Chapter(forward) => {
                self.activity();
                self.chapter_step(forward)
            }
            Message::VideoPressed => {
                self.activity();
                self.clicks += 1;
                self.pending_click = Some(self.clicks);
                let press = self.clicks;
                Task::perform(tokio::time::sleep(DOUBLE_CLICK), move |()| {
                    Message::ClickSettled(press)
                })
            }
            Message::ClickSettled(press) => {
                if self.pending_click != Some(press) {
                    return Task::none();
                }
                self.pending_click = None;
                self.handle(Message::TogglePause)
            }
            Message::VideoDoubleClicked => {
                // Both presses were half of this: neither is a pause.
                self.pending_click = None;
                self.handle(Message::ToggleFullscreen)
            }
            Message::ToggleAbout => {
                self.activity();
                self.show_about = !self.show_about;
                // One sheet at a time: Escape closes what is on screen.
                self.show_shortcuts &= !self.show_about;
                self.accounts.open &= !self.show_about;
                self.following.open &= !self.show_about;
                Task::none()
            }
            Message::ToggleAccounts => self.toggle_accounts(),
            Message::BrowsersFound(browsers) => {
                self.accounts.browsers = browsers;
                Task::none()
            }
            Message::ToggleFollowing => self.toggle_following(),
            Message::Following(serial, answer) => {
                self.following_answered(serial, answer);
                Task::none()
            }
            Message::SignInWith(sign_in) => self.sign_in_with(sign_in),
            Message::PickCookies => {
                self.activity();
                Task::perform(dialog::open_cookies(), Message::CookiesChosen)
            }
            Message::CookiesChosen(Ok(paths)) => match paths.into_iter().next() {
                Some(path) => match signin::SignIn::cookies(path) {
                    Ok(sign_in) => self.sign_in_with(Some(sign_in)),
                    Err(why) => {
                        self.note(Level::Warning, why);
                        Task::none()
                    }
                },
                None => Task::none(),
            },
            Message::CookiesChosen(Err(reason)) => {
                self.note(Level::Warning, reason);
                Task::none()
            }
            Message::CheckSignIn => {
                self.activity();
                self.check_sign_in()
            }
            Message::SignInChecked(serial, result) => {
                self.sign_in_checked(serial, result);
                Task::none()
            }
            Message::TwitchSignIn => self.sign_in_to_twitch(),
            Message::TwitchSignedIn(serial, result) => {
                self.twitch_signed_in(serial, result);
                Task::none()
            }
            Message::TwitchSignOut => self.sign_out_of_twitch(),
            Message::TwitchSignedOut(serial, result) => {
                self.twitch_signed_out(serial, result);
                Task::none()
            }
            Message::SeekBy(secs) => {
                self.activity();
                self.seek_relative(secs);
                self.restart_if_ended(true)
            }
            Message::StepBy(frames) => {
                self.activity();
                if self.ended {
                    // What is over cannot be wound back if it was live.
                    if self.refuse_live("it cannot be stepped through") {
                        return Task::none();
                    }
                    // A step is a paused gesture, after the end too.
                    let Some(frame) = self
                        .source()
                        .and_then(|s| s.video.as_ref())
                        .and_then(|v| v.frame_duration())
                    else {
                        return Task::none();
                    };
                    let target =
                        step_target(self.step_origin(frames), frame, frames, self.duration());
                    return self.restart_at(self.up_to_the_picture(target), false);
                }
                self.step(frames)
            }
            Message::SeekTo(fraction) => {
                self.activity();
                // Said for the digits: the bar is not there to drag on a
                // live stream, nor without a length.
                if self.engine.is_none() || self.refuse_live("there is no part of it to go to") {
                    return Task::none();
                }
                let Some(total) = self.duration().to_option() else {
                    self.note(Level::Warning, "this file does not state its length");
                    return Task::none();
                };
                let target = (fraction.clamp(0.0, 1.0) as f64 * total.nanos() as f64) as u64;
                self.aim(target);
                self.restart_if_ended(true)
            }
            Message::VolumeTo(db) => {
                self.activity();
                self.volume_db = db.clamp(-40.0, 6.0);
                self.muted = false;
                self.apply_volume();
                Task::none()
            }
            Message::Activity => {
                self.activity();
                Task::none()
            }
            Message::VolumeBy(delta) => {
                self.activity();
                self.volume_db = (self.volume_db + delta).clamp(-40.0, 6.0);
                // Reaching for the volume always unmutes: the user wants to
                // hear it.
                self.muted = false;
                self.apply_volume();
                self.flash_volume();
                Task::none()
            }
            Message::ToggleMute => {
                self.activity();
                self.muted = !self.muted;
                self.apply_volume();
                self.flash_volume();
                Task::none()
            }
            Message::ToggleFullscreen => {
                self.activity();
                self.fullscreen = !self.fullscreen;
                let mode = if self.fullscreen {
                    iced::window::Mode::Fullscreen
                } else {
                    iced::window::Mode::Windowed
                };
                iced::window::latest().and_then(move |id| iced::window::set_mode(id, mode))
            }
            Message::CycleSpeed => {
                self.activity();
                self.set_speed(seeking::next_speed(self.speed));
                Task::none()
            }
            Message::SpeedTo(rate) => {
                self.activity();
                self.set_speed(rate);
                Task::none()
            }
            Message::OpenDialog => {
                self.activity();
                Task::perform(dialog::open_files(), |result| match result {
                    Ok(paths) => Message::Open(paths.into_iter().map(Location::from).collect()),
                    // The portal is missing or the user cancelled; either way
                    // there is nothing to open and something to say.
                    Err(reason) => Message::DialogFailed(reason),
                })
            }
            Message::DialogFailed(reason) => {
                self.note(Level::Warning, reason);
                Task::none()
            }
            Message::Escape => {
                self.activity();
                // The nearest thing first: an open menu, then the shortcuts
                // sheet, then fullscreen — and only then the window itself.
                if self.location_input.take().is_some() || self.languages_input.take().is_some() {
                    return Task::none();
                }
                if let Some(Menu::Options(page)) = self.menu
                    && page.parent().is_some()
                {
                    return self.handle(Message::MenuBack);
                }
                if self.menu.take().is_some() {
                    return Task::none();
                }
                if self.show_shortcuts {
                    self.show_shortcuts = false;
                    return Task::none();
                }
                if self.show_about {
                    self.show_about = false;
                    return Task::none();
                }
                if self.accounts.open {
                    self.accounts.open = false;
                    return Task::none();
                }
                if self.following.open {
                    self.following.open = false;
                    return Task::none();
                }
                if self.fullscreen {
                    return self.handle(Message::ToggleFullscreen);
                }
                // After the end there is a nearer thing than the window: the
                // start page, with the recent files (#315).
                if self.ended {
                    return self.stop_playback();
                }
                // And never the window itself (#325): Escape is how one backs
                // out of something, and with nothing left to back out of a
                // stray press must not close the film. `q` and Ctrl+Q quit.
                Task::none()
            }
            Message::ToggleStats => {
                self.activity();
                self.show_stats = !self.show_stats;
                // Ask once, the first time anyone looks. It is a round trip
                // through the runtime, and a player that never opens the
                // panel should never pay for it.
                if self.show_stats && self.diagnostics.graphics.is_none() {
                    return iced::system::information()
                        .map(|info| Message::Graphics(Box::new(info)));
                }
                Task::none()
            }
            Message::Graphics(info) => {
                self.diagnostics.graphics =
                    Some((info.graphics_adapter.clone(), info.graphics_backend.clone()));
                Task::none()
            }
            Message::DumpGraph => {
                self.activity();
                self.dump_graph();
                Task::none()
            }
            Message::SubtitleSize(delta) => {
                self.activity();
                self.subtitle_size = (self.subtitle_size + delta).clamp(12.0, 64.0);
                self.flash(format!("Subtitle size {:.0}", self.subtitle_size));
                Task::none()
            }
            Message::ScrubHover(x) => {
                // Counts as activity: the controls auto-hide on a timer, and a
                // bar that vanished from under the cursor the user is aiming
                // with would take the preview with it. A still cursor produces
                // no events, so this cannot hold them open by itself.
                self.activity();
                let request = self.previews.hover(x, self.duration_ns());
                self.preview(request)
            }
            Message::ScrubLeave => {
                self.previews.leave();
                Task::none()
            }
            Message::ScrubberSized(size) => {
                self.previews.set_bar_width(size.width);
                Task::none()
            }
            Message::Previewed(generation, at_ns, opened, result) => {
                if let Err(why) = &result {
                    tracing::debug!("preview at {at_ns} ns failed: {why}");
                }
                let next = self.previews.finished(generation, at_ns, result, opened);
                self.preview(next)
            }
            Message::Snapshot => {
                self.activity();
                self.snapshot()
            }
            Message::Snapshotted(result) => {
                match result {
                    Ok(path) => self.note(Level::Info, format!("saved {}", path.display())),
                    Err(e) => self.note(Level::Warning, e),
                }
                Task::none()
            }
            Message::Dismiss(index) => {
                self.activity();
                if index < self.notices.len() {
                    self.notices.remove(index);
                }
                Task::none()
            }
            Message::Animate(at) => {
                self.now = at;
                Task::none()
            }
            Message::OpenMenu(menu) => {
                self.activity();
                // ⚙ closes its menu from any page of it.
                let open = match (self.menu, menu) {
                    (Some(Menu::Options(_)), Menu::Options(_)) => true,
                    (open, menu) => open == Some(menu),
                };
                if open {
                    self.menu = None;
                } else {
                    if matches!(menu, Menu::Options(_)) {
                        self.ensure_audio_devices();
                    }
                    self.menu = Some(menu);
                }
                self.menu_cursor = None;
                match self.menu {
                    Some(Menu::Options(page)) => self.scroll_page(page),
                    _ => Task::none(),
                }
            }
            Message::MenuMove(by) => {
                self.activity();
                let on = self.menu_row();
                self.menu_go(|rows| match on {
                    Some(row) => (row as i64 + by as i64).rem_euclid(rows as i64) as usize,
                    // Into the menu from outside it: ↓ starts at the top,
                    // ↑ at the bottom.
                    None if by >= 0 => 0,
                    None => rows - 1,
                })
            }
            Message::MenuEdge(edge) => {
                self.activity();
                self.menu_go(|rows| match edge {
                    Edge::Start => 0,
                    Edge::End => rows - 1,
                })
            }
            Message::MenuActivate => {
                self.activity();
                let chosen = self
                    .menu
                    .zip(self.menu_row())
                    .and_then(|(menu, row)| ui::menu_actions(self, menu).into_iter().nth(row));
                match chosen {
                    // The keyboard goes with it, onto what is in force.
                    Some(Message::OpenPage(page)) => {
                        self.menu = Some(Menu::Options(page));
                        match (page, self.chapter_now()) {
                            (Page::Chapters, now) => self.menu_go(|_| now.unwrap_or(0)),
                            _ => self.menu_light(|row| matches!(row, Message::CloseMenu)),
                        }
                    }
                    Some(message) => self.handle(message),
                    None => Task::none(),
                }
            }
            Message::MenuInto => {
                self.activity();
                let opens = self
                    .menu
                    .zip(self.menu_row())
                    .and_then(|(menu, row)| ui::menu_actions(self, menu).into_iter().nth(row));
                match opens {
                    Some(Message::OpenPage(_)) => self.handle(Message::MenuActivate),
                    _ => Task::none(),
                }
            }
            Message::MenuBack => {
                self.activity();
                let Some(Menu::Options(page)) = self.menu else {
                    return Task::none();
                };
                let Some(parent) = page.parent() else {
                    return Task::none();
                };
                // Onto the row it was opened from.
                self.menu = Some(Menu::Options(parent));
                self.menu_light(|row| matches!(row, Message::OpenPage(to) if *to == page))
            }
            Message::OpenPage(page) => {
                self.activity();
                self.menu = Some(Menu::Options(page));
                self.menu_cursor = None;
                self.scroll_page(page)
            }
            Message::ToggleSubtitles => {
                self.activity();
                if self.subtitles_on().is_some() {
                    self.flash("Subtitles: off");
                    return self.handle(Message::TrackOff(engine::TrackKind::Subtitle));
                }
                let mut offered = self.subtitles_offered();
                let last = self
                    .playlist
                    .current_entry()
                    .and_then(|entry| entry.last_subtitles.as_ref())
                    .and_then(|last| offered.iter().position(|shown| shown == last));
                if offered.is_empty() {
                    return Task::none();
                }
                let shown = offered.swap_remove(last.unwrap_or(0));
                self.flash(format!("Subtitles: {}", self.subtitle_label(&shown)));
                self.handle(Self::show_subtitles(shown))
            }
            Message::CloseMenu => {
                self.activity();
                self.menu = None;
                Task::none()
            }
            Message::FromMenu(message) => {
                self.menu = None;
                self.handle(*message)
            }
            Message::ChromeHover(over) => {
                self.chrome_hovered = over;
                self.activity();
                Task::none()
            }
            Message::ToggleRemaining => {
                self.activity();
                self.show_remaining = !self.show_remaining;
                Task::none()
            }
            Message::WindowDrag => iced::window::latest().and_then(iced::window::drag),
            Message::WindowResize(direction) => {
                iced::window::latest().and_then(move |id| iced::window::drag_resize(id, direction))
            }
            Message::ToggleMaximize => {
                iced::window::latest().and_then(iced::window::toggle_maximize)
            }
            // The desktop's own menu where there is a way to ask for it.
            // winit can ask on Wayland only: on X11 the call does nothing,
            // so the player draws the menu itself (#325).
            Message::WindowMenu if self.wayland.is_some() => {
                iced::window::latest().and_then(iced::window::show_system_menu)
            }
            Message::WindowMenu => self.handle(Message::OpenMenu(Menu::Window)),
            Message::WindowMinimize => {
                iced::window::latest().and_then(|id| iced::window::minimize(id, true))
            }
            Message::Resized(size) => {
                self.window_size = size;
                // Fullscreen is not a size to come back to.
                if !self.fullscreen {
                    self.windowed_size = Some(size);
                }
                Task::none()
            }
            Message::WindowOpened(size) => {
                self.window_size = size;
                wayland_display()
            }
            Message::WaylandDisplay(display) => {
                self.wayland = display;
                Task::none()
            }
            // Best effort: Wayland compositors refuse focus to a window that
            // asks for it unprompted, and show it as wanting attention.
            Message::Raise => iced::window::latest().and_then(iced::window::gain_focus),
            Message::Remote(command) => self.remote(command),
            Message::ToggleShortcuts => {
                self.activity();
                self.show_shortcuts = !self.show_shortcuts;
                self.show_about &= !self.show_shortcuts;
                self.accounts.open &= !self.show_shortcuts;
                self.following.open &= !self.show_shortcuts;
                Task::none()
            }
            Message::DropHover(over) => {
                self.drop_hover = over;
                Task::none()
            }
            Message::ShowInFiles => {
                self.activity();
                let Some(path) = self
                    .source()
                    .and_then(|s| s.location.path().map(PathBuf::from))
                else {
                    return Task::none();
                };
                Task::perform(dialog::show_in_files(path), Message::ShownInFiles)
            }
            Message::ShownInFiles(result) => {
                if let Err(reason) = result {
                    self.note(Level::Warning, reason);
                }
                Task::none()
            }
            Message::Resume(from_there) => {
                self.activity();
                let Some(at) = self.resume_offer.take() else {
                    return Task::none();
                };
                // The run failed while the question was up.
                if self.ended {
                    return self.restart_at(if from_there { at } else { 0 }, true);
                }
                if from_there {
                    // Seek while still held, and play once it lands: resuming
                    // first would play the opening of the file for as long as
                    // the seek takes to reach the demuxer.
                    self.seek_held(at, true);
                } else {
                    self.release_resume();
                }
                Task::none()
            }
            Message::Quit => {
                self.save_position();
                self.remember_settings(true);
                // While the window's display is still there to let go of.
                dnd::shutdown();
                iced::exit()
            }
        }
    }

    /// Say something, keeping the last few.
    fn note(&mut self, level: Level, text: impl Into<String>) {
        let text = text.into();
        let at = Instant::now();
        // A stream that repeats itself should not fill the screen with the
        // same sentence.
        if self.notices.back().is_some_and(|last| last.text == text) {
            if let Some(last) = self.notices.back_mut() {
                last.at = at;
            }
            return;
        }
        self.notices.push_back(Notice { text, level, at });
        while self.notices.len() > NOTICE_LIMIT {
            self.notices.pop_front();
        }
    }

    fn expire_notices(&mut self) {
        let now = Instant::now();
        self.notices.retain(|notice| {
            !notice_expired(notice.level, now.saturating_duration_since(notice.at))
        });
    }

    fn apply_volume(&self) {
        if let Some(engine) = &self.engine {
            self.apply_volume_to(engine);
        }
    }

    fn apply_volume_to(&self, engine: &Engine) {
        engine.set_volume(volume_factor(self.muted, self.volume_db));
    }

    fn view(&self) -> Element<'_, Message> {
        let video: Element<'_, Message> = match self.mailbox() {
            Some(mailbox) => {
                iced::widget::shader(parallax_iced::VideoView::new(mailbox).with_adjust(self.view))
                    .width(iced::Fill)
                    .height(iced::Fill)
                    .into()
            }
            None => center(ui::welcome(self)).into(),
        };

        let video = iced::widget::mouse_area(video)
            .on_move(|_| Message::Activity)
            .on_press(Message::VideoPressed)
            .on_double_click(Message::VideoDoubleClicked)
            .on_scroll(|delta| Message::VolumeBy(volume_step(delta)))
            // The pointer goes away with the chrome, under the same rule:
            // both are things that are not the film. `MouseArea` only
            // overrides an interaction the content reported as `None`, which
            // is what `shader` reports, so the video surface is the only
            // place this applies — a button still shows a pointer.
            .interaction(if self.chrome_shown {
                iced::mouse::Interaction::None
            } else {
                iced::mouse::Interaction::Hidden
            });

        // Black behind a film; the desktop's dark grey behind the start page,
        // which is a window like any other rather than a screen.
        let backdrop = if self.engine.is_some() {
            iced::Color::BLACK
        } else {
            iced::Color::from_rgb8(0x1e, 0x1e, 0x20)
        };
        let mut layers = stack![
            container(video)
                .width(iced::Fill)
                .height(iced::Fill)
                .style(move |_| container::background(backdrop)),
        ];
        // Subtitles sit above the picture and *below* the transport, so a cue
        // can never occlude the controls (#279). Mounted only when a cue is
        // actually on screen: `ui.rs`'s rule is that the overlay is unmounted
        // rather than transparent, because every redraw runs full layout and
        // text shaping at the frame rate.
        if !self.cues.is_empty() {
            layers = layers.push(ui::subtitles(self));
        }
        layers.push(ui::overlay(self)).into()
    }

    /// Change how the picture is shown, for the film that is playing.
    fn adjust_view(&mut self, change: impl FnOnce(&mut parallax::video::fit::ViewAdjust)) {
        change(&mut self.view);
        self.view_of = self.playlist.current_entry().map(|e| e.location.clone());
    }

    /// The row the keyboard is on in the menu that is open.
    fn menu_row(&self) -> Option<usize> {
        let (of, row) = self.menu_cursor?;
        (Some(of) == self.menu).then_some(row)
    }

    /// Put the keyboard on the first row `wanted` picks out, else on the
    /// first there is.
    fn menu_light(&mut self, wanted: impl Fn(&Message) -> bool) -> Task<Message> {
        let row = self
            .menu
            .and_then(|menu| ui::menu_actions(self, menu).iter().position(wanted));
        self.menu_go(|_| row.unwrap_or(0))
    }

    /// Put the keyboard on the row `pick` chooses out of the open menu's
    /// rows, and bring that row into view.
    fn menu_go(&mut self, pick: impl FnOnce(usize) -> usize) -> Task<Message> {
        let Some(menu) = self.menu else {
            return Task::none();
        };
        let rows = ui::menu_actions(self, menu).len();
        if rows == 0 {
            return Task::none();
        }
        let row = pick(rows).min(rows - 1);
        self.menu_cursor = Some((menu, row));
        if !matches!(menu, Menu::Options(_)) {
            return Task::none();
        }
        Self::scroll_to_row(row, rows)
    }

    /// Bring a row of the ⚙ menu's list into view. Rows are near enough one
    /// height that the row's place in the list is its place in the scroll.
    fn scroll_to_row(row: usize, rows: usize) -> Task<Message> {
        let y = if rows > 1 {
            row as f32 / (rows - 1) as f32
        } else {
            0.0
        };
        iced::widget::operation::snap_to(
            ui::OPTIONS_LIST,
            iced::widget::scrollable::RelativeOffset { x: 0.0, y },
        )
    }

    /// Where a page opened with the pointer starts: at its top — the pages
    /// share one list, which would open where the last one was left — but
    /// the chapters at the one playing.
    fn scroll_page(&self, page: Page) -> Task<Message> {
        match (page, self.chapter_now()) {
            (Page::Chapters, Some(now)) => Self::scroll_to_row(now, self.chapters().len()),
            _ => Self::scroll_to_row(0, 1),
        }
    }

    fn subscription(&self) -> Subscription<Message> {
        let mut subs = vec![
            // Always, whatever is on screen: the welcome screen's live list
            // is asked for from it (#509), as is the saved position. Slowing
            // it when idle must keep one a minute (`following::EVERY`).
            iced::time::every(TICK).map(|_| Message::Tick),
            keyboard::listen()
                .with((
                    self.location_input.is_some() || self.languages_input.is_some(),
                    matches!(
                        self.menu,
                        Some(Menu::Options(_) | Menu::Main | Menu::Window)
                    ),
                ))
                .filter_map(|((typing, in_menu), event)| key_pressed(event, typing, in_menu)),
            // The window manager's close (Alt+F4, the dock) goes through the
            // same exit as `q`, so the position is saved on the way out and
            // `dnd::shutdown` runs (#417).
            iced::window::close_requests().map(|_| Message::Quit),
        ];
        // Frames only while the chrome is actually fading: the fade is the
        // one thing that needs redraws the video does not already cause.
        if self.chrome.is_animating(self.now) {
            subs.push(iced::window::frames().map(Message::Animate));
        }
        // Only while there is a stream: the recipe is keyed on the mailbox's
        // id, so a rebuild swaps it and frames from the old file cannot reach
        // the new interface.
        // Files dropped onto the window. Iced emits one event per file, so a
        // multi-file drop enqueues naturally.
        //
        // winit delivers these on X11 only — `window::Event::FileDropped`
        // says so in its own documentation, and this player enables both
        // backends — so Wayland drops come from `dnd.rs` below.
        subs.push(iced::window::events().filter_map(|(_, event)| match event {
            iced::window::Event::FileDropped(path) => Some(Message::Open(vec![path.into()])),
            iced::window::Event::FileHovered(_) => Some(Message::DropHover(true)),
            iced::window::Event::FilesHoveredLeft => Some(Message::DropHover(false)),
            iced::window::Event::Opened { size, .. } => Some(Message::WindowOpened(size)),
            iced::window::Event::Resized(size) => Some(Message::Resized(size)),
            _ => None,
        }));
        // ...and on Wayland, where winit delivers none, our own listener.
        if let Some(display) = self.wayland {
            subs.push(
                Subscription::run_with(display, dnd::events).map(|event| match event {
                    dnd::DragEvent::Hover(over) => Message::DropHover(over),
                    dnd::DragEvent::Dropped(files) => Message::Open(files),
                }),
            );
        }

        if let Some(mailbox) = self.mailbox() {
            subs.push(parallax_iced::frames(mailbox).map(|_| Message::Frame));
        }
        // Files another launch handed over (#313). Ends at once in a player
        // that is not the session's instance.
        subs.push(
            Subscription::run(instance::requests).map(|request| match request {
                instance::Request::Open(files) => Message::Open(files),
                instance::Request::Activate => Message::Raise,
            }),
        );
        // The desktop's media controls (#318). Ends at once without a bus.
        subs.push(Subscription::run(mpris::commands).map(Message::Remote));
        Subscription::batch(subs)
    }
}

/// The window's Wayland display, or `None` on X11.
///
/// Read through `window::run`, the only place Iced hands out the window
/// itself; the address is all that crosses back.
fn wayland_display() -> Task<Message> {
    iced::window::latest()
        .and_then(|id| {
            iced::window::run(id, |window| {
                use raw_window_handle::RawDisplayHandle;
                match window.display_handle().map(|handle| handle.as_raw()) {
                    Ok(RawDisplayHandle::Wayland(handle)) => {
                        Some(dnd::Display(handle.display.as_ptr() as usize))
                    }
                    _ => None,
                }
            })
        })
        .map(Message::WaylandDisplay)
}

/// The track a "next track" key starts from: the one asked for if this
/// file has it, else the one playing.
///
/// The choice outlives the file it was made on, and a track id from the
/// last film names nothing in this one — taken as it is, the first press
/// would land on the first track, which is usually the one already playing.
fn current_track(ids: &[u64], chosen: Option<u64>, playing: Option<u64>) -> Option<u64> {
    chosen.filter(|id| ids.contains(id)).or(playing)
}

/// The track a "next track" key moves to, from `current` among `ids` in
/// the container's order.
///
/// `Some(Some(id))` is a track, `Some(None)` is off, `None` is nowhere to
/// go. With `ends_off` (subtitles) off is a stop on the way round — off,
/// first, …, last, off — and one track is enough to cycle. Without it
/// (sound) the tracks go round among themselves and it takes two. A
/// `current` that is not among `ids` starts at the first.
fn next_track(ids: &[u64], current: Option<u64>, ends_off: bool) -> Option<Option<u64>> {
    let first = *ids.first()?;
    if !ends_off && ids.len() < 2 {
        return None;
    }
    let at = current.and_then(|id| ids.iter().position(|other| *other == id));
    Some(match at {
        None => Some(first),
        Some(at) if at + 1 < ids.len() => Some(ids[at + 1]),
        Some(_) if ends_off => None,
        Some(_) => Some(first),
    })
}

/// Whether the transport should be on screen.
///
/// Always, unless something is actually playing: there is nothing to get out
/// of the way of otherwise, and a paused player is a player someone is about
/// to touch.
/// The gain for a volume in dB, or silence.
fn volume_factor(silent: bool, volume_db: f32) -> f32 {
    if silent {
        0.0
    } else {
        10f32.powf(volume_db / 20.0)
    }
}

fn controls_visible(playing: bool, paused: bool, idle: Duration) -> bool {
    !playing || paused || idle < CONTROLS_LINGER
}

#[cfg(test)]
mod test_bus;
#[cfg(test)]
mod tests;
