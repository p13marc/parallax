//! A video player built on parallax and Iced.
//!
//! The engine does the hard parts — demux, decode, A/V sync, seeking — and
//! this is the front end: a window, a video surface, and the transport.
//!
//! ```text
//! demux ─┬─ video ─▶ decode ─▶ AppVideoSink ⇄ mailbox ⇄ VideoView (this)
//!        └─ audio ─▶ decode ─▶ downmix ─▶ gain ─▶ AlsaSink (the clock)
//! ```

mod dialog;
mod dnd;
mod engine;
mod folder;
mod headless;
mod inhibit;
mod instance;
mod location;
mod mpris;
mod playlist;
mod recent;
mod settings;
mod sidecar;
mod snapshot;
mod stream;
mod thumbnail;
mod twitch;
mod ui;
mod youtube;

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
use playlist::Playlist;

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
    /// Speed, language, subtitles and output, from ⚙.
    Options,
    /// Open, queue, snapshot, statistics and the rest, from ☰.
    Main,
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
    index: usize,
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

/// List the folders among what was opened on a blocking thread, then go on
/// with `then` (#325). `seq` orders the answers, which come back in the
/// order they finish.
fn list(items: Vec<Location>, then: Then, seq: u64) -> Task<Message> {
    Task::perform(
        async move {
            tokio::task::spawn_blocking(move || folder::expand(items))
                .await
                .map_err(|e| format!("listing what was opened failed: {e}"))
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
fn stream_line(hls: &parallax::elements::HlsSrcHandle) -> String {
    let latency = match hls.live_latency() {
        Some(behind) => behind.as_millis().to_string(),
        None => "-".into(),
    };
    format!(
        "stream: live={} segments={} prefetched={} skipped={} retried={} reloads={} latency_ms={latency}",
        hls.is_live(),
        hls.segments_fetched(),
        hls.segments_prefetched(),
        hls.segments_skipped(),
        hls.segments_retried(),
        hls.reloads(),
    )
}

#[derive(Parser, Debug, Clone)]
#[command(
    name = "parallax-player",
    version,
    about = "A video player built on parallax and Iced"
)]
struct Args {
    /// What to play, in order: MP4/MOV, MKV/WebM or MPEG-TS files, HLS
    /// playlist addresses, twitch.tv channels and videos, or YouTube videos
    /// and broadcasts (through yt-dlp; `PARALLAX_YTDLP` says where it is if
    /// it is not on `PATH`).
    #[arg(value_parser = |text: &str| Ok::<_, std::convert::Infallible>(Location::parse(text)))]
    files: Vec<Location>,

    /// Play without audio.
    #[arg(long)]
    no_audio: bool,

    /// Start with repeat set to "one": the file loops, gaplessly.
    ///
    /// The same mode the repeat button and `r` cycle through — it is only the
    /// starting position. `--loop` is kept as an alias: it is what the
    /// crossterm player called this, and scripts outlive rewrites.
    #[arg(long = "repeat", alias = "loop")]
    repeat: bool,

    /// Whether to try the GPU video engine.
    #[arg(long, value_enum, default_value_t = HwDec::Auto)]
    hwdec: HwDec,

    /// Finished frames the decoder may run ahead of the screen.
    #[arg(long, default_value_t = 4)]
    decode_ahead: usize,

    /// dav1d worker threads; 0 picks by resolution.
    #[arg(long, default_value_t = 0)]
    dav1d_threads: u32,

    /// dav1d frame-delay bound; 0 leaves the decoder's own choice.
    #[arg(long, default_value_t = 0)]
    frame_delay: u32,

    /// Executor link capacity for edges that do not set their own.
    #[arg(long, default_value_t = 4)]
    channel_capacity: usize,

    /// Decode as fast as possible instead of presenting at the due time.
    ///
    /// The batch-decode floor: it measures what the decode path costs with
    /// pacing out of the way, which is how #192 was measured. Playback is
    /// meaningless in this mode.
    #[arg(long)]
    no_sync: bool,

    /// ALSA device to play through; `--audio-device list` prints them.
    #[arg(long, default_value = "default")]
    audio_device: String,

    /// Video track to play, by container id; the default is the container's.
    #[arg(long)]
    video_track: Option<u64>,

    /// Audio track to play, by container id.
    #[arg(long)]
    audio_track: Option<u64>,

    /// Subtitle track to show, by container id; none by default.
    #[arg(long)]
    subtitle_track: Option<u64>,

    /// A SubRip file to show alongside the video.
    #[arg(long = "sub", value_name = "FILE.srt")]
    sidecar: Option<PathBuf>,

    /// Play with no window at all, printing the machine-readable summary.
    ///
    /// The pipeline is the same one the window drives, and this process is
    /// the host: it drains the frame mailbox at each frame's due time exactly
    /// as the widget does. What it cannot exercise is the shader and the
    /// swapchain — `just play-headless` runs the real widget under weston for
    /// that.
    #[arg(long)]
    headless: bool,

    /// Quit after this many seconds, printing a machine-readable summary.
    ///
    /// The window still opens and the pipeline still runs — this only bounds
    /// the run, so a headless box can prove playback works and measure it.
    #[arg(long)]
    exit_after: Option<u64>,

    /// Open a separate player rather than handing the files to the one
    /// already running.
    ///
    /// By default a second launch passes its files to the first over the
    /// session bus and exits (#313) — what the file manager's "Open" expects.
    /// `--exit-after` implies this: a timed run must measure itself.
    #[arg(long)]
    new_window: bool,

    /// For a network stream, the quality to play: `best` (the default),
    /// `lowest`, a height such as `720`, or a variant's name (`720p60`).
    #[arg(long, value_name = "NAME")]
    quality: Option<String>,

    /// Play a live stream as close to the broadcast as its origin allows.
    ///
    /// On twitch.tv this asks for the low-latency playlist and plays the
    /// segments it announces while they are still being made — a couple of
    /// seconds behind the broadcaster instead of six to ten. The price is
    /// that nothing is held in reserve: a network that hesitates shows.
    #[arg(long)]
    low_latency: bool,

    /// Print the HLS playlist a twitch.tv or YouTube address resolves to,
    /// and exit.
    ///
    /// For finding out which half failed when a stream will not play: the
    /// address that comes out can be given to anything that plays HLS, and
    /// what is wrong with one that will not resolve is said in words. It is
    /// a credential: Twitch's carries a playback token good for a few
    /// minutes; YouTube's is good for hours, from this machine only, and
    /// has this machine's IP address in it — do not paste it anywhere
    /// public. Unlike opening a Twitch stream, this asks the playlist
    /// server as well as the API, so that an address about to be refused is
    /// reported as that.
    #[arg(long, value_name = "URL")]
    resolve: Option<String>,
}

impl Args {
    fn options(&self) -> Options {
        Options {
            hwdec: self.hwdec,
            audio: !self.no_audio,
            looping: self.repeat,
            decode_ahead: self.decode_ahead,
            dav1d_threads: self.dav1d_threads,
            frame_delay: self.frame_delay,
            channel_capacity: self.channel_capacity.max(1),
            sync: !self.no_sync,
            audio_device: self.audio_device.clone(),
            video_track: self.video_track,
            audio_track: self.audio_track,
            subtitle_track: self.subtitle_track,
        }
    }

    fn stream_options(&self) -> stream::StreamOptions {
        stream::StreamOptions {
            quality: self.quality.clone(),
            low_latency: self.low_latency,
            session: None,
            no_audio: self.no_audio,
        }
    }
}

/// What to log: `RUST_LOG`, quieter about one crate unless it is named.
///
/// YouTube's transport streams carry packets whose header says a payload
/// follows while their adaptation field fills all 188 bytes, and
/// `mpeg2ts_reader` warns about every one — dozens a minute, in which a
/// warning that means something drowns (#395). Naming the crate in
/// `RUST_LOG` gets them back.
fn log_filter(rust_log: Option<&str>) -> tracing_subscriber::EnvFilter {
    let filter = tracing_subscriber::EnvFilter::new(rust_log.unwrap_or_default());
    if rust_log.is_some_and(|directives| directives.contains("mpeg2ts_reader")) {
        filter
    } else {
        filter.add_directive("mpeg2ts_reader::packet=error".parse().expect("a directive"))
    }
}

/// `--resolve`: a twitch.tv or YouTube address in, its playlist URL out.
fn resolve(address: &str, low_latency: bool) -> anyhow::Result<()> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    if let Some(target) = youtube::Target::parse(address) {
        let resolved = runtime.block_on(youtube::Resolver::new().resolve(&target))?;
        tracing::info!(
            "{}: {} ({})",
            target.address(),
            resolved.title,
            resolved.kind()
        );
        println!("{}", resolved.playlist_url);
        return Ok(());
    }
    let Some(target) = twitch::Target::parse(address) else {
        anyhow::bail!("{address:?} is not a Twitch or YouTube address");
    };
    let resolved = runtime.block_on(async {
        let client = parallax::elements::HttpClient::shared()?;
        let resolver = twitch::Resolver::new(client).low_latency(low_latency);
        let resolved = resolver.resolve(&target).await?;
        // A diagnostic should not hand over an address that is about to
        // refuse: ask the playlist server too, and say what it says.
        resolver.check(&target, &resolved.playlist_url).await?;
        anyhow::Ok(resolved)
    })?;
    tracing::info!(
        "{}: {} ({})",
        target.address(),
        resolved.title,
        if resolved.live { "live" } else { "a recording" }
    );
    for quality in &resolved.restricted_qualities {
        tracing::warn!("{quality} needs a subscription and will not play");
    }
    println!("{}", resolved.playlist_url);
    Ok(())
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
        return resolve(address, args.low_latency);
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
    let _instance = if args.new_window || args.exit_after.is_some() {
        None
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
    /// "Open Location…": show (or put away) the line an address is typed in.
    OpenLocation,
    /// The address being typed.
    LocationEdited(String),
    /// Enter, in the address line.
    LocationSubmitted,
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
    /// Step by a number of frames, pausing first.
    StepBy(i32),
    /// Seek to a fraction of the duration — the scrubber.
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
    /// The window changed size.
    Resized(Size),
    /// The window opened, at this size.
    WindowOpened(Size),
    /// The window's Wayland display, when it is on Wayland (drops need it).
    WaylandDisplay(Option<dnd::Display>),
    /// Another launch asked this instance to come to the front.
    Raise,
    /// A sidecar finished parsing (#316).
    SidecarLoaded(PathBuf, Result<Arc<sidecar::Sidecar>, String>),
    /// Show this sidecar over the current entry.
    ShowSidecar(PathBuf),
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
    /// Whether the pending seek must land on the frame asked for (#281).
    ///
    /// A scrub wants the nearest keyframe — it is faster and nobody can see
    /// the difference at scrubbing speed. A frame step wants the frame it
    /// named, which is what `ACCURATE` buys: the segment starts at the
    /// request while data starts at the keyframe, and the decoder
    /// decodes-but-drops the gap.
    accurate: bool,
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
    /// What to ask of a network stream: which quality (#350).
    stream: stream::StreamOptions,
    /// The address being typed into "Open Location…", while it is open.
    location_input: Option<String>,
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
    /// The transient readout a key press leaves, and when (#317).
    osd: Option<(String, Instant)>,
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
    /// A paused rebuild resumes for one frame so the picture at the target
    /// is on screen, then pauses again: this is the presented count to wait
    /// past. The sound is hushed meanwhile (`hushed`).
    repause_from: Option<u64>,
    hushed: bool,
    /// Parsed sidecars, by path (#316).
    sidecars: HashMap<PathBuf, Arc<sidecar::Sidecar>>,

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
    status: String,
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
            stream: args.stream_options(),
            location_input: None,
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
            osd: None,
            persist,
            settings_seen: saved.clone(),
            settings_saved: saved.clone(),
            settings_touched: Instant::now(),
            windowed_size: saved.window.map(|(w, h)| Size::new(w, h)),
            position_saved: Instant::now(),
            repause_from: None,
            hushed: false,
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
            pending_click: None,
            clicks: 0,
            last_activity: Instant::now(),
            chrome: Animation::new(true).duration(CHROME_FADE),
            chrome_shown: true,
            now: Instant::now(),
            menu: None,
            chrome_hovered: false,
            show_remaining: false,
            drop_hover: false,
            wayland: None,
            window_size: WINDOW_SIZE,
            resume_offer: None,
            resume_after: None,
            session: None,
            live_jump: None,
            status: "no file open".into(),
            notices: VecDeque::new(),
            diagnostics: Diagnostics::default(),
            previews: thumbnail::Previews::default(),
            deadline: args
                .exit_after
                .map(|s| Instant::now() + Duration::from_secs(s)),
            track_serial: 0,
            seeks_landed: (0, 0),
        };
        // `--sub` goes through the same routing as a dropped `.srt`: it
        // attaches to the first film on the command line.
        let mut files = args.files;
        files.extend(args.sidecar.map(Location::File));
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

    /// The readout on screen now, if one is.
    pub fn osd_label(&self) -> Option<&str> {
        let (label, at) = self.osd.as_ref()?;
        (self.now.saturating_duration_since(*at) < OSD_FOR).then_some(label.as_str())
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
            settings::save(&current);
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
        let Some(engine) = &self.engine else {
            return;
        };
        let at = self
            .seek
            .target()
            .or_else(|| self.position.to_option().map(|p| p.nanos()));
        let keep = at.and_then(|at| recent::worth_resuming(at, self.duration()));
        // Files only: a live stream has no position to come back to, and a
        // recording's address is remembered when it is opened.
        if engine.source.location.path().is_some() {
            recent::set_position(&engine.source.location, keep);
        }
        self.recent = recent::load();
    }

    /// Start playing after the resume seek, now that it has landed.
    fn release_resume(&mut self) {
        self.resume_after = None;
        if let Some(engine) = &self.engine {
            engine.handle().resume();
            // The rebuild was paused: run just long enough to put the frame
            // at the target on screen — a paused sink holds the first fresh
            // buffer rather than presenting it — and keep it quiet.
            if self.repause_from.is_some() {
                self.repause_from = Some(engine.mailbox.stats().presented);
                self.hushed = true;
                self.apply_volume_to(engine);
            }
        }
        self.paused = false;
    }

    /// Hold the new pipeline, seek it to `at`, and start it only once the
    /// seek has landed — so nothing of the opening is seen or heard. `play`
    /// false pauses it again after one frame. The resume prompt and every
    /// rebuild go through here (#315).
    fn seek_held(&mut self, at: u64, play: bool) {
        let Some(engine) = &self.engine else {
            return;
        };
        engine.handle().pause();
        self.paused = true;
        self.repause_from = (!play).then_some(0);
        if at == 0 {
            self.release_resume();
            return;
        }
        self.seek.pending = Some(at);
        self.seek.due = None;
        self.seek.accurate = false;
        self.dispatch_seek();
        match self.seek.in_flight {
            Some((seqnum, _)) => self.resume_after = Some((seqnum, Instant::now())),
            None => self.release_resume(),
        }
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

    /// Parse `path` off the interface thread, unless it already is.
    fn load_sidecar(&mut self, path: PathBuf) -> Task<Message> {
        if self.sidecars.contains_key(&path) {
            return Task::none();
        }
        Task::perform(
            async move {
                let parsed = {
                    let path = path.clone();
                    tokio::task::spawn_blocking(move || sidecar::load(&path))
                        .await
                        .unwrap_or_else(|e| Err(format!("the subtitle reader panicked: {e}")))
                };
                (path, parsed)
            },
            |(path, parsed)| Message::SidecarLoaded(path, parsed),
        )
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
                    tasks.push(self.load_sidecar(path));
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

    /// The qualities a network stream offers, for the options menu. Empty
    /// for a file, and for a stream that is a single playlist.
    fn qualities(&self) -> &[parallax::elements::streaming::HlsVariantInfo] {
        self.engine
            .as_ref()
            .and_then(|e| e.hls.as_ref())
            .map_or(&[], |hls| hls.variants())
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

    /// What the desktop's media controls are shown (#318).
    fn remote_state(&self) -> mpris::State {
        use mpris::Status;
        let length_us = self
            .duration()
            .to_option()
            .map(|d| (d.nanos() / 1000) as i64);
        let track = self.engine.as_ref().map(|engine| mpris::Track {
            id: self.track_serial,
            title: self.media_title(),
            url: remote_url(&engine.source.location),
            length_us,
        });
        let status = match &self.engine {
            None => Status::Stopped,
            Some(_) if self.ended => Status::Stopped,
            Some(_) if self.paused || self.resume_offer.is_some() => Status::Paused,
            Some(_) => Status::Playing,
        };
        let slowest = SPEEDS.iter().copied().fold(f64::INFINITY, f64::min);
        let fastest = SPEEDS.iter().copied().fold(0.0, f64::max);
        mpris::State {
            status,
            track,
            volume: f64::from(volume_factor(self.muted, self.volume_db)),
            rate: self.speed,
            rates: (slowest, fastest),
            repeat: self.playlist.repeat,
            can_next: self.playlist.next().is_some(),
            can_previous: self.playlist.previous().is_some(),
            can_seek: self.engine.is_some() && !self.live(),
            fullscreen: self.fullscreen,
            seeked: self.seeks_landed,
        }
    }

    /// What the desktop's media controls asked (#318): the player's own
    /// gesture where it has one, so a remote press and a key press cannot
    /// mean different things.
    fn remote(&mut self, command: mpris::Command) -> Task<Message> {
        use mpris::Command;
        let open = self.engine.is_some();
        let playing = open && !self.paused && !self.ended && self.resume_offer.is_none();
        match command {
            Command::Raise => self.handle(Message::Raise),
            Command::Quit => self.handle(Message::Quit),
            Command::PlayPause => self.handle(Message::TogglePause),
            Command::Play if open && !playing => self.handle(Message::TogglePause),
            // Nothing open, but something chosen and between files: open it.
            Command::Play if !open && matches!(self.stage, Stage::Idle) => {
                match self.playlist.current() {
                    Some(index) => self.open(index),
                    None => Task::none(),
                }
            }
            Command::Pause if playing => self.handle(Message::TogglePause),
            Command::Play | Command::Pause => Task::none(),
            // Paused at the start: the player has no state between that and
            // closing the file, and closing it would lose the playlist's
            // place.
            Command::Stop => {
                let paused = if playing {
                    self.handle(Message::TogglePause)
                } else {
                    Task::none()
                };
                if open && !self.ended && !self.live() {
                    self.resume_offer = None;
                    self.aim(0);
                }
                paused
            }
            Command::Next => self.handle(Message::Next),
            Command::Previous => self.handle(Message::Previous),
            Command::Seek(offset_us) => self.remote_seek(offset_us.saturating_mul(1000)),
            Command::SetPosition { track, at_us } => {
                let current = open.then(|| mpris::track_path(self.track_serial));
                let length_us = self
                    .duration()
                    .to_option()
                    .map(|d| (d.nanos() / 1000) as i64);
                // An answer about a track that is no longer playing, or a
                // position it does not have, is ignored, as the
                // specification asks.
                let Some(at_ns) = remote_position_ns(at_us) else {
                    return Task::none();
                };
                if current.as_deref() != Some(track.as_str())
                    || self.live()
                    || length_us.is_some_and(|length| at_us > length)
                {
                    return Task::none();
                }
                self.resume_offer = None;
                self.aim(at_ns);
                self.restart_if_ended(true)
            }
            Command::OpenUri(uri) => match Location::of_uri(&uri) {
                Some(location) => self.handle(Message::Open(vec![location])),
                None => {
                    self.note(Level::Warning, format!("cannot open {uri}"));
                    Task::none()
                }
            },
            // Nothing on the bus is checked before it arrives, and a NaN
            // passes every comparison and every clamp.
            Command::Volume(volume) if !volume.is_finite() => Task::none(),
            Command::Rate(rate) if !rate.is_finite() => Task::none(),
            Command::Volume(volume) => {
                if volume <= 0.0 {
                    self.muted = true;
                } else {
                    self.volume_db = (20.0 * volume.log10()).clamp(-40.0, 6.0) as f32;
                    self.muted = false;
                }
                self.apply_volume();
                Task::none()
            }
            // Zero is a pause, by the specification.
            Command::Rate(rate) if rate <= 0.0 => {
                if playing {
                    self.handle(Message::TogglePause)
                } else {
                    Task::none()
                }
            }
            Command::Rate(rate) => {
                let (slowest, fastest) = self.remote_state().rates;
                self.handle(Message::SpeedTo(rate.clamp(slowest, fastest)))
            }
            Command::Loop(repeat) => {
                self.playlist.repeat = repeat;
                self.sync_loop();
                Task::none()
            }
            Command::Fullscreen(on) if on != self.fullscreen => {
                self.handle(Message::ToggleFullscreen)
            }
            Command::Fullscreen(_) => Task::none(),
        }
    }

    /// A media control's relative seek (#318): what an arrow key does, at
    /// any offset — and past the end it is the next file, as the
    /// specification has it.
    fn remote_seek(&mut self, offset_ns: i64) -> Task<Message> {
        if self.engine.is_none() {
            return Task::none();
        }
        if !self.live()
            && let Some(total) = self.duration().to_option()
            && self.seek_origin_ns().saturating_add(offset_ns) >= total.nanos() as i64
        {
            return self.handle(Message::Next);
        }
        self.resume_offer = None;
        self.seek_relative_ns(offset_ns);
        self.restart_if_ended(true)
    }

    /// Whether a film is actually playing: not paused, not waiting on the
    /// resume prompt, not between files (#312).
    fn keeps_screen_awake(&self) -> bool {
        matches!(self.stage, Stage::Playing) && !self.paused && self.resume_offer.is_none()
    }

    fn handle(&mut self, message: Message) -> Task<Message> {
        // Anything that moves the transport answers the resume prompt as
        // "no, thanks": the user has started using the file.
        if self.resume_offer.is_some()
            && matches!(
                message,
                Message::SeekBy(_)
                    | Message::SeekFine(_)
                    | Message::JumpTo(_)
                    | Message::SeekTo(_)
                    | Message::StepBy(_)
            )
        {
            self.resume_offer = None;
        }
        match message {
            Message::Enqueue(items) => {
                self.activity();
                // A drop ends the drag: no separate "left" event follows it.
                self.drop_hover = false;
                self.listings += 1;
                list(items, Then::Queue, self.listings)
            }
            Message::Open(items) => {
                self.activity();
                self.drop_hover = false;
                self.listings += 1;
                list(items, Then::Play, self.listings)
            }
            Message::Listed(then, seq, listed) => {
                let listed = match listed {
                    Ok(listed) => listed,
                    Err(why) => {
                        self.note(Level::Warning, why);
                        return Task::none();
                    }
                };
                for dir in &listed.empty {
                    self.note(Level::Warning, format!("no videos in {}", dir.display()));
                }
                // A slow folder opened first can be listed after a file
                // opened next. What was opened last is what plays; the one
                // it overtook is queued, not lost.
                match then {
                    Then::Play if seq > self.played_listing => {
                        self.played_listing = seq;
                        self.play_now(listed.items)
                    }
                    Then::Play | Then::Queue => self.enqueue(listed.items),
                }
            }
            Message::SidecarLoaded(path, parsed) => {
                match parsed {
                    Ok(sidecar) => {
                        tracing::info!("{} cues from {}", sidecar.len(), path.display());
                        self.sidecars.insert(path, sidecar);
                    }
                    // A missing or malformed sidecar loses the subtitles, not
                    // the film.
                    Err(reason) => {
                        self.note(Level::Warning, reason);
                        if let Some(entry) = self.playlist.current_entry_mut()
                            && entry.subtitle.as_ref() == Some(&path)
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
            Message::OpenLocation => {
                self.activity();
                self.menu = None;
                self.location_input = match self.location_input {
                    Some(_) => None,
                    None => Some(String::new()),
                };
                match self.location_input {
                    Some(_) => iced::widget::operation::focus(ui::LOCATION_INPUT),
                    None => Task::none(),
                }
            }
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
                if text.trim().is_empty() {
                    return Task::none();
                }
                self.handle(Message::Open(vec![Location::parse(&text)]))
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
                let Some(source) = self.source() else {
                    return Task::none();
                };
                let tracks: Vec<(u64, String)> = source
                    .tracks
                    .iter()
                    .filter(|t| t.kind == kind)
                    .map(|t| (t.id, t.label.clone()))
                    .collect();
                let playing = source
                    .tracks
                    .iter()
                    .find(|t| t.kind == kind && t.selected)
                    .map(|t| t.id);
                let ids: Vec<u64> = tracks.iter().map(|(id, _)| *id).collect();
                let (chosen, ends_off, what) = match kind {
                    engine::TrackKind::Audio => (self.options.audio_track, false, "Audio"),
                    engine::TrackKind::Subtitle => (self.options.subtitle_track, true, "Subtitles"),
                    engine::TrackKind::Video => return Task::none(),
                };
                let current = current_track(&ids, chosen, playing);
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
                task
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
                    return self.restart_at(0, true);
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
                    // A step is a paused gesture, after the end too.
                    let Some(frame) = self
                        .source()
                        .and_then(|s| s.video.as_ref())
                        .and_then(|v| v.frame_duration())
                    else {
                        return Task::none();
                    };
                    let target = step_target(self.step_origin(), frame, frames, self.duration());
                    return self.restart_at(target, false);
                }
                self.step(frames)
            }
            Message::SeekTo(fraction) => {
                self.activity();
                if let Some(total) = self.duration().to_option() {
                    let target = (fraction.clamp(0.0, 1.0) as f64 * total.nanos() as f64) as u64;
                    self.aim(target);
                }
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
                let next = SPEEDS
                    .iter()
                    .copied()
                    .find(|s| *s > self.speed + 1e-6)
                    .unwrap_or(SPEEDS[0]);
                self.set_speed(next);
                self.flash(format!("Speed {}", ui::speed_label(next)));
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
                if self.location_input.take().is_some() {
                    return Task::none();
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
                if self.menu == Some(menu) {
                    self.menu = None;
                } else {
                    if menu == Menu::Options {
                        self.ensure_audio_devices();
                    }
                    self.menu = Some(menu);
                }
                Task::none()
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
            Message::WindowMenu => iced::window::latest().and_then(iced::window::show_system_menu),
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

    /// Play the entry at `index`.
    ///
    /// The whole open/teardown chain runs through here, and the two rules
    /// that keep it honest are both about what *cannot* happen. An `Engine`
    /// is never dropped without `teardown()` — `PipelineHandle` has no
    /// `Drop`, so dropping one detaches the tasks and leaves a live pipeline
    /// with an open sound device behind. And there is never more than one
    /// teardown in flight: pressing Next three times during one collapses
    /// into a single teardown of the running file and a single probe of the
    /// third target, rather than three overlapping builds.
    ///
    /// Teardown is two steps rather than one because it is bounded-but-slow
    /// (it waits for the tasks to wind down, up to five seconds) and the
    /// interface must stay live through it. The engine is taken *now*, so
    /// `view()` shows the placeholder immediately rather than the last frame
    /// of the previous file.
    fn play(&mut self, index: usize) -> Task<Message> {
        self.play_with(index, false)
    }

    /// Play the entry at `index` because the user chose it — which is when
    /// the resume prompt may ask.
    fn open(&mut self, index: usize) -> Task<Message> {
        self.play_with(index, true)
    }

    fn play_with(&mut self, index: usize, offer: bool) -> Task<Message> {
        // Whatever is playing is being left: remember where.
        self.save_position();
        // Taken before anything can return: a session left behind would be
        // waiting for whatever is opened next.
        let session = self.session.take();
        let Some(location) = self.playlist.select(index) else {
            return Task::none();
        };
        let session = session
            .filter(|(of, _)| *of == location)
            .map(|(_, master)| master);
        self.seq += 1;
        let quality = self
            .playlist
            .entries()
            .get(index)
            .and_then(|entry| entry.quality.clone())
            .or_else(|| self.stream.quality.clone());
        let request = Request {
            seq: self.seq,
            index,
            location,
            quality,
            low_latency: self.stream.low_latency,
            session,
            no_audio: self.stream.no_audio,
            offer,
        };
        self.status = format!("opening {}…", request.location.label());
        self.reset_transport();

        match self.stage.open() {
            Open::Teardown => {
                let engine = self
                    .engine
                    .take()
                    .expect("Stage::Playing means there is an engine");
                self.stage = Stage::TearingDown {
                    next: Some(request),
                };
                Task::future(async move {
                    engine.teardown().await;
                    Message::TornDown
                })
            }
            // A teardown is already winding the previous pipeline down.
            // Replace its target and spawn nothing: exactly one teardown is
            // in flight, so its `TornDown` is unambiguous when it lands.
            Open::Wait => {
                self.stage = Stage::TearingDown {
                    next: Some(request),
                };
                Task::none()
            }
            // Nothing is running; the outstanding probe (if any) answers a
            // seqnum nobody is waiting for now, and is dropped when it lands.
            Open::Probe => {
                debug_assert!(self.engine.is_none(), "no engine outside Stage::Playing");
                self.stage = Stage::Probing(request.clone());
                probe(request)
            }
        }
    }

    /// The previous pipeline is gone; start whatever was waiting for it.
    fn torn_down(&mut self) -> Task<Message> {
        let Stage::TearingDown { next } = std::mem::replace(&mut self.stage, Stage::Idle) else {
            return Task::none();
        };
        match next {
            Some(request) => {
                self.stage = Stage::Probing(request.clone());
                probe(request)
            }
            None => Task::none(),
        }
    }

    /// Build and start the pipeline for a probed file.
    ///
    /// Synchronously, in `update`: `Executor::start` is sync and fast, and
    /// Iced's `tokio` feature runs `update` inside `runtime.enter()`, so the
    /// tasks it spawns find a runtime. Doing it here is what keeps `Engine`
    /// and `PipelineHandle` off the `Send` hook.
    fn build(&mut self, seq: u64, result: ProbeCell) -> Task<Message> {
        // Only the probe the user is actually waiting for gets to build. An
        // older one answers a request that has already been superseded, and
        // building it would put the wrong file on screen — or, worse, over a
        // pipeline that is already running.
        if !self.stage.accepts_probe(seq) {
            return Task::none();
        }
        let Stage::Probing(request) = &self.stage else {
            unreachable!("accepts_probe implies Probing")
        };
        let request = request.clone();
        // A cloned message finds the cell already emptied. Iced clones
        // messages on some paths, and the alternative — `Arc::try_unwrap`,
        // which reports a clone as the error "probe result was cloned" —
        // turns a harmless duplicate into a failed open.
        let Some(result) = result.take() else {
            return Task::none();
        };
        self.stage = Stage::Idle;
        debug_assert!(self.engine.is_none(), "building over a live engine");

        let probed = match result {
            Ok(p) => p,
            Err(e) => {
                self.note(Level::Error, format!("{}: {e}", request.location.label()));
                self.status = "no file open".into();
                return self.skip_failed(request.index);
            }
        };

        // The loop is a live switch, but the demuxer is built with it in the
        // right position so a short file cannot end before the first sync.
        self.options.looping = self.playlist.loops_current();
        match Engine::build(probed, &self.options) {
            Ok(engine) => {
                self.status = engine.source.summary();
                if !engine.has_audio() {
                    self.status.push_str(" · video only");
                }
                if let Some(why) = &engine.audio_problem {
                    self.note(Level::Warning, format!("No sound: {why}"));
                }
                self.apply_volume_to(&engine);
                self.engine = Some(engine);
                self.track_serial += 1;
                self.stage = Stage::Playing;
                // Previews are for *this* file now. Nothing is opened here —
                // the second demuxer costs another index parse, and a file
                // nobody scrubs should not pay it (#282).
                // A stream has no index to preview from, and a live one no
                // length to scrub.
                match request.location.path() {
                    Some(path) => self.previews.open(path.to_path_buf()),
                    None => self.previews.close(),
                }
                let left_at = recent::position_of(&self.recent, &request.location);
                recent::remember(&request.location);
                self.recent = recent::load();
                // Subtitle files beside the film are offered in the menu, not
                // shown: the film may well carry its own (#316).
                let mut load = Task::none();
                if let Some(entry) = self.playlist.entry_mut(request.index) {
                    if let Some(path) = request.location.path() {
                        entry.offer(sidecar::detect(path));
                    }
                    if let Some(shown) = entry.subtitle.clone() {
                        load = self.load_sidecar(shown);
                    }
                }
                if let Some(ResumeAt { at, play }) = self.resume_at.take() {
                    self.seek_held(at, play);
                } else if request.offer
                    && let Some(at) = left_at
                    && let Some(engine) = &self.engine
                {
                    // Held at the very start while the user decides, so
                    // nothing is heard either way.
                    engine.handle().pause();
                    self.paused = true;
                    self.resume_offer = Some(at * 1_000_000);
                }
                // The transport's state belongs to the *player*, not to the
                // pipeline that happens to be running: a rate set before a
                // track change was still shown afterwards while the new
                // pipeline played at 1x, because nothing re-applied it.
                if self.speed != 1.0 {
                    let rate = self.speed;
                    self.set_speed(rate);
                }
                load
            }
            Err(e) => {
                self.note(Level::Error, format!("{e:#}"));
                self.status = "no file open".into();
                // Whatever it was resuming to belongs to a pipeline that
                // never started; the next file starts at its own beginning.
                self.resume_at = None;
                self.skip_failed(request.index)
            }
        }
    }

    /// An entry could not be opened: mark it, and move on if there is a list.
    ///
    /// "Could not be opened" is deliberately not the same as "did not play".
    /// The counter that stops the skipping is reset when a file actually
    /// presents a frame, not when it builds — otherwise a directory of files
    /// that open and die 200 ms later would be walked forever.
    fn skip_failed(&mut self, index: usize) -> Task<Message> {
        self.playlist.mark_failed(index);
        self.failures += 1;
        if give_up(self.failures, self.playlist.len()) {
            self.note(
                Level::Error,
                "nothing in the playlist could be played — stopping",
            );
            return Task::none();
        }
        if self.playlist.len() <= 1 {
            return Task::none();
        }
        match self.playlist.advance() {
            Some(next) => self.play(next),
            None => Task::none(),
        }
    }

    /// Play whatever comes after the file that just ended.
    fn advance(&mut self) -> Task<Message> {
        match self.playlist.advance() {
            Some(next) => self.play(next),
            None => {
                self.status = "end of playlist".into();
                self.save_position();
                self.ended = true;
                // What the transport shows: Play, with the chrome up.
                self.paused = true;
                Task::none()
            }
        }
    }

    /// A live stream has ended: the broadcast stopped, or the playlist did.
    ///
    /// Not an error, and not the end of a file. There is nothing to play
    /// again — "repeat one" would reopen a stream that is over, for ever —
    /// so the list is not advanced through it; the last picture stays up
    /// with the transport showing Play, as at the end of a playlist.
    fn live_ended(&mut self) -> Task<Message> {
        self.status = "the stream has ended".into();
        self.note(Level::Info, "The stream has ended");
        self.ended = true;
        self.paused = true;
        Task::none()
    }

    /// One machine-readable line, for `scripts/decode_matrix.py` and #270.
    fn report(&self) {
        let stats = self
            .engine
            .as_ref()
            .map(|e| e.mailbox.stats())
            .unwrap_or_default();
        let dropped = self.engine.as_ref().map(|e| e.dropped()).unwrap_or(0);
        println!("{}", stats_line(self.position, dropped, &stats));
        if let Some(hls) = self.engine.as_ref().and_then(|engine| engine.hls.as_ref()) {
            println!("{}", stream_line(hls));
        }
    }

    /// Queue what was opened, playing the first only if nothing is.
    fn enqueue(&mut self, items: Vec<Location>) -> Task<Message> {
        let (subtitles, films) = split_subtitles(items);
        let first = self.playlist.extend(films);
        let attached = self.attach_subtitles(subtitles, first);
        // A second file turns "repeat all" from a loop into a cycle.
        self.sync_loop();
        // Adding to an idle player starts it; adding to a playing one
        // queues, which is what a drop onto a running film should do.
        let opened = match (first, self.playlist.current()) {
            (Some(index), None) => self.open(index),
            _ => Task::none(),
        };
        Task::batch([attached, opened])
    }

    /// Play the first of what was opened now. Subtitles first, before
    /// anything is torn down: a dropped `.srt` used to stop the film and
    /// then fail to probe (#315).
    fn play_now(&mut self, items: Vec<Location>) -> Task<Message> {
        let (subtitles, films) = split_subtitles(items);
        // Played now rather than queued: opening a file while another
        // plays and seeing nothing change looks like the open failed.
        // Anything already queued stays queued, before it.
        let first = self.playlist.extend(films);
        let attached = self.attach_subtitles(subtitles, first);
        let opened = match first {
            Some(index) => {
                self.failures = 0;
                self.sync_loop();
                self.open(index)
            }
            None => Task::none(),
        };
        Task::batch([attached, opened])
    }

    /// Save the frame on screen (#283).
    ///
    /// The frame comes from the mailbox, not from a branch in the pipeline:
    /// it is the decoder's own output, so what lands in the file is the
    /// source frame at full resolution rather than the scaled, letterboxed,
    /// overlaid window. Converting and compressing it is real work, so it
    /// goes to a blocking thread — the interface must not stutter for a
    /// keypress.
    fn snapshot(&mut self) -> Task<Message> {
        let Some(engine) = &self.engine else {
            self.note(Level::Warning, "nothing is playing");
            return Task::none();
        };
        let Some(frame) = engine.mailbox.last_presented() else {
            self.note(Level::Warning, "no frame has been shown yet");
            return Task::none();
        };
        // A file's snapshot goes beside the file. A stream has no beside:
        // its goes to the pictures directory, named after the stream.
        let source = match &engine.source.location {
            location::Location::File(path) => path.clone(),
            address => snapshot::stream_source(&address.label()),
        };
        let at = self.position.to_option().map(|p| p.nanos()).unwrap_or(0);

        Task::perform(
            async move {
                tokio::task::spawn_blocking(move || {
                    snapshot::write_png(&frame, &source, at).map_err(|e| format!("{e:#}"))
                })
                .await
                .unwrap_or_else(|e| Err(format!("the snapshot task panicked: {e}")))
            },
            Message::Snapshotted,
        )
    }

    /// Write the running graph out as GraphViz, and say where it went.
    ///
    /// `PARALLAX_DOT_DIR` is the engine's own convention for state-transition
    /// dumps, so a dump asked for by hand lands in the same place.
    fn dump_graph(&mut self) {
        let Some(engine) = &self.engine else {
            self.note(Level::Warning, "nothing is playing");
            return;
        };
        let dir = std::env::var("PARALLAX_DOT_DIR").unwrap_or_else(|_| ".".into());
        let path = std::path::Path::new(&dir).join(format!("parallax-{}.dot", std::process::id()));
        let (level, text) = match std::fs::write(&path, engine.dot()) {
            Ok(()) => (Level::Info, format!("wrote {}", path.display())),
            Err(e) => (
                Level::Warning,
                format!("could not write {}: {e}", path.display()),
            ),
        };
        self.note(level, text);
    }

    fn reset_transport(&mut self) {
        self.position = ClockTime::ZERO;
        self.paused = false;
        self.ended = false;
        self.repause_from = None;
        self.hushed = false;
        self.seek = SeekState::default();
        self.live_jump = None;
        self.resume_offer = None;
        self.resume_after = None;
        // The bar that reported the hover is about to be unmounted, and an
        // unmounted widget sends no `on_exit`.
        self.chrome_hovered = false;
        // Dropping the thumbnailer here is what "closing the player leaves no
        // orphaned decoder" means (#282): it owns a `File`, a demuxer index
        // and a decoder with its arena, none of which the next file wants.
        self.previews.close();
    }

    /// Everything the interface re-reads on a tick.
    ///
    /// Returns whatever the pipeline's news asks for — today, opening the
    /// next file when this one ends.
    fn poll(&mut self) -> Task<Message> {
        self.expire_notices();

        let Some(engine) = &mut self.engine else {
            return Task::none();
        };
        self.position = engine.position();
        // A file that reached the screen is a file that played, whatever
        // happens to it next: that is what stops the failure-skipping.
        if engine.mailbox.stats().presented > 0 {
            self.failures = 0;
        }

        // The cues on screen, against the same running time the widget paces
        // to — so a subtitle and the frame it belongs to appear together.
        let now = engine
            .mailbox
            .clock()
            .map(|clock| clock.now())
            .unwrap_or(ClockTime::NONE);
        self.cues = engine.cues.active(now);
        if let Some(from) = self.repause_from
            && engine.mailbox.stats().presented > from
            && self.resume_after.is_none()
        {
            engine.handle().pause();
            self.paused = true;
            self.repause_from = None;
            self.hushed = false;
            // Fields, not `apply_volume_to`: `engine` borrows `self.engine`.
            engine.set_volume(volume_factor(self.muted, self.volume_db));
        }
        // A sidecar is the whole file up front, so it is looked up against
        // the media position — which a seek, a rate change and going
        // backwards all keep honest (#316). Running time drifts from it.
        if let Some(sidecar) = self
            .playlist
            .current_entry()
            .and_then(|entry| entry.subtitle.as_ref())
            .and_then(|path| self.sidecars.get(path))
        {
            self.cues = sidecar.active(self.position);
        }

        let mut ended = false;
        let mut resumed = false;
        let messages = engine.poll_bus();
        for message in &messages {
            match &message.kind {
                MessageKind::SeekDone { seqnum, .. } => {
                    if let Some((sent, target)) = self.seek.in_flight
                        && sent == *seqnum
                    {
                        self.seek.in_flight = None;
                        self.seek.sent = None;
                        self.seeks_landed = (self.seeks_landed.0 + 1, (target / 1000) as i64);
                    }
                    if self.resume_after.map(|(s, _)| s) == Some(*seqnum) {
                        resumed = true;
                    }
                }
                MessageKind::Error { error, .. } => {
                    self.note(Level::Error, format!("{}: {error}", message.source));
                }
                MessageKind::Warning { warning, .. } => {
                    tracing::warn!("{warning}");
                    self.note(Level::Warning, format!("{}: {warning}", message.source));
                }
                MessageKind::Info { info } => self.note(Level::Info, info.clone()),
                MessageKind::Buffering { percent, .. } => {
                    self.diagnostics.buffering = Some(*percent);
                }
                MessageKind::DownloadProgress { ranges, total, .. } => {
                    let have = ranges.iter().map(|(from, to)| to - from).sum();
                    self.diagnostics.downloaded = Some((have, *total));
                }
                MessageKind::Qos {
                    proportion,
                    jitter_ns,
                    ..
                } => {
                    // A rate advisory, not an event: the newest one is the
                    // only one worth showing.
                    self.diagnostics.qos = Some((*proportion, *jitter_ns));
                }
                MessageKind::NewClock { clock_name } => {
                    self.diagnostics.clock = Some(clock_name.clone());
                }
                MessageKind::ClockLost => self.diagnostics.clock = None,
                MessageKind::DurationChanged {
                    duration: Some(duration),
                } => {
                    // A duration the container did not know at probe time.
                    // Without this the seek bar stays a "live / unknown
                    // length" label for a file that has since said.
                    if let Some(engine) = &mut self.engine {
                        engine.source.duration = *duration;
                    }
                }
                // The end of the stream, as an *edge*. Deliberately not
                // `mailbox.end_reason()`, which is a level that stays set —
                // and which the sink raises when the EOS *event* arrives,
                // with frames still queued and the whole audio device buffer
                // still to play. This is posted after every task finished.
                //
                // It is also scoped to this engine: the bus dies with it, so
                // nothing a teardown leaves behind can reach the player and
                // advance the playlist a second time. A
                // `PipelineHandle::ended()` future would.
                MessageKind::Eos => ended = true,
                _ => {}
            }
        }

        if let Some(engine) = &self.engine
            && let Some(reason) = engine.mailbox.end_reason()
        {
            self.status = format!("{} · {reason:?}", engine.source.summary());
        }

        self.dispatch_seek();

        // The resume seek landed — or never reported back, and the user has
        // waited long enough.
        if resumed
            || self
                .resume_after
                .is_some_and(|(_, at)| at.elapsed() >= SEEK_SUPERSEDE)
        {
            self.release_resume();
        }

        if ended && matches!(self.stage, Stage::Playing) {
            if self.live() {
                return self.live_ended();
            }
            return self.advance();
        }
        Task::none()
    }

    /// Rebuild the current file, resuming where it was.
    ///
    /// The whole graph is fixed at `start()`: no dynamic re-link, and the
    /// ALSA sink is opened once for one device. Anything that changes how the
    /// pipeline is *built* therefore goes through here, which is a visible
    /// hitch and honest about being one.
    fn reopen_current(&mut self) -> Task<Message> {
        let Some(index) = self.playlist.current() else {
            return Task::none();
        };
        let at = self
            .seek
            .target()
            .or_else(|| self.position.to_option().map(|p| p.nanos()))
            .unwrap_or(0);
        // A paused film stays paused across a track or device change, and
        // nothing of its opening is seen or heard on the way (#315).
        let play = !self.paused && !self.ended;
        // A live stream has no "where it was": it is rejoined at the edge.
        // Nor has anything else that cannot seek, and asking it to would
        // only say so.
        let seekable = self
            .engine
            .as_ref()
            .is_some_and(|engine| engine.handle().seekable());
        self.resume_at = if self.live() || !seekable {
            None
        } else {
            (at > 0 || !play).then_some(ResumeAt { at, play })
        };
        // The same stream, so the same viewing session where there is such
        // a thing: on Twitch a quality change that asked for the stream
        // anew sat through its advertisement anew.
        self.session = self
            .engine
            .as_ref()
            .and_then(|engine| engine.hls.as_ref())
            .and_then(|hls| hls.master())
            .zip(self.playlist.entries().get(index))
            .map(|(master, entry)| (entry.location.clone(), master));
        self.play(index)
    }

    /// Stop playing, without opening anything else.
    fn stop_playback(&mut self) -> Task<Message> {
        self.save_position();
        self.status = "no file open".into();
        self.reset_transport();
        match std::mem::replace(&mut self.stage, Stage::Idle) {
            Stage::Playing => {
                let engine = self
                    .engine
                    .take()
                    .expect("Stage::Playing means there is an engine");
                self.stage = Stage::TearingDown { next: None };
                Task::future(async move {
                    engine.teardown().await;
                    Message::TornDown
                })
            }
            Stage::TearingDown { .. } => {
                self.stage = Stage::TearingDown { next: None };
                Task::none()
            }
            other => {
                self.stage = other;
                Task::none()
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

    fn seek_relative(&mut self, secs: i64) {
        self.seek_relative_ns(secs.saturating_mul(1_000_000_000));
    }

    /// `Home` and `End` (#325). The end is the end: the file finishes there
    /// and the playlist goes on, as it would have.
    fn jump_to(&mut self, edge: Edge) -> Task<Message> {
        if self.engine.is_none() {
            return Task::none();
        }
        if self.live() {
            match edge {
                Edge::Start => {
                    self.refuse_live("it cannot be wound back");
                }
                Edge::End => self.go_live(),
            }
            return Task::none();
        }
        let target = match edge {
            Edge::Start => 0,
            Edge::End => match self.duration().to_option() {
                Some(total) => total.nanos().saturating_sub(1),
                None => {
                    self.note(Level::Warning, "this file does not state its length");
                    return Task::none();
                }
            },
        };
        self.aim(target);
        self.restart_if_ended(true)
    }

    /// Where a relative seek counts from: where the last press aimed, not
    /// `position()` — until the seek's Segment lands that still reports the
    /// old position, so a second press would walk from there and undo the
    /// first.
    fn seek_origin_ns(&self) -> i64 {
        self.seek.target().map(|t| t as i64).unwrap_or_else(|| {
            self.position
                .to_option()
                .map(|p| p.nanos() as i64)
                .unwrap_or(0)
        })
    }

    fn seek_relative_ns(&mut self, offset_ns: i64) {
        if self.live() {
            // Forwards on a live stream there is one place to go: where
            // the broadcast is now. Backwards there is none — the window
            // behind is the origin's, and it is seconds long.
            if offset_ns > 0 {
                self.go_live();
            } else {
                self.refuse_live("it cannot be wound back");
            }
            return;
        }
        let mut target = self.seek_origin_ns().saturating_add(offset_ns).max(0);
        // A duration of NONE means *unknown* (MKV with no Segment Duration),
        // not an empty file — clamping against zero sends every seek to the
        // start.
        if let Some(total) = self.duration().to_option() {
            target = target.min(total.nanos().saturating_sub(1) as i64);
        }
        self.aim(target as u64);
    }

    /// Put a live stream back at its live edge (#350): what a viewer who
    /// paused, or whose machine fell behind, presses → for.
    ///
    /// A seek to the end, which is the one seek a live `HlsSrc` takes —
    /// flushing, so what the pipeline still holds of the old position is
    /// dropped and the jump is seen at once. Not a rebuild: nothing is
    /// opened again, so nothing of the stream's opening is sat through
    /// again either.
    fn go_live(&mut self) {
        let Some(engine) = &self.engine else {
            return;
        };
        if self.ended {
            self.note(Level::Info, "The stream has ended");
            return;
        }
        let now = Instant::now();
        if self
            .live_jump
            .is_some_and(|at| now.saturating_duration_since(at) < LIVE_JUMP_EVERY)
        {
            return;
        }
        // Past the seekability gate, which is about positions: a live
        // stream has none, and declares itself unseekable.
        let seek = SeekEvent::new(SegmentFormat::Time, SeekPosition::end(0));
        if !engine.handle().dispatch_event_upstream(Event::Seek(seek)) {
            return;
        }
        self.live_jump = Some(now);
        // Going live is watching live: a paused stream at "the edge" would
        // be behind it again by the time it was resumed.
        if self.paused {
            engine.handle().resume();
            self.paused = false;
        }
        self.flash("Live");
    }

    fn aim(&mut self, target_ns: u64) {
        self.seek.pending = Some(target_ns);
        self.seek.due = Some(Instant::now() + SEEK_DEBOUNCE);
        self.seek.accurate = false;
    }

    /// Step one frame, pausing first (#281).
    ///
    /// A flushing `ACCURATE` seek per frame is wasteful — a flush trio, a
    /// decoder reset and a keyframe re-decode to advance by one frame
    /// duration — but it is correct, and it is built out of a path that
    /// already works. The cheaper answer is a real `Event::Step` that a paced
    /// sink consumes by releasing exactly N frames; that design is written up
    /// in `plans/30_iced_player.md` and deliberately not built here.
    ///
    /// Backward stepping is a backward seek like any other. Decoding
    /// backwards is what the engine cannot do; seeking backwards it does
    /// every time an arrow key is pressed.
    fn step(&mut self, frames: i32) -> Task<Message> {
        if self.refuse_live("it cannot be stepped through") {
            return Task::none();
        }
        let Some(frame) = self
            .source()
            .and_then(|s| s.video.as_ref())
            .and_then(|v| v.frame_duration())
        else {
            // Guessing 30 fps here would step 33 ms and call it a frame. The
            // container said nothing; say so.
            self.note(
                Level::Warning,
                "this file does not state a frame rate, so it cannot be stepped",
            );
            return Task::none();
        };

        // Stepping is a paused gesture: it is how you look at one frame.
        let task = if self.paused {
            Task::none()
        } else {
            self.update(Message::TogglePause)
        };

        let target = step_target(self.step_origin(), frame, frames, self.duration());

        // No debounce: holding `.` should step frame by frame, not coalesce
        // four presses into one. And ACCURATE, or the seek lands on the
        // previous keyframe and the picture goes backwards instead of on.
        self.seek.pending = Some(target);
        self.seek.due = None;
        self.seek.accurate = true;
        self.dispatch_seek();
        task
    }

    /// Where a step counts from.
    ///
    /// The last aim if there is one, for the same reason `seek_relative`
    /// walks from it: `position()` does not move until the seek's Segment
    /// lands, so counting from it would make the second of two quick steps
    /// undo the first.
    fn step_origin(&self) -> i64 {
        self.seek.target().map(|t| t as i64).unwrap_or_else(|| {
            self.position
                .to_option()
                .map(|p| p.nanos() as i64)
                .unwrap_or(0)
        })
    }

    /// Send the accumulated seek, once the debounce has expired and the last
    /// one is out of the way.
    fn dispatch_seek(&mut self) {
        let Some(engine) = &self.engine else {
            return;
        };
        let now = Instant::now();
        if self.seek.due.is_some_and(|due| now < due) {
            return;
        }
        let Some(target) = self.seek.pending else {
            return;
        };
        // At most one in flight — but do not wait forever for a `SeekDone`
        // that may have been lost. Dispatching twice is harmless: the engine
        // takes the newest.
        if self.seek.in_flight.is_some()
            && self.seek.sent.is_some_and(|at| now - at < SEEK_SUPERSEDE)
        {
            return;
        }

        let mut event = SeekEvent::new_time(ClockTime::from_nanos(target));
        if self.seek.accurate {
            // `new_time` is FLUSH | KEY_UNIT, and `with_flags` replaces
            // rather than ORs — so the whole set has to be restated.
            //
            // SNAP_BEFORE matters as much as ACCURATE here, and it is not
            // obvious: the per-container default snap is *forward* for MKV,
            // so a step from 600 ms to 700 ms would land on the keyframe at
            // 1000 ms — a step forward that skips most of a GOP. Snapping
            // backward puts the decoder at the keyframe before the target and
            // ACCURATE makes it decode-but-drop the gap, so the frame that
            // appears is the one that was asked for.
            event = event.with_flags(
                SeekFlags::FLUSH
                    | SeekFlags::KEY_UNIT
                    | SeekFlags::ACCURATE
                    | SeekFlags::SNAP_BEFORE,
            );
        }
        let seqnum = event.seqnum();
        if engine.handle().dispatch_seek(event) {
            self.seek.in_flight = Some((seqnum, target));
            self.seek.sent = Some(now);
        } else {
            self.note(Level::Warning, "this source cannot seek");
        }
        self.seek.pending = None;
        self.seek.due = None;
        self.seek.accurate = false;
    }

    /// Ask the pipeline to play at `rate` (#280).
    ///
    /// An `INSTANT_RATE_CHANGE` seek: no flush, no repositioning, and it
    /// terminates at the sinks — so it works on a live pipeline that cannot
    /// seek at all. Audio goes silent above or below 1x, because `AlsaSink`
    /// plays at the hardware rate and there is no pitch-preserving
    /// time-stretch in the tree; it keeps writing silence at the running-time
    /// rate so the clock — which that sink provides — stays true and video
    /// stays locked to it.
    fn set_speed(&mut self, rate: f64) {
        // 1x is always allowed: it is how a rate carried over from a file
        // is put back.
        if rate != 1.0 && self.refuse_live("it plays at the speed it is sent") {
            return;
        }
        let Some(engine) = &self.engine else {
            return;
        };
        if engine
            .handle()
            .dispatch_seek(SeekEvent::new_instant_rate(rate))
        {
            self.speed = rate;
        } else {
            // A sign flip, or nothing playing yet. Reverse needs a real seek.
            self.note(Level::Warning, format!("cannot play at {rate}x"));
        }
    }

    fn apply_volume(&self) {
        if let Some(engine) = &self.engine {
            self.apply_volume_to(engine);
        }
    }

    fn apply_volume_to(&self, engine: &Engine) {
        engine.set_volume(volume_factor(self.muted || self.hushed, self.volume_db));
    }

    fn view(&self) -> Element<'_, Message> {
        let video: Element<'_, Message> = match self.mailbox() {
            Some(mailbox) => iced::widget::shader(parallax_iced::VideoView::new(mailbox))
                .width(iced::Fill)
                .height(iced::Fill)
                .into(),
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

    fn subscription(&self) -> Subscription<Message> {
        let mut subs = vec![
            iced::time::every(TICK).map(|_| Message::Tick),
            keyboard::listen()
                .with(self.location_input.is_some())
                .filter_map(|(typing, event)| match event {
                    keyboard::Event::KeyPressed { key, .. } if typing => {
                        shortcut_while_typing(&key)
                    }
                    keyboard::Event::KeyPressed { key, modifiers, .. } => {
                        shortcut_with(&key, modifiers)
                    }
                    _ => None,
                }),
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

/// The key map. Deliberately the one the old player had, plus the diagnostics
/// panel — muscle memory is a feature.
fn shortcut(key: &Key) -> Option<Message> {
    match key {
        Key::Named(Named::Space) => Some(Message::TogglePause),
        Key::Named(Named::ArrowLeft) => Some(Message::SeekBy(-10)),
        Key::Named(Named::ArrowRight) => Some(Message::SeekBy(10)),
        Key::Named(Named::ArrowUp) => Some(Message::VolumeBy(2.0)),
        Key::Named(Named::ArrowDown) => Some(Message::VolumeBy(-2.0)),
        // Escape *leaves* fullscreen rather than toggling into it, which is
        // what every other application does with it; `f` is the toggle. What
        // it does from a window is decided in `update`, where the state is.
        Key::Named(Named::Escape) => Some(Message::Escape),
        Key::Character(c) => match c.as_str() {
            "q" => Some(Message::Quit),
            "f" => Some(Message::ToggleFullscreen),
            "m" => Some(Message::ToggleMute),
            "i" => Some(Message::ToggleStats),
            "." => Some(Message::StepBy(1)),
            "," => Some(Message::StepBy(-1)),
            "c" => Some(Message::Snapshot),
            "d" => Some(Message::DumpGraph),
            "+" | "=" => Some(Message::SubtitleSize(2.0)),
            "-" => Some(Message::SubtitleSize(-2.0)),
            "o" => Some(Message::OpenDialog),
            "p" => Some(Message::TogglePlaylist),
            "n" => Some(Message::Next),
            "b" => Some(Message::Previous),
            "r" => Some(Message::CycleRepeat),
            "s" => Some(Message::CycleSpeed),
            "a" => Some(Message::CycleTrack(engine::TrackKind::Audio)),
            "j" => Some(Message::CycleTrack(engine::TrackKind::Subtitle)),
            "?" => Some(Message::ToggleShortcuts),
            " " => Some(Message::TogglePause),
            _ => None,
        },
        Key::Named(Named::F1) => Some(Message::ToggleShortcuts),
        Key::Named(Named::F11) => Some(Message::ToggleFullscreen),
        Key::Named(Named::Home) => Some(Message::JumpTo(Edge::Start)),
        Key::Named(Named::End) => Some(Message::JumpTo(Edge::End)),
        // Media keys reach the focused window on some desktops; on others
        // the desktop takes them and they arrive over MPRIS (#318), as the
        // same commands.
        Key::Named(Named::MediaPlayPause) => Some(Message::TogglePause),
        Key::Named(Named::MediaPlay) => Some(Message::Remote(mpris::Command::Play)),
        Key::Named(Named::MediaPause) => Some(Message::Remote(mpris::Command::Pause)),
        Key::Named(Named::MediaStop) => Some(Message::Remote(mpris::Command::Stop)),
        Key::Named(Named::MediaTrackNext) => Some(Message::Next),
        Key::Named(Named::MediaTrackPrevious) => Some(Message::Previous),
        Key::Named(Named::MediaFastForward) => Some(Message::SeekBy(10)),
        Key::Named(Named::MediaRewind) => Some(Message::SeekBy(-10)),
        _ => None,
    }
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

/// `xesam:url` for what is playing: a file's URI, or the address as it was
/// opened — unless it carries a user and password or a query. The bus is
/// readable by anything in the session, and a signed address keeps its
/// token in the query; a query cannot be told apart from one that holds
/// only an id, so no address with one is published. (A YouTube address is
/// opened as `youtube.com/…`; the googlevideo one, credentials in its path,
/// is never the one opened.)
fn remote_url(location: &Location) -> Option<String> {
    match location {
        Location::File(path) => Some(instance::file_uri(path)),
        Location::Url(url) => {
            let rest = url.split_once("://").map_or(url.as_str(), |(_, rest)| rest);
            let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
            (!authority.contains('@') && !url.contains('?')).then(|| url.clone())
        }
    }
}

/// An MPRIS position (µs, signed, off the bus) as nanoseconds, or `None`
/// for one before the start or past what the player's clock can name.
fn remote_position_ns(at_us: i64) -> Option<u64> {
    u64::try_from(at_us).ok()?.checked_mul(1000)
}

/// The key map, with the bindings that need a modifier: Shift+F10 (the
/// desktop's "open the context menu") opens ⚙, Shift+←/→ seek finely,
/// Ctrl+L opens an address and Ctrl+Q quits.
fn shortcut_with(key: &Key, modifiers: Modifiers) -> Option<Message> {
    match key {
        // Each chord exactly: Ctrl+Shift+← is not Shift+←.
        Key::Named(Named::F10) if modifiers == Modifiers::SHIFT => {
            Some(Message::OpenMenu(Menu::Options))
        }
        Key::Named(Named::ArrowLeft) if modifiers == Modifiers::SHIFT => {
            Some(Message::SeekFine(-1))
        }
        Key::Named(Named::ArrowRight) if modifiers == Modifiers::SHIFT => {
            Some(Message::SeekFine(1))
        }
        Key::Character(c) if modifiers == Modifiers::CTRL && c.as_str() == "l" => {
            Some(Message::OpenLocation)
        }
        Key::Character(c) if modifiers == Modifiers::CTRL && c.as_str() == "q" => {
            Some(Message::Quit)
        }
        // A chord that is not ours is somebody else's — the compositor's,
        // usually — and must not fall through to the letter it contains:
        // Ctrl+Q is not `q`.
        _ if modifiers.control() || modifiers.alt() || modifiers.logo() => None,
        _ => shortcut(key),
    }
}

/// What a key does while an address is being typed: nothing, except Escape.
///
/// The key map is letters — `q` quits, `f` goes fullscreen — and a text
/// field does not stop the window from hearing them. Typing an address with
/// a `q` in it must not close the player.
fn shortcut_while_typing(key: &Key) -> Option<Message> {
    matches!(key, Key::Named(Named::Escape)).then_some(Message::Escape)
}

/// A key, as the shortcuts sheet names it and as [`shortcut_with`] matches
/// it.
#[derive(Debug, Clone, Copy)]
pub enum Hotkey {
    /// A named key.
    Named(Named),
    /// A character key.
    Char(&'static str),
    /// A named key with Shift held.
    Shift(Named),
    /// A character key with Ctrl held.
    Ctrl(&'static str),
}

impl Hotkey {
    /// How the sheet writes it.
    pub fn label(self) -> String {
        fn named(key: Named) -> String {
            match key {
                Named::Space => "Space".into(),
                Named::ArrowLeft => "←".into(),
                Named::ArrowRight => "→".into(),
                Named::ArrowUp => "↑".into(),
                Named::ArrowDown => "↓".into(),
                Named::Escape => "Esc".into(),
                Named::Home => "Home".into(),
                Named::End => "End".into(),
                other => format!("{other:?}"),
            }
        }
        match self {
            Self::Named(key) => named(key),
            Self::Char(c) => c.to_uppercase(),
            Self::Shift(key) => format!("Shift+{}", named(key)),
            Self::Ctrl(c) => format!("Ctrl+{}", c.to_uppercase()),
        }
    }

    /// The key event it is.
    #[cfg(test)]
    fn event(self) -> (Key, Modifiers) {
        match self {
            Self::Named(key) => (Key::Named(key), Modifiers::empty()),
            Self::Char(c) => (Key::Character(c.into()), Modifiers::empty()),
            Self::Shift(key) => (Key::Named(key), Modifiers::SHIFT),
            Self::Ctrl(c) => (Key::Character(c.into()), Modifiers::CTRL),
        }
    }
}

/// One group of the shortcuts sheet: its name, then `(keys, what they do)`.
type ShortcutGroup = (&'static str, &'static [(&'static [Hotkey], &'static str)]);

/// Every key the player answers, as the shortcuts sheet (`?`) lists them.
///
/// A test runs each through [`shortcut_with`], so the sheet cannot advertise
/// a key that does nothing.
pub const SHORTCUTS: &[ShortcutGroup] = &[
    (
        "Playback",
        &[
            (&[Hotkey::Named(Named::Space)], "Play / pause"),
            (
                &[
                    Hotkey::Named(Named::ArrowLeft),
                    Hotkey::Named(Named::ArrowRight),
                ],
                "Back / forward 10 seconds — live: → to the live edge",
            ),
            (
                &[
                    Hotkey::Shift(Named::ArrowLeft),
                    Hotkey::Shift(Named::ArrowRight),
                ],
                "Back / forward 1 second, to the frame",
            ),
            (
                &[Hotkey::Named(Named::Home), Hotkey::Named(Named::End)],
                "Start / end",
            ),
            (
                &[Hotkey::Char(","), Hotkey::Char(".")],
                "Previous / next frame",
            ),
            (&[Hotkey::Char("s")], "Next playback speed"),
            (&[Hotkey::Char("r")], "Repeat: off, all, one"),
            (
                &[Hotkey::Char("b"), Hotkey::Char("n")],
                "Previous / next file",
            ),
        ],
    ),
    (
        "Sound",
        &[
            (
                &[
                    Hotkey::Named(Named::ArrowUp),
                    Hotkey::Named(Named::ArrowDown),
                ],
                "Volume up / down",
            ),
            (&[Hotkey::Char("m")], "Mute"),
            (&[Hotkey::Char("a")], "Next audio track"),
        ],
    ),
    (
        "View",
        &[
            (
                &[Hotkey::Char("f"), Hotkey::Named(Named::F11)],
                "Fullscreen",
            ),
            (&[Hotkey::Named(Named::Escape)], "Close, leave fullscreen"),
            (
                &[Hotkey::Char("+"), Hotkey::Char("-")],
                "Larger / smaller subtitles",
            ),
            (&[Hotkey::Char("j")], "Next subtitle track, then off"),
            (&[Hotkey::Shift(Named::F10)], "Playback options"),
            (&[Hotkey::Char("p")], "Queue"),
            (&[Hotkey::Char("i")], "Statistics"),
            (
                &[Hotkey::Char("?"), Hotkey::Named(Named::F1)],
                "Keyboard shortcuts",
            ),
        ],
    ),
    (
        "General",
        &[
            (&[Hotkey::Char("o")], "Open…"),
            (&[Hotkey::Ctrl("l")], "Open Location…"),
            (&[Hotkey::Char("c")], "Take snapshot"),
            (&[Hotkey::Char("d")], "Write the pipeline graph"),
            (&[Hotkey::Char("q"), Hotkey::Ctrl("q")], "Quit"),
        ],
    ),
];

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
mod tests {
    use super::*;

    /// The TS reader's per-packet warning stays out of a log unless the
    /// crate is asked for by name.
    #[test]
    fn the_ts_reader_is_quiet_unless_asked_for() {
        assert!(
            log_filter(None)
                .to_string()
                .contains("mpeg2ts_reader::packet=error")
        );
        assert!(
            log_filter(Some("info"))
                .to_string()
                .contains("mpeg2ts_reader::packet=error")
        );
        let asked = log_filter(Some("info,mpeg2ts_reader=warn")).to_string();
        assert!(!asked.contains("=error"), "{asked}");
    }

    #[test]
    fn the_controls_only_get_out_of_the_way_of_playback() {
        let long = CONTROLS_LINGER + Duration::from_secs(1);
        assert!(
            controls_visible(false, false, long),
            "nothing playing: nothing to hide for"
        );
        assert!(
            controls_visible(true, true, long),
            "paused: someone is about to touch it"
        );
        assert!(controls_visible(true, false, Duration::ZERO), "just used");
        assert!(
            !controls_visible(true, false, long),
            "playing and idle: get out of the way"
        );
    }

    #[test]
    fn an_unknown_duration_reads_as_unknown_not_as_zero() {
        // The distinction matters beyond cosmetics: clamping a seek against a
        // zero duration sends every one of them to the start.
        assert_eq!(ui::timecode(ClockTime::NONE, ClockTime::NONE), "--:--");
        assert_eq!(ui::timecode(ClockTime::ZERO, ClockTime::NONE), "0:00");
        let short = ClockTime::from_secs(7 * 60);
        assert_eq!(ui::timecode(ClockTime::from_millis(125_500), short), "2:05");
    }

    #[test]
    fn a_clock_grows_an_hours_field_for_a_long_file() {
        let film = ClockTime::from_secs(2 * 3600);
        // Both labels share the long format, so neither changes width when
        // the hour turns.
        assert_eq!(ui::timecode(ClockTime::from_secs(65), film), "0:01:05");
        assert_eq!(ui::timecode(film, film), "2:00:00");
        // An hour in with no known length still needs the hours.
        assert_eq!(
            ui::timecode(ClockTime::from_secs(3725), ClockTime::NONE),
            "1:02:05"
        );
    }

    #[test]
    fn the_speed_menu_spells_rates_like_showtime() {
        assert_eq!(ui::speed_label(1.0), "1.0×");
        assert_eq!(ui::speed_label(0.5), "0.5×");
        assert_eq!(ui::speed_label(1.25), "1.25×");
        assert_eq!(ui::speed_label(2.0), "2.0×");
    }

    /// The sheet is built from the same table the keys are matched against,
    /// so it cannot advertise a key that does nothing.
    #[test]
    fn every_key_on_the_shortcuts_sheet_does_something() {
        for (group, entries) in SHORTCUTS {
            for (keys, action) in *entries {
                for hotkey in *keys {
                    let (key, modifiers) = hotkey.event();
                    assert!(
                        shortcut_with(&key, modifiers).is_some(),
                        "{group}: {} ({action}) is listed but unbound",
                        hotkey.label()
                    );
                }
            }
        }
    }

    #[test]
    fn the_track_keys_go_round_sound_and_through_subtitles_to_off() {
        // Sound: round its tracks, never off, and one track is nowhere to go.
        assert_eq!(next_track(&[1, 2, 5], Some(1), false), Some(Some(2)));
        assert_eq!(next_track(&[1, 2, 5], Some(5), false), Some(Some(1)));
        assert_eq!(next_track(&[1, 2, 5], None, false), Some(Some(1)));
        assert_eq!(next_track(&[1], Some(1), false), None);
        assert_eq!(next_track(&[], None, false), None);
        // Subtitles: off, each track, off again — one track is enough.
        assert_eq!(next_track(&[3, 4], None, true), Some(Some(3)));
        assert_eq!(next_track(&[3, 4], Some(3), true), Some(Some(4)));
        assert_eq!(next_track(&[3, 4], Some(4), true), Some(None));
        assert_eq!(next_track(&[3], Some(3), true), Some(None));
        assert_eq!(next_track(&[], None, true), None);
        // A choice left over from another file is not among these tracks.
        assert_eq!(next_track(&[3, 4], Some(9), true), Some(Some(3)));
        // …so the key starts from what is playing instead, and the first
        // press moves on from it.
        assert_eq!(current_track(&[1, 2], Some(9), Some(1)), Some(1));
        assert_eq!(current_track(&[1, 2], Some(2), Some(1)), Some(2));
        assert_eq!(current_track(&[1, 2], None, Some(1)), Some(1));
        assert_eq!(current_track(&[3, 4], Some(9), None), None);
        assert_eq!(
            next_track(&[1, 2], current_track(&[1, 2], Some(9), Some(1)), false),
            Some(Some(2))
        );

        assert!(matches!(
            shortcut(&Key::Character("a".into())),
            Some(Message::CycleTrack(engine::TrackKind::Audio))
        ));
        assert!(matches!(
            shortcut(&Key::Character("j".into())),
            Some(Message::CycleTrack(engine::TrackKind::Subtitle))
        ));
    }

    #[test]
    fn shift_f10_opens_the_options_and_plain_f10_does_not() {
        assert!(matches!(
            shortcut_with(&Key::Named(Named::F10), Modifiers::SHIFT),
            Some(Message::OpenMenu(Menu::Options))
        ));
        assert!(shortcut_with(&Key::Named(Named::F10), Modifiers::empty()).is_none());
        assert!(matches!(
            shortcut_with(&Key::Character("?".into()), Modifiers::SHIFT),
            Some(Message::ToggleShortcuts)
        ));
    }

    #[test]
    fn a_seek_target_leads_the_position_it_has_not_reached_yet() {
        let mut seek = SeekState::default();
        assert_eq!(seek.target(), None);
        seek.in_flight = Some((7, 5_000_000_000));
        assert_eq!(seek.target(), Some(5_000_000_000));
        // A newer press supersedes the one in flight, so the bar leads to the
        // newest target rather than snapping back to the old one.
        seek.pending = Some(9_000_000_000);
        assert_eq!(seek.target(), Some(9_000_000_000));
    }

    #[test]
    fn the_key_map_is_the_one_people_already_know() {
        use iced::keyboard::key::Named;
        assert!(matches!(
            shortcut(&Key::Named(Named::Space)),
            Some(Message::TogglePause)
        ));
        assert!(matches!(
            shortcut(&Key::Named(Named::ArrowLeft)),
            Some(Message::SeekBy(-10))
        ));
        assert!(matches!(
            shortcut(&Key::Character("q".into())),
            Some(Message::Quit)
        ));
        assert!(matches!(
            shortcut(&Key::Character("s".into())),
            Some(Message::CycleSpeed)
        ));
        assert!(matches!(
            shortcut(&Key::Character("n".into())),
            Some(Message::Next)
        ));
        assert!(matches!(
            shortcut(&Key::Character("b".into())),
            Some(Message::Previous)
        ));
        assert!(matches!(
            shortcut(&Key::Character("p".into())),
            Some(Message::TogglePlaylist)
        ));
        assert!(matches!(
            shortcut(&Key::Character(".".into())),
            Some(Message::StepBy(1))
        ));
        assert!(matches!(
            shortcut(&Key::Character(",".into())),
            Some(Message::StepBy(-1))
        ));
        assert!(shortcut(&Key::Character("z".into())).is_none());
    }

    /// `s` walks the speeds and wraps, so one key reaches every rate (#280).
    #[test]
    fn the_speed_key_cycles_through_every_rate_and_wraps() {
        // The table is deliberately not sorted: 1x first, because that is
        // where a player starts and where a user most wants to get back to.
        // The cycle follows the table's own order.
        let next = |from: f64| {
            SPEEDS
                .iter()
                .copied()
                .find(|s| *s > from + 1e-6)
                .unwrap_or(SPEEDS[0])
        };
        assert_eq!(next(1.0), 1.25);
        assert_eq!(next(1.25), 1.5);
        assert_eq!(next(1.5), 2.0);
        // Past the fastest it wraps to the front rather than sticking.
        assert_eq!(next(2.0), 1.0);
        // Half speed is below everything, so it steps up into the sequence.
        assert_eq!(next(0.5), 1.0);
        assert!(SPEEDS.iter().all(|s| *s > 0.0), "no reverse: see SPEEDS");
    }

    /// The rule that keeps two pipelines from being alive at once (#276).
    ///
    /// `PipelineHandle` has no `Drop`: dropping one detaches its tasks and
    /// leaves a live pipeline behind, sound device and all. So an engine
    /// exists only in `Stage::Playing`, and every path out of it goes through
    /// a teardown — of which there is never more than one.
    #[test]
    fn pressing_next_during_a_teardown_does_not_start_a_second_one() {
        assert_eq!(Stage::Playing.open(), Open::Teardown);
        // The second, third and tenth press all land here: the target is
        // replaced, nothing is spawned.
        assert_eq!(Stage::TearingDown { next: None }.open(), Open::Wait);
        assert_eq!(
            Stage::TearingDown {
                next: Some(request(7))
            }
            .open(),
            Open::Wait
        );
        // Nothing is running, so there is nothing to wind down first.
        assert_eq!(Stage::Idle.open(), Open::Probe);
        assert_eq!(Stage::Probing(request(1)).open(), Open::Probe);
    }

    /// An Iced task cannot be cancelled, so a superseded probe still answers.
    #[test]
    fn only_the_probe_being_waited_for_is_built() {
        let stage = Stage::Probing(request(4));
        assert!(stage.accepts_probe(4));
        assert!(!stage.accepts_probe(3), "an older request was superseded");
        assert!(!stage.accepts_probe(5), "and there is no newer one yet");

        // Nothing else accepts one at all — building while a pipeline is
        // running or winding down is the leak this prevents.
        assert!(!Stage::Playing.accepts_probe(4));
        assert!(!Stage::Idle.accepts_probe(4));
        assert!(!Stage::TearingDown { next: None }.accepts_probe(4));
    }

    /// A cloned message must be harmless, not an error (#276).
    #[test]
    fn a_probe_result_can_only_be_taken_once() {
        let cell = ProbeCell::new(Err("no".into()));
        let clone = cell.clone();
        assert!(cell.take().is_some());
        // The clone finds it emptied and does nothing, which is right: the
        // request it answers has already been dealt with.
        assert!(clone.take().is_none());
        assert!(cell.take().is_none());
    }

    /// One bad file in a directory is normal; a whole directory of them is
    /// not a reason to spin forever (#276).
    #[test]
    fn skipping_stops_after_a_full_lap_of_failures() {
        // A single file has nowhere to skip to.
        assert!(!give_up(1, 1));
        assert!(!give_up(9, 1));
        // Part way through a list, keep going.
        assert!(!give_up(1, 3));
        assert!(!give_up(2, 3));
        // A full lap with nothing playable is the end of it.
        assert!(give_up(3, 3));
        assert!(give_up(4, 3));
    }

    fn request(seq: u64) -> Request {
        Request {
            seq,
            index: 0,
            location: "f.mp4".into(),
            quality: None,
            low_latency: false,
            session: None,
            no_audio: false,
            offer: false,
        }
    }

    /// Stepping refuses rather than guessing (#281).
    ///
    /// `Framerate::default()` is 30 fps, so "unknown" and "30" are the same
    /// value on the buffer path — which is why the step size comes from the
    /// container header and why `None` has to mean no.
    #[test]
    fn a_file_that_states_no_frame_rate_cannot_be_stepped() {
        let stream = |rate| engine::VideoStream {
            codec: engine::VideoCodecKind::H264,
            width: 64,
            height: 64,
            frame_rate: rate,
            bit_depth: None,
        };
        assert_eq!(stream(None).frame_duration(), None);
        assert_eq!(
            stream(Some(25.0)).frame_duration(),
            Some(Duration::from_millis(40))
        );
        // A container stating nonsense has said nothing useful.
        assert_eq!(stream(Some(0.0)).frame_duration(), None);
        assert_eq!(stream(Some(-24.0)).frame_duration(), None);
        assert_eq!(stream(Some(f64::NAN)).frame_duration(), None);
        assert_eq!(stream(Some(f64::INFINITY)).frame_duration(), None);
        // Past any real file, and the guard that keeps steps off zero.
        assert_eq!(stream(Some(100_000.0)).frame_duration(), None);
        assert!(stream(Some(1000.0)).frame_duration().is_some());
    }

    /// Where a step lands (#281).
    #[test]
    fn a_step_moves_by_exactly_one_frame_and_stops_at_the_ends() {
        let frame = Duration::from_millis(100);
        let two_seconds = ClockTime::from_nanos(2_000_000_000);

        // Forward and back, one frame at a time.
        assert_eq!(step_target(500_000_000, frame, 1, two_seconds), 600_000_000);
        assert_eq!(
            step_target(500_000_000, frame, -1, two_seconds),
            400_000_000
        );
        assert_eq!(step_target(500_000_000, frame, 4, two_seconds), 900_000_000);

        // The start is a floor, not a wrap.
        assert_eq!(step_target(50_000_000, frame, -1, two_seconds), 0);
        assert_eq!(step_target(0, frame, -10, two_seconds), 0);

        // The end is a ceiling, one nanosecond inside the duration.
        assert_eq!(
            step_target(1_950_000_000, frame, 1, two_seconds),
            1_999_999_999
        );

        // An unknown duration does not clamp to zero — that is the trap a
        // Segment-Duration-less MKV sets, and it would send every step to
        // the start of the file.
        assert_eq!(
            step_target(1_950_000_000, frame, 1, ClockTime::NONE),
            2_050_000_000
        );
    }

    /// A wheel notch is an arrow key, and a touchpad flick is not a lurch.
    #[test]
    fn the_wheel_moves_the_volume_the_way_the_arrow_keys_do() {
        use iced::mouse::ScrollDelta;
        assert_eq!(volume_step(ScrollDelta::Lines { x: 0.0, y: 1.0 }), 2.0);
        assert_eq!(volume_step(ScrollDelta::Lines { x: 0.0, y: -1.0 }), -2.0);
        // Horizontal scrolling is not a volume gesture.
        assert_eq!(volume_step(ScrollDelta::Lines { x: 5.0, y: 0.0 }), 0.0);
        // Pixels: 50 to a notch.
        assert_eq!(volume_step(ScrollDelta::Pixels { x: 0.0, y: 50.0 }), 2.0);
        assert_eq!(volume_step(ScrollDelta::Pixels { x: 0.0, y: 25.0 }), 1.0);
        // An inertial flick is clamped rather than swinging the whole range.
        assert_eq!(volume_step(ScrollDelta::Pixels { x: 0.0, y: 5000.0 }), 6.0);
        assert_eq!(volume_step(ScrollDelta::Lines { x: 0.0, y: -40.0 }), -6.0);
    }

    /// A player with nothing open, as the window starts.
    fn idle_player() -> Player {
        let args = Args::try_parse_from(["parallax-player"]).expect("no arguments parse");
        Player::boot(args, None).0
    }

    /// A player in the middle of a live stream: a real pipeline, fed by a
    /// playlist on a local server that lists five segments and has not
    /// ended. The site is returned so a test can move the broadcast along.
    async fn live_player() -> (Player, stream::fixture::Site) {
        use stream::fixture;
        let site = fixture::site(&fixture::segments(6).await);
        site.lock().unwrap().insert(
            "/live/playlist.m3u8".into(),
            fixture::playlist(0, 5, &[], false),
        );
        let player = playing(&site, "/live/playlist.m3u8").await;
        (player, site)
    }

    /// A player playing what `site` serves at `path`.
    async fn playing(site: &stream::fixture::Site, path: &str) -> Player {
        let addr = stream::fixture::serve(site.clone()).await;
        let url = format!("http://{addr}{path}");
        let probed = engine::probe_url(&url, &stream::StreamOptions::default())
            .await
            .expect("the stream opens");
        let options = Options {
            hwdec: engine::HwDec::Off,
            audio: false,
            sync: false,
            ..Options::default()
        };
        let mut player = idle_player();
        player.playlist.extend([Location::Url(url)]);
        player.playlist.select(0);
        player.engine = Some(Engine::build(probed, &options).expect("the pipeline builds"));
        player.stage = Stage::Playing;
        player
    }

    /// A player playing the H.264/AAC fixture file, as a freshly opened file
    /// is: its track serial taken, nothing seeked yet.
    fn playing_file() -> Player {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/tiny_h264_aac.mkv");
        let probed = engine::probe(&path).expect("the fixture probes");
        let options = Options {
            hwdec: engine::HwDec::Off,
            audio: false,
            sync: false,
            ..Options::default()
        };
        let mut player = idle_player();
        player.playlist.extend([Location::File(path)]);
        player.playlist.select(0);
        player.engine = Some(Engine::build(probed, &options).expect("the pipeline builds"));
        player.stage = Stage::Playing;
        player.track_serial = 1;
        player
    }

    /// What the desktop's media controls are shown (#318): nothing, then the
    /// file — its name, where it is, how long, and that it can be moved in.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_media_controls_are_shown_what_is_open() {
        let idle = idle_player().remote_state();
        assert_eq!(idle.status, mpris::Status::Stopped);
        assert_eq!(idle.track, None);
        assert!(!idle.can_seek && !idle.can_next && !idle.can_previous);
        assert_eq!(idle.rates, (0.5, 2.0), "the slowest and fastest of SPEEDS");

        let mut player = playing_file();
        let state = player.remote_state();
        assert_eq!(state.status, mpris::Status::Playing);
        let track = state.track.expect("a track");
        assert_eq!(track.id, 1);
        assert_eq!(track.title, "tiny_h264_aac");
        assert!(
            track
                .url
                .as_deref()
                .is_some_and(|u| u.starts_with("file:///")
                    && u.ends_with("/tests/fixtures/tiny_h264_aac.mkv")),
            "{:?}",
            track.url
        );
        // What the container states: a little over its two seconds.
        assert_eq!(
            track.length_us,
            Some((player.duration().nanos() / 1000) as i64)
        );
        assert!(
            track
                .length_us
                .is_some_and(|l| (2_000_000..2_100_000).contains(&l))
        );
        assert!(state.can_seek);

        player.paused = true;
        assert_eq!(player.remote_state().status, mpris::Status::Paused);
        player.ended = true;
        assert_eq!(player.remote_state().status, mpris::Status::Stopped);
    }

    /// A position is for the track it names: an answer about another one is
    /// ignored, as is a position past the end (#318).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_remote_position_moves_only_the_track_it_names() {
        let mut player = playing_file();
        let at = |track: u64, at_us: i64| {
            Message::Remote(mpris::Command::SetPosition {
                track: mpris::track_path(track),
                at_us,
            })
        };
        let _ = player.update(at(2, 500_000));
        assert_eq!(player.seek.target(), None, "another track's position");
        let _ = player.update(at(1, 3_000_000));
        assert_eq!(player.seek.target(), None, "past the end");
        let _ = player.update(at(1, -1));
        assert_eq!(player.seek.target(), None, "before the start");
        let _ = player.update(at(1, 500_000));
        assert_eq!(player.seek.target(), Some(500_000_000));

        // A relative seek is the arrow keys' at any offset.
        let _ = player.update(Message::Remote(mpris::Command::Seek(250_000)));
        assert_eq!(player.seek.target(), Some(750_000_000));
    }

    /// Volume over the bus is linear, the player's is in dB: the two must
    /// name the same level, and zero is a mute (#318).
    #[test]
    fn a_remote_volume_is_the_players_volume() {
        let mut player = idle_player();
        let _ = player.update(Message::Remote(mpris::Command::Volume(0.5)));
        assert!(
            (player.volume_db - -6.0206).abs() < 1e-3,
            "{}",
            player.volume_db
        );
        assert!(!player.muted);
        assert!((player.remote_state().volume - 0.5).abs() < 1e-6);

        let _ = player.update(Message::Remote(mpris::Command::Volume(0.0)));
        assert!(player.muted);
        assert_eq!(player.remote_state().volume, 0.0);
        assert!(
            (player.volume_db - -6.0206).abs() < 1e-3,
            "a mute keeps the level"
        );

        // Past the player's range is held at its top.
        let _ = player.update(Message::Remote(mpris::Command::Volume(10.0)));
        assert_eq!(player.volume_db, 6.0);
        assert!(!player.muted);

        // A value that is not a number is not a volume.
        for volume in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let _ = player.update(Message::Remote(mpris::Command::Volume(volume)));
            assert_eq!(player.volume_db, 6.0, "{volume}");
            assert!(!player.muted, "{volume}");
        }
    }

    /// Nor is it a rate, a position or anything else the bus can send.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn what_the_bus_sends_is_checked_before_it_is_used() {
        let mut player = playing_file();
        let before = player.notices.len();
        for rate in [f64::NAN, f64::INFINITY] {
            let _ = player.update(Message::Remote(mpris::Command::Rate(rate)));
            assert_eq!(player.speed, 1.0, "{rate}");
        }
        assert_eq!(player.notices.len(), before, "nothing was tried");

        assert_eq!(remote_position_ns(500_000), Some(500_000_000));
        assert_eq!(remote_position_ns(-1), None);
        assert_eq!(remote_position_ns(i64::MAX), None, "past the clock");
        let _ = player.update(Message::Remote(mpris::Command::SetPosition {
            track: mpris::track_path(1),
            at_us: i64::MAX,
        }));
        assert_eq!(player.seek.target(), None);
    }

    #[test]
    fn the_remote_loop_status_is_the_repeat_mode() {
        let mut player = idle_player();
        use playlist::Repeat;
        for repeat in [Repeat::One, Repeat::All, Repeat::Off] {
            let _ = player.update(Message::Remote(mpris::Command::Loop(repeat)));
            assert_eq!(player.playlist.repeat, repeat);
            assert_eq!(player.remote_state().repeat, repeat);
        }
    }

    /// An address goes on the bus as opened — unless it carries a user and
    /// password.
    #[test]
    fn credentials_stay_off_the_bus() {
        assert_eq!(
            remote_url(&Location::Url("https://twitch.tv/somebody".into())).as_deref(),
            Some("https://twitch.tv/somebody")
        );
        assert_eq!(
            remote_url(&Location::Url(
                "https://me:secret@cdn.example/live.m3u8".into()
            )),
            None
        );
        // An `@` further along is not a user.
        assert!(remote_url(&Location::Url("https://example.com/@channel/live".into())).is_some());
        // A query may be a token: none goes out.
        assert_eq!(
            remote_url(&Location::Url(
                "https://cdn.example/live.m3u8?token=x".into()
            )),
            None
        );
        assert_eq!(
            remote_url(&Location::File(PathBuf::from("/films/a b.mkv"))).as_deref(),
            Some("file:///films/a%20b.mkv")
        );
    }

    #[test]
    fn the_media_keys_are_the_transport() {
        let key = |named| shortcut(&Key::Named(named));
        assert!(matches!(
            key(Named::MediaPlayPause),
            Some(Message::TogglePause)
        ));
        assert!(matches!(
            key(Named::MediaPlay),
            Some(Message::Remote(mpris::Command::Play))
        ));
        assert!(matches!(
            key(Named::MediaPause),
            Some(Message::Remote(mpris::Command::Pause))
        ));
        assert!(matches!(
            key(Named::MediaStop),
            Some(Message::Remote(mpris::Command::Stop))
        ));
        assert!(matches!(key(Named::MediaTrackNext), Some(Message::Next)));
        assert!(matches!(
            key(Named::MediaTrackPrevious),
            Some(Message::Previous)
        ));
        assert!(matches!(
            key(Named::MediaFastForward),
            Some(Message::SeekBy(10))
        ));
        assert!(matches!(
            key(Named::MediaRewind),
            Some(Message::SeekBy(-10))
        ));
    }

    fn last_notice(player: &Player) -> &str {
        player
            .notices
            .back()
            .map_or("", |notice| notice.text.as_str())
    }

    /// The seek keys, the frame step and the speed control do nothing on a
    /// live stream — and say so, because a key that silently does nothing
    /// looks like a broken key.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_live_stream_refuses_what_it_cannot_do_and_says_why() {
        let (mut player, _site) = live_player().await;
        assert!(player.live());
        assert!(player.live_badge().unwrap().starts_with("● LIVE"));
        assert_eq!(player.duration(), ClockTime::NONE);

        let _ = player.update(Message::SeekBy(-10));
        assert!(
            last_notice(&player).contains("live stream")
                && last_notice(&player).contains("wound back"),
            "{}",
            last_notice(&player)
        );
        assert_eq!(player.seek.target(), None, "nothing was aimed at");

        let before = player.notices.len();
        let _ = player.update(Message::StepBy(1));
        assert_eq!(player.notices.len(), before + 1);
        assert!(last_notice(&player).contains("stepped"));

        let _ = player.update(Message::SpeedTo(2.0));
        assert_eq!(player.speed, 1.0);
        assert!(last_notice(&player).contains("speed"));

        // Pausing is the one transport control a live stream has.
        let _ = player.update(Message::TogglePause);
        assert!(player.paused);
        let _ = player.update(Message::TogglePause);
        assert!(!player.paused);

        player.engine.take().unwrap().teardown().await;
    }

    /// → on a live stream is "take me to where the broadcast is now" —
    /// what a viewer who paused wants next. It is a seek, not a rebuild:
    /// the pipeline that was playing goes on playing, from the live edge,
    /// and what lay between is never fetched.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_forward_key_puts_a_live_stream_back_at_its_edge() {
        use stream::fixture;
        let site = fixture::site(&fixture::segments(14).await);
        let list = |listed| fixture::playlist(0, listed, &[], false);
        site.lock()
            .unwrap()
            .insert("/live/playlist.m3u8".into(), list(5));
        let mut player = playing(&site, "/live/playlist.m3u8").await;

        // Joined at segment 2 of five, and paused there; the broadcast
        // goes on to fourteen. Nothing has slid out of the window, so
        // nothing but the viewer says "skip ahead".
        let _ = player.update(Message::TogglePause);
        assert!(player.paused);
        site.lock()
            .unwrap()
            .insert("/live/playlist.m3u8".into(), list(14));

        let _ = player.update(Message::SeekBy(10));
        assert!(!player.paused, "going live is watching live");
        assert_eq!(
            player.osd.as_ref().map(|(label, _)| label.as_str()),
            Some("Live")
        );
        assert!(matches!(player.stage, Stage::Playing), "not a rebuild");
        assert!(player.notices.is_empty(), "{:?}", last_notice(&player));
        // A held key is one jump, not thirty playlist requests a second.
        let jumped = player.live_jump;
        let _ = player.update(Message::SeekBy(10));
        assert_eq!(player.live_jump, jumped);

        // Three back from the end of fourteen is segment 11: the picture
        // gets there, and nothing from segments 6 to 10 is ever shown.
        let second = |n: u64| ClockTime::from_secs(n);
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut shown = Vec::new();
        while shown.last().is_none_or(|pts| *pts < second(11)) {
            assert!(
                Instant::now() < deadline,
                "never got to the edge: {shown:?}"
            );
            if let Some(engine) = &player.engine {
                while let Some(paced) = engine
                    .mailbox
                    .take_due(ClockTime::NONE, parallax_iced::DEFAULT_MAX_LATENESS)
                {
                    shown.push(paced.frame.data.metadata().pts);
                }
            }
            let _ = player.update(Message::Tick);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let between: Vec<_> = shown
            .iter()
            .filter(|pts| (second(6)..second(11)).contains(*pts))
            .collect();
        assert!(between.is_empty(), "played on the way: {between:?}");
        let hls = player.engine.as_ref().unwrap().hls.clone().unwrap();
        assert!(hls.media_sequence() >= Some(11));
        assert_eq!(hls.segments_skipped(), 0);

        player.engine.take().unwrap().teardown().await;
    }

    /// Changing quality rebuilds the pipeline, and the rebuild asks for the
    /// stream in the session it was playing in — the playlist it was opened
    /// from goes with the request. Choosing the entry again does not: that
    /// is opening it, and an opening is a new session.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_quality_change_stays_in_the_streams_session() {
        use stream::fixture;
        let site = fixture::site(&fixture::segments(6).await);
        {
            let mut files = site.lock().unwrap();
            files.insert(
                "/live/master.m3u8".into(),
                b"#EXTM3U\n\
                  #EXT-X-STREAM-INF:BANDWIDTH=900000,RESOLUTION=160x120,CODECS=\"avc1.42001f\"\n\
                  playlist.m3u8\n\
                  #EXT-X-STREAM-INF:BANDWIDTH=400000,RESOLUTION=80x60,CODECS=\"avc1.42001f\"\n\
                  low.m3u8\n"
                    .to_vec(),
            );
            for name in ["playlist", "low"] {
                files.insert(
                    format!("/live/{name}.m3u8"),
                    fixture::playlist(0, 5, &[], false),
                );
            }
        }
        let mut player = playing(&site, "/live/master.m3u8").await;
        assert_eq!(player.qualities().len(), 2);
        let next = |player: &Player| match &player.stage {
            Stage::TearingDown {
                next: Some(request),
            } => request.clone(),
            other => panic!("not rebuilding: {other:?}"),
        };

        let _ = player.update(Message::SelectQuality(Some("lowest".into())));
        let request = next(&player);
        assert_eq!(request.quality.as_deref(), Some("lowest"));
        let session = request.session.expect("the playlist it was opened from");
        assert_eq!(session.playlist().variants.len(), 2);

        let _ = player.update(Message::PlayIndex(0));
        assert!(next(&player).session.is_none(), "an opening, not a rebuild");

        // A session is one address's. Left over — however that came about —
        // it is not what another entry is opened from, and it does not
        // outlive the attempt that passed it by.
        let stream = player.playlist.entries()[0].location.clone();
        let other = Location::Url("https://example.com/other/master.m3u8".into());
        player.playlist.extend([other]);
        player.session = Some((stream.clone(), session.clone()));
        let _ = player.update(Message::PlayIndex(1));
        assert!(next(&player).session.is_none(), "another stream's session");
        assert!(player.session.is_none());
        // Nor does one survive a request that could not be made.
        player.session = Some((stream, session));
        let _ = player.play(99);
        assert!(player.session.is_none());
    }

    /// A broadcast that stops is a stream that has ended: said in those
    /// words, as information — not an error, and not a reason to start the
    /// same address again because "repeat" is on.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_live_stream_that_ends_is_over_not_failed() {
        use stream::fixture;
        let (mut player, site) = live_player().await;
        player.playlist.repeat = playlist::Repeat::One;
        site.lock().unwrap().insert(
            "/live/playlist.m3u8".into(),
            fixture::playlist(0, 6, &[], true),
        );

        let deadline = Instant::now() + Duration::from_secs(30);
        while !player.ended {
            assert!(Instant::now() < deadline, "the end never arrived");
            // The host's two jobs, by hand: take frames, and tick.
            if let Some(engine) = &player.engine {
                while engine
                    .mailbox
                    .take_due(ClockTime::NONE, parallax_iced::DEFAULT_MAX_LATENESS)
                    .is_some()
                {}
            }
            let _ = player.update(Message::Tick);
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(player.status, "the stream has ended");
        assert!(player.paused, "the transport offers Play");
        assert!(
            matches!(player.stage, Stage::Playing),
            "nothing was reopened"
        );
        assert!(
            player
                .notices
                .iter()
                .all(|notice| notice.level != Level::Error),
            "an ending is not an error"
        );
        assert!(
            player
                .notices
                .iter()
                .any(|n| n.text == "The stream has ended")
        );

        player.engine.take().unwrap().teardown().await;
    }

    /// A live stream paused until its window has moved on is rejoined at
    /// the live edge when it resumes — and says so, because the picture
    /// jumps and the viewer should know it was not a fault.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_live_stream_paused_past_its_window_rejoins_at_the_edge() {
        use stream::fixture;
        let site = fixture::site(&fixture::segments(12).await);
        let list = |first, listed, ended| fixture::playlist_of(first, listed, &[], ended, 0.2);
        site.lock()
            .unwrap()
            .insert("/live/playlist.m3u8".into(), list(0, 5, false));
        let addr = fixture::serve(site.clone()).await;
        let url = format!("http://{addr}/live/playlist.m3u8");
        let probed = engine::probe_url(&url, &stream::StreamOptions::default())
            .await
            .unwrap();
        let options = Options {
            hwdec: engine::HwDec::Off,
            audio: false,
            sync: false,
            ..Options::default()
        };
        let mut player = idle_player();
        player.playlist.extend([Location::Url(url)]);
        player.playlist.select(0);
        player.engine = Some(Engine::build(probed, &options).unwrap());
        player.stage = Stage::Playing;

        let _ = player.update(Message::TogglePause);
        assert!(player.paused);
        // While it is paused the broadcast goes on, and then stops: what the
        // player joined at (segments 2 to 4) is long out of the window.
        site.lock()
            .unwrap()
            .insert("/live/playlist.m3u8".into(), list(8, 4, true));
        tokio::time::sleep(Duration::from_millis(1500)).await;
        let _ = player.update(Message::TogglePause);
        assert!(!player.paused);

        let deadline = Instant::now() + Duration::from_secs(30);
        while !player.ended {
            assert!(Instant::now() < deadline, "the stream never ended");
            if let Some(engine) = &player.engine {
                while engine
                    .mailbox
                    .take_due(ClockTime::NONE, parallax_iced::DEFAULT_MAX_LATENESS)
                    .is_some()
                {}
            }
            let _ = player.update(Message::Tick);
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            player
                .notices
                .iter()
                .any(|n| n.text.contains("fell behind") && n.text.contains("the live edge")),
            "{:?}",
            player.notices.iter().map(|n| &n.text).collect::<Vec<_>>()
        );
        let engine = player.engine.take().unwrap();
        // What was already in hand (2, 3, 4), then three from the edge
        // (9, 10, 11): six seconds of picture, none of it from in between.
        assert_eq!(
            engine.mailbox.stats().presented,
            6 * u64::from(fixture::FPS)
        );
        let hls = engine.hls.clone().unwrap();
        assert_eq!(hls.segments_skipped(), 4, "5 to 8 were never asked for");
        engine.teardown().await;
    }

    /// The network goes away and comes back. The stream is not over and the
    /// run has not failed: the source keeps asking, the player says what is
    /// happening while it does, and the picture carries on when it can.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_live_stream_survives_the_playlist_going_away() {
        use stream::fixture;
        let (mut player, site) = live_player().await;
        // The playlist answers 404 from here on: the origin is unreachable.
        let playlist = site.lock().unwrap().remove("/live/playlist.m3u8");
        assert!(playlist.is_some());

        let host = |player: &mut Player| {
            if let Some(engine) = &player.engine {
                while engine
                    .mailbox
                    .take_due(ClockTime::NONE, parallax_iced::DEFAULT_MAX_LATENESS)
                    .is_some()
                {}
            }
            let _ = player.update(Message::Tick);
        };
        let said = |player: &Player, what: &str| {
            player
                .notices
                .iter()
                .any(|notice| notice.text.contains(what))
        };

        let deadline = Instant::now() + Duration::from_secs(30);
        while !said(&player, "playlist reload failed") {
            assert!(Instant::now() < deadline, "the failure was never reported");
            host(&mut player);
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        // Said as a warning, with the run still going.
        assert!(!player.ended, "an unreachable playlist is not the end");
        assert!(matches!(player.stage, Stage::Playing));
        assert!(
            player
                .notices
                .iter()
                .all(|notice| notice.level != Level::Error),
            "and not an error"
        );

        // It comes back, with what was broadcast meanwhile, and then ends.
        site.lock().unwrap().insert(
            "/live/playlist.m3u8".into(),
            fixture::playlist(0, 6, &[], true),
        );
        while !player.ended {
            assert!(Instant::now() < deadline, "the stream never resumed");
            host(&mut player);
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(player.status, "the stream has ended");
        let engine = player.engine.take().unwrap();
        // Joined at 2 of 0..5; segment 5 arrived after the outage.
        assert_eq!(
            engine.mailbox.stats().presented,
            4 * u64::from(fixture::FPS),
            "nothing was lost to the outage"
        );
        assert_eq!(engine.hls.as_ref().unwrap().segments_skipped(), 0);
        engine.teardown().await;
    }

    /// A quality is chosen for the stream it was chosen on. `720p60` is one
    /// channel's name for one of its variants; carried over to the next
    /// address opened it would be refused, or mean something else.
    #[test]
    fn a_quality_belongs_to_the_stream_it_was_chosen_for() {
        let asked = |player: &Player| match &player.stage {
            Stage::Probing(request) => request.quality.clone(),
            other => panic!("not probing: {other:?}"),
        };
        let streams = || {
            [
                Location::Url("https://example.com/a/master.m3u8".into()),
                Location::Url("https://example.com/b/master.m3u8".into()),
            ]
        };

        let mut player = idle_player();
        open_now(&mut player, Then::Play, streams().into());
        assert_eq!(asked(&player), None, "nothing chosen: the best");
        assert!(player.quality_is_auto());

        let _ = player.update(Message::SelectQuality(Some("720p60".into())));
        assert_eq!(asked(&player).as_deref(), Some("720p60"));
        assert!(!player.quality_is_auto());

        // The next stream starts from nothing chosen.
        let _ = player.update(Message::PlayIndex(1));
        assert_eq!(asked(&player), None);
        assert!(player.quality_is_auto());
        // And the first one still has its choice when it is come back to.
        let _ = player.update(Message::PlayIndex(0));
        assert_eq!(asked(&player).as_deref(), Some("720p60"));

        // "Auto" is the way back.
        let _ = player.update(Message::SelectQuality(None));
        assert_eq!(asked(&player).as_deref(), Some("best"));
        assert!(player.quality_is_auto());

        // A quality given on the command line is every stream's starting
        // point — and Auto undoes that too, for the stream it is chosen on.
        let args = Args::try_parse_from(["parallax-player", "--quality", "480"]).unwrap();
        let mut player = Player::boot(args, None).0;
        open_now(&mut player, Then::Play, streams().into());
        assert_eq!(asked(&player).as_deref(), Some("480"));
        assert!(!player.quality_is_auto());
        let _ = player.update(Message::SelectQuality(None));
        assert_eq!(asked(&player).as_deref(), Some("best"));
        let _ = player.update(Message::PlayIndex(1));
        assert_eq!(asked(&player).as_deref(), Some("480"));
    }

    /// "Open Location…" takes an address, and while it is being typed the
    /// key map is off: it is made of letters, and so is an address.
    #[test]
    fn typing_an_address_does_not_press_the_keys_it_is_made_of() {
        let mut player = idle_player();
        let (key, modifiers) = Hotkey::Ctrl("l").event();
        assert!(matches!(
            shortcut_with(&key, modifiers),
            Some(Message::OpenLocation)
        ));
        let _ = player.update(Message::OpenLocation);
        assert_eq!(player.location_input.as_deref(), Some(""));

        // `q` quits and `f` goes fullscreen — from the key map. Not from here.
        for letter in ["q", "f", "o", " "] {
            assert!(shortcut_while_typing(&Key::Character(letter.into())).is_none());
        }
        assert!(matches!(
            shortcut_while_typing(&Key::Named(Named::Escape)),
            Some(Message::Escape)
        ));
        // And a chord that is not the player's does not fall through to its
        // letter: Ctrl+F is somebody else's business, not `f`.
        assert!(shortcut_with(&Key::Character("f".into()), Modifiers::CTRL).is_none());

        let _ = player.update(Message::LocationEdited("twitch.tv/somebody".into()));
        assert_eq!(player.location_input.as_deref(), Some("twitch.tv/somebody"));
        // Escape puts the line away and nothing else: the window stays.
        let _ = player.update(Message::Escape);
        assert_eq!(player.location_input, None);

        // Enter opens what was typed, as an address, at the front.
        let _ = player.update(Message::OpenLocation);
        let _ = player.update(Message::LocationEdited(" twitch.tv/somebody ".into()));
        let _ = player.update(Message::LocationSubmitted);
        assert_eq!(player.location_input, None);
        // It is opened as anything is: listed on a blocking thread first,
        // since a typed path may be a folder — that answer, given here.
        let typed = vec![Location::parse(" twitch.tv/somebody ")];
        let seq = player.listings;
        let _ = player.update(Message::Listed(Then::Play, seq, Ok(folder::expand(typed))));
        let entry = player.playlist.current_entry().expect("it was opened");
        assert_eq!(
            entry.location,
            Location::Url("https://twitch.tv/somebody".into())
        );
        assert_eq!(entry.label(), "twitch.tv/somebody");
        assert_eq!(player.status, "opening twitch.tv/somebody…");

        // An empty line opens nothing.
        let mut player = idle_player();
        let _ = player.update(Message::OpenLocation);
        let _ = player.update(Message::LocationSubmitted);
        assert!(player.playlist.is_empty());
    }

    /// A dropped or handed-over address is played, not looked for on disk;
    /// a subtitle file beside it is still a subtitle file.
    #[test]
    fn addresses_and_files_are_told_apart_when_opened() {
        let (subtitles, films) = split_subtitles(vec![
            Location::Url("https://example.com/live/master.m3u8".into()),
            "film.mkv".into(),
            "film.en.srt".into(),
            // An address that ends like a subtitle is still an address.
            Location::Url("https://example.com/subs.srt".into()),
        ]);
        assert_eq!(subtitles, [PathBuf::from("film.en.srt")]);
        assert_eq!(films.len(), 3);

        let parsed = Args::try_parse_from([
            "parallax-player",
            "https://example.com/a.m3u8",
            "twitch.tv/somebody",
            "film.mkv",
            "--quality",
            "720p60",
        ])
        .unwrap();
        assert_eq!(
            parsed.files,
            [
                Location::Url("https://example.com/a.m3u8".into()),
                Location::Url("https://twitch.tv/somebody".into()),
                Location::File("film.mkv".into()),
            ]
        );
        assert_eq!(parsed.stream_options().quality.as_deref(), Some("720p60"));
    }

    #[test]
    fn a_menu_button_opens_its_menu_and_closes_it_again() {
        let mut player = idle_player();
        let _ = player.update(Message::OpenMenu(Menu::Main));
        assert_eq!(player.menu, Some(Menu::Main));
        // Pressing the same button again is how a popover is put away.
        let _ = player.update(Message::OpenMenu(Menu::Main));
        assert_eq!(player.menu, None);
        // Another button swaps one menu for the other: one at a time.
        let _ = player.update(Message::OpenMenu(Menu::Main));
        let _ = player.update(Message::OpenMenu(Menu::Volume));
        assert_eq!(player.menu, Some(Menu::Volume));
        let _ = player.update(Message::CloseMenu);
        assert_eq!(player.menu, None);
    }

    #[test]
    fn choosing_a_menu_entry_closes_the_menu_and_does_it() {
        let mut player = idle_player();
        let _ = player.update(Message::OpenMenu(Menu::Main));
        let _ = player.update(Message::FromMenu(Box::new(Message::ToggleShortcuts)));
        assert_eq!(player.menu, None);
        assert!(player.show_shortcuts);
    }

    /// Escape takes away the nearest thing first: the menu, then the
    /// shortcuts sheet — and only then leaves (or quits).
    #[test]
    fn escape_closes_the_nearest_thing_first() {
        let mut player = idle_player();
        let _ = player.update(Message::ToggleShortcuts);
        let _ = player.update(Message::OpenMenu(Menu::Main));

        let _ = player.update(Message::Escape);
        assert_eq!(player.menu, None, "the menu goes first");
        assert!(player.show_shortcuts, "the sheet is still up");

        let _ = player.update(Message::Escape);
        assert!(!player.show_shortcuts, "then the sheet");
    }

    /// With nothing left to close, Escape does nothing (#325): it backs out
    /// of things, and a stray press must not close the film.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn escape_never_closes_the_window() {
        let mut player = playing_file();
        let _ = player.update(Message::ToggleAbout);
        let _ = player.update(Message::Escape);
        assert!(!player.show_about, "the About sheet is a thing to close");
        let task = player.update(Message::Escape);
        assert_eq!(task.units(), 0, "and then nothing: no exit");
        assert!(player.engine.is_some());

        let task = idle_player().update(Message::Escape);
        assert_eq!(task.units(), 0, "nor from the start page");
    }

    /// One sheet on screen at a time: opening one closes the other.
    #[test]
    fn the_sheets_take_turns() {
        let mut player = idle_player();
        let _ = player.update(Message::ToggleShortcuts);
        let _ = player.update(Message::ToggleAbout);
        assert!(player.show_about && !player.show_shortcuts);
        let _ = player.update(Message::ToggleShortcuts);
        assert!(player.show_shortcuts && !player.show_about);
    }

    /// The keys #325 added: F11, Ctrl+Q, Home/End, Shift+←/→.
    #[test]
    fn the_keys_other_players_have_are_here_too() {
        let key = |key: Key, modifiers| shortcut_with(&key, modifiers);
        assert!(matches!(
            key(Key::Named(Named::F11), Modifiers::empty()),
            Some(Message::ToggleFullscreen)
        ));
        assert!(matches!(
            key(Key::Character("q".into()), Modifiers::CTRL),
            Some(Message::Quit)
        ));
        assert!(matches!(
            key(Key::Named(Named::Home), Modifiers::empty()),
            Some(Message::JumpTo(Edge::Start))
        ));
        assert!(matches!(
            key(Key::Named(Named::End), Modifiers::empty()),
            Some(Message::JumpTo(Edge::End))
        ));
        assert!(matches!(
            key(Key::Named(Named::ArrowLeft), Modifiers::SHIFT),
            Some(Message::SeekFine(-1))
        ));
        assert!(matches!(
            key(Key::Named(Named::ArrowRight), Modifiers::SHIFT),
            Some(Message::SeekFine(1))
        ));
        // A chord with more in it is somebody else's.
        assert!(
            key(
                Key::Named(Named::ArrowLeft),
                Modifiers::SHIFT | Modifiers::CTRL
            )
            .is_none()
        );
        assert!(
            key(
                Key::Named(Named::ArrowRight),
                Modifiers::SHIFT | Modifiers::ALT
            )
            .is_none()
        );
        assert!(
            key(
                Key::Character("q".into()),
                Modifiers::CTRL | Modifiers::SHIFT
            )
            .is_none()
        );
        // Without Shift the arrows are still the ten-second ones.
        assert!(matches!(
            key(Key::Named(Named::ArrowRight), Modifiers::empty()),
            Some(Message::SeekBy(10))
        ));
    }

    /// A fine seek lands on the frame; Home and End go to the ends.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_fine_seek_is_accurate_and_the_ends_are_the_ends() {
        let mut player = playing_file();
        let _ = player.update(Message::SeekFine(1));
        assert_eq!(player.seek.target(), Some(1_000_000_000));
        assert!(
            player.seek.accurate,
            "a second would snap back to its keyframe"
        );
        let _ = player.update(Message::SeekFine(-1));
        assert_eq!(player.seek.target(), Some(0));

        let _ = player.update(Message::JumpTo(Edge::End));
        let total = player.duration().nanos();
        assert_eq!(player.seek.target(), Some(total - 1));
        assert!(!player.seek.accurate, "the coarse seeks stay coarse");
        let _ = player.update(Message::JumpTo(Edge::Start));
        assert_eq!(player.seek.target(), Some(0));
    }

    /// A double-click is fullscreen and nothing else: the two presses in it
    /// do not pause and resume the film (#325). A single click still pauses,
    /// once it is known to be one.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_double_click_does_not_pause_on_the_way_to_fullscreen() {
        let mut player = playing_file();
        let _ = player.update(Message::VideoPressed);
        let _ = player.update(Message::VideoPressed);
        let _ = player.update(Message::VideoDoubleClicked);
        assert!(player.fullscreen);
        // The interval passes for both presses.
        let _ = player.update(Message::ClickSettled(1));
        let _ = player.update(Message::ClickSettled(2));
        assert!(!player.paused, "neither press was a click");

        let task = player.update(Message::VideoPressed);
        assert_eq!(task.units(), 1, "the press waits out the interval");
        assert!(!player.paused, "not yet");
        let _ = player.update(Message::ClickSettled(3));
        assert!(player.paused, "then it was a click");
        // A stale settle — an older press — does nothing.
        let _ = player.update(Message::ClickSettled(2));
        assert!(player.paused);
    }

    /// `Open` or `Enqueue` as the window sends it, then the listing its
    /// blocking task would have answered with.
    fn open_now(player: &mut Player, then: Then, items: Vec<Location>) {
        let message = match then {
            Then::Play => Message::Open(items.clone()),
            Then::Queue => Message::Enqueue(items.clone()),
        };
        let _ = player.update(message);
        let seq = player.listings;
        let _ = player.update(Message::Listed(then, seq, Ok(folder::expand(items))));
    }

    /// Listings answer in the order they finish (#325): an open overtaken by
    /// a newer one is queued behind it, and a listing that failed says so.
    #[test]
    fn the_last_thing_opened_is_what_plays() {
        let mut player = idle_player();
        let _ = player.update(Message::Open(vec!["slow-folder.mkv".into()]));
        let _ = player.update(Message::Open(vec!["quick.mkv".into()]));
        let listed = |name: &str| {
            Ok(folder::Listed {
                items: vec![name.into()],
                empty: Vec::new(),
            })
        };
        let _ = player.update(Message::Listed(Then::Play, 2, listed("quick.mkv")));
        let _ = player.update(Message::Listed(Then::Play, 1, listed("slow-folder.mkv")));
        let names: Vec<_> = player
            .playlist
            .entries()
            .iter()
            .map(|e| e.label())
            .collect();
        assert_eq!(names, ["quick.mkv", "slow-folder.mkv"]);
        assert_eq!(player.playlist.current(), Some(0), "the newer one plays");

        let _ = player.update(Message::Listed(Then::Play, 3, Err("it panicked".into())));
        assert_eq!(last_notice(&player), "it panicked");
    }

    /// A folder opens as the videos in it (#325).
    #[test]
    fn a_folder_opens_as_its_videos() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["2.mkv", "10.mkv", "1.mkv", "cover.jpg"] {
            std::fs::write(dir.path().join(name), b"").unwrap();
        }
        let mut player = idle_player();
        open_now(
            &mut player,
            Then::Queue,
            vec![Location::File(dir.path().into())],
        );
        let names: Vec<_> = player
            .playlist
            .entries()
            .iter()
            .map(|e| e.label())
            .collect();
        assert_eq!(names, ["1.mkv", "2.mkv", "10.mkv"]);

        let empty = tempfile::tempdir().unwrap();
        open_now(
            &mut player,
            Then::Queue,
            vec![Location::File(empty.path().into())],
        );
        assert_eq!(player.playlist.entries().len(), 3);
        assert!(
            last_notice(&player).starts_with("no videos in"),
            "{}",
            last_notice(&player)
        );
    }

    /// "Open…" and a drop play what they were given; they do not queue it
    /// behind what is playing — which looked exactly like the dialog failing.
    #[test]
    fn opening_plays_the_file_rather_than_queueing_it() {
        let mut player = idle_player();
        open_now(&mut player, Then::Queue, vec!["a.mp4".into()]);
        assert_eq!(player.playlist.current(), Some(0));

        open_now(
            &mut player,
            Then::Play,
            vec!["b.mp4".into(), "c.mp4".into()],
        );
        assert_eq!(player.playlist.current(), Some(1), "b plays now");
        assert_eq!(player.playlist.entries().len(), 3, "c is queued after it");
        assert!(!player.drop_hover, "a drop ends the drag highlight");
    }

    #[test]
    fn the_remaining_time_is_a_toggle() {
        let mut player = idle_player();
        assert!(!player.show_remaining, "the length is the default");
        let _ = player.update(Message::ToggleRemaining);
        assert!(player.show_remaining);
        let _ = player.update(Message::ToggleRemaining);
        assert!(!player.show_remaining);
    }

    #[test]
    fn repeat_starts_at_one_when_asked_on_the_command_line() {
        let args = Args::try_parse_from(["parallax-player", "--repeat"]).unwrap();
        assert_eq!(
            Player::boot(args, None).0.playlist.repeat,
            playlist::Repeat::One
        );
        assert_eq!(idle_player().playlist.repeat, playlist::Repeat::Off);
    }

    /// Moving the transport answers the resume prompt: the user has started
    /// using the file, so the question is withdrawn rather than left hanging.
    #[test]
    fn seeking_withdraws_the_resume_offer() {
        let mut player = idle_player();
        player.resume_offer = Some(45_000_000_000);
        let _ = player.update(Message::SeekBy(10));
        assert_eq!(player.resume_offer, None);
    }

    /// Escape leaves fullscreen; it does not enter it (#274).
    #[test]
    fn escape_is_a_way_out_not_a_toggle() {
        assert!(matches!(
            shortcut(&Key::Named(Named::Escape)),
            Some(Message::Escape)
        ));
        // `f` remains the toggle, in both directions.
        assert!(matches!(
            shortcut(&Key::Character("f".into())),
            Some(Message::ToggleFullscreen)
        ));
        assert!(matches!(
            shortcut(&Key::Character("o".into())),
            Some(Message::OpenDialog)
        ));
    }

    /// A warning is passing news; an error is the end of the run (#275).
    #[test]
    fn an_error_waits_to_be_read_and_a_warning_does_not() {
        // Fresh: everything stays.
        assert!(!notice_expired(Level::Info, Duration::ZERO));
        assert!(!notice_expired(Level::Warning, Duration::from_secs(1)));
        assert!(!notice_expired(Level::Error, Duration::ZERO));

        // Past the linger, only the passing kinds go.
        assert!(notice_expired(Level::Info, NOTICE_LINGER));
        assert!(notice_expired(Level::Warning, NOTICE_LINGER * 2));
        assert!(
            !notice_expired(Level::Error, NOTICE_LINGER * 1000),
            "an error that vanished before it was read is the same as no error"
        );
    }

    /// The `stats:` line is a contract with `scripts/decode_matrix.py`, so it
    /// is pinned here rather than only described in a comment above the
    /// format string.
    #[test]
    fn the_summary_line_is_the_shape_the_matrix_runner_parses() {
        let stats = parallax::video::FrameStats {
            queued: 2,
            presented: 20,
            dropped_late: 3,
            dropped_full: 4,
            dropped_stale: 5,
            clipped: 6,
            worst_late_ns: 7,
        };
        let line = stats_line(ClockTime::from_nanos(1_900_000_000), 1, &stats);
        assert_eq!(
            line,
            "stats: position_ns=1900000000 dropped=1 presented=20 queued=2 \
             late=3 full=4 stale=5 clipped=6"
                .replace("             ", "")
        );
        // The pair the runner's regex requires, adjacent and in this order.
        assert!(line.contains("stats: position_ns=1900000000 dropped=1"));
        // An unknown position reads as zero, not as a panic or a sentinel.
        assert!(
            stats_line(ClockTime::NONE, 0, &Default::default())
                .starts_with("stats: position_ns=0 dropped=0")
        );
    }

    /// The measurement flags the crossterm player had (#277). They vanished
    /// once already, silently, which is why they are asserted rather than
    /// trusted.
    #[test]
    fn the_measurement_flags_survive_the_rewrite() {
        use clap::CommandFactory;
        Args::command().debug_assert();

        let args = Args::try_parse_from([
            "parallax-player",
            "--no-sync",
            "--channel-capacity=16",
            "--frame-delay=2",
            "--headless",
            "movie.mp4",
        ])
        .expect("the measurement flags parse");
        let options = args.options();
        assert!(!options.sync, "--no-sync turns pacing off");
        assert_eq!(options.channel_capacity, 16);
        assert_eq!(options.frame_delay, 2);
        assert!(args.headless);

        // A capacity of zero would be a link that can hold nothing; the
        // executor wants at least one slot.
        let zero = Args::try_parse_from(["parallax-player", "--channel-capacity=0", "f.mp4"])
            .unwrap()
            .options();
        assert_eq!(zero.channel_capacity, 1);

        // `--loop` is what the old player called `--repeat`, and scripts
        // outlive rewrites.
        assert!(
            Args::try_parse_from(["parallax-player", "--loop", "movie.mp4"])
                .expect("--loop still parses")
                .repeat
        );
    }

    /// #315: a dropped `.srt` stopped the film, then failed to probe.
    #[test]
    fn a_subtitle_file_attaches_to_the_film_instead_of_replacing_it() {
        let mut player = idle_player();
        open_now(&mut player, Then::Play, vec!["film.mkv".into()]);
        let seq = player.seq;
        open_now(&mut player, Then::Play, vec!["film.en.srt".into()]);
        assert_eq!(
            player.playlist.entries().len(),
            1,
            "no playlist entry for it"
        );
        assert_eq!(player.playlist.current(), Some(0));
        assert_eq!(player.seq, seq, "nothing was torn down or re-probed");
        let entry = player.playlist.current_entry().unwrap();
        assert_eq!(
            entry.subtitle.as_deref(),
            Some(std::path::Path::new("film.en.srt"))
        );
        assert_eq!(entry.sidecars.len(), 1);
    }

    /// #316: `--sub` belonged to the process and showed over every entry.
    #[test]
    fn a_command_line_sub_attaches_to_the_first_film_only() {
        let args = Args::try_parse_from(["parallax-player", "a.mp4", "b.mp4", "--sub", "a.srt"])
            .expect("arguments parse");
        let (mut player, _) = Player::boot(args.clone(), None);
        let mut files = args.files;
        files.extend(args.sidecar.map(Location::File));
        open_now(&mut player, Then::Queue, files);
        let entries = player.playlist.entries();
        assert_eq!(entries.len(), 2);
        assert_eq!(
            entries[0].subtitle.as_deref(),
            Some(std::path::Path::new("a.srt"))
        );
        assert_eq!(entries[1].subtitle, None);
    }

    #[test]
    fn a_subtitle_with_no_film_is_refused_and_said_so() {
        let mut player = idle_player();
        open_now(&mut player, Then::Play, vec!["lonely.srt".into()]);
        assert!(player.playlist.entries().is_empty());
        assert!(
            player
                .notices
                .iter()
                .any(|n| n.text.contains("open a video first")),
            "the user is told why nothing happened"
        );
    }

    /// The end of the list with repeat off was a dead end: a Pause icon, a
    /// seek that "cannot seek", no way back to the start page (#315).
    #[test]
    fn the_end_of_the_list_is_a_state_with_ways_out() {
        let mut player = idle_player();
        player.playlist.extend([PathBuf::from("a.mp4")]);
        player.playlist.select(0);
        let _ = player.advance();
        assert!(player.ended);
        assert!(player.paused, "the transport shows Play");
        assert!(player.controls_visible(), "the chrome stays up");
        assert!(!player.keeps_screen_awake());

        // Space plays it again, from the start.
        let _ = player.update(Message::TogglePause);
        assert!(!player.ended);
        assert!(matches!(player.stage, Stage::Probing(_)), "rebuilt");
        assert_eq!(player.resume_at, Some(ResumeAt { at: 0, play: true }));
    }

    #[test]
    fn seeking_after_the_end_rebuilds_at_the_target() {
        let mut player = idle_player();
        player.playlist.extend([PathBuf::from("a.mp4")]);
        player.playlist.select(0);
        let _ = player.advance();
        player.position = ClockTime::from_secs(60);
        let _ = player.update(Message::SeekBy(-10));
        assert!(!player.ended);
        assert_eq!(
            player.resume_at,
            Some(ResumeAt {
                at: 50_000_000_000,
                play: true
            })
        );
        assert!(
            player.seek.pending.is_none(),
            "not sent to the finished pipeline"
        );
    }

    #[test]
    fn escape_after_the_end_goes_back_to_the_start_page() {
        let mut player = idle_player();
        player.playlist.extend([PathBuf::from("a.mp4")]);
        player.playlist.select(0);
        let _ = player.advance();
        let _ = player.update(Message::Escape);
        assert!(matches!(player.stage, Stage::Idle));
        assert!(!player.ended);
    }

    /// #317: ↑/↓, `m`, `s`, `r` changed state with nothing on screen.
    #[test]
    fn a_key_leaves_a_readout_of_what_it_changed() {
        let mut player = idle_player();
        let _ = player.update(Message::VolumeBy(-6.0));
        assert_eq!(player.osd_label(), Some("Volume 50 %"));
        let _ = player.update(Message::ToggleMute);
        assert_eq!(player.osd_label(), Some("Muted"));
        let _ = player.update(Message::CycleRepeat);
        assert_eq!(player.osd_label(), Some(player.playlist.repeat.label()));
        let _ = player.update(Message::CycleSpeed);
        assert!(player.osd_label().unwrap().starts_with("Speed "));
        // And it goes away on its own.
        player.now = Instant::now() + OSD_FOR;
        assert_eq!(player.osd_label(), None);
    }

    #[test]
    fn the_title_is_the_application_until_a_film_plays() {
        assert_eq!(idle_player().title(), "Parallax Player");
    }

    #[test]
    fn remembered_settings_apply_and_the_command_line_wins() {
        let saved = settings::Settings {
            volume_db: -12.0,
            muted: true,
            speed: 1.5,
            subtitle_size: 30.0,
            repeat: playlist::Repeat::All,
            window: Some((900.0, 600.0)),
        };
        let args = Args::try_parse_from(["parallax-player"]).unwrap();
        let (player, _) = Player::boot(args, Some(saved.clone()));
        assert_eq!(player.settings(), saved, "everything remembered comes back");

        let args = Args::try_parse_from(["parallax-player", "--repeat"]).unwrap();
        let (player, _) = Player::boot(args, Some(saved));
        assert_eq!(player.playlist.repeat, playlist::Repeat::One);
    }

    /// The app store page, `--version` and the crate all name the same
    /// release (#309): the metainfo had stopped at 0.9.0 while the workspace
    /// was at 0.10.1, and `--version` printed nothing at all.
    #[test]
    fn every_place_that_names_the_release_agrees() {
        let ours = env!("CARGO_PKG_VERSION");
        let metainfo = include_str!("../../flatpak/com.github.p13marc.ParallaxPlayer.metainfo.xml");
        let newest = metainfo
            .split("<release version=\"")
            .nth(1)
            .and_then(|rest| rest.split('"').next())
            .expect("the metainfo lists a release");
        assert_eq!(newest, ours, "the newest metainfo release is this version");
        let engine = include_str!("../../Cargo.toml");
        let engine_version = engine
            .split("[package]")
            .nth(1)
            .and_then(|pkg| pkg.lines().find_map(|l| l.strip_prefix("version = \"")))
            .and_then(|v| v.strip_suffix('"'))
            .expect("the engine names its version");
        assert_eq!(
            engine_version, ours,
            "the player is released with the engine"
        );
        let help = Args::try_parse_from(["parallax-player", "--version"]).unwrap_err();
        assert!(help.to_string().contains(ours), "--version prints {ours}");
    }
}
