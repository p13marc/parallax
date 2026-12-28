//! The command line: its arguments, the log filter, and `--resolve`.

use super::*;

/// How long `--low-latency` holds a live stream before it starts (#347).
///
/// At the live edge each chunk arrives about when it is due, so whatever
/// the network delays is late. A second held back covers the hesitations a
/// low-latency Twitch run showed, and costs a second of the latency the
/// option exists to cut.
const LIVE_RESERVE: Duration = Duration::from_secs(1);

#[derive(Parser, Debug, Clone)]
#[command(
    name = "parallax-player",
    version,
    about = "A video player built on parallax and Iced"
)]
pub(super) struct Args {
    /// What to play, in order: MP4/MOV, MKV/WebM or MPEG-TS files, HLS
    /// playlist addresses, twitch.tv channels and videos, or YouTube videos
    /// and broadcasts (through yt-dlp; `PARALLAX_YTDLP` says where it is if
    /// it is not on `PATH`).
    #[arg(value_parser = |text: &str| Ok::<_, std::convert::Infallible>(Location::parse(text)))]
    pub(super) files: Vec<Location>,

    /// Play without audio.
    #[arg(long)]
    pub(super) no_audio: bool,

    /// Start with repeat set to "one": the file loops, gaplessly.
    ///
    /// The same mode the repeat button and `r` cycle through — it is only the
    /// starting position. `--loop` is kept as an alias: it is what the
    /// crossterm player called this, and scripts outlive rewrites.
    #[arg(long = "repeat", alias = "loop")]
    pub(super) repeat: bool,

    /// Whether to try the GPU video engine.
    #[arg(long, value_enum, default_value_t = HwDec::Auto)]
    pub(super) hwdec: HwDec,

    /// Finished frames the decoder may run ahead of the screen.
    #[arg(long, default_value_t = 4)]
    pub(super) decode_ahead: usize,

    /// dav1d worker threads; 0 picks by resolution.
    #[arg(long, default_value_t = 0)]
    pub(super) dav1d_threads: u32,

    /// dav1d frame-delay bound; 0 leaves the decoder's own choice.
    #[arg(long, default_value_t = 0)]
    pub(super) frame_delay: u32,

    /// Executor link capacity for edges that do not set their own.
    #[arg(long, default_value_t = 4)]
    pub(super) channel_capacity: usize,

    /// Decode as fast as possible instead of presenting at the due time.
    ///
    /// The batch-decode floor: it measures what the decode path costs with
    /// pacing out of the way, which is how #192 was measured. Playback is
    /// meaningless in this mode.
    #[arg(long)]
    pub(super) no_sync: bool,

    /// ALSA device to play through; `--audio-device list` prints them.
    #[arg(long, default_value = "default")]
    pub(super) audio_device: String,

    /// Video track to play, by container id; the default is the container's.
    #[arg(long)]
    pub(super) video_track: Option<u64>,

    /// Audio track to play, by container id.
    #[arg(long)]
    pub(super) audio_track: Option<u64>,

    /// Subtitle track to show, by container id; none by default.
    #[arg(long)]
    pub(super) subtitle_track: Option<u64>,

    /// A SubRip file to show alongside the video.
    #[arg(long = "sub", value_name = "FILE.srt")]
    pub(super) sidecar: Option<PathBuf>,

    /// Play with no window at all, printing the machine-readable summary.
    ///
    /// The pipeline is the same one the window drives, and this process is
    /// the host: it drains the frame mailbox at each frame's due time exactly
    /// as the widget does. What it cannot exercise is the shader and the
    /// swapchain — `just play-headless` runs the real widget under weston for
    /// that.
    #[arg(long)]
    pub(super) headless: bool,

    /// Quit after this many seconds, printing a machine-readable summary.
    ///
    /// The window still opens and the pipeline still runs — this only bounds
    /// the run, so a headless box can prove playback works and measure it.
    #[arg(long)]
    pub(super) exit_after: Option<u64>,

    /// Open a separate player rather than handing the files to the one
    /// already running.
    ///
    /// By default a second launch passes its files to the first over the
    /// session bus and exits (#313) — what the file manager's "Open" expects.
    /// `--exit-after` implies this: a timed run must measure itself.
    /// In the player it is ☰ → New Window, or Ctrl+N.
    #[arg(long)]
    pub(super) new_window: bool,

    /// For a network stream, the quality to play: `best` (the default),
    /// `lowest`, a height such as `720`, or a variant's name (`720p60`).
    #[arg(long, value_name = "NAME")]
    pub(super) quality: Option<String>,

    /// For a network stream whose sound comes in several languages — a
    /// YouTube video with dubbed tracks — the languages you understand,
    /// best first: `fr`, or `pt-BR,en`. A video made in one of them plays
    /// as it was made; another plays dubbed in the first of them it
    /// offers, else as it was made. Default: the ones set under ⚙ →
    /// Audio → Languages I Understand, else the system's (`LANGUAGE`, then
    /// `LC_ALL`, `LC_MESSAGES`, `LANG`).
    #[arg(
        long,
        value_name = "LANG[,LANG…]",
        value_delimiter = ',',
        value_parser = stream::language_tag
    )]
    pub(super) audio_lang: Vec<String>,

    /// Play a live stream as close to the broadcast as its origin allows.
    ///
    /// On twitch.tv this asks for the low-latency playlist and plays the
    /// segments it announces while they are still being made — a few seconds
    /// behind the broadcaster instead of six to ten. A live stream is held
    /// for one second before it starts, which is the reserve that lets a
    /// network that hesitates go unseen.
    #[arg(long)]
    pub(super) low_latency: bool,

    /// Open YouTube as signed in to this browser: yt-dlp reads its cookies
    /// each time it opens a video (#506). `firefox`, `chrome`, `chromium`,
    /// `brave`, `edge`, `opera`, `vivaldi`, `whale`, with a profile after a
    /// colon — a name, or a path. This run only: the Accounts panel (☰)
    /// sets what is remembered.
    #[arg(
        long,
        value_name = "BROWSER[:PROFILE]",
        conflicts_with = "cookies",
        value_parser = |text: &str| signin::SignIn::browser(text)
    )]
    pub(super) cookies_from_browser: Option<signin::SignIn>,

    /// Open YouTube as signed in by this Netscape `cookies.txt` (#506).
    /// yt-dlp writes the jar back to it, as it does for anyone who passes
    /// one. This run only.
    #[arg(
        long,
        value_name = "FILE",
        value_parser = |text: &str| signin::SignIn::cookies(PathBuf::from(text))
    )]
    pub(super) cookies: Option<signin::SignIn>,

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
    pub(super) resolve: Option<String>,
}

impl Args {
    /// What to open, in order. `--sub` last: it goes through the same routing
    /// as a dropped `.srt`, and attaches to the first film. By whole paths:
    /// what is opened is remembered, and the next run may start elsewhere.
    pub(super) fn to_open(&self) -> Vec<Location> {
        let sidecar = self.sidecar.clone().map(Location::File);
        let given = self.files.iter().cloned().chain(sidecar);
        given.map(Location::absolute).collect()
    }

    pub(super) fn options(&self) -> Options {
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
            playout_delay: if self.low_latency {
                LIVE_RESERVE
            } else {
                Duration::ZERO
            },
        }
    }

    /// The sign-in the command line gives, if it gives one.
    pub(super) fn sign_in(&self) -> Option<signin::SignIn> {
        self.cookies_from_browser
            .clone()
            .or_else(|| self.cookies.clone())
    }

    /// What to ask of a stream: the command line's choices, and the
    /// sign-ins `saved` remembers — the browser when the command line gives
    /// none, and whether Twitch is signed in to — and the languages, the
    /// same way.
    pub(super) fn stream_options(&self, saved: &settings::Settings) -> stream::StreamOptions {
        stream::StreamOptions {
            quality: self.quality.clone(),
            low_latency: self.low_latency,
            session: None,
            no_audio: self.no_audio,
            audio: None,
            languages: stream::languages_in_use([&self.audio_lang, &saved.languages]),
            sign_in: self.sign_in().or_else(|| saved.sign_in.clone()),
            twitch: saved.twitch.is_some(),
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
pub(super) fn log_filter(rust_log: Option<&str>) -> tracing_subscriber::EnvFilter {
    let filter = tracing_subscriber::EnvFilter::new(rust_log.unwrap_or_default());
    if rust_log.is_some_and(|directives| directives.contains("mpeg2ts_reader")) {
        filter
    } else {
        filter.add_directive("mpeg2ts_reader::packet=error".parse().expect("a directive"))
    }
}

/// `--resolve`: a twitch.tv or YouTube address in, its playlist URL out,
/// asked as the viewer `stream` says is signed in.
pub(super) fn resolve(
    address: &str,
    low_latency: bool,
    stream: &stream::StreamOptions,
) -> anyhow::Result<()> {
    let sign_in = stream.sign_in.clone();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    if let Some(target) = youtube::Target::parse(address) {
        let resolver = youtube::Resolver::new().with_sign_in(sign_in);
        let resolved = runtime.block_on(resolver.resolve(&target))?;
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
        // As a probe does: a keyring that cannot be read is said, and Twitch
        // asked as a guest. A clip is always asked for as a guest, as
        // playback asks for one.
        let token = if stream.twitch && !matches!(target, twitch::Target::Clip(_)) {
            signin::kept_twitch_token().await.unwrap_or_else(|why| {
                tracing::warn!("could not read the keyring, asking as a guest: {why}");
                None
            })
        } else {
            None
        };
        let resolver = twitch::Resolver::new(client)
            .low_latency(low_latency)
            .with_token(token);
        let resolved = resolver.resolve(&target).await?;
        // A diagnostic should not hand over an address that is about to
        // refuse: ask the playlist server too, and say what it says. Not
        // for a clip, whose address is a whole file.
        if !matches!(target, twitch::Target::Clip(_)) {
            resolver.check(&target, &resolved.playlist_url).await?;
        }
        anyhow::Ok(resolved)
    })?;
    tracing::info!(
        "{}: {} ({})",
        target.address(),
        resolved.about.name().unwrap_or("untitled"),
        match target {
            twitch::Target::Channel(_) => "live",
            twitch::Target::Video(_) => "a recording",
            twitch::Target::Clip(_) => "a clip",
        }
    );
    if let Some(viewing) = &resolved.viewing {
        tracing::info!("{}", viewing.describe());
    }
    for quality in &resolved.restricted_qualities {
        tracing::warn!(
            "{} needs a subscription and will not play",
            twitch::quality_name(quality)
        );
    }
    println!("{}", resolved.playlist_url);
    Ok(())
}
