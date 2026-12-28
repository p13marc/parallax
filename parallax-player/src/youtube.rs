//! Turning a YouTube address into an HLS playlist (#395), through yt-dlp.
//!
//! YouTube serves every video and every live broadcast as an HLS
//! multivariant playlist, which `HlsSrc` plays — picture through the
//! variants, sound through the audio renditions they name (#360). What it
//! does not hand out is the playlist's address. Getting one means running
//! YouTube's player JavaScript (the signature and `n` challenges), carrying
//! proof-of-origin tokens for some clients, and following a list of
//! InnerTube clients that changes every few weeks. yt-dlp's maintainers
//! keep up with that full time; mpv's `ytdl_hook` asks them, and so does
//! this. It also keeps the code that works around YouTube's protections out
//! of this project.
//!
//! # The sequence
//!
//! `yt-dlp -J --no-playlist -- <address>`: one JSON document on stdout.
//! Every `m3u8` format in it carries the same `manifest_url` — the
//! multivariant playlist — and that is what
//! [`resolve`](Resolver::resolve) returns. `is_live` says whether it is a
//! broadcast. A refusal (unavailable, private, members-only, age-gated,
//! region-locked, a premiere not started) is yt-dlp's last `ERROR:` line,
//! passed on in its words. Its warnings are logged at `debug` and nowhere
//! else: the one worth reading says no JavaScript runtime was found, which
//! is why a video can come back with fewer formats than it has.
//!
//! Not `--ignore-no-formats-error`, though it would let a premiere say
//! when it starts: it also demotes "This video is unavailable" to a
//! warning and answers with an empty document. The user's yt-dlp
//! configuration applies: it is where `--cookies-from-browser` goes for a
//! video that needs an account.
//!
//! # The credentials are in the path
//!
//! A googlevideo address carries its signature, its expiry and **the
//! viewer's IP address** as path segments (`…/expire/…/ip/…/sig/…`), not
//! in a query. It is good for about six hours, from this machine only, and
//! [`Resolver::refresher`] resolves again when it stops being accepted.
//! Nothing here logs it or shows it whole: what is shown is the youtube.com
//! address, and anything else goes through `redact_url`, which keeps the
//! host and the file name.
//!
//! # IPv4 and IPv6
//!
//! The address being the viewer's has a second consequence on a machine
//! that has both: a playlist yt-dlp was given over one is refused (403, at
//! the first segment) over the other. So [`family_of`] reads which one it
//! is for, and the stream is fetched ([`IpFamily::client`]) and resolved
//! again ([`Resolver::over`]) over that. It also makes the family worth
//! choosing: YouTube distrusts whole IPv6 networks, and asks a guest there
//! to prove they are not a bot where the same guest is answered over IPv4
//! (observed 2026-12-27), so that refusal is put again over IPv4 before a
//! sign-in is brought.

use std::ffi::{OsStr, OsString};
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime};

use parallax::clock::ClockTime;
use parallax::elements::demux::Chapter;
use parallax::elements::streaming::UrlRefresher;
use parallax::elements::{HttpClient, redact_url};
use percent_encoding::percent_decode_str;
use serde_json::Value;

use crate::sidecar::Sidecar;
use crate::signin::SignIn;
use crate::stream::same_language;

/// Where yt-dlp is, when it is not `yt-dlp` on `PATH`.
pub const PROGRAM_VAR: &str = "PARALLAX_YTDLP";

/// What a YouTube address points at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// A video, a Short or a live broadcast, by its 11-character id.
    Video(String),
    /// Whatever a channel is broadcasting now: `youtube.com/@handle/live`.
    /// The handle without its `@`.
    Live(String),
}

impl Target {
    /// Read a YouTube address. `None` for anything else — including the
    /// parts of YouTube that are not one video (a channel's page, a
    /// playlist, search).
    ///
    /// Accepts what people paste: with or without the scheme, `www.`, `m.`
    /// or `music.`, `youtu.be` links, a query string (`&t=30`, `&list=…`
    /// — a playlist parameter beside a video plays the video).
    pub fn parse(address: &str) -> Option<Self> {
        let page = Page::of(address)?;
        if page.short {
            return match page.parts.as_slice() {
                [id] => video(id),
                _ => None,
            };
        }
        match page.parts.as_slice() {
            ["watch"] => page.params("v").find_map(video),
            ["live" | "shorts" | "embed" | "v", id] => video(id),
            [handle, "live"] => handle.strip_prefix('@').and_then(live),
            _ => None,
        }
    }

    /// The address a person would recognise. It is also what is shown and
    /// remembered: the playlist it resolves to expires.
    pub fn address(&self) -> String {
        match self {
            Self::Video(id) => format!("youtube.com/watch?v={id}"),
            Self::Live(handle) => format!("youtube.com/@{handle}/live"),
        }
    }

    /// The address yt-dlp is given, and the one a listed video is queued
    /// under (#510).
    pub fn url(&self) -> String {
        format!("https://www.{}", self.address())
    }
}

/// A YouTube address taken apart: whether it is a `youtu.be` link, its
/// path's parts, and its query. `None` for any other host.
struct Page<'a> {
    short: bool,
    parts: Vec<&'a str>,
    query: &'a str,
}

impl<'a> Page<'a> {
    fn of(address: &'a str) -> Option<Self> {
        let rest = address.trim();
        let rest = ["https://", "http://"]
            .iter()
            .find_map(|scheme| {
                rest.get(..scheme.len())
                    .filter(|head| head.eq_ignore_ascii_case(scheme))
                    .map(|_| &rest[scheme.len()..])
            })
            .unwrap_or(rest);
        let (host, tail) = rest.split_once('/').unwrap_or((rest, ""));
        let host = host.to_ascii_lowercase();
        let tail = tail.split('#').next().unwrap_or_default();
        let (path, query) = tail.split_once('?').unwrap_or((tail, ""));
        let short = matches!(host.as_str(), "youtu.be" | "www.youtu.be");
        let known = matches!(
            host.as_str(),
            "youtube.com"
                | "www.youtube.com"
                | "m.youtube.com"
                | "music.youtube.com"
                | "www.youtube-nocookie.com"
        );
        (short || known).then(|| Self {
            short,
            parts: path.split('/').filter(|part| !part.is_empty()).collect(),
            query,
        })
    }

    /// The first value the query gives `name`.
    fn param(&self, name: &str) -> Option<&'a str> {
        self.params(name).next()
    }

    /// Every value the query gives `name`, in order.
    fn params(&self, name: &str) -> impl Iterator<Item = &'a str> {
        self.query
            .split('&')
            .filter_map(|pair| pair.split_once('='))
            .filter(move |(key, _)| *key == name)
            .map(|(_, value)| value)
    }
}

/// Further into a list than any list goes: what a pasted address says
/// beyond it is not believed, and `-I first:last` is reckoned well clear
/// of overflowing.
pub const FURTHEST: usize = 1 << 24;

/// A list of videos (#510): a playlist anyone may open, or one of the
/// signed-in viewer's own feeds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum List {
    /// `youtube.com/playlist?list=…`, by its id.
    Playlist(String),
    Feed(Feed),
}

/// The signed-in viewer's feeds, as yt-dlp names them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Feed {
    /// The newest videos of the channels subscribed to: `:ytsubs`.
    Subscriptions,
    /// `:ytwatchlater` — the playlist YouTube calls `WL`.
    WatchLater,
    /// What was watched: `:ythis`.
    History,
}

impl List {
    /// Read the address of a list: a playlist, or a feed's page. `None`
    /// for anything else — a video opened from a playlist included, which
    /// is [`of_video`](Self::of_video)'s.
    pub fn parse(address: &str) -> Option<Self> {
        let page = Page::of(address)?;
        if page.short {
            return None;
        }
        match page.parts.as_slice() {
            ["playlist"] => page.param("list").and_then(list),
            ["feed", "subscriptions"] => Some(Self::Feed(Feed::Subscriptions)),
            ["feed", "history"] => Some(Self::Feed(Feed::History)),
            _ => None,
        }
    }

    /// The playlist a video's address says it was opened from:
    /// `watch?v=…&list=…`. The video plays on its own; this is the rest.
    pub fn of_video(address: &str) -> Option<Self> {
        Target::parse(address)?;
        Page::of(address)?.param("list").and_then(list)
    }

    /// Where in that playlist the video stands, counted from 1, when its
    /// address says: `index=`, which YouTube adds to a video reached from
    /// its playlist.
    pub fn index_of_video(address: &str) -> Option<usize> {
        Page::of(address)?
            .param("index")?
            .parse()
            .ok()
            .filter(|at| (1..=FURTHEST).contains(at))
    }

    /// The address a person would recognise, and the one it is opened by.
    pub fn address(&self) -> String {
        match self {
            Self::Playlist(id) => format!("youtube.com/playlist?list={id}"),
            Self::Feed(Feed::Subscriptions) => "youtube.com/feed/subscriptions".into(),
            Self::Feed(Feed::WatchLater) => "youtube.com/playlist?list=WL".into(),
            Self::Feed(Feed::History) => "youtube.com/feed/history".into(),
        }
    }

    /// What it is called where a person reads it, when it states no title.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Playlist(_) => "the playlist",
            Self::Feed(Feed::Subscriptions) => "Subscriptions",
            Self::Feed(Feed::WatchLater) => "Watch later",
            Self::Feed(Feed::History) => "History",
        }
    }

    /// Whether only a signed-in viewer has it: a feed is somebody's.
    pub fn needs_sign_in(&self) -> bool {
        matches!(self, Self::Feed(_))
    }

    /// What yt-dlp is given.
    fn url(&self) -> String {
        match self {
            Self::Playlist(_) => format!("https://www.{}", self.address()),
            Self::Feed(Feed::Subscriptions) => ":ytsubs".into(),
            Self::Feed(Feed::WatchLater) => ":ytwatchlater".into(),
            Self::Feed(Feed::History) => ":ythis".into(),
        }
    }
}

/// A list id is 2–64 of `[A-Za-z0-9_-]` (`WL`, a 34-character `PL…`, a
/// 41-character album's `OLAK5uy_…`). Checked for the reason a video id
/// is: only the id goes into what yt-dlp is given.
fn list(id: &str) -> Option<List> {
    let ok = (2..=64).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    match id {
        _ if !ok => None,
        "WL" => Some(List::Feed(Feed::WatchLater)),
        _ => Some(List::Playlist(id.to_string())),
    }
}

/// Some of a list's videos, as yt-dlp lists them without resolving each.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Listed {
    /// The list's own title: the playlist's, or the feed's.
    pub title: Option<String>,
    pub videos: Vec<Listing>,
    /// Where the next videos start (counted from 1), if there may be more.
    pub next: Option<usize>,
}

/// One video of a list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Listing {
    pub target: Target,
    pub title: Option<String>,
    pub channel: Option<String>,
}

/// A video id is eleven of `[A-Za-z0-9_-]`. Checked so that only an id
/// goes into the address yt-dlp is given — never the rest of what was
/// pasted.
fn video(id: &str) -> Option<Target> {
    let ok = id.len() == 11
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    ok.then(|| Target::Video(id.to_string()))
}

/// A handle is 3–30 letters, digits, `_`, `-` or `.`, in any script — a
/// pasted one may be percent-encoded.
fn live(handle: &str) -> Option<Target> {
    let handle = percent_decode_str(handle).decode_utf8().ok()?;
    let ok = (3..=30).contains(&handle.chars().count())
        && handle
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.'));
    ok.then(|| Target::Live(handle.into_owned()))
}

/// Why a YouTube address could not be played.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum YoutubeError {
    /// yt-dlp is not installed, or not where [`PROGRAM_VAR`] says.
    Missing(String),
    /// yt-dlp refused, and said why — in its words.
    Refused(String),
    /// Nothing in HLS: the only kind this player opens from YouTube.
    NoHls,
    /// yt-dlp did not answer in time.
    TimedOut(Duration),
    /// yt-dlp could not be run.
    Failed(String),
    /// A feed, and no browser to be signed in through (#510).
    NeedsSignIn,
    /// yt-dlp answered in a shape this was not written against.
    Unexpected(String),
    /// Signed in, YouTube serves the video only to a player that runs its
    /// JavaScript, and yt-dlp has no runtime to run it with; yt-dlp's own
    /// reason (#506).
    NeedsRuntime(String),
    /// The browser locks its cookies with the desktop's keyring (Chrome and
    /// the browsers built on it), and yt-dlp could not open it, so it read
    /// none; what yt-dlp said (#506).
    Keyring(String),
}

impl fmt::Display for YoutubeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(program) => write!(
                f,
                "YouTube addresses are opened through yt-dlp, and there is no {program} to run. \
                 Install it (dnf install yt-dlp, apt install yt-dlp, or pipx install yt-dlp), \
                 or set {PROGRAM_VAR} to where it is"
            ),
            Self::Refused(why) => write!(f, "YouTube: {why}"),
            Self::NoHls => f.write_str(
                "YouTube offered no HLS stream for this video, and HLS is the only kind this \
                 player opens from YouTube",
            ),
            Self::TimedOut(after) => {
                write!(f, "yt-dlp did not answer within {} s", after.as_secs())
            }
            Self::Failed(why) => write!(f, "Could not run yt-dlp: {why}"),
            Self::Unexpected(what) => write!(
                f,
                "yt-dlp answered in a way this player does not understand ({what}) — the \
                 installed version may be too old, or too new"
            ),
            Self::NeedsSignIn => f.write_str(
                "Your YouTube feeds are yours only signed in: choose the browser you are \
                 signed in to YouTube with under ☰ → Accounts",
            ),
            Self::NeedsRuntime(why) => write!(
                f,
                "YouTube asked to sign in, and signed in it serves this video only to a \
                 player that runs its JavaScript, which yt-dlp has no runtime for ({why}). \
                 Install deno, or put --js-runtimes node in yt-dlp's configuration if node is \
                 installed"
            ),
            Self::Keyring(why) => write!(
                f,
                "The browser locks its cookies with the desktop's keyring, and yt-dlp could not \
                 open it, so it read none — install what it names, or export a cookies.txt from \
                 the browser ({why})"
            ),
        }
    }
}

impl std::error::Error for YoutubeError {}

/// A playlist to hand to `HlsSrc`, and what is known about it.
#[derive(Clone, PartialEq, Eq)]
pub struct Resolved {
    /// The multivariant playlist. Its path is the credential, and names
    /// this machine's address: do not log it whole.
    pub playlist_url: String,
    /// The video's title.
    pub title: String,
    /// The channel it is from.
    pub channel: Option<String>,
    /// A broadcast, or a recording.
    pub live: bool,
    /// A broadcast that has just ended (yt-dlp's `live_status` of
    /// `post_live`): YouTube goes on serving it from the broadcast's own
    /// playlist for a while, and that playlist may not say it is over.
    pub ended: bool,
    /// When the playlist's address stops being accepted. A session that
    /// outlives it needs [`Resolver::refresher`].
    pub expires: Option<SystemTime>,
    /// The language the video was made in — its original sound, where it
    /// has dubbed ones beside it (yt-dlp's `language`). The playlist cannot
    /// say which rendition that is: YouTube marks none of them default.
    pub language: Option<String>,
    /// The video's chapters, in time order (#503): the ones its uploader
    /// wrote into the description, as YouTube reads them. None for a
    /// broadcast.
    pub chapters: Vec<Chapter>,
    /// Its subtitles (#930). None for a broadcast.
    pub captions: Vec<Caption>,
}

/// One of a video's subtitles: uploaded with it, or made by YouTube from
/// its sound.
#[derive(Clone, PartialEq, Eq)]
pub struct Caption {
    /// Names it among every video's: the video's id and yt-dlp's name for
    /// the track, `aqz-KE-bpKQ/en`. The same each time the video is
    /// resolved, which its address is not.
    pub id: String,
    /// Its language, as a tag.
    pub language: String,
    /// What YouTube calls the language: "English".
    pub name: String,
    /// Made by speech recognition.
    pub generated: bool,
    /// Where it is, as SubRip. Signed for the viewer's address: do not log
    /// it whole.
    pub url: String,
    /// The IP family that address was signed for, as the playlist's was.
    pub family: Option<IpFamily>,
}

impl fmt::Debug for Caption {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Caption")
            .field("id", &self.id)
            .field("name", &self.label())
            .field("url", &redact_url(&self.url))
            .finish()
    }
}

/// The longest a subtitle file is waited for.
const CAPTION_TIMEOUT: Duration = Duration::from_secs(20);

/// The largest subtitle file taken: some forty times a feature film's.
const CAPTION_LIMIT: usize = 8 << 20;

impl Caption {
    /// What the menu calls it.
    pub fn label(&self) -> String {
        match self.generated {
            true => format!("{} (auto-generated)", self.name),
            false => self.name.clone(),
        }
    }

    /// Download and read it. The error is a sentence for the viewer.
    pub async fn load(self) -> Result<Arc<Sidecar>, String> {
        let text = tokio::time::timeout(CAPTION_TIMEOUT, self.download())
            .await
            .unwrap_or_else(|_| Err(format!("no answer within {CAPTION_TIMEOUT:?}")))
            .map_err(|why| format!("Could not get the {} subtitles: {why}", self.label()))?;
        // YouTube answers 200 and nothing when it would rather not.
        Sidecar::parse(&text).map(Arc::new).map_err(|e| {
            tracing::debug!("{self:?}: {} bytes, {e}", text.len());
            format!("YouTube sent no {} subtitles", self.label())
        })
    }

    async fn download(&self) -> Result<String, String> {
        let client = match self.family {
            Some(family) => family.client(),
            None => HttpClient::shared(),
        }
        .map_err(|e| e.to_string())?;
        let mut response = client
            .get(&self.url)
            .accept_any_status()
            .send()
            .await
            .map_err(|e| e.to_string())?;
        match response.status() {
            200 => {}
            429 => return Err("YouTube is refusing them for now (429); try again later".into()),
            403 | 404 => {
                return Err(format!(
                    "YouTube answered {}. Their address may have expired: open the video again",
                    response.status()
                ));
            }
            status => return Err(format!("YouTube answered {status}")),
        }
        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(|e| e.to_string())? {
            if body.len() + chunk.len() > CAPTION_LIMIT {
                return Err("the file is too large to be subtitles".into());
            }
            body.extend_from_slice(&chunk);
        }
        Ok(String::from_utf8_lossy(&body).into_owned())
    }
}

/// `captions` in the order to offer them: those in the viewer's
/// `languages` first, in that order, and of one language an uploaded one
/// before the generated. The rest stay as YouTube lists them.
pub fn in_order_for<'a>(captions: &'a [Caption], languages: &[String]) -> Vec<&'a Caption> {
    let mut ordered: Vec<&Caption> = captions.iter().collect();
    ordered.sort_by_key(|caption| {
        let theirs = languages
            .iter()
            .position(|tag| same_language(tag, &caption.language));
        match theirs {
            Some(at) => (
                at,
                caption.generated,
                !languages[at].eq_ignore_ascii_case(&caption.language),
            ),
            None => (usize::MAX, false, false),
        }
    });
    ordered
}

impl fmt::Debug for Resolved {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Resolved")
            .field("playlist_url", &redact_url(&self.playlist_url))
            .field("title", &self.title)
            .field("channel", &self.channel)
            .field("live", &self.live)
            .field("ended", &self.ended)
            .field("expires", &self.expires)
            .field("language", &self.language)
            .field("chapters", &self.chapters.len())
            .field("captions", &self.captions.len())
            .finish()
    }
}

impl Resolved {
    /// Whether to play from the oldest segment whatever the playlist says.
    ///
    /// A broadcast is joined at its edge and a video played from its start,
    /// and the playlist tells the two apart by whether it has ended. One
    /// that ended a moment ago is a recording to whoever opens it, and until
    /// its playlist says so it would be joined seconds from its end (#412).
    pub fn plays_from_start(&self) -> bool {
        self.ended
    }

    /// What it is, in the words the log and `--resolve` use.
    pub fn kind(&self) -> &'static str {
        if self.live {
            "live"
        } else if self.ended {
            "a broadcast that has just ended"
        } else {
            "a video"
        }
    }
}

/// Resolves YouTube addresses by asking yt-dlp. Cheap to clone.
#[derive(Debug, Clone)]
pub struct Resolver {
    program: OsString,
    timeout: Duration,
    /// Whose session yt-dlp brings (#506): `None` is nobody's.
    sign_in: Option<SignIn>,
    /// Where a cookie jar goes (#507): `$XDG_RUNTIME_DIR` when `None`, which
    /// is every run but a test's.
    runtime_dir: Option<PathBuf>,
    /// The only IP family to ask over: whichever answers, when `None`.
    family: Option<IpFamily>,
}

/// IPv4 or IPv6.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IpFamily {
    V4,
    V6,
}

impl IpFamily {
    /// yt-dlp's option for asking over this family alone.
    fn arg(self) -> &'static str {
        match self {
            Self::V4 => "--force-ipv4",
            Self::V6 => "--force-ipv6",
        }
    }

    /// A client that connects over this family alone. One per family and
    /// process, so that streams share connections as they do through
    /// [`HttpClient::shared`].
    pub fn client(self) -> parallax::error::Result<HttpClient> {
        static V4: OnceLock<HttpClient> = OnceLock::new();
        static V6: OnceLock<HttpClient> = OnceLock::new();
        let (kept, from) = match self {
            Self::V4 => (&V4, IpAddr::from(Ipv4Addr::UNSPECIFIED)),
            Self::V6 => (&V6, IpAddr::from(Ipv6Addr::UNSPECIFIED)),
        };
        if let Some(client) = kept.get() {
            return Ok(client.clone());
        }
        let client = HttpClient::builder().local_address(Some(from)).build()?;
        Ok(kept.get_or_init(|| client).clone())
    }
}

impl Default for Resolver {
    fn default() -> Self {
        Self::new()
    }
}

impl Resolver {
    /// A resolver that runs [`PROGRAM_VAR`]'s program, or `yt-dlp`.
    pub fn new() -> Self {
        Self::with_program(program_from(std::env::var_os(PROGRAM_VAR)))
    }

    /// A resolver that runs `program`.
    fn with_program(program: impl Into<OsString>) -> Self {
        Self {
            program: program.into(),
            // Solving the player's challenges takes a JavaScript runtime
            // several seconds on a good day.
            timeout: Duration::from_secs(60),
            sign_in: None,
            runtime_dir: None,
            family: None,
        }
    }

    /// Have YouTube see the viewer signed in to a browser, or by a
    /// `cookies.txt` (#506), when it asks — see [`resolve`](Self::resolve).
    pub fn with_sign_in(mut self, sign_in: Option<SignIn>) -> Self {
        self.sign_in = sign_in;
        self
    }

    /// Ask over `family` alone: for an address that will be fetched over it.
    pub fn over(mut self, family: IpFamily) -> Self {
        self.family = Some(family);
        self
    }

    /// Bound how long yt-dlp may take: the tests' own.
    #[cfg(test)]
    fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Put cookie jars in `dir`: a test's own, which needs no login session.
    #[cfg(test)]
    fn with_runtime_dir(mut self, dir: &Path) -> Self {
        self.runtime_dir = Some(dir.to_path_buf());
        self
    }

    /// Ask yt-dlp for `target`'s playlist: as nobody, and again as the
    /// viewer when YouTube refuses for a reason signing in answers.
    ///
    /// Not signed in first, on purpose (#506). Asked with cookies, yt-dlp
    /// gives up the client that hands out a video's HLS without running
    /// YouTube's JavaScript (`visionos`, 2026-12), for ones that need it;
    /// with no JavaScript runtime — the Flatpak has none, and yt-dlp enables
    /// only deno by default — a signed-in answer has no stream at all. So
    /// the session is brought only where it is wanted: an age check, a bot
    /// check, a private or members-only video.
    pub async fn resolve(&self, target: &Target) -> Result<Resolved, YoutubeError> {
        let url = target.url();
        let args = ["-J", "--no-playlist", "--", url.as_str()];
        read_document(&self.run_as_nobody_first(&args).await?)
    }

    /// Some of `list`'s videos: at most `count`, from the `first` (counted
    /// from 1). `yt-dlp -J --flat-playlist` lists them without resolving
    /// each — each is resolved when it is played, as nobody first like any
    /// video. A feed is asked for signed in; a playlist as nobody first,
    /// like a video, since most are anyone's.
    pub async fn list(
        &self,
        list: &List,
        first: usize,
        count: usize,
    ) -> Result<Listed, YoutubeError> {
        let (first, count) = (first.clamp(1, FURTHEST), count.clamp(1, FURTHEST));
        let range = format!("{first}:{}", first + count - 1);
        let url = list.url();
        let args = ["-J", "--flat-playlist", "-I", &range, "--", &url];
        let stdout = if list.needs_sign_in() {
            let sign_in = self.sign_in.as_ref().ok_or(YoutubeError::NeedsSignIn)?;
            self.run(Some(sign_in), &args).await?
        } else {
            self.run_as_nobody_first(&args).await?
        };
        read_listing(&stdout, first, count)
    }

    /// Run yt-dlp with `args` as nobody, and again signed in when the
    /// refusal is one signing in may answer and there is a sign-in.
    ///
    /// A guest taken for a bot is asked for over IPv4 in between, unless
    /// the family is already settled: it is the network YouTube distrusts,
    /// not the viewer, and signing in would answer it only where yt-dlp
    /// has a JavaScript runtime ([`resolve`](Self::resolve)). When that
    /// does not answer either — there may be no IPv4 here at all — the
    /// first refusal stands.
    async fn run_as_nobody_first(&self, args: &[&str]) -> Result<String, YoutubeError> {
        let mut answer = self.run(None, args).await;
        if self.family.is_none()
            && let Err(YoutubeError::Refused(why)) = &answer
            && takes_for_a_bot(why)
        {
            tracing::info!("YouTube takes this network for a bot's; asking again over IPv4");
            match self.clone().over(IpFamily::V4).run(None, args).await {
                Ok(document) => answer = Ok(document),
                Err(e) => tracing::info!("nor over IPv4: {e}"),
            }
        }
        match (answer, &self.sign_in) {
            (Err(YoutubeError::Refused(why)), Some(sign_in)) if asks_to_sign_in(&why) => {
                // Its first sentence: the rest is yt-dlp's links to its FAQ.
                let why = why
                    .split_once(". ")
                    .map_or(why.as_str(), |(first, _)| first);
                tracing::info!(
                    "YouTube asks to sign in ({why}); asking again through {}",
                    sign_in.label()
                );
                self.run(Some(sign_in), args).await
            }
            (answer, _) => answer,
        }
    }

    /// Whether YouTube sees the viewer signed in: the subscriptions feed,
    /// one entry of it, answers only someone who is. `Ok` when it does;
    /// otherwise yt-dlp's reason — "Login details are needed…" when the
    /// browser's session is not signed in to YouTube, or why the browser's
    /// cookies could not be read.
    pub async fn check_sign_in(&self) -> Result<(), YoutubeError> {
        let args = ["-J", "--flat-playlist", "-I", "1:1", "--", ":ytsubs"];
        self.run(self.sign_in.as_ref(), &args).await.map(drop)
    }

    /// Run yt-dlp with `args`, as `sign_in` when there is one, and read
    /// what it printed.
    async fn run(&self, sign_in: Option<&SignIn>, args: &[&str]) -> Result<String, YoutubeError> {
        let child = tokio::process::Command::new(&self.program)
            .args(sign_in.into_iter().flat_map(SignIn::args))
            .args(self.family.map(IpFamily::arg))
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            // A resolve given up on — timed out, or its stream closed —
            // takes yt-dlp with it.
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound => {
                    YoutubeError::Missing(self.program.to_string_lossy().into_owned())
                }
                _ => YoutubeError::Failed(e.to_string()),
            })?;
        let output = tokio::time::timeout(self.timeout, child.wait_with_output())
            .await
            .map_err(|_| YoutubeError::TimedOut(self.timeout))?
            .map_err(|e| YoutubeError::Failed(e.to_string()))?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        for warning in stderr
            .lines()
            .filter_map(|l| l.trim().strip_prefix("WARNING:"))
        {
            tracing::debug!("yt-dlp:{}", scrub(warning));
        }
        if !output.status.success() {
            let refused = refusal(&stderr, &output.status.to_string());
            if sign_in.is_some()
                && let YoutubeError::Refused(why) = &refused
            {
                // Cookies it could not decrypt are skipped with a line on
                // stderr, and the request then fails as if signed out: when
                // it asks to sign in even so, the keyring is why. Any other
                // refusal (removed, another country) is its own, whatever
                // a few old cookies did.
                if asks_to_sign_in(why)
                    && let Some(said) = keyring_failure(&stderr)
                {
                    return Err(YoutubeError::Keyring(said));
                }
                // Signed in with no JavaScript runtime, the formats are lost
                // to a challenge it could not solve, and that warning comes
                // first; the refusal after it is whatever it then is
                // ("Requested format is not available"). Not keyed on "no
                // supported JavaScript runtime", which yt-dlp prints on every
                // run without one — a private video would read as this.
                if stderr.contains("challenge solving failed") {
                    return Err(YoutubeError::NeedsRuntime(why.clone()));
                }
            }
            return Err(refused);
        }
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    }

    /// A hook for `HlsSrcConfig::with_url_refresher`: resolves `target`
    /// again when the playlist stops accepting the address it was opened
    /// with, so a session does not end when the address expires.
    pub fn refresher(&self, target: Target) -> UrlRefresher {
        let resolver = self.clone();
        std::sync::Arc::new(move || {
            let (resolver, target) = (resolver.clone(), target.clone());
            Box::pin(async move {
                resolver
                    .resolve(&target)
                    .await
                    .map(|resolved| resolved.playlist_url)
                    .map_err(|e| parallax::error::Error::Element(e.to_string()))
            })
        })
    }
}

impl Resolver {
    /// The cookie `name` that the browser `browser` (as
    /// `--cookies-from-browser` takes it) keeps for `domain` or a subdomain
    /// of it (#507), read through yt-dlp: it writes the browser's cookies
    /// to a jar, and is then refused the address it is given —
    /// `file:///dev/null`, file addresses being off by default — so it asks
    /// the network nothing. Its configuration is not read: nothing in it
    /// has a say here. The jar is in a directory only this user may enter,
    /// under `$XDG_RUNTIME_DIR` (memory, not disk), and is gone before this
    /// returns, however it returns.
    pub async fn browser_cookie(
        &self,
        browser: &str,
        domain: &str,
        name: &str,
    ) -> Result<Option<String>, YoutubeError> {
        let scratch = match &self.runtime_dir {
            Some(dir) => Scratch::in_dir(dir),
            None => Scratch::new(),
        }
        .map_err(|e| YoutubeError::Failed(e.to_string()))?;
        let jar = scratch.0.join("cookies.txt");
        let child = tokio::process::Command::new(&self.program)
            .args([
                "--ignore-config",
                "--simulate",
                "--cookies-from-browser",
                browser,
            ])
            .arg("--cookies")
            .arg(&jar)
            .args(["--", "file:///dev/null"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound => {
                    YoutubeError::Missing(self.program.to_string_lossy().into_owned())
                }
                _ => YoutubeError::Failed(e.to_string()),
            })?;
        let output = tokio::time::timeout(self.timeout, child.wait_with_output())
            .await
            .map_err(|_| YoutubeError::TimedOut(self.timeout))?
            .map_err(|e| YoutubeError::Failed(e.to_string()))?;
        // It exits refusing the address either way; the jar is the answer.
        let stderr = String::from_utf8_lossy(&output.stderr);
        match tokio::fs::read_to_string(&jar).await {
            Ok(text) => match crate::signin::cookie_in(&text, domain, name, SystemTime::now()) {
                Some(cookie) => Ok(Some(cookie)),
                // yt-dlp writes the jar even when the keyring would not open
                // and it decrypted nothing: then that is why, not "not
                // signed in there".
                None => match keyring_failure(&stderr) {
                    Some(said) => Err(YoutubeError::Keyring(said)),
                    None => Ok(None),
                },
            },
            Err(_) => Err(refusal(&stderr, &output.status.to_string())),
        }
    }
}

/// A directory of this process's own under `$XDG_RUNTIME_DIR`, only this
/// user may enter, removed when dropped. Never anywhere else: the jar yt-dlp
/// writes into it holds every cookie the browser has, and the runtime
/// directory is memory, gone at logout — a disk temporary directory is not.
struct Scratch(PathBuf);

/// What a scratch directory's name starts with; the process id follows.
const SCRATCH_PREFIX: &str = "parallax-player-cookies-";

impl Scratch {
    fn new() -> std::io::Result<Self> {
        let base = std::env::var_os("XDG_RUNTIME_DIR")
            .filter(|dir| !dir.is_empty())
            .ok_or_else(|| {
                std::io::Error::other(
                    "$XDG_RUNTIME_DIR is not set, and the browser's cookies are never \
                     written to disk; use a cookies.txt instead",
                )
            })?;
        Self::in_dir(Path::new(&base))
    }

    /// One under `base`, after removing those a process that is gone left
    /// behind — killed while yt-dlp was out, a drop never ran.
    fn in_dir(base: &Path) -> std::io::Result<Self> {
        use std::os::unix::fs::DirBuilderExt;
        for entry in std::fs::read_dir(base)?.flatten() {
            let name = entry.file_name();
            let Some(pid) = name
                .to_str()
                .and_then(|name| name.strip_prefix(SCRATCH_PREFIX))
                .and_then(|rest| rest.split('-').next())
                .and_then(|pid| pid.parse::<u32>().ok())
            else {
                continue;
            };
            if !Path::new("/proc").join(pid.to_string()).exists() {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
        let since = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default();
        let dir = base.join(format!(
            "{SCRATCH_PREFIX}{}-{}",
            std::process::id(),
            since.as_nanos()
        ));
        std::fs::DirBuilder::new().mode(0o700).create(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.0) {
            tracing::warn!("could not remove {}: {e}", self.0.display());
        }
    }
}

/// The program to run: `value` when set and not empty, else `yt-dlp`.
fn program_from(value: Option<OsString>) -> OsString {
    value
        .filter(|program| !program.is_empty())
        .unwrap_or_else(|| OsStr::new("yt-dlp").to_owned())
}

/// Whether a refusal is one a signed-in viewer might not get. YouTube's
/// "Sign in to confirm your age", "Sign in to confirm you're not a bot",
/// "Private video. Sign in if you've been granted access", a members-only
/// video's "Join this channel…", yt-dlp's "Login details are needed": each
/// names signing in, the cookies, or the members.
fn asks_to_sign_in(why: &str) -> bool {
    let why = why.to_ascii_lowercase();
    [
        "sign in",
        "--cookies",
        "login details",
        "members",
        "join this channel",
    ]
    .iter()
    .any(|words| why.contains(words))
}

/// Whether a refusal is YouTube's bot check: "Sign in to confirm you’re
/// not a bot", whichever apostrophe it is written with.
fn takes_for_a_bot(why: &str) -> bool {
    why.to_ascii_lowercase().contains("not a bot")
}

/// The JSON document in what yt-dlp printed: one line of it. A `--print`
/// in the user's configuration could put more beside it; the document is
/// the line that is an object.
fn document_in(stdout: &str) -> Result<Value, YoutubeError> {
    let line = stdout
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| line.starts_with('{'))
        .ok_or_else(|| YoutubeError::Unexpected("no JSON document".into()))?;
    serde_json::from_str(line).map_err(|e| YoutubeError::Unexpected(format!("not JSON: {e}")))
}

/// What `yt-dlp -J --flat-playlist -I first:…` printed, read (#510). An
/// entry whose id is not a video's — a channel, another playlist — is not
/// listed. There may be more when the list's count says so, or, for a
/// feed, which states none, when a whole `count` came back.
fn read_listing(stdout: &str, first: usize, count: usize) -> Result<Listed, YoutubeError> {
    let document = document_in(stdout)?;
    let entries = document
        .get("entries")
        .and_then(Value::as_array)
        .ok_or_else(|| YoutubeError::Unexpected("no entries".into()))?;
    let text = |value: &Value, key: &str| {
        value
            .get(key)
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
            .map(str::to_string)
    };
    let videos = entries
        .iter()
        .filter_map(|entry| {
            let target = video(entry.get("id")?.as_str()?)?;
            Some(Listing {
                target,
                title: text(entry, "title"),
                channel: text(entry, "channel").or_else(|| text(entry, "uploader")),
            })
        })
        .collect();
    let next = first + count;
    let more = match document.get("playlist_count").and_then(Value::as_u64) {
        Some(total) => (next - 1) < total as usize,
        None => entries.len() >= count,
    };
    Ok(Listed {
        title: text(&document, "title"),
        videos,
        next: more.then_some(next),
    })
}

/// What yt-dlp printed, read.
fn read_document(stdout: &str) -> Result<Resolved, YoutubeError> {
    let document = document_in(stdout)?;

    let text = |key: &str| document.get(key).and_then(Value::as_str);
    let formats = document
        .get("formats")
        .and_then(Value::as_array)
        .ok_or_else(|| YoutubeError::Unexpected("no formats".into()))?;
    let playlist_url = formats
        .iter()
        .filter(|format| {
            format
                .get("protocol")
                .and_then(Value::as_str)
                .is_some_and(|protocol| protocol.starts_with("m3u8"))
        })
        .find_map(|format| format.get("manifest_url").and_then(Value::as_str))
        .ok_or(YoutubeError::NoHls)?
        .to_string();
    if !playlist_url.starts_with("https://") {
        return Err(YoutubeError::Unexpected(
            "a playlist address that is not https".into(),
        ));
    }

    let live = document.get("is_live").and_then(Value::as_bool) == Some(true)
        || text("live_status") == Some("is_live");
    Ok(Resolved {
        expires: expiry(&playlist_url),
        // `title` has the time appended for a broadcast; `fulltitle` is
        // the one the channel gave it.
        title: text("fulltitle")
            .or_else(|| text("title"))
            .unwrap_or_default()
            .to_string(),
        channel: text("channel")
            .or_else(|| text("uploader"))
            .map(str::to_string),
        live,
        ended: text("live_status") == Some("post_live"),
        // A broadcast's position counts from where it was joined, not from
        // where its chapters do.
        chapters: if live {
            Vec::new()
        } else {
            chapters(&document)
        },
        // Nor are a broadcast's subtitles a file.
        captions: if live {
            Vec::new()
        } else {
            captions(&document, family_of(&playlist_url))
        },
        language: text("language")
            .map(str::trim)
            .filter(|language| !language.is_empty())
            .map(str::to_string),
        playlist_url,
    })
}

/// The subtitles of yt-dlp's document that come as SubRip (#930): every
/// uploaded one, and the one YouTube generated from the sound
/// (`<language>-orig` among `automatic_captions`). The rest of those are
/// machine translations, which YouTube refuses too readily to offer (429,
/// 2026-12-28), and the generated one again under its plain name.
fn captions(document: &Value, family: Option<IpFamily>) -> Vec<Caption> {
    let Some(video) = document.get("id").and_then(Value::as_str) else {
        return Vec::new();
    };
    let tracks = |key: &str| {
        document
            .get(key)
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
    };
    let caption = |key: &str, formats: &Value, generated: bool| {
        let text = |format: &Value, field: &str| {
            format
                .get(field)
                .and_then(Value::as_str)
                .map(str::to_string)
        };
        let format = formats
            .as_array()?
            .iter()
            .find(|format| format.get("ext").and_then(Value::as_str) == Some("srt"))?;
        let url = text(format, "url").filter(|url| url.starts_with("https://"))?;
        let language = key.strip_suffix("-orig").unwrap_or(key).to_string();
        let name = text(format, "name")
            .map(|name| name.trim_end_matches(" (Original)").to_string())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| language.clone());
        Some(Caption {
            id: format!("{video}/{key}"),
            language,
            name,
            generated,
            url,
            family,
        })
    };
    let uploaded = tracks("subtitles").filter_map(|(key, formats)| caption(key, formats, false));
    let generated = tracks("automatic_captions")
        .filter(|(key, _)| key.ends_with("-orig"))
        .filter_map(|(key, formats)| caption(key, formats, true));
    uploaded.chain(generated).collect()
}

/// The latest a chapter may start, in seconds: half of what a `ClockTime`'s
/// nanoseconds hold (`u64::MAX` ns is some 584 years, and is
/// `ClockTime::NONE`), so the conversion can neither saturate nor land on
/// the sentinel.
const MAX_START_SECONDS: f64 = (u64::MAX / 2) as f64 / 1e9;

/// yt-dlp's `chapters`: `[{start_time, end_time, title}]`, in seconds
/// from the start of the video — the time a finished playlist's position
/// counts in (#346). `null`, absent, or an entry with no usable start is
/// none; so is one that starts after the video ends, or past
/// [`MAX_START_SECONDS`] — a start that saturated into `u64::MAX` would be
/// `ClockTime::NONE`, no time at all.
fn chapters(document: &Value) -> Vec<Chapter> {
    let last = document
        .get("duration")
        .and_then(Value::as_f64)
        .filter(|duration| duration.is_finite() && *duration > 0.0)
        .map_or(MAX_START_SECONDS, |duration| {
            duration.min(MAX_START_SECONDS)
        });
    let mut chapters: Vec<Chapter> = document
        .get("chapters")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|chapter| {
            let start = chapter.get("start_time")?.as_f64()?;
            (start.is_finite() && (0.0..=last).contains(&start)).then(|| Chapter {
                start: ClockTime::from_nanos((start * 1e9).round() as u64),
                title: chapter
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .trim()
                    .to_string(),
            })
        })
        .collect();
    chapters.sort_by_key(|chapter| chapter.start);
    chapters
}

/// The `expire/<unix time>` a googlevideo address carries in its path.
fn expiry(url: &str) -> Option<SystemTime> {
    let mut segments = url.split(['?', '#']).next()?.split('/');
    segments.find(|segment| *segment == "expire")?;
    let secs = segments.next()?.parse().ok()?;
    Some(SystemTime::UNIX_EPOCH + Duration::from_secs(secs))
}

/// The IP family a googlevideo address may be fetched over: that of the
/// viewer's address, which it carries in its path (`ip/<address>`, an IPv6
/// one's colons percent-encoded). `None` when it names none.
pub fn family_of(url: &str) -> Option<IpFamily> {
    let mut segments = url.split(['?', '#']).next()?.split('/');
    segments.find(|segment| *segment == "ip")?;
    let address = percent_decode_str(segments.next()?).decode_utf8().ok()?;
    Some(match address.parse().ok()? {
        IpAddr::V4(_) => IpFamily::V4,
        IpAddr::V6(_) => IpFamily::V6,
    })
}

/// What yt-dlp said when it could not open the keyring a Chromium-family
/// browser locks its cookies with: `secretstorage` missing (GNOME),
/// `kwallet-query` missing (KDE), no key in the keyring, or the warning that
/// follows any of them. Its words, not ours: they name what to install.
fn keyring_failure(stderr: &str) -> Option<String> {
    const SAID: &[&str] = &[
        "secretstorage not available",
        "kwallet-query command not found",
        "failed to read from keyring",
        "cannot decrypt v11 cookies",
    ];
    stderr
        .lines()
        .map(str::trim)
        .find(|line| SAID.iter().any(|said| line.contains(said)))
        .map(|line| {
            let line = line
                .strip_prefix("ERROR:")
                .or_else(|| line.strip_prefix("WARNING:"))
                .unwrap_or(line);
            scrub(line.trim())
        })
}

/// yt-dlp's reason for failing, from what it wrote on stderr: its last
/// `ERROR:` line, without the `[youtube] <id>:` in front, and without any
/// googlevideo address whole.
fn refusal(stderr: &str, status: &str) -> YoutubeError {
    let last_error = stderr
        .lines()
        .rev()
        .find_map(|line| line.trim().strip_prefix("ERROR:"));
    let Some(line) = last_error else {
        let last = stderr.lines().rev().map(str::trim).find(|l| !l.is_empty());
        return YoutubeError::Failed(match last {
            Some(last) => format!("it exited with {status}: {}", scrub(last)),
            None => format!("it exited with {status}"),
        });
    };
    let mut why = line.trim();
    // `[youtube] aqz-KE-bpKQ: Private video…`
    if let Some(rest) = why.strip_prefix('[').and_then(|r| r.split_once("] ")) {
        why = rest.1;
        if let Some((id, rest)) = why.split_once(": ")
            && !id.contains(' ')
        {
            why = rest;
        }
    }
    YoutubeError::Refused(scrub(why))
}

/// `text` with every googlevideo address cut down by `redact_url`.
fn scrub(text: &str) -> String {
    const HOST: &str = "googlevideo.com";
    text.split(' ')
        .map(|word| {
            let Some(host) = word.find(HOST) else {
                return word.to_string();
            };
            // `(https://…/index.m3u8):` — the address without what the
            // sentence put around it.
            let Some(start) = word[..host]
                .find("http")
                .filter(|&start| word[start..host].contains("://"))
            else {
                // No scheme in front of the host, so `redact_url` could not
                // tell the host from the path: keep the host, drop the rest.
                let after = host + HOST.len();
                return if after < word.len() {
                    format!("{}/...", &word[..after])
                } else {
                    word.to_string()
                };
            };
            let end = word
                .trim_end_matches([':', ',', ';', ')', ']'])
                .len()
                .max(start);
            format!(
                "{}{}{}",
                &word[..start],
                redact_url(&word[start..end]),
                &word[end..]
            )
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    // Recorded with yt-dlp 2026.11.23 on 2026-12-05 and then scrubbed
    // (`tests/fixtures/youtube/`): reduced to the fields a player could
    // read, every address replaced by one of the same shape whose values
    // are placeholders — the documentation address 192.0.2.1 for the
    // viewer's. A video: Big Buck Bunny, from the Blender Foundation. A
    // broadcast: Lofi Girl's, opened as `@LofiGirl/live`.
    //
    // `post_live.json` is **not** a recording: it is `live.json` with
    // `is_live`, `was_live` and `live_status` edited to what yt-dlp's
    // extractor sets for a broadcast that has just ended. What YouTube's
    // playlist looks like in that state has not been observed (#412).
    //
    // `chapters.json` is `vod.json` with the id, title, channel, duration,
    // language and `chapters` of "Making of CHARGE" (pNPPVCPuWG8) as
    // yt-dlp printed them on 2026-12-13 (#503); the rest, `_version`
    // included, is still `vod.json`'s.
    const VOD: &str = include_str!("../tests/fixtures/youtube/vod.json");
    const LIVE: &str = include_str!("../tests/fixtures/youtube/live.json");
    const CHAPTERS: &str = include_str!("../tests/fixtures/youtube/chapters.json");
    // `captions.json` is `vod.json`'s formats under the id, title, channel,
    // duration and language of dQw4w9WgXcQ, with three of its `subtitles`
    // and three of its `automatic_captions` as yt-dlp 2026.12.12 printed
    // them on 2026-12-28 (#930), their addresses scrubbed as the rest are;
    // `_version` is still `vod.json`'s.
    const CAPTIONS: &str = include_str!("../tests/fixtures/youtube/captions.json");
    // `playlist.json` is `yt-dlp -J --flat-playlist -I 1:3` of the public
    // "Blender Conference 2024" playlist, signed out, on 2026-12-13 (#510),
    // cut to the fields of the document and of each entry this reads or
    // could, thumbnails and timestamps left out.
    const PLAYLIST: &str = include_str!("../tests/fixtures/youtube/playlist.json");

    fn one_line(document: &str) -> String {
        serde_json::from_str::<Value>(document).unwrap().to_string()
    }

    #[test]
    fn the_addresses_people_paste_are_read() {
        let bunny = Some(Target::Video("aqz-KE-bpKQ".into()));
        for address in [
            "https://www.youtube.com/watch?v=aqz-KE-bpKQ",
            "youtube.com/watch?v=aqz-KE-bpKQ",
            "http://m.youtube.com/watch?v=aqz-KE-bpKQ",
            "https://music.youtube.com/watch?v=aqz-KE-bpKQ",
            "https://www.youtube.com/watch?app=desktop&v=aqz-KE-bpKQ&t=30s",
            "https://www.youtube.com/watch?v=aqz-KE-bpKQ&list=PL0123456789",
            "https://www.youtube.com/watch?v=aqz-KE-bpKQ#comments",
            // The first `v` that is an id, as before #510's shared reader.
            "https://www.youtube.com/watch?v=bad&v=aqz-KE-bpKQ",
            "https://youtu.be/aqz-KE-bpKQ",
            "youtu.be/aqz-KE-bpKQ?si=share-tracker",
            "https://www.youtube.com/live/aqz-KE-bpKQ?feature=share",
            "https://www.youtube.com/shorts/aqz-KE-bpKQ",
            "https://www.youtube.com/embed/aqz-KE-bpKQ",
            "https://www.youtube-nocookie.com/embed/aqz-KE-bpKQ",
            "  HTTPS://WWW.YOUTUBE.COM/watch?v=aqz-KE-bpKQ  ",
        ] {
            assert_eq!(Target::parse(address), bunny, "{address}");
        }
        assert_eq!(
            Target::parse("https://www.youtube.com/@LofiGirl/live"),
            Some(Target::Live("LofiGirl".into()))
        );
        assert_eq!(
            Target::parse("youtube.com/@%E3%81%82%E3%81%84%E3%81%86/live"),
            Some(Target::Live("あいう".into()))
        );
    }

    #[test]
    fn what_is_not_one_video_is_not_read() {
        for address in [
            "https://www.youtube.com/",
            "https://www.youtube.com/@LofiGirl",
            "https://www.youtube.com/@LofiGirl/videos",
            "https://www.youtube.com/playlist?list=PL0123456789",
            "https://www.youtube.com/results?search_query=bunny",
            "https://www.youtube.com/watch?list=PL0123456789",
            // Ids are eleven characters of a known set: nothing else is
            // passed on.
            "https://www.youtube.com/watch?v=aqz-KE-bpK",
            "https://www.youtube.com/watch?v=aqz-KE-bpKQQ",
            "https://www.youtube.com/watch?v=aqz-KE-bp%51",
            "https://youtu.be/aqz-KE-bpKQ/extra",
            "https://www.youtube.com/@a/live",
            "https://www.youtube.com/@has space/live",
            "https://www.youtube.com/LofiGirl/live",
            "https://notyoutube.com/watch?v=aqz-KE-bpKQ",
            "https://www.youtube.com.evil.example/watch?v=aqz-KE-bpKQ",
            "twitch.tv/somebody",
        ] {
            assert_eq!(Target::parse(address), None, "{address}");
        }
    }

    /// Lists (#510): a playlist by its id, the feeds by their pages, the
    /// playlist a video was opened from; nothing that is not one.
    #[test]
    fn the_addresses_of_lists_are_read() {
        let playlist = |id: &str| Some(List::Playlist(id.into()));
        for (address, list) in [
            (
                "https://www.youtube.com/playlist?list=PLa1F2ddGya_-Ymw4YlOjqrdQxiRMJql5x",
                playlist("PLa1F2ddGya_-Ymw4YlOjqrdQxiRMJql5x"),
            ),
            (
                "youtube.com/playlist?list=OLAK5uy_abc&si=x",
                playlist("OLAK5uy_abc"),
            ),
            (
                "m.youtube.com/playlist?list=WL",
                Some(List::Feed(Feed::WatchLater)),
            ),
            (
                "https://www.youtube.com/feed/subscriptions",
                Some(List::Feed(Feed::Subscriptions)),
            ),
            ("youtube.com/feed/history/", Some(List::Feed(Feed::History))),
            // Not lists: a video, a feed with no list, an id with more in it.
            ("youtube.com/watch?v=aqz-KE-bpKQ&list=PLx1", None),
            ("youtube.com/feed/trending", None),
            ("youtube.com/playlist?list=PL;rm", None),
            ("youtube.com/playlist", None),
            ("youtu.be/playlist?list=PLx1", None),
            ("example.com/playlist?list=PLx1", None),
        ] {
            assert_eq!(List::parse(address), list, "{address}");
        }
        assert_eq!(
            List::of_video("https://www.youtube.com/watch?v=aqz-KE-bpKQ&list=PLx1&index=3"),
            playlist("PLx1")
        );
        assert_eq!(
            List::of_video("youtu.be/aqz-KE-bpKQ?list=WL"),
            Some(List::Feed(Feed::WatchLater))
        );
        assert_eq!(List::of_video("youtube.com/watch?v=aqz-KE-bpKQ"), None);
        assert_eq!(List::of_video("youtube.com/playlist?list=PLx1"), None);

        // Each is opened again by the address it is shown under.
        for list in [
            List::Playlist("PLx1".into()),
            List::Feed(Feed::Subscriptions),
            List::Feed(Feed::WatchLater),
            List::Feed(Feed::History),
        ] {
            assert_eq!(List::parse(&list.address()), Some(list.clone()), "{list:?}");
        }
    }

    /// A flat listing: the videos, their titles and channels, and whether
    /// there are more — by the count when the list states one, else by a
    /// whole page having come back.
    #[test]
    fn a_flat_listing_is_read() {
        let listed = read_listing(&one_line(PLAYLIST), 1, 3).unwrap();
        assert_eq!(listed.title.as_deref(), Some("Blender Conference 2024"));
        assert_eq!(listed.videos.len(), 3);
        assert_eq!(
            listed.videos[0],
            Listing {
                target: Target::Video("VZ5022VaMmA".into()),
                title: Some("Keynote — Blender Conference 2024".into()),
                channel: Some("Blender".into()),
            }
        );
        // 87 in the playlist: more after the third.
        assert_eq!(listed.next, Some(4));
        assert_eq!(read_listing(&one_line(PLAYLIST), 85, 3).unwrap().next, None);

        // A feed states no count.
        let mut feed: Value = serde_json::from_str(PLAYLIST).unwrap();
        feed.as_object_mut().unwrap().remove("playlist_count");
        let feed = feed.to_string();
        assert_eq!(read_listing(&feed, 1, 3).unwrap().next, Some(4));
        assert_eq!(read_listing(&feed, 1, 50).unwrap().next, None);

        // What is not a video is not listed.
        let mut odd: Value = serde_json::from_str(PLAYLIST).unwrap();
        odd["entries"][1]["id"] = "UCSMOQeBJ2RAnuFungnQOxLg".into();
        assert_eq!(
            read_listing(&odd.to_string(), 1, 3).unwrap().videos.len(),
            2
        );
    }

    /// How a list is asked for: a playlist as nobody, with its range; a
    /// feed signed in, and not at all without a sign-in.
    #[tokio::test]
    async fn a_list_is_asked_for_as_who_may_have_it() {
        let StandIns {
            lister, list_log, ..
        } = stand_ins();
        let runs = || -> Vec<String> {
            let text = std::fs::read_to_string(list_log).unwrap_or_default();
            std::fs::remove_file(list_log).ok();
            text.split("---\n")
                .filter(|run| !run.is_empty())
                .map(|run| run.lines().collect::<Vec<_>>().join(" "))
                .collect()
        };
        let signed = "firefox:/home/me/.config/mozilla/firefox";
        let nobody = Resolver::with_program(lister);
        let viewer = nobody
            .clone()
            .with_sign_in(Some(SignIn::browser(signed).unwrap()));

        let listed = viewer
            .list(
                &List::Playlist("PLa1F2ddGya_-Ymw4YlOjqrdQxiRMJql5x".into()),
                51,
                50,
            )
            .await
            .unwrap();
        assert_eq!(listed.videos.len(), 3);
        assert_eq!(
            runs(),
            ["-J --flat-playlist -I 51:100 -- \
              https://www.youtube.com/playlist?list=PLa1F2ddGya_-Ymw4YlOjqrdQxiRMJql5x"]
        );

        viewer
            .list(&List::Feed(Feed::Subscriptions), 1, 50)
            .await
            .unwrap();
        assert_eq!(
            runs(),
            [format!(
                "--cookies-from-browser {signed} -J --flat-playlist -I 1:50 -- :ytsubs"
            )]
        );

        assert_eq!(
            nobody.list(&List::Feed(Feed::WatchLater), 1, 50).await,
            Err(YoutubeError::NeedsSignIn)
        );
        assert!(
            runs().is_empty(),
            "nothing is run for a feed without a sign-in"
        );

        // A range off the end of every list is kept to `FURTHEST`, not
        // overflowed.
        viewer
            .list(&List::Playlist("PLx1".into()), usize::MAX, usize::MAX)
            .await
            .ok();
        assert_eq!(
            runs(),
            [format!(
                "-J --flat-playlist -I {FURTHEST}:{} -- \
                 https://www.youtube.com/playlist?list=PLx1",
                2 * FURTHEST - 1
            )]
        );
    }

    #[test]
    fn a_target_is_shown_and_asked_for_by_its_youtube_address() {
        let video = Target::Video("aqz-KE-bpKQ".into());
        assert_eq!(video.address(), "youtube.com/watch?v=aqz-KE-bpKQ");
        assert_eq!(video.url(), "https://www.youtube.com/watch?v=aqz-KE-bpKQ");
        let live = Target::Live("LofiGirl".into());
        assert_eq!(live.address(), "youtube.com/@LofiGirl/live");
        assert_eq!(Target::parse(&live.url()), Some(live));
    }

    /// A video's chapters are read in time order, from seconds; a video
    /// with none, and a broadcast, has none (#503).
    #[test]
    fn a_video_brings_its_chapters() {
        let resolved = read_document(&one_line(CHAPTERS)).unwrap();
        assert_eq!(resolved.title, "Making of CHARGE - Blender Open Movie");
        let starts: Vec<u64> = resolved
            .chapters
            .iter()
            .map(|chapter| chapter.start.nanos() / 1_000_000_000)
            .collect();
        assert_eq!(starts, [0, 64, 125, 167, 221, 283, 338, 412, 494, 528, 608]);
        assert_eq!(resolved.chapters[1].title, "Story and World Building");

        assert!(read_document(&one_line(VOD)).unwrap().chapters.is_empty());

        // Out of order, fractional, untitled, unusable: sorted, kept to the
        // nanosecond, kept untitled, dropped.
        let mut document: Value = serde_json::from_str(CHAPTERS).unwrap();
        document["chapters"] = serde_json::json!([
            {"start_time": 90.5, "title": " Later "},
            {"start_time": 0, "end_time": 90.5},
            {"start_time": -1, "title": "Before the start"},
            {"title": "No start"},
            {"start_time": 679, "title": "After the end"},
            {"start_time": 1e300, "title": "Never"},
            // ~634 years: past `u64::MAX` nanoseconds, under a thousand years.
            {"start_time": 2e10, "title": "Past a ClockTime"},
        ]);
        let chapters = read_document(&document.to_string()).unwrap().chapters;
        assert_eq!(chapters.len(), 2);
        // With no duration stated, only what a `ClockTime` cannot hold.
        document.as_object_mut().unwrap().remove("duration");
        let unbounded = read_document(&document.to_string()).unwrap().chapters;
        assert_eq!(unbounded.len(), 3);
        assert!(unbounded.iter().all(|chapter| chapter.start.is_some()));
        assert_eq!(chapters[0].start, ClockTime::ZERO);
        assert_eq!(chapters[0].title, "");
        assert_eq!(chapters[1].start, ClockTime::from_millis(90_500));
        assert_eq!(chapters[1].title, "Later");

        // A broadcast's position counts from where it was joined.
        document["is_live"] = Value::Bool(true);
        assert!(
            read_document(&document.to_string())
                .unwrap()
                .chapters
                .is_empty()
        );
    }

    #[test]
    fn a_video_resolves_to_its_multivariant_playlist() {
        let resolved = read_document(&one_line(VOD)).unwrap();
        assert!(
            resolved
                .playlist_url
                .starts_with("https://manifest.googlevideo.com/api/manifest/hls_variant/"),
            "{resolved:?}"
        );
        assert!(resolved.playlist_url.ends_with("/file/index.m3u8"));
        assert!(!resolved.live);
        assert_eq!(
            resolved.title,
            "Big Buck Bunny 60fps 4K - Official Blender Foundation Short Film"
        );
        assert_eq!(resolved.channel.as_deref(), Some("Blender"));
        assert_eq!(
            resolved.expires,
            Some(SystemTime::UNIX_EPOCH + Duration::from_secs(1_764_979_200))
        );
        assert_eq!(resolved.language.as_deref(), Some("en"));
    }

    /// A video with dubbed sound: yt-dlp's `language` is the original's
    /// (`en-US` beside 23 dubs, observed 2026-12), and an empty or absent
    /// one is no language.
    #[test]
    fn the_language_a_video_was_made_in_is_read() {
        let with = |language: Value| {
            let mut document: Value = serde_json::from_str(VOD).unwrap();
            document["language"] = language;
            read_document(&document.to_string()).unwrap().language
        };
        assert_eq!(with("en-US".into()).as_deref(), Some("en-US"));
        assert_eq!(with("".into()), None);
        assert_eq!(with(Value::Null), None);
        assert_eq!(read_document(&one_line(LIVE)).unwrap().language, None);
    }

    /// The uploaded subtitles and the generated one, as SubRip; not the
    /// machine translations, nor the generated one a second time (#930).
    #[test]
    fn a_videos_subtitles_are_read() {
        let captions = read_document(&one_line(CAPTIONS)).unwrap().captions;
        let labels: Vec<_> = captions.iter().map(Caption::label).collect();
        // serde_json keeps an object's keys sorted, or as written: either
        // way these three, then the generated one.
        assert_eq!(
            labels,
            [
                "German (Germany)",
                "English",
                "Japanese",
                "English (auto-generated)"
            ]
        );
        let generated = captions.last().unwrap();
        assert_eq!(generated.id, "dQw4w9WgXcQ/en-orig");
        assert_eq!(generated.language, "en");
        assert!(captions.iter().all(|c| c.url.contains("fmt=srt")));
        assert_eq!(captions[0].family, Some(IpFamily::V4));
        // An address is a credential.
        let printed = format!("{captions:?}");
        assert!(!printed.contains("SIGNATURE") && !printed.contains("192.0.2.1"));

        assert!(read_document(&one_line(VOD)).unwrap().captions.is_empty());
        let mut live: Value = serde_json::from_str(CAPTIONS).unwrap();
        live["is_live"] = true.into();
        assert!(
            read_document(&live.to_string())
                .unwrap()
                .captions
                .is_empty()
        );
    }

    #[test]
    fn the_viewers_languages_are_offered_first() {
        let captions = read_document(&one_line(CAPTIONS)).unwrap().captions;
        let offered = |languages: &[&str]| -> Vec<String> {
            let languages: Vec<String> = languages.iter().map(|l| l.to_string()).collect();
            in_order_for(&captions, &languages)
                .into_iter()
                .map(|c| c.id.trim_start_matches("dQw4w9WgXcQ/").to_string())
                .collect()
        };
        assert_eq!(offered(&["fr", "en"]), ["en", "en-orig", "de-DE", "ja"]);
        assert_eq!(offered(&["ja", "de"]), ["ja", "de-DE", "en", "en-orig"]);
        assert_eq!(offered(&[]), ["de-DE", "en", "ja", "en-orig"]);
    }

    /// YouTube answers 200 and nothing when it would rather not say.
    #[tokio::test]
    async fn subtitles_that_cannot_be_had_say_why() {
        let site = crate::stream::fixture::site(&[]);
        site.lock().unwrap().insert("/en".into(), Vec::new());
        let addr = crate::stream::fixture::serve(site).await;
        let caption = Caption {
            id: "aqz-KE-bpKQ/en".into(),
            language: "en".into(),
            name: "English".into(),
            generated: false,
            url: format!("http://{addr}/en"),
            family: Some(IpFamily::V4),
        };
        let why = caption.clone().load().await.unwrap_err();
        assert_eq!(why, "YouTube sent no English subtitles");

        // And a server that cannot be reached is named without the address.
        let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = closed.local_addr().unwrap();
        drop(closed);
        let unreachable = Caption {
            url: format!("http://{addr}/en?signature=SECRET"),
            ..caption
        };
        let why = unreachable.load().await.unwrap_err();
        assert!(why.starts_with("Could not get the English"), "{why}");
        assert!(!why.contains("SECRET"), "{why}");
    }

    #[test]
    fn a_broadcast_is_live_and_keeps_the_title_its_channel_gave_it() {
        let resolved = read_document(&one_line(LIVE)).unwrap();
        assert!(resolved.live);
        assert_eq!(
            resolved.title,
            "christmas lofi radio 🎄 cozy ambience to relax to"
        );
        assert!(resolved.playlist_url.contains("/source/yt_live_broadcast/"));
    }

    /// Nothing about the address escapes through `Debug`: it is what a
    /// `tracing::debug!("{resolved:?}")` would print.
    #[test]
    fn a_resolved_playlist_prints_without_its_credentials() {
        let shown = format!("{:?}", read_document(&one_line(VOD)).unwrap());
        assert!(
            shown.contains("https://manifest.googlevideo.com/.../index.m3u8"),
            "{shown}"
        );
        for leaked in ["192.0.2.1", "SIGNATURE", "/expire/"] {
            assert!(!shown.contains(leaked), "{leaked:?} is in {shown}");
        }
    }

    #[test]
    fn a_video_with_no_hls_is_said_to_have_none() {
        let mut document: Value = serde_json::from_str(VOD).unwrap();
        let formats = document["formats"].as_array_mut().unwrap();
        formats.retain(|format| format["protocol"] != "m3u8_native");
        assert!(!formats.is_empty(), "the DASH formats are still there");
        assert_eq!(
            read_document(&document.to_string()),
            Err(YoutubeError::NoHls)
        );
    }

    #[test]
    fn the_document_is_found_among_other_lines() {
        let printed = format!("something a --print added\n{}\n", one_line(VOD));
        assert!(read_document(&printed).is_ok());
        assert!(matches!(
            read_document("Usage: yt-dlp [OPTIONS] URL\n"),
            Err(YoutubeError::Unexpected(_))
        ));
    }

    /// yt-dlp's messages for the refusals it knows, as its YouTube
    /// extractor words them.
    #[test]
    fn a_refusal_is_said_in_yt_dlp_s_words() {
        for (stderr, why) in [
            (
                "ERROR: [youtube] aqz-KE-bpKQ: Private video. Sign in if you've been granted \
                 access to this video. Use --cookies-from-browser or --cookies for the \
                 authentication.",
                "Private video. Sign in if you've been granted access to this video. Use \
                 --cookies-from-browser or --cookies for the authentication.",
            ),
            // Recorded, for an id nobody uploaded — with the warning a
            // machine without a JavaScript runtime gets in front of it.
            (
                "WARNING: [youtube] No supported JavaScript runtime could be found. Only deno \
                 is enabled by default\n\
                 ERROR: [youtube] xxxxxxxxxxx: This video is unavailable",
                "This video is unavailable",
            ),
            (
                "[youtube] Extracting URL: https://www.youtube.com/watch?v=aqz-KE-bpKQ\n\
                 ERROR: [youtube] aqz-KE-bpKQ: Video unavailable. The uploader has not made \
                 this video available in your country",
                "Video unavailable. The uploader has not made this video available in your \
                 country",
            ),
            (
                "ERROR: [youtube] aqz-KE-bpKQ: Premieres in 3 hours",
                "Premieres in 3 hours",
            ),
            (
                "ERROR: [youtube:tab] @somebody: The channel is not currently live",
                "The channel is not currently live",
            ),
            (
                "ERROR: unable to download https://manifest.googlevideo.com/api/manifest/\
                 hls_variant/expire/1764979200/ip/192.0.2.1/sig/SIGNATURE/file/index.m3u8: \
                 HTTP Error 403: Forbidden",
                "unable to download https://manifest.googlevideo.com/.../index.m3u8: HTTP \
                 Error 403: Forbidden",
            ),
            // An address without its scheme: the host, and nothing of the
            // path, which is where the credentials are.
            (
                "ERROR: no answer from rr1---sn-x.googlevideo.com/videoplayback/expire/\
                 1764979200/ip/192.0.2.1/sig/SIGNATURE",
                "no answer from rr1---sn-x.googlevideo.com/...",
            ),
            (
                "ERROR: got manifest.googlevideo.com/api/ip/192.0.2.1 for http://x",
                "got manifest.googlevideo.com/... for http://x",
            ),
        ] {
            assert_eq!(
                refusal(stderr, "exit status: 1"),
                YoutubeError::Refused(why.into()),
                "{stderr}"
            );
        }
        // The panel's check signed out, as yt-dlp 2026.11.23 says it: the
        // panel's advice reads the start of what is left.
        let YoutubeError::Refused(why) = refusal(SIGNED_OUT_SUBSCRIPTIONS, "exit status: 1") else {
            panic!("not a refusal");
        };
        assert!(why.starts_with("Login details are needed"), "{why}");
        assert!(
            crate::accounts::why_not_signed_in(&YoutubeError::Refused(why))
                .starts_with("not signed in there")
        );
        assert_eq!(
            refusal(
                "Traceback (most recent call last):\n  …\nImportError: x\n",
                "exit status: 1"
            ),
            YoutubeError::Failed("it exited with exit status: 1: ImportError: x".into())
        );
    }

    /// What yt-dlp printed for `-J --flat-playlist -I 1:1 -- :ytsubs` with no
    /// cookies (2026-12-13): the subscriptions extractor names no id.
    const SIGNED_OUT_SUBSCRIPTIONS: &str = "ERROR: [youtube:subscriptions] Login details are needed to download this content. Use --cookies-from-browser or --cookies for the authentication. See  https://github.com/yt-dlp/yt-dlp/wiki/FAQ#how-do-i-pass-cookies-to-yt-dlp  for how to manually pass cookies. Also see  https://github.com/yt-dlp/yt-dlp/wiki/Extractors#exporting-youtube-cookies  for tips on effectively exporting YouTube cookies";

    /// The jar's directory (#507): its own, only its user's, gone when
    /// dropped; and what a killed process left is removed — not what a
    /// running one holds, nor anything else in the runtime directory.
    #[test]
    fn a_scratch_directory_clears_what_the_dead_left() {
        use std::os::unix::fs::PermissionsExt;
        let base = tempfile::tempdir().unwrap();
        // Above any pid Linux hands out (its limit is 2^22).
        let dead = base.path().join(format!("{SCRATCH_PREFIX}999999999-1"));
        let alive = base
            .path()
            .join(format!("{SCRATCH_PREFIX}{}-1", std::process::id()));
        let other = base.path().join("something-else");
        for dir in [&dead, &alive, &other] {
            std::fs::create_dir(dir).unwrap();
            std::fs::write(dir.join("cookies.txt"), "x").unwrap();
        }
        let scratch = Scratch::in_dir(base.path()).unwrap();
        assert!(!dead.exists(), "a dead process's jar is removed");
        assert!(alive.exists() && other.exists());
        let mode = std::fs::metadata(&scratch.0).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o700);
        let made = scratch.0.clone();
        drop(scratch);
        assert!(!made.exists());
    }

    /// A browser's cookie, read through the jar yt-dlp writes (#507): there,
    /// not there, and not there because the keyring would not open — which
    /// is said as that, not as "not signed in".
    #[tokio::test]
    async fn a_browser_cookie_is_read_from_the_jar_yt_dlp_writes() {
        let runtime = tempfile::tempdir().unwrap();
        let resolver =
            Resolver::with_program(&stand_ins().jar_writer).with_runtime_dir(runtime.path());
        let cookie = |browser: &'static str| {
            let resolver = &resolver;
            async move {
                resolver
                    .browser_cookie(browser, "twitch.tv", "auth-token")
                    .await
            }
        };
        assert_eq!(
            cookie("firefox:signedin").await.unwrap().as_deref(),
            Some("sess10n")
        );
        assert_eq!(cookie("firefox:nobody").await.unwrap(), None);
        let locked = cookie("chrome:locked").await.unwrap_err();
        assert!(matches!(locked, YoutubeError::Keyring(_)), "{locked:?}");
        assert!(locked.to_string().contains("secretstorage"), "{locked}");
        // However it answered, no jar is left behind.
        assert_eq!(std::fs::read_dir(runtime.path()).unwrap().count(), 0);
    }

    #[test]
    fn the_program_is_yt_dlp_unless_it_is_set() {
        assert_eq!(program_from(None), "yt-dlp");
        assert_eq!(program_from(Some("".into())), "yt-dlp");
        assert_eq!(
            program_from(Some("/opt/yt-dlp/yt-dlp".into())),
            "/opt/yt-dlp/yt-dlp"
        );
    }

    /// The stand-ins for yt-dlp, and where the recording one writes.
    struct StandIns {
        _dir: tempfile::TempDir,
        /// Checks it was asked the way the real one is; the video id says
        /// what it answers.
        replay: PathBuf,
        /// Writes what it was asked to `log`, and answers as YouTube does
        /// with and without a sign-in (#506).
        recorder: PathBuf,
        log: PathBuf,
        /// Writes a cookie jar as yt-dlp does (#507): the browser named
        /// says what is in it.
        jar_writer: PathBuf,
        /// Writes what it was asked to `list_log`, and answers a list's
        /// flat listing (#510) with the recorded playlist.
        lister: PathBuf,
        list_log: PathBuf,
        /// Writes what it was asked to `bot_log`, and takes a guest for a bot:
        /// `botcheck000` unless asked over IPv4, `botcheck444` whatever.
        bots: PathBuf,
        bot_log: PathBuf,
    }

    /// The stand-ins, written once and together, before any test runs
    /// one — a script still open for writing while another thread forks
    /// cannot be executed (`ETXTBSY`), so no test writes one of its own.
    fn stand_ins() -> &'static StandIns {
        static SCRIPTS: OnceLock<StandIns> = OnceLock::new();
        SCRIPTS.get_or_init(|| {
            use std::os::unix::fs::PermissionsExt;
            let dir = tempfile::tempdir().unwrap();
            let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/youtube");
            let log = dir.path().join("argv");
            let vod = fixtures.join("vod.json");
            let recorder = dir.path().join("yt-dlp-recorder");
            std::fs::write(
                &recorder,
                format!(
                    r#"#!/bin/sh
printf '%s\n' "$@" >> '{log}'
echo --- >> '{log}'
case "$1" in --cookies*) signed=yes ;; *) signed=no ;; esac
for last; do :; done
case "$signed $last" in
    "no "*agecheck000)
        echo "ERROR: [youtube] agecheck000: Sign in to confirm your age. This video may be inappropriate for some users. Use --cookies-from-browser or --cookies for the authentication." >&2
        exit 1 ;;
    "yes "*noruntime00)
        echo "WARNING: [youtube] noruntime00: n challenge solving failed: Some formats may be missing. Ensure you have a supported JavaScript runtime and challenge solver script distribution installed." >&2
        echo "ERROR: [youtube] noruntime00: Requested format is not available. Use --list-formats for a list of available formats" >&2
        exit 1 ;;
    "yes "*keyring0000)
        echo "Extracting cookies from chrome" >&2
        echo "ERROR: secretstorage not available as the \`secretstorage\` module is not installed. Please install by running \`python3 -m pip install secretstorage\`" >&2
        echo "WARNING: cannot decrypt v11 cookies: no key found" >&2
        echo "Extracted 12 cookies from chrome (12 could not be decrypted)" >&2
        echo "ERROR: [youtube] keyring0000: Sign in to confirm your age. This video may be inappropriate for some users. Use --cookies-from-browser or --cookies for the authentication." >&2
        exit 1 ;;
    "no "*keyring0000)
        echo "ERROR: [youtube] keyring0000: Sign in to confirm your age. This video may be inappropriate for some users. Use --cookies-from-browser or --cookies for the authentication." >&2
        exit 1 ;;
    *membersonly)
        echo "WARNING: [youtube] No supported JavaScript runtime could be found. Only deno is enabled by default" >&2
        echo "ERROR: [youtube] membersonly: Join this channel to get access to members-only content like this video, and other exclusive perks." >&2
        exit 1 ;;
    "yes "*partialkey0)
        echo "WARNING: cannot decrypt v11 cookies: no key found" >&2
        echo "Extracted 40 cookies from chrome (3 could not be decrypted)" >&2
        echo "ERROR: [youtube] partialkey0: Video unavailable. The uploader has not made this video available in your country" >&2
        exit 1 ;;
    "no "*partialkey0)
        echo "ERROR: [youtube] partialkey0: Sign in to confirm your age. This video may be inappropriate for some users. Use --cookies-from-browser or --cookies for the authentication." >&2
        exit 1 ;;
    "no "*noruntime00)
        echo "ERROR: [youtube] noruntime00: Sign in to confirm you’re not a bot. Use --cookies-from-browser or --cookies for the authentication." >&2
        exit 1 ;;
    "no "*private0000)
        echo "ERROR: [youtube] private0000: Video unavailable. This video has been removed by the uploader" >&2
        exit 1 ;;
esac
tr -d '\n' < '{vod}'; echo
"#,
                    log = log.display(),
                    vod = vod.display()
                ),
            )
            .unwrap();
            std::fs::set_permissions(&recorder, std::fs::Permissions::from_mode(0o755)).unwrap();
            let script = dir.path().join("yt-dlp");
            std::fs::write(
                &script,
                format!(
                    r#"#!/bin/sh
[ "$1 $2 $3" = "-J --no-playlist --" ] \
    || {{ echo "ERROR: asked as: $*" >&2; exit 2; }}
echo "WARNING: [youtube] No supported JavaScript runtime could be found" >&2
case "$4" in
    https://www.youtube.com/watch?v=aqz-KE-bpKQ) tr -d '\n' < "{fixtures}/vod.json"; echo ;;
    https://www.youtube.com/@LofiGirl/live) tr -d '\n' < "{fixtures}/live.json"; echo ;;
    https://www.youtube.com/watch?v=justended00) tr -d '\n' < "{fixtures}/post_live.json"; echo ;;
    *private0000) echo "[youtube] Extracting URL: $4" >&2
        echo "ERROR: [youtube] private0000: Private video. Sign in if you've been granted access to this video" >&2
        exit 1 ;;
    *sleeping000) exec sleep 30 ;;
    *) echo "ERROR: [youtube] not recorded: $4" >&2; exit 1 ;;
esac
"#,
                    fixtures = fixtures.display()
                ),
            )
            .unwrap();
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
            let jar_writer = dir.path().join("yt-dlp-jar");
            std::fs::write(
                &jar_writer,
                r#"#!/bin/sh
[ "$1 $2 $3 $5 $7 $8" = "--ignore-config --simulate --cookies-from-browser --cookies -- file:///dev/null" ] \
    || { echo "ERROR: asked as: $*" >&2; exit 2; }
printf '# Netscape HTTP Cookie File\n' > "$6"
case "$4" in
    *signedin) printf '.twitch.tv\tTRUE\t/\tTRUE\t0\tauth-token\tsess10n\n' >> "$6" ;;
    *locked)
        echo "ERROR: secretstorage not available as the \`secretstorage\` module is not installed. Please install by running \`python3 -m pip install secretstorage\`" >&2
        echo "WARNING: cannot decrypt v11 cookies: no key found" >&2 ;;
esac
echo "ERROR: [generic] file:///dev/null: Unsupported URL" >&2
exit 1
"#,
            )
            .unwrap();
            std::fs::set_permissions(&jar_writer, std::fs::Permissions::from_mode(0o755))
                .unwrap();
            let list_log = dir.path().join("list-argv");
            let lister = dir.path().join("yt-dlp-lister");
            std::fs::write(
                &lister,
                format!(
                    r#"#!/bin/sh
printf '%s\n' "$@" >> '{log}'
echo --- >> '{log}'
case "$1" in --cookies*) signed=yes ;; *) signed=no ;; esac
for last; do :; done
case "$signed $last" in
    "no :yt"*)
        echo "ERROR: [youtube:tab] ytsubs: Login details are needed to download this content. Use --cookies-from-browser or --cookies for the authentication." >&2
        exit 1 ;;
esac
tr -d '\n' < '{playlist}'; echo
"#,
                    log = list_log.display(),
                    playlist = fixtures.join("playlist.json").display()
                ),
            )
            .unwrap();
            std::fs::set_permissions(&lister, std::fs::Permissions::from_mode(0o755)).unwrap();
            let bot_log = dir.path().join("bot-argv");
            let bots = dir.path().join("yt-dlp-bots");
            std::fs::write(
                &bots,
                format!(
                    r#"#!/bin/sh
printf '%s\n' "$@" >> '{log}'
echo --- >> '{log}'
case " $* " in
    *" --cookies "*) ;;
    *" --force-ipv4 "*botcheck000" ") ;;
    *)
        echo "ERROR: [youtube] botcheck000: Sign in to confirm you’re not a bot. This helps protect our community. Use --cookies-from-browser or --cookies for the authentication." >&2
        exit 1 ;;
esac
tr -d '\n' < '{vod}'; echo
"#,
                    log = bot_log.display(),
                    vod = vod.display()
                ),
            )
            .unwrap();
            std::fs::set_permissions(&bots, std::fs::Permissions::from_mode(0o755)).unwrap();
            StandIns {
                _dir: dir,
                replay: script,
                recorder,
                log,
                jar_writer,
                lister,
                list_log,
                bots,
                bot_log,
            }
        })
    }

    fn stand_in() -> &'static Path {
        &stand_ins().replay
    }

    #[tokio::test]
    async fn yt_dlp_is_asked_and_its_answer_read() {
        let resolver = Resolver::with_program(stand_in());
        let resolved = resolver
            .resolve(&Target::Video("aqz-KE-bpKQ".into()))
            .await
            .unwrap();
        assert!(!resolved.live);
        assert!(resolved.playlist_url.ends_with("/index.m3u8"));
        let resolved = resolver
            .resolve(&Target::Live("LofiGirl".into()))
            .await
            .unwrap();
        assert!(resolved.live);
        assert!(
            !resolved.plays_from_start(),
            "a broadcast is joined at its edge"
        );
    }

    /// A broadcast that has just ended is neither: not live, and not yet a
    /// video whose playlist ends. It plays from its start (#412).
    #[tokio::test]
    async fn a_broadcast_that_just_ended_plays_from_its_start() {
        let resolved = Resolver::with_program(stand_in())
            .resolve(&Target::Video("justended00".into()))
            .await
            .unwrap();
        assert!(!resolved.live);
        assert!(resolved.ended);
        assert!(resolved.plays_from_start());
        assert_eq!(resolved.kind(), "a broadcast that has just ended");
    }

    #[tokio::test]
    async fn yt_dlp_s_refusal_reaches_the_viewer() {
        let error = Resolver::with_program(stand_in())
            .resolve(&Target::Video("private0000".into()))
            .await
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "YouTube: Private video. Sign in if you've been granted access to this video"
        );
    }

    #[tokio::test]
    async fn a_missing_yt_dlp_says_how_to_get_one() {
        let error = Resolver::with_program("/nonexistent/yt-dlp")
            .resolve(&Target::Video("aqz-KE-bpKQ".into()))
            .await
            .unwrap_err();
        assert_eq!(error, YoutubeError::Missing("/nonexistent/yt-dlp".into()));
        let said = error.to_string();
        assert!(
            said.contains("install yt-dlp") && said.contains(PROGRAM_VAR),
            "{said}"
        );
    }

    #[tokio::test]
    async fn a_yt_dlp_that_does_not_answer_is_given_up_on() {
        let started = std::time::Instant::now();
        let error = Resolver::with_program(stand_in())
            .with_timeout(Duration::from_millis(300))
            .resolve(&Target::Video("sleeping000".into()))
            .await
            .unwrap_err();
        assert_eq!(error, YoutubeError::TimedOut(Duration::from_millis(300)));
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[tokio::test]
    async fn a_refresher_resolves_again() {
        let refresh =
            Resolver::with_program(stand_in()).refresher(Target::Video("aqz-KE-bpKQ".into()));
        let url = refresh().await.unwrap();
        assert!(url.starts_with("https://manifest.googlevideo.com/"));
    }

    /// The sign-in (#506) is brought when YouTube asks for it: a video
    /// anyone may watch is asked for as nobody, one behind an age check
    /// again as the viewer; the refresher does the same, the check is
    /// always the viewer's, and with no sign-in yt-dlp is never given one.
    /// Signed in on a machine with no JavaScript runtime, the failure says
    /// so.
    #[tokio::test]
    async fn a_sign_in_is_brought_when_youtube_asks_for_it() {
        let StandIns { recorder, log, .. } = stand_ins();
        let script = recorder;
        let runs = || -> Vec<Vec<String>> {
            let text = std::fs::read_to_string(log).unwrap_or_default();
            std::fs::remove_file(log).ok();
            text.split("---\n")
                .filter(|run| !run.is_empty())
                .map(|run| run.lines().map(str::to_string).collect())
                .collect()
        };
        let watch = |id: &str| format!("https://www.youtube.com/watch?v={id}");
        let asked = |sign_in: &[&str], id: &str| -> Vec<String> {
            let url = watch(id);
            [sign_in, &["-J", "--no-playlist", "--", url.as_str()]]
                .concat()
                .into_iter()
                .map(str::to_string)
                .collect()
        };
        let signed = [
            "--cookies-from-browser",
            "firefox:/home/me/.config/mozilla/firefox",
        ];
        let firefox = SignIn::browser(signed[1]).unwrap();
        let resolver = Resolver::with_program(script).with_sign_in(Some(firefox));

        // Anyone may watch it: asked once, as nobody.
        resolver
            .resolve(&Target::Video("aqz-KE-bpKQ".into()))
            .await
            .unwrap();
        assert_eq!(runs(), [asked(&[], "aqz-KE-bpKQ")]);

        // Behind an age check: asked again, as the viewer — by the
        // refresher too.
        let gated = Target::Video("agecheck000".into());
        resolver.resolve(&gated).await.unwrap();
        resolver.refresher(gated.clone())().await.unwrap();
        let twice = [asked(&[], "agecheck000"), asked(&signed, "agecheck000")];
        assert_eq!(runs(), [&twice[..], &twice[..]].concat());

        // A refusal signing in does not answer is not asked again.
        let gone = resolver.resolve(&Target::Video("private0000".into())).await;
        assert!(matches!(gone, Err(YoutubeError::Refused(_))), "{gone:?}");
        assert_eq!(runs(), [asked(&[], "private0000")]);

        // Signed in with no JavaScript runtime: said in words.
        let error = resolver
            .resolve(&Target::Video("noruntime00".into()))
            .await
            .unwrap_err();
        assert!(matches!(error, YoutubeError::NeedsRuntime(_)), "{error:?}");
        assert!(error.to_string().contains("Install deno"), "{error}");
        assert!(
            error
                .to_string()
                .contains("Requested format is not available")
        );
        runs();

        // A browser whose keyring yt-dlp cannot open: the keyring, in its
        // words, not the age check the request then failed.
        let error = resolver
            .resolve(&Target::Video("keyring0000".into()))
            .await
            .unwrap_err();
        assert!(matches!(error, YoutubeError::Keyring(_)), "{error:?}");
        assert!(error.to_string().contains("secretstorage"), "{error}");
        assert!(
            error.to_string().contains("export a cookies.txt"),
            "{error}"
        );
        runs();

        // Signed in and still refused, on a machine with no runtime: the
        // refusal, not advice to install one.
        let error = resolver
            .resolve(&Target::Video("membersonly".into()))
            .await
            .unwrap_err();
        assert!(
            matches!(&error, YoutubeError::Refused(why) if why.starts_with("Join this channel")),
            "{error:?}"
        );
        runs();

        // A few cookies it could not decrypt, and a refusal that is not about
        // signing in: the refusal, not the keyring.
        let error = resolver
            .resolve(&Target::Video("partialkey0".into()))
            .await
            .unwrap_err();
        assert!(
            matches!(&error, YoutubeError::Refused(why) if why.contains("your country")),
            "{error:?}"
        );
        runs();

        // The check is always the viewer's.
        resolver.check_sign_in().await.unwrap();
        assert_eq!(
            runs(),
            [[
                &signed[..],
                &["-J", "--flat-playlist", "-I", "1:1", "--", ":ytsubs"]
            ]
            .concat()]
        );

        // A cookies file is passed as a file; and no sign-in, no cookies.
        let file = SignIn::cookies("/home/me/cookies.txt".into()).unwrap();
        Resolver::with_program(script)
            .with_sign_in(Some(file))
            .resolve(&gated)
            .await
            .unwrap();
        assert_eq!(
            runs(),
            [
                asked(&[], "agecheck000"),
                asked(&["--cookies", "/home/me/cookies.txt"], "agecheck000")
            ]
        );
        let alone = Resolver::with_program(script).resolve(&gated).await;
        assert!(matches!(alone, Err(YoutubeError::Refused(_))), "{alone:?}");
        assert_eq!(runs(), [asked(&[], "agecheck000")]);
    }

    /// A guest YouTube takes for a bot is asked for again over IPv4, and
    /// only then as the viewer; a resolver whose family is settled — the
    /// refresher of a stream already being fetched — stays on it.
    #[tokio::test]
    async fn a_bot_check_is_put_again_over_ipv4() {
        let StandIns { bots, bot_log, .. } = stand_ins();
        let runs = || -> Vec<String> {
            let text = std::fs::read_to_string(bot_log).unwrap_or_default();
            std::fs::remove_file(bot_log).ok();
            text.split("---\n")
                .filter(|run| !run.is_empty())
                .map(|run| run.lines().collect::<Vec<_>>().join(" "))
                .collect()
        };
        let asked = |options: &str, id: &str| {
            format!("{options}-J --no-playlist -- https://www.youtube.com/watch?v={id}")
        };
        let signed = "--cookies /home/me/cookies.txt ";
        let file = SignIn::cookies("/home/me/cookies.txt".into()).unwrap();
        let guest = Resolver::with_program(bots);
        let viewer = guest.clone().with_sign_in(Some(file));

        // Answered over IPv4: the sign-in is not brought.
        let over_v4 = Target::Video("botcheck000".into());
        viewer.resolve(&over_v4).await.unwrap();
        assert_eq!(
            runs(),
            [
                asked("", "botcheck000"),
                asked("--force-ipv4 ", "botcheck000")
            ]
        );

        // Refused there too: the sign-in, over whichever family answers.
        let refused = Target::Video("botcheck444".into());
        viewer.resolve(&refused).await.unwrap();
        assert_eq!(
            runs(),
            [
                asked("", "botcheck444"),
                asked("--force-ipv4 ", "botcheck444"),
                asked(signed, "botcheck444")
            ]
        );
        let alone = guest.resolve(&refused).await;
        assert!(
            matches!(&alone, Err(YoutubeError::Refused(why)) if takes_for_a_bot(why)),
            "{alone:?}"
        );
        runs();

        // Settled: nothing is asked over the other family.
        let settled = viewer.over(IpFamily::V6);
        settled.refresher(over_v4)().await.unwrap();
        assert_eq!(
            runs(),
            [
                asked("--force-ipv6 ", "botcheck000"),
                asked(&format!("{signed}--force-ipv6 "), "botcheck000")
            ]
        );
    }

    #[test]
    fn a_playlist_says_which_ip_family_it_is_for() {
        let of = |ip: &str| {
            family_of(&format!(
                "https://manifest.googlevideo.com/api/manifest/hls_variant/expire/1/ip/{ip}/file/index.m3u8"
            ))
        };
        assert_eq!(of("192.0.2.1"), Some(IpFamily::V4));
        assert_eq!(of("2001%3Adb8%3A%3A1"), Some(IpFamily::V6));
        assert_eq!(of("2001:db8::1"), Some(IpFamily::V6));
        assert_eq!(of("0.0.0"), None);
        assert_eq!(family_of("https://example.com/live/index.m3u8"), None);
        assert_eq!(family_of("https://example.com/a?x=/ip/192.0.2.1/"), None);
        let recorded = read_document(&one_line(VOD)).unwrap();
        assert_eq!(family_of(&recorded.playlist_url), Some(IpFamily::V4));
    }

    #[test]
    fn a_refusal_that_signing_in_answers_is_told_apart() {
        for why in [
            "Sign in to confirm your age. This video may be inappropriate for some users.",
            "Sign in to confirm you’re not a bot. Use --cookies-from-browser or --cookies",
            "Private video. Sign in if you've been granted access to this video",
            "Join this channel to get access to members-only content like this video",
            "Login details are needed to download this content",
        ] {
            assert!(asks_to_sign_in(why), "{why}");
        }
        for why in [
            "Video unavailable. This video has been removed by the uploader",
            "This live event will begin in 3 hours.",
            "Requested format is not available",
        ] {
            assert!(!asks_to_sign_in(why), "{why}");
        }
    }
}
