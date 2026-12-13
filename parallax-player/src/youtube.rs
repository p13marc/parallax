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

use std::ffi::{OsStr, OsString};
use std::fmt;
use std::process::Stdio;
use std::time::{Duration, SystemTime};

use parallax::clock::ClockTime;
use parallax::elements::demux::Chapter;
use parallax::elements::redact_url;
use parallax::elements::streaming::UrlRefresher;
use percent_encoding::percent_decode_str;
use serde_json::Value;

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
        let mut parts = path.split('/').filter(|part| !part.is_empty());

        if matches!(host.as_str(), "youtu.be" | "www.youtu.be") {
            return match (parts.next(), parts.next()) {
                (Some(id), None) => video(id),
                _ => None,
            };
        }
        if !matches!(
            host.as_str(),
            "youtube.com"
                | "www.youtube.com"
                | "m.youtube.com"
                | "music.youtube.com"
                | "www.youtube-nocookie.com"
        ) {
            return None;
        }
        match (parts.next()?, parts.next(), parts.next()) {
            ("watch", None, None) => {
                query
                    .split('&')
                    .find_map(|pair| match pair.split_once('=')? {
                        ("v", id) => video(id),
                        _ => None,
                    })
            }
            ("live" | "shorts" | "embed" | "v", Some(id), None) => video(id),
            (handle, Some("live"), None) => handle.strip_prefix('@').and_then(live),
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

    /// The address yt-dlp is given.
    fn url(&self) -> String {
        format!("https://www.{}", self.address())
    }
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
    /// yt-dlp answered in a shape this was not written against.
    Unexpected(String),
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
        }
    }

    /// Bound how long yt-dlp may take: the tests' own.
    #[cfg(test)]
    fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Ask yt-dlp for `target`'s playlist.
    pub async fn resolve(&self, target: &Target) -> Result<Resolved, YoutubeError> {
        let child = tokio::process::Command::new(&self.program)
            .args(["-J", "--no-playlist", "--"])
            .arg(target.url())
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
            return Err(refusal(&stderr, &output.status.to_string()));
        }
        read_document(&String::from_utf8_lossy(&output.stdout))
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

/// The program to run: `value` when set and not empty, else `yt-dlp`.
fn program_from(value: Option<OsString>) -> OsString {
    value
        .filter(|program| !program.is_empty())
        .unwrap_or_else(|| OsStr::new("yt-dlp").to_owned())
}

/// What yt-dlp printed, read.
fn read_document(stdout: &str) -> Result<Resolved, YoutubeError> {
    // One line of JSON. A `--print` in the user's configuration could put
    // more beside it; the document is the line that is an object.
    let line = stdout
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| line.starts_with('{'))
        .ok_or_else(|| YoutubeError::Unexpected("no JSON document".into()))?;
    let document: Value = serde_json::from_str(line)
        .map_err(|e| YoutubeError::Unexpected(format!("not JSON: {e}")))?;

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
        language: text("language")
            .map(str::trim)
            .filter(|language| !language.is_empty())
            .map(str::to_string),
        playlist_url,
    })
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
    use std::sync::OnceLock;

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
        assert_eq!(
            refusal(
                "Traceback (most recent call last):\n  …\nImportError: x\n",
                "exit status: 1"
            ),
            YoutubeError::Failed("it exited with exit status: 1: ImportError: x".into())
        );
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

    /// A stand-in for yt-dlp: it checks it was asked the way the real one
    /// is, and the video id says what it answers. Written once, before any
    /// test runs it — a script still open for writing while another thread
    /// forks cannot be executed (`ETXTBSY`).
    fn stand_in() -> &'static Path {
        static SCRIPT: OnceLock<(tempfile::TempDir, PathBuf)> = OnceLock::new();
        let (_, script) = SCRIPT.get_or_init(|| {
            use std::os::unix::fs::PermissionsExt;
            let dir = tempfile::tempdir().unwrap();
            let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/youtube");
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
            (dir, script)
        });
        script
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
}
