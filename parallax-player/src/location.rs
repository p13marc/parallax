//! What can be opened: a file, or an address (#350).
//!
//! Everything in the player used to be a `PathBuf`, because everything it
//! could open was a file. A URL is not a path, and treating it as one goes
//! wrong quietly: `canonicalize` makes `https://twitch.tv/x` a file under
//! the working directory, `exists()` says it is gone, `file_name()` calls
//! it `x`. So the two are different values from the moment the text
//! arrives, and each place that cares says which it wants.

use std::fmt;
use std::path::{Path, PathBuf};

use crate::{twitch, youtube};

/// Whether `text` is a network address: it starts with `http://` or
/// `https://`, in any case. One test, used wherever text is sorted into
/// addresses and files — so that what one place writes as an address
/// another does not read back as a file.
pub fn is_address(text: &str) -> bool {
    let scheme = |s: &str| {
        text.get(..s.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(s))
    };
    scheme("http://") || scheme("https://")
}

/// The scheme of a URI that is neither a file nor an address this player
/// fetches: `smb`, `sftp`, `mtp`, `rtsp`.
///
/// A launcher that passes addresses (`%U`) passes *every* location that
/// way, and a film on a network share opened from a file manager is one of
/// these. Read as a path it would be a file called `smb://nas/films/a.mkv`
/// that does not exist.
pub fn foreign_scheme(text: &str) -> Option<&str> {
    let (scheme, _) = text.split_once("://")?;
    let well_formed = scheme.starts_with(|c: char| c.is_ascii_alphabetic())
        && scheme
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'));
    (well_formed && !is_address(text) && !scheme.eq_ignore_ascii_case("file")).then_some(scheme)
}

/// `path` made absolute against this process's working directory, links and
/// `..` left as they are. As it is when there is no such directory.
pub fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Where the desktop has mounted `uri`, if it has.
///
/// GVfs gives every location it mounts a path under its FUSE directory, and
/// `gio info` is what knows the mapping — it is not derivable (the directory
/// is named after the mount's parameters, not the address). This is the
/// translation a launcher does itself for an application that declares
/// `%F`. No `gio`, no such mount, or a sandbox that cannot see it: `None`,
/// and the address is refused in words when it is opened.
fn mounted_path(uri: &str) -> Option<PathBuf> {
    let output = std::process::Command::new("gio")
        .arg("info")
        .arg(uri)
        // The label this reads is translated.
        .env("LC_ALL", "C")
        .stdin(std::process::Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    local_path_in(&String::from_utf8_lossy(&output.stdout))
}

/// The `local path:` line of what `gio info` printed.
fn local_path_in(info: &str) -> Option<PathBuf> {
    info.lines()
        .find_map(|line| line.strip_prefix("local path: "))
        .map(PathBuf::from)
}

/// A file on disk, or an address on the network.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Location {
    /// A local file.
    File(PathBuf),
    /// A network address, as the user gave it — a `twitch.tv` page, not the
    /// playlist it resolves to. That is what is shown and what is
    /// remembered: the resolved address carries a token that expires.
    Url(String),
}

impl Location {
    /// Read what a person typed, pasted or dropped.
    ///
    /// `http(s)://…` is an address. So is a bare `twitch.tv/somebody` or
    /// `youtu.be/…`, the way people write them — unless a file by that
    /// name is really there, because a path the shell completed is a path.
    pub fn parse(text: &str) -> Self {
        let text = text.trim();
        let lower = text.to_ascii_lowercase();
        if is_address(text) {
            return Self::Url(text.to_string());
        }
        // A launcher that passes addresses (`%U`) passes files as addresses
        // too: `file:///home/me/a%20film.mkv` is a path.
        if lower.starts_with("file://")
            && let Some(path) = crate::dialog::path_of(text)
        {
            return Self::File(path);
        }
        if foreign_scheme(text).is_some()
            && !Path::new(text).exists()
            && let Some(location) = Self::of_uri(text)
        {
            return location;
        }
        if (twitch::Target::parse(text).is_some()
            || youtube::Target::parse(text).is_some()
            || youtube::List::parse(text).is_some())
            && !Path::new(text).exists()
        {
            return Self::Url(format!("https://{text}"));
        }
        Self::File(PathBuf::from(text))
    }

    /// Read a URI as a launcher, a drop or another launch hands it over.
    /// `None` for what is not a location at all.
    pub fn of_uri(uri: &str) -> Option<Self> {
        if is_address(uri) {
            return Some(Self::Url(uri.to_string()));
        }
        if foreign_scheme(uri).is_some() {
            // Mounted: it is a file. Not: keep it as it came, so that
            // opening it can say what it is and why not — dropping it here
            // would be a click that does nothing.
            return Some(match mounted_path(uri) {
                Some(path) => Self::File(path),
                None => Self::Url(uri.to_string()),
            });
        }
        crate::dialog::path_of(uri).map(Self::File)
    }

    /// This, by a path that names it from any working directory. An address
    /// already does.
    pub fn absolute(self) -> Self {
        match self {
            Self::File(path) => Self::File(absolute(&path)),
            address => address,
        }
    }

    /// The file, if it is one.
    pub fn path(&self) -> Option<&Path> {
        match self {
            Self::File(path) => Some(path),
            Self::Url(_) => None,
        }
    }

    /// A short name for a title bar or a list: the file's name, or the
    /// address as `redact_url` shows it, without its scheme — host and file
    /// name, because this is what goes in the title, the notices and the
    /// log, and a query, a `user:password@` or a path can each carry a
    /// credential. A Twitch or YouTube page is its own address, shortened.
    pub fn label(&self) -> String {
        match self {
            Self::File(path) => path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string()),
            Self::Url(url) => {
                if let Some(target) = twitch::Target::parse(url) {
                    return target.address();
                }
                if let Some(target) = youtube::Target::parse(url) {
                    return target.address();
                }
                let shown = parallax::elements::redact_url(url);
                let rest = shown.split_once("://").map_or(&*shown, |(_, rest)| rest);
                rest.trim_end_matches('/').to_string()
            }
        }
    }

    /// Whether `other` is this one again (#505): a Twitch or YouTube page
    /// by what it names — `youtu.be/X`, `watch?v=X&t=30` and `shorts/X` are
    /// one video — and anything else as it is written.
    pub fn same_as(&self, other: &Self) -> bool {
        match (self.service(), other.service()) {
            (Some(this), Some(that)) => this == that,
            (None, None) => self == other,
            _ => false,
        }
    }

    /// What a service's page names, as one string per stream.
    fn service(&self) -> Option<String> {
        let Self::Url(url) = self else {
            return None;
        };
        if let Some(target) = twitch::Target::parse(url) {
            return Some(match target {
                twitch::Target::Channel(login) => format!("twitch:{login}"),
                twitch::Target::Video(id) => format!("twitch-video:{id}"),
                twitch::Target::Clip(slug) => format!("twitch-clip:{slug}"),
            });
        }
        youtube::Target::parse(url).map(|target| match target {
            youtube::Target::Video(id) => format!("youtube:{id}"),
            youtube::Target::Live(handle) => format!("youtube-live:{handle}"),
        })
    }

    /// Whether this is a service's page for a recording — a YouTube video,
    /// a Twitch video — which is somewhere to come back to (#505). A
    /// channel or a broadcast's page is a live stream, and a playlist's own
    /// address expires with its token.
    pub fn is_a_recording(&self) -> bool {
        let Self::Url(url) = self else {
            return false;
        };
        matches!(twitch::Target::parse(url), Some(twitch::Target::Video(_)))
            || matches!(youtube::Target::parse(url), Some(youtube::Target::Video(_)))
    }

    /// Where a recording's address says to start (#505): YouTube's and
    /// Twitch's `t=` (`90`, `90s`, `1m30s`, `1h02m03s`) or YouTube's
    /// `start=`, in the query or after `#`. It outranks where the
    /// recording was left. `None` for anything else, and for zero.
    pub fn start_at(&self) -> Option<parallax::clock::ClockTime> {
        let Self::Url(address) = self else {
            return None;
        };
        if !self.is_a_recording() {
            return None;
        }
        let (_, query, fragment) = split_address(address);
        [query, fragment]
            .into_iter()
            .flatten()
            .flat_map(|part| part.split('&'))
            .find_map(|pair| match pair.split_once('=')? {
                (key, value) if is_start(key) => seconds_in(value),
                _ => None,
            })
            // Past half of what a `ClockTime` holds, the nanoseconds would
            // saturate into `ClockTime::NONE`; no recording is that long.
            .filter(|seconds| (1..=MAX_START_SECONDS).contains(seconds))
            .map(parallax::clock::ClockTime::from_secs)
    }

    /// This location without the start its address names: what is kept in
    /// the recents, where a start would outrank the saved position on every
    /// later open (#505). A `t=` is an instruction for one open, not part
    /// of what the video is.
    pub fn without_start(&self) -> Self {
        let Self::Url(address) = self else {
            return self.clone();
        };
        if !self.is_a_recording() {
            return self.clone();
        }
        let keep = |part: &str| {
            part.split('&')
                .filter(|pair| !is_start(pair.split_once('=').map_or(*pair, |(key, _)| key)))
                .collect::<Vec<_>>()
                .join("&")
        };
        let (base, query, fragment) = split_address(address);
        let mut out = base.to_string();
        for (mark, part) in [('?', query), ('#', fragment)] {
            if let Some(part) = part.map(keep).filter(|part| !part.is_empty()) {
                out.push(mark);
                out.push_str(&part);
            }
        }
        Self::Url(out)
    }
}

/// The latest start an address may name, in seconds: half of a
/// `ClockTime`'s nanoseconds (`u64::MAX` ns, some 584 years, is
/// `ClockTime::NONE`).
const MAX_START_SECONDS: u64 = u64::MAX / 2 / 1_000_000_000;

/// The keys a start is written under: YouTube's and Twitch's `t`, and
/// YouTube's `start`.
fn is_start(key: &str) -> bool {
    matches!(key, "t" | "start")
}

/// An address cut at its `?` and its `#`: what comes before, the query and
/// the fragment.
fn split_address(address: &str) -> (&str, Option<&str>, Option<&str>) {
    let (rest, fragment) = match address.split_once('#') {
        Some((rest, fragment)) => (rest, Some(fragment)),
        None => (address, None),
    };
    match rest.split_once('?') {
        Some((base, query)) => (base, Some(query), fragment),
        None => (rest, None, fragment),
    }
}

/// `90`, or `1h02m03s` and any part of it, in seconds; `None` for anything
/// else.
fn seconds_in(value: &str) -> Option<u64> {
    if !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()) {
        return value.parse().ok();
    }
    let (mut total, mut digits, mut any) = (0u64, String::new(), false);
    for c in value.chars() {
        let unit = match c {
            '0'..='9' => {
                digits.push(c);
                continue;
            }
            'h' => 3600,
            'm' => 60,
            's' => 1,
            _ => return None,
        };
        let n: u64 = digits.parse().ok()?;
        total = total.checked_add(n.checked_mul(unit)?)?;
        digits.clear();
        any = true;
    }
    (any && digits.is_empty()).then_some(total)
}

impl From<PathBuf> for Location {
    fn from(path: PathBuf) -> Self {
        Self::File(path)
    }
}

/// For tests, which name files by string all over: a path, never parsed.
#[cfg(test)]
impl From<&str> for Location {
    fn from(path: &str) -> Self {
        Self::File(PathBuf::from(path))
    }
}

impl From<&Path> for Location {
    fn from(path: &Path) -> Self {
        Self::File(path.to_path_buf())
    }
}

impl fmt::Display for Location {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::File(path) => write!(f, "{}", path.display()),
            Self::Url(url) => f.write_str(url),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is shown and logged does not carry a password.
    #[test]
    fn a_label_leaves_the_credentials_out() {
        let label = |text: &str| Location::Url(text.to_string()).label();
        assert_eq!(
            label("https://user:secret@example.com/live/a.m3u8?token=t#x"),
            "example.com/.../a.m3u8"
        );
        assert_eq!(label("https://user@example.com/"), "example.com");
        assert_eq!(label("https://user:p@ss@example.com"), "example.com");
        // An `@` further along is part of the path, not a credential.
        assert_eq!(
            label("https://example.com/@somebody.m3u8"),
            "example.com/@somebody.m3u8"
        );
        assert_eq!(label("https://example.com/a/"), "example.com/...");
    }

    /// A launcher that passes addresses passes network shares as addresses
    /// too. Those are files where the desktop has them mounted, and where
    /// it has not they stay what they are — never a path that cannot exist.
    #[test]
    fn a_share_is_not_read_as_a_path() {
        assert_eq!(foreign_scheme("smb://nas/films/a.mkv"), Some("smb"));
        assert_eq!(foreign_scheme("SFTP://host/a.mkv"), Some("SFTP"));
        assert_eq!(foreign_scheme("dav+sd://host/a.mkv"), Some("dav+sd"));
        // Not these: an address, a file, a path, and what is not a scheme.
        assert_eq!(foreign_scheme("https://example.com/a.m3u8"), None);
        assert_eq!(foreign_scheme("FILE:///home/me/a.mkv"), None);
        assert_eq!(foreign_scheme("/home/me/a.mkv"), None);
        assert_eq!(foreign_scheme("a film: part 2.mkv"), None);
        assert_eq!(foreign_scheme("1://x"), None);

        // What `gio info` prints for a mounted share.
        let info = "display name: a.mkv\n\
                    name: a.mkv\n\
                    type: regular\n\
                    size:  734003200\n\
                    uri: smb://nas/films/a.mkv\n\
                    local path: /run/user/1000/gvfs/smb-share:server=nas,share=films/a.mkv\n\
                    unix mount: gvfsd-fuse /run/user/1000/gvfs fuse.gvfsd-fuse rw\n";
        assert_eq!(
            local_path_in(info),
            Some(PathBuf::from(
                "/run/user/1000/gvfs/smb-share:server=nas,share=films/a.mkv"
            ))
        );
        assert_eq!(local_path_in("uri: smb://nas/films/a.mkv\n"), None);

        // Nothing mounts this, here or anywhere: it is kept as it came.
        let share = "smb://no-such-host.invalid/films/a.mkv";
        assert_eq!(Location::parse(share), Location::Url(share.to_string()));
        assert_eq!(
            Location::of_uri(share),
            Some(Location::Url(share.to_string()))
        );
        assert_eq!(Location::of_uri("not a uri"), None);
    }

    #[test]
    fn text_is_read_as_what_it_is() {
        let url = |text: &str| Location::Url(text.to_string());
        assert_eq!(
            Location::parse("https://example.com/live/playlist.m3u8"),
            url("https://example.com/live/playlist.m3u8")
        );
        assert_eq!(
            Location::parse("  HTTP://example.com/a.m3u8 "),
            url("HTTP://example.com/a.m3u8")
        );
        // The way a channel is written on a napkin.
        assert_eq!(
            Location::parse("twitch.tv/somebody"),
            url("https://twitch.tv/somebody")
        );
        assert_eq!(
            Location::parse("www.twitch.tv/videos/123"),
            url("https://www.twitch.tv/videos/123")
        );
        assert_eq!(
            Location::parse("youtu.be/aqz-KE-bpKQ"),
            url("https://youtu.be/aqz-KE-bpKQ")
        );
        // A list's address too (#510), as the menu's feeds are opened.
        assert_eq!(
            Location::parse("youtube.com/feed/subscriptions"),
            url("https://youtube.com/feed/subscriptions")
        );
        assert_eq!(
            Location::parse("youtube.com/watch?v=aqz-KE-bpKQ"),
            url("https://youtube.com/watch?v=aqz-KE-bpKQ")
        );

        let file = |text: &str| Location::File(PathBuf::from(text));
        assert_eq!(Location::parse("film.mkv"), file("film.mkv"));
        // What a desktop launcher hands over for a local file.
        assert_eq!(
            Location::parse("file:///home/me/a%20film.mkv"),
            file("/home/me/a film.mkv")
        );
        assert_eq!(
            Location::parse("/home/me/a b.mp4"),
            file("/home/me/a b.mp4")
        );
        // Not an address just because it has dots and slashes in it.
        assert_eq!(
            Location::parse("example.com/film.mkv"),
            file("example.com/film.mkv")
        );
        assert_eq!(
            Location::parse("twitch.tv/directory"),
            file("twitch.tv/directory")
        );
    }

    /// What is remembered must name the same thing from another working
    /// directory (#938).
    #[test]
    fn a_location_made_absolute_is_the_same_place() {
        let here = std::env::current_dir().unwrap();
        assert_eq!(
            Location::from("film.mkv").absolute(),
            Location::File(here.join("film.mkv"))
        );
        for same in [
            Location::from("/films/film.mkv"),
            Location::Url("https://www.twitch.tv/somebody".into()),
        ] {
            assert_eq!(same.clone().absolute(), same);
        }
    }

    /// A file that is really there wins over looking like a channel.
    #[test]
    fn a_file_that_exists_is_a_file_whatever_it_is_called() {
        let dir = std::env::temp_dir().join(format!("parallax-loc-{}", std::process::id()));
        let inside = dir.join("twitch.tv");
        std::fs::create_dir_all(&inside).unwrap();
        let path = inside.join("somebody");
        std::fs::write(&path, b"x").unwrap();

        let text = path.to_string_lossy().into_owned();
        assert_eq!(Location::parse(&text), Location::File(path.clone()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Where an address says to start (#505).
    #[test]
    fn an_address_says_where_to_start() {
        let at = |address: &str| {
            Location::Url(address.into())
                .start_at()
                .map(|t| t.nanos() / 1_000_000_000)
        };
        assert_eq!(at("https://youtu.be/aqz-KE-bpKQ?t=90"), Some(90));
        assert_eq!(
            at("https://www.youtube.com/watch?v=aqz-KE-bpKQ&t=1m30s"),
            Some(90)
        );
        assert_eq!(
            at("https://www.youtube.com/watch?v=aqz-KE-bpKQ#t=2m"),
            Some(120)
        );
        assert_eq!(
            at("https://www.youtube.com/embed/aqz-KE-bpKQ?start=45"),
            Some(45)
        );
        assert_eq!(
            at("https://www.twitch.tv/videos/2945038398?t=01h02m03s"),
            Some(3723)
        );
        // Nothing, zero, nonsense, and a broadcast, which has no time.
        assert_eq!(at("https://youtu.be/aqz-KE-bpKQ"), None);
        assert_eq!(at("https://youtu.be/aqz-KE-bpKQ?t=0"), None);
        assert_eq!(at("https://youtu.be/aqz-KE-bpKQ?t=1x"), None);
        assert_eq!(at("https://youtu.be/aqz-KE-bpKQ?t=12m5"), None);
        assert_eq!(at("https://twitch.tv/somebody?t=90"), None);
        assert_eq!(Location::File("a.mp4?t=9".into()).start_at(), None);
        // Past what a `ClockTime` holds: no start, rather than NONE.
        assert_eq!(at("https://youtu.be/aqz-KE-bpKQ?t=99999999999"), None);
        assert_eq!(
            at("https://youtu.be/aqz-KE-bpKQ?t=18446744073709551615"),
            None
        );
    }

    /// What the recents keep: the address less its start, the rest as given.
    #[test]
    fn a_start_is_not_part_of_what_is_remembered() {
        let without = |address: &str| Location::Url(address.into()).without_start().to_string();
        assert_eq!(
            without("https://www.twitch.tv/videos/123?t=15s"),
            "https://www.twitch.tv/videos/123"
        );
        assert_eq!(
            without("https://www.youtube.com/watch?v=aqz-KE-bpKQ&t=1m30s&list=PL0123456789"),
            "https://www.youtube.com/watch?v=aqz-KE-bpKQ&list=PL0123456789"
        );
        assert_eq!(
            without("https://www.youtube.com/watch?v=aqz-KE-bpKQ#t=2m"),
            "https://www.youtube.com/watch?v=aqz-KE-bpKQ"
        );
        assert_eq!(
            without("https://youtu.be/aqz-KE-bpKQ?start=45&si=x#t=9"),
            "https://youtu.be/aqz-KE-bpKQ?si=x"
        );
        // Not a recording: as it was.
        assert_eq!(
            without("https://twitch.tv/somebody?t=90"),
            "https://twitch.tv/somebody?t=90"
        );
        assert_eq!(
            without("https://example.com/a.m3u8?t=9"),
            "https://example.com/a.m3u8?t=9"
        );
    }

    /// One stream, however its address was written (#505).
    #[test]
    fn a_stream_is_known_again_by_what_it_names() {
        let url = |text: &str| Location::Url(text.into());
        let video = url("https://www.youtube.com/watch?v=aqz-KE-bpKQ");
        for again in [
            "https://youtu.be/aqz-KE-bpKQ",
            "https://www.youtube.com/watch?v=aqz-KE-bpKQ&t=30s",
            "https://m.youtube.com/shorts/aqz-KE-bpKQ",
        ] {
            assert!(video.same_as(&url(again)), "{again}");
        }
        assert!(!video.same_as(&url("https://youtu.be/aqz-KE-bpKX")));
        assert!(
            url("https://twitch.tv/videos/123")
                .same_as(&url("https://www.twitch.tv/videos/123?t=1h"))
        );
        // A channel and its recording, a channel and its namesake on
        // another service, are different streams.
        assert!(!url("https://twitch.tv/somebody").same_as(&url("https://twitch.tv/videos/1")));
        assert!(
            !url("https://twitch.tv/lofigirl").same_as(&url("https://youtube.com/@lofigirl/live"))
        );
        // Anything else is itself, as written.
        assert!(url("https://example.org/a.m3u8").same_as(&url("https://example.org/a.m3u8")));
        assert!(!url("https://example.org/a.m3u8").same_as(&url("https://example.org/b.m3u8")));
        assert!(Location::from("/films/a.mkv").same_as(&Location::from("/films/a.mkv")));

        assert!(video.is_a_recording());
        assert!(url("https://twitch.tv/videos/123").is_a_recording());
        assert!(!url("https://twitch.tv/somebody").is_a_recording());
        // A clip (#504) by either of its addresses; too short to resume.
        let clip = url("https://clips.twitch.tv/Some-Clip_1");
        assert!(clip.same_as(&url("https://www.twitch.tv/pgl/clip/Some-Clip_1")));
        assert!(!clip.same_as(&url("https://clips.twitch.tv/some-clip_1")));
        assert!(!clip.is_a_recording());
        assert_eq!(clip.label(), "clips.twitch.tv/Some-Clip_1");
        assert_eq!(Location::parse("clips.twitch.tv/Some-Clip_1"), clip);
        assert!(!url("https://youtube.com/@lofigirl/live").is_a_recording());
        assert!(!url("https://example.org/a.m3u8").is_a_recording());
        assert!(!Location::from("/films/a.mkv").is_a_recording());
    }

    #[test]
    fn labels_are_short_and_carry_no_credentials() {
        assert_eq!(Location::parse("/films/a b.mkv").label(), "a b.mkv");
        assert_eq!(
            Location::parse("https://www.twitch.tv/Somebody?x=1").label(),
            "twitch.tv/somebody"
        );
        assert_eq!(
            Location::parse("https://cdn.example.com/master.m3u8?token=SECRET").label(),
            "cdn.example.com/master.m3u8"
        );
        assert_eq!(
            Location::parse("https://cdn.example.com/live/master.m3u8?token=SECRET").label(),
            "cdn.example.com/.../master.m3u8"
        );
        // A googlevideo address, pasted: its path holds the signature, the
        // expiry and the viewer's IP address (#395).
        assert_eq!(
            Location::parse(
                "https://manifest.googlevideo.com/api/manifest/hls_variant/expire/1764979200/\
                 ip/192.0.2.1/sig/SIGNATURE/file/index.m3u8"
            )
            .label(),
            "manifest.googlevideo.com/.../index.m3u8"
        );
        assert_eq!(
            Location::parse("https://www.youtube.com/watch?v=aqz-KE-bpKQ&t=30").label(),
            "youtube.com/watch?v=aqz-KE-bpKQ"
        );
        assert_eq!(
            Location::parse("film.mkv").path(),
            Some(Path::new("film.mkv"))
        );
        assert_eq!(Location::parse("https://x.example/a").path(), None);
        assert_eq!(Location::parse("film.mkv").to_string(), "film.mkv");
    }
}
