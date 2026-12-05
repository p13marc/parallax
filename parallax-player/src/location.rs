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
        if (twitch::Target::parse(text).is_some() || youtube::Target::parse(text).is_some())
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
