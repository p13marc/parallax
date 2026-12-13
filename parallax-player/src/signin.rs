//! Signing in (#506): whose session the services see.
//!
//! The player keeps no password and runs no login form. The viewer signs in
//! to YouTube in a browser, as they already do, and the player borrows that
//! session: yt-dlp reads the browser's cookies on every run the player makes
//! of it (`--cookies-from-browser`), or a `cookies.txt` the viewer exported
//! (`--cookies`). The player never opens a cookie store itself. Which of the
//! two is one setting, chosen in the Accounts panel or on the command line.
//!
//! A browser is named to yt-dlp with its profile **root as a path**:
//! `firefox:/home/me/.config/mozilla/firefox`. yt-dlp reads a path as "the
//! newest cookie store under here", which is what it does by default across
//! its own list of places. The path matters in two cases. In the player's
//! Flatpak, `XDG_CONFIG_HOME` points into the sandbox, so yt-dlp would not
//! look in `~/.config/mozilla/firefox`, where Firefox keeps its profiles
//! since it moved to XDG. And with Firefox installed twice (an RPM and a
//! Flatpak, as on the machine this was written on), the viewer picks which.
//!
//! **Only Firefox in the Flatpak.** Chrome and the browsers built on it
//! lock their cookies with the desktop's keyring, which yt-dlp opens through
//! Python's `secretstorage` module (GNOME) or `kwallet-query` (KDE). The
//! Flatpak has neither, nor the keyring's bus name, so there yt-dlp would
//! read none of their cookies and say so only in a line nobody sees: the
//! panel does not offer them, and says why (a `cookies.txt` still works).
//! Firefox's store is not encrypted. Whether the Flatpak should reach the
//! keyring is #319's call. A running browser is no obstacle anywhere:
//! yt-dlp copies the database before reading it (checked 2026-12-13, with
//! Firefox open: all 840 cookies read).

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Where the session comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SignIn {
    /// A browser, as yt-dlp's `--cookies-from-browser` takes it: `firefox`,
    /// `firefox:<profile or path>`, `chrome+gnomekeyring:Profile 1`.
    Browser(String),
    /// A Netscape `cookies.txt`, yt-dlp's `--cookies`. yt-dlp writes the jar
    /// back to it when it is done, as it does for anyone who passes one.
    /// Runs can overlap (the panel's check, a resolve, a refresher), and the
    /// last to finish writes last: what another refreshed meanwhile is lost,
    /// never the session itself, which every run read from the file.
    Cookies(PathBuf),
}

/// The browsers yt-dlp reads, as it names them, and as a person does.
/// Safari is left out: it is macOS's.
const BROWSERS: &[(&str, &str)] = &[
    ("firefox", "Firefox"),
    ("chrome", "Chrome"),
    ("chromium", "Chromium"),
    ("brave", "Brave"),
    ("edge", "Edge"),
    ("opera", "Opera"),
    ("vivaldi", "Vivaldi"),
    ("whale", "Whale"),
];

impl SignIn {
    /// A browser given as `--cookies-from-browser` takes it, checked: one
    /// yt-dlp knows (so a typo is said here, not as yt-dlp's usage error on
    /// the first video), and text a line of the settings file can hold.
    pub fn browser(spec: &str) -> Result<Self, String> {
        let spec = spec.trim();
        let name = spec.split(['+', ':']).next().unwrap_or_default().trim();
        if !BROWSERS
            .iter()
            .any(|(known, _)| name.eq_ignore_ascii_case(known))
        {
            let known: Vec<&str> = BROWSERS.iter().map(|(name, _)| *name).collect();
            return Err(format!(
                "{name:?} is not a browser yt-dlp reads; it reads {}",
                known.join(", ")
            ));
        }
        if spec.chars().any(char::is_control) {
            return Err("a browser's name cannot hold a control character".into());
        }
        Ok(Self::Browser(spec.to_string()))
    }

    /// A `cookies.txt`, checked as a line of the settings file must be:
    /// not empty, UTF-8 (the file is text, and a path that is not would be
    /// remembered as another), with no control character.
    pub fn cookies(path: PathBuf) -> Result<Self, String> {
        let Some(text) = path.to_str() else {
            return Err(format!(
                "{} is not UTF-8, and cannot be remembered",
                path.display()
            ));
        };
        if text.is_empty() {
            return Err("a cookies file needs a path".into());
        }
        if text.chars().any(char::is_control) {
            return Err(format!(
                "{text:?} holds a control character, and cannot be remembered"
            ));
        }
        Ok(Self::Cookies(path))
    }

    /// yt-dlp's arguments for it.
    pub fn args(&self) -> [OsString; 2] {
        match self {
            Self::Browser(spec) => ["--cookies-from-browser".into(), spec.into()],
            Self::Cookies(path) => ["--cookies".into(), path.into()],
        }
    }

    /// What to call it: "Firefox", "Firefox (Flatpak)", or the file's name.
    pub fn label(&self) -> String {
        match self {
            Self::Browser(spec) => {
                let (name, profile) = spec.split_once(':').unwrap_or((spec, ""));
                let name = name.split('+').next().unwrap_or(name).trim();
                let pretty = BROWSERS
                    .iter()
                    .find(|(known, _)| name.eq_ignore_ascii_case(known))
                    .map_or(name, |(_, pretty)| pretty);
                let profile = profile.trim();
                match install_of(profile) {
                    Some(install) => format!("{pretty} ({install})"),
                    None if profile.is_empty() || profile.starts_with('/') => pretty.to_string(),
                    None => format!("{pretty} (profile {profile})"),
                }
            }
            Self::Cookies(path) => path.file_name().map_or_else(
                || path.display().to_string(),
                |name| name.to_string_lossy().into(),
            ),
        }
    }

    /// The settings file's spelling: `browser:<spec>`, `cookies:<path>`.
    pub fn render(&self) -> String {
        match self {
            Self::Browser(spec) => format!("browser:{spec}"),
            Self::Cookies(path) => format!("cookies:{}", path.display()),
        }
    }

    /// Read what [`render`](Self::render) wrote. `None` for anything else.
    pub fn parse(text: &str) -> Option<Self> {
        match text.split_once(':')? {
            ("browser", spec) => Self::browser(spec).ok(),
            ("cookies", path) => Self::cookies(PathBuf::from(path)).ok(),
            _ => None,
        }
    }
}

/// How a profile root was installed, for its label: by the [`ROOTS`] entry
/// it ends with — the longest, as `.var/app/…/.mozilla/firefox` also ends
/// with `.mozilla/firefox` — so a home under `/srv/snap` is not a Snap.
/// `None` for the system's own, and for a path that is no known root.
fn install_of(profile: &str) -> Option<&'static str> {
    let profile = Path::new(profile);
    let (_, root) = ROOTS
        .iter()
        .filter(|(_, root)| profile.ends_with(root))
        .max_by_key(|(_, root)| root.len())?;
    if root.starts_with(".var/app/") {
        Some("Flatpak")
    } else if root.starts_with("snap/") {
        Some("Snap")
    } else {
        None
    }
}

/// Where each browser keeps its profiles, under the home directory. Firefox
/// now keeps them in XDG's `~/.config/mozilla`, and a home it moved can
/// still hold the old `~/.mozilla`, stale.
const ROOTS: &[(&str, &str)] = &[
    ("firefox", ".config/mozilla/firefox"),
    ("firefox", ".mozilla/firefox"),
    (
        "firefox",
        ".var/app/org.mozilla.firefox/config/mozilla/firefox",
    ),
    ("firefox", ".var/app/org.mozilla.firefox/.mozilla/firefox"),
    ("firefox", "snap/firefox/common/.mozilla/firefox"),
    ("chrome", ".config/google-chrome"),
    ("chrome", ".var/app/com.google.Chrome/config/google-chrome"),
    ("chromium", ".config/chromium"),
    ("chromium", ".var/app/org.chromium.Chromium/config/chromium"),
    ("chromium", "snap/chromium/common/chromium"),
    ("brave", ".config/BraveSoftware/Brave-Browser"),
    (
        "brave",
        ".var/app/com.brave.Browser/config/BraveSoftware/Brave-Browser",
    ),
    ("edge", ".config/microsoft-edge"),
    ("edge", ".var/app/com.microsoft.Edge/config/microsoft-edge"),
    ("opera", ".config/opera"),
    ("vivaldi", ".config/vivaldi"),
    ("vivaldi", ".var/app/com.vivaldi.Vivaldi/config/vivaldi"),
    ("whale", ".config/naver-whale"),
];

/// The browsers with a cookie store under `home`, one entry per
/// installation (the system's, a Flatpak's, a Snap's), in [`ROOTS`]'
/// order. Where one installation has two roots, the one whose store was
/// written last — the one in use — is the one offered. `sandboxed`, only
/// Firefox, and not a Flatpak's: the others' cookies need a keyring the
/// player's Flatpak cannot open, and another app's `~/.var/app` is hidden
/// from it.
pub fn browsers_in(home: &Path, sandboxed: bool) -> Vec<SignIn> {
    let mut found: Vec<(String, SystemTime, SignIn)> = Vec::new();
    for (name, relative) in ROOTS {
        if sandboxed && (*name != "firefox" || relative.starts_with(".var/app/")) {
            continue;
        }
        let root = home.join(relative);
        let Some(written) = newest_store(name, &root) else {
            continue;
        };
        let Ok(sign_in) = SignIn::browser(&format!("{name}:{}", root.display())) else {
            continue;
        };
        let label = sign_in.label();
        match found.iter_mut().find(|(seen, ..)| *seen == label) {
            Some(entry) if entry.1 < written => *entry = (label, written, sign_in),
            Some(_) => {}
            None => found.push((label, written, sign_in)),
        }
    }
    found.into_iter().map(|(.., sign_in)| sign_in).collect()
}

/// The browsers with a cookie store in this user's home, that yt-dlp can
/// read from where the player runs.
#[cfg(not(test))]
pub fn browsers_here() -> Vec<SignIn> {
    std::env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .map(|home| browsers_in(Path::new(&home), sandboxed()))
        .unwrap_or_default()
}

/// None, in a test: what is installed on the machine running the tests is
/// not a test's business (`browsers_in` is tested against a made-up home).
#[cfg(test)]
pub fn browsers_here() -> Vec<SignIn> {
    Vec::new()
}

/// Whether the player runs in its Flatpak, where only Firefox's cookies
/// can be read (the module's documentation says why).
pub fn sandboxed() -> bool {
    Path::new("/.flatpak-info").exists()
}

/// When the newest cookie store in a profile under `root` — or in `root`
/// itself, where Opera keeps its one profile — was written: Firefox's
/// `cookies.sqlite`, Chromium's `Cookies` or, since Chrome 96,
/// `Network/Cookies`. `None` when there is none. yt-dlp searches the whole
/// tree under a root it is given, so either is found there too.
fn newest_store(name: &str, root: &Path) -> Option<SystemTime> {
    let stores: &[&str] = if name == "firefox" {
        &["cookies.sqlite"]
    } else {
        &["Cookies", "Network/Cookies"]
    };
    let profiles = std::fs::read_dir(root)
        .ok()?
        .flatten()
        .map(|entry| entry.path());
    std::iter::once(root.to_path_buf())
        .chain(profiles)
        .flat_map(|profile| stores.iter().map(move |store| profile.join(store)))
        .filter_map(|store| std::fs::metadata(store).ok()?.modified().ok())
        .max()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_browser_is_one_yt_dlp_reads() {
        assert_eq!(
            SignIn::browser("firefox"),
            Ok(SignIn::Browser("firefox".into()))
        );
        for spec in [
            "Firefox",
            "firefox:default-release",
            "chrome+gnomekeyring:Profile 1",
            "firefox:/home/me/.config/mozilla/firefox",
        ] {
            assert!(SignIn::browser(spec).is_ok(), "{spec}");
        }
        let refused = SignIn::browser("netscape").unwrap_err();
        assert!(
            refused.contains("\"netscape\" is not a browser"),
            "{refused}"
        );
        assert!(refused.contains("firefox, chrome"), "{refused}");
        assert!(SignIn::browser("firefox:a\nsign_in=x").is_err());
        assert!(SignIn::browser("").is_err());
    }

    #[test]
    fn it_is_what_yt_dlp_is_told() {
        let browser = SignIn::browser("firefox:/home/me/.config/mozilla/firefox").unwrap();
        assert_eq!(
            browser.args(),
            [
                OsString::from("--cookies-from-browser"),
                OsString::from("firefox:/home/me/.config/mozilla/firefox")
            ]
        );
        let file = SignIn::cookies("/home/me/cookies.txt".into()).unwrap();
        assert_eq!(
            file.args(),
            [
                OsString::from("--cookies"),
                OsString::from("/home/me/cookies.txt")
            ]
        );
    }

    #[test]
    fn it_is_named_as_a_person_would() {
        let label = |spec: &str| SignIn::browser(spec).unwrap().label();
        assert_eq!(label("firefox"), "Firefox");
        assert_eq!(label("firefox:/home/me/.config/mozilla/firefox"), "Firefox");
        assert_eq!(
            label("firefox:/home/me/.var/app/org.mozilla.firefox/.mozilla/firefox"),
            "Firefox (Flatpak)"
        );
        assert_eq!(
            label("firefox:/home/me/snap/firefox/common/.mozilla/firefox"),
            "Firefox (Snap)"
        );
        assert_eq!(label("firefox:work"), "Firefox (profile work)");
        // A home that happens to sit under a `snap` directory is no Snap.
        assert_eq!(
            label("firefox:/srv/snap/me/.config/mozilla/firefox"),
            "Firefox"
        );
        assert_eq!(label("chrome+kwallet6"), "Chrome");
        assert_eq!(
            SignIn::cookies("/home/me/yt/cookies.txt".into())
                .unwrap()
                .label(),
            "cookies.txt"
        );
    }

    #[test]
    fn it_is_remembered_as_one_line() {
        for sign_in in [
            SignIn::browser("firefox:/home/me/.config/mozilla/firefox").unwrap(),
            SignIn::browser("chrome+gnomekeyring:Profile 1").unwrap(),
            SignIn::cookies("/home/me/my: cookies.txt".into()).unwrap(),
        ] {
            assert_eq!(SignIn::parse(&sign_in.render()), Some(sign_in));
        }
        for other in ["", "firefox", "browser:netscape", "token:abc", "cookies:"] {
            assert_eq!(SignIn::parse(other), None, "{other:?}");
        }
    }

    #[test]
    fn the_browsers_offered_are_the_ones_with_a_cookie_store() {
        let store = |home: &Path, relative: &str| {
            let path = home.join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b"").unwrap();
        };
        // Firefox in both of its system places, each written last in turn:
        // the one written last is the one in use, whether it is found first
        // (XDG, first in ROOTS) or second, where it replaces the first.
        let xdg = ".config/mozilla/firefox";
        let old = ".mozilla/firefox";
        for (first, last) in [(old, xdg), (xdg, old)] {
            let home = tempfile::tempdir().unwrap();
            store(home.path(), &format!("{first}/a.default/cookies.sqlite"));
            std::thread::sleep(std::time::Duration::from_millis(20));
            store(home.path(), &format!("{last}/b.default/cookies.sqlite"));
            // And as a Flatpak; Chromium with the newer store layout.
            store(
                home.path(),
                ".var/app/org.mozilla.firefox/.mozilla/firefox/x.default/cookies.sqlite",
            );
            store(home.path(), ".config/chromium/Default/Network/Cookies");
            // Opera's one profile is its root.
            store(home.path(), ".config/opera/Cookies");
            // A profile directory with no store is not a browser in use.
            std::fs::create_dir_all(home.path().join(".config/google-chrome/Default")).unwrap();

            let found = browsers_in(home.path(), false);
            let labels: Vec<String> = found.iter().map(SignIn::label).collect();
            assert_eq!(
                labels,
                ["Firefox", "Firefox (Flatpak)", "Chromium", "Opera"]
            );
            assert_eq!(
                found[0],
                SignIn::Browser(format!("firefox:{}", home.path().join(last).display())),
                "written last: {last}"
            );

            // In the Flatpak, the system's Firefox alone: Chromium's and
            // Opera's cookies need the keyring, and the Flatpak Firefox's
            // directory is another app's, hidden from it.
            let sandboxed: Vec<String> = browsers_in(home.path(), true)
                .iter()
                .map(SignIn::label)
                .collect();
            assert_eq!(sandboxed, ["Firefox"]);

            assert_eq!(browsers_in(&home.path().join("nobody"), false), []);
        }
    }

    #[test]
    fn a_cookies_file_is_a_path_the_settings_can_hold() {
        use std::os::unix::ffi::OsStrExt;
        assert!(SignIn::cookies("/home/me/cookies.txt".into()).is_ok());
        for refused in [
            PathBuf::new(),
            PathBuf::from("/tmp/a\nb.txt"),
            PathBuf::from(std::ffi::OsStr::from_bytes(b"/tmp/\xff.txt")),
        ] {
            assert!(SignIn::cookies(refused.clone()).is_err(), "{refused:?}");
        }
    }
}
