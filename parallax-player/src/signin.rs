//! Signing in (#506): whose session the services see.
//!
//! The player keeps no password and runs no login form. The viewer signs in
//! to YouTube in a browser, as they already do, and the player borrows that
//! session: yt-dlp reads the browser's cookies on every run the player makes
//! of it (`--cookies-from-browser`), or a `cookies.txt` the viewer exported
//! (`--cookies`). The player never opens a cookie store itself. Which of the
//! two is one setting, chosen in the Accounts panel or on the command line.
//!
//! Twitch (#507) is signed in to once, from the same choice: its session's
//! `auth-token` cookie is read out of the browser (or the file), checked
//! with Twitch, and kept in the desktop's keyring (`secret`), from where
//! each Twitch address is asked for as the viewer. Only the keyring holds
//! it; the settings file remembers whose it is.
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
//! Flatpak bundles neither (it may talk to the keyring, for the player's
//! own Twitch session, #507 — yt-dlp still cannot), so there yt-dlp would
//! read none of their cookies and say so only in a line nobody sees: the
//! panel does not offer them, and says why (a `cookies.txt` still works).
//! Firefox's store is not encrypted. Whether the Flatpak should bundle
//! `secretstorage` is #319's call. A running browser is no obstacle anywhere:
//! yt-dlp copies the database before reading it (checked 2026-12-13, with
//! Firefox open: all 840 cookies read).

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use parallax::elements::HttpClient;

use crate::secret::{Attributes, Keyring};
use crate::{twitch, youtube};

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

/// The cookie `name` for `domain` or a subdomain of it in a Netscape
/// cookie jar — yt-dlp's `--cookies` file, a browser extension's export —
/// unless it has expired. An `#HttpOnly_` line is a cookie; any other `#`
/// line is a comment.
pub fn cookie_in(jar: &str, domain: &str, name: &str, now: SystemTime) -> Option<String> {
    let now = now
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |since| since.as_secs());
    let subdomain = format!(".{domain}");
    // The last line that says, as a browser would have kept the last.
    jar.lines()
        .rev()
        .filter_map(|line| match line.strip_prefix("#HttpOnly_") {
            Some(cookie) => Some(cookie),
            None if line.starts_with('#') => None,
            None => Some(line),
        })
        .filter_map(|line| {
            let fields: Vec<&str> = line.trim_end_matches('\r').split('\t').collect();
            let [host, _, _, _, expires, key, value] = fields[..] else {
                return None;
            };
            let host = host.trim_start_matches('.');
            let ours = host == domain || format!(".{host}").ends_with(&subdomain);
            // A session cookie says 0: it has no expiry of its own.
            let live = expires.parse::<u64>().is_ok_and(|at| at == 0 || at > now);
            (ours && live && key == name && !value.is_empty()).then(|| value.to_string())
        })
        .next()
}

/// The Twitch session in `sign_in` (#507): its `auth-token` cookie.
pub async fn twitch_token(sign_in: &SignIn) -> Result<twitch::AuthToken, String> {
    let cookie = match sign_in {
        SignIn::Cookies(path) => {
            let jar = tokio::fs::read_to_string(path)
                .await
                .map_err(|e| format!("could not read {}: {e}", path.display()))?;
            cookie_in(&jar, "twitch.tv", "auth-token", SystemTime::now())
        }
        SignIn::Browser(spec) => youtube::Resolver::new()
            .browser_cookie(spec, "twitch.tv", "auth-token")
            .await
            .map_err(|e| e.to_string())?,
    };
    let cookie = cookie.ok_or_else(|| {
        format!(
            "{} is not signed in to twitch.tv — sign in there first",
            sign_in.label()
        )
    })?;
    twitch::AuthToken::new(&cookie)
        .ok_or_else(|| "Twitch's sign-in cookie is not in a shape this player knows".into())
}

/// Where the Twitch session is filed in the keyring.
const TWITCH: Attributes<'static> = &[("application", "parallax-player"), ("service", "twitch")];

/// How long a keyring round trip that may prompt — filing, forgetting —
/// is given: the prompt has its own limit (`secret::PROMPT_WAIT`), and this
/// is for a service that takes a call and never answers it.
const PROMPTED_WAIT: Duration = Duration::from_secs(crate::secret::PROMPT_WAIT.as_secs() + 30);

/// How long reading the session is given. It never prompts, and every
/// Twitch probe waits on it: a keyring that has not answered by then is
/// hung, and the stream plays as a guest.
const READ_WAIT: Duration = Duration::from_secs(10);

/// A keyring round trip, given `wait` — a zbus call has no limit of its own.
async fn bounded<T>(
    wait: Duration,
    work: impl Future<Output = Result<T, String>>,
) -> Result<T, String> {
    tokio::time::timeout(wait, work).await.unwrap_or_else(|_| {
        Err(format!(
            "the keyring did not answer within {} s",
            wait.as_secs()
        ))
    })
}

/// Sign in to Twitch as `sign_in`'s browser (or file) is (#507): read the
/// session, ask Twitch whose it is, and keep it. Who, when it worked.
pub async fn sign_in_to_twitch(sign_in: SignIn) -> Result<twitch::Viewer, String> {
    let token = twitch_token(&sign_in).await?;
    let client = HttpClient::shared().map_err(|e| e.to_string())?;
    let viewer = twitch::Resolver::new(client)
        .with_token(Some(token.clone()))
        .viewer()
        .await
        .map_err(|e| e.to_string())?;
    bounded(PROMPTED_WAIT, async {
        let keyring = Keyring::open()
            .await
            .map_err(|e| format!("could not open the keyring: {e}"))?;
        keyring
            .set("Parallax Player: Twitch sign-in", TWITCH, token.secret())
            .await
            .map_err(|e| format!("could not keep the sign-in in the keyring: {e}"))
    })
    .await?;
    Ok(viewer)
}

/// The Twitch session the keyring keeps, if any. A probe asks, for every
/// Twitch address, so this never prompts: a locked keyring is said, with
/// how to open it — signing in again files the session, which does prompt.
pub async fn kept_twitch_token() -> Result<Option<twitch::AuthToken>, String> {
    bounded(READ_WAIT, async {
        let keyring = Keyring::open().await.map_err(|e| e.to_string())?;
        let kept = keyring.get(TWITCH).await.map_err(|e| match e {
            zbus::Error::Failure(why) if why == crate::secret::LOCKED => {
                format!("{why}; sign in again under Accounts to open it")
            }
            e => e.to_string(),
        })?;
        match kept {
            None => Ok(None),
            Some(kept) => twitch::AuthToken::new(&kept).map(Some).ok_or_else(|| {
                "what it keeps for Twitch is not a sign-in this player knows; sign in \
                 again under Accounts"
                    .into()
            }),
        }
    })
    .await
}

/// The followed channels that are live (#509), asked as the session the
/// keyring keeps.
pub async fn followed() -> Result<Vec<twitch::Followed>, String> {
    let token = kept_twitch_token()
        .await?
        .ok_or("the keyring has no Twitch sign-in: sign in again under ☰ → Accounts")?;
    let client = HttpClient::shared().map_err(|e| e.to_string())?;
    twitch::Resolver::new(client)
        .with_token(Some(token))
        .followed()
        .await
        .map_err(|e| e.to_string())
}

/// Forget the Twitch session.
pub async fn sign_out_of_twitch() -> Result<(), String> {
    bounded(PROMPTED_WAIT, async {
        let keyring = Keyring::open().await.map_err(|e| e.to_string())?;
        keyring.delete(TWITCH).await.map_err(|e| e.to_string())
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cookie_is_read_out_of_a_jar() {
        let now = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_800_000_000);
        let jar = [
            "# Netscape HTTP Cookie File",
            "# .twitch.tv\tTRUE\t/\tTRUE\t0\tauth-token\tcommented-out",
            ".youtube.com\tTRUE\t/\tTRUE\t1900000000\tauth-token\tnot-twitch",
            ".nottwitch.tv\tTRUE\t/\tTRUE\t1900000000\tauth-token\tnot-twitch-either",
            ".twitch.tv\tTRUE\t/\tTRUE\t1700000000\tauth-token\texpired",
            "#HttpOnly_.twitch.tv\tTRUE\t/\tTRUE\t1831378451\tauth-token\tabc123\r",
            ".twitch.tv\tTRUE\t/\tTRUE\t1831378451\tlogin\tsomebody",
        ]
        .join("\n");
        assert_eq!(
            cookie_in(&jar, "twitch.tv", "auth-token", now).as_deref(),
            Some("abc123")
        );
        assert_eq!(cookie_in(&jar, "twitch.tv", "persistent", now), None);
        let session = "www.twitch.tv\tFALSE\t/\tTRUE\t0\tauth-token\tsess10n\n";
        assert_eq!(
            cookie_in(session, "twitch.tv", "auth-token", now).as_deref(),
            Some("sess10n"),
            "a subdomain, and no expiry"
        );
        assert_eq!(
            cookie_in("garbage\tline\n", "twitch.tv", "auth-token", now),
            None
        );
    }

    #[tokio::test]
    async fn a_twitch_session_is_read_from_a_cookies_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("cookies.txt");
        std::fs::write(
            &file,
            ".twitch.tv\tTRUE\t/\tTRUE\t0\tauth-token\tabcdefghijklmnopqrstuvwxyz0123\n",
        )
        .unwrap();
        let token = twitch_token(&SignIn::Cookies(file.clone())).await.unwrap();
        assert_eq!(token.secret(), "abcdefghijklmnopqrstuvwxyz0123");
        assert_eq!(format!("{token:?}"), "AuthToken(…)", "never printed");

        std::fs::write(&file, ".youtube.com\tTRUE\t/\tTRUE\t0\tSID\tx\n").unwrap();
        let none = twitch_token(&SignIn::Cookies(file)).await.unwrap_err();
        assert!(none.contains("not signed in to twitch.tv"), "{none}");
    }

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
