//! What the player remembers between runs (#317).
//!
//! Volume, mute, speed, subtitle size, repeat and the window's size all
//! started from constants every run; the sign-in (#506) is chosen once.
//! They live in a `key=value` file beside the recent-files list
//! (`$XDG_STATE_HOME/parallax-player/settings`): state
//! the player keeps by being used, not configuration anyone writes. Unknown
//! keys and unparsable values are skipped, so a file from another version
//! never stops the player from starting. Command-line flags win.

use std::path::PathBuf;

use crate::playlist::Repeat;
use crate::signin::SignIn;

/// The remembered state.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub volume_db: f32,
    pub muted: bool,
    pub speed: f64,
    pub subtitle_size: f32,
    pub repeat: Repeat,
    /// The window's size, when it was last a window (not fullscreen).
    pub window: Option<(f32, f32)>,
    /// Whose session the services see, chosen in the Accounts panel.
    pub sign_in: Option<SignIn>,
    /// Signed in to Twitch, as this name (#507). The session is in the
    /// keyring, never here.
    pub twitch: Option<String>,
    /// The languages the viewer understands, best first, as language tags
    /// (#929). Empty when they never said: the system's are taken then.
    pub languages: Vec<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            volume_db: 0.0,
            muted: false,
            speed: 1.0,
            subtitle_size: 22.0,
            repeat: Repeat::Off,
            window: None,
            sign_in: None,
            twitch: None,
            languages: Vec::new(),
        }
    }
}

fn store() -> Option<PathBuf> {
    crate::recent::state_dir().map(|dir| dir.join("settings"))
}

impl Settings {
    /// Parse a settings file, keeping the defaults for anything it does not
    /// say (or says in a way this version does not understand).
    pub fn parse(text: &str) -> Self {
        let mut settings = Self::default();
        for line in text.lines() {
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            let value = value.trim();
            match key.trim() {
                "volume_db" => {
                    if let Ok(v) = value.parse::<f32>()
                        && v.is_finite()
                    {
                        settings.volume_db = v.clamp(-40.0, 6.0);
                    }
                }
                "muted" => settings.muted = value == "true",
                "speed" => {
                    if let Ok(v) = value.parse::<f64>()
                        && v.is_finite()
                        && (0.1..=8.0).contains(&v)
                    {
                        settings.speed = v;
                    }
                }
                "subtitle_size" => {
                    if let Ok(v) = value.parse::<f32>()
                        && v.is_finite()
                    {
                        settings.subtitle_size = v.clamp(12.0, 64.0);
                    }
                }
                "repeat" => {
                    settings.repeat = match value {
                        "all" => Repeat::All,
                        "one" => Repeat::One,
                        _ => Repeat::Off,
                    }
                }
                "window" => {
                    if let Some((w, h)) = value.split_once('x')
                        && let (Ok(w), Ok(h)) = (w.parse::<f32>(), h.parse::<f32>())
                        && w.is_finite()
                        && h.is_finite()
                        && w >= 200.0
                        && h >= 150.0
                    {
                        settings.window = Some((w, h));
                    }
                }
                "sign_in" => settings.sign_in = SignIn::parse(value),
                "twitch" => settings.twitch = one_line(value),
                "languages" => {
                    // What is no language tag costs itself, not the rest.
                    settings.languages = value
                        .split(',')
                        .filter_map(|tag| crate::stream::language_tag(tag).ok())
                        .collect();
                }
                _ => {}
            }
        }
        settings
    }

    /// The file's text.
    pub fn render(&self) -> String {
        let mut text = format!(
            "volume_db={}\nmuted={}\nspeed={}\nsubtitle_size={}\nrepeat={}\n",
            self.volume_db,
            self.muted,
            self.speed,
            self.subtitle_size,
            match self.repeat {
                Repeat::Off => "off",
                Repeat::All => "all",
                Repeat::One => "one",
            }
        );
        if let Some((w, h)) = self.window {
            text.push_str(&format!("window={}x{}\n", w.round(), h.round()));
        }
        if let Some(sign_in) = &self.sign_in {
            text.push_str(&format!("sign_in={}\n", sign_in.render()));
        }
        if let Some(name) = self.twitch.as_deref().and_then(one_line) {
            text.push_str(&format!("twitch={name}\n"));
        }
        if !self.languages.is_empty() {
            text.push_str(&format!("languages={}\n", self.languages.join(",")));
        }
        text
    }
}

/// `text` as one line's value: trimmed, and nothing when it is empty or
/// holds a character that would end the line.
pub(crate) fn one_line(text: &str) -> Option<String> {
    let text = text.trim();
    (!text.is_empty() && !text.chars().any(char::is_control)).then(|| text.to_string())
}

/// What was remembered, or the defaults.
pub fn load() -> Settings {
    store()
        .and_then(|path| std::fs::read_to_string(path).ok())
        .map(|text| Settings::parse(&text))
        .unwrap_or_default()
}

impl Settings {
    /// These settings with what changed between `was` and `now` changed.
    fn with_changes(self, now: &Settings, was: &Settings) -> Self {
        fn pick<T: PartialEq + Clone>(kept: T, now: &T, was: &T) -> T {
            if now == was { kept } else { now.clone() }
        }
        Self {
            volume_db: pick(self.volume_db, &now.volume_db, &was.volume_db),
            muted: pick(self.muted, &now.muted, &was.muted),
            speed: pick(self.speed, &now.speed, &was.speed),
            subtitle_size: pick(self.subtitle_size, &now.subtitle_size, &was.subtitle_size),
            repeat: pick(self.repeat, &now.repeat, &was.repeat),
            window: pick(self.window, &now.window, &was.window),
            sign_in: pick(self.sign_in, &now.sign_in, &was.sign_in),
            twitch: pick(self.twitch, &now.twitch, &was.twitch),
            languages: pick(self.languages, &now.languages, &was.languages),
        }
    }
}

/// Remember what this window changed: `now`, where it differs from `was` —
/// what it last saved, or started from. The rest of the file stays as it
/// is, because another window may have written it since: turning the sound
/// down here must not undo a sign-in made there. Failure is logged, never
/// shown: this is a convenience.
pub fn save(now: &Settings, was: &Settings) {
    let Some(path) = store() else {
        return;
    };
    if let Some(dir) = path.parent()
        && let Err(e) = std::fs::create_dir_all(dir)
    {
        tracing::debug!("could not create {}: {e}", dir.display());
        return;
    }
    let _lock = crate::recent::lock();
    let settings = load().with_changes(now, was);
    if let Err(e) = crate::recent::write_atomically(&path, settings.render().as_bytes()) {
        tracing::debug!("could not write {}: {e}", path.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_round_trip() {
        let settings = Settings {
            volume_db: -6.5,
            muted: true,
            speed: 1.5,
            subtitle_size: 34.0,
            repeat: Repeat::All,
            window: Some((1280.0, 720.0)),
            sign_in: SignIn::browser("firefox:/home/me/.config/mozilla/firefox").ok(),
            twitch: Some("Somebody".into()),
            languages: vec!["fr".into(), "pt-BR".into()],
        };
        assert_eq!(Settings::parse(&settings.render()), settings);
        let settings = Settings {
            sign_in: SignIn::cookies("/home/me/cookies.txt".into()).ok(),
            ..settings
        };
        assert_eq!(Settings::parse(&settings.render()), settings);
    }

    /// Two windows, started from the same settings: what one saves is what
    /// it changed, and not its idea of the rest.
    #[test]
    fn a_window_saves_only_what_it_changed() {
        let state = tempfile::tempdir().unwrap();
        crate::recent::keep_state_in(state.path());
        let start = Settings {
            sign_in: SignIn::browser("firefox").ok(),
            ..Settings::default()
        };
        save(&start, &Settings::default());
        assert_eq!(load(), start);

        // One signs in to Twitch, the other turns the sound down and then
        // signs out of YouTube.
        let one = Settings {
            twitch: Some("Somebody".into()),
            ..start.clone()
        };
        save(&one, &start);
        let other = Settings {
            volume_db: -12.0,
            ..start.clone()
        };
        save(&other, &start);
        assert_eq!(load().twitch.as_deref(), Some("Somebody"));
        assert_eq!(load().volume_db, -12.0);
        // One says which languages it understands (#929); the other, which
        // never heard of them, saves something else.
        let speaks = Settings {
            languages: vec!["fr".into(), "en".into()],
            ..one.clone()
        };
        save(&speaks, &one);
        let louder = Settings {
            volume_db: -6.0,
            ..other.clone()
        };
        save(&louder, &other);
        assert_eq!(load().languages, ["fr", "en"]);
        save(&one, &speaks);
        save(&other, &louder);
        let signed_out = Settings {
            sign_in: None,
            ..other.clone()
        };
        save(&signed_out, &other);
        assert_eq!(
            load(),
            Settings {
                volume_db: -12.0,
                twitch: Some("Somebody".into()),
                ..Settings::default()
            }
        );
    }

    #[test]
    fn a_damaged_or_foreign_file_falls_back_per_key() {
        let parsed = Settings::parse(
            "volume_db=loud\nspeed=NaN\nrepeat=one\nfuture_key=1\nwindow=10x10\n\
             subtitle_size=500\nno equals sign\n",
        );
        assert_eq!(parsed.volume_db, 0.0);
        assert_eq!(parsed.speed, 1.0);
        assert_eq!(parsed.repeat, Repeat::One);
        assert_eq!(parsed.window, None, "a window too small to use is ignored");
        assert_eq!(parsed.subtitle_size, 64.0, "clamped, like the control");
        let parsed = Settings::parse("sign_in=browser:netscape\n");
        assert_eq!(parsed.sign_in, None, "a browser yt-dlp does not read");
        let parsed = Settings::parse("languages=fr,english,en\n");
        assert_eq!(parsed.languages, ["fr", "en"], "only the tags");
        assert_eq!(Settings::parse(""), Settings::default());
    }
}
