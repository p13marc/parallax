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

/// Remember `settings`. Failure is logged, never shown: this is a
/// convenience.
pub fn save(settings: &Settings) {
    let Some(path) = store() else {
        return;
    };
    if let Some(dir) = path.parent()
        && let Err(e) = std::fs::create_dir_all(dir)
    {
        tracing::debug!("could not create {}: {e}", dir.display());
        return;
    }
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
        };
        assert_eq!(Settings::parse(&settings.render()), settings);
        let settings = Settings {
            sign_in: SignIn::cookies("/home/me/cookies.txt".into()).ok(),
            ..settings
        };
        assert_eq!(Settings::parse(&settings.render()), settings);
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
        assert_eq!(Settings::parse(""), Settings::default());
    }
}
