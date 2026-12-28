//! The key map, and the table the shortcuts overlay is drawn from.

use super::*;

/// What a key event the interface did not take means, given whether an
/// address is being typed and whether a menu has the keyboard.
pub(super) fn key_pressed(event: keyboard::Event, typing: bool, in_menu: bool) -> Option<Message> {
    let keyboard::Event::KeyPressed {
        key,
        modified_key,
        modifiers,
        ..
    } = event
    else {
        return None;
    };
    if typing {
        return shortcut_while_typing(&key);
    }
    let key = typed(key, modified_key, modifiers);
    if in_menu {
        shortcut_in_menu(&key, modifiers)
    } else {
        shortcut_with(&key, modifiers)
    }
}

/// The key as the key map names it: by the character it types.
///
/// Iced's `key` is what the key types with nothing held, and `?` needs
/// Shift on most keyboards, `.` and the digits on a French one, and a
/// numpad's digits NumLock (#940). Letters are matched in lower case, so
/// Shift and Caps Lock do not take them away, nor the space bar, which types
/// a no-break space with Shift on some keyboards. With Ctrl, Alt or the logo
/// key held it is a chord, which is named by the key itself.
fn typed(key: Key, modified: Key, modifiers: Modifiers) -> Key {
    let chord = modifiers.control() || modifiers.alt() || modifiers.logo();
    if chord || key == Key::Named(Named::Space) {
        return key;
    }
    match modified {
        Key::Character(c) => Key::Character(c.to_lowercase().into()),
        _ => key,
    }
}

/// The key map. Deliberately the one the old player had, plus the diagnostics
/// panel — muscle memory is a feature.
pub(super) fn shortcut(key: &Key) -> Option<Message> {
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
        // Yes to the resume prompt, to which Space is no; nothing without one.
        Key::Named(Named::Enter) => Some(Message::Resume(true)),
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
            "l" => Some(Message::LoopMark),
            "t" => Some(Message::Turn),
            "z" => Some(Message::ToggleZoom),
            "x" => Some(Message::CycleAspect),
            "s" => Some(Message::CycleSpeed),
            "a" => Some(Message::CycleTrack(engine::TrackKind::Audio)),
            "j" => Some(Message::CycleTrack(engine::TrackKind::Subtitle)),
            "?" => Some(Message::ToggleShortcuts),
            " " => Some(Message::TogglePause),
            // Tenths of the film, as on YouTube.
            "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" => {
                let tenths: f32 = c.parse().ok()?;
                Some(Message::SeekTo(tenths / 10.0))
            }
            _ => None,
        },
        Key::Named(Named::F1) => Some(Message::ToggleShortcuts),
        Key::Named(Named::F11) => Some(Message::ToggleFullscreen),
        Key::Named(Named::Home) => Some(Message::JumpTo(Edge::Start)),
        Key::Named(Named::End) => Some(Message::JumpTo(Edge::End)),
        Key::Named(Named::PageUp) => Some(Message::Chapter(true)),
        Key::Named(Named::PageDown) => Some(Message::Chapter(false)),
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

/// The key map, with the bindings that need a modifier: Shift+F10 (the
/// desktop's "open the context menu") opens ⚙, Shift+←/→ seek finely,
/// Ctrl+L opens an address, Ctrl+V what is on the clipboard, Ctrl+N another
/// window, and Ctrl+Q quits.
pub(super) fn shortcut_with(key: &Key, modifiers: Modifiers) -> Option<Message> {
    match key {
        // Each chord exactly: Ctrl+Shift+← is not Shift+←.
        Key::Named(Named::F10) if modifiers == Modifiers::SHIFT => {
            Some(Message::OpenMenu(Menu::Options(Page::Root)))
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
        Key::Character(c) if modifiers == Modifiers::CTRL && c.as_str() == "v" => {
            Some(Message::Paste)
        }
        Key::Character(c) if modifiers == Modifiers::CTRL && c.as_str() == "n" => {
            Some(Message::NewWindow)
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

/// What a key means while the ⚙ or the ☰ menu is open.
///
/// The arrows, Home/End and Enter belong to the menu — ↑ must not turn the
/// sound up behind it — and every other key keeps its meaning, so `s` still
/// changes speed with the menu showing it.
pub(super) fn shortcut_in_menu(key: &Key, modifiers: Modifiers) -> Option<Message> {
    if modifiers.is_empty() {
        match key {
            Key::Named(Named::ArrowDown) => return Some(Message::MenuMove(1)),
            Key::Named(Named::ArrowUp) => return Some(Message::MenuMove(-1)),
            Key::Named(Named::Home) => return Some(Message::MenuEdge(Edge::Start)),
            Key::Named(Named::End) => return Some(Message::MenuEdge(Edge::End)),
            Key::Named(Named::Enter) => return Some(Message::MenuActivate),
            // Into a page of the ⚙ menu and out of it (#933). Never a seek:
            // from under a menu that would be a surprise.
            Key::Named(Named::ArrowRight) => return Some(Message::MenuInto),
            Key::Named(Named::ArrowLeft) => return Some(Message::MenuBack),
            _ => {}
        }
    }
    shortcut_with(key, modifiers)
}

/// What a key does while an address is being typed: nothing, except Escape.
///
/// The key map is letters — `q` quits, `f` goes fullscreen — and a text
/// field does not stop the window from hearing them. Typing an address with
/// a `q` in it must not close the player.
pub(super) fn shortcut_while_typing(key: &Key) -> Option<Message> {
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
                Named::PageUp => "PgUp".into(),
                Named::PageDown => "PgDn".into(),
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
    pub(super) fn event(self) -> (Key, Modifiers) {
        match self {
            Self::Named(key) => (Key::Named(key), Modifiers::empty()),
            Self::Char(c) => (Key::Character(c.into()), Modifiers::empty()),
            Self::Shift(key) => (Key::Named(key), Modifiers::SHIFT),
            Self::Ctrl(c) => (Key::Character(c.into()), Modifiers::CTRL),
        }
    }
}

/// One group of the shortcuts sheet: its name, then `(keys, what they do)`.
pub(super) type ShortcutGroup = (&'static str, &'static [(&'static [Hotkey], &'static str)]);

/// Every key the player answers, as the shortcuts sheet (`?`) lists them.
///
/// A test runs each through [`shortcut_with`], so the sheet cannot advertise
/// a key that does nothing.
pub const SHORTCUTS: &[ShortcutGroup] = &[
    (
        "Playback",
        &[
            (&[Hotkey::Named(Named::Space)], "Play / pause"),
            (&[Hotkey::Named(Named::Enter)], "Resume, when asked"),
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
                &[Hotkey::Char("0"), Hotkey::Char("9")],
                "0 to 9: 0 % … 90 % of the film",
            ),
            (
                &[Hotkey::Named(Named::PageDown), Hotkey::Named(Named::PageUp)],
                "Previous / next chapter",
            ),
            (
                &[Hotkey::Char(","), Hotkey::Char(".")],
                "Previous / next frame",
            ),
            (&[Hotkey::Char("s")], "Next playback speed"),
            (&[Hotkey::Char("r")], "Repeat: off, all, one"),
            (
                &[Hotkey::Char("l")],
                "Loop between two points: start, end, off",
            ),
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
            (&[Hotkey::Char("t")], "Turn the picture a quarter"),
            (&[Hotkey::Char("z")], "Whole picture / fill the window"),
            (
                &[Hotkey::Char("x")],
                "Shape: as the film says, 16:9, 4:3, 2.35:1",
            ),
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
            (&[Hotkey::Ctrl("v")], "Open what is on the clipboard"),
            (&[Hotkey::Ctrl("n")], "New Window"),
            (&[Hotkey::Char("c")], "Take snapshot"),
            (&[Hotkey::Char("d")], "Write the pipeline graph"),
            (&[Hotkey::Char("q"), Hotkey::Ctrl("q")], "Quit"),
        ],
    ),
];
