//! Everything over the video that is not the transport: the notices, the
//! statistics, the queue, the shortcuts, the resume prompt, and the drop
//! target.

use iced::widget::{Space, button, center, column, container, row, scrollable, text, text_input};
use iced::{Alignment, Element, Font, Length, font};

use parallax::clock::ClockTime;

use super::{icons, style, timecode};
use crate::accounts::{Check, Work};
use crate::signin::SignIn;
use crate::{Level, Message, Notice, Player, SHORTCUTS};

const BOLD: Font = Font {
    weight: font::Weight::Bold,
    ..Font::DEFAULT
};

/// One thing the pipeline said, with a way to make it go away.
///
/// A warning fades on its own; an error waits to be dismissed, because the
/// run is over and a message nobody read is the same as no message.
pub fn toast(index: usize, notice: &Notice) -> Element<'_, Message> {
    let body = row![
        text(notice.text.clone()).size(14).width(Length::Fill),
        button(style::icon(&icons::CLOSE, 16.0, iced::Color::WHITE))
            .on_press(Message::Dismiss(index))
            .padding(4)
            .style(style::osd_button(1.0, false)),
    ]
    .spacing(8)
    .align_y(Alignment::Center);

    container(body)
        .padding([8, 14])
        .width(Length::Fill)
        .style(style::toast(notice.level == Level::Error))
        .into()
}

/// What is queued. Toggled with `p`, or the main menu.
///
/// Scrollable and capped in height: a playlist is allowed to be long, and the
/// video is what the window is for.
pub fn playlist(player: &Player) -> Element<'_, Message> {
    let mut rows = column![].spacing(2);
    for (index, entry) in player.playlist.entries().iter().enumerate() {
        let current = player.playlist.current() == Some(index);
        let mut label = entry.label();
        if entry.failed {
            // Marked rather than removed: a file the user put in the list is
            // still something they chose, and silently dropping it looks
            // like the drop never happened.
            label.push_str("  (could not be opened)");
        }
        let mark: Element<'_, Message> = if current {
            style::icon(&icons::PLAY, 16.0, style::ACCENT).into()
        } else {
            Space::new()
                .width(Length::Fixed(16.0))
                .height(Length::Fixed(16.0))
                .into()
        };
        rows = rows.push(
            row![
                mark,
                button(text(label).size(13))
                    .on_press(Message::PlayIndex(index))
                    .padding([4, 6])
                    .width(Length::Fill)
                    .style(style::menu_row(false)),
                button(style::icon(&icons::CLOSE, 14.0, style::white(0.7)))
                    .on_press(Message::Remove(index))
                    .padding(4)
                    .style(style::menu_row(false)),
            ]
            .spacing(6)
            .align_y(Alignment::Center),
        );
    }

    let body: Element<'_, Message> = if player.playlist.is_empty() {
        text("Nothing queued — open a file, or pass one on the command line")
            .size(13)
            .color(style::white(0.7))
            .into()
    } else {
        scrollable(rows).height(Length::Shrink).into()
    };

    let controls = row![
        button(text("Previous").size(13))
            .on_press(Message::Previous)
            .padding([4, 10])
            .style(style::flat),
        button(text("Next").size(13))
            .on_press(Message::Next)
            .padding([4, 10])
            .style(style::flat),
        Space::new().width(Length::Fill),
        button(text(player.playlist.repeat.label()).size(13))
            .on_press(Message::CycleRepeat)
            .padding([4, 10])
            .style(if player.playlist.repeat == crate::playlist::Repeat::Off {
                style::flat
            } else {
                style::selected
            }),
    ]
    .spacing(6);

    container(
        column![
            text("Queue").size(15).font(BOLD),
            container(body).max_height(220),
            controls
        ]
        .spacing(8),
    )
    .padding(14)
    .width(Length::Fill)
    .style(style::panel)
    .into()
}

/// Every key the player answers, from the same table `shortcut()` is tested
/// against — so the panel cannot advertise a key that does nothing.
pub fn shortcuts<'a>() -> Element<'a, Message> {
    let mut sections = row![].spacing(28);
    // Two columns: the groups are short, and one tall column would run off
    // a small window.
    let half = SHORTCUTS.len().div_ceil(2);
    for chunk in SHORTCUTS.chunks(half) {
        let mut col = column![].spacing(4).width(Length::Fill);
        for (group, entries) in chunk {
            col = col.push(
                container(text(*group).size(13).font(BOLD))
                    .padding(iced::Padding::new(0.0).top(6.0).bottom(2.0)),
            );
            for (keys, action) in *entries {
                let keys = keys
                    .iter()
                    .map(|k| k.label())
                    .collect::<Vec<_>>()
                    .join("  ");
                col = col.push(
                    row![
                        container(text(keys).size(13))
                            .padding([1, 6])
                            .width(Length::Fixed(110.0))
                            .style(|_| {
                                container::background(style::white(0.1))
                                    .border(iced::border::rounded(5))
                            }),
                        text(*action).size(13).color(style::white(0.85)),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                );
            }
        }
        sections = sections.push(col);
    }

    container(
        column![
            row![
                text("Keyboard Shortcuts")
                    .size(16)
                    .font(BOLD)
                    .width(Length::Fill),
                button(style::icon(&icons::CLOSE, 16.0, iced::Color::WHITE))
                    .on_press(Message::ToggleShortcuts)
                    .padding(4)
                    .style(style::osd_button(1.0, false)),
            ]
            .align_y(Alignment::Center),
            sections,
        ]
        .spacing(6),
    )
    .padding(16)
    .width(Length::Fill)
    .style(style::panel)
    .into()
}

/// About the player (#325): what it is, which version, under what licence,
/// and whose icons.
pub fn about<'a>() -> Element<'a, Message> {
    let line = |s: &'a str| text(s).size(13).color(style::white(0.85));
    container(
        column![
            row![
                style::icon(&icons::INFO, 20.0, iced::Color::WHITE),
                text("Parallax Player")
                    .size(16)
                    .font(BOLD)
                    .width(Length::Fill),
                button(style::icon(&icons::CLOSE, 16.0, iced::Color::WHITE))
                    .on_press(Message::ToggleAbout)
                    .padding(4)
                    .style(style::osd_button(1.0, false)),
            ]
            .spacing(8)
            .align_y(Alignment::Center),
            text(concat!("Version ", env!("CARGO_PKG_VERSION"))).size(13),
            line(env!("CARGO_PKG_DESCRIPTION")),
            line(concat!("Licence: ", env!("CARGO_PKG_LICENSE"))),
            line("Icons: Material Symbols by Google, under the Apache License 2.0",),
            line(env!("CARGO_PKG_REPOSITORY")),
        ]
        .spacing(6),
    )
    .padding(16)
    .width(Length::Fill)
    .style(style::panel)
    .into()
}

/// Whose session the services see (#506), chosen from the browsers found
/// here or a `cookies.txt`, and whether YouTube sees it signed in.
pub fn accounts(player: &Player) -> Element<'_, Message> {
    let line = |s: String| text(s).size(13).color(style::white(0.85));
    let in_use = player.stream.sign_in.as_ref();
    let choice = |label: String, sign_in: Option<SignIn>| {
        let chosen = in_use == sign_in.as_ref();
        let mark: Element<'_, Message> = if chosen {
            style::icon(&icons::CHECK, 16.0, style::ACCENT).into()
        } else {
            Space::new()
                .width(Length::Fixed(16.0))
                .height(Length::Fixed(16.0))
                .into()
        };
        button(
            row![mark, text(label).size(13)]
                .spacing(8)
                .align_y(Alignment::Center),
        )
        .on_press(Message::SignInWith(sign_in))
        .padding([5, 8])
        .width(Length::Fill)
        .style(style::menu_row(false))
    };

    let mut choices = column![choice("Nobody (signed out)".into(), None)].spacing(1);
    for browser in &player.accounts.browsers {
        choices = choices.push(choice(browser.label(), Some(browser.clone())));
    }
    // A sign-in from the command line, or one remembered from a browser
    // this panel no longer finds, is still listed: it is what is in use.
    if let Some(current) = in_use
        && !player.accounts.browsers.contains(current)
    {
        choices = choices.push(choice(current.label(), Some(current.clone())));
    }
    choices = choices.push(
        button(text("A cookies.txt file…").size(13))
            .on_press(Message::PickCookies)
            .padding([5, 32])
            .width(Length::Fill)
            .style(style::menu_row(false)),
    );

    let status = match (in_use, &player.accounts.youtube) {
        (None, _) => "YouTube: signed out — members-only and age-restricted videos will not \
                      open"
            .to_string(),
        (Some(sign_in), Check::Unknown) => format!("YouTube: through {}", sign_in.label()),
        (Some(sign_in), Check::Checking) => {
            format!("YouTube: asking whether {} is signed in…", sign_in.label())
        }
        (Some(sign_in), Check::SignedIn) => {
            format!("YouTube: signed in, through {}", sign_in.label())
        }
        (Some(sign_in), Check::Failed(why)) => {
            format!("YouTube, through {}: {why}", sign_in.label())
        }
    };
    let mut status_row = row![line(status).width(Length::Fill)]
        .spacing(8)
        .align_y(Alignment::Center);
    if in_use.is_some() && player.accounts.youtube != Check::Checking {
        status_row = status_row.push(
            button(text("Check again").size(13))
                .on_press(Message::CheckSignIn)
                .padding([4, 10])
                .style(style::flat),
        );
    }

    let mut body = column![
        row![
            style::icon(&icons::ACCOUNT, 20.0, iced::Color::WHITE),
            text("Accounts").size(16).font(BOLD).width(Length::Fill),
            button(style::icon(&icons::CLOSE, 16.0, iced::Color::WHITE))
                .on_press(Message::ToggleAccounts)
                .padding(4)
                .style(style::osd_button(1.0, false)),
        ]
        .spacing(8)
        .align_y(Alignment::Center),
        line(
            "The player keeps no password: it borrows the session of a browser you are \
             signed in with. YouTube asks for it through yt-dlp when a video needs it; \
             Twitch is signed in to once, and the desktop's keyring keeps its session."
                .into()
        ),
        choices,
        status_row,
        twitch_row(player),
    ]
    .spacing(8);
    if player.accounts.sandboxed {
        body = body.push(line(
            "Only Firefox is offered here: Chrome and the browsers built on it lock their \
             cookies with the desktop's keyring, which the player's Flatpak cannot open. A \
             cookies.txt exported from one of them works."
                .into(),
        ));
    }
    if in_use != player.sign_in.as_ref() {
        body = body.push(line(
            "This run's sign-in is the command line's; a choice made here is remembered.".into(),
        ));
    }

    container(body)
        .padding(16)
        .width(Length::Fill)
        .style(style::panel)
        .into()
}

/// The followed Twitch channels that are live (#509), in a panel of their
/// own: the welcome screen's list, for while something plays.
pub fn following(player: &Player) -> Element<'_, Message> {
    let mut list = column![].spacing(2);
    for channel in &player.following.live {
        list = list.push(super::welcome::live_channel(channel));
    }
    let mut body = column![
        row![
            text("Live on Twitch")
                .size(16)
                .font(BOLD)
                .width(Length::Fill),
            button(style::icon(&icons::CLOSE, 16.0, iced::Color::WHITE))
                .on_press(Message::ToggleFollowing)
                .padding(4)
                .style(style::osd_button(1.0, false)),
        ]
        .spacing(8)
        .align_y(Alignment::Center)
    ]
    .spacing(8);
    if player.following.live.is_empty() {
        body = body.push(
            text(super::welcome::following_empty(&player.following).to_string())
                .size(13)
                .color(style::white(0.7)),
        );
    } else {
        body = body.push(list);
        if let Some(why) = &player.following.problem {
            body = body.push(text(why.clone()).size(12).color(style::white(0.5)));
        }
    }
    container(body)
        .padding(16)
        .width(Length::Fill)
        .style(style::panel)
        .into()
}

/// The Accounts panel's Twitch line (#507): whom Twitch sees, and the
/// button that changes it.
fn twitch_row(player: &Player) -> Element<'_, Message> {
    let line = |s: String| text(s).size(13).color(style::white(0.85));
    let work = &player.accounts.twitch;
    let status = match (&player.twitch, work) {
        (_, Work::Busy) => "Twitch: asking…".to_string(),
        (Some(name), Work::Failed(why)) => format!("Twitch: signed in as {name} — {why}"),
        (Some(name), _) => format!("Twitch: signed in as {name}"),
        (None, Work::Failed(why)) => format!("Twitch: {why}"),
        (_, Work::LeftBehind(why)) => {
            format!("Twitch: signed out here, but the keyring still keeps the session ({why})")
        }
        (None, Work::Idle) => {
            "Twitch: as a guest — advertisements, and no subscriber-only streams".to_string()
        }
    };
    let mut line = row![line(status).width(Length::Fill)];
    for (label, message) in twitch_buttons(&player.twitch, work, &player.stream.sign_in) {
        line = line.push(
            button(text(label).size(13))
                .on_press_maybe(message.filter(|_| *work != Work::Busy))
                .padding([4, 10])
                .style(style::flat),
        );
    }
    line.spacing(8).align_y(Alignment::Center).into()
}

/// The Twitch line's buttons, and what each asks (none: it cannot be
/// pressed). Signed in, "Sign in again" replaces a session Twitch stopped
/// taking with the browser's — what the notices send the viewer here for.
pub(crate) fn twitch_buttons(
    twitch: &Option<String>,
    work: &Work,
    sign_in: &Option<SignIn>,
) -> Vec<(String, Option<Message>)> {
    match (twitch, sign_in) {
        (Some(_), sign_in) => {
            let again = sign_in
                .as_ref()
                .map(|_| ("Sign in again".to_string(), Some(Message::TwitchSignIn)));
            again
                .into_iter()
                .chain([("Sign out".to_string(), Some(Message::TwitchSignOut))])
                .collect()
        }
        (None, _) if matches!(work, Work::LeftBehind(_)) => {
            vec![("Forget it".to_string(), Some(Message::TwitchSignOut))]
        }
        (None, Some(sign_in)) => vec![(
            format!("Sign in with {}", sign_in.label()),
            Some(Message::TwitchSignIn),
        )],
        (None, None) => vec![("Sign in".to_string(), None)],
    }
}

/// What the pipeline is actually doing. Toggled with `i`, or the main menu.
///
/// Everything here is read from something that already existed — the mailbox
/// counters, the bus, the pipeline handle. Choosing tracks and outputs lives
/// in the ⚙ menu; this panel only reports.
pub fn stats(player: &Player) -> Element<'_, Message> {
    let line = |s: String| text(s).size(12).color(style::white(0.9));
    // Read now, not remembered: a seek brings pictures back that had ended.
    let ended = player
        .engine
        .as_ref()
        .filter(|_| !player.ended)
        .and_then(|engine| engine.mailbox.end_reason());
    let status = match ended {
        Some(reason) => format!("{} · {reason:?}", player.status),
        None => player.status.clone(),
    };
    let mut lines = column![text(status).size(13)].spacing(2);

    // Why the seek bar has no previews (#282). A limit worth surfacing rather
    // than hiding: "no cue table" is a fact about the file, and a user seeing
    // nothing above the bar has no other way to learn it.
    if let Some(why) = player.previews.refusal() {
        lines = lines.push(line(format!("no seek previews — {why}")));
    }

    if let Some(engine) = player.engine() {
        let frames = engine.mailbox.stats();
        lines = lines
            .push(line(format!(
                "presented {} · queued {}/{} · dropped {} late, {} stale, {} host-too-slow",
                frames.presented,
                frames.queued,
                engine.mailbox.capacity(),
                frames.dropped_late,
                frames.dropped_stale,
                frames.dropped_full,
            )))
            .push(line(format!(
                "pipeline dropped {} · clipped {} · {}",
                engine.dropped(),
                frames.clipped,
                match engine.mailbox.end_reason() {
                    Some(reason) => format!("ended: {reason:?}"),
                    None => "playing".into(),
                }
            )));
        if let Some(latency) = engine.handle().latency() {
            lines = lines.push(line(format!("declared latency: {:?}", latency.max)));
        }
        if frames.worst_late_ns > 0 {
            lines = lines.push(line(format!(
                "worst lateness: {:.1} ms",
                frames.worst_late_ns as f64 / 1e6
            )));
        }
        // Which decoder actually won, which is the question `--hwdec auto`
        // leaves open.
        lines = lines.push(line(format!("decode: {}", engine.decoder)));
        if let Some(on) = engine.source.about.broadcast(std::time::SystemTime::now()) {
            lines = lines.push(line(format!("broadcast: {on}")));
        }
        if let Some(viewing) = &engine.source.about.viewing {
            lines = lines.push(line(format!("twitch: {viewing}")));
        }
    }

    let diagnostics = &player.diagnostics;
    // Presentation is stated rather than queried: `wgpu::Device` cannot name
    // its own adapter, and the custom-primitive path is handed nothing else,
    // so Iced's own answer is the only honest one — and the upload-vs-import
    // half is a fact about this build, not about the machine (#269).
    let path = match &diagnostics.graphics {
        Some((adapter, backend)) => format!("present: upload · {backend} · {adapter}"),
        None => "present: upload".into(),
    };
    lines = lines.push(line(path));

    if let Some(clock) = &diagnostics.clock {
        lines = lines.push(line(format!("clock: {clock}")));
    }
    if let Some(percent) = diagnostics.buffering {
        lines = lines.push(line(format!("buffering: {percent}%")));
    }
    if let Some((have, total)) = diagnostics.downloaded {
        let total = match total {
            Some(total) => format!(" of {:.1} MB", total as f64 / 1e6),
            None => String::new(),
        };
        lines = lines.push(line(format!(
            "downloaded: {:.1} MB{total}",
            have as f64 / 1e6
        )));
    }
    if let Some((proportion, jitter_ns)) = diagnostics.qos {
        // 1.0 is keeping up; 2.0 means only half the frames were presentable
        // in time. Saying so beats printing a bare number.
        lines = lines.push(line(format!(
            "qos: {proportion:.2}× required ({:.1} ms late)",
            jitter_ns as f64 / 1e6
        )));
    }

    lines = lines.push(
        button(text("Write graph (d)").size(12))
            .on_press(Message::DumpGraph)
            .padding([4, 10])
            .style(style::flat),
    );

    container(column![text("Statistics").size(15).font(BOLD), lines].spacing(6))
        .padding(14)
        .width(Length::Fill)
        .style(style::panel)
        .into()
}

/// "Resume" or "Start Again", for a file left part-way through last time.
///
/// Asked while the pipeline is held paused at its very start, so nothing has
/// been heard yet whichever way the answer goes.
pub fn resume(player: &Player, at_ns: u64) -> Element<'_, Message> {
    let tile = |handle, label: String, key, message| {
        button(
            column![
                style::icon(handle, 40.0, iced::Color::WHITE),
                text(label).size(14).center(),
                // On a line of its own: beside the label it would wrap.
                text(key).size(12).color(style::white(0.6)),
            ]
            .spacing(10)
            .align_x(Alignment::Center),
        )
        .width(Length::Fixed(150.0))
        .padding([22, 12])
        .style(style::tile)
        .on_press(message)
    };
    let at = timecode(ClockTime::from_nanos(at_ns), player.duration());
    let tiles = row![
        tile(
            &icons::PLAY,
            format!("Resume from {at}"),
            "Enter",
            Message::Resume(true)
        ),
        tile(
            &icons::RESTART,
            "Start Again".into(),
            "Space",
            Message::Resume(false)
        ),
    ]
    .spacing(24);

    center(tiles).into()
}

/// "Open Location…": one line to type or paste an address into (#350).
///
/// Enter opens it and Escape puts the line away. While it is up the key map
/// is off — it is made of letters, and an address is too.
pub fn location(typed: &str) -> Element<'_, Message> {
    let field = text_input("https://…  ·  youtu.be/…  ·  twitch.tv/channel", typed)
        .id(super::LOCATION_INPUT)
        .on_input(Message::LocationEdited)
        .on_submit(Message::LocationSubmitted)
        .padding(10)
        .size(15);
    let panel = container(
        column![text("Open Location").size(14).font(BOLD), field]
            .spacing(10)
            .width(Length::Fixed(520.0)),
    )
    .padding(18)
    .style(style::panel);
    center(panel).into()
}

/// "Languages I Understand…": one line of language tags, best first (#929).
///
/// Enter keeps them and Escape puts the line away; the key map is off while
/// it is up, as it is for [`location`].
pub fn languages(typed: &str) -> Element<'_, Message> {
    let field = text_input("for example: fr, en", typed)
        .id(super::LANGUAGES_INPUT)
        .on_input(Message::LanguagesEdited)
        .on_submit(Message::LanguagesSubmitted)
        .padding(10)
        .size(15);
    let panel = container(
        column![
            text("Languages I Understand").size(14).font(BOLD),
            field,
            text(
                "Language codes, best first. A video made in one of them plays its original \
                 sound; any other plays dubbed in the first of them it offers. Leave it empty \
                 for the system's. Used from the next video opened."
            )
            .size(13)
            .color(style::white(0.7)),
        ]
        .spacing(10)
        .width(Length::Fixed(520.0)),
    )
    .padding(18)
    // Opaque: there is text to read, over the welcome screen's own.
    .style(style::popover);
    center(panel).into()
}

/// "Drop Video to Play", while a file is dragged over the window.
///
/// Raised by winit's hover events on X11 and by `dnd.rs` on Wayland — only
/// for a drag that carries files, so dragging text over the window does not
/// promise a drop that would do nothing.
pub fn drop_target<'a>() -> Element<'a, Message> {
    container(
        center(
            column![
                style::icon(&icons::DOWNLOAD, 64.0, iced::Color::WHITE),
                text("Drop Video to Play").size(24).font(BOLD),
            ]
            .spacing(12)
            .align_x(Alignment::Center),
        )
        .style(style::drop_target),
    )
    .padding(12)
    .width(Length::Fill)
    .height(Length::Fill)
    .into()
}

/// The transient readout a key press leaves (#317): "Volume 70 %",
/// "1.5×", "Repeat one". Under the top strip, centred, out of the way of the
/// transport.
pub fn osd(label: &str) -> Element<'_, Message> {
    container(
        container(text(label.to_owned()).size(18))
            .padding([10, 18])
            .style(style::toast(false)),
    )
    .padding(iced::Padding {
        top: 72.0,
        ..iced::Padding::ZERO
    })
    .width(Length::Fill)
    .align_x(Alignment::Center)
    .into()
}
