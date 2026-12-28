//! The popovers: volume, playback options, and the main menu.
//!
//! Iced has no popover widget, so a menu is two layers: the card itself,
//! placed beside the button that opened it, and a transparent backdrop under
//! it that swallows the next click anywhere else and closes the menu — which
//! is what a popover does, and what keeps a click meant to dismiss it from
//! pausing the film underneath.

use iced::widget::{
    Space, button, column, container, mouse_area, opaque, row, scrollable, slider, text,
};
use iced::{Alignment, Element, Length};

use super::{icons, style};
use crate::engine::TrackKind;
use crate::location::Location;
use crate::sidecar::Subtitle;
use crate::youtube;
use crate::{Menu, Message, Player, SPEEDS};

/// The scrolling list of the ⚙ menu, so the keyboard's row can be brought
/// into view.
pub const OPTIONS_LIST: iced::widget::Id = iced::widget::Id::new("options-menu");

/// The rows of a menu the keyboard can stand on, in the order they are
/// drawn.
///
/// A menu is built through one of these whether it is being drawn or being
/// asked what a key should do, so the row ↓ lands on is the row that is
/// lit, and Enter sends what a click on it would.
pub struct Rows {
    /// The row the keyboard is on, if it is in the menu at all.
    cursor: Option<usize>,
    /// What each row sends when chosen.
    actions: Vec<Message>,
}

impl Rows {
    fn new(cursor: Option<usize>) -> Self {
        Self {
            cursor,
            actions: Vec::new(),
        }
    }

    /// Count a row in; answers whether the keyboard is on it.
    fn row(&mut self, action: Message) -> bool {
        self.actions.push(action);
        self.cursor == Some(self.actions.len() - 1)
    }
}

/// What each keyboard row of `menu` sends, top to bottom.
///
/// Empty for the volume popover: its one control is the level, and ↑/↓
/// already move it.
pub fn actions(player: &Player, menu: Menu) -> Vec<Message> {
    let mut rows = Rows::new(None);
    match menu {
        Menu::Options => drop(options_rows(player, &mut rows)),
        Menu::Main => drop(main_rows(player, &mut rows)),
        Menu::Window => drop(window_rows(player, &mut rows)),
        Menu::Volume => {}
    }
    rows.actions
}

/// The row the keyboard is on in `menu`, if it is in that menu.
fn cursor(player: &Player, menu: Menu) -> Option<usize> {
    player
        .menu_cursor
        .and_then(|(of, row)| (of == menu).then_some(row))
}

/// The click-away layer under an open menu.
pub fn backdrop<'a>() -> Element<'a, Message> {
    opaque(
        mouse_area(Space::new().width(Length::Fill).height(Length::Fill))
            .on_press(Message::CloseMenu)
            .on_right_press(Message::CloseMenu),
    )
}

/// What the volume button opens: mute, and the level.
pub fn volume(player: &Player) -> Element<'_, Message> {
    let handle = if player.muted {
        &icons::VOLUME_OFF
    } else {
        &icons::VOLUME_UP
    };
    container(
        row![
            button(style::icon(handle, 20.0, iced::Color::WHITE))
                .padding(8)
                .style(style::menu_row(false))
                .on_press(Message::ToggleMute),
            slider(-40.0..=6.0f32, player.volume_db, Message::VolumeTo)
                .step(1.0f32)
                .width(160)
                .style(style::rail(if player.muted { 0.45 } else { 1.0 })),
            text(format!("{:+.0} dB", player.volume_db))
                .size(13)
                .width(Length::Fixed(52.0)),
        ]
        .spacing(10)
        .align_y(Alignment::Center),
    )
    .padding([6, 10])
    .style(style::popover)
    .into()
}

/// A rate as the speed buttons spell it: `1.0×`, `1.25×`, `0.5×`.
pub fn speed_label(rate: f64) -> String {
    if rate.fract() == 0.0 {
        format!("{rate:.1}×")
    } else {
        format!("{rate}×")
    }
}

/// A small grey heading over a section.
fn heading<'a>(label: &'a str) -> Element<'a, Message> {
    container(text(label).size(12).color(style::white(0.6)))
        .padding(iced::Padding::new(0.0).top(8.0).left(8.0).bottom(2.0))
        .into()
}

/// One choice in a list: a check mark on the one in force.
///
/// Choosing what is already chosen just closes the menu — a no-op rebuild
/// would be a visible hitch for nothing.
fn choice<'a>(
    rows: &mut Rows,
    label: String,
    selected: bool,
    message: Message,
) -> Element<'a, Message> {
    let action = if selected {
        Message::CloseMenu
    } else {
        Message::FromMenu(Box::new(message))
    };
    let focused = rows.row(action.clone());
    let mark: Element<'a, Message> = if selected {
        style::icon(&icons::CHECK, 16.0, style::ACCENT).into()
    } else {
        Space::new()
            .width(Length::Fixed(16.0))
            .height(Length::Fixed(16.0))
            .into()
    };
    button(
        row![mark, text(label).size(14)]
            .spacing(8)
            .align_y(Alignment::Center),
    )
    .width(Length::Fill)
    .padding([6, 8])
    .style(style::menu_row(focused))
    .on_press(action)
    .into()
}

/// A hairline between sections.
fn separator<'a>() -> Element<'a, Message> {
    let gap = || Space::new().height(Length::Fixed(4.0));
    column![
        gap(),
        container(Space::new().width(Length::Fill).height(Length::Fixed(1.0)))
            .width(Length::Fill)
            .style(|_| container::background(style::white(0.1))),
        gap(),
    ]
    .into()
}

/// What the ⚙ button opens: speed, language, subtitles, output.
pub fn options(player: &Player) -> Element<'_, Message> {
    options_rows(player, &mut Rows::new(cursor(player, Menu::Options)))
}

/// The ⚙ menu, counting its keyboard rows into `rows`.
///
/// The speeds and the text size are not rows: they are side by side, and
/// each has its own keys (`s`, `+`, `-`).
fn options_rows<'a>(player: &'a Player, rows: &mut Rows) -> Element<'a, Message> {
    let mut list = column![heading("Playback Speed")].spacing(2);

    let mut rates = SPEEDS;
    rates.sort_by(f64::total_cmp);
    let mut speeds = row![].spacing(4);
    for rate in rates {
        let current = (player.speed - rate).abs() < 1e-6;
        speeds = speeds.push(
            button(text(speed_label(rate)).size(13).center())
                .width(Length::Fill)
                .padding([6, 0])
                .style(style::segment(current))
                .on_press(Message::SpeedTo(rate)),
        );
    }
    list = list.push(container(speeds).padding([0, 4]));
    // Audio is muted away from 1x — `AlsaSink` plays at the hardware rate and
    // this tree has no pitch-preserving time-stretch — so say so rather than
    // leave the user wondering whether the sound broke.
    if player.speed != 1.0 && player.has_audio() {
        list = list.push(
            container(
                text("Sound is muted away from 1.0×")
                    .size(12)
                    .color(style::white(0.6)),
            )
            .padding([2, 8]),
        );
    }

    // A network stream's qualities (#350), or a clip's files (#504).
    // Choosing one rebuilds the pipeline, as choosing a track does: another
    // quality can be another codec.
    let qualities = player.qualities();
    if qualities.len() >= 2 {
        list = list.push(separator()).push(heading("Quality"));
        // "Auto" is the best there is, and is where a choice is undone. It
        // names what it turned out to be while it is the one in force.
        let auto = player.quality_is_auto();
        let playing = qualities.iter().find(|quality| quality.playing);
        list = list.push(choice(
            rows,
            match playing {
                Some(quality) if auto => format!("Auto ({})", quality.name),
                _ => "Auto".into(),
            },
            auto,
            Message::SelectQuality(None),
        ));
        for quality in &qualities {
            let label = match quality.height {
                Some(height) if !quality.name.contains(&height.to_string()) => {
                    format!("{} ({height}p)", quality.name)
                }
                _ => quality.name.clone(),
            };
            list = list.push(choice(
                rows,
                label,
                !auto && quality.playing,
                Message::SelectQuality(Some(quality.name.clone())),
            ));
        }
    }

    // A network stream's languages: its audio renditions — a YouTube video
    // with dubbed sound offers two dozen. Choosing one rebuilds, as a
    // quality does.
    let renditions = player.audio_renditions();
    if renditions.len() >= 2 {
        list = list.push(separator()).push(heading("Language"));
        for rendition in renditions {
            list = list.push(choice(
                rows,
                rendition.name.clone(),
                rendition.selected,
                Message::SelectAudio(rendition.name.clone()),
            ));
        }
    }

    if let Some(source) = player.source() {
        let audio: Vec<_> = source
            .tracks
            .iter()
            .filter(|t| t.kind == TrackKind::Audio)
            .collect();
        if audio.len() >= 2 {
            list = list.push(separator()).push(heading("Language"));
            for track in audio {
                let selected = player
                    .options
                    .audio_track
                    .map_or(track.selected, |id| id == track.id);
                list = list.push(choice(
                    rows,
                    track.label.clone(),
                    selected,
                    Message::SelectTrack(TrackKind::Audio, track.id),
                ));
            }
        }

        let subtitles: Vec<_> = source
            .tracks
            .iter()
            .filter(|t| t.kind == TrackKind::Subtitle)
            .collect();
        // Always offered: "Load from File…" has to be reachable for a film
        // that has no subtitles of its own (#316).
        {
            list = list.push(separator()).push(heading("Subtitles"));
            let current = player.options.subtitle_track;
            let entry = player.playlist.current_entry();
            let shown = entry.and_then(|e| e.subtitle.as_ref());
            list = list.push(choice(
                rows,
                "Off".into(),
                current.is_none() && shown.is_none(),
                Message::TrackOff(TrackKind::Subtitle),
            ));
            for track in subtitles {
                list = list.push(choice(
                    rows,
                    track.label.clone(),
                    current == Some(track.id),
                    Message::SelectTrack(TrackKind::Subtitle, track.id),
                ));
            }
            // The service's own (#930), the viewer's languages first.
            for caption in player.captions() {
                list = list.push(choice(
                    rows,
                    caption.label(),
                    shown == Some(&Subtitle::Caption(caption.id.clone())),
                    Message::ShowCaption(caption.id.clone()),
                ));
            }
            for path in entry.map(|e| e.sidecars.as_slice()).unwrap_or_default() {
                list = list.push(choice(
                    rows,
                    crate::sidecar::label(path, entry.and_then(|e| e.location.path())),
                    shown == Some(&Subtitle::File(path.clone())),
                    Message::ShowSidecar(path.clone()),
                ));
            }
            let focused = rows.row(Message::LoadSubtitles);
            list = list.push(
                button(text("Load from File…").size(14))
                    .padding([6, 10])
                    .width(Length::Fill)
                    .style(style::menu_row(focused))
                    .on_press(Message::LoadSubtitles),
            );
            list = list.push(
                row![
                    text("Text Size").size(14).width(Length::Fill),
                    button(text("A−").size(13))
                        .padding([4, 10])
                        .style(style::flat)
                        .on_press(Message::SubtitleSize(-2.0)),
                    text(format!("{:.0}", player.subtitle_size))
                        .size(13)
                        .width(Length::Fixed(28.0))
                        .center(),
                    button(text("A+").size(13))
                        .padding([4, 10])
                        .style(style::flat)
                        .on_press(Message::SubtitleSize(2.0)),
                ]
                .spacing(4)
                .align_y(Alignment::Center)
                .padding([4, 8]),
            );
        }
    }

    if player.has_audio() && player.audio_devices.len() >= 2 {
        list = list.push(separator()).push(heading("Audio Output"));
        for device in &player.audio_devices {
            let label = if device.description.is_empty() {
                device.name.clone()
            } else {
                device.description.clone()
            };
            list = list.push(choice(
                rows,
                label,
                player.options.audio_device == device.name,
                Message::AudioDevice(device.name.clone()),
            ));
        }
    }

    container(scrollable(list).id(OPTIONS_LIST).height(Length::Shrink))
        .padding(6)
        .width(Length::Fixed(300.0))
        .max_height(440)
        .style(style::popover)
        .into()
}

/// One entry of the main menu, with its key on the right.
///
/// An entry that can do nothing now is greyed and is not a keyboard row.
fn item<'a>(
    rows: &mut Rows,
    label: &'a str,
    key: &'a str,
    message: Option<Message>,
) -> Element<'a, Message> {
    let action = message.map(|m| Message::FromMenu(Box::new(m)));
    let focused = action.clone().is_some_and(|action| rows.row(action));
    button(
        row![
            text(label).size(14).width(Length::Fill),
            text(key).size(13).color(style::white(0.45)),
        ]
        .align_y(Alignment::Center),
    )
    .width(Length::Fill)
    .padding([7, 10])
    .style(style::menu_row(focused))
    .on_press_maybe(action)
    .into()
}

/// What a right-click on the title band opens on X11 (#325): the window
/// menu a desktop draws on Wayland, and winit cannot ask for here.
pub fn window(player: &Player) -> Element<'_, Message> {
    window_rows(player, &mut Rows::new(cursor(player, Menu::Window)))
}

fn window_rows<'a>(player: &'a Player, rows: &mut Rows) -> Element<'a, Message> {
    container(
        column![
            item(rows, "Minimize", "", Some(Message::WindowMinimize)),
            item(
                rows,
                "Maximize / Restore",
                "",
                Some(Message::ToggleMaximize)
            ),
            item(
                rows,
                if player.fullscreen {
                    "Leave Full Screen"
                } else {
                    "Full Screen"
                },
                "F11",
                Some(Message::ToggleFullscreen)
            ),
            separator(),
            item(rows, "Close", "Q", Some(Message::Quit)),
        ]
        .spacing(1),
    )
    .padding(6)
    .width(Length::Fixed(240.0))
    .style(style::popover)
    .into()
}

/// What ☰ opens.
pub fn main(player: &Player) -> Element<'_, Message> {
    main_rows(player, &mut Rows::new(cursor(player, Menu::Main)))
}

/// The ☰ menu, counting its keyboard rows into `rows`.
fn main_rows<'a>(player: &'a Player, rows: &mut Rows) -> Element<'a, Message> {
    let playing = player.engine.is_some();
    let open = |list: youtube::List| Message::Open(vec![Location::parse(&list.address())]);
    // Rows are counted for the keyboard in the order they are built (#325),
    // so what is drawn above the service rows is built before them.
    let head = column![
        item(rows, "New Window", "Ctrl+N", Some(Message::NewWindow)),
        item(rows, "Open…", "O", Some(Message::OpenDialog)),
        item(
            rows,
            "Open Location…",
            "Ctrl+L",
            Some(Message::OpenLocation)
        ),
        item(rows, "Queue", "P", Some(Message::TogglePlaylist)),
    ]
    .spacing(1);
    // The services: YouTube's feeds for a signed-in viewer, the playlist
    // the video playing was opened from, the rest of a list (#510); who of
    // those followed on Twitch is live (#509).
    let mut service_rows = column![].spacing(1);
    if player.stream.sign_in.is_some() {
        for (label, feed) in [
            ("YouTube Subscriptions", youtube::Feed::Subscriptions),
            ("YouTube Watch Later", youtube::Feed::WatchLater),
            ("YouTube History", youtube::Feed::History),
        ] {
            service_rows =
                service_rows.push(item(rows, label, "", Some(open(youtube::List::Feed(feed)))));
        }
    }
    let from_a_playlist =
        player
            .playlist
            .current_entry()
            .is_some_and(|entry| match &entry.location {
                Location::Url(address) => youtube::List::of_video(address).is_some(),
                Location::File(_) => false,
            });
    if from_a_playlist {
        service_rows = service_rows.push(item(
            rows,
            "Queue the Rest of Its Playlist",
            "",
            Some(Message::QueueRestOfPlaylist),
        ));
    }
    if player.more.is_some() {
        service_rows = service_rows.push(item(
            rows,
            "Queue More of the List",
            "",
            Some(Message::QueueMore),
        ));
    }
    // Twitch (#509): who of those followed is live, signed in only.
    if player.twitch.is_some() {
        service_rows = service_rows.push(item(
            rows,
            "Live on Twitch…",
            "",
            Some(Message::ToggleFollowing),
        ));
    }
    container(
        column![
            head,
            service_rows,
            separator(),
            item(
                rows,
                "Take Snapshot",
                "C",
                playing.then_some(Message::Snapshot)
            ),
            item(
                rows,
                "Show in Files",
                "",
                playing.then_some(Message::ShowInFiles)
            ),
            separator(),
            item(rows, "Accounts…", "", Some(Message::ToggleAccounts)),
            item(
                rows,
                "Languages I Understand…",
                "",
                Some(Message::EditLanguages)
            ),
            item(rows, "Statistics", "I", Some(Message::ToggleStats)),
            item(
                rows,
                "Keyboard Shortcuts",
                "?",
                Some(Message::ToggleShortcuts)
            ),
            item(
                rows,
                "About Parallax Player",
                "",
                Some(Message::ToggleAbout)
            ),
            separator(),
            item(rows, "Quit", "Q", Some(Message::Quit)),
        ]
        .spacing(1),
    )
    .padding(6)
    .width(Length::Fixed(250.0))
    .style(style::popover)
    .into()
}
