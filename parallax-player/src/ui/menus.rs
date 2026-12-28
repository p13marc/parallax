//! The popovers: volume, the main menu and the window menu, and the pieces
//! they share with the ⚙ menu (`options`).
//!
//! Iced has no popover widget, so a menu is two layers: the card itself,
//! placed beside the button that opened it, and a transparent backdrop under
//! it that swallows the next click anywhere else and closes the menu — which
//! is what a popover does, and what keeps a click meant to dismiss it from
//! pausing the film underneath.

use iced::widget::{Space, button, column, container, mouse_area, opaque, row, slider, text};
use iced::{Alignment, Element, Length};

use super::options::options_rows;
use super::{icons, style};
use crate::location::Location;
use crate::youtube;
use crate::{Menu, Message, Player};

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
    pub(super) fn new(cursor: Option<usize>) -> Self {
        Self {
            cursor,
            actions: Vec::new(),
        }
    }

    /// Count a row in; answers whether the keyboard is on it.
    pub(super) fn row(&mut self, action: Message) -> bool {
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
        Menu::Options(page) => drop(options_rows(player, page, &mut rows)),
        Menu::Main => drop(main_rows(player, &mut rows)),
        Menu::Window => drop(window_rows(player, &mut rows)),
        Menu::Volume => {}
    }
    rows.actions
}

/// The row the keyboard is on in `menu`, if it is in that menu.
pub(super) fn cursor(player: &Player, menu: Menu) -> Option<usize> {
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

/// One choice in a list: a check mark on the one in force.
///
/// Choosing what is already chosen just closes the menu — a no-op rebuild
/// would be a visible hitch for nothing.
pub(super) fn choice<'a>(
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
    ticked(rows, label, selected, action)
}

/// A row with a check mark when `selected`, which sends `action` either way.
pub(super) fn ticked<'a>(
    rows: &mut Rows,
    label: String,
    selected: bool,
    action: Message,
) -> Element<'a, Message> {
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
pub(super) fn separator<'a>() -> Element<'a, Message> {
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

/// One entry of the main menu, with its key on the right.
///
/// An entry that can do nothing now is greyed and is not a keyboard row.
pub(super) fn item<'a>(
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
                // An address is in no folder.
                player
                    .source()
                    .is_some_and(|source| source.location.path().is_some())
                    .then_some(Message::ShowInFiles)
            ),
            separator(),
            item(rows, "Accounts…", "", Some(Message::ToggleAccounts)),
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
