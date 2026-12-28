//! What an empty window shows.
//!
//! Not a slogan: the two things a player with nothing open can offer are the
//! ways in and the files it opened last time.

use iced::widget::{Space, button, column, container, row, text};
use iced::{Alignment, Element, Font, Length, font};

use parallax::clock::ClockTime;

use super::{icons, style, timecode};
use crate::{Message, Player, following};

const BOLD: Font = Font {
    weight: font::Weight::Bold,
    ..Font::DEFAULT
};

/// How many recent files the start page lists. The state file keeps more;
/// a list long enough to scroll is a file manager.
const SHOWN: usize = 5;

/// The start page: an icon, a line, the Open buttons, and the recent files.
pub fn welcome(player: &Player) -> Element<'_, Message> {
    // Drops arrive on both backends: winit's on X11, `dnd.rs` on Wayland.
    let hint = "Drag and drop videos here";

    let mut body = column![
        style::icon(&icons::VIDEOCAM, 96.0, style::white(0.3)),
        Space::new().height(Length::Fixed(6.0)),
        text("Watch Videos").size(30).font(BOLD),
        text(hint).size(15).color(style::white(0.7)),
        Space::new().height(Length::Fixed(10.0)),
        row![
            button(text("Open…").size(15))
                .on_press(Message::OpenDialog)
                .padding([10, 32])
                .style(style::pill),
            button(text("Open Location…").size(15))
                .on_press(Message::OpenLocation)
                .padding([10, 20])
                .style(style::flat),
        ]
        .spacing(10),
    ]
    .spacing(8)
    .align_x(Alignment::Center);

    if !player.recent.is_empty() {
        let mut list = column![
            container(text("Recently Played").size(13).color(style::white(0.6)))
                .padding(iced::Padding::new(0.0).left(8.0).bottom(2.0))
        ]
        .spacing(2)
        .width(Length::Fixed(360.0));
        for entry in player.recent.iter().take(SHOWN) {
            let name = entry.name();
            // Where it was left, when it was left part-way: the same point
            // the resume prompt will offer.
            let left_at = entry
                .position_ms
                .map(|ms| timecode(ClockTime::from_millis(ms), ClockTime::NONE))
                .unwrap_or_default();
            list = list.push(
                button(
                    row![
                        text(name)
                            .size(14)
                            .width(Length::Fill)
                            .wrapping(text::Wrapping::None),
                        text(left_at).size(13).color(style::white(0.5)),
                    ]
                    .spacing(12)
                    .align_y(Alignment::Center),
                )
                // Open, not Enqueue: after a failed open the playlist has a
                // current entry, and an enqueue onto it started nothing (#315).
                .on_press(Message::Open(vec![entry.location.clone()]))
                .padding([6, 10])
                .width(Length::Fill)
                .style(style::menu_row(false)),
            );
        }
        body = body
            .push(Space::new().height(Length::Fixed(24.0)))
            .push(container(list).clip(true));
    }

    // Signed in to Twitch, who of those followed is live (#509). Nothing at
    // all signed out, and nothing while no one is — unless the asking went
    // wrong, which is said: a locked keyring must not look like no one live.
    let problem = player.following.problem.as_deref();
    if player.twitch.is_some() && (!player.following.live.is_empty() || problem.is_some()) {
        let mut list = column![
            container(text("Live on Twitch").size(13).color(style::white(0.6)))
                .padding(iced::Padding::new(0.0).left(8.0).bottom(2.0))
        ]
        .spacing(2)
        .width(Length::Fixed(360.0));
        for channel in player.following.live.iter().take(SHOWN) {
            list = list.push(live_channel(channel));
        }
        if let Some(why) = problem {
            list = list.push(
                container(text(why).size(13).color(style::white(0.5)))
                    .padding(iced::Padding::new(0.0).left(10.0).top(2.0)),
            );
        }
        body = body
            .push(Space::new().height(Length::Fixed(16.0)))
            .push(container(list).clip(true));
    }

    body.into()
}

/// One live channel: who and what, then what it is and for how long;
/// opened as its address would be.
pub fn live_channel(channel: &crate::twitch::Followed) -> Element<'_, Message> {
    let about = crate::engine::About::from(channel.about.clone());
    let name = about.name().unwrap_or_else(|| channel.login.clone());
    let on_air = about
        .live_now(std::time::SystemTime::now())
        .unwrap_or_default();
    button(
        column![
            text(name).size(14).wrapping(text::Wrapping::None),
            text(on_air)
                .size(12)
                .color(style::white(0.5))
                .wrapping(text::Wrapping::None),
        ]
        .spacing(2),
    )
    .on_press(Message::Open(vec![crate::location::Location::Url(
        channel.address(),
    )]))
    .padding([6, 10])
    .width(Length::Fill)
    .style(style::menu_row(false))
    .into()
}

/// What the panel says when it lists no one.
pub fn following_empty(state: &following::Following) -> &str {
    match (&state.problem, state.busy()) {
        (Some(why), _) => why,
        (None, true) => "Asking Twitch…",
        (None, false) => "No one you follow is live",
    }
}
