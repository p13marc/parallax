//! What an empty window shows.
//!
//! Not a slogan: the two things a player with nothing open can offer are a
//! way in and the files it opened last time.

use iced::widget::{Space, button, column, container, row, text};
use iced::{Alignment, Element, Font, Length, font};

use parallax::clock::ClockTime;

use super::{icons, style, timecode};
use crate::{Message, Player};

const BOLD: Font = Font {
    weight: font::Weight::Bold,
    ..Font::DEFAULT
};

/// How many recent files the start page lists. The state file keeps more;
/// a list long enough to scroll is a file manager.
const SHOWN: usize = 5;

/// The start page: an icon, a line, the Open button, and the recent files.
pub fn welcome(player: &Player) -> Element<'_, Message> {
    // Drops arrive on both backends: winit's on X11, `dnd.rs` on Wayland.
    let hint = "Drag and drop videos here";

    let mut body = column![
        style::icon(&icons::VIDEOCAM, 96.0, style::white(0.3)),
        Space::new().height(Length::Fixed(6.0)),
        text("Watch Videos").size(30).font(BOLD),
        text(hint).size(15).color(style::white(0.7)),
        Space::new().height(Length::Fixed(10.0)),
        button(text("Open…").size(15))
            .on_press(Message::OpenDialog)
            .padding([10, 32])
            .style(style::pill),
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
            let name = entry
                .path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| entry.path.display().to_string());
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
                .on_press(Message::Open(vec![entry.path.clone()]))
                .padding([6, 10])
                .width(Length::Fill)
                .style(style::menu_row),
            );
        }
        body = body
            .push(Space::new().height(Length::Fixed(24.0)))
            .push(container(list).clip(true));
    }

    body.into()
}
