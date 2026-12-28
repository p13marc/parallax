//! What is drawn over the video.
//!
//! The layout follows GNOME Showtime: the picture edge to edge in a
//! borderless window, the fullscreen toggle and the main menu in the top
//! corners, −10 s / play-pause / +10 s in the middle, and the title, a seek
//! bar and the two times along the bottom — all of it fading out together
//! after a few idle seconds.
//!
//! Once faded, the chrome is **unmounted**, not drawn at alpha 0. Every
//! redraw runs Iced's full `view()` + layout + text shaping, and a video
//! player redraws at the frame rate — so a playing-fullscreen tree should be
//! one `Shader` widget and nothing else.

mod chrome;
pub mod icons;
mod keys;
mod menus;
mod options;
pub(crate) mod panels;
pub mod style;
mod welcome;

use iced::widget::{Space, Stack, column, container};
use iced::{Alignment, Element, Length};

use parallax::clock::ClockTime;

use crate::{Message, Player};

/// The address line of "Open Location…", so it can be given the keyboard
/// when it appears.
pub const LOCATION_INPUT: iced::widget::Id = iced::widget::Id::new("open-location");

/// The "Languages I Understand…" field, so opening it can focus it.
pub const LANGUAGES_INPUT: iced::widget::Id = iced::widget::Id::new("languages");

pub use chrome::TOP_STRIP;
pub use menus::actions as menu_actions;
pub use menus::speed_label;
pub use options::OPTIONS_LIST;
pub use welcome::welcome;

/// One hour, in nanoseconds: where a clock grows an hours field.
const HOUR_NS: u64 = 3_600_000_000_000;

/// `t` the way a clock running to `scale` reads it: `m:ss`, or `h:mm:ss` once
/// either reaches an hour — so the elapsed time and the length always share a
/// format, and the labels do not change width when the hour turns.
///
/// `--:--` when `t` is unknown. An unknown duration is not a zero one:
/// clamping a seek against zero sends every one to the start, which is what
/// an MKV with no Segment Duration used to do.
pub fn timecode(t: ClockTime, scale: ClockTime) -> String {
    let Some(t) = t.to_option() else {
        return "--:--".into();
    };
    let ns = t.nanos();
    let long = ns >= HOUR_NS || scale.to_option().is_some_and(|s| s.nanos() >= HOUR_NS);
    let secs = ns / 1_000_000_000;
    if long {
        format!("{}:{:02}:{:02}", secs / 3600, (secs / 60) % 60, secs % 60)
    } else {
        format!("{}:{:02}", secs / 60, secs % 60)
    }
}

/// Everything drawn over the video, as layers from the bottom up.
pub fn overlay(player: &Player) -> Element<'_, Message> {
    let alpha = player.chrome_alpha();
    let mounted = alpha > 0.0;
    let playing = player.engine.is_some();
    let offering = player.resume_offer.is_some();

    let mut layers = Stack::new().width(Length::Fill).height(Length::Fill);

    if mounted && playing {
        layers = layers.push(chrome::shade(alpha));
        if !offering {
            layers = layers.push(chrome::centre(player, alpha));
        }
    }
    // Over the centre buttons, under the bars that own the popovers: a click
    // anywhere but the open menu closes it, and does nothing else.
    if player.menu.is_some() {
        layers = layers.push(menus::backdrop());
    }

    let mut column = column![].width(Length::Fill).height(Length::Fill);
    column = if mounted {
        column.push(chrome::top(player, alpha))
    } else {
        // Hold the space, so the notices do not jump when the chrome fades.
        column.push(Space::new().height(Length::Fixed(TOP_STRIP)))
    };
    column = column.push(notices_and_panels(player));
    column = column.push(Space::new().width(Length::Fill).height(Length::Fill));
    if mounted && playing {
        column = column.push(chrome::bottom(player, alpha));
    }
    layers = layers.push(column);

    if let Some(at) = player.resume_offer {
        layers = layers.push(panels::resume(player, at));
    }
    if let Some(typed) = &player.location_input {
        layers = layers.push(panels::location(typed));
    }
    if let Some(typed) = &player.languages_input {
        layers = layers.push(panels::languages(typed));
    }
    if player.drop_hover {
        layers = layers.push(panels::drop_target());
    }
    if let Some(label) = player.osd_label() {
        layers = layers.push(panels::osd(label));
    }
    // Topmost, so an edge is an edge whatever is drawn under it.
    if !player.fullscreen {
        layers = layers.push(chrome::resize_edges());
    }
    layers.into()
}

/// The notices and whichever panels are open, under the top corners.
fn notices_and_panels(player: &Player) -> Element<'_, Message> {
    let mut stack = column![].spacing(8).width(Length::Fill);
    for (index, notice) in player.notices.iter().enumerate() {
        stack = stack.push(panels::toast(index, notice));
    }
    if player.show_shortcuts {
        stack = stack.push(panels::shortcuts());
    }
    if player.show_about {
        stack = stack.push(panels::about());
    }
    if player.accounts.open {
        stack = stack.push(panels::accounts(player));
    }
    if player.following.open && player.twitch.is_some() {
        stack = stack.push(panels::following(player));
    }
    if player.show_stats {
        stack = stack.push(panels::stats(player));
    }
    if player.show_playlist {
        stack = stack.push(panels::playlist(player));
    }
    container(stack)
        .padding([0, 12])
        .max_width(720)
        .width(Length::Fill)
        .into()
}

/// The subtitles on screen (#279).
///
/// Bottom-centred over the picture, in a translucent box so they stay
/// legible over a bright frame. Drawn with Iced's own text stack rather than
/// rasterised into the video: text shaped at the window's real scale stays
/// crisp at any size, and the engine's job is timed text, not pixels.
pub fn subtitles(player: &Player) -> Element<'_, Message> {
    let mut lines = column![].spacing(4).align_x(Alignment::Center);
    for cue in &player.cues {
        lines = lines.push(
            container(
                iced::widget::text(cue.text.clone())
                    .size(player.subtitle_size)
                    .align_x(Alignment::Center),
            )
            .padding([4, 10])
            .style(|_: &iced::Theme| {
                container::background(iced::Color::from_rgba(0.0, 0.0, 0.0, 0.6))
                    .border(iced::border::rounded(4))
                    .color(iced::Color::WHITE)
            }),
        );
    }

    // Clear of the bottom bar when it is up, near the bottom when it is not —
    // a cue hidden behind the seek bar is the same as no cue.
    let bottom = if player.chrome_alpha() > 0.0 {
        chrome::bottom_clearance(player)
    } else {
        40.0
    };
    container(lines)
        .width(Length::Fill)
        .height(Length::Fill)
        .padding(iced::Padding::new(0.0).bottom(bottom))
        .align_x(Alignment::Center)
        .align_y(Alignment::End)
        .into()
}

/// `value`'s first line, cut to `room` characters.
fn short(value: &str, room: usize) -> String {
    let line = value.lines().next().unwrap_or_default();
    if line.chars().count() <= room {
        return line.to_string();
    }
    let cut: String = line.chars().take(room.saturating_sub(1)).collect();
    format!("{}…", cut.trim_end())
}

#[cfg(test)]
mod tests {
    use super::short;

    #[test]
    fn a_value_stays_on_its_line() {
        assert_eq!(short("English", 24), "English");
        assert_eq!(short("HDA Intel PCH\nHDMI Audio", 24), "HDA Intel PCH");
        let long = short("American English - original", 24);
        assert_eq!(long, "American English - orig…");
        assert_eq!(short(&"é".repeat(25), 24).chars().count(), 24);
    }
}
