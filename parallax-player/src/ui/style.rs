//! The on-screen-display look: white on translucent black, faded as one.
//!
//! Iced has no opacity for a subtree, so every colour of the chrome takes the
//! chrome's `alpha` and fades itself. The whole chrome dims together because
//! every piece is handed the same number. Popovers and panels are not faded:
//! they only exist while the chrome is fully up.

use iced::widget::{Svg, button, container, slider, svg};
use iced::{Background, Border, Color, Degrees, Length, Shadow, Theme, Vector, border, gradient};

/// The accent the start page's button and the selected rows share — the
/// desktop's blue, which is what a GNOME-styled player is expected to wear.
pub const ACCENT: Color = Color::from_rgb8(0x35, 0x84, 0xe4);

/// White at `alpha`.
pub fn white(alpha: f32) -> Color {
    Color {
        a: alpha.clamp(0.0, 1.0),
        ..Color::WHITE
    }
}

/// Black at `alpha`.
pub fn black(alpha: f32) -> Color {
    Color {
        a: alpha.clamp(0.0, 1.0),
        ..Color::BLACK
    }
}

/// An icon, recoloured: the SVGs ship black and symbolic.
///
/// The colour filter replaces the icon's colour but keeps the SVG's own
/// alpha, so a translucent colour has to be split: the RGB goes to the
/// filter, the alpha to the widget's opacity — or a dimmed icon draws at
/// full strength, and the chrome's icons would never fade.
pub fn icon<'a>(handle: &svg::Handle, size: f32, color: Color) -> Svg<'a> {
    let opaque = Color { a: 1.0, ..color };
    svg(handle.clone())
        .width(Length::Fixed(size))
        .height(Length::Fixed(size))
        .opacity(color.a)
        .style(move |_, _| svg::Style {
            color: Some(opaque),
        })
}

/// A round icon button over the video: no fill until hovered, so the picture
/// shows through. `toggled` keeps a faint disc behind it, which is how the
/// repeat button says it is on without a second colour.
pub fn osd_button(alpha: f32, toggled: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_, status| {
        let disc = match status {
            button::Status::Hovered => 0.18,
            button::Status::Pressed => 0.28,
            _ if toggled => 0.14,
            _ => 0.0,
        };
        button::Style {
            background: (disc > 0.0).then(|| Background::Color(white(disc * alpha))),
            text_color: white(alpha),
            border: border::rounded(999),
            shadow: Shadow::default(),
            snap: true,
        }
    }
}

/// The big transport buttons in the middle of the picture. They sit on a
/// faint dark disc even at rest: they float over arbitrary video, and white on
/// a bright sky would otherwise vanish.
pub fn centre_button(alpha: f32) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_, status| {
        let disc = match status {
            button::Status::Hovered => 0.45,
            button::Status::Pressed => 0.6,
            _ => 0.28,
        };
        button::Style {
            background: Some(Background::Color(black(disc * alpha))),
            text_color: white(alpha),
            border: border::rounded(999),
            shadow: Shadow::default(),
            snap: true,
        }
    }
}

/// A flat, text-only button over the video — the end-time label.
pub fn osd_text_button(alpha: f32) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_, status| button::Style {
        background: matches!(status, button::Status::Hovered | button::Status::Pressed)
            .then(|| Background::Color(white(0.12 * alpha))),
        text_color: white(alpha),
        border: border::rounded(6),
        shadow: Shadow::default(),
        snap: true,
    }
}

/// One row in a popover menu.
pub fn menu_row(focused: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_, status| {
        let fill = match status {
            button::Status::Pressed => Some(white(0.14)),
            button::Status::Hovered => Some(white(0.08)),
            // The row the keyboard is on is lit as the row under the
            // pointer is: there is one way a menu says "this one".
            _ if focused => Some(white(0.08)),
            _ => None,
        };
        button::Style {
            background: fill.map(Background::Color),
            text_color: if matches!(status, button::Status::Disabled) {
                white(0.35)
            } else {
                Color::WHITE
            },
            border: border::rounded(6),
            shadow: Shadow::default(),
            snap: true,
        }
    }
}

/// One choice in a segmented row (the playback speeds).
pub fn segment(selected: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_, status| {
        let fill = match (selected, status) {
            (true, _) => Some(white(0.20)),
            (false, button::Status::Hovered) => Some(white(0.08)),
            (false, button::Status::Pressed) => Some(white(0.14)),
            _ => None,
        };
        button::Style {
            background: fill.map(Background::Color),
            text_color: Color::WHITE,
            border: border::rounded(8),
            shadow: Shadow::default(),
            snap: true,
        }
    }
}

/// A secondary button on a panel: a faint fill, so it reads as a button
/// over whatever the video is doing behind the panel.
pub fn flat(_: &Theme, status: button::Status) -> button::Style {
    let fill = match status {
        button::Status::Hovered => 0.18,
        button::Status::Pressed => 0.26,
        _ => 0.1,
    };
    button::Style {
        background: Some(Background::Color(white(fill))),
        text_color: Color::WHITE,
        border: border::rounded(8),
        shadow: Shadow::default(),
        snap: true,
    }
}

/// A panel button for a mode that is on: the accent, like the selected row.
pub fn selected(_: &Theme, status: button::Status) -> button::Style {
    let fill = match status {
        button::Status::Hovered | button::Status::Pressed => 0.85,
        _ => 0.7,
    };
    button::Style {
        background: Some(Background::Color(Color { a: fill, ..ACCENT })),
        text_color: Color::WHITE,
        border: border::rounded(8),
        shadow: Shadow::default(),
        snap: true,
    }
}

/// The start page's "Open…": a pill in the accent colour.
pub fn pill(_: &Theme, status: button::Status) -> button::Style {
    let lift = match status {
        button::Status::Hovered => 0.08,
        button::Status::Pressed => -0.06,
        _ => 0.0,
    };
    let base = ACCENT;
    button::Style {
        background: Some(Background::Color(Color::from_rgb(
            (base.r + lift).clamp(0.0, 1.0),
            (base.g + lift).clamp(0.0, 1.0),
            (base.b + lift).clamp(0.0, 1.0),
        ))),
        text_color: Color::WHITE,
        border: border::rounded(999),
        shadow: Shadow::default(),
        snap: true,
    }
}

/// A large tile over the video — "Resume" and "Start Again".
pub fn tile(_: &Theme, status: button::Status) -> button::Style {
    let fill = match status {
        button::Status::Hovered => 0.78,
        button::Status::Pressed => 0.9,
        _ => 0.62,
    };
    button::Style {
        background: Some(Background::Color(Color {
            a: fill,
            ..Color::from_rgb(0.12, 0.12, 0.13)
        })),
        text_color: Color::WHITE,
        border: border::rounded(16),
        shadow: Shadow::default(),
        snap: true,
    }
}

/// The seek bar and the volume slider: a thin white rail, a round knob.
pub fn rail(alpha: f32) -> impl Fn(&Theme, slider::Status) -> slider::Style {
    move |_, status| {
        let radius = match status {
            slider::Status::Hovered | slider::Status::Dragged => 8.0,
            slider::Status::Active => 7.0,
        };
        slider::Style {
            rail: slider::Rail {
                backgrounds: (white(alpha).into(), white(0.28 * alpha).into()),
                width: 4.0,
                border: border::rounded(2),
            },
            handle: slider::Handle {
                shape: slider::HandleShape::Circle { radius },
                background: white(alpha).into(),
                border_width: 0.0,
                border_color: Color::TRANSPARENT,
            },
        }
    }
}

/// A popover: a dark card with a soft shadow.
pub fn popover(_: &Theme) -> container::Style {
    container::Style {
        text_color: Some(Color::WHITE),
        background: Some(Background::Color(Color::from_rgb(0.16, 0.16, 0.18))),
        border: Border {
            color: white(0.08),
            width: 1.0,
            radius: 12.0.into(),
        },
        shadow: Shadow {
            color: black(0.45),
            offset: Vector::new(0.0, 4.0),
            blur_radius: 18.0,
        },
        snap: true,
    }
}

/// A panel over the video (statistics, queue, shortcuts): translucent, so
/// the picture is still there behind it.
pub fn panel(_: &Theme) -> container::Style {
    container::Style {
        text_color: Some(Color::WHITE),
        background: Some(Background::Color(Color {
            a: 0.9,
            ..Color::from_rgb(0.1, 0.1, 0.11)
        })),
        border: border::rounded(12),
        shadow: Shadow::default(),
        snap: true,
    }
}

/// A notice: a dark pill, or the danger colour for an error — the run is over
/// and that should not read like passing news.
pub fn toast(error: bool) -> impl Fn(&Theme) -> container::Style {
    move |theme| {
        let background = if error {
            theme.palette().danger
        } else {
            Color {
                a: 0.92,
                ..Color::from_rgb(0.13, 0.13, 0.14)
            }
        };
        container::Style {
            text_color: Some(Color::WHITE),
            background: Some(Background::Color(background)),
            border: border::rounded(12),
            shadow: Shadow::default(),
            snap: true,
        }
    }
}

/// The darkening behind the top corners: black fading to nothing downwards.
pub fn shade_top(alpha: f32) -> impl Fn(&Theme) -> container::Style {
    move |_| shade(alpha, 0.45, 0.0)
}

/// The darkening behind the bottom bar: nothing fading to black downwards.
pub fn shade_bottom(alpha: f32) -> impl Fn(&Theme) -> container::Style {
    move |_| shade(alpha, 0.0, 0.7)
}

/// A vertical gradient from `top` to `bottom` opacity of black. Iced measures
/// a linear gradient's angle from "upwards", so 180° runs top to bottom.
fn shade(alpha: f32, top: f32, bottom: f32) -> container::Style {
    let fill = gradient::Linear::new(Degrees(180.0))
        .add_stop(0.0, black(top * alpha))
        .add_stop(1.0, black(bottom * alpha));
    container::Style {
        background: Some(Background::Gradient(fill.into())),
        ..container::Style::default()
    }
}

/// The highlight while a file is dragged over the window.
pub fn drop_target(_: &Theme) -> container::Style {
    container::Style {
        text_color: Some(Color::WHITE),
        background: Some(Background::Color(Color {
            a: 0.92,
            ..Color::from_rgb(0.08, 0.08, 0.09)
        })),
        border: Border {
            color: Color { a: 0.9, ..ACCENT },
            width: 3.0,
            radius: 16.0.into(),
        },
        shadow: Shadow::default(),
        snap: true,
    }
}
