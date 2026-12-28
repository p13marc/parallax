//! The chrome over the video: the corners, the centre transport, the bottom
//! bar, and the window's own edges.
//!
//! The layout is GNOME Showtime's: a fullscreen toggle top-left, the main
//! menu (and a close button, the window being borderless) top-right; −10 s,
//! play/pause and +10 s in the middle; and at the bottom the title with the
//! repeat, volume and options buttons, a full-width seek bar, and the two
//! times under it.

use iced::widget::{
    Button, Space, button, center, column, container, image, mouse_area, row, sensor, slider, svg,
    text, tooltip,
};
use iced::window::Direction;
use iced::{Alignment, Element, Font, Length, font, mouse};

use parallax::clock::ClockTime;

use super::{icons, keys, menus, options, short, style, timecode};
use crate::engine::TrackKind;
use crate::playlist::Repeat;
use crate::{Menu, Message, Page, Player, thumbnail};

/// The height of the band across the top that drags the window.
pub const TOP_STRIP: f32 = 56.0;

/// An icon button's footprint: the icon plus its padding on both sides.
const BUTTON: f32 = ICON + 2.0 * PAD;
const ICON: f32 = 20.0;
const PAD: f32 = 8.0;
/// Between the buttons of one group.
const GAP: f32 = 4.0;

/// The title face: the system sans, bold.
pub(super) const BOLD: Font = Font {
    weight: font::Weight::Bold,
    ..Font::DEFAULT
};

/// A small round icon button over the video.
fn icon_button<'a>(
    handle: &svg::Handle,
    alpha: f32,
    toggled: bool,
    message: Message,
) -> Button<'a, Message> {
    button(style::icon(handle, ICON, style::white(alpha)))
        .padding(PAD)
        .style(style::osd_button(alpha, toggled))
        .on_press(message)
}

/// `content` with a label that shows on hover (#325): every icon button
/// has one, because an icon is a guess and its key is otherwise only on the
/// shortcuts sheet. Above the bottom bar, below the top one.
fn tip<'a>(
    content: impl Into<Element<'a, Message>>,
    label: impl text::IntoFragment<'a>,
    position: tooltip::Position,
) -> Element<'a, Message> {
    tooltip(
        content,
        container(text(label).size(13))
            .padding([4, 8])
            .style(style::popover),
        position,
    )
    .gap(6)
    .into()
}

/// The darkening behind the corners and the bottom bar, which is what keeps
/// white chrome legible over a bright frame.
pub fn shade<'a>(alpha: f32) -> Element<'a, Message> {
    column![
        container(Space::new().width(Length::Fill).height(Length::Fill))
            .width(Length::Fill)
            .height(Length::Fixed(110.0))
            .style(style::shade_top(alpha)),
        Space::new().width(Length::Fill).height(Length::Fill),
        container(Space::new().width(Length::Fill).height(Length::Fill))
            .width(Length::Fill)
            .height(Length::Fixed(240.0))
            .style(style::shade_bottom(alpha)),
    ]
    .into()
}

/// −10 s, play/pause, +10 s, in the middle of the picture.
pub fn centre(player: &Player, alpha: f32) -> Element<'_, Message> {
    let (play, play_label) = if player.paused {
        (&icons::PLAY, "Play (Space)")
    } else {
        (&icons::PAUSE, "Pause (Space)")
    };
    let skip = |handle: &svg::Handle, message, label| {
        tip(
            button(style::icon(handle, 30.0, style::white(alpha)))
                .padding(12)
                .style(style::centre_button(alpha))
                .on_press(message),
            label,
            tooltip::Position::Bottom,
        )
    };
    center(
        row![
            skip(
                &icons::REPLAY_10,
                Message::SeekBy(-10),
                "Back 10 seconds (←)"
            ),
            tip(
                button(style::icon(play, 44.0, style::white(alpha)))
                    .padding(16)
                    .style(style::centre_button(alpha))
                    .on_press(Message::TogglePause),
                play_label,
                tooltip::Position::Bottom,
            ),
            skip(
                &icons::FORWARD_10,
                Message::SeekBy(10),
                "Forward 10 seconds (→)"
            ),
        ]
        .spacing(28)
        .align_y(Alignment::Center),
    )
    .into()
}

/// The band across the top: fullscreen on the left, the main menu and close
/// on the right, and — while windowed — a handle that drags the window.
///
/// The window is borderless (Showtime's look), so this band *is* the title
/// bar: press to move, double-click to maximise, right-click for the
/// compositor's window menu.
pub fn top(player: &Player, alpha: f32) -> Element<'_, Message> {
    let playing = player.engine.is_some();
    let windowed = !player.fullscreen;

    let below = tooltip::Position::Bottom;
    let mut left = row![].spacing(GAP);
    if playing {
        let (handle, label) = if player.fullscreen {
            (&icons::FULLSCREEN_EXIT, "Leave fullscreen (Esc)")
        } else {
            (&icons::FULLSCREEN, "Fullscreen (F)")
        };
        left = left.push(tip(
            icon_button(handle, alpha, false, Message::ToggleFullscreen),
            label,
            below,
        ));
    }

    let mut right = row![tip(
        icon_button(
            &icons::MENU,
            alpha,
            player.menu == Some(Menu::Main),
            Message::OpenMenu(Menu::Main),
        ),
        "Menu",
        below,
    )]
    .spacing(GAP);
    if windowed {
        right = right.push(tip(
            icon_button(&icons::CLOSE, alpha, false, Message::Quit),
            "Quit (Q)",
            below,
        ));
    }

    let bar = container(
        row![left, Space::new().width(Length::Fill), right]
            .align_y(Alignment::Center)
            .padding(10),
    )
    .width(Length::Fill)
    .height(Length::Fixed(TOP_STRIP));

    let bar: Element<'_, Message> = if windowed {
        mouse_area(bar)
            .on_press(Message::WindowDrag)
            .on_double_click(Message::ToggleMaximize)
            .on_right_press(Message::WindowMenu)
            .into()
    } else {
        bar.into()
    };

    let mut strip = column![bar];
    if player.menu == Some(Menu::Window) {
        // Under the title band it was asked for on, at its near end.
        strip = strip.push(
            row![
                Space::new().width(Length::Fixed(10.0 + BUTTON + GAP)),
                menus::window(player),
                Space::new().width(Length::Fill),
            ]
            .padding(iced::Padding::ZERO.top(-4.0)),
        );
    }
    if player.menu == Some(Menu::Main) {
        // Under the menu button: its right edge sits one close button (and a
        // gap) in from the strip's padding while windowed.
        let inset = 10.0 + if windowed { BUTTON + GAP } else { 0.0 };
        strip = strip.push(
            row![
                Space::new().width(Length::Fill),
                menus::main(player),
                Space::new().width(Length::Fixed(inset)),
            ]
            .padding(iced::Padding::ZERO.top(-4.0)),
        );
    }
    strip.into()
}

/// The margin around the bottom bar: Showtime's 12 px, growing to 24 px once
/// the window is wide enough to spare it.
fn margin(player: &Player) -> f32 {
    if player.window_size.width >= 550.0 {
        24.0
    } else {
        12.0
    }
}

/// How far up from the bottom the bar reaches, for the subtitles to clear.
pub fn bottom_clearance(player: &Player) -> f32 {
    margin(player) + 112.0
}

/// The bottom bar: title and buttons, the seek bar, the two times.
pub fn bottom(player: &Player, alpha: f32) -> Element<'_, Message> {
    let duration = player.duration();
    let shown = player.shown_ns();

    let mut bar = column![].spacing(6).width(Length::Fill);

    // Popovers open upwards from the buttons that own them, and growing the
    // bar upwards moves nothing that is already on screen.
    match player.menu {
        Some(Menu::Options(page)) => {
            bar = bar.push(row![
                Space::new().width(Length::Fill),
                options::options(player, page)
            ]);
        }
        Some(Menu::Volume) => {
            // Over its own button, which ⚙ and perhaps subtitles follow.
            let after = if has_subtitles(player) { 2.0 } else { 1.0 };
            bar = bar.push(row![
                Space::new().width(Length::Fill),
                menus::volume(player),
                Space::new().width(Length::Fixed(after * (BUTTON + GAP))),
            ]);
        }
        _ => {}
    }

    // The seek preview (#282), over the point on the bar it was decoded for.
    // It sits in the bar's own column so its horizontal fraction is a
    // fraction of the seek bar, which spans the same width.
    if let Some(total) = duration.to_option()
        && let Some((fraction, preview)) = player.previews.showing(total.nanos())
    {
        bar = bar.push(preview_lane(fraction, preview, duration, player.chapters()));
    }

    bar = bar.push(title_row(player, alpha));
    let marks = crate::chapters::marks(player.chapters(), duration);
    bar = bar.push(scrubber(
        shown,
        duration,
        alpha,
        player.live_badge(),
        &marks,
    ));
    bar = bar.push(times(player, shown, duration, alpha));

    let bar = container(bar)
        .padding(iced::Padding::new(margin(player)).top(0.0))
        .max_width(1920)
        .width(Length::Fill);

    // Over the bar the chrome stays up, as in Showtime: reaching for the seek
    // bar must not race a timer. A press on its background is swallowed too,
    // so a near-miss on a button does not pause the film.
    mouse_area(container(bar).center_x(Length::Fill))
        .on_enter(Message::ChromeHover(true))
        .on_exit(Message::ChromeHover(false))
        .on_press(Message::Activity)
        .into()
}

/// Whether the bar has a subtitles button.
fn has_subtitles(player: &Player) -> bool {
    let sidecars = |entry: &crate::playlist::Entry| !entry.sidecars.is_empty();
    player.subtitles_on().is_some()
        || player.tracks(TrackKind::Subtitle).next().is_some()
        || !player.captions().is_empty()
        || player.playlist.current_entry().is_some_and(sidecars)
}

/// The title, then repeat, volume, subtitles and options.
fn title_row(player: &Player, alpha: f32) -> Element<'_, Message> {
    let title = container(
        text(player.media_title())
            .size(20)
            .font(BOLD)
            .color(style::white(alpha))
            .wrapping(text::Wrapping::None),
    )
    .width(Length::Fill)
    .clip(true)
    .padding(iced::Padding::ZERO.left(4.0));

    let repeat = player.playlist.repeat;
    let (handle, label) = match repeat {
        Repeat::Off => (&icons::REPEAT, "Repeat: off"),
        Repeat::All => (&icons::REPEAT, "Repeat: all"),
        Repeat::One => (&icons::REPEAT_ONE, "Repeat: this video"),
    };
    let on = repeat != Repeat::Off;
    // Off is dimmed rather than hidden: the button is how it gets turned on.
    let tint = if on {
        style::white(alpha)
    } else {
        style::white(0.55 * alpha)
    };
    let above = tooltip::Position::Top;
    let repeat_button = tip(
        button(style::icon(handle, ICON, tint))
            .padding(PAD)
            .style(style::osd_button(alpha, on))
            .on_press(Message::CycleRepeat),
        format!("{label} (R)"),
        above,
    );

    let mut row = row![title].spacing(GAP).align_y(Alignment::Center);

    // Previous and next, once there is a queue to move through (#325) —
    // dimmed, and inert, at whichever end the playlist is at.
    if player.playlist.entries().len() > 1 {
        let skip = |handle: &svg::Handle, message: Option<Message>, label| {
            let tint = style::white(if message.is_some() { 1.0 } else { 0.35 } * alpha);
            tip(
                button(style::icon(handle, ICON, tint))
                    .padding(PAD)
                    .style(style::osd_button(alpha, false))
                    .on_press_maybe(message),
                label,
                above,
            )
        };
        row = row.push(skip(
            &icons::SKIP_PREVIOUS,
            player.playlist.previous().map(|_| Message::Previous),
            "Previous file (B)",
        ));
        row = row.push(skip(
            &icons::SKIP_NEXT,
            player.playlist.next().map(|_| Message::Next),
            "Next file (N)",
        ));
    }
    row = row.push(repeat_button);

    if player.has_audio() {
        let handle = if player.muted {
            &icons::VOLUME_OFF
        } else if player.volume_db < -10.0 {
            &icons::VOLUME_DOWN
        } else {
            &icons::VOLUME_UP
        };
        row = row.push(tip(
            icon_button(
                handle,
                alpha,
                player.menu == Some(Menu::Volume),
                Message::OpenMenu(Menu::Volume),
            ),
            "Volume (↑ ↓, M mutes)",
            above,
        ));
    }
    // Where there are any (#933): on is lit, off is dimmed, as repeat is.
    if has_subtitles(player) {
        let on = player.subtitles_on();
        let label = match &on {
            Some(on) => format!("Subtitles: {} (J: the next)", player.subtitle_label(on)),
            None => "Subtitles: off (J)".into(),
        };
        let tint = style::white(if on.is_some() { 1.0 } else { 0.55 } * alpha);
        row = row.push(tip(
            button(style::icon(&icons::SUBTITLES, ICON, tint))
                .padding(PAD)
                .style(style::osd_button(alpha, on.is_some()))
                .on_press(Message::ToggleSubtitles),
            label,
            above,
        ));
    }
    row.push(tip(
        icon_button(
            &icons::SETTINGS,
            alpha,
            matches!(player.menu, Some(Menu::Options(_))),
            Message::OpenMenu(Menu::Options(Page::Root)),
        ),
        "Playback options (Shift+F10)",
        above,
    ))
    .into()
}

/// The seek bar, measured so a hover can become a preview (#282).
fn scrubber<'a>(
    shown: u64,
    duration: ClockTime,
    alpha: f32,
    live: Option<String>,
    marks: &[u16],
) -> Element<'a, Message> {
    // A live stream has no bar to draw: there is no length to be a fraction
    // of, and nowhere to drag to. What stands there instead says so, and how
    // far behind the broadcaster the picture is (#350).
    if let Some(badge) = live {
        return container(text(badge).size(12).color(style::white(0.9 * alpha)))
            .padding([0, 4])
            .width(Length::Fill)
            .into();
    }
    match duration.to_option() {
        Some(total) if total.nanos() > 0 => {
            let fraction = (shown as f64 / total.nanos() as f64).clamp(0.0, 1.0) as f32;
            let bar = slider(0.0..=1.0f32, fraction, Message::SeekTo)
                .step(0.0005f32)
                .width(Length::Fill)
                .height(18)
                .style(style::rail(alpha));

            // The bar is `Length::Fill` and `MouseArea::on_move` reports a
            // widget-local point with no size, so an x offset cannot become a
            // fraction of the file without measuring the widget. The `Sensor`
            // is that measurement, and it costs nothing while the width is
            // not changing.
            // ↑/↓ over the bar are still the volume (#325): see `keys`.
            // Chapters (#327), drawn under the bar so the bar still takes
            // every press: a mark is something to aim at, not to click.
            let bar: Element<'a, Message> = if marks.is_empty() {
                keys::without_arrows(bar)
            } else {
                iced::widget::stack![chapter_marks(marks, alpha), keys::without_arrows(bar)].into()
            };
            sensor(
                mouse_area(bar)
                    .on_move(|p| Message::ScrubHover(p.x))
                    .on_exit(Message::ScrubLeave),
            )
            .on_show(Message::ScrubberSized)
            .on_resize(Message::ScrubberSized)
            .on_hide(Message::ScrubLeave)
            .into()
        }
        // No duration means the container never said — an MKV without one,
        // a transport stream. There is nothing to scrub against, so say so
        // rather than draw a bar that cannot mean anything.
        _ => container(
            text("unknown length")
                .size(12)
                .color(style::white(0.7 * alpha)),
        )
        .padding([0, 4])
        .width(Length::Fill)
        .into(),
    }
}

/// Elapsed on the left, with the chapter that is (#935); the length — or
/// what is left, on a click — on the right.
fn times(player: &Player, shown: u64, duration: ClockTime, alpha: f32) -> Element<'_, Message> {
    let elapsed = text(timecode(ClockTime::from_nanos(shown), duration))
        .size(13)
        .color(style::white(alpha));

    let end = match duration.to_option() {
        Some(total) if player.show_remaining => format!(
            "-{}",
            timecode(
                ClockTime::from_nanos(total.nanos().saturating_sub(shown)),
                duration
            )
        ),
        _ => timecode(duration, duration),
    };
    let end = button(text(end).size(13).color(style::white(alpha)))
        .padding([2, 4])
        .style(style::osd_text_button(alpha))
        .on_press(Message::ToggleRemaining);

    // A click on it opens the list of them, where there is one.
    let chapter: Element<'_, Message> = match crate::chapters::title_at(player.chapters(), shown) {
        Some(title) => container(
            button(
                text(format!("·  {title}"))
                    .size(13)
                    .color(style::white(0.8 * alpha))
                    .wrapping(text::Wrapping::None),
            )
            .padding([2, 4])
            .style(style::osd_text_button(alpha))
            .on_press_maybe(
                (player.chapters().len() >= 2)
                    .then_some(Message::OpenMenu(Menu::Options(Page::Chapters))),
            ),
        )
        .width(Length::Fill)
        .clip(true)
        .into(),
        None => Space::new().width(Length::Fill).into(),
    };

    row![container(elapsed).padding([2, 4]), chapter, end]
        .align_y(Alignment::Center)
        .into()
}

/// The chapter marks: short strokes across the rail, each at its share of
/// the bar's length.
fn chapter_marks<'a>(marks: &[u16], alpha: f32) -> Element<'a, Message> {
    /// The knob's radius at rest: the rail's two ends are that far in, so
    /// the marks are too.
    const INSET: f32 = 7.0;
    let mut strokes = row![].height(18).align_y(Alignment::Center);
    let mut last = 0u16;
    for &mark in marks {
        strokes = strokes
            .push(Space::new().width(Length::FillPortion((mark - last).max(1))))
            .push(container(Space::new().width(2).height(9)).style(move |_| {
                container::Style::default().background(style::white(0.75 * alpha))
            }));
        last = mark;
    }
    let rest = crate::chapters::PORTIONS.saturating_sub(last).max(1);
    strokes = strokes.push(Space::new().width(Length::FillPortion(rest)));
    container(strokes)
        .padding([0.0, INSET])
        .width(Length::Fill)
        .into()
}

/// What is at the point on the bar the cursor is over: the time, the chapter
/// if it has a name (#935), and the picture (#282) once there is one — which
/// for a stream there never is.
///
/// Positioned with two proportional spacers rather than absolute coordinates:
/// the picture's centre lands on the cursor in the middle of the bar and slides
/// to flush-left and flush-right at the ends, which is what every player does
/// and what keeps it on screen without any clamping arithmetic.
fn preview_lane<'a>(
    fraction: f32,
    preview: Option<&thumbnail::Preview>,
    duration: ClockTime,
    chapters: &[parallax::elements::demux::Chapter],
) -> Element<'a, Message> {
    /// Enough resolution that the picture tracks the cursor smoothly; the
    /// exact number does not matter, only that the two shares add to it.
    const PORTIONS: u16 = 1000;
    let left = (fraction * f32::from(PORTIONS))
        .round()
        .clamp(0.0, f32::from(PORTIONS)) as u16;

    // The picture's own time where there is one: it is where a click lands.
    let at = match preview {
        Some(preview) => preview.pts_ns,
        None => (f64::from(fraction) * duration.nanos() as f64) as u64,
    };
    let mut picture = column![].align_x(Alignment::Center).spacing(2);
    if let Some(preview) = preview {
        picture = picture.push(
            image(preview.handle.clone())
                .width(Length::Fixed(preview.width))
                .height(Length::Fixed(preview.height)),
        );
    }
    picture = picture.push(
        text(timecode(ClockTime::from_nanos(at), duration))
            .size(12)
            .color(style::white(1.0)),
    );
    if let Some(title) = crate::chapters::title_at(chapters, at) {
        picture = picture.push(text(short(title, 48)).size(12).color(style::white(0.8)));
    }

    row![
        Space::new().width(Length::FillPortion(left.max(1))),
        container(picture).padding(4).style(style::popover),
        Space::new().width(Length::FillPortion((PORTIONS - left).max(1))),
    ]
    .into()
}

/// The window's edges and corners, which resize it.
///
/// The window is borderless, so nothing else will: a compositor draws no
/// frame for a client that asked for none, and GNOME offers no invisible
/// resize border either. Each grip asks the compositor to start an
/// interactive resize from where the press landed.
pub fn resize_edges<'a>() -> Element<'a, Message> {
    const EDGE: f32 = 6.0;
    const CORNER: f32 = 16.0;

    fn grip<'a>(
        width: Length,
        height: Length,
        cursor: mouse::Interaction,
        direction: Direction,
    ) -> Element<'a, Message> {
        mouse_area(Space::new().width(width).height(height))
            .interaction(cursor)
            .on_press(Message::WindowResize(direction))
            .into()
    }

    use mouse::Interaction::{
        ResizingDiagonallyDown as Back, ResizingDiagonallyUp as Forward,
        ResizingHorizontally as Across, ResizingVertically as Upright,
    };
    let edge = Length::Fixed(EDGE);
    let corner = Length::Fixed(CORNER);
    let fill = Length::Fill;

    column![
        row![
            grip(corner, edge, Back, Direction::NorthWest),
            grip(fill, edge, Upright, Direction::North),
            grip(corner, edge, Forward, Direction::NorthEast),
        ],
        row![
            grip(edge, fill, Across, Direction::West),
            Space::new().width(fill).height(fill),
            grip(edge, fill, Across, Direction::East),
        ]
        .height(fill),
        row![
            grip(corner, edge, Forward, Direction::SouthWest),
            grip(fill, edge, Upright, Direction::South),
            grip(corner, edge, Back, Direction::SouthEast),
        ],
    ]
    .width(fill)
    .height(fill)
    .into()
}
