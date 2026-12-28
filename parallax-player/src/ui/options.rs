//! The ⚙ menu: a short list of what can be chosen, naming what is in force,
//! and a page behind each entry (#933).
//!
//! It was one scrolling list of everything, which a dubbed YouTube video's
//! two dozen languages, its subtitles and a sound card's dozen outputs had
//! outgrown. A long page is cut short too: it opens on what this viewer is
//! likely to want, and a row at its end opens the whole of it.

use iced::widget::{Space, button, column, container, row, scrollable, text};
use iced::{Alignment, Element, Length};
use parallax::elements::AlsaDeviceInfo;
use parallax::elements::streaming::HlsRenditionInfo;

use super::menus::{Rows, choice, cursor, item, separator, speed_label, ticked};
use super::{icons, short, style, timecode};
use crate::engine::TrackKind;
use crate::playlist::Shown;
use crate::sidecar::Subtitle;
use crate::stream::same_language;
use crate::{Menu, Message, Page, Player, SPEEDS, chapters};

/// The scrolling list of the ⚙ menu, so the keyboard's row can be brought
/// into view.
pub const OPTIONS_LIST: iced::widget::Id = iced::widget::Id::new("options-menu");

/// A page is cut short only when that hides at least this many entries: a
/// row that stands for one or two others is longer than they are.
const WORTH_FOLDING: usize = 3;

/// One thing a page offers.
struct Offer {
    label: String,
    /// In force now.
    selected: bool,
    message: Message,
    /// Shown before the page is unfolded.
    first: bool,
}

/// `offers` as a page shows them, and how many it leaves behind its last
/// row. What is in force is never left there. All of them when `all` was
/// asked for, or when leaving some out would save nothing.
fn fold(offers: Vec<Offer>, all: bool) -> (Vec<Offer>, usize) {
    let wanted = |offer: &Offer| offer.first || offer.selected;
    let hidden = offers.iter().filter(|offer| !wanted(offer)).count();
    if all || hidden < WORTH_FOLDING || !offers.iter().any(|offer| offer.first) {
        return (offers, 0);
    }
    (offers.into_iter().filter(wanted).collect(), hidden)
}

/// A stream's audio renditions: the original first, then the viewer's
/// languages in their order, then the rest as the playlist lists them. In
/// none of the viewer's, no part of the list is theirs to open on.
fn rendition_offers(
    renditions: &[HlsRenditionInfo],
    original: Option<&str>,
    languages: &[String],
) -> Vec<Offer> {
    let language = |rendition: &HlsRenditionInfo| rendition.language.clone().unwrap_or_default();
    // The original's own tag (`en-US`), else its language.
    let is_original = |rendition: &HlsRenditionInfo| {
        original.is_some_and(|original| {
            let exact = |r: &HlsRenditionInfo| language(r).eq_ignore_ascii_case(original);
            exact(rendition)
                || (!renditions.iter().any(exact) && same_language(&language(rendition), original))
        })
    };
    let rank = |rendition: &HlsRenditionInfo| {
        if is_original(rendition) {
            return 0;
        }
        languages
            .iter()
            .position(|tag| same_language(tag, &language(rendition)))
            .map_or(usize::MAX, |at| at + 1)
    };
    let any_theirs = renditions.iter().any(|rendition| {
        let language = language(rendition);
        languages.iter().any(|tag| same_language(tag, &language))
    });
    let mut ordered: Vec<&HlsRenditionInfo> = renditions.iter().collect();
    ordered.sort_by_key(|rendition| rank(rendition));
    ordered
        .into_iter()
        .map(|rendition| Offer {
            label: rendition.name.clone(),
            selected: rendition.selected,
            message: Message::SelectAudio(rendition.name.clone()),
            first: any_theirs && rank(rendition) != usize::MAX,
        })
        .collect()
}

/// Whether an ALSA output is one layout of a card, or a way past the sound
/// server, rather than a device: a card lists a dozen of them.
fn is_variant(name: &str) -> bool {
    let kind = name.split(':').next().unwrap_or_default();
    kind.starts_with("surround")
        || matches!(
            kind,
            "front" | "rear" | "center_lfe" | "side" | "hw" | "plughw" | "dmix" | "usbstream"
        )
}

/// What an output is called: ALSA's description, whose second line says
/// which use of the card it is, else its name.
fn device_label(device: &AlsaDeviceInfo) -> &str {
    match device.description.is_empty() {
        true => &device.name,
        false => &device.description,
    }
}

/// The audio outputs, each name once: ALSA lists `default` twice where a
/// sound server has set one of its own.
fn device_offers(devices: &[AlsaDeviceInfo], current: &str) -> Vec<Offer> {
    let mut seen = std::collections::HashSet::new();
    devices
        .iter()
        .filter(|device| seen.insert(device.name.as_str()))
        .map(|device| Offer {
            label: device_label(device).to_string(),
            selected: device.name == current,
            message: Message::AudioDevice(device.name.clone()),
            first: !is_variant(&device.name),
        })
        .collect()
}

impl Player {
    /// What the Quality page offers: a network stream's variants (#350), or
    /// a clip's files (#504). Nothing when there is no choice.
    fn quality_offers(&self) -> Vec<Offer> {
        let qualities = self.qualities();
        if qualities.len() < 2 {
            return Vec::new();
        }
        // "Auto" is the best there is, and is where a choice is undone. It
        // names what it turned out to be while it is the one in force.
        let auto = self.quality_is_auto();
        let playing = qualities.iter().find(|quality| quality.playing);
        let first = Offer {
            label: match playing {
                Some(quality) if auto => format!("Auto ({})", quality.name),
                _ => "Auto".into(),
            },
            selected: auto,
            message: Message::SelectQuality(None),
            first: true,
        };
        let each = qualities.iter().map(|quality| Offer {
            label: match quality.height {
                Some(height) if !quality.name.contains(&height.to_string()) => {
                    format!("{} ({height}p)", quality.name)
                }
                _ => quality.name.clone(),
            },
            selected: !auto && quality.playing,
            message: Message::SelectQuality(Some(quality.name.clone())),
            first: true,
        });
        std::iter::once(first).chain(each).collect()
    }

    /// What the Audio page offers: a stream's renditions, or a file's
    /// tracks. Nothing when there is no choice.
    fn audio_offers(&self) -> Vec<Offer> {
        let renditions = self.audio_renditions();
        if renditions.len() >= 2 {
            let original = self
                .playlist
                .current_entry()
                .and_then(|entry| entry.about.language.as_deref());
            return rendition_offers(renditions, original, &self.stream.languages);
        }
        let tracks: Vec<Offer> = self
            .tracks(TrackKind::Audio)
            .map(|track| Offer {
                label: track.label.clone(),
                selected: self
                    .options
                    .audio_track
                    .map_or(track.selected, |id| id == track.id),
                message: Message::SelectTrack(TrackKind::Audio, track.id),
                first: true,
            })
            .collect();
        if tracks.len() >= 2 {
            tracks
        } else {
            Vec::new()
        }
    }

    /// What the Subtitles page offers, besides Off: what the player says is
    /// there, the ones in the viewer's languages before the fold.
    fn subtitle_offers(&self) -> Vec<Offer> {
        let on = self.subtitles_on();
        self.subtitles_offered()
            .into_iter()
            .map(|shown| Offer {
                label: self.subtitle_label(&shown),
                selected: on.as_ref() == Some(&shown),
                first: match &shown {
                    Shown::Own(Subtitle::Caption(id)) => self
                        .captions()
                        .into_iter()
                        .find(|caption| caption.id == *id)
                        .is_some_and(|caption| self.understands(&caption.language)),
                    _ => true,
                },
                message: Player::show_subtitles(shown),
            })
            .collect()
    }

    /// What the Audio Output page offers. Nothing when there is no sound,
    /// or no choice.
    fn output_offers(&self) -> Vec<Offer> {
        if !self.has_audio() {
            return Vec::new();
        }
        let offers = device_offers(&self.audio_devices, &self.options.audio_device);
        if offers.len() >= 2 {
            offers
        } else {
            Vec::new()
        }
    }
}

/// What the ⚙ button opens, on `page`.
pub fn options(player: &Player, page: Page) -> Element<'_, Message> {
    let mut rows = Rows::new(cursor(player, Menu::Options(page)));
    options_rows(player, page, &mut rows)
}

/// A page of the ⚙ menu, counting its keyboard rows into `rows`.
///
/// Two things are drawn and not rows: a page's heading, which goes back as
/// ← does, and the text size, whose two buttons have keys (`+`, `-`).
pub(super) fn options_rows<'a>(
    player: &'a Player,
    page: Page,
    rows: &mut Rows,
) -> Element<'a, Message> {
    let list = match page {
        Page::Root => root(player, rows),
        Page::Chapters => chapter_list(player, rows),
        Page::Speed => speeds(player, rows),
        Page::Quality => choices(rows, player.quality_offers()),
        Page::Audio { all } => {
            let (offers, more) = fold(player.audio_offers(), all);
            let mut list = choices(rows, offers).push(separator());
            if more > 0 {
                let label = format!("More Languages ({more})");
                list = list.push(opens(rows, label, None, Page::Audio { all: true }));
            }
            list.push(languages(rows))
        }
        Page::Subtitles { all } => subtitles(player, all, rows),
        Page::Output { all } => {
            let (offers, more) = fold(player.output_offers(), all);
            let mut list = choices(rows, offers);
            if more > 0 {
                let label = format!("More Outputs ({more})");
                let row = opens(rows, label, None, Page::Output { all: true });
                list = list.push(separator()).push(row);
            }
            list
        }
    };

    let mut card = column![].spacing(2);
    if let Some(parent) = page.parent() {
        let back = button(
            row![
                style::icon(&icons::CHEVRON_LEFT, 18.0, iced::Color::WHITE),
                text(title(page)).size(14).font(super::chrome::BOLD),
            ]
            .spacing(6)
            .align_y(Alignment::Center),
        )
        .width(Length::Fill)
        .padding([6, 6])
        .style(style::menu_row(false))
        .on_press(Message::OpenPage(parent));
        card = card.push(back).push(separator());
    }
    card = card.push(scrollable(list).id(OPTIONS_LIST).height(Length::Shrink));

    container(card)
        .padding(6)
        .width(Length::Fixed(300.0))
        .max_height(440)
        .style(style::popover)
        .into()
}

/// What a page is headed with, and the first page's row for it says.
fn title(page: Page) -> &'static str {
    match page {
        Page::Root => "Playback Options",
        Page::Chapters => "Chapters",
        Page::Speed => "Speed",
        Page::Quality => "Quality",
        Page::Audio { .. } => "Audio",
        Page::Subtitles { .. } => "Subtitles",
        Page::Output { .. } => "Audio Output",
    }
}

type Column<'a> = iced::widget::Column<'a, Message>;

/// The first page: a row for each thing there is a choice of.
fn root<'a>(player: &'a Player, rows: &mut Rows) -> Column<'a> {
    let in_force = |offers: Vec<Offer>| {
        offers
            .into_iter()
            .find(|offer| offer.selected)
            .map(|offer| offer.label)
    };
    let mut pages = Vec::new();
    if player.chapters().len() >= 2 {
        let now = player.chapter_now();
        let name = now.map(|index| chapters::name(player.chapters(), index));
        pages.push((Page::Chapters, name));
    }
    pages.push((Page::Speed, Some(speed_label(player.speed))));
    let quality = player.quality_offers();
    if !quality.is_empty() {
        pages.push((Page::Quality, in_force(quality)));
    }
    let audio = player.audio_offers();
    if !audio.is_empty() {
        pages.push((Page::Audio { all: false }, in_force(audio)));
    }
    // Always there for a film: "Load from File…" has to be reachable for
    // one that has no subtitles of its own (#316).
    if player.source().is_some() {
        let on = player.subtitles_on();
        let label = on.map_or("Off".into(), |on| player.subtitle_label(&on));
        pages.push((Page::Subtitles { all: false }, Some(label)));
    }
    let output = player.output_offers();
    if !output.is_empty() {
        // One given on the command line may be on no list.
        let device = in_force(output).unwrap_or_else(|| player.options.audio_device.clone());
        pages.push((Page::Output { all: false }, Some(device)));
    }
    let mut list = column![].spacing(2);
    for (page, value) in pages {
        list = list.push(opens(rows, title(page).into(), value, page));
    }
    // It decides what the next video opens in, so it is set before one is
    // too, when neither page that has it is there.
    if player.source().is_none() {
        list = list.push(separator()).push(languages(rows));
    }
    list
}

/// The chapters by their start. Choosing the one playing starts it again.
fn chapter_list<'a>(player: &'a Player, rows: &mut Rows) -> Column<'a> {
    let now = player.chapter_now();
    let mut list = column![].spacing(2);
    for (index, chapter) in player.chapters().iter().enumerate() {
        let start = timecode(chapter.start, player.duration());
        let name = chapters::name(player.chapters(), index);
        list = list.push(ticked(
            rows,
            // On one line, for the scroll to count rows of one height.
            format!("{start}  {}", short(&name, 28)),
            now == Some(index),
            Message::FromMenu(Box::new(Message::ToChapter(index))),
        ));
    }
    list
}

fn speeds<'a>(player: &'a Player, rows: &mut Rows) -> Column<'a> {
    let mut rates = SPEEDS;
    rates.sort_by(f64::total_cmp);
    let mut list = column![].spacing(2);
    for rate in rates {
        list = list.push(choice(
            rows,
            speed_label(rate),
            (player.speed - rate).abs() < 1e-6,
            Message::SpeedTo(rate),
        ));
    }
    // Said before a speed is chosen, because choosing one closes the menu.
    // Audio is muted away from 1x — `AlsaSink` plays at the hardware rate and
    // this tree has no pitch-preserving time-stretch — so say so rather than
    // leave the user wondering whether the sound broke.
    if player.has_audio() {
        list = list.push(
            container(
                text("Sound is muted away from 1.0×")
                    .size(12)
                    .color(style::white(0.6)),
            )
            .padding([4, 8]),
        );
    }
    list
}

fn subtitles<'a>(player: &'a Player, all: bool, rows: &mut Rows) -> Column<'a> {
    let off = Offer {
        label: "Off".into(),
        selected: player.subtitles_on().is_none(),
        message: Message::TrackOff(TrackKind::Subtitle),
        first: true,
    };
    let (offers, more) = fold(player.subtitle_offers(), all);
    let mut list = choices(rows, std::iter::once(off).chain(offers).collect()).push(separator());
    if more > 0 {
        let label = format!("More Languages ({more})");
        list = list.push(opens(rows, label, None, Page::Subtitles { all: true }));
    }
    let size = row![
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
    .padding([4, 10]);
    list.push(item(
        rows,
        "Load from File…",
        "",
        Some(Message::LoadSubtitles),
    ))
    .push(languages(rows))
    .push(size)
}

/// Where the viewer says which languages come first here (#929).
fn languages<'a>(rows: &mut Rows) -> Element<'a, Message> {
    item(
        rows,
        "Languages I Understand…",
        "",
        Some(Message::EditLanguages),
    )
}

fn choices<'a>(rows: &mut Rows, offers: Vec<Offer>) -> Column<'a> {
    let mut list = column![].spacing(2);
    for offer in offers {
        list = list.push(choice(rows, offer.label, offer.selected, offer.message));
    }
    list
}

/// A row that opens `page`, with what is in force there.
fn opens<'a>(
    rows: &mut Rows,
    label: String,
    value: Option<String>,
    page: Page,
) -> Element<'a, Message> {
    let action = Message::OpenPage(page);
    let focused = rows.row(action.clone());
    button(
        row![
            text(label).size(14),
            Space::new().width(Length::Fill),
            text(short(&value.unwrap_or_default(), 24))
                .size(13)
                .color(style::white(0.6)),
            style::icon(&icons::CHEVRON_RIGHT, 18.0, style::white(0.6)),
        ]
        .spacing(4)
        .align_y(Alignment::Center),
    )
    .width(Length::Fill)
    .padding([7, 10])
    .style(style::menu_row(focused))
    .on_press(action)
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rendition(name: &str, language: &str, selected: bool) -> HlsRenditionInfo {
        HlsRenditionInfo {
            name: name.into(),
            language: Some(language.into()),
            group: "234".into(),
            selected,
        }
    }

    fn labels(offers: &[Offer]) -> Vec<&str> {
        offers.iter().map(|offer| offer.label.as_str()).collect()
    }

    /// A dubbed video opens on the original and the viewer's languages, and
    /// on the one playing whatever it is.
    #[test]
    fn a_dubbed_videos_languages_are_folded() {
        let dubs = [
            rendition("Arabic", "ar", false),
            rendition("German", "de", false),
            rendition("Spanish", "es", true),
            rendition("French", "fr", false),
            rendition("Hindi", "hi", false),
            rendition("American English - original", "en-US", false),
        ];
        let offers = |languages: &[&str], original| {
            let languages: Vec<String> = languages.iter().map(|l| l.to_string()).collect();
            rendition_offers(&dubs, original, &languages)
        };
        let (shown, more) = fold(offers(&["fr", "en"], Some("en-US")), false);
        assert_eq!(
            labels(&shown),
            ["American English - original", "French", "Spanish"]
        );
        assert_eq!(more, 3);
        let (shown, more) = fold(offers(&["fr", "en"], Some("en-US")), true);
        assert_eq!((shown.len(), more), (6, 0), "unfolded, all of them");
        // Its service gave the language and not the region.
        assert_eq!(
            labels(&offers(&[], Some("en")))[0],
            "American English - original"
        );
        // None the viewer understands: nothing is hidden, whether or not
        // the original is known.
        for original in [None, Some("en-US")] {
            let (shown, more) = fold(offers(&["sv"], original), false);
            assert_eq!((shown.len(), more), (6, 0));
        }
        // Three of six are theirs, two more hidden would not be worth it.
        let (shown, more) = fold(offers(&["ar", "de", "fr"], None), false);
        assert_eq!((shown.len(), more), (6, 0));
    }

    /// A card's layouts are folded, its real outputs are not, and a device
    /// ALSA lists twice is offered once.
    #[test]
    fn a_cards_layouts_are_folded() {
        let device = |name: &str, description: &str| AlsaDeviceInfo {
            name: name.into(),
            description: description.into(),
            is_capture: false,
            is_playback: true,
        };
        let devices = [
            device("default", "Default Audio Device"),
            device("pipewire", ""),
            device("default", "Default ALSA Output"),
            device("sysdefault:CARD=PCH", "HDA Intel PCH"),
            device("front:CARD=PCH,DEV=0", "Front"),
            device("surround40:CARD=PCH,DEV=0", "4.0"),
            device("surround51:CARD=PCH,DEV=0", "5.1"),
            device("surround71:CARD=PCH,DEV=0", "7.1"),
            device("hdmi:CARD=PCH,DEV=0", "HDMI 0"),
        ];
        let (shown, more) = fold(device_offers(&devices, "default"), false);
        assert_eq!(
            labels(&shown),
            [
                "Default Audio Device",
                "pipewire",
                "HDA Intel PCH",
                "HDMI 0"
            ]
        );
        assert_eq!(more, 4);
        // The one in use is on the page, layout or not.
        let (shown, more) = fold(device_offers(&devices, "surround51:CARD=PCH,DEV=0"), false);
        assert!(labels(&shown).contains(&"5.1"));
        assert_eq!(more, 3);
    }
}
