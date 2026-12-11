//! What a container says about a track: one vocabulary across containers.

/// What a container says about a track, beyond its codec (#278).
///
/// Both file demuxers used to carry a codec, a geometry and nothing else, so
/// a track picker had nothing to label a row with — no language, no title, no
/// idea which track the file itself considers the default. This is that, and
/// it is deliberately one type across containers: the two surfaces were
/// already asymmetric enough (`Mp4Demux` has `track(id)`, `MkvDemux` does
/// not) without a second vocabulary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackLabel {
    /// ISO-639 language code, when the container states one.
    ///
    /// MKV gives ISO-639-2 bibliographic (and a BCP-47 field that overrides
    /// it when present); MP4 packs a 5-bit-per-letter code into `mdhd`.
    /// `None` and `"und"` both mean the file did not say.
    pub language: Option<String>,
    /// Human-readable track name, when the container states one.
    pub name: Option<String>,
    /// The track the file considers the default for its type.
    pub default: bool,
    /// A track meant to be shown regardless of preference — foreign-dialogue
    /// subtitles, typically. MKV only; MP4 has no equivalent flag.
    pub forced: bool,
    /// Whether the track is enabled at all. A disabled track is present in
    /// the file and not meant to be played.
    pub enabled: bool,
}

impl Default for TrackLabel {
    fn default() -> Self {
        // Matches both containers' own defaults: a track with nothing said
        // about it is an ordinary, enabled, non-forced track.
        Self {
            language: None,
            name: None,
            default: false,
            forced: false,
            enabled: true,
        }
    }
}

impl TrackLabel {
    /// The language, with `"und"` normalised to "not stated".
    ///
    /// Both containers write `und` for "undetermined", which is information
    /// about the *encoder* rather than about the track. A picker showing
    /// "und" next to every row is worse than showing nothing.
    pub fn spoken_language(&self) -> Option<&str> {
        self.language
            .as_deref()
            .filter(|code| !code.is_empty() && *code != "und")
    }

    /// What to show for this track in a chooser.
    ///
    /// The name if there is one, else the language, else nothing — the caller
    /// falls back to the codec, which it knows and this does not.
    pub fn describe(&self) -> Option<String> {
        match (self.name.as_deref(), self.spoken_language()) {
            (Some(name), Some(language)) => Some(format!("{name} [{language}]")),
            (Some(name), None) => Some(name.to_string()),
            (None, Some(language)) => Some(language.to_string()),
            (None, None) => None,
        }
    }
}

/// A named point in a film (#327): what a container's chapter list holds.
///
/// One type across containers, like [`TrackLabel`]. Matroska's `Chapters`
/// and MP4's `chpl` both come to this; a list is in time order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chapter {
    /// Where it starts, in stream time.
    pub start: crate::clock::ClockTime,
    /// What the file calls it. Empty when the file gave it no name.
    pub title: String,
}

impl Chapter {
    /// The chapter `position` is in: the last one that has started. `None`
    /// before the first, and for a file with none.
    pub fn at(chapters: &[Chapter], position: crate::clock::ClockTime) -> Option<usize> {
        chapters.iter().rposition(|c| c.start <= position)
    }
}

#[cfg(test)]
mod chapter_tests {
    use super::Chapter;
    use crate::clock::ClockTime;

    #[test]
    fn the_chapter_at_a_position_is_the_last_that_has_started() {
        let list: Vec<Chapter> = [0, 600, 1400]
            .into_iter()
            .map(|ms| Chapter {
                start: ClockTime::from_millis(ms),
                title: String::new(),
            })
            .collect();
        let at = |ms| Chapter::at(&list, ClockTime::from_millis(ms));
        assert_eq!(at(0), Some(0));
        assert_eq!(at(599), Some(0));
        assert_eq!(at(600), Some(1));
        assert_eq!(at(5_000), Some(2));
        assert_eq!(Chapter::at(&[], ClockTime::ZERO), None);
        // A file whose first chapter starts late has a stretch before it.
        assert_eq!(Chapter::at(&list[1..], ClockTime::from_millis(100)), None);
    }
}
