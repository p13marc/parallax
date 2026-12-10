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
