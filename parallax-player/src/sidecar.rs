//! SubRip files beside the film (#316).
//!
//! A sidecar used to be one `--sub` file, pushed into the engine's cue store
//! and shown over *every* playlist entry. That store paces against running
//! time and was built for a container track's cues, which made three things
//! wrong for a file of them: it holds at most 64 queued cues, so a film's
//! subtitles were cut off; a seek or a rate change moves running time away
//! from the media time the cues are written in, so they drifted; and a
//! backward seek never re-showed a cue that had already been handed over.
//!
//! A sidecar is the whole subtitle file up front, so none of that machinery
//! is needed: the cues are parsed once, kept sorted, and the ones on screen
//! are looked up against the *media* position on every tick. Seeking, speed
//! and going backwards all come for free.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use parallax::clock::ClockTime;
use parallax::subtitle::Cue;

/// What an entry shows as its subtitles: which one, not what it says.
/// Parsed, it is a [`Sidecar`], and this is what it is kept under.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Subtitle {
    /// A SubRip file.
    File(PathBuf),
    /// One of the service's own (#930), by
    /// [`Caption::id`](crate::youtube::Caption::id).
    Caption(String),
}

/// A parsed subtitle file.
#[derive(Debug, Default)]
pub struct Sidecar {
    /// Sorted by start.
    cues: Vec<Cue>,
    /// The longest cue, which bounds how far back a lookup has to look.
    longest_ns: u64,
}

/// Whether `path` is a subtitle file the player can show, by its extension.
pub fn is_subtitle(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("srt"))
}

/// The SubRip files next to `video`: `film.srt` and `film.<anything>.srt`
/// (`film.en.srt`, `film.forced.srt`), sorted, the plain one first.
pub fn detect(video: &Path) -> Vec<PathBuf> {
    let (Some(dir), Some(stem)) = (video.parent(), video.file_stem()) else {
        return Vec::new();
    };
    let dir = if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    };
    let Ok(listing) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let stem = stem.to_string_lossy();
    let mut found: Vec<PathBuf> = listing
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| is_subtitle(path) && path.is_file())
        .filter(|path| {
            let Some(name) = path.file_stem().map(|s| s.to_string_lossy()) else {
                return false;
            };
            name == stem
                || name
                    .strip_prefix(stem.as_ref())
                    .is_some_and(|rest| rest.starts_with('.'))
        })
        .collect();
    found.sort_by(|a, b| {
        (a.file_stem().map(|s| s.len()), a).cmp(&(b.file_stem().map(|s| s.len()), b))
    });
    found
}

/// What the menu calls `sidecar` beside `video`: the part of its name the
/// film's does not have (`en` for `film.en.srt`), else the file name.
pub fn label(sidecar: &Path, video: Option<&Path>) -> String {
    let name = sidecar
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| sidecar.display().to_string());
    let Some(stem) = video
        .and_then(|v| v.file_stem())
        .map(|s| s.to_string_lossy())
    else {
        return name;
    };
    let Some(own) = sidecar.file_stem().map(|s| s.to_string_lossy()) else {
        return name;
    };
    match own
        .strip_prefix(stem.as_ref())
        .and_then(|rest| rest.strip_prefix('.'))
    {
        Some(tag) if !tag.is_empty() => format!("{tag} ({name})"),
        _ => name,
    }
}

/// The text of a subtitle file. SubRip declares no encoding, so this goes by
/// the bytes: UTF-16 announces itself with a byte-order mark, and what is not
/// UTF-8 is most often Windows-1252 (Latin-1 with its gaps filled).
///
/// Bytes that are not all UTF-8 may also be a damaged UTF-8 file, so the
/// multi-byte sequences are counted: the file is read as UTF-8 when more of
/// them are whole than broken, and then loses only the broken ones. A damaged
/// file has a few of those among many whole. A Windows-1252 file has the
/// reverse, with a whole one here and there by accident: `é`, a non-breaking
/// space and `»` in a row are also U+983B (#957). A file with too few accents
/// to tell may still be read wrong.
fn decode(bytes: &[u8]) -> String {
    match bytes {
        [0xFF, 0xFE, rest @ ..] => return decode_utf16(rest, u16::from_le_bytes),
        [0xFE, 0xFF, rest @ ..] => return decode_utf16(rest, u16::from_be_bytes),
        _ => {}
    }
    // A UTF-8 mark is counted with the rest and decides nothing alone: an
    // editor may have put one in front of text that is not UTF-8.
    let (mut whole, mut broken) = (0usize, 0usize);
    for chunk in bytes.utf8_chunks() {
        whole += chunk.valid().chars().filter(|c| !c.is_ascii()).count();
        broken += usize::from(!chunk.invalid().is_empty());
    }
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    if whole > broken {
        String::from_utf8_lossy(bytes).into_owned()
    } else {
        // Plain ASCII comes this way too, and reads the same either way.
        bytes.iter().map(|&b| windows_1252(b)).collect()
    }
}

fn decode_utf16(bytes: &[u8], unit: fn([u8; 2]) -> u16) -> String {
    let units = bytes.as_chunks().0.iter().map(|&pair| unit(pair));
    char::decode_utf16(units)
        .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect()
}

/// Windows-1252 is Latin-1, which is the first 256 code points, except for
/// 0x80 to 0x9F. The five bytes it leaves undefined stay control characters.
fn windows_1252(byte: u8) -> char {
    const HIGH_CONTROLS: [char; 32] = [
        '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8d}', 'Ž',
        '\u{8f}', '\u{90}', '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\u{9d}',
        'ž', 'Ÿ',
    ];
    match byte {
        0x80..=0x9F => HIGH_CONTROLS[usize::from(byte - 0x80)],
        _ => char::from(byte),
    }
}

/// Read and parse a SubRip file. Blocking: run it off the interface thread.
pub fn load(path: &Path) -> Result<Arc<Sidecar>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let sidecar =
        Sidecar::parse(&decode(&bytes)).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Arc::new(sidecar))
}

impl Sidecar {
    /// Read the text of a SubRip file.
    pub fn parse(text: &str) -> parallax::error::Result<Self> {
        parallax::subtitle::srt::parse(text).map(Self::new)
    }

    pub fn new(mut cues: Vec<Cue>) -> Self {
        cues.retain(|cue| cue.start.to_option().is_some() && cue.duration.to_option().is_some());
        cues.sort_by_key(|cue| cue.start.nanos());
        let longest_ns = cues.iter().map(|c| c.duration.nanos()).max().unwrap_or(0);
        Self { cues, longest_ns }
    }

    pub fn len(&self) -> usize {
        self.cues.len()
    }

    /// The cues on screen at media position `at`, in the order they started.
    pub fn active(&self, at: ClockTime) -> Vec<Cue> {
        let Some(at) = at.to_option().map(|t| t.nanos()) else {
            return Vec::new();
        };
        // Everything that started by now; of those, only the last `longest`
        // can still be showing.
        let started = self.cues.partition_point(|cue| cue.start.nanos() <= at);
        let horizon = at.saturating_sub(self.longest_ns);
        let mut on: Vec<Cue> = self.cues[..started]
            .iter()
            .rev()
            .take_while(|cue| cue.start.nanos() >= horizon)
            .filter(|cue| at < cue.start.nanos().saturating_add(cue.duration.nanos()))
            .cloned()
            .collect();
        on.reverse();
        on
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cue(text: &str, start_ms: u64, dur_ms: u64) -> Cue {
        Cue {
            text: text.into(),
            start: ClockTime::from_millis(start_ms),
            duration: ClockTime::from_millis(dur_ms),
            generation: 0,
        }
    }

    fn texts(cues: &[Cue]) -> Vec<&str> {
        cues.iter().map(|c| c.text.as_str()).collect()
    }

    #[test]
    fn the_cue_on_screen_is_found_at_any_position() {
        let sidecar = Sidecar::new(vec![
            cue("c", 9_000, 1_000),
            cue("a", 1_000, 2_000),
            cue("b", 4_000, 1_000),
        ]);
        let at = |ms| texts(&sidecar.active(ClockTime::from_millis(ms))).join("|");
        assert_eq!(at(0), "");
        assert_eq!(at(1_000), "a");
        assert_eq!(at(2_999), "a");
        assert_eq!(at(3_000), "", "the end is exclusive");
        assert_eq!(at(4_500), "b");
        // Backwards is just another position: #316's "no re-show" is gone.
        assert_eq!(at(1_500), "a");
        assert_eq!(at(9_999), "c");
        assert_eq!(at(60_000), "");
    }

    #[test]
    fn overlapping_cues_are_all_shown_in_order() {
        let sidecar = Sidecar::new(vec![
            cue("long", 0, 10_000),
            cue("short", 2_000, 1_000),
            cue("later", 5_000, 1_000),
        ]);
        assert_eq!(
            texts(&sidecar.active(ClockTime::from_millis(2_500))),
            ["long", "short"]
        );
        assert_eq!(
            texts(&sidecar.active(ClockTime::from_millis(5_500))),
            ["long", "later"]
        );
    }

    /// The engine's store capped a file at 64 queued cues.
    #[test]
    fn a_film_length_file_is_not_cut_off() {
        let sidecar = Sidecar::new((0..2_000).map(|i| cue("x", i * 3_000, 2_000)).collect());
        assert_eq!(sidecar.len(), 2_000);
        assert_eq!(
            texts(&sidecar.active(ClockTime::from_millis(1_999 * 3_000 + 1))),
            ["x"]
        );
    }

    #[test]
    fn subtitles_are_recognised_by_extension() {
        assert!(is_subtitle(Path::new("/films/a.srt")));
        assert!(is_subtitle(Path::new("/films/a.SRT")));
        assert!(!is_subtitle(Path::new("/films/a.mkv")));
        assert!(!is_subtitle(Path::new("/films/srt")));
    }

    #[test]
    fn sidecars_beside_the_film_are_found_and_named() {
        let dir = std::env::temp_dir().join(format!("parallax-sidecar-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in [
            "film.mkv",
            "film.srt",
            "film.en.srt",
            "film.forced.srt",
            "filmography.srt",
            "other.srt",
            "film.txt",
        ] {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        let video = dir.join("film.mkv");
        let found = detect(&video);
        let names: Vec<_> = found
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["film.srt", "film.en.srt", "film.forced.srt"]);
        assert_eq!(label(&found[0], Some(&video)), "film.srt");
        assert_eq!(label(&found[1], Some(&video)), "en (film.en.srt)");
        assert_eq!(label(&dir.join("other.srt"), Some(&video)), "other.srt");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The one cue of a file that holds `bytes`, read from disk.
    fn loaded(name: &str, bytes: &[u8]) -> String {
        let dir =
            std::env::temp_dir().join(format!("parallax-sidecar-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("film.srt");
        std::fs::write(&path, bytes).unwrap();
        let sidecar = load(&path);
        std::fs::remove_dir_all(&dir).unwrap();
        let on = sidecar.unwrap().active(ClockTime::from_millis(1_500));
        assert_eq!(on.len(), 1);
        on[0].text.clone()
    }

    const TIMING: &[u8] = b"1\r\n00:00:01,000 --> 00:00:02,000\r\n";

    #[test]
    fn a_latin1_file_with_a_bom_still_loads() {
        let bytes = [b"\xEF\xBB\xBF", TIMING, b"Caf\xE9\r\n\r\n"].concat();
        assert_eq!(loaded("l1-bom", &bytes), "Café");
    }

    #[test]
    fn a_windows_1252_file_keeps_its_accents() {
        let bytes = [TIMING, b"\xC0 l\x92\x9Cuvre, 5 \x80\r\n"].concat();
        assert_eq!(loaded("cp1252", &bytes), "À l\u{2019}œuvre, 5 €");
    }

    /// "é", a non-breaking space and "»" are the bytes of one UTF-8 character
    /// (#957), as French typography closes a quotation.
    #[test]
    fn one_lucky_sequence_does_not_make_a_windows_1252_file_utf8() {
        let bytes = [
            TIMING,
            b"Il a \xE9t\xE9 tr\xE8s g\xEAn\xE9.\r\n",
            b"\xAB\xA0Je suis arriv\xE9\xA0\xBB\r\n",
        ]
        .concat();
        assert_eq!(
            loaded("lucky", &bytes),
            "Il a été très gêné.\n«\u{a0}Je suis arrivé\u{a0}»"
        );
    }

    #[test]
    fn a_utf16_file_is_read() {
        let text = format!(
            "\u{feff}{}Ça va 🙂\r\n",
            std::str::from_utf8(TIMING).unwrap()
        );
        let le: Vec<u8> = text.encode_utf16().flat_map(u16::to_le_bytes).collect();
        let be: Vec<u8> = text.encode_utf16().flat_map(u16::to_be_bytes).collect();
        assert_eq!(loaded("utf16le", &le), "Ça va 🙂");
        assert_eq!(loaded("utf16be", &be), "Ça va 🙂");
    }

    /// Read as Windows-1252, one bad byte would cost every other accent.
    #[test]
    fn a_damaged_utf8_file_loses_only_the_damaged_character() {
        let bytes = [
            "\u{feff}".as_bytes(),
            TIMING,
            "Été caf".as_bytes(),
            b"\xC3\r\n",
        ]
        .concat();
        assert_eq!(loaded("damaged", &bytes), "Été caf\u{fffd}");
    }

    #[test]
    fn a_damaged_utf8_file_without_a_mark_loses_only_the_damaged_character() {
        let bytes = [TIMING, "Été très gêné, caf".as_bytes(), b"\xC3\r\n"].concat();
        assert_eq!(
            loaded("damaged-unmarked", &bytes),
            "Été très gêné, caf\u{fffd}"
        );
    }
}
