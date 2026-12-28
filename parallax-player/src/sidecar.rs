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

/// Read and parse a SubRip file. Blocking: run it off the interface thread.
pub fn load(path: &Path) -> Result<Arc<Sidecar>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    // SubRip has no declared encoding and plenty of files are Latin-1; a
    // replacement character beats refusing the whole file.
    let text = String::from_utf8_lossy(&bytes);
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let sidecar = Sidecar::parse(text).map_err(|e| format!("{}: {e}", path.display()))?;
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

    #[test]
    fn a_latin1_file_with_a_bom_still_loads() {
        let dir = std::env::temp_dir().join(format!("parallax-sidecar-l1-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("film.srt");
        let mut bytes = "\u{feff}1\n00:00:01,000 --> 00:00:02,000\nCaf"
            .as_bytes()
            .to_vec();
        bytes.push(0xE9); // Latin-1 é, not UTF-8
        bytes.extend_from_slice(b"\n\n");
        std::fs::write(&path, bytes).unwrap();
        let sidecar = load(&path).unwrap();
        let on = sidecar.active(ClockTime::from_millis(1_500));
        assert_eq!(on.len(), 1);
        assert!(on[0].text.starts_with("Caf"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
