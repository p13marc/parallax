//! Playing a folder (#325): the videos directly in it, in the order a person
//! would list them.
//!
//! Not recursive. A folder of episodes is the case this is for, and a tree
//! walked whole is a library — and a drop of `~` would be a long wait.

use std::cmp::Ordering;
use std::path::{Path, PathBuf};

use crate::location::Location;

/// What the player opens, by extension: the containers it demuxes. The open
/// dialog's filter is the same list.
pub const VIDEO_EXTENSIONS: &[&str] = &["mp4", "m4v", "mov", "mkv", "webm", "ts", "m2ts"];

/// Whether `path` names a video the player opens, by its extension.
pub fn is_video(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| VIDEO_EXTENSIONS.iter().any(|v| e.eq_ignore_ascii_case(v)))
}

/// What was opened, with each folder in it replaced by the videos in it,
/// and the folders that held none — and, since #510, each YouTube list by
/// its videos (`feeds::expand`).
#[derive(Debug, Clone, Default)]
pub struct Listed {
    pub items: Vec<Location>,
    pub empty: Vec<PathBuf>,
    /// What a list said of its videos: their titles, before they play.
    pub about: Vec<(Location, crate::engine::About)>,
    /// The lists expanded, by title, and those with no videos.
    pub lists: Vec<String>,
    pub empty_lists: Vec<String>,
    /// The lists that could not be listed, and why.
    pub refused: Vec<String>,
    /// The rest of the last list expanded, when it has more; or the rest
    /// a failed `feeds::more` hands back.
    pub more: Option<crate::feeds::More>,
}

/// Expand the folders among `items` (#325). This touches the filesystem — a
/// stat per item, a listing per folder — so it runs on a blocking thread and
/// never in `update`: a folder on a network share takes its time, and the
/// window must not wait for it.
pub fn expand(items: Vec<Location>) -> Listed {
    let mut listed = Listed::default();
    for item in items {
        match item {
            Location::File(dir) if dir.is_dir() => {
                let videos = videos_in(&dir);
                if videos.is_empty() {
                    listed.empty.push(dir);
                }
                listed.items.extend(videos.into_iter().map(Location::File));
            }
            other => listed.items.push(other),
        }
    }
    listed
}

/// The videos directly in `dir`, in natural name order. An unreadable folder
/// is an empty one.
pub fn videos_in(dir: &Path) -> Vec<PathBuf> {
    let Ok(listing) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut videos: Vec<PathBuf> = listing
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| is_video(path) && path.is_file())
        .collect();
    videos.sort_by(|a, b| natural(&a.to_string_lossy(), &b.to_string_lossy()));
    videos
}

/// Names compared as a person reads them: a run of digits is a number, so
/// episode 2 comes before episode 10; letters compare without case, and
/// only a tie looks at case at all.
fn natural(a: &str, b: &str) -> Ordering {
    let (mut x, mut y) = (a.chars().peekable(), b.chars().peekable());
    loop {
        match (x.peek().copied(), y.peek().copied()) {
            (None, None) => return a.cmp(b),
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(c), Some(d)) if c.is_ascii_digit() && d.is_ascii_digit() => {
                let take = |it: &mut std::iter::Peekable<std::str::Chars<'_>>| {
                    let mut run = String::new();
                    while let Some(c) = it.next_if(char::is_ascii_digit) {
                        run.push(c);
                    }
                    run
                };
                let (m, n) = (take(&mut x), take(&mut y));
                let (m, n) = (m.trim_start_matches('0'), n.trim_start_matches('0'));
                let order = m.len().cmp(&n.len()).then_with(|| m.cmp(n));
                if order != Ordering::Equal {
                    return order;
                }
            }
            (Some(c), Some(d)) => {
                let order = c.to_lowercase().cmp(d.to_lowercase());
                if order != Ordering::Equal {
                    return order;
                }
                x.next();
                y.next();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_in_names_sort_as_numbers() {
        let mut names = vec![
            "Show S01E10.mkv",
            "Show S01E2.mkv",
            "show S01E01.mkv",
            "Show S01E1.mp4",
            "Show S02E01.mkv",
        ];
        names.sort_by(|a, b| natural(a, b));
        assert_eq!(
            names,
            [
                // 1 and 01 are the same number; the rest of the name decides.
                "show S01E01.mkv",
                "Show S01E1.mp4",
                "Show S01E2.mkv",
                "Show S01E10.mkv",
                "Show S02E01.mkv",
            ]
        );
    }

    #[test]
    fn a_folder_is_the_videos_directly_in_it() {
        let dir = tempfile::tempdir().unwrap();
        for name in [
            "b 10.mkv",
            "b 9.MP4",
            "a.webm",
            "notes.txt",
            "b 9.srt",
            "c.ts",
        ] {
            std::fs::write(dir.path().join(name), b"").unwrap();
        }
        // Not walked into, even when it holds videos.
        std::fs::create_dir(dir.path().join("extras.mkv")).unwrap();
        std::fs::write(dir.path().join("extras.mkv/inside.mkv"), b"").unwrap();

        let names: Vec<_> = videos_in(dir.path())
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["a.webm", "b 9.MP4", "b 10.mkv", "c.ts"]);

        assert!(videos_in(&dir.path().join("missing")).is_empty());
    }
}
