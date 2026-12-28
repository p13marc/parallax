//! The files opened lately, and where each was left.
//!
//! A list under `$XDG_STATE_HOME`, newest first, one file per line: the path,
//! or — for a file left part-way through — the position in milliseconds, a
//! tab, then the path. An address the service gave a title (#502) is
//! followed by a tab and the title, the position field then present even
//! when empty: an address holds no tab, so the title is never mistaken for
//! part of it. Parallax is Linux-only by design principle, so
//! resolving that by hand costs five lines and no dependency, and the result
//! is a file that `cat` explains.

use std::path::{Path, PathBuf};

use crate::location::Location;

use parallax::clock::ClockTime;

/// How many are remembered, each with where it was left. Far more than the
/// start page lists: this is the only place a position is kept, and every
/// channel and video opened takes one of them.
const LIMIT: usize = 200;

/// Less than this far in, a file was only started: asking whether to resume
/// would cost the user more than the ten seconds it saves.
const RESUME_FLOOR_NS: u64 = 10_000_000_000;

/// Past this share of the length, the file was finished, not interrupted —
/// the credits are not a place anyone wants to be taken back to.
const RESUME_CEILING: f64 = 0.95;

/// One remembered file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// Where it is. For a stream, the address the user gave — never the
    /// playlist it resolved to, whose token is good for minutes (#350).
    pub location: Location,
    /// Where it was left, when that is worth offering to resume.
    pub position_ms: Option<u64>,
    /// What the service called it, for an address (#502): a file's name
    /// is its title.
    pub title: Option<String>,
}

impl Entry {
    /// What the start page lists it as.
    pub fn name(&self) -> String {
        self.title.clone().unwrap_or_else(|| self.location.label())
    }

    fn line(&self) -> String {
        let position = self.position_ms.map(|ms| ms.to_string());
        match (&self.title, &self.location) {
            (Some(title), Location::Url(_)) => format!(
                "{}\t{}\t{}\n",
                position.unwrap_or_default(),
                self.location,
                // One line, whatever the service's text holds.
                title.replace(['\t', '\n', '\r'], " ")
            ),
            _ => match position {
                Some(ms) => format!("{ms}\t{}\n", self.location),
                None => format!("{}\n", self.location),
            },
        }
    }

    /// A line read back. A line with no numeric (or, before an address,
    /// empty) field before a tab is a bare path — which is also what every
    /// line of the older, path-only format is, so a list written before
    /// positions existed still loads.
    fn parse(line: &str) -> Option<Self> {
        if line.trim().is_empty() {
            return None;
        }
        if let Some((ms, rest)) = line.split_once('\t') {
            let position_ms = ms.parse::<u64>().ok();
            let titled = rest
                .split_once('\t')
                .filter(|(address, _)| crate::location::is_address(address));
            if let Some((address, title)) = titled
                && (position_ms.is_some() || ms.is_empty())
            {
                return Some(Self {
                    location: stored(address),
                    position_ms,
                    title: Some(title.to_string()).filter(|title| !title.is_empty()),
                });
            }
            if let Some(ms) = position_ms
                && !rest.is_empty()
            {
                return Some(Self {
                    location: stored(rest),
                    position_ms: Some(ms),
                    title: None,
                });
            }
        }
        Some(Self {
            location: stored(line),
            position_ms: None,
            title: None,
        })
    }
}

/// Where the list lives.
///
/// `PARALLAX_PLAYER_STATE_DIR` overrides it (a manual run that must not touch
/// the real state does this); a test has [`keep_state_in`] instead.
fn store() -> Option<PathBuf> {
    state_dir().map(|dir| dir.join("recent"))
}

#[cfg(test)]
thread_local! {
    static TEST_STATE_DIR: std::cell::RefCell<Option<PathBuf>> =
        const { std::cell::RefCell::new(None) };
}

/// Keep this test's player state — the recents, the settings — in `dir`.
/// A test that does not call it has none: nothing is read or written, and
/// never in the home directory of whoever runs the tests. Per thread, so
/// tests running beside each other keep apart (each runs on its own).
#[cfg(test)]
pub(crate) fn keep_state_in(dir: &std::path::Path) {
    TEST_STATE_DIR.with_borrow_mut(|kept| *kept = Some(dir.to_path_buf()));
}

/// The player's state directory, shared with `settings` (#317).
#[cfg(not(test))]
pub(crate) fn state_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("PARALLAX_PLAYER_STATE_DIR") {
        return Some(PathBuf::from(dir));
    }
    let base = match std::env::var("XDG_STATE_HOME") {
        Ok(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => PathBuf::from(std::env::var("HOME").ok()?).join(".local/state"),
    };
    Some(base.join("parallax-player"))
}

/// A test's state directory: the one it chose with [`keep_state_in`], or
/// none.
#[cfg(test)]
pub(crate) fn state_dir() -> Option<PathBuf> {
    TEST_STATE_DIR.with_borrow(Clone::clone)
}

/// A line of the list, read back. Not [`Location::parse`]: that reads what
/// a person typed and will take `twitch.tv/x` for an address; this reads
/// what the player wrote, where an address always has its scheme and
/// anything else is a path, spaces and all.
fn stored(text: &str) -> Location {
    if crate::location::is_address(text) {
        Location::Url(text.to_string())
    } else {
        Location::File(PathBuf::from(text))
    }
}

/// The files opened lately, newest first.
///
/// A missing or unreadable list is an empty one: this is a convenience, and
/// failing to open a file nobody asked for is not worth a message.
pub fn load() -> Vec<Entry> {
    let Some(path) = store() else {
        return Vec::new();
    };
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Vec::new();
    };
    text.lines().filter_map(Entry::parse).take(LIMIT).collect()
}

fn save(entries: &[Entry]) {
    let Some(store) = store() else {
        return;
    };
    let text: String = entries.iter().map(Entry::line).collect();
    if let Some(dir) = store.parent()
        && let Err(e) = std::fs::create_dir_all(dir)
    {
        tracing::debug!("could not create {}: {e}", dir.display());
        return;
    }
    if let Err(e) = write_atomically(&store, text.as_bytes()) {
        tracing::debug!("could not write {}: {e}", store.display());
    }
}

/// Hold the state directory while a file in it is read, changed and written
/// back: another window doing the same waits its turn, or one of the two
/// changes would be lost. Let go when dropped, and by a process that dies.
///
/// `None` where it cannot be had (no directory yet, a file system without
/// locks): the change is made all the same, as it was before there was one.
pub(crate) fn lock() -> Option<std::fs::File> {
    let dir = state_dir()?;
    std::fs::create_dir_all(&dir).ok()?;
    let file = std::fs::File::create(dir.join("lock")).ok()?;
    file.lock()
        .inspect_err(|e| tracing::debug!("could not lock {}: {e}", dir.display()))
        .ok()?;
    Some(file)
}

/// Replace `path` with `bytes` so that a reader sees the old list or the new
/// one, never half of either (#313): `fs::write` truncates first, so a player
/// that loaded while another saved could read an empty list and save *that*.
/// The temporary is per-process, so two writers never share one.
pub(crate) fn write_atomically(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// Record that a file was opened, moving it to the front. Where it was left
/// is kept: opening a file is not the same as finishing it. So is its
/// title, unless `title` gives a new one.
pub fn remember(location: &Location, title: Option<&str>) {
    let _lock = lock();
    let mut entries = promote(&load(), location);
    if let Some(title) = title {
        entries[0].title = Some(title.to_string());
    }
    save(&entries);
}

/// Record where a file was left — or, with `None`, that there is nothing to
/// resume. A file not in the list is added at the front.
pub fn set_position(location: &Location, position_ms: Option<u64>) {
    let _lock = lock();
    let mut entries = load();
    match entries
        .iter_mut()
        .find(|entry| entry.location.same_as(location))
    {
        Some(entry) => entry.position_ms = position_ms,
        None => {
            entries = promote(&entries, location);
            entries[0].position_ms = position_ms;
        }
    }
    save(&entries);
}

/// Where `path` was left, in milliseconds, if it is worth resuming.
pub fn position_of(entries: &[Entry], location: &Location) -> Option<u64> {
    entries
        .iter()
        .find(|entry| entry.location.same_as(location))
        .and_then(|entry| entry.position_ms)
}

/// Whether stopping at `position_ns` of a file `duration` long left anything
/// to come back to — and if so, the position to keep, in milliseconds.
///
/// An unknown duration keeps any position past the floor: a live stream or a
/// length-less MKV is still somewhere the user was.
pub fn worth_resuming(position_ns: u64, duration: ClockTime) -> Option<u64> {
    if position_ns < RESUME_FLOOR_NS {
        return None;
    }
    if let Some(total) = duration.to_option()
        && position_ns as f64 >= total.nanos() as f64 * RESUME_CEILING
    {
        return None;
    }
    Some(position_ns / 1_000_000)
}

/// `path` at the front, whatever it was before, capped at [`LIMIT`].
fn promote(existing: &[Entry], location: &Location) -> Vec<Entry> {
    // Under the address it was opened by this time: one stream however it
    // was written (#505), shown as it was last given — less any start it
    // names, which would outrank the saved position on every later open.
    let location = &location.without_start();
    let kept = existing
        .iter()
        .find(|entry| entry.location.same_as(location))
        .map(|entry| Entry {
            location: location.clone(),
            ..entry.clone()
        });
    let mut out = Vec::with_capacity(existing.len() + 1);
    out.push(kept.unwrap_or_else(|| Entry {
        location: location.clone(),
        position_ms: None,
        title: None,
    }));
    out.extend(
        existing
            .iter()
            .filter(|other| !other.location.same_as(location))
            .cloned(),
    );
    out.truncate(LIMIT);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(path: &str, position_ms: Option<u64>) -> Entry {
        Entry {
            location: Location::File(PathBuf::from(path)),
            position_ms,
            title: None,
        }
    }

    fn paths(entries: &[Entry]) -> Vec<&str> {
        entries
            .iter()
            .map(|e| e.location.path().unwrap().to_str().unwrap())
            .collect()
    }

    /// A video is one entry, and one place to resume, however its address
    /// was written (#505) — listed under the address it was last opened by,
    /// less the start that address named.
    #[test]
    fn a_video_is_one_entry_whatever_its_address() {
        let url = |text: &str| Location::Url(text.into());
        let first = url("https://www.youtube.com/watch?v=aqz-KE-bpKQ");
        let existing = vec![
            entry("a.mp4", None),
            Entry {
                location: first.clone(),
                position_ms: Some(212_000),
                title: Some("Big Buck Bunny".into()),
            },
        ];
        let shared = url("https://youtu.be/aqz-KE-bpKQ?t=5");
        assert_eq!(position_of(&existing, &shared), Some(212_000));

        let after = promote(&existing, &shared);
        assert_eq!(after.len(), 2, "not listed twice");
        assert_eq!(after[0].location, url("https://youtu.be/aqz-KE-bpKQ"));
        assert_eq!(after[0].position_ms, Some(212_000));
        assert_eq!(after[0].title.as_deref(), Some("Big Buck Bunny"));
        assert_eq!(position_of(&after, &first), Some(212_000));
    }

    /// Windows remembering at the same moment each find the other's file
    /// there: reading the list, adding to it and writing it back is one step.
    #[test]
    fn windows_remembering_at_once_lose_nothing() {
        const WINDOWS: usize = 10;
        let state = tempfile::tempdir().unwrap();
        std::thread::scope(|scope| {
            for window in 0..WINDOWS {
                let dir = state.path();
                scope.spawn(move || {
                    keep_state_in(dir);
                    for _ in 0..20 {
                        remember(&Location::File(format!("/films/{window}.mkv").into()), None);
                    }
                });
            }
        });
        keep_state_in(state.path());
        let mut kept: Vec<String> = load().iter().map(|e| e.location.to_string()).collect();
        kept.sort();
        let all: Vec<String> = (0..WINDOWS).map(|n| format!("/films/{n}.mkv")).collect();
        assert_eq!(kept, all);
    }

    /// The list is the only place a position is kept: channels and videos
    /// opened since must not push a half-watched film out of it (#938).
    #[test]
    fn a_position_outlives_a_week_of_other_videos() {
        let state = tempfile::tempdir().unwrap();
        keep_state_in(state.path());
        let film = Location::from("/films/long.mkv");
        set_position(&film, Some(754_321));
        for n in 0..50 {
            remember(&Location::File(format!("/clips/{n}.mp4").into()), None);
        }
        assert_eq!(position_of(&load(), &film), Some(754_321));
    }

    #[test]
    fn the_newest_goes_first_and_is_not_listed_twice() {
        let existing = vec![entry("a.mp4", None), entry("b.mp4", None)];
        let after = promote(&existing, &Location::from(Path::new("c.mp4")));
        assert_eq!(paths(&after), ["c.mp4", "a.mp4", "b.mp4"]);

        // Re-opening something already in the list moves it rather than
        // adding a second copy.
        let again = promote(&after, &Location::from(Path::new("b.mp4")));
        assert_eq!(paths(&again), ["b.mp4", "c.mp4", "a.mp4"]);
    }

    #[test]
    fn reopening_a_file_keeps_where_it_was_left() {
        let existing = vec![entry("a.mp4", None), entry("b.mp4", Some(61_000))];
        let after = promote(&existing, &Location::from(Path::new("b.mp4")));
        assert_eq!(after[0], entry("b.mp4", Some(61_000)));
        assert_eq!(
            position_of(&after, &Location::from(Path::new("b.mp4"))),
            Some(61_000)
        );
        assert_eq!(
            position_of(&after, &Location::from(Path::new("a.mp4"))),
            None
        );
    }

    #[test]
    fn the_list_stops_growing() {
        let existing: Vec<Entry> = (0..LIMIT)
            .map(|i| entry(&format!("{i}.mp4"), None))
            .collect();
        let after = promote(&existing, &Location::from(Path::new("new.mp4")));
        assert_eq!(after.len(), LIMIT);
        assert_eq!(after[0].location, Location::File(PathBuf::from("new.mp4")));
        // The oldest fell off the end.
        assert!(!paths(&after).contains(&format!("{}.mp4", LIMIT - 1).as_str()));
    }

    #[test]
    fn a_line_round_trips_with_or_without_a_position() {
        for original in [
            entry("/films/a b.mkv", Some(754_321)),
            entry("/films/plain.mp4", None),
        ] {
            let line = original.line();
            assert_eq!(Entry::parse(line.trim_end_matches('\n')), Some(original));
        }
    }

    #[test]
    fn the_older_path_only_list_still_loads() {
        assert_eq!(
            Entry::parse("/home/someone/clip.webm"),
            Some(entry("/home/someone/clip.webm", None))
        );
        // A tab inside a path with no number in front is part of the path.
        assert_eq!(
            Entry::parse("odd\tname.mp4"),
            Some(entry("odd\tname.mp4", None))
        );
        assert_eq!(Entry::parse("   "), None);
    }

    /// A stream is remembered by the address it was opened with, and comes
    /// back as an address — not as a file called `https:`.
    #[test]
    fn an_address_is_remembered_as_an_address() {
        let stream = Entry {
            location: Location::Url("https://twitch.tv/somebody".into()),
            position_ms: None,
            title: None,
        };
        assert_eq!(stream.line(), "https://twitch.tv/somebody\n");
        assert_eq!(
            Entry::parse("https://twitch.tv/somebody"),
            Some(stream.clone())
        );
        // And is one entry however often it is opened.
        let again = promote(&[entry("a.mp4", None), stream.clone()], &stream.location);
        assert_eq!(again.len(), 2);
        assert_eq!(again[0], stream);
        // Whatever case the scheme was typed in, it is read back as it was
        // written: an address.
        let shouting = Location::parse("HTTPS://Example.com/Live.m3u8");
        let entry_for = Entry {
            location: shouting.clone(),
            position_ms: None,
            title: None,
        };
        assert_eq!(Entry::parse(entry_for.line().trim_end()), Some(entry_for));
        assert!(matches!(shouting, Location::Url(_)));
        // A file whose name merely looks like one stays a file.
        assert_eq!(
            Entry::parse("twitch.tv/somebody"),
            Some(entry("twitch.tv/somebody", None))
        );
    }

    /// An address keeps the title its service gave it (#502), with or
    /// without a position, and the title is one line whatever it held.
    #[test]
    fn an_address_keeps_its_title() {
        let titled = |position_ms, title: &str| Entry {
            location: Location::Url("https://www.youtube.com/watch?v=aqz-KE-bpKQ".into()),
            position_ms,
            title: Some(title.into()),
        };
        for original in [
            titled(None, "Big Buck Bunny 60fps 4K"),
            titled(Some(61_000), "A title\twith a tab"),
        ] {
            let line = original.line();
            assert_eq!(line.matches('\t').count(), 2, "{line:?}");
            let back = Entry::parse(line.trim_end_matches('\n')).unwrap();
            assert_eq!(back.location, original.location);
            assert_eq!(back.position_ms, original.position_ms);
            assert_eq!(
                back.title.as_deref(),
                Some(
                    original
                        .title
                        .as_deref()
                        .unwrap()
                        .replace('\t', " ")
                        .as_str()
                )
            );
            assert_eq!(back.name(), back.title.clone().unwrap());
        }
        assert_eq!(
            titled(None, "x").line(),
            "\thttps://www.youtube.com/watch?v=aqz-KE-bpKQ\tx\n"
        );
        // A file is named by its name: a title is never written for one,
        // and a path with tabs in it is still one path.
        let file = Entry {
            title: Some("ignored".into()),
            ..entry("/films/a.mkv", Some(5_000))
        };
        assert_eq!(file.line(), "5000\t/films/a.mkv\n");
        assert_eq!(
            Entry::parse("\todd\tname.mp4"),
            Some(entry("\todd\tname.mp4", None))
        );
        // Untitled, an address is listed as its label.
        let plain = Entry {
            title: None,
            ..titled(None, "")
        };
        assert_eq!(plain.name(), "youtube.com/watch?v=aqz-KE-bpKQ");
    }

    #[test]
    fn only_an_interrupted_file_is_worth_resuming() {
        let film = ClockTime::from_secs(600);
        // Barely started.
        assert_eq!(worth_resuming(9_000_000_000, film), None);
        // Part-way.
        assert_eq!(worth_resuming(120_000_000_000, film), Some(120_000));
        // Into the credits.
        assert_eq!(worth_resuming(580_000_000_000, film), None);
        // No known length: past the floor is enough.
        assert_eq!(
            worth_resuming(120_000_000_000, ClockTime::NONE),
            Some(120_000)
        );
    }
}
