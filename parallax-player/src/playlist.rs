//! What to play, and what to play next.
//!
//! Deliberately a plain data structure with no knowledge of pipelines,
//! engines or Iced: everything here is a decision about indices, which makes
//! it the part of open-next that can be tested without a file, a window or a
//! sound card.

use std::path::PathBuf;

use crate::location::Location;
use crate::sidecar::Subtitle;

/// What happens when a file ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Repeat {
    /// Play through the list and stop.
    #[default]
    Off,
    /// Play the same file again.
    One,
    /// Play through the list and start over.
    All,
}

impl Repeat {
    /// The next mode in the cycle, for the button and the key.
    pub fn next(self) -> Self {
        match self {
            Self::Off => Self::All,
            Self::All => Self::One,
            Self::One => Self::Off,
        }
    }

    /// What to call it on screen.
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Repeat off",
            Self::All => "Repeat all",
            Self::One => "Repeat one",
        }
    }
}

/// Subtitles on screen: a track of the file's own, or an
/// [`Entry::subtitle`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Shown {
    /// A container's track, by its id.
    Track(u64),
    /// A file beside it, or its service's.
    Own(Subtitle),
}

/// One file in the list.
#[derive(Debug, Clone)]
pub struct Entry {
    /// Where it is: a file, or an address (#350).
    pub location: Location,
    /// Whether it could not be opened, the last time that was tried.
    ///
    /// Kept rather than removed: a file that failed to probe is still
    /// something the user put in the list, and silently dropping it looks
    /// like the drop never happened.
    pub failed: bool,
    /// SubRip files that go with it (#316): found beside it, dropped onto it,
    /// or loaded from the subtitles menu. They belong to the entry, not to
    /// the process — `--sub` used to show one file over every entry.
    pub sidecars: Vec<PathBuf>,
    /// The one on screen, if any: one of those, or one of the service's own
    /// (`about.captions`, #930).
    pub subtitle: Option<Subtitle>,
    /// The ones that were on when they were last turned off: what the bar's
    /// button turns on again (#933).
    pub last_subtitles: Option<Shown>,
    /// The quality chosen for it from the menu, when it is a network
    /// stream and one was chosen. It belongs to the entry: `720p60` is one
    /// channel's name for one of its variants, and means nothing — or
    /// something else — on the next address opened.
    pub quality: Option<String>,
    /// The audio rendition chosen for it, by `NAME`, when it is a network
    /// stream whose sound comes in several languages — from the menu, or
    /// the one that was playing when it was opened again (a quality
    /// change must not change the language). The entry's, for the reason
    /// its quality is.
    pub audio: Option<String>,
    /// What its service said about it when it was last opened (#502) —
    /// kept here because a reopen from the same session asks the service
    /// nothing.
    pub about: crate::engine::About,
}

impl Entry {
    fn new(location: Location) -> Self {
        Self {
            location,
            failed: false,
            sidecars: Vec::new(),
            subtitle: None,
            last_subtitles: None,
            quality: None,
            audio: None,
            about: crate::engine::About::default(),
        }
    }

    /// Offer `sidecars` for this entry, keeping any it already has.
    pub fn offer(&mut self, sidecars: impl IntoIterator<Item = PathBuf>) {
        for path in sidecars {
            if !self.sidecars.contains(&path) {
                self.sidecars.push(path);
            }
        }
    }

    /// Add `sidecar` and show it.
    pub fn attach(&mut self, sidecar: PathBuf) {
        self.offer([sidecar.clone()]);
        self.subtitle = Some(Subtitle::File(sidecar));
    }

    /// Settle what its service said about it, on opening it: a fresh
    /// answer replaces what the entry kept, and a reopen that asked the
    /// service nothing — a quality change, from the same session — is
    /// given what the entry kept. The service's chapters are the source's
    /// when the stream carries none of its own (#503).
    pub fn settle_about(&mut self, source: &mut crate::engine::SourceDescription) {
        if source.about.is_empty() {
            source.about.clone_from(&self.about);
        } else {
            self.about.clone_from(&source.about);
        }
        if source.chapters.is_empty() {
            source.chapters.clone_from(&source.about.chapters);
        }
    }

    /// What to show for it — the title its service gave it, else the file
    /// name, not the whole path.
    pub fn label(&self) -> String {
        self.about.name().unwrap_or_else(|| self.location.label())
    }
}

/// The files to play, and where in them we are.
#[derive(Debug, Default)]
pub struct Playlist {
    entries: Vec<Entry>,
    current: Option<usize>,
    /// What to do at the end of a file.
    pub repeat: Repeat,
}

impl Playlist {
    /// Everything in the list.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Which entry is playing, if any.
    pub fn current(&self) -> Option<usize> {
        self.current
    }

    /// Whether there is anything to play.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// How many files are queued.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Add files to the end, and return the index of the first new one.
    ///
    /// Adding to an empty list is how a drop or a dialog starts playback:
    /// the caller plays the returned index.
    pub fn extend<I, L>(&mut self, items: I) -> Option<usize>
    where
        I: IntoIterator<Item = L>,
        L: Into<Location>,
    {
        let first = self.entries.len();
        for item in items {
            self.entries.push(Entry::new(item.into()));
        }
        (self.entries.len() > first).then_some(first)
    }

    /// Give entries what a list said of them (#510), by location, where
    /// nothing has been said yet.
    pub fn describe(&mut self, about: Vec<(Location, crate::engine::About)>) {
        if about.is_empty() {
            return;
        }
        // One walk over the queue, however long it has grown.
        let about: std::collections::HashMap<Location, crate::engine::About> =
            about.into_iter().collect();
        for entry in &mut self.entries {
            if entry.about.is_empty()
                && let Some(said) = about.get(&entry.location)
            {
                entry.about = said.clone();
            }
        }
    }

    /// The entry at `index`.
    pub fn entry_mut(&mut self, index: usize) -> Option<&mut Entry> {
        self.entries.get_mut(index)
    }

    /// The entry playing, if any.
    pub fn current_entry(&self) -> Option<&Entry> {
        self.entries.get(self.current?)
    }

    /// The entry playing, if any.
    pub fn current_entry_mut(&mut self) -> Option<&mut Entry> {
        self.entries.get_mut(self.current?)
    }

    /// Mark the entry playing, whatever it is.
    pub fn select(&mut self, index: usize) -> Option<Location> {
        let location = self.entries.get(index)?.location.clone();
        self.current = Some(index);
        Some(location)
    }

    /// Record that an entry could not be opened.
    pub fn mark_failed(&mut self, index: usize) {
        if let Some(entry) = self.entries.get_mut(index) {
            entry.failed = true;
        }
    }

    /// Drop an entry, keeping `current` pointing at the same file.
    ///
    /// Removing what is playing returns `true`, because the caller has to
    /// decide what to do about that — this type will not start or stop
    /// anything on its own.
    pub fn remove(&mut self, index: usize) -> bool {
        if index >= self.entries.len() {
            return false;
        }
        self.entries.remove(index);
        match self.current {
            Some(current) if current == index => {
                self.current = None;
                return true;
            }
            // Everything after the hole shifted down by one.
            Some(current) if current > index => self.current = Some(current - 1),
            _ => {}
        }
        false
    }

    /// Whether the file playing now is also the one that plays next.
    ///
    /// When it is, the player switches the demuxer's gapless loop on, so the
    /// file rewinds in place instead of ending and being rebuilt — no black
    /// frame, no audio gap. That is `Repeat::One`, and `Repeat::All` over a
    /// list of one.
    pub fn loops_current(&self) -> bool {
        match self.repeat {
            Repeat::One => true,
            Repeat::All => self.entries.len() == 1,
            Repeat::Off => false,
        }
    }

    /// Where to go when the current file ends by itself.
    ///
    /// `Repeat::One` answers the same index. Usually the demuxer's gapless
    /// loop ([`loops_current`](Self::loops_current)) means the file never
    /// ends, so this is the fallback for the race where repeat was switched
    /// on just after the demuxer had already finished: the pipeline is
    /// rebuilt from the start instead.
    pub fn advance(&mut self) -> Option<usize> {
        let current = self.current?;
        let next = match self.repeat {
            Repeat::One => current,
            Repeat::All => (current + 1) % self.entries.len().max(1),
            Repeat::Off => current + 1,
        };
        (next < self.entries.len()).then_some(next)
    }

    /// Where to go when the user asks for the next file.
    ///
    /// An explicit press outranks `Repeat::One` — someone reaching for Next
    /// wants a different file, not the same one again.
    pub fn next(&self) -> Option<usize> {
        let current = self.current?;
        let next = current + 1;
        match (next < self.entries.len(), self.repeat) {
            (true, _) => Some(next),
            (false, Repeat::All) => Some(0),
            (false, _) => None,
        }
    }

    /// Where to go when the user asks for the previous file.
    pub fn previous(&self) -> Option<usize> {
        let current = self.current?;
        match (current, self.repeat) {
            (0, Repeat::All) => self.entries.len().checked_sub(1),
            (0, _) => None,
            (current, _) => Some(current - 1),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_demuxer_loops_only_when_the_next_file_is_this_one() {
        let mut one = list(1);
        let mut three = list(3);
        for (repeat, single, several) in [
            (Repeat::Off, false, false),
            (Repeat::All, true, false),
            (Repeat::One, true, true),
        ] {
            one.repeat = repeat;
            three.repeat = repeat;
            assert_eq!(one.loops_current(), single, "{repeat:?} over one file");
            assert_eq!(three.loops_current(), several, "{repeat:?} over three");
        }
        // Nothing queued: nothing to loop, whatever the mode says.
        let empty = Playlist {
            repeat: Repeat::All,
            ..Playlist::default()
        };
        assert!(!empty.loops_current());
    }

    fn list(count: usize) -> Playlist {
        let mut playlist = Playlist::default();
        playlist.extend((0..count).map(|i| PathBuf::from(format!("{i}.mp4"))));
        playlist
    }

    #[test]
    fn a_list_plays_through_and_stops() {
        let mut playlist = list(3);
        playlist.select(0);
        assert_eq!(playlist.advance(), Some(1));
        playlist.select(1);
        assert_eq!(playlist.advance(), Some(2));
        playlist.select(2);
        // The end of the list under Repeat::Off is the end.
        assert_eq!(playlist.advance(), None);
    }

    #[test]
    fn repeat_all_wraps_and_repeat_one_stays() {
        let mut playlist = list(3);
        playlist.repeat = Repeat::All;
        playlist.select(2);
        assert_eq!(playlist.advance(), Some(0));

        playlist.repeat = Repeat::One;
        playlist.select(1);
        assert_eq!(playlist.advance(), Some(1));
        // But an explicit Next still moves: a press outranks the mode.
        assert_eq!(playlist.next(), Some(2));
    }

    #[test]
    fn next_and_previous_stop_at_the_ends_unless_repeating_all() {
        let mut playlist = list(3);
        playlist.select(0);
        assert_eq!(playlist.previous(), None);
        playlist.select(2);
        assert_eq!(playlist.next(), None);

        playlist.repeat = Repeat::All;
        playlist.select(0);
        assert_eq!(playlist.previous(), Some(2));
        playlist.select(2);
        assert_eq!(playlist.next(), Some(0));
    }

    #[test]
    fn removing_an_entry_keeps_current_on_the_same_file() {
        let mut playlist = list(4);
        playlist.select(2);

        // Removing something earlier shifts the index down.
        assert!(!playlist.remove(0));
        assert_eq!(playlist.current(), Some(1));
        assert_eq!(playlist.entries()[1].label(), "2.mp4");

        // Removing something later leaves it alone.
        assert!(!playlist.remove(2));
        assert_eq!(playlist.current(), Some(1));

        // Removing what is playing says so, and leaves nothing current.
        assert!(playlist.remove(1));
        assert_eq!(playlist.current(), None);
        // With nothing current there is nowhere to advance to.
        assert_eq!(playlist.advance(), None);
    }

    #[test]
    fn an_out_of_range_remove_is_a_no_op() {
        let mut playlist = list(2);
        playlist.select(1);
        assert!(!playlist.remove(9));
        assert_eq!(playlist.len(), 2);
        assert_eq!(playlist.current(), Some(1));
    }

    #[test]
    fn the_repeat_cycle_reaches_every_mode_and_returns() {
        let mut mode = Repeat::Off;
        let mut seen = vec![mode];
        for _ in 0..3 {
            mode = mode.next();
            seen.push(mode);
        }
        assert_eq!(
            seen,
            vec![Repeat::Off, Repeat::All, Repeat::One, Repeat::Off]
        );
    }
}
