//! Chapters on the seek bar and under the keys (#327).
//!
//! The list is the container's ([`Chapter`], read by the probe); this is
//! what the player makes of it: where the marks go, and where a step lands.

use parallax::clock::ClockTime;
use parallax::elements::demux::Chapter;

/// How far into a chapter "previous" still means the one before. Further
/// in, it means the start of this one — what every player's ⏮ does.
pub const RESTART_AFTER_NS: u64 = 3_000_000_000;

/// The marks' resolution along the bar.
pub const PORTIONS: u16 = 1000;

/// Where the bar is marked, in [`PORTIONS`] of its length: one mark per
/// chapter that starts inside the film. A chapter at the very start needs
/// none — the end of the bar is a mark already.
pub fn marks(chapters: &[Chapter], total: ClockTime) -> Vec<u16> {
    let Some(total) = total.to_option().map(|t| t.nanos()).filter(|t| *t > 0) else {
        return Vec::new();
    };
    let mut marks: Vec<u16> = chapters
        .iter()
        .map(|c| c.start.nanos())
        .filter(|start| *start > 0 && *start < total)
        .map(|start| (start as u128 * u128::from(PORTIONS) / total as u128) as u16)
        .filter(|mark| *mark > 0)
        .collect();
    marks.dedup();
    marks
}

/// The chapter a step from `position_ns` lands on: the next one forward;
/// backward, the start of this one, or the one before when this one has
/// only just begun. `None` when there is nowhere to go.
pub fn step(chapters: &[Chapter], position_ns: u64, forward: bool) -> Option<usize> {
    let position = ClockTime::from_nanos(position_ns);
    if forward {
        return chapters.iter().position(|c| c.start > position);
    }
    let current = Chapter::at(chapters, position)?;
    let into = position_ns.saturating_sub(chapters[current].start.nanos());
    if into > RESTART_AFTER_NS {
        Some(current)
    } else {
        Some(current.saturating_sub(1))
    }
}

/// The title of the chapter at `position_ns`: nothing before the first one,
/// or in one the file does not name.
pub fn title_at(chapters: &[Chapter], position_ns: u64) -> Option<&str> {
    let index = Chapter::at(chapters, ClockTime::from_nanos(position_ns))?;
    title(chapters, index)
}

/// One line of it: everything that shows a title gives it one.
fn title(chapters: &[Chapter], index: usize) -> Option<&str> {
    let title = chapters.get(index)?.title.trim().lines().next()?.trim_end();
    (!title.is_empty()).then_some(title)
}

/// What a list calls chapter `index`: its title, else its number.
pub fn name(chapters: &[Chapter], index: usize) -> String {
    title(chapters, index).map_or_else(|| format!("Chapter {}", index + 1), str::to_owned)
}

/// What to say on going to chapter `index`.
pub fn label(chapters: &[Chapter], index: usize) -> String {
    match title(chapters, index) {
        Some(title) => format!("Chapter {}: {title}", index + 1),
        None => name(chapters, index),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(starts_ms: &[u64]) -> Vec<Chapter> {
        starts_ms
            .iter()
            .map(|ms| Chapter {
                start: ClockTime::from_millis(*ms),
                title: format!("at {ms}"),
            })
            .collect()
    }

    #[test]
    fn the_bar_is_marked_where_chapters_start() {
        let chapters = list(&[0, 600, 1_400]);
        // Nothing at the start; the others at their share of two seconds.
        assert_eq!(marks(&chapters, ClockTime::from_secs(2)), [300, 700]);
        // A chapter at or past the end is not on the bar.
        assert_eq!(marks(&chapters, ClockTime::from_millis(1_400)), [428]);
        // No length, no bar to mark.
        assert!(marks(&chapters, ClockTime::NONE).is_empty());
        assert!(marks(&chapters, ClockTime::ZERO).is_empty());
        assert!(marks(&[], ClockTime::from_secs(2)).is_empty());
    }

    #[test]
    fn a_step_forward_is_the_next_chapter() {
        let chapters = list(&[0, 60_000, 120_000]);
        assert_eq!(step(&chapters, 0, true), Some(1));
        assert_eq!(step(&chapters, 59_999_000_000, true), Some(1));
        assert_eq!(step(&chapters, 60_000_000_000, true), Some(2));
        assert_eq!(step(&chapters, 130_000_000_000, true), None);
        assert_eq!(step(&[], 0, true), None);
    }

    #[test]
    fn a_step_back_restarts_the_chapter_or_goes_to_the_one_before() {
        let chapters = list(&[0, 60_000, 120_000]);
        // Well into the second: its start.
        assert_eq!(step(&chapters, 90_000_000_000, false), Some(1));
        // Just into it: the first.
        assert_eq!(step(&chapters, 61_000_000_000, false), Some(0));
        // In the first there is nothing before: its start.
        assert_eq!(step(&chapters, 1_000_000_000, false), Some(0));
        assert_eq!(step(&chapters, 30_000_000_000, false), Some(0));
        // Before the first chapter of a file that starts late: nowhere.
        assert_eq!(step(&chapters[1..], 1_000_000_000, false), None);
    }

    #[test]
    fn a_chapter_is_called_by_its_number_and_its_name() {
        let mut chapters = list(&[0, 600]);
        chapters[1].title.clear();
        assert_eq!(label(&chapters, 0), "Chapter 1: at 0");
        assert_eq!(label(&chapters, 1), "Chapter 2");
        assert_eq!(name(&chapters, 0), "at 0");
        assert_eq!(name(&chapters, 1), "Chapter 2");
    }

    /// Only a name is worth a place beside the time.
    #[test]
    fn a_position_is_named_when_its_chapter_is() {
        let mut chapters = list(&[1_000, 2_000, 3_000]);
        chapters[1].title = " ".into();
        assert_eq!(title_at(&chapters, 999_999_999), None, "before the first");
        assert_eq!(title_at(&chapters, 1_000_000_000), Some("at 1000"));
        assert_eq!(title_at(&chapters, 2_500_000_000), None, "it has no name");
        assert_eq!(title_at(&chapters, 90_000_000_000), Some("at 3000"));
        assert_eq!(title_at(&[], 0), None);
        chapters[2].title = "\nThe end \r\nand the credits".into();
        assert_eq!(title_at(&chapters, 3_000_000_000), Some("The end"));
        assert_eq!(label(&chapters, 2), "Chapter 3: The end");
    }
}
