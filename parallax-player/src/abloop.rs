//! The A–B loop (#327): play between two marks, over and over.
//!
//! One key walks it: the first press marks the start where the film is, the
//! second marks the end and starts looping, the third lets go. The state is
//! this small enum so the rules — what a press does, when playback goes
//! back — are plain functions of a position, tested without a pipeline.

/// The shortest stretch worth looping: under this a seek back to the start
/// would land past the end again before the picture had moved.
pub const SHORTEST_NS: u64 = 500_000_000;

/// Where the loop is in its three presses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AbLoop {
    /// No loop.
    #[default]
    Off,
    /// The start is marked; playback goes on until the end is.
    From(u64),
    /// Looping between the two, in nanoseconds of stream time.
    Between(u64, u64),
}

/// Why a press did not mark an end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TooShort;

impl AbLoop {
    /// What the loop key makes of this state with the film at `position`.
    ///
    /// The end has to come after the start by [`SHORTEST_NS`]; a press
    /// before that is refused and the start stays marked.
    pub fn press(self, position: u64) -> Result<Self, TooShort> {
        match self {
            Self::Off => Ok(Self::From(position)),
            Self::From(start) if position >= start.saturating_add(SHORTEST_NS) => {
                Ok(Self::Between(start, position))
            }
            Self::From(_) => Err(TooShort),
            Self::Between(..) => Ok(Self::Off),
        }
    }

    /// Where to go back to, once playback at `position` has reached the
    /// loop's end.
    pub fn wrap(self, position: u64) -> Option<u64> {
        match self {
            Self::Between(start, end) if position >= end => Some(start),
            _ => None,
        }
    }

    /// Where a file that ran out goes back to: a loop whose end is at, or
    /// past, the end of the file never sees a position beyond it.
    pub fn restart(self) -> Option<u64> {
        match self {
            Self::Between(start, _) => Some(start),
            _ => None,
        }
    }
}

/// When to go back, given that going back takes a while.
///
/// A seek is asked for and lands later, and between the two — and for a
/// tick or so after the pipeline says it landed, until a picture from the
/// new place is shown — the position is still the old one, past the end.
/// Asking again on each of those ticks is a seek per tick: a loop that
/// stutters or never gets going. So one wrap is asked for, and the next is
/// not until the position has been seen back inside the loop — or until
/// `retry` has passed, for a seek that was lost.
#[derive(Debug, Default)]
pub struct Wrapper {
    asked: Option<std::time::Instant>,
}

impl Wrapper {
    /// Where to seek to now, if anywhere.
    pub fn due(
        &mut self,
        ab: AbLoop,
        position: u64,
        now: std::time::Instant,
        retry: std::time::Duration,
    ) -> Option<u64> {
        let Some(start) = ab.wrap(position) else {
            // Inside the loop, or no loop: the last wrap, if any, landed.
            self.asked = None;
            return None;
        };
        if self.asked.is_some_and(|at| now.duration_since(at) < retry) {
            return None;
        }
        self.asked = Some(now);
        Some(start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: u64 = 1_000_000_000;

    #[test]
    fn three_presses_mark_loop_and_let_go() {
        let from = AbLoop::Off.press(10 * S).unwrap();
        assert_eq!(from, AbLoop::From(10 * S));
        let between = from.press(15 * S).unwrap();
        assert_eq!(between, AbLoop::Between(10 * S, 15 * S));
        assert_eq!(between.press(12 * S).unwrap(), AbLoop::Off);
    }

    #[test]
    fn an_end_at_or_before_the_start_is_refused_and_the_start_kept() {
        let from = AbLoop::From(10 * S);
        assert_eq!(from.press(10 * S), Err(TooShort));
        assert_eq!(from.press(9 * S), Err(TooShort), "after a seek back");
        assert_eq!(from.press(10 * S + SHORTEST_NS - 1), Err(TooShort));
        assert!(from.press(10 * S + SHORTEST_NS).is_ok());
    }

    #[test]
    fn playback_goes_back_at_the_end_and_only_while_looping() {
        let between = AbLoop::Between(10 * S, 15 * S);
        assert_eq!(between.wrap(12 * S), None);
        assert_eq!(between.wrap(15 * S), Some(10 * S));
        assert_eq!(between.wrap(40 * S), Some(10 * S), "a seek past the end");
        // Before the start is not outside the loop: it plays into it.
        assert_eq!(between.wrap(2 * S), None);
        assert_eq!(AbLoop::From(10 * S).wrap(99 * S), None);
        assert_eq!(AbLoop::Off.wrap(99 * S), None);
        assert_eq!(between.restart(), Some(10 * S));
        assert_eq!(AbLoop::From(10 * S).restart(), None);
    }

    /// One wrap is one seek, however many ticks the old position lingers.
    #[test]
    fn a_wrap_is_asked_for_once_until_it_lands() {
        use std::time::{Duration, Instant};
        let ab = AbLoop::Between(1_000, 5_000);
        let retry = Duration::from_secs(1);
        let t0 = Instant::now();
        let mut wrapper = Wrapper::default();
        assert_eq!(wrapper.due(ab, 4_000, t0, retry), None);
        assert_eq!(wrapper.due(ab, 5_000, t0, retry), Some(1_000));
        // Still the old position: the seek is on its way, or has only just
        // been reported and no picture from the new place is up.
        for ms in [10, 50, 400] {
            assert_eq!(
                wrapper.due(ab, 5_100, t0 + Duration::from_millis(ms), retry),
                None
            );
        }
        // Landed; the next time round is a new wrap.
        assert_eq!(
            wrapper.due(ab, 1_200, t0 + Duration::from_millis(500), retry),
            None
        );
        assert_eq!(
            wrapper.due(ab, 5_000, t0 + Duration::from_millis(900), retry),
            Some(1_000)
        );
        // A seek that was lost is asked for again, after a while.
        assert_eq!(
            wrapper.due(ab, 5_000, t0 + Duration::from_millis(1500), retry),
            None
        );
        assert_eq!(
            wrapper.due(ab, 5_000, t0 + Duration::from_millis(1950), retry),
            Some(1_000)
        );
        // No loop, no wrap.
        assert_eq!(wrapper.due(AbLoop::Off, 9_000, t0, retry), None);
    }
}
