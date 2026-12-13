//! The followed Twitch channels that are live (#509): on the welcome screen
//! and in a panel of their own, asked for while either is on screen — when
//! it comes up, then every minute — and never otherwise. Signed out, there
//! is no list at all rather than an empty one.

use std::time::{Duration, Instant};

use iced::Task;

use super::{Message, Player};
use crate::{signin, twitch};

/// How often the list is asked for while it is on screen.
pub(super) const EVERY: Duration = Duration::from_secs(60);

/// The list, and asking for it.
#[derive(Debug, Default)]
pub(super) struct Following {
    /// Whether its panel is on screen.
    pub(super) open: bool,
    /// The live channels, most watched first, as last answered.
    pub(super) live: Vec<twitch::Followed>,
    /// Why the last ask did not work.
    pub(super) problem: Option<String>,
    /// When the last answer came; `None` asks at the next chance.
    answered: Option<Instant>,
    busy: bool,
    /// Counts the asks, so an answer for a sign-in since undone is dropped.
    asks: u64,
}

impl Following {
    /// Whether an ask is out.
    pub(super) fn busy(&self) -> bool {
        self.busy
    }

    /// The newest ask's number: what its answer carries.
    #[cfg(test)]
    pub(super) fn last_ask(&self) -> u64 {
        self.asks
    }
}

impl Player {
    /// Open or close the panel. Opening asks at once.
    pub(super) fn toggle_following(&mut self) -> Task<Message> {
        self.activity();
        // Signed out there is no panel to open: one opened unseen would
        // still take the next Escape.
        if self.twitch.is_none() {
            self.following.open = false;
            return Task::none();
        }
        self.following.open = !self.following.open;
        if !self.following.open {
            return Task::none();
        }
        // One sheet at a time: Escape closes what is on screen.
        self.show_about = false;
        self.show_shortcuts = false;
        self.accounts.open = false;
        self.following.answered = None;
        self.ask_following_if_due()
    }

    /// Whether the list is on screen: signed in to Twitch, and the panel
    /// up or nothing playing (the welcome screen).
    fn following_shown(&self) -> bool {
        self.twitch.is_some() && (self.following.open || self.engine.is_none())
    }

    /// Ask Twitch again when the list is on screen and its answer is a
    /// minute old, or there is none. Run on every tick.
    pub(super) fn ask_following_if_due(&mut self) -> Task<Message> {
        let stale = self
            .following
            .answered
            .is_none_or(|at| at.elapsed() >= EVERY);
        if !self.following_shown() || self.following.busy || !stale {
            return Task::none();
        }
        self.following.busy = true;
        self.following.asks += 1;
        let serial = self.following.asks;
        Task::perform(signin::followed(), move |answer| {
            Message::Following(serial, answer)
        })
    }

    /// What Twitch answered, unless it was overtaken.
    pub(super) fn following_answered(
        &mut self,
        serial: u64,
        answer: Result<Vec<twitch::Followed>, String>,
    ) {
        if serial != self.following.asks {
            return;
        }
        self.following.busy = false;
        self.following.answered = Some(Instant::now());
        match answer {
            Ok(live) => {
                self.following.live = live;
                self.following.problem = None;
            }
            Err(why) => self.following.problem = Some(why),
        }
    }

    /// Signed in anew or out: what was listed was someone else's, or
    /// nobody's. An answer still out is dropped.
    pub(super) fn forget_following(&mut self) {
        let asks = self.following.asks + 1;
        self.following = Following {
            open: self.following.open && self.twitch.is_some(),
            asks,
            ..Following::default()
        };
    }
}
