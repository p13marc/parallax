//! The Accounts panel's behaviour (#506): choosing whose session the
//! services see, asking whether YouTube sees it, and signing in to and out
//! of Twitch (#507). The panel itself is `ui::panels::accounts`; what a
//! sign-in is, `signin`.

use super::*;

/// The panel's state.
#[derive(Debug, Default)]
pub(super) struct Accounts {
    /// Open or not.
    pub(super) open: bool,
    /// The browsers with a cookie store here, looked for when the panel
    /// opens: a browser installed since is found by opening it again.
    pub(super) browsers: Vec<signin::SignIn>,
    /// Whether the player runs in its Flatpak, where only Firefox can be
    /// offered (`signin::sandboxed`), looked at when the panel opens.
    pub(super) sandboxed: bool,
    /// What the last check of the YouTube sign-in said.
    pub(super) youtube: Check,
    /// Counts the checks, so the answer to one overtaken by another — the
    /// viewer chose again while yt-dlp was still out — is dropped.
    pub(super) checks: u64,
    /// What signing in to or out of Twitch is doing.
    pub(super) twitch: Work,
    /// Counts the Twitch sign-ins and outs, for the same reason.
    pub(super) twitch_asks: u64,
}

/// Signing in to or out of Twitch.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) enum Work {
    /// Nothing under way.
    #[default]
    Idle,
    /// Under way: reading the browser, asking Twitch, the keyring.
    Busy,
    /// It did not work, and this is why.
    Failed(String),
    /// Signed out here, but the keyring did not forget the session, and
    /// this is why: the panel offers to forget it again. Signing out still
    /// takes effect at once, so a keyring that is gone cannot keep anyone
    /// signed in.
    LeftBehind(String),
}

/// Whether YouTube sees the viewer signed in, as far as is known.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) enum Check {
    /// Not asked since the sign-in was chosen.
    #[default]
    Unknown,
    /// yt-dlp is out asking.
    Checking,
    /// The subscriptions feed answered: YouTube sees someone signed in.
    SignedIn,
    /// It did not, and this is why, in words.
    Failed(String),
}

impl Player {
    /// Open the panel, or close it. Opening looks for the browsers here and,
    /// when a sign-in is set and has not been checked, checks it.
    pub(super) fn toggle_accounts(&mut self) -> Task<Message> {
        self.activity();
        self.accounts.open = !self.accounts.open;
        if !self.accounts.open {
            return Task::none();
        }
        // One sheet at a time: Escape closes what is on screen.
        self.show_about = false;
        self.show_shortcuts = false;
        self.following.open = false;
        self.accounts.sandboxed = signin::sandboxed();
        // Some twenty directories of the home, read off the interface's
        // thread: a home on a network share can take its time.
        let look = Task::perform(
            async {
                tokio::task::spawn_blocking(signin::browsers_here)
                    .await
                    .unwrap_or_default()
            },
            Message::BrowsersFound,
        );
        let check = if self.accounts.youtube == Check::Unknown {
            self.check_sign_in()
        } else {
            Task::none()
        };
        Task::batch([look, check])
    }

    /// Sign in through `sign_in`, or out with `None`: remembered, used from
    /// the next address opened, and checked.
    pub(super) fn sign_in_with(&mut self, sign_in: Option<signin::SignIn>) -> Task<Message> {
        self.activity();
        // Remembered even when it is already in use: the command line's,
        // chosen here, becomes the remembered one, as the panel says.
        self.sign_in = sign_in.clone();
        self.remember_settings(true);
        if sign_in == self.stream.sign_in && self.accounts.youtube != Check::Unknown {
            return Task::none();
        }
        self.stream.sign_in = sign_in;
        self.accounts.youtube = Check::Unknown;
        self.check_sign_in()
    }

    /// Ask yt-dlp whether YouTube sees the sign-in in use. Nothing to ask
    /// when there is none.
    pub(super) fn check_sign_in(&mut self) -> Task<Message> {
        self.accounts.checks += 1;
        let Some(sign_in) = self.stream.sign_in.clone() else {
            self.accounts.youtube = Check::Unknown;
            return Task::none();
        };
        self.accounts.youtube = Check::Checking;
        let serial = self.accounts.checks;
        Task::perform(
            async move {
                youtube::Resolver::new()
                    .with_sign_in(Some(sign_in))
                    .check_sign_in()
                    .await
                    .map_err(|e| why_not_signed_in(&e))
            },
            move |result| Message::SignInChecked(serial, result),
        )
    }

    /// Sign in to Twitch as the browser chosen above is: its session is
    /// read, checked with Twitch, and kept in the keyring.
    pub(super) fn sign_in_to_twitch(&mut self) -> Task<Message> {
        self.activity();
        self.accounts.twitch_asks += 1;
        let Some(sign_in) = self.stream.sign_in.clone() else {
            self.accounts.twitch = Work::Failed(
                "choose the browser you are signed in to twitch.tv with, above".into(),
            );
            return Task::none();
        };
        self.accounts.twitch = Work::Busy;
        let serial = self.accounts.twitch_asks;
        Task::perform(signin::sign_in_to_twitch(sign_in), move |result| {
            Message::TwitchSignedIn(serial, result)
        })
    }

    /// What signing in to Twitch came to, unless it has been overtaken.
    pub(super) fn twitch_signed_in(&mut self, serial: u64, result: Result<twitch::Viewer, String>) {
        if serial != self.accounts.twitch_asks {
            return;
        }
        match result {
            Ok(viewer) => {
                self.twitch = Some(viewer.display_name);
                self.stream.twitch = true;
                self.accounts.twitch = Work::Idle;
                self.remember_settings(true);
                self.forget_following();
            }
            Err(why) => self.accounts.twitch = Work::Failed(why),
        }
    }

    /// Sign out of Twitch: from now on as a guest, and the keyring forgets
    /// the session — or, signed out already, forget what an earlier sign-out
    /// left in it.
    pub(super) fn sign_out_of_twitch(&mut self) -> Task<Message> {
        self.activity();
        self.accounts.twitch_asks += 1;
        self.twitch = None;
        self.stream.twitch = false;
        self.remember_settings(true);
        self.forget_following();
        self.accounts.twitch = Work::Busy;
        let serial = self.accounts.twitch_asks;
        Task::perform(signin::sign_out_of_twitch(), move |result| {
            Message::TwitchSignedOut(serial, result)
        })
    }

    /// What signing out came to, unless it has been overtaken.
    pub(super) fn twitch_signed_out(&mut self, serial: u64, result: Result<(), String>) {
        if serial != self.accounts.twitch_asks {
            return;
        }
        self.accounts.twitch = match result {
            Ok(()) => Work::Idle,
            Err(why) => Work::LeftBehind(why),
        };
    }

    /// What a check said, unless another has been asked since.
    pub(super) fn sign_in_checked(&mut self, serial: u64, result: Result<(), String>) {
        if serial != self.accounts.checks {
            return;
        }
        self.accounts.youtube = match result {
            Ok(()) => Check::SignedIn,
            Err(why) => Check::Failed(why),
        };
    }
}

/// A failed check, in the panel's words: what to do about the common case,
/// and otherwise yt-dlp's first sentence — the rest of its message is links
/// to its FAQ.
pub(super) fn why_not_signed_in(error: &youtube::YoutubeError) -> String {
    // Their point is what to install, which a cut at the first sentence
    // loses: yt-dlp's reason sits inside them, and has sentences of its own.
    if let youtube::YoutubeError::Keyring(_) | youtube::YoutubeError::NeedsRuntime(_) = error {
        return error.to_string();
    }
    if let youtube::YoutubeError::Refused(why) = error
        && why.contains("Login details are needed")
    {
        return "not signed in there — sign in to youtube.com in that browser, then check again"
            .into();
    }
    let text = error.to_string();
    match text.split_once(". ") {
        Some((first, _)) => format!("{first}."),
        None => text,
    }
}
