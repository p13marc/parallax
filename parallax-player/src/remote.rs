//! MPRIS: what the player tells the desktop about itself, and what the
//! desktop asks of it.

use super::*;

impl Player {
    /// What the desktop's media controls are shown (#318).
    pub(super) fn remote_state(&self) -> mpris::State {
        use mpris::Status;
        let length_us = self
            .duration()
            .to_option()
            .map(|d| (d.nanos() / 1000) as i64);
        let track = self.engine.as_ref().map(|engine| mpris::Track {
            id: self.track_serial,
            // The channel is the artist, so the title is the title alone —
            // and an untitled broadcast is its address, not the channel
            // twice.
            title: match (&engine.source.about.title, &engine.source.about.by) {
                (Some(title), _) => title.clone(),
                (None, Some(_)) => engine.source.location.label(),
                (None, None) => self.media_title(),
            },
            artist: engine.source.about.by.clone(),
            url: remote_url(&engine.source.location),
            length_us,
        });
        let status = match &self.engine {
            None => Status::Stopped,
            Some(_) if self.ended => Status::Stopped,
            Some(_) if self.paused || self.resume_offer.is_some() => Status::Paused,
            Some(_) => Status::Playing,
        };
        let slowest = SPEEDS.iter().copied().fold(f64::INFINITY, f64::min);
        let fastest = SPEEDS.iter().copied().fold(0.0, f64::max);
        mpris::State {
            status,
            track,
            volume: f64::from(volume_factor(self.muted, self.volume_db)),
            rate: self.speed,
            rates: (slowest, fastest),
            repeat: self.playlist.repeat,
            can_next: self.playlist.next().is_some(),
            can_previous: self.playlist.previous().is_some(),
            can_seek: self.engine.is_some() && !self.live(),
            fullscreen: self.fullscreen,
            seeked: self.seeks_landed,
        }
    }

    /// What the desktop's media controls asked (#318): the player's own
    /// gesture where it has one, so a remote press and a key press cannot
    /// mean different things.
    pub(super) fn remote(&mut self, command: mpris::Command) -> Task<Message> {
        use mpris::Command;
        let open = self.engine.is_some();
        let playing = open && !self.paused && !self.ended && self.resume_offer.is_none();
        match command {
            Command::Raise => self.handle(Message::Raise),
            Command::Quit => self.handle(Message::Quit),
            Command::PlayPause => self.handle(Message::TogglePause),
            Command::Play if open && !playing => self.handle(Message::TogglePause),
            // Nothing open, but something chosen and between files: open it.
            Command::Play if !open && matches!(self.stage, Stage::Idle) => {
                match self.playlist.current() {
                    Some(index) => self.open(index),
                    None => Task::none(),
                }
            }
            Command::Pause if playing => self.handle(Message::TogglePause),
            Command::Play | Command::Pause => Task::none(),
            // Paused at the start: the player has no state between that and
            // closing the file, and closing it would lose the playlist's
            // place.
            Command::Stop => {
                let paused = if playing {
                    self.handle(Message::TogglePause)
                } else {
                    Task::none()
                };
                if open && !self.ended && !self.live() {
                    self.resume_offer = None;
                    self.aim(0);
                }
                paused
            }
            Command::Next => self.handle(Message::Next),
            Command::Previous => self.handle(Message::Previous),
            Command::Seek(offset_us) => self.remote_seek(offset_us.saturating_mul(1000)),
            Command::SetPosition { track, at_us } => {
                let current = open.then(|| mpris::track_path(self.track_serial));
                let length_us = self
                    .duration()
                    .to_option()
                    .map(|d| (d.nanos() / 1000) as i64);
                // An answer about a track that is no longer playing, or a
                // position it does not have, is ignored, as the
                // specification asks.
                let Some(at_ns) = remote_position_ns(at_us) else {
                    return Task::none();
                };
                if current.as_deref() != Some(track.as_str())
                    || self.live()
                    || length_us.is_some_and(|length| at_us > length)
                {
                    return Task::none();
                }
                self.resume_offer = None;
                self.aim(at_ns);
                self.restart_if_ended(true)
            }
            Command::OpenUri(uri) => match Location::of_uri(&uri) {
                Some(location) => self.handle(Message::Open(vec![location])),
                None => {
                    self.note(Level::Warning, format!("cannot open {uri}"));
                    Task::none()
                }
            },
            // Nothing on the bus is checked before it arrives, and a NaN
            // passes every comparison and every clamp.
            Command::Volume(volume) if !volume.is_finite() => Task::none(),
            Command::Rate(rate) if !rate.is_finite() => Task::none(),
            Command::Volume(volume) => {
                if volume <= 0.0 {
                    self.muted = true;
                } else {
                    self.volume_db = (20.0 * volume.log10()).clamp(-40.0, 6.0) as f32;
                    self.muted = false;
                }
                self.apply_volume();
                Task::none()
            }
            // Zero is a pause, by the specification.
            Command::Rate(rate) if rate <= 0.0 => {
                if playing {
                    self.handle(Message::TogglePause)
                } else {
                    Task::none()
                }
            }
            Command::Rate(rate) => {
                let (slowest, fastest) = self.remote_state().rates;
                self.handle(Message::SpeedTo(rate.clamp(slowest, fastest)))
            }
            Command::Loop(repeat) => {
                self.playlist.repeat = repeat;
                self.sync_loop();
                Task::none()
            }
            Command::Fullscreen(on) if on != self.fullscreen => {
                self.handle(Message::ToggleFullscreen)
            }
            Command::Fullscreen(_) => Task::none(),
        }
    }

    /// A media control's relative seek (#318): what an arrow key does, at
    /// any offset — and past the end it is the next file, as the
    /// specification has it.
    fn remote_seek(&mut self, offset_ns: i64) -> Task<Message> {
        if self.engine.is_none() {
            return Task::none();
        }
        if !self.live()
            && let Some(total) = self.duration().to_option()
            && self.seek_origin_ns().saturating_add(offset_ns) >= total.nanos() as i64
        {
            return self.handle(Message::Next);
        }
        self.resume_offer = None;
        self.seek_relative_ns(offset_ns);
        self.restart_if_ended(true)
    }
}

/// `xesam:url` for what is playing: a file's URI, or the address as it was
/// opened — unless it carries a user and password or a query. The bus is
/// readable by anything in the session, and a signed address keeps its
/// token in the query; a query cannot be told apart from one that holds
/// only an id, so no address with one is published. (A YouTube address is
/// opened as `youtube.com/…`; the googlevideo one, credentials in its path,
/// is never the one opened.)
pub(super) fn remote_url(location: &Location) -> Option<String> {
    match location {
        Location::File(path) => Some(instance::file_uri(path)),
        Location::Url(url) => {
            let rest = url.split_once("://").map_or(url.as_str(), |(_, rest)| rest);
            let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
            (!authority.contains('@') && !url.contains('?')).then(|| url.clone())
        }
    }
}

/// An MPRIS position (µs, signed, off the bus) as nanoseconds, or `None`
/// for one before the start or past what the player's clock can name.
pub(super) fn remote_position_ns(at_us: i64) -> Option<u64> {
    u64::try_from(at_us).ok()?.checked_mul(1000)
}
