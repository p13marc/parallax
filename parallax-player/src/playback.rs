//! Opening and running an entry: probe, build, poll the engine, advance, stop.

use super::*;

impl Player {
    /// Play the entry at `index`.
    ///
    /// The whole open/teardown chain runs through here, and the two rules
    /// that keep it honest are both about what *cannot* happen. An `Engine`
    /// is never dropped without `teardown()` — `PipelineHandle` has no
    /// `Drop`, so dropping one detaches the tasks and leaves a live pipeline
    /// with an open sound device behind. And there is never more than one
    /// teardown in flight: pressing Next three times during one collapses
    /// into a single teardown of the running file and a single probe of the
    /// third target, rather than three overlapping builds.
    ///
    /// Teardown is two steps rather than one because it is bounded-but-slow
    /// (it waits for the tasks to wind down, up to five seconds) and the
    /// interface must stay live through it. The engine is taken *now*, so
    /// `view()` shows the placeholder immediately rather than the last frame
    /// of the previous file.
    pub(super) fn play(&mut self, index: usize) -> Task<Message> {
        self.play_with(index, false)
    }

    /// Play the entry at `index` because the user chose it — which is when
    /// the resume prompt may ask.
    pub(super) fn open(&mut self, index: usize) -> Task<Message> {
        // A rebuild that has not landed yet had a place to come back to:
        // its own film's, not this one's.
        self.resume_at = None;
        self.play_with(index, true)
    }

    fn play_with(&mut self, index: usize, offer: bool) -> Task<Message> {
        // Whatever is playing is being left: remember where.
        self.save_position();
        // Taken before anything can return: a session left behind would be
        // waiting for whatever is opened next.
        let session = self.session.take();
        let Some(location) = self.playlist.select(index) else {
            return Task::none();
        };
        let session = session
            .filter(|(of, _)| *of == location)
            .map(|(_, master)| master);
        // A loop is two places in one film. The same film opened again — a
        // restart, a track change — keeps it; anything else lets it go.
        if self.ab_of.as_ref() != Some(&location) {
            self.ab = abloop::AbLoop::Off;
            self.ab_wrap = abloop::Wrapper::default();
            self.ab_of = None;
        }
        // And so is a turn: the next film is not sideways because this one
        // was.
        if self.view_of.as_ref() != Some(&location) {
            self.view = Default::default();
            self.view_of = None;
        }
        self.seq += 1;
        let entry = self.playlist.entries().get(index);
        let quality = entry
            .and_then(|entry| entry.quality.clone())
            .or_else(|| self.stream.quality.clone());
        let audio = entry.and_then(|entry| entry.audio.clone());
        let request = Request {
            seq: self.seq,
            location,
            quality,
            low_latency: self.stream.low_latency,
            session,
            no_audio: self.stream.no_audio,
            audio,
            languages: self.stream.languages.clone(),
            sign_in: self.stream.sign_in.clone(),
            twitch: self.stream.twitch,
            offer,
        };
        self.status = format!("opening {}…", request.location.label());
        self.opening_since = Instant::now();
        self.reset_transport();

        match self.stage.open() {
            Open::Teardown => {
                let engine = self
                    .engine
                    .take()
                    .expect("Stage::Playing means there is an engine");
                self.stage = Stage::TearingDown {
                    next: Some(request),
                };
                Task::future(async move {
                    engine.teardown().await;
                    Message::TornDown
                })
            }
            // A teardown is already winding the previous pipeline down.
            // Replace its target and spawn nothing: exactly one teardown is
            // in flight, so its `TornDown` is unambiguous when it lands.
            Open::Wait => {
                self.stage = Stage::TearingDown {
                    next: Some(request),
                };
                Task::none()
            }
            // Nothing is running; the outstanding probe (if any) answers a
            // seqnum nobody is waiting for now, and is dropped when it lands.
            Open::Probe => {
                debug_assert!(self.engine.is_none(), "no engine outside Stage::Playing");
                self.stage = Stage::Probing(request.clone());
                probe(request)
            }
        }
    }

    /// The previous pipeline is gone; start whatever was waiting for it.
    pub(super) fn torn_down(&mut self) -> Task<Message> {
        let Stage::TearingDown { next } = std::mem::replace(&mut self.stage, Stage::Idle) else {
            return Task::none();
        };
        match next {
            Some(request) => {
                self.stage = Stage::Probing(request.clone());
                probe(request)
            }
            None => Task::none(),
        }
    }

    /// Build and start the pipeline for a probed file.
    ///
    /// Synchronously, in `update`: `Executor::start` is sync and fast, and
    /// Iced's `tokio` feature runs `update` inside `runtime.enter()`, so the
    /// tasks it spawns find a runtime. Doing it here is what keeps `Engine`
    /// and `PipelineHandle` off the `Send` hook.
    pub(super) fn build(&mut self, seq: u64, result: ProbeCell) -> Task<Message> {
        // Only the probe the user is actually waiting for gets to build. An
        // older one answers a request that has already been superseded, and
        // building it would put the wrong file on screen — or, worse, over a
        // pipeline that is already running.
        if !self.stage.accepts_probe(seq) {
            return Task::none();
        }
        let Stage::Probing(request) = &self.stage else {
            unreachable!("accepts_probe implies Probing")
        };
        let request = request.clone();
        // A cloned message finds the cell already emptied. Iced clones
        // messages on some paths, and the alternative — `Arc::try_unwrap`,
        // which reports a clone as the error "probe result was cloned" —
        // turns a harmless duplicate into a failed open.
        let Some(result) = result.take() else {
            return Task::none();
        };
        self.stage = Stage::Idle;
        debug_assert!(self.engine.is_none(), "building over a live engine");
        // Where the entry is *now*: others may have left the list while the
        // probe was out. Only `play_with` selects, and removing the current
        // entry drops the probe, so the current one is the one asked for.
        let index = self
            .playlist
            .current()
            .filter(|&index| self.playlist.entries()[index].location == request.location);

        let probed = match result {
            Ok(p) => p,
            Err(e) => {
                self.note(Level::Error, format!("{}: {e}", request.location.label()));
                self.status = "no file open".into();
                return self.skip_failed(index);
            }
        };

        // The loop is a live switch, but the demuxer is built with it in the
        // right position so a short file cannot end before the first sync.
        self.options.looping = self.playlist.loops_current();
        match Engine::build(probed, &self.options) {
            Ok(mut engine) => {
                if let Some(entry) = index.and_then(|index| self.playlist.entry_mut(index)) {
                    entry.failed = false;
                    entry.settle_about(&mut engine.source);
                }
                self.status = engine.source.summary();
                if !engine.has_audio() {
                    self.status.push_str(" · video only");
                }
                if let Some(why) = &engine.audio_problem {
                    self.note(Level::Warning, format!("No sound: {why}"));
                }
                for notice in std::mem::take(&mut engine.source.notices) {
                    self.note(Level::Warning, notice);
                }
                self.apply_volume_to(&engine);
                self.engine = Some(engine);
                self.track_serial += 1;
                self.stage = Stage::Playing;
                // Previews are for *this* file now. Nothing is opened here —
                // the second demuxer costs another index parse, and a file
                // nobody scrubs should not pay it (#282).
                // A stream has no index to preview from, and a live one no
                // length to scrub.
                match request.location.path() {
                    Some(path) => self.previews.open(path.to_path_buf()),
                    None => self.previews.close(),
                }
                let left_at = recent::position_of(&self.recent, &request.location);
                let title = self.engine.as_ref().and_then(|e| e.source.about.name());
                recent::remember(&request.location, title.as_deref());
                self.recent = recent::load();
                // Subtitle files beside the film are offered in the menu, not
                // shown: the film may well carry its own (#316).
                let mut load = Task::none();
                if let Some(entry) = index.and_then(|index| self.playlist.entry_mut(index)) {
                    if let Some(path) = request.location.path() {
                        entry.offer(sidecar::detect(path));
                    }
                    if let Some(shown) = entry.subtitle.clone() {
                        load = self.load_subtitle(shown);
                    }
                }
                // A start at or past the end is no place to start.
                let duration = self.duration();
                let rebuilt = self.resume_at.is_some();
                let named_start = request.location.start_at().filter(|start| {
                    self.engine.as_ref().is_some_and(|e| !e.is_live())
                        && duration
                            .to_option()
                            .is_none_or(|duration| *start < duration)
                });
                if let Some(ResumeAt { at, play }) = self.resume_at.take() {
                    self.seek_held(at, play);
                } else if let Some(start) = named_start {
                    // The address names where to start (`t=`), and that
                    // outranks where it was left (#505). It needs nobody to
                    // answer, so an entry reached by advancing starts there
                    // too; a rebuild keeps its own place, above.
                    self.seek_held(start.nanos(), true);
                } else if request.offer
                    && let Some(at) = left_at
                    && let Some(engine) = &self.engine
                {
                    // Held at the very start while the user decides, so
                    // nothing is heard either way.
                    engine.handle().pause();
                    self.paused = true;
                    self.resume_offer = Some(at * 1_000_000);
                }
                // The transport's state belongs to the *player*, not to the
                // pipeline that happens to be running: a rate set before a
                // track change was still shown afterwards while the new
                // pipeline played at 1x, because nothing re-applied it.
                if self.speed != 1.0 {
                    let rate = self.speed;
                    let readout = self.osd.clone();
                    self.set_speed(rate);
                    // Said when a film opens, which is silent then. The same
                    // film rebuilt was already, and what is on screen is what
                    // the key that asked for it did.
                    if rebuilt {
                        self.osd = readout;
                    }
                }
                load
            }
            Err(e) => {
                self.note(Level::Error, format!("{e:#}"));
                self.status = "no file open".into();
                self.skip_failed(index)
            }
        }
    }

    /// An entry could not be opened: mark it, and move on if there is a list.
    ///
    /// "Could not be opened" is deliberately not the same as "did not play".
    /// The counter that stops the skipping is reset when a file actually
    /// presents a frame, not when it builds — otherwise a directory of files
    /// that open and die 200 ms later would be walked forever.
    fn skip_failed(&mut self, index: Option<usize>) -> Task<Message> {
        // A rebuild was to come back to this film's place; the next one
        // starts at its own beginning.
        self.resume_at = None;
        if let Some(index) = index {
            self.playlist.mark_failed(index);
        }
        self.failures += 1;
        if give_up(self.failures, self.playlist.len()) {
            self.note(
                Level::Error,
                "nothing in the playlist could be played — stopping",
            );
            return Task::none();
        }
        if self.playlist.len() <= 1 {
            return Task::none();
        }
        // Not `advance`: under "repeat one" that is this same file again.
        match self.playlist.next() {
            Some(next) => self.play(next),
            None => Task::none(),
        }
    }

    /// Play whatever comes after the file that just ended.
    pub(super) fn advance(&mut self) -> Task<Message> {
        match self.playlist.advance() {
            Some(next) => self.play(next),
            None => {
                self.status = "end of playlist".into();
                self.save_position();
                self.ended = true;
                // What the transport shows: Play, with the chrome up.
                self.paused = true;
                Task::none()
            }
        }
    }

    /// A live stream has ended: the broadcast stopped, or the playlist did.
    ///
    /// Not an error, and not the end of a file. There is nothing to play
    /// again — "repeat one" would reopen a stream that is over, for ever —
    /// so the list is not advanced through it; the last picture stays up
    /// with the transport showing Play, as at the end of a playlist.
    fn live_ended(&mut self) -> Task<Message> {
        self.status = "the stream has ended".into();
        self.note(Level::Info, "The stream has ended");
        self.ended = true;
        self.paused = true;
        Task::none()
    }

    /// The run failed: an error is its one last word, and no `Eos` follows
    /// (#939).
    ///
    /// The list is not advanced. The error stays up to be read, with the
    /// transport showing Play, and Space tries again from the same place.
    pub(super) fn run_failed(&mut self) {
        let seekable = self
            .engine
            .as_ref()
            .is_some_and(|engine| !engine.is_live() && engine.handle().seekable());
        // Where it was headed, if it was on its way: the position is still
        // the one it was leaving. The same for a seek that was taken and
        // then found nothing to play: an address that expired answers so.
        // Once a picture from there was shown, the position is right again.
        // Without pictures nothing tells the two apart: the later one.
        let shown = self
            .engine
            .as_ref()
            .and_then(|engine| engine.mailbox.last_presented())
            .map(|paced| paced.generation > self.seek.left_generation);
        let landed = self.seek.landed.map(ClockTime::from_nanos);
        self.broke_at = match self.seek.target() {
            _ if !seekable => None,
            Some(target) => Some(ClockTime::from_nanos(target)),
            None => match (shown, landed) {
                (Some(false), Some(landed)) => Some(landed),
                (Some(true), Some(_)) | (_, None) => self.position.to_option(),
                (None, Some(_)) => self.position.to_option().max(landed),
            },
        };
        self.position = self.broke_at.unwrap_or(self.position);
        // What was waiting for that seek would set a dead pipeline going.
        self.seek = SeekState::default();
        self.resume_after = None;
        self.repause_from = None;
        self.ended = true;
        self.paused = true;
    }

    /// One machine-readable line, for `scripts/decode_matrix.py` and #270.
    pub(super) fn report(&self) {
        let stats = self
            .engine
            .as_ref()
            .map(|e| e.mailbox.stats())
            .unwrap_or_default();
        let dropped = self.engine.as_ref().map(|e| e.dropped()).unwrap_or(0);
        println!("{}", stats_line(self.position, dropped, &stats));
        if let Some(hls) = self.engine.as_ref().and_then(|engine| engine.hls.as_ref()) {
            println!("{}", stream_line(hls, &self.rebuffer));
        }
    }

    /// Queue what was opened, playing the first only if nothing is.
    pub(super) fn enqueue(&mut self, items: Vec<Location>) -> Task<Message> {
        let (subtitles, films) = split_subtitles(items);
        let first = self.playlist.extend(films);
        let attached = self.attach_subtitles(subtitles, first);
        // A second file turns "repeat all" from a loop into a cycle.
        self.sync_loop();
        // Adding to an idle player starts it; adding to a playing one
        // queues, which is what a drop onto a running film should do.
        let opened = match (first, self.playlist.current()) {
            (Some(index), None) => self.open(index),
            _ => Task::none(),
        };
        Task::batch([attached, opened])
    }

    /// Play the first of what was opened now. Subtitles first, before
    /// anything is torn down: a dropped `.srt` used to stop the film and
    /// then fail to probe (#315).
    pub(super) fn play_now(&mut self, items: Vec<Location>) -> Task<Message> {
        let (subtitles, films) = split_subtitles(items);
        // Played now rather than queued: opening a file while another
        // plays and seeing nothing change looks like the open failed.
        // Anything already queued stays queued, before it.
        let first = self.playlist.extend(films);
        let attached = self.attach_subtitles(subtitles, first);
        let opened = match first {
            Some(index) => {
                self.failures = 0;
                self.sync_loop();
                self.open(index)
            }
            None => Task::none(),
        };
        Task::batch([attached, opened])
    }

    /// Save the frame on screen (#283).
    ///
    /// The frame comes from the mailbox, not from a branch in the pipeline:
    /// it is the decoder's own output, so what lands in the file is the
    /// source frame at full resolution rather than the scaled, letterboxed,
    /// overlaid window. Converting and compressing it is real work, so it
    /// goes to a blocking thread — the interface must not stutter for a
    /// keypress.
    pub(super) fn snapshot(&mut self) -> Task<Message> {
        let Some(engine) = &self.engine else {
            self.note(Level::Warning, "nothing is playing");
            return Task::none();
        };
        let Some(frame) = engine.mailbox.last_presented() else {
            self.note(Level::Warning, "no frame has been shown yet");
            return Task::none();
        };
        // A file's snapshot goes beside the file. A stream has no beside:
        // its goes to the pictures directory, named after the stream.
        let source = match &engine.source.location {
            location::Location::File(path) => path.clone(),
            address => snapshot::stream_source(&address.label()),
        };
        let at = self.position.to_option().map(|p| p.nanos()).unwrap_or(0);

        Task::perform(
            async move {
                tokio::task::spawn_blocking(move || {
                    snapshot::write_png(&frame, &source, at).map_err(|e| format!("{e:#}"))
                })
                .await
                .unwrap_or_else(|e| Err(format!("the snapshot task panicked: {e}")))
            },
            Message::Snapshotted,
        )
    }

    /// Write the running graph out as GraphViz, and say where it went.
    ///
    /// `PARALLAX_DOT_DIR` is the engine's own convention for state-transition
    /// dumps, so a dump asked for by hand lands in the same place.
    pub(super) fn dump_graph(&mut self) {
        let Some(engine) = &self.engine else {
            self.note(Level::Warning, "nothing is playing");
            return;
        };
        let dir = std::env::var("PARALLAX_DOT_DIR").unwrap_or_else(|_| ".".into());
        let path = std::path::Path::new(&dir).join(format!("parallax-{}.dot", std::process::id()));
        let (level, text) = match std::fs::write(&path, engine.dot()) {
            Ok(()) => (Level::Info, format!("wrote {}", path.display())),
            Err(e) => (
                Level::Warning,
                format!("could not write {}: {e}", path.display()),
            ),
        };
        self.note(level, text);
    }

    fn reset_transport(&mut self) {
        self.position = ClockTime::ZERO;
        // With no engine nothing looks for the next ones (`poll`).
        self.cues.clear();
        self.paused = false;
        self.ended = false;
        self.broke_at = None;
        self.repause_from = None;
        self.hushed = false;
        self.seek = SeekState::default();
        self.live_jump = None;
        self.resume_offer = None;
        self.resume_after = None;
        self.rebuffer = rebuffer::Rebuffer::default();
        self.buffering = None;
        // The bar that reported the hover is about to be unmounted, and an
        // unmounted widget sends no `on_exit`.
        self.chrome_hovered = false;
        // Dropping the thumbnailer here is what "closing the player leaves no
        // orphaned decoder" means (#282): it owns a `File`, a demuxer index
        // and a decoder with its arena, none of which the next file wants.
        self.previews.close();
    }

    /// Everything the interface re-reads on a tick.
    ///
    /// Returns whatever the pipeline's news asks for — today, opening the
    /// next file when this one ends.
    pub(super) fn poll(&mut self) -> Task<Message> {
        self.expire_notices();

        let Some(engine) = &mut self.engine else {
            return Task::none();
        };
        // A run that failed on its way to a place never got there.
        self.position = self.broke_at.unwrap_or_else(|| engine.position());
        // A file that reached the screen is a file that played, whatever
        // happens to it next: that is what stops the failure-skipping.
        if engine.mailbox.stats().presented > 0 {
            self.failures = 0;
        }

        // The cues on screen, against the same running time the widget paces
        // to — so a subtitle and the frame it belongs to appear together.
        let now = engine
            .mailbox
            .clock()
            .map(|clock| clock.now())
            .unwrap_or(ClockTime::NONE);
        self.cues = engine.cues.active(now);
        if let Some(from) = self.repause_from
            && engine.mailbox.stats().presented > from
            && self.resume_after.is_none()
        {
            engine.handle().pause();
            self.paused = true;
            self.repause_from = None;
            self.hushed = false;
            // Fields, not `apply_volume_to`: `engine` borrows `self.engine`.
            engine.set_volume(volume_factor(self.muted, self.volume_db));
        }
        // A sidecar is the whole file up front, so it is looked up against
        // the media position — which a seek, a rate change and going
        // backwards all keep honest (#316). Running time drifts from it.
        if let Some(sidecar) = self
            .playlist
            .current_entry()
            .and_then(|entry| entry.subtitle.as_ref())
            .and_then(|subtitle| self.sidecars.get(subtitle))
        {
            self.cues = sidecar.active(self.position);
        }

        let mut ended = false;
        let mut broke = false;
        let mut resumed = false;
        let messages = engine.poll_bus();
        for message in &messages {
            match &message.kind {
                MessageKind::SeekDone { seqnum, .. } => {
                    if let Some((sent, target)) = self.seek.in_flight
                        && sent == *seqnum
                    {
                        self.seek.in_flight = None;
                        self.seek.sent = None;
                        self.seek.landed = Some(target);
                        self.seeks_landed = (self.seeks_landed.0 + 1, (target / 1000) as i64);
                    }
                    if self.resume_after.map(|(s, _)| s) == Some(*seqnum) {
                        resumed = true;
                    }
                }
                MessageKind::Error { error, .. } => {
                    self.note(Level::Error, format!("{}: {error}", message.source));
                    broke = true;
                }
                MessageKind::Warning { warning, .. } => {
                    tracing::warn!("{warning}");
                    self.note(Level::Warning, format!("{}: {warning}", message.source));
                }
                MessageKind::Info { info } => self.note(Level::Info, info.clone()),
                MessageKind::Buffering { percent, .. } => {
                    self.diagnostics.buffering = Some(*percent);
                }
                MessageKind::DownloadProgress { ranges, total, .. } => {
                    let have = ranges.iter().map(|(from, to)| to - from).sum();
                    self.diagnostics.downloaded = Some((have, *total));
                }
                MessageKind::Qos {
                    proportion,
                    jitter_ns,
                    ..
                } => {
                    // A rate advisory, not an event: the newest one is the
                    // only one worth showing.
                    self.diagnostics.qos = Some((*proportion, *jitter_ns));
                }
                MessageKind::NewClock { clock_name } => {
                    self.diagnostics.clock = Some(clock_name.clone());
                }
                MessageKind::ClockLost => self.diagnostics.clock = None,
                MessageKind::DurationChanged {
                    duration: Some(duration),
                } => {
                    // A duration the container did not know at probe time.
                    // Without this the seek bar stays a "live / unknown
                    // length" label for a file that has since said.
                    if let Some(engine) = &mut self.engine {
                        engine.source.duration = *duration;
                    }
                }
                // The end of the stream, as an *edge*. Deliberately not
                // `mailbox.end_reason()`, which is a level that stays set —
                // and which the sink raises when the EOS *event* arrives,
                // with frames still queued and the whole audio device buffer
                // still to play. This is posted after every task finished.
                //
                // It is also scoped to this engine: the bus dies with it, so
                // nothing a teardown leaves behind can reach the player and
                // advance the playlist a second time. A
                // `PipelineHandle::ended()` future would.
                MessageKind::Eos => ended = true,
                _ => {}
            }
        }

        if broke {
            self.run_failed();
            resumed = false;
        }

        if let Some(engine) = &self.engine
            && let Some(reason) = engine.mailbox.end_reason()
        {
            self.status = format!("{} · {reason:?}", engine.source.summary());
        }

        // The A–B loop (#327): back to the start once the end is reached.
        // Not while a seek is on its way, and once a wrap — the position
        // is the old one until a picture from the new place is shown, which
        // is later than the seek being reported done (`abloop::Wrapper`).
        if !self.ended
            && self.seek.target().is_none()
            && let Some(position) = self.position.to_option()
            && let Some(start) =
                self.ab_wrap
                    .due(self.ab, position.nanos(), Instant::now(), SEEK_SUPERSEDE)
        {
            self.loop_back(start);
        }

        self.dispatch_seek();

        // The resume seek landed — or never reported back, and the user has
        // waited long enough.
        if resumed
            || self
                .resume_after
                .is_some_and(|(_, at)| at.elapsed() >= SEEK_SUPERSEDE)
        {
            self.release_resume();
        }

        self.watch_the_stream();

        if ended && matches!(self.stage, Stage::Playing) {
            if self.live() {
                return self.live_ended();
            }
            // A loop whose end is the end of the file: the file ran out
            // before any position past the mark was seen.
            if let Some(start) = self.ab.restart() {
                return self.restart_at(start, true);
            }
            return self.advance();
        }
        Task::none()
    }

    /// Wait for a stream that has run dry rather than stutter through it
    /// ([`rebuffer`]), and say so.
    ///
    /// Only while the viewer means it to play: their pause is theirs (and
    /// ends a wait without resuming), and while a seek lands, or the opening
    /// seek holds the pipeline, the pipeline's pause is someone else's.
    fn watch_the_stream(&mut self) {
        let Some(engine) = &self.engine else {
            return;
        };
        let Some(hls) = &engine.hls else {
            return;
        };
        if self.paused || self.ended {
            self.rebuffer.forget();
            self.buffering = None;
            return;
        }
        let settled = matches!(self.stage, Stage::Playing)
            && self.seek.target().is_none()
            && self.resume_after.is_none()
            && self.repause_from.is_none();
        if settled {
            self.buffering = self
                .rebuffer
                .tick(hls, engine.handle(), self.position, self.speed)
                .map(|progress| format!("Buffering… {progress} %"));
        }
    }

    /// Rebuild the current file, resuming where it was.
    ///
    /// The whole graph is fixed at `start()`: no dynamic re-link, and the
    /// ALSA sink is opened once for one device. Anything that changes how the
    /// pipeline is *built* therefore goes through here, which is a visible
    /// hitch and honest about being one.
    pub(super) fn reopen_current(&mut self) -> Task<Message> {
        let Some(index) = self.playlist.current() else {
            return Task::none();
        };
        // A paused film stays paused across a track or device change, and
        // nothing of its opening is seen or heard on the way (#315).
        let play = !self.paused && !self.ended;
        let position = self.position.to_option().map(|p| p.nanos());
        let at = match (self.seek.target(), position) {
            (Some(target), _) => target,
            (None, Some(at)) if play => at,
            // The same picture stays up.
            (None, Some(at)) => self.up_to_the_picture(at),
            (None, None) => 0,
        };
        // A live stream has no "where it was": it is rejoined at the edge.
        // Nor has anything else that cannot seek, and asking it to would
        // only say so.
        let seekable = self
            .engine
            .as_ref()
            .is_some_and(|engine| engine.handle().seekable());
        self.resume_at = if self.live() || !seekable {
            None
        } else {
            (at > 0 || !play).then_some(ResumeAt { at, play })
        };
        // The same stream, so the same viewing session where there is such
        // a thing: on Twitch a quality change that asked for the stream
        // anew sat through its advertisement anew.
        self.session = self
            .engine
            .as_ref()
            .and_then(|engine| engine.hls.as_ref())
            .and_then(|hls| hls.master())
            .zip(self.playlist.entries().get(index))
            .map(|(master, entry)| (entry.location.clone(), master));
        // And the same sound: a quality chosen, a device changed, must not
        // change the language. Nothing else could promise that — the
        // viewer's languages may match none of the renditions, and the
        // language the stream was made in is known only when it is
        // resolved anew.
        let playing = self
            .engine
            .as_ref()
            .and_then(|engine| engine.hls.as_ref())
            .and_then(|hls| hls.audio())
            .map(|rendition| rendition.name.clone());
        if let (Some(name), Some(entry)) = (playing, self.playlist.current_entry_mut())
            && entry.audio.is_none()
        {
            entry.audio = Some(name);
        }
        // Nor is it an answer to the resume prompt: held at zero until there
        // is one, the film would come back paused there, and forget the
        // place on offer.
        if self.resume_offer.is_some() {
            return self.open(index);
        }
        self.play(index)
    }

    /// Stop playing, without opening anything else.
    pub(super) fn stop_playback(&mut self) -> Task<Message> {
        self.save_position();
        self.resume_at = None;
        self.status = "no file open".into();
        self.ab = abloop::AbLoop::Off;
        self.ab_wrap = abloop::Wrapper::default();
        self.ab_of = None;
        self.reset_transport();
        match std::mem::replace(&mut self.stage, Stage::Idle) {
            Stage::Playing => {
                let engine = self
                    .engine
                    .take()
                    .expect("Stage::Playing means there is an engine");
                self.stage = Stage::TearingDown { next: None };
                Task::future(async move {
                    engine.teardown().await;
                    Message::TornDown
                })
            }
            Stage::TearingDown { .. } => {
                self.stage = Stage::TearingDown { next: None };
                Task::none()
            }
            // An outstanding probe answers nobody: what it was opening is no
            // longer wanted.
            Stage::Probing(_) | Stage::Idle => Task::none(),
        }
    }
}
