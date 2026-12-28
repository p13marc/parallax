//! Seeking, frame stepping, the live edge and playback speed.

use super::*;

impl Player {
    pub(super) fn seek_relative(&mut self, secs: i64) {
        self.seek_relative_ns(secs.saturating_mul(1_000_000_000));
    }

    /// `Home` and `End` (#325). The end is the end: the file finishes there
    /// and the playlist goes on, as it would have.
    pub(super) fn jump_to(&mut self, edge: Edge) -> Task<Message> {
        if self.engine.is_none() {
            return Task::none();
        }
        if self.live() {
            match edge {
                Edge::Start => {
                    self.refuse_live("it cannot be wound back");
                }
                Edge::End => self.go_live(),
            }
            return Task::none();
        }
        let target = match edge {
            Edge::Start => 0,
            Edge::End => match self.duration().to_option() {
                Some(total) => total.nanos().saturating_sub(1),
                None => {
                    self.note(Level::Warning, "this file does not state its length");
                    return Task::none();
                }
            },
        };
        self.aim(target);
        self.restart_if_ended(true)
    }

    /// To the next chapter, or back one (#327): to the frame, since a
    /// chapter starts where the file says and not at the keyframe before.
    pub(super) fn chapter_step(&mut self, forward: bool) -> Task<Message> {
        if self.source().is_none() {
            return Task::none();
        }
        if self.chapters().is_empty() {
            self.flash("No chapters");
            return Task::none();
        }
        let from = self.seek_origin_ns().max(0) as u64;
        let Some(index) = crate::chapters::step(self.chapters(), from, forward) else {
            self.flash(if forward {
                "Last chapter"
            } else {
                "First chapter"
            });
            return Task::none();
        };
        self.go_to_chapter(index)
    }

    /// To the start of chapter `index`.
    pub(super) fn go_to_chapter(&mut self, index: usize) -> Task<Message> {
        let chapters = self.chapters();
        let Some(chapter) = chapters.get(index) else {
            return Task::none();
        };
        let start = chapter.start.nanos();
        let label = crate::chapters::label(chapters, index);
        // It answers the resume prompt, as every seek does — here and not
        // with the others in `handle`, where a press that finds no chapter
        // would withdraw it too.
        self.resume_offer = None;
        self.aim(start);
        self.seek.accurate = true;
        self.flash(label);
        self.restart_if_ended(true)
    }

    /// Where a relative seek counts from: where the last press aimed, not
    /// `position()` — until the seek's Segment lands that still reports the
    /// old position, so a second press would walk from there and undo the
    /// first.
    pub(super) fn seek_origin_ns(&self) -> i64 {
        self.seek.target().map(|t| t as i64).unwrap_or_else(|| {
            self.position
                .to_option()
                .map(|p| p.nanos() as i64)
                .unwrap_or(0)
        })
    }

    pub(super) fn seek_relative_ns(&mut self, offset_ns: i64) {
        if self.live() {
            // Forwards on a live stream there is one place to go: where
            // the broadcast is now. Backwards there is none — the window
            // behind is the origin's, and it is seconds long.
            if offset_ns > 0 {
                self.go_live();
            } else {
                self.refuse_live("it cannot be wound back");
            }
            return;
        }
        let mut target = self.seek_origin_ns().saturating_add(offset_ns).max(0);
        // A duration of NONE means *unknown* (MKV with no Segment Duration),
        // not an empty file — clamping against zero sends every seek to the
        // start.
        if let Some(total) = self.duration().to_option() {
            target = target.min(total.nanos().saturating_sub(1) as i64);
        }
        self.aim(target as u64);
    }

    /// Put a live stream back at its live edge (#350): what a viewer who
    /// paused, or whose machine fell behind, presses → for.
    ///
    /// A seek to the end, which is the one seek a live `HlsSrc` takes —
    /// flushing, so what the pipeline still holds of the old position is
    /// dropped and the jump is seen at once. Not a rebuild: nothing is
    /// opened again, so nothing of the stream's opening is sat through
    /// again either.
    fn go_live(&mut self) {
        let Some(engine) = &self.engine else {
            return;
        };
        if self.ended {
            self.note(Level::Info, "The stream has ended");
            return;
        }
        let now = Instant::now();
        if self
            .live_jump
            .is_some_and(|at| now.saturating_duration_since(at) < LIVE_JUMP_EVERY)
        {
            return;
        }
        // Past the seekability gate, which is about positions: a live
        // stream has none, and declares itself unseekable.
        let seek = SeekEvent::new(SegmentFormat::Time, SeekPosition::end(0));
        if !engine.handle().dispatch_event_upstream(Event::Seek(seek)) {
            return;
        }
        self.live_jump = Some(now);
        // Going live is watching live: a paused stream at "the edge" would
        // be behind it again by the time it was resumed.
        if self.paused {
            engine.handle().resume();
            self.paused = false;
        }
        self.flash("Live");
    }

    /// The A–B loop key (#327).
    pub(super) fn loop_mark(&mut self) {
        use abloop::AbLoop;
        if self.engine.is_none() || self.refuse_live("it has no two points to loop between") {
            return;
        }
        let position = self.seek_origin_ns().max(0) as u64;
        match self.ab.press(position) {
            Ok(next) => {
                self.ab = next;
                self.ab_of = self.playlist.current_entry().map(|e| e.location.clone());
                match next {
                    AbLoop::From(_) => self.flash("Loop: start marked"),
                    AbLoop::Between(start, _) => {
                        self.flash("Loop on");
                        self.loop_back(start);
                    }
                    AbLoop::Off => self.flash("Loop off"),
                }
            }
            Err(abloop::TooShort) => self.note(
                Level::Info,
                "The loop's end has to come after its start — press again further on",
            ),
        }
    }

    /// Go back to the loop's start: at once, and to the frame — a loop that
    /// began at the keyframe before its mark would grow by up to a GOP.
    pub(super) fn loop_back(&mut self, start_ns: u64) {
        self.seek.pending = Some(start_ns);
        self.seek.due = Some(Instant::now());
        self.seek.accurate = true;
        self.seek.early = Duration::ZERO;
        self.seek.stepped_from = None;
    }

    pub(super) fn aim(&mut self, target_ns: u64) {
        self.seek.pending = Some(target_ns);
        self.seek.due = Some(Instant::now() + SEEK_DEBOUNCE);
        self.seek.accurate = false;
        self.seek.early = Duration::ZERO;
        self.seek.stepped_from = None;
    }

    /// Step one frame, pausing first (#281).
    ///
    /// A flushing `ACCURATE` seek per frame is wasteful — a flush trio, a
    /// decoder reset and a keyframe re-decode to advance by one frame
    /// duration — but it is correct, and it is built out of a path that
    /// already works. The cheaper answer is a real `Event::Step` that a paced
    /// sink consumes by releasing exactly N frames; that design is written up
    /// in `plans/30_iced_player.md` and deliberately not built here.
    ///
    /// Backward stepping is a backward seek like any other. Decoding
    /// backwards is what the engine cannot do; seeking backwards it does
    /// every time an arrow key is pressed.
    pub(super) fn step(&mut self, frames: i32) -> Task<Message> {
        if self.refuse_live("it cannot be stepped through") {
            return Task::none();
        }
        let Some(frame) = self
            .source()
            .and_then(|s| s.video.as_ref())
            .and_then(|v| v.frame_duration())
        else {
            // Guessing 30 fps here would step 33 ms and call it a frame. The
            // container said nothing; say so.
            self.note(
                Level::Warning,
                "this file does not state a frame rate, so it cannot be stepped",
            );
            return Task::none();
        };

        // Stepping is a paused gesture: it is how you look at one frame.
        let task = if self.paused {
            Task::none()
        } else {
            self.update(Message::TogglePause)
        };

        let target = step_target(self.step_origin(frames), frame, frames, self.duration());

        // No debounce: holding `.` should step frame by frame, not coalesce
        // four presses into one. And ACCURATE, or the seek lands on the
        // previous keyframe and the picture goes backwards instead of on.
        self.seek.pending = Some(target);
        self.seek.due = None;
        self.seek.accurate = true;
        self.seek.early = self.half_a_frame();
        self.seek.stepped_from = self.picture_at().or(self.seek.stepped_from);
        self.dispatch_seek();
        task
    }

    /// Where a step of `frames` counts from.
    ///
    /// The last aim if there is one, for the same reason `seek_relative`
    /// walks from it: `position()` does not move until the seek's Segment
    /// lands, so counting from it would make the second of two quick steps
    /// undo the first. Otherwise the [`place`](Self::place) the film is at,
    /// but for one thing: a step back over a gap, as a dropped frame leaves,
    /// brings up the picture it started from, and the next one goes on from
    /// where that one aimed, or it would never get past.
    pub(super) fn step_origin(&self, frames: i32) -> i64 {
        let place = self.place().unwrap_or(0);
        let past_a_gap = self.seek.landed.filter(|landed| {
            frames < 0
                && self
                    .seek
                    .stepped_from
                    .is_some_and(|from| *landed < from && from <= place)
        });
        self.seek.target().or(past_a_gap).unwrap_or(place) as i64
    }

    /// The place the film is at, with no seek on its way: that of the picture
    /// on screen.
    ///
    /// The picture's and not the position, which the sound may have run on
    /// from. And where the last seek landed until its picture is there, the
    /// position being the place aimed at until then, which for a step is
    /// ahead of the picture ([`SeekState::early`]). A step past the last
    /// picture, into what only the sound has left, never gets one: then it is
    /// the picture still on screen.
    pub(super) fn place(&self) -> Option<u64> {
        let position = || {
            let read = self.engine.as_ref().filter(|_| !self.ended);
            let position = read.map_or(self.position, Engine::position);
            Some(position.to_option()?.nanos())
        };
        let Some(landed) = self.seek.landed else {
            return self.picture_at().or_else(position);
        };
        match self.shown_since_the_seek() {
            Some(true) => self.picture_at().or_else(position),
            Some(false) => {
                let waited = self.seek.sent.map(|sent| sent.elapsed());
                let none_there = waited.is_some_and(|waited| waited >= SEEK_SUPERSEDE);
                let stayed = self.seek.stepped_from.filter(|from| *from < landed);
                Some(stayed.filter(|_| none_there).unwrap_or(landed))
            }
            // No pictures at all: the later one, as `run_failed` has it.
            None => position().max(Some(landed)),
        }
    }

    /// Whether the picture on screen came after the last seek was sent.
    /// `None` when there is none on screen.
    pub(super) fn shown_since_the_seek(&self) -> Option<bool> {
        let paced = self.engine.as_ref()?.mailbox.last_presented()?;
        Some(paced.generation > self.seek.left_generation)
    }

    /// How much ahead of a picture to aim for that picture
    /// ([`SeekState::early`]).
    pub(super) fn half_a_frame(&self) -> Duration {
        self.source()
            .and_then(|source| source.video.as_ref())
            .and_then(|video| video.frame_duration())
            .map_or(Duration::ZERO, |frame| frame / 2)
    }

    /// Send the accumulated seek, once the debounce has expired and the last
    /// one is out of the way.
    pub(super) fn dispatch_seek(&mut self) {
        let Some(engine) = &self.engine else {
            return;
        };
        let now = Instant::now();
        if self.seek.due.is_some_and(|due| now < due) {
            return;
        }
        let Some(target) = self.seek.pending else {
            return;
        };
        // At most one in flight. While paused a seek is not over until its
        // picture is on screen (#950): sent as fast as they are reported
        // done, the seeks of a held step key would each throw away the
        // picture of the one before, and nothing would be seen until the key
        // was let go. But do not wait forever for a `SeekDone` that may have
        // been lost, or for the picture of a place that has none.
        // Dispatching twice is harmless: the engine takes the newest.
        let has_pictures = engine.source.video.is_some();
        let unseen = self.paused && has_pictures && self.shown_since_the_seek() != Some(true);
        if (self.seek.in_flight.is_some() || unseen)
            && self.seek.sent.is_some_and(|at| now - at < SEEK_SUPERSEDE)
        {
            return;
        }

        let aim = target.saturating_sub(self.seek.early.as_nanos() as u64);
        let mut event = SeekEvent::new_time(ClockTime::from_nanos(aim));
        if self.seek.accurate {
            // `new_time` is FLUSH | KEY_UNIT, and `with_flags` replaces
            // rather than ORs — so the whole set has to be restated.
            //
            // SNAP_BEFORE matters as much as ACCURATE here, and it is not
            // obvious: the per-container default snap is *forward* for MKV,
            // so a step from 600 ms to 700 ms would land on the keyframe at
            // 1000 ms — a step forward that skips most of a GOP. Snapping
            // backward puts the decoder at the keyframe before the target and
            // ACCURATE makes it decode-but-drop the gap, so the frame that
            // appears is the one that was asked for.
            event = event.with_flags(
                SeekFlags::FLUSH
                    | SeekFlags::KEY_UNIT
                    | SeekFlags::ACCURATE
                    | SeekFlags::SNAP_BEFORE,
            );
        }
        let seqnum = event.seqnum();
        if engine.handle().dispatch_seek(event) {
            self.seek.in_flight = Some((seqnum, target));
            self.seek.sent = Some(now);
            self.seek.left_generation = engine.mailbox.generation();
        } else {
            self.note(Level::Warning, "this source cannot seek");
        }
        self.seek.pending = None;
        self.seek.due = None;
        self.seek.accurate = false;
        self.seek.early = Duration::ZERO;
    }

    /// Ask the pipeline to play at `rate` (#280).
    ///
    /// An `INSTANT_RATE_CHANGE` seek: no flush, no repositioning, and it
    /// terminates at the sinks — so it works on a live pipeline that cannot
    /// seek at all. Audio goes silent above or below 1x, because `AlsaSink`
    /// plays at the hardware rate and there is no pitch-preserving
    /// time-stretch in the tree; it keeps writing silence at the running-time
    /// rate so the clock — which that sink provides — stays true and video
    /// stays locked to it. The readout says so, and only a speed that was set
    /// gets one.
    pub(super) fn set_speed(&mut self, rate: f64) {
        // 1x is always allowed: it is how a rate carried over from a file
        // is put back.
        if rate != 1.0 && self.refuse_live("it plays at the speed it is sent") {
            return;
        }
        // With nothing running to tell, before a film or after its end, it is
        // the speed the next pipeline is built at.
        if let Some(engine) = self.engine.as_ref().filter(|_| !self.ended)
            && !engine
                .handle()
                .dispatch_seek(SeekEvent::new_instant_rate(rate))
        {
            // A sign flip, or nothing playing yet. Reverse needs a real seek.
            self.note(Level::Warning, format!("cannot play at {rate}x"));
            return;
        }
        self.speed = rate;
        let label = ui::speed_label(rate);
        self.flash(if rate != 1.0 && self.has_audio() {
            format!("Speed {label} · no sound")
        } else {
            format!("Speed {label}")
        });
    }
}

/// The speed `s` goes to from `current`: the next in [`SPEEDS`], round and
/// round. The desktop's media controls can set a rate that is not there; from
/// one of those it is the first that is faster.
pub(super) fn next_speed(current: f64) -> f64 {
    let next = match SPEEDS.iter().position(|s| (s - current).abs() < 1e-6) {
        Some(at) => SPEEDS.get(at + 1),
        None => SPEEDS.iter().find(|s| **s > current),
    };
    next.copied().unwrap_or(SPEEDS[0])
}
