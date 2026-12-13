//! Waiting for a stream that has run dry, rather than stuttering through it.
//!
//! An origin that serves each request slower than the stream plays (YouTube,
//! often, for its first segments) runs the source dry. The sound device's
//! clock keeps going regardless — it fills the gap with silence — so the
//! picture arrives late and is dropped, and the film plays as a slide show
//! with holes in the sound until the downloads catch up. Pausing until there
//! is enough to go on turns that into one clean wait.
//!
//! Two things say a stream has run dry. What is in front of the screen —
//! what the pipeline holds and what the source can still hand on — is about
//! to run out; or playback has already fallen behind the clock, with not
//! enough coming. The second is the backstop for the first, which cannot
//! know how much of what the pipeline holds is stuck there: a demuxer keeps
//! each stream's last packet until the next one begins, a decoder keeps the
//! frames it reorders, and when sound and picture starve together the sound
//! device's clock simply stops on what is left — and then goes on a few
//! frames at a time as the download trickles in, which is the stutter.
//!
//! Both hosts run it, the window and `--headless`, so a measured run waits
//! where a watched one would.

use std::time::{Duration, Instant};

use parallax::clock::ClockTime;
use parallax::elements::{HlsBuffer, HlsSrcHandle};
use parallax::pipeline::PipelineHandle;

/// Playback waits once what is in front of the screen would run out within
/// this... Below what the pipeline holds when it plays as it should, about
/// half a second: at the end of each segment the source can wait a moment
/// for its last bytes, and a stream that will make it must not be paused
/// for that.
const RUN_DRY: Duration = Duration::from_millis(250);

/// ...or once playback has kept less than `KEPT_UP` of the pace it was
/// asked for over this long...
const STALLED: Duration = Duration::from_secs(1);
const KEPT_UP: f64 = 0.75;

/// ...and goes on once it would last this long, or once the source holds
/// all it will.
const ENOUGH: Duration = Duration::from_secs(8);

/// A wait shorter than this is not announced: the end of a segment can hold
/// playback for a moment, and a word flashed for that is noise.
const SAY_AFTER: Duration = Duration::from_millis(400);

/// How long playback can go on: what the pipeline holds between the source
/// and the screen — how far the source's output reaches past `position` —
/// and the source's own runway beyond that.
fn lasts(buffered: &HlsBuffer, position: ClockTime) -> Duration {
    let queued = match (buffered.emitted_to, position.to_option()) {
        (Some(emitted), Some(position)) => {
            emitted.saturating_sub(Duration::from_nanos(position.nanos()))
        }
        _ => Duration::ZERO,
    };
    queued + buffered.runway
}

/// Whether a stream should be waiting, given that it is (or is not), what
/// it has downloaded, where playback is and whether it has fallen behind
/// (`stalled`).
pub fn should_wait(
    waiting: bool,
    buffered: &HlsBuffer,
    position: ClockTime,
    stalled: bool,
) -> bool {
    if buffered.complete {
        return false;
    }
    let lasts = lasts(buffered, position);
    let enough = buffered.full || lasts >= ENOUGH;
    if waiting {
        !enough
    } else {
        lasts < RUN_DRY || (stalled && !enough)
    }
}

/// How far a wait has got, 0–99.
fn progress(buffered: &HlsBuffer, position: ClockTime) -> u32 {
    let lasts = lasts(buffered, position).as_secs_f64();
    (lasts / ENOUGH.as_secs_f64() * 100.0).clamp(0.0, 99.0) as u32
}

/// One stream's waits.
#[derive(Debug, Default)]
pub struct Rebuffer {
    /// Since when this paused the pipeline, if it has.
    waiting: Option<Instant>,
    /// Where playback was when its pace was last taken, and when.
    mark: Option<(ClockTime, Instant)>,
    /// When it last looked: a gap (the viewer paused, a seek landed) is
    /// time the position had no reason to move.
    looked: Option<Instant>,
    /// Waits so far, and their length, for the report.
    waits: u32,
    waited: Duration,
}

impl Rebuffer {
    /// Look at the stream once, and pause or resume `pipeline` as it asks;
    /// `speed` is the playback rate the viewer chose. Returns the wait's
    /// progress (0–99) while waiting, once it has lasted long enough to say
    /// so.
    ///
    /// Call it only while the viewer means the stream to play: not while
    /// they have paused it, nor while a seek is landing. A live stream is
    /// never waited for — at the live edge the next segment does not exist
    /// yet, and a stream played that close always looks about to run dry.
    pub fn tick(
        &mut self,
        hls: &HlsSrcHandle,
        pipeline: &PipelineHandle,
        position: ClockTime,
        speed: f64,
    ) -> Option<u32> {
        if hls.is_live() {
            return None;
        }
        let now = Instant::now();
        // Someone else let it go: theirs to decide now.
        if self.waiting.is_some() && !pipeline.is_paused() {
            self.end();
        }
        let stalled = self.stalled(position, speed, now);
        let buffered = hls.buffered();
        let waiting = self.waiting.is_some();
        match (waiting, should_wait(waiting, &buffered, position, stalled)) {
            (false, true) => {
                tracing::debug!(
                    "waiting for the stream at {position}{}: {buffered:?}",
                    if stalled { ", stalled" } else { "" }
                );
                pipeline.pause();
                self.waiting = Some(now);
                None
            }
            (true, true) => self
                .waiting
                .filter(|since| now.duration_since(*since) >= SAY_AFTER)
                .map(|_| progress(&buffered, position)),
            (true, false) => {
                tracing::debug!("the stream has enough at {position}: {buffered:?}");
                pipeline.resume();
                self.end();
                // Its pace is taken from here: not across the wait.
                self.mark = Some((position, now));
                None
            }
            (false, false) => None,
        }
    }

    /// Whether playback, at `position` now, has kept less than `KEPT_UP`
    /// of `speed` over the last `STALLED` it was watched with nothing
    /// holding it. Taken once a `STALLED`, from a mark that moves on each
    /// time: a position that does not move, or creeps, is a stall; one that
    /// is not known yet (nothing shown) has not moved.
    fn stalled(&mut self, position: ClockTime, speed: f64, now: Instant) -> bool {
        let gap = self
            .looked
            .replace(now)
            .is_none_or(|looked| now.duration_since(looked) > STALLED / 2);
        let Some((from, since)) = self.mark.filter(|_| !gap && self.waiting.is_none()) else {
            self.mark = Some((position, now));
            return false;
        };
        let elapsed = now.duration_since(since);
        if elapsed < STALLED {
            return false;
        }
        self.mark = Some((position, now));
        let moved = match (from.to_option(), position.to_option()) {
            (Some(from), Some(to)) => to.nanos().saturating_sub(from.nanos()) as f64 / 1e9,
            _ => 0.0,
        };
        moved < KEPT_UP * speed.abs() * elapsed.as_secs_f64()
    }

    /// Stop waiting without resuming: the viewer paused, which keeps the
    /// pipeline paused for reasons of their own.
    pub fn forget(&mut self) {
        self.end();
        self.looked = None;
    }

    fn end(&mut self) {
        if let Some(since) = self.waiting.take() {
            self.waits += 1;
            self.waited += since.elapsed();
        }
    }

    /// `waits=N waited_ms=M`, for the report.
    pub fn summary(&self) -> String {
        let ongoing = self.waiting.map_or(Duration::ZERO, |since| since.elapsed());
        format!(
            "waits={} waited_ms={}",
            self.waits + u32::from(self.waiting.is_some()),
            (self.waited + ongoing).as_millis()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer(runway: f64, full: bool, complete: bool) -> HlsBuffer {
        HlsBuffer {
            ahead: Duration::ZERO,
            runway: Duration::from_secs_f64(runway),
            full,
            complete,
            emitted_to: None,
        }
    }

    const AT: ClockTime = ClockTime::NONE;

    #[test]
    fn playback_waits_when_the_stream_runs_dry_and_goes_on_when_it_has_enough() {
        let wait = |waiting, buffered: HlsBuffer| should_wait(waiting, &buffered, AT, false);
        assert!(
            !wait(false, buffer(3.0, false, false)),
            "playing on a short lead"
        );
        assert!(wait(false, buffer(0.1, false, false)), "about to run dry");
        assert!(wait(true, buffer(3.0, false, false)), "not enough yet");
        assert!(!wait(true, buffer(8.0, false, false)), "enough");
        assert!(
            !wait(true, buffer(3.0, true, false)),
            "all the source will hold"
        );
        assert!(
            !wait(false, buffer(0.0, false, true)),
            "the end of the stream is downloaded: nothing to wait for"
        );
    }

    /// Right after a wait the source refills the pipeline faster than real
    /// time and catches up with its downloads: with seconds queued in
    /// front of the screen, that is not running dry.
    #[test]
    fn what_the_pipeline_holds_counts() {
        let refilled = HlsBuffer {
            emitted_to: Some(Duration::from_secs(43)),
            ..buffer(0.1, false, false)
        };
        let wait = |at| should_wait(false, &refilled, at, false);
        assert!(!wait(ClockTime::from_secs(40)));
        assert!(!wait(ClockTime::from_millis(42_600)));
        assert!(wait(ClockTime::from_millis(42_900)));
        // Before anything is shown, nothing is known to be queued.
        assert!(wait(ClockTime::NONE));
    }

    /// A picture that has stopped, with not enough coming, is a stream
    /// that ran dry whatever the pipeline seems to hold; with enough
    /// coming, it stopped for some other reason, and waiting would not
    /// help.
    #[test]
    fn a_picture_that_stopped_waits_for_enough() {
        let held = HlsBuffer {
            emitted_to: Some(Duration::from_millis(40_500)),
            ..buffer(0.0, false, false)
        };
        let at = ClockTime::from_secs(40);
        assert!(!should_wait(false, &held, at, false));
        assert!(should_wait(false, &held, at, true));
        assert!(!should_wait(false, &buffer(9.0, false, false), at, true));
        assert!(!should_wait(false, &buffer(2.0, true, false), at, true));
    }

    /// Ticks 50 ms apart from `from` ms, with the position `at(tick)`;
    /// what `stalled` said at each.
    fn watch(
        rebuffer: &mut Rebuffer,
        start: Instant,
        from: u64,
        ticks: u64,
        speed: f64,
        at: impl Fn(u64) -> ClockTime,
    ) -> Vec<bool> {
        (0..ticks)
            .map(|tick| {
                let now = start + Duration::from_millis(from + tick * 50);
                rebuffer.stalled(at(tick), speed, now)
            })
            .collect()
    }

    #[test]
    fn playback_that_keeps_pace_has_not_stalled() {
        let mut rebuffer = Rebuffer::default();
        let start = Instant::now();
        let playing = |tick| ClockTime::from_millis(5_000 + tick * 50);
        assert!(!watch(&mut rebuffer, start, 0, 60, 1.0, playing).contains(&true));
        // Half speed, asked for.
        let slow = |tick| ClockTime::from_millis(8_000 + tick * 25);
        assert!(!watch(&mut rebuffer, start, 3_000, 60, 0.5, slow).contains(&true));
    }

    #[test]
    fn playback_that_stops_or_creeps_has_stalled() {
        let start = Instant::now();
        let stopped = watch(&mut Rebuffer::default(), start, 0, 21, 1.0, |_| {
            ClockTime::from_secs(5)
        });
        assert_eq!(stopped.iter().filter(|s| **s).count(), 1, "{stopped:?}");
        assert!(stopped[20], "taken once a second: {stopped:?}");
        // Two frames in every five: the stutter of a trickling download.
        let creeping = |tick: u64| ClockTime::from_millis(5_000 + tick / 5 * 2 * 40);
        let crept = watch(&mut Rebuffer::default(), start, 0, 41, 1.0, creeping);
        assert!(crept[20] && crept[40], "{crept:?}");
        // Nothing shown yet is nothing moved.
        let blank = watch(&mut Rebuffer::default(), start, 0, 21, 1.0, |_| {
            ClockTime::NONE
        });
        assert!(blank[20]);
    }

    /// Time the position had no reason to move — the viewer paused, a seek
    /// landed — is not a stall.
    #[test]
    fn a_gap_in_watching_is_not_a_stall() {
        let mut rebuffer = Rebuffer::default();
        let start = Instant::now();
        let here = |_| ClockTime::from_secs(5);
        assert!(!watch(&mut rebuffer, start, 0, 15, 1.0, here).contains(&true));
        rebuffer.forget();
        let resumed = watch(&mut rebuffer, start, 1_500, 21, 1.0, here);
        assert_eq!(resumed.iter().position(|s| *s), Some(20), "{resumed:?}");
        // A gap without `forget` is one too.
        assert!(!watch(&mut rebuffer, start, 4_000, 15, 1.0, here).contains(&true));
    }

    #[test]
    fn a_wait_shows_how_far_it_has_got() {
        assert_eq!(progress(&buffer(0.0, false, false), AT), 0);
        assert_eq!(progress(&buffer(4.0, false, false), AT), 50);
        assert_eq!(progress(&buffer(30.0, false, false), AT), 99);
    }
}
