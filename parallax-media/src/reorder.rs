//! Decode times for a stream that states none (#650), or whose first ones a
//! demuxer clamped (#886).
//!
//! Matroska stores presentation times only, so a stream read from it says
//! when each frame is shown and not when it is decoded. A stream that
//! reorders its frames (B-frames) is stored in decode order with its
//! presentation times out of order, and a muxer that writes decode times —
//! MP4 does: a sample lasts until the next one is decoded — has to work
//! them out.
//!
//! [`ReorderClock`] does it the way ffmpeg does for the same input, given
//! `depth`, how many frames the stream holds back (an H.264 SPS states it as
//! `max_num_reorder_frames`). From frame `depth` on (counting from zero),
//! the decode time of the `n`-th frame is the `depth + 1`-th largest
//! presentation time among the first `n + 1`; it needs no frame after the
//! one being timed. The first `depth` frames are decoded a frame apart
//! before the earliest presentation time among the first `depth + 1`, which
//! leaves room for an open GOP's leading frames, shown before the keyframe
//! the stream starts with (#717). So their decode times wait for frame
//! `depth`: [`next`](ReorderClock::next) answers [`Decode::Pending`] for
//! them, and [`lead_in`](ReorderClock::lead_in) gives them once it has come.
//! A muxer holds those first samples back, and no others. The clock's state
//! is a fixed array, and it allocates nothing.
//!
//! At depth 0 a frame is decoded when it is presented: the decode time is
//! the presentation time, which is what a muxer took for a stream that
//! states none before it had this.
//!
//! A stream that does state its decode times may have lost its first ones:
//! a demuxer that counts from zero clamps the frames decoded before the
//! first is shown at zero, so they all state one time. [`tied_lead_in`]
//! gives them back (#716, #886).

/// The deepest reordering a stream can have: a decoder holds at most 16
/// frames (H.264's `MaxDpbFrames`, HEVC's `MaxDpbSize`).
pub const MAX_REORDER_DEPTH: u32 = 16;

/// The most of a stream's first samples [`tied_lead_in`] decodes back: the
/// [`MAX_REORDER_DEPTH`] frames a decoder holds back, decoded before the
/// first frame is shown, and the one decoded when it is. A longer run that
/// states one decode time is not a lead-in a demuxer clamped. A muxer that
/// holds a derived lead-in (the first `depth` frames, [`ReorderClock`]) in
/// the same place needs no more room.
pub const MAX_TIED_RUN: usize = MAX_REORDER_DEPTH as usize + 1;

/// The decode times of a stream's first samples, which all state one,
/// `tie`, given back (#716, #886).
///
/// A reordered stream decodes its first frames before it shows the first,
/// and a demuxer that counts from zero has no time to give them: `Mp4Demux`
/// clamps them at zero, so the first two or three samples of an x264 MP4
/// with B-frames state one decode time, and so do those `FMp4Demux` reads
/// from a track an edit list shifted. Each was decoded what it lasts
/// before the one after it, so they are decoded back from `next`, the
/// decode time of the sample after them: each `lasts` (its duration, in
/// the same ticks, in order) before the one after it, and none later than
/// `tie`. With no `next` — the stream ended among them — the last is at
/// `tie`. For `Mp4Demux` input these are the decode times it clamped.
///
/// The times are the first places of the array, one for each of `lasts`,
/// of which at most [`MAX_TIED_RUN`] are read.
///
/// ```
/// use parallax_media::reorder::tied_lead_in;
/// // Three samples a demuxer stamped at 0, 512 ticks each, then one at 512:
/// // the first two were decoded before zero.
/// let times = tied_lead_in(0, [512, 512, 512], Some(512));
/// assert_eq!(times[..3], [-1024, -512, 0]);
/// ```
pub fn tied_lead_in(
    tie: i64,
    lasts: impl IntoIterator<Item = i64>,
    next: Option<i64>,
) -> [i64; MAX_TIED_RUN] {
    let mut durations = [0; MAX_TIED_RUN];
    let mut held = 0;
    for (slot, duration) in durations.iter_mut().zip(lasts) {
        *slot = duration;
        held += 1;
    }
    let mut times = [0; MAX_TIED_RUN];
    let mut after = next;
    for (time, &duration) in times[..held].iter_mut().zip(&durations[..held]).rev() {
        *time = after.map_or(tie, |after| after.saturating_sub(duration).min(tie));
        after = Some(*time);
    }
    times
}

/// When a frame is decoded, as [`ReorderClock::next`] says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decode {
    /// One of the first `depth` frames, decoded before the earliest of the
    /// first `depth + 1` shown, which only frame `depth` says.
    /// [`ReorderClock::lead_in`] gives their decode times once it has come.
    Pending,
    /// At this time.
    At(i64),
}

/// Derives the decode times of a stream that states none from its
/// presentation times, in decode order. See the [module docs](self).
///
/// Times are ticks of whatever clock the caller counts in, signed: the
/// first `depth` frames are decoded before the earliest of the first
/// `depth + 1` is presented, and if that is at zero their decode times are
/// negative.
///
/// ```
/// use parallax_media::reorder::{Decode, ReorderClock};
/// // An open GOP, 40 ticks a frame, held back one frame: the stream starts
/// // at an I-frame shown after the two B-frames decoded behind it.
/// let mut clock = ReorderClock::new(1, 40).unwrap();
/// assert_eq!(clock.next(80), Some(Decode::Pending));
/// // The B-frame shown first is the earliest of the first two: the
/// // I-frame is decoded a frame before it.
/// assert_eq!(clock.next(0), Some(Decode::At(0)));
/// assert_eq!(clock.lead_in().collect::<Vec<_>>(), [-40]);
/// assert_eq!(clock.next(40), Some(Decode::At(40)));
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ReorderClock {
    depth: usize,
    /// The spacing of the first `depth` decode times.
    frame: i64,
    /// The `depth + 1` largest presentation times so far, ascending, in the
    /// first `held` places: once it is full, the first is the newest decode
    /// time.
    window: [i64; MAX_REORDER_DEPTH as usize + 1],
    held: usize,
    /// The smallest of the first `depth + 1` presentation times, once they
    /// have all come: frame `depth`'s decode time, and what the first
    /// `depth` are decoded before.
    anchor: Option<i64>,
}

impl ReorderClock {
    /// A clock for a stream that holds back up to `depth` frames. `frame`,
    /// a frame's duration in ticks, spaces the decode times of the first
    /// `depth` frames.
    ///
    /// `None` if `depth` is more than [`MAX_REORDER_DEPTH`] or `frame` is
    /// not positive.
    pub fn new(depth: u32, frame: i64) -> Option<Self> {
        (depth <= MAX_REORDER_DEPTH && frame > 0).then_some(Self {
            depth: depth as usize,
            frame,
            window: [0; MAX_REORDER_DEPTH as usize + 1],
            held: 0,
            anchor: None,
        })
    }

    /// How many frames the stream holds back.
    pub fn depth(&self) -> u32 {
        self.depth as u32
    }

    /// When the next frame in decode order, presented at `pts`, is decoded:
    /// [`Decode::Pending`] for each of the first `depth`, then
    /// [`Decode::At`].
    ///
    /// `None`, and nothing changed, if the presentation times do not fit a
    /// reordering `depth` frames deep: a frame presented at or before the
    /// decode time of the frame decoded before it, which a stream that
    /// reorders deeper than it says gives, and so does one that repeats a
    /// presentation time. Every decode time given, the lead-in's included,
    /// is later than the one before it, and no later than its frame's
    /// presentation time.
    pub fn next(&mut self, pts: i64) -> Option<Decode> {
        let mut next = *self;
        if next.anchor.is_none() {
            // Still filling: the window holds every time so far. A time
            // already in it is a repeat, which no reordering gives.
            let at = next.window[..next.held].partition_point(|&t| t < pts);
            if next.window[..next.held].get(at) == Some(&pts) {
                return None;
            }
            next.window.copy_within(at..next.held, at + 1);
            next.window[at] = pts;
            next.held += 1;
            // The lead-in is decoded before the smallest time so far, and
            // must not run off the clock.
            let lead = (next.depth as i64).checked_mul(next.frame)?;
            next.window[0].checked_sub(lead)?;
            if next.held <= next.depth {
                *self = next;
                return Some(Decode::Pending);
            }
            // Frame `depth`: decoded at the smallest of the first `depth +
            // 1` times, which every frame before it is shown no earlier
            // than.
            next.anchor = Some(next.window[0]);
        } else {
            // The smallest of the window gives way, and the newcomer takes
            // its place in the order: the new smallest is later than the
            // old, and no later than the newcomer.
            let window = &next.window[..=next.depth];
            if pts <= window[0] || window.binary_search(&pts).is_ok() {
                return None;
            }
            next.window[0] = pts;
            let mut i = 0;
            while i < next.depth && next.window[i] > next.window[i + 1] {
                next.window.swap(i, i + 1);
                i += 1;
            }
        }
        *self = next;
        Some(Decode::At(self.window[0]))
    }

    /// The decode times of the frames [`next`](Self::next) answered
    /// [`Decode::Pending`], in decode order: a frame apart, the last of them
    /// a frame before the earliest of the first `depth + 1` frames shown.
    ///
    /// Final once frame `depth` has come. Before, they are what they are if
    /// the stream ends there: before the earliest frame shown so far. Empty
    /// at depth 0, and before any frame.
    pub fn lead_in(&self) -> impl Iterator<Item = i64> + use<> {
        let anchor = self.anchor.unwrap_or(self.window[0]);
        let (depth, frame) = (self.depth as i64, self.frame);
        // `next` refused any time that would take `anchor - depth * frame`
        // off the clock.
        (0..self.held.min(self.depth) as i64).map(move |k| anchor - (depth - k) * frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repeated_presentation_time_is_refused_while_the_window_fills() {
        let mut clock = ReorderClock::new(2, 40).unwrap();
        assert_eq!(clock.next(0), Some(Decode::Pending));
        assert_eq!(clock.next(0), None, "a repeat, before the window is full");
        // Nothing changed: the stream goes on as if the repeat never came.
        assert_eq!(clock.next(120), Some(Decode::Pending));
        assert_eq!(clock.next(40), Some(Decode::At(0)));
        assert_eq!(clock.lead_in().collect::<Vec<_>>(), [-80, -40]);
        assert_eq!(clock.next(40), None, "a repeat, once it is full");
    }

    /// Every frame's decode time, as a muxer has them: the lead-in's when
    /// frame `depth` comes, or at the end if it never does.
    fn derive(depth: u32, frame: i64, pts: &[i64]) -> Option<Vec<i64>> {
        let mut clock = ReorderClock::new(depth, frame).unwrap();
        let mut decode = Vec::new();
        for &pts in pts {
            if let Decode::At(dts) = clock.next(pts)? {
                if decode.is_empty() {
                    decode.extend(clock.lead_in());
                }
                decode.push(dts);
            }
        }
        if decode.is_empty() {
            decode.extend(clock.lead_in());
        }
        Some(decode)
    }

    /// At depth 0 a frame is decoded when it is presented: what a muxer
    /// took for a stream that states no decode time before #650.
    #[test]
    fn at_depth_zero_the_decode_time_is_the_presentation_time() {
        let pts = [0, 40, 80, 200, 201, 1_000_000];
        assert_eq!(derive(0, 40, &pts).unwrap(), pts);
        // And a time that does not move forward has no decode time.
        assert_eq!(derive(0, 40, &[0, 40, 40]), None);
        assert_eq!(derive(0, 40, &[0, 40, 20]), None);
    }

    /// x264 at 24 fps with two B-frames and a pyramid, in Matroska's whole
    /// milliseconds (`tests/fixtures/tiny_h264_bframes.mkv`): after the
    /// two frames of lead-in, the decode times are the ones `ffprobe`
    /// derives for the file.
    #[test]
    fn the_decode_times_are_ffmpegs() {
        let pts = [0, 125, 42, 83, 250, 167, 208, 375, 292, 333, 500, 417, 458];
        assert_eq!(
            derive(2, 42, &pts).unwrap(),
            [-84, -42, 0, 42, 83, 125, 167, 208, 250, 292, 333, 375, 417]
        );
    }

    /// A stream with no reordering in it gets the same presentation times
    /// back, `depth` frames later: what a stream that states a depth and
    /// uses none of it is given.
    #[test]
    fn a_stream_that_does_not_reorder_is_delayed_by_the_depth() {
        let pts: Vec<i64> = (0..10).map(|n| 1000 + n * 40).collect();
        let dts = derive(3, 40, &pts).unwrap();
        assert_eq!(&dts[..3], [880, 920, 960]);
        assert_eq!(&dts[3..], &pts[..7]);
    }

    /// Reordering deeper than the depth says, and a repeated time, are
    /// refused, not timed.
    #[test]
    fn what_does_not_fit_the_depth_is_refused() {
        // A three-level pyramid, I P B B B: the last B is shown before
        // three frames decoded ahead of it, at depth 2.
        assert_eq!(derive(2, 40, &[0, 320, 160, 80, 40]), None);
        // Two levels, I P B B: two frames ahead of the last B, at depth 1.
        assert_eq!(derive(1, 40, &[0, 160, 80, 40, 120]), None);
        // The same time twice.
        assert_eq!(derive(1, 40, &[0, 80, 40, 40]), None);
        // So is the frame that fills the window.
        assert_eq!(derive(1, 40, &[80, 80]), None);
        // What does fit is timed: three B-frames with no pyramid hold back
        // one frame, as x264 says of them.
        assert_eq!(
            derive(1, 40, &[0, 160, 40, 80, 120]).unwrap(),
            [-40, 0, 40, 80, 120]
        );
    }

    /// An open GOP (#717): the stream starts at a keyframe shown after the
    /// frames decoded behind it. The lead-in goes before the earliest of
    /// the first `depth + 1` frames shown, where ffmpeg puts it, so the
    /// leading frames decode no later than they are shown; it hung off the
    /// first frame's time, and they were refused.
    #[test]
    fn an_open_gop_is_timed_from_its_earliest_frame() {
        // I B B, held back one frame: both B-frames are shown before the
        // keyframe decoded ahead of them.
        assert_eq!(
            derive(1, 40, &[80, 0, 40, 200, 120, 160]),
            Some(vec![-40, 0, 40, 80, 120, 160])
        );
        // A pyramid, two deep: I B b b P B b b.
        assert_eq!(
            derive(2, 40, &[160, 80, 40, 120, 320, 240, 200, 280]),
            Some(vec![-40, 0, 40, 80, 120, 160, 200, 240])
        );
        // Three B-frames with no pyramid hold back one frame, and all three
        // are shown before the keyframe: how many frames lead it is not
        // bounded by the depth.
        assert_eq!(
            derive(1, 40, &[120, 0, 40, 80, 280]),
            Some(vec![-40, 0, 40, 80, 120])
        );
    }

    /// A stream that ends before frame `depth` has its lead-in before the
    /// earliest frame it has: what a muxer writes at the end, and nothing
    /// is final until then — a frame shown earlier moves it.
    #[test]
    fn a_stream_shorter_than_its_depth_leads_in_before_its_earliest_frame() {
        let mut clock = ReorderClock::new(2, 40).unwrap();
        assert_eq!(clock.lead_in().count(), 0, "nothing yet");
        assert_eq!(clock.next(160), Some(Decode::Pending));
        assert_eq!(clock.lead_in().collect::<Vec<_>>(), [80]);
        assert_eq!(clock.next(80), Some(Decode::Pending));
        assert_eq!(clock.lead_in().collect::<Vec<_>>(), [0, 40]);
        // A closed GOP's start, as it was timed before #717.
        assert_eq!(derive(2, 40, &[0, 120]), Some(vec![-80, -40]));
        assert_eq!(derive(0, 40, &[]), Some(vec![]));
    }

    /// A lead-in that would run off the clock is refused, not wrapped.
    #[test]
    fn a_lead_in_past_the_clock_is_refused() {
        assert_eq!(
            derive(1, 40, &[i64::MIN + 40, i64::MIN + 80]),
            Some(vec![i64::MIN, i64::MIN + 40])
        );
        let mut clock = ReorderClock::new(1, 40).unwrap();
        assert_eq!(clock.next(i64::MIN + 39), None);
        assert_eq!(clock.next(0), Some(Decode::Pending), "nothing changed");
        assert_eq!(ReorderClock::new(2, i64::MAX).unwrap().next(0), None);
    }

    /// A refused time changes nothing: the next good one is timed as if it
    /// had never come.
    #[test]
    fn a_refused_time_changes_nothing() {
        let mut clock = ReorderClock::new(1, 40).unwrap();
        assert_eq!(clock.next(0), Some(Decode::Pending));
        assert_eq!(clock.next(80), Some(Decode::At(0)));
        assert_eq!(clock.next(0), None);
        assert_eq!(clock.next(40), Some(Decode::At(40)));
        assert_eq!(clock.next(120), Some(Decode::At(80)));
        assert_eq!(clock.lead_in().collect::<Vec<_>>(), [-40]);
    }

    /// Over a long stream of mixed GOPs that fit the depth, every decode
    /// time is later than the one before and no later than its own
    /// presentation time, and each presentation time is some frame's decode
    /// time once the lead-in is over.
    #[test]
    fn decode_times_rise_and_never_pass_the_presentation_time() {
        // Shown-order offsets within a GOP, in decode order: I, P, B, B
        // (b-pyramid: P, ref-B, B, B), P alone.
        const GOPS: [&[i64]; 4] = [&[0, 3, 1, 2], &[0, 4, 2, 1, 3], &[0, 1], &[0]];
        let mut pts = Vec::new();
        let mut base = 0;
        for n in 0..200 {
            let gop = GOPS[n % GOPS.len()];
            pts.extend(gop.iter().map(|shown| (base + shown) * 40));
            base += gop.len() as i64;
        }
        let dts = derive(2, 40, &pts).unwrap();
        assert!(dts.windows(2).all(|w| w[0] < w[1]));
        assert!(dts.iter().zip(&pts).all(|(d, p)| d <= p));
        let mut shown = pts.clone();
        shown.sort_unstable();
        assert_eq!(&dts[2..], &shown[..shown.len() - 2]);
    }

    /// A tied run is decoded back from the decode time after it, each
    /// sample what it lasts before the next, none later than the tie; from
    /// the tie itself when the stream ended among them (#716, #886).
    #[test]
    fn a_tied_run_is_decoded_back_from_the_time_after_it() {
        // x264 in MP4 at 12288 ticks a second, 512 a frame: what `Mp4Demux`
        // clamps, given back.
        assert_eq!(tied_lead_in(0, [512; 3], Some(512))[..3], [-1024, -512, 0]);
        assert_eq!(tied_lead_in(0, [512; 3], None)[..3], [-1024, -512, 0]);
        // Each its own duration, and a gap after them: none past the tie.
        assert_eq!(
            tied_lead_in(40, [40, 30, 20], Some(200))[..3],
            [-30, 10, 40]
        );
        // A decode time after them nearer than the last lasts puts that one
        // before the tie too.
        assert_eq!(tied_lead_in(80, [40, 40], Some(100))[..2], [20, 60]);
        // Past the bound, the rest is not read, and nothing is past the run.
        let times = tied_lead_in(0, [1; MAX_TIED_RUN + 3], None);
        assert_eq!(times[0], -(MAX_TIED_RUN as i64 - 1));
        assert_eq!(times[MAX_TIED_RUN - 1], 0);
        assert_eq!(tied_lead_in(0, [], Some(40)), [0; MAX_TIED_RUN]);
    }

    #[test]
    fn a_depth_past_a_decoders_buffer_or_no_frame_is_refused() {
        assert!(ReorderClock::new(MAX_REORDER_DEPTH, 1).is_some());
        assert!(ReorderClock::new(MAX_REORDER_DEPTH + 1, 1).is_none());
        assert!(ReorderClock::new(2, 0).is_none());
        assert!(ReorderClock::new(2, -40).is_none());
    }
}
