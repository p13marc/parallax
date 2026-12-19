//! Decode times for a stream that states none (#650).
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
//! `max_num_reorder_frames`): the decode time of the `n`-th frame is the
//! `depth + 1`-th largest presentation time among the first `n + 1`. It
//! needs no frame after the one being timed, and its state is a fixed array:
//! a muxer that holds no sample back can use it, and it allocates nothing.
//!
//! At depth 0 a frame is decoded when it is presented: the decode time is
//! the presentation time, which is what a muxer took for a stream that
//! states none before it had this.

/// The deepest reordering a stream can have: a decoder holds at most 16
/// frames (H.264's `MaxDpbFrames`, HEVC's `MaxDpbSize`).
pub const MAX_REORDER_DEPTH: u32 = 16;

/// Derives the decode times of a stream that states none from its
/// presentation times, in decode order. See the [module docs](self).
///
/// Times are ticks of whatever clock the caller counts in, signed: the
/// first `depth` frames are decoded before the first frame is presented,
/// and if that is at zero their decode times are negative.
///
/// ```
/// use parallax_media::reorder::ReorderClock;
/// // I P B B, 40 ticks a frame, held back one frame: the B-frames are shown
/// // before the P-frame that was decoded ahead of them.
/// let mut clock = ReorderClock::new(1, 40).unwrap();
/// let decode: Vec<i64> = [0, 120, 40, 80]
///     .into_iter()
///     .map(|pts| clock.next(pts).unwrap())
///     .collect();
/// assert_eq!(decode, [-40, 0, 40, 80]);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ReorderClock {
    depth: usize,
    /// The spacing of the decode times before the window has filled.
    frame: i64,
    /// The `depth + 1` largest presentation times so far, ascending, in the
    /// first `held` places: once it is full, the first is the newest decode
    /// time.
    window: [i64; MAX_REORDER_DEPTH as usize + 1],
    held: usize,
    /// The first frame's presentation time.
    first: Option<i64>,
    /// The newest decode time given.
    last: Option<i64>,
}

impl ReorderClock {
    /// A clock for a stream that holds back up to `depth` frames. `frame`,
    /// a frame's duration in ticks, spaces the decode times of the first
    /// `depth` frames, which come before the first frame is presented.
    ///
    /// `None` if `depth` is more than [`MAX_REORDER_DEPTH`] or `frame` is
    /// not positive.
    pub fn new(depth: u32, frame: i64) -> Option<Self> {
        (depth <= MAX_REORDER_DEPTH && frame > 0).then_some(Self {
            depth: depth as usize,
            frame,
            window: [0; MAX_REORDER_DEPTH as usize + 1],
            held: 0,
            first: None,
            last: None,
        })
    }

    /// How many frames the stream holds back.
    pub fn depth(&self) -> u32 {
        self.depth as u32
    }

    /// The decode time of the next frame in decode order, presented at
    /// `pts`.
    ///
    /// `None`, and nothing changed, if the presentation times do not fit a
    /// reordering `depth` frames deep: a frame presented at or before the
    /// decode time of the frame decoded before it, which a stream that
    /// reorders deeper than it says gives, and so does one that repeats a
    /// presentation time. Every decode time given is later than the one
    /// before it, and no later than its frame's presentation time.
    pub fn next(&mut self, pts: i64) -> Option<i64> {
        let mut next = *self;
        let first = *next.first.get_or_insert(pts);
        if next.held <= next.depth {
            // Still filling: the window holds every time so far. A time
            // already in it is a repeat, which no reordering gives.
            let at = next.window[..next.held].partition_point(|&t| t < pts);
            if next.window[..next.held].get(at) == Some(&pts) {
                return None;
            }
            next.window.copy_within(at..next.held, at + 1);
            next.window[at] = pts;
            next.held += 1;
        } else {
            // The smallest of the window gives way, and the newcomer takes
            // its place in the order.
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
        let dts = if next.held <= next.depth {
            // The frame decoded `k`-th of the first `depth`, one frame
            // apart and the last of them one frame before the first shown.
            let ahead = (next.depth - (next.held - 1)) as i64;
            first.checked_sub(ahead.checked_mul(next.frame)?)?
        } else {
            next.window[0]
        };
        if dts > pts || next.last.is_some_and(|last| dts <= last) {
            return None;
        }
        next.last = Some(dts);
        *self = next;
        Some(dts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repeated_presentation_time_is_refused_while_the_window_fills() {
        let mut clock = ReorderClock::new(2, 40).unwrap();
        assert_eq!(clock.next(0), Some(-80));
        assert_eq!(clock.next(0), None, "a repeat, before the window is full");
        // Nothing changed: the stream goes on as if the repeat never came.
        assert_eq!(clock.next(120), Some(-40));
        assert_eq!(clock.next(40), Some(0));
        assert_eq!(clock.next(40), None, "a repeat, once it is full");
    }

    fn derive(depth: u32, frame: i64, pts: &[i64]) -> Option<Vec<i64>> {
        let mut clock = ReorderClock::new(depth, frame).unwrap();
        pts.iter().map(|&pts| clock.next(pts)).collect()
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

    /// Reordering deeper than the depth says, a repeated time, and frames
    /// shown before the one the stream starts with (an open GOP's leading
    /// B-frames, which the lead-in has no room for) are refused, not timed.
    #[test]
    fn what_does_not_fit_the_depth_is_refused() {
        // A three-level pyramid, I P B B B: the last B is shown before
        // three frames decoded ahead of it, at depth 2.
        assert_eq!(derive(2, 40, &[0, 320, 160, 80, 40]), None);
        // Two levels, I P B B: two frames ahead of the last B, at depth 1.
        assert_eq!(derive(1, 40, &[0, 160, 80, 40, 120]), None);
        // The same time twice.
        assert_eq!(derive(1, 40, &[0, 80, 40, 40]), None);
        // Two B-frames shown before the keyframe the stream starts with.
        assert_eq!(derive(1, 40, &[80, 0, 40]), None);
        // What does fit is timed: three B-frames with no pyramid hold back
        // one frame, as x264 says of them.
        assert_eq!(
            derive(1, 40, &[0, 160, 40, 80, 120]).unwrap(),
            [-40, 0, 40, 80, 120]
        );
    }

    /// A refused time changes nothing: the next good one is timed as if it
    /// had never come.
    #[test]
    fn a_refused_time_changes_nothing() {
        let mut clock = ReorderClock::new(1, 40).unwrap();
        assert_eq!(clock.next(0), Some(-40));
        assert_eq!(clock.next(80), Some(0));
        assert_eq!(clock.next(0), None);
        assert_eq!(clock.next(40), Some(40));
        assert_eq!(clock.next(120), Some(80));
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

    #[test]
    fn a_depth_past_a_decoders_buffer_or_no_frame_is_refused() {
        assert!(ReorderClock::new(MAX_REORDER_DEPTH, 1).is_some());
        assert!(ReorderClock::new(MAX_REORDER_DEPTH + 1, 1).is_none());
        assert!(ReorderClock::new(2, 0).is_none());
        assert!(ReorderClock::new(2, -40).is_none());
    }
}
