//! Segments at the task boundary: the initial segment a pad opens with, re-
//! anchoring, and tracking what each pad last announced.

use super::*;

/// Initial segment for a producing pad (#165): Time anchored at the first
/// buffer's PTS — so `position()` is honest for streams that start at t > 0
/// and the mapping matches the post-seek segment convention — or Bytes from
/// zero when the stream is untimestamped.
pub(super) fn initial_segment_for(buffer: &Buffer) -> SegmentEvent {
    match buffer.metadata().pts.to_option() {
        Some(pts) => SegmentEvent::new_time(pts, None),
        None => SegmentEvent::new_bytes(0, None),
    }
}

/// Shape of the Time segments a fed demuxer re-anchors its pads with after
/// a seek it translated upstream (#165). Without it every re-anchor was a
/// bare `initial_segment_for` — rate 1.0, base 0 — so a fed demuxer dropped
/// trick-play rate entirely and non-flushing seeks lost their accumulated
/// base at the translation boundary. The shape is sticky: it describes the
/// output timeline until the next translated seek replaces it, so a later
/// unrelated re-anchor still carries the trick-play rate.
pub(super) struct PadReanchor {
    pub(super) rate: f64,
    pub(super) base: i64,
    pub(super) stop: Option<ClockTime>,
    /// The origin every pad re-anchors around, when the translated seek had
    /// an absolute target (#265). `None` for a Current/End-relative seek,
    /// where only the data can say where it landed — then the first pad to
    /// produce fixes the node's origin, as at cold start.
    pub(super) start: Option<ClockTime>,
}

/// The segment a demuxer **node** anchors with at its first routed buffer:
/// the plain lazy initial segment normally, or the translated seek's shape
/// (rate, base, stop) around the seek's own target.
///
/// One segment for the whole node, not one per pad (#265). Each pad used to
/// anchor at its *own* first post-seek PTS, which silently forced every
/// stream to running time zero at its own start and so erased the offset
/// *between* them — an A/V pair demuxed from one container came out
/// lip-synced to whichever frame each branch happened to see first. Streams
/// in one container share a timeline; the segment has to say so.
///
/// The origin is the seek's absolute target when it had one, else the first
/// buffer's PTS. A pad that legitimately starts below that origin — the
/// trailing side of the container's interleave — is out-of-segment pre-roll
/// and gets clipped, bounded by the interleave depth. That is the same
/// trade GStreamer's demuxers make, and it is the right way round: a
/// fraction of a second of head is cheap, a permanently wrong offset is not.
pub(super) fn anchor_segment_for(
    buffer: &Buffer,
    reanchor: Option<&PadReanchor>,
    stream_origin: Option<i64>,
) -> SegmentEvent {
    if let (Some(origin), Some(first)) = (stream_origin, buffer.metadata().pts.to_option()) {
        return stream_anchor(first, origin, reanchor);
    }
    match (reanchor, buffer.metadata().pts.to_option()) {
        (Some(r), Some(pts)) => SegmentEvent::new_time(r.start.unwrap_or(pts), r.stop)
            .with_rate(r.rate)
            .with_base(r.base),
        _ => initial_segment_for(buffer),
    }
}

/// The anchor of a fed demuxer whose source counts in **time** (#346).
///
/// Such a source — `HlsSrc` — says where in the *content* its data resumes:
/// its Time segment's start, `origin`, which is zero at the top and the
/// landing after a seek. The demuxer's timestamps are another axis, the
/// transport stream's own clock, and `first` — the first one out after that
/// segment — is where the two meet. So the pads' segment begins at `first`
/// *and says it is `origin`* ([`SegmentEvent::with_stream_time`]): running
/// time comes from the one, the pipeline's position from the other.
///
/// A seek's target and stop arrive on the content axis, because that is the
/// axis the application reads its position on. Both are carried across.
/// The target moves the segment's start *past* the first buffer — the source
/// landed on a segment boundary at or before it, and what lies between is
/// out of segment, which is what a decoder's clipping keys on. So a seek
/// into the middle of a ten-second segment shows the frame that was asked
/// for, not the one ten seconds earlier, without anyone asking for
/// `ACCURATE`: there is no cheaper landing to prefer.
pub(super) fn stream_anchor(
    first: ClockTime,
    origin: i64,
    reanchor: Option<&PadReanchor>,
) -> SegmentEvent {
    let shift = (first.nanos() as i64).saturating_sub(origin);
    let stamp = |content: i64| ClockTime::from_nanos(content.saturating_add(shift).max(0) as u64);
    let begin = reanchor
        .and_then(|r| r.start)
        .map(|target| target.nanos() as i64)
        .filter(|target| *target > origin)
        .unwrap_or(origin);
    let stop = reanchor
        .and_then(|r| r.stop)
        .map(|stop| stamp(stop.nanos() as i64));
    let segment = SegmentEvent::new_time(stamp(begin), stop)
        .with_stream_time(ClockTime::from_nanos(begin.max(0) as u64));
    match reanchor {
        Some(r) => segment.with_rate(r.rate).with_base(r.base),
        None => segment,
    }
}

/// Producer-side view of the outgoing segment (#165): the Time segment last
/// put on the wire plus how far playback advanced under it. This is what a
/// *non-flushing* seek's successor segment needs — its `base` is the running
/// time already consumed, so running time stays monotonic across the queued
/// boundary (GStreamer's `gst_segment_do_seek` non-flush rule).
///
/// One tracker per producing task, and one for a demuxer node across all its
/// pads — which is right, because since #265 the pads share one segment
/// origin, so there is no per-stream base to skew. What is left is a choice
/// in `accumulated_base`: it folds the **max** PTS across pads, so a
/// non-flushing seek's successor segment begins after the furthest-advanced
/// stream. That leaves the lagging stream a small gap rather than an overlap,
/// which is the right way round — an overlap would replay audio.
///
/// A non-flushing seek deliberately does **not** touch the pipeline's
/// [`SyncBase`](crate::pipeline::SyncBase): it carries its continuity in
/// `segment.base` instead, and only a FLUSH seek re-anchors the origin. That
/// is the sentence multi-sink sync depends on.
#[derive(Default)]
pub(super) struct SegmentTracker {
    /// The Time segment currently on the wire; `None` until one is emitted.
    pub(super) current: Option<SegmentEvent>,
    /// Highest PTS stamped since `current` was installed.
    pub(super) last_pts: ClockTime,
}

impl SegmentTracker {
    /// Record a produced buffer's PTS under the current segment.
    pub(super) fn observe(&mut self, pts: ClockTime) {
        if pts != ClockTime::NONE && (self.last_pts == ClockTime::NONE || pts > self.last_pts) {
            self.last_pts = pts;
        }
    }

    /// A new segment went on the wire: it becomes current, nothing played
    /// under it yet. Bytes segments are ignored — base is a Time concept.
    pub(super) fn installed(&mut self, segment: &SegmentEvent) {
        if segment.format == crate::event::SegmentFormat::Time {
            self.current = Some(segment.clone());
            self.last_pts = ClockTime::NONE;
        }
    }

    /// How far into the content the furthest buffer under the current
    /// segment was. `None` before anything played under it.
    pub(super) fn stream_position(&self) -> Option<ClockTime> {
        let current = self.current.as_ref()?;
        let last = self.last_pts.to_option()?;
        let position = (last.nanos() as i64).saturating_add(current.stream_shift());
        Some(ClockTime::from_nanos(position.max(0) as u64))
    }

    /// Base for a successor non-flushing segment: the running time of the
    /// furthest position played under the outgoing segment. Falls back to
    /// the outgoing segment's own base when nothing played under it (two
    /// queued seeks back to back), and 0 when no segment exists yet.
    pub(super) fn accumulated_base(&self) -> i64 {
        let Some(current) = &self.current else {
            return 0;
        };
        if self.last_pts == ClockTime::NONE {
            return current.base;
        }
        match current.to_running_time(self.last_pts).to_option() {
            Some(rt) => rt.nanos() as i64,
            None => current.base,
        }
    }
}
