//! The order units leave in: one lane per rendition, and which lane goes
//! next.

use super::*;

/// What the fetch task hands the source, one stream of these per lane.
pub(super) enum Item {
    /// A segment begins: where it sits, and whether it continues the one
    /// before.
    Segment { place: Place, discont: bool },
    /// Bytes of the segment that last began.
    Data(Bytes),
    /// The segment that last began is over, whole or not. Sent only when
    /// there are two lanes ([`Forwarder::ends`]).
    Done,
    /// Something for the bus.
    Message(MessageKind),
    /// The presentation is over.
    End,
    /// It cannot continue.
    Failed(String),
}

/// Where a segment sits in the presentation, as far as two playlists can
/// say it to each other (#360).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Place {
    /// The discontinuity sequence number: which timeline.
    pub(super) timeline: u64,
    pub(super) sequence: u64,
    /// Segments since the first its lane read. Two playlists need not
    /// number their segments alike — a rendition's start is mapped onto
    /// the variant's by position ([`rendition_start`]) for that reason —
    /// so this, not `sequence`, is what compares across lanes.
    pub(super) count: u64,
    /// `PROGRAM-DATE-TIME`, Unix ns.
    pub(super) date: Option<u64>,
    /// Playlist time, seconds: a finished playlist's only, where it is the
    /// same for every rendition.
    pub(super) at: Option<f64>,
    /// `EXTINF`, seconds — or the part's `DURATION`, for a part.
    pub(super) duration: f64,
    /// A part of the segment (LL-HLS), not the whole of it: what follows
    /// may be another part of the same one.
    pub(super) part: bool,
}

impl Place {
    /// Where the next segment starts, at the earliest: right after this
    /// one, on this timeline. Its length is not known, so it counts as
    /// none.
    ///
    /// After a part, the earliest is another part of the same segment, so
    /// the count stays: counted as the next segment, a lane that has said
    /// nothing yet would let the other run up to a segment ahead of it.
    pub(super) fn next(&self) -> Place {
        let length = (self.duration.max(0.0) * 1e9) as u64;
        let step = u64::from(!self.part);
        Place {
            timeline: self.timeline,
            sequence: self.sequence.saturating_add(step),
            count: self.count.saturating_add(step),
            date: self.date.map(|date| date.saturating_add(length)),
            at: self.at.map(|at| at + self.duration.max(0.0)),
            duration: 0.0,
            part: false,
        }
    }
}

/// A lane's segments counted by position: [`Place::count`].
///
/// Forward, a count moves as the sequence number does, skipped segments
/// included — a lane that fell out of the window and rejoined further on
/// is further on. Backwards it carries on by one instead: a numbering that
/// went back (an origin that restarted, a refreshed address that opened a
/// new session) says nothing about position, and counted from the
/// sequence number the lane would sit at zero from then on, winning or
/// losing every tie with the other.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct Positions {
    /// The last segment counted: its sequence number and its count.
    pub(super) last: Option<(u64, u64)>,
}

impl Positions {
    /// The count of the segment numbered `sequence`, started now.
    ///
    /// Asked again for the segment last counted, it answers the same count:
    /// the parts of one segment (LL-HLS) are started one by one and share
    /// their segment's place.
    pub(super) fn of(&mut self, sequence: u64) -> u64 {
        let count = match self.last {
            None => 0,
            Some((last, count)) if sequence >= last => count.saturating_add(sequence - last),
            Some((_, count)) => count.saturating_add(1),
        };
        self.last = Some((sequence, count));
        count
    }
}

/// Whether the rendition's segment at `audio` goes ahead of the variant's
/// at `video`: on an earlier timeline, or starting before the middle of
/// it. Sound first on a tie — the demuxer holds it until the picture
/// passes, and holding it is cheap; picture held for want of sound is a
/// stall.
pub(super) fn audio_first(audio: &Place, video: &Place) -> bool {
    if audio.timeline != video.timeline {
        return audio.timeline < video.timeline;
    }
    let half = video.duration.max(0.0) / 2.0;
    // A predicted place has no length ([`Place::next`]); the segment that
    // turns up there will have one, so a tie at its start is the sound's.
    let ahead = |a: f64, v: f64| if half > 0.0 { a < v + half } else { a <= v };
    match (audio.date, video.date) {
        (Some(a), Some(v)) => ahead(a as f64 / 1e9, v as f64 / 1e9),
        _ => match (audio.at, video.at) {
            (Some(a), Some(v)) => ahead(a, v),
            _ => audio.count <= video.count,
        },
    }
}

/// One stream of segments the source reads: the variant's, or the audio
/// rendition's (#360).
pub(super) struct Lane {
    pub(super) items: mpsc::Receiver<Item>,
    /// What its buffers carry as `Metadata::stream_id`.
    pub(super) stream_id: u32,
    /// The segment it will forward next, once it has said: where, and
    /// whether it is discontinuous.
    pub(super) head: Option<(Place, bool)>,
    /// Where the next segment starts at the earliest, once one has been
    /// forwarded.
    pub(super) next: Option<Place>,
    pub(super) ended: bool,
    /// The next buffer begins a segment on this timeline.
    pub(super) first_of: Option<u64>,
    /// The next buffer is not continuous with the last.
    pub(super) discont_next: bool,
}

impl Lane {
    pub(super) fn new(items: mpsc::Receiver<Item>, stream_id: u32, discont: bool) -> Self {
        Self {
            items,
            stream_id,
            head: None,
            next: None,
            ended: false,
            first_of: None,
            discont_next: discont,
        }
    }
}

/// What to do when no segment is being forwarded.
pub(super) enum Pick {
    /// Forward this lane's next segment.
    Lane(usize),
    /// Wait to hear what this lane has next.
    Wait(usize),
    /// Wait to hear from either.
    Either,
    /// Every lane has ended.
    End,
}

#[cfg(test)]
mod order_tests {
    use super::*;

    fn place(sequence: u64, count: u64) -> Place {
        Place {
            timeline: 0,
            sequence,
            count,
            date: None,
            at: None,
            duration: 2.0,
            part: false,
        }
    }

    /// A live presentation without dates: the two playlists' own numbers
    /// say nothing about each other — here the rendition's run thousands
    /// ahead. Segments since each lane's first do (#397's review).
    #[test]
    fn lanes_numbered_differently_are_ordered_by_position() {
        let video = place(120, 0);
        assert!(
            audio_first(&place(7_480, 0), &video),
            "a tie is the sound's"
        );
        assert!(!audio_first(&place(7_481, 1), &video));
        assert!(audio_first(&place(7_481, 1), &place(121, 1)));
        // The other way round, numbers far below.
        assert!(!audio_first(&place(3, 2), &place(122, 1)));
    }

    #[test]
    fn the_parts_of_one_segment_share_its_count() {
        let mut lane = Positions::default();
        assert_eq!(lane.of(40), 0);
        assert_eq!(lane.of(40), 0, "its second part");
        assert_eq!(lane.of(40), 0, "its third part");
        assert_eq!(lane.of(41), 1);
    }

    #[test]
    fn positions_count_skips_forward() {
        let mut lane = Positions::default();
        let counts: Vec<u64> = [40, 41, 42, 45, 46].iter().map(|&s| lane.of(s)).collect();
        assert_eq!(
            counts,
            [0, 1, 2, 5, 6],
            "three segments skipped are three on"
        );
        assert_eq!(lane.of(46), 6, "the same segment, the same place");
    }

    /// A numbering that goes back — the origin restarted, or a refreshed
    /// address opened a new session — must not pin the lane at zero
    /// (#360): it carries on from where it was.
    #[test]
    fn positions_carry_on_when_the_numbering_goes_back() {
        let mut lane = Positions::default();
        for sequence in 500..510 {
            lane.of(sequence);
        }
        assert_eq!(lane.of(0), 10, "the restart is the next segment");
        assert_eq!(lane.of(1), 11);
        assert_eq!(lane.of(3), 13, "and counts forward from there");
    }
}
