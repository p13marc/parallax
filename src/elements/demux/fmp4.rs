//! Fragmented MP4 (CMAF), fed: bytes in, access units out.
//!
//! The box parser is [`parallax_media::fmp4`]; this is the pipeline element
//! around it — pads, the seek pass-through and the re-anchoring segment.
//!
//! What a fragmented stream is, why a fragment is held until it is whole,
//! how a sample is timed and what the parser does not read (`sidx`/`mfra`,
//! encrypted samples, more than one video and one audio track) are said
//! there, once.
//!
//! [`FMp4Demux`] is a *fed* demuxer, the counterpart of `TsDemuxElement`:
//! it emits one buffer per sample on its `video` and `audio` pads, each
//! stamped the way [`Mp4Demux`] stamps the same track in a file.
//!
//! # Discontinuities
//!
//! A `DISCONT` on the input is a new timeline: what was half-read is
//! dropped, the first sample out on each pad is flagged, and a segment that
//! re-anchors the pads at the new first timestamp is staged for the
//! executor — the same contract as `TsDemuxElement`. What a timestamp is
//! counted *from* is the encoder's business; see `SegmentEvent::position`
//! for how a pipeline's position is kept apart from it.
//!
//! # Seeking
//!
//! It does not seek by itself: behind a source that seeks in time it passes
//! the seek on.
//!
//! [`Mp4Demux`]: super::Mp4Demux

use super::mp4::Mp4Track;
use crate::buffer::Buffer;
use crate::element::{Demuxer, PadAddedCallback, PadId, RoutedOutput};
use crate::error::Result;
use crate::event::{
    Event, EventResult, SeekEvent, SeekFlags, SeekType, SegmentEvent, SegmentFormat,
};
use crate::format::Caps;
use crate::memory::{ArenaProfile, ArenaStore, OutputBudget, defaults};

pub use parallax_media::fmp4::FMp4DemuxStats;
use parallax_media::fmp4::{FMp4Parser, FMp4Track};

const VIDEO: PadId = PadId(0);
const AUDIO: PadId = PadId(1);

/// The fragmented-MP4 demuxer's standalone arena sizing.
#[derive(Debug, Clone, Copy, Default)]
pub struct FMp4Profile;

impl ArenaProfile for FMp4Profile {
    const NAME: &'static str = "fmp4demux";
    const SLOTS: usize = defaults::MP4_DEMUX_SLOT_COUNT;
}

/// A fed demuxer for fragmented MP4. See the module docs.
pub struct FMp4Demux {
    name: String,
    parser: FMp4Parser<ArenaStore<FMp4Profile>>,
    outputs: Vec<(PadId, Caps)>,
    /// Something has been routed since the last flush.
    started: bool,
    staged_down: Option<Event>,
    /// What the source counts in, from its segments.
    source_axis: Option<SegmentFormat>,
}

impl Default for FMp4Demux {
    fn default() -> Self {
        Self::new()
    }
}

impl FMp4Demux {
    /// A demuxer that has seen nothing yet.
    pub fn new() -> Self {
        Self {
            name: "fmp4demux".into(),
            parser: FMp4Parser::new(),
            outputs: vec![(VIDEO, Caps::any()), (AUDIO, Caps::any())],
            started: false,
            staged_down: None,
            source_axis: None,
        }
    }

    /// A demuxer with a `video` pad only: the audio track is read past.
    pub fn video_only() -> Self {
        Self {
            parser: FMp4Parser::video_only(),
            outputs: vec![(VIDEO, Caps::any())],
            ..Self::new()
        }
    }

    /// Name the element.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// The tracks the init segment described. Empty until one has been
    /// read.
    pub fn tracks(&self) -> &[Mp4Track] {
        self.parser.tracks()
    }

    /// The track on the `video` pad.
    pub fn video_track(&self) -> Option<&Mp4Track> {
        self.parser.video_track()
    }

    /// The track on the `audio` pad.
    pub fn audio_track(&self) -> Option<&Mp4Track> {
        self.parser.audio_track()
    }

    /// Counters.
    pub fn stats(&self) -> &FMp4DemuxStats {
        self.parser.stats()
    }

    /// Take in the next bytes of the stream, in pieces of any size, and
    /// return the samples of every fragment they complete.
    pub fn push(&mut self, data: &[u8]) -> Result<RoutedOutput> {
        self.parser.push(data)?;
        self.take()
    }

    /// What follows does not continue what came before: another timeline,
    /// or the stream taken up somewhere else.
    ///
    /// The half-read box goes, the tracks stay — a discontinuity does not
    /// change what the stream is, and if it does, an init segment says so.
    pub fn discontinuity(&mut self) {
        self.parser.discontinuity();
    }

    /// Forget the position, keep the tracks: a box cut in half by a seek is
    /// not the start of anything.
    fn reset(&mut self) {
        self.parser.reset();
        self.started = false;
        self.staged_down = None;
    }

    /// Route what the parser staged: one arena slot for the lot, a slice of
    /// it per sample.
    fn take(&mut self) -> Result<RoutedOutput> {
        let mut routed = RoutedOutput::new();
        // A fragment is tens of samples and the list is of handles: asked
        // for once at its size, not grown to it.
        routed.0.reserve_exact(self.parser.staged());
        let batch = self.parser.take(|track, buffer: Buffer| {
            let pad = match track {
                FMp4Track::Video => VIDEO,
                FMp4Track::Audio => AUDIO,
            };
            routed.push(pad, buffer);
        })?;
        let Some(batch) = batch else {
            return Ok(routed);
        };
        // A new timeline's first batch: tell the executor where it starts,
        // so the pads re-anchor there and running time carries on. Not for
        // the first batch after a flush — nothing is anchored yet, and the
        // ordinary lazy anchor does it.
        if batch.new_timeline
            && self.started
            && let Some(first) = batch.first_pts
        {
            self.staged_down = Some(Event::Segment(SegmentEvent::new_time(first, None)));
        }
        self.started = true;
        Ok(routed)
    }
}

impl std::fmt::Debug for FMp4Demux {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FMp4Demux")
            .field("name", &self.name)
            .field("tracks", &self.tracks().len())
            .field("parser", &self.parser)
            .finish()
    }
}

impl Demuxer for FMp4Demux {
    fn demux(&mut self, buffer: Buffer) -> Result<RoutedOutput> {
        if buffer.metadata().is_discont() {
            self.discontinuity();
        }
        self.push(buffer.as_bytes())
    }

    fn pad_name(&self, pad: PadId) -> String {
        match pad {
            VIDEO => "video".into(),
            _ => "audio".into(),
        }
    }

    /// A TIME seek behind a source that takes them (`HlsSrc`): passed on as
    /// it is, less `ACCURATE` — the same answer, for the same reasons, as
    /// `TsDemuxElement` gives behind such a source. Behind one that counts
    /// in bytes there is nothing to translate with: this reads no index.
    fn handle_upstream_event(&mut self, event: &Event) -> EventResult {
        let Event::Seek(seek) = event else {
            return EventResult::NotHandled;
        };
        if seek.format != SegmentFormat::Time
            || seek.start.seek_type != SeekType::Set
            || self.source_axis == Some(SegmentFormat::Bytes)
        {
            return EventResult::NotHandled;
        }
        let mut passed: SeekEvent = seek
            .derive(SegmentFormat::Time, seek.start.clone())
            .with_stop(seek.stop.clone());
        passed.flags = seek.flags.without(SeekFlags::ACCURATE);
        EventResult::forward(Event::Seek(passed))
    }

    fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
        if let Event::Segment(segment) = &event {
            self.source_axis = Some(segment.format);
        }
        if matches!(event, Event::FlushStart) {
            self.reset();
        }
        Some(event)
    }

    /// Whatever is staged, and then a clean slate: a seek back from the end
    /// starts from it.
    fn flush(&mut self) -> Result<RoutedOutput> {
        // A refusal is reported after the reset: the slate is clean either way.
        let routed = self.take();
        self.reset();
        routed
    }

    fn take_downstream_event(&mut self) -> Option<Event> {
        self.staged_down.take()
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn outputs(&self) -> &[(PadId, Caps)] {
        &self.outputs
    }

    fn on_pad_added(&mut self, _callback: PadAddedCallback) {}

    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.parser.store_mut().set_budget(budget);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::ClockTime;

    const H264: [&[u8]; 3] = [
        include_bytes!("../../../tests/fixtures/fmp4/h264/init.mp4"),
        include_bytes!("../../../tests/fixtures/fmp4/h264/seg0.m4s"),
        include_bytes!("../../../tests/fixtures/fmp4/h264/seg1.m4s"),
    ];

    /// What came out on one pad, as `(pts ns, dts ns, bytes, keyframe)`.
    fn on_pad(out: &[(PadId, Buffer)], pad: PadId) -> Vec<(u64, u64, usize, bool)> {
        out.iter()
            .filter(|(p, _)| *p == pad)
            .map(|(_, b)| {
                let m = b.metadata();
                (m.pts.nanos(), m.dts.nanos(), b.len(), m.is_keyframe())
            })
            .collect()
    }

    fn feed(demux: &mut FMp4Demux, pieces: &[&[u8]], chunk: usize) -> Vec<(PadId, Buffer)> {
        let mut out = Vec::new();
        for piece in pieces {
            for part in piece.chunks(chunk) {
                out.extend(demux.push(part).unwrap().0);
            }
        }
        out
    }

    /// With nothing to play sound through, there is no audio pad and no
    /// audio sample: the track is read past.
    #[test]
    fn a_video_only_demuxer_has_no_audio_pad() {
        let mut demux = FMp4Demux::video_only();
        assert_eq!(demux.outputs().len(), 1);
        let out = feed(&mut demux, &H264, usize::MAX);
        assert_eq!(out.len(), 50);
        assert!(out.iter().all(|(pad, _)| *pad == VIDEO));
        assert!(demux.audio_track().is_none());
        assert_eq!(demux.stats().audio_samples, 0);
    }

    /// A discontinuity: the half-read box is dropped, the tracks are kept,
    /// the first sample out on each pad says so — and a segment is staged
    /// at the new timeline's first timestamp, but only once something has
    /// played, as after a seek nothing has.
    #[test]
    fn a_discontinuity_starts_a_timeline_without_forgetting_the_tracks() {
        let mut demux = FMp4Demux::new();
        // The init segment and the first media segment…
        let before = feed(&mut demux, &H264[..2], usize::MAX);
        assert!(!before.is_empty());
        assert!(before.iter().all(|(_, b)| !b.metadata().is_discont()));
        assert!(demux.take_downstream_event().is_none());
        // …half of something…
        assert!(demux.push(&H264[2][..500]).unwrap().0.is_empty());
        // …and then the stream is taken up elsewhere, with no init segment.
        demux.discontinuity();
        let after = demux.push(H264[2]).unwrap().0;
        assert_eq!(on_pad(&after, VIDEO).len(), 25);

        for pad in [VIDEO, AUDIO] {
            let flagged: Vec<bool> = after
                .iter()
                .filter(|(p, _)| *p == pad)
                .map(|(_, b)| b.metadata().is_discont())
                .collect();
            assert!(flagged[0], "the first on the pad");
            assert!(!flagged[1..].iter().any(|f| *f), "and only the first");
        }
        let first = after
            .iter()
            .filter_map(|(_, b)| b.metadata().pts.to_option())
            .min()
            .unwrap();
        match demux.take_downstream_event() {
            Some(Event::Segment(segment)) => {
                assert_eq!(segment.format, SegmentFormat::Time);
                assert_eq!(segment.start as u64, first.nanos());
            }
            other => panic!("no segment staged: {other:?}"),
        }

        // After a flush nothing is anchored, so nothing is re-anchored.
        let _ = demux.handle_downstream_event(Event::FlushStart);
        demux.discontinuity();
        assert!(!demux.push(H264[1]).unwrap().0.is_empty());
        assert!(demux.take_downstream_event().is_none());
    }

    /// A seek in the middle of a box drops the half of it (#832): read on
    /// from, the next segment would be taken for the rest of that box. The
    /// tracks stay, so no init segment is asked for.
    #[test]
    fn a_seek_drops_the_half_read_box() {
        let mut demux = FMp4Demux::new();
        feed(&mut demux, &H264[..2], usize::MAX);
        let half = H264[2].len() / 2;
        assert!(demux.push(&H264[2][..half]).unwrap().0.is_empty());

        assert!(demux.handle_downstream_event(Event::FlushStart).is_some());
        let after = demux.push(H264[1]).unwrap().0;
        assert_eq!(on_pad(&after, VIDEO).len(), 25, "the whole segment");
        assert!(after.iter().all(|(_, b)| !b.metadata().is_discont()));
    }

    /// A TIME seek is the source's when the source counts in time.
    #[test]
    fn a_time_seek_is_passed_on_to_a_source_that_takes_them() {
        let seek = SeekEvent::new_time(ClockTime::from_secs(7))
            .with_flags(SeekFlags::FLUSH | SeekFlags::KEY_UNIT | SeekFlags::ACCURATE);
        let mut demux = FMp4Demux::new();
        let time = SegmentEvent::new_time(ClockTime::ZERO, None);
        let _ = demux.handle_downstream_event(Event::Segment(time));
        match demux.handle_upstream_event(&Event::Seek(seek.clone())) {
            EventResult::Forward(event) => match *event {
                Event::Seek(passed) => {
                    assert_eq!(passed.seqnum(), seek.seqnum());
                    assert_eq!(passed.format, SegmentFormat::Time);
                    assert!(!passed.flags.contains(SeekFlags::ACCURATE));
                }
                other => panic!("forwarded a {}", other.name()),
            },
            _ => panic!("not passed on"),
        }
        let bytes = SegmentEvent::new_bytes(0, None);
        let _ = demux.handle_downstream_event(Event::Segment(bytes));
        assert!(matches!(
            demux.handle_upstream_event(&Event::Seek(seek)),
            EventResult::NotHandled
        ));
    }
}
