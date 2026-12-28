//! MP4 container demuxer.
//!
//! The reader — tracks, sample tables, seeking, Annex-B and ADTS on the way
//! out — is [`parallax_media::mp4`], which knows nothing of arenas or
//! pipelines. This module binds it to the engine: [`Mp4Demux`] is that
//! reader writing samples into an arena, and [`Mp4DemuxSource`] is the
//! pipeline element.

use crate::buffer::Buffer;
use crate::error::{Error, Result};
use crate::event::SeekSnap;
use crate::memory::{ArenaProfile, ArenaStore, OutputBudget, defaults};

pub use parallax_media::mp4::{
    Mp4AudioInfo, Mp4Codec, Mp4DemuxStats, Mp4SeekPoint, Mp4Track, Mp4TrackType, Mp4VideoInfo,
};
use std::io::{Read, Seek};

/// The MP4 demuxer's standalone arena sizing.
#[derive(Debug, Clone, Copy, Default)]
pub struct Mp4Profile;

impl ArenaProfile for Mp4Profile {
    const NAME: &'static str = "mp4demux";
    const SLOTS: usize = defaults::MP4_DEMUX_SLOT_COUNT;
}

/// The MP4 reader, writing samples into an arena. See
/// [`parallax_media::mp4::Mp4Demux`] for what it does.
pub type Mp4Demux<R> = parallax_media::mp4::Mp4Demux<R, ArenaStore<Mp4Profile>>;

/// A sample out of [`Mp4Demux`], as a [`Buffer`].
pub type Mp4Sample = parallax_media::mp4::Mp4Sample<Buffer>;

// ============================================================================
// Mp4DemuxSource (pipeline Demuxer)
// ============================================================================

// ============================================================================
// Mp4DemuxSource (pipeline Demuxer)
// ============================================================================

/// What a routed track's pad carries (#481): the track's codec, or nothing
/// said for a codec parallax has no variant for.
fn track_caps<R: Read + Seek + Send>(demux: &Mp4Demux<R>, id: u32) -> crate::format::Caps {
    demux
        .track(id)
        .and_then(|track| track.codec.media_format())
        .map_or_else(crate::format::Caps::any, crate::format::Caps::new)
}

/// What is known of a track's next sample.
///
/// Three states, because two of them were once one: a track whose refill
/// had failed for want of a slot looked like one that had ended, and stayed
/// silent, or black, until the next seek.
#[expect(
    clippy::large_enum_variant,
    reason = "there is one for each track, and a box would be an allocation for each sample"
)]
enum ReadAhead {
    /// Not read yet, or the read is to be tried again.
    Unread,
    Sample(Mp4Sample),
    /// There is none.
    Ended,
}

/// The read-ahead of `tracks` tracks that are to be read from where the
/// reader stands.
fn unread(tracks: usize) -> Vec<ReadAhead> {
    (0..tracks).map(|_| ReadAhead::Unread).collect()
}

/// [`Mp4Demux`] as a *source-style* pipeline element with routed A/V pads.
///
/// The demuxer owns its reader (MP4 needs `Seek` over the whole file, so it
/// cannot be fed chunks), which makes it the pipeline's source — add it with
/// [`add_demuxer`](crate::pipeline::Pipeline::add_demuxer) and give it no
/// input link:
///
/// ```rust,ignore
/// let file = std::fs::File::open("movie.mp4")?;
/// let size = file.metadata()?.len();
/// let demux = Mp4Demux::new(std::io::BufReader::new(file), size)?;
///
/// let node = pipeline.add_demuxer("mp4demux", Mp4DemuxSource::new(demux));
/// pipeline.link_pads(node, "video", video_branch, "sink")?;
/// pipeline.link_pads(node, "audio", audio_branch, "sink")?;
/// ```
///
/// Samples are emitted in decode order across the selected tracks (smallest
/// DTS first), so audio and video interleave the way the file laid them out.
/// The first video track routes to the `"video"` pad and the first audio
/// track to `"audio"`; further tracks are ignored. Buffer metadata carries
/// pts/dts/duration, the keyframe flag, and the track id as `stream_id`, and
/// H.264 keyframes arrive as self-contained Annex-B — exactly what the
/// app-driven feeder thread used to assemble by hand.
pub struct Mp4DemuxSource<R: Read + Seek + Send> {
    demux: Mp4Demux<R>,
    outputs: Vec<(crate::element::PadId, crate::format::Caps)>,
    /// `(track_id, pad)` for each routed track.
    tracks: Vec<(u32, crate::element::PadId)>,
    /// Where to report what this file holds (#278).
    bus: Option<crate::pipeline::bus::BusHandle>,
    /// Whether the stream collection has gone out.
    reported: bool,
    /// Read-ahead of one sample per track, for DTS-ordered interleaving.
    pending: Vec<ReadAhead>,
    /// Went back to the top and has sent nothing since: a lap with nothing
    /// to send must not be followed by another.
    rewound: bool,
    /// Restart from the top at EOS instead of ending (see [`with_loop`](Self::with_loop)).
    looping: crate::control::LoopControl,
    /// A Segment staged for the executor to emit on every pad before the
    /// next buffer (#265). The `with_loop` rewind is not a seek, so nothing
    /// else re-establishes the timeline at the lap boundary.
    staged_segment: Option<crate::event::SegmentEvent>,
    /// Trick-play rate from the last handled seek (#165): while > 1.0,
    /// only video keyframes are emitted (audio muted) — fast-forward as
    /// GStreamer's keyframe trick mode. A rate-1.0 seek restores normal
    /// playback. PTS untouched: the post-seek Segment carries the rate
    /// and sinks pace by segment running time.
    trick_rate: f64,
    /// Playback stop from the last handled seek's `stop` (#165): a track
    /// whose next sample's PTS is at or past this counts as exhausted, so
    /// playback really ends at `stop` (the executor turns the resulting Eos
    /// into `SegmentDone` for a SEGMENT-flagged seek). Cleared by a seek
    /// with no stop.
    stop_ns: Option<u64>,
    /// Reverse playback cursor (#165, `trick_rate < 0`): the next backward
    /// keyframe probe position. `None` while reverse is active means the
    /// walk passed the range's bottom — Eos. Keyframe-only, video-only
    /// (GStreamer's keyframe reverse trick mode); PTS stay true (decreasing)
    /// and the reverse segment maps them to increasing running time.
    reverse_cursor_ns: Option<u64>,
    /// Bottom of the reverse range (the seek's `start`).
    reverse_end_ns: u64,
}

impl<R: Read + Seek + Send> Mp4DemuxSource<R> {
    /// Wrap an opened [`Mp4Demux`], selecting its first video and first
    /// audio track.
    pub fn new(demux: Mp4Demux<R>) -> Self {
        use crate::element::PadId;
        let mut outputs = Vec::new();
        let mut tracks = Vec::new();
        if let Some(id) = demux.video_track_id() {
            outputs.push((PadId(0), track_caps(&demux, id)));
            tracks.push((id, PadId(0)));
        }
        if let Some(id) = demux.audio_track_id() {
            outputs.push((PadId(1), track_caps(&demux, id)));
            tracks.push((id, PadId(1)));
        }
        let pending = unread(tracks.len());
        Self {
            demux,
            outputs,
            tracks,
            bus: None,
            reported: false,
            pending,
            rewound: false,
            looping: crate::control::LoopControl::new(false),
            staged_segment: None,
            trick_rate: 1.0,
            stop_ns: None,
            reverse_cursor_ns: None,
            reverse_end_ns: 0,
        }
    }

    /// Wrap an opened [`Mp4Demux`], selecting only its first video track.
    ///
    /// The audio pad never exists, so nothing is routed to it — for players
    /// running without an audio branch, this beats leaving the pad unlinked
    /// (which drops each audio sample with a rate-limited warning).
    pub fn video_only(demux: Mp4Demux<R>) -> Self {
        Self::new(demux).drop_audio()
    }

    /// Drop the audio pad, keeping whatever video track is selected.
    ///
    /// Distinct from `with_tracks(video, None)`, which means "take the
    /// container's default audio track" — the difference between *no* audio
    /// and *the usual* audio, and getting it wrong leaves an unlinked pad
    /// dropping every audio buffer it is handed.
    pub fn drop_audio(mut self) -> Self {
        self.tracks.retain(|(_, pad)| pad.0 != 1);
        self.outputs.retain(|(pad, _)| pad.0 != 1);
        self.pending = unread(self.tracks.len());
        self
    }

    /// Route specific tracks instead of the first of each type (#278).
    ///
    /// `None` keeps the default pick. An id that is not in the file, or names
    /// a track of the wrong type, is an error rather than a silent fall-back.
    ///
    /// Construction-time by design: switching a track mid-stream would mean a
    /// different decoder element, and the graph is fixed at `start()`.
    pub fn with_tracks(mut self, video: Option<u32>, audio: Option<u32>) -> Result<Self> {
        use crate::element::PadId;

        let video = match video {
            Some(id) => Some(self.require_track(id, Mp4TrackType::Video)?),
            None => self.demux.video_track_id(),
        };
        let audio = match audio {
            Some(id) => Some(self.require_track(id, Mp4TrackType::Audio)?),
            None => self.demux.audio_track_id(),
        };

        // The picture and the sound are chosen again; a subtitle track that
        // was routed stays routed.
        self.outputs.retain(|(pad, _)| pad.0 == 2);
        self.tracks.retain(|(_, pad)| pad.0 == 2);
        if let Some(id) = video {
            self.outputs.push((PadId(0), track_caps(&self.demux, id)));
            self.tracks.push((id, PadId(0)));
        }
        if let Some(id) = audio {
            self.outputs.push((PadId(1), track_caps(&self.demux, id)));
            self.tracks.push((id, PadId(1)));
        }
        self.pending = unread(self.tracks.len());
        Ok(self)
    }

    /// Route a text subtitle track to the `"subtitle"` pad (#327), or stop
    /// routing one.
    ///
    /// Off unless asked for, as in `MkvDemux`: nothing decodes a cue
    /// nobody is showing. The track has to be `tx3g`; each buffer on the pad
    /// is one cue's UTF-8 text, with the cue's time and duration.
    pub fn with_subtitle_track(mut self, subtitle: Option<u32>) -> Result<Self> {
        use crate::element::PadId;
        const PAD: PadId = PadId(2);
        self.tracks.retain(|(_, pad)| *pad != PAD);
        self.outputs.retain(|(pad, _)| *pad != PAD);
        if let Some(id) = subtitle {
            let id = self.require_track(id, Mp4TrackType::Subtitle)?;
            if !self.demux.subtitle_track_ids().any(|text| text == id) {
                return Err(Error::Config(format!(
                    "MP4 track {id} is a subtitle track this demuxer cannot read as text"
                )));
            }
            self.outputs.push((PAD, track_caps(&self.demux, id)));
            self.tracks.push((id, PAD));
        }
        self.pending = unread(self.tracks.len());
        Ok(self)
    }

    /// Check that `id` names a track of `kind`, and return it.
    fn require_track(&self, id: u32, kind: Mp4TrackType) -> Result<u32> {
        match self.demux.track(id) {
            Some(track) if track.track_type == kind => Ok(id),
            Some(track) => Err(Error::Config(format!(
                "MP4 track {id} is {:?}, not {kind:?}",
                track.track_type
            ))),
            None => Err(Error::Config(format!("MP4 has no track {id}"))),
        }
    }

    /// Tell the bus what this file holds, once (#278).
    ///
    /// From `produce` rather than from `set_bus`: the executor hands the bus
    /// over before the pipeline is running, and a message posted then has
    /// nobody listening — the application takes the bus off `start()`.
    fn report_streams(&mut self) {
        if self.reported {
            return;
        }
        self.reported = true;
        let Some(bus) = self.bus.clone() else {
            return;
        };
        let reports = self
            .demux
            .tracks()
            .iter()
            .map(|track| super::StreamReport {
                id: format!("mp4:{}", track.id),
                kind: match track.track_type {
                    Mp4TrackType::Video => crate::element::muxer::StreamType::Video,
                    Mp4TrackType::Audio => crate::element::muxer::StreamType::Audio,
                    Mp4TrackType::Subtitle => crate::element::muxer::StreamType::Subtitle,
                    Mp4TrackType::Unknown => crate::element::muxer::StreamType::Data,
                },
                label: track.label.clone(),
                caps: track.codec.to_string(),
                selected: self.tracks.iter().any(|(id, _)| *id == track.id),
            })
            .collect();
        super::post_streams(
            &bus,
            "mp4",
            crate::clock::ClockTime::from_nanos(self.demux.duration_ns()),
            reports,
            self.demux.chapters(),
        );
    }

    /// Loop playback: at end of stream, seek back to the start and keep
    /// producing instead of reporting EOS.
    ///
    /// This is the only way to loop a windowed player in-process — winit
    /// allows one event loop per process ever, so tearing the pipeline down
    /// and rebuilding it cannot reopen the window. The stream then never
    /// ends on its own; stop it with [`PipelineHandle::stop`].
    ///
    /// The rewind emits a fresh `Segment` on every pad (#265), so running
    /// time stays monotonic across the lap boundary and paced sinks keep
    /// A/V locked through it — but it is not a flush, so anything already
    /// queued downstream plays out first. For a lap boundary the pipeline
    /// treats as a real segment end, drive a
    /// [`SeekFlags::SEGMENT`](crate::event::SeekFlags::SEGMENT) seek loop
    /// from the bus instead (respond to `MessageKind::SegmentDone` with a
    /// non-flushing SEGMENT seek back to the start, #165).
    ///
    /// The flag is also a live switch: [`control()`](crate::control::Controllable::control)
    /// hands out a [`LoopControl`](crate::control::LoopControl) — clone it
    /// before `start()` — that turns the loop on or off while the pipeline
    /// runs. It is read only at the end of the file, so switching it off lets
    /// the current lap finish, and switching it on after the demuxer has
    /// already ended the stream changes nothing.
    ///
    /// [`PipelineHandle::stop`]: crate::pipeline::PipelineHandle::stop
    pub fn with_loop(self, looping: bool) -> Self {
        self.looping.set_enabled(looping);
        self
    }

    /// The wrapped demuxer (e.g. for `seek_all_to_time`).
    pub fn demux_mut(&mut self) -> &mut Mp4Demux<R> {
        &mut self.demux
    }

    /// Forget what was read ahead: the reader stands elsewhere. In place, for
    /// a loop does it on every lap.
    fn read_ahead_again(&mut self) {
        self.pending.fill_with(|| ReadAhead::Unread);
    }

    /// Read ahead on track index `i`, unless that is done.
    ///
    /// An error leaves the track where it was. [`Error::PoolExhausted`] is
    /// one the executor calls `produce` again after, so it must cost a retry
    /// and nothing else.
    fn refill(&mut self, i: usize) -> Result<()> {
        if matches!(self.pending[i], ReadAhead::Unread) {
            self.pending[i] = match self.demux.read_sample(self.tracks[i].0)? {
                Some(sample) => ReadAhead::Sample(sample),
                None => ReadAhead::Ended,
            };
        }
        Ok(())
    }

    /// Reverse trick mode (#165): walk video keyframes backward from the
    /// cursor. Each call snaps the cursor to the previous sync sample,
    /// emits it, and moves the cursor just below it; passing the range's
    /// bottom (or keyframe 0) ends the walk. Audio is muted — its samples
    /// are never read.
    fn produce_reverse(&mut self) -> Result<crate::element::DemuxerProduce> {
        use crate::element::{DemuxerProduce, RoutedOutput};

        let Some((video_track, video_pad)) =
            self.tracks.iter().find(|(_, pad)| pad.0 == 0).copied()
        else {
            return Ok(DemuxerProduce::Eos);
        };
        let Some(cursor) = self.reverse_cursor_ns else {
            return Ok(DemuxerProduce::Eos);
        };
        let point = self.demux.seek_all_to_time(cursor, SeekSnap::Before)?;
        let k = point.time_ns;
        if k < self.reverse_end_ns {
            self.reverse_cursor_ns = None;
            return Ok(DemuxerProduce::Eos);
        }
        let Some(sample) = self.demux.read_sample(video_track)? else {
            self.reverse_cursor_ns = None;
            return Ok(DemuxerProduce::Eos);
        };
        // Strictly decreasing: the next probe sits below this keyframe, so
        // SeekSnap::Before cannot land on it again — termination guaranteed.
        self.reverse_cursor_ns = (k > self.reverse_end_ns && k > 0).then(|| k - 1);
        Ok(DemuxerProduce::Routed(RoutedOutput::single(
            video_pad,
            sample.buffer,
        )))
    }
}

impl<R: Read + Seek + Send> crate::control::Controllable for Mp4DemuxSource<R> {
    type Control = crate::control::LoopControl;

    /// The live switch for [`with_loop`](Self::with_loop).
    fn control(&self) -> Self::Control {
        self.looping.clone()
    }
}

impl<R: Read + Seek + Send> crate::element::Demuxer for Mp4DemuxSource<R> {
    fn set_bus(&mut self, bus: crate::pipeline::bus::BusHandle) {
        self.bus = Some(bus);
    }

    fn take_downstream_event(&mut self) -> Option<crate::event::Event> {
        self.staged_segment.take().map(crate::event::Event::Segment)
    }

    fn demux(&mut self, _buffer: Buffer) -> Result<crate::element::RoutedOutput> {
        Err(Error::Config(
            "Mp4DemuxSource owns its reader; add it with no input link".into(),
        ))
    }

    fn produce(&mut self) -> Result<crate::element::DemuxerProduce> {
        use crate::element::{DemuxerProduce, RoutedOutput};

        self.report_streams();

        if self.trick_rate < 0.0 {
            return self.produce_reverse();
        }

        // Before a sample is taken, so that a refill that fails takes none
        // with it.
        for i in 0..self.tracks.len() {
            self.refill(i)?;
        }

        // Fast-forward (#165): drop pending samples that are not video
        // keyframes before interleaving, refilling as we go. Reads still
        // touch every sample (a stss-walk fast path is a later slice);
        // only decode-side work is saved, which is the expensive part.
        if self.trick_rate > 1.0 {
            for i in 0..self.tracks.len() {
                loop {
                    match &self.pending[i] {
                        ReadAhead::Sample(s) if self.tracks[i].1.0 != 0 || !s.is_keyframe => {
                            self.pending[i] = ReadAhead::Unread;
                            self.refill(i)?;
                        }
                        _ => break,
                    }
                }
            }
        }

        // Emit the pending sample with the smallest DTS. A sample at or past
        // the seek's stop counts its track as exhausted (#165) — playback
        // ends at `stop`, not at the file's end.
        let past_stop = |s: &Mp4Sample| {
            self.stop_ns
                .is_some_and(|stop| s.buffer.metadata().pts.nanos() >= stop)
        };
        let next = self
            .pending
            .iter()
            .enumerate()
            .filter_map(|(i, ahead)| match ahead {
                ReadAhead::Sample(sample) => Some((i, sample)),
                ReadAhead::Unread | ReadAhead::Ended => None,
            })
            .filter(|(_, s)| !past_stop(s))
            .min_by_key(|(_, s)| s.dts_ns)
            .map(|(i, _)| i);

        let Some(i) = next else {
            if self.looping.is_enabled() && !self.rewound {
                self.rewound = true;
                // Rewind and keep going — one keyframe-snapped seek to zero,
                // then read ahead again.
                self.demux.seek_all_to_time(0, SeekSnap::Before)?;
                self.read_ahead_again();
                // Re-establish the timeline for the new lap: PTS restart at
                // zero, running time must not. The executor fills in the
                // base already consumed (#265).
                self.staged_segment = Some(crate::event::SegmentEvent::new_time(
                    crate::clock::ClockTime::ZERO,
                    None,
                ));
                return self.produce();
            }
            return Ok(DemuxerProduce::Eos);
        };
        let ReadAhead::Sample(sample) = std::mem::replace(&mut self.pending[i], ReadAhead::Unread)
        else {
            unreachable!("selected a pending sample");
        };
        self.rewound = false;
        Ok(DemuxerProduce::Routed(RoutedOutput::single(
            self.tracks[i].1,
            sample.buffer,
        )))
    }

    fn pad_name(&self, pad: crate::element::PadId) -> String {
        // Exhaustive on purpose: the catch-all used to be `_ => "audio"`, so
        // a third pad would silently collide with the audio one (#279).
        match pad.0 {
            0 => "video".into(),
            1 => "audio".into(),
            _ => "subtitle".into(),
        }
    }

    fn handle_upstream_event(&mut self, event: &crate::event::Event) -> crate::event::EventResult {
        use crate::event::{Event, EventResult, SeekType, SegmentFormat};

        // PipelineHandle::seek reaches a source-style demuxer here: land all
        // tracks on a consistent keyframe-snapped position and drop the
        // read-ahead so the next produce() starts from the seek point. The
        // executor then runs FlushStart → FlushStop → Segment on every pad.
        let Event::Seek(seek) = event else {
            return EventResult::NotHandled;
        };
        if seek.format != SegmentFormat::Time || seek.start.seek_type != SeekType::Set {
            return EventResult::NotHandled;
        }

        // Reverse (#165): keyframe-only backward walk over [start, stop).
        // The reported landing is the TOP of the range — where playback
        // begins; the executor builds the segment as [start, stop] with the
        // seek's negative rate.
        if seek.rate < 0.0 {
            let start_ns = seek.start.position.max(0) as u64;
            let stop_ns = match seek.stop.seek_type {
                SeekType::Set => seek.stop.position.max(0) as u64,
                _ => {
                    let d = self.demux.duration_ns();
                    if d == 0 {
                        tracing::warn!(
                            "mp4demux: reverse seek needs a stop or a known duration; refused"
                        );
                        return EventResult::Error;
                    }
                    d
                }
            };
            if stop_ns <= start_ns {
                tracing::warn!("mp4demux: reverse seek range is empty ({start_ns}..{stop_ns})");
                return EventResult::Error;
            }
            self.read_ahead_again();
            self.staged_segment = None;
            self.trick_rate = seek.rate;
            self.rewound = false;
            self.stop_ns = None;
            self.reverse_end_ns = start_ns;
            self.reverse_cursor_ns = Some(stop_ns - 1);
            tracing::info!(
                "mp4demux: reverse seek over [{start_ns}, {stop_ns}) ns, keyframes only"
            );
            return EventResult::handled_at(stop_ns as i64);
        }

        let snap = seek.flags.snap().unwrap_or(SeekSnap::Before);
        match self
            .demux
            .seek_all_to_time(seek.start.position.max(0) as u64, snap)
        {
            Ok(point) => {
                tracing::info!(
                    "mp4demux: seek to {} ns landed at {} ns (keyframe, {snap:?})",
                    seek.start.position,
                    point.time_ns
                );
                self.read_ahead_again();
                // A loop rewind may have staged a Segment that this seek just
                // superseded; emitting it afterwards would re-anchor both pads
                // at zero on top of the seek's own segment (#265).
                self.staged_segment = None;
                // Trick play (#165): the seek's rate governs playback until
                // the next handled seek changes it (rate 0 is nonsense —
                // treat as normal). A forward seek always leaves reverse.
                self.trick_rate = if seek.rate > 0.0 { seek.rate } else { 1.0 };
                self.rewound = false;
                self.reverse_cursor_ns = None;
                // Honor the seek's stop (#165): playback ends there. A seek
                // without a stop clears any previous one.
                self.stop_ns = match seek.stop.seek_type {
                    SeekType::Set => Some(seek.stop.position.max(0) as u64),
                    _ => None,
                };
                // The keyframe actually landed on (may be before the
                // request) — Segment/SeekDone report it (#162).
                EventResult::handled_at(point.time_ns as i64)
            }
            Err(e) => {
                tracing::warn!("mp4demux: seek failed: {e}");
                EventResult::Error
            }
        }
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn query_duration(&self) -> Option<crate::pipeline::seek::DurationQuery> {
        let d = self.demux.duration_ns();
        Some(crate::pipeline::seek::DurationQuery {
            format: crate::event::SegmentFormat::Time,
            // 0 from the mvhd means "unknown", not "empty file".
            duration: (d > 0).then_some(d),
        })
    }

    fn outputs(&self) -> &[(crate::element::PadId, crate::format::Caps)] {
        &self.outputs
    }

    fn on_pad_added(&mut self, _callback: crate::element::PadAddedCallback) {}

    fn name(&self) -> &str {
        "mp4demux"
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.demux.store_mut().set_budget(budget);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::element::{Demuxer, DemuxerProduce, PadId};

    const FILM: &[u8] = include_bytes!("../../../tests/fixtures/tiny_h264_aac_chapters.mp4");

    /// Everything the film's demuxer sends, by pad and timestamp, and how
    /// often it had no slot for a sample. The buffers sent are kept until
    /// that happens.
    fn read_through(budget: Option<OutputBudget>) -> (Vec<(PadId, u64)>, usize) {
        let demux = Mp4Demux::new(std::io::Cursor::new(FILM), FILM.len() as u64).unwrap();
        let mut source = Mp4DemuxSource::new(demux);
        if let Some(budget) = budget {
            source.set_output_budget(budget);
        }
        let (mut sent, mut held, mut starved) = (Vec::new(), Vec::new(), 0);
        loop {
            match source.produce() {
                Ok(DemuxerProduce::Routed(output)) => {
                    for (pad, buffer) in output {
                        sent.push((pad, buffer.metadata().pts.nanos()));
                        held.push(buffer);
                    }
                }
                Ok(DemuxerProduce::Eos) => return (sent, starved),
                Ok(DemuxerProduce::WouldBlock) => {}
                Err(Error::PoolExhausted) => {
                    assert!(!held.is_empty(), "no slot, and nobody holds one");
                    starved += 1;
                    held.clear();
                }
                Err(e) => panic!("{e}"),
            }
        }
    }

    /// A recording whose microphone never delivered has a sound track with
    /// nothing in it. It can be sought in, and looped.
    #[test]
    fn a_track_without_samples_does_not_stop_a_seek() {
        use crate::elements::{Mp4AudioTrackConfig, Mp4Mux, Mp4MuxConfig, Mp4VideoTrackConfig};
        let mut mux = Mp4Mux::new(std::io::Cursor::new(Vec::new()), Mp4MuxConfig::vp9()).unwrap();
        let video = mux
            .add_video_track(Mp4VideoTrackConfig::vp9(16, 16))
            .unwrap();
        mux.add_audio_track(Mp4AudioTrackConfig::aac(48_000, 2))
            .unwrap();
        let ms = crate::clock::ClockTime::from_millis;
        for n in 0..100 {
            mux.write_video_sample(video, &[0; 32], ms(n * 40), ms(n * 40), ms(40), n % 10 == 0)
                .unwrap();
        }
        let film = mux.finish().unwrap().into_inner();
        let len = film.len() as u64;
        let demux = Mp4Demux::new(std::io::Cursor::new(film), len).unwrap();
        let mut source = Mp4DemuxSource::new(demux);
        assert_eq!(source.tracks.len(), 2);
        let next = |source: &mut Mp4DemuxSource<_>| match source.produce().unwrap() {
            DemuxerProduce::Routed(output) => {
                let (_, buffer) = output.into_iter().next().unwrap();
                Some(buffer.metadata().pts)
            }
            _ => None,
        };
        assert_eq!(next(&mut source), Some(ms(0)));
        let seek = crate::event::Event::Seek(crate::event::SeekEvent::new_time(ms(2_000)));
        assert!(source.handle_upstream_event(&seek).is_handled());
        for n in 50..100 {
            assert_eq!(next(&mut source), Some(ms(n * 40)));
        }
        assert_eq!(next(&mut source), None);
        source.looping.set_enabled(true);
        assert_eq!(next(&mut source), Some(ms(0)), "round again");
    }

    /// Fast forward sends only pictures, so a film without any has nothing to
    /// send, lap after lap: that is the end, not a loop.
    #[test]
    fn a_loop_with_nothing_to_send_ends() {
        let demux = Mp4Demux::new(std::io::Cursor::new(FILM), FILM.len() as u64).unwrap();
        let mut source = Mp4DemuxSource::new(demux);
        source.tracks.retain(|(_, pad)| pad.0 == 1);
        source.pending = unread(source.tracks.len());
        source.looping.set_enabled(true);
        source.trick_rate = 2.0;
        assert!(matches!(source.produce(), Ok(DemuxerProduce::Eos)));
        // At its own speed it goes round.
        source.trick_rate = 1.0;
        source.rewound = false;
        for _ in 0..500 {
            assert!(matches!(source.produce(), Ok(DemuxerProduce::Routed(_))));
        }
    }

    /// Being out of slots costs a retry. It used to cost the sample in hand,
    /// and then the rest of its track: the one that could not be read ahead
    /// was taken for the end of it.
    #[test]
    fn a_full_arena_loses_no_sample_and_ends_no_track() {
        let (all, _) = read_through(None);
        assert!(
            [0, 1]
                .iter()
                .all(|n| all.iter().any(|(pad, _)| pad.0 == *n))
        );
        let (sent, starved) = read_through(Some(OutputBudget::new(2, 1)));
        assert_eq!(sent, all);
        assert!(starved > 3, "out of slots {starved} time(s)");
    }
}
