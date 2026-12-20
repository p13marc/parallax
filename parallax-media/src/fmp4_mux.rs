//! Fragmented MP4, written: access units in, an init segment and fragments
//! out (#353).
//!
//! See [`FMp4Writer`]. Where the bytes go is a [`UnitStore`]: the engine's
//! `FMp4Mux` element gives it arena slots, a browser or a test a
//! [`VecStore`](crate::output::VecStore).

use std::collections::VecDeque;
use std::io::Cursor;
use std::time::Duration;

use crate::clock::ClockTime;
use crate::codec::adts::{self, AdtsConfig};
use crate::codec::annexb;
use crate::error::{Error, Result};
use crate::format::{AudioCodec, MediaFormat, VideoCodec};
use crate::metadata::{BufferFlags, Metadata};
use crate::mp4::{TrackEdit, with_edit_lists};
use crate::output::UnitStore;
use crate::reorder::{Decode, MAX_REORDER_DEPTH, ReorderClock};

/// Video is counted in 90 kHz ticks, as MPEG has always counted it.
const VIDEO_TIMESCALE: u32 = 90_000;

/// A sample that depends on no other (`sample_depends_on` = 2).
const SYNC: u32 = 0x0200_0000;

/// A sample that depends on others and is not a sync sample
/// (`sample_depends_on` = 1, `sample_is_non_sync_sample`).
const NON_SYNC: u32 = 0x0101_0000;

/// How long a declared track may stay silent — in stream time, counted by
/// the tracks that did speak — before the init segment goes out without it.
const SILENT_TRACK: Duration = Duration::from_secs(10);

/// Samples per AAC-LC frame.
const AAC_FRAME: u32 = 1024;

/// One video and one audio track at most.
const MAX_TRACKS: usize = 2;

/// What a track of an [`FMp4Writer`] carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FMp4TrackKind {
    /// H.264.
    Video,
    /// AAC.
    Audio,
}
use FMp4TrackKind as Kind;

impl std::fmt::Display for Kind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Kind::Video => "video",
            Kind::Audio => "audio",
        })
    }
}

/// What a track turned out to be: what its sample entry needs.
#[derive(Debug, Clone)]
enum Setup {
    H264 {
        sps: Vec<u8>,
        pps: Vec<u8>,
        width: u16,
        height: u16,
        /// How many frames the stream holds back, as its SPS states (0 if
        /// it does not say): what decode times are derived at for a stream
        /// that states none.
        reorder_depth: u32,
    },
    Aac(AdtsConfig),
}

#[derive(Debug, Clone, Copy)]
struct Sample {
    /// Decode time, in the track's timescale.
    dts: u64,
    duration: u32,
    size: u32,
    /// Presentation minus decode time, in the track's timescale.
    cts: i32,
    sync: bool,
    pts_ns: ClockTime,
    dts_ns: ClockTime,
}

/// One of the first frames of an H.264 track whose decode times are
/// derived, waiting for them: they are decoded before the earliest of the
/// first `depth + 1` shown, which only the frame after them says (#717).
/// Its bytes are in the track's `data` already.
#[derive(Debug, Clone, Copy, Default)]
struct Lead {
    /// Presentation time, in the track's timescale.
    pts: i64,
    pts_ns: ClockTime,
    size: u32,
    sync: bool,
    /// What its buffer said it lasts.
    stated: ClockTime,
}

#[derive(Debug)]
struct Track {
    kind: Kind,
    /// Its `track_ID` in the file, given when the init segment is written.
    id: u32,
    timescale: u32,
    setup: Option<Setup>,
    /// Left out of the init segment; its buffers are dropped.
    absent: bool,
    ended: bool,
    /// Samples whose duration is known, waiting for the fragment to end.
    samples: Vec<Sample>,
    /// The newest sample: the next one's decode time says how long it is.
    open: Option<Sample>,
    /// The bytes of `samples`, then of `open`; while the lead-in waits,
    /// its frames'.
    data: Vec<u8>,
    last_duration: u32,
    /// Whether a buffer of the track has stated its decode time.
    states_dts: bool,
    /// What derives the decode times of an H.264 track that states none,
    /// and the lead-in its media timeline is moved on by, which its edit
    /// list takes back off (below, in `take_video`). A track derives from
    /// its first sample, which also sets it up, or never, so the init
    /// segment, which waits for every track to be set up, knows which
    /// tracks have an edit. Once a track derives, it derives to its end.
    derived: Option<(ReorderClock, i64)>,
    /// The first `lead_len` are the track's first frames, in decode order,
    /// while the clock says their decode times are not yet known: there is
    /// no sample before them, and their bytes are all of `data`. Letting
    /// them go sets `lead_len` to zero and leaves them where they are, so a
    /// [`Mark`] that kept the count puts them back.
    lead: [Lead; MAX_REORDER_DEPTH as usize],
    lead_len: usize,
}

/// Where a track stood before a buffer was taken. A buffer is taken whole
/// or not at all: an error partway — a NAL unit or a gap too large, a
/// decode time going back, an ADTS frame in a new configuration after
/// others were staged — puts the track back here, or the bytes staged
/// before it would stay in `data` with no sample to account for them, and
/// every later fragment would slice its samples out of the wrong place.
#[derive(Clone, Copy)]
struct Mark {
    data: usize,
    samples: usize,
    open: Option<Sample>,
    last_duration: u32,
    timescale: u32,
    set_up: bool,
    states_dts: bool,
    derived: Option<(ReorderClock, i64)>,
    lead_len: usize,
}

impl Track {
    fn mark(&self) -> Mark {
        Mark {
            data: self.data.len(),
            samples: self.samples.len(),
            open: self.open,
            last_duration: self.last_duration,
            timescale: self.timescale,
            set_up: self.setup.is_some(),
            states_dts: self.states_dts,
            derived: self.derived,
            lead_len: self.lead_len,
        }
    }

    /// Back to `mark`. Taking a buffer only appends samples, bytes and
    /// lead-in frames, replaces `open`, and lets the lead-in go by its
    /// count, so this is exact.
    fn restore(&mut self, mark: Mark) {
        self.data.truncate(mark.data);
        self.samples.truncate(mark.samples);
        self.open = mark.open;
        self.last_duration = mark.last_duration;
        self.timescale = mark.timescale;
        self.states_dts = mark.states_dts;
        self.derived = mark.derived;
        self.lead_len = mark.lead_len;
        if !mark.set_up {
            self.setup = None;
        }
    }

    fn new(kind: Kind, setup: Option<Setup>) -> Self {
        let timescale = match &setup {
            Some(Setup::Aac(config)) => config.sample_rate(),
            _ => VIDEO_TIMESCALE,
        };
        Self {
            kind,
            id: 0,
            timescale,
            setup,
            absent: false,
            ended: false,
            samples: Vec::new(),
            open: None,
            data: Vec::new(),
            last_duration: 0,
            states_dts: false,
            derived: None,
            lead: [Lead::default(); MAX_REORDER_DEPTH as usize],
            lead_len: 0,
        }
    }

    /// A duration for a sample nothing came after.
    fn guess_duration(&self, stated: ClockTime) -> u32 {
        if let Some(stated) = stated.to_option().filter(|d| d.nanos() > 0) {
            return ticks(stated.nanos(), self.timescale).min(u64::from(u32::MAX)) as u32;
        }
        if self.last_duration > 0 {
            return self.last_duration;
        }
        match self.kind {
            Kind::Video => VIDEO_TIMESCALE / 30,
            Kind::Audio => AAC_FRAME,
        }
    }

    /// Add a sample whose bytes are the last `size` of `data`. The one
    /// before it learns its duration.
    fn push(&mut self, sample: Sample, stated: ClockTime) -> Result<()> {
        if let Some(mut open) = self.open.take() {
            let Some(gap) = sample.dts.checked_sub(open.dts) else {
                return Err(Error::Element(format!(
                    "fmp4mux: {} decode time went back from {} to {} — a fragmented \
                     MP4 track's time only moves forward",
                    self.kind, open.dts_ns, sample.dts_ns
                )));
            };
            open.duration = u32::try_from(gap).map_err(|_| {
                Error::Element(format!(
                    "fmp4mux: a {} gap of {gap} ticks does not fit a sample duration",
                    self.kind
                ))
            })?;
            self.last_duration = open.duration;
            self.samples.push(open);
        }
        let mut sample = sample;
        sample.duration = self.guess_duration(stated);
        self.open = Some(sample);
        Ok(())
    }

    /// Push the lead-in, its decode times now known: `clock`'s, moved on by
    /// `lead` (`take_video`), and its composition times with them. Each
    /// frame learns its duration from the next, the last from the frame
    /// after the lead-in, or the end of the stream.
    fn release_lead(&mut self, clock: &ReorderClock, lead: i64) -> Result<()> {
        let held = std::mem::take(&mut self.lead_len);
        for (k, decode) in clock.lead_in().take(held).enumerate() {
            let waiting = self.lead[k];
            let dts = u64::try_from(decode + lead).unwrap_or(0);
            let cts = i32::try_from(waiting.pts - decode)
                .map_err(|_| Error::Element("fmp4mux: PTS and DTS too far apart".into()))?;
            self.push(
                Sample {
                    dts,
                    duration: 0,
                    size: waiting.size,
                    cts,
                    sync: waiting.sync,
                    pts_ns: waiting.pts_ns,
                    dts_ns: ClockTime::from_nanos(nanos(dts, self.timescale)),
                },
                waiting.stated,
            )?;
        }
        Ok(())
    }

    /// The track's edit, for the init segment: a track whose decode times
    /// are derived is presented from the lead-in into its media timeline
    /// on (`take_video`), to the end of whatever the fragments bring. Every
    /// other track has none.
    fn edit(&self) -> Option<TrackEdit> {
        let (_, lead) = self.derived?;
        Some(TrackEdit {
            media_time: u64::try_from(lead).ok().filter(|&lead| lead > 0)?,
            span: 0,
            timescale: self.timescale,
        })
    }

    /// Where a buffer stamped `at` starts, in ticks. An unstamped one
    /// (audio from a source that counts samples and says nothing) starts
    /// where the last one ended.
    fn start_of(&self, at: ClockTime) -> u64 {
        if at.is_some() {
            return ticks(at.nanos(), self.timescale);
        }
        self.open
            .map_or(0, |open| open.dts + u64::from(open.duration))
    }

    /// The decode time the complete samples span.
    fn span(&self) -> u64 {
        self.samples.iter().map(|s| u64::from(s.duration)).sum()
    }

    fn span_ns(&self) -> u64 {
        nanos(self.span(), self.timescale)
    }

    /// The bytes of the first `n` complete samples.
    fn bytes_of(&self, n: usize) -> usize {
        self.samples[..n].iter().map(|s| s.size as usize).sum()
    }
}

/// `ns` nanoseconds in `timescale` ticks, rounded.
fn ticks(ns: u64, timescale: u32) -> u64 {
    ((u128::from(ns) * u128::from(timescale) + 500_000_000) / 1_000_000_000) as u64
}

/// `ticks` in nanoseconds.
fn nanos(ticks: u64, timescale: u32) -> u64 {
    (u128::from(ticks) * 1_000_000_000 / u128::from(timescale.max(1))) as u64
}

/// Counters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct FMp4MuxStats {
    /// Fragments written.
    pub fragments: u64,
    /// Samples written into them.
    pub samples: u64,
    /// Bytes handed out: the init segment and every fragment.
    pub bytes: u64,
    /// Video access units dropped because the stream had not reached a
    /// keyframe yet.
    pub before_keyframe: u64,
}

/// The fragmented-MP4 writer: an init segment, then `moof` + `mdat`
/// fragments (#353).
///
/// One H.264 track and one AAC track at most, declared with
/// [`with_video`](Self::with_video) and [`with_audio`](Self::with_audio) and
/// numbered in that order. [`push`](Self::push) takes one access unit of a
/// track; [`pop`](Self::pop) gives what is finished — first the init
/// segment, flagged `HEADER`, then fragments, flagged `SYNC_POINT` when one
/// opens with a keyframe. [`finish`](Self::finish) at the end of the stream
/// closes the last fragment.
///
/// **A fragment ends** at a video keyframe, once it holds at least
/// [`with_fragment_duration`](Self::with_fragment_duration) of video (one
/// second by default); without video, as soon as the audio reaches that
/// duration. A sample's duration is the next sample's decode time minus its
/// own, so each track keeps its newest sample back until the next arrives,
/// and only the stream's last sample has its duration taken on trust.
///
/// **The init segment waits for every declared track** to say what it is:
/// the video at its first keyframe (what comes before one is dropped and
/// counted), the audio at its first ADTS frame, or at construction when
/// `with_audio` is given a configuration — raw AAC states nothing about
/// itself. A track that ends without having said, or stays silent while ten
/// seconds of the others go by, is left out, with a warning.
///
/// **A fragment the store has no room for is held**, whole, and written
/// before anything else at the next `push` or `pop`; `push` answers
/// `PoolExhausted` meanwhile and has taken nothing. The init segment and
/// the stream's last fragment cannot be offered again, so they ask
/// [`UnitStore::acquire_now`].
///
/// **An H.264 stream that states no decode times** (Matroska input) and
/// whose SPS says how deep it reorders is given them by
/// [`ReorderClock`] (#650). Its first frames decode before the first one is
/// shown, so its timeline is moved on by that lead-in, and the init segment
/// carries an edit list that takes it back off: each frame is presented at
/// its own time (#780).
///
/// A track's decode time only moves forward: a timeline that restarts is an
/// error. No HEVC, AV1 or Opus, one track of a kind, no `sidx`.
pub struct FMp4Writer<S: UnitStore> {
    tracks: Vec<Track>,
    fragment_duration: Duration,
    /// The init segment has been written.
    started: bool,
    /// A fragment that found no room: how many samples of each track it
    /// holds. Written before anything else, as it was cut.
    held: Option<[usize; MAX_TRACKS]>,
    /// The end of the stream has closed every track's last sample.
    closed: bool,
    sequence: u32,
    store: S,
    ready: VecDeque<S::Unit>,
    /// The `moof` being written, kept for its capacity.
    moof: Vec<u8>,
    stats: FMp4MuxStats,
}

impl<S: UnitStore> FMp4Writer<S> {
    /// A writer with no tracks yet, whose output goes to `store`.
    pub fn new(store: S) -> Self {
        Self {
            tracks: Vec::new(),
            fragment_duration: Duration::from_secs(1),
            started: false,
            held: None,
            closed: false,
            sequence: 0,
            store,
            ready: VecDeque::new(),
            moof: Vec::new(),
            stats: FMp4MuxStats::default(),
        }
    }

    /// The store, to size or inspect it.
    pub fn store_mut(&mut self) -> &mut S {
        &mut self.store
    }

    /// What each declared track carries, in track order.
    pub fn tracks(&self) -> impl Iterator<Item = FMp4TrackKind> + '_ {
        self.tracks.iter().map(|t| t.kind)
    }

    /// An H.264 track. Its parameter sets come from its
    /// first keyframe, its picture size from that buffer's
    /// `Metadata::coded_video_dims` — what every encoder and container
    /// demuxer in the tree stamps.
    pub fn with_video(self) -> Self {
        self.with_track(Kind::Video, None)
    }

    /// An AAC track.
    ///
    /// ADTS describes itself, so `None` is enough for it
    /// (`AacEncoder::adts()`, a transport stream's audio). Raw access units
    /// (`AacEncoder::new`, an MP4 or Matroska track) do not: give their
    /// configuration — a raw unit arriving with none is an error that says
    /// so.
    pub fn with_audio(self, config: Option<AdtsConfig>) -> Self {
        self.with_track(Kind::Audio, config.map(Setup::Aac))
    }

    fn with_track(mut self, kind: Kind, setup: Option<Setup>) -> Self {
        if self.tracks.iter().any(|t| t.kind == kind) || self.tracks.len() == MAX_TRACKS {
            tracing::warn!("fmp4mux: one {kind} track at most; this one is ignored");
            return self;
        }
        self.tracks.push(Track::new(kind, setup));
        self
    }

    /// How much video a fragment holds before the next keyframe ends it —
    /// or audio, with no video. One second by default.
    pub fn with_fragment_duration(mut self, duration: Duration) -> Self {
        self.fragment_duration = duration;
        self
    }

    /// Counters.
    pub fn stats(&self) -> &FMp4MuxStats {
        &self.stats
    }

    fn check_track(&self, track: usize) -> Result<()> {
        if track < self.tracks.len() {
            return Ok(());
        }
        Err(Error::Element(if self.tracks.is_empty() {
            "fmp4mux: no tracks declared (with_video / with_audio)".into()
        } else {
            format!("fmp4mux: no track {track} (an element's pad {track})")
        }))
    }

    /// Take one access unit of `track` — an H.264 access unit in Annex B,
    /// or AAC (ADTS frames, or a raw unit on a track given its
    /// configuration) — timed and flagged by `metadata`.
    ///
    /// Taken whole or not at all: on an error the track is as it was.
    pub fn push(&mut self, track: usize, unit: &[u8], metadata: &Metadata) -> Result<()> {
        self.check_track(track)?;
        let mark = self.tracks[track].mark();
        let taken = match self.tracks[track].kind {
            Kind::Video => self.take_video(track, unit, metadata),
            Kind::Audio => self.take_audio(track, unit, metadata),
        };
        if let Err(e) = taken {
            self.tracks[track].restore(mark);
            return Err(e);
        }
        self.advance()
    }

    /// The next finished piece: the init segment, then fragments.
    pub fn pop(&mut self) -> Option<S::Unit> {
        self.ready.pop_front()
    }

    /// `track` will send nothing more. A track that ends before saying what
    /// it is does not hold the init segment back.
    pub fn end_track(&mut self, track: usize) {
        if let Some(track) = self.tracks.get_mut(track) {
            track.ended = true;
        }
    }

    /// The end of the stream. Call it, then [`pop`](Self::pop), until `pop`
    /// answers `None`: the init segment if it had not gone out, a fragment
    /// that found no room, then the last one — which is written whatever
    /// the store says ([`UnitStore::acquire_now`]), because a fragment not
    /// written now never is.
    pub fn finish(&mut self) -> Result<()> {
        if !self.closed {
            self.closed = true;
            self.close()?;
        }
        if self.ready.is_empty() && self.started {
            if self.held.is_none() && self.tracks.iter().any(|t| !t.samples.is_empty()) {
                self.held = Some(self.cut_all());
            }
            self.write_held(true)?;
        }
        Ok(())
    }

    fn take_video(&mut self, t: usize, au: &[u8], meta: &Metadata) -> Result<()> {
        if let Some(format) = &meta.format
            && !matches!(format, MediaFormat::Video(VideoCodec::H264))
        {
            return Err(Error::Element(format!(
                "fmp4mux: the video track is H.264, not {format:?}"
            )));
        }
        let sync = meta.is_keyframe() || annexb::has_idr(au);
        let track = &mut self.tracks[t];
        if track.absent {
            return Ok(());
        }
        if track.setup.is_none() {
            if !sync {
                self.stats.before_keyframe += 1;
                return Ok(());
            }
            let (Some(sps), Some(pps)) = annexb::extract_param_sets(au) else {
                return Err(Error::Element(
                    "fmp4mux: the first H.264 keyframe carries no SPS and PPS, which the \
                     init segment needs"
                        .into(),
                ));
            };
            let Some((width, height)) = meta.coded_video_dims() else {
                return Err(Error::Element(
                    "fmp4mux: the H.264 stream does not state its picture size \
                     (Metadata::coded_video_dims)"
                        .into(),
                ));
            };
            let size = |n: u32| {
                u16::try_from(n).map_err(|_| {
                    Error::Element(format!("fmp4mux: a {width}x{height} picture is too large"))
                })
            };
            let reorder_depth = crate::codec::h264::sps_max_num_reorder_frames(&sps)
                .filter(|&depth| depth <= MAX_REORDER_DEPTH)
                .unwrap_or(0);
            track.setup = Some(Setup::H264 {
                sps,
                pps,
                width: size(width)?,
                height: size(height)?,
                reorder_depth,
            });
        }
        let Some(Setup::H264 {
            sps,
            pps,
            reorder_depth,
            ..
        }) = &track.setup
        else {
            unreachable!("a video track is set up as H.264");
        };
        let reorder_depth = *reorder_depth;

        let start = track.data.len();
        for nal in annexb::nal_units(au) {
            let known = match nal.nal_type() {
                7 => nal.data == sps.as_slice(),
                8 => nal.data == pps.as_slice(),
                _ => false,
            };
            if known {
                continue;
            }
            let len = u32::try_from(nal.data.len())
                .map_err(|_| Error::Element("fmp4mux: a NAL unit over 4 GiB".into()))?;
            track.data.extend_from_slice(&len.to_be_bytes());
            track.data.extend_from_slice(nal.data);
        }
        let size = u32::try_from(track.data.len() - start)
            .map_err(|_| Error::Element("fmp4mux: an H.264 access unit over 4 GiB".into()))?;

        let pts_ns = meta.pts;
        if pts_ns.is_none() {
            return Err(Error::Element(
                "fmp4mux: an H.264 access unit with no timestamp".into(),
            ));
        }
        let pts = ticks(pts_ns.nanos(), track.timescale);
        // A stream that states no decode times (Matroska input, #650) and
        // reorders as deep as its SPS says is given them as `Mp4Mux` gives
        // them: ffmpeg's rule (`ReorderClock`), from its first buffer to
        // its last, a decode time stated later ignored. The first `depth`
        // frames decode before the earliest of the first `depth + 1` is
        // shown — the first frame, unless the stream opens with frames
        // shown before it (an open GOP, #717) — so a stream that starts at
        // zero starts decoding before it, which `tfdt` cannot say. The
        // track's media timeline is moved on by the clock's lead-in, its
        // decode times and its composition times alike, so none is before
        // zero and no composition offset is negative, and the init
        // segment's edit list takes the lead-in back off (`Track::edit`):
        // each frame is presented at its own time, as `Mp4Mux` writes it
        // and ffmpeg reads it (#780). Moving the decode times alone, each
        // B-frame decoded after it was shown, a negative offset, which
        // ffmpeg presents a frame late. Any other stream that states none
        // decodes at its PTS.
        let derives = track.derived.is_some()
            || (meta.dts.is_none() && !track.states_dts && reorder_depth > 0);
        let (dts, dts_ns, offset) = if derives {
            let (mut clock, lead) = match track.derived {
                Some(derived) => derived,
                None => {
                    let frame = meta
                        .duration
                        .to_option()
                        .map(|d| ticks(d.nanos(), track.timescale))
                        .filter(|&d| d > 0)
                        .unwrap_or(u64::from(VIDEO_TIMESCALE / 30))
                        .min(u64::from(u32::MAX)) as i64;
                    // The SPS reader bounds the depth, but at the first
                    // keyframe: a depth that came another way would be
                    // refused here, not panic (#786).
                    let clock = ReorderClock::new(reorder_depth, frame).ok_or_else(|| {
                        Error::Element(format!(
                            "fmp4mux: the H.264 track cannot derive decode times at a reorder \
                             depth of {reorder_depth} (at most {MAX_REORDER_DEPTH}) and a frame \
                             of {frame} ticks"
                        ))
                    })?;
                    (clock, i64::from(reorder_depth) * frame)
                }
            };
            let pts_ticks = i64::try_from(pts).map_err(|_| {
                Error::Element(format!("fmp4mux: {pts_ns} is past what MP4 counts"))
            })?;
            let decode = clock.next(pts_ticks).ok_or_else(|| {
                Error::Element(format!(
                    "fmp4mux: the H.264 track states no decode times, and they cannot be \
                     derived: the frame at {pts_ns} is shown no later than the frame before it \
                     is decoded. The stream reorders deeper than its SPS says \
                     (max_num_reorder_frames={reorder_depth}), or shows a frame twice"
                ))
            })?;
            track.derived = Some((clock, lead));
            let Decode::At(decode) = decode else {
                // One of the first `depth`: when it decodes waits for the
                // frame after them (#717). Its bytes wait in `data`.
                track.lead[track.lead_len] = Lead {
                    pts: pts_ticks,
                    pts_ns,
                    size,
                    sync,
                    stated: meta.duration,
                };
                track.lead_len += 1;
                return Ok(());
            };
            // The frame after the lead-in: the frames held for it decode
            // now, the last of them a frame before it.
            track.release_lead(&clock, lead)?;
            // The clock's first decode time is the earliest of the first
            // `depth + 1` PTS less the lead-in, and they only grow: with it
            // added back, none is before that PTS. The offset is the PTS
            // less the clock's own decode time, which is never after it.
            let dts = u64::try_from(decode + lead).unwrap_or(0);
            let dts_ns = ClockTime::from_nanos(nanos(dts, track.timescale));
            (dts, dts_ns, pts_ticks - decode)
        } else {
            let dts_ns = meta.effective_dts();
            let dts = ticks(dts_ns.nanos(), track.timescale);
            (dts, dts_ns, pts as i64 - dts as i64)
        };
        track.states_dts |= meta.dts.is_some();
        let cts = i32::try_from(offset)
            .map_err(|_| Error::Element("fmp4mux: PTS and DTS too far apart".into()))?;
        track.push(
            Sample {
                dts,
                duration: 0,
                size,
                cts,
                sync,
                pts_ns,
                dts_ns,
            },
            meta.duration,
        )
    }

    fn take_audio(&mut self, t: usize, data: &[u8], meta: &Metadata) -> Result<()> {
        if let Some(format) = &meta.format
            && !matches!(format, MediaFormat::Audio(AudioCodec::Aac))
        {
            return Err(Error::Element(format!(
                "fmp4mux: the audio track is AAC, not {format:?}"
            )));
        }
        let track = &mut self.tracks[t];
        if track.absent {
            return Ok(());
        }
        let stamped = meta.effective_dts();

        if adts::is_whole_frames(data) {
            // One buffer may hold several frames: each is a sample, a frame
            // length after the one before, counted from where the buffer
            // starts — read once, before its first frame is pushed.
            let mut base = None;
            let mut offset = 0u64;
            for frame in adts::frames(data) {
                let config = frame.header.config;
                match &track.setup {
                    None => {
                        track.timescale = config.sample_rate();
                        track.setup = Some(Setup::Aac(config));
                    }
                    Some(Setup::Aac(known)) if *known == config => {}
                    Some(_) => {
                        return Err(Error::Element(format!(
                            "fmp4mux: the AAC configuration changed mid-stream \
                             ({config:?}); a fragmented MP4 track has one"
                        )));
                    }
                }
                let payload = frame.payload();
                track.data.extend_from_slice(payload);
                let base = *base.get_or_insert_with(|| track.start_of(stamped));
                let dts = base + offset;
                let at = ClockTime::from_nanos(nanos(dts, track.timescale));
                let samples = u64::from(frame.header.samples());
                track.push(
                    Sample {
                        dts,
                        duration: 0,
                        size: payload.len() as u32,
                        cts: 0,
                        sync: true,
                        pts_ns: at,
                        dts_ns: at,
                    },
                    // A frame says how long it is: the stream's last one
                    // need not be guessed.
                    ClockTime::from_nanos(nanos(samples, track.timescale)),
                )?;
                offset += samples;
            }
            return Ok(());
        }

        if track.setup.is_none() {
            return Err(Error::Element(
                "fmp4mux: raw AAC with no configuration — declare it \
                 (with_audio(Some(config))) or feed ADTS frames (an encoder's adts() form)"
                    .into(),
            ));
        }
        let size = u32::try_from(data.len())
            .map_err(|_| Error::Element("fmp4mux: an AAC access unit over 4 GiB".into()))?;
        track.data.extend_from_slice(data);
        let dts = track.start_of(stamped);
        let at = ClockTime::from_nanos(nanos(dts, track.timescale));
        track.push(
            Sample {
                dts,
                duration: 0,
                size,
                cts: 0,
                sync: true,
                pts_ns: at,
                dts_ns: at,
            },
            meta.duration,
        )
    }

    /// Write the init segment when every track has said what it is, and a
    /// fragment when one is due.
    fn advance(&mut self) -> Result<()> {
        if !self.started && !self.try_start()? {
            return Ok(());
        }
        if self.held.is_some() {
            self.write_held(false)?;
            if self.held.is_some() {
                return Ok(());
            }
        }
        if let Some(cut) = self.due() {
            self.held = Some(cut);
            self.write_held(false)?;
        }
        Ok(())
    }

    /// The video track, unless there is none (or it was left out).
    fn primary(&self) -> Option<usize> {
        let present = |t: &&Track| !t.absent && t.setup.is_some();
        self.tracks
            .iter()
            .position(|t| t.kind == Kind::Video && present(&t))
            .or_else(|| self.tracks.iter().position(|t| present(&t)))
    }

    /// Where a fragment ends now, if it does: every complete sample of every
    /// track.
    fn due(&self) -> Option<[usize; MAX_TRACKS]> {
        let primary = &self.tracks[self.primary()?];
        let full = primary.span_ns() >= self.fragment_duration.as_nanos() as u64
            && !primary.samples.is_empty();
        let at_boundary = match primary.kind {
            // The keyframe that ends this fragment opens the next.
            Kind::Video => primary.open.is_some_and(|s| s.sync),
            Kind::Audio => true,
        };
        (full && at_boundary).then(|| self.cut_all())
    }

    fn cut_all(&self) -> [usize; MAX_TRACKS] {
        let mut cut = [0; MAX_TRACKS];
        for (n, track) in cut.iter_mut().zip(&self.tracks) {
            *n = track.samples.len();
        }
        cut
    }

    /// Write the init segment if every track is known. A track that ended
    /// without saying, or stayed silent too long, is left out.
    fn try_start(&mut self) -> Result<bool> {
        let waited = self
            .tracks
            .iter()
            .filter(|t| t.setup.is_some())
            .map(Track::span_ns)
            .max()
            .unwrap_or(0);
        let waited_too_long = waited >= SILENT_TRACK.as_nanos() as u64;
        for track in &mut self.tracks {
            if track.setup.is_none() && !track.absent && (track.ended || waited_too_long) {
                tracing::warn!(
                    "fmp4mux: the {} track said nothing {} — the stream goes on without \
                     it, and drops what it sends later",
                    track.kind,
                    if track.ended {
                        "before it ended"
                    } else {
                        "in ten seconds of the stream"
                    }
                );
                track.absent = true;
                track.data.clear();
            }
        }
        if self.tracks.iter().any(|t| t.setup.is_none() && !t.absent)
            || self.tracks.iter().all(|t| t.absent)
        {
            return Ok(false);
        }
        let init = self.init_segment()?;
        let mut metadata = Metadata::default();
        metadata.flags = metadata.flags.insert(BufferFlags::HEADER);
        // Small, and once: written whatever the store says, sooner than hold
        // the stream back.
        let unit =
            write_run(&mut self.store, &[&init], metadata, true)?.ok_or(Error::PoolExhausted)?;
        self.stats.bytes += init.len() as u64;
        self.ready.push_back(unit);
        self.started = true;
        Ok(true)
    }

    /// `ftyp` + `moov`, with an `mvex` that says the samples are in
    /// fragments. The `moov` is the `mp4` crate's — the sample entries
    /// (`avcC`, `esds`) are written exactly as `Mp4Mux` writes them — from a
    /// file with no samples, whose tables are therefore already empty.
    ///
    /// A track whose decode times are derived gets an edit list, spliced in
    /// as `Mp4Mux` splices its own (`with_edit_lists`): one edit, from the
    /// lead-in on, of no stated duration — the fragments' length is not
    /// known yet. Whether a track derives, and its lead-in, are settled by
    /// its first sample, which is also what sets it up, so they are known
    /// here: this runs once every track is set up or left out.
    fn init_segment(&mut self) -> Result<Vec<u8>> {
        let crate_error = |e: mp4::Error| Error::Element(format!("fmp4mux: init segment: {e}"));
        let brand = |s: &str| s.parse::<mp4::FourCC>().expect("a four-letter brand");
        let config = mp4::Mp4Config {
            major_brand: brand("iso6"),
            minor_version: 0,
            compatible_brands: ["iso6", "isom", "mp41", "avc1"].map(brand).to_vec(),
            timescale: 1000,
        };
        let mut writer =
            mp4::Mp4Writer::write_start(Cursor::new(Vec::new()), &config).map_err(crate_error)?;

        let mut id = 0;
        for track in self.tracks.iter_mut().filter(|t| !t.absent) {
            let media = match track.setup.as_ref().expect("present tracks are set up") {
                Setup::H264 {
                    sps,
                    pps,
                    width,
                    height,
                    ..
                } => mp4::MediaConfig::AvcConfig(mp4::AvcConfig {
                    width: *width,
                    height: *height,
                    seq_param_set: sps.clone(),
                    pic_param_set: pps.clone(),
                }),
                Setup::Aac(aac) => mp4::MediaConfig::AacConfig(mp4::AacConfig {
                    bitrate: 0,
                    profile: mp4::AudioObjectType::try_from(aac.object_type)
                        .map_err(crate_error)?,
                    freq_index: mp4::SampleFreqIndex::try_from(aac.frequency_index)
                        .map_err(crate_error)?,
                    chan_conf: mp4::ChannelConfig::try_from(aac.channel_configuration)
                        .map_err(crate_error)?,
                }),
            };
            let mut track_config = mp4::TrackConfig::from(media);
            track_config.timescale = track.timescale;
            writer.add_track(&track_config).map_err(crate_error)?;
            id += 1;
            track.id = id;
        }
        writer.write_end().map_err(crate_error)?;
        let file = writer.into_writer().into_inner();

        let mut out = Vec::with_capacity(file.len() + 64);
        let mut moov = None;
        let mut at = 0;
        while at < file.len() {
            let (kind, len) = box_at(&file[at..])
                .ok_or_else(|| Error::Element("fmp4mux: the mp4 writer's output".into()))?;
            match &kind {
                b"ftyp" => out.extend_from_slice(&file[at..at + len]),
                b"moov" => moov = Some(at..at + len),
                _ => {}
            }
            at += len;
        }
        let moov = moov.ok_or_else(|| Error::Element("fmp4mux: no moov written".into()))?;
        let mut edits = [None; MAX_TRACKS];
        for (edit, track) in edits
            .iter_mut()
            .zip(self.tracks.iter().filter(|t| !t.absent))
        {
            *edit = track.edit();
        }
        let moov_at = out.len();
        if edits.iter().any(Option::is_some) {
            // Without it every frame of the track would be presented a
            // lead-in late, by every reader.
            let edited = with_edit_lists(&file[moov], &edits).ok_or_else(|| {
                Error::Element(
                    "fmp4mux: init segment: the mp4 writer's moov took no edit list".into(),
                )
            })?;
            out.extend_from_slice(&edited);
        } else {
            out.extend_from_slice(&file[moov]);
        }

        let mvex = open_box(&mut out, b"mvex");
        for track in self.tracks.iter().filter(|t| !t.absent) {
            let trex = open_full_box(&mut out, b"trex", 0, 0);
            out.extend_from_slice(&track.id.to_be_bytes());
            out.extend_from_slice(&1u32.to_be_bytes()); // sample description
            out.extend_from_slice(&[0; 12]); // duration, size, flags: per sample
            close_box(&mut out, trex);
        }
        close_box(&mut out, mvex);
        close_box(&mut out, moov_at);
        Ok(out)
    }

    /// Write the fragment `held` describes. Left held if the store has no
    /// room for it — unless `spare`, at the end of the stream, where a
    /// fragment that is not written now never is.
    fn write_held(&mut self, spare: bool) -> Result<()> {
        let Some(cut) = self.held else {
            return Ok(());
        };
        if cut.iter().all(|&n| n == 0) {
            self.held = None;
            return Ok(());
        }
        self.write_moof(self.sequence + 1, &cut)?;
        let metadata = self.fragment_metadata(&cut);

        let payload: usize = self
            .tracks
            .iter()
            .zip(cut)
            .map(|(t, n)| t.bytes_of(n))
            .sum();
        let mdat_len = u32::try_from(8 + payload)
            .map_err(|_| Error::Element("fmp4mux: a fragment over 4 GiB".into()))?;
        let mut mdat = [0u8; 8];
        mdat[..4].copy_from_slice(&mdat_len.to_be_bytes());
        mdat[4..].copy_from_slice(b"mdat");

        let mut pieces: [&[u8]; 2 + MAX_TRACKS] = [&[]; 2 + MAX_TRACKS];
        pieces[0] = &self.moof;
        pieces[1] = &mdat;
        for (piece, (track, n)) in pieces[2..].iter_mut().zip(self.tracks.iter().zip(cut)) {
            *piece = &track.data[..track.bytes_of(n)];
        }
        let total: usize = pieces.iter().map(|p| p.len()).sum();
        // No room: kept as cut, written first next time.
        let Some(unit) = write_run(&mut self.store, &pieces, metadata, spare)? else {
            return Ok(());
        };
        self.stats.bytes += total as u64;
        self.ready.push_back(unit);

        self.sequence += 1;
        for (track, n) in self.tracks.iter_mut().zip(cut) {
            let bytes = track.bytes_of(n);
            track.samples.drain(..n);
            track.data.drain(..bytes);
            self.stats.samples += n as u64;
        }
        self.held = None;
        self.stats.fragments += 1;
        Ok(())
    }

    /// A fragment's buffer says when its first sample plays, how long it
    /// lasts, and whether a decoder can start there — by the video track if
    /// it has one, else by whatever it holds.
    fn fragment_metadata(&self, cut: &[usize; MAX_TRACKS]) -> Metadata {
        let mut metadata = Metadata::from_sequence(u64::from(self.sequence + 1));
        let lead = self
            .primary()
            .filter(|&p| cut[p] > 0)
            .or_else(|| cut.iter().position(|&n| n > 0));
        let Some(lead) = lead else {
            return metadata;
        };
        let track = &self.tracks[lead];
        let samples = &track.samples[..cut[lead]];
        let first = samples[0];
        metadata.pts = samples
            .iter()
            .map(|s| s.pts_ns)
            .min()
            .unwrap_or(first.pts_ns);
        metadata.dts = first.dts_ns;
        let span: u64 = samples.iter().map(|s| u64::from(s.duration)).sum();
        metadata.duration = ClockTime::from_nanos(nanos(span, track.timescale));
        if first.sync {
            metadata.flags = metadata.flags.insert(BufferFlags::SYNC_POINT);
        }
        metadata
    }

    /// `moof` number `sequence` for the first `cut[t]` samples of each
    /// track, into `self.moof`, its data offsets counted from its own start.
    fn write_moof(&mut self, sequence: u32, cut: &[usize; MAX_TRACKS]) -> Result<()> {
        let m = &mut self.moof;
        m.clear();
        let moof = open_box(m, b"moof");
        let mfhd = open_full_box(m, b"mfhd", 0, 0);
        m.extend_from_slice(&sequence.to_be_bytes());
        close_box(m, mfhd);

        let mut offsets = [(0usize, 0usize); MAX_TRACKS];
        let mut before = 0;
        for (i, (track, &n)) in self.tracks.iter().zip(cut).enumerate() {
            if n == 0 {
                continue;
            }
            let samples = &track.samples[..n];
            let traf = open_box(m, b"traf");
            // default-base-is-moof: offsets count from this fragment's moof.
            let tfhd = open_full_box(m, b"tfhd", 0, 0x02_0000);
            m.extend_from_slice(&track.id.to_be_bytes());
            close_box(m, tfhd);
            let tfdt = open_full_box(m, b"tfdt", 1, 0);
            m.extend_from_slice(&samples[0].dts.to_be_bytes());
            close_box(m, tfdt);

            let reordered = samples.iter().any(|s| s.cts != 0);
            let flags = 0x001 | 0x100 | 0x200 | 0x400 | if reordered { 0x800 } else { 0 };
            // Version 1 when a composition offset is negative: version 0
            // reads them unsigned. Only a stream that states a decode time
            // past its presentation time has one (#780: a derived track's
            // are all positive, behind its edit list).
            let negative = samples.iter().any(|s| s.cts < 0);
            let trun = open_full_box(m, b"trun", u8::from(negative), flags);
            m.extend_from_slice(&(n as u32).to_be_bytes());
            offsets[i] = (m.len(), before);
            m.extend_from_slice(&0u32.to_be_bytes());
            for s in samples {
                m.extend_from_slice(&s.duration.to_be_bytes());
                m.extend_from_slice(&s.size.to_be_bytes());
                m.extend_from_slice(&(if s.sync { SYNC } else { NON_SYNC }).to_be_bytes());
                if reordered {
                    m.extend_from_slice(&s.cts.to_be_bytes());
                }
            }
            close_box(m, trun);
            close_box(m, traf);
            before += track.bytes_of(n);
        }
        close_box(m, moof);

        // A track's samples start after the moof, the mdat header, and the
        // tracks written before it.
        let base = m.len() + 8;
        for (i, &n) in cut.iter().enumerate() {
            if n == 0 {
                continue;
            }
            let (slot, before) = offsets[i];
            let offset = i32::try_from(base + before)
                .map_err(|_| Error::Element("fmp4mux: a fragment over 2 GiB".into()))?;
            m[slot..slot + 4].copy_from_slice(&offset.to_be_bytes());
        }
        Ok(())
    }

    /// The end of every track: its open sample is its last, with its
    /// duration taken on trust, and the init segment goes out with what is
    /// known.
    fn close(&mut self) -> Result<()> {
        for track in &mut self.tracks {
            track.ended = true;
            // A stream that ended within its reorder depth: its lead-in is
            // decoded before the earliest frame it has.
            if let Some((clock, lead)) = track.derived {
                track.release_lead(&clock, lead)?;
            }
            if let Some(open) = track.open.take() {
                track.samples.push(open);
            }
        }
        if !self.started && !self.try_start()? && self.tracks.iter().any(|t| !t.data.is_empty()) {
            tracing::warn!("fmp4mux: the stream ended before any track said what it is");
        }
        Ok(())
    }
}

/// `pieces`, end to end, as one unit of `store`. `None` when the store has
/// no room now — unless `now`, which takes room whatever it costs.
fn write_run<S: UnitStore>(
    store: &mut S,
    pieces: &[&[u8]],
    metadata: Metadata,
    now: bool,
) -> Result<Option<S::Unit>> {
    let total = pieces.iter().map(|p| p.len()).sum();
    let mut slot = if now {
        store.acquire_now(total)?
    } else {
        match store.acquire(total)? {
            Some(slot) => slot,
            None => return Ok(None),
        }
    };
    fill(S::bytes(&mut slot), pieces);
    let run = store.seal(slot, total);
    Ok(Some(store.unit(&run, 0, total, metadata)))
}

fn fill(out: &mut [u8], pieces: &[&[u8]]) {
    let mut at = 0;
    for piece in pieces {
        out[at..at + piece.len()].copy_from_slice(piece);
        at += piece.len();
    }
}

/// The type and length of the box at the start of `data`.
fn box_at(data: &[u8]) -> Option<([u8; 4], usize)> {
    let size = u32::from_be_bytes(data.get(..4)?.try_into().ok()?) as usize;
    let kind: [u8; 4] = data.get(4..8)?.try_into().ok()?;
    let len = match size {
        0 => data.len(),
        1 => usize::try_from(u64::from_be_bytes(data.get(8..16)?.try_into().ok()?)).ok()?,
        n => n,
    };
    (len >= 8 && len <= data.len()).then_some((kind, len))
}

/// Start a box: its size is filled in by [`close_box`].
fn open_box(out: &mut Vec<u8>, kind: &[u8; 4]) -> usize {
    let at = out.len();
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(kind);
    at
}

fn open_full_box(out: &mut Vec<u8>, kind: &[u8; 4], version: u8, flags: u32) -> usize {
    let at = open_box(out, kind);
    out.extend_from_slice(&((u32::from(version) << 24) | (flags & 0x00FF_FFFF)).to_be_bytes());
    at
}

fn close_box(out: &mut [u8], at: usize) {
    let len = (out.len() - at) as u32;
    out[at..at + 4].copy_from_slice(&len.to_be_bytes());
}

impl<S: UnitStore> std::fmt::Debug for FMp4Writer<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FMp4Writer")
            .field("tracks", &self.tracks.len())
            .field("started", &self.started)
            .field("stats", &self.stats)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fmp4::FMp4Parser;
    use crate::output::{UnitStore, VecStore};

    /// The writer needs no engine: raw AAC in, an init segment and
    /// fragments out of a heap store, and the parser of this crate reads
    /// every frame back with its bytes and its time.
    #[test]
    fn what_the_writer_writes_the_parser_reads() {
        let config = AdtsConfig::lc(48_000, 2).unwrap();
        let frame_ns = 1_000_000_000u64 * 1024 / 48_000;
        let mut writer = FMp4Writer::new(VecStore)
            .with_audio(Some(config))
            .with_fragment_duration(Duration::from_millis(100));
        assert_eq!(writer.tracks().collect::<Vec<_>>(), [FMp4TrackKind::Audio]);

        let frames: Vec<Vec<u8>> = (0..20u8).map(|n| vec![n; 40 + usize::from(n)]).collect();
        let mut stream = Vec::new();
        let mut pieces = 0;
        for (n, frame) in frames.iter().enumerate() {
            let mut metadata = Metadata::default();
            metadata.pts = ClockTime::from_nanos(n as u64 * frame_ns);
            writer.push(0, frame, &metadata).unwrap();
            while let Some(unit) = writer.pop() {
                if pieces == 0 {
                    assert!(unit.metadata().flags.contains(BufferFlags::HEADER));
                }
                pieces += 1;
                stream.extend_from_slice(unit.as_bytes());
            }
        }
        loop {
            writer.finish().unwrap();
            let Some(unit) = writer.pop() else { break };
            pieces += 1;
            stream.extend_from_slice(unit.as_bytes());
        }
        assert!(
            pieces > 3,
            "an init segment and several fragments: {pieces}"
        );
        assert_eq!(writer.stats().samples, 20);
        assert_eq!(writer.stats().bytes, stream.len() as u64);

        let mut parser = FMp4Parser::<VecStore>::new();
        let read = parser.push_all(&stream).unwrap();
        assert_eq!(read.len(), frames.len());
        for (n, ((_, unit), frame)) in read.iter().zip(&frames).enumerate() {
            assert_eq!(unit.as_bytes(), &frame[..], "frame {n}");
            let want = n as u64 * frame_ns;
            assert!(
                unit.metadata().pts.nanos().abs_diff(want) < 30_000,
                "frame {n} at {:?}",
                unit.metadata().pts
            );
        }
    }

    /// ffmpeg/libx264's SPS for 1920x1080 with two B-frames and a pyramid:
    /// `max_num_reorder_frames` is 2.
    const X264_SPS: [u8; 27] = [
        0x67, 0x64, 0x00, 0x28, 0xac, 0xd9, 0x40, 0x78, 0x02, 0x27, 0xe5, 0xc0, 0x44, 0x00, 0x00,
        0x03, 0x00, 0x04, 0x00, 0x00, 0x03, 0x00, 0xc8, 0x3c, 0x60, 0xc6, 0x58,
    ];

    /// Access unit `n` in Annex B, shown at `shown_ms` and stating no
    /// decode time, as Matroska gives it: a keyframe opens with the SPS
    /// above. Its last byte says which unit it is.
    fn access_unit(n: u8, key: bool, shown_ms: u64) -> (Vec<u8>, Metadata) {
        access_unit_with(&X264_SPS, n, key, shown_ms)
    }

    /// [`access_unit`], a keyframe opening with `sps`.
    fn access_unit_with(sps: &[u8], n: u8, key: bool, shown_ms: u64) -> (Vec<u8>, Metadata) {
        let mut au = Vec::new();
        if key {
            au.extend_from_slice(&[0, 0, 0, 1]);
            au.extend_from_slice(sps);
            au.extend_from_slice(&[0, 0, 0, 1, 0x68, 0xce, 0, 0, 0, 1, 0x65]);
        } else {
            au.extend_from_slice(&[0, 0, 0, 1, 0x41]);
        }
        au.extend_from_slice(&[0x80 | n; 8]);
        let mut meta = Metadata::from_pts(ClockTime::from_millis(shown_ms));
        meta.duration = ClockTime::from_millis(40);
        meta.set_coded_video_dims(VideoCodec::H264, 1920, 1080);
        if key {
            meta = meta.keyframe();
        }
        (au, meta)
    }

    /// The bodies of the boxes at `path`, from the top of `data`.
    fn boxes<'a>(data: &'a [u8], path: &[&[u8; 4]]) -> Vec<&'a [u8]> {
        let Some((first, rest)) = path.split_first() else {
            return vec![data];
        };
        let mut found = Vec::new();
        let mut at = 0;
        while let Some((kind, len)) = box_at(&data[at..]) {
            if &kind == *first {
                found.extend(boxes(&data[at + 8..at + len], rest));
            }
            at += len;
        }
        found
    }

    fn be32(b: &[u8]) -> u32 {
        u32::from_be_bytes(b[..4].try_into().unwrap())
    }

    /// Each track's edit list, as `(segment_duration, media_time)`.
    fn edit_lists(stream: &[u8]) -> Vec<Vec<(u64, i64)>> {
        boxes(stream, &[b"moov", b"trak", b"edts", b"elst"])
            .into_iter()
            .map(|elst| {
                let long = elst[0] == 1;
                let entry = if long { 20 } else { 12 };
                (0..be32(&elst[4..]) as usize)
                    .map(|i| {
                        let e = &elst[8 + i * entry..];
                        if long {
                            let field = |at: usize| e[at..at + 8].try_into().unwrap();
                            (u64::from_be_bytes(field(0)), i64::from_be_bytes(field(8)))
                        } else {
                            (u64::from(be32(e)), i64::from(be32(&e[4..]) as i32))
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// Every `trun`'s version, and each sample's decode time and composition
    /// offset as the fragments write them: its `tfdt` plus the durations
    /// before it, and its offset (0 when the `trun` carries none).
    fn written_times(stream: &[u8]) -> (Vec<u8>, Vec<(u64, i64)>) {
        let (mut versions, mut times) = (Vec::new(), Vec::new());
        for traf in boxes(stream, &[b"moof", b"traf"]) {
            let tfdt = boxes(traf, &[b"tfdt"])[0];
            let mut dts = u64::from_be_bytes(tfdt[4..12].try_into().unwrap());
            for trun in boxes(traf, &[b"trun"]) {
                versions.push(trun[0]);
                let flags = be32(trun) & 0x00FF_FFFF;
                let mut at = 8 + if flags & 0x001 != 0 { 4 } else { 0 };
                at += if flags & 0x004 != 0 { 4 } else { 0 };
                for _ in 0..be32(&trun[4..]) {
                    let mut field = |bit: u32| {
                        (flags & bit != 0).then(|| {
                            at += 4;
                            be32(&trun[at - 4..])
                        })
                    };
                    let duration = field(0x100).unwrap();
                    field(0x200);
                    field(0x400);
                    let cts = field(0x800).map_or(0, |cts| match trun[0] {
                        0 => i64::from(cts),
                        _ => i64::from(cts as i32),
                    });
                    times.push((dts, cts));
                    dts += u64::from(duration);
                }
            }
        }
        (versions, times)
    }

    /// Everything `writer` writes for `frames`, pushed on track 0, and the
    /// end of the stream.
    fn write_all(
        mut writer: FMp4Writer<VecStore>,
        frames: impl IntoIterator<Item = (Vec<u8>, Metadata)>,
    ) -> Vec<u8> {
        let mut stream = Vec::new();
        for (au, meta) in frames {
            writer.push(0, &au, &meta).unwrap();
            while let Some(unit) = writer.pop() {
                stream.extend_from_slice(unit.as_bytes());
            }
        }
        loop {
            writer.finish().unwrap();
            let Some(unit) = writer.pop() else { break };
            stream.extend_from_slice(unit.as_bytes());
        }
        stream
    }

    /// A stream that states no decode times is given them, and reorders
    /// (#780): its decode times are moved on by the lead-in so that none is
    /// before zero, its composition times with them, and the init
    /// segment's edit list takes the lead-in back off — positive offsets
    /// and an edit list, as `Mp4Mux` writes, ffmpeg presenting the first
    /// frame at its own time. It wrote each B-frame a negative offset and
    /// no edit list, which ffmpeg presents a frame late.
    #[test]
    fn a_derived_track_is_shifted_by_an_edit_list_not_by_negative_offsets() {
        // x264's closed GOP with a pyramid, two deep, 40 ms a frame: where
        // each is shown, in frames, in decode order, and a second GOP.
        let shown = [0u64, 4, 2, 1, 3, 8, 6, 5, 7, 9, 10, 11];
        let frames = shown
            .iter()
            .enumerate()
            .map(|(n, &shown)| access_unit(n as u8, n == 0 || n == 9, shown * 40));
        let stream = write_all(
            FMp4Writer::new(VecStore)
                .with_video()
                .with_fragment_duration(Duration::from_millis(1)),
            frames,
        );

        // The lead-in, two frames of 3600 ticks.
        assert_eq!(edit_lists(&stream), [[(0, 7200)]], "one edit, to the end");
        // ffmpeg's decode times, in frames: the lead-in a frame apart before
        // the first frame shown. The fragments carry them moved on by it,
        // and each offset from the time it was moved from.
        let decode = [-2i64, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        let (versions, times) = written_times(&stream);
        assert_eq!(versions, [0, 0], "nothing is negative: version 0");
        let want: Vec<(u64, i64)> = decode
            .iter()
            .zip(&shown)
            .map(|(&d, &s)| (((d + 2) * 3600) as u64, (s as i64 - d) * 3600))
            .collect();
        assert_eq!(times, want);
        // ffmpeg's start: the earliest composition time less the edit.
        let earliest = times.iter().map(|&(d, c)| d as i64 + c).min();
        assert_eq!(earliest.map(|t| t - 7200), Some(0), "the first frame's PTS");

        let read = FMp4Parser::<VecStore>::new().push_all(&stream).unwrap();
        assert_eq!(read.len(), shown.len());
        for (n, ((_, unit), (&shown, &decode))) in
            read.iter().zip(shown.iter().zip(&decode)).enumerate()
        {
            let meta = unit.metadata();
            assert_eq!(meta.pts, ClockTime::from_millis(shown * 40), "frame {n}");
            // The lead-in decodes before zero, which a ClockTime cannot say.
            let decode = ClockTime::from_millis(decode.max(0) as u64 * 40);
            assert_eq!(meta.dts, decode, "frame {n}");
        }
    }

    /// A track with nothing to shift has no edit list: one that states its
    /// decode times (a transport stream's B-frames, offsets that are
    /// positive already), and one whose SPS states no reorder depth, which
    /// decodes each frame when it is shown.
    #[test]
    fn a_track_with_nothing_to_shift_has_no_edit_list() {
        let shown = [0u64, 3, 1, 2, 4];
        // Decoded a frame apart from zero, and shown at its place in
        // `shown`, two frames on.
        let stated = shown.iter().enumerate().map(|(n, &shown)| {
            let (au, mut meta) = access_unit(n as u8, n == 0, 80 + shown * 40);
            meta.dts = ClockTime::from_millis(n as u64 * 40);
            (au, meta)
        });
        let stream = write_all(FMp4Writer::new(VecStore).with_video(), stated);
        assert!(edit_lists(&stream).is_empty());
        let (versions, times) = written_times(&stream);
        assert_eq!(versions, [0]);
        let offsets: Vec<i64> = times.iter().map(|&(_, cts)| cts / 3600).collect();
        assert_eq!(offsets, [2, 4, 1, 1, 2]);

        // An SPS cut short of its VUI: no reorder depth.
        let sps = [0x67, 0x42, 0x00, 0x1e, 0xab];
        let in_order = (0..5u8).map(|n| access_unit_with(&sps, n, n == 0, u64::from(n) * 40));
        let stream = write_all(FMp4Writer::new(VecStore).with_video(), in_order);
        assert!(edit_lists(&stream).is_empty());
        let (versions, times) = written_times(&stream);
        assert_eq!(versions, [0]);
        assert!(times.iter().all(|&(_, cts)| cts == 0), "{times:?}");
    }

    /// A stated decode time past its presentation time is a negative
    /// composition offset, which only a version 1 `trun` carries: version 0
    /// reads it unsigned, some four billion ticks on. A fragment's `trun` is
    /// version 1 when one of its offsets is negative, and only then (#780),
    /// and the stream, stating its decode times, has no edit list.
    #[test]
    fn a_negative_offset_is_written_signed_in_a_version_1_trun() {
        // A GOP each frame of which but the first is decoded a frame after
        // it is shown, then one decoded as it is shown.
        let frames = (0..6u8).map(|n| {
            let shown = u64::from(n) * 40 + if n >= 4 { 40 } else { 0 };
            let (au, mut meta) = access_unit(n, n == 0 || n == 4, shown);
            let late = if (1..4).contains(&n) { 40 } else { 0 };
            meta.dts = ClockTime::from_millis(shown + late);
            (au, meta)
        });
        let stream = write_all(
            FMp4Writer::new(VecStore)
                .with_video()
                .with_fragment_duration(Duration::from_millis(1)),
            frames,
        );
        assert!(edit_lists(&stream).is_empty());
        let (versions, times) = written_times(&stream);
        assert_eq!(versions, [1, 0], "signed only where one is negative");
        let offsets: Vec<i64> = times.iter().map(|&(_, cts)| cts / 3600).collect();
        assert_eq!(offsets, [0, -1, -1, -1, 0, 0]);

        let read = FMp4Parser::<VecStore>::new().push_all(&stream).unwrap();
        let shown: Vec<ClockTime> = read.iter().map(|(_, u)| u.metadata().pts).collect();
        let want = [0, 40, 80, 120, 200, 240].map(ClockTime::from_millis);
        assert_eq!(shown, want);
    }

    /// An open GOP that states no decode times (#717): the stream starts at
    /// a keyframe shown after the frames decoded behind it. The lead-in
    /// goes before the earliest of the first three frames shown, as
    /// `Mp4Mux` puts it, so the decode times rise a frame apart to that
    /// frame's time and every frame comes back at its own; a fragment cut
    /// at the next keyframe holds each frame's own bytes. The lead-in hung
    /// off the first frame's time, and the second frame was refused.
    #[test]
    fn an_open_gop_that_states_no_decode_times_is_given_them() {
        let mut writer = FMp4Writer::new(VecStore)
            .with_video()
            .with_fragment_duration(Duration::from_millis(1));
        // I B b b P B b b with a pyramid, then a keyframe and three
        // P-frames: where each is shown, in frames of 40 ms.
        let shown = [4u64, 2, 1, 3, 8, 6, 5, 7, 9, 10, 11, 12];
        let mut stream = Vec::new();
        for (n, &shown) in shown.iter().enumerate() {
            let (au, meta) = access_unit(n as u8, n % 8 == 0, shown * 40);
            writer.push(0, &au, &meta).unwrap();
            while let Some(unit) = writer.pop() {
                stream.extend_from_slice(unit.as_bytes());
            }
        }
        loop {
            writer.finish().unwrap();
            let Some(unit) = writer.pop() else { break };
            stream.extend_from_slice(unit.as_bytes());
        }
        assert_eq!(
            writer.stats().fragments,
            2,
            "at the second keyframe, and the end"
        );

        let read = FMp4Parser::<VecStore>::new().push_all(&stream).unwrap();
        assert_eq!(read.len(), shown.len());
        for (n, ((_, unit), &shown)) in read.iter().zip(&shown).enumerate() {
            let meta = unit.metadata();
            assert_eq!(unit.as_bytes().last(), Some(&(0x80 | n as u8)), "frame {n}");
            assert_eq!(meta.pts, ClockTime::from_millis(shown * 40), "frame {n}");
            // A frame apart, the lead-in two before the earliest frame
            // shown (40 ms): the first before zero, which a ClockTime
            // cannot say (#780: the edit list takes the lead-in off).
            assert_eq!(
                meta.dts,
                ClockTime::from_millis((n as u64 * 40).saturating_sub(40)),
                "frame {n}"
            );
        }
    }

    /// A fragment cut while the lead-in is held takes none of its bytes
    /// (#717, review 1122): the frames held are no sample yet, so a cut,
    /// which takes the bytes of the samples it ends, leaves them where they
    /// are. Here the frame that fills the reorder window is itself a
    /// keyframe and a fragment is due at every keyframe, so a cut comes the
    /// moment the lead-in is let go, and every frame comes back with its
    /// own bytes and times.
    #[test]
    fn a_cut_when_the_lead_in_is_let_go_keeps_each_frame_its_bytes() {
        let mut writer = FMp4Writer::new(VecStore)
            .with_video()
            .with_fragment_duration(Duration::from_millis(1));
        // Reorder depth 2: frames 0 and 1 wait for frame 2, a keyframe.
        // Where each is shown, in frames of 40 ms, and which are keyframes.
        let frames = [
            (2u64, true),
            (1, false),
            (3, true),
            (4, false),
            (5, true),
            (6, false),
        ];
        let mut stream = Vec::new();
        let mut cuts = Vec::new();
        for (n, &(shown, key)) in frames.iter().enumerate() {
            let (au, meta) = access_unit(n as u8, key, shown * 40);
            writer.push(0, &au, &meta).unwrap();
            if n < 2 {
                assert_eq!(writer.tracks[0].lead_len, n + 1, "frame {n} is held");
                assert!(writer.tracks[0].samples.is_empty() && writer.tracks[0].open.is_none());
            }
            while let Some(unit) = writer.pop() {
                stream.extend_from_slice(unit.as_bytes());
            }
            cuts.push(writer.stats().fragments);
        }
        loop {
            writer.finish().unwrap();
            let Some(unit) = writer.pop() else { break };
            stream.extend_from_slice(unit.as_bytes());
        }
        // The first fragment ends at frame 2, the keyframe that let the
        // lead-in go: it is cut as soon as that frame is pushed.
        assert_eq!(cuts, [0, 0, 1, 1, 2, 2]);

        let read = FMp4Parser::<VecStore>::new().push_all(&stream).unwrap();
        assert_eq!(read.len(), frames.len());
        for (n, ((_, unit), &(shown, _))) in read.iter().zip(&frames).enumerate() {
            let meta = unit.metadata();
            assert_eq!(unit.as_bytes().last(), Some(&(0x80 | n as u8)), "frame {n}");
            assert_eq!(meta.pts, ClockTime::from_millis(shown * 40), "frame {n}");
            // A frame apart, the lead-in two before the earliest of the
            // first three (40 ms), the first of it before zero.
            assert_eq!(
                meta.dts,
                ClockTime::from_millis((n as u64 * 40).saturating_sub(40)),
                "frame {n}"
            );
        }
    }

    /// A frame refused as the lead-in is let go leaves the lead-in
    /// waiting (#717): the frame before it cannot be given an offset that
    /// fits, so the buffer is refused, and the frames held stay held, with
    /// their bytes, for the next frame to time.
    #[test]
    fn a_frame_refused_as_the_lead_in_is_let_go_leaves_it_waiting() {
        let mut writer = FMp4Writer::new(VecStore).with_video();
        // Six and two-thirds hours in, past what a 32-bit offset at 90 kHz
        // spans from zero.
        let late = 24_000_000;
        let mut push = |n: u8, shown_ms: u64| {
            let (au, meta) = access_unit(n, n == 0, shown_ms);
            writer.push(0, &au, &meta)
        };
        push(0, late).unwrap();
        push(1, late - 80).unwrap();
        let error = push(2, 0).unwrap_err().to_string();
        assert!(error.contains("too far apart"), "{error}");
        push(3, late - 120).unwrap();
        let mut stream = Vec::new();
        loop {
            writer.finish().unwrap();
            let Some(unit) = writer.pop() else { break };
            stream.extend_from_slice(unit.as_bytes());
        }
        let read = FMp4Parser::<VecStore>::new().push_all(&stream).unwrap();
        let got: Vec<(u8, u64)> = read
            .iter()
            .map(|(_, unit)| {
                let meta = unit.metadata();
                (
                    *unit.as_bytes().last().unwrap(),
                    meta.pts.nanos() / 1_000_000,
                )
            })
            .collect();
        assert_eq!(got, [(0x80, late), (0x81, late - 80), (0x83, late - 120)]);
    }

    /// An open GOP that ends before the frame that fills the reorder
    /// window (#717): the end of the stream lets the frames held go, their
    /// lead-in before the earliest frame there is. Nothing else times them:
    /// without it, their bytes stayed staged and no fragment carried them.
    #[test]
    fn an_open_gop_that_ends_within_its_reorder_depth_is_timed_by_what_it_has() {
        let mut writer = FMp4Writer::new(VecStore).with_video();
        let mut stream = Vec::new();
        // An I-frame shown at 160 ms, then a B-frame at 80.
        for (n, shown) in [4u64, 2].into_iter().enumerate() {
            let (au, meta) = access_unit(n as u8, n == 0, shown * 40);
            writer.push(0, &au, &meta).unwrap();
            while let Some(unit) = writer.pop() {
                stream.extend_from_slice(unit.as_bytes());
            }
        }
        loop {
            writer.finish().unwrap();
            let Some(unit) = writer.pop() else { break };
            stream.extend_from_slice(unit.as_bytes());
        }
        assert_eq!(writer.stats().fragments, 1);
        assert_eq!(writer.stats().samples, 2);

        let read = FMp4Parser::<VecStore>::new().push_all(&stream).unwrap();
        let got: Vec<(u8, ClockTime, ClockTime)> = read
            .iter()
            .map(|(_, unit)| {
                let meta = unit.metadata();
                (*unit.as_bytes().last().unwrap(), meta.pts, meta.dts)
            })
            .collect();
        let ms = ClockTime::from_millis;
        // The lead-in, two frames and one before the B-frame is shown:
        // decoded at 0 and 40 ms.
        assert_eq!(got, [(0x80, ms(160), ms(0)), (0x81, ms(80), ms(40))]);
    }

    /// A reorder depth past what a decoder holds is an error, not a panic
    /// (#786), and the access unit's bytes, staged before the depth is
    /// read, are taken back. The SPS reader bounds the depth when the track
    /// is set up, but a second source of depths (HEVC's SPS, #715) that
    /// skipped that guard would have panicked the pipeline.
    #[test]
    fn a_reorder_depth_past_a_decoders_buffer_is_an_error() {
        let mut writer = FMp4Writer::new(VecStore).with_video();
        writer.tracks[0].setup = Some(Setup::H264 {
            sps: X264_SPS.to_vec(),
            pps: vec![0x68, 0xce],
            width: 1920,
            height: 1080,
            reorder_depth: MAX_REORDER_DEPTH + 1,
        });
        let (au, meta) = access_unit(0, true, 0);
        let error = writer.push(0, &au, &meta).unwrap_err().to_string();
        assert!(error.contains("reorder depth of 17"), "{error}");
        assert!(writer.tracks[0].data.is_empty(), "nothing left staged");
    }

    /// A store with no room holds a fragment back, whole, and it is written
    /// first when there is room; at the end of the stream the writer asks
    /// for room that cannot be refused.
    #[test]
    fn a_fragment_with_no_room_waits_and_the_last_one_does_not() {
        /// Room for the init segment and nothing after, until `open`.
        #[derive(Default)]
        struct Tight {
            open: bool,
            refused: usize,
            forced: usize,
        }
        impl UnitStore for Tight {
            type Slot = Vec<u8>;
            type Run = std::sync::Arc<[u8]>;
            type Unit = crate::output::SharedUnit;
            fn acquire(&mut self, len: usize) -> Result<Option<Vec<u8>>> {
                if self.open {
                    VecStore.acquire(len)
                } else {
                    self.refused += 1;
                    Ok(None)
                }
            }
            fn acquire_now(&mut self, len: usize) -> Result<Vec<u8>> {
                self.forced += 1;
                Ok(vec![0; len])
            }
            fn bytes(slot: &mut Vec<u8>) -> &mut [u8] {
                slot
            }
            fn seal(&mut self, slot: Vec<u8>, len: usize) -> Self::Run {
                VecStore.seal(slot, len)
            }
            fn unit(
                &mut self,
                run: &Self::Run,
                start: usize,
                len: usize,
                m: Metadata,
            ) -> Self::Unit {
                VecStore.unit(run, start, len, m)
            }
        }

        let config = AdtsConfig::lc(48_000, 2).unwrap();
        let frame_ns = 1_000_000_000u64 * 1024 / 48_000;
        let mut writer = FMp4Writer::new(Tight::default())
            .with_audio(Some(config))
            .with_fragment_duration(Duration::from_millis(100));
        let mut stream = Vec::new();
        let push = |writer: &mut FMp4Writer<Tight>, n: u64, stream: &mut Vec<u8>| {
            let mut metadata = Metadata::default();
            metadata.pts = ClockTime::from_nanos(n * frame_ns);
            writer.push(0, &[n as u8; 50], &metadata).unwrap();
            let mut popped = 0;
            while let Some(unit) = writer.pop() {
                popped += 1;
                stream.extend_from_slice(unit.as_bytes());
            }
            popped
        };

        // The init segment is forced; the fragments after it find no room.
        let mut popped = 0;
        for n in 0..12 {
            popped += push(&mut writer, n, &mut stream);
        }
        assert_eq!(popped, 1, "only the init segment left");
        assert_eq!(writer.store_mut().forced, 1);
        assert!(writer.store_mut().refused > 0);
        assert_eq!(writer.stats().fragments, 0);

        // Room: the held fragment goes first, as it was cut.
        writer.store_mut().open = true;
        assert!(push(&mut writer, 12, &mut stream) >= 1);
        assert!(writer.stats().fragments >= 1);

        // No room again, and the stream ends: the rest is forced out.
        writer.store_mut().open = false;
        for n in 13..20 {
            push(&mut writer, n, &mut stream);
        }
        loop {
            writer.finish().unwrap();
            let Some(unit) = writer.pop() else { break };
            stream.extend_from_slice(unit.as_bytes());
        }
        assert!(writer.store_mut().forced >= 2);
        assert_eq!(writer.stats().samples, 20);

        let read = FMp4Parser::<VecStore>::new().push_all(&stream).unwrap();
        let bytes: Vec<u8> = read.iter().map(|(_, unit)| unit.as_bytes()[0]).collect();
        assert_eq!(
            bytes,
            (0..20u8).collect::<Vec<_>>(),
            "every frame, in order"
        );
    }
}
