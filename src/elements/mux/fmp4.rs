//! Fragmented MP4, muxed: access units in, an init segment and fragments out
//! (#353).
//!
//! See [`FMp4Mux`].

use std::collections::VecDeque;
use std::io::Cursor;
use std::time::Duration;

use crate::buffer::{Buffer, MemoryHandle};
use crate::clock::ClockTime;
use crate::codec::adts::{self, AdtsConfig};
use crate::codec::annexb;
use crate::element::{Muxer, MuxerInput, PadAddedCallback, PadId};
use crate::error::{Error, Result};
use crate::format::{AudioCodec, Caps, MediaFormat, VideoCodec};
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::{BufferFlags, Metadata};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Video,
    Audio,
}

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
    /// The bytes of `samples`, then of `open`.
    data: Vec<u8>,
    last_duration: u32,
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
        }
    }

    /// Back to `mark`. Taking a buffer only appends samples and bytes and
    /// replaces `open`, so this is exact.
    fn restore(&mut self, mark: Mark) {
        self.data.truncate(mark.data);
        self.samples.truncate(mark.samples);
        self.open = mark.open;
        self.last_duration = mark.last_duration;
        self.timescale = mark.timescale;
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

/// Fragmented MP4 muxer: an init segment, then `moof` + `mdat` fragments (#353).
///
/// The writing side of [`FMp4Demux`]. [`Mp4MuxTransform`] holds the whole
/// stream and writes one file at the end — the shape a download wants. A
/// stream wants the other one: an **init segment** (`ftyp` + a `moov` whose
/// sample tables are empty, with an `mvex` saying the samples are in
/// fragments) as soon as the tracks are known, then a **fragment** (`moof` +
/// `mdat`) every so often, each playable as soon as it arrives. It is what
/// [`DashSink`] writes to disk and what an HLS fMP4 variant serves.
///
/// [`FMp4Mux`] is a [`Muxer`] with a pad per track — `video_0` (H.264) and
/// `audio_0` (AAC), the names `TsMuxElement` gives the same tracks, so a
/// graph changes container by changing that one element. Its first buffer is
/// the init segment, flagged `HEADER`; each one after is a fragment, flagged
/// `SYNC_POINT` when it opens with a keyframe — which, with a video track, is
/// every one.
///
/// # When a fragment ends
///
/// At a video keyframe, once the fragment holds at least
/// [`with_fragment_duration`](FMp4Mux::with_fragment_duration) of video (one
/// second by default: with the usual GOP of a second or two, a fragment per
/// keyframe). Without video, as soon as the audio reaches that duration.
///
/// A sample's duration is the next sample's decode time minus its own, so
/// each track keeps its newest sample back until the next one arrives — the
/// one after a fragment's end opens the next fragment. That is why a
/// fragment's timing is exact without any sample stating a duration, and
/// why the stream's very last sample is the only one whose duration is
/// taken on trust (its `Metadata::duration`, else its predecessor's).
///
/// # The init segment waits for every track
///
/// The `moov` describes every track — the H.264 parameter sets and picture
/// size, the AAC configuration — so it goes out once each declared track
/// has said what it is: the video at its first keyframe (anything before one
/// is dropped and counted; a stream cannot start mid-GOP), the audio at its
/// first ADTS frame or at construction ([`with_audio`](FMp4Mux::with_audio)
/// with a configuration, for raw AAC — which states nothing about itself).
/// A declared track that ends without having said, or stays silent while
/// ten seconds of the others go by, is left out of the init segment, with a
/// warning, rather than holding the stream back for good.
///
/// # Bytes
///
/// A fragment's samples are copied into a staging buffer per track as they
/// arrive and into an arena slot when the fragment ends. Holding the input
/// buffers instead would save the first copy and pin the encoder's arena for
/// a whole GOP, which is far more slots than the executor sized it for. The
/// staging buffers keep their capacity, so a steady stream asks the heap for
/// nothing. H.264 is written as the `avcC` record says — length-prefixed,
/// with the parameter sets that record already holds left out of the
/// samples; parameter sets that *differ* from it stay in band, where a
/// decoder can still find them.
///
/// # Not here
///
/// HEVC, AV1, Opus; more than one track of a kind; a timeline that goes
/// backwards (a `DISCONT` that restarts the clock) — a track's decode time
/// in a fragmented MP4 only moves forward, so that is an error; a `sidx`
/// index.
///
/// [`FMp4Demux`]: crate::elements::FMp4Demux
/// [`Mp4MuxTransform`]: super::Mp4MuxTransform
/// [`DashSink`]: crate::elements::streaming::DashSink
///
/// ```rust,ignore
/// use parallax::elements::mux::FMp4Mux;
///
/// let mux = pipeline.add_muxer("mux", FMp4Mux::new().with_video().with_audio(None));
/// pipeline.link_pads(enc, "src", mux, "video_0")?;
/// pipeline.link_pads(aenc, "src", mux, "audio_0")?;
/// pipeline.link(mux, dash)?;
/// ```
pub struct FMp4Mux {
    tracks: Vec<Track>,
    inputs: Vec<(PadId, Caps)>,
    fragment_duration: Duration,
    /// The init segment has been written.
    started: bool,
    /// A fragment that found no slot: how many samples of each track it
    /// holds. Written before anything else, as it was cut.
    held: Option<[usize; MAX_TRACKS]>,
    /// EOS has closed every track's last sample. `flush` is called at the end
    /// of the stream and nowhere else — a flushing seek reaches a muxer as an
    /// event, not as a drain.
    closed: bool,
    sequence: u32,
    output: OutputArena,
    ready: VecDeque<Buffer>,
    /// The `moof` being written, kept for its capacity.
    moof: Vec<u8>,
    stats: FMp4MuxStats,
}

impl Default for FMp4Mux {
    fn default() -> Self {
        Self::new()
    }
}

impl FMp4Mux {
    /// A muxer with no tracks yet: declare them with [`with_video`] and
    /// [`with_audio`].
    ///
    /// [`with_video`]: Self::with_video
    /// [`with_audio`]: Self::with_audio
    pub fn new() -> Self {
        Self {
            tracks: Vec::new(),
            inputs: Vec::new(),
            fragment_duration: Duration::from_secs(1),
            started: false,
            held: None,
            closed: false,
            sequence: 0,
            output: OutputArena::new(defaults::MIN_OUTPUT_SLOT_COUNT).grow_to_fit(),
            ready: VecDeque::new(),
            moof: Vec::new(),
            stats: FMp4MuxStats::default(),
        }
    }

    /// An H.264 track, on pad `video_0`. Its parameter sets come from its
    /// first keyframe, its picture size from that buffer's
    /// `Metadata::coded_video_dims` — what every encoder and container
    /// demuxer in the tree stamps.
    pub fn with_video(self) -> Self {
        self.with_track(Kind::Video, None)
    }

    /// An AAC track, on pad `audio_0`.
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
        let caps = match kind {
            Kind::Video => Caps::new(MediaFormat::Video(VideoCodec::H264)),
            Kind::Audio => Caps::new(MediaFormat::Audio(AudioCodec::Aac)),
        };
        self.inputs.push((PadId(self.tracks.len() as u32), caps));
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

    fn track_of(&self, pad: PadId) -> Result<usize> {
        let index = pad.0 as usize;
        if index < self.tracks.len() {
            return Ok(index);
        }
        Err(Error::Element(if self.tracks.is_empty() {
            "fmp4mux: no tracks declared (with_video / with_audio)".into()
        } else {
            format!("fmp4mux: no track on pad {}", pad.0)
        }))
    }

    fn take_video(&mut self, t: usize, buffer: &Buffer) -> Result<()> {
        let meta = buffer.metadata();
        if let Some(format) = &meta.format
            && !matches!(format, MediaFormat::Video(VideoCodec::H264))
        {
            return Err(Error::Element(format!(
                "fmp4mux: the video track is H.264, not {format:?}"
            )));
        }
        let au = buffer.as_bytes();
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
            track.setup = Some(Setup::H264 {
                sps,
                pps,
                width: size(width)?,
                height: size(height)?,
            });
        }
        let Some(Setup::H264 { sps, pps, .. }) = &track.setup else {
            unreachable!("a video track is set up as H.264");
        };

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
        let dts_ns = meta.effective_dts();
        if pts_ns.is_none() || dts_ns.is_none() {
            return Err(Error::Element(
                "fmp4mux: an H.264 access unit with no timestamp".into(),
            ));
        }
        let dts = ticks(dts_ns.nanos(), track.timescale);
        let pts = ticks(pts_ns.nanos(), track.timescale);
        let cts = i32::try_from(pts as i64 - dts as i64)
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

    fn take_audio(&mut self, t: usize, buffer: &Buffer) -> Result<()> {
        let meta = buffer.metadata();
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
        let data = buffer.as_bytes();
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
                 (FMp4Mux::with_audio(Some(config))) or feed ADTS (AacEncoder::adts())"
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
        let buffer = match write_buffer(&mut self.output, &[&init], metadata.clone()) {
            Ok(buffer) => buffer,
            // Small, and once: it may have an arena of its own sooner than
            // hold the stream back.
            Err(Error::PoolExhausted) => write_spare(&[&init], metadata)?,
            Err(e) => return Err(e),
        };
        self.stats.bytes += buffer.len() as u64;
        self.ready.push_back(buffer);
        self.started = true;
        Ok(true)
    }

    /// `ftyp` + `moov`, with an `mvex` that says the samples are in
    /// fragments. The `moov` is the `mp4` crate's — the sample entries
    /// (`avcC`, `esds`) are written exactly as `Mp4Mux` writes them — from a
    /// file with no samples, whose tables are therefore already empty.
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
        let moov_at = out.len();
        out.extend_from_slice(&file[moov]);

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

    /// Write the fragment `held` describes. Left held if no slot will take
    /// it — unless `spare`, at the end of the stream, where a fragment that
    /// is not written now never is: then it gets an arena of its own.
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
        let buffer = match write_buffer(&mut self.output, &pieces, metadata.clone()) {
            Ok(buffer) => buffer,
            Err(Error::PoolExhausted) if spare => write_spare(&pieces, metadata)?,
            // Kept as cut; written first next time.
            Err(Error::PoolExhausted) => return Ok(()),
            Err(e) => return Err(e),
        };
        self.stats.bytes += buffer.len() as u64;
        self.ready.push_back(buffer);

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
            // Version 1: a composition offset may be negative.
            let trun = open_full_box(m, b"trun", u8::from(reordered), flags);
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

/// `pieces`, end to end, in one slot.
fn write_buffer(output: &mut OutputArena, pieces: &[&[u8]], metadata: Metadata) -> Result<Buffer> {
    let total = pieces.iter().map(|p| p.len()).sum();
    let mut slot = output.acquire(total, "fmp4mux")?;
    fill(slot.data_mut(), pieces);
    Ok(Buffer::new(MemoryHandle::with_len(slot, total), metadata))
}

/// [`write_buffer`] into an arena of its own, for the end of the stream —
/// as `Mp4MuxTransform::flush` does, for the same reason: a fragment not
/// written at EOS is lost, which is worse than one arena more.
fn write_spare(pieces: &[&[u8]], metadata: Metadata) -> Result<Buffer> {
    let total = pieces.iter().map(|p| p.len()).sum();
    let arena = crate::memory::SharedArena::new(total, 1)?;
    let mut slot = arena.acquire().ok_or(Error::PoolExhausted)?;
    fill(slot.data_mut(), pieces);
    Ok(Buffer::new(MemoryHandle::with_len(slot, total), metadata))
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

impl Muxer for FMp4Mux {
    fn mux(&mut self, input: MuxerInput) -> Result<Option<Buffer>> {
        let t = self.track_of(input.pad)?;
        let mark = self.tracks[t].mark();
        let taken = match self.tracks[t].kind {
            Kind::Video => self.take_video(t, &input.buffer),
            Kind::Audio => self.take_audio(t, &input.buffer),
        };
        if let Err(e) = taken {
            self.tracks[t].restore(mark);
            return Err(e);
        }
        self.advance()?;
        Ok(self.ready.pop_front())
    }

    fn name(&self) -> &str {
        "FMp4Mux"
    }

    fn inputs(&self) -> &[(PadId, Caps)] {
        &self.inputs
    }

    /// Nothing to report: the pads are the ones declared at construction
    /// (`with_video`, `with_audio`), and none is ever added after.
    fn on_pad_added(&mut self, _callback: PadAddedCallback) {}

    fn pad_name(&self, pad: PadId) -> String {
        match self.tracks.get(pad.0 as usize).map(|t| t.kind) {
            Some(Kind::Video) => "video_0".into(),
            Some(Kind::Audio) => "audio_0".into(),
            None => format!("sink_{}", pad.0),
        }
    }

    fn input_ended(&mut self, pad: PadId) {
        if let Some(track) = self.tracks.get_mut(pad.0 as usize) {
            track.ended = true;
        }
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    /// Called until it answers `None`: the init segment, if it had not gone
    /// out, then what is left — a fragment that found no slot, then the
    /// last.
    fn flush(&mut self) -> Result<Option<Buffer>> {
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
        Ok(self.ready.pop_front())
    }
}

impl std::fmt::Debug for FMp4Mux {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FMp4Mux")
            .field("tracks", &self.tracks.len())
            .field("started", &self.started)
            .field("stats", &self.stats)
            .finish()
    }
}
