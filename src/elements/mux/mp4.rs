//! MP4/MOV container muxer.
//!
//! This module provides an MP4 muxer that creates MP4/MOV container files
//! from elementary streams (video, audio).
//!
//! # Supported Codecs
//!
//! | Type | Codec | Notes |
//! |------|-------|-------|
//! | Video | H.264/AVC | Most common |
//! | Video | VP9 | WebM compatible |
//! | Audio | AAC | Most common |
//!
//! There is no HEVC (#715). The `mp4` crate writes an HEVC sample entry's
//! `hvcC` record as one byte, without the parameter sets, so no reader (our
//! own `Mp4Demux` included) could open the file; [`Mp4FileSink`] and
//! [`Mp4MuxTransform`] refuse a stream that states H.265. `TsMuxElement`
//! (feature `mpeg-ts`) writes H.265.
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::elements::{Mp4Mux, Mp4MuxConfig, Mp4VideoTrackConfig, Mp4AudioTrackConfig};
//! use std::fs::File;
//! use std::io::BufWriter;
//!
//! let file = File::create("output.mp4")?;
//! let writer = BufWriter::new(file);
//!
//! let config = Mp4MuxConfig::default();
//! let mut mux = Mp4Mux::new(writer, config)?;
//!
//! // Add video track
//! let video_config = Mp4VideoTrackConfig::h264(1920, 1080, &sps, &pps);
//! let video_track = mux.add_video_track(video_config)?;
//!
//! // Add audio track
//! let audio_config = Mp4AudioTrackConfig::aac(44100, 2);
//! let audio_track = mux.add_audio_track(audio_config)?;
//!
//! // Write samples: times are `ClockTime`s. A sample lasts until the next
//! // one's decode time; the duration given is used only for a track's last.
//! // A DTS of `NONE` is worked out (see `write_sample`).
//! mux.write_sample(video_track, &video_data, pts, dts, duration, is_keyframe)?;
//! mux.write_sample(audio_track, &audio_data, pts, pts, duration, true)?;
//!
//! // Finalize
//! mux.finish()?;
//! ```

use crate::clock::ClockTime;
use crate::error::{Error, Result};

use parallax_media::mp4::{TrackEdit, with_edit_lists};
use parallax_media::reorder::{self, Decode, MAX_REORDER_DEPTH, MAX_TIED_RUN, ReorderClock};

use mp4::{
    AacConfig, AudioObjectType, AvcConfig, ChannelConfig, MediaConfig, Mp4Config, Mp4Sample,
    Mp4Writer, SampleFreqIndex, TrackConfig, Vp9Config,
};
use std::io::{Seek, SeekFrom, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

// ============================================================================
// Muxer Configuration
// ============================================================================

/// MP4 muxer configuration.
#[derive(Debug, Clone)]
pub struct Mp4MuxConfig {
    /// Major brand (default: "isom").
    pub major_brand: String,
    /// Minor version (default: 512).
    pub minor_version: u32,
    /// Compatible brands (default: ["isom", "iso2", "avc1", "mp41"]).
    pub compatible_brands: Vec<String>,
    /// The movie's timescale (ticks per second, default: 90 000): what
    /// `mvhd` and `tkhd` count the duration in. A track counts its samples
    /// in its own: 90 kHz for video, the sample rate for audio. The `mp4`
    /// crate adds each sample's duration to the header in this timescale,
    /// rounding down every time, so a sample should come out a whole number
    /// of its ticks, which a timescale every track's divides makes sure of:
    /// counted in milliseconds, a 30 fps frame of 3000 ticks was 33 ms, and
    /// the header said 297 s for a 300 s file.
    ///
    /// At the default, a 1024-sample AAC frame at 48, 32, 24, 16, 8 or
    /// 96 kHz is a whole number of ticks (1920 at 48 kHz), but not at
    /// 44.1 kHz or the rates of its family (22 050, 11 025, 88 200 Hz): at
    /// 44.1 kHz it is 2089.8, written as 2089, so that track's `tkhd` — and
    /// `mvhd`, when it is the longest track — runs about 0.04 % short
    /// (1.4 s an hour). The track's own `mdhd` and sample table stay exact,
    /// and players time the samples by those (#682). For 44.1 kHz audio
    /// with video, 4 410 000 (both 90 000 and 44 100 divide it) makes the
    /// headers exact too; the crate moves them to 64-bit fields when they
    /// outgrow 32.
    pub timescale: u32,
}

impl Default for Mp4MuxConfig {
    fn default() -> Self {
        Self {
            major_brand: "isom".to_string(),
            minor_version: 512,
            compatible_brands: vec![
                "isom".to_string(),
                "iso2".to_string(),
                "avc1".to_string(),
                "mp41".to_string(),
            ],
            timescale: VIDEO_TIMESCALE,
        }
    }
}

impl Mp4MuxConfig {
    /// Create a configuration optimized for H.264 video.
    pub fn h264() -> Self {
        Self::default()
    }

    /// Create a configuration optimized for VP9 video.
    pub fn vp9() -> Self {
        Self {
            major_brand: "isom".to_string(),
            minor_version: 512,
            compatible_brands: vec!["isom".to_string(), "iso2".to_string(), "mp41".to_string()],
            timescale: VIDEO_TIMESCALE,
        }
    }
}

// ============================================================================
// Video Track Configuration
// ============================================================================

/// Video track configuration for the MP4 muxer.
#[derive(Debug, Clone)]
pub struct Mp4VideoTrackConfig {
    /// Video width in pixels.
    pub width: u16,
    /// Video height in pixels.
    pub height: u16,
    /// Video codec configuration.
    pub codec: VideoCodecConfig,
}

/// Video codec configuration.
///
/// There is no HEVC (#715): the `mp4` crate writes its `hvcC` record as
/// one byte, without the parameter sets, and no reader can open such a
/// file.
#[derive(Debug, Clone)]
pub enum VideoCodecConfig {
    /// H.264/AVC configuration.
    H264 {
        /// Sequence Parameter Set: the NAL unit without a start code, its
        /// header byte (`0x67`) first.
        sps: Vec<u8>,
        /// Picture Parameter Set, likewise (`0x68` first).
        pps: Vec<u8>,
    },
    /// VP9.
    ///
    /// The track's `vpcC` record always says profile 0, 8-bit 4:2:0, level
    /// 3.1, whatever the stream is: the `mp4` crate takes the picture size
    /// and nothing else. A 10-bit or 4:4:4 stream, or one of a higher level,
    /// is so described wrongly, and a reader that goes by the record may
    /// refuse it or decode it as 8-bit (#868).
    Vp9,
}

impl Mp4VideoTrackConfig {
    /// Create H.264/AVC video track configuration.
    ///
    /// The parameter sets are the NAL units whole, header byte included and
    /// start code left off, as
    /// [`annexb::extract_param_sets`](crate::codec::annexb::extract_param_sets)
    /// returns them: that is what `avcC` stores, and the muxer reads the
    /// SPS for how far the stream reorders (see
    /// [`Mp4Mux::write_sample`]).
    ///
    /// # Arguments
    ///
    /// * `width` - Video width in pixels.
    /// * `height` - Video height in pixels.
    /// * `sps` - Sequence Parameter Set, its header byte (`0x67`) first.
    /// * `pps` - Picture Parameter Set, its header byte (`0x68`) first.
    pub fn h264(width: u16, height: u16, sps: &[u8], pps: &[u8]) -> Self {
        Self {
            width,
            height,
            codec: VideoCodecConfig::H264 {
                sps: sps.to_vec(),
                pps: pps.to_vec(),
            },
        }
    }

    /// Create VP9 video track configuration.
    ///
    /// # Arguments
    ///
    /// * `width` - Video width in pixels.
    /// * `height` - Video height in pixels.
    pub fn vp9(width: u16, height: u16) -> Self {
        Self {
            width,
            height,
            codec: VideoCodecConfig::Vp9,
        }
    }
}

// ============================================================================
// Audio Track Configuration
// ============================================================================

/// Audio track configuration for the MP4 muxer.
#[derive(Debug, Clone)]
pub struct Mp4AudioTrackConfig {
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Number of channels.
    pub channels: u8,
    /// Audio codec configuration.
    pub codec: AudioCodecConfig,
}

/// Audio codec configuration.
#[derive(Debug, Clone)]
pub enum AudioCodecConfig {
    /// AAC configuration.
    Aac {
        /// The MPEG-4 audio object type: 1 = AAC Main, 2 = AAC-LC,
        /// 3 = SSR, 4 = LTP. [`Mp4Mux::add_audio_track`] refuses any other.
        /// HE-AAC is 2, at the rate and channels of its AAC-LC core: a
        /// decoder finds the SBR and PS in the frames.
        profile: u8,
    },
}

impl Mp4AudioTrackConfig {
    /// Create AAC audio track configuration.
    ///
    /// # Arguments
    ///
    /// * `sample_rate` - Sample rate in Hz: one of the 13 rates AAC has an
    ///   index for (see [`Mp4Mux::add_audio_track`]).
    /// * `channels` - Number of channels: 1 to 6, or 8 (7.1).
    pub fn aac(sample_rate: u32, channels: u8) -> Self {
        Self {
            sample_rate,
            channels,
            codec: AudioCodecConfig::Aac {
                profile: 2, // AAC-LC
            },
        }
    }

    /// Create AAC audio track configuration with custom profile: the
    /// audio object type, as [`AudioCodecConfig::Aac`] says.
    pub fn aac_with_profile(sample_rate: u32, channels: u8, profile: u8) -> Self {
        Self {
            sample_rate,
            channels,
            codec: AudioCodecConfig::Aac { profile },
        }
    }
}

// ============================================================================
// Statistics
// ============================================================================

/// Statistics for the MP4 muxer.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct Mp4MuxStats {
    /// Total samples written.
    pub samples_written: u64,
    /// Total bytes written.
    pub bytes_written: u64,
    /// Video samples written.
    pub video_samples: u64,
    /// Audio samples written.
    pub audio_samples: u64,
    /// Keyframes written.
    pub keyframes: u64,
}

// ============================================================================
// MP4 Muxer
// ============================================================================

/// MP4/MOV container muxer.
///
/// Creates MP4 files from elementary streams using the `mp4` crate (pure Rust).
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::{Mp4Mux, Mp4MuxConfig, Mp4VideoTrackConfig};
/// use std::fs::File;
/// use std::io::BufWriter;
///
/// let file = File::create("output.mp4")?;
/// let writer = BufWriter::new(file);
///
/// let mut mux = Mp4Mux::new(writer, Mp4MuxConfig::default())?;
///
/// // Add H.264 video track (SPS/PPS from stream)
/// let video_track = mux.add_video_track(Mp4VideoTrackConfig::h264(
///     1920, 1080, &sps_bytes, &pps_bytes
/// ))?;
///
/// // Write video frames
/// for frame in frames {
///     mux.write_video_sample(video_track, &frame.data, frame.pts, frame.dts, frame.duration, frame.is_keyframe)?;
/// }
///
/// // Finalize the file
/// mux.finish()?;
/// ```
pub struct Mp4Mux<W: Write + Seek> {
    writer: Mp4Writer<Tail<W>>,
    /// Set by `finish`: the [`Tail`] holds what the crate writes from then
    /// on, so the moov can take an edit list before it reaches `W`.
    ///
    /// Shared, though only this thread ever sets or reads it: the crate's
    /// `Mp4Writer` owns the `Tail` and gives no way back to it but
    /// `into_writer`, which consumes the writer before the moov is written,
    /// so the flag has to reach the `Tail` from outside. An `Arc` because
    /// `Mp4Mux` must be `Send` — `Mp4FileSink` is a `Sink` and
    /// `Mp4MuxTransform` a `Transform` — which an `Rc<Cell<bool>>` is not
    /// (#786).
    hold: Arc<AtomicBool>,
    stats: Mp4MuxStats,
    tracks: Vec<TrackState>,
    /// Where a sample is put together for the `mp4` crate, which takes
    /// each one as a `Bytes`. One allocation, the size of the largest
    /// sample so far: once a sample is complete it trades places with its
    /// track's `open_bytes`, and the storage it trades for comes back from
    /// the start once the crate has let the sample it held go.
    scratch: bytes::BytesMut,
}

/// A video track's timescale: the MPEG clock, which every common frame rate
/// divides — 30000/1001 fps is 3003 ticks a frame (#554: the track counted
/// whole milliseconds, so 30 fps ran 1 % short).
const VIDEO_TIMESCALE: u32 = 90_000;

/// Samples in an AAC frame: an audio sample nothing came after lasts this
/// long, short of anything better.
const AAC_FRAME: u32 = 1024;

/// One track's place in the file.
#[derive(Debug)]
struct TrackState {
    /// Ticks per second its samples are counted in.
    timescale: u32,
    video: bool,
    /// The newest sample. The `mp4` crate writes a sample's duration, and
    /// nothing else of its time, so a sample waits here until the next one's
    /// decode time says how long it is.
    open: Option<OpenSample>,
    /// The open sample's bytes; while `lead` waits, its samples', end to
    /// end.
    open_bytes: bytes::BytesMut,
    /// The last duration a sample was given, for a last sample that states
    /// none.
    last_duration: u32,
    /// How long a sample lasts when nothing says: a frame at 30 fps, or
    /// the codec's audio frame.
    fallback_duration: u32,
    /// How many frames the track's stream holds back, as its SPS states:
    /// what decode times are derived at for a stream that states none. 0
    /// for every track but H.264, and for one whose SPS does not say.
    reorder_depth: u32,
    /// Whether a sample of the track has stated its decode time. From then
    /// on, one that states none is decoded at its PTS: the stream leaves
    /// out a DTS equal to the PTS, as an MPEG-TS PES does.
    states_dts: bool,
    /// What derives the decode times of a track that has stated none,
    /// from its first sample's duration. Once it has, it derives every
    /// one: a decode time stated later is on another time base (review
    /// 1105).
    derived: Option<ReorderClock>,
    /// The track's first samples, waiting for their decode times, which
    /// only a sample after them says. On a track whose decode times are
    /// derived, the first `reorder_depth`: they are decoded before the
    /// earliest of the first `reorder_depth + 1` shown (#717). On one that
    /// states them, a run that states the first sample's, each sample after
    /// the first presented later than that (#716): a demuxer clamped the
    /// decode times before zero, and they are decoded back from the first
    /// that advances. They are the track's first, so none is open while
    /// they wait. Empty from then on.
    lead: Vec<LeadSample>,
    /// The first sample's decode time, and the earliest presentation time,
    /// in the track's timescale. The file counts decode times from the
    /// first, so a track whose first frame is shown after it is decoded
    /// would be presented that much late; its edit list starts it at the
    /// earliest presentation time instead. While a run that states one
    /// decode time waits in `lead`, the time it states.
    first_dts: Option<i64>,
    earliest_pts: i64,
    /// Where the last frame shown ends: the latest presentation time plus
    /// its sample's duration, over the samples written. An edit lasts
    /// from the earliest presentation time to here.
    presented_end: i64,
}

impl TrackState {
    /// Note a sample decoded at `dts` and presented at `pts`, both in the
    /// track's timescale, for its edit.
    fn place(&mut self, dts: i64, pts: i64) {
        self.earliest_pts = match self.first_dts {
            None => pts,
            Some(_) => self.earliest_pts.min(pts),
        };
        self.first_dts.get_or_insert(dts);
    }
}

#[derive(Debug, Clone, Copy)]
struct OpenSample {
    /// Decode time, in the track's timescale. Before zero for the first
    /// frames of a stream whose decode times are derived.
    dts: i64,
    /// Presentation minus decode time, in the track's timescale.
    cts: i32,
    sync: bool,
    /// What the producer said it lasts: read only if nothing comes after.
    stated: ClockTime,
    /// How many of the track's `open_bytes` are its own: the first.
    len: usize,
}

/// One of a track's first samples, held in its `lead` until its decode time
/// is known (#717, #716). Its bytes are in the track's `open_bytes`, after
/// those of the samples held before it.
#[derive(Debug, Clone, Copy)]
struct LeadSample {
    /// Presentation time, in the track's timescale.
    pts: i64,
    sync: bool,
    /// What the producer said it lasts: how far before the sample after it
    /// a sample of a tied run is decoded (#716).
    stated: ClockTime,
    len: usize,
}

/// `ns` nanoseconds in `timescale` ticks, rounded. Durations are differences
/// of these, so rounding never accumulates.
fn ticks(ns: u64, timescale: u32) -> u64 {
    ((u128::from(ns) * u128::from(timescale) + 500_000_000) / 1_000_000_000) as u64
}

/// [`ticks`] of a time, signed for the decode times before zero.
fn signed_ticks(time: ClockTime, timescale: u32) -> Result<i64> {
    i64::try_from(ticks(time.nanos(), timescale))
        .map_err(|_| Error::Element(format!("mp4mux: {time} is past what MP4 counts")))
}

/// The writer the `mp4` crate writes through. It passes everything on to
/// `W` until [`Mp4Mux::finish`] sets `hold`; from then on it keeps what the
/// crate writes at or past that point (the last chunks, then the moov) and
/// passes on only what lands before it (the mdat's size). The crate builds
/// the moov and writes it in one go, with no way to give a track an edit
/// list: [`release`](Tail::release) adds them and writes the rest.
struct Tail<W> {
    inner: W,
    hold: Arc<AtomicBool>,
    held: Option<Held>,
}

/// What a [`Tail`] keeps once it holds.
struct Held {
    /// Where in `W` holding began.
    start: u64,
    /// Where the crate is.
    pos: u64,
    /// What it wrote at `start` and past.
    bytes: Vec<u8>,
    /// Where it last seeked to from the start of the file: the end of the
    /// mdat, which is where the moov goes, once the crate has written the
    /// mdat's size.
    last_seek: Option<u64>,
}

impl<W: Write + Seek> Tail<W> {
    fn held(&mut self) -> std::io::Result<Option<&mut Held>> {
        if self.held.is_none() && self.hold.load(Ordering::Relaxed) {
            let start = self.inner.stream_position()?;
            self.held = Some(Held {
                start,
                pos: start,
                bytes: Vec::new(),
                last_seek: None,
            });
        }
        Ok(self.held.as_mut())
    }

    /// Write what was held, each track that starts later than its first
    /// decode time given an edit list (`edits`, in track order). A moov
    /// that is not where and what the crate writes is left as it is.
    fn release(mut self, edits: &[Option<TrackEdit>]) -> std::io::Result<W> {
        let Some(held) = self.held.take() else {
            return Ok(self.inner);
        };
        let mut bytes = held.bytes;
        let at = held
            .last_seek
            .and_then(|seek| seek.checked_sub(held.start))
            .and_then(|at| usize::try_from(at).ok())
            .filter(|&at| at <= bytes.len());
        if edits.iter().any(Option::is_some) {
            match at.and_then(|at| with_edit_lists(&bytes[at..], edits).map(|moov| (at, moov))) {
                Some((at, moov)) => {
                    bytes.truncate(at);
                    bytes.extend_from_slice(&moov);
                }
                None => tracing::warn!(
                    "mp4mux: the moov is not where it was expected; the file has no edit \
                     list, and a reordered track is presented late"
                ),
            }
        }
        self.inner.seek(SeekFrom::Start(held.start))?;
        self.inner.write_all(&bytes)?;
        Ok(self.inner)
    }
}

impl<W: Write + Seek> Write for Tail<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let Some(held) = self.held()? else {
            return self.inner.write(buf);
        };
        if held.pos < held.start {
            // The mdat's size, at its head: straight through.
            let n = buf.len().min((held.start - held.pos) as usize);
            let pos = held.pos;
            held.pos += n as u64;
            self.inner.seek(SeekFrom::Start(pos))?;
            self.inner.write_all(&buf[..n])?;
            return Ok(n);
        }
        let at = usize::try_from(held.pos - held.start)
            .map_err(|_| std::io::Error::other("mp4mux: the moov does not fit in memory"))?;
        let end = at + buf.len();
        if held.bytes.len() < end {
            held.bytes.resize(end, 0);
        }
        held.bytes[at..end].copy_from_slice(buf);
        held.pos += buf.len() as u64;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

impl<W: Write + Seek> Seek for Tail<W> {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        let Some(held) = self.held()? else {
            return self.inner.seek(to);
        };
        let end = held.start + held.bytes.len() as u64;
        let pos = match to {
            SeekFrom::Start(pos) => {
                held.last_seek = Some(pos);
                Some(pos)
            }
            SeekFrom::Current(by) => held.pos.checked_add_signed(by),
            SeekFrom::End(by) => end.checked_add_signed(by),
        }
        .ok_or_else(|| std::io::Error::other("mp4mux: a seek before the start of the file"))?;
        held.pos = pos;
        Ok(pos)
    }
}

impl<W: Write + Seek> Mp4Mux<W> {
    /// Create a new MP4 muxer.
    ///
    /// # Arguments
    ///
    /// * `writer` - A writer implementing `Write + Seek` (e.g., `BufWriter<File>`).
    /// * `config` - Muxer configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if the MP4 header cannot be written.
    pub fn new(writer: W, config: Mp4MuxConfig) -> Result<Self> {
        let mp4_config = Mp4Config {
            major_brand: config
                .major_brand
                .parse()
                .map_err(|_| Error::Config("Invalid major brand".into()))?,
            minor_version: config.minor_version,
            compatible_brands: config
                .compatible_brands
                .iter()
                .filter_map(|s| s.parse().ok())
                .collect(),
            timescale: config.timescale,
        };

        let hold = Arc::new(AtomicBool::new(false));
        let tail = Tail {
            inner: writer,
            hold: Arc::clone(&hold),
            held: None,
        };
        let mp4_writer = Mp4Writer::write_start(tail, &mp4_config)
            .map_err(|e| Error::Config(format!("Failed to write MP4 header: {}", e)))?;

        Ok(Self {
            writer: mp4_writer,
            hold,
            stats: Mp4MuxStats::default(),
            tracks: Vec::new(),
            scratch: bytes::BytesMut::new(),
        })
    }

    /// Add a video track to the MP4 file, counted at 90 kHz.
    ///
    /// Returns the track ID (1-based).
    pub fn add_video_track(&mut self, config: Mp4VideoTrackConfig) -> Result<u32> {
        let mut reorder_depth = 0;
        let media_config = match config.codec {
            VideoCodecConfig::H264 { sps, pps } => {
                reorder_depth = crate::codec::h264::sps_max_num_reorder_frames(&sps)
                    .filter(|&depth| depth <= MAX_REORDER_DEPTH)
                    .unwrap_or(0);
                MediaConfig::AvcConfig(AvcConfig {
                    width: config.width,
                    height: config.height,
                    seq_param_set: sps,
                    pic_param_set: pps,
                })
            }
            VideoCodecConfig::Vp9 => MediaConfig::Vp9Config(Vp9Config {
                width: config.width,
                height: config.height,
            }),
        };
        let id = self.add_track(media_config, VIDEO_TIMESCALE, true, VIDEO_TIMESCALE / 30)?;
        self.tracks[id as usize - 1].reorder_depth = reorder_depth;
        Ok(id)
    }

    /// Add an audio track to the MP4 file, counted at its sample rate.
    ///
    /// Returns the track ID (1-based).
    ///
    /// # Errors
    ///
    /// An AAC track's `esds` states its rate and channels by code, so a
    /// rate or a channel count with no code is refused (#719), and nothing
    /// of the track is added. The rates are 96 000, 88 200, 64 000,
    /// 48 000, 44 100, 32 000, 24 000, 22 050, 16 000, 12 000, 11 025,
    /// 8 000 and 7 350 Hz; the channel counts 1 to 6, and 8 (7.1). A layout
    /// only a program config element states (configuration 0) cannot be
    /// written. The track used to be written as 44.1 kHz or stereo, while
    /// its timescale counted at the rate given.
    pub fn add_audio_track(&mut self, config: Mp4AudioTrackConfig) -> Result<u32> {
        if config.sample_rate == 0 {
            return Err(Error::Config("mp4mux: an audio track at 0 Hz".into()));
        }
        let frame = match config.codec {
            AudioCodecConfig::Aac { .. } => AAC_FRAME,
        };
        let media_config = match config.codec {
            AudioCodecConfig::Aac { profile } => {
                let freq_index = Self::sample_rate_to_index(config.sample_rate)?;
                let chan_conf = Self::channels_to_config(config.channels)?;
                let audio_profile = Self::profile_to_audio_object_type(profile)?;

                MediaConfig::AacConfig(AacConfig {
                    bitrate: 0, // Unknown/VBR
                    profile: audio_profile,
                    freq_index,
                    chan_conf,
                })
            }
        };
        self.add_track(media_config, config.sample_rate, false, frame)
    }

    /// Add a track counted in `timescale`, whose samples last
    /// `fallback_duration` ticks when nothing says how long.
    fn add_track(
        &mut self,
        media_config: MediaConfig,
        timescale: u32,
        video: bool,
        fallback_duration: u32,
    ) -> Result<u32> {
        let kind = if video { "video" } else { "audio" };
        // The crate gives every track a timescale of 1000 (its own "XXX").
        let track_config = TrackConfig {
            timescale,
            ..TrackConfig::from(media_config)
        };
        self.writer
            .add_track(&track_config)
            .map_err(|e| Error::Config(format!("Failed to add {kind} track: {e}")))?;
        self.tracks.push(TrackState {
            timescale,
            video,
            open: None,
            open_bytes: bytes::BytesMut::new(),
            last_duration: 0,
            fallback_duration,
            reorder_depth: 0,
            states_dts: false,
            derived: None,
            lead: Vec::new(),
            first_dts: None,
            earliest_pts: 0,
            presented_end: i64::MIN,
        });
        Ok(self.tracks.len() as u32)
    }

    /// The AAC sampling-frequency index of `sample_rate`; an error for a
    /// rate that has none.
    fn sample_rate_to_index(sample_rate: u32) -> Result<SampleFreqIndex> {
        Ok(match sample_rate {
            96000 => SampleFreqIndex::Freq96000,
            88200 => SampleFreqIndex::Freq88200,
            64000 => SampleFreqIndex::Freq64000,
            48000 => SampleFreqIndex::Freq48000,
            44100 => SampleFreqIndex::Freq44100,
            32000 => SampleFreqIndex::Freq32000,
            24000 => SampleFreqIndex::Freq24000,
            22050 => SampleFreqIndex::Freq22050,
            16000 => SampleFreqIndex::Freq16000,
            12000 => SampleFreqIndex::Freq12000,
            11025 => SampleFreqIndex::Freq11025,
            8000 => SampleFreqIndex::Freq8000,
            7350 => SampleFreqIndex::Freq7350,
            _ => {
                return Err(Error::Config(format!(
                    "mp4mux: AAC has no sampling-frequency index for {sample_rate} Hz"
                )));
            }
        })
    }

    /// The AAC channel configuration of `channels`; an error for a count
    /// that has none.
    fn channels_to_config(channels: u8) -> Result<ChannelConfig> {
        Ok(match channels {
            1 => ChannelConfig::Mono,
            2 => ChannelConfig::Stereo,
            3 => ChannelConfig::Three,
            4 => ChannelConfig::Four,
            5 => ChannelConfig::Five,
            6 => ChannelConfig::FiveOne,
            // Configuration 7 is 7.1: eight channels.
            8 => ChannelConfig::SevenOne,
            _ => {
                return Err(Error::Config(format!(
                    "mp4mux: AAC has no channel configuration for {channels} channels"
                )));
            }
        })
    }

    /// The audio object type `profile` is the number of; an error for one an
    /// AAC track is not written with. 5 and 29, HE-AAC stated outright, need
    /// fields after the channel configuration that the `mp4` crate does not
    /// write, and ffmpeg opens no such track.
    fn profile_to_audio_object_type(profile: u8) -> Result<AudioObjectType> {
        match profile {
            1 => Ok(AudioObjectType::AacMain),
            2 => Ok(AudioObjectType::AacLowComplexity),
            3 => Ok(AudioObjectType::AacScalableSampleRate),
            4 => Ok(AudioObjectType::AacLongTermPrediction),
            5 | 29 => Err(Error::Config(format!(
                "mp4mux: cannot state HE-AAC (audio object type {profile}): give 2, at the rate \
                 and channels of its AAC-LC core, and the decoder finds the rest"
            ))),
            _ => Err(Error::Config(format!(
                "mp4mux: audio object type {profile} is not one of AAC's, 1 to 4"
            ))),
        }
    }

    /// Write a sample to a track.
    ///
    /// A sample lasts until the next sample of its track is decoded, so it
    /// is written when that one arrives — or by [`finish`](Self::finish),
    /// which gives the last one `duration`.
    ///
    /// # Arguments
    ///
    /// * `track_id` - The track ID (returned from `add_video_track` or `add_audio_track`).
    /// * `data` - The sample data (encoded frame).
    /// * `pts` - When the sample is presented.
    /// * `dts` - When it is decoded: the PTS, unless frames are reordered.
    ///   `NONE` if the producer does not say (below).
    /// * `duration` - How long the producer says it lasts, `ZERO` or `NONE`
    ///   if it says nothing. Only a track's last sample reads it, the first,
    ///   for a stream whose decode times are derived, and the first samples
    ///   that state one decode time (below).
    /// * `is_sync` - Whether this is a sync point (keyframe for video, always true for audio).
    ///
    /// # A sample that states no decode time
    ///
    /// Matroska stores presentation times only, so a stream read from it
    /// states no DTS (#650). On an H.264 track whose SPS states how many
    /// frames the stream holds back (`max_num_reorder_frames`, which x264
    /// writes), the decode times are derived from it as ffmpeg derives them
    /// for the same input: each frame's decode time is the (depth + 1)-th
    /// latest presentation time so far, and the first `depth` frames are
    /// decoded a frame apart (the first sample's `duration`, else 1/30 s)
    /// before the earliest of the first `depth + 1` is shown — the first
    /// frame, unless the stream opens with frames shown before it (an open
    /// GOP, #717). Those first `depth` samples are therefore written once
    /// the one after them is taken, or by `finish`. A track that derives
    /// does so from its first sample to its last, and ignores a decode time
    /// stated later. On every other track — another codec, audio, an SPS
    /// that does not say — a sample is decoded when it is presented. Once a
    /// track has stated a DTS, a sample that states none is decoded at its
    /// PTS: the stream leaves out the ones equal to it, as an MPEG-TS PES
    /// does.
    ///
    /// # First samples that state one decode time
    ///
    /// A reordered stream decodes its first frames before it shows the
    /// first, and a demuxer that counts from zero has no time to give them:
    /// `Mp4Demux` clamps them at zero, so the first two or three samples of
    /// an x264 MP4 with B-frames state one decode time (#716). A run of a
    /// track's first samples that state the first one's decode time, each
    /// after the first presented later than it, is held — at most as many
    /// as a decoder holds back (16) and one more — until a decode time that
    /// advances. They are then decoded back from it, each its stated
    /// `duration` (else 1/30 s) before the one after it, and none later
    /// than the time they stated: for `Mp4Demux` input, the decode times of
    /// the file it read. A stream that ends among them is decoded back from
    /// the time they stated, the last of them at it.
    ///
    /// The file counts each track's decode times from its first, so a track
    /// whose first frame is shown after it is decoded — derived or stated
    /// — would be presented that much late. Such a track is given an edit
    /// list that starts it at its earliest presentation time, as ffmpeg
    /// writes one; a track with nothing to shift gets none.
    ///
    /// # Errors
    ///
    /// A sample with no PTS; a decode time that goes back, or that does
    /// not advance, but for a track's first samples (above: one past the
    /// run's bound, or shown no later than the time it states, is refused);
    /// presentation times that reorder deeper than the SPS says,
    /// or at all where nothing says how deep, when the decode times are not
    /// stated; and a gap or a reordering too large for the file's 32-bit
    /// fields. A refused sample changes nothing: the track goes on as if it
    /// had never come.
    pub fn write_sample(
        &mut self,
        track_id: u32,
        data: &[u8],
        pts: ClockTime,
        dts: ClockTime,
        duration: ClockTime,
        is_sync: bool,
    ) -> Result<()> {
        self.scratch.clear();
        self.scratch.extend_from_slice(data);
        self.take_scratch(track_id, pts, dts, duration, is_sync)
    }

    /// Take what is in `scratch` as the track's newest sample, which writes
    /// the one before it.
    fn take_scratch(
        &mut self,
        track_id: u32,
        pts: ClockTime,
        dts: ClockTime,
        stated: ClockTime,
        is_sync: bool,
    ) -> Result<()> {
        let index = (track_id as usize)
            .checked_sub(1)
            .filter(|&i| i < self.tracks.len())
            .ok_or_else(|| Error::Config(format!("mp4mux: there is no track {track_id}")))?;
        if pts.is_none() {
            return Err(Error::Element(format!(
                "mp4mux: a sample on track {track_id} with no presentation time"
            )));
        }
        let track = &self.tracks[index];
        let pts_ticks = signed_ticks(pts, track.timescale)?;
        // The decode time, and the clock that derived it, kept only once
        // the sample is taken.
        let mut derived = None;
        // A track derives from its first sample on, or never: one that
        // derives ignores a decode time stated later, which is on another
        // time base (the derived ones lead the PTS by the whole depth) and
        // would jump or go back (review 1105).
        let derives = track.derived.is_some()
            || (dts.is_none() && !track.states_dts && track.reorder_depth > 0);
        let dts_ticks = if !derives && dts.is_some() {
            signed_ticks(dts, track.timescale)?
        } else if !derives {
            pts_ticks
        } else {
            let mut clock = match track.derived {
                Some(clock) => clock,
                None => {
                    let frame = stated
                        .to_option()
                        .map(|d| ticks(d.nanos(), track.timescale))
                        .filter(|&d| d > 0)
                        .map_or(track.fallback_duration, |d| {
                            d.min(u64::from(u32::MAX)) as u32
                        });
                    // The SPS reader bounds the depth, but in another
                    // function: one that did not would be refused here,
                    // not panic (#786).
                    ReorderClock::new(track.reorder_depth, i64::from(frame)).ok_or_else(|| {
                        Error::Element(format!(
                            "mp4mux: track {track_id} cannot derive decode times at a reorder \
                             depth of {} (at most {MAX_REORDER_DEPTH}) and a frame of {frame} \
                             ticks",
                            track.reorder_depth
                        ))
                    })?
                }
            };
            let decode = clock.next(pts_ticks).ok_or_else(|| {
                Error::Element(format!(
                    "mp4mux: track {track_id} states no decode times, and they cannot be \
                     derived: the sample at {pts} is shown no later than the sample before \
                     it is decoded. The stream reorders deeper than its SPS says \
                     (max_num_reorder_frames={}), or shows a frame twice",
                    track.reorder_depth
                ))
            })?;
            let Decode::At(dts_ticks) = decode else {
                // One of the first `depth`: when it decodes waits for the
                // sample after them (#717).
                self.tracks[index].derived = Some(clock);
                self.hold_lead(index, pts_ticks, is_sync, stated);
                return Ok(());
            };
            derived = Some(clock);
            dts_ticks
        };
        let cts = pts_ticks
            .checked_sub(dts_ticks)
            .and_then(|cts| i32::try_from(cts).ok())
            .ok_or_else(|| {
                Error::Element(format!(
                    "mp4mux: the sample at {pts} on track {track_id} is presented too far \
                     from its decode time for a sample's offset"
                ))
            })?;
        if let Some(clock) = &derived
            && !track.lead.is_empty()
        {
            // The sample after the lead-in: the samples held for it decode
            // now, the last of them a frame before it.
            self.release_lead(index, clock.lead_in(), Some(dts_ticks))?;
        }
        let track = &self.tracks[index];
        // The newest sample's decode time: the open one's, or, while the
        // track's first samples wait for sharing one, theirs (#716). A
        // derived lead-in has been let go above.
        let newest = match track.open {
            Some(open) => Some(open.dts),
            None if !track.lead.is_empty() => track.first_dts,
            None => None,
        };
        if let Some(newest) = newest {
            // A decode time that does not advance would close the held
            // sample at a duration of zero: every frame of a producer that
            // stamps nothing (`pts` ZERO throughout) shown at one instant.
            // That is refused, not written (review 1043). A derived decode
            // time always advances.
            let decode = if dts.is_some() && !derives { dts } else { pts };
            if dts_ticks == newest {
                // But the track's first samples may share one: those a
                // reordered stream decodes before its first frame is shown,
                // which a demuxer that counts from zero clamps at zero, and
                // the one decoded at zero (#716). Each after the first is
                // shown later than that, which no frame of the producer
                // above is.
                let held = track.lead.len() + usize::from(track.open.is_some());
                if track.first_dts == Some(newest) && pts_ticks > newest && held < MAX_TIED_RUN {
                    let track = &mut self.tracks[index];
                    if let Some(open) = track.open.take() {
                        // The first of them: its bytes are the first in
                        // `open_bytes`, where the held samples' begin.
                        track.lead.push(LeadSample {
                            pts: open.dts + i64::from(open.cts),
                            sync: open.sync,
                            stated: open.stated,
                            len: open.len,
                        });
                    }
                    track.states_dts |= dts.is_some();
                    self.hold_lead(index, pts_ticks, is_sync, stated);
                    return Ok(());
                }
                return Err(Error::Element(format!(
                    "mp4mux: two samples on track {track_id} decode at {decode}. Each \
                     sample's duration is the gap to the next one's decode time, so a \
                     stream must state when each of its buffers is due"
                )));
            }
            if dts_ticks < newest {
                return Err(Error::Element(format!(
                    "mp4mux: track {track_id}'s decode time went back, to {decode}. A \
                     stream that reorders its frames (B-frames) must state its decode \
                     times, or, when it states none, be H.264 with an SPS that says how \
                     deep it reorders (max_num_reorder_frames)"
                )));
            }
            if track.open.is_none() {
                // The first decode time past the one the track's first
                // samples share: they are decoded back from it (#716).
                let times = self.tied_lead_in(index, Some(dts_ticks));
                self.release_lead(index, times, Some(dts_ticks))?;
            }
            let open = self.tracks[index]
                .open
                .expect("a sample is open once the lead-in is let go");
            let gap = dts_ticks.abs_diff(open.dts);
            let duration = u32::try_from(gap).map_err(|_| {
                Error::Element(format!(
                    "mp4mux: a gap of {gap} ticks on track {track_id} does not fit a sample \
                     duration"
                ))
            })?;
            self.write_open(index, duration)?;
        }

        let len = self.scratch.len();
        let track = &mut self.tracks[index];
        std::mem::swap(&mut track.open_bytes, &mut self.scratch);
        track.open = Some(OpenSample {
            dts: dts_ticks,
            cts,
            sync: is_sync,
            stated,
            len,
        });
        track.states_dts |= dts.is_some();
        if derived.is_some() {
            track.derived = derived;
        }
        track.place(dts_ticks, pts_ticks);
        self.count(index, len, is_sync);
        Ok(())
    }

    /// Hold the sample in `scratch` back as one of track `index`'s first
    /// samples, its decode time not yet known (#717, #716).
    fn hold_lead(&mut self, index: usize, pts: i64, sync: bool, stated: ClockTime) {
        let len = self.scratch.len();
        let track = &mut self.tracks[index];
        track.open_bytes.extend_from_slice(&self.scratch);
        track.lead.push(LeadSample {
            pts,
            sync,
            stated,
            len,
        });
        self.count(index, len, sync);
    }

    /// The decode times of track `index`'s first samples, which stated the
    /// one time they share (#716): back from `next`, the decode time of the
    /// sample after them, or, once the stream has ended, the last of them
    /// at the time they share ([`reorder::tied_lead_in`], which
    /// `FMp4Writer` gives the same samples, #886). Each is decoded its
    /// stated duration (else the track's fallback) before the one after it,
    /// and none later than the time they share. `Mp4Demux` stamps each
    /// sample with its own `stts` delta, so for its input these are the
    /// decode times it clamped.
    fn tied_lead_in(&self, index: usize, next: Option<i64>) -> [i64; MAX_TIED_RUN] {
        let track = &self.tracks[index];
        let lasts = track.lead.iter().map(|lead| {
            let stated = lead
                .stated
                .to_option()
                .map(|d| ticks(d.nanos(), track.timescale));
            stated
                .filter(|&d| d > 0)
                .map_or(i64::from(track.fallback_duration), |d| {
                    d.min(u64::from(u32::MAX)) as i64
                })
        });
        reorder::tied_lead_in(track.first_dts.unwrap_or(0), lasts, next)
    }

    /// Give track `index`'s first samples, held in its `lead`, the decode
    /// times `decode` gives, in order: a derived lead-in's (#717), or those
    /// of a run that stated one (#716). Each sample but the last is written,
    /// the one after it saying how long it is, and the last is opened, for
    /// the next sample — decoded at `next`, if one has come — or `finish`
    /// to close. Every offset and duration, the last one's up to `next`
    /// included, is checked before any is written, so a refusal changes
    /// nothing.
    fn release_lead(
        &mut self,
        index: usize,
        decode: impl IntoIterator<Item = i64>,
        next: Option<i64>,
    ) -> Result<()> {
        let track = &self.tracks[index];
        if track.lead.is_empty() {
            return Ok(());
        }
        // Each one's decode time, offset, and the duration of the one
        // before it.
        let mut times = [(0i64, 0i32, 0u32); MAX_TIED_RUN];
        let mut before = None;
        let mut fits = true;
        for ((time, lead), dts) in times.iter_mut().zip(&track.lead).zip(decode) {
            let cts = lead
                .pts
                .checked_sub(dts)
                .and_then(|cts| i32::try_from(cts).ok());
            let gap = before.map_or(Some(0), |before| u32::try_from(dts - before).ok());
            let (Some(cts), Some(gap)) = (cts, gap) else {
                fits = false;
                break;
            };
            before = Some(dts);
            *time = (dts, cts, gap);
        }
        if let (Some(last), Some(next)) = (before, next) {
            fits &= u32::try_from(next - last).is_ok();
        }
        if !fits {
            return Err(Error::Element(format!(
                "mp4mux: the first samples on track {} cannot be written: one is presented \
                 too far from its decode time for a sample's offset, or they decode too far \
                 apart for a sample's duration",
                index + 1
            )));
        }
        // They are the track's first samples: none is open before them.
        debug_assert!(track.open.is_none());
        let track = &mut self.tracks[index];
        let lead = std::mem::take(&mut track.lead);
        // The time a tied run stated gives way to the first of theirs.
        track.first_dts = None;
        for (k, (lead, &(dts, cts, gap))) in lead.iter().zip(&times).enumerate() {
            if k > 0 {
                self.write_open(index, gap)?;
            }
            let track = &mut self.tracks[index];
            track.open = Some(OpenSample {
                dts,
                cts,
                sync: lead.sync,
                stated: lead.stated,
                len: lead.len,
            });
            track.place(dts, lead.pts);
        }
        Ok(())
    }

    /// Count a sample taken on track `index`.
    fn count(&mut self, index: usize, len: usize, sync: bool) {
        self.stats.samples_written += 1;
        self.stats.bytes_written += len as u64;
        if sync {
            self.stats.keyframes += 1;
        }
        if self.tracks[index].video {
            self.stats.video_samples += 1;
        } else {
            self.stats.audio_samples += 1;
        }
    }

    /// Write track `index`'s open sample, `duration` ticks long.
    fn write_open(&mut self, index: usize, duration: u32) -> Result<()> {
        let track = &mut self.tracks[index];
        let Some(open) = track.open.take() else {
            return Ok(());
        };
        // The sample used to be a fresh `Bytes` copy of the caller's slice
        // — and for H.264 a copy of a `Vec` the AVCC conversion had just
        // made: two allocations the size of the sample, per sample (#381).
        let sample = Mp4Sample {
            // The crate writes the duration and not this: a derived decode
            // time before zero cannot reach the file through it.
            start_time: u64::try_from(open.dts).unwrap_or(0),
            duration,
            rendering_offset: open.cts,
            is_sync: open.sync,
            bytes: track.open_bytes.split_to(open.len).freeze(),
        };
        let written = self.writer.write_sample(index as u32 + 1, &sample);
        // Let go before anything else: it is what gives `open_bytes` its
        // storage back.
        drop(sample);
        written.map_err(|e| Error::Config(format!("Failed to write sample: {}", e)))?;
        track.last_duration = duration;
        let end = open.dts + i64::from(open.cts) + i64::from(duration);
        track.presented_end = track.presented_end.max(end);
        Ok(())
    }

    /// How long track `index`'s last sample lasts: what it said, else what
    /// the one before it lasted, else the track's fallback.
    fn last_duration(&self, index: usize) -> u32 {
        let track = &self.tracks[index];
        let stated = track
            .open
            .map(|open| open.stated)
            .filter(|d| d.is_some() && *d > ClockTime::ZERO);
        if let Some(stated) = stated {
            return ticks(stated.nanos(), track.timescale).min(u64::from(u32::MAX)) as u32;
        }
        if track.last_duration > 0 {
            return track.last_duration;
        }
        track.fallback_duration
    }

    /// Write an H.264 access unit given in Annex-B form: each start
    /// code becomes the 4-byte length MP4 stores, as
    /// [`annex_b_to_avcc`](crate::codec::annexb::annex_b_to_avcc) would make
    /// it, without the sample existing anywhere but on its way to the file.
    /// Times as [`write_sample`](Self::write_sample).
    pub fn write_video_sample_annex_b(
        &mut self,
        track_id: u32,
        access_unit: &[u8],
        pts: ClockTime,
        dts: ClockTime,
        duration: ClockTime,
        is_keyframe: bool,
    ) -> Result<()> {
        self.scratch.clear();
        for nal in crate::codec::annexb::nal_units(access_unit) {
            self.scratch
                .extend_from_slice(&(nal.data.len() as u32).to_be_bytes());
            self.scratch.extend_from_slice(nal.data);
        }
        self.take_scratch(track_id, pts, dts, duration, is_keyframe)
    }

    /// Write a video sample already in the form MP4 stores. Times as
    /// [`write_sample`](Self::write_sample).
    pub fn write_video_sample(
        &mut self,
        track_id: u32,
        data: &[u8],
        pts: ClockTime,
        dts: ClockTime,
        duration: ClockTime,
        is_keyframe: bool,
    ) -> Result<()> {
        self.write_sample(track_id, data, pts, dts, duration, is_keyframe)
    }

    /// Write an audio sample, decoded when it is presented and always a
    /// sync point. Times as [`write_sample`](Self::write_sample).
    pub fn write_audio_sample(
        &mut self,
        track_id: u32,
        data: &[u8],
        pts: ClockTime,
        duration: ClockTime,
    ) -> Result<()> {
        self.write_sample(track_id, data, pts, pts, duration, true)
    }

    /// Get muxer statistics: the samples taken, those not yet written
    /// included — the newest of each track, which is written once the next
    /// one or `finish` says how long it is, and the first samples of a
    /// track whose decode times are derived (#717), or that share the
    /// decode time they state (#716), while those wait.
    pub fn stats(&self) -> &Mp4MuxStats {
        &self.stats
    }

    /// Finalize the MP4 file.
    ///
    /// This writes each track's last sample and the moov box.
    /// The muxer cannot be used after calling this method.
    pub fn finish(mut self) -> Result<W> {
        for index in 0..self.tracks.len() {
            // A stream that ended within its reorder depth: its lead-in is
            // decoded before the earliest frame it has (#717). One that
            // ended while its first samples shared a decode time: they are
            // decoded back from it, the last of them at it (#716).
            let track = &self.tracks[index];
            match track.derived {
                Some(clock) => self.release_lead(index, clock.lead_in(), None)?,
                None if !track.lead.is_empty() => {
                    let times = self.tied_lead_in(index, None);
                    self.release_lead(index, times, None)?;
                }
                None => {}
            }
            let duration = self.last_duration(index);
            self.write_open(index, duration)?;
        }
        let edits: Vec<Option<TrackEdit>> = self
            .tracks
            .iter()
            .map(|track| {
                let first = track.first_dts?;
                let media_time = u64::try_from(track.earliest_pts - first)
                    .ok()
                    .filter(|&start| start > 0)?;
                Some(TrackEdit {
                    media_time,
                    span: u64::try_from(track.presented_end - track.earliest_pts).ok()?,
                    timescale: track.timescale,
                })
            })
            .collect();
        self.hold.store(true, Ordering::Relaxed);
        self.writer
            .write_end()
            .map_err(|e| Error::Config(format!("Failed to finalize MP4: {}", e)))?;
        self.writer
            .into_writer()
            .release(&edits)
            .map_err(|e| Error::Config(format!("Failed to finalize MP4: {e}")))
    }
}

impl<W: Write + Seek> std::fmt::Debug for Mp4Mux<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mp4Mux")
            .field("stats", &self.stats)
            .field("tracks", &self.tracks.len())
            .finish()
    }
}

// ============================================================================
// MP4 File Sink Element
// ============================================================================

use crate::element::{ConsumeContext, Sink};
use crate::format::{MediaFormat, VideoCodec};
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

/// The H.264 track [`Mp4FileSink`] and [`Mp4MuxTransform`] write: set up
/// from the first keyframe — its parameter sets, unless given, and its
/// picture size from `Metadata::coded_video_dims`, which every encoder and
/// container demuxer in the tree stamps (#590: the size was taken at
/// construction, and a 2560×1440 stream was written as whatever the
/// constructor said) — and timed by each access unit's own PTS and DTS
/// (#554: by a frame count at a fixed whole-millisecond duration), or for a
/// stream that states no DTS, decode times derived from its SPS (#650).
struct H264Track<W: Write + Seek> {
    muxer: Option<Mp4Mux<W>>,
    track: u32,
    frames: u64,
    /// What came before the first keyframe, and was not written.
    skipped: u64,
}

impl<W: Write + Seek> H264Track<W> {
    fn new() -> Self {
        Self {
            muxer: None,
            track: 0,
            frames: 0,
            skipped: 0,
        }
    }

    /// Write `buffer`, an Annex-B access unit. `open` makes what the file
    /// is written to, once there is a keyframe to begin it with.
    ///
    /// A buffer whose `Metadata::format` states another video codec is
    /// refused: caps of any (an MPEG-TS demuxer's) let such a stream
    /// through, and it was dropped buffer by buffer while the track waited
    /// for an H.264 SPS that never came (#715).
    fn take(
        &mut self,
        buffer: &Buffer,
        codec_data: (&Option<Vec<u8>>, &Option<Vec<u8>>),
        what: &str,
        open: impl FnOnce() -> Result<W>,
    ) -> Result<()> {
        let data = buffer.as_bytes();
        let meta = buffer.metadata();
        match meta.format {
            Some(MediaFormat::Video(VideoCodec::H265)) => {
                return Err(Error::Element(format!(
                    "{what}: H.265 cannot be written to MP4: the writer cannot write an \
                     hvcC record (the `mp4` crate writes one byte, without the parameter \
                     sets), so no reader could open the file (#715). TsMuxElement writes H.265"
                )));
            }
            Some(MediaFormat::Video(codec)) if codec != VideoCodec::H264 => {
                return Err(Error::Element(format!(
                    "{what}: the stream is {codec:?}, and this element writes H.264 only"
                )));
            }
            _ => {}
        }
        let keyframe = meta.is_keyframe() || crate::codec::annexb::has_idr(data);
        if self.muxer.is_none() {
            if !keyframe {
                self.skipped += 1;
                tracing::debug!("{what}: waiting for a keyframe");
                return Ok(());
            }
            let (sps, pps) = match codec_data {
                (Some(sps), Some(pps)) => (sps.clone(), pps.clone()),
                _ => match crate::codec::annexb::extract_param_sets(data) {
                    (Some(sps), Some(pps)) => (sps, pps),
                    _ => {
                        self.skipped += 1;
                        tracing::debug!("{what}: waiting for a keyframe with SPS and PPS");
                        return Ok(());
                    }
                },
            };
            // Metadata first; the SPS for a producer that stamps no
            // geometry, as the MPEG-TS demuxer does.
            let Some((width, height)) = meta
                .coded_video_dims()
                .or_else(|| crate::codec::h264::sps_picture_size(&sps))
            else {
                return Err(Error::Element(format!(
                    "{what}: the H.264 stream states its picture size neither in \
                     Metadata::coded_video_dims nor in a readable SPS"
                )));
            };
            let size = |n: u32| {
                u16::try_from(n).map_err(|_| {
                    Error::Element(format!("{what}: a {width}x{height} picture is too large"))
                })
            };
            // Sized before the file is opened, so a refused stream leaves
            // no empty file behind.
            let (width_px, height_px) = (size(width)?, size(height)?);
            let mut muxer = Mp4Mux::new(open()?, Mp4MuxConfig::h264())?;
            self.track = muxer
                .add_video_track(Mp4VideoTrackConfig::h264(width_px, height_px, &sps, &pps))?;
            self.muxer = Some(muxer);
            tracing::info!("{what}: H.264 {width}x{height}");
        }
        let muxer = self.muxer.as_mut().expect("set up above");
        // Annex-B in, the length-prefixed form MP4 stores out — converted
        // on the way to the file. The DTS goes as stated, `NONE` included:
        // the muxer derives decode times for a stream that states none
        // (Matroska), which the PTS in its place hid (#650).
        muxer.write_video_sample_annex_b(
            self.track,
            data,
            meta.pts,
            meta.dts,
            meta.duration,
            keyframe,
        )?;
        self.frames += 1;
        Ok(())
    }

    /// Write the last sample and the `moov`; `None` if nothing was written.
    fn finish(&mut self) -> Result<Option<W>> {
        self.muxer.take().map(Mp4Mux::finish).transpose()
    }
}

/// Configuration for the MP4 file sink.
///
/// It holds no picture size, frame rate or timing (#554, #590): the stream
/// states them.
#[derive(Debug, Clone, Default)]
pub struct Mp4FileSinkConfig {
    /// H.264 SPS data (extracted from first keyframe if not provided).
    pub sps: Option<Vec<u8>>,
    /// H.264 PPS data (extracted from first keyframe if not provided).
    pub pps: Option<Vec<u8>>,
}

impl Mp4FileSinkConfig {
    /// Create a new MP4 file sink configuration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the H.264 SPS and PPS: each NAL unit whole, its header byte
    /// (`0x67`, `0x68`) first and no start code, as
    /// [`annexb::extract_param_sets`](crate::codec::annexb::extract_param_sets)
    /// returns them. The SPS is read for the picture size when the stream
    /// states none, and for how far the stream reorders.
    pub fn with_codec_data(mut self, sps: Vec<u8>, pps: Vec<u8>) -> Self {
        self.sps = Some(sps);
        self.pps = Some(pps);
        self
    }
}

/// MP4 file sink element for H.264 video.
///
/// This element writes H.264 encoded video frames to an MP4 file. The file
/// begins at the first keyframe; its parameter sets come from that keyframe
/// unless given, and its picture size from that buffer's
/// `Metadata::coded_video_dims` (else its SPS; an error with neither).
/// Each frame is timed by its own PTS and DTS, so a dropped frame leaves
/// its gap and a B-frame stream is presented in order. A stream that
/// states no DTS — Matroska input — is given decode times from the reorder
/// depth its SPS states (see [`Mp4Mux::write_sample`]).
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::mux::{Mp4FileSink, Mp4FileSinkConfig};
///
/// let sink = Mp4FileSink::new("output.mp4", Mp4FileSinkConfig::new())?;
///
/// // Use in pipeline
/// pipeline.add_sink("mp4sink", sink);
/// ```
pub struct Mp4FileSink {
    path: PathBuf,
    config: Mp4FileSinkConfig,
    track: H264Track<BufWriter<File>>,
}

impl Mp4FileSink {
    /// Create a new MP4 file sink. The file is created at the first
    /// keyframe.
    pub fn new<P: AsRef<Path>>(path: P, config: Mp4FileSinkConfig) -> Result<Self> {
        Ok(Self {
            path: path.as_ref().to_path_buf(),
            config,
            track: H264Track::new(),
        })
    }

    /// Get the number of frames written.
    pub fn frame_count(&self) -> u64 {
        self.track.frames
    }

    /// Finalize and close the MP4 file.
    ///
    /// In a pipeline this happens by itself: the executor calls
    /// [`Sink::finish`] at EOS. This `self`-consuming form is for the
    /// standalone muxer.
    pub fn finish(mut self) -> Result<()> {
        self.finalize()
    }

    /// The finalization both the trait hook and [`finish`](Self::finish)
    /// share. Idempotent — the muxer is taken, so a second call does nothing,
    /// which is what lets `Drop` stay a backstop for an aborted pipeline.
    fn finalize(&mut self) -> Result<()> {
        if self.track.finish()?.is_some() {
            tracing::info!(
                "MP4 file finalized: {} frames written to {:?} ({} before the first \
                 keyframe left out)",
                self.track.frames,
                self.path,
                self.track.skipped
            );
        }
        Ok(())
    }
}

impl Sink for Mp4FileSink {
    fn input_media_caps(&self) -> crate::format::ElementMediaCaps {
        // Accept H.264 encoded video
        use crate::format::{ElementMediaCaps, FormatCaps, FormatMemoryCap, MemoryCaps};

        ElementMediaCaps::new(vec![FormatMemoryCap::new(
            FormatCaps::Video(VideoCodec::H264),
            MemoryCaps::cpu_only(),
        )])
    }

    fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
        let path = &self.path;
        self.track.take(
            ctx.buffer(),
            (&self.config.sps, &self.config.pps),
            "mp4filesink",
            || Ok(BufWriter::new(File::create(path)?)),
        )?;
        if self.track.frames > 0 && self.track.frames.is_multiple_of(30) {
            tracing::debug!("MP4: {} frames written", self.track.frames);
        }
        Ok(())
    }

    /// Write the `moov` atom (#221).
    ///
    /// A fragmented-out MP4 is unplayable, so this runs whatever the reason —
    /// an error mid-stream still leaves a file describing what was written.
    fn finish(&mut self, _reason: crate::pipeline::EndReason) -> Result<()> {
        self.finalize()
    }
}

/// Last-resort finalization.
///
/// #221 moved the real one into [`Sink::finish`], where a failure reaches the
/// bus instead of a log line. This stays because `abort()` kills the task
/// outright and a `start()` that fails after spawning drops the element
/// (#623) — no hook runs on either — and an MP4 whose `moov` was never
/// written is not a file at all.
impl Drop for Mp4FileSink {
    fn drop(&mut self) {
        if let Err(e) = self.track.finish() {
            tracing::error!("Failed to finalize MP4 file: {}", e);
        }
    }
}

impl std::fmt::Debug for Mp4FileSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mp4FileSink")
            .field("path", &self.path)
            .field("config", &self.config)
            .field("frame_count", &self.track.frames)
            .field("skipped", &self.track.skipped)
            .field("initialized", &self.track.muxer.is_some())
            .finish()
    }
}

// ============================================================================
// MP4 Mux Transform Element
// ============================================================================

use crate::buffer::{Buffer, MemoryHandle};
use crate::element::{Output, Transform};
use crate::event::Event;
use crate::memory::SharedArena;
use crate::metadata::Metadata;
use std::io::Cursor;

/// Configuration for the MP4 mux transform.
///
/// It holds no picture size, frame rate or timing (#554, #590): the stream
/// states them.
#[derive(Debug, Clone, Default)]
pub struct Mp4MuxTransformConfig {
    /// H.264 SPS data (extracted from first keyframe if not provided).
    pub sps: Option<Vec<u8>>,
    /// H.264 PPS data (extracted from first keyframe if not provided).
    pub pps: Option<Vec<u8>>,
}

impl Mp4MuxTransformConfig {
    /// Create a new MP4 mux transform configuration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the H.264 SPS and PPS: each NAL unit whole, its header byte
    /// (`0x67`, `0x68`) first and no start code, as
    /// [`annexb::extract_param_sets`](crate::codec::annexb::extract_param_sets)
    /// returns them. The SPS is read for the picture size when the stream
    /// states none, and for how far the stream reorders.
    pub fn with_codec_data(mut self, sps: Vec<u8>, pps: Vec<u8>) -> Self {
        self.sps = Some(sps);
        self.pps = Some(pps);
        self
    }
}

/// MP4 mux transform element for H.264 video.
///
/// This element muxes H.264 encoded video frames into MP4 container format.
/// Unlike `Mp4FileSink`, this element does NOT write to disk - it outputs
/// the MP4 data as buffers that can be sent to any sink (file, network, etc.).
/// Its track is set up and timed as `Mp4FileSink`'s is.
///
/// **Important**: MP4 format requires seeking, so this element buffers all
/// input frames in memory and outputs the complete MP4 file on `flush()`.
/// For streaming use cases, consider using fragmented MP4 (fMP4) or MPEG-TS.
///
/// A flushing seek starts the file over: it holds what follows the seek. Once
/// the file has gone out, at the end of the stream, there is no second one,
/// and the frames of a seek back from there are dropped with a warning.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::mux::{Mp4MuxTransform, Mp4MuxTransformConfig};
/// use parallax::elements::io::FileSink;
///
/// let mux = Mp4MuxTransform::new(Mp4MuxTransformConfig::new());
/// let sink = FileSink::new("output.mp4");
///
/// // Pipeline: ... -> H264Encoder -> Mp4MuxTransform -> FileSink
/// ```
pub struct Mp4MuxTransform {
    config: Mp4MuxTransformConfig,
    track: H264Track<Cursor<Vec<u8>>>,
    /// The file has gone out, at an end of the stream. There is one per
    /// element: a second would be appended to it by whatever writes them.
    handed_out: bool,
    /// Frames that came after that have been warned about.
    warned_late: bool,
}

impl Mp4MuxTransform {
    /// Create a new MP4 mux transform.
    pub fn new(config: Mp4MuxTransformConfig) -> Self {
        Self {
            config,
            track: H264Track::new(),
            handed_out: false,
            warned_late: false,
        }
    }

    /// Get the number of frames muxed.
    pub fn frame_count(&self) -> u64 {
        self.track.frames
    }
}

impl Transform for Mp4MuxTransform {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        if self.handed_out {
            if !std::mem::replace(&mut self.warned_late, true) {
                tracing::warn!(
                    "MP4 mux: the file went out at the end of the stream; the frames of a \
                     seek back from there are dropped"
                );
            }
            return Ok(Output::none());
        }
        self.track.take(
            &buffer,
            (&self.config.sps, &self.config.pps),
            "mp4mux",
            || Ok(Cursor::new(Vec::with_capacity(1024 * 1024))),
        )?;
        if self.track.frames > 0 && self.track.frames.is_multiple_of(30) {
            tracing::debug!("MP4 mux: {} frames buffered", self.track.frames);
        }

        // Don't output anything during processing - MP4 requires all data for moov
        Ok(Output::none())
    }

    /// A flushing seek starts the file over, so it holds what follows the
    /// seek (#832) — unless it has already gone out.
    fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
        if matches!(event, Event::FlushStart) && !self.handed_out {
            self.track = H264Track::new();
        }
        Some(event)
    }

    /// The file: its `moov` can be written once every frame has come.
    fn flush(&mut self) -> Result<Output> {
        if self.handed_out {
            return Ok(Output::none());
        }
        let file = self.finished_file()?;
        self.handed_out = file.is_some();
        Ok(file.into())
    }

    fn input_media_caps(&self) -> crate::format::ElementMediaCaps {
        // Accept H.264 encoded video
        use crate::format::{ElementMediaCaps, FormatCaps, FormatMemoryCap, MemoryCaps};

        ElementMediaCaps::new(vec![FormatMemoryCap::new(
            FormatCaps::Video(VideoCodec::H264),
            MemoryCaps::cpu_only(),
        )])
    }

    fn output_media_caps(&self) -> crate::format::ElementMediaCaps {
        // Output MP4 as raw bytes (container format)
        use crate::format::{ElementMediaCaps, FormatCaps, FormatMemoryCap, MemoryCaps};

        ElementMediaCaps::new(vec![FormatMemoryCap::new(
            FormatCaps::Bytes,
            MemoryCaps::cpu_only(),
        )])
    }
}

impl Mp4MuxTransform {
    /// The track closed and in one buffer; `None` if no frame was written.
    fn finished_file(&mut self) -> Result<Option<Buffer>> {
        let Some(cursor) = self.track.finish()? else {
            tracing::warn!("MP4 mux: no muxer initialized, no output");
            return Ok(None);
        };
        let mp4_data = cursor.into_inner();

        tracing::info!(
            "MP4 mux: finalized {} frames, {} bytes ({} before the first keyframe left out)",
            self.track.frames,
            mp4_data.len(),
            self.track.skipped
        );

        if mp4_data.is_empty() {
            return Ok(None);
        }

        // Deliberately a bare one-slot arena rather than an `OutputArena`
        // (#91): it is sized to the finalized MP4 and acquired immediately,
        // so `PoolExhausted` is unreachable — and routing a whole-file
        // output through the executor's shed path would silently truncate
        // the file, which is far worse than failing.
        let arena = SharedArena::new(mp4_data.len(), 1)
            .map_err(|e| Error::AllocationFailed(format!("Failed to create arena: {}", e)))?;

        let mut slot = arena.acquire().ok_or(Error::PoolExhausted)?;

        slot.data_mut()[..mp4_data.len()].copy_from_slice(&mp4_data);

        let handle = MemoryHandle::with_len(slot, mp4_data.len());
        Ok(Some(Buffer::new(handle, Metadata::new())))
    }
}

impl std::fmt::Debug for Mp4MuxTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mp4MuxTransform")
            .field("config", &self.config)
            .field("frame_count", &self.track.frames)
            .field("skipped", &self.track.skipped)
            .field("initialized", &self.track.muxer.is_some())
            .field("handed_out", &self.handed_out)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_mp4_mux_config_default() {
        let config = Mp4MuxConfig::default();
        assert_eq!(config.major_brand, "isom");
        assert_eq!(config.timescale, 90_000);
    }

    #[test]
    fn test_mp4_mux_create() {
        let buffer = Cursor::new(Vec::new());
        let mux = Mp4Mux::new(buffer, Mp4MuxConfig::default());
        assert!(mux.is_ok());
    }

    /// An access unit written from Annex-B is the file it was when the
    /// caller converted it first — and samples of every size, larger and
    /// smaller than the one before, come out whole from a scratch that is
    /// taken back between them.
    #[test]
    fn an_annex_b_sample_is_written_as_its_avcc_form_was() {
        let unit = |n: usize| {
            // What an encoder does not send, and a sink is handed all the
            // same: the two ways of writing must agree on these too.
            match n {
                // Nothing at all, and bytes with no start code in them.
                36 => return Vec::new(),
                37 => return vec![0x41, 0x9a, 0x02, 0x03],
                // Zeros after the last unit, and a start code with nothing
                // behind it.
                38 => return vec![0, 0, 1, 0x41, 0x9a, 0x80, 0, 0, 0],
                39 => return vec![0, 0, 0, 1, 0x41, 0x9a, 0x80, 0, 0, 0, 1],
                _ => {}
            }
            // Start codes of both lengths.
            let mut unit = vec![0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1f, 0, 0, 1, 0x68, 0xce];
            unit.extend_from_slice(&[0, 0, 0, 1, if n.is_multiple_of(5) { 0x65 } else { 0x41 }]);
            // Never a start code; a different length every time.
            unit.extend((0..(n * 7919) % 9000 + 3).map(|i| 0x80 | (i as u8 & 0x3f)));
            unit
        };
        let write = |annex_b: bool| {
            let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
            let track = mux
                .add_video_track(Mp4VideoTrackConfig::h264(
                    64,
                    48,
                    &[0x67, 0x42, 0x00, 0x1f],
                    &[0x68, 0xce],
                ))
                .unwrap();
            for n in 0..40usize {
                let (unit, key) = (unit(n), n.is_multiple_of(5));
                let (pts, frame) = (
                    ClockTime::from_millis(n as u64 * 40),
                    ClockTime::from_millis(40),
                );
                if annex_b {
                    mux.write_video_sample_annex_b(track, &unit, pts, pts, frame, key)
                        .unwrap();
                } else {
                    let avcc = crate::codec::annexb::annex_b_to_avcc(&unit);
                    mux.write_video_sample(track, &avcc, pts, pts, frame, key)
                        .unwrap();
                }
            }
            assert_eq!(mux.stats().video_samples, 40);
            mux.finish().unwrap().into_inner()
        };
        let (direct, converted) = (write(true), write(false));
        assert!(direct.len() > 40 * 3);
        assert_eq!(direct, converted);
    }

    #[test]
    fn test_video_track_config_h264() {
        let config = Mp4VideoTrackConfig::h264(1920, 1080, &[0, 1, 2], &[3, 4, 5]);
        assert_eq!(config.width, 1920);
        assert_eq!(config.height, 1080);
        match config.codec {
            VideoCodecConfig::H264 { sps, pps } => {
                assert_eq!(sps, vec![0, 1, 2]);
                assert_eq!(pps, vec![3, 4, 5]);
            }
            _ => panic!("Expected H264 codec"),
        }
    }

    #[test]
    fn test_audio_track_config_aac() {
        let config = Mp4AudioTrackConfig::aac(44100, 2);
        assert_eq!(config.sample_rate, 44100);
        assert_eq!(config.channels, 2);
    }

    #[test]
    fn test_mp4_mux_transform_config() {
        let config = Mp4MuxTransformConfig::new().with_codec_data(vec![1, 2, 3], vec![4, 5, 6]);
        assert_eq!(config.sps, Some(vec![1, 2, 3]));
        assert_eq!(config.pps, Some(vec![4, 5, 6]));
    }

    /// An access unit in Annex-B, stamped as an encoder stamps it.
    fn access_unit(key: bool, pts_ms: u64, dts_ms: u64) -> Buffer {
        unit_with_sps(
            &[0x67, 0x42, 0x00, 0x1f],
            key,
            ClockTime::from_millis(pts_ms),
            ClockTime::from_millis(dts_ms),
        )
    }

    /// An access unit in Annex-B, a keyframe opening with `sps`.
    fn unit_with_sps(sps: &[u8], key: bool, pts: ClockTime, dts: ClockTime) -> Buffer {
        let mut data = Vec::new();
        if key {
            data.extend_from_slice(&[0, 0, 0, 1]);
            data.extend_from_slice(sps);
            data.extend_from_slice(&[0, 0, 0, 1, 0x68, 0xce, 0, 0, 0, 1, 0x65]);
        } else {
            data.extend_from_slice(&[0, 0, 0, 1, 0x41]);
        }
        data.extend((0..200).map(|i| 0x80 | (i as u8 & 0x3f)));
        let arena = SharedArena::new(data.len(), 1).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..data.len()].copy_from_slice(&data);
        let mut meta = Metadata::from_pts(pts);
        meta.dts = dts;
        meta.set_coded_video_dims(crate::format::VideoCodec::H264, 2560, 1440);
        if key {
            meta = meta.keyframe();
        }
        Buffer::new(MemoryHandle::with_len(slot, data.len()), meta)
    }

    /// ffmpeg/libx264's SPS for 1920x1080, cropped from 68 macroblock rows,
    /// with two B-frames and a pyramid: `max_num_reorder_frames` is 2.
    const X264_SPS: [u8; 27] = [
        0x67, 0x64, 0x00, 0x28, 0xac, 0xd9, 0x40, 0x78, 0x02, 0x27, 0xe5, 0xc0, 0x44, 0x00, 0x00,
        0x03, 0x00, 0x04, 0x00, 0x00, 0x03, 0x00, 0xc8, 0x3c, 0x60, 0xc6, 0x58,
    ];

    /// Every sample of `track` in `bytes`: (decode time, duration,
    /// presentation offset) in the track's ticks.
    fn samples(bytes: &[u8], track: u32) -> Vec<(u64, u32, i32)> {
        let mut reader = mp4::Mp4Reader::read_header(Cursor::new(bytes), bytes.len() as u64)
            .expect("a readable MP4");
        let count = reader.sample_count(track).unwrap();
        (1..=count)
            .map(|id| {
                let sample = reader.read_sample(track, id).unwrap().unwrap();
                (sample.start_time, sample.duration, sample.rendering_offset)
            })
            .collect()
    }

    /// The file is timed by the stream and sized by it (#554, #590).
    ///
    /// Frames 40 ms apart, decoded in the order I P B B, then one dropped:
    /// each sample lasts until the next one's decode time, at 90 kHz, and
    /// its presentation is offset from its decode time. The track was
    /// counted in whole milliseconds from a frame count at a fixed 30 fps,
    /// so every sample lasted 33 ms, the gap closed up and the B-frames
    /// were presented in decode order; and its size was the constructor's.
    #[test]
    fn the_file_is_timed_and_sized_by_the_stream() {
        let mut mux = Mp4MuxTransform::new(Mp4MuxTransformConfig::new());
        // (keyframe, pts, dts) in milliseconds; 160 ms is missing.
        let frames = [
            (true, 80, 0),
            (false, 200, 40),
            (false, 120, 80),
            (false, 160, 120),
            (false, 280, 200),
            (false, 320, 240),
        ];
        for (key, pts, dts) in frames {
            let mut unit = access_unit(key, pts, dts);
            if dts == 240 {
                // Not the 40 ms the samples before it last: the last
                // sample takes the duration it states.
                unit.metadata_mut().duration = ClockTime::from_millis(20);
            }
            assert!(mux.transform(unit).unwrap().is_empty());
        }
        let file = mux.flush().unwrap().into_iter().next().expect("the file");
        let bytes = file.as_bytes().to_vec();

        let mut reader = mp4::Mp4Reader::read_header(Cursor::new(&bytes), bytes.len() as u64)
            .expect("a readable MP4");
        let track = reader.tracks().get(&1).expect("the video track");
        assert_eq!((track.width(), track.height()), (2560, 1440));
        assert_eq!(track.timescale(), 90_000);

        let got: Vec<(u64, u32, i32)> = (1..=frames.len() as u32)
            .map(|id| {
                let sample = reader.read_sample(1, id).unwrap().unwrap();
                (sample.start_time, sample.duration, sample.rendering_offset)
            })
            .collect();
        // (decode time, duration, presentation offset) in 90 kHz ticks.
        assert_eq!(
            got,
            [
                (0, 3_600, 7_200),
                (3_600, 3_600, 14_400),
                (7_200, 3_600, 3_600),
                (10_800, 7_200, 3_600),
                (18_000, 3_600, 7_200),
                (21_600, 1_800, 7_200),
            ]
        );
    }

    /// The header lasts as long as the samples do (#554, before review).
    /// The `mp4` crate adds each sample's duration to `mvhd`/`tkhd` in the
    /// movie's timescale, rounding down: counted in milliseconds, a 30 fps
    /// frame of 3000 ticks was 33 ms, and the header ran 1 % short.
    #[test]
    fn the_header_lasts_as_long_as_the_samples() {
        let mut mux = Mp4MuxTransform::new(Mp4MuxTransformConfig::new());
        let frames = 30u64;
        for n in 0..frames {
            let at = ClockTime::from_nanos(n * 1_000_000_000 / 30);
            let mut unit = access_unit(n == 0, 0, 0);
            let meta = unit.metadata_mut();
            meta.pts = at;
            meta.dts = at;
            meta.duration = ClockTime::from_nanos(1_000_000_000 / 30);
            assert!(mux.transform(unit).unwrap().is_empty());
        }
        let file = mux.flush().unwrap().into_iter().next().expect("the file");
        let bytes = file.as_bytes().to_vec();
        let mut reader = mp4::Mp4Reader::read_header(Cursor::new(&bytes), bytes.len() as u64)
            .expect("a readable MP4");
        let samples: u64 = (1..=frames as u32)
            .map(|id| u64::from(reader.read_sample(1, id).unwrap().unwrap().duration))
            .sum();
        assert!(
            samples.abs_diff(90_000) <= 1,
            "{samples} ticks for one second"
        );
        assert_eq!(reader.moov.mvhd.timescale, 90_000);
        assert_eq!(reader.moov.mvhd.duration, samples, "the movie header");
        let track = reader.tracks().get(&1).expect("the video track");
        assert_eq!(track.trak.tkhd.duration, samples, "the track header");
    }

    /// How many frames the one file `mux` gives at the end of the stream
    /// holds, or `None` if it gives none.
    fn frames_in_the_file(mux: &mut Mp4MuxTransform) -> Option<u32> {
        let file = mux.flush().unwrap().into_single()?;
        let bytes = file.as_bytes().to_vec();
        let reader = mp4::Mp4Reader::read_header(Cursor::new(&bytes), bytes.len() as u64)
            .expect("a readable MP4");
        Some(reader.tracks()[&1].sample_count())
    }

    /// A seek starts the file over (#832): it holds what follows, from the
    /// next keyframe on, and the end of the stream still gives it.
    #[test]
    fn a_seek_starts_the_file_over() {
        let mut mux = Mp4MuxTransform::new(Mp4MuxTransformConfig::new());
        for n in 0..4 {
            mux.transform(access_unit(n == 0, n * 40, n * 40)).unwrap();
        }
        assert!(mux.handle_downstream_event(Event::FlushStart).is_some());
        assert_eq!(frames_in_the_file(&mut mux), None, "nothing since the seek");

        // Back to the start, which the track written so far would refuse.
        mux.handle_downstream_event(Event::FlushStart);
        for n in 0..3 {
            mux.transform(access_unit(n == 0, n * 40, n * 40)).unwrap();
        }
        assert_eq!(frames_in_the_file(&mut mux), Some(3));
    }

    /// Once the file has gone out, a seek back from the end of the stream
    /// makes no second one: whatever writes them would append it to the
    /// first (#832).
    #[test]
    fn a_seek_back_after_the_file_went_out_makes_no_second_file() {
        let mut mux = Mp4MuxTransform::new(Mp4MuxTransformConfig::new());
        mux.transform(access_unit(true, 0, 0)).unwrap();
        mux.transform(access_unit(false, 40, 40)).unwrap();
        assert_eq!(frames_in_the_file(&mut mux), Some(2));

        mux.handle_downstream_event(Event::FlushStart);
        for n in 0..3 {
            let out = mux.transform(access_unit(n == 0, n * 40, n * 40));
            assert!(out.unwrap().is_empty());
        }
        assert_eq!(frames_in_the_file(&mut mux), None);
        assert_eq!(mux.frame_count(), 2, "and holds none of it in memory");
    }

    /// A stream whose producer stamps no picture size is sized by its SPS
    /// (#590, before review): the MPEG-TS demuxer stamps no geometry, and
    /// TS → MP4 was refused.
    #[test]
    fn a_stream_without_a_stated_size_is_sized_by_its_sps() {
        let mut mux = Mp4MuxTransform::new(Mp4MuxTransformConfig::new());
        let mut data = vec![0, 0, 0, 1];
        data.extend_from_slice(&X264_SPS);
        data.extend_from_slice(&[0, 0, 0, 1, 0x68, 0xce, 0, 0, 0, 1, 0x65]);
        data.extend((0..200).map(|i| 0x80 | (i as u8 & 0x3f)));
        let arena = SharedArena::new(data.len(), 1).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..data.len()].copy_from_slice(&data);
        let mut meta = Metadata::from_pts(ClockTime::ZERO).keyframe();
        meta.dts = ClockTime::ZERO;
        meta.duration = ClockTime::from_millis(40);
        assert!(meta.coded_video_dims().is_none());
        let unit = Buffer::new(MemoryHandle::with_len(slot, data.len()), meta);
        assert!(mux.transform(unit).unwrap().is_empty());

        let file = mux.flush().unwrap().into_iter().next().expect("the file");
        let bytes = file.as_bytes().to_vec();
        let reader = mp4::Mp4Reader::read_header(Cursor::new(&bytes), bytes.len() as u64)
            .expect("a readable MP4");
        let track = reader.tracks().get(&1).expect("the video track");
        assert_eq!((track.width(), track.height()), (1920, 1080));
    }

    /// A stream that states its picture size neither in `Metadata` nor in
    /// a readable SPS is refused, not written at a size made up for it
    /// (#590).
    #[test]
    fn a_stream_without_a_picture_size_is_refused() {
        let mut mux = Mp4MuxTransform::new(Mp4MuxTransformConfig::new());
        let mut unit = access_unit(true, 0, 0);
        unit.metadata_mut().coded = None;
        let error = mux.transform(unit).unwrap_err().to_string();
        assert!(error.contains("picture size"), "{error}");
    }

    /// A stream whose decode time does not advance is refused (review
    /// 1043): its held sample would close at a duration of zero, and a
    /// producer that stamps nothing (every `pts` ZERO) would be written as
    /// one instant. Before #554 the frame count timed it.
    #[test]
    fn a_decode_time_that_does_not_advance_is_refused() {
        let mut mux = Mp4MuxTransform::new(Mp4MuxTransformConfig::new());
        mux.transform(access_unit(true, 0, 0)).unwrap();
        let error = mux
            .transform(access_unit(false, 0, 0))
            .unwrap_err()
            .to_string();
        assert!(error.contains("decode at"), "{error}");
    }

    /// A track whose first samples state one decode time, as `Mp4Demux`
    /// states those of an MP4 with B-frames (#716): the decode times before
    /// the first frame is shown are negative, and it clamps them at zero.
    /// The run is held until the first decode time that advances, and
    /// decoded back from it, each sample its stated duration before the
    /// next — the source's own decode times — with an edit list that
    /// starts the track at its first frame. The muxer refused the second
    /// sample: "two samples on track 1 decode at 0.000s".
    #[test]
    fn decode_times_a_demuxer_clamped_at_zero_are_given_back() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
        let track = mux
            .add_video_track(Mp4VideoTrackConfig::h264(
                1920,
                1080,
                &X264_SPS,
                &[0x68, 0xce],
            ))
            .unwrap();
        let ms = ClockTime::from_millis;
        // I P B B P B B, 40 ms a frame, each decoded a frame before it is
        // shown: at -40, 0, 40 … ms, the first stated at zero.
        for (n, shown) in [0u64, 3, 1, 2, 6, 4, 5].into_iter().enumerate() {
            let dts = (n as u64).saturating_sub(1) * 40;
            let unit = [0, 0, 0, 2, if n == 0 { 0x65 } else { 0x41 }, n as u8];
            mux.write_video_sample(track, &unit, ms(shown * 40), ms(dts), ms(40), n == 0)
                .unwrap();
        }
        assert_eq!(mux.stats().video_samples, 7);
        let bytes = mux.finish().unwrap().into_inner();
        assert_eq!(last_bytes(&bytes, 1), [0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(
            samples(&bytes, 1),
            [
                (0, 3_600, 3_600),
                (3_600, 3_600, 10_800),
                (7_200, 3_600, 0),
                (10_800, 3_600, 0),
                (14_400, 3_600, 10_800),
                (18_000, 3_600, 0),
                (21_600, 3_600, 0),
            ]
        );
        // From the first frame shown, 40 ms after the first decoded, for
        // the seven frames.
        assert_eq!(edits(&bytes), [Some((25_200, 3_600))]);
    }

    /// A stream that ends while its first samples share a decode time
    /// (#716) is decoded back from that time, the last of them at it.
    #[test]
    fn a_stream_that_ends_while_its_decode_times_are_tied_is_given_them_back() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
        let track = mux
            .add_video_track(Mp4VideoTrackConfig::h264(
                1920,
                1080,
                &X264_SPS,
                &[0x68, 0xce],
            ))
            .unwrap();
        let ms = ClockTime::from_millis;
        for (n, shown) in [0u64, 3].into_iter().enumerate() {
            let unit = [0, 0, 0, 2, if n == 0 { 0x65 } else { 0x41 }, n as u8];
            mux.write_video_sample(track, &unit, ms(shown * 40), ms(0), ms(40), n == 0)
                .unwrap();
        }
        assert_eq!(mux.stats().video_samples, 2, "both taken");
        let bytes = mux.finish().unwrap().into_inner();
        assert_eq!(last_bytes(&bytes, 1), [0, 1]);
        // Decoded at -40 and 0 ms.
        assert_eq!(
            samples(&bytes, 1),
            [(0, 3_600, 3_600), (3_600, 3_600, 10_800)]
        );
        assert_eq!(edits(&bytes), [Some((14_400, 3_600))]);
    }

    /// A decode time that stops advancing once it has is refused (#716):
    /// only the track's first samples are held for sharing one. A refused
    /// sample changes nothing.
    #[test]
    fn a_decode_time_that_stops_advancing_later_is_refused() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
        let track = mux
            .add_video_track(Mp4VideoTrackConfig::h264(
                1920,
                1080,
                &X264_SPS,
                &[0x68, 0xce],
            ))
            .unwrap();
        let ms = ClockTime::from_millis;
        let mut write = |n: u8, pts: u64, dts: u64| {
            let unit = [0, 0, 0, 2, if n == 0 { 0x65 } else { 0x41 }, n];
            mux.write_video_sample(track, &unit, ms(pts), ms(dts), ms(40), n == 0)
        };
        write(0, 0, 0).unwrap();
        write(1, 40, 40).unwrap();
        let error = write(2, 120, 40).unwrap_err().to_string();
        assert!(error.contains("decode at"), "{error}");
        write(3, 80, 80).unwrap();
        assert_eq!(mux.stats().video_samples, 3, "the refused one is not taken");
        let bytes = mux.finish().unwrap().into_inner();
        assert_eq!(last_bytes(&bytes, 1), [0, 1, 3]);
        assert_eq!(
            samples(&bytes, 1),
            [(0, 3_600, 0), (3_600, 3_600, 0), (7_200, 3_600, 0)]
        );
        assert_eq!(edits(&bytes), [None]);
    }

    /// At most as many samples share a track's first decode time as a
    /// decoder can hold back, and the one decoded at that time (#716): the
    /// next is refused, which changes nothing.
    #[test]
    fn a_run_of_tied_decode_times_longer_than_a_decoder_holds_is_refused() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
        let track = mux
            .add_video_track(Mp4VideoTrackConfig::h264(
                1920,
                1080,
                &X264_SPS,
                &[0x68, 0xce],
            ))
            .unwrap();
        let ms = ClockTime::from_millis;
        let mut write = |n: u64, pts: u64, dts: u64| {
            let unit = [0, 0, 0, 2, if n == 0 { 0x65 } else { 0x41 }, n as u8];
            mux.write_video_sample(track, &unit, ms(pts), ms(dts), ms(40), n == 0)
        };
        let depth = u64::from(MAX_REORDER_DEPTH);
        for n in 0..=depth {
            write(n, n * 40, 0).unwrap();
        }
        let error = write(depth + 1, (depth + 1) * 40, 0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("decode at"), "{error}");
        write(depth + 2, (depth + 2) * 40, 40).unwrap();
        let taken = depth as usize + 2;
        assert_eq!(mux.stats().video_samples, taken as u64);
        let bytes = mux.finish().unwrap().into_inner();
        let samples = samples(&bytes, 1);
        assert_eq!(samples.len(), taken);
        assert!(samples.iter().all(|&(_, duration, _)| duration == 3_600));
        // Decoded from 16 frames before zero.
        assert_eq!(samples[0], (0, 3_600, 16 * 3_600));
        assert_eq!(edits(&bytes)[0].map(|(_, start)| start), Some(16 * 3_600));
    }

    /// A sample refused while a track's first samples share a decode time
    /// changes nothing (#716): one decoded before them, one shown when they
    /// are decoded (which no reordering gives: every frame of a producer
    /// that stamps nothing, review 1043), and one decoded too long after
    /// them for the last of them to last until it. The file is the one
    /// written without them.
    #[test]
    fn a_sample_refused_while_decode_times_are_tied_changes_nothing() {
        let ms = ClockTime::from_millis;
        // Each sample's number, PTS and DTS, and what refuses it.
        let stream = [
            (0u8, ms(1_000), ms(1_000), None),
            (1, ms(1_120), ms(1_000), None),
            (2, ms(1_040), ms(960), Some("went back")),
            (3, ms(1_000), ms(1_000), Some("decode at")),
            // At 90 kHz, past what a sample's duration spans.
            (4, ms(50_000_000), ms(50_000_000), Some("too far apart")),
            (5, ms(1_040), ms(1_040), None),
            (6, ms(1_080), ms(1_080), None),
        ];
        let write = |refuse: bool| {
            let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
            let track = mux
                .add_video_track(Mp4VideoTrackConfig::h264(
                    1920,
                    1080,
                    &X264_SPS,
                    &[0x68, 0xce],
                ))
                .unwrap();
            for (n, pts, dts, refused) in stream {
                if refused.is_some() && !refuse {
                    continue;
                }
                let unit = [0, 0, 0, 2, if n == 0 { 0x65 } else { 0x41 }, n];
                let written = mux.write_video_sample(track, &unit, pts, dts, ms(40), n == 0);
                match refused {
                    Some(why) => {
                        let error = written.unwrap_err().to_string();
                        assert!(error.contains(why), "sample {n}: {error}");
                    }
                    None => written.unwrap(),
                }
            }
            assert_eq!(mux.stats().video_samples, 4);
            mux.finish().unwrap().into_inner()
        };
        let (bytes, expected) = (write(true), write(false));
        assert_eq!(last_bytes(&bytes, 1), [0, 1, 5, 6]);
        // Decoded at 0.96, 1, 1.04 and 1.08 s.
        assert_eq!(
            samples(&bytes, 1),
            [
                (0, 3_600, 3_600),
                (3_600, 3_600, 10_800),
                (7_200, 3_600, 0),
                (10_800, 3_600, 0)
            ]
        );
        assert_eq!(samples(&bytes, 1), samples(&expected, 1));
        assert_eq!(edits(&bytes), edits(&expected));
    }

    /// An H.264 stream that states no decode times is given them from the
    /// reorder depth its SPS states (#650), as ffmpeg gives them: the
    /// decode time of each frame is the third-latest presentation time so
    /// far, after two frames of lead-in. Matroska input is such a stream;
    /// `write_sample` refused a `NONE` DTS, and the elements, given its PTS
    /// as its DTS, refused the first B-frame as a decode time going back.
    #[test]
    fn a_stream_that_states_no_decode_times_is_given_them_by_its_sps() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
        let track = mux
            .add_video_track(Mp4VideoTrackConfig::h264(
                1920,
                1080,
                &X264_SPS,
                &[0x68, 0xce],
            ))
            .unwrap();
        // I P B B P B B, 40 ms a frame: where each is shown, in the order
        // they are decoded.
        for (n, shown) in [0u64, 3, 1, 2, 6, 4, 5].into_iter().enumerate() {
            mux.write_video_sample(
                track,
                &[0, 0, 0, 1, if n == 0 { 0x65 } else { 0x41 }],
                ClockTime::from_millis(shown * 40),
                ClockTime::NONE,
                ClockTime::from_millis(40),
                n == 0,
            )
            .unwrap();
        }
        let bytes = mux.finish().unwrap().into_inner();
        // (decode time, duration, presentation offset) in 90 kHz ticks:
        // decoded at -80, -40, 0, 40, 80, 120 and 160 ms, each presented
        // at its own time two frames later than it would be at zero.
        assert_eq!(
            samples(&bytes, 1),
            [
                (0, 3_600, 7_200),
                (3_600, 3_600, 14_400),
                (7_200, 3_600, 3_600),
                (10_800, 3_600, 3_600),
                (14_400, 3_600, 14_400),
                (18_000, 3_600, 3_600),
                (21_600, 3_600, 3_600),
            ]
        );
    }

    /// The same stream is given the same decode times on the far side of a
    /// zenoh `@media` hop (#720). `FrameMeta` leaves out a DTS that is not
    /// distinct from the PTS, and the subscriber filled every one back in
    /// with the PTS, stated: the element took the stream's decode times as
    /// stated and refused its first B-frame as a decode time going back.
    #[test]
    fn a_stream_that_states_no_decode_times_is_given_them_across_the_wire() {
        let mut mux = Mp4MuxTransform::new(Mp4MuxTransformConfig::new());
        let ms = ClockTime::from_millis;
        // I P B B P B B, 40 ms a frame: where each is shown, in the order
        // they are decoded, read from Matroska (no DTS).
        for (n, shown) in [0u64, 3, 1, 2, 6, 4, 5].into_iter().enumerate() {
            let mut unit = unit_with_sps(&X264_SPS, n == 0, ms(shown * 40), ClockTime::NONE);
            unit.metadata_mut().duration = ms(40);
            // What `ZenohSink` publishes and `ZenohSrc` delivers: the
            // timing through `FrameMeta`, the geometry from its fields.
            let (width, height) = unit.metadata().coded_video_dims().expect("stamped");
            let frame = crate::wire::FrameMeta::from_metadata(unit.metadata(), width, height);
            let mut received = frame.to_metadata();
            received.set_coded_video_dims(crate::format::VideoCodec::H264, width, height);
            *unit.metadata_mut() = received;
            assert!(mux.transform(unit).unwrap().is_empty());
        }
        let file = mux.flush().unwrap().into_iter().next().expect("the file");
        // As `a_stream_that_states_no_decode_times_is_given_them_by_its_sps`
        // writes it: decoded two frames ahead of each frame shown.
        assert_eq!(
            samples(file.as_bytes(), 1),
            [
                (0, 3_600, 7_200),
                (3_600, 3_600, 14_400),
                (7_200, 3_600, 3_600),
                (10_800, 3_600, 3_600),
                (14_400, 3_600, 14_400),
                (18_000, 3_600, 3_600),
                (21_600, 3_600, 3_600),
            ]
        );
    }

    /// Each track's edit list: (segment duration in the movie's timescale,
    /// media time in the track's), or `None` for a track with none.
    fn edits(bytes: &[u8]) -> Vec<Option<(u64, u64)>> {
        let reader = mp4::Mp4Reader::read_header(Cursor::new(bytes), bytes.len() as u64)
            .expect("a readable MP4");
        reader
            .moov
            .traks
            .iter()
            .map(|trak| {
                let elst = trak.edts.as_ref()?.elst.as_ref()?;
                assert_eq!(elst.entries.len(), 1, "one edit");
                let edit = &elst.entries[0];
                assert_eq!((edit.media_rate, edit.media_rate_fraction), (1, 0));
                assert_eq!(edit.segment_duration, trak.tkhd.duration);
                Some((edit.segment_duration, edit.media_time))
            })
            .collect()
    }

    /// A track whose first frame is shown after it is decoded is started at
    /// that frame by an edit list (review 1105): the file counts decode
    /// times from the first, so the derived track (decoded from -80 ms)
    /// and the stated one (an MPEG-TS-like stream decoded 40 ms ahead) were
    /// presented 80 and 40 ms late, out of step with the audio beside them.
    /// The audio track, decoded when shown, has none, and the samples are
    /// what they were.
    #[test]
    fn a_track_shown_after_it_is_decoded_starts_at_its_first_frame() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
        let sps_and_pps = (&X264_SPS[..], &[0x68, 0xce][..]);
        let derived = mux
            .add_video_track(Mp4VideoTrackConfig::h264(
                1920,
                1080,
                sps_and_pps.0,
                sps_and_pps.1,
            ))
            .unwrap();
        let stated = mux
            .add_video_track(Mp4VideoTrackConfig::h264(
                1920,
                1080,
                sps_and_pps.0,
                sps_and_pps.1,
            ))
            .unwrap();
        let audio = mux
            .add_audio_track(Mp4AudioTrackConfig::aac(48_000, 2))
            .unwrap();
        for (n, shown) in [0u64, 3, 1, 2, 6, 4, 5].into_iter().enumerate() {
            let unit = [0, 0, 0, 1, if n == 0 { 0x65 } else { 0x41 }];
            let pts = ClockTime::from_millis(shown * 40);
            let frame = ClockTime::from_millis(40);
            mux.write_video_sample(derived, &unit, pts, ClockTime::NONE, frame, n == 0)
                .unwrap();
            let dts = ClockTime::from_millis(n as u64 * 40);
            mux.write_video_sample(stated, &unit, pts + frame, dts, frame, n == 0)
                .unwrap();
        }
        for n in 0..10u64 {
            mux.write_audio_sample(
                audio,
                &[0x21, 0x10],
                ClockTime::from_nanos(n * 21_333_333),
                ClockTime::from_nanos(21_333_333),
            )
            .unwrap();
        }
        let bytes = mux.finish().unwrap().into_inner();
        let edits = edits(&bytes);
        // Seven frames of 40 ms shown: 280 ms, in the movie's 90 kHz.
        assert_eq!(edits[0], Some((25_200, 7_200)), "derived: from 80 ms");
        assert_eq!(edits[1], Some((25_200, 3_600)), "stated: from 40 ms");
        assert_eq!(edits[2], None, "the audio is shown when decoded");
        assert_eq!(samples(&bytes, 1).len(), 7);
        assert_eq!(samples(&bytes, 2).len(), 7);
        assert_eq!(samples(&bytes, 3).len(), 10);
        assert_eq!(samples(&bytes, 1)[0], (0, 3_600, 7_200));
    }

    /// An edit lasts from the first frame shown to the end of the last
    /// (review 1106), not the sum of the samples' decode durations. Here
    /// the stream stops before the two B-frames its P-frame was decoded
    /// ahead of: an I-frame shown at 0 and a P-frame at 120 ms, 40 ms each,
    /// decoded at -80 and -40. The decode durations sum to 80 ms; the P
    /// frame is shown from 120 to 160 ms. An 80 ms edit cut it off. The
    /// track's `tkhd` and the movie's `mvhd` say the edit's 160 ms.
    #[test]
    fn an_edit_lasts_to_the_end_of_the_last_frame_shown() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
        let track = mux
            .add_video_track(Mp4VideoTrackConfig::h264(
                1920,
                1080,
                &X264_SPS,
                &[0x68, 0xce],
            ))
            .unwrap();
        for (n, shown) in [0u64, 3].into_iter().enumerate() {
            mux.write_video_sample(
                track,
                &[0, 0, 0, 1, if n == 0 { 0x65 } else { 0x41 }],
                ClockTime::from_millis(shown * 40),
                ClockTime::NONE,
                ClockTime::from_millis(40),
                n == 0,
            )
            .unwrap();
        }
        let bytes = mux.finish().unwrap().into_inner();
        let reader = mp4::Mp4Reader::read_header(Cursor::new(&bytes), bytes.len() as u64).unwrap();
        assert_eq!(reader.moov.mvhd.timescale, 90_000);
        assert_eq!(edits(&bytes), [Some((14_400, 7_200))]);
        assert_eq!(reader.moov.mvhd.duration, 14_400);
        assert_eq!(
            samples(&bytes, 1),
            [(0, 3_600, 7_200), (3_600, 3_600, 14_400)]
        );
    }

    /// A file with nothing to shift is what it was: no track gets an edit
    /// list.
    #[test]
    fn a_track_shown_when_decoded_has_no_edit_list() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
        let track = mux
            .add_video_track(Mp4VideoTrackConfig::h264(
                1920,
                1080,
                &[0x67, 0x42, 0x00, 0x1e],
                &[0x68, 0xce],
            ))
            .unwrap();
        for n in 0..5u64 {
            let pts = ClockTime::from_millis(n * 40);
            mux.write_video_sample(
                track,
                &[0, 0, 0, 1, 0x41],
                pts,
                pts,
                ClockTime::ZERO,
                n == 0,
            )
            .unwrap();
        }
        let bytes = mux.finish().unwrap().into_inner();
        assert_eq!(edits(&bytes), [None]);
        assert_eq!(samples(&bytes, 1).len(), 5);
    }

    /// A track that derives its decode times keeps deriving them: one stated
    /// later is on another time base (review 1105). Here the stream starts
    /// stating them on the fourth frame, a frame ahead of each PTS where the
    /// derived ones are two: the track jumped a frame, a sample twice as
    /// long, where it now runs on at one frame a sample.
    #[test]
    fn a_track_that_derives_its_decode_times_ignores_ones_stated_later() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
        let track = mux
            .add_video_track(Mp4VideoTrackConfig::h264(
                1920,
                1080,
                &X264_SPS,
                &[0x68, 0xce],
            ))
            .unwrap();
        for (n, shown) in [0u64, 3, 1, 2, 6, 4, 5].into_iter().enumerate() {
            let dts = if n < 3 {
                ClockTime::NONE
            } else {
                ClockTime::from_millis(n as u64 * 40 - 40)
            };
            mux.write_video_sample(
                track,
                &[0, 0, 0, 1, if n == 0 { 0x65 } else { 0x41 }],
                ClockTime::from_millis(shown * 40),
                dts,
                ClockTime::from_millis(40),
                n == 0,
            )
            .unwrap();
        }
        let bytes = mux.finish().unwrap().into_inner();
        assert_eq!(
            samples(&bytes, 1),
            [
                (0, 3_600, 7_200),
                (3_600, 3_600, 14_400),
                (7_200, 3_600, 3_600),
                (10_800, 3_600, 3_600),
                (14_400, 3_600, 14_400),
                (18_000, 3_600, 3_600),
                (21_600, 3_600, 3_600),
            ]
        );
    }

    /// A stream that reorders deeper than its SPS says has no decode times
    /// to give it, and is refused rather than written wrong (#650).
    #[test]
    fn a_stream_that_reorders_deeper_than_its_sps_says_is_refused() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
        let track = mux
            .add_video_track(Mp4VideoTrackConfig::h264(
                1920,
                1080,
                &X264_SPS,
                &[0x68, 0xce],
            ))
            .unwrap();
        // A three-level pyramid: the last B-frame is shown before three
        // frames decoded ahead of it.
        let mut write = |shown: u64| {
            mux.write_video_sample(
                track,
                &[0, 0, 0, 1, 0x41],
                ClockTime::from_millis(shown * 40),
                ClockTime::NONE,
                ClockTime::from_millis(40),
                shown == 0,
            )
        };
        for shown in [0, 8, 4, 2] {
            write(shown).unwrap();
        }
        let error = write(1).unwrap_err().to_string();
        assert!(error.contains("max_num_reorder_frames=2"), "{error}");
    }

    /// The last byte of every sample of `track` in `bytes`: which sample it
    /// is, where a test writes its number there.
    fn last_bytes(bytes: &[u8], track: u32) -> Vec<u8> {
        let mut reader = mp4::Mp4Reader::read_header(Cursor::new(bytes), bytes.len() as u64)
            .expect("a readable MP4");
        let count = reader.sample_count(track).unwrap();
        (1..=count)
            .map(|id| {
                *reader
                    .read_sample(track, id)
                    .unwrap()
                    .unwrap()
                    .bytes
                    .last()
                    .unwrap()
            })
            .collect()
    }

    /// An open GOP that states no decode times (#717): the stream starts at
    /// a keyframe shown after the frames decoded behind it — a file cut at
    /// an I-frame that is not an IDR. The lead-in goes before the earliest
    /// of the first three frames shown, as ffmpeg puts it, so every frame
    /// decodes no later than it is shown, and the edit list starts the
    /// track at that frame. The lead-in hung off the first frame's time,
    /// which left the frames shown before it no room: the stream was
    /// refused at its second sample.
    #[test]
    fn an_open_gop_that_states_no_decode_times_is_given_them() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
        let track = mux
            .add_video_track(Mp4VideoTrackConfig::h264(
                1920,
                1080,
                &X264_SPS,
                &[0x68, 0xce],
            ))
            .unwrap();
        // I B b b P B b b with a pyramid, 40 ms a frame: the I-frame is
        // shown fourth, after the three decoded behind it.
        for (n, shown) in [4u64, 2, 1, 3, 8, 6, 5, 7].into_iter().enumerate() {
            mux.write_video_sample(
                track,
                &[0, 0, 0, 2, if n == 0 { 0x65 } else { 0x41 }, n as u8],
                ClockTime::from_millis(shown * 40),
                ClockTime::NONE,
                ClockTime::from_millis(40),
                n == 0,
            )
            .unwrap();
        }
        let bytes = mux.finish().unwrap().into_inner();
        assert_eq!(last_bytes(&bytes, 1), [0, 1, 2, 3, 4, 5, 6, 7]);
        // Decoded at -40, 0, 40 … 240 ms, each a frame long and presented
        // at its own time.
        assert_eq!(
            samples(&bytes, 1),
            [
                (0, 3_600, 18_000),
                (3_600, 3_600, 7_200),
                (7_200, 3_600, 0),
                (10_800, 3_600, 3_600),
                (14_400, 3_600, 18_000),
                (18_000, 3_600, 7_200),
                (21_600, 3_600, 0),
                (25_200, 3_600, 3_600),
            ]
        );
        // From the earliest frame shown, 40 ms, for the eight frames.
        assert_eq!(edits(&bytes), [Some((28_800, 7_200))]);
    }

    /// An open GOP that ends before the frame that fills the reorder window
    /// (#717): its lead-in goes before the earliest frame it has.
    #[test]
    fn an_open_gop_that_ends_within_its_reorder_depth_is_timed_by_what_it_has() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
        let track = mux
            .add_video_track(Mp4VideoTrackConfig::h264(
                1920,
                1080,
                &X264_SPS,
                &[0x68, 0xce],
            ))
            .unwrap();
        // An I-frame shown at 160 ms, then a B-frame at 80.
        for (n, shown) in [4u64, 2].into_iter().enumerate() {
            mux.write_video_sample(
                track,
                &[0, 0, 0, 1, if n == 0 { 0x65 } else { 0x41 }],
                ClockTime::from_millis(shown * 40),
                ClockTime::NONE,
                ClockTime::from_millis(40),
                n == 0,
            )
            .unwrap();
        }
        assert_eq!(mux.stats().video_samples, 2, "both taken");
        let bytes = mux.finish().unwrap().into_inner();
        // Decoded at 0 and 40 ms, two frames before the B-frame is shown.
        assert_eq!(
            samples(&bytes, 1),
            [(0, 3_600, 14_400), (3_600, 3_600, 3_600)]
        );
        // From 80 ms to the end of the I-frame, at 200.
        assert_eq!(edits(&bytes), [Some((10_800, 7_200))]);
    }

    /// A sample refused as the lead-in is let go changes nothing (#717):
    /// the sample before it cannot be given an offset that fits, so it is
    /// refused, and the samples held stay held for the next one to time.
    #[test]
    fn a_sample_refused_as_the_lead_in_is_let_go_changes_nothing() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
        let track = mux
            .add_video_track(Mp4VideoTrackConfig::h264(
                1920,
                1080,
                &X264_SPS,
                &[0x68, 0xce],
            ))
            .unwrap();
        // Six and two-thirds hours in, past what a 32-bit offset at 90 kHz
        // spans from zero.
        let late = ClockTime::from_secs(24_000);
        let ms = ClockTime::from_millis;
        let mut write = |n: u8, pts: ClockTime| {
            mux.write_video_sample(
                track,
                &[0, 0, 0, 2, if n == 0 { 0x65 } else { 0x41 }, n],
                pts,
                ClockTime::NONE,
                ms(40),
                n == 0,
            )
        };
        write(0, late).unwrap();
        write(1, late - ms(80)).unwrap();
        let error = write(2, ClockTime::ZERO).unwrap_err().to_string();
        assert!(error.contains("too far from its decode time"), "{error}");
        write(3, late - ms(120)).unwrap();
        assert_eq!(mux.stats().video_samples, 3, "the refused one is not taken");
        let bytes = mux.finish().unwrap().into_inner();
        assert_eq!(last_bytes(&bytes, 1), [0, 1, 3]);
        assert_eq!(
            samples(&bytes, 1),
            [(0, 3_600, 18_000), (3_600, 3_600, 7_200), (7_200, 3_600, 0)]
        );
        assert_eq!(edits(&bytes), [Some((14_400, 7_200))]);
    }

    /// A sample refused because a later sample of the lead-in cannot be
    /// written changes nothing either (#717): every held sample is checked
    /// before the first is opened. The first sample held fits; the second,
    /// shown a thousand seconds later, does not once the refused sample,
    /// shown at zero, has the lead-in decode before it. The stream then goes
    /// on, and the file is the one written without the refused sample.
    #[test]
    fn a_later_sample_of_the_lead_in_that_cannot_be_written_changes_nothing() {
        let ms = ClockTime::from_millis;
        // Each sample's number, and when it is shown. At 90 kHz, 23 000 s
        // and two frames still fit a sample's offset; 24 000 s and one
        // frame do not.
        let stream = [
            (0u8, ms(23_000_000)),
            (1, ms(24_000_000)),
            (2, ClockTime::ZERO),
            (3, ms(23_000_040)),
        ];
        // The stream, without the sample `skipped` if one is; the sample
        // `refused`, if one is, is written and refused.
        let write = |skipped: Option<u8>, refused: Option<u8>| {
            let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
            let track = mux
                .add_video_track(Mp4VideoTrackConfig::h264(
                    1920,
                    1080,
                    &X264_SPS,
                    &[0x68, 0xce],
                ))
                .unwrap();
            for (n, pts) in stream.into_iter().filter(|&(n, _)| Some(n) != skipped) {
                let written = mux.write_video_sample(
                    track,
                    &[0, 0, 0, 2, if n == 0 { 0x65 } else { 0x41 }, n],
                    pts,
                    ClockTime::NONE,
                    ms(40),
                    n == 0,
                );
                if Some(n) == refused {
                    let error = written.unwrap_err().to_string();
                    assert!(error.contains("first samples on track 1"), "{error}");
                } else {
                    written.unwrap();
                }
            }
            assert_eq!(mux.stats().video_samples, 3);
            mux.finish().unwrap().into_inner()
        };
        let bytes = write(None, Some(2));
        let expected = write(Some(2), None);
        assert_eq!(last_bytes(&bytes, 1), [0, 1, 3]);
        // Decoded at 22 999.92, 22 999.96 and 23 000 s, the earliest of the
        // three shown.
        assert_eq!(
            samples(&bytes, 1),
            [
                (0, 3_600, 7_200),
                (3_600, 3_600, 90_003_600),
                (7_200, 3_600, 3_600)
            ]
        );
        assert_eq!(samples(&bytes, 1), samples(&expected, 1));
        assert_eq!(edits(&bytes), edits(&expected));
    }

    /// A reorder depth past what a decoder holds is an error, not a panic
    /// (#786). The SPS reader bounds the depth before it gets here, but
    /// that guard is in another function; a second source of depths (HEVC's
    /// SPS, #715) that skipped it would have panicked the pipeline.
    #[test]
    fn a_reorder_depth_past_a_decoders_buffer_is_an_error() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
        let track = mux
            .add_video_track(Mp4VideoTrackConfig::h264(
                1920,
                1080,
                &X264_SPS,
                &[0x68, 0xce],
            ))
            .unwrap();
        mux.tracks[0].reorder_depth = MAX_REORDER_DEPTH + 1;
        let error = mux
            .write_video_sample(
                track,
                &[0, 0, 0, 1, 0x65],
                ClockTime::ZERO,
                ClockTime::NONE,
                ClockTime::from_millis(40),
                true,
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("reorder depth of 17"), "{error}");
        assert_eq!(mux.stats().samples_written, 0, "nothing taken");
    }

    /// A track whose decode times cannot be derived — one that is not
    /// H.264, an audio track, an H.264 track whose SPS states no reorder
    /// depth — decodes a sample that states no DTS at its PTS (#650), as
    /// the elements took a missing DTS before. `write_sample` refused it,
    /// so Matroska input, which now states no DTS, would have been too.
    #[test]
    fn a_sample_with_no_dts_on_a_track_that_states_no_reordering_is_decoded_at_its_pts() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::default()).unwrap();
        let vp9 = mux
            .add_video_track(Mp4VideoTrackConfig::vp9(64, 64))
            .unwrap();
        // An SPS with no VUI: 320x240 Baseline.
        let sps = [0x67, 0x42, 0xc0, 0x1e, 0xda, 0x05, 0x07, 0xe4];
        let h264 = mux
            .add_video_track(Mp4VideoTrackConfig::h264(320, 240, &sps, &[0x68, 0xce]))
            .unwrap();
        let aac = mux
            .add_audio_track(Mp4AudioTrackConfig::aac(48_000, 2))
            .unwrap();
        for n in 0..5u64 {
            let (at, frame) = (ClockTime::from_millis(n * 40), ClockTime::from_millis(40));
            for track in [vp9, h264] {
                mux.write_sample(track, &[0x82, 0x49], at, ClockTime::NONE, frame, n == 0)
                    .unwrap();
            }
            let at = ClockTime::from_nanos(n * 1024 * 1_000_000_000 / 48_000);
            mux.write_sample(
                aac,
                &[0x21, 0x10],
                at,
                ClockTime::NONE,
                ClockTime::NONE,
                true,
            )
            .unwrap();
        }
        let bytes = mux.finish().unwrap().into_inner();
        let frames: Vec<(u64, u32, i32)> = (0..5).map(|n| (n * 3_600, 3_600, 0)).collect();
        assert_eq!(samples(&bytes, vp9), frames, "VP9");
        assert_eq!(samples(&bytes, h264), frames, "H.264 stating no depth");
        let audio: Vec<(u64, u32, i32)> = (0..5).map(|n| (n * 1024, 1024, 0)).collect();
        assert_eq!(samples(&bytes, aac), audio, "AAC");
    }

    /// A stream that states its decode times and leaves out the ones equal
    /// to the PTS — what an MPEG-TS PES does, so `TsDemux` gives a B-frame
    /// no DTS — keeps its times: a missing DTS on a track that has stated
    /// one is the PTS, as it was before #650, not a derived one. The SPS
    /// states a reorder depth of 2, and deriving from it would give the
    /// B-frames other decode times.
    #[test]
    fn a_dts_left_out_after_one_was_stated_is_the_pts() {
        let mut mux = Mp4MuxTransform::new(Mp4MuxTransformConfig::new());
        let ms = ClockTime::from_millis;
        // I P B B P B B, decoded one frame ahead of the first shown: each
        // B-frame is decoded when it is shown.
        let frames = [
            (true, 40, Some(0)),
            (false, 160, Some(40)),
            (false, 80, None),
            (false, 120, None),
            (false, 280, Some(160)),
            (false, 200, None),
            (false, 240, None),
        ];
        for (key, pts, dts) in frames {
            let dts = dts.map_or(ClockTime::NONE, ms);
            let mut unit = unit_with_sps(&X264_SPS, key, ms(pts), dts);
            unit.metadata_mut().duration = ms(40);
            assert!(mux.transform(unit).unwrap().is_empty());
        }
        let file = mux.flush().unwrap().into_iter().next().expect("the file");
        assert_eq!(
            samples(file.as_bytes(), 1),
            [
                (0, 3_600, 3_600),
                (3_600, 3_600, 10_800),
                (7_200, 3_600, 0),
                (10_800, 3_600, 0),
                (14_400, 3_600, 10_800),
                (18_000, 3_600, 0),
                (21_600, 3_600, 0),
            ]
        );
    }

    /// What came before the first keyframe, and was not written, is
    /// counted where it can be read (#682): it explains a file that starts
    /// later than its stream did. The count was kept and never shown.
    #[test]
    fn what_came_before_the_first_keyframe_is_shown() {
        let mut mux = Mp4MuxTransform::new(Mp4MuxTransformConfig::new());
        mux.transform(access_unit(false, 0, 0)).unwrap();
        mux.transform(access_unit(true, 40, 40)).unwrap();
        assert!(format!("{mux:?}").contains("skipped: 1"), "{mux:?}");

        let mut sink = Mp4FileSink::new("/nonexistent/never.mp4", Mp4FileSinkConfig::new())
            .expect("the file is made at the first keyframe");
        sink.consume(&ConsumeContext::new(&access_unit(false, 0, 0)))
            .unwrap();
        assert!(format!("{sink:?}").contains("skipped: 1"), "{sink:?}");
    }

    /// The movie's timescale against a 44.1 kHz track (#682). The track
    /// counts in its sample rate, exactly; the `mp4` crate adds each
    /// sample to `tkhd` and `mvhd` in the movie's timescale, rounding down.
    /// At the default 90 kHz an AAC frame is 2089.8 movie ticks, written as
    /// 2089, so the header runs 0.04 % short; a movie timescale the track's
    /// divides, as `Mp4MuxConfig::timescale` says, makes it exact.
    #[test]
    fn a_44_1_khz_track_is_exact_in_a_movie_timescale_it_divides() {
        let header = |timescale: u32| {
            let config = Mp4MuxConfig {
                timescale,
                ..Mp4MuxConfig::default()
            };
            let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), config).unwrap();
            let audio = mux
                .add_audio_track(Mp4AudioTrackConfig::aac(44_100, 2))
                .unwrap();
            for n in 0..44u64 {
                let at = ClockTime::from_nanos(n * 1024 * 1_000_000_000 / 44_100);
                mux.write_audio_sample(audio, &[0x21, 0x10], at, ClockTime::NONE)
                    .unwrap();
            }
            let bytes = mux.finish().unwrap().into_inner();
            let reader = mp4::Mp4Reader::read_header(Cursor::new(&bytes), bytes.len() as u64)
                .expect("a readable MP4");
            let track = &reader.tracks()[&1].trak;
            (
                track.mdia.mdhd.duration,
                track.tkhd.duration,
                reader.moov.mvhd.duration,
            )
        };
        assert_eq!(header(90_000), (44 * 1024, 44 * 2089, 44 * 2089));
        assert_eq!(header(4_410_000), (44 * 1024, 44 * 102_400, 44 * 102_400));
    }

    /// The HEVC keyframe of `tests/fixtures/codec/hevc_key.h265` (VPS,
    /// SPS, PPS and an IDR picture, Annex-B), stamped H.265 as the
    /// demuxers and the RTP depayloader stamp it.
    fn hevc_keyframe() -> Buffer {
        let data: &[u8] = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/codec/hevc_key.h265"
        ));
        let arena = SharedArena::new(data.len(), 1).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..data.len()].copy_from_slice(data);
        let mut meta = Metadata::from_pts(ClockTime::ZERO).keyframe();
        meta.dts = ClockTime::ZERO;
        meta.set_coded_video_dims(crate::format::VideoCodec::H265, 320, 240);
        Buffer::new(MemoryHandle::with_len(slot, data.len()), meta)
    }

    /// An H.265 stream is refused by the elements, saying why (#715). The
    /// `mp4` crate writes HEVC's `hvcC` as one byte, without the parameter
    /// sets, so no reader (our own `Mp4Demux` included) could open the
    /// file, and `Mp4Mux` takes no HEVC track. A stream whose caps let it
    /// through (an MPEG-TS demuxer's are any) was dropped buffer by buffer
    /// while the elements waited for an H.264 SPS, and nothing was said.
    /// The refusal comes before the file is created: the sink's path does
    /// not exist.
    #[test]
    fn an_hevc_stream_is_refused() {
        let mut mux = Mp4MuxTransform::new(Mp4MuxTransformConfig::new());
        let error = mux.transform(hevc_keyframe()).unwrap_err().to_string();
        assert!(error.contains("H.265") && error.contains("hvcC"), "{error}");

        let mut sink = Mp4FileSink::new("/nonexistent/never.mp4", Mp4FileSinkConfig::new())
            .expect("the file is made at the first keyframe");
        let error = sink
            .consume(&ConsumeContext::new(&hevc_keyframe()))
            .unwrap_err()
            .to_string();
        assert!(error.contains("H.265") && error.contains("hvcC"), "{error}");
    }

    /// A stream that states a video codec other than H.264 or H.265 is
    /// refused too (#715), by the second arm: VP9 here. It used to be
    /// dropped buffer by buffer like the H.265 one, with nothing said.
    #[test]
    fn another_video_codec_is_refused() {
        let vp9 = || {
            let mut buffer = hevc_keyframe();
            buffer
                .metadata_mut()
                .set_coded_video_dims(crate::format::VideoCodec::Vp9, 320, 240);
            buffer
        };
        let mut mux = Mp4MuxTransform::new(Mp4MuxTransformConfig::new());
        let error = mux.transform(vp9()).unwrap_err().to_string();
        assert!(
            error.contains("Vp9") && error.contains("H.264 only"),
            "{error}"
        );

        let mut sink = Mp4FileSink::new("/nonexistent/never.mp4", Mp4FileSinkConfig::new())
            .expect("the file is made at the first keyframe");
        let error = sink
            .consume(&ConsumeContext::new(&vp9()))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("Vp9") && error.contains("H.264 only"),
            "{error}"
        );
    }

    /// An AAC rate the `esds` has no sampling-frequency index for is
    /// refused (#719). It was written as 44.1 kHz in the `esds`, while the
    /// track's own timescale counted at the rate given, and nothing said
    /// so. A refused track leaves nothing behind: the next is track 1.
    #[test]
    fn an_aac_rate_with_no_frequency_index_is_refused() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::default()).unwrap();
        for rate in [50_000, 192_000, 0] {
            let error = mux
                .add_audio_track(Mp4AudioTrackConfig::aac(rate, 2))
                .unwrap_err()
                .to_string();
            assert!(error.contains(&format!(" {rate} Hz")), "{error}");
        }
        let track = mux
            .add_audio_track(Mp4AudioTrackConfig::aac(48_000, 2))
            .unwrap();
        assert_eq!(track, 1);
    }

    /// A channel count the `esds` has no channel configuration for is
    /// refused (#719): 0 (a layout only a PCE states), 7, and 9 or more.
    /// They were written as stereo. Eight is 7.1, configuration 7.
    #[test]
    fn an_aac_channel_count_with_no_configuration_is_refused() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::default()).unwrap();
        for channels in [0, 7, 9, 255] {
            let error = mux
                .add_audio_track(Mp4AudioTrackConfig::aac(48_000, channels))
                .unwrap_err()
                .to_string();
            assert!(error.contains(&format!(" {channels} channels")), "{error}");
        }
        let track = mux
            .add_audio_track(Mp4AudioTrackConfig::aac(48_000, 8))
            .unwrap();
        assert_eq!(track, 1);
    }

    /// An audio object type is written as itself or refused (#813): 29,
    /// HE-AAC v2, was written as AAC-LC at whatever rate was given, and so
    /// was any number that is no AAC. 5 was written without the fields it
    /// needs, a track ffmpeg cannot open.
    #[test]
    fn an_aac_profile_is_written_as_itself_or_refused() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::default()).unwrap();
        for profile in [0, 5, 7, 29, 31, 32, 255] {
            let error = mux
                .add_audio_track(Mp4AudioTrackConfig::aac_with_profile(48_000, 2, profile))
                .unwrap_err()
                .to_string();
            assert!(error.contains(&format!("type {profile}")), "{error}");
        }
        for profile in 1..=4 {
            let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::default()).unwrap();
            mux.add_audio_track(Mp4AudioTrackConfig::aac_with_profile(48_000, 2, profile))
                .unwrap();
        }
    }

    /// Every rate and channel count AAC can state is written as itself in
    /// the `esds` a reader configures its decoder from (#719).
    #[test]
    fn an_aac_track_states_its_rate_and_channels() {
        let rates = [
            96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025,
            8_000, 7_350,
        ];
        let channels = [
            (1, ChannelConfig::Mono),
            (2, ChannelConfig::Stereo),
            (3, ChannelConfig::Three),
            (4, ChannelConfig::Four),
            (5, ChannelConfig::Five),
            (6, ChannelConfig::FiveOne),
            (8, ChannelConfig::SevenOne),
        ];
        for (n, rate) in rates.into_iter().enumerate() {
            let (count, layout) = channels[n % channels.len()];
            let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::default()).unwrap();
            let audio = mux
                .add_audio_track(Mp4AudioTrackConfig::aac(rate, count))
                .unwrap();
            mux.write_audio_sample(audio, &[0x21, 0x10], ClockTime::ZERO, ClockTime::NONE)
                .unwrap();
            let bytes = mux.finish().unwrap().into_inner();
            let reader = mp4::Mp4Reader::read_header(Cursor::new(&bytes), bytes.len() as u64)
                .expect("a readable MP4");
            let track = &reader.tracks()[&1];
            assert_eq!(track.timescale(), rate);
            assert_eq!(track.sample_freq_index().unwrap().freq(), rate);
            assert_eq!(track.channel_config().unwrap(), layout, "{count} channels");
        }
    }
}
