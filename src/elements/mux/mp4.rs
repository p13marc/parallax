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
//! | Video | H.265/HEVC | High efficiency |
//! | Video | VP9 | WebM compatible |
//! | Audio | AAC | Most common |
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
//! mux.write_sample(video_track, &video_data, pts, dts, duration, is_keyframe)?;
//! mux.write_sample(audio_track, &audio_data, pts, pts, duration, true)?;
//!
//! // Finalize
//! mux.finish()?;
//! ```

use crate::clock::ClockTime;
use crate::error::{Error, Result};

use mp4::{
    AacConfig, AudioObjectType, AvcConfig, ChannelConfig, HevcConfig, MediaConfig, Mp4Config,
    Mp4Sample, Mp4Writer, SampleFreqIndex, TrackConfig, Vp9Config,
};
use std::io::{Seek, Write};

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
    /// rounding down every time, so it should divide the tracks' evenly:
    /// counted in milliseconds, a 30 fps frame of 3000 ticks was 33 ms, and
    /// the header said 297 s for a 300 s file.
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

    /// Create a configuration optimized for H.265/HEVC video.
    pub fn hevc() -> Self {
        Self {
            major_brand: "isom".to_string(),
            minor_version: 512,
            compatible_brands: vec![
                "isom".to_string(),
                "iso2".to_string(),
                "hev1".to_string(),
                "mp41".to_string(),
            ],
            timescale: VIDEO_TIMESCALE,
        }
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
#[derive(Debug, Clone)]
pub enum VideoCodecConfig {
    /// H.264/AVC configuration.
    H264 {
        /// Sequence Parameter Set (raw bytes without start code).
        sps: Vec<u8>,
        /// Picture Parameter Set (raw bytes without start code).
        pps: Vec<u8>,
    },
    /// H.265/HEVC configuration.
    /// Note: mp4 crate v0.14 only stores dimensions, not VPS/SPS/PPS.
    H265,
    /// VP9 configuration.
    /// Note: mp4 crate v0.14 only stores dimensions.
    Vp9,
}

impl Mp4VideoTrackConfig {
    /// Create H.264/AVC video track configuration.
    ///
    /// # Arguments
    ///
    /// * `width` - Video width in pixels.
    /// * `height` - Video height in pixels.
    /// * `sps` - Sequence Parameter Set (raw bytes without start code).
    /// * `pps` - Picture Parameter Set (raw bytes without start code).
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

    /// Create H.265/HEVC video track configuration.
    ///
    /// # Arguments
    ///
    /// * `width` - Video width in pixels.
    /// * `height` - Video height in pixels.
    ///
    /// Note: The mp4 crate v0.14 does not store VPS/SPS/PPS for HEVC.
    pub fn hevc(width: u16, height: u16) -> Self {
        Self {
            width,
            height,
            codec: VideoCodecConfig::H265,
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
        /// AAC profile (1 = AAC-LC, 2 = HE-AAC, etc.).
        profile: u8,
    },
}

impl Mp4AudioTrackConfig {
    /// Create AAC audio track configuration.
    ///
    /// # Arguments
    ///
    /// * `sample_rate` - Sample rate in Hz (e.g., 44100, 48000).
    /// * `channels` - Number of channels (1 = mono, 2 = stereo).
    pub fn aac(sample_rate: u32, channels: u8) -> Self {
        Self {
            sample_rate,
            channels,
            codec: AudioCodecConfig::Aac {
                profile: 2, // AAC-LC
            },
        }
    }

    /// Create AAC audio track configuration with custom profile.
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
    writer: Mp4Writer<W>,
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
    /// The open sample's bytes.
    open_bytes: bytes::BytesMut,
    /// The last duration a sample was given, for a last sample that states
    /// none.
    last_duration: u32,
}

#[derive(Debug, Clone, Copy)]
struct OpenSample {
    /// Decode time, in the track's timescale.
    dts: u64,
    /// Presentation minus decode time, in the track's timescale.
    cts: i32,
    sync: bool,
    /// What the producer said it lasts: read only if nothing comes after.
    stated: ClockTime,
    dts_ns: ClockTime,
}

/// `ns` nanoseconds in `timescale` ticks, rounded. Durations are differences
/// of these, so rounding never accumulates.
fn ticks(ns: u64, timescale: u32) -> u64 {
    ((u128::from(ns) * u128::from(timescale) + 500_000_000) / 1_000_000_000) as u64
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

        let mp4_writer = Mp4Writer::write_start(writer, &mp4_config)
            .map_err(|e| Error::Config(format!("Failed to write MP4 header: {}", e)))?;

        Ok(Self {
            writer: mp4_writer,
            stats: Mp4MuxStats::default(),
            tracks: Vec::new(),
            scratch: bytes::BytesMut::new(),
        })
    }

    /// Add a video track to the MP4 file, counted at 90 kHz.
    ///
    /// Returns the track ID (1-based).
    pub fn add_video_track(&mut self, config: Mp4VideoTrackConfig) -> Result<u32> {
        let media_config = match config.codec {
            VideoCodecConfig::H264 { sps, pps } => MediaConfig::AvcConfig(AvcConfig {
                width: config.width,
                height: config.height,
                seq_param_set: sps,
                pic_param_set: pps,
            }),
            VideoCodecConfig::H265 => MediaConfig::HevcConfig(HevcConfig {
                width: config.width,
                height: config.height,
            }),
            VideoCodecConfig::Vp9 => MediaConfig::Vp9Config(Vp9Config {
                width: config.width,
                height: config.height,
            }),
        };
        self.add_track(media_config, VIDEO_TIMESCALE, true, "video")
    }

    /// Add an audio track to the MP4 file, counted at its sample rate.
    ///
    /// Returns the track ID (1-based).
    pub fn add_audio_track(&mut self, config: Mp4AudioTrackConfig) -> Result<u32> {
        let media_config = match config.codec {
            AudioCodecConfig::Aac { profile } => {
                let freq_index = Self::sample_rate_to_index(config.sample_rate);
                let chan_conf = Self::channels_to_config(config.channels);
                let audio_profile = Self::profile_to_audio_object_type(profile);

                MediaConfig::AacConfig(AacConfig {
                    bitrate: 0, // Unknown/VBR
                    profile: audio_profile,
                    freq_index,
                    chan_conf,
                })
            }
        };
        if config.sample_rate == 0 {
            return Err(Error::Config("mp4mux: an audio track at 0 Hz".into()));
        }
        self.add_track(media_config, config.sample_rate, false, "audio")
    }

    fn add_track(
        &mut self,
        media_config: MediaConfig,
        timescale: u32,
        video: bool,
        kind: &str,
    ) -> Result<u32> {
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
        });
        Ok(self.tracks.len() as u32)
    }

    /// Convert sample rate to AAC frequency index.
    fn sample_rate_to_index(sample_rate: u32) -> SampleFreqIndex {
        match sample_rate {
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
            _ => SampleFreqIndex::Freq44100, // Default to 44100 Hz
        }
    }

    /// Convert channel count to ChannelConfig.
    fn channels_to_config(channels: u8) -> ChannelConfig {
        match channels {
            1 => ChannelConfig::Mono,
            2 => ChannelConfig::Stereo,
            3 => ChannelConfig::Three,
            4 => ChannelConfig::Four,
            5 => ChannelConfig::Five,
            6 => ChannelConfig::FiveOne,
            8 => ChannelConfig::SevenOne,
            _ => ChannelConfig::Stereo, // Default to stereo
        }
    }

    /// Convert profile number to AudioObjectType.
    fn profile_to_audio_object_type(profile: u8) -> AudioObjectType {
        match profile {
            1 => AudioObjectType::AacMain,
            2 => AudioObjectType::AacLowComplexity,
            3 => AudioObjectType::AacScalableSampleRate,
            4 => AudioObjectType::AacLongTermPrediction,
            5 => AudioObjectType::SpectralBandReplication,
            _ => AudioObjectType::AacLowComplexity, // Default to AAC-LC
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
    /// * `duration` - How long the producer says it lasts, `ZERO` or `NONE`
    ///   if it says nothing. Only a track's last sample reads it.
    /// * `is_sync` - Whether this is a sync point (keyframe for video, always true for audio).
    ///
    /// # Errors
    ///
    /// A sample with no PTS or DTS, a decode time that goes back, and a
    /// gap or a reordering too large for the file's 32-bit fields.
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
        if pts.is_none() || dts.is_none() {
            return Err(Error::Element(format!(
                "mp4mux: a sample on track {track_id} with no timestamp"
            )));
        }
        let track = &self.tracks[index];
        let (dts_ticks, pts_ticks) = (
            ticks(dts.nanos(), track.timescale),
            ticks(pts.nanos(), track.timescale),
        );
        let cts = i32::try_from(pts_ticks as i64 - dts_ticks as i64).map_err(|_| {
            Error::Element(format!(
                "mp4mux: PTS {pts} and DTS {dts} are too far apart for a sample's offset"
            ))
        })?;
        if let Some(open) = track.open {
            // A decode time that does not advance would close the held
            // sample at a duration of zero: every frame of a producer that
            // stamps nothing (`pts` ZERO throughout) shown at one instant.
            // That is refused, not written (review 1043).
            if dts_ticks == open.dts {
                return Err(Error::Element(format!(
                    "mp4mux: two samples on track {track_id} decode at {dts}. Each sample's \
                     duration is the gap to the next one's decode time, so a stream must \
                     state when each of its buffers is due"
                )));
            }
            let Some(gap) = dts_ticks.checked_sub(open.dts) else {
                return Err(Error::Element(format!(
                    "mp4mux: track {track_id}'s decode time went back from {} to {dts}. \
                     A stream with B-frames needs its decode times stated, and a producer \
                     that gives its PTS as the DTS (Matroska input) cannot be muxed to MP4 \
                     yet (#650)",
                    open.dts_ns
                )));
            };
            let duration = u32::try_from(gap).map_err(|_| {
                Error::Element(format!(
                    "mp4mux: a gap of {gap} ticks on track {track_id} does not fit a sample \
                     duration"
                ))
            })?;
            self.write_open(index, duration)?;
        }

        let len = self.scratch.len() as u64;
        let track = &mut self.tracks[index];
        std::mem::swap(&mut track.open_bytes, &mut self.scratch);
        track.open = Some(OpenSample {
            dts: dts_ticks,
            cts,
            sync: is_sync,
            stated,
            dts_ns: dts,
        });
        self.stats.samples_written += 1;
        self.stats.bytes_written += len;
        if is_sync {
            self.stats.keyframes += 1;
        }
        if track.video {
            self.stats.video_samples += 1;
        } else {
            self.stats.audio_samples += 1;
        }
        Ok(())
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
            start_time: open.dts,
            duration,
            rendering_offset: open.cts,
            is_sync: open.sync,
            bytes: track.open_bytes.split().freeze(),
        };
        let written = self.writer.write_sample(index as u32 + 1, &sample);
        // Let go before anything else: it is what gives `open_bytes` its
        // storage back.
        drop(sample);
        written.map_err(|e| Error::Config(format!("Failed to write sample: {}", e)))?;
        track.last_duration = duration;
        Ok(())
    }

    /// How long track `index`'s last sample lasts: what it said, else what
    /// the one before it lasted, else a frame at 30 fps or an AAC frame.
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
        if track.video {
            VIDEO_TIMESCALE / 30
        } else {
            AAC_FRAME
        }
    }

    /// Write an H.264 or HEVC access unit given in Annex-B form: each start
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

    /// Get muxer statistics: the samples taken, the newest of each track
    /// included, which is written once the next one or `finish` says how
    /// long it is.
    pub fn stats(&self) -> &Mp4MuxStats {
        &self.stats
    }

    /// Finalize the MP4 file.
    ///
    /// This writes each track's last sample and the moov box.
    /// The muxer cannot be used after calling this method.
    pub fn finish(mut self) -> Result<W> {
        for index in 0..self.tracks.len() {
            let duration = self.last_duration(index);
            self.write_open(index, duration)?;
        }
        self.writer
            .write_end()
            .map_err(|e| Error::Config(format!("Failed to finalize MP4: {}", e)))?;

        Ok(self.writer.into_writer())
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
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

/// The H.264 track [`Mp4FileSink`] and [`Mp4MuxTransform`] write: set up
/// from the first keyframe — its parameter sets, unless given, and its
/// picture size from `Metadata::coded_video_dims`, which every encoder and
/// container demuxer in the tree stamps (#590: the size was taken at
/// construction, and a 2560×1440 stream was written as whatever the
/// constructor said) — and timed by each access unit's own PTS and DTS
/// (#554: by a frame count at a fixed whole-millisecond duration).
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
    fn take(
        &mut self,
        buffer: &Buffer,
        codec_data: (&Option<Vec<u8>>, &Option<Vec<u8>>),
        what: &str,
        open: impl FnOnce() -> Result<W>,
    ) -> Result<()> {
        let data = buffer.as_bytes();
        let meta = buffer.metadata();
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
        // on the way to the file.
        muxer.write_video_sample_annex_b(
            self.track,
            data,
            meta.pts,
            meta.effective_dts(),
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

    /// Set the H.264 SPS/PPS data.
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
/// `Metadata::coded_video_dims` (an error if it has none). Each frame is
/// timed by its own PTS and DTS, so a dropped frame leaves its gap and a
/// B-frame stream is presented in order.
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

    /// Extract SPS and PPS from H.264 NAL units.
    ///
    /// Delegates to [`annexb::extract_param_sets`](crate::codec::annexb::extract_param_sets);
    /// this shim exists only so callers of the sink keep working.
    pub fn extract_sps_pps(data: &[u8]) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
        crate::codec::annexb::extract_param_sets(data)
    }

    /// Convert Annex-B format to AVCC (length-prefixed) format, as MP4 requires.
    ///
    /// Delegates to [`annexb::annex_b_to_avcc`](crate::codec::annexb::annex_b_to_avcc).
    /// The sink itself no longer calls it: it hands the access unit to
    /// [`Mp4Mux::write_video_sample_annex_b`], which writes the same bytes
    /// without making this `Vec`.
    pub fn annex_b_to_avcc(data: &[u8]) -> Vec<u8> {
        crate::codec::annexb::annex_b_to_avcc(data)
    }

    /// Get the number of frames written.
    pub fn frame_count(&self) -> u64 {
        self.track.frames
    }

    /// Finalize and close the MP4 file.
    ///
    /// In a pipeline this happens by itself: the executor calls
    /// [`Sink::finish`](crate::element::Sink::finish) at EOS. This
    /// `self`-consuming form is for the standalone muxer.
    pub fn finish(mut self) -> Result<()> {
        self.finalize()
    }

    /// The finalization both the trait hook and [`finish`](Self::finish)
    /// share. Idempotent — the muxer is taken, so a second call does nothing,
    /// which is what lets `Drop` stay a backstop for an aborted pipeline.
    fn finalize(&mut self) -> Result<()> {
        if self.track.finish()?.is_some() {
            tracing::info!(
                "MP4 file finalized: {} frames written to {:?}",
                self.track.frames,
                self.path
            );
        }
        Ok(())
    }
}

impl Sink for Mp4FileSink {
    fn input_media_caps(&self) -> crate::format::ElementMediaCaps {
        // Accept H.264 encoded video
        use crate::format::{
            ElementMediaCaps, FormatCaps, FormatMemoryCap, MemoryCaps, VideoCodec,
        };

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
/// outright — no hook runs — and an MP4 whose `moov` was never written is not
/// a file at all.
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
            .field("initialized", &self.track.muxer.is_some())
            .finish()
    }
}

// ============================================================================
// MP4 Mux Transform Element
// ============================================================================

use crate::buffer::{Buffer, MemoryHandle};
use crate::element::{Output, Transform};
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

    /// Set the H.264 SPS/PPS data.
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
    /// Whether we've already flushed
    flushed: bool,
}

impl Mp4MuxTransform {
    /// Create a new MP4 mux transform.
    pub fn new(config: Mp4MuxTransformConfig) -> Self {
        Self {
            config,
            track: H264Track::new(),
            flushed: false,
        }
    }

    /// Get the number of frames muxed.
    pub fn frame_count(&self) -> u64 {
        self.track.frames
    }
}

impl Transform for Mp4MuxTransform {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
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

    fn flush(&mut self) -> Result<Output> {
        Output::drain(|| self.flush_one())
    }

    fn input_media_caps(&self) -> crate::format::ElementMediaCaps {
        // Accept H.264 encoded video
        use crate::format::{
            ElementMediaCaps, FormatCaps, FormatMemoryCap, MemoryCaps, VideoCodec,
        };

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
    /// One buffer of what is still held; `None` when there is no more.
    fn flush_one(&mut self) -> Result<Option<Buffer>> {
        if self.flushed {
            return Ok(None);
        }
        self.flushed = true;

        let Some(cursor) = self.track.finish()? else {
            tracing::warn!("MP4 mux: no muxer initialized, no output");
            return Ok(None);
        };
        let mp4_data = cursor.into_inner();

        tracing::info!(
            "MP4 mux: finalized {} frames, {} bytes",
            self.track.frames,
            mp4_data.len()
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
            .field("initialized", &self.track.muxer.is_some())
            .field("flushed", &self.flushed)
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
    fn test_sample_rate_to_index() {
        assert_eq!(
            Mp4Mux::<Cursor<Vec<u8>>>::sample_rate_to_index(44100),
            SampleFreqIndex::Freq44100
        );
        assert_eq!(
            Mp4Mux::<Cursor<Vec<u8>>>::sample_rate_to_index(48000),
            SampleFreqIndex::Freq48000
        );
        assert_eq!(
            Mp4Mux::<Cursor<Vec<u8>>>::sample_rate_to_index(96000),
            SampleFreqIndex::Freq96000
        );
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
        let mut data = if key {
            vec![
                0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1f, 0, 0, 0, 1, 0x68, 0xce, 0, 0, 0, 1, 0x65,
            ]
        } else {
            vec![0, 0, 0, 1, 0x41]
        };
        data.extend((0..200).map(|i| 0x80 | (i as u8 & 0x3f)));
        let arena = SharedArena::new(data.len(), 1).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..data.len()].copy_from_slice(&data);
        let mut meta = Metadata::from_pts(ClockTime::from_millis(pts_ms));
        meta.dts = ClockTime::from_millis(dts_ms);
        meta.set_coded_video_dims(crate::format::VideoCodec::H264, 2560, 1440);
        if key {
            meta = meta.keyframe();
        }
        Buffer::new(MemoryHandle::with_len(slot, data.len()), meta)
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

    /// A stream whose producer stamps no picture size is sized by its SPS
    /// (#590, before review): the MPEG-TS demuxer stamps no geometry, and
    /// TS → MP4 was refused.
    #[test]
    fn a_stream_without_a_stated_size_is_sized_by_its_sps() {
        let mut mux = Mp4MuxTransform::new(Mp4MuxTransformConfig::new());
        // ffmpeg/libx264's SPS for 1920x1080, cropped from 68 macroblock rows.
        let sps = [
            0x67, 0x64, 0x00, 0x28, 0xac, 0xd9, 0x40, 0x78, 0x02, 0x27, 0xe5, 0xc0, 0x44, 0x00,
            0x00, 0x03, 0x00, 0x04, 0x00, 0x00, 0x03, 0x00, 0xc8, 0x3c, 0x60, 0xc6, 0x58,
        ];
        let mut data = vec![0, 0, 0, 1];
        data.extend_from_slice(&sps);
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
}
