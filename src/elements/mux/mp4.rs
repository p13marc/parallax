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
//! // Write samples
//! mux.write_sample(video_track, &video_data, pts, dts, is_keyframe)?;
//! mux.write_sample(audio_track, &audio_data, pts, dts, true)?;
//!
//! // Finalize
//! mux.finish()?;
//! ```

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
    /// Timescale (ticks per second, default: 1000).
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
            timescale: 1000,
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
            timescale: 1000,
        }
    }

    /// Create a configuration optimized for VP9 video.
    pub fn vp9() -> Self {
        Self {
            major_brand: "isom".to_string(),
            minor_version: 512,
            compatible_brands: vec!["isom".to_string(), "iso2".to_string(), "mp41".to_string()],
            timescale: 1000,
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
///     mux.write_video_sample(video_track, &frame.data, frame.pts_ms, frame.is_keyframe)?;
/// }
///
/// // Finalize the file
/// mux.finish()?;
/// ```
pub struct Mp4Mux<W: Write + Seek> {
    writer: Mp4Writer<W>,
    stats: Mp4MuxStats,
    #[allow(dead_code)]
    timescale: u32,
    track_count: u32,
    /// Where a sample is put together for the `mp4` crate, which takes
    /// each one as a `Bytes`. One allocation, the size of the largest
    /// sample so far: a sample is split off the front and frozen, the
    /// writer copies it to the file and lets go, and with nothing else
    /// holding the storage the next sample takes it back from the start.
    scratch: bytes::BytesMut,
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
            timescale: config.timescale,
            track_count: 0,
            scratch: bytes::BytesMut::new(),
        })
    }

    /// Add a video track to the MP4 file.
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

        let track_config = TrackConfig::from(media_config);

        self.writer
            .add_track(&track_config)
            .map_err(|e| Error::Config(format!("Failed to add video track: {}", e)))?;

        self.track_count += 1;
        Ok(self.track_count)
    }

    /// Add an audio track to the MP4 file.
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

        let track_config = TrackConfig::from(media_config);

        self.writer
            .add_track(&track_config)
            .map_err(|e| Error::Config(format!("Failed to add audio track: {}", e)))?;

        self.track_count += 1;
        Ok(self.track_count)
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
    /// # Arguments
    ///
    /// * `track_id` - The track ID (returned from `add_video_track` or `add_audio_track`).
    /// * `data` - The sample data (encoded frame).
    /// * `pts_ms` - Presentation timestamp in milliseconds.
    /// * `dts_ms` - Decode timestamp in milliseconds (use same as PTS if no B-frames).
    /// * `duration_ms` - Duration of this sample in milliseconds.
    /// * `is_sync` - Whether this is a sync point (keyframe for video, always true for audio).
    pub fn write_sample(
        &mut self,
        track_id: u32,
        data: &[u8],
        pts_ms: u64,
        dts_ms: u64,
        duration_ms: u32,
        is_sync: bool,
    ) -> Result<()> {
        self.scratch.clear();
        self.scratch.extend_from_slice(data);
        self.write_scratch(track_id, pts_ms, dts_ms, duration_ms, is_sync)
    }

    /// Write what is in `scratch` as one sample.
    fn write_scratch(
        &mut self,
        track_id: u32,
        pts_ms: u64,
        dts_ms: u64,
        duration_ms: u32,
        is_sync: bool,
    ) -> Result<()> {
        // The sample used to be a fresh `Bytes` copy of the caller's slice
        // — and for H.264 a copy of a `Vec` the AVCC conversion had just
        // made: two allocations the size of the sample, per sample (#381).
        let bytes = self.scratch.split().freeze();
        let len = bytes.len();
        let sample = Mp4Sample {
            start_time: dts_ms,
            duration: duration_ms,
            rendering_offset: (pts_ms as i64 - dts_ms as i64) as i32,
            is_sync,
            bytes,
        };

        let written = self.writer.write_sample(track_id, &sample);
        // Let go before anything else: it is what gives `scratch` its
        // storage back.
        drop(sample);
        written.map_err(|e| Error::Config(format!("Failed to write sample: {}", e)))?;

        self.stats.samples_written += 1;
        self.stats.bytes_written += len as u64;

        if is_sync {
            self.stats.keyframes += 1;
        }

        Ok(())
    }

    /// Write an H.264 or HEVC access unit given in Annex-B form: each start
    /// code becomes the 4-byte length MP4 stores, as
    /// [`annex_b_to_avcc`](crate::codec::annexb::annex_b_to_avcc) would make
    /// it, without the sample existing anywhere but on its way to the file.
    pub fn write_video_sample_annex_b(
        &mut self,
        track_id: u32,
        access_unit: &[u8],
        pts_ms: u64,
        duration_ms: u32,
        is_keyframe: bool,
    ) -> Result<()> {
        self.scratch.clear();
        for nal in crate::codec::annexb::nal_units(access_unit) {
            self.scratch
                .extend_from_slice(&(nal.data.len() as u32).to_be_bytes());
            self.scratch.extend_from_slice(nal.data);
        }
        self.write_video_scratch(track_id, pts_ms, duration_ms, is_keyframe)
    }

    /// Write what is in `scratch` as one video sample, decoded when it is
    /// shown. The one way a video sample is counted, whichever form the
    /// caller had it in.
    fn write_video_scratch(
        &mut self,
        track_id: u32,
        pts_ms: u64,
        duration_ms: u32,
        is_keyframe: bool,
    ) -> Result<()> {
        self.write_scratch(track_id, pts_ms, pts_ms, duration_ms, is_keyframe)?;
        self.stats.video_samples += 1;
        Ok(())
    }

    /// Write a video sample with automatic timestamp handling.
    ///
    /// # Arguments
    ///
    /// * `track_id` - The video track ID.
    /// * `data` - The encoded video frame data.
    /// * `pts_ms` - Presentation timestamp in milliseconds.
    /// * `duration_ms` - Duration of this frame in milliseconds.
    /// * `is_keyframe` - Whether this is a keyframe (IDR frame).
    pub fn write_video_sample(
        &mut self,
        track_id: u32,
        data: &[u8],
        pts_ms: u64,
        duration_ms: u32,
        is_keyframe: bool,
    ) -> Result<()> {
        self.scratch.clear();
        self.scratch.extend_from_slice(data);
        self.write_video_scratch(track_id, pts_ms, duration_ms, is_keyframe)
    }

    /// Write an audio sample.
    ///
    /// Audio samples are always sync points.
    ///
    /// # Arguments
    ///
    /// * `track_id` - The audio track ID.
    /// * `data` - The encoded audio frame data.
    /// * `pts_ms` - Presentation timestamp in milliseconds.
    /// * `duration_ms` - Duration of this audio frame in milliseconds.
    pub fn write_audio_sample(
        &mut self,
        track_id: u32,
        data: &[u8],
        pts_ms: u64,
        duration_ms: u32,
    ) -> Result<()> {
        self.write_sample(track_id, data, pts_ms, pts_ms, duration_ms, true)?;
        self.stats.audio_samples += 1;
        Ok(())
    }

    /// Get muxer statistics.
    pub fn stats(&self) -> &Mp4MuxStats {
        &self.stats
    }

    /// Finalize the MP4 file.
    ///
    /// This writes the moov box and completes the file.
    /// The muxer cannot be used after calling this method.
    pub fn finish(mut self) -> Result<W> {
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
            .field("track_count", &self.track_count)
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

/// Configuration for the MP4 file sink.
#[derive(Debug, Clone)]
pub struct Mp4FileSinkConfig {
    /// Video width in pixels.
    pub width: u16,
    /// Video height in pixels.
    pub height: u16,
    /// Frame rate (frames per second).
    pub framerate: f32,
    /// H.264 SPS data (extracted from first keyframe if not provided).
    pub sps: Option<Vec<u8>>,
    /// H.264 PPS data (extracted from first keyframe if not provided).
    pub pps: Option<Vec<u8>>,
}

impl Mp4FileSinkConfig {
    /// Create a new MP4 file sink configuration.
    pub fn new(width: u16, height: u16) -> Self {
        Self {
            width,
            height,
            framerate: 30.0,
            sps: None,
            pps: None,
        }
    }

    /// Set the frame rate.
    pub fn with_framerate(mut self, fps: f32) -> Self {
        self.framerate = fps;
        self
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
/// This element writes H.264 encoded video frames to an MP4 file.
/// It automatically extracts SPS/PPS from the first keyframe and
/// creates a properly formatted MP4 file.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::mux::{Mp4FileSink, Mp4FileSinkConfig};
///
/// let config = Mp4FileSinkConfig::new(1920, 1080).with_framerate(30.0);
/// let sink = Mp4FileSink::new("output.mp4", config)?;
///
/// // Use in pipeline
/// pipeline.add_sink("mp4sink", sink);
/// ```
pub struct Mp4FileSink {
    path: PathBuf,
    config: Mp4FileSinkConfig,
    muxer: Option<Mp4Mux<BufWriter<File>>>,
    video_track: Option<u32>,
    frame_count: u64,
    frame_duration_ms: u64,
    /// Extracted SPS from first keyframe
    sps: Option<Vec<u8>>,
    /// Extracted PPS from first keyframe
    pps: Option<Vec<u8>>,
}

impl Mp4FileSink {
    /// Create a new MP4 file sink.
    pub fn new<P: AsRef<Path>>(path: P, config: Mp4FileSinkConfig) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let frame_duration_ms = (1000.0 / config.framerate) as u64;

        Ok(Self {
            path,
            config,
            muxer: None,
            video_track: None,
            frame_count: 0,
            frame_duration_ms,
            sps: None,
            pps: None,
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

    /// Initialize the muxer with the given SPS/PPS.
    fn initialize_muxer(&mut self, sps: &[u8], pps: &[u8]) -> Result<()> {
        let file = File::create(&self.path)?;
        let writer = BufWriter::new(file);

        let mut muxer = Mp4Mux::new(writer, Mp4MuxConfig::h264())?;

        let video_config =
            Mp4VideoTrackConfig::h264(self.config.width, self.config.height, sps, pps);
        let track_id = muxer.add_video_track(video_config)?;

        self.muxer = Some(muxer);
        self.video_track = Some(track_id);

        tracing::info!(
            "MP4 muxer initialized: {}x{} @ {} fps",
            self.config.width,
            self.config.height,
            self.config.framerate
        );

        Ok(())
    }

    /// Get the number of frames written.
    pub fn frame_count(&self) -> u64 {
        self.frame_count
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
        if let Some(muxer) = self.muxer.take() {
            muxer.finish()?;
            tracing::info!(
                "MP4 file finalized: {} frames written to {:?}",
                self.frame_count,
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
        let data = ctx.buffer().as_bytes();

        // Check if this is a keyframe (contains SPS/PPS or IDR NAL)
        let is_keyframe = data.len() > 4 && {
            // Look for IDR NAL unit (type 5) or SPS (type 7)
            let mut found_idr = false;
            let mut i = 0;
            while i + 4 < data.len() {
                if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 0 && data[i + 3] == 1 {
                    let nal_type = data[i + 4] & 0x1F;
                    if nal_type == 5 || nal_type == 7 {
                        found_idr = true;
                        break;
                    }
                    i += 4;
                } else {
                    i += 1;
                }
            }
            found_idr
        };

        // If muxer not initialized, try to extract SPS/PPS from this frame
        if self.muxer.is_none() {
            // Try config first
            let (sps, pps) = if self.config.sps.is_some() && self.config.pps.is_some() {
                (
                    self.config.sps.clone().unwrap(),
                    self.config.pps.clone().unwrap(),
                )
            } else {
                // Extract from frame data
                let (extracted_sps, extracted_pps) = Self::extract_sps_pps(data);
                match (extracted_sps, extracted_pps) {
                    (Some(s), Some(p)) => (s, p),
                    _ => {
                        // Can't initialize yet, skip this frame
                        tracing::debug!("Waiting for keyframe with SPS/PPS...");
                        return Ok(());
                    }
                }
            };

            self.sps = Some(sps.clone());
            self.pps = Some(pps.clone());
            self.initialize_muxer(&sps, &pps)?;
        }

        let muxer = self.muxer.as_mut().unwrap();
        let track_id = self.video_track.unwrap();

        // Calculate PTS and duration
        let pts_ms = self.frame_count * self.frame_duration_ms;
        let duration_ms = self.frame_duration_ms as u32;

        // Write sample
        // Annex-B in, the length-prefixed form MP4 stores out — converted
        // on the way to the file.
        muxer.write_video_sample_annex_b(track_id, data, pts_ms, duration_ms, is_keyframe)?;
        self.frame_count += 1;

        if self.frame_count.is_multiple_of(30) {
            tracing::debug!("MP4: {} frames written", self.frame_count);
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
        if let Some(muxer) = self.muxer.take()
            && let Err(e) = muxer.finish()
        {
            tracing::error!("Failed to finalize MP4 file: {}", e);
        }
    }
}

impl std::fmt::Debug for Mp4FileSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mp4FileSink")
            .field("path", &self.path)
            .field("config", &self.config)
            .field("frame_count", &self.frame_count)
            .field("initialized", &self.muxer.is_some())
            .finish()
    }
}

// ============================================================================
// Tests
// ============================================================================

// ============================================================================
// MP4 Mux Transform Element
// ============================================================================

use crate::buffer::{Buffer, MemoryHandle};
use crate::element::{Output, Transform};
use crate::memory::SharedArena;
use crate::metadata::Metadata;
use std::io::Cursor;

/// Configuration for the MP4 mux transform.
#[derive(Debug, Clone)]
pub struct Mp4MuxTransformConfig {
    /// Video width in pixels.
    pub width: u16,
    /// Video height in pixels.
    pub height: u16,
    /// Frame rate (frames per second).
    pub framerate: f32,
    /// H.264 SPS data (extracted from first keyframe if not provided).
    pub sps: Option<Vec<u8>>,
    /// H.264 PPS data (extracted from first keyframe if not provided).
    pub pps: Option<Vec<u8>>,
}

impl Mp4MuxTransformConfig {
    /// Create a new MP4 mux transform configuration.
    pub fn new(width: u16, height: u16) -> Self {
        Self {
            width,
            height,
            framerate: 30.0,
            sps: None,
            pps: None,
        }
    }

    /// Set the frame rate.
    pub fn with_framerate(mut self, fps: f32) -> Self {
        self.framerate = fps;
        self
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
/// let config = Mp4MuxTransformConfig::new(1920, 1080).with_framerate(30.0);
/// let mux = Mp4MuxTransform::new(config);
/// let sink = FileSink::new("output.mp4");
///
/// // Pipeline: ... -> H264Encoder -> Mp4MuxTransform -> FileSink
/// ```
pub struct Mp4MuxTransform {
    config: Mp4MuxTransformConfig,
    /// In-memory buffer for MP4 data
    buffer: Cursor<Vec<u8>>,
    /// The muxer (initialized when SPS/PPS is available)
    muxer: Option<Mp4Mux<Cursor<Vec<u8>>>>,
    video_track: Option<u32>,
    frame_count: u64,
    frame_duration_ms: u64,
    /// Extracted SPS from first keyframe
    sps: Option<Vec<u8>>,
    /// Extracted PPS from first keyframe
    pps: Option<Vec<u8>>,
    /// Whether we've already flushed
    flushed: bool,
}

impl Mp4MuxTransform {
    /// Create a new MP4 mux transform.
    pub fn new(config: Mp4MuxTransformConfig) -> Self {
        let frame_duration_ms = (1000.0 / config.framerate) as u64;

        Self {
            config,
            buffer: Cursor::new(Vec::new()),
            muxer: None,
            video_track: None,
            frame_count: 0,
            frame_duration_ms,
            sps: None,
            pps: None,
            flushed: false,
        }
    }

    /// Initialize the muxer with the given SPS/PPS.
    fn initialize_muxer(&mut self, sps: &[u8], pps: &[u8]) -> Result<()> {
        // Take the current buffer and create a fresh one
        let buffer = std::mem::replace(&mut self.buffer, Cursor::new(Vec::new()));
        self.buffer = buffer;

        let mut muxer = Mp4Mux::new(
            Cursor::new(Vec::with_capacity(1024 * 1024)), // Pre-allocate 1MB
            Mp4MuxConfig::h264(),
        )?;

        let video_config =
            Mp4VideoTrackConfig::h264(self.config.width, self.config.height, sps, pps);
        let track_id = muxer.add_video_track(video_config)?;

        self.muxer = Some(muxer);
        self.video_track = Some(track_id);

        tracing::info!(
            "MP4 mux transform initialized: {}x{} @ {} fps",
            self.config.width,
            self.config.height,
            self.config.framerate
        );

        Ok(())
    }

    /// Get the number of frames muxed.
    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// Check if a NAL unit is a keyframe (contains SPS, PPS, or IDR).
    fn is_keyframe(data: &[u8]) -> bool {
        if data.len() <= 4 {
            return false;
        }

        let mut i = 0;
        while i + 4 < data.len() {
            if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 0 && data[i + 3] == 1 {
                let nal_type = data[i + 4] & 0x1F;
                if nal_type == 5 || nal_type == 7 {
                    // IDR or SPS
                    return true;
                }
                i += 4;
            } else {
                i += 1;
            }
        }
        false
    }
}

impl Transform for Mp4MuxTransform {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        let data = buffer.as_bytes();

        let is_keyframe = Self::is_keyframe(data);

        // If muxer not initialized, try to extract SPS/PPS from this frame
        if self.muxer.is_none() {
            // Try config first
            let (sps, pps) = if self.config.sps.is_some() && self.config.pps.is_some() {
                (
                    self.config.sps.clone().unwrap(),
                    self.config.pps.clone().unwrap(),
                )
            } else {
                // Extract from frame data
                let (extracted_sps, extracted_pps) = Mp4FileSink::extract_sps_pps(data);
                match (extracted_sps, extracted_pps) {
                    (Some(s), Some(p)) => (s, p),
                    _ => {
                        // Can't initialize yet, skip this frame
                        tracing::debug!("MP4 mux: waiting for keyframe with SPS/PPS...");
                        return Ok(Output::none());
                    }
                }
            };

            self.sps = Some(sps.clone());
            self.pps = Some(pps.clone());
            self.initialize_muxer(&sps, &pps)?;
        }

        let muxer = self.muxer.as_mut().unwrap();
        let track_id = self.video_track.unwrap();

        // Use buffer PTS if available, otherwise calculate from frame count
        // This ensures proper timing when frames are dropped or arrive at variable rate
        let pts_ms = {
            let buffer_pts = buffer.metadata().pts;
            if buffer_pts.is_some() && buffer_pts.millis() > 0 {
                buffer_pts.millis()
            } else {
                // Fallback: calculate from frame count (for sources without PTS)
                self.frame_count * self.frame_duration_ms
            }
        };
        let duration_ms = self.frame_duration_ms as u32;

        // Write sample
        // Annex-B in, the length-prefixed form MP4 stores out — converted
        // on the way to the file.
        muxer.write_video_sample_annex_b(track_id, data, pts_ms, duration_ms, is_keyframe)?;
        self.frame_count += 1;

        if self.frame_count.is_multiple_of(30) {
            tracing::debug!(
                "MP4 mux: {} frames buffered, last pts={}ms",
                self.frame_count,
                pts_ms
            );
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

        if let Some(muxer) = self.muxer.take() {
            // Finalize the muxer and get the complete MP4 data
            let cursor = muxer.finish()?;
            let mp4_data = cursor.into_inner();

            tracing::info!(
                "MP4 mux: finalized {} frames, {} bytes",
                self.frame_count,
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
            let buffer = Buffer::new(handle, Metadata::new());

            Ok(Some(buffer))
        } else {
            tracing::warn!("MP4 mux: no muxer initialized, no output");
            Ok(None)
        }
    }
}

impl std::fmt::Debug for Mp4MuxTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mp4MuxTransform")
            .field("config", &self.config)
            .field("frame_count", &self.frame_count)
            .field("initialized", &self.muxer.is_some())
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
        assert_eq!(config.timescale, 1000);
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
                let (unit, pts, key) = (unit(n), n as u64 * 40, n.is_multiple_of(5));
                if annex_b {
                    mux.write_video_sample_annex_b(track, &unit, pts, 40, key)
                        .unwrap();
                } else {
                    let avcc = crate::codec::annexb::annex_b_to_avcc(&unit);
                    mux.write_video_sample(track, &avcc, pts, 40, key).unwrap();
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
        let config = Mp4MuxTransformConfig::new(1920, 1080)
            .with_framerate(60.0)
            .with_codec_data(vec![1, 2, 3], vec![4, 5, 6]);

        assert_eq!(config.width, 1920);
        assert_eq!(config.height, 1080);
        assert_eq!(config.framerate, 60.0);
        assert_eq!(config.sps, Some(vec![1, 2, 3]));
        assert_eq!(config.pps, Some(vec![4, 5, 6]));
    }
}
