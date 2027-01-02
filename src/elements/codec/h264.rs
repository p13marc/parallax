//! H.264/AVC codec elements using OpenH264.
//!
//! This module provides H.264 encoding and decoding using Cisco's OpenH264 library.
//! The library is BSD-2 licensed and the source code is bundled with the crate.
//!
//! # Example - Encoding
//!
//! ```rust,ignore
//! use parallax::elements::codec::{H264Encoder, H264EncoderConfig};
//!
//! // Create encoder for 1920x1080 video
//! let config = H264EncoderConfig::new();
//! let mut encoder = H264Encoder::new(config)?;
//!
//! // Encode YUV frames
//! let encoded = encoder.encode_yuv420_at(&yuv_data, 1920, 1080)?;
//! ```
//!
//! # Example - Decoding
//!
//! ```rust,ignore
//! use parallax::elements::codec::H264Decoder;
//!
//! let mut decoder = H264Decoder::new()?;
//!
//! // Decode NAL units
//! if let Some(frame) = decoder.decode(&nal_data)? {
//!     // Process decoded YUV frame
//!     let yuv_data = frame.yuv_data();
//! }
//! ```

use super::Controllable;
use super::common::{FrameId, FramePlane, InFlight, PacketOf, PacketSink, VideoFrameRef};
use crate::buffer::Buffer;
use crate::control::{EncoderStatsHandle, RateControlMode};
use crate::element::{Output, Transform};
use crate::error::{Error, Result};
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::Metadata;

use std::collections::VecDeque;

use openh264::OpenH264API;
use openh264::decoder::{DecodedYUV, Decoder};
use openh264::encoder::{BitRate, Encoder, EncoderConfig, FrameRate, IntraFramePeriod, QpRange};
use openh264::formats::YUVSource;

// ============================================================================
// Encoder Configuration
// ============================================================================

/// How the encoder manages SPS/PPS parameter-set IDs (mirrors OpenH264's
/// `eSpsPpsIdStrategy`).
///
/// Note: with OpenH264 0.9.x, the parameter sets themselves are written at
/// the start of **every** IDR access unit under every strategy (verified by
/// the mid-stream-join regression test below), so any keyframe is a
/// self-contained decoder entry point regardless of this setting. The
/// strategy only governs how the SPS/PPS *IDs* evolve across IDRs —
/// `IncreasingId` lets decoders detect missed IDRs, the listing variants
/// maintain parameter-set lists for multi-stream scenarios.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SpsPpsStrategy {
    /// Constant SPS/PPS ID across the whole encode session (OpenH264's and
    /// this crate's default).
    #[default]
    ConstantId,
    /// Increment the SPS/PPS ID with each IDR, letting decoders detect
    /// missing IDR frames.
    IncreasingId,
    /// Use SPS in the existing list if possible.
    SpsListing,
    /// SPS listing with increasing PPS IDs.
    SpsListingAndPpsIncreasing,
    /// Full SPS/PPS listing.
    SpsPpsListing,
}

impl SpsPpsStrategy {
    fn to_openh264(self) -> openh264::encoder::SpsPpsStrategy {
        use openh264::encoder::SpsPpsStrategy as O;
        match self {
            Self::ConstantId => O::ConstantId,
            Self::IncreasingId => O::IncreasingId,
            Self::SpsListing => O::SpsListing,
            Self::SpsListingAndPpsIncreasing => O::SpsListingAndPpsIncreasing,
            Self::SpsPpsListing => O::SpsPpsListing,
        }
    }
}

/// Map the crate-wide [`RateControlMode`] onto OpenH264's `iRCMode`.
fn rate_control_to_openh264(mode: RateControlMode) -> openh264::encoder::RateControlMode {
    use openh264::encoder::RateControlMode as O;
    match mode {
        RateControlMode::Quality => O::Quality,
        RateControlMode::Bitrate => O::Bitrate,
        RateControlMode::BufferBased => O::Bufferbased,
        RateControlMode::Timestamp => O::Timestamp,
        RateControlMode::Off => O::Off,
    }
}

/// H.264 profile (decoder compatibility).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    /// Baseline: no B-frames or CABAC. The most widely decodable.
    Baseline,
    /// Main: CABAC and B-frames. The usual choice for streaming.
    Main,
    /// High: Main plus 8x8 transforms. Best compression, still ubiquitous.
    High,
}

impl Profile {
    fn to_openh264(self) -> openh264::encoder::Profile {
        use openh264::encoder::Profile as O;
        match self {
            Self::Baseline => O::Baseline,
            Self::Main => O::Main,
            Self::High => O::High,
        }
    }
}

/// Encoder complexity: CPU spent per frame.
///
/// The knob to reach for when encoding cannot keep up — cheaper than dropping
/// resolution, and invisible to the receiver.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Complexity {
    /// Fastest, lowest quality per bit.
    Low,
    /// OpenH264's default.
    #[default]
    Medium,
    /// Slowest, best quality per bit.
    High,
}

impl Complexity {
    fn to_openh264(self) -> openh264::encoder::Complexity {
        use openh264::encoder::Complexity as O;
        match self {
            Self::Low => O::Low,
            Self::Medium => O::Medium,
            Self::High => O::High,
        }
    }
}

/// What kind of content is being encoded, which tunes the encoder's heuristics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum UsageType {
    /// Camera video, real-time (the default).
    #[default]
    CameraRealtime,
    /// Screen content, real-time — for `ScreenCaptureSrc` and friends, where
    /// sharp edges and static regions dominate.
    ScreenRealtime,
    /// Camera video, non-real-time (offline transcode).
    CameraNonRealtime,
    /// Screen content, non-real-time.
    ScreenNonRealtime,
}

impl UsageType {
    fn to_openh264(self) -> openh264::encoder::UsageType {
        use openh264::encoder::UsageType as O;
        match self {
            Self::CameraRealtime => O::CameraVideoRealTime,
            Self::ScreenRealtime => O::ScreenContentRealTime,
            Self::CameraNonRealtime => O::CameraVideoNonRealTime,
            Self::ScreenNonRealtime => O::ScreenContentNonRealTime,
        }
    }
}

/// H.264 encoder configuration.
///
/// Carries **no dimensions**. Geometry travels in-band, in [`Metadata`], and the
/// encoder takes it from each frame — OpenH264 re-initialises itself on a size
/// change and emits a fresh IDR, so a mid-stream resize is free. Config
/// dimensions would be a value that *looks* authoritative and is silently
/// ignored the moment a scaler is in the graph.
#[derive(Debug, Clone)]
pub struct H264EncoderConfig {
    /// Target bitrate in bits per second.
    ///
    /// Defaults to 2 Mbps — a real budget, not `0`. Under the default
    /// [`RateControlMode::Bitrate`] a target of `0` is rejected at construction
    /// rather than silently handed to OpenH264, which would fall back to its own
    /// ~120 kbps default and drop most frames of real content.
    pub bitrate_bps: u32,
    /// Maximum frame rate in Hz.
    pub max_frame_rate: f32,
    /// Target quantization parameter (0-51, lower = better quality, larger
    /// files). Default is 26. The encoder's rate control is constrained to
    /// a QP band of ±4 around this value, so it keeps some freedom to meet
    /// `bitrate_bps` while staying near the requested quality.
    pub qp: u8,
    /// Enable scene change detection.
    pub scene_change_detect: bool,
    /// Keyframe interval in frames: an IDR is emitted every N frames
    /// (0 = encoder decides). Late joiners on a stream wait at most one
    /// interval for a decodable frame.
    pub keyframe_interval: u32,
    /// Encoding threads. Two or more cut every picture into that many slices
    /// and encode them side by side; 0 and 1 are one slice on one thread.
    /// See [`threads`](Self::threads).
    pub num_threads: u32,
    /// SPS/PPS parameter-set ID strategy (see [`SpsPpsStrategy`]).
    pub sps_pps_strategy: SpsPpsStrategy,
    /// How strictly [`bitrate_bps`](Self::bitrate_bps) is honoured (see
    /// [`RateControlMode`]). Defaults to `Bitrate`: this crate's reason to exist
    /// is holding a bandwidth budget, and OpenH264's quality-first default makes
    /// the budget advisory.
    ///
    /// Changeable on a running encoder via
    /// [`EncoderControl::set_rate_control`](crate::control::EncoderControl::set_rate_control).
    pub rate_control: RateControlMode,
    /// Cap on the size of each emitted NAL unit, in bytes.
    ///
    /// `None` (the default) emits one slice per frame. Setting this to just
    /// under the path MTU (~1200 bytes for RTP over Ethernet) makes the encoder
    /// produce packet-sized NALs, so the payloader does not have to fragment
    /// every slice.
    pub max_slice_len: Option<u32>,
    /// Whether rate control may **drop frames** to hold the bitrate target.
    ///
    /// Defaults to `false` — spend quality, not frames. OpenH264 turns skipping
    /// on whenever a bitrate target is set, and it has a sharp edge: under a
    /// tight target the encoder simply emits *nothing* for some input frames, so
    /// a pipeline expecting one packet per frame quietly gets fewer and every
    /// downstream fps/kbps figure is wrong. An upstream
    /// [`Throttle`](crate::elements::Throttle) is the way to shed frames
    /// deliberately.
    ///
    /// Changeable on a running encoder via
    /// [`EncoderControl::set_skip_frames`](crate::control::EncoderControl::set_skip_frames).
    pub skip_frames: bool,
    /// H.264 profile. `None` lets OpenH264 choose.
    pub profile: Option<Profile>,
    /// CPU spent per frame (see [`Complexity`]).
    pub complexity: Complexity,
    /// Content type, which tunes the encoder's heuristics (see [`UsageType`]).
    pub usage_type: UsageType,
}

impl H264EncoderConfig {
    /// Create a new encoder configuration.
    ///
    /// No dimensions: the encoder encodes whatever each buffer declares.
    pub fn new() -> Self {
        Self {
            bitrate_bps: 2_000_000,
            max_frame_rate: 30.0,
            qp: 26,
            scene_change_detect: true,
            keyframe_interval: 0,
            num_threads: 0,
            sps_pps_strategy: SpsPpsStrategy::default(),
            rate_control: RateControlMode::default(),
            max_slice_len: None,
            skip_frames: false,
            profile: None,
            complexity: Complexity::default(),
            usage_type: UsageType::default(),
        }
    }

    /// Set the target bitrate in bits per second.
    pub fn bitrate(mut self, bps: u32) -> Self {
        self.bitrate_bps = bps;
        self
    }

    /// Set the maximum frame rate.
    pub fn frame_rate(mut self, fps: f32) -> Self {
        self.max_frame_rate = fps;
        self
    }

    /// Set the quantization parameter (0-51).
    pub fn qp(mut self, qp: u8) -> Self {
        self.qp = qp.min(51);
        self
    }

    /// Set the keyframe interval.
    pub fn keyframe_interval(mut self, interval: u32) -> Self {
        self.keyframe_interval = interval;
        self
    }

    /// Encode each picture on `threads` threads, as that many slices.
    ///
    /// OpenH264 runs one thread per slice, so more threads means more slices:
    /// a picture in `threads` horizontal bands, each a NAL unit of its own.
    /// Every decoder takes that; what it costs is a little compression — a
    /// band cannot predict from its neighbour — in exchange for most of a
    /// core per band. Worth it when one encode has to keep up with a camera
    /// (1080p at 60 fps does not fit on one core of a laptop) and not when
    /// many encoders already share the cores between them.
    ///
    /// OpenH264 has four threads at most; more is read as four.
    ///
    /// 0 and 1 leave the picture whole, on one thread — which is what every
    /// value did before this was wired up. With
    /// [`max_slice_len`](Self::max_slice_len) set, that decides the slices
    /// and this is ignored.
    pub fn threads(mut self, threads: u32) -> Self {
        self.num_threads = threads;
        self
    }

    /// Set the SPS/PPS emission strategy (see [`SpsPpsStrategy`]).
    pub fn sps_pps_strategy(mut self, strategy: SpsPpsStrategy) -> Self {
        self.sps_pps_strategy = strategy;
        self
    }

    /// Set how strictly the bitrate target is honoured (see [`RateControlMode`]).
    ///
    /// Pair [`RateControlMode::Bitrate`] with [`bitrate`](Self::bitrate) when
    /// the link is the constraint.
    pub fn rate_control(mut self, mode: RateControlMode) -> Self {
        self.rate_control = mode;
        self
    }

    /// Cap the size of each emitted NAL unit, in bytes (see
    /// [`max_slice_len`](Self::max_slice_len)).
    pub fn max_slice_len(mut self, bytes: u32) -> Self {
        self.max_slice_len = Some(bytes);
        self
    }

    /// Allow or forbid rate control dropping frames to hold the bitrate target
    /// (see [`skip_frames`](Self::skip_frames)).
    pub fn skip_frames(mut self, skip: bool) -> Self {
        self.skip_frames = skip;
        self
    }

    /// Set the H.264 profile.
    pub fn profile(mut self, profile: Profile) -> Self {
        self.profile = Some(profile);
        self
    }

    /// Set the encoder complexity (CPU per frame).
    pub fn complexity(mut self, complexity: Complexity) -> Self {
        self.complexity = complexity;
        self
    }

    /// Set the content type (camera vs screen, real-time vs not).
    pub fn usage_type(mut self, usage: UsageType) -> Self {
        self.usage_type = usage;
        self
    }

    /// Create a configuration for low-latency streaming.
    pub fn low_latency() -> Self {
        Self::new()
            .frame_rate(30.0)
            .keyframe_interval(30) // Keyframe every second at 30fps
            .qp(28) // Slightly lower quality for speed
    }

    /// Create a configuration for high-quality encoding.
    pub fn high_quality() -> Self {
        Self::new()
            .frame_rate(30.0)
            .keyframe_interval(120) // Keyframe every 4 seconds
            .qp(20) // Higher quality
    }
}

impl Default for H264EncoderConfig {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Encoder
// ============================================================================

/// H.264 encoder using OpenH264.
///
/// Encodes YUV420 frames to H.264 NAL units.
pub struct H264Encoder {
    encoder: Encoder,
    config: H264EncoderConfig,
    /// Frames, bytes, rate-control drops and encode time — readable while the
    /// element is inside its executor task (see [`Self::stats`]).
    stats: EncoderStatsHandle,
    /// Geometry of the last frame encoded. Observability and change detection
    /// only — it is *never* a fallback, because geometry travels in-band.
    dims: Option<(u32, u32)>,
    /// Whether `encoder` has been told about its slices yet (see
    /// [`slice_for_threads`]). Cleared wherever the encoder is replaced.
    sliced: Slicing,
    /// Runtime control: keyframe requests plus bitrate/GOP/QP changes (shared
    /// with [`Self::control()`] and [`Self::keyframe_handle`]).
    control: super::EncoderControl,
    /// The control generation last applied to the encoder.
    applied_generation: u64,
    /// Arena for output buffer allocation, sized by the executor at start.
    output: OutputArena,
    /// Consecutive QoS-underflow reports seen (#184). Skip-frames toggles
    /// only on the second consecutive strong report — a rebuild costs an
    /// IDR, so a flapping signal must not thrash the encoder.
    qos_underflows: u32,
}

/// Build an OpenH264 encoder from our config.
///
/// Shared by [`H264Encoder::new`] and the runtime reconfigure path, so
/// start-time and live settings can never drift apart.
fn build_encoder(config: &H264EncoderConfig) -> Result<Encoder> {
    // Bitrate mode with no target is a trap: OpenH264 falls back to its own
    // ~120 kbps default and drops most frames of real content. Refuse instead.
    if config.rate_control == RateControlMode::Bitrate && config.bitrate_bps == 0 {
        return Err(Error::Config(
            "H264Encoder: RateControlMode::Bitrate needs a bitrate target — set \
             H264EncoderConfig::bitrate(), or pick RateControlMode::Quality"
                .into(),
        ));
    }

    let mut encoder_config = EncoderConfig::new();

    if config.bitrate_bps > 0 {
        encoder_config = encoder_config.bitrate(BitRate::from_bps(config.bitrate_bps));
    }

    encoder_config = encoder_config.skip_frames(config.skip_frames);

    // The QP band is what rate control has to work with.
    //
    // In Bitrate mode with frame skipping off — this crate's default — OpenH264
    // can only hold the target by raising QP, and a ±4 band around the target
    // does not give it enough room: the target is then simply missed (OpenH264
    // even warns that the bitrate "can't be controlled" without frame skipping).
    // So the band opens all the way down in quality: `qp` becomes a quality
    // *ceiling* the encoder may fall below to make budget, which is exactly
    // "spend quality, not frames".
    //
    // In every other mode `qp` is a target and the tight band around it is the
    // point.
    let qp = config.qp.min(51);
    let qp_range = if config.rate_control == RateControlMode::Bitrate && !config.skip_frames {
        QpRange::new(qp.saturating_sub(4), 51)
    } else {
        QpRange::new(qp.saturating_sub(4), (qp + 4).min(51))
    };

    encoder_config = encoder_config
        .max_frame_rate(FrameRate::from_hz(config.max_frame_rate))
        .scene_change_detect(config.scene_change_detect)
        .num_threads(config.num_threads as u16)
        .qp(qp_range)
        .intra_frame_period(IntraFramePeriod::from_num_frames(config.keyframe_interval))
        .sps_pps_strategy(config.sps_pps_strategy.to_openh264())
        .rate_control_mode(rate_control_to_openh264(config.rate_control))
        .complexity(config.complexity.to_openh264())
        .usage_type(config.usage_type.to_openh264());

    if let Some(max_slice_len) = config.max_slice_len {
        encoder_config = encoder_config.max_slice_len(max_slice_len);
    }
    if let Some(profile) = config.profile {
        encoder_config = encoder_config.profile(profile.to_openh264());
    }

    let api = OpenH264API::from_source();
    Encoder::with_api_config(api, encoder_config)
        .map_err(|e| Error::Config(format!("Failed to create H.264 encoder: {:?}", e)))
}

impl H264Encoder {
    /// Create a new H.264 encoder with the given configuration.
    pub fn new(config: H264EncoderConfig) -> Result<Self> {
        let encoder = build_encoder(&config)?;

        // Sized by the executor from link capacity, with a 1 MiB slot floor
        // that an encoded frame is usually well under. A keyframe at 4K or a
        // high bitrate is not, and the arena grows to it (#569: a packet
        // over the slot was an error, and the run ended on it).
        let output = OutputArena::new(defaults::VIDEO_ENCODER_SLOT_COUNT)
            .with_min_slot_size(1024 * 1024)
            .grow_to_fit();

        Ok(Self {
            encoder,
            config,
            stats: EncoderStatsHandle::default(),
            dims: None,
            sliced: Slicing::Pending,
            control: super::EncoderControl::new(),
            applied_generation: 0,
            output,
            qos_underflows: 0,
        })
    }

    /// The geometry of the last frame encoded, if any.
    ///
    /// `None` before the first frame: this encoder takes its size from the data,
    /// so until data arrives it does not have one.
    pub fn dimensions(&self) -> Option<(u32, u32)> {
        self.dims
    }

    /// Rebuild the OpenH264 encoder for the current config, keeping the arena.
    ///
    /// This is the path for GOP, QP, rate-control mode and frame-skip changes,
    /// where a fresh parameter set is wanted anyway: decoders need the new SPS
    /// / PPS, so the forced IDR is a feature rather than a cost. **Bitrate does
    /// not come through here** — [`set_bitrate_live`](Self::set_bitrate_live)
    /// changes it on the running encoder with no IDR.
    ///
    /// The **arena is deliberately reused**: allocating a fresh 64 MiB of slots
    /// on every parameter step would be a silent memory leak in a long-running
    /// sensor.
    fn rebuild_encoder(&mut self) -> Result<()> {
        self.encoder = restarted_encoder(&self.config)?;
        self.sliced.renew();
        Ok(())
    }

    /// Change the bitrate on the live encoder, with no IDR and no rebuild.
    ///
    /// OpenH264's Rust wrapper exposes no bitrate setter, but the C API does —
    /// `SetOption(ENCODER_OPTION_BITRATE)`, which OpenH264 itself uses
    /// internally. Reached through `Encoder::raw_api()`.
    ///
    /// Returns `false` if the encoder rejected the change, in which case the
    /// caller falls back to a rebuild. A bitrate step must never fail the
    /// pipeline.
    fn set_bitrate_live(&mut self, bps: u32) -> bool {
        use openh264_sys2::{ENCODER_OPTION_BITRATE, SBitrateInfo, SPATIAL_LAYER_ALL};

        let mut info = SBitrateInfo {
            iLayer: SPATIAL_LAYER_ALL,
            iBitrate: bps as std::os::raw::c_int,
        };

        // SAFETY: `info` outlives the call, and ENCODER_OPTION_BITRATE is
        // documented to take a *mut SBitrateInfo. The encoder is exclusively
        // borrowed, so nothing else touches it concurrently.
        let rc = unsafe {
            self.encoder
                .raw_api()
                .set_option(ENCODER_OPTION_BITRATE, (&raw mut info).cast())
        };
        rc == 0
    }

    /// Apply any parameter changes made through the
    /// [`EncoderControl`](super::EncoderControl) handle.
    ///
    /// Two things matter here:
    ///
    /// * **A no-op costs nothing.** Every parameter is compared against the
    ///   current config, so `set_bitrate(same_value)` does not force an IDR —
    ///   which is what a naive `if changed { rebuild }` on the generation
    ///   counter alone used to do.
    /// * **A bitrate-only change is seamless.** It goes through `SetOption`, so
    ///   the GOP is not broken. Every other parameter (GOP length, QP, rate
    ///   control, frame skipping) needs a fresh encoder, and that rebuild picks
    ///   up any bitrate change with it.
    fn apply_pending_control(&mut self) -> Result<()> {
        let Some(params) = self.control.poll(&mut self.applied_generation) else {
            return Ok(());
        };

        let mut bitrate_change = None;
        let mut needs_rebuild = false;

        if let Some(bps) = params.bitrate_bps
            && bps != self.config.bitrate_bps
        {
            self.config.bitrate_bps = bps;
            bitrate_change = Some(bps);
        }
        if let Some(frames) = params.keyframe_interval
            && frames != self.config.keyframe_interval
        {
            self.config.keyframe_interval = frames;
            needs_rebuild = true;
        }
        if let Some(qp) = params.qp
            && qp.min(51) != self.config.qp
        {
            self.config.qp = qp.min(51);
            needs_rebuild = true;
        }
        if let Some(mode) = params.rate_control
            && mode != self.config.rate_control
        {
            self.config.rate_control = mode;
            needs_rebuild = true;
        }
        if let Some(skip) = params.skip_frames
            && skip != self.config.skip_frames
        {
            self.config.skip_frames = skip;
            needs_rebuild = true;
        }

        if needs_rebuild {
            tracing::info!(
                "H264Encoder: rebuilding — bitrate {} bps, keyframe interval {}, qp {}, \
                 rate control {:?}, skip frames {}",
                self.config.bitrate_bps,
                self.config.keyframe_interval,
                self.config.qp,
                self.config.rate_control,
                self.config.skip_frames,
            );
            return self.rebuild_encoder();
        }

        if let Some(bps) = bitrate_change {
            if self.set_bitrate_live(bps) {
                tracing::info!("H264Encoder: bitrate -> {bps} bps (seamless, no IDR)");
            } else {
                tracing::warn!("H264Encoder: live bitrate change rejected, rebuilding");
                return self.rebuild_encoder();
            }
        }

        Ok(())
    }

    /// Encode a YUV420 frame at the configured resolution.
    ///
    /// The input data must be in YUV420 planar format:
    /// - Y plane: width * height bytes
    /// - U plane: (width/2) * (height/2) bytes
    /// - V plane: (width/2) * (height/2) bytes
    ///
    /// Encode a YUV420 frame of the given size, changing resolution if needed.
    ///
    /// A size different from the last frame's re-initialises the encoder and
    /// starts a fresh IDR, so the switch is a clean decoder entry point. There is
    /// no configured resolution to contradict: geometry comes from the data.
    ///
    /// The packet comes back as a `Vec`: this is the encoder used by hand,
    /// outside a pipeline. As an element, and behind
    /// [`EncoderElement`](super::EncoderElement), a packet is written
    /// straight into pipeline memory and no `Vec` exists.
    pub fn encode_yuv420_at(
        &mut self,
        yuv_data: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>> {
        let mut out = super::common::OwnedPackets::default();
        self.encode_i420(packed_i420(yuv_data, width, height), FrameId(0), &mut out)?;
        // openh264 makes one packet of a frame, or none.
        Ok(out.into_bytes().pop().unwrap_or_default())
    }

    /// Encode one I420 frame, reading its planes through the declared
    /// layout — packed or strided alike (#196).
    ///
    /// The packet goes from openh264's own buffer into `out` — one copy,
    /// into wherever `out` keeps packets — and `out` hears nothing when
    /// rate control swallowed the frame.
    fn encode_i420(
        &mut self,
        frame: VideoFrameRef<'_>,
        id: FrameId,
        out: &mut dyn PacketSink,
    ) -> Result<()> {
        Self::encode_into(
            &mut self.encoder,
            &mut self.dims,
            &mut self.sliced,
            &self.stats,
            &self.config,
            frame,
            id,
            out,
        )
    }

    /// [`encode_i420`](Self::encode_i420) over the fields it needs, so that
    /// a caller can lend another field — the output arena — to `out` for
    /// the duration.
    fn encode_into(
        encoder: &mut Encoder,
        dims: &mut Option<(u32, u32)>,
        sliced: &mut Slicing,
        stats: &crate::control::EncoderStatsHandle,
        config: &H264EncoderConfig,
        frame: VideoFrameRef<'_>,
        id: FrameId,
        out: &mut dyn PacketSink,
    ) -> Result<()> {
        let (width, height) = (frame.width, frame.height);
        check_resolution(width, height)?;

        // An array, not a `Vec`: three plane descriptors per frame is no
        // reason to ask the heap for anything.
        let (Some(y), Some(u), Some(v)) = (frame.plane(0), frame.plane(1), frame.plane(2)) else {
            return Err(Error::Config(format!(
                "YUV data too small: {}x{} I420 does not fit in {} bytes",
                width,
                height,
                frame.data.len()
            )));
        };
        let planes = [y, u, v];

        if let Some(previous) = *dims
            && previous != (width, height)
        {
            tracing::info!(
                "H264Encoder: resolution {}x{} -> {}x{} (rebuild, IDR)",
                previous.0,
                previous.1,
                width,
                height
            );
            // OpenH264 would re-initialise itself on the size change — but from
            // the parameters it was *constructed* with, silently reverting any
            // bitrate applied since through SetOption. Rebuilding from our own
            // config keeps the config authoritative. A resolution change forces
            // a fresh IDR either way, so this costs nothing extra.
            // The same rebuild a parameter change does (`rebuild_encoder`),
            // by the same function: this path cannot borrow `self`.
            *encoder = restarted_encoder(config)?;
            // Asked again even after a refusal: what a small picture could
            // not be cut into, a larger one may.
            *sliced = Slicing::Pending;
        }
        *dims = Some((width, height));

        let yuv = YuvFrame {
            planes,
            width: width as usize,
            height: height as usize,
        };

        // A size change never reaches OpenH264's own re-initialisation: the
        // block above replaced the encoder first, and un-set `sliced` with it.
        if *sliced == Slicing::Pending {
            // A slice length limit is a slice layout of its own, and wins.
            if config.num_threads > 1 && config.max_slice_len.is_none() {
                // The slice layout can only be set on an encoder that has
                // been initialised, and the wrapper initialises on its first
                // frame. So this frame goes in twice: once to bring the
                // encoder up (that picture is dropped), and once for real
                // after the layout is in. Once per encoder.
                encoder
                    .encode(&yuv)
                    .map_err(|e| Error::Config(format!("H.264 encode failed: {:?}", e)))?;
                if !slice_for_threads(encoder, config.num_threads) {
                    tracing::warn!(
                        "H264Encoder: the encoder refused {} slices; encoding on one thread",
                        config.num_threads
                    );
                    // A refused SetOption may have torn part of the encoder
                    // down on its way to refusing. A new one is certainly
                    // the single-threaded encoder the warning promises.
                    *encoder = restarted_encoder(config)?;
                    *sliced = Slicing::Refused;
                }
                encoder.force_intra_frame();
            }
            // Only now: a warm-up that failed is tried again with the next
            // frame, rather than leaving the encoder whole for good.
            if *sliced == Slicing::Pending {
                *sliced = Slicing::Settled;
            }
        }

        let started = std::time::Instant::now();
        let bitstream = encoder
            .encode(&yuv)
            .map_err(|e| Error::Config(format!("H.264 encode failed: {:?}", e)))?;

        // One clock read gives both the encode duration and the rate meters
        // their timestamp; taking a second would double the hot path's
        // clock cost for nothing.
        let finished = std::time::Instant::now();
        let elapsed_ns = finished.duration_since(started).as_nanos() as u64;

        let len = usize::try_from(bitstream.raw_info().iFrameSizeInBytes).unwrap_or(0);
        if len == 0 {
            // Rate control swallowed the frame. Routine once skip_frames is on,
            // and counted nowhere before this.
            stats.record_rc_drop_at(elapsed_ns, finished);
            return Ok(());
        }
        stats.record_frame_at(len, elapsed_ns, finished);

        let of = PacketOf {
            frame: id,
            keyframe: Some(matches!(
                bitstream.frame_type(),
                openh264::encoder::FrameType::IDR
            )),
        };
        out.write(len, of, &mut |slot| {
            // The NAL units, one after another, into the slot: a `&mut [u8]`
            // writes at its front and shrinks, so what is left of it says
            // how much went in.
            let mut rest: &mut [u8] = slot;
            bitstream.write(&mut rest).map_err(|e| {
                // The slot is the size openh264 reported for the frame. If
                // its NAL layers come to more, this is where that shows.
                Error::Config(format!(
                    "H.264 bitstream copy failed: the encoder reported a frame of {len} \
                     bytes and its NAL units do not fit in that ({e:?})"
                ))
            })?;
            Ok(len - rest.len())
        })
    }

    /// Force the next frame to be a keyframe (IDR frame).
    pub fn force_keyframe(&mut self) {
        self.encoder.force_intra_frame();
    }

    /// Get a cloneable handle for requesting keyframes at runtime.
    ///
    /// Clone this *before* the pipeline starts (elements are moved into
    /// their executor tasks at start); calling
    /// [`request()`](super::KeyframeHandle::request) on it makes the next
    /// frame processed by this encoder an IDR, flagged
    /// [`BufferFlags::SYNC_POINT`](crate::metadata::BufferFlags::SYNC_POINT).
    pub fn keyframe_handle(&self) -> super::KeyframeHandle {
        self.control.keyframe_handle()
    }

    /// Get the number of frames encoded.
    pub fn frame_count(&self) -> u64 {
        self.stats.frames_encoded()
    }

    /// Get the total bytes encoded.
    pub fn bytes_encoded(&self) -> u64 {
        self.stats.bytes_encoded()
    }

    /// A cloneable handle to this encoder's counters.
    ///
    /// Clone it *before* `executor.start()`: the element is moved into its
    /// executor task there, so `frame_count()` and `bytes_encoded()` — plain
    /// `&self` methods on the element — can never be called while it is actually
    /// encoding. This handle can.
    ///
    /// It also exposes what those two never could: `frames_dropped_by_rc`
    /// (frames rate control swallowed) and `last_encode_ns`.
    pub fn stats(&self) -> EncoderStatsHandle {
        self.stats.clone()
    }

    /// Get the encoder configuration.
    pub fn config(&self) -> &H264EncoderConfig {
        &self.config
    }
}

impl Controllable for H264Encoder {
    type Control = super::EncoderControl;

    /// A handle for changing bitrate, keyframe interval, QP, rate-control mode
    /// and frame skipping on a running pipeline.
    ///
    /// Clone it *before* `executor.start()` — see [`crate::control`].
    fn control(&self) -> super::EncoderControl {
        self.control.clone()
    }
}

impl std::fmt::Debug for H264Encoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("H264Encoder")
            .field("config", &self.config)
            .field("stats", &self.stats.snapshot())
            .finish()
    }
}

/// OpenH264's hard ceiling: it supports up to level 5.2, i.e. 3840x2160 in
/// either orientation, and errors out beyond that.
fn check_resolution(width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(Error::Config(format!(
            "H.264 resolution must be non-zero, got {width}x{height}"
        )));
    }
    let (long, short) = (width.max(height), width.min(height));
    if long > 3840 || short > 2160 {
        return Err(Error::Config(format!(
            "H.264 resolution {width}x{height} exceeds OpenH264's 3840x2160 limit"
        )));
    }
    Ok(())
}

/// Where an encoder stands with the slice layout `threads` asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slicing {
    /// A new encoder: the layout goes in with its first frame.
    Pending,
    /// Decided for this encoder, one way or the other.
    Settled,
    /// OpenH264 refused it. Nothing about a later encoder of the same
    /// configuration and size would change its mind, so it is not asked again — a
    /// rebuild (a parameter step, a resize, the QoS skip toggle) must not
    /// cost a wasted encode and a warning each time.
    Refused,
}

impl Slicing {
    /// The encoder was replaced, at the size it had.
    fn renew(&mut self) {
        if *self != Slicing::Refused {
            *self = Slicing::Pending;
        }
    }
}

/// OpenH264's own ceiling (`MAX_THREADS_NUM` in its `wels_const.h`).
const MAX_ENCODER_THREADS: u32 = 4;

/// Tell a running encoder to cut each picture into `threads` slices and give
/// each a thread. `false` if it refused; it then goes on as it was.
///
/// The wrapper always asks for a single slice, and OpenH264 threads by slice,
/// so `num_threads` alone changes nothing. The C API takes the whole
/// parameter set back through `SVC_ENCODE_PARAM_EXT`: read what the encoder
/// has, change the two fields, hand it back. That restarts the encoder — the
/// next picture is an IDR — which is why it is done before the first packet
/// leaves and not after.
fn slice_for_threads(encoder: &mut Encoder, threads: u32) -> bool {
    use openh264_sys2::{ENCODER_OPTION_SVC_ENCODE_PARAM_EXT, SEncParamExt, SM_FIXEDSLCNUM_SLICE};

    let mut params = SEncParamExt::default();
    // SAFETY: `params` outlives both calls and is the type the option is
    // documented to take, in both directions. The encoder is exclusively
    // borrowed. What is changed — the slice layout and the thread count — is
    // nothing the wrapper keeps a copy of or reads back.
    unsafe {
        let api = encoder.raw_api();
        if api.get_option(
            ENCODER_OPTION_SVC_ENCODE_PARAM_EXT,
            (&raw mut params).cast(),
        ) != 0
        {
            return false;
        }
        // More is not refused so much as not there: asking for 16 must
        // give the 4 there are, not fall back to 1.
        let threads = threads.min(MAX_ENCODER_THREADS);
        params.iMultipleThreadIdc = threads as _;
        params.sSpatialLayers[0].sSliceArgument.uiSliceMode = SM_FIXEDSLCNUM_SLICE;
        params.sSpatialLayers[0].sSliceArgument.uiSliceNum = threads;
        api.set_option(
            ENCODER_OPTION_SVC_ENCODE_PARAM_EXT,
            (&raw mut params).cast(),
        ) == 0
    }
}

/// An encoder built from `config` that opens its stream anew.
///
/// A new encoder starts a new sequence; its first frame is made an IDR so
/// that decoders pick up the new parameter sets immediately. The one place
/// an encoder is replaced — a parameter step and a resolution change both
/// come here, so neither can do less than the other.
fn restarted_encoder(config: &H264EncoderConfig) -> Result<Encoder> {
    let mut encoder = build_encoder(config)?;
    encoder.force_intra_frame();
    Ok(encoder)
}

/// A packed I420 frame of this size over `data`.
fn packed_i420(data: &[u8], width: u32, height: u32) -> VideoFrameRef<'_> {
    VideoFrameRef {
        width,
        height,
        format: super::common::PixelFormat::I420,
        pts: 0,
        data,
        layout: crate::format::PlaneLayout::packed(crate::format::PixelFormat::I420, width, height),
    }
}

/// A [`PacketSink`] for the element: the packet in a slot of its arena.
/// openh264 makes at most one per frame.
struct OneSlot<'a> {
    arena: &'a mut OutputArena,
    /// The slot, how much of it the packet is, and whether the encoder
    /// called it a keyframe.
    taken: Option<(crate::memory::SharedSlotRef, usize, Option<bool>)>,
}

impl PacketSink for OneSlot<'_> {
    fn write(
        &mut self,
        capacity: usize,
        of: PacketOf,
        fill: &mut dyn FnMut(&mut [u8]) -> Result<usize>,
    ) -> Result<()> {
        let mut slot = self.arena.acquire(capacity, "h264encoder")?;
        let len = fill(&mut slot.data_mut()[..capacity])?;
        if len > capacity {
            return Err(Error::Element(format!(
                "h264encoder: a packet of {len} bytes was reported written into {capacity}"
            )));
        }
        self.taken = Some((slot, len, of.keyframe));
        Ok(())
    }
}

/// Returns true if the Annex-B bitstream contains an IDR NAL unit (type 5).
///
/// Thin alias for [`annexb::has_idr`](crate::codec::annexb::has_idr), which is
/// the one copy of this scan in the crate.
fn contains_idr(data: &[u8]) -> bool {
    crate::codec::annexb::has_idr(data)
}

/// `Transform` implementation for H264Encoder.
impl Transform for H264Encoder {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    /// QoS consumer (#184): sustained downstream underflow turns on
    /// rate-control frame skipping; recovery turns it back off.
    ///
    /// Hysteresis is load-bearing: `set_skip_frames` rebuilds the encoder
    /// (IDR), so the toggle fires only on the SECOND consecutive strong
    /// report (`proportion >= 1.5`), and a clearly-recovered report
    /// (`proportion < 1.1`) restores. Observe-and-forward: `NotHandled`
    /// keeps the event travelling toward the source.
    fn handle_upstream_event(&mut self, event: &crate::event::Event) -> crate::event::EventResult {
        use crate::event::{Event, EventResult, QosType};

        if let Event::Qos(qos) = event {
            match qos.qos_type {
                QosType::Underflow if qos.proportion >= 1.5 => {
                    self.qos_underflows += 1;
                    if self.qos_underflows >= 2 && !self.config.skip_frames {
                        tracing::info!(
                            "h264enc: sustained QoS underflow (proportion {:.2}); \
                             enabling rate-control frame skipping",
                            qos.proportion
                        );
                        self.control.set_skip_frames(true);
                    }
                }
                _ if qos.proportion < 1.1 => {
                    self.qos_underflows = 0;
                    if self.config.skip_frames {
                        tracing::info!(
                            "h264enc: QoS recovered (proportion {:.2}); \
                             disabling frame skipping",
                            qos.proportion
                        );
                        self.control.set_skip_frames(false);
                    }
                }
                _ => {}
            }
            return EventResult::NotHandled;
        }

        // A keyframe request stops here (#213): this encoder can satisfy it,
        // and nothing further upstream can. `Handled` is what keeps a request
        // raised by one sink from being acted on twice.
        if let Event::ForceKeyUnit(_) = event {
            self.control.request_keyframe();
            return EventResult::handled();
        }

        EventResult::NotHandled
    }

    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        // Admission control before the frame enters the GOP. Encoding a frame
        // whose packet is then shed would leave the decoder with a reference it
        // never received, corrupt until the next IDR; skipping the input just
        // lowers the frame rate, which is recoverable and what `skip_frames`
        // already does on purpose.
        self.output.admit()?;

        // Runtime reconfiguration (bitrate / keyframe interval / QP). Costs one
        // relaxed load when nothing changed; rebuilds the encoder when it did.
        self.apply_pending_control()?;

        // Runtime keyframe requests: from the shared handle or stamped
        // in-band on the buffer's metadata.
        let requested = self.control.take_keyframe()
            || buffer
                .metadata()
                .get::<bool>(super::KEYFRAME_REQUEST)
                .copied()
                .unwrap_or(false);
        if requested {
            self.encoder.force_intra_frame();
        }

        // The frame's own metadata decides the resolution: an upstream scaler
        // can retarget mid-stream, and the encoder follows it. There is no
        // constructor value to fall back to — a frame that does not say how big
        // it is cannot be encoded, and inventing a size would silently produce
        // sheared or truncated video.
        let (width, height) = buffer.metadata().video_dims().ok_or_else(|| {
            Error::Config(
                "H264Encoder: buffer carries no video dimensions — the upstream element must \
                 call Metadata::set_video_dims()"
                    .into(),
            )
        })?;

        // Caps say I420 (`input_media_caps`), but nothing enforced it, so RGB
        // bytes were happily encoded as if they were YUV planes. Only reject a
        // format that is *declared* and wrong, so a hand-built I420 buffer that
        // declares none still works.
        if let Some(pf) = buffer.metadata().video_pixel_format()
            && pf != crate::format::PixelFormat::I420
        {
            return Err(Error::Config(format!(
                "H264Encoder needs I420, got {pf:?} — insert a VideoConvertElement upstream"
            )));
        }

        // Straight into a slot: the packet's first home outside openh264 is
        // the buffer that leaves (#376). It used to be a `Vec`, copied here.
        let frame = packed_i420(buffer.as_bytes(), width, height);
        let mut into = OneSlot {
            arena: &mut self.output,
            taken: None,
        };
        // `self.output` is lent to `into` while the rest of `self` encodes;
        // the encode is a function of the other fields for that reason.
        Self::encode_into(
            &mut self.encoder,
            &mut self.dims,
            &mut self.sliced,
            &self.stats,
            &self.config,
            frame,
            FrameId(0),
            &mut into,
        )?;
        let Some((slot, len, keyframe)) = into.taken else {
            return Ok(Output::none());
        };
        // openh264 said what kind of frame it made; the bitstream is read
        // only if it somehow did not.
        let is_keyframe = keyframe.unwrap_or_else(|| contains_idr(&slot.data()[..len]));

        let handle = crate::buffer::MemoryHandle::with_len(slot, len);
        // Preserve input buffer's PTS for proper timing, update sequence number
        let mut metadata = buffer.metadata().clone();
        metadata.sequence = self.frame_count().saturating_sub(1);
        // These bytes are an H.264 access unit, not a frame (#236). Carrying
        // the input's `VideoRaw` format forward told every downstream element
        // it could index into I420 planes that are no longer there — and made
        // the zenoh `Encoding` come out as `video/raw`. Geometry survives on
        // `Metadata.coded`, where it describes the coded picture.
        if let Some((w, h)) = buffer.metadata().video_dims() {
            metadata.set_coded_video_dims(crate::format::VideoCodec::H264, w, h);
        } else {
            metadata.format = Some(crate::format::MediaFormat::Video(
                crate::format::VideoCodec::H264,
            ));
            metadata.planes = None;
        }
        // SYNC_POINT must reflect the ENCODED stream, not the input: raw
        // sources flag every uncompressed frame as a sync point, and a
        // delta AU wrongly advertised as a keyframe sends fresh decoders
        // into an unrecoverable dsNoParamSets loop (#22).
        if is_keyframe {
            metadata.flags |= crate::metadata::BufferFlags::SYNC_POINT;
        } else {
            metadata.flags = metadata
                .flags
                .remove(crate::metadata::BufferFlags::SYNC_POINT);
        }
        Ok(Output::single(Buffer::new(handle, metadata)))
    }

    fn input_media_caps(&self) -> crate::format::ElementMediaCaps {
        // Accept I420 (YUV420) video of any size
        use crate::format::{
            CapsValue, ElementMediaCaps, FormatCaps, FormatMemoryCap, MemoryCaps, PixelFormat,
            VideoFormatCaps,
        };

        let format = VideoFormatCaps {
            width: CapsValue::Any,
            height: CapsValue::Any,
            pixel_format: CapsValue::Fixed(PixelFormat::I420),
            ..VideoFormatCaps::any()
        };

        ElementMediaCaps::new(vec![FormatMemoryCap::new(
            FormatCaps::VideoRaw(format),
            MemoryCaps::cpu_only(),
        )])
    }

    fn output_media_caps(&self) -> crate::format::ElementMediaCaps {
        // Output is H.264 encoded video
        use crate::format::{
            ElementMediaCaps, FormatCaps, FormatMemoryCap, MemoryCaps, VideoCodec,
        };

        ElementMediaCaps::new(vec![FormatMemoryCap::new(
            FormatCaps::Video(VideoCodec::H264),
            MemoryCaps::cpu_only(),
        )])
    }
}

/// VideoEncoder trait implementation for H264Encoder.
///
/// This allows H264Encoder to be used with `EncoderElement` for pipeline integration.
impl super::traits::VideoEncoder for H264Encoder {
    fn codec(&self) -> crate::format::VideoCodec {
        crate::format::VideoCodec::H264
    }

    fn encode(
        &mut self,
        frame: super::common::VideoFrameRef<'_>,
        id: FrameId,
        out: &mut dyn PacketSink,
    ) -> Result<()> {
        // A frame of a different size is not an error: OpenH264 re-initialises
        // and emits a fresh IDR, which is exactly how a live resolution change
        // is supposed to look. openh264 holds nothing back, so the packet
        // that comes out is this frame's.
        self.encode_i420(frame, id, out)
    }

    fn accepts_strided_input(&self) -> bool {
        // `YuvFrame` hands openh264 each plane with its own stride.
        true
    }

    fn flush(&mut self, _out: &mut dyn PacketSink) -> Result<()> {
        // OpenH264 doesn't buffer frames, so flush is a no-op
        Ok(())
    }

    /// Nothing to drop: openh264 gives each frame's packet back at once. Its
    /// references are of no more use, and the keyframe `EncoderElement` asks
    /// for next leaves them behind.
    fn reset(&mut self) {}

    fn codec_data(&self) -> Option<Vec<u8>> {
        // H.264 codec data (SPS/PPS) would be extracted from the first encoded frame
        // For now, return None - the first keyframe contains the headers inline
        None
    }

    fn force_keyframe(&mut self) {
        self.encoder.force_intra_frame();
    }

    fn set_bitrate(&mut self, bps: u32) -> Result<()> {
        if self.config.bitrate_bps == bps {
            return Ok(());
        }
        // 0 is not "unset" here: it selects quality mode, where rate control is
        // driven by the QP band instead of a target (see build_encoder).
        self.config.bitrate_bps = bps;
        // Same seamless path as the control-handle route: a bitrate step must
        // not cost an IDR just because the caller reached this encoder through
        // the VideoEncoder trait (i.e. wrapped in an EncoderElement) rather
        // than through EncoderControl.
        if self.set_bitrate_live(bps) {
            tracing::info!("H264Encoder: bitrate -> {bps} bps (seamless, no IDR)");
            Ok(())
        } else {
            tracing::warn!("H264Encoder: live bitrate change rejected, rebuilding");
            self.rebuild_encoder()
        }
    }

    fn set_keyframe_interval(&mut self, frames: u32) -> Result<()> {
        if self.config.keyframe_interval == frames {
            return Ok(());
        }
        self.config.keyframe_interval = frames;
        self.rebuild_encoder()
    }

    fn set_qp(&mut self, qp: u8) -> Result<()> {
        let qp = qp.min(51);
        if self.config.qp == qp {
            return Ok(());
        }
        self.config.qp = qp;
        self.rebuild_encoder()
    }
}

// ============================================================================
// Decoder
// ============================================================================

/// H.264 decoder using OpenH264.
///
/// Decodes H.264 NAL units to YUV420 frames.
pub struct H264Decoder {
    decoder: Decoder,
    frame_count: u64,
    bytes_decoded: u64,
    /// Arena for output buffer allocation, sized by the executor at start.
    output: OutputArena,
    /// Geometry of the last decoded frame, to spot a mid-stream resize.
    last_dims: Option<(u32, u32)>,
    /// Access-unit metadata waiting for its decoded frame.
    ///
    /// The decoder is driven through openh264's `decode_frame_no_delay`, so a
    /// `decode()` call returns at most one frame — but not necessarily the one
    /// belonging to the AU just fed: a reordered stream buffers pictures and
    /// hands back an earlier one. Output is in *display* order, so the entry to
    /// stamp a frame with is the one with the smallest PTS still in flight,
    /// which degenerates to plain FIFO for a stream without B-frames.
    pending: InFlight,
    /// Frames drained at end of stream, handed out one per call.
    ///
    /// `None` outside a drain; `Some(remaining)` while one is being handed
    /// out. Reset once empty, so each flush *cycle* (a seek's FlushStart, the
    /// real EOS) drains exactly once — the old once-per-lifetime latch meant
    /// a seek's discarded drain consumed the only one, and the tail of the
    /// stream was silently lost at EOS.
    flushed: Option<VecDeque<DecodedFrame>>,
    /// Buffers emitted so far, the source of the output sequence number.
    frames_out: u64,
    /// Consecutive access units skipped because openh264 refused them.
    ///
    /// A post-seek stream legitimately starts with pictures whose references
    /// predate the seek — open-GOP sync samples have leading pictures that
    /// reference the previous GOP, and openh264 reports each as an error
    /// (`dsRefLost`). Same policy as the Vulkan decoder's frame_num-gap
    /// handling: warn and skip until the stream resyncs, instead of decoding
    /// corrupt or killing a live pipeline. Reset on the first successful
    /// decode; a stream that never recovers still errors via
    /// [`MAX_CONSECUTIVE_DECODE_SKIPS`].
    skipped_aus: u32,
    /// ACCURATE-seek clipping (#165): decoded frames below the current Time
    /// segment's start are dropped after decoding.
    clip: super::common::SegmentClip,
}

/// Cap on in-flight access-unit metadata.
///
/// A stream that feeds parameter sets and never produces a picture would
/// otherwise grow this queue without bound. Real reorder depth is a handful of
/// frames; past this the oldest entry is the one that will never be claimed.
const MAX_PENDING_METADATA: usize = 64;

/// Give up after this many *consecutive* refused access units.
///
/// Post-seek reference loss clears within a GOP (a few seconds of frames at
/// worst); a stream still refusing after this many AUs is genuinely
/// undecodable and the error should surface instead of playing silence
/// forever. ~10 s at 30 fps.
const MAX_CONSECUTIVE_DECODE_SKIPS: u32 = 300;

impl H264Decoder {
    /// Replace openh264 and forget every access unit in flight.
    ///
    /// For a flush and for a discontinuity alike (#343): what the old
    /// instance holds belongs to a position that was abandoned, and the
    /// timestamps queued for those pictures would otherwise be handed to
    /// whatever comes out next.
    fn restart(&mut self, why: &str) {
        match Self::build_decoder() {
            Ok(fresh) => self.decoder = fresh,
            // Keep the old instance: the refused-AU skip path still
            // recovers at the next IDR, just slower.
            Err(e) => tracing::error!("h264decoder: rebuild on {why} failed: {e}"),
        }
        self.pending.clear();
        self.skipped_aus = 0;
    }

    /// Build the underlying openh264 instance.
    ///
    /// NoFlush is load-bearing: the wrapper's default (`Flush::Flush`)
    /// force-drains openh264's DPB on every decode call that produces no
    /// immediate picture. B-frame streams legitimately delay output for
    /// reordering, and a mid-stream force-flush corrupts the decoder's
    /// NAL bookkeeping — openh264 then fails with dsOutOfMemory a few
    /// AUs later (reproduced on H.264 Main WEB-DL streams). Delayed
    /// frames drain through `Transform::flush` at EOS instead.
    fn build_decoder() -> Result<Decoder> {
        let config = openh264::decoder::DecoderConfig::new()
            .flush_after_decode(openh264::decoder::Flush::NoFlush);
        Decoder::with_api_config(OpenH264API::from_source(), config)
            .map_err(|e| Error::Config(format!("Failed to create H.264 decoder: {:?}", e)))
    }

    /// Create a new H.264 decoder.
    pub fn new() -> Result<Self> {
        let decoder = Self::build_decoder()?;

        // Slot size comes from the first decoded frame, so 4K works without
        // the hard-coded 4 MiB ceiling this used to carry; the floor keeps a
        // 1080p arena from being rebuilt for a slightly larger frame.
        let output = OutputArena::new(defaults::VIDEO_DECODER_SLOT_COUNT)
            .with_min_slot_size(4 * 1024 * 1024);

        Ok(Self {
            decoder,
            frame_count: 0,
            bytes_decoded: 0,
            output,
            last_dims: None,
            pending: InFlight::new(MAX_PENDING_METADATA),
            flushed: None,
            frames_out: 0,
            skipped_aus: 0,
            clip: Default::default(),
        })
    }

    /// Claim the metadata belonging to the frame just emitted.
    ///
    /// See [`pending`](Self::pending): frames come out in display order, so the
    /// smallest PTS still in flight is the right one. `ClockTime::NONE` is
    /// `u64::MAX`, so un-timestamped entries sort last and are consumed FIFO
    /// among themselves.
    /// Copy openh264's borrowed planes straight into an arena slot,
    /// de-striding on the fly — the single-copy hot path (#139).
    ///
    /// A free function over the individual fields, not a method: the
    /// `DecodedYUV` mutably borrows `self.decoder` for its whole lifetime,
    /// so only disjoint field access can run while it is alive.
    #[allow(clippy::too_many_arguments)]
    fn yuv_to_slot(
        output: &mut OutputArena,
        last_dims: &mut Option<(u32, u32)>,
        pending: &mut InFlight,
        frames_out: &mut u64,
        yuv: &openh264::decoder::DecodedYUV<'_>,
    ) -> Result<Buffer> {
        use openh264::formats::YUVSource;

        let (w, h) = yuv.dimensions();
        let dims = (w as u32, h as u32);
        if last_dims.is_some_and(|last| last != dims) {
            tracing::info!(
                "h264decoder: resolution changed to {}x{}, rebuilding the output arena",
                dims.0,
                dims.1
            );
            output.reset();
        }
        *last_dims = Some(dims);

        // The frame's timing is claimed before its slot is asked for: an
        // output shed for want of one (`PoolExhausted`) takes its entry with
        // it. Claimed after, the entry stayed, and every later frame took the
        // timestamp of the one before it — for good, one more each shed (#563).
        let mut metadata = pending.claim_earliest().unwrap_or_default();
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let total = w * h + 2 * cw * ch;
        let mut slot = output.acquire(total, "h264decoder")?;
        {
            let dst = &mut slot.data_mut()[..total];
            let (sy, su, sv) = yuv.strides();
            let mut off = 0;
            for (plane, stride, rows, cols) in [
                (yuv.y(), sy, h, w),
                (yuv.u(), su, ch, cw),
                (yuv.v(), sv, ch, cw),
            ] {
                for row in 0..rows {
                    dst[off..off + cols].copy_from_slice(&plane[row * stride..row * stride + cols]);
                    off += cols;
                }
            }
        }
        let handle = crate::buffer::MemoryHandle::with_len(slot, total);

        metadata.sequence = *frames_out;
        *frames_out += 1;
        metadata.set_video_dims(dims.0, dims.1, crate::format::PixelFormat::I420);
        Ok(Buffer::new(handle, metadata))
    }

    fn take_pending_metadata(&mut self) -> Option<Metadata> {
        self.pending.claim_earliest()
    }

    /// Build an output buffer for a decoded frame, carrying `source` forward.
    ///
    /// `source` is the originating access unit's metadata when there is one.
    /// Timestamps, duration and flags ride along; sequence and geometry are the
    /// decoder's to set.
    fn frame_to_buffer(
        &mut self,
        frame: &DecodedFrame,
        source: Option<Metadata>,
    ) -> Result<Buffer> {
        let yuv_data = frame.to_yuv420_planar();

        // A resize needs a differently-sized slot, and the arena's is
        // fixed once built.
        let dims = (frame.width() as u32, frame.height() as u32);
        if self.last_dims.is_some_and(|last| last != dims) {
            tracing::info!(
                "h264decoder: resolution changed to {}x{}, rebuilding the output arena",
                dims.0,
                dims.1
            );
            self.output.reset();
        }
        self.last_dims = Some(dims);

        let mut slot = self.output.acquire(yuv_data.len(), "h264decoder")?;
        slot.data_mut()[..yuv_data.len()].copy_from_slice(&yuv_data);

        let handle = crate::buffer::MemoryHandle::with_len(slot, yuv_data.len());

        // The input AU's timing is the frame's timing — regenerating it here
        // is what used to make a decoded stream unschedulable downstream (#64).
        let mut metadata = source.unwrap_or_default();
        // Counted separately from `frame_count`: the inherent `flush` bumps
        // that one in a single step, which would stamp every drained frame
        // with the same sequence number.
        metadata.sequence = self.frames_out;
        self.frames_out += 1;
        // Geometry travels in-band. `to_yuv420_planar` is in the name:
        // whatever the bitstream was, what we emit is I420. This also
        // rewrites `format` from `Video(H264)` to `VideoRaw`.
        metadata.set_video_dims(dims.0, dims.1, crate::format::PixelFormat::I420);

        Ok(Buffer::new(handle, metadata))
    }

    /// Decode H.264 NAL units into an owned frame.
    ///
    /// Internal since #160: the hot path writes planes straight into arena
    /// slots (#149) and external callers go through `Transform::transform`, so
    /// the owned-`DecodedFrame` surface survives only for in-module tests.
    #[cfg(test)]
    fn decode(&mut self, nal_data: &[u8]) -> Result<Option<DecodedFrame>> {
        self.bytes_decoded += nal_data.len() as u64;

        let result = self
            .decoder
            .decode(nal_data)
            .map_err(|e| Error::Config(format!("H.264 decode failed: {:?}", e)))?;

        match result {
            Some(yuv) => {
                self.frame_count += 1;
                Ok(Some(DecodedFrame::from_decoded_yuv(yuv)))
            }
            None => Ok(None),
        }
    }

    /// Drain openh264's remaining pictures into owned frames.
    ///
    /// The private EOS-drain half of the old public `flush()` (#160):
    /// `Transform::flush` is the outside surface.
    fn drain_remaining(&mut self) -> Result<Vec<DecodedFrame>> {
        let frames = self
            .decoder
            .flush_remaining()
            .map_err(|e| Error::Config(format!("H.264 flush failed: {:?}", e)))?;

        self.frame_count += frames.len() as u64;
        Ok(frames
            .into_iter()
            .map(DecodedFrame::from_decoded_yuv)
            .collect())
    }

    /// Get the number of frames decoded.
    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// Get the total bytes decoded.
    pub fn bytes_decoded(&self) -> u64 {
        self.bytes_decoded
    }
}

impl std::fmt::Debug for H264Decoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("H264Decoder")
            .field("frame_count", &self.frame_count)
            .field("bytes_decoded", &self.bytes_decoded)
            .finish()
    }
}

/// `Transform` implementation for H264Decoder.
impl Transform for H264Decoder {
    // The one bitstream this decodes (#481): a demuxer pad that carries
    // another codec is refused at `prepare()`, not at the first packet.
    // What says nothing of its bytes — a file, an application source, a
    // socket — declares `any`, and still links.
    fn input_media_caps(&self) -> crate::format::ElementMediaCaps {
        use crate::format::{
            ElementMediaCaps, FormatCaps, FormatMemoryCap, MemoryCaps, VideoCodec,
        };
        ElementMediaCaps::single(FormatMemoryCap::new(
            FormatCaps::Video(VideoCodec::H264),
            MemoryCaps::any(),
        ))
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    // No admission control here, deliberately: a skipped input is a
    // reference frame the decoder never sees, so everything after it
    // decodes wrong. Decode, then shed the output copy if there is
    // nowhere to put it — the decoder's own state stays intact.
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        // #343: a keyframe flagged `DISCONT` opens a new timeline — an HLS
        // discontinuity, a spliced file. Whatever openh264 still holds for
        // reordering belongs to the old one, and so do the timestamps queued
        // for it: pictures are stamped smallest-PTS-first, so left alone the
        // two epochs would be dealt out to each other's frames. Start clean,
        // exactly as after a flush.
        //
        // Only on a keyframe. `DISCONT` on a delta frame is a *gap* — a lost
        // packet on a lossy link — not a splice: the timeline carries on, and
        // a fresh decoder there would refuse everything until the next IDR,
        // which with a long GOP is long enough to trip the consecutive-refusal
        // limit and end the run.
        if buffer.metadata().is_discont() && buffer.metadata().is_keyframe() {
            self.restart("discontinuity");
        }

        // Remember this AU's timing before decoding: the frame that comes out
        // may belong to an earlier one.
        // Numbered by its timestamp for want of anything else: openh264 says
        // nothing about which picture it hands back, so the claim is by
        // display order (`claim_earliest`) and the number goes unread.
        self.pending.push(
            FrameId(buffer.metadata().pts.nanos()),
            buffer.metadata().clone(),
        );

        self.bytes_decoded += buffer.as_bytes().len() as u64;

        // Single-copy hot path: the DecodedYUV borrows `self.decoder`, so
        // the slot copy runs over the *other* fields while it is alive —
        // no intermediate DecodedFrame, no plane Vecs (#139).
        let yuv = match self.decoder.decode(buffer.as_bytes()) {
            Ok(yuv) => yuv,
            Err(e) => {
                // A refused AU is a stream discontinuity, not a dead
                // decoder: after a seek, open-GOP leading pictures reference
                // frames from before the flush and openh264 reports each as
                // dsRefLost. Skip the AU — the pictures were unpresentable
                // anyway — and withdraw its metadata (no frame will ever
                // claim it). Only a stream that never recovers is an error.
                self.pending.withdraw_newest();
                self.skipped_aus += 1;
                if self.skipped_aus > MAX_CONSECUTIVE_DECODE_SKIPS {
                    return Err(Error::Config(format!(
                        "H.264 decode failed for {} consecutive access units, giving up: {e:?}",
                        self.skipped_aus
                    )));
                }
                if self.skipped_aus == 1 || self.skipped_aus.is_multiple_of(100) {
                    tracing::warn!(
                        "h264decoder: skipping refused access unit ({} in a row): {e:?}",
                        self.skipped_aus
                    );
                }
                return Ok(Output::none());
            }
        };
        self.skipped_aus = 0;
        match yuv {
            Some(yuv) => {
                self.frame_count += 1;
                let out = Self::yuv_to_slot(
                    &mut self.output,
                    &mut self.last_dims,
                    &mut self.pending,
                    &mut self.frames_out,
                    &yuv,
                )?;
                // ACCURATE clipping (#165): decoded, but out-of-segment —
                // the pre-roll between the snapped keyframe and the
                // requested time is decode-only.
                if self.clip.clips(out.metadata().pts) {
                    return Ok(Output::none());
                }
                Ok(Output::single(out))
            }
            None => Ok(Output::none()),
        }
    }

    /// A flushing seek: rebuild openh264 instead of draining it mid-stream.
    ///
    /// `flush_remaining` is an EOS operation — after it, openh264 refuses
    /// further input (dsRefLost on every AU, the snapped keyframe included)
    /// until it happens to resync at a later IDR, which shows up as seconds
    /// of black after a seek. A fresh instance decodes the post-seek
    /// keyframe immediately (container demuxers emit SPS/PPS in-band on
    /// keyframes). Pre-seek pending metadata is dropped with it — those AUs'
    /// frames are gone, and leaving the entries would mis-stamp post-seek
    /// frames with pre-seek timestamps.
    fn handle_downstream_event(
        &mut self,
        event: crate::event::Event,
    ) -> Option<crate::event::Event> {
        self.clip.observe(&event);
        if matches!(event, crate::event::Event::FlushStart) {
            self.restart("flush");
            self.flushed = None;
        }
        Some(event)
    }

    fn flush(&mut self) -> Result<Output> {
        Output::drain(|| self.flush_one())
    }
}

impl H264Decoder {
    /// Drain pictures openh264 still holds when the stream ends.
    ///
    /// Without this the tail of every stream — everything the decoder had
    /// buffered for reordering — was silently discarded at EOS.
    fn flush_one(&mut self) -> Result<Option<Buffer>> {
        if self.flushed.is_none() {
            let frames = self.drain_remaining()?;
            self.flushed = Some(frames.into());
        }

        // Loop, not a single pop: a clipped frame must not end the drain —
        // the caller (the adapter's drain loop) stops at the first None.
        loop {
            match self.flushed.as_mut().and_then(VecDeque::pop_front) {
                Some(frame) => {
                    let source = self.take_pending_metadata();
                    let out = self.frame_to_buffer(&frame, source)?;
                    if self.clip.clips(out.metadata().pts) {
                        continue;
                    }
                    return Ok(Some(out));
                }
                None => {
                    // Drain cycle complete: re-arm. A seek's FlushStart runs
                    // a (discarded) drain through here too, and with a
                    // once-per-lifetime latch that drain would eat the only
                    // one, silently dropping the reordering tail at EOS.
                    self.flushed = None;
                    return Ok(None);
                }
            }
        }
    }
}

// ============================================================================
// Decoded Frame
// ============================================================================

/// A decoded YUV frame from the H.264 decoder.
#[derive(Debug)]
pub(crate) struct DecodedFrame {
    /// Y plane data.
    y_data: Vec<u8>,
    /// U plane data.
    u_data: Vec<u8>,
    /// V plane data.
    v_data: Vec<u8>,
    /// Frame width.
    width: usize,
    /// Frame height.
    height: usize,
    /// Y plane stride.
    y_stride: usize,
    /// U plane stride.
    u_stride: usize,
    /// V plane stride.
    v_stride: usize,
}

impl DecodedFrame {
    fn from_decoded_yuv(yuv: DecodedYUV) -> Self {
        let (width, height) = yuv.dimensions();
        let y_data = yuv.y().to_vec();
        let u_data = yuv.u().to_vec();
        let v_data = yuv.v().to_vec();
        let (y_stride, u_stride, v_stride) = yuv.strides();

        Self {
            y_data,
            u_data,
            v_data,
            width,
            height,
            y_stride,
            u_stride,
            v_stride,
        }
    }

    /// Get the frame width.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Get the frame height.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Convert to contiguous YUV420 planar format.
    ///
    /// Returns a Vec with Y, U, V planes concatenated without padding.
    pub fn to_yuv420_planar(&self) -> Vec<u8> {
        let y_size = self.width * self.height;
        let uv_size = (self.width / 2) * (self.height / 2);
        let total_size = y_size + uv_size * 2;

        let mut output = Vec::with_capacity(total_size);

        // Copy Y plane (removing stride padding if any)
        for y in 0..self.height {
            let start = y * self.y_stride;
            let end = start + self.width;
            if end <= self.y_data.len() {
                output.extend_from_slice(&self.y_data[start..end]);
            }
        }

        // Copy U plane
        let uv_height = self.height / 2;
        let uv_width = self.width / 2;
        for y in 0..uv_height {
            let start = y * self.u_stride;
            let end = start + uv_width;
            if end <= self.u_data.len() {
                output.extend_from_slice(&self.u_data[start..end]);
            }
        }

        // Copy V plane
        for y in 0..uv_height {
            let start = y * self.v_stride;
            let end = start + uv_width;
            if end <= self.v_data.len() {
                output.extend_from_slice(&self.v_data[start..end]);
            }
        }

        output
    }
}

// ============================================================================
// Helper Types
// ============================================================================

/// Internal YUV frame wrapper for OpenH264.
/// The `YUVSource` openh264 encodes from: three planes with their real
/// strides, so a codec-owned frame needs no repack (#196).
struct YuvFrame<'a> {
    planes: [FramePlane<'a>; 3],
    width: usize,
    height: usize,
}

impl<'a> YUVSource for YuvFrame<'a> {
    fn dimensions(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    fn strides(&self) -> (usize, usize, usize) {
        (
            self.planes[0].stride,
            self.planes[1].stride,
            self.planes[2].stride,
        )
    }

    fn y(&self) -> &[u8] {
        self.planes[0].data
    }

    fn u(&self) -> &[u8] {
        self.planes[1].data
    }

    fn v(&self) -> &[u8] {
        self.planes[2].data
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::ClockTime;
    use crate::memory::SharedArena;

    #[test]
    fn test_encoder_config_default() {
        let config = H264EncoderConfig::default();
        assert_eq!(config.qp, 26);
    }

    #[test]
    fn test_encoder_config_builder() {
        let config = H264EncoderConfig::new()
            .bitrate(1_000_000)
            .frame_rate(25.0)
            .qp(24)
            .keyframe_interval(60);

        assert_eq!(config.bitrate_bps, 1_000_000);
        assert_eq!(config.max_frame_rate, 25.0);
        assert_eq!(config.qp, 24);
        assert_eq!(config.keyframe_interval, 60);
    }

    #[test]
    fn test_encoder_config_low_latency() {
        let config = H264EncoderConfig::low_latency();
        assert_eq!(config.keyframe_interval, 30);
    }

    #[test]
    fn test_encoder_config_high_quality() {
        let config = H264EncoderConfig::high_quality();
        assert_eq!(config.qp, 20);
        assert_eq!(config.keyframe_interval, 120);
    }

    /// A packet larger than the slots the arena was built with is written,
    /// not refused (#569). The arena is built at the 1 MiB floor by a flat
    /// frame's small packet; then noise, which does not compress: given
    /// 200 Mbit/s, a 1920×1080 frame of it is over 1.5 MB. (openh264 itself
    /// refuses noise under `Off` and `Quality` rate control, for its own
    /// buffer's sake.)
    #[test]
    fn a_packet_over_a_mebibyte_is_written() {
        let (width, height) = (1920usize, 1080usize);
        let mut state = 0x2545_f491_u32;
        let noise: Vec<u8> = (0..width * height * 3 / 2)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect();
        let mut encoder = H264Encoder::new(
            H264EncoderConfig::new()
                .rate_control(RateControlMode::Bitrate)
                .bitrate(200_000_000),
        )
        .unwrap();
        // A flat frame first: its small packet builds the arena at the floor.
        let flat = vec![128u8; noise.len()];
        encoder
            .transform(yuv_buffer(&flat, width as u32, height as u32))
            .unwrap();
        let out = encoder
            .transform(yuv_buffer(&noise, width as u32, height as u32))
            .expect("a packet larger than the arena's slots is not an error");
        let packet = out.into_iter().next().expect("one packet");
        assert!(
            packet.len() > 1024 * 1024,
            "the test needs a packet over the floor, got {} bytes",
            packet.len()
        );
    }

    /// Count IDR NAL units (type 5) in an Annex-B bitstream.
    fn count_idr_nals(data: &[u8]) -> usize {
        let mut count = 0;
        let mut i = 0;
        while i + 3 < data.len() {
            // 3- or 4-byte start code
            let (start, offset) = if data[i..].starts_with(&[0, 0, 0, 1]) {
                (true, 4)
            } else if data[i..].starts_with(&[0, 0, 1]) {
                (true, 3)
            } else {
                (false, 1)
            };
            if start && i + offset < data.len() {
                if data[i + offset] & 0x1F == 5 {
                    count += 1;
                }
                i += offset;
            } else {
                i += 1;
            }
        }
        count
    }

    /// Wrap raw I420 bytes in a Buffer that declares its geometry, as a real
    /// upstream element would.
    fn yuv_buffer(data: &[u8], width: u32, height: u32) -> Buffer {
        use crate::buffer::MemoryHandle;
        use crate::format::PixelFormat;

        let arena = SharedArena::new(data.len(), 4).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..data.len()].copy_from_slice(data);

        let mut metadata = Metadata::new();
        metadata.set_video_dims(width, height, PixelFormat::I420);
        Buffer::new(MemoryHandle::with_len(slot, data.len()), metadata)
    }

    /// A deterministic frame with spatial detail so QP visibly affects size.
    fn detailed_frame(width: usize, height: usize, seed: u8) -> Vec<u8> {
        let mut data = vec![128u8; width * height * 3 / 2];
        for y in 0..height {
            for x in 0..width {
                data[y * width + x] = ((x * 7 + y * 13) as u8).wrapping_add(seed);
            }
        }
        data
    }

    /// Sizes of every Annex-B NAL payload (excluding start codes).
    fn nal_sizes(data: &[u8]) -> Vec<usize> {
        let mut starts = Vec::new();
        let mut i = 0;
        while i + 3 < data.len() {
            if data[i..].starts_with(&[0, 0, 0, 1]) {
                starts.push(i + 4);
                i += 4;
            } else if data[i..].starts_with(&[0, 0, 1]) {
                starts.push(i + 3);
                i += 3;
            } else {
                i += 1;
            }
        }
        starts
            .iter()
            .enumerate()
            .map(|(n, &start)| {
                let end = starts.get(n + 1).map(|&s| s - 4).unwrap_or(data.len());
                end.saturating_sub(start)
            })
            .collect()
    }

    /// Rate control is the knob that decides whether `bitrate_bps` is a budget
    /// or a suggestion. Until now it was never set at all, so every stream ran
    /// on OpenH264's default (Quality) no matter what bitrate was asked for.
    #[test]
    fn bitrate_mode_tracks_the_target_more_tightly_than_no_rate_control() {
        let encode_all = |mode: RateControlMode| -> u64 {
            let mut config = H264EncoderConfig::new().bitrate(150_000).rate_control(mode);
            config.scene_change_detect = false;
            let mut encoder = H264Encoder::new(config).unwrap();
            for i in 0..20 {
                encoder
                    .encode_yuv420_at(&detailed_frame(320, 240, i as u8), 320, 240)
                    .unwrap();
            }
            encoder.bytes_encoded()
        };

        let budgeted = encode_all(RateControlMode::Bitrate);
        let unconstrained = encode_all(RateControlMode::Off);

        assert!(
            budgeted < unconstrained,
            "Bitrate mode must honour a 150 kbps target more than no rate control at all \
             (got {budgeted} vs {unconstrained} bytes)"
        );
    }

    /// MTU-sized NALs: without this the RTP payloader fragments every slice.
    #[test]
    fn max_slice_len_caps_nal_size() {
        const CAP: u32 = 1200;
        let mut config = H264EncoderConfig::new().max_slice_len(CAP);
        config.scene_change_detect = false;
        let mut encoder = H264Encoder::new(config).unwrap();

        let mut seen_any = false;
        for i in 0..5 {
            let encoded = encoder
                .encode_yuv420_at(&detailed_frame(320, 240, i as u8), 320, 240)
                .unwrap();
            for size in nal_sizes(&encoded) {
                seen_any = true;
                assert!(
                    size <= CAP as usize,
                    "NAL of {size} bytes exceeds the {CAP}-byte cap"
                );
            }
        }
        assert!(seen_any, "expected some NAL units");
    }

    #[test]
    fn the_encoder_stamps_h264_not_the_input_frame_format() {
        // #236: the output used to carry the input's `VideoRaw(I420)`, which
        // told downstream elements a bitstream had addressable planes — and
        // made the zenoh `Encoding` come out as `video/raw`.
        let mut encoder = H264Encoder::new(H264EncoderConfig::new()).unwrap();
        let out = encoder
            .transform(yuv_buffer(&detailed_frame(320, 240, 0), 320, 240))
            .unwrap()
            .into_single()
            .expect("encoded AU");

        let meta = out.metadata();
        assert_eq!(
            meta.format,
            Some(crate::format::MediaFormat::Video(
                crate::format::VideoCodec::H264
            )),
            "encoded output must describe itself as H.264"
        );
        assert_eq!(meta.coded_video_dims(), Some((320, 240)));
        assert_eq!(meta.video_dims(), None, "a bitstream has no raw geometry");
        assert!(meta.planes.is_none(), "a bitstream has no plane layout");
    }

    #[test]
    fn profile_is_reflected_in_the_sps() {
        // SPS (NAL type 7) carries profile_idc in its first payload byte:
        // 66 = Baseline, 77 = Main, 100 = High.
        let profile_idc = |profile: Profile| -> u8 {
            let mut encoder = H264Encoder::new(H264EncoderConfig::new().profile(profile)).unwrap();
            let encoded = encoder
                .encode_yuv420_at(&detailed_frame(320, 240, 0), 320, 240)
                .unwrap();

            let mut i = 0;
            while i + 4 < encoded.len() {
                if encoded[i..].starts_with(&[0, 0, 0, 1]) && encoded[i + 4] & 0x1F == 7 {
                    return encoded[i + 5];
                }
                i += 1;
            }
            panic!("no SPS in the stream");
        };

        assert_eq!(profile_idc(Profile::Baseline), 66);
        assert_eq!(profile_idc(Profile::High), 100);
    }

    /// Rate control may drop frames to hold its target — an encoder emitting
    /// *nothing* for an input frame is legal and surprising. Pin both sides of
    /// the knob.
    #[test]
    fn skip_frames_governs_whether_every_input_frame_is_encoded() {
        let count_encoded = |skip: bool| -> usize {
            let mut config = H264EncoderConfig::new()
                .bitrate(20_000) // a target far too tight for this content
                .rate_control(RateControlMode::Bitrate)
                .skip_frames(skip);
            config.scene_change_detect = false;
            let mut encoder = H264Encoder::new(config).unwrap();

            (0..20)
                .filter(|i| {
                    !encoder
                        .encode_yuv420_at(&detailed_frame(320, 240, *i as u8), 320, 240)
                        .unwrap()
                        .is_empty()
                })
                .count()
        };

        assert_eq!(
            count_encoded(false),
            20,
            "with skipping off, every input frame must produce output"
        );
        assert!(
            count_encoded(true) < 20,
            "with skipping on, a tight bitrate target drops frames — the \
             behaviour a caller needs to be able to turn off"
        );
    }

    #[test]
    fn the_defaults_hold_a_bitrate_budget_and_never_drop_frames() {
        // These two defaults deliberately diverge from OpenH264's. A crate whose
        // headline feature is live bandwidth control must treat the bitrate as a
        // budget, not a hint — and it must shed quality rather than frames, so
        // downstream fps accounting stays honest.
        let config = H264EncoderConfig::new();
        assert_eq!(config.rate_control, RateControlMode::Bitrate);
        assert_eq!(config.bitrate_bps, 2_000_000);
        assert!(!config.skip_frames);

        assert_eq!(config.max_slice_len, None);
        assert_eq!(config.profile, None);
        assert_eq!(config.complexity, Complexity::Medium);
        assert_eq!(config.usage_type, UsageType::CameraRealtime);
    }

    #[test]
    fn bitrate_mode_without_a_target_is_refused_not_silently_mishandled() {
        // OpenH264 would fall back to ~120 kbps and drop most frames of real
        // content. Refusing is the only honest option.
        let config = H264EncoderConfig::new()
            .rate_control(RateControlMode::Bitrate)
            .bitrate(0);
        let error = H264Encoder::new(config).unwrap_err().to_string();
        assert!(error.contains("needs a bitrate target"), "got: {error}");

        // Quality mode with no target is fine.
        let config = H264EncoderConfig::new()
            .rate_control(RateControlMode::Quality)
            .bitrate(0);
        assert!(H264Encoder::new(config).is_ok());
    }

    #[test]
    fn config_knobs_survive_a_live_reconfigure() {
        use crate::element::Transform;

        // The rebuild path must re-apply every knob, not just the three the
        // control handle carries.
        let config = H264EncoderConfig::new()
            .bitrate(2_000_000)
            .rate_control(RateControlMode::Bitrate)
            .max_slice_len(1200)
            .profile(Profile::Baseline);
        let mut encoder = H264Encoder::new(config).unwrap();
        let control = encoder.control();

        control.set_bitrate(400_000);
        let out = encoder
            .transform(yuv_buffer(&detailed_frame(320, 240, 0), 320, 240))
            .unwrap()
            .into_single()
            .unwrap();

        assert_eq!(encoder.config().rate_control, RateControlMode::Bitrate);
        assert_eq!(encoder.config().max_slice_len, Some(1200));
        for size in nal_sizes(out.as_bytes()) {
            assert!(size <= 1200, "slice cap lost across the rebuild: {size}");
        }
    }

    /// The point of the whole exercise: dropping the bitrate on a live encoder
    /// must actually shrink the stream.
    #[test]
    fn live_bitrate_change_shrinks_the_stream() {
        use crate::element::Transform;

        let mut config = H264EncoderConfig::new().bitrate(4_000_000);
        config.scene_change_detect = false;
        let mut encoder = H264Encoder::new(config).unwrap();
        let control = encoder.control();

        // Encode at 4 Mbps, then at 200 kbps, and compare steady-state sizes.
        // The frame right after the change is an IDR (new parameter sets), so
        // it is excluded from the comparison — it is expected to be large.
        let encode_run = |encoder: &mut H264Encoder, seed_base: u8| -> Vec<usize> {
            (0..15)
                .map(|i| {
                    let frame = detailed_frame(320, 240, seed_base.wrapping_add(i));
                    encoder
                        .transform(yuv_buffer(&frame, 320, 240))
                        .unwrap()
                        .into_single();
                    encoder.bytes_encoded()
                })
                .collect::<Vec<_>>()
                .windows(2)
                .map(|w| (w[1] - w[0]) as usize)
                .collect()
        };

        let fast = encode_run(&mut encoder, 0);
        control.set_bitrate(200_000);
        let slow = encode_run(&mut encoder, 100);

        // Skip the first few frames of each run (IDR + rate-control settling).
        let mean = |sizes: &[usize]| sizes[4..].iter().sum::<usize>() / sizes[4..].len();
        let (fast_mean, slow_mean) = (mean(&fast), mean(&slow));

        assert!(
            slow_mean * 2 < fast_mean,
            "200 kbps must produce materially smaller frames than 4 Mbps \
             (got {slow_mean} vs {fast_mean} bytes/frame)"
        );
    }

    #[test]
    fn a_live_bitrate_change_breaks_no_gop() {
        use crate::element::Transform;

        // A bitrate step goes through OpenH264's SetOption, so the GOP survives
        // it. This used to rebuild the encoder and force an IDR — expensive, and
        // brutal for a controller that steps the rate often.
        let mut config = H264EncoderConfig::new().bitrate(4_000_000);
        config.scene_change_detect = false;
        let mut encoder = H264Encoder::new(config).unwrap();
        let control = encoder.control();

        for i in 0..4 {
            encoder
                .transform(yuv_buffer(&detailed_frame(320, 240, i), 320, 240))
                .unwrap()
                .into_single();
        }

        control.set_bitrate(400_000);
        let out = encoder
            .transform(yuv_buffer(&detailed_frame(320, 240, 9), 320, 240))
            .unwrap()
            .into_single()
            .expect("a frame");

        assert_eq!(
            count_idr_nals(out.as_bytes()),
            0,
            "a bitrate change must not force a keyframe"
        );
        assert_eq!(encoder.config().bitrate_bps, 400_000);
    }

    #[test]
    fn a_no_op_bitrate_change_does_nothing_at_all() {
        use crate::element::Transform;

        // Setting a parameter to the value it already holds must not rebuild the
        // encoder, and so must not force an IDR.
        let mut config = H264EncoderConfig::new().bitrate(2_000_000);
        config.scene_change_detect = false;
        config.keyframe_interval = 0;
        let mut encoder = H264Encoder::new(config).unwrap();
        let control = encoder.control();

        for i in 0..3 {
            encoder
                .transform(yuv_buffer(&detailed_frame(320, 240, i), 320, 240))
                .unwrap()
                .into_single();
        }

        control.set_bitrate(2_000_000); // same value
        control.set_qp(26); // same value
        let out = encoder
            .transform(yuv_buffer(&detailed_frame(320, 240, 4), 320, 240))
            .unwrap()
            .into_single()
            .expect("a frame");

        assert_eq!(
            count_idr_nals(out.as_bytes()),
            0,
            "a no-op reconfigure must not force a keyframe"
        );
    }

    #[test]
    fn stats_count_frames_bytes_and_encode_time() {
        use crate::element::Transform;

        let mut encoder = H264Encoder::new(H264EncoderConfig::new()).unwrap();
        let stats = encoder.stats();
        assert_eq!(stats.frames_encoded(), 0);

        let mut total = 0u64;
        for i in 0..5 {
            let out = encoder
                .transform(yuv_buffer(&detailed_frame(320, 240, i), 320, 240))
                .unwrap()
                .into_single()
                .expect("a frame");
            total += out.as_bytes().len() as u64;
        }

        let snapshot = stats.snapshot();
        assert_eq!(snapshot.frames_encoded, 5);
        assert_eq!(snapshot.bytes_encoded, total);
        assert_eq!(snapshot.frames_dropped_by_rc, 0);
        assert!(snapshot.last_encode_ns > 0);
    }

    #[test]
    fn live_keyframe_interval_change_changes_idr_cadence() {
        use crate::element::Transform;

        let mut config = H264EncoderConfig::new().keyframe_interval(100);
        config.scene_change_detect = false;
        let mut encoder = H264Encoder::new(config).unwrap();
        let control = encoder.control();

        control.set_keyframe_interval(5);
        let mut idrs = 0;
        for i in 0..15 {
            let out = encoder
                .transform(yuv_buffer(&detailed_frame(320, 240, i), 320, 240))
                .unwrap()
                .into_single()
                .unwrap();
            idrs += count_idr_nals(out.as_bytes());
        }

        // Frame 0 (rebuild IDR) plus one every 5 frames.
        assert!(
            idrs >= 3,
            "an interval of 5 over 15 frames should yield several IDRs, got {idrs}"
        );
    }

    #[test]
    fn unchanged_parameters_do_not_rebuild_the_encoder() {
        use super::super::traits::VideoEncoder;

        let mut encoder = H264Encoder::new(H264EncoderConfig::new().bitrate(1_000_000)).unwrap();

        // Setting the value it already has must not force a spurious IDR.
        encoder.set_bitrate(1_000_000).unwrap();
        let encoded = encoder
            .encode_yuv420_at(&detailed_frame(320, 240, 1), 320, 240)
            .unwrap();
        let first_idrs = count_idr_nals(&encoded);

        encoder.set_bitrate(1_000_000).unwrap();
        let encoded = encoder
            .encode_yuv420_at(&detailed_frame(320, 240, 2), 320, 240)
            .unwrap();
        assert_eq!(
            count_idr_nals(&encoded),
            0,
            "a no-op set_bitrate must not rebuild the encoder (first frame had {first_idrs} IDRs)"
        );
    }

    /// The switch itself: a differently-sized frame must encode, must produce a
    /// decodable stream at the new size, and must lead with an IDR so a decoder
    /// (and any viewer joining after it) can follow the change.
    #[test]
    fn resolution_change_mid_stream_reinits_and_emits_an_idr() {
        let mut config = H264EncoderConfig::new();
        config.scene_change_detect = false; // no incidental IDRs
        let mut encoder = H264Encoder::new(config).unwrap();
        let mut decoder = H264Decoder::new().unwrap();

        let mut sizes = Vec::new();
        for i in 0..6 {
            // Halve the resolution half-way through.
            let (w, h) = if i < 3 { (320, 240) } else { (160, 120) };
            let encoded = encoder
                .encode_yuv420_at(&detailed_frame(w, h, i as u8), w as u32, h as u32)
                .unwrap();

            if i == 3 {
                assert_eq!(
                    count_idr_nals(&encoded),
                    1,
                    "the first frame at the new size must be an IDR"
                );
            }

            if let Some(frame) = decoder.decode(&encoded).unwrap() {
                sizes.push((frame.width(), frame.height()));
            }
        }

        assert!(
            sizes.contains(&(320, 240)) && sizes.contains(&(160, 120)),
            "decoded frames must change size mid-stream, got {sizes:?}"
        );
    }

    /// The encoder follows the frames rather than pinning its constructor size.
    #[test]
    fn dimensions_come_from_the_frames_not_the_config() {
        let mut encoder = H264Encoder::new(H264EncoderConfig::new()).unwrap();
        assert_eq!(
            encoder.dimensions(),
            None,
            "before the first frame the encoder has no size — it takes one from the data"
        );

        encoder
            .encode_yuv420_at(&detailed_frame(160, 120, 0), 160, 120)
            .unwrap();
        assert_eq!(encoder.dimensions(), Some((160, 120)));

        // ...and follows a mid-stream resize.
        encoder
            .encode_yuv420_at(&detailed_frame(320, 240, 1), 320, 240)
            .unwrap();
        assert_eq!(encoder.dimensions(), Some((320, 240)));
    }

    /// VideoEncoder::encode used to hard-error on any size mismatch.
    #[test]
    fn video_encoder_trait_accepts_a_changed_frame_size() {
        use super::super::common::{PixelFormat as CodecPixelFormat, VideoFrame};
        use super::super::traits::VideoEncoder;

        let mut encoder = H264Encoder::new(H264EncoderConfig::new()).unwrap();
        let frame = VideoFrame {
            width: 160,
            height: 120,
            format: CodecPixelFormat::I420,
            pts: 0,
            data: detailed_frame(160, 120, 0),
            layout: crate::format::PlaneLayout::packed(crate::format::PixelFormat::I420, 160, 120),
        };

        let mut packets = crate::elements::codec::OwnedPackets::default();
        encoder
            .encode(frame.as_view(), FrameId(0), &mut packets)
            .expect("a resize is not an error");
        assert!(!packets.packets.is_empty());
    }

    #[test]
    fn oversized_resolution_is_rejected_clearly() {
        let mut encoder = H264Encoder::new(H264EncoderConfig::new()).unwrap();
        let err = encoder
            .encode_yuv420_at(&[0u8; 16], 4096, 2160)
            .expect_err("beyond OpenH264's 3840x2160 ceiling");

        assert!(
            err.to_string().contains("3840x2160"),
            "the limit should be named, not surfaced as an opaque FFI failure: {err}"
        );
    }

    #[test]
    fn undersized_buffer_is_rejected_for_the_declared_size() {
        let mut encoder = H264Encoder::new(H264EncoderConfig::new()).unwrap();
        // Claims 320x240 but carries a 160x120 frame's worth of bytes.
        let err = encoder
            .encode_yuv420_at(&detailed_frame(160, 120, 0), 320, 240)
            .expect_err("must not read past the end of the buffer");

        assert!(err.to_string().contains("too small"), "{err}");
    }

    #[test]
    fn test_keyframe_interval_controls_idr_cadence() {
        let interval = 10u32;
        let frames = 30usize;
        let config = H264EncoderConfig::new().keyframe_interval(interval);
        let mut config = config;
        config.scene_change_detect = false; // deterministic IDR placement
        let mut encoder = H264Encoder::new(config).unwrap();

        let mut idr_count = 0;
        for i in 0..frames {
            let frame = detailed_frame(320, 240, i as u8);
            let encoded = encoder.encode_yuv420_at(&frame, 320, 240).unwrap();
            idr_count += count_idr_nals(&encoded);
        }
        // 30 frames at interval 10 => IDRs at frames 0, 10, 20.
        assert_eq!(
            idr_count, 3,
            "expected an IDR every {interval} frames over {frames} frames"
        );
    }

    #[test]
    fn test_qp_affects_output_size() {
        let encode_total = |qp: u8| -> u64 {
            let config = H264EncoderConfig::new().qp(qp).keyframe_interval(1);
            let mut encoder = H264Encoder::new(config).unwrap();
            let mut total = 0u64;
            for i in 0..10 {
                let frame = detailed_frame(320, 240, i as u8);
                total += encoder.encode_yuv420_at(&frame, 320, 240).unwrap().len() as u64;
            }
            total
        };

        let high_quality = encode_total(10);
        let low_quality = encode_total(45);
        assert!(
            high_quality > low_quality,
            "low QP (high quality) must produce more bytes: qp10={high_quality} qp45={low_quality}"
        );
    }

    /// All NAL unit types (header & 0x1F) in an Annex-B bitstream, in order.
    fn nal_unit_types(data: &[u8]) -> Vec<u8> {
        let mut types = Vec::new();
        let mut i = 0;
        while i + 3 < data.len() {
            let offset = if data[i..].starts_with(&[0, 0, 0, 1]) {
                4
            } else if data[i..].starts_with(&[0, 0, 1]) {
                3
            } else {
                i += 1;
                continue;
            };
            if i + offset < data.len() {
                types.push(data[i + offset] & 0x1F);
            }
            i += offset;
        }
        types
    }

    /// Encode two GOPs, force a keyframe mid-GOP, and return the per-frame
    /// access units from the forced IDR onward.
    fn encode_with_midstream_forced_idr(strategy: SpsPpsStrategy) -> Vec<Vec<u8>> {
        let mut config = H264EncoderConfig::new()
            .keyframe_interval(10)
            .sps_pps_strategy(strategy);
        config.scene_change_detect = false; // deterministic IDR placement
        let mut encoder = H264Encoder::new(config).unwrap();

        let mut tail = Vec::new();
        for i in 0..18usize {
            if i == 13 {
                // Mid-GOP forced IDR — the keyframe-on-subscribe path.
                encoder.force_keyframe();
            }
            let frame = detailed_frame(320, 240, i as u8);
            let encoded = encoder.encode_yuv420_at(&frame, 320, 240).unwrap();
            if i == 13 {
                assert!(
                    nal_unit_types(&encoded).contains(&5),
                    "forced keyframe must produce an IDR NAL"
                );
            }
            if i >= 13 {
                tail.push(encoded);
            }
        }
        tail
    }

    /// The keyframe-on-subscribe contract: a decoder that joins at a
    /// mid-stream *forced* IDR must be able to initialize and decode —
    /// under EVERY parameter-set ID strategy (#22).
    #[test]
    fn test_fresh_decoder_syncs_on_midstream_forced_idr() {
        for strategy in [
            SpsPpsStrategy::ConstantId,
            SpsPpsStrategy::IncreasingId,
            SpsPpsStrategy::SpsListing,
            SpsPpsStrategy::SpsListingAndPpsIncreasing,
            SpsPpsStrategy::SpsPpsListing,
        ] {
            let tail = encode_with_midstream_forced_idr(strategy);

            // The forced IDR access unit must carry its own SPS(7)/PPS(8).
            let idr_types = nal_unit_types(&tail[0]);
            assert!(
                idr_types.contains(&7) && idr_types.contains(&8),
                "{strategy:?}: forced IDR must carry SPS+PPS, got NAL types {idr_types:?}"
            );

            let mut decoder = H264Decoder::new().unwrap();
            let mut decoded_any = false;
            for au in &tail {
                if decoder
                    .decode(au)
                    .expect("mid-stream join must decode")
                    .is_some()
                {
                    decoded_any = true;
                }
            }
            assert!(
                decoded_any,
                "{strategy:?}: fresh decoder produced no frame from the forced IDR onward"
            );
        }
    }

    /// Regression (#22): the encoder's output SYNC_POINT flag must reflect
    /// the ENCODED stream, even when the input raw frames are all flagged as
    /// sync points (raw sources flag every frame). A delta AU advertised as
    /// a keyframe sends fresh downstream decoders into an unrecoverable
    /// dsNoParamSets loop.
    #[test]
    fn test_output_sync_point_ignores_input_flag() {
        use crate::buffer::MemoryHandle;
        use crate::memory::SharedArena;
        use crate::metadata::{BufferFlags, Metadata};

        let mut config = H264EncoderConfig::new().keyframe_interval(5);
        config.scene_change_detect = false;
        let mut encoder = H264Encoder::new(config).unwrap();

        let arena = SharedArena::new(320 * 240 * 3 / 2, 8).unwrap();
        for i in 0..12usize {
            let frame = detailed_frame(320, 240, i as u8);
            arena.reclaim();
            let mut slot = arena.acquire().unwrap();
            slot.data_mut()[..frame.len()].copy_from_slice(&frame);
            let mut metadata = Metadata::from_sequence(i as u64);
            metadata.flags |= BufferFlags::SYNC_POINT; // raw frames all "keyframes"
            metadata.set_video_dims(320, 240, crate::format::PixelFormat::I420);
            let buffer = Buffer::new(MemoryHandle::with_len(slot, frame.len()), metadata);

            let out = encoder
                .transform(buffer)
                .unwrap()
                .into_single()
                .expect("encoded AU");
            let is_idr = nal_unit_types(out.as_bytes()).contains(&5);
            assert_eq!(
                out.metadata().flags.contains(BufferFlags::SYNC_POINT),
                is_idr,
                "frame {i}: SYNC_POINT flag must match IDR presence"
            );
            // Interval 5 → IDRs exactly at frames 0, 5, 10.
            assert_eq!(is_idr, i % 5 == 0, "frame {i}: unexpected IDR cadence");
        }
    }

    #[test]
    fn test_decoder_creation() {
        let decoder = H264Decoder::new();
        assert!(decoder.is_ok());
    }

    #[test]
    fn test_encoder_creation() {
        let config = H264EncoderConfig::new();
        let encoder = H264Encoder::new(config);
        assert!(encoder.is_ok());
    }

    #[test]
    fn test_encode_decode_roundtrip() {
        // Create a simple YUV420 frame (gray + neutral UV)
        let width = 64;
        let height = 64;
        let y_size = width * height;
        let uv_size = (width / 2) * (height / 2);

        let mut yuv_data = vec![128u8; y_size + uv_size * 2];
        // Make Y plane a gradient
        for y in 0..height {
            for x in 0..width {
                yuv_data[y * width + x] = ((x + y) * 2) as u8;
            }
        }

        // Encode
        let config = H264EncoderConfig::new();
        let mut encoder = H264Encoder::new(config).expect("Failed to create encoder");

        let encoded = encoder
            .encode_yuv420_at(&yuv_data, width as u32, height as u32)
            .expect("Failed to encode");
        assert!(!encoded.is_empty(), "Encoded data should not be empty");

        // Decode
        let mut decoder = H264Decoder::new().expect("Failed to create decoder");
        let decoded = decoder.decode(&encoded);

        // The first frame might need SPS/PPS, so decoding might return None
        // This is expected behavior
        assert!(decoded.is_ok());
    }

    /// `threads(n)` is n slices a picture — the only way OpenH264 uses n
    /// threads — from the first packet on, and a decoder reads them as the
    /// same pictures.
    #[test]
    fn threads_cut_every_picture_into_that_many_slices() {
        use crate::codec::annexb::nal_units;

        let (width, height) = (320usize, 240usize);
        let frame = |i: usize| -> Vec<u8> {
            (0..width * height * 3 / 2)
                .map(|p| (64 + ((p % width + i * 3) / 8 + p / width / 8) * 37 % 64) as u8)
                .collect()
        };
        let mut encoder = H264Encoder::new(H264EncoderConfig::new().threads(3)).expect("encoder");
        let mut decoder = H264Decoder::new().expect("decoder");
        let mut decoded = 0;
        for i in 0..6 {
            let packet = encoder
                .encode_yuv420_at(&frame(i), width as u32, height as u32)
                .expect("encode");
            let slices = nal_units(&packet)
                .filter(|nal| matches!(nal.nal_type(), 1 | 5))
                .count();
            assert_eq!(slices, 3, "frame {i}");
            assert_eq!(
                nal_units(&packet).any(|nal| nal.is_idr()),
                i == 0,
                "frame {i}: one IDR, the first packet out"
            );
            if decoder.decode(&packet).expect("decode").is_some() {
                decoded += 1;
            }
        }
        decoded += decoder.drain_remaining().expect("drain").len();
        assert_eq!(decoded, 6);
        // The frame that brought the encoder up is not counted twice.
        assert_eq!(encoder.frame_count(), 6);

        // A new size is a new encoder, and it is sliced again.
        let (small_w, small_h) = (160usize, 128usize);
        for i in 0..2 {
            let small = vec![(90 + i * 20) as u8; small_w * small_h * 3 / 2];
            let packet = encoder
                .encode_yuv420_at(&small, small_w as u32, small_h as u32)
                .expect("encode after a resize");
            let slices = nal_units(&packet)
                .filter(|nal| matches!(nal.nal_type(), 1 | 5))
                .count();
            assert_eq!(slices, 3, "resized frame {i}");
            assert_eq!(nal_units(&packet).any(|nal| nal.is_idr()), i == 0);
        }

        // More than OpenH264 has is as many as it has, not none.
        let mut many = H264Encoder::new(H264EncoderConfig::new().threads(64)).expect("encoder");
        let packet = many
            .encode_yuv420_at(&frame(0), width as u32, height as u32)
            .expect("encode");
        let slices = nal_units(&packet)
            .filter(|nal| matches!(nal.nal_type(), 1 | 5))
            .count();
        assert_eq!(slices, 4);

        // One thread, one slice — as before.
        let mut whole = H264Encoder::new(H264EncoderConfig::new()).expect("encoder");
        let packet = whole
            .encode_yuv420_at(&frame(0), width as u32, height as u32)
            .expect("encode");
        let slices = nal_units(&packet)
            .filter(|nal| matches!(nal.nal_type(), 1 | 5))
            .count();
        assert_eq!(slices, 1);
    }

    #[test]
    fn test_encoder_stats() {
        let width = 64;
        let height = 64;
        let y_size = width * height;
        let uv_size = (width / 2) * (height / 2);
        let yuv_data = vec![128u8; y_size + uv_size * 2];

        let config = H264EncoderConfig::new();
        let mut encoder = H264Encoder::new(config).expect("Failed to create encoder");

        assert_eq!(encoder.frame_count(), 0);
        assert_eq!(encoder.bytes_encoded(), 0);

        encoder
            .encode_yuv420_at(&yuv_data, width as u32, height as u32)
            .expect("Failed to encode");

        assert_eq!(encoder.frame_count(), 1);
        assert!(encoder.bytes_encoded() > 0);
    }

    #[test]
    fn test_decoder_stats() {
        let decoder = H264Decoder::new().expect("Failed to create decoder");
        assert_eq!(decoder.frame_count(), 0);
        assert_eq!(decoder.bytes_decoded(), 0);
    }

    // ------------------------------------------------------------------
    // Decoder timestamp passthrough (#64)
    // ------------------------------------------------------------------

    /// Wrap an Annex-B access unit in a Buffer stamped like a real demuxer
    /// would stamp it.
    fn au_buffer(data: &[u8], pts_ns: u64, duration_ns: u64) -> Buffer {
        use crate::buffer::MemoryHandle;

        let arena = SharedArena::new(data.len().max(1), 4).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..data.len()].copy_from_slice(data);

        let mut metadata = Metadata::new();
        metadata.pts = ClockTime::from_nanos(pts_ns);
        metadata.dts = ClockTime::from_nanos(pts_ns);
        metadata.duration = ClockTime::from_nanos(duration_ns);
        Buffer::new(MemoryHandle::with_len(slot, data.len()), metadata)
    }

    /// Encode `count` frames and push them through the decoder as an element,
    /// returning (input timing, output timing) as `(pts, dts, duration)`.
    #[allow(clippy::type_complexity)]
    fn decode_timestamped(count: u64) -> (Vec<(u64, u64, u64)>, Vec<(u64, u64, u64)>) {
        const FRAME_NS: u64 = 40_000_000; // 25 fps
        let (width, height) = (64usize, 64usize);

        let mut encoder = H264Encoder::new(H264EncoderConfig::new()).unwrap();
        let mut decoder = H264Decoder::new().unwrap();

        let mut fed = Vec::new();
        let mut out = Vec::new();

        for i in 0..count {
            let frame = detailed_frame(width, height, i as u8);
            let au = encoder
                .encode_yuv420_at(&frame, width as u32, height as u32)
                .unwrap();
            if au.is_empty() {
                continue;
            }

            let pts = i * FRAME_NS;
            fed.push((pts, pts, FRAME_NS));

            if let Some(decoded) = decoder
                .transform(au_buffer(&au, pts, FRAME_NS))
                .unwrap()
                .into_single()
            {
                let meta = decoded.metadata();
                out.push((meta.pts.nanos(), meta.dts.nanos(), meta.duration.nanos()));
            }
        }

        (fed, out)
    }

    #[test]
    fn decoded_frames_carry_the_input_timestamps() {
        let (fed, out) = decode_timestamped(10);

        assert!(
            !out.is_empty(),
            "decoder produced no frames — the test stream is broken, not the timing"
        );
        // openh264 is driven with `decode_frame_no_delay` and this stream has
        // no B-frames, so output order is input order: the decoded timings must
        // be a prefix of what was fed, not a regenerated sequence.
        assert_eq!(out, fed[..out.len()]);
    }

    #[test]
    fn decoded_frames_still_declare_their_geometry() {
        let (width, height) = (64usize, 64usize);
        let mut encoder = H264Encoder::new(H264EncoderConfig::new()).unwrap();
        let mut decoder = H264Decoder::new().unwrap();

        let mut saw_frame = false;
        for i in 0..5u64 {
            let frame = detailed_frame(width, height, i as u8);
            let au = encoder
                .encode_yuv420_at(&frame, width as u32, height as u32)
                .unwrap();
            if au.is_empty() {
                continue;
            }
            if let Some(decoded) = decoder
                .transform(au_buffer(&au, i, 1))
                .unwrap()
                .into_single()
            {
                // Cloning the input metadata must not lose the geometry the
                // decoder stamps on — nor leave `format` as `Video(H264)`.
                assert_eq!(
                    decoded.metadata().video_dims(),
                    Some((width as u32, height as u32))
                );
                assert_eq!(
                    decoded.metadata().video_pixel_format(),
                    Some(crate::format::PixelFormat::I420)
                );
                saw_frame = true;
            }
        }
        assert!(saw_frame);
    }

    #[test]
    fn output_sequence_numbers_still_count_from_zero() {
        let (width, height) = (64usize, 64usize);
        let mut encoder = H264Encoder::new(H264EncoderConfig::new()).unwrap();
        let mut decoder = H264Decoder::new().unwrap();

        let mut sequences = Vec::new();
        for i in 0..6u64 {
            let frame = detailed_frame(width, height, i as u8);
            let au = encoder
                .encode_yuv420_at(&frame, width as u32, height as u32)
                .unwrap();
            if au.is_empty() {
                continue;
            }
            // Input sequence numbers are deliberately nonsense: the decoder
            // owns this field, the demuxer does not.
            let mut buffer = au_buffer(&au, i, 1);
            buffer.metadata_mut().sequence = 900 + i;
            if let Some(decoded) = decoder.transform(buffer).unwrap().into_single() {
                sequences.push(decoded.metadata().sequence);
            }
        }

        assert!(!sequences.is_empty());
        assert_eq!(sequences, (0..sequences.len() as u64).collect::<Vec<_>>());
    }

    #[test]
    fn flush_drains_the_decoder_exactly_once() {
        let (width, height) = (64usize, 64usize);
        let mut encoder = H264Encoder::new(H264EncoderConfig::new()).unwrap();
        let mut decoder = H264Decoder::new().unwrap();

        for i in 0..5u64 {
            let frame = detailed_frame(width, height, i as u8);
            let au = encoder
                .encode_yuv420_at(&frame, width as u32, height as u32)
                .unwrap();
            if !au.is_empty() {
                let _ = decoder.transform(au_buffer(&au, i * 40_000_000, 40_000_000));
            }
        }

        // `flush` drains one frame at a time until there is none. Whatever openh264 was
        // still holding comes out here — and every drained frame is a real one,
        // geometry and all.
        let mut drained = 0;
        for buffer in Transform::flush(&mut decoder).unwrap() {
            assert_eq!(
                buffer.metadata().video_dims(),
                Some((width as u32, height as u32))
            );
            drained += 1;
            assert!(drained < 64, "flush never terminated");
        }

        // The cycle terminates: an immediate second call stays None.
        assert!(Transform::flush(&mut decoder).unwrap().is_none());

        // But the latch is per *cycle*, not per lifetime: a seek's FlushStart
        // runs a discarded drain through this same path, and decoding (plus a
        // fresh drain) must still work afterwards — with the old
        // once-per-lifetime latch the post-seek tail was silently lost.
        let mut post_drain_frames = 0;
        for i in 5..10u64 {
            let frame = detailed_frame(width, height, i as u8);
            let au = encoder
                .encode_yuv420_at(&frame, width as u32, height as u32)
                .unwrap();
            if !au.is_empty()
                && decoder
                    .transform(au_buffer(&au, i * 40_000_000, 40_000_000))
                    .unwrap()
                    .into_single()
                    .is_some()
            {
                post_drain_frames += 1;
            }
        }
        // One call returns everything held: there is no cycle to run away.
        let second_cycle = Transform::flush(&mut decoder).unwrap().len();
        assert!(
            post_drain_frames + second_cycle > 0,
            "decode after a drain cycle still produces frames \
             (process: {post_drain_frames}, second drain: {second_cycle})"
        );
    }

    /// A refused access unit (post-seek reference loss, missing parameter
    /// sets) is skipped, not fatal — the Vulkan decoder's policy, ported.
    #[test]
    fn a_refused_access_unit_is_skipped_not_fatal() {
        let (width, height) = (64usize, 64usize);
        let mut encoder = H264Encoder::new(H264EncoderConfig::new()).unwrap();

        let mut aus = Vec::new();
        for i in 0..3u64 {
            let frame = detailed_frame(width, height, i as u8);
            let au = encoder
                .encode_yuv420_at(&frame, width as u32, height as u32)
                .unwrap();
            if !au.is_empty() {
                aus.push(au);
            }
        }
        assert!(aus.len() >= 2, "need an IDR and a dependent AU");

        // Feeding a dependent AU to a fresh decoder (no SPS/PPS, no
        // reference) is exactly what the first post-seek leading pictures
        // look like. It must be skipped, not kill the element.
        let mut decoder = H264Decoder::new().unwrap();
        let out = decoder
            .transform(au_buffer(&aus[1], 0, 40_000_000))
            .expect("a refused AU is not an element failure")
            .into_single();
        assert!(out.is_none(), "nothing decodable came out");
        assert_eq!(decoder.skipped_aus, 1);
        assert!(
            decoder.pending.is_empty(),
            "the skipped AU's metadata was withdrawn — no frame will claim it"
        );

        // The stream resyncs at the IDR: decoding proceeds and the skip
        // counter resets.
        let mut produced = false;
        for (i, au) in aus.iter().enumerate() {
            if decoder
                .transform(au_buffer(au, i as u64 * 40_000_000, 40_000_000))
                .expect("the resynced stream decodes")
                .into_single()
                .is_some()
            {
                produced = true;
            }
        }
        if !Transform::flush(&mut decoder).unwrap().is_empty() {
            produced = true;
        }
        assert!(produced, "frames come out after the resync");
        assert_eq!(decoder.skipped_aus, 0, "reset on the first success");
    }

    /// A frame shed for want of a slot takes its timestamp with it (#563):
    /// the frames after it keep their own, instead of each taking the one
    /// before it's.
    #[test]
    fn a_shed_frame_takes_its_timestamp_with_it() {
        let (width, height) = (64usize, 64usize);
        let mut encoder = H264Encoder::new(H264EncoderConfig::new()).unwrap();
        let aus: Vec<Vec<u8>> = (0..defaults::VIDEO_DECODER_SLOT_COUNT + 12)
            .map(|i| {
                let frame = detailed_frame(width, height, i as u8);
                encoder
                    .encode_yuv420_at(&frame, width as u32, height as u32)
                    .unwrap()
            })
            .filter(|au| !au.is_empty())
            .collect();
        let pts = |i: usize| i as u64 * 40_000_000;

        let mut decoder = H264Decoder::new().unwrap();
        // Every frame is held until the arena has none left to give.
        let mut held = Vec::new();
        // Calls between an access unit going in and its frame coming out.
        let mut latency = None;
        let mut shed = false;
        let mut after = 0;
        for (i, au) in aus.iter().enumerate() {
            match decoder.transform(au_buffer(au, pts(i), 40_000_000)) {
                Ok(out) => {
                    let Some(frame) = out.into_single() else {
                        continue;
                    };
                    let from = (frame.metadata().pts.nanos() / 40_000_000) as usize;
                    let lag = *latency.get_or_insert(i - from);
                    assert_eq!(i - from, lag, "frame {i} carries access unit {from}'s time");
                    if shed {
                        after += 1;
                    } else {
                        held.push(frame);
                    }
                }
                Err(Error::PoolExhausted) => {
                    assert!(!shed, "one shed is enough");
                    shed = true;
                    held.clear();
                }
                Err(e) => panic!("{e}"),
            }
        }
        assert!(shed, "the arena never ran out: {} frames held", held.len());
        assert!(after >= 4, "only {after} frames after the shed");
    }

    #[test]
    fn pending_metadata_cannot_grow_without_bound() {
        let mut decoder = H264Decoder::new().unwrap();

        // Junk that never yields a picture: without the cap this queue would
        // grow one entry per access unit, forever.
        for i in 0..(MAX_PENDING_METADATA * 2) {
            let _ = decoder.transform(au_buffer(&[0, 0, 0, 1, 0x09, 0x10], i as u64, 1));
        }

        assert_eq!(decoder.pending.len(), MAX_PENDING_METADATA);
    }

    /// Two real access units — an IDR and the P-frame after it — as Annex-B.
    fn idr_then_p() -> (Vec<u8>, Vec<u8>) {
        let arena = SharedArena::new(320 * 240 * 3 / 2, 4).unwrap();
        let mut config = H264EncoderConfig::new();
        config.scene_change_detect = false;
        let mut encoder = H264Encoder::new(config).unwrap();
        let mut aus = Vec::new();
        for i in 0..2u8 {
            arena.reclaim();
            let mut slot = arena.acquire().unwrap();
            slot.data_mut().fill(100 + 40 * i);
            let mut metadata = Metadata::new();
            metadata.set_video_dims(320, 240, crate::format::PixelFormat::I420);
            metadata.pts = ClockTime::from_millis(u64::from(i) * 40);
            let len = slot.data().len();
            let frame = Buffer::new(crate::buffer::MemoryHandle::with_len(slot, len), metadata);
            aus.push(
                encoder
                    .transform(frame)
                    .unwrap()
                    .into_single()
                    .unwrap()
                    .as_bytes()
                    .to_vec(),
            );
        }
        let p = aus.pop().unwrap();
        (aus.pop().unwrap(), p)
    }

    /// #343: a keyframe flagged `DISCONT` opens a new timeline, and the
    /// timestamps queued for the old one must not be dealt out to it.
    ///
    /// Pictures claim the *smallest* queued PTS, so with the old timeline's
    /// entries still in the queue the first picture of the new one would be
    /// stamped from before the splice.
    #[test]
    fn a_discontinuity_on_a_keyframe_forgets_the_old_timeline() {
        let (idr, _) = idr_then_p();
        let old = 1_000_000_000u64; // the old timeline, around 1 s
        let new = 7_200_000_000_000u64; // the new one, two hours on

        let splice = |flag: bool| {
            let mut decoder = H264Decoder::new().unwrap();
            // Access units of the old timeline that have not produced their
            // pictures yet: an AUD-only unit decodes to nothing and leaves
            // its timestamp queued, which is what reordering does for real.
            for i in 0..3 {
                let _ = decoder.transform(au_buffer(&[0, 0, 0, 1, 0x09, 0x10], old + i, 1));
            }
            assert_eq!(decoder.pending.len(), 3);

            let mut first = au_buffer(&idr, new, 1);
            let metadata = first.metadata_mut();
            *metadata = std::mem::take(metadata).keyframe();
            if flag {
                *metadata = std::mem::take(metadata).discont();
            }
            let picture = decoder
                .transform(first)
                .unwrap()
                .into_single()
                .expect("the IDR decodes");
            picture.metadata().pts.nanos()
        };

        assert_eq!(
            splice(true),
            new,
            "the new picture carries the new timestamp"
        );
        // The same bytes without the flag: the bug, kept visible.
        assert_eq!(splice(false), old, "smallest-first hands it an old one");
    }

    /// `DISCONT` on a delta frame is a gap on a lossy link, not a splice. A
    /// fresh decoder there refuses everything until the next IDR; with a long
    /// GOP that is long enough to trip the consecutive-refusal limit and end
    /// the run. The decoder must be left alone.
    #[test]
    fn a_discontinuity_on_a_delta_frame_keeps_the_decoder() {
        let (idr, p) = idr_then_p();
        let mut decoder = H264Decoder::new().unwrap();
        assert!(
            decoder
                .transform(au_buffer(&idr, 0, 1))
                .unwrap()
                .into_single()
                .is_some()
        );

        let mut gap = au_buffer(&p, 40_000_000, 1);
        let metadata = gap.metadata_mut();
        *metadata = std::mem::take(metadata).discont();
        let picture = decoder.transform(gap).unwrap().into_single();
        assert!(
            picture.is_some(),
            "the P-frame still has its reference: the decoder was not rebuilt"
        );
        assert_eq!(decoder.skipped_aus, 0);
    }
}

#[cfg(test)]
mod qos_tests {
    use super::*;
    use crate::clock::ClockTime;
    use crate::event::{Event, QosEvent, QosType};

    fn qos(proportion: f64) -> Event {
        Event::Qos(QosEvent {
            qos_type: QosType::Underflow,
            proportion,
            jitter_ns: 0,
            timestamp: ClockTime::ZERO,
            processed: 10,
            dropped: 5,
        })
    }

    #[test]
    fn skip_frames_needs_two_consecutive_underflows() {
        let mut enc = H264Encoder::new(H264EncoderConfig::new()).unwrap();
        let control = enc.control();
        let mut generation = 0u64;

        // One strong report: hysteresis holds, nothing staged.
        assert!(matches!(
            Transform::handle_upstream_event(&mut enc, &qos(2.0)),
            crate::event::EventResult::NotHandled
        ));
        assert!(control.poll(&mut generation).is_none());

        // Second consecutive: skip staged on the control.
        let _ = Transform::handle_upstream_event(&mut enc, &qos(2.0));
        let params = control.poll(&mut generation).expect("skip staged");
        assert_eq!(params.skip_frames, Some(true));
    }

    #[test]
    fn recovery_resets_the_streak_and_restores() {
        let mut enc = H264Encoder::new(H264EncoderConfig::new()).unwrap();
        let control = enc.control();
        let mut generation = 0u64;

        // A recovered report between two strong ones resets the streak.
        let _ = Transform::handle_upstream_event(&mut enc, &qos(2.0));
        let _ = Transform::handle_upstream_event(&mut enc, &qos(1.0));
        let _ = Transform::handle_upstream_event(&mut enc, &qos(2.0));
        assert!(
            control.poll(&mut generation).is_none(),
            "streak was reset — no skip staged"
        );

        // With skipping applied (simulate via config), recovery restores.
        enc.config.skip_frames = true;
        let _ = Transform::handle_upstream_event(&mut enc, &qos(1.0));
        let params = control.poll(&mut generation).expect("restore staged");
        assert_eq!(params.skip_frames, Some(false));
    }
}

#[cfg(test)]
mod clip_tests {
    use super::*;
    use crate::buffer::MemoryHandle;
    use crate::clock::ClockTime;
    use crate::event::{Event, SegmentEvent};
    use crate::memory::SharedArena;

    const W: u32 = 320;
    const H: u32 = 240;
    const FRAME: usize = (W as usize * H as usize * 3) / 2;

    fn encoded_aus(n: usize) -> Vec<Vec<u8>> {
        let arena = SharedArena::new(FRAME, 4).unwrap();
        let mut enc = H264Encoder::new(H264EncoderConfig::new()).unwrap();
        let mut aus = Vec::new();
        for i in 0..n {
            arena.reclaim();
            let mut slot = arena.acquire().unwrap();
            let data = slot.data_mut();
            let y = (W * H) as usize;
            for (p, b) in data[..y].iter_mut().enumerate() {
                *b = ((p + i * 7) % 256) as u8;
            }
            for b in data[y..FRAME].iter_mut() {
                *b = 128;
            }
            let mut metadata = Metadata::new();
            metadata.set_video_dims(W, H, crate::format::PixelFormat::I420);
            metadata.pts = ClockTime::from_millis(i as u64 * 100);
            let buf = Buffer::new(MemoryHandle::with_len(slot, FRAME), metadata);
            if let Some(out) = enc.transform(buf).unwrap().into_single() {
                aus.push(out.as_bytes().to_vec());
            }
        }
        for out in Transform::flush(&mut enc).unwrap() {
            aus.push(out.as_bytes().to_vec());
        }
        aus
    }

    fn decode_all(dec: &mut H264Decoder, aus: &[Vec<u8>], arena: &SharedArena) -> Vec<u64> {
        let mut pts = Vec::new();
        for (i, au) in aus.iter().enumerate() {
            arena.reclaim();
            let mut slot = arena.acquire().unwrap();
            slot.data_mut()[..au.len()].copy_from_slice(au);
            let mut metadata = Metadata::new();
            metadata.pts = ClockTime::from_millis(i as u64 * 100);
            let buf = Buffer::new(MemoryHandle::with_len(slot, au.len()), metadata);
            if let Some(out) = dec.transform(buf).unwrap().into_single() {
                pts.push(out.metadata().pts.nanos() / 1_000_000);
            }
        }
        for out in Transform::flush(dec).unwrap() {
            pts.push(out.metadata().pts.nanos() / 1_000_000);
        }
        pts
    }

    /// #165 ACCURATE clipping: with a Time segment installed, decoded frames
    /// below its start are dropped (decode-but-drop); the rest pass. A
    /// control decoder without the segment emits everything, pinning that
    /// the drop is the segment's doing.
    #[test]
    fn decoder_clips_frames_below_segment_start() {
        let aus = encoded_aus(8);
        assert!(!aus.is_empty());
        let max = aus.iter().map(Vec::len).max().unwrap();
        let arena = SharedArena::new(max.max(1), 4).unwrap();

        let mut control = H264Decoder::new().unwrap();
        let all = decode_all(&mut control, &aus, &arena);
        assert!(!all.is_empty(), "control decoder emitted nothing");

        let mut clipped = H264Decoder::new().unwrap();
        let seg = SegmentEvent::new_time(ClockTime::from_millis(350), None);
        assert!(
            Transform::handle_downstream_event(&mut clipped, Event::Segment(seg)).is_some(),
            "segment forwards on"
        );
        let kept = decode_all(&mut clipped, &aus, &arena);

        let expected: Vec<u64> = all.iter().copied().filter(|p| *p >= 350).collect();
        assert_eq!(
            kept, expected,
            "exactly the at-or-after-350ms frames survive (all: {all:?})"
        );
        assert!(kept.len() < all.len(), "something was actually clipped");
    }
}
