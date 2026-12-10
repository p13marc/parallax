//! Media codec elements using pure Rust implementations.
//!
//! This module provides encoding and decoding elements for video, audio, and images.
//! All codecs are implemented in pure Rust with no C dependencies (except where noted).
//!
//! # Video Codecs
//!
//! | Codec | Feature | Decoder | Encoder | Pure Rust |
//! |-------|---------|---------|---------|-----------|
//! | H.264 | `h264` | `H264Decoder` | `H264Encoder` | No (OpenH264) |
//! | H.264 (hardware) | `v4l2-m2m` | - | `V4l2M2mH264Encoder` | Yes (kernel driver) |
//! | AV1 | `av1-decode` | `Dav1dDecoder` | - | No (C lib) |
//! | AV1 | `av1-encode` | - | `Rav1eEncoder` | Yes |
//!
//! # Audio Codecs
//!
//! | Codec | Feature | Decoder | Encoder | Pure Rust |
//! |-------|---------|---------|---------|-----------|
//! | Opus | `opus` | `OpusDecoder` | `OpusEncoder` | No (libopus) |
//! | AAC | `aac-encode` | - | `AacEncoder` | No (FDK-AAC) |
//! | FLAC | `audio-flac` | `SymphoniaDecoder` | - | Yes |
//! | MP3 | `audio-mp3` | `SymphoniaDecoder` | - | Yes |
//! | AAC | `audio-aac` | `SymphoniaDecoder`, `AacDecoder` (streaming) | - | Yes |
//! | Vorbis | `audio-vorbis` | `SymphoniaDecoder` | - | Yes |
//!
//! # Image Codecs
//!
//! | Format | Feature | Decoder | Encoder | Pure Rust |
//! |--------|---------|---------|---------|-----------|
//! | JPEG | `image-jpeg` | `JpegDecoder` | `JpegEncoder` | Yes |
//! | PNG | `image-png` | `PngDecoder` | `PngEncoder` | Yes |
//!
//! # Feature Flags
//!
//! ```toml
//! # Video codecs
//! parallax = { version = "0.1", features = ["h264"] }        # H.264 encoder/decoder (OpenH264)
//! parallax = { version = "0.1", features = ["av1-encode"] }  # AV1 encoder
//! parallax = { version = "0.1", features = ["av1-decode"] }  # AV1 decoder (needs libdav1d)
//!
//! # Audio codecs
//! parallax = { version = "0.1", features = ["opus"] }          # Opus encoder/decoder (needs libopus)
//! parallax = { version = "0.1", features = ["aac-encode"] }    # AAC encoder (FDK-AAC, license restrictions)
//! parallax = { version = "0.1", features = ["audio-codecs"] }  # All Symphonia decoders
//! parallax = { version = "0.1", features = ["audio-flac"] }    # FLAC decoder only
//! parallax = { version = "0.1", features = ["audio-mp3"] }     # MP3 decoder only
//!
//! # Image codecs (all pure Rust)
//! parallax = { version = "0.1", features = ["image-codecs"] }  # All image codecs
//! parallax = { version = "0.1", features = ["image-jpeg"] }    # JPEG only
//! parallax = { version = "0.1", features = ["image-png"] }     # PNG only
//! ```
//!
//! # Build Dependencies
//!
//! Most codecs are pure Rust and require no external dependencies.
//!
//! ## opus
//!
//! Requires the **libopus** system library:
//!
//! - **Fedora/RHEL**: `sudo dnf install opus-devel`
//! - **Debian/Ubuntu**: `sudo apt install libopus-dev`
//! - **Arch**: `sudo pacman -S opus`
//! - **macOS**: `brew install opus`
//!
//! ## aac-encode (FDK-AAC)
//!
//! Requires **FDK-AAC** library. **Note: License restrictions for commercial use.**
//!
//! - **Fedora/RHEL**: `sudo dnf install fdk-aac-devel` (from RPM Fusion)
//! - **Debian/Ubuntu**: `sudo apt install libfdk-aac-dev`
//! - **Arch**: `sudo pacman -S libfdk-aac`
//! - **macOS**: `brew install fdk-aac`
//!
//! ## av1-encode (rav1e)
//!
//! Optionally install **nasm** for x86_64 SIMD optimizations:
//!
//! - **Fedora/RHEL**: `sudo dnf install nasm`
//! - **Debian/Ubuntu**: `sudo apt install nasm`
//! - **Arch**: `sudo pacman -S nasm`
//! - **macOS**: `brew install nasm`
//!
//! ## h264 (OpenH264)
//!
//! Requires a **C++ compiler** to build OpenH264 from source:
//!
//! - **Fedora/RHEL**: `sudo dnf install gcc-c++`
//! - **Debian/Ubuntu**: `sudo apt install g++`
//! - **Arch**: `sudo pacman -S gcc`
//! - **macOS**: `xcode-select --install`
//!
//! ## av1-decode (dav1d)
//!
//! Requires the **libdav1d** system library:
//!
//! - **Fedora/RHEL**: `sudo dnf install libdav1d-devel`
//! - **Debian/Ubuntu**: `sudo apt install libdav1d-dev`
//! - **Arch**: `sudo pacman -S dav1d`
//! - **macOS**: `brew install dav1d`
//!
//! ## v4l2-m2m (hardware H.264, Linux only)
//!
//! No runtime library — the encoder is a kernel driver. Building needs
//! **libclang** and the **kernel UAPI headers** (v4l2r generates bindings
//! from `videodev2.h` at build time; override the header location with
//! `V4L2R_VIDEODEV2_H_PATH`):
//!
//! - **Fedora/RHEL**: `sudo dnf install clang-libs kernel-headers`
//! - **Debian/Ubuntu**: `sudo apt install libclang-dev linux-libc-dev`

// Common types (video frames, pixel formats)
mod common;
pub use common::{
    FrameId, InFlight, OwnedPackets, PacketOf, PacketSink, VideoFrame, VideoFrameRef,
};

// Runtime control handles. These live in `crate::control` — the one module that
// documents the clone-before-start invariant — and are re-exported here so the
// codec-facing paths keep working.
pub use crate::control::{
    Controllable, EncodeLatency, EncoderControl, EncoderParams, EncoderStats, EncoderStatsHandle,
    KEYFRAME_REQUEST, KeyframeHandle,
};

// Video codec traits
mod traits;
pub use traits::{FrameType, VideoEncoder};

// Audio codec traits
mod audio_traits;
pub use audio_traits::{
    AudioDecoder, AudioEncoder, AudioPacketSink, AudioSampleFormat, AudioSamples, AudioSamplesRef,
    OwnedAudioPackets,
};

// Video element wrappers.
//
// Video decoders implement `Transform` directly (h264/dav1d/vpx) — a wrapper
// trait cannot carry input metadata/PTS through, which is why every real
// decoder bypassed the old `DecoderElement` (deleted, #160). Encoders keep
// the `VideoEncoder` + `EncoderElement` split.
mod encoder_element;
pub use encoder_element::EncoderElement;

// VA-API hardware decode (#193). Unlike the Vulkan wrappers below this
// implements `Transform` directly, per the #160 codec-surface rule.
#[cfg(feature = "vaapi")]
mod vaapi;
#[cfg(feature = "vaapi")]
pub use vaapi::VaapiDecoder;

// Hardware codec element wrappers (Vulkan Video)
#[cfg(feature = "vulkan-video")]
mod hw_decoder;
#[cfg(feature = "vulkan-video")]
pub use hw_decoder::HwDecoderElement;

// Audio element wrappers
mod audio_decoder_element;
mod audio_encoder_element;
pub use audio_decoder_element::AudioDecoderElement;
pub use audio_encoder_element::AudioEncoderElement;

// H.264 video codec
#[cfg(feature = "h264")]
mod h264;
#[cfg(feature = "h264")]
pub use crate::control::RateControlMode;
#[cfg(feature = "h264")]
pub use h264::{
    Complexity, H264Decoder, H264Encoder, H264EncoderConfig, Profile, SpsPpsStrategy, UsageType,
};

// V4L2 M2M stateful hardware encoder
#[cfg(feature = "v4l2-m2m")]
mod v4l2_m2m;
#[cfg(feature = "v4l2-m2m")]
pub use v4l2_m2m::{
    V4l2CodedFormat, V4l2H264Profile, V4l2M2mEncoderConfig, V4l2M2mH264Encoder, find_m2m_encoder,
};

// AV1 video codecs
#[cfg(feature = "av1-decode")]
mod decoder;
#[cfg(feature = "av1-decode")]
pub use decoder::Dav1dDecoder;

// VP8/VP9 video codecs
#[cfg(feature = "vpx")]
mod vpx;
#[cfg(feature = "vpx")]
mod vpx_pool;
#[cfg(feature = "vpx")]
pub use vpx::{VpxCodec, VpxDecoder};

#[cfg(feature = "av1-encode")]
mod encoder;
#[cfg(feature = "av1-encode")]
pub use encoder::{Rav1eConfig, Rav1eEncoder};

// Audio codecs - Symphonia (decode only)
#[cfg(any(
    feature = "audio-flac",
    feature = "audio-mp3",
    feature = "audio-aac",
    feature = "audio-vorbis"
))]
mod audio;

#[cfg(any(
    feature = "audio-flac",
    feature = "audio-mp3",
    feature = "audio-aac",
    feature = "audio-vorbis"
))]
pub use audio::{AudioFrameInfo, SymphoniaDecoder, SymphoniaFormat};

// Opus audio codec (encode + decode)
#[cfg(feature = "opus")]
mod opus;
#[cfg(feature = "opus")]
pub use opus::{OpusApplication, OpusDecoder, OpusEncoder};

// AAC audio encoder (FDK-AAC)
#[cfg(feature = "aac-encode")]
mod aac;
#[cfg(feature = "aac-encode")]
pub use aac::AacEncoder;

// Streaming AAC decoder (symphonia) — decodes raw access units, unlike
// SymphoniaDecoder's container probing.
#[cfg(feature = "audio-aac")]
mod aac_decoder;
#[cfg(feature = "audio-aac")]
pub use aac_decoder::AacDecoder;

// Streaming Vorbis decoder (symphonia) — same shape for demuxed packets.
#[cfg(feature = "audio-vorbis")]
mod vorbis_decoder;
#[cfg(feature = "audio-vorbis")]
pub use vorbis_decoder::VorbisDecoder;

// Streaming MPEG audio decoder (symphonia): MP3, MP2, MP1 (#323).
#[cfg(feature = "audio-mp3")]
mod mp3_decoder;
#[cfg(feature = "audio-mp3")]
pub use mp3_decoder::Mp3Decoder;

// Streaming FLAC decoder (symphonia, #323).
#[cfg(feature = "audio-flac")]
mod flac_decoder;
#[cfg(feature = "audio-flac")]
pub use flac_decoder::FlacDecoder;

// AC-3 / E-AC-3 decoder (oxideav-ac3, pure Rust).
#[cfg(feature = "eac3")]
mod eac3_decoder;
#[cfg(feature = "eac3")]
pub use eac3_decoder::Eac3Decoder;

// Image codecs
#[cfg(any(feature = "image-jpeg", feature = "image-png"))]
mod image;

#[cfg(any(feature = "image-jpeg", feature = "image-png"))]
pub use image::{ColorType, ImageFrame};

#[cfg(feature = "image-jpeg")]
pub use image::{JpegDecoder, JpegEncoder, JpegQualityControl};

#[cfg(feature = "image-png")]
pub use image::{PngDecoder, PngEncoder};
