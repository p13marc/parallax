//! Opus audio codec implementation.
//!
//! This module provides Opus encoding and decoding using the `opus` crate
//! (bindings to libopus).
//!
//! # Features
//!
//! - High-quality audio at low bitrates (6-510 kbps)
//! - Supports speech and music
//! - Low latency (2.5ms to 60ms frames)
//! - Variable bitrate (VBR) and constant bitrate (CBR)
//!
//! # Frame Sizes
//!
//! Opus supports specific frame sizes at 48kHz:
//! - 120 samples (2.5ms)
//! - 240 samples (5ms)
//! - 480 samples (10ms)
//! - 960 samples (20ms) - default
//! - 1920 samples (40ms)
//! - 2880 samples (60ms)
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::elements::codec::{OpusEncoder, OpusDecoder, OpusApplication};
//!
//! // Create encoder for music at 128 kbps
//! let mut encoder = OpusEncoder::new(48000, 2, 128000, OpusApplication::Audio)?;
//!
//! // Create decoder
//! let mut decoder = OpusDecoder::new(48000, 2)?;
//!
//! // Encode samples (must be 960 samples per channel for 20ms frames)
//! let samples = AudioSamples::from_s16(&pcm_data, 2, 48000);
//! let packets = encoder.encode(samples.as_view())?;
//!
//! // Decode packets
//! for packet in packets {
//!     let decoded = decoder.decode(packet.as_ref())?;
//! }
//! ```
//!
//! # Build Dependencies
//!
//! Requires libopus system library:
//!
//! - **Fedora/RHEL**: `sudo dnf install opus-devel`
//! - **Debian/Ubuntu**: `sudo apt install libopus-dev`
//! - **Arch**: `sudo pacman -S opus`
//! - **macOS**: `brew install opus`

use super::audio_traits::{
    AudioDecoder, AudioEncoder, AudioPacketSink, AudioSamples, AudioSamplesRef, S16Frames,
};
use crate::error::{Error, Result};
use crate::format::SampleFormat;

use opus::{Application, Channels, Decoder as OpusDecoderInner, Encoder as OpusEncoderInner};

/// Opus application mode.
///
/// Affects encoding optimization strategy.
#[derive(Clone, Copy, Debug, Default)]
pub enum OpusApplication {
    /// Optimized for voice/speech (VOIP).
    Voip,
    /// Optimized for music and general audio.
    #[default]
    Audio,
    /// Restricted low-delay mode for real-time applications.
    LowDelay,
}

impl From<OpusApplication> for Application {
    fn from(app: OpusApplication) -> Self {
        match app {
            OpusApplication::Voip => Application::Voip,
            OpusApplication::Audio => Application::Audio,
            OpusApplication::LowDelay => Application::LowDelay,
        }
    }
}

/// Validate sample rate for Opus.
fn validate_sample_rate(rate: u32) -> Result<u32> {
    match rate {
        8000 | 12000 | 16000 | 24000 | 48000 => Ok(rate),
        _ => Err(Error::Config(format!(
            "Opus only supports sample rates: 8000, 12000, 16000, 24000, 48000 Hz (got {})",
            rate
        ))),
    }
}

/// Convert channel count to opus Channels.
fn to_opus_channels(channels: u32) -> Result<Channels> {
    match channels {
        1 => Ok(Channels::Mono),
        2 => Ok(Channels::Stereo),
        _ => Err(Error::Config(format!(
            "Opus only supports mono (1) or stereo (2) channels (got {})",
            channels
        ))),
    }
}

/// Opus audio encoder.
///
/// Encodes PCM audio to Opus packets. Input must be S16 interleaved samples.
///
/// # Frame Size Requirements
///
/// Opus requires input to be exact frame sizes. At 48kHz, valid sizes are:
/// - 120, 240, 480, 960, 1920, 2880 samples per channel
///
/// The encoder buffers input and produces packets when enough samples are available.
pub struct OpusEncoder {
    /// Inner opus encoder.
    encoder: OpusEncoderInner,
    /// Sample rate in Hz.
    sample_rate: u32,
    /// Number of channels.
    channels: u32,
    /// Target bitrate in bits per second.
    #[allow(dead_code)]
    bitrate: u32,
    /// Frame size in samples per channel (default: 960 = 20ms at 48kHz).
    frame_size: usize,
    /// Samples waiting to make a whole frame.
    frames: S16Frames,
    /// Packets produced.
    packets_out: u64,
}

/// The largest packet Opus is asked to make.
const MAX_OPUS_PACKET: usize = 4000;

impl OpusEncoder {
    /// Create a new Opus encoder.
    ///
    /// # Arguments
    ///
    /// * `sample_rate` - Sample rate (8000, 12000, 16000, 24000, or 48000 Hz)
    /// * `channels` - Number of channels (1 or 2)
    /// * `bitrate` - Target bitrate in bits per second (6000-510000)
    /// * `application` - Encoding mode optimization
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let encoder = OpusEncoder::new(48000, 2, 128000, OpusApplication::Audio)?;
    /// ```
    pub fn new(
        sample_rate: u32,
        channels: u32,
        bitrate: u32,
        application: OpusApplication,
    ) -> Result<Self> {
        let _ = validate_sample_rate(sample_rate)?;
        let opus_channels = to_opus_channels(channels)?;

        let mut encoder = OpusEncoderInner::new(sample_rate, opus_channels, application.into())
            .map_err(|e| Error::Config(format!("Failed to create Opus encoder: {:?}", e)))?;

        // Set bitrate
        encoder
            .set_bitrate(opus::Bitrate::Bits(bitrate as i32))
            .map_err(|e| Error::Config(format!("Failed to set Opus bitrate: {:?}", e)))?;

        // Default frame size: 20ms at the given sample rate
        let frame_size = (sample_rate as usize * 20) / 1000;

        Ok(Self {
            encoder,
            sample_rate,
            channels,
            bitrate,
            frame_size,
            frames: S16Frames::new(frame_size * channels as usize),
            packets_out: 0,
        })
    }

    /// Set the frame size in samples per channel.
    ///
    /// Valid values at 48kHz: 120, 240, 480, 960, 1920, 2880
    pub fn set_frame_size(&mut self, samples_per_channel: usize) -> Result<()> {
        // Validate frame size (must correspond to 2.5, 5, 10, 20, 40, or 60 ms)
        let duration_us = (samples_per_channel * 1_000_000) / self.sample_rate as usize;
        match duration_us {
            2500 | 5000 | 10000 | 20000 | 40000 | 60000 => {
                self.frame_size = samples_per_channel;
                self.frames
                    .set_frame(samples_per_channel * self.channels as usize);
                Ok(())
            }
            _ => Err(Error::Config(format!(
                "Invalid Opus frame size: {} samples ({} us). Must be 2.5, 5, 10, 20, 40, or 60 ms",
                samples_per_channel, duration_us
            ))),
        }
    }

    /// Get the number of packets produced.
    pub fn packets_out(&self) -> u64 {
        self.packets_out
    }

    /// Encode every whole frame that is waiting, each straight into the
    /// memory `out` gives for it: Opus writes where it is told, so a packet
    /// is never anywhere but the buffer that leaves.
    fn encode_waiting(&mut self, out: &mut dyn AudioPacketSink) -> Result<()> {
        let Self {
            encoder,
            frames,
            packets_out,
            frame_size,
            ..
        } = self;
        frames.each_frame(|frame| {
            out.write(MAX_OPUS_PACKET, *frame_size, &mut |packet| {
                encoder
                    .encode(frame, packet)
                    .map_err(|e| Error::Element(format!("Opus encode error: {:?}", e)))
            })?;
            *packets_out += 1;
            Ok(())
        })
    }
}

impl AudioEncoder for OpusEncoder {
    fn codec(&self) -> crate::format::AudioCodec {
        crate::format::AudioCodec::Opus
    }

    fn encode(
        &mut self,
        samples: AudioSamplesRef<'_>,
        out: &mut dyn AudioPacketSink,
    ) -> Result<()> {
        self.frames.push(samples)?;
        self.encode_waiting(out)
    }

    fn flush(&mut self, out: &mut dyn AudioPacketSink) -> Result<()> {
        // What is left is less than a frame: filled out with silence.
        if self.frames.pad() {
            self.encode_waiting(out)?;
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.frames.clear();
        // The predictor and the overlap are of the audio before the seek.
        if let Err(e) = self.encoder.reset_state() {
            tracing::warn!("opus encoder reset failed: {e:?}");
        }
    }

    fn frame_size(&self) -> Option<usize> {
        Some(self.frame_size)
    }

    fn codec_data(&self) -> Option<Vec<u8>> {
        // Opus doesn't require codec-specific data for basic operation
        // OpusHead would go here for Ogg encapsulation
        None
    }

    fn has_pending(&self) -> bool {
        !self.frames.is_empty()
    }

    fn output_sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn output_channels(&self) -> u32 {
        self.channels
    }
}

/// Opus audio decoder.
///
/// Decodes Opus packets to PCM audio (S16 interleaved samples).
pub struct OpusDecoder {
    /// Inner opus decoder.
    decoder: OpusDecoderInner,
    /// Sample rate in Hz.
    sample_rate: u32,
    /// Number of channels.
    channels: u32,
    /// Packets decoded.
    packets_in: u64,
    /// Reused i16 decode scratch (worst-case frame, sized once).
    pcm_scratch: Vec<i16>,
    /// Spent output Vec handed back by the element wrapper (#143).
    recycled: Vec<u8>,
}

impl OpusDecoder {
    /// Create a new Opus decoder.
    ///
    /// # Arguments
    ///
    /// * `sample_rate` - Output sample rate (8000, 12000, 16000, 24000, or 48000 Hz)
    /// * `channels` - Number of output channels (1 or 2)
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let decoder = OpusDecoder::new(48000, 2)?;
    /// ```
    pub fn new(sample_rate: u32, channels: u32) -> Result<Self> {
        let _ = validate_sample_rate(sample_rate)?;
        let opus_channels = to_opus_channels(channels)?;

        let decoder = OpusDecoderInner::new(sample_rate, opus_channels)
            .map_err(|e| Error::Config(format!("Failed to create Opus decoder: {:?}", e)))?;

        Ok(Self {
            decoder,
            sample_rate,
            channels,
            packets_in: 0,
            pcm_scratch: Vec::new(),
            recycled: Vec::new(),
        })
    }

    /// Get the number of packets decoded.
    pub fn packets_in(&self) -> u64 {
        self.packets_in
    }
}

impl AudioDecoder for OpusDecoder {
    fn codec(&self) -> crate::format::AudioCodec {
        crate::format::AudioCodec::Opus
    }

    fn decode(&mut self, packet: &[u8]) -> Result<AudioSamples> {
        // Maximum frame size: 120ms at 48kHz = 5760 samples per channel.
        // The scratch is sized once and reused — a fresh zero-filled Vec
        // per packet cost an allocation plus a 23 KB memset (#143).
        let max_samples = 5760 * self.channels as usize;
        self.pcm_scratch.resize(max_samples, 0);

        let decoded_samples = self
            .decoder
            .decode(packet, &mut self.pcm_scratch, false)
            .map_err(|e| Error::Element(format!("Opus decode error: {:?}", e)))?;

        self.packets_in += 1;

        // Pack the decoded prefix into the recycled Vec, exact-size.
        let used = decoded_samples * self.channels as usize;
        let mut bytes = std::mem::take(&mut self.recycled);
        bytes.clear();
        bytes.reserve(used * 2);
        for s in &self.pcm_scratch[..used] {
            bytes.extend_from_slice(&s.to_le_bytes());
        }

        Ok(AudioSamples {
            data: bytes,
            format: SampleFormat::S16Le,
            channels: self.channels,
            sample_rate: self.sample_rate,
            samples_per_channel: decoded_samples,
            pts: 0, // Will be set by element wrapper
        })
    }

    fn flush(&mut self) -> Result<Option<AudioSamples>> {
        // Opus decoder doesn't buffer, nothing to flush
        Ok(None)
    }

    fn reset(&mut self) {
        // The overlap-add tail belongs to the abandoned stream position; a
        // seek that kept it opens the new position with a cross-fade from
        // wherever playback used to be.
        if let Err(e) = self.decoder.reset_state() {
            tracing::warn!("opus decoder reset failed: {e:?}");
        }
    }

    fn output_sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn output_channels(&self) -> u32 {
        self.channels
    }

    fn output_format(&self) -> SampleFormat {
        SampleFormat::S16Le
    }

    fn recycle(&mut self, mut data: Vec<u8>) {
        data.clear();
        self.recycled = data;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Drive the encoder by hand: samples in, their packets as vectors.
    fn encode(encoder: &mut OpusEncoder, samples: AudioSamplesRef<'_>) -> Result<Vec<Vec<u8>>> {
        let mut out = crate::elements::codec::OwnedAudioPackets::default();
        AudioEncoder::encode(encoder, samples, &mut out)?;
        Ok(out.into_bytes())
    }

    /// What the encoder still held.
    fn flush(encoder: &mut OpusEncoder) -> Result<Vec<Vec<u8>>> {
        let mut out = crate::elements::codec::OwnedAudioPackets::default();
        AudioEncoder::flush(encoder, &mut out)?;
        Ok(out.into_bytes())
    }

    #[test]
    fn test_opus_encoder_creation() {
        let encoder = OpusEncoder::new(48000, 2, 128000, OpusApplication::Audio);
        assert!(encoder.is_ok());
    }

    #[test]
    fn test_opus_encoder_invalid_sample_rate() {
        let encoder = OpusEncoder::new(44100, 2, 128000, OpusApplication::Audio);
        assert!(encoder.is_err());
    }

    #[test]
    fn test_opus_encoder_invalid_channels() {
        let encoder = OpusEncoder::new(48000, 4, 128000, OpusApplication::Audio);
        assert!(encoder.is_err());
    }

    #[test]
    fn test_opus_decoder_creation() {
        let decoder = OpusDecoder::new(48000, 2);
        assert!(decoder.is_ok());
    }

    #[test]
    fn test_opus_encode_decode_roundtrip() {
        let mut encoder = OpusEncoder::new(48000, 2, 128000, OpusApplication::Audio).unwrap();
        let mut decoder = OpusDecoder::new(48000, 2).unwrap();

        // Generate a 20ms sine wave (960 samples per channel at 48kHz)
        let samples_per_channel = 960;
        let mut pcm: Vec<i16> = Vec::with_capacity(samples_per_channel * 2);
        for i in 0..samples_per_channel {
            let t = i as f32 / 48000.0;
            let sample = ((t * 440.0 * 2.0 * std::f32::consts::PI).sin() * 16000.0) as i16;
            pcm.push(sample); // Left
            pcm.push(sample); // Right
        }

        let input = AudioSamples::from_s16(&pcm, 2, 48000);
        let packets = encode(&mut encoder, input.as_view()).unwrap();

        // Should produce exactly 1 packet for 20ms frame
        assert_eq!(packets.len(), 1);

        // Decode the packet
        let decoded = decoder.decode(&packets[0]).unwrap();

        // Should have same number of samples
        assert_eq!(decoded.samples_per_channel, samples_per_channel);
        assert_eq!(decoded.channels, 2);
        assert_eq!(decoded.sample_rate, 48000);
    }

    #[test]
    fn test_opus_encoder_buffering() {
        let mut encoder = OpusEncoder::new(48000, 2, 128000, OpusApplication::Audio).unwrap();

        // Send less than a full frame (960 samples)
        let small_input: Vec<i16> = vec![0i16; 480 * 2]; // 480 samples stereo
        let samples = AudioSamples::from_s16(&small_input, 2, 48000);

        let packets = encode(&mut encoder, samples.as_view()).unwrap();
        // Should buffer, no output yet
        assert!(packets.is_empty());
        assert!(encoder.has_pending());

        // Send more samples to complete the frame
        let packets = encode(&mut encoder, samples.as_view()).unwrap();
        // Now should output a packet
        assert_eq!(packets.len(), 1);
    }

    #[test]
    fn test_opus_encoder_flush() {
        let mut encoder = OpusEncoder::new(48000, 2, 128000, OpusApplication::Audio).unwrap();

        // Send partial frame
        let small_input: Vec<i16> = vec![0i16; 100 * 2]; // 100 samples stereo
        let samples = AudioSamples::from_s16(&small_input, 2, 48000);
        encode(&mut encoder, samples.as_view()).unwrap();

        // Flush should pad and encode remaining
        let packets = flush(&mut encoder).unwrap();
        assert_eq!(packets.len(), 1);
        assert!(!encoder.has_pending());
    }

    #[test]
    fn test_opus_frame_size_setting() {
        let mut encoder = OpusEncoder::new(48000, 2, 128000, OpusApplication::Audio).unwrap();

        // Valid frame sizes
        assert!(encoder.set_frame_size(120).is_ok()); // 2.5ms
        assert!(encoder.set_frame_size(240).is_ok()); // 5ms
        assert!(encoder.set_frame_size(480).is_ok()); // 10ms
        assert!(encoder.set_frame_size(960).is_ok()); // 20ms
        assert!(encoder.set_frame_size(1920).is_ok()); // 40ms
        assert!(encoder.set_frame_size(2880).is_ok()); // 60ms

        // Invalid frame size
        assert!(encoder.set_frame_size(1000).is_err());
    }
}
