//! AAC audio encoder implementation.
//!
//! This module provides AAC encoding using the `fdk-aac` crate
//! (bindings to Fraunhofer FDK-AAC).
//!
//! # License Warning
//!
//! **FDK-AAC has patent license restrictions for commercial use.**
//! Please review the FDK-AAC license before using in commercial products.
//!
//! # Features
//!
//! - High-quality AAC-LC encoding
//! - Supports mono and stereo
//! - Configurable bitrate (64-320 kbps typical)
//! - Common for streaming (HLS, DASH)
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::elements::codec::AacEncoder;
//!
//! // Create encoder for stereo at 128 kbps
//! let mut encoder = AacEncoder::new(44100, 2, 128000)?;
//!
//! // Encode samples (S16 interleaved)
//! let samples = AudioSamples::from_s16(&pcm_data, 2, 44100);
//! let packets = encoder.encode(samples.as_view())?;
//! ```
//!
//! # Framing
//!
//! [`AacEncoder::new`] emits **raw** access units, as an MP4 or Matroska
//! muxer wants them, with the configuration out of band
//! ([`AacEncoder::adts_config`]). [`AacEncoder::adts`] emits **ADTS**
//! frames — a 7-byte header on each — which is what MPEG-TS and HLS carry
//! (#361). Into a `TsMuxElement` either works: raw units need the track's
//! `TsMuxTrack::with_aac_config(encoder.adts_config()?)`, ADTS frames need
//! nothing.
//!
//! # Build Dependencies
//!
//! Requires FDK-AAC library:
//!
//! - **Fedora/RHEL**: `sudo dnf install fdk-aac-devel` (from RPM Fusion)
//! - **Debian/Ubuntu**: `sudo apt install libfdk-aac-dev`
//! - **Arch**: `sudo pacman -S libfdk-aac`
//! - **macOS**: `brew install fdk-aac`

use super::audio_traits::{AudioEncoder, AudioPacketSink, AudioSamplesRef, S16Frames};
use crate::error::{Error, Result};

use fdk_aac::enc::{AudioObjectType, BitRate, ChannelMode, Encoder, EncoderParams};

/// Maximum bytes one AAC-LC access unit can occupy, per channel.
///
/// ISO/IEC 14496-3 caps an AAC-LC frame at 6144 bits per channel, and
/// `aacEncEncode` wants an output buffer it cannot overrun — it is handed a
/// size, not a growable buffer. Sizing the scratch to the spec maximum means
/// the encoder can never be short of room whatever the bitrate.
const MAX_AU_BYTES_PER_CHANNEL: usize = 6144 / 8;

/// AAC audio encoder.
///
/// Encodes PCM audio to AAC-LC packets using FDK-AAC.
///
/// # License Note
///
/// FDK-AAC is not fully royalty-free. Review license terms before commercial use.
pub struct AacEncoder {
    /// Inner FDK-AAC encoder.
    encoder: Encoder,
    /// Sample rate in Hz.
    sample_rate: u32,
    /// Number of channels.
    channels: u32,
    /// Target bitrate in bits per second.
    bitrate: u32,
    /// Frame size (samples per channel per frame).
    frame_size: usize,
    /// Whether each packet is an ADTS frame rather than a raw access unit.
    adts: bool,
    /// Samples waiting to make a whole frame.
    frames: S16Frames,
    /// Packets produced.
    packets_out: u64,
}

impl AacEncoder {
    /// Create a new AAC encoder.
    ///
    /// # Arguments
    ///
    /// * `sample_rate` - Sample rate (typically 44100 or 48000 Hz)
    /// * `channels` - Number of channels (1 or 2)
    /// * `bitrate` - Target bitrate in bits per second (64000-320000 typical)
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let encoder = AacEncoder::new(44100, 2, 128000)?;
    /// ```
    pub fn new(sample_rate: u32, channels: u32, bitrate: u32) -> Result<Self> {
        Self::build(sample_rate, channels, bitrate, false)
    }

    /// An encoder whose packets are **ADTS frames**: each access unit behind
    /// the 7-byte header that names its object type, rate and channels.
    ///
    /// What an MPEG-TS `AacAdts` track (stream type 0x0F) and an HLS
    /// segment carry, and what `AacDecoder::adts` configures itself from.
    /// For MP4 or Matroska use [`new`](Self::new): those containers store
    /// the bare access unit.
    pub fn adts(sample_rate: u32, channels: u32, bitrate: u32) -> Result<Self> {
        Self::build(sample_rate, channels, bitrate, true)
    }

    fn build(sample_rate: u32, channels: u32, bitrate: u32, adts: bool) -> Result<Self> {
        let channel_mode = match channels {
            1 => ChannelMode::Mono,
            2 => ChannelMode::Stereo,
            _ => {
                return Err(Error::Config(format!(
                    "AAC only supports mono (1) or stereo (2) channels (got {})",
                    channels
                )));
            }
        };

        let params = EncoderParams {
            bit_rate: BitRate::Cbr(bitrate),
            sample_rate,
            transport: if adts {
                fdk_aac::enc::Transport::Adts
            } else {
                fdk_aac::enc::Transport::Raw
            },
            channels: channel_mode,
            // AAC-LC: what this encoder has always produced, and the only
            // profile the rest of the tree (ADTS wrapping, esds
            // AudioSpecificConfig) is written for. HE-AAC would change the
            // frame length and the config blob alike.
            audio_object_type: AudioObjectType::Mpeg4LowComplexity,
        };

        let encoder = Encoder::new(params)
            .map_err(|e| Error::Config(format!("Failed to create AAC encoder: {:?}", e)))?;

        // AAC-LC typically uses 1024 samples per frame
        let frame_size = 1024;

        Ok(Self {
            encoder,
            sample_rate,
            channels,
            bitrate,
            frame_size,
            adts,
            frames: S16Frames::new(frame_size * channels as usize),
            packets_out: 0,
        })
    }

    /// The target bitrate this encoder was configured with, in bits/second.
    pub fn bitrate(&self) -> u32 {
        self.bitrate
    }

    /// Get the number of packets produced.
    pub fn packets_out(&self) -> u64 {
        self.packets_out
    }

    /// Get the required frame size in samples per channel.
    pub fn required_frame_size(&self) -> usize {
        self.frame_size
    }

    /// Whether this encoder's packets are ADTS frames ([`adts`](Self::adts))
    /// rather than raw access units ([`new`](Self::new)).
    pub fn is_adts(&self) -> bool {
        self.adts
    }

    /// The stream this encoder makes, as an ADTS header names it: what a
    /// muxer that writes ADTS needs to frame this encoder's **raw** access
    /// units (`TsMuxTrack::with_aac_config`).
    ///
    /// `None` when ADTS cannot name the stream: a sampling rate outside the
    /// standard table.
    pub fn adts_config(&self) -> Option<crate::codec::adts::AdtsConfig> {
        crate::codec::adts::AdtsConfig::lc(self.sample_rate, self.channels)
    }

    /// Encode every whole frame that is waiting, each straight into the
    /// memory `out` gives for it: FDK writes into caller memory, so the
    /// access unit is never anywhere but the buffer that leaves.
    ///
    /// A frame FDK consumes without emitting anything — it primes its
    /// filter bank on the first call — is `fill` returning 0, which `out`
    /// reads as no packet: a zero-length packet downstream is not the same
    /// thing as none.
    fn encode_waiting(&mut self, out: &mut dyn AudioPacketSink) -> Result<()> {
        let Self {
            encoder,
            frames,
            packets_out,
            frame_size,
            channels,
            adts,
            ..
        } = self;
        // An ADTS frame is the access unit behind its header, which may
        // carry a CRC.
        let header = if *adts {
            crate::codec::adts::HEADER_LEN_CRC
        } else {
            0
        };
        let capacity = MAX_AU_BYTES_PER_CHANNEL * *channels as usize + header;
        frames.each_frame(|frame| {
            out.write(capacity, *frame_size, &mut |unit| {
                let info = encoder
                    .encode(frame, unit)
                    .map_err(|e| Error::Element(format!("AAC encode error: {:?}", e)))?;
                if info.output_size > 0 {
                    *packets_out += 1;
                }
                Ok(info.output_size)
            })
        })
    }
}

impl AudioEncoder for AacEncoder {
    fn codec(&self) -> crate::format::AudioCodec {
        crate::format::AudioCodec::Aac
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
        // The samples go. FDK's own overlap stays — the binding has no
        // call that clears it short of a new encoder, which would prime
        // again — and is one frame of the old position's audio, faded
        // under the first packet after the seek.
        self.frames.clear();
    }

    fn frame_size(&self) -> Option<usize> {
        Some(self.frame_size)
    }

    fn codec_data(&self) -> Option<Vec<u8>> {
        // AAC AudioSpecificConfig would go here
        // FDK-AAC provides this via encoder.info()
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Drive the encoder by hand: samples in, their packets as vectors.
    fn encode(encoder: &mut AacEncoder, samples: AudioSamplesRef<'_>) -> Result<Vec<Vec<u8>>> {
        let mut out = crate::elements::codec::OwnedAudioPackets::default();
        AudioEncoder::encode(encoder, samples, &mut out)?;
        Ok(out.into_bytes())
    }

    /// What the encoder still held.
    fn flush(encoder: &mut AacEncoder) -> Result<Vec<Vec<u8>>> {
        let mut out = crate::elements::codec::OwnedAudioPackets::default();
        AudioEncoder::flush(encoder, &mut out)?;
        Ok(out.into_bytes())
    }
    use crate::elements::codec::audio_traits::AudioSamples;

    #[test]
    fn test_aac_encoder_creation() {
        let encoder = AacEncoder::new(44100, 2, 128000);
        assert!(encoder.is_ok());
    }

    /// `adts()` frames every packet; `new()` does not, and its
    /// configuration is the one an ADTS header for the same stream names.
    #[test]
    fn the_adts_encoder_frames_what_the_raw_one_does_not() {
        use crate::codec::adts::{AdtsHeader, frames};

        let tone: Vec<i16> = (0..1024 * 8)
            .flat_map(|n| {
                let v =
                    ((n as f32 * 1000.0 * std::f32::consts::TAU / 48_000.0).sin() * 8000.0) as i16;
                [v, v]
            })
            .collect();
        let samples = AudioSamples::from_s16(&tone, 2, 48_000);

        let mut adts = AacEncoder::adts(48_000, 2, 128_000).unwrap();
        assert!(adts.is_adts());
        let packets = encode(&mut adts, samples.as_view()).unwrap();
        assert!(!packets.is_empty());
        let config = adts.adts_config().unwrap();
        for packet in &packets {
            let mut walk = frames(packet);
            let frame = walk.next().expect("an ADTS frame");
            assert_eq!(frame.header.config, config);
            assert!(
                walk.next().is_none() && walk.remainder().is_empty(),
                "one frame, whole"
            );
        }

        let mut raw = AacEncoder::new(48_000, 2, 128_000).unwrap();
        assert!(!raw.is_adts());
        let packets = encode(&mut raw, samples.as_view()).unwrap();
        assert!(!packets.is_empty());
        for packet in &packets {
            assert!(
                AdtsHeader::parse(packet).is_none_or(|h| h.frame_len != packet.len()),
                "a raw access unit"
            );
        }
        assert_eq!(raw.adts_config(), Some(config));
    }

    #[test]
    fn test_aac_encoder_invalid_channels() {
        let encoder = AacEncoder::new(44100, 4, 128000);
        assert!(encoder.is_err());
    }

    #[test]
    fn test_aac_encode_frame() {
        let mut encoder = AacEncoder::new(44100, 2, 128000).unwrap();

        // Generate 1024 samples (one AAC frame) of silence, stereo
        let pcm: Vec<i16> = vec![0i16; 1024 * 2];
        let samples = AudioSamples::from_s16(&pcm, 2, 44100);

        let packets = encode(&mut encoder, samples.as_view()).unwrap();
        // Should produce exactly 1 packet
        assert_eq!(packets.len(), 1);
        // AAC packet should have data
        assert!(!packets[0].is_empty());
    }

    #[test]
    fn test_aac_encoder_buffering() {
        let mut encoder = AacEncoder::new(44100, 2, 128000).unwrap();

        // Send less than a full frame (1024 samples)
        let small_input: Vec<i16> = vec![0i16; 512 * 2];
        let samples = AudioSamples::from_s16(&small_input, 2, 44100);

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
    fn test_aac_encoder_flush() {
        let mut encoder = AacEncoder::new(44100, 2, 128000).unwrap();

        // Send partial frame
        let small_input: Vec<i16> = vec![0i16; 100 * 2];
        let samples = AudioSamples::from_s16(&small_input, 2, 44100);
        encode(&mut encoder, samples.as_view()).unwrap();

        // Flush should pad and encode remaining
        let packets = flush(&mut encoder).unwrap();
        assert_eq!(packets.len(), 1);
        assert!(!encoder.has_pending());
    }
}
