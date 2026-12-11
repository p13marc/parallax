//! Streaming FLAC decoder (symphonia, pure Rust; #323).
//!
//! Decodes FLAC frames one at a time, as Matroska stores them under
//! `A_FLAC` — one frame per block, the stream's metadata in CodecPrivate.
//! Unlike [`SymphoniaDecoder`], which probes a whole `.flac` file as a
//! container on every call, this decodes the elementary stream a demuxer
//! hands over.
//!
//! [`SymphoniaDecoder`]: crate::elements::codec::SymphoniaDecoder

use super::audio_traits::{AudioDecoder, AudioSamples};
use crate::error::{Error, Result};
use crate::format::SampleFormat;

use symphonia::core::codecs::audio::well_known::CODEC_ID_FLAC;
use symphonia::core::codecs::audio::{
    AudioCodecParameters, AudioDecoder as SymphoniaAudioDecoder, AudioDecoderOptions,
};
use symphonia::core::packet::PacketRef;
use symphonia::core::units::{Duration, Timestamp};

/// Length of a STREAMINFO block's body.
const STREAMINFO_LEN: usize = 34;

/// Streaming FLAC decoder implementing [`AudioDecoder`].
///
/// Built from the stream's metadata — Matroska's CodecPrivate (`fLaC` and the
/// metadata blocks), an MP4 `dfLa` box's blocks, or the 34-byte STREAMINFO
/// body alone. Feed it one FLAC frame per call; wrap in
/// [`AudioDecoderElement`] for pipeline use:
///
/// ```rust,ignore
/// let private = track.audio_info.as_ref().unwrap().codec_private.clone()
///     .ok_or("track has no decoder configuration")?;
/// pipeline.add_transform("flacdec", AudioDecoderElement::new(FlacDecoder::from_codec_private(&private)?));
/// ```
///
/// Output is interleaved f32 at the stream's rate, whatever its bit depth.
///
/// [`AudioDecoderElement`]: crate::elements::codec::AudioDecoderElement
pub struct FlacDecoder {
    inner: Box<dyn SymphoniaAudioDecoder>,
    sample_rate: u32,
    channels: u32,
    /// Scratch for one frame's interleaved samples.
    samples: Vec<f32>,
    /// Spent output Vec handed back by the element wrapper (#143).
    recycled: Vec<u8>,
    frames_in: u64,
}

/// The STREAMINFO body in `private`: after an optional `fLaC`, the metadata
/// blocks are walked to the one of type 0.
fn streaminfo(private: &[u8]) -> Option<&[u8]> {
    if private.len() == STREAMINFO_LEN {
        return Some(private);
    }
    let mut blocks = private.strip_prefix(b"fLaC").unwrap_or(private);
    while let [flags, a, b, c, rest @ ..] = blocks {
        let len = usize::from(*a) << 16 | usize::from(*b) << 8 | usize::from(*c);
        let body = rest.get(..len)?;
        if flags & 0x7F == 0 && len >= STREAMINFO_LEN {
            return Some(&body[..STREAMINFO_LEN]);
        }
        if flags & 0x80 != 0 {
            return None;
        }
        blocks = &rest[len..];
    }
    None
}

impl FlacDecoder {
    /// A decoder for the stream `private` describes.
    pub fn from_codec_private(private: &[u8]) -> Result<Self> {
        let info = streaminfo(private).ok_or_else(|| {
            Error::Config("FLAC decoder configuration holds no STREAMINFO block".into())
        })?;
        // STREAMINFO (big-endian bit fields): block sizes (2 × 16), frame
        // sizes (2 × 24), then 20 bits of rate, 3 of channels - 1.
        let sample_rate =
            u32::from(info[10]) << 12 | u32::from(info[11]) << 4 | u32::from(info[12]) >> 4;
        let channels = u32::from((info[12] >> 1) & 0x07) + 1;
        if sample_rate == 0 {
            return Err(Error::Config(
                "FLAC STREAMINFO declares no sample rate".into(),
            ));
        }

        let mut params = AudioCodecParameters::new();
        params.codec = CODEC_ID_FLAC;
        params.extra_data = Some(info.into());
        let inner = symphonia::default::get_codecs()
            .make_audio_decoder(&params, &AudioDecoderOptions::default())
            .map_err(|e| Error::Config(format!("FLAC decoder init failed: {e}")))?;

        Ok(Self {
            inner,
            sample_rate,
            channels,
            samples: Vec::new(),
            recycled: Vec::new(),
            frames_in: 0,
        })
    }

    /// Frames decoded so far.
    pub fn frames_in(&self) -> u64 {
        self.frames_in
    }
}

impl AudioDecoder for FlacDecoder {
    fn codec(&self) -> crate::format::AudioCodec {
        crate::format::AudioCodec::Flac
    }

    fn decode(&mut self, packet: &[u8]) -> Result<AudioSamples> {
        let packet_ref = PacketRef::new(0, Timestamp::ZERO, Duration::ZERO, packet);
        let decoded = self
            .inner
            .decode_ref(&packet_ref)
            .map_err(|e| Error::Element(format!("FLAC decode error: {e}")))?;

        let spec = decoded.spec();
        self.sample_rate = spec.rate();
        self.channels = spec.channels().count() as u32;
        let frames = decoded.frames();
        decoded.copy_to_vec_interleaved(&mut self.samples);

        let mut data = std::mem::take(&mut self.recycled);
        data.clear();
        data.reserve(self.samples.len() * 4);
        for s in &self.samples {
            data.extend_from_slice(&s.to_le_bytes());
        }
        self.frames_in += 1;

        Ok(AudioSamples {
            data,
            format: SampleFormat::F32Le,
            channels: self.channels,
            sample_rate: self.sample_rate,
            samples_per_channel: frames,
            pts: 0, // Set by the element wrapper.
        })
    }

    fn flush(&mut self) -> Result<Option<AudioSamples>> {
        // Every frame decodes on its own: nothing is held back.
        Ok(None)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn output_sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn output_channels(&self) -> u32 {
        self.channels
    }

    fn output_format(&self) -> SampleFormat {
        SampleFormat::F32Le
    }

    fn recycle(&mut self, mut data: Vec<u8>) {
        data.clear();
        self.recycled = data;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A STREAMINFO body: 4096-sample blocks, 44.1 kHz, stereo, 16 bits.
    fn info() -> [u8; STREAMINFO_LEN] {
        let mut body = [0u8; STREAMINFO_LEN];
        body[0..2].copy_from_slice(&4096u16.to_be_bytes());
        body[2..4].copy_from_slice(&4096u16.to_be_bytes());
        // 44100 = 0x0AC44: 20 bits, then channels-1 = 1, then bps-1 = 15.
        body[10] = 0x0A;
        body[11] = 0xC4;
        body[12] = 0x40 | (1 << 1);
        body[13] = 0xF0;
        body
    }

    #[test]
    fn the_configuration_is_found_in_every_form_it_comes_in() {
        let body = info();
        let mut blocks = vec![0x80, 0, 0, STREAMINFO_LEN as u8];
        blocks.extend_from_slice(&body);
        let matroska = [b"fLaC".as_slice(), &blocks].concat();
        for private in [&body[..], &blocks[..], &matroska[..]] {
            let decoder = FlacDecoder::from_codec_private(private).unwrap();
            assert_eq!(
                (decoder.output_sample_rate(), decoder.output_channels()),
                (44_100, 2)
            );
        }
    }

    #[test]
    fn a_configuration_without_streaminfo_is_refused() {
        assert!(FlacDecoder::from_codec_private(&[]).is_err());
        assert!(FlacDecoder::from_codec_private(b"fLaC").is_err());
        // A last block of another type (4, a comment), and nothing else.
        assert!(FlacDecoder::from_codec_private(&[b'f', b'L', b'a', b'C', 0x84, 0, 0, 0]).is_err());
    }
}
