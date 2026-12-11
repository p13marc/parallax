//! Streaming AAC decoder (symphonia, pure Rust).
//!
//! Decodes AAC access units one packet at a time, unlike
//! [`SymphoniaDecoder`], which re-probes its input as a *container* on every
//! call and therefore cannot decode a demuxed elementary stream at all.
//!
//! AAC reaches a decoder in two shapes, and this takes both:
//!
//! - **Raw access units with the configuration out of band** — what
//!   [`Mp4Demux`] and `MkvDemux` emit. The container states the
//!   `AudioSpecificConfig` once; build with [`AacDecoder::from_asc`].
//! - **ADTS**, where every frame carries its own header — what
//!   `TsDemuxElement` emits for MPEG-TS, and so what HLS audio is. There is
//!   no configuration to hand over up front, and it can change mid-stream;
//!   build with [`AacDecoder::adts`].
//!
//! [`Mp4Demux`]: crate::elements::demux::Mp4Demux
//! [`SymphoniaDecoder`]: crate::elements::codec::SymphoniaDecoder

use super::audio_traits::{AudioDecoder, AudioSamples};
use crate::codec::adts::{self, AdtsConfig};
use crate::error::{Error, Result};
use crate::format::SampleFormat;

use symphonia::core::codecs::audio::well_known::CODEC_ID_AAC;
use symphonia::core::codecs::audio::{
    AudioCodecParameters, AudioDecoder as SymphoniaAudioDecoder, AudioDecoderOptions,
};
use symphonia::core::packet::PacketRef;
use symphonia::core::units::{Duration, Timestamp};

/// Streaming AAC decoder implementing [`AudioDecoder`].
///
/// Initialize it from the `AudioSpecificConfig` a demuxer provides — for MP4,
/// [`Mp4AudioInfo::audio_specific_config`] — and feed it raw access units.
/// Wrap it in [`AudioDecoderElement`] to use it as a pipeline element:
///
/// ```rust,ignore
/// let asc = demux.track(audio_id).unwrap()
///     .audio_info.as_ref().unwrap()
///     .audio_specific_config.clone()
///     .ok_or("track has no decoder configuration")?;
/// let decoder = AacDecoder::from_asc(&asc)?;
/// pipeline.add_transform("aacdec", AudioDecoderElement::new(decoder));
/// ```
///
/// Scope matches symphonia's AAC support: AAC-LC, mono or stereo, 1024-sample
/// frames. HE-AAC (SBR) and multichannel configurations error — at
/// construction for [`from_asc`](Self::from_asc), on the first frame for
/// [`adts`](Self::adts).
///
/// [`Mp4AudioInfo::audio_specific_config`]: crate::elements::demux::Mp4AudioInfo::audio_specific_config
/// [`AudioDecoderElement`]: crate::elements::codec::AudioDecoderElement
pub struct AacDecoder {
    /// `None` only for an ADTS decoder that has not seen its first frame.
    inner: Option<Box<dyn SymphoniaAudioDecoder>>,
    /// `Some` for an ADTS decoder: the configuration `inner` was built for
    /// (`None` inside until the first header arrives).
    adts: Option<Option<AdtsConfig>>,
    sample_rate: u32,
    channels: u32,
    /// Scratch for the interleaved f32 samples of one decoded frame.
    samples: Vec<f32>,
    /// Spent output Vec handed back by the element wrapper (#143).
    recycled: Vec<u8>,
    packets_in: u64,
}

impl AacDecoder {
    /// Create a decoder from `AudioSpecificConfig` bytes.
    ///
    /// This is the out-of-band configuration MP4 carries in the esds box —
    /// see [`Mp4AudioInfo::audio_specific_config`].
    ///
    /// [`Mp4AudioInfo::audio_specific_config`]: crate::elements::demux::Mp4AudioInfo::audio_specific_config
    pub fn from_asc(asc: &[u8]) -> Result<Self> {
        let mut params = AudioCodecParameters::new();
        params.codec = CODEC_ID_AAC;
        params.extra_data = Some(asc.into());
        Self::from_params(params)
    }

    /// Create a decoder for AAC in **ADTS** framing — MPEG-TS, HLS, RTSP.
    ///
    /// There is nothing to configure it from: an ADTS stream states its
    /// object type, sampling frequency and channel configuration in every
    /// frame's header and nowhere else. So the decoder is built on the first
    /// frame, and **rebuilt whenever those three fields change** — an ad
    /// break spliced into a live stream can switch 44.1 ↔ 48 kHz or stereo ↔
    /// mono between two frames, and the frame after the splice says so. The
    /// output format changes with it; [`AudioDecoderElement`] stamps each
    /// buffer from the samples it actually got, so a downstream
    /// `audioresample` and the sink see the change on the first frame after.
    ///
    /// Each input buffer is one ADTS frame, header included, which is what
    /// `TsDemuxElement` emits. Several frames in one buffer are decoded in
    /// order and returned together, provided they share a configuration.
    ///
    /// # What comes out of an HE-AAC stream
    ///
    /// ADTS has two bits of profile and cannot name SBR, so HE-AAC is
    /// signalled *implicitly*: the header says AAC-LC at half the output
    /// rate, and the SBR data rides inside the frame. This decoder is
    /// LC-only, so such a stream decodes its **core**: correct speed and
    /// pitch, at half the sampling rate, with no top octave. It does not
    /// error — there is nothing in the header to error on.
    ///
    /// AAC in LATM framing (MPEG-TS stream type `0x11`, DVB) is a different
    /// transport and is refused by name.
    ///
    /// [`AudioDecoderElement`]: crate::elements::codec::AudioDecoderElement
    pub fn adts() -> Self {
        Self {
            inner: None,
            adts: Some(None),
            sample_rate: 0,
            channels: 0,
            samples: Vec::new(),
            recycled: Vec::new(),
            packets_in: 0,
        }
    }

    /// (Re)build the symphonia decoder for an ADTS configuration.
    fn configure(&mut self, config: AdtsConfig) -> Result<()> {
        let built = Self::from_asc(&config.audio_specific_config()).map_err(|e| {
            Error::Config(format!(
                "AAC/ADTS stream declares object type {}, {} Hz, channel configuration {} — {e}",
                config.object_type,
                config.sample_rate(),
                config.channel_configuration
            ))
        })?;
        if let Some(Some(old)) = self.adts {
            tracing::info!(
                "aacdec: ADTS configuration changed mid-stream ({} Hz / {} ch → {} Hz / {} ch), \
                 decoder rebuilt",
                old.sample_rate(),
                self.channels,
                built.sample_rate,
                built.channels
            );
        }
        self.inner = built.inner;
        self.sample_rate = built.sample_rate;
        self.channels = built.channels;
        self.adts = Some(Some(config));
        Ok(())
    }

    fn from_params(params: AudioCodecParameters) -> Result<Self> {
        let inner = symphonia::default::get_codecs()
            .make_audio_decoder(&params, &AudioDecoderOptions::default())
            .map_err(|e| Error::Config(format!("AAC decoder init failed: {e}")))?;

        // The symphonia decoder amends its parameters with what the ASC
        // declared; that is the authoritative output format until the first
        // frame confirms it.
        let amended = inner.codec_params();
        let sample_rate = amended.sample_rate.unwrap_or(0);
        let channels = amended
            .channels
            .as_ref()
            .map(|c| c.count() as u32)
            .unwrap_or(0);
        if sample_rate == 0 || channels == 0 {
            return Err(Error::Config(
                "AAC decoder configuration declares no sample rate or channels".into(),
            ));
        }

        Ok(Self {
            inner: Some(inner),
            adts: None,
            sample_rate,
            channels,
            samples: Vec::new(),
            recycled: Vec::new(),
            packets_in: 0,
        })
    }

    /// Number of packets decoded so far.
    pub fn packets_in(&self) -> u64 {
        self.packets_in
    }
}

impl AacDecoder {
    /// Decode one raw access unit, appending its interleaved f32 samples to
    /// `data`. Returns the frame count.
    fn decode_access_unit(&mut self, access_unit: &[u8], data: &mut Vec<u8>) -> Result<usize> {
        let inner = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::Element("AAC decoder used before it was configured".into()))?;
        let packet_ref = PacketRef::new(0, Timestamp::ZERO, Duration::ZERO, access_unit);
        let decoded = inner
            .decode_ref(&packet_ref)
            .map_err(|e| Error::Element(format!("AAC decode error: {e}")))?;

        let spec = decoded.spec();
        self.sample_rate = spec.rate();
        self.channels = spec.channels().count() as u32;
        let frames = decoded.frames();

        decoded.copy_to_vec_interleaved(&mut self.samples);
        data.reserve(self.samples.len() * 4);
        for s in &self.samples {
            data.extend_from_slice(&s.to_le_bytes());
        }
        Ok(frames)
    }

    /// Decode every ADTS frame in `packet`, (re)configuring from the headers.
    fn decode_adts(&mut self, packet: &[u8], data: &mut Vec<u8>) -> Result<usize> {
        let mut frames = adts::frames(packet);
        let mut decoded = 0;
        let mut count = 0;
        for frame in frames.by_ref() {
            // ADTS lets one frame carry up to four raw data blocks behind one
            // header. Its payload is then several access units — with their
            // positions and CRCs in between, when the frame is protected —
            // and handing that to the decoder as one decodes the first block
            // and drops the rest, while everything that counted samples from
            // the header counted all of them. No encoder in circulation
            // writes more than one; say so rather than play a quarter of it.
            if frame.header.blocks > 1 {
                return Err(Error::Element(format!(
                    "ADTS frame with {} raw data blocks — only one block per frame is supported",
                    frame.header.blocks
                )));
            }
            let current = self.adts.flatten();
            if current != Some(frame.header.config) {
                // One buffer has one format. A configuration change *inside*
                // a buffer would return samples at two rates as one run.
                if count > 0 {
                    return Err(Error::Element(
                        "AAC/ADTS configuration changes inside one buffer — \
                         feed one frame per buffer"
                            .into(),
                    ));
                }
                self.configure(frame.header.config)?;
            }
            decoded += self.decode_access_unit(frame.payload(), data)?;
            count += 1;
        }

        if count == 0 {
            return Err(Error::Element(if adts::is_loas(packet) {
                "AAC in LATM/LOAS framing (MPEG-TS stream type 0x11) is not supported — \
                 this decoder takes ADTS"
                    .into()
            } else if adts::AdtsHeader::parse(packet).is_some() {
                format!("truncated ADTS frame ({} bytes)", packet.len())
            } else {
                "not an ADTS frame: no syncword at the start of the buffer".into()
            }));
        }
        if !frames.remainder().is_empty() {
            tracing::debug!(
                "aacdec: {} trailing byte(s) after the last whole ADTS frame ignored",
                frames.remainder().len()
            );
        }
        Ok(decoded)
    }
}

impl AudioDecoder for AacDecoder {
    fn codec(&self) -> crate::format::AudioCodec {
        crate::format::AudioCodec::Aac
    }

    fn decode(&mut self, packet: &[u8]) -> Result<AudioSamples> {
        // Pack into the recycled Vec with an exact reserve — the flat_map
        // collect this replaces grew by repeated realloc (#143).
        let mut data = std::mem::take(&mut self.recycled);
        data.clear();

        let decoded = if self.adts.is_some() {
            self.decode_adts(packet, &mut data)
        } else {
            self.decode_access_unit(packet, &mut data)
        };
        let frames = match decoded {
            Ok(frames) => frames,
            Err(e) => {
                // Keep the allocation for the next packet.
                self.recycled = data;
                return Err(e);
            }
        };

        self.packets_in += 1;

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
        // AAC has no decoder delay symphonia surfaces at end of stream, so
        // an EOS drain has nothing to give. The seek-time reset moved to
        // `reset`, which the element calls on every FlushStart — this used
        // to do both, and the wrapper's one-shot `flushed` latch meant only
        // the *first* seek of a run ever reset anything.
        Ok(None)
    }

    fn reset(&mut self) {
        if let Some(inner) = &mut self.inner {
            inner.reset();
        }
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

    // AudioSpecificConfig for AAC-LC, 48 kHz, stereo — what Mp4Demux
    // synthesizes for the common case.
    const ASC_LC_48K_STEREO: [u8; 2] = [0x11, 0x90];
    // Same, mono.
    const ASC_LC_48K_MONO: [u8; 2] = [0x11, 0x88];
    // A hand-built silent AAC-LC frame for the mono configuration: an SCE
    // whose fields are all zero (ONLY_LONG window, max_sfb 0, no tools) is
    // 29 zero bits, then the END element (0b111) pads the fourth byte.
    const SILENT_MONO_FRAME: [u8; 4] = [0x00, 0x00, 0x00, 0x07];

    #[test]
    fn initializes_from_an_asc() {
        let dec = AacDecoder::from_asc(&ASC_LC_48K_STEREO).unwrap();
        assert_eq!(dec.output_sample_rate(), 48000);
        assert_eq!(dec.output_channels(), 2);
        assert_eq!(dec.output_format(), SampleFormat::F32Le);
    }

    #[test]
    fn rejects_configurations_symphonia_cannot_decode() {
        // HE-AAC v1 (SBR object type 5, 24 kHz core): too complex for
        // symphonia's LC-only decoder — must error at construction, not
        // produce garbage per packet.
        let he_aac = [0x2B, 0x11];
        assert!(AacDecoder::from_asc(&he_aac).is_err());

        // Truncated/empty ASC.
        assert!(AacDecoder::from_asc(&[0x11]).is_err());
        assert!(AacDecoder::from_asc(&[]).is_err());
    }

    #[test]
    fn decodes_a_frame_and_reports_the_stream_format() {
        let mut dec = AacDecoder::from_asc(&ASC_LC_48K_MONO).unwrap();
        let out = dec.decode(&SILENT_MONO_FRAME).unwrap();
        assert_eq!(out.sample_rate, 48000);
        assert_eq!(out.channels, 1);
        assert_eq!(out.format, SampleFormat::F32Le);
        assert_eq!(out.samples_per_channel, 1024, "one AAC-LC frame");
        assert_eq!(
            out.data.len(),
            out.samples_per_channel * out.channels as usize * 4,
            "interleaved f32 bytes"
        );
        assert!(out.data.iter().all(|b| *b == 0), "silence decodes to zeros");
        assert_eq!(dec.packets_in(), 1);
    }

    fn mono(frequency_index: u8) -> AdtsConfig {
        AdtsConfig {
            object_type: 2,
            frequency_index,
            channel_configuration: 1,
        }
    }

    /// The silent mono frame behind an ADTS header for `config`.
    fn adts_frame(config: AdtsConfig) -> Vec<u8> {
        let mut frame = config.header(SILENT_MONO_FRAME.len()).unwrap().to_vec();
        frame.extend_from_slice(&SILENT_MONO_FRAME);
        frame
    }

    /// An ADTS decoder has nothing to be built from until a frame arrives —
    /// and then everything it needs is in the header.
    #[test]
    fn adts_configures_itself_from_the_first_header() {
        let mut dec = AacDecoder::adts();
        assert_eq!(dec.output_sample_rate(), 0, "nothing known yet");

        let out = dec.decode(&adts_frame(mono(3))).unwrap();
        assert_eq!(out.sample_rate, 48_000);
        assert_eq!(out.channels, 1);
        assert_eq!(out.samples_per_channel, 1024);
        assert!(out.data.iter().all(|b| *b == 0), "silence decodes to zeros");
        assert_eq!(dec.output_sample_rate(), 48_000);
    }

    /// An ad break switches 48 kHz to 44.1 kHz between two frames. The frame
    /// after the splice says so, and the output follows it.
    #[test]
    fn adts_rebuilds_when_the_configuration_changes() {
        let mut dec = AacDecoder::adts();
        for (frequency_index, rate) in [(3u8, 48_000u32), (3, 48_000), (4, 44_100), (4, 44_100)] {
            let out = dec.decode(&adts_frame(mono(frequency_index))).unwrap();
            assert_eq!(out.sample_rate, rate);
            assert_eq!(out.samples_per_channel, 1024);
        }
        // And back.
        assert_eq!(
            dec.decode(&adts_frame(mono(3))).unwrap().sample_rate,
            48_000
        );
        assert_eq!(dec.packets_in(), 5);
    }

    /// One frame per buffer is the contract, but a buffer holding a whole
    /// PES — several frames back to back — decodes too.
    #[test]
    fn adts_decodes_every_frame_in_a_buffer() {
        let mut dec = AacDecoder::adts();
        let mut run = Vec::new();
        for _ in 0..3 {
            run.extend(adts_frame(mono(3)));
        }
        let out = dec.decode(&run).unwrap();
        assert_eq!(out.samples_per_channel, 3 * 1024);
        assert_eq!(out.data.len(), 3 * 1024 * 4);

        // …unless the configuration changes inside it: one buffer, one format.
        let mut mixed = adts_frame(mono(3));
        mixed.extend(adts_frame(mono(4)));
        assert!(dec.decode(&mixed).is_err());
    }

    #[test]
    fn adts_refuses_what_is_not_adts_and_says_what_it_is() {
        let mut dec = AacDecoder::adts();

        // LATM/LOAS, by name: stream type 0x11, a different transport.
        let latm = dec
            .decode(&[0x56, 0xE0, 0x10, 0x00, 0x00])
            .unwrap_err()
            .to_string();
        assert!(latm.contains("LATM"), "{latm}");

        // A raw access unit — what `from_asc` takes — has no header.
        let raw = dec.decode(&SILENT_MONO_FRAME).unwrap_err().to_string();
        assert!(raw.contains("ADTS"), "{raw}");

        // A header whose frame is not all there.
        let whole = adts_frame(mono(3));
        let cut = dec
            .decode(&whole[..whole.len() - 1])
            .unwrap_err()
            .to_string();
        assert!(cut.contains("truncated"), "{cut}");

        // None of that was terminal.
        assert_eq!(dec.decode(&whole).unwrap().samples_per_channel, 1024);
    }

    /// A configuration the LC-only decoder cannot take is an error that says
    /// what the stream declared, not a decode error on some later packet.
    #[test]
    fn adts_names_a_configuration_it_cannot_decode() {
        let mut dec = AacDecoder::adts();
        let five_point_one = AdtsConfig {
            object_type: 2,
            frequency_index: 3,
            channel_configuration: 6,
        };
        let err = dec
            .decode(&adts_frame(five_point_one))
            .unwrap_err()
            .to_string();
        assert!(err.contains("channel configuration 6"), "{err}");
    }

    #[test]
    fn a_failed_packet_does_not_kill_the_decoder() {
        let mut dec = AacDecoder::from_asc(&ASC_LC_48K_MONO).unwrap();
        // Junk may or may not trip the parser (0xFF... reads as an immediate
        // END element and "decodes"); either way the decoder must keep
        // working for the next valid packet — per-packet errors are the
        // executor's shed path, not a terminal state.
        let _ = dec.decode(&[0xFFu8; 16]);
        let _ = dec.decode(&[0x55u8; 7]);
        let out = dec.decode(&SILENT_MONO_FRAME).unwrap();
        assert_eq!(out.samples_per_channel, 1024);
    }
}
