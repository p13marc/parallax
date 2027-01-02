//! Audio format conversion element.
//!
//! Converts between audio sample formats (e.g., S16 -> F32), and between
//! mono and stereo.

use crate::buffer::{Buffer, MemoryHandle};
use crate::converters::{AudioChannelMix, AudioConvert, ChannelLayout, SampleFormat};
use crate::element::{Output, Transform};
use crate::error::{Error, Result};
use crate::format::{
    AudioFormat, AudioFormatCaps, CapsValue, ElementMediaCaps, FormatMemoryCap, MediaFormat,
    MemoryCaps,
};
use crate::memory::{OutputArena, OutputBudget, defaults};

/// Audio format conversion element.
///
/// This element converts audio samples between different formats. It's commonly
/// used to convert integer samples to float for processing, or vice versa.
/// It changes what it is told to and nothing else: with no output sample
/// format ([`with_output_format`](Self::with_output_format)) the samples stay
/// as they came (#810), which is how negotiation builds it for a channel
/// conflict between ends that leave the sample format open (#741).
/// Told an output channel count ([`with_output_channels`](Self::with_output_channels)),
/// it also mixes mono into stereo (each sample on both channels) and stereo
/// into mono (the average of the two); a count it cannot mix, such as 5.1
/// into stereo, is an error at the first buffer, naming `audiodownmix`.
///
/// The input's sample format and channel count are read from each buffer's
/// `Metadata.format` (`AudioRaw`); the constructor's are used only for a
/// buffer that states none. The output says what it is: `AudioRaw` with the
/// output sample format (#568) and channel count (#653). The input's channel
/// count has no default: a buffer that states none, in an element told an
/// output count and no input one ([`with_channels`](Self::with_channels)), is
/// an error rather than mixed on a guess (#812).
///
/// Its caps say the same (#654): it takes any rate, channel count and sample
/// format, and gives the output sample format and channel count, each when
/// one is set (any otherwise: the input's passes through), and any rate.
///
/// # Example
///
/// ```rust,ignore
/// // Convert S16 mono to F32 stereo
/// let element = AudioConvertElement::new()
///     .with_input_format(SampleFormat::S16Le)
///     .with_output_format(SampleFormat::F32Le)
///     .with_channels(1)
///     .with_output_channels(2);
/// ```
pub struct AudioConvertElement {
    /// Input sample format, for a buffer that states none
    input_format: SampleFormat,
    /// Output sample format; `None` keeps the input's
    output_format: Option<SampleFormat>,
    /// Input channel count, for a buffer that states none; `None` leaves it
    /// unknown, which only a mix needs
    channels: Option<u16>,
    /// Output channel count; `None` keeps the input's
    output_channels: Option<u16>,
    /// Cached conversion, rebuilt when a buffer states another input.
    stage: Option<Stage>,
    /// Scratch for the sample-format conversion when channels are mixed after it
    output_buffer: Vec<u8>,
    /// Element name
    name: String,
    /// Arena for output buffers
    output: OutputArena,
}

/// The conversion from one input sample format and channel count (`None` when
/// neither the buffer nor the element says it).
struct Stage {
    input: SampleFormat,
    channels: Option<u16>,
    convert: AudioConvert,
    /// The channel mix after it, in the output sample format, when the
    /// channel count changes.
    mix: Option<AudioChannelMix>,
}

impl AudioConvertElement {
    /// Create a new audio convert element.
    ///
    /// Told nothing more, it changes nothing: the output has the input's
    /// sample format and channel count. A buffer that states no sample format
    /// is read as S16LE.
    pub fn new() -> Self {
        Self {
            input_format: SampleFormat::S16Le,
            output_format: None,
            channels: None,
            output_channels: None,
            stage: None,
            output_buffer: Vec::new(),
            name: "audioconvert".to_string(),
            output: OutputArena::new(defaults::TRANSFORM_SLOT_COUNT)
                .with_min_slot_size(defaults::AUDIO_SLOT_SIZE)
                .grow_to_fit(),
        }
    }

    /// Set the input sample format, used for a buffer that states none.
    pub fn with_input_format(mut self, format: SampleFormat) -> Self {
        self.input_format = format;
        self
    }

    /// Set the output sample format. Unset, the output keeps the input's.
    pub fn with_output_format(mut self, format: SampleFormat) -> Self {
        self.output_format = Some(format);
        self
    }

    /// Set the input channel count, used for a buffer that states none.
    pub fn with_channels(mut self, channels: u16) -> Self {
        self.channels = Some(channels);
        self
    }

    /// Set the output channel count: mono and stereo are mixed into each
    /// other. Unset, the output keeps the input's count.
    pub fn with_output_channels(mut self, channels: u16) -> Self {
        self.output_channels = Some(channels);
        self
    }

    /// The conversion for this input, built (or rebuilt) when the input is
    /// not the one the cached conversion was built for.
    fn ensure_stage(&mut self, input: SampleFormat, channels: Option<u16>) -> Result<()> {
        let current = matches!(&self.stage, Some(s) if (s.input, s.channels) == (input, channels));
        if current {
            return Ok(());
        }
        // The sample converter is told no channel count (#740), so a count
        // with no samples in it is refused here.
        if channels == Some(0) {
            return Err(Error::Config(format!(
                "{}: a stream of 0 channels",
                self.name
            )));
        }
        let output_format = self.output_format.unwrap_or(input);
        let output_channels = self.output_channels.or(channels);
        let convert = AudioConvert::new(input, output_format);
        let mix = if output_channels == channels {
            None
        } else {
            let (Some(channels), Some(output_channels)) = (channels, output_channels) else {
                return Err(Error::Element(format!(
                    "{}: a buffer that states no format, and no channel count to mix it from: \
                     the source has to state one in Metadata.format (or give the element one, \
                     `channels`)",
                    self.name
                )));
            };
            let layout = |count: u16| match count {
                1 => Some(ChannelLayout::Mono),
                2 => Some(ChannelLayout::Stereo),
                _ => None,
            };
            let (Some(from), Some(to)) = (layout(channels), layout(output_channels)) else {
                return Err(Error::Config(format!(
                    "{}: cannot mix {channels} channels into {output_channels}: it mixes \
                     mono and stereo only (audiodownmix folds 5.1 and 7.1 into stereo)",
                    self.name
                )));
            };
            Some(AudioChannelMix::new(from, to, output_format))
        };
        tracing::info!(
            "AudioConvert: {:?} -> {:?} ({:?} -> {:?} channels)",
            input,
            output_format,
            channels,
            output_channels
        );
        self.stage = Some(Stage {
            input,
            channels,
            convert,
            mix,
        });
        Ok(())
    }
}

impl Default for AudioConvertElement {
    fn default() -> Self {
        Self::new()
    }
}

impl Transform for AudioConvertElement {
    // A buffer already in the output format is forwarded (#810). What the
    // buffers are is known only at run time: the input format and count set
    // here are for those that state none.
    fn passthrough(&self) -> bool {
        true
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        let input_data = buffer.as_bytes();

        tracing::debug!(
            "AudioConvert: received buffer with {} bytes",
            input_data.len()
        );

        // What the buffer says it is wins over what the element was told.
        let declared = match buffer.metadata().format {
            Some(MediaFormat::AudioRaw(audio)) => Some(audio),
            _ => None,
        };
        let input = declared.map_or(self.input_format, |a| a.sample_format);
        let channels = declared.map(|a| a.channels).or(self.channels);
        let output_format = self.output_format.unwrap_or(input);
        self.ensure_stage(input, channels)?;
        let stage = self.stage.as_ref().expect("just built");
        if input == output_format && stage.mix.is_none() {
            return Ok(Output::single(buffer));
        }

        // The sample format first, then the channels: an upmix copies
        // samples already converted, and a downmix averages them in the
        // output format.
        let converted_len = stage.convert.output_size(input_data.len());
        let (slot, written) = match &stage.mix {
            None => {
                let mut slot = self.output.acquire(converted_len, &self.name)?;
                let written = stage
                    .convert
                    .convert(input_data, &mut slot.data_mut()[..converted_len])?;
                (slot, written)
            }
            Some(mix) => {
                self.output_buffer.resize(converted_len, 0);
                let converted = stage.convert.convert(input_data, &mut self.output_buffer)?;
                let converted = &self.output_buffer[..converted];
                let mixed_len = mix.output_size(converted.len());
                let mut slot = self.output.acquire(mixed_len, &self.name)?;
                let written = mix.mix(converted, &mut slot.data_mut()[..mixed_len])?;
                (slot, written)
            }
        };

        let handle = MemoryHandle::with_len(slot, written);
        // The output's own format, not the input's: a sink that trusts the
        // buffer played an F32 → S16 conversion as F32 (#568).
        let mut metadata = buffer.metadata().clone();
        if let Some(audio) = declared {
            metadata.format = Some(MediaFormat::AudioRaw(AudioFormat::new(
                audio.sample_rate,
                self.output_channels.unwrap_or(audio.channels),
                output_format,
            )));
        }
        let output = Buffer::new(handle, metadata);

        Ok(Output::single(output))
    }

    fn name(&self) -> &str {
        &self.name
    }

    /// Any rate, channel count and sample format: every one is read.
    fn input_media_caps(&self) -> ElementMediaCaps {
        ElementMediaCaps::single(FormatMemoryCap::new(
            AudioFormatCaps::any().into(),
            MemoryCaps::cpu_only(),
        ))
    }

    /// The output sample format and channel count, each when one is set,
    /// and any otherwise: what passes through from the input, the rate
    /// always, a per-link declaration can only say as any (as
    /// `videoconvert` says its geometry).
    fn output_media_caps(&self) -> ElementMediaCaps {
        let caps = AudioFormatCaps {
            sample_rate: CapsValue::Any,
            channels: self
                .output_channels
                .map_or(CapsValue::Any, CapsValue::Fixed),
            sample_format: self.output_format.map_or(CapsValue::Any, CapsValue::Fixed),
        };
        ElementMediaCaps::single(FormatMemoryCap::new(caps.into(), MemoryCaps::cpu_only()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::SharedArena;
    use crate::metadata::Metadata;

    /// A buffer holding `bytes`, stating `format` when given one.
    fn audio_buffer(bytes: &[u8], format: Option<AudioFormat>) -> Buffer {
        let arena = SharedArena::new(bytes.len(), 1).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..bytes.len()].copy_from_slice(bytes);
        let mut metadata = Metadata::from_sequence(0);
        metadata.format = format.map(MediaFormat::AudioRaw);
        Buffer::new(MemoryHandle::with_len(slot, bytes.len()), metadata)
    }

    /// The sample format and the channel count change in one element (#653):
    /// S16 mono in, F32 stereo out, each sample on both channels, and the
    /// output says so.
    #[test]
    fn mono_s16_becomes_stereo_f32() {
        let mut element = AudioConvertElement::new()
            .with_output_format(SampleFormat::F32Le)
            .with_output_channels(2);
        let bytes: Vec<u8> = [16384i16, -32768, 0]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let buffer = audio_buffer(
            &bytes,
            Some(AudioFormat::new(48_000, 1, SampleFormat::S16Le)),
        );

        let out = element.transform(buffer).unwrap().into_single().unwrap();
        assert_eq!(
            out.metadata().format,
            Some(MediaFormat::AudioRaw(AudioFormat::new(
                48_000,
                2,
                SampleFormat::F32Le
            )))
        );
        let got: Vec<f32> = out
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(got, [0.5, 0.5, -1.0, -1.0, 0.0, 0.0]);
    }

    /// Stereo into mono is the average of the two channels.
    #[test]
    fn stereo_becomes_mono() {
        let mut element = AudioConvertElement::new()
            .with_output_format(SampleFormat::S16Le)
            .with_output_channels(1);
        let bytes: Vec<u8> = [1000i16, 3000, -200, 200]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let buffer = audio_buffer(
            &bytes,
            Some(AudioFormat::new(44_100, 2, SampleFormat::S16Le)),
        );

        let out = element.transform(buffer).unwrap().into_single().unwrap();
        let got: Vec<i16> = out
            .as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes(*b))
            .collect();
        assert_eq!(got, [2000, 0]);
        assert_eq!(
            out.metadata().format,
            Some(MediaFormat::AudioRaw(AudioFormat::new(
                44_100,
                1,
                SampleFormat::S16Le
            )))
        );
    }

    /// A count it cannot mix is an error naming the element that can, never
    /// the input's bytes passed through under the output's channel count.
    #[test]
    fn surround_into_stereo_is_an_error() {
        let mut element = AudioConvertElement::new()
            .with_output_format(SampleFormat::S16Le)
            .with_output_channels(2);
        let buffer = audio_buffer(
            &[0u8; 24],
            Some(AudioFormat::new(48_000, 6, SampleFormat::S16Le)),
        );

        let error = element.transform(buffer).unwrap_err().to_string();
        assert!(error.contains("audiodownmix"), "{error}");
    }

    /// The caps say what the element takes and gives: any input, and the
    /// output's sample format and channel count, each only when one is set
    /// (#654, #741). They were `AudioFormat::default()` on both pads, which
    /// is Fixed(0 Hz, 0 channels, S16) whatever the output format.
    #[test]
    fn the_caps_state_the_output_format() {
        let any = AudioFormatCaps::any();
        let caps = |element: &AudioConvertElement| {
            let format = |caps: ElementMediaCaps| match &caps.capabilities()[0].format {
                crate::format::FormatCaps::AudioRaw(audio) => audio.clone(),
                other => panic!("not audio: {other:?}"),
            };
            (
                format(element.input_media_caps()),
                format(element.output_media_caps()),
            )
        };

        let element = AudioConvertElement::new().with_output_format(SampleFormat::S16Le);
        let (input, output) = caps(&element);
        assert_eq!(input, any);
        assert_eq!(output, any.clone().with_format(SampleFormat::S16Le));

        let element = element.with_output_channels(2);
        let (_, output) = caps(&element);
        assert_eq!(
            output,
            any.clone()
                .with_format(SampleFormat::S16Le)
                .with_channels(2)
        );

        // Told no output sample format it keeps the input's, and can say no
        // more of it than any (#741, #810).
        let element = AudioConvertElement::new();
        let (_, output) = caps(&element);
        assert_eq!(output, any);
        let element = element.with_output_channels(2);
        let (_, output) = caps(&element);
        assert_eq!(output, any.with_channels(2));
    }

    /// Told no output sample format, it keeps the input's (#810), and only
    /// mixes, in whatever format each buffer states (#741): S16 mono comes
    /// out S16 stereo, and F32 stereo comes out F32 mono. It converted to F32
    /// unless told to keep the format.
    #[test]
    fn told_nothing_it_keeps_the_sample_format() {
        let mut element = AudioConvertElement::new().with_output_channels(2);
        let bytes: Vec<u8> = [16384i16, -32768]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let buffer = audio_buffer(
            &bytes,
            Some(AudioFormat::new(48_000, 1, SampleFormat::S16Le)),
        );
        let out = element.transform(buffer).unwrap().into_single().unwrap();
        assert_eq!(
            out.metadata().format,
            Some(MediaFormat::AudioRaw(AudioFormat::new(
                48_000,
                2,
                SampleFormat::S16Le
            )))
        );
        let got: Vec<i16> = out
            .as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes(*b))
            .collect();
        assert_eq!(got, [16384, 16384, -32768, -32768]);

        let mut element = AudioConvertElement::new().with_output_channels(1);
        let bytes: Vec<u8> = [0.25f32, 0.75, -1.0, 0.0]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let buffer = audio_buffer(
            &bytes,
            Some(AudioFormat::new(44_100, 2, SampleFormat::F32Le)),
        );
        let out = element.transform(buffer).unwrap().into_single().unwrap();
        assert_eq!(
            out.metadata().format,
            Some(MediaFormat::AudioRaw(AudioFormat::new(
                44_100,
                1,
                SampleFormat::F32Le
            )))
        );
        let got: Vec<f32> = out
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(got, [0.5, -0.5]);
    }

    /// A buffer that is already what the element gives out is forwarded, not
    /// copied, whether it states its format or not.
    #[test]
    fn a_buffer_with_nothing_to_change_is_forwarded() {
        let mut element = AudioConvertElement::new().with_output_format(SampleFormat::S16Le);
        assert!(element.passthrough());
        for format in [Some(AudioFormat::new(48_000, 6, SampleFormat::S16Le)), None] {
            let buffer = audio_buffer(&[7u8; 24], format);
            let bytes = buffer.as_bytes().as_ptr();
            let out = element.transform(buffer).unwrap().into_single().unwrap();
            assert_eq!(out.as_bytes().as_ptr(), bytes, "{format:?}");
            assert_eq!(out.metadata().format, format.map(MediaFormat::AudioRaw));
        }
    }

    /// A buffer that states no channel count, in an element told none, is not
    /// mixed (#812): it was taken for stereo, so mono bytes went to a stereo
    /// output as they were. Its samples are still converted when there is no
    /// mix to make.
    #[test]
    fn a_buffer_of_unknown_channels_is_not_mixed() {
        let mut element = AudioConvertElement::new().with_output_channels(2);
        let error = element
            .transform(audio_buffer(&[0u8; 8], None))
            .unwrap_err()
            .to_string();
        assert!(error.contains("Metadata.format"), "{error}");

        let mut element = AudioConvertElement::new().with_output_format(SampleFormat::F32Le);
        let out = element.transform(audio_buffer(&[0u8; 8], None)).unwrap();
        assert_eq!(out.into_single().unwrap().len(), 16, "four F32 samples");
    }

    /// A buffer stating 0 channels is refused, not passed through. The
    /// refusal was the sample converter's, which took a channel count only
    /// to check it was not zero, and takes none since #740.
    #[test]
    fn a_stream_of_zero_channels_is_an_error() {
        let mut element = AudioConvertElement::new();
        let buffer = audio_buffer(
            &[0u8; 4],
            Some(AudioFormat::new(48_000, 0, SampleFormat::S16Le)),
        );

        let error = element.transform(buffer).unwrap_err().to_string();
        assert!(error.contains("0 channels"), "{error}");
    }

    /// The input is what the buffer says, and the output says what it is
    /// (#568). The element read the format it was built with and passed the
    /// input's `Metadata.format` on, so a sink that trusts the buffer played
    /// an F32 → S16 conversion as F32.
    #[test]
    fn the_output_states_its_own_format() {
        // Told nothing about the input: the default is S16, the buffer is F32.
        let mut element = AudioConvertElement::new().with_output_format(SampleFormat::S16Le);
        let samples = [0.5f32, -0.5, 1.0, -1.0];
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let arena = SharedArena::new(bytes.len(), 1).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..bytes.len()].copy_from_slice(&bytes);
        let mut metadata = Metadata::from_sequence(0);
        metadata.format = Some(MediaFormat::AudioRaw(AudioFormat::new(
            44_100,
            2,
            SampleFormat::F32Le,
        )));
        let buffer = Buffer::new(MemoryHandle::with_len(slot, bytes.len()), metadata);

        let out = element.transform(buffer).unwrap().into_single().unwrap();
        assert_eq!(
            out.metadata().format,
            Some(MediaFormat::AudioRaw(AudioFormat::new(
                44_100,
                2,
                SampleFormat::S16Le
            )))
        );
        let got: Vec<i16> = out
            .as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes(*b))
            .collect();
        assert_eq!(got, [16384, -16384, 32767, -32768], "read as F32");
    }

    #[test]
    fn test_s16_to_f32_conversion() {
        let mut element = AudioConvertElement::new()
            .with_input_format(SampleFormat::S16Le)
            .with_output_format(SampleFormat::F32Le)
            .with_channels(1);

        // Create test buffer with S16 samples: silence (0), max positive, max negative
        let samples: Vec<i16> = vec![0, 32767, -32768];
        let input_bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();

        let arena = SharedArena::new(input_bytes.len(), 4).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..input_bytes.len()].copy_from_slice(&input_bytes);
        let handle = MemoryHandle::with_len(slot, input_bytes.len());
        let buffer = Buffer::new(handle, Metadata::from_sequence(0));

        let result = element.transform(buffer).unwrap().into_single().unwrap();

        // Output should be 3 f32 samples = 12 bytes
        assert_eq!(result.len(), 12);

        // Parse output as f32
        let output_bytes = result.as_bytes();
        let f0 = f32::from_le_bytes([
            output_bytes[0],
            output_bytes[1],
            output_bytes[2],
            output_bytes[3],
        ]);
        let f1 = f32::from_le_bytes([
            output_bytes[4],
            output_bytes[5],
            output_bytes[6],
            output_bytes[7],
        ]);
        let f2 = f32::from_le_bytes([
            output_bytes[8],
            output_bytes[9],
            output_bytes[10],
            output_bytes[11],
        ]);

        // Check conversions (with small tolerance for floating point)
        assert!(
            (f0 - 0.0).abs() < 0.001,
            "Silence should be ~0.0, got {}",
            f0
        );
        assert!(
            (f1 - 1.0).abs() < 0.001,
            "Max positive should be ~1.0, got {}",
            f1
        );
        assert!(
            (f2 - (-1.0)).abs() < 0.001,
            "Max negative should be ~-1.0, got {}",
            f2
        );
    }
}
