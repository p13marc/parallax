//! Audio format conversion element.
//!
//! Converts between audio sample formats (e.g., S16 -> F32).

use crate::buffer::{Buffer, MemoryHandle};
use crate::converters::{AudioConvert, SampleFormat};
use crate::element::{Output, Transform};
use crate::error::Result;
use crate::format::{AudioFormat, Caps, MediaFormat};
use crate::memory::{OutputArena, OutputBudget, defaults};

/// Audio format conversion element.
///
/// This element converts audio samples between different formats. It's commonly
/// used to convert integer samples to float for processing, or vice versa.
///
/// The input's sample format and channel count are read from each buffer's
/// `Metadata.format` (`AudioRaw`); the constructor's are used only for a
/// buffer that states none. The output says what it is: `AudioRaw` with the
/// output sample format (#568).
///
/// # Example
///
/// ```rust,ignore
/// // Convert S16 stereo to F32
/// let element = AudioConvertElement::new()
///     .with_input_format(SampleFormat::S16Le)
///     .with_output_format(SampleFormat::F32Le)
///     .with_channels(2);
/// ```
pub struct AudioConvertElement {
    /// Input sample format (required)
    input_format: SampleFormat,
    /// Output sample format
    output_format: SampleFormat,
    /// Number of channels
    channels: u32,
    /// Cached converter, and the (input, channels) it was built for: rebuilt
    /// when a buffer states another.
    converter: Option<(AudioConvert, SampleFormat, u32)>,
    /// Output buffer for conversion
    output_buffer: Vec<u8>,
    /// Element name
    name: String,
    /// Arena for output buffers
    output: OutputArena,
}

impl AudioConvertElement {
    /// Create a new audio convert element.
    ///
    /// Defaults to S16LE input, F32LE output, stereo.
    pub fn new() -> Self {
        Self {
            input_format: SampleFormat::S16Le,
            output_format: SampleFormat::F32Le,
            channels: 2,
            converter: None,
            output_buffer: Vec::new(),
            name: "audioconvert".to_string(),
            output: OutputArena::new(defaults::TRANSFORM_SLOT_COUNT)
                .with_min_slot_size(defaults::AUDIO_SLOT_SIZE)
                .grow_to_fit(),
        }
    }

    /// Set the input sample format.
    pub fn with_input_format(mut self, format: SampleFormat) -> Self {
        self.input_format = format;
        self
    }

    /// Set the output sample format.
    pub fn with_output_format(mut self, format: SampleFormat) -> Self {
        self.output_format = format;
        self
    }

    /// Set the number of channels.
    pub fn with_channels(mut self, channels: u32) -> Self {
        self.channels = channels;
        self
    }

    /// The converter for this input, built (or rebuilt) when the input is
    /// not the one the cached converter was built for.
    fn ensure_converter(&mut self, input: SampleFormat, channels: u32) -> Result<()> {
        let current = matches!(&self.converter, Some((_, i, c)) if (*i, *c) == (input, channels));
        if !current {
            let converter = AudioConvert::new(input, self.output_format, channels)?;
            tracing::info!(
                "AudioConvert: {:?} -> {:?} ({} channels)",
                input,
                self.output_format,
                channels
            );
            self.converter = Some((converter, input, channels));
        }
        Ok(())
    }
}

impl Default for AudioConvertElement {
    fn default() -> Self {
        Self::new()
    }
}

impl Transform for AudioConvertElement {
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
        let channels = declared.map_or(self.channels, |a| u32::from(a.channels));
        let output_format = self.output_format;
        self.ensure_converter(input, channels)?;
        let (converter, _, _) = self.converter.as_ref().expect("just built");

        // Calculate output size and resize buffer
        let output_size = converter.output_size(input_data.len());
        self.output_buffer.resize(output_size, 0);

        // Convert
        let written = converter.convert(input_data, &mut self.output_buffer)?;

        // Create output buffer
        let mut slot = self.output.acquire(written, &self.name)?;

        // Copy converted data
        slot.data_mut()[..written].copy_from_slice(&self.output_buffer[..written]);

        let handle = MemoryHandle::with_len(slot, written);
        // The output's own format, not the input's: a sink that trusts the
        // buffer played an F32 → S16 conversion as F32 (#568).
        let mut metadata = buffer.metadata().clone();
        if let Some(audio) = declared {
            metadata.format = Some(MediaFormat::AudioRaw(AudioFormat::new(
                audio.sample_rate,
                audio.channels,
                output_format,
            )));
        }
        let output = Buffer::new(handle, metadata);

        Ok(Output::single(output))
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn input_media_caps(&self) -> crate::format::ElementMediaCaps {
        Caps::audio_raw_any().into()
    }

    fn output_media_caps(&self) -> crate::format::ElementMediaCaps {
        Caps::audio_raw_any().into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::SharedArena;
    use crate::metadata::Metadata;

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
