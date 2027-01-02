//! Audio resampling element.
//!
//! Converts between different audio sample rates.

use crate::buffer::{Buffer, MemoryHandle};
use crate::converters::{AudioResample, ResampleQuality, SampleFormat};
use crate::element::{Output, Transform};
use crate::error::{Error, Result};
use crate::event::Event;
use crate::format::{
    AudioFormat, AudioFormatCaps, CapsValue, ElementMediaCaps, FormatMemoryCap, MediaFormat,
    MemoryCaps,
};
use crate::memory::{OutputArena, OutputBudget, defaults};

/// Audio resampling element.
///
/// This element converts audio between different sample rates. It's commonly
/// used to resample 48kHz audio to 44.1kHz for CD quality output.
///
/// The input's rate, channel count and sample format are read from each
/// buffer's `Metadata.format` (`AudioRaw`); the constructor's are used only
/// for a buffer that states none. The output says what it is: `AudioRaw` at
/// the output rate (#568), in the input's channel count and sample format.
/// The channel count has no default: a buffer that states none, in an element
/// told none ([`with_channels`](Self::with_channels)), is an error, because
/// resampling stereo as mono runs both channels through one filter (#812).
///
/// Its caps say the same (#654): it takes any rate, channel count and sample
/// format, and gives the output rate with any channel count and sample
/// format, the input's passing through. An element that only passes a
/// property on can say no more than that in a per-link declaration, as
/// `videoscale` does for the pixel format.
///
/// # Example
///
/// ```rust,ignore
/// // Resample 48kHz stereo to 44.1kHz
/// let element = AudioResampleElement::new()
///     .with_input_rate(48000)
///     .with_output_rate(44100)
///     .with_channels(2)
///     .with_format(SampleFormat::F32Le);
/// ```
pub struct AudioResampleElement {
    /// Input sample rate
    input_rate: u32,
    /// Output sample rate
    output_rate: u32,
    /// Input channel count, for a buffer that states none; `None` refuses it
    channels: Option<u16>,
    /// Input sample format, for a buffer that states none
    format: SampleFormat,
    /// Resampling quality
    quality: ResampleQuality,
    /// Cached resampler, and the input it was built for: rebuilt when a
    /// buffer states another.
    resampler: Option<(AudioResample, AudioFormat)>,
    /// Output buffer for resampling
    output_buffer: Vec<u8>,
    /// Element name
    name: String,
    /// Arena for output buffers
    output: OutputArena,
}

impl AudioResampleElement {
    /// Create a new audio resample element.
    ///
    /// Defaults to 48kHz -> 44.1kHz, F32LE, and no channel count: the
    /// buffers state it, or [`with_channels`](Self::with_channels) does.
    pub fn new() -> Self {
        Self {
            input_rate: 48000,
            output_rate: 44100,
            channels: None,
            format: SampleFormat::F32Le,
            quality: ResampleQuality::Medium,
            resampler: None,
            output_buffer: Vec::new(),
            name: "audioresample".to_string(),
            output: OutputArena::new(defaults::TRANSFORM_SLOT_COUNT)
                .with_min_slot_size(defaults::AUDIO_SLOT_SIZE)
                .grow_to_fit(),
        }
    }

    /// Set the input sample rate, used for a buffer that states none.
    pub fn with_input_rate(mut self, rate: u32) -> Self {
        self.input_rate = rate;
        self
    }

    /// Set the output sample rate.
    pub fn with_output_rate(mut self, rate: u32) -> Self {
        self.output_rate = rate;
        self
    }

    /// Set the input channel count, used for a buffer that states none.
    pub fn with_channels(mut self, channels: u16) -> Self {
        self.channels = Some(channels);
        self
    }

    /// Set the input sample format, used for a buffer that states none.
    pub fn with_format(mut self, format: SampleFormat) -> Self {
        self.format = format;
        self
    }

    /// Set the resampling quality.
    pub fn with_quality(mut self, quality: ResampleQuality) -> Self {
        self.quality = quality;
        self
    }

    /// The resampler for this input, built (or rebuilt) when the input is
    /// not the one the cached resampler was built for.
    fn ensure_resampler(&mut self, input: AudioFormat) -> Result<()> {
        let current = matches!(&self.resampler, Some((_, built)) if *built == input);
        // A stream that changes rate, channels or sample format mid-flight
        // gets a new resampler. The old one's few frames of history are
        // dropped, not flushed: they are the old format's, and the new
        // kernel starts from silence as at the start of a stream.
        if !current {
            let resampler = AudioResample::new(
                input.sample_rate,
                self.output_rate,
                u32::from(input.channels),
                input.sample_format,
            )?
            .with_quality(self.quality);
            tracing::info!(
                "AudioResample: {}Hz -> {}Hz ({} channels, {:?})",
                input.sample_rate,
                self.output_rate,
                input.channels,
                input.sample_format
            );
            self.resampler = Some((resampler, input));
        }
        Ok(())
    }
}

impl Default for AudioResampleElement {
    fn default() -> Self {
        Self::new()
    }
}

impl Transform for AudioResampleElement {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        let input_data = buffer.as_bytes();

        tracing::debug!(
            "AudioResample: received buffer with {} bytes",
            input_data.len()
        );

        // What the buffer says it is wins over what the element was told.
        let input = match buffer.metadata().format {
            Some(MediaFormat::AudioRaw(audio)) => audio,
            _ => {
                let channels = self.channels.ok_or_else(|| {
                    Error::Element(format!(
                        "{}: a buffer that states no format, and no channel count to read it \
                         with: the source has to state one in Metadata.format (or give the \
                         element one, `channels`)",
                        self.name
                    ))
                })?;
                AudioFormat::new(self.input_rate, channels, self.format)
            }
        };
        let output_format = AudioFormat::new(self.output_rate, input.channels, input.sample_format);
        self.ensure_resampler(input)?;
        let (resampler, _) = self.resampler.as_mut().expect("just built");

        // Calculate output size and resize buffer with some extra headroom
        // The output_size() is an approximation; we add padding for rounding
        let output_size = resampler.output_size(input_data.len());
        let padded_size = output_size + 64; // Extra headroom for rounding
        self.output_buffer.resize(padded_size, 0);

        // Resample
        let written = resampler.resample(input_data, &mut self.output_buffer)?;

        if written == 0 {
            return Ok(Output::none());
        }

        // Create output buffer
        let mut slot = self.output.acquire(written, &self.name)?;

        // Copy resampled data
        slot.data_mut()[..written].copy_from_slice(&self.output_buffer[..written]);

        let handle = MemoryHandle::with_len(slot, written);
        // The output's own rate, not the input's: a sink that trusts the
        // buffer played a 44.1 → 48 kHz resample at 44.1 (#568).
        let mut metadata = buffer.metadata().clone();
        metadata.format = Some(MediaFormat::AudioRaw(output_format));
        let output = Buffer::new(handle, metadata);

        Ok(Output::single(output))
    }

    /// What follows a seek is not continuous with what came before, so the
    /// resampler's history must not be carried into it. There is no `flush`
    /// beside this: at the end of the stream the resampler holds no output,
    /// only the few input samples its kernel was still waiting to see past.
    fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
        if matches!(event, Event::FlushStart)
            && let Some((resampler, _)) = self.resampler.as_mut()
        {
            resampler.reset();
        }
        Some(event)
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

    /// The output rate, in whatever channel count and sample format came in.
    fn output_media_caps(&self) -> ElementMediaCaps {
        let caps = AudioFormatCaps {
            sample_rate: CapsValue::Fixed(self.output_rate),
            channels: CapsValue::Any,
            sample_format: CapsValue::Any,
        };
        ElementMediaCaps::single(FormatMemoryCap::new(caps.into(), MemoryCaps::cpu_only()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::SharedArena;
    use crate::metadata::Metadata;

    /// The input rate is what the buffer says, and the output says the rate
    /// it is at (#568). The element resampled from the rate it was built
    /// with and passed the input's `Metadata.format` on, so a sink that
    /// trusts the buffer played a 44.1 → 48 kHz resample at 44.1.
    #[test]
    fn the_output_states_its_own_rate() {
        // Told nothing about the input: the default is 48 kHz, the buffer
        // is 24 kHz, and the output is asked for at 48.
        let mut element = AudioResampleElement::new().with_output_rate(48_000);
        let samples = vec![0.25f32; 2_400];
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let arena = SharedArena::new(bytes.len(), 1).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..bytes.len()].copy_from_slice(&bytes);
        let mut metadata = Metadata::from_sequence(0);
        metadata.format = Some(MediaFormat::AudioRaw(AudioFormat::new(
            24_000,
            1,
            SampleFormat::F32Le,
        )));
        let buffer = Buffer::new(MemoryHandle::with_len(slot, bytes.len()), metadata);

        let out = element.transform(buffer).unwrap().into_single().unwrap();
        assert_eq!(
            out.metadata().format,
            Some(MediaFormat::AudioRaw(AudioFormat::new(
                48_000,
                1,
                SampleFormat::F32Le
            )))
        );
        // Twice the rate, about twice the samples (the filter holds a few).
        let frames = out.len() / 4;
        assert!(
            (4_700..=4_800).contains(&frames),
            "{frames} frames from 2400 at 24 kHz"
        );
    }

    /// The caps say what the element takes and gives (#654): any input, and
    /// the output rate with the channels and sample format left to the
    /// input. They pinned the constructor's rate, channels and format on the
    /// input and its F32 default on the output, whatever the buffer was.
    #[test]
    fn the_caps_state_the_output_rate() {
        let element = AudioResampleElement::new()
            .with_input_rate(48_000)
            .with_output_rate(44_100)
            .with_channels(u16::MAX)
            .with_format(SampleFormat::S16Le);
        let format = |caps: ElementMediaCaps| match &caps.capabilities()[0].format {
            crate::format::FormatCaps::AudioRaw(audio) => audio.clone(),
            other => panic!("not audio: {other:?}"),
        };
        assert_eq!(format(element.input_media_caps()), AudioFormatCaps::any());
        assert_eq!(
            format(element.output_media_caps()),
            AudioFormatCaps::any().with_rate(44_100)
        );
    }

    /// A buffer that states no format, in an element told no channel count,
    /// is refused (#812). It was resampled as stereo, whatever it was.
    #[test]
    fn a_buffer_of_unknown_channels_is_refused() {
        let unstamped = || {
            let arena = SharedArena::new(1_920, 1).unwrap();
            let slot = arena.acquire().unwrap();
            Buffer::new(
                MemoryHandle::with_len(slot, 1_920),
                Metadata::from_sequence(0),
            )
        };

        let mut element = AudioResampleElement::new();
        let error = element.transform(unstamped()).unwrap_err().to_string();
        assert!(error.contains("Metadata.format"), "{error}");

        let mut element = AudioResampleElement::new().with_channels(1);
        let out = element.transform(unstamped()).unwrap().into_single();
        assert!(out.is_some(), "told a count, it reads the buffer with it");
    }

    /// After a seek the resampler starts from silence, as at the start of a
    /// stream: its history is of samples from before the seek (#832).
    #[test]
    fn a_seek_forgets_the_resamplers_history() {
        let arena = SharedArena::new(4_096, 8).unwrap();
        let level = |value: f32| {
            let bytes: Vec<u8> = [value; 480].iter().flat_map(|s| s.to_le_bytes()).collect();
            let mut slot = arena.acquire().unwrap();
            slot.data_mut()[..bytes.len()].copy_from_slice(&bytes);
            let mut metadata = Metadata::from_sequence(0);
            metadata.format = Some(MediaFormat::AudioRaw(AudioFormat::new(
                48_000,
                1,
                SampleFormat::F32Le,
            )));
            Buffer::new(MemoryHandle::with_len(slot, bytes.len()), metadata)
        };
        let second = |element: &mut AudioResampleElement| {
            let out = element.transform(level(0.0)).unwrap();
            out.into_single().unwrap().as_bytes().to_vec()
        };
        let element = || AudioResampleElement::new().with_output_rate(44_100);

        let fresh = second(&mut element());
        let mut carried_on = element();
        carried_on.transform(level(1.0)).unwrap();
        assert_ne!(second(&mut carried_on), fresh, "the history is audible");

        let mut sought = element();
        sought.transform(level(1.0)).unwrap();
        assert!(sought.handle_downstream_event(Event::FlushStart).is_some());
        assert_eq!(second(&mut sought), fresh);
    }

    #[test]
    fn test_same_rate_passthrough() {
        let mut element = AudioResampleElement::new()
            .with_input_rate(48000)
            .with_output_rate(48000)
            .with_channels(1)
            .with_format(SampleFormat::F32Le);

        // Create test buffer
        let samples: Vec<f32> = vec![0.0, 0.5, 1.0, -0.5, -1.0];
        let input_bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();

        let arena = SharedArena::new(input_bytes.len(), 4).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..input_bytes.len()].copy_from_slice(&input_bytes);
        let handle = MemoryHandle::with_len(slot, input_bytes.len());
        let buffer = Buffer::new(handle, Metadata::from_sequence(0));

        let result = element.transform(buffer).unwrap().into_single().unwrap();

        // Same rate should pass through unchanged
        assert_eq!(result.len(), input_bytes.len());
    }

    #[test]
    fn test_downsample_48k_to_44k() {
        let mut element = AudioResampleElement::new()
            .with_input_rate(48000)
            .with_output_rate(44100)
            .with_channels(1)
            .with_format(SampleFormat::F32Le);

        // Create test buffer: 480 samples at 48kHz = 10ms
        let input_samples: Vec<f32> = (0..480).map(|i| (i as f32 * 0.01).sin()).collect();
        let input_bytes: Vec<u8> = input_samples.iter().flat_map(|s| s.to_le_bytes()).collect();

        // Use a larger arena to accommodate output buffer size calculation variance
        let arena = SharedArena::new(input_bytes.len() * 2, 4).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..input_bytes.len()].copy_from_slice(&input_bytes);
        let handle = MemoryHandle::with_len(slot, input_bytes.len());
        let buffer = Buffer::new(handle, Metadata::from_sequence(0));

        let result = element.transform(buffer).unwrap().into_single().unwrap();

        // Expected output: ~441 samples at 44.1kHz for 10ms
        // Allow some variance due to resampling algorithm
        let output_samples = result.len() / 4;
        assert!(
            (438..=448).contains(&output_samples),
            "Expected ~441 samples, got {}",
            output_samples
        );
    }
}
