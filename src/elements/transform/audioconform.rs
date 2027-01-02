//! Bring whatever audio arrives to one fixed format.

use crate::buffer::{Buffer, MemoryHandle};
use crate::converters::{AudioChannelMix, AudioResample, ChannelLayout};
use crate::element::{Output, Transform};
use crate::error::{Error, Result};
use crate::event::Event;
use crate::format::{AudioFormat, MediaFormat};
use crate::memory::{OutputArena, OutputBudget, defaults};

/// Bring whatever audio arrives to one fixed format: the rate and channel
/// count a device was opened with.
///
/// ```rust,ignore
/// // Whatever the decoder turns out to produce, the device gets 48 kHz stereo.
/// let target = AudioFormat::new(48_000, 2, SampleFormat::F32Le);
/// let conform = pipeline.add_transform("conform", AudioConform::new(target));
/// pipeline.link(decoder, conform)?;
/// pipeline.link(conform, alsa_sink)?;
/// ```
///
/// A sound device is opened once, with one format, and plays every sample it
/// is handed at that format. A file's audio has one format too, stated in the
/// container, so a player opens the device to match and nothing sits in
/// between. A *stream* makes no such promise. An HLS stream is several
/// encodings spliced end to end — the programme, an advertisement, the
/// programme again — and nothing obliges them to agree: 44.1 kHz stitched
/// into 48 kHz plays 8.8 % fast and a semitone and a half sharp, and since
/// an audio sink's clock is the count of samples it has written, the picture
/// follows it out of step.
///
/// So the format is read **per buffer**, from `MediaFormat::AudioRaw` —
/// which a decoder stamps on everything it emits — and never fixed at
/// construction, unlike [`AudioResampleElement`](super::AudioResampleElement):
///
/// - a buffer already in the target format passes through, the same buffer
///   and no copy. A stream that never changes pays nothing for this element;
/// - anything else is converted — mono ↔ stereo by [`AudioChannelMix`], the
///   rate by [`AudioResample`] (cubic, which is not a mastering resampler:
///   it is what keeps a spliced advertisement in time and in tune, not what
///   to route a whole programme through by choice);
/// - a change of input format rebuilds the converter and says so once.
///
/// More than two channels are [`AudioDownmix`](super::AudioDownmix)'s
/// business and belong in front of this. The sample format is not converted:
/// input and target must both be F32 or both S16.
pub struct AudioConform {
    target: AudioFormat,
    /// The converter for the input format last seen, when it needed one.
    stage: Option<Stage>,
    scratch: Vec<u8>,
    output: OutputArena,
    name: String,
}

/// A converter from one input format to the target.
struct Stage {
    from: AudioFormat,
    mix: Option<AudioChannelMix>,
    resample: Option<AudioResample>,
}

impl AudioConform {
    /// An element whose output is always `target`.
    pub fn new(target: AudioFormat) -> Self {
        Self {
            target,
            stage: None,
            scratch: Vec::new(),
            output: OutputArena::new(defaults::TRANSFORM_SLOT_COUNT)
                .with_min_slot_size(defaults::AUDIO_SLOT_SIZE)
                .grow_to_fit(),
            name: "audioconform".to_string(),
        }
    }

    /// Set the element's name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// The format every output buffer is in.
    pub fn target(&self) -> AudioFormat {
        self.target
    }

    /// The converter from `from` to the target.
    fn stage(&self, from: AudioFormat) -> Result<Stage> {
        let target = self.target;
        if from.sample_format != target.sample_format {
            return Err(Error::Config(format!(
                "{}: input is {:?} and the target {:?} — convert the sample format first \
                 (audioconvert)",
                self.name, from.sample_format, target.sample_format
            )));
        }
        let raw = target.sample_format;
        let layout = |channels: u16| match channels {
            1 => Ok(ChannelLayout::Mono),
            2 => Ok(ChannelLayout::Stereo),
            n => Err(Error::Config(format!(
                "{}: {n} channels — put audiodownmix in front",
                self.name
            ))),
        };
        let mix = (from.channels != target.channels)
            .then(|| -> Result<_> {
                Ok(AudioChannelMix::new(
                    layout(from.channels)?,
                    layout(target.channels)?,
                    raw,
                ))
            })
            .transpose()?;
        let resample = (from.sample_rate != target.sample_rate)
            .then(|| {
                // After the mix, so at the target's channel count.
                AudioResample::new(
                    from.sample_rate,
                    target.sample_rate,
                    u32::from(target.channels),
                    raw,
                )
            })
            .transpose()?;
        Ok(Stage {
            from,
            mix,
            resample,
        })
    }
}

impl Transform for AudioConform {
    // A buffer already in the target format is forwarded as it is, so the
    // producer's arena budget has to count what is held downstream of here.
    fn passthrough(&self) -> bool {
        true
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        let Some(MediaFormat::AudioRaw(from)) = buffer.metadata().format.clone() else {
            return Err(Error::Config(format!(
                "{}: buffer carries no AudioRaw format metadata (decoders set it per buffer)",
                self.name
            )));
        };
        if from == self.target {
            // Back in step. The converter is dropped rather than kept warm:
            // its filter state belongs to a stretch of audio that has ended.
            self.stage = None;
            return Ok(Output::single(buffer));
        }
        if self.stage.as_ref().is_none_or(|stage| stage.from != from) {
            tracing::info!(
                "{}: input is {} Hz × {} — converting to {} Hz × {}",
                self.name,
                from.sample_rate,
                from.channels,
                self.target.sample_rate,
                self.target.channels
            );
            self.stage = Some(self.stage(from)?);
        }
        let stage = self.stage.as_mut().expect("just built");

        // Channels first, into scratch; then the rate, into the slot.
        let input = buffer.as_bytes();
        let mixed: &[u8] = match &stage.mix {
            Some(mix) => {
                self.scratch.resize(mix.output_size(input.len()), 0);
                let written = mix.mix(input, &mut self.scratch)?;
                &self.scratch[..written]
            }
            None => input,
        };
        let (slot, len) = match &mut stage.resample {
            Some(resample) => {
                // `output_size` is an estimate; a frame or two of headroom
                // covers the phase carried in from the previous buffer.
                let room = resample.output_size(mixed.len()) + 64;
                let mut slot = self.output.acquire(room, &self.name)?;
                let written = resample.resample(mixed, &mut slot.data_mut()[..room])?;
                (slot, written)
            }
            None => {
                let mut slot = self.output.acquire(mixed.len(), &self.name)?;
                slot.data_mut()[..mixed.len()].copy_from_slice(mixed);
                (slot, mixed.len())
            }
        };
        if len == 0 {
            // Shorter than one output sample: its phase is kept for the next.
            return Ok(Output::none());
        }

        // The timestamp and the duration are the input's: the same stretch
        // of time, described in a different number of samples.
        let mut metadata = buffer.metadata().clone();
        metadata.format = Some(MediaFormat::AudioRaw(self.target));
        Ok(Output::single(Buffer::new(
            MemoryHandle::with_len(slot, len),
            metadata,
        )))
    }

    /// What follows a seek is not continuous with what came before, so the
    /// resampler's history must not be carried into it. There is no `flush`
    /// beside this: at the end of the stream the resampler holds back at
    /// most the two input samples its kernel was still waiting to see past —
    /// 40 microseconds at 48 kHz — and they go.
    fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
        if matches!(event, Event::FlushStart)
            && let Some(resample) = self.stage.as_mut().and_then(|s| s.resample.as_mut())
        {
            resample.reset();
        }
        Some(event)
    }

    fn name(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::ClockTime;
    use crate::format::SampleFormat;
    use crate::memory::SharedArena;
    use crate::metadata::Metadata;

    const TARGET: AudioFormat = AudioFormat::new(48_000, 2, SampleFormat::F32Le);

    /// A buffer of `frames` frames of a 440 Hz tone in `format`, starting at
    /// frame `at` of the tone.
    fn tone(arena: &SharedArena, format: AudioFormat, at: u64, frames: usize) -> Buffer {
        arena.reclaim();
        let channels = usize::from(format.channels);
        let mut slot = arena.acquire().expect("a free slot");
        for i in 0..frames {
            let t = (at + i as u64) as f32 / format.sample_rate as f32;
            let sample = (t * 440.0 * std::f32::consts::TAU).sin() * 0.5;
            for c in 0..channels {
                let o = (i * channels + c) * 4;
                slot.data_mut()[o..o + 4].copy_from_slice(&sample.to_le_bytes());
            }
        }
        let mut metadata = Metadata::from_pts(ClockTime::from_nanos(
            at * 1_000_000_000 / u64::from(format.sample_rate),
        ));
        metadata.format = Some(MediaFormat::AudioRaw(format));
        Buffer::new(
            MemoryHandle::with_len(slot, frames * channels * 4),
            metadata,
        )
    }

    fn samples(buffer: &Buffer) -> Vec<f32> {
        buffer
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    fn format_of(buffer: &Buffer) -> AudioFormat {
        match buffer.metadata().format.clone() {
            Some(MediaFormat::AudioRaw(format)) => format,
            other => panic!("not raw audio: {other:?}"),
        }
    }

    /// Upward zero crossings of the left channel: a tone's frequency, counted.
    fn cycles(left: &[f32]) -> usize {
        left.windows(2)
            .filter(|w| w[0] < 0.0 && w[1] >= 0.0)
            .count()
    }

    /// A stream that is already what the device wants pays nothing: the
    /// buffer that goes in is the buffer that comes out.
    #[test]
    fn audio_already_in_the_target_format_passes_through_untouched() {
        let arena = SharedArena::new(64 * 1024, 8).unwrap();
        let mut conform = AudioConform::new(TARGET);
        let input = tone(&arena, TARGET, 0, 1024);
        let before = (input.as_bytes().as_ptr(), input.as_bytes().to_vec());

        let output = conform
            .transform(input)
            .unwrap()
            .into_single()
            .expect("a buffer");
        assert_eq!(
            output.as_bytes().as_ptr(),
            before.0,
            "the same memory, not a copy"
        );
        assert_eq!(output.as_bytes(), before.1);
        assert_eq!(format_of(&output), TARGET);
        assert!(conform.passthrough());
    }

    /// Any sample format conforms, not only `F32Le` and `S16Le` (#462):
    /// big-endian 16-bit at 44.1 kHz comes out big-endian 16-bit at 48 kHz,
    /// says so, and is still the tone that went in.
    #[test]
    fn a_big_endian_target_is_resampled_in_its_own_format() {
        let arena = SharedArena::new(64 * 1024, 8).unwrap();
        let target = AudioFormat::new(48_000, 1, SampleFormat::S16Be);
        let from = AudioFormat::new(44_100, 1, SampleFormat::S16Be);
        let mut conform = AudioConform::new(target);

        let (mut out, mut at) = (Vec::<i16>::new(), 0u64);
        while at < 44_100 {
            let frames = 1024.min(44_100 - at as usize);
            arena.reclaim();
            let mut slot = arena.acquire().expect("a free slot");
            for i in 0..frames {
                let t = (at + i as u64) as f32 / 44_100.0;
                let sample = ((t * 440.0 * std::f32::consts::TAU).sin() * 16_000.0) as i16;
                slot.data_mut()[i * 2..i * 2 + 2].copy_from_slice(&sample.to_be_bytes());
            }
            let mut metadata =
                Metadata::from_pts(ClockTime::from_nanos(at * 1_000_000_000 / 44_100));
            metadata.format = Some(MediaFormat::AudioRaw(from));
            let input = Buffer::new(MemoryHandle::with_len(slot, frames * 2), metadata);

            let output = conform
                .transform(input)
                .unwrap()
                .into_single()
                .expect("a buffer");
            assert_eq!(format_of(&output), target, "it says what it now is");
            out.extend(
                output
                    .as_bytes()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| i16::from_be_bytes(*b)),
            );
            at += frames as u64;
        }

        assert!(
            (47_900..=48_000).contains(&out.len()),
            "{} frames",
            out.len()
        );
        // Read as big-endian it is the 440 Hz tone at its level; read the
        // other way round it would be noise at full scale.
        let as_f32: Vec<f32> = out.iter().map(|&s| f32::from(s) / 32_768.0).collect();
        assert!(
            (438..=442).contains(&cycles(&as_f32)),
            "{} cycles",
            cycles(&as_f32)
        );
        let peak = out.iter().map(|s| s.unsigned_abs()).max().unwrap();
        assert!((15_000..=17_500).contains(&peak), "peak {peak}");
    }

    /// The case this exists for: 44.1 kHz in, 48 kHz out, and it is still
    /// the same sound — as long, at the same pitch, stamped with the same
    /// times.
    #[test]
    fn another_rate_is_resampled_to_the_same_length_and_pitch() {
        let arena = SharedArena::new(64 * 1024, 8).unwrap();
        let mut conform = AudioConform::new(TARGET);
        let from = AudioFormat::new(44_100, 2, SampleFormat::F32Le);

        // One second, in the 1024-frame buffers an AAC decoder produces.
        let (mut left, mut at) = (Vec::new(), 0u64);
        while at < 44_100 {
            let frames = 1024.min(44_100 - at as usize);
            let input = tone(&arena, from, at, frames);
            let pts = input.metadata().pts;
            let output = conform
                .transform(input)
                .unwrap()
                .into_single()
                .expect("a buffer");
            assert_eq!(format_of(&output), TARGET, "it says what it now is");
            assert_eq!(output.metadata().pts, pts, "and when it is from");
            left.extend(samples(&output).chunks(2).map(|frame| frame[0]));
            at += frames as u64;
        }

        // A second of audio is a second of audio: 48 000 frames, give or
        // take the couple the filter has not let go of yet.
        assert!(left.len().abs_diff(48_000) <= 4, "{} frames", left.len());
        // And 440 Hz is still 440 Hz. Played unconverted at 48 kHz it would
        // be 479.
        assert!(cycles(&left).abs_diff(440) <= 1, "{} cycles", cycles(&left));
        // No clicks at the buffer joins: the largest step between
        // neighbouring samples is what a 440 Hz tone at this level makes.
        let step = left
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0f32, f32::max);
        assert!(step < 0.05, "a jump of {step} between samples");
    }

    /// After a seek the resampler starts from silence, as at the start of a
    /// stream: its history is of samples from before the seek (#832).
    #[test]
    fn a_seek_forgets_the_resamplers_history() {
        let arena = SharedArena::new(64 * 1024, 8).unwrap();
        let from = AudioFormat::new(44_100, 2, SampleFormat::F32Le);
        let start = |conform: &mut AudioConform| {
            let out = conform.transform(tone(&arena, from, 0, 1024)).unwrap();
            samples(&out.into_single().expect("a buffer"))
        };
        // Cut where the tone is well away from zero.
        let before = || tone(&arena, from, 0, 1_030);

        let fresh = start(&mut AudioConform::new(TARGET));
        let mut carried_on = AudioConform::new(TARGET);
        carried_on.transform(before()).unwrap();
        assert_ne!(start(&mut carried_on), fresh, "the history is audible");

        let mut sought = AudioConform::new(TARGET);
        sought.transform(before()).unwrap();
        assert!(sought.handle_downstream_event(Event::FlushStart).is_some());
        assert_eq!(start(&mut sought), fresh);
    }

    #[test]
    fn mono_is_spread_to_stereo_and_stereo_folded_to_mono() {
        let arena = SharedArena::new(64 * 1024, 8).unwrap();

        let mut up = AudioConform::new(TARGET);
        let mono = AudioFormat::new(48_000, 1, SampleFormat::F32Le);
        let input = tone(&arena, mono, 0, 480);
        let heard = samples(&input);
        let output = up.transform(input).unwrap().into_single().unwrap();
        assert_eq!(format_of(&output), TARGET);
        let frames = samples(&output);
        assert_eq!(frames.len(), 960);
        for (frame, original) in frames.chunks(2).zip(&heard) {
            assert_eq!(frame, [*original, *original], "both ears, same sound");
        }

        let mut down = AudioConform::new(mono);
        let output = down
            .transform(tone(&arena, TARGET, 0, 480))
            .unwrap()
            .into_single()
            .unwrap();
        assert_eq!(format_of(&output), mono);
        assert_eq!(samples(&output).len(), 480);

        // Both at once: 44.1 kHz mono to 48 kHz stereo.
        let mut both = AudioConform::new(TARGET);
        let from = AudioFormat::new(44_100, 1, SampleFormat::F32Le);
        let output = both
            .transform(tone(&arena, from, 0, 4410))
            .unwrap()
            .into_single()
            .unwrap();
        let frames = samples(&output);
        assert!(
            (frames.len() / 2).abs_diff(4800) <= 4,
            "{}",
            frames.len() / 2
        );
        assert!(frames.chunks(2).all(|frame| frame[0] == frame[1]));
    }

    /// A stream that changes under it — programme, advertisement, programme —
    /// is followed, and when it is back in step the copy stops.
    #[test]
    fn a_format_that_changes_mid_stream_is_followed() {
        let arena = SharedArena::new(64 * 1024, 8).unwrap();
        let mut conform = AudioConform::new(TARGET);
        let advert = AudioFormat::new(44_100, 2, SampleFormat::F32Le);

        let programme = tone(&arena, TARGET, 0, 1024);
        let ptr = programme.as_bytes().as_ptr();
        assert_eq!(
            conform
                .transform(programme)
                .unwrap()
                .into_single()
                .unwrap()
                .as_bytes()
                .as_ptr(),
            ptr
        );

        for at in [0u64, 1024, 2048] {
            let output = conform
                .transform(tone(&arena, advert, at, 1024))
                .unwrap()
                .into_single()
                .unwrap();
            assert_eq!(format_of(&output), TARGET);
            let frames = output.len() / 8;
            assert!(
                frames.abs_diff(1114) <= 2,
                "{frames} frames from 1024 at 44.1 kHz"
            );
        }

        let programme = tone(&arena, TARGET, 4096, 1024);
        let ptr = programme.as_bytes().as_ptr();
        assert_eq!(
            conform
                .transform(programme)
                .unwrap()
                .into_single()
                .unwrap()
                .as_bytes()
                .as_ptr(),
            ptr,
            "untouched again"
        );
    }

    #[test]
    fn what_it_cannot_convert_it_refuses_by_name() {
        let arena = SharedArena::new(64 * 1024, 8).unwrap();
        let mut conform = AudioConform::new(TARGET);

        // No format at all: there is nothing to go on.
        let mut bare = tone(&arena, TARGET, 0, 16);
        bare.metadata_mut().format = None;
        let error = conform.transform(bare).unwrap_err().to_string();
        assert!(error.contains("AudioRaw"), "{error}");

        // Surround is the downmixer's.
        let surround = AudioFormat::new(48_000, 6, SampleFormat::F32Le);
        let error = conform
            .transform(tone(&arena, surround, 0, 16))
            .unwrap_err()
            .to_string();
        assert!(error.contains("audiodownmix"), "{error}");

        // And a different sample format is the converter's.
        let mut pcm = tone(&arena, TARGET, 0, 16);
        pcm.metadata_mut().format = Some(MediaFormat::AudioRaw(AudioFormat::new(
            48_000,
            2,
            SampleFormat::S16Le,
        )));
        let error = conform.transform(pcm).unwrap_err().to_string();
        assert!(error.contains("audioconvert"), "{error}");
    }
}
