//! Audio sample rate conversion (resampling).
//!
//! Provides pure Rust implementations of audio resampling algorithms.

use crate::error::{Error, Result};

use super::SampleFormat;

/// Resampling quality level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResampleQuality {
    /// Linear interpolation - fast but lower quality.
    Fast,
    /// Cubic interpolation - good balance of speed and quality.
    #[default]
    Medium,
}

/// Audio resampler.
///
/// Converts audio between different sample rates.
pub struct AudioResample {
    input_rate: u32,
    output_rate: u32,
    channels: u32,
    format: SampleFormat,
    quality: ResampleQuality,
    /// Fractional sample position for accurate resampling
    phase: f64,
    /// History buffer for interpolation
    history: Vec<f64>,
}

impl AudioResample {
    /// Create a new audio resampler.
    pub fn new(
        input_rate: u32,
        output_rate: u32,
        channels: u32,
        format: SampleFormat,
    ) -> Result<Self> {
        if input_rate == 0 || output_rate == 0 {
            return Err(Error::Config("Sample rates must be non-zero".into()));
        }
        if channels == 0 {
            return Err(Error::Config("Channels must be non-zero".into()));
        }

        // History size: 4 samples per channel for cubic interpolation
        let history_size = channels as usize * 4;

        Ok(Self {
            input_rate,
            output_rate,
            channels,
            format,
            quality: ResampleQuality::default(),
            phase: 0.0,
            history: vec![0.0; history_size],
        })
    }

    /// Set the resampling quality.
    pub fn with_quality(mut self, quality: ResampleQuality) -> Self {
        self.quality = quality;
        self
    }

    /// Get the input sample rate.
    pub fn input_rate(&self) -> u32 {
        self.input_rate
    }

    /// Get the output sample rate.
    pub fn output_rate(&self) -> u32 {
        self.output_rate
    }

    /// Calculate approximate output size for given input size.
    ///
    /// The actual output size may vary slightly due to fractional samples.
    pub fn output_size(&self, input_size: usize) -> usize {
        let sample_size = self.format.bytes_per_sample();
        let frame_size = sample_size * self.channels as usize;
        let input_frames = input_size / frame_size;

        let output_frames = (input_frames as f64 * self.output_rate as f64 / self.input_rate as f64)
            .ceil() as usize;

        output_frames * frame_size
    }

    /// Reset the resampler state.
    ///
    /// Call this when starting a new audio stream to clear history.
    pub fn reset(&mut self) {
        self.phase = 0.0;
        self.history.fill(0.0);
    }

    /// Resample audio data.
    ///
    /// Returns the number of bytes written to the output buffer.
    pub fn resample(&mut self, input: &[u8], output: &mut [u8]) -> Result<usize> {
        // Same rate - just copy
        if self.input_rate == self.output_rate {
            let len = input.len().min(output.len());
            output[..len].copy_from_slice(&input[..len]);
            return Ok(len);
        }

        let sample_size = self.format.bytes_per_sample();
        let frame_size = sample_size * self.channels as usize;

        if !input.len().is_multiple_of(frame_size) {
            return Err(Error::Config(format!(
                "Input size {} not aligned to frame size {}",
                input.len(),
                frame_size
            )));
        }

        let input_frames = input.len() / frame_size;
        if input_frames == 0 {
            return Ok(0);
        }

        // Read input into f64 buffer
        let input_samples = self.read_samples(input);

        // Resample
        let output_samples = match self.quality {
            ResampleQuality::Fast => self.resample_linear(&input_samples),
            ResampleQuality::Medium => self.resample_cubic(&input_samples),
        };

        // Write output
        let written = self.write_samples(&output_samples, output)?;

        Ok(written)
    }

    /// Read input samples as f64 (interleaved).
    fn read_samples(&self, data: &[u8]) -> Vec<f64> {
        let sample_size = self.format.bytes_per_sample();
        let sample_count = data.len() / sample_size;
        let mut samples = Vec::with_capacity(sample_count);

        for i in 0..sample_count {
            let offset = i * sample_size;
            let value = self.read_sample(data, offset);
            samples.push(value);
        }

        samples
    }

    /// Write f64 samples to output buffer.
    fn write_samples(&self, samples: &[f64], output: &mut [u8]) -> Result<usize> {
        let sample_size = self.format.bytes_per_sample();
        let required = samples.len() * sample_size;

        if output.len() < required {
            return Err(Error::Config(format!(
                "Output buffer too small: {} < {}",
                output.len(),
                required
            )));
        }

        for (i, &sample) in samples.iter().enumerate() {
            let offset = i * sample_size;
            self.write_sample(output, offset, sample);
        }

        Ok(required)
    }

    /// Linear interpolation resampling.
    fn resample_linear(&mut self, input: &[f64]) -> Vec<f64> {
        // Two taps: the sample at the position and the one after it.
        self.interpolate(input, 1, |taps, frac| taps[1] + frac * (taps[2] - taps[1]))
    }

    /// Cubic interpolation resampling.
    fn resample_cubic(&mut self, input: &[f64]) -> Vec<f64> {
        // Four taps: one before the position, and two after.
        self.interpolate(input, 2, |taps, frac| {
            cubic_interpolate(taps[0], taps[1], taps[2], taps[3], frac).clamp(-1.0, 1.0)
        })
    }

    /// Walk the output positions across `history ++ input`, handing `kernel`
    /// the four samples around each — `[idx-1, idx, idx+1, idx+2]` — and how
    /// far past `idx` the position is.
    ///
    /// `lookahead` is how many samples *after* `idx` the kernel reads. An
    /// output sample is produced only once those have arrived: the ones a
    /// block does not reach are left for the next call, which sees them
    /// through the history.
    ///
    /// That is the whole point of the history, and both kernels used to get
    /// it wrong at the end of every block. The cubic one read the two
    /// samples it had not been given yet as **zero**, so the last output of
    /// each block bent toward silence; the linear one held the last sample
    /// instead of interpolating toward the next block's first, and never
    /// looked at the history at all. Called once per audio buffer, that is
    /// a discontinuity every 21 ms: a buzz laid over anything resampled.
    fn interpolate(
        &mut self,
        input: &[f64],
        lookahead: usize,
        kernel: impl Fn([f64; 4], f64) -> f64,
    ) -> Vec<f64> {
        const HISTORY_FRAMES: usize = 4;
        let ratio = self.input_rate as f64 / self.output_rate as f64;
        let channels = self.channels as usize;
        let input_frames = input.len() / channels;

        let mut extended = std::mem::take(&mut self.history);
        // The history is `HISTORY_FRAMES` frames from `new`, through `reset`
        // and after every call below, and everything here counts on it:
        // `frames` is computed from the constant, not from the vector. Held
        // to it rather than trusted — a history of another length would
        // index past the end.
        extended.resize(HISTORY_FRAMES * channels, 0.0);
        extended.extend_from_slice(&input[..input_frames * channels]);
        let frames = HISTORY_FRAMES + input_frames;

        let estimate = (input_frames as f64 / ratio).ceil() as usize + 1;
        let mut output = Vec::with_capacity(estimate * channels);

        // `phase` is where the next output falls relative to the start of
        // this block; it is negative when that is among the samples the
        // previous block ended on.
        let mut pos = self.phase + HISTORY_FRAMES as f64;
        loop {
            let idx = pos.floor() as usize;
            if idx + lookahead >= frames {
                break;
            }
            let frac = pos - idx as f64;
            for ch in 0..channels {
                let at = |frame: usize| extended[frame * channels + ch];
                let taps = [
                    at(idx.saturating_sub(1)),
                    at(idx),
                    at((idx + 1).min(frames - 1)),
                    at((idx + 2).min(frames - 1)),
                ];
                output.push(kernel(taps, frac));
            }
            pos += ratio;
        }

        // The last frames seen become the next call's history, and the
        // position is restated against the block that follows them.
        extended.drain(..input_frames * channels);
        self.history = extended;
        self.phase = pos - frames as f64;

        output
    }

    /// Read a single sample as f64.
    fn read_sample(&self, data: &[u8], offset: usize) -> f64 {
        match self.format {
            SampleFormat::U8 => (data[offset] as f64 - 128.0) / 128.0,
            SampleFormat::S16Le => {
                i16::from_le_bytes([data[offset], data[offset + 1]]) as f64 / 32768.0
            }
            SampleFormat::S16Be => {
                i16::from_be_bytes([data[offset], data[offset + 1]]) as f64 / 32768.0
            }
            SampleFormat::S32Le => {
                i32::from_le_bytes([
                    data[offset],
                    data[offset + 1],
                    data[offset + 2],
                    data[offset + 3],
                ]) as f64
                    / 2147483648.0
            }
            SampleFormat::S32Be => {
                i32::from_be_bytes([
                    data[offset],
                    data[offset + 1],
                    data[offset + 2],
                    data[offset + 3],
                ]) as f64
                    / 2147483648.0
            }
            SampleFormat::F32Le => f32::from_le_bytes([
                data[offset],
                data[offset + 1],
                data[offset + 2],
                data[offset + 3],
            ]) as f64,
            SampleFormat::F32Be => f32::from_be_bytes([
                data[offset],
                data[offset + 1],
                data[offset + 2],
                data[offset + 3],
            ]) as f64,
            SampleFormat::F64Le => f64::from_le_bytes([
                data[offset],
                data[offset + 1],
                data[offset + 2],
                data[offset + 3],
                data[offset + 4],
                data[offset + 5],
                data[offset + 6],
                data[offset + 7],
            ]),
            SampleFormat::F64Be => f64::from_be_bytes([
                data[offset],
                data[offset + 1],
                data[offset + 2],
                data[offset + 3],
                data[offset + 4],
                data[offset + 5],
                data[offset + 6],
                data[offset + 7],
            ]),
        }
    }

    /// Write a single sample.
    fn write_sample(&self, data: &mut [u8], offset: usize, value: f64) {
        let value = value.clamp(-1.0, 1.0);

        match self.format {
            SampleFormat::U8 => {
                data[offset] = ((value * 128.0) + 128.0).round() as u8;
            }
            SampleFormat::S16Le => {
                let v = (value * 32767.0).round() as i16;
                data[offset..offset + 2].copy_from_slice(&v.to_le_bytes());
            }
            SampleFormat::S16Be => {
                let v = (value * 32767.0).round() as i16;
                data[offset..offset + 2].copy_from_slice(&v.to_be_bytes());
            }
            SampleFormat::S32Le => {
                let v = (value * 2147483647.0).round() as i32;
                data[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
            }
            SampleFormat::S32Be => {
                let v = (value * 2147483647.0).round() as i32;
                data[offset..offset + 4].copy_from_slice(&v.to_be_bytes());
            }
            SampleFormat::F32Le => {
                data[offset..offset + 4].copy_from_slice(&(value as f32).to_le_bytes());
            }
            SampleFormat::F32Be => {
                data[offset..offset + 4].copy_from_slice(&(value as f32).to_be_bytes());
            }
            SampleFormat::F64Le => {
                data[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
            }
            SampleFormat::F64Be => {
                data[offset..offset + 8].copy_from_slice(&value.to_be_bytes());
            }
        }
    }
}

/// Catmull-Rom cubic interpolation.
///
/// Interpolates between s1 and s2 using s0 and s3 as control points.
/// t is the fractional position between s1 and s2 (0.0 to 1.0).
#[inline]
fn cubic_interpolate(s0: f64, s1: f64, s2: f64, s3: f64, t: f64) -> f64 {
    let t2 = t * t;
    let t3 = t2 * t;

    // Catmull-Rom coefficients
    let a0 = -0.5 * s0 + 1.5 * s1 - 1.5 * s2 + 0.5 * s3;
    let a1 = s0 - 2.5 * s1 + 2.0 * s2 - 0.5 * s3;
    let a2 = -0.5 * s0 + 0.5 * s2;
    let a3 = s1;

    a0 * t3 + a1 * t2 + a2 * t + a3
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_same_rate_passthrough() {
        let mut resampler = AudioResample::new(48000, 48000, 2, SampleFormat::S16Le).unwrap();

        let input = [0x00u8, 0x40, 0x00, 0xC0]; // Two S16 samples
        let mut output = vec![0u8; 4];

        let written = resampler.resample(&input, &mut output).unwrap();
        assert_eq!(written, 4);
        assert_eq!(output, input);
    }

    #[test]
    fn test_downsample_2x() {
        let mut resampler = AudioResample::new(48000, 24000, 1, SampleFormat::S16Le)
            .unwrap()
            .with_quality(ResampleQuality::Fast);

        // 4 samples at 48kHz should produce ~2 samples at 24kHz
        let input = [
            0x00u8, 0x40, // 16384
            0x00, 0x00, // 0
            0x00, 0xC0, // -16384
            0x00, 0x00, // 0
        ];
        let mut output = vec![0u8; 4];

        let written = resampler.resample(&input, &mut output).unwrap();

        // Should have written 2 samples (4 bytes)
        assert!((2..=6).contains(&written), "wrote {} bytes", written);
    }

    #[test]
    fn test_upsample_2x() {
        let mut resampler = AudioResample::new(24000, 48000, 1, SampleFormat::S16Le)
            .unwrap()
            .with_quality(ResampleQuality::Fast);

        // 2 samples at 24kHz should produce ~4 samples at 48kHz
        let input = [
            0x00u8, 0x40, // 16384
            0x00, 0xC0, // -16384
        ];
        let mut output = vec![0u8; 16];

        let written = resampler.resample(&input, &mut output).unwrap();

        // Two of the four now: the positions between these two samples. The
        // two past the second one lie between it and a sample that has not
        // arrived, and are not guessed at.
        assert_eq!(written, 4, "wrote {} bytes", written);

        // The next block brings that sample, and with it the two that were
        // waiting — interpolated toward it, not held flat or bent to zero.
        let written = resampler.resample(&input, &mut output).unwrap();
        assert_eq!(written, 8, "wrote {} bytes", written);
        let first_waiting = i16::from_le_bytes([output[0], output[1]]);
        let second_waiting = i16::from_le_bytes([output[2], output[3]]);
        assert_eq!(first_waiting, -16384, "the old block's last sample itself");
        assert_eq!(second_waiting, 0, "halfway from -16384 to the new 16384");
    }

    /// A 440 Hz tone at `rate`, mono f32.
    fn tone(rate: u32, frames: usize) -> Vec<u8> {
        (0..frames)
            .flat_map(|i| {
                let t = i as f32 / rate as f32;
                ((t * 440.0 * std::f32::consts::TAU).sin() * 0.5).to_le_bytes()
            })
            .collect()
    }

    fn resample_in_blocks(quality: ResampleQuality, input: &[u8], block_frames: usize) -> Vec<f32> {
        let mut resampler = AudioResample::new(44_100, 48_000, 1, SampleFormat::F32Le)
            .unwrap()
            .with_quality(quality);
        let mut samples = Vec::new();
        for block in input.chunks(block_frames * 4) {
            let mut output = vec![0u8; resampler.output_size(block.len()) + 64];
            let written = resampler.resample(block, &mut output).unwrap();
            samples.extend(
                output[..written]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b)),
            );
        }
        samples
    }

    /// The history is four frames from construction, through a reset and
    /// after every call — and where it somehow is not, the resampler makes
    /// it so rather than indexing past the end of it.
    #[test]
    fn the_history_is_held_to_its_length() {
        let input = tone(44_100, 2048);
        for quality in [ResampleQuality::Fast, ResampleQuality::Medium] {
            let mut resampler = AudioResample::new(44_100, 48_000, 1, SampleFormat::F32Le)
                .unwrap()
                .with_quality(quality);
            let mut output = vec![0u8; resampler.output_size(input.len()) + 64];
            assert_eq!(resampler.history.len(), 4);
            resampler.resample(&input, &mut output).unwrap();
            assert_eq!(resampler.history.len(), 4);
            resampler.reset();
            assert_eq!(resampler.history.len(), 4);
            // A block shorter than the history.
            resampler.resample(&input[..8], &mut output).unwrap();
            assert_eq!(resampler.history.len(), 4);
            // And a history that has lost its shape does not take the
            // process with it.
            resampler.history.clear();
            let written = resampler.resample(&input, &mut output).unwrap();
            assert!(written > 0);
            assert_eq!(resampler.history.len(), 4);
        }
    }

    /// The property a streaming resampler has to have: where the input was
    /// cut into blocks does not show in the output. It did — the end of
    /// every block was interpolated toward samples that had not arrived,
    /// read as zero (cubic) or as a repeat of the last one (linear) — and a
    /// resampler is called once per audio buffer, so that was a click every
    /// 1024 samples.
    #[test]
    fn where_the_input_is_cut_into_blocks_does_not_show() {
        let input = tone(44_100, 44_100);
        for quality in [ResampleQuality::Fast, ResampleQuality::Medium] {
            let whole = resample_in_blocks(quality, &input, 44_100);
            for block in [1024, 441, 7, 1] {
                let cut = resample_in_blocks(quality, &input, block);
                assert_eq!(cut.len(), whole.len(), "{quality:?}, blocks of {block}");
                let worst = cut
                    .iter()
                    .zip(&whole)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(
                    worst < 1e-6,
                    "{quality:?}, blocks of {block}: off by {worst}"
                );
            }
            // And the tone is a tone: a second of it, 440 cycles, no step
            // larger than a 440 Hz sine at this level takes.
            assert!(whole.len().abs_diff(48_000) <= 2, "{} samples", whole.len());
            let cycles = whole
                .windows(2)
                .filter(|w| w[0] < 0.0 && w[1] >= 0.0)
                .count();
            assert!(cycles.abs_diff(440) <= 1, "{quality:?}: {cycles} cycles");
            let step = whole
                .windows(2)
                .map(|w| (w[1] - w[0]).abs())
                .fold(0f32, f32::max);
            assert!(step < 0.03, "{quality:?}: a jump of {step}");
        }
    }

    #[test]
    fn test_stereo_resample() {
        let mut resampler = AudioResample::new(48000, 24000, 2, SampleFormat::S16Le)
            .unwrap()
            .with_quality(ResampleQuality::Fast);

        // 2 stereo frames at 48kHz
        let input = [
            0x00u8, 0x40, 0x00, 0xC0, // L=16384, R=-16384
            0x00, 0x00, 0x00, 0x00, // L=0, R=0
        ];
        let mut output = vec![0u8; 8];

        let written = resampler.resample(&input, &mut output).unwrap();

        // Should produce approximately 1 stereo frame
        assert!(written >= 4, "wrote {} bytes", written);
    }

    #[test]
    fn test_cubic_interpolation() {
        // Test at midpoint
        let result = cubic_interpolate(0.0, 0.0, 1.0, 1.0, 0.5);
        assert!(
            (result - 0.5).abs() < 0.1,
            "midpoint should be ~0.5, got {}",
            result
        );

        // Test at boundaries
        let at_zero = cubic_interpolate(0.0, 1.0, 2.0, 3.0, 0.0);
        assert!(
            (at_zero - 1.0).abs() < 0.01,
            "at t=0 should be s1=1.0, got {}",
            at_zero
        );

        let at_one = cubic_interpolate(0.0, 1.0, 2.0, 3.0, 1.0);
        assert!(
            (at_one - 2.0).abs() < 0.01,
            "at t=1 should be s2=2.0, got {}",
            at_one
        );
    }

    #[test]
    fn test_output_size_estimate() {
        let resampler = AudioResample::new(48000, 44100, 2, SampleFormat::S16Le).unwrap();

        // 1 second of audio at 48kHz stereo S16 = 48000 * 2 * 2 = 192000 bytes
        let input_size = 192000;
        let output_size = resampler.output_size(input_size);

        // Should be approximately 44100 * 2 * 2 = 176400 bytes
        let expected = 44100 * 2 * 2;
        assert!(
            (output_size as i64 - expected as i64).abs() < 1000,
            "expected ~{}, got {}",
            expected,
            output_size
        );
    }

    #[test]
    fn test_reset() {
        let mut resampler = AudioResample::new(48000, 24000, 1, SampleFormat::S16Le).unwrap();

        // Process some audio
        let input = [0x00u8, 0x40, 0x00, 0x00];
        let mut output = vec![0u8; 4];
        resampler.resample(&input, &mut output).unwrap();

        // Reset should clear state
        resampler.reset();
        assert_eq!(resampler.phase, 0.0);
        assert!(resampler.history.iter().all(|&x| x == 0.0));
    }
}
