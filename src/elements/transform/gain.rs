//! Gain element for RT-safe audio amplitude adjustment.
//!
//! Multiplies audio samples by a constant factor in-place, branching on the
//! buffer's [`MediaFormat::AudioRaw`] metadata (S16/S32/F32/U8). A buffer
//! without that metadata is an error — the old behavior silently assumed
//! f32LE, which corrupted S16 streams into noise (#159).
//! Linked alone it scales in place. Beside another consumer the slot is
//! shared, and it scales a copy in an arena of its own (#541), built when
//! the executor hands it a budget, before the run. Either way nothing is
//! allocated and nothing blocks while it runs, so it is safe on a
//! real-time thread. The one exception is a buffer larger than
//! [`COPY_SLOT_SIZE`], which rebuilds the copy arena once.

use crate::buffer::{Buffer, MemoryHandle};
use crate::element::{ExecutionHints, LatencyHint, Output, ProcessingHint, Transform};
use crate::error::{Error, Result};
use crate::format::{MediaFormat, SampleFormat};
use crate::memory::{OutputArena, OutputBudget, defaults};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

/// Control handle for a [`Gain`] element.
///
/// Clone it *before* `executor.start()` — `start` moves the element into its
/// task, so this handle is the only way to reach a live gain. Cloneable,
/// lock-free, safe to call from any thread.
///
/// # Example
///
/// ```rust,ignore
/// let gain = Gain::new(1.0);
/// let volume = gain.control();        // BEFORE start
/// pipeline.add_transform("volume", gain);
/// let handle = executor.start(&mut pipeline)?;
///
/// volume.set_db(-6.0);                // half amplitude, while playing
/// volume.set_factor(0.0);             // mute
/// ```
#[derive(Clone, Debug)]
pub struct GainControl(Arc<AtomicU32>);

impl GainControl {
    /// Set the linear gain factor (`1.0` = unity, `0.0` = mute).
    pub fn set_factor(&self, factor: f32) {
        self.0.store(factor.to_bits(), Ordering::Relaxed);
    }

    /// The current linear gain factor.
    pub fn factor(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }

    /// Set the gain in decibels (`0.0` dB = unity, `-6.0` dB ≈ half amplitude).
    ///
    /// There is no dB value for silence; use `set_factor(0.0)` to mute.
    pub fn set_db(&self, db: f32) {
        self.set_factor(Gain::from_db(db));
    }

    /// The current gain in decibels.
    ///
    /// Returns `f32::NEG_INFINITY` when muted, which is what `log10(0.0)`
    /// yields — a muted gain has no finite dB value.
    pub fn db(&self) -> f32 {
        Gain::to_db(self.factor())
    }
}

/// RT-safe gain element that multiplies audio samples by a constant factor.
///
/// Format-aware and in-place: each buffer's [`MediaFormat::AudioRaw`]
/// metadata (which every audio decoder stamps per buffer) selects the
/// sample interpretation — S16, S32, F32 or U8, little-endian. A buffer
/// carrying no `AudioRaw` metadata is a hard error, at any factor: the
/// alternative was assuming f32 and turning S16 audio into noise the
/// moment the volume moved off unity. No allocation occurs during
/// processing, making it suitable for RT data threads.
///
/// The factor can be changed on a running pipeline through
/// [`control`](Self::control).
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::Gain;
///
/// // Double the volume
/// let gain = Gain::new(2.0);
///
/// // Halve the volume
/// let gain = Gain::new(0.5);
///
/// // Mute
/// let gain = Gain::new(0.0);
/// ```
pub struct Gain {
    /// Gain factor stored as atomic u32 (bit-cast f32) for lock-free updates.
    ///
    /// Shared with [`GainControl`] handles, so it can change while the
    /// pipeline runs. The `Arc` is touched only when a handle is cloned —
    /// `process` does a single relaxed load, so this stays RT-safe.
    factor: Arc<AtomicU32>,
    name: String,
    /// Where a buffer whose slot is shared goes to be scaled (#541). Built
    /// in `set_output_budget`, before the run, so a fanned-out `Gain` on a
    /// real-time thread only takes slots from it; linked alone, it never
    /// asks it for one.
    output: OutputArena,
}

/// The slot size of the copy arena: 64 KiB, or 8192 stereo `f32` frames.
/// That is more than any common audio packet (AAC 1024 frames, Opus 20 ms,
/// FLAC 4096); a larger buffer rebuilds the arena once.
pub const COPY_SLOT_SIZE: usize = 8 * defaults::AUDIO_SLOT_SIZE;

impl Gain {
    /// Create a new gain element with the given factor.
    ///
    /// - `1.0` = unity gain (no change)
    /// - `0.0` = mute
    /// - `2.0` = double amplitude (+6 dB)
    /// - `0.5` = halve amplitude (-6 dB)
    pub fn new(factor: f32) -> Self {
        Self {
            factor: Arc::new(AtomicU32::new(factor.to_bits())),
            name: "gain".to_string(),
            output: OutputArena::new(defaults::AUDIO_SLOT_COUNT)
                .with_min_slot_size(COPY_SLOT_SIZE)
                .grow_to_fit(),
        }
    }

    /// `buffer`'s bytes and metadata in a slot of this element's own.
    fn own_copy(&mut self, buffer: &Buffer) -> Result<Buffer> {
        let bytes = buffer.as_bytes();
        let mut slot = self.output.acquire(bytes.len(), &self.name)?;
        slot.data_mut()[..bytes.len()].copy_from_slice(bytes);
        Ok(Buffer::new(
            MemoryHandle::with_len(slot, bytes.len()),
            buffer.metadata().clone(),
        ))
    }

    /// Get a cloneable handle for changing the gain at runtime.
    ///
    /// Clone it *before* the pipeline starts — see [`GainControl`].
    pub fn control(&self) -> GainControl {
        GainControl(Arc::clone(&self.factor))
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Get the current gain factor.
    pub fn factor(&self) -> f32 {
        f32::from_bits(self.factor.load(Ordering::Relaxed))
    }

    /// Set the gain factor (thread-safe, lock-free).
    ///
    /// Can be called from any thread while the pipeline is running.
    pub fn set_factor(&self, factor: f32) {
        self.factor.store(factor.to_bits(), Ordering::Relaxed);
    }

    /// Convert a linear gain factor to decibels.
    pub fn to_db(factor: f32) -> f32 {
        20.0 * factor.log10()
    }

    /// Convert decibels to a linear gain factor.
    pub fn from_db(db: f32) -> f32 {
        10.0_f32.powf(db / 20.0)
    }
}

impl Default for Gain {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl crate::control::Controllable for Gain {
    type Control = GainControl;

    fn control(&self) -> GainControl {
        GainControl(Arc::clone(&self.factor))
    }
}

impl Transform for Gain {
    // #189: may forward the input buffer — the upstream producer's arena
    // budget accumulates through this element.
    fn passthrough(&self) -> bool {
        true
    }

    fn transform(&mut self, mut buffer: Buffer) -> Result<Output> {
        // Metadata first, before any fast path: erroring only once the
        // factor moves off unity would let a mis-wired pipeline play fine
        // until the user touches the volume — fail on the first buffer
        // instead. (The AudioRaw clone is a Copy struct; no allocation.)
        let Some(MediaFormat::AudioRaw(fmt)) = buffer.metadata().format.clone() else {
            return Err(Error::Config(format!(
                "{}: buffer carries no AudioRaw format metadata \
                 (decoders set it per buffer; see MediaFormat::AudioRaw)",
                self.name
            )));
        };

        let factor = self.factor();

        // Fast path: unity gain — no work needed
        if (factor - 1.0).abs() < f32::EPSILON {
            return Ok(Output::single(buffer));
        }

        // In place when the bytes are this buffer's alone. Linked beside
        // another consumer (fan-out), the slot is the sibling's too, and
        // scaling it would be a race the sibling hears (#541): copy it into
        // a slot of our own first. Read-only memory takes the same path.
        if buffer.as_bytes_mut().is_none() {
            buffer = self.own_copy(&buffer)?;
        }
        let Some(data) = buffer.as_bytes_mut() else {
            return Err(Error::Element(format!(
                "{}: a slot just taken from its own arena is shared",
                self.name
            )));
        };

        // Fast path: mute. Digital silence is 0 for the signed and float
        // formats but the midpoint for unsigned 8-bit.
        if factor == 0.0 {
            data.fill(fmt.sample_format.silence_byte());
            return Ok(Output::single(buffer));
        }

        // Scale, branched on the stream's actual sample format.
        // One body per sample type; the byte order picks the codec.
        macro_rules! scale {
            ($n:literal, $from:path, $to:ident, $map:expr) => {
                for sample in data.as_chunks_mut::<$n>().0 {
                    let out = $map($from(*sample));
                    *sample = out.$to();
                }
            };
        }
        let s16 = |v: i16| (f32::from(v) * factor).clamp(-32768.0, 32767.0) as i16;
        // f64: f32's 24-bit mantissa cannot represent i32 exactly.
        let s32 = |v: i32| {
            (f64::from(v) * f64::from(factor)).clamp(f64::from(i32::MIN), f64::from(i32::MAX))
                as i32
        };
        let f32s = |v: f32| v * factor;
        let f64s = |v: f64| v * f64::from(factor);
        match fmt.sample_format {
            SampleFormat::S16Le => scale!(2, i16::from_le_bytes, to_le_bytes, s16),
            SampleFormat::S16Be => scale!(2, i16::from_be_bytes, to_be_bytes, s16),
            SampleFormat::S32Le => scale!(4, i32::from_le_bytes, to_le_bytes, s32),
            SampleFormat::S32Be => scale!(4, i32::from_be_bytes, to_be_bytes, s32),
            SampleFormat::F32Le => scale!(4, f32::from_le_bytes, to_le_bytes, f32s),
            SampleFormat::F32Be => scale!(4, f32::from_be_bytes, to_be_bytes, f32s),
            SampleFormat::F64Le => scale!(8, f64::from_le_bytes, to_le_bytes, f64s),
            SampleFormat::F64Be => scale!(8, f64::from_be_bytes, to_be_bytes, f64s),
            SampleFormat::U8 => {
                // Scale around the unsigned midpoint, not around zero.
                for sample in data.iter_mut() {
                    let centered = f32::from(*sample) - 128.0;
                    *sample = (centered * factor + 128.0).clamp(0.0, 255.0) as u8;
                }
            }
        }

        Ok(Output::single(buffer))
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
        // Now, on the executor's thread, rather than on the first shared
        // buffer, which may arrive on a real-time one. A failure here is not
        // the run's end: the first shared buffer tries again, and reports it.
        if let Err(e) = self.output.build(COPY_SLOT_SIZE, &self.name) {
            tracing::warn!("{}: copy arena not built before the run: {e}", self.name);
        }
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints {
            rt_safe: true,
            processing: ProcessingHint::CpuBound,
            latency: LatencyHint::Low,
            ..ExecutionHints::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::MemoryHandle;
    use crate::memory::SharedArena;
    use crate::metadata::Metadata;
    use std::sync::OnceLock;

    fn test_arena() -> &'static SharedArena {
        static ARENA: OnceLock<SharedArena> = OnceLock::new();
        ARENA.get_or_init(|| SharedArena::new(256, 64).unwrap())
    }

    fn audio_metadata(seq: u64, format: SampleFormat) -> Metadata {
        use crate::format::AudioFormat;
        let mut metadata = Metadata::from_sequence(seq);
        metadata.format = Some(MediaFormat::AudioRaw(AudioFormat::new(48_000, 2, format)));
        metadata
    }

    fn create_f32_buffer(samples: &[f32], seq: u64) -> Buffer {
        let arena = test_arena();
        let slot = arena.acquire().unwrap();
        let byte_len = samples.len() * 4;
        let handle = MemoryHandle::with_len(slot, byte_len);
        let mut buffer = Buffer::new(handle, audio_metadata(seq, SampleFormat::F32Le));
        let data = buffer.as_bytes_mut().expect("a fresh slot");
        for (i, &sample) in samples.iter().enumerate() {
            data[i * 4..(i + 1) * 4].copy_from_slice(&sample.to_le_bytes());
        }
        buffer
    }

    fn create_s16_buffer(samples: &[i16], seq: u64) -> Buffer {
        let arena = test_arena();
        let slot = arena.acquire().unwrap();
        let byte_len = samples.len() * 2;
        let handle = MemoryHandle::with_len(slot, byte_len);
        let mut buffer = Buffer::new(handle, audio_metadata(seq, SampleFormat::S16Le));
        let data = buffer.as_bytes_mut().expect("a fresh slot");
        for (i, &sample) in samples.iter().enumerate() {
            data[i * 2..(i + 1) * 2].copy_from_slice(&sample.to_le_bytes());
        }
        buffer
    }

    fn read_s16_samples(buffer: &Buffer) -> Vec<i16> {
        buffer
            .as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| i16::from_le_bytes(*chunk))
            .collect()
    }

    fn read_f32_samples(buffer: &Buffer) -> Vec<f32> {
        buffer
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect()
    }

    /// Linked beside another consumer, `Gain` scales a copy: the slot is
    /// the sibling's too, and the sibling hears no gain (#541). Muting
    /// takes the same path.
    #[test]
    fn a_shared_buffer_is_scaled_in_a_copy_and_the_sibling_keeps_its_samples() {
        for (factor, scaled) in [(0.5, [500, -1000]), (0.0, [0, 0])] {
            let mut gain = Gain::new(factor);
            let buffer = create_s16_buffer(&[1000, -2000], 0);
            let sibling = buffer.clone();
            let out = gain.transform(buffer).unwrap().into_single().unwrap();
            assert_eq!(read_s16_samples(&out), scaled, "×{factor}");
            assert_eq!(
                read_s16_samples(&sibling),
                [1000, -2000],
                "×{factor}: the sibling's"
            );
            assert_ne!(
                out.as_bytes().as_ptr(),
                sibling.as_bytes().as_ptr(),
                "a copy"
            );
            assert_eq!(out.metadata().sequence, sibling.metadata().sequence);
        }
        // Alone, it still scales in place.
        let mut gain = Gain::new(0.5);
        let buffer = create_s16_buffer(&[1000, -2000], 1);
        let at = buffer.as_bytes().as_ptr();
        let out = gain.transform(buffer).unwrap().into_single().unwrap();
        assert_eq!(out.as_bytes().as_ptr(), at, "in place");
    }

    #[test]
    fn test_gain_unity() {
        let mut gain = Gain::new(1.0);
        let buffer = create_f32_buffer(&[1.0, -0.5, 0.25], 0);
        let result = gain.transform(buffer).unwrap().into_single().unwrap();
        let samples = read_f32_samples(&result);
        assert_eq!(samples, vec![1.0, -0.5, 0.25]);
    }

    #[test]
    fn test_gain_double() {
        let mut gain = Gain::new(2.0);
        let buffer = create_f32_buffer(&[0.5, -0.25, 0.1], 0);
        let result = gain.transform(buffer).unwrap().into_single().unwrap();
        let samples = read_f32_samples(&result);
        assert_eq!(samples, vec![1.0, -0.5, 0.2]);
    }

    #[test]
    fn test_gain_mute() {
        let mut gain = Gain::new(0.0);
        let buffer = create_f32_buffer(&[1.0, -0.5, 0.25], 0);
        let result = gain.transform(buffer).unwrap().into_single().unwrap();
        let samples = read_f32_samples(&result);
        assert_eq!(samples, vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn s16_streams_scale_as_integers_not_reinterpreted_f32() {
        // The old code read S16 pairs as f32 — noise. Half amplitude must
        // be exact integer halving.
        let mut gain = Gain::new(0.5);
        let buffer = create_s16_buffer(&[10_000, -10_000, 0, 32_000], 0);
        let result = gain.transform(buffer).unwrap().into_single().unwrap();
        assert_eq!(read_s16_samples(&result), vec![5_000, -5_000, 0, 16_000]);
    }

    /// The byte order is part of the format (#462): big-endian samples are
    /// read and written big-endian, and 64-bit floats as 64-bit floats.
    #[test]
    fn big_endian_and_f64_streams_scale_in_their_own_layout() {
        fn buffer(bytes: &[u8], format: SampleFormat) -> Buffer {
            let slot = test_arena().acquire().unwrap();
            let mut buffer = Buffer::new(
                MemoryHandle::with_len(slot, bytes.len()),
                audio_metadata(0, format),
            );
            buffer
                .as_bytes_mut()
                .expect("a fresh slot")
                .copy_from_slice(bytes);
            buffer
        }
        let half = |bytes: &[u8], format| {
            Gain::new(0.5)
                .transform(buffer(bytes, format))
                .unwrap()
                .into_single()
                .unwrap()
                .as_bytes()
                .to_vec()
        };

        let s16: Vec<u8> = [10_000i16, -10_000]
            .iter()
            .flat_map(|s| s.to_be_bytes())
            .collect();
        let want: Vec<u8> = [5_000i16, -5_000]
            .iter()
            .flat_map(|s| s.to_be_bytes())
            .collect();
        assert_eq!(half(&s16, SampleFormat::S16Be), want);

        let s32: Vec<u8> = [1_000_000i32, -2]
            .iter()
            .flat_map(|s| s.to_be_bytes())
            .collect();
        let want: Vec<u8> = [500_000i32, -1]
            .iter()
            .flat_map(|s| s.to_be_bytes())
            .collect();
        assert_eq!(half(&s32, SampleFormat::S32Be), want);

        let f32s: Vec<u8> = [0.5f32, -1.0]
            .iter()
            .flat_map(|s| s.to_be_bytes())
            .collect();
        let want: Vec<u8> = [0.25f32, -0.5]
            .iter()
            .flat_map(|s| s.to_be_bytes())
            .collect();
        assert_eq!(half(&f32s, SampleFormat::F32Be), want);

        let f64s: Vec<u8> = [0.5f64, -1.0]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let want: Vec<u8> = [0.25f64, -0.5]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        assert_eq!(half(&f64s, SampleFormat::F64Le), want);

        let f64s: Vec<u8> = [0.5f64, -1.0]
            .iter()
            .flat_map(|s| s.to_be_bytes())
            .collect();
        let want: Vec<u8> = [0.25f64, -0.5]
            .iter()
            .flat_map(|s| s.to_be_bytes())
            .collect();
        assert_eq!(half(&f64s, SampleFormat::F64Be), want);
    }

    #[test]
    fn s16_gain_clamps_instead_of_wrapping() {
        let mut gain = Gain::new(4.0);
        let buffer = create_s16_buffer(&[20_000, -20_000], 0);
        let result = gain.transform(buffer).unwrap().into_single().unwrap();
        assert_eq!(read_s16_samples(&result), vec![32_767, -32_768]);
    }

    #[test]
    fn u8_mute_is_the_midpoint_not_zero() {
        use crate::format::AudioFormat;
        let arena = test_arena();
        let slot = arena.acquire().unwrap();
        let handle = MemoryHandle::with_len(slot, 4);
        let mut metadata = Metadata::from_sequence(0);
        metadata.format = Some(MediaFormat::AudioRaw(AudioFormat::new(
            8_000,
            1,
            SampleFormat::U8,
        )));
        let mut buffer = Buffer::new(handle, metadata);
        buffer
            .as_bytes_mut()
            .expect("a fresh slot")
            .copy_from_slice(&[0, 64, 192, 255]);

        let mut gain = Gain::new(0.0);
        let result = gain.transform(buffer).unwrap().into_single().unwrap();
        // 0x80 is U8 digital silence; a fill(0) would be a full-scale DC
        // offset, i.e. a loud pop.
        assert_eq!(result.as_bytes(), &[0x80; 4]);
    }

    #[test]
    fn a_buffer_without_audio_metadata_is_an_error_even_at_unity() {
        let arena = test_arena();
        let slot = arena.acquire().unwrap();
        let handle = MemoryHandle::with_len(slot, 8);
        let buffer = Buffer::new(handle, Metadata::from_sequence(0));

        // Unity too: erroring only once the volume moves would let a
        // mis-wired pipeline play fine until the first keypress.
        let mut gain = Gain::new(1.0);
        assert!(gain.transform(buffer).is_err());
    }

    #[test]
    fn test_gain_set_factor() {
        let gain = Gain::new(1.0);
        assert!((gain.factor() - 1.0).abs() < f32::EPSILON);
        gain.set_factor(0.5);
        assert!((gain.factor() - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn test_gain_is_rt_safe() {
        let gain = Gain::new(1.0);
        assert!(gain.execution_hints().is_rt_safe());
    }

    /// The copy arena is built when the budget arrives, before the run, not
    /// on the first shared buffer, which may come on a real-time thread.
    #[test]
    fn the_copy_arena_is_built_before_the_run() {
        let mut gain = Gain::new(0.5);
        assert!(!gain.output.is_built());
        gain.set_output_budget(OutputBudget::new(4, 2));
        let arena = gain.output.arena().expect("built by the budget");
        assert!(arena.slot_size() >= COPY_SLOT_SIZE);
    }

    #[test]
    fn test_gain_db_conversion() {
        assert!((Gain::from_db(0.0) - 1.0).abs() < 0.001);
        assert!((Gain::from_db(6.0) - 2.0).abs() < 0.05);
        assert!((Gain::from_db(-6.0) - 0.5).abs() < 0.02);
    }

    #[test]
    fn test_gain_default() {
        let gain = Gain::default();
        assert!((gain.factor() - 1.0).abs() < f32::EPSILON);
    }

    // ------------------------------------------------------------------
    // Runtime gain control (#75)
    // ------------------------------------------------------------------

    #[test]
    fn factor_change_takes_effect_immediately() {
        let mut gain = Gain::new(1.0);
        let volume = gain.control();

        let first = gain
            .transform(create_f32_buffer(&[0.5, -0.5], 0))
            .unwrap()
            .into_single()
            .unwrap();
        assert_eq!(read_f32_samples(&first), vec![0.5, -0.5]);

        volume.set_factor(2.0);

        let second = gain
            .transform(create_f32_buffer(&[0.5, -0.5], 1))
            .unwrap()
            .into_single()
            .unwrap();
        assert_eq!(read_f32_samples(&second), vec![1.0, -1.0]);
    }

    #[test]
    fn control_clones_share_state() {
        let gain = Gain::new(1.0);
        let a = gain.control();
        let b = a.clone();

        b.set_factor(0.25);

        assert!((a.factor() - 0.25).abs() < f32::EPSILON);
        assert!((gain.factor() - 0.25).abs() < f32::EPSILON);
    }

    #[test]
    fn control_reports_the_current_gain() {
        let gain = Gain::new(0.5);
        let volume = gain.control();
        assert!((volume.factor() - 0.5).abs() < f32::EPSILON);

        // The element's own setter is visible through the handle, and back.
        gain.set_factor(2.0);
        assert!((volume.factor() - 2.0).abs() < f32::EPSILON);
    }

    #[test]
    fn set_db_matches_the_linear_conversion() {
        let gain = Gain::new(1.0);
        let volume = gain.control();

        volume.set_db(-6.0);
        assert!((volume.factor() - 0.5).abs() < 0.02);
        assert!((volume.db() + 6.0).abs() < 0.05);

        volume.set_db(0.0);
        assert!((volume.factor() - 1.0).abs() < 0.001);
    }

    #[test]
    fn muting_through_the_handle_has_no_finite_db() {
        let gain = Gain::new(1.0);
        let volume = gain.control();
        volume.set_factor(0.0);
        assert_eq!(volume.db(), f32::NEG_INFINITY);
    }

    #[test]
    fn controllable_and_inherent_control_agree() {
        use crate::control::Controllable;

        let gain = Gain::new(1.0);
        let inherent = Gain::control(&gain);
        let via_trait = Controllable::control(&gain);

        via_trait.set_factor(0.75);
        assert!((inherent.factor() - 0.75).abs() < f32::EPSILON);
    }
}
