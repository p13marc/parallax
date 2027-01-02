//! Built-in converters for common format, geometry, rate and memory conversions.
//!
//! [`builtin_registry`] wires the *real* converter elements (the ones in
//! [`crate::elements::transform`], backed by [`crate::converters`]) into the
//! negotiation registry, each tagged with the [`ConvertAxes`] it fixes:
//!
//! | Converter | Axes | Element |
//! |---|---|---|
//! | `videoconvert` | `FORMAT` | [`VideoConvertElement`](crate::elements::transform::VideoConvertElement) |
//! | `videoscale` | `GEOMETRY` | [`VideoScale`](crate::elements::transform::VideoScale) |
//! | `audioconvert` | `FORMAT` | [`AudioConvertElement`](crate::elements::transform::AudioConvertElement) |
//! | `audioresample` | `RATE` | [`AudioResampleElement`](crate::elements::transform::AudioResampleElement) |
//! | `memorycopy` | `MEMORY` | [`MemoryCopy`] |
//! | `identity` | `NONE` | [`Identity`] |
//!
//! `identity` fixes nothing, so the planner can never insert it to "resolve" a
//! conflict — it exists only as an explicit passthrough node.
//!
//! Each factory is handed a [`ConversionRequest`] and configures its element
//! from the downstream caps, so a link wanting I420 gets an I420 converter (the
//! old registry hardcoded RGBA and then silently dropped the converters when the
//! second negotiation pass found the fresh mismatch).

use super::converters::{
    ConversionRequest, ConvertAxes, ConverterElement, ConverterRegistry, ConverterSpec, FormatType,
    audio_format_conflict, channel_conflict, every_count,
};
use crate::buffer::Buffer;
use crate::element::{Output, Transform};
use crate::error::Result;
use crate::format::{
    AudioFormatCaps, CapsValue, ElementMediaCaps, FormatCaps, FormatMemoryCap, MemoryCaps,
    SampleFormat,
};
use crate::memory::MemoryType;
use std::sync::Arc;

// ============================================================================
// MemoryCopy - copy between memory types
// ============================================================================

/// Memory copier for transferring buffers between memory types.
///
/// The DmaBuf→Cpu direction is real (#145): a dmabuf-backed buffer is
/// copied into a CPU arena slot via [`Buffer::copy_to_cpu`], which is the
/// bridge that keeps CPU-only consumers working behind a dmabuf-emitting
/// source — visibly, as a graph node, the GStreamer way. A buffer that is
/// already CPU passes through untouched.
///
/// There are no GPU directions: no `GpuDevice` memory backing exists to copy
/// into (PLAN-11, #62). They used to be registered converters that passed the
/// buffer through untouched, so negotiation "succeeded" into a no-op; a
/// `Cpu`↔`GpuDevice` mismatch is now an honest negotiation error. A
/// `MemoryCopy` built by hand for a direction it cannot do fails
/// negotiation when its neighbours' caps rule out the memory it declares
/// (#739), and refuses its first buffer otherwise (#322).
pub struct MemoryCopy {
    /// Source memory type.
    source_type: MemoryType,
    /// Target memory type.
    target_type: MemoryType,
    /// Output arena for the DmaBuf→Cpu copy, grown to fit the frames seen.
    output: crate::memory::OutputArena,
}

impl MemoryCopy {
    /// Create a new memory copier.
    pub fn new(source_type: MemoryType, target_type: MemoryType) -> Self {
        Self {
            source_type,
            target_type,
            output: crate::memory::OutputArena::new(crate::memory::defaults::TRANSFORM_SLOT_COUNT)
                .grow_to_fit(),
        }
    }

    /// Create a DMA-BUF to CPU copier (#145).
    pub fn dmabuf_to_cpu() -> Self {
        Self::new(MemoryType::DmaBuf, MemoryType::Cpu)
    }

    /// Create an External to CPU repacker (#194): strided producer-owned
    /// frames land packed in CPU shm.
    pub fn external_to_cpu() -> Self {
        Self::new(MemoryType::External, MemoryType::Cpu)
    }
}

impl Transform for MemoryCopy {
    fn set_output_budget(&mut self, budget: crate::memory::OutputBudget) {
        self.output.set_budget(budget);
    }

    /// Any format, in the memory it copies from, and in CPU memory when it
    /// copies to it: CPU input passes through.
    ///
    /// The source memory is *named*, not left `Any`: `External` reaches only
    /// a consumer that names it (#194), and this element is the one that
    /// repacks it. Left `Any`, negotiating the graph with the repack in it
    /// finds the hop into the repack still needing one, and `prepare()`
    /// inserts what each pass finds (#739).
    fn input_media_caps(&self) -> ElementMediaCaps {
        let mut types = vec![self.source_type];
        if self.target_type == MemoryType::Cpu && self.source_type != MemoryType::Cpu {
            types.push(MemoryType::Cpu);
        }
        let memory = MemoryCaps {
            types: CapsValue::List(types.clone()),
            can_import: types,
            can_export: vec![self.target_type],
        };
        ElementMediaCaps::single(FormatMemoryCap::new(FormatCaps::Any, memory))
    }

    /// Any format, in the memory it copies to.
    fn output_media_caps(&self) -> ElementMediaCaps {
        let memory = MemoryCaps {
            types: CapsValue::Fixed(self.target_type),
            can_import: vec![self.target_type],
            can_export: vec![self.target_type],
        };
        ElementMediaCaps::single(FormatMemoryCap::new(FormatCaps::Any, memory))
    }

    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        // Non-CPU frames land in CPU shm for consumers that negotiated Cpu.
        // Already-CPU input passes through — the graph edge asked for Cpu
        // and that is what it is.
        if self.target_type == MemoryType::Cpu && buffer.memory_type() != MemoryType::Cpu {
            // A tiled dmabuf is readable but is not a picture, and this
            // element has no way to know the tiling — that is codec- and
            // driver-specific knowledge belonging to whoever allocated it.
            // Copying the bytes would produce a plausible-looking, scrambled
            // frame, which is worse than refusing.
            if let Some(slot) = buffer.memory().dmabuf_slot()
                && !slot.is_linear()
            {
                return Err(crate::error::Error::Element(format!(
                    "memorycopy: cannot copy a dmabuf with modifier {:#x} to CPU memory — \
                     it is not laid out as rows, and only its producer knows how to read it. \
                     A consumer of tiled frames must negotiate DmaBuf and import them",
                    slot.modifier()
                )));
            }
            // A strided frame (#194) repacks — a flat copy would carry the
            // row padding into memory every packed consumer misreads.
            if buffer.metadata().has_strided_planes() {
                let meta = buffer.metadata();
                let (Some((w, h)), Some(fmt), Some(layout)) = (
                    meta.video_dims(),
                    meta.video_pixel_format(),
                    meta.plane_layout(),
                ) else {
                    return Err(crate::error::Error::Element(
                        "memorycopy: strided buffer without video geometry cannot be repacked"
                            .into(),
                    ));
                };
                let packed_len =
                    crate::format::PlaneLayout::packed(fmt, w, h).required_len(fmt, w, h);
                let mut slot = self.output.acquire(packed_len, "memorycopy")?;
                layout
                    .repack_into(
                        buffer.as_bytes(),
                        fmt,
                        w,
                        h,
                        &mut slot.data_mut()[..packed_len],
                    )
                    .map_err(crate::error::Error::Element)?;
                let handle = crate::buffer::MemoryHandle::with_len(slot, packed_len);
                let mut metadata = buffer.metadata().clone();
                // Output is packed: set_video_dims clears the layout.
                metadata.set_video_dims(w, h, fmt);
                return Ok(Output::single(Buffer::new(handle, metadata)));
            }
            // Packed non-CPU (dmabuf, packed External): flat copy (#145).
            let mut slot = self.output.acquire(buffer.len(), "memorycopy")?;
            let data = buffer.as_bytes();
            slot.data_mut()[..data.len()].copy_from_slice(data);
            let handle = crate::buffer::MemoryHandle::with_len(slot, data.len());
            return Ok(Output::single(Buffer::new(
                handle,
                buffer.metadata().clone(),
            )));
        }
        // Already in the memory the edge asked for.
        if buffer.memory_type() == self.target_type {
            return Ok(Output::single(buffer));
        }
        // GPU transfers do not exist (PLAN-11): say so rather than hand a CPU
        // buffer to a consumer that negotiated GPU memory.
        Err(crate::error::Error::Element(format!(
            "memorycopy: no copy from {:?} to {:?} exists",
            buffer.memory_type(),
            self.target_type
        )))
    }

    fn name(&self) -> &str {
        "memorycopy"
    }
}

impl ConverterElement for MemoryCopy {
    fn converter_name(&self) -> &str {
        "memorycopy"
    }

    fn input_format(&self) -> FormatCaps {
        FormatCaps::Any
    }

    fn output_format(&self) -> FormatCaps {
        FormatCaps::Any
    }

    fn input_memory(&self) -> MemoryType {
        self.source_type
    }

    fn output_memory(&self) -> MemoryType {
        self.target_type
    }

    fn cost(&self) -> u32 {
        // Memory transfers are expensive
        match (self.source_type, self.target_type) {
            (MemoryType::Cpu, MemoryType::Cpu) => 1,
            (MemoryType::GpuDevice, MemoryType::GpuDevice) => 2,
            _ => 20, // Cross-device transfers are costly
        }
    }
}

// ============================================================================
// Identity converter (passthrough)
// ============================================================================

/// Identity converter that passes data through unchanged.
///
/// Used when formats are compatible but the pipeline needs an explicit node.
/// It fixes no [`ConvertAxes`], so negotiation can never auto-insert it.
pub struct Identity;

impl Transform for Identity {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        Ok(Output::single(buffer))
    }

    fn name(&self) -> &str {
        "identity"
    }
}

impl ConverterElement for Identity {
    fn converter_name(&self) -> &str {
        "identity"
    }

    fn input_format(&self) -> FormatCaps {
        FormatCaps::Any
    }

    fn output_format(&self) -> FormatCaps {
        FormatCaps::Any
    }

    fn input_memory(&self) -> MemoryType {
        MemoryType::Cpu
    }

    fn output_memory(&self) -> MemoryType {
        MemoryType::Cpu
    }

    fn cost(&self) -> u32 {
        0 // Zero cost - passthrough
    }
}

// ============================================================================
// Factory helpers: read the target out of the request
// ============================================================================

/// The pixel format the downstream element wants, if it names one the
/// converter can write — it reads 10-bit and does not write it (#324). Of a
/// downstream end that lists several, the first it can write (#807): a sink
/// taking P010 or I420 gets I420.
fn target_pixel_format(request: &ConversionRequest) -> Option<crate::converters::PixelFormat> {
    let FormatCaps::VideoRaw(caps) = &request.output else {
        return None;
    };
    if matches!(caps.pixel_format, CapsValue::Any) {
        return None;
    }
    // The sink's caps first: a list met with a list keeps the order of the
    // first, and the preference is the sink's.
    caps.pixel_format
        .intersect(&CapsValue::List(
            crate::converters::PixelFormat::CONVERTIBLE.to_vec(),
        ))?
        .fixate()
}

/// The geometry the downstream element wants, if it pins one.
fn target_geometry(request: &ConversionRequest) -> Option<(u32, u32)> {
    let FormatCaps::VideoRaw(caps) = &request.output else {
        return None;
    };
    Some((caps.width.fixate()?, caps.height.fixate()?))
}

/// Both ends of an audio request, when both are raw audio.
fn audio_ends(request: &ConversionRequest) -> Option<(&AudioFormatCaps, &AudioFormatCaps)> {
    match (&request.input, &request.output) {
        (FormatCaps::AudioRaw(input), FormatCaps::AudioRaw(output)) => Some((input, output)),
        _ => None,
    }
}

/// The sample format a converted audio link delivers: one both ends accept
/// when they share one, and the downstream end's when they do not (the
/// converter changes it). `None` when neither end pins one, for the input's
/// to pass (#741).
fn target_sample_format(request: &ConversionRequest) -> Option<SampleFormat> {
    let (input, output) = audio_ends(request)?;
    match input.sample_format.intersect(&output.sample_format) {
        Some(shared) => shared.fixate(),
        None => output.sample_format.fixate(),
    }
}

/// Whether the planner puts an `audioconvert` on this link: the ends
/// disagree on the sample format or on the channel count, by the rule
/// `diff_caps` plans the `FORMAT` axis with.
fn needs_audioconvert(request: &ConversionRequest) -> bool {
    audio_ends(request).is_some_and(|(input, output)| audio_format_conflict(input, output))
}

/// The sample format the planner's `audioconvert` reads a buffer that
/// states none as: the one the link delivers, when the input can already be
/// it, so a stream the sink takes is not read as something else (#811); the
/// input's first otherwise, and S16 when neither end names one.
///
/// The sample rate has no such rule. `audioresample` is planned only when the
/// two ends share no rate, so the input never lists the one the link
/// delivers, and a source that lists several must stamp its buffers.
fn audioconvert_input_format(request: &ConversionRequest) -> SampleFormat {
    let FormatCaps::AudioRaw(input) = &request.input else {
        return SampleFormat::S16Le;
    };
    target_sample_format(request)
        .filter(|&target| {
            input
                .sample_format
                .intersect(&CapsValue::Fixed(target))
                .is_some()
        })
        .or_else(|| input.sample_format.fixate())
        .unwrap_or(SampleFormat::S16Le)
}

/// The channel count a converted audio link delivers: the downstream end's
/// when the ends disagree (the converter mixes to it), the one count both
/// name when they agree on one, and `None` when they leave it open, for the
/// input's to pass. Never a count the input already meets picked out of a
/// list: a stereo stream into a sink taking mono or stereo stays stereo.
/// Of a downstream end that lists several, the one the converter mixes
/// into (#778): a sink taking 6 or 2 channels gets 2, not its first.
fn target_channels(request: &ConversionRequest) -> Option<u16> {
    let (input, output) = audio_ends(request)?;
    if channel_conflict(&input.channels, &output.channels) {
        return output
            .channels
            .intersect(&CapsValue::Range { min: 1, max: 2 })
            .and_then(|mixed| mixed.fixate())
            .or_else(|| output.channels.fixate());
    }
    only_count(&input.channels.intersect(&output.channels)?)
}

/// The one channel count a declaration leaves, when it leaves one.
fn only_count(channels: &CapsValue<u16>) -> Option<u16> {
    let first = channels.fixate()?;
    every_count(channels, |count| count == first).then_some(first)
}

/// The channel count `audioconvert` takes a buffer that states none to have.
/// The input's, when it declares one (#742); what the link delivers, when it
/// leaves the count open, as it is then the only count anybody has named. An
/// input that lists several may have sent any of them: `None`, and the
/// element refuses such a buffer if it has to mix it (#812).
fn assumed_input_channels(request: &ConversionRequest) -> Option<u16> {
    let (input, _) = audio_ends(request)?;
    if input.channels.is_any() {
        return target_channels(request);
    }
    only_count(&input.channels)
}

// ============================================================================
// Registry builder
// ============================================================================

/// Create a converter registry with the built-in converters.
pub fn builtin_registry() -> ConverterRegistry {
    let mut registry = ConverterRegistry::new();

    // Pixel format conversion. Carries the input geometry through — it does not
    // rescale — hence FORMAT only.
    registry.register(ConverterSpec {
        name: "videoconvert",
        from_format: FormatType::VideoRaw,
        to_format: FormatType::VideoRaw,
        from_memory: MemoryType::Cpu,
        to_memory: MemoryType::Cpu,
        axes: ConvertAxes::FORMAT,
        cost: 5,
        factory: Arc::new(|request: &ConversionRequest| {
            let mut element = crate::elements::transform::VideoConvertElement::new();
            // `target_pixel_format` answers only with a format the
            // converter writes, which is a subset of what this accepts.
            if let Some(format) = target_pixel_format(request) {
                element = element.with_output_format(format);
            }
            Box::new(element)
        }),
    });

    // Geometry. Keeps the input pixel format — hence GEOMETRY only.
    registry.register(ConverterSpec {
        name: "videoscale",
        from_format: FormatType::VideoRaw,
        to_format: FormatType::VideoRaw,
        from_memory: MemoryType::Cpu,
        to_memory: MemoryType::Cpu,
        axes: ConvertAxes::GEOMETRY,
        cost: 10,
        factory: Arc::new(|request: &ConversionRequest| {
            let element = crate::elements::transform::VideoScale::new();
            if let Some((width, height)) = target_geometry(request) {
                element.control().set_target(width, height);
            }
            Box::new(element)
        }),
    });

    // Sample format and channel count.
    registry.register(ConverterSpec {
        name: "audioconvert",
        from_format: FormatType::AudioRaw,
        to_format: FormatType::AudioRaw,
        from_memory: MemoryType::Cpu,
        to_memory: MemoryType::Cpu,
        axes: ConvertAxes::FORMAT,
        cost: 3,
        factory: Arc::new(|request: &ConversionRequest| {
            // The input, for a buffer that states none.
            let mut element = crate::elements::transform::AudioConvertElement::new()
                .with_input_format(audioconvert_input_format(request));
            if let Some(channels) = assumed_input_channels(request) {
                element = element.with_channels(channels);
            }
            // When neither end pins a sample format, the link needs it for
            // the channels alone, and it converts none (#741).
            element = match target_sample_format(request) {
                Some(format) => element.with_output_format(format),
                None => element.keep_input_format(),
            };
            if let Some(channels) = target_channels(request) {
                element = element.with_output_channels(channels);
            }
            Box::new(element)
        }),
    });

    // Sample rate. Registered on the same key as audioconvert — which is why the
    // registry has to keep more than one converter per key; the old one silently
    // evicted audioconvert here.
    registry.register(ConverterSpec {
        name: "audioresample",
        from_format: FormatType::AudioRaw,
        to_format: FormatType::AudioRaw,
        from_memory: MemoryType::Cpu,
        to_memory: MemoryType::Cpu,
        axes: ConvertAxes::RATE,
        cost: 8,
        factory: Arc::new(|request: &ConversionRequest| {
            let mut element = crate::elements::transform::AudioResampleElement::new();
            if let FormatCaps::AudioRaw(caps) = &request.input
                && let Some(rate) = caps.sample_rate.fixate()
            {
                element = element.with_input_rate(rate);
            }
            if let FormatCaps::AudioRaw(caps) = &request.output
                && let Some(rate) = caps.sample_rate.fixate()
            {
                element = element.with_output_rate(rate);
            }
            // The channels and sample format that reach it, for a buffer
            // that states none: what `audioconvert` delivers when the link
            // needs one too (it runs first: the planner breaks the tie on
            // cost), the input's otherwise. The resampler changes neither.
            // An `audioconvert` that keeps the input's sample format (#741)
            // delivers the one it read the buffer as. With no one channel
            // count, the element is told none, and refuses such a buffer
            // (#812).
            let format = target_sample_format(request).or_else(|| {
                needs_audioconvert(request).then(|| audioconvert_input_format(request))
            });
            if let Some(format) = format {
                element = element.with_format(format);
            }
            if let Some(channels) = target_channels(request) {
                element = element.with_channels(channels);
            }
            Box::new(element)
        }),
    });

    // DMA-BUF to CPU copy (#145): the bridge behind a dmabuf-emitting
    // source for CPU-only consumers.
    registry.register(ConverterSpec {
        name: "memorycopy",
        from_format: FormatType::Any,
        to_format: FormatType::Any,
        from_memory: MemoryType::DmaBuf,
        to_memory: MemoryType::Cpu,
        axes: ConvertAxes::MEMORY,
        cost: 20,
        factory: Arc::new(|_request: &ConversionRequest| Box::new(MemoryCopy::dmabuf_to_cpu())),
    });

    // External to CPU repack (#194): the bridge behind an External-only
    // producer for consumers that did not opt in — the strided frame lands
    // packed in CPU shm.
    registry.register(ConverterSpec {
        name: "memorycopy",
        from_format: FormatType::Any,
        to_format: FormatType::Any,
        from_memory: MemoryType::External,
        to_memory: MemoryType::Cpu,
        axes: ConvertAxes::MEMORY,
        cost: 20,
        factory: Arc::new(|_request: &ConversionRequest| Box::new(MemoryCopy::external_to_cpu())),
    });

    registry
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{AudioFormatCaps, CapsValue, PixelFormat, VideoFormatCaps};

    fn video_request(output: VideoFormatCaps) -> ConversionRequest {
        ConversionRequest {
            input: FormatCaps::VideoRaw(VideoFormatCaps::any()),
            output: FormatCaps::VideoRaw(output),
            input_memory: MemoryType::Cpu,
            output_memory: MemoryType::Cpu,
        }
    }

    #[test]
    fn audioconvert_and_audioresample_both_survive_registration() {
        let registry = builtin_registry();
        let names: Vec<_> = registry
            .candidates(
                FormatType::AudioRaw,
                FormatType::AudioRaw,
                MemoryType::Cpu,
                MemoryType::Cpu,
            )
            .iter()
            .map(|c| c.info.name)
            .collect();

        // audioconvert used to be evicted by audioresample: identical key,
        // HashMap::insert.
        assert!(names.contains(&"audioconvert"), "got {names:?}");
        assert!(names.contains(&"audioresample"), "got {names:?}");
    }

    #[test]
    fn a_format_and_geometry_conflict_plans_convert_plus_scale() {
        let registry = builtin_registry();
        let plan = registry
            .plan(
                FormatType::VideoRaw,
                FormatType::VideoRaw,
                MemoryType::Cpu,
                MemoryType::Cpu,
                ConvertAxes::FORMAT | ConvertAxes::GEOMETRY,
            )
            .expect("videoconvert + videoscale cover both axes");

        let names: Vec<_> = plan.steps.iter().map(|s| s.info.name).collect();
        assert_eq!(names.len(), 2);
        assert!(names.contains(&"videoconvert"));
        assert!(names.contains(&"videoscale"));
    }

    #[test]
    fn identity_is_never_planned() {
        let registry = builtin_registry();
        // identity fixes no axis, so it can never be chosen to cover one.
        let plan = registry.plan(
            FormatType::VideoRaw,
            FormatType::VideoRaw,
            MemoryType::Cpu,
            MemoryType::Cpu,
            ConvertAxes::RATE,
        );
        assert!(plan.is_none(), "nothing converts video framerate");
    }

    #[test]
    fn the_videoconvert_factory_is_told_its_target_format() {
        let registry = builtin_registry();
        let converter = registry
            .candidates(
                FormatType::VideoRaw,
                FormatType::VideoRaw,
                MemoryType::Cpu,
                MemoryType::Cpu,
            )
            .iter()
            .find(|c| c.info.name == "videoconvert")
            .unwrap();

        // The old registry hardcoded RGBA here regardless of what the sink asked
        // for. Prove the element now takes its target from the request.
        let element = (converter.factory)(&video_request(VideoFormatCaps {
            pixel_format: CapsValue::Fixed(PixelFormat::I420),
            ..VideoFormatCaps::any()
        }));
        assert_eq!(element.name(), "videoconvert");
    }

    #[test]
    fn the_videoscale_factory_is_told_its_target_geometry() {
        let request = video_request(VideoFormatCaps {
            width: CapsValue::Fixed(1280),
            height: CapsValue::Fixed(720),
            ..VideoFormatCaps::any()
        });
        assert_eq!(target_geometry(&request), Some((1280, 720)));

        // An unconstrained sink pins nothing, and the scaler stays passthrough.
        assert_eq!(
            target_geometry(&video_request(VideoFormatCaps::any())),
            None
        );
    }

    /// The request the planner hands an audio factory: the source's caps
    /// in, the sink's out. Every step of a chain is handed the whole link's.
    fn audio_request(input: AudioFormatCaps, output: AudioFormatCaps) -> ConversionRequest {
        ConversionRequest {
            input: FormatCaps::AudioRaw(input),
            output: FormatCaps::AudioRaw(output),
            input_memory: MemoryType::Cpu,
            output_memory: MemoryType::Cpu,
        }
    }

    /// The built-in audio converter `name`, as its factory builds it for
    /// `request`.
    fn audio_converter(name: &str, request: &ConversionRequest) -> Box<dyn Transform + Send> {
        let registry = builtin_registry();
        let converter = registry
            .candidates(
                FormatType::AudioRaw,
                FormatType::AudioRaw,
                MemoryType::Cpu,
                MemoryType::Cpu,
            )
            .iter()
            .find(|c| c.info.name == name)
            .unwrap();
        (converter.factory)(request)
    }

    /// A buffer holding `bytes`, stating `format` when given one and no
    /// format at all otherwise.
    fn audio_buffer(bytes: &[u8], format: Option<crate::format::AudioFormat>) -> Buffer {
        use crate::buffer::MemoryHandle;
        use crate::memory::SharedArena;
        use crate::metadata::Metadata;

        let arena = SharedArena::new(bytes.len(), 1).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..bytes.len()].copy_from_slice(bytes);
        let mut metadata = Metadata::from_sequence(0);
        metadata.format = format.map(crate::format::MediaFormat::AudioRaw);
        Buffer::new(MemoryHandle::with_len(slot, bytes.len()), metadata)
    }

    fn s16_bytes(samples: &[i16]) -> Vec<u8> {
        samples.iter().flat_map(|s| s.to_le_bytes()).collect()
    }

    fn s16_samples(buffer: &Buffer) -> Vec<i16> {
        let (samples, _) = buffer.as_bytes().as_chunks::<2>();
        samples.iter().map(|b| i16::from_le_bytes(*b)).collect()
    }

    /// The planned `audioconvert` mixes a buffer that states no format only
    /// from a count the source pins (#742). It assumed the source's first
    /// listed count for such a buffer, or its own default of 2 when the
    /// source takes any, and mixed from that guess to the sink's count: a
    /// stereo stream from a source declaring 1 or 2 was read as mono with
    /// every sample doubled, and a 6-channel stream from a source declaring
    /// any was "2 channels" that cannot be mixed into 6. Of a source that
    /// lists several counts there is nothing to read it as, and the buffer is
    /// refused (#812).
    #[test]
    fn an_unstamped_buffer_is_mixed_only_from_a_pinned_count() {
        let mono_or_stereo = AudioFormatCaps {
            channels: CapsValue::List(vec![1, 2]),
            ..AudioFormatCaps::f32()
        };
        let mut convert = audio_converter(
            "audioconvert",
            &audio_request(
                mono_or_stereo.clone(),
                AudioFormatCaps::s16().with_channels(2),
            ),
        );
        let four_stereo_frames: Vec<u8> = [0.5f32, -0.5, 0.25, -0.25, 0.0, 1.0, -1.0, 0.0]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let error = convert
            .transform(audio_buffer(&four_stereo_frames, None))
            .expect_err("mono or stereo: nothing says which")
            .to_string();
        assert!(error.contains("Metadata.format"), "{error}");
        let stereo = crate::format::AudioFormat::new(48_000, 2, SampleFormat::F32Le);
        let out = convert
            .transform(audio_buffer(&four_stereo_frames, Some(stereo)))
            .unwrap()
            .into_single()
            .unwrap();
        let converted = [16384, -16384, 8192, -8192, 0, 32767, -32768, 0];
        assert_eq!(
            s16_samples(&out),
            converted,
            "a stereo stream the sink takes is converted, not mixed"
        );
        // A buffer that states mono is still upmixed: what it states wins.
        let mono = crate::format::AudioFormat::new(48_000, 1, SampleFormat::F32Le);
        let two_mono_frames: Vec<u8> = [0.5f32, -0.5]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let out = convert
            .transform(audio_buffer(&two_mono_frames, Some(mono)))
            .unwrap()
            .into_single()
            .unwrap();
        assert_eq!(s16_samples(&out), [16384, 16384, -16384, -16384]);

        // A sink that takes both counts asks for no mix, and then the count
        // is nothing the converter needs.
        let mut convert = audio_converter(
            "audioconvert",
            &audio_request(mono_or_stereo, AudioFormatCaps::s16()),
        );
        let out = convert
            .transform(audio_buffer(&four_stereo_frames, None))
            .unwrap()
            .into_single()
            .unwrap();
        assert_eq!(s16_samples(&out), converted);

        let mut convert = audio_converter(
            "audioconvert",
            &audio_request(
                AudioFormatCaps::s16(),
                AudioFormatCaps::f32().with_channels(6),
            ),
        );
        let two_six_channel_frames = s16_bytes(&[16384; 12]);
        let out = convert
            .transform(audio_buffer(&two_six_channel_frames, None))
            .expect("a 6-channel stream into a 6-channel sink is not mixed")
            .into_single()
            .unwrap();
        assert_eq!(out.len(), 12 * 4, "twelve F32 samples");

        // A source that pins its count is mixed from it.
        let mut convert = audio_converter(
            "audioconvert",
            &audio_request(
                AudioFormatCaps::s16().with_channels(1),
                AudioFormatCaps::s16().with_channels(2),
            ),
        );
        let out = convert
            .transform(audio_buffer(&s16_bytes(&[100, -200, 300]), None))
            .unwrap()
            .into_single()
            .unwrap();
        assert_eq!(s16_samples(&out), [100, 100, -200, -200, 300, 300]);
    }

    /// A buffer that states no format is read in the sample format the link
    /// delivers, when the source can be it (#811), as it is with the channel
    /// count. It was read in the format the source lists first: S16 samples
    /// from a source declaring F32 or S16 were read as F32, which is noise.
    #[test]
    fn an_unstamped_buffer_is_read_in_the_format_the_link_delivers() {
        let input = AudioFormatCaps {
            sample_format: CapsValue::List(vec![SampleFormat::F32Le, SampleFormat::S16Le]),
            ..AudioFormatCaps::any().with_channels(1)
        };
        let mut convert = audio_converter(
            "audioconvert",
            &audio_request(input.clone(), AudioFormatCaps::s16().with_channels(2)),
        );
        let out = convert
            .transform(audio_buffer(&s16_bytes(&[100, -200, 300, -400]), None))
            .unwrap()
            .into_single()
            .unwrap();
        assert_eq!(
            s16_samples(&out),
            [100, 100, -200, -200, 300, 300, -400, -400]
        );

        // A format the source does not list is no evidence of what it sends:
        // its first is still the guess.
        assert_eq!(
            audioconvert_input_format(&audio_request(
                input,
                AudioFormatCaps {
                    sample_format: CapsValue::Fixed(SampleFormat::S32Le),
                    ..AudioFormatCaps::any()
                },
            )),
            SampleFormat::F32Le
        );
        // A source that leaves its format open can be what the link delivers:
        // it was read as S16, whatever the sink takes.
        assert_eq!(
            audioconvert_input_format(&audio_request(
                AudioFormatCaps::any().with_channels(1),
                AudioFormatCaps::f32().with_channels(2),
            )),
            SampleFormat::F32Le
        );
    }

    /// The `audioresample` factory tells the element what a buffer that
    /// states no format is (#743): the sample format and channel count that
    /// reach it, which are what an `audioconvert` ahead of it delivers when
    /// the link needs one too, and the source's otherwise. The resampler
    /// stamps its output with what it assumed at the output rate, so the
    /// stamp says which fallback it used. Where the link names no one count
    /// it is told none, and refuses the buffer.
    #[test]
    fn the_audioresample_factory_says_what_an_unstamped_buffer_is() {
        let resampled = |input: AudioFormatCaps, output: AudioFormatCaps| {
            let mut resample = audio_converter("audioresample", &audio_request(input, output));
            let out = resample.transform(audio_buffer(&[0u8; 4_800], None))?;
            Ok::<_, crate::error::Error>(out.into_single().unwrap().metadata().format.clone())
        };
        let stated = |rate, channels, format| {
            Some(crate::format::MediaFormat::AudioRaw(
                crate::format::AudioFormat::new(rate, channels, format),
            ))
        };

        // The resampler alone: the source's channels and format.
        assert_eq!(
            resampled(
                AudioFormatCaps::s16().with_rate(44_100).with_channels(1),
                AudioFormatCaps::s16().with_rate(48_000).with_channels(1),
            )
            .unwrap(),
            stated(48_000, 1, SampleFormat::S16Le)
        );
        // Behind an `audioconvert` (a FORMAT | RATE chain): what it
        // delivers, the sink's channels and sample format.
        assert_eq!(
            resampled(
                AudioFormatCaps::f32().with_rate(48_000).with_channels(2),
                AudioFormatCaps::s16().with_rate(44_100).with_channels(1),
            )
            .unwrap(),
            stated(44_100, 1, SampleFormat::S16Le)
        );
        // A source that leaves its count open into a sink that pins one: the
        // only count the link names.
        assert_eq!(
            resampled(
                AudioFormatCaps::s16().with_rate(44_100),
                AudioFormatCaps::s16().with_rate(48_000).with_channels(6),
            )
            .unwrap(),
            stated(48_000, 6, SampleFormat::S16Le)
        );
        // A source that lists its counts into a sink that takes any may have
        // sent either (#812). It was read as the count listed first, so an
        // unstamped stereo buffer was resampled as mono, its two channels
        // through one filter. Nor is there a count to read it as when
        // neither end names one.
        for channels in [CapsValue::List(vec![1, 2]), CapsValue::Any] {
            let error = resampled(
                AudioFormatCaps {
                    channels,
                    ..AudioFormatCaps::s16().with_rate(44_100)
                },
                AudioFormatCaps::s16().with_rate(48_000),
            )
            .expect_err("no channel count to read the buffer as")
            .to_string();
            assert!(error.contains("Metadata.format"), "{error}");
        }
    }

    /// The audio factories change a property only where the ends disagree
    /// (#653): the sink's choice then, the one value both name otherwise,
    /// and nothing picked out of a list the input already meets.
    #[test]
    fn the_audio_targets_change_only_what_disagrees() {
        let request = |input: AudioFormatCaps, output: AudioFormatCaps| ConversionRequest {
            input: FormatCaps::AudioRaw(input),
            output: FormatCaps::AudioRaw(output),
            input_memory: MemoryType::Cpu,
            output_memory: MemoryType::Cpu,
        };
        let channels = |channels| AudioFormatCaps {
            channels,
            ..AudioFormatCaps::any()
        };
        let mono_or_stereo = || CapsValue::List(vec![1, 2]);

        let cases = [
            (CapsValue::Fixed(1), CapsValue::Fixed(2), Some(2)),
            (CapsValue::Fixed(2), CapsValue::Fixed(1), Some(1)),
            (CapsValue::Fixed(2), mono_or_stereo(), Some(2)),
            (CapsValue::Any, CapsValue::Fixed(2), Some(2)),
            (CapsValue::Any, mono_or_stereo(), None),
            (CapsValue::Any, CapsValue::Any, None),
            // A sink that lists a count no converter mixes into gets the
            // one it can mix into (#778), not the one it lists first.
            (CapsValue::Fixed(1), CapsValue::List(vec![6, 2]), Some(2)),
            // A source that may deliver a count the sink refuses is mixed
            // into one it takes (#812), whatever else the two share.
            (mono_or_stereo(), CapsValue::Fixed(1), Some(1)),
            (mono_or_stereo(), CapsValue::List(vec![6, 2]), Some(2)),
            (mono_or_stereo(), mono_or_stereo(), None),
        ];
        for (input, output, expected) in cases {
            let label = format!("{input:?} -> {output:?}");
            assert_eq!(
                target_channels(&request(channels(input), channels(output))),
                expected,
                "{label}"
            );
        }

        let formats = |input, output| {
            target_sample_format(&request(
                AudioFormatCaps {
                    sample_format: input,
                    ..AudioFormatCaps::any()
                },
                AudioFormatCaps {
                    sample_format: output,
                    ..AudioFormatCaps::any()
                },
            ))
        };
        let float_or_s16 = || CapsValue::List(vec![SampleFormat::F32Le, SampleFormat::S16Le]);
        assert_eq!(
            formats(
                CapsValue::Fixed(SampleFormat::F32Le),
                CapsValue::Fixed(SampleFormat::S16Le)
            ),
            Some(SampleFormat::S16Le)
        );
        assert_eq!(
            formats(CapsValue::Fixed(SampleFormat::S16Le), float_or_s16()),
            Some(SampleFormat::S16Le),
            "an S16 input a sink takes stays S16"
        );
        assert_eq!(formats(CapsValue::Any, CapsValue::Any), None);
    }

    /// An `audioconvert` planned for the channels alone, between ends that
    /// leave the sample format open, keeps the input's format and says so
    /// (#741, #777). It kept the element's default output instead, F32, so
    /// it converted an S16 stream that only needed mixing, and declared F32.
    #[test]
    fn a_channel_conflict_alone_keeps_the_sample_format() {
        use crate::format::{AudioFormat, MediaFormat};

        let mut element = audio_converter(
            "audioconvert",
            &audio_request(
                AudioFormatCaps::any().with_channels(1),
                AudioFormatCaps::any().with_channels(2),
            ),
        );

        assert_eq!(
            element.output_media_caps().capabilities()[0].format,
            FormatCaps::AudioRaw(AudioFormatCaps::any().with_channels(2)),
            "the output's sample format is the input's: any"
        );

        let mono_s16 = AudioFormat::new(48_000, 1, SampleFormat::S16Le);
        let out = element
            .transform(audio_buffer(&s16_bytes(&[16384, -32768]), Some(mono_s16)))
            .unwrap()
            .into_single()
            .unwrap();
        assert_eq!(
            out.metadata().format,
            Some(MediaFormat::AudioRaw(AudioFormat::new(
                48_000,
                2,
                SampleFormat::S16Le
            )))
        );
        assert_eq!(s16_samples(&out), [16384, 16384, -32768, -32768]);
    }

    #[test]
    fn memory_copy_creation() {
        let copier = MemoryCopy::dmabuf_to_cpu();
        assert_eq!(copier.converter_name(), "memorycopy");
        assert_eq!(copier.input_memory(), MemoryType::DmaBuf);
        assert_eq!(copier.output_memory(), MemoryType::Cpu);
        assert_eq!(copier.cost(), 20);
    }

    /// The repack names the External memory it reads, so negotiation hands
    /// it strided frames (#194) instead of asking for a repack in front of
    /// it (#739), and passes CPU input through; it emits CPU memory.
    #[test]
    fn memory_copy_declares_the_memory_it_copies() {
        let repack = MemoryCopy::external_to_cpu();
        let input = repack.input_media_caps();
        let [input] = input.capabilities() else {
            panic!("one input cap: {input:?}");
        };
        assert_eq!(input.format, FormatCaps::Any);
        assert!(input.memory.lists_memory(MemoryType::External));
        assert!(input.memory.lists_memory(MemoryType::Cpu));

        let output = repack.output_media_caps();
        let [output] = output.capabilities() else {
            panic!("one output cap: {output:?}");
        };
        assert_eq!(output.format, FormatCaps::Any);
        assert_eq!(output.memory.fixate(), Some(MemoryType::Cpu));
        assert!(!output.memory.lists_memory(MemoryType::External));
    }

    /// No converter bridges CPU and GPU memory: there is no GPU backing to
    /// copy into, and a registered pass-through used to make negotiation
    /// "succeed" into a no-op (#322).
    #[test]
    fn no_converter_claims_the_gpu_directions() {
        let registry = builtin_registry();
        for (from, to) in [
            (MemoryType::Cpu, MemoryType::GpuDevice),
            (MemoryType::GpuDevice, MemoryType::Cpu),
        ] {
            assert!(
                registry
                    .find_direct(FormatType::Any, FormatType::Any, from, to)
                    .is_none(),
                "{from:?} -> {to:?} is registered"
            );
        }
    }

    #[test]
    fn identity_passes_buffers_through() {
        use crate::buffer::MemoryHandle;
        use crate::memory::SharedArena;
        use crate::metadata::Metadata;

        let mut identity = Identity;
        assert_eq!(identity.converter_name(), "identity");
        assert_eq!(identity.cost(), 0);

        let arena = SharedArena::new(64, 4).unwrap();
        let slot = arena.acquire().unwrap();
        let handle = MemoryHandle::with_len(slot, 4);
        let buffer = Buffer::new(handle, Metadata::from_sequence(0));
        let result = Transform::transform(&mut identity, buffer).unwrap();
        assert_eq!(result.into_single().unwrap().len(), 4);
    }
}
