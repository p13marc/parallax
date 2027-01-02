//! Negotiation solver for pipeline caps.

use super::converters::{
    CapsConflict, ConversionRequest, ConversionStep, ConvertAxes, ConverterRegistry, FormatType,
    channel_conflict, conversion_target, diff_caps, every_count,
};
use super::error::NegotiationError;
use crate::format::{
    CapsValue, ElementMediaCaps, FormatCaps, FormatMemoryCap, MediaFormat, PixelFormat,
};
use crate::memory::MemoryType;
use std::collections::HashMap;

/// Result of caps negotiation.
#[derive(Debug, Default)]
pub struct NegotiationResult {
    /// Negotiated caps for each link (link_id -> negotiated caps).
    pub link_caps: HashMap<usize, LinkNegotiation>,
    /// Converters to insert.
    pub converters: Vec<ConverterInsertion>,
}

/// Negotiated caps for a single link.
#[derive(Debug, Clone)]
pub struct LinkNegotiation {
    /// Link identifier.
    pub link_id: usize,
    /// Negotiated media format.
    pub format: MediaFormat,
    /// Negotiated memory type.
    pub memory_type: MemoryType,
}

/// A chain of converters to splice into one link.
///
/// The chain covers **every** axis on which the two elements disagree; a plan
/// that could only cover some of them is a negotiation error instead, because a
/// partial chain would leave the pipeline running and wrong.
pub struct ConverterInsertion {
    /// Link where the chain should be inserted.
    pub link_id: usize,
    /// Converters, in the order they are spliced (upstream first).
    pub chain: Vec<ConversionStep>,
    /// What each converter is being asked to do — passed to its factory.
    pub request: ConversionRequest,
    /// Reason for insertion.
    pub reason: String,
    /// Total cost of the chain.
    pub cost: u32,
}

impl std::fmt::Debug for ConverterInsertion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConverterInsertion")
            .field("link_id", &self.link_id)
            .field(
                "chain",
                &self.chain.iter().map(|s| s.info.name).collect::<Vec<_>>(),
            )
            .field("reason", &self.reason)
            .field("cost", &self.cost)
            .finish_non_exhaustive()
    }
}

/// Fixated pixel count of a video cap, when it pins both dimensions.
fn pixel_count(caps: &FormatCaps) -> Option<u64> {
    let FormatCaps::VideoRaw(v) = caps else {
        return None;
    };
    Some(u64::from(v.width.fixate()?) * u64::from(v.height.fixate()?))
}

/// Order a conversion chain.
///
/// Scaling down before converting means the pixel-format conversion runs on
/// fewer pixels; scaling up after converting means the same. The dominant real
/// pipeline (a 1080p camera feeding a 720p encoder) is a downscale, so this is
/// worth roughly 2x on the hottest CPU path.
///
/// `scale_first` is that choice, and a downscale is not enough to make it:
/// see [`scaler_takes`].
fn order_chain(steps: Vec<ConversionStep>, scale_first: bool) -> Vec<ConversionStep> {
    let (geometry, rest): (Vec<_>, Vec<_>) = steps
        .into_iter()
        .partition(|s| s.info.axes.contains(ConvertAxes::GEOMETRY));

    if scale_first {
        geometry.into_iter().chain(rest).collect()
    } else {
        rest.into_iter().chain(geometry).collect()
    }
}

/// Element caps for negotiation.
///
/// Stores multiple format+memory combinations per pad, allowing the solver
/// to find the best matching format across all possibilities.
#[derive(Debug, Clone)]
pub struct ElementCaps {
    /// Element name.
    pub name: String,
    /// Caps for each sink (input) pad, keyed by pad name.
    pub sink_caps: HashMap<String, ElementMediaCaps>,
    /// Caps for each source (output) pad, keyed by pad name.
    pub source_caps: HashMap<String, ElementMediaCaps>,
}

impl ElementCaps {
    /// Create new element caps with the given name.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            sink_caps: HashMap::new(),
            source_caps: HashMap::new(),
        }
    }

    /// Declare a sink (input) pad: what it takes, in order of preference.
    /// One format+memory pair, or a list of them.
    pub fn add_sink_pad(&mut self, pad_name: impl Into<String>, caps: impl Into<ElementMediaCaps>) {
        self.sink_caps.insert(pad_name.into(), caps.into());
    }

    /// Declare a source (output) pad: what it gives, in order of preference.
    pub fn add_source_pad(
        &mut self,
        pad_name: impl Into<String>,
        caps: impl Into<ElementMediaCaps>,
    ) {
        self.source_caps.insert(pad_name.into(), caps.into());
    }
}

/// Link in the pipeline graph.
#[derive(Debug, Clone)]
pub struct LinkInfo {
    /// Link identifier.
    pub id: usize,
    /// Source element name.
    pub source_element: String,
    /// Source pad name.
    pub source_pad: String,
    /// Sink element name.
    pub sink_element: String,
    /// Sink pad name.
    pub sink_pad: String,
}

/// Solver for caps negotiation.
///
/// Takes element caps and link topology, finds compatible formats,
/// and optionally inserts converters.
pub struct NegotiationSolver {
    /// Element caps by name.
    elements: HashMap<String, ElementCaps>,
    /// Links in the pipeline.
    links: Vec<LinkInfo>,
    /// Converter registry for automatic conversion.
    converter_registry: Option<ConverterRegistry>,
}

impl NegotiationSolver {
    /// Create a new solver.
    pub fn new() -> Self {
        Self {
            elements: HashMap::new(),
            links: Vec::new(),
            converter_registry: None,
        }
    }

    /// Set the converter registry for automatic conversion insertion.
    pub fn with_converters(mut self, registry: ConverterRegistry) -> Self {
        self.converter_registry = Some(registry);
        self
    }

    /// Add an element with its caps.
    pub fn add_element(&mut self, caps: ElementCaps) {
        self.elements.insert(caps.name.clone(), caps);
    }

    /// Add a link between elements.
    pub fn add_link(&mut self, link: LinkInfo) {
        self.links.push(link);
    }

    /// Solve caps negotiation for all links.
    pub fn solve(&self) -> Result<NegotiationResult, NegotiationError> {
        let mut result = NegotiationResult::default();

        for link in &self.links {
            let link_result = self.negotiate_link(link)?;

            match link_result {
                LinkResult::Direct(negotiation) => {
                    result.link_caps.insert(link.id, negotiation);
                }
                LinkResult::NeedsConverter {
                    negotiation,
                    converter,
                } => {
                    result.link_caps.insert(link.id, negotiation);
                    result.converters.push(*converter);
                }
            }
        }

        Ok(result)
    }

    /// Negotiate a single link.
    ///
    /// This method iterates over all format+memory combinations from both
    /// source and sink, finding the first (highest preference) match.
    fn negotiate_link(&self, link: &LinkInfo) -> Result<LinkResult, NegotiationError> {
        // Get source and sink caps (multi-format)
        let source_caps = self.get_source_caps(link)?;
        let sink_caps = self.get_sink_caps(link)?;

        // Try direct intersection across all format+memory combinations, the
        // first (highest preference) match winning. Not
        // `ElementMediaCaps::intersect`: a source that lists channel counts
        // may deliver one of them the sink does not take (#812).
        let direct = source_caps
            .iter()
            .filter(|source| takes_every_count(source, &sink_caps))
            .find_map(|source| sink_caps.iter().find_map(|sink| source.intersect(sink)));
        if let Some(intersected) = direct {
            // Can negotiate directly - fixate the intersected format+memory
            // Use fixate_with_defaults() to handle Any/Any cases gracefully
            let format = intersected.format.fixate_with_defaults();
            let mut memory_type = intersected.memory.fixate().unwrap_or(MemoryType::Cpu);

            // Opt-in rule (#194): a memory type whose layout is
            // producer-defined (External) only fixates when the SINK names
            // it explicitly — `Caps::any()` consumers keep getting Cpu,
            // because a byte-reading element would silently misinterpret a
            // strided frame. When the intersection also permits Cpu the
            // link downgrades in place; an opt-in-ONLY producer against a
            // non-opting sink falls through to converter planning
            // (memorycopy's repack direction).
            let mut direct_ok = true;
            if memory_type.requires_explicit_optin() && !sink_caps.lists_memory(memory_type) {
                if intersected.memory.lists_memory(MemoryType::Cpu) {
                    memory_type = MemoryType::Cpu;
                } else {
                    direct_ok = false;
                }
            }

            if direct_ok {
                return Ok(LinkResult::Direct(LinkNegotiation {
                    link_id: link.id,
                    format,
                    memory_type,
                }));
            }
        }

        // No direct match: work out *which axes* disagree, then plan a chain of
        // converters that covers all of them. The first (highest-preference)
        // source/sink pair with a complete plan wins.
        if let Some(registry) = &self.converter_registry {
            for source_cap in source_caps.iter() {
                for sink_cap in sink_caps.iter() {
                    let Some(CapsConflict::Axes(needed)) = diff_caps(source_cap, sink_cap) else {
                        continue; // Incompatible media kinds: no converter can help
                    };
                    // `audioconvert` covers a channel conflict only between
                    // mono and stereo; 5.1 into stereo is `audiodownmix`'s,
                    // which nothing inserts. Planned anyway, the converter
                    // failed on its first buffer (#653's review): refuse it
                    // here, so `prepare()` says so. That includes a source
                    // that only *may* be mono or stereo (#778).
                    if !channels_mixable(source_cap, sink_cap) {
                        continue;
                    }
                    // The same for `videoconvert`, which writes fewer
                    // formats than it reads, and not each from every other:
                    // planned anyway, it emitted its default RGBA (#807) or
                    // failed on its first frame (#943).
                    if !pixels_convertible(source_cap, sink_cap) {
                        continue;
                    }

                    let mut source_memory = source_cap.memory.fixate().unwrap_or(MemoryType::Cpu);
                    let sink_memory = sink_cap.memory.fixate().unwrap_or(MemoryType::Cpu);

                    // Opt-in rule, converter-path symmetry (#194): don't
                    // ORIGINATE an opt-in memory type toward a sink cap
                    // that doesn't list it — plan from Cpu instead when
                    // the source can emit it (an [External, Cpu] producer
                    // packs itself; only an External-only producer keeps
                    // External here so the plan inserts the repack).
                    if source_memory.requires_explicit_optin()
                        && !sink_cap.memory.lists_memory(source_memory)
                        && source_cap.memory.lists_memory(MemoryType::Cpu)
                    {
                        source_memory = MemoryType::Cpu;
                    }

                    let Some(plan) = registry.plan(
                        FormatType::from(&source_cap.format),
                        FormatType::from(&sink_cap.format),
                        source_memory,
                        sink_memory,
                        needed,
                    ) else {
                        continue;
                    };

                    return Ok(LinkResult::NeedsConverter {
                        negotiation: LinkNegotiation {
                            link_id: link.id,
                            format: source_cap.format.fixate_with_defaults(),
                            memory_type: source_memory,
                        },
                        converter: Box::new(self.build_insertion(
                            link,
                            source_cap,
                            sink_cap,
                            plan,
                            needed,
                            source_memory,
                            sink_memory,
                        )),
                    });
                }
            }
        }

        // No direct match and no converter available
        // Collect all formats for error message
        let source_formats: Vec<_> = source_caps
            .iter()
            .map(|c| format!("{:?}", c.format))
            .collect();
        let sink_formats: Vec<_> = sink_caps
            .iter()
            .map(|c| format!("{:?}", c.format))
            .collect();
        let mut sink_formats = sink_formats.join(" | ");
        // The two lists overlap, which alone reads as a link that works.
        if source_caps.iter().any(|source| {
            sink_caps
                .iter()
                .any(|sink| source.intersect(sink).is_some())
                && !takes_every_count(source, &sink_caps)
        }) {
            sink_formats
                .push_str(" (not every channel count the upstream declares, and it may send any)");
        }

        Err(NegotiationError::no_common_format(
            &link.source_element,
            &link.sink_element,
            &source_formats.join(" | "),
            &sink_formats,
        ))
    }

    /// Turn a [`ConversionPlan`](super::converters::ConversionPlan) into an
    /// ordered, instantiable [`ConverterInsertion`].
    #[allow(clippy::too_many_arguments)]
    fn build_insertion(
        &self,
        link: &LinkInfo,
        source_cap: &FormatMemoryCap,
        sink_cap: &FormatMemoryCap,
        plan: super::converters::ConversionPlan,
        needed: ConvertAxes,
        source_memory: MemoryType,
        sink_memory: MemoryType,
    ) -> ConverterInsertion {
        let downscale = match (
            pixel_count(&source_cap.format),
            pixel_count(&sink_cap.format),
        ) {
            (Some(src), Some(dst)) => dst < src,
            _ => false,
        };

        let names: Vec<_> = plan.steps.iter().map(|s| s.info.name).collect();

        ConverterInsertion {
            link_id: link.id,
            chain: order_chain(plan.steps, downscale && scaler_takes(&source_cap.format)),
            request: ConversionRequest {
                input: source_cap.format.clone(),
                output: sink_cap.format.clone(),
                input_memory: source_memory,
                output_memory: sink_memory,
            },
            reason: format!(
                "{} -> {}: {:?} mismatch, inserting {}",
                link.source_element,
                link.sink_element,
                needed,
                names.join(" ! "),
            ),
            cost: plan.total_cost,
        }
    }

    /// Get source (output) caps for a link.
    fn get_source_caps(&self, link: &LinkInfo) -> Result<ElementMediaCaps, NegotiationError> {
        let element = self.elements.get(&link.source_element).ok_or_else(|| {
            NegotiationError::ElementNotFound {
                name: link.source_element.clone(),
            }
        })?;

        element
            .source_caps
            .get(&link.source_pad)
            .cloned()
            .ok_or_else(|| {
                NegotiationError::Internal(format!(
                    "Source pad '{}' not found on element '{}'",
                    link.source_pad, link.source_element
                ))
            })
    }

    /// Get sink (input) caps for a link.
    fn get_sink_caps(&self, link: &LinkInfo) -> Result<ElementMediaCaps, NegotiationError> {
        let element = self.elements.get(&link.sink_element).ok_or_else(|| {
            NegotiationError::ElementNotFound {
                name: link.sink_element.clone(),
            }
        })?;

        element
            .sink_caps
            .get(&link.sink_pad)
            .cloned()
            .ok_or_else(|| {
                NegotiationError::Internal(format!(
                    "Sink pad '{}' not found on element '{}'",
                    link.sink_pad, link.sink_element
                ))
            })
    }
}

impl Default for NegotiationSolver {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of negotiating a single link.
enum LinkResult {
    /// Direct negotiation succeeded.
    Direct(LinkNegotiation),
    /// Needs a chain of converters to be inserted.
    NeedsConverter {
        negotiation: LinkNegotiation,
        converter: Box<ConverterInsertion>,
    },
}

/// Whether the sink takes every channel count a raw-audio source cap
/// declares, in one of its caps or another: an element is never told the
/// count a link fixates, so a source that lists 1 and 6 may send either to a
/// sink that takes mono (#812). Any other cap has no counts to refuse.
fn takes_every_count(source: &FormatMemoryCap, sink: &ElementMediaCaps) -> bool {
    let FormatCaps::AudioRaw(audio) = &source.format else {
        return true;
    };
    let any_count = FormatMemoryCap::new(
        FormatCaps::AudioRaw(crate::format::AudioFormatCaps {
            channels: CapsValue::Any,
            ..audio.clone()
        }),
        source.memory.clone(),
    );
    // The counts of each sink cap that meets this one in everything else.
    let taken: Vec<CapsValue<u16>> = sink
        .iter()
        .filter_map(|sink| match any_count.intersect(sink)?.format {
            FormatCaps::AudioRaw(shared) => Some(shared.channels),
            _ => None,
        })
        .collect();
    every_count(&audio.channels, |count| {
        taken.iter().any(|counts| counts.accepts(&count))
    })
}

/// Whether a raw-audio pair's channel counts agree, or disagree only in a
/// way the inserted `audioconvert` mixes: every count the source declares
/// is mono or stereo, and the sink takes mono or stereo. A source that
/// only *may* be mono, such as one declaring 1 or 6 channels, may deliver
/// 6, which the converter cannot mix (#778); elements are never told the
/// count a link fixates, so the whole declaration has to fit, whether or not
/// the sink takes some of it (#812). Any other pair (or a pair that is not
/// raw audio) is not this function's to refuse.
fn channels_mixable(source: &FormatMemoryCap, sink: &FormatMemoryCap) -> bool {
    let (FormatCaps::AudioRaw(a), FormatCaps::AudioRaw(b)) = (&source.format, &sink.format) else {
        return true;
    };
    if !channel_conflict(&a.channels, &b.channels) {
        return true;
    }
    let sink_mixed = b.channels.intersect(&CapsValue::Range { min: 1, max: 2 });
    every_count(&a.channels, |count| (1..=2).contains(&count)) && sink_mixed.is_some()
}

/// Whether a raw-video pair's pixel formats agree, or disagree only in a way
/// the inserted `videoconvert` covers: it converts one of the source's to one
/// of the sink's (#807, #943). Any other pair (or a pair that is not raw
/// video) is not this function's to refuse.
fn pixels_convertible(source: &FormatMemoryCap, sink: &FormatMemoryCap) -> bool {
    let (FormatCaps::VideoRaw(a), FormatCaps::VideoRaw(b)) = (&source.format, &sink.format) else {
        return true;
    };
    a.pixel_format.intersect(&b.pixel_format).is_some()
        || conversion_target(&a.pixel_format, &b.pixel_format).is_some()
}

/// Whether the inserted `videoscale` takes a pixel format this source
/// declares. It takes no 10-bit one, so a 10-bit downscale converts first
/// (#808): scaler first, the next pass had to put a second converter in front
/// of it, and the one behind it had nothing left to convert.
fn scaler_takes(source: &FormatCaps) -> bool {
    let FormatCaps::VideoRaw(caps) = source else {
        return false;
    };
    let scaled = CapsValue::List(PixelFormat::CONVERTIBLE.to_vec());
    caps.pixel_format.intersect(&scaled).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{
        Framerate, MemoryCaps, SampleFormat, VideoCodec, VideoFormat, VideoFormatCaps,
    };

    fn video_1080p() -> MediaFormat {
        MediaFormat::VideoRaw(VideoFormat::new(
            1920,
            1080,
            PixelFormat::I420,
            Framerate::FPS_30,
        ))
    }

    #[test]
    fn test_solver_direct_negotiation() {
        let mut solver = NegotiationSolver::new();

        // Source produces 1080p video
        let mut source_caps = ElementCaps::new("source");
        source_caps.add_source_pad("src", FormatMemoryCap::from(video_1080p()));
        solver.add_element(source_caps);

        // Sink accepts any video
        let mut sink_caps = ElementCaps::new("sink");
        sink_caps.add_sink_pad(
            "sink",
            FormatMemoryCap::from_format(FormatCaps::VideoRaw(VideoFormatCaps::any())),
        );
        solver.add_element(sink_caps);

        solver.add_link(LinkInfo {
            id: 0,
            source_element: "source".into(),
            source_pad: "src".into(),
            sink_element: "sink".into(),
            sink_pad: "sink".into(),
        });

        let result = solver.solve().unwrap();

        assert_eq!(result.link_caps.len(), 1);
        assert!(result.converters.is_empty());

        let link_caps = result.link_caps.get(&0).unwrap();
        assert!(matches!(link_caps.format, MediaFormat::VideoRaw(_)));
    }

    #[test]
    fn test_solver_incompatible_formats() {
        let mut solver = NegotiationSolver::new();

        // Source produces raw video
        let mut source_caps = ElementCaps::new("source");
        source_caps.add_source_pad(
            "src",
            FormatMemoryCap::from_format(FormatCaps::VideoRaw(VideoFormatCaps::any())),
        );
        solver.add_element(source_caps);

        // Sink only accepts H.264
        let mut sink_caps = ElementCaps::new("sink");
        sink_caps.add_sink_pad(
            "sink",
            FormatMemoryCap::from_format(FormatCaps::Video(VideoCodec::H264)),
        );
        solver.add_element(sink_caps);

        solver.add_link(LinkInfo {
            id: 0,
            source_element: "source".into(),
            source_pad: "src".into(),
            sink_element: "sink".into(),
            sink_pad: "sink".into(),
        });

        let result = solver.solve();
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            NegotiationError::NoCommonFormat { .. }
        ));
    }

    #[test]
    fn test_solver_memory_negotiation() {
        let mut solver = NegotiationSolver::new();

        // Source produces CPU memory
        let mut source_caps = ElementCaps::new("source");
        source_caps.add_source_pad(
            "src",
            FormatMemoryCap::new(
                FormatCaps::VideoRaw(VideoFormatCaps::any()),
                MemoryCaps::cpu_only(),
            ),
        );
        solver.add_element(source_caps);

        // Sink accepts CPU memory
        let mut sink_caps = ElementCaps::new("sink");
        sink_caps.add_sink_pad(
            "sink",
            FormatMemoryCap::new(
                FormatCaps::VideoRaw(VideoFormatCaps::any()),
                MemoryCaps::cpu_only(),
            ),
        );
        solver.add_element(sink_caps);

        solver.add_link(LinkInfo {
            id: 0,
            source_element: "source".into(),
            source_pad: "src".into(),
            sink_element: "sink".into(),
            sink_pad: "sink".into(),
        });

        let result = solver.solve().unwrap();
        let link_caps = result.link_caps.get(&0).unwrap();
        assert_eq!(link_caps.memory_type, MemoryType::Cpu);
    }

    // ---- External opt-in matrix (#194) ----

    fn external_link_solver(
        source_memory: MemoryCaps,
        sink_memory: MemoryCaps,
    ) -> NegotiationSolver {
        let mut solver =
            NegotiationSolver::new().with_converters(crate::negotiation::builtin_registry());
        let mut source_caps = ElementCaps::new("source");
        source_caps.add_source_pad(
            "src",
            FormatMemoryCap::new(FormatCaps::VideoRaw(VideoFormatCaps::any()), source_memory),
        );
        solver.add_element(source_caps);
        let mut sink_caps = ElementCaps::new("sink");
        sink_caps.add_sink_pad(
            "sink",
            FormatMemoryCap::new(FormatCaps::VideoRaw(VideoFormatCaps::any()), sink_memory),
        );
        solver.add_element(sink_caps);
        solver.add_link(LinkInfo {
            id: 0,
            source_element: "source".into(),
            source_pad: "src".into(),
            sink_element: "sink".into(),
            sink_pad: "sink".into(),
        });
        solver
    }

    fn external_only() -> MemoryCaps {
        MemoryCaps {
            types: crate::format::CapsValue::Fixed(MemoryType::External),
            can_import: vec![],
            can_export: vec![MemoryType::External],
        }
    }

    /// An `Any`-memory sink never sees External — the opt-in rule
    /// downgrades the link to Cpu (a byte-reading consumer would silently
    /// misinterpret a strided frame).
    #[test]
    fn external_downgrades_to_cpu_for_non_opting_sink() {
        let solver = external_link_solver(MemoryCaps::external_preferred(), MemoryCaps::any());
        let result = solver.solve().unwrap();
        assert_eq!(
            result.link_caps.get(&0).unwrap().memory_type,
            MemoryType::Cpu
        );
        assert!(result.converters.is_empty());
    }

    /// A sink that names External in its caps gets it.
    #[test]
    fn external_fixates_for_opted_in_sink() {
        let solver = external_link_solver(
            MemoryCaps::external_preferred(),
            MemoryCaps::external_or_cpu(),
        );
        let result = solver.solve().unwrap();
        assert_eq!(
            result.link_caps.get(&0).unwrap().memory_type,
            MemoryType::External
        );
        assert!(result.converters.is_empty());
    }

    /// An [External, Cpu] producer against a cpu_only sink negotiates
    /// DIRECT Cpu — the producer packs itself, no converter node.
    #[test]
    fn external_capable_source_packs_for_cpu_only_sink() {
        let solver = external_link_solver(MemoryCaps::external_preferred(), MemoryCaps::cpu_only());
        let result = solver.solve().unwrap();
        assert_eq!(
            result.link_caps.get(&0).unwrap().memory_type,
            MemoryType::Cpu
        );
        assert!(result.converters.is_empty(), "{:?}", result.converters);
    }

    /// An External-ONLY producer against a non-opting sink needs the
    /// memorycopy repack bridge.
    #[test]
    fn external_only_source_gets_memorycopy_repack() {
        for sink in [MemoryCaps::cpu_only(), MemoryCaps::any()] {
            let solver = external_link_solver(external_only(), sink);
            let result = solver.solve().unwrap();
            assert_eq!(
                result.link_caps.get(&0).unwrap().memory_type,
                MemoryType::External,
                "source side of the link stays External"
            );
            assert_eq!(result.converters.len(), 1);
            let chain: Vec<_> = result.converters[0]
                .chain
                .iter()
                .map(|s| s.info.name)
                .collect();
            assert_eq!(chain, ["memorycopy"], "repack bridge inserted");
        }
    }

    // ---- Raw-audio channel conflicts (#653, #778) ----

    /// A solver over one link from a source declaring `source` channels of
    /// `sample_format` into an S16 sink with one cap per entry of `sink`, all
    /// at 48 kHz.
    fn audio_solver(
        source: CapsValue<u16>,
        sample_format: SampleFormat,
        sink: impl IntoIterator<Item = CapsValue<u16>>,
    ) -> NegotiationSolver {
        let audio = |channels, sample_format| {
            FormatMemoryCap::new(
                FormatCaps::AudioRaw(crate::format::AudioFormatCaps {
                    sample_rate: CapsValue::Fixed(48_000),
                    channels,
                    sample_format: CapsValue::Fixed(sample_format),
                }),
                MemoryCaps::cpu_only(),
            )
        };
        link_solver(
            audio(source, sample_format),
            ElementMediaCaps::new(
                sink.into_iter()
                    .map(|channels| audio(channels, SampleFormat::S16Le)),
            ),
        )
    }

    /// [`audio_solver`] with both ends S16, so that the channel count is all
    /// they disagree on.
    fn audio_channel_solver(source: CapsValue<u16>, sink: CapsValue<u16>) -> NegotiationSolver {
        audio_solver(source, SampleFormat::S16Le, [sink])
    }

    /// A source that lists channel counts may deliver any of them, so a sink
    /// that takes only some conflicts with it (#812). Meeting on one was
    /// enough: 1 or 6 channels into a mono sink linked directly, and with the
    /// sample format in conflict too was planned for the 1, and the converter
    /// failed on the first 6-channel buffer.
    #[test]
    fn a_source_that_may_deliver_a_count_the_sink_refuses_is_a_conflict() {
        use CapsValue::{Any, Fixed, List, Range};

        for sample_format in [SampleFormat::S16Le, SampleFormat::F32Le] {
            for (source, sink) in [
                (List(vec![1, 6]), Fixed(1)),
                (Range { min: 1, max: 6 }, Fixed(2)),
                (Range { min: 1, max: 6 }, Range { min: 1, max: 2 }),
                (List(vec![1, 6]), List(vec![6, 2])),
            ] {
                let label = format!("{source:?} {sample_format:?} -> {sink:?} S16");
                let error = match audio_solver(source, sample_format, [sink]).solve() {
                    Ok(result) => panic!("{label} negotiated: {result:?}"),
                    Err(error) => error.to_string(),
                };
                // The formats meeting, the error says why that is not enough.
                assert_eq!(
                    error.contains("not every channel count"),
                    sample_format == SampleFormat::S16Le,
                    "{label}: {error}"
                );
            }
        }

        // Every count it may deliver is taken, or mixed into one that is.
        for (source, sink, converters) in [
            (List(vec![1, 2]), vec![Fixed(1)], 1),
            (Range { min: 1, max: 2 }, vec![Fixed(2)], 1),
            (List(vec![1, 2]), vec![List(vec![6, 2])], 1),
            (List(vec![1, 2]), vec![Range { min: 1, max: 8 }], 0),
            (List(vec![1, 6]), vec![List(vec![6, 2, 1])], 0),
            (List(vec![1, 6]), vec![Any], 0),
            (Any, vec![Fixed(2)], 0),
            // A sink that takes each count in a cap of its own.
            (List(vec![1, 6]), vec![Fixed(1), Fixed(6)], 0),
        ] {
            let label = format!("{source:?} -> {sink:?}");
            let result = audio_solver(source, SampleFormat::S16Le, sink)
                .solve()
                .expect(&label);
            assert_eq!(result.converters.len(), converters, "{label}");
            if converters > 0 {
                assert_eq!(chain_names(&result), ["audioconvert"], "{label}");
            }
        }
    }

    /// A channel conflict is planned only when `audioconvert` can mix every
    /// count the source may deliver (#778). A source declaring 1 or 6 into
    /// a stereo sink was planned because it *could* be mono, and the
    /// converter failed on the first 6-channel buffer, which is the failure
    /// the check exists to move to `prepare()`. A range is the same: 2 to 6
    /// channels into a mono sink may deliver 6.
    #[test]
    fn a_channel_conflict_is_planned_only_from_mono_or_stereo() {
        for (source, sink) in [
            (CapsValue::List(vec![1, 6]), CapsValue::Fixed(2)),
            (CapsValue::List(vec![6, 1]), CapsValue::Fixed(2)),
            (CapsValue::Range { min: 2, max: 6 }, CapsValue::Fixed(1)),
        ] {
            let label = format!("{source:?} -> {sink:?}");
            let result = audio_channel_solver(source, sink).solve();
            assert!(
                result.is_err(),
                "{label} was planned: {:?}",
                result.map(|r| r.converters)
            );
        }

        for (source, sink) in [
            (CapsValue::Fixed(1), CapsValue::Fixed(2)),
            (CapsValue::Fixed(2), CapsValue::Fixed(1)),
            (CapsValue::Fixed(1), CapsValue::List(vec![6, 2])),
            (CapsValue::Range { min: 1, max: 1 }, CapsValue::Fixed(2)),
        ] {
            let label = format!("{source:?} -> {sink:?}");
            let result = audio_channel_solver(source, sink).solve().expect(&label);
            let chain: Vec<_> = result.converters[0]
                .chain
                .iter()
                .map(|s| s.info.name)
                .collect();
            assert_eq!(chain, ["audioconvert"], "{label}");
        }
    }

    // ---- Raw-video pixel format conflicts (#807, #808) ----

    /// Raw video in CPU memory, at any size, of these pixel formats.
    fn pixels(pixel_format: CapsValue<PixelFormat>) -> FormatMemoryCap {
        FormatMemoryCap::new(
            FormatCaps::VideoRaw(VideoFormatCaps {
                pixel_format,
                ..VideoFormatCaps::any()
            }),
            MemoryCaps::cpu_only(),
        )
    }

    /// A solver with the built-in converters over one link.
    fn link_solver(
        source: impl Into<ElementMediaCaps>,
        sink: impl Into<ElementMediaCaps>,
    ) -> NegotiationSolver {
        let mut solver =
            NegotiationSolver::new().with_converters(crate::negotiation::builtin_registry());
        let mut source_caps = ElementCaps::new("source");
        source_caps.add_source_pad("src", source);
        solver.add_element(source_caps);
        let mut sink_caps = ElementCaps::new("sink");
        sink_caps.add_sink_pad("sink", sink);
        solver.add_element(sink_caps);
        solver.add_link(LinkInfo {
            id: 0,
            source_element: "source".into(),
            source_pad: "src".into(),
            sink_element: "sink".into(),
            sink_pad: "sink".into(),
        });
        solver
    }

    /// The names of the one chain `result` inserts, upstream first.
    fn chain_names(result: &NegotiationResult) -> Vec<&'static str> {
        assert_eq!(result.converters.len(), 1, "{:?}", result.converters);
        let chain = &result.converters[0].chain;
        chain.iter().map(|step| step.info.name).collect()
    }

    /// A pixel format conflict is planned only when `videoconvert` reads the
    /// source's format and writes the sink's (#807). One into a sink that
    /// takes only P010 was planned, and the converter, which writes no
    /// 10-bit format, emitted its default RGBA.
    #[test]
    fn a_pixel_format_conflict_is_planned_only_when_the_converter_covers_it() {
        use CapsValue::{Fixed, List};
        use PixelFormat::{Bgra, Gray8, I420, I420_10Le, I422, P010, Rgb24, Uyvy, Yuyv};

        for (source, sink) in [
            (Fixed(I420), Fixed(P010)),
            (Fixed(I420), List(vec![P010, I420_10Le, I422])),
            (Fixed(P010), Fixed(I420_10Le)),
            (Fixed(I422), Fixed(I420)),
            // Each format is one the converter handles, and the pair is not.
            (Fixed(Rgb24), Fixed(Yuyv)),
            (Fixed(P010), Fixed(Yuyv)),
            (Fixed(I420), Fixed(Yuyv)),
            (Fixed(Uyvy), Fixed(Bgra)),
            (List(vec![Gray8, Uyvy]), List(vec![Yuyv, Bgra])),
        ] {
            let label = format!("{source:?} -> {sink:?}");
            let error = match link_solver(pixels(source), pixels(sink.clone())).solve() {
                Ok(result) => panic!("{label} was planned: {:?}", result.converters),
                Err(error) => error,
            };
            assert!(
                matches!(error, NegotiationError::NoCommonFormat { .. }),
                "{label}: {error:?}"
            );
            let sink = format!("{:?}", sink.fixate().unwrap());
            assert!(
                error.to_string().contains(&sink),
                "{label}: the error names what the sink takes: {error}"
            );
        }

        for (source, sink) in [
            (Fixed(Rgb24), Fixed(I420)),
            (Fixed(P010), Fixed(I420)),
            (Fixed(I420_10Le), List(vec![P010, I420])),
            (Fixed(Uyvy), List(vec![Bgra, I420])),
            (List(vec![Gray8, Uyvy]), Fixed(I420)),
        ] {
            let label = format!("{source:?} -> {sink:?}");
            let result = link_solver(pixels(source), pixels(sink))
                .solve()
                .expect(&label);
            assert_eq!(chain_names(&result), ["videoconvert"], "{label}");
        }
    }

    /// Of a sink that takes several pixel formats, the converter emits one
    /// it can convert the source to, whether the sink lists them in one cap
    /// or in several. It took the first, P010, which it cannot write, and
    /// emitted its default RGBA instead (#807); or YUYV, which it writes from
    /// YUYV alone, and failed on its first frame (#943).
    #[test]
    fn the_converter_emits_a_format_of_the_sinks_it_can_write() {
        use PixelFormat::{Bgra, I420, P010, Rgb24, Uyvy, Yuyv};

        let one_cap = |first| ElementMediaCaps::single(pixels(CapsValue::List(vec![first, I420])));
        let two_caps = |first| {
            ElementMediaCaps::new(vec![
                pixels(CapsValue::Fixed(first)),
                pixels(CapsValue::Fixed(I420)),
            ])
        };
        let fixed = CapsValue::Fixed;
        for (source, sink) in [
            (fixed(Rgb24), one_cap(P010)),
            (fixed(Rgb24), two_caps(P010)),
            (fixed(Rgb24), one_cap(Yuyv)),
            (fixed(Rgb24), two_caps(Yuyv)),
            (fixed(Uyvy), one_cap(Bgra)),
            // Of a source that lists several, what every one converts to.
            (CapsValue::List(vec![Yuyv, Uyvy]), one_cap(Bgra)),
        ] {
            let label = format!("{source:?} -> {sink:?}");
            let result = link_solver(pixels(source), sink).solve().expect(&label);
            assert_eq!(chain_names(&result), ["videoconvert"], "{label}");
            let insertion = &result.converters[0];
            let converter = (insertion.chain[0].factory)(&insertion.request);
            let output = converter.output_media_caps();
            let FormatCaps::VideoRaw(output) = &output.capabilities()[0].format else {
                panic!("videoconvert emits raw video");
            };
            assert_eq!(output.pixel_format, CapsValue::Fixed(I420), "{label}");
        }
    }

    /// A downscale scales first, on fewer pixels to convert, unless the
    /// scaler does not take the source's format (#808): then it converts
    /// first, rather than leave the next pass to put a second converter in
    /// front of the scaler.
    #[test]
    fn a_downscale_scales_first_only_from_a_format_the_scaler_takes() {
        let sized = |width, height, pixel_format| {
            FormatMemoryCap::new(
                FormatCaps::VideoRaw(VideoFormatCaps {
                    width: CapsValue::Fixed(width),
                    height: CapsValue::Fixed(height),
                    pixel_format: CapsValue::Fixed(pixel_format),
                    ..VideoFormatCaps::any()
                }),
                MemoryCaps::cpu_only(),
            )
        };
        for (source, chain) in [
            (PixelFormat::Rgb24, ["videoscale", "videoconvert"]),
            (PixelFormat::P010, ["videoconvert", "videoscale"]),
            (PixelFormat::I420_10Le, ["videoconvert", "videoscale"]),
        ] {
            let result = link_solver(sized(640, 480, source), sized(320, 240, PixelFormat::I420))
                .solve()
                .unwrap();
            assert_eq!(chain_names(&result), chain, "from {source:?}");
        }
    }

    #[test]
    fn test_solver_multi_link_pipeline() {
        let mut solver = NegotiationSolver::new();

        let format = video_1080p();

        // source -> filter -> sink
        let mut source_caps = ElementCaps::new("source");
        source_caps.add_source_pad("src", FormatMemoryCap::from(format.clone()));
        solver.add_element(source_caps);

        let mut filter_caps = ElementCaps::new("filter");
        filter_caps.add_sink_pad(
            "sink",
            FormatMemoryCap::from_format(FormatCaps::VideoRaw(VideoFormatCaps::any())),
        );
        filter_caps.add_source_pad(
            "src",
            FormatMemoryCap::from_format(FormatCaps::VideoRaw(VideoFormatCaps::any())),
        );
        solver.add_element(filter_caps);

        let mut sink_caps = ElementCaps::new("sink");
        sink_caps.add_sink_pad(
            "sink",
            FormatMemoryCap::from_format(FormatCaps::VideoRaw(VideoFormatCaps::any())),
        );
        solver.add_element(sink_caps);

        solver.add_link(LinkInfo {
            id: 0,
            source_element: "source".into(),
            source_pad: "src".into(),
            sink_element: "filter".into(),
            sink_pad: "sink".into(),
        });

        solver.add_link(LinkInfo {
            id: 1,
            source_element: "filter".into(),
            source_pad: "src".into(),
            sink_element: "sink".into(),
            sink_pad: "sink".into(),
        });

        let result = solver.solve().unwrap();
        assert_eq!(result.link_caps.len(), 2);
        assert!(result.converters.is_empty());
    }

    #[test]
    fn test_solver_element_not_found() {
        let mut solver = NegotiationSolver::new();

        solver.add_link(LinkInfo {
            id: 0,
            source_element: "nonexistent".into(),
            source_pad: "src".into(),
            sink_element: "sink".into(),
            sink_pad: "sink".into(),
        });

        let result = solver.solve();
        assert!(matches!(
            result.unwrap_err(),
            NegotiationError::ElementNotFound { .. }
        ));
    }

    #[test]
    fn test_solver_multi_output_element() {
        let mut solver = NegotiationSolver::new();

        // Source with multiple outputs (like a demuxer)
        let mut demux_caps = ElementCaps::new("demux");
        demux_caps.add_sink_pad("sink", FormatMemoryCap::any());
        demux_caps.add_source_pad(
            "video",
            FormatMemoryCap::from_format(FormatCaps::VideoRaw(VideoFormatCaps::any())),
        );
        demux_caps.add_source_pad(
            "audio",
            FormatMemoryCap::from_format(FormatCaps::Audio(crate::format::AudioCodec::Aac)),
        );
        solver.add_element(demux_caps);

        // Video sink
        let mut video_sink = ElementCaps::new("video_sink");
        video_sink.add_sink_pad(
            "sink",
            FormatMemoryCap::from_format(FormatCaps::VideoRaw(VideoFormatCaps::any())),
        );
        solver.add_element(video_sink);

        // Audio sink
        let mut audio_sink = ElementCaps::new("audio_sink");
        audio_sink.add_sink_pad(
            "sink",
            FormatMemoryCap::from_format(FormatCaps::Audio(crate::format::AudioCodec::Aac)),
        );
        solver.add_element(audio_sink);

        // Link video output
        solver.add_link(LinkInfo {
            id: 0,
            source_element: "demux".into(),
            source_pad: "video".into(),
            sink_element: "video_sink".into(),
            sink_pad: "sink".into(),
        });

        // Link audio output
        solver.add_link(LinkInfo {
            id: 1,
            source_element: "demux".into(),
            source_pad: "audio".into(),
            sink_element: "audio_sink".into(),
            sink_pad: "sink".into(),
        });

        let result = solver.solve().unwrap();
        assert_eq!(result.link_caps.len(), 2);

        // Check video link negotiated correctly
        let video_link = result.link_caps.get(&0).unwrap();
        assert!(matches!(video_link.format, MediaFormat::VideoRaw(_)));

        // Check audio link negotiated correctly
        let audio_link = result.link_caps.get(&1).unwrap();
        assert!(matches!(audio_link.format, MediaFormat::Audio(_)));
    }

    #[test]
    fn test_solver_multi_format_source() {
        use crate::format::{CapsValue, FormatMemoryCap};

        let mut solver = NegotiationSolver::new();

        // Source supports multiple formats: YUYV (preferred), RGB, I420
        let yuyv_caps = VideoFormatCaps {
            width: CapsValue::Fixed(640),
            height: CapsValue::Fixed(480),
            pixel_format: CapsValue::Fixed(PixelFormat::Yuyv),
            ..VideoFormatCaps::any()
        };
        let rgb_caps = VideoFormatCaps {
            width: CapsValue::Fixed(640),
            height: CapsValue::Fixed(480),
            pixel_format: CapsValue::Fixed(PixelFormat::Rgb24),
            ..VideoFormatCaps::any()
        };
        let i420_caps = VideoFormatCaps {
            width: CapsValue::Fixed(640),
            height: CapsValue::Fixed(480),
            pixel_format: CapsValue::Fixed(PixelFormat::I420),
            ..VideoFormatCaps::any()
        };

        let source_multi_caps = ElementMediaCaps::new(vec![
            FormatMemoryCap::new(yuyv_caps.into(), MemoryCaps::cpu_only()),
            FormatMemoryCap::new(rgb_caps.into(), MemoryCaps::cpu_only()),
            FormatMemoryCap::new(i420_caps.into(), MemoryCaps::cpu_only()),
        ]);

        let mut source_caps = ElementCaps::new("camera");
        source_caps.add_source_pad("src", source_multi_caps);
        solver.add_element(source_caps);

        // Sink only accepts RGB
        let rgb_only = VideoFormatCaps {
            pixel_format: CapsValue::Fixed(PixelFormat::Rgb24),
            ..VideoFormatCaps::any()
        };
        let mut sink_caps = ElementCaps::new("display");
        sink_caps.add_sink_pad(
            "sink",
            FormatMemoryCap::new(FormatCaps::VideoRaw(rgb_only), MemoryCaps::cpu_only()),
        );
        solver.add_element(sink_caps);

        solver.add_link(LinkInfo {
            id: 0,
            source_element: "camera".into(),
            source_pad: "src".into(),
            sink_element: "display".into(),
            sink_pad: "sink".into(),
        });

        // Should negotiate to RGB (the common format)
        let result = solver.solve().unwrap();
        assert_eq!(result.link_caps.len(), 1);
        assert!(result.converters.is_empty());

        let link_caps = result.link_caps.get(&0).unwrap();
        if let MediaFormat::VideoRaw(vf) = &link_caps.format {
            assert_eq!(vf.pixel_format, PixelFormat::Rgb24);
            assert_eq!(vf.width, 640);
            assert_eq!(vf.height, 480);
        } else {
            panic!("Expected VideoRaw format");
        }
    }

    #[test]
    fn test_solver_multi_format_prefers_first_match() {
        use crate::format::{CapsValue, FormatMemoryCap};

        let mut solver = NegotiationSolver::new();

        // Source supports: RGB (preferred), I420
        let rgb_caps = VideoFormatCaps {
            width: CapsValue::Fixed(1920),
            height: CapsValue::Fixed(1080),
            pixel_format: CapsValue::Fixed(PixelFormat::Rgb24),
            ..VideoFormatCaps::any()
        };
        let i420_caps = VideoFormatCaps {
            width: CapsValue::Fixed(1920),
            height: CapsValue::Fixed(1080),
            pixel_format: CapsValue::Fixed(PixelFormat::I420),
            ..VideoFormatCaps::any()
        };

        let source_multi_caps = ElementMediaCaps::new(vec![
            FormatMemoryCap::new(rgb_caps.clone().into(), MemoryCaps::cpu_only()),
            FormatMemoryCap::new(i420_caps.clone().into(), MemoryCaps::cpu_only()),
        ]);

        let mut source_caps = ElementCaps::new("source");
        source_caps.add_source_pad("src", source_multi_caps);
        solver.add_element(source_caps);

        // Sink accepts both RGB and I420
        let sink_multi_caps = ElementMediaCaps::new(vec![
            FormatMemoryCap::new(i420_caps.into(), MemoryCaps::cpu_only()), // I420 preferred by sink
            FormatMemoryCap::new(rgb_caps.into(), MemoryCaps::cpu_only()),
        ]);

        let mut sink_caps = ElementCaps::new("sink");
        sink_caps.add_sink_pad("sink", sink_multi_caps);
        solver.add_element(sink_caps);

        solver.add_link(LinkInfo {
            id: 0,
            source_element: "source".into(),
            source_pad: "src".into(),
            sink_element: "sink".into(),
            sink_pad: "sink".into(),
        });

        // Should negotiate to RGB (source's first choice that sink accepts)
        let result = solver.solve().unwrap();
        let link_caps = result.link_caps.get(&0).unwrap();
        if let MediaFormat::VideoRaw(vf) = &link_caps.format {
            assert_eq!(vf.pixel_format, PixelFormat::Rgb24);
        } else {
            panic!("Expected VideoRaw format");
        }
    }

    #[test]
    fn test_solver_multi_format_no_common_format() {
        use crate::format::{CapsValue, FormatMemoryCap};

        let mut solver = NegotiationSolver::new();

        // Source only supports YUYV
        let yuyv_caps = VideoFormatCaps {
            width: CapsValue::Fixed(640),
            height: CapsValue::Fixed(480),
            pixel_format: CapsValue::Fixed(PixelFormat::Yuyv),
            ..VideoFormatCaps::any()
        };

        let source_multi_caps = ElementMediaCaps::new(vec![FormatMemoryCap::new(
            yuyv_caps.into(),
            MemoryCaps::cpu_only(),
        )]);

        let mut source_caps = ElementCaps::new("camera");
        source_caps.add_source_pad("src", source_multi_caps);
        solver.add_element(source_caps);

        // Sink only accepts RGBA
        let rgba_caps = VideoFormatCaps {
            pixel_format: CapsValue::Fixed(PixelFormat::Rgba),
            ..VideoFormatCaps::any()
        };

        let mut sink_caps = ElementCaps::new("display");
        sink_caps.add_sink_pad(
            "sink",
            FormatMemoryCap::new(FormatCaps::VideoRaw(rgba_caps), MemoryCaps::cpu_only()),
        );
        solver.add_element(sink_caps);

        solver.add_link(LinkInfo {
            id: 0,
            source_element: "camera".into(),
            source_pad: "src".into(),
            sink_element: "display".into(),
            sink_pad: "sink".into(),
        });

        // Should fail - no common format and no converter
        let result = solver.solve();
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            NegotiationError::NoCommonFormat { .. }
        ));
    }
}
