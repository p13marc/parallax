//! Pipeline graph structure using daggy.

use crate::clock::{Clock, ClockProvider, ClockTime, PipelineClock};
use crate::element::{
    AsyncElementDyn, DynAsyncElement, ElementType, Pad, Sink, SinkAdapter, Source, SourceAdapter,
    Transform, TransformAdapter,
};
use crate::error::{Error, Result};
use crate::format::{ElementMediaCaps, MediaFormat};
use crate::memory::{BufferPool, MemoryType};
use crate::negotiation::{
    ConverterInsertion, ConverterRegistry, ElementCaps, LinkInfo as NegLinkInfo, NegotiationResult,
    NegotiationSolver,
};
use crate::pipeline::bus::{Bus, BusHandle};
use crate::pipeline::probe::{PadRef, ProbeData, ProbeId, ProbeRegistry, ProbeReturn, ProbeType};
use crate::pipeline::tracer::{ElementStats, PipelineStats, TracerRegistry};
use daggy::petgraph::visit::EdgeRef;
use daggy::{Dag, EdgeIndex, NodeIndex, Walker};
use std::collections::HashMap;
use std::fmt::Write;
use std::sync::Arc;

/// Unique identifier for a node in the pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub(crate) NodeIndex);

impl NodeId {
    /// Get the underlying index.
    pub fn index(&self) -> usize {
        self.0.index()
    }
}

/// Unique identifier for a link in the pipeline.
///
/// It names the link the application made, for as long as the pipeline
/// exists — not a slot in the graph. That matters because the graph is
/// edited after linking: removing a link renumbers the edges, and
/// negotiation may replace `a → b` with `a → converter → b` (#362). Then
/// the id is the hop that enters `b`: the one whose queue the application
/// sized, whose policy it chose and whose fullness it monitors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LinkId(pub(crate) u64);

impl LinkId {
    /// Where this link falls in the order links were made, from zero.
    pub fn index(&self) -> usize {
        self.0 as usize
    }
}

/// Whether a link going into the graph is a new one or one that was
/// already there under an id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Identity {
    /// A link nobody holds an id for: it takes the next one.
    New,
    /// The replacement for a link that was removed: it keeps `Link::order`,
    /// and with it the id the application holds.
    Kept,
}

/// Information about a link in the pipeline, including negotiation results.
#[derive(Debug, Clone)]
pub struct LinkInfo {
    /// The link ID.
    pub id: LinkId,
    /// Source node ID.
    pub source_id: NodeId,
    /// Source node name.
    pub source_name: String,
    /// Source pad name.
    pub source_pad: String,
    /// Sink node ID.
    pub sink_id: NodeId,
    /// Sink node name.
    pub sink_name: String,
    /// Sink pad name.
    pub sink_pad: String,
    /// Negotiated format (if negotiation has been run).
    pub negotiated_format: Option<MediaFormat>,
    /// Negotiated memory type (if negotiation has been run).
    pub negotiated_memory: Option<MemoryType>,
}

/// Policy for automatic converter insertion during negotiation.
///
/// When pipeline elements have incompatible formats (e.g., YUYV camera → RGB display),
/// converters may be needed. This policy controls whether converters are inserted
/// automatically or if the user must add them explicitly.
///
/// # GStreamer-Inspired Design
///
/// Following GStreamer's philosophy, the default is to **fail** when formats don't
/// match. This ensures users are aware of conversion costs (CPU, memory, latency,
/// quality loss). Users can opt-in to auto-insertion when convenient.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::pipeline::{Pipeline, ConverterPolicy};
///
/// let mut pipeline = Pipeline::new();
/// // ... add elements ...
///
/// // Default: fail if formats don't match
/// pipeline.prepare()?;  // Error if conversion needed
///
/// // Opt-in: allow auto-insertion with warnings
/// pipeline.set_converter_policy(ConverterPolicy::Warn);
/// pipeline.prepare()?;  // Inserts converters, logs warnings
///
/// // Or use convenience method
/// pipeline.prepare_with_auto_converters()?;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConverterPolicy {
    /// Fail negotiation if formats don't match (default).
    ///
    /// User must explicitly add converter elements to the pipeline.
    /// This is the safest option as it ensures users are aware of
    /// conversion costs.
    #[default]
    Deny,

    /// Auto-insert converters but log warnings.
    ///
    /// Good for development and debugging. Warnings include:
    /// - Which converter was inserted
    /// - Estimated performance cost
    /// - Suggestion to add explicit converter
    Warn,

    /// Auto-insert converters silently.
    ///
    /// Use with caution in production. Conversion costs may be hidden.
    Allow,
}

/// State of the pipeline (PipeWire-inspired 3-state model).
///
/// This follows PipeWire's state machine:
/// - **Suspended**: Resources deallocated, minimal memory usage
/// - **Idle**: Resources allocated, ready to process, but not actively running
/// - **Running**: Actively processing data
///
/// State transitions:
/// ```text
/// Suspended <-> Idle <-> Running
/// ```
///
/// The key insight from PipeWire is that "paused" and "stopped" are the same
/// state (Idle) - the difference is just whether we intend to resume soon.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PipelineState {
    /// Resources are deallocated. Minimal memory footprint.
    /// Transition to Idle to allocate resources.
    #[default]
    Suspended,

    /// Resources are allocated and ready, but not processing.
    /// This is the "paused" state - ready to run immediately.
    /// Transition to Running to start processing.
    Idle,

    /// Actively processing data through the pipeline.
    /// Transition to Idle to pause, or to Suspended to release resources.
    Running,

    /// Pipeline encountered an unrecoverable error.
    /// Must transition to Suspended before recovering.
    Error,
}

/// A node in the pipeline graph.
pub struct Node {
    /// Unique name of this node.
    name: String,
    /// The element wrapped by this node.
    /// This is an Option so that elements can be taken out for execution.
    element: Option<Box<DynAsyncElement<'static>>>,
    /// Cached element type (so we don't need the element to query it).
    element_type: ElementType,
    /// Cached input media caps with format+memory constraints.
    input_media_caps: ElementMediaCaps,
    /// Cached output media caps with format+memory constraints.
    output_media_caps: ElementMediaCaps,
    /// Input pads.
    input_pads: Vec<Pad>,
    /// Output pads.
    output_pads: Vec<Pad>,
    /// Cached clock from clock provider (if element provides one).
    provided_clock: Option<(Arc<dyn Clock>, u32)>,
    /// Factory name used to create this element (for process isolation).
    /// `None` if element was created programmatically.
    factory_name: Option<String>,
    /// Factory properties used to create this element (for process isolation).
    factory_props: Vec<(String, crate::pipeline::parser::PropertyValue)>,
}

impl Node {
    /// Create a new node.
    pub fn new(name: impl Into<String>, element: Box<DynAsyncElement<'static>>) -> Self {
        let name = name.into();
        let element_type = element.element_type();
        let input_media_caps = element.input_media_caps();
        let output_media_caps = element.output_media_caps();

        // Cache clock provider info (if element provides a clock)
        let provided_clock = element.as_clock_provider().and_then(|provider| {
            provider
                .provide_clock()
                .map(|clock| (clock, provider.clock_priority()))
        });

        // Create default pads based on element type
        let (input_pads, output_pads) = match element_type {
            ElementType::Source => (vec![], vec![Pad::src()]),
            ElementType::Sink => (vec![Pad::sink()], vec![]),
            ElementType::Transform => (vec![Pad::sink()], vec![Pad::src()]),
            // Demuxers have one input and multiple outputs (pads created dynamically)
            ElementType::Demuxer => (vec![Pad::sink()], vec![Pad::src()]),
            // Muxers have multiple inputs and one output (pads created dynamically)
            ElementType::Muxer => (vec![Pad::sink()], vec![Pad::src()]),
        };

        Self {
            name,
            element: Some(element),
            element_type,
            input_media_caps,
            output_media_caps,
            input_pads,
            output_pads,
            provided_clock,
            factory_name: None,
            factory_props: Vec::new(),
        }
    }

    /// Get the node's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Get a reference to the element.
    ///
    /// Returns `None` if the element has been taken for execution.
    pub fn element(&self) -> Option<&DynAsyncElement<'static>> {
        self.element.as_ref().map(|e| e.as_ref())
    }

    /// Get a mutable reference to the element.
    ///
    /// Returns `None` if the element has been taken for execution.
    pub fn element_mut(&mut self) -> Option<&mut Box<DynAsyncElement<'static>>> {
        self.element.as_mut()
    }

    /// Take the element out of this node for execution.
    ///
    /// Returns `None` if the element has already been taken.
    pub fn take_element(&mut self) -> Option<Box<DynAsyncElement<'static>>> {
        self.element.take()
    }

    /// Get the element type.
    pub fn element_type(&self) -> ElementType {
        self.element_type
    }

    /// Get the input media caps with format+memory constraints.
    pub fn input_media_caps(&self) -> &ElementMediaCaps {
        &self.input_media_caps
    }

    /// Get the output media caps with format+memory constraints.
    pub fn output_media_caps(&self) -> &ElementMediaCaps {
        &self.output_media_caps
    }

    /// Get input pads.
    pub fn input_pads(&self) -> &[Pad] {
        &self.input_pads
    }

    /// Get output pads.
    pub fn output_pads(&self) -> &[Pad] {
        &self.output_pads
    }

    /// Add an output pad.
    pub fn add_output_pad(&mut self, pad: Pad) {
        debug_assert!(pad.is_output());
        self.output_pads.push(pad);
    }

    /// Add an input pad.
    pub fn add_input_pad(&mut self, pad: Pad) {
        debug_assert!(pad.is_input());
        self.input_pads.push(pad);
    }

    /// Remove an output pad by name.
    ///
    /// Returns the removed pad if found.
    pub fn remove_output_pad(&mut self, name: &str) -> Option<Pad> {
        if let Some(pos) = self.output_pads.iter().position(|p| p.name() == name) {
            Some(self.output_pads.remove(pos))
        } else {
            None
        }
    }

    /// Remove an input pad by name.
    ///
    /// Returns the removed pad if found.
    pub fn remove_input_pad(&mut self, name: &str) -> Option<Pad> {
        if let Some(pos) = self.input_pads.iter().position(|p| p.name() == name) {
            Some(self.input_pads.remove(pos))
        } else {
            None
        }
    }

    /// Get an output pad by name.
    pub fn get_output_pad(&self, name: &str) -> Option<&Pad> {
        self.output_pads.iter().find(|p| p.name() == name)
    }

    /// Get an input pad by name.
    pub fn get_input_pad(&self, name: &str) -> Option<&Pad> {
        self.input_pads.iter().find(|p| p.name() == name)
    }

    /// Get execution hints for this node's element.
    ///
    /// Returns default hints if the element has been taken.
    pub fn execution_hints(&self) -> crate::element::ExecutionHints {
        self.element
            .as_ref()
            .map(|e| e.execution_hints())
            .unwrap_or_default()
    }

    /// Get the factory name used to create this element.
    ///
    /// Returns `None` if the element was created programmatically.
    pub fn factory_name(&self) -> Option<&str> {
        self.factory_name.as_deref()
    }

    /// Get the factory properties used to create this element.
    pub fn factory_props(&self) -> &[(String, crate::pipeline::parser::PropertyValue)] {
        &self.factory_props
    }

    /// Set factory info for process isolation support.
    pub(crate) fn set_factory_info(
        &mut self,
        name: String,
        props: Vec<(String, crate::pipeline::parser::PropertyValue)>,
    ) {
        self.factory_name = Some(name);
        self.factory_props = props;
    }
}

impl std::fmt::Debug for Node {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Node")
            .field("name", &self.name)
            .field("element_type", &self.element_type())
            .field("input_pads", &self.input_pads.len())
            .field("output_pads", &self.output_pads.len())
            .finish()
    }
}

/// What a link does when its downstream channel is full.
///
/// This is a property of the **link**, not the pad: fan-out means several links
/// leave the same src-pad, and the whole point is that they can behave
/// differently. A 2 fps preview branch may drop; the branch feeding the recorder
/// may not.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LinkPolicy {
    /// Wait for room. Back-pressures upstream — and, on a fan-out, every
    /// sibling branch with it. The default, and correct when no data may be lost.
    #[default]
    Block,
    /// Drop the **incoming** buffer and carry on (GStreamer's leaky-upstream).
    /// Degrades **this** branch only, which is what keeps a slow consumer from
    /// stalling the source and its siblings. The consumer sees the *oldest*
    /// queued data; under sustained overload its view falls ever further
    /// behind real time.
    ///
    /// EOS and in-band events are never dropped, whatever the policy: a sink
    /// that misses them would wait forever.
    DropNewest,
    /// Drop the **oldest queued** buffer to make room (GStreamer's
    /// leaky-downstream). Also degrades this branch only, but the consumer
    /// always sees the freshest data — the right trade for live preview or
    /// monitoring branches where an old frame is worthless.
    ///
    /// EOS and in-band events are never dropped or evicted.
    DropOldest,
}

/// A link between two nodes in the pipeline.
#[derive(Debug, Clone)]
pub struct Link {
    /// Name of the source pad.
    pub src_pad: String,
    /// Name of the sink pad.
    pub sink_pad: String,
    /// What happens when the downstream channel is full (see [`LinkPolicy`]).
    pub policy: LinkPolicy,
    /// Channel capacity for this link; `None` uses
    /// [`ExecutorConfig::channel_capacity`](crate::pipeline::ExecutorConfig).
    pub capacity: Option<usize>,
    /// Watermarks for flow monitoring; `None` derives 80/20 from the
    /// resolved channel capacity when the link is monitored.
    pub watermarks: Option<crate::pipeline::flow::WaterMarks>,
    /// Shared flow state the executor drives from channel occupancy.
    /// Created by [`Pipeline::monitor_link`]; `None` = unmonitored.
    pub(crate) flow_state: Option<crate::pipeline::flow::FlowStateHandle>,
    /// Where this link falls in the order the application made its links.
    ///
    /// A muxer's plain `link()` inputs take its pads in this order (#351).
    /// Neither thing the graph already has will do. The executor reaches a
    /// muxer's inputs by walking from the sources, so it sees them in
    /// parent-visit order. And the edge index, which does count up as links
    /// are made, is not stable: `remove_edge` moves the last edge into the
    /// freed slot, and converter insertion removes an edge and adds its
    /// replacements at the end — so one auto-inserted `videoconvert` in front
    /// of a muxer would have swapped its inputs. The link that replaces a
    /// spliced one inherits this.
    pub(crate) order: u64,
}

impl Default for Link {
    fn default() -> Self {
        Self {
            src_pad: "src".to_string(),
            sink_pad: "sink".to_string(),
            policy: LinkPolicy::default(),
            capacity: None,
            watermarks: None,
            flow_state: None,
            order: 0,
        }
    }
}

impl Link {
    /// Create a new link with default pad names.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a link with specific pad names.
    pub fn with_pads(src_pad: impl Into<String>, sink_pad: impl Into<String>) -> Self {
        Self {
            src_pad: src_pad.into(),
            sink_pad: sink_pad.into(),
            ..Self::default()
        }
    }

    /// Set what happens when the downstream channel is full.
    pub fn with_policy(mut self, policy: LinkPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Set this link's channel capacity, overriding the executor default.
    pub fn with_capacity(mut self, capacity: usize) -> Self {
        self.capacity = Some(capacity);
        self
    }

    /// Set the watermarks used when this link is monitored
    /// (see [`Pipeline::monitor_link`]).
    pub fn with_watermarks(mut self, marks: crate::pipeline::flow::WaterMarks) -> Self {
        self.watermarks = Some(marks);
        self
    }
}

/// A streaming pipeline represented as a directed acyclic graph.
pub struct Pipeline {
    /// The DAG structure.
    graph: Dag<Node, Link>,
    /// Name-to-NodeId mapping for quick lookup.
    nodes_by_name: HashMap<String, NodeId>,
    /// Construction mistakes that could not be reported where they happened —
    /// `add_*` returns a bare `NodeId`, and the builder chains by value — so
    /// they are kept here and returned by [`validate`](Self::validate), which
    /// `prepare()` and `PipelineBuilder::build` both reach (#322).
    construction_errors: Vec<String>,
    /// Current state of the pipeline.
    state: PipelineState,
    /// Auto-incrementing counter for anonymous node names.
    name_counter: u64,
    /// The next [`Link::order`] to hand out.
    link_counter: u64,
    /// Negotiation results (populated after negotiate() is called).
    negotiation: Option<NegotiationResult>,
    /// Whether [`Self::negotiation`] is what was left when `prepare()` ran
    /// out of rounds: a retry on it reports the same error instead of
    /// inserting more converters (#860). The next negotiation clears it.
    converters_unsettled: bool,
    /// Pipeline-level buffer pool for sources.
    /// Policy for automatic converter insertion.
    converter_policy: ConverterPolicy,
    /// Pipeline clock for timing and synchronization.
    clock: PipelineClock,
    /// The node whose element provided [`Self::clock`], when `select_clock`
    /// chose it. That node is the sync master (`pipeline::sync`); a
    /// hand-installed clock leaves this `None`, because no node owns it.
    clock_provider: Option<NodeId>,
    /// Pipeline message bus (taken by executor on start).
    bus: Option<Bus>,
    /// Bus handle for creating element-specific handles.
    bus_handle: BusHandle,
    /// Probe registry for pad probes.
    probe_registry: ProbeRegistry,
    /// Tracer registry for debugging/profiling.
    tracer_registry: TracerRegistry,
}

/// A node's pads by name, for an error that has to say what *would* work.
fn pad_list(pads: &[Pad]) -> String {
    pads.iter().map(|p| p.name()).collect::<Vec<_>>().join(", ")
}

/// One line per converter chain negotiation wants, for a `prepare()` error.
fn write_insertions(msg: &mut String, pending: &[ConverterInsertion]) {
    for conv in pending {
        writeln!(msg, "  - Link {}: {}", conv.link_id, conv.reason).unwrap();
    }
}

impl Pipeline {
    /// Create a new empty pipeline.
    pub fn new() -> Self {
        let (bus, bus_handle) = Bus::new();
        Self {
            graph: Dag::new(),
            nodes_by_name: HashMap::new(),
            construction_errors: Vec::new(),
            state: PipelineState::Suspended,
            name_counter: 0,
            link_counter: 0,
            negotiation: None,
            converters_unsettled: false,
            converter_policy: ConverterPolicy::default(),
            clock: PipelineClock::system(),
            clock_provider: None,
            bus: Some(bus),
            bus_handle,
            probe_registry: ProbeRegistry::new(),
            tracer_registry: crate::pipeline::tracer::init_tracers_from_env(),
        }
    }

    /// Create a pipeline with a custom clock.
    pub fn with_clock(clock: Arc<dyn Clock>) -> Self {
        let (bus, bus_handle) = Bus::new();
        Self {
            graph: Dag::new(),
            nodes_by_name: HashMap::new(),
            construction_errors: Vec::new(),
            state: PipelineState::Suspended,
            name_counter: 0,
            link_counter: 0,
            negotiation: None,
            converters_unsettled: false,
            converter_policy: ConverterPolicy::default(),
            clock: PipelineClock::new(clock),
            clock_provider: None,
            bus: Some(bus),
            bus_handle,
            probe_registry: ProbeRegistry::new(),
            tracer_registry: crate::pipeline::tracer::init_tracers_from_env(),
        }
    }

    /// Get the pipeline clock.
    pub fn clock(&self) -> &PipelineClock {
        &self.clock
    }

    /// Get the current running time (time since pipeline started).
    ///
    /// Returns `ClockTime::NONE` if the pipeline has not been started.
    pub fn running_time(&self) -> ClockTime {
        self.clock.running_time()
    }

    /// Start the pipeline clock.
    ///
    /// This sets the base time to the current clock time.
    /// Called automatically when the pipeline transitions to Running state.
    pub fn start_clock(&self) {
        self.clock.start();
    }

    /// Reset the pipeline clock.
    ///
    /// This clears the base time. Called when the pipeline is stopped.
    pub fn reset_clock(&self) {
        self.clock.reset();
    }

    /// Set the pipeline clock from a clock provider.
    ///
    /// This allows using a hardware clock (e.g., from an audio device) as the
    /// pipeline's time base for accurate A/V synchronization.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use parallax::clock::ClockProvider;
    ///
    /// let audio_sink = AlsaSink::new("default", format)?;
    /// if let Some(clock) = audio_sink.provide_clock() {
    ///     pipeline.set_clock(clock);
    /// }
    /// ```
    ///
    /// # Note
    ///
    /// The clock should be set before starting the pipeline. Setting the clock
    /// while the pipeline is running may cause timing discontinuities.
    pub fn set_clock(&mut self, clock: Arc<dyn Clock>) {
        self.clock = PipelineClock::new(clock);
        // A hand-installed clock is nobody's: no element's own progress
        // defines it, so no element may speak for the sync base.
        self.clock_provider = None;
    }

    /// Get the pipeline's bus handle for posting messages.
    ///
    /// Use [`BusHandle::for_element`] to create element-specific handles.
    pub fn bus_handle(&self) -> &BusHandle {
        &self.bus_handle
    }

    /// Take the bus out of the pipeline (used by the executor).
    ///
    /// Returns `None` if the bus was already taken. The bus is moved
    /// to [`PipelineHandle`](super::PipelineHandle) during execution
    /// so the application can poll messages while the pipeline runs.
    pub fn take_bus(&mut self) -> Option<Bus> {
        self.bus.take()
    }

    /// Use the clock from a clock provider if available.
    ///
    /// Returns `true` if a clock was provided and set, `false` otherwise.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let audio_sink = AlsaSink::new("default", format)?;
    /// pipeline.use_clock_from(&audio_sink);
    /// ```
    pub fn use_clock_from(&mut self, provider: &dyn ClockProvider) -> bool {
        if let Some(clock) = provider.provide_clock() {
            self.clock = PipelineClock::new(clock);
            // Same reasoning as `set_clock`: the caller handed us a clock
            // rather than the graph electing one, so there is no node to
            // name as sync master.
            self.clock_provider = None;
            true
        } else {
            false
        }
    }

    /// Automatically select the best clock from pipeline elements.
    ///
    /// Enumerates all elements, finds those that implement [`ClockProvider`],
    /// and selects the one with the highest priority. If no element provides
    /// a clock, keeps the current clock (SystemClock by default).
    ///
    /// This is called automatically by the executor before starting the
    /// pipeline. Manual [`set_clock()`](Self::set_clock) calls take precedence
    /// if made after `select_clock()`.
    ///
    /// # Priority Ranges
    ///
    /// - 0-99: Software clocks (system monotonic)
    /// - 100-199: Hardware clocks (audio devices)
    /// - 200-299: Network clocks (NTP)
    /// - 300+: Precision clocks (PTP)
    pub fn select_clock(&mut self) {
        let mut best: Option<(NodeId, Arc<dyn Clock>, u32)> = None;

        for (id, node) in self.nodes() {
            if let Some((clock, priority)) = &node.provided_clock
                && best.as_ref().is_none_or(|(_, _, p)| *priority > *p)
            {
                best = Some((id, clock.clone(), *priority));
            }
        }

        if let Some((id, clock, priority)) = best {
            tracing::info!(
                "Auto-selected pipeline clock: {} (priority {})",
                clock.name(),
                priority
            );
            self.clock = PipelineClock::new(clock);
            // Remembered because the node that *provides* the clock is the
            // one whose own progress defines it — an `AlsaSink`'s device is
            // the timeline. That makes it the sync master for the shared
            // running-time base (#265, `pipeline::sync`).
            self.clock_provider = Some(id);
        }
    }

    /// The node whose element provided the selected clock, if the clock was
    /// auto-selected from one.
    ///
    /// `None` for a pipeline with no clock provider, and for one whose clock
    /// was installed by hand — a clock nobody in the graph owns has no node
    /// whose progress it measures, so nothing may speak for it.
    pub fn clock_provider_node(&self) -> Option<NodeId> {
        self.clock_provider
    }

    /// Set the converter insertion policy.
    ///
    /// This controls what happens when pipeline elements have incompatible formats:
    /// - `Deny` (default): Fail with an error suggesting explicit converters
    /// - `Warn`: Auto-insert converters but log warnings
    /// - `Allow`: Auto-insert converters silently
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// pipeline.set_converter_policy(ConverterPolicy::Warn);
    /// pipeline.prepare()?;  // Will auto-insert with warnings
    /// ```
    pub fn set_converter_policy(&mut self, policy: ConverterPolicy) {
        self.converter_policy = policy;
    }

    /// Get the current converter policy.
    pub fn converter_policy(&self) -> ConverterPolicy {
        self.converter_policy
    }

    /// Get the current pipeline state.
    pub fn state(&self) -> PipelineState {
        self.state
    }

    /// Set the pipeline state directly (internal use).
    pub fn set_state(&mut self, state: PipelineState) {
        self.state = state;
    }

    /// Transition from Suspended to Idle (allocate resources).
    ///
    /// This prepares the pipeline for execution by:
    /// - Running caps negotiation
    /// - Validating the pipeline structure
    /// - Handling format mismatches according to the converter policy
    ///
    /// By default (`ConverterPolicy::Deny`), this will fail if formats don't match
    /// and converters would be needed. Use `set_converter_policy()` or
    /// `prepare_with_auto_converters()` to allow automatic converter insertion.
    ///
    /// When it inserts converters, it negotiates the graph again with them in
    /// it, and inserts what that pass finds too — a converter can disagree
    /// with its own neighbour, as a scaler does with a 10-bit source — until
    /// a pass finds nothing to convert (#739). A graph that still needs
    /// converters after four rounds is an error that names its links; a
    /// successful `prepare()` leaves
    /// [`pending_converters`](Self::pending_converters) empty. That error
    /// leaves the converters already inserted in the graph, and the
    /// pipeline has no way to take them out: calling `prepare()` (or
    /// `run()`, which prepares) again returns the same error until the
    /// graph is edited or negotiated again (#860), so build the pipeline
    /// again instead of retrying.
    ///
    /// Returns an error if the transition is invalid or negotiation fails.
    pub fn prepare(&mut self) -> Result<()> {
        self.prepare_internal(self.converter_policy, crate::negotiation::builtin_registry)
    }

    /// Prepare the pipeline with automatic converter insertion.
    ///
    /// This is a convenience method that temporarily allows converter insertion
    /// regardless of the current policy. Converters are inserted with warnings.
    ///
    /// Equivalent to:
    /// ```rust,ignore
    /// pipeline.set_converter_policy(ConverterPolicy::Warn);
    /// pipeline.prepare()?;
    /// ```
    pub fn prepare_with_auto_converters(&mut self) -> Result<()> {
        self.prepare_internal(ConverterPolicy::Warn, crate::negotiation::builtin_registry)
    }

    /// Internal prepare implementation that respects the given policy.
    ///
    /// `registry` builds the converter registry each negotiation pass plans
    /// with: the built-in one, except in the test that needs a converter
    /// which never settles.
    fn prepare_internal(
        &mut self,
        policy: ConverterPolicy,
        registry: fn() -> ConverterRegistry,
    ) -> Result<()> {
        match self.state {
            PipelineState::Suspended => {
                // Validate pipeline structure
                self.validate()?;

                // Negotiate with the registry regardless of policy: even under
                // Deny we want to know *which* converters would have fixed the
                // link, so the error can name them instead of just reporting a
                // format mismatch.
                if !self.is_negotiated() {
                    self.negotiate_with_registry(Some(registry()))?;
                }

                // Nothing changed since the rounds ran out: more of them
                // would only pile more converters onto the graph (#860).
                if self.converters_unsettled {
                    return Err(Self::converters_unsettled_error(self.pending_converters()));
                }

                self.insert_converters(policy, registry)?;

                self.state = PipelineState::Idle;
                self.dump_dot_if_env("idle");
                Ok(())
            }
            PipelineState::Idle => {
                // Already prepared, no-op
                Ok(())
            }
            PipelineState::Running => Err(Error::Pipeline(
                "cannot prepare while running, pause first".into(),
            )),
            PipelineState::Error => Err(Error::Pipeline(
                "cannot prepare from the error state: call suspend() first".into(),
            )),
        }
    }

    /// How many rounds of insertion `prepare()` runs before it gives up on a
    /// graph whose converters do not settle (#739).
    ///
    /// A chain that settles does so in a round or two: the scaler between a
    /// 10-bit source and a smaller sink of any pixel format gets a
    /// `videoconvert` in front of it, and the next pass finds nothing. The
    /// bound is for a converter whose declared caps re-create the conflict it
    /// was inserted for, which would otherwise be inserted for ever. The
    /// solver keeps the built-in ones out of that by refusing a pixel format
    /// or a channel count they do not convert (#807, #778).
    const CONVERTER_ROUNDS: usize = 4;

    /// Splice in the converter chains negotiation found, pass after pass,
    /// until a pass finds none to insert (#739).
    ///
    /// [`insert_pending_converters`](Self::insert_pending_converters)
    /// negotiates the graph again with the chains in it, and that pass can
    /// find more: a hop into or out of a converter whose caps do not meet
    /// its neighbour's. `prepare()` used to splice the first pass's chains
    /// only, and returned `Ok` with the rest pending, on a graph whose
    /// unconverted link failed at its first buffer.
    ///
    /// Under Deny the error is what the first pass found; past
    /// [`CONVERTER_ROUNDS`](Self::CONVERTER_ROUNDS) rounds it is the links
    /// still pending. The converters already spliced stay in the graph, and
    /// the negotiation that found the rest stays readable through
    /// [`pending_converters`](Self::pending_converters).
    fn insert_converters(
        &mut self,
        policy: ConverterPolicy,
        registry: fn() -> ConverterRegistry,
    ) -> Result<()> {
        let mut rounds = 0;
        loop {
            let pending = self.pending_converters();
            if pending.is_empty() {
                return Ok(());
            }
            // Deny inserts nothing, so it has no rounds to run out of.
            if policy != ConverterPolicy::Deny && rounds == Self::CONVERTER_ROUNDS {
                let error = Self::converters_unsettled_error(pending);
                self.converters_unsettled = true;
                return Err(error);
            }
            match policy {
                ConverterPolicy::Deny => return Err(self.build_converter_needed_error(pending)),
                ConverterPolicy::Warn => {
                    for conv in pending {
                        tracing::warn!(
                            "Auto-inserting converter for link {}: {}. \
                             Consider adding an explicit converter element to avoid hidden costs.",
                            conv.link_id,
                            conv.reason
                        );
                    }
                }
                ConverterPolicy::Allow => {}
            }
            self.insert_pending_converters(registry)?;
            rounds += 1;
        }
    }

    /// The error for a graph that still needs converters after
    /// [`CONVERTER_ROUNDS`](Self::CONVERTER_ROUNDS) rounds of insertion.
    fn converters_unsettled_error(pending: &[ConverterInsertion]) -> Error {
        let mut msg = format!(
            "converters do not settle: after {} rounds of insertion, \
             negotiation still finds links to convert.\n\n",
            Self::CONVERTER_ROUNDS
        );
        write_insertions(&mut msg, pending);
        msg.push_str(
            "\nA converter whose caps do not meet its neighbour's re-creates the conflict \
             it was inserted for. Add explicit converter elements to the pipeline.\n",
        );
        Error::Negotiation(msg)
    }

    /// Build a helpful error message when converters are needed but policy is Deny.
    fn build_converter_needed_error(&self, pending: &[ConverterInsertion]) -> Error {
        let mut msg = String::from("converters are needed but policy is Deny.\n\n");

        write_insertions(&mut msg, pending);

        msg.push_str("\nSuggestions:\n");
        msg.push_str("  1. Add explicit converter elements to your pipeline\n");
        msg.push_str("  2. Use pipeline.set_converter_policy(ConverterPolicy::Warn) to allow auto-insertion\n");
        msg.push_str(
            "  3. Use pipeline.prepare_with_auto_converters() for one-time auto-insertion\n",
        );

        Error::Negotiation(msg)
    }

    /// Transition from Idle to Running (start processing).
    ///
    /// The pipeline must be in Idle state (call `prepare()` first).
    pub fn activate(&mut self) -> Result<()> {
        match self.state {
            PipelineState::Idle => {
                self.state = PipelineState::Running;
                self.dump_dot_if_env("running");
                Ok(())
            }
            PipelineState::Running => {
                // Already running, no-op
                Ok(())
            }
            PipelineState::Suspended => Err(Error::Pipeline(
                "cannot activate from suspended, call prepare() first".into(),
            )),
            PipelineState::Error => Err(Error::Pipeline(
                "cannot activate from the error state: call suspend() first".into(),
            )),
        }
    }

    /// Transition from Running to Idle (pause processing).
    ///
    /// Data threads stop processing but resources remain allocated.
    pub fn pause(&mut self) -> Result<()> {
        match self.state {
            PipelineState::Running => {
                self.state = PipelineState::Idle;
                Ok(())
            }
            PipelineState::Idle => {
                // Already paused, no-op
                Ok(())
            }
            PipelineState::Suspended => {
                Err(Error::Pipeline("cannot pause from suspended state".into()))
            }
            PipelineState::Error => Err(Error::Pipeline("cannot pause from error state".into())),
        }
    }

    /// Transition from Idle to Suspended (release resources).
    ///
    /// This deallocates buffers and releases resources.
    pub fn suspend(&mut self) -> Result<()> {
        match self.state {
            PipelineState::Idle => {
                // Clear negotiation results (resources will be deallocated)
                self.negotiation = None;
                self.state = PipelineState::Suspended;
                Ok(())
            }
            PipelineState::Suspended => {
                // Already suspended, no-op
                Ok(())
            }
            PipelineState::Running => Err(Error::Pipeline(
                "cannot suspend while running, pause first".into(),
            )),
            PipelineState::Error => {
                // Allow recovery from error by suspending
                self.negotiation = None;
                self.state = PipelineState::Suspended;
                Ok(())
            }
        }
    }

    /// Mark the pipeline as having encountered an error.
    pub fn set_error(&mut self) {
        self.state = PipelineState::Error;
    }

    /// Check if the pipeline is in a runnable state.
    pub fn is_runnable(&self) -> bool {
        matches!(self.state, PipelineState::Idle | PipelineState::Running)
    }

    /// Check if the pipeline is currently running.
    pub fn is_running(&self) -> bool {
        self.state == PipelineState::Running
    }

    /// Check if the pipeline has encountered an error.
    pub fn has_error(&self) -> bool {
        self.state == PipelineState::Error
    }

    /// Add a node to the pipeline (internal use).
    ///
    /// Returns the node's ID for linking.
    ///
    /// For public API, prefer using:
    /// - [`add_source`](Self::add_source) for source elements
    /// - [`add_sink`](Self::add_sink) for sink elements
    /// - [`add_transform`](Self::add_transform) for transform elements
    pub(crate) fn add_node(
        &mut self,
        name: impl Into<String>,
        element: Box<DynAsyncElement<'static>>,
    ) -> NodeId {
        let name = name.into();
        let node = Node::new(name.clone(), element);
        let idx = self.graph.add_node(node);
        let id = NodeId(idx);
        // A second node under a taken name used to *replace* the first in every
        // name lookup — `get_element`, probes, the stats — silently. The first
        // keeps the name and the pipeline refuses to validate.
        match self.nodes_by_name.entry(name) {
            std::collections::hash_map::Entry::Occupied(taken) => {
                self.construction_errors.push(format!(
                    "node name '{}' is used twice — every node needs its own name",
                    taken.key()
                ));
            }
            std::collections::hash_map::Entry::Vacant(free) => {
                free.insert(id);
            }
        }
        id
    }

    /// Whether no construction error has been recorded.
    pub(crate) fn construction_errors_is_empty(&self) -> bool {
        self.construction_errors.is_empty()
    }

    /// Record a construction error to be returned by [`validate`](Self::validate).
    pub(crate) fn defer_error(&mut self, error: Error) {
        self.construction_errors.push(error.to_string());
    }

    /// Add a node with an auto-generated name (internal use).
    #[allow(dead_code)]
    pub(crate) fn add_node_auto(&mut self, element: Box<DynAsyncElement<'static>>) -> NodeId {
        let name = format!("node_{}", self.name_counter);
        self.name_counter += 1;
        self.add_node(name, element)
    }

    /// Add a source element to the pipeline.
    ///
    /// This automatically wraps the source in a [`SourceAdapter`] for execution.
    /// The source must provide its own buffers (return `ProduceResult::OwnBuffer`).
    ///
    /// For sources that need an arena for buffer allocation, use
    /// [`add_source_with_arena`](Self::add_source_with_arena).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use parallax::pipeline::Pipeline;
    /// use parallax::element::{Source, ProduceContext, ProduceResult};
    ///
    /// struct MySource { count: u32 }
    /// impl Source for MySource {
    ///     fn produce(&mut self, _ctx: &mut ProduceContext) -> parallax::Result<ProduceResult> {
    ///         if self.count >= 10 {
    ///             return Ok(ProduceResult::Eos);
    ///         }
    ///         self.count += 1;
    ///         Ok(ProduceResult::WouldBlock)
    ///     }
    /// }
    ///
    /// let mut pipeline = Pipeline::new();
    /// let src = pipeline.add_source("my_src", MySource { count: 0 });
    /// ```
    pub fn add_source<S: Source + 'static>(
        &mut self,
        name: impl Into<String>,
        source: S,
    ) -> NodeId {
        self.add_node(name, DynAsyncElement::new_box(SourceAdapter::new(source)))
    }

    /// Add a source element with an arena for buffer allocation.
    ///
    /// The arena provides pre-allocated buffer slots that the source can write into.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use parallax::pipeline::Pipeline;
    /// use parallax::element::{Source, ProduceContext, ProduceResult};
    /// use parallax::memory::SharedArena;
    /// use std::sync::Arc;
    ///
    /// struct MySource { sent: bool }
    /// impl Source for MySource {
    ///     fn produce(&mut self, ctx: &mut ProduceContext) -> parallax::Result<ProduceResult> {
    ///         if self.sent { return Ok(ProduceResult::Eos); }
    ///         self.sent = true;
    ///         ctx.output()[..5].copy_from_slice(b"hello");
    ///         Ok(ProduceResult::Produced(5))
    ///     }
    /// }
    ///
    /// let arena = SharedArena::new(1024, 4)?;
    /// let mut pipeline = Pipeline::new();
    /// let src = pipeline.add_source_with_arena("my_src", MySource { sent: false }, arena);
    /// ```
    pub fn add_source_with_arena<S: Source + 'static>(
        &mut self,
        name: impl Into<String>,
        source: S,
        arena: crate::memory::SharedArena,
    ) -> NodeId {
        self.add_node(
            name,
            DynAsyncElement::new_box(SourceAdapter::with_arena(source, arena)),
        )
    }

    /// Add a source element with a buffer pool for zero-allocation streaming.
    ///
    /// The pool provides pre-allocated buffers with backpressure when exhausted.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use parallax::pipeline::Pipeline;
    /// use parallax::element::{Source, ProduceContext, ProduceResult};
    /// use parallax::memory::FixedBufferPool;
    ///
    /// struct MySource { count: u32 }
    /// impl Source for MySource {
    ///     fn produce(&mut self, ctx: &mut ProduceContext) -> parallax::Result<ProduceResult> {
    ///         if self.count >= 10 { return Ok(ProduceResult::Eos); }
    ///         self.count += 1;
    ///         let mut pooled = ctx.acquire_buffer()?;
    ///         pooled.data_mut()[..4].copy_from_slice(&self.count.to_le_bytes());
    ///         pooled.set_len(4);
    ///         Ok(ProduceResult::OwnBuffer(pooled.into_buffer()))
    ///     }
    /// }
    ///
    /// let pool = FixedBufferPool::new(256, 4)?;
    /// let mut pipeline = Pipeline::new();
    /// let src = pipeline.add_source_with_pool("my_src", MySource { count: 0 }, pool);
    /// ```
    pub fn add_source_with_pool<S: Source + 'static>(
        &mut self,
        name: impl Into<String>,
        source: S,
        pool: std::sync::Arc<dyn BufferPool>,
    ) -> NodeId {
        self.add_node(
            name,
            DynAsyncElement::new_box(SourceAdapter::with_pool(source, pool)),
        )
    }

    /// Add a sink element to the pipeline.
    ///
    /// This automatically wraps the sink in a [`SinkAdapter`] for execution.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use parallax::pipeline::Pipeline;
    /// use parallax::element::{Sink, ConsumeContext};
    ///
    /// struct MySink;
    /// impl Sink for MySink {
    ///     fn consume(&mut self, ctx: &ConsumeContext) -> parallax::Result<()> {
    ///         println!("Received {} bytes", ctx.buffer().len());
    ///         Ok(())
    ///     }
    /// }
    ///
    /// let mut pipeline = Pipeline::new();
    /// let sink = pipeline.add_sink("my_sink", MySink);
    /// ```
    pub fn add_sink<S: Sink + 'static>(&mut self, name: impl Into<String>, sink: S) -> NodeId {
        self.add_node(name, DynAsyncElement::new_box(SinkAdapter::new(sink)))
    }

    /// Add a transform element to the pipeline.
    ///
    /// This automatically wraps the transform in a [`TransformAdapter`] for execution.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use parallax::pipeline::Pipeline;
    /// use parallax::element::{Transform, Output};
    /// use parallax::buffer::Buffer;
    ///
    /// struct UpperCase;
    /// impl Transform for UpperCase {
    ///     fn transform(&mut self, mut buffer: Buffer) -> parallax::Result<Output> {
    ///         buffer.data_mut().make_ascii_uppercase();
    ///         Ok(Output::Single(buffer))
    ///     }
    /// }
    ///
    /// let mut pipeline = Pipeline::new();
    /// let xfm = pipeline.add_transform("uppercase", UpperCase);
    /// ```
    pub fn add_transform<T: Transform + 'static>(
        &mut self,
        name: impl Into<String>,
        transform: T,
    ) -> NodeId {
        self.add_node(
            name,
            DynAsyncElement::new_box(TransformAdapter::new(transform)),
        )
    }

    /// Add an async source element to the pipeline.
    ///
    /// This automatically wraps the source in an
    /// [`AsyncSourceAdapter`](crate::element::AsyncSourceAdapter). Use this
    /// for sources doing real async I/O (network, device event loops), e.g.
    /// `AsyncTcpSrc` or `ZenohSrc`.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let src = ZenohSrc::new("demo/video/**").await?;
    /// let node = pipeline.add_async_source("zenoh-in", src);
    /// ```
    pub fn add_async_source<S: crate::element::AsyncSource + 'static>(
        &mut self,
        name: impl Into<String>,
        source: S,
    ) -> NodeId {
        self.add_node(
            name,
            DynAsyncElement::new_box(crate::element::AsyncSourceAdapter::new(source)),
        )
    }

    /// Add an async source with an arena to produce into.
    ///
    /// The async twin of [`add_source_with_arena`](Self::add_source_with_arena),
    /// for a source that writes through `ctx.output()` rather than bringing
    /// its own buffers (`AsyncVideoTestSrc` is one, and without an arena its
    /// first `produce` panics).
    pub fn add_async_source_with_arena<S: crate::element::AsyncSource + 'static>(
        &mut self,
        name: impl Into<String>,
        source: S,
        arena: crate::memory::SharedArena,
    ) -> NodeId {
        self.add_node(
            name,
            DynAsyncElement::new_box(crate::element::AsyncSourceAdapter::with_arena(
                source, arena,
            )),
        )
    }

    /// Add an async sink element to the pipeline.
    ///
    /// This automatically wraps the sink in an
    /// [`AsyncSinkAdapter`](crate::element::AsyncSinkAdapter). Use this for
    /// sinks doing real async I/O, e.g. `AsyncTcpSink` or `ZenohSink`.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let sink = ZenohSink::new("demo/video/cam0").await?;
    /// let node = pipeline.add_async_sink("zenoh-out", sink);
    /// ```
    pub fn add_async_sink<S: crate::element::AsyncSink + 'static>(
        &mut self,
        name: impl Into<String>,
        sink: S,
    ) -> NodeId {
        self.add_node(
            name,
            DynAsyncElement::new_box(crate::element::AsyncSinkAdapter::new(sink)),
        )
    }

    /// Add a muxer element (N inputs → 1 output) to the pipeline.
    ///
    /// This automatically wraps the muxer in a
    /// [`MuxerAdapter`](crate::element::MuxerAdapter). Use this for
    /// N-to-1 elements implementing [`Muxer`](crate::element::Muxer),
    /// e.g. `TsMuxElement`.
    ///
    /// Each input is delivered on the pad its link resolves to (#351):
    ///
    /// ```rust,ignore
    /// let mux = pipeline.add_muxer("mux", TsMuxElement::new(config)?);
    /// // By name — the names are the muxer's (`Muxer::pad_name`)…
    /// pipeline.link_pads(video_enc, "src", mux, "video_0")?;
    /// pipeline.link_pads(audio_enc, "src", mux, "audio_0")?;
    /// // …or plain `link`, which takes the pads no link named, in link order.
    /// ```
    ///
    /// A pad name the muxer does not declare is refused by `link_pads`; more
    /// plain links than pads is refused at `start()`.
    pub fn add_muxer<M: crate::element::Muxer + Send + 'static>(
        &mut self,
        name: impl Into<String>,
        muxer: M,
    ) -> NodeId {
        // Mirror of `add_demuxer`: register the declared pads under their
        // link names so `link_pads(.., mux, "audio_0")` validates. The default
        // "sink" pad stays — it is what plain `link()` attaches to.
        let pads: Vec<(String, crate::format::Caps)> = muxer
            .inputs()
            .iter()
            .map(|(pad, caps)| (muxer.pad_name(*pad), caps.clone()))
            .collect();
        let id = self.add_node(
            name,
            DynAsyncElement::new_box(crate::element::MuxerAdapter::new(muxer)),
        );
        if let Some(node) = self.get_node_mut(id) {
            for (pad_name, caps) in pads {
                if pad_name != "sink" {
                    node.add_input_pad(declared_pad(
                        pad_name,
                        crate::element::PadDirection::Input,
                        caps,
                    ));
                }
            }
        }
        id
    }

    /// Add a demuxer element (1 input → N outputs) to the pipeline.
    ///
    /// This automatically wraps the demuxer in a
    /// [`DemuxerAdapter`](crate::element::DemuxerAdapter). Each routed buffer
    /// is delivered only to the links attached under its pad's name:
    ///
    /// ```rust,ignore
    /// let demux = pipeline.add_demuxer("demux", my_demuxer);
    /// pipeline.link_pads(demux, "video", video_sink, "sink")?;
    /// pipeline.link_pads(demux, "audio", audio_sink, "sink")?;
    /// ```
    ///
    /// A demuxer that owns its reader (see
    /// [`Demuxer::produce`](crate::element::Demuxer::produce)) needs no input
    /// link — the executor drives it as the pipeline's source.
    pub fn add_demuxer<D: crate::element::Demuxer + Send + 'static>(
        &mut self,
        name: impl Into<String>,
        demuxer: D,
    ) -> NodeId {
        // Register the demuxer's declared pads under their routing names, so
        // link_pads(demux, "video", ..) validates. The default "src" pad the
        // node constructor adds stays, and nothing is routed to it: a link
        // made on it gets no buffers, and the demuxer task says so.
        let pads: Vec<(String, crate::format::Caps)> = demuxer
            .outputs()
            .iter()
            .map(|(pad, caps)| (demuxer.pad_name(*pad), caps.clone()))
            .collect();
        let id = self.add_node(
            name,
            DynAsyncElement::new_box(crate::element::DemuxerAdapter::new(demuxer)),
        );
        if let Some(node) = self.get_node_mut(id) {
            for (pad_name, caps) in pads {
                if pad_name != "src" {
                    node.add_output_pad(declared_pad(
                        pad_name,
                        crate::element::PadDirection::Output,
                        caps,
                    ));
                }
            }
        }
        id
    }

    /// Add an async transform element to the pipeline.
    ///
    /// This automatically wraps the transform in an
    /// [`AsyncTransformAdapter`](crate::element::AsyncTransformAdapter).
    pub fn add_async_transform<T: crate::element::AsyncTransform + 'static>(
        &mut self,
        name: impl Into<String>,
        transform: T,
    ) -> NodeId {
        self.add_node(
            name,
            DynAsyncElement::new_box(crate::element::AsyncTransformAdapter::new(transform)),
        )
    }

    /// Get a node by ID.
    pub fn get_node(&self, id: NodeId) -> Option<&Node> {
        self.graph.node_weight(id.0)
    }

    /// Get a mutable reference to a node by ID.
    pub fn get_node_mut(&mut self, id: NodeId) -> Option<&mut Node> {
        self.graph.node_weight_mut(id.0)
    }

    /// Get a node ID by name.
    pub fn get_node_id(&self, name: &str) -> Option<NodeId> {
        self.nodes_by_name.get(name).copied()
    }

    /// Get a reference to an element by name, downcasting to the concrete type.
    ///
    /// This enables GStreamer-like element retrieval after pipeline creation:
    ///
    /// ```rust,ignore
    /// use parallax::pipeline::Pipeline;
    /// use parallax::elements::io::FileSrc;
    ///
    /// let mut pipeline = Pipeline::new();
    /// let src = pipeline.add_source("filesrc", FileSrc::new("input.bin"));
    /// // ... later ...
    /// if let Some(filesrc) = pipeline.get_element::<FileSrc>("filesrc") {
    ///     println!("Reading from: {}", filesrc.path());
    /// }
    /// ```
    ///
    /// Returns `None` if:
    /// - No element with that name exists
    /// - The element has been taken for execution
    /// - The element type doesn't match `T`
    pub fn get_element<T: 'static>(&self, name: &str) -> Option<&T> {
        let node_id = self.get_node_id(name)?;
        let node = self.get_node(node_id)?;
        let element = node.element.as_ref()?;
        element.as_any().downcast_ref::<T>()
    }

    /// Get a mutable reference to an element by name, downcasting to the concrete type.
    ///
    /// This enables modifying element properties after pipeline creation:
    ///
    /// ```rust,ignore
    /// use parallax::pipeline::Pipeline;
    /// use parallax::elements::io::FileSrc;
    ///
    /// let mut pipeline = Pipeline::new();
    /// let src = pipeline.add_source("filesrc", FileSrc::new("input.bin"));
    /// // ... later ...
    /// if let Some(filesrc) = pipeline.get_element_mut::<FileSrc>("filesrc") {
    ///     filesrc.set_path("other.bin");
    /// }
    /// ```
    ///
    /// Returns `None` if:
    /// - No element with that name exists
    /// - The element has been taken for execution
    /// - The element type doesn't match `T`
    pub fn get_element_mut<T: 'static>(&mut self, name: &str) -> Option<&mut T> {
        let node_id = self.get_node_id(name)?;
        let node = self.get_node_mut(node_id)?;
        let element = node.element.as_mut()?;
        element.as_any_mut().downcast_mut::<T>()
    }

    /// Link two nodes with default pad names.
    ///
    /// Creates an edge from `src` to `sink` using the default "src" and "sink" pads.
    pub fn link(&mut self, src: NodeId, sink: NodeId) -> Result<LinkId> {
        self.link_pads(src, "src", sink, "sink")
    }

    /// Link two nodes, dropping buffers on this branch when it falls behind.
    ///
    /// The fan-out knob. Several links may leave one src-pad — that is how
    /// parallax does 1-to-N, since buffers are refcounted clones — but a
    /// [`Block`](LinkPolicy::Block) branch that fills its channel back-pressures
    /// the source and therefore **every sibling branch**. So a cheap 2 fps
    /// preview stalls a full-rate H.264 branch, which is the opposite of what
    /// anyone predicts.
    ///
    /// Make the branch that is allowed to fall behind lossy:
    ///
    /// ```rust,ignore
    /// pipeline.link(camera, encoder)?;         // must not lose frames
    /// pipeline.link_lossy(camera, preview)?;   // may; it degrades alone
    /// ```
    ///
    /// This uses [`LinkPolicy::DropNewest`] (incoming buffers are shed while
    /// the queue is full). A live-preview branch that should always show the
    /// freshest frame instead wants
    /// `link_with(src, sink, LinkPolicy::DropOldest)`.
    ///
    /// EOS is still delivered blocking, whatever the policy.
    pub fn link_lossy(&mut self, src: NodeId, sink: NodeId) -> Result<LinkId> {
        self.link_with(src, sink, LinkPolicy::DropNewest)
    }

    /// Link two nodes with an explicit [`LinkPolicy`], using default pad names.
    pub fn link_with(&mut self, src: NodeId, sink: NodeId, policy: LinkPolicy) -> Result<LinkId> {
        self.link_pads_full(src, "src", sink, "sink", policy, None)
    }

    /// Link two nodes with specific pad names.
    pub fn link_pads(
        &mut self,
        src: NodeId,
        src_pad: &str,
        sink: NodeId,
        sink_pad: &str,
    ) -> Result<LinkId> {
        self.link_pads_full(src, src_pad, sink, sink_pad, LinkPolicy::default(), None)
    }

    /// Link two nodes with specific pad names and an explicit [`LinkPolicy`].
    pub fn link_pads_with(
        &mut self,
        src: NodeId,
        src_pad: &str,
        sink: NodeId,
        sink_pad: &str,
        policy: LinkPolicy,
    ) -> Result<LinkId> {
        self.link_pads_full(src, src_pad, sink, sink_pad, policy, None)
    }

    /// Link two nodes, specifying every property of the link.
    ///
    /// `capacity` overrides
    /// [`ExecutorConfig::channel_capacity`](crate::pipeline::ExecutorConfig) for
    /// this link alone — a deep queue on a bursty branch, a shallow one where
    /// latency matters more than smoothness.
    pub fn link_pads_full(
        &mut self,
        src: NodeId,
        src_pad: &str,
        sink: NodeId,
        sink_pad: &str,
        policy: LinkPolicy,
        capacity: Option<usize>,
    ) -> Result<LinkId> {
        // Validate source node and pad
        let src_node = self
            .graph
            .node_weight(src.0)
            .ok_or_else(|| Error::Pipeline("source node not found".into()))?;

        if !src_node.output_pads.iter().any(|p| p.name() == src_pad) {
            return Err(Error::Pipeline(format!(
                "source node '{}' has no output pad '{}' (its pads: {})",
                src_node.name,
                src_pad,
                pad_list(&src_node.output_pads)
            )));
        }

        // Validate sink node and pad
        let sink_node = self
            .graph
            .node_weight(sink.0)
            .ok_or_else(|| Error::Pipeline("sink node not found".into()))?;

        if !sink_node.input_pads.iter().any(|p| p.name() == sink_pad) {
            return Err(Error::Pipeline(format!(
                "sink node '{}' has no input pad '{}' (its pads: {})",
                sink_node.name,
                sink_pad,
                pad_list(&sink_node.input_pads)
            )));
        }

        // Only muxers consume more than one input (#183): every other node
        // type reads exactly one input branch, and the executor would
        // silently discard the rest — `src_a ! sink` + `src_b ! sink` used
        // to compile and lose src_b's stream without a word.
        if sink_node.element_type() != crate::element::ElementType::Muxer {
            let already_fed = self
                .graph
                .graph()
                .neighbors_directed(sink.0, daggy::petgraph::Direction::Incoming)
                .next()
                .is_some();
            if already_fed {
                return Err(Error::Pipeline(format!(
                    "'{}' already has an input link; only muxers accept multiple inputs — \
                     a {:?} reads a single input and the extra branch would be silently \
                     dropped. Use a Muxer to merge streams.",
                    sink_node.name,
                    sink_node.element_type(),
                )));
            }
        }

        // Create the link
        let mut link = Link::with_pads(src_pad, sink_pad).with_policy(policy);
        link.capacity = capacity;
        let id = self
            .add_link(src.0, sink.0, link, Identity::New)
            .map_err(|()| Error::Pipeline("linking would create a cycle".into()))?;

        // Invalidate negotiation since the graph has changed
        self.negotiation = None;

        Ok(id)
    }

    /// Put `link` in the graph. **The only place an edge is added**, because
    /// it is where a link gets its identity: a [`LinkId`] is the link's
    /// `order`, so an edge added with the default one would answer to the
    /// first link's id. A new link takes the next number; the hop that
    /// stands in for a spliced link keeps the number it had.
    fn add_link(
        &mut self,
        src: NodeIndex,
        sink: NodeIndex,
        mut link: Link,
        identity: Identity,
    ) -> std::result::Result<LinkId, ()> {
        if identity == Identity::New {
            link.order = self.link_counter;
            self.link_counter += 1;
        }
        let id = LinkId(link.order);
        debug_assert!(
            self.edge_of(id).is_none(),
            "two links would answer to {id:?}"
        );
        // daggy refuses an edge that would close a cycle.
        self.graph.add_edge(src, sink, link).map_err(|_| ())?;
        Ok(id)
    }

    /// The edge `id` is today. Edge indices move when the graph is edited;
    /// a link's `order` does not, and is what its id holds.
    fn edge_of(&self, id: LinkId) -> Option<EdgeIndex> {
        self.graph
            .graph()
            .edge_references()
            .find(|edge| edge.weight().order == id.0)
            .map(|edge| edge.id())
    }

    /// What negotiation settled for the edge at `edge`, if it has run.
    fn negotiated(&self, edge: EdgeIndex) -> Option<&crate::negotiation::LinkNegotiation> {
        self.negotiation.as_ref()?.link_caps.get(&edge.index())
    }

    /// Get all source nodes (nodes with no incoming edges).
    pub fn sources(&self) -> Vec<NodeId> {
        self.graph
            .graph()
            .node_indices()
            .filter(|&idx| {
                self.graph
                    .graph()
                    .neighbors_directed(idx, daggy::petgraph::Direction::Incoming)
                    .count()
                    == 0
            })
            .map(NodeId)
            .collect()
    }

    /// Get all sink nodes (nodes with no outgoing edges).
    pub fn sinks(&self) -> Vec<NodeId> {
        self.graph
            .graph()
            .node_indices()
            .filter(|&idx| {
                self.graph
                    .graph()
                    .neighbors_directed(idx, daggy::petgraph::Direction::Outgoing)
                    .count()
                    == 0
            })
            .map(NodeId)
            .collect()
    }

    // ========================================================================
    // Pad Probes
    // ========================================================================

    /// Add a probe to a pad.
    ///
    /// The callback will be invoked whenever matching data flows through the pad.
    /// Returns a [`ProbeId`] for later removal.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use parallax::pipeline::probe::{PadRef, ProbeType, ProbeReturn, ProbeData};
    ///
    /// let pad = PadRef::src(src_id);
    /// let probe_id = pipeline.add_probe(pad, ProbeType::BUFFER, |data| {
    ///     if let ProbeData::Buffer(buf) = data {
    ///         println!("Buffer: {} bytes", buf.len());
    ///     }
    ///     ProbeReturn::Ok
    /// });
    /// ```
    #[must_use]
    pub fn add_probe<F>(&self, pad: PadRef, probe_type: ProbeType, callback: F) -> ProbeId
    where
        F: FnMut(ProbeData<'_>) -> ProbeReturn + Send + 'static,
    {
        self.probe_registry.add(pad, probe_type, callback)
    }

    /// Remove a probe by ID.
    ///
    /// Returns `true` if the probe was found and removed.
    pub fn remove_probe(&self, id: ProbeId) -> bool {
        self.probe_registry.remove(id)
    }

    /// Get the probe registry (for executor access).
    pub fn probe_registry(&self) -> &ProbeRegistry {
        &self.probe_registry
    }

    // ========================================================================
    // Tracers
    // ========================================================================

    /// Get the tracer registry.
    pub fn tracer_registry(&self) -> &TracerRegistry {
        &self.tracer_registry
    }

    /// Set a custom tracer registry (replaces the env-var-initialized one).
    pub fn set_tracer_registry(&mut self, registry: TracerRegistry) {
        self.tracer_registry = registry;
    }

    /// Get a snapshot of pipeline statistics.
    pub fn stats_snapshot(&self) -> PipelineStats {
        let elements = self
            .graph
            .graph()
            .node_indices()
            .map(|idx| {
                let node = self.graph.node_weight(idx).unwrap();
                ElementStats {
                    name: node.name().to_string(),
                    element_type: format!("{:?}", node.element_type()),
                }
            })
            .collect();

        PipelineStats {
            state: self.state,
            element_count: self.graph.graph().node_count(),
            link_count: self.graph.graph().edge_count(),
            elements,
        }
    }

    /// Dump DOT graph to `PARALLAX_DOT_DIR` if the env var is set.
    ///
    /// Called automatically during state transitions. The filename includes
    /// the state name for easy chronological inspection.
    pub fn dump_dot_if_env(&self, state_label: &str) {
        if let Ok(dir) = std::env::var("PARALLAX_DOT_DIR") {
            let filename = format!("{}/pipeline_{}.dot", dir, state_label);
            if let Err(e) = std::fs::write(&filename, self.to_dot()) {
                tracing::warn!("Failed to write DOT file {}: {}", filename, e);
            } else {
                tracing::debug!("DOT graph written to {}", filename);
            }
        }
    }

    // ========================================================================
    // Seeking and Queries
    // ========================================================================

    /// Query whether any source in the pipeline supports seeking.
    pub fn query_seekable(&self) -> crate::pipeline::seek::SeekableQuery {
        // Same fold as PipelineHandle::query_seekable — shared helper so
        // the pre-start and runtime answers cannot drift.
        let answers: Vec<_> = self
            .sources()
            .into_iter()
            .filter_map(|src_id| self.get_node(src_id))
            .filter_map(|node| node.element.as_ref())
            .map(|element| (element.is_seekable(), element.source_query_duration()))
            .collect();
        // Every node, not just the sources: a translating demuxer is what
        // turns a byte-seekable source into a TIME-seekable pipeline.
        let translations: Vec<_> = self
            .graph
            .graph()
            .node_indices()
            .filter_map(|idx| self.graph.graph().node_weight(idx))
            .filter_map(|node| node.element.as_ref())
            .flat_map(|element| element.seek_translations())
            .collect();
        crate::pipeline::seek::aggregate_seekable(
            answers.iter().map(|(s, d)| (*s, d.as_ref())),
            &translations,
        )
    }

    /// Query the current position from source elements.
    ///
    /// Returns the position from the first source that reports one.
    /// Only works when the pipeline is not running (elements not yet taken).
    pub fn query_position(&self) -> Option<crate::pipeline::seek::PositionQuery> {
        for src_id in self.sources() {
            if let Some(node) = self.get_node(src_id)
                && let Some(ref element) = node.element
                && let Some(pos) = element.source_query_position()
            {
                return Some(pos);
            }
        }
        None
    }

    /// Query the total duration from source elements.
    ///
    /// Returns the duration from the first source that reports one.
    /// Only works when the pipeline is not running (elements not yet taken).
    pub fn query_duration(&self) -> Option<crate::pipeline::seek::DurationQuery> {
        for src_id in self.sources() {
            if let Some(node) = self.get_node(src_id)
                && let Some(ref element) = node.element
                && let Some(dur) = element.source_query_duration()
            {
                return Some(dur);
            }
        }
        None
    }

    /// Aggregate the declared element latency (#184): each element's
    /// [`latency()`](crate::element::AsyncElementDyn::latency) is summed
    /// along every source→sink path and the worst path wins. `None` when no
    /// element declares one — an all-default pipeline has nothing honest to
    /// report. Snapshotted by `Executor::start` into
    /// `PipelineHandle::latency()` and posted as
    /// [`MessageKind::LatencyChanged`](crate::pipeline::bus::MessageKind::LatencyChanged).
    pub fn query_latency(&self) -> Option<crate::pipeline::seek::LatencyRange> {
        use crate::clock::ClockTime;
        use crate::pipeline::seek::LatencyRange;

        fn cumulative(
            p: &Pipeline,
            id: NodeId,
            memo: &mut HashMap<NodeId, LatencyRange>,
            any: &mut bool,
        ) -> LatencyRange {
            if let Some(v) = memo.get(&id) {
                return *v;
            }
            let own = p
                .get_node(id)
                .and_then(|n| n.element.as_ref())
                .and_then(|e| e.latency());
            if own.is_some() {
                *any = true;
            }
            let own = own.unwrap_or(LatencyRange::fixed(ClockTime::ZERO));
            let worst_parent = p
                .parents(id)
                .into_iter()
                .map(|(pid, _)| cumulative(p, pid, memo, any))
                .max_by_key(|r| r.max.nanos())
                .unwrap_or(LatencyRange::fixed(ClockTime::ZERO));
            let total = worst_parent.plus(own);
            memo.insert(id, total);
            total
        }

        let mut memo = HashMap::new();
        let mut any = false;
        let worst = self
            .sinks()
            .into_iter()
            .map(|s| cumulative(self, s, &mut memo, &mut any))
            .max_by_key(|r| r.max.nanos());
        if any { worst } else { None }
    }

    /// Send an upstream event to all source elements.
    ///
    /// Returns `true` if any source handled the event.
    /// Only works when the pipeline is not running (elements not yet taken).
    pub fn send_event_upstream(&mut self, event: &crate::event::Event) -> bool {
        let source_ids = self.sources();
        let mut handled = false;
        for src_id in source_ids {
            if let Some(node) = self.get_node_mut(src_id)
                && let Some(ref mut element) = node.element
                && element.handle_upstream_event(event).is_handled()
            {
                handled = true;
            }
        }
        handled
    }

    /// Perform a seek operation on a stopped pipeline.
    ///
    /// Sends the seek event upstream to source elements. For seeking on
    /// a running pipeline, use [`PipelineHandle`](super::PipelineHandle).
    pub fn seek(&mut self, event: &crate::event::SeekEvent) -> Result<bool> {
        let seek_event = crate::event::Event::Seek(event.clone());
        Ok(self.send_event_upstream(&seek_event))
    }

    /// Simple seek to a byte position.
    pub fn seek_bytes(&mut self, position: u64) -> Result<bool> {
        let event = crate::event::SeekEvent::new_bytes(position);
        self.seek(&event)
    }

    /// Simple seek to a time position.
    pub fn seek_time(&mut self, position: crate::clock::ClockTime) -> Result<bool> {
        let event = crate::event::SeekEvent::new_time(position);
        self.seek(&event)
    }

    /// Get the children (downstream nodes) of a node.
    pub fn children(&self, id: NodeId) -> Vec<(NodeId, &Link)> {
        self.graph
            .children(id.0)
            .iter(&self.graph)
            .map(|(edge_idx, node_idx)| {
                let link = self.graph.edge_weight(edge_idx).unwrap();
                (NodeId(node_idx), link)
            })
            .collect()
    }

    /// Get all node IDs in the pipeline.
    pub fn node_ids(&self) -> Vec<NodeId> {
        self.graph.graph().node_indices().map(NodeId).collect()
    }

    /// Get the parents (upstream nodes) of a node.
    pub fn parents(&self, id: NodeId) -> Vec<(NodeId, &Link)> {
        self.graph
            .parents(id.0)
            .iter(&self.graph)
            .map(|(edge_idx, node_idx)| {
                let link = self.graph.edge_weight(edge_idx).unwrap();
                (NodeId(node_idx), link)
            })
            .collect()
    }

    /// Get the number of nodes in the pipeline.
    pub fn node_count(&self) -> usize {
        self.graph.node_count()
    }

    /// Get the number of edges (links) in the pipeline.
    pub fn edge_count(&self) -> usize {
        self.graph.edge_count()
    }

    /// Check if the pipeline is empty.
    pub fn is_empty(&self) -> bool {
        self.graph.node_count() == 0
    }

    /// Validate the pipeline structure.
    ///
    /// Checks that:
    /// - All nodes are connected
    /// - There is at least one source and one sink
    /// - No dangling pads
    pub fn validate(&self) -> Result<()> {
        if !self.construction_errors.is_empty() {
            return Err(Error::Pipeline(self.construction_errors.join("; ")));
        }
        if self.is_empty() {
            return Err(Error::Pipeline("pipeline is empty".into()));
        }

        let sources = self.sources();
        let sinks = self.sinks();

        if sources.is_empty() {
            return Err(Error::Pipeline("pipeline has no source nodes".into()));
        }

        if sinks.is_empty() {
            return Err(Error::Pipeline("pipeline has no sink nodes".into()));
        }

        // Verify all source nodes can actually act as sources. Demuxers are
        // allowed here: one that owns its reader (Demuxer::produce) is a
        // legitimate pipeline source with routed output pads (#76).
        for src_id in &sources {
            let node = self.get_node(*src_id).unwrap();
            if !matches!(
                node.element_type(),
                ElementType::Source | ElementType::Demuxer
            ) {
                return Err(Error::Pipeline(format!(
                    "node '{}' has no inputs but is not a Source element",
                    node.name()
                )));
            }
        }

        // Verify all sink nodes are actually Sink elements
        for sink_id in &sinks {
            let node = self.get_node(*sink_id).unwrap();
            if node.element_type() != ElementType::Sink {
                return Err(Error::Pipeline(format!(
                    "node '{}' has no outputs but is not a Sink element",
                    node.name()
                )));
            }
        }

        Ok(())
    }

    // ========================================================================
    // Introspection API
    // ========================================================================

    /// Iterate over all nodes in the pipeline.
    ///
    /// Returns an iterator of (NodeId, &Node) pairs.
    ///
    /// # Example
    ///
    /// ```rust
    /// use parallax::pipeline::Pipeline;
    ///
    /// let pipeline = Pipeline::parse("nullsource ! passthrough ! nullsink").unwrap();
    /// for (id, node) in pipeline.nodes() {
    ///     println!("{}: {:?}", node.name(), node.element_type());
    /// }
    /// ```
    pub fn nodes(&self) -> impl Iterator<Item = (NodeId, &Node)> {
        self.graph
            .graph()
            .node_indices()
            .map(|idx| (NodeId(idx), self.graph.node_weight(idx).unwrap()))
    }

    /// Iterate over all links in the pipeline with full information.
    ///
    /// Returns an iterator of `LinkInfo` structs containing source/sink
    /// information and negotiated formats (if negotiation has been run).
    ///
    /// # Example
    ///
    /// ```rust
    /// use parallax::pipeline::Pipeline;
    ///
    /// let pipeline = Pipeline::parse("nullsource ! passthrough ! nullsink").unwrap();
    /// for link in pipeline.links() {
    ///     println!("{} -> {}", link.source_name, link.sink_name);
    ///     if let Some(format) = &link.negotiated_format {
    ///         println!("  format: {:?}", format);
    ///     }
    /// }
    /// ```
    pub fn links(&self) -> impl Iterator<Item = LinkInfo> + '_ {
        self.graph.graph().edge_references().map(|edge| {
            let src_idx = edge.source();
            let sink_idx = edge.target();
            let link = edge.weight();
            let link_id = LinkId(link.order);

            let src_node = self.graph.node_weight(src_idx).unwrap();
            let sink_node = self.graph.node_weight(sink_idx).unwrap();

            // Look up negotiation results if available
            let (negotiated_format, negotiated_memory) = self
                .negotiated(edge.id())
                .map(|cap| (Some(cap.format.clone()), Some(cap.memory_type)))
                .unwrap_or((None, None));

            LinkInfo {
                id: link_id,
                source_id: NodeId(src_idx),
                source_name: src_node.name().to_string(),
                source_pad: link.src_pad.clone(),
                sink_id: NodeId(sink_idx),
                sink_name: sink_node.name().to_string(),
                sink_pad: link.sink_pad.clone(),
                negotiated_format,
                negotiated_memory,
            }
        })
    }

    /// Get information about a specific link by ID.
    pub fn get_link(&self, id: LinkId) -> Option<LinkInfo> {
        let edge = self.edge_of(id)?;
        let (src_idx, sink_idx) = self.graph.graph().edge_endpoints(edge)?;
        let link = self.graph.edge_weight(edge)?;
        let src_node = self.graph.node_weight(src_idx)?;
        let sink_node = self.graph.node_weight(sink_idx)?;

        let (negotiated_format, negotiated_memory) = self
            .negotiated(edge)
            .map(|cap| (Some(cap.format.clone()), Some(cap.memory_type)))
            .unwrap_or((None, None));

        Some(LinkInfo {
            id,
            source_id: NodeId(src_idx),
            source_name: src_node.name().to_string(),
            source_pad: link.src_pad.clone(),
            sink_id: NodeId(sink_idx),
            sink_name: sink_node.name().to_string(),
            sink_pad: link.sink_pad.clone(),
            negotiated_format,
            negotiated_memory,
        })
    }

    /// Monitor a link's channel occupancy, deriving watermarks from its
    /// resolved capacity (80 % high / 20 % low).
    ///
    /// The returned [`FlowStateHandle`](crate::pipeline::flow::FlowStateHandle)
    /// is driven by the executor at runtime — `Busy` when the link's channel
    /// fills past the high mark, back to `Ready` when it drains to the low
    /// mark. Wire it into a live source's `set_flow_state` *before* start;
    /// the source checks `should_produce()` and skips capture work while
    /// the link is backed up:
    ///
    /// ```rust,ignore
    /// let link = pipeline.link_with(cam, enc, LinkPolicy::DropNewest)?;
    /// let flow = pipeline.monitor_link(link)?;
    /// pipeline.get_element_mut::<V4l2Src>("cam").unwrap().set_flow_state(flow);
    /// ```
    ///
    /// Links crossing an RT/bridge boundary are not monitored (the RT path
    /// carries no channel to observe).
    pub fn monitor_link(&mut self, id: LinkId) -> Result<crate::pipeline::flow::FlowStateHandle> {
        let link = self
            .edge_of(id)
            .and_then(|edge| self.graph.edge_weight_mut(edge))
            .ok_or_else(|| Error::Pipeline("link not found".into()))?;
        let state = link
            .flow_state
            .get_or_insert_with(crate::pipeline::flow::new_flow_state);
        Ok(state.clone())
    }

    /// [`monitor_link`](Self::monitor_link) with explicit watermarks
    /// instead of the capacity-derived 80/20 defaults.
    pub fn monitor_link_with(
        &mut self,
        id: LinkId,
        marks: crate::pipeline::flow::WaterMarks,
    ) -> Result<crate::pipeline::flow::FlowStateHandle> {
        {
            let link = self
                .edge_of(id)
                .and_then(|edge| self.graph.edge_weight_mut(edge))
                .ok_or_else(|| Error::Pipeline("link not found".into()))?;
            link.watermarks = Some(marks);
        }
        self.monitor_link(id)
    }

    /// Get the negotiated format for a specific link.
    ///
    /// Returns `None` if negotiation hasn't been run or the link doesn't exist.
    pub fn link_format(&self, id: LinkId) -> Option<&MediaFormat> {
        self.negotiated(self.edge_of(id)?).map(|cap| &cap.format)
    }

    /// Get the negotiated memory type for a specific link.
    ///
    /// Returns `None` if negotiation hasn't been run or the link doesn't exist.
    pub fn link_memory_type(&self, id: LinkId) -> Option<MemoryType> {
        self.negotiated(self.edge_of(id)?)
            .map(|cap| cap.memory_type)
    }

    /// Check if negotiation has been performed.
    pub fn is_negotiated(&self) -> bool {
        self.negotiation.is_some()
    }

    /// The negotiated memory type on `node`'s first outgoing link (#145).
    ///
    /// The executor delivers this to each source via
    /// `set_negotiated_memory`, right after `set_output_budget` — finally a
    /// consumer for [`link_memory_type`](Self::link_memory_type). Sources
    /// have one output; for a multi-output node this reports the first
    /// link, which is fine for the gate's purpose (a source emitting
    /// dmabuf into mixed consumers needs `memorycopy` on the CPU branches
    /// anyway).
    pub fn node_output_memory_type(&self, id: NodeId) -> Option<MemoryType> {
        self.graph
            .children(id.0)
            .iter(&self.graph)
            .next()
            .and_then(|(edge_idx, _)| self.negotiated(edge_idx))
            .map(|cap| cap.memory_type)
    }

    /// Whether raw video reaches `node`: some link into it was negotiated as
    /// such.
    ///
    /// The link's format rather than the element's own declaration, because
    /// a sink that takes anything (an `AppSink`) is one of pictures behind a
    /// decoder and one of bytes elsewhere.
    pub(crate) fn takes_pictures(&self, id: NodeId) -> bool {
        self.graph
            .parents(id.0)
            .iter(&self.graph)
            .any(|(edge_idx, _)| {
                self.negotiated(edge_idx)
                    .is_some_and(|cap| matches!(cap.format, MediaFormat::VideoRaw(_)))
            })
    }

    /// Get the full negotiation result (if negotiation has been run).
    pub fn negotiation_result(&self) -> Option<&NegotiationResult> {
        self.negotiation.as_ref()
    }

    /// Get the list of converters that need to be inserted (if any).
    ///
    /// After negotiation, this returns the converters that should be
    /// inserted to bridge incompatible formats between elements. After a
    /// successful [`prepare`](Self::prepare) it is empty: `prepare()` inserts
    /// what each negotiation pass finds until one finds nothing (#739).
    pub fn pending_converters(&self) -> &[ConverterInsertion] {
        self.negotiation
            .as_ref()
            .map(|n| n.converters.as_slice())
            .unwrap_or(&[])
    }

    // ========================================================================
    // Caps Negotiation
    // ========================================================================

    /// Run caps negotiation on the pipeline.
    ///
    /// This analyzes all elements' input/output caps and finds compatible
    /// formats for each link. After calling this, you can query negotiated
    /// formats via `links()`, `link_format()`, etc.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use parallax::pipeline::Pipeline;
    ///
    /// let mut pipeline = Pipeline::parse("videotestsrc ! videoconvert ! displaysink")?;
    /// pipeline.negotiate()?;
    ///
    /// for link in pipeline.links() {
    ///     println!("{} -> {}: {:?}",
    ///         link.source_name,
    ///         link.sink_name,
    ///         link.negotiated_format);
    /// }
    /// ```
    pub fn negotiate(&mut self) -> Result<()> {
        self.negotiate_with_registry(None)
    }

    /// Run caps negotiation with a custom converter registry.
    ///
    /// The converter registry allows automatic insertion of format converters
    /// when direct negotiation fails.
    pub fn negotiate_with_registry(&mut self, registry: Option<ConverterRegistry>) -> Result<()> {
        let mut solver = NegotiationSolver::new();

        if let Some(reg) = registry {
            solver = solver.with_converters(reg);
        }

        // Collect element caps
        for (node_id, node) in self.nodes() {
            let element_caps = self.collect_element_caps(node_id, node)?;
            solver.add_element(element_caps);
        }

        // Collect links
        for (link_idx, edge) in self.graph.graph().edge_references().enumerate() {
            let src_node = self.graph.node_weight(edge.source()).unwrap();
            let sink_node = self.graph.node_weight(edge.target()).unwrap();
            let link = edge.weight();

            solver.add_link(NegLinkInfo {
                id: link_idx,
                source_element: src_node.name().to_string(),
                source_pad: link.src_pad.clone(),
                sink_element: sink_node.name().to_string(),
                sink_pad: link.sink_pad.clone(),
            });
        }

        // Run negotiation
        let result = solver
            .solve()
            .map_err(|e| Error::Negotiation(e.to_string()))?;

        self.negotiation = Some(result);
        self.converters_unsettled = false;
        Ok(())
    }

    /// Insert converters that were identified during negotiation.
    ///
    /// This method takes converters from `pending_converters()` and inserts them
    /// into the pipeline graph. After insertion, it re-runs negotiation, with a
    /// registry `registry` builds, to ensure the new elements are properly
    /// integrated. That pass can find more converters to insert:
    /// [`insert_converters`](Self::insert_converters) calls this until one
    /// finds none.
    fn insert_pending_converters(&mut self, registry: fn() -> ConverterRegistry) -> Result<()> {
        // Build a map from link_id to edge info before modifying the graph.
        let mut link_info: HashMap<usize, (NodeIndex, NodeIndex, Link)> = HashMap::new();
        for (idx, edge) in self.graph.graph().edge_references().enumerate() {
            link_info.insert(idx, (edge.source(), edge.target(), edge.weight().clone()));
        }

        // Take the insertions out of the negotiation result.
        let insertions: Vec<_> = self
            .negotiation
            .take()
            .map(|n| n.converters)
            .unwrap_or_default();

        if insertions.is_empty() {
            return Ok(());
        }

        for insertion in insertions {
            let Some((src_idx, sink_idx, link)) = link_info.get(&insertion.link_id).cloned() else {
                tracing::warn!(
                    "Converter insertion: link {} not found, skipping",
                    insertion.link_id
                );
                continue;
            };

            tracing::info!(
                "Inserting converter chain for link {}: {}",
                insertion.link_id,
                insertion.reason
            );

            // Instantiate the whole chain first: each converter is told what it
            // is bridging, so it can configure its target.
            let mut chain_ids = Vec::with_capacity(insertion.chain.len());
            for step in &insertion.chain {
                let element = (step.factory)(&insertion.request);
                let name = self.unique_node_name(&format!("auto_{}", step.info.name));
                let adapted: Box<DynAsyncElement<'static>> =
                    DynAsyncElement::new_box(TransformAdapter::new(element));
                chain_ids.push(self.add_node(&name, adapted));
            }

            // Remove the original edge once, then splice the chain in sequence.
            // Found by what it is, not by its ends: two nodes can be linked
            // twice, pad to pad.
            let edge_to_remove = self.edge_of(LinkId(link.order));

            if let Some(edge_idx) = edge_to_remove {
                self.graph.remove_edge(edge_idx);
            }

            let cycle = |()| Error::Negotiation("converter insertion would create a cycle".into());

            let mut upstream = src_idx;
            let mut upstream_pad = link.src_pad.clone();
            for converter_id in &chain_ids {
                // A hop of the chain's own: one element's output feeding
                // the next. A link like any other, with an identity of its
                // own.
                let hop = Link::with_pads(&upstream_pad, "sink");
                self.add_link(upstream, converter_id.0, hop, Identity::New)
                    .map_err(cycle)?;
                upstream = converter_id.0;
                upstream_pad = "src".to_string();
            }

            // The last hop is the one the original sink sees, and it *is*
            // the link the application made, with another element feeding
            // it. So it keeps everything that link was given (#362): its
            // place in link order — a converter in front of a muxer must
            // not change which pad that input lands on (#351) — and its
            // policy, capacity and monitoring. Those are about the queue in
            // front of the consumer, and this is that queue. Dropped, a
            // branch declared lossy so that it could not hold up its
            // siblings went back to blocking them the moment negotiation
            // put a `videoconvert` on it, and the `LinkId` the application
            // held named nothing.
            let mut last = link.clone();
            last.src_pad = upstream_pad;
            self.add_link(upstream, sink_idx, last, Identity::Kept)
                .map_err(cycle)?;
        }

        // Re-negotiate with the new elements in place.
        self.negotiate_with_registry(Some(registry()))
    }

    /// A node name derived from `base` that is not already taken.
    ///
    /// Auto-inserted converters used to all be called `auto_{factory}`, and
    /// `nodes_by_name` is last-write-wins — so two of them in one graph (which a
    /// chain guarantees) made every earlier one unaddressable.
    fn unique_node_name(&self, base: &str) -> String {
        if !self.nodes_by_name.contains_key(base) {
            return base.to_string();
        }
        (1..)
            .map(|n| format!("{base}_{n}"))
            .find(|name| !self.nodes_by_name.contains_key(name))
            .expect("infinite range yields a free name")
    }

    /// Collect caps from an element for negotiation.
    fn collect_element_caps(&self, _node_id: NodeId, node: &Node) -> Result<ElementCaps> {
        let mut element_caps = ElementCaps::new(node.name());

        // Add sink pad caps (input) - use ElementMediaCaps which supports
        // multiple format+memory combinations
        let input_media_caps = node.input_media_caps();
        if !input_media_caps.is_any() || node.element_type() != ElementType::Source {
            element_caps.add_sink_pad("sink", input_media_caps.clone());
        }

        // Add source pad caps (output) - use ElementMediaCaps
        let output_media_caps = node.output_media_caps();
        if !output_media_caps.is_any() || node.element_type() != ElementType::Sink {
            element_caps.add_source_pad("src", output_media_caps.clone());
        }

        // Every declared pad under its real name, so a link on a demuxer's
        // "video" or a muxer's "audio_0" negotiates. A pad that was declared
        // with formats of its own (#481) negotiates with those; the others
        // carry the element's one declaration.
        for pad in node.output_pads() {
            if pad.name() != "src" {
                let caps = pad_caps(pad, output_media_caps);
                element_caps.add_source_pad(pad.name(), caps);
            }
        }
        for pad in node.input_pads() {
            if pad.name() != "sink" {
                let caps = pad_caps(pad, input_media_caps);
                element_caps.add_sink_pad(pad.name(), caps);
            }
        }

        Ok(element_caps)
    }

    // ========================================================================
    // Dynamic Pad Management
    // ========================================================================

    /// Add an output pad to a node at runtime.
    ///
    /// This is used by demuxers and other elements that create pads dynamically.
    /// After adding a pad, you can link it to downstream elements.
    ///
    /// **Note**: Adding a pad invalidates any previous negotiation. Call
    /// `negotiate()` again after linking the new pad.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use parallax::pipeline::Pipeline;
    /// use parallax::element::Pad;
    ///
    /// let mut pipeline = Pipeline::new();
    /// let demuxer = pipeline.add_node("demux", my_demuxer);
    ///
    /// // Later, when the demuxer discovers a new stream:
    /// pipeline.add_output_pad(demuxer, Pad::src_named("video_0"))?;
    /// ```
    pub fn add_output_pad(&mut self, node_id: NodeId, pad: Pad) -> Result<()> {
        let node = self
            .get_node_mut(node_id)
            .ok_or_else(|| Error::Pipeline(format!("Node {:?} not found", node_id)))?;

        if !pad.is_output() {
            return Err(Error::Pipeline("Cannot add input pad as output pad".into()));
        }

        // Check for duplicate pad name
        if node.get_output_pad(pad.name()).is_some() {
            return Err(Error::Pipeline(format!(
                "Output pad '{}' already exists on node '{}'",
                pad.name(),
                node.name()
            )));
        }

        node.add_output_pad(pad);

        // Invalidate negotiation since the graph has changed
        self.negotiation = None;

        Ok(())
    }

    /// Add an input pad to a node at runtime.
    ///
    /// This is used by muxers and other elements that accept dynamic inputs.
    /// After adding a pad, upstream elements can link to it.
    ///
    /// **Note**: Adding a pad invalidates any previous negotiation. Call
    /// `negotiate()` again after linking the new pad.
    pub fn add_input_pad(&mut self, node_id: NodeId, pad: Pad) -> Result<()> {
        let node = self
            .get_node_mut(node_id)
            .ok_or_else(|| Error::Pipeline(format!("Node {:?} not found", node_id)))?;

        if !pad.is_input() {
            return Err(Error::Pipeline("Cannot add output pad as input pad".into()));
        }

        // Check for duplicate pad name
        if node.get_input_pad(pad.name()).is_some() {
            return Err(Error::Pipeline(format!(
                "Input pad '{}' already exists on node '{}'",
                pad.name(),
                node.name()
            )));
        }

        node.add_input_pad(pad);

        // Invalidate negotiation since the graph has changed
        self.negotiation = None;

        Ok(())
    }

    /// Remove an output pad from a node.
    ///
    /// This also removes any links connected to the pad.
    /// Returns the removed pad if found.
    pub fn remove_output_pad(&mut self, node_id: NodeId, pad_name: &str) -> Result<Option<Pad>> {
        // First, remove any links connected to this pad
        self.remove_links_for_pad(node_id, pad_name, true)?;

        let node = self
            .get_node_mut(node_id)
            .ok_or_else(|| Error::Pipeline(format!("Node {:?} not found", node_id)))?;

        let pad = node.remove_output_pad(pad_name);

        if pad.is_some() {
            // Invalidate negotiation since the graph has changed
            self.negotiation = None;
        }

        Ok(pad)
    }

    /// Remove an input pad from a node.
    ///
    /// This also removes any links connected to the pad.
    /// Returns the removed pad if found.
    pub fn remove_input_pad(&mut self, node_id: NodeId, pad_name: &str) -> Result<Option<Pad>> {
        // First, remove any links connected to this pad
        self.remove_links_for_pad(node_id, pad_name, false)?;

        let node = self
            .get_node_mut(node_id)
            .ok_or_else(|| Error::Pipeline(format!("Node {:?} not found", node_id)))?;

        let pad = node.remove_input_pad(pad_name);

        if pad.is_some() {
            // Invalidate negotiation since the graph has changed
            self.negotiation = None;
        }

        Ok(pad)
    }

    /// Remove all links connected to a specific pad.
    fn remove_links_for_pad(
        &mut self,
        node_id: NodeId,
        pad_name: &str,
        is_output: bool,
    ) -> Result<()> {
        // Collect edges to remove
        let edges_to_remove: Vec<_> = self
            .graph
            .graph()
            .edge_references()
            .filter(|edge| {
                let link = edge.weight();
                if is_output {
                    edge.source() == node_id.0 && link.src_pad == pad_name
                } else {
                    edge.target() == node_id.0 && link.sink_pad == pad_name
                }
            })
            .map(|edge| edge.id())
            .collect();

        // Remove the edges
        for edge_id in edges_to_remove {
            self.graph.remove_edge(edge_id);
        }

        Ok(())
    }

    /// Check if the pipeline needs re-negotiation.
    ///
    /// Returns `true` if pads have been added/removed since the last negotiation.
    pub fn needs_renegotiation(&self) -> bool {
        self.negotiation.is_none()
    }

    /// Invalidate the current negotiation, forcing re-negotiation before execution.
    pub fn invalidate_negotiation(&mut self) {
        self.negotiation = None;
    }

    /// Generate a human-readable description of the pipeline.
    ///
    /// Shows all elements, their connections, and negotiated formats.
    ///
    /// # Example
    ///
    /// ```rust
    /// use parallax::pipeline::Pipeline;
    ///
    /// let pipeline = Pipeline::parse("nullsource ! passthrough ! nullsink").unwrap();
    /// println!("{}", pipeline.describe());
    /// ```
    pub fn describe(&self) -> String {
        let mut out = String::new();

        writeln!(out, "Pipeline ({:?})", self.state).unwrap();
        writeln!(out, "  Nodes: {}", self.node_count()).unwrap();
        writeln!(out, "  Links: {}", self.edge_count()).unwrap();
        writeln!(
            out,
            "  Negotiated: {}",
            if self.is_negotiated() { "yes" } else { "no" }
        )
        .unwrap();
        writeln!(out).unwrap();

        // List nodes
        writeln!(out, "Elements:").unwrap();
        for (id, node) in self.nodes() {
            let describe = |caps: &ElementMediaCaps| {
                if caps.is_any() {
                    "any".to_string()
                } else {
                    format!(
                        "{:?}",
                        caps.iter().map(|cap| &cap.format).collect::<Vec<_>>()
                    )
                }
            };
            let caps_info = format!(
                "in={}, out={}",
                describe(node.input_media_caps()),
                describe(node.output_media_caps())
            );

            writeln!(
                out,
                "  [{}] {} ({:?}) - {}",
                id.index(),
                node.name(),
                node.element_type(),
                caps_info
            )
            .unwrap();
        }
        writeln!(out).unwrap();

        // List links with negotiation info
        writeln!(out, "Links:").unwrap();
        for link in self.links() {
            write!(
                out,
                "  {} ({}) -> {} ({})",
                link.source_name, link.source_pad, link.sink_name, link.sink_pad
            )
            .unwrap();

            if let Some(format) = &link.negotiated_format {
                write!(out, " [format: {:?}", format).unwrap();
                if let Some(mem) = link.negotiated_memory {
                    write!(out, ", memory: {:?}", mem).unwrap();
                }
                write!(out, "]").unwrap();
            }
            writeln!(out).unwrap();
        }

        // List pending converters
        let converters = self.pending_converters();
        if !converters.is_empty() {
            writeln!(out).unwrap();
            writeln!(out, "Converters to insert:").unwrap();
            for conv in converters {
                writeln!(
                    out,
                    "  Link {}: {} (cost: {})",
                    conv.link_id, conv.reason, conv.cost
                )
                .unwrap();
            }
        }

        out
    }
}

impl Default for Pipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl Pipeline {
    /// Parse a pipeline description string and build a pipeline.
    ///
    /// Uses the default element factory with built-in elements.
    ///
    /// # Example
    ///
    /// ```rust
    /// use parallax::pipeline::Pipeline;
    ///
    /// let pipeline = Pipeline::parse("nullsource count=10 ! passthrough ! nullsink").unwrap();
    /// assert_eq!(pipeline.node_count(), 3);
    /// ```
    pub fn parse(description: &str) -> Result<Self> {
        Self::parse_with_factory(
            description,
            &crate::pipeline::factory::ElementFactory::new(),
        )
    }

    /// Parse a pipeline description, awaiting constructors that need it.
    ///
    /// The superset of [`parse`](Self::parse). Elements whose construction
    /// performs real I/O — `rtspsrc` (DESCRIBE/SETUP/PLAY), `zenohsrc` and
    /// `zenohsink` (opening a session) — are only reachable this way; the sync
    /// [`parse`](Self::parse) meets one and says so.
    ///
    /// ```rust,no_run
    /// # async fn f() -> parallax::error::Result<()> {
    /// use parallax::pipeline::Pipeline;
    ///
    /// let pipeline = Pipeline::parse_async(
    ///     "zenohsrc key=cam/video/h264/high ! h264dec ! nullsink",
    /// ).await?;
    /// # Ok(()) }
    /// ```
    pub async fn parse_async(description: &str) -> Result<Self> {
        Self::parse_with_factory_async(
            description,
            &crate::pipeline::factory::ElementFactory::new(),
        )
        .await
    }

    /// Parse a pipeline description with a custom factory, awaiting
    /// constructors that need it.
    pub async fn parse_with_factory_async(
        description: &str,
        factory: &crate::pipeline::factory::ElementFactory,
    ) -> Result<Self> {
        let parsed = crate::pipeline::parser::parse_pipeline(description)?;
        let mut pipeline = Pipeline::new();
        let mut prev_node: Option<NodeId> = None;

        for (i, elem) in parsed.elements.iter().enumerate() {
            let element = factory.create_async(elem).await?;
            let node_id = pipeline.attach_parsed(elem, i, element);
            if let Some(prev) = prev_node {
                pipeline.link(prev, node_id)?;
            }
            prev_node = Some(node_id);
        }

        Ok(pipeline)
    }

    /// Name a freshly built element, add it, and record its factory info.
    ///
    /// Shared by the sync and async parse paths so the two cannot drift.
    fn attach_parsed(
        &mut self,
        elem: &crate::pipeline::parser::ParsedElement,
        index: usize,
        element: Box<crate::element::DynAsyncElement<'static>>,
    ) -> NodeId {
        let name = elem
            .properties
            .iter()
            .find(|(k, _)| k == "name")
            .map(|(_, v)| v.as_string())
            .unwrap_or_else(|| format!("{}_{}", elem.name, index));

        let node_id = self.add_node(name, element);

        let factory_props: Vec<_> = elem
            .properties
            .iter()
            .filter(|(k, _)| k != "name")
            .cloned()
            .collect();
        if let Some(node) = self.get_node_mut(node_id) {
            node.set_factory_info(elem.name.clone(), factory_props);
        }
        node_id
    }

    /// Parse a pipeline description string using a custom factory.
    pub fn parse_with_factory(
        description: &str,
        factory: &crate::pipeline::factory::ElementFactory,
    ) -> Result<Self> {
        let parsed = crate::pipeline::parser::parse_pipeline(description)?;

        let mut pipeline = Pipeline::new();
        let mut prev_node: Option<NodeId> = None;

        for (i, elem) in parsed.elements.iter().enumerate() {
            let element = factory.create(elem)?;
            let node_id = pipeline.attach_parsed(elem, i, element);
            if let Some(prev) = prev_node {
                pipeline.link(prev, node_id)?;
            }
            prev_node = Some(node_id);
        }

        Ok(pipeline)
    }
}

impl std::fmt::Debug for Pipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pipeline")
            .field("nodes", &self.node_count())
            .field("edges", &self.edge_count())
            .field("state", &self.state)
            .finish()
    }
}

// ============================================================================
// Graph Export (DOT, JSON)
// ============================================================================

impl Pipeline {
    /// Export the pipeline graph to DOT format (Graphviz).
    ///
    /// This can be rendered using `dot -Tpng pipeline.dot -o pipeline.png`.
    ///
    /// # Example
    ///
    /// ```rust
    /// use parallax::pipeline::Pipeline;
    ///
    /// let mut pipeline = Pipeline::parse("nullsource ! passthrough ! nullsink").unwrap();
    /// let dot = pipeline.to_dot();
    /// println!("{}", dot);
    /// ```
    pub fn to_dot(&self) -> String {
        self.to_dot_with_options(&DotOptions::default())
    }

    /// Export the pipeline graph to DOT format with custom options.
    pub fn to_dot_with_options(&self, options: &DotOptions) -> String {
        let mut dot = String::new();

        // Graph header
        dot.push_str("digraph pipeline {\n");
        dot.push_str("    rankdir=LR;\n");
        dot.push_str("    node [shape=box, style=rounded];\n");
        dot.push('\n');

        // Add nodes
        for idx in self.graph.graph().node_indices() {
            let node = self.graph.node_weight(idx).unwrap();
            let (shape, color) = match node.element_type() {
                ElementType::Source => ("ellipse", "lightgreen"),
                ElementType::Sink => ("ellipse", "lightcoral"),
                ElementType::Transform => ("box", "lightblue"),
                ElementType::Demuxer => ("trapezium", "lightyellow"),
                ElementType::Muxer => ("invtrapezium", "lightgoldenrod"),
            };

            let label = if options.show_element_type {
                format!("{}\\n({:?})", node.name(), node.element_type())
            } else {
                node.name().to_string()
            };

            dot.push_str(&format!(
                "    \"{}\" [label=\"{}\", shape={}, fillcolor={}, style=filled];\n",
                node.name(),
                label,
                shape,
                color
            ));
        }

        dot.push('\n');

        // Add edges
        for edge_idx in self.graph.graph().edge_indices() {
            let (src_idx, sink_idx) = self.graph.graph().edge_endpoints(edge_idx).unwrap();
            let src_node = self.graph.node_weight(src_idx).unwrap();
            let sink_node = self.graph.node_weight(sink_idx).unwrap();
            let link = self.graph.edge_weight(edge_idx).unwrap();

            let edge_label = if options.show_pad_names {
                format!(" [label=\"{} -> {}\"]", link.src_pad, link.sink_pad)
            } else {
                String::new()
            };

            dot.push_str(&format!(
                "    \"{}\" -> \"{}\"{};\n",
                src_node.name(),
                sink_node.name(),
                edge_label
            ));
        }

        // Legend (optional)
        if options.show_legend {
            dot.push('\n');
            dot.push_str("    subgraph cluster_legend {\n");
            dot.push_str("        label=\"Legend\";\n");
            dot.push_str("        style=dashed;\n");
            dot.push_str("        legend_source [label=\"Source\", shape=ellipse, fillcolor=lightgreen, style=filled];\n");
            dot.push_str("        legend_transform [label=\"Transform\", shape=box, fillcolor=lightblue, style=filled];\n");
            dot.push_str("        legend_sink [label=\"Sink\", shape=ellipse, fillcolor=lightcoral, style=filled];\n");
            dot.push_str("    }\n");
        }

        dot.push_str("}\n");
        dot
    }

    /// Export the pipeline graph to JSON format.
    ///
    /// The JSON structure includes nodes and edges arrays.
    ///
    /// # Example
    ///
    /// ```rust
    /// use parallax::pipeline::Pipeline;
    ///
    /// let mut pipeline = Pipeline::parse("nullsource ! passthrough ! nullsink").unwrap();
    /// let json = pipeline.to_json();
    /// println!("{}", json);
    /// ```
    pub fn to_json(&self) -> String {
        let mut json = String::new();

        json.push_str("{\n");

        // Pipeline metadata
        json.push_str(&format!("  \"state\": \"{:?}\",\n", self.state));
        json.push_str(&format!("  \"node_count\": {},\n", self.node_count()));
        json.push_str(&format!("  \"edge_count\": {},\n", self.edge_count()));

        // Nodes array
        json.push_str("  \"nodes\": [\n");
        let node_indices: Vec<_> = self.graph.graph().node_indices().collect();
        for (i, idx) in node_indices.iter().enumerate() {
            let node = self.graph.node_weight(*idx).unwrap();
            json.push_str("    {\n");
            json.push_str(&format!("      \"id\": {},\n", idx.index()));
            json.push_str(&format!("      \"name\": \"{}\",\n", node.name()));
            json.push_str(&format!("      \"type\": \"{:?}\",\n", node.element_type()));
            json.push_str(&format!(
                "      \"input_pads\": {},\n",
                node.input_pads().len()
            ));
            json.push_str(&format!(
                "      \"output_pads\": {}\n",
                node.output_pads().len()
            ));
            if i < node_indices.len() - 1 {
                json.push_str("    },\n");
            } else {
                json.push_str("    }\n");
            }
        }
        json.push_str("  ],\n");

        // Edges array
        json.push_str("  \"edges\": [\n");
        let edge_indices: Vec<_> = self.graph.graph().edge_indices().collect();
        for (i, edge_idx) in edge_indices.iter().enumerate() {
            let (src_idx, sink_idx) = self.graph.graph().edge_endpoints(*edge_idx).unwrap();
            let link = self.graph.edge_weight(*edge_idx).unwrap();
            json.push_str("    {\n");
            json.push_str(&format!("      \"from\": {},\n", src_idx.index()));
            json.push_str(&format!("      \"to\": {},\n", sink_idx.index()));
            json.push_str(&format!("      \"src_pad\": \"{}\",\n", link.src_pad));
            json.push_str(&format!("      \"sink_pad\": \"{}\"\n", link.sink_pad));
            if i < edge_indices.len() - 1 {
                json.push_str("    },\n");
            } else {
                json.push_str("    }\n");
            }
        }
        json.push_str("  ]\n");

        json.push_str("}\n");
        json
    }

    /// Write the DOT representation to a file.
    pub fn write_dot(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        std::fs::write(path, self.to_dot())?;
        Ok(())
    }

    /// Write the JSON representation to a file.
    pub fn write_json(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        std::fs::write(path, self.to_json())?;
        Ok(())
    }
}

// ============================================================================
// Execution with Isolation
// ============================================================================

impl Pipeline {
    /// Run the pipeline with the default in-process executor.
    ///
    /// This is the simplest way to run a pipeline - all elements execute
    /// as Tokio tasks in the current process.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use parallax::pipeline::Pipeline;
    ///
    /// let mut pipeline = Pipeline::parse("nullsource count=10 ! nullsink")?;
    /// pipeline.run().await?;
    /// ```
    pub async fn run(&mut self) -> Result<()> {
        let executor = crate::pipeline::Executor::new();
        executor.run(self).await
    }

    /// Run the pipeline with a bus message handler callback.
    ///
    /// The callback runs *while* the pipeline runs, on each message as it
    /// arrives. Return `true` to continue, `false` to stop the pipeline —
    /// a cooperative stop, so the sources end their loop and the run finishes
    /// with EOS. `Eos` and `Error` are handled for you: an `Error` message
    /// stops the pipeline and is returned as the call's error.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// pipeline.run_with_bus(|msg| {
    ///     println!("[{}] {}", msg.source, msg.kind);
    ///     true // continue
    /// }).await?;
    /// ```
    pub async fn run_with_bus<F>(&mut self, mut handler: F) -> Result<()>
    where
        F: FnMut(&crate::pipeline::bus::Message) -> bool,
    {
        use crate::pipeline::bus::{Bus, MessageKind};

        let executor = crate::pipeline::Executor::new();
        let mut handle = executor.start(self)?;
        // From the handle, not from the pipeline before `start()`: a start
        // that fails leaves the bus where it is, for the next run (#800).
        let mut bus = handle.take_bus().unwrap_or_else(|| Bus::new().0);
        // Before `wait()` takes the handle by value. Without this the
        // documented `false` could not stop anything.
        let stopper = handle.stopper();

        // The bus is drained *concurrently*, not afterwards. Draining after
        // `handle.wait().await?` meant `?` returned first on exactly the runs
        // that had something to report, so the `Error` arm below was
        // unreachable and the handler never saw a live pipeline at all.
        let mut waiting = std::pin::pin!(handle.wait());
        let mut finished: Option<Result<()>> = None;
        let mut bus_error: Option<String> = None;
        let mut delivering = true;

        let mut dispatch = |msg: &crate::pipeline::bus::Message,
                            delivering: &mut bool,
                            bus_error: &mut Option<String>| {
            if !*delivering {
                return;
            }
            match &msg.kind {
                MessageKind::Eos => {
                    handler(msg);
                    *delivering = false;
                }
                MessageKind::Error { error, .. } => {
                    handler(msg);
                    if bus_error.is_none() {
                        *bus_error = Some(error.clone());
                    }
                    *delivering = false;
                    stopper.stop();
                }
                _ => {
                    if !handler(msg) {
                        *delivering = false;
                        stopper.stop();
                    }
                }
            }
        };

        while finished.is_none() {
            tokio::select! {
                result = &mut waiting => finished = Some(result),
                // The pipeline holds a `BusHandle` for the whole call, so this
                // never yields `None` and never disables the branch.
                Some(msg) = bus.next() => dispatch(&msg, &mut delivering, &mut bus_error),
            }
        }
        // Whatever landed between the last poll of the select and the tasks
        // finishing. Never returned before `waiting` resolved: dropping a
        // `JoinHandle` does not abort the task behind it.
        while let Some(msg) = bus.poll() {
            dispatch(&msg, &mut delivering, &mut bus_error);
        }

        match (
            finished.expect("the loop only exits once it is set"),
            bus_error,
        ) {
            // The typed error carries the variant; the bus message is a string.
            (Err(e), _) => Err(e),
            (Ok(()), Some(error)) => Err(Error::Pipeline(error)),
            (Ok(()), None) => Ok(()),
        }
    }

    /// Run the pipeline with custom executor configuration.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use parallax::pipeline::{Pipeline, ExecutorConfig, SchedulingMode};
    ///
    /// let mut pipeline = Pipeline::parse("audiosrc ! sink")?;
    ///
    /// // Use low-latency audio configuration
    /// pipeline.run_with_config(ExecutorConfig::low_latency_audio()).await?;
    /// ```
    pub async fn run_with_config(&mut self, config: crate::pipeline::ExecutorConfig) -> Result<()> {
        let executor = crate::pipeline::Executor::with_config(config);
        executor.run(self).await
    }

    /// Start the pipeline and return a handle for control.
    ///
    /// Unlike `run()`, this returns immediately with a handle that can be
    /// used to wait for completion, abort, or subscribe to events.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use parallax::pipeline::Pipeline;
    ///
    /// let mut pipeline = Pipeline::parse("source ! sink")?;
    /// let handle = pipeline.start()?;
    ///
    /// // Subscribe to events
    /// let mut events = handle.subscribe();
    /// tokio::spawn(async move {
    ///     while let Ok(event) = events.recv().await {
    ///         println!("Event: {:?}", event);
    ///     }
    /// });
    ///
    /// // Wait for completion
    /// handle.wait().await?;
    /// ```
    pub fn start(&mut self) -> Result<crate::pipeline::PipelineHandle> {
        let executor = crate::pipeline::Executor::new();
        executor.start(self)
    }

    /// Start the pipeline with custom executor configuration.
    pub fn start_with_config(
        &mut self,
        config: crate::pipeline::ExecutorConfig,
    ) -> Result<crate::pipeline::PipelineHandle> {
        let executor = crate::pipeline::Executor::with_config(config);
        executor.start(self)
    }
}

/// Options for DOT export.
#[derive(Debug, Clone)]
pub struct DotOptions {
    /// Show element type in node labels.
    pub show_element_type: bool,
    /// Show pad names on edges.
    pub show_pad_names: bool,
    /// Include a legend subgraph.
    pub show_legend: bool,
}

impl Default for DotOptions {
    fn default() -> Self {
        Self {
            show_element_type: true,
            show_pad_names: false,
            show_legend: false,
        }
    }
}

impl DotOptions {
    /// Create options with all details shown.
    pub fn verbose() -> Self {
        Self {
            show_element_type: true,
            show_pad_names: true,
            show_legend: true,
        }
    }

    /// Create minimal options.
    pub fn minimal() -> Self {
        Self {
            show_element_type: false,
            show_pad_names: false,
            show_legend: false,
        }
    }
}

/// A pad of a demuxer or a muxer, with what the element said of it.
///
/// `Caps::any()` — the element found a stream and does not say what it is —
/// leaves the pad undeclared, so it negotiates with the element's own caps.
///
/// Callers skip a pad the element names `"src"` or `"sink"`: that is the
/// node's default pad, which negotiates with the element's one declaration
/// — an element with a single stream says what it carries there.
fn declared_pad(
    name: String,
    direction: crate::element::PadDirection,
    caps: crate::format::Caps,
) -> crate::element::Pad {
    let pad = crate::element::Pad::new(name, direction);
    if caps.is_any() {
        return pad;
    }
    // The pad holds the *formats*. A list of found formats says nothing of
    // memory; that is the element's to say, and is joined to these when the
    // pad negotiates (`pad_caps`).
    use crate::format::{ElementMediaCaps, FormatMemoryCap, MemoryCaps};
    pad.with_caps(ElementMediaCaps::new(caps.formats().iter().map(|format| {
        FormatMemoryCap::new(format.clone().into(), MemoryCaps::any())
    })))
}

/// What `pad` negotiates with: the element's one declaration, unless the
/// pad has formats of its own (#481) — then those formats, each with the
/// memory the element declares. The pad narrows what is carried; where it
/// may live stays the element's word, so a pad never accepts a kind of
/// memory the element takes for nothing.
///
/// The join is every pad format with every memory the element names: an
/// element that paired memories with formats — this one on dma-buf, that
/// one on the CPU — would have the pairing widened here. No demuxer or
/// muxer declares that way, and a pad's found formats could not say which
/// of the element's entries each belongs to.
fn pad_caps(
    pad: &crate::element::Pad,
    element: &crate::format::ElementMediaCaps,
) -> crate::format::ElementMediaCaps {
    use crate::format::{ElementMediaCaps, FormatMemoryCap, MemoryCaps};
    let Some(own) = pad.caps() else {
        return element.clone();
    };
    // The element's memory, in its order of preference, each once.
    let mut memories: Vec<&MemoryCaps> = Vec::new();
    for cap in element.iter() {
        if !memories.contains(&&cap.memory) {
            memories.push(&cap.memory);
        }
    }
    if memories.is_empty() {
        return own.clone();
    }
    ElementMediaCaps::new(memories.into_iter().flat_map(|memory| {
        own.iter()
            .map(move |cap| FormatMemoryCap::new(cap.format.clone(), memory.clone()))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #481: a declared pad carries its own formats and the element's memory.
    #[test]
    fn a_declared_pad_keeps_the_elements_memory() {
        use crate::element::{Pad, PadDirection};
        use crate::format::{
            Caps, ElementMediaCaps, FormatCaps, FormatMemoryCap, MediaFormat, MemoryCaps,
            VideoCodec,
        };
        let h264 = Caps::new(MediaFormat::Video(VideoCodec::H264));
        let pad = declared_pad("video".into(), PadDirection::Input, h264);

        // An element that takes anything anywhere: the pad's format, any memory.
        let open = pad_caps(&pad, &ElementMediaCaps::any());
        assert_eq!(
            open.capabilities(),
            [FormatMemoryCap::new(
                FormatCaps::Video(VideoCodec::H264),
                MemoryCaps::any()
            )]
        );
        // One that takes CPU bytes only: the pad does not widen that.
        let cpu = pad_caps(&pad, &ElementMediaCaps::any_cpu());
        assert_eq!(
            cpu.capabilities(),
            [FormatMemoryCap::new(
                FormatCaps::Video(VideoCodec::H264),
                MemoryCaps::cpu_only()
            )]
        );
        // An undeclared pad is the element's declaration whole.
        let plain = Pad::new("data", PadDirection::Input);
        assert_eq!(
            pad_caps(&plain, &ElementMediaCaps::any_cpu()),
            ElementMediaCaps::any_cpu()
        );
    }
    use crate::buffer::Buffer;
    use crate::element::{
        ConsumeContext, DynAsyncElement, Output, PadDirection, ProduceContext, ProduceResult, Sink,
        SinkAdapter, Source, SourceAdapter, Transform, TransformAdapter,
    };

    struct TestSource;
    impl Source for TestSource {
        fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
            Ok(ProduceResult::Eos)
        }
    }

    struct TestSink;
    impl Sink for TestSink {
        fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
            Ok(())
        }
    }

    struct TestElement;
    impl Transform for TestElement {
        fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            Ok(Output::single(buffer))
        }
    }

    #[test]
    fn test_pipeline_creation() {
        let pipeline = Pipeline::new();
        assert!(pipeline.is_empty());
        assert_eq!(pipeline.state(), PipelineState::Suspended);
    }

    #[test]
    fn test_add_nodes() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );
        let filter = pipeline.add_node(
            "filter",
            DynAsyncElement::new_box(TransformAdapter::new(TestElement)),
        );
        let sink = pipeline.add_node("sink", DynAsyncElement::new_box(SinkAdapter::new(TestSink)));

        assert_eq!(pipeline.node_count(), 3);
        assert_eq!(pipeline.get_node_id("src"), Some(src));
        assert_eq!(pipeline.get_node_id("filter"), Some(filter));
        assert_eq!(pipeline.get_node_id("sink"), Some(sink));
    }

    #[test]
    fn test_link_nodes() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );
        let filter = pipeline.add_node(
            "filter",
            DynAsyncElement::new_box(TransformAdapter::new(TestElement)),
        );
        let sink = pipeline.add_node("sink", DynAsyncElement::new_box(SinkAdapter::new(TestSink)));

        pipeline.link(src, filter).unwrap();
        pipeline.link(filter, sink).unwrap();

        assert_eq!(pipeline.edge_count(), 2);

        // Check children/parents
        let src_children = pipeline.children(src);
        assert_eq!(src_children.len(), 1);
        assert_eq!(src_children[0].0, filter);

        let filter_parents = pipeline.parents(filter);
        assert_eq!(filter_parents.len(), 1);
        assert_eq!(filter_parents[0].0, src);
    }

    #[test]
    fn test_sources_and_sinks() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );
        let filter = pipeline.add_node(
            "filter",
            DynAsyncElement::new_box(TransformAdapter::new(TestElement)),
        );
        let sink = pipeline.add_node("sink", DynAsyncElement::new_box(SinkAdapter::new(TestSink)));

        pipeline.link(src, filter).unwrap();
        pipeline.link(filter, sink).unwrap();

        let sources = pipeline.sources();
        assert_eq!(sources.len(), 1);
        assert_eq!(sources[0], src);

        let sinks = pipeline.sinks();
        assert_eq!(sinks.len(), 1);
        assert_eq!(sinks[0], sink);
    }

    #[test]
    fn test_cycle_detection() {
        let mut pipeline = Pipeline::new();

        let a = pipeline.add_node(
            "a",
            DynAsyncElement::new_box(TransformAdapter::new(TestElement)),
        );
        let b = pipeline.add_node(
            "b",
            DynAsyncElement::new_box(TransformAdapter::new(TestElement)),
        );

        pipeline.link(a, b).unwrap();

        // This should fail because it would create a cycle
        let result = pipeline.link(b, a);
        assert!(result.is_err());
    }

    #[test]
    fn test_validate_empty_pipeline() {
        let pipeline = Pipeline::new();
        assert!(pipeline.validate().is_err());
    }

    #[test]
    fn test_validate_valid_pipeline() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );
        let sink = pipeline.add_node("sink", DynAsyncElement::new_box(SinkAdapter::new(TestSink)));

        pipeline.link(src, sink).unwrap();

        assert!(pipeline.validate().is_ok());
    }

    #[test]
    fn test_auto_naming() {
        let mut pipeline = Pipeline::new();

        let n1 = pipeline.add_node_auto(DynAsyncElement::new_box(SourceAdapter::new(TestSource)));
        let n2 = pipeline.add_node_auto(DynAsyncElement::new_box(SinkAdapter::new(TestSink)));

        assert_eq!(pipeline.get_node(n1).unwrap().name(), "node_0");
        assert_eq!(pipeline.get_node(n2).unwrap().name(), "node_1");
    }

    // ========================================================================
    // Introspection API Tests
    // ========================================================================

    #[test]
    fn test_nodes_iterator() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );
        let filter = pipeline.add_node(
            "filter",
            DynAsyncElement::new_box(TransformAdapter::new(TestElement)),
        );
        let sink = pipeline.add_node("sink", DynAsyncElement::new_box(SinkAdapter::new(TestSink)));

        pipeline.link(src, filter).unwrap();
        pipeline.link(filter, sink).unwrap();

        // Test nodes() iterator
        let nodes: Vec<_> = pipeline.nodes().collect();
        assert_eq!(nodes.len(), 3);

        // Check all nodes are present
        let names: Vec<_> = nodes.iter().map(|(_, n)| n.name()).collect();
        assert!(names.contains(&"src"));
        assert!(names.contains(&"filter"));
        assert!(names.contains(&"sink"));
    }

    #[test]
    fn test_links_iterator() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );
        let filter = pipeline.add_node(
            "filter",
            DynAsyncElement::new_box(TransformAdapter::new(TestElement)),
        );
        let sink = pipeline.add_node("sink", DynAsyncElement::new_box(SinkAdapter::new(TestSink)));

        pipeline.link(src, filter).unwrap();
        pipeline.link(filter, sink).unwrap();

        // Test links() iterator
        let links: Vec<_> = pipeline.links().collect();
        assert_eq!(links.len(), 2);

        // Check link info
        let link1 = &links[0];
        assert_eq!(link1.source_name, "src");
        assert_eq!(link1.sink_name, "filter");
        assert_eq!(link1.source_pad, "src");
        assert_eq!(link1.sink_pad, "sink");
        // Before negotiation, format should be None
        assert!(link1.negotiated_format.is_none());
    }

    #[test]
    fn test_node_caps() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );

        // Test cached caps
        let node = pipeline.get_node(src).unwrap();
        // TestSource doesn't override caps, so should be Any
        assert!(node.input_media_caps().is_any());
        assert!(node.output_media_caps().is_any());
    }

    #[test]
    fn test_negotiate_pipeline() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );
        let sink = pipeline.add_node("sink", DynAsyncElement::new_box(SinkAdapter::new(TestSink)));

        pipeline.link(src, sink).unwrap();

        // Before negotiation
        assert!(!pipeline.is_negotiated());

        // Run negotiation
        pipeline.negotiate().unwrap();

        // After negotiation
        assert!(pipeline.is_negotiated());
        assert!(pipeline.negotiation_result().is_some());

        // Check link has negotiated format
        let links: Vec<_> = pipeline.links().collect();
        assert_eq!(links.len(), 1);
        // With Any/Any caps, negotiation should still succeed with defaults
        assert!(links[0].negotiated_format.is_some());
    }

    #[test]
    fn test_describe_pipeline() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );
        let sink = pipeline.add_node("sink", DynAsyncElement::new_box(SinkAdapter::new(TestSink)));

        pipeline.link(src, sink).unwrap();

        // Get description
        let desc = pipeline.describe();

        // Should contain key info
        assert!(desc.contains("Pipeline"));
        assert!(desc.contains("Nodes: 2"));
        assert!(desc.contains("Links: 1"));
        assert!(desc.contains("src"));
        assert!(desc.contains("sink"));
        assert!(desc.contains("Source"));
        assert!(desc.contains("Sink"));
    }

    #[test]
    fn test_get_link() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );
        let sink = pipeline.add_node("sink", DynAsyncElement::new_box(SinkAdapter::new(TestSink)));

        pipeline.link(src, sink).unwrap();

        // Get link via iterator first to get the ID
        let links: Vec<_> = pipeline.links().collect();
        let link_id = links[0].id;

        // Now test get_link
        let link = pipeline.get_link(link_id).unwrap();
        assert_eq!(link.source_name, "src");
        assert_eq!(link.sink_name, "sink");
    }

    #[test]
    fn test_link_format_query() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );
        let sink = pipeline.add_node("sink", DynAsyncElement::new_box(SinkAdapter::new(TestSink)));

        pipeline.link(src, sink).unwrap();

        // Get link ID
        let links: Vec<_> = pipeline.links().collect();
        let link_id = links[0].id;

        // Before negotiation
        assert!(pipeline.link_format(link_id).is_none());
        assert!(pipeline.link_memory_type(link_id).is_none());

        // After negotiation
        pipeline.negotiate().unwrap();
        assert!(pipeline.link_format(link_id).is_some());
        assert!(pipeline.link_memory_type(link_id).is_some());
    }

    // ========================================================================
    // Dynamic Pad Management Tests
    // ========================================================================

    #[test]
    fn test_add_output_pad() {
        let mut pipeline = Pipeline::new();

        let node_id = pipeline.add_node(
            "demux",
            DynAsyncElement::new_box(TransformAdapter::new(TestElement)),
        );

        // Initially has default pads
        let node = pipeline.get_node(node_id).unwrap();
        assert_eq!(node.output_pads().len(), 1); // default "src" pad

        // Add a new output pad
        pipeline
            .add_output_pad(node_id, Pad::new("video_0", PadDirection::Output))
            .unwrap();

        let node = pipeline.get_node(node_id).unwrap();
        assert_eq!(node.output_pads().len(), 2);
        assert!(node.get_output_pad("video_0").is_some());
    }

    #[test]
    fn test_add_input_pad() {
        let mut pipeline = Pipeline::new();

        let node_id = pipeline.add_node(
            "mux",
            DynAsyncElement::new_box(TransformAdapter::new(TestElement)),
        );

        // Initially has default pads
        let node = pipeline.get_node(node_id).unwrap();
        assert_eq!(node.input_pads().len(), 1); // default "sink" pad

        // Add a new input pad
        pipeline
            .add_input_pad(node_id, Pad::new("audio_0", PadDirection::Input))
            .unwrap();

        let node = pipeline.get_node(node_id).unwrap();
        assert_eq!(node.input_pads().len(), 2);
        assert!(node.get_input_pad("audio_0").is_some());
    }

    #[test]
    fn test_add_duplicate_pad_fails() {
        let mut pipeline = Pipeline::new();

        let node_id = pipeline.add_node(
            "node",
            DynAsyncElement::new_box(TransformAdapter::new(TestElement)),
        );

        // Try to add a pad with the same name as default
        let result = pipeline.add_output_pad(node_id, Pad::new("src", PadDirection::Output));
        assert!(result.is_err());
    }

    #[test]
    fn test_remove_output_pad() {
        let mut pipeline = Pipeline::new();

        let node_id = pipeline.add_node(
            "demux",
            DynAsyncElement::new_box(TransformAdapter::new(TestElement)),
        );

        // Add a pad then remove it
        pipeline
            .add_output_pad(node_id, Pad::new("video_0", PadDirection::Output))
            .unwrap();

        let removed = pipeline.remove_output_pad(node_id, "video_0").unwrap();
        assert!(removed.is_some());
        assert_eq!(removed.unwrap().name(), "video_0");

        // Verify it's gone
        let node = pipeline.get_node(node_id).unwrap();
        assert!(node.get_output_pad("video_0").is_none());
    }

    /// A muxer's positional inputs follow `Link::order`, and this is why it
    /// is not the edge index (#351). Removing a link moves the *last* edge
    /// into the freed index — petgraph's `Graph` is not a stable graph — so
    /// the link made last can end up with the lowest index.
    #[test]
    fn link_order_outlives_the_edge_indices() {
        use crate::element::{Muxer, MuxerAdapter, MuxerInput, PadAddedCallback, PadId};
        use crate::format::Caps;

        struct TestMuxer(Vec<(PadId, Caps)>);
        impl Muxer for TestMuxer {
            fn mux(&mut self, input: MuxerInput) -> Result<Option<Buffer>> {
                Ok(Some(input.buffer))
            }
            fn inputs(&self) -> &[(PadId, Caps)] {
                &self.0
            }
            fn on_pad_added(&mut self, _callback: PadAddedCallback) {}
        }

        let mut pipeline = Pipeline::new();
        let source = |pipeline: &mut Pipeline, name: &str| {
            pipeline.add_node(
                name,
                DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
            )
        };
        let spare = source(&mut pipeline, "spare");
        let spare_sink = pipeline.add_node(
            "spare-sink",
            DynAsyncElement::new_box(SinkAdapter::new(TestSink)),
        );
        let a = source(&mut pipeline, "a");
        let b = source(&mut pipeline, "b");
        let c = source(&mut pipeline, "c");
        let mux = pipeline.add_node(
            "mux",
            DynAsyncElement::new_box(MuxerAdapter::new(TestMuxer(Vec::new()))),
        );

        // The first link made is the one that will be removed.
        pipeline.link(spare, spare_sink).unwrap();
        pipeline.link(a, mux).unwrap();
        pipeline.link(b, mux).unwrap();
        pipeline.link(c, mux).unwrap();
        pipeline.remove_output_pad(spare, "src").unwrap();

        // The hazard, observed: the last link made now has the first index.
        let by_index: Vec<_> = pipeline
            .graph
            .graph()
            .edge_references()
            .map(|e| NodeId(e.source()))
            .collect();
        assert_eq!(
            by_index,
            [c, a, b],
            "edge indices no longer say who linked first"
        );

        // `Link::order` still does.
        let mut by_order = pipeline.parents(mux);
        by_order.sort_by_key(|(_, link)| link.order);
        let by_order: Vec<_> = by_order.into_iter().map(|(node, _)| node).collect();
        assert_eq!(by_order, [a, b, c]);
    }

    #[test]
    fn test_remove_pad_removes_links() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );
        let sink = pipeline.add_node("sink", DynAsyncElement::new_box(SinkAdapter::new(TestSink)));

        // Link the nodes
        pipeline.link(src, sink).unwrap();
        assert_eq!(pipeline.edge_count(), 1);

        // Remove the output pad - should also remove the link
        pipeline.remove_output_pad(src, "src").unwrap();
        assert_eq!(pipeline.edge_count(), 0);
    }

    #[test]
    fn test_dynamic_pad_invalidates_negotiation() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );
        let sink = pipeline.add_node("sink", DynAsyncElement::new_box(SinkAdapter::new(TestSink)));

        pipeline.link(src, sink).unwrap();

        // Negotiate
        pipeline.negotiate().unwrap();
        assert!(pipeline.is_negotiated());

        // Add a pad - should invalidate negotiation
        pipeline
            .add_output_pad(src, Pad::new("extra", PadDirection::Output))
            .unwrap();
        assert!(!pipeline.is_negotiated());
        assert!(pipeline.needs_renegotiation());
    }

    #[test]
    fn test_link_pads_with_custom_names() {
        let mut pipeline = Pipeline::new();

        let demux = pipeline.add_node(
            "demux",
            DynAsyncElement::new_box(TransformAdapter::new(TestElement)),
        );
        let decoder = pipeline.add_node(
            "decoder",
            DynAsyncElement::new_box(TransformAdapter::new(TestElement)),
        );

        // Add custom pads
        pipeline
            .add_output_pad(demux, Pad::new("video_0", PadDirection::Output))
            .unwrap();
        pipeline
            .add_input_pad(decoder, Pad::new("video_in", PadDirection::Input))
            .unwrap();

        // Link using specific pad names
        pipeline
            .link_pads(demux, "video_0", decoder, "video_in")
            .unwrap();

        // Verify the link
        let links: Vec<_> = pipeline.links().collect();
        assert_eq!(links.len(), 1);
        assert_eq!(links[0].source_pad, "video_0");
        assert_eq!(links[0].sink_pad, "video_in");
    }

    #[test]
    fn test_link_pads_nonexistent_pad_fails() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );
        let sink = pipeline.add_node("sink", DynAsyncElement::new_box(SinkAdapter::new(TestSink)));

        // Try to link with a non-existent source pad
        let result = pipeline.link_pads(src, "nonexistent", sink, "sink");
        assert!(result.is_err());

        // Try to link with a non-existent sink pad
        let result = pipeline.link_pads(src, "src", sink, "nonexistent");
        assert!(result.is_err());
    }

    #[test]
    fn test_state_transitions() {
        let mut pipeline = Pipeline::new();

        // Initial state is Suspended
        assert_eq!(pipeline.state(), PipelineState::Suspended);
        assert!(!pipeline.is_running());
        assert!(!pipeline.is_runnable());

        // Add elements to make it valid
        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );
        let sink = pipeline.add_node("sink", DynAsyncElement::new_box(SinkAdapter::new(TestSink)));
        pipeline.link(src, sink).unwrap();

        // Suspended -> Idle (prepare)
        pipeline.prepare().unwrap();
        assert_eq!(pipeline.state(), PipelineState::Idle);
        assert!(pipeline.is_runnable());
        assert!(!pipeline.is_running());

        // Idle -> Running (activate)
        pipeline.activate().unwrap();
        assert_eq!(pipeline.state(), PipelineState::Running);
        assert!(pipeline.is_running());
        assert!(pipeline.is_runnable());

        // Running -> Idle (pause)
        pipeline.pause().unwrap();
        assert_eq!(pipeline.state(), PipelineState::Idle);
        assert!(!pipeline.is_running());

        // Idle -> Suspended (suspend)
        pipeline.suspend().unwrap();
        assert_eq!(pipeline.state(), PipelineState::Suspended);
        assert!(!pipeline.is_runnable());
    }

    #[test]
    fn test_invalid_state_transitions() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );
        let sink = pipeline.add_node("sink", DynAsyncElement::new_box(SinkAdapter::new(TestSink)));
        pipeline.link(src, sink).unwrap();

        // Cannot activate from Suspended
        assert!(pipeline.activate().is_err());

        // Cannot pause from Suspended
        assert!(pipeline.pause().is_err());

        // Prepare to Idle
        pipeline.prepare().unwrap();

        // Cannot suspend while Running (need to pause first)
        pipeline.activate().unwrap();
        assert!(pipeline.suspend().is_err());

        // Pause first, then suspend works
        pipeline.pause().unwrap();
        pipeline.suspend().unwrap();
    }

    #[test]
    fn test_error_state_recovery() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );
        let sink = pipeline.add_node("sink", DynAsyncElement::new_box(SinkAdapter::new(TestSink)));
        pipeline.link(src, sink).unwrap();

        // Simulate error
        pipeline.set_error();
        assert!(pipeline.has_error());
        assert_eq!(pipeline.state(), PipelineState::Error);

        // Cannot prepare/activate from error
        assert!(pipeline.prepare().is_err());
        assert!(pipeline.activate().is_err());

        // Can recover by suspending
        pipeline.suspend().unwrap();
        assert_eq!(pipeline.state(), PipelineState::Suspended);
        assert!(!pipeline.has_error());

        // Now can prepare again
        pipeline.prepare().unwrap();
        assert_eq!(pipeline.state(), PipelineState::Idle);
    }

    #[test]
    fn test_idempotent_transitions() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(TestSource)),
        );
        let sink = pipeline.add_node("sink", DynAsyncElement::new_box(SinkAdapter::new(TestSink)));
        pipeline.link(src, sink).unwrap();

        // Double prepare is idempotent
        pipeline.prepare().unwrap();
        pipeline.prepare().unwrap();
        assert_eq!(pipeline.state(), PipelineState::Idle);

        // Double activate is idempotent
        pipeline.activate().unwrap();
        pipeline.activate().unwrap();
        assert_eq!(pipeline.state(), PipelineState::Running);

        // Double pause is idempotent
        pipeline.pause().unwrap();
        pipeline.pause().unwrap();
        assert_eq!(pipeline.state(), PipelineState::Idle);

        // Double suspend is idempotent
        pipeline.suspend().unwrap();
        pipeline.suspend().unwrap();
        assert_eq!(pipeline.state(), PipelineState::Suspended);
    }

    // ========================================================================
    // Multi-format negotiation tests
    // ========================================================================

    use crate::format::{
        CapsValue, ElementMediaCaps, FormatCaps, FormatMemoryCap, MemoryCaps, PixelFormat,
        VideoFormatCaps,
    };

    /// A source that declares multiple output formats (like a camera).
    struct MultiFormatSource;

    impl Source for MultiFormatSource {
        fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
            Ok(ProduceResult::Eos)
        }

        fn output_media_caps(&self) -> ElementMediaCaps {
            // Declare support for YUYV, Rgb24, and I420 at 640x480
            let yuyv = VideoFormatCaps {
                width: CapsValue::Fixed(640),
                height: CapsValue::Fixed(480),
                pixel_format: CapsValue::Fixed(PixelFormat::Yuyv),
                ..VideoFormatCaps::any()
            };
            let rgb = VideoFormatCaps {
                width: CapsValue::Fixed(640),
                height: CapsValue::Fixed(480),
                pixel_format: CapsValue::Fixed(PixelFormat::Rgb24),
                ..VideoFormatCaps::any()
            };
            let i420 = VideoFormatCaps {
                width: CapsValue::Fixed(640),
                height: CapsValue::Fixed(480),
                pixel_format: CapsValue::Fixed(PixelFormat::I420),
                ..VideoFormatCaps::any()
            };

            ElementMediaCaps::new(vec![
                FormatMemoryCap::new(yuyv.into(), MemoryCaps::cpu_only()),
                FormatMemoryCap::new(rgb.into(), MemoryCaps::cpu_only()),
                FormatMemoryCap::new(i420.into(), MemoryCaps::cpu_only()),
            ])
        }
    }

    /// A sink that only accepts I420.
    struct I420OnlySink;

    impl Sink for I420OnlySink {
        fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
            Ok(())
        }

        fn input_media_caps(&self) -> ElementMediaCaps {
            let i420 = VideoFormatCaps {
                width: CapsValue::Any,
                height: CapsValue::Any,
                pixel_format: CapsValue::Fixed(PixelFormat::I420),
                ..VideoFormatCaps::any()
            };
            ElementMediaCaps::new(vec![FormatMemoryCap::new(
                i420.into(),
                MemoryCaps::cpu_only(),
            )])
        }
    }

    /// A sink that only accepts RGBA (incompatible with MultiFormatSource).
    struct RgbaOnlySink;

    impl Sink for RgbaOnlySink {
        fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
            Ok(())
        }

        fn input_media_caps(&self) -> ElementMediaCaps {
            let rgba = VideoFormatCaps {
                width: CapsValue::Any,
                height: CapsValue::Any,
                pixel_format: CapsValue::Fixed(PixelFormat::Rgba),
                ..VideoFormatCaps::any()
            };
            ElementMediaCaps::new(vec![FormatMemoryCap::new(
                rgba.into(),
                MemoryCaps::cpu_only(),
            )])
        }
    }

    #[test]
    fn test_multi_format_negotiation_finds_common_format() {
        let mut pipeline = Pipeline::new();

        // Source supports [YUYV, Rgb24, I420], sink only accepts I420
        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(MultiFormatSource)),
        );
        let sink = pipeline.add_node(
            "sink",
            DynAsyncElement::new_box(SinkAdapter::new(I420OnlySink)),
        );

        pipeline.link(src, sink).unwrap();

        // Negotiation should succeed - I420 is supported by both
        let result = pipeline.negotiate();
        assert!(result.is_ok(), "Negotiation should succeed: {:?}", result);
        assert!(pipeline.is_negotiated());

        // Verify negotiated format is I420
        let neg = pipeline.negotiation.as_ref().unwrap();
        let link_caps = neg.link_caps.get(&0).unwrap();
        if let crate::format::MediaFormat::VideoRaw(vf) = &link_caps.format {
            assert_eq!(vf.pixel_format, PixelFormat::I420);
            assert_eq!(vf.width, 640);
            assert_eq!(vf.height, 480);
        } else {
            panic!("Expected VideoRaw format, got {:?}", link_caps.format);
        }
    }

    #[test]
    fn test_multi_format_negotiation_fails_when_incompatible() {
        let mut pipeline = Pipeline::new();

        // Source supports [YUYV, Rgb24, I420], sink only accepts RGBA
        // No converter registered, so negotiation should fail
        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(MultiFormatSource)),
        );
        let sink = pipeline.add_node(
            "sink",
            DynAsyncElement::new_box(SinkAdapter::new(RgbaOnlySink)),
        );

        pipeline.link(src, sink).unwrap();

        // Negotiation should fail - no common format without converter
        let result = pipeline.negotiate();
        assert!(result.is_err(), "Negotiation should fail without converter");

        // Error message should mention the formats
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("Yuyv") || err_msg.contains("YUYV"),
            "Error should mention source formats: {}",
            err_msg
        );
    }

    #[test]
    fn test_multi_format_source_caps_are_preserved() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(MultiFormatSource)),
        );

        // Check that the node's media caps contain all three formats
        let node = pipeline.get_node(src).unwrap();
        let caps = node.output_media_caps();

        assert_eq!(caps.len(), 3, "Should have 3 format capabilities");

        // Verify the formats are in preference order
        let formats: Vec<_> = caps
            .iter()
            .filter_map(|c| {
                if let FormatCaps::VideoRaw(v) = &c.format {
                    v.pixel_format.as_fixed().copied()
                } else {
                    None
                }
            })
            .collect();

        assert_eq!(
            formats,
            vec![PixelFormat::Yuyv, PixelFormat::Rgb24, PixelFormat::I420]
        );
    }

    // ========================================================================
    // Converters that do not settle (#739)
    // ========================================================================

    /// Raw audio of one sample format, at any rate and channel count.
    fn audio_of(sample_format: crate::format::SampleFormat) -> ElementMediaCaps {
        let format = crate::format::AudioFormatCaps {
            sample_format: CapsValue::Fixed(sample_format),
            ..crate::format::AudioFormatCaps::any()
        };
        ElementMediaCaps::new(vec![FormatMemoryCap::new(
            format.into(),
            MemoryCaps::cpu_only(),
        )])
    }

    struct S16Source;
    impl Source for S16Source {
        fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
            Ok(ProduceResult::Eos)
        }

        fn output_media_caps(&self) -> ElementMediaCaps {
            audio_of(crate::format::SampleFormat::S16Le)
        }
    }

    struct F32Sink;
    impl Sink for F32Sink {
        fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
            Ok(())
        }

        fn input_media_caps(&self) -> ElementMediaCaps {
            audio_of(crate::format::SampleFormat::F32Le)
        }
    }

    /// Registered to fix the sample format, and declares S16 out whatever it
    /// is asked for: every converter it inserts in front of the F32 sink
    /// leaves that hop as it found it.
    struct StubbornConvert;
    impl Transform for StubbornConvert {
        fn transform(&mut self, buffer: Buffer) -> Result<Output> {
            Ok(Output::single(buffer))
        }

        fn output_media_caps(&self) -> ElementMediaCaps {
            audio_of(crate::format::SampleFormat::S16Le)
        }
    }

    fn stubborn_registry() -> ConverterRegistry {
        use crate::negotiation::{ConversionRequest, ConvertAxes, ConverterSpec, FormatType};
        let mut registry = ConverterRegistry::new();
        registry.register(ConverterSpec {
            name: "stubbornconvert",
            from_format: FormatType::AudioRaw,
            to_format: FormatType::AudioRaw,
            from_memory: MemoryType::Cpu,
            to_memory: MemoryType::Cpu,
            axes: ConvertAxes::FORMAT,
            cost: 1,
            factory: Arc::new(|_: &ConversionRequest| Box::new(StubbornConvert)),
        });
        registry
    }

    /// A converter whose own caps re-create the conflict it was inserted for
    /// would be inserted for ever, one more each round. `prepare()` stops
    /// after `CONVERTER_ROUNDS` rounds and says which link never settled,
    /// rather than looping, or returning `Ok` with the link unconverted.
    #[test]
    fn converters_that_never_settle_fail_prepare_naming_the_link() {
        let mut pipeline = Pipeline::new();
        let src = pipeline.add_source("app", S16Source);
        let sink = pipeline.add_sink("device", F32Sink);
        pipeline.link(src, sink).unwrap();

        let error = pipeline
            .prepare_internal(ConverterPolicy::Allow, stubborn_registry)
            .unwrap_err();
        let Error::Negotiation(message) = &error else {
            panic!("expected a negotiation error, got {error:?}");
        };
        assert!(message.contains("do not settle"), "got: {message}");
        assert!(
            message.contains("-> device: ") && message.contains("inserting stubbornconvert"),
            "the error names the link into the sink: {message}"
        );
        assert_eq!(pipeline.state(), PipelineState::Suspended);

        let inserted = |pipeline: &Pipeline| {
            pipeline
                .nodes()
                .filter(|(_, node)| node.name().starts_with("auto_stubbornconvert"))
                .count()
        };
        assert_eq!(
            inserted(&pipeline),
            Pipeline::CONVERTER_ROUNDS,
            "one per round"
        );
        assert_eq!(
            pipeline.pending_converters().len(),
            1,
            "what is left stays readable"
        );

        // A retry on the same graph would fail the same way: it says so, and
        // adds no more converters on top of the ones already there (#860).
        let again = pipeline
            .prepare_internal(ConverterPolicy::Allow, stubborn_registry)
            .unwrap_err();
        assert_eq!(again.to_string(), error.to_string());
        assert_eq!(
            inserted(&pipeline),
            Pipeline::CONVERTER_ROUNDS,
            "the retry inserted none"
        );

        // An edited graph is a new question, and gets its rounds.
        let other = pipeline.add_sink("other", F32Sink);
        pipeline.link(src, other).unwrap();
        pipeline
            .prepare_internal(ConverterPolicy::Allow, stubborn_registry)
            .unwrap_err();
        assert!(inserted(&pipeline) > Pipeline::CONVERTER_ROUNDS);
    }

    #[test]
    fn test_get_element_downcast() {
        // Test that we can retrieve and downcast elements by name
        let mut pipeline = Pipeline::new();

        // Add a source element
        let _src = pipeline.add_source("testsrc", TestSource);

        // Test successful downcast
        let element = pipeline.get_element::<TestSource>("testsrc");
        assert!(
            element.is_some(),
            "Should be able to get TestSource element"
        );

        // Test failed downcast (wrong type)
        let wrong_type = pipeline.get_element::<TestSink>("testsrc");
        assert!(
            wrong_type.is_none(),
            "Should fail to downcast to wrong type"
        );

        // Test non-existent element
        let missing = pipeline.get_element::<TestSource>("nonexistent");
        assert!(missing.is_none(), "Should return None for missing element");
    }

    #[test]
    fn test_get_element_mut_downcast() {
        // Test mutable element retrieval
        let mut pipeline = Pipeline::new();

        // Add a sink element
        let _sink = pipeline.add_sink("testsink", TestSink);

        // Get mutable reference
        let element = pipeline.get_element_mut::<TestSink>("testsink");
        assert!(
            element.is_some(),
            "Should be able to get mutable TestSink element"
        );

        // Test failed downcast (wrong type)
        let wrong_type = pipeline.get_element_mut::<TestSource>("testsink");
        assert!(
            wrong_type.is_none(),
            "Should fail to downcast to wrong type"
        );
    }

    #[test]
    fn test_get_element_from_parse() {
        // Test that get_element works with pipelines created via parse()
        use crate::elements::io::{FileSink, FileSrc};

        let pipeline =
            Pipeline::parse("filesrc location=test.bin ! passthrough ! filesink location=out.bin")
                .unwrap();

        // Element names are: filesrc_0, passthrough_1, filesink_2
        // (type name + underscore + index)

        // Should be able to get the filesrc element
        let filesrc = pipeline.get_element::<FileSrc>("filesrc_0");
        assert!(
            filesrc.is_some(),
            "Should be able to get FileSrc from parsed pipeline"
        );

        // Should be able to get the filesink element
        let filesink = pipeline.get_element::<FileSink>("filesink_2");
        assert!(
            filesink.is_some(),
            "Should be able to get FileSink from parsed pipeline"
        );

        // Wrong type should return None
        let wrong = pipeline.get_element::<FileSrc>("filesink_2");
        assert!(wrong.is_none(), "Wrong type should return None");
    }

    #[test]
    fn test_get_element_with_custom_name() {
        // Test that the "name" property can be used to give elements custom names
        use crate::elements::io::{FileSink, FileSrc};

        let pipeline = Pipeline::parse(
            "filesrc name=mysource location=test.bin ! passthrough ! filesink name=mysink location=out.bin",
        )
        .unwrap();

        // Should be able to get elements by their custom names
        let filesrc = pipeline.get_element::<FileSrc>("mysource");
        assert!(
            filesrc.is_some(),
            "Should be able to get FileSrc by custom name 'mysource'"
        );

        let filesink = pipeline.get_element::<FileSink>("mysink");
        assert!(
            filesink.is_some(),
            "Should be able to get FileSink by custom name 'mysink'"
        );

        // Auto-generated names should not exist
        let auto_name = pipeline.get_element::<FileSrc>("filesrc_0");
        assert!(
            auto_name.is_none(),
            "Auto-generated name should not exist when custom name is provided"
        );
    }
}
