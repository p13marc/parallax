//! Pipeline construction and execution.
//!
//! This module provides the core pipeline infrastructure:
//!
//! - [`Pipeline`]: The main pipeline container and DAG
//! - [`PipelineBuilder`]: Fluent builder for constructing pipelines
//! - [`Node`]: A node in the pipeline graph (wraps an element)
//! - [`Link`]: A connection between nodes
//! - [`PipelineEvent`]: Async events emitted during execution
//!
//! # Builder Example
//!
//! ```rust,ignore
//! use parallax::pipeline::PipelineBuilder;
//!
//! // Fluent builder API
//! let pipeline = PipelineBuilder::new()
//!     .source(VideoTestSrc::new())
//!     .then(VideoScale::new(1920, 1080, 1280, 720))
//!     .async_sink(FileSink::new("output.yuv"))
//!     .build()?;
//!
//! pipeline.run().await?;
//! ```
//!
//! # Manual Example
//!
//! ```rust,ignore
//! use parallax::pipeline::Pipeline;
//! use parallax::elements::{FileSrc, PassThrough, ConsoleSink};
//!
//! let mut pipeline = Pipeline::new();
//!
//! // Add elements
//! let src = pipeline.add_source("src", FileSrc::new("input.bin"));
//! let filter = pipeline.add_element("filter", PassThrough::new());
//! let sink = pipeline.add_sink("sink", ConsoleSink::new());
//!
//! // Link them
//! pipeline.link(src, filter)?;
//! pipeline.link(filter, sink)?;
//!
//! // Run the pipeline
//! pipeline.run().await?;
//! ```

mod builder;
pub mod bus;
mod driver;
mod events;
pub mod factory;
pub mod flow;
mod graph;
pub(crate) mod leaky;
pub mod parser;
pub mod probe;
pub mod rt_bridge;
pub mod rt_scheduler;
pub mod seek;
pub(crate) mod seek_ledger;
pub mod sync;
pub mod tags;
pub mod tracer;
pub mod typefind;
mod unified_executor;

pub use bus::{
    BufferingMode, Bus, BusHandle, BusStream, Message, MessageKind, MessageValue, StreamInfo,
};
pub use driver::{
    DriverConfig, DriverStats, ManualDriver, RtTimerDriverHandle, TimerDriver, TimerDriverHandle,
};
pub use events::{EndReason, EventReceiver, EventSender, EventStream, PipelineEvent, StreamError};
pub use factory::ElementFactory;
pub use graph::{
    ConverterPolicy, DotOptions, Link, LinkId, LinkInfo, LinkPolicy, Node, NodeId, Pipeline,
    PipelineState,
};
pub use parser::{ParsedElement, ParsedPipeline, PropertyValue, parse_pipeline};
pub use probe::{PadDirection, PadRef, ProbeData, ProbeId, ProbeRegistry, ProbeReturn, ProbeType};
pub use rt_bridge::{AsyncRtBridge, BridgeConfig, SharedBridge, shared_bridge};
pub use rt_scheduler::{
    ActivationRecord, BoundaryDirection, BoundaryEdge, DataThreadHandle, GraphPartition,
    NodeStatus, RtConfig, RtScheduler, SchedulingMode, spawn_data_thread,
};
pub use seek::{DurationQuery, LatencyRange, PositionQuery, SeekTranslation, SeekableQuery};
pub use sync::{
    ANCHOR_GRACE, Anchor, AnchorGate, INITIAL_GENERATION, MAX_WAIT, Pace, Realign, STALL_LIMIT,
    StallWatch, SyncBase, SyncHandle, SyncRole, clip_to_segment, frames_to_nanos, realign,
    schedule,
};
pub use tags::{TagList, TagMergeMode, TagValue};
pub use tracer::{
    DropTracer, ElementStats, FramerateTracer, LatencyTracer, PipelineStats, Tracer,
    TracerInterests, TracerRegistry,
};
pub use typefind::{MediaType, TypeFindProbability, TypeFindRegistry, TypeFindResult};
// Unified executor (primary API)
/// Deprecated alias for [`ExecutorConfig`]; there is only one executor now.
pub use unified_executor::ExecutorConfig as UnifiedExecutorConfig;
/// Deprecated alias for [`PipelineHandle`]; there is only one executor now.
pub use unified_executor::PipelineHandle as UnifiedPipelineHandle;
pub use unified_executor::{Ended, Executor, ExecutorConfig, PipelineHandle, Stopper};

// Builder API
pub use builder::{
    BranchBuilder, BuiltPipeline, ChainedTransform, ChainedTransform2, FanoutBuilder, FromSource,
    PipelineBuilder, PipelineFragment, ToSink, from, to,
};
