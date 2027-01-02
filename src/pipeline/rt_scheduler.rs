//! Real-time scheduler for hybrid pipeline execution.
//!
//! This module provides the RT scheduling infrastructure that works alongside
//! the Tokio-based async executor to enable hybrid pipelines where:
//! - I/O-bound elements run in Tokio async tasks
//! - CPU-bound RT-safe elements run in dedicated real-time threads
//!
//! # Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────┐
//! │                        Tokio Runtime                            │
//! │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
//! │  │  TcpSrc      │  │  FileSrc     │  │  HttpSrc     │          │
//! │  │  (async I/O) │  │  (async I/O) │  │  (async I/O) │          │
//! │  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
//! │         │                 │                 │                   │
//! │         ▼                 ▼                 ▼                   │
//! │  ┌─────────────────────────────────────────────────────────┐   │
//! │  │              AsyncRtBridge (boundary)                   │   │
//! │  └─────────────────────────────────────────────────────────┘   │
//! └─────────────────────────────────────────────────────────────────┘
//!                               │
//!                               ▼
//! ┌─────────────────────────────────────────────────────────────────┐
//! │                    RT Data Thread(s)                            │
//! │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
//! │  │  Decoder     │──│  Mixer       │──│  AudioSink   │          │
//! │  │  (sync)      │  │  (sync)      │  │  (sync)      │          │
//! │  └──────────────┘  └──────────────┘  └──────────────┘          │
//! │                                                                 │
//! │  Driver-based scheduling, deterministic latency                │
//! └─────────────────────────────────────────────────────────────────┘
//! ```
//!
//! # Scheduling Model
//!
//! The RT scheduler uses a driver-based pull model inspired by PipeWire:
//!
//! 1. A **driver node** initiates each processing cycle (via timer or hardware)
//! 2. Nodes are processed in **dependency order** (topological sort)
//! 3. Each node's **activation record** tracks pending dependencies
//! 4. When all dependencies are satisfied, the node processes its data
//! 5. **eventfd** is used for efficient inter-thread signaling
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::pipeline::rt_scheduler::{RtScheduler, RtConfig, SchedulingMode};
//!
//! let config = RtConfig {
//!     mode: SchedulingMode::Hybrid,
//!     quantum: 256,  // samples per cycle
//!     rt_priority: Some(50),
//!     data_threads: 1,
//!     ..Default::default()
//! };
//!
//! let scheduler = RtScheduler::new(config);
//! ```

use crate::element::{AsyncElementDyn, DynAsyncElement};
use crate::error::{Error, Result};
use crate::memory::EventFd;
use crate::pipeline::rt_bridge::{AsyncRtBridge, BridgeConfig};
use crate::pipeline::{NodeId, Pipeline};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};
use std::thread::JoinHandle;

// ============================================================================
// Configuration
// ============================================================================

/// Scheduling mode for the pipeline executor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SchedulingMode {
    /// All nodes run in Tokio async tasks (current default behavior).
    #[default]
    Async,

    /// RT-safe nodes run in dedicated RT thread(s), async nodes in Tokio.
    ///
    /// The executor automatically partitions the graph based on element
    /// affinity and inserts bridges at async↔RT boundaries.
    Hybrid,

    /// Every node that *can* run on an RT thread does.
    ///
    /// This differs from [`Hybrid`](Self::Hybrid) only in being less
    /// selective: `Hybrid` additionally requires a
    /// [`LatencyHint`](crate::element::LatencyHint) of `UltraLow` or `Low`,
    /// whereas `RealTime` takes any node whose
    /// [`ExecutionHints`](crate::element::ExecutionHints) report `rt_safe`.
    ///
    /// # This is not a guarantee, and it does not error
    ///
    /// Nodes that are not RT-safe do **not** cause an error — they are placed
    /// on Tokio tasks and bridged, exactly as under `Hybrid`. A graph in which
    /// *no* node is RT-safe therefore runs fully async; the executor logs a
    /// warning naming the graph rather than failing, because a pipeline that
    /// still works is more useful than one that refuses to start.
    ///
    /// Note also that [`ExecutorConfig::auto_strategy`](crate::pipeline::ExecutorConfig)
    /// only overrides the configured mode when it was left at its
    /// [`Default`] (`Async`); setting `RealTime` explicitly is respected.
    RealTime,
}

/// Configuration for real-time scheduling.
#[derive(Debug, Clone)]
pub struct RtConfig {
    /// Scheduling mode.
    ///
    /// When this config is used through an
    /// [`Executor`](crate::pipeline::Executor), this field is **overridden**
    /// by [`ExecutorConfig::scheduling`](crate::pipeline::ExecutorConfig),
    /// which is the single source of truth. It matters only when driving an
    /// [`RtScheduler`] directly.
    pub mode: SchedulingMode,

    /// Quantum (samples per processing cycle).
    ///
    /// For audio at 48kHz:
    /// - 64 samples = 1.3ms (professional audio)
    /// - 256 samples = 5.3ms (low latency)
    /// - 1024 samples = 21.3ms (standard)
    ///
    /// Default is 256.
    pub quantum: u32,

    /// Real-time thread priority (SCHED_FIFO).
    ///
    /// Requires CAP_SYS_NICE or root. Range 1-99.
    /// `None` means use default thread priority.
    pub rt_priority: Option<i32>,

    /// Number of RT data threads.
    ///
    /// - 0: Disable RT threads (all in Tokio)
    /// - 1: Single RT thread (default)
    /// - N: Multiple RT threads for parallel processing
    /// - -1: One thread per CPU core
    pub data_threads: i32,

    /// Bridge buffer capacity for async↔RT boundaries.
    pub bridge_capacity: usize,

    /// How long a data thread waits, once its inputs are over, for a full
    /// output bridge to take one more buffer (#784). A bridge that stays
    /// full that long has no consumer left, and what was still meant for it
    /// is dropped, with a warning.
    ///
    /// The bound is per buffer, not for the end of the stream as a whole: a
    /// consumer that is slow but alive is waited on for every buffer in
    /// flight, so the thread can be at its end for that many times this.
    /// Time spent paused does not count (#658): a sink holding for a pause
    /// takes nothing until the resume, and is not gone. Zero gives up at the
    /// first try that finds the bridge full.
    ///
    /// Default is 2 seconds.
    pub end_of_stream_drain: std::time::Duration,

    /// How long [`PipelineHandle::wait`](crate::pipeline::PipelineHandle::wait)
    /// lets a data thread work through what the tasks left in its input
    /// bridges, once they have all ended, before it stops the thread (#797).
    /// What the thread had not reached by then is dropped, with a warning;
    /// one that has come to the end of its inputs by then is left to deliver
    /// and flush the rest.
    ///
    /// The bound is for the whole of it, not per buffer. It applies only to
    /// a thread fed by tasks alone: one with a source of its own is waited
    /// for as long as its stream lasts. Time spent paused does not count
    /// (#722): a sink on the thread holds for the pause, and the allowance
    /// starts again, whole, at the resume.
    ///
    /// Default is 5 seconds.
    pub tail: std::time::Duration,
}

impl Default for RtConfig {
    fn default() -> Self {
        Self {
            mode: SchedulingMode::default(),
            quantum: 256,
            rt_priority: None,
            data_threads: 1,
            bridge_capacity: 16,
            end_of_stream_drain: std::time::Duration::from_secs(2),
            tail: std::time::Duration::from_secs(5),
        }
    }
}

impl RtConfig {
    /// Create a config for pure async execution (no RT threads).
    pub fn async_only() -> Self {
        Self {
            mode: SchedulingMode::Async,
            data_threads: 0,
            ..Default::default()
        }
    }

    /// Create a config for hybrid execution.
    pub fn hybrid() -> Self {
        Self {
            mode: SchedulingMode::Hybrid,
            ..Default::default()
        }
    }

    /// Create a config that puts every RT-safe node on an RT thread.
    ///
    /// Unlike [`hybrid`](Self::hybrid), this does not additionally require a
    /// low latency hint. See [`SchedulingMode::RealTime`] for what it does and
    /// does not guarantee.
    pub fn realtime() -> Self {
        Self {
            mode: SchedulingMode::RealTime,
            ..Default::default()
        }
    }

    /// Create a config for low-latency audio.
    pub fn low_latency_audio() -> Self {
        Self {
            mode: SchedulingMode::Hybrid,
            quantum: 64,
            rt_priority: Some(50),
            data_threads: 1,
            bridge_capacity: 4,
            ..Default::default()
        }
    }

    /// Set the quantum.
    pub fn with_quantum(mut self, quantum: u32) -> Self {
        self.quantum = quantum;
        self
    }

    /// Set the RT priority.
    pub fn with_priority(mut self, priority: i32) -> Self {
        self.rt_priority = Some(priority);
        self
    }
}

// ============================================================================
// Activation Record
// ============================================================================

/// Processing state for a node.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeStatus {
    /// Node is idle, waiting for next cycle.
    Idle = 0,
    /// Node needs data from upstream.
    NeedData = 1,
    /// Node has data ready for downstream.
    HaveData = 2,
    /// Node is currently processing.
    Processing = 3,
}

impl From<u8> for NodeStatus {
    fn from(val: u8) -> Self {
        match val {
            0 => Self::Idle,
            1 => Self::NeedData,
            2 => Self::HaveData,
            3 => Self::Processing,
            _ => Self::Idle,
        }
    }
}

/// Activation record for a node in the RT scheduler.
///
/// This tracks the node's dependencies and processing state.
/// Inspired by PipeWire's activation records.
#[repr(C)]
pub struct ActivationRecord {
    /// Number of dependencies (set during graph setup).
    pub required: AtomicU32,

    /// Remaining dependencies for current cycle.
    pub pending: AtomicU32,

    /// Current processing status.
    pub status: AtomicU8,

    /// Eventfd to signal when node is ready to process.
    pub trigger: EventFd,
}

impl ActivationRecord {
    /// Create a new activation record.
    pub fn new() -> Result<Self> {
        Ok(Self {
            required: AtomicU32::new(0),
            pending: AtomicU32::new(0),
            status: AtomicU8::new(NodeStatus::Idle as u8),
            trigger: EventFd::new()?,
        })
    }

    /// Set the number of required dependencies.
    pub fn set_required(&self, count: u32) {
        self.required.store(count, Ordering::Release);
    }

    /// Reset pending to required at the start of a cycle.
    pub fn reset_pending(&self) {
        let req = self.required.load(Ordering::Acquire);
        self.pending.store(req, Ordering::Release);
    }

    /// Decrement pending count. Returns true if node is now ready (pending == 0).
    pub fn decrement_pending(&self) -> bool {
        let prev = self.pending.fetch_sub(1, Ordering::AcqRel);
        prev == 1 // Was 1, now 0
    }

    /// Check if the node is ready to process (pending == 0).
    pub fn is_ready(&self) -> bool {
        self.pending.load(Ordering::Acquire) == 0
    }

    /// Get the current status.
    pub fn status(&self) -> NodeStatus {
        NodeStatus::from(self.status.load(Ordering::Acquire))
    }

    /// Set the status.
    pub fn set_status(&self, status: NodeStatus) {
        self.status.store(status as u8, Ordering::Release);
    }

    /// Signal that this node is ready to process.
    pub fn signal(&self) -> Result<()> {
        self.trigger.notify()
    }

    /// Wait for the trigger (non-blocking).
    pub fn try_wait(&self) -> Result<bool> {
        self.trigger.try_wait()
    }
}

// ============================================================================
// Graph Partition
// ============================================================================

/// Result of partitioning a pipeline graph for hybrid execution.
#[derive(Debug)]
pub struct GraphPartition {
    /// Nodes that should run in Tokio async tasks.
    pub async_nodes: Vec<NodeId>,

    /// Nodes that should run in RT thread(s).
    pub rt_nodes: Vec<NodeId>,

    /// Edges that cross the async↔RT boundary.
    pub boundary_edges: Vec<BoundaryEdge>,
}

/// An edge that crosses the async↔RT boundary.
#[derive(Debug, Clone)]
pub struct BoundaryEdge {
    /// Source node (in one domain).
    pub source: NodeId,
    /// Source pad name.
    pub source_pad: String,
    /// Sink node (in the other domain).
    pub sink: NodeId,
    /// Sink pad name.
    pub sink_pad: String,
    /// Direction of the crossing.
    pub direction: BoundaryDirection,
}

/// Direction of a boundary crossing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryDirection {
    /// Data flows from async to RT.
    AsyncToRt,
    /// Data flows from RT to async.
    RtToAsync,
}

impl GraphPartition {
    /// Create an empty partition.
    pub fn new() -> Self {
        Self {
            async_nodes: Vec::new(),
            rt_nodes: Vec::new(),
            boundary_edges: Vec::new(),
        }
    }

    /// Check if any nodes are assigned to RT.
    pub fn has_rt_nodes(&self) -> bool {
        !self.rt_nodes.is_empty()
    }

    /// Check if there are boundary crossings.
    pub fn has_boundaries(&self) -> bool {
        !self.boundary_edges.is_empty()
    }
}

impl Default for GraphPartition {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// RT Scheduler
// ============================================================================

/// Real-time scheduler for hybrid pipeline execution.
pub struct RtScheduler {
    /// Configuration.
    config: RtConfig,

    /// Activation records for RT nodes.
    activations: HashMap<NodeId, Arc<ActivationRecord>>,

    /// Processing order (topologically sorted RT nodes).
    processing_order: Vec<NodeId>,

    /// Driver node (initiates each cycle).
    driver: Option<NodeId>,

    /// Bridges at async↔RT boundaries.
    bridges: HashMap<(NodeId, NodeId), Arc<AsyncRtBridge>>,
}

impl RtScheduler {
    /// Create a new RT scheduler with the given configuration.
    pub fn new(config: RtConfig) -> Self {
        Self {
            config,
            activations: HashMap::new(),
            processing_order: Vec::new(),
            driver: None,
            bridges: HashMap::new(),
        }
    }

    /// Get the configuration.
    pub fn config(&self) -> &RtConfig {
        &self.config
    }

    /// Partition a pipeline graph for hybrid execution.
    pub fn partition_graph(&self, pipeline: &Pipeline) -> Result<GraphPartition> {
        let mut partition = GraphPartition::new();

        // Classify each node
        for node_id in pipeline.node_ids() {
            let node = pipeline
                .get_node(node_id)
                .ok_or_else(|| Error::Pipeline("node not found".into()))?;

            if self.should_run_rt(node) {
                partition.rt_nodes.push(node_id);
            } else {
                partition.async_nodes.push(node_id);
            }
        }

        // Find boundary edges
        for node_id in pipeline.node_ids() {
            let is_async = partition.async_nodes.contains(&node_id);

            for (child_id, link) in pipeline.children(node_id) {
                let child_is_async = partition.async_nodes.contains(&child_id);

                if is_async != child_is_async {
                    partition.boundary_edges.push(BoundaryEdge {
                        source: node_id,
                        source_pad: link.src_pad.clone(),
                        sink: child_id,
                        sink_pad: link.sink_pad.clone(),
                        direction: if is_async {
                            BoundaryDirection::AsyncToRt
                        } else {
                            BoundaryDirection::RtToAsync
                        },
                    });
                }
            }
        }

        Ok(partition)
    }

    /// Determine if a node should run in the RT thread based on scheduling
    /// mode and element capabilities (derived from ExecutionHints).
    fn should_run_rt(&self, node: &crate::pipeline::Node) -> bool {
        // A muxer is routed by pad (`MuxInputs`), and the RT thread hands
        // every input to the pad-less path: one that tells its pads apart
        // stays async. One that does not is fed from each of its input
        // bridges in turn.
        if node.element().is_some_and(|e| {
            use crate::element::SendAsyncElementDyn;
            !e.mux_pads().is_empty()
        }) {
            return false;
        }
        let hints = node.execution_hints();
        match self.config.mode {
            // All async: nothing runs in RT
            SchedulingMode::Async => false,
            // All RT: only RT-safe elements qualify
            SchedulingMode::RealTime => hints.is_rt_safe(),
            // Hybrid: RT-safe + low latency elements run in RT
            SchedulingMode::Hybrid => {
                hints.is_rt_safe()
                    && matches!(
                        hints.latency,
                        crate::element::LatencyHint::UltraLow | crate::element::LatencyHint::Low
                    )
            }
        }
    }

    /// Set up activation records for RT nodes.
    pub fn setup_activations(&mut self, partition: &GraphPartition) -> Result<()> {
        self.activations.clear();

        for &node_id in &partition.rt_nodes {
            let activation = Arc::new(ActivationRecord::new()?);
            self.activations.insert(node_id, activation);
        }

        Ok(())
    }

    /// Compute the processing order for RT nodes.
    pub fn compute_processing_order(
        &mut self,
        partition: &GraphPartition,
        pipeline: &Pipeline,
    ) -> Result<()> {
        // Topological sort of RT nodes based on dependencies
        let mut order = Vec::new();
        let mut visited = std::collections::HashSet::new();
        let rt_set: std::collections::HashSet<_> = partition.rt_nodes.iter().copied().collect();

        for &node_id in &partition.rt_nodes {
            self.topo_visit(node_id, pipeline, &rt_set, &mut visited, &mut order)?;
        }

        self.processing_order = order;
        Ok(())
    }

    /// Topological sort helper.
    fn topo_visit(
        &self,
        node_id: NodeId,
        pipeline: &Pipeline,
        rt_set: &std::collections::HashSet<NodeId>,
        visited: &mut std::collections::HashSet<NodeId>,
        order: &mut Vec<NodeId>,
    ) -> Result<()> {
        if visited.contains(&node_id) {
            return Ok(());
        }
        visited.insert(node_id);

        // Visit all RT dependencies first
        for (parent_id, _link) in pipeline.parents(node_id) {
            if rt_set.contains(&parent_id) {
                self.topo_visit(parent_id, pipeline, rt_set, visited, order)?;
            }
        }

        order.push(node_id);
        Ok(())
    }

    /// Set up dependency counts in activation records.
    pub fn setup_dependencies(
        &mut self,
        partition: &GraphPartition,
        pipeline: &Pipeline,
    ) -> Result<()> {
        let rt_set: std::collections::HashSet<_> = partition.rt_nodes.iter().copied().collect();

        for &node_id in &partition.rt_nodes {
            // Count only RT→RT dependencies (not bridges).
            // Bridge inputs are polled directly via try_pop() in the data thread,
            // so they don't need activation-based dependency tracking.
            let mut dep_count = 0u32;
            for (parent_id, _link) in pipeline.parents(node_id) {
                if rt_set.contains(&parent_id) {
                    dep_count += 1;
                }
            }

            if let Some(activation) = self.activations.get(&node_id) {
                activation.set_required(dep_count);
            }
        }

        Ok(())
    }

    /// Create bridges for boundary edges.
    pub fn create_bridges(&mut self, partition: &GraphPartition) -> Result<()> {
        self.bridges.clear();

        for edge in &partition.boundary_edges {
            let bridge = Arc::new(AsyncRtBridge::new(
                BridgeConfig::with_capacity(self.config.bridge_capacity).with_name(format!(
                    "{}:{} -> {}:{}",
                    edge.source.0.index(),
                    edge.source_pad,
                    edge.sink.0.index(),
                    edge.sink_pad
                )),
            )?);
            self.bridges.insert((edge.source, edge.sink), bridge);
        }

        Ok(())
    }

    /// Get a bridge for a boundary edge.
    pub fn get_bridge(&self, source: NodeId, sink: NodeId) -> Option<Arc<AsyncRtBridge>> {
        self.bridges.get(&(source, sink)).cloned()
    }

    /// Get the activation record for a node.
    pub fn get_activation(&self, node_id: NodeId) -> Option<Arc<ActivationRecord>> {
        self.activations.get(&node_id).cloned()
    }

    /// Get the processing order.
    pub fn processing_order(&self) -> &[NodeId] {
        &self.processing_order
    }

    /// Set the driver node.
    pub fn set_driver(&mut self, node_id: NodeId) {
        self.driver = Some(node_id);
    }

    /// Get the driver node.
    pub fn driver(&self) -> Option<NodeId> {
        self.driver
    }

    /// Select a driver node automatically.
    ///
    /// Chooses the first sink node in the RT partition as the driver.
    pub fn select_driver(&mut self, partition: &GraphPartition, pipeline: &Pipeline) {
        // Find sinks in RT partition
        for &node_id in &partition.rt_nodes {
            if let Some(node) = pipeline.get_node(node_id)
                && node.element_type() == crate::element::ElementType::Sink
            {
                self.driver = Some(node_id);
                return;
            }
        }

        // If no sink, use the last node in processing order
        if let Some(&last) = self.processing_order.last() {
            self.driver = Some(last);
        }
    }

    /// Build a map from each RT node to its downstream RT dependents.
    ///
    /// This is used by the data thread to signal downstream nodes
    /// after processing completes.
    pub fn build_downstream_map(
        &self,
        partition: &GraphPartition,
        pipeline: &Pipeline,
    ) -> HashMap<NodeId, Vec<NodeId>> {
        let rt_set: std::collections::HashSet<_> = partition.rt_nodes.iter().copied().collect();
        let mut map = HashMap::new();

        for &node_id in &partition.rt_nodes {
            let downstreams: Vec<NodeId> = pipeline
                .children(node_id)
                .into_iter()
                .filter(|(child_id, _)| rt_set.contains(child_id))
                .map(|(child_id, _)| child_id)
                .collect();
            map.insert(node_id, downstreams);
        }

        map
    }

    /// Get all activation records.
    pub fn activations(&self) -> &HashMap<NodeId, Arc<ActivationRecord>> {
        &self.activations
    }

    /// Get all bridges.
    pub fn bridges(&self) -> &HashMap<(NodeId, NodeId), Arc<AsyncRtBridge>> {
        &self.bridges
    }
}

// ============================================================================
// Data Thread
// ============================================================================

/// Handle to a running data thread.
pub struct DataThreadHandle {
    /// Thread join handle.
    handle: Option<JoinHandle<Result<()>>>,

    /// Thread name, so a panic can say which one died.
    name: String,

    /// Signal to stop the thread.
    stop_signal: Arc<std::sync::atomic::AtomicBool>,
    /// See [`ends_on_its_own`](Self::ends_on_its_own).
    ends_on_its_own: bool,
    /// See [`has_sources`](Self::has_sources).
    has_sources: bool,
    /// See [`feeds_tasks`](Self::feeds_tasks).
    feeds_tasks: bool,
    /// Closed when the thread is gone: it holds the sender for as long as
    /// it lives, however it comes to stop.
    exited: tokio::sync::watch::Receiver<()>,
}

impl DataThreadHandle {
    /// Check if the thread is still running.
    pub fn is_running(&self) -> bool {
        self.handle.as_ref().is_some_and(|h| !h.is_finished())
    }

    /// Resolves when the thread has stopped — by reaching the end of its
    /// stream, by being told to, or by panicking. A wait, not a poll: a
    /// live source on the thread can run for hours.
    pub async fn exited(&self) {
        let mut exited = self.exited.clone();
        // Nothing is ever sent; the sender going away is the news.
        while exited.changed().await.is_ok() {}
    }

    /// Whether the thread ends by itself when the stream does: it has input
    /// bridges or sources of its own, and stops once every bridge is over
    /// and empty and every source has ended.
    pub fn ends_on_its_own(&self) -> bool {
        self.ends_on_its_own
    }

    /// Whether a source runs on this thread. Such a thread is the stream,
    /// not the tail of one: the run waits for it as it waits for a source's
    /// task, for as long as it takes.
    pub fn has_sources(&self) -> bool {
        self.has_sources
    }

    /// Whether anything this thread makes leaves it for a task. Once the
    /// tasks have all ended, such a thread is producing for nobody.
    pub fn feeds_tasks(&self) -> bool {
        self.feeds_tasks
    }

    /// Signal the thread to stop.
    pub fn signal_stop(&self) {
        self.stop_signal
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Wait for the thread to finish.
    pub fn join(mut self) -> Result<()> {
        if let Some(handle) = self.handle.take() {
            let name = self.name.clone();
            handle.join().unwrap_or_else(|payload| {
                Err(Error::Panic {
                    node: name,
                    message: crate::error::panic_message(payload.as_ref()),
                })
            })
        } else {
            Ok(())
        }
    }
}

impl Drop for DataThreadHandle {
    fn drop(&mut self) {
        self.signal_stop();
    }
}

/// How long the data thread sleeps waiting for the driver's tick before it
/// looks at its stop flag again. Between two ticks it sleeps in `poll(2)` on
/// the driver's eventfd and wakes the moment the tick comes; this bound only
/// says how soon a stop that arrives with no tick is noticed. It used to spin
/// on a non-blocking read instead, one core at 100% for the whole run (#532).
const TICK_WAIT: std::time::Duration = std::time::Duration::from_millis(10);

/// Run a future to completion on the data thread: the fallback for an
/// element with no inline body, and how `flush` is called at the end. The
/// thread has no runtime of its own, so one is built the first time it is
/// needed and kept in `fallback` for the thread's life.
fn block_on<F: std::future::Future>(
    fallback: &mut Option<tokio::runtime::Runtime>,
    future: F,
) -> Result<F::Output> {
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        return Ok(handle.block_on(future));
    }
    let rt = match fallback {
        Some(rt) => rt,
        None => fallback.insert(
            // With the time and I/O drivers: a `flush` or a `process` that
            // awaits a timer or a socket must not find them missing.
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(Error::Io)?,
        ),
    };
    Ok(rt.block_on(future))
}

/// The nodes of one data thread and the buffers in flight between them.
///
/// Every edge out of a node holds **one** buffer at most — a bridge has its
/// ring, an RT neighbour has one input slot — and a node whose output has
/// nowhere to go keeps it in `held` and is given no input until it has left.
/// That is the whole of the flow control: a transform that makes several
/// buffers from one input hands them on one per cycle and takes its next
/// input when the last has gone, so nothing queues without bound and nothing
/// is replaced before it was read (#467).
struct RtNodes {
    elements: HashMap<NodeId, Box<DynAsyncElement<'static>>>,
    /// Every bridge out of a node, one per async consumer (#530).
    output_bridges: Bridges,
    /// Every RT reader of a node: a node feeds all of them.
    downstream_map: HashMap<NodeId, Vec<NodeId>>,
    /// The input slot of a node fed by an RT neighbour.
    slots: HashMap<NodeId, crate::buffer::Buffer>,
    /// A node's output that its destination had no room for.
    held: HashMap<NodeId, crate::buffer::Buffer>,
    /// The sources. A source is what paces the thread and has no input to
    /// leave waiting, so it is never held back: what it makes when there is
    /// no room is dropped, which is what a live capture needs — the newest
    /// data is lost here, not an ever older backlog kept.
    sources: std::collections::HashSet<NodeId>,
    /// The sinks (#722). While the pipeline is paused they are given no
    /// input — it waits where it is, as a blocked node's does — and they
    /// are told `Pause` and `Resume`, once per transition.
    sinks: std::collections::HashSet<NodeId>,
    /// Output bridges nobody is reading any more (end of stream only).
    dead: std::collections::HashSet<(NodeId, usize)>,
    /// How long the end of the stream waits for room in a full bridge
    /// before it takes the bridge for dead (`RtConfig::end_of_stream_drain`).
    end_of_stream_drain: std::time::Duration,
    /// Buffers dropped at the end of the stream for a dead bridge.
    lost: usize,
    /// Buffers a source made that had nowhere to go.
    source_drops: u64,
    /// The runtime `block_on` runs on, once something needed one.
    fallback: Option<tokio::runtime::Runtime>,
    /// The error that ends the run: the first one an element gave that was
    /// neither a shed buffer nor a clean quit (#480).
    failed: Option<(NodeId, Error)>,
    /// An element answered `Error::Shutdown`: the thread ends cleanly.
    quit: bool,
    /// The elements that ended the run themselves, by an error or by
    /// `Error::Shutdown`. A sink among them is told nothing it does not
    /// know: it gets its goodbye without the event before it.
    gave_up: std::collections::HashSet<NodeId>,
    /// The sources that have said the stream is over. A source is not
    /// called again once it has.
    ended: std::collections::HashSet<NodeId>,
    /// The pipeline is paused (#658), as the thread last read the gate: a
    /// source here makes nothing and a sink here takes nothing (#722) until
    /// it is resumed. Only `set_paused` changes it, so it is `true` exactly
    /// while the sinks here have been told `Pause` and not yet `Resume`.
    paused: bool,
    /// The pause gate itself (`RtReport::paused`): read once a cycle into
    /// `paused`, and looked at directly by the end of the stream, which
    /// does not count paused time against its wait for room.
    gate: tokio::sync::watch::Receiver<bool>,
    /// Whether the gate can still change: once its senders are gone, it is
    /// read one last time and not again.
    gate_open: bool,
    /// The thread was told to stop (`DataThreadHandle::signal_stop`): from
    /// then on a pause no longer holds the end of the stream's wait open.
    told_to_stop: Arc<std::sync::atomic::AtomicBool>,
    /// The run was aborted (`RtReport::cut`). The end of the stream looks at
    /// it between any two steps (`cut_short`).
    cut: Arc<std::sync::atomic::AtomicBool>,
    /// The end of the stream was given up part way — the run was aborted,
    /// or the thread told to stop while a sink here was still held by a
    /// pause: nothing more is delivered or flushed, and the sinks hear the
    /// run's own outcome.
    abandoned: bool,
}

/// What the data thread tells the run, and asks of it (#480). The thread is
/// not a task: it has no guard on the run's outcome, so the executor hands
/// it these.
#[non_exhaustive]
pub struct RtReport {
    /// An element failed: the run ends with this error, attributed to the
    /// element by name.
    pub fail: Box<dyn Fn(&str, &Error) + Send>,
    /// An element asked to quit ([`Error::Shutdown`]): the run winds down as
    /// it does when one in a task asks (#794). It is called once `stop` is
    /// up, from this thread, which feeds nothing more by then.
    pub wind_down: Box<dyn Fn() + Send>,
    /// How the run ended, if it has: what a sink on this thread is told when
    /// the thread is stopped from outside.
    pub outcome: Box<dyn Fn() -> Option<crate::pipeline::EndReason> + Send>,
    /// The bound on one sink's `finish`.
    pub finish_timeout: std::time::Duration,
    /// The nodes' names in the pipeline: what a failure is attributed to.
    pub names: HashMap<NodeId, String>,
    /// The run's cooperative stop: once raised, a source on this thread is
    /// over, as a source in a task is — what is in flight still arrives.
    pub stop: Arc<std::sync::atomic::AtomicBool>,
    /// The run was aborted (#400): raised before `stop`, so a stop seen with
    /// this up is an abort's, and nothing more is delivered or flushed (#514).
    pub cut: Arc<std::sync::atomic::AtomicBool>,
    /// The pause gate (`PipelineHandle::pause`, #658): while it reads
    /// `true`, a source on this thread makes nothing, as a source in a task
    /// does not, and a sink on it takes nothing (#722): it is told `Pause`
    /// and `Resume` once per transition, and its input waits where it is.
    /// Its transforms are not gated. The thread looks once a cycle and
    /// reads the value only when it changed: `has_changed` is one atomic
    /// load, so the value's lock is taken only just after a pause or a
    /// resume. At the end of the stream, paused time does not count against
    /// the wait for room in an output bridge: a sink holding for the pause
    /// is not a sink that has gone.
    pub paused: tokio::sync::watch::Receiver<bool>,
}

impl RtReport {
    /// A report that goes nowhere: for a data thread run outside an
    /// executor, where a failure is only the thread's own result.
    ///
    /// The struct is `#[non_exhaustive]`, so code outside this crate builds
    /// one here and then assigns the fields it needs (#648).
    pub fn detached() -> Self {
        Self {
            fail: Box::new(|_, _| {}),
            wind_down: Box::new(|| {}),
            outcome: Box::new(|| None),
            finish_timeout: std::time::Duration::from_secs(2),
            names: HashMap::new(),
            stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            cut: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            // Never paused: the sender is gone, and the value stays `false`.
            paused: tokio::sync::watch::channel(false).1,
        }
    }
}

impl RtNodes {
    /// Look at the pause gate (#658), once a cycle, and read it only when
    /// it changed: `has_changed` is one atomic load, so the value's lock is
    /// taken only just after a pause or a resume.
    fn read_gate(&mut self) {
        if !self.gate_open {
            return;
        }
        let paused = match self.gate.has_changed() {
            Ok(false) => return,
            Ok(true) => *self.gate.borrow_and_update(),
            Err(_) => {
                self.gate_open = false;
                *self.gate.borrow()
            }
        };
        self.set_paused(paused);
    }

    /// Take the gate's value, and on a transition tell the sinks here
    /// (#722): `Pause` or `Resume`, once each, as a sink's task tells its
    /// element. `handle_downstream_event` is sync and the two events carry
    /// nothing, so this neither waits nor allocates.
    fn set_paused(&mut self, paused: bool) {
        if paused == self.paused {
            return;
        }
        self.paused = paused;
        for node in &self.sinks {
            if let Some(element) = self.elements.get_mut(node) {
                let event = if paused {
                    crate::event::Event::Pause
                } else {
                    crate::event::Event::Resume
                };
                let _ = element.handle_downstream_event(event);
            }
        }
    }

    /// Whether the end of the stream has been given up, looking at the cut
    /// first (#795). Asked before every step of it, because an abort can
    /// land while the thread is in any of them: the reader of an output
    /// bridge is cancelled by then, and waiting for it to make room would
    /// hold up the caller of `abort()`, which joins this thread. Only a
    /// flush already running is waited for. A clean `stop()` raises no cut.
    fn cut_short(&mut self) -> bool {
        if self.cut.load(std::sync::atomic::Ordering::Acquire) {
            self.abandoned = true;
        }
        self.abandoned
    }

    /// Whether a sink here may be fed at the end of the stream (#722). Not
    /// while the pipeline is paused: what is left for it waits for the
    /// resume, as what is left in a held sink's bridge does, and an end with
    /// nothing left for it does not wait at all. The end of the stream is
    /// not the real-time path, so this sleeps between looks at the gate, as
    /// the wait for room in a bridge does.
    ///
    /// `stop()` resumes the pipeline, so what is held is delivered. An
    /// abort resumes it too, after raising the cut, and a thread told to
    /// stop while paused is being taken down: in both cases the end of the
    /// stream is abandoned — nothing more is delivered or flushed (#514).
    /// The cut is read on every look, not only while holding: an abort that
    /// lands while the thread is elsewhere in the end of the stream (inside
    /// a flush, or waiting on a bridge) is first seen here as a resume.
    fn may_feed_sink(&mut self) -> bool {
        loop {
            self.read_gate();
            // Read after the gate: an abort raises the cut before it
            // resumes, so a resume seen with the cut up is an abort's.
            if self.cut_short() {
                return false;
            }
            if !self.paused {
                return true;
            }
            if self.told_to_stop.load(std::sync::atomic::Ordering::Acquire) {
                self.abandoned = true;
                return false;
            }
            std::thread::sleep(TICK_WAIT);
        }
    }

    /// Whether the end of the stream should wait on a full bridge without
    /// counting the time (#658): the pipeline is paused, a resume can still
    /// come, and the thread has not been told to stop. `stop()`, `abort()`
    /// and a failure resume the pipeline; the run tells the thread to stop
    /// once no task is left to read its bridges (the tasks have ended, or
    /// `abort()` cut them), and so does dropping its handle. From then on
    /// the wait is bounded again, paused or not.
    fn held_by_pause(&self) -> bool {
        self.gate.has_changed().is_ok()
            && *self.gate.borrow()
            && !self.told_to_stop.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Whether every destination of a node has room for one more buffer:
    /// each of its bridges, and the input slot of each of its RT readers.
    fn has_room(&self, node: NodeId) -> bool {
        let bridges = self
            .output_bridges
            .get(&node)
            .map_or(&[][..], Vec::as_slice);
        let readers = self
            .downstream_map
            .get(&node)
            .map_or(&[][..], Vec::as_slice);
        bridges.iter().all(|bridge| !bridge.is_full())
            && readers
                .iter()
                .all(|reader| !self.slots.contains_key(reader))
    }

    /// Hand a node's output to every place it goes (#530), or give it back
    /// if one of them has no room: siblings are held back together, as an
    /// async fan-out of `Block` links is. A node with no destination is a
    /// sink: the buffer is done.
    ///
    /// A source is not held back. Where a destination has no room, that
    /// destination loses the buffer and the others still get it: a full
    /// bridge keeps what it has, and an RT reader's unread buffer is the
    /// older frame, which the new one replaces.
    fn place(
        &mut self,
        node: NodeId,
        buffer: crate::buffer::Buffer,
    ) -> std::result::Result<(), crate::buffer::Buffer> {
        let is_source = self.sources.contains(&node);
        if !is_source && !self.has_room(node) {
            return Err(buffer);
        }
        let bridges = self
            .output_bridges
            .get(&node)
            .map_or(&[][..], Vec::as_slice);
        let readers = self
            .downstream_map
            .get(&node)
            .map_or(&[][..], Vec::as_slice);
        let mut out = HandOut::new(buffer, bridges.len() + readers.len());
        let mut drops = 0u64;
        for bridge in bridges {
            // A non-source checked the room first, and this thread is the
            // bridge's one producer: only a source's push can be refused.
            if bridge.try_push(out.next()).is_err() {
                drops += 1;
            }
        }
        for &reader in readers {
            if self.slots.insert(reader, out.next()).is_some() {
                drops += 1;
            }
        }
        for _ in 0..drops {
            self.source_dropped(node);
        }
        Ok(())
    }

    /// Count a buffer a source made that was lost. Said at 1, 2, 4, 8…
    /// drops: a stalled consumer makes this every cycle, and a line a cycle
    /// is noise (and work) on this thread.
    fn source_dropped(&mut self, node: NodeId) {
        self.source_drops += 1;
        if self.source_drops.is_power_of_two() {
            tracing::warn!(
                "node {:?}: no room for a source's output; {} buffer(s) dropped so far",
                node,
                self.source_drops
            );
        }
    }

    /// Move on what a node made earlier — the buffer held from a refused
    /// attempt first, then whatever its transform still has queued — until
    /// the destination refuses one. That one is kept in `held`.
    fn drain(&mut self, node: NodeId) {
        loop {
            let buffer = match self.held.remove(&node) {
                Some(buffer) => buffer,
                None => match self.elements.get_mut(&node).and_then(|e| e.take_pending()) {
                    Some(buffer) => buffer,
                    None => return,
                },
            };
            if let Err(back) = self.place(node, buffer) {
                self.held.insert(node, back);
                return;
            }
        }
    }

    /// Whether a node must not be given input this cycle: it still has
    /// output waiting, or what it would make has nowhere to go, or it is a
    /// sink and the pipeline is paused (#722). Its input stays where it is —
    /// in its slot, which holds its RT neighbour back in turn, or in its
    /// bridge, where the async task feeding it waits for room. A slow
    /// consumer holds the producer back all the way up, as a `Block` link
    /// does, and so does a sink holding for a pause: nothing is dropped,
    /// and nothing needs keeping for the resume. (The sources stop for the
    /// pause too, in the same cycles, so no source replaces a buffer that
    /// waits in a held sink's slot: the slots are empty when a cycle that
    /// holds begins.)
    fn blocked(&self, node: NodeId) -> bool {
        if self.sources.contains(&node) {
            return false;
        }
        if self.paused && self.sinks.contains(&node) {
            return true;
        }
        self.held.contains_key(&node) || !self.has_room(node)
    }

    /// An element's `Err`, by the rule every task follows:
    /// `PoolExhausted` sheds the buffer, `Shutdown` is a clean quit, and
    /// anything else ends the run — the first one is the one reported.
    fn failure(&mut self, node: NodeId, what: &str, error: Error) {
        match error {
            Error::PoolExhausted => {
                tracing::debug!("node {:?}: no output slot, buffer shed", node);
            }
            Error::Shutdown => {
                self.quit = true;
                self.gave_up.insert(node);
            }
            error => {
                self.gave_up.insert(node);
                tracing::error!("node {:?}: {} failed: {}", node, what, error);
                if self.failed.is_none() {
                    self.failed = Some((node, error));
                }
            }
        }
    }

    /// Whether every source on this thread has ended (true with none).
    fn sources_over(&self) -> bool {
        self.sources.iter().all(|s| self.ended.contains(s))
    }

    /// The run was asked to stop: the sources here are over.
    fn stop_sources(&mut self) {
        self.ended.extend(self.sources.iter().copied());
    }

    /// Whether the thread has to stop: an element failed, or asked to quit.
    fn over(&self) -> bool {
        self.failed.is_some() || self.quit
    }

    /// The last act of every sink on this thread (#480): `finish(reason)`,
    /// as a sink's task awaits it from every exit. Bounded, and an `Err`
    /// from it changes nothing — the run has already ended.
    ///
    /// Before it, the end as an event (#796), which is what a sink with a
    /// consumer of its own acts on: `Eos`, or `Error` with the failure. As
    /// in a task, an abort has no event, and neither has a sink that failed
    /// or asked to quit itself.
    fn goodbye(
        &mut self,
        order: &[NodeId],
        reason: &crate::pipeline::EndReason,
        limit: std::time::Duration,
    ) {
        for &node in order {
            let Some(element) = self.elements.get_mut(&node) else {
                continue;
            };
            if element.element_type() != crate::element::ElementType::Sink {
                continue;
            }
            let event = match reason {
                crate::pipeline::EndReason::Eos => Some(crate::event::Event::Eos),
                crate::pipeline::EndReason::Error(e) => Some(crate::event::Event::Error(e.clone())),
                crate::pipeline::EndReason::Aborted => None,
            };
            if let Some(event) = event
                && !self.gave_up.contains(&node)
            {
                let _ = element.handle_downstream_event(event);
            }
            let bounded =
                async { tokio::time::timeout(limit, element.finish(reason.clone())).await };
            match block_on(&mut self.fallback, bounded) {
                Ok(Ok(Ok(()))) => {}
                Ok(Ok(Err(e))) | Err(e) => {
                    tracing::warn!("node {:?}: finish failed: {}", node, e);
                }
                Ok(Err(_)) => {
                    tracing::warn!("node {:?}: finish did not return within {:?}", node, limit);
                }
            }
        }
    }

    /// Run one node on one input.
    fn run(
        &mut self,
        node: NodeId,
        input: Option<crate::buffer::Buffer>,
    ) -> Result<Option<crate::buffer::Buffer>> {
        let Some(element) = self.elements.get_mut(&node) else {
            return Ok(None);
        };
        if self.sources.contains(&node) {
            // Through the source's own entry: `process` folds the end of
            // the stream into "nothing this time", and a thread whose
            // sources are its own would never learn that it is over.
            if self.ended.contains(&node) {
                return Ok(None);
            }
            // Paused (#658): nothing, as a source in a task makes nothing.
            // Left running, it would fill the bridge in front of a sink
            // holding for the pause, and then drop what it made.
            if self.paused {
                return Ok(None);
            }
            let produced = if element.dispatches_inline() {
                element.process_source_inline()
            } else {
                block_on(&mut self.fallback, element.process_source())?
            };
            return Ok(match produced? {
                crate::element::SourceResult::Buffer(buffer) => Some(buffer),
                crate::element::SourceResult::WouldBlock => None,
                crate::element::SourceResult::Eos => {
                    self.ended.insert(node);
                    None
                }
            });
        }
        if element.dispatches_inline() {
            // A sync author trait: its inline body is the RT path (#175) —
            // no runtime, no boxed future.
            element.process_inline(input)
        } else {
            // An element with no inline body in a hybrid graph: correct,
            // not real-time.
            block_on(&mut self.fallback, element.process(input))?
        }
    }

    /// Finish the cycle: walk what is already inside the thread's graph on
    /// to its end, taking nothing new in. A transform that made several
    /// buffers from the input of this cycle hands all of them to its RT
    /// neighbour within the cycle — one at a time through the one slot —
    /// instead of one a cycle, which would hold its own input back for as
    /// many cycles as it makes buffers.
    ///
    /// These runs are outside the cycle's activation bookkeeping (status,
    /// pending counts), which only gates the first pass: a node may run more
    /// than once a cycle.
    ///
    /// Ends when a pass moves nothing: every slot is empty, or the buffers
    /// left are behind a full bridge and wait for the next cycle.
    fn settle(&mut self, order: &[NodeId]) {
        loop {
            let mut moved = false;
            for &node in order {
                self.drain(node);
                if self.blocked(node) {
                    continue;
                }
                let Some(input) = self.slots.remove(&node) else {
                    continue;
                };
                moved = true;
                self.step(node, Some(input));
            }
            if !moved {
                return;
            }
        }
    }

    /// Run a node on one input and hand on what it makes, keeping what its
    /// destination has no room for.
    fn step(&mut self, node: NodeId, input: Option<crate::buffer::Buffer>) {
        match self.run(node, input) {
            Ok(Some(buffer)) => match self.place(node, buffer) {
                // A transform may have made several buffers from this
                // input: they leave now, while there is room.
                Ok(()) => self.drain(node),
                // Never a source: `place` delivers what it can of a
                // source's buffer and counts the rest.
                Err(back) => {
                    self.held.insert(node, back);
                }
            },
            Ok(None) => {
                // Filtered/dropped — no output to propagate
            }
            Err(e) => self.failure(node, "process", e),
        }
    }

    // ---- end of stream: no cycle any more, every buffer is walked to the
    // ---- end of the thread's graph before the next is looked at.

    /// Deliver a node's output at the end of the stream to every place it
    /// goes: across each of its bridges, waiting for room, and straight
    /// through each of its RT readers.
    fn emit(&mut self, node: NodeId, buffer: crate::buffer::Buffer) {
        if self.cut_short() {
            return;
        }
        // Cloned out: feeding a reader needs `self`. The end of the stream
        // is not the real-time path.
        let bridges = self.output_bridges.get(&node).cloned().unwrap_or_default();
        let readers = self.downstream_map.get(&node).cloned().unwrap_or_default();
        // As `place` does: a reader fed here runs before this returns, and
        // a copy kept until then left it a slot it could not write.
        let mut out = HandOut::new(buffer, bridges.len() + readers.len());
        for (index, bridge) in bridges.iter().enumerate() {
            self.emit_across(node, index, bridge, out.next());
        }
        for reader in readers {
            self.feed(reader, out.next());
        }
    }

    /// Push one buffer across one of a node's bridges at the end of the
    /// stream.
    fn emit_across(
        &mut self,
        node: NodeId,
        index: usize,
        bridge: &AsyncRtBridge,
        mut buffer: crate::buffer::Buffer,
    ) {
        if self.dead.contains(&(node, index)) {
            self.lost += 1;
            return;
        }
        // The consumer is an async task that may be slow: a full bridge
        // is waited on — the stream is over, this is no longer the
        // real-time path — but not for ever. Each buffer gets the whole
        // wait, so a slow consumer loses nothing; one that is gone
        // costs it once.
        let mut deadline = std::time::Instant::now() + self.end_of_stream_drain;
        loop {
            // The buffer goes with the run: the bridge is not dead, and
            // nothing was lost that an abort does not throw away.
            if self.cut_short() {
                return;
            }
            match bridge.try_push(buffer) {
                Ok(()) => return,
                Err(back) => {
                    buffer = back;
                    let now = std::time::Instant::now();
                    if self.held_by_pause() {
                        // A sink holding for a pause pops nothing until
                        // the resume, however long that is: the wait
                        // starts again from there. Without this, a pause
                        // longer than the bound took the held sink for a
                        // dead one and dropped the thread's tail.
                        deadline = now + self.end_of_stream_drain;
                        std::thread::sleep(TICK_WAIT);
                    } else if now < deadline {
                        std::thread::sleep(std::time::Duration::from_micros(200));
                    } else {
                        self.dead.insert((node, index));
                        self.lost += 1;
                        return;
                    }
                }
            }
        }
    }

    /// Run a node on one input at the end of the stream and deliver
    /// everything it makes of it. A sink is fed only once the pipeline is
    /// not paused (#722, `may_feed_sink`).
    fn feed(&mut self, node: NodeId, input: crate::buffer::Buffer) {
        if self.cut_short() || (self.sinks.contains(&node) && !self.may_feed_sink()) {
            return;
        }
        match self.run(node, Some(input)) {
            Ok(Some(buffer)) => self.emit(node, buffer),
            Ok(None) => {}
            Err(e) => self.failure(node, "process", e),
        }
        self.emit_pending(node);
    }

    /// Deliver what a node's transform still has queued.
    fn emit_pending(&mut self, node: NodeId) {
        while let Some(buffer) = self.elements.get_mut(&node).and_then(|e| e.take_pending()) {
            self.emit(node, buffer);
        }
    }

    /// The end of the stream: everything in flight is delivered, then every
    /// element is flushed, upstream first, and what it gives up is delivered
    /// too — unless an abort (`cut_short`), or a stop while a sink holds for
    /// a pause (`may_feed_sink`), has the rest of it abandoned.
    fn finish(&mut self, order: &[NodeId]) {
        // What is in flight, the node nearest the end first: what it holds
        // is older than anything upstream of it will send through it.
        for &node in order.iter().rev() {
            if self.cut_short() {
                break;
            }
            if let Some(buffer) = self.held.remove(&node) {
                self.emit(node, buffer);
            }
            self.emit_pending(node);
            if let Some(input) = self.slots.remove(&node) {
                self.feed(node, input);
            }
        }
        // Then what the elements were keeping for the end. Upstream first:
        // a node is flushed after it has seen everything upstream gave up.
        for &node in order {
            if self.cut_short() {
                break;
            }
            let Some(element) = self.elements.get_mut(&node) else {
                continue;
            };
            let flushed = match block_on(&mut self.fallback, element.flush()) {
                Ok(Ok(output)) => output,
                Ok(Err(e)) | Err(e) => {
                    self.failure(node, "flush", e);
                    continue;
                }
            };
            for buffer in flushed {
                self.emit(node, buffer);
            }
            self.emit_pending(node);
        }
        if self.lost > 0 {
            tracing::warn!(
                "{} buffer(s) still in flight at the end of the stream were dropped: \
                 an output bridge stayed full for {:?}",
                self.lost,
                self.end_of_stream_drain
            );
        }
    }
}

/// One buffer handed to a number of places: a clone to each but the last,
/// which is given the buffer itself. So a lone consumer holds its slot
/// alone and may write it (#541), and no clone is made for it.
struct HandOut {
    buffer: Option<crate::buffer::Buffer>,
    left: usize,
}

impl HandOut {
    fn new(buffer: crate::buffer::Buffer, places: usize) -> Self {
        Self {
            buffer: Some(buffer),
            left: places,
        }
    }

    /// The buffer for the next place.
    fn next(&mut self) -> crate::buffer::Buffer {
        self.left = self
            .left
            .checked_sub(1)
            .expect("no more places than were counted");
        if self.left == 0 {
            self.buffer.take().expect("one buffer per hand-out")
        } else {
            self.buffer
                .as_ref()
                .expect("one buffer per hand-out")
                .clone()
        }
    }
}

/// The bridges at one side of each RT node: into it from async producers,
/// or out of it to async consumers. A node may have several (#530).
pub type Bridges = HashMap<NodeId, Vec<Arc<AsyncRtBridge>>>;

/// The next buffer from a node's input bridges, taken in turn so that one
/// busy producer does not starve the others; `turn` is where to look first.
fn pop_in_turn(bridges: &[Arc<AsyncRtBridge>], turn: &mut usize) -> Option<crate::buffer::Buffer> {
    for step in 0..bridges.len() {
        let index = (*turn + step) % bridges.len();
        if let Some(buffer) = bridges[index].try_pop() {
            *turn = (index + 1) % bridges.len();
            return Some(buffer);
        }
    }
    None
}

/// Spawn a data thread for RT processing.
///
/// The data thread runs a tight loop processing nodes in dependency order,
/// calling a sync author trait's inline body and falling back to
/// `block_on()` for an async element in hybrid mode.
pub fn spawn_data_thread(
    name: String,
    config: RtConfig,
    processing_order: Vec<NodeId>,
    activations: HashMap<NodeId, Arc<ActivationRecord>>,
    elements: HashMap<NodeId, Box<DynAsyncElement<'static>>>,
    input_bridges: Bridges,
    output_bridges: Bridges,
    downstream_map: HashMap<NodeId, Vec<NodeId>>,
    driver_trigger: Arc<EventFd>,
    mut report: RtReport,
) -> Result<DataThreadHandle> {
    let stop_signal = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_signal_clone = stop_signal.clone();
    // The sources on this thread, named once: the thread ends its stream
    // by this set, and the handle tells `wait()` how to wait by it.
    let sources: std::collections::HashSet<NodeId> = elements
        .iter()
        .filter(|(_, e)| e.element_type() == crate::element::ElementType::Source)
        .map(|(&id, _)| id)
        .collect();
    // And the sinks, which hold for a pause (#722).
    let sinks: std::collections::HashSet<NodeId> = elements
        .iter()
        .filter(|(_, e)| e.element_type() == crate::element::ElementType::Sink)
        .map(|(&id, _)| id)
        .collect();
    let has_sources = !sources.is_empty();
    let feeds_tasks = !output_bridges.is_empty();
    let ends_on_its_own = !input_bridges.is_empty() || has_sources;

    let (alive, exited) = tokio::sync::watch::channel(());

    let thread_name = name.clone();
    let handle = std::thread::Builder::new()
        .name(name.clone())
        .spawn(move || {
            // Dropped when this closure is left, by any road.
            let _alive = alive;
            // Set RT priority if configured
            #[cfg(target_os = "linux")]
            if let Some(priority) = config.rt_priority
                && let Err(e) = set_rt_priority(priority)
            {
                tracing::warn!("failed to set RT priority: {}", e);
            }

            tracing::info!("data thread '{}' started", name);

            // Where each node's next input is looked for first, among its
            // bridges: sized now, so the cycle never inserts.
            let mut input_turns: HashMap<NodeId, usize> =
                input_bridges.keys().map(|&node| (node, 0)).collect();

            // The pause gate as it stands now; the receiver itself goes into
            // `nodes`, which looks at it once a cycle.
            let paused = *report.paused.borrow_and_update();
            let mut nodes = RtNodes {
                // Sized once: the cycle must not grow a map.
                slots: HashMap::with_capacity(elements.len()),
                held: HashMap::with_capacity(elements.len()),
                sources,
                sinks,
                dead: std::collections::HashSet::new(),
                end_of_stream_drain: config.end_of_stream_drain,
                lost: 0,
                source_drops: 0,
                fallback: None,
                failed: None,
                quit: false,
                gave_up: std::collections::HashSet::new(),
                // Sized now: the insert at a source's end is on the RT path.
                ended: std::collections::HashSet::with_capacity(elements.len()),
                // Set just below, so that a run paused already is told.
                paused: false,
                gate: report.paused,
                gate_open: true,
                told_to_stop: stop_signal_clone.clone(),
                cut: report.cut.clone(),
                abandoned: false,
                elements,
                output_bridges,
                downstream_map,
            };
            nodes.set_paused(paused);

            // Which elements have the inline path (logged once at startup)
            for &node_id in &processing_order {
                if let Some(element) = nodes.elements.get(&node_id) {
                    if element.dispatches_inline() {
                        tracing::debug!(
                            "node {:?} '{}': using sync RT path",
                            node_id,
                            element.name()
                        );
                    } else {
                        tracing::warn!(
                            "node {:?} '{}': no sync path, will use block_on fallback",
                            node_id,
                            element.name()
                        );
                    }
                }
            }

            // Whether the stream ran to its end on this thread.
            let mut ended = false;

            // Main processing loop
            while !stop_signal_clone.load(std::sync::atomic::Ordering::Acquire) && !nodes.over() {
                // Wait for the driver's tick (the start of a cycle), asleep;
                // no tick within `TICK_WAIT` goes round to the stop flag.
                match driver_trigger.wait_timeout(TICK_WAIT) {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(e) => {
                        tracing::error!("driver trigger error: {}", e);
                        return Err(e);
                    }
                }

                // The stream is over for this thread when everything that
                // feeds it is: every input bridge at its end and empty, and
                // every source of its own ended — by itself, or because the
                // run was asked to stop. A thread fed by neither runs until
                // it is told to stop.
                if report.stop.load(std::sync::atomic::Ordering::Acquire) {
                    // `abort()` raises the cut, then the stop, and only then
                    // tells this thread to stop — a tick can land in between
                    // (#514). Read after the stop, the cut is up if the stop
                    // was an abort's: then this thread delivers nothing more
                    // and flushes nothing, and the sinks here hear the
                    // outcome the run recorded, not `Eos`.
                    if report.cut.load(std::sync::atomic::Ordering::Acquire) {
                        break;
                    }
                    nodes.stop_sources();
                }
                // The pause gate (#658), read only when it changed; the sinks
                // here are told of a transition before anything runs (#722).
                nodes.read_gate();
                let fed = !input_bridges.is_empty() || !nodes.sources.is_empty();
                let all_inputs_done = fed
                    && input_bridges.values().flatten().all(|b| b.is_done())
                    && nodes.sources_over();
                if all_inputs_done {
                    tracing::info!(
                        "data thread '{}': its inputs are over, ending its outputs",
                        name
                    );
                    nodes.finish(&processing_order);
                    // Unless it was abandoned (`cut_short`,
                    // `may_feed_sink`): then the sinks hear the run's
                    // outcome, not `Eos`. Asked once more: an abort inside
                    // the last flush has no step after it to be seen at.
                    ended = !nodes.cut_short();
                    break;
                }

                // Reset pending counts for all nodes
                for activation in activations.values() {
                    activation.reset_pending();
                }

                // Process nodes in dependency order
                for &node_id in &processing_order {
                    // Wait until this node's dependencies are satisfied
                    if let Some(activation) = activations.get(&node_id) {
                        // Spin-wait for dependencies (bounded by graph depth)
                        while !activation.is_ready() {
                            std::hint::spin_loop();
                        }
                        activation.set_status(NodeStatus::Processing);
                    }

                    // What this node made earlier goes first; while any of
                    // it is still here, or its destination is full, it takes
                    // no input (see `RtNodes`).
                    nodes.drain(node_id);
                    if !nodes.blocked(node_id) {
                        // Input: an RT neighbour's buffer, else the bridge.
                        let input = match nodes.slots.remove(&node_id) {
                            Some(buffer) => Some(buffer),
                            None => input_bridges.get(&node_id).and_then(|bridges| {
                                let turn = input_turns.get_mut(&node_id)?;
                                pop_in_turn(bridges, turn)
                            }),
                        };
                        nodes.step(node_id, input);
                        if nodes.over() {
                            break;
                        }
                    }

                    // Mark this node as having data
                    if let Some(activation) = activations.get(&node_id) {
                        activation.set_status(NodeStatus::HaveData);
                    }

                    // Signal downstream RT nodes by decrementing their pending counts
                    if let Some(downstreams) = nodes.downstream_map.get(&node_id) {
                        for downstream_id in downstreams {
                            if let Some(downstream_activation) = activations.get(downstream_id)
                                && downstream_activation.decrement_pending()
                            {
                                // Node is now ready — signal it
                                if let Err(e) = downstream_activation.signal() {
                                    tracing::error!(
                                        "failed to signal node {:?}: {}",
                                        downstream_id,
                                        e
                                    );
                                }
                            }
                        }
                    }
                }

                nodes.settle(&processing_order);
            }

            // How it ended, told to both sides: the run (an element's error
            // ends it, as it would from a task), the readers of the output
            // bridges (a failure, not a clean end), and the sinks here.
            let reason = match nodes.failed.take() {
                Some((node, error)) => {
                    let element = match report.names.get(&node) {
                        Some(name) => name.clone(),
                        None => nodes
                            .elements
                            .get(&node)
                            .map(|e| e.name().to_string())
                            .unwrap_or_else(|| format!("{node:?}")),
                    };
                    (report.fail)(&element, &error);
                    let error = crate::pipeline::StreamError::new(element, error.to_string());
                    for bridge in nodes.output_bridges.values().flatten() {
                        bridge.signal_error(error.clone());
                    }
                    crate::pipeline::EndReason::Error(error)
                }
                None => {
                    // Under a cut the readers are cancelled, not told of an
                    // end: one still inside its element would take it for
                    // the whole stream, and a muxer there would complete a
                    // file that is not (#795). The thread stops only after
                    // the cut is up, so it is seen here.
                    if !report.cut.load(std::sync::atomic::Ordering::Acquire) {
                        for bridge in nodes.output_bridges.values().flatten() {
                            bridge.signal_eos();
                        }
                    }
                    // An element that asked to quit winds the run down, as
                    // it does from a task (#191): the sources in tasks that
                    // feed this thread stop, instead of filling a bridge
                    // it only discards from now on, and a paused run is
                    // resumed. The flag is raised here too, for a report
                    // whose `wind_down` does nothing.
                    if nodes.quit {
                        report
                            .stop
                            .store(true, std::sync::atomic::Ordering::Release);
                        (report.wind_down)();
                    }
                    if ended || nodes.quit {
                        crate::pipeline::EndReason::Eos
                    } else {
                        // Stopped from outside: the run knows why. An
                        // abort and a failure are recorded before the
                        // thread is told to stop, so a run with nothing
                        // recorded yet is one whose tasks all ended
                        // cleanly — its outcome is only declared once
                        // this thread has been joined.
                        (report.outcome)().unwrap_or(crate::pipeline::EndReason::Eos)
                    }
                }
            };
            // A sink told `Pause` hears `Resume` before its goodbye, however
            // the thread came to end — the end of the stream ends a hold, and
            // a stop or an abort resumes the run — as a sink's task tells its
            // element (#722).
            nodes.set_paused(false);
            nodes.goodbye(&processing_order, &reason, report.finish_timeout);

            // A thread that stopped before its inputs were over leaves
            // producers behind it, and one waiting for room in a bridge
            // nobody reads waits for good. What they still send is
            // discarded until they are done or the run stops this thread.
            if !ended {
                while !stop_signal_clone.load(std::sync::atomic::Ordering::Acquire)
                    && !input_bridges.values().flatten().all(|b| b.is_done())
                {
                    for bridge in input_bridges.values().flatten() {
                        while bridge.try_pop().is_some() {}
                    }
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
            }

            tracing::info!("data thread '{}' stopped", name);
            Ok(())
        })
        .map_err(Error::Io)?;

    Ok(DataThreadHandle {
        handle: Some(handle),
        name: thread_name,
        stop_signal,
        ends_on_its_own,
        has_sources,
        feeds_tasks,
        exited,
    })
}

/// Set real-time thread priority (Linux-specific).
#[cfg(target_os = "linux")]
fn set_rt_priority(priority: i32) -> Result<()> {
    // SCHED_FIFO = 1
    const SCHED_FIFO: libc::c_int = 1;

    let param = libc::sched_param {
        sched_priority: priority,
    };

    // Set scheduler for current thread (tid = 0)
    let result = unsafe { libc::sched_setscheduler(0, SCHED_FIFO, &param) };

    if result == -1 {
        let err = std::io::Error::last_os_error();
        return Err(Error::Io(std::io::Error::other(format!(
            "sched_setscheduler failed: {} (hint: requires CAP_SYS_NICE or root)",
            err
        ))));
    }

    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn set_rt_priority(_priority: i32) -> Result<()> {
    // Not supported on non-Linux platforms
    Ok(())
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scheduling_mode_default() {
        assert_eq!(SchedulingMode::default(), SchedulingMode::Async);
    }

    #[test]
    fn test_rt_config_defaults() {
        let config = RtConfig::default();
        assert_eq!(config.mode, SchedulingMode::Async);
        assert_eq!(config.quantum, 256);
        assert_eq!(config.rt_priority, None);
        assert_eq!(config.data_threads, 1);
    }

    #[test]
    fn test_rt_config_presets() {
        let async_config = RtConfig::async_only();
        assert_eq!(async_config.mode, SchedulingMode::Async);
        assert_eq!(async_config.data_threads, 0);

        let hybrid_config = RtConfig::hybrid();
        assert_eq!(hybrid_config.mode, SchedulingMode::Hybrid);

        let audio_config = RtConfig::low_latency_audio();
        assert_eq!(audio_config.mode, SchedulingMode::Hybrid);
        assert_eq!(audio_config.quantum, 64);
        assert_eq!(audio_config.rt_priority, Some(50));
    }

    #[test]
    fn test_node_status_conversion() {
        assert_eq!(NodeStatus::from(0), NodeStatus::Idle);
        assert_eq!(NodeStatus::from(1), NodeStatus::NeedData);
        assert_eq!(NodeStatus::from(2), NodeStatus::HaveData);
        assert_eq!(NodeStatus::from(3), NodeStatus::Processing);
        assert_eq!(NodeStatus::from(255), NodeStatus::Idle); // Unknown defaults to Idle
    }

    #[test]
    fn test_activation_record() {
        let activation = ActivationRecord::new().unwrap();

        // Initially no dependencies
        assert!(activation.is_ready());

        // Set 2 dependencies
        activation.set_required(2);
        activation.reset_pending();
        assert!(!activation.is_ready());

        // Decrement once
        assert!(!activation.decrement_pending());
        assert!(!activation.is_ready());

        // Decrement again - now ready
        assert!(activation.decrement_pending());
        assert!(activation.is_ready());
    }

    #[test]
    fn test_graph_partition() {
        let partition = GraphPartition::new();
        assert!(!partition.has_rt_nodes());
        assert!(!partition.has_boundaries());
    }

    #[test]
    fn test_boundary_direction() {
        use daggy::NodeIndex;
        let edge = BoundaryEdge {
            source: NodeId(NodeIndex::new(0)),
            source_pad: "src".into(),
            sink: NodeId(NodeIndex::new(1)),
            sink_pad: "sink".into(),
            direction: BoundaryDirection::AsyncToRt,
        };
        assert_eq!(edge.direction, BoundaryDirection::AsyncToRt);
    }

    #[test]
    fn test_rt_scheduler_creation() {
        let scheduler = RtScheduler::new(RtConfig::hybrid());
        assert_eq!(scheduler.config().mode, SchedulingMode::Hybrid);
        assert!(scheduler.processing_order().is_empty());
        assert!(scheduler.driver().is_none());
    }
}
