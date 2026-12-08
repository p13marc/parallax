//! Unified pipeline executor with automatic execution strategy.
//!
//! A single executor that handles all execution modes:
//! - **Auto** (default): Automatically determines optimal strategy per element
//! - Async: All elements run as Tokio tasks
//! - Hybrid: Mix of async tasks and RT threads
//!
//! # Automatic Mode
//!
//! In automatic mode (default), the executor analyzes each element's
//! [`ExecutionHints`] to determine the best execution strategy:
//!
//! - **Low-latency elements** (audio processing) → RT threads
//! - **I/O-bound elements** (network, file) → Async tasks
//! - **CPU-bound elements** → Dedicated threads or RT threads
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::pipeline::{Pipeline, Executor};
//!
//! let mut pipeline = Pipeline::parse("filesrc ! h264dec ! display")?;
//!
//! // Automatic mode (default) - the executor will:
//! // - Run filesrc as async (I/O-bound)
//! // - Run h264dec based on its hints
//! // - Run display as async or RT based on latency needs
//! pipeline.run().await?;
//! ```

use crate::buffer::Buffer;
use crate::clock::{Clock, ClockTime};
use crate::element::{
    AsyncElementDyn, DemuxResult, DynAsyncElement, ElementType, ExecutionHints, LatencyHint,
    Output, ProcessingHint, SourceResult,
};
use crate::error::{Error, Result};
use crate::event::{
    Event, EventResult, FlushStopEvent, SeekEvent, SeekType, SegmentEvent, SegmentFormat,
    StreamStartEvent,
};
use crate::memory::{OutputBudget, defaults};
use crate::pipeline::bus::{Bus, BusHandle};
use crate::pipeline::flow::{LinkFlowMonitor, WaterMarks};
use crate::pipeline::probe::{ProbeRegistry, ProbeReturn};
use crate::pipeline::rt_bridge::AsyncRtBridge;
use crate::pipeline::rt_scheduler::{
    BoundaryDirection, GraphPartition, RtConfig, RtScheduler, SchedulingMode,
};
use crate::pipeline::seek_ledger::{Did, SeekLedger, SeekMarker};
use crate::pipeline::tracer::TracerRegistry;
use crate::pipeline::{
    DriverConfig, EndReason, EventReceiver, EventSender, LinkPolicy, NodeId, Pipeline,
    PipelineEvent, PipelineState, StreamError, TimerDriver,
};
use futures::FutureExt;
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::sync::mpsc::error::{TryRecvError, TrySendError};
use tokio::sync::mpsc::{Receiver as MsgReceiver, Sender as MsgSender, channel as message_channel};

use tokio::sync::watch;
use tokio::task::JoinHandle;

// ============================================================================
// Configuration
// ============================================================================

/// Unified executor configuration.
#[derive(Debug, Clone)]
pub struct ExecutorConfig {
    /// Scheduling mode (Auto, Async, Hybrid, RealTime).
    /// Auto (default) analyzes element hints to determine the best strategy.
    pub scheduling: SchedulingMode,

    /// Channel buffer size between elements.
    pub channel_capacity: usize,

    /// RT scheduling configuration (for Hybrid/RealTime modes).
    pub rt: RtConfig,

    /// Driver configuration (for timed execution).
    pub driver: Option<DriverConfig>,

    /// Enable automatic strategy detection from element hints.
    /// When true (default), the executor analyzes ExecutionHints to determine
    /// optimal scheduling per element.
    pub auto_strategy: bool,

    /// Fail the pipeline after this many buffers shed back-to-back.
    ///
    /// An element whose output arena is exhausted sheds the buffer and carries
    /// on (see [`Error::PoolExhausted`]), which is what a live capture wants:
    /// a dropped frame beats a dead pipeline. `None`, the default, means it
    /// never gives up.
    ///
    /// Set it for work where silent degradation is the worse outcome — a batch
    /// transcode producing a file with gaps in it should stop and say so rather
    /// than finish and look successful.
    pub shed_fatal_after: Option<u64>,

    /// How long a sink's terminal [`finish`](crate::element::AsyncSink::finish)
    /// may take before the executor stops waiting (#221). Default: 2 s.
    ///
    /// The hook exists so a sink can commit — finalize a container, publish an
    /// end-of-stream sample, close a socket — after its last buffer. That work
    /// is I/O, and I/O wedges: a bounded wait is what keeps one unreachable
    /// peer from hanging the whole teardown. On expiry the executor posts a
    /// bus warning naming the element and carries on; the run's outcome is
    /// already decided by then and does not change.
    pub finish_timeout: Duration,
}

impl Default for ExecutorConfig {
    fn default() -> Self {
        Self {
            scheduling: SchedulingMode::Async,
            channel_capacity: 16,
            rt: RtConfig::default(),
            driver: None,
            auto_strategy: true, // Enable automatic by default
            shed_fatal_after: None,
            finish_timeout: Duration::from_secs(2),
        }
    }
}

impl ExecutorConfig {
    /// Create config for automatic strategy detection (default).
    ///
    /// The executor will analyze each element's `ExecutionHints` to determine:
    /// - Which elements should run in RT threads (low-latency)
    /// - Which elements are I/O-bound (async tasks)
    pub fn auto() -> Self {
        Self::default()
    }

    /// Create config for pure async execution (no automatic detection).
    pub fn async_only() -> Self {
        Self {
            auto_strategy: false,
            ..Default::default()
        }
    }

    /// Create config for hybrid async + RT execution.
    pub fn hybrid() -> Self {
        Self {
            scheduling: SchedulingMode::Hybrid,
            rt: RtConfig::hybrid(),
            auto_strategy: false,
            ..Default::default()
        }
    }

    /// Create config for low-latency audio.
    pub fn low_latency_audio() -> Self {
        Self {
            scheduling: SchedulingMode::Hybrid,
            rt: RtConfig::low_latency_audio(),
            driver: Some(DriverConfig::low_latency_audio()),
            auto_strategy: false,
            ..Default::default()
        }
    }

    /// Live video: fully async, shallow links, never gives up (#237).
    ///
    /// The preset a camera-to-network pipeline wants, and the one every such
    /// application has been hand-rolling. Three choices, each for a reason:
    ///
    /// - **Async, not hybrid.** A live graph is I/O at both ends — a capture
    ///   device and a socket — and nothing in it is RT-safe, so `Hybrid` would
    ///   log a warning and fall back to exactly this.
    /// - **`channel_capacity = 4`.** The link channel *is* the queue, so its
    ///   depth is the pipeline's latency floor. Four frames is enough to
    ///   absorb a scheduling hiccup and short enough that a stalled consumer
    ///   shows up as backpressure in a few dozen milliseconds rather than a
    ///   second. It also keeps the executor-sized output arenas small.
    /// - **`shed_fatal_after` stays `None`.** A dropped frame beats a dead
    ///   live pipeline; batch work is the case that wants the opposite.
    ///
    /// Not for file transcoding, where a deeper queue is free throughput and a
    /// silently degraded output is the worse failure.
    pub fn live_video() -> Self {
        Self {
            scheduling: SchedulingMode::Async,
            channel_capacity: 4,
            ..Default::default()
        }
    }

    /// Create config for video processing.
    pub fn video(fps: u32) -> Self {
        Self {
            scheduling: SchedulingMode::Hybrid,
            rt: RtConfig::hybrid(),
            driver: Some(DriverConfig::video(fps)),
            auto_strategy: false,
            ..Default::default()
        }
    }

    /// Set scheduling mode.
    pub fn with_scheduling(mut self, mode: SchedulingMode) -> Self {
        self.scheduling = mode;
        self
    }

    /// Set channel capacity.
    pub fn with_channel_capacity(mut self, capacity: usize) -> Self {
        self.channel_capacity = capacity;
        self
    }

    /// Fail the pipeline after `limit` buffers shed back-to-back.
    ///
    /// See [`shed_fatal_after`](Self::shed_fatal_after). The default is to shed
    /// indefinitely, which is right for live media and wrong for batch work.
    pub fn with_shed_fatal_after(mut self, limit: u64) -> Self {
        self.shed_fatal_after = Some(limit);
        self
    }

    /// Bound a sink's terminal goodbye (#221).
    ///
    /// See [`finish_timeout`](Self::finish_timeout).
    pub fn with_finish_timeout(mut self, timeout: Duration) -> Self {
        self.finish_timeout = timeout;
        self
    }

    /// Set RT priority (requires CAP_SYS_NICE).
    pub fn with_rt_priority(mut self, priority: i32) -> Self {
        self.rt.rt_priority = Some(priority);
        self
    }

    /// Set quantum (samples per cycle).
    pub fn with_quantum(mut self, quantum: u32) -> Self {
        self.rt.quantum = quantum;
        self
    }

    /// Set driver configuration.
    pub fn with_driver(mut self, driver: DriverConfig) -> Self {
        self.driver = Some(driver);
        self
    }

    /// Disable automatic strategy detection.
    pub fn without_auto_strategy(mut self) -> Self {
        self.auto_strategy = false;
        self
    }
}

// ============================================================================
// Execution Strategy (per-element)
// ============================================================================

/// Execution strategy for a single element, determined by analyzing hints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ElementStrategy {
    /// Run in Tokio async runtime.
    Async,
    /// Run in dedicated RT thread.
    RealTime,
}

/// Analyzed execution plan for the entire pipeline.
#[derive(Debug)]
pub struct ExecutionPlan {
    /// Strategy per node.
    pub strategies: HashMap<NodeId, ElementStrategy>,
    /// Nodes that need RT scheduling.
    pub rt_nodes: HashSet<NodeId>,
    /// Nodes that can run async.
    pub async_nodes: HashSet<NodeId>,
    /// Whether any RT scheduling is needed.
    pub needs_rt: bool,
}

impl ExecutionPlan {
    /// Create an empty plan (all async).
    pub fn all_async() -> Self {
        Self {
            strategies: HashMap::new(),
            rt_nodes: HashSet::new(),
            async_nodes: HashSet::new(),
            needs_rt: false,
        }
    }
}

/// Analyze a pipeline and determine the optimal execution strategy for each element.
fn analyze_pipeline(pipeline: &Pipeline) -> ExecutionPlan {
    let mut plan = ExecutionPlan::all_async();

    for node_id in pipeline.node_ids() {
        if let Some(node) = pipeline.get_node(node_id) {
            // Get hints from node (which delegates to element if present)
            let hints = node.execution_hints();
            let strategy = determine_element_strategy(&hints);

            match strategy {
                ElementStrategy::RealTime => {
                    plan.rt_nodes.insert(node_id);
                    plan.needs_rt = true;
                }
                ElementStrategy::Async => {
                    plan.async_nodes.insert(node_id);
                }
            }

            plan.strategies.insert(node_id, strategy);
        }
    }

    tracing::debug!(
        "Execution plan: {} async, {} RT",
        plan.async_nodes.len(),
        plan.rt_nodes.len(),
    );

    plan
}

/// Determine the execution strategy for a single element based on its hints.
///
/// Elements declare facts about their capabilities (rt_safe, processing type,
/// latency, etc.) and the executor derives the optimal strategy.
///
/// Priority order: RT (rt_safe + low latency) > I/O-bound > default async.
fn determine_element_strategy(hints: &ExecutionHints) -> ElementStrategy {
    // Rule 1: RT-safe + low latency → RT thread
    if hints.rt_safe && matches!(hints.latency, LatencyHint::UltraLow | LatencyHint::Low) {
        return ElementStrategy::RealTime;
    }

    // Rule 2: I/O-bound → async
    if hints.processing == ProcessingHint::IoBound {
        return ElementStrategy::Async;
    }

    // Default: async is safest
    ElementStrategy::Async
}

// ============================================================================
// Terminal outcome
// ============================================================================

/// Cooperative wind-down, shared by everything that can end the run (#191).
///
/// Raising the flag alone is not enough: a *paused* pipeline holds its
/// producer and sink loops on the pause gate and its pacers against a frozen
/// clock, so none of them would ever observe the flag. `begin()` therefore
/// also resumes — the hooks are installed by `start()` once the pause
/// plumbing exists.
struct Shutdown {
    /// Checked by producer loops between `produce()` calls. Kept as its own
    /// `Arc` so the existing task plumbing that carries a bare
    /// `Arc<AtomicBool>` keeps working unchanged.
    stop: Arc<AtomicBool>,
    /// Raised by `abort()` before it cancels a task (#400). Cancellation
    /// lands only when a task next waits, and a sink with buffers queued
    /// in front of it never waits until they are gone — so a sink checks
    /// this before each one and parks, to be cancelled where it stands.
    cut: AtomicBool,
    unpause: std::sync::OnceLock<UnpauseHooks>,
}

struct UnpauseHooks {
    pause_tx: watch::Sender<bool>,
    pausable: Option<Arc<crate::clock::PausableClock>>,
    sync: Option<Arc<crate::pipeline::SyncBase>>,
}

impl Shutdown {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            stop: Arc::new(AtomicBool::new(false)),
            cut: AtomicBool::new(false),
            unpause: std::sync::OnceLock::new(),
        })
    }

    /// Whether `abort()` has cut this run.
    fn is_cut(&self) -> bool {
        self.cut.load(Ordering::Acquire)
    }

    /// Under a cut, wait to be cancelled where this stands: no buffer more,
    /// no goodbye. Every sink receive path calls it before a buffer.
    async fn hold_if_cut(&self) {
        if self.is_cut() {
            std::future::pending::<()>().await;
        }
    }

    fn install_unpause(
        &self,
        pause_tx: watch::Sender<bool>,
        pausable: Option<Arc<crate::clock::PausableClock>>,
        sync: Option<Arc<crate::pipeline::SyncBase>>,
    ) {
        let _ = self.unpause.set(UnpauseHooks {
            pause_tx,
            pausable,
            sync,
        });
    }

    /// Ask the whole pipeline to wind down: raise the cooperative stop flag
    /// and, if the pipeline is paused, resume it so the gated loops and
    /// frozen-clock pacers can actually reach their stop checks.
    fn begin(&self) {
        self.stop.store(true, Ordering::Release);
        let Some(hooks) = self.unpause.get() else {
            return;
        };
        if *hooks.pause_tx.borrow() {
            // Clock first, mirroring PipelineHandle::resume — a woken sink
            // paces against running time immediately.
            if let Some(clock) = &hooks.pausable {
                clock.resume();
            }
            if let Some(sync) = &hooks.sync {
                sync.set_paused(false);
            }
            hooks.pause_tx.send_replace(false);
        }
        // Same reasoning as the un-pause, one step further: a sink paced
        // against a device clock stalls forever if that device stops, and on
        // the way down it always does. Detaching lets every paced branch
        // drain its tail instead of deadlocking the teardown against a
        // producer blocked on its full link (`PausableClock::detach`).
        if let Some(clock) = &hooks.pausable {
            clock.detach();
        }
    }
}

/// How the run ended, decided once and remembered.
///
/// The outcome used to be reachable only through [`PipelineHandle::wait`], which
/// consumes the handle — so the caller who keeps the handle to control the
/// pipeline could never learn why it stopped. The event channel could not fill
/// the gap either: it is a `broadcast`, so a terminal event sent before you
/// subscribed is gone.
///
/// Hence [`watch`]: it *retains* its value, so an observer that arrives after
/// the pipeline is long finished still sees the answer.
///
/// Two rules hold everything together:
///
/// - **Sticky.** The first writer wins, so an error can never be papered over by
///   a sibling's later clean EOS. [`watch::Sender::send_if_modified`] runs the
///   closure under the write lock, which makes that an atomic compare-and-set,
///   and its `bool` result is the "did I win" signal that gates the bus post.
/// - **Counted.** `live` is one per spawned task plus a seed, and the *last*
///   task out declares EOS. Without the seed, a source that finishes before its
///   siblings are even spawned would declare EOS for the whole graph.
struct TerminalOutcome {
    tx: watch::Sender<Option<EndReason>>,
    live: AtomicUsize,
    bus: BusHandle,
    /// Raised when an `Error` outcome wins (#191): one dead element must
    /// wind the whole run down, not leave the siblings playing the rest of
    /// the file into `wait()`.
    shutdown: Arc<Shutdown>,
}

impl TerminalOutcome {
    fn new(bus: BusHandle, shutdown: Arc<Shutdown>) -> Arc<Self> {
        let (tx, _) = watch::channel(None);
        Arc::new(Self {
            tx,
            live: AtomicUsize::new(0),
            bus,
            shutdown,
        })
    }

    /// Record the outcome if nothing has been recorded yet.
    ///
    /// Returns whether this call is the one that decided it.
    fn record(&self, reason: EndReason) -> bool {
        let is_error = matches!(reason, EndReason::Error(_));
        let won = self.tx.send_if_modified(|slot| {
            if slot.is_some() {
                return false;
            }
            *slot = Some(reason);
            true
        });
        // #191: a fatal error ends the run for everyone. First-writer-wins
        // above keeps the recorded reason `Error` even though the wind-down
        // ends the other tasks EOS-like.
        if won && is_error {
            self.shutdown.begin();
        }
        won
    }

    /// The pipeline failed. Reports it on the bus, attributed to the element.
    fn fail_with(&self, err: StreamError) {
        // The bus message is gated on winning, so a run posts exactly one
        // terminal message: a graph that loses three elements to the same cause
        // is one failure, not three, and `Bus::wait_for_eos_or_error` would
        // report whichever raced to the front anyway.
        if self.record(EndReason::Error(err.clone())) {
            match err.node() {
                Some(node) => self.bus.for_element(node).post_error(err.message(), None),
                None => self.bus.post_error(err.message(), None),
            }
        }
    }

    fn fail(&self, node: &str, err: &Error) {
        self.fail_with(StreamError::new(node, err.to_string()));
    }

    /// Every task is done and none of them failed.
    fn finish(&self) {
        if self.record(EndReason::Eos) {
            self.bus.post_eos();
        }
    }

    /// The pipeline was torn down. Deliberately silent on the bus: there is no
    /// `MessageKind::Aborted`, and an `Eos` here would claim the stream ran out
    /// when the caller cut it off.
    fn abort(&self) {
        self.record(EndReason::Aborted);
    }

    fn peek(&self) -> Option<EndReason> {
        self.tx.borrow().clone()
    }
}

/// One task's share of the live count, released on drop.
///
/// Drop, and not an explicit call at the end of each task, because the error
/// arms `return Err` early and an aborted task never reaches any arm at all.
/// Drop is the only exit every path goes through.
struct TaskGuard {
    outcome: Arc<TerminalOutcome>,
    node: Arc<str>,
}

impl TaskGuard {
    /// Claim a share. Called on the spawning thread, *before* `tokio::spawn`:
    /// spawn returns before the future is first polled, so a guard built inside
    /// the task body would leave the count at the seed and let `start()` declare
    /// EOS before a single element had run.
    fn new(outcome: &Arc<TerminalOutcome>, node: &str) -> Self {
        outcome.live.fetch_add(1, Ordering::Relaxed);
        Self {
            outcome: outcome.clone(),
            node: node.into(),
        }
    }

    fn fail(&self, err: &Error) {
        self.outcome.fail(&self.node, err);
    }

    /// A read-only handle to the run's wind-down switch, for task bodies
    /// that honor [`Error::Shutdown`] (#191). Taken before `reporting`
    /// consumes the guard.
    fn wind_down(&self) -> Arc<Shutdown> {
        self.outcome.shutdown.clone()
    }
}

impl Drop for TaskGuard {
    fn drop(&mut self) {
        // A panic that escaped `guard()` — from a probe, a tracer, or the
        // plumbing between element calls — unwinds past every error arm, so
        // without this the task would silently count as a clean finish while
        // `wait()` reported `Error::Panic`. Two observers, two answers.
        //
        // False positives are structurally excluded: unwinding has already
        // stopped by the time `guard()`'s `catch_unwind` returns, and task
        // cancellation is not a panic.
        if std::thread::panicking() {
            self.outcome.fail_with(StreamError::new(
                &*self.node,
                "task panicked outside the element call",
            ));
        }

        if self.outcome.live.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.outcome.finish();
        }
    }
}

/// Run a task body, recording its failure before the guard releases the count.
///
/// Wrapping the whole body rather than editing each error arm is deliberate:
/// the arms disagree about what they report — the `shed_fatal_after` paths
/// (transform and sink) return `Err` without telling anyone at all — and a new
/// arm added later would
/// have to remember. Here the ordering that makes "error beats EOS" work
/// (record, *then* release the count) is a property of the code shape.
async fn reporting(share: TaskGuard, body: impl Future<Output = Result<()>>) -> Result<()> {
    let result = body.await;
    if let Err(e) = &result {
        share.fail(e);
    }
    result
}

/// The pipeline's terminal outcome, awaitable.
///
/// Owned rather than borrowed, so it can be created before
/// [`PipelineHandle::wait`] consumes the handle and awaited afterwards, or
/// raced against `wait()` in a `select!`:
///
/// ```rust,ignore
/// let ended = handle.ended();
/// tokio::select! {
///     _ = tokio::signal::ctrl_c() => handle.abort(),
///     reason = ended => println!("pipeline ended: {reason:?}"),
/// }
/// ```
#[must_use = "Ended is a future — await it to learn how the pipeline finished"]
pub struct Ended {
    inner: Pin<Box<dyn Future<Output = EndReason> + Send>>,
}

impl Future for Ended {
    type Output = EndReason;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<EndReason> {
        self.inner.as_mut().poll(cx)
    }
}

impl std::fmt::Debug for Ended {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ended").finish_non_exhaustive()
    }
}

/// Cooperative stop, detached from the handle.
///
/// [`PipelineHandle::wait`] takes the handle by value, so a caller that awaits
/// it can no longer reach [`PipelineHandle::stop`]. Take one of these first and
/// the two are independent.
#[derive(Clone)]
pub struct Stopper {
    shutdown: Arc<Shutdown>,
}

impl std::fmt::Debug for Stopper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stopper").finish_non_exhaustive()
    }
}

impl Stopper {
    /// Ask every source to stop producing. See [`PipelineHandle::stop`].
    pub fn stop(&self) {
        self.shutdown.begin();
    }
}

// ============================================================================
// Handle
// ============================================================================

/// Control-channel sender for one running source task.
///
/// Upstream events cannot ride the data channels (those point downstream), so
/// every async-spawned source gets a small out-of-band channel, drained at the
/// top of its produce loop. Sources scheduled on RT threads have none — the RT
/// path carries no events at all yet.
struct SourceControl {
    name: String,
    tx: tokio::sync::mpsc::UnboundedSender<Event>,
    /// Whether the element declared seek support, snapshotted in
    /// `spawn_element_task` before the element moved into its task. Gates
    /// `PipelineHandle::seek*`: seeks are only dispatched to elements that
    /// declared support (GStreamer's `GST_QUERY_SEEKING` discipline).
    seekable: bool,
    /// The element's duration answer at start (`None` = unknown/live).
    duration: Option<crate::pipeline::seek::DurationQuery>,
}

/// Runtime-control state assembled while tasks spawn, then moved onto the
/// [`PipelineHandle`]: the source control channels, the pause gate the source
/// loops watch, and the last-presented-PTS cell the sink loops write.
struct RuntimeControls {
    controls: Vec<SourceControl>,
    /// Sink-node inboxes (#163): where `PipelineHandle::seek` and
    /// `send_event_upstream` enter the graph in fully-async pipelines.
    /// Empty in hybrid mode — dispatch falls back to the source controls.
    upstream_entries: Vec<(String, tokio::sync::mpsc::UnboundedSender<Event>)>,
    pause_rx: watch::Receiver<bool>,
    position: Arc<AtomicU64>,
    /// Seek format conversions declared by mid-graph elements (#163), from
    /// every node as it spawns — a fed demuxer is not a source and so gets
    /// no `SourceControl` to hang this on.
    translations: Vec<crate::pipeline::seek::SeekTranslation>,
    /// Per-node consumer holds (#189), snapshotted *before* any element is
    /// taken for its task — `output_slot_budget` runs per node in spawn
    /// order, so a consumer spawned before its producer would otherwise be
    /// unqueryable.
    holds: HoldSnapshot,
}

/// What each consumer does to buffers it receives (#189), snapshotted from
/// every element at start for arena-budget accounting.
#[derive(Default)]
struct HoldSnapshot {
    /// `retained_buffers()` per node — buffers kept past delivery (a display
    /// queue, an app pull queue). Only nonzero entries are stored.
    retained: HashMap<NodeId, usize>,
    /// Nodes whose `passthrough()` answered true — they may forward the
    /// input buffer, so the producer's slot stays live through *their*
    /// downstream links too.
    passthrough: std::collections::HashSet<NodeId>,
}

impl HoldSnapshot {
    /// Read every element while it is still in its node.
    fn capture(pipeline: &Pipeline) -> Self {
        use crate::element::SendAsyncElementDyn;
        let mut snapshot = Self::default();
        for (id, node) in pipeline.nodes() {
            let Some(element) = node.element() else {
                continue;
            };
            let held = SendAsyncElementDyn::retained_buffers(element);
            if held > 0 {
                snapshot.retained.insert(id, held);
            }
            if SendAsyncElementDyn::passthrough(element) {
                snapshot.passthrough.insert(id);
            }
        }
        snapshot
    }
}

/// Handle to a running pipeline.
pub struct PipelineHandle {
    /// Tokio task handles.
    tasks: Vec<JoinHandle<Result<()>>>,
    /// RT thread handles (if any).
    rt_handles: Vec<crate::pipeline::rt_scheduler::DataThreadHandle>,
    /// Event sender.
    events: EventSender,
    /// Bridges (kept alive).
    #[allow(dead_code)]
    bridges: Vec<Arc<AsyncRtBridge>>,
    /// Driver handle (if any).
    #[allow(dead_code)]
    driver: Option<crate::pipeline::TimerDriverHandle>,
    /// RT driver task (periodic trigger for RT data thread).
    /// Stored separately because it runs indefinitely and must be
    /// aborted when the pipeline finishes.
    rt_driver_task: Option<JoinHandle<Result<()>>>,
    /// Pipeline message bus (moved from Pipeline on start).
    bus: Option<Bus>,
    /// Bus handle for posting pipeline-level messages.
    bus_handle: Option<BusHandle>,
    /// Cooperative wind-down (#191): the stop flag inside is checked by
    /// source tasks between `produce()` calls (see [`PipelineHandle::stop`]);
    /// `begin()` also un-pauses a paused pipeline.
    shutdown: Arc<Shutdown>,
    /// How the run ended, once it has (see [`PipelineHandle::ended`]).
    outcome: Arc<TerminalOutcome>,
    /// The seed share of the live count, retained only when RT threads are
    /// running. They loop until told to stop, so they cannot be counted like
    /// tasks — instead the seed holds EOS back until `wait`/`abort` joins them.
    seed: Option<TaskGuard>,
    /// Control-channel senders into the running source tasks (see
    /// [`send_event_upstream`](Self::send_event_upstream)).
    controls: Vec<SourceControl>,
    /// Sink-node inboxes (#163): the upstream-event entry points in a
    /// fully-async pipeline. Empty in hybrid mode (legacy source fan-out).
    upstream_entries: Vec<(String, tokio::sync::mpsc::UnboundedSender<Event>)>,
    /// Seek format conversions declared by mid-graph elements, snapshotted
    /// at start; see [`query_seekable`](Self::query_seekable).
    translations: Vec<crate::pipeline::seek::SeekTranslation>,
    /// Pause gate watched by the source loops (see [`pause`](Self::pause)).
    pause_tx: watch::Sender<bool>,
    /// The shared clock wrapper, when the pipeline has a started clock.
    pausable: Option<Arc<crate::clock::PausableClock>>,
    /// The shared running-time base distributed to the elements, for the
    /// fallback in [`position`](Self::position). `None` when the pipeline has
    /// no clock; its own base is `NONE` until a sink anchors it.
    sync: Option<Arc<crate::pipeline::SyncBase>>,
    /// Last-presented PTS in nanoseconds, written by the sink tasks;
    /// `u64::MAX` until a sink has presented (or after a flush reset it).
    position: Arc<AtomicU64>,
    /// Aggregate declared latency (#184), snapshotted at start; `None`
    /// when no element declared one.
    latency: Option<crate::pipeline::seek::LatencyRange>,
}

impl PipelineHandle {
    /// Wait for the pipeline to complete.
    pub async fn wait(mut self) -> Result<()> {
        let mut first_error = None;

        // Wait for all Tokio tasks
        for task in self.tasks {
            match task.await {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    self.events.send_error(e.to_string(), None);
                    if first_error.is_none() {
                        first_error = Some(e);
                    }
                }
                Err(e) => {
                    // Belt and braces. Tasks catch their own panics and turn
                    // them into Error::Panic with the element's name attached,
                    // so reaching here means the task was cancelled or the
                    // catch itself failed — no node name is available.
                    let err = if e.is_panic() {
                        Error::Panic {
                            node: "<unknown>".into(),
                            message: crate::error::panic_message(e.into_panic().as_ref()),
                        }
                    } else {
                        Error::Pipeline(format!("element task did not finish: {e}"))
                    };
                    self.events.send_error(err.to_string(), None);
                    // The task never ran its own epilogue, so nothing has told
                    // the outcome. (The `Ok(Err(e))` arm above needs no such
                    // call — that task reported before it returned.)
                    self.outcome.fail("<unknown>", &err);
                    if first_error.is_none() {
                        first_error = Some(err);
                    }
                }
            }
        }

        // Abort the RT driver task (it runs indefinitely)
        if let Some(task) = self.rt_driver_task.take() {
            task.abort();
            let _ = task.await; // Ignore JoinError from abort
        }

        // Signal RT threads to stop and join (via spawn_blocking to avoid
        // blocking the async executor)
        for handle in self.rt_handles.drain(..) {
            handle.signal_stop();
            let join_result = tokio::task::spawn_blocking(move || handle.join()).await;
            match join_result {
                Ok(Err(e)) => {
                    // An RT thread is not a task and has no guard, so this is
                    // the only place its failure can reach the outcome.
                    self.outcome.fail("<rt-thread>", &e);
                    if first_error.is_none() {
                        first_error = Some(e);
                    }
                }
                Err(e) => {
                    let err = if e.is_panic() {
                        Error::Panic {
                            node: "<rt-join>".into(),
                            message: crate::error::panic_message(e.into_panic().as_ref()),
                        }
                    } else {
                        Error::Pipeline(format!("RT thread join did not finish: {e}"))
                    };
                    self.outcome.fail("<rt-join>", &err);
                    if first_error.is_none() {
                        first_error = Some(err);
                    }
                }
                Ok(Ok(())) => {}
            }
        }

        // Every RT thread is joined, so the seed can go — this is what lets a
        // hybrid pipeline reach EOS at all. Async-only runs released it back in
        // `start()` and this is a no-op.
        drop(self.seed.take());

        if first_error.is_none() {
            self.events.send_eos();
        }

        match first_error {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// How the pipeline ended, awaitable — and, unlike [`wait`](Self::wait),
    /// without consuming the handle.
    ///
    /// Resolves once for the run and then keeps resolving: the outcome is
    /// retained, so an observer that arrives after the pipeline finished still
    /// gets the answer instead of waiting forever. That is the difference from
    /// [`subscribe`](Self::subscribe), whose broadcast channel drops anything
    /// sent before you subscribed.
    ///
    /// The returned [`Ended`] is owned, so the usual shape works:
    ///
    /// ```rust,ignore
    /// let ended = handle.ended();
    /// handle.wait().await?;
    /// assert_eq!(ended.await, EndReason::Eos);
    /// ```
    ///
    /// In hybrid mode the answer waits for [`wait`](Self::wait) or
    /// [`abort`](Self::abort) to join the RT threads, which never end on their
    /// own.
    pub fn ended(&self) -> Ended {
        // Moving the Arc into the future keeps the sender alive for as long as
        // anyone is waiting, so `wait_for` cannot fail on a dropped handle.
        // Subscribing inside is safe: `wait_for` inspects the current value
        // before it waits, which is exactly the late-observer guarantee.
        let outcome = self.outcome.clone();
        Ended {
            inner: Box::pin(async move {
                let mut rx = outcome.tx.subscribe();
                match rx.wait_for(|slot| slot.is_some()).await {
                    Ok(slot) => slot.clone().unwrap_or(EndReason::Aborted),
                    Err(_) => {
                        debug_assert!(false, "the outcome sender outlives every Ended");
                        EndReason::Aborted
                    }
                }
            }),
        }
    }

    /// How the pipeline ended, or `None` if it is still running.
    ///
    /// The non-blocking twin of [`ended`](Self::ended).
    pub fn end_reason(&self) -> Option<EndReason> {
        self.outcome.peek()
    }

    /// A [`Stopper`] that outlives this handle.
    ///
    /// [`wait`](Self::wait) takes the handle by value; take one of these before
    /// awaiting it if you still need to stop the pipeline.
    pub fn stopper(&self) -> Stopper {
        Stopper {
            shutdown: self.shutdown.clone(),
        }
    }

    /// Signal all sources to stop cooperatively.
    ///
    /// Sources end their produce loop at the next iteration and propagate
    /// EOS downstream exactly like a natural end-of-stream, so sinks drain
    /// and [`wait`](Self::wait) returns `Ok(())`. This is the graceful way
    /// to stop a pipeline with live (infinite) sources — [`abort`](Self::abort)
    /// alone cannot end a source loop that never reaches an await point.
    ///
    /// Limitation: a source blocked *inside* a synchronous `produce()` call
    /// (e.g. waiting on a hardware frame with no timeout) only observes the
    /// flag once that call returns.
    pub fn stop(&self) {
        self.shutdown.begin();
    }

    /// Abort all pipeline tasks.
    ///
    /// Reported as [`EndReason::Aborted`], distinct from the EOS that
    /// [`stop`](Self::stop) produces: the stream did not run out, it was cut.
    ///
    /// Returns at once: the elements are dropped when the runtime next
    /// polls their cancelled tasks. [`abort_and_wait`](Self::abort_and_wait)
    /// returns only once they have been.
    pub fn abort(self) {
        drop(self.cut());
    }

    /// [`abort`](Self::abort), and return once every element has been
    /// dropped (#400).
    ///
    /// The way to end a run *now* and know it is over: nothing still queued
    /// is delivered, and when this returns every device an element held —
    /// a sound card, a camera, a socket — has been released, so the next
    /// run may open it. [`stop`](Self::stop) is the other way, and the
    /// right one when the tail matters: it ends the run as a natural end
    /// would, so a muxer finishes its file — and a sound sink plays out
    /// whatever was queued in front of it, which for a player switching
    /// streams can be seconds of the old one.
    ///
    /// A task inside a synchronous `produce`/`consume` is cancelled when
    /// that call returns. Elements scheduled on RT threads are dropped when
    /// their thread is joined, which this does before it waits on the
    /// tasks; an RT-scheduled sink finishes the cycle it is in.
    pub async fn abort_and_wait(self) {
        for task in self.cut() {
            // Cancelled, or finished before it could be: either way its
            // future, and the element in it, has been dropped.
            let _ = task.await;
        }
    }

    /// Everything `abort` does, handing back the cancelled tasks to wait on.
    fn cut(mut self) -> Vec<JoinHandle<Result<()>>> {
        // First of all, before anything that could let a task finish on its
        // own. The outcome is first-writer-wins, and both the cooperative
        // stop below and the aborts are asynchronous: a source that noticed
        // the stop flag and returned EOS in between would report a clean end
        // for a torn-down run.
        self.outcome.abort();
        // Before any task is cancelled, so none that runs on in between
        // delivers another buffer (#400).
        self.shutdown.cut.store(true, Ordering::Release);
        // Best effort for live sources: tasks blocked in a synchronous
        // produce() are never re-polled by abort(), so also raise the
        // cooperative stop flag (and un-pause, #191) — they exit at the next
        // loop iteration.
        self.shutdown.begin();
        let mut tasks = std::mem::take(&mut self.tasks);
        // The RT driver holds no element — only the trigger the data
        // thread waits on — but `abort_and_wait` promises that every task
        // of the run is over, and it is one.
        tasks.extend(self.rt_driver_task.take());
        for task in &tasks {
            task.abort();
        }

        // The RT threads own their elements, and drop them as they exit.
        // A data thread checks the stop flag at the head of its loop, which
        // it also returns to while it waits for the driver's next tick — so
        // with the driver cancelled above, the join waits for the cycle in
        // progress and no longer.
        for handle in self.rt_handles.drain(..) {
            handle.signal_stop();
            let _ = handle.join();
        }
        drop(self.seed.take());

        self.events.send(PipelineEvent::Stopped);
        tasks
    }

    /// Send an upstream event to every running source task, **ungated**.
    ///
    /// This is the runtime counterpart of [`Pipeline::send_event_upstream`],
    /// which only works before `start()` moves the elements into their tasks.
    /// The event is handled asynchronously by each source's produce loop.
    ///
    /// Unlike [`seek`](Self::seek) this fans out to *every* source,
    /// seekable or not — the escape hatch for custom upstream events a
    /// source may handle regardless of seekability. A `Seek` sent this way
    /// bypasses the seekability gate and falls back to the per-source
    /// "cannot seek" bus warning.
    ///
    /// Returns `false` if no source accepted the event — the pipeline has no
    /// async-spawned sources (RT-scheduled sources carry no control channel),
    /// or every source task has already finished.
    pub async fn send_event_upstream(&self, event: Event) -> bool {
        self.dispatch_event_upstream(event)
    }

    /// [`send_event_upstream`](Self::send_event_upstream), synchronously.
    ///
    /// Dispatching an upstream event does not block — every channel it
    /// touches is unbounded, and what takes time is the flush trio running
    /// afterwards, elsewhere. The `async` twin exists because callers
    /// generally are async, not because there is anything to await; a GUI
    /// event handler, which is neither async nor able to move a
    /// `PipelineHandle` into a task, needs this one.
    pub fn dispatch_event_upstream(&self, event: Event) -> bool {
        // Same courtesy to the paced sinks as `seek` (#265): a flushing seek
        // sent through the escape hatch still abandons the position they are
        // pacing, so they still need telling before the flush trio catches
        // up with them.
        if let Event::Seek(seek) = &event
            && seek.flags.contains(crate::event::SeekFlags::FLUSH)
            && let Some(sync) = &self.sync
        {
            sync.note_flush(seek.epoch());
        }
        // #163: enter at the sinks and travel hop-by-hop toward the sources
        // (mid-graph elements get their chance to handle or translate);
        // hybrid pipelines keep the legacy direct source fan-out.
        if !self.upstream_entries.is_empty() {
            let mut delivered = false;
            for (name, tx) in &self.upstream_entries {
                if tx.send(event.clone()).is_ok() {
                    delivered = true;
                } else {
                    tracing::debug!(
                        "sink '{name}' is gone; upstream event '{}' not delivered",
                        event.name()
                    );
                }
            }
            return delivered;
        }
        let mut delivered = false;
        for control in &self.controls {
            if control.tx.send(event.clone()).is_ok() {
                delivered = true;
            } else {
                tracing::debug!(
                    "source '{}' is gone; upstream event '{}' not delivered",
                    control.name,
                    event.name()
                );
            }
        }
        delivered
    }

    /// Seek a running pipeline.
    ///
    /// **Gated on seekability** (GStreamer's discipline: an unhandled seek
    /// does nothing): the seek is dispatched only to sources that declared
    /// `is_seekable()` at start, and if none did this returns `false`
    /// immediately — nothing is dispatched, nothing is flushed, nothing is
    /// posted on the bus. Check [`seekable`](Self::seekable) /
    /// [`query_seekable`](Self::query_seekable) first to know in advance.
    /// Watch the bus for [`MessageKind::SeekDone`](crate::pipeline::bus::MessageKind::SeekDone) to learn when the flush
    /// sequence has run.
    pub async fn seek(&self, seek: SeekEvent) -> bool {
        self.dispatch_seek(seek)
    }

    /// [`seek`](Self::seek), synchronously.
    ///
    /// A seek is dispatched, not performed: this raises the flush epoch and
    /// posts the event to the sink inboxes, and everything that takes time —
    /// the flush trio, the demuxer repositioning, the decoder restarting —
    /// happens in the element tasks. Watch the bus for `SeekDone`.
    ///
    /// The `async` twin is the ergonomic one for async callers. This is the
    /// one a GUI needs: an Iced `update` is synchronous and cannot move a
    /// `PipelineHandle` into a `Task`.
    pub fn dispatch_seek(&self, seek: SeekEvent) -> bool {
        // The gate is unchanged: no source declared seekability → nothing
        // is dispatched at all. EXCEPT instant rate changes (#165): they
        // terminate at the sinks and reposition nothing, so a live,
        // unseekable pipeline may still change rate.
        let instant_rate = seek
            .flags
            .contains(crate::event::SeekFlags::INSTANT_RATE_CHANGE);
        if !instant_rate && !self.controls.iter().any(|c| c.seekable) {
            return false;
        }
        // Tell the paced sinks *now*, not when the flush trio reaches them
        // (#265). A sink inside a clock wait cannot reach its own loop head,
        // so the `FlushStart` queued behind the buffer it is holding cannot
        // free it — and that buffer belongs to the position this seek is
        // abandoning. Raising the epoch here is what lets the wait be cut
        // short, which is also what keeps a seek from deadlocking against a
        // clock the waiting sink is itself starving.
        if seek.flags.contains(crate::event::SeekFlags::FLUSH)
            && let Some(sync) = &self.sync
        {
            sync.note_flush(seek.epoch());
        }
        // #163: dispatch via the sinks so the seek travels hop-by-hop and
        // mid-graph elements can handle it; hybrid pipelines (no sink
        // inboxes) keep the legacy direct fan-out to seekable sources.
        if !self.upstream_entries.is_empty() {
            let mut delivered = false;
            for (_, tx) in &self.upstream_entries {
                if tx.send(Event::Seek(seek.clone())).is_ok() {
                    delivered = true;
                }
            }
            return delivered;
        }
        let mut delivered = false;
        for control in self.controls.iter().filter(|c| c.seekable) {
            if control.tx.send(Event::Seek(seek.clone())).is_ok() {
                delivered = true;
            }
        }
        delivered
    }

    /// Whether any source in the running pipeline declared seek support.
    ///
    /// Snapshotted at start from `is_seekable()` on every async-spawned
    /// source and source-style demuxer (RT-scheduled sources carry no
    /// control channel and count as unseekable).
    pub fn seekable(&self) -> bool {
        self.controls.iter().any(|c| c.seekable)
    }

    /// The seekable range of the running pipeline.
    ///
    /// First seekable source wins, matching `Pipeline::query_seekable`.
    pub fn query_seekable(&self) -> crate::pipeline::seek::SeekableQuery {
        crate::pipeline::seek::aggregate_seekable(
            self.controls
                .iter()
                .map(|c| (c.seekable, c.duration.as_ref())),
            &self.translations,
        )
    }

    /// Total stream duration, as the sources reported it at start.
    ///
    /// The best `SegmentFormat::Time` answer across sources;
    /// [`ClockTime::NONE`] when no source knows (live capture, streamed
    /// WebM without a Segment Duration). This is the runtime counterpart of
    /// the pre-start `Pipeline::query_duration` — applications no longer
    /// need to reach around the framework to a demuxer object.
    pub fn duration(&self) -> ClockTime {
        self.controls
            .iter()
            .filter_map(|c| c.duration.as_ref())
            .filter(|d| d.format == crate::event::SegmentFormat::Time)
            .filter_map(|d| d.duration)
            .max()
            .map(ClockTime::from_nanos)
            .unwrap_or(ClockTime::NONE)
    }

    /// The first duration answer any source gave at start, `Time` preferred.
    pub fn query_duration(&self) -> Option<crate::pipeline::seek::DurationQuery> {
        let durations: Vec<_> = self
            .controls
            .iter()
            .filter_map(|c| c.duration.clone())
            .collect();
        durations
            .iter()
            .find(|d| d.format == crate::event::SegmentFormat::Time)
            .cloned()
            .or_else(|| durations.into_iter().next())
    }

    /// Seek to a time position (flushing, keyframe-snapped). See [`Self::seek`].
    pub async fn seek_time(&self, position: ClockTime) -> bool {
        self.seek(SeekEvent::new_time(position)).await
    }

    /// Seek to a byte offset (flushing). See [`Self::seek`].
    pub async fn seek_bytes(&self, position: u64) -> bool {
        self.seek(SeekEvent::new_bytes(position)).await
    }

    /// Change the playback rate instantly (#165), without flushing,
    /// repositioning, or a new Segment — sink-terminated, so it also works
    /// on live/unseekable pipelines. The rate's sign must match the current
    /// direction (a pacing sink ignores a sign flip); one
    /// [`MessageKind::SeekDone`](crate::pipeline::bus::MessageKind::SeekDone)
    /// is posted per applying sink, and a later real seek's Segment
    /// re-establishes its own rate. See
    /// [`SeekFlags::INSTANT_RATE_CHANGE`](crate::event::SeekFlags::INSTANT_RATE_CHANGE).
    pub async fn set_rate(&self, rate: f64) -> bool {
        self.seek(SeekEvent::new_instant_rate(rate)).await
    }

    /// Pause the running pipeline. Idempotent.
    ///
    /// Freezes the shared [`PausableClock`](crate::clock::PausableClock) —
    /// sinks pacing presentation against running time stall on the spot — and
    /// gates the producer loops (sources and source-style demuxers) *and* the
    /// sink loops. A gated sink delivers [`Event::Pause`] to its element
    /// (`AlsaSink` pauses or silences its device buffer, so audio stops
    /// within a period instead of draining seconds of queued stream) and
    /// holds its first fresh buffer for resume — pause is not flush, nothing
    /// is dropped. Transforms are deliberately not gated: they park on
    /// backpressure, and staying live is what lets a flushing seek propagate
    /// while paused. Posts `StateChanged{Running → Idle}` on the bus.
    ///
    /// Limits: an element blocked *inside* `process`/`process_source`
    /// observes the gate only when that call returns — the same caveat as
    /// [`stop`](Self::stop) — and RT-scheduled nodes see no gate at all.
    pub fn pause(&self) {
        if *self.pause_tx.borrow() {
            return;
        }
        // Clock first, then the gate: from the freeze on, nothing is presented,
        // so the few buffers a not-yet-gated source still produces just queue.
        if let Some(clock) = &self.pausable {
            clock.pause();
        }
        // Tell the paced sinks the freeze is deliberate: a sink that gives up
        // on a motionless clock (#265, `StallWatch`) must not give up on this
        // one — stalling is the whole point of a pause.
        if let Some(sync) = &self.sync {
            sync.set_paused(true);
        }
        self.pause_tx.send_replace(true);
        self.events
            .send_state_changed(PipelineState::Running, PipelineState::Idle);
        if let Some(bus) = &self.bus_handle {
            bus.post_state_changed(PipelineState::Running, PipelineState::Idle);
        }
    }

    /// Resume a paused pipeline. Idempotent.
    ///
    /// Un-gates the producers and sinks and resumes the clock gap-free:
    /// running time continues from where it froze, so sinks pick up on the
    /// very next frame with no burst of late frames. Each sink delivers
    /// [`Event::Resume`] to its element and replays the buffer it held
    /// during the pause. Posts `StateChanged{Idle → Running}`.
    pub fn resume(&self) {
        if !*self.pause_tx.borrow() {
            return;
        }
        self.pause_tx.send_replace(false);
        if let Some(clock) = &self.pausable {
            clock.resume();
        }
        if let Some(sync) = &self.sync {
            sync.set_paused(false);
        }
        self.events
            .send_state_changed(PipelineState::Idle, PipelineState::Running);
        if let Some(bus) = &self.bus_handle {
            bus.post_state_changed(PipelineState::Idle, PipelineState::Running);
        }
    }

    /// Whether the pipeline is currently paused by [`pause`](Self::pause).
    pub fn is_paused(&self) -> bool {
        *self.pause_tx.borrow()
    }

    /// The pipeline's aggregate declared latency (#184), snapshotted at
    /// start: each element's declared `latency()` summed along every
    /// source→sink path, worst path reported. `None` when no element
    /// declares one. Also posted once at start as
    /// [`MessageKind::LatencyChanged`](crate::pipeline::bus::MessageKind::LatencyChanged).
    pub fn latency(&self) -> Option<crate::pipeline::seek::LatencyRange> {
        self.latency
    }

    /// Current stream position.
    ///
    /// Where in the content the last buffer any sink presented is: its PTS,
    /// mapped to **stream time** by the segment it arrived under (#346). For
    /// almost every source that is the PTS itself. It is not behind `HlsSrc`,
    /// whose transport stream stamps from wherever its encoder's clock was
    /// while the presentation — and so this, the duration, and every seek —
    /// counts from zero. Monotonic between flushes, frozen while paused
    /// (nothing is presented), and re-anchored by the `Segment` of a runtime
    /// seek. Before the first presentation it falls
    /// back to running time (which matches the stream position only for
    /// streams that start at zero), and is `ClockTime::NONE` for a clock-less
    /// pipeline that has not presented anything.
    pub fn position(&self) -> ClockTime {
        let pts = self.position.load(Ordering::Acquire);
        if pts != u64::MAX {
            return ClockTime::from_nanos(pts);
        }
        match (&self.pausable, &self.sync) {
            (Some(clock), Some(sync)) => sync.running_time(clock.now()),
            _ => ClockTime::NONE,
        }
    }

    /// Subscribe to pipeline events.
    pub fn subscribe(&self) -> EventReceiver {
        self.events.subscribe()
    }

    /// Get the event sender.
    pub fn event_sender(&self) -> &EventSender {
        &self.events
    }

    /// Get a mutable reference to the pipeline bus for polling messages.
    ///
    /// Returns `None` if the bus was already taken via [`take_bus`](Self::take_bus).
    pub fn bus_mut(&mut self) -> Option<&mut Bus> {
        self.bus.as_mut()
    }

    /// Take the bus out of the handle (for moving to another task).
    pub fn take_bus(&mut self) -> Option<Bus> {
        self.bus.take()
    }

    /// Get the bus handle for posting pipeline-level messages.
    pub fn bus_handle(&self) -> Option<&BusHandle> {
        self.bus_handle.as_ref()
    }
}

// ============================================================================
// Executor
// ============================================================================

/// Unified pipeline executor.
///
/// Handles all execution modes through a single interface.
pub struct Executor {
    config: ExecutorConfig,
}

impl Executor {
    /// Create a new executor with default configuration.
    pub fn new() -> Self {
        Self {
            config: ExecutorConfig::default(),
        }
    }

    /// Create an executor with custom configuration.
    pub fn with_config(config: ExecutorConfig) -> Self {
        Self { config }
    }

    /// Get the configuration.
    pub fn config(&self) -> &ExecutorConfig {
        &self.config
    }

    /// Run the pipeline to completion.
    pub async fn run(&self, pipeline: &mut Pipeline) -> Result<()> {
        let handle = self.start(pipeline)?;
        handle.wait().await
    }

    /// Start the pipeline and return a handle.
    pub fn start(&self, pipeline: &mut Pipeline) -> Result<PipelineHandle> {
        // Create event sender
        let events = EventSender::new(256);

        // Cooperative wind-down (#191): the stop flag inside is shared with
        // every source task (see PipelineHandle::stop); `begin()` also
        // un-pauses, and a fatal error triggers it via TerminalOutcome.
        let shutdown = Shutdown::new();
        let stop = shutdown.stop.clone();

        // Report what the element hints suggest. This is advisory only — see
        // the note on `effective_scheduling` below for why the suggestion is
        // not acted on automatically.
        if self.config.auto_strategy {
            let plan = analyze_pipeline(pipeline);
            if plan.needs_rt && self.config.scheduling == SchedulingMode::Async {
                tracing::info!(
                    "{} of {} elements report RT-safe, low-latency hints. The pipeline is \
                     running async; pass ExecutorConfig::with_scheduling(SchedulingMode::Hybrid) \
                     to put them on RT threads.",
                    plan.rt_nodes.len(),
                    plan.rt_nodes.len() + plan.async_nodes.len(),
                );
            }
        }

        // State transitions
        let old_state = pipeline.state();
        let bus_handle = pipeline.bus_handle().clone();
        // Aggregate declared latency (#184), while the elements are still in
        // the graph. Posted once — the variant is honest now: it appears
        // exactly when a computed value exists.
        let latency = pipeline.query_latency();
        if let Some(l) = latency {
            bus_handle.post(crate::pipeline::bus::MessageKind::LatencyChanged {
                min: l.min,
                max: l.max,
            });
        }
        let outcome = TerminalOutcome::new(bus_handle.clone(), shutdown.clone());
        // The seed share, held for the whole of `start()`. Without it, a source
        // that runs dry before its siblings are even spawned would take the live
        // count to zero and declare EOS for the whole graph.
        let seed = TaskGuard::new(&outcome, "<pipeline>");
        if old_state == PipelineState::Suspended {
            pipeline.prepare()?;
            events.send_state_changed(old_state, PipelineState::Idle);
            bus_handle.post_state_changed(old_state, PipelineState::Idle);
        }

        // The configured mode is the effective mode.
        //
        // `auto_strategy` used to recompute this from the plan, promoting a
        // pipeline to `Hybrid` whenever any element looked RT-worthy — and
        // then discarding the result, because the partitioner reads
        // `RtConfig::mode`, which `auto_strategy` never touched. So the
        // promotion has never taken effect, and honouring it now would move
        // every pipeline containing an rt_safe low-latency element onto RT
        // threads by default: a large behavioural change, onto the code path
        // that still has no probes or tracers (#43). That is its own decision,
        // not a side effect of fixing #6, so auto-promotion stays off and the
        // plan is used for reporting only.
        //
        // What #6 needed is below: an explicitly configured mode is now
        // actually applied, instead of being silently overridden here and then
        // ignored by the partitioner.
        let effective_scheduling = self.config.scheduling;

        // Partition graph for hybrid scheduling.
        //
        // `ExecutorConfig::scheduling` is authoritative: `RtConfig::mode` is
        // derived from it here rather than trusted. Without this,
        // `ExecutorConfig::default().with_scheduling(RealTime)` left `rt.mode`
        // at its `Async` default, `should_run_rt` rejected every node, and the
        // pipeline *always* fell back to async no matter how many RT-safe
        // elements it contained — the root cause behind #6, one level below
        // the empty-partition fallback the issue described.
        let mut rt_config = self.config.rt.clone();
        rt_config.mode = effective_scheduling;
        let mut scheduler = RtScheduler::new(rt_config);
        let partition = if effective_scheduling != SchedulingMode::Async {
            scheduler.partition_graph(pipeline)?
        } else {
            // All async - create empty partition
            GraphPartition {
                async_nodes: pipeline.node_ids(),
                rt_nodes: Vec::new(),
                boundary_edges: Vec::new(),
            }
        };

        tracing::debug!(
            "Graph partition: {} async, {} RT, {} boundaries (mode: {:?})",
            partition.async_nodes.len(),
            partition.rt_nodes.len(),
            partition.boundary_edges.len(),
            effective_scheduling
        );

        // Auto-select the best clock from pipeline elements, then start it.
        //
        // The selected clock is wrapped in a `PausableClock` *before* it is
        // distributed: elements receive the raw `Arc<dyn Clock>` plus a copied
        // base time, so this shared wrapper is the only lever that still
        // reaches them after start — it is what makes `PipelineHandle::pause`
        // freeze presentation everywhere at once.
        pipeline.select_clock();
        pipeline.start_clock();
        let pipeline_clock = pipeline.clock();
        // The running-time origin is shared, not copied (#265): a flushing
        // seek re-anchors it from the sink that owns the clock, which is what
        // keeps the audio and video branches agreeing about *now* across a
        // seek. See `pipeline::sync`.
        // The sync master is the node whose element provided the selected
        // clock — its device's progress *is* the timeline, so its anchor is
        // the authoritative one. `None` when nobody provided a clock (a
        // video-only pipeline on the system clock) or when the clock was
        // installed by hand.
        let sync_master = pipeline.clock_provider_node();
        let (clock_info, pausable): (
            Option<(Arc<dyn Clock>, crate::pipeline::SyncHandle)>,
            Option<Arc<crate::clock::PausableClock>>,
        ) = if pipeline_clock.is_started() {
            let wrapped = Arc::new(crate::clock::PausableClock::new(pipeline_clock.clock()));
            let sync = Arc::new(crate::pipeline::SyncBase::new(
                pipeline_clock.base_time(),
                sync_master.map(|n| n.index()),
            ));
            // The template carries the Slave role; each element gets its own
            // handle below, and only the master's says so.
            (
                Some((
                    wrapped.clone() as Arc<dyn Clock>,
                    crate::pipeline::SyncHandle::new(sync, crate::pipeline::SyncRole::Slave),
                )),
                Some(wrapped),
            )
        } else {
            (None, None)
        };

        // Runtime-control state, filled in as the tasks spawn.
        let (pause_tx, pause_rx) = watch::channel(false);
        // #191: a wind-down must be able to un-pause, or gated loops and
        // frozen-clock pacers never observe the stop flag.
        shutdown.install_unpause(
            pause_tx.clone(),
            pausable.clone(),
            clock_info.as_ref().map(|(_, sync)| Arc::clone(sync.base())),
        );
        let mut runtime = RuntimeControls {
            controls: Vec::new(),
            upstream_entries: Vec::new(),
            pause_rx,
            position: Arc::new(AtomicU64::new(u64::MAX)),
            translations: Vec::new(),
            // #189: consumer holds (retention + passthrough) pin producer
            // arena slots; snapshot while every element is still in its node.
            holds: HoldSnapshot::capture(pipeline),
        };

        // Execute based on scheduling mode
        let (tasks, rt_handles, bridges, rt_driver_task) = match effective_scheduling {
            SchedulingMode::Async => {
                let tasks = self.run_async(
                    pipeline,
                    clock_info.as_ref(),
                    &events,
                    &stop,
                    &outcome,
                    &mut runtime,
                )?;
                (tasks, Vec::new(), Vec::new(), None)
            }
            SchedulingMode::Hybrid | SchedulingMode::RealTime => {
                if partition.rt_nodes.is_empty() {
                    // No node qualified, so there is nothing to schedule on an
                    // RT thread and the whole graph runs async. That is a
                    // legitimate outcome — but it silently discards the latency
                    // guarantee the caller asked for, so say so (#6).
                    //
                    // `RealTime` gets the louder message: `Hybrid` is a
                    // best-effort request by construction, whereas `RealTime`
                    // is chosen precisely when RT execution is the point.
                    let names = partition
                        .async_nodes
                        .iter()
                        .filter_map(|&id| pipeline.get_node(id).map(|n| n.name().to_string()))
                        .collect::<Vec<_>>()
                        .join(", ");
                    if effective_scheduling == SchedulingMode::RealTime {
                        tracing::warn!(
                            "SchedulingMode::RealTime requested, but no element reported \
                             ExecutionHints::rt_safe — running fully async. \
                             Nodes: [{names}]. Implement SyncElement and return \
                             ExecutionHints::rt_safe() from execution_hints() to opt in."
                        );
                    } else {
                        tracing::warn!(
                            "SchedulingMode::Hybrid requested, but no element is both rt_safe \
                             and low-latency — running fully async. Nodes: [{names}]."
                        );
                    }
                    let tasks = self.run_async(
                        pipeline,
                        clock_info.as_ref(),
                        &events,
                        &stop,
                        &outcome,
                        &mut runtime,
                    )?;
                    (tasks, Vec::new(), Vec::new(), None)
                } else {
                    self.run_hybrid(
                        pipeline,
                        &partition,
                        &mut scheduler,
                        clock_info.as_ref(),
                        &events,
                        &stop,
                        &outcome,
                        &mut runtime,
                    )?
                }
            }
        };

        // Start driver if configured
        let driver = self.config.driver.as_ref().map(|config| {
            let driver = TimerDriver::new(config.clone());
            driver.start_async()
        });

        // Activate (Idle → Running)
        let idle_state = pipeline.state();
        if let Err(e) = pipeline.activate() {
            // The tasks are already spawned. Say what happened before returning,
            // or they drop their guards into a spurious EOS.
            outcome.fail("<pipeline>", &e);
            return Err(e);
        }
        events.send_state_changed(idle_state, PipelineState::Running);
        bus_handle.post_state_changed(idle_state, PipelineState::Running);
        events.send(PipelineEvent::Started);
        pipeline.tracer_registry().notify_start();

        // Take the bus from the pipeline and store it on the handle.
        let bus = pipeline.take_bus();
        let bus_handle = Some(pipeline.bus_handle().clone());

        // Release the seed share of the live count, now that every task holds
        // its own — but only for an all-async run. RT threads loop until told to
        // stop, so they cannot be counted; instead the seed rides on the handle
        // and is released once `wait`/`abort` has joined them.
        //
        // Last, after the state change is announced: while the seed is held, a
        // pipeline that finishes instantly cannot post EOS ahead of
        // `StateChanged{Idle → Running}`.
        let seed = if rt_handles.is_empty() {
            drop(seed);
            None
        } else {
            Some(seed)
        };

        Ok(PipelineHandle {
            tasks,
            rt_handles,
            events,
            bridges,
            driver,
            rt_driver_task,
            bus,
            bus_handle,
            shutdown,
            outcome,
            seed,
            controls: runtime.controls,
            upstream_entries: runtime.upstream_entries,
            translations: runtime.translations,
            pause_tx,
            pausable,
            sync: clock_info.map(|(_, sync)| Arc::clone(sync.base())),
            position: runtime.position,
            latency,
        })
    }

    /// Run all nodes as async Tokio tasks.
    #[allow(clippy::too_many_arguments)]
    fn run_async(
        &self,
        pipeline: &mut Pipeline,
        clock_info: Option<&(Arc<dyn Clock>, crate::pipeline::SyncHandle)>,
        events: &EventSender,
        stop: &Arc<AtomicBool>,
        outcome: &Arc<TerminalOutcome>,
        runtime: &mut RuntimeControls,
    ) -> Result<Vec<JoinHandle<Result<()>>>> {
        let mut channels = ChannelNetwork::new();

        // Build channels
        for src_id in pipeline.sources() {
            self.build_channels(pipeline, src_id, &mut channels);
        }

        // Spawn tasks
        self.spawn_tasks(
            pipeline, channels, clock_info, events, stop, outcome, runtime,
        )
    }

    /// Run with hybrid async + RT execution.
    #[allow(clippy::too_many_arguments)]
    fn run_hybrid(
        &self,
        pipeline: &mut Pipeline,
        partition: &GraphPartition,
        scheduler: &mut RtScheduler,
        clock_info: Option<&(Arc<dyn Clock>, crate::pipeline::SyncHandle)>,
        events: &EventSender,
        stop: &Arc<AtomicBool>,
        outcome: &Arc<TerminalOutcome>,
        runtime: &mut RuntimeControls,
    ) -> Result<(
        Vec<JoinHandle<Result<()>>>,
        Vec<crate::pipeline::rt_scheduler::DataThreadHandle>,
        Vec<Arc<AsyncRtBridge>>,
        Option<JoinHandle<Result<()>>>,
    )> {
        use crate::memory::EventFd;
        use crate::pipeline::rt_scheduler::{BoundaryDirection, spawn_data_thread};

        // Create bridges at boundaries
        scheduler.create_bridges(partition)?;
        scheduler.setup_activations(partition)?;
        scheduler.compute_processing_order(partition, pipeline)?;
        scheduler.setup_dependencies(partition, pipeline)?;
        scheduler.select_driver(partition, pipeline);

        // Build downstream map for dependency signaling
        let downstream_map = scheduler.build_downstream_map(partition, pipeline);

        // Build channels for async nodes
        let mut channels = ChannelNetwork::new();
        let async_set: std::collections::HashSet<_> =
            partition.async_nodes.iter().copied().collect();

        for src_id in pipeline.sources() {
            if async_set.contains(&src_id) {
                self.build_channels_for_async(
                    pipeline,
                    src_id,
                    &async_set,
                    partition,
                    scheduler,
                    &mut channels,
                );
            }
        }

        // Spawn async tasks for the async portion of the graph
        let tasks = self.spawn_tasks_for_partition(
            pipeline, partition, channels, scheduler, clock_info, events, stop, outcome, runtime,
        )?;

        // Collect bridges (keep alive)
        let bridges: Vec<_> = partition
            .boundary_edges
            .iter()
            .filter_map(|e| scheduler.get_bridge(e.source, e.sink))
            .collect();

        // --- Spawn RT data thread ---

        // Extract RT elements from the pipeline graph.
        //
        // These bypass `spawn_node_task_with_bridges`, so the setters it
        // applies have to be repeated here — until this was noticed, an element
        // scheduled onto an RT thread silently received no clock, no bus and no
        // arena budget, and behaved differently from the same element in an
        // async graph.
        //
        // Budgets are computed up front because `children()` borrows the
        // pipeline shared while `get_node_mut` needs it mutable.
        let rt_budgets: HashMap<NodeId, OutputBudget> = partition
            .rt_nodes
            .iter()
            .map(|&node_id| {
                let bridged = partition.boundary_edges.iter().any(|e| {
                    e.source == node_id && matches!(e.direction, BoundaryDirection::RtToAsync)
                });
                (
                    node_id,
                    self.output_slot_budget(
                        pipeline,
                        node_id,
                        usize::from(bridged),
                        &runtime.holds,
                    ),
                )
            })
            .collect();

        let mut rt_elements: HashMap<NodeId, Box<DynAsyncElement<'static>>> = HashMap::new();
        for &node_id in &partition.rt_nodes {
            let node_name = pipeline
                .get_node(node_id)
                .map(|n| n.name().to_string())
                .unwrap_or_default();
            let bus = pipeline.bus_handle().for_element(&node_name);

            if let Some(node) = pipeline.get_node_mut(node_id)
                && let Some(mut element) = node.take_element()
            {
                if let Some((clock, sync)) = clock_info {
                    element.set_clock(clock.clone(), sync.for_node(node_id.index()));
                }
                element.set_bus(bus);
                if let Some(budget) = rt_budgets.get(&node_id) {
                    element.set_output_budget(*budget);
                }
                if let Some(memory) = pipeline.node_output_memory_type(node_id) {
                    element.set_negotiated_memory(memory);
                }
                rt_elements.insert(node_id, element);
            }
        }

        // Build input/output bridge maps for the RT data thread
        let mut input_bridges: HashMap<NodeId, Arc<AsyncRtBridge>> = HashMap::new();
        let mut output_bridges: HashMap<NodeId, Arc<AsyncRtBridge>> = HashMap::new();

        for edge in &partition.boundary_edges {
            if let Some(bridge) = scheduler.get_bridge(edge.source, edge.sink) {
                match edge.direction {
                    BoundaryDirection::AsyncToRt => {
                        input_bridges.insert(edge.sink, bridge);
                    }
                    BoundaryDirection::RtToAsync => {
                        output_bridges.insert(edge.source, bridge);
                    }
                }
            }
        }

        // Create driver trigger (the data thread waits on this each cycle)
        let driver_trigger = Arc::new(EventFd::new()?);

        // Spawn the data thread
        let rt_handle = spawn_data_thread(
            "parallax-rt-0".to_string(),
            self.config.rt.clone(),
            scheduler.processing_order().to_vec(),
            scheduler.activations().clone(),
            rt_elements,
            input_bridges,
            output_bridges,
            downstream_map,
            driver_trigger.clone(),
        )?;

        // Spawn a driver task that triggers the RT thread periodically
        let driver_period = self
            .config
            .driver
            .as_ref()
            .map(|d| d.period)
            .unwrap_or(std::time::Duration::from_millis(5));

        let driver_task = tokio::spawn(async move {
            let mut interval = tokio::time::interval(driver_period);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                interval.tick().await;
                if let Err(e) = driver_trigger.notify() {
                    tracing::error!("driver trigger notify error: {}", e);
                    return Err(Error::Io(std::io::Error::other(format!(
                        "driver trigger: {e}"
                    ))));
                }
            }
            #[allow(unreachable_code)]
            Ok(())
        });
        // NOTE: driver_task is NOT pushed to `tasks` because it runs indefinitely.
        // It is stored in PipelineHandle.rt_driver_task and aborted on shutdown.

        let rt_handles = vec![rt_handle];

        Ok((tasks, rt_handles, bridges, Some(driver_task)))
    }

    /// How many buffers the graph downstream of `node_id` can hold at once.
    ///
    /// Elements that allocate their own output buffers need an arena at least
    /// this big, or they run out of slots the moment a consumer falls behind —
    /// which used to kill the pipeline. Only the executor knows the number:
    /// link capacity is its configuration.
    ///
    /// **Per pad it is the maximum, not the sum.** Fan-out clones a `Buffer`,
    /// and a clone is a refcount bump on the same slot, so three branches each
    /// holding the same buffer pin one slot between them. The producer stalls on
    /// whichever `Block` branch fills first, so the deepest link bounds the pad.
    /// Summing would over-allocate by up to N×.
    ///
    /// **Across pads it is the sum**, because separate src pads (a demuxer's)
    /// carry genuinely different buffers.
    ///
    /// A bridged edge contributes `RtConfig::bridge_capacity` the same way — the
    /// bridge is a queue like any other.
    fn output_slot_budget(
        &self,
        pipeline: &Pipeline,
        node_id: NodeId,
        output_bridges: usize,
        holds: &HoldSnapshot,
    ) -> OutputBudget {
        let mut memo = HashMap::new();
        let mut downstream_capacity = self.downstream_capacity(pipeline, node_id, holds, &mut memo);
        if output_bridges > 0 {
            downstream_capacity =
                downstream_capacity.saturating_add(self.config.rt.bridge_capacity);
        }

        OutputBudget::new(downstream_capacity, defaults::IN_FLIGHT_MARGIN)
    }

    /// The per-link hold below `node_id`: channel capacity, plus what the
    /// consumer retains (#189), plus — through every consumer that may
    /// *forward* the buffer (`passthrough()`) — the one it holds while it
    /// waits to send, and that consumer's own downstream capacity, because a
    /// forwarded buffer keeps pinning this node's slot across the
    /// passthrough element's links too. Memoized; the pre-seeded 0 also
    /// terminates on a (never valid) cyclic graph.
    ///
    /// The hand is counted per forwarding hop because
    /// [`IN_FLIGHT_MARGIN`](defaults::IN_FLIGHT_MARGIN) counts one
    /// consumer's: down a chain of forwarders, a full chain holds a buffer
    /// in the hand of every element in it. Four hops was where the margin
    /// ran out — the player's audio tail — and a producer that finds no
    /// slot does not wait on its full link, it sheds (#360).
    fn downstream_capacity(
        &self,
        pipeline: &Pipeline,
        node_id: NodeId,
        holds: &HoldSnapshot,
        memo: &mut HashMap<NodeId, usize>,
    ) -> usize {
        if let Some(&known) = memo.get(&node_id) {
            return known;
        }
        memo.insert(node_id, 0);

        let mut per_pad: HashMap<String, usize> = HashMap::new();
        for (child_id, link) in pipeline.children(node_id) {
            let mut hold = link
                .capacity
                .unwrap_or(self.config.channel_capacity)
                .saturating_add(holds.retained.get(&child_id).copied().unwrap_or(0));
            if holds.passthrough.contains(&child_id) {
                hold = hold
                    .saturating_add(1)
                    .saturating_add(self.downstream_capacity(pipeline, child_id, holds, memo));
            }
            let deepest = per_pad.entry(link.src_pad.clone()).or_insert(0);
            *deepest = (*deepest).max(hold);
        }

        let total: usize = per_pad.values().sum();
        memo.insert(node_id, total);
        total
    }

    /// Build channel network recursively.
    /// Materialize one link into a channel pair + optional flow monitor.
    ///
    /// `DropOldest` links get the leaky (evicting) channel; everything else
    /// uses tokio mpsc. This pairing is what `send_buffer`'s dispatch relies
    /// on.
    fn make_link_channel(
        &self,
        link: &crate::pipeline::Link,
    ) -> (BranchTx, BranchRx, Option<Arc<LinkFlowMonitor>>) {
        // `.max(1)`: tokio panics on a zero-capacity channel where
        // kanal made a rendezvous channel, and both
        // `link_pads_full(.., Some(0))`
        // and `with_channel_capacity(0)` are public. Clamping here also
        // keeps `WaterMarks::from_capacity` off a degenerate 0/0 band.
        let capacity = link.capacity.unwrap_or(self.config.channel_capacity).max(1);
        let (tx, rx) = if link.policy == LinkPolicy::DropOldest {
            let (tx, rx) = crate::pipeline::leaky::channel::<Message>(capacity);
            (BranchTx::Leaky(tx), BranchRx::Leaky(rx))
        } else {
            let (tx, rx) = message_channel::<Message>(capacity);
            (BranchTx::Mpsc(tx), BranchRx::Mpsc(rx))
        };
        let flow = link.flow_state.as_ref().map(|state| {
            let marks = link
                .watermarks
                .unwrap_or_else(|| WaterMarks::from_capacity(capacity));
            Arc::new(LinkFlowMonitor::new(marks, state.clone()))
        });
        (tx, rx, flow)
    }

    fn build_channels(&self, pipeline: &Pipeline, node_id: NodeId, network: &mut ChannelNetwork) {
        for (child_id, link) in pipeline.children(node_id) {
            if !network.has_channel(node_id, &link.src_pad, child_id, &link.sink_pad) {
                let (tx, rx, flow) = self.make_link_channel(link);
                network.add_channel(
                    node_id,
                    link.src_pad.clone(),
                    child_id,
                    link.sink_pad.clone(),
                    tx,
                    rx,
                    link.policy,
                    node_name(pipeline, child_id),
                    flow,
                    link.order,
                );
            }
            self.build_channels(pipeline, child_id, network);
        }
    }

    /// Build channels for async portion only.
    fn build_channels_for_async(
        &self,
        pipeline: &Pipeline,
        node_id: NodeId,
        async_set: &std::collections::HashSet<NodeId>,
        partition: &GraphPartition,
        _scheduler: &RtScheduler,
        network: &mut ChannelNetwork,
    ) {
        for (child_id, link) in pipeline.children(node_id) {
            let is_boundary = partition
                .boundary_edges
                .iter()
                .any(|e| e.source == node_id && e.sink == child_id);

            if is_boundary {
                // Bridge handles this. The bridge is a bare SPSC ring with no
                // policy hook, so a non-default LinkPolicy is silently a Block
                // here — worth a trace when someone asked for lossy.
                if link.policy != LinkPolicy::Block {
                    tracing::debug!(
                        "boundary edge {:?} -> {:?} is bridged; LinkPolicy::{:?} does not apply",
                        node_id,
                        child_id,
                        link.policy
                    );
                }
                continue;
            }

            if async_set.contains(&child_id) {
                if !network.has_channel(node_id, &link.src_pad, child_id, &link.sink_pad) {
                    let (tx, rx, flow) = self.make_link_channel(link);
                    network.add_channel(
                        node_id,
                        link.src_pad.clone(),
                        child_id,
                        link.sink_pad.clone(),
                        tx,
                        rx,
                        link.policy,
                        node_name(pipeline, child_id),
                        flow,
                        link.order,
                    );
                }
                self.build_channels_for_async(
                    pipeline, child_id, async_set, partition, _scheduler, network,
                );
            }
        }
    }

    /// Spawn tasks for all nodes.
    #[allow(clippy::too_many_arguments)]
    fn spawn_tasks(
        &self,
        pipeline: &mut Pipeline,
        mut channels: ChannelNetwork,
        clock_info: Option<&(Arc<dyn Clock>, crate::pipeline::SyncHandle)>,
        events: &EventSender,
        stop: &Arc<AtomicBool>,
        outcome: &Arc<TerminalOutcome>,
        runtime: &mut RuntimeControls,
    ) -> Result<Vec<JoinHandle<Result<()>>>> {
        let mut tasks = Vec::new();

        let node_ids: Vec<NodeId> = pipeline
            .sources()
            .into_iter()
            .chain(self.collect_reachable(pipeline))
            .collect();

        let mut seen = std::collections::HashSet::new();
        let node_ids: Vec<NodeId> = node_ids.into_iter().filter(|id| seen.insert(*id)).collect();

        // #163: one unbounded upstream inbox per node, created up front so
        // each task can be handed its parents' senders at spawn.
        let mut inbox_tx: HashMap<NodeId, tokio::sync::mpsc::UnboundedSender<Event>> =
            HashMap::new();
        let mut inbox_rx: HashMap<NodeId, tokio::sync::mpsc::UnboundedReceiver<Event>> =
            HashMap::new();
        for &node_id in &node_ids {
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Event>();
            inbox_tx.insert(node_id, tx);
            inbox_rx.insert(node_id, rx);
        }
        // #391: one line per node in the seek ledger, with its parents by
        // line — the same parents its inbox forwards to.
        let line: HashMap<NodeId, usize> = node_ids
            .iter()
            .enumerate()
            .map(|(i, id)| (*id, i))
            .collect();
        let ledger = SeekLedger::new(
            node_ids
                .iter()
                .map(|id| {
                    pipeline
                        .parents(*id)
                        .into_iter()
                        .filter_map(|(pid, _)| line.get(&pid).copied())
                        .collect()
                })
                .collect(),
        );

        for node_id in node_ids {
            let parents: Vec<(String, tokio::sync::mpsc::UnboundedSender<Event>)> = pipeline
                .parents(node_id)
                .into_iter()
                .filter_map(|(pid, _)| {
                    inbox_tx
                        .get(&pid)
                        .map(|tx| (node_name(pipeline, pid), tx.clone()))
                })
                .collect();
            let upstream = Some((
                inbox_tx[&node_id].clone(),
                UpstreamHop {
                    rx: inbox_rx.remove(&node_id).expect("inbox created above"),
                    parents,
                    marker: Some(ledger.marker(line[&node_id])),
                },
            ));
            let task = self.spawn_node_task(
                pipeline,
                node_id,
                &mut channels,
                upstream,
                clock_info,
                events,
                stop,
                outcome,
                runtime,
            )?;
            tasks.push(task);
        }

        Ok(tasks)
    }

    /// Spawn tasks for async partition only.
    #[allow(clippy::too_many_arguments)]
    fn spawn_tasks_for_partition(
        &self,
        pipeline: &mut Pipeline,
        partition: &GraphPartition,
        mut channels: ChannelNetwork,
        scheduler: &RtScheduler,
        clock_info: Option<&(Arc<dyn Clock>, crate::pipeline::SyncHandle)>,
        events: &EventSender,
        stop: &Arc<AtomicBool>,
        outcome: &Arc<TerminalOutcome>,
        runtime: &mut RuntimeControls,
    ) -> Result<Vec<JoinHandle<Result<()>>>> {
        let mut tasks = Vec::new();

        for &node_id in &partition.async_nodes {
            let output_bridges: Vec<_> = partition
                .boundary_edges
                .iter()
                .filter(|e| e.source == node_id && e.direction == BoundaryDirection::AsyncToRt)
                .filter_map(|e| scheduler.get_bridge(e.source, e.sink))
                .collect();

            let input_bridges: Vec<_> = partition
                .boundary_edges
                .iter()
                .filter(|e| e.sink == node_id && e.direction == BoundaryDirection::RtToAsync)
                .filter_map(|e| scheduler.get_bridge(e.source, e.sink))
                .collect();

            // Hybrid mode keeps the legacy direct-to-source dispatch: RT
            // segments carry no events, so hop routing cannot traverse them.
            let task = self.spawn_node_task_with_bridges(
                pipeline,
                node_id,
                None,
                &mut channels,
                output_bridges,
                input_bridges,
                clock_info,
                events,
                stop,
                outcome,
                runtime,
            )?;
            tasks.push(task);
        }

        Ok(tasks)
    }

    /// Spawn a task for a single node.
    #[allow(clippy::too_many_arguments)]
    fn spawn_node_task(
        &self,
        pipeline: &mut Pipeline,
        node_id: NodeId,
        channels: &mut ChannelNetwork,
        upstream: Option<(tokio::sync::mpsc::UnboundedSender<Event>, UpstreamHop)>,
        clock_info: Option<&(Arc<dyn Clock>, crate::pipeline::SyncHandle)>,
        events: &EventSender,
        stop: &Arc<AtomicBool>,
        outcome: &Arc<TerminalOutcome>,
        runtime: &mut RuntimeControls,
    ) -> Result<JoinHandle<Result<()>>> {
        self.spawn_node_task_with_bridges(
            pipeline,
            node_id,
            upstream,
            channels,
            Vec::new(),
            Vec::new(),
            clock_info,
            events,
            stop,
            outcome,
            runtime,
        )
    }

    /// Spawn a task with optional bridges.
    #[allow(clippy::too_many_arguments)]
    fn spawn_node_task_with_bridges(
        &self,
        pipeline: &mut Pipeline,
        node_id: NodeId,
        upstream: Option<(tokio::sync::mpsc::UnboundedSender<Event>, UpstreamHop)>,
        channels: &mut ChannelNetwork,
        output_bridges: Vec<Arc<AsyncRtBridge>>,
        input_bridges: Vec<Arc<AsyncRtBridge>>,
        clock_info: Option<&(Arc<dyn Clock>, crate::pipeline::SyncHandle)>,
        events: &EventSender,
        stop: &Arc<AtomicBool>,
        outcome: &Arc<TerminalOutcome>,
        runtime: &mut RuntimeControls,
    ) -> Result<JoinHandle<Result<()>>> {
        // Before `get_node_mut` borrows the pipeline mutably: `children()` needs
        // it shared.
        let budget =
            self.output_slot_budget(pipeline, node_id, output_bridges.len(), &runtime.holds);

        let node = pipeline
            .get_node_mut(node_id)
            .ok_or_else(|| Error::Pipeline("node not found".into()))?;

        let element_type = node.element_type();
        let node_name = node.name().to_string();

        let mut element = node
            .take_element()
            .ok_or_else(|| Error::Pipeline(format!("element '{}' already taken", node_name)))?;

        // Hand every element the pipeline clock, exactly as `set_bus` below
        // does. This used to be gated on `ElementType::Source`, which meant a
        // sink could not see the clock at all — and so could not schedule
        // presentation against running time (#65). The trait method defaults
        // to a no-op, so element types that ignore the clock are unaffected.
        if let Some((clock, sync)) = clock_info {
            element.set_clock(clock.clone(), sync.for_node(node_id.index()));
        }

        // Set bus handle so elements can post messages
        element.set_bus(pipeline.bus_handle().for_element(&node_name));

        // Tell the element how much the graph below it can hold, so it can size
        // its output arena before the first frame builds it.
        element.set_output_budget(budget);

        // #145: what memory the downstream link negotiated, so a
        // dmabuf-capable source only emits dmabuf when the consumer wants
        // it. None (no negotiation ran) leaves the safe CPU default.
        if let Some(memory) = pipeline.node_output_memory_type(node_id) {
            element.set_negotiated_memory(memory);
        }

        // Snapshotted here for the same reason `is_seekable` is: after spawn
        // the element has moved into its task. Collected from every node, not
        // just sources — the point is exactly the mid-graph translator.
        runtime.translations.extend(element.seek_translations());

        // Take the channels this element type actually needs, inside the match.
        //
        // These used to be hoisted out of the match, which quietly broke both
        // N-ary element types: `take_inputs`/`take_outputs` *drain* the maps
        // (they are `take_*_by_pad().into_values().flatten()`), so by the time
        // the Muxer arm called `take_inputs_by_pad` it got an empty map and the
        // muxer received no inputs at all — likewise the Demuxer arm's
        // `take_outputs_by_pad`. Muxers and demuxers added through
        // `add_muxer`/`add_demuxer` therefore never moved a single buffer.
        let events_clone = events.clone();
        let probes = pipeline.probe_registry().clone();
        let tracers = pipeline.tracer_registry().clone();
        // Claimed here, on this thread, and *not* inside the task body:
        // `tokio::spawn` returns before the future is first polled, so a guard
        // built in there would leave the live count at the seed and let
        // `start()` declare EOS before any element had run.
        let share = TaskGuard::new(outcome, &node_name);

        let task = match element_type {
            ElementType::Source => {
                // The source's upstream inbox doubles as its control
                // channel; hybrid mode (no hop) falls back to a private
                // bounded channel with no parents — identical semantics.
                let (own_tx, hop) = match upstream {
                    Some((tx, hop)) => (tx, hop),
                    None => {
                        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Event>();
                        (
                            tx,
                            UpstreamHop {
                                rx,
                                parents: Vec::new(),
                                marker: None,
                            },
                        )
                    }
                };
                let bus = pipeline.bus_handle().for_element(&node_name);
                // Snapshotted here, while the element is still in hand —
                // after spawn it has moved into its task.
                let seekable = element.is_seekable();
                runtime.controls.push(SourceControl {
                    name: node_name.clone(),
                    tx: own_tx,
                    seekable,
                    duration: element.source_query_duration(),
                });
                spawn_source_task(
                    node_name,
                    node_id,
                    element,
                    channels.take_outputs(node_id),
                    output_bridges,
                    events_clone,
                    probes,
                    tracers,
                    stop.clone(),
                    hop,
                    runtime.pause_rx.clone(),
                    channels.epoch_cell(node_id),
                    bus,
                    seekable,
                    share,
                )
            }
            ElementType::Sink => {
                // #163: sinks are the upstream-event entry points — register
                // this sink's inbox with the handle.
                let hop = upstream.map(|(own_tx, hop)| {
                    runtime.upstream_entries.push((node_name.clone(), own_tx));
                    hop
                });
                let bus = pipeline.bus_handle().for_element(&node_name);
                spawn_sink_task(
                    node_name,
                    node_id,
                    element,
                    channels.take_inputs(node_id),
                    input_bridges,
                    events_clone,
                    probes,
                    tracers,
                    runtime.position.clone(),
                    channels.epoch_cell(node_id),
                    runtime.pause_rx.clone(),
                    hop,
                    bus,
                    ShedTracker::new(self.config.shed_fatal_after),
                    self.config.finish_timeout,
                    share,
                )
            }
            ElementType::Transform => {
                let bus = pipeline.bus_handle().for_element(&node_name);
                spawn_transform_task(
                    node_name,
                    node_id,
                    element,
                    channels.take_inputs(node_id),
                    channels.take_outputs(node_id),
                    input_bridges,
                    output_bridges,
                    events_clone,
                    probes,
                    tracers,
                    ShedTracker::new(self.config.shed_fatal_after),
                    channels.epoch_cell(node_id),
                    upstream.map(|(_, hop)| hop),
                    bus,
                    share,
                )
            }
            ElementType::Demuxer => {
                // Inputs flattened (one sink pad), outputs kept per pad — that
                // is the whole point of a demuxer.
                let inputs = channels.take_inputs(node_id);
                let outputs_by_pad = channels.take_outputs_by_pad(node_id);
                // A source-style demuxer (no input links) is a source in every
                // sense, including runtime control: its inbox is registered as
                // a SourceControl so PipelineHandle::seek reaches
                // Demuxer::handle_upstream_event. A fed demuxer keeps its
                // inbox as a mid-graph hop (#163).
                let source_style = inputs.is_empty();
                let seekable = element.is_seekable();
                let hop = if source_style {
                    let (own_tx, hop) = match upstream {
                        Some((tx, hop)) => (tx, hop),
                        None => {
                            let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Event>();
                            (
                                tx,
                                UpstreamHop {
                                    rx,
                                    parents: Vec::new(),
                                    marker: None,
                                },
                            )
                        }
                    };
                    runtime.controls.push(SourceControl {
                        name: node_name.clone(),
                        tx: own_tx,
                        seekable,
                        duration: element.source_query_duration(),
                    });
                    Some(hop)
                } else {
                    upstream.map(|(_, hop)| hop)
                };
                let bus = pipeline.bus_handle().for_element(&node_name);
                spawn_demuxer_task(
                    node_name,
                    node_id,
                    element,
                    inputs,
                    outputs_by_pad,
                    events_clone,
                    probes,
                    tracers,
                    stop.clone(),
                    hop,
                    channels.epoch_cell(node_id),
                    runtime.pause_rx.clone(),
                    bus,
                    source_style && seekable,
                    share,
                )
            }
            ElementType::Muxer => {
                // Mirror image: inputs per pad, outputs flattened.
                let inputs_by_pad = channels.take_inputs_by_pad(node_id);
                let outputs = channels.take_outputs(node_id);
                let bus = pipeline.bus_handle().for_element(&node_name);
                // Resolved here rather than in the task: a link to a pad the
                // muxer does not have is a graph error, and `start()` is the
                // last place that can still return one (#351).
                let inputs = MuxInputs::resolve(&node_name, &element.mux_pads(), inputs_by_pad)?;
                spawn_muxer_task(
                    node_name,
                    node_id,
                    element,
                    inputs,
                    outputs,
                    events_clone,
                    probes,
                    tracers,
                    channels.epoch_cell(node_id),
                    upstream.map(|(_, hop)| hop),
                    bus,
                    share,
                )
            }
        };

        Ok(task)
    }

    /// Collect reachable nodes from sources.
    fn collect_reachable(&self, pipeline: &Pipeline) -> Vec<NodeId> {
        let mut result = Vec::new();
        let mut visited = std::collections::HashSet::new();

        for src in pipeline.sources() {
            self.collect_from(pipeline, src, &mut result, &mut visited);
        }

        result
    }

    fn collect_from(
        &self,
        pipeline: &Pipeline,
        node_id: NodeId,
        result: &mut Vec<NodeId>,
        visited: &mut std::collections::HashSet<NodeId>,
    ) {
        if !visited.insert(node_id) {
            return;
        }

        for (child_id, _) in pipeline.children(node_id) {
            result.push(child_id);
            self.collect_from(pipeline, child_id, result, visited);
        }
    }
}

impl Default for Executor {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Internal Types
// ============================================================================

/// Bookkeeping for buffers shed because an element's output arena was full.
///
/// [`Error::PoolExhausted`] is the one error the executor does not treat as
/// fatal. An arena runs dry when downstream is holding more buffers than the
/// budget anticipated — an application sitting on everything it pulled, a deep
/// queue — and for a live pipeline the right answer is to drop a buffer and keep
/// going, not to tear the graph down. Frames are recoverable; a dead capture
/// session is not.
///
/// It still has to be *visible*, or a pipeline silently delivering half its
/// frames looks healthy. Every shed increments the drop tracer and the
/// `parallax_buffers_dropped` metric; the log is rate-limited to the 1st, 10th,
/// 100th... consecutive shed, because the failure mode is high-frequency by
/// nature and a per-frame warning would bury everything else.
struct ShedTracker {
    consecutive: u64,
    total: u64,
    fatal_after: Option<u64>,
}

impl ShedTracker {
    fn new(fatal_after: Option<u64>) -> Self {
        Self {
            consecutive: 0,
            total: 0,
            fatal_after,
        }
    }

    /// Record one shed buffer. `Err` means the configured limit was reached and
    /// the caller should fail the task after all.
    fn record(&mut self, name: &str, tracers: &TracerRegistry) -> Result<()> {
        self.consecutive += 1;
        self.total += 1;

        tracers.notify_drop(name);
        crate::observability::record_buffer_dropped("pipeline", name);

        if is_power_of_ten(self.consecutive) {
            tracing::warn!(
                "{name}: output arena exhausted, shedding buffers ({} in a row, {} total) — \
                 downstream is holding more than the link capacity accounts for",
                self.consecutive,
                self.total,
            );
        }

        match self.fatal_after {
            Some(limit) if self.consecutive >= limit => Err(Error::Element(format!(
                "{name}: shed {} buffers in a row (shed_fatal_after = {limit})",
                self.consecutive
            ))),
            _ => Ok(()),
        }
    }

    /// A buffer got through: the burst is over.
    fn reset(&mut self) {
        self.consecutive = 0;
    }
}

/// `1, 10, 100, ...` — the rate-limit ladder for shed warnings.
fn is_power_of_ten(mut n: u64) -> bool {
    if n == 0 {
        return false;
    }
    while n.is_multiple_of(10) {
        n /= 10;
    }
    n == 1
}

#[derive(Debug)]
#[allow(clippy::large_enum_variant)] // Intentional: avoid heap allocation on hot path
enum Message {
    /// A buffer, stamped with its producer's flush epoch at production time.
    ///
    /// The epoch is what makes a flushing seek actually flush (#157): after
    /// the element repositions, the seek handler raises **its own node's**
    /// epoch cell to the seek's epoch (`fetch_max` — idempotent across the
    /// sources handling one seek, #162; per-node since #163 phase C), so
    /// every buffer that producer stamped before the seek tests stale.
    /// Consumers judge staleness against the cell of the branch the buffer
    /// arrived on and fold the observed epoch into their own cell
    /// ([`InputBranch::is_stale`]), so the shed propagates hop-by-hop at
    /// receive speed strictly along the seek's path — the queued backlog
    /// that used to play out as ~2.5 s of pre-seek audio drains in
    /// microseconds, while an innocent sibling chain's in-flight buffers
    /// are left alone. FIFO ordering between buffers and events is
    /// untouched.
    Buffer(Buffer, u64),
    Eos,
    /// An upstream element failed. Terminal, and never accompanied by an `Eos`
    /// — sending both invites the receiver to record whichever arrives second
    /// as the reason the stream ended.
    Error(StreamError),
    /// A non-terminal in-band event (FlushStart/FlushStop/Segment/...).
    ///
    /// `Eos` and `Error` keep their own variants — they are terminal and every
    /// receive loop exits on them, which an `Event` arm must never do. Events
    /// occupy channel slots between buffers, so their ordering relative to
    /// buffers on a link is FIFO-exact.
    Event(Event),
}

type ChannelKey = (NodeId, String, NodeId, String);

/// The sending half of a link channel: tokio mpsc for `Block`/`DropNewest`
/// links, the drop-oldest [`leaky`] channel for `DropOldest` ones (tokio's
/// `Sender` cannot evict a queued message, so that policy needs its own
/// primitive). Paired with [`BranchRx`] by construction in `build_channels`.
#[derive(Clone)]
enum BranchTx {
    Mpsc(MsgSender<Message>),
    Leaky(crate::pipeline::leaky::LeakySender<Message>),
}

/// The receiving half matching [`BranchTx`].
enum BranchRx {
    Mpsc(MsgReceiver<Message>),
    Leaky(crate::pipeline::leaky::LeakyReceiver<Message>),
}

impl BranchRx {
    /// Queued messages, for flow-monitor sampling.
    fn len(&self) -> usize {
        match self {
            BranchRx::Mpsc(rx) => rx.len(),
            BranchRx::Leaky(rx) => rx.len(),
        }
    }
}

/// One downstream branch of a src-pad, with the policy of the link that made it.
///
/// The old code flattened a pad's outputs to a bare `Vec<AsyncSender>`, which
/// threw away *which branch is which* — and with it any chance of treating a
/// slow branch differently from a fast one.
#[derive(Clone)]
struct OutputBranch {
    tx: BranchTx,
    policy: LinkPolicy,
    /// Name of the element on the far end, for drop reporting.
    sink_name: String,
    /// Flow monitor for this link (`Pipeline::monitor_link`), fed the
    /// channel occupancy after every send. The receive side samples too —
    /// a gated source stops sending, so sender-only sampling would never
    /// observe the drain that flips the signal back to Ready.
    flow: Option<Arc<LinkFlowMonitor>>,
}

impl OutputBranch {
    /// Queued messages on this link.
    ///
    /// tokio's `Sender` has no `len()`; `max_capacity - capacity` is exact
    /// here because nothing in this file calls `reserve()`, and it can never
    /// exceed the capacity. The leaky sender tracks its length directly.
    #[inline]
    fn occupancy(&self) -> usize {
        match &self.tx {
            BranchTx::Mpsc(tx) => tx.max_capacity() - tx.capacity(),
            BranchTx::Leaky(tx) => tx.len(),
        }
    }

    /// Send a buffer, honouring the link policy.
    ///
    /// Returns `false` once the branch's receiver is gone, which is what lets
    /// a producer stop instead of spinning: a source feeding a sink that had
    /// died used to run at 100% CPU into a closed channel (#85,
    /// `tests/no_hang_on_error.rs`). A **full** channel is not that — under
    /// the lossy policies the buffer (incoming or oldest-queued) is shed and
    /// the branch stays live.
    ///
    /// NOTE: `send().await` must never appear as a `select!` branch. tokio
    /// guarantees the message was not *sent* if the future is cancelled, but
    /// the message is *dropped*. Nothing here sends inside a select; keep it
    /// that way.
    async fn send_buffer(&self, buffer: Buffer, epoch: u64, tracers: &TracerRegistry) -> bool {
        let msg = Message::Buffer(buffer, epoch);
        let sent = match (&self.tx, self.policy) {
            (BranchTx::Mpsc(tx), LinkPolicy::Block) => tx.send(msg).await.is_ok(),
            (BranchTx::Mpsc(tx), LinkPolicy::DropNewest) => match tx.try_send(msg) {
                Ok(()) => true,
                Err(TrySendError::Full(_)) => {
                    self.record_drop(tracers);
                    true
                }
                Err(TrySendError::Closed(_)) => false,
            },
            (BranchTx::Leaky(tx), _) => {
                use crate::pipeline::leaky::LossyPush;
                match tx.send_lossy(msg) {
                    LossyPush::Sent => true,
                    LossyPush::SentEvictedOldest(_old) => {
                        self.record_drop(tracers);
                        true
                    }
                    LossyPush::Closed(_) => false,
                }
            }
            (BranchTx::Mpsc(_), LinkPolicy::DropOldest) => {
                unreachable!("build_channels pairs DropOldest links with a leaky channel")
            }
        };
        if let Some(flow) = &self.flow {
            flow.update(self.occupancy());
        }
        // The lossy paths never suspend: try_send and send_lossy are
        // synchronous, so a producer whose buffers are always accepted (or
        // shed) would never yield — and a consumer task woken by these sends
        // lands in this worker's non-stealable LIFO slot, where a
        // never-yielding producer starves it forever (the AppSink lesson,
        // gotcha 15). Block links get this for free: tokio's mpsc send
        // participates in the coop budget even when it returns Ready.
        // `consume_budget` charges the same budget here, forcing a yield
        // every ~128 sends instead of every send.
        if self.policy != LinkPolicy::Block {
            tokio::task::coop::consume_budget().await;
        }
        sent
    }

    /// Report one shed buffer on this link.
    ///
    /// Policy drops are expected steady-state behaviour of a deliberately
    /// lossy branch — a tracer notification and a metric, not a warning
    /// ladder like the arena-exhaustion sheds.
    fn record_drop(&self, tracers: &TracerRegistry) {
        tracers.notify_drop(&self.sink_name);
        crate::observability::record_buffer_dropped("pipeline", &self.sink_name);
    }

    /// Send a control message (EOS / in-band event / terminal error),
    /// **always delivered** whatever the link policy.
    ///
    /// Mpsc links block for room; the leaky channel enqueues past capacity
    /// without blocking (control is rare and bounded). Either way a lossy
    /// policy never sheds control — a dropped FlushStop or EOS wedges the
    /// subtree below it forever.
    async fn send_control(&self, msg: Message) -> bool {
        match &self.tx {
            BranchTx::Mpsc(tx) => tx.send(msg).await.is_ok(),
            BranchTx::Leaky(tx) => tx.send_control(msg),
        }
    }
}

/// One upstream branch of a sink-pad: the receiving end of a link's channel,
/// plus that link's flow monitor. `recv`/`try_recv` sample occupancy after
/// every receive, which is the half of the monitoring that observes drains.
struct InputBranch {
    rx: BranchRx,
    flow: Option<Arc<LinkFlowMonitor>>,
    /// The producing node's flush-epoch cell (#163 phase C): staleness is
    /// judged against the producer that stamped the buffer, not a
    /// pipeline-wide counter — a seek on one chain cannot shed an innocent
    /// sibling chain's in-flight buffers.
    producer_epoch: Arc<AtomicU64>,
    /// Where this link falls in the order the pipeline's links were made
    /// ([`Link::order`]). The channel network is built by walking the graph
    /// from the sources, so the order of a node's branches is the order its
    /// *parents were visited* — which says nothing about which link the
    /// application made first. A muxer's positional inputs are assigned by
    /// this instead (#351).
    link_order: u64,
}

impl InputBranch {
    /// Whether a buffer stamped `stamp` predates its producer's current
    /// flush epoch (#157, scoped per branch by #163 phase C).
    ///
    /// Folds the producer's epoch into the consumer's own cell (`own`), so
    /// a mid-stream bump propagates downstream edge-by-edge at receive
    /// speed — that is what sheds the *next* hop's backlog before the
    /// in-band flush trio can get there. `Acquire` pairs with the seek
    /// handler's `fetch_max(AcqRel)`.
    fn is_stale(&self, stamp: u64, own: &AtomicU64) -> bool {
        let current = self.producer_epoch.load(Ordering::Acquire);
        if current > own.load(Ordering::Relaxed) {
            own.fetch_max(current, Ordering::AcqRel);
        }
        stamp < current
    }

    /// Poll for one message; `Ready(None)` once every sender is gone.
    ///
    /// **Cancel-safe, and it must stay that way.** Both channel kinds
    /// guarantee that an abandoned poll consumed no message (tokio documents
    /// `poll_recv`; the leaky receiver pops synchronously in the returning
    /// poll), which is what lets the consuming loops below race this against
    /// their upstream inbox in a plain `select!`, and the muxer drive many
    /// branches through one fair-poll future (#181). Anything stashed across
    /// polls would be lost when a select loser is dropped.
    ///
    /// Samples the flow monitor on every `Ready`, the receive-side half of
    /// link monitoring (the half that observes drains).
    fn poll_recv(&mut self, cx: &mut std::task::Context<'_>) -> std::task::Poll<Option<Message>> {
        let msg = match &mut self.rx {
            BranchRx::Mpsc(rx) => std::task::ready!(rx.poll_recv(cx)),
            BranchRx::Leaky(rx) => std::task::ready!(rx.poll_recv(cx)),
        };
        if let Some(flow) = &self.flow {
            flow.update(self.rx.len());
        }
        std::task::Poll::Ready(msg)
    }

    /// Receive one message; `None` once every sender is gone. Cancel-safe:
    /// see [`poll_recv`](Self::poll_recv), which this wraps.
    async fn recv(&mut self) -> Option<Message> {
        std::future::poll_fn(|cx| self.poll_recv(cx)).await
    }

    /// Non-blocking receive, for the sink's paused drain.
    fn try_recv(&mut self) -> std::result::Result<Message, TryRecvError> {
        let msg = match &mut self.rx {
            BranchRx::Mpsc(rx) => rx.try_recv(),
            BranchRx::Leaky(rx) => rx.try_recv(),
        };
        if let Some(flow) = &self.flow {
            flow.update(self.rx.len());
        }
        msg
    }
}

/// The muxer's input set: a rotating fair poll over every input branch.
///
/// Replaces the `FuturesUnordered` + re-armed `recv_one` scheme, whose
/// re-push allocated one `Arc<Task>` per received message per branch — the
/// last per-buffer heap allocation on the executor's data path (#181).
/// `next_msg` polls the branches round-robin starting one past the last
/// winner (so a chatty input cannot starve the others) and allocates
/// nothing in steady state.
///
/// Cancel-safe as a `select!` branch: a message is consumed only in the
/// poll that returns it, and the receivers live *here* — owned by the loop,
/// not the dropped future — so losing the select loses nothing. A waker
/// left registered by an abandoned poll can only re-wake this same task.
struct MuxInputs {
    /// Live branches, each with the muxer pad its link resolved to (`None`
    /// for a muxer that declares no pads). Retired (swap_remove) on
    /// EOS/error/close; order across branches carries no guarantee, only
    /// per-branch FIFO does.
    branches: Vec<(Option<usize>, InputBranch)>,
    /// Fairness cursor: polling starts here.
    next: usize,
}

impl MuxInputs {
    /// Resolve every input link of a muxer to one of the pads it declared
    /// (#351).
    ///
    /// - A link whose sink pad **names** a declared pad goes to it.
    /// - Links on the default `"sink"` pad — what a plain
    ///   `pipeline.link(src, mux)` creates — take the pads no link named, in
    ///   link order.
    /// - Anything else is an error, here, at `start()`: a pad name the muxer
    ///   does not have, or more positional links than pads left. Both used to
    ///   surface as a failure on some later buffer, if at all.
    ///
    /// `pads` empty means the muxer does not tell its inputs apart; every
    /// branch resolves to `None` and is driven through plain `process`.
    fn resolve(
        node: &str,
        pads: &[String],
        inputs_by_pad: HashMap<String, Vec<InputBranch>>,
    ) -> Result<Self> {
        const DEFAULT_PAD: &str = "sink";

        if pads.is_empty() {
            let branches = inputs_by_pad
                .into_values()
                .flatten()
                .map(|rx| (None, rx))
                .collect();
            return Ok(Self { branches, next: 0 });
        }

        let pad_list = pads.join(", ");
        let mut claimed = vec![false; pads.len()];
        let mut branches = Vec::new();
        let mut positional = Vec::new();
        for (name, rxs) in inputs_by_pad {
            match pads.iter().position(|p| *p == name) {
                // One pad, one stream. Two links into the same named pad
                // would interleave two elementary streams on one track, and
                // the first to end would close the pad on the other.
                Some(_) if rxs.len() > 1 => {
                    return Err(Error::Pipeline(format!(
                        "muxer '{node}': {} inputs are linked to its sink pad '{name}' — \
                         a pad takes one (its pads: {pad_list})",
                        rxs.len()
                    )));
                }
                Some(index) => {
                    claimed[index] = true;
                    branches.extend(rxs.into_iter().map(|rx| (Some(index), rx)));
                }
                None if name == DEFAULT_PAD => positional = rxs,
                // `link_pads` refuses a pad the node does not have, so this
                // is unreachable through the public API today; it is the
                // backstop for a pad list that changed after the link.
                None => {
                    return Err(Error::Pipeline(format!(
                        "muxer '{node}' has no sink pad '{name}' (its pads: {pad_list})"
                    )));
                }
            }
        }

        // The order the links were *made*, not the order the graph walk
        // happened to reach their sources in.
        positional.sort_by_key(|rx| rx.link_order);
        let inputs = branches.len() + positional.len();
        let mut free = (0..pads.len()).filter(|i| !claimed[*i]);
        for rx in positional {
            let index = free.next().ok_or_else(|| {
                Error::Pipeline(format!(
                    "muxer '{node}' has {} sink pad(s) ({pad_list}) but {inputs} inputs \
                     are linked to it",
                    pads.len()
                ))
            })?;
            branches.push((Some(index), rx));
        }

        Ok(Self { branches, next: 0 })
    }

    fn len(&self) -> usize {
        self.branches.len()
    }

    /// The muxer pad branch `idx` feeds. Valid until that branch retires.
    fn pad(&self, idx: usize) -> Option<usize> {
        self.branches[idx].0
    }

    /// `Ready(Some((idx, msg)))` for one branch's message (`msg == None` =
    /// that branch closed); `Ready(None)` once every branch is retired.
    fn poll_next(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<(usize, Option<Message>)>> {
        if self.branches.is_empty() {
            return std::task::Poll::Ready(None);
        }
        let n = self.branches.len();
        for i in 0..n {
            let idx = (self.next + i) % n;
            if let std::task::Poll::Ready(msg) = self.branches[idx].1.poll_recv(cx) {
                self.next = (idx + 1) % n;
                return std::task::Poll::Ready(Some((idx, msg)));
            }
        }
        std::task::Poll::Pending
    }

    /// Per-branch staleness (#163 phase C): each input branch carries its
    /// own producer's epoch cell, so one input's seek cannot shed a quiet
    /// sibling's buffers. `idx` is valid at check time — only terminal
    /// messages retire a branch, never buffers.
    fn is_stale(&self, idx: usize, stamp: u64, own: &AtomicU64) -> bool {
        self.branches[idx].1.is_stale(stamp, own)
    }

    async fn next_msg(&mut self) -> Option<(usize, Option<Message>)> {
        std::future::poll_fn(|cx| self.poll_next(cx)).await
    }

    /// Retire a branch that ended (EOS, error, or closed channel).
    fn retire(&mut self, idx: usize) {
        self.branches.swap_remove(idx);
        if self.next >= self.branches.len() {
            self.next = 0;
        }
    }
}

/// Broadcast one buffer to every branch of a pad.
///
/// Blocking branches are awaited **concurrently**, not one after another: a
/// sequential loop makes each branch wait for the ones before it, which shows up
/// as latency skew between equal-speed branches. The single-output case — the
/// overwhelmingly common one — takes a direct await and allocates nothing.
/// Returns `false` when every branch's receiver has gone away, so the producer
/// can stop rather than spin. A pad with no branches at all counts as live.
async fn broadcast(
    branches: &[OutputBranch],
    buffer: Buffer,
    epoch: u64,
    tracers: &TracerRegistry,
) -> bool {
    match branches {
        [] => true,
        [only] => only.send_buffer(buffer, epoch, tracers).await,
        many => futures::future::join_all(
            many.iter()
                .map(|branch| branch.send_buffer(buffer.clone(), epoch, tracers)),
        )
        .await
        .into_iter()
        .any(|connected| connected),
    }
}

/// Send EOS to every branch, **always delivered** and **concurrently**.
///
/// A dropped EOS would leave the branch's sink waiting forever, so the lossy
/// policies do not apply to it. Only buffers are ever dropped.
///
/// Concurrently for the same reason [`broadcast`] fans buffers out that way,
/// and one sharper one: a sequential loop lets a branch that cannot accept
/// the message hold up a sibling that could. In an A/V graph that deadlocks
/// on teardown — the video sink waits on a clock the audio device provides,
/// its link fills, and the audio sink's EOS (the thing that would release
/// that clock) queues behind a send that can never complete. Each branch is
/// its own FIFO, so nothing is ordered across them anyway.
async fn broadcast_eos(branches: &[OutputBranch]) {
    broadcast_control(branches, || Message::Eos).await;
}

/// Send an in-band event to every branch, **always delivered**.
///
/// Events are control flow, not payload: a dropped FlushStop would leave the
/// branch's subtree discarding buffers forever, so the lossy policies do not
/// apply — same reasoning as [`broadcast_eos`], including why the fan-out is
/// concurrent. For the flush trio that also keeps the two branches of an A/V
/// graph from restarting at measurably different instants.
async fn broadcast_event(branches: &[OutputBranch], event: &Event) {
    broadcast_control(branches, || Message::Event(event.clone())).await;
}

impl OutputBranch {
    /// Complete once the consumer on this link has finished — dropped its
    /// receiver (#391).
    async fn closed(&self) {
        match &self.tx {
            BranchTx::Mpsc(tx) => tx.closed().await,
            BranchTx::Leaky(tx) => tx.closed().await,
        }
    }
}

/// Complete once every consumer on `branches` has finished.
///
/// What a task that has passed the end of the stream on waits for (#391):
/// until then a seek can still come up through it and a flush back down.
/// The sinks finish first, and each task that sees its consumers gone
/// finishes in turn, so the run winds down from the sinks up.
async fn downstream_gone(branches: &[OutputBranch]) {
    futures::future::join_all(branches.iter().map(OutputBranch::closed)).await;
}

/// The next upstream event, or never when there is no inbox. `None` when
/// the inbox closed: the caller stops listening to it.
async fn next_upstream(
    rx: &mut Option<tokio::sync::mpsc::UnboundedReceiver<Event>>,
) -> Option<Event> {
    match rx {
        Some(rx) => rx.recv().await,
        None => std::future::pending().await,
    }
}

/// Whether `event` can restart a producer that has reached its end (#391):
/// a flushing seek. Without a flush the end already sent downstream would
/// stand in front of whatever came next.
fn reopens(event: &Event) -> bool {
    matches!(event, Event::Seek(seek)
        if seek.flags.contains(crate::event::SeekFlags::FLUSH)
            && !seek.flags.contains(crate::event::SeekFlags::INSTANT_RATE_CHANGE))
}

/// A seek that reaches a producer after its end and cannot restart it: not
/// flushing, or the pipeline is stopping (#391). Answered in the ledger, so
/// no sink waits for it, and said on the bus, so nobody else does either.
fn refuse_after_end(
    name: &str,
    event: &Event,
    marker: Option<&SeekMarker>,
    last_seek_epoch: &mut u64,
    bus: &BusHandle,
    stopping: bool,
) {
    let Event::Seek(seek) = event else {
        return;
    };
    // A diamond delivers the same seek once per path; it is refused once.
    if seek.epoch() <= *last_seek_epoch {
        return;
    }
    *last_seek_epoch = seek.epoch();
    if let Some(marker) = marker {
        marker.record(seek.epoch(), Did::Ended);
    }
    let why = if stopping {
        "the pipeline is stopping"
    } else {
        "only a flushing seek restarts it"
    };
    bus.post_warning(
        format!(
            "'{name}' has reached the end of the stream; seek {} ignored: {why}",
            seek.seqnum()
        ),
        None,
    );
}

/// The shared fan-out behind [`broadcast_eos`] and [`broadcast_event`].
///
/// `message` is a factory rather than a value because `Message` is not
/// `Clone` — it carries a `Buffer` on the hot path and cloning it there would
/// be a refcount bump nobody asked for.
async fn broadcast_control(branches: &[OutputBranch], message: impl Fn() -> Message) {
    match branches {
        [] => {}
        [only] => {
            let _ = only.send_control(message()).await;
        }
        many => {
            futures::future::join_all(many.iter().map(|branch| branch.send_control(message())))
                .await;
        }
    }
}

/// Initial segment for a producing pad (#165): Time anchored at the first
/// buffer's PTS — so `position()` is honest for streams that start at t > 0
/// and the mapping matches the post-seek segment convention — or Bytes from
/// zero when the stream is untimestamped.
fn initial_segment_for(buffer: &Buffer) -> SegmentEvent {
    match buffer.metadata().pts.to_option() {
        Some(pts) => SegmentEvent::new_time(pts, None),
        None => SegmentEvent::new_bytes(0, None),
    }
}

/// Shape of the Time segments a fed demuxer re-anchors its pads with after
/// a seek it translated upstream (#165). Without it every re-anchor was a
/// bare `initial_segment_for` — rate 1.0, base 0 — so a fed demuxer dropped
/// trick-play rate entirely and non-flushing seeks lost their accumulated
/// base at the translation boundary. The shape is sticky: it describes the
/// output timeline until the next translated seek replaces it, so a later
/// unrelated re-anchor still carries the trick-play rate.
struct PadReanchor {
    rate: f64,
    base: i64,
    stop: Option<ClockTime>,
    /// The origin every pad re-anchors around, when the translated seek had
    /// an absolute target (#265). `None` for a Current/End-relative seek,
    /// where only the data can say where it landed — then the first pad to
    /// produce fixes the node's origin, as at cold start.
    start: Option<ClockTime>,
}

/// The segment a demuxer **node** anchors with at its first routed buffer:
/// the plain lazy initial segment normally, or the translated seek's shape
/// (rate, base, stop) around the seek's own target.
///
/// One segment for the whole node, not one per pad (#265). Each pad used to
/// anchor at its *own* first post-seek PTS, which silently forced every
/// stream to running time zero at its own start and so erased the offset
/// *between* them — an A/V pair demuxed from one container came out
/// lip-synced to whichever frame each branch happened to see first. Streams
/// in one container share a timeline; the segment has to say so.
///
/// The origin is the seek's absolute target when it had one, else the first
/// buffer's PTS. A pad that legitimately starts below that origin — the
/// trailing side of the container's interleave — is out-of-segment pre-roll
/// and gets clipped, bounded by the interleave depth. That is the same
/// trade GStreamer's demuxers make, and it is the right way round: a
/// fraction of a second of head is cheap, a permanently wrong offset is not.
fn anchor_segment_for(
    buffer: &Buffer,
    reanchor: Option<&PadReanchor>,
    stream_origin: Option<i64>,
) -> SegmentEvent {
    if let (Some(origin), Some(first)) = (stream_origin, buffer.metadata().pts.to_option()) {
        return stream_anchor(first, origin, reanchor);
    }
    match (reanchor, buffer.metadata().pts.to_option()) {
        (Some(r), Some(pts)) => SegmentEvent::new_time(r.start.unwrap_or(pts), r.stop)
            .with_rate(r.rate)
            .with_base(r.base),
        _ => initial_segment_for(buffer),
    }
}

/// The anchor of a fed demuxer whose source counts in **time** (#346).
///
/// Such a source — `HlsSrc` — says where in the *content* its data resumes:
/// its Time segment's start, `origin`, which is zero at the top and the
/// landing after a seek. The demuxer's timestamps are another axis, the
/// transport stream's own clock, and `first` — the first one out after that
/// segment — is where the two meet. So the pads' segment begins at `first`
/// *and says it is `origin`* ([`SegmentEvent::with_stream_time`]): running
/// time comes from the one, the pipeline's position from the other.
///
/// A seek's target and stop arrive on the content axis, because that is the
/// axis the application reads its position on. Both are carried across.
/// The target moves the segment's start *past* the first buffer — the source
/// landed on a segment boundary at or before it, and what lies between is
/// out of segment, which is what a decoder's clipping keys on. So a seek
/// into the middle of a ten-second segment shows the frame that was asked
/// for, not the one ten seconds earlier, without anyone asking for
/// `ACCURATE`: there is no cheaper landing to prefer.
fn stream_anchor(first: ClockTime, origin: i64, reanchor: Option<&PadReanchor>) -> SegmentEvent {
    let shift = (first.nanos() as i64).saturating_sub(origin);
    let stamp = |content: i64| ClockTime::from_nanos(content.saturating_add(shift).max(0) as u64);
    let begin = reanchor
        .and_then(|r| r.start)
        .map(|target| target.nanos() as i64)
        .filter(|target| *target > origin)
        .unwrap_or(origin);
    let stop = reanchor
        .and_then(|r| r.stop)
        .map(|stop| stamp(stop.nanos() as i64));
    let segment = SegmentEvent::new_time(stamp(begin), stop)
        .with_stream_time(ClockTime::from_nanos(begin.max(0) as u64));
    match reanchor {
        Some(r) => segment.with_rate(r.rate).with_base(r.base),
        None => segment,
    }
}

/// Producer-side view of the outgoing segment (#165): the Time segment last
/// put on the wire plus how far playback advanced under it. This is what a
/// *non-flushing* seek's successor segment needs — its `base` is the running
/// time already consumed, so running time stays monotonic across the queued
/// boundary (GStreamer's `gst_segment_do_seek` non-flush rule).
///
/// One tracker per producing task, and one for a demuxer node across all its
/// pads — which is right, because since #265 the pads share one segment
/// origin, so there is no per-stream base to skew. What is left is a choice
/// in `accumulated_base`: it folds the **max** PTS across pads, so a
/// non-flushing seek's successor segment begins after the furthest-advanced
/// stream. That leaves the lagging stream a small gap rather than an overlap,
/// which is the right way round — an overlap would replay audio.
///
/// A non-flushing seek deliberately does **not** touch the pipeline's
/// [`SyncBase`](crate::pipeline::SyncBase): it carries its continuity in
/// `segment.base` instead, and only a FLUSH seek re-anchors the origin. That
/// is the sentence multi-sink sync depends on.
#[derive(Default)]
struct SegmentTracker {
    /// The Time segment currently on the wire; `None` until one is emitted.
    current: Option<SegmentEvent>,
    /// Highest PTS stamped since `current` was installed.
    last_pts: ClockTime,
}

impl SegmentTracker {
    /// Record a produced buffer's PTS under the current segment.
    fn observe(&mut self, pts: ClockTime) {
        if pts != ClockTime::NONE && (self.last_pts == ClockTime::NONE || pts > self.last_pts) {
            self.last_pts = pts;
        }
    }

    /// A new segment went on the wire: it becomes current, nothing played
    /// under it yet. Bytes segments are ignored — base is a Time concept.
    fn installed(&mut self, segment: &SegmentEvent) {
        if segment.format == crate::event::SegmentFormat::Time {
            self.current = Some(segment.clone());
            self.last_pts = ClockTime::NONE;
        }
    }

    /// How far into the content the furthest buffer under the current
    /// segment was. `None` before anything played under it.
    fn stream_position(&self) -> Option<ClockTime> {
        let current = self.current.as_ref()?;
        let last = self.last_pts.to_option()?;
        let position = (last.nanos() as i64).saturating_add(current.stream_shift());
        Some(ClockTime::from_nanos(position.max(0) as u64))
    }

    /// Base for a successor non-flushing segment: the running time of the
    /// furthest position played under the outgoing segment. Falls back to
    /// the outgoing segment's own base when nothing played under it (two
    /// queued seeks back to back), and 0 when no segment exists yet.
    fn accumulated_base(&self) -> i64 {
        let Some(current) = &self.current else {
            return 0;
        };
        if self.last_pts == ClockTime::NONE {
            return current.base;
        }
        match current.to_running_time(self.last_pts).to_option() {
            Some(rt) => rt.nanos() as i64,
            None => current.base,
        }
    }
}

/// What one [`handle_upstream_hop`] call did, for the caller's bookkeeping.
struct HopOutcome {
    /// A Segment was emitted — the caller suppresses its lazy initial one.
    segment_emitted: bool,
    /// This task ran a seek to completion (the `Handled` arm).
    handled_seek: Option<HandledSeek>,
}

impl HopOutcome {
    const NONE: Self = Self {
        segment_emitted: false,
        handled_seek: None,
    };
}

/// The facts of a seek this task just handled, kept for segment bookkeeping.
struct HandledSeek {
    seqnum: u64,
    format: crate::event::SegmentFormat,
    flags: crate::event::SeekFlags,
    stop: Option<u64>,
}

/// A SEGMENT-flagged seek this producing task is playing out (#165).
///
/// When produce() reaches Eos while one is active, the task posts
/// [`MessageKind::SegmentDone`](crate::pipeline::bus::MessageKind::SegmentDone)
/// once instead of broadcasting EOS, then idles (control still drains) so
/// the application's follow-up seek — non-flushing SEGMENT back to the
/// start for a gapless loop — finds a live producer. `PipelineHandle::stop`
/// still tears down cleanly via the loop's stop check.
struct ActiveSegmentSeek {
    seqnum: u64,
    format: crate::event::SegmentFormat,
    stop: Option<u64>,
    done_posted: bool,
}

/// Fold a hop's outcome into the task's active-SEGMENT-seek state: any
/// newly handled seek replaces the previous one (SEGMENT keeps the segment
/// discipline armed, a plain seek disarms it).
fn track_segment_seek(outcome: &HopOutcome, active: &mut Option<ActiveSegmentSeek>) {
    if let Some(hs) = &outcome.handled_seek {
        *active = hs
            .flags
            .contains(crate::event::SeekFlags::SEGMENT)
            .then_some(ActiveSegmentSeek {
                seqnum: hs.seqnum,
                format: hs.format,
                stop: hs.stop,
                done_posted: false,
            });
    }
}

/// Probe-then-broadcast for an event emitted on a src pad: src-pad probes see
/// each emitted event, and Drop/Handled suppresses the emission.
async fn emit_event(
    outputs: &[OutputBranch],
    src_pad: &crate::pipeline::probe::PadRef,
    probes: &ProbeRegistry,
    event: Event,
) {
    match probes.invoke_event(src_pad, &event, true) {
        ProbeReturn::Drop | ProbeReturn::Handled => {}
        _ => broadcast_event(outputs, &event).await,
    }
}

/// Run an element call, converting a panic into an ordinary element error.
///
/// A panicking task used to be invisible: it never reached its own error arm,
/// so it never told anything downstream, and every sink below it waited
/// forever. Turning the panic into an `Err` at the call site means the arms
/// that already know how to report and propagate a failure handle it — the
/// pipeline reports `Error::Panic` naming the element, and consumers see
/// `EndReason::Error` like any other failure.
///
/// `AssertUnwindSafe` is required because the element is `&mut`-borrowed across
/// await points, and is sound here for a specific reason: every caller treats
/// the `Err` as terminal, so the element is dropped rather than re-entered. The
/// hazard `UnwindSafe` guards against — observing state left half-updated — is
/// structurally excluded.
///
/// The default panic hook still runs, so the backtrace is printed as usual.
async fn guard<T>(node: &str, call: impl std::future::Future<Output = Result<T>>) -> Result<T> {
    match AssertUnwindSafe(call).catch_unwind().await {
        Ok(result) => result,
        Err(payload) => Err(Error::Panic {
            node: node.to_owned(),
            message: crate::error::panic_message(payload.as_ref()),
        }),
    }
}

/// Run a sink's terminal goodbye (#221), bounded and never fatal.
///
/// Called once, from every path a sink task can leave by — and there are
/// seven: EOS, an upstream error, a bare channel close, the RT bridge's two
/// terminations, a cooperative shutdown, and a fatal error out of `consume`.
/// A hook that only ran on the happy one would be worse than none, because
/// the cases where a sink most needs to commit are exactly the unhappy ones.
///
/// Three properties, all deliberate:
/// - **Bounded.** The work is I/O; I/O wedges. `finish_timeout` expiring
///   posts a warning naming the element rather than hanging teardown.
/// - **Never fatal.** The run's outcome is already decided by the time this
///   runs, and re-deciding it here would let a sink turn a clean EOS into a
///   failure after every consumer already saw the EOS.
/// - **Guarded.** A panic inside surfaces as `Error::Panic` naming the
///   element, like any other element call (#85) — reported, not unwound into
///   the task.
async fn finish_sink(
    element: &mut Box<DynAsyncElement<'static>>,
    name: &str,
    reason: EndReason,
    timeout: Duration,
    bus: &BusHandle,
) {
    let call = guard(name, element.finish(reason));
    match tokio::time::timeout(timeout, call).await {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            tracing::warn!("sink '{name}': finish() failed: {e}");
            bus.post_warning(
                format!("sink '{name}': finish() failed: {e}"),
                Some(name.to_owned()),
            );
        }
        Err(_) => {
            tracing::warn!("sink '{name}': finish() timed out after {timeout:?}");
            bus.post_warning(
                format!("sink '{name}': finish() did not complete within {timeout:?}"),
                Some(name.to_owned()),
            );
        }
    }
}

// Hot-path dispatch (#175): an element whose adapter wraps a sync author
// trait declares `dispatches_inline()`, and the task calls the `*_inline`
// form — same body, no boxed future, zero allocations. Genuinely async
// elements take the erased `async` path, whose future dynosaur boxes per
// call. Each task samples the flag once, before its loop.
//
// These helpers are plain `async fn`s so `guard`'s catch_unwind wraps the
// inline body exactly like the async one — a panic inside either surfaces
// as `Error::Panic` naming the element.

async fn hybrid_process(
    mut element: &mut DynAsyncElement<'static>,
    inline: bool,
    input: Option<Buffer>,
) -> Result<Option<Buffer>> {
    if inline {
        element.process_inline(input)
    } else {
        element.process(input).await
    }
}

/// One muxer input, on the pad its link resolved to; `None` is the pad-less
/// path for a muxer that declared no pads.
async fn hybrid_process_mux(
    mut element: &mut DynAsyncElement<'static>,
    inline: bool,
    pad: Option<usize>,
    input: Buffer,
) -> Result<Option<Buffer>> {
    match (pad, inline) {
        (Some(pad), true) => element.process_mux_inline(pad, input),
        (Some(pad), false) => element.process_mux(pad, input).await,
        (None, _) => hybrid_process(element, inline, Some(input)).await,
    }
}

async fn hybrid_process_source(
    mut element: &mut DynAsyncElement<'static>,
    inline: bool,
) -> Result<crate::element::SourceResult> {
    if inline {
        element.process_source_inline()
    } else {
        element.process_source().await
    }
}

async fn hybrid_process_demux(
    mut element: &mut DynAsyncElement<'static>,
    inline: bool,
    input: Option<Buffer>,
) -> Result<crate::element::DemuxResult> {
    if inline {
        element.process_demux_inline(input)
    } else {
        element.process_demux(input).await
    }
}

/// Send a terminal error to every branch, **always delivered**.
///
/// Same reasoning as [`broadcast_eos`]: a dropped terminal message wedges the
/// branch's sink. This is what makes a failed pipeline distinguishable from a
/// finished one at the app boundary — the sink used to receive a plain EOS and
/// report a clean end of stream.
async fn broadcast_error(branches: &[OutputBranch], error: &StreamError) {
    for branch in branches {
        let _ = branch.send_control(Message::Error(error.clone())).await;
    }
}

/// Name of a node, for drop reporting on the link that feeds it.
fn node_name(pipeline: &Pipeline, node_id: NodeId) -> String {
    pipeline
        .get_node(node_id)
        .map(|n| n.name().to_string())
        .unwrap_or_default()
}

struct ChannelNetwork {
    /// Dedup key set for `has_channel` — one channel per graph edge.
    ///
    /// This used to hold a clone of both halves. tokio's receiver is not
    /// `Clone`, and keeping either half here would defer closed-detection
    /// until `spawn_tasks` returned; the key alone is all `has_channel`
    /// ever read.
    channels: HashSet<ChannelKey>,
    outputs: HashMap<(NodeId, String), Vec<OutputBranch>>,
    inputs: HashMap<(NodeId, String), Vec<InputBranch>>,
    /// One flush-epoch cell per node (#163 phase C). A consumer judges a
    /// buffer's staleness against the cell of the node that *produced* it
    /// (paired into `InputBranch` here), and each task receives its own
    /// cell at spawn — a seek handler bumps only that, which scopes the
    /// shed to the seek's actual path instead of the whole pipeline.
    epochs: HashMap<NodeId, Arc<AtomicU64>>,
}

impl ChannelNetwork {
    fn new() -> Self {
        Self {
            channels: HashSet::new(),
            outputs: HashMap::new(),
            inputs: HashMap::new(),
            epochs: HashMap::new(),
        }
    }

    /// The node's flush-epoch cell, created on first use.
    fn epoch_cell(&mut self, node: NodeId) -> Arc<AtomicU64> {
        self.epochs.entry(node).or_default().clone()
    }

    fn has_channel(&self, src: NodeId, src_pad: &str, sink: NodeId, sink_pad: &str) -> bool {
        self.channels
            .contains(&(src, src_pad.to_string(), sink, sink_pad.to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    fn add_channel(
        &mut self,
        src: NodeId,
        src_pad: String,
        sink: NodeId,
        sink_pad: String,
        tx: BranchTx,
        rx: BranchRx,
        policy: LinkPolicy,
        sink_name: String,
        flow: Option<Arc<LinkFlowMonitor>>,
        link_order: u64,
    ) {
        self.channels
            .insert((src, src_pad.clone(), sink, sink_pad.clone()));
        let producer_epoch = self.epoch_cell(src);
        self.outputs
            .entry((src, src_pad))
            .or_default()
            .push(OutputBranch {
                tx,
                policy,
                sink_name,
                flow: flow.clone(),
            });
        self.inputs
            .entry((sink, sink_pad))
            .or_default()
            .push(InputBranch {
                rx,
                flow,
                producer_epoch,
                link_order,
            });
    }

    fn take_outputs_by_pad(&mut self, node: NodeId) -> HashMap<String, Vec<OutputBranch>> {
        let mut result = HashMap::new();
        let keys: Vec<_> = self
            .outputs
            .keys()
            .filter(|(n, _)| *n == node)
            .cloned()
            .collect();
        for (n, pad) in keys {
            if let Some(senders) = self.outputs.remove(&(n, pad.clone())) {
                result.insert(pad, senders);
            }
        }
        result
    }

    fn take_inputs_by_pad(&mut self, node: NodeId) -> HashMap<String, Vec<InputBranch>> {
        let mut result = HashMap::new();
        let keys: Vec<_> = self
            .inputs
            .keys()
            .filter(|(n, _)| *n == node)
            .cloned()
            .collect();
        for (n, pad) in keys {
            if let Some(receivers) = self.inputs.remove(&(n, pad.clone())) {
                result.insert(pad, receivers);
            }
        }
        result
    }

    fn take_outputs(&mut self, node: NodeId) -> Vec<OutputBranch> {
        self.take_outputs_by_pad(node)
            .into_values()
            .flatten()
            .collect()
    }

    fn take_inputs(&mut self, node: NodeId) -> Vec<InputBranch> {
        self.take_inputs_by_pad(node)
            .into_values()
            .flatten()
            .collect()
    }
}

// ============================================================================
// Task Spawning
// ============================================================================

/// One node's upstream-event connectivity (#163): the receiving end of its
/// unbounded inbox plus its parents' inbox senders. Upstream events enter
/// the graph at the sinks and travel hop-by-hop toward the sources; a node
/// that does not handle an event forwards it to every parent.
///
/// The inboxes are **unbounded** as a correctness choice, not convenience:
/// an upstream send from task A to its parent B can coincide with B being
/// parked in `send().await` into A's full data channel. A bounded upstream
/// inbox would close that cycle into a deadlock; unbounded sends never
/// await, so the cycle cannot form. Control events are rare and small.
struct UpstreamHop {
    rx: tokio::sync::mpsc::UnboundedReceiver<Event>,
    /// `(parent name, parent inbox)` — the async-spawned upstream peers.
    parents: Vec<(String, tokio::sync::mpsc::UnboundedSender<Event>)>,
    /// This node's line in the pipeline's [`SeekLedger`] (#391): what it
    /// did with each seek, for a sink deciding whether the end of the
    /// stream it holds is the end. Dropped with the task, which tells the
    /// ledger the node has finished. `None` off the hop-by-hop route.
    marker: Option<SeekMarker>,
}

/// A seek this task converted into another format and forwarded upstream
/// (#163 phase B), held until the upstream flush comes back down so the
/// completion can be reported in the format the application asked in.
struct PendingTranslation {
    seqnum: u64,
    /// The format the application seeked in (the outward one).
    format: SegmentFormat,
    /// The original seek's rate — the fed demuxer's re-anchored pad
    /// segments must carry it or trick play dies at the translation (#165).
    rate: f64,
    /// Whether the original seek flushes. A non-flushing translation gets
    /// no FlushStop back from the source, so the fed demuxer clears its
    /// pad-anchor set itself and accumulates `base` (#165).
    flushing: bool,
    /// The original seek's absolute stop, when it set one.
    stop: Option<u64>,
    /// The original seek's absolute target, when it had one (#265). It is
    /// what the demuxer's pads re-anchor around: one origin for the node,
    /// so the offset *between* its streams survives the translation.
    target: Option<u64>,
    /// Whether this task owes the application a `SeekDone`.
    ///
    /// It does when it changed the seek's format: the source then completes
    /// in a format nobody asked in. It does not when the replacement is in
    /// the same format (#346 — a seek passed on with its flags changed):
    /// the source's completion already answers the question, and a second
    /// one under the same seqnum and format could not be told from it.
    announce: bool,
    /// The format the replacement went upstream in. A source that handles
    /// it answers with a segment in that format; a segment in another one
    /// is not that answer.
    forwarded: SegmentFormat,
    /// The epoch of the seek that went upstream, and whether its flush has
    /// come back down. A flushing seek's answer is the segment *behind* its
    /// `FlushStop`; one that arrives ahead of it was already on its way —
    /// the source's opening segment, when the seek overtook it — and is
    /// the old timeline's, not the answer.
    epoch: u64,
    flushed: bool,
}

impl PendingTranslation {
    /// Whether what comes down now is the seek's doing: at once for a
    /// queued seek, which sends no flush, and behind the flush otherwise.
    fn answered(&self) -> bool {
        !self.flushing || self.flushed
    }
}

/// Which side of a consuming task's data-vs-upstream select fired.
///
/// Returning the winner instead of acting inside the `select!` arm is what
/// keeps the `&mut up_rx` borrow scoped to the select itself, so the
/// inbox-closed arm can reassign it and the handler arms can borrow
/// `up_parents` freely.
// Not boxed on purpose: this is a per-iteration stack value that exists only
// to carry the select's winner out to the arms. `Message` is already moved by
// value through the channel itself, so the enum costs nothing extra — whereas
// boxing would put an allocation back on the per-buffer path, which is the
// thing this migration removes.
#[allow(clippy::large_enum_variant)]
enum Incoming {
    Upstream(Option<Event>),
    Data(Option<Message>),
}

/// How long a sink holds the end of the stream for a seek that has not
/// been answered (#391). The ledger says when to stop holding; this is only
/// the guard against a seek nobody will ever answer for a reason the ledger
/// cannot see — a run should end late rather than never.
const HOLD_BACKSTOP: Duration = Duration::from_secs(10);

/// Forward an event to every parent inbox (unbounded: never blocks).
///
/// A parent that has finished has dropped its inbox. For a seek that is
/// news the application must get (#391): it was accepted, and part of the
/// pipeline it was meant for is no longer there to perform it.
fn forward_to_parents(
    parents: &[(String, tokio::sync::mpsc::UnboundedSender<Event>)],
    event: &Event,
    bus: &BusHandle,
) {
    for (parent, tx) in parents {
        if tx.send(event.clone()).is_err() {
            match event {
                Event::Seek(seek) => bus.post_warning(
                    format!(
                        "seek {} did not reach '{parent}': it has finished",
                        seek.seqnum()
                    ),
                    None,
                ),
                _ => tracing::debug!(
                    "parent '{parent}' is gone; upstream {} dropped",
                    event.name()
                ),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
/// Handle one upstream event delivered to a node's inbox (#163).
///
/// For a handled flushing seek this bumps **this node's own** flush-epoch
/// cell (per-node since phase C — the shed's scope equals the flush trio's
/// scope) and runs the flush sequence in-band on every
/// output branch — FlushStart → FlushStop → Segment, the order downstream
/// elements rely on to discard stale data and re-anchor their timeline — and
/// posts [`MessageKind::SeekDone`](crate::pipeline::bus::MessageKind::SeekDone) on the bus. The segment is synthesized here
/// from the seek's target and reported landing.
///
/// Returns `true` when a Segment was emitted, so the caller can suppress its
/// lazy initial segment (#165) — a seek that lands before the first buffer
/// already established the mapping.
///
/// This is one hop of the upstream route (#163): the same function runs in
/// a source's control drain (empty `parents` — the route ends here) and in
/// mid-graph tasks (transform/demuxer/muxer), where `NotHandled` forwards
/// the event to every parent inbox. A handling task runs the flush trio
/// from its own loop, between its process calls, so the epoch discipline
/// holds wherever the seek terminates. `last_seek_epoch` dedups multi-path
/// delivery (a diamond delivers the same seek along every branch); a seek
/// with a seqnum at or below the last seen one is dropped — newer wins.
///
/// `tracker` is the producing task's [`SegmentTracker`] (#165): a handled
/// non-flushing Time seek's segment gets `base = accumulated running time`
/// from it, and every emitted Time segment is installed back into it.
/// Mid-graph tasks that emit no producer segments pass `None` — behavior is
/// then exactly the pre-tracker one (base 0).
async fn handle_upstream_hop(
    name: &str,
    element: &mut Box<DynAsyncElement<'static>>,
    event: &Event,
    outputs: &[OutputBranch],
    src_pad: &crate::pipeline::probe::PadRef,
    probe_registry: &ProbeRegistry,
    own_epoch: &AtomicU64,
    bus: &BusHandle,
    parents: &[(String, tokio::sync::mpsc::UnboundedSender<Event>)],
    marker: Option<&SeekMarker>,
    last_seek_epoch: &mut u64,
    warn_unhandled_seek: bool,
    pending_translation: &mut Option<PendingTranslation>,
    tracker: Option<&mut SegmentTracker>,
) -> HopOutcome {
    // What this node did with a seek, for the ledger (#391) — said before
    // the seek goes on, so no parent has seen what this node has not said
    // it sent.
    let record = |did: Did| {
        if let (Event::Seek(seek), Some(marker)) = (event, marker) {
            marker.record(seek.epoch(), did);
        }
    };
    if let Event::Seek(seek) = event {
        // Ordered by epoch, not seqnum (#173): a refinement round shares its
        // seek's seqnum but must pass this guard, while a diamond's duplicate
        // delivery of the same round must not.
        if seek.epoch() <= *last_seek_epoch {
            tracing::debug!(
                "'{name}': seek {} already seen (multi-path delivery), dropped",
                seek.seqnum()
            );
            return HopOutcome::NONE;
        }
        *last_seek_epoch = seek.epoch();
    }

    match probe_registry.invoke_event(src_pad, event, false) {
        ProbeReturn::Drop | ProbeReturn::Handled => {
            record(Did::Ended);
            return HopOutcome::NONE;
        }
        _ => {}
    }

    let result = element.handle_upstream_event(event);
    let Event::Seek(seek) = event else {
        match &result {
            EventResult::NotHandled => forward_to_parents(parents, event, bus),
            EventResult::Forward(translated) => forward_to_parents(parents, translated, bus),
            _ => {}
        }
        return HopOutcome::NONE;
    };
    let flushing = |seek: &SeekEvent| seek.flags.contains(crate::event::SeekFlags::FLUSH);

    // Instant rate change (#165): sink-terminated. The element either
    // applied the new rate to its own mapping (Handled) or has no pacing to
    // apply it to — either way the seek travels no further: no flush trio,
    // no Segment (a segment would reposition the timeline), no upstream
    // forwarding (a demuxer must not reposition or re-filter data flow).
    // Every sink already received its own copy via the sink-inbox fan-out.
    if seek
        .flags
        .contains(crate::event::SeekFlags::INSTANT_RATE_CHANGE)
    {
        record(Did::Ended);
        match result {
            EventResult::Handled { .. } => {
                bus.post(crate::pipeline::bus::MessageKind::SeekDone {
                    seqnum: seek.seqnum(),
                    source: name.to_string(),
                    format: seek.format,
                    // Nothing repositioned; there is no landing to report.
                    position: None,
                });
                tracing::info!("'{name}': instant rate change to {} applied", seek.rate);
            }
            _ => {
                tracing::debug!("'{name}': instant rate change not applicable here; dropped");
            }
        }
        return HopOutcome::NONE;
    }

    match result {
        EventResult::Handled { position: landing } => {
            record(if flushing(seek) {
                Did::Flushed
            } else {
                Did::Ended
            });
            // Src-pad probes see each emitted event, mirroring how buffers are
            // probed on the pad that emits them; Drop/Handled suppresses it.
            let emit = |event: Event| match probe_registry.invoke_event(src_pad, &event, true) {
                ProbeReturn::Drop | ProbeReturn::Handled => None,
                _ => Some(event),
            };
            if seek.flags.contains(crate::event::SeekFlags::FLUSH) {
                // The element repositioned in `handle_upstream_event` above and
                // this runs inside the producer's own task, between produce
                // calls — so every buffer already stamped is pre-seek and every
                // buffer stamped after this line is post-seek, with no cross-
                // task handshake. Transitioning *before* FlushStart means
                // consumers drain the stale backlog at receive speed and the
                // flush trio arrives promptly instead of queueing behind
                // seconds of data.
                //
                // The epoch BECOMES the seek's epoch ordinal — seqnum and
                // refinement round folded into one monotonic value (#173);
                // for an ordinary seek that is just the seqnum scaled.
                // fetch_max is what makes a multi-source seek transition
                // exactly once: every handling source calls it with the SAME
                // value (Clone shares it), the second call is a no-op, and
                // each caller's own AcqRel RMW guarantees its later loads see
                // ≥ it — so no source's post-seek buffers can be stamped
                // stale by a sibling handling the same seek.
                own_epoch.fetch_max(seek.epoch(), Ordering::AcqRel);
                if let Some(ev) = emit(Event::FlushStart) {
                    broadcast_event(outputs, &ev).await;
                }
                if let Some(ev) = emit(Event::FlushStop(
                    FlushStopEvent::new(true).with_epoch(seek.epoch()),
                )) {
                    broadcast_event(outputs, &ev).await;
                }
            }

            // Segment start: the element's actual landing position when it
            // reported one (a keyframe-snapping demuxer lands off-target),
            // else the requested position. Current/End-relative requests
            // have no absolute target — only the element knows where they
            // ended up (FileSrc reports it). The seek's rate and stop are
            // carried so the segment's shape is right for trick play.
            // A flushing seek restarts running time (`base` 0); a
            // non-flushing seek accumulates the running time consumed under
            // the outgoing segment into `base` (#165) so downstream running
            // time stays monotonic across the queued boundary.
            // `applied_rate` stays 1.0 until server-side trick modes exist.
            let requested = match seek.start.seek_type {
                SeekType::Set => Some(seek.start.position.max(0)),
                _ => None,
            };
            let reverse = seek.rate < 0.0;
            // Reverse (#165): the segment covers [start, stop] and playback
            // begins at the TOP — the element's reported landing is where
            // decoding starts (near stop), NOT the segment's start. Forward
            // keeps the landing-as-start rule (keyframe snap) — except under
            // ACCURATE, where the segment starts at the REQUESTED time even
            // though data starts at the snapped keyframe: everything between
            // is out-of-segment, which is exactly what decoder/sink clipping
            // keys on so the first shown frame is the request itself (#165).
            // ACCURATE outranks the always-on KEY_UNIT here, or it would be
            // unreachable. SeekDone still reports the honest landing.
            let accurate = seek.flags.contains(crate::event::SeekFlags::ACCURATE);
            let start = if reverse {
                requested.or(Some(0))
            } else if accurate {
                requested.or_else(|| landing.map(|p| p.max(0)))
            } else {
                landing.map(|p| p.max(0)).or(requested)
            };
            let segment_start = start.unwrap_or_else(|| {
                tracing::warn!(
                    "source '{name}': relative seek with no reported landing; \
                     segment restarts at 0"
                );
                0
            });
            let stop = match seek.stop.seek_type {
                SeekType::Set => Some(seek.stop.position.max(0) as u64),
                // No explicit stop: fall back to the element's total in the
                // seek's own format. A fed demuxer translating TIME→BYTES
                // has no other way to learn the file size, and without it
                // its byte estimate cannot be clamped to the last byte.
                // For a reverse seek the element's landing IS the top of
                // the range, and beats a possibly-unknown duration.
                _ => {
                    let duration = element
                        .source_query_duration()
                        .filter(|d| d.format == seek.format)
                        .and_then(|d| d.duration);
                    if reverse {
                        landing.map(|p| p.max(0) as u64).or(duration)
                    } else {
                        duration
                    }
                }
            };
            if reverse && stop.is_none() {
                // An unmappable reverse segment would make every PTS
                // out-of-segment; better to say so once than to emit it.
                bus.post_warning(
                    format!(
                        "'{name}': reverse seek {} has no resolvable stop; \
                         segment will be unmappable",
                        seek.seqnum()
                    ),
                    None,
                );
            }
            let flushing = seek.flags.contains(crate::event::SeekFlags::FLUSH);
            let base = match (&tracker, flushing) {
                (Some(t), false) => t.accumulated_base(),
                _ => 0,
            };
            let segment = match seek.format {
                crate::event::SegmentFormat::Bytes => {
                    SegmentEvent::new_bytes(segment_start as u64, stop)
                }
                _ => SegmentEvent::new_time(
                    ClockTime::from_nanos(segment_start as u64),
                    stop.map(ClockTime::from_nanos),
                ),
            }
            .with_rate(seek.rate)
            .with_base(base);
            if let Some(t) = tracker {
                t.installed(&segment);
            }
            let segment_emitted = match emit(Event::Segment(segment)) {
                Some(ev) => {
                    broadcast_event(outputs, &ev).await;
                    true
                }
                None => false,
            };

            bus.post(crate::pipeline::bus::MessageKind::SeekDone {
                seqnum: seek.seqnum(),
                source: name.to_string(),
                format: seek.format,
                // Reverse playback starts at the range's top; forward
                // reports the element's landing (== segment start except
                // under ACCURATE, whose segment starts at the request).
                position: if reverse {
                    stop
                } else {
                    landing.map(|p| p.max(0) as u64).or(start.map(|p| p as u64))
                },
            });
            tracing::info!(
                "source '{name}': seek {} handled, segment starts at {segment_start}",
                seek.seqnum()
            );
            HopOutcome {
                segment_emitted,
                handled_seek: Some(HandledSeek {
                    seqnum: seek.seqnum(),
                    format: seek.format,
                    flags: seek.flags,
                    stop,
                }),
            }
        }
        EventResult::Forward(translated) => {
            if parents.is_empty() {
                record(Did::Ended);
                bus.post_warning(
                    format!("'{name}' translated a seek but has no upstream peer"),
                    None,
                );
                return HopOutcome::NONE;
            }
            // The invariant `SeekEvent::derive` exists to preserve. A
            // replacement that renamed the seek would break flush-epoch
            // idempotence and SeekDone correlation, so it is a bug in the
            // element rather than a policy to honour.
            match &*translated {
                Event::Seek(t) if t.seqnum() == seek.seqnum() => {
                    record(if flushing(t) {
                        Did::Forwarded(t.epoch())
                    } else {
                        Did::Ended
                    });
                }
                other => {
                    record(Did::Ended);
                    bus.post_warning(
                        format!(
                            "'{name}' replaced seek {} with an unrelated {} — dropped",
                            seek.seqnum(),
                            other.name()
                        ),
                        None,
                    );
                    return HopOutcome::NONE;
                }
            }
            *pending_translation = Some(PendingTranslation {
                seqnum: seek.seqnum(),
                format: seek.format,
                rate: seek.rate,
                flushing: seek.flags.contains(crate::event::SeekFlags::FLUSH),
                stop: match seek.stop.seek_type {
                    SeekType::Set => Some(seek.stop.position.max(0) as u64),
                    _ => None,
                },
                target: match seek.start.seek_type {
                    SeekType::Set => Some(seek.start.position.max(0) as u64),
                    _ => None,
                },
                announce: !matches!(&*translated, Event::Seek(t) if t.format == seek.format),
                forwarded: match &*translated {
                    Event::Seek(t) => t.format,
                    _ => seek.format,
                },
                epoch: seek.epoch(),
                flushed: false,
            });
            tracing::debug!(
                "'{name}': translated seek {} to {:?}, forwarding upstream",
                seek.seqnum(),
                translated.name()
            );
            // No epoch bump, no flush trio, no SeekDone here: the upstream
            // source runs all of that when it handles the derived seek, and
            // because `derive` kept the seqnum, `fetch_max` reaches exactly
            // the same value it otherwise would.
            forward_to_parents(parents, &translated, bus);
            HopOutcome::NONE
        }
        EventResult::NotHandled if !parents.is_empty() => {
            // A seek this task translated earlier and never saw answered is
            // over once a newer one goes by: whoever answers now answers the
            // newer one. Kept, it would wait for the next flush to come
            // down — this seek's — and take the segment behind it for its
            // own answer, re-anchoring the pads around a target nobody went
            // to. A live `HlsSrc` is where that happens: it refuses a seek
            // to a time, which the demuxer had passed on, and takes a later
            // one to its live edge, which the demuxer leaves alone.
            if pending_translation
                .as_ref()
                .is_some_and(|pt| pt.epoch < seek.epoch())
            {
                *pending_translation = None;
            }
            record(if flushing(seek) {
                Did::Forwarded(seek.epoch())
            } else {
                Did::Ended
            });
            // Not ours — keep it travelling toward the sources.
            forward_to_parents(parents, event, bus);
            HopOutcome::NONE
        }
        EventResult::NotHandled => {
            record(Did::Ended);
            // End of the route. Only warn when this element claimed
            // seekability at start — an unseekable source in a mixed graph
            // legitimately declines.
            if warn_unhandled_seek {
                bus.post_warning(
                    format!(
                        "source '{name}' cannot seek; seek {} ignored",
                        seek.seqnum()
                    ),
                    None,
                );
            } else {
                tracing::debug!("'{name}': seek {} reached an unseekable end", seek.seqnum());
            }
            HopOutcome::NONE
        }
        EventResult::Error => {
            record(Did::Ended);
            bus.post_warning(
                format!("source '{name}': seek {} failed", seek.seqnum()),
                None,
            );
            HopOutcome::NONE
        }
    }
}

/// A `produce` that took this long was waiting for something — a device, a
/// clock — rather than computing. See the `yield_now` in the source loop.
///
/// A proxy, with both of a proxy's errors. A `produce` that computes for a
/// millisecond yields too, which costs it a reschedule and nothing else. And
/// a source that blocks for *less* each time — a fast device at a high rate —
/// is still delivered a link-full at a time. What would remove the question
/// is not running a blocking `produce` on a runtime worker at all.
const PACED_PRODUCE: std::time::Duration = std::time::Duration::from_millis(1);

#[allow(clippy::too_many_arguments)]
fn spawn_source_task(
    name: String,
    node_id: NodeId,
    mut element: Box<DynAsyncElement<'static>>,
    outputs: Vec<OutputBranch>,
    output_bridges: Vec<Arc<AsyncRtBridge>>,
    events: EventSender,
    probe_registry: ProbeRegistry,
    tracers: TracerRegistry,
    stop: Arc<AtomicBool>,
    mut upstream: UpstreamHop,
    pause_rx: watch::Receiver<bool>,
    own_epoch: Arc<AtomicU64>,
    bus: BusHandle,
    // Whether this source claimed seekability at start — an unhandled seek
    // only warns then.
    warn_unhandled_seek: bool,
    share: TaskGuard,
) -> JoinHandle<Result<()>> {
    tokio::spawn(reporting(share, async move {
        let inline_dispatch = element.dispatches_inline();
        tracing::debug!("source '{}' started", name);
        events.send_node_started(&name);

        let src_pad = crate::pipeline::probe::PadRef::src(node_id);
        // StreamStart precedes everything on the wire — including a seek's
        // flush trio, when one lands before the first buffer (#165).
        emit_event(
            &outputs,
            &src_pad,
            &probe_registry,
            Event::StreamStart(StreamStartEvent::new(&name)),
        )
        .await;
        // The initial Segment is lazy: it anchors at the FIRST buffer's PTS,
        // which is only known once produced. A pre-first-buffer seek emits
        // the segment instead and suppresses this one. Byte-oriented sources
        // (FileSrc, HttpSrc — they answer duration queries in Bytes) get a
        // Bytes segment instead: their buffers carry a meaningless PTS of
        // zero, not a timeline (`Metadata::default()` is ZERO, not NONE).
        // The total rides along as the segment's `stop`: a fed demuxer
        // translating a TIME seek into a BYTES one has no other way to learn
        // the stream size, and without it no byte estimate can be clamped.
        let byte_total = element
            .source_query_duration()
            .filter(|q| q.format == crate::event::SegmentFormat::Bytes)
            .map(|q| q.duration);
        let bytes_native = byte_total.is_some();
        let byte_total = byte_total.flatten();
        // The mirror image (#346): a source that counts in **time** and
        // stamps nothing — `HlsSrc` on a finished presentation, whose
        // buffers are transport-stream bytes — opens a Time segment from
        // zero. An unstamped buffer would otherwise get "bytes from zero",
        // and a fed demuxer downstream reads the segment's format to learn
        // which kind of seek its source takes.
        let time_total = element
            .source_query_duration()
            .filter(|q| q.format == crate::event::SegmentFormat::Time)
            .and_then(|q| q.duration);
        let mut segment_sent = false;
        let mut segment_tracker = SegmentTracker::default();
        let mut segment_seek: Option<ActiveSegmentSeek> = None;
        let mut last_seek_epoch: u64 = 0;
        // #163 phase B: set when this element converts a seek into another
        // format and forwards it upstream; cleared when the completion is
        // reported in the format the application asked in.
        let mut pending_translation: Option<PendingTranslation> = None;
        let mut count: u64 = 0;
        let mut would_block_count: u64 = 0;

        loop {
            // Cooperative stop (PipelineHandle::stop/abort): end the loop
            // like a natural EOS so live sources release their device and
            // downstream drains cleanly.
            if stop.load(Ordering::Acquire) {
                tracing::info!("source '{}': stopped after {} buffers", name, count);
                broadcast_eos(&outputs).await;
                for bridge in &output_bridges {
                    bridge.signal_eos();
                }
                break;
            }

            // Drain control events (seek) between produce calls. Polled rather
            // than select!ed against `process_source`: cancelling a produce
            // future mid-await could lose the buffer it was about to return.
            // The cost is that a source blocked inside `process_source` sees
            // the event only when that call returns — same caveat as `stop`.
            while let Ok(event) = upstream.rx.try_recv() {
                let outcome = handle_upstream_hop(
                    &name,
                    &mut element,
                    &event,
                    &outputs,
                    &src_pad,
                    &probe_registry,
                    &own_epoch,
                    &bus,
                    &upstream.parents,
                    upstream.marker.as_ref(),
                    &mut last_seek_epoch,
                    warn_unhandled_seek,
                    &mut pending_translation,
                    Some(&mut segment_tracker),
                )
                .await;
                segment_sent |= outcome.segment_emitted;
                track_segment_seek(&outcome, &mut segment_seek);
            }

            // Runtime pause (PipelineHandle::pause): stop producing until
            // resumed. Control events still drain so a seek can land while
            // paused, and stop still wins.
            while *pause_rx.borrow() && !stop.load(Ordering::Acquire) {
                while let Ok(event) = upstream.rx.try_recv() {
                    let outcome = handle_upstream_hop(
                        &name,
                        &mut element,
                        &event,
                        &outputs,
                        &src_pad,
                        &probe_registry,
                        &own_epoch,
                        &bus,
                        &upstream.parents,
                        upstream.marker.as_ref(),
                        &mut last_seek_epoch,
                        warn_unhandled_seek,
                        &mut pending_translation,
                        Some(&mut segment_tracker),
                    )
                    .await;
                    segment_sent |= outcome.segment_emitted;
                    track_segment_seek(&outcome, &mut segment_seek);
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            tracing::trace!("source '{}': calling process_source", name);
            let asked = std::time::Instant::now();
            let produced = guard(&name, hybrid_process_source(&mut element, inline_dispatch)).await;
            let paced = asked.elapsed() >= PACED_PRODUCE;
            match produced {
                Ok(SourceResult::Buffer(buffer)) => {
                    count += 1;
                    would_block_count = 0; // Reset

                    // Lazy initial segment, anchored at this first buffer's
                    // PTS (#165) — emitted before the buffer's own probes so
                    // pad logs see segment-then-buffer, matching the wire.
                    if !segment_sent {
                        segment_sent = true;
                        let segment = if bytes_native {
                            SegmentEvent::new_bytes(0, byte_total)
                        } else if let Some(total) = time_total
                            && buffer.metadata().pts == ClockTime::NONE
                        {
                            SegmentEvent::new_time(
                                ClockTime::ZERO,
                                Some(ClockTime::from_nanos(total)),
                            )
                        } else {
                            initial_segment_for(&buffer)
                        };
                        segment_tracker.installed(&segment);
                        emit_event(&outputs, &src_pad, &probe_registry, Event::Segment(segment))
                            .await;
                    }
                    segment_tracker.observe(buffer.metadata().pts);

                    // Invoke buffer probes
                    match probe_registry.invoke_buffer(&src_pad, &buffer) {
                        ProbeReturn::Drop | ProbeReturn::Handled => continue,
                        _ => {}
                    }

                    // Notify tracers
                    tracers.notify_buffer(&name, &buffer);

                    tracing::debug!(
                        "source '{}': produced buffer {} ({} bytes)",
                        name,
                        count,
                        buffer.len()
                    );
                    // Stamped at send time: a seek handled in this iteration's
                    // control drain already bumped the epoch, so this buffer —
                    // produced after the reposition — carries the new one.
                    let epoch = own_epoch.load(Ordering::Acquire);
                    let connected = broadcast(&outputs, buffer.clone(), epoch, &tracers).await;
                    for bridge in &output_bridges {
                        let _ = bridge.push_async(buffer.clone()).await;
                    }
                    if !connected && output_bridges.is_empty() {
                        // Every downstream receiver is gone (a sink failed, or
                        // the pipeline is being torn down). Producing further
                        // buffers would be a busy loop into a closed channel.
                        tracing::info!(
                            "source '{}': downstream is gone after {} buffers, stopping",
                            name,
                            count
                        );
                        break;
                    }
                    if paced {
                        // The send above woke the consumer into this worker's
                        // LIFO slot, which no other worker steals from — and
                        // a source that waits *inside* `produce` (a device
                        // read, a sleep to its frame rate) goes straight back
                        // into that wait without ever awaiting. The consumer
                        // then runs only when the link fills: frames made
                        // 33 ms apart arrived four at a time every 133 ms, a
                        // link's capacity of latency on every one. Stepping
                        // aside lets it run now.
                        tokio::task::yield_now().await;
                    }
                }
                Ok(SourceResult::WouldBlock) => {
                    would_block_count += 1;
                    if would_block_count == 1 || would_block_count.is_multiple_of(1000) {
                        tracing::debug!(
                            "source '{}': WouldBlock (count: {})",
                            name,
                            would_block_count
                        );
                    }
                    // No data available yet, sleep briefly and retry
                    tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                }
                Ok(SourceResult::Eos) => {
                    // SEGMENT seek (#165): the segment ran out, not the
                    // pipeline. Post SegmentDone once and idle awaiting the
                    // app's follow-up seek; stop still tears down above.
                    if let Some(ss) = segment_seek.as_mut() {
                        if !ss.done_posted {
                            ss.done_posted = true;
                            bus.post(crate::pipeline::bus::MessageKind::SegmentDone {
                                seqnum: ss.seqnum,
                                source: name.clone(),
                                format: ss.format,
                                position: ss.stop,
                            });
                            tracing::info!("source '{}': segment done (seek {})", name, ss.seqnum);
                        }
                        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                        continue;
                    }
                    tracing::info!("source '{}': EOS after {} buffers", name, count);
                    broadcast_eos(&outputs).await;
                    for bridge in &output_bridges {
                        bridge.signal_eos();
                    }
                    // #391: the end of the stream is not the end of the run.
                    // A seek asked for while the stream was still playing
                    // can reach this task after its end has left — the two
                    // pass each other on the way — and it has to land: so
                    // wait for one until everything downstream has finished.
                    // (Not across an RT bridge, which carries no events.)
                    if upstream.marker.is_none() || !output_bridges.is_empty() {
                        break;
                    }
                    let reopened = loop {
                        let event = tokio::select! {
                            biased;
                            event = upstream.rx.recv() => event,
                            () = downstream_gone(&outputs) => break false,
                        };
                        let Some(event) = event else {
                            downstream_gone(&outputs).await;
                            break false;
                        };
                        let stopping = stop.load(Ordering::Acquire);
                        if stopping || !reopens(&event) {
                            refuse_after_end(
                                &name,
                                &event,
                                upstream.marker.as_ref(),
                                &mut last_seek_epoch,
                                &bus,
                                stopping,
                            );
                            continue;
                        }
                        let outcome = handle_upstream_hop(
                            &name,
                            &mut element,
                            &event,
                            &outputs,
                            &src_pad,
                            &probe_registry,
                            &own_epoch,
                            &bus,
                            &upstream.parents,
                            upstream.marker.as_ref(),
                            &mut last_seek_epoch,
                            warn_unhandled_seek,
                            &mut pending_translation,
                            Some(&mut segment_tracker),
                        )
                        .await;
                        segment_sent |= outcome.segment_emitted;
                        track_segment_seek(&outcome, &mut segment_seek);
                        if outcome.handled_seek.is_some() {
                            break true;
                        }
                    };
                    if reopened {
                        tracing::info!("source '{name}': a seek after the end restarts it");
                        continue;
                    }
                    break;
                }
                // #191: cooperative shutdown ends the stream cleanly.
                Err(Error::Shutdown) => {
                    tracing::info!("source '{name}': element requested shutdown");
                    broadcast_eos(&outputs).await;
                    for bridge in &output_bridges {
                        bridge.signal_eos();
                    }
                    break;
                }
                Err(e) => {
                    tracing::error!("source '{}': error: {}", name, e);
                    events.send_error(e.to_string(), Some(name.clone()));
                    // A failed source will never produce again. Downstream gets
                    // the reason: this used to send a plain EOS, which a sink
                    // could not tell apart from the stream simply ending.
                    let err = StreamError::new(&name, e.to_string());
                    broadcast_error(&outputs, &err).await;
                    for bridge in &output_bridges {
                        bridge.signal_error(err.clone());
                    }
                    return Err(e);
                }
            }
        }

        events.send_node_finished(&name, count);
        Ok(())
    }))
}

/// How a sink task turns a presented timestamp into the pipeline's
/// position, from the Time segment it last saw.
#[derive(Clone, Copy, Default)]
struct PositionMap {
    /// Reverse playback (#165): timestamps legitimately decrease.
    reverse: bool,
    /// [`SegmentEvent::stream_shift`] of that segment.
    shift: i64,
}

#[allow(clippy::too_many_arguments)]
fn spawn_sink_task(
    name: String,
    node_id: NodeId,
    mut element: Box<DynAsyncElement<'static>>,
    inputs: Vec<InputBranch>,
    input_bridges: Vec<Arc<AsyncRtBridge>>,
    events: EventSender,
    probe_registry: ProbeRegistry,
    tracers: TracerRegistry,
    position: Arc<AtomicU64>,
    own_epoch: Arc<AtomicU64>,
    pause_rx: watch::Receiver<bool>,
    upstream: Option<UpstreamHop>,
    bus: BusHandle,
    mut shed: ShedTracker,
    finish_timeout: Duration,
    share: TaskGuard,
) -> JoinHandle<Result<()>> {
    // Advance the shared last-presented-PTS cell. `max` keeps it monotonic
    // against decoder reordering; the FlushStop reset is what lets a backwards
    // seek move it backwards.
    //
    // The cell holds **stream time** (#346): the timestamp plus the current
    // segment's shift, which is zero wherever timestamps are positions in
    // the content and is not behind an HLS source.
    fn present(position: &AtomicU64, pts: ClockTime, map: PositionMap) {
        let Some(pts) = pts.to_option() else { return };
        let pts =
            ClockTime::from_nanos((pts.nanos() as i64).saturating_add(map.shift).max(0) as u64);
        if map.reverse {
            // Reverse playback (#165): PTS legitimately decrease; max-only
            // would freeze the reported position at the first frame.
            position.store(pts.nanos(), Ordering::Release);
            return;
        }
        let _ = position.try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            (cur == u64::MAX || pts.nanos() > cur).then_some(pts.nanos())
        });
    }

    /// Deliver one in-band event to the sink element, with the probe and
    /// position bookkeeping the event arms rely on. Shared by the running
    /// loop and the paused drain, so a flushing seek acts identically in
    /// both states.
    ///
    /// No `flush()` call here: a sink's flush *commits* buffered output (an
    /// Mp4FileSink finalizes the file) — the element decides what a
    /// flush-seek means for it.
    fn deliver_sink_event(
        element: &mut Box<DynAsyncElement<'static>>,
        event: Event,
        probe_registry: &ProbeRegistry,
        sink_pad: &crate::pipeline::probe::PadRef,
        position: &AtomicU64,
        map: &mut PositionMap,
        answered: &mut u64,
    ) {
        // The newest seek whose flush has reached this sink (#391), before
        // any probe can swallow the event: the ledger asks about the flush
        // having *arrived*, not about the element having seen it.
        if let Event::FlushStop(stop) = &event {
            *answered = (*answered).max(stop.epoch);
        }
        match probe_registry.invoke_event(sink_pad, &event, true) {
            ProbeReturn::Drop | ProbeReturn::Handled => return,
            _ => {}
        }
        match &event {
            Event::FlushStop(_) => {
                // Forget the pre-seek position; the Segment that follows
                // re-anchors it, and `present`'s max() starts fresh there.
                position.store(u64::MAX, Ordering::Release);
            }
            Event::Segment(seg) if seg.format == crate::event::SegmentFormat::Time => {
                // Reverse playback (#165) starts at the range's top.
                map.reverse = seg.rate < 0.0;
                map.shift = seg.stream_shift();
                let anchor = if map.reverse && seg.stop >= 0 {
                    seg.stop
                } else {
                    seg.start.max(0)
                };
                let anchor = anchor.saturating_add(map.shift).max(0) as u64;
                position.store(anchor, Ordering::Release);
            }
            _ => {}
        }
        let _ = element.handle_downstream_event(event);
    }

    let wind_down = share.wind_down();
    tokio::spawn(reporting(share, async move {
        let inline_dispatch = element.dispatches_inline();
        tracing::debug!("sink '{}' started", name);
        events.send_node_started(&name);

        let sink_pad = crate::pipeline::probe::PadRef::sink(node_id);
        let mut count: u64 = 0;
        // #221: which of the seven exits this task took. The two `return`
        // paths say goodbye where they stand; every `break` records it here
        // and the tail below does it once.
        let mut end_reason: Option<EndReason> = None;

        let n_inputs = inputs.len();
        tracing::debug!("sink '{}': {} inputs", name, n_inputs);
        if let Some(mut rx) = inputs.into_iter().next() {
            // Split the hop: tokio recv needs `&mut rx` while the parents
            // list stays shared with the handler calls.
            let (mut up_rx, up_parents, up_marker) = match upstream {
                Some(hop) => (Some(hop.rx), hop.parents, hop.marker),
                None => (None, Vec::new(), None),
            };
            let mut last_seek_epoch: u64 = 0;
            // Reverse playback (#165) and the stream-time shift (#346), from
            // the current segment.
            let mut position_map = PositionMap::default();
            // #163 phase B: set when this element converts a seek into another
            // format and forwards it upstream; cleared when the completion is
            // reported in the format the application asked in.
            let mut pending_translation: Option<PendingTranslation> = None;
            // #391: the newest seek epoch whose flush has arrived, and a
            // message taken while holding the end, to go round again.
            let mut answered: u64 = 0;
            let mut replay: Option<Message> = None;
            // Standard path: read from the link channel
            loop {
                wind_down.hold_if_cut().await;
                // Runtime pause (#156). Gating only the producers leaves the
                // queued stream ahead of this sink playing out (~2.6 s of
                // audio on a real pipeline), so the sink holds too: tell the
                // element once (AlsaSink silences its device), then drain
                // non-blockingly until resume — stale-epoch buffers drop (a
                // seek can land while paused), events act immediately (its
                // FlushStart must silence the device now, not at resume), and
                // the first fresh buffer is *stashed*, because pause is not
                // flush: it replays right after resume. Eos/Error end the
                // hold — a run that has ended stays ended, paused or not.
                //
                // A sink parked in `recv()` on an idle channel sees the gate
                // only with the next message; during playback the channel is
                // never idle, and an idle sink has nothing to silence.
                let msg = if let Some(msg) = replay.take() {
                    Some(msg)
                } else if *pause_rx.borrow() {
                    let _ = element.handle_downstream_event(Event::Pause);
                    let mut stashed: Option<Message> = None;
                    while *pause_rx.borrow() {
                        // Upstream events must keep moving while paused — a
                        // seek lands during pause by design (#71), and since
                        // #163 its path runs through this sink.
                        if let Some(rx_up) = up_rx.as_mut() {
                            while let Ok(event) = rx_up.try_recv() {
                                let _ = handle_upstream_hop(
                                    &name,
                                    &mut element,
                                    &event,
                                    &[],
                                    &sink_pad,
                                    &probe_registry,
                                    &own_epoch,
                                    &bus,
                                    &up_parents,
                                    up_marker.as_ref(),
                                    &mut last_seek_epoch,
                                    false,
                                    &mut pending_translation,
                                    None,
                                )
                                .await;
                            }
                        }
                        // A run that has ended stays ended, paused or not.
                        if matches!(stashed, Some(Message::Eos | Message::Error(_))) {
                            break;
                        }
                        // Holding a fresh buffer: stop draining (its
                        // successors keep FIFO order in the channel) and
                        // just wait for resume.
                        if stashed.is_some() {
                            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                            continue;
                        }
                        match rx.try_recv() {
                            Ok(Message::Buffer(buffer, epoch)) => {
                                if rx.is_stale(epoch, &own_epoch) {
                                    count += 1;
                                    tracers.notify_drop(&name);
                                } else {
                                    stashed = Some(Message::Buffer(buffer, epoch));
                                }
                            }
                            Ok(Message::Event(event)) => {
                                deliver_sink_event(
                                    &mut element,
                                    event,
                                    &probe_registry,
                                    &sink_pad,
                                    &position,
                                    &mut position_map,
                                    &mut answered,
                                );
                            }
                            Ok(terminal) => stashed = Some(terminal),
                            Err(TryRecvError::Empty) => {
                                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                            }
                            // Disconnected only fires once the queue is empty
                            // AND every sender is gone, so buffered messages
                            // still drain first. The recv below reports the
                            // close to the normal teardown arm.
                            Err(TryRecvError::Disconnected) => break,
                        }
                    }
                    let _ = element.handle_downstream_event(Event::Resume);
                    match stashed {
                        Some(m) => Some(m),
                        None => rx.recv().await,
                    }
                } else if up_rx.is_some() {
                    // Upstream events enter the graph here (#163): the sink
                    // is the dispatch point, offering each event to its
                    // element and forwarding unhandled ones toward the
                    // sources. `biased` polls the inbox first so control
                    // outruns queued data; both receives are cancel-safe, so
                    // the losing branch simply resumes next iteration.
                    let incoming = {
                        let rx_up = up_rx.as_mut().expect("checked above");
                        tokio::select! {
                            biased;
                            ev = rx_up.recv() => Incoming::Upstream(ev),
                            msg = rx.recv() => Incoming::Data(msg),
                        }
                    };
                    match incoming {
                        Incoming::Upstream(Some(event)) => {
                            let _ = handle_upstream_hop(
                                &name,
                                &mut element,
                                &event,
                                &[],
                                &sink_pad,
                                &probe_registry,
                                &own_epoch,
                                &bus,
                                &up_parents,
                                up_marker.as_ref(),
                                &mut last_seek_epoch,
                                false,
                                &mut pending_translation,
                                None,
                            )
                            .await;
                            continue;
                        }
                        Incoming::Upstream(None) => {
                            // Inbox closed (handle dropped): stop selecting.
                            up_rx = None;
                            continue;
                        }
                        Incoming::Data(msg) => msg,
                    }
                } else {
                    rx.recv().await
                };
                match msg {
                    Some(Message::Buffer(buffer, epoch)) => {
                        count += 1;
                        tracing::debug!("sink '{}': received buffer {}", name, count);
                        // Pre-seek data: queued ahead of the flush trio, shed
                        // at receive speed instead of presented (#157).
                        if rx.is_stale(epoch, &own_epoch) {
                            tracers.notify_drop(&name);
                            continue;
                        }
                        match probe_registry.invoke_buffer(&sink_pad, &buffer) {
                            ProbeReturn::Drop | ProbeReturn::Handled => continue,
                            _ => {}
                        }
                        tracers.notify_buffer(&name, &buffer);
                        let pts = buffer.metadata().pts;
                        match guard(
                            &name,
                            hybrid_process(&mut element, inline_dispatch, Some(buffer)),
                        )
                        .await
                        {
                            Ok(_) => {
                                shed.reset();
                                tracers.notify_buffer_processed(&name);
                                present(&position, pts, position_map);
                            }
                            // Same rule as the transform arm (gotcha 13): a sink
                            // that allocates — an encoder-backed sink, a sink
                            // with its own output arena — sheds the frame
                            // instead of killing a live pipeline.
                            Err(Error::PoolExhausted) => {
                                shed.record(&name, &tracers)?;
                            }
                            // #191: a cooperative shutdown request (the user
                            // closed the display window) is not a failure —
                            // wind the whole run down and exit clean; the run
                            // ends EndReason::Eos once the cascade drains.
                            Err(Error::Shutdown) => {
                                tracing::info!("sink '{name}': element requested shutdown");
                                // A cooperative shutdown ends the run as Eos
                                // (#191), so that is what the goodbye says.
                                finish_sink(
                                    &mut element,
                                    &name,
                                    EndReason::Eos,
                                    finish_timeout,
                                    &bus,
                                )
                                .await;
                                wind_down.begin();
                                return Ok(());
                            }
                            Err(e) => {
                                let reason =
                                    EndReason::Error(StreamError::new(name.clone(), e.to_string()));
                                finish_sink(&mut element, &name, reason, finish_timeout, &bus)
                                    .await;
                                events.send_error(e.to_string(), Some(name.clone()));
                                return Err(e);
                            }
                        }
                        // #184: a sink is the natural QoS origin — poll for
                        // an event it wants to send upstream. Routed toward
                        // the sources on the #163 transport; QoS is also
                        // mirrored onto the bus here, the single point where
                        // sink-originated traffic surfaces.
                        while let Some(event) = element.take_upstream_event() {
                            if let Event::Qos(qos) = &event {
                                bus.post_qos(qos);
                            }
                            if up_parents.is_empty() {
                                tracing::debug!(
                                    "sink '{name}': originated {} with no upstream peer",
                                    event.name()
                                );
                            } else {
                                forward_to_parents(&up_parents, &event, &bus);
                            }
                        }
                    }
                    Some(Message::Event(event)) => {
                        deliver_sink_event(
                            &mut element,
                            event,
                            &probe_registry,
                            &sink_pad,
                            &position,
                            &mut position_map,
                            &mut answered,
                        );
                    }
                    Some(Message::Eos) => {
                        // #391: a flushing seek this sink sent upstream may
                        // still come back as a flush — the seek and the end
                        // passed each other on the way, and the source
                        // that took the seek is restarting. Until the
                        // ledger says it will not, this end is not the end.
                        if let Some(marker) = up_marker.as_ref()
                            && marker.awaits_flush(answered)
                        {
                            tracing::debug!(
                                "sink '{name}': holding the end of the stream for a seek"
                            );
                            let backstop = tokio::time::sleep(HOLD_BACKSTOP);
                            tokio::pin!(backstop);
                            let resumed = loop {
                                let changed = marker.changed();
                                if !marker.awaits_flush(answered) {
                                    break None;
                                }
                                tokio::select! {
                                    biased;
                                    event = next_upstream(&mut up_rx) => match event {
                                        Some(event) => {
                                            let _ = handle_upstream_hop(
                                                &name,
                                                &mut element,
                                                &event,
                                                &[],
                                                &sink_pad,
                                                &probe_registry,
                                                &own_epoch,
                                                &bus,
                                                &up_parents,
                                                up_marker.as_ref(),
                                                &mut last_seek_epoch,
                                                false,
                                                &mut pending_translation,
                                                None,
                                            )
                                            .await;
                                        }
                                        None => up_rx = None,
                                    },
                                    msg = rx.recv() => match msg {
                                        Some(Message::Eos) => {}
                                        // The flush, as a rule: whatever it
                                        // is, the run goes on with it.
                                        other => break other,
                                    },
                                    () = changed => {}
                                    () = &mut backstop => {
                                        bus.post_warning(
                                            format!(
                                                "sink '{name}': a seek sent before the end \
                                                 of the stream was not answered in {}s; ending",
                                                HOLD_BACKSTOP.as_secs()
                                            ),
                                            None,
                                        );
                                        break None;
                                    }
                                }
                            };
                            if let Some(msg) = resumed {
                                replay = Some(msg);
                                continue;
                            }
                        }
                        tracing::debug!("sink '{}': EOS after {}", name, count);
                        // Deliver EOS to the element so sinks with external
                        // consumers (AppSink) can unblock them.
                        let _ = element.handle_downstream_event(crate::event::Event::Eos);
                        end_reason = Some(EndReason::Eos);
                        break;
                    }
                    Some(Message::Error(err)) => {
                        // The whole point of #85: the consumer learns the
                        // pipeline *failed*, not that the stream ended.
                        tracing::error!("sink '{}': upstream failed: {}", name, err);
                        end_reason = Some(EndReason::Error(err.clone()));
                        let _ = element.handle_downstream_event(crate::event::Event::Error(err));
                        break;
                    }
                    None => {
                        // Upstream now sends a terminal message before dropping
                        // its sender, so a bare close means the pipeline was
                        // aborted rather than that it ended.
                        tracing::debug!("sink '{}': channel closed after {}", name, count);
                        // The in-band event stays `Eos` — `Event` has no
                        // aborted variant and an AppSink consumer must still
                        // be released — but `finish()` is told the truth
                        // (#221), because that is the reason the executor
                        // itself will record.
                        let _ = element.handle_downstream_event(crate::event::Event::Eos);
                        end_reason = Some(EndReason::Aborted);
                        break;
                    }
                }
            }
        } else if let Some(bridge) = input_bridges.into_iter().next() {
            // Bridge path: read from RT→Async bridge. Observability mirrors the
            // channel path above; it used to be missing here entirely.
            loop {
                wind_down.hold_if_cut().await;
                // Drain all available buffers
                while let Some(buffer) = bridge.try_pop() {
                    // The drain never waits, so a cut lands only here.
                    wind_down.hold_if_cut().await;
                    count += 1;
                    match probe_registry.invoke_buffer(&sink_pad, &buffer) {
                        ProbeReturn::Drop | ProbeReturn::Handled => continue,
                        _ => {}
                    }
                    tracers.notify_buffer(&name, &buffer);
                    let pts = buffer.metadata().pts;
                    let result = guard(
                        &name,
                        hybrid_process(&mut element, inline_dispatch, Some(buffer)),
                    )
                    .await;
                    tracers.notify_buffer_processed(&name);
                    match result {
                        Ok(_) => {
                            shed.reset();
                            // RT bridges carry no events, so no segment can
                            // flip this path into reverse.
                            present(&position, pts, PositionMap::default());
                        }
                        // Mirrors the channel path: arena exhaustion is flow
                        // control, not failure.
                        Err(Error::PoolExhausted) => {
                            shed.record(&name, &tracers)?;
                        }
                        // #191: see the channel path.
                        Err(Error::Shutdown) => {
                            tracing::info!("sink '{name}': element requested shutdown");
                            // See the channel path.
                            finish_sink(&mut element, &name, EndReason::Eos, finish_timeout, &bus)
                                .await;
                            wind_down.begin();
                            return Ok(());
                        }
                        Err(e) => {
                            let reason =
                                EndReason::Error(StreamError::new(name.clone(), e.to_string()));
                            finish_sink(&mut element, &name, reason, finish_timeout, &bus).await;
                            events.send_error(e.to_string(), Some(name.clone()));
                            return Err(e);
                        }
                    }
                }
                // Check if we're done (EOS + empty)
                if bridge.is_done() {
                    // Same distinction as the channel path: an RT producer that
                    // failed left a reason on the bridge, and reporting a clean
                    // EOS instead would re-hide it for hybrid pipelines.
                    let event = match bridge.take_error() {
                        Some(err) => {
                            tracing::error!("sink '{}': upstream RT failed: {}", name, err);
                            crate::event::Event::Error(err)
                        }
                        None => {
                            tracing::info!("sink '{}': bridge EOS after {} buffers", name, count);
                            crate::event::Event::Eos
                        }
                    };
                    end_reason = Some(match &event {
                        crate::event::Event::Error(err) => EndReason::Error(err.clone()),
                        _ => EndReason::Eos,
                    });
                    let _ = element.handle_downstream_event(event);
                    break;
                }
                // Wait for more data or EOS signal
                match bridge.data_eventfd().wait_async().await {
                    Ok(()) => {}
                    Err(e) => {
                        tracing::error!("sink '{}': bridge eventfd error: {}", name, e);
                        end_reason = Some(EndReason::Error(StreamError::new(
                            name.clone(),
                            format!("bridge eventfd error: {e}"),
                        )));
                        break;
                    }
                }
            }
        }

        if let Some(reason) = end_reason {
            finish_sink(&mut element, &name, reason, finish_timeout, &bus).await;
        }

        events.send_node_finished(&name, count);
        Ok(())
    }))
}

#[allow(clippy::too_many_arguments)]
fn spawn_transform_task(
    name: String,
    node_id: NodeId,
    mut element: Box<DynAsyncElement<'static>>,
    inputs: Vec<InputBranch>,
    outputs: Vec<OutputBranch>,
    input_bridges: Vec<Arc<AsyncRtBridge>>,
    output_bridges: Vec<Arc<AsyncRtBridge>>,
    events: EventSender,
    probe_registry: ProbeRegistry,
    tracers: TracerRegistry,
    mut shed: ShedTracker,
    own_epoch: Arc<AtomicU64>,
    upstream: Option<UpstreamHop>,
    bus: BusHandle,
    share: TaskGuard,
) -> JoinHandle<Result<()>> {
    tokio::spawn(reporting(share, async move {
        let inline_dispatch = element.dispatches_inline();
        tracing::debug!("transform '{}' started", name);
        events.send_node_started(&name);

        let sink_pad = crate::pipeline::probe::PadRef::sink(node_id);
        let src_pad = crate::pipeline::probe::PadRef::src(node_id);
        let mut count: u64 = 0;

        /// Helper to send output buffer to all downstream channels and bridges.
        /// Returns whether anything downstream is still listening (#191):
        /// `false` means every channel receiver is gone (bridges count as
        /// alive — RT segments do not die this way). The source task has
        /// always stopped on this signal; transforms used to discard it and
        /// keep processing into closed channels forever, holding their own
        /// upstream open.
        async fn send_output(
            buffer: Buffer,
            epoch: u64,
            outputs: &[OutputBranch],
            output_bridges: &[Arc<AsyncRtBridge>],
            tracers: &TracerRegistry,
        ) -> bool {
            // Move the buffer into the common single-consumer case instead
            // of cloning for it and dropping the original (#142) — the
            // clone was a metadata copy plus six refcount atomics per
            // buffer per element for nothing.
            if output_bridges.is_empty() {
                return broadcast(outputs, buffer, epoch, tracers).await;
            }
            let connected = broadcast(outputs, buffer.clone(), epoch, tracers).await;
            let (last, rest) = output_bridges
                .split_last()
                .expect("output_bridges checked non-empty");
            for bridge in rest {
                let _ = bridge.push_async(buffer.clone()).await;
            }
            let _ = last.push_async(buffer).await;
            connected || !output_bridges.is_empty()
        }

        /// Helper to send EOS to all downstream channels and bridges.
        async fn send_eos(outputs: &[OutputBranch], output_bridges: &[Arc<AsyncRtBridge>]) {
            broadcast_eos(outputs).await;
            for bridge in output_bridges {
                bridge.signal_eos();
            }
        }

        /// Helper to send a terminal error downstream, in place of EOS.
        async fn send_error(
            outputs: &[OutputBranch],
            output_bridges: &[Arc<AsyncRtBridge>],
            error: &StreamError,
        ) {
            broadcast_error(outputs, error).await;
            for bridge in output_bridges {
                bridge.signal_error(error.clone());
            }
        }

        if let Some(mut rx) = inputs.into_iter().next() {
            // Epoch of the last accepted input. Outputs are stamped with this,
            // NOT with the global counter at send time: if a flush lands while
            // `process()` is running, its output came from pre-seek input and
            // must test stale downstream — a send-time global stamp would
            // launder it fresh.
            let mut in_epoch: u64 = 0;
            // Split the hop: tokio recv needs `&mut rx` while the parents
            // list stays shared with the handler calls.
            let (mut up_rx, up_parents, up_marker) = match upstream {
                Some(hop) => (Some(hop.rx), hop.parents, hop.marker),
                None => (None, Vec::new(), None),
            };
            let mut last_seek_epoch: u64 = 0;
            // #163 phase B: set when this element converts a seek into another
            // format and forwards it upstream; cleared when the completion is
            // reported in the format the application asked in.
            let mut pending_translation: Option<PendingTranslation> = None;
            // #391: what reopened a stream that had ended, to go round again.
            let mut replay: Option<Message> = None;
            // Standard path: read from the link channel
            loop {
                tracing::trace!("transform '{}': waiting for input", name);
                // Upstream events (seek and friends, #163) take priority:
                // this element may handle them (running the flush trio from
                // its own loop, preserving the epoch discipline) or forward
                // them toward the sources.
                let data = if let Some(msg) = replay.take() {
                    Some(msg)
                } else if up_rx.is_some() {
                    // `biased` polls the inbox first so control outruns queued
                    // data; both receives are cancel-safe, so the losing
                    // branch simply resumes next iteration.
                    let incoming = {
                        let rx_up = up_rx.as_mut().expect("checked above");
                        tokio::select! {
                            biased;
                            ev = rx_up.recv() => Incoming::Upstream(ev),
                            msg = rx.recv() => Incoming::Data(msg),
                        }
                    };
                    match incoming {
                        Incoming::Upstream(Some(event)) => {
                            let _ = handle_upstream_hop(
                                &name,
                                &mut element,
                                &event,
                                &outputs,
                                &src_pad,
                                &probe_registry,
                                &own_epoch,
                                &bus,
                                &up_parents,
                                up_marker.as_ref(),
                                &mut last_seek_epoch,
                                false,
                                &mut pending_translation,
                                None,
                            )
                            .await;
                            continue;
                        }
                        Incoming::Upstream(None) => {
                            // Inbox closed (handle dropped): stop selecting.
                            up_rx = None;
                            continue;
                        }
                        Incoming::Data(msg) => msg,
                    }
                } else {
                    rx.recv().await
                };
                match data {
                    Some(Message::Buffer(buffer, epoch)) => {
                        count += 1;
                        tracing::debug!(
                            "transform '{}': received buffer {} ({} bytes)",
                            name,
                            count,
                            buffer.len()
                        );

                        // Pre-seek data — shed at receive speed (#157).
                        if rx.is_stale(epoch, &own_epoch) {
                            tracers.notify_drop(&name);
                            continue;
                        }
                        // Outputs must stamp >= our own cell: a mid-graph
                        // seek handler (Queue2) bumps it while upstream
                        // never does (#163 phase C).
                        in_epoch = epoch.max(own_epoch.load(Ordering::Acquire));

                        // Sink-pad probes see the input before the element does.
                        match probe_registry.invoke_buffer(&sink_pad, &buffer) {
                            ProbeReturn::Drop | ProbeReturn::Handled => continue,
                            _ => {}
                        }

                        // LatencyTracer pairs notify_buffer with
                        // notify_buffer_processed, so the second call must land
                        // BEFORE send_output — otherwise a downstream
                        // send().await sits between them and back-pressure gets
                        // billed as this element's processing time.
                        tracers.notify_buffer(&name, &buffer);
                        let result = guard(
                            &name,
                            hybrid_process(&mut element, inline_dispatch, Some(buffer)),
                        )
                        .await;
                        tracers.notify_buffer_processed(&name);

                        match result {
                            Ok(Some(out)) => {
                                tracing::debug!(
                                    "transform '{}': produced output ({} bytes)",
                                    name,
                                    out.len()
                                );
                                match probe_registry.invoke_buffer(&src_pad, &out) {
                                    ProbeReturn::Drop | ProbeReturn::Handled => continue,
                                    _ => {}
                                }
                                shed.reset();
                                if !send_output(out, in_epoch, &outputs, &output_bridges, &tracers)
                                    .await
                                {
                                    // #191: nobody downstream is listening;
                                    // exiting drops our input rx so the
                                    // producer above stops too.
                                    tracing::info!(
                                        "transform '{name}': all downstream receivers \
                                         gone, stopping"
                                    );
                                    return Ok(());
                                }
                            }
                            Ok(None) => {
                                tracing::debug!(
                                    "transform '{}': no output for buffer {}",
                                    name,
                                    count
                                );
                                shed.reset();
                            }
                            // Arena exhaustion is flow control, not failure: the
                            // element had nowhere to put this buffer because
                            // downstream is still holding the last ones. Shed it
                            // and keep the pipeline alive.
                            Err(Error::PoolExhausted) => {
                                shed.record(&name, &tracers)?;
                            }
                            // #191: cooperative shutdown, not a failure.
                            Err(Error::Shutdown) => {
                                tracing::info!("transform '{name}': element requested shutdown");
                                broadcast_eos(&outputs).await;
                                for bridge in &output_bridges {
                                    bridge.signal_eos();
                                }
                                return Ok(());
                            }
                            Err(e) => {
                                tracing::error!("transform '{}': error: {}", name, e);
                                events.send_error(e.to_string(), Some(name.clone()));
                                // A failed transform stops processing. Downstream
                                // gets the *reason*, not a bare EOS that would
                                // read as a clean end of stream.
                                let err = StreamError::new(&name, e.to_string());
                                send_error(&outputs, &output_bridges, &err).await;
                                return Err(e);
                            }
                        }
                    }
                    Some(Message::Event(event)) => {
                        match probe_registry.invoke_event(&sink_pad, &event, true) {
                            ProbeReturn::Drop | ProbeReturn::Handled => continue,
                            _ => {}
                        }
                        if let Event::FlushStart = &event {
                            // Drain the element's internal state and *discard*
                            // it: pending reordered frames from before the
                            // seek must not surface after it. The stale
                            // backlog ahead of this event was epoch-dropped,
                            // so this runs before any fresh data arrives.
                            if let Err(e) = guard(&name, element.flush()).await {
                                tracing::warn!("flush error in '{}': {}", name, e);
                            }
                            shed.reset();
                        }
                        // The element sees every event and decides what goes
                        // on: `Some` forwards (the default), `None` consumes.
                        if let Some(fwd) = element.handle_downstream_event(event) {
                            match probe_registry.invoke_event(&src_pad, &fwd, true) {
                                ProbeReturn::Drop | ProbeReturn::Handled => continue,
                                _ => {}
                            }
                            broadcast_event(&outputs, &fwd).await;
                        }
                    }
                    Some(Message::Error(err)) => {
                        // Terminal: pass the reason on rather than flushing and
                        // reporting a clean end.
                        tracing::error!("transform '{}': upstream failed: {}", name, err);
                        send_error(&outputs, &output_bridges, &err).await;
                        break;
                    }
                    Some(Message::Eos) => {
                        tracing::info!(
                            "transform '{}': received EOS after {} buffers, flushing",
                            name,
                            count
                        );
                        // Flush any buffered data before propagating EOS
                        match guard(&name, element.flush()).await {
                            Ok(output) => {
                                let buffers = match output {
                                    Output::None => vec![],
                                    Output::Single(b) => vec![b],
                                    Output::Multiple(v) => v,
                                };
                                tracing::info!(
                                    "transform '{}': flush produced {} buffers",
                                    name,
                                    buffers.len()
                                );
                                for buffer in buffers {
                                    let _ = send_output(
                                        buffer,
                                        in_epoch,
                                        &outputs,
                                        &output_bridges,
                                        &tracers,
                                    )
                                    .await;
                                }
                            }
                            Err(e) => {
                                tracing::warn!("flush error in '{}': {}", name, e);
                            }
                        }
                        send_eos(&outputs, &output_bridges).await;
                        // #391: see spawn_source_task's end. A seek can
                        // still come up through here and a flush back down.
                        if up_marker.is_none() || !output_bridges.is_empty() {
                            break;
                        }
                        let resumed = loop {
                            tokio::select! {
                                biased;
                                event = next_upstream(&mut up_rx) => match event {
                                    Some(event) => {
                                        let _ = handle_upstream_hop(
                                            &name,
                                            &mut element,
                                            &event,
                                            &outputs,
                                            &src_pad,
                                            &probe_registry,
                                            &own_epoch,
                                            &bus,
                                            &up_parents,
                                            up_marker.as_ref(),
                                            &mut last_seek_epoch,
                                            false,
                                            &mut pending_translation,
                                            None,
                                        )
                                        .await;
                                    }
                                    None => up_rx = None,
                                },
                                msg = rx.recv() => match msg {
                                    Some(Message::Eos) => {}
                                    other => break other,
                                },
                                () = downstream_gone(&outputs) => break None,
                            }
                        };
                        match resumed {
                            Some(msg) => {
                                replay = Some(msg);
                                continue;
                            }
                            None => break,
                        }
                    }
                    None => {
                        send_eos(&outputs, &output_bridges).await;
                        break;
                    }
                }
            }
        } else if let Some(bridge) = input_bridges.into_iter().next() {
            // Bridge path: read from RT→Async bridge.
            //
            // Observability here mirrors the channel path above, including the
            // notify_buffer_processed-before-send_output ordering. It used to
            // be absent entirely, so putting an element on an RT thread — the
            // elements most worth measuring — made it invisible to probes and
            // to LatencyTracer.
            //
            // Flush/pause do not cross bridges: the RT path carries no events,
            // so bridge buffers have no epoch of their own. Outputs are
            // stamped with the current global — RT-fed subtrees cannot seek,
            // so nothing they emit is ever pre-seek.
            loop {
                while let Some(buffer) = bridge.try_pop() {
                    count += 1;

                    match probe_registry.invoke_buffer(&sink_pad, &buffer) {
                        ProbeReturn::Drop | ProbeReturn::Handled => continue,
                        _ => {}
                    }

                    tracers.notify_buffer(&name, &buffer);
                    let result = guard(
                        &name,
                        hybrid_process(&mut element, inline_dispatch, Some(buffer)),
                    )
                    .await;
                    tracers.notify_buffer_processed(&name);

                    match result {
                        Ok(Some(out)) => {
                            match probe_registry.invoke_buffer(&src_pad, &out) {
                                ProbeReturn::Drop | ProbeReturn::Handled => continue,
                                _ => {}
                            }
                            shed.reset();
                            let epoch = own_epoch.load(Ordering::Acquire);
                            if !send_output(out, epoch, &outputs, &output_bridges, &tracers).await {
                                // #191: see the channel path.
                                tracing::info!(
                                    "transform '{name}': all downstream receivers gone, \
                                     stopping"
                                );
                                return Ok(());
                            }
                        }
                        Ok(None) => shed.reset(),
                        // Shed rather than die — see the channel path above.
                        Err(Error::PoolExhausted) => {
                            shed.record(&name, &tracers)?;
                        }
                        // #191: see the channel path.
                        Err(Error::Shutdown) => {
                            tracing::info!("transform '{name}': element requested shutdown");
                            broadcast_eos(&outputs).await;
                            for bridge in &output_bridges {
                                bridge.signal_eos();
                            }
                            return Ok(());
                        }
                        Err(e) => {
                            events.send_error(e.to_string(), Some(name.clone()));
                            // This arm used to return without telling anyone
                            // downstream, so every sink below it hung.
                            let err = StreamError::new(&name, e.to_string());
                            send_error(&outputs, &output_bridges, &err).await;
                            return Err(e);
                        }
                    }
                }
                if bridge.is_done() {
                    // Flush
                    match guard(&name, element.flush()).await {
                        Ok(output) => {
                            let buffers = match output {
                                Output::None => vec![],
                                Output::Single(b) => vec![b],
                                Output::Multiple(v) => v,
                            };
                            for buffer in buffers {
                                let epoch = own_epoch.load(Ordering::Acquire);
                                let _ =
                                    send_output(buffer, epoch, &outputs, &output_bridges, &tracers)
                                        .await;
                            }
                        }
                        Err(e) => {
                            tracing::warn!("flush error in '{}': {}", name, e);
                        }
                    }
                    match bridge.take_error() {
                        Some(err) => send_error(&outputs, &output_bridges, &err).await,
                        None => send_eos(&outputs, &output_bridges).await,
                    }
                    break;
                }
                match bridge.data_eventfd().wait_async().await {
                    Ok(()) => {}
                    Err(e) => {
                        tracing::error!("transform '{}': bridge eventfd error: {}", name, e);
                        break;
                    }
                }
            }
        }

        events.send_node_finished(&name, count);
        Ok(())
    }))
}

#[allow(clippy::too_many_arguments)]
/// Deliver one routed demuxer buffer to its pad's links — and only those.
///
/// This is the #76 fix: buffers used to be broadcast to *every* pad, so a
/// two-branch A/V demuxer sent audio down the video branch and vice versa.
/// A buffer routed to a pad with no links is dropped (rate-limited warn); an
/// empty pad name is the legacy escape hatch and broadcasts to all pads.
async fn route_demux_buffer(
    name: &str,
    pad: &str,
    buffer: Buffer,
    epoch: u64,
    outputs_by_pad: &HashMap<String, Vec<OutputBranch>>,
    tracers: &TracerRegistry,
    unrouted: &mut u64,
    segment_pads: &mut HashSet<String>,
    node_origin: &mut Option<SegmentEvent>,
    reanchor: Option<&PadReanchor>,
    stream_origin: Option<i64>,
    src_pad: &crate::pipeline::probe::PadRef,
    probes: &ProbeRegistry,
) -> (Option<SegmentEvent>, bool) {
    let mut anchored = None;
    // #191: whether the routed pad still has a live receiver. The source
    // task has always stopped on all-receivers-gone; demuxer nodes used to
    // discard this and read the whole file into closed channels.
    let mut connected = true;
    match outputs_by_pad.get(pad) {
        Some(branches) => {
            // Lazy initial segment, anchored once for the whole node and
            // emitted to each pad as it first produces (#165, #265). Pads
            // used to anchor independently, which erased the offset between
            // the streams — see `anchor_segment_for`.
            if segment_pads.insert(pad.to_string()) {
                let seg = node_origin
                    .get_or_insert_with(|| anchor_segment_for(&buffer, reanchor, stream_origin))
                    .clone();
                emit_event(branches, src_pad, probes, Event::Segment(seg.clone())).await;
                anchored = Some(seg);
            }
            connected = broadcast(branches, buffer, epoch, tracers).await;
        }
        None if pad.is_empty() => {
            // Legacy broadcast pad: one shared segment for every branch.
            if segment_pads.insert(String::new()) {
                let seg = node_origin
                    .get_or_insert_with(|| anchor_segment_for(&buffer, reanchor, stream_origin))
                    .clone();
                for branches in outputs_by_pad.values() {
                    emit_event(branches, src_pad, probes, Event::Segment(seg.clone())).await;
                }
                anchored = Some(seg);
            }
            connected = false;
            for branches in outputs_by_pad.values() {
                connected |= broadcast(branches, buffer.clone(), epoch, tracers).await;
            }
            connected |= outputs_by_pad.is_empty();
        }
        None => {
            tracers.notify_drop(name);
            *unrouted += 1;
            if is_power_of_ten(*unrouted) {
                tracing::warn!(
                    "demuxer '{name}': no links on pad '{pad}', dropping its buffers \
                     ({unrouted} so far) — link it with link_pads(demux, \"{pad}\", ..)"
                );
            }
        }
    }
    (anchored, connected)
}

/// Emit a downstream event a demuxer staged for itself (`with_loop`'s silent
/// rewind, #265) on every pad, before the buffers of the call that staged it.
///
/// A Time `Segment` is completed here rather than by the element: the running
/// time already consumed under the outgoing segment lives in the node's
/// [`SegmentTracker`], not in the demuxer, and it is what keeps running time
/// monotonic across the rewind. A demuxer stages `base = 0` and gets the
/// accumulated base filled in — the same rule a non-flushing seek's successor
/// segment follows.
async fn emit_staged_downstream(
    event: Event,
    outputs_by_pad: &HashMap<String, Vec<OutputBranch>>,
    src_pad: &crate::pipeline::probe::PadRef,
    probes: &ProbeRegistry,
    tracker: &mut SegmentTracker,
    segment_pads: &mut HashSet<String>,
) {
    let event = match event {
        Event::Segment(mut seg) if seg.format == crate::event::SegmentFormat::Time => {
            if seg.base == 0 {
                seg.base = tracker.accumulated_base();
            }
            Event::Segment(seg)
        }
        other => other,
    };
    // The src-pad probe sees it once, not once per pad — it is one event —
    // and before the bookkeeping, so a probe that drops it does not leave
    // the tracker believing a segment went out that never did.
    match probes.invoke_event(src_pad, &event, true) {
        ProbeReturn::Drop | ProbeReturn::Handled => return,
        _ => {}
    }
    if let Event::Segment(seg) = &event {
        tracker.installed(seg);
        // The segment covers every pad, so no pad may re-anchor on its own
        // afterwards.
        segment_pads.extend(outputs_by_pad.keys().cloned());
    }
    // Every pad at once, for the reason `broadcast_control` fans out that
    // way: a pad whose link is full must not hold up the pad next to it —
    // the one that would drain it.
    futures::future::join_all(
        outputs_by_pad
            .values()
            .map(|branches| broadcast_event(branches, &event)),
    )
    .await;
}

/// [`emit_staged_downstream`] for a **fed** demuxer (#343).
///
/// A fed demuxer stages a segment when its input's timeline breaks under it —
/// an HLS discontinuity, a spliced file, a clock that jumps. It is the same
/// hand-off as `with_loop`'s rewind, with two things only this branch has:
///
/// - `pad_reanchor`, the shape a translated seek left on the output timeline.
///   Its *rate* is sticky by design (see [`PadReanchor`]) and survives the
///   break; its `stop` does not — a stop is a position on the old timeline.
/// - `tracker_needs_install`, which says the next pad to anchor should install
///   the node's tracker segment. The staged segment just did, for every pad.
///
/// Called after `process_demux` and **before that call's buffers are routed**,
/// which is the contract the element orders its output around.
#[allow(clippy::too_many_arguments)]
async fn emit_staged_downstream_fed(
    mut element: &mut DynAsyncElement<'static>,
    outputs_by_pad: &HashMap<String, Vec<OutputBranch>>,
    src_pad: &crate::pipeline::probe::PadRef,
    probes: &ProbeRegistry,
    tracker: &mut SegmentTracker,
    segment_pads: &mut HashSet<String>,
    pad_reanchor: Option<&PadReanchor>,
    tracker_needs_install: &mut bool,
    stream_mapped: bool,
) {
    let Some(event) = element.take_downstream_event() else {
        return;
    };
    let event = match event {
        Event::Segment(seg) if seg.format == crate::event::SegmentFormat::Time => {
            *tracker_needs_install = false;
            // #346: where the node's position is the content's and not the
            // timestamps', a break in the timestamps is not a break in the
            // content. The new timeline takes up where the old one stopped.
            let seg = match tracker.stream_position() {
                Some(position) if stream_mapped => seg.with_stream_time(position),
                _ => seg,
            };
            Event::Segment(match pad_reanchor {
                Some(r) => seg.with_rate(r.rate),
                None => seg,
            })
        }
        other => other,
    };
    emit_staged_downstream(
        event,
        outputs_by_pad,
        src_pad,
        probes,
        tracker,
        segment_pads,
    )
    .await;
}

#[allow(clippy::too_many_arguments)]
fn spawn_demuxer_task(
    name: String,
    node_id: NodeId,
    mut element: Box<DynAsyncElement<'static>>,
    inputs: Vec<InputBranch>,
    outputs_by_pad: HashMap<String, Vec<OutputBranch>>,
    events: EventSender,
    probe_registry: ProbeRegistry,
    tracers: TracerRegistry,
    stop: Arc<AtomicBool>,
    mut upstream: Option<UpstreamHop>,
    own_epoch: Arc<AtomicU64>,
    pause_rx: watch::Receiver<bool>,
    bus: BusHandle,
    warn_unhandled_seek: bool,
    share: TaskGuard,
) -> JoinHandle<Result<()>> {
    tokio::spawn(reporting(share, async move {
        let inline_dispatch = element.dispatches_inline();
        tracing::debug!("demuxer '{}' started", name);
        events.send_node_started(&name);

        let sink_pad = crate::pipeline::probe::PadRef::sink(node_id);
        let src_pad = crate::pipeline::probe::PadRef::src(node_id);
        let mut count: u64 = 0;
        let mut unrouted: u64 = 0;
        // Control events (seek) broadcast their flush sequence to every pad.
        let all_branches: Vec<OutputBranch> = outputs_by_pad.values().flatten().cloned().collect();

        // #165: this node OWNS its pads' StreamStart/Segment — eager
        // per-pad StreamStart now, the node's one lazy Segment at each pad's
        // first
        // buffer. Upstream StreamStart/Segment (a fed demuxer's byte-domain
        // input) is offered to the element and swallowed below.
        for (pad, branches) in &outputs_by_pad {
            emit_event(
                branches,
                &src_pad,
                &probe_registry,
                Event::StreamStart(StreamStartEvent::new(format!("{name}/{pad}"))),
            )
            .await;
        }
        let mut segment_pads: HashSet<String> = HashSet::new();
        // One Time segment for the node, emitted to each pad as it first
        // produces (#265): streams demuxed from one container share a
        // timeline, so they must share an origin or the offset between them
        // is lost. Cleared wherever `segment_pads` is.
        let mut node_origin: Option<SegmentEvent> = None;
        // #191: pads whose every receiver is gone. When all linked pads are
        // dead there is nobody left to feed — stop instead of reading the
        // whole stream into closed channels.
        let mut dead_pads: HashSet<String> = HashSet::new();
        // #165: source-style demuxers accumulate non-flushing-seek base like
        // sources. One tracker for the node (max PTS across pads -- the seek
        // segment is broadcast to all pads anyway); ~one frame of A/V skew
        // in base is a documented approximation.
        let mut segment_tracker = SegmentTracker::default();
        // Fed branch only (#165): the translated seek's segment shape for
        // pad re-anchors, and whether the next pad anchor should (re)install
        // into the tracker — true at start and after every un-anchor, so
        // "one node, one base" survives re-anchor cycles.
        let mut pad_reanchor: Option<PadReanchor> = None;
        let mut tracker_needs_install = true;
        let mut segment_seek: Option<ActiveSegmentSeek> = None;
        let mut last_seek_epoch: u64 = 0;
        // #163 phase B: set when this element converts a seek into another
        // format and forwards it upstream; cleared when the completion is
        // reported in the format the application asked in.
        let mut pending_translation: Option<PendingTranslation> = None;
        // #346: where in the content the input resumes, when the source
        // says — its last Time segment's start. `None` behind a source that
        // counts in bytes, where the timestamps are all the position there
        // is. See `stream_anchor`.
        let mut stream_origin: Option<i64> = None;

        if let Some(mut rx) = inputs.into_iter().next() {
            // Same input-epoch rule as spawn_transform_task: outputs carry the
            // epoch of the input they came from.
            let mut in_epoch: u64 = 0;
            let (mut up_rx, up_parents, up_marker) = match upstream {
                Some(hop) => (Some(hop.rx), hop.parents, hop.marker),
                None => (None, Vec::new(), None),
            };
            // #391: what reopened a stream that had ended, to go round again.
            let mut replay: Option<Message> = None;
            loop {
                // Upstream events from downstream take priority (#163):
                // handle or forward them between data messages.
                let data = if let Some(msg) = replay.take() {
                    Some(msg)
                } else if up_rx.is_some() {
                    // `biased` polls the inbox first so control outruns queued
                    // data; both receives are cancel-safe, so the losing
                    // branch simply resumes next iteration.
                    let incoming = {
                        let rx_up = up_rx.as_mut().expect("checked above");
                        tokio::select! {
                            biased;
                            ev = rx_up.recv() => Incoming::Upstream(ev),
                            msg = rx.recv() => Incoming::Data(msg),
                        }
                    };
                    match incoming {
                        Incoming::Upstream(Some(event)) => {
                            let _ = handle_upstream_hop(
                                &name,
                                &mut element,
                                &event,
                                &all_branches,
                                &src_pad,
                                &probe_registry,
                                &own_epoch,
                                &bus,
                                &up_parents,
                                up_marker.as_ref(),
                                &mut last_seek_epoch,
                                warn_unhandled_seek,
                                &mut pending_translation,
                                Some(&mut segment_tracker),
                            )
                            .await;
                            continue;
                        }
                        Incoming::Upstream(None) => {
                            // Inbox closed (handle dropped): stop selecting.
                            up_rx = None;
                            continue;
                        }
                        Incoming::Data(msg) => msg,
                    }
                } else {
                    rx.recv().await
                };
                match data {
                    Some(Message::Buffer(buffer, epoch)) => {
                        count += 1;

                        // Pre-seek data — shed at receive speed (#157).
                        if rx.is_stale(epoch, &own_epoch) {
                            tracers.notify_drop(&name);
                            continue;
                        }
                        // Outputs must stamp >= our own cell: a mid-graph
                        // seek handler (Queue2) bumps it while upstream
                        // never does (#163 phase C).
                        in_epoch = epoch.max(own_epoch.load(Ordering::Acquire));

                        // #346: the source's Time segment places the
                        // *content* only when its buffers place nothing —
                        // `HlsSrc`'s bytes are unstamped, and its segment is
                        // all it says about where they are. A source that
                        // stamps its buffers (a transport stream off a
                        // socket, stamped at arrival) has a Time segment
                        // too, and that one is about its own stamps: no
                        // position in any content, and nothing to map onto.
                        if buffer.metadata().pts != ClockTime::NONE {
                            stream_origin = None;
                        }

                        match probe_registry.invoke_buffer(&sink_pad, &buffer) {
                            ProbeReturn::Drop | ProbeReturn::Handled => continue,
                            _ => {}
                        }

                        // Same ordering rule as spawn_transform_task: the
                        // processed notification must land before the
                        // broadcast, or downstream back-pressure is billed as
                        // demux time.
                        tracers.notify_buffer(&name, &buffer);
                        let result = guard(
                            &name,
                            hybrid_process_demux(&mut element, inline_dispatch, Some(buffer)),
                        )
                        .await;
                        tracers.notify_buffer_processed(&name);

                        // ACCURATE refinement (#173): the element saw the
                        // first post-flush PTS inside `process_demux` and may
                        // have staged a corrected seek. Collect it BEFORE the
                        // routing loop — a pending correction means this
                        // batch is the mis-landed round, whose SeekDone must
                        // be held (the next round re-arms the same
                        // `pending_translation`).
                        let refining = match element.take_upstream_event() {
                            Some(event) if !up_parents.is_empty() => {
                                tracing::debug!(
                                    "demuxer '{}': forwarding refined {} upstream",
                                    name,
                                    event.name()
                                );
                                // In the ledger before it leaves (#391): the
                                // round is a seek no sink sent, and a sink
                                // holding its end must know a flush may
                                // still come of it.
                                if let (Some(marker), Event::Seek(seek)) =
                                    (up_marker.as_ref(), &event)
                                    && seek.flags.contains(crate::event::SeekFlags::FLUSH)
                                {
                                    marker.record(seek.epoch(), Did::Forwarded(seek.epoch()));
                                }
                                forward_to_parents(&up_parents, &event, &bus);
                                true
                            }
                            Some(event) => {
                                bus.post_warning(
                                    format!(
                                        "'{name}' staged an upstream {} but has no \
                                         upstream peer — dropped",
                                        event.name()
                                    ),
                                    None,
                                );
                                false
                            }
                            None => false,
                        };

                        // #343: the element crossed a discontinuity and
                        // staged the segment that re-anchors its pads on the
                        // new timeline. Ahead of this call's buffers — they
                        // are the new timeline's first.
                        emit_staged_downstream_fed(
                            &mut element,
                            &outputs_by_pad,
                            &src_pad,
                            &probe_registry,
                            &mut segment_tracker,
                            &mut segment_pads,
                            pad_reanchor.as_ref(),
                            &mut tracker_needs_install,
                            stream_origin.is_some(),
                        )
                        .await;

                        match result {
                            Ok(DemuxResult::Routed(routed)) => {
                                for (pad, out) in routed {
                                    match probe_registry.invoke_buffer(&src_pad, &out) {
                                        ProbeReturn::Drop | ProbeReturn::Handled => continue,
                                        _ => {}
                                    }
                                    let pts = out.metadata().pts;
                                    let (anchored, connected) = route_demux_buffer(
                                        &name,
                                        &pad,
                                        out,
                                        in_epoch,
                                        &outputs_by_pad,
                                        &tracers,
                                        &mut unrouted,
                                        &mut segment_pads,
                                        &mut node_origin,
                                        pad_reanchor.as_ref(),
                                        stream_origin,
                                        &src_pad,
                                        &probe_registry,
                                    )
                                    .await;
                                    if !connected {
                                        dead_pads.insert(pad.clone());
                                    }
                                    // Same "one node, one base" rule as the
                                    // source-style branch: the first pad
                                    // anchoring after an un-anchor installs
                                    // the node's tracker segment (#165).
                                    if let Some(seg) = &anchored
                                        && tracker_needs_install
                                    {
                                        segment_tracker.installed(seg);
                                        tracker_needs_install = false;
                                    }
                                    segment_tracker.observe(pts);
                                    // #163 phase B: a seek this demuxer
                                    // translated completes here, not at the
                                    // source. The source answered in BYTES,
                                    // which is not the question the
                                    // application asked; the first post-flush
                                    // buffer's PTS is the honest landing in
                                    // the format it did ask in. A seek still
                                    // being refined does not complete (#173).
                                    // Not before the seek's own flush has
                                    // come down either: a buffer that
                                    // anchors ahead of it is the timeline
                                    // being left.
                                    if anchored.is_some()
                                        && !refining
                                        && pending_translation
                                            .as_ref()
                                            .is_some_and(PendingTranslation::answered)
                                        && let Some(pt) = pending_translation.take()
                                        && pt.announce
                                    {
                                        bus.post(crate::pipeline::bus::MessageKind::SeekDone {
                                            seqnum: pt.seqnum,
                                            source: name.clone(),
                                            format: pt.format,
                                            position: pts.to_option().map(|p| p.nanos()),
                                        });
                                    }
                                }
                            }
                            // Input-driven demuxers do not signal these; treat
                            // them as "nothing to emit" rather than inventing
                            // an early end of stream.
                            Ok(DemuxResult::WouldBlock | DemuxResult::Eos) => {}
                            // #191: cooperative shutdown, not a failure.
                            Err(Error::Shutdown) => {
                                tracing::info!("demuxer '{name}': element requested shutdown");
                                for branches in outputs_by_pad.values() {
                                    broadcast_eos(branches).await;
                                }
                                return Ok(());
                            }
                            Err(e) => {
                                events.send_error(e.to_string(), Some(name.clone()));
                                // Used to return without telling any of the
                                // output pads, so every branch below hung.
                                let err = StreamError::new(&name, e.to_string());
                                for branches in outputs_by_pad.values() {
                                    broadcast_error(branches, &err).await;
                                }
                                return Err(e);
                            }
                        }
                        // #191: every linked pad lost its receivers — stop
                        // feeding closed channels. Exiting drops our input
                        // rx, which is what lets the producer above stop.
                        if !dead_pads.is_empty()
                            && outputs_by_pad.keys().all(|p| dead_pads.contains(p))
                        {
                            tracing::info!(
                                "demuxer '{name}': all downstream receivers gone, stopping"
                            );
                            return Ok(());
                        }
                    }
                    Some(Message::Event(event)) => {
                        match probe_registry.invoke_event(&sink_pad, &event, true) {
                            ProbeReturn::Drop | ProbeReturn::Handled => continue,
                            _ => {}
                        }
                        if let Event::FlushStart = &event {
                            // Discard buffered state; stale inputs ahead of
                            // this event were already epoch-dropped.
                            if let Err(e) = guard(&name, element.flush_demux()).await {
                                tracing::warn!("flush error in '{}': {}", name, e);
                            }
                        }
                        // #165: an in-band Segment from upstream marks the
                        // exact boundary where the input timeline changed.
                        // While a translated seek is pending, that boundary
                        // is where the pads re-anchor with the original
                        // seek's shape — rate, stop, and (for a NON-flushing
                        // seek, whose only boundary marker this is: no
                        // FlushStop ever comes back) the base accumulated
                        // through the queued drain, taken here so running
                        // time stays monotonic across the FIFO boundary.
                        if let Event::Segment(seg) = &event {
                            stream_origin = (seg.format == crate::event::SegmentFormat::Time)
                                .then_some(seg.start.max(0));
                        }
                        // A translation is pending until the source answers
                        // it — and a segment in some other format is not the
                        // answer. A demuxer that does not yet know what its
                        // source counts in passes a TIME seek on as it is
                        // (#346); behind a byte source nobody takes it, and
                        // the next segment down is the stream's own opening
                        // one. Re-anchoring the pads around the target of a
                        // seek that never happened would clip the head off
                        // the stream.
                        if let Event::Segment(seg) = &event
                            && pending_translation
                                .as_ref()
                                .is_some_and(|pt| pt.forwarded != seg.format)
                        {
                            pending_translation = None;
                        }
                        if let Event::FlushStop(stop) = &event
                            && let Some(pt) = &mut pending_translation
                            && stop.epoch >= pt.epoch
                        {
                            pt.flushed = true;
                        }
                        if let Event::Segment(_) = &event
                            && let Some(pt) = &pending_translation
                            && pt.answered()
                        {
                            pad_reanchor = Some(PadReanchor {
                                rate: pt.rate,
                                base: if pt.flushing {
                                    0
                                } else {
                                    segment_tracker.accumulated_base()
                                },
                                stop: pt.stop.map(ClockTime::from_nanos),
                                start: pt.target.map(ClockTime::from_nanos),
                            });
                            segment_pads.clear();
                            node_origin = None;
                            tracker_needs_install = true;
                        }
                        // Events go to every output pad, like EOS does.
                        if let Some(fwd) = element.handle_downstream_event(event) {
                            match &fwd {
                                // This node owns its pads' stream identity:
                                // the input-side StreamStart/Segment describe
                                // the upstream (byte) domain, and forwarding
                                // them would mislabel the elementary streams.
                                // The element saw them above — that is the
                                // hook a TIME→BYTES-translating demuxer will
                                // use (#163 phase B). Swallowed before the
                                // src-pad probes: they never reach the wire.
                                Event::StreamStart(_) | Event::Segment(_) => {
                                    tracing::debug!(
                                        "demuxer '{name}': swallowing upstream {}",
                                        fwd.name()
                                    );
                                    continue;
                                }
                                // After an upstream flush (e.g. a byte seek on
                                // the source below a fed demuxer), the node
                                // re-anchors with a fresh Time segment — one
                                // origin, told to each pad as it produces
                                // (#265).
                                Event::FlushStop(_) => {
                                    segment_pads.clear();
                                    node_origin = None;
                                    tracker_needs_install = true;
                                }
                                _ => {}
                            }
                            match probe_registry.invoke_event(&src_pad, &fwd, true) {
                                ProbeReturn::Drop | ProbeReturn::Handled => continue,
                                _ => {}
                            }
                            for branches in outputs_by_pad.values() {
                                broadcast_event(branches, &fwd).await;
                            }
                        }
                    }
                    Some(Message::Error(err)) => {
                        tracing::error!("demuxer '{}': upstream failed: {}", name, err);
                        for branches in outputs_by_pad.values() {
                            broadcast_error(branches, &err).await;
                        }
                        break;
                    }
                    ended @ (Some(Message::Eos) | None) => {
                        // Drain the demuxer through the routed path
                        // (process_demux(None) → Demuxer::produce), so a
                        // trailing partial frame keeps its pad — the old
                        // flush() broadcast sent it down every branch.
                        loop {
                            let drained = guard(
                                &name,
                                hybrid_process_demux(&mut element, inline_dispatch, None),
                            )
                            .await;
                            // A stream that ends right after a discontinuity
                            // still owes its last buffers their segment.
                            emit_staged_downstream_fed(
                                &mut element,
                                &outputs_by_pad,
                                &src_pad,
                                &probe_registry,
                                &mut segment_tracker,
                                &mut segment_pads,
                                pad_reanchor.as_ref(),
                                &mut tracker_needs_install,
                                stream_origin.is_some(),
                            )
                            .await;
                            match drained {
                                Ok(DemuxResult::Routed(routed)) if !routed.is_empty() => {
                                    for (pad, out) in routed {
                                        let _ = route_demux_buffer(
                                            &name,
                                            &pad,
                                            out,
                                            in_epoch,
                                            &outputs_by_pad,
                                            &tracers,
                                            &mut unrouted,
                                            &mut segment_pads,
                                            &mut node_origin,
                                            pad_reanchor.as_ref(),
                                            stream_origin,
                                            &src_pad,
                                            &probe_registry,
                                        )
                                        .await;
                                    }
                                }
                                Ok(_) => break,
                                Err(e) => {
                                    tracing::warn!("EOS drain error in '{}': {}", name, e);
                                    break;
                                }
                            }
                        }
                        // A *fed* demuxer's `produce` is never called, so the
                        // loop above drained nothing; whatever its parser was
                        // still assembling comes out here, on its own pad.
                        match guard(&name, element.flush_demux()).await {
                            Ok(routed) => {
                                for (pad, out) in routed {
                                    let _ = route_demux_buffer(
                                        &name,
                                        &pad,
                                        out,
                                        in_epoch,
                                        &outputs_by_pad,
                                        &tracers,
                                        &mut unrouted,
                                        &mut segment_pads,
                                        &mut node_origin,
                                        pad_reanchor.as_ref(),
                                        stream_origin,
                                        &src_pad,
                                        &probe_registry,
                                    )
                                    .await;
                                }
                            }
                            Err(e) => tracing::warn!("EOS flush error in '{}': {}", name, e),
                        }
                        for branches in outputs_by_pad.values() {
                            broadcast_eos(branches).await;
                        }
                        // #391: see spawn_source_task's end. (A closed input
                        // is not an end anyone can seek back from.)
                        if ended.is_none() || up_marker.is_none() {
                            break;
                        }
                        let resumed = loop {
                            tokio::select! {
                                biased;
                                event = next_upstream(&mut up_rx) => match event {
                                    Some(event) => {
                                        let _ = handle_upstream_hop(
                                            &name,
                                            &mut element,
                                            &event,
                                            &all_branches,
                                            &src_pad,
                                            &probe_registry,
                                            &own_epoch,
                                            &bus,
                                            &up_parents,
                                            up_marker.as_ref(),
                                            &mut last_seek_epoch,
                                            warn_unhandled_seek,
                                            &mut pending_translation,
                                            Some(&mut segment_tracker),
                                        )
                                        .await;
                                    }
                                    None => up_rx = None,
                                },
                                msg = rx.recv() => match msg {
                                    Some(Message::Eos) => {}
                                    other => break other,
                                },
                                () = downstream_gone(&all_branches) => break None,
                            }
                        };
                        match resumed {
                            Some(msg) => {
                                replay = Some(msg);
                                continue;
                            }
                            None => break,
                        }
                    }
                }
            }
        } else {
            // Source-style demuxer: no input links, the element owns its
            // reader (Demuxer::produce). Drive it like a source, routing
            // each produced buffer to its pad's links.
            loop {
                // Cooperative stop, exactly like spawn_source_task.
                if stop.load(Ordering::Acquire) {
                    tracing::info!("demuxer '{}': stopped after {} buffers", name, count);
                    for branches in outputs_by_pad.values() {
                        broadcast_eos(branches).await;
                    }
                    break;
                }

                // Runtime control (seek), drained between produce calls —
                // same polling contract as spawn_source_task.
                if let Some(hop) = upstream.as_mut() {
                    while let Ok(event) = hop.rx.try_recv() {
                        let outcome = handle_upstream_hop(
                            &name,
                            &mut element,
                            &event,
                            &all_branches,
                            &src_pad,
                            &probe_registry,
                            &own_epoch,
                            &bus,
                            &hop.parents,
                            hop.marker.as_ref(),
                            &mut last_seek_epoch,
                            warn_unhandled_seek,
                            &mut pending_translation,
                            Some(&mut segment_tracker),
                        )
                        .await;
                        if outcome.segment_emitted {
                            // The seek's segment went to every pad.
                            segment_pads.extend(outputs_by_pad.keys().cloned());
                            node_origin = None;
                        }
                        track_segment_seek(&outcome, &mut segment_seek);
                    }
                }

                // Runtime pause: a source-style demuxer is the pipeline's
                // producer, so it takes the same gate as spawn_source_task —
                // #156's root cause was that it didn't, leaving pause with
                // nothing to gate in demuxer-rooted pipelines. Control events
                // still drain so a seek can land while paused. (The fed
                // branch above is deliberately ungated, like transforms: it
                // must keep moving for a flush to propagate, and backpressure
                // parks it once the producer stops.)
                while *pause_rx.borrow() && !stop.load(Ordering::Acquire) {
                    if let Some(hop) = upstream.as_mut() {
                        while let Ok(event) = hop.rx.try_recv() {
                            let outcome = handle_upstream_hop(
                                &name,
                                &mut element,
                                &event,
                                &all_branches,
                                &src_pad,
                                &probe_registry,
                                &own_epoch,
                                &bus,
                                &hop.parents,
                                hop.marker.as_ref(),
                                &mut last_seek_epoch,
                                warn_unhandled_seek,
                                &mut pending_translation,
                                Some(&mut segment_tracker),
                            )
                            .await;
                            if outcome.segment_emitted {
                                segment_pads.extend(outputs_by_pad.keys().cloned());
                                node_origin = None;
                            }
                            track_segment_seek(&outcome, &mut segment_seek);
                        }
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }

                match guard(
                    &name,
                    hybrid_process_demux(&mut element, inline_dispatch, None),
                )
                .await
                {
                    Ok(DemuxResult::Routed(routed)) => {
                        // A silent reposition (`with_loop`) stages its own
                        // Segment; it must reach the pads ahead of the
                        // buffers from the call that staged it.
                        if let Some(event) = element.take_downstream_event() {
                            emit_staged_downstream(
                                event,
                                &outputs_by_pad,
                                &src_pad,
                                &probe_registry,
                                &mut segment_tracker,
                                &mut segment_pads,
                            )
                            .await;
                        }
                        // Same stamp-at-send rule as spawn_source_task: a seek
                        // handled in this iteration's control drain already
                        // bumped the epoch.
                        let epoch = own_epoch.load(Ordering::Acquire);
                        for (pad, out) in routed {
                            count += 1;
                            match probe_registry.invoke_buffer(&src_pad, &out) {
                                ProbeReturn::Drop | ProbeReturn::Handled => continue,
                                _ => {}
                            }
                            tracers.notify_buffer(&name, &out);
                            let pts = out.metadata().pts;
                            let (anchored, connected) = route_demux_buffer(
                                &name,
                                &pad,
                                out,
                                epoch,
                                &outputs_by_pad,
                                &tracers,
                                &mut unrouted,
                                &mut segment_pads,
                                &mut node_origin,
                                None,
                                None,
                                &src_pad,
                                &probe_registry,
                            )
                            .await;
                            if !connected {
                                dead_pads.insert(pad.clone());
                            }
                            // The first pad's lazy segment is the node's
                            // running-time anchor (#165); later pads anchor
                            // on the wire but not in the tracker -- one
                            // node, one base.
                            if let Some(seg) = &anchored
                                && segment_tracker.current.is_none()
                            {
                                segment_tracker.installed(seg);
                            }
                            segment_tracker.observe(pts);
                        }
                        // #191: same rule as spawn_source_task — with every
                        // linked pad's receivers gone there is nobody left
                        // to produce for.
                        if !dead_pads.is_empty()
                            && outputs_by_pad.keys().all(|p| dead_pads.contains(p))
                        {
                            tracing::info!(
                                "demuxer '{name}': all downstream receivers gone, stopping"
                            );
                            break;
                        }
                    }
                    Ok(DemuxResult::WouldBlock) => {
                        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                    }
                    // Arena exhaustion is flow control here exactly as it is
                    // for transforms: downstream still holds every slot. A
                    // source-style demuxer has nothing to shed but time.
                    Err(Error::PoolExhausted) => {
                        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                    }
                    Ok(DemuxResult::Eos) => {
                        // SEGMENT seek (#165): post SegmentDone once and idle
                        // awaiting the follow-up seek — same discipline as
                        // spawn_source_task's Eos arm.
                        if let Some(ss) = segment_seek.as_mut() {
                            if !ss.done_posted {
                                ss.done_posted = true;
                                bus.post(crate::pipeline::bus::MessageKind::SegmentDone {
                                    seqnum: ss.seqnum,
                                    source: name.clone(),
                                    format: ss.format,
                                    position: ss.stop,
                                });
                                tracing::info!(
                                    "demuxer '{}': segment done (seek {})",
                                    name,
                                    ss.seqnum
                                );
                            }
                            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                            continue;
                        }
                        tracing::info!("demuxer '{}': EOS after {} buffers", name, count);
                        for branches in outputs_by_pad.values() {
                            broadcast_eos(branches).await;
                        }
                        // #391: see spawn_source_task's end.
                        let Some(hop) = upstream.as_mut().filter(|hop| hop.marker.is_some()) else {
                            break;
                        };
                        let reopened = loop {
                            let event = tokio::select! {
                                biased;
                                event = hop.rx.recv() => event,
                                () = downstream_gone(&all_branches) => break false,
                            };
                            let Some(event) = event else {
                                downstream_gone(&all_branches).await;
                                break false;
                            };
                            let stopping = stop.load(Ordering::Acquire);
                            if stopping || !reopens(&event) {
                                refuse_after_end(
                                    &name,
                                    &event,
                                    hop.marker.as_ref(),
                                    &mut last_seek_epoch,
                                    &bus,
                                    stopping,
                                );
                                continue;
                            }
                            let outcome = handle_upstream_hop(
                                &name,
                                &mut element,
                                &event,
                                &all_branches,
                                &src_pad,
                                &probe_registry,
                                &own_epoch,
                                &bus,
                                &hop.parents,
                                hop.marker.as_ref(),
                                &mut last_seek_epoch,
                                warn_unhandled_seek,
                                &mut pending_translation,
                                Some(&mut segment_tracker),
                            )
                            .await;
                            if outcome.segment_emitted {
                                segment_pads.extend(outputs_by_pad.keys().cloned());
                                node_origin = None;
                            }
                            track_segment_seek(&outcome, &mut segment_seek);
                            if outcome.handled_seek.is_some() {
                                break true;
                            }
                        };
                        if reopened {
                            tracing::info!("demuxer '{name}': a seek after the end restarts it");
                            continue;
                        }
                        break;
                    }
                    // #191: cooperative shutdown ends the stream cleanly.
                    Err(Error::Shutdown) => {
                        tracing::info!("demuxer '{name}': element requested shutdown");
                        for branches in outputs_by_pad.values() {
                            broadcast_eos(branches).await;
                        }
                        break;
                    }
                    Err(e) => {
                        tracing::error!("demuxer '{}': error: {}", name, e);
                        events.send_error(e.to_string(), Some(name.clone()));
                        let err = StreamError::new(&name, e.to_string());
                        for branches in outputs_by_pad.values() {
                            broadcast_error(branches, &err).await;
                        }
                        return Err(e);
                    }
                }
            }
        }

        events.send_node_finished(&name, count);
        Ok(())
    }))
}

#[allow(clippy::too_many_arguments)]
fn spawn_muxer_task(
    name: String,
    node_id: NodeId,
    mut element: Box<DynAsyncElement<'static>>,
    mut inputs: MuxInputs,
    outputs: Vec<OutputBranch>,
    events: EventSender,
    probe_registry: ProbeRegistry,
    tracers: TracerRegistry,
    own_epoch: Arc<AtomicU64>,
    upstream: Option<UpstreamHop>,
    bus: BusHandle,
    share: TaskGuard,
) -> JoinHandle<Result<()>> {
    tokio::spawn(reporting(share, async move {
        let inline_dispatch = element.dispatches_inline();
        tracing::debug!("muxer '{}' started", name);
        events.send_node_started(&name);

        // A muxer has several sink pads, but probes are registered per node
        // rather than per named pad here, so all inputs share one PadRef —
        // consistent with how a transform's single sink pad is handled.
        let sink_pad = crate::pipeline::probe::PadRef::sink(node_id);
        let src_pad = crate::pipeline::probe::PadRef::src(node_id);
        let mut count: u64 = 0;

        // #165: the muxed output is a new stream — this node owns its
        // StreamStart/Segment, and the per-input ones are swallowed below
        // (forwarding N inputs' segments would mislabel the one output).
        emit_event(
            &outputs,
            &src_pad,
            &probe_registry,
            Event::StreamStart(StreamStartEvent::new(&name)),
        )
        .await;
        let mut segment_sent = false;

        // All input branches behind one rotating fair poll (#181). Its
        // predecessor re-armed a `recv_one` future into a `FuturesUnordered`
        // per received message — one `Arc<Task>` allocation per buffer per
        // branch, the last per-buffer allocation on the data path.
        let total = inputs.len();
        let mut eos_count = 0;
        // Flushes are counted across inputs like EOS: FlushStart forwards on
        // the first arrival, FlushStop once every started flush has stopped —
        // forwarding each input's pair verbatim would flush the output twice.
        let mut active_flushes: usize = 0;
        // Outputs carry the newest epoch seen across inputs — a muxer's output
        // interleaves all of them.
        let mut in_epoch: u64 = 0;

        let (mut up_rx, up_parents, up_marker) = match upstream {
            Some(hop) => (Some(hop.rx), hop.parents, hop.marker),
            None => (None, Vec::new(), None),
        };
        let mut last_seek_epoch: u64 = 0;
        // #163 phase B: set when this element converts a seek into another
        // format and forwards it upstream; cleared when the completion is
        // reported in the format the application asked in.
        let mut pending_translation: Option<PendingTranslation> = None;
        loop {
            // Upstream events (#163) take priority over data; a muxer that
            // does not handle one forwards it to every input branch's
            // parent. The inbox is tokio mpsc (cancel-safe), and
            // `MuxInputs::next_msg` consumes a message only in the poll
            // that returns it, with the receivers owned outside the future
            // — both branches are safe to lose.
            let item = match up_rx.as_mut() {
                Some(rx_up) => {
                    tokio::select! {
                        biased;
                        ev = rx_up.recv() => Err(ev),
                        item = inputs.next_msg() => Ok(item),
                    }
                }
                None => Ok(inputs.next_msg().await),
            };
            let item = match item {
                Err(Some(event)) => {
                    let _ = handle_upstream_hop(
                        &name,
                        &mut element,
                        &event,
                        &outputs,
                        &src_pad,
                        &probe_registry,
                        &own_epoch,
                        &bus,
                        &up_parents,
                        up_marker.as_ref(),
                        &mut last_seek_epoch,
                        false,
                        &mut pending_translation,
                        None,
                    )
                    .await;
                    continue;
                }
                Err(None) => {
                    // Inbox closed (handle dropped): stop selecting on it.
                    up_rx = None;
                    continue;
                }
                Ok(i) => i,
            };
            let Some((idx, msg)) = item else {
                // Every branch retired: same terminal condition as the
                // drained FuturesUnordered before it.
                break;
            };
            // Read before the branch can retire: `idx` names it only until then.
            let pad = inputs.pad(idx);
            // A branch that just ended (EOS, error, closed) stops being
            // polled; live branches simply stay in the set.
            if !matches!(msg, Some(Message::Buffer(..) | Message::Event(_))) {
                inputs.retire(idx);
            }
            match msg {
                Some(Message::Buffer(buffer, epoch)) => {
                    count += 1;

                    // Pre-seek data — shed at receive speed (#157).
                    if inputs.is_stale(idx, epoch, &own_epoch) {
                        tracers.notify_drop(&name);
                        continue;
                    }
                    in_epoch = in_epoch.max(epoch).max(own_epoch.load(Ordering::Acquire));

                    match probe_registry.invoke_buffer(&sink_pad, &buffer) {
                        ProbeReturn::Drop | ProbeReturn::Handled => continue,
                        _ => {}
                    }

                    // Muxers buffer and interleave, so most inputs produce no
                    // output — LatencyTracer sees the pair regardless, which is
                    // what makes "how long is this muxer taking" answerable at
                    // all. It previously had no instrumentation whatsoever.
                    tracers.notify_buffer(&name, &buffer);
                    let result = guard(
                        &name,
                        hybrid_process_mux(&mut element, inline_dispatch, pad, buffer),
                    )
                    .await;
                    tracers.notify_buffer_processed(&name);

                    match result {
                        Ok(Some(out)) => {
                            match probe_registry.invoke_buffer(&src_pad, &out) {
                                ProbeReturn::Drop | ProbeReturn::Handled => continue,
                                _ => {}
                            }
                            if !segment_sent {
                                segment_sent = true;
                                emit_event(
                                    &outputs,
                                    &src_pad,
                                    &probe_registry,
                                    Event::Segment(initial_segment_for(&out)),
                                )
                                .await;
                            }
                            broadcast(&outputs, out, in_epoch, &tracers).await;
                        }
                        Ok(None) => {}
                        Err(e) => {
                            events.send_error(e.to_string(), Some(name.clone()));
                            // Used to return without telling the output, so the
                            // sink below hung.
                            let err = StreamError::new(&name, e.to_string());
                            broadcast_error(&outputs, &err).await;
                            return Err(e);
                        }
                    }
                }
                Some(Message::Event(event)) => {
                    match probe_registry.invoke_event(&sink_pad, &event, true) {
                        ProbeReturn::Drop | ProbeReturn::Handled => continue,
                        _ => {}
                    }
                    let forward = match &event {
                        Event::FlushStart => {
                            active_flushes += 1;
                            active_flushes == 1
                        }
                        Event::FlushStop(_) => {
                            active_flushes = active_flushes.saturating_sub(1);
                            active_flushes == 0
                        }
                        _ => true,
                    };
                    match element.handle_downstream_event(event) {
                        Some(fwd) if forward => {
                            match &fwd {
                                // The muxed output has its own stream
                                // identity; per-input StreamStart/Segment
                                // describe the input tracks (#165), swallowed
                                // before the src-pad probes.
                                Event::StreamStart(_) | Event::Segment(_) => continue,
                                // Post-flush, the output re-anchors at its
                                // first fresh buffer.
                                Event::FlushStop(_) => segment_sent = false,
                                _ => {}
                            }
                            match probe_registry.invoke_event(&src_pad, &fwd, true) {
                                ProbeReturn::Drop | ProbeReturn::Handled => continue,
                                _ => {}
                            }
                            broadcast_event(&outputs, &fwd).await;
                        }
                        _ => {}
                    }
                }
                Some(Message::Error(err)) => {
                    // One failed input dooms the muxed stream: the output would
                    // be missing a track from here on. Pass the reason on
                    // immediately rather than waiting for the other inputs.
                    tracing::error!("muxer '{}': an input failed: {}", name, err);
                    broadcast_error(&outputs, &err).await;
                    break;
                }
                Some(Message::Eos) | None => {
                    // The muxer hears about each pad as it ends, not only
                    // about the last one: one that waits on a required pad
                    // would otherwise sit on its other inputs until the whole
                    // run was over (#351).
                    if let Some(pad) = pad {
                        element.mux_pad_ended(pad);
                    }
                    eos_count += 1;
                    if eos_count >= total {
                        // Flush any remaining data from final processing
                        if let Ok(Some(out)) =
                            guard(&name, hybrid_process(&mut element, inline_dispatch, None)).await
                        {
                            if !segment_sent {
                                segment_sent = true;
                                emit_event(
                                    &outputs,
                                    &src_pad,
                                    &probe_registry,
                                    Event::Segment(initial_segment_for(&out)),
                                )
                                .await;
                            }
                            broadcast(&outputs, out, in_epoch, &tracers).await;
                        }
                        // Flush any buffered data before propagating EOS
                        match guard(&name, element.flush()).await {
                            Ok(output) => {
                                let buffers = match output {
                                    Output::None => vec![],
                                    Output::Single(b) => vec![b],
                                    Output::Multiple(v) => v,
                                };
                                for buffer in buffers {
                                    if !segment_sent {
                                        segment_sent = true;
                                        emit_event(
                                            &outputs,
                                            &src_pad,
                                            &probe_registry,
                                            Event::Segment(initial_segment_for(&buffer)),
                                        )
                                        .await;
                                    }
                                    broadcast(&outputs, buffer, in_epoch, &tracers).await;
                                }
                            }
                            Err(e) => {
                                tracing::warn!("flush error in '{}': {}", name, e);
                            }
                        }
                        broadcast_eos(&outputs).await;
                        break;
                    }
                }
            }
        }

        events.send_node_finished(&name, count);
        Ok(())
    }))
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::MemoryHandle;

    mod segment_tracker {
        use super::super::SegmentTracker;
        use crate::clock::ClockTime;
        use crate::event::SegmentEvent;

        #[test]
        fn no_segment_means_base_zero() {
            let t = SegmentTracker::default();
            assert_eq!(t.accumulated_base(), 0);
        }

        #[test]
        fn accumulates_running_time_of_last_pts() {
            let mut t = SegmentTracker::default();
            t.installed(&SegmentEvent::new_time(ClockTime::from_nanos(1_000), None));
            t.observe(ClockTime::from_nanos(4_000));
            // (4000 - 1000) / 1.0 + 0
            assert_eq!(t.accumulated_base(), 3_000);
        }

        #[test]
        fn nothing_played_falls_back_to_current_base() {
            let mut t = SegmentTracker::default();
            t.installed(&SegmentEvent::new_time(ClockTime::from_nanos(0), None).with_base(7_000));
            // Two queued seeks back to back: the second inherits the
            // first's base rather than resetting to 0.
            assert_eq!(t.accumulated_base(), 7_000);
        }

        #[test]
        fn rate_scales_the_accumulation() {
            let mut t = SegmentTracker::default();
            t.installed(&SegmentEvent::new_time(ClockTime::from_nanos(0), None).with_rate(2.0));
            t.observe(ClockTime::from_nanos(10_000));
            // 10_000 elapsed at 2x = 5_000 of running time.
            assert_eq!(t.accumulated_base(), 5_000);
        }

        #[test]
        fn observe_keeps_the_max() {
            let mut t = SegmentTracker::default();
            t.installed(&SegmentEvent::new_time(ClockTime::ZERO, None));
            t.observe(ClockTime::from_nanos(5_000));
            t.observe(ClockTime::from_nanos(2_000)); // B-frame style regression
            assert_eq!(t.accumulated_base(), 5_000);
        }

        #[test]
        fn bytes_segments_are_ignored() {
            let mut t = SegmentTracker::default();
            t.installed(&SegmentEvent::new_bytes(0, None));
            assert!(t.current.is_none());
            assert_eq!(t.accumulated_base(), 0);
        }

        #[test]
        fn install_resets_last_pts() {
            let mut t = SegmentTracker::default();
            t.installed(&SegmentEvent::new_time(ClockTime::ZERO, None));
            t.observe(ClockTime::from_nanos(9_000));
            t.installed(
                &SegmentEvent::new_time(ClockTime::from_nanos(20_000), None).with_base(9_000),
            );
            // Nothing observed under the new segment yet.
            assert_eq!(t.accumulated_base(), 9_000);
        }
    }
    use crate::element::{
        ConsumeContext, DynAsyncElement, ProduceContext, ProduceResult, Sink, SinkAdapter, Source,
        SourceAdapter,
    };
    use crate::memory::SharedArena;
    use crate::metadata::Metadata;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn test_arena() -> &'static SharedArena {
        static ARENA: OnceLock<SharedArena> = OnceLock::new();
        ARENA.get_or_init(|| SharedArena::new(64, 64).unwrap())
    }

    struct CountingSource {
        count: u64,
        max: u64,
    }

    impl Source for CountingSource {
        fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
            if self.count >= self.max {
                return Ok(ProduceResult::Eos);
            }
            let arena = test_arena();
            let slot = arena.acquire().unwrap();
            let handle = MemoryHandle::new(slot);
            let buffer = Buffer::new(handle, Metadata::from_sequence(self.count));
            self.count += 1;
            Ok(ProduceResult::OwnBuffer(buffer))
        }
    }

    struct CountingSink {
        received: Arc<AtomicU64>,
    }

    impl Sink for CountingSink {
        fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
            self.received.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    #[test]
    fn test_executor_config_defaults() {
        let config = ExecutorConfig::default();
        assert_eq!(config.scheduling, SchedulingMode::Async);
        assert_eq!(config.channel_capacity, 16);
        assert!(config.driver.is_none());
    }

    #[test]
    fn test_executor_config_presets() {
        let config = ExecutorConfig::hybrid();
        assert_eq!(config.scheduling, SchedulingMode::Hybrid);

        let config = ExecutorConfig::low_latency_audio();
        assert_eq!(config.scheduling, SchedulingMode::Hybrid);
        assert!(config.driver.is_some());

        let config = ExecutorConfig::video(60);
        assert!(config.driver.is_some());
    }

    #[tokio::test]
    async fn test_unified_executor() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(CountingSource { count: 0, max: 5 })),
        );
        let received = Arc::new(AtomicU64::new(0));
        let sink = pipeline.add_node(
            "sink",
            DynAsyncElement::new_box(SinkAdapter::new(CountingSink {
                received: received.clone(),
            })),
        );
        pipeline.link(src, sink).unwrap();

        let executor = Executor::new();
        executor.run(&mut pipeline).await.unwrap();

        assert_eq!(received.load(Ordering::Relaxed), 5);
        assert_eq!(pipeline.state(), PipelineState::Running);
    }

    #[tokio::test]
    async fn test_unified_executor_with_config() {
        let mut pipeline = Pipeline::new();

        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(CountingSource { count: 0, max: 3 })),
        );
        let received = Arc::new(AtomicU64::new(0));
        let sink = pipeline.add_node(
            "sink",
            DynAsyncElement::new_box(SinkAdapter::new(CountingSink {
                received: received.clone(),
            })),
        );
        pipeline.link(src, sink).unwrap();

        let config = ExecutorConfig::default().with_channel_capacity(32);
        let executor = Executor::with_config(config);
        executor.run(&mut pipeline).await.unwrap();

        assert_eq!(received.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn test_determine_element_strategy_defaults() {
        let hints = ExecutionHints::default();

        // Default hints -> Async
        let strategy = determine_element_strategy(&hints);
        assert_eq!(strategy, ElementStrategy::Async);
    }

    #[test]
    fn test_determine_element_strategy_rt_safe() {
        // RT-safe profile (rt_safe + low latency) -> RealTime
        let hints = ExecutionHints::rt_safe();
        let strategy = determine_element_strategy(&hints);
        assert_eq!(strategy, ElementStrategy::RealTime);

        // RT-safe but normal latency -> Async (RT needs low latency)
        let hints = ExecutionHints::default().with_rt_safe(true);
        let strategy = determine_element_strategy(&hints);
        assert_eq!(strategy, ElementStrategy::Async);
    }

    #[test]
    fn test_determine_element_strategy_low_latency() {
        // Low latency + RT-safe -> RealTime
        let hints = ExecutionHints::low_latency().with_rt_safe(true);
        let strategy = determine_element_strategy(&hints);
        assert_eq!(strategy, ElementStrategy::RealTime);

        // Low latency but NOT RT-safe -> Async
        let hints = ExecutionHints::low_latency().with_rt_safe(false);
        let strategy = determine_element_strategy(&hints);
        assert_eq!(strategy, ElementStrategy::Async);
    }

    #[test]
    fn test_determine_element_strategy_io_bound() {
        let hints = ExecutionHints::io_bound();

        // I/O-bound -> always Async
        let strategy = determine_element_strategy(&hints);
        assert_eq!(strategy, ElementStrategy::Async);
    }

    #[test]
    fn test_execution_plan_analysis() {
        let mut pipeline = Pipeline::new();

        // Add a simple source and sink
        let src = pipeline.add_node(
            "src",
            DynAsyncElement::new_box(SourceAdapter::new(CountingSource { count: 0, max: 5 })),
        );
        let sink = pipeline.add_node(
            "sink",
            DynAsyncElement::new_box(SinkAdapter::new(CountingSink {
                received: Arc::new(AtomicU64::new(0)),
            })),
        );
        pipeline.link(src, sink).unwrap();

        // Analyze the pipeline
        let plan = analyze_pipeline(&pipeline);

        // Default elements should be async
        assert!(!plan.needs_rt);
        assert_eq!(plan.async_nodes.len(), 2);
        assert_eq!(plan.rt_nodes.len(), 0);
    }

    #[test]
    fn test_executor_config_auto_strategy() {
        // Default config should have auto_strategy enabled
        let config = ExecutorConfig::default();
        assert!(config.auto_strategy);

        // Preset configs should disable auto_strategy
        let config = ExecutorConfig::async_only();
        assert!(!config.auto_strategy);

        let config = ExecutorConfig::hybrid();
        assert!(!config.auto_strategy);

        // without_auto_strategy should disable it
        let config = ExecutorConfig::default().without_auto_strategy();
        assert!(!config.auto_strategy);
    }

    // ---- ShedTracker ------------------------------------------------------

    #[test]
    fn the_warning_ladder_is_powers_of_ten() {
        let on: Vec<u64> = (0..=1000).filter(|&n| is_power_of_ten(n)).collect();
        assert_eq!(on, vec![1, 10, 100, 1000]);
        assert!(!is_power_of_ten(0), "zero sheds is not a shed");
    }

    #[test]
    fn shedding_is_not_fatal_by_default() {
        let tracers = TracerRegistry::new();
        let mut shed = ShedTracker::new(None);
        for _ in 0..10_000 {
            shed.record("t", &tracers)
                .expect("shedding must never fail by default");
        }
        assert_eq!(shed.total, 10_000);
    }

    #[test]
    fn shed_fatal_after_fires_on_consecutive_sheds_only() {
        let tracers = TracerRegistry::new();
        let mut shed = ShedTracker::new(Some(3));

        assert!(shed.record("t", &tracers).is_ok());
        assert!(shed.record("t", &tracers).is_ok());
        // A buffer got through: the burst is over and the count restarts.
        shed.reset();

        assert!(shed.record("t", &tracers).is_ok());
        assert!(shed.record("t", &tracers).is_ok());
        let err = shed
            .record("t", &tracers)
            .expect_err("3 in a row should trip the limit");
        assert!(format!("{err}").contains("shed"), "unhelpful: {err}");
        assert_eq!(
            shed.total, 5,
            "the total counts every shed, not just the run"
        );
    }

    // ---- output_slot_budget ----------------------------------------------

    /// A source, and `branches` sinks hanging off its single src pad with the
    /// given per-link capacities.
    fn fan_out(capacities: &[Option<usize>]) -> (Pipeline, NodeId) {
        let mut pipeline = Pipeline::new();
        let src = pipeline.add_source("src", CountingSource { count: 0, max: 0 });
        for (i, capacity) in capacities.iter().enumerate() {
            let sink = pipeline.add_sink(
                format!("sink{i}"),
                CountingSink {
                    received: Arc::new(AtomicU64::new(0)),
                },
            );
            pipeline
                .link_pads_full(src, "src", sink, "sink", LinkPolicy::Block, *capacity)
                .unwrap();
        }
        (pipeline, src)
    }

    #[test]
    fn a_sink_gets_no_downstream_capacity() {
        let (pipeline, src) = fan_out(&[None]);
        let executor = Executor::new();
        let sink = pipeline.node_ids().into_iter().find(|&n| n != src).unwrap();

        let budget = executor.output_slot_budget(&pipeline, sink, 0, &HoldSnapshot::default());
        assert_eq!(budget.downstream_capacity, 0);
        assert_eq!(budget.in_flight_margin, defaults::IN_FLIGHT_MARGIN);
    }

    #[test]
    fn one_link_takes_the_configured_channel_capacity() {
        let (pipeline, src) = fan_out(&[None]);
        let executor = Executor::with_config(ExecutorConfig::default().with_channel_capacity(64));

        assert_eq!(
            executor
                .output_slot_budget(&pipeline, src, 0, &HoldSnapshot::default())
                .slots(),
            64 + defaults::IN_FLIGHT_MARGIN
        );
    }

    #[test]
    fn a_per_link_capacity_override_is_honoured() {
        let (pipeline, src) = fan_out(&[Some(128)]);
        let executor = Executor::new();

        assert_eq!(
            executor
                .output_slot_budget(&pipeline, src, 0, &HoldSnapshot::default())
                .slots(),
            128 + defaults::IN_FLIGHT_MARGIN
        );
    }

    #[test]
    fn fan_out_on_one_pad_takes_the_max_not_the_sum() {
        // Three branches off the same src pad share each buffer — a clone is a
        // refcount bump on the same slot — so the deepest link bounds the pad.
        // Summing would ask for 8 + 64 + 16 = 88 slots for 64 slots of work.
        let (pipeline, src) = fan_out(&[Some(8), Some(64), Some(16)]);
        let executor = Executor::new();

        let budget = executor.output_slot_budget(&pipeline, src, 0, &HoldSnapshot::default());
        assert_eq!(budget.downstream_capacity, 64);
        assert_eq!(budget.slots(), 64 + defaults::IN_FLIGHT_MARGIN);
    }

    #[test]
    fn a_bridged_edge_adds_the_bridge_capacity() {
        let (pipeline, src) = fan_out(&[Some(8)]);
        let executor = Executor::new();
        let bridge_capacity = executor.config.rt.bridge_capacity;

        let budget = executor.output_slot_budget(&pipeline, src, 1, &HoldSnapshot::default());
        assert_eq!(budget.downstream_capacity, 8 + bridge_capacity);
    }

    #[test]
    fn a_retaining_consumer_grows_the_budget_by_its_hold() {
        // #189: a consumer that keeps buffers past delivery (display queue,
        // app pull queue) pins that many producer slots on top of the
        // channel. The snapshot in `Executor::start` fills the map from
        // `retained_buffers()`; here we hand it in directly.
        let (pipeline, src) = fan_out(&[Some(8)]);
        let executor = Executor::new();
        let sink = pipeline.node_ids().into_iter().find(|&n| n != src).unwrap();

        let holds = HoldSnapshot {
            retained: HashMap::from([(sink, 5)]),
            ..Default::default()
        };
        let budget = executor.output_slot_budget(&pipeline, src, 0, &holds);
        assert_eq!(budget.downstream_capacity, 8 + 5);
    }

    #[test]
    fn hold_snapshot_reads_the_elements_before_start() {
        // The end-to-end half: retention and passthrough declarations are
        // picked up from the nodes, per the same path `Executor::start` uses.
        struct HoldingSink;
        impl crate::element::Sink for HoldingSink {
            fn consume(&mut self, _ctx: &crate::element::ConsumeContext<'_>) -> Result<()> {
                Ok(())
            }
            fn retained_buffers(&self) -> usize {
                7
            }
        }
        struct Forwarder;
        impl crate::element::Element for Forwarder {
            fn process(&mut self, buffer: Buffer) -> Result<Option<Buffer>> {
                Ok(Some(buffer))
            }
            fn passthrough(&self) -> bool {
                true
            }
        }

        let mut pipeline = Pipeline::new();
        let src = pipeline.add_source("src", CountingSource { count: 0, max: 0 });
        let fwd = pipeline.add_filter("fwd", Forwarder);
        let sink = pipeline.add_sink("sink", HoldingSink);
        pipeline
            .link_pads_full(src, "src", fwd, "sink", LinkPolicy::Block, Some(4))
            .unwrap();
        pipeline
            .link_pads_full(fwd, "src", sink, "sink", LinkPolicy::Block, Some(3))
            .unwrap();

        let holds = HoldSnapshot::capture(&pipeline);
        assert_eq!(holds.retained.get(&sink), Some(&7));
        assert!(holds.passthrough.contains(&fwd));

        let executor = Executor::new();
        // src's budget accumulates through the passthrough: its own link
        // (4), the one in fwd's hand, fwd's downstream link (3), and the
        // sink's retention (7).
        let budget = executor.output_slot_budget(&pipeline, src, 0, &holds);
        assert_eq!(budget.downstream_capacity, 4 + 1 + 3 + 7);
        // fwd itself (were it to allocate) only sees its own downstream.
        let budget = executor.output_slot_budget(&pipeline, fwd, 0, &holds);
        assert_eq!(budget.downstream_capacity, 3 + 7);
    }

    #[test]
    fn a_passthrough_chain_accumulates_every_hop() {
        // The audio-tail shape that shed in the field (#189): decoder →
        // downmix → gain → sink, all passthrough, all default-capacity
        // links. The decoder's arena must cover every channel in the chain,
        // and the buffer each forwarder holds while it waits to send (#360).
        struct Forwarder;
        impl crate::element::Element for Forwarder {
            fn process(&mut self, buffer: Buffer) -> Result<Option<Buffer>> {
                Ok(Some(buffer))
            }
            fn passthrough(&self) -> bool {
                true
            }
        }

        let mut pipeline = Pipeline::new();
        let src = pipeline.add_source("src", CountingSource { count: 0, max: 0 });
        let a = pipeline.add_filter("a", Forwarder);
        let b = pipeline.add_filter("b", Forwarder);
        let sink = pipeline.add_sink(
            "sink",
            CountingSink {
                received: Arc::new(AtomicU64::new(0)),
            },
        );
        pipeline
            .link_pads_full(src, "src", a, "sink", LinkPolicy::Block, Some(4))
            .unwrap();
        pipeline
            .link_pads_full(a, "src", b, "sink", LinkPolicy::Block, Some(4))
            .unwrap();
        pipeline
            .link_pads_full(b, "src", sink, "sink", LinkPolicy::Block, Some(4))
            .unwrap();

        let holds = HoldSnapshot::capture(&pipeline);
        let executor = Executor::new();
        let budget = executor.output_slot_budget(&pipeline, src, 0, &holds);
        assert_eq!(budget.downstream_capacity, 4 + 1 + 4 + 1 + 4);
    }

    #[test]
    fn a_deep_link_outgrows_the_codec_floor() {
        // The point of the whole exercise: the arena must track the channel, so
        // a consumer holding a full channel cannot starve the producer.
        let (pipeline, src) = fan_out(&[None]);
        let executor = Executor::with_config(ExecutorConfig::default().with_channel_capacity(256));

        let slots = executor
            .output_slot_budget(&pipeline, src, 0, &HoldSnapshot::default())
            .resolve(defaults::MIN_OUTPUT_SLOT_COUNT, 4096);
        assert!(
            slots > 256,
            "{slots} slots cannot outlive a 256-deep channel"
        );
    }
}
