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
use crate::format::MediaFormat;
use crate::memory::{OutputBudget, defaults};
use crate::pipeline::bus::{Bus, BusHandle, WeakBusHandle};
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
    PipelineEvent, PipelineState, StreamError, TimerDriver, clip_to_segment,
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
use tokio::sync::mpsc::error::TrySendError;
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

    /// How much later than its first buffer each paced sink presents it, at
    /// start-up and after every flushing seek. Default: none.
    /// See [`with_playout_delay`](Self::with_playout_delay).
    pub playout_delay: Duration,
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
            playout_delay: Duration::ZERO,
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

    /// Hold a reserve: the paced sinks present their first buffer `delay`
    /// after it arrives, at start-up and after every flushing seek, and so
    /// everything after it that much later too (#347).
    ///
    /// For a live source at its edge, which delivers each buffer about when
    /// it is due: without a reserve, whatever the network delays is late
    /// and is dropped. The sink that fixes the running-time origin (the
    /// clock master, `AlsaSink`, or the first paced sink there when there is
    /// none) holds its first buffer for the delay before it does, and every
    /// other paced sink waits for it. What arrives meanwhile waits in the
    /// links and in the source, and is the reserve. An audio sink that
    /// neither provides the clock nor paces itself plays on arrival, so a
    /// pipeline that pairs one with a paced video sink plays its sound early
    /// by the delay.
    ///
    /// The cost is the delay itself, added to the latency at every start and
    /// every seek; a file needs none.
    ///
    /// A `stop()` during the hold drains: the held buffer plays when the
    /// hold ends, at most `delay` later, and the end of the stream follows
    /// it. `abort()` cuts the hold short with everything else.
    pub fn with_playout_delay(mut self, delay: Duration) -> Self {
        self.playout_delay = delay;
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
/// pacers against a frozen clock, and nothing in their wait reads the flag.
/// `begin()` therefore also resumes — the pause state is installed by
/// `start()` once it exists. The loops held by the pause gate itself (the
/// producers' and the sinks') read the flag, so it ends their hold without
/// waiting for the un-pause (#746).
struct Shutdown {
    /// Checked by producer loops between `produce()` calls. Kept as its own
    /// `Arc` so the existing task plumbing that carries a bare
    /// `Arc<AtomicBool>` keeps working unchanged.
    stop: Arc<AtomicBool>,
    /// Raised by `abort()` before it cancels a task (#400). Cancellation
    /// lands only when a task next waits, and a sink with buffers queued
    /// in front of it never waits until they are gone — so a sink checks
    /// this before each one and parks, to be cancelled where it stands.
    /// Its own `Arc` because a data thread reads it too (#514): it is how
    /// that thread tells an abort's stop from a cooperative one.
    cut: Arc<AtomicBool>,
    /// The pause state `begin()` un-pauses through, installed by `start()`.
    pause: std::sync::OnceLock<Arc<PauseControl>>,
}

impl Shutdown {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            stop: Arc::new(AtomicBool::new(false)),
            cut: Arc::new(AtomicBool::new(false)),
            pause: std::sync::OnceLock::new(),
        })
    }

    /// Whether `abort()` has cut this run.
    fn is_cut(&self) -> bool {
        self.cut.load(Ordering::Acquire)
    }

    /// Whether the run is winding down: the stop flag is up.
    ///
    /// The flag outranks the pause gate in every loop that holds on it —
    /// the sources and the source-style demuxers read it bare, the sinks
    /// through this (#746) — so the end of a run never rests on the
    /// un-pause alone: the flag is up with the gate still closed for the
    /// moment between the two in `begin()`.
    fn is_stopping(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    /// Under a cut, wait to be cancelled where this stands: no buffer more,
    /// no goodbye. Every sink receive path calls it before a buffer.
    async fn hold_if_cut(&self) {
        if self.is_cut() {
            std::future::pending::<()>().await;
        }
    }

    fn install_pause(&self, pause: Arc<PauseControl>) {
        let _ = self.pause.set(pause);
    }

    /// Ask the whole pipeline to wind down: raise the cooperative stop flag
    /// and, if the pipeline is paused, resume it, so the pacers waiting
    /// against a frozen clock see it move again. The gated loops need only
    /// the flag (#746).
    fn begin(&self) {
        // The flag goes up before the un-pause takes the pause lock, so a
        // `pause()` racing this one either lands first and is undone here
        // or comes after and sees the flag: a run winding down stays
        // unpaused (#668). The un-pause is a transition like a `resume()`,
        // and posts `StateChanged{Idle → Running}` as one does (#745).
        self.stop.store(true, Ordering::Release);
        let Some(pause) = self.pause.get() else {
            return;
        };
        pause.set(false);
        // Same reasoning as the un-pause, one step further: a sink paced
        // against a device clock stalls forever if that device stops, and on
        // the way down it always does. Detaching lets every paced branch
        // drain its tail instead of deadlocking the teardown against a
        // producer blocked on its full link (`PausableClock::detach`).
        pause.detach_clock();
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
    /// Weak: an `Ended` holds this, and a caller may keep one long after the
    /// run (#793). While the run lasts, each [`TaskGuard`] holds a strong one.
    bus: WeakBusHandle,
    /// Raised when an `Error` outcome wins (#191): one dead element must
    /// wind the whole run down, not leave the siblings playing the rest of
    /// the file into `wait()`.
    shutdown: Arc<Shutdown>,
}

impl TerminalOutcome {
    fn new(bus: &BusHandle, shutdown: Arc<Shutdown>) -> Arc<Self> {
        let (tx, _) = watch::channel(None);
        Arc::new(Self {
            tx,
            live: AtomicUsize::new(0),
            bus: bus.downgrade(),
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
        if self.record(EndReason::Error(err.clone()))
            && let Some(bus) = self.bus.upgrade()
        {
            match err.node() {
                Some(node) => bus.for_element(node).post_error(err.message(), None),
                None => bus.post_error(err.message(), None),
            }
        }
    }

    fn fail(&self, node: &str, err: &Error) {
        self.fail_with(StreamError::new(node, err.to_string()));
    }

    /// Every task is done and none of them failed.
    fn finish(&self) {
        if self.record(EndReason::Eos)
            && let Some(bus) = self.bus.upgrade()
        {
            bus.post_eos();
        }
    }

    /// The pipeline was torn down, or `start()` failed (see [`Unstarted`]).
    /// Deliberately silent on the bus: there is no `MessageKind::Aborted`,
    /// and an `Eos` here would claim the stream ran out when the caller cut
    /// it off, or when it never ran.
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
    /// Keeps the bus open for the end this may be the one to post.
    _bus: Option<BusHandle>,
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
            _bus: outcome.bus.upgrade(),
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

/// Until `start()` hands out its handle, a way out of it ends the run as
/// `Aborted`, which posts nothing on the bus (#755).
///
/// The seed share is held for the whole of `start()`, and every early
/// return used to drop it with nothing recorded. The last share out declares
/// `Eos`, so a `prepare()` that failed, or a spawn the system refused, put an
/// `Eos` for a stream that never ran on the bus, which the pipeline still
/// holds then; a `start()` tried again took it along to its handle, and
/// `Bus::wait_for_eos_or_error` returned before the run began. An `Error`
/// would do the same harm, and the caller already has the `Err`.
///
/// Declared after the seed, so it drops first, while the seed still holds
/// the count above zero. A task that ran and failed before `start()` gave up
/// has recorded and posted its own error first, which stands: that task ran.
struct Unstarted(Option<Arc<TerminalOutcome>>);

impl Unstarted {
    fn new(outcome: &Arc<TerminalOutcome>) -> Self {
        Self(Some(outcome.clone()))
    }

    /// `start()` succeeded: from here on the run records its own end.
    fn started(mut self) {
        self.0 = None;
    }
}

impl Drop for Unstarted {
    fn drop(&mut self) {
        if let Some(outcome) = self.0.take() {
            outcome.abort();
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
    /// What each sink of raw video asks for its picture through after a seek
    /// (#950). Empty in a hybrid run, whose bridges carry no flush.
    pictures: HashMap<NodeId, PictureCell>,
    /// Which sinks of a sink's graph still play (#950). An entry for each
    /// sink a seek can bring back from its end; empty in a hybrid run.
    ends: HashMap<NodeId, Arc<Ends>>,
    /// Whether the flush of a seek can reach a sink at all (#950): not when
    /// every way there crosses an RT thread.
    flush_reaches_a_sink: bool,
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
    /// aborted when the pipeline finishes — or when the handle is dropped
    /// (#859), which stops the RT thread it drives.
    rt_driver_task: Spawned,
    /// Pipeline message bus (moved from Pipeline on start).
    bus: Option<Bus>,
    /// Bus handle for posting pipeline-level messages.
    bus_handle: BusHandle,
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
    /// fully-async pipeline. Empty in hybrid mode, where a seek goes straight
    /// to the sources: an RT segment carries no events, so there is no
    /// hop-by-hop route through one.
    upstream_entries: Vec<(String, tokio::sync::mpsc::UnboundedSender<Event>)>,
    /// Seek format conversions declared by mid-graph elements, snapshotted
    /// at start; see [`query_seekable`](Self::query_seekable).
    translations: Vec<crate::pipeline::seek::SeekTranslation>,
    /// The pause gate, clock and `SyncBase` bit, changed together (see
    /// [`pause`](Self::pause)). The handle reaches the clock and `SyncBase`
    /// only through it (#747), for [`position`](Self::position)'s fallback
    /// and a seek's flush epoch.
    pause: Arc<PauseControl>,
    /// Whether a seek's flush can reach a sink. If not, the sinks are not
    /// told to expect one ([`note_flush`](Self::note_flush)).
    flush_reaches_a_sink: bool,
    /// Last-presented PTS in nanoseconds, written by the sink tasks;
    /// `u64::MAX` until a sink has presented (or after a flush reset it).
    position: Arc<AtomicU64>,
    /// Aggregate declared latency (#184), snapshotted at start; `None`
    /// when no element declared one.
    latency: Option<crate::pipeline::seek::LatencyRange>,
    /// `RtConfig::tail`, which [`wait`](Self::wait) gives an RT thread.
    rt_tail: Duration,
}

impl PipelineHandle {
    /// Wait for the pipeline to complete.
    ///
    /// A paused run whose RT thread still has work left, for a sink on it
    /// that holds for the pause, does not complete on its own. The thread
    /// is given a bounded time to finish what the tasks left it
    /// ([`RtConfig::tail`](crate::pipeline::RtConfig::tail)), but paused
    /// time does not count against it, so the thread is not stopped while
    /// the run stays paused. `wait` then returns only once the run is
    /// stopped through a [`Stopper`] taken beforehand
    /// ([`stopper`](Self::stopper)), which resumes it, or fails.
    /// [`resume`](Self::resume) is out of reach once `wait` has the handle:
    /// to let such a run end with its stream, resume it before calling
    /// `wait`.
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

        // The tasks are done; an RT thread may not be (#480). One with
        // sources of its own *is* the stream: it is waited for as a
        // source's task is, until its sources end or the run is stopped.
        // One only fed by the tasks has what they left in its input bridges
        // still to do — with a sink on it, its last buffers and its
        // `finish` — and is given a bounded time to reach the end of them.
        // A run that failed or was cut waits for neither.
        let mut outcome = self.outcome.tx.subscribe();
        // Resolves once the run has failed or been cut.
        let mut cut_short = async move || {
            let _ = outcome
                .wait_for(|slot| matches!(slot, Some(EndReason::Error(_) | EndReason::Aborted)))
                .await;
        };
        // The threads with sources first, each for as long as its stream
        // lasts; only then does the tail's allowance start — measured from
        // before them, it would be spent by the time a tail was looked at.
        //
        // Every task has ended by now. A thread whose sources feed tasks is
        // then producing for nobody: its stream is over whatever its
        // sources say, and it is told so — however the tasks came to end.
        if self
            .rt_handles
            .iter()
            .any(|h| h.has_sources() && h.feeds_tasks() && h.is_running())
        {
            self.shutdown.begin();
        }
        // Waited for, not polled: a live source can run for hours.
        for handle in self.rt_handles.iter().filter(|h| h.has_sources()) {
            tokio::select! {
                () = handle.exited() => {}
                () = cut_short() => break,
            }
        }
        // A sink on such a thread holds for a pause (#722), and what waits
        // for it then is not work the thread is failing to do: the
        // allowance does not run while the run is paused, and starts again
        // whole from the resume. (Only `stop()`, through a `Stopper`, or a
        // failure can resume it now: this call has the handle.)
        let mut gate = self.pause.watch_gate();
        let mut gate_open = true;
        // `None` for a tail too long to have an end, `Duration::MAX` say.
        let allowance = || tokio::time::Instant::now().checked_add(self.rt_tail);
        let mut deadline = allowance();
        'tail: for handle in self
            .rt_handles
            .iter()
            .filter(|h| !h.has_sources() && h.ends_on_its_own())
        {
            loop {
                let paused = gate_open && *gate.borrow_and_update();
                tokio::select! {
                    () = handle.exited() => break,
                    () = cut_short() => break 'tail,
                    changed = gate.changed(), if gate_open => {
                        gate_open = changed.is_ok();
                        if paused {
                            deadline = allowance();
                        }
                    }
                    () = async {
                        match deadline {
                            Some(deadline) => tokio::time::sleep_until(deadline).await,
                            None => std::future::pending().await,
                        }
                    }, if !paused => {
                        tracing::warn!(
                            "an RT thread had not reached the end of its inputs {:?} after \
                             the tasks ended; stopping it",
                            self.rt_tail
                        );
                        break 'tail;
                    }
                }
            }
        }

        // Abort the RT driver task (it runs indefinitely)
        for task in std::mem::take(&mut self.rt_driver_task).keep() {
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
    /// A paused pipeline is resumed first, so that the tail plays out
    /// against a running clock (the held loops end their hold on the flag
    /// itself, #746); like [`resume`](Self::resume), that posts
    /// `StateChanged{Idle → Running}`, before this returns (#745). An abort
    /// and a fatal error un-pause the same way.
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
    /// tasks; an RT-scheduled sink finishes the cycle it is in, and a
    /// thread already at the end of its stream finishes the element call it
    /// is in, and flushes and delivers nothing more.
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
        // delivers another buffer (#400). And before `begin()` raises the
        // stop: a data thread reads the cut only once it has seen the stop,
        // and relies on this order to tell an abort from a stop (#514).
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
        tasks.extend(std::mem::take(&mut self.rt_driver_task).keep());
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
        if let Event::Seek(seek) = &event {
            self.note_flush(seek);
        }
        // #163: enter at the sinks and travel hop-by-hop toward the sources
        // (mid-graph elements get their chance to handle or translate);
        // hybrid pipelines go straight to the sources (an RT segment carries
        // no events).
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
    ///
    /// **While paused**, a seek lands without a resume: an element waiting
    /// for room on a full link reads the seek while it waits (#606), and
    /// once an element has answered it with a flush, the sinks discard what
    /// reaches them until that flush arrives (#531) — it was sent ahead of
    /// the flush, which would discard it anyway. A seek that brings no flush
    /// (refused, or passed on as one that does not) leaves playback to resume
    /// where it paused, less one picture: a sink of pictures gives up the one
    /// it is waiting to show, at this pause or the next, because it cannot
    /// tell that no flush is coming.
    ///
    /// Each sink of raw video then shows **one picture** (#950): the first
    /// at the new position, or with
    /// [`ACCURATE`](crate::event::SeekFlags::ACCURATE) the one asked for, or
    /// from a transport stream, which has no index, one near it.
    /// The clock stands still, no sound is played, and the resume goes on
    /// from there. It comes after `SeekDone`, and of seeks sent faster than
    /// pictures are made only the last one's is sure to be seen. Where there
    /// is none, past the last picture, the run stays open: after such a seek
    /// the end of the stream waits for the resume. Where the sound for the
    /// new position fills the link to its sink before the video for the
    /// picture has been read, the picture comes at the resume: give that link
    /// room for it (`link_pads_full`). A run with elements on RT threads
    /// shows the picture at the resume.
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
        self.note_flush(&seek);
        // #163: dispatch via the sinks so the seek travels hop-by-hop and
        // mid-graph elements can handle it; hybrid pipelines (no sink
        // inboxes) go straight to the seekable sources.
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

    /// Tell the paced sinks that `seek` abandons what they are waiting to
    /// play, if it flushes.
    ///
    /// Not where no flush can reach them. They play what is queued in front
    /// of them whatever is said here, and would only drop the buffer in hand,
    /// and one more at the next pause ([`AnchorGate::superseded`]).
    ///
    /// [`AnchorGate::superseded`]: crate::pipeline::AnchorGate::superseded
    fn note_flush(&self, seek: &SeekEvent) {
        if self.flush_reaches_a_sink && seek.flags.contains(crate::event::SeekFlags::FLUSH) {
            self.pause.note_flush(seek.epoch());
        }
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
    /// holds its first fresh buffer for resume — pause is not flush. It
    /// drops only what a flushing seek has made stale, or is about to:
    /// once a node upstream has answered a seek with a flush that is on its
    /// way to the sink (#531), what reaches the sink before it was sent
    /// ahead of it, so it is discarded rather than held. A seek still on its
    /// way up discards nothing, and nothing is lost if it is refused (#606),
    /// but for a picture a sink was waiting to hand over.
    /// A flushing seek that lands while paused shows one picture (#950, see
    /// [`seek`](Self::seek)): the producers run until it is there, and a
    /// sink of raw video consumes that one buffer for each such seek between
    /// its `Pause` and its `Resume`.
    /// A sink fed by an RT thread holds too, and what it holds waits in the
    /// bridge in front of it, where nothing is dropped (a bridge carries no
    /// seek); a source on an RT thread makes nothing until resumed.
    /// Transforms are deliberately not gated: they park on backpressure,
    /// reading the seeks that come up to them while they wait, and staying
    /// live is what lets a flushing seek propagate while paused. Posts
    /// `StateChanged{Running → Idle}` on the bus.
    ///
    /// A sink scheduled on an RT thread holds as well (#722): it is told
    /// `Pause` and `Resume` once per transition, and takes nothing in
    /// between. Its input waits where it is — in the bridge in front of it,
    /// or in its input slot on the thread, which holds the RT transforms
    /// before it back — so nothing is dropped. The end of the stream ends
    /// the hold when nothing is left for the sink; what is left waits for
    /// the resume.
    ///
    /// A run that is winding down — after [`stop`](Self::stop), an abort,
    /// a fatal error or an element's [`Error::Shutdown`] — cannot be
    /// paused: the call does nothing and posts nothing. A held sink or
    /// source ends its hold on the wind-down itself, gate open or not. The
    /// wind-down also un-pauses, so that the sinks pacing against the clock
    /// see it run again (a pause after it would freeze it for good).
    ///
    /// Safe from several threads at once: `pause`, [`resume`](Self::resume)
    /// and the wind-down's un-pause each change the gate and the clock and
    /// post their `StateChanged` as one step (#668), so they always agree.
    /// The wind-down's un-pause posts `StateChanged{Idle → Running}` as a
    /// resume does (#745): the tail plays out, and a paused run that is
    /// stopped does not end with the bus still saying `Idle`.
    ///
    /// Limits: an element blocked *inside* `process`/`process_source`
    /// observes the gate only when that call returns — the same caveat as
    /// [`stop`](Self::stop).
    pub fn pause(&self) {
        self.pause.set(true);
    }

    /// Resume a paused pipeline. Idempotent.
    ///
    /// Un-gates the producers and sinks and resumes the clock gap-free:
    /// running time continues from where it froze, so sinks pick up on the
    /// very next frame with no burst of late frames. Each sink delivers
    /// [`Event::Resume`] to its element and replays the buffer it held
    /// during the pause. Posts `StateChanged{Idle → Running}`.
    pub fn resume(&self) {
        self.pause.set(false);
    }

    /// Whether the pipeline is currently paused by [`pause`](Self::pause).
    pub fn is_paused(&self) -> bool {
        self.pause.is_paused()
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
    /// counts from zero. Monotonic between flushes, frozen while paused, and
    /// re-anchored by the `Segment` of a runtime seek, then by the picture
    /// the seek shows if it lands while paused. Before the first presentation it falls
    /// back to running time (which matches the stream position only for
    /// streams that start at zero), and is `ClockTime::NONE` for a clock-less
    /// pipeline that has not presented anything.
    pub fn position(&self) -> ClockTime {
        let pts = self.position.load(Ordering::Acquire);
        if pts != u64::MAX {
            return ClockTime::from_nanos(pts);
        }
        self.pause.running_time()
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
    pub fn bus_handle(&self) -> &BusHandle {
        &self.bus_handle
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

/// The tasks a `start()` has spawned while it can still fail. Dropped without
/// [`keep`](Self::keep), which is what an early return does, it aborts them,
/// so a `start()` that returns an error leaves nothing of the run behind
/// (#536). The checks that can be made before spawning are made there
/// (`check_before_spawning`, and the error state at the top of `start()`,
/// #756); this covers what is left, an eventfd or a thread the system
/// refuses.
///
/// No sink is given its goodbye on this exit (#623). The aborted tasks run
/// no `finish()`, as after `PipelineHandle::abort`. The elements already
/// taken out for the real-time thread are dropped unfinished too, with the
/// `rt_elements` map when the eventfd is refused and with the thread's
/// closure when the thread is; after an abort, that thread would have told
/// its sinks `Aborted` on its way out. So a sink whose half-written state
/// would be unreadable keeps its `Drop` as the backstop, as it does for an
/// abort. The goodbye cannot be given here: `start()` is sync, so awaiting
/// `finish()` under `finish_timeout` would mean blocking inside the
/// caller's runtime (on a current-thread one, the tasks could then never
/// run), and letting the tasks wind down on their own would leave the run
/// going behind the `Err`, which is what #536 removed.
#[derive(Default)]
struct Spawned(Vec<JoinHandle<Result<()>>>);

impl Spawned {
    fn keep(mut self) -> Vec<JoinHandle<Result<()>>> {
        std::mem::take(&mut self.0)
    }
}

impl Drop for Spawned {
    fn drop(&mut self) {
        for task in &self.0 {
            task.abort();
        }
    }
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
    ///
    /// A `Suspended` pipeline is prepared first. One in the `Error` state is
    /// refused before anything is spawned (#756): recover it with
    /// [`Pipeline::suspend`], then start it.
    ///
    /// A run moves the elements out of the pipeline, so one that has run is
    /// refused too, whatever state it was put in: build a new one.
    ///
    /// # Errors
    ///
    /// A `start()` that fails leaves nothing running (#536) and posts nothing
    /// terminal of its own on the bus (#755): no run began, so there is no
    /// `Eos` or `Error` for [`Bus::wait_for_eos_or_error`] to find, then or
    /// after the `start()` is tried again. What went wrong is the returned
    /// error. The one exception is a task that was already spawned and ran
    /// and failed before `start()` gave up: its own `Error` stands.
    pub fn start(&self, pipeline: &mut Pipeline) -> Result<PipelineHandle> {
        // Before anything is spawned (#756). `activate()` refuses this state
        // too, but it runs last: by then every task was spawned and every
        // element moved out of the pipeline, and in hybrid mode the task that
        // drives the RT thread was looping with no handle left to stop it.
        if pipeline.state() == PipelineState::Error {
            return Err(Error::Pipeline(
                "cannot start from the error state; call suspend() first".into(),
            ));
        }
        // Asked of the elements, not of the state (#798): a pipeline the
        // caller activated is `Running` too, and has them all, while one that
        // has run can be paused or suspended and still has none.
        for id in pipeline.node_ids() {
            if let Some(node) = pipeline.get_node(id)
                && node.element().is_none()
            {
                return Err(Error::Pipeline(format!(
                    "cannot start: an earlier start() moved element '{}' out of \
                     the pipeline; build a new one to run again",
                    node.name()
                )));
            }
        }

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
        let outcome = TerminalOutcome::new(&bus_handle, shutdown.clone());
        // The seed share, held for the whole of `start()`. Without it, a source
        // that runs dry before its siblings are even spawned would take the live
        // count to zero and declare EOS for the whole graph. `unstarted` is
        // declared after it, so on every `Err` out of `start()` it records the
        // silent `Aborted` before the seed drops into an `Eos` (#755).
        let seed = TaskGuard::new(&outcome, "<pipeline>");
        let unstarted = Unstarted::new(&outcome);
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
            sync.set_playout_delay(self.config.playout_delay);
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
        let pause = Arc::new(PauseControl::new(
            pause_tx,
            pausable,
            clock_info.as_ref().map(|(_, sync)| Arc::clone(sync.base())),
            Arc::clone(&shutdown.stop),
            events.clone(),
            bus_handle.clone(),
        ));
        // #191: a wind-down must be able to un-pause, or the pacers never
        // see a frozen clock move (the gated loops read the stop flag
        // themselves, #746).
        shutdown.install_pause(Arc::clone(&pause));
        let mut runtime = RuntimeControls {
            controls: Vec::new(),
            upstream_entries: Vec::new(),
            pause_rx,
            position: Arc::new(AtomicU64::new(u64::MAX)),
            translations: Vec::new(),
            // #189: consumer holds (retention + passthrough) pin producer
            // arena slots; snapshot while every element is still in its node.
            holds: HoldSnapshot::capture(pipeline),
            pictures: HashMap::new(),
            ends: HashMap::new(),
            flush_reaches_a_sink: true,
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
                             Nodes: [{names}]. Return ExecutionHints::rt_safe() from a \
                             sync element's execution_hints() to opt in."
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
                        &shutdown.cut,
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

        // Activate (Idle → Running). Not refused here: the error state was
        // refused before anything was spawned (#756), and a suspended pipeline
        // was prepared to Idle above. Were it refused, the tasks are already
        // spawned and kept: abort them, the RT driver task with them, as an
        // earlier failure's are (#536), and `unstarted` ends the run silently.
        let idle_state = pipeline.state();
        if let Err(e) = pipeline.activate() {
            drop(Spawned(tasks.into_iter().chain(rt_driver_task).collect()));
            return Err(e);
        }
        unstarted.started();
        events.send_state_changed(idle_state, PipelineState::Running);
        bus_handle.post_state_changed(idle_state, PipelineState::Running);
        events.send(PipelineEvent::Started);
        pipeline.tracer_registry().notify_start();

        // Take the bus from the pipeline and store it on the handle.
        let bus = pipeline.take_bus();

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
            rt_driver_task: Spawned(rt_driver_task.into_iter().collect()),
            bus,
            bus_handle,
            shutdown,
            outcome,
            seed,
            controls: runtime.controls,
            upstream_entries: runtime.upstream_entries,
            translations: runtime.translations,
            pause,
            flush_reaches_a_sink: runtime.flush_reaches_a_sink,
            position: runtime.position,
            latency,
            rt_tail: self.config.rt.tail,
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
        cut: &Arc<AtomicBool>,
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

        // Build channels for async nodes: from every one of them, not only
        // from the sources. An async node behind an RT node is reached from
        // no async source, and the links after it were never made (#529).
        let mut channels = ChannelNetwork::new();
        let async_set: std::collections::HashSet<_> =
            partition.async_nodes.iter().copied().collect();

        for &node_id in &partition.async_nodes {
            self.build_channels_for_async(pipeline, node_id, &async_set, partition, &mut channels);
        }

        // Spawn async tasks for the async portion of the graph
        // Aborted if what follows fails: the data thread's eventfd or the
        // thread itself (#536). No sink, here or on the thread, is given
        // its goodbye then (#623, see `Spawned`).
        let tasks = Spawned(self.spawn_tasks_for_partition(
            pipeline, partition, channels, scheduler, clock_info, events, stop, outcome, runtime,
        )?);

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

        // Build input/output bridge maps for the RT data thread. A node may
        // have several of either: an RT node read by two async consumers
        // has a bridge to each, and feeds both (#530).
        let mut input_bridges = crate::pipeline::rt_scheduler::Bridges::new();
        let mut output_bridges = crate::pipeline::rt_scheduler::Bridges::new();

        for edge in &partition.boundary_edges {
            if let Some(bridge) = scheduler.get_bridge(edge.source, edge.sink) {
                match edge.direction {
                    BoundaryDirection::AsyncToRt => {
                        input_bridges.entry(edge.sink).or_default().push(bridge);
                    }
                    BoundaryDirection::RtToAsync => {
                        output_bridges.entry(edge.source).or_default().push(bridge);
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
            crate::pipeline::rt_scheduler::RtReport {
                fail: {
                    let outcome = outcome.clone();
                    Box::new(move |node, error| outcome.fail(node, error))
                },
                wind_down: {
                    let shutdown = outcome.shutdown.clone();
                    Box::new(move || shutdown.begin())
                },
                outcome: {
                    let outcome = outcome.clone();
                    Box::new(move || outcome.peek())
                },
                finish_timeout: self.config.finish_timeout,
                names: partition
                    .rt_nodes
                    .iter()
                    .filter_map(|&id| Some((id, pipeline.get_node(id)?.name().to_string())))
                    .collect(),
                stop: stop.clone(),
                cut: cut.clone(),
                paused: runtime.pause_rx.clone(),
            },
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

        Ok((tasks.keep(), rt_handles, bridges, Some(driver_task)))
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
    /// uses tokio mpsc. This pairing is what `OutputBranch::offer`'s
    /// dispatch relies on.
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

    /// The channels out of one async node to its async children. Called for
    /// every async node; a link that crosses to the RT thread is a bridge.
    fn build_channels_for_async(
        &self,
        pipeline: &Pipeline,
        node_id: NodeId,
        async_set: &std::collections::HashSet<NodeId>,
        partition: &GraphPartition,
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

            if async_set.contains(&child_id)
                && !network.has_channel(node_id, &link.src_pad, child_id, &link.sink_pad)
            {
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
        let node_ids: Vec<NodeId> = pipeline
            .sources()
            .into_iter()
            .chain(self.collect_reachable(pipeline))
            .collect();

        let mut seen = std::collections::HashSet::new();
        let node_ids: Vec<NodeId> = node_ids.into_iter().filter(|id| seen.insert(*id)).collect();
        self.check_before_spawning(pipeline, &channels, node_ids.iter().copied())?;
        let mut tasks = Spawned::default();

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
            clock_info.map(|(_, sync)| Arc::clone(sync.base())),
        );

        // #950: which sinks show pictures, before any producer above one is
        // spawned.
        runtime.pictures = node_ids
            .iter()
            .filter(|id| {
                pipeline
                    .get_node(**id)
                    .is_some_and(|node| node.element_type() == ElementType::Sink)
                    && pipeline.takes_pictures(**id)
            })
            .map(|id| (*id, PictureCell::default()))
            .collect();
        runtime.ends = Self::sinks_a_seek_brings_back(pipeline);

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
            tasks.0.push(task);
        }

        Ok(tasks.keep())
    }

    /// What `start()` can still refuse once the channels exist, asked before
    /// anything is spawned (#536): the muxers' pad links. Failing in the
    /// middle of the spawns left every task spawned before the failure
    /// running, and its element gone from the pipeline.
    fn check_before_spawning(
        &self,
        pipeline: &mut Pipeline,
        channels: &ChannelNetwork,
        nodes: impl IntoIterator<Item = NodeId>,
    ) -> Result<()> {
        for node_id in nodes {
            let Some(node) = pipeline.get_node_mut(node_id) else {
                continue;
            };
            if node.element_type() != ElementType::Muxer {
                continue;
            }
            let name = node.name().to_string();
            let Some(element) = node.element_mut() else {
                continue;
            };
            MuxInputs::check(&name, &element.mux_pads(), channels.input_links(node_id))?;
        }
        Ok(())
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
        self.check_before_spawning(pipeline, &channels, partition.async_nodes.iter().copied())?;
        runtime.flush_reaches_a_sink = Self::flush_reaches_a_sink(pipeline, partition);
        let mut tasks = Spawned::default();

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

            // Hybrid mode dispatches a seek straight to the sources: RT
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
            tasks.0.push(task);
        }

        Ok(tasks.keep())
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
                let preroll = self.preroll_watch(pipeline, node_id, &node_name, runtime);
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
                    preroll,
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
                    PictureOwed::new(runtime.pictures.get(&node_id).cloned()),
                    EndWatch::new(runtime.ends.get(&node_id).cloned()),
                    clock_info.map(|(_, sync)| sync.clone()),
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
                let preroll = self.preroll_watch(pipeline, node_id, &node_name, runtime);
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
                    preroll,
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

    /// What `node` watches while paused (#950): the raw-video sinks its
    /// buffers can reach, and no others, so a source of another chain makes
    /// nothing for this one's picture.
    fn preroll_watch(
        &self,
        pipeline: &Pipeline,
        node: NodeId,
        name: &str,
        runtime: &RuntimeControls,
    ) -> PrerollWatch {
        let mut below = HashSet::new();
        self.collect_from(pipeline, node, &mut Vec::new(), &mut below);
        let cells = below
            .iter()
            .filter_map(|id| runtime.pictures.get(id).cloned())
            .collect();
        PrerollWatch::new(name, cells)
    }

    /// The sinks of each connected part of the graph that has a source which
    /// can seek, with the count they share (#950, `ends.rs`).
    fn sinks_a_seek_brings_back(pipeline: &Pipeline) -> HashMap<NodeId, Arc<Ends>> {
        use crate::element::SendAsyncElementDyn;
        let mut ends = HashMap::new();
        let mut seen = HashSet::new();
        for start in pipeline.sources() {
            let (mut sinks, mut seekable) = (Vec::new(), false);
            let mut open = vec![start];
            while let Some(id) = open.pop() {
                if !seen.insert(id) {
                    continue;
                }
                let (parents, children) = (pipeline.parents(id), pipeline.children(id));
                if let Some(node) = pipeline.get_node(id) {
                    if node.element_type() == ElementType::Sink {
                        sinks.push(id);
                    }
                    seekable |= parents.is_empty()
                        && node.element().is_some_and(SendAsyncElementDyn::is_seekable);
                }
                open.extend(parents.into_iter().chain(children).map(|(next, _)| next));
            }
            if seekable && sinks.len() > 1 {
                let shared = Ends::new(sinks.len());
                ends.extend(sinks.into_iter().map(|id| (id, Arc::clone(&shared))));
            }
        }
        ends
    }

    /// Whether some sink of a hybrid run is linked to a source by tasks all
    /// the way. A flush crosses no RT thread.
    fn flush_reaches_a_sink(pipeline: &Pipeline, partition: &GraphPartition) -> bool {
        let tasks: HashSet<NodeId> = partition.async_nodes.iter().copied().collect();
        let mut open = pipeline.sources();
        let mut seen = HashSet::new();
        while let Some(id) = open.pop() {
            if !tasks.contains(&id) || !seen.insert(id) {
                continue;
            }
            if pipeline
                .get_node(id)
                .is_some_and(|node| node.element_type() == ElementType::Sink)
            {
                return true;
            }
            open.extend(pipeline.children(id).into_iter().map(|(next, _)| next));
        }
        false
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

mod channels;
mod demuxer;
mod dispatch;
mod ends;
mod muxer;
mod pause;
mod preroll;
mod segments;
mod sink;
mod source;
mod transform;
mod upstream;

use channels::*;
use demuxer::*;
use dispatch::*;
use ends::{EndWatch, Ends};
use muxer::*;
use pause::PauseControl;
use preroll::{PictureCell, PictureOwed, PrerollWatch};
use segments::*;
use sink::*;
use source::*;
use transform::*;
use upstream::*;

#[cfg(test)]
mod tests;
