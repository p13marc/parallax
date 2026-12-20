//! Zenoh pub/sub and query elements.
//!
//! Provides Zenoh-based distributed communication for pipelines.
//!
//! - [`ZenohSrc`]: Subscribe to a Zenoh key expression (async source)
//! - [`ZenohSink`]: Publish to a Zenoh key expression (async sink)
//! - [`ZenohQueryable`]: Respond to Zenoh queries
//! - [`ZenohQuerier`]: Query Zenoh resources
//!
//! Requires the `zenoh` feature flag. The `zenoh-unstable` feature
//! additionally enables reliability control and matching listeners (zenoh's
//! own `unstable` API surface).
//!
//! # Wire format
//!
//! Samples carry the raw buffer bytes as payload and the buffer's
//! [`Metadata`] (PTS/DTS/duration/sequence/flags/format) in a versioned
//! rkyv **attachment** — see [`super::zenoh_wire`] and `docs/zenoh-wire.md`.
//! Non-parallax subscribers can consume the payload and ignore the
//! attachment; parallax subscribers reconstruct full metadata. Publishing to
//! non-parallax-aware consumers that reject attachments can be forced with
//! [`ZenohSink::without_metadata`].

#![cfg(feature = "zenoh")]

use crate::buffer::{Buffer, MemoryHandle};
use crate::control::RateMeter;
use crate::element::{AsyncSink, AsyncSource, ConsumeContext, ProduceContext, ProduceResult};
use crate::error::{Error, Result};
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::{BufferFlags, Metadata};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use zenoh::Session;
use zenoh::key_expr::KeyExpr;

use super::zenoh_wire::{KEY_EXPR_META, WireMetadata, WireTerminal, encoding_for_format};

/// Congestion control mode for Zenoh publishing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZenohCongestionControl {
    /// Block if the network is congested.
    #[default]
    Block,
    /// Drop messages if the network is congested.
    Drop,
}

impl From<ZenohCongestionControl> for zenoh::qos::CongestionControl {
    fn from(cc: ZenohCongestionControl) -> Self {
        match cc {
            ZenohCongestionControl::Block => zenoh::qos::CongestionControl::Block,
            ZenohCongestionControl::Drop => zenoh::qos::CongestionControl::Drop,
        }
    }
}

/// Priority level for Zenoh messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZenohPriority {
    /// Real-time priority.
    RealTime,
    /// Interactive high priority.
    InteractiveHigh,
    /// Interactive low priority.
    InteractiveLow,
    /// Data high priority.
    DataHigh,
    /// Data priority (default).
    #[default]
    Data,
    /// Data low priority.
    DataLow,
    /// Background priority.
    Background,
}

impl From<ZenohPriority> for zenoh::qos::Priority {
    fn from(p: ZenohPriority) -> Self {
        match p {
            ZenohPriority::RealTime => zenoh::qos::Priority::RealTime,
            ZenohPriority::InteractiveHigh => zenoh::qos::Priority::InteractiveHigh,
            ZenohPriority::InteractiveLow => zenoh::qos::Priority::InteractiveLow,
            ZenohPriority::DataHigh => zenoh::qos::Priority::DataHigh,
            ZenohPriority::Data => zenoh::qos::Priority::Data,
            ZenohPriority::DataLow => zenoh::qos::Priority::DataLow,
            ZenohPriority::Background => zenoh::qos::Priority::Background,
        }
    }
}

/// Reliability mode for Zenoh publishing (requires `zenoh-unstable`).
#[cfg(feature = "zenoh-unstable")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZenohReliability {
    /// Deliver reliably (retransmit on loss).
    #[default]
    Reliable,
    /// Best effort (a lost sample is superseded by the next).
    BestEffort,
}

#[cfg(feature = "zenoh-unstable")]
impl From<ZenohReliability> for zenoh::qos::Reliability {
    fn from(r: ZenohReliability) -> Self {
        match r {
            ZenohReliability::Reliable => zenoh::qos::Reliability::Reliable,
            ZenohReliability::BestEffort => zenoh::qos::Reliability::BestEffort,
        }
    }
}

/// Default arena slot size for received samples (grows on demand).
/// Which wire contract an element speaks (#231, #223).
///
/// Not merely a choice of attachment codec: a profile fixes five coupled
/// decisions at once, and the combinations that cross them are nonsense.
///
/// | | `Parallax` | `Media` |
/// |---|---|---|
/// | attachment | rkyv [`WireMetadata`] | CBOR [`FrameMeta`](crate::wire::FrameMeta) |
/// | QoS default | Block / Data | best-effort · drop · interactive-high |
/// | sequence | forwarded from the buffer | owned by the publisher |
/// | wildcards | legal | refused |
/// | keyframe flag | `SYNC_POINT` passthrough | derived from the bytes |
///
/// `Media` implements the `@media` plane, a contract parallax does not own —
/// it is a conformant implementer, not the author. It never *builds* an
/// `@media` key (it has no origin and no producer chunk), never publishes a
/// catalogue, and never touches the control plane: it takes the key it is
/// given and carries pixels on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WireProfile {
    /// parallax↔parallax links: full metadata, parallax's own conventions.
    #[default]
    Parallax,
    /// The `@media` plane: one access unit per sample, codec on the
    /// `Encoding`, CBOR `FrameMeta` on the attachment.
    Media,
}

/// The process-wide zenoh session the pipeline-string factory uses (#222).
///
/// `zenoh::open` builds a whole transport stack and starts scouting, so a
/// pipeline like `zenohsrc key=a ! … ! zenohsink key=b` must not open two.
/// Library callers keep using `with_session` to supply their own.
///
/// `tokio::sync::OnceCell` rather than `std::sync::OnceLock` because opening
/// is async and `OnceLock::get_or_init` is not.
static SHARED_SESSION: tokio::sync::OnceCell<Session> = tokio::sync::OnceCell::const_new();

/// Environment variable naming a zenoh JSON5 config file for [`shared_session`].
pub const ZENOH_CONFIG_ENV: &str = "PARALLAX_ZENOH_CONFIG";

/// The config key both helpers read and write.
const TIMESTAMPING_KEY: &str = "timestamping/enabled";

/// Raised once if an operator's config file turns session timestamping off.
static TIMESTAMPING_WARNED: AtomicBool = AtomicBool::new(false);

/// The zenoh config parallax opens its own sessions with (#245).
///
/// zenoh's defaults plus **session timestamping**, which the `@media` profile
/// requires: [`FrameMeta`](crate::wire::FrameMeta) carries no wallclock on
/// purpose, so the HLC stamp zenoh puts on the sample is the only clock a
/// consumer has for frame age. zenoh's own default is
/// `{router: true, peer: false, client: false}` and parallax opens as a peer,
/// so without this every sample it publishes goes out unstamped.
///
/// Deliberately does *not* read `PARALLAX_ZENOH_CONFIG` — that belongs to
/// [`shared_session`], and the standalone constructors have never honoured it.
///
/// `drop_future_timestamp` is left at its `false` default on purpose: it makes
/// a clock-skewed sample get re-stamped rather than dropped, and for a video
/// plane a re-stamped frame beats a missing one.
pub fn session_config() -> Result<zenoh::Config> {
    let mut config = zenoh::Config::default();
    config
        .insert_json5(TIMESTAMPING_KEY, "true")
        .map_err(|e| Error::Element(format!("zenoh config {TIMESTAMPING_KEY}: {e}")))?;
    Ok(config)
}

/// Load an operator's config file, filling in timestamping only if it is silent.
///
/// The operator wins: a file that says `timestamping/enabled: false` keeps it,
/// and gets one warning because the `@media` profile is unmeasurable that way.
/// A file that says *nothing* has expressed no opinion — most exist only to set
/// `connect/endpoints` — so it gets the same default [`session_config`] uses.
fn config_from_file(path: &str) -> Result<zenoh::Config> {
    let mut config = zenoh::Config::from_file(path)
        .map_err(|e| Error::Element(format!("{ZENOH_CONFIG_ENV}={path}: {e}")))?;

    if matches!(config.get_json(TIMESTAMPING_KEY).as_deref(), Ok("null")) {
        config
            .insert_json5(TIMESTAMPING_KEY, "true")
            .map_err(|e| Error::Element(format!("zenoh config {TIMESTAMPING_KEY}: {e}")))?;
    } else {
        warn_if_timestamping_off(&config, path, &TIMESTAMPING_WARNED);
    }
    Ok(config)
}

/// Which zenoh mode this config will open in.
///
/// `Config::default()` leaves `mode` unset and zenoh fills it in at
/// `expanded()` with `WhatAmI::default()`, which is `Peer` — so an absent mode
/// means peer, and that is the common case rather than an edge one.
fn config_mode(config: &zenoh::Config) -> &'static str {
    let raw = match config.get_json("mode") {
        Ok(raw) => raw,
        Err(_) => return "peer",
    };
    match serde_json::from_str::<Option<String>>(&raw).ok().flatten() {
        Some(mode) if mode == "router" => "router",
        Some(mode) if mode == "client" => "client",
        _ => "peer",
    }
}

/// zenoh's own default for `timestamping/enabled` in a given mode.
fn timestamping_default(mode: &str) -> bool {
    mode == "router"
}

/// Whether `config` will run an HLC, and so stamp what it publishes.
///
/// Mirrors zenoh's own resolution: the value may be absent, a bare bool, or a
/// per-mode map — and a map that omits *this* mode falls back to zenoh's
/// default for it, not to the map's other entries.
fn timestamping_enabled(config: &zenoh::Config) -> bool {
    let mode = config_mode(config);
    let Ok(raw) = config.get_json(TIMESTAMPING_KEY) else {
        return timestamping_default(mode);
    };
    match serde_json::from_str::<serde_json::Value>(&raw) {
        Ok(serde_json::Value::Bool(enabled)) => enabled,
        Ok(serde_json::Value::Object(per_mode)) => per_mode
            .get(mode)
            .and_then(serde_json::Value::as_bool)
            .unwrap_or_else(|| timestamping_default(mode)),
        _ => timestamping_default(mode),
    }
}

/// Warn once if `config` leaves timestamping off for its own mode.
///
/// Returns whether it warned, so `warned` doubles as a test's observation
/// point rather than the warning only existing inside a tracing subscriber.
fn warn_if_timestamping_off(config: &zenoh::Config, source: &str, warned: &AtomicBool) -> bool {
    if timestamping_enabled(config) || warned.swap(true, Ordering::Relaxed) {
        return false;
    }
    tracing::warn!(
        "{source} disables zenoh session timestamping. The @media plane carries no \
         wallclock of its own, so consumers will read frame age against their own \
         clock instead of the publisher's — plausibly, and wrongly. Set \
         `timestamping: {{ enabled: true }}` unless you mean it."
    );
    true
}

/// The process-wide zenoh session, opening it on first use.
///
/// Configured from the file named by `PARALLAX_ZENOH_CONFIG`, or
/// [`session_config`] when that is unset.
pub async fn shared_session() -> Result<Session> {
    SHARED_SESSION
        .get_or_try_init(|| async {
            let config = match std::env::var(ZENOH_CONFIG_ENV) {
                Ok(path) => config_from_file(&path)?,
                Err(_) => session_config()?,
            };
            zenoh::open(config)
                .await
                .map_err(|e| Error::Element(format!("Zenoh open error: {e}")))
        })
        .await
        .cloned()
}

const DEFAULT_ARENA_SLOT: usize = 64 * 1024;
/// Slots for a querier, which holds every reply to one query at once.
const QUERIER_SLOT_COUNT: usize = 64;

/// What became of one received sample (#225).
///
/// `Ok(None)` used to mean both "the gate swallowed it" and "no arena slot",
/// and `produce` mapped both to `WouldBlock` — so a deliberate drop cost the
/// same 1 ms executor sleep as real back-pressure.
// `Buffer` is ~488 bytes and the other two are empty, which the size-difference
// lint flags. Boxing would add a heap allocation to the *delivery* path — the
// common case — to shrink two variants that are never allocated at all.
#[allow(clippy::large_enum_variant)]
enum SampleOutcome {
    /// Delivered.
    Buffer(Buffer),
    /// Swallowed on purpose (keyframe gate).
    Dropped,
    /// No output arena slot was free; the sample is lost.
    NoSlot,
    /// The publisher said goodbye (#224). `Some(message)` is a failure.
    Terminal(Option<String>),
}

/// What woke [`ZenohSrc::produce`] (#224).
#[allow(clippy::large_enum_variant)]
enum WireEvent {
    /// A sample arrived.
    Sample(zenoh::sample::Sample),
    /// Every sender is gone: the subscription is over.
    Closed,
    /// The publisher's liveliness token disappeared.
    PublisherLost,
    /// The application called [`ZenohSrcHandle::end_stream`].
    EndRequested,
}

/// Receive-queue depth, in samples (#225).
///
/// Small on purpose: this is live media, and a deep queue converts
/// publisher-side loss into latency rather than absorbing it. Not a builder
/// knob — the channel has to exist before the subscriber is declared, so a
/// `with_queue` called afterwards could not resize it, and a knob that
/// silently does nothing is worse than none.
const DEFAULT_RECV_QUEUE: usize = 8;

/// What a [`ZenohSrc`] does when the publisher's liveliness token vanishes
/// (#224).
///
/// The token disappears on a clean shutdown, on `kill -9`, and on a network
/// partition alike — it is a *liveness* signal, not an end-of-stream one. Only
/// a terminal sample distinguishes "the stream ended" from "the publisher went
/// away", which is why the default here is to keep waiting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PublisherLoss {
    /// Warn and keep the subscription open (default).
    ///
    /// Right for live video: a camera pipeline restarting is normal
    /// operation, and ending the receiving pipeline on every sender restart
    /// would turn a two-second gap into a dead viewer.
    #[default]
    Wait,
    /// End the stream — `produce` returns [`ProduceResult::Eos`].
    ///
    /// Right for a bounded transfer, where the publisher vanishing means the
    /// data is not coming.
    Eos,
}

/// Counters behind [`ZenohSrcHandle`], shared with the subscriber callback.
///
/// Hand-written `Default` rather than derived: `last_frame_age_us` starts at
/// `NO_FRAME_AGE`, and a derived zero would report every source as perfectly
/// fresh before it had received anything.
#[derive(Debug)]
struct ZenohSrcCounters {
    bytes_received: RateMeter,
    samples_received: RateMeter,
    /// The receive queue was full: the local pipeline is not keeping up.
    dropped_queue: AtomicU64,
    /// No output arena slot was free: the arena is undersized, or a consumer
    /// retains more than it declared through `retained_buffers()`.
    dropped_no_slot: AtomicU64,
    /// Samples the publisher sent that never arrived, inferred from a gap in
    /// the wire sequence — congestion drop, route change, or a late join.
    lost_wire: AtomicU64,
    /// Samples dropped because the keyframe gate had not opened yet.
    dropped_pre_keyframe: AtomicU64,
    /// The application asked this source to end (#224).
    end_requested: AtomicBool,
    /// Woken by `end_stream()` so a source parked on the wire notices.
    ///
    /// `notify_one`, not `notify_waiters`: it leaves a permit, so a request
    /// landing in the window between the flag check and the await is not lost
    /// — the same lazily-registered-waiter hazard `AppSink` had to design
    /// around (gotcha 15).
    end_signal: tokio::sync::Notify,
    /// How many times the publisher's liveliness token has disappeared.
    publisher_losses: AtomicU64,
    /// `Media` only: receive-timeout expiries, which produce no buffer.
    heartbeats: AtomicU64,
    /// Microseconds between the last sample's HLC stamp and its arrival here,
    /// or `NO_FRAME_AGE` when the sample carried no timestamp. See
    /// [`ZenohSrcHandle::last_frame_age`].
    last_frame_age_us: AtomicU64,
}

/// `last_frame_age_us` when nothing has been measured yet, or the publisher
/// stamps nothing. A real age is never this large.
const NO_FRAME_AGE: u64 = u64::MAX;

impl Default for ZenohSrcCounters {
    fn default() -> Self {
        Self {
            last_frame_age_us: AtomicU64::new(NO_FRAME_AGE),
            bytes_received: RateMeter::default(),
            samples_received: RateMeter::default(),
            dropped_queue: AtomicU64::default(),
            dropped_no_slot: AtomicU64::default(),
            lost_wire: AtomicU64::default(),
            dropped_pre_keyframe: AtomicU64::default(),
            end_requested: AtomicBool::default(),
            end_signal: tokio::sync::Notify::default(),
            publisher_losses: AtomicU64::default(),
            heartbeats: AtomicU64::default(),
        }
    }
}

/// Read-only runtime view of a [`ZenohSrc`] (#225).
///
/// Clone it *before* `Executor::start()` — the element is moved into its task
/// there. Follows the [`Queue2RangesHandle`](crate::control::Queue2RangesHandle)
/// shape: an `Arc` of atomics, polled whenever the application likes.
///
/// The three drop counters are deliberately separate. They mean different
/// things and point at different machines: `dropped_queue` says this host is
/// too slow, `dropped_no_slot` says this pipeline's arena is undersized, and
/// `lost_wire` says the samples never arrived. Conflating them makes an
/// operator debug the wrong end.
#[derive(Clone, Debug)]
pub struct ZenohSrcHandle {
    counters: Arc<ZenohSrcCounters>,
}

impl ZenohSrcHandle {
    /// Payload bytes delivered to the pipeline.
    pub fn bytes_received(&self) -> u64 {
        self.counters.bytes_received.total()
    }
    /// Samples taken off the wire.
    pub fn samples_received(&self) -> u64 {
        self.counters.samples_received.total()
    }
    /// Samples arriving per second, smoothed over
    /// [`RATE_WINDOW`](crate::control::RATE_WINDOW).
    pub fn samples_per_second(&self) -> f64 {
        self.counters.samples_received.per_second()
    }
    /// Arriving bitrate in bits per second, smoothed over
    /// [`RATE_WINDOW`](crate::control::RATE_WINDOW).
    ///
    /// Payload only, so it is directly comparable to the publisher's
    /// [`ZenohSinkHandle::bits_per_second`] across the wire — a gap between the
    /// two is loss, and both are measured the same way. zenoh's framing and the
    /// attachment are not counted.
    pub fn bits_per_second(&self) -> f64 {
        self.counters.bytes_received.per_second() * 8.0
    }
    /// Samples evicted because the receive queue was full.
    pub fn dropped_queue(&self) -> u64 {
        self.counters.dropped_queue.load(Ordering::Relaxed)
    }
    /// Samples dropped because no output arena slot was free.
    pub fn dropped_no_slot(&self) -> u64 {
        self.counters.dropped_no_slot.load(Ordering::Relaxed)
    }
    /// Samples inferred lost on the wire from a sequence gap.
    pub fn lost_wire(&self) -> u64 {
        self.counters.lost_wire.load(Ordering::Relaxed)
    }
    /// Samples dropped while waiting for the first keyframe.
    pub fn dropped_pre_keyframe(&self) -> u64 {
        self.counters.dropped_pre_keyframe.load(Ordering::Relaxed)
    }

    /// How many times the publisher's liveliness token has disappeared (#224).
    ///
    /// Counts under either [`PublisherLoss`] policy — an operator watching a
    /// flapping link wants the number whether or not it ends the stream.
    pub fn publisher_losses(&self) -> u64 {
        self.counters.publisher_losses.load(Ordering::Relaxed)
    }

    /// How stale the last sample was when it arrived, or `None` if it carried
    /// no timestamp (#289).
    ///
    /// # Why a receiver needs this next to [`lost_wire`](Self::lost_wire)
    ///
    /// Loss alone does not say *why* frames are missing, and no sender-side
    /// counter can tell you — see
    /// [`ZenohSinkHandle::samples_offered`](crate::control::ZenohSinkHandle::samples_offered).
    /// Age discriminates the two modes cleanly, because they differ by orders
    /// of magnitude: a link too narrow for the stream backs samples up behind
    /// a full transport queue, so what arrives is *old* (medians of 3.5 s and
    /// 9.1 s measured on a shaped link), while genuine in-flight packet loss
    /// discards frames without delaying the survivors (0.77 ms while losing
    /// 20 %). High loss plus high age is congestion — lower the bitrate. High
    /// loss plus low age is a lossy path — that is a network problem.
    ///
    /// # The one caveat, and it is a real one
    ///
    /// The stamp is the **publisher's** HLC reading, so across machines this
    /// is only as good as the clock sync between them: an unsynchronised pair
    /// makes the number meaningless, and a publisher whose clock runs ahead
    /// reads as `None` rather than as zero. Same-host and NTP-disciplined
    /// deployments are where it can be trusted.
    ///
    /// Every session parallax opens enables zenoh session timestamping (#245),
    /// so a parallax publisher always stamps. A foreign one need not.
    pub fn last_frame_age(&self) -> Option<std::time::Duration> {
        match self.counters.last_frame_age_us.load(Ordering::Relaxed) {
            NO_FRAME_AGE => None,
            us => Some(std::time::Duration::from_micros(us)),
        }
    }

    /// End this source's stream now (#224).
    ///
    /// The lever parallax exposes so an application can apply a policy
    /// parallax has no business knowing — the `@media` plane's `state`
    /// catalogue doc, for one: consuming it needs the zenkey key grammar, the
    /// origin, the producer chunk and the `StreamStatus` schema, none of which
    /// parallax has or should acquire. The application watches the doc; this
    /// is how it acts on it. `produce` returns
    /// [`ProduceResult::Eos`](crate::element::ProduceResult::Eos) at the next
    /// opportunity, even if it is parked waiting for a sample.
    ///
    /// Idempotent, and takes effect exactly once.
    pub fn end_stream(&self) {
        self.counters.end_requested.store(true, Ordering::Release);
        self.counters.end_signal.notify_one();
    }
}

/// `1, 10, 100, …` — the rate-limit ladder for drop warnings, matching the
/// executor's shed reporting. A per-sample warning would bury everything else.
/// How long ago the publisher stamped this sample, by the wall clocks at both
/// ends (#289).
///
/// `None` when the sample carries no timestamp, or when its stamp is in the
/// future — which is what an unsynchronised pair of clocks looks like, and is
/// better reported as "unknown" than as a saturated zero.
fn sample_age(sample: &zenoh::sample::Sample) -> Option<std::time::Duration> {
    sample
        .timestamp()?
        .get_time()
        .to_system_time()
        .elapsed()
        .ok()
}

fn is_power_of_ten(mut n: u64) -> bool {
    if n == 0 {
        return false;
    }
    while n.is_multiple_of(10) {
        n /= 10;
    }
    n == 1
}

/// A Zenoh source that subscribes to a key expression.
///
/// Implements [`AsyncSource`]; add to a pipeline with
/// [`Pipeline::add_async_source`](crate::pipeline::Pipeline::add_async_source).
///
/// Metadata handling: samples published by a parallax [`ZenohSink`] carry a
/// wire attachment from which full [`Metadata`] is restored; gaps in the
/// restored sequence numbers set [`BufferFlags::DISCONT`]. Samples from
/// foreign publishers (no/unknown attachment) get fabricated metadata with a
/// local sequence counter (a warning is logged once). The concrete key
/// expression a sample arrived on is stored under the
/// [`KEY_EXPR_META`](super::zenoh_wire::KEY_EXPR_META) metadata key when it
/// differs from the subscription key expression.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::ZenohSrc;
///
/// let src = ZenohSrc::new("demo/example/**").await?;
/// let node = pipeline.add_async_source("zenoh-in", src);
/// ```
pub struct ZenohSrc {
    name: String,
    key_expr: String,
    /// Held so the session outlives the subscriber declared on it. Dropping
    /// the last `Session` clone closes the session, which silently kills the
    /// subscription and makes `produce` report EOS on its first poll — a
    /// failure mode invisible whenever the caller happens to keep a clone of
    /// its own alive, as a process-wide test session does.
    _session: Session,
    // Held to keep the subscription alive.
    _subscriber: zenoh::pubsub::Subscriber<()>,
    /// Bounded and lossy (#225). An unbounded channel here meant a stalled
    /// pipeline grew memory without limit; drop-oldest is the right policy for
    /// live media, where the freshest frame is the one worth having.
    receiver: crate::pipeline::leaky::LeakyReceiver<zenoh::sample::Sample>,
    counters: Arc<ZenohSrcCounters>,
    /// Local counter for metadata fabricated for a foreign sample.
    sequence: u64,
    /// Last sequence number seen on the wire (for DISCONT detection).
    last_wire_sequence: Option<u64>,
    warned_foreign: bool,
    timeout: Option<Duration>,
    output: OutputArena,
    profile: WireProfile,
    /// `Media` only: what the key expression says the payload is, resolved at
    /// construction so `output_media_caps()` can answer before `prepare()`.
    shape: super::media_key::MediaKeyShape,
    /// `Media` only: drop samples until the first keyframe. A decoder fed a
    /// mid-GOP access unit produces nothing useful and complains for a whole
    /// GOP about it.
    waiting_for_keyframe: bool,
    /// `Media` only: whether the keyframe gate re-arms after a wire gap.
    resync_on_discont: bool,
    /// End the stream after this long with no sample at all (#224). Distinct
    /// from `timeout`, which is a heartbeat and keeps the stream open.
    stream_timeout: Option<Duration>,
    /// When `produce` last took a sample off the receive queue, or when the
    /// first `produce` began waiting: the stream timeout runs from here, in
    /// wall time, across `produce` calls (#576).
    ///
    /// Taken, not arrived (#672): a backlog of up to `DEFAULT_RECV_QUEUE`
    /// samples keeps it fresh until the pipeline has drained it, which only
    /// delays the verdict. Time outside `produce` counts, on purpose — a
    /// pause, a send blocked on a full link — because the timeout judges the
    /// publisher, and none of those stops it. A sample published meanwhile
    /// waits in the queue, and `tokio::time::timeout` polls its future before
    /// its deadline, so that sample is taken even once the deadline has
    /// passed: a live publisher never trips the timeout, however long the gap.
    last_sample: Option<Instant>,
    /// What to do when the publisher's liveliness token disappears.
    on_publisher_loss: PublisherLoss,
    /// Fires once per liveliness `Delete`. Bounded: a flapping publisher must
    /// not grow memory, and every event past the first says the same thing.
    liveliness_rx: tokio::sync::mpsc::Receiver<()>,
    /// Held to keep the liveliness subscription alive.
    _liveliness: Option<zenoh::pubsub::Subscriber<()>>,
}

impl ZenohSrc {
    /// Create a new Zenoh source with a new session.
    pub async fn new(key_expr: impl Into<String>) -> Result<Self> {
        let session = zenoh::open(session_config()?)
            .await
            .map_err(|e| Error::Element(format!("Zenoh open error: {}", e)))?;

        Self::with_session(session, key_expr).await
    }

    /// Create a new Zenoh source using an existing session.
    ///
    /// zenoh's `Session` is cheaply cloneable (`Arc`-backed) — clone it to
    /// share one session across multiple elements.
    pub async fn with_session(session: Session, key_expr: impl Into<String>) -> Result<Self> {
        let key_expr = key_expr.into();
        let name = format!("zenohsrc-{}", &key_expr[..key_expr.len().min(30)]);

        let counters = Arc::new(ZenohSrcCounters::default());
        let (tx, rx) = crate::pipeline::leaky::channel(DEFAULT_RECV_QUEUE);

        let cb_counters = Arc::clone(&counters);
        let cb_name = name.clone();
        let subscriber = session
            .declare_subscriber(&key_expr)
            .callback(move |sample| {
                use crate::pipeline::leaky::LossyPush;
                // This runs on a zenoh runtime thread and must never block, so
                // there is no back-pressure to apply — the honest choice is to
                // drop the oldest and say how often.
                if let LossyPush::SentEvictedOldest(_) = tx.send_lossy(sample) {
                    let n = cb_counters.dropped_queue.fetch_add(1, Ordering::Relaxed) + 1;
                    crate::observability::record_buffer_dropped("pipeline", &cb_name);
                    if is_power_of_ten(n) {
                        tracing::warn!(
                            "{cb_name}: receive queue full, dropping oldest samples \
                             ({n} total) — the pipeline is not keeping up with the publisher"
                        );
                    }
                }
            })
            .await
            .map_err(|e| Error::Element(format!("Zenoh subscribe error: {}", e)))?;

        // #224: watch the publisher's liveliness on the same key expression.
        // Always declared, whatever the policy — the warning is worth having
        // even when the stream is meant to survive a restart — and stable in
        // zenoh 1.10, so no `zenoh-unstable` is involved.
        let (live_tx, liveliness_rx) = tokio::sync::mpsc::channel(1);
        let live_counters = Arc::clone(&counters);
        let live_name = name.clone();
        let liveliness = session
            .liveliness()
            .declare_subscriber(&key_expr)
            .callback(move |sample| {
                // Put is the publisher appearing; only Delete is a loss.
                if sample.kind() != zenoh::sample::SampleKind::Delete {
                    return;
                }
                let n = live_counters
                    .publisher_losses
                    .fetch_add(1, Ordering::Relaxed)
                    + 1;
                tracing::warn!("{live_name}: publisher liveliness lost ({n} total)");
                // A full channel already carries the same news; this runs on a
                // zenoh runtime thread and must never block.
                let _ = live_tx.try_send(());
            })
            .await
            .map_err(|e| {
                tracing::warn!("{name}: liveliness subscribe failed: {e}");
                e
            })
            .ok();

        Ok(Self {
            name,
            key_expr,
            _session: session,
            _subscriber: subscriber,
            receiver: rx,
            counters,
            sequence: 0,
            last_wire_sequence: None,
            warned_foreign: false,
            timeout: None,
            output: OutputArena::new(defaults::SOURCE_SLOT_COUNT).grow_to_fit(),
            profile: WireProfile::Parallax,
            shape: super::media_key::MediaKeyShape::Opaque,
            waiting_for_keyframe: false,
            resync_on_discont: false,
            stream_timeout: None,
            last_sample: None,
            on_publisher_loss: PublisherLoss::Wait,
            liveliness_rx,
            _liveliness: liveliness,
        })
    }

    /// Subscribe to an `@media` tier key.
    ///
    /// The key must be concrete: the plane revoked the tier wildcard, because
    /// `…/video/h264/*` delivers every tier of a stream interleaved on one
    /// subscriber, unseparable except by re-parsing the key per sample.
    /// Exact-tier subscription *is* the quality choice.
    ///
    /// Because the codec is a literal chunk of the key, `output_media_caps()`
    /// is honest before a single sample arrives — which is what lets a graph
    /// under `ConverterPolicy::Deny` prepare deterministically.
    pub async fn media(key_expr: impl Into<String>) -> Result<Self> {
        let session = zenoh::open(session_config()?)
            .await
            .map_err(|e| Error::Element(format!("Zenoh open error: {}", e)))?;
        Self::media_with_session(session, key_expr).await
    }

    /// Subscribe to an `@media` tier key using an existing session.
    pub async fn media_with_session(session: Session, key_expr: impl Into<String>) -> Result<Self> {
        let key_expr = key_expr.into();
        if super::media_key::has_wildcard(&key_expr) {
            return Err(Error::Element(format!(
                "@media subscriptions must name one exact tier, got a wildcard: {key_expr}"
            )));
        }

        let shape = super::media_key::MediaKeyShape::parse(&key_expr);
        let mut src = Self::with_session(session, key_expr).await?;
        src.profile = WireProfile::Media;
        src.waiting_for_keyframe = true;
        src.shape = shape;
        Ok(src)
    }

    /// Whether to re-arm the keyframe gate after a wire discontinuity.
    ///
    /// Default `false`. Re-arming throws away a whole GOP for one lost
    /// packet, and the decoders already degrade gracefully with a rate-limited
    /// warning — opt in when you would rather freeze than smear.
    pub fn with_resync_on_discont(mut self, resync: bool) -> Self {
        self.resync_on_discont = resync;
        self
    }

    /// Which wire contract this source speaks.
    pub fn profile(&self) -> WireProfile {
        self.profile
    }

    /// Samples dropped because the keyframe gate had not opened yet.
    pub fn dropped_pre_keyframe(&self) -> u64 {
        self.counters.dropped_pre_keyframe.load(Ordering::Relaxed)
    }

    /// A read-only view of this source's counters, cloneable before start.
    pub fn control(&self) -> ZenohSrcHandle {
        ZenohSrcHandle {
            counters: Arc::clone(&self.counters),
        }
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Set a receive heartbeat. On expiry an empty buffer flagged
    /// [`BufferFlags::TIMEOUT`] is produced instead of waiting forever, and
    /// the subscription stays open.
    ///
    /// **Not on `@media`.** There, an expiry posts a rate-limited bus warning
    /// and nothing else: the plane's samples are whole access units, and
    /// handing a decoder a zero-length one labelled as a frame is a defect,
    /// not a heartbeat. Use [`with_stream_timeout`](Self::with_stream_timeout)
    /// to actually end a silent stream.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// End the stream after `timeout` with no sample at all (#224).
    ///
    /// Off by default, and deliberately distinct from
    /// [`with_timeout`](Self::with_timeout): that one is a heartbeat that
    /// keeps the stream open, this one is a verdict. `produce` returns
    /// [`ProduceResult::Eos`](crate::element::ProduceResult::Eos), so the
    /// receiving pipeline ends cleanly rather than hanging on a publisher
    /// that stopped without saying so — the case neither a terminal sample
    /// nor a liveliness token covers, because a wedged publisher is still
    /// alive and never sent a goodbye.
    ///
    /// The two compose: a heartbeat can fire many times inside one stream
    /// timeout, and only the stream timeout ends anything.
    ///
    /// It is wall time, counted from the last sample this source took off its
    /// receive queue, and a pause of the receiving pipeline counts toward it
    /// (#672): it judges the publisher, which a pause here does not stop. A
    /// sample published during the pause is waiting when the pipeline resumes
    /// and is taken first, so only a publisher silent for longer than the
    /// timeout ends the stream — and the source can reach that verdict while
    /// the pipeline is still paused. Samples still queued when the publisher
    /// falls silent (the receive queue holds a few) delay the verdict until
    /// the pipeline has taken them.
    pub fn with_stream_timeout(mut self, timeout: Duration) -> Self {
        self.stream_timeout = Some(timeout);
        self
    }

    /// What to do when the publisher's liveliness token disappears (#224).
    ///
    /// Default [`PublisherLoss::Wait`].
    pub fn on_publisher_loss(mut self, policy: PublisherLoss) -> Self {
        self.on_publisher_loss = policy;
        self
    }

    /// Get the key expression.
    pub fn key_expr(&self) -> &str {
        &self.key_expr
    }

    /// Get the number of bytes received.
    pub fn bytes_received(&self) -> u64 {
        self.counters.bytes_received.total()
    }

    /// Get the number of samples received.
    pub fn samples_received(&self) -> u64 {
        self.counters.samples_received.total()
    }

    /// Get statistics.
    pub fn stats(&self) -> ZenohStats {
        ZenohStats {
            bytes_transferred: self.bytes_received(),
            samples: self.samples_received(),
        }
    }

    /// Acquire a slot for `len` bytes, or `None` if every slot is taken.
    ///
    /// Rounding up to a power of two is what stops growth from reallocating on
    /// every slightly-larger sample.
    fn acquire(&mut self, len: usize) -> Result<Option<crate::memory::SharedSlotRef>> {
        self.output
            .set_min_slot_size(len.next_power_of_two().max(DEFAULT_ARENA_SLOT));
        self.output.try_acquire(len, "zenohsrc")
    }

    /// Await the next thing that can happen to this source (#224).
    ///
    /// Three races, all cancel-safe: `poll_recv` is a bare poll,
    /// `mpsc::Receiver::recv` is documented cancel-safe, and `Notified` only
    /// consumes its permit on completion. Nothing is lost when a sibling
    /// branch wins.
    ///
    /// `LeakyReceiver::recv` is test-only by design — production drives it
    /// through `poll_recv` — so poll it directly rather than widening that.
    async fn next_wire_event(&mut self) -> WireEvent {
        tokio::select! {
            biased;
            // An explicit end wins over anything queued behind it: the
            // application asked, and there is no point delivering more.
            () = self.counters.end_signal.notified() => WireEvent::EndRequested,
            sample = std::future::poll_fn(|cx| self.receiver.poll_recv(cx)) => match sample {
                Some(sample) => WireEvent::Sample(sample),
                None => WireEvent::Closed,
            },
            Some(()) = self.liveliness_rx.recv() => WireEvent::PublisherLost,
        }
    }

    /// Build a buffer from a received sample.
    /// `None` means no output slot was free. The sample is already off the
    /// wire, so it is lost — the same as any other zenoh congestion drop, and
    /// the receiver's DISCONT tracking already reports it.
    fn sample_to_buffer(&mut self, sample: zenoh::sample::Sample) -> Result<SampleOutcome> {
        // No `into_owned()` (#226): the payload is copied once, straight into
        // the arena slot, the same as every other source in this tree. It used
        // to be materialised as a `Vec` first and then copied again.
        let now = std::time::Instant::now();
        self.counters
            .bytes_received
            .add_at(sample.payload().len() as u64, now);
        self.counters.samples_received.add_at(1, now);
        self.counters.last_frame_age_us.store(
            sample_age(&sample).map_or(NO_FRAME_AGE, |age| age.as_micros() as u64),
            Ordering::Relaxed,
        );

        if self.profile == WireProfile::Media {
            return self.media_sample_to_buffer(sample);
        }

        let mut metadata = match sample.attachment().and_then(|a| {
            let bytes = a.to_bytes();
            WireMetadata::decode(&bytes)
        }) {
            Some(wire) => {
                // #224: a zero-payload sample whose attachment says goodbye.
                // Checked before the sequence bookkeeping so the terminal's
                // own sequence does not read as a gap.
                if let Some(terminal) = &wire.terminal {
                    return Ok(SampleOutcome::Terminal(match terminal {
                        super::zenoh_wire::WireTerminal::Eos => None,
                        super::zenoh_wire::WireTerminal::Error { message } => Some(message.clone()),
                    }));
                }
                let mut metadata = wire.to_metadata();
                // A gap in the published sequence means samples were lost on
                // the wire (congestion drop, late join).
                if let Some(prev) = self.last_wire_sequence
                    && wire.sequence != prev.wrapping_add(1)
                {
                    metadata.flags |= BufferFlags::DISCONT;
                    self.counters
                        .lost_wire
                        .fetch_add(samples_lost(prev, wire.sequence), Ordering::Relaxed);
                }
                self.last_wire_sequence = Some(wire.sequence);
                metadata
            }
            None => {
                if !self.warned_foreign {
                    self.warned_foreign = true;
                    tracing::warn!(
                        key_expr = %self.key_expr,
                        "zenoh sample without parallax attachment; fabricating metadata \
                         (foreign or pre-v2 publisher)"
                    );
                }
                let metadata = Metadata::from_sequence(self.sequence);
                self.sequence += 1;
                metadata
            }
        };

        let key = sample.key_expr().as_str();
        if key != self.key_expr {
            metadata.set(KEY_EXPR_META, key.to_string());
        }

        self.buffer_from(sample.payload(), metadata)
    }

    /// An empty TIMEOUT-flagged buffer (produced when `with_timeout` fires).
    /// Build a buffer from an `@media` sample (#223).
    ///
    /// The plane's contract, read back: the payload is one whole access unit,
    /// the codec is on the `Encoding` (never sniffed), and per-frame metadata
    /// is a CBOR `FrameMeta` on the attachment.
    fn media_sample_to_buffer(&mut self, sample: zenoh::sample::Sample) -> Result<SampleOutcome> {
        let frame = sample
            .attachment()
            .and_then(|a| crate::wire::FrameMeta::from_cbor(&a.to_bytes()));

        let Some(frame) = frame else {
            // A publisher on this plane that sends no FrameMeta is not
            // conformant; say so once and pass the bytes on rather than
            // dropping a stream that might still decode.
            if !self.warned_foreign {
                self.warned_foreign = true;
                tracing::warn!(
                    "zenohsrc '{}': @media sample without a FrameMeta attachment; \
                     delivering with synthesised metadata",
                    self.name
                );
            }
            let metadata = Metadata::from_sequence(self.sequence);
            self.sequence += 1;
            return self.buffer_from(sample.payload(), metadata);
        };

        let mut metadata = frame.to_metadata();

        // A gap means the publisher's samples did not all arrive. So does the
        // very first sample of a subscription: joining a live stream partway
        // *is* a discontinuity, and it never used to be flagged because the
        // "previous sequence" started empty.
        let discont = match self.last_wire_sequence {
            Some(prev) => {
                let gap = frame.sequence != prev.wrapping_add(1);
                if gap {
                    self.counters
                        .lost_wire
                        .fetch_add(samples_lost(prev, frame.sequence), Ordering::Relaxed);
                }
                gap
            }
            // The first sample of a subscription: a late join is a
            // discontinuity, but nothing was lost on the wire.
            None => true,
        };
        if discont {
            metadata.flags |= BufferFlags::DISCONT;
            if self.resync_on_discont {
                self.waiting_for_keyframe = true;
            }
        }
        self.last_wire_sequence = Some(frame.sequence);

        // Never hand a decoder a mid-GOP access unit.
        if self.waiting_for_keyframe {
            if !frame.keyframe {
                let n = self
                    .counters
                    .dropped_pre_keyframe
                    .fetch_add(1, Ordering::Relaxed)
                    + 1;
                if n == 1 {
                    tracing::debug!(
                        "zenohsrc '{}': waiting for a keyframe before delivering",
                        self.name
                    );
                }
                return Ok(SampleOutcome::Dropped);
            }
            self.waiting_for_keyframe = false;
        }

        // Coded geometry, when the publisher knew it.
        if let (Some(codec), true) = (self.shape.codec(), frame.width > 0 && frame.height > 0) {
            metadata.set_coded_video_dims(codec, frame.width, frame.height);
        } else if let Some(codec) = self.shape.codec() {
            metadata.format = Some(crate::format::MediaFormat::Video(codec));
        }

        self.buffer_from(sample.payload(), metadata)
    }

    /// Copy a sample's payload into an arena slot and pair it with `metadata`.
    ///
    /// Walks `ZBytes::slices()` rather than asking for a contiguous view
    /// (#226): a payload that arrived in several transport fragments would
    /// otherwise be flattened into a `Vec` first and copied again. This is one
    /// copy either way.
    fn buffer_from(
        &mut self,
        payload: &zenoh::bytes::ZBytes,
        metadata: Metadata,
    ) -> Result<SampleOutcome> {
        let len = payload.len();
        let Some(mut slot) = self.acquire(len)? else {
            return Ok(SampleOutcome::NoSlot);
        };
        copy_zbytes_into(payload, slot.data_mut());
        Ok(SampleOutcome::Buffer(Buffer::new(
            MemoryHandle::with_len(slot, len),
            metadata,
        )))
    }

    /// What a `with_timeout` expiry produces.
    ///
    /// On `@media` it produces *nothing*: the plane's samples are whole access
    /// units, so a zero-length one flagged TIMEOUT is a malformed frame, and
    /// the decoders downstream have no way to tell it apart from one. Warn
    /// (rate-limited, on the ladder the drop counters use) and keep waiting;
    /// `with_stream_timeout` is the knob that actually ends a silent stream.
    fn heartbeat(&mut self, ctx: &mut ProduceContext<'_>) -> Result<ProduceResult> {
        if self.profile == WireProfile::Media {
            let n = self.counters.heartbeats.fetch_add(1, Ordering::Relaxed) + 1;
            if is_power_of_ten(n) {
                let warning = format!(
                    "{}: no @media sample within the receive timeout ({n} total)",
                    self.name
                );
                tracing::warn!("{warning}");
                ctx.post_message(crate::pipeline::bus::MessageKind::Warning {
                    warning,
                    debug: Some(self.key_expr.clone()),
                });
            }
            return Ok(ProduceResult::WouldBlock);
        }
        Ok(match self.timeout_buffer()? {
            Some(b) => ProduceResult::OwnBuffer(b),
            None => ProduceResult::WouldBlock,
        })
    }

    fn timeout_buffer(&mut self) -> Result<Option<Buffer>> {
        let Some(slot) = self.acquire(0)? else {
            return Ok(None);
        };
        let mut metadata = Metadata::from_sequence(self.sequence);
        self.sequence += 1;
        metadata.flags |= BufferFlags::TIMEOUT;
        Ok(Some(Buffer::new(MemoryHandle::with_len(slot, 0), metadata)))
    }
}

impl crate::control::Controllable for ZenohSrc {
    type Control = ZenohSrcHandle;

    /// A poll-anytime view of this source's counters.
    ///
    /// Clone it *before* `executor.start()` — the element is moved into its
    /// task there.
    fn control(&self) -> ZenohSrcHandle {
        ZenohSrc::control(self)
    }
}

impl AsyncSource for ZenohSrc {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    async fn produce(&mut self, ctx: &mut ProduceContext<'_>) -> Result<ProduceResult> {
        // Loop rather than answering `WouldBlock` for a sample the keyframe
        // gate deliberately swallowed (#225): the executor sleeps 1 ms per
        // `WouldBlock`, so a pre-keyframe burst — a whole GOP, routinely —
        // used to be paced at 1 kHz for no reason. `WouldBlock` is reserved
        // for the one case that genuinely means "ask me again later": no
        // output slot was free.
        loop {
            // #224: an end asked for while this task was elsewhere.
            if self.counters.end_requested.load(Ordering::Acquire) {
                tracing::info!("{}: ending on request", self.name);
                return Ok(ProduceResult::Eos);
            }

            // Two independent clocks (#224). The heartbeat keeps the stream
            // open and runs afresh in every `produce`; only the stream
            // timeout ends it, and it runs from the last sample taken, in
            // wall time (#576, #672). Armed afresh too, a heartbeat shorter
            // than it fired first every time and the stream never ended.
            let since = *self.last_sample.get_or_insert_with(Instant::now);
            let stream_left = self
                .stream_timeout
                .map(|limit| limit.saturating_sub(since.elapsed()));
            let deadline = match (self.timeout, stream_left) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };

            let event = match deadline {
                Some(d) => match tokio::time::timeout(d, self.next_wire_event()).await {
                    Ok(event) => event,
                    Err(_) => {
                        // The stream timeout is the verdict; the heartbeat is
                        // not. When both are due, the verdict wins.
                        if let Some(limit) = self.stream_timeout
                            && stream_left == Some(d)
                        {
                            tracing::warn!(
                                "{}: no sample for {limit:?}, ending the stream",
                                self.name
                            );
                            return Ok(ProduceResult::Eos);
                        }
                        return self.heartbeat(ctx);
                    }
                },
                None => self.next_wire_event().await,
            };

            let sample = match event {
                WireEvent::Sample(sample) => {
                    self.last_sample = Some(Instant::now());
                    sample
                }
                WireEvent::Closed => return Ok(ProduceResult::Eos),
                WireEvent::EndRequested => {
                    tracing::info!("{}: ending on request", self.name);
                    return Ok(ProduceResult::Eos);
                }
                WireEvent::PublisherLost => {
                    let n = self.counters.publisher_losses.load(Ordering::Relaxed);
                    ctx.post_message(crate::pipeline::bus::MessageKind::Warning {
                        warning: format!("{}: publisher liveliness lost ({n} total)", self.name),
                        debug: Some(self.key_expr.clone()),
                    });
                    match self.on_publisher_loss {
                        PublisherLoss::Eos => return Ok(ProduceResult::Eos),
                        // A restarting camera is normal operation; the
                        // subscription survives it and picks the stream back
                        // up when the publisher returns.
                        PublisherLoss::Wait => {
                            if self.profile == WireProfile::Media {
                                // Whatever comes back starts a new GOP as far
                                // as this decoder is concerned.
                                self.waiting_for_keyframe = true;
                            }
                            continue;
                        }
                    }
                }
            };

            match self.sample_to_buffer(sample)? {
                SampleOutcome::Buffer(b) => return Ok(ProduceResult::OwnBuffer(b)),
                SampleOutcome::NoSlot => {
                    let n = self
                        .counters
                        .dropped_no_slot
                        .fetch_add(1, Ordering::Relaxed)
                        + 1;
                    crate::observability::record_buffer_dropped("pipeline", &self.name);
                    if is_power_of_ten(n) {
                        tracing::warn!(
                            "{}: no output slot for an arriving sample ({n} total) — the \
                             arena is undersized, or a consumer retains more than it declares",
                            self.name
                        );
                        ctx.post_message(crate::pipeline::bus::MessageKind::Warning {
                            warning: format!(
                                "{}: dropping samples, no output arena slot ({n} total)",
                                self.name
                            ),
                            debug: None,
                        });
                    }
                    return Ok(ProduceResult::WouldBlock);
                }
                // Swallowed on purpose — go straight back for the next one.
                SampleOutcome::Dropped => continue,
                // #224: the publisher said goodbye. An error crosses the
                // machine boundary as an error, extending #85's rule: a
                // receiving pipeline must not report a clean EOS for a
                // stream that failed at the other end.
                SampleOutcome::Terminal(None) => {
                    tracing::info!("{}: publisher signalled end of stream", self.name);
                    return Ok(ProduceResult::Eos);
                }
                SampleOutcome::Terminal(Some(message)) => {
                    return Err(Error::Element(format!(
                        "{}: publisher failed: {message}",
                        self.name
                    )));
                }
            }
        }
    }

    fn name(&self) -> &str {
        &self.name
    }

    /// Caps derived from the key expression, not from received data (#223).
    ///
    /// On `@media` the codec is a literal chunk of the key, so this is honest
    /// at `prepare()` time — before a single sample has arrived. That matters:
    /// `prepare()` is synchronous and runs first, so caps derived from the
    /// wire would be `Video(H264)` on one run and `Any` on the next depending
    /// on network timing, and the same pipeline string would pass under
    /// `ConverterPolicy::Deny` once and fail the next time.
    ///
    /// A key naming no codec parallax knows reports `Bytes` rather than `Any`:
    /// `Bytes` intersects with anything, so `Deny` still never fails on it,
    /// and it says "opaque bytes", which is true, where `Any` says "anything",
    /// which is not.
    fn output_media_caps(&self) -> crate::format::ElementMediaCaps {
        use crate::format::{ElementMediaCaps, FormatCaps, FormatMemoryCap, MemoryCaps};

        if self.profile != WireProfile::Media {
            return ElementMediaCaps::any();
        }

        let format = match self.shape.codec() {
            Some(codec) => FormatCaps::Video(codec),
            None => FormatCaps::Bytes,
        };
        ElementMediaCaps::new(vec![FormatMemoryCap::new(format, MemoryCaps::cpu_only())])
    }
}

/// Copy a zenoh payload into `dst`, whatever shape it arrived in (#226).
///
/// A `ZBytes` can be several non-contiguous regions — that is the whole point
/// of its zero-copy transport — and `to_bytes()` flattens those into a fresh
/// allocation before anyone can look at them. Walking the slices copies once,
/// straight into the arena slot, in every case.
///
/// `dst` must be at least `payload.len()` long.
fn copy_zbytes_into(payload: &zenoh::bytes::ZBytes, dst: &mut [u8]) {
    let mut offset = 0;
    for chunk in payload.slices() {
        dst[offset..offset + chunk.len()].copy_from_slice(chunk);
        offset += chunk.len();
    }
    debug_assert_eq!(offset, payload.len(), "slices() must cover the payload");
}

/// A payload published straight out of the producer's arena (#226).
///
/// [`Buffer::lend`] keeps the slot taken for exactly as long as zenoh holds
/// the slice, and costs two atomic increments and no syscall — so a frame
/// reaches the wire with **no** payload copy at all. Before this the sink
/// did `ctx.input().to_vec()` and zenoh copied that into its own `ZBuf`: two
/// copies per frame.
fn from_arena(buffer: &Buffer) -> zenoh::bytes::ZBytes {
    zenoh::bytes::ZBytes::from(buffer.lend())
}

/// How many published payloads zenoh may still be holding (#226).
///
/// Declared through `retained_buffers` (ABI 10) because those payloads now pin
/// slots in the *producer's* output arena — without this the upstream source
/// starves as soon as the transport batches. There is no zenoh API for the
/// real depth; this is a deliberate small over-estimate of what a `put` that
/// has already returned can still reference.
///
/// The knock-on effect is worth stating, and it applies to the **parallax
/// plane only**: under `CongestionControl::Block` this turns what used to be
/// unbounded heap growth into visible backpressure — the source runs out of
/// slots and answers `WouldBlock`. `@media` is `Drop` by contract (a stale
/// frame is worthless and the encoder must never block), so nothing there
/// blocks and nobody should "fix" it into blocking.
const PUBLISH_IN_FLIGHT: usize = 4;

/// How many viewer-arrival/departure events the handle buffers (#234).
///
/// Bounded and lossy: the matching callback runs on a zenoh runtime thread and
/// must never block on an application that stopped polling.
const DEMAND_EVENT_QUEUE: usize = 16;

/// How many samples went missing between two received sequence numbers that
/// are not consecutive.
///
/// A step forward lost what it skipped. A step back, or none, lost nothing
/// that can be counted — the publisher restarted its count, or a sample came
/// twice — and subtracting there used to add 2^64 - n to the counter. (A
/// count that wrapped past `u64::MAX` reads as a step back too; at one
/// sample a nanosecond that is five centuries away.)
fn samples_lost(previous: u64, received: u64) -> u64 {
    received.saturating_sub(previous).saturating_sub(1)
}

/// A change in who is listening (#234).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZenohDemandEvent {
    /// The publisher went from no matching subscribers to some.
    ViewersArrived,
    /// The publisher went from some matching subscribers to none.
    ViewersGone,
}

/// Counters and flags behind [`ZenohSinkHandle`], shared with the matching
/// listener's callback.
#[derive(Debug, Default)]
struct ZenohSinkCounters {
    /// *Offered*, not delivered — see [`ZenohSinkHandle::samples_offered`].
    bytes_offered: RateMeter,
    samples_offered: RateMeter,
    keyframes_sent: AtomicU64,
    /// A `RateMeter` since #258 made publish errors non-fatal: until then the
    /// count was structurally bounded by one, so a rate meant nothing.
    publish_errors: RateMeter,
    /// Failures since the last success, for the warn ladder. Not exported: a
    /// burst that recovered is not a figure anyone reads.
    consecutive_publish_errors: AtomicU64,
    /// Whether anyone is currently subscribed.
    has_viewers: AtomicBool,
    rising_edges: AtomicU64,
    falling_edges: AtomicU64,
    /// A keyframe request is queued for the executor's upstream path.
    keyframe_pending: AtomicBool,
    keyframe_requests: AtomicU64,
}

impl ZenohSinkCounters {
    /// Queue a keyframe request, coalescing with one already waiting.
    ///
    /// A viewer under packet loss will ask far faster than a GOP; the executor
    /// collects at most one per poll either way, so counting each ask as a
    /// separate event would be noise.
    fn request_keyframe(&self) -> bool {
        if self.keyframe_pending.swap(true, Ordering::AcqRel) {
            return false;
        }
        self.keyframe_requests.fetch_add(1, Ordering::Relaxed);
        true
    }
}

/// Runtime handle to a [`ZenohSink`] (#234).
///
/// Clone it *before* `Executor::start()` — the element is moved into its task
/// there.
///
/// # There is no viewer count
///
/// zenoh's `MatchingStatus` is a single boolean: "someone is listening" or
/// "nobody is". A count is not available and cannot be synthesised, so this
/// reports [`has_viewers`](Self::has_viewers) plus monotonic edge counters.
/// Anything claiming a number would be inventing one.
///
/// # The matching listener only sees the 0↔N edge
///
/// A second viewer joining beside a first produces **no** event. That is why
/// [`request_keyframe`](Self::request_keyframe) exists: an application that
/// knows a new viewer arrived — because it owns the control plane — asks
/// explicitly rather than waiting out a GOP.
#[derive(Clone, Debug)]
pub struct ZenohSinkHandle {
    counters: Arc<ZenohSinkCounters>,
    /// A `Receiver` cannot be cloned and the handle can, so the two share one
    /// behind a lock. `tokio::sync::Mutex`, not `std`'s: `event_timeout` holds
    /// it across an await, and blocking an executor thread there would be a
    /// real hazard rather than a lint.
    events: Arc<tokio::sync::Mutex<tokio::sync::mpsc::Receiver<ZenohDemandEvent>>>,
}

impl ZenohSinkHandle {
    /// Whether the publisher currently has matching subscribers.
    ///
    /// `true` on a build without `zenoh-unstable`, where matching status is
    /// unavailable — failing open, so an idle reaper built on this never kills
    /// a stream someone is watching.
    pub fn has_viewers(&self) -> bool {
        self.counters.has_viewers.load(Ordering::Relaxed)
    }

    /// How many times viewers have arrived (the 0→N edge).
    pub fn rising_edges(&self) -> u64 {
        self.counters.rising_edges.load(Ordering::Relaxed)
    }

    /// How many times the last viewer has left (the N→0 edge).
    pub fn falling_edges(&self) -> u64 {
        self.counters.falling_edges.load(Ordering::Relaxed)
    }

    /// The next demand change, if one is waiting. Non-blocking.
    /// `None` if another clone of this handle is mid-poll, which is
    /// indistinguishable from "nothing waiting" for a caller that is polling.
    pub fn try_event(&self) -> Option<ZenohDemandEvent> {
        self.events.try_lock().ok()?.try_recv().ok()
    }

    /// Wait for the next demand change, giving up after `timeout`.
    pub async fn event_timeout(&self, timeout: Duration) -> Option<ZenohDemandEvent> {
        tokio::time::timeout(timeout, async {
            let mut rx = self.events.lock().await;
            rx.recv().await
        })
        .await
        .ok()
        .flatten()
    }

    /// Keep `valve` open exactly while someone is subscribed.
    ///
    /// The point of a valve in front of an encoder: a stream nobody watches
    /// costs no encode. The returned task opens the valve when the first
    /// viewer arrives and closes it when the last one leaves, and ends when
    /// the sink does. Demand events only wake it — they are lossy by design —
    /// and [`has_viewers`](Self::has_viewers) is what it acts on, re-read at
    /// least every half second.
    ///
    /// Two things to get right around it. The publisher is declared on the
    /// sink's first buffer, and behind a closed valve there is none: call
    /// [`ZenohSink::ensure_publisher`] before the pipeline starts, or no
    /// viewer is ever seen. And without the `zenoh-unstable` feature there is
    /// no matching status, `has_viewers` answers `true`, and the valve simply
    /// stays open.
    ///
    /// **The task takes the handle's demand events for itself** — every clone
    /// of a handle reads one queue — so an application that also wants them
    /// should poll `has_viewers` and the edge counters instead, and one valve
    /// task per sink is the limit. The sink reads none of them: its own
    /// keyframe request on a rising edge does not pass through this queue.
    ///
    /// Must be called from within a tokio runtime.
    pub fn open_valve_while_watched(
        &self,
        valve: crate::elements::flow::ValveControl,
    ) -> tokio::task::JoinHandle<()> {
        let handle = self.clone();
        tokio::spawn(async move {
            loop {
                if handle.has_viewers() {
                    valve.open();
                } else {
                    valve.close();
                }
                let mut events = handle.events.lock().await;
                let woken = tokio::time::timeout(Duration::from_millis(500), events.recv()).await;
                // A closed channel: the sink is gone, and the stream with it.
                if let Ok(None) = woken {
                    break;
                }
            }
        })
    }

    /// Ask upstream for a decoder entry point.
    ///
    /// Queues an [`Event::ForceKeyUnit`](crate::event::Event::ForceKeyUnit) for
    /// the executor to carry toward the sources, where the first encoder
    /// consumes it. Repeated calls before collection coalesce.
    pub fn request_keyframe(&self) {
        self.counters.request_keyframe();
    }

    /// Keyframe requests raised, from every origin.
    pub fn keyframe_requests(&self) -> u64 {
        self.counters.keyframe_requests.load(Ordering::Relaxed)
    }

    /// Samples handed to zenoh — **offered, not delivered** (#289).
    ///
    /// # No sender-side counter can see a transport drop
    ///
    /// Under [`ZenohCongestionControl::Drop`] — which the `@media` profile
    /// pins, and which is the right choice for live video — `put()` returns
    /// `Ok` whether or not the sample reaches the wire. Zenoh discards it
    /// internally when its queue is full, and there is no API to read that
    /// back: zenoh counts transport drops only under its own `stats` cargo
    /// feature, and only per **link**, never per publisher, so one session
    /// with many publishers cannot attribute a link-level number to a sink.
    /// [`Block`](ZenohCongestionControl::Block) would convert the loss into
    /// back-pressure and make it visible, but that stalls the pipeline behind
    /// the slowest viewer, which is the opposite trade for live video.
    ///
    /// So on a congested link this and *delivered* diverge silently and
    /// enormously. Measured on a shaped veth lab at 1.69 Mbps offered: a
    /// receiver saw 44 of 255 sequences over a 300 kbit link and 14 of 193
    /// over a 100 kbit one, while every sender-side counter — this one,
    /// [`bytes_offered`](Self::bytes_offered),
    /// [`publish_errors`](Self::publish_errors) — read what it always reads.
    ///
    /// # What does work
    ///
    /// The **receiver**, on two axes at once:
    /// [`ZenohSrcHandle::lost_wire`] counts gaps in `FrameMeta.sequence`, and
    /// [`ZenohSrcHandle::last_frame_age`] says how stale the samples that did
    /// arrive were. The pair distinguishes the two failure modes, which loss
    /// alone cannot: in the same lab, congestion showed median frame ages of
    /// 3.5 s and 9.1 s, while genuine in-flight loss on a lossy link showed
    /// 0.77 ms while losing 20 % of frames. Three orders of magnitude apart,
    /// with sender counters at zero in every case.
    pub fn samples_offered(&self) -> u64 {
        self.counters.samples_offered.total()
    }

    /// Payload bytes handed to zenoh — offered, not delivered. See
    /// [`samples_offered`](Self::samples_offered).
    pub fn bytes_offered(&self) -> u64 {
        self.counters.bytes_offered.total()
    }

    /// Samples offered per second, smoothed over
    /// [`RATE_WINDOW`](crate::control::RATE_WINDOW).
    ///
    /// Keeps its name: a rate makes no delivery claim that the total does not.
    pub fn samples_per_second(&self) -> f64 {
        self.counters.samples_offered.per_second()
    }

    /// Published bitrate in bits per second, smoothed over
    /// [`RATE_WINDOW`](crate::control::RATE_WINDOW).
    ///
    /// Payload only: zenoh's own framing, the CBOR attachment and the transport
    /// headers are not counted, so this is lower than what a packet capture
    /// sees. It is the figure comparable to an encoder's
    /// [`bits_per_second`](crate::control::EncoderStatsHandle::bits_per_second).
    pub fn bits_per_second(&self) -> f64 {
        self.counters.bytes_offered.per_second() * 8.0
    }

    /// Samples published carrying a decoder entry point.
    ///
    /// No rate: one per GOP is not a figure anyone reads per second.
    pub fn keyframes_sent(&self) -> u64 {
        self.counters.keyframes_sent.load(Ordering::Relaxed)
    }

    /// Publishes that failed, and were dropped.
    ///
    /// **Not a congestion signal.** Under [`ZenohCongestionControl::Drop`] —
    /// which the `@media` profile pins — a congested link discards the sample
    /// inside zenoh's transport and returns *success*, and zenoh offers no way
    /// to read that back. So this counts session and transport faults only,
    /// never the far more common loss. See
    /// [`samples_offered`](Self::samples_offered) for what can and cannot be
    /// observed from this end.
    ///
    /// It is a real, unbounded count since #258: a failed publish drops the
    /// sample rather than ending the run, unless the sink was built with
    /// [`with_fatal_publish_errors`](ZenohSink::with_fatal_publish_errors).
    pub fn publish_errors(&self) -> u64 {
        self.counters.publish_errors.total()
    }

    /// Failed publishes per second, smoothed over
    /// [`RATE_WINDOW`](crate::control::RATE_WINDOW).
    ///
    /// A rate is the useful shape here: a session that is broken fails on
    /// every buffer, so the count climbs with the framerate and only the rate
    /// distinguishes "one hiccup" from "the link is gone".
    pub fn publish_errors_per_second(&self) -> f64 {
        self.counters.publish_errors.per_second()
    }
}

/// A Zenoh sink that publishes to a key expression.
///
/// Implements [`AsyncSink`]; add to a pipeline with
/// [`Pipeline::add_async_sink`](crate::pipeline::Pipeline::add_async_sink).
///
/// Each buffer is published as one zenoh sample: payload = raw buffer bytes,
/// attachment = wire-serialized [`Metadata`] (unless
/// [`without_metadata`](Self::without_metadata)), sample encoding derived
/// from the buffer's media format (or overridden with
/// [`with_encoding`](Self::with_encoding)).
///
/// At the end of a run [`finish`](AsyncSink::finish) publishes the terminal
/// sample (none on `@media`, with [`without_metadata`](Self::without_metadata),
/// or when nothing was ever published), then undeclares the liveliness
/// token. Dropped without it — after
/// [`abort`](crate::pipeline::PipelineHandle::abort), or a `start()` that
/// fails after spawning (#623) — the sink has no `Drop` of its own: no
/// terminal is published, and zenoh undeclares the token as it drops, so a
/// [`ZenohSrc`] sees only the publisher lost, which its [`PublisherLoss`]
/// policy answers (the default keeps waiting), and never the run's reason.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::{ZenohSink, ZenohCongestionControl, ZenohPriority};
///
/// let sink = ZenohSink::new("demo/example/video").await?
///     .with_congestion_control(ZenohCongestionControl::Drop)
///     .with_priority(ZenohPriority::InteractiveHigh)
///     .with_express(true);
/// let node = pipeline.add_async_sink("zenoh-out", sink);
/// ```
pub struct ZenohSink {
    name: String,
    key_expr: String,
    session: Session,
    publisher: Option<zenoh::pubsub::Publisher<'static>>,
    congestion_control: ZenohCongestionControl,
    priority: ZenohPriority,
    express: bool,
    /// #258: whether a failed `put` ends the run. Off — a live publisher
    /// outlives a transport hiccup.
    fatal_publish_errors: bool,
    #[cfg(feature = "zenoh-unstable")]
    reliability: Option<ZenohReliability>,
    encoding: Option<zenoh::bytes::Encoding>,
    forward_custom_keys: Vec<&'static str>,
    attach_metadata: bool,
    profile: WireProfile,
    /// `Media` only: the publisher owns the wire sequence. `metadata.sequence`
    /// is per-element and gets rewritten mid-graph (an encoder sets it to its
    /// own frame count), so only the publisher knows what actually went out —
    /// which is what makes a subscriber's gap detection mean anything.
    wire_sequence: u64,
    /// `Media` only: keeps every published keyframe a self-contained decoder
    /// entry point.
    param_sets: Option<crate::codec::annexb::ParamSetCache>,
    counters: Arc<ZenohSinkCounters>,
    /// Kept alive so the matching listener keeps firing; dropping it
    /// undeclares the subscription to matching status.
    #[cfg(feature = "zenoh-unstable")]
    _matching: Option<zenoh::matching::MatchingListener<()>>,
    /// Only the matching listener pushes demand events, so without
    /// `zenoh-unstable` there is nothing to send and the sender would be dead
    /// weight. The receiver still exists: a handle taken on such a build is
    /// usable, its event stream is simply always empty.
    #[cfg(feature = "zenoh-unstable")]
    demand_tx: Option<tokio::sync::mpsc::Sender<ZenohDemandEvent>>,
    demand_rx: Option<tokio::sync::mpsc::Receiver<ZenohDemandEvent>>,
    /// Declared alongside the publisher (#224). Its disappearance is what
    /// tells a subscriber the publisher is gone in the cases no goodbye can
    /// cover — `kill -9`, a partition, a crashed host. Held here so it lives
    /// exactly as long as the element does; `finish` undeclares it explicitly
    /// so a graceful end is prompt rather than whenever the drop happens to
    /// propagate.
    liveliness: Option<zenoh::liveliness::LivelinessToken>,
}

impl ZenohSink {
    /// Create a new Zenoh sink with a new session.
    pub async fn new(key_expr: impl Into<String>) -> Result<Self> {
        let session = zenoh::open(session_config()?)
            .await
            .map_err(|e| Error::Element(format!("Zenoh open error: {}", e)))?;

        Self::with_session(session, key_expr).await
    }

    /// Create a new Zenoh sink using an existing session.
    ///
    /// zenoh's `Session` is cheaply cloneable (`Arc`-backed) — clone it to
    /// share one session across multiple elements.
    pub async fn with_session(session: Session, key_expr: impl Into<String>) -> Result<Self> {
        let key_expr = key_expr.into();
        let name = format!("zenohsink-{}", &key_expr[..key_expr.len().min(30)]);
        #[cfg(feature = "zenoh-unstable")]
        let (demand_tx, demand_rx) = tokio::sync::mpsc::channel(DEMAND_EVENT_QUEUE);
        #[cfg(not(feature = "zenoh-unstable"))]
        let (_demand_tx, demand_rx) = tokio::sync::mpsc::channel(DEMAND_EVENT_QUEUE);

        // The publisher is created lazily so QoS builder methods can run first.
        Ok(Self {
            name,
            key_expr,
            session,
            publisher: None,
            congestion_control: ZenohCongestionControl::Block,
            priority: ZenohPriority::Data,
            express: false,
            fatal_publish_errors: false,
            #[cfg(feature = "zenoh-unstable")]
            reliability: None,
            encoding: None,
            forward_custom_keys: Vec::new(),
            attach_metadata: true,
            profile: WireProfile::Parallax,
            wire_sequence: 0,
            param_sets: None,
            counters: {
                let c = Arc::new(ZenohSinkCounters::default());
                // Fail open where matching status is unavailable: an idle
                // reaper built on `has_viewers()` must not kill a live stream
                // just because the build cannot tell.
                #[cfg(not(feature = "zenoh-unstable"))]
                c.has_viewers.store(true, Ordering::Relaxed);
                c
            },
            #[cfg(feature = "zenoh-unstable")]
            _matching: None,
            #[cfg(feature = "zenoh-unstable")]
            demand_tx: Some(demand_tx),
            demand_rx: Some(demand_rx),
            liveliness: None,
        })
    }

    /// Publish on the `@media` plane.
    ///
    /// Applies the plane's `frame` QoS profile — best-effort, drop,
    /// interactive-high — because a stale frame is worthless and the encoder
    /// must never block. A plain declared publisher, never an
    /// AdvancedPublisher: recovering a superseded frame is anti-useful.
    ///
    /// # Express is deliberately off (#262)
    ///
    /// It was on until zenkey RFC v1.26 M1 removed it from this profile, and
    /// the reasoning above never implied it: *a stale frame is worthless* is
    /// [`Drop`](ZenohCongestionControl::Drop) plus
    /// [`InteractiveHigh`](ZenohPriority::InteractiveHigh), and *the encoder
    /// must never block* is best-effort plus drop. Express is a third,
    /// independent axis — **do not wait to batch** — and batching engages only
    /// under back-pressure, so express is a no-op on an unsaturated link and
    /// spends per-message framing at exactly the moment a `drop` profile
    /// should be shedding instead. The `alert` profile keeps it, because
    /// rare-and-must-arrive is the case it is for.
    ///
    /// [`with_express(true)`](Self::with_express) still turns it back on: the
    /// three QoS axes are a deployment's to tune, unlike
    /// [`without_metadata`](Self::without_metadata) and
    /// [`with_forward_custom_keys`](Self::with_forward_custom_keys), which
    /// change the wire contract and are refused on this plane.
    ///
    /// The key must be a concrete tier key. Wildcards are refused rather than
    /// warned about: publishing under one is a lie about identity, and
    /// subscribing under one would interleave every tier of a stream on a
    /// single subscriber.
    pub async fn media(key_expr: impl Into<String>) -> Result<Self> {
        let session = zenoh::open(session_config()?)
            .await
            .map_err(|e| Error::Element(format!("Zenoh open error: {}", e)))?;
        Self::media_with_session(session, key_expr).await
    }

    /// Publish on the `@media` plane using an existing session.
    pub async fn media_with_session(session: Session, key_expr: impl Into<String>) -> Result<Self> {
        let key_expr = key_expr.into();
        if super::media_key::has_wildcard(&key_expr) {
            return Err(Error::Element(format!(
                "@media keys must be concrete, got a wildcard: {key_expr}"
            )));
        }

        let codec = super::media_key::MediaKeyShape::parse(&key_expr).codec();
        let mut sink = Self::with_session(session, key_expr).await?;
        sink.profile = WireProfile::Media;
        // The plane's `frame` QoS profile.
        sink.congestion_control = ZenohCongestionControl::Drop;
        sink.priority = ZenohPriority::InteractiveHigh;
        // Off, and stated rather than left to the struct default: the three
        // lines above pin the other axes, so a silent absence here would read
        // as an oversight and invite someone to "fix" it. See the doc above
        // for why express is not part of this profile (#262).
        sink.express = false;
        #[cfg(feature = "zenoh-unstable")]
        {
            sink.reliability = Some(ZenohReliability::BestEffort);
        }
        sink.param_sets = match codec {
            Some(crate::format::VideoCodec::H264) => Some(
                crate::codec::annexb::ParamSetCache::new(crate::codec::annexb::NalCodec::H264),
            ),
            Some(crate::format::VideoCodec::H265) => Some(
                crate::codec::annexb::ParamSetCache::new(crate::codec::annexb::NalCodec::H265),
            ),
            // Every JPEG is self-contained; other codecs carry their headers
            // in band and have no Annex-B parameter-set concept.
            _ => None,
        };
        Ok(sink)
    }

    /// Which wire contract this sink speaks.
    pub fn profile(&self) -> WireProfile {
        self.profile
    }

    /// The congestion control this sink will declare its publisher with.
    pub fn congestion_control(&self) -> ZenohCongestionControl {
        self.congestion_control
    }

    /// The priority this sink will declare its publisher with.
    pub fn priority(&self) -> ZenohPriority {
        self.priority
    }

    /// Whether this sink will declare its publisher as express.
    ///
    /// Readable because the QoS axes are precisely what a conformance check
    /// wants to compare against the profile it expects (#262) — without a
    /// getter the only way to observe them is a packet capture.
    pub fn express(&self) -> bool {
        self.express
    }

    /// Ask upstream for a decoder entry point (#213, #234).
    ///
    /// Queues an [`Event::ForceKeyUnit`](crate::event::Event::ForceKeyUnit)
    /// for the executor to carry toward the sources, where the first encoder
    /// consumes it. In a passthrough graph — an RTSP camera republished
    /// verbatim — nothing can satisfy it, and that is the honest outcome:
    /// RTSP has no standard way to ask a camera for an IDR.
    ///
    /// Repeated calls before the executor collects coalesce into one request.
    /// A viewer under packet loss will ask far faster than a GOP.
    pub fn request_keyframe(&mut self) {
        self.counters.request_keyframe();
    }

    /// How many keyframe requests this sink has raised.
    pub fn keyframe_requests(&self) -> u64 {
        self.counters.keyframe_requests.load(Ordering::Relaxed)
    }

    /// Whether the publisher currently has matching subscribers.
    pub fn has_viewers(&self) -> bool {
        self.counters.has_viewers.load(Ordering::Relaxed)
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Set the congestion control mode.
    pub fn with_congestion_control(mut self, cc: ZenohCongestionControl) -> Self {
        self.congestion_control = cc;
        self
    }

    /// Set the priority.
    pub fn with_priority(mut self, priority: ZenohPriority) -> Self {
        self.priority = priority;
        self
    }

    /// Enable/disable express mode (send immediately, don't batch).
    ///
    /// Express trades bandwidth for latency; leave it off on constrained
    /// links where batching wins.
    pub fn with_express(mut self, express: bool) -> Self {
        self.express = express;
        self
    }

    /// End the run when a publish fails, instead of dropping and counting it
    /// (#258).
    ///
    /// Off by default. A live publisher — a camera republishing to `@media`,
    /// a 24/7 sensor — should outlive a transport fault the same way the
    /// executor sheds a `PoolExhausted` rather than tearing the graph down: a
    /// dropped frame beats a dead pipeline, and the frame was best-effort and
    /// droppable by contract anyway. Every failure is counted
    /// ([`publish_errors`](ZenohSinkHandle::publish_errors)) and warned about
    /// on a 1st/10th/100th ladder, so it is never silent.
    ///
    /// Turn it on for batch work, where a publish that did not happen means
    /// the output is incomplete and finishing quietly is worse than failing.
    ///
    /// This covers **per-sample** failures only. Failing to *declare* the
    /// publisher — an invalid key expression, a session that will not open —
    /// stays fatal either way: that is a configuration fault, not a hiccup,
    /// and retrying it per buffer would spin.
    pub fn with_fatal_publish_errors(mut self, fatal: bool) -> Self {
        self.fatal_publish_errors = fatal;
        self
    }

    /// Set the reliability mode (requires the `zenoh-unstable` feature).
    #[cfg(feature = "zenoh-unstable")]
    pub fn with_reliability(mut self, reliability: ZenohReliability) -> Self {
        self.reliability = Some(reliability);
        self
    }

    /// Override the sample encoding, as a MIME-like string (`"video/h264"`,
    /// `"application/octet-stream;profile=x"`). By default it is derived from
    /// each buffer's media format, falling back to `zenoh/bytes`.
    ///
    /// A string rather than zenoh's `Encoding`, so a zenoh bump is not a
    /// breaking change here (#322).
    pub fn with_encoding(mut self, encoding: impl Into<String>) -> Self {
        self.encoding = Some(zenoh::bytes::Encoding::from(encoding.into()));
        self
    }

    /// Restrict which byte-valued custom entries travel (#220).
    ///
    /// A **filter**, not an allowlist: by default *every* byte entry
    /// ([`Metadata::set_bytes`](crate::metadata::Metadata::set_bytes)) is
    /// forwarded and the receiver re-attaches it under its real key. Call this
    /// only to send less than that — a stream whose metadata is large or
    /// sensitive, where the peer needs `"stanag/klv"` and nothing else.
    ///
    /// It used to be the other way round, gated by a two-entry hardcoded list
    /// in the core crate, so an application's own `"myapp/telemetry"` vanished
    /// at the first hop no matter what it asked for.
    ///
    /// Refused on `@media`: that plane carries pixels and nothing else.
    pub fn with_forward_custom_keys(mut self, keys: &[&'static str]) -> Result<Self> {
        if self.profile == WireProfile::Media {
            return Err(Error::Element(
                "@media carries pixels and nothing else; side-band data belongs                  on the telemetry plane, not in the media attachment"
                    .to_string(),
            ));
        }
        self.forward_custom_keys = keys.to_vec();
        Ok(self)
    }

    /// Publish raw payloads only, without the metadata attachment
    /// (interop mode for consumers that must not see attachments).
    /// PTS and all other metadata are lost on the wire in this mode.
    pub fn without_metadata(mut self) -> Result<Self> {
        if self.profile == WireProfile::Media {
            return Err(Error::Element(
                "@media samples must carry a FrameMeta attachment;                  without_metadata() is not meaningful on that plane"
                    .to_string(),
            ));
        }
        self.attach_metadata = false;
        Ok(self)
    }

    /// Get the key expression.
    pub fn key_expr(&self) -> &str {
        &self.key_expr
    }

    /// Payload bytes handed to zenoh — offered, not delivered (#289). See
    /// [`ZenohSinkHandle::samples_offered`] for why the distinction matters.
    pub fn bytes_offered(&self) -> u64 {
        self.counters.bytes_offered.total()
    }

    /// Samples handed to zenoh — offered, not delivered (#289). See
    /// [`ZenohSinkHandle::samples_offered`].
    pub fn samples_offered(&self) -> u64 {
        self.counters.samples_offered.total()
    }

    /// Get statistics.
    pub fn stats(&self) -> ZenohStats {
        ZenohStats {
            bytes_transferred: self.bytes_offered(),
            samples: self.samples_offered(),
        }
    }

    /// Get a builder for a matching listener that fires when this publisher
    /// gains or loses matching subscribers (requires `zenoh-unstable`).
    /// Call after the first published buffer (the publisher is declared
    /// lazily) or after [`ensure_publisher`](Self::ensure_publisher).
    #[cfg(feature = "zenoh-unstable")]
    pub fn matching_listener(
        &self,
    ) -> Option<zenoh::matching::MatchingListenerBuilder<'_, zenoh::handlers::DefaultHandler>> {
        self.publisher.as_ref().map(|p| p.matching_listener())
    }

    /// A runtime handle: demand signal, keyframe requests, publish counters.
    ///
    /// Clone it **before** `Executor::start()` — the element is moved into its
    /// task there. Taking it also arms the demand-event channel; a sink whose
    /// handle was never taken buffers no events.
    pub fn control(&mut self) -> ZenohSinkHandle {
        let rx = self
            .demand_rx
            .take()
            .map(|rx| Arc::new(tokio::sync::Mutex::new(rx)))
            .unwrap_or_else(|| {
                // Already taken: hand out a live-but-empty receiver rather
                // than panicking on a second call.
                let (_tx, rx) = tokio::sync::mpsc::channel(1);
                Arc::new(tokio::sync::Mutex::new(rx))
            });
        ZenohSinkHandle {
            counters: Arc::clone(&self.counters),
            events: rx,
        }
    }

    /// Watch subscriber matching, so the publisher learns when viewers arrive.
    ///
    /// The `@media` plane asks a publisher to force a keyframe when a viewer
    /// appears, so a late joiner does not wait out a GOP. The rising edge does
    /// three things: flips `has_viewers`, notifies the handle, and queues an
    /// `Event::ForceKeyUnit` for the executor to carry upstream.
    ///
    /// Only the 0↔N edge is observable — zenoh reports a boolean, not a count
    /// — so an Nth viewer produces nothing here and must ask through
    /// [`ZenohSinkHandle::request_keyframe`].
    #[cfg(feature = "zenoh-unstable")]
    async fn arm_matching_listener(&mut self) -> Result<()> {
        let Some(publisher) = self.publisher.as_ref() else {
            return Ok(());
        };

        let counters = Arc::clone(&self.counters);
        let tx = self.demand_tx.clone();
        let name = self.name.clone();

        let listener = publisher
            .matching_listener()
            .callback(move |status| {
                let matching = status.matching();
                let was = counters.has_viewers.swap(matching, Ordering::AcqRel);
                if was == matching {
                    return;
                }
                let event = if matching {
                    counters.rising_edges.fetch_add(1, Ordering::Relaxed);
                    // A viewer just arrived with no decoder state at all.
                    counters.request_keyframe();
                    tracing::debug!("{name}: viewers arrived, requesting a keyframe");
                    ZenohDemandEvent::ViewersArrived
                } else {
                    counters.falling_edges.fetch_add(1, Ordering::Relaxed);
                    tracing::debug!("{name}: last viewer left");
                    ZenohDemandEvent::ViewersGone
                };
                if let Some(tx) = &tx {
                    // Lossy on purpose: this runs on a zenoh runtime thread.
                    let _ = tx.try_send(event);
                }
            })
            .await
            .map_err(|e| Error::Element(format!("Zenoh matching listener error: {e}")))?;

        // Seed from the current status: a subscriber that appeared between the
        // publisher and listener declarations would otherwise never produce an
        // edge, and the stream would sit there unwatched-looking.
        if let Ok(status) = publisher.matching_status().await
            && status.matching()
            && !self.counters.has_viewers.swap(true, Ordering::AcqRel)
        {
            self.counters.rising_edges.fetch_add(1, Ordering::Relaxed);
            self.counters.request_keyframe();
        }

        self._matching = Some(listener);
        Ok(())
    }

    /// Declare the publisher now (it is otherwise declared lazily on the
    /// first consumed buffer).
    pub async fn ensure_publisher(&mut self) -> Result<()> {
        if self.publisher.is_some() {
            return Ok(());
        }

        // An owned KeyExpr gives the publisher a 'static lifetime.
        let key_expr = KeyExpr::try_from(self.key_expr.clone())
            .map_err(|e| Error::Element(format!("Invalid key expression: {}", e)))?;

        let builder = self
            .session
            .declare_publisher(key_expr)
            .congestion_control(self.congestion_control.into())
            .priority(self.priority.into())
            .express(self.express);

        #[cfg(feature = "zenoh-unstable")]
        let builder = match self.reliability {
            Some(reliability) => builder.reliability(reliability.into()),
            None => builder,
        };

        let publisher = builder
            .await
            .map_err(|e| Error::Element(format!("Zenoh publisher error: {}", e)))?;

        self.publisher = Some(publisher);

        // The listener can only be declared on an existing publisher, and the
        // publisher is lazy, so this is the one place both are true.
        #[cfg(feature = "zenoh-unstable")]
        self.arm_matching_listener().await?;

        // #224: liveliness on the media key itself. A token is a separate
        // zenoh primitive with no payload, so it is not a sample on the plane
        // and does not offend RFC 07 §1 — which is why both profiles get it.
        // Stable API in zenoh 1.10: no `unstable` feature involved.
        match self
            .session
            .liveliness()
            .declare_token(self.key_expr.clone())
            .await
        {
            Ok(token) => self.liveliness = Some(token),
            // Not fatal. A publisher that cannot declare a token still
            // publishes; its subscribers simply lose the ungraceful-death
            // signal, which is exactly the situation before #224.
            Err(e) => tracing::warn!("{}: could not declare a liveliness token: {e}", self.name),
        }

        Ok(())
    }

    /// Publish the terminal sample, on the media key, in order (#224).
    ///
    /// `@media` gets none: the plane carries pixels and nothing else, and a
    /// consumer there learns the same fact from the liveliness token.
    async fn publish_terminal(&mut self, reason: WireTerminal) -> Result<()> {
        if self.profile == WireProfile::Media || !self.attach_metadata {
            return Ok(());
        }
        // Nothing was ever published, so there is no stream to end.
        let Some(publisher) = self.publisher.as_ref() else {
            return Ok(());
        };

        let attachment = WireMetadata::terminal(reason, self.wire_sequence).encode();
        publisher
            .put(Vec::new())
            .attachment(attachment)
            .await
            .map_err(|e| Error::Element(format!("Zenoh terminal put error: {e}")))
    }

    /// Count a failed publish, warn on the ladder, and decide whether it ends
    /// the run (#258).
    ///
    /// `Ok(())` — drop the sample and carry on — unless
    /// [`with_fatal_publish_errors`](Self::with_fatal_publish_errors) is set.
    /// The warn and the bus message are rate-limited to the 1st, 10th, 100th
    /// consecutive failure: a broken session fails on *every* buffer, so a
    /// message each would bury everything else in the log.
    fn record_publish_error(&self, ctx: &ConsumeContext<'_>, error: zenoh::Error) -> Result<()> {
        let now = std::time::Instant::now();
        self.counters.publish_errors.add_at(1, now);
        let total = self.counters.publish_errors.total();
        let consecutive = self
            .counters
            .consecutive_publish_errors
            .fetch_add(1, Ordering::Relaxed)
            + 1;

        if self.fatal_publish_errors {
            return Err(Error::Element(format!("Zenoh put error: {error}")));
        }

        if is_power_of_ten(consecutive) {
            tracing::warn!(
                "{}: publish failed, dropping the sample ({consecutive} in a row, {total} \
                 total): {error}",
                self.name
            );
            ctx.post_message(crate::pipeline::bus::MessageKind::Warning {
                warning: format!(
                    "{}: dropping samples, publish failed ({consecutive} in a row, {total} \
                     total)",
                    self.name
                ),
                debug: Some(error.to_string()),
            });
        }
        Ok(())
    }
}

impl AsyncSink for ZenohSink {
    async fn consume(&mut self, ctx: &ConsumeContext<'_>) -> Result<()> {
        self.ensure_publisher().await?;
        let publisher = self.publisher.as_ref().expect("publisher just ensured");

        let metadata = ctx.metadata();

        let encoding = self
            .encoding
            .clone()
            .unwrap_or_else(|| encoding_for_format(metadata.format.as_ref()));

        // The `@media` arm decides this by reading the bytes; the parallax arm
        // has only what upstream flagged. Hoisted out of the match so
        // `keyframes_sent` can count either.
        let mut keyframe = metadata.flags.is_keyframe();

        let (data, attachment) = match self.profile {
            WireProfile::Parallax => {
                // The sequence on the wire is the publisher's own count, as on
                // the `@media` plane, and for its reason: a receiver reads a
                // gap in it as samples lost, and `Metadata::sequence` is
                // whatever the last element upstream left there — a muxer
                // leaves zero on every buffer, which read as a loss before
                // each one.
                let sequence = self.wire_sequence;
                self.wire_sequence = self.wire_sequence.wrapping_add(1);
                let attachment = self.attach_metadata.then(|| {
                    let mut wire = WireMetadata::from_metadata(metadata, &self.forward_custom_keys);
                    wire.sequence = sequence;
                    wire.encode()
                });
                (from_arena(ctx.buffer()), attachment)
            }
            WireProfile::Media => {
                // Keep the keyframe promise at the byte level: repair a
                // keyframe that arrived without its parameter sets, then judge
                // the flag on the bytes we are actually about to send.
                let prepared = match &mut self.param_sets {
                    Some(cache) => cache.prepare(ctx.input()),
                    None => std::borrow::Cow::Borrowed(ctx.input()),
                };

                keyframe = match self.param_sets.as_ref().map(|c| c.codec()) {
                    Some(codec) => crate::codec::annexb::is_entry_point(&prepared, codec),
                    // No Annex-B notion of an entry point (JPEG, VP8/9, AV1):
                    // trust what the pipeline flagged.
                    None => metadata.flags.is_keyframe(),
                };

                let (width, height) = metadata.coded_video_dims().unwrap_or((0, 0));
                let mut frame = crate::wire::FrameMeta::from_metadata(metadata, width, height);
                frame.keyframe = keyframe;
                frame.sequence = self.wire_sequence;
                self.wire_sequence = self.wire_sequence.wrapping_add(1);

                // Borrowed is the overwhelmingly common case — every delta
                // frame and every well-formed keyframe — and it goes out
                // straight from the arena. Only a repaired keyframe, which
                // genuinely is new bytes, allocates.
                let payload = match prepared {
                    std::borrow::Cow::Borrowed(_) => from_arena(ctx.buffer()),
                    std::borrow::Cow::Owned(v) => zenoh::bytes::ZBytes::from(v),
                };
                (payload, Some(frame.to_cbor()))
            }
        };

        let len = data.len();
        let put = publisher.put(data).encoding(encoding);
        let put = match attachment {
            Some(bytes) => put.attachment(bytes),
            None => put,
        };

        if let Err(e) = put.await {
            return self.record_publish_error(ctx, e);
        }
        self.counters
            .consecutive_publish_errors
            .store(0, Ordering::Relaxed);

        let now = std::time::Instant::now();
        self.counters.bytes_offered.add_at(len as u64, now);
        self.counters.samples_offered.add_at(1, now);
        if keyframe {
            self.counters.keyframes_sent.fetch_add(1, Ordering::Relaxed);
        }

        Ok(())
    }

    fn name(&self) -> &str {
        &self.name
    }

    /// Publish the goodbye, then withdraw the liveliness token (#224).
    ///
    /// In that order, deliberately: a subscriber whose loss policy is `Eos`
    /// would otherwise end on the token and never see the terminal's reason,
    /// turning a reported failure into a silent clean end.
    ///
    /// The reason arrives as a parameter, so this does not need to snoop
    /// `handle_downstream_event` for it — #221 hands the sink task's own
    /// verdict straight to the hook. `Aborted` publishes `Eos`: a deliberate
    /// stop is not a failure, and the receiver's stream really did end.
    async fn finish(&mut self, reason: crate::pipeline::EndReason) -> Result<()> {
        use crate::pipeline::EndReason;

        let terminal = match reason {
            EndReason::Error(err) => WireTerminal::Error {
                message: match err.node() {
                    Some(node) => format!("{node}: {}", err.message()),
                    None => err.message().to_string(),
                },
            },
            EndReason::Eos | EndReason::Aborted => WireTerminal::Eos,
        };
        let published = self.publish_terminal(terminal).await;

        if let Some(token) = self.liveliness.take()
            && let Err(e) = token.undeclare().await
        {
            tracing::warn!("{}: liveliness undeclare failed: {e}", self.name);
        }

        published
    }

    /// Arena slots this sink can still be pinning (#226).
    ///
    /// A small over-estimate of what a `put` that has already returned can
    /// still reference: zenoh exposes no API for the real depth, and without
    /// declaring *some* hold the upstream source starves as soon as the
    /// transport batches.
    fn retained_buffers(&self) -> usize {
        PUBLISH_IN_FLIGHT
    }

    /// Hand a queued keyframe request to the executor's upstream path.
    ///
    /// Polled after every `consume`, so a request raised between samples goes
    /// out on the next one.
    fn take_upstream_event(&mut self) -> Option<crate::event::Event> {
        if !self.counters.keyframe_pending.swap(false, Ordering::AcqRel) {
            return None;
        }
        let count = self.counters.keyframe_requests.load(Ordering::Relaxed) as u32;
        Some(crate::event::Event::ForceKeyUnit(
            crate::event::ForceKeyUnitEvent::new(count),
        ))
    }
}

/// A Zenoh queryable that responds to queries.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::ZenohQueryable;
///
/// let mut queryable = ZenohQueryable::new("demo/example/query").await?;
/// while let Some(query) = queryable.recv_query()? {
///     query.reply(b"data").await?;
/// }
/// ```
pub struct ZenohQueryable {
    name: String,
    key_expr: String,
    // Held to keep the queryable alive.
    _queryable: zenoh::query::Queryable<()>,
    receiver: tokio::sync::mpsc::UnboundedReceiver<zenoh::query::Query>,
    queries_received: u64,
}

impl ZenohQueryable {
    /// Create a new Zenoh queryable with a new session.
    pub async fn new(key_expr: impl Into<String>) -> Result<Self> {
        let session = zenoh::open(session_config()?)
            .await
            .map_err(|e| Error::Element(format!("Zenoh open error: {}", e)))?;

        Self::with_session(session, key_expr).await
    }

    /// Create a new Zenoh queryable using an existing session.
    pub async fn with_session(session: Session, key_expr: impl Into<String>) -> Result<Self> {
        let key_expr = key_expr.into();
        let name = format!("zenoh-queryable-{}", &key_expr[..key_expr.len().min(30)]);

        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();

        let queryable = session
            .declare_queryable(&key_expr)
            .callback(move |query| {
                let _ = tx.send(query);
            })
            .await
            .map_err(|e| Error::Element(format!("Zenoh queryable error: {}", e)))?;

        Ok(Self {
            name,
            key_expr,
            _queryable: queryable,
            receiver: rx,
            queries_received: 0,
        })
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Get the key expression.
    pub fn key_expr(&self) -> &str {
        &self.key_expr
    }

    /// Get the number of queries received.
    pub fn queries_received(&self) -> u64 {
        self.queries_received
    }

    /// Receive the next query (blocking).
    pub fn recv_query(&mut self) -> Result<Option<ZenohQuery>> {
        match self.receiver.blocking_recv() {
            Some(query) => {
                self.queries_received += 1;
                Ok(Some(ZenohQuery { inner: query }))
            }
            None => Ok(None),
        }
    }

    /// Receive the next query asynchronously.
    pub async fn recv_query_async(&mut self) -> Result<Option<ZenohQuery>> {
        match self.receiver.recv().await {
            Some(query) => {
                self.queries_received += 1;
                Ok(Some(ZenohQuery { inner: query }))
            }
            None => Ok(None),
        }
    }

    /// Try to receive a query without blocking.
    pub fn try_recv_query(&mut self) -> Option<ZenohQuery> {
        match self.receiver.try_recv() {
            Ok(query) => {
                self.queries_received += 1;
                Some(ZenohQuery { inner: query })
            }
            Err(_) => None,
        }
    }

    /// Get the element name.
    pub fn name(&self) -> &str {
        &self.name
    }
}

/// A wrapped Zenoh query.
pub struct ZenohQuery {
    inner: zenoh::query::Query,
}

impl ZenohQuery {
    /// Get the key expression of the query.
    pub fn key_expr(&self) -> &str {
        self.inner.key_expr().as_str()
    }

    /// Get the query parameters.
    pub fn parameters(&self) -> &str {
        self.inner.parameters().as_str()
    }

    /// Get the query payload, if any.
    pub fn payload(&self) -> Option<Vec<u8>> {
        self.inner.payload().map(|p| p.to_bytes().into_owned())
    }

    /// Reply to the query with data.
    pub async fn reply(self, data: &[u8]) -> Result<()> {
        self.inner
            .reply(self.inner.key_expr().clone(), data)
            .await
            .map_err(|e| Error::Element(format!("Zenoh reply error: {}", e)))
    }

    /// Reply to the query with data and buffer metadata (serialized into the
    /// reply attachment, restored by [`ZenohQuerier`] on the other side).
    pub async fn reply_with_metadata(self, data: &[u8], metadata: &Metadata) -> Result<()> {
        let wire = WireMetadata::from_metadata(metadata, &[]);
        self.inner
            .reply(self.inner.key_expr().clone(), data)
            .attachment(wire.encode())
            .await
            .map_err(|e| Error::Element(format!("Zenoh reply error: {}", e)))
    }

    /// Reply with an error.
    pub async fn reply_err(self, error: &[u8]) -> Result<()> {
        self.inner
            .reply_err(error)
            .await
            .map_err(|e| Error::Element(format!("Zenoh reply error: {}", e)))
    }
}

/// A Zenoh querier that sends queries and receives replies.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::ZenohQuerier;
///
/// let mut querier = ZenohQuerier::new().await?;
/// let replies = querier.get("demo/example/**").await?;
/// ```
pub struct ZenohQuerier {
    name: String,
    session: Session,
    timeout: Duration,
    queries_sent: u64,
    replies_received: u64,
    output: OutputArena,
}

impl ZenohQuerier {
    /// Create a new Zenoh querier with a new session.
    pub async fn new() -> Result<Self> {
        let session = zenoh::open(session_config()?)
            .await
            .map_err(|e| Error::Element(format!("Zenoh open error: {}", e)))?;

        Ok(Self::with_session(session))
    }

    /// Create a new Zenoh querier using an existing session.
    pub fn with_session(session: Session) -> Self {
        Self {
            name: "zenoh-querier".to_string(),
            session,
            timeout: Duration::from_secs(10),
            queries_sent: 0,
            replies_received: 0,
            // 64, not one of the `defaults` floors: a query holds every reply
            // simultaneously, and nothing sizes this from the graph because a
            // querier is not an element.
            output: OutputArena::new(QUERIER_SLOT_COUNT).grow_to_fit(),
        }
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Set the query timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Get the number of queries sent.
    pub fn queries_sent(&self) -> u64 {
        self.queries_sent
    }

    /// Get the number of replies received.
    pub fn replies_received(&self) -> u64 {
        self.replies_received
    }

    /// Get the element name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Send a query and collect all replies.
    ///
    /// Replies published with a parallax metadata attachment (see
    /// [`ZenohQuery::reply_with_metadata`]) get their metadata restored;
    /// other replies get sequence-only metadata.
    pub async fn get(&mut self, key_expr: &str) -> Result<Vec<Buffer>> {
        self.get_inner(key_expr, None).await
    }

    /// Send a query with a payload value and collect all replies.
    pub async fn get_with_value(&mut self, key_expr: &str, value: &[u8]) -> Result<Vec<Buffer>> {
        self.get_inner(key_expr, Some(value)).await
    }

    async fn get_inner(&mut self, key_expr: &str, value: Option<&[u8]>) -> Result<Vec<Buffer>> {
        let builder = self.session.get(key_expr).timeout(self.timeout);
        let replies = match value {
            Some(value) => builder.payload(value).await,
            None => builder.await,
        }
        .map_err(|e| Error::Element(format!("Zenoh get error: {}", e)))?;

        self.queries_sent += 1;

        let mut buffers = Vec::new();
        let mut seq = 0u64;

        while let Ok(reply) = replies.recv_async().await {
            let Ok(sample) = reply.result() else {
                continue; // Query error reply, skip
            };
            let data = sample.payload().to_bytes().into_owned();

            let metadata = sample
                .attachment()
                .and_then(|a| WireMetadata::decode(&a.to_bytes()))
                .map(|wire| wire.to_metadata())
                .unwrap_or_else(|| Metadata::from_sequence(seq));
            seq += 1;

            // `ZenohQuerier` is not an element, so no budget ever reaches it —
            // the floor is all it gets, and `acquire`'s `PoolExhausted` reaches
            // application code that can handle it.
            self.output
                .set_min_slot_size(data.len().next_power_of_two().max(DEFAULT_ARENA_SLOT));
            let mut slot = self.output.acquire(data.len(), "zenohquerier")?;
            slot.data_mut()[..data.len()].copy_from_slice(&data);

            buffers.push(Buffer::new(
                MemoryHandle::with_len(slot, data.len()),
                metadata,
            ));
            self.replies_received += 1;
        }

        Ok(buffers)
    }
}

/// Statistics for Zenoh elements.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct ZenohStats {
    /// Total bytes transferred.
    pub bytes_transferred: u64,
    /// Total samples transferred.
    pub samples: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #226: a payload that arrived in several transport fragments must land
    /// in the arena slot intact, without being flattened into a `Vec` first.
    #[test]
    fn a_non_contiguous_payload_is_copied_once_and_in_order() {
        use zenoh::bytes::ZBytes;

        let mut writer = ZBytes::writer();
        writer.append(ZBytes::from(vec![1u8, 2, 3]));
        writer.append(ZBytes::from(vec![4u8, 5]));
        writer.append(ZBytes::from(vec![6u8]));
        let payload: ZBytes = writer.finish();

        assert!(
            payload.slices().count() > 1,
            "the fixture must actually be non-contiguous"
        );
        assert_eq!(payload.len(), 6);

        let mut dst = vec![0u8; 8];
        copy_zbytes_into(&payload, &mut dst);
        assert_eq!(&dst[..6], &[1, 2, 3, 4, 5, 6]);
        assert_eq!(&dst[6..], &[0, 0], "nothing past the payload is touched");
    }

    /// The publish path hands zenoh the arena's own bytes.
    #[test]
    fn an_arena_payload_exposes_the_buffer_without_copying() {
        let arena = crate::memory::SharedArena::new(64, 4).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..4].copy_from_slice(b"data");
        let buffer = Buffer::new(MemoryHandle::with_len(slot, 4), Metadata::new());

        let payload = from_arena(&buffer);
        assert_eq!(payload.to_bytes().as_ref(), b"data");
        // The clone pins the slot for as long as zenoh holds the payload,
        // which is what makes handing over the pointer sound.
        assert_eq!(buffer.as_bytes(), b"data");
    }

    #[test]
    fn test_zenoh_priority_conversion() {
        let p: zenoh::qos::Priority = ZenohPriority::RealTime.into();
        assert_eq!(p, zenoh::qos::Priority::RealTime);

        let p: zenoh::qos::Priority = ZenohPriority::Data.into();
        assert_eq!(p, zenoh::qos::Priority::Data);
    }

    #[test]
    fn test_zenoh_stats_default() {
        let stats = ZenohStats::default();
        assert_eq!(stats.bytes_transferred, 0);
        assert_eq!(stats.samples, 0);
    }

    #[test]
    fn test_zenoh_congestion_control_default() {
        let cc = ZenohCongestionControl::default();
        assert_eq!(cc, ZenohCongestionControl::Block);
    }

    // ---------------------------------------------------------------- #245

    /// Write `body` to a `.json5` temp file — `Config::from_file` dispatches on
    /// the extension and rejects anything else outright.
    fn config_file(body: &str) -> tempfile::NamedTempFile {
        use std::io::Write;
        let mut f = tempfile::Builder::new()
            .suffix(".json5")
            .tempfile()
            .expect("temp file");
        f.write_all(body.as_bytes()).expect("write config");
        f.flush().expect("flush config");
        f
    }

    fn load(body: &str) -> zenoh::Config {
        let f = config_file(body);
        config_from_file(f.path().to_str().unwrap()).expect("load config")
    }

    /// The load-bearing test: everything else here reads zenoh's config through
    /// `get_json`, so pin the exact strings it answers with. A zenoh bump that
    /// changes the serialisation fails here rather than silently downgrading
    /// `timestamping_enabled` to its fallback.
    #[test]
    fn zenoh_reports_its_config_the_way_we_read_it() {
        let default = zenoh::Config::default();
        assert_eq!(default.get_json(TIMESTAMPING_KEY).unwrap(), "null");
        assert_eq!(default.get_json("mode").unwrap(), "null");

        let ours = session_config().unwrap();
        assert_eq!(ours.get_json(TIMESTAMPING_KEY).unwrap(), "true");

        let f = config_file(r#"{ timestamping: { enabled: false } }"#);
        let off = zenoh::Config::from_file(f.path()).unwrap();
        assert_eq!(off.get_json(TIMESTAMPING_KEY).unwrap(), "false");

        let f = config_file(
            r#"{ mode: "client", timestamping: { enabled: { router: true, peer: false, client: false } } }"#,
        );
        let per_mode = zenoh::Config::from_file(f.path()).unwrap();
        assert_eq!(
            per_mode.get_json(TIMESTAMPING_KEY).unwrap(),
            r#"{"router":true,"peer":false,"client":false}"#
        );
        assert_eq!(per_mode.get_json("mode").unwrap(), r#""client""#);
    }

    #[test]
    fn the_shipped_default_config_turns_timestamping_on() {
        assert!(timestamping_enabled(&session_config().unwrap()));
    }

    /// The premise of #245: zenoh enables timestamping for routers only, and
    /// parallax opens as a peer.
    #[test]
    fn zenoh_s_own_default_leaves_a_peer_unstamped() {
        let default = zenoh::Config::default();
        assert_eq!(config_mode(&default), "peer");
        assert!(!timestamping_enabled(&default));
    }

    #[test]
    fn a_router_config_is_already_stamped_without_our_help() {
        let f = config_file(r#"{ mode: "router" }"#);
        let config = zenoh::Config::from_file(f.path()).unwrap();
        assert_eq!(config_mode(&config), "router");
        assert!(timestamping_enabled(&config));
    }

    #[test]
    fn a_per_mode_map_is_read_for_this_session_s_own_mode() {
        let map = r#"timestamping: { enabled: { router: true, peer: false, client: false } }"#;

        let f = config_file(&format!("{{ {map} }}"));
        let as_peer = zenoh::Config::from_file(f.path()).unwrap();
        assert!(!timestamping_enabled(&as_peer), "peer entry is false");

        let f = config_file(&format!(r#"{{ mode: "router", {map} }}"#));
        let as_router = zenoh::Config::from_file(f.path()).unwrap();
        assert!(timestamping_enabled(&as_router), "router entry is true");
    }

    /// A map that omits this mode falls back to zenoh's default for it — not to
    /// the map's other entries.
    #[test]
    fn a_per_mode_map_that_omits_this_mode_falls_back_to_zenoh_s_default() {
        let f = config_file(r#"{ timestamping: { enabled: { router: true } } }"#);
        let config = zenoh::Config::from_file(f.path()).unwrap();
        assert_eq!(config_mode(&config), "peer");
        assert!(!timestamping_enabled(&config));
    }

    #[test]
    fn an_operator_file_that_turns_timestamping_off_is_left_alone() {
        let config = load(r#"{ timestamping: { enabled: false } }"#);
        assert!(!timestamping_enabled(&config));
        assert_eq!(
            config.get_json(TIMESTAMPING_KEY).unwrap(),
            "false",
            "the operator's value must survive verbatim"
        );
    }

    /// A file that says nothing about timestamping has expressed no opinion, so
    /// filling it in is not overruling the operator.
    #[test]
    fn an_operator_file_that_says_nothing_gets_timestamping_filled_in() {
        let config = load(r#"{ scouting: { multicast: { enabled: false } } }"#);
        assert!(timestamping_enabled(&config));
        assert_eq!(config.get_json(TIMESTAMPING_KEY).unwrap(), "true");
    }

    #[test]
    fn the_timestamping_warning_is_raised_exactly_once() {
        let f = config_file(r#"{ timestamping: { enabled: false } }"#);
        let config = zenoh::Config::from_file(f.path()).unwrap();
        let warned = AtomicBool::new(false);

        assert!(warn_if_timestamping_off(&config, "test", &warned));
        assert!(!warn_if_timestamping_off(&config, "test", &warned));
    }

    #[test]
    fn a_stamped_config_never_warns() {
        let warned = AtomicBool::new(false);
        assert!(!warn_if_timestamping_off(
            &session_config().unwrap(),
            "test",
            &warned
        ));
        assert!(
            !warned.load(Ordering::Relaxed),
            "the flag must stay unspent"
        );
    }
}
