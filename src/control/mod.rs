//! Runtime control: change a running pipeline without tearing it down.
//!
//! # The one invariant
//!
//! [`Executor::start`](crate::pipeline::Executor::start) **moves** every element
//! into its executor task, so
//! [`Pipeline::get_element_mut`](crate::pipeline::Pipeline::get_element_mut)
//! returns `None` for anything that is running. The *only* way to reach a live
//! element is through a control handle:
//!
//! > **Clone the handle from the element _before_ `executor.start()`.**
//!
//! Every handle here is an `Arc<Atomic…>` — lock-free, allocation-free, safe to
//! call from any thread or async task, and free on the hot path when nothing
//! has changed.
//!
//! # The handles
//!
//! Every controllable element implements [`Controllable`], so the accessor is
//! always called `control()`:
//!
//! | Handle | From | Changes |
//! |--------|------|---------|
//! | [`EncoderControl`] | `H264Encoder`, `EncoderElement` | bitrate, GOP, QP, rate-control mode, frame skipping, keyframe requests |
//! | [`EncoderStatsHandle`] | `H264Encoder`, `EncoderElement` | *read-only*: frames, bytes and rate-control drops, each as a counter **and** a rate, plus an encode-latency distribution |
//! | [`KeyframeHandle`] | `…::keyframe_handle()` | force the next frame to be an IDR |
//! | [`LoopControl`] | `Mp4DemuxSource`, `MkvDemux` | gapless loop at end of file, on / off |
//! | [`ScaleControl`] | `VideoScale` | target resolution (`set_max_height`, `passthrough`) |
//! | [`ThrottleControl`] | `Throttle` | framerate (drop-based; also auto-degrades on `Event::Qos` underflow, #184 — recovery stays app-driven through this handle) |
//! | `JpegQualityControl` | `JpegEncoder` | JPEG quality 1..=100 |
//! | [`ValveControl`] | `Valve` | open / close |
//! | [`Queue2RangesHandle`] | `Queue2` (download mode) | *read-only*: downloaded byte ranges, total, write position |
//! | [`CaptureStatsHandle`] | `V4l2Src`, `LibCameraSrc` | *read-only*: frames dropped, by cause (backpressure, full arena, unfinished or overrun by the driver) |
//! | [`GainControl`] | `Gain` | audio volume (`set_factor`, `set_db`) |
//! | [`FlowStateHandle`] | `Pipeline::monitor_link` | backpressure signalling to live sources |
//! | `ZenohSinkHandle` `[zenoh]` | `ZenohSink::control()` | viewer presence and edges, keyframe requests, publish counters and rates |
//! | `ZenohSrcHandle` `[zenoh]` | `ZenohSrc::control()` | *read-only*: receive counters and rates, three distinct drop counters, `publisher_losses` |
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::control::{Controllable, EncoderControl};
//!
//! let encoder = H264Encoder::new(config)?;
//! let control = encoder.control();      // BEFORE start()
//! let stats = encoder.stats();          //  ""
//! pipeline.add_transform("enc", encoder);
//!
//! let handle = executor.start(&mut pipeline)?;
//! // ... later, when a new viewer subscribes:
//! control.request_keyframe();           // next encoded frame is an IDR
//! // ... or when the link gets congested:
//! control.set_bitrate(400_000);         // 400 kbps, applied seamlessly
//! println!("{:.0} kbps", stats.bits_per_second() / 1000.0);
//! ```
//!
//! # Counters and rates
//!
//! Handles report both, because they answer different questions: a counter is
//! monotonic and is what you difference over an arbitrary interval or hand to an
//! exporter, while a rate is what a human reads. Rates are an EWMA over
//! [`RATE_WINDOW`] with a [`RATE_TIME_CONSTANT`] time constant — a stated
//! constant rather than a caller's choice, so "encoded fps" means the same thing
//! in every consumer — and they decay toward zero when writes stop.
//!
//! `docs/elements.md` § "Runtime control (bandwidth knobs)" has the full table
//! of which figure is which.

mod meter;

pub use meter::{EncodeLatency, LatencyHistogram, RATE_TIME_CONSTANT, RATE_WINDOW, RateMeter};

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

/// An element that exposes a runtime control handle.
///
/// The handle must be cloned *before* `executor.start()` — see the
/// [module docs](self).
pub trait Controllable {
    /// The handle type this element hands out.
    type Control;

    /// Clone this element's control handle.
    fn control(&self) -> Self::Control;
}

/// Buffer-metadata key requesting a keyframe from a downstream encoder.
///
/// Elements that inject buffers (e.g. via
/// [`AppSrcHandle`](crate::elements::app::AppSrcHandle)) can set this key to
/// `true` on a buffer's metadata; encoder elements honor it by forcing the
/// frame carrying it (or the next one) to be encoded as a keyframe.
pub const KEYFRAME_REQUEST: &str = "video/keyframe_request";

/// Cloneable handle to request a keyframe (IDR) from a running encoder.
///
/// A request is *sticky*: it stays pending until the encoder processes its
/// next frame, then it is consumed. Multiple requests arriving before that
/// frame coalesce into a single keyframe — the correct semantics for
/// "N subscribers joined, give them a decodable picture".
///
/// The handle is lock-free and allocation-free, so it is safe to check from
/// real-time encoder paths and to call [`request`](Self::request) from any
/// thread or async task.
#[derive(Clone, Debug, Default)]
pub struct KeyframeHandle(Arc<AtomicBool>);

impl KeyframeHandle {
    /// Create a new handle with no pending request.
    pub fn new() -> Self {
        Self::default()
    }

    /// Request that the next encoded frame be a keyframe.
    pub fn request(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// Whether a request is pending (not yet consumed by the encoder).
    pub fn is_pending(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    /// Consume a pending request, returning whether one was pending.
    ///
    /// Called by encoder elements at the top of their processing path.
    /// Custom encoder elements outside this crate may use it the same way.
    pub fn take(&self) -> bool {
        self.0.swap(false, Ordering::AcqRel)
    }
}

/// Cloneable switch for a file demuxer's gapless loop.
///
/// `Mp4DemuxSource` and `MkvDemux` read it at the end of the file: on, they
/// rewind and keep producing (see their `with_loop`); off, they end the stream.
/// It is read *only* there, so the two edges behave differently:
///
/// - switching it **off** mid-lap lets the current lap play out, then ends;
/// - switching it **on** after the demuxer has already returned end-of-stream
///   does nothing — that run is over, and the application decides what comes
///   next (a player replays the file).
///
/// `with_loop(bool)` sets the initial value; the handle is how a running
/// pipeline changes it — a repeat button, rather than a command-line flag.
#[derive(Clone, Debug, Default)]
pub struct LoopControl(Arc<AtomicBool>);

impl LoopControl {
    /// A switch starting in the given position.
    pub fn new(enabled: bool) -> Self {
        Self(Arc::new(AtomicBool::new(enabled)))
    }

    /// Turn the loop on or off.
    pub fn set_enabled(&self, enabled: bool) {
        self.0.store(enabled, Ordering::Release);
    }

    /// Whether the demuxer will rewind when it next reaches the end.
    pub fn is_enabled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// Sentinel for "this parameter has never been set" in [`EncoderControl`].
///
/// A bitrate of 0 is *meaningful* (it selects quality mode in
/// `H264Encoder`), so 0 cannot double as "unset".
const UNSET_U32: u32 = u32::MAX;
/// Sentinel for "this parameter has never been set" (QP is 0-51, so 255 is free).
const UNSET_U8: u8 = u8::MAX;

/// How an encoder trades bits against quality.
///
/// This is the knob that decides how seriously a bitrate target is taken. It
/// lives here, not in the codec module, because it is a *live* parameter: it can
/// be changed on a running encoder through [`EncoderControl::set_rate_control`].
///
/// The default is [`Bitrate`](Self::Bitrate) — for a crate whose headline
/// feature is live bandwidth control, "the bitrate is a hint" is the wrong
/// default. (OpenH264's own default is quality-first; this crate deliberately
/// diverges.)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum RateControlMode {
    /// Bitrate first: hold the target, spending quality to do it. What you want
    /// when the link, not the picture, is the constraint.
    #[default]
    Bitrate = 0,
    /// Quality first: the bitrate target is a hint, not a budget.
    Quality = 1,
    /// Ignore the bitrate target; adjust quality from buffer status alone.
    BufferBased = 2,
    /// Rate control driven by frame timestamps.
    Timestamp = 3,
    /// No rate control at all: quality is governed purely by the QP band.
    Off = 4,
}

impl RateControlMode {
    /// The `u8` this mode is stored as inside [`EncoderControl`].
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Recover a mode from its `u8`, or `None` if it is not one.
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Bitrate),
            1 => Some(Self::Quality),
            2 => Some(Self::BufferBased),
            3 => Some(Self::Timestamp),
            4 => Some(Self::Off),
            _ => None,
        }
    }
}

/// Encoder parameters pending application, as reported by
/// [`EncoderControl::poll`].
///
/// `None` means "not set through this handle — keep whatever the encoder was
/// constructed with".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncoderParams {
    /// Target bitrate in bits per second (0 selects quality mode, where
    /// supported).
    pub bitrate_bps: Option<u32>,
    /// Keyframe (IDR) interval in frames; 0 lets the encoder decide.
    pub keyframe_interval: Option<u32>,
    /// Target quantization parameter (0-51, lower = better quality).
    pub qp: Option<u8>,
    /// How strictly the bitrate target is honoured.
    pub rate_control: Option<RateControlMode>,
    /// Whether rate control may drop frames to hold the bitrate target.
    pub skip_frames: Option<bool>,
}

impl EncoderParams {
    /// Whether any parameter is set.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// Cloneable handle for reconfiguring a **running** encoder.
///
/// Bandwidth is governed by the parameters behind this handle: bitrate is the
/// dominant knob, keyframe interval matters on low-motion scenes (an IDR costs
/// several times a delta frame), and QP trades quality for bytes at a fixed
/// resolution. Resolution — the other big lever — is not here: it travels
/// in-band as buffer format metadata, so it is the *scaler* you retarget (see
/// [`VideoScale`](crate::elements::transform::VideoScale)), not the encoder.
///
/// Like [`KeyframeHandle`], this must be cloned from the element **before**
/// `executor.start()` — elements are moved into their executor tasks at start
/// and cannot be reached through the graph afterwards.
///
/// Changes are *latched*, not queued: setting the bitrate three times before
/// the encoder next runs applies only the last value. Encoders observe changes
/// through [`poll`](Self::poll), which costs a single relaxed load per frame
/// when nothing has changed.
///
/// # Example
///
/// ```rust,ignore
/// let encoder = H264Encoder::new(H264EncoderConfig::new())?;
/// let control = encoder.control();          // BEFORE start
/// pipeline.add_transform("enc", encoder);
/// let handle = executor.start(&mut pipeline)?;
///
/// control.set_bitrate(800_000);        // 800 kbps
/// control.set_keyframe_interval(60);   // IDR every 2s at 30fps
/// ```
#[derive(Clone, Debug)]
pub struct EncoderControl(Arc<EncoderControlInner>);

impl Default for EncoderControl {
    /// Equivalent to [`EncoderControl::new`].
    ///
    /// Deliberately not derived: a derived `Default` would zero the atomics,
    /// and 0 is a *meaningful* bitrate (quality mode), not "unset".
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug)]
struct EncoderControlInner {
    /// Keyframe requests share the existing handle type, so
    /// [`EncoderControl::keyframe_handle`] and a directly-cloned
    /// [`KeyframeHandle`] address the same flag.
    keyframe: KeyframeHandle,
    bitrate_bps: AtomicU32,
    keyframe_interval: AtomicU32,
    qp: AtomicU8,
    /// A [`RateControlMode`] as `u8`, or [`UNSET_U8`].
    rate_control: AtomicU8,
    /// Tri-state: 0 = no, 1 = yes, [`UNSET_U8`] = never set.
    skip_frames: AtomicU8,
    /// Bumped by every setter. Encoders compare it against the generation they
    /// last applied, so an unchanged handle costs one relaxed load per frame.
    generation: AtomicU64,
}

impl EncoderControl {
    /// Create a new handle with no pending changes.
    pub fn new() -> Self {
        Self(Arc::new(EncoderControlInner {
            keyframe: KeyframeHandle::new(),
            bitrate_bps: AtomicU32::new(UNSET_U32),
            keyframe_interval: AtomicU32::new(UNSET_U32),
            qp: AtomicU8::new(UNSET_U8),
            rate_control: AtomicU8::new(UNSET_U8),
            skip_frames: AtomicU8::new(UNSET_U8),
            generation: AtomicU64::new(0),
        }))
    }

    /// Request that the next encoded frame be a keyframe (IDR).
    ///
    /// Identical to [`KeyframeHandle::request`] — the two handles share state.
    pub fn request_keyframe(&self) {
        self.0.keyframe.request();
    }

    /// The keyframe handle backing this control.
    pub fn keyframe_handle(&self) -> KeyframeHandle {
        self.0.keyframe.clone()
    }

    /// Set the target bitrate in bits per second.
    ///
    /// `0` means "no bitrate target" — encoders that support it fall back to
    /// quality-driven rate control.
    pub fn set_bitrate(&self, bps: u32) {
        self.0.bitrate_bps.store(bps, Ordering::Release);
        self.bump();
    }

    /// Set the keyframe (IDR) interval in frames. `0` lets the encoder decide.
    ///
    /// Longer intervals cost less bandwidth but make late joiners wait longer
    /// for a decodable frame.
    pub fn set_keyframe_interval(&self, frames: u32) {
        self.0.keyframe_interval.store(frames, Ordering::Release);
        self.bump();
    }

    /// Set the target quantization parameter (clamped to 0-51).
    pub fn set_qp(&self, qp: u8) {
        self.0.qp.store(qp.min(51), Ordering::Release);
        self.bump();
    }

    /// Set how strictly the bitrate target is honoured (see [`RateControlMode`]).
    pub fn set_rate_control(&self, mode: RateControlMode) {
        self.0.rate_control.store(mode.as_u8(), Ordering::Release);
        self.bump();
    }

    /// Allow or forbid rate control dropping frames to hold the bitrate target.
    ///
    /// With skipping on, a tight target makes the encoder emit *nothing* for
    /// some input frames, so a pipeline expecting one packet per frame quietly
    /// gets fewer. Off (the default) it spends quality instead.
    pub fn set_skip_frames(&self, skip: bool) {
        self.0.skip_frames.store(u8::from(skip), Ordering::Release);
        self.bump();
    }

    /// The generation counter, incremented by every setter.
    pub fn generation(&self) -> u64 {
        self.0.generation.load(Ordering::Acquire)
    }

    /// Return the pending parameters iff something changed since `last`.
    ///
    /// `last` is updated in place, so a second call with the same handle
    /// returns `None` until the next setter runs. Encoder elements call this at
    /// the top of their processing path:
    ///
    /// ```rust,ignore
    /// if let Some(params) = self.control.poll(&mut self.applied_generation) {
    ///     self.reconfigure(params)?;
    /// }
    /// ```
    pub fn poll(&self, last: &mut u64) -> Option<EncoderParams> {
        let generation = self.0.generation.load(Ordering::Acquire);
        if generation == *last {
            return None;
        }
        *last = generation;

        let params = EncoderParams {
            bitrate_bps: unset_u32(self.0.bitrate_bps.load(Ordering::Acquire)),
            keyframe_interval: unset_u32(self.0.keyframe_interval.load(Ordering::Acquire)),
            qp: unset_u8(self.0.qp.load(Ordering::Acquire)),
            rate_control: unset_u8(self.0.rate_control.load(Ordering::Acquire))
                .and_then(RateControlMode::from_u8),
            skip_frames: unset_u8(self.0.skip_frames.load(Ordering::Acquire)).map(|v| v != 0),
        };

        // A generation bump with nothing set cannot happen through the public
        // setters, but a caller-built handle could see it; report nothing
        // rather than an empty reconfigure.
        (!params.is_empty()).then_some(params)
    }

    /// Consume a pending keyframe request, returning whether one was pending.
    pub fn take_keyframe(&self) -> bool {
        self.0.keyframe.take()
    }

    fn bump(&self) {
        self.0.generation.fetch_add(1, Ordering::AcqRel);
    }
}

fn unset_u32(value: u32) -> Option<u32> {
    (value != UNSET_U32).then_some(value)
}

fn unset_u8(value: u8) -> Option<u8> {
    (value != UNSET_U8).then_some(value)
}

// ============================================================================
// Encoder statistics
// ============================================================================

/// Read-only handle to a running encoder's counters.
///
/// The numbers a streaming sender needs — how many frames went in, how many
/// bytes came out, how many frames the rate controller swallowed, and how long
/// the last encode took — are computed inside the element, which
/// `executor.start()` then moves out of reach. Clone this handle *before*
/// start, exactly like [`EncoderControl`].
///
/// Zenoh and other TCP/QUIC transports hide packet loss behind retransmission,
/// so there is no congestion signal to close a rate-control loop on. These
/// sender-side counters are the only bandwidth feedback that exists.
#[derive(Clone, Debug, Default)]
pub struct EncoderStatsHandle(Arc<EncoderStatsInner>);

#[derive(Debug, Default)]
struct EncoderStatsInner {
    frames_encoded: RateMeter,
    bytes_encoded: RateMeter,
    frames_dropped_by_rc: RateMeter,
    last_encode_ns: AtomicU64,
    encode_latency: LatencyHistogram,
}

impl EncoderStatsHandle {
    /// Create a new handle with all counters at zero.
    pub fn new() -> Self {
        Self::default()
    }

    /// Frames the encoder emitted a bitstream for.
    pub fn frames_encoded(&self) -> u64 {
        self.0.frames_encoded.total()
    }

    /// Total bytes of encoded bitstream produced.
    pub fn bytes_encoded(&self) -> u64 {
        self.0.bytes_encoded.total()
    }

    /// Input frames the encoder swallowed without emitting anything.
    ///
    /// Rate control is allowed to spend *frames* rather than *quality* to hold
    /// a bitrate target (see `H264EncoderConfig::skip_frames`). When it does,
    /// the input frame simply produces no output — which any downstream
    /// fps/kbps accounting has to know about.
    pub fn frames_dropped_by_rc(&self) -> u64 {
        self.0.frames_dropped_by_rc.total()
    }

    /// Wall-clock duration of the most recent encode call, in nanoseconds.
    ///
    /// The cheapest "is it alive" read there is. For the shape of the tail —
    /// which is what actually causes a missed frame budget — use
    /// [`encode_latency`](Self::encode_latency).
    pub fn last_encode_ns(&self) -> u64 {
        self.0.last_encode_ns.load(Ordering::Relaxed)
    }

    /// Frames encoded per second, smoothed over [`RATE_WINDOW`].
    ///
    /// Frames the encoder produced a bitstream *for* — input frames minus
    /// anything rate control swallowed, which
    /// [`rc_drops_per_second`](Self::rc_drops_per_second) counts separately.
    pub fn frames_encoded_per_second(&self) -> f64 {
        self.0.frames_encoded.per_second()
    }

    /// Output bitrate in bits per second, smoothed over [`RATE_WINDOW`].
    ///
    /// Bits rather than kilobits so it is directly comparable to
    /// [`EncoderControl::set_bitrate`], with no unit conversion and no
    /// kilo-is-1000-or-1024 question.
    pub fn bits_per_second(&self) -> f64 {
        self.0.bytes_encoded.per_second() * 8.0
    }

    /// Frames per second swallowed by rate control, smoothed over
    /// [`RATE_WINDOW`].
    pub fn rc_drops_per_second(&self) -> f64 {
        self.0.frames_dropped_by_rc.per_second()
    }

    /// The distribution of encode durations, all-time.
    ///
    /// A rate answers "how fast right now"; this answers "what does the tail
    /// look like", and a tail needs history — so unlike the rates it is not
    /// windowed. Percentiles are quantised **up**, never down.
    pub fn encode_latency(&self) -> EncodeLatency {
        self.0.encode_latency.snapshot()
    }

    /// A consistent-enough snapshot of every counter and rate.
    pub fn snapshot(&self) -> EncoderStats {
        self.snapshot_at(Instant::now())
    }

    /// [`snapshot`](Self::snapshot) as of a given instant.
    pub fn snapshot_at(&self, at: Instant) -> EncoderStats {
        EncoderStats {
            frames_encoded: self.frames_encoded(),
            bytes_encoded: self.bytes_encoded(),
            frames_dropped_by_rc: self.frames_dropped_by_rc(),
            last_encode_ns: self.last_encode_ns(),
            frames_encoded_per_second: self.0.frames_encoded.per_second_at(at),
            bits_per_second: self.0.bytes_encoded.per_second_at(at) * 8.0,
            rc_drops_per_second: self.0.frames_dropped_by_rc.per_second_at(at),
            encode_latency: self.encode_latency(),
        }
    }

    /// Record an encoded frame. Called by encoder elements.
    pub fn record_frame(&self, bytes: usize, encode_ns: u64) {
        self.record_frame_at(bytes, encode_ns, Instant::now());
    }

    /// Record an encoded frame that finished at a given instant.
    ///
    /// Encoders already read the clock to measure `encode_ns`; pass that same
    /// `Instant` here rather than taking a second reading, which would double
    /// the hot path's clock cost for nothing.
    pub fn record_frame_at(&self, bytes: usize, encode_ns: u64, at: Instant) {
        self.0.frames_encoded.add_at(1, at);
        self.0.bytes_encoded.add_at(bytes as u64, at);
        self.0.last_encode_ns.store(encode_ns, Ordering::Relaxed);
        self.0.encode_latency.record(encode_ns);
    }

    /// Record an input frame that rate control produced no output for.
    pub fn record_rc_drop(&self, encode_ns: u64) {
        self.record_rc_drop_at(encode_ns, Instant::now());
    }

    /// [`record_rc_drop`](Self::record_rc_drop) at a given instant.
    pub fn record_rc_drop_at(&self, encode_ns: u64, at: Instant) {
        self.0.frames_dropped_by_rc.add_at(1, at);
        self.0.last_encode_ns.store(encode_ns, Ordering::Relaxed);
        self.0.encode_latency.record(encode_ns);
    }
}

/// A point-in-time copy of [`EncoderStatsHandle`]'s counters and rates.
///
/// Counters are monotonic and exact; rates are smoothed over
/// [`RATE_WINDOW`]. Both, because they answer different questions: a counter is
/// what you difference over an arbitrary interval and hand to an exporter, a
/// rate is what a human reads.
///
/// Not `Eq`: the rates are `f64`, and asking whether two snapshots taken at
/// different instants are *equal* was never a meaningful question anyway.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct EncoderStats {
    /// Frames the encoder emitted a bitstream for.
    pub frames_encoded: u64,
    /// Total bytes of encoded bitstream produced.
    pub bytes_encoded: u64,
    /// Input frames swallowed by rate control.
    pub frames_dropped_by_rc: u64,
    /// Duration of the most recent encode, in nanoseconds.
    pub last_encode_ns: u64,
    /// Frames encoded per second, smoothed.
    pub frames_encoded_per_second: f64,
    /// Output bitrate in bits per second, smoothed — the same units as
    /// [`EncoderControl::set_bitrate`].
    pub bits_per_second: f64,
    /// Frames per second swallowed by rate control, smoothed.
    pub rc_drops_per_second: f64,
    /// The all-time distribution of encode durations.
    pub encode_latency: EncodeLatency,
}

// ============================================================================
// Capture statistics
// ============================================================================

/// Read-only handle to a live capture source's drop counters (#712).
///
/// A camera does not wait for its consumer: a frame the source cannot pass
/// on is dropped, and each drop is counted by its cause, because each cause
/// has a different remedy. `V4l2Src` and `LibCameraSrc` hand it out through
/// [`Controllable::control`]. Their counts change while the pipeline runs,
/// after `executor.start()` has moved the element out of reach, so clone the
/// handle *before* start, like every handle here. `LibCameraSrc` starts its
/// camera when it is constructed, and counts from then: the frames captured
/// before start, or while the pipeline is paused, that nobody reads are
/// dropped as backpressure. Clones share the counters, and a handle
/// outlives the element.
///
/// Counters only, no rates: a drop is the exception, and a count you can
/// difference over any interval says more than a smoothed rate of it.
#[derive(Clone, Debug, Default)]
pub struct CaptureStatsHandle(Arc<CaptureStatsInner>);

#[derive(Debug, Default)]
struct CaptureStatsInner {
    backpressure: AtomicU64,
    arena_full: AtomicU64,
    incomplete: AtomicU64,
}

impl CaptureStatsHandle {
    /// Create a new handle with all counters at zero.
    pub fn new() -> Self {
        Self::default()
    }

    /// Every frame the source dropped, whatever the cause: the sum of the
    /// three counters below.
    pub fn frames_dropped(&self) -> u64 {
        self.frames_dropped_backpressure()
            + self.frames_dropped_arena_full()
            + self.frames_dropped_incomplete()
    }

    /// Frames dropped because the consumer is behind: under a
    /// [`FlowStateHandle`] that says Busy, and, for `LibCameraSrc`, on its
    /// capture thread when the frames already captured fill the queue to
    /// the element (#713) — which they also do when nothing reads the
    /// source at all, before start or while paused.
    pub fn frames_dropped_backpressure(&self) -> u64 {
        self.0.backpressure.load(Ordering::Relaxed)
    }

    /// Frames dropped because the source's own arena had no free slot.
    ///
    /// That arena holds a frame when the source was added without memory to
    /// write into, and it is sized by the executor's output budget. A count
    /// here says the budget is too small for what downstream holds, not that
    /// the consumer is slow.
    pub fn frames_dropped_arena_full(&self) -> u64 {
        self.0.arena_full.load(Ordering::Relaxed)
    }

    /// Frames dropped because the driver did not finish them: flagged as an
    /// error, or filled short of their picture (`V4l2Src`, #580), or said
    /// to be longer than the buffer they are in (`V4l2Src`, #727).
    pub fn frames_dropped_incomplete(&self) -> u64 {
        self.0.incomplete.load(Ordering::Relaxed)
    }

    /// Count a frame dropped under backpressure, and return the new count.
    /// Called by capture sources.
    pub fn record_backpressure(&self) -> u64 {
        self.0.backpressure.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Count a frame dropped for a full arena, and return the new count.
    /// Called by capture sources.
    pub fn record_arena_full(&self) -> u64 {
        self.0.arena_full.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Count a frame the driver did not finish, or overran its buffer with,
    /// and return the new count. Called by capture sources.
    pub fn record_incomplete(&self) -> u64 {
        self.0.incomplete.fetch_add(1, Ordering::Relaxed) + 1
    }
}

// ============================================================================
// Re-exports: one place to find every runtime handle
// ============================================================================

pub use crate::elements::flow::{Queue2RangesHandle, ValveControl};
pub use crate::elements::timing::ThrottleControl;
pub use crate::elements::transform::{GainControl, ScaleControl};
pub use crate::pipeline::flow::FlowStateHandle;

#[cfg(feature = "image-jpeg")]
pub use crate::elements::codec::JpegQualityControl;

#[cfg(feature = "zenoh")]
pub use crate::elements::network::{ZenohDemandEvent, ZenohSinkHandle, ZenohSrcHandle};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_is_sticky_and_consumed_by_take() {
        let handle = KeyframeHandle::new();
        assert!(!handle.is_pending());
        assert!(!handle.take());

        handle.request();
        assert!(handle.is_pending());
        assert!(handle.take(), "take must observe the request");
        assert!(!handle.is_pending(), "take must consume the request");
        assert!(!handle.take());
    }

    #[test]
    fn multiple_requests_coalesce() {
        let handle = KeyframeHandle::new();
        handle.request();
        handle.request();
        handle.request();
        assert!(handle.take());
        assert!(!handle.take(), "requests coalesce into one keyframe");
    }

    #[test]
    fn clones_share_state() {
        let a = KeyframeHandle::new();
        let b = a.clone();
        b.request();
        assert!(a.take());
        assert!(!b.is_pending());
    }

    #[test]
    fn poll_reports_a_change_exactly_once() {
        let control = EncoderControl::new();
        let mut applied = 0;

        assert_eq!(control.poll(&mut applied), None, "nothing set yet");

        control.set_bitrate(800_000);
        assert_eq!(
            control.poll(&mut applied),
            Some(EncoderParams {
                bitrate_bps: Some(800_000),
                ..Default::default()
            })
        );
        assert_eq!(
            control.poll(&mut applied),
            None,
            "an applied change is not reported again"
        );
    }

    #[test]
    fn unset_parameters_stay_none() {
        let control = EncoderControl::new();
        let mut applied = 0;
        control.set_qp(30);

        let params = control.poll(&mut applied).expect("qp change");
        assert_eq!(params.qp, Some(30));
        assert_eq!(
            params.bitrate_bps, None,
            "an untouched knob must not be reported as a change"
        );
        assert_eq!(params.keyframe_interval, None);
    }

    #[test]
    fn zero_bitrate_is_a_value_not_absence() {
        // 0 selects quality mode; it must survive as Some(0), not read as unset.
        let control = EncoderControl::new();
        let mut applied = 0;
        control.set_bitrate(0);

        let params = control.poll(&mut applied).expect("bitrate change");
        assert_eq!(params.bitrate_bps, Some(0));
    }

    #[test]
    fn default_handle_has_no_pending_parameters() {
        // Guards the hand-written Default: a derived one would zero the atomics
        // and report bitrate 0 / interval 0 / qp 0 as pending changes.
        let control = EncoderControl::default();
        let mut applied = 0;
        assert_eq!(control.poll(&mut applied), None);
    }

    #[test]
    fn repeated_sets_latch_the_last_value() {
        let control = EncoderControl::new();
        let mut applied = 0;
        control.set_bitrate(4_000_000);
        control.set_bitrate(2_000_000);
        control.set_bitrate(400_000);

        let params = control.poll(&mut applied).expect("bitrate change");
        assert_eq!(
            params.bitrate_bps,
            Some(400_000),
            "changes latch; only the last value is applied"
        );
        assert_eq!(control.poll(&mut applied), None, "coalesced into one apply");
    }

    #[test]
    fn accumulated_parameters_are_reported_together() {
        let control = EncoderControl::new();
        let mut applied = 0;
        control.set_bitrate(1_000_000);
        control.set_keyframe_interval(60);
        control.set_qp(28);

        assert_eq!(
            control.poll(&mut applied),
            Some(EncoderParams {
                bitrate_bps: Some(1_000_000),
                keyframe_interval: Some(60),
                qp: Some(28),
                rate_control: None,
                skip_frames: None,
            })
        );
    }

    #[test]
    fn qp_is_clamped_to_the_h264_range() {
        let control = EncoderControl::new();
        let mut applied = 0;
        control.set_qp(200);
        assert_eq!(control.poll(&mut applied).unwrap().qp, Some(51));
    }

    #[test]
    fn keyframe_state_is_shared_with_the_keyframe_handle() {
        let control = EncoderControl::new();
        let keyframes = control.keyframe_handle();

        control.request_keyframe();
        assert!(keyframes.is_pending(), "handles address the same flag");
        assert!(control.take_keyframe());
        assert!(!keyframes.is_pending());

        keyframes.request();
        assert!(control.take_keyframe(), "and the reverse direction");
    }

    #[test]
    fn keyframe_requests_do_not_trigger_a_reconfigure() {
        let control = EncoderControl::new();
        let mut applied = 0;
        control.request_keyframe();
        assert_eq!(
            control.poll(&mut applied),
            None,
            "an IDR request is not an encoder reconfiguration"
        );
    }

    #[test]
    fn control_clones_share_state() {
        let a = EncoderControl::new();
        let b = a.clone();
        let mut applied = 0;

        b.set_bitrate(500_000);
        assert_eq!(a.poll(&mut applied).unwrap().bitrate_bps, Some(500_000));
    }

    /// A capture source's drop counters: each cause apart, their sum, and
    /// one set of counts behind every clone (#712).
    #[test]
    fn capture_stats_count_each_cause_and_share_them() {
        let stats = CaptureStatsHandle::new();
        let reader = stats.clone();

        assert_eq!(stats.record_backpressure(), 1);
        assert_eq!(stats.record_backpressure(), 2);
        assert_eq!(stats.record_arena_full(), 1);
        assert_eq!(stats.record_incomplete(), 1);

        assert_eq!(reader.frames_dropped_backpressure(), 2);
        assert_eq!(reader.frames_dropped_arena_full(), 1);
        assert_eq!(reader.frames_dropped_incomplete(), 1);
        assert_eq!(reader.frames_dropped(), 4);
    }
}
