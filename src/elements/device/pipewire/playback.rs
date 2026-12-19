//! `PipeWireSink`: audio playback through a PipeWire stream (#321).
//!
//! The sink used to be a stub with three defects: it connected with no format
//! at all, so PipeWire never learned the rate, channel count or sample format;
//! its process callback copied `min(buffer, quantum)` and dropped the rest of
//! every pipeline buffer, so any buffer larger than the graph quantum played as
//! gaps; and it took no part in negotiation, latency or rate changes.
//!
//! The stream is now described by **the audio itself**. Every decoder stamps
//! `MediaFormat::AudioRaw` on what it emits, and a PipeWire stream adapts any
//! interleaved format the graph does not run at (its adapter converts rate,
//! channels and sample format on the daemon side), so the sink connects on the
//! first buffer in that buffer's own format and reconnects if it changes.
//! [`PipeWireSink::with_format`] pins one instead — for a payload that declares
//! nothing, or to have negotiation insert converters in front of the sink.
//!
//! Audio is carried across quanta in a [`Fifo`]: the process callback takes
//! whole frames from it and pads an underrun with silence, so a pipeline buffer
//! of any size plays every sample exactly once. It is a ring allocated for the
//! stream, so a buffer costs one copy and no allocation. The FIFO holds at most
//! [`QUEUE_LATENCY`] of audio; `consume` waits for space, which is where the
//! pipeline's back-pressure comes from.
//!
//! # The clock (#330)
//!
//! The sink provides the pipeline's clock, as `AlsaSink` does: an
//! [`AudioClock`] reading what the device has *played*, at priority 150, so a
//! pipeline playing through PipeWire paces its video against the sound card
//! rather than the system clock the card drifts from. Each graph cycle the
//! process callback counts the frames it has handed the stream and subtracts
//! what PipeWire says still stands between the next one and the device
//! (`frames_ahead`: the resampler's frames, the buffers queued ahead, the
//! graph's delay less the time since it was measured), and publishes the
//! difference to the clock's [`PlayedPosition`].
//!
//! The count is of the stream's *content*: audio, and silence the sink queued
//! on purpose (a gap filled, a rate other than 1). The silence the callback
//! pads an underrun with is not counted, so an underrun stops the clock rather
//! than moving the audio later for good, and the picture waits with it.

use std::cell::{Cell, RefCell};
use std::io::Cursor;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use pipewire as pw;
use pw::spa;
use tokio::sync::{Notify, oneshot};

use crate::clock::{AudioClock, AudioClockProvider, ClockProvider, ClockTime, PlayedPosition};
use crate::element::{AsyncSink, ConsumeContext, ExecutionHints};
use crate::error::Result;
use crate::event::{Event, EventResult, SeekFlags, SegmentEvent, SegmentFormat};
use crate::format::{
    AudioFormat, AudioFormatCaps, CapsValue, ElementMediaCaps, FormatCaps, FormatMemoryCap,
    MediaFormat, MemoryCaps, SampleFormat,
};
use crate::pipeline::seek::LatencyRange;
use crate::pipeline::sync::{
    Anchor, Realign, clip_to_segment, frames_at_rate, frames_to_nanos, media_frames_at_rate,
    realign,
};
use crate::pipeline::{AnchorGate, EndReason};

use crate::elements::device::DeviceError;

/// How much audio the sink queues ahead of the device.
///
/// This is the latency a pipeline buffer adds on top of the graph's quantum,
/// and the depth back-pressure is measured against: `consume` waits while the
/// queue holds more.
const QUEUE_LATENCY: Duration = Duration::from_millis(100);

/// The quantum asked of the graph (`node.latency`), as a duration; rounded up
/// to a power-of-two frame count at the stream's rate.
const QUANTUM_TARGET: Duration = Duration::from_millis(20);

/// How long `consume` waits for space between checks for a dead stream.
const SPACE_POLL: Duration = Duration::from_millis(250);

/// How long the device may take nothing before the sink says so.
const STALL_WARNING: Duration = Duration::from_secs(5);

/// Connecting to the daemon, and connecting a stream.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// How long a format change waits for the old stream to play out.
const RECONFIGURE_DRAIN: Duration = Duration::from_secs(2);

/// The format assumed for latency before anything is known.
const DEFAULT_RATE: u32 = 48_000;

/// The rate the clock counts played frames at, whatever the stream's.
///
/// The clock outlives a stream: a format change replaces the stream, and the
/// played count carries on from where the old one stopped. One fixed unit is
/// what lets the two add up.
const CLOCK_RATE: u32 = 48_000;

/// The largest gap filled with silence before the timeline restarts instead,
/// by default — `AlsaSink`'s.
const MAX_GAP: Duration = Duration::from_secs(1);

// ============================================================================
// The FIFO between the pipeline and the device
// ============================================================================

/// Audio queued for the device, carried across quanta.
///
/// A byte stream of whole frames: `consume` only pushes whole frames, so
/// taking any whole number of frames leaves it aligned.
///
/// Held in a ring allocated for the stream and grown only by a burst larger
/// than any before it (#605): a buffer costs the one copy into the ring and
/// nothing from the heap, which is the allocation rule. It was a queue of
/// `Vec`s, one the size of each buffer.
#[derive(Debug, Default)]
struct Fifo {
    /// `queued` bytes from `head`, wrapping at the end.
    ring: Vec<u8>,
    /// Where the next byte handed to the device is.
    head: usize,
    /// Bytes queued and not yet handed over.
    queued: usize,
    /// Frames of the current stream handed to the device: the queued audio
    /// and silence, not the process callback's padding. The content timeline
    /// the clock counts along. Not touched by [`clear`](Self::clear) — what a
    /// flush drops was never handed.
    handed: u64,
    /// Clock frames ([`CLOCK_RATE`]) the streams before this one played.
    base: u64,
}

impl Fifo {
    /// Queue a copy of `data`.
    fn push(&mut self, data: &[u8]) {
        let (first, second) = self.tail(data.len());
        let split = first.len();
        first.copy_from_slice(&data[..split]);
        second.copy_from_slice(&data[split..]);
    }

    /// Queue `len` bytes of `silence`.
    fn push_silence(&mut self, silence: u8, len: usize) {
        let (first, second) = self.tail(len);
        first.fill(silence);
        second.fill(silence);
    }

    fn clear(&mut self) {
        self.head = 0;
        self.queued = 0;
    }

    /// Room for `len` bytes past the queue, counted as queued: the part up
    /// to the end of the ring, and the part that wraps to its start.
    fn tail(&mut self, len: usize) -> (&mut [u8], &mut [u8]) {
        if len == 0 {
            return (&mut [], &mut []);
        }
        self.reserve(self.queued + len);
        let start = (self.head + self.queued) % self.ring.len();
        self.queued += len;
        let first = len.min(self.ring.len() - start);
        let (wrapped, rest) = self.ring.split_at_mut(start);
        (&mut rest[..first], &mut wrapped[..len - first])
    }

    /// The queued bytes, in order: up to the end of the ring, then from its
    /// start.
    fn queued_spans(&self) -> (&[u8], &[u8]) {
        let first = self.queued.min(self.ring.len() - self.head);
        (
            &self.ring[self.head..self.head + first],
            &self.ring[..self.queued - first],
        )
    }

    /// Make the ring hold `bytes`. Grows by powers of two, so a stream whose
    /// bursts creep up reallocates a handful of times, not on each one.
    fn reserve(&mut self, bytes: usize) {
        if bytes <= self.ring.len() {
            return;
        }
        let mut ring = vec![0; bytes.next_power_of_two()];
        let (first, second) = self.queued_spans();
        ring[..first.len()].copy_from_slice(first);
        ring[first.len()..self.queued].copy_from_slice(second);
        self.ring = ring;
        self.head = 0;
    }

    /// Copy queued audio into `out`, front first; returns how many bytes.
    fn take_into(&mut self, out: &mut [u8]) -> usize {
        let n = self.queued.min(out.len());
        if n == 0 {
            return 0;
        }
        let (first, second) = self.queued_spans();
        let from_first = n.min(first.len());
        out[..from_first].copy_from_slice(&first[..from_first]);
        out[from_first..n].copy_from_slice(&second[..n - from_first]);
        self.head = (self.head + n) % self.ring.len();
        self.queued -= n;
        n
    }
}

/// What [`PipeWireSink::enqueue`] queues: audio, or frames of silence.
#[derive(Debug, Clone, Copy)]
enum Chunk<'a> {
    Audio(&'a [u8]),
    /// This many bytes of the format's silence.
    Silence(usize),
}

impl Chunk<'_> {
    fn len(self) -> usize {
        match self {
            Self::Audio(data) => data.len(),
            Self::Silence(len) => len,
        }
    }

    /// The `len` bytes from `offset`.
    fn piece(self, offset: usize, len: usize) -> Self {
        match self {
            Self::Audio(data) => Self::Audio(&data[offset..offset + len]),
            Self::Silence(_) => Self::Silence(len),
        }
    }
}

/// What one quantum put in the device buffer.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Fill {
    /// Bytes to report as the chunk size.
    size: usize,
    /// Of those, bytes of real audio (the rest is silence).
    audio: usize,
}

/// Fill one device quantum: queued audio first, then — when `pad` — silence
/// for the rest of `out`.
///
/// `out` must already be a whole number of frames. Without `pad` (draining)
/// the chunk ends where the audio does, so the last buffer of a stream is not
/// followed by a quantum of silence before the drain completes.
fn fill_quantum(fifo: &mut Fifo, out: &mut [u8], silence: u8, pad: bool) -> Fill {
    let audio = fifo.take_into(out);
    if pad {
        out[audio..].fill(silence);
        Fill {
            size: out.len(),
            audio,
        }
    } else {
        Fill { size: audio, audio }
    }
}

/// Frames to write this cycle: what the graph asked for, within the buffer.
///
/// `requested` is 0 when the graph does not say (older daemons, or a driver
/// that does not set it); then the whole buffer is used.
fn frames_this_cycle(capacity: usize, requested: usize) -> usize {
    if requested > 0 {
        requested.min(capacity)
    } else {
        capacity
    }
}

// ============================================================================
// Format description
// ============================================================================

/// The SPA sample format for one of ours, interleaved: every one has one.
pub(super) fn spa_format(format: SampleFormat) -> spa::param::audio::AudioFormat {
    use spa::param::audio::AudioFormat as Spa;
    match format {
        SampleFormat::S16Le => Spa::S16LE,
        SampleFormat::S32Le => Spa::S32LE,
        SampleFormat::F32Le => Spa::F32LE,
        SampleFormat::U8 => Spa::U8,
        SampleFormat::S16Be => Spa::S16BE,
        SampleFormat::S32Be => Spa::S32BE,
        SampleFormat::F32Be => Spa::F32BE,
        SampleFormat::F64Le => Spa::F64LE,
        SampleFormat::F64Be => Spa::F64BE,
    }
}

/// Speaker positions for `channels` interleaved channels.
///
/// Parallax buffers carry a channel *count*, not a map, so this is the
/// conventional layout for each count (WAVE order, which is the order the
/// decoders emit); past eight channels they are auxiliary and unpositioned.
fn channel_positions(channels: u16) -> [u32; spa::param::audio::MAX_CHANNELS] {
    use spa::sys::*;
    let layout: &[u32] = match channels {
        1 => &[SPA_AUDIO_CHANNEL_MONO],
        2 => &[SPA_AUDIO_CHANNEL_FL, SPA_AUDIO_CHANNEL_FR],
        3 => &[
            SPA_AUDIO_CHANNEL_FL,
            SPA_AUDIO_CHANNEL_FR,
            SPA_AUDIO_CHANNEL_LFE,
        ],
        4 => &[
            SPA_AUDIO_CHANNEL_FL,
            SPA_AUDIO_CHANNEL_FR,
            SPA_AUDIO_CHANNEL_RL,
            SPA_AUDIO_CHANNEL_RR,
        ],
        5 => &[
            SPA_AUDIO_CHANNEL_FL,
            SPA_AUDIO_CHANNEL_FR,
            SPA_AUDIO_CHANNEL_FC,
            SPA_AUDIO_CHANNEL_RL,
            SPA_AUDIO_CHANNEL_RR,
        ],
        6 => &[
            SPA_AUDIO_CHANNEL_FL,
            SPA_AUDIO_CHANNEL_FR,
            SPA_AUDIO_CHANNEL_FC,
            SPA_AUDIO_CHANNEL_LFE,
            SPA_AUDIO_CHANNEL_RL,
            SPA_AUDIO_CHANNEL_RR,
        ],
        7 => &[
            SPA_AUDIO_CHANNEL_FL,
            SPA_AUDIO_CHANNEL_FR,
            SPA_AUDIO_CHANNEL_FC,
            SPA_AUDIO_CHANNEL_LFE,
            SPA_AUDIO_CHANNEL_RC,
            SPA_AUDIO_CHANNEL_SL,
            SPA_AUDIO_CHANNEL_SR,
        ],
        8 => &[
            SPA_AUDIO_CHANNEL_FL,
            SPA_AUDIO_CHANNEL_FR,
            SPA_AUDIO_CHANNEL_FC,
            SPA_AUDIO_CHANNEL_LFE,
            SPA_AUDIO_CHANNEL_RL,
            SPA_AUDIO_CHANNEL_RR,
            SPA_AUDIO_CHANNEL_SL,
            SPA_AUDIO_CHANNEL_SR,
        ],
        _ => &[],
    };
    let mut positions = [0u32; spa::param::audio::MAX_CHANNELS];
    for (i, slot) in positions.iter_mut().enumerate().take(usize::from(channels)) {
        *slot = layout
            .get(i)
            .copied()
            .unwrap_or(SPA_AUDIO_CHANNEL_AUX0 + i as u32);
    }
    positions
}

/// Why a format cannot be played, if it cannot.
fn unplayable(format: &AudioFormat) -> Option<String> {
    if format.sample_rate == 0 {
        Some("a sample rate of 0".to_string())
    } else if format.channels == 0 {
        Some("no channels".to_string())
    } else if usize::from(format.channels) > spa::param::audio::MAX_CHANNELS {
        Some(format!(
            "{} channels (PipeWire takes at most {})",
            format.channels,
            spa::param::audio::MAX_CHANNELS
        ))
    } else {
        None
    }
}

/// The `EnumFormat` pod that tells PipeWire what this stream carries.
pub(super) fn format_pod(format: &AudioFormat) -> std::result::Result<Vec<u8>, String> {
    if let Some(why) = unplayable(format) {
        return Err(format!("cannot play {why}"));
    }
    let mut info = spa::param::audio::AudioInfoRaw::new();
    info.set_format(spa_format(format.sample_format));
    info.set_rate(format.sample_rate);
    info.set_channels(u32::from(format.channels));
    info.set_position(channel_positions(format.channels));
    let (cursor, _) = spa::pod::serialize::PodSerializer::serialize(
        Cursor::new(Vec::new()),
        &spa::pod::Value::Object(spa::pod::Object {
            type_: spa::utils::SpaTypes::ObjectParamFormat.as_raw(),
            id: spa::param::ParamType::EnumFormat.as_raw(),
            properties: info.into(),
        }),
    )
    .map_err(|e| format!("serializing the stream format: {e:?}"))?;
    Ok(cursor.into_inner())
}

/// The quantum asked of the graph at `rate`, in frames.
fn quantum_frames(rate: u32) -> u32 {
    let frames = u64::from(rate) * QUANTUM_TARGET.as_millis() as u64 / 1000;
    (frames.max(1) as u32).next_power_of_two()
}

/// The FIFO depth, in bytes, for `format` when the graph takes
/// `cycle_frames` a cycle: [`QUEUE_LATENCY`] beyond what the next cycle takes.
///
/// A fixed depth is not enough. A graph can run a quantum of 8192 frames
/// (170 ms at 48 kHz, when power saving is on or another client asks for
/// it), longer than the queue: every cycle would then find it short and pad
/// the rest with silence. The clock counts only the content, so it would run
/// at the queue's share of each cycle and the picture with it.
fn queue_limit(format: &AudioFormat, cycle_frames: u64) -> usize {
    let frames = u64::from(format.sample_rate) * QUEUE_LATENCY.as_millis() as u64 / 1000;
    (frames + cycle_frames) as usize * format.bytes_per_frame()
}

/// The longest cycle a graph runs by default: PipeWire's
/// `clock.max-quantum`, 8192 frames at 48 kHz, in frames of a stream at
/// `rate` (the graph resamples a stream at another rate).
fn max_cycle_frames(rate: u32) -> u64 {
    (u64::from(rate) * 8192).div_ceil(48_000).max(8192)
}

/// The ring `configure` reserves for `format`: room for the queue at the
/// longest cycle and a piece pushed onto a full one (`enqueue` pushes while
/// the queue is under its limit, a piece at most the limit long), so no
/// buffer grows it. Reserved for a cycle of nothing, the limit `enqueue`
/// learns from the graph's cycle outgrew it, and the ring was reallocated
/// under the lock the playback thread takes (#605, before review). A graph
/// configured past the default maximum grows it once.
fn ring_bytes(format: &AudioFormat) -> usize {
    2 * queue_limit(format, max_cycle_frames(format.sample_rate))
}

/// How long `bytes` of `format` take to play.
fn duration_of(bytes: usize, format: &AudioFormat) -> Duration {
    let frame = format.bytes_per_frame().max(1);
    let frames = (bytes / frame) as u64;
    Duration::from_nanos(frames * 1_000_000_000 / u64::from(format.sample_rate.max(1)))
}

/// The caps for a pinned format: all three axes fixed, like `AlsaSink`'s, so
/// the solver inserts a converter in front of a mismatched upstream.
fn pinned_caps(format: &AudioFormat) -> ElementMediaCaps {
    ElementMediaCaps::new(vec![FormatMemoryCap::new(
        FormatCaps::AudioRaw(AudioFormatCaps {
            sample_rate: CapsValue::Fixed(format.sample_rate),
            channels: CapsValue::Fixed(format.channels),
            sample_format: CapsValue::Fixed(format.sample_format),
        }),
        MemoryCaps::cpu_only(),
    )])
}

/// The caps for an unpinned sink: raw audio in any of the formats it can
/// describe to PipeWire, at any rate and channel count — the stream adapts.
fn open_caps() -> ElementMediaCaps {
    ElementMediaCaps::new(vec![FormatMemoryCap::new(
        FormatCaps::AudioRaw(AudioFormatCaps {
            sample_rate: CapsValue::Any,
            channels: CapsValue::Any,
            sample_format: CapsValue::List(vec![
                SampleFormat::F32Le,
                SampleFormat::S16Le,
                SampleFormat::S32Le,
                SampleFormat::U8,
            ]),
        }),
        MemoryCaps::cpu_only(),
    )])
}

// ============================================================================
// What the device has played (#330)
// ============================================================================

/// A stream's time report, as plain numbers.
///
/// `pw::stream::Time` taken apart, so the arithmetic on it is testable with
/// no daemon.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Snapshot {
    /// `CLOCK_MONOTONIC` nanoseconds when the report was taken.
    now: i64,
    /// The rate of `delay`, seconds per tick: usually 1/the graph's rate.
    rate_num: u32,
    rate_denom: u32,
    /// Ticks until the stream's next output sample is presented; may be
    /// negative (a user's offset), which counts as none.
    delay: i64,
    /// Frames, at the stream's rate, held in the resampler.
    buffered: u64,
    /// Buffers queued in the stream and not yet processed.
    queued_buffers: u32,
}

impl From<&pw::stream::Time> for Snapshot {
    fn from(time: &pw::stream::Time) -> Self {
        let rate = time.rate();
        Self {
            now: time.now(),
            rate_num: rate.num,
            rate_denom: rate.denom,
            delay: time.delay(),
            buffered: time.buffered(),
            queued_buffers: time.queued_buffers(),
        }
    }
}

/// Frames, at the stream's rate, until the first sample of a buffer queued at
/// `now` is heard.
///
/// PipeWire's own formula (`struct pw_time`, `stream.h`): what the resampler
/// holds, plus what is queued ahead, plus the graph's delay to the device
/// less the time since it was measured. The queued buffers are counted at
/// `buffer_frames` each, because this sink sets no `pw_buffer.size` for
/// PipeWire to sum.
fn frames_ahead(time: &Snapshot, now: i64, stream_rate: u32, buffer_frames: u64) -> u64 {
    let rate = u128::from(stream_rate.max(1));
    let delay = match time.rate_denom {
        0 => 0,
        denom => time.delay.max(0) as u128 * u128::from(time.rate_num) * rate / u128::from(denom),
    };
    let elapsed = now.saturating_sub(time.now).max(0) as u128 * rate / 1_000_000_000;
    let queued = u128::from(time.queued_buffers) * u128::from(buffer_frames);
    let ahead = u128::from(time.buffered) + queued + delay.saturating_sub(elapsed);
    u64::try_from(ahead).unwrap_or(u64::MAX)
}

/// Frames at `stream_rate` as clock frames ([`CLOCK_RATE`]).
fn to_clock_frames(frames: u64, stream_rate: u32) -> u64 {
    let frames = u128::from(frames) * u128::from(CLOCK_RATE) / u128::from(stream_rate.max(1));
    u64::try_from(frames).unwrap_or(u64::MAX)
}

/// `CLOCK_MONOTONIC` now, in nanoseconds: the clock `pw_time.now` is read on.
fn monotonic_nanos() -> i64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: plain clock_gettime into a valid timespec.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    // CLOCK_MONOTONIC always exists; the zeroed timespec is never read.
    debug_assert_eq!(rc, 0, "clock_gettime(CLOCK_MONOTONIC) failed");
    // Casts kept for portability: the libc time types differ per target.
    #[allow(clippy::unnecessary_cast)]
    let nanos = ts.tv_sec as i64 * 1_000_000_000 + ts.tv_nsec as i64;
    nanos
}

// ============================================================================
// The playback thread
// ============================================================================

/// What the sink and the playback thread share.
struct Shared {
    fifo: Mutex<Fifo>,
    /// What the device has played: written by the process callback, read
    /// by the clock this sink provides.
    position: Arc<PlayedPosition>,
    /// Rung whenever the device takes audio, and on a fault.
    space: Notify,
    /// Paused: the device is fed silence and the queue is held.
    paused: AtomicBool,
    /// End of stream: the queue plays out without padding, then the stream
    /// drains.
    draining: AtomicBool,
    /// The first fault the stream reported after start-up.
    fault: Mutex<Option<String>>,
    /// The frames the graph took last cycle: the queue holds that much on
    /// top of [`QUEUE_LATENCY`], or a quantum longer than the queue would
    /// find it short every cycle.
    cycle_frames: AtomicU64,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Shared {
    fn new() -> Self {
        Self {
            fifo: Mutex::default(),
            position: Arc::new(PlayedPosition::new(CLOCK_RATE)),
            space: Notify::new(),
            paused: AtomicBool::new(false),
            draining: AtomicBool::new(false),
            fault: Mutex::new(None),
            cycle_frames: AtomicU64::new(0),
        }
    }

    fn fail(&self, message: String) {
        tracing::error!("pipewiresink: {message}");
        let mut fault = lock(&self.fault);
        if fault.is_none() {
            *fault = Some(message);
        }
        drop(fault);
        self.space.notify_one();
    }
}

/// Requests from the sink to its thread, over a channel the PipeWire loop
/// polls.
enum Command {
    /// (Re)connect the stream in this format; the reply says whether it
    /// connected.
    Configure(
        AudioFormat,
        oneshot::Sender<std::result::Result<(), String>>,
    ),
    /// Play out the queue and answer when the device has played it.
    Drain(oneshot::Sender<()>),
    Terminate,
}

/// What the stream callbacks read and write, on the playback thread.
#[derive(Default)]
struct Local {
    format: Cell<Option<AudioFormat>>,
    flush_requested: Cell<bool>,
    drain_reply: RefCell<Option<oneshot::Sender<()>>>,
}

impl Local {
    fn answer_drain(&self) {
        if let Some(reply) = self.drain_reply.borrow_mut().take() {
            let _ = reply.send(());
        }
    }
}

/// The playback thread's state: one stream per format.
struct Player {
    core: pw::core::CoreRc,
    device: Option<String>,
    shared: Arc<Shared>,
    local: Rc<Local>,
    stream: RefCell<Option<(pw::stream::StreamRc, pw::stream::StreamListener<()>)>>,
}

impl Player {
    fn configure(&self, format: AudioFormat) -> std::result::Result<(), String> {
        // A new format is a new stream. Dropping the old one disconnects it;
        // the sink waited for its queue to play out first.
        self.stream.borrow_mut().take();
        self.local.format.set(None);
        self.local.flush_requested.set(false);

        let pod = format_pod(&format)?;
        let latency = format!(
            "{}/{}",
            quantum_frames(format.sample_rate),
            format.sample_rate
        );
        let mut props = pw::properties::properties! {
            *pw::keys::MEDIA_TYPE => "Audio",
            *pw::keys::MEDIA_CATEGORY => "Playback",
            *pw::keys::MEDIA_ROLE => "Music",
        };
        props.insert(*pw::keys::NODE_LATENCY, latency.as_str());
        // #284: the device used to be accepted and dropped. `target.object`
        // takes a node name or a serial, which is what `enumerate_audio_nodes`
        // returns — and a device that was named and is absent leaves the
        // stream unlinked rather than playing on whatever the session manager
        // picks instead.
        if let Some(target) = &self.device {
            props.insert(*pw::keys::TARGET_OBJECT, target.as_str());
            props.insert("node.dont-fallback", "true");
            tracing::debug!("pipewiresink: targeting '{target}'");
        }

        let stream = pw::stream::StreamRc::new(self.core.clone(), "parallax-playback", props)
            .map_err(|e| format!("creating the playback stream: {e}"))?;

        let listener = stream
            .add_local_listener_with_user_data(())
            .state_changed({
                let shared = Arc::clone(&self.shared);
                move |_, _, old, new| {
                    tracing::debug!("pipewiresink: stream {old:?} -> {new:?}");
                    if let pw::stream::StreamState::Error(message) = new {
                        shared.fail(format!("the playback stream failed: {message}"));
                    }
                }
            })
            .param_changed({
                let shared = Arc::clone(&self.shared);
                move |_, _, id, param| {
                    if let Some(granted) = granted_format(id, param)
                        && granted != (format.sample_rate, u32::from(format.channels), spa_format(format.sample_format))
                    {
                        shared.fail(format!(
                            "PipeWire granted {} Hz × {} ch {:?} to a stream that asked for {} Hz × {} ch {:?}",
                            granted.0, granted.1, granted.2,
                            format.sample_rate, format.channels, format.sample_format,
                        ));
                    }
                }
            })
            .process({
                let shared = Arc::clone(&self.shared);
                let local = Rc::clone(&self.local);
                move |stream, _| process(stream, &shared, &local)
            })
            .drained({
                let local = Rc::clone(&self.local);
                move |_, _| local.answer_drain()
            })
            .register()
            .map_err(|e| format!("registering the stream listener: {e}"))?;

        let mut params = [spa::pod::Pod::from_bytes(&pod)
            .ok_or_else(|| "the stream format did not parse back".to_string())?];
        stream
            .connect(
                spa::utils::Direction::Output,
                None,
                pw::stream::StreamFlags::AUTOCONNECT | pw::stream::StreamFlags::MAP_BUFFERS,
                &mut params,
            )
            .map_err(|e| format!("connecting the playback stream: {e}"))?;

        self.local.format.set(Some(format));
        *self.stream.borrow_mut() = Some((stream, listener));
        Ok(())
    }

    fn drain(&self, reply: oneshot::Sender<()>) {
        if self.stream.borrow().is_none() {
            let _ = reply.send(());
            return;
        }
        *self.local.drain_reply.borrow_mut() = Some(reply);
        self.shared.draining.store(true, Ordering::Release);
    }
}

/// The format a `Format` param settled on, as (rate, channels, format).
pub(super) fn granted_format(
    id: u32,
    param: Option<&spa::pod::Pod>,
) -> Option<(u32, u32, spa::param::audio::AudioFormat)> {
    if id != spa::param::ParamType::Format.as_raw() {
        return None;
    }
    let param = param?;
    let (media_type, media_subtype) = spa::param::format_utils::parse_format(param).ok()?;
    if media_type != spa::param::format::MediaType::Audio
        || media_subtype != spa::param::format::MediaSubtype::Raw
    {
        return None;
    }
    let mut info = spa::param::audio::AudioInfoRaw::new();
    info.parse(param).ok()?;
    Some((info.rate(), info.channels(), info.format()))
}

/// One graph cycle: hand the device a quantum of audio.
fn process(stream: &pw::stream::Stream, shared: &Shared, local: &Local) {
    let Some(format) = local.format.get() else {
        return;
    };
    // Before this cycle's buffer is queued: the buffers the report counts as
    // queued are then the ones ahead of it.
    let time = stream.time().ok().map(|time| Snapshot::from(&time));
    let Some(mut buffer) = stream.dequeue_buffer() else {
        return;
    };
    let requested = buffer.requested() as usize;
    let frame_size = format.bytes_per_frame();
    let silence = format.sample_format.silence_byte();
    let draining = shared.draining.load(Ordering::Acquire);
    let paused = shared.paused.load(Ordering::Acquire);

    let Some(data) = buffer.datas_mut().first_mut() else {
        return;
    };
    // The content handed before this cycle, and the base it counts from;
    // `None` while paused, when the clock is frozen anyway.
    let mut timeline = None;
    let mut frames = 0;
    let (fill, empty) = match data.data() {
        Some(slice) => {
            frames = frames_this_cycle(slice.len() / frame_size, requested);
            shared.cycle_frames.store(frames as u64, Ordering::Relaxed);
            shared
                .position
                .set_report_interval(Duration::from_nanos(frames_to_nanos(
                    frames as u64,
                    format.sample_rate,
                )));
            let out = &mut slice[..frames * frame_size];
            if paused {
                // Pause holds the queue: the device hears silence and the
                // audio it would have played is still there on resume.
                out.fill(silence);
                (
                    Fill {
                        size: out.len(),
                        audio: 0,
                    },
                    false,
                )
            } else {
                let mut fifo = lock(&shared.fifo);
                let fill = fill_quantum(&mut fifo, out, silence, !draining);
                timeline = Some((fifo.handed, fifo.base));
                fifo.handed += (fill.audio / frame_size) as u64;
                (fill, fifo.queued == 0)
            }
        }
        None => (Fill::default(), false),
    };
    let chunk = data.chunk_mut();
    *chunk.offset_mut() = 0;
    *chunk.stride_mut() = frame_size as i32;
    *chunk.size_mut() = fill.size as u32;
    drop(buffer);

    // The first frame of the buffer just queued is heard `ahead` frames from
    // now, so the one being heard now is that many before it.
    if let (Some((handed, base)), Some(time)) = (timeline, time) {
        let ahead = frames_ahead(&time, monotonic_nanos(), format.sample_rate, frames as u64);
        let played = base.saturating_add(to_clock_frames(
            handed.saturating_sub(ahead),
            format.sample_rate,
        ));
        // Nothing heard yet (the graph's latency at start): no report, so the
        // clock stays at "nothing has played" instead of interpolating off a
        // report of zero and handing the pipeline clock a base that is not.
        if played > 0 {
            shared.position.update(played, Instant::now());
        }
    }

    if fill.audio > 0 {
        shared.space.notify_one();
    }
    if draining && empty && !local.flush_requested.replace(true) {
        // The last of the audio is in the device's hands: ask to be told
        // when it has been heard.
        if let Err(e) = stream.flush(true) {
            tracing::debug!("pipewiresink: drain request failed: {e}");
            local.answer_drain();
        }
    }
}

fn playback_thread(
    device: Option<String>,
    commands: pw::channel::Receiver<Command>,
    shared: Arc<Shared>,
    ready: std_mpsc::SyncSender<std::result::Result<(), String>>,
) {
    let main_loop = match pw::main_loop::MainLoopRc::new(None) {
        Ok(main_loop) => main_loop,
        Err(e) => {
            let _ = ready.send(Err(format!("creating the PipeWire main loop: {e}")));
            return;
        }
    };
    let context = match pw::context::ContextRc::new(&main_loop, None) {
        Ok(context) => context,
        Err(e) => {
            let _ = ready.send(Err(format!("creating the PipeWire context: {e}")));
            return;
        }
    };
    let core = match context.connect_rc(None) {
        Ok(core) => core,
        Err(e) => {
            let _ = ready.send(Err(format!("connecting to the PipeWire daemon: {e}")));
            return;
        }
    };

    let player = Rc::new(Player {
        core,
        device,
        shared,
        local: Rc::new(Local::default()),
        stream: RefCell::new(None),
    });
    let _attached = commands.attach(main_loop.loop_(), {
        let player = Rc::clone(&player);
        let main_loop = main_loop.clone();
        move |command| match command {
            Command::Configure(format, reply) => {
                let _ = reply.send(player.configure(format));
            }
            Command::Drain(reply) => player.drain(reply),
            Command::Terminate => main_loop.quit(),
        }
    });
    let _ = ready.send(Ok(()));

    main_loop.run();

    // Disconnect before the core and the loop go.
    player.stream.borrow_mut().take();
    player.local.answer_drain();
}

// ============================================================================
// The element
// ============================================================================

/// PipeWire audio playback sink.
///
/// Plays raw interleaved audio in whatever format its buffers declare
/// (`MediaFormat::AudioRaw`), connecting a stream on the first buffer and a
/// new one if the format changes. Seeks flush the queue, out-of-segment audio
/// is clipped sample-accurately, pause holds the queue and feeds the device
/// silence, an instant rate change mutes playback the way `AlsaSink` does,
/// and end of stream waits until the device has played the last sample.
///
/// It provides the pipeline's clock — what the device has played, at the
/// priority `AlsaSink` provides its own — and keeps its content on the
/// stream's timeline: a gap in the incoming audio is filled with silence, an
/// overlap trimmed, so the picture paced against the clock stays with the
/// sound (see the module docs).
pub struct PipeWireSink {
    commands: pw::channel::Sender<Command>,
    thread: Option<thread::JoinHandle<()>>,
    shared: Arc<Shared>,
    /// The format for undeclared buffers, and the caps it advertises.
    pinned: Option<AudioFormat>,
    /// The format the stream is connected in.
    configured: Option<AudioFormat>,
    /// The Time segment in force, for clipping out-of-segment audio.
    segment: Option<SegmentEvent>,
    /// The rate last announced on the bus, so a change is said once.
    announced_rate: f64,
    stall_warned: bool,
    /// The clock this sink provides.
    clock_provider: AudioClockProvider,
    /// This sink's part of the per-generation anchor handshake (#265): as
    /// the clock provider it is normally the master.
    anchor: AnchorGate,
    /// Running time the next sample queued is due at; `NONE` until the
    /// first buffer of a generation has been placed.
    expected_rt: ClockTime,
    /// Whether a gap in the stream is filled with silence; see
    /// [`with_gap_fill`](Self::with_gap_fill).
    gap_fill: bool,
    /// The largest gap filled before the timeline restarts instead.
    max_gap: Duration,
}

impl PipeWireSink {
    /// Create an audio playback sink.
    ///
    /// `device` is a node name or serial (see `enumerate_audio_nodes`), or
    /// `None` for the default output. Connects to the PipeWire daemon here, so
    /// a missing daemon is an error now rather than silence later; the stream
    /// itself connects on the first buffer, in that buffer's format.
    pub fn audio(device: Option<&str>) -> Result<Self> {
        pw::init();

        let shared = Arc::new(Shared::new());
        let (commands, receiver) = pw::channel::channel::<Command>();
        let (ready_tx, ready_rx) = std_mpsc::sync_channel(1);
        let thread = {
            let shared = Arc::clone(&shared);
            let device = device.map(str::to_owned);
            thread::Builder::new()
                .name("pipewire-playback".into())
                .spawn(move || playback_thread(device, receiver, shared, ready_tx))
                .map_err(|e| DeviceError::PipeWire(format!("starting the playback thread: {e}")))?
        };
        match ready_rx.recv_timeout(CONNECT_TIMEOUT) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(DeviceError::PipeWire(e).into()),
            Err(_) => {
                let _ = commands.send(Command::Terminate);
                return Err(DeviceError::PipeWire(format!(
                    "the PipeWire daemon did not answer within {CONNECT_TIMEOUT:?}"
                ))
                .into());
            }
        }

        let clock_provider = AudioClockProvider::new(Arc::new(AudioClock::new(
            Arc::clone(&shared.position),
            "pipewire-audio-clock",
        )));
        Ok(Self {
            commands,
            thread: Some(thread),
            shared,
            pinned: None,
            configured: None,
            segment: None,
            announced_rate: 1.0,
            stall_warned: false,
            clock_provider,
            anchor: AnchorGate::default(),
            expected_rt: ClockTime::NONE,
            gap_fill: true,
            max_gap: MAX_GAP,
        })
    }

    /// Whether a gap in the incoming stream is filled with silence (default
    /// on), as `AlsaSink::with_gap_fill`.
    ///
    /// This sink's clock counts what it has handed the device, so a lost
    /// packet moves the content without moving the clock and every branch
    /// pacing against it drifts by the gap. Turn it off for a capture
    /// pipeline that would rather hear the join than a pause.
    pub fn with_gap_fill(mut self, fill: bool) -> Self {
        self.gap_fill = fill;
        self
    }

    /// The largest gap worth filling before the timeline restarts instead
    /// (default 1 s), so a bogus timestamp cannot talk the sink into queueing
    /// minutes of silence.
    pub fn with_max_gap(mut self, max_gap: Duration) -> Self {
        self.max_gap = max_gap;
        self
    }

    /// The clock this sink provides.
    pub fn clock(&self) -> Arc<AudioClock> {
        Arc::clone(self.clock_provider.clock())
    }

    /// Fix the format this sink accepts.
    ///
    /// The caps then pin all three axes, so negotiation inserts an
    /// `audioconvert`/`audioresample` in front of a mismatched upstream (or
    /// fails `prepare()` under the default `ConverterPolicy::Deny`), and a
    /// buffer that declares no format is played in this one. A buffer that
    /// *does* declare a format is still played in its own: the declaration
    /// describes the bytes.
    pub fn with_format(mut self, format: AudioFormat) -> Self {
        self.pinned = Some(format);
        self
    }

    /// The stream's fault, or the thread's death, as an error.
    fn check(&self) -> Result<()> {
        if let Some(fault) = lock(&self.shared.fault).clone() {
            return Err(DeviceError::PipeWire(fault).into());
        }
        if self
            .thread
            .as_ref()
            .is_some_and(thread::JoinHandle::is_finished)
        {
            return Err(DeviceError::PipeWire("the playback thread exited".into()).into());
        }
        Ok(())
    }

    /// Wait until the queue has played out, within `limit`.
    async fn wait_until_played(&self, limit: Duration) -> Result<()> {
        let deadline = tokio::time::Instant::now() + limit;
        loop {
            if lock(&self.shared.fifo).queued == 0 {
                return Ok(());
            }
            let now = tokio::time::Instant::now();
            if now >= deadline {
                return Ok(());
            }
            let _ = tokio::time::timeout(
                (deadline - now).min(SPACE_POLL),
                self.shared.space.notified(),
            )
            .await;
            self.check()?;
        }
    }

    /// Connect the stream in `format`, replacing one in another format.
    async fn configure(&mut self, format: AudioFormat) -> Result<()> {
        if let Some(why) = unplayable(&format) {
            return Err(DeviceError::PipeWire(format!("pipewiresink: cannot play {why}")).into());
        }
        if self.configured.is_some() {
            // What the old stream holds is in the old format; it plays out
            // before the stream is replaced.
            self.wait_until_played(RECONFIGURE_DRAIN).await?;
            lock(&self.shared.fifo).clear();
        }
        {
            // The clock carries on across streams: what the old one played
            // is the new one's base, and the new one has handed nothing.
            let played = self.shared.position.now_at(Instant::now());
            let mut fifo = lock(&self.shared.fifo);
            fifo.base = self.shared.position.frames_at(played);
            fifo.handed = 0;
            // Room for the queue and a piece pushed onto a full one (see
            // `enqueue`), allocated here and not on the first buffers.
            fifo.reserve(ring_bytes(&format));
            // The last cycle was counted at the old stream's rate; the new
            // stream's first cycle says what it takes.
            self.shared.cycle_frames.store(0, Ordering::Relaxed);
        }
        let (reply, answer) = oneshot::channel();
        if self
            .commands
            .send(Command::Configure(format, reply))
            .is_err()
        {
            return Err(DeviceError::PipeWire("the playback thread is gone".into()).into());
        }
        match tokio::time::timeout(CONNECT_TIMEOUT, answer).await {
            Ok(Ok(Ok(()))) => {}
            Ok(Ok(Err(e))) => return Err(DeviceError::PipeWire(e).into()),
            Ok(Err(_)) => {
                return Err(DeviceError::PipeWire("the playback thread exited".into()).into());
            }
            Err(_) => {
                return Err(DeviceError::PipeWire(format!(
                    "the playback stream did not connect within {CONNECT_TIMEOUT:?}"
                ))
                .into());
            }
        }
        tracing::debug!(
            "pipewiresink: playing {} Hz × {} ch {:?}",
            format.sample_rate,
            format.channels,
            format.sample_format
        );
        self.configured = Some(format);
        Ok(())
    }

    /// Queue `chunk` for the device, waiting while the queue is full.
    ///
    /// Pushed in pieces of at most the queue's limit, each once there is
    /// room, so the ring never holds more than twice the limit: a second of
    /// silence for a gap, or a buffer longer than the queue, does not grow it
    /// to its own size (#605).
    async fn enqueue(
        &mut self,
        ctx: &ConsumeContext<'_>,
        format: &AudioFormat,
        chunk: Chunk<'_>,
    ) -> Result<()> {
        let limit = queue_limit(format, self.shared.cycle_frames.load(Ordering::Relaxed));
        // The limit is whole frames, so every piece is.
        let mut offset = 0;
        while offset < chunk.len() {
            let len = (chunk.len() - offset).min(limit.max(format.bytes_per_frame()));
            self.push_when_room(ctx, format, limit, chunk.piece(offset, len))
                .await?;
            offset += len;
        }
        Ok(())
    }

    /// Push `piece` once the queue is under `limit`.
    async fn push_when_room(
        &mut self,
        ctx: &ConsumeContext<'_>,
        format: &AudioFormat,
        limit: usize,
        piece: Chunk<'_>,
    ) -> Result<()> {
        let mut waited = Duration::ZERO;
        loop {
            {
                let mut fifo = lock(&self.shared.fifo);
                if fifo.queued < limit {
                    match piece {
                        Chunk::Audio(data) => fifo.push(data),
                        Chunk::Silence(len) => {
                            fifo.push_silence(format.sample_format.silence_byte(), len);
                        }
                    }
                    self.stall_warned = false;
                    return Ok(());
                }
            }
            // `notify_one` leaves a permit, so a quantum taken between the
            // check and this await is not missed.
            if tokio::time::timeout(SPACE_POLL, self.shared.space.notified())
                .await
                .is_err()
            {
                self.check()?;
                waited += SPACE_POLL;
                if waited >= STALL_WARNING && !self.stall_warned && !self.paused() {
                    self.stall_warned = true;
                    let message = format!(
                        "pipewiresink: the device has taken no audio for {waited:?} — is the \
                         stream linked to an output?"
                    );
                    tracing::warn!("{message}");
                    if let Some(bus) = ctx.bus() {
                        bus.post_warning(message, None);
                    }
                }
            } else {
                self.check()?;
            }
        }
    }

    fn paused(&self) -> bool {
        self.shared.paused.load(Ordering::Acquire)
    }

    /// How far the clock has to go before a sample queued now is heard.
    ///
    /// The clock counts the content the device has played, so the answer is
    /// the content queued ahead of the sample — handed and still in the
    /// FIFO — less the reading now. The anchor is placed that far ahead:
    /// right after a flush little is queued, at start-up a graph delay is.
    fn until_heard(&self, format: &AudioFormat) -> ClockTime {
        let next = {
            let fifo = lock(&self.shared.fifo);
            let frames = fifo.handed + (fifo.queued / format.bytes_per_frame()) as u64;
            fifo.base
                .saturating_add(to_clock_frames(frames, format.sample_rate))
        };
        let heard_at = ClockTime::from_nanos(frames_to_nanos(next, CLOCK_RATE));
        heard_at.saturating_sub(self.shared.position.now_at(Instant::now()))
    }

    /// Say once, on the bus and in the log, that playback is muted because
    /// the rate is not 1 — or that it is audible again. `AlsaSink`'s rule
    /// (#280).
    fn announce_rate(&mut self, ctx: &ConsumeContext<'_>, rate: f64) {
        if rate == self.announced_rate {
            return;
        }
        self.announced_rate = rate;
        let message = if rate == 1.0 {
            "pipewiresink: playing at 1x again; audio is audible".to_string()
        } else {
            format!(
                "pipewiresink: playing at {rate}x — audio is muted (silence is queued at the \
                 running-time rate so the branches stay in step); there is no pitch-preserving \
                 time-stretch"
            )
        };
        tracing::info!("{message}");
        if let Some(bus) = ctx.bus() {
            bus.post_warning(message, None);
        }
    }
}

impl Drop for PipeWireSink {
    fn drop(&mut self) {
        let _ = self.commands.send(Command::Terminate);
    }
}

impl AsyncSink for PipeWireSink {
    async fn consume(&mut self, ctx: &ConsumeContext<'_>) -> Result<()> {
        self.check()?;
        let declared = match ctx.metadata().format.as_ref() {
            Some(MediaFormat::AudioRaw(af)) => Some(*af),
            _ => None,
        };
        let Some(format) = declared.or(self.pinned) else {
            return Err(DeviceError::PipeWire(
                "pipewiresink: the buffer declares no raw audio format; give the sink one with \
                 `with_format` (or `rate`/`channels`/`format` in a pipeline string)"
                    .into(),
            )
            .into());
        };
        if self.configured != Some(format) {
            self.configure(format).await?;
        }

        let frame_size = format.bytes_per_frame();
        let input = ctx.input();
        let frames = input.len() / frame_size;
        // Out-of-segment pre-roll, clipped as `AlsaSink` clips it: a seek
        // lands the audio track at or before the reference track's keyframe.
        let pts = ctx.metadata().pts;
        let (skip, keep) = match &self.segment {
            Some(seg) => clip_to_segment(seg, pts, frames, format.sample_rate),
            None => (0, frames),
        };
        if keep == 0 {
            return Ok(());
        }
        let mut data = &input[skip * frame_size..(skip + keep) * frame_size];

        // Where the first kept sample belongs on the stream's timeline;
        // `NONE` for an unmapped stream (no segment, or no PTS), which turns
        // the anchor and the realignment below into no-ops.
        let first = ClockTime::from_nanos(
            pts.nanos()
                .saturating_add(frames_to_nanos(skip as u64, format.sample_rate)),
        );
        let running_time = match (&self.segment, pts.to_option()) {
            (Some(seg), Some(_)) => seg.to_running_time(first),
            _ => ClockTime::NONE,
        };

        // Running-time zero for this generation, on behalf of the whole
        // pipeline (#265): this sample is heard when the clock has played
        // what is queued ahead of it. A buffer a flushing seek superseded
        // while it waited belongs to a position nobody plays any more: it
        // is not queued.
        if let Some(sync) = ctx.sync()
            && running_time.is_some()
        {
            match self.anchor.settle(sync, sync.flush_epoch()).await {
                Anchor::Yours => {
                    let heard_at = ctx.clock_time().saturating_add(self.until_heard(&format));
                    sync.anchor(self.anchor.generation(), heard_at, running_time);
                }
                Anchor::Superseded => return Ok(()),
                Anchor::Ready => {}
            }
        }

        // Keep the queue on the stream's timeline (#265, #330): this sink's
        // clock counts what it queues, so a gap in the stream would move the
        // content without moving the clock. `Realign::placed_at` owns where
        // the first sample written lands.
        let mut placed_at = Realign::None.placed_at(running_time, self.expected_rt);
        // The segment's rate (#280): read before the realign, which measures
        // in running time while the buffer holds media.
        let rate = self.segment.as_ref().map_or(1.0, |seg| seg.rate.abs());
        if self.gap_fill {
            let tolerance = Duration::from_nanos(frames_to_nanos(
                u64::from(quantum_frames(format.sample_rate)),
                format.sample_rate,
            ));
            let action = realign(
                running_time,
                self.expected_rt,
                format.sample_rate,
                tolerance,
                self.max_gap,
            );
            placed_at = action.placed_at(running_time, self.expected_rt);
            match action {
                Realign::None => {}
                Realign::Silence(gap) => {
                    self.enqueue(ctx, &format, Chunk::Silence(gap * frame_size))
                        .await?;
                    tracing::debug!("pipewiresink: filled a {gap}-frame gap with silence");
                }
                Realign::Trim(overlap) => {
                    let overlap = media_frames_at_rate(overlap, rate);
                    if overlap >= keep {
                        // Entirely behind the queue: played, in effect.
                        return Ok(());
                    }
                    data = &data[overlap * frame_size..];
                    tracing::debug!("pipewiresink: trimmed {overlap} overlapping frames");
                }
                Realign::Restart => {
                    tracing::warn!(
                        "pipewiresink: stream time jumped from {} to {running_time}; \
                         restarting the audio timeline there",
                        self.expected_rt
                    );
                    self.expected_rt = ClockTime::NONE;
                }
            }
        }

        // A rate other than 1 queues `frames / |rate|` frames of silence in
        // place of the audio — the running time those frames occupy — so the
        // device consumes media at the rate the picture plays it (#280).
        let (queued, placed) = if rate != 1.0 && rate > 0.0 {
            self.announce_rate(ctx, rate);
            let frames = frames_at_rate(data.len() / frame_size, rate);
            if frames == 0 {
                return Ok(());
            }
            (Chunk::Silence(frames * frame_size), frames)
        } else {
            self.announce_rate(ctx, 1.0);
            (Chunk::Audio(data), data.len() / frame_size)
        };
        self.enqueue(ctx, &format, queued).await?;
        // Where the next sample is due: where this one landed, plus what was
        // queued. An unmapped stream leaves the cursor unset.
        if running_time.is_some() {
            self.expected_rt = placed_at.saturating_add(ClockTime::from_nanos(frames_to_nanos(
                placed as u64,
                format.sample_rate,
            )));
        }
        Ok(())
    }

    fn input_media_caps(&self) -> ElementMediaCaps {
        match &self.pinned {
            Some(format) => pinned_caps(format),
            None => open_caps(),
        }
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::io_bound()
    }

    fn as_clock_provider(&self) -> Option<&dyn ClockProvider> {
        Some(&self.clock_provider)
    }

    /// The queue plus one graph quantum sit between a consumed sample and a
    /// heard one.
    fn latency(&self) -> Option<LatencyRange> {
        let rate = self
            .configured
            .or(self.pinned)
            .map_or(DEFAULT_RATE, |f| f.sample_rate)
            .max(1);
        // The quantum asked for, or the one the graph runs when it is longer
        // (the queue holds that much more, see `queue_limit`).
        let frames =
            u64::from(quantum_frames(rate)).max(self.shared.cycle_frames.load(Ordering::Relaxed));
        let quantum = Duration::from_nanos(frames * 1_000_000_000 / u64::from(rate));
        Some(LatencyRange::up_to(ClockTime::from_nanos(
            (QUEUE_LATENCY + quantum).as_nanos() as u64,
        )))
    }

    /// An instant rate change bends this sink's mapping, as it bends
    /// `AlsaSink`'s; a direction change declines (reverse needs a real seek).
    fn handle_upstream_event(&mut self, event: &Event) -> EventResult {
        let Event::Seek(seek) = event else {
            return EventResult::NotHandled;
        };
        if !seek.flags.contains(SeekFlags::INSTANT_RATE_CHANGE) {
            return EventResult::NotHandled;
        }
        let Some(seg) = self.segment.as_mut() else {
            return EventResult::NotHandled;
        };
        if seek.rate == 0.0 || seek.rate.signum() != seg.rate.signum() {
            tracing::warn!(
                "pipewiresink: instant rate {} rejected (direction change from {})",
                seek.rate,
                seg.rate
            );
            return EventResult::NotHandled;
        }
        seg.rate = seek.rate;
        EventResult::Handled { position: None }
    }

    /// #265: a flushing seek drops the queue — it belongs to the position
    /// the seek abandoned.
    fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
        match &event {
            Event::FlushStart => {
                lock(&self.shared.fifo).clear();
                self.shared.space.notify_one();
                // The mapping this sink was playing under goes with it; the
                // timeline restarts from the first buffer of the next one.
                self.segment = None;
                self.expected_rt = ClockTime::NONE;
                // A seek after the end: the device drives the clock again,
                // from where the released clock got to. The count goes on from
                // there, as across a format change, or the clock would hold
                // still until the device caught up (#610).
                if let Some(reached) = self.shared.position.unrelease(Instant::now()) {
                    let mut fifo = lock(&self.shared.fifo);
                    fifo.base = self.shared.position.frames_at(reached);
                    fifo.handed = 0;
                }
                // No `stall`, unlike `AlsaSink`: the process callback reports
                // every cycle, and its next report would clear it. Through a
                // flush those reports carry the same count (content handed,
                // none added), so the clock gains at most the interpolation
                // between two of them: one quantum, which is how late the
                // anchor after a seek can place the picture.
            }
            // The flush names the generation to anchor for (#265).
            Event::FlushStop(stop) => self.anchor.open(stop.epoch),
            Event::Segment(seg) if seg.format == SegmentFormat::Time => {
                self.segment = Some(seg.clone());
            }
            // A failed stream plays nothing more: the clock runs on at the
            // wall's rate from here, so other paced branches still move. The
            // end of the stream releases it in `finish` instead, once the
            // device has played what it holds: the process callback reports
            // all through the drain, so until then the clock counts what is
            // heard. (`AlsaSink` releases at the event: nothing reports its
            // position while it plays out.)
            Event::Error(_) => self.shared.position.release(Instant::now()),
            // Pause freezes the clock at what has been heard — the device
            // hears silence from here — and resume lets it run on from there.
            // What was already in the graph (a quantum or so, plus its delay)
            // plays out after the freeze. The first cycle after the resume
            // counts it, so the clock steps forward by that much, once:
            // monotonic, and true to what was heard. `AlsaSink` drops its
            // device buffer instead and counts it as played.
            Event::Pause => {
                self.shared.paused.store(true, Ordering::Release);
                self.shared.position.freeze(Instant::now());
            }
            Event::Resume => {
                self.shared.paused.store(false, Ordering::Release);
                self.shared.position.unfreeze(Instant::now());
            }
            _ => {}
        }
        Some(event)
    }

    /// End of stream waits until the device has played the last sample; an
    /// abandoned run drops what is queued.
    async fn finish(&mut self, reason: EndReason) -> Result<()> {
        if matches!(reason, EndReason::Eos) {
            self.play_out().await;
            // The stream ending is not a stall: other paced branches still
            // need time to move, so the clock runs on at the wall's rate from
            // where the device got to.
            self.shared.position.release(Instant::now());
        } else {
            lock(&self.shared.fifo).clear();
        }
        Ok(())
    }
}

impl PipeWireSink {
    /// End of stream: wait until the device has played what is queued,
    /// within a bound.
    async fn play_out(&mut self) {
        let Some(format) = self.configured else {
            return;
        };
        // A paused pipeline that is told to stop is not going to play its
        // queue out.
        self.shared.paused.store(false, Ordering::Release);
        let queued = lock(&self.shared.fifo).queued;
        let (reply, drained) = oneshot::channel();
        if self.commands.send(Command::Drain(reply)).is_err() {
            return;
        }
        let bound = duration_of(queued, &format) + QUANTUM_TARGET * 4 + Duration::from_millis(250);
        if tokio::time::timeout(bound, drained).await.is_err() {
            tracing::debug!("pipewiresink: the device did not finish within {bound:?}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fifo_of(chunks: &[&[u8]]) -> Fifo {
        let mut fifo = Fifo::default();
        for chunk in chunks {
            fifo.push(chunk);
        }
        fifo
    }

    // ------------------------------------------------------------------
    // What the device has played (#330)
    // ------------------------------------------------------------------

    /// A report taken at one second, on a 48 kHz graph.
    fn report(delay: i64) -> Snapshot {
        Snapshot {
            now: 1_000_000_000,
            rate_num: 1,
            rate_denom: 48_000,
            delay,
            buffered: 0,
            queued_buffers: 0,
        }
    }

    #[test]
    fn the_frames_ahead_are_the_graphs_delay_when_nothing_is_queued() {
        assert_eq!(
            frames_ahead(&report(1024), 1_000_000_000, 48_000, 1024),
            1024
        );
    }

    #[test]
    fn time_since_the_report_has_been_played() {
        // 10 ms after the report, 480 of the 1024 frames have gone.
        assert_eq!(
            frames_ahead(&report(1024), 1_010_000_000, 48_000, 1024),
            544
        );
        // Past the delay, nothing of it is left — not a negative count.
        assert_eq!(frames_ahead(&report(1024), 2_000_000_000, 48_000, 1024), 0);
    }

    #[test]
    fn the_resampler_and_the_queue_stand_ahead_too() {
        let time = Snapshot {
            buffered: 32,
            queued_buffers: 2,
            ..report(1024)
        };
        assert_eq!(
            frames_ahead(&time, 1_000_000_000, 48_000, 512),
            32 + 2 * 512 + 1024
        );
    }

    #[test]
    fn the_graphs_delay_is_counted_at_the_streams_rate() {
        // 1024 ticks of a 48 kHz graph is 21.3 ms: 940 frames of a 44.1 kHz
        // stream, not 1024.
        assert_eq!(
            frames_ahead(&report(1024), 1_000_000_000, 44_100, 1024),
            940
        );
    }

    #[test]
    fn a_negative_delay_or_no_rate_counts_as_none() {
        // A user's offset can push the delay below zero; `stream.h` says to
        // clamp it.
        assert_eq!(frames_ahead(&report(-500), 1_000_000_000, 48_000, 1024), 0);
        let unrated = Snapshot {
            rate_denom: 0,
            ..report(1024)
        };
        assert_eq!(frames_ahead(&unrated, 1_000_000_000, 48_000, 1024), 0);
    }

    #[test]
    fn the_clock_counts_in_one_rate_whatever_the_stream() {
        // A second of 44.1 kHz audio and a second of 96 kHz audio are the
        // same second to the clock, so a format change cannot bend it.
        assert_eq!(to_clock_frames(44_100, 44_100), u64::from(CLOCK_RATE));
        assert_eq!(to_clock_frames(96_000, 96_000), u64::from(CLOCK_RATE));
        let position = PlayedPosition::new(CLOCK_RATE);
        assert_eq!(
            position.frames_at(ClockTime::from_secs(1)),
            u64::from(CLOCK_RATE)
        );
        assert_eq!(
            frames_to_nanos(position.frames_at(ClockTime::from_millis(1500)), CLOCK_RATE),
            1_500_000_000
        );
    }

    #[test]
    fn a_flush_drops_the_queue_and_keeps_the_timeline() {
        // What a flush drops was never handed, so the count of what was
        // stays: the clock does not jump back over audio already heard.
        let mut fifo = fifo_of(&[&[1; 8]]);
        fifo.handed = 4_800;
        fifo.base = 96_000;
        fifo.clear();
        assert_eq!(fifo.queued, 0);
        assert_eq!((fifo.handed, fifo.base), (4_800, 96_000));
    }

    /// The bug this replaces: a buffer larger than the quantum lost
    /// everything past the first quantum. Every byte must come out, in order,
    /// whatever the quantum.
    #[test]
    fn a_buffer_larger_than_the_quantum_plays_in_full() {
        let audio: Vec<u8> = (0..=255u8).cycle().take(4 * 1000).collect();
        let mut fifo = fifo_of(&[&audio]);
        let mut heard = Vec::new();
        let mut out = vec![0u8; 4 * 64];
        while fifo.queued > 0 {
            let fill = fill_quantum(&mut fifo, &mut out, 0, true);
            heard.extend_from_slice(&out[..fill.audio]);
        }
        assert_eq!(heard, audio);
    }

    #[test]
    fn audio_is_carried_across_chunk_and_quantum_boundaries() {
        let mut fifo = fifo_of(&[&[1, 1, 2, 2], &[3, 3], &[4, 4, 5, 5, 6, 6]]);
        let mut out = [0u8; 6];
        assert_eq!(
            fill_quantum(&mut fifo, &mut out, 0, true),
            Fill { size: 6, audio: 6 }
        );
        assert_eq!(out, [1, 1, 2, 2, 3, 3]);
        assert_eq!(
            fill_quantum(&mut fifo, &mut out, 0, true),
            Fill { size: 6, audio: 6 }
        );
        assert_eq!(out, [4, 4, 5, 5, 6, 6]);
        assert_eq!(fifo.queued, 0);
    }

    /// #605: a stream plays through the ring the sink allocated for it.
    /// Each buffer was copied into a `Vec` of its own size, and a gap into a
    /// `Vec` of silence.
    #[test]
    fn a_stream_plays_without_asking_the_heap() {
        let mut fifo = Fifo::default();
        fifo.reserve(4096);
        let ring = (fifo.ring.as_ptr(), fifo.ring.len());

        let audio: Vec<u8> = (0..=255u8).cycle().take(960 * 500).collect();
        let (mut expected, mut heard) = (Vec::new(), Vec::new());
        let mut out = [0u8; 1024];
        for (i, buffer) in audio.chunks(960).enumerate() {
            if i % 7 == 3 {
                fifo.push_silence(0x80, 96);
                expected.extend_from_slice(&[0x80; 96]);
            }
            fifo.push(buffer);
            expected.extend_from_slice(buffer);
            // The device takes quanta that are not the buffers' size, so the
            // queue wraps at a different place every time round.
            while fifo.queued >= 2048 {
                let fill = fill_quantum(&mut fifo, &mut out, 0, true);
                heard.extend_from_slice(&out[..fill.audio]);
            }
        }
        while fifo.queued > 0 {
            let fill = fill_quantum(&mut fifo, &mut out, 0, true);
            heard.extend_from_slice(&out[..fill.audio]);
        }
        assert_eq!(heard, expected, "every byte once, in order");
        assert_eq!(
            (fifo.ring.as_ptr(), fifo.ring.len()),
            ring,
            "the ring the stream started with"
        );
    }

    /// The ring `configure` reserves holds what `enqueue` can push at any
    /// cycle up to the default maximum (#605, before review). Reserved for a
    /// cycle of nothing, a 5.1 stream on a 1024-frame quantum peaked at
    /// 136704 bytes in a 131072-byte ring and was reallocated mid-stream.
    #[test]
    fn the_reserved_ring_holds_a_full_queue_and_a_piece() {
        for (format, graph_cycle) in [
            (AudioFormat::new(48_000, 6, SampleFormat::S16Le), 1024),
            (AudioFormat::new(48_000, 2, SampleFormat::S16Le), 4096),
            (AudioFormat::new(48_000, 6, SampleFormat::F32Le), 8192),
            (AudioFormat::new(96_000, 2, SampleFormat::F32Le), 8192),
            (AudioFormat::new(44_100, 2, SampleFormat::S16Le), 8192),
        ] {
            // The cycle in the stream's frames, as `process` counts it.
            let cycle = (u64::from(format.sample_rate) * graph_cycle).div_ceil(48_000);
            let limit = queue_limit(&format, cycle);
            let frame = format.bytes_per_frame();
            let mut fifo = Fifo::default();
            fifo.reserve(ring_bytes(&format));
            let ring = (fifo.ring.as_ptr(), fifo.ring.len());
            // Just under the limit, then a piece as long as it.
            fifo.push_silence(0, limit - frame);
            fifo.push_silence(0, limit);
            assert_eq!(
                (fifo.ring.as_ptr(), fifo.ring.len()),
                ring,
                "{format:?} at {graph_cycle} frames a cycle"
            );
        }
    }

    /// A burst larger than the ring grows it, and what was queued keeps its
    /// order across the wrap.
    #[test]
    fn a_burst_larger_than_the_ring_grows_it_in_order() {
        let mut fifo = Fifo::default();
        fifo.reserve(8);
        fifo.push(&[0; 6]);
        let mut out = [0u8; 6];
        fifo.take_into(&mut out);
        // Queued from byte 6 and wrapping: 6, 7 | 0, 1.
        fifo.push(&[1, 2, 3, 4]);
        fifo.push(&[5, 6, 7, 8, 9, 10]);
        assert_eq!(fifo.ring.len(), 16);
        let mut out = [0u8; 10];
        assert_eq!(fifo.take_into(&mut out), 10);
        assert_eq!(out, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        assert_eq!(fifo.take_into(&mut out), 0);
    }

    #[test]
    fn an_underrun_is_padded_with_silence() {
        let mut fifo = fifo_of(&[&[7, 7]]);
        let mut out = [0xAAu8; 6];
        let fill = fill_quantum(&mut fifo, &mut out, 0x80, true);
        assert_eq!(fill, Fill { size: 6, audio: 2 });
        assert_eq!(out, [7, 7, 0x80, 0x80, 0x80, 0x80]);
    }

    /// Draining reports only the audio: the last buffer is not followed by a
    /// quantum of silence the drain would have to wait out.
    #[test]
    fn a_draining_quantum_ends_where_the_audio_does() {
        let mut fifo = fifo_of(&[&[9, 9]]);
        let mut out = [0u8; 6];
        assert_eq!(
            fill_quantum(&mut fifo, &mut out, 0, false),
            Fill { size: 2, audio: 2 }
        );
        assert_eq!(
            fill_quantum(&mut fifo, &mut out, 0, false),
            Fill { size: 0, audio: 0 }
        );
    }

    #[test]
    fn clearing_drops_a_partly_played_chunk() {
        let mut fifo = fifo_of(&[&[1, 2, 3, 4]]);
        let mut out = [0u8; 2];
        fill_quantum(&mut fifo, &mut out, 0, true);
        fifo.clear();
        assert_eq!(fifo.queued, 0);
        fifo.push(&[5, 6]);
        fill_quantum(&mut fifo, &mut out, 0, true);
        assert_eq!(out, [5, 6], "nothing of the cleared chunk survives");
    }

    #[test]
    fn the_graph_decides_how_much_a_cycle_takes() {
        assert_eq!(frames_this_cycle(2048, 1024), 1024);
        assert_eq!(frames_this_cycle(512, 1024), 512, "never past the buffer");
        assert_eq!(frames_this_cycle(2048, 0), 2048, "0 = not said");
    }

    #[test]
    fn the_quantum_is_a_power_of_two_near_twenty_milliseconds() {
        assert_eq!(quantum_frames(48_000), 1024);
        assert_eq!(quantum_frames(44_100), 1024);
        assert_eq!(quantum_frames(8_000), 256);
        assert_eq!(quantum_frames(192_000), 4096);
    }

    #[test]
    fn the_queue_holds_a_hundred_milliseconds_beyond_a_cycle() {
        let format = AudioFormat::new(48_000, 2, SampleFormat::S16Le);
        assert_eq!(queue_limit(&format, 0), 4800 * 4);
        assert_eq!(
            duration_of(queue_limit(&format, 0), &format),
            Duration::from_millis(100)
        );
        // A quantum of 8192 frames is longer than the 100 ms: the queue
        // holds that cycle and the 100 ms on top, or every cycle runs short.
        assert_eq!(queue_limit(&format, 8192), (4800 + 8192) * 4);
        assert!(duration_of(queue_limit(&format, 8192), &format) > Duration::from_millis(270));
    }

    #[test]
    fn channel_positions_follow_the_count() {
        use spa::sys::*;
        assert_eq!(channel_positions(1)[0], SPA_AUDIO_CHANNEL_MONO);
        assert_eq!(
            channel_positions(2)[..3],
            [SPA_AUDIO_CHANNEL_FL, SPA_AUDIO_CHANNEL_FR, 0]
        );
        assert_eq!(channel_positions(6)[3], SPA_AUDIO_CHANNEL_LFE);
        assert_eq!(channel_positions(8)[7], SPA_AUDIO_CHANNEL_SR);
        // Past 7.1 there is no convention: every channel is auxiliary.
        let wide = channel_positions(10);
        assert_eq!(wide[0], SPA_AUDIO_CHANNEL_AUX0);
        assert_eq!(wide[9], SPA_AUDIO_CHANNEL_AUX0 + 9);
        assert_eq!(wide[10], 0, "nothing past the channel count");
    }

    #[test]
    fn silence_is_the_midpoint_of_unsigned_samples() {
        assert_eq!(SampleFormat::U8.silence_byte(), 0x80);
        assert_eq!(SampleFormat::S16Le.silence_byte(), 0);
        assert_eq!(SampleFormat::F32Le.silence_byte(), 0);
    }

    /// The pod is what PipeWire reads the stream's format from; parsing it
    /// back the way the daemon does proves it says what we meant.
    #[test]
    fn the_format_pod_describes_the_stream() {
        let format = AudioFormat::new(44_100, 6, SampleFormat::F32Le);
        let bytes = format_pod(&format).expect("a playable format");
        let pod = spa::pod::Pod::from_bytes(&bytes).expect("a pod");
        let (media_type, media_subtype) =
            spa::param::format_utils::parse_format(pod).expect("a format pod");
        assert_eq!(media_type, spa::param::format::MediaType::Audio);
        assert_eq!(media_subtype, spa::param::format::MediaSubtype::Raw);
        let mut info = spa::param::audio::AudioInfoRaw::new();
        info.parse(pod).expect("raw audio info");
        assert_eq!(info.rate(), 44_100);
        assert_eq!(info.channels(), 6);
        assert_eq!(info.format(), spa::param::audio::AudioFormat::F32LE);
    }

    #[test]
    fn an_unplayable_format_is_refused_before_the_daemon_sees_it() {
        assert!(format_pod(&AudioFormat::new(0, 2, SampleFormat::S16Le)).is_err());
        assert!(format_pod(&AudioFormat::new(48_000, 0, SampleFormat::S16Le)).is_err());
        assert!(format_pod(&AudioFormat::new(48_000, 65, SampleFormat::S16Le)).is_err());
    }

    #[test]
    fn a_pinned_format_pins_every_axis() {
        let caps = pinned_caps(&AudioFormat::new(44_100, 1, SampleFormat::F32Le));
        let pair = caps.preferred().expect("one pair");
        let FormatCaps::AudioRaw(audio) = &pair.format else {
            panic!("raw audio expected, got {:?}", pair.format);
        };
        assert_eq!(audio.sample_rate, CapsValue::Fixed(44_100));
        assert_eq!(audio.channels, CapsValue::Fixed(1));
        assert_eq!(audio.sample_format, CapsValue::Fixed(SampleFormat::F32Le));
    }

    #[test]
    fn an_open_sink_takes_any_rate_and_layout() {
        let caps = open_caps();
        let pair = caps.preferred().expect("one pair");
        let FormatCaps::AudioRaw(audio) = &pair.format else {
            panic!("raw audio expected, got {:?}", pair.format);
        };
        assert_eq!(audio.sample_rate, CapsValue::Any);
        assert_eq!(audio.channels, CapsValue::Any);
        assert!(matches!(&audio.sample_format, CapsValue::List(formats) if formats.len() == 4));
    }
}
