//! ALSA audio capture and playback (fallback).
//!
//! ALSA (Advanced Linux Sound Architecture) provides direct access to audio
//! hardware. This is a fallback for when PipeWire is not available.
//!
//! ## Example
//!
//! ```rust,ignore
//! use parallax::elements::device::alsa::{AlsaSrc, AlsaSink, AlsaFormat};
//!
//! // List available devices
//! let devices = AlsaSrc::enumerate_devices()?;
//! for dev in &devices {
//!     println!("{}: {}", dev.name, dev.description);
//! }
//!
//! // Capture from default device
//! let mic = AlsaSrc::new("default", AlsaFormat::default())?;
//!
//! // Playback to default device
//! let speaker = AlsaSink::new("default", AlsaFormat::default())?;
//! ```

use std::ffi::CString;
use std::os::fd::RawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::task::Poll;
use std::time::Duration;

use alsa::pcm::{Access, Format, HwParams, PCM, State};
use alsa::poll::Flags;
use alsa::{Direction, PollDescriptors, ValueOr};
use tokio::io::Interest;
use tokio::io::unix::{AsyncFd, AsyncFdReadyGuard};

use crate::buffer::{Buffer, MemoryHandle};
use crate::clock::{Clock, ClockFlags, ClockProvider, ClockTime};
use crate::element::{
    AsyncSink, AsyncSource, ConsumeContext, ExecutionHints, ProduceContext, ProduceResult,
};
use crate::error::Result;
use crate::format::{
    AudioFormat, AudioFormatCaps, CapsValue, ElementMediaCaps, FormatCaps, FormatMemoryCap,
    MediaFormat, MemoryCaps, SampleFormat,
};
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::{BufferFlags, Metadata};
use crate::pipeline::EndReason;
use crate::pipeline::flow::FlowStateHandle;
use crate::pipeline::sync::{
    Anchor, Realign, clip_to_segment, frames_at_rate, frames_to_nanos, realign,
};

use super::DeviceError;

/// Check if ALSA is available on this system.
pub fn is_available() -> bool {
    // Try to open the default device
    // Non-blocking: a blocking open of a busy device waits for it.
    PCM::new("default", Direction::Capture, true).is_ok()
        || PCM::new("default", Direction::Playback, true).is_ok()
}

/// Information about an ALSA device.
#[derive(Debug, Clone)]
pub struct AlsaDeviceInfo {
    /// Device name (e.g., "hw:0,0" or "default").
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// Whether this device supports capture.
    pub is_capture: bool,
    /// Whether this device supports playback.
    pub is_playback: bool,
}

/// Enumerate ALSA devices.
pub fn enumerate_devices() -> Result<Vec<AlsaDeviceInfo>> {
    let mut devices = Vec::new();

    // Add default devices
    devices.push(AlsaDeviceInfo {
        name: "default".to_string(),
        description: "Default Audio Device".to_string(),
        is_capture: true,
        is_playback: true,
    });

    // Enumerate hardware devices using hints
    let pcm_cstr = CString::new("pcm").unwrap();
    if let Ok(hints) = alsa::device_name::HintIter::new(None, &pcm_cstr) {
        for hint in hints {
            if let Some(name) = hint.name {
                // Skip null device
                if name == "null" {
                    continue;
                }

                let description = hint.desc.unwrap_or_else(|| name.clone());

                // Determine capabilities from name/description
                let is_capture = !name.contains("playback");
                let is_playback = !name.contains("capture");

                devices.push(AlsaDeviceInfo {
                    name,
                    description,
                    is_capture,
                    is_playback,
                });
            }
        }
    }

    Ok(devices)
}

/// How many underruns one buffer may recover from before giving up.
///
/// A device that keeps underrunning on the same buffer is not going to start
/// working; without a bound the write loop would spin on it forever.
const MAX_UNDERRUN_RETRIES: u32 = 8;

/// ALSA audio format configuration.
#[derive(Debug, Clone)]
pub struct AlsaFormat {
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Number of channels.
    pub channels: u32,
    /// Sample format.
    pub format: SampleFormat,
    /// Buffer size in frames.
    pub buffer_frames: u32,
    /// Period size in frames.
    pub period_frames: u32,
}

impl Default for AlsaFormat {
    fn default() -> Self {
        Self {
            sample_rate: 48000,
            channels: 2,
            format: SampleFormat::S16Le,
            buffer_frames: 4096,
            period_frames: 1024,
        }
    }
}

/// The ALSA format for a sample format: every one has one.
fn to_alsa(format: SampleFormat) -> Format {
    match format {
        SampleFormat::U8 => Format::U8,
        SampleFormat::S16Le => Format::S16LE,
        SampleFormat::S16Be => Format::S16BE,
        SampleFormat::S32Le => Format::S32LE,
        SampleFormat::S32Be => Format::S32BE,
        SampleFormat::F32Le => Format::FloatLE,
        SampleFormat::F32Be => Format::FloatBE,
        SampleFormat::F64Le => Format::Float64LE,
        SampleFormat::F64Be => Format::Float64BE,
    }
}

/// The caps an ALSA device advertises: exactly what it was configured for.
///
/// The device is opened in one fixed rate/channel-count/sample format, so
/// pinning all three is honest — and it is what lets the negotiation solver
/// insert an `audioconvert`/`audioresample` in front of a mismatched upstream
/// (or fail `prepare()` with an actionable message under the default
/// `ConverterPolicy::Deny`) instead of the device rendering noise.
fn alsa_media_caps(format: &AlsaFormat) -> ElementMediaCaps {
    let caps = AudioFormatCaps {
        sample_rate: CapsValue::Fixed(format.sample_rate),
        channels: CapsValue::Fixed(format.channels as u16),
        sample_format: CapsValue::Fixed(format.format),
    };

    ElementMediaCaps::new(vec![FormatMemoryCap::new(
        FormatCaps::AudioRaw(caps),
        MemoryCaps::cpu_only(),
    )])
}

/// ALSA audio capture source.
pub struct AlsaSrc {
    /// The PCM's poll descriptors, registered on the first `produce`.
    /// Declared before `pcm` for the reason `AlsaSink::poll` is.
    poll: Option<PcmPoll>,
    /// PCM device, non-blocking (#571).
    pcm: PCM,
    /// Audio format.
    format: AlsaFormat,
    /// Frame size in bytes.
    frame_size: usize,
    /// Where captured audio goes, a period a slot, sized by the executor's
    /// budget (#571). It used to read into the adapter's arena through
    /// `ctx.output()`, which panicked where there was none (`alsasrc` from
    /// the factory, any `add_async_source`) and whenever downstream held
    /// every slot.
    output: OutputArena,
    /// Where a period goes when downstream holds every slot: read all the
    /// same, so that the device does not overrun, and dropped. Built the
    /// first time, then reused.
    scratch: Vec<u8>,
    /// Flow state handle for downstream backpressure monitoring.
    flow_state: Option<FlowStateHandle>,
    /// Samples dropped due to backpressure.
    samples_dropped: u64,
    /// First ALSA timestamp in nanoseconds (for relative PTS calculation).
    /// i64::MIN indicates "not yet set".
    first_timestamp_nanos: AtomicI64,
    /// Frames read from the device, handed on or dropped: the sample-count
    /// timeline PTS falls back to. A dropped period still took its time to
    /// capture, so it counts.
    frames_captured: u64,
    /// A period was dropped since the last buffer handed on: the next one
    /// says so with `DISCONT`.
    dropped_since_last: bool,
}

impl AlsaSrc {
    /// Create a capture source for the given device.
    pub fn new(device: &str, requested: AlsaFormat) -> Result<Self> {
        // Non-blocking (#571): `readi` answers `EAGAIN` and `produce`
        // waits on the reactor, never in the kernel on a tokio worker.
        let pcm = PCM::new(device, Direction::Capture, true).map_err(|e| {
            if e.errno() == libc::ENOENT {
                DeviceError::NotFound(device.to_string())
            } else if e.errno() == libc::EACCES {
                DeviceError::PermissionDenied(device.to_string())
            } else if e.errno() == libc::EBUSY {
                DeviceError::Busy(device.to_string())
            } else {
                DeviceError::Alsa(e.to_string())
            }
        })?;

        // Configure hardware parameters
        let format;
        {
            let hwp = HwParams::any(&pcm).map_err(|e| DeviceError::Alsa(e.to_string()))?;

            hwp.set_access(Access::RWInterleaved)
                .map_err(|e| DeviceError::Alsa(e.to_string()))?;

            hwp.set_format(to_alsa(requested.format))
                .map_err(|e| DeviceError::Alsa(e.to_string()))?;

            hwp.set_channels(requested.channels)
                .map_err(|e| DeviceError::Alsa(e.to_string()))?;

            hwp.set_rate(requested.sample_rate, ValueOr::Nearest)
                .map_err(|e| DeviceError::Alsa(e.to_string()))?;

            hwp.set_buffer_size(requested.buffer_frames as i64)
                .map_err(|e| DeviceError::Alsa(e.to_string()))?;

            hwp.set_period_size(requested.period_frames as i64, ValueOr::Nearest)
                .map_err(|e| DeviceError::Alsa(e.to_string()))?;

            pcm.hw_params(&hwp)
                .map_err(|e| DeviceError::Alsa(e.to_string()))?;

            // A capture source's rate is just as load-bearing: the timestamps
            // it stamps are derived from it.
            format = accept_granted(device, &requested, granted_format(&hwp, &requested))?;
        }

        // Prepared, not started: `produce` starts it (#571), so a source
        // built well before its pipeline runs does not overrun meanwhile.
        pcm.prepare()
            .map_err(|e| DeviceError::Alsa(e.to_string()))?;

        let frame_size = format.format.bytes_per_sample() * format.channels as usize;

        Ok(Self {
            poll: None,
            pcm,
            format,
            frame_size,
            output: OutputArena::new(defaults::SOURCE_SLOT_COUNT),
            scratch: Vec::new(),
            flow_state: None,
            samples_dropped: 0,
            first_timestamp_nanos: AtomicI64::new(i64::MIN),
            frames_captured: 0,
            dropped_since_last: false,
        })
    }

    /// Get the audio format.
    pub fn format(&self) -> &AlsaFormat {
        &self.format
    }

    /// Enumerate available capture devices.
    pub fn enumerate_devices() -> Result<Vec<AlsaDeviceInfo>> {
        let all = enumerate_devices()?;
        Ok(all.into_iter().filter(|d| d.is_capture).collect())
    }

    /// Set the flow state handle for downstream backpressure monitoring.
    ///
    /// When set, the source will check this handle before producing data.
    /// If downstream signals backpressure (Busy), audio samples will be dropped
    /// to prevent lag buildup.
    pub fn set_flow_state(&mut self, handle: FlowStateHandle) {
        self.flow_state = Some(handle);
    }

    /// How many periods were read and dropped because downstream was
    /// behind (its flow state said so, or it held every buffer).
    pub fn samples_dropped(&self) -> u64 {
        self.samples_dropped
    }

    /// Calculate relative PTS from ALSA timestamp or sample count.
    ///
    /// Tries to use hardware timestamps from ALSA status. Falls back to
    /// calculating PTS from sample count if hardware timestamps aren't available.
    fn calculate_pts(&self) -> ClockTime {
        // Try to get hardware timestamp from ALSA status
        if let Ok(status) = self.pcm.status() {
            let htstamp = status.get_htstamp();
            let current_nanos = htstamp.tv_sec * 1_000_000_000 + htstamp.tv_nsec;

            // Only use hardware timestamp if it's valid (non-zero)
            if current_nanos > 0 {
                // Try to set the first timestamp atomically
                let _ = self.first_timestamp_nanos.compare_exchange(
                    i64::MIN,
                    current_nanos,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                );

                let first_nanos = self.first_timestamp_nanos.load(Ordering::SeqCst);
                let relative_nanos = (current_nanos - first_nanos).max(0) as u64;
                return ClockTime::from_nanos(relative_nanos);
            }
        }

        // Fallback: the PTS of this buffer's first frame, from the frames
        // captured before it.
        let nanos = self.frames_captured * 1_000_000_000 / self.format.sample_rate as u64;
        ClockTime::from_nanos(nanos)
    }

    /// Wait until the device has audio to read (#571).
    async fn wait_for_audio(&mut self) {
        let period = period_of(&self.format);
        let poll = self
            .poll
            .get_or_insert_with(|| PcmPoll::new(&self.pcm, period));
        while poll.fired().await && !poll.ready(&self.pcm, Flags::IN) {}
    }

    /// Bring the device back after a system suspend (#571); see
    /// [`resume_once`]. The stream is started again by `produce`.
    async fn resume(&mut self) -> Result<()> {
        for _ in 0..RESUME_TRIES {
            match resume_once(&self.pcm) {
                Resumed::Yes => return Ok(()),
                Resumed::NotYet => tokio::time::sleep(RESUME_WAIT).await,
                Resumed::Never => break,
            }
        }
        self.pcm
            .prepare()
            .map_err(|e| DeviceError::Alsa(e.to_string()).into())
    }
}

impl AsyncSource for AlsaSrc {
    async fn produce(&mut self, _ctx: &mut ProduceContext<'_>) -> Result<ProduceResult> {
        // A period a buffer: what the device hands over each time it wakes.
        let readable = self.format.period_frames as usize * self.frame_size;
        let mut slot = self.output.try_acquire(readable, "alsasrc")?;
        if slot.is_none() && self.scratch.len() < readable {
            self.scratch.resize(readable, 0);
        }

        let frames_read = loop {
            // A capture stream runs only once started. Prepared and never
            // started it never fills, and the wait below never ends (#571):
            // so the first `produce` starts it, and so does every one after
            // a recovery re-prepared it.
            if self.pcm.state() == State::Prepared {
                self.pcm
                    .start()
                    .map_err(|e| DeviceError::Alsa(e.to_string()))?;
            }
            // Bytes, not `i16`: the device may well be configured for
            // S32/F32/U8, and `io_bytes` converts the byte count to frames
            // through whatever format it actually has (#70). Scoped: `io`
            // borrows the !Sync PCM and must not live across an await.
            let read = {
                let into = match slot.as_mut() {
                    Some(slot) => &mut slot.data_mut()[..readable],
                    None => &mut self.scratch[..readable],
                };
                let io = self.pcm.io_bytes();
                io.readi(into)
            };
            match read {
                Ok(0) => self.wait_for_audio().await,
                Ok(frames) => break frames,
                Err(e) if e.errno() == libc::EAGAIN => self.wait_for_audio().await,
                // An overrun: what the device could not hold is gone. Start
                // again from now.
                Err(e) if e.errno() == libc::EPIPE => {
                    tracing::debug!("alsasrc: overrun, re-preparing the device");
                    self.pcm
                        .prepare()
                        .map_err(|e| DeviceError::Alsa(e.to_string()))?;
                }
                Err(e) if e.errno() == libc::ESTRPIPE => self.resume().await?,
                Err(e) => return Err(DeviceError::Alsa(e.to_string()).into()),
            }
        };

        // Downstream is behind: it holds every slot, or its flow state says
        // so. ALSA is a live source, so dropping samples is better than
        // accumulating lag, and reading them is what keeps the device from
        // overrunning meanwhile. Read into a slot or the scratch buffer and
        // not handed on, so a dropped period costs no allocation (#571).
        let busy = self
            .flow_state
            .as_ref()
            .is_some_and(|flow_state| !flow_state.should_produce());
        let Some(slot) = slot.filter(|_| !busy) else {
            self.samples_dropped += 1;
            // Captured all the same: what follows is that much later.
            self.frames_captured += frames_read as u64;
            self.dropped_since_last = true;
            if let Some(ref flow_state) = self.flow_state {
                flow_state.record_drop();
            }
            if self.samples_dropped == 1 || self.samples_dropped.is_multiple_of(100) {
                tracing::warn!(
                    "ALSA: dropping audio, downstream is behind (total dropped: {})",
                    self.samples_dropped
                );
            }
            return Ok(ProduceResult::WouldBlock);
        };

        // Calculate PTS from ALSA timestamp or sample count
        let mut metadata = Metadata::default();
        metadata.pts = self.calculate_pts();
        metadata.duration =
            ClockTime::from_nanos(frames_to_nanos(frames_read as u64, self.format.sample_rate));
        // What the bytes are, as every decoder says of its own: a sink with
        // an open format (`PipeWireSink`) plays them in it.
        metadata.format = Some(MediaFormat::AudioRaw(AudioFormat {
            sample_rate: self.format.sample_rate,
            channels: self.format.channels as u16,
            sample_format: self.format.format,
        }));
        if std::mem::take(&mut self.dropped_since_last) {
            metadata.flags |= BufferFlags::DISCONT;
        }
        self.frames_captured += frames_read as u64;
        let handle = MemoryHandle::with_len(slot, frames_read * self.frame_size);
        Ok(ProduceResult::OwnBuffer(Buffer::new(handle, metadata)))
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn preferred_buffer_size(&self) -> Option<usize> {
        Some(self.format.period_frames as usize * self.frame_size)
    }

    fn output_media_caps(&self) -> ElementMediaCaps {
        alsa_media_caps(&self.format)
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::io_bound()
    }
}

/// How many times a suspended device is asked to resume, [`RESUME_WAIT`]
/// apart, before it is re-prepared instead.
const RESUME_TRIES: u32 = 50;

/// How long a suspended device that is still waking up is given before it
/// is asked again.
const RESUME_WAIT: Duration = Duration::from_millis(100);

/// One period of `format`, at least a millisecond.
fn period_of(format: &AlsaFormat) -> Duration {
    Duration::from_nanos(frames_to_nanos(
        u64::from(format.period_frames),
        format.sample_rate,
    ))
    .max(Duration::from_millis(1))
}

/// What one `snd_pcm_resume` said.
#[derive(Debug, PartialEq, Eq)]
enum Resumed {
    /// The device carries on where it stopped.
    Yes,
    /// Still waking up: ask again.
    NotYet,
    /// It cannot resume (no driver support, or something else went wrong):
    /// re-prepare it.
    Never,
}

/// Ask a device suspended with the system (`ESTRPIPE`) to resume (#571).
///
/// What `snd_pcm_recover` does, minus its sleep: a device still waking up
/// answers `EAGAIN`, and the caller waits before asking again, on a timer
/// rather than a worker.
fn resume_once(pcm: &PCM) -> Resumed {
    match pcm.resume() {
        Ok(()) => Resumed::Yes,
        Err(e) if e.errno() == libc::EAGAIN => Resumed::NotYet,
        Err(_) => Resumed::Never,
    }
}

/// A PCM's poll descriptors on the tokio reactor (#571).
///
/// Both elements open their PCM non-blocking, so a read or write that
/// cannot go ahead answers `EAGAIN` and the task waits here, off the
/// worker. What a descriptor firing means is the PCM's to say: a plugin
/// may poll a descriptor of its own for an event of its own (the PipeWire
/// plugin's is an eventfd that turns readable, for playback too). So each
/// descriptor is registered for the events ALSA names for it, and
/// `snd_pcm_poll_descriptors_revents` reads what fired.
struct PcmPoll {
    /// One per descriptor, `None` where registering failed.
    fds: Vec<Option<AsyncFd<RawFd>>>,
    /// The descriptors as ALSA filled them; `revents` is what the last
    /// wait saw.
    polls: Vec<libc::pollfd>,
    /// The longest a wait lasts before its caller tries again anyway: a
    /// descriptor that never fires costs a retry a period, not the stream.
    bound: Duration,
}

impl PcmPoll {
    /// Register `pcm`'s descriptors with the current runtime's reactor.
    ///
    /// The owner keeps this ahead of its PCM in declaration order, so
    /// these registrations leave the reactor before the PCM closes the
    /// descriptors they name.
    fn new(pcm: &PCM, bound: Duration) -> Self {
        let polls = PollDescriptors::get(pcm).unwrap_or_else(|e| {
            tracing::warn!("alsa: no poll descriptors ({e}); waits fall back to a timer");
            Vec::new()
        });
        let fds = polls
            .iter()
            .map(|poll| {
                let interest = match (poll.events & libc::POLLIN, poll.events & libc::POLLOUT) {
                    (0, 0) => return None,
                    (0, _) => Interest::WRITABLE,
                    (_, 0) => Interest::READABLE,
                    _ => Interest::READABLE | Interest::WRITABLE,
                };
                // SAFETY: the descriptor is the PCM's own, open for as long
                // as the PCM is, and the PCM outlives this registration
                // (see above).
                match unsafe { AsyncFd::register_with_interest(poll.fd, interest) } {
                    Ok(fd) => Some(fd),
                    Err(e) => {
                        tracing::warn!("alsa: poll descriptor {} not registered: {e}", poll.fd);
                        None
                    }
                }
            })
            .collect();
        Self { fds, polls, bound }
    }

    /// Wait until a descriptor fires, or for the bound. True when one
    /// fired; what it saw is in `polls`, its readiness cleared.
    async fn fired(&mut self) -> bool {
        let Self { fds, polls, bound } = self;
        let fired = std::future::poll_fn(|cx| {
            let mut any = false;
            for (fd, poll) in fds.iter().zip(polls.iter_mut()) {
                poll.revents = 0;
                let Some(fd) = fd else { continue };
                if poll.events & libc::POLLIN != 0 {
                    poll.revents |= seen(fd.poll_read_ready(cx));
                }
                if poll.events & libc::POLLOUT != 0 {
                    poll.revents |= seen(fd.poll_write_ready(cx));
                }
                any |= poll.revents != 0;
            }
            if any { Poll::Ready(()) } else { Poll::Pending }
        });
        tokio::time::timeout(*bound, fired).await.is_ok()
    }

    /// Whether what fired lets `pcm` go ahead (`want` is `Flags::OUT` for
    /// playback, `Flags::IN` for capture), or reports an error its next
    /// read or write will name. A PCM that cannot say is taken to mean
    /// yes: the caller tries, and `EAGAIN` brings it back.
    fn ready(&self, pcm: &PCM, want: Flags) -> bool {
        PollDescriptors::revents(pcm, &self.polls).map_or(true, |got| {
            got.intersects(want | Flags::ERR | Flags::HUP | Flags::NVAL)
        })
    }
}

/// What a readiness poll saw, as `poll(2)` would say it, the readiness
/// cleared: what has been seen is not waited for again.
fn seen(ready: Poll<std::io::Result<AsyncFdReadyGuard<'_, RawFd>>>) -> libc::c_short {
    match ready {
        Poll::Pending => 0,
        Poll::Ready(Err(_)) => libc::POLLERR,
        Poll::Ready(Ok(mut guard)) => {
            let ready = guard.ready();
            guard.clear_ready();
            revents_of(ready)
        }
    }
}

/// tokio's readiness as `poll(2)` revents.
fn revents_of(ready: tokio::io::Ready) -> libc::c_short {
    let mut revents = 0;
    if ready.is_readable() {
        revents |= libc::POLLIN;
    }
    if ready.is_writable() {
        revents |= libc::POLLOUT;
    }
    if ready.is_error() {
        revents |= libc::POLLERR;
    }
    if ready.is_read_closed() || ready.is_write_closed() {
        revents |= libc::POLLHUP;
    }
    revents
}

/// ALSA audio playback sink.
pub struct AlsaSink {
    /// The PCM's poll descriptors, registered with the tokio reactor once
    /// and kept — a fresh `AsyncFd` per buffer cost an allocation plus two
    /// epoll_ctl syscalls per audio buffer (#142). Built the first time the
    /// device is full, so construction stays runtime-independent.
    ///
    /// Declared BEFORE `pcm`: fields drop in declaration order, and the
    /// registration has to leave the reactor while the descriptor it names
    /// is still the PCM's. Below it, `snd_pcm_close` ran first and the
    /// `AsyncFd` then deregistered a number the kernel could already have
    /// reissued.
    poll: Option<PcmPoll>,
    /// PCM device, non-blocking (#571).
    pcm: PCM,
    /// Audio format.
    format: AlsaFormat,
    /// Frame size in bytes.
    frame_size: usize,
    /// Clock provider for automatic pipeline clock selection.
    clock_provider: AlsaSinkClockProvider,
    /// Frames handed to the device so far.
    written_frames: u64,
    /// Whether the hardware supports `snd_pcm_pause` (queried at setup).
    can_pause: bool,
    /// Whether the device is currently paused via `snd_pcm_pause`.
    dev_paused: bool,
    /// Device playback position, shared with the clock.
    position: Arc<AlsaPosition>,
    /// The Time segment currently playing (#265). This sink used to be
    /// entirely PTS-blind — `consume` read `ctx.input()` and nothing else —
    /// so out-of-segment audio was played in full and no mapping from stream
    /// time to the clock it *provides* ever existed.
    segment: Option<crate::event::SegmentEvent>,
    /// Frames dropped for falling outside the segment, for observability.
    clipped_frames: u64,
    /// The rate this sink last announced it could not play at (#280), so the
    /// bus message and the log line happen once per change rather than once
    /// per buffer.
    announced_rate: f64,
    /// Running time the next sample written is due at. `NONE` until the
    /// first buffer of a generation has been placed.
    expected_rt: ClockTime,
    /// Whether to fill a gap in the stream with silence; see
    /// [`with_gap_fill`](Self::with_gap_fill).
    gap_fill: bool,
    /// The largest gap worth papering over before re-anchoring instead.
    max_gap: Duration,
    /// Reusable silence, so a gap costs no allocation.
    silence: Vec<u8>,
    /// This sink's part of the per-generation anchor handshake (#265) — as
    /// the clock provider it is normally the master, so `settle` publishes
    /// the origin rather than waiting for one.
    anchor: crate::pipeline::AnchorGate,
}

/// Clock provider wrapper for AlsaSink.
///
/// This is needed because `alsa::PCM` contains raw pointers and is `!Sync`,
/// so AlsaSink can't implement `ClockProvider` directly. Instead, we create
/// an `AlsaClock` at construction time (which only needs the sample rate)
/// and wrap it in this `Sync`-safe provider.
struct AlsaSinkClockProvider {
    clock: Arc<AlsaClock>,
}

impl ClockProvider for AlsaSinkClockProvider {
    fn provide_clock(&self) -> Option<Arc<dyn Clock>> {
        Some(self.clock.clone())
    }

    fn clock_priority(&self) -> u32 {
        150 // Hardware audio clock
    }
}

/// What the device granted, against what was asked for.
///
/// ALSA's `set_rate` is called with [`ValueOr::Nearest`], which means the
/// driver **substitutes** the closest rate it can do rather than refusing —
/// and says nothing. Everything downstream then runs on a rate the hardware
/// is not using: the pinned caps, the declared latency, `frames_to_nanos`,
/// and `AlsaPosition`, which *is* the master clock. A 44.1 kHz stream on a
/// 48 kHz-only device would play fast and drift, with no error anywhere.
///
/// So the granted values are read back and reconciled. Buffer and period
/// sizes are advisory — a driver rounding them is normal and harmless once
/// the real numbers are the ones stored — but a rate the caller did not ask
/// for changes the pitch and the clock, and that is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Granted {
    /// The device took what was asked for.
    AsRequested,
    /// The device rounded the buffering; the granted numbers are the truth.
    Rounded,
    /// The device substituted a rate. Playing anyway would be wrong.
    WrongRate {
        /// What was asked for, in Hz.
        wanted: u32,
        /// What the device would give, in Hz.
        got: u32,
    },
}

/// Compare what a device granted with what was asked for.
pub(crate) fn reconcile(requested: &AlsaFormat, granted: &AlsaFormat) -> Granted {
    if requested.sample_rate != granted.sample_rate {
        return Granted::WrongRate {
            wanted: requested.sample_rate,
            got: granted.sample_rate,
        };
    }
    if requested.buffer_frames != granted.buffer_frames
        || requested.period_frames != granted.period_frames
    {
        return Granted::Rounded;
    }
    Granted::AsRequested
}

/// Read back what the driver actually committed to.
fn granted_format(hwp: &HwParams<'_>, requested: &AlsaFormat) -> AlsaFormat {
    AlsaFormat {
        sample_rate: hwp.get_rate().unwrap_or(requested.sample_rate),
        channels: hwp.get_channels().unwrap_or(requested.channels),
        format: requested.format,
        buffer_frames: hwp
            .get_buffer_size()
            .map(|frames| frames as u32)
            .unwrap_or(requested.buffer_frames),
        period_frames: hwp
            .get_period_size()
            .map(|frames| frames as u32)
            .unwrap_or(requested.period_frames),
    }
}

/// Apply the reconciliation, or explain the refusal.
fn accept_granted(device: &str, requested: &AlsaFormat, granted: AlsaFormat) -> Result<AlsaFormat> {
    match reconcile(requested, &granted) {
        Granted::WrongRate { wanted, got } => Err(DeviceError::FormatNotSupported(format!(
            "{device} cannot play {wanted} Hz — it offers {got} Hz, and \
             playing {wanted} Hz samples at {got} Hz would change the pitch \
             and the clock this sink provides. Resample upstream."
        ))
        .into()),
        Granted::Rounded => {
            tracing::info!(
                "{device}: buffering rounded to {} frames ({} per period), \
                 from {}/{} — declared latency follows the device",
                granted.buffer_frames,
                granted.period_frames,
                requested.buffer_frames,
                requested.period_frames
            );
            Ok(granted)
        }
        Granted::AsRequested => Ok(granted),
    }
}

impl AlsaSink {
    /// Create a playback sink for the given device.
    pub fn new(device: &str, requested: AlsaFormat) -> Result<Self> {
        // Non-blocking (#571): a full device answers `EAGAIN` and
        // `write_all` waits on the reactor, never in the kernel on a tokio
        // worker.
        let pcm = PCM::new(device, Direction::Playback, true).map_err(|e| {
            if e.errno() == libc::ENOENT {
                DeviceError::NotFound(device.to_string())
            } else if e.errno() == libc::EACCES {
                DeviceError::PermissionDenied(device.to_string())
            } else if e.errno() == libc::EBUSY {
                DeviceError::Busy(device.to_string())
            } else {
                DeviceError::Alsa(e.to_string())
            }
        })?;

        // Configure hardware parameters
        let can_pause;
        let format;
        {
            let hwp = HwParams::any(&pcm).map_err(|e| DeviceError::Alsa(e.to_string()))?;

            hwp.set_access(Access::RWInterleaved)
                .map_err(|e| DeviceError::Alsa(e.to_string()))?;

            hwp.set_format(to_alsa(requested.format))
                .map_err(|e| DeviceError::Alsa(e.to_string()))?;

            hwp.set_channels(requested.channels)
                .map_err(|e| DeviceError::Alsa(e.to_string()))?;

            hwp.set_rate(requested.sample_rate, ValueOr::Nearest)
                .map_err(|e| DeviceError::Alsa(e.to_string()))?;

            hwp.set_buffer_size(requested.buffer_frames as i64)
                .map_err(|e| DeviceError::Alsa(e.to_string()))?;

            hwp.set_period_size(requested.period_frames as i64, ValueOr::Nearest)
                .map_err(|e| DeviceError::Alsa(e.to_string()))?;

            pcm.hw_params(&hwp)
                .map_err(|e| DeviceError::Alsa(e.to_string()))?;

            // What the driver committed to, which is not always what it was
            // asked for — see `reconcile`.
            format = accept_granted(device, &requested, granted_format(&hwp, &requested))?;
            can_pause = hwp.can_pause();
        }

        // Prepare for playback
        pcm.prepare()
            .map_err(|e| DeviceError::Alsa(e.to_string()))?;

        let frame_size = format.format.bytes_per_sample() * format.channels as usize;

        let position = Arc::new(AlsaPosition::new(format.sample_rate));
        let clock_provider = AlsaSinkClockProvider {
            clock: Arc::new(AlsaClock::from_position(Arc::clone(&position))),
        };

        Ok(Self {
            pcm,
            format,
            frame_size,
            clock_provider,
            written_frames: 0,
            can_pause,
            dev_paused: false,
            poll: None,
            position,
            segment: None,
            announced_rate: 1.0,
            clipped_frames: 0,
            expected_rt: ClockTime::NONE,
            gap_fill: true,
            max_gap: Duration::from_secs(1),
            silence: Vec::new(),
            anchor: crate::pipeline::AnchorGate::default(),
        })
    }

    /// The device playback position this sink publishes.
    ///
    /// Clone it before `start()` if you want to observe playback progress from
    /// outside the pipeline — the sink itself moves into its executor task.
    pub fn position(&self) -> Arc<AlsaPosition> {
        Arc::clone(&self.position)
    }

    /// Say once, on the bus and in the log, that playback is muted because
    /// the rate is not 1 (#280) — or that it is audible again.
    ///
    /// Once per *change*: `consume` runs per buffer, and a warning per buffer
    /// is a warning nobody reads.
    fn announce_rate(&mut self, ctx: &ConsumeContext<'_>, rate: f64) {
        if rate == self.announced_rate {
            return;
        }
        self.announced_rate = rate;
        let message = if rate == 1.0 {
            "alsasink: playing at 1x again; audio is audible".to_string()
        } else {
            format!(
                "alsasink: playing at {rate}x — audio is muted (silence is written at the \
                 running-time rate so the clock stays true); this sink plays at the hardware \
                 rate and has no pitch-preserving time-stretch"
            )
        };
        tracing::info!("{message}");
        if let Some(bus) = ctx.bus() {
            bus.post_warning(message, None);
        }
    }

    /// Whether a gap in the incoming stream is filled with silence (default
    /// on).
    ///
    /// This sink's clock is its own write cursor, so a lost packet moves the
    /// content without moving the clock and every branch pacing against that
    /// clock drifts by the gap. Filling it keeps the two in step. Turn it off
    /// for a capture pipeline that would rather hear the join than a pause —
    /// the timeline then belongs to whatever arrives.
    pub fn with_gap_fill(mut self, fill: bool) -> Self {
        self.gap_fill = fill;
        self
    }

    /// The largest gap worth filling before re-anchoring instead (default
    /// 1 s), so a bogus timestamp cannot talk the sink into writing minutes
    /// of silence.
    pub fn with_max_gap(mut self, max_gap: Duration) -> Self {
        self.max_gap = max_gap;
        self
    }

    /// Publish how far the device has actually got.
    ///
    /// `snd_pcm_delay` is the frames still queued ahead of the write pointer,
    /// so written-minus-delay is what has been *played*. A failed query leaves
    /// the last position standing rather than guessing.
    fn publish_position(&self) {
        let Ok(delay) = self.pcm.delay() else {
            return;
        };
        let queued = delay.max(0) as u64;
        self.position.update(
            self.written_frames.saturating_sub(queued),
            std::time::Instant::now(),
        );
    }

    /// Discard whatever the device still holds and reconcile the frame
    /// accounting the master clock is built on.
    ///
    /// One primitive for every discontinuity, so the clock arithmetic lives
    /// in exactly one place (see [`rebase_written`]):
    /// - flush-seek (`count_as_played = false`): the queued frames belong to
    ///   the abandoned stream position — *cancel* them, so the published
    ///   position stays where playback actually got to, with no jump;
    /// - underrun recovery (`count_as_played = true`): the queued frames are
    ///   lost but stream time must move past them — *skip* them, publishing
    ///   the advance in one deliberate step instead of letting the
    ///   interpolation clamp absorb a mystery jump.
    fn discard_queued(&mut self, count_as_played: bool) {
        // In an XRUN the delay query fails; treat that as nothing queued —
        // the device already discarded its buffer on its own.
        let queued = self.pcm.delay().map(|d| d.max(0) as u64).unwrap_or(0);
        let _ = self.pcm.drop();
        let _ = self.pcm.prepare();
        // snd_pcm_drop leaves any pause state behind with the stream.
        self.dev_paused = false;
        self.written_frames = rebase_written(self.written_frames, queued, count_as_played);
        self.position
            .update(self.written_frames, std::time::Instant::now());
        if !count_as_played {
            // A flush: the device is stopped and empty until fresh audio
            // arrives, which may be a while. Hold the clock at what was
            // actually heard rather than interpolating through the gap —
            // otherwise up to MAX_INTERPOLATION of phantom playback lands in
            // the base the next anchor is taken against.
            self.position.stall();
            // Restart real playback after an EOS-released clock.
            self.position.unrelease();
        }
    }

    /// Get the audio format.
    pub fn format(&self) -> &AlsaFormat {
        &self.format
    }

    /// Enumerate available playback devices.
    pub fn enumerate_devices() -> Result<Vec<AlsaDeviceInfo>> {
        let all = enumerate_devices()?;
        Ok(all.into_iter().filter(|d| d.is_playback).collect())
    }

    /// Wait until the device has room (#571).
    async fn wait_for_room(&mut self) {
        // A stream starts with its first write, unless a configuration
        // asks for more first. Full and never started, it would never
        // make room.
        if self.pcm.state() == State::Prepared {
            let _ = self.pcm.start();
        }
        let period = period_of(&self.format);
        let poll = self
            .poll
            .get_or_insert_with(|| PcmPoll::new(&self.pcm, period));
        while poll.fired().await && !poll.ready(&self.pcm, Flags::OUT) {}
    }

    /// Bring the device back after a system suspend (#571); see
    /// [`resume_once`]. A device that cannot resume starts again.
    async fn resume(&mut self) -> Result<()> {
        for _ in 0..RESUME_TRIES {
            match resume_once(&self.pcm) {
                Resumed::Yes => return Ok(()),
                Resumed::NotYet => tokio::time::sleep(RESUME_WAIT).await,
                Resumed::Never => break,
            }
        }
        self.restart_after_suspend()
    }

    /// A device that did not resume lost what it held, which is skipped as
    /// an underrun's is, and is re-prepared.
    ///
    /// `discard_queued` prepares the device but cannot fail, as a flush must
    /// not. Here a device that will not prepare is gone, and the next write
    /// would answer `ESTRPIPE` again, so the state is checked: an error ends
    /// the run instead of resuming in five-second rounds for ever.
    fn restart_after_suspend(&mut self) -> Result<()> {
        self.discard_queued(true);
        match self.pcm.state() {
            State::Prepared => Ok(()),
            state => Err(DeviceError::Alsa(format!(
                "the device neither resumed nor re-prepared after a system suspend \
                 (it is {state:?})"
            ))
            .into()),
        }
    }

    /// Wait until the device has played what it holds, so that closing it
    /// does not cut the end of the stream (#571).
    ///
    /// The EOS event used to `snd_pcm_drain`, which blocked the worker for
    /// up to a device buffer. A non-blocking PCM's drain answers `EAGAIN`
    /// and leaves the waiting to its caller, and the PipeWire plugin's
    /// drain blocks whatever the mode, so this sleeps through what
    /// `snd_pcm_delay` says is still queued instead: at most a device
    /// buffer and a period, and the executor's `finish_timeout` bounds it
    /// too.
    async fn play_out(&mut self) {
        let rate = self.format.sample_rate;
        let mut left = Duration::from_nanos(frames_to_nanos(
            u64::from(self.format.buffer_frames) + u64::from(self.format.period_frames),
            rate,
        ));
        loop {
            let queued = self.pcm.delay().map_or(0, |d| d.max(0) as u64);
            match self.pcm.state() {
                State::Running if queued > 0 => {}
                // Written but never started: a configuration's start
                // threshold was not reached. Start it, or it plays nothing.
                State::Prepared if queued > 0 => {
                    let _ = self.pcm.start();
                }
                _ => return,
            }
            let step = Duration::from_nanos(frames_to_nanos(queued, rate)).min(left);
            if step.is_zero() {
                return;
            }
            tokio::time::sleep(step).await;
            left -= step;
        }
    }

    /// Create a clock reading this device's playback position.
    ///
    /// The same clock `select_clock` picks up automatically; this is for
    /// callers that want to read it directly.
    pub fn create_clock(&self) -> AlsaClock {
        AlsaClock::from_position(Arc::clone(&self.position))
    }
}

/// What `written_frames` becomes after discarding `queued` device frames.
///
/// Cancelled content (flush) is subtracted so the played count — and with it
/// the master clock — continues from what was actually heard; skipped content
/// (underrun, unpausable-hardware pause) stands, so stream time steps over
/// the gap. Free function so the arithmetic unit-tests without a sound card.
fn rebase_written(written: u64, queued: u64, count_as_played: bool) -> u64 {
    if count_as_played {
        written
    } else {
        written.saturating_sub(queued)
    }
}

/// How far the clock may extrapolate past its last position report.
///
/// Between two `writei` calls nothing updates the position, so the clock
/// interpolates with elapsed wall time to stay smooth. That is only honest for
/// about a period; beyond it the device may have stopped, and a clock that
/// kept running would drift away from the audio actually being heard.
const MAX_INTERPOLATION: Duration = Duration::from_millis(100);

/// The device's playback position, shared between the sink and its clock.
///
/// `alsa::PCM` holds raw pointers and is `!Sync`, so the clock cannot hold the
/// handle (that is why `AlsaSinkClockProvider` exists at all). Instead the
/// sink publishes how many frames the device has actually consumed each time it
/// writes, and the clock reads that — a pair of atomics across the gap rather
/// than a shared handle.
///
/// All arithmetic here is plain integers over an injected `Instant`, so the
/// behaviour under underrun and stall is unit-testable without a sound card.
#[derive(Debug)]
pub struct AlsaPosition {
    /// Frames the device reports as played.
    frames_played: AtomicU64,
    /// Nanoseconds since `epoch` when that count was published, plus one.
    ///
    /// Zero means "no report yet", which is not the same as "reported zero at
    /// the epoch": without the distinction a device that has never played a
    /// sample would interpolate a full window off its start and hand
    /// `PipelineClock::start` a non-zero base time.
    updated_at_nanos: AtomicU64,
    /// Highest time ever reported, so the clock cannot run backwards.
    last_reported_nanos: AtomicU64,
    /// Reference instant for the two nanosecond fields above.
    epoch: std::time::Instant,
    /// Configured sample rate, for frames → time.
    sample_rate: u32,
    /// Nanoseconds since `epoch` when the stream ended, plus one (0 = live).
    ///
    /// After release the clock continues at wall rate from where the device
    /// left off. The stream *ending* is not a stall: paced sinks on other
    /// branches still need time to advance to present their tail, and a
    /// frozen master clock would park them forever.
    released_at_nanos: AtomicU64,
    /// The derived playback time captured at release.
    released_base_nanos: AtomicU64,
    /// Whether the device is stopped and holds nothing (a flush).
    ///
    /// While set, [`now_at`](Self::now_at) reports the last published
    /// position instead of interpolating with wall time. The interpolation
    /// exists so the clock stays smooth *between* writes; across a seek the
    /// device genuinely is not playing, and letting it run would fold up to
    /// `MAX_INTERPOLATION` of playback that never happened into the base a
    /// sink anchors from. Cleared by the next `update`.
    stalled: std::sync::atomic::AtomicBool,
    /// The playback time captured at pause, plus one (0 = live).
    ///
    /// While frozen the clock reports exactly this value: a paused device
    /// consumes nothing, so its clock must hold still — that is what makes
    /// `PausableClock`'s pause-span fold match reality instead of absorbing
    /// seconds of queued audio the card kept playing (#156).
    frozen_nanos: AtomicU64,
}

impl AlsaPosition {
    /// A position that has not seen any playback yet.
    pub fn new(sample_rate: u32) -> Self {
        Self {
            frames_played: AtomicU64::new(0),
            updated_at_nanos: AtomicU64::new(0),
            last_reported_nanos: AtomicU64::new(0),
            epoch: std::time::Instant::now(),
            sample_rate: sample_rate.max(1),
            released_at_nanos: AtomicU64::new(0),
            released_base_nanos: AtomicU64::new(0),
            stalled: std::sync::atomic::AtomicBool::new(false),
            frozen_nanos: AtomicU64::new(0),
        }
    }

    /// Pause: pin the clock to the playback time as of `at`.
    ///
    /// Idempotent — the first freeze wins, so repeated Pause events cannot
    /// creep the pinned value forward by interpolation.
    pub fn freeze(&self, at: std::time::Instant) {
        let now = self.now_at(at).nanos();
        let _ = self.frozen_nanos.compare_exchange(
            0,
            now.saturating_add(1),
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    /// Resume: let the clock run again from where it was pinned.
    ///
    /// Re-publishes the current frame count at `at`, so interpolation
    /// restarts from the resume instant instead of counting the paused wall
    /// span as elapsed playback.
    pub fn unfreeze(&self, at: std::time::Instant) {
        self.update(self.frames_played(), at);
        self.frozen_nanos.store(0, Ordering::Release);
    }

    /// End-of-stream: freeze the device-derived time base and continue at
    /// wall rate from it. Idempotent — the first release wins.
    pub fn release(&self, at: std::time::Instant) {
        // Capture the base *before* claiming the flag, so the winning value
        // is computed from live-device time. The claim decides idempotency;
        // a reader racing between claim and base-store sees base 0, and the
        // monotonic fetch_max in `now_at` absorbs it — `now_at` here has
        // already pushed `last_reported_nanos` to at least `base`.
        let base = self.now_at(at).nanos();
        let at_nanos =
            (at.saturating_duration_since(self.epoch).as_nanos() as u64).saturating_add(1);
        if self
            .released_at_nanos
            .compare_exchange(0, at_nanos, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.released_base_nanos.store(base, Ordering::Release);
        }
    }

    /// The device stopped and holds nothing: hold the clock still rather
    /// than interpolating over a gap it is not playing through (#265).
    ///
    /// Cleared by the next [`update`](Self::update).
    pub fn stall(&self) {
        self.stalled.store(true, Ordering::Release);
    }

    /// Undo [`release`](Self::release), so a device that is playing again
    /// drives the clock again.
    ///
    /// `release` is a one-shot latch — after EOS the clock free-runs at wall
    /// rate so other paced branches can present their tail. A seek *after*
    /// EOS (looping, scrubbing back from the end) restarts real playback,
    /// and without this the master clock would stay wall-rate forever.
    pub fn unrelease(&self) {
        self.released_at_nanos.store(0, Ordering::Release);
        self.released_base_nanos.store(0, Ordering::Release);
    }

    /// Publish a new device position, observed at `at`.
    pub fn update(&self, frames_played: u64, at: std::time::Instant) {
        self.stalled.store(false, Ordering::Release);
        self.frames_played.store(frames_played, Ordering::Release);
        self.updated_at_nanos.store(
            (at.saturating_duration_since(self.epoch).as_nanos() as u64).saturating_add(1),
            Ordering::Release,
        );
    }

    /// The device's playback time as of `at`.
    ///
    /// Between reports this interpolates with elapsed wall time, capped at
    /// `MAX_INTERPOLATION` so a stalled device stops the clock rather than
    /// letting it run away. The result never decreases: an underrun makes the
    /// reported position jump, and a clock that went backwards would send every
    /// PTS-paced sink into an unrecoverable drop loop.
    pub fn now_at(&self, at: std::time::Instant) -> ClockTime {
        // A frozen (paused) clock holds still: the device is consuming
        // nothing, and time that passes here must not count as playback.
        if let Some(frozen) = self.frozen_nanos.load(Ordering::Acquire).checked_sub(1) {
            let previous = self.last_reported_nanos.fetch_max(frozen, Ordering::AcqRel);
            return ClockTime::from_nanos(frozen.max(previous));
        }

        // A released clock runs at wall rate from the point playback ended.
        if let Some(released_at) = self
            .released_at_nanos
            .load(Ordering::Acquire)
            .checked_sub(1)
        {
            let base = self.released_base_nanos.load(Ordering::Acquire);
            let now_nanos = at.saturating_duration_since(self.epoch).as_nanos() as u64;
            let time = base.saturating_add(now_nanos.saturating_sub(released_at));
            let previous = self.last_reported_nanos.fetch_max(time, Ordering::AcqRel);
            return ClockTime::from_nanos(time.max(previous));
        }

        let frames = self.frames_played.load(Ordering::Acquire);
        if self.stalled.load(Ordering::Acquire) {
            let played = frames
                .saturating_mul(1_000_000_000)
                .checked_div(self.sample_rate as u64)
                .unwrap_or(0);
            let previous = self.last_reported_nanos.fetch_max(played, Ordering::AcqRel);
            return ClockTime::from_nanos(played.max(previous));
        }
        let Some(updated_at) = self.updated_at_nanos.load(Ordering::Acquire).checked_sub(1) else {
            // Nothing has played yet. Report zero rather than interpolating
            // off the epoch — see `updated_at_nanos`.
            return ClockTime::ZERO;
        };

        let played_nanos = frames
            .saturating_mul(1_000_000_000)
            .checked_div(self.sample_rate as u64)
            .unwrap_or(0);

        let now_nanos = at.saturating_duration_since(self.epoch).as_nanos() as u64;
        let since_update = now_nanos.saturating_sub(updated_at);
        let interpolated =
            played_nanos.saturating_add(since_update.min(MAX_INTERPOLATION.as_nanos() as u64));

        // fetch_max, not a load-then-store: two threads may read the clock at
        // once, and the loser must not publish a stale maximum.
        let previous = self
            .last_reported_nanos
            .fetch_max(interpolated, Ordering::AcqRel);
        ClockTime::from_nanos(interpolated.max(previous))
    }

    /// Frames the device has reported playing.
    pub fn frames_played(&self) -> u64 {
        self.frames_played.load(Ordering::Acquire)
    }
}

/// Clock implementation based on ALSA audio hardware timing.
///
/// The time base is what the *device* has consumed — frames written minus
/// `snd_pcm_delay`, converted at the configured sample rate — not wall time.
/// That is what makes it usable as the A/V master clock: when the sound card
/// runs slightly fast or slow, or stalls, video paced against this clock
/// follows the audio rather than drifting away from it.
///
/// Until #67 this was `Instant::elapsed()` wearing a `HARDWARE` badge.
///
/// Priority: 150 (hardware audio clock, preferred over software clocks)
pub struct AlsaClock {
    position: Arc<AlsaPosition>,
}

impl AlsaClock {
    /// Create a clock with its own, unbound position.
    ///
    /// Nothing updates the returned clock, so it reads zero forever — useful
    /// for tests and for callers that only want the trait object's shape.
    /// [`AlsaSink`] builds a bound one, which is what `select_clock` picks up.
    pub fn new(sample_rate: u32) -> Self {
        Self::from_position(Arc::new(AlsaPosition::new(sample_rate)))
    }

    /// Create a clock reading the given device position.
    pub fn from_position(position: Arc<AlsaPosition>) -> Self {
        Self { position }
    }

    /// The position cell this clock reads.
    pub fn position(&self) -> &Arc<AlsaPosition> {
        &self.position
    }
}

impl Clock for AlsaClock {
    fn now(&self) -> ClockTime {
        self.position.now_at(std::time::Instant::now())
    }

    fn flags(&self) -> ClockFlags {
        // ALSA provides a hardware-based clock that can be master
        ClockFlags::CAN_BE_MASTER | ClockFlags::HARDWARE
    }

    fn resolution(&self) -> u64 {
        // Resolution is one sample period: 1/sample_rate seconds
        // At 48kHz, this is ~20.8 microseconds (20833 nanoseconds)
        1_000_000_000u64 / self.position.sample_rate as u64
    }

    fn name(&self) -> &str {
        "alsa-audio-clock"
    }
}

impl AlsaSink {
    /// Hand `data` to the device, all of it, retrying around underruns.
    ///
    /// Extracted from `consume` so silence and payload go through one path
    /// (#265): the frame accounting the master clock is built on has to
    /// count both, or inserting silence would move the audio without moving
    /// the clock.
    async fn write_all(&mut self, data: &[u8]) -> Result<()> {
        // Bytes, not `i16`. `io_bytes()` converts the byte count to frames
        // through the PCM's *configured* format, so one path serves S16, S32,
        // F32 and U8 alike — and there is no `from_raw_parts` on a buffer slice
        // whose alignment we do not control. `io_i16()` used to be hard-coded
        // here, which meant any other configured format simply errored on
        // every buffer (#70).
        // `writei` can write fewer frames than asked for. The remainder used to
        // be silently discarded, which drops audio and makes the frame
        // accounting the clock depends on wrong.
        let wanted = data.len();
        let mut written = 0usize;
        let mut underruns = 0u32;

        while written < wanted {
            // Scoped: `io` borrows the !Sync PCM, so it must not live
            // across the awaits below or the consume future stops being
            // Send. `io_bytes()` is a pointer wrap, not a syscall.
            let write_result = {
                let io = self.pcm.io_bytes();
                io.writei(&data[written..wanted])
            };
            match write_result {
                // The device is full: wait for room, on the reactor. Only
                // after a refusal — waiting after a write that went
                // through would wait for a full-to-writable *edge* that a
                // never-full buffer never emits.
                Ok(0) => self.wait_for_room().await,
                Ok(frames_written) => {
                    written += frames_written * self.frame_size;
                    self.written_frames += frames_written as u64;
                    // Republish after every accepted chunk: the clock is the
                    // pipeline's master, so it should not go stale inside a
                    // long buffer.
                    self.publish_position();
                }
                Err(e) if e.errno() == libc::EPIPE => {
                    // Underrun: re-prepare and carry on from where we stopped.
                    // Bounded, so a device that will not recover surfaces as an
                    // error instead of spinning forever.
                    underruns += 1;
                    if underruns > MAX_UNDERRUN_RETRIES {
                        return Err(DeviceError::Alsa(format!(
                            "device underran {underruns} times without recovering"
                        ))
                        .into());
                    }
                    tracing::debug!("alsasink: underrun, re-preparing the device");
                    // Skip the lost frames deliberately: rebase + republish in
                    // one step, so the master clock advances over the gap
                    // instead of the interpolation clamp absorbing a jump.
                    self.discard_queued(true);
                }
                Err(e) if e.errno() == libc::EAGAIN => self.wait_for_room().await,
                // The system slept, and the device with it. This used to be
                // a plain error, and the run ended when the laptop woke.
                Err(e) if e.errno() == libc::ESTRPIPE => {
                    tracing::debug!("alsasink: suspended, resuming the device");
                    self.resume().await?;
                }
                Err(e) => return Err(DeviceError::Alsa(e.to_string()).into()),
            }
        }

        Ok(())
    }
}

// Note: AlsaSink provides a clock automatically via `as_clock_provider()`.
// The pipeline's `select_clock()` will discover it and use it as the master
// clock. Manual clock setting is still possible via `pipeline.set_clock()`.

impl AsyncSink for AlsaSink {
    async fn consume(&mut self, ctx: &ConsumeContext<'_>) -> Result<()> {
        let data = ctx.input();
        let frames = data.len() / self.frame_size;

        if frames == 0 {
            return Ok(());
        }

        // Segment mapping (#265). Everything below turns on it: what to
        // clip, and where running time zero sits on the clock this sink
        // provides.
        let pts = ctx.metadata().pts;
        let (skip, frames) = match &self.segment {
            Some(seg) => clip_to_segment(seg, pts, frames, self.format.sample_rate),
            None => (0, frames),
        };
        if skip > 0 {
            self.clipped_frames += skip as u64;
            tracing::debug!(
                "alsasink: clipped {skip} out-of-segment frames ({} so far)",
                self.clipped_frames
            );
        }
        if frames == 0 {
            return Ok(());
        }
        let data = &data[skip * self.frame_size..(skip + frames) * self.frame_size];

        // Where this buffer's first kept sample belongs on the stream's
        // timeline. `NONE` for an unmapped stream (no segment, or no PTS),
        // which turns both the anchor and the realignment below into no-ops.
        let first = ClockTime::from_nanos(
            pts.nanos()
                .saturating_add(frames_to_nanos(skip as u64, self.format.sample_rate)),
        );
        let running_time = match (&self.segment, pts.to_option()) {
            (Some(seg), Some(_)) => seg.to_running_time(first),
            _ => ClockTime::NONE,
        };

        // Define running-time zero for this generation, on behalf of the
        // whole pipeline (#265). This sink is the master because the clock
        // *is* its device's progress, so the honest anchor is: this sample
        // is heard when the clock reaches `now + delay`, where `delay` is
        // the audio already queued ahead of it. Right after a flush that is
        // zero; at start-up it is a device buffer's worth, which used to go
        // unaccounted and made every paced branch run that much early.
        if let Some(sync) = ctx.sync()
            && running_time.is_some()
            && self.anchor.settle(sync, sync.flush_epoch()).await == Anchor::Yours
        {
            let queued = self.pcm.delay().unwrap_or(0).max(0) as u64;
            let heard_at = ctx
                .clock_time()
                .saturating_add(ClockTime::from_nanos(frames_to_nanos(
                    queued,
                    self.format.sample_rate,
                )));
            sync.anchor(self.anchor.generation(), heard_at, running_time);
        }

        // Keep the device's write cursor on the stream's timeline (#265).
        // This sink's clock *is* that cursor, so a gap in the incoming
        // stream moves the content without moving the clock and every
        // branch pacing against it drifts by the gap.
        let mut data = data;
        // Where the first sample this call writes lands on the timeline —
        // `Realign::placed_at` owns that rule, and the tests there own why.
        let mut placed_at = Realign::None.placed_at(running_time, self.expected_rt);
        if self.gap_fill {
            let tolerance = Duration::from_nanos(frames_to_nanos(
                self.format.period_frames as u64,
                self.format.sample_rate,
            ));
            let action = realign(
                running_time,
                self.expected_rt,
                self.format.sample_rate,
                tolerance,
                self.max_gap,
            );
            placed_at = action.placed_at(running_time, self.expected_rt);
            match action {
                Realign::None => {}
                Realign::Silence(gap) => {
                    let bytes = gap * self.frame_size;
                    self.silence.clear();
                    self.silence
                        .resize(bytes, self.format.format.silence_byte());
                    let silence = std::mem::take(&mut self.silence);
                    let written = self.write_all(&silence).await;
                    self.silence = silence;
                    written?;
                    tracing::debug!("alsasink: filled a {gap}-frame gap with silence");
                }
                Realign::Trim(overlap) => {
                    if overlap >= frames {
                        // Entirely behind the write cursor: it has already
                        // been played, in effect.
                        return Ok(());
                    }
                    data = &data[overlap * self.frame_size..];
                    // The trimmed head is exactly what had already been
                    // written, so the remainder starts at the cursor.
                    tracing::debug!("alsasink: trimmed {overlap} overlapping frames");
                }
                Realign::Restart => {
                    tracing::warn!(
                        "alsasink: stream time jumped from {} to {running_time}; \
                         restarting the audio timeline there",
                        self.expected_rt
                    );
                    self.expected_rt = ClockTime::NONE;
                }
            }
        }

        // Rate != 1 (#280). This sink plays at the hardware rate and does
        // not resample: `converters::resample` offers linear and cubic, which
        // is not a pitch-preserving time-stretch, and pretending otherwise is
        // worse than silence.
        //
        // What it must still do is keep the *clock* honest, because this
        // sink's clock is its own write cursor. `to_running_time` compresses
        // media time by the rate, so a buffer holding N frames of media
        // occupies N/|rate| of running time. Writing exactly that many frames
        // of silence advances the clock at wall rate while video maps 2 s of
        // media into 1 s of running time and plays twice as fast — muted, but
        // locked, and at the right speed. Playing the audio unchanged instead
        // leaves the clock a factor of `rate` behind where every paced branch
        // needs it, which is a guaranteed desync rather than a wrong pitch.
        let rate = self.segment.as_ref().map_or(1.0, |seg| seg.rate.abs());
        let placed;
        if rate != 1.0 && rate > 0.0 {
            self.announce_rate(ctx, rate);
            let frames = frames_at_rate(data.len() / self.frame_size, rate);
            if frames == 0 {
                // A rate high enough that this buffer rounds to nothing: the
                // clock does not move, so neither should the cursor.
                return Ok(());
            }
            let bytes = frames * self.frame_size;
            self.silence.clear();
            self.silence
                .resize(bytes, self.format.format.silence_byte());
            let silence = std::mem::take(&mut self.silence);
            let written = self.write_all(&silence).await;
            self.silence = silence;
            written?;
            placed = frames;
        } else {
            self.announce_rate(ctx, 1.0);
            placed = data.len() / self.frame_size;
            self.write_all(data).await?;
        }
        // Where the next sample is due: where this one landed, plus what was
        // written. An unmapped stream (no segment, or no PTS) leaves the
        // cursor unset rather than inventing one from a timestamp there
        // isn't.
        if running_time.is_some() {
            self.expected_rt = placed_at.saturating_add(ClockTime::from_nanos(frames_to_nanos(
                placed as u64,
                self.format.sample_rate,
            )));
        }
        Ok(())
    }

    /// Offer an `INSTANT_RATE_CHANGE` seek the same answer `AutoVideoSink`
    /// gives (#280): bend this sink's own mapping, and stop there.
    ///
    /// Without this the sink had no `handle_upstream_event` at all, so a rate
    /// change reached only the video sink — and the *audio* sink is the clock
    /// master, so the one branch that had to know was the one that never
    /// heard.
    fn handle_upstream_event(&mut self, event: &crate::event::Event) -> crate::event::EventResult {
        use crate::event::{Event, EventResult, SeekFlags};
        let Event::Seek(seek) = event else {
            return EventResult::NotHandled;
        };
        if !seek.flags.contains(SeekFlags::INSTANT_RATE_CHANGE) {
            return EventResult::NotHandled;
        }
        let Some(seg) = self.segment.as_mut() else {
            // Nothing playing yet: the Segment behind the next buffer brings
            // its own rate.
            return EventResult::NotHandled;
        };
        if seek.rate == 0.0 || seek.rate.signum() != seg.rate.signum() {
            tracing::warn!(
                "alsasink: instant rate {} rejected (direction change from {})",
                seek.rate,
                seg.rate
            );
            return EventResult::NotHandled;
        }
        // The mapping bends around what has already been heard: the frames in
        // the device buffer were written under the old rate, and the cursor
        // this sink paces from must keep naming the same instant across the
        // change or the clock steps.
        let pivot = self.expected_rt;
        seg.rate = seek.rate;
        // `expected_rt` is a running time and stays one; the rate only
        // changes how much *media* the next buffer represents, which is what
        // the silence maths in `consume` reads.
        let _ = pivot;
        EventResult::Handled { position: None }
    }

    fn input_media_caps(&self) -> ElementMediaCaps {
        alsa_media_caps(&self.format)
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::io_bound()
    }

    /// Declared latency (#184): the device buffer sits between a written
    /// sample and a heard one — ~85 ms at the default `AlsaFormat`.
    ///
    /// It went undeclared, so `PipelineHandle::latency()` reported a
    /// pipeline's audio path as instantaneous.
    fn latency(&self) -> Option<crate::pipeline::seek::LatencyRange> {
        Some(crate::pipeline::seek::LatencyRange::up_to(
            ClockTime::from_nanos(frames_to_nanos(
                self.format.buffer_frames as u64,
                self.format.sample_rate,
            )),
        ))
    }

    fn handle_downstream_event(
        &mut self,
        event: crate::event::Event,
    ) -> Option<crate::event::Event> {
        match &event {
            crate::event::Event::Eos | crate::event::Event::Error(_) => {
                // Release the clock: this stream ending is not a stall, and
                // other paced branches (video presenting its buffered tail)
                // still need time to move. From where the device has got:
                // it plays what it holds at the wall clock's rate, which is
                // the rate a released clock runs at, while `finish` waits
                // for it (#571).
                self.publish_position();
                self.position().release(std::time::Instant::now());
            }
            crate::event::Event::FlushStart => {
                // A flushing seek abandoned the stream position this buffer
                // belongs to: silence the device now (up to a full device
                // buffer of pre-seek audio would otherwise play out) and
                // cancel the discarded frames so the master clock continues
                // from what was actually heard. No `release()` — the stream
                // goes on from the new position. Works while paused too:
                // drop supersedes the pause, and the position stays frozen
                // until Resume.
                self.discard_queued(false);
                // The mapping this sink was playing under is gone with it;
                // the Segment behind this flush installs the next one, and
                // the timeline restarts from the first buffer under it.
                self.segment = None;
                self.expected_rt = ClockTime::NONE;
            }
            // The flush names the sync generation to anchor for (#265), so
            // both branches of an A/V graph derive it from the same event.
            crate::event::Event::FlushStop(stop) => {
                self.anchor.open(stop.epoch);
            }
            // The PTS → running-time mapping, and with it what counts as
            // out-of-segment audio and where running time zero lands.
            crate::event::Event::Segment(seg)
                if seg.format == crate::event::SegmentFormat::Time =>
            {
                self.segment = Some(seg.clone());
            }
            crate::event::Event::Pause => {
                // Freeze the master clock at what has actually been heard —
                // this is what keeps A/V aligned across a pause: a clock
                // that kept counting the queued frames would fold seconds of
                // "phantom" playback into PausableClock's resume offset.
                self.publish_position();
                self.position.freeze(std::time::Instant::now());
                if self.can_pause && self.pcm.state() == State::Running {
                    if self.pcm.pause(true).is_ok() {
                        self.dev_paused = true;
                    } else {
                        self.discard_queued(true);
                    }
                } else {
                    // Hardware without pause support: the honest fallback is
                    // to *skip* the device buffer (≤ one buffer, ~85 ms) —
                    // counted as played, so stream time steps over it and
                    // alignment survives.
                    self.discard_queued(true);
                }
            }
            crate::event::Event::Resume => {
                if self.dev_paused {
                    let _ = self.pcm.pause(false);
                    self.dev_paused = false;
                }
                self.position.unfreeze(std::time::Instant::now());
            }
            _ => {}
        }
        Some(event)
    }

    fn as_clock_provider(&self) -> Option<&dyn ClockProvider> {
        Some(&self.clock_provider)
    }

    /// Play out what the device holds, or, for an abort, drop it: an abort
    /// cuts (#400).
    async fn finish(&mut self, reason: EndReason) -> Result<()> {
        match reason {
            EndReason::Aborted => {
                let _ = self.pcm.drop();
            }
            EndReason::Eos | EndReason::Error(_) => self.play_out().await,
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_available() {
        let available = is_available();
        println!("ALSA available: {}", available);
    }

    /// A device that did not resume after a system suspend is stopped and
    /// prepared again, ready for the next write. (`null` resumes, so this
    /// calls the fallback directly; a suspended device cannot be made here.)
    #[test]
    fn a_device_that_did_not_resume_is_prepared_again() {
        let Ok(mut sink) = AlsaSink::new("null", AlsaFormat::default()) else {
            eprintln!("skipping: ALSA's null device cannot be opened here");
            return;
        };
        let silence = vec![0u8; 4096];
        let _ = sink.pcm.io_bytes().writei(&silence);
        // Started by the write under the usual start threshold; started by
        // hand if this `null` waits for more.
        if sink.pcm.state() != State::Running {
            let _ = sink.pcm.start();
        }
        assert_eq!(sink.pcm.state(), State::Running);
        sink.restart_after_suspend().expect("re-prepared");
        assert_eq!(sink.pcm.state(), State::Prepared);
    }

    /// The capture source added as `alsasrc` and `add_async_source` add it,
    /// with no arena: it used to panic on its first buffer, reading into
    /// `ctx.output()` (#571). ALSA's `null` device is all software and
    /// always has audio, so the source outpaces this sink and waits on the
    /// link.
    #[tokio::test]
    async fn capture_needs_no_arena_and_outlives_a_slow_consumer() {
        use crate::element::AsyncSink;
        use crate::pipeline::{Executor, Pipeline};

        struct Slow(Arc<AtomicU64>, Arc<std::sync::Mutex<Option<MediaFormat>>>);
        impl AsyncSink for Slow {
            async fn consume(&mut self, ctx: &ConsumeContext<'_>) -> Result<()> {
                *self.1.lock().unwrap() = ctx.metadata().format.clone();
                tokio::time::sleep(Duration::from_millis(2)).await;
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        }

        let Ok(src) = AlsaSrc::new("null", AlsaFormat::default()) else {
            eprintln!("skipped: no ALSA null device here");
            return;
        };
        let granted = src.format().clone();
        let consumed = Arc::new(AtomicU64::new(0));
        let declared = Arc::new(std::sync::Mutex::new(None));
        let mut pipeline = Pipeline::new();
        let mic = pipeline.add_async_source("mic", src);
        let sink = pipeline.add_async_sink("slow", Slow(consumed.clone(), declared.clone()));
        pipeline.link(mic, sink).unwrap();

        let handle = Executor::new().start(&mut pipeline).unwrap();
        let ended = handle.ended();
        let enough = async {
            while consumed.load(Ordering::Relaxed) < 40 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        tokio::select! {
            () = enough => {}
            reason = ended => panic!("the run ended first: {reason:?}"),
            () = tokio::time::sleep(Duration::from_secs(10)) => panic!("40 buffers took over 10 s"),
        }
        handle.abort_and_wait().await;
        // Each buffer says what it is, in the format the device granted.
        assert_eq!(
            *declared.lock().unwrap(),
            Some(MediaFormat::AudioRaw(AudioFormat {
                sample_rate: granted.sample_rate,
                channels: granted.channels as u16,
                sample_format: granted.format,
            }))
        );
    }

    /// Downstream holds every buffer: the next period is read all the same,
    /// so that the device does not overrun, and dropped (#571). That used to
    /// be a panic, `ctx.output()` on a context the exhausted arena left
    /// empty.
    #[tokio::test]
    async fn a_period_with_nowhere_to_go_is_read_and_dropped() {
        let Ok(mut src) = AlsaSrc::new("null", AlsaFormat::default()) else {
            eprintln!("skipped: no ALSA null device here");
            return;
        };
        src.output.set_slots(1);
        let mut ctx = ProduceContext::without_buffer();
        let held = match src.produce(&mut ctx).await.unwrap() {
            ProduceResult::OwnBuffer(buffer) => buffer,
            other => panic!("expected a buffer, got {other:?}"),
        };
        // What the device granted, not what was asked for.
        let period = src.format.period_frames as u64;
        assert_eq!(
            held.len() as u64,
            period * src.frame_size as u64,
            "a period"
        );
        assert_eq!(
            held.metadata().duration,
            ClockTime::from_nanos(frames_to_nanos(period, src.format.sample_rate))
        );
        assert!(!held.metadata().flags.contains(BufferFlags::DISCONT));

        let dropped = src.produce(&mut ctx).await.unwrap();
        assert!(matches!(dropped, ProduceResult::WouldBlock), "{dropped:?}");
        assert_eq!(src.samples_dropped(), 1);
        // The dropped period took its time to capture: the sample-count
        // timeline counts it, and the next buffer says something is missing.
        assert_eq!(src.frames_captured, 2 * period);

        drop(held);
        let again = match src.produce(&mut ctx).await.unwrap() {
            ProduceResult::OwnBuffer(buffer) => buffer,
            other => panic!("expected a buffer, got {other:?}"),
        };
        assert_eq!(src.samples_dropped(), 1);
        assert!(again.metadata().flags.contains(BufferFlags::DISCONT));
    }

    /// What tokio saw reaches `snd_pcm_poll_descriptors_revents` as
    /// `poll(2)` would have said it (#571).
    #[test]
    fn readiness_reads_as_poll_revents() {
        use tokio::io::Ready;
        assert_eq!(revents_of(Ready::EMPTY), 0);
        assert_eq!(revents_of(Ready::READABLE), libc::POLLIN);
        assert_eq!(revents_of(Ready::WRITABLE), libc::POLLOUT);
        assert_eq!(revents_of(Ready::ERROR), libc::POLLERR);
        // A closed descriptor reads as readable too (tokio's rule, and
        // poll(2)'s for a hung-up pipe), so a waiter is woken to see it.
        assert_eq!(revents_of(Ready::READ_CLOSED), libc::POLLIN | libc::POLLHUP);
        assert_eq!(
            revents_of(Ready::WRITABLE | Ready::ERROR),
            libc::POLLOUT | libc::POLLERR
        );
    }

    /// A wait is bounded by a period, so a descriptor that never fires
    /// costs a retry, not the stream (#571).
    #[test]
    fn a_wait_lasts_a_period_at_most() {
        let format = AlsaFormat::default();
        assert_eq!(period_of(&format), Duration::from_nanos(21_333_333));
        let tiny = AlsaFormat {
            period_frames: 1,
            ..AlsaFormat::default()
        };
        assert_eq!(period_of(&tiny), Duration::from_millis(1));
    }

    // ------------------------------------------------------------------
    // Configured sample format is honoured (#70)
    // ------------------------------------------------------------------

    /// The device's format is the caps format (#462): no second enum to
    /// map, and every sample format has an ALSA one of the same width.
    #[test]
    fn every_sample_format_has_an_alsa_format_of_its_width() {
        for format in SampleFormat::ALL {
            let width = to_alsa(format).physical_width().unwrap() as usize;
            assert_eq!(width, format.bytes_per_sample() * 8, "{format:?}");
        }
    }

    #[test]
    fn cancelling_queued_frames_rewinds_the_written_count() {
        // Flush: 10_000 written, 4_096 still queued → the count falls back to
        // what was actually heard, and the published position cannot jump.
        assert_eq!(rebase_written(10_000, 4_096, false), 5_904);
        // Never underflows, even if the delay query over-reports.
        assert_eq!(rebase_written(100, 4_096, false), 0);
    }

    #[test]
    fn skipping_queued_frames_keeps_the_written_count() {
        // Underrun / unpausable-hardware discard: the frames are gone but
        // stream time must step over them — written stands.
        assert_eq!(rebase_written(10_000, 4_096, true), 10_000);
        assert_eq!(rebase_written(0, 0, true), 0);
    }

    #[test]
    fn caps_pin_the_configured_format_not_just_any_audio() {
        use crate::format::SampleFormat;

        let format = AlsaFormat {
            sample_rate: 44_100,
            channels: 1,
            format: SampleFormat::F32Le,
            ..AlsaFormat::default()
        };

        let caps = alsa_media_caps(&format);
        let pair = caps.preferred().expect("one format/memory pair");

        let FormatCaps::AudioRaw(audio) = &pair.format else {
            panic!("ALSA must advertise raw audio, got {:?}", pair.format);
        };

        // All three pinned: this is what makes the solver insert a converter
        // rather than letting `Any ∩ Fixed` pass a mismatch through.
        assert_eq!(audio.sample_rate, CapsValue::Fixed(44_100));
        assert_eq!(audio.channels, CapsValue::Fixed(1));
        assert_eq!(
            audio.sample_format,
            CapsValue::Fixed(SampleFormat::F32Le),
            "an f32 device must not advertise itself as accepting anything"
        );
    }

    // ------------------------------------------------------------------
    // The clock follows the device, not a stopwatch (#67)
    // ------------------------------------------------------------------

    /// A fixed reference instant, so tests inject time instead of sleeping.
    fn at(position: &AlsaPosition, millis: u64) -> std::time::Instant {
        position.epoch + Duration::from_millis(millis)
    }

    #[test]
    fn a_silent_device_leaves_the_clock_at_zero() {
        // The old clock was `Instant::elapsed()`, so it ran whether or not a
        // single sample had been played.
        let position = AlsaPosition::new(48_000);
        assert_eq!(position.now_at(at(&position, 5_000)), ClockTime::ZERO);
    }

    #[test]
    fn the_clock_advances_with_frames_the_device_consumed() {
        let position = AlsaPosition::new(48_000);

        // Half a second of audio played, reported at t=500ms.
        position.update(24_000, at(&position, 500));
        assert_eq!(
            position.now_at(at(&position, 500)),
            ClockTime::from_nanos(500_000_000)
        );

        // A device running 10% slow: twice the wall time, only 1.5x the audio.
        position.update(36_000, at(&position, 1_000));
        assert_eq!(
            position.now_at(at(&position, 1_000)),
            ClockTime::from_nanos(750_000_000),
            "the clock must follow the device, not the wall"
        );
    }

    #[test]
    fn between_reports_the_clock_interpolates() {
        let position = AlsaPosition::new(48_000);
        position.update(48_000, at(&position, 1_000));

        // 20 ms after the report, with no new one: smooth, not frozen.
        assert_eq!(
            position.now_at(at(&position, 1_020)),
            ClockTime::from_nanos(1_020_000_000)
        );
    }

    #[test]
    fn a_stalled_device_stops_the_clock_rather_than_running_away() {
        let position = AlsaPosition::new(48_000);
        position.update(48_000, at(&position, 1_000));

        // Ten seconds with no further report — the device is gone. The clock
        // may extrapolate one interpolation window and no further, otherwise a
        // paced sink would drop every remaining frame as hopelessly late.
        let stalled = position.now_at(at(&position, 11_000));
        assert_eq!(
            stalled,
            ClockTime::from_nanos(1_000_000_000 + MAX_INTERPOLATION.as_nanos() as u64)
        );
    }

    #[test]
    fn a_released_clock_keeps_running_at_wall_rate() {
        // End of stream is not a stall: the device played its last frame, and
        // other paced branches (video presenting its buffered tail) still
        // need time to advance — a frozen master clock parks them forever.
        let position = AlsaPosition::new(48_000);
        position.update(48_000, at(&position, 1_000));
        position.release(at(&position, 1_000));

        assert_eq!(
            position.now_at(at(&position, 1_500)),
            ClockTime::from_nanos(1_500_000_000),
            "wall rate from the release point"
        );
        assert_eq!(
            position.now_at(at(&position, 11_000)),
            ClockTime::from_nanos(11_000_000_000),
            "no interpolation cap after release"
        );
    }

    #[test]
    fn release_is_idempotent_and_monotonic() {
        let position = AlsaPosition::new(48_000);
        position.update(48_000, at(&position, 1_000));
        let before = position.now_at(at(&position, 1_000));

        position.release(at(&position, 1_000));
        position.release(at(&position, 1_050)); // second release: no effect

        // Still anchored at the first release: wall rate from t=1000, not a
        // re-anchor at t=1050. (Queries only ever move forward — the
        // monotonic guard makes an out-of-order query sticky by design.)
        let after = position.now_at(at(&position, 1_100));
        assert!(after >= before, "release rewound the clock");
        assert_eq!(after, ClockTime::from_nanos(1_100_000_000));
    }

    #[test]
    fn a_frozen_clock_holds_still_and_resumes_without_the_paused_span() {
        let position = AlsaPosition::new(48_000);

        // 480 frames at 48 kHz = 10 ms of playback, reported at t=10ms.
        position.update(480, at(&position, 10));
        assert_eq!(position.now_at(at(&position, 10)).nanos(), 10_000_000);

        // Pause at t=20ms: the clock pins at 10ms played + 10ms interpolation.
        position.freeze(at(&position, 20));
        let frozen = position.now_at(at(&position, 20)).nanos();
        assert_eq!(frozen, 20_000_000);

        // Five seconds of wall time later it still reads exactly the same —
        // this is what keeps PausableClock's fold honest (#156).
        assert_eq!(position.now_at(at(&position, 5_020)).nanos(), frozen);

        // A second freeze while frozen must not creep the value forward.
        position.freeze(at(&position, 5_020));
        assert_eq!(position.now_at(at(&position, 5_020)).nanos(), frozen);

        // Resume at t=5_020ms: interpolation restarts from the resume
        // instant, so 5 ms later the clock has advanced 5 ms, not 5 s.
        position.unfreeze(at(&position, 5_020));
        let after = position.now_at(at(&position, 5_025)).nanos();
        assert!(
            (frozen..=frozen + 5_000_000).contains(&after),
            "paused wall span leaked into the clock: {after}"
        );
    }

    #[test]
    fn an_underrun_does_not_rewind_the_clock() {
        let position = AlsaPosition::new(48_000);
        position.update(48_000, at(&position, 1_000));
        let before = position.now_at(at(&position, 1_000));

        // An underrun drains the queue, so written-minus-delay can jump about;
        // here the recovery reports a *smaller* played count than before.
        position.update(40_000, at(&position, 1_010));
        let after = position.now_at(at(&position, 1_010));

        assert!(
            after >= before,
            "clock went backwards across an underrun: {before:?} then {after:?}"
        );
    }

    #[test]
    fn playback_resumes_forward_after_an_underrun() {
        let position = AlsaPosition::new(48_000);
        position.update(48_000, at(&position, 1_000));
        position.update(40_000, at(&position, 1_010)); // underrun, clamped
        position.update(96_000, at(&position, 2_000)); // recovered and ahead

        assert_eq!(
            position.now_at(at(&position, 2_000)),
            ClockTime::from_nanos(2_000_000_000),
            "once the device is genuinely ahead again the clamp must let go"
        );
    }

    #[test]
    fn the_clock_reports_the_position_it_was_built_from() {
        let position = Arc::new(AlsaPosition::new(48_000));
        let clock = AlsaClock::from_position(Arc::clone(&position));

        position.update(48_000, std::time::Instant::now());

        assert!(clock.now() >= ClockTime::from_nanos(1_000_000_000));
        assert_eq!(clock.name(), "alsa-audio-clock");
        assert!(clock.flags().contains(ClockFlags::HARDWARE));
        assert!(clock.flags().contains(ClockFlags::CAN_BE_MASTER));
        // One sample at 48 kHz.
        assert_eq!(clock.resolution(), 20_833);
        assert_eq!(position.frames_played(), 48_000);
    }

    #[test]
    fn frame_size_follows_the_configured_format() {
        // The write loop converts frames to bytes with this, so a wrong value
        // here silently truncates or over-reads every buffer.
        for (format, channels, expected) in [
            (SampleFormat::S16Le, 2, 4),
            (SampleFormat::S32Le, 2, 8),
            (SampleFormat::F32Le, 1, 4),
            (SampleFormat::U8, 2, 2),
        ] {
            assert_eq!(
                format.bytes_per_sample() * channels,
                expected,
                "{format:?} x{channels}"
            );
        }
    }

    #[test]
    fn test_enumerate_devices() {
        match enumerate_devices() {
            Ok(devices) => {
                println!("Found {} ALSA devices:", devices.len());
                for dev in &devices {
                    println!(
                        "  {} - {} (capture: {}, playback: {})",
                        dev.name, dev.description, dev.is_capture, dev.is_playback
                    );
                }
            }
            Err(e) => {
                println!("Failed to enumerate: {}", e);
            }
        }
    }

    // ------------------------------------------------------------------
    // Clock honesty across a flush (#265)
    // ------------------------------------------------------------------

    const RATE: u32 = 48_000;

    #[test]
    fn a_stalled_clock_holds_still_instead_of_interpolating() {
        // Across a flush the device is stopped and empty. Interpolation
        // exists to keep the clock smooth *between* writes; letting it run
        // here folds up to MAX_INTERPOLATION of playback that never happened
        // into the base the next anchor is taken against.
        let position = AlsaPosition::new(RATE);
        let t0 = std::time::Instant::now();
        position.update(48_000, t0); // one second played
        assert_eq!(position.now_at(t0), ClockTime::from_secs(1));

        position.stall();
        for after in [10, 50, 100, 500] {
            assert_eq!(
                position.now_at(t0 + Duration::from_millis(after)),
                ClockTime::from_secs(1),
                "stalled clock moved after {after} ms"
            );
        }

        // Fresh audio clears the stall and time runs again.
        position.update(96_000, t0 + Duration::from_millis(500));
        assert_eq!(
            position.now_at(t0 + Duration::from_millis(500)),
            ClockTime::from_secs(2)
        );
    }

    #[test]
    fn a_flush_after_eos_lets_the_device_drive_the_clock_again() {
        // `release` is a one-shot latch: after EOS the clock free-runs at
        // wall rate so other paced branches can present their tail. A seek
        // back into the stream restarts real playback, and without
        // `unrelease` the master clock would stay wall-rate forever.
        let position = AlsaPosition::new(RATE);
        let t0 = std::time::Instant::now();
        position.update(48_000, t0);
        position.release(t0);
        let free_running = position.now_at(t0 + Duration::from_millis(400));
        assert!(
            free_running > ClockTime::from_secs(1),
            "a released clock runs at wall rate"
        );

        position.unrelease();
        position.update(96_000, t0 + Duration::from_millis(400));
        assert_eq!(
            position.now_at(t0 + Duration::from_millis(400)),
            ClockTime::from_secs(2),
            "the device drives the clock again"
        );
    }

    /// A device that substitutes a rate must not be played to (#284).
    ///
    /// This is the half of device handling a machine with no sound card can
    /// still be held to: the reconciliation is a pure function over what was
    /// asked for and what came back, and it is where the silent failure was.
    #[test]
    fn a_substituted_rate_is_refused_and_a_rounded_buffer_is_not() {
        let asked = AlsaFormat {
            sample_rate: 44_100,
            channels: 2,
            format: SampleFormat::S16Le,
            buffer_frames: 4096,
            period_frames: 1024,
        };

        assert_eq!(reconcile(&asked, &asked), Granted::AsRequested);

        // The failure that used to be silent: `set_rate(.., Nearest)` gives
        // 48 kHz for a 44.1 kHz stream and says nothing, and everything
        // downstream — the caps, the declared latency, and the clock this
        // sink provides — then runs on a rate the hardware is not using.
        let substituted = AlsaFormat {
            sample_rate: 48_000,
            ..asked
        };
        assert_eq!(
            reconcile(&asked, &substituted),
            Granted::WrongRate {
                wanted: 44_100,
                got: 48_000
            }
        );

        // Buffering is advisory: a driver rounding it is normal, and harmless
        // once the granted numbers are the ones stored.
        let rounded = AlsaFormat {
            buffer_frames: 3840,
            period_frames: 960,
            ..asked
        };
        assert_eq!(reconcile(&asked, &rounded), Granted::Rounded);

        // A rate mismatch outranks a rounded buffer — it is the one that
        // changes what comes out of the speakers.
        let both = AlsaFormat {
            sample_rate: 48_000,
            buffer_frames: 3840,
            ..asked
        };
        assert!(matches!(
            reconcile(&asked, &both),
            Granted::WrongRate { .. }
        ));
    }

    /// The refusal says what to do about it, not just that it failed.
    #[test]
    fn the_refusal_names_both_rates() {
        let asked = AlsaFormat {
            sample_rate: 44_100,
            ..AlsaFormat::default()
        };
        let granted = AlsaFormat {
            sample_rate: 48_000,
            ..asked
        };
        let err = accept_granted("hw:0,0", &asked, granted).expect_err("it refuses");
        let text = format!("{err}");
        assert!(text.contains("44100"), "{text}");
        assert!(text.contains("48000"), "{text}");
        assert!(text.contains("hw:0,0"), "{text}");
        assert!(text.contains("Resample"), "{text}");
    }
}
