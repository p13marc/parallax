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
use std::sync::atomic::{AtomicI64, Ordering};
use std::task::Poll;
use std::time::Duration;

use alsa::pcm::{Access, Format, HwParams, PCM, State};
use alsa::poll::Flags;
use alsa::{Direction, PollDescriptors, ValueOr};
use tokio::io::Interest;
use tokio::io::unix::{AsyncFd, AsyncFdReadyGuard};

use crate::buffer::{Buffer, MemoryHandle};
use crate::clock::{AudioClock, AudioClockProvider, ClockProvider, ClockTime, PlayedPosition};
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
    Anchor, Realign, clip_to_segment, frames_at_rate, frames_to_nanos, media_frames_at_rate,
    realign,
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
///
/// At the end of a run [`finish`](AsyncSink::finish) plays out what the
/// device holds, or drops it for an abort. Dropped without it — after
/// [`abort`](crate::pipeline::PipelineHandle::abort), or a `start()` that
/// fails after spawning (#623) — the sink has no `Drop` of its own: the PCM
/// closes, and closing it drops what the device holds, the same cut an
/// abort makes.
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
    clock_provider: AudioClockProvider,
    /// Frames handed to the device so far, which the clock is built on.
    written: Written,
    /// Whether the hardware supports `snd_pcm_pause` (queried at setup).
    can_pause: bool,
    /// Whether the device is currently paused via `snd_pcm_pause`.
    dev_paused: bool,
    /// Device playback position, shared with the clock.
    position: Arc<PlayedPosition>,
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

/// What the device granted, against what was asked for.
///
/// ALSA's `set_rate` is called with [`ValueOr::Nearest`], which means the
/// driver **substitutes** the closest rate it can do rather than refusing —
/// and says nothing. Everything downstream then runs on a rate the hardware
/// is not using: the pinned caps, the declared latency, `frames_to_nanos`,
/// and `PlayedPosition`, which *is* the master clock. A 44.1 kHz stream on a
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

        let position = Arc::new(PlayedPosition::new(format.sample_rate));
        let clock_provider = AudioClockProvider::new(Arc::new(AudioClock::new(
            Arc::clone(&position),
            "alsa-audio-clock",
        )));

        Ok(Self {
            pcm,
            format,
            frame_size,
            clock_provider,
            written: Written::default(),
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
    pub fn position(&self) -> Arc<PlayedPosition> {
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
        self.position
            .update(self.written.played(delay), std::time::Instant::now());
    }

    /// The frames of this sink's that the device still holds.
    ///
    /// In an XRUN the delay query fails; that is nothing held, the device
    /// already discarded its buffer on its own.
    fn held(&self) -> u64 {
        self.written.held(self.pcm.delay().unwrap_or(0))
    }

    /// Discard whatever the device still holds and reconcile the frame
    /// accounting the master clock is built on.
    ///
    /// One primitive for every discontinuity, so the clock arithmetic lives
    /// in exactly one place (see [`Written::empty`]):
    /// - flush-seek (`count_as_played = false`): the queued frames belong to
    ///   the abandoned stream position — *cancel* them, so the published
    ///   position stays where playback actually got to, with no jump;
    /// - underrun recovery (`count_as_played = true`): the queued frames are
    ///   lost but stream time must move past them — *skip* them, publishing
    ///   the advance in one deliberate step instead of letting the
    ///   interpolation clamp absorb a mystery jump.
    fn discard_queued(&mut self, count_as_played: bool) {
        let delay = self.pcm.delay().unwrap_or(0);
        let _ = self.pcm.drop();
        let _ = self.pcm.prepare();
        // snd_pcm_drop leaves any pause state behind with the stream.
        self.dev_paused = false;
        self.written.empty(delay, count_as_played);
        let now = std::time::Instant::now();
        if !count_as_played {
            // Restart real playback after an EOS-released clock, from where
            // the released clock got to: the count goes on from there, or the
            // clock would hold still until the device caught up (#610).
            if let Some(reached) = self.position.unrelease(now) {
                self.written.go_on_from(self.position.frames_at(reached));
            }
        }
        self.position.update(self.written.frames, now);
        if !count_as_played {
            // A flush: the device is stopped and empty until fresh audio
            // arrives, which may be a while. Hold the clock at what was
            // actually heard rather than interpolating through the gap —
            // otherwise up to MAX_INTERPOLATION of phantom playback lands in
            // the base the next anchor is taken against.
            self.position.stall();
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

    /// Start a device that was written to and never started: a
    /// configuration's start threshold was not reached, and with no more to
    /// come it never will be.
    fn start_what_is_held(&self) {
        if must_start(self.pcm.state(), self.held()) {
            let _ = self.pcm.start();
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
            self.start_what_is_held();
            let queued = self.held();
            if queued == 0 || self.pcm.state() != State::Running {
                return;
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
    pub fn create_clock(&self) -> AudioClock {
        AudioClock::new(Arc::clone(&self.position), "alsa-audio-clock")
    }
}

/// Whether a device in `state` that holds `held` frames waits to be started.
fn must_start(state: State, held: u64) -> bool {
    state == State::Prepared && held > 0
}

/// The count of frames handed to a device, and what a discontinuity makes of
/// it. Apart from the sink so that the arithmetic is tested without a sound
/// card, at whatever delay a device may report.
#[derive(Debug, Default)]
struct Written {
    /// Frames written so far, less those cancelled.
    frames: u64,
    /// `frames` when the device was last emptied.
    emptied_at: u64,
}

impl Written {
    /// How many of these frames the device has played, when `snd_pcm_delay`
    /// answers `delay`.
    ///
    /// The whole delay, latency included, unlike [`held`](Self::held): a
    /// frame written to an empty device is heard that much later, and the
    /// clock stands still until it is.
    fn played(&self, delay: i64) -> u64 {
        self.frames.saturating_sub(delay.max(0) as u64)
    }

    /// How many of these frames the device still holds: no more than were
    /// written since it was emptied.
    ///
    /// The delay is not that number: through PipeWire's plugin it includes
    /// the graph's own latency, and an empty device answers 20 ms or so
    /// (#951). Taken for frames to cancel, it put the clock back by as much
    /// at every flush, and a held step key while paused is a dozen of those a
    /// second: at the resume the clock stood still until the count had caught
    /// up.
    fn held(&self, delay: i64) -> u64 {
        (delay.max(0) as u64).min(self.frames.saturating_sub(self.emptied_at))
    }

    /// The device was emptied, when it answered `delay`.
    ///
    /// Cancelled content (flush) is subtracted so the played count — and with
    /// it the master clock — continues from what was actually heard; skipped
    /// content (underrun, unpausable-hardware pause) stands, so stream time
    /// steps over the gap.
    fn empty(&mut self, delay: i64, count_as_played: bool) {
        if !count_as_played {
            self.frames -= self.held(delay);
        }
        self.emptied_at = self.frames;
    }

    /// The device, empty, goes on from `frames`.
    fn go_on_from(&mut self, frames: u64) {
        *self = Self {
            frames,
            emptied_at: frames,
        };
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
                    self.written.frames += frames_written as u64;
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
        // A buffer that says what it is must be what the device plays: the
        // bytes are written as they come, so mono into a stereo device
        // played at double speed, and F32 into an S16 one as noise. A link
        // `prepare()` passes can still carry it, since `audioconvert`
        // without `out-channels` or without `to` (#810), and
        // `audioresample`, pass the channel count or the sample format
        // through (#653's review).
        if let Some(MediaFormat::AudioRaw(stated)) = ctx.metadata().format {
            let device = &self.format;
            if u32::from(stated.channels) != device.channels
                || stated.sample_format != device.format
                || (stated.sample_rate != 0 && stated.sample_rate != device.sample_rate)
            {
                return Err(crate::error::Error::Element(format!(
                    "alsasink: the buffer is {} Hz, {} channel(s), {:?}, and the device plays \
                     {} Hz, {} channel(s), {:?}: convert in front of it (audioconvert with \
                     out-channels for the channel count and `to` for the sample format, \
                     audioresample for the rate)",
                    stated.sample_rate,
                    stated.channels,
                    stated.sample_format,
                    device.sample_rate,
                    device.channels,
                    device.format,
                )));
            }
        }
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
        // is heard when the clock has played what this sink wrote ahead of
        // it. That is nothing at start-up and after a flush, unless buffers
        // that map to no running time went before. The device's own latency
        // is not added: the clock counts what has been heard, so it is
        // already in it (#951).
        //
        // With a playout delay the gate holds this buffer first (#347), and
        // a seek during the hold abandons it: it is not played.
        if let Some(sync) = ctx.sync()
            && running_time.is_some()
        {
            match self.anchor.settle(sync, sync.flush_epoch()).await {
                Anchor::Yours => {
                    let queued = self.held();
                    let heard_at =
                        ctx.clock_time()
                            .saturating_add(ClockTime::from_nanos(frames_to_nanos(
                                queued,
                                self.format.sample_rate,
                            )));
                    sync.anchor(self.anchor.generation(), heard_at, running_time);
                }
                Anchor::Superseded => return Ok(()),
                Anchor::Ready => {}
            }
        }

        // Keep the device's write cursor on the stream's timeline (#265).
        // This sink's clock *is* that cursor, so a gap in the incoming
        // stream moves the content without moving the clock and every
        // branch pacing against it drifts by the gap.
        let mut data = data;
        // Where the first sample this call writes lands on the timeline —
        // `Realign::placed_at` owns that rule, and the tests there own why.
        let mut placed_at = Realign::None.placed_at(running_time, self.expected_rt);
        // The segment's rate (#280): read before the realign, which measures
        // in running time while the buffer holds media.
        let rate = self.segment.as_ref().map_or(1.0, |seg| seg.rate.abs());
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
                    let overlap = media_frames_at_rate(overlap, rate);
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
                self.start_what_is_held();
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
    use crate::clock::Clock;
    use std::sync::atomic::AtomicU64;

    struct FixedClock(ClockTime);

    impl Clock for FixedClock {
        fn now(&self) -> ClockTime {
            self.0
        }
        fn name(&self) -> &str {
            "fixed"
        }
    }

    /// A buffer that states a format the device does not play is refused,
    /// naming both, and nothing is written: mono into a stereo device used
    /// to play at double speed, and `prepare()` passes a hand-placed
    /// `audioconvert` without `out-channels` between the two (#653's
    /// review). One that states the device's format, or none, plays.
    #[tokio::test]
    async fn a_buffer_the_device_does_not_play_is_refused() {
        let Ok(mut sink) = AlsaSink::new("null", AlsaFormat::default()) else {
            eprintln!("skipping: no ALSA null device");
            return;
        };
        let arena = crate::memory::SharedArena::new(4096, 4).unwrap();
        let buffer = |format: Option<AudioFormat>| {
            let slot = arena.acquire().unwrap();
            let mut metadata = crate::metadata::Metadata::new();
            metadata.format = format.map(MediaFormat::AudioRaw);
            crate::buffer::Buffer::new(crate::buffer::MemoryHandle::with_len(slot, 4096), metadata)
        };

        let mono = buffer(Some(AudioFormat::new(48_000, 1, SampleFormat::S16Le)));
        let err = sink
            .consume(&ConsumeContext::new(&mono))
            .await
            .expect_err("a mono buffer into a stereo device");
        let message = err.to_string();
        assert!(
            message.contains("1 channel(s)") && message.contains("2 channel(s)"),
            "{message}"
        );
        let float = buffer(Some(AudioFormat::new(48_000, 2, SampleFormat::F32Le)));
        assert!(sink.consume(&ConsumeContext::new(&float)).await.is_err());
        assert_eq!(sink.written.frames, 0, "nothing refused was played");

        let stereo = buffer(Some(AudioFormat::new(48_000, 2, SampleFormat::S16Le)));
        sink.consume(&ConsumeContext::new(&stereo)).await.unwrap();
        let unstated = buffer(None);
        sink.consume(&ConsumeContext::new(&unstated)).await.unwrap();
        assert_eq!(sink.written.frames, 2 * 1024, "both played");
    }

    /// The master holds its first buffer for the playout delay (#347); a
    /// seek during the hold abandons the buffer, which is not played and
    /// fixes no origin.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_seek_during_the_playout_hold_abandons_the_buffer() {
        let Ok(mut sink) = AlsaSink::new("null", AlsaFormat::default()) else {
            eprintln!("skipping: no ALSA null device");
            return;
        };
        sink.segment = Some(crate::event::SegmentEvent::new_time(ClockTime::ZERO, None));

        let base = Arc::new(crate::pipeline::SyncBase::new(ClockTime::ZERO, Some(0)));
        base.set_playout_delay(Duration::from_secs(5));
        let handle =
            crate::pipeline::SyncHandle::new(Arc::clone(&base), crate::pipeline::SyncRole::Master);
        let clock: Arc<dyn Clock> = Arc::new(FixedClock(ClockTime::ZERO));
        let arena = crate::memory::SharedArena::new(4096, 2).unwrap();
        let slot = arena.acquire().unwrap();
        let buffer = crate::buffer::Buffer::new(
            crate::buffer::MemoryHandle::with_len(slot, 4096),
            crate::metadata::Metadata::new(),
        );
        let mut ctx = ConsumeContext::new(&buffer);
        ctx.set_clock(&clock, &handle);

        let seek = Arc::clone(&base);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            seek.note_flush(16);
        });
        let started = std::time::Instant::now();
        sink.consume(&ctx).await.unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "the seek ended the hold"
        );
        assert_eq!(
            sink.written.frames, 0,
            "the abandoned buffer was not played"
        );
        assert!(!base.is_anchored(crate::pipeline::sync::INITIAL_GENERATION));
    }

    #[test]
    fn test_is_available() {
        let available = is_available();
        println!("ALSA available: {}", available);
    }

    /// A clip too short to start the device is started at its end.
    #[test]
    fn a_device_is_started_at_the_end_only_when_it_waits_to_be() {
        assert!(must_start(State::Prepared, 480));
        assert!(!must_start(State::Prepared, 0), "nothing to play");
        assert!(!must_start(State::Running, 480));
        // Played out: an underrun is what the end of a stream looks like.
        assert!(!must_start(State::XRun, 480));
    }

    /// The clock goes on at the end of the stream, for the pictures still to
    /// play, and nothing touches the device again until `finish` or a flush.
    #[tokio::test]
    async fn the_clock_runs_on_from_the_end_of_the_stream() {
        let Ok(mut sink) = AlsaSink::new("null", AlsaFormat::default()) else {
            eprintln!("skipping: no ALSA null device");
            return;
        };
        sink.write_all(&[0u8; 4096]).await.unwrap();
        sink.handle_downstream_event(crate::event::Event::Eos);
        let now = std::time::Instant::now();
        let in_ten = sink.position.now_at(now + Duration::from_secs(10));
        assert!(in_ten >= ClockTime::from_secs(10), "it stopped at {in_ten}");
        let written = sink.written.frames;
        sink.finish(EndReason::Eos).await.unwrap();
        assert_eq!(sink.written.frames, written);

        sink.handle_downstream_event(crate::event::Event::FlushStart);
        assert!(sink.position.unrelease(now).is_none(), "the device's again");
        assert!(sink.written.frames >= 10 * u64::from(sink.format.sample_rate));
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

    /// Flush: the count falls back to what was actually heard, and the
    /// published position cannot jump. Underrun, or a pause the hardware
    /// cannot do: the frames are gone but stream time must step over them.
    #[test]
    fn frames_cancelled_are_taken_back_and_frames_skipped_are_not() {
        for (as_played, expected) in [(false, 5_904), (true, 10_000)] {
            let mut written = Written::default();
            written.frames += 10_000;
            assert_eq!(written.played(4_096), 5_904);
            written.empty(4_096, as_played);
            assert_eq!(written.frames, expected);
            assert_eq!(written.held(4_096), 0, "it is empty");
        }
    }

    /// #951: an empty device that answers a latency holds nothing, however
    /// often it is flushed, whatever emptied it.
    #[test]
    fn a_device_holds_no_more_than_was_written_since_it_was_emptied() {
        const LATENCY: i64 = 941;
        let mut written = Written::default();
        assert_eq!(written.held(LATENCY), 0, "never written to");
        written.go_on_from(10_000);
        for _flush in 0..25 {
            written.empty(LATENCY, false);
        }
        assert_eq!(written.frames, 10_000);
        written.frames += 100;
        assert_eq!(written.held(LATENCY), 100);
        assert_eq!(written.held(-3), 0, "a late report");
        written.empty(LATENCY, true);
        written.empty(LATENCY, false);
        assert_eq!(written.frames, 10_100);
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
