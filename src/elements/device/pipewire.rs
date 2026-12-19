//! PipeWire audio/video capture and playback.
//!
//! PipeWire is the modern multimedia server for Linux, replacing PulseAudio
//! and JACK for audio, and providing video capture (cameras, screen capture).
//!
//! ## Features
//!
//! - Audio capture from microphones
//! - Audio playback to speakers
//! - Video capture from cameras
//!
//! Screen capture is [`ScreenCaptureSrc`](super::ScreenCaptureSrc)'s, which
//! asks the XDG portal and connects through the remote it hands out.
//!
//! ## Example
//!
//! ```rust,ignore
//! use parallax::elements::device::pipewire::{PipeWireSrc, PipeWireTarget};
//!
//! // Audio capture
//! let mic = PipeWireSrc::audio(None)?;  // Default microphone
//!
//! // Camera capture
//! let camera = PipeWireSrc::video(PipeWireTarget::DefaultCamera)?;
//! ```

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use pipewire as pw;
use std::sync::mpsc as std_mpsc;
use tokio::sync::mpsc as tokio_mpsc;

use crate::buffer::{Buffer, MemoryHandle};
use crate::clock::ClockTime;
use crate::element::{AsyncSource, ExecutionHints, ProduceContext, ProduceResult};
use crate::error::Result;
use crate::format::{AudioFormat, MediaFormat, SampleFormat};
use crate::memory::{OutputArena, OutputBudget, SharedSlotRef, defaults};
use crate::metadata::Metadata;
use crate::pipeline::flow::FlowStateHandle;

use super::DeviceError;

mod playback;
pub use playback::PipeWireSink;
pub(in crate::elements::device) mod video_format;

/// Check if PipeWire is available on this system.
pub fn is_available() -> bool {
    // Initialize PipeWire - this always succeeds
    pw::init();
    // Try to create a main loop to verify PipeWire is available
    pw::main_loop::MainLoopRc::new(None).is_ok()
}

/// PipeWire capture target.
#[derive(Debug, Clone)]
pub enum PipeWireTarget {
    /// Default camera device.
    DefaultCamera,
    /// Specific camera by name or serial.
    Camera(String),
    /// Default audio input (microphone).
    DefaultMicrophone,
    /// Specific audio input by name.
    AudioInput(String),
    /// Screen capture (requires portal).
    Screen,
    /// Specific window (requires portal).
    Window(u32),
}

impl PipeWireTarget {
    /// The node this target names, if it names one.
    ///
    /// `TARGET_OBJECT` takes a node name or a serial id; the "default"
    /// variants name nothing and leave the session manager to choose, which
    /// is what they mean.
    pub fn node_name(&self) -> Option<&str> {
        match self {
            Self::Camera(name) | Self::AudioInput(name) => Some(name.as_str()),
            Self::DefaultCamera | Self::DefaultMicrophone | Self::Screen | Self::Window(_) => None,
        }
    }
}

/// PipeWire node information.
#[derive(Debug, Clone)]
pub struct PipeWireNodeInfo {
    /// Node ID.
    pub id: u32,
    /// Node name.
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// Media class (e.g., "Audio/Source", "Video/Source").
    pub media_class: String,
    /// Whether this is a capture device.
    pub is_capture: bool,
    /// Whether this is a playback device.
    pub is_playback: bool,
}

/// Enumerate audio nodes available via PipeWire.
pub fn enumerate_audio_nodes() -> Result<Vec<PipeWireNodeInfo>> {
    // Initialize PipeWire
    pw::init();

    // Create main loop and context in a thread
    // PipeWire requires its own main loop
    let (tx, rx) = std_mpsc::sync_channel::<Vec<PipeWireNodeInfo>>(1);

    thread::spawn(move || {
        let main_loop = match pw::main_loop::MainLoopRc::new(None) {
            Ok(ml) => ml,
            Err(_) => {
                let _ = tx.send(Vec::new());
                return;
            }
        };

        let context = match pw::context::ContextRc::new(&main_loop, None) {
            Ok(ctx) => ctx,
            Err(_) => {
                let _ = tx.send(Vec::new());
                return;
            }
        };

        let core = match context.connect_rc(None) {
            Ok(c) => c,
            Err(_) => {
                let _ = tx.send(Vec::new());
                return;
            }
        };

        let registry = match core.get_registry() {
            Ok(r) => r,
            Err(_) => {
                let _ = tx.send(Vec::new());
                return;
            }
        };
        let collected_nodes = Arc::new(std::sync::Mutex::new(Vec::new()));
        let nodes_clone = collected_nodes.clone();
        let done = Arc::new(AtomicBool::new(false));
        let done_clone = done.clone();

        let _listener = registry
            .add_listener_local()
            .global(move |global| {
                if global.type_ == pw::types::ObjectType::Node
                    && let Some(props) = &global.props
                {
                    let name = props.get("node.name").unwrap_or("unknown").to_string();
                    let description = props.get("node.description").unwrap_or(&name).to_string();
                    let media_class = props.get("media.class").unwrap_or("").to_string();

                    // Filter to audio nodes
                    if media_class.contains("Audio") {
                        let is_capture =
                            media_class.contains("Source") || media_class.contains("Input");
                        let is_playback =
                            media_class.contains("Sink") || media_class.contains("Output");

                        if let Ok(mut nodes) = nodes_clone.lock() {
                            nodes.push(PipeWireNodeInfo {
                                id: global.id,
                                name,
                                description,
                                media_class,
                                is_capture,
                                is_playback,
                            });
                        }
                    }
                }
            })
            .register();

        // Sync to ensure we've received all objects
        let _pending = core.sync(0);

        // Run main loop briefly to collect objects
        for _ in 0..10 {
            main_loop.loop_().iterate(pw::loop_::Timeout::Finite(
                std::time::Duration::from_millis(10),
            ));
            if done_clone.load(Ordering::SeqCst) {
                break;
            }
        }

        let result = collected_nodes
            .lock()
            .map(|n| n.clone())
            .unwrap_or_default();
        let _ = tx.send(result);
    });

    // Wait for enumeration with timeout
    let nodes = rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .unwrap_or_default();

    Ok(nodes)
}

/// Captured buffers the element holds between PipeWire's thread and
/// `produce`. They are slots of its own arena, so the arena is sized for them
/// on top of what the graph asks for.
///
/// Sixteen for audio, where a buffer is a few kilobytes and a quantum is
/// milliseconds. Two for video: every slot is a whole frame, and frames queued
/// in front of a live consumer are only latency.
const AUDIO_QUEUE: usize = 16;
pub(in crate::elements::device) const VIDEO_QUEUE: usize = 2;

/// The longest `produce` waits for a captured buffer before answering
/// `WouldBlock`, which is when the executor looks at its stop flag.
pub(in crate::elements::device) const POLL_SLICE: std::time::Duration =
    std::time::Duration::from_millis(100);

/// What PipeWire's thread needs to turn a mapped buffer into one of ours:
/// the one copy, into a slot of the element's arena (#394). `PipeWireSrc`
/// and `ScreenCaptureSrc` share it.
pub(in crate::elements::device) struct Capture {
    /// The element's name, for its arena's errors and the log.
    element: &'static str,
    /// The element's output arena, shared with the element so the executor's
    /// budget reaches it.
    output: Arc<Mutex<OutputArena>>,
    queue: tokio_mpsc::Sender<Buffer>,
    /// Buffers that found no slot or no room in the queue.
    dropped: Arc<AtomicU64>,
    /// What an audio stream asked the graph for, and so what every buffer
    /// holds. `None` for video, where nothing is asked.
    format: Option<AudioFormat>,
    /// Whether the arena's refusal has been logged: once is enough.
    warned: AtomicBool,
}

impl Capture {
    /// `format` is what an audio stream asked for; `None` for video.
    pub(in crate::elements::device) fn new(
        element: &'static str,
        output: Arc<Mutex<OutputArena>>,
        queue: tokio_mpsc::Sender<Buffer>,
        dropped: Arc<AtomicU64>,
        format: Option<AudioFormat>,
    ) -> Self {
        Self {
            element,
            output,
            queue,
            dropped,
            format,
            warned: AtomicBool::new(false),
        }
    }

    /// Count a buffer that went nowhere.
    pub(in crate::elements::device) fn drop_one(&self) {
        self.dropped.fetch_add(1, Ordering::Relaxed);
    }

    /// A slot of `len` bytes, or `None` — counted — when the arena has none.
    /// A buffer with nowhere to go is dropped: the source is live, and
    /// waiting here would stall PipeWire's loop.
    fn slot(&self, len: usize) -> Option<SharedSlotRef> {
        let slot = {
            let mut output = self.output.lock().unwrap_or_else(|e| e.into_inner());
            output.try_acquire(len, self.element)
        };
        match slot {
            Ok(Some(slot)) => Some(slot),
            Ok(None) => {
                self.drop_one();
                None
            }
            Err(e) => {
                self.drop_one();
                if !self.warned.swap(true, Ordering::Relaxed) {
                    tracing::warn!("{}: {e}", self.element);
                }
                None
            }
        }
    }

    fn send(&self, buffer: Buffer) {
        if self.queue.try_send(buffer).is_err() {
            self.drop_one();
        }
    }

    /// Copy what PipeWire mapped straight into a slot and queue it (#394):
    /// one copy, and nothing asked of the heap. `pts` and `duration` are the
    /// buffer's place on the stream's timeline (#444).
    pub(in crate::elements::device) fn take(
        &self,
        bytes: &[u8],
        pts: ClockTime,
        duration: ClockTime,
    ) {
        let Some(mut slot) = self.slot(bytes.len()) else {
            return;
        };
        slot.data_mut()[..bytes.len()].copy_from_slice(bytes);
        let mut metadata = Metadata::new().with_pts(pts);
        metadata.duration = duration;
        metadata.format = self.format.map(MediaFormat::AudioRaw);
        self.send(Buffer::new(
            MemoryHandle::with_len(slot, bytes.len()),
            metadata,
        ));
    }

    /// A video frame, copied into a slot packed — rows `stride` apart in
    /// `src`, which begins where the chunk says the frame does — and queued
    /// with its geometry, `pts`, and the duration the granted rate gives.
    /// A frame that does not fit what was granted is dropped and counted.
    pub(in crate::elements::device) fn take_frame(
        &self,
        src: &[u8],
        stride: usize,
        granted: &video_format::Granted,
        pts: ClockTime,
    ) {
        let len = granted.frame_len();
        let Some(mut slot) = self.slot(len) else {
            return;
        };
        if granted.copy_packed(src, stride, slot.data_mut()).is_none() {
            self.drop_one();
            return;
        }
        let mut metadata = Metadata::new().with_pts(pts);
        if let Some(duration) = granted.frame_duration() {
            metadata.duration = duration;
        }
        metadata.set_video_dims(granted.width, granted.height, granted.format);
        if let Some(rate) = granted.framerate {
            metadata.set_framerate(rate);
        }
        self.send(Buffer::new(MemoryHandle::with_len(slot, len), metadata));
    }
}

/// Size the capture arena for the graph's budget and the element's own queue.
pub(in crate::elements::device) fn budget_for(
    output: &Mutex<OutputArena>,
    budget: OutputBudget,
    queue: usize,
) {
    // The queue between the capture thread and `produce` holds slots too,
    // and the graph cannot see it. The capture thread starts with the
    // element, so an arena may exist already, built without a budget:
    // it is let go, and the next captured buffer builds the right one
    // (buffers out of the old one keep it alive until they are dropped).
    let mut output = output.lock().unwrap_or_else(|e| e.into_inner());
    output.set_budget(OutputBudget::new(
        budget.downstream_capacity + queue,
        budget.in_flight_margin,
    ));
    output.reset();
}

/// What a capture stream keeps between PipeWire's callbacks: the `Capture`
/// it fills, what it was granted, and where its timeline starts. The user
/// data of the stream's listener, for `PipeWireSrc` and `ScreenCaptureSrc`.
pub(in crate::elements::device) struct CaptureState {
    capture: Capture,
    /// What a video stream was granted; frames before a grant are dropped.
    granted: Option<video_format::Granted>,
    /// PipeWire's timestamp of the first buffer, from which PTS counts.
    first_pts: Option<i64>,
    /// When the first frame came, for a video stream whose buffers carry no
    /// timestamp.
    started: Option<Instant>,
    /// Audio frames seen so far, dropped buffers included, for an audio
    /// stream whose buffers carry no timestamp: a dropped buffer is a gap.
    frames: u64,
    /// Where an unstamped audio buffer is counted from: the end of the last
    /// stamped one, and `frames` there. The start, at zero, until a stamp
    /// is seen.
    counted_from: (ClockTime, u64),
    /// The last stamp a buffer carried, to see one go backwards.
    last_stamp: Option<i64>,
    /// The last video frame's PTS, and when it came: where a frame whose
    /// stamp went backwards goes on from (#609).
    last_frame: Option<(ClockTime, Instant)>,
}

/// How far a video stamp must fall behind the last one, at least, to be
/// PipeWire's clock starting over rather than jitter (#609): a frame, and
/// no less than this.
const RESTART_MIN: ClockTime = ClockTime::from_millis(50);

impl CaptureState {
    pub(in crate::elements::device) fn new(capture: Capture) -> Self {
        Self {
            capture,
            granted: None,
            first_pts: None,
            started: None,
            frames: 0,
            counted_from: (ClockTime::ZERO, 0),
            last_stamp: None,
            last_frame: None,
        }
    }

    /// Read what a stream was granted. Video: the format and size its frames
    /// will have. Audio: PipeWire converts to what was asked, and when it
    /// grants something else the buffers say what they hold.
    pub(in crate::elements::device) fn param_changed(
        &mut self,
        id: u32,
        param: Option<&pw::spa::pod::Pod>,
    ) {
        if id != pw::spa::param::ParamType::Format.as_raw() {
            return;
        }
        let Some(param) = param else { return };
        match self.capture.format {
            // The format in force: the one asked for, or the last grant.
            Some(current) => {
                let Some((rate, channels, spa)) = playback::granted_format(id, Some(param)) else {
                    return;
                };
                let granted = SampleFormat::ALL
                    .into_iter()
                    .find(|&format| playback::spa_format(format) == spa)
                    .zip(u16::try_from(channels).ok())
                    .map(|(format, channels)| AudioFormat::new(rate, channels, format));
                match granted {
                    Some(granted) if granted == current => {}
                    Some(granted) => {
                        tracing::warn!(
                            "{} had {current:?} and was granted {granted:?}",
                            self.capture.element
                        );
                        self.regrant(granted);
                    }
                    None => tracing::warn!(
                        "{} was granted {rate} Hz × {channels} ch {spa:?}, which no sample \
                         format here names; its buffers are labelled as asked",
                        self.capture.element
                    ),
                }
            }
            None => {
                self.granted = video_format::Granted::from_param(param);
                match self.granted {
                    Some(granted) => {
                        tracing::info!("{} granted {granted:?}", self.capture.element)
                    }
                    None => tracing::warn!(
                        "{}: the granted video format is none this source reads; its frames \
                         are dropped",
                        self.capture.element
                    ),
                }
            }
        }
    }

    /// Take a new audio grant. The frames counted so far were at the old
    /// rate: the count is re-based to where they end, so an unstamped
    /// stream's next buffer is counted on from there at the new rate, not
    /// all of them converted at it (#609: the PTS jumped). The old rate is
    /// the format in force, whichever grant set it (review 1073).
    fn regrant(&mut self, granted: AudioFormat) {
        if let Some(old) = self.capture.format
            && granted.sample_rate != old.sample_rate
        {
            self.counted_from = (self.counted(old.sample_rate), self.frames);
        }
        self.capture.format = Some(granted);
    }

    /// Where the next audio buffer starts by the count, at `rate`.
    fn counted(&self, rate: u32) -> ClockTime {
        let (base, base_frames) = self.counted_from;
        base + frames_at(self.frames - base_frames, rate)
    }

    /// One graph cycle: take the buffer PipeWire has for us, if any.
    pub(in crate::elements::device) fn process(&mut self, stream: &pw::stream::Stream) {
        // The raw buffer, for the timestamp in its `spa_meta_header`.
        // SAFETY: dequeued here, and queued back below on every path.
        let raw = unsafe { stream.dequeue_raw_buffer() };
        if raw.is_null() {
            return;
        }
        // SAFETY: `raw` is a buffer this stream just handed out, and stays
        // ours until it is queued back.
        unsafe { self.take(&*raw) };
        // SAFETY: the buffer dequeued above, returned once.
        unsafe { stream.queue_raw_buffer(raw) };
    }

    /// Copy the buffer into a slot through the `Capture`, or count it
    /// dropped.
    ///
    /// # Safety
    ///
    /// `buffer` must be a buffer the stream dequeued and has not had back.
    unsafe fn take(&mut self, buffer: &pw::sys::pw_buffer) {
        // SAFETY: the caller's buffer is dequeued and mapped (MAP_BUFFERS).
        let header = unsafe { header_pts(buffer.buffer) };
        // SAFETY: as above; every pointer is checked before it is read.
        let Some((bytes, stride)) = (unsafe { mapped_data(buffer.buffer) }) else {
            // An audio buffer that cannot be read still covered its samples.
            // Counted, the drop is a gap and not a shift for a stream timed
            // by its samples. A size that does not fit its own mapping says
            // nothing, and is not counted.
            if let Some(format) = self.capture.format
                // SAFETY: as above.
                && let Some(size) = unsafe { stated_size(buffer.buffer) }
            {
                self.frames += (size / format.bytes_per_frame().max(1)) as u64;
            }
            self.capture.drop_one();
            return;
        };
        if bytes.is_empty() {
            return;
        }
        match self.capture.format {
            Some(format) => {
                let frames = (bytes.len() / format.bytes_per_frame().max(1)) as u64;
                let (pts, duration) = self.audio_timing(header, frames, format.sample_rate);
                self.capture.take(bytes, pts, duration);
            }
            None => {
                let Some(granted) = self.granted else {
                    self.capture.drop_one();
                    return;
                };
                // After the grant check: the first frame delivered is the
                // one an unstamped stream's time starts from.
                let pts = self.video_pts(header, granted.frame_duration(), Instant::now());
                // A chunk that states no stride is packed.
                let stride = if stride == 0 {
                    granted.row_bytes()
                } else {
                    stride
                };
                self.capture.take_frame(bytes, stride, &granted, pts);
            }
        }
    }

    /// The time of a buffer PipeWire stamped `pts`, relative to the first.
    fn relative(&mut self, pts: i64) -> ClockTime {
        let first = *self.first_pts.get_or_insert(pts);
        ClockTime::from_nanos(pts.saturating_sub(first).max(0) as u64)
    }

    /// A frame's PTS: PipeWire's own timestamp, relative to the first
    /// frame's, or else time since the first frame came (`now` is when this
    /// one did).
    ///
    /// A stamp behind the last one by more than a frame, and by at least
    /// [`RESTART_MIN`], is PipeWire's clock starting over (a device change,
    /// a suspend), as for audio: the timeline goes on a frame after the last
    /// one (`frame`, the granted rate's duration, or else the time between
    /// the two frames' arrivals: a variable rate has no frame), with a
    /// warning. It used to clamp to zero and stamp every frame from then on
    /// zero (#609). A smaller step back is jitter and is left as it is: read
    /// as a restart, each one put the timeline a frame further ahead for
    /// good.
    fn video_pts(
        &mut self,
        header: Option<i64>,
        frame: Option<ClockTime>,
        now: Instant,
    ) -> ClockTime {
        let pts = match header {
            Some(stamp) => {
                let restart = frame.unwrap_or(ClockTime::ZERO).max(RESTART_MIN);
                let restart = i64::try_from(restart.nanos()).unwrap_or(i64::MAX);
                if let (Some(last), Some((last_pts, arrived))) = (self.last_stamp, self.last_frame)
                    && stamp < last.saturating_sub(restart)
                {
                    let gap = frame.unwrap_or_else(|| {
                        ClockTime::from_nanos(
                            now.saturating_duration_since(arrived).as_nanos() as u64
                        )
                    });
                    let next = last_pts + gap;
                    tracing::warn!(
                        "{}: a timestamp went backwards ({stamp} after {last}); the timeline \
                         goes on from {next:?}",
                        self.capture.element
                    );
                    let next = i64::try_from(next.nanos()).unwrap_or(i64::MAX);
                    self.first_pts = Some(stamp.saturating_sub(next));
                }
                self.last_stamp = Some(stamp);
                self.relative(stamp)
            }
            None => {
                let started = *self.started.get_or_insert(now);
                ClockTime::from_nanos(now.saturating_duration_since(started).as_nanos() as u64)
            }
        };
        self.last_frame = Some((pts, now));
        pts
    }

    /// An audio buffer's PTS and duration: PipeWire's timestamp relative to
    /// the first, or else the samples seen before it — counted whether or
    /// not their buffers found a slot, so a drop leaves a gap where it was
    /// (#444: these were all stamped zero, and a sink that keeps time read
    /// every buffer after the first as overlapping it).
    ///
    /// One timeline, whatever the stamps do. An unstamped buffer is counted
    /// on from the end of the last stamped one, which a device's clock may
    /// have moved off the nominal rate, so a stream that loses its stamps
    /// does not step back to the count. A stamp that first appears after
    /// unstamped buffers is placed where their samples end. A stamp behind
    /// the last one is PipeWire's clock starting over (a device change, a
    /// suspend): the timeline goes on from where the count puts it, with a
    /// warning, rather than back to zero.
    fn audio_timing(
        &mut self,
        header: Option<i64>,
        frames: u64,
        rate: u32,
    ) -> (ClockTime, ClockTime) {
        let at = |n: u64| frames_at(n, rate);
        // Where this buffer starts by the count.
        let counted = self.counted(rate);
        let pts = match header {
            Some(stamp) => {
                let behind = self.last_stamp.is_some_and(|last| stamp < last);
                if behind {
                    tracing::warn!(
                        "{}: a timestamp went backwards ({stamp} after {}); the timeline goes \
                         on from {counted:?}",
                        self.capture.element,
                        self.last_stamp.unwrap_or_default()
                    );
                }
                if self.first_pts.is_none() || behind {
                    let counted = i64::try_from(counted.nanos()).unwrap_or(i64::MAX);
                    self.first_pts = Some(stamp.saturating_sub(counted));
                }
                self.last_stamp = Some(stamp);
                let pts = self.relative(stamp);
                self.counted_from = (pts + at(frames), self.frames + frames);
                pts
            }
            None => counted,
        };
        self.frames += frames;
        (pts, at(frames))
    }
}

/// `n` frames at `rate`, as time.
fn frames_at(n: u64, rate: u32) -> ClockTime {
    ClockTime::from_nanos((u128::from(n) * 1_000_000_000 / u128::from(rate.max(1))) as u64)
}

/// The presentation timestamp PipeWire put in a buffer's `spa_meta_header`,
/// in nanoseconds since an epoch of its own; `None` when there is no header
/// or it says none (-1).
///
/// # Safety
///
/// `spa_buffer` must be null or a buffer of a dequeued, mapped `pw_buffer`.
unsafe fn header_pts(spa_buffer: *const pw::spa::sys::spa_buffer) -> Option<i64> {
    if spa_buffer.is_null() {
        return None;
    }
    // SAFETY: non-null, and the caller guarantees what it points at.
    let buffer = unsafe { &*spa_buffer };
    if buffer.metas.is_null() {
        return None;
    }
    for i in 0..buffer.n_metas as usize {
        // SAFETY: `metas` holds `n_metas` entries.
        let meta = unsafe { &*buffer.metas.add(i) };
        if meta.type_ == pw::spa::sys::SPA_META_Header && !meta.data.is_null() {
            // SAFETY: a header meta's data is a `spa_meta_header`.
            let pts = unsafe { (*(meta.data as *const pw::spa::sys::spa_meta_header)).pts };
            return (pts >= 0).then_some(pts);
        }
    }
    None
}

/// The valid bytes of a buffer's first data — from the chunk's offset, for
/// its size; empty for an empty chunk — and the chunk's stride. `None` for a
/// buffer with no mapped data, a negative stride, or a chunk that says it
/// lies outside its own mapping.
///
/// # Safety
///
/// `spa_buffer` must be null or a buffer of a dequeued, mapped `pw_buffer`;
/// the slice lives as long as that buffer stays dequeued.
unsafe fn mapped_data<'a>(
    spa_buffer: *const pw::spa::sys::spa_buffer,
) -> Option<(&'a [u8], usize)> {
    if spa_buffer.is_null() {
        return None;
    }
    // SAFETY: non-null, and the caller guarantees what it points at.
    let buffer = unsafe { &*spa_buffer };
    if buffer.n_datas == 0 || buffer.datas.is_null() {
        return None;
    }
    // SAFETY: `datas` holds `n_datas` (≥ 1) entries.
    let data = unsafe { &*buffer.datas };
    if data.chunk.is_null() || data.data.is_null() {
        return None;
    }
    // SAFETY: non-null; PipeWire keeps the chunk with its data.
    let chunk = unsafe { &*data.chunk };
    let stride = usize::try_from(chunk.stride).ok()?;
    let (offset, size) = (chunk.offset as usize, chunk.size as usize);
    // SAFETY: MAP_BUFFERS mapped `maxsize` bytes at `data`.
    let mapping =
        unsafe { std::slice::from_raw_parts(data.data as *const u8, data.maxsize as usize) };
    let valid = mapping.get(offset..offset.checked_add(size)?)?;
    Some((valid, stride))
}

/// The bytes a buffer's chunk says it holds, when the chunk can be read and
/// the size fits the data's mapping: what a buffer that [`mapped_data`]
/// cannot read still says about the time it covered.
///
/// # Safety
///
/// As [`mapped_data`].
unsafe fn stated_size(spa_buffer: *const pw::spa::sys::spa_buffer) -> Option<usize> {
    if spa_buffer.is_null() {
        return None;
    }
    // SAFETY: non-null, and the caller guarantees what it points at.
    let buffer = unsafe { &*spa_buffer };
    if buffer.n_datas == 0 || buffer.datas.is_null() {
        return None;
    }
    // SAFETY: `datas` holds `n_datas` (≥ 1) entries.
    let data = unsafe { &*buffer.datas };
    if data.chunk.is_null() {
        return None;
    }
    // SAFETY: non-null; PipeWire keeps the chunk with its data.
    let size = unsafe { (*data.chunk).size };
    (size <= data.maxsize).then_some(size as usize)
}

/// PipeWire audio/video capture source.
pub struct PipeWireSrc {
    /// Receiver for captured buffers.
    receiver: tokio_mpsc::Receiver<Buffer>,
    /// The arena the captured buffers are slots of.
    output: Arc<Mutex<OutputArena>>,
    /// Buffers the capture thread could not keep.
    capture_dropped: Arc<AtomicU64>,
    /// How many captured buffers wait between the thread and `produce`.
    queue: usize,
    /// Sender to request shutdown.
    _shutdown: std_mpsc::SyncSender<()>,
    /// Thread handle.
    _thread: Option<thread::JoinHandle<()>>,
    /// Flow state handle for downstream backpressure monitoring.
    flow_state: Option<FlowStateHandle>,
    /// Frames/samples dropped due to backpressure.
    frames_dropped: u64,
}

impl PipeWireSrc {
    /// Create an audio capture source.
    ///
    /// # Arguments
    ///
    /// * `device` - Device name, or None for default microphone.
    ///
    /// Captures 48 kHz stereo S16; [`audio_with_format`](Self::audio_with_format)
    /// asks for something else.
    pub fn audio(device: Option<&str>) -> Result<Self> {
        Self::audio_with_format(device, AudioFormat::new(48_000, 2, SampleFormat::S16Le))
    }

    /// An audio capture source that asks the graph for `format`. PipeWire
    /// converts whatever the device produces, so this is what the buffers
    /// hold, and what their metadata says.
    pub fn audio_with_format(device: Option<&str>, format: AudioFormat) -> Result<Self> {
        let target = match device {
            Some(name) => PipeWireTarget::AudioInput(name.to_string()),
            None => PipeWireTarget::DefaultMicrophone,
        };
        // Refused here rather than on the capture thread, where the only
        // place to say so is the log.
        playback::format_pod(&format)
            .map_err(|e| DeviceError::PipeWire(format!("capture: {e}")))?;
        Self::new(target, Some(format))
    }

    /// Create a video capture source.
    ///
    /// # Arguments
    ///
    /// * `target` - The capture target: a camera's node, or the default one.
    ///
    /// The stream offers what a camera sends raw — YUY2 and UYVY, then packed
    /// RGB (MJPG is compressed, and not offered) — and each frame leaves
    /// packed, in the format and size PipeWire granted, with PTS from the
    /// buffer's own timestamp and, at a fixed rate, a duration (#444).
    pub fn video(target: PipeWireTarget) -> Result<Self> {
        Self::new(target, None)
    }

    /// Internal constructor.
    fn new(target: PipeWireTarget, format: Option<AudioFormat>) -> Result<Self> {
        pw::init();

        let queue = if format.is_some() {
            AUDIO_QUEUE
        } else {
            VIDEO_QUEUE
        };
        let (buffer_tx, buffer_rx) = tokio_mpsc::channel::<Buffer>(queue);
        let (shutdown_tx, shutdown_rx) = std_mpsc::sync_channel::<()>(1);

        // A frame's size is whatever the device negotiated, and nothing says
        // it before the first one arrives: the arena is built for that one and
        // rebuilt if a larger one follows.
        let output = Arc::new(Mutex::new(
            OutputArena::new(defaults::SOURCE_SLOT_COUNT).grow_to_fit(),
        ));
        let capture_dropped = Arc::new(AtomicU64::new(0));
        let capture = Capture::new(
            "pipewiresrc",
            output.clone(),
            buffer_tx,
            capture_dropped.clone(),
            format,
        );

        let target_clone = target.clone();
        let thread = thread::spawn(move || {
            Self::capture_thread(target_clone, capture, shutdown_rx);
        });

        Ok(Self {
            receiver: buffer_rx,
            output,
            capture_dropped,
            queue,
            _shutdown: shutdown_tx,
            _thread: Some(thread),
            flow_state: None,
            frames_dropped: 0,
        })
    }

    /// Set the flow state handle for downstream backpressure monitoring.
    ///
    /// When set, the source will check this handle before producing data.
    /// If downstream signals backpressure (Busy), data will be dropped
    /// to prevent lag buildup.
    pub fn set_flow_state(&mut self, handle: FlowStateHandle) {
        self.flow_state = Some(handle);
    }

    /// Get the number of frames/samples dropped: those let go under
    /// backpressure, and those the capture thread had no slot or no room for.
    pub fn frames_dropped(&self) -> u64 {
        self.frames_dropped + self.capture_dropped.load(Ordering::Relaxed)
    }

    /// Main capture thread.
    fn capture_thread(
        target: PipeWireTarget,
        capture: Capture,
        shutdown_rx: std_mpsc::Receiver<()>,
    ) {
        let main_loop = match pw::main_loop::MainLoopRc::new(None) {
            Ok(ml) => ml,
            Err(e) => {
                tracing::error!("Failed to create PipeWire main loop: {}", e);
                return;
            }
        };

        let context = match pw::context::ContextRc::new(&main_loop, None) {
            Ok(ctx) => ctx,
            Err(e) => {
                tracing::error!("Failed to create PipeWire context: {}", e);
                return;
            }
        };

        let core = match context.connect_rc(None) {
            Ok(c) => c,
            Err(e) => {
                tracing::error!("Failed to connect to PipeWire: {}", e);
                return;
            }
        };

        // Determine stream properties based on target
        let (media_type, media_category) = match &target {
            PipeWireTarget::DefaultMicrophone | PipeWireTarget::AudioInput(_) => {
                ("Audio", "Capture")
            }
            PipeWireTarget::DefaultCamera | PipeWireTarget::Camera(_) => ("Video", "Capture"),
            PipeWireTarget::Screen | PipeWireTarget::Window(_) => ("Video", "Capture"),
        };

        let mut props = pw::properties::properties! {
            *pw::keys::MEDIA_TYPE => media_type,
            *pw::keys::MEDIA_CATEGORY => media_category,
            *pw::keys::MEDIA_ROLE => "Production",
        };
        // Same hole as the playback side had (#284): the named device was
        // carried this far and then dropped, so `PipeWireSrc::audio(Some(..))`
        // captured from whatever the session manager picked.
        if let Some(name) = target.node_name() {
            props.insert(*pw::keys::TARGET_OBJECT, name);
            tracing::debug!("pipewire capture targeting '{name}'");
        }

        let format = capture.format;
        let stream = match pw::stream::StreamRc::new(core, "parallax-capture", props) {
            Ok(s) => s,
            Err(e) => {
                tracing::error!("Failed to create PipeWire stream: {}", e);
                return;
            }
        };

        let _listener = stream
            .add_local_listener_with_user_data(CaptureState::new(capture))
            .param_changed(|_stream, state, id, param| state.param_changed(id, param))
            .process(|stream, state| state.process(stream))
            .register();

        // Each stream says what it takes: with no format offered there is
        // nothing to negotiate, the stream is never linked and no buffer ever
        // arrives. An audio stream asks for its one format, which PipeWire
        // converts to; a video stream offers what a camera sends raw (#444).
        let pod = match format.as_ref() {
            Some(format) => playback::format_pod(format),
            None => video_format::enum_format_pod(&video_format::CAMERA_FORMATS),
        };
        let pod = match pod {
            Ok(pod) => pod,
            Err(e) => {
                tracing::error!("pipewire capture: {e}");
                return;
            }
        };
        let mut params: Vec<&pw::spa::pod::Pod> =
            pw::spa::pod::Pod::from_bytes(&pod).into_iter().collect();

        if let Err(e) = stream.connect(
            pw::spa::utils::Direction::Input,
            None,
            pw::stream::StreamFlags::AUTOCONNECT | pw::stream::StreamFlags::MAP_BUFFERS,
            &mut params,
        ) {
            tracing::error!("Failed to connect PipeWire stream: {:?}", e);
            return;
        }

        // Run main loop until shutdown
        loop {
            // Check for shutdown
            // Break on an explicit shutdown message OR a dropped sender:
            // `_shutdown` is never sent to, it is dropped with the element,
            // so Disconnected IS the shutdown signal.
            //
            // This used to read `if shutdown_rx.try_recv().is_ok() { break }`,
            // which was wrong twice over: kanal answered `Ok(None)` on an
            // empty-but-open channel, so both PipeWire main loops broke on
            // their first iteration and the elements never actually ran — and
            // it would have missed the drop-based shutdown even so.
            match shutdown_rx.try_recv() {
                Ok(()) | Err(std_mpsc::TryRecvError::Disconnected) => break,
                Err(std_mpsc::TryRecvError::Empty) => {}
            }

            main_loop.loop_().iterate(pw::loop_::Timeout::Finite(
                std::time::Duration::from_millis(10),
            ));
        }
    }
}

impl AsyncSource for PipeWireSrc {
    async fn produce(&mut self, _ctx: &mut ProduceContext<'_>) -> Result<ProduceResult> {
        // Check for downstream backpressure before receiving
        // PipeWire is a live source - dropping data is better than accumulating lag
        if let Some(ref flow_state) = self.flow_state
            && !flow_state.should_produce()
        {
            // Drop this buffer due to backpressure
            self.frames_dropped += 1;
            flow_state.record_drop();

            if self.frames_dropped == 1 || self.frames_dropped.is_multiple_of(30) {
                tracing::warn!(
                    "PipeWire: dropping data due to backpressure (total dropped: {})",
                    self.frames_dropped
                );
            }

            // Drain one buffer from the receiver to keep the capture thread running
            let _ = tokio::time::timeout(POLL_SLICE, self.receiver.recv()).await;

            return Ok(ProduceResult::WouldBlock);
        }

        // A source inside an await is not interrupted by `stop()`: the wait is
        // bounded, so a stream that sends nothing does not hold the run open.
        match tokio::time::timeout(POLL_SLICE, self.receiver.recv()).await {
            // Already a slot of this element's arena: the capture thread
            // copied the device's bytes into it (#394).
            Ok(Some(buffer)) => Ok(ProduceResult::OwnBuffer(buffer)),
            Ok(None) => Ok(ProduceResult::Eos),
            Err(_) => Ok(ProduceResult::WouldBlock),
        }
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        budget_for(&self.output, budget, self.queue);
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::io_bound()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_available() {
        // Just verify this doesn't panic
        let available = is_available();
        println!("PipeWire available: {}", available);
    }

    fn capture(queue: usize) -> (Capture, tokio_mpsc::Receiver<Buffer>) {
        let (tx, rx) = tokio_mpsc::channel(queue);
        let capture = Capture::new(
            "test",
            Arc::new(Mutex::new(OutputArena::new(4).grow_to_fit())),
            tx,
            Arc::new(AtomicU64::new(0)),
            None,
        );
        (capture, rx)
    }

    #[test]
    fn a_captured_frame_is_packed_and_says_its_geometry_and_timing() {
        use crate::format::{Framerate, PixelFormat};
        let (capture, mut rx) = capture(4);
        let granted =
            video_format::Granted::new(PixelFormat::Rgb24, 2, 2, Framerate::FPS_30).unwrap();
        // Rows of six bytes, eight apart.
        let src = [1, 2, 3, 4, 5, 6, 0, 0, 7, 8, 9, 10, 11, 12];
        capture.take_frame(&src, 8, &granted, ClockTime::from_millis(40));
        let frame = rx.try_recv().expect("queued");
        assert_eq!(frame.as_bytes(), &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        let meta = frame.metadata();
        assert_eq!(meta.video_dims(), Some((2, 2)));
        assert_eq!(meta.video_pixel_format(), Some(PixelFormat::Rgb24));
        assert_eq!(meta.pts, ClockTime::from_millis(40));
        assert_eq!(meta.duration, ClockTime::from_nanos(33_333_333));
        assert!(frame.memory().ipc_ref().is_some(), "a slot of the arena");
    }

    /// Unstamped audio is timed by the samples before it.
    #[test]
    fn audio_with_no_timestamps_is_timed_by_its_samples() {
        let (capture, _rx) = capture(4);
        let mut state = CaptureState::new(capture);
        // 480 frames at 48 kHz are 10 ms each.
        assert_eq!(
            state.audio_timing(None, 480, 48_000),
            (ClockTime::ZERO, ClockTime::from_millis(10))
        );
        assert_eq!(
            state.audio_timing(None, 480, 48_000).0,
            ClockTime::from_millis(10)
        );
        assert_eq!(
            state.audio_timing(None, 480, 48_000).0,
            ClockTime::from_millis(20)
        );
    }

    /// #444 review: stamps that have drifted from the nominal rate, then
    /// stop, are counted on from the end of the last stamped buffer, not
    /// from the sample count, which would step back.
    #[test]
    fn audio_that_loses_its_stamps_goes_on_from_the_last_one() {
        let (capture, _rx) = capture(4);
        let mut state = CaptureState::new(capture);
        let base = 3_000_000_000_i64;
        assert_eq!(
            state.audio_timing(Some(base), 480, 48_000).0,
            ClockTime::ZERO
        );
        // The device runs slow: 10.5 ms between buffers of 10 ms.
        assert_eq!(
            state.audio_timing(Some(base + 10_500_000), 480, 48_000).0,
            ClockTime::from_micros(10_500)
        );
        assert_eq!(
            state.audio_timing(None, 480, 48_000).0,
            ClockTime::from_micros(20_500)
        );
        assert_eq!(
            state.audio_timing(None, 480, 48_000).0,
            ClockTime::from_micros(30_500)
        );
    }

    /// #444 review: a stamp behind the last one is PipeWire's clock
    /// starting over, and the timeline goes on instead of going back.
    #[test]
    fn a_stamp_that_goes_backwards_does_not_take_the_timeline_back() {
        let (capture, _rx) = capture(4);
        let mut state = CaptureState::new(capture);
        let base = 9_000_000_000_i64;
        assert_eq!(
            state.audio_timing(Some(base), 480, 48_000).0,
            ClockTime::ZERO
        );
        assert_eq!(
            state.audio_timing(Some(base + 10_000_000), 480, 48_000).0,
            ClockTime::from_millis(10)
        );
        let reset = 1_000_000_i64;
        assert_eq!(
            state.audio_timing(Some(reset), 480, 48_000).0,
            ClockTime::from_millis(20)
        );
        assert_eq!(
            state.audio_timing(Some(reset + 10_000_000), 480, 48_000).0,
            ClockTime::from_millis(30)
        );
    }

    /// #609: a grant that changes the rate mid-stream re-bases the count.
    /// The frames counted at 48 kHz were converted at the new rate, so an
    /// unstamped stream's PTS jumped at the change.
    #[test]
    fn a_new_rate_counts_on_from_where_the_old_one_ended() {
        let (capture, _rx) = capture(4);
        let mut state = CaptureState::new(capture);
        let format = AudioFormat::new(48_000, 2, SampleFormat::F32Le);
        state.capture.format = Some(format);
        for _ in 0..3 {
            state.audio_timing(None, 480, 48_000);
        }
        // 30 ms at 48 kHz; then the graph grants 44.1 kHz.
        state.regrant(AudioFormat::new(44_100, 2, SampleFormat::F32Le));
        let (pts, duration) = state.audio_timing(None, 441, 44_100);
        assert_eq!(pts, ClockTime::from_millis(30), "where the old rate ended");
        assert_eq!(duration, ClockTime::from_millis(10));
        assert_eq!(
            state.audio_timing(None, 441, 44_100).0,
            ClockTime::from_millis(40)
        );
        // A second grant counts on from the first grant's rate, not the one
        // asked for, and a grant back to the asked rate re-bases too
        // (review 1073).
        state.regrant(AudioFormat::new(32_000, 2, SampleFormat::F32Le));
        assert_eq!(
            state.audio_timing(None, 320, 32_000).0,
            ClockTime::from_millis(50)
        );
        state.regrant(format);
        assert_eq!(
            state.audio_timing(None, 480, 48_000).0,
            ClockTime::from_millis(60)
        );
        assert_eq!(
            state.audio_timing(None, 480, 48_000).0,
            ClockTime::from_millis(70)
        );
    }

    /// #609: a video stamp behind the last one goes on a frame after the
    /// last frame. It clamped to zero, and every frame after it was zero.
    #[test]
    fn a_video_stamp_that_goes_backwards_does_not_take_the_timeline_back() {
        let (rated, _rx) = capture(4);
        let mut state = CaptureState::new(rated);
        let frame = Some(ClockTime::from_millis(40));
        let base = 5_000_000_000_i64;
        let t0 = Instant::now();
        let at = |ms: u64| t0 + std::time::Duration::from_millis(ms);
        assert_eq!(state.video_pts(Some(base), frame, at(0)), ClockTime::ZERO);
        assert_eq!(
            state.video_pts(Some(base + 40_000_000), frame, at(40)),
            ClockTime::from_millis(40)
        );
        let reset = 2_000_000_i64;
        assert_eq!(
            state.video_pts(Some(reset), frame, at(80)),
            ClockTime::from_millis(80)
        );
        assert_eq!(
            state.video_pts(Some(reset + 40_000_000), frame, at(120)),
            ClockTime::from_millis(120)
        );
        // With no rate granted (a variable rate), the time between the
        // frames' arrivals stands in for a frame (before review: the last
        // step between stamps did). An idle screen sent frames 10 s apart,
        // then the clock restarted a second later: 11 s, not 20.
        let (unrated, _rx) = capture(4);
        let mut state = CaptureState::new(unrated);
        state.video_pts(Some(base), None, at(0));
        state.video_pts(Some(base + 10_000_000_000), None, at(10_000));
        assert_eq!(
            state.video_pts(Some(reset), None, at(11_000)),
            ClockTime::from_secs(11)
        );
        // A restart at the second frame has no step to go by: it was zero,
        // and the frame repeated the first one's PTS.
        let (unrated, _rx) = capture(4);
        let mut state = CaptureState::new(unrated);
        state.video_pts(Some(base), None, at(0));
        assert_eq!(
            state.video_pts(Some(reset), None, at(30)),
            ClockTime::from_millis(30)
        );
    }

    /// A stamp a little behind the last one is jitter, not a restart
    /// (#609, before review): read as a restart it put every frame after it
    /// 41 ms ahead of PipeWire's clock, and each further step back added a
    /// frame more.
    #[test]
    fn a_stamp_a_little_behind_is_left_as_it_is() {
        let (rated, _rx) = capture(4);
        let mut state = CaptureState::new(rated);
        let frame = Some(ClockTime::from_millis(40));
        let t0 = Instant::now();
        let at = |ms: u64| t0 + std::time::Duration::from_millis(ms);
        let base = 5_000_000_000_i64;
        let pts: Vec<ClockTime> = [(0, 0), (40, 40), (39, 80), (80, 120)]
            .into_iter()
            .map(|(stamp_ms, arrived)| {
                state.video_pts(Some(base + stamp_ms * 1_000_000), frame, at(arrived as u64))
            })
            .collect();
        assert_eq!(
            pts,
            [0, 40, 39, 80].map(ClockTime::from_millis),
            "no lasting offset"
        );
    }

    /// A raw PipeWire buffer of one data block holding `size` bytes, its
    /// memory mapped (`Some`) or not (`None`).
    struct RawBuffer {
        _chunk: Box<pw::spa::sys::spa_chunk>,
        _data: Box<pw::spa::sys::spa_data>,
        _spa: Box<pw::spa::sys::spa_buffer>,
        pw: pw::sys::pw_buffer,
        _bytes: Option<Vec<u8>>,
    }

    fn raw_buffer(size: u32, mapped: bool) -> RawBuffer {
        // SAFETY: plain C structs, for which all zeroes is a valid value.
        let mut chunk: Box<pw::spa::sys::spa_chunk> = Box::new(unsafe { std::mem::zeroed() });
        chunk.size = size;
        let mut bytes = mapped.then(|| vec![0u8; size as usize]);
        // SAFETY: as above.
        let mut data: Box<pw::spa::sys::spa_data> = Box::new(unsafe { std::mem::zeroed() });
        data.maxsize = size;
        data.chunk = &mut *chunk;
        if let Some(bytes) = &mut bytes {
            data.data = bytes.as_mut_ptr().cast();
        }
        // SAFETY: as above.
        let mut spa: Box<pw::spa::sys::spa_buffer> = Box::new(unsafe { std::mem::zeroed() });
        spa.n_datas = 1;
        spa.datas = &mut *data;
        // SAFETY: as above.
        let mut pw: pw::sys::pw_buffer = unsafe { std::mem::zeroed() };
        pw.buffer = &mut *spa;
        RawBuffer {
            _chunk: chunk,
            _data: data,
            _spa: spa,
            pw,
            _bytes: bytes,
        }
    }

    /// #444 review: an audio buffer dropped because the queue to `produce`
    /// is full leaves a gap where it was: the buffer after it is timed by
    /// the samples of both.
    #[test]
    fn an_audio_buffer_with_nowhere_to_go_leaves_a_gap() {
        let format = AudioFormat::new(48_000, 2, SampleFormat::S16Le);
        let (tx, mut rx) = tokio_mpsc::channel(1);
        let dropped = Arc::new(AtomicU64::new(0));
        let capture = Capture::new(
            "test",
            Arc::new(Mutex::new(OutputArena::new(4).grow_to_fit())),
            tx,
            dropped.clone(),
            Some(format),
        );
        let mut state = CaptureState::new(capture);
        // 480 frames of four bytes: 10 ms each.
        let buffers: Vec<_> = (0..3).map(|_| raw_buffer(1920, true)).collect();
        // SAFETY: each buffer is built whole above and outlives the call.
        unsafe {
            state.take(&buffers[0].pw);
            // The queue holds one: this one has nowhere to go.
            state.take(&buffers[1].pw);
        }
        assert_eq!(dropped.load(Ordering::Relaxed), 1);
        let first = rx.try_recv().expect("the first buffer");
        // SAFETY: as above.
        unsafe { state.take(&buffers[2].pw) };
        let next = rx.try_recv().expect("the buffer after the drop");
        assert_eq!(first.metadata().pts, ClockTime::ZERO);
        assert_eq!(next.metadata().pts, ClockTime::from_millis(20));
    }

    /// #444 review: an audio buffer whose memory cannot be read is dropped,
    /// and the samples it covered still count, so the buffer after it is
    /// timed where it belongs.
    #[test]
    fn an_unreadable_audio_buffer_is_a_gap_not_a_shift() {
        let format = AudioFormat::new(48_000, 2, SampleFormat::S16Le);
        let (tx, mut rx) = tokio_mpsc::channel(4);
        let dropped = Arc::new(AtomicU64::new(0));
        let capture = Capture::new(
            "test",
            Arc::new(Mutex::new(OutputArena::new(4).grow_to_fit())),
            tx,
            dropped.clone(),
            Some(format),
        );
        let mut state = CaptureState::new(capture);
        // 480 frames of four bytes: 10 ms each.
        let read = raw_buffer(1920, true);
        let unreadable = raw_buffer(1920, false);
        let after = raw_buffer(1920, true);
        // SAFETY: each buffer is built whole above and outlives the call.
        unsafe {
            state.take(&read.pw);
            state.take(&unreadable.pw);
            state.take(&after.pw);
        }
        assert_eq!(dropped.load(Ordering::Relaxed), 1);
        let first = rx.try_recv().expect("the first buffer");
        let next = rx.try_recv().expect("the buffer after the drop");
        assert_eq!(first.metadata().pts, ClockTime::ZERO);
        assert_eq!(next.metadata().pts, ClockTime::from_millis(20));
    }

    /// #444 review: a stream whose stamps appear only after some buffers
    /// keeps one timeline: the first stamp is placed where the samples
    /// counted before it end.
    #[test]
    fn a_stamp_that_appears_late_continues_the_counted_timeline() {
        let (capture, _rx) = capture(4);
        let mut state = CaptureState::new(capture);
        assert_eq!(state.audio_timing(None, 480, 48_000).0, ClockTime::ZERO);
        assert_eq!(
            state.audio_timing(None, 480, 48_000).0,
            ClockTime::from_millis(10)
        );
        let base = 7_000_000_000_i64;
        assert_eq!(
            state.audio_timing(Some(base), 480, 48_000).0,
            ClockTime::from_millis(20)
        );
        assert_eq!(
            state.audio_timing(Some(base + 10_000_000), 480, 48_000).0,
            ClockTime::from_millis(30)
        );
        // And losing them again carries on by the samples.
        assert_eq!(
            state.audio_timing(None, 480, 48_000).0,
            ClockTime::from_millis(40)
        );
    }

    #[test]
    fn a_stamped_buffer_is_timed_from_the_first_stamp() {
        let (capture, _rx) = capture(4);
        let mut state = CaptureState::new(capture);
        let base = 5_000_000_000_i64;
        assert_eq!(
            state.audio_timing(Some(base), 480, 48_000).0,
            ClockTime::ZERO
        );
        assert_eq!(
            state.audio_timing(Some(base + 20_000_000), 480, 48_000).0,
            ClockTime::from_millis(20)
        );
        assert_eq!(
            state.video_pts(Some(base + 40_000_000), None, Instant::now()),
            ClockTime::from_millis(40)
        );
    }

    #[test]
    fn an_audio_buffer_carries_its_timing() {
        let (capture, mut rx) = capture(4);
        capture.take(
            &[0; 8],
            ClockTime::from_millis(30),
            ClockTime::from_millis(10),
        );
        let buffer = rx.try_recv().expect("queued");
        assert_eq!(buffer.metadata().pts, ClockTime::from_millis(30));
        assert_eq!(buffer.metadata().duration, ClockTime::from_millis(10));
    }

    #[test]
    fn a_frame_shorter_than_its_grant_is_dropped_and_counted() {
        use crate::format::{Framerate, PixelFormat};
        let (capture, mut rx) = capture(4);
        let granted =
            video_format::Granted::new(PixelFormat::Bgra, 4, 4, Framerate::new(0, 1)).unwrap();
        capture.take_frame(&[0; 20], 16, &granted, ClockTime::ZERO);
        assert!(rx.try_recv().is_err());
        assert_eq!(capture.dropped.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_captured_pipewire_buffer_is_a_slot_holding_its_bytes() {
        let (capture, mut rx) = capture(4);
        capture.take(&[1, 2, 3, 4, 5], ClockTime::ZERO, ClockTime::ZERO);
        let buffer = rx.try_recv().expect("queued");
        assert_eq!(buffer.as_bytes(), &[1, 2, 3, 4, 5]);
        assert!(
            buffer.memory().ipc_ref().is_some(),
            "arena-backed, so it can cross a process"
        );
        assert_eq!(capture.dropped.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_captured_pipewire_buffer_says_the_format_the_stream_asked_for() {
        let (mut capture, mut rx) = capture(4);
        let format = AudioFormat::new(44_100, 1, SampleFormat::F32Le);
        capture.format = Some(format);
        capture.take(&[0; 8], ClockTime::ZERO, ClockTime::ZERO);
        let buffer = rx.try_recv().expect("queued");
        assert_eq!(
            buffer.metadata().format,
            Some(MediaFormat::AudioRaw(format))
        );
    }

    #[test]
    fn the_pipewire_arena_built_before_the_budget_is_rebuilt_for_it() {
        // The capture thread starts with the element, so a buffer can arrive
        // before the executor's budget does.
        let (capture, mut rx) = capture(16);
        capture.take(&[1; 8], ClockTime::ZERO, ClockTime::ZERO);
        let early = rx.try_recv().expect("queued");
        budget_for(&capture.output, OutputBudget::new(2, 1), 3);
        // Budget 2 + queue 3 + margin 1: six buffers held at once, where the
        // arena built without a budget had four slots; and it still grows.
        let held: Vec<Buffer> = (0..6)
            .map(|n| {
                capture.take(&[n; 64], ClockTime::ZERO, ClockTime::ZERO);
                rx.try_recv()
                    .expect("a slot for every buffer the budget covers")
            })
            .collect();
        assert_eq!(capture.dropped.load(Ordering::Relaxed), 0);
        assert_eq!(
            early.as_bytes(),
            &[1; 8],
            "the old arena outlives its buffers"
        );
        drop(held);
        capture.take(&[9; 4096], ClockTime::ZERO, ClockTime::ZERO);
        assert_eq!(rx.try_recv().expect("grown").len(), 4096);
    }

    #[test]
    fn a_larger_pipewire_buffer_than_the_first_still_fits() {
        // The old path copied into a slot sized for a 1080p RGB frame and
        // indexed past it for anything larger.
        let (capture, mut rx) = capture(4);
        capture.take(&[7; 16], ClockTime::ZERO, ClockTime::ZERO);
        capture.take(&[9; 4096], ClockTime::ZERO, ClockTime::ZERO);
        assert_eq!(rx.try_recv().expect("first").as_bytes(), &[7; 16]);
        assert_eq!(rx.try_recv().expect("second").as_bytes(), &[9; 4096][..]);
    }

    #[test]
    fn pipewire_capture_with_nowhere_to_put_a_buffer_drops_and_counts() {
        // Queue of one: the second has no room. Then nobody reads, and with
        // the arena's slots all held the rest find none.
        let (capture, mut rx) = capture(1);
        capture.take(&[1; 8], ClockTime::ZERO, ClockTime::ZERO);
        capture.take(&[2; 8], ClockTime::ZERO, ClockTime::ZERO);
        assert_eq!(capture.dropped.load(Ordering::Relaxed), 1);
        let held: Vec<Buffer> = std::iter::from_fn(|| {
            let buffer = rx.try_recv().ok()?;
            capture.take(&[3; 8], ClockTime::ZERO, ClockTime::ZERO);
            Some(buffer)
        })
        .collect();
        assert!(held.len() <= 4, "no more buffers than the arena has slots");
        let before = capture.dropped.load(Ordering::Relaxed);
        capture.take(&[4; 8], ClockTime::ZERO, ClockTime::ZERO);
        capture.take(&[4; 8], ClockTime::ZERO, ClockTime::ZERO);
        assert!(capture.dropped.load(Ordering::Relaxed) > before);
        drop(held);
    }

    #[test]
    fn test_enumerate_audio_nodes() {
        if !is_available() {
            println!("PipeWire not available, skipping");
            return;
        }

        match enumerate_audio_nodes() {
            Ok(nodes) => {
                println!("Found {} audio nodes:", nodes.len());
                for node in &nodes {
                    println!(
                        "  [{}] {} - {} (capture: {}, playback: {})",
                        node.id, node.name, node.media_class, node.is_capture, node.is_playback
                    );
                }
            }
            Err(e) => {
                println!("Failed to enumerate: {}", e);
            }
        }
    }
}
