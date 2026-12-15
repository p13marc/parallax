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
//! - Screen capture via XDG portal (Wayland)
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
//!
//! // Screen capture (requires user permission via portal)
//! let screen = PipeWireSrc::screen_capture().await?;
//! ```

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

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
        output: Arc<Mutex<OutputArena>>,
        queue: tokio_mpsc::Sender<Buffer>,
        dropped: Arc<AtomicU64>,
        format: Option<AudioFormat>,
    ) -> Self {
        Self {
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
            output.try_acquire(len, "pipewiresrc")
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
                    tracing::warn!("pipewire capture: {e}");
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
    /// one copy, and nothing asked of the heap.
    pub(in crate::elements::device) fn take(&self, bytes: &[u8]) {
        let Some(mut slot) = self.slot(bytes.len()) else {
            return;
        };
        slot.data_mut()[..bytes.len()].copy_from_slice(bytes);
        let mut metadata = Metadata::default();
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
    /// * `target` - The capture target (camera, screen, etc.).
    ///
    /// **Not verified against a device.** The stream offers PipeWire no video
    /// format and the buffers carry no geometry; an audio stream that offered
    /// none was never linked, and the same may hold here.
    pub fn video(target: PipeWireTarget) -> Result<Self> {
        Self::new(target, None)
    }

    /// Create a screen capture source.
    ///
    /// This will request permission via the XDG portal on Wayland.
    #[cfg(feature = "screen-capture")]
    pub async fn screen_capture() -> Result<Self> {
        // Use ashpd to request screen capture permission
        use ashpd::desktop::screencast::{
            CursorMode, Screencast, SelectSourcesOptions, SourceType, StartCastOptions,
        };
        use ashpd::desktop::{CreateSessionOptions, PersistMode};

        let proxy = Screencast::new()
            .await
            .map_err(|e| DeviceError::PipeWire(e.to_string()))?;

        let session = proxy
            .create_session(CreateSessionOptions::default())
            .await
            .map_err(|e| DeviceError::PipeWire(e.to_string()))?;

        proxy
            .select_sources(
                &session,
                SelectSourcesOptions::default()
                    .set_cursor_mode(CursorMode::EMBEDDED)
                    .set_sources(SourceType::MONITOR | SourceType::WINDOW)
                    .set_multiple(true)
                    .set_persist_mode(PersistMode::DoNot),
            )
            .await
            .map_err(|e| DeviceError::PipeWire(e.to_string()))?;

        let response = proxy
            .start(&session, None, StartCastOptions::default())
            .await
            .map_err(|e| DeviceError::PipeWire(e.to_string()))?
            .response()
            .map_err(|_| DeviceError::PortalDenied)?;

        let streams = response.streams();
        if streams.is_empty() {
            return Err(DeviceError::PortalDenied.into());
        }

        let node_id = streams[0].pipe_wire_node_id();
        Self::new_with_node_id(node_id)
    }

    /// Create a source for a specific PipeWire node ID.
    #[cfg(feature = "screen-capture")]
    fn new_with_node_id(node_id: u32) -> Result<Self> {
        Self::new(PipeWireTarget::Camera(format!("node:{}", node_id)), None)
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
        let capture = Capture::new(output.clone(), buffer_tx, capture_dropped.clone(), format);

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
            .add_local_listener_with_user_data(())
            .process(move |stream, _| {
                // Get buffer from stream
                if let Some(mut pw_buffer) = stream.dequeue_buffer()
                    && let Some(data) = pw_buffer.datas_mut().first_mut()
                {
                    let chunk = data.chunk();
                    let size = chunk.size() as usize;
                    // Where the valid bytes begin in the mapping: not always
                    // its start.
                    let offset = chunk.offset() as usize;
                    if size > 0
                        && let Some(slice) = data.data()
                    {
                        match slice.get(offset..offset.saturating_add(size)) {
                            Some(bytes) => capture.take(bytes),
                            // A chunk that says it lies outside its own
                            // mapping: nothing to copy, and it is counted.
                            None => capture.drop_one(),
                        }
                    }
                }
            })
            .register();

        // An audio stream says what it wants: with no format offered there is
        // nothing to negotiate, the stream is never linked and no buffer ever
        // arrives. Video offers none and takes what the node sends.
        let pod = match format.as_ref().map(playback::format_pod) {
            Some(Ok(pod)) => Some(pod),
            Some(Err(e)) => {
                tracing::error!("pipewire capture: {e}");
                return;
            }
            None => None,
        };
        let mut params: Vec<&pw::spa::pod::Pod> = pod
            .as_deref()
            .and_then(pw::spa::pod::Pod::from_bytes)
            .into_iter()
            .collect();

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
        capture.take(&[1, 2, 3, 4, 5]);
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
        capture.take(&[0; 8]);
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
        capture.take(&[1; 8]);
        let early = rx.try_recv().expect("queued");
        budget_for(&capture.output, OutputBudget::new(2, 1), 3);
        // Budget 2 + queue 3 + margin 1: six buffers held at once, where the
        // arena built without a budget had four slots; and it still grows.
        let held: Vec<Buffer> = (0..6)
            .map(|n| {
                capture.take(&[n; 64]);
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
        capture.take(&[9; 4096]);
        assert_eq!(rx.try_recv().expect("grown").len(), 4096);
    }

    #[test]
    fn a_larger_pipewire_buffer_than_the_first_still_fits() {
        // The old path copied into a slot sized for a 1080p RGB frame and
        // indexed past it for anything larger.
        let (capture, mut rx) = capture(4);
        capture.take(&[7; 16]);
        capture.take(&[9; 4096]);
        assert_eq!(rx.try_recv().expect("first").as_bytes(), &[7; 16]);
        assert_eq!(rx.try_recv().expect("second").as_bytes(), &[9; 4096][..]);
    }

    #[test]
    fn pipewire_capture_with_nowhere_to_put_a_buffer_drops_and_counts() {
        // Queue of one: the second has no room. Then nobody reads, and with
        // the arena's slots all held the rest find none.
        let (capture, mut rx) = capture(1);
        capture.take(&[1; 8]);
        capture.take(&[2; 8]);
        assert_eq!(capture.dropped.load(Ordering::Relaxed), 1);
        let held: Vec<Buffer> = std::iter::from_fn(|| {
            let buffer = rx.try_recv().ok()?;
            capture.take(&[3; 8]);
            Some(buffer)
        })
        .collect();
        assert!(held.len() <= 4, "no more buffers than the arena has slots");
        let before = capture.dropped.load(Ordering::Relaxed);
        capture.take(&[4; 8]);
        capture.take(&[4; 8]);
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
