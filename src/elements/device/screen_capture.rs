//! Screen capture via XDG Desktop Portal.
//!
//! This module provides screen capture on Wayland and X11 using the
//! XDG Desktop Portal's ScreenCast interface. The portal handles:
//! - User permission dialogs
//! - Window/monitor selection
//! - PipeWire stream setup
//!
//! # Requirements
//!
//! - XDG Desktop Portal service running (standard on most Linux desktops)
//! - PipeWire session manager
//! - Portal backend (e.g., xdg-desktop-portal-gnome, xdg-desktop-portal-kde)
//!
//! Each frame is copied once, on PipeWire's thread, into a slot of the
//! element's arena, packed, with its geometry, PTS and duration in its
//! metadata (#394). The source is an [`AsyncSource`]: it waits for a frame.
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::elements::device::screen_capture::{ScreenCaptureSrc, ScreenCaptureConfig};
//!
//! // The portal asks which monitor when the pipeline first runs the source,
//! // or `initialize()` asks beforehand.
//! let capture = ScreenCaptureSrc::new(ScreenCaptureConfig::default().with_max_frames(150));
//! let src = pipeline.add_async_source("screen", capture);
//! ```

use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Mutex};
use std::thread;

use ashpd::desktop::screencast::{
    CursorMode, OpenPipeWireRemoteOptions, Screencast, SelectSourcesOptions, SourceType,
    StartCastOptions,
};
use ashpd::desktop::{CreateSessionOptions, PersistMode};
use pipewire as pw;
use pw::spa;
use spa::param::video::VideoFormat;
use tokio::sync::mpsc as tokio_mpsc;

use crate::buffer::Buffer;
use crate::element::{AsyncSource, ExecutionHints, ProduceContext, ProduceResult};
use crate::error::{Error, Result};
use crate::format::{
    CapsValue, ElementMediaCaps, FormatMemoryCap, MemoryCaps, PixelFormat, VideoFormatCaps,
};
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::pipeline::flow::FlowStateHandle;

use super::DeviceError;
use super::pipewire::video_format;
use super::pipewire::{Capture, CaptureState, POLL_SLICE, VIDEO_QUEUE, budget_for};

/// The packed RGB formats the stream offers the compositor, best first.
/// Each has a [`PixelFormat`] that holds its bytes as they are, so the copy
/// out of PipeWire's buffer is the only one, and each is one the source's
/// caps declare. A camera's offer is `video_format::CAMERA_FORMATS`.
const RGB_FORMATS: [VideoFormat; 6] = [
    VideoFormat::BGRx,
    VideoFormat::BGRA,
    VideoFormat::RGBx,
    VideoFormat::RGBA,
    VideoFormat::RGB,
    VideoFormat::BGR,
];

/// Screen capture source type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CaptureSourceType {
    /// Capture a monitor (full screen).
    #[default]
    Monitor,
    /// Capture a specific window.
    Window,
    /// Allow user to choose either.
    Any,
}

impl CaptureSourceType {
    /// Convert to the portal API's flag set.
    fn to_source_type(self) -> SourceType {
        match self {
            CaptureSourceType::Monitor => SourceType::MONITOR,
            CaptureSourceType::Window => SourceType::WINDOW,
            CaptureSourceType::Any => SourceType::MONITOR | SourceType::WINDOW,
        }
    }
}

/// Screen capture configuration.
#[derive(Debug, Clone)]
pub struct ScreenCaptureConfig {
    /// Type of source to capture (monitor, window, or any).
    pub source_type: CaptureSourceType,
    /// Whether to show the cursor in the capture.
    pub show_cursor: bool,
    /// Restore token from a previous session for non-interactive capture.
    ///
    /// When set, the portal will attempt to restore the previous session
    /// without showing a user dialog. The token is obtained from
    /// `ScreenCaptureSrc::restore_token()` after a successful capture session.
    ///
    /// If the token is invalid or expired, the portal will fall back to
    /// showing the selection dialog.
    pub restore_token: Option<String>,
    /// Maximum number of frames to capture before EOS.
    /// None means unlimited (capture until manually stopped).
    pub max_frames: Option<u32>,
}

impl Default for ScreenCaptureConfig {
    fn default() -> Self {
        Self {
            source_type: CaptureSourceType::Monitor,
            show_cursor: true,
            restore_token: None,
            max_frames: None,
        }
    }
}

impl ScreenCaptureConfig {
    /// Create a new config with default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the maximum number of frames to capture.
    pub fn with_max_frames(mut self, max_frames: u32) -> Self {
        self.max_frames = Some(max_frames);
        self
    }

    /// Set a restore token for non-interactive capture.
    ///
    /// The token is obtained from a previous session via `ScreenCaptureSrc::restore_token()`.
    /// When a valid token is provided, the capture can start without user interaction.
    pub fn with_restore_token(mut self, token: impl Into<String>) -> Self {
        self.restore_token = Some(token.into());
        self
    }

    /// Set the capture source type.
    pub fn with_source_type(mut self, source_type: CaptureSourceType) -> Self {
        self.source_type = source_type;
        self
    }

    /// Set whether to show the cursor.
    pub fn with_cursor(mut self, show: bool) -> Self {
        self.show_cursor = show;
        self
    }
}

/// Information about an active screen capture session.
#[derive(Debug, Clone)]
pub struct ScreenCaptureInfo {
    /// Width of the captured stream.
    pub width: u32,
    /// Height of the captured stream.
    pub height: u32,
    /// PipeWire node ID for the stream.
    pub node_id: u32,
}

/// Screen capture source element.
pub struct ScreenCaptureSrc {
    config: ScreenCaptureConfig,
    /// Captured frames: slots of `output`, filled on PipeWire's thread.
    receiver: Option<tokio_mpsc::Receiver<Buffer>>,
    /// Dropped to signal shutdown.
    shutdown_sender: Option<std_mpsc::SyncSender<()>>,
    /// Capture thread handle.
    capture_thread: Option<thread::JoinHandle<()>>,
    /// Capture info (set after session is started).
    info: Option<ScreenCaptureInfo>,
    /// The arena the captured frames are slots of, shared with PipeWire's
    /// thread so the executor's budget reaches it.
    output: Arc<Mutex<OutputArena>>,
    /// Frames the capture thread had no slot, no room or no grant for.
    capture_dropped: Arc<AtomicU64>,
    /// Whether the session has been initialized.
    initialized: bool,
    /// Frame counter for PipeWire thread (debugging).
    frame_count: Arc<AtomicU32>,
    /// Frames output by produce() - used for max_frames limit.
    frames_produced: u32,
    /// Flow state handle for downstream backpressure monitoring.
    flow_state: Option<FlowStateHandle>,
    /// Frames dropped due to backpressure.
    frames_dropped: u64,
    /// Restore token from the portal session (for future non-interactive capture).
    restore_token: Option<String>,
}

impl std::fmt::Debug for ScreenCaptureSrc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScreenCaptureSrc")
            .field("config", &self.config)
            .field("info", &self.info)
            .field("initialized", &self.initialized)
            .field("frame_count", &self.frame_count.load(Ordering::Relaxed))
            .field("frames_produced", &self.frames_produced)
            .field("frames_dropped", &self.frames_dropped)
            .finish()
    }
}

impl ScreenCaptureSrc {
    /// Create a new screen capture source with the given configuration.
    pub fn new(config: ScreenCaptureConfig) -> Self {
        Self {
            config,
            receiver: None,
            shutdown_sender: None,
            capture_thread: None,
            info: None,
            output: Arc::new(Mutex::new(
                OutputArena::new(defaults::VIDEO_CAPTURE_SLOT_COUNT).grow_to_fit(),
            )),
            capture_dropped: Arc::new(AtomicU64::new(0)),
            initialized: false,
            frame_count: Arc::new(AtomicU32::new(0)),
            frames_produced: 0,
            flow_state: None,
            frames_dropped: 0,
            restore_token: None,
        }
    }

    /// Create a screen capture source with default configuration.
    pub fn default_config() -> Self {
        Self::new(ScreenCaptureConfig::default())
    }

    /// Get the restore token from the current session.
    ///
    /// This token can be saved and passed to `ScreenCaptureConfig::with_restore_token()`
    /// in future sessions to enable non-interactive capture (no user dialog).
    ///
    /// Returns `None` if no session has been initialized or the portal didn't
    /// provide a restore token.
    pub fn restore_token(&self) -> Option<&str> {
        self.restore_token.as_deref()
    }

    /// Initialize the portal session and start capturing.
    pub async fn initialize(&mut self) -> Result<ScreenCaptureInfo> {
        if self.initialized {
            return self
                .info
                .clone()
                .ok_or_else(|| Error::Device(DeviceError::NotFound("No capture info".into())));
        }

        // Create the screencast portal proxy
        let screencast = Screencast::new()
            .await
            .map_err(|e| Error::Device(DeviceError::PipeWire(format!("Portal error: {}", e))))?;

        // Create a session
        let session = screencast
            .create_session(CreateSessionOptions::default())
            .await
            .map_err(|e| Error::Device(DeviceError::PipeWire(format!("Session error: {}", e))))?;

        // Configure the cursor mode
        let cursor_mode = if self.config.show_cursor {
            CursorMode::EMBEDDED
        } else {
            CursorMode::HIDDEN
        };

        // Determine persist mode and restore token
        // If we have a restore token, use it to avoid user interaction
        // Otherwise, request a token for future use (PersistMode::Application)
        let (restore_token, persist_mode) = match &self.config.restore_token {
            Some(token) => (Some(token.clone()), PersistMode::Application),
            None => (None, PersistMode::Application),
        };

        // Select sources (shows portal dialog unless restore_token is valid)
        screencast
            .select_sources(
                &session,
                SelectSourcesOptions::default()
                    .set_cursor_mode(cursor_mode)
                    .set_sources(self.config.source_type.to_source_type())
                    .set_multiple(false)
                    .set_restore_token(restore_token.as_deref())
                    .set_persist_mode(persist_mode),
            )
            .await
            .map_err(|e| {
                Error::Device(DeviceError::PipeWire(format!(
                    "Select sources error: {}",
                    e
                )))
            })?;

        // Start the screencast
        let response = screencast
            .start(&session, None, StartCastOptions::default())
            .await
            .map_err(|e| Error::Device(DeviceError::PipeWire(format!("Start error: {}", e))))?
            .response()
            .map_err(|_| Error::Device(DeviceError::PortalDenied))?;

        // Save the restore token for future non-interactive sessions
        if let Some(token) = response.restore_token() {
            self.restore_token = Some(token.to_string());
            tracing::info!(
                "Screen capture restore token (save for non-interactive capture): {}",
                token
            );
        }

        // Get the streams
        let streams = response.streams();
        if streams.is_empty() {
            return Err(Error::Device(DeviceError::NotFound(
                "No streams returned from portal".into(),
            )));
        }

        let stream = &streams[0];
        let node_id = stream.pipe_wire_node_id();

        // Get the PipeWire remote fd
        let pw_fd = screencast
            .open_pipe_wire_remote(&session, OpenPipeWireRemoteOptions::default())
            .await
            .map_err(|e| {
                Error::Device(DeviceError::PipeWire(format!(
                    "Failed to open PipeWire remote: {}",
                    e
                )))
            })?;

        // Get stream dimensions (if available)
        let (width, height) = stream.size().unwrap_or((1920, 1080));

        let info = ScreenCaptureInfo {
            width: width as u32,
            height: height as u32,
            node_id,
        };

        // Start the capture thread. Two frames wait at most: each is a whole
        // screen, and frames queued in front of a live consumer are latency.
        let (frame_tx, frame_rx) = tokio_mpsc::channel::<Buffer>(VIDEO_QUEUE);
        let (shutdown_tx, shutdown_rx) = std_mpsc::sync_channel::<()>(1);
        let capture = Capture::new(
            "screencapturesrc",
            self.output.clone(),
            frame_tx,
            self.capture_dropped.clone(),
            None,
        );
        let frame_count = self.frame_count.clone();

        let capture_thread = thread::spawn(move || {
            if let Err(e) = Self::capture_thread(pw_fd, node_id, capture, shutdown_rx, frame_count)
            {
                tracing::error!("Screen capture thread error: {}", e);
            }
        });

        self.receiver = Some(frame_rx);
        self.shutdown_sender = Some(shutdown_tx);
        self.capture_thread = Some(capture_thread);
        self.info = Some(info.clone());
        self.initialized = true;

        tracing::info!(
            "Screen capture initialized: {}x{}, node_id={}",
            info.width,
            info.height,
            info.node_id
        );

        Ok(info)
    }

    /// The PipeWire capture thread.
    fn capture_thread(
        pw_fd: OwnedFd,
        node_id: u32,
        capture: Capture,
        shutdown_rx: std_mpsc::Receiver<()>,
        frame_count: Arc<AtomicU32>,
    ) -> std::result::Result<(), String> {
        pw::init();

        // Use ThreadLoop instead of MainLoop - it runs in its own thread
        // and is what OBS and other applications use for portal screen capture
        let thread_loop =
            unsafe { pw::thread_loop::ThreadLoopRc::new(Some("parallax-capture"), None) }
                .map_err(|e| format!("Failed to create thread loop: {}", e))?;

        // Create context with the thread loop
        let context = pw::context::ContextRc::new(&thread_loop, None)
            .map_err(|e| format!("Failed to create context: {}", e))?;

        // Start the thread loop BEFORE connecting (following OBS pattern)
        thread_loop.start();

        // Lock the thread loop for all PipeWire operations
        let lock = thread_loop.lock();

        // Connect using the fd from the portal (with lock held)
        let core = context
            .connect_fd_rc(pw_fd, None)
            .map_err(|e| format!("Failed to connect via fd: {}", e))?;

        let props = pw::properties::properties! {
            *pw::keys::MEDIA_TYPE => "Video",
            *pw::keys::MEDIA_CATEGORY => "Capture",
            *pw::keys::MEDIA_ROLE => "Screen",
        };

        let stream = pw::stream::StreamRc::new(core, "parallax-screen-capture", props)
            .map_err(|e| format!("Failed to create stream: {}", e))?;

        let frame_count_process = frame_count.clone();
        let _listener = stream
            .add_local_listener_with_user_data(CaptureState::new(capture))
            .state_changed(|_stream, _state, old, new| {
                tracing::debug!("Screen capture stream: {old:?} -> {new:?}");
            })
            // What the frames are, from what was granted, not from what was
            // hoped for: the old code labelled every frame BGRA.
            .param_changed(|_stream, state, id, param| state.param_changed(id, param))
            .process(move |stream, state| {
                state.process(stream);
                let count = frame_count_process.fetch_add(1, Ordering::Relaxed) + 1;
                if count <= 5 || count.is_multiple_of(300) {
                    tracing::debug!("Screen capture: {count} frames from PipeWire");
                }
            })
            .register()
            .map_err(|e| format!("Failed to register listener: {}", e))?;

        let format_bytes = video_format::enum_format_pod(&RGB_FORMATS)?;
        let format_pod = spa::pod::Pod::from_bytes(&format_bytes)
            .ok_or_else(|| "Failed to create format pod".to_string())?;
        let mut params = [format_pod];

        // Connect to the portal's screencast node
        stream
            .connect(
                spa::utils::Direction::Input,
                Some(node_id),
                pw::stream::StreamFlags::AUTOCONNECT | pw::stream::StreamFlags::MAP_BUFFERS,
                &mut params,
            )
            .map_err(|e| format!("Failed to connect stream to node {}: {:?}", node_id, e))?;

        tracing::info!("Screen capture stream connecting to node {}", node_id);

        // Unlock the thread loop - the PipeWire thread will now process events
        drop(lock);

        // Wait for shutdown: a message, or the element dropping its sender.
        loop {
            match shutdown_rx.recv_timeout(std::time::Duration::from_millis(100)) {
                Ok(()) | Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
                Err(std_mpsc::RecvTimeoutError::Timeout) => {}
            }
        }

        thread_loop.stop();
        tracing::debug!(
            "Screen capture thread exiting, {} frames from PipeWire",
            frame_count.load(Ordering::Relaxed)
        );
        Ok(())
    }

    /// Get the capture info (available after initialization).
    pub fn info(&self) -> Option<&ScreenCaptureInfo> {
        self.info.as_ref()
    }

    /// Check if the session has been initialized.
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Pin the output arena's slot count, overriding the executor's budget.
    ///
    /// Rarely needed — the executor sizes the arena from link capacity, and a
    /// count below what the graph can hold just sheds frames. This used to take
    /// a whole pre-built `SharedArena`, which let a caller install one the
    /// budget could not reason about.
    pub fn set_output_slots(&mut self, slots: usize) {
        self.output
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_slots(slots);
    }

    /// Get the number of frames captured so far.
    pub fn frame_count(&self) -> u32 {
        self.frame_count.load(Ordering::Relaxed)
    }

    /// The number of frames dropped: those let go under backpressure, and
    /// those the capture thread had no slot, no room or no grant for.
    pub fn frames_dropped(&self) -> u64 {
        self.frames_dropped + self.capture_dropped.load(Ordering::Relaxed)
    }

    /// Get the number of frames successfully produced.
    pub fn frames_produced(&self) -> u32 {
        self.frames_produced
    }

    /// Set the flow state handle for downstream backpressure monitoring.
    ///
    /// When set, the source checks the handle before producing and drops
    /// the captured frame while downstream is backed up. The handle comes
    /// from monitoring the outgoing link:
    ///
    /// ```rust,ignore
    /// let link = pipeline.link_with(cap, enc, LinkPolicy::DropNewest)?;
    /// let flow = pipeline.monitor_link(link)?;
    /// pipeline
    ///     .get_element_mut::<ScreenCaptureSrc>("cap")
    ///     .unwrap()
    ///     .set_flow_state(flow);
    /// ```
    pub fn set_flow_state(&mut self, handle: FlowStateHandle) {
        self.flow_state = Some(handle);
    }
}

impl AsyncSource for ScreenCaptureSrc {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        budget_for(&self.output, budget, VIDEO_QUEUE);
    }

    async fn produce(&mut self, _ctx: &mut ProduceContext<'_>) -> Result<ProduceResult> {
        if let Some(max) = self.config.max_frames
            && self.frames_produced >= max
        {
            tracing::info!("Screen capture: reached max frames ({})", max);
            return Ok(ProduceResult::Eos);
        }

        // The portal is asked when the source first runs, unless the
        // application asked beforehand with `initialize()`.
        if !self.initialized {
            let info = self.initialize().await?;
            tracing::info!("Screen capture initialized: {}x{}", info.width, info.height);
        }
        let Some(receiver) = self.receiver.as_mut() else {
            return Ok(ProduceResult::Eos);
        };

        // Bounded, so a screen that sends nothing (nothing changed) does not
        // hold the run open: `WouldBlock` is when the executor looks at its
        // stop flag.
        let frame = match tokio::time::timeout(POLL_SLICE, receiver.recv()).await {
            Ok(Some(frame)) => frame,
            // The capture thread ended; it said why in the log.
            Ok(None) => return Ok(ProduceResult::Eos),
            Err(_) => return Ok(ProduceResult::WouldBlock),
        };

        // Downstream backpressure: a gated live source lets the frame go.
        if let Some(ref flow_state) = self.flow_state
            && !flow_state.should_produce()
        {
            self.frames_dropped += 1;
            flow_state.record_drop();
            if self.frames_dropped == 1 || self.frames_dropped.is_multiple_of(30) {
                tracing::warn!(
                    "Screen capture: dropping frame due to backpressure (total dropped: {})",
                    self.frames_dropped
                );
            }
            return Ok(ProduceResult::WouldBlock);
        }

        self.frames_produced += 1;
        // Already a slot of this element's arena, packed, with its geometry
        // and timing: the capture thread made it so (#394).
        Ok(ProduceResult::OwnBuffer(frame))
    }

    fn output_media_caps(&self) -> ElementMediaCaps {
        // The size is the granted one, known only once frames flow — after
        // negotiation — and it travels in each frame's metadata. Pinning the
        // portal's guess (or 1920x1080 before the portal was asked) made a
        // scaler look necessary where none was.
        let format = VideoFormatCaps {
            pixel_format: CapsValue::List(vec![
                PixelFormat::Bgra,
                PixelFormat::Rgba,
                PixelFormat::Rgb24,
                PixelFormat::Bgr24,
            ]),
            ..VideoFormatCaps::any()
        };

        ElementMediaCaps::new(vec![FormatMemoryCap::new(
            format.into(),
            MemoryCaps::cpu_only(),
        )])
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::io_bound()
    }
}

impl Drop for ScreenCaptureSrc {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_sender.take() {
            let _ = tx.send(());
        }
        if let Some(thread) = self.capture_thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::FormatCaps;

    #[test]
    fn test_config_defaults() {
        let config = ScreenCaptureConfig::default();
        assert_eq!(config.source_type, CaptureSourceType::Monitor);
        assert!(config.show_cursor);
        assert!(config.restore_token.is_none());
    }

    #[test]
    fn test_source_type_conversion() {
        let monitor_flags = CaptureSourceType::Monitor.to_source_type();
        assert!(monitor_flags.contains(SourceType::MONITOR));
        assert!(!monitor_flags.contains(SourceType::WINDOW));

        let window_flags = CaptureSourceType::Window.to_source_type();
        assert!(window_flags.contains(SourceType::WINDOW));
        assert!(!window_flags.contains(SourceType::MONITOR));

        let any_flags = CaptureSourceType::Any.to_source_type();
        assert!(any_flags.contains(SourceType::MONITOR));
        assert!(any_flags.contains(SourceType::WINDOW));
    }

    #[test]
    fn test_create_source() {
        let src = ScreenCaptureSrc::default_config();
        assert!(!src.is_initialized());
        assert!(src.info().is_none());
        assert_eq!(src.frame_count(), 0);
    }

    #[test]
    fn test_config_builder_methods() {
        let config = ScreenCaptureConfig::default()
            .with_source_type(CaptureSourceType::Window)
            .with_cursor(false)
            .with_restore_token("test_token_123")
            .with_max_frames(100);

        assert_eq!(config.source_type, CaptureSourceType::Window);
        assert!(!config.show_cursor);
        assert_eq!(config.restore_token, Some("test_token_123".to_string()));
        assert_eq!(config.max_frames, Some(100));
    }

    /// What the stream offers is what the source declares (#657: the offer
    /// lives here, beside its one reader): every format offered has a
    /// [`PixelFormat`] that holds it, the caps list exactly those, and the
    /// offer is a pod PipeWire can read.
    #[test]
    fn the_offer_is_what_the_caps_declare() {
        let offered: Vec<PixelFormat> = RGB_FORMATS
            .iter()
            .map(|&format| {
                video_format::pixel_format(format).unwrap_or_else(|| panic!("{format:?}"))
            })
            .collect();
        let caps = ScreenCaptureSrc::default_config().output_media_caps();
        let [cap] = caps.capabilities() else {
            panic!("one capability: {caps:?}");
        };
        let FormatCaps::VideoRaw(video) = &cap.format else {
            panic!("raw video: {:?}", cap.format);
        };
        let CapsValue::List(declared) = &video.pixel_format else {
            panic!("a list of pixel formats: {:?}", video.pixel_format);
        };
        for format in &offered {
            assert!(
                declared.contains(format),
                "{format:?} offered, not declared"
            );
        }
        for format in declared {
            assert!(offered.contains(format), "{format:?} declared, not offered");
        }
        let bytes = video_format::enum_format_pod(&RGB_FORMATS).unwrap();
        assert!(spa::pod::Pod::from_bytes(&bytes).is_some());
    }

    #[test]
    fn test_restore_token_getter() {
        let src = ScreenCaptureSrc::default_config();
        // Before initialization, restore_token should be None
        assert!(src.restore_token().is_none());
    }
}
