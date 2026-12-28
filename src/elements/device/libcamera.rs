//! libcamera video capture.
//!
//! libcamera is the modern camera stack for Linux, providing a unified API
//! for complex camera hardware (ISP, 3A algorithms, etc.).
//!
//! ## Features
//!
//! - Unified API for all cameras (USB webcams, MIPI CSI, Raspberry Pi, etc.)
//! - Automatic ISP configuration
//! - 3A algorithms (auto-exposure, auto-white-balance, auto-focus)
//! - DMA-BUF support for zero-copy
//!
//! ## Example
//!
//! ```rust,ignore
//! use parallax::elements::device::libcamera::{LibCameraSrc, LibCameraConfig};
//!
//! // Use default camera with auto configuration
//! let camera = LibCameraSrc::new()?;
//!
//! // Or configure format and frame rate
//! let config = LibCameraConfig {
//!     width: 1920,
//!     height: 1080,
//!     framerate: Some((30, 1)),
//!     ..Default::default()
//! };
//! let camera = LibCameraSrc::with_config(config)?;
//! ```

use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Mutex, OnceLock, mpsc as std_mpsc};
use std::thread;
use std::time::Duration;

use libcamera::{
    camera::{Camera, CameraConfigurationStatus},
    camera_manager::{CameraManager, HotplugEvent},
    control::{ControlInfoMap, ControlList},
    controls,
    framebuffer::AsFrameBuffer,
    framebuffer_allocator::{FrameBuffer, FrameBufferAllocator},
    framebuffer_map::MemoryMappedFrameBuffer,
    pixel_format::PixelFormat,
    properties,
    request::{RequestStatus, ReuseFlag},
    stream::StreamRole,
};
use tokio::sync::mpsc as tokio_mpsc;

use crate::buffer::{Buffer, MemoryHandle};
use crate::clock::ClockTime;
use crate::control::{CaptureStatsHandle, Controllable};
use crate::element::{AsyncSource, ExecutionHints, ProduceContext, ProduceResult};
use crate::error::Result;
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::Metadata;
use crate::pipeline::flow::FlowStateHandle;

use super::{CameraLocation, DeviceError};

/// Process-wide [`CameraManager`] plus the hotplug subscription made at init.
///
/// libcamera enforces a single `CameraManager` per process — constructing a
/// second one while the first is alive is a fatal error in the C++ library
/// ("Multiple CameraManager objects are not allowed"). Everything in this
/// crate therefore shares this one instance, created on first use and kept
/// for the lifetime of the process.
struct SharedCameraManager {
    manager: CameraManager,
    /// Hotplug event receiver, subscribed once at init (the crate replaces
    /// the internal sender on re-subscription, so it must never be called
    /// again). Taken by `DeviceMonitor` and returned when it shuts down.
    #[cfg_attr(not(feature = "hotplug"), allow(dead_code))]
    hotplug_rx: Mutex<Option<std_mpsc::Receiver<HotplugEvent>>>,
}

// SAFETY: `CameraManager` is `!Send`/`!Sync` because it holds raw pointers,
// but the C++ `CameraManager` methods reachable through `&self` on the Rust
// wrapper (`cameras()`, `get()`, `version()`, `is_started()`) are documented
// thread-safe in libcamera (internal locking). All `&mut self` methods
// (`subscribe_hotplug_events`) are called exactly once inside `shared()`
// before the reference is published, and the leaked reference makes further
// `&mut` access impossible. The hotplug callbacks registered by the crate
// run on libcamera's internal thread and only touch the mpsc sender, which
// is what `subscribe_hotplug_events` set up for exactly that purpose.
// `hotplug_rx` is independently synchronized by its `Mutex`.
unsafe impl Send for SharedCameraManager {}
unsafe impl Sync for SharedCameraManager {}

/// Cached init result: the leaked shared manager, or a sticky error string
/// (libcamera has no daemon that could "come up later", so retrying is
/// pointless and would risk the fatal double-instantiation).
static SHARED: OnceLock<std::result::Result<&'static SharedCameraManager, String>> =
    OnceLock::new();

fn shared() -> Result<&'static SharedCameraManager> {
    SHARED
        .get_or_init(|| {
            let mut manager = CameraManager::new().map_err(|e| e.to_string())?;
            let hotplug_rx = manager.subscribe_hotplug_events();
            Ok(&*Box::leak(Box::new(SharedCameraManager {
                manager,
                hotplug_rx: Mutex::new(Some(hotplug_rx)),
            })))
        })
        .clone()
        .map_err(|e| DeviceError::LibCamera(e).into())
}

/// Get the process-wide shared [`CameraManager`].
///
/// The first call creates (and leaks) the manager; a failure to create it is
/// cached and returned on every subsequent call.
pub(crate) fn shared_manager() -> Result<&'static CameraManager> {
    shared().map(|s| &s.manager)
}

/// Take the process-wide hotplug event receiver, draining any stale events.
///
/// Returns `None` if libcamera is unavailable or another holder (a running
/// `DeviceMonitor`) already took it. Hand it back with
/// [`return_hotplug_receiver`] so a later monitor can use it.
#[cfg(feature = "hotplug")]
pub(crate) fn take_hotplug_receiver() -> Option<std_mpsc::Receiver<HotplugEvent>> {
    let rx = shared().ok()?.hotplug_rx.lock().unwrap().take();
    if let Some(rx) = &rx {
        // Events that accumulated while nobody was listening are stale.
        while rx.try_recv().is_ok() {}
    }
    rx
}

/// Return the hotplug receiver taken with [`take_hotplug_receiver`].
#[cfg(feature = "hotplug")]
pub(crate) fn return_hotplug_receiver(rx: std_mpsc::Receiver<HotplugEvent>) {
    if let Ok(s) = shared() {
        *s.hotplug_rx.lock().unwrap() = Some(rx);
    }
}

/// Check if libcamera is available on this system.
pub fn is_available() -> bool {
    shared_manager()
        .map(|m| !m.cameras().is_empty())
        .unwrap_or(false)
}

/// Information about a libcamera camera.
#[derive(Debug, Clone)]
pub struct LibCameraInfo {
    /// Camera ID (unique identifier).
    pub id: String,
    /// Camera model name.
    pub model: String,
    /// Camera physical location.
    pub location: CameraLocation,
}

/// Map a camera's `Location` property to a [`CameraLocation`].
///
/// Cameras that don't report the property (common for UVC devices) count
/// as `External`.
pub(crate) fn location_from_properties(camera: &Camera<'_>) -> CameraLocation {
    match camera.properties().get::<properties::Location>() {
        Ok(properties::Location::CameraFront) => CameraLocation::Front,
        Ok(properties::Location::CameraBack) => CameraLocation::Back,
        Ok(properties::Location::CameraExternal) | Err(_) => CameraLocation::External,
    }
}

/// Enumerate cameras available via libcamera.
pub fn enumerate_cameras() -> Result<Vec<LibCameraInfo>> {
    let cm = shared_manager()?;

    let camera_list = cm.cameras();
    let mut cameras = Vec::new();

    for camera in camera_list.iter() {
        let id = camera.id().to_string();

        // Get model from properties - use id as fallback
        let model = camera
            .properties()
            .get::<properties::Model>()
            .map(|m| m.to_string())
            .unwrap_or_else(|_| id.clone());

        let location = location_from_properties(&camera);

        cameras.push(LibCameraInfo {
            id,
            model,
            location,
        });
    }

    Ok(cameras)
}

/// libcamera capture configuration.
#[derive(Debug, Clone)]
pub struct LibCameraConfig {
    /// Desired width (0 for auto).
    pub width: u32,
    /// Desired height (0 for auto).
    pub height: u32,
    /// Pixel format (None for auto).
    pub format: Option<PixelFormat>,
    /// Number of buffers to allocate.
    pub buffer_count: usize,
    /// Desired frame rate as frames-per-second numerator/denominator
    /// (e.g. `(30, 1)` for 30 fps, `(30000, 1001)` for 29.97 fps).
    /// `None` keeps the camera default.
    ///
    /// Applied by locking the `FrameDurationLimits` control (min = max =
    /// one frame duration) at start; the requested duration is clamped to
    /// the camera's advertised bounds — read the effective rate back with
    /// [`LibCameraSrc::framerate`]. Best-effort: some pipeline handlers
    /// (notably UVC webcams) do not honor the control, so the true rate is
    /// only observable from buffer PTS deltas.
    pub framerate: Option<(u32, u32)>,
}

impl Default for LibCameraConfig {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            format: None,
            buffer_count: 4,
            framerate: None,
        }
    }
}

/// Convert an fps fraction to a frame duration in microseconds.
fn framerate_to_duration_us(num: u32, den: u32) -> Result<u64> {
    if num == 0 || den == 0 {
        return Err(crate::error::Error::Config(format!(
            "invalid framerate {num}/{den}"
        )));
    }
    Ok((1_000_000u64 * u64::from(den)) / u64::from(num))
}

/// Clamp a requested frame duration (µs) to advertised control bounds.
///
/// `bounds` is `(min, max)` from the camera's `FrameDurationLimits` control
/// info; requests pass through unclamped when the camera advertises no
/// usable bounds.
fn clamp_frame_duration_us(requested_us: u64, bounds: Option<(i64, i64)>) -> u64 {
    match bounds {
        Some((min, max)) if min >= 0 && max >= min => requested_us.clamp(min as u64, max as u64),
        _ => requested_us,
    }
}

/// Read the camera's advertised `FrameDurationLimits` bounds in µs, if any.
fn frame_duration_bounds(controls: &ControlInfoMap) -> Option<(i64, i64)> {
    let info = controls
        .at(controls::ControlId::FrameDurationLimits as u32)
        .ok()?;
    let min = i64::try_from(info.min()).ok()?;
    let max = i64::try_from(info.max()).ok()?;
    Some((min, max))
}

/// Reduce an fps fraction by its greatest common divisor.
fn reduce_fraction(num: u32, den: u32) -> (u32, u32) {
    fn gcd(a: u32, b: u32) -> u32 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    let g = gcd(num, den).max(1);
    (num / g, den / g)
}

/// Captured frame from libcamera.
struct CapturedFrame {
    /// Frame data (all planes concatenated, `bytes_used` per plane).
    data: Vec<u8>,
    /// Capture timestamp in nanoseconds (CLOCK_MONOTONIC).
    timestamp_ns: i64,
    /// Frame sequence number from libcamera.
    sequence: u64,
}

/// Stream parameters negotiated by the capture thread, reported through the
/// startup handshake.
#[derive(Debug, Clone, Copy)]
struct NegotiatedInfo {
    /// Actual frame width (drivers may adjust the requested size).
    width: u32,
    /// Actual frame height.
    height: u32,
    /// Frame size in bytes as reported by the stream configuration.
    frame_size: u32,
    /// Frame duration applied via `FrameDurationLimits` (µs), after
    /// clamping to the camera's advertised bounds. `None` when no rate was
    /// requested.
    frame_duration_us: Option<u64>,
}

/// How long the constructor waits for the capture thread to configure and
/// start the camera.
const STARTUP_TIMEOUT: Duration = Duration::from_secs(5);

/// Poll interval of the capture loop for shutdown checks.
const CAPTURE_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// libcamera video capture source.
pub struct LibCameraSrc {
    /// Receiver for captured frames.
    receiver: tokio_mpsc::Receiver<CapturedFrame>,
    /// Sender to request shutdown.
    shutdown: std_mpsc::SyncSender<()>,
    /// Thread handle.
    thread: Option<thread::JoinHandle<()>>,
    /// Configuration used.
    config: LibCameraConfig,
    /// Stream parameters actually negotiated with the camera.
    negotiated: NegotiatedInfo,
    /// Effective frame rate as an fps fraction, when one was requested.
    framerate: Option<(u32, u32)>,
    /// Frame duration hint stamped into buffer metadata.
    frame_duration: ClockTime,
    /// Camera ID being used.
    camera_id: String,
    /// First frame timestamp for relative PTS calculation (ns; `i64::MIN`
    /// until the first frame arrives).
    first_timestamp_ns: AtomicI64,
    /// Flow state handle for downstream backpressure monitoring.
    flow_state: Option<FlowStateHandle>,
    /// Frames dropped, by cause: under backpressure, here or on the capture
    /// thread (#713), and for a full arena (#631). Shared with the capture
    /// thread, and handed out by [`control`](Controllable::control), to be
    /// read while the source runs (#712).
    stats: CaptureStatsHandle,
    /// Where a frame goes when the source was added without memory to write
    /// into (#558).
    output: OutputArena,
}

impl LibCameraSrc {
    /// Create a capture source using the default camera.
    pub fn new() -> Result<Self> {
        Self::with_config(LibCameraConfig::default())
    }

    /// Create a capture source with specific configuration.
    pub fn with_config(config: LibCameraConfig) -> Result<Self> {
        let cameras = enumerate_cameras()?;
        if cameras.is_empty() {
            return Err(DeviceError::NotFound("No cameras available".into()).into());
        }

        Self::with_camera_and_config(&cameras[0].id, config)
    }

    /// Create a capture source for a specific camera.
    pub fn with_camera(camera_id: &str) -> Result<Self> {
        Self::with_camera_and_config(camera_id, LibCameraConfig::default())
    }

    /// Create a capture source for a specific camera with configuration.
    ///
    /// Blocks until the capture thread has configured and started the camera
    /// (or failed to), so configuration errors surface here instead of a
    /// source that silently never produces.
    pub fn with_camera_and_config(camera_id: &str, config: LibCameraConfig) -> Result<Self> {
        // `.max(1)`: `buffer_count` is public and settable to 0, and tokio
        // panics on a zero-capacity channel.
        let (frame_tx, frame_rx) = tokio_mpsc::channel::<CapturedFrame>(config.buffer_count.max(1));
        let (shutdown_tx, shutdown_rx) = std_mpsc::sync_channel::<()>(1);
        let (startup_tx, startup_rx) = std_mpsc::channel::<Result<NegotiatedInfo>>();

        let camera_id_owned = camera_id.to_string();
        let config_clone = config.clone();
        let stats = CaptureStatsHandle::new();
        let thread_stats = stats.clone();

        let thread = thread::Builder::new()
            .name("parallax-libcamera".to_string())
            .spawn(move || {
                if let Err(e) = Self::capture_thread(
                    camera_id_owned,
                    config_clone,
                    frame_tx,
                    &thread_stats,
                    shutdown_rx,
                    &startup_tx,
                ) {
                    tracing::error!("libcamera capture thread error: {}", e);
                    // No-op if startup already succeeded (receiver dropped).
                    let _ = startup_tx.send(Err(e));
                }
            })
            .map_err(|e| DeviceError::LibCamera(format!("failed to spawn thread: {e}")))?;

        let negotiated: NegotiatedInfo = match startup_rx.recv_timeout(STARTUP_TIMEOUT) {
            Ok(Ok(info)) => info,
            Ok(Err(e)) => {
                let _ = thread.join();
                return Err(e);
            }
            Err(_) => {
                // Thread is stuck or died without reporting; tell it to stop
                // and detach. It self-terminates once its startup send fails.
                let _ = shutdown_tx.send(());
                return Err(DeviceError::LibCamera(format!(
                    "camera {camera_id} did not start within {STARTUP_TIMEOUT:?}"
                ))
                .into());
            }
        };

        // Report the effective rate: echo the requested fraction when it
        // survived clamping unchanged, otherwise derive one from the
        // clamped duration.
        let framerate = negotiated
            .frame_duration_us
            .map(|us| match config.framerate {
                Some((num, den)) if framerate_to_duration_us(num, den).ok() == Some(us) => {
                    (num, den)
                }
                _ => reduce_fraction(1_000_000, us.min(u64::from(u32::MAX)) as u32),
            });
        let frame_duration = negotiated
            .frame_duration_us
            .map(|us| ClockTime::from_nanos(us * 1000))
            .unwrap_or(ClockTime::ZERO);

        Ok(Self {
            receiver: frame_rx,
            shutdown: shutdown_tx,
            thread: Some(thread),
            config,
            negotiated,
            framerate,
            frame_duration,
            camera_id: camera_id.to_string(),
            first_timestamp_ns: AtomicI64::new(i64::MIN),
            flow_state: None,
            stats,
            output: OutputArena::new(defaults::SOURCE_SLOT_COUNT).grow_to_fit(),
        })
    }

    /// Main capture thread.
    ///
    /// Reports startup success (with the negotiated stream parameters) or
    /// failure through `startup_tx`, then loops shipping completed frames to
    /// `frame_tx` until shut down or the consumer goes away, counting in
    /// `stats` those it has no room for.
    fn capture_thread(
        camera_id: String,
        config: LibCameraConfig,
        frame_tx: tokio_mpsc::Sender<CapturedFrame>,
        stats: &CaptureStatsHandle,
        shutdown_rx: std_mpsc::Receiver<()>,
        startup_tx: &std_mpsc::Sender<Result<NegotiatedInfo>>,
    ) -> Result<()> {
        // Look up the camera via the process-wide shared manager
        let cm = shared_manager()?;
        let camera = cm
            .get(&camera_id)
            .ok_or_else(|| DeviceError::NotFound(camera_id.clone()))?;

        // Acquire camera
        let mut camera = camera
            .acquire()
            .map_err(|e| DeviceError::LibCamera(e.to_string()))?;

        // Generate configuration
        let mut cam_config = camera
            .generate_configuration(&[StreamRole::VideoRecording])
            .ok_or_else(|| {
                DeviceError::LibCamera("Failed to generate configuration".to_string())
            })?;

        // Modify configuration if requested
        if let Some(mut stream_config) = cam_config.get_mut(0) {
            if config.width > 0 && config.height > 0 {
                stream_config.set_size(libcamera::geometry::Size {
                    width: config.width,
                    height: config.height,
                });
            }
            if let Some(format) = config.format {
                stream_config.set_pixel_format(format);
            }
            stream_config.set_buffer_count(config.buffer_count as u32);
        }

        // Validate and apply configuration
        match cam_config.validate() {
            CameraConfigurationStatus::Valid => {}
            CameraConfigurationStatus::Adjusted => {
                tracing::warn!("Camera configuration was adjusted");
            }
            CameraConfigurationStatus::Invalid => {
                return Err(DeviceError::FormatNotSupported("Invalid configuration".into()).into());
            }
        }

        camera
            .configure(&mut cam_config)
            .map_err(|e| DeviceError::LibCamera(e.to_string()))?;

        // Frame rate: lock FrameDurationLimits to a single duration, clamped
        // to the camera's advertised bounds (libcamera has no read-back of
        // the applied rate, so the clamped request is what we report).
        let frame_duration_us = match config.framerate {
            Some((num, den)) => {
                let requested = framerate_to_duration_us(num, den)?;
                let clamped =
                    clamp_frame_duration_us(requested, frame_duration_bounds(camera.controls()));
                if clamped != requested {
                    tracing::warn!(
                        "libcamera: requested frame duration {}µs clamped to {}µs",
                        requested,
                        clamped
                    );
                }
                Some(clamped)
            }
            None => None,
        };

        // Get stream and the actually-applied parameters
        // A device fault reaches the caller as an error through `startup_tx`,
        // like every other failure here; these used to `unwrap()` and take the
        // capture thread down with a panic (#322).
        let stream_config = cam_config
            .get(0)
            .ok_or_else(|| DeviceError::LibCamera("configuration has no stream".into()))?;
        let stream = stream_config.stream().ok_or_else(|| {
            DeviceError::LibCamera("stream configuration has no stream assigned".into())
        })?;
        let negotiated = NegotiatedInfo {
            width: stream_config.get_size().width,
            height: stream_config.get_size().height,
            frame_size: stream_config.get_frame_size(),
            frame_duration_us,
        };

        let mut allocator = FrameBufferAllocator::new(&camera);
        let buffers = allocator
            .alloc(&stream)
            .map_err(|e| DeviceError::LibCamera(e.to_string()))?;

        // Create memory-mapped buffers
        let buffers: Vec<MemoryMappedFrameBuffer<FrameBuffer>> = buffers
            .into_iter()
            .map(|buf| {
                MemoryMappedFrameBuffer::new(buf).map_err(|e| {
                    DeviceError::LibCamera(format!("cannot map a frame buffer: {e:?}"))
                })
            })
            .collect::<std::result::Result<_, _>>()?;

        // Create requests
        let requests: Vec<_> = buffers
            .into_iter()
            .enumerate()
            .map(|(i, buf)| {
                let mut request = camera.create_request(Some(i as u64)).ok_or_else(|| {
                    DeviceError::LibCamera(format!("cannot create capture request {i}"))
                })?;
                request.add_buffer(&stream, buf).map_err(|e| {
                    DeviceError::LibCamera(format!("cannot attach a buffer to request {i}: {e}"))
                })?;
                Ok(request)
            })
            .collect::<std::result::Result<_, DeviceError>>()?;

        // Subscribe to completion events before anything can complete
        let completed_rx = camera.subscribe_request_completed();

        let start_controls = match frame_duration_us {
            Some(us) => {
                let mut list = ControlList::new();
                list.set(controls::FrameDurationLimits([us as i64, us as i64]))
                    .map_err(|e| {
                        DeviceError::LibCamera(format!("setting FrameDurationLimits: {e}"))
                    })?;
                Some(list)
            }
            None => None,
        };

        // Start camera before queueing so completed requests flow immediately
        camera
            .start(start_controls.as_deref())
            .map_err(|e| DeviceError::LibCamera(e.to_string()))?;

        // Queue all requests (queue_request hands the request back on failure)
        for request in requests {
            camera
                .queue_request(request)
                .map_err(|(_, e)| DeviceError::LibCamera(e.to_string()))?;
        }

        if startup_tx.send(Ok(negotiated)).is_err() {
            // The constructor gave up waiting; nobody will consume frames.
            let _ = camera.stop();
            return Ok(());
        }

        // Fallback timestamp base for pipelines that report no SensorTimestamp
        let started_at = std::time::Instant::now();

        // Main capture loop: receive completed requests, ship the frame,
        // recycle the request.
        loop {
            // Stop on a shutdown message or a dropped sender — the element
            // signals both ways (an explicit send in Drop, and the sender
            // dying with the struct).
            if !matches!(shutdown_rx.try_recv(), Err(std_mpsc::TryRecvError::Empty)) {
                break;
            }

            let mut request = match completed_rx.recv_timeout(CAPTURE_POLL_INTERVAL) {
                Ok(req) => req,
                Err(std_mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
            };

            if request.status() == RequestStatus::Complete {
                let timestamp_ns = request
                    .metadata()
                    .get::<controls::SensorTimestamp>()
                    .map(|t| t.0)
                    .unwrap_or_else(|_| started_at.elapsed().as_nanos() as i64);

                if let Some(fb) = request.buffer::<MemoryMappedFrameBuffer<FrameBuffer>>(&stream) {
                    // Concatenate the used part of each plane
                    let planes = fb.data();
                    let plane_meta = fb.metadata().map(|m| m.planes());
                    let mut data = Vec::with_capacity(planes.iter().map(|p| p.len()).sum());
                    for (i, plane) in planes.iter().enumerate() {
                        let used = plane_meta
                            .as_ref()
                            .and_then(|pm| pm.get(i))
                            .map(|pm| pm.bytes_used as usize)
                            .unwrap_or(plane.len())
                            .min(plane.len());
                        data.extend_from_slice(&plane[..used]);
                    }

                    let frame = CapturedFrame {
                        data,
                        timestamp_ns,
                        sequence: u64::from(request.sequence()),
                    };
                    if !ship(&frame_tx, frame, stats) {
                        // LibCameraSrc was dropped
                        break;
                    }
                }
            }

            request.reuse(ReuseFlag::REUSE_BUFFERS);
            if let Err((_, e)) = camera.queue_request(request) {
                tracing::error!("libcamera: failed to re-queue request: {}", e);
                break;
            }
        }

        // Stop camera; in-flight requests complete as Cancelled into the
        // soon-dropped completion channel.
        let _ = camera.stop();

        Ok(())
    }

    /// Get the camera ID being used.
    pub fn camera_id(&self) -> &str {
        &self.camera_id
    }

    /// Get the configuration being used.
    pub fn config(&self) -> &LibCameraConfig {
        &self.config
    }

    /// Actual frame width negotiated with the camera (drivers may adjust
    /// the requested size).
    pub fn width(&self) -> u32 {
        self.negotiated.width
    }

    /// Actual frame height negotiated with the camera.
    pub fn height(&self) -> u32 {
        self.negotiated.height
    }

    /// Effective frame rate as an fps fraction (numerator, denominator).
    ///
    /// This is the requested rate after clamping to the camera's advertised
    /// `FrameDurationLimits` bounds; `None` when no rate was requested
    /// (camera default). Best-effort: pipeline handlers that ignore the
    /// control (e.g. UVC webcams) run at their own rate, observable from
    /// buffer PTS deltas.
    pub fn framerate(&self) -> Option<(u32, u32)> {
        self.framerate
    }

    /// Calculate relative PTS from a capture timestamp.
    ///
    /// libcamera reports absolute CLOCK_MONOTONIC timestamps; convert to
    /// time relative to the first captured frame.
    fn calculate_pts(&self, timestamp_ns: i64) -> ClockTime {
        // Only the first frame sets the base timestamp
        let _ = self.first_timestamp_ns.compare_exchange(
            i64::MIN,
            timestamp_ns,
            Ordering::SeqCst,
            Ordering::SeqCst,
        );

        let first_ns = self.first_timestamp_ns.load(Ordering::SeqCst);
        ClockTime::from_nanos((timestamp_ns - first_ns).max(0) as u64)
    }

    /// Set the flow state handle for downstream backpressure monitoring.
    ///
    /// When set, the source will check this handle before producing frames.
    /// If downstream signals backpressure (Busy), frames will be dropped
    /// to prevent lag buildup.
    pub fn set_flow_state(&mut self, handle: FlowStateHandle) {
        self.flow_state = Some(handle);
    }
}

impl Controllable for LibCameraSrc {
    type Control = CaptureStatsHandle;

    /// The source's drop counters, by cause, readable while it runs (#712).
    ///
    /// Clone it *before* `executor.start()`: the element is moved into its
    /// task there. The counts can change earlier: the camera started at
    /// construction, and the frames its capture thread finds no room for
    /// before start, with nobody reading them, are counted as backpressure.
    fn control(&self) -> CaptureStatsHandle {
        self.stats.clone()
    }
}

/// Hand a captured frame to the element, or drop it when the frames already
/// captured fill the queue to the element: the consumer is behind, and a
/// live source does not wait for it. The drop is counted as backpressure
/// (#713); it was logged only at trace level, so in the common slow
/// consumer case frames went missing while every counter stayed at 0.
/// `false` when the element is gone.
fn ship(
    frame_tx: &tokio_mpsc::Sender<CapturedFrame>,
    frame: CapturedFrame,
    stats: &CaptureStatsHandle,
) -> bool {
    match frame_tx.try_send(frame) {
        Ok(()) => true,
        Err(tokio_mpsc::error::TrySendError::Full(_)) => {
            dropped_for_backpressure(
                stats,
                "the queue from the capture thread is full (nothing reads the source fast \
                 enough, or at all: before start, or while paused)",
            );
            true
        }
        Err(tokio_mpsc::error::TrySendError::Closed(_)) => false,
    }
}

/// Count a frame dropped because the consumer is behind, and say so on the
/// 1st, 2nd, 4th, 8th…: a source nothing reads drops every frame, and every
/// 30th was a warning a second.
fn dropped_for_backpressure(stats: &CaptureStatsHandle, why: &str) {
    let dropped = stats.record_backpressure();
    if dropped.is_power_of_two() {
        tracing::warn!(
            "libcamera: dropping frame due to backpressure, {why} (total dropped: {dropped})"
        );
    }
}

impl Drop for LibCameraSrc {
    fn drop(&mut self) {
        // Signal shutdown
        let _ = self.shutdown.send(());

        // Wait for thread to finish
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl AsyncSource for LibCameraSrc {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    async fn produce(&mut self, ctx: &mut ProduceContext<'_>) -> Result<ProduceResult> {
        // Check for downstream backpressure before receiving
        // libcamera is a live source - dropping frames is better than accumulating lag
        if let Some(ref flow_state) = self.flow_state
            && !flow_state.should_produce()
        {
            // Drain one frame from the receiver to keep the capture thread
            // running, and count it once there is one.
            if self.receiver.recv().await.is_none() {
                // The capture thread ended: no frame will come, whatever
                // downstream does.
                return Ok(ProduceResult::Eos);
            }
            dropped_for_backpressure(&self.stats, "downstream is busy");
            flow_state.record_drop();

            return Ok(ProduceResult::WouldBlock);
        }

        match self.receiver.recv().await {
            // Added without memory to write into (`add_async_source`, and the
            // factory's `libcamerasrc`): the frame goes into the source's own
            // arena. Asking the context for a buffer it did not have panicked
            // (#558).
            Some(frame) if !ctx.has_buffer() => {
                let len = frame.data.len();
                if len == 0 {
                    return Ok(ProduceResult::WouldBlock);
                }
                let Some(mut slot) = self.output.try_acquire(len, "libcamerasrc")? else {
                    // A live source: a frame with nowhere to go is dropped,
                    // as one is under backpressure above, but counted apart
                    // (#631): this one says the budget is too small.
                    let dropped = self.stats.record_arena_full();
                    if dropped.is_power_of_two() {
                        tracing::warn!(
                            "libcamerasrc: dropping a frame, the source's own arena is full \
                             ({len} bytes; {dropped} so far)"
                        );
                    }
                    return Ok(ProduceResult::WouldBlock);
                };
                slot.data_mut()[..len].copy_from_slice(&frame.data);
                let mut metadata = Metadata::from_sequence(frame.sequence);
                metadata.pts = self.calculate_pts(frame.timestamp_ns);
                if self.frame_duration > ClockTime::ZERO {
                    metadata.duration = self.frame_duration;
                }
                let handle = MemoryHandle::with_len(slot, len);
                Ok(ProduceResult::OwnBuffer(Buffer::new(handle, metadata)))
            }
            Some(frame) => {
                let len = frame.data.len();
                if len > 0 && len <= ctx.output().len() {
                    ctx.output()[..len].copy_from_slice(&frame.data);
                    ctx.set_pts(self.calculate_pts(frame.timestamp_ns));
                    ctx.set_sequence(frame.sequence);
                    if self.frame_duration > ClockTime::ZERO {
                        ctx.metadata_mut().duration = self.frame_duration;
                    }
                    Ok(ProduceResult::Produced(len))
                } else if len > ctx.output().len() {
                    // Buffer too small - request larger buffer
                    tracing::warn!(
                        "libcamera frame ({} bytes) exceeds output buffer ({} bytes)",
                        len,
                        ctx.output().len()
                    );
                    Ok(ProduceResult::WouldBlock)
                } else {
                    Ok(ProduceResult::WouldBlock)
                }
            }
            None => Ok(ProduceResult::Eos),
        }
    }

    fn preferred_buffer_size(&self) -> Option<usize> {
        if self.negotiated.frame_size > 0 {
            Some(self.negotiated.frame_size as usize)
        } else {
            // Assume worst case (RGB24) for the negotiated size
            Some((self.negotiated.width * self.negotiated.height * 3) as usize)
        }
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::io_bound()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_framerate_to_duration() {
        assert_eq!(framerate_to_duration_us(30, 1).unwrap(), 33333);
        assert_eq!(framerate_to_duration_us(30000, 1001).unwrap(), 33366);
        assert_eq!(framerate_to_duration_us(15, 1).unwrap(), 66666);
        assert_eq!(framerate_to_duration_us(1, 1).unwrap(), 1_000_000);
        assert!(framerate_to_duration_us(0, 1).is_err());
        assert!(framerate_to_duration_us(30, 0).is_err());
    }

    #[test]
    fn test_clamp_frame_duration() {
        // In range: unchanged
        assert_eq!(
            clamp_frame_duration_us(33333, Some((10_000, 100_000))),
            33333
        );
        // Below min / above max: clamped
        assert_eq!(
            clamp_frame_duration_us(5_000, Some((10_000, 100_000))),
            10_000
        );
        assert_eq!(
            clamp_frame_duration_us(200_000, Some((10_000, 100_000))),
            100_000
        );
        // No or nonsensical bounds: passthrough
        assert_eq!(clamp_frame_duration_us(33333, None), 33333);
        assert_eq!(clamp_frame_duration_us(33333, Some((-1, 100))), 33333);
        assert_eq!(clamp_frame_duration_us(33333, Some((100, 10))), 33333);
    }

    #[test]
    fn test_reduce_fraction() {
        assert_eq!(reduce_fraction(1_000_000, 33333), (1_000_000, 33333)); // coprime
        assert_eq!(reduce_fraction(1_000_000, 50_000), (20, 1));
        assert_eq!(reduce_fraction(1_000_000, 66666), (500_000, 33333));
        assert_eq!(reduce_fraction(30, 0), (1, 0)); // gcd(30, 0) = 30; no panic
    }

    /// A source with no camera behind it: its frames come from the returned
    /// sender, as the capture thread would send them. Nothing is opened.
    fn without_camera() -> (LibCameraSrc, tokio_mpsc::Sender<CapturedFrame>) {
        let (frame_tx, frame_rx) = tokio_mpsc::channel(4);
        let (shutdown_tx, _) = std_mpsc::sync_channel(1);
        let src = LibCameraSrc {
            receiver: frame_rx,
            shutdown: shutdown_tx,
            thread: None,
            config: LibCameraConfig::default(),
            negotiated: NegotiatedInfo {
                width: 8,
                height: 8,
                frame_size: 64,
                frame_duration_us: None,
            },
            framerate: None,
            frame_duration: ClockTime::ZERO,
            camera_id: "test".to_string(),
            first_timestamp_ns: AtomicI64::new(i64::MIN),
            flow_state: None,
            stats: CaptureStatsHandle::new(),
            output: OutputArena::new(defaults::SOURCE_SLOT_COUNT).grow_to_fit(),
        };
        (src, frame_tx)
    }

    fn frame(sequence: u64) -> CapturedFrame {
        CapturedFrame {
            data: vec![7; 64],
            timestamp_ns: 1_000_000 * sequence as i64,
            sequence,
        }
    }

    /// A frame dropped because the source's own arena is full is counted
    /// apart from one dropped under backpressure (#631): the first says the
    /// budget is too small, the second that the consumer is slow.
    #[tokio::test]
    async fn libcamera_counts_an_arena_full_drop_apart_from_backpressure() {
        let (mut src, frames) = without_camera();
        let stats = src.control();
        // One slot, as an executor budget of one buffer sizes it.
        src.set_output_budget(OutputBudget::new(1, 0));
        let flow = crate::pipeline::flow::new_flow_state();
        src.set_flow_state(flow.clone());
        for sequence in 0..3 {
            frames.send(frame(sequence)).await.unwrap();
        }

        // Downstream is busy: the frame is dropped under backpressure.
        flow.set_signal(crate::pipeline::flow::FlowSignal::Busy);
        let mut ctx = ProduceContext::without_buffer();
        assert!(matches!(
            src.produce(&mut ctx).await.unwrap(),
            ProduceResult::WouldBlock
        ));
        assert_eq!(stats.frames_dropped_backpressure(), 1);

        // Downstream is ready again; the next frame takes the one slot, and
        // is held, as a consumer holds it.
        flow.set_signal(crate::pipeline::flow::FlowSignal::Ready);
        let mut ctx = ProduceContext::without_buffer();
        let held = match src.produce(&mut ctx).await.unwrap() {
            ProduceResult::OwnBuffer(buffer) => buffer,
            _ => panic!("expected the frame in the source's own arena"),
        };

        // The third has nowhere to go: dropped, but not as backpressure.
        let mut ctx = ProduceContext::without_buffer();
        assert!(matches!(
            src.produce(&mut ctx).await.unwrap(),
            ProduceResult::WouldBlock
        ));
        assert_eq!(
            stats.frames_dropped_backpressure(),
            1,
            "an arena-full drop is not backpressure"
        );
        assert_eq!(flow.frames_dropped(), 1, "nor a drop on the link");
        assert_eq!(stats.frames_dropped_arena_full(), 1);

        // Once the consumer lets go, frames flow again.
        drop(held);
        frames.send(frame(3)).await.unwrap();
        let mut ctx = ProduceContext::without_buffer();
        assert!(matches!(
            src.produce(&mut ctx).await.unwrap(),
            ProduceResult::OwnBuffer(_)
        ));
        assert_eq!(stats.frames_dropped_backpressure(), 1);
        assert_eq!(stats.frames_dropped_arena_full(), 1);
        assert_eq!(stats.frames_dropped(), 2);
    }

    /// A frame the capture thread has no room for in the queue to the
    /// element is counted as backpressure (#713). The consumer is behind:
    /// the source task waits on a full link, `produce` is not called, and
    /// the queue fills. That drop was logged at trace level only, so in the
    /// common slow-consumer case frames went missing with every counter at
    /// 0.
    #[tokio::test]
    async fn libcamera_counts_a_frame_the_capture_thread_drops_on_a_full_queue() {
        let (mut src, frames) = without_camera();
        let stats = src.control();

        // The queue holds four frames; the fifth has no room.
        for sequence in 0..5 {
            assert!(
                ship(&frames, frame(sequence), &stats),
                "the element is there"
            );
        }
        assert_eq!(stats.frames_dropped_backpressure(), 1);

        // The element takes one, and the next frame has room.
        let mut ctx = ProduceContext::without_buffer();
        assert!(matches!(
            src.produce(&mut ctx).await.unwrap(),
            ProduceResult::OwnBuffer(_)
        ));
        assert!(ship(&frames, frame(5), &stats));
        assert_eq!(stats.frames_dropped_backpressure(), 1);
        assert_eq!(stats.frames_dropped_arena_full(), 0, "not a full arena");
        assert_eq!(stats.frames_dropped(), 1);

        // The element is gone: the capture loop ends.
        drop(src);
        assert!(!ship(&frames, frame(6), &stats));
    }

    /// The capture thread ended (the camera is gone) while downstream is
    /// busy: the source ends, as it does when downstream is ready (#843).
    #[tokio::test]
    async fn libcamera_ends_when_the_capture_thread_does_under_backpressure() {
        let (mut src, frames) = without_camera();
        let stats = src.control();
        let flow = crate::pipeline::flow::new_flow_state();
        flow.set_signal(crate::pipeline::flow::FlowSignal::Busy);
        src.set_flow_state(flow.clone());
        frames.send(frame(0)).await.unwrap();
        drop(frames);

        // The frame captured before the end is dropped, and counted.
        let mut ctx = ProduceContext::without_buffer();
        assert!(matches!(
            src.produce(&mut ctx).await.unwrap(),
            ProduceResult::WouldBlock
        ));
        let mut ctx = ProduceContext::without_buffer();
        assert!(matches!(
            src.produce(&mut ctx).await.unwrap(),
            ProduceResult::Eos
        ));
        assert_eq!(stats.frames_dropped(), 1, "the end is not a drop");
        assert_eq!(flow.frames_dropped(), 1);
    }

    /// The drop counters are read while the pipeline runs, through the
    /// handle taken before `start()` moved the source into its task (#712).
    /// They were getters on the element, which nothing can call once the
    /// pipeline runs: the only time the counts change.
    #[tokio::test]
    async fn libcamera_drops_are_read_while_the_pipeline_runs() {
        use crate::pipeline::flow::{FlowSignal, new_flow_state};
        use crate::pipeline::{Executor, Pipeline};

        let (mut src, frames) = without_camera();
        let flow = new_flow_state();
        flow.set_signal(FlowSignal::Busy);
        src.set_flow_state(flow);
        let stats = src.control();

        let mut pipeline = Pipeline::new();
        let cam = pipeline.add_async_source("cam", src);
        let sink = pipeline.add_sink("sink", crate::elements::NullSink::new());
        pipeline.link(cam, sink).unwrap();
        let handle = Executor::new().start(&mut pipeline).unwrap();
        assert!(
            pipeline.get_element_mut::<LibCameraSrc>("cam").is_none(),
            "the source is in its task"
        );

        // Downstream is busy: each frame is dropped as it comes.
        for sequence in 0..3 {
            frames.send(frame(sequence)).await.unwrap();
        }
        let counted = async {
            while stats.frames_dropped_backpressure() < 3 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(10), counted)
            .await
            .expect("the drops were not seen while the pipeline ran");
        assert_eq!(stats.frames_dropped(), 3);
        handle.abort_and_wait().await;
    }

    /// Resolve the hardware-test camera id from `PARALLAX_LIBCAMERA_TEST_DEVICE`
    /// (`auto` = first enumerated camera, anything else = a libcamera id).
    fn test_camera_id() -> Option<String> {
        let value = std::env::var("PARALLAX_LIBCAMERA_TEST_DEVICE").ok()?;
        if value == "auto" {
            enumerate_cameras().ok()?.first().map(|c| c.id.clone())
        } else {
            Some(value)
        }
    }

    /// End-to-end hardware smoke test: open with a requested frame rate,
    /// check the rate read-back, pull frames with monotonic PTS and duration
    /// metadata, and shut down promptly. One test (not three) because
    /// parallel test processes would fight over the camera.
    #[tokio::test]
    async fn test_capture_smoke_on_hardware() {
        let Some(id) = test_camera_id() else {
            println!("PARALLAX_LIBCAMERA_TEST_DEVICE not set, skipping");
            return;
        };

        let config = LibCameraConfig {
            width: 640,
            height: 480,
            framerate: Some((15, 1)),
            ..Default::default()
        };
        let mut src = LibCameraSrc::with_camera_and_config(&id, config).expect("open camera");
        assert!(src.width() > 0 && src.height() > 0, "negotiated size");

        // Rate read-back: the clamped request, as a sane fps fraction
        let (num, den) = src.framerate().expect("framerate reported");
        let fps = f64::from(num) / f64::from(den);
        assert!((0.5..=240.0).contains(&fps), "implausible fps {fps}");
        // Same µs-granularity conversion the source applies
        let expected_duration =
            ClockTime::from_nanos(framerate_to_duration_us(num, den).unwrap() * 1000);

        let arena = crate::memory::SharedArena::new(4 * 1024 * 1024, 4).expect("arena");
        let mut last_pts: Option<ClockTime> = None;
        let mut first_pts = ClockTime::ZERO;
        const FRAMES: u64 = 15;
        for i in 0..FRAMES {
            arena.reclaim();
            let slot = arena.acquire().expect("arena slot");
            let mut ctx = ProduceContext::new(slot);
            match src.produce(&mut ctx).await.expect("produce") {
                ProduceResult::Produced(len) => {
                    assert!(len > 0, "frame {i} is empty");
                    let pts = ctx.metadata().pts;
                    assert_ne!(pts, ClockTime::NONE, "frame {i} has no PTS");
                    if let Some(prev) = last_pts {
                        assert!(pts > prev, "PTS not monotonic: {pts:?} <= {prev:?}");
                    } else {
                        first_pts = pts;
                    }
                    last_pts = Some(pts);
                    assert_eq!(
                        ctx.metadata().duration,
                        expected_duration,
                        "duration hint must match the reported rate"
                    );
                }
                _ => panic!("frame {i}: unexpected produce result"),
            }
        }

        // Measured rate is informational: pipeline handlers (notably UVC)
        // may ignore FrameDurationLimits and run at their own rate.
        let span = last_pts.unwrap() - first_pts;
        let measured_fps = (FRAMES - 1) as f64 / (span.nanos() as f64 / 1e9);
        println!("requested {fps:.2} fps, measured {measured_fps:.2} fps over {FRAMES} frames");

        // Drop must join the capture thread promptly
        let begin = std::time::Instant::now();
        drop(src);
        assert!(
            begin.elapsed() < Duration::from_secs(2),
            "shutdown took {:?}",
            begin.elapsed()
        );
    }
}
