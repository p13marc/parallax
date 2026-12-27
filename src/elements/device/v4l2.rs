//! V4L2 video capture (fallback).
//!
//! V4L2 (Video4Linux2) provides direct access to video capture devices.
//! This is a fallback for when libcamera is not available or for simple
//! webcams that don't need ISP processing.
//!
//! ## Example
//!
//! ```rust,ignore
//! use parallax::elements::device::v4l2::{V4l2Src, V4l2DeviceInfo};
//!
//! // List available devices
//! let devices = V4l2Src::enumerate_devices()?;
//! for dev in &devices {
//!     println!("{}: {}", dev.path.display(), dev.name);
//! }
//!
//! // Open default camera
//! let camera = V4l2Src::new("/dev/video0")?;
//! ```
//!
//! ## DMA-BUF Export
//!
//! For zero-copy GPU pipelines, enable DMA-BUF export mode:
//!
//! ```rust,ignore
//! use parallax::elements::device::v4l2::{V4l2Src, V4l2Config};
//!
//! let config = V4l2Config {
//!     dmabuf_export: true,  // Export via VIDIOC_EXPBUF
//!     ..Default::default()
//! };
//! let camera = V4l2Src::with_config("/dev/video0", config)?;
//!
//! // Camera now declares DmaBuf as preferred memory type
//! // Pipeline will automatically select DMA-BUF path when downstream supports it
//! ```

use std::os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::path::PathBuf;
use std::time::Duration;

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use v4l::buffer::Type;
use v4l::io::mmap::Stream as MmapStream;
use v4l::io::traits::CaptureStream;
use v4l::prelude::*;
use v4l::v4l_sys::v4l2_buffer;
use v4l::video::Capture;

use crate::buffer::{Buffer, MemoryHandle};
use crate::clock::ClockTime;
use crate::control::{CaptureStatsHandle, Controllable};
use crate::element::{ExecutionHints, ProduceContext, ProduceResult, Source};
use crate::elements::network::recv::{nothing_yet, readable_within};
use crate::error::{Error, Result};
use crate::format::{
    CapsValue, ElementMediaCaps, FormatCaps, FormatMemoryCap, MemoryCaps, PixelFormat, VideoCodec,
    VideoFormatCaps,
};
use crate::memory::{
    DmaBufSegment, DmaBufSlot, MemoryType, OutputArena, OutputBudget, SharedSlotRef, defaults,
};
use crate::metadata::Metadata;
use crate::pipeline::flow::FlowStateHandle;

use super::DeviceError;

/// Check if V4L2 is available on this system.
pub fn is_available() -> bool {
    // Check if any video devices exist
    std::path::Path::new("/dev/video0").exists()
        || enumerate_devices().map(|d| !d.is_empty()).unwrap_or(false)
}

/// Information about a V4L2 device.
#[derive(Debug, Clone)]
pub struct V4l2DeviceInfo {
    /// Device path (e.g., /dev/video0).
    pub path: PathBuf,
    /// Device name.
    pub name: String,
    /// Driver name.
    pub driver: String,
    /// Bus information.
    pub bus_info: String,
}

/// Enumerate V4L2 devices.
pub fn enumerate_devices() -> Result<Vec<V4l2DeviceInfo>> {
    let mut devices = Vec::new();

    // Scan /dev/video* devices
    for i in 0..64 {
        let path = PathBuf::from(format!("/dev/video{}", i));
        if !path.exists() {
            continue;
        }

        // Try to open and query the device
        match Device::with_path(&path) {
            Ok(dev) => {
                if let Ok(caps) = dev.query_caps() {
                    // Only include capture devices
                    if caps
                        .capabilities
                        .contains(v4l::capability::Flags::VIDEO_CAPTURE)
                    {
                        devices.push(V4l2DeviceInfo {
                            path,
                            name: caps.card.clone(),
                            driver: caps.driver.clone(),
                            bus_info: caps.bus.clone(),
                        });
                    }
                }
            }
            Err(_) => continue,
        }
    }

    Ok(devices)
}

/// V4L2 video capture configuration.
#[derive(Debug, Clone)]
pub struct V4l2Config {
    /// Desired width.
    pub width: u32,
    /// Desired height.
    pub height: u32,
    /// Desired fourcc format (e.g., "YUYV", "MJPG").
    pub fourcc: Option<String>,
    /// Number of buffers, at least 2: a smaller count is raised to 2 (#783).
    /// The source keeps the frame it is copying while the driver fills the
    /// next, and it waits for the driver only while the driver has a buffer
    /// to fill.
    pub buffer_count: u32,
    /// Desired frame rate as frames-per-second numerator/denominator
    /// (e.g. `(30, 1)` for 30 fps, `(30000, 1001)` for 29.97 fps).
    /// `None` keeps the driver default. Applied via `VIDIOC_S_PARM`; drivers
    /// clamp to the nearest supported rate — read the actual rate back with
    /// [`V4l2Src::framerate`].
    pub framerate: Option<(u32, u32)>,
    /// Export buffers as DMA-BUF file descriptors.
    ///
    /// When enabled:
    /// - Buffers are exported via VIDIOC_EXPBUF
    /// - Zero-copy path to GPU or other processes
    /// - `output_media_caps()` declares DmaBuf as preferred memory type
    ///
    /// When disabled (default):
    /// - Standard mmap capture with copy to arena
    /// - Compatible with any downstream element
    pub dmabuf_export: bool,
}

impl Default for V4l2Config {
    fn default() -> Self {
        Self {
            width: 640,
            height: 480,
            fourcc: None,
            buffer_count: 4,
            framerate: None,
            dmabuf_export: false,
        }
    }
}

/// The fewest buffers the source asks the driver for: see
/// [`V4l2Config::buffer_count`].
const MIN_BUFFERS: u32 = 2;

/// The longest one wait for the driver lasts (#783), whether for a frame on
/// the copy path, a buffer on the dma-buf path, or the frame a backpressure
/// drop discards. `produce` runs on a tokio worker, and the source task
/// checks `stop()` only between calls, so a camera that stops delivering
/// can hold `stop()` and `abort()` no longer than this. It is the bound a
/// sync network source keeps (`recv::RECV_POLL`, #572), and it costs a
/// camera nothing: the wait ends as soon as a frame is ready, however slow
/// the frame rate.
const FRAME_POLL: Duration = Duration::from_millis(100);

/// The buffers the source asks the driver for, from what the caller asked.
fn buffer_count(config: &V4l2Config) -> u32 {
    config.buffer_count.max(MIN_BUFFERS)
}

/// A supported format from the V4L2 device.
#[derive(Debug, Clone)]
pub struct V4l2SupportedFormat {
    /// FourCC code.
    pub fourcc: [u8; 4],
    /// Supported resolutions (width, height).
    pub resolutions: Vec<(u32, u32)>,
}

// VIDIOC_EXPBUF ioctl for exporting V4L2 buffers as DMA-BUF fds.
// The v4l crate doesn't expose this directly, so we use raw ioctls.
// See: https://www.kernel.org/doc/html/latest/userspace-api/media/v4l/vidioc-expbuf.html

/// VIDIOC_EXPBUF ioctl number: _IOWR('V', 16, struct v4l2_exportbuffer)
const VIDIOC_EXPBUF: libc::c_ulong = 0xc040_5610;

/// V4L2 buffer type for video capture.
const V4L2_BUF_TYPE_VIDEO_CAPTURE: u32 = 1;

/// v4l2_exportbuffer structure for VIDIOC_EXPBUF ioctl.
#[repr(C)]
struct V4l2ExportBuffer {
    /// Buffer type (V4L2_BUF_TYPE_VIDEO_CAPTURE).
    type_: u32,
    /// Buffer index to export.
    index: u32,
    /// Plane index (0 for single-planar formats).
    plane: u32,
    /// Flags (O_CLOEXEC, O_RDONLY, etc.).
    flags: u32,
    /// OUTPUT: Exported DMA-BUF file descriptor.
    fd: i32,
    /// Reserved for future use.
    reserved: [u32; 11],
}

/// V4L2 video capture source.
///
/// This source captures video frames from a V4L2 device using memory-mapped
/// buffers for efficient zero-copy capture.
///
/// # Device Lifecycle
///
/// The device is properly released when V4l2Src is dropped. The stream
/// buffers are unmapped and streaming is stopped before the device is closed.
///
/// # DMA-BUF Export Mode
///
/// When `dmabuf_export` is enabled in the config, buffers are exported as
/// DMA-BUF file descriptors using VIDIOC_EXPBUF. This enables zero-copy
/// sharing with GPU pipelines or other processes.
pub struct V4l2Src {
    /// The V4L2 device - must be kept alive for the stream to work.
    /// Option allows us to control drop order (stream first, then device).
    device: Option<Device>,
    /// The mmap stream - dropped before device.
    stream: Option<MmapStream<'static>>,
    /// Device path.
    path: PathBuf,
    /// Actual format being used.
    width: u32,
    height: u32,
    fourcc: [u8; 4],
    /// Every format the device lists, with its sizes, for a caller choosing
    /// one before opening. The caps are the one it was opened at (#725).
    supported_formats: Vec<V4l2SupportedFormat>,
    /// Actual frame rate as fps numerator/denominator (None if the driver
    /// doesn't report streaming parameters).
    framerate: Option<(u32, u32)>,
    /// Frame duration derived from the actual rate (buffer duration hint).
    frame_duration: ClockTime,
    /// The length the driver gave its buffers (`VIDIOC_QUERYBUF`, #727):
    /// what each is mapped at, on the CPU path by the `v4l` crate and on the
    /// dma-buf path by [`map_buffer`], so the most a dequeued frame can be.
    /// The slots a frame is copied into are this long.
    buffer_len: usize,
    /// The driver's `bytesperline` for the first plane (0 when it says
    /// nothing): rows may be padded past the picture's width (#580).
    stride: u32,
    /// Arena for buffer allocation (per-source to avoid contention).
    output: OutputArena,
    /// Whether to export buffers as DMA-BUF file descriptors.
    dmabuf_export: bool,
    /// One long-lived mapping per exported buffer (#145) — mapped once at
    /// open, shared by every in-flight [`DmaBufSlot`]. Replaces the old
    /// per-frame try_clone + mmap.
    dmabuf_segments: Vec<std::sync::Arc<DmaBufSegment>>,
    /// Fed by each in-flight slot's last-drop hook; drained in `produce`
    /// to re-queue (QBUF) the buffer — `buffer_count` is the real
    /// backpressure depth.
    dmabuf_release_tx: std::sync::mpsc::Sender<u32>,
    dmabuf_release_rx: std::sync::mpsc::Receiver<u32>,
    /// Buffers currently queued to the driver (dmabuf mode bookkeeping).
    driver_queued: u32,
    /// Whether the explicit-QBUF/STREAMON path has started.
    dmabuf_streaming: bool,
    /// What the downstream link negotiated (#145): dmabuf is emitted ONLY
    /// when this says `MemoryType::DmaBuf`; `None` (no negotiation ran)
    /// keeps the CPU copy path — safe by default.
    negotiated_memory: Option<MemoryType>,
    /// Flow state handle for downstream backpressure monitoring.
    flow_state: Option<FlowStateHandle>,
    /// Frames dropped, by cause: under backpressure, for a full arena
    /// (#711), and unfinished by the driver (#580) or overrunning their
    /// buffer (#727), both in the incomplete count. Handed out by
    /// [`control`](Controllable::control), to be read while the source runs
    /// (#712).
    stats: CaptureStatsHandle,
    /// First V4L2 timestamp in microseconds (for relative PTS calculation).
    /// i64::MIN indicates "not yet set".
    first_timestamp_usec: AtomicI64,
    /// Where the mmap stream stands between two `produce` calls (#783).
    mmap_state: MmapState,
}

/// Convert a V4L2 timestamp to microseconds since epoch.
fn v4l2_timestamp_to_usec(ts: &v4l::timestamp::Timestamp) -> i64 {
    // Casts kept for portability: the libc time types differ per target.
    #[allow(clippy::unnecessary_cast)]
    {
        ts.sec as i64 * 1_000_000 + ts.usec as i64
    }
}

impl V4l2Src {
    /// Calculate relative PTS from a V4L2 timestamp.
    ///
    /// V4L2 provides absolute timestamps (usually CLOCK_MONOTONIC).
    /// We convert to relative time from the first captured frame.
    ///
    /// Takes the one field it needs, not `self`: it is called while the
    /// frame still borrows the stream.
    fn calculate_pts(first: &AtomicI64, ts: &v4l::timestamp::Timestamp) -> ClockTime {
        let current_usec = v4l2_timestamp_to_usec(ts);

        // Try to set the first timestamp atomically (only first frame sets it)
        let _ = first.compare_exchange(i64::MIN, current_usec, Ordering::SeqCst, Ordering::SeqCst);

        let first_usec = first.load(Ordering::SeqCst);
        let relative_usec = (current_usec - first_usec).max(0) as u64;

        // Convert microseconds to nanoseconds
        ClockTime::from_nanos(relative_usec * 1000)
    }

    /// Create a capture source for the given device path.
    pub fn new(device_path: &str) -> Result<Self> {
        Self::with_config(device_path, V4l2Config::default())
    }

    /// Create a capture source with specific configuration.
    pub fn with_config(device_path: &str, config: V4l2Config) -> Result<Self> {
        let path = PathBuf::from(device_path);

        // Open device
        let dev = Device::with_path(&path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                DeviceError::NotFound(device_path.to_string())
            } else if e.kind() == std::io::ErrorKind::PermissionDenied {
                DeviceError::PermissionDenied(device_path.to_string())
            } else if e.kind() == std::io::ErrorKind::ResourceBusy
                || e.raw_os_error() == Some(libc::EBUSY)
            {
                // The single most common camera failure: something else already
                // has the device open. It was reaching callers as an opaque
                // V4l2(io error), which cannot be matched on — so a supervisor
                // could not tell "retry in a moment" from "this camera is gone".
                DeviceError::Busy(device_path.to_string())
            } else {
                DeviceError::V4l2(e)
            }
        })?;

        // What the device lists, for `supported_formats()`: the caps are
        // the format it is opened at below (#725).
        let supported_formats = Self::query_supported_formats(&dev);

        // Set format
        let fourcc = if let Some(ref fcc) = config.fourcc {
            let bytes = fcc.as_bytes();
            if bytes.len() >= 4 {
                [bytes[0], bytes[1], bytes[2], bytes[3]]
            } else {
                // Default to YUYV
                *b"YUYV"
            }
        } else {
            // Try MJPG first (compressed, less bandwidth), fallback to YUYV
            *b"MJPG"
        };

        let mut format = v4l::Format::new(config.width, config.height, v4l::FourCC::new(&fourcc));
        format = dev.set_format(&format).map_err(DeviceError::V4l2)?;

        let width = format.width;
        let height = format.height;
        let actual_fourcc = format.fourcc.repr;
        let stride = format.stride;

        // Frame rate: VIDIOC_S_PARM takes a time-per-frame interval, the
        // inverse of fps. Drivers clamp to the nearest supported rate, so
        // read the applied parameters back for the real value.
        let applied_params = if let Some((num, den)) = config.framerate {
            if num == 0 || den == 0 {
                return Err(crate::error::Error::Config(format!(
                    "invalid framerate {num}/{den}"
                )));
            }
            let params = v4l::video::capture::Parameters::new(v4l::Fraction::new(den, num));
            Some(dev.set_params(&params).map_err(DeviceError::V4l2)?)
        } else {
            dev.params().ok()
        };
        let framerate = applied_params.and_then(|p| {
            let interval = p.interval;
            if interval.numerator == 0 || interval.denominator == 0 {
                None
            } else {
                // interval = seconds-per-frame; fps = inverse
                Some((interval.denominator, interval.numerator))
            }
        });
        let frame_duration = framerate
            .map(|(num, den)| ClockTime::from_nanos((1_000_000_000u64 * den as u64) / num as u64))
            .unwrap_or(ClockTime::ZERO);

        // Create mmap stream
        let buffers = buffer_count(&config);
        let stream = MmapStream::with_buffers(&dev, Type::VideoCapture, buffers)
            .map_err(DeviceError::V4l2)?;

        // SAFETY: We store both `dev` and `stream` in the struct, ensuring
        // the device outlives the stream. The stream is dropped first in our
        // Drop implementation, then the device.
        let stream: MmapStream<'static> = unsafe { std::mem::transmute(stream) };

        // A frame is at most the buffer it is dequeued from (#727): the
        // length the driver gave its buffers, which the stream above mapped
        // them at. Not `sizeimage`, which some drivers report as 0, and not
        // a guess from the fourcc in its place, which was too small for a
        // large MJPG frame. Every buffer of a queue is as long as the first.
        let buffer_len =
            driver_buffer_len(&query_buffer(dev.handle().fd(), 0).map_err(DeviceError::V4l2)?)?;

        let dmabuf_segments = if config.dmabuf_export {
            Self::export_buffers(&dev, buffers)?
        } else {
            Vec::new()
        };
        let (dmabuf_release_tx, dmabuf_release_rx) = std::sync::mpsc::channel();

        Ok(Self {
            device: Some(dev),
            stream: Some(stream),
            path,
            width,
            height,
            fourcc: actual_fourcc,
            supported_formats,
            framerate,
            frame_duration,
            buffer_len,
            stride,
            output: OutputArena::new(defaults::VIDEO_CAPTURE_SLOT_COUNT),
            dmabuf_export: config.dmabuf_export,
            dmabuf_segments,
            dmabuf_release_tx,
            dmabuf_release_rx,
            driver_queued: 0,
            dmabuf_streaming: false,
            negotiated_memory: None,
            flow_state: None,
            stats: CaptureStatsHandle::new(),
            first_timestamp_usec: AtomicI64::new(i64::MIN),
            mmap_state: MmapState::Idle,
        })
    }

    /// Export the driver's buffers as DMA-BUFs (VIDIOC_EXPBUF), each mapped
    /// once (#145) at the length the driver gave it (#727). In-flight
    /// [`DmaBufSlot`]s share these mappings; dropping a slot returns its
    /// index, never unmaps.
    fn export_buffers(dev: &Device, buffer_count: u32) -> Result<Vec<Arc<DmaBufSegment>>> {
        let device_fd = dev.handle().fd();
        let mut segments = Vec::with_capacity(buffer_count as usize);

        for i in 0..buffer_count {
            // Asked first: an fd exported before a failed query would leak.
            let queried = query_buffer(device_fd, i).map_err(DeviceError::V4l2)?;
            let mut expbuf = V4l2ExportBuffer {
                type_: V4L2_BUF_TYPE_VIDEO_CAPTURE,
                index: i,
                plane: 0,
                flags: libc::O_CLOEXEC as u32 | libc::O_RDWR as u32,
                fd: 0,
                reserved: [0; 11],
            };

            // SAFETY: VIDIOC_EXPBUF is a standard V4L2 ioctl that exports a buffer
            // as a DMA-BUF fd. The device fd is valid and the struct is properly
            // initialized.
            let ret = unsafe { libc::ioctl(device_fd, VIDIOC_EXPBUF, &mut expbuf) };

            if ret < 0 {
                let err = std::io::Error::last_os_error();
                return Err(DeviceError::V4l2(err).into());
            }

            // SAFETY: On success, VIDIOC_EXPBUF returns a valid DMA-BUF fd in expbuf.fd
            let owned_fd = unsafe { OwnedFd::from_raw_fd(expbuf.fd) };
            segments.push(map_buffer(owned_fd, &queried)?);
        }

        Ok(segments)
    }

    /// Query supported formats from the device.
    fn query_supported_formats(dev: &Device) -> Vec<V4l2SupportedFormat> {
        let mut formats = Vec::new();

        // Enumerate supported formats
        if let Ok(format_descs) = dev.enum_formats() {
            for fmt_desc in format_descs {
                let fourcc = fmt_desc.fourcc.repr;

                // Query supported frame sizes for this format
                let mut resolutions = Vec::new();
                if let Ok(sizes) = dev.enum_framesizes(fmt_desc.fourcc) {
                    for size in sizes {
                        match size.size {
                            v4l::framesize::FrameSizeEnum::Discrete(d) => {
                                resolutions.push((d.width, d.height));
                            }
                            v4l::framesize::FrameSizeEnum::Stepwise(s) => {
                                // For stepwise, add common resolutions within range
                                for (w, h) in &[
                                    (640, 480),
                                    (800, 600),
                                    (1280, 720),
                                    (1920, 1080),
                                    (3840, 2160),
                                ] {
                                    if *w >= s.min_width
                                        && *w <= s.max_width
                                        && *h >= s.min_height
                                        && *h <= s.max_height
                                    {
                                        resolutions.push((*w, *h));
                                    }
                                }
                            }
                        }
                    }
                }

                // If no resolutions found, add a default
                if resolutions.is_empty() {
                    resolutions.push((640, 480));
                }

                formats.push(V4l2SupportedFormat {
                    fourcc,
                    resolutions,
                });
            }
        }

        formats
    }

    /// Every format the device lists, with its sizes: what a source could
    /// be opened at instead ([`V4l2Config::fourcc`], `width`, `height`).
    /// Its caps are only the one it was opened at (#725).
    pub fn supported_formats(&self) -> &[V4l2SupportedFormat] {
        &self.supported_formats
    }

    /// Get the actual frame rate as fps numerator/denominator, as reported
    /// by the driver after clamping the configured rate (`None` if the
    /// driver doesn't report streaming parameters).
    pub fn framerate(&self) -> Option<(u32, u32)> {
        self.framerate
    }

    /// Describe the frames this device is producing, in-band on the buffer.
    ///
    /// A source *originates* geometry — downstream elements must never have to
    /// infer it from the buffer size. A compressed capture (MJPG) says its
    /// codec and the size of its pictures, as a demuxer's packets do (#850),
    /// never `VideoRaw`: its bytes are not raw video. A fourcc that is
    /// neither gets nothing.
    ///
    /// `strided` is for a frame that leaves where the driver wrote it (the
    /// dma-buf path): its rows are as far apart as the driver put them, and
    /// the layout says so. A frame copied into the arena was repacked on
    /// the way ([`FrameShape::copy`]) and is packed.
    fn stamp_geometry(&self, metadata: &mut Metadata, strided: bool) {
        let Some(pixel_format) = crate::converters::PixelFormat::from_fourcc(&self.fourcc) else {
            if let Some(codec) = coded_fourcc(&self.fourcc) {
                metadata.set_coded_video_dims(codec, self.width, self.height);
                if let (Some(coded), Some((num, den))) = (&mut metadata.coded, self.framerate) {
                    coded.framerate = crate::format::Framerate::new(num, den);
                }
            }
            return;
        };

        match driver_layout(pixel_format, self.width, self.height, self.stride) {
            Some(layout) if strided => {
                metadata.set_video_planes(self.width, self.height, pixel_format, layout);
            }
            _ => metadata.set_video_dims(self.width, self.height, pixel_format),
        }
        if let Some((num, den)) = self.framerate {
            metadata.set_framerate(crate::format::Framerate::new(num, den));
        }
    }

    /// What the frame copy, and the rule that keeps or drops a frame on
    /// either path, need to know about the picture: the raw format and the
    /// driver's layout when its rows are padded.
    fn frame_shape(&self) -> FrameShape {
        let raw = crate::converters::PixelFormat::from_fourcc(&self.fourcc);
        FrameShape {
            raw,
            padded: raw.and_then(|format| {
                driver_layout(format, self.width, self.height, self.stride)
                    .map(|layout| (format, layout))
            }),
            width: self.width,
            height: self.height,
        }
    }

    /// Get the device path.
    pub fn path(&self) -> &PathBuf {
        &self.path
    }

    /// Get the actual capture width.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Get the actual capture height.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Get the actual fourcc format.
    pub fn fourcc(&self) -> &[u8; 4] {
        &self.fourcc
    }

    /// Enumerate available devices.
    pub fn enumerate_devices() -> Result<Vec<V4l2DeviceInfo>> {
        enumerate_devices()
    }

    /// Stop capturing and release the device.
    ///
    /// This is called automatically on drop, but can be called explicitly
    /// to release the device early.
    pub fn stop(&mut self) {
        // Drop stream first to stop streaming and unmap buffers
        self.stream.take();
        // Then drop the device to close the file descriptor
        self.device.take();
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

impl Controllable for V4l2Src {
    type Control = CaptureStatsHandle;

    /// The source's drop counters, by cause, readable while it runs (#712).
    ///
    /// Clone it *before* `executor.start()`: the element is moved into its
    /// task there, and that is when the counts start to change.
    fn control(&self) -> CaptureStatsHandle {
        self.stats.clone()
    }
}

impl V4l2Src {
    /// Whether produce() is in dmabuf flow-through mode (#145).
    fn dmabuf_flow_active(&self) -> bool {
        self.dmabuf_export
            && self.negotiated_memory == Some(MemoryType::DmaBuf)
            && !self.dmabuf_segments.is_empty()
    }

    /// Explicit QBUF/DQBUF capture (#145): each dequeued buffer index goes
    /// downstream as a refcounted [`DmaBufSlot`] whose last drop sends the
    /// index back for re-queueing. The driver only ever overwrites buffers
    /// it owns, so an in-flight frame can never be torn — `buffer_count`
    /// is the true backpressure depth, and all-slots-downstream surfaces
    /// as `WouldBlock` rather than a deadlocked dequeue.
    ///
    /// The buffer comes back through [`dequeue`], with what the driver said
    /// of it, and [`dmabuf_frame`](Self::dmabuf_frame) makes the frame of
    /// it. A driver with no buffer filled within [`FRAME_POLL`] is
    /// `WouldBlock` too (#783).
    fn produce_dmabuf(&mut self) -> Result<ProduceResult> {
        use v4l::io::traits::{CaptureStream, Stream as _};

        let stream = self
            .stream
            .as_mut()
            .ok_or_else(|| DeviceError::NotFound("device closed".to_string()))?;

        if !self.dmabuf_streaming {
            for index in 0..self.dmabuf_segments.len() {
                CaptureStream::queue(stream, index).map_err(DeviceError::V4l2)?;
            }
            self.driver_queued = self.dmabuf_segments.len() as u32;
            stream.start().map_err(DeviceError::V4l2)?;
            self.dmabuf_streaming = true;
        }

        // Recycle slots released downstream: hand them back to the driver.
        while let Ok(index) = self.dmabuf_release_rx.try_recv() {
            CaptureStream::queue(stream, index as usize).map_err(DeviceError::V4l2)?;
            self.driver_queued += 1;
        }

        // Downstream holds every buffer — a dequeue now would wait forever.
        if self.driver_queued == 0 {
            return Ok(ProduceResult::WouldBlock);
        }

        let handle = stream.handle();
        // SAFETY: `handle` holds the device's fd open until it drops, after
        // the dequeue.
        let fd = unsafe { BorrowedFd::borrow_raw(handle.fd()) };
        let Some((index, meta)) = dequeue(fd, FRAME_POLL).map_err(DeviceError::V4l2)? else {
            return Ok(ProduceResult::WouldBlock);
        };
        self.driver_queued -= 1;
        Ok(match self.dmabuf_frame(index, &meta) {
            Some(frame) => ProduceResult::OwnBuffer(frame),
            None => ProduceResult::WouldBlock,
        })
    }

    /// The buffer a dequeued dma-buf frame leaves as, from what the driver
    /// said of it (#663), or `None` for a frame the driver did not finish.
    ///
    /// The frame is timed and numbered by the driver, and kept or dropped
    /// by [`FrameShape::filled`], as on the CPU path. A compressed frame is
    /// the `bytesused` bytes the driver filled. A raw one is the whole
    /// buffer: the plane layout it is stamped with says where its rows are,
    /// and those must be addressable for every row's stride. The buffer is
    /// mapped at the length the driver gave it ([`map_buffer`], #727), so a
    /// frame it holds fits. A dropped frame's slot goes when this returns,
    /// and its last drop sends `index` back to be queued to the driver
    /// again on the next `produce`.
    fn dmabuf_frame(&mut self, index: u32, meta: &v4l::buffer::Metadata) -> Option<Buffer> {
        let shape = self.frame_shape();
        let slot = std::sync::Arc::new(DmaBufSlot::with_release(
            std::sync::Arc::clone(&self.dmabuf_segments[index as usize]),
            index,
            Box::new({
                let tx = self.dmabuf_release_tx.clone();
                move |idx| {
                    let _ = tx.send(idx);
                }
            }),
        ));
        // Every frame dequeued is timed, whether or not it is kept: the
        // first one sets the origin the rest are measured from.
        let pts = Self::calculate_pts(&self.first_timestamp_usec, &meta.timestamp);

        let memory = match shape.filled(slot.segment().size(), meta) {
            Filled::Frame(_) if shape.raw.is_some() => MemoryHandle::from_dmabuf(slot),
            Filled::Frame(len) => MemoryHandle::from_dmabuf_with_len(slot, 0, len),
            dropped => {
                self.count_dropped(dropped);
                return None;
            }
        };

        let mut metadata = Metadata::new().with_pts(pts);
        metadata.sequence = u64::from(meta.sequence);
        if self.frame_duration > ClockTime::ZERO {
            metadata.duration = self.frame_duration;
        }
        self.stamp_geometry(&mut metadata, true);
        Some(Buffer::new(memory, metadata))
    }

    /// Count a frame [`FrameShape::filled`] dropped, one the driver did not
    /// finish (#580) or says overran its buffer (#727), as incomplete, and
    /// say so on the first, the second, the fourth and so on.
    fn count_dropped(&self, why: Filled) {
        let so_far = self.stats.record_incomplete();
        if !so_far.is_power_of_two() {
            return;
        }
        match why {
            Filled::Unfinished { len, flagged } => tracing::warn!(
                "v4l2src: dropping a frame the driver did not finish ({} bytes{}; {} so far)",
                len,
                if flagged { ", flagged as an error" } else { "" },
                so_far
            ),
            Filled::Overrun { used, buffer } => tracing::warn!(
                "v4l2src: dropping a frame the driver says is {used} bytes, \
                 past the end of its {buffer}-byte buffer ({so_far} so far)"
            ),
            // Not dropped: nothing to say.
            Filled::Frame(_) => {}
        }
    }
}

/// What the driver says of its buffer `index` (`VIDIOC_QUERYBUF`), whose
/// `length` is how long the buffer is.
fn query_buffer(fd: RawFd, index: u32) -> std::io::Result<v4l2_buffer> {
    let mut buf = v4l2_buffer {
        index,
        type_: Type::VideoCapture as u32,
        memory: v4l::Memory::Mmap as u32,
        // SAFETY: a plain C struct, for which all zeroes is a valid value
        // (the crate's own query starts from the same).
        ..unsafe { std::mem::zeroed() }
    };
    // SAFETY: VIDIOC_QUERYBUF takes a `v4l2_buffer`, which `buf` is, and it
    // outlives the call; the fd is the device's, which the caller holds.
    unsafe {
        v4l::v4l2::ioctl(
            fd,
            v4l::v4l2::vidioc::VIDIOC_QUERYBUF,
            (&mut buf as *mut v4l2_buffer).cast(),
        )?;
    }
    Ok(buf)
}

/// How long the driver's buffer is, from what `VIDIOC_QUERYBUF` said of it
/// (#727): its `length`, the size of the buffer (not of a frame in it).
///
/// It is what the `v4l` crate maps the buffer at on the CPU path, and what
/// the dma-buf path maps the exported buffer at, so a frame the driver puts
/// in it fits either way. It is not `sizeimage`, which some drivers report
/// as 0, nor a guess from the fourcc in its place: the guess for MJPG,
/// width × height, cut a larger frame short, and the one for a format it
/// did not know, four bytes a pixel, could be longer than the buffer, which
/// fails the mapping.
fn driver_buffer_len(buf: &v4l2_buffer) -> Result<usize> {
    match buf.length {
        0 => Err(Error::Element(format!(
            "v4l2src: the driver gave buffer {} no length",
            buf.index
        ))),
        len => Ok(len as usize),
    }
}

/// Map an exported buffer once, at the length the driver gave it
/// ([`driver_buffer_len`]); `queried` is what `VIDIOC_QUERYBUF` said of the
/// buffer `fd` is the export of.
fn map_buffer(fd: OwnedFd, queried: &v4l2_buffer) -> Result<Arc<DmaBufSegment>> {
    Ok(Arc::new(DmaBufSegment::from_fd(
        fd,
        driver_buffer_len(queried)?,
    )?))
}

/// Take a filled buffer back from the driver (`VIDIOC_DQBUF`) on the
/// device's `fd`, with what the driver said of it: the bytes it filled, its
/// flags, when the frame was captured and its number. `None` when the
/// driver has filled none within `within`.
///
/// `CaptureStream::dequeue` makes the same call but keeps all that to
/// itself: only `next()` hands it out, and `next()` first queues the
/// previous buffer again, which on the dma-buf path may still be
/// downstream. It waited for a buffer as the crate does, with no timeout,
/// so a camera that stopped delivering held `stop()` for good (#783). A
/// driver in error is ready at once, and the dequeue reports its error.
fn dequeue(
    fd: BorrowedFd<'_>,
    within: Duration,
) -> std::io::Result<Option<(u32, v4l::buffer::Metadata)>> {
    // The fd is non-blocking: wait until the driver has a buffer to give.
    if !readable_within(fd, within)? {
        return Ok(None);
    }
    let mut buf = v4l2_buffer {
        type_: Type::VideoCapture as u32,
        memory: v4l::Memory::Mmap as u32,
        // SAFETY: a plain C struct, for which all zeroes is a valid value
        // (the crate's own dequeue starts from the same).
        ..unsafe { std::mem::zeroed() }
    };
    // SAFETY: VIDIOC_DQBUF takes a `v4l2_buffer`, which `buf` is, and it
    // outlives the call; the fd is borrowed, so open for the call.
    let dequeued = unsafe {
        v4l::v4l2::ioctl(
            fd.as_raw_fd(),
            v4l::v4l2::vidioc::VIDIOC_DQBUF,
            (&mut buf as *mut v4l2_buffer).cast(),
        )
    };
    match dequeued {
        Ok(()) => {}
        // Nothing dequeued after all (a wakeup with no buffer, a signal):
        // the driver still has every buffer it had.
        Err(e) if nothing_yet(&e) => return Ok(None),
        Err(e) => return Err(e),
    }
    Ok(Some((
        buf.index,
        v4l::buffer::Metadata {
            bytesused: buf.bytesused,
            flags: buf.flags.into(),
            field: buf.field,
            timestamp: buf.timestamp.into(),
            sequence: buf.sequence,
        },
    )))
}

/// A slot of the source's own arena for a frame of `len` bytes, or `None`
/// when downstream holds every slot (#711).
///
/// The frame is out of the driver by then, so `None` drops it. The drop is
/// counted apart from backpressure, since it says the output budget is too
/// small for what downstream holds, and logged on the first, the second,
/// the fourth and so on: it used to go without a count or a word. A frame
/// larger than the slot, or a failed mapping, is still an error.
fn own_slot(
    output: &mut OutputArena,
    stats: &CaptureStatsHandle,
    len: usize,
) -> Result<Option<SharedSlotRef>> {
    let slot = output.try_acquire(len, "v4l2src")?;
    if slot.is_none() {
        let dropped = stats.record_arena_full();
        if dropped.is_power_of_two() {
            tracing::warn!(
                "v4l2src: dropping a frame, the source's own arena is full \
                 ({len} bytes; {dropped} so far)"
            );
        }
    }
    Ok(slot)
}

/// Where the `v4l` crate's mmap stream stands between two `produce` calls:
/// what [`next_frame`] must do before it may call `next()` (#783).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MmapState {
    /// Not started: the first `next()` queues every buffer and starts the
    /// stream.
    Idle,
    /// Streaming, and the buffer `next()` queues again is ours: the frame
    /// handed out last, or one taken back from the driver.
    Holding,
    /// Streaming, but a `next()` ran out of time after it had queued the
    /// buffer it held. That buffer is the driver's again, and `next()`
    /// would queue it a second time, which the driver refuses (`EINVAL`),
    /// so a filled one is taken back first.
    Requeued,
}

/// What [`next_frame`] asks of the `v4l` crate's mmap stream: a seam, so the
/// order of its calls is tested against a model of the driver's queue
/// rather than a camera.
trait MmapQueue {
    /// Bound the wait of the stream's own dequeue to `within`.
    fn set_timeout(&mut self, within: Duration);
    /// Whether the driver has a filled buffer to give back within `within`,
    /// or is in error (the dequeue then says which).
    fn ready(&mut self, within: Duration) -> std::io::Result<bool>;
    /// Take a filled buffer back from the driver, making it the one the
    /// next `next()` queues again. Its frame is not read.
    fn dequeue(&mut self) -> std::io::Result<()>;
    /// Queue the buffer held (the first time: every buffer, and start the
    /// stream), then take the next filled one back, with what the driver
    /// said of it.
    fn next(&mut self) -> std::io::Result<(&[u8], &v4l::buffer::Metadata)>;
}

impl MmapQueue for MmapStream<'_> {
    fn set_timeout(&mut self, within: Duration) {
        MmapStream::set_timeout(self, within);
    }

    fn ready(&mut self, within: Duration) -> std::io::Result<bool> {
        let handle = self.handle();
        // SAFETY: `handle` holds the device's fd open until it drops, after
        // the poll.
        readable_within(unsafe { BorrowedFd::borrow_raw(handle.fd()) }, within)
    }

    fn dequeue(&mut self) -> std::io::Result<()> {
        CaptureStream::dequeue(self).map(|_| ())
    }

    fn next(&mut self) -> std::io::Result<(&[u8], &v4l::buffer::Metadata)> {
        CaptureStream::next(self)
    }
}

/// The next frame from the mmap stream, or `None` when the driver has none
/// within [`FRAME_POLL`] (#783).
///
/// The crate's `next()` queues the buffer it handed out last, then waits
/// for a filled one, with no timeout unless one is set: a camera that
/// stopped delivering held `produce`, and with it `stop()` and `abort()`,
/// for good. A timeout alone is not enough: when the wait runs out, `next()`
/// has queued its buffer already, and the next call would queue it again.
/// So `next()` is called only once the driver has a filled buffer ready,
/// and then it does not wait. The first call starts the stream, which
/// nothing can be ready before, and waits at most [`FRAME_POLL`]. When a
/// wait inside `next()` runs out all the same, the buffer is taken back
/// before `next()` may queue it again, and the frame in it is lost: in
/// practice the first frame of a camera slower than [`FRAME_POLL`] to
/// start. A driver in error is ready at once, and its dequeue fails: an
/// error, not a wait.
fn next_frame<'s, Q: MmapQueue + ?Sized>(
    stream: &'s mut Q,
    state: &mut MmapState,
) -> std::io::Result<Option<(&'s [u8], &'s v4l::buffer::Metadata)>> {
    match *state {
        MmapState::Idle => stream.set_timeout(FRAME_POLL),
        MmapState::Holding => {
            if !stream.ready(FRAME_POLL)? {
                return Ok(None);
            }
        }
        MmapState::Requeued => {
            if !stream.ready(FRAME_POLL)? {
                return Ok(None);
            }
            return match stream.dequeue() {
                // One wait a call: the next frame is the next call's.
                Ok(()) => {
                    *state = MmapState::Holding;
                    tracing::debug!(
                        "v4l2src: a frame came after the {FRAME_POLL:?} wait had run out; it is \
                         dropped unread, so that no buffer is queued twice"
                    );
                    Ok(None)
                }
                Err(e) if nothing_yet(&e) => Ok(None),
                Err(e) => Err(e),
            };
        }
    }
    match stream.next() {
        Ok(frame) => {
            *state = MmapState::Holding;
            Ok(Some(frame))
        }
        Err(e) if nothing_yet(&e) => {
            *state = MmapState::Requeued;
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

impl Drop for V4l2Src {
    fn drop(&mut self) {
        // Ensure proper drop order: stream first, then device
        self.stop();
    }
}

impl Source for V4l2Src {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    // #145: dmabuf is emitted only when the downstream link asked for it.
    fn set_negotiated_memory(&mut self, memory: MemoryType) {
        self.negotiated_memory = Some(memory);
    }

    fn produce(&mut self, ctx: &mut ProduceContext) -> Result<ProduceResult> {
        // Check for downstream backpressure before capturing
        // V4L2 is a live source - dropping frames is better than accumulating lag
        if let Some(ref flow_state) = self.flow_state
            && !flow_state.should_produce()
        {
            // Dequeue and discard a frame to keep the driver going, waiting
            // for it no longer than for any frame (#783), and count it when
            // there was one: a call that found none dropped nothing. In
            // dmabuf mode the explicit-QBUF bookkeeping owns the queue, so
            // the frame stays with the driver (capture simply stalls until
            // a buffer frees up) and nothing is dropped here: each call
            // used to count a drop all the same, one a millisecond.
            if !self.dmabuf_flow_active()
                && let Some(stream) = self.stream.as_mut()
                && next_frame(stream, &mut self.mmap_state)
                    .map_err(DeviceError::V4l2)?
                    .is_some()
            {
                let dropped = self.stats.record_backpressure();
                flow_state.record_drop();
                if dropped == 1 || dropped.is_multiple_of(30) {
                    tracing::warn!(
                        "V4L2: dropping frame due to backpressure (total dropped: {dropped})"
                    );
                }
            }

            return Ok(ProduceResult::WouldBlock);
        }

        // DMA-BUF flow-through (#145): only when the downstream link
        // negotiated DmaBuf. The old path desynced the exported fd from the
        // dequeued frame (index guessed from `sequence % n`), re-mmap'd per
        // frame, and let MmapStream::next() hand the buffer back to the
        // driver one produce() later while downstream might still be
        // reading it — safe then only because everything was copied.
        if self.dmabuf_flow_active() {
            return self.produce_dmabuf();
        }

        // A slot holds whatever the driver's buffer can (#727), and the
        // arena is built lazily on the first frame.
        self.output.set_min_slot_size(self.buffer_len);
        // Read before the stream is borrowed: the frame borrows it.
        let shape = self.frame_shape();

        let stream = self
            .stream
            .as_mut()
            .ok_or_else(|| DeviceError::NotFound("device closed".to_string()))?;

        // Capture a frame, or none when the driver has none ready within
        // `FRAME_POLL` (#783). The mapping is the driver's whole buffer, and
        // what the driver said of it decides how much of it is the frame.
        let Some((mapping, meta)) =
            next_frame(stream, &mut self.mmap_state).map_err(DeviceError::V4l2)?
        else {
            return Ok(ProduceResult::WouldBlock);
        };
        let sequence = meta.sequence;
        // Every frame dequeued is timed, whether or not it finds a slot:
        // the first one sets the origin the rest are measured from.
        let pts = Self::calculate_pts(&self.first_timestamp_usec, &meta.timestamp);

        // A frame the driver flags as bad, or one too short for its picture,
        // is dropped (#580, before review), and so is one it says overran
        // its buffer (#727): the next is a whole one.
        let buffer = match shape.filled(mapping.len(), meta) {
            Filled::Frame(len) => &mapping[..len],
            dropped => {
                self.count_dropped(dropped);
                return Ok(ProduceResult::WouldBlock);
            }
        };
        let len = shape.len(buffer.len());

        // One copy: from the driver's mapping into the memory the frame
        // leaves in (#381). The mapping goes back to the driver on the next
        // `next()`, so the frame cannot stay where it is — but it used to
        // be copied into a `Vec` first, to end the borrow of the stream
        // before anything else of `self` was touched, and from the `Vec`
        // into the slot: every frame through the heap, megabytes at a time
        // for raw video. `self.output` is a field of its own and can be
        // borrowed beside the stream, as the PTS origin above is; what
        // needs the whole of `self` waits until the copy is made.
        if !ctx.has_buffer() || len > ctx.capacity() {
            // No buffer provided or buffer too small, return our own buffer
            // from the arena. `acquire` vets the length, so a frame larger than
            // the driver's buffer length (#727) errors instead of panicking on
            // the copy — the manual check this replaces did the same job by
            // hand.
            let Some(mut slot) = own_slot(&mut self.output, &self.stats, len)? else {
                return Ok(ProduceResult::WouldBlock);
            };
            shape.copy(buffer, &mut slot.data_mut()[..len])?;

            let handle = MemoryHandle::with_len(slot, len);

            let mut metadata = Metadata::new().with_pts(pts);
            metadata.sequence = sequence as u64;
            if self.frame_duration > ClockTime::ZERO {
                metadata.duration = self.frame_duration;
            }
            self.stamp_geometry(&mut metadata, false);

            return Ok(ProduceResult::OwnBuffer(Buffer::new(handle, metadata)));
        }

        shape.copy(buffer, &mut ctx.output()[..len])?;
        ctx.set_pts(pts);
        ctx.set_sequence(sequence as u64);
        self.stamp_geometry(ctx.metadata_mut(), false);

        Ok(ProduceResult::Produced(len))
    }

    /// The length the driver gave its buffers (#727): no frame is longer.
    fn preferred_buffer_size(&self) -> Option<usize> {
        Some(self.buffer_len)
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::io_bound()
    }

    /// The format the device was opened at, and only that (#725).
    ///
    /// `VIDIOC_S_FMT` set one fourcc at one size, and every frame is in
    /// them: a raw format is declared at that size, a compressed one as its
    /// codec (MJPG as [`VideoCodec::Mjpeg`]), and a fourcc neither names as
    /// any format. It used to declare every raw format the device lists, at
    /// every size: a camera opened at MJPG, which lists YUYV too, negotiated
    /// YUYV and sent JPEG bytes. DMA-BUF comes first when the buffers are
    /// exported; the CPU copy is always there.
    /// [`supported_formats`](V4l2Src::supported_formats) is what the device
    /// lists, for choosing a format before opening.
    fn output_media_caps(&self) -> ElementMediaCaps {
        let format = opened_format(&self.fourcc, self.width, self.height);
        let mut caps = Vec::with_capacity(2);
        if self.dmabuf_export {
            caps.push(FormatMemoryCap::new(
                format.clone(),
                MemoryCaps::dmabuf_only(),
            ));
        }
        caps.push(FormatMemoryCap::new(format, MemoryCaps::cpu_only()));
        ElementMediaCaps::new(caps)
    }
}

/// The format of the frames a device opened at `fourcc`, `width` × `height`
/// gives (#725).
///
/// A raw format is that pixel format at that size, by
/// [`PixelFormat::from_fourcc`], the map the frames are stamped by, so the
/// caps and the frames cannot disagree. A compressed format is its codec
/// ([`coded_fourcc`]). A fourcc neither names is any format: it claims
/// nothing, where a raw format would be a lie a consumer reads the bytes by.
fn opened_format(fourcc: &[u8; 4], width: u32, height: u32) -> FormatCaps {
    if let Some(pixel_format) = PixelFormat::from_fourcc(fourcc) {
        return VideoFormatCaps {
            width: CapsValue::Fixed(width),
            height: CapsValue::Fixed(height),
            pixel_format: CapsValue::Fixed(pixel_format),
            ..VideoFormatCaps::any()
        }
        .into();
    }
    coded_fourcc(fourcc).map_or(FormatCaps::Any, FormatCaps::Video)
}

/// The codec of a compressed V4L2 format, for those a [`VideoCodec`] names.
/// `H264` and `HEVC` are elementary streams with start codes; `AVC1`, the
/// H.264 one without, is not among them.
fn coded_fourcc(fourcc: &[u8; 4]) -> Option<VideoCodec> {
    match fourcc {
        b"MJPG" | b"JPEG" => Some(VideoCodec::Mjpeg),
        b"H264" => Some(VideoCodec::H264),
        b"HEVC" => Some(VideoCodec::H265),
        b"VP80" => Some(VideoCodec::Vp8),
        b"VP90" => Some(VideoCodec::Vp9),
        _ => None,
    }
}

impl V4l2Src {
    /// Whether DMA-BUF export is enabled.
    pub fn is_dmabuf_export(&self) -> bool {
        self.dmabuf_export
    }
}

/// The layout the driver wrote a raw frame in, when its rows are padded
/// (`bytesperline` past the packed row); `None` when it is packed or the
/// driver gave no stride.
///
/// The single-planar API gives one `bytesperline`, for the first plane; the
/// others follow it as V4L2 defines them for each format: NV12's chroma rows
/// are as wide as its luma rows, I420's half as wide, and each plane starts
/// where the one before it ends.
fn driver_layout(
    format: crate::converters::PixelFormat,
    width: u32,
    height: u32,
    bytesperline: u32,
) -> Option<crate::format::PlaneLayout> {
    use crate::converters::PixelFormat;
    use crate::format::{PlaneDesc, PlaneLayout};

    let packed = PlaneLayout::packed(format, width, height);
    let stride = bytesperline as usize;
    if stride == 0 || stride <= packed.planes()[0].stride {
        return None;
    }
    let rows = height as usize;
    let layout = match format {
        PixelFormat::Nv12 | PixelFormat::P010 => PlaneLayout::from_planes(&[
            PlaneDesc { offset: 0, stride },
            PlaneDesc {
                offset: stride * rows,
                stride,
            },
        ]),
        PixelFormat::I420 => {
            // Half the luma pitch, as V4L2 defines it. An odd luma pitch is
            // one V4L2 leaves undefined (drivers align it far past that),
            // and half of it, rounded down, still holds a chroma row:
            // `stride` is past the packed row, so its half is at least half
            // the width rounded up (review 1063, #663). Taking an odd pitch
            // as packed instead would shear the picture again.
            let chroma = stride / 2;
            let chroma_rows = rows.div_ceil(2);
            PlaneLayout::from_planes(&[
                PlaneDesc { offset: 0, stride },
                PlaneDesc {
                    offset: stride * rows,
                    stride: chroma,
                },
                PlaneDesc {
                    offset: stride * rows + chroma * chroma_rows,
                    stride: chroma,
                },
            ])
        }
        _ if packed.planes().len() == 1 => {
            PlaneLayout::from_planes(&[PlaneDesc { offset: 0, stride }])
        }
        // `PixelFormat::from_fourcc` maps no other planar format, so no
        // frame gets here today. One added there needs its layout here, or
        // its padded frames go out sheared (review 1062).
        _ => return None,
    };
    Some(layout)
}

/// How a dequeued frame goes into the memory it leaves in.
struct FrameShape {
    /// The raw format the frame is in; `None` for a compressed one, which
    /// is as long as the driver says.
    raw: Option<crate::converters::PixelFormat>,
    /// A raw format whose rows the driver padded, and its layout: the copy
    /// drops the padding, so the frame leaves packed.
    padded: Option<(crate::converters::PixelFormat, crate::format::PlaneLayout)>,
    width: u32,
    height: u32,
}

/// What a dequeued buffer holds, by what the driver said of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Filled {
    /// A whole frame: the first this many bytes of the buffer.
    Frame(usize),
    /// A frame the driver did not finish: flagged as an error, or filled
    /// short of its picture. `len` is what it did fill.
    Unfinished { len: usize, flagged: bool },
    /// A frame the driver says is `used` bytes, longer than its buffer of
    /// `buffer` (#727): a driver fault, and not a whole frame, since the
    /// rest of it is nowhere.
    Overrun { used: usize, buffer: usize },
}

impl FrameShape {
    /// What a dequeued buffer of `mapping` bytes holds: the one rule both
    /// paths keep or drop a frame by, the copy and the dma-buf (#663).
    ///
    /// The frame is the buffer's first `bytesused` bytes (#580: an MJPG
    /// frame of 50 kB left as the whole `sizeimage`, the rest stale bytes).
    /// Zero, which some drivers report, means the driver did not say, and
    /// the whole buffer is the frame. More than the buffer is an overrun
    /// (#727), not a frame; it used to be cut to the buffer and sent on as
    /// whole. One the driver flagged as an error, or too short for its
    /// picture ([`complete`](Self::complete)), is unfinished.
    fn filled(&self, mapping: usize, meta: &v4l::buffer::Metadata) -> Filled {
        let len = match meta.bytesused as usize {
            0 => mapping,
            used if used > mapping => {
                return Filled::Overrun {
                    used,
                    buffer: mapping,
                };
            }
            used => used,
        };
        let flagged = meta.flags.contains(v4l::buffer::Flags::ERROR);
        if flagged || !self.complete(len) {
            Filled::Unfinished { len, flagged }
        } else {
            Filled::Frame(len)
        }
    }

    /// Whether `frame` bytes hold a whole picture. A raw frame shorter than
    /// its layout is one the driver gave up on part-way (uvcvideo hands
    /// those back with `nodrop=1`, its default); sent on, it ended the run
    /// at the first converter that checks its input.
    fn complete(&self, frame: usize) -> bool {
        let needed =
            match (self.padded, self.raw) {
                (Some((format, layout)), _) => layout.required_len(format, self.width, self.height),
                (None, Some(format)) => {
                    crate::format::PlaneLayout::packed(format, self.width, self.height)
                        .required_len(format, self.width, self.height)
                }
                (None, None) => return true,
            };
        frame >= needed
    }

    /// The bytes the frame takes once copied, from the `frame` bytes the
    /// driver wrote.
    fn len(&self, frame: usize) -> usize {
        match self.padded {
            Some((format, _)) => crate::format::PlaneLayout::packed(
                format,
                self.width,
                self.height,
            )
            .required_len(format, self.width, self.height),
            None => frame,
        }
    }

    /// Copy the frame into `dst` (as long as [`len`](Self::len) said).
    fn copy(&self, frame: &[u8], dst: &mut [u8]) -> Result<()> {
        match self.padded {
            Some((format, layout)) => {
                layout
                    .repack_into(frame, format, self.width, self.height, dst)
                    .map_err(|e| crate::error::Error::Element(format!("v4l2src: {e}")))?;
            }
            None => dst.copy_from_slice(frame),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The frame is the part of the mapping the driver filled (#580). The
    /// mapping is the whole buffer; an MJPG frame is a fraction of it, and
    /// the rest is what an earlier frame left there. One the driver says is
    /// longer than the buffer is not whole (#727): it was cut to the buffer
    /// and sent on as a frame.
    #[test]
    fn the_frame_is_what_the_driver_filled() {
        let mjpg = FrameShape {
            raw: None,
            padded: None,
            width: 640,
            height: 480,
        };
        let filled = |bytesused| {
            mjpg.filled(
                600_000,
                &dequeued(bytesused, v4l::buffer::Flags::empty(), 0, 0),
            )
        };
        assert_eq!(filled(50_000), Filled::Frame(50_000));
        assert_eq!(filled(0), Filled::Frame(600_000), "0: not said");
        assert_eq!(
            filled(700_000),
            Filled::Overrun {
                used: 700_000,
                buffer: 600_000
            },
            "past its buffer"
        );
    }

    /// A frame the driver flagged, or filled short of its layout, is
    /// incomplete, and is dropped rather than shown with stale rows (#580).
    #[test]
    fn a_frame_the_driver_did_not_finish_is_incomplete() {
        use crate::converters::PixelFormat;
        let shape = |raw| FrameShape {
            raw,
            padded: None,
            width: 640,
            height: 480,
        };
        let yuyv = shape(Some(PixelFormat::Yuyv));
        assert!(yuyv.complete(640 * 480 * 2));
        assert!(!yuyv.complete(400_000), "short of 614400");
        // What the driver said: short, or flagged however full.
        let full = 640 * 480 * 2;
        let filled = |bytesused, flags| yuyv.filled(full, &dequeued(bytesused, flags, 0, 0));
        assert_eq!(
            filled(400_000, v4l::buffer::Flags::empty()),
            Filled::Unfinished {
                len: 400_000,
                flagged: false
            }
        );
        assert_eq!(
            filled(full as u32, v4l::buffer::Flags::ERROR),
            Filled::Unfinished {
                len: full,
                flagged: true
            }
        );
        assert_eq!(
            filled(full as u32, v4l::buffer::Flags::empty()),
            Filled::Frame(full)
        );
        // A compressed frame is as long as the driver says.
        assert!(shape(None).complete(50_000));
        // Padded: the layout's own length.
        let padded = FrameShape {
            raw: Some(PixelFormat::Nv12),
            padded: Some((
                PixelFormat::Nv12,
                driver_layout(PixelFormat::Nv12, 6, 4, 16).unwrap(),
            )),
            width: 6,
            height: 4,
        };
        assert!(padded.complete(64 + 16 + 6));
        assert!(!padded.complete(64 + 6));
    }

    /// Padded rows are dropped on the copy, so the frame leaves packed, as
    /// its metadata says (#580). The copy took the padding along, under
    /// packed geometry: every row after the first was sheared.
    #[test]
    fn padded_rows_leave_packed() {
        use crate::converters::PixelFormat;
        use crate::format::PlaneLayout;

        // 6x2 YUYV (12 bytes a row) with rows 16 bytes apart; NV12 and I420
        // 6x4 with a 16-byte luma stride.
        for (format, width, height) in [
            (PixelFormat::Yuyv, 6, 2),
            (PixelFormat::Nv12, 6, 4),
            (PixelFormat::I420, 6, 4),
        ] {
            let layout = driver_layout(format, width, height, 16).expect("padded");
            let packed = PlaneLayout::packed(format, width, height);
            // A frame in the driver's layout: each used byte is its index in
            // the packed frame, the padding 0xEE.
            let mut driver = vec![0xEEu8; layout.full_span_len(format, width, height)];
            let mut expected = Vec::new();
            for (plane, dense) in layout
                .resolved(format, width, height)
                .zip(packed.resolved(format, width, height))
            {
                for row in 0..plane.rows {
                    for x in 0..plane.row_bytes {
                        let value = (dense.offset + row * dense.row_bytes + x) as u8;
                        driver[plane.offset + row * plane.stride + x] = value;
                        expected.push(value);
                    }
                }
            }

            let shape = FrameShape {
                raw: Some(format),
                padded: Some((format, layout)),
                width,
                height,
            };
            let len = shape.len(driver.len());
            let mut out = vec![0u8; len];
            shape.copy(&driver, &mut out).unwrap();
            assert_eq!(out, expected, "{format:?}");
        }

        // The layouts themselves, as V4L2 defines the single-planar formats
        // (review: the copy above checks the repack against the layout,
        // not the layout against V4L2). (offset, stride) per plane.
        for (format, height, planes) in [
            (PixelFormat::Yuyv, 2, vec![(0, 16)]),
            (PixelFormat::Nv12, 4, vec![(0, 16), (64, 16)]),
            (PixelFormat::I420, 4, vec![(0, 16), (64, 8), (80, 8)]),
        ] {
            let layout = driver_layout(format, 6, height, 16).expect("padded");
            let got: Vec<(usize, usize)> = layout
                .resolved(format, 6, height)
                .map(|plane| (plane.offset, plane.stride))
                .collect();
            assert_eq!(got, planes, "{format:?}");
        }

        // Packed rows, or no stride from the driver: nothing to undo.
        assert!(driver_layout(PixelFormat::Yuyv, 6, 2, 12).is_none());
        assert!(driver_layout(PixelFormat::Yuyv, 6, 2, 0).is_none());
    }

    /// What `VIDIOC_QUERYBUF` says of a driver's buffer `index` that is
    /// `length` bytes long.
    fn queried(index: u32, length: usize) -> v4l2_buffer {
        v4l2_buffer {
            index,
            length: length as u32,
            type_: Type::VideoCapture as u32,
            memory: v4l::Memory::Mmap as u32,
            // SAFETY: a plain C struct, for which all zeroes is valid.
            ..unsafe { std::mem::zeroed() }
        }
    }

    /// A memfd of `len` bytes: a stand-in for a buffer a driver exports.
    fn exported(len: usize) -> OwnedFd {
        let fd = rustix::fs::memfd_create("v4l2src-test", rustix::fs::MemfdFlags::CLOEXEC)
            .expect("memfd");
        rustix::fs::ftruncate(&fd, len as u64).expect("size the memfd");
        fd
    }

    /// A source with no device behind it, over two memfd stand-ins for the
    /// buffers a driver exports, `mapping` bytes long and mapped as the
    /// open maps them ([`map_buffer`]): the dma-buf path from the dequeue
    /// on, without a camera (#663).
    fn dmabuf_src(
        fourcc: &[u8; 4],
        width: u32,
        height: u32,
        stride: u32,
        mapping: usize,
    ) -> V4l2Src {
        let dmabuf_segments = (0..2)
            .map(|index| map_buffer(exported(mapping), &queried(index, mapping)).expect("map it"))
            .collect();
        let (dmabuf_release_tx, dmabuf_release_rx) = std::sync::mpsc::channel();
        V4l2Src {
            device: None,
            stream: None,
            path: PathBuf::from("/dev/video-test"),
            width,
            height,
            fourcc: *fourcc,
            supported_formats: Vec::new(),
            framerate: Some((30, 1)),
            frame_duration: ClockTime::from_nanos(33_333_333),
            buffer_len: mapping,
            stride,
            output: OutputArena::new(defaults::VIDEO_CAPTURE_SLOT_COUNT),
            dmabuf_export: true,
            dmabuf_segments,
            dmabuf_release_tx,
            dmabuf_release_rx,
            driver_queued: 0,
            dmabuf_streaming: true,
            negotiated_memory: Some(MemoryType::DmaBuf),
            flow_state: None,
            stats: CaptureStatsHandle::new(),
            first_timestamp_usec: AtomicI64::new(i64::MIN),
            mmap_state: MmapState::Idle,
        }
    }

    /// What a driver says of a buffer it hands back: `usec` into its
    /// hundredth second.
    fn dequeued(
        bytesused: u32,
        flags: v4l::buffer::Flags,
        usec: i64,
        sequence: u32,
    ) -> v4l::buffer::Metadata {
        v4l::buffer::Metadata {
            bytesused,
            flags,
            timestamp: v4l::timestamp::Timestamp::new(100, usec),
            sequence,
            ..Default::default()
        }
    }

    /// A compressed frame on the dma-buf path is the part of the exported
    /// buffer the driver filled (#663). An MJPG frame of 50 kB went out as
    /// the driver's whole `sizeimage`, the rest stale bytes: what #580 fixed
    /// on the CPU path.
    #[test]
    fn a_compressed_dmabuf_frame_is_what_the_driver_filled() {
        use v4l::buffer::Flags;
        let mut src = dmabuf_src(b"MJPG", 640, 480, 0, 600_000);

        let frame = src
            .dmabuf_frame(0, &dequeued(50_000, Flags::empty(), 0, 0))
            .expect("a whole frame");
        assert_eq!(frame.memory_type(), MemoryType::DmaBuf);
        assert_eq!(frame.len(), 50_000);

        // Zero: the driver did not say, and the frame is the whole buffer.
        let frame = src
            .dmabuf_frame(1, &dequeued(0, Flags::empty(), 33_333, 1))
            .expect("a whole frame");
        assert_eq!(frame.len(), 600_000, "0: not said");
    }

    /// A frame the driver did not finish is dropped on the dma-buf path, as
    /// on the CPU path since #580, and its buffer goes back to the driver
    /// (#663). It was sent on at the whole buffer's length, its unfilled
    /// rows what an earlier frame left there: a torn picture. Dropped
    /// without going back, it would leave the driver's rotation for good,
    /// and capture would stall.
    #[test]
    fn an_unfinished_dmabuf_frame_goes_back_to_the_driver() {
        use crate::converters::PixelFormat;
        use v4l::buffer::Flags;
        let full = 640 * 480 * 2;
        let mut src = dmabuf_src(b"YUYV", 640, 480, 1280, full);
        let stats = src.control();

        // Filled short of its picture.
        let short = src.dmabuf_frame(1, &dequeued(400_000, Flags::empty(), 0, 0));
        assert!(short.is_none(), "a short frame is dropped");
        assert_eq!(src.dmabuf_release_rx.try_recv(), Ok(1), "and queued again");
        // Full, but flagged as an error.
        let flagged = src.dmabuf_frame(0, &dequeued(full as u32, Flags::ERROR, 33_333, 1));
        assert!(flagged.is_none(), "a flagged frame is dropped");
        assert_eq!(src.dmabuf_release_rx.try_recv(), Ok(0), "and queued again");
        // Said to be longer than its buffer (#727).
        let overrun = src.dmabuf_frame(1, &dequeued(full as u32 + 1, Flags::empty(), 0, 0));
        assert!(overrun.is_none(), "an overrun frame is dropped");
        assert_eq!(src.dmabuf_release_rx.try_recv(), Ok(1), "and queued again");
        assert_eq!(stats.frames_dropped_incomplete(), 3);
        assert_eq!(stats.frames_dropped(), 3, "nothing else dropped");

        // A whole raw frame leaves as the whole buffer: its planes say where
        // its rows are, and they are addressable for every row's stride.
        let frame = src
            .dmabuf_frame(1, &dequeued(full as u32, Flags::empty(), 66_666, 2))
            .expect("a whole frame");
        assert_eq!(frame.len(), full);
        assert_eq!(frame.metadata().video_dims(), Some((640, 480)));
        assert!(src.dmabuf_release_rx.try_recv().is_err(), "held downstream");
        drop(frame);
        assert_eq!(src.dmabuf_release_rx.try_recv(), Ok(1), "released");

        // Padded rows: whole at its layout's length, which is what decides.
        let layout = driver_layout(PixelFormat::Nv12, 6, 4, 16).unwrap();
        let mapping = layout.full_span_len(PixelFormat::Nv12, 6, 4);
        let mut src = dmabuf_src(b"NV12", 6, 4, 16, mapping);
        let frame = src
            .dmabuf_frame(0, &dequeued(64 + 16 + 6, Flags::empty(), 0, 0))
            .expect("whole at its layout's length");
        assert_eq!(frame.len(), mapping);
        assert_eq!(frame.metadata().plane_layout(), Some(layout));
        assert!(
            src.dmabuf_frame(1, &dequeued(64 + 6, Flags::empty(), 33_333, 1))
                .is_none(),
            "short of its layout"
        );
    }

    /// A frame on the dma-buf path is timed and numbered by the driver, as
    /// on the CPU path (#663). The `v4l` crate's dequeue kept that to
    /// itself, so the time was read off the clock when the frame was
    /// dequeued, and the number counted by the source.
    #[test]
    fn a_dmabuf_frame_is_timed_by_the_driver() {
        use v4l::buffer::Flags;
        let mut src = dmabuf_src(b"MJPG", 640, 480, 0, 600_000);

        let first = src
            .dmabuf_frame(0, &dequeued(50_000, Flags::empty(), 0, 41))
            .expect("a whole frame");
        let second = src
            .dmabuf_frame(1, &dequeued(50_000, Flags::empty(), 33_333, 42))
            .expect("a whole frame");
        assert_eq!(
            (first.metadata().sequence, second.metadata().sequence),
            (41, 42)
        );
        assert_eq!(first.metadata().pts, ClockTime::ZERO);
        assert_eq!(second.metadata().pts, ClockTime::from_nanos(33_333_000));
    }

    /// A frame dropped because the source's own arena is full is counted,
    /// apart from backpressure, and said (#711). The frame is out of the
    /// driver by then, and it went without a count or a word: frames
    /// vanished while every counter stayed at 0.
    #[test]
    fn v4l2src_counts_an_arena_full_drop_apart_from_backpressure() {
        let mut src = dmabuf_src(b"YUYV", 4, 2, 0, 16);
        let stats = src.control();
        // One slot, as an executor budget of one buffer sizes it.
        src.set_output_budget(OutputBudget::new(1, 0));

        let held = own_slot(&mut src.output, &src.stats, 16)
            .unwrap()
            .expect("the one slot");
        // Held downstream, as a consumer holds a frame.
        let held = MemoryHandle::with_len(held, 16);
        assert!(
            own_slot(&mut src.output, &src.stats, 16).unwrap().is_none(),
            "every slot is downstream"
        );
        assert_eq!(stats.frames_dropped_arena_full(), 1);
        assert_eq!(stats.frames_dropped_backpressure(), 0, "not backpressure");
        assert_eq!(stats.frames_dropped_incomplete(), 0);

        // Once the consumer lets go, frames flow again.
        drop(held);
        assert!(own_slot(&mut src.output, &src.stats, 16).unwrap().is_some());
        assert_eq!(stats.frames_dropped_arena_full(), 1);
    }

    /// The drop counters are read through a handle taken before the source
    /// was moved away, as `executor.start()` moves it into its task, and
    /// they count while it is out of reach (#712). They were getters on the
    /// element, which nothing can call once the pipeline runs: the only
    /// time the counts change.
    #[test]
    fn v4l2src_drops_are_read_after_the_source_moved() {
        use v4l::buffer::Flags;
        let full = 640 * 480 * 2;
        let mut src = dmabuf_src(b"YUYV", 640, 480, 1280, full);
        let stats = src.control();

        let (counted_tx, counted) = std::sync::mpsc::channel();
        let (release, release_rx) = std::sync::mpsc::channel::<()>();
        let task = std::thread::spawn(move || {
            // A frame the driver did not finish, and one with no slot.
            assert!(
                src.dmabuf_frame(0, &dequeued(400_000, Flags::empty(), 0, 0))
                    .is_none()
            );
            src.set_output_budget(OutputBudget::new(1, 0));
            let held = own_slot(&mut src.output, &src.stats, 16).unwrap();
            assert!(own_slot(&mut src.output, &src.stats, 16).unwrap().is_none());
            counted_tx.send(()).unwrap();
            // The source lives on, out of reach, until the counts are read.
            release_rx.recv().unwrap();
            drop((held, src));
        });

        counted.recv().unwrap();
        assert_eq!(stats.frames_dropped_incomplete(), 1);
        assert_eq!(stats.frames_dropped_arena_full(), 1);
        assert_eq!(stats.frames_dropped(), 2);
        release.send(()).unwrap();
        task.join().unwrap();
    }

    /// A model of a driver's capture queue as videobuf2 keeps it, behind
    /// the `v4l` crate's mmap stream: what [`next_frame`] is tested against
    /// without a camera (#783). Time passes in waits: each one that starts
    /// with nothing filled is a step of `camera` (a frame finished in it, or
    /// none), and a camera at the end of its script has stopped delivering.
    struct DriverModel {
        /// Whether the driver has each buffer, and filled it.
        owner: Vec<Owner>,
        /// Buffers queued to the driver, in the order it fills them.
        queued: std::collections::VecDeque<usize>,
        /// Buffers filled, in the order they are dequeued.
        filled: std::collections::VecDeque<usize>,
        /// What each buffer was filled with: its frame's number.
        frames: Vec<[u8; 1]>,
        meta: Vec<v4l::buffer::Metadata>,
        streaming: bool,
        /// The buffer the crate's `next()` queues again.
        index: usize,
        /// The crate's own poll timeout; `None` waits for good.
        timeout: Option<Duration>,
        /// Each wait's step: whether the camera finishes a frame in it.
        camera: std::collections::VecDeque<bool>,
        /// Frames the camera finished so far.
        sequence: u32,
        /// A driver in error: every poll is ready, every dequeue fails.
        error: bool,
        /// How long each wait was allowed to last (`None`: for good).
        waits: Vec<Option<Duration>>,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Owner {
        App,
        Driver,
        Filled,
    }

    impl DriverModel {
        fn new(buffers: usize, camera: &[bool]) -> Self {
            Self {
                owner: vec![Owner::App; buffers],
                queued: Default::default(),
                filled: Default::default(),
                frames: vec![[0]; buffers],
                meta: vec![v4l::buffer::Metadata::default(); buffers],
                streaming: false,
                index: 0,
                timeout: None,
                camera: camera.iter().copied().collect(),
                sequence: 0,
                error: false,
                waits: Vec::new(),
            }
        }

        /// One wait of at most `within` (`None`: for good), and whether a
        /// filled buffer is there at its end.
        fn wait(&mut self, within: Option<Duration>) -> bool {
            if self.error || !self.filled.is_empty() {
                return true;
            }
            loop {
                match self.camera.pop_front() {
                    Some(true) => {
                        self.finish_frame();
                        break;
                    }
                    Some(false) if within.is_some() => break,
                    Some(false) => {}
                    None if within.is_some() => break,
                    None => panic!(
                        "the driver's poll waits for good: produce never returns, and \
                         stop() and abort() wait with it"
                    ),
                }
            }
            self.waits.push(within);
            !self.filled.is_empty()
        }

        /// The camera finishes a frame, into the first buffer queued; one
        /// with no buffer queued is dropped by the driver.
        fn finish_frame(&mut self) {
            let sequence = self.sequence;
            self.sequence += 1;
            if let Some(index) = self.queued.pop_front() {
                self.frames[index] = [sequence as u8];
                self.meta[index].sequence = sequence;
                self.owner[index] = Owner::Filled;
                self.filled.push_back(index);
            }
        }

        /// `VIDIOC_QBUF`: refused for a buffer the driver has already.
        fn queue(&mut self, index: usize) -> std::io::Result<()> {
            if self.owner[index] != Owner::App {
                return Err(std::io::Error::from_raw_os_error(libc::EINVAL));
            }
            self.owner[index] = Owner::Driver;
            self.queued.push_back(index);
            Ok(())
        }
    }

    impl MmapQueue for DriverModel {
        fn set_timeout(&mut self, within: Duration) {
            self.timeout = Some(within);
        }

        fn ready(&mut self, within: Duration) -> std::io::Result<bool> {
            // videobuf2 answers a poll before the stream starts at once,
            // with an error.
            Ok(!self.streaming || self.wait(Some(within)))
        }

        fn dequeue(&mut self) -> std::io::Result<()> {
            // The crate's: a poll with its own timeout, then the dequeue.
            if !self.wait(self.timeout) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "VIDIOC_DQBUF",
                ));
            }
            if self.error {
                return Err(std::io::Error::from_raw_os_error(libc::EIO));
            }
            let index = self.filled.pop_front().expect("a filled buffer");
            self.owner[index] = Owner::App;
            self.index = index;
            Ok(())
        }

        fn next(&mut self) -> std::io::Result<(&[u8], &v4l::buffer::Metadata)> {
            if self.streaming {
                self.queue(self.index)?;
            } else {
                for index in 0..self.owner.len() {
                    self.queue(index)?;
                }
                self.streaming = true;
            }
            MmapQueue::dequeue(self)?;
            Ok((&self.frames[self.index][..], &self.meta[self.index]))
        }
    }

    /// The frames `calls` calls of [`next_frame`] hand out, by number.
    fn frames_out(driver: &mut DriverModel, state: &mut MmapState, calls: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for call in 0..calls {
            match next_frame(driver, state) {
                Ok(Some((frame, meta))) => {
                    assert_eq!(u32::from(frame[0]), meta.sequence);
                    out.push(frame[0]);
                }
                Ok(None) => {}
                Err(e) => panic!("call {call}: {e}"),
            }
        }
        out
    }

    /// A camera that stops delivering leaves each `produce` within
    /// `FRAME_POLL` (#783): the driver was waited for with no timeout, so
    /// `stop()` and `abort()`, seen only between calls, waited for good.
    #[test]
    fn a_camera_that_stops_delivering_is_waited_for_within_the_bound() {
        // A camera that delivers two frames and stops.
        let mut driver = DriverModel::new(4, &[true, true]);
        let mut state = MmapState::Idle;
        assert_eq!(frames_out(&mut driver, &mut state, 6), [0, 1]);
        assert!(
            driver
                .waits
                .iter()
                .all(|within| within.is_some_and(|within| within <= FRAME_POLL)),
            "{:?}",
            driver.waits
        );
        assert!(
            driver.waits.len() <= 6,
            "one wait a call: {:?}",
            driver.waits
        );

        // One that never starts.
        let mut driver = DriverModel::new(4, &[]);
        let mut state = MmapState::Idle;
        assert!(frames_out(&mut driver, &mut state, 4).is_empty());
        assert_eq!(driver.waits, [Some(FRAME_POLL); 4]);
    }

    /// A camera slower than the bound to its first frame (UVC often is):
    /// the first `next()` runs out of time with every buffer queued, and
    /// the buffer it would queue again is taken back first, so none is
    /// queued twice (#783). A bare timeout on the crate's poll fails here,
    /// on the second call, with the driver's `EINVAL`. That first frame is
    /// the one lost.
    #[test]
    fn a_slow_first_frame_queues_no_buffer_twice() {
        let mut driver = DriverModel::new(4, &[false, true, true, true, true]);
        let mut state = MmapState::Idle;
        assert_eq!(frames_out(&mut driver, &mut state, 7), [1, 2, 3]);
    }

    /// A camera slower than the bound in every frame (a dark room, a slow
    /// frame rate) loses none of them (#783): `next()` is called only once a
    /// frame is ready, so the waits that run out leave no buffer queued
    /// twice. A bare timeout on the crate's poll fails here at the second
    /// wait that runs out.
    #[test]
    fn a_camera_slower_than_the_bound_loses_no_frame() {
        let mut camera = Vec::new();
        for _ in 0..4 {
            camera.extend([true, false, false]);
        }
        let mut driver = DriverModel::new(4, &camera);
        let mut state = MmapState::Idle;
        assert_eq!(frames_out(&mut driver, &mut state, 14), [0, 1, 2, 3]);
    }

    /// A driver in error is an error, not a wait (#783): its poll is ready
    /// at once, and the dequeue reports what is wrong, as a device that is
    /// unplugged does.
    #[test]
    fn a_driver_in_error_is_an_error_not_a_wait() {
        let mut driver = DriverModel::new(4, &[true]);
        let mut state = MmapState::Idle;
        assert_eq!(frames_out(&mut driver, &mut state, 1), [0]);
        driver.error = true;
        let Err(error) = next_frame(&mut driver, &mut state) else {
            panic!("a driver in error handed out a frame, or none");
        };
        assert_eq!(error.raw_os_error(), Some(libc::EIO));
    }

    /// The dma-buf path's dequeue waits for the driver no longer than it is
    /// told (#783). It polled with no timeout, so a camera that stopped
    /// delivering held `produce`, and `stop()` with it, for good. An
    /// eventfd stands in for the device: one nothing writes to never has a
    /// buffer ready.
    #[test]
    fn the_dmabuf_dequeue_waits_no_longer_than_the_bound() {
        use std::os::fd::AsFd;
        let fd = rustix::event::eventfd(0, rustix::event::EventfdFlags::CLOEXEC).expect("eventfd");
        let (done, waited) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let begin = std::time::Instant::now();
            let got = dequeue(fd.as_fd(), FRAME_POLL).map(|frame| frame.is_some());
            let _ = done.send((got.map_err(|e| e.to_string()), begin.elapsed()));
        });
        let (got, took) = waited
            .recv_timeout(Duration::from_secs(5))
            .expect("the dequeue was still waiting for the driver after 5 s");
        assert_eq!(got, Ok(false), "no buffer: nothing dequeued");
        assert!(took >= FRAME_POLL / 2, "it did wait: {took:?}");
    }

    /// A device the dma-buf path's poll finds ready but cannot dequeue
    /// from is an error, not a wait (#783): the eventfd is readable, and
    /// `VIDIOC_DQBUF` on it fails, as on a device in error.
    #[test]
    fn a_dmabuf_dequeue_reports_a_device_in_error() {
        use std::os::fd::AsFd;
        let fd = rustix::event::eventfd(1, rustix::event::EventfdFlags::CLOEXEC).expect("eventfd");
        let Err(error) = dequeue(fd.as_fd(), FRAME_POLL) else {
            panic!("DQBUF on an eventfd succeeded, or waited");
        };
        assert_eq!(error.raw_os_error(), Some(libc::ENOTTY));
    }

    /// A single buffer is raised to two (#783): the source keeps one while
    /// it waits for the driver to fill another, and with one it would wait
    /// for a frame the driver has no buffer for.
    #[test]
    fn one_buffer_is_raised_to_two() {
        let asked = |count| {
            buffer_count(&V4l2Config {
                buffer_count: count,
                ..V4l2Config::default()
            })
        };
        assert_eq!(asked(1), 2);
        assert_eq!(asked(0), 2);
        assert_eq!(asked(4), 4);
    }

    /// The caps are the format the device was opened at (#725). A camera
    /// opened at MJPG that also lists YUYV declared YUYV, at every size it
    /// lists, and the link negotiated YUYV for JPEG bytes.
    #[test]
    fn the_caps_are_the_mjpg_it_opened_not_a_listed_raw_format() {
        let mut src = dmabuf_src(b"MJPG", 640, 480, 0, 600_000);
        src.supported_formats = vec![
            V4l2SupportedFormat {
                fourcc: *b"YUYV",
                resolutions: vec![(640, 480), (1280, 720)],
            },
            V4l2SupportedFormat {
                fourcc: *b"MJPG",
                resolutions: vec![(640, 480), (1280, 720)],
            },
        ];
        let mjpg = FormatCaps::Video(VideoCodec::Mjpeg);
        assert_eq!(
            src.output_media_caps(),
            ElementMediaCaps::new([
                FormatMemoryCap::new(mjpg.clone(), MemoryCaps::dmabuf_only()),
                FormatMemoryCap::new(mjpg.clone(), MemoryCaps::cpu_only()),
            ])
        );
        // Not exported: the CPU copy alone.
        src.dmabuf_export = false;
        assert_eq!(
            src.output_media_caps(),
            ElementMediaCaps::new([FormatMemoryCap::new(mjpg, MemoryCaps::cpu_only())])
        );
    }

    /// #850: a compressed frame says its codec, the size of its pictures and
    /// the rate, as the caps do, and no raw geometry; one of a fourcc nobody
    /// names says nothing.
    #[test]
    fn a_compressed_frame_says_its_codec_and_size() {
        let mut src = dmabuf_src(b"MJPG", 640, 480, 0, 600_000);
        src.framerate = Some((25, 1));
        let mut metadata = Metadata::new();
        src.stamp_geometry(&mut metadata, false);
        assert_eq!(
            metadata.format,
            Some(crate::format::MediaFormat::Video(VideoCodec::Mjpeg))
        );
        assert_eq!(metadata.coded_video_dims(), Some((640, 480)));
        assert_eq!(
            metadata.coded.unwrap().framerate,
            crate::format::Framerate::new(25, 1)
        );
        assert_eq!(metadata.video_dims(), None);

        let mut metadata = Metadata::new();
        dmabuf_src(b"RGBP", 640, 480, 0, 600_000).stamp_geometry(&mut metadata, false);
        assert_eq!(metadata.format, None, "RGB565 has no format here (#847)");
    }

    /// A raw format is declared at the size it was opened at, and no other
    /// format or size the device lists is (#725).
    #[test]
    fn the_caps_are_the_raw_format_and_size_it_opened() {
        let listed = vec![
            V4l2SupportedFormat {
                fourcc: *b"YUYV",
                resolutions: vec![(640, 480), (1280, 720)],
            },
            V4l2SupportedFormat {
                fourcc: *b"NV12",
                resolutions: vec![(1920, 1080)],
            },
        ];
        let mut src = dmabuf_src(b"YUYV", 640, 480, 1280, 640 * 480 * 2);
        src.supported_formats = listed.clone();
        let yuyv: FormatCaps = VideoFormatCaps {
            width: CapsValue::Fixed(640),
            height: CapsValue::Fixed(480),
            pixel_format: CapsValue::Fixed(PixelFormat::Yuyv),
            ..VideoFormatCaps::any()
        }
        .into();
        assert_eq!(
            src.output_media_caps(),
            ElementMediaCaps::new([
                FormatMemoryCap::new(yuyv.clone(), MemoryCaps::dmabuf_only()),
                FormatMemoryCap::new(yuyv, MemoryCaps::cpu_only()),
            ])
        );

        // A fourcc the source cannot name claims no format, rather than one
        // the device lists.
        let mut src = dmabuf_src(b"Y16 ", 640, 480, 0, 640 * 480 * 2);
        src.supported_formats = listed;
        src.dmabuf_export = false;
        assert_eq!(src.output_media_caps(), ElementMediaCaps::any_cpu());
    }

    /// The compressed V4L2 formats a [`VideoCodec`] names are declared as
    /// that codec, and a raw one never is (#725).
    #[test]
    fn a_compressed_format_is_its_codec() {
        for (fourcc, codec) in [
            (b"MJPG", VideoCodec::Mjpeg),
            (b"JPEG", VideoCodec::Mjpeg),
            (b"H264", VideoCodec::H264),
            (b"HEVC", VideoCodec::H265),
            (b"VP80", VideoCodec::Vp8),
            (b"VP90", VideoCodec::Vp9),
        ] {
            assert_eq!(
                opened_format(fourcc, 640, 480),
                FormatCaps::Video(codec),
                "{}",
                String::from_utf8_lossy(fourcc)
            );
        }
        assert!(matches!(
            opened_format(b"NV12", 640, 480),
            FormatCaps::VideoRaw(_)
        ));
        assert_eq!(opened_format(b"AVC1", 640, 480), FormatCaps::Any);
    }

    /// An exported buffer is mapped at the length the driver gave it
    /// ([`map_buffer`]), a buffer given no length is an error, and the
    /// source's preferred buffer size is that length, whatever the format
    /// (#727). With no `sizeimage` from the driver an MJPG source took
    /// width × height for all of it: a larger frame left the dma-buf path
    /// cut short, as if whole, and ended the run on the CPU path. The open's
    /// query and export, and the slot size the CPU path sets from
    /// `buffer_len`, need a device and are not reached here.
    #[test]
    fn a_buffer_is_mapped_at_the_length_the_driver_gave_it() {
        use v4l::buffer::Flags;
        // 640x480 MJPG in 921600-byte buffers: three times width × height.
        let mut src = dmabuf_src(b"MJPG", 640, 480, 0, 921_600);
        assert_eq!(src.dmabuf_segments[0].size(), 921_600);
        assert_eq!(src.preferred_buffer_size(), Some(921_600));
        let frame = src
            .dmabuf_frame(0, &dequeued(400_000, Flags::empty(), 0, 0))
            .expect("a whole frame");
        assert_eq!(frame.len(), 400_000);

        // A buffer the driver gave no length is an error, not a mapping of
        // a guess.
        let Err(err) = map_buffer(exported(4096), &queried(3, 0)) else {
            panic!("a buffer with no length was mapped");
        };
        assert!(err.to_string().contains("buffer 3 no length"), "{err}");
    }

    /// The arena is sized from the driver's buffer length (#727), which
    /// holds its `sizeimage`, not from a per-fourcc estimate: a 640x480
    /// MJPG frame can exceed width*height (observed: 614989 bytes vs a
    /// 307200 estimate), which used to panic the source on the first
    /// captured frame.
    #[test]
    #[ignore = "needs a V4L2 capture device"]
    fn preferred_buffer_size_is_the_driver_buffer_length() {
        let devices = enumerate_devices().expect("enumerate");
        let dev = devices.first().expect("no V4L2 capture device present");
        let src = V4l2Src::new(dev.path.to_str().unwrap()).expect("open");
        assert_eq!(src.preferred_buffer_size(), Some(src.buffer_len));
        let sizeimage = src
            .device
            .as_ref()
            .expect("open")
            .format()
            .expect("format")
            .size;
        assert!(
            src.buffer_len >= sizeimage as usize,
            "{} bytes, sizeimage {sizeimage}",
            src.buffer_len
        );
        assert!(src.buffer_len >= (src.width * src.height) as usize);
    }

    /// On a camera, a dma-buf MJPG frame is the JPEG the driver filled, not
    /// its whole buffer (#663), and the buffers keep going round as each
    /// frame is let go: what the device-free tests above cannot reach, the
    /// dequeue itself.
    #[test]
    #[ignore = "needs a V4L2 capture device"]
    fn a_dmabuf_mjpg_frame_is_the_jpeg_on_a_camera() {
        let devices = enumerate_devices().expect("enumerate");
        let dev = devices.first().expect("no V4L2 capture device present");
        let config = V4l2Config {
            fourcc: Some("MJPG".to_string()),
            dmabuf_export: true,
            ..V4l2Config::default()
        };
        let buffers = config.buffer_count as usize;
        let mut src = V4l2Src::with_config(dev.path.to_str().unwrap(), config).expect("open");
        assert_eq!(&src.fourcc, b"MJPG", "the camera has no MJPG");
        src.set_negotiated_memory(MemoryType::DmaBuf);
        let size = src.buffer_len;

        let mut frames = 0;
        for _ in 0..200 {
            if let ProduceResult::OwnBuffer(frame) = src.produce_dmabuf().expect("produce") {
                let jpeg = frame.as_bytes();
                assert!(jpeg.len() < size, "{} of {size} bytes", jpeg.len());
                assert_eq!(jpeg[..2], [0xFF, 0xD8], "starts at the JPEG's SOI");
                frames += 1;
                if frames == 3 * buffers {
                    break;
                }
            }
        }
        assert_eq!(frames, 3 * buffers, "the buffers went round");
    }

    /// Hardware-gated: set PARALLAX_V4L2_TEST_DEVICE=/dev/videoN to run
    /// against a real capture device.
    #[test]
    fn test_framerate_configuration_on_real_device() {
        let Ok(device) = std::env::var("PARALLAX_V4L2_TEST_DEVICE") else {
            println!("PARALLAX_V4L2_TEST_DEVICE not set, skipping");
            return;
        };

        let config = V4l2Config {
            framerate: Some((10, 1)),
            ..V4l2Config::default()
        };
        let src = V4l2Src::with_config(&device, config).expect("open device");
        let (num, den) = src
            .framerate()
            .expect("driver must report streaming parameters");
        assert!(num > 0 && den > 0, "sane fps fraction");
        println!("requested 10/1 fps, driver applied {num}/{den}");
        drop(src); // release the device before reopening

        // Default config: rate untouched, but still readable.
        let src = V4l2Src::new(&device).expect("open device (default)");
        println!("driver default rate: {:?}", src.framerate());
    }
}
