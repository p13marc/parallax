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

use std::os::fd::{FromRawFd, OwnedFd};
use std::path::PathBuf;

use std::sync::atomic::{AtomicI64, Ordering};

use v4l::buffer::Type;
use v4l::io::mmap::Stream as MmapStream;
use v4l::io::traits::CaptureStream;
use v4l::prelude::*;
use v4l::video::Capture;

use crate::buffer::{Buffer, MemoryHandle};
use crate::clock::ClockTime;
use crate::element::{ExecutionHints, ProduceContext, ProduceResult, Source};
use crate::error::Result;
use crate::format::{
    CapsValue, ElementMediaCaps, FormatMemoryCap, MemoryCaps, PixelFormat, VideoFormatCaps,
};
use crate::memory::{DmaBufSegment, DmaBufSlot, MemoryType, OutputArena, OutputBudget, defaults};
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
    /// Number of buffers.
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
    /// All supported formats from the device (cached for caps negotiation).
    supported_formats: Vec<V4l2SupportedFormat>,
    /// Actual frame rate as fps numerator/denominator (None if the driver
    /// doesn't report streaming parameters).
    framerate: Option<(u32, u32)>,
    /// Frame duration derived from the actual rate (buffer duration hint).
    frame_duration: ClockTime,
    /// Driver-reported maximum buffer size (`sizeimage` from VIDIOC_S_FMT).
    /// The authoritative frame-size bound — per-fourcc estimates are only a
    /// fallback (compressed MJPG frames routinely exceed width*height).
    driver_buffer_size: Option<usize>,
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
    /// Frames dropped due to backpressure.
    frames_dropped: u64,
    /// First V4L2 timestamp in microseconds (for relative PTS calculation).
    /// i64::MIN indicates "not yet set".
    first_timestamp_usec: AtomicI64,
    /// Frames dropped because the driver did not finish them (#580).
    frames_dropped_incomplete: u64,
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

        // Query supported formats for caps negotiation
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
        // `size` is the driver's sizeimage — the guaranteed upper bound for a
        // dequeued frame. Some drivers report 0; treat that as unknown.
        let driver_buffer_size = (format.size > 0).then_some(format.size as usize);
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
        let stream = MmapStream::with_buffers(&dev, Type::VideoCapture, config.buffer_count)
            .map_err(DeviceError::V4l2)?;

        // SAFETY: We store both `dev` and `stream` in the struct, ensuring
        // the device outlives the stream. The stream is dropped first in our
        // Drop implementation, then the device.
        let stream: MmapStream<'static> = unsafe { std::mem::transmute(stream) };

        // Export buffers as DMA-BUF fds if requested
        let (exported_fds, exported_sizes) = if config.dmabuf_export {
            Self::export_buffers(
                &dev,
                config.buffer_count,
                width,
                height,
                &actual_fourcc,
                driver_buffer_size,
            )?
        } else {
            (Vec::new(), Vec::new())
        };

        // Map each exported buffer once (#145). In-flight DmaBufSlots share
        // these Arcs; dropping a slot returns its index, never unmaps.
        let mut dmabuf_segments = Vec::with_capacity(exported_fds.len());
        for (fd, size) in exported_fds.into_iter().zip(exported_sizes) {
            dmabuf_segments.push(std::sync::Arc::new(DmaBufSegment::from_fd(fd, size)?));
        }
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
            driver_buffer_size,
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
            frames_dropped: 0,
            first_timestamp_usec: AtomicI64::new(i64::MIN),
            frames_dropped_incomplete: 0,
        })
    }

    /// Export V4L2 buffers as DMA-BUF file descriptors using VIDIOC_EXPBUF.
    fn export_buffers(
        dev: &Device,
        buffer_count: u32,
        width: u32,
        height: u32,
        fourcc: &[u8; 4],
        driver_buffer_size: Option<usize>,
    ) -> Result<(Vec<OwnedFd>, Vec<usize>)> {
        let device_fd = dev.handle().fd();

        // Frame size: the driver's sizeimage is authoritative (#145 — the
        // old per-fourcc estimate under-sized MJPG and over-sized nothing
        // reliably); the estimate is only the fallback for drivers that
        // report 0.
        let fourcc_str = std::str::from_utf8(fourcc).unwrap_or("????");
        let estimate = match fourcc_str {
            "MJPG" | "JPEG" => (width * height) as usize, // Estimate for compressed
            "YUYV" | "UYVY" => (width * height * 2) as usize,
            "NV12" | "NV21" => (width * height * 3 / 2) as usize,
            "I420" | "YU12" => (width * height * 3 / 2) as usize,
            "RGB3" | "BGR3" => (width * height * 3) as usize,
            "RGBP" | "RGB4" | "BA24" => (width * height * 4) as usize,
            "GREY" | "Y800" => (width * height) as usize,
            _ => (width * height * 4) as usize, // Worst case
        };
        let frame_size = driver_buffer_size.unwrap_or(estimate);

        let mut fds = Vec::with_capacity(buffer_count as usize);
        let mut sizes = Vec::with_capacity(buffer_count as usize);

        for i in 0..buffer_count {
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
            fds.push(owned_fd);
            sizes.push(frame_size);
        }

        Ok((fds, sizes))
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

    /// Get all supported formats from this device.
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
    /// infer it from the buffer size. Compressed captures (MJPG) get nothing:
    /// their bytes are not raw video, and claiming a `VideoRaw` format for them
    /// would be a lie that a decoder then has to undo.
    ///
    /// `strided` is for a frame that leaves where the driver wrote it (the
    /// dma-buf path): its rows are as far apart as the driver put them, and
    /// the layout says so. A frame copied into the arena was repacked on
    /// the way ([`FrameShape::copy`]) and is packed.
    fn stamp_geometry(&self, metadata: &mut Metadata, strided: bool) {
        let Some(pixel_format) = crate::converters::PixelFormat::from_fourcc(&self.fourcc) else {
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

    /// Get the number of frames dropped due to backpressure.
    pub fn frames_dropped(&self) -> u64 {
        self.frames_dropped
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
    /// it.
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

        let (index, meta) = dequeue(stream).map_err(DeviceError::V4l2)?;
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
    /// and those must be addressable for every row's stride. A dropped
    /// frame's slot goes when this returns, and its last drop sends `index`
    /// back to be queued to the driver again on the next `produce`.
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
            Filled::Unfinished { len, flagged } => {
                self.count_unfinished(len, flagged);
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

    /// Count a frame the driver did not finish (#580), and say so on the
    /// first, the second, the fourth and so on.
    fn count_unfinished(&mut self, len: usize, flagged: bool) {
        self.frames_dropped_incomplete += 1;
        if self.frames_dropped_incomplete.is_power_of_two() {
            tracing::warn!(
                "v4l2src: dropping a frame the driver did not finish ({} bytes{}; {} so far)",
                len,
                if flagged { ", flagged as an error" } else { "" },
                self.frames_dropped_incomplete
            );
        }
    }
}

/// Take a filled buffer back from the driver (`VIDIOC_DQBUF`), with what
/// the driver said of it: the bytes it filled, its flags, when the frame
/// was captured and its number.
///
/// `CaptureStream::dequeue` makes the same call but keeps all that to
/// itself: only `next()` hands it out, and `next()` first queues the
/// previous buffer again, which on the dma-buf path may still be
/// downstream. Waits for a buffer as the crate does, with no timeout.
fn dequeue(stream: &MmapStream<'_>) -> std::io::Result<(u32, v4l::buffer::Metadata)> {
    use v4l::v4l_sys::v4l2_buffer;

    let handle = stream.handle();
    // The fd is non-blocking: wait until the driver has a buffer to give.
    handle.poll(libc::POLLIN, -1)?;
    let mut buf = v4l2_buffer {
        type_: Type::VideoCapture as u32,
        memory: v4l::Memory::Mmap as u32,
        // SAFETY: a plain C struct, for which all zeroes is a valid value
        // (the crate's own dequeue starts from the same).
        ..unsafe { std::mem::zeroed() }
    };
    // SAFETY: VIDIOC_DQBUF takes a `v4l2_buffer`, which `buf` is, and it
    // outlives the call; the fd is the device's, open while the stream is.
    unsafe {
        v4l::v4l2::ioctl(
            handle.fd(),
            v4l::v4l2::vidioc::VIDIOC_DQBUF,
            (&mut buf as *mut v4l2_buffer).cast(),
        )?;
    }
    Ok((
        buf.index,
        v4l::buffer::Metadata {
            bytesused: buf.bytesused,
            flags: buf.flags.into(),
            field: buf.field,
            timestamp: buf.timestamp.into(),
            sequence: buf.sequence,
        },
    ))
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
            // Drop this frame due to backpressure
            self.frames_dropped += 1;
            flow_state.record_drop();

            if self.frames_dropped == 1 || self.frames_dropped.is_multiple_of(30) {
                tracing::warn!(
                    "V4L2: dropping frame due to backpressure (total dropped: {})",
                    self.frames_dropped
                );
            }

            // We need to dequeue and discard a frame to keep the driver
            // happy. In dmabuf mode the explicit-QBUF bookkeeping owns the
            // queue — leave the frame with the driver instead (capture
            // simply stalls until a buffer frees up).
            if !self.dmabuf_flow_active()
                && let Some(stream) = self.stream.as_mut()
            {
                let _ = stream.next(); // Discard frame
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

        // The slot size follows the driver's negotiated sizeimage, and the
        // arena is built lazily on the first frame.
        let slot_size = self
            .preferred_buffer_size()
            .unwrap_or(self.width as usize * self.height as usize * 4);
        self.output.set_min_slot_size(slot_size);
        // Read before the stream is borrowed: the frame borrows it.
        let shape = self.frame_shape();

        let stream = self
            .stream
            .as_mut()
            .ok_or_else(|| DeviceError::NotFound("device closed".to_string()))?;

        // Capture a frame. The mapping is the driver's whole buffer, and
        // what the driver said of it decides how much of it is the frame.
        let (mapping, meta) = stream.next().map_err(DeviceError::V4l2)?;
        let sequence = meta.sequence;
        // Every frame dequeued is timed, whether or not it finds a slot:
        // the first one sets the origin the rest are measured from.
        let pts = Self::calculate_pts(&self.first_timestamp_usec, &meta.timestamp);

        // A frame the driver flags as bad, or one too short for its picture,
        // is dropped (#580, before review): the next is a whole one.
        let buffer = match shape.filled(mapping.len(), meta) {
            Filled::Frame(len) => &mapping[..len],
            Filled::Unfinished { len, flagged } => {
                self.count_unfinished(len, flagged);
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
            // the driver's own sizeimage errors instead of panicking on the
            // copy — the manual check this replaces did the same job by hand.
            let Some(mut slot) = self.output.try_acquire(len, "v4l2src")? else {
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

    fn preferred_buffer_size(&self) -> Option<usize> {
        // The driver's sizeimage (VIDIOC_S_FMT) is the authoritative bound —
        // estimates below undershoot for compressed formats (a 640x480 MJPG
        // frame can exceed width*height) and even for YUYV once the driver
        // adds stride padding.
        if let Some(size) = self.driver_buffer_size {
            return Some(size);
        }
        // Fallback estimate based on format (driver reported sizeimage = 0)
        let fourcc_str = std::str::from_utf8(&self.fourcc).unwrap_or("????");
        let size = match fourcc_str {
            "MJPG" | "JPEG" => {
                // MJPEG is compressed, estimate max size
                (self.width * self.height) as usize
            }
            "YUYV" | "UYVY" => {
                // YUV 4:2:2 = 2 bytes per pixel
                (self.width * self.height * 2) as usize
            }
            "NV12" | "NV21" => {
                // YUV 4:2:0 = 1.5 bytes per pixel
                (self.width * self.height * 3 / 2) as usize
            }
            "RGB3" | "BGR3" => {
                // RGB24 = 3 bytes per pixel
                (self.width * self.height * 3) as usize
            }
            _ => {
                // Unknown, assume worst case
                (self.width * self.height * 4) as usize
            }
        };
        Some(size)
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::io_bound()
    }

    fn output_media_caps(&self) -> ElementMediaCaps {
        // Build caps from all supported formats on the device
        // This demonstrates the enhanced caps negotiation where an element
        // can declare multiple format+memory combinations.

        let mut caps = Vec::new();

        for supported in &self.supported_formats {
            let fourcc_str = std::str::from_utf8(&supported.fourcc).unwrap_or("????");

            // Convert V4L2 fourcc to our PixelFormat
            let pixel_format = match fourcc_str {
                "YUYV" => Some(PixelFormat::Yuyv),
                "UYVY" => Some(PixelFormat::Uyvy),
                "NV12" => Some(PixelFormat::Nv12),
                "I420" | "YU12" => Some(PixelFormat::I420),
                "RGB3" => Some(PixelFormat::Rgb24),
                "BGR3" => Some(PixelFormat::Bgr24),
                "RGBP" | "RGB4" => Some(PixelFormat::Rgba),
                "BA24" => Some(PixelFormat::Bgra),
                "GREY" | "Y800" => Some(PixelFormat::Gray8),
                // Skip compressed formats like MJPEG
                _ => None,
            };

            if let Some(pixel_format) = pixel_format {
                // Build resolution constraint from supported resolutions
                let (widths, heights): (Vec<u32>, Vec<u32>) =
                    supported.resolutions.iter().cloned().unzip();

                let width_caps = if widths.len() == 1 {
                    CapsValue::Fixed(widths[0])
                } else {
                    CapsValue::List(widths)
                };

                let height_caps = if heights.len() == 1 {
                    CapsValue::Fixed(heights[0])
                } else {
                    CapsValue::List(heights)
                };

                let format_caps = VideoFormatCaps {
                    width: width_caps,
                    height: height_caps,
                    pixel_format: CapsValue::Fixed(pixel_format),
                    ..VideoFormatCaps::any()
                };

                if self.dmabuf_export {
                    // DMA-BUF preferred when export is enabled
                    caps.push(FormatMemoryCap::new(
                        format_caps.clone().into(),
                        MemoryCaps::dmabuf_only(),
                    ));
                }

                // CPU memory always available (fallback or primary)
                caps.push(FormatMemoryCap::new(
                    format_caps.into(),
                    MemoryCaps::cpu_only(),
                ));
            }
        }

        if caps.is_empty() {
            // Fallback: use current format only
            let fourcc_str = std::str::from_utf8(&self.fourcc).unwrap_or("????");
            let pixel_format = match fourcc_str {
                "YUYV" => Some(PixelFormat::Yuyv),
                "UYVY" => Some(PixelFormat::Uyvy),
                "NV12" => Some(PixelFormat::Nv12),
                "I420" | "YU12" => Some(PixelFormat::I420),
                "RGB3" => Some(PixelFormat::Rgb24),
                "BGR3" => Some(PixelFormat::Bgr24),
                "RGBP" | "RGB4" => Some(PixelFormat::Rgba),
                "BA24" => Some(PixelFormat::Bgra),
                "GREY" | "Y800" => Some(PixelFormat::Gray8),
                _ => None,
            };

            if let Some(pixel_format) = pixel_format {
                let format_caps = VideoFormatCaps {
                    width: CapsValue::Fixed(self.width),
                    height: CapsValue::Fixed(self.height),
                    pixel_format: CapsValue::Fixed(pixel_format),
                    ..VideoFormatCaps::any()
                };

                if self.dmabuf_export {
                    caps.push(FormatMemoryCap::new(
                        format_caps.clone().into(),
                        MemoryCaps::dmabuf_only(),
                    ));
                }

                caps.push(FormatMemoryCap::new(
                    format_caps.into(),
                    MemoryCaps::cpu_only(),
                ));
            }
        }

        if caps.is_empty() {
            // Still empty (e.g., MJPEG only) - return any CPU
            ElementMediaCaps::any_cpu()
        } else {
            ElementMediaCaps::new(caps)
        }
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
}

impl FrameShape {
    /// What a dequeued buffer of `mapping` bytes holds: the one rule both
    /// paths keep or drop a frame by, the copy and the dma-buf (#663).
    ///
    /// The frame is the buffer's first `bytesused` bytes (#580: an MJPG
    /// frame of 50 kB left as the whole `sizeimage`, the rest stale bytes).
    /// Zero, which some drivers report, means the driver did not say, and
    /// the whole buffer is the frame. One the driver flagged as an error,
    /// or too short for its picture ([`complete`](Self::complete)), is
    /// unfinished.
    fn filled(&self, mapping: usize, meta: &v4l::buffer::Metadata) -> Filled {
        let len = match meta.bytesused as usize {
            0 => mapping,
            used => used.min(mapping),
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
    /// mapping is the whole `sizeimage`; an MJPG frame is a fraction of it,
    /// and the rest is what an earlier frame left there.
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
        assert_eq!(filled(700_000), Filled::Frame(600_000), "clamped");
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

    /// A source with no device behind it, over two memfd stand-ins for the
    /// buffers a driver exports: the dma-buf path from the dequeue on,
    /// without a camera (#663).
    fn dmabuf_src(
        fourcc: &[u8; 4],
        width: u32,
        height: u32,
        stride: u32,
        mapping: usize,
    ) -> V4l2Src {
        let dmabuf_segments = (0..2)
            .map(|_| {
                let fd = rustix::fs::memfd_create("v4l2src-test", rustix::fs::MemfdFlags::CLOEXEC)
                    .expect("memfd");
                rustix::fs::ftruncate(&fd, mapping as u64).expect("size the memfd");
                std::sync::Arc::new(DmaBufSegment::from_fd(fd, mapping).expect("map it"))
            })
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
            driver_buffer_size: Some(mapping),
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
            frames_dropped: 0,
            first_timestamp_usec: AtomicI64::new(i64::MIN),
            frames_dropped_incomplete: 0,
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

        // Filled short of its picture.
        let short = src.dmabuf_frame(1, &dequeued(400_000, Flags::empty(), 0, 0));
        assert!(short.is_none(), "a short frame is dropped");
        assert_eq!(src.dmabuf_release_rx.try_recv(), Ok(1), "and queued again");
        // Full, but flagged as an error.
        let flagged = src.dmabuf_frame(0, &dequeued(full as u32, Flags::ERROR, 33_333, 1));
        assert!(flagged.is_none(), "a flagged frame is dropped");
        assert_eq!(src.dmabuf_release_rx.try_recv(), Ok(0), "and queued again");
        assert_eq!(src.frames_dropped_incomplete, 2);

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

    /// The arena must be sized from the driver's sizeimage, not the
    /// per-fourcc estimate — a 640x480 MJPG frame can exceed width*height
    /// (observed: 614989 bytes vs a 307200 estimate), which used to panic
    /// the source on the first captured frame.
    #[test]
    #[ignore = "needs a V4L2 capture device"]
    fn preferred_buffer_size_uses_driver_sizeimage() {
        let devices = enumerate_devices().expect("enumerate");
        let dev = devices.first().expect("no V4L2 capture device present");
        let src = V4l2Src::new(dev.path.to_str().unwrap()).expect("open");
        let driver = src
            .driver_buffer_size
            .expect("driver reported no sizeimage");
        assert_eq!(src.preferred_buffer_size(), Some(driver));
        // sizeimage is a byte bound for the negotiated frame; it can never be
        // smaller than the old MJPG estimate that caused the overflow.
        assert!(driver >= (src.width * src.height) as usize);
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
        let size = src
            .driver_buffer_size
            .expect("driver reported no sizeimage");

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

    #[test]
    fn test_is_available() {
        let available = is_available();
        println!("V4L2 available: {}", available);
    }

    #[test]
    fn test_enumerate_devices() {
        match enumerate_devices() {
            Ok(devices) => {
                println!("Found {} V4L2 devices:", devices.len());
                for dev in &devices {
                    println!(
                        "  {} - {} (driver: {}, bus: {})",
                        dev.path.display(),
                        dev.name,
                        dev.driver,
                        dev.bus_info
                    );
                }
            }
            Err(e) => {
                println!("Failed to enumerate: {}", e);
            }
        }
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
