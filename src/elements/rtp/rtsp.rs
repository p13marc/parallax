//! RTSP client source element.
//!
//! This module provides an RTSP source that connects to cameras and streaming
//! servers, receiving RTP streams and demuxing them into video/audio frames.
//!
//! # Example: as a pipeline source
//!
//! [`RtspSession`] implements [`AsyncSource`](crate::element::AsyncSource), so
//! it is an ordinary graph node. Note it is `add_async_source`, not
//! `add_source` — RTSP is inherently async and cannot satisfy the sync
//! [`Source`](crate::element::Source) trait.
//!
//! ```rust,ignore
//! use parallax::elements::{RtspSrc, RtspTransport};
//!
//! let session = RtspSrc::new("rtsp://192.168.1.100/stream1")
//!     .with_transport(RtspTransport::TcpInterleaved)
//!     .with_credentials("admin", "password")
//!     .connect()
//!     .await?;
//!
//! let mut pipeline = Pipeline::new();
//! let src = pipeline.add_async_source("rtsp", session);
//! let sink = pipeline.add_async_sink("out", my_sink);
//! pipeline.link(src, sink)?;
//! pipeline.run().await?;
//! ```
//!
//! With the default [`RtspFrameFormat::AnnexB`], the buffers this produces feed
//! an `H264Decoder` directly — SPS/PPS ride in-band on every keyframe. Use
//! [`RtspFrameFormat::LengthPrefixed`] when muxing to MP4 instead. See
//! `examples/58_rtsp_display.rs`.
//!
//! # Geometry is not always known at connect time
//!
//! Plenty of cameras ship an SDP with no `a=framesize` and no usable
//! `sprop-parameter-sets`, so [`StreamInfo::dimensions`] is `None` when
//! `connect()` returns. The stream still announces its geometry — in the first
//! in-band SPS — and parallax adopts it as soon as it arrives, typically within
//! one keyframe.
//!
//! So a consumer that needs the frame size must be able to *wait* for it rather
//! than read once and treat `None` as permanent. Because adding the session to a
//! pipeline moves it, take an [`RtspStreamInfoHandle`] first:
//!
//! ```rust,ignore
//! let session = RtspSrc::new(url).connect().await?;
//! let info = session.stream_info_handle();   // BEFORE the move
//! pipeline.add_async_source("rtsp", session);
//!
//! let (width, height) = info.wait_for_dimensions(0).await
//!     .ok_or("session ended before the first parameter set")?;
//! ```
//!
//! # Example: owning the pump yourself
//!
//! The manual path remains available for callers who want to drive the session
//! by hand rather than hand it to an executor — see
//! `examples/57_rtsp_capture.rs`.
//!
//! ```rust,ignore
//! let mut session = RtspSrc::new("rtsp://192.168.1.100/stream1").connect().await?;
//!
//! while let Some(frame) = session.next_frame().await? {
//!     match frame {
//!         RtspFrame::Video(buf) => { /* H.264/H.265 access unit */ },
//!         RtspFrame::Audio(buf) => { /* AAC/Opus frame */ },
//!     }
//! }
//! ```

// Held for retina, not used: see the `pretty-hex` pin in Cargo.toml.
use pretty_hex as _;

use crate::buffer::{Buffer, MemoryHandle};
use crate::clock::ClockTime;
use crate::element::ProduceResult;
use crate::error::{Error, Result};
use crate::format::{AudioCodec, MediaFormat, VideoCodec};
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::{BufferFlags, Metadata};

use futures::StreamExt;
use retina::client::{Demuxed, Session, SessionOptions, SetupOptions};
use retina::codec::{AudioFrame, CodecItem, VideoFrame};
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::watch;
use url::Url;

// ============================================================================
// Configuration Types
// ============================================================================

/// RTSP transport mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RtspTransport {
    /// TCP interleaved (RTP over RTSP connection).
    /// Most reliable, works through firewalls/NAT.
    #[default]
    TcpInterleaved,
    /// UDP transport.
    /// Lower latency but may have firewall issues.
    Udp,
}

impl From<RtspTransport> for retina::client::Transport {
    fn from(t: RtspTransport) -> Self {
        match t {
            RtspTransport::TcpInterleaved => {
                retina::client::Transport::Tcp(retina::client::TcpTransportOptions::default())
            }
            RtspTransport::Udp => {
                retina::client::Transport::Udp(retina::client::UdpTransportOptions::default())
            }
        }
    }
}

/// Output framing for depacketized frames.
///
/// Controls how retina frames H.26x NAL units (and AAC audio) in the buffers
/// returned by [`RtspSession::next_frame`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RtspFrameFormat {
    /// Self-describing output: Annex-B start codes with SPS/PPS prepended to
    /// every keyframe, ADTS-wrapped AAC. This is what parallax's `H264Decoder`,
    /// typefind, and raw-bytestream file dumps expect.
    #[default]
    AnnexB,
    /// ISO-BMFF style: 4-byte length-prefixed NALs with parameter sets only in
    /// [`StreamInfo::codec_data`], raw AAC. For feeding an MP4 muxer directly.
    LengthPrefixed,
}

impl From<RtspFrameFormat> for retina::codec::FrameFormat {
    fn from(f: RtspFrameFormat) -> Self {
        match f {
            RtspFrameFormat::AnnexB => retina::codec::FrameFormat::SIMPLE,
            RtspFrameFormat::LengthPrefixed => retina::codec::FrameFormat::MP4,
        }
    }
}

/// RTSP authentication credentials.
#[derive(Debug, Clone)]
pub struct RtspCredentials {
    /// Username for authentication.
    pub username: String,
    /// Password for authentication.
    pub password: String,
}

impl From<RtspCredentials> for retina::client::Credentials {
    fn from(c: RtspCredentials) -> Self {
        retina::client::Credentials {
            username: c.username,
            password: c.password,
        }
    }
}

/// Stream selection policy.
#[derive(Debug, Clone, Default)]
pub enum StreamSelection {
    /// Select all available streams.
    #[default]
    All,
    /// Select only video streams.
    VideoOnly,
    /// Select only audio streams.
    AudioOnly,
    /// Select specific stream indices.
    Indices(Vec<usize>),
}

/// Reconnection policy for a live RTSP source (#206).
///
/// Without one, a transient TCP reset — a switch reboot, a camera's nightly
/// restart, a Wi-Fi hiccup — is an `Err` from the source, and every `Err` that
/// is not `PoolExhausted` or `Shutdown` ends the whole run (gotcha 13). A
/// 24/7 camera feed cannot die that way, so this is **on by default**; a batch
/// consumer that wants the failure reported turns it off with
/// [`RtspSrc::without_reconnect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtspReconnect {
    /// How many times to retry before giving up. `None` = forever, which is
    /// what a live source wants: the camera will come back.
    pub max_retries: Option<u32>,
    /// The first delay. Doubles per attempt.
    pub initial_backoff: Duration,
    /// The ceiling the doubling stops at.
    pub max_backoff: Duration,
}

impl Default for RtspReconnect {
    fn default() -> Self {
        Self {
            max_retries: None,
            initial_backoff: Duration::from_millis(500),
            max_backoff: Duration::from_secs(30),
        }
    }
}

impl RtspReconnect {
    /// The delay before attempt `attempt` (0-based), with **full jitter** —
    /// see [`full_jitter`](crate::elements::network::backoff::full_jitter),
    /// where the reasoning lives now that `HlsSrc` shares the ladder.
    fn delay(&self, attempt: u32) -> Duration {
        crate::elements::network::backoff::full_jitter(
            self.initial_backoff,
            self.max_backoff,
            attempt,
        )
    }

    /// Whether another attempt is allowed after `attempts` failures.
    fn may_retry(&self, attempts: u32) -> bool {
        self.max_retries.is_none_or(|max| attempts < max)
    }
}

/// Whether to send `TEARDOWN` when the session closes.
///
/// Parallax's own copy of retina's `TeardownPolicy`, so the RTSP client
/// library can be bumped without that being a breaking change here (#322).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RtspTeardown {
    /// Tear down where it is safe and useful: always over UDP and against
    /// servers known to keep sending on a stale connection, otherwise one
    /// attempt on the existing TCP connection.
    #[default]
    Auto,
    /// Always send `TEARDOWN`, retrying until it succeeds or expires.
    Always,
    /// Never send `TEARDOWN`.
    Never,
}

impl From<RtspTeardown> for retina::client::TeardownPolicy {
    fn from(policy: RtspTeardown) -> Self {
        match policy {
            RtspTeardown::Auto => Self::Auto,
            RtspTeardown::Always => Self::Always,
            RtspTeardown::Never => Self::Never,
        }
    }
}

/// Configuration for RtspSrc.
#[derive(Debug, Clone)]
pub struct RtspConfig {
    /// RTSP URL to connect to.
    pub url: String,
    /// Transport mode.
    pub transport: RtspTransport,
    /// Authentication credentials.
    pub credentials: Option<RtspCredentials>,
    /// Stream selection policy.
    pub stream_selection: StreamSelection,
    /// Output framing for video/audio frames.
    pub frame_format: RtspFrameFormat,
    /// User agent string.
    pub user_agent: String,
    /// Whether to send TEARDOWN on close.
    pub teardown: RtspTeardown,
    /// Connection timeout.
    pub connect_timeout: Duration,
    /// Maximum timestamp jump in seconds before resync.
    pub max_timestamp_jump_secs: u32,
    /// Drop video frames until the first keyframe.
    ///
    /// Joining a live stream lands mid-GOP, so the first frames reference a
    /// picture the decoder never saw. Feeding them to a decoder produces either
    /// garbage or an error. Defaults to `true` — every correct consumer wants
    /// it, and every one of them was writing the same skip loop by hand.
    pub skip_until_keyframe: bool,
    /// Reconnect on a dropped stream (#206). `Some` by default — see
    /// [`RtspReconnect`].
    pub reconnect: Option<RtspReconnect>,
    /// What to do with RTCP from an unexpected SSRC (#207).
    pub unknown_rtcp_ssrc: RtspUnknownRtcpSsrc,
}

impl Default for RtspConfig {
    fn default() -> Self {
        Self {
            url: String::new(),
            transport: RtspTransport::default(),
            credentials: None,
            stream_selection: StreamSelection::default(),
            frame_format: RtspFrameFormat::default(),
            user_agent: "Parallax RTSP Client".into(),
            teardown: RtspTeardown::Auto,
            connect_timeout: Duration::from_secs(10),
            max_timestamp_jump_secs: 10,
            skip_until_keyframe: true,
            reconnect: Some(RtspReconnect::default()),
            unknown_rtcp_ssrc: RtspUnknownRtcpSsrc::default(),
        }
    }
}

// ============================================================================
// Stream Information
// ============================================================================

/// What to do with RTCP whose SSRC is not the one the RTP stream uses (#207).
///
/// This matters because of what it silently costs: retina's default **drops**
/// such packets, and a camera that sends RTCP from a different SSRC than its
/// RTP therefore has its Sender Reports thrown away — so the wallclock anchor
/// never arrives and nothing says why. It is a real behaviour in the field,
/// which is why the knob exists at all.
///
/// The default here is retina's, because processing a stranger's report would
/// anchor this stream to someone else's clock. Reach for `Process` when you
/// know the camera and know it is the same sender.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RtspUnknownRtcpSsrc {
    /// Drop the packet (default).
    #[default]
    Drop,
    /// Treat it as if it carried the expected SSRC.
    Process,
    /// End the session.
    AbortSession,
}

impl From<RtspUnknownRtcpSsrc> for retina::client::UnknownRtcpSsrcPolicy {
    fn from(policy: RtspUnknownRtcpSsrc) -> Self {
        match policy {
            RtspUnknownRtcpSsrc::Drop => Self::DropPackets,
            RtspUnknownRtcpSsrc::Process => Self::ProcessPackets,
            RtspUnknownRtcpSsrc::AbortSession => Self::AbortSession,
        }
    }
}

/// The most recent RTCP Sender Report for a stream (#207).
///
/// An RTP timestamp is a counter at the media clock rate with an **arbitrary
/// origin** — whatever the camera's counter happened to be at PLAY. The SR is
/// the only thing that ties it to a wallclock, and without one:
///
/// - two machines cannot agree on when a frame was captured, so end-to-end
///   latency across a multi-machine topology cannot be measured honestly;
/// - there is no lip-sync anchor when audio joins;
/// - a WHEP sink downstream has nothing truthful to put in its own SR.
///
/// Many cheap cameras never send one. That is handled, not assumed: without an
/// SR the PTS mapping stays relative to the RTP origin, as it always was, and
/// says so once at `debug!`.
///
/// **The session's first buffer decides which** (#564). If its stream has a
/// report by then, every timestamp of the session is a wallclock, across
/// reconnects too. If not, every one stays relative, and the reports that
/// arrive later are kept here for a consumer that wants to map with
/// [`to_unix_nanos`](Self::to_unix_nanos). Frames the keyframe gate drops
/// before the first buffer decide nothing.
/// Switching when the first report came put everything after it some 56
/// years after what came before, with nothing to say so.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtspSenderReport {
    /// The report's NTP wallclock, converted to nanoseconds since the Unix
    /// epoch.
    ///
    /// NTP counts from 1900 in 32.32 fixed point; this is the same instant in
    /// the representation the rest of parallax speaks.
    pub ntp_unix_nanos: u64,
    /// The RTP timestamp that `ntp_unix_nanos` names. The pair is the anchor.
    pub rtp_timestamp: u32,
    /// When this host received the report. Not part of the anchor — kept so a
    /// consumer can judge how stale it is, and so a report from a camera whose
    /// clock has jumped can be recognised.
    pub received_at: std::time::Instant,
}

/// NTP epoch (1900-01-01) to Unix epoch (1970-01-01), in seconds.
const NTP_TO_UNIX_SECS: u64 = 2_208_988_800;

impl RtspSenderReport {
    /// Build from retina's 64-bit NTP field.
    ///
    /// A camera whose clock predates 1970 — an unset RTC reporting the NTP
    /// epoch itself — would produce a negative Unix time. That is not a
    /// wallclock worth anchoring to, so it is refused rather than saturated:
    /// a wrong anchor is worse than none, because the fallback is at least
    /// honest about being relative.
    fn from_ntp(ntp: u64, rtp_timestamp: u32) -> Option<Self> {
        let secs = (ntp >> 32).checked_sub(NTP_TO_UNIX_SECS)?;
        let frac_nanos = ((ntp & 0xFFFF_FFFF) * 1_000_000_000) >> 32;
        Some(Self {
            ntp_unix_nanos: secs.checked_mul(1_000_000_000)?.checked_add(frac_nanos)?,
            rtp_timestamp,
            received_at: std::time::Instant::now(),
        })
    }

    /// Map an RTP timestamp to nanoseconds since the Unix epoch.
    ///
    /// The RTP delta is computed as a **wrapping i32**: the timestamp is a
    /// 32-bit counter and a stream running long enough will wrap, at which
    /// point an unsigned subtraction would report roughly 13 hours of jump at
    /// 90 kHz.
    pub fn to_unix_nanos(&self, rtp_timestamp: u32, clock_rate: u32) -> Option<u64> {
        if clock_rate == 0 {
            return None;
        }
        let delta = rtp_timestamp.wrapping_sub(self.rtp_timestamp) as i32 as i64;
        let delta_nanos = (delta as i128 * 1_000_000_000) / clock_rate as i128;
        let anchored = self.ntp_unix_nanos as i128 + delta_nanos;
        u64::try_from(anchored).ok()
    }
}

/// Information about an RTSP stream.
#[derive(Debug, Clone)]
pub struct StreamInfo {
    /// Stream index.
    pub index: usize,
    /// Stream type (video, audio, application).
    pub media_type: MediaType,
    /// Codec name (e.g., "h264", "aac").
    pub codec: String,
    /// Clock rate in Hz.
    pub clock_rate: u32,
    /// For video: dimensions if known.
    pub dimensions: Option<(u32, u32)>,
    /// For audio: channels if known.
    pub channels: Option<u16>,
    /// For audio: sample rate if known.
    pub sample_rate: Option<u32>,
    /// For video: SDP frame rate hint if present (`a=framerate`).
    pub framerate: Option<f32>,
    /// Codec initialization data if known (H.264: SPS/PPS from
    /// `sprop-parameter-sets`; AAC: AudioSpecificConfig). Lets a consumer
    /// initialize a decoder before the first in-band parameter sets arrive.
    /// For H.26x the encoding follows [`RtspConfig::frame_format`]: Annex-B
    /// start codes under [`RtspFrameFormat::AnnexB`], a decoder configuration
    /// record under [`RtspFrameFormat::LengthPrefixed`].
    pub codec_data: Option<Vec<u8>>,
    /// The most recent RTCP Sender Report, once one has arrived (#207).
    ///
    /// `None` until then, and on a camera that never sends one it stays
    /// `None` forever — a supported configuration, not a fault. Whether the
    /// session's timestamps use it was decided by its first frame (#564):
    /// see [`RtspSenderReport`].
    pub sender_report: Option<RtspSenderReport>,
}

/// Which axis a session's timestamps are on (#564).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Timeline {
    /// Nanoseconds since the Unix epoch, through each stream's Sender Report.
    Wallclock,
    /// The RTP counter scaled to nanoseconds: its origin is whatever the
    /// camera was counting at PLAY.
    Relative,
}

/// A session's RTP-to-nanoseconds mapping (#207). The first buffer that
/// leaves the source decides the timeline, and it is kept for the session,
/// reconnects included (#564).
#[derive(Debug, Default)]
struct PtsMapping {
    timeline: Option<Timeline>,
    /// Until a buffer has left, the timeline the last frame was mapped on.
    /// A frame the keyframe gate or a full arena drops decides nothing: an
    /// SR that arrives before the first keyframe still makes a wallclock.
    provisional: Option<Timeline>,
    /// Streams whose frames are dropped on a wallclock timeline for want of
    /// their own report, warned about once each per connection.
    unanchored: Vec<usize>,
}

impl PtsMapping {
    /// Nanoseconds for an RTP timestamp of stream `index`, or `None`: on a
    /// wallclock timeline, a stream whose own report has not come yet has no
    /// place on it. Its frames are dropped until it does; the relative
    /// mapping would put them decades before the rest.
    fn map(
        &mut self,
        index: usize,
        stream: Option<&StreamInfo>,
        ts: i64,
        default_rate: u32,
    ) -> Option<u64> {
        let clock_rate = stream.map_or(default_rate, |s| s.clock_rate);
        let wallclock = stream
            .and_then(|s| s.sender_report)
            .and_then(|sr| sr.to_unix_nanos(ts as u32, clock_rate));
        let timeline = match self.timeline {
            Some(decided) => decided,
            None => {
                let provisional = if wallclock.is_some() {
                    Timeline::Wallclock
                } else {
                    Timeline::Relative
                };
                self.provisional = Some(provisional);
                provisional
            }
        };
        match timeline {
            Timeline::Wallclock => {
                if wallclock.is_none() && !self.unanchored.contains(&index) {
                    self.unanchored.push(index);
                    if stream.is_some_and(|s| s.sender_report.is_some()) {
                        // A report that does not place this frame: a zero
                        // clock rate, or a report dated within hours of 1970
                        // (review 1019). Dropped too: the other axis is the
                        // #564 bug.
                        tracing::warn!(
                            "rtspsrc: stream {index}'s sender report does not place its \
                             frames on the session's wallclock (clock rate {clock_rate}); \
                             they are dropped (RtspStats::frames_unanchored counts them)"
                        );
                    } else {
                        tracing::warn!(
                            "rtspsrc: stream {index} has no sender report yet; its frames are \
                             dropped until it has one, since the session's timestamps are a \
                             wallclock (RtspStats::frames_unanchored counts them). A stream \
                             whose RTCP never arrives may be filtered: see RtspUnknownRtcpSsrc"
                        );
                    }
                }
                wallclock
            }
            Timeline::Relative if ts < 0 || clock_rate == 0 => Some(0),
            Timeline::Relative => Some(((ts as u128 * 1_000_000_000) / clock_rate as u128) as u64),
        }
    }

    /// The provisional timeline the last frame was mapped on, to go with
    /// that frame until it leaves or is dropped ([`commit`](Self::commit)).
    fn mapped_on(&self) -> Option<Timeline> {
        if self.timeline.is_some() {
            None
        } else {
            self.provisional
        }
    }

    /// A buffer mapped on `timeline` (as [`mapped_on`](Self::mapped_on)
    /// said) is leaving the source: that timeline is the session's from now
    /// on. The departing frame's own, not whatever was mapped last.
    fn commit(&mut self, timeline: Option<Timeline>) {
        if self.timeline.is_some() {
            return;
        }
        let Some(timeline) = timeline else {
            return;
        };
        self.provisional = None;
        match timeline {
            Timeline::Wallclock => {
                tracing::debug!("rtspsrc: timestamps are a wallclock, from the sender reports");
            }
            Timeline::Relative => tracing::debug!(
                "rtspsrc: no RTCP sender report before the first buffer; this session's \
                 timestamps stay relative to the RTP origin (later reports are kept in \
                 StreamInfo::sender_report)"
            ),
        }
        self.timeline = Some(timeline);
    }

    /// The session reconnected: the timeline stays what it was. A wallclock
    /// session drops each stream's frames until its new report arrives, one
    /// RTCP interval, rather than going relative for good; a relative one
    /// stays relative, behind the `DISCONT` the reconnect stamps.
    fn reconnected(&mut self) {
        self.provisional = None;
        self.unanchored.clear();
    }
}

/// Observe an [`RtspSession`]'s stream metadata while the session is running.
///
/// [`RtspSession`] implements [`AsyncSource`](crate::element::AsyncSource), so
/// adding it to a pipeline **moves** it and [`RtspSession::streams`] is no
/// longer reachable. Clone this handle out of the session *before* the move —
/// the same rule the runtime control handles follow.
///
/// This matters because geometry is not always known at connect time. Plenty of
/// cameras ship an SDP with no `a=framesize` and no usable
/// `sprop-parameter-sets`, so [`StreamInfo::dimensions`] starts out `None` and
/// is only filled in once the first in-band SPS arrives. Use
/// [`wait_for_dimensions`](Self::wait_for_dimensions) rather than reading once
/// and giving up.
///
/// # Example
///
/// ```rust,ignore
/// let session = RtspSrc::new(url).connect().await?;
/// let info = session.stream_info_handle();   // BEFORE the move
/// pipeline.add_async_source("rtsp", session);
/// let handle = executor.start(&mut pipeline)?;
///
/// // Resolves at connect time if the SDP had geometry, otherwise one
/// // keyframe later.
/// if let Some((w, h)) = info.wait_for_dimensions(0).await {
///     println!("{w}x{h}");
/// }
/// ```
#[derive(Debug, Clone)]
pub struct RtspStreamInfoHandle {
    rx: watch::Receiver<Arc<Vec<StreamInfo>>>,
}

impl RtspStreamInfoHandle {
    /// A snapshot of what is currently known about every stream.
    pub fn streams(&self) -> Arc<Vec<StreamInfo>> {
        self.rx.borrow().clone()
    }

    /// A snapshot of one stream, by index.
    pub fn stream(&self, index: usize) -> Option<StreamInfo> {
        self.rx.borrow().get(index).cloned()
    }

    /// Wait until the dimensions of stream `index` are known.
    ///
    /// Returns immediately when they already are — including at connect time,
    /// for an SDP that carried geometry. Otherwise it resolves when the first
    /// in-band parameter set arrives, typically within one keyframe.
    ///
    /// Returns `None` if the session is dropped first, or if `index` names no
    /// stream, so a caller awaiting a dead session is not left hanging.
    pub async fn wait_for_dimensions(&self, index: usize) -> Option<(u32, u32)> {
        let mut rx = self.rx.clone();
        loop {
            {
                let streams = rx.borrow_and_update();
                // An out-of-range index can never resolve: stop rather than
                // wait forever for a stream that does not exist.
                let stream = streams.get(index)?;
                if let Some(dimensions) = stream.dimensions {
                    return Some(dimensions);
                }
            }
            // Err means every sender is gone, i.e. the session ended.
            rx.changed().await.ok()?;
        }
    }

    /// Wait until stream `index` has an RTCP Sender Report (#207).
    ///
    /// The same shape as [`wait_for_dimensions`](Self::wait_for_dimensions),
    /// for the same reason: a consumer that needs a wallclock anchor should be
    /// able to wait for one rather than poll.
    ///
    /// **It can wait forever, legitimately.** Many cheap cameras never send an
    /// SR. Wrap it in a timeout and fall back to relative timing — which is
    /// what the session itself does.
    pub async fn wait_for_sender_report(&self, index: usize) -> Option<RtspSenderReport> {
        let mut rx = self.rx.clone();
        loop {
            {
                let streams = rx.borrow_and_update();
                let stream = streams.get(index)?;
                if let Some(sr) = stream.sender_report {
                    return Some(sr);
                }
            }
            rx.changed().await.ok()?;
        }
    }
}

/// Media type of a stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaType {
    /// Video stream (H.264, H.265, VP8, etc.).
    Video,
    /// Audio stream (AAC, Opus, etc.).
    Audio,
    /// Application/metadata stream (ONVIF, etc.).
    Application,
}

// ============================================================================
// Frame Types
// ============================================================================

/// A frame received from an RTSP stream.
#[derive(Debug)]
pub enum RtspFrame {
    /// Video frame (e.g., H.264 access unit).
    Video(Buffer),
    /// Audio frame (e.g., AAC frame).
    Audio(Buffer),
}

impl RtspFrame {
    /// Returns true if this is a video frame.
    pub fn is_video(&self) -> bool {
        matches!(self, RtspFrame::Video(_))
    }

    /// Returns true if this is an audio frame.
    pub fn is_audio(&self) -> bool {
        matches!(self, RtspFrame::Audio(_))
    }

    /// Get the buffer, consuming the frame.
    pub fn into_buffer(self) -> Buffer {
        match self {
            RtspFrame::Video(buf) => buf,
            RtspFrame::Audio(buf) => buf,
        }
    }

    /// Get a reference to the buffer.
    pub fn buffer(&self) -> &Buffer {
        match self {
            RtspFrame::Video(buf) => buf,
            RtspFrame::Audio(buf) => buf,
        }
    }
}

// ============================================================================
// Statistics
// ============================================================================

/// Statistics for an RTSP source.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct RtspStats {
    /// Total video frames received.
    pub video_frames: u64,
    /// Total audio frames received.
    pub audio_frames: u64,
    /// Total bytes received.
    pub bytes_received: u64,
    /// Video keyframes received.
    pub video_keyframes: u64,
    /// RTCP packets received.
    pub rtcp_packets: u64,
    /// Frames shed because the output arena was full.
    ///
    /// Downstream is holding every slot, so the frame was dropped rather than
    /// ending the session. A non-zero count here means the consumer cannot keep
    /// up with the camera.
    pub frames_dropped: u64,
    /// Frames dropped on a wallclock session because their stream has no
    /// RTCP Sender Report yet, so they have no place on the wallclock
    /// (#564). Normal for a moment after connecting or reconnecting; a count
    /// that keeps rising means a stream's reports never arrive.
    pub frames_unanchored: u64,
    /// Connection start time. Re-stamped on every reconnect.
    pub connected_at: Option<std::time::Instant>,
    /// How many times the session has been rebuilt (#206).
    ///
    /// A steadily rising count on a stable network is the signal that
    /// something upstream is wrong — a camera rebooting, a saturated link.
    pub reconnects: u32,
}

// ============================================================================
// RtspSrc Builder
// ============================================================================

/// RTSP source element builder.
///
/// Use this to configure an RTSP connection before connecting.
pub struct RtspSrc {
    config: RtspConfig,
}

impl RtspSrc {
    /// Create a new RTSP source with the given URL.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            config: RtspConfig {
                url: url.into(),
                ..Default::default()
            },
        }
    }

    /// Set the transport mode.
    pub fn with_transport(mut self, transport: RtspTransport) -> Self {
        self.config.transport = transport;
        self
    }

    /// Set authentication credentials.
    pub fn with_credentials(
        mut self,
        username: impl Into<String>,
        password: impl Into<String>,
    ) -> Self {
        self.config.credentials = Some(RtspCredentials {
            username: username.into(),
            password: password.into(),
        });
        self
    }

    /// Set stream selection policy.
    pub fn with_stream_selection(mut self, selection: StreamSelection) -> Self {
        self.config.stream_selection = selection;
        self
    }

    /// Set the output framing for video/audio frames.
    pub fn with_frame_format(mut self, format: RtspFrameFormat) -> Self {
        self.config.frame_format = format;
        self
    }

    /// Set the user agent string.
    pub fn with_user_agent(mut self, user_agent: impl Into<String>) -> Self {
        self.config.user_agent = user_agent.into();
        self
    }

    /// Set the teardown policy.
    pub fn with_teardown(mut self, policy: RtspTeardown) -> Self {
        self.config.teardown = policy;
        self
    }

    /// Set the connection timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.config.connect_timeout = timeout;
        self
    }

    /// Emit video frames from the first keyframe on, or from wherever the join
    /// happened to land.
    ///
    /// Defaults to skipping (`true`). Turn it off only if you are recording the
    /// raw stream rather than decoding it.
    pub fn skip_until_keyframe(mut self, skip: bool) -> Self {
        self.config.skip_until_keyframe = skip;
        self
    }

    /// Set video-only stream selection.
    pub fn video_only(mut self) -> Self {
        self.config.stream_selection = StreamSelection::VideoOnly;
        self
    }

    /// Set audio-only stream selection.
    pub fn audio_only(mut self) -> Self {
        self.config.stream_selection = StreamSelection::AudioOnly;
        self
    }

    /// Set the reconnection policy (#206).
    ///
    /// On by default; see [`RtspReconnect`].
    pub fn with_reconnect(mut self, reconnect: RtspReconnect) -> Self {
        self.config.reconnect = Some(reconnect);
        self
    }

    /// What to do with RTCP from an unexpected SSRC (#207).
    ///
    /// The default drops it, which also drops the Sender Reports a camera
    /// sends from a second SSRC — and with them the wallclock anchor.
    pub fn with_unknown_rtcp_ssrc(mut self, policy: RtspUnknownRtcpSsrc) -> Self {
        self.config.unknown_rtcp_ssrc = policy;
        self
    }

    /// Fail the pipeline on a dropped stream instead of reconnecting (#206).
    ///
    /// The right choice for batch work, where a truncated recording that looks
    /// successful is the worse outcome. Wrong for a camera.
    pub fn without_reconnect(mut self) -> Self {
        self.config.reconnect = None;
        self
    }

    /// Get the configuration.
    pub fn config(&self) -> &RtspConfig {
        &self.config
    }

    /// Connect to the RTSP server and return an active session.
    ///
    /// This performs DESCRIBE, SETUP, and PLAY operations.
    pub async fn connect(self) -> Result<RtspSession> {
        RtspSession::connect(self.config).await
    }
}

/// Parse an RTSP URL, lifting embedded `user:pass@` credentials out of it
/// (retina rejects URLs that contain credentials).
fn split_url_credentials(url_str: &str) -> Result<(Url, Option<RtspCredentials>)> {
    let mut url =
        Url::parse(url_str).map_err(|e| Error::Element(format!("Invalid RTSP URL: {}", e)))?;
    let mut credentials = None;
    if !url.username().is_empty() || url.password().is_some() {
        credentials = Some(RtspCredentials {
            username: url.username().to_string(),
            password: url.password().unwrap_or_default().to_string(),
        });
        let _ = url.set_username("");
        let _ = url.set_password(None);
    }
    Ok((url, credentials))
}
/// Map an SDP rtpmap encoding name to a [`VideoCodec`] (#205).
///
/// `StreamInfo::codec` is retina's `encoding_name()` lowercased, i.e. the SDP
/// spelling rather than an enum. Unknown names return `None`: a stream we
/// cannot name is better left undeclared than mislabelled.
fn video_codec_for(name: &str) -> Option<VideoCodec> {
    Some(match name {
        "h264" => VideoCodec::H264,
        "h265" | "hevc" => VideoCodec::H265,
        "vp8" => VideoCodec::Vp8,
        "vp9" => VideoCodec::Vp9,
        "av1" | "av1x" => VideoCodec::Av1,
        "jpeg" => VideoCodec::Mjpeg,
        _ => return None,
    })
}

/// Map an SDP rtpmap encoding name to an [`AudioCodec`] (#205).
fn audio_codec_for(name: &str) -> Option<AudioCodec> {
    Some(match name {
        // RFC 3640 / RFC 6416 name AAC this way; retina lowercases it.
        "mpeg4-generic" | "aac" => AudioCodec::Aac,
        "opus" => AudioCodec::Opus,
        "pcmu" => AudioCodec::Pcmu,
        "pcma" => AudioCodec::Pcma,
        "mpa" | "mp3" => AudioCodec::Mp3,
        "vorbis" => AudioCodec::Vorbis,
        _ => return None,
    })
}

/// Parse `a=framesize:<pt> <width>-<height>` attributes from a raw SDP.
///
/// Entry `i` of the result corresponds to the i-th `m=` section, matching
/// retina's stream order. This attribute is the *cheap* source of geometry —
/// present in many camera SDPs whose `sprop-parameter-sets` are missing or
/// unusable — and retina's SDP parser handles `a=framerate` but not this one
/// (#90). Parsed here as a fallback: dimensions retina derives from real
/// parameter sets stay authoritative.
fn parse_sdp_framesizes(sdp: &[u8]) -> Vec<Option<(u32, u32)>> {
    let text = String::from_utf8_lossy(sdp);
    let mut sections: Vec<Option<(u32, u32)>> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with("m=") {
            sections.push(None);
        } else if let Some(rest) = line.strip_prefix("a=framesize:") {
            // Attributes before the first m= line belong to the session
            // section; a framesize there has no stream to attach to.
            let Some(section) = sections.last_mut() else {
                continue;
            };
            // "<pt> <width>-<height>"
            if let Some(dims) = rest.split_whitespace().nth(1)
                && let Some((w, h)) = dims.split_once('-')
                && let (Ok(w), Ok(h)) = (w.parse::<u32>(), h.parse::<u32>())
                && w > 0
                && h > 0
            {
                *section = Some((w, h));
            }
        }
    }
    sections
}

// ============================================================================
// RtspSession (Connected)
// ============================================================================

/// An active RTSP session.
///
/// This represents a connected and playing RTSP session that can produce frames.
pub struct RtspSession {
    /// The demuxed session.
    session: Demuxed,
    /// Stream information. Authoritative copy; the hot path reads it directly
    /// and [`RtspSession::publish_streams`] mirrors it to observers.
    streams: Vec<StreamInfo>,
    /// Mirror of `streams` for [`RtspStreamInfoHandle`]s, which outlive the
    /// move of this session into a pipeline.
    stream_info_tx: watch::Sender<Arc<Vec<StreamInfo>>>,
    /// Statistics.
    stats: RtspStats,
    /// Selected stream indices.
    selected_streams: Vec<usize>,
    /// Arena for output buffers.
    output: OutputArena,
    /// Drop video frames until the first keyframe (see
    /// [`RtspConfig::skip_until_keyframe`]).
    skip_until_keyframe: bool,
    /// Whether the first keyframe has been seen.
    saw_keyframe: bool,
    /// Kept so the session can rebuild itself (#206).
    config: RtspConfig,
    /// Set after a reconnect; stamps `DISCONT` on the first resumed buffer.
    pending_discont: bool,
    /// Reconnects so far, for [`RtspStats`] and the bus warning.
    reconnects: u32,
    /// How RTP timestamps become nanoseconds (#207, #564).
    pts: PtsMapping,
}

impl RtspSession {
    /// Connect to an RTSP server.
    async fn connect(config: RtspConfig) -> Result<Self> {
        // Parse URL. retina rejects URLs with embedded credentials, so lift
        // `rtsp://user:pass@host/...` into RtspCredentials (explicit
        // `with_credentials` wins if both are present).
        let (url, url_credentials) = split_url_credentials(&config.url)?;
        // Cloned rather than moved: the session keeps the whole config so it
        // can rebuild itself on a reconnect (#206).
        let credentials = config.credentials.clone().or(url_credentials);

        // Build session options
        let mut session_opts = SessionOptions::default()
            .user_agent(config.user_agent.clone())
            .teardown(config.teardown.into());

        if let Some(creds) = credentials {
            session_opts = session_opts.creds(Some(creds.into()));
        }

        // Describe (connect_timeout covers TCP connect + DESCRIBE round-trip)
        let mut session =
            tokio::time::timeout(config.connect_timeout, Session::describe(url, session_opts))
                .await
                .map_err(|_| {
                    Error::Element(format!(
                        "RTSP DESCRIBE timed out after {:?}",
                        config.connect_timeout
                    ))
                })?
                .map_err(|e| Error::Element(format!("RTSP DESCRIBE failed: {}", e)))?;

        // The SDP's own account of each stream's geometry (a=framesize) —
        // known at connect() instead of after the first keyframe, for the
        // cameras that send it (#90).
        let framesizes = parse_sdp_framesizes(session.sdp());

        // Get stream information
        let mut streams = Vec::new();
        for (i, stream) in session.streams().iter().enumerate() {
            let media_type = match stream.media() {
                "video" => MediaType::Video,
                "audio" => MediaType::Audio,
                _ => MediaType::Application,
            };

            let codec = stream.encoding_name().to_lowercase();
            let clock_rate = stream.clock_rate_hz();

            // Parameters parsed by retina from the SDP (sprop-parameter-sets
            // etc.). Video parameters may be absent until the first frame for
            // streams whose SDP omits them — a=framesize fills in until then,
            // and real parameter sets override it below.
            let mut dimensions = match media_type {
                MediaType::Video => framesizes.get(i).copied().flatten(),
                _ => None,
            };
            let mut sample_rate = None;
            let mut codec_data = None;
            match stream.parameters() {
                Some(retina::codec::ParametersRef::Video(video)) => {
                    dimensions = Some(video.pixel_dimensions());
                    let extra = video.extra_data();
                    if !extra.is_empty() {
                        codec_data = Some(extra.to_vec());
                    }
                }
                Some(retina::codec::ParametersRef::Audio(audio)) => {
                    sample_rate = Some(audio.clock_rate());
                    let extra = audio.extra_data();
                    if !extra.is_empty() {
                        codec_data = Some(extra.to_vec());
                    }
                }
                _ => {}
            }

            streams.push(StreamInfo {
                index: i,
                media_type,
                codec,
                clock_rate,
                dimensions,
                channels: stream.channels().map(|c| c.get()),
                sample_rate,
                framerate: stream.framerate(),
                codec_data,
                sender_report: None,
            });
        }

        // Select streams based on policy
        let selected_streams: Vec<usize> = match &config.stream_selection {
            StreamSelection::All => (0..streams.len()).collect(),
            StreamSelection::VideoOnly => streams
                .iter()
                .filter(|s| s.media_type == MediaType::Video)
                .map(|s| s.index)
                .collect(),
            StreamSelection::AudioOnly => streams
                .iter()
                .filter(|s| s.media_type == MediaType::Audio)
                .map(|s| s.index)
                .collect(),
            StreamSelection::Indices(indices) => indices.clone(),
        };

        if selected_streams.is_empty() {
            return Err(Error::Element("No streams selected".into()));
        }

        // Setup selected streams
        let transport: retina::client::Transport = config.transport.into();
        let frame_format: retina::codec::FrameFormat = config.frame_format.into();
        for &i in &selected_streams {
            tokio::time::timeout(
                config.connect_timeout,
                session.setup(
                    i,
                    SetupOptions::default()
                        .transport(transport.clone())
                        .frame_format(frame_format),
                ),
            )
            .await
            .map_err(|_| Error::Element(format!("RTSP SETUP timed out for stream {}", i)))?
            .map_err(|e| Error::Element(format!("RTSP SETUP failed for stream {}: {}", i, e)))?;
        }

        // Play
        let play_opts = retina::client::PlayOptions::default()
            .unknown_rtcp_ssrc(config.unknown_rtcp_ssrc.into())
            .enforce_timestamps_with_max_jump_secs(
                NonZeroU32::new(config.max_timestamp_jump_secs)
                    .unwrap_or(NonZeroU32::new(10).unwrap()),
            );

        let session = tokio::time::timeout(config.connect_timeout, session.play(play_opts))
            .await
            .map_err(|_| {
                Error::Element(format!(
                    "RTSP PLAY timed out after {:?}",
                    config.connect_timeout
                ))
            })?
            .map_err(|e| Error::Element(format!("RTSP PLAY failed: {}", e)))?
            .demuxed()
            .map_err(|e| Error::Element(format!("Failed to demux RTSP session: {}", e)))?;

        let (stream_info_tx, _) = watch::channel(Arc::new(streams.clone()));

        Ok(Self {
            session,
            streams,
            stream_info_tx,
            stats: RtspStats {
                connected_at: Some(std::time::Instant::now()),
                ..Default::default()
            },
            selected_streams,
            output: OutputArena::new(defaults::SOURCE_SLOT_COUNT)
                .with_min_slot_size(1024 * 1024)
                .grow_to_fit(),
            skip_until_keyframe: config.skip_until_keyframe,
            saw_keyframe: false,
            config,
            pending_discont: false,
            reconnects: 0,
            pts: PtsMapping::default(),
        })
    }

    /// Tear down and rebuild the session against the same URL (#206).
    ///
    /// Everything retina holds — the TCP connection, the RTP sequence origin,
    /// the SSRC — is replaced, so the next buffer is a genuine discontinuity
    /// and is stamped as one. The keyframe gate re-arms too: whatever the
    /// camera sends first lands mid-GOP as surely as the original join did.
    ///
    /// The output arena survives, because its budget came from the executor
    /// and rebuilding it would throw that away.
    pub async fn reconnect(&mut self) -> Result<()> {
        let fresh = Self::connect(self.config.clone()).await?;
        self.session = fresh.session;
        self.streams = fresh.streams;
        self.selected_streams = fresh.selected_streams;
        self.saw_keyframe = false;
        self.pending_discont = true;
        // The RTP origin changed with the session, so the old anchor is a lie
        // (#207). `fresh.streams` already carries `sender_report: None`; this
        // is the assignment above, said explicitly because it is load-bearing.
        debug_assert!(self.streams.iter().all(|s| s.sender_report.is_none()));
        // The streams' reports are gone with the old connection; the
        // timeline the session chose is not.
        self.pts.reconnected();
        self.reconnects += 1;
        self.stats.reconnects = self.reconnects;
        self.stats.connected_at = Some(std::time::Instant::now());
        // Observers waiting on `wait_for_dimensions` must see the new
        // session's answer, not the dead one's.
        self.publish_streams();
        Ok(())
    }

    /// Get information about available streams.
    ///
    /// Unreachable once the session has been moved into a pipeline — take a
    /// [`stream_info_handle`](Self::stream_info_handle) beforehand for that.
    pub fn streams(&self) -> &[StreamInfo] {
        &self.streams
    }

    /// A cloneable handle that keeps reporting stream metadata after this
    /// session has been moved into a pipeline.
    ///
    /// Take it *before* `pipeline.add_async_source(session)`; see
    /// [`RtspStreamInfoHandle`].
    pub fn stream_info_handle(&self) -> RtspStreamInfoHandle {
        RtspStreamInfoHandle {
            rx: self.stream_info_tx.subscribe(),
        }
    }

    /// Mirror `self.streams` to every live [`RtspStreamInfoHandle`].
    fn publish_streams(&self) {
        self.stream_info_tx
            .send_replace(Arc::new(self.streams.clone()));
    }

    /// Adopt parameters retina parsed from the bitstream.
    ///
    /// The SDP is not always honest — no `a=framesize`, no usable
    /// `sprop-parameter-sets` — in which case `connect()` leaves
    /// [`StreamInfo::dimensions`] `None` even though the stream announces its
    /// geometry in the very first in-band SPS. retina re-parses parameter sets
    /// as they arrive on the wire, so the information is already there; this
    /// copies it across whenever a frame reports it changed.
    ///
    /// Also covers a mid-stream resolution change, which updates the same way.
    fn refresh_stream_info(&mut self, index: usize) {
        // Read everything out of `self.session` first: the borrow it hands back
        // has to be gone before we can touch `self.streams` and publish.
        let parsed =
            self.session
                .streams()
                .get(index)
                .and_then(|stream| match stream.parameters() {
                    Some(retina::codec::ParametersRef::Video(video)) => {
                        Some((video.pixel_dimensions(), video.extra_data().to_vec()))
                    }
                    _ => None,
                });

        let Some((dimensions, extra)) = parsed else {
            return;
        };
        let Some(info) = self.streams.get_mut(index) else {
            return;
        };

        let mut changed = false;
        if info.dimensions != Some(dimensions) {
            tracing::debug!(
                "rtspsrc: stream {} dimensions {:?} -> {}x{} (in-band parameter sets)",
                index,
                info.dimensions,
                dimensions.0,
                dimensions.1
            );
            info.dimensions = Some(dimensions);
            changed = true;
        }
        if !extra.is_empty() && info.codec_data.as_deref() != Some(extra.as_slice()) {
            info.codec_data = Some(extra);
            changed = true;
        }

        if changed {
            self.publish_streams();
        }
    }

    /// Get the selected stream indices.
    pub fn selected_streams(&self) -> &[usize] {
        &self.selected_streams
    }

    /// Get current statistics.
    pub fn stats(&self) -> &RtspStats {
        &self.stats
    }

    /// Receive the next frame from the RTSP stream.
    ///
    /// Returns `None` when the stream ends. The first frame returned decides
    /// whether the session's timestamps are a wallclock (#564): see
    /// [`RtspSenderReport`]. [`next_buffer`](Self::next_buffer), which skips
    /// to the first keyframe, lets only the frames it returns decide.
    pub async fn next_frame(&mut self) -> Result<Option<RtspFrame>> {
        let Some((frame, timeline)) = self.next_mapped().await? else {
            return Ok(None);
        };
        self.pts.commit(timeline);
        Ok(Some(frame))
    }

    /// The next frame, with the provisional timeline it was mapped on: the
    /// session's timeline is not decided until a frame leaves.
    async fn next_mapped(&mut self) -> Result<Option<(RtspFrame, Option<Timeline>)>> {
        loop {
            match self.session.next().await {
                Some(Ok(item)) => {
                    match item {
                        CodecItem::VideoFrame(frame) => {
                            // retina re-parses in-band SPS/PPS and flags the
                            // frame that carried them. For a stream whose SDP
                            // had no geometry, this is where dimensions first
                            // become known.
                            if frame.has_new_parameters() {
                                self.refresh_stream_info(frame.stream_id());
                            }
                            let Some(buffer) = self.video_frame_to_buffer(frame)? else {
                                continue;
                            };
                            self.stats.video_frames += 1;
                            self.stats.bytes_received += buffer.len() as u64;
                            if buffer.metadata().is_keyframe() {
                                self.stats.video_keyframes += 1;
                            }
                            return Ok(Some((RtspFrame::Video(buffer), self.pts.mapped_on())));
                        }
                        CodecItem::AudioFrame(frame) => {
                            let Some(buffer) = self.audio_frame_to_buffer(frame)? else {
                                continue;
                            };
                            self.stats.audio_frames += 1;
                            self.stats.bytes_received += buffer.len() as u64;
                            return Ok(Some((RtspFrame::Audio(buffer), self.pts.mapped_on())));
                        }
                        CodecItem::Rtcp(rtcp) => {
                            self.stats.rtcp_packets += 1;
                            self.record_sender_report(&rtcp);
                        }
                        _ => {
                            // Skip other item types
                        }
                    }
                }
                Some(Err(e)) => {
                    return Err(Error::Element(format!("RTSP stream error: {}", e)));
                }
                None => {
                    return Ok(None);
                }
            }
        }
    }

    /// Keep the newest Sender Report for the stream it names (#207).
    ///
    /// A compound RTCP packet only counts if it *begins* with an SR — the
    /// RFC's rule for a compound packet, and what retina's accessor answers.
    /// A receiver report from a mid-stream sender carries no anchor.
    fn record_sender_report(&mut self, rtcp: &retina::rtcp::ReceivedCompoundPacket) {
        let Some(first) = rtcp.pkts().next() else {
            return;
        };
        let Ok(Some(sr)) = first.as_sender_report() else {
            return;
        };
        let Some(report) = RtspSenderReport::from_ntp(sr.ntp_timestamp().0, sr.rtp_timestamp())
        else {
            // A camera whose clock predates 1970. Anchoring to it would make
            // every PTS wrong in a way that looks authoritative.
            tracing::debug!("rtspsrc: ignoring a sender report with a pre-Unix NTP time");
            return;
        };
        let Some(stream) = self.streams.get_mut(rtcp.stream_id()) else {
            return;
        };
        let first_report = stream.sender_report.is_none();
        stream.sender_report = Some(report);
        if first_report {
            tracing::debug!(
                "rtspsrc: stream {} anchored to a wallclock by its first sender report",
                rtcp.stream_id()
            );
        }
        self.publish_streams();
    }

    /// Nanoseconds for an RTP timestamp on `stream_index` (#207, #564).
    ///
    /// A **wallclock** (nanoseconds since the Unix epoch, so two machines
    /// watching the same camera agree on when a frame was captured) when the
    /// session's first frame had a Sender Report, and the old **relative**
    /// mapping otherwise, for the whole session. Falling back is normal, not
    /// a failure: many cheap cameras never send an SR. `None` drops the
    /// frame: see [`PtsMapping::map`].
    fn timestamp_nanos(&mut self, stream_index: usize, ts: i64, default_rate: u32) -> Option<u64> {
        self.pts.map(
            stream_index,
            self.streams.get(stream_index),
            ts,
            default_rate,
        )
    }

    /// Convert a retina VideoFrame to a Parallax Buffer.
    fn video_frame_to_buffer(&mut self, frame: VideoFrame) -> Result<Option<Buffer>> {
        let data = frame.data();
        let is_keyframe = frame.is_random_access_point();
        let timestamp = frame.timestamp();

        // Wallclock-anchored or relative, as the session's first frame
        // decided (#207, #564).
        let Some(nanos) = self.timestamp_nanos(frame.stream_id(), timestamp.timestamp(), 90_000)
        else {
            self.stats.frames_unanchored += 1;
            return Ok(None);
        };

        let mut flags = BufferFlags::NONE;
        if is_keyframe {
            flags |= BufferFlags::SYNC_POINT;
        }

        // No `RtpMeta` (#208). retina hands back demuxed access units, not
        // packets: `seq`, `ssrc` and `pt` are simply not available here, and
        // filling them with zeros published plausible-looking garbage to
        // anything that read them — including the IPC descriptor, which
        // faithfully carries `RtpMeta` across a process boundary. `marker` was
        // worse: it was being used to mean "keyframe", which `SYNC_POINT`
        // already says correctly two lines up, while the RTP marker bit
        // actually means "last packet of an access unit". The RTP timestamp is
        // not lost — `pts` above is derived from it.
        let mut metadata = Metadata::new()
            .with_pts(ClockTime::from_nanos(nanos))
            .with_stream_id(frame.stream_id() as u32)
            .with_flags(flags);

        // Say what these bytes are (#205). Without this every consumer had to
        // be told out of band — example 58 pinned its converter's input format
        // by hand — and a zenoh publisher downstream derived `zenoh/bytes`
        // instead of `video/h264`.
        //
        // Geometry, when the SDP or an in-band SPS has given us any, rides
        // `coded` rather than `set_video_dims`: these are access units, not
        // frames, and `VideoRaw` would promise planes that are not there.
        if let Some(info) = self.streams.get(frame.stream_id())
            && let Some(codec) = video_codec_for(&info.codec)
        {
            match info.dimensions {
                Some((w, h)) => metadata.set_coded_video_dims(codec, w, h),
                None => metadata.format = Some(MediaFormat::Video(codec)),
            }
        }

        self.create_buffer_from_bytes_with_metadata(data, metadata)
    }

    /// Convert a retina AudioFrame to a Parallax Buffer.
    fn audio_frame_to_buffer(&mut self, frame: AudioFrame) -> Result<Option<Buffer>> {
        let data = frame.data();
        let timestamp = frame.timestamp();

        // Same anchor as video (#207) — which is what makes lip sync possible
        // at all: both streams' timestamps land on one wallclock.
        let Some(nanos) = self.timestamp_nanos(frame.stream_id(), timestamp.timestamp(), 48_000)
        else {
            self.stats.frames_unanchored += 1;
            return Ok(None);
        };

        // No `RtpMeta` — see the video path (#208).
        let mut metadata = Metadata::new()
            .with_pts(ClockTime::from_nanos(nanos))
            .with_stream_id(frame.stream_id() as u32);

        // Declare the audio codec too (#205) — a muxer or a publisher
        // downstream has no other way to learn it.
        if let Some(info) = self.streams.get(frame.stream_id())
            && let Some(codec) = audio_codec_for(&info.codec)
        {
            metadata.format = Some(MediaFormat::Audio(codec));
        }

        self.create_buffer_from_bytes_with_metadata(data, metadata)
    }

    /// Create a buffer from bytes with the given metadata.
    ///
    /// `None` means no output slot was free. The caller sheds that frame and
    /// asks for the next one — a live stream that dies because a decoder
    /// hesitated is worse than a live stream that skips a frame.
    fn create_buffer_from_bytes_with_metadata(
        &mut self,
        data: &[u8],
        metadata: Metadata,
    ) -> Result<Option<Buffer>> {
        let Some(mut slot) = self.output.try_acquire(data.len(), "rtspsrc")? else {
            self.stats.frames_dropped += 1;
            return Ok(None);
        };
        slot.data_mut()[..data.len()].copy_from_slice(data);

        let handle = MemoryHandle::with_len(slot, data.len());
        Ok(Some(Buffer::new(handle, metadata)))
    }
}

// ============================================================================
// Async Source Implementation
// ============================================================================

impl RtspSession {
    /// Pull the next buffer from the stream, or `None` at end of stream.
    ///
    /// The manual pump: use this when you want to own the loop. For a session
    /// that drives itself inside a pipeline, add it as a source — it implements
    /// [`AsyncSource`](crate::element::AsyncSource).
    ///
    /// (This was called `produce()`, which shadowed the `AsyncSource` method of
    /// the same name and so kept the session from ever *being* a source.)
    pub async fn next_buffer(&mut self) -> Result<Option<Buffer>> {
        loop {
            let Some((frame, timeline)) = self.next_mapped().await? else {
                return Ok(None);
            };

            // Joining a live stream lands mid-GOP: those frames reference a
            // picture the decoder never saw. Skip to the first keyframe.
            if self.skip_until_keyframe && frame.is_video() && !self.saw_keyframe {
                if !frame.buffer().metadata().is_keyframe() {
                    continue;
                }
                self.saw_keyframe = true;
            }

            // The first buffer out decides the session's timeline (#564),
            // on the timeline it was itself mapped on.
            self.pts.commit(timeline);
            return Ok(Some(frame.into_buffer()));
        }
    }
}

/// A connected RTSP session is a source like any other.
///
/// Before this, `RtspSrc` was a session API and nothing else: to get its frames
/// into a pipeline you had to spawn a task, pump `produce()` by hand, and shovel
/// the buffers through an `AppSrc`. Every caller wrote the same bridge.
///
/// ```rust,ignore
/// let session = RtspSrc::new("rtsp://camera/stream").connect().await?;
/// let src = pipeline.add_async_source("rtsp", session);
/// let dec = pipeline.add_transform("dec", H264Decoder::new()?);
/// pipeline.link(src, dec)?;
/// ```
impl crate::element::AsyncSource for RtspSession {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    /// Pull one buffer, reconnecting through a dropped stream (#206).
    ///
    /// A stream error is not fatal when a reconnect policy is configured: it
    /// is a live source, and the camera will come back. Without one — or once
    /// the retries run out — the error is returned and the run ends, which is
    /// what batch work wants.
    ///
    /// **A stream that simply ends is retried too, when a policy is set.**
    /// That is not an oversight: RTSP has no in-band end-of-stream for a live
    /// stream, so a server whose process dies looks to the client exactly like
    /// one that finished — retina yields `None` for a clean FIN either way.
    /// Configuring a reconnect policy *is* the statement "this source is
    /// live", and a live source running out is abnormal. A finite stream — a
    /// recording served over RTSP — wants `without_reconnect()`, which makes
    /// the end an end.
    async fn produce(
        &mut self,
        ctx: &mut crate::element::ProduceContext<'_>,
    ) -> Result<ProduceResult> {
        let mut attempts: u32 = 0;
        loop {
            match self.next_buffer().await {
                Ok(Some(mut buffer)) => {
                    if self.pending_discont {
                        self.pending_discont = false;
                        buffer.metadata_mut().flags |= BufferFlags::DISCONT;
                    }
                    return Ok(ProduceResult::OwnBuffer(buffer));
                }
                Ok(None) if self.config.reconnect.is_none() => {
                    return Ok(ProduceResult::Eos);
                }
                outcome => {
                    let policy = self
                        .config
                        .reconnect
                        .expect("the None-without-policy arm returned above");
                    let e = match outcome {
                        Err(e) => e,
                        _ => Error::Element("stream ended".into()),
                    };
                    if !policy.may_retry(attempts) {
                        return Err(Error::Element(format!(
                            "rtspsrc: giving up after {attempts} reconnect attempts: {e}"
                        )));
                    }
                    let delay = policy.delay(attempts);
                    attempts += 1;
                    let warning = format!(
                        "rtspsrc: stream failed ({e}); reconnect attempt {attempts} in {delay:?}"
                    );
                    tracing::warn!("{warning}");
                    ctx.post_message(crate::pipeline::bus::MessageKind::Warning {
                        warning,
                        debug: Some(self.config.url.clone()),
                    });
                    tokio::time::sleep(delay).await;
                    match self.reconnect().await {
                        Ok(()) => {
                            tracing::info!("rtspsrc: reconnected after {attempts} attempt(s)");
                            // Reset the ladder: the next outage starts from
                            // the bottom rather than from wherever this one
                            // left off.
                            attempts = 0;
                        }
                        // The reconnect itself failed. Loop: `next_buffer`
                        // will fail immediately against the dead session and
                        // the backoff advances, which is the behaviour wanted
                        // — a server that is down stays retried, more slowly.
                        Err(retry_err) => {
                            tracing::debug!("rtspsrc: reconnect failed: {retry_err}");
                        }
                    }
                }
            }
        }
    }

    fn name(&self) -> &str {
        "rtspsrc"
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// #207: an RTP timestamp is a counter with an arbitrary origin; the SR
    /// is the only thing that turns it into a time two machines can agree on.
    #[test]
    fn a_sender_report_anchors_rtp_time_to_a_wallclock() {
        // 2024-01-01T00:00:00Z as NTP: seconds since 1900, no fraction.
        let ntp_secs = 1_704_067_200u64 + NTP_TO_UNIX_SECS;
        let sr = RtspSenderReport::from_ntp(ntp_secs << 32, 90_000).expect("a real wallclock");
        assert_eq!(sr.ntp_unix_nanos, 1_704_067_200_000_000_000);

        // The anchoring timestamp maps to the anchor itself.
        assert_eq!(
            sr.to_unix_nanos(90_000, 90_000),
            Some(1_704_067_200_000_000_000)
        );
        // One second later at 90 kHz.
        assert_eq!(
            sr.to_unix_nanos(180_000, 90_000),
            Some(1_704_067_201_000_000_000)
        );
        // …and *before* the anchor, which a stream that has been running does
        // reach: the delta is signed.
        assert_eq!(sr.to_unix_nanos(0, 90_000), Some(1_704_067_199_000_000_000));
    }

    /// The RTP timestamp is a 32-bit counter and a long-running stream wraps
    /// it. An unsigned subtraction would report ~13 hours of jump at 90 kHz.
    #[test]
    fn the_rtp_delta_wraps_rather_than_exploding() {
        let ntp_secs = 1_704_067_200u64 + NTP_TO_UNIX_SECS;
        let sr = RtspSenderReport::from_ntp(ntp_secs << 32, u32::MAX - 44_999)
            .expect("a real wallclock");

        // 90 000 ticks later, straight through the wrap point.
        let after = sr.to_unix_nanos(45_000, 90_000).expect("mapped");
        assert_eq!(
            after - sr.ntp_unix_nanos,
            1_000_000_000,
            "one second, not thirteen hours"
        );
    }

    /// A camera with an unset RTC reports the NTP epoch. Anchoring to it makes
    /// every PTS wrong in a way that looks authoritative, so it is refused —
    /// the relative fallback is at least honest about being relative.
    #[test]
    fn a_pre_unix_wallclock_is_refused_rather_than_saturated() {
        assert_eq!(RtspSenderReport::from_ntp(0, 0), None);
        assert_eq!(RtspSenderReport::from_ntp(1 << 32, 0), None);
        // The Unix epoch itself is the first acceptable instant.
        let epoch = RtspSenderReport::from_ntp(NTP_TO_UNIX_SECS << 32, 0).expect("1970 is fine");
        assert_eq!(epoch.ntp_unix_nanos, 0);
    }

    #[test]
    fn a_zero_clock_rate_maps_to_nothing() {
        let sr = RtspSenderReport::from_ntp((NTP_TO_UNIX_SECS + 1) << 32, 0).unwrap();
        assert_eq!(sr.to_unix_nanos(0, 0), None);
    }

    /// #206: the backoff doubles, stops at the ceiling, and never returns the
    /// ceiling itself — full jitter is what stops a rack of cameras behind one
    /// switch retrying in lockstep forever.
    #[test]
    fn the_backoff_doubles_caps_and_jitters() {
        let policy = RtspReconnect {
            max_retries: None,
            initial_backoff: Duration::from_millis(500),
            max_backoff: Duration::from_secs(30),
        };

        // The *bound* is what is deterministic; the draw inside it is not.
        for (attempt, cap_ms) in [(0u32, 500u64), (1, 1000), (2, 2000), (5, 16000)] {
            for _ in 0..64 {
                let d = policy.delay(attempt);
                assert!(
                    d < Duration::from_millis(cap_ms),
                    "attempt {attempt}: {d:?} must be under the {cap_ms}ms cap"
                );
            }
        }

        // Far past the ceiling, the cap holds rather than overflowing.
        for attempt in [10u32, 31, 40, u32::MAX] {
            assert!(
                policy.delay(attempt) < policy.max_backoff,
                "attempt {attempt}"
            );
        }

        // And it really varies — a fixed backoff would defeat the point.
        let draws: std::collections::HashSet<_> = (0..64).map(|_| policy.delay(5)).collect();
        assert!(
            draws.len() > 1,
            "full jitter must actually draw different values"
        );
    }

    #[test]
    fn the_retry_budget_is_honoured() {
        let forever = RtspReconnect::default();
        assert_eq!(forever.max_retries, None);
        assert!(forever.may_retry(0));
        assert!(forever.may_retry(1_000_000));

        let bounded = RtspReconnect {
            max_retries: Some(3),
            ..Default::default()
        };
        assert!(bounded.may_retry(0));
        assert!(bounded.may_retry(2));
        assert!(!bounded.may_retry(3), "the fourth attempt is refused");
    }

    /// A live source must survive a switch reboot. That is the default, and
    /// turning it off is the deliberate act.
    #[test]
    fn reconnection_is_on_by_default() {
        assert!(
            RtspConfig::default().reconnect.is_some(),
            "a camera feed that dies on a TCP reset is the bug #206 is about"
        );
        assert!(
            RtspSrc::new("rtsp://example/stream")
                .without_reconnect()
                .config()
                .reconnect
                .is_none()
        );
    }

    #[test]
    fn sdp_encoding_names_map_to_codecs() {
        // retina hands back `encoding_name()` lowercased, i.e. the SDP
        // spelling, so these are the strings that actually arrive.
        assert_eq!(video_codec_for("h264"), Some(VideoCodec::H264));
        assert_eq!(video_codec_for("h265"), Some(VideoCodec::H265));
        assert_eq!(video_codec_for("jpeg"), Some(VideoCodec::Mjpeg));
        assert_eq!(audio_codec_for("mpeg4-generic"), Some(AudioCodec::Aac));
        assert_eq!(audio_codec_for("opus"), Some(AudioCodec::Opus));
        assert_eq!(audio_codec_for("pcmu"), Some(AudioCodec::Pcmu));

        // A stream we cannot name stays undeclared rather than mislabelled.
        assert_eq!(video_codec_for("theora"), None);
        assert_eq!(audio_codec_for("speex"), None);
        assert_eq!(video_codec_for(""), None);
    }

    #[test]
    fn framesize_maps_to_its_media_section() {
        let sdp = b"v=0\r\n\
            o=- 0 0 IN IP4 10.0.0.1\r\n\
            s=Camera\r\n\
            m=video 0 RTP/AVP 96\r\n\
            a=rtpmap:96 H264/90000\r\n\
            a=framesize:96 1280-720\r\n\
            m=audio 0 RTP/AVP 97\r\n\
            a=rtpmap:97 mpeg4-generic/48000/2\r\n";
        assert_eq!(
            parse_sdp_framesizes(sdp),
            vec![Some((1280, 720)), None],
            "video section carries it, audio does not"
        );
    }

    #[test]
    fn framesize_outside_a_media_section_is_ignored() {
        let sdp = b"v=0\r\na=framesize:96 640-480\r\nm=video 0 RTP/AVP 96\r\n";
        assert_eq!(parse_sdp_framesizes(sdp), vec![None]);
    }

    #[test]
    fn malformed_framesizes_are_ignored() {
        for bad in [
            "a=framesize:96",           // no dimensions
            "a=framesize:96 1280x720",  // wrong separator
            "a=framesize:96 0-720",     // zero width
            "a=framesize:96 wide-tall", // not numbers
            "a=framesize:96 1280-",     // half a pair
        ] {
            let sdp = format!("m=video 0 RTP/AVP 96\r\n{bad}\r\n");
            assert_eq!(
                parse_sdp_framesizes(sdp.as_bytes()),
                vec![None],
                "accepted {bad:?}"
            );
        }
    }

    #[test]
    fn later_sections_do_not_inherit_earlier_framesizes() {
        let sdp = b"m=video 0 RTP/AVP 96\r\n\
            a=framesize:96 1920-1080\r\n\
            m=video 0 RTP/AVP 98\r\n\
            a=framesize:98 640-360\r\n\
            m=application 0 RTP/AVP 99\r\n";
        assert_eq!(
            parse_sdp_framesizes(sdp),
            vec![Some((1920, 1080)), Some((640, 360)), None]
        );
    }

    #[test]
    fn test_rtsp_src_builder() {
        let src = RtspSrc::new("rtsp://example.com/stream")
            .with_transport(RtspTransport::TcpInterleaved)
            .with_credentials("user", "pass")
            .with_user_agent("Test Agent")
            .with_timeout(Duration::from_secs(5))
            .video_only();

        assert_eq!(src.config().url, "rtsp://example.com/stream");
        assert!(matches!(
            src.config().transport,
            RtspTransport::TcpInterleaved
        ));
        assert!(src.config().credentials.is_some());
        assert_eq!(src.config().user_agent, "Test Agent");
        assert_eq!(src.config().connect_timeout, Duration::from_secs(5));
        assert!(matches!(
            src.config().stream_selection,
            StreamSelection::VideoOnly
        ));
    }

    #[test]
    fn test_rtsp_transport_conversion() {
        let tcp: retina::client::Transport = RtspTransport::TcpInterleaved.into();
        assert!(matches!(tcp, retina::client::Transport::Tcp(_)));

        let udp: retina::client::Transport = RtspTransport::Udp.into();
        assert!(matches!(udp, retina::client::Transport::Udp(_)));
    }

    #[test]
    fn test_stream_selection_default() {
        let selection = StreamSelection::default();
        assert!(matches!(selection, StreamSelection::All));
    }

    #[test]
    fn test_rtsp_frame_methods() {
        // We can't easily test RtspFrame without creating real buffers,
        // but we can test the type definitions compile correctly
        let _: fn(&RtspFrame) -> bool = RtspFrame::is_video;
        let _: fn(&RtspFrame) -> bool = RtspFrame::is_audio;
    }

    #[test]
    fn test_media_type_equality() {
        assert_eq!(MediaType::Video, MediaType::Video);
        assert_ne!(MediaType::Video, MediaType::Audio);
    }

    #[test]
    fn test_rtsp_stats_default() {
        let stats = RtspStats::default();
        assert_eq!(stats.video_frames, 0);
        assert_eq!(stats.audio_frames, 0);
        assert_eq!(stats.bytes_received, 0);
        assert!(stats.connected_at.is_none());
    }

    #[test]
    fn test_rtsp_config_default() {
        let config = RtspConfig::default();
        assert!(config.url.is_empty());
        assert!(matches!(config.transport, RtspTransport::TcpInterleaved));
        assert!(config.credentials.is_none());
        assert_eq!(config.connect_timeout, Duration::from_secs(10));
        assert_eq!(config.frame_format, RtspFrameFormat::AnnexB);
    }

    #[test]
    fn test_split_url_credentials() {
        let (url, creds) =
            split_url_credentials("rtsp://demo:secret@cam.example:5541/stream?profile=1").unwrap();
        assert_eq!(url.as_str(), "rtsp://cam.example:5541/stream?profile=1");
        let creds = creds.unwrap();
        assert_eq!(creds.username, "demo");
        assert_eq!(creds.password, "secret");

        // Username without password
        let (url, creds) = split_url_credentials("rtsp://demo@cam.example/stream").unwrap();
        assert_eq!(url.as_str(), "rtsp://cam.example/stream");
        assert_eq!(creds.unwrap().password, "");

        // No credentials at all
        let (url, creds) = split_url_credentials("rtsp://cam.example/stream").unwrap();
        assert_eq!(url.as_str(), "rtsp://cam.example/stream");
        assert!(creds.is_none());

        assert!(split_url_credentials("not a url").is_err());
    }

    #[test]
    fn test_frame_format_conversion() {
        let annexb: retina::codec::FrameFormat = RtspFrameFormat::AnnexB.into();
        assert_eq!(annexb, retina::codec::FrameFormat::SIMPLE);

        let prefixed: retina::codec::FrameFormat = RtspFrameFormat::LengthPrefixed.into();
        assert_eq!(prefixed, retina::codec::FrameFormat::MP4);
    }

    // ---- RtspStreamInfoHandle -------------------------------------------
    //
    // Driving a real session happens in `tests/rtsp_integration.rs` against
    // the test server in `tests/support/` (#209). These cover the pieces that
    // need no socket: the handle, the backoff arithmetic, the SR anchor.

    fn video_stream(dimensions: Option<(u32, u32)>) -> StreamInfo {
        StreamInfo {
            index: 0,
            media_type: MediaType::Video,
            codec: "h264".into(),
            clock_rate: 90_000,
            dimensions,
            channels: None,
            sample_rate: None,
            framerate: None,
            codec_data: None,
            sender_report: None,
        }
    }

    /// A report that comes after the session's first buffer does not move
    /// the timestamps onto the wallclock (#564): everything after it would
    /// have been some 56 years after everything before, with no `DISCONT`.
    /// A paced sink would wait decades for the next frame.
    #[test]
    fn a_report_after_the_first_buffer_leaves_the_timeline_relative() {
        let mut mapping = PtsMapping::default();
        let mut stream = video_stream(None);
        assert_eq!(
            mapping.map(0, Some(&stream), 90_000, 90_000),
            Some(1_000_000_000)
        );
        mapping.commit(mapping.mapped_on());

        let ntp_secs = 1_704_067_200u64 + NTP_TO_UNIX_SECS;
        stream.sender_report = RtspSenderReport::from_ntp(ntp_secs << 32, 90_000);
        assert_eq!(
            mapping.map(0, Some(&stream), 180_000, 90_000),
            Some(2_000_000_000),
            "still relative"
        );
    }

    /// A report there before the first buffer makes the session a wallclock;
    /// a second stream without its own report yet is dropped until it has
    /// one, not put decades before the first (#564).
    #[test]
    fn a_report_before_the_first_buffer_makes_the_session_a_wallclock() {
        let mut mapping = PtsMapping::default();
        let ntp_secs = 1_704_067_200u64 + NTP_TO_UNIX_SECS;
        let mut video = video_stream(None);
        video.sender_report = RtspSenderReport::from_ntp(ntp_secs << 32, 90_000);
        let mut audio = video_stream(None);
        audio.clock_rate = 48_000;

        assert_eq!(
            mapping.map(0, Some(&video), 180_000, 90_000),
            Some(1_704_067_201_000_000_000)
        );
        mapping.commit(mapping.mapped_on());
        assert_eq!(mapping.map(1, Some(&audio), 48_000, 48_000), None);
        audio.sender_report = RtspSenderReport::from_ntp(ntp_secs << 32, 0);
        assert_eq!(
            mapping.map(1, Some(&audio), 48_000, 48_000),
            Some(1_704_067_201_000_000_000)
        );
    }

    /// Frames that never left the source decide nothing (#564, before
    /// review): joining mid-GOP, the keyframe gate drops frames mapped
    /// before the first report, and the report that arrives before the
    /// first keyframe still makes the session a wallclock.
    #[test]
    fn a_frame_that_never_left_decides_nothing() {
        let mut mapping = PtsMapping::default();
        let mut stream = video_stream(None);
        assert_eq!(
            mapping.map(0, Some(&stream), 90_000, 90_000),
            Some(1_000_000_000),
            "mapped, then dropped by the gate"
        );
        let ntp_secs = 1_704_067_200u64 + NTP_TO_UNIX_SECS;
        stream.sender_report = RtspSenderReport::from_ntp(ntp_secs << 32, 90_000);
        assert_eq!(
            mapping.map(0, Some(&stream), 180_000, 90_000),
            Some(1_704_067_201_000_000_000)
        );
        mapping.commit(mapping.mapped_on());
        assert_eq!(mapping.timeline, Some(Timeline::Wallclock));
    }

    /// The timeline committed is the departing frame's own, not the last
    /// one mapped (#564, review 1017): a frame mapped before a report and
    /// leaving after a later frame was mapped on the wallclock keeps the
    /// session relative.
    #[test]
    fn the_frame_that_leaves_decides_not_the_last_mapped() {
        let mut mapping = PtsMapping::default();
        let mut stream = video_stream(None);
        assert!(mapping.map(0, Some(&stream), 90_000, 90_000).is_some());
        let first = mapping.mapped_on();
        let ntp_secs = 1_704_067_200u64 + NTP_TO_UNIX_SECS;
        stream.sender_report = RtspSenderReport::from_ntp(ntp_secs << 32, 90_000);
        assert!(mapping.map(0, Some(&stream), 180_000, 90_000).is_some());
        mapping.commit(first);
        assert_eq!(mapping.timeline, Some(Timeline::Relative));
    }

    /// A reconnect keeps the session's timeline (#564, before review). The
    /// new connection's streams have no report for a few seconds; deciding
    /// again would have made every wallclock session relative at its first
    /// reconnect, for good. Their frames wait for the report instead, and
    /// the report puts them back on the wallclock (#666).
    #[test]
    fn a_reconnect_keeps_the_timeline() {
        let mut mapping = PtsMapping::default();
        let ntp_secs = 1_704_067_200u64 + NTP_TO_UNIX_SECS;
        let mut video = video_stream(None);
        video.sender_report = RtspSenderReport::from_ntp(ntp_secs << 32, 90_000);
        assert!(mapping.map(0, Some(&video), 180_000, 90_000).is_some());
        mapping.commit(mapping.mapped_on());

        mapping.reconnected();
        let mut fresh = video_stream(None);
        assert_eq!(
            mapping.map(0, Some(&fresh), 90_000, 90_000),
            None,
            "no report yet on the new connection: dropped, not relative"
        );
        // The new connection's first report, dated ten seconds later, anchors
        // its new RTP origin: RTP 180_000 is one second after the report's.
        fresh.sender_report = RtspSenderReport::from_ntp((ntp_secs + 10) << 32, 90_000);
        assert_eq!(
            mapping.map(0, Some(&fresh), 180_000, 90_000),
            Some(1_704_067_211_000_000_000),
            "the new connection's report puts the stream back on the wallclock"
        );
    }

    fn handle_over(
        streams: Vec<StreamInfo>,
    ) -> (watch::Sender<Arc<Vec<StreamInfo>>>, RtspStreamInfoHandle) {
        let (tx, rx) = watch::channel(Arc::new(streams));
        (tx, RtspStreamInfoHandle { rx })
    }

    #[tokio::test]
    async fn dimensions_from_the_sdp_resolve_immediately() {
        let (_tx, handle) = handle_over(vec![video_stream(Some((1920, 1080)))]);
        assert_eq!(handle.wait_for_dimensions(0).await, Some((1920, 1080)));
        assert_eq!(handle.stream(0).unwrap().dimensions, Some((1920, 1080)));
    }

    #[tokio::test]
    async fn a_silent_sdp_resolves_once_the_sps_arrives() {
        let (tx, handle) = handle_over(vec![video_stream(None)]);

        // Nothing known yet: the wait must not resolve.
        assert!(handle.stream(0).unwrap().dimensions.is_none());
        let waiter = tokio::spawn(async move { handle.wait_for_dimensions(0).await });
        tokio::task::yield_now().await;
        assert!(!waiter.is_finished(), "resolved before any SPS arrived");

        // ...and does once the first in-band parameter set lands.
        tx.send_replace(Arc::new(vec![video_stream(Some((1280, 720)))]));
        assert_eq!(waiter.await.unwrap(), Some((1280, 720)));
    }

    #[tokio::test]
    async fn a_dead_session_does_not_leave_a_waiter_hanging() {
        let (tx, handle) = handle_over(vec![video_stream(None)]);
        let waiter = tokio::spawn(async move { handle.wait_for_dimensions(0).await });
        tokio::task::yield_now().await;

        drop(tx);
        assert_eq!(
            waiter.await.unwrap(),
            None,
            "a dropped session must end the wait, not stall it"
        );
    }

    #[tokio::test]
    async fn an_unknown_stream_index_gives_up_rather_than_waiting() {
        let (_tx, handle) = handle_over(vec![video_stream(None)]);
        assert_eq!(handle.wait_for_dimensions(7).await, None);
        assert!(handle.stream(7).is_none());
    }

    #[test]
    fn the_handle_snapshots_every_stream() {
        let (_tx, handle) = handle_over(vec![video_stream(Some((640, 480)))]);
        let streams = handle.streams();
        assert_eq!(streams.len(), 1);
        assert_eq!(streams[0].dimensions, Some((640, 480)));
    }
}
