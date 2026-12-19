//! RTP source and sink elements.
//!
//! Provides RTP (Real-time Transport Protocol) streaming over UDP.
//!
//! - [`RtpSrc`]: Receives RTP packets from a UDP socket and parses them
//! - [`RtpSink`]: Sends RTP packets over UDP
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::elements::{RtpSrc, RtpSink};
//!
//! // Receive RTP packets
//! let mut src = RtpSrc::bind("0.0.0.0:5004")?
//!     .with_payload_type(96);
//!
//! // Send RTP packets
//! let mut sink = RtpSink::connect("192.168.1.100:5004")?
//!     .with_ssrc(0x12345678)
//!     .with_payload_type(96);
//! ```

use crate::buffer::Buffer;
use crate::clock::ClockTime;
use crate::element::{ConsumeContext, ProduceContext, ProduceResult, Sink, Source};
use crate::elements::network::recv;
use crate::error::{Error, Result};
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::{BufferFlags, Metadata, RtpMeta};

use bytes::Bytes;
use rtp::packet::Packet;
use std::net::{SocketAddr, ToSocketAddrs, UdpSocket};
use std::time::Duration;
use webrtc_util::marshal::{Marshal, MarshalSize, Unmarshal};

/// Maximum RTP packet size (UDP MTU).
const MAX_RTP_PACKET_SIZE: usize = 1500;

/// An RTP packet's header (RFC 3550 §5.1) read in place, and where its
/// payload lies: after the CSRC list and any header extension, before any
/// padding. `None` when the packet is too short for what its header says.
/// What `rtp::packet::Packet::unmarshal` accepts, without copying the
/// payload into a `Bytes` (it does not check the version either).
fn rtp_header(data: &[u8]) -> Option<(RtpMeta, std::ops::Range<usize>)> {
    let fixed: &[u8; 12] = data.get(..12)?.try_into().ok()?;
    let padding = fixed[0] & 0x20 != 0;
    let extension = fixed[0] & 0x10 != 0;
    let csrc_count = usize::from(fixed[0] & 0x0f);
    let meta = RtpMeta {
        seq: u16::from_be_bytes([fixed[2], fixed[3]]),
        ts: u32::from_be_bytes([fixed[4], fixed[5], fixed[6], fixed[7]]),
        ssrc: u32::from_be_bytes([fixed[8], fixed[9], fixed[10], fixed[11]]),
        pt: fixed[1] & 0x7f,
        marker: fixed[1] & 0x80 != 0,
    };
    let mut start = 12 + 4 * csrc_count;
    if extension {
        let ext = data.get(start..start + 4)?;
        start += 4 + 4 * usize::from(u16::from_be_bytes([ext[2], ext[3]]));
    }
    let mut end = data.len();
    if start > end {
        return None;
    }
    if padding {
        let pad = usize::from(*data.last()?);
        if start == end || pad > end - start {
            return None;
        }
        end -= pad;
    }
    Some((meta, start..end))
}

// ============================================================================
// RtpSrc
// ============================================================================

/// An RTP source that receives and parses RTP packets from UDP.
///
/// This element receives UDP datagrams, parses them as RTP packets, and outputs
/// the RTP payload as buffers with RTP metadata attached.
///
/// # Features
///
/// - Parses RTP headers and extracts sequence number, timestamp, SSRC, etc.
/// - Attaches RTP metadata to output buffers
/// - Optional payload type filtering
/// - Optional SSRC filtering
/// - Tracks packet statistics (received, dropped, reordered)
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::RtpSrc;
///
/// let mut src = RtpSrc::bind("0.0.0.0:5004")?
///     .with_payload_type(96)  // Only accept H.264 packets
///     .with_clock_rate(90000);
///
/// // Each buffer contains the RTP payload with RtpMeta attached
/// while let Some(buffer) = src.produce()? {
///     let rtp = buffer.metadata().rtp.unwrap();
///     println!("seq={} ts={} marker={}", rtp.seq, rtp.ts, rtp.marker);
/// }
/// ```
pub struct RtpSrc {
    name: String,
    socket: UdpSocket,
    buffer_size: usize,
    sequence: u64,
    last_sender: Option<SocketAddr>,

    // RTP configuration
    payload_type: Option<u8>,
    ssrc_filter: Option<u32>,
    clock_rate: u32,

    // Statistics
    stats: RtpSrcStats,

    // Arena for output buffers
    output: OutputArena,
}

/// Statistics for RtpSrc.
#[derive(Debug, Clone, Default)]
pub struct RtpSrcStats {
    /// Total packets received.
    pub packets_received: u64,
    /// Datagrams dropped because they did not parse as RTP.
    pub packets_dropped: u64,
    /// RTP packets lost because no output slot was free, like any other RTP
    /// loss. `AsyncRtpSrc` only: `RtpSrc` reads nothing while every slot is
    /// held, and the datagrams wait in the socket (#655: they used to be
    /// counted in `packets_dropped`).
    pub packets_no_slot: u64,
    /// Packets filtered out (wrong PT or SSRC).
    pub packets_filtered: u64,
    /// Total bytes received (payload only).
    pub bytes_received: u64,
    /// Last RTP sequence number seen.
    pub last_rtp_seq: u16,
    /// Last SSRC seen.
    pub last_ssrc: u32,
}

impl RtpSrc {
    /// Create a new RTP source bound to the given address.
    pub fn bind<A: ToSocketAddrs>(addr: A) -> Result<Self> {
        let socket = UdpSocket::bind(&addr)?;
        let local_addr = socket.local_addr()?;
        // Never a receive that waits for ever (#572).
        socket.set_read_timeout(Some(recv::RECV_POLL))?;

        Ok(Self {
            name: format!("rtpsrc-{}", local_addr),
            socket,
            buffer_size: MAX_RTP_PACKET_SIZE,
            sequence: 0,
            last_sender: None,
            payload_type: None,
            ssrc_filter: None,
            clock_rate: 90000, // Default video clock rate
            stats: RtpSrcStats::default(),
            output: OutputArena::new(defaults::RTP_PACKET_SLOT_COUNT)
                .with_min_slot_size(MAX_RTP_PACKET_SIZE),
        })
    }

    /// Set expected payload type (filters out other types).
    pub fn with_payload_type(mut self, pt: u8) -> Self {
        self.payload_type = Some(pt);
        self
    }

    /// Set expected SSRC (filters out other sources).
    pub fn with_ssrc(mut self, ssrc: u32) -> Self {
        self.ssrc_filter = Some(ssrc);
        self
    }

    /// Set the RTP clock rate (for timestamp conversion).
    pub fn with_clock_rate(mut self, rate: u32) -> Self {
        self.clock_rate = rate;
        self
    }

    /// Set the receive buffer size.
    pub fn with_buffer_size(mut self, size: usize) -> Self {
        self.buffer_size = size;
        self
    }

    /// Set a custom name for this source.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// How long one `produce` waits for a packet before answering
    /// `WouldBlock`: 100 ms by default, and never longer, so `stop()` and
    /// `abort()` take effect within it. A longer `timeout` is capped at
    /// 100 ms (#640: it used to be the wait, and so how long `stop()`
    /// could take).
    pub fn with_read_timeout(self, timeout: Duration) -> Result<Self> {
        self.socket
            .set_read_timeout(Some(recv::slice_for(timeout)))?;
        Ok(self)
    }

    /// Enable or disable non-blocking mode.
    pub fn set_nonblocking(self, nonblocking: bool) -> Result<Self> {
        self.socket.set_nonblocking(nonblocking)?;
        Ok(self)
    }

    /// Get the local address this socket is bound to.
    pub fn local_addr(&self) -> Result<SocketAddr> {
        Ok(self.socket.local_addr()?)
    }

    /// Get the address of the last sender.
    pub fn last_sender(&self) -> Option<SocketAddr> {
        self.last_sender
    }

    /// Get current statistics.
    pub fn stats(&self) -> &RtpSrcStats {
        &self.stats
    }

    /// Join a multicast group for receiving RTP.
    pub fn join_multicast_v4(
        self,
        multiaddr: std::net::Ipv4Addr,
        interface: std::net::Ipv4Addr,
    ) -> Result<Self> {
        self.socket.join_multicast_v4(&multiaddr, &interface)?;
        Ok(self)
    }

    /// Parse an RTP packet from raw bytes.
    /// Read a received packet's header in place, filter it, and say where
    /// its payload lies. `None` drops it: filtered out, or malformed. A
    /// malformed packet used to be an `Err`, which ended the run (#191: one
    /// corrupt datagram must not kill a live stream).
    fn accept_packet(&mut self, data: &[u8]) -> Option<(RtpMeta, std::ops::Range<usize>)> {
        let Some((meta, payload)) = rtp_header(data) else {
            self.stats.packets_dropped += 1;
            warn_not_rtp(&self.name, self.stats.packets_dropped, "malformed header");
            return None;
        };
        if self.payload_type.is_some_and(|pt| meta.pt != pt)
            || self.ssrc_filter.is_some_and(|ssrc| meta.ssrc != ssrc)
        {
            self.stats.packets_filtered += 1;
            return None;
        }
        self.stats.last_rtp_seq = meta.seq;
        self.stats.last_ssrc = meta.ssrc;
        Some((meta, payload))
    }
}

impl Source for RtpSrc {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        // The datagram is received straight into the slot it leaves in, and
        // the payload is the part of it after the header: no `Vec` per packet
        // and no copy (#572). With no slot free, nothing is read, and the
        // datagrams wait in the socket.
        let Some(mut slot) = self.output.try_acquire(self.buffer_size, "rtpsrc")? else {
            return Ok(ProduceResult::WouldBlock);
        };
        let (n, sender) = match self
            .socket
            .recv_from(&mut slot.data_mut()[..self.buffer_size])
        {
            Ok(result) => result,
            Err(ref e) if recv::nothing_yet(e) => return Ok(ProduceResult::WouldBlock),
            Err(e) => return Err(Error::Io(e)),
        };

        self.last_sender = Some(sender);
        self.stats.packets_received += 1;

        let Some((rtp_meta, payload)) = self.accept_packet(&slot.data()[..n]) else {
            return Ok(ProduceResult::WouldBlock);
        };
        self.stats.bytes_received += payload.len() as u64;

        let handle =
            crate::buffer::MemoryHandle::with_len(slot, n).slice(payload.start, payload.len());

        // Build metadata
        let seq = self.sequence;
        self.sequence += 1;

        let pts = rtp_meta.timestamp_to_clock(self.clock_rate);
        let mut flags = BufferFlags::NONE;
        if rtp_meta.marker {
            // Marker typically indicates frame boundary
            flags = flags.insert(BufferFlags::SYNC_POINT);
        }

        let metadata = Metadata::new()
            .with_sequence(seq)
            .with_pts(pts)
            .with_rtp(rtp_meta)
            .with_flags(flags);

        Ok(ProduceResult::OwnBuffer(Buffer::new(handle, metadata)))
    }

    fn name(&self) -> &str {
        &self.name
    }
}

// ============================================================================
// RtpSink
// ============================================================================

/// An RTP sink that sends RTP packets over UDP.
///
/// This element takes buffers and wraps them in RTP packets for transmission.
/// If the buffer has RTP metadata, those values are used; otherwise the sink
/// generates sequence numbers and timestamps.
///
/// # Features
///
/// - Builds RTP packets from buffer payload
/// - Uses existing RTP metadata if present, or generates new values
/// - Configurable SSRC, payload type, and clock rate
/// - Tracks packet statistics
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::RtpSink;
///
/// let mut sink = RtpSink::connect("192.168.1.100:5004")?
///     .with_ssrc(0x12345678)
///     .with_payload_type(96)
///     .with_clock_rate(90000);
///
/// // Send buffers as RTP packets
/// sink.consume(buffer)?;
/// ```
pub struct RtpSink {
    name: String,
    socket: UdpSocket,
    destination: SocketAddr,

    // RTP configuration
    ssrc: u32,
    payload_type: u8,
    clock_rate: u32,

    // Sequence/timestamp generation
    next_seq: u16,
    base_timestamp: u32,
    last_pts: ClockTime,

    // Statistics
    stats: RtpSinkStats,
}

/// Statistics for RtpSink.
#[derive(Debug, Clone, Default)]
pub struct RtpSinkStats {
    /// Total packets sent.
    pub packets_sent: u64,
    /// Total bytes sent (payload only).
    pub bytes_sent: u64,
    /// Packets that failed to send.
    pub packets_failed: u64,
}

impl RtpSink {
    /// Create a new RTP sink connected to the given address.
    pub fn connect<A: ToSocketAddrs>(addr: A) -> Result<Self> {
        let addr = addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| Error::Config("invalid address".into()))?;

        let socket = UdpSocket::bind("0.0.0.0:0")?;
        let local_addr = socket.local_addr()?;

        // Generate random SSRC
        let ssrc = rand_ssrc();

        Ok(Self {
            name: format!("rtpsink-{}->{}", local_addr, addr),
            socket,
            destination: addr,
            ssrc,
            payload_type: 96, // Dynamic payload type
            clock_rate: 90000,
            next_seq: rand_seq(),
            base_timestamp: rand_timestamp(),
            last_pts: ClockTime::ZERO,
            stats: RtpSinkStats::default(),
        })
    }

    /// Set the SSRC for outgoing packets.
    pub fn with_ssrc(mut self, ssrc: u32) -> Self {
        self.ssrc = ssrc;
        self
    }

    /// Set the payload type for outgoing packets.
    pub fn with_payload_type(mut self, pt: u8) -> Self {
        self.payload_type = pt;
        self
    }

    /// Set the RTP clock rate (for timestamp calculation).
    pub fn with_clock_rate(mut self, rate: u32) -> Self {
        self.clock_rate = rate;
        self
    }

    /// Set a custom name for this sink.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Set initial sequence number.
    pub fn with_initial_seq(mut self, seq: u16) -> Self {
        self.next_seq = seq;
        self
    }

    /// Get current statistics.
    pub fn stats(&self) -> &RtpSinkStats {
        &self.stats
    }

    /// Get the local address.
    pub fn local_addr(&self) -> Result<SocketAddr> {
        Ok(self.socket.local_addr()?)
    }

    /// Get the destination address.
    pub fn destination(&self) -> SocketAddr {
        self.destination
    }

    /// Calculate RTP timestamp from PTS.
    fn pts_to_rtp_timestamp(&self, pts: ClockTime) -> u32 {
        if pts.is_none() {
            return self.base_timestamp;
        }
        let rtp_ts = RtpMeta::clock_to_timestamp(pts, self.clock_rate);
        self.base_timestamp.wrapping_add(rtp_ts)
    }
}

impl Sink for RtpSink {
    fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
        let metadata = ctx.metadata();
        let payload = ctx.input();

        // Prefer the packetizer's own header fields (#218). Only it knows
        // which packet is the last of an access unit and which timestamp the
        // whole unit shares; `ssrc` and `pt` stay this sink's, because they
        // are transport identity rather than packetization. The fallback below
        // is for a buffer that was never packetized here — it invents one
        // sequence number per *buffer* and reads the marker from
        // `is_keyframe()`, which is a different question and wrong for
        // anything fragmented.
        let (seq, ts, marker) = if let Some(rtp) = &metadata.rtp {
            (rtp.seq, rtp.ts, rtp.marker)
        } else {
            let seq = self.next_seq;
            self.next_seq = self.next_seq.wrapping_add(1);

            let ts = self.pts_to_rtp_timestamp(metadata.pts);
            let marker = metadata.flags.is_keyframe();

            (seq, ts, marker)
        };

        // Build RTP packet
        let packet = Packet {
            header: rtp::header::Header {
                version: 2,
                padding: false,
                extension: false,
                marker,
                payload_type: self.payload_type,
                sequence_number: seq,
                timestamp: ts,
                ssrc: self.ssrc,
                csrc: vec![],
                extension_profile: 0,
                extensions: vec![],
                extensions_padding: 0,
            },
            payload: Bytes::copy_from_slice(payload),
        };

        // Serialize and send
        let mut buf = vec![0u8; packet.marshal_size()];
        if let Err(e) = packet.marshal_to(&mut buf) {
            self.stats.packets_failed += 1;
            return Err(Error::Element(format!("RTP marshal error: {}", e)));
        }

        match self.socket.send_to(&buf, self.destination) {
            Ok(_) => {
                self.stats.packets_sent += 1;
                self.stats.bytes_sent += payload.len() as u64;
                self.last_pts = metadata.pts;
                Ok(())
            }
            Err(e) => {
                self.stats.packets_failed += 1;
                Err(Error::Io(e))
            }
        }
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Warn of a datagram that is not RTP, at a falling rate: the first, the
/// second, the fourth… of them. `count` is the datagrams that were not RTP
/// (`packets_dropped`) and nothing else, so which of them warn depends on
/// them alone (#655).
fn warn_not_rtp(name: &str, count: u64, why: impl std::fmt::Display) {
    if count.is_power_of_two() {
        tracing::warn!("{name}: dropping a datagram that is not RTP ({why}, {count} dropped)");
    }
}

// ============================================================================
// Async variants
// ============================================================================

/// Async RTP source for use with async runtimes.
pub struct AsyncRtpSrc {
    name: String,
    socket: tokio::net::UdpSocket,
    buffer_size: usize,
    sequence: u64,
    last_sender: Option<SocketAddr>,

    // RTP configuration
    payload_type: Option<u8>,
    ssrc_filter: Option<u32>,
    clock_rate: u32,

    // Statistics
    stats: RtpSrcStats,

    // Arena for output buffers
    output: OutputArena,
}

impl AsyncRtpSrc {
    /// Create a new async RTP source bound to the given address.
    pub async fn bind<A: ToSocketAddrs>(addr: A) -> Result<Self> {
        let addr = addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| Error::Config("invalid address".into()))?;

        let socket = tokio::net::UdpSocket::bind(addr).await?;
        let local_addr = socket.local_addr()?;

        Ok(Self {
            name: format!("async-rtpsrc-{}", local_addr),
            socket,
            buffer_size: MAX_RTP_PACKET_SIZE,
            sequence: 0,
            last_sender: None,
            payload_type: None,
            ssrc_filter: None,
            clock_rate: 90000,
            stats: RtpSrcStats::default(),
            output: OutputArena::new(defaults::RTP_PACKET_SLOT_COUNT)
                .with_min_slot_size(MAX_RTP_PACKET_SIZE),
        })
    }

    /// Set expected payload type.
    pub fn with_payload_type(mut self, pt: u8) -> Self {
        self.payload_type = Some(pt);
        self
    }

    /// Set expected SSRC.
    pub fn with_ssrc(mut self, ssrc: u32) -> Self {
        self.ssrc_filter = Some(ssrc);
        self
    }

    /// Set the RTP clock rate.
    pub fn with_clock_rate(mut self, rate: u32) -> Self {
        self.clock_rate = rate;
        self
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Get the local address.
    pub fn local_addr(&self) -> Result<SocketAddr> {
        Ok(self.socket.local_addr()?)
    }

    /// Get current statistics.
    pub fn stats(&self) -> &RtpSrcStats {
        &self.stats
    }

    /// Receive an RTP packet asynchronously.
    ///
    /// `Ok(None)` is a datagram that gave no buffer: filtered out by payload
    /// type or SSRC (`packets_filtered`), not RTP at all (`packets_dropped`),
    /// or with no output slot free (`packets_no_slot`), each counted in
    /// [`stats`](Self::stats). None ends the stream (#561).
    pub async fn recv(&mut self) -> Result<Option<Buffer>> {
        let mut recv_buf = vec![0u8; self.buffer_size];

        let (n, sender) = self.socket.recv_from(&mut recv_buf).await?;
        self.last_sender = Some(sender);
        self.stats.packets_received += 1;

        // Parse RTP packet
        let mut buf = &recv_buf[..n];
        let packet = match Packet::unmarshal(&mut buf) {
            Ok(p) => p,
            Err(e) => {
                self.stats.packets_dropped += 1;
                warn_not_rtp(&self.name, self.stats.packets_dropped, e);
                return Ok(None);
            }
        };

        // Filter by payload type
        if let Some(expected_pt) = self.payload_type
            && packet.header.payload_type != expected_pt
        {
            self.stats.packets_filtered += 1;
            return Ok(None);
        }

        // Filter by SSRC
        if let Some(expected_ssrc) = self.ssrc_filter
            && packet.header.ssrc != expected_ssrc
        {
            self.stats.packets_filtered += 1;
            return Ok(None);
        }

        // Update stats
        self.stats.last_rtp_seq = packet.header.sequence_number;
        self.stats.last_ssrc = packet.header.ssrc;

        // Create RTP metadata
        let rtp_meta = RtpMeta {
            seq: packet.header.sequence_number,
            ts: packet.header.timestamp,
            ssrc: packet.header.ssrc,
            pt: packet.header.payload_type,
            marker: packet.header.marker,
        };

        // Create output buffer
        let payload = packet.payload;
        let payload_len = payload.len();
        self.stats.bytes_received += payload_len as u64;

        // `None` here means no output slot was free — the datagram is lost, the
        // same as any other RTP loss, and the stream recovers. Dying would not.
        let Some(mut slot) = self.output.try_acquire(payload_len, "asyncrtpsrc")? else {
            self.stats.packets_no_slot += 1;
            return Ok(None);
        };
        slot.data_mut()[..payload_len].copy_from_slice(payload.as_ref());

        let handle = crate::buffer::MemoryHandle::with_len(slot, payload_len);

        let seq = self.sequence;
        self.sequence += 1;

        let pts = rtp_meta.timestamp_to_clock(self.clock_rate);
        let mut flags = BufferFlags::NONE;
        if rtp_meta.marker {
            flags = flags.insert(BufferFlags::SYNC_POINT);
        }

        let metadata = Metadata::new()
            .with_sequence(seq)
            .with_pts(pts)
            .with_rtp(rtp_meta)
            .with_flags(flags);

        Ok(Some(Buffer::new(handle, metadata)))
    }
}

/// Async RTP sink for use with async runtimes.
pub struct AsyncRtpSink {
    name: String,
    socket: tokio::net::UdpSocket,
    destination: SocketAddr,

    // RTP configuration
    ssrc: u32,
    payload_type: u8,
    clock_rate: u32,

    // Sequence/timestamp generation
    next_seq: u16,
    base_timestamp: u32,

    // Statistics
    stats: RtpSinkStats,
}

impl AsyncRtpSink {
    /// Create a new async RTP sink connected to the given address.
    pub async fn connect<A: ToSocketAddrs>(addr: A) -> Result<Self> {
        let addr = addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| Error::Config("invalid address".into()))?;

        let socket = tokio::net::UdpSocket::bind("0.0.0.0:0").await?;
        let local_addr = socket.local_addr()?;

        let ssrc = rand_ssrc();

        Ok(Self {
            name: format!("async-rtpsink-{}->{}", local_addr, addr),
            socket,
            destination: addr,
            ssrc,
            payload_type: 96,
            clock_rate: 90000,
            next_seq: rand_seq(),
            base_timestamp: rand_timestamp(),
            stats: RtpSinkStats::default(),
        })
    }

    /// Set the SSRC.
    pub fn with_ssrc(mut self, ssrc: u32) -> Self {
        self.ssrc = ssrc;
        self
    }

    /// Set the payload type.
    pub fn with_payload_type(mut self, pt: u8) -> Self {
        self.payload_type = pt;
        self
    }

    /// Set the clock rate.
    pub fn with_clock_rate(mut self, rate: u32) -> Self {
        self.clock_rate = rate;
        self
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Get the local address.
    pub fn local_addr(&self) -> Result<SocketAddr> {
        Ok(self.socket.local_addr()?)
    }

    /// Get current statistics.
    pub fn stats(&self) -> &RtpSinkStats {
        &self.stats
    }

    /// Send a buffer as an RTP packet.
    pub async fn send(&mut self, buffer: Buffer) -> Result<()> {
        let metadata = buffer.metadata();
        let payload = buffer.as_bytes();

        let (seq, ts, marker) = if let Some(rtp) = &metadata.rtp {
            (rtp.seq, rtp.ts, rtp.marker)
        } else {
            let seq = self.next_seq;
            self.next_seq = self.next_seq.wrapping_add(1);

            let ts = if metadata.pts.is_some() {
                let rtp_ts = RtpMeta::clock_to_timestamp(metadata.pts, self.clock_rate);
                self.base_timestamp.wrapping_add(rtp_ts)
            } else {
                self.base_timestamp
            };
            let marker = metadata.flags.is_keyframe();

            (seq, ts, marker)
        };

        let packet = Packet {
            header: rtp::header::Header {
                version: 2,
                padding: false,
                extension: false,
                marker,
                payload_type: self.payload_type,
                sequence_number: seq,
                timestamp: ts,
                ssrc: self.ssrc,
                csrc: vec![],
                extension_profile: 0,
                extensions: vec![],
                extensions_padding: 0,
            },
            payload: Bytes::copy_from_slice(payload),
        };

        let mut buf = vec![0u8; packet.marshal_size()];
        if let Err(e) = packet.marshal_to(&mut buf) {
            self.stats.packets_failed += 1;
            return Err(Error::Element(format!("RTP marshal error: {}", e)));
        }

        match self.socket.send_to(&buf, self.destination).await {
            Ok(_) => {
                self.stats.packets_sent += 1;
                self.stats.bytes_sent += payload.len() as u64;
                Ok(())
            }
            Err(e) => {
                self.stats.packets_failed += 1;
                Err(Error::Io(e))
            }
        }
    }
}

impl crate::element::AsyncSink for AsyncRtpSink {
    async fn consume(&mut self, ctx: &ConsumeContext<'_>) -> Result<()> {
        self.send(ctx.buffer().clone()).await
    }

    fn name(&self) -> &str {
        &self.name
    }
}

// ============================================================================
// Helper functions
// ============================================================================

/// Generate a random SSRC.
fn rand_ssrc() -> u32 {
    // Use a simple hash of current time as pseudo-random
    use std::time::SystemTime;
    let now = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default();
    let seed = now.as_nanos() as u64;
    // Simple xorshift
    let mut x = seed;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    x as u32
}

/// Generate a random initial sequence number.
fn rand_seq() -> u16 {
    (rand_ssrc() & 0xFFFF) as u16
}

/// Generate a random initial timestamp.
fn rand_timestamp() -> u32 {
    rand_ssrc()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::element::{ConsumeContext, ProduceContext, ProduceResult, Sink, Source};
    use crate::memory::SharedArena;
    use std::sync::OnceLock;
    use std::thread;
    use std::time::Duration;

    fn test_arena() -> &'static SharedArena {
        static ARENA: OnceLock<SharedArena> = OnceLock::new();
        ARENA.get_or_init(|| SharedArena::new(MAX_RTP_PACKET_SIZE, 64).unwrap())
    }

    /// Produce until a buffer comes: one `produce` waits at most the poll.
    fn produce_own_buffer(src: &mut RtpSrc) -> Buffer {
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        loop {
            let mut ctx = ProduceContext::without_buffer();
            match src.produce(&mut ctx).unwrap() {
                ProduceResult::OwnBuffer(buffer) => return buffer,
                ProduceResult::WouldBlock if std::time::Instant::now() < deadline => {}
                other => panic!("expected OwnBuffer, got {other:?}"),
            }
        }
    }

    fn make_buffer(data: &[u8]) -> Buffer {
        let mut slot = test_arena().acquire().unwrap();
        slot.data_mut()[..data.len()].copy_from_slice(data);
        let handle = crate::buffer::MemoryHandle::with_len(slot, data.len());
        Buffer::new(handle, Metadata::default())
    }

    #[test]
    fn test_rtp_src_creation() {
        let src = RtpSrc::bind("127.0.0.1:0").unwrap();
        assert!(src.name.contains("rtpsrc"));
        assert!(src.local_addr().is_ok());
    }

    #[test]
    fn test_rtp_sink_creation() {
        let sink = RtpSink::connect("127.0.0.1:9999").unwrap();
        assert!(sink.name.contains("rtpsink"));
        assert_eq!(sink.destination.port(), 9999);
    }

    #[test]
    fn test_rtp_sink_configuration() {
        let sink = RtpSink::connect("127.0.0.1:5004")
            .unwrap()
            .with_ssrc(0x12345678)
            .with_payload_type(96)
            .with_clock_rate(90000);

        assert_eq!(sink.ssrc, 0x12345678);
        assert_eq!(sink.payload_type, 96);
        assert_eq!(sink.clock_rate, 90000);
    }

    #[test]
    fn test_rtp_roundtrip() {
        // Create receiver
        let mut src = RtpSrc::bind("127.0.0.1:0").unwrap();
        let recv_addr = src.local_addr().unwrap();

        // Spawn sender thread
        let handle = thread::spawn(move || {
            let mut sink = RtpSink::connect(recv_addr)
                .unwrap()
                .with_ssrc(0xABCDEF01)
                .with_payload_type(96);

            // Create test buffer
            let buffer = make_buffer(b"hello");

            sink.consume(&ConsumeContext::new(&buffer)).unwrap();
        });

        // Receive and verify
        let buffer = produce_own_buffer(&mut src);
        assert_eq!(buffer.as_bytes(), b"hello");

        // Check RTP metadata
        let rtp = buffer.metadata().rtp.unwrap();
        assert_eq!(rtp.ssrc, 0xABCDEF01);
        assert_eq!(rtp.pt, 96);

        // Check stats
        assert_eq!(src.stats().packets_received, 1);
        assert_eq!(src.stats().bytes_received, 5);

        handle.join().unwrap();
    }

    /// `rtp_header` reads what `rtp::packet::Packet::unmarshal` reads, in
    /// place: CSRCs, a header extension and padding move the payload, and a
    /// packet too short for what its header says is refused by both.
    #[test]
    fn the_header_is_read_where_the_crate_reads_it() {
        let packets: Vec<Vec<u8>> = vec![
            // plain, marker, PT 96
            [
                &[0x80, 0xE0, 0, 7, 0, 0, 1, 0, 0xAB, 0xCD, 0xEF, 1][..],
                b"payload",
            ]
            .concat(),
            // two CSRCs
            [
                &[0x82, 0x60, 1, 2, 0, 0, 0, 9, 0, 0, 0, 5][..],
                &[0u8; 8],
                b"after-csrc",
            ]
            .concat(),
            // a one-word extension (one-byte profile)
            [
                &[0x90, 0x60, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1][..],
                &[0xBE, 0xDE, 0, 1, 0x10, 0xAA, 0, 0],
                b"ext",
            ]
            .concat(),
            // three bytes of padding
            [
                &[0xA0, 0x60, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1][..],
                b"pad",
                &[0, 0, 3],
            ]
            .concat(),
        ];
        // malformed: short, CSRCs past the end, padding longer than the payload
        let malformed: Vec<Vec<u8>> = vec![
            vec![0x80, 0x60, 0, 1],
            vec![0x8F, 0x60, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
            [&[0xA0, 0x60, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1][..], &[1, 9]].concat(),
        ];
        for data in &packets {
            let crate_packet = Packet::unmarshal(&mut &data[..]).unwrap();
            let (meta, payload) = rtp_header(data).unwrap();
            assert_eq!(&data[payload], &crate_packet.payload[..]);
            assert_eq!(meta.seq, crate_packet.header.sequence_number);
            assert_eq!(meta.ts, crate_packet.header.timestamp);
            assert_eq!(meta.ssrc, crate_packet.header.ssrc);
            assert_eq!(meta.pt, crate_packet.header.payload_type);
            assert_eq!(meta.marker, crate_packet.header.marker);
        }
        for data in &malformed {
            assert!(Packet::unmarshal(&mut &data[..]).is_err(), "{data:?}");
            assert!(rtp_header(data).is_none(), "{data:?}");
        }
    }

    /// One corrupt datagram is dropped and counted. It used to be an `Err`,
    /// which ends the run.
    #[test]
    fn a_corrupt_datagram_is_dropped_not_fatal() {
        let mut src = RtpSrc::bind("127.0.0.1:0").unwrap();
        let addr = src.local_addr().unwrap();
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        socket.send_to(&[0x80, 0x60], addr).unwrap();

        // Each `produce` waits 100 ms at most, so it may come back before
        // the datagram has been read (review 1109): ask until it is.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while src.stats().packets_dropped == 0 && std::time::Instant::now() < deadline {
            let mut ctx = ProduceContext::without_buffer();
            assert!(matches!(
                src.produce(&mut ctx),
                Ok(ProduceResult::WouldBlock)
            ));
        }
        assert_eq!(src.stats().packets_dropped, 1);

        let mut sink = RtpSink::connect(addr).unwrap().with_payload_type(96);
        sink.consume(&ConsumeContext::new(&make_buffer(b"fine")))
            .unwrap();
        assert_eq!(produce_own_buffer(&mut src).as_bytes(), b"fine");
    }

    /// With nobody sending, `produce` comes back by itself (#572).
    #[test]
    fn an_idle_rtpsrc_comes_back() {
        let mut src = RtpSrc::bind("127.0.0.1:0").unwrap();
        let started = std::time::Instant::now();
        let mut ctx = ProduceContext::without_buffer();
        assert!(matches!(
            src.produce(&mut ctx),
            Ok(ProduceResult::WouldBlock)
        ));
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    /// A long read timeout no longer makes one `produce` wait that long: the
    /// wait is capped at the poll, so `stop()` reaches an idle source (#640).
    #[test]
    fn an_idle_rtpsrc_with_a_long_read_timeout_comes_back() {
        let mut src = RtpSrc::bind("127.0.0.1:0")
            .unwrap()
            .with_read_timeout(Duration::from_secs(30))
            .unwrap();
        let started = std::time::Instant::now();
        let mut ctx = ProduceContext::without_buffer();
        assert!(matches!(
            src.produce(&mut ctx),
            Ok(ProduceResult::WouldBlock)
        ));
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn test_rtp_src_filtering() {
        // Create receiver with PT filter
        let mut src = RtpSrc::bind("127.0.0.1:0")
            .unwrap()
            .with_payload_type(96)
            .with_read_timeout(Duration::from_millis(100))
            .unwrap()
            .set_nonblocking(true)
            .unwrap();
        let recv_addr = src.local_addr().unwrap();

        // Send packet with wrong PT
        let handle = thread::spawn(move || {
            let mut sink = RtpSink::connect(recv_addr).unwrap().with_payload_type(97); // Wrong PT

            let buffer = make_buffer(b"test");

            sink.consume(&ConsumeContext::new(&buffer)).unwrap();
        });

        handle.join().unwrap();

        // Small delay to allow packet to arrive
        thread::sleep(Duration::from_millis(50));

        // Should be filtered out
        let mut ctx = ProduceContext::without_buffer();
        let result = src.produce(&mut ctx);
        assert!(matches!(result, Ok(ProduceResult::WouldBlock)));
    }

    #[tokio::test]
    async fn test_async_rtp_roundtrip() {
        let mut src = AsyncRtpSrc::bind("127.0.0.1:0").await.unwrap();
        let recv_addr = src.local_addr().unwrap();

        let sender = tokio::spawn(async move {
            let mut sink = AsyncRtpSink::connect(recv_addr)
                .await
                .unwrap()
                .with_ssrc(0x87654321)
                .with_payload_type(111);

            let buffer = make_buffer(b"async test");

            sink.send(buffer).await.unwrap();
        });

        // Use tokio timeout
        let result = tokio::time::timeout(Duration::from_secs(2), src.recv()).await;

        assert!(result.is_ok());
        let buffer = result.unwrap().unwrap().unwrap();
        assert_eq!(buffer.as_bytes(), b"async test");

        let rtp = buffer.metadata().rtp.unwrap();
        assert_eq!(rtp.ssrc, 0x87654321);
        assert_eq!(rtp.pt, 111);

        sender.await.unwrap();
    }

    /// A datagram that is not RTP gives no buffer and is counted; the
    /// receiver goes on to the next (#561). It used to be an `Err`.
    #[tokio::test]
    async fn the_async_receiver_drops_a_datagram_that_is_not_rtp() {
        let mut src = AsyncRtpSrc::bind("127.0.0.1:0").await.unwrap();
        let recv_addr = src.local_addr().unwrap();
        let garbage = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
        garbage.send_to(&[0x80], recv_addr).await.unwrap();

        let first = tokio::time::timeout(Duration::from_secs(2), src.recv()).await;
        assert!(first.unwrap().unwrap().is_none());
        assert_eq!(src.stats().packets_dropped, 1);

        let mut sink = AsyncRtpSink::connect(recv_addr).await.unwrap();
        sink.send(make_buffer(b"after")).await.unwrap();
        let next = tokio::time::timeout(Duration::from_secs(2), src.recv()).await;
        assert_eq!(next.unwrap().unwrap().unwrap().as_bytes(), b"after");
    }

    /// A datagram lost because no output slot was free is not counted as a
    /// datagram that is not RTP (#655). It was, so the count in the
    /// not-RTP warning, and which of them warned, depended on it.
    #[tokio::test]
    async fn a_full_arena_is_not_counted_as_a_datagram_that_is_not_rtp() {
        let mut src = AsyncRtpSrc::bind("127.0.0.1:0").await.unwrap();
        src.output.set_slots(1);
        let addr = src.local_addr().unwrap();
        let mut sink = AsyncRtpSink::connect(addr).await.unwrap();
        sink.send(make_buffer(b"a")).await.unwrap();
        sink.send(make_buffer(b"b")).await.unwrap();

        let held = tokio::time::timeout(Duration::from_secs(2), src.recv()).await;
        let held = held.unwrap().unwrap().expect("the first packet");
        let lost = tokio::time::timeout(Duration::from_secs(2), src.recv()).await;
        assert!(lost.unwrap().unwrap().is_none());
        assert_eq!(
            src.stats().packets_dropped,
            0,
            "a full arena was counted as a datagram that is not RTP"
        );
        assert_eq!(src.stats().packets_no_slot, 1);

        // With the slot back, a datagram that is not RTP is counted as that.
        drop(held);
        let garbage = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
        garbage.send_to(&[0x80], addr).await.unwrap();
        let dropped = tokio::time::timeout(Duration::from_secs(2), src.recv()).await;
        assert!(dropped.unwrap().unwrap().is_none());
        assert_eq!(src.stats().packets_dropped, 1);
        assert_eq!(src.stats().packets_no_slot, 1);
    }

    #[test]
    fn test_rtp_meta_preservation() {
        // Create receiver
        let mut src = RtpSrc::bind("127.0.0.1:0").unwrap().with_clock_rate(90000);
        let recv_addr = src.local_addr().unwrap();

        let handle = thread::spawn(move || {
            let mut sink = RtpSink::connect(recv_addr).unwrap().with_ssrc(0x11111111);

            // Create buffer with existing RTP metadata
            let rtp = RtpMeta {
                seq: 1234,
                ts: 90000, // 1 second
                ssrc: 0x22222222,
                pt: 96,
                marker: true,
            };

            let mut slot = test_arena().acquire().unwrap();
            slot.data_mut()[..3].copy_from_slice(b"rtp");
            let buf_handle = crate::buffer::MemoryHandle::with_len(slot, 3);
            let metadata = Metadata::new().with_rtp(rtp);
            let buffer = Buffer::new(buf_handle, metadata);

            sink.consume(&ConsumeContext::new(&buffer)).unwrap();
        });

        let buffer = produce_own_buffer(&mut src);

        // Verify RTP fields were used (not sink's SSRC since it uses buffer's RTP meta for seq/ts)
        let rtp = buffer.metadata().rtp.unwrap();
        assert_eq!(rtp.seq, 1234);
        assert_eq!(rtp.ts, 90000);
        assert!(rtp.marker);

        // PTS should be calculated from RTP timestamp
        let pts = buffer.metadata().pts;
        assert_eq!(pts.secs(), 1); // 90000 / 90000 = 1 second

        handle.join().unwrap();
    }
}
