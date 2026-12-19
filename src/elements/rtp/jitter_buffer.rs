//! RTP Jitter Buffer for packet reordering and timing.
//!
//! This module provides a jitter buffer that handles:
//! - Packet reordering based on RTP sequence numbers
//! - Configurable buffer depth (by time or packet count)
//! - Packet loss detection and signaling
//! - Late packet handling
//!
//! **One source per jitter buffer.** A packet from another SSRC ends the
//! stream held and starts a new one (#562), so several sources interleaved
//! on one port restart it at every packet, and nothing is reordered:
//! demultiplex them first (an `RtpSrc` per port, or a filter on its SSRC),
//! as GStreamer's `rtpssrcdemux` does ahead of its jitter buffers. Each
//! change is counted in [`JitterBufferStats::source_changes`], and a
//! repeating one is warned about.
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::elements::{RtpSrc, RtpJitterBuffer, RtpH264Depay};
//!
//! // Pipeline: RtpSrc -> JitterBuffer -> H264Depay
//! let src = RtpSrc::bind("0.0.0.0:5004")?;
//! let jitter = RtpJitterBuffer::new()
//!     .with_latency_ms(100)    // 100ms buffer
//!     .with_max_packets(100);   // Max 100 packets
//!
//! // Jitter buffer reorders packets and signals losses
//! ```

use crate::buffer::Buffer;
use crate::element::{Output, Transform};
use crate::error::{Error, Result};
use crate::metadata::RtpMeta;

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

/// Default jitter buffer latency in milliseconds.
const DEFAULT_LATENCY_MS: u64 = 200;

/// Default maximum number of packets to buffer.
const DEFAULT_MAX_PACKETS: usize = 512;

/// Default clock rate for RTP timestamp calculations.
const DEFAULT_CLOCK_RATE: u32 = 90000;

/// How far past the highest packet received a packet may be and still be
/// the same run of numbers (RFC 3550 A.1's `MAX_DROPOUT`). Further than
/// that, or further back than the reorder window, is a jump.
const MAX_DROPOUT: u16 = 3000;

// ============================================================================
// Jitter Buffer
// ============================================================================

/// RTP jitter buffer for packet reordering.
///
/// The jitter buffer holds incoming RTP packets and releases them in sequence
/// order. This handles network jitter and packet reordering common in
/// UDP-based RTP streams.
///
/// # When a packet leaves
///
/// - For the first `latency_ms` of a stream, nothing leaves: the first
///   packets are collected and sorted, and one that arrives late in that time
///   moves the start of the stream back.
/// - After that, a packet leaves as soon as every packet before it has.
/// - A missing packet is waited for at most `latency_ms`, counted from when
///   the gap was first seen (the arrival of the first packet behind it). Then
///   it is counted as lost, and what waited behind it leaves.
/// - A packet whose place in the sequence has already gone out is dropped and
///   counted: it can no longer leave in order.
/// - More than `max_packets` waiting gives up the oldest gap at once.
///
/// Packets are released when a packet arrives; with no timer, a gap that
/// stops the stream is released at the next packet or at the end of the
/// stream.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::RtpJitterBuffer;
///
/// let jitter = RtpJitterBuffer::new()
///     .with_latency_ms(100)
///     .with_max_packets(200)
///     .with_clock_rate(90000);
/// ```
pub struct RtpJitterBuffer {
    name: String,

    /// Buffered packets, keyed by extended sequence number.
    buffer: BTreeMap<i64, BufferedPacket>,

    /// Configuration.
    config: JitterBufferConfig,

    /// State tracking.
    state: JitterBufferState,

    /// Statistics.
    stats: JitterBufferStats,
}

/// Configuration for the jitter buffer.
#[derive(Debug, Clone)]
pub struct JitterBufferConfig {
    /// Target latency in milliseconds.
    pub latency_ms: u64,
    /// Maximum packets to buffer.
    pub max_packets: usize,
    /// RTP clock rate for timestamp calculations.
    pub clock_rate: u32,
}

impl Default for JitterBufferConfig {
    fn default() -> Self {
        Self {
            latency_ms: DEFAULT_LATENCY_MS,
            max_packets: DEFAULT_MAX_PACKETS,
            clock_rate: DEFAULT_CLOCK_RATE,
        }
    }
}

/// Internal state for the jitter buffer.
///
/// Sequence numbers are *extended*: the 16-bit number with the count of
/// wraps above it, signed so that a packet from before the first one has a
/// place too.
#[derive(Debug, Default)]
struct JitterBufferState {
    /// Whether the buffer has been initialized with the first packet.
    initialized: bool,
    /// The first packet's extended sequence number: its 16-bit one.
    base_ext: i64,
    /// Highest extended sequence number received.
    highest_ext: i64,
    /// Next extended sequence number to output.
    next_output_seq: i64,
    /// When the gap at `next_output_seq` was first seen: the arrival of the
    /// first packet behind it. Found when wanted, forgotten when the output
    /// moves on.
    gap_since: Option<Instant>,
    /// Time when first packet was received.
    first_packet_time: Option<Instant>,
    /// Base RTP timestamp.
    base_rtp_ts: u32,
    /// Whether we're in the initial buffering phase.
    buffering: bool,
    /// The stream's source. A packet from another one starts a new stream.
    ssrc: u32,
    /// A packet of this stream has gone out, so the start can no longer
    /// move back to an earlier one, whoever took it.
    released: bool,
    /// A packet whose number jumped away from the stream, held with the
    /// number that would confirm it: the next one after it (RFC 3550 A.1's
    /// `bad_seq`). Confirmed, the sender restarted its numbering.
    jumped: Option<(u16, Buffer)>,
    /// Packets of this stream that arrived, in order or not, duplicates and
    /// late ones included (RFC 3550 counts them all as received).
    received: u64,
}

/// A packet stored in the jitter buffer.
#[derive(Debug)]
#[allow(dead_code)] // Fields reserved for future jitter calculation
struct BufferedPacket {
    /// The buffer containing the packet data.
    buffer: Buffer,
    /// Time when this packet was received (for jitter calculation).
    received_at: Instant,
    /// Extended sequence number (for loss detection).
    ext_seq: i64,
}

/// Statistics for the jitter buffer.
#[derive(Debug, Clone, Default)]
pub struct JitterBufferStats {
    /// Total packets received.
    pub packets_received: u64,
    /// Packets output in order.
    pub packets_output: u64,
    /// Packets dropped: they arrived after their place in the sequence had
    /// gone out (a late packet, or a duplicate of one already output), or
    /// they were a jump in the numbering that the next packet did not
    /// confirm, or that a restart or the end of the stream found unconfirmed.
    pub packets_dropped: u64,
    /// Packets lost (never received).
    pub packets_lost: u64,
    /// Packets received out of order.
    pub packets_reordered: u64,
    /// Duplicate packets received.
    pub packets_duplicate: u64,
    /// Current buffer level (packets).
    pub buffer_level: usize,
    /// Maximum buffer level reached.
    pub max_buffer_level: usize,
    /// Estimated jitter in milliseconds.
    pub jitter_ms: f64,
    /// Times a packet from another SSRC started a new stream. A count that
    /// keeps rising means several sources share this jitter buffer, which
    /// orders one: see the module docs.
    pub source_changes: u64,
}

impl RtpJitterBuffer {
    /// Create a new jitter buffer with default settings.
    pub fn new() -> Self {
        Self {
            name: "rtp-jitter-buffer".into(),
            buffer: BTreeMap::new(),
            config: JitterBufferConfig::default(),
            state: JitterBufferState::default(),
            stats: JitterBufferStats::default(),
        }
    }

    /// Set the target latency in milliseconds.
    pub fn with_latency_ms(mut self, ms: u64) -> Self {
        self.config.latency_ms = ms;
        self
    }

    /// Set the maximum number of packets to buffer.
    pub fn with_max_packets(mut self, max: usize) -> Self {
        self.config.max_packets = max;
        self
    }

    /// Set the RTP clock rate.
    pub fn with_clock_rate(mut self, rate: u32) -> Self {
        self.config.clock_rate = rate;
        self
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Get the current configuration.
    pub fn config(&self) -> &JitterBufferConfig {
        &self.config
    }

    /// Get current statistics.
    pub fn stats(&self) -> &JitterBufferStats {
        &self.stats
    }

    /// Get the current buffer level (number of packets).
    pub fn buffer_level(&self) -> usize {
        self.buffer.len()
    }

    /// Check if the buffer is in the initial buffering phase.
    pub fn is_buffering(&self) -> bool {
        self.state.buffering
    }

    /// Reset the jitter buffer state.
    pub fn reset(&mut self) {
        self.buffer.clear();
        self.state = JitterBufferState::default();
        // Keep stats but reset buffer level
        self.stats.buffer_level = 0;
    }

    /// Where a 16-bit sequence number falls in the stream, extended with the
    /// count of wraps (RFC 3550 A.1): up to [`MAX_DROPOUT`] past the highest
    /// one received, or back within the reorder window (`max_packets`). A
    /// packet from before a wrap that arrives after it lands in the cycle
    /// before, not 65536 ahead (#562). `None` for anything further off: a
    /// jump, which is a stray packet or a sender that restarted.
    fn place(&mut self, seq: u16) -> Option<i64> {
        if !self.state.initialized {
            self.state.base_ext = i64::from(seq);
            self.state.highest_ext = i64::from(seq);
            self.state.initialized = true;
            self.state.buffering = true;
            return Some(i64::from(seq));
        }
        let highest = self.state.highest_ext;
        let ahead = seq.wrapping_sub(highest as u16);
        let window = self.config.max_packets.clamp(100, 32_768) as u16;
        let ext = if ahead < MAX_DROPOUT {
            highest + i64::from(ahead)
        } else if ahead >= 0u16.wrapping_sub(window) {
            highest - i64::from(0u16.wrapping_sub(ahead))
        } else {
            return None;
        };
        self.state.highest_ext = self.state.highest_ext.max(ext);
        self.state.base_ext = self.state.base_ext.min(ext);
        Some(ext)
    }

    /// The stream ends here and another begins: a new source, or a sender
    /// that restarted its numbering. What the old one still holds goes out
    /// now, in order, and the next packet starts the new one from scratch.
    fn restart(&mut self) -> Vec<Buffer> {
        tracing::debug!(
            "jitterbuffer '{}': the stream restarted — the old one's packets go out",
            self.name
        );
        let out = self.take_remaining();
        if self.state.jumped.take().is_some() {
            self.stats.packets_dropped += 1;
        }
        self.state = JitterBufferState::default();
        out
    }

    /// Insert a packet into the buffer at `ext_seq`.
    fn insert_packet(&mut self, buffer: Buffer, rtp: &RtpMeta, ext_seq: i64) {
        let now = Instant::now();
        self.state.received += 1;

        // Initialize timing on first packet
        if self.state.first_packet_time.is_none() {
            self.state.first_packet_time = Some(now);
            self.state.base_rtp_ts = rtp.ts;
            self.state.next_output_seq = ext_seq;
            self.state.ssrc = rtp.ssrc;
        }

        // Check for duplicate
        if self.buffer.contains_key(&ext_seq) {
            self.stats.packets_duplicate += 1;
            return;
        }

        if ext_seq < self.state.next_output_seq {
            let behind = self.state.next_output_seq - ext_seq;
            if !self.state.released && behind <= self.config.max_packets as i64 {
                // Nothing has gone out yet: an earlier packet moves the
                // start of the stream back to it.
                self.state.next_output_seq = ext_seq;
                self.state.gap_since = None;
                self.stats.packets_reordered += 1;
            } else {
                // Its place has gone out: kept, it would sit in front of the
                // output and stop it at the next gap (#562).
                self.stats.packets_dropped += 1;
                return;
            }
        } else if let Some((&last_seq, _)) = self.buffer.last_key_value()
            && ext_seq < last_seq
        {
            self.stats.packets_reordered += 1;
        }

        // Insert packet
        self.buffer.insert(
            ext_seq,
            BufferedPacket {
                buffer,
                received_at: now,
                ext_seq,
            },
        );

        self.stats.packets_received += 1;
        self.stats.buffer_level = self.buffer.len();
        if self.stats.buffer_level > self.stats.max_buffer_level {
            self.stats.max_buffer_level = self.stats.buffer_level;
        }
    }

    /// Give up the gap at the head of the output: what is missing is lost,
    /// and the output moves on to the first packet that is here.
    fn skip_gap(&mut self) {
        if let Some((&first, _)) = self.buffer.first_key_value()
            && first > self.state.next_output_seq
        {
            self.stats.packets_lost += (first - self.state.next_output_seq) as u64;
            self.state.next_output_seq = first;
            self.state.gap_since = None;
        }
    }

    /// Check if buffering phase is complete.
    fn check_buffering_complete(&mut self) -> bool {
        if !self.state.buffering {
            return true;
        }

        if let Some(first_time) = self.state.first_packet_time {
            let elapsed = first_time.elapsed();
            if elapsed >= Duration::from_millis(self.config.latency_ms) {
                self.state.buffering = false;
                return true;
            }
        }

        false
    }

    /// The next packet in sequence, if it may leave now. A gap in front of
    /// it is waited for `latency_ms` from when it was first seen (#562: the
    /// wait was measured from the stream's first packet, so after start-up
    /// every gap was given up at once and nothing was reordered).
    fn pop_due(&mut self) -> Option<Buffer> {
        let (&first, _) = self.buffer.first_key_value()?;
        if first > self.state.next_output_seq {
            // Every packet behind the gap is still here, so the earliest of
            // them to arrive is when it was first seen.
            let since = *self.state.gap_since.get_or_insert_with(|| {
                self.buffer
                    .values()
                    .map(|packet| packet.received_at)
                    .min()
                    .expect("the buffer is not empty")
            });
            if since.elapsed() < Duration::from_millis(self.config.latency_ms) {
                return None;
            }
            self.skip_gap();
        }
        let packet = self.buffer.remove(&first)?;
        self.state.next_output_seq = first + 1;
        self.state.gap_since = None;
        self.state.released = true;
        self.stats.packets_output += 1;
        self.stats.buffer_level = self.buffer.len();
        Some(packet.buffer)
    }

    /// Push a packet into the jitter buffer, and take every packet that may
    /// leave now, in sequence order: none while the stream's first packets
    /// are collected or a gap is waited for, and a whole run when a late
    /// packet fills the gap in front of it.
    ///
    /// # Errors
    ///
    /// A buffer without RTP metadata.
    pub fn push(&mut self, buffer: Buffer) -> Result<Output> {
        // Extract RTP metadata
        let rtp = buffer
            .metadata()
            .rtp
            .ok_or_else(|| Error::Element("Buffer has no RTP metadata".into()))?;

        let mut restarted = Vec::new();
        if self.state.initialized && rtp.ssrc != self.state.ssrc {
            // Another source: a new stream, with numbers of its own.
            self.stats.source_changes += 1;
            if self.stats.source_changes.is_power_of_two() && self.stats.source_changes > 1 {
                tracing::warn!(
                    "{}: the RTP source changed {} times; a jitter buffer orders one \
                     source, so interleaved sources are not reordered (demultiplex \
                     them by SSRC first)",
                    self.name,
                    self.stats.source_changes
                );
            }
            restarted = self.restart();
        }
        match self.place(rtp.seq) {
            Some(ext) => {
                if self.state.jumped.take().is_some() {
                    // The stream went on where it was: the jump was a stray.
                    self.stats.packets_dropped += 1;
                }
                self.insert_packet(buffer, &rtp, ext);
            }
            None => match self.state.jumped.take() {
                Some((confirms, first)) if confirms == rtp.seq => {
                    // Two in a row: the sender restarted its numbering.
                    restarted = self.restart();
                    for packet in [first, buffer] {
                        let rtp = packet.metadata().rtp.expect("checked when it arrived");
                        let ext = self.place(rtp.seq).expect("a new stream places anything");
                        self.insert_packet(packet, &rtp, ext);
                    }
                }
                earlier => {
                    if earlier.is_some() {
                        self.stats.packets_dropped += 1;
                    }
                    self.state.jumped = Some((rtp.seq.wrapping_add(1), buffer));
                }
            },
        }

        if self.buffer.len() > self.config.max_packets {
            // No room to wait: collecting ends, and the gap holding the
            // others back is given up.
            self.state.buffering = false;
            self.skip_gap();
        }

        if !restarted.is_empty() {
            // The old stream's packets, then whatever the new one has due.
            if self.check_buffering_complete() {
                while let Some(next) = self.pop_due() {
                    restarted.push(next);
                }
            }
            return Ok(Output::from(restarted));
        }

        // Check if buffering is complete
        if !self.check_buffering_complete() {
            return Ok(Output::none());
        }

        // One packet is the usual answer, and needs no list.
        let Some(first) = self.pop_due() else {
            return Ok(Output::none());
        };
        let Some(second) = self.pop_due() else {
            return Ok(Output::single(first));
        };
        let mut ready = vec![first, second];
        while let Some(next) = self.pop_due() {
            ready.push(next);
        }
        Ok(Output::from(ready))
    }

    /// Flush any remaining packets from the buffer.
    ///
    /// Returns packets in sequence order, marking gaps as lost.
    pub fn take_remaining(&mut self) -> Vec<Buffer> {
        let mut output = Vec::new();

        while let Some((&seq, _)) = self.buffer.first_key_value() {
            // Count any gaps as lost
            if seq > self.state.next_output_seq {
                let lost = seq - self.state.next_output_seq;
                self.stats.packets_lost += lost as u64;
                self.state.next_output_seq = seq;
            }

            if let Some(packet) = self.buffer.remove(&seq) {
                self.state.next_output_seq = seq + 1;
                self.state.released = true;
                self.stats.packets_output += 1;
                output.push(packet.buffer);
            }
        }

        // A jump the stream ended before confirming was a stray: dropped,
        // and counted like one (review 1014).
        if self.state.jumped.take().is_some() {
            self.stats.packets_dropped += 1;
        }
        self.stats.buffer_level = 0;
        output
    }

    /// Get information about packet loss for RTCP reporting.
    pub fn get_loss_info(&self) -> LossInfo {
        let expected = if self.state.initialized {
            (self.state.highest_ext - self.state.base_ext + 1) as u32
        } else {
            0
        };

        let received = self.state.received;
        let lost = expected.saturating_sub(received as u32);

        LossInfo {
            expected,
            received: received as u32,
            lost,
            fraction_lost: (lost * 256)
                .checked_div(expected)
                .map_or(0, |f| f.min(255) as u8),
            highest_seq: self.state.highest_ext as u32,
        }
    }
}

impl Default for RtpJitterBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl Transform for RtpJitterBuffer {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        self.push(buffer)
    }

    /// The packets still held back, in order, gaps counted as lost.
    fn flush(&mut self) -> Result<Output> {
        Ok(Output::from(self.take_remaining()))
    }

    fn name(&self) -> &str {
        &self.name
    }

    /// Declared latency (#184): the configured hold-back window is exactly
    /// the latency this element introduces by design.
    fn latency(&self) -> Option<crate::pipeline::seek::LatencyRange> {
        Some(crate::pipeline::seek::LatencyRange::fixed(
            crate::clock::ClockTime::from_millis(self.config.latency_ms),
        ))
    }
}

/// Information about packet loss for RTCP reporting.
#[derive(Debug, Clone, Default)]
pub struct LossInfo {
    /// Expected number of packets.
    pub expected: u32,
    /// Number of packets received.
    pub received: u32,
    /// Number of packets lost.
    pub lost: u32,
    /// Fraction of packets lost (0-255).
    pub fraction_lost: u8,
    /// Highest extended sequence number received.
    pub highest_seq: u32,
}

// ============================================================================
// Async Jitter Buffer
// ============================================================================

/// Async jitter buffer with timed output.
///
/// This version uses tokio timers to automatically release packets
/// at the appropriate time, maintaining consistent output timing.
pub struct AsyncJitterBuffer {
    inner: RtpJitterBuffer,
}

impl AsyncJitterBuffer {
    /// Create a new async jitter buffer.
    pub fn new() -> Self {
        Self {
            inner: RtpJitterBuffer::new(),
        }
    }

    /// Set the target latency in milliseconds.
    pub fn with_latency_ms(mut self, ms: u64) -> Self {
        self.inner = self.inner.with_latency_ms(ms);
        self
    }

    /// Set the maximum number of packets to buffer.
    pub fn with_max_packets(mut self, max: usize) -> Self {
        self.inner = self.inner.with_max_packets(max);
        self
    }

    /// Set the RTP clock rate.
    pub fn with_clock_rate(mut self, rate: u32) -> Self {
        self.inner = self.inner.with_clock_rate(rate);
        self
    }

    /// Get current statistics.
    pub fn stats(&self) -> &JitterBufferStats {
        self.inner.stats()
    }

    /// Push a packet and take every packet that may leave now
    /// ([`RtpJitterBuffer::push`]).
    pub async fn push(&mut self, buffer: Buffer) -> Result<Output> {
        self.inner.push(buffer)
    }

    /// The next packet that may leave now, if any: what `push` left behind
    /// a gap whose wait has run out since. It does not wait.
    pub async fn recv(&mut self) -> Option<Buffer> {
        self.inner.pop_due()
    }

    /// Flush remaining packets.
    pub fn flush(&mut self) -> Vec<Buffer> {
        self.inner.take_remaining()
    }
}

impl Default for AsyncJitterBuffer {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::SharedArena;
    use crate::metadata::Metadata;
    use std::sync::OnceLock;

    fn test_arena() -> &'static SharedArena {
        static ARENA: OnceLock<SharedArena> = OnceLock::new();
        // `acquire` does not reclaim: enough slots for every test's packets.
        ARENA.get_or_init(|| SharedArena::new(64, 1024).unwrap())
    }

    fn create_rtp_buffer(seq: u16, ts: u32, data: &[u8]) -> Buffer {
        from_source(0x12345678, seq, ts, data)
    }

    fn from_source(ssrc: u32, seq: u16, ts: u32, data: &[u8]) -> Buffer {
        let mut slot = test_arena().acquire().unwrap();
        slot.data_mut()[..data.len()].copy_from_slice(data);
        let handle = crate::buffer::MemoryHandle::with_len(slot, data.len());

        let rtp = RtpMeta {
            seq,
            ts,
            ssrc,
            pt: 96,
            marker: false,
        };

        let metadata = Metadata::new().with_rtp(rtp);
        Buffer::new(handle, metadata)
    }

    /// A sender that restarts its numbering is followed after two packets
    /// in a row (RFC 3550 A.1's `bad_seq`). Taken as the cycle before, the
    /// new numbers were all dropped as late, up to 32768 of them.
    #[test]
    fn a_sender_that_restarts_its_numbering_is_followed() {
        let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
        let mut out = Vec::new();
        for seq in [1000u16, 1001, 1002, 40000, 40001, 40002] {
            out.extend(jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap());
        }
        assert_eq!(seqs(&out), [1000, 1001, 1002, 40000, 40001, 40002]);
        assert_eq!(jb.stats().packets_dropped, 0);
    }

    /// One packet far off the stream is a stray: held to see whether the
    /// next confirms it, then dropped when the stream goes on.
    #[test]
    fn a_stray_packet_far_off_is_dropped() {
        let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
        let mut out = Vec::new();
        for seq in [0u16, 1, 2, 30000, 3, 4] {
            out.extend(jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap());
        }
        out.extend(jb.take_remaining());
        assert_eq!(seqs(&out), [0, 1, 2, 3, 4]);
        assert_eq!(jb.stats().packets_dropped, 1);
        assert_eq!(jb.stats().packets_lost, 0);
    }

    /// A jump the stream ends before confirming is counted as dropped, not
    /// lost without a trace (review 1014).
    #[test]
    fn a_jump_at_the_end_of_the_stream_is_counted() {
        let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
        let mut out = Vec::new();
        for seq in [0u16, 1, 2, 30000] {
            out.extend(jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap());
        }
        out.extend(jb.take_remaining());
        assert_eq!(seqs(&out), [0, 1, 2]);
        assert_eq!(jb.stats().packets_dropped, 1);
    }

    /// A packet from another source starts a new stream: the old one's
    /// packets go out first, whatever the new numbers are. Placed among the
    /// old numbers, an earlier one went out in front of them.
    #[test]
    fn a_new_source_starts_a_new_stream() {
        let mut jb = RtpJitterBuffer::new();
        let mut out = Vec::new();
        out.extend(jb.push(from_source(1, 10, 0, &[0])).unwrap());
        out.extend(jb.push(from_source(1, 11, 0, &[0])).unwrap());
        assert!(out.is_empty(), "collecting the stream's first packets");
        out.extend(jb.push(from_source(2, 5, 0, &[0])).unwrap());
        out.extend(jb.take_remaining());
        assert_eq!(seqs(&out), [10, 11, 5]);
        assert_eq!(jb.stats().source_changes, 1, "counted (review 1015)");
    }

    /// Once a packet has gone out, the start no longer moves back, whoever
    /// took it: `AsyncJitterBuffer::recv` takes packets without waiting for
    /// the first ones to be collected.
    #[test]
    fn nothing_moves_back_once_a_packet_has_gone_out() {
        let mut jb = RtpJitterBuffer::new();
        let _ = jb.push(create_rtp_buffer(10, 0, &[0])).unwrap();
        let taken = jb.pop_due().expect("recv takes it");
        assert_eq!(taken.metadata().rtp.unwrap().seq, 10);
        let _ = jb.push(create_rtp_buffer(9, 0, &[0])).unwrap();
        assert!(jb.take_remaining().is_empty(), "9 is late, not first");
        assert_eq!(jb.stats().packets_dropped, 1);
    }

    /// The loss report counts a late packet as received (RFC 3550), and
    /// its range follows a start that moved back.
    #[test]
    fn the_loss_report_counts_what_arrived() {
        let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
        for seq in [0u16, 1, 2, 4, 3] {
            let _ = jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap();
        }
        let info = jb.get_loss_info();
        assert_eq!((info.expected, info.received, info.lost), (5, 5, 0));

        let mut jb = RtpJitterBuffer::new();
        for seq in [10u16, 8, 12] {
            let _ = jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap();
        }
        let info = jb.get_loss_info();
        assert_eq!((info.expected, info.received, info.lost), (5, 3, 2));
    }

    /// As a `Transform` — which is how a pipeline runs it — nothing it holds
    /// is lost: every packet that went in comes out of `transform` or of the
    /// one `flush` at the end of the stream, in sequence order. The trait had
    /// no `flush`, so what was still held back when the stream ended stayed.
    #[test]
    fn as_a_transform_it_gives_back_every_packet() {
        let mut jb = RtpJitterBuffer::new();
        let order: [u16; 8] = [0, 1, 3, 2, 5, 4, 6, 7];
        let mut out = Vec::new();
        for seq in order {
            let buffer = create_rtp_buffer(seq, u32::from(seq) * 3000, &[seq as u8]);
            out.extend(Transform::transform(&mut jb, buffer).unwrap());
        }
        out.extend(Transform::flush(&mut jb).unwrap());

        let seqs: Vec<u16> = out.iter().map(|b| b.metadata().rtp.unwrap().seq).collect();
        assert_eq!(seqs, (0..8).collect::<Vec<u16>>());
        assert!(
            Transform::flush(&mut jb).unwrap().is_empty(),
            "flushed once"
        );
    }

    #[test]
    fn test_jitter_buffer_creation() {
        let jb = RtpJitterBuffer::new();
        assert_eq!(jb.config().latency_ms, DEFAULT_LATENCY_MS);
        assert_eq!(jb.config().max_packets, DEFAULT_MAX_PACKETS);
        assert_eq!(jb.buffer_level(), 0);
    }

    #[test]
    fn test_jitter_buffer_configuration() {
        let jb = RtpJitterBuffer::new()
            .with_latency_ms(100)
            .with_max_packets(50)
            .with_clock_rate(48000);

        assert_eq!(jb.config().latency_ms, 100);
        assert_eq!(jb.config().max_packets, 50);
        assert_eq!(jb.config().clock_rate, 48000);
    }

    #[test]
    fn test_jitter_buffer_in_order() {
        let mut jb = RtpJitterBuffer::new().with_latency_ms(0); // No latency for testing

        // Push packets in order
        for i in 0..5u16 {
            let buf = create_rtp_buffer(i, i as u32 * 3000, &[i as u8]);
            let _ = jb.push(buf);
        }

        assert_eq!(jb.stats().packets_received, 5);
        assert_eq!(jb.stats().packets_reordered, 0);
    }

    #[test]
    fn test_jitter_buffer_reordering() {
        // With no latency nothing waits, and 1 would come late.
        let mut jb = RtpJitterBuffer::new().with_latency_ms(10_000);

        // Push packets out of order: 0, 2, 1, 3
        let _ = jb.push(create_rtp_buffer(0, 0, &[0]));
        let _ = jb.push(create_rtp_buffer(2, 6000, &[2]));
        let _ = jb.push(create_rtp_buffer(1, 3000, &[1])); // Out of order
        let _ = jb.push(create_rtp_buffer(3, 9000, &[3]));

        assert_eq!(jb.stats().packets_received, 4);
        assert!(jb.stats().packets_reordered > 0);
    }

    #[test]
    fn test_jitter_buffer_duplicates() {
        // Use high latency to keep packets in buffer for duplicate detection
        let mut jb = RtpJitterBuffer::new().with_latency_ms(10000);

        // Push same packet twice
        let _ = jb.push(create_rtp_buffer(0, 0, &[0]));
        let _ = jb.push(create_rtp_buffer(0, 0, &[0])); // Duplicate

        assert_eq!(jb.stats().packets_received, 1);
        assert_eq!(jb.stats().packets_duplicate, 1);
    }

    /// More than `max_packets` waiting is not a reason to throw packets
    /// away: collecting ends early and what is in order leaves. Behind a
    /// gap, the gap is given up.
    #[test]
    fn test_jitter_buffer_max_size() {
        let mut jb = RtpJitterBuffer::new()
            .with_latency_ms(10000) // High latency to prevent output
            .with_max_packets(5);

        let mut out = Vec::new();
        for i in 0..10u16 {
            out.extend(
                jb.push(create_rtp_buffer(i, i as u32 * 3000, &[i as u8]))
                    .unwrap(),
            );
        }
        assert!(jb.buffer_level() <= 5);
        assert_eq!(seqs(&out), (0..10).collect::<Vec<u16>>());
        assert_eq!(jb.stats().packets_dropped, 0);

        // A gap at 10, and five behind it: the sixth gives it up.
        for i in 11..17u16 {
            out.extend(
                jb.push(create_rtp_buffer(i, i as u32 * 3000, &[i as u8]))
                    .unwrap(),
            );
        }
        assert_eq!(seqs(&out[10..]), (11..17).collect::<Vec<u16>>());
        assert_eq!(jb.stats().packets_lost, 1);
    }

    #[test]
    fn test_jitter_buffer_flush() {
        let mut jb = RtpJitterBuffer::new().with_latency_ms(10000); // High latency

        // Push some packets
        for i in 0..5u16 {
            let _ = jb.push(create_rtp_buffer(i, i as u32 * 3000, &[i as u8]));
        }

        assert_eq!(jb.buffer_level(), 5);

        // Flush
        let flushed = jb.take_remaining();
        assert_eq!(flushed.len(), 5);
        assert_eq!(jb.buffer_level(), 0);

        // Verify order
        for (i, buf) in flushed.iter().enumerate() {
            let rtp = buf.metadata().rtp.unwrap();
            assert_eq!(rtp.seq, i as u16);
        }
    }

    #[test]
    fn test_jitter_buffer_sequence_wrap() {
        let mut jb = RtpJitterBuffer::new().with_latency_ms(0);

        // Push packets around sequence wrap
        let _ = jb.push(create_rtp_buffer(65534, 0, &[0]));
        let _ = jb.push(create_rtp_buffer(65535, 3000, &[1]));
        let _ = jb.push(create_rtp_buffer(0, 6000, &[2])); // Wrapped
        let _ = jb.push(create_rtp_buffer(1, 9000, &[3]));

        assert_eq!(jb.stats().packets_received, 4);
        // All should be in order after wrap
        assert_eq!(jb.stats().packets_reordered, 0);
    }

    #[test]
    fn test_jitter_buffer_loss_info() {
        let mut jb = RtpJitterBuffer::new().with_latency_ms(0);

        // Push packets with a gap (missing seq 2)
        let _ = jb.push(create_rtp_buffer(0, 0, &[0]));
        let _ = jb.push(create_rtp_buffer(1, 3000, &[1]));
        // Skip seq 2
        let _ = jb.push(create_rtp_buffer(3, 9000, &[3]));
        let _ = jb.push(create_rtp_buffer(4, 12000, &[4]));

        let loss_info = jb.get_loss_info();
        assert_eq!(loss_info.received, 4);
        assert_eq!(loss_info.expected, 5); // 0-4 = 5 packets
        assert_eq!(loss_info.lost, 1);
    }

    #[test]
    fn test_jitter_buffer_reset() {
        // Use high latency to keep packets in buffer
        let mut jb = RtpJitterBuffer::new().with_latency_ms(10000);

        // Push some packets
        for i in 0..5u16 {
            let _ = jb.push(create_rtp_buffer(i, i as u32 * 3000, &[i as u8]));
        }

        assert!(jb.buffer_level() > 0);

        // Reset
        jb.reset();

        assert_eq!(jb.buffer_level(), 0);
        assert!(!jb.state.initialized);
    }

    #[test]
    fn test_jitter_buffer_output_order() {
        // Use high latency to buffer packets before output
        let mut jb = RtpJitterBuffer::new().with_latency_ms(10000);

        // Push out of order
        let _ = jb.push(create_rtp_buffer(2, 6000, &[2]));
        let _ = jb.push(create_rtp_buffer(0, 0, &[0]));
        let _ = jb.push(create_rtp_buffer(1, 3000, &[1]));

        // Flush and verify order
        let output = jb.take_remaining();
        assert_eq!(output.len(), 3);

        for (i, buf) in output.iter().enumerate() {
            let rtp = buf.metadata().rtp.unwrap();
            assert_eq!(rtp.seq, i as u16, "Packet {} has wrong sequence", i);
        }
    }

    fn seqs(out: &[Buffer]) -> Vec<u16> {
        out.iter().map(|b| b.metadata().rtp.unwrap().seq).collect()
    }

    /// A packet from before the sequence wrapped, arriving after it, is from
    /// the cycle before (#562). It was keyed 65536 ahead and held until
    /// minutes of other data had gone out. Here it is late (its place has
    /// gone out), so it is dropped, and nothing behind it waits for it.
    #[test]
    fn a_packet_from_before_the_wrap_is_from_the_cycle_before() {
        let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
        let mut out = Vec::new();
        for seq in [65533u16, 65534, 65535, 0, 1] {
            out.extend(jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap());
        }
        // 65532 comes late, then the stream goes on.
        out.extend(jb.push(create_rtp_buffer(65532, 0, &[0])).unwrap());
        out.extend(jb.push(create_rtp_buffer(2, 0, &[0])).unwrap());
        assert_eq!(seqs(&out), [65533, 65534, 65535, 0, 1, 2]);
        assert_eq!(jb.stats().packets_dropped, 1);
        assert_eq!(jb.buffer_level(), 0, "nothing parked 65536 ahead");
        // The late packet widens the range it is counted in: 65532..=2.
        let info = jb.get_loss_info();
        assert_eq!((info.expected, info.received, info.lost), (7, 7, 0));

        // While the first packets are collected, one from before the wrap
        // moves the start back across it.
        let mut jb = RtpJitterBuffer::new().with_latency_ms(10_000);
        for seq in [0u16, 1, 65535] {
            assert!(jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap().is_empty());
        }
        assert_eq!(seqs(&jb.take_remaining()), [65535, 0, 1]);
    }

    /// A gap is waited for its own latency, however long the stream has run
    /// (#562). The wait was measured from the stream's first packet, so
    /// once the first `latency + max_dropout` had passed, every gap was
    /// given up the moment it appeared and nothing was ever reordered.
    #[test]
    fn a_gap_long_after_start_up_is_still_waited_for() {
        // Half a second, so that a stalled runner between two pushes does
        // not run the wait out (review 1014).
        let mut jb = RtpJitterBuffer::new().with_latency_ms(500);
        let mut out = Vec::new();
        out.extend(jb.push(create_rtp_buffer(0, 0, &[0])).unwrap());
        std::thread::sleep(Duration::from_millis(600));
        // Start-up is long over: 1 goes out, 3 waits for 2.
        for seq in [1u16, 3] {
            out.extend(jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap());
        }
        assert_eq!(seqs(&out), [0, 1]);
        out.extend(jb.push(create_rtp_buffer(2, 0, &[0])).unwrap());
        assert_eq!(seqs(&out), [0, 1, 2, 3], "reordered, not skipped");
        assert_eq!(jb.stats().packets_lost, 0);

        // A packet that never comes is given up once the wait has run out,
        // and everything behind it leaves together.
        for seq in [5u16, 6] {
            out.extend(jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap());
        }
        assert_eq!(seqs(&out).len(), 4);
        std::thread::sleep(Duration::from_millis(600));
        out.extend(jb.push(create_rtp_buffer(7, 0, &[0])).unwrap());
        assert_eq!(seqs(&out), [0, 1, 2, 3, 5, 6, 7]);
        assert_eq!(jb.stats().packets_lost, 1);
    }

    /// A late packet is dropped and counted (#562). Kept, by default, it went
    /// in below the output and became the first packet waiting; the gap
    /// rule needs that one to be *past* the output, so the stream stopped at
    /// the next gap.
    #[test]
    fn a_late_packet_does_not_stop_the_output() {
        let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
        let mut out = Vec::new();
        for seq in [0u16, 1, 2] {
            out.extend(jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap());
        }
        out.extend(jb.push(create_rtp_buffer(1, 0, &[0])).unwrap());
        // A gap at 3, given up at once with no latency.
        for seq in [4u16, 5] {
            out.extend(jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap());
        }
        assert_eq!(seqs(&out), [0, 1, 2, 4, 5]);
        assert_eq!(jb.stats().packets_dropped, 1);
        assert_eq!(jb.stats().packets_lost, 1);
    }

    #[test]
    fn test_async_jitter_buffer_creation() {
        let ajb = AsyncJitterBuffer::new()
            .with_latency_ms(50)
            .with_max_packets(100);

        assert_eq!(ajb.stats().packets_received, 0);
    }
}
