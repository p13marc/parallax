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
use crate::event::Event;
use crate::metadata::RtpMeta;

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

/// Default jitter buffer latency in milliseconds.
const DEFAULT_LATENCY_MS: u64 = 200;

/// Default maximum number of packets to buffer.
const DEFAULT_MAX_PACKETS: usize = 512;

/// Default clock rate for RTP timestamp calculations.
const DEFAULT_CLOCK_RATE: u32 = 90000;

/// A packet less than this far past the highest one received is in the
/// same run of numbers (RFC 3550 A.1's `MAX_DROPOUT`, compared the same
/// way). This far or further, or further back than the reorder window, is a
/// jump, confirmed as a restart by [`RESTART_RUN`]. A restart to a number
/// within the window below the highest is not seen as one: see
/// [`RtpJitterBuffer`].
const MAX_DROPOUT: u16 = 3000;

/// Jumped packets that confirm the sender restarted its numbering: this
/// many different numbers, close together ([`RUN_SPAN`]), with none of the
/// stream's own packets between them. RFC 3550 A.1 takes two in a row
/// (`bad_seq`), and a delayed burst of two stale packets passed for a
/// restart: the stream was flushed for them, and they went out after newer
/// packets (#659). GStreamer's `rtpjitterbuffer` likewise waits for
/// several. A genuine restart's first packets wait for the last of them.
const RESTART_RUN: usize = 5;

/// How close together a restart's first packets are: their numbers fit in
/// a stretch of this many. So they may arrive out of order, copied or with
/// gaps (up to five numbers missing among them) and still confirm it
/// (GStreamer sorts its run before checking it); required to follow one
/// another as they arrived, one swap among them would drop the packets
/// before it. A jumped packet further off ends the run and starts another.
const RUN_SPAN: u16 = 2 * RESTART_RUN as u16;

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
/// # Jumps in the numbering
///
/// A packet 3000 or more past the highest number received, or further back
/// than the reorder window (`max_packets`, kept within 100 to 32768), is a
/// jump (RFC 3550 A.1). It is held, with the jumped packets after it, until
/// five different numbers that fit in a stretch of ten have arrived with
/// none of the stream's own packets between them. That is a sender that
/// restarted its numbering: what the old stream still holds goes out, in
/// order, and the five start a new stream as they arrived, so its start-up
/// runs from the first of them. They are sorted like any stream's first
/// packets, so they may arrive out of order, copied or with gaps (up to five
/// numbers missing among them). A copy that arrives before the run is
/// confirmed is counted only as a duplicate: not as received in the loss
/// report, and not measured for jitter. A packet of the stream, a new
/// source or the end of the stream ends the run, and a jumped packet too far
/// from it starts another: the run is dropped, counted in
/// [`JitterBufferStats::packets_dropped`], since a delayed burst of stale
/// packets is not a restart. (RFC 3550 A.1 takes two in a row.)
///
/// A sender that restarts to a number within the reorder window *below*
/// the highest received, or so little beyond it that its packets reach the
/// window before five have arrived, is not seen as a restart, as in
/// RFC 3550 A.1: its packets are placed among the old numbers until they
/// pass the old highest, so each is dropped as late, counted as a
/// duplicate, or taken for the old stream's packet of that number. One that
/// restarts less than 3000 ahead goes on in the same stream, across a gap
/// counted as lost. A packet from another SSRC always starts a new stream.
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
    /// The clock rate of the stream's RTP timestamps, in Hz (90000 for
    /// video, the sample rate for most audio): what the jitter estimate,
    /// [`JitterBufferStats::jitter_ms`], reads them at. It decides nothing
    /// else, and zero measures no jitter.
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
    /// The last packet of the stream to arrive: when, and its RTP
    /// timestamp. The next one's jitter is measured against it.
    last_arrival: Option<(Instant, u32)>,
    /// The stream's interarrival jitter (RFC 3550 A.8's `J`), in timestamp
    /// units.
    jitter: f64,
    /// Whether we're in the initial buffering phase.
    buffering: bool,
    /// The stream's source. A packet from another one starts a new stream.
    ssrc: u32,
    /// A packet of this stream has gone out, so the start can no longer
    /// move back to an earlier one, whoever took it.
    released: bool,
    /// Packets whose numbers jumped away from the stream, with their RTP
    /// headers and when they arrived, in that order: different numbers that
    /// fit in [`RUN_SPAN`] (RFC 3550 A.1's `bad_seq` holds one).
    /// Once there are [`RESTART_RUN`] of them, the sender restarted its
    /// numbering.
    jumped: Vec<(RtpMeta, Buffer, Instant)>,
    /// Packets of this stream that arrived, in order or not, duplicates and
    /// late ones included (RFC 3550 counts them all as received). A copy of
    /// a jumped packet that arrives before its run confirms a restart is not
    /// counted: the run holds one arrival per number.
    received: u64,
}

/// A packet stored in the jitter buffer, keyed by its extended sequence
/// number.
#[derive(Debug)]
struct BufferedPacket {
    /// The buffer containing the packet data.
    buffer: Buffer,
    /// When it arrived: a gap is waited for from the arrival of the first
    /// packet behind it.
    received_at: Instant,
}

/// How a jumped packet stands to the run of them held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunFit {
    /// It is close to the run, or starts one.
    Joins,
    /// A copy of a packet in the run: it does not make the run longer.
    Copy,
    /// Too far from the run: that was no restart, and this may start one.
    Apart,
}

/// Statistics for the jitter buffer.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct JitterBufferStats {
    /// Total packets received.
    pub packets_received: u64,
    /// Packets output in order.
    pub packets_output: u64,
    /// Packets dropped: they arrived after their place in the sequence had
    /// gone out (a late packet, or a duplicate of one already output), or
    /// they jumped away from the numbering and were not confirmed as a
    /// restart: the stream went on, a jump too far from them started another
    /// run, or a new source or the end of the stream came first.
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
    /// Interarrival jitter of the current stream, in milliseconds
    /// (RFC 3550 A.8): how far the time between two packets' arrivals is
    /// from the time between their RTP timestamps, read at
    /// [`JitterBufferConfig::clock_rate`] and smoothed over the last sixteen
    /// packets or so. Every packet of the stream is measured against the one
    /// that arrived before it, late ones and copies included; jumped packets
    /// only once they are confirmed as a restart, and a copy of one that
    /// arrives before that not at all. A new source or a restart starts it
    /// again from zero.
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

    /// Set the clock rate of the stream's RTP timestamps, in Hz: what the
    /// jitter estimate ([`JitterBufferStats::jitter_ms`]) reads them at.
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
        // Keep the counts, but not what described the stream held.
        self.stats.buffer_level = 0;
        self.stats.jitter_ms = 0.0;
    }

    /// Where a 16-bit sequence number falls in the stream, extended with the
    /// count of wraps (RFC 3550 A.1): less than [`MAX_DROPOUT`] past the
    /// highest one received, or back within the reorder window
    /// (`max_packets`, kept within 100 to 32768). A packet from before a wrap
    /// that arrives after it lands in the cycle before, not 65536 ahead
    /// (#562). `None` for anything further off: a jump, which is a stray
    /// packet or a sender that restarted.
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
        // Jumped packets held are dropped there too, and counted.
        let out = self.take_remaining();
        self.state = JitterBufferState::default();
        // Measured across two streams, the step between their timestamps
        // would read as jitter.
        self.stats.jitter_ms = 0.0;
        out
    }

    /// The jumped packets held were not a restart: dropped, and counted.
    fn drop_jumped(&mut self) {
        self.stats.packets_dropped += self.state.jumped.len() as u64;
        self.state.jumped.clear();
    }

    /// How a jumped packet numbered `seq` stands to the run held: it joins
    /// the run if the run's numbers and its own fit in [`RUN_SPAN`], in
    /// whatever order they came.
    fn fit_run(&self, seq: u16) -> RunFit {
        let Some(&(first, _, _)) = self.state.jumped.first() else {
            return RunFit::Joins;
        };
        // Counted from the run's first packet, which is within RUN_SPAN of
        // every other, so a near number's offset is its true distance.
        let offset = |other: u16| i32::from(other.wrapping_sub(first.seq) as i16);
        let (mut low, mut high) = (offset(seq), offset(seq));
        for (held, _, _) in &self.state.jumped {
            if held.seq == seq {
                return RunFit::Copy;
            }
            low = low.min(offset(held.seq));
            high = high.max(offset(held.seq));
        }
        if high - low < i32::from(RUN_SPAN) {
            RunFit::Joins
        } else {
            RunFit::Apart
        }
    }

    /// Insert a packet, received at `now`, into the buffer at `ext_seq`.
    fn insert_packet(&mut self, buffer: Buffer, rtp: &RtpMeta, ext_seq: i64, now: Instant) {
        self.state.received += 1;
        self.measure_jitter(rtp.ts, now);

        // Initialize timing on first packet
        if self.state.first_packet_time.is_none() {
            self.state.first_packet_time = Some(now);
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
            },
        );

        self.stats.packets_received += 1;
        self.stats.buffer_level = self.buffer.len();
        if self.stats.buffer_level > self.stats.max_buffer_level {
            self.stats.max_buffer_level = self.stats.buffer_level;
        }
    }

    /// Measure the interarrival jitter (RFC 3550 A.8) with a packet of the
    /// stream stamped `ts` that arrived at `now`: the difference `D` between
    /// how far apart it and the packet before it arrived and how far apart
    /// their timestamps are, and `J += (|D| - J) / 16`. A packet may arrive
    /// after a later one, so the timestamp step is signed, and wraps.
    fn measure_jitter(&mut self, ts: u32, now: Instant) {
        if self.config.clock_rate == 0 {
            return;
        }
        let rate = f64::from(self.config.clock_rate);
        if let Some((before, before_ts)) = self.state.last_arrival {
            let apart = match now.checked_duration_since(before) {
                Some(after) => after.as_secs_f64(),
                None => -before.duration_since(now).as_secs_f64(),
            };
            let stamped = f64::from(ts.wrapping_sub(before_ts) as i32);
            let d = (apart * rate - stamped).abs();
            self.state.jitter += (d - self.state.jitter) / 16.0;
            self.stats.jitter_ms = self.state.jitter * 1000.0 / rate;
        }
        self.state.last_arrival = Some((now, ts));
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

    /// Check if buffering phase is complete at `now`.
    fn check_buffering_complete(&mut self, now: Instant) -> bool {
        if !self.state.buffering {
            return true;
        }

        if let Some(first_time) = self.state.first_packet_time {
            let elapsed = now.saturating_duration_since(first_time);
            if elapsed >= Duration::from_millis(self.config.latency_ms) {
                self.state.buffering = false;
                return true;
            }
        }

        false
    }

    /// The next packet in sequence, if it may leave at `now`. A gap in front
    /// of it is waited for `latency_ms` from when it was first seen (#562:
    /// the wait was measured from the stream's first packet, so after
    /// start-up every gap was given up at once and nothing was reordered).
    fn pop_due(&mut self, now: Instant) -> Option<Buffer> {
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
            let latency = Duration::from_millis(self.config.latency_ms);
            if now.saturating_duration_since(since) < latency {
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
        self.push_at(buffer, Instant::now())
    }

    /// [`push`](Self::push), with the packet received at `now`: the one
    /// clock the jitter buffer reads, passed in so that a test can set it
    /// rather than sleep (#660).
    fn push_at(&mut self, buffer: Buffer, now: Instant) -> Result<Output> {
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
                // The stream went on where it was: a jump held was a stray.
                self.drop_jumped();
                self.insert_packet(buffer, &rtp, ext, now);
            }
            None => match self.fit_run(rtp.seq) {
                RunFit::Copy => self.stats.packets_duplicate += 1,
                fit => {
                    if fit == RunFit::Apart {
                        // Too far from the run held: that was no restart
                        // (#659), and this may start one.
                        self.drop_jumped();
                    }
                    self.state.jumped.push((rtp, buffer, now));
                    if self.state.jumped.len() >= RESTART_RUN {
                        // Enough: the sender restarted its numbering. The
                        // run starts the new stream as it came, each packet
                        // when it arrived, sorted like any stream's first
                        // packets.
                        let run = std::mem::take(&mut self.state.jumped);
                        restarted.extend(self.restart());
                        for (rtp, packet, arrived) in run {
                            let ext = self.place(rtp.seq).expect("a new stream places a run");
                            self.insert_packet(packet, &rtp, ext, arrived);
                        }
                    }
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
            if self.check_buffering_complete(now) {
                while let Some(next) = self.pop_due(now) {
                    restarted.push(next);
                }
            }
            return Ok(Output::from(restarted));
        }

        // Check if buffering is complete
        if !self.check_buffering_complete(now) {
            return Ok(Output::none());
        }

        // One packet is the usual answer, and needs no list.
        let Some(first) = self.pop_due(now) else {
            return Ok(Output::none());
        };
        let Some(second) = self.pop_due(now) else {
            return Ok(Output::single(first));
        };
        let mut ready = vec![first, second];
        while let Some(next) = self.pop_due(now) {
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

        // Jumped packets the stream ended before confirming were strays:
        // dropped, and counted like them (review 1014).
        self.drop_jumped();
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
            jitter: self.state.jitter as u32,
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

    /// A flush is a seek: the packets held are from before it, and so is the
    /// numbering — the next packet is the first of a stream (#832).
    fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
        if matches!(event, Event::FlushStart) {
            self.reset();
        }
        Some(event)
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
#[non_exhaustive]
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
    /// The current stream's interarrival jitter in RTP timestamp units, as
    /// a receiver report carries it (RFC 3550 6.4.1).
    /// [`JitterBufferStats::jitter_ms`] is the same estimate in milliseconds.
    pub jitter: u32,
}

// ============================================================================
// Async Jitter Buffer
// ============================================================================

/// [`RtpJitterBuffer`] behind async methods, for a receive loop of the
/// caller's own.
///
/// Nothing in it waits or sets a timer. [`push`](Self::push) is
/// [`RtpJitterBuffer::push`], and [`recv`](Self::recv) returns the next
/// packet that may leave now, or `None` at once: the next in sequence, or
/// the first behind a gap that has been waited for `latency_ms`. Unlike
/// `push`, `recv` does not wait for the stream's first packets to be
/// collected either: a packet it takes fixes the start of the stream, so an
/// earlier one that arrives after it is late. A stream that stops behind a
/// gap keeps the packets behind it until the next `push`, a later `recv`
/// (on an interval shorter than `latency_ms`, say) or
/// [`flush`](Self::flush).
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

    /// Set the clock rate of the stream's RTP timestamps
    /// ([`RtpJitterBuffer::with_clock_rate`]).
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
    /// a gap whose wait has run out since. It does not wait, for the gap or
    /// for the stream's first packets to be collected.
    pub async fn recv(&mut self) -> Option<Buffer> {
        self.inner.pop_due(Instant::now())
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

    /// A sender that restarts its numbering, ahead or behind, is followed
    /// once five of its packets confirm it, and none of them is lost.
    /// Taken as the cycle before, the new numbers were all dropped as late,
    /// up to 32768 of them (#562); two in a row confirmed it, which a
    /// delayed pair of stale packets did too (#659).
    #[test]
    fn a_sender_that_restarts_its_numbering_is_followed() {
        for restart in [40000u16, 100] {
            let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
            let mut out = Vec::new();
            for seq in [1000u16, 1001, 1002]
                .into_iter()
                .chain(restart..restart + 4)
            {
                out.extend(jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap());
            }
            assert_eq!(seqs(&out), [1000, 1001, 1002], "held until confirmed");
            for seq in restart + 4..=restart + 6 {
                out.extend(jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap());
            }
            let want: Vec<u16> = [1000, 1001, 1002]
                .into_iter()
                .chain(restart..=restart + 6)
                .collect();
            assert_eq!(seqs(&out), want, "restarted at {restart}");
            assert_eq!(jb.stats().packets_dropped, 0);
            assert_eq!(jb.stats().packets_lost, 0);
        }
    }

    /// A restart's first packets may arrive out of order, copied or with one
    /// lost, and still confirm it: five different numbers in a stretch of
    /// ten. Required to follow one another as they arrived, one swap among
    /// them would drop the packets before it, all five here, where the two
    /// in a row of #562 reordered it.
    #[test]
    fn a_restart_that_arrives_out_of_order_loses_nothing() {
        let push_all = |jb: &mut RtpJitterBuffer, seqs: &[u16], out: &mut Vec<Buffer>| {
            for &seq in seqs {
                out.extend(jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap());
            }
        };
        let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
        let mut out = Vec::new();
        let swapped = [40000, 40001, 40002, 40004, 40003, 40005, 40006];
        push_all(&mut jb, &[1000, 1001, 1002], &mut out);
        push_all(&mut jb, &swapped, &mut out);
        let want: Vec<u16> = [1000, 1001, 1002]
            .into_iter()
            .chain(40000..=40006)
            .collect();
        assert_eq!(seqs(&out), want, "a swap among the first five");
        assert_eq!(jb.stats().packets_dropped, 0);
        assert_eq!(jb.stats().packets_lost, 0);

        // A copy does not make the run longer, and a packet lost among the
        // first ones is a gap in the new stream, waited for like any other.
        let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
        let mut out = Vec::new();
        push_all(
            &mut jb,
            &[1000, 1001, 1002, 100, 100, 101, 103, 104],
            &mut out,
        );
        assert_eq!(seqs(&out), [1000, 1001, 1002], "four different numbers");
        push_all(&mut jb, &[105], &mut out);
        assert_eq!(seqs(&out), [1000, 1001, 1002, 100, 101, 103, 104, 105]);
        assert_eq!(jb.stats().packets_duplicate, 1);
        assert_eq!(jb.stats().packets_dropped, 0);
        assert_eq!(jb.stats().packets_lost, 1, "102");

        // The stretch is ten numbers: 30000 and 30009 are in one run,
        // 30000 and 30010 are not, and the one too far starts another.
        for (far, confirmed) in [(30009u16, true), (30010, false)] {
            let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
            let mut out = Vec::new();
            let run = [30000, far - 3, far - 2, far - 1, far];
            push_all(&mut jb, &[0, 1, 2], &mut out);
            push_all(&mut jb, &run, &mut out);
            if confirmed {
                assert_eq!(seqs(&out), [0, 1, 2, 30000, 30006, 30007, 30008, 30009]);
                assert_eq!(jb.stats().packets_lost, 5, "30001 to 30005");
                assert_eq!(jb.stats().packets_dropped, 0);
            } else {
                assert_eq!(seqs(&out), [0, 1, 2], "30010 held");
                assert_eq!(jb.stats().packets_dropped, 4, "30000, 30007 to 30009");
            }
        }
    }

    /// A delayed pair of stale packets, back to back, is not a sender
    /// restart (#659). Two jumped packets in a row were taken for one: the
    /// stream was flushed and the stale pair went out after newer packets.
    /// A thousand back, the stream's next packet then joined the pair's
    /// "new" stream across a gap counted as lost; five thousand back, the
    /// stream's next two packets restarted it a second time.
    #[test]
    fn a_delayed_pair_of_stale_packets_is_not_a_restart() {
        for stale in [9000u16, 5000] {
            let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
            let mut out = Vec::new();
            let pair = [stale, stale + 1];
            for seq in (10000u16..=10002).chain(pair).chain(10003..=10005) {
                out.extend(jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap());
            }
            out.extend(jb.take_remaining());
            let want: Vec<u16> = (10000..=10005).collect();
            assert_eq!(seqs(&out), want, "a stale pair at {stale}");
            assert_eq!(jb.stats().packets_dropped, 2);
            assert_eq!(jb.stats().packets_lost, 0);
        }
    }

    /// Four jumped packets in a row are not yet a restart: the stream going
    /// on drops them, counted. A jumped packet far from the run drops it
    /// too, and starts a run of its own.
    #[test]
    fn a_run_short_of_a_restart_is_dropped() {
        let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
        let mut out = Vec::new();
        for seq in [0u16, 1, 2, 30000, 30001, 30002, 30003, 3, 4] {
            out.extend(jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap());
        }
        assert_eq!(seqs(&out), [0, 1, 2, 3, 4]);
        assert_eq!(jb.stats().packets_dropped, 4);
        assert_eq!(jb.stats().packets_lost, 0);

        for seq in [20000u16, 20001, 50000, 50001, 50002, 50003, 50004] {
            out.extend(jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap());
        }
        assert_eq!(seqs(&out[5..]), [50000, 50001, 50002, 50003, 50004]);
        assert_eq!(jb.stats().packets_dropped, 6);
    }

    /// A sender that restarts just below the highest number received is
    /// not seen as a jump (#660), as in RFC 3550 A.1: its numbers are placed
    /// among the old ones, and dropped as late until they pass the old
    /// highest. Documented beside the jump rule; this holds it there.
    #[test]
    fn a_restart_just_below_the_highest_is_taken_as_late() {
        let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
        let mut out = Vec::new();
        for seq in (1000u16..=1010).chain(1005..=1012) {
            out.extend(jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap());
        }
        let want: Vec<u16> = (1000..=1012).collect();
        assert_eq!(seqs(&out), want);
        assert_eq!(jb.stats().packets_dropped, 6, "1005 to 1010, late");
        assert_eq!(jb.stats().packets_lost, 0);
    }

    /// A restart confirmed while the old stream still holds packets behind
    /// a gap (#759): they go out first, in order, the gap counted as lost
    /// and the confirmed run not counted as dropped; the new stream is not
    /// let out with them, but waits its own start-up, which began when its
    /// first packet arrived. Every other restart test runs with no latency,
    /// so the old stream had nothing left when the run confirmed.
    #[test]
    fn a_restart_behind_a_gap_lets_the_old_stream_out_first() {
        let t0 = Instant::now();
        let push = |jb: &mut RtpJitterBuffer, seq: u16, ms: u64| {
            let now = t0 + Duration::from_millis(ms);
            jb.push_at(create_rtp_buffer(seq, 0, &[0]), now).unwrap()
        };

        // While the old stream's first packets are still collected.
        let mut jb = RtpJitterBuffer::new().with_latency_ms(10_000);
        let mut out = Vec::new();
        for seq in [0u16, 1, 3] {
            out.extend(push(&mut jb, seq, 0));
        }
        for (ms, seq) in (1..).zip(40000u16..=40003) {
            out.extend(push(&mut jb, seq, ms));
        }
        assert!(out.is_empty(), "nothing out before the fifth");
        out.extend(push(&mut jb, 40004, 5));
        assert_eq!(seqs(&out), [0, 1, 3], "the old stream, alone");
        let stats = jb.stats();
        assert_eq!(stats.packets_lost, 1, "2");
        assert_eq!(stats.packets_dropped, 0, "the run was a restart");
        assert_eq!(stats.packets_output, 3);
        assert_eq!(stats.source_changes, 0);
        // The new stream began with 40000, at 1 ms.
        out.extend(push(&mut jb, 40005, 10_000));
        assert_eq!(out.len(), 3, "the new stream's start-up runs to 10 001 ms");
        out.extend(push(&mut jb, 40006, 10_001));
        let want: Vec<u16> = [0, 1, 3].into_iter().chain(40000..=40006).collect();
        assert_eq!(seqs(&out), want);

        // Long after start-up, with a gap the old stream is waiting for.
        let mut jb = RtpJitterBuffer::new().with_latency_ms(10_000);
        let mut out = Vec::new();
        out.extend(push(&mut jb, 0, 0));
        out.extend(push(&mut jb, 1, 10_000));
        out.extend(push(&mut jb, 3, 10_001));
        assert_eq!(seqs(&out), [0, 1], "3 waits for 2");
        for (ms, seq) in (10_002..).zip(40000u16..=40003) {
            out.extend(push(&mut jb, seq, ms));
        }
        assert_eq!(out.len(), 2);
        out.extend(push(&mut jb, 40004, 10_006));
        assert_eq!(seqs(&out), [0, 1, 3], "3 leaves; 2 is given up");
        assert_eq!(jb.stats().packets_lost, 1);
        assert_eq!(jb.stats().packets_dropped, 0);
        out.extend(push(&mut jb, 40005, 20_001));
        assert_eq!(out.len(), 3, "the new stream's start-up runs to 20 002 ms");
        out.extend(push(&mut jb, 40006, 20_002));
        let want: Vec<u16> = [0, 1, 3].into_iter().chain(40000..=40006).collect();
        assert_eq!(seqs(&out), want);
    }

    /// One packet far off the stream is a stray: held to see whether four
    /// more close to it confirm it, then dropped when the stream goes on.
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
    /// lost without a trace (review 1014), a whole run of them as well; and
    /// so is one a new source ends.
    #[test]
    fn a_jump_at_the_end_of_the_stream_is_counted() {
        for jump in [&[30000u16][..], &[30000, 30001, 30002]] {
            let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
            let mut out = Vec::new();
            for &seq in [0u16, 1, 2].iter().chain(jump) {
                out.extend(jb.push(create_rtp_buffer(seq, 0, &[0])).unwrap());
            }
            out.extend(jb.take_remaining());
            assert_eq!(seqs(&out), [0, 1, 2]);
            assert_eq!(jb.stats().packets_dropped, jump.len() as u64);
        }

        let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
        let mut out = Vec::new();
        for seq in [0u16, 1, 2, 30000, 30001] {
            out.extend(jb.push(from_source(1, seq, 0, &[0])).unwrap());
        }
        out.extend(jb.push(from_source(2, 7, 0, &[0])).unwrap());
        assert_eq!(seqs(&out), [0, 1, 2, 7]);
        assert_eq!(jb.stats().packets_dropped, 2);
        assert_eq!(jb.stats().source_changes, 1);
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
        let taken = jb.pop_due(Instant::now()).expect("recv takes it");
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

    /// A seek drops the packets held and the numbering with them (#832): the
    /// next packet starts a stream, whatever its number, and is not held
    /// back as one that jumped.
    #[test]
    fn a_seek_drops_the_packets_held() {
        let mut jb = RtpJitterBuffer::new();
        for seq in [1_000u16, 1_001, 1_003, 30_000] {
            let out = Transform::transform(&mut jb, create_rtp_buffer(seq, 0, &[0])).unwrap();
            assert!(out.is_empty(), "still filling");
        }
        assert!(jb.handle_downstream_event(Event::FlushStart).is_some());
        assert_eq!(jb.stats().buffer_level, 0);
        assert!(Transform::flush(&mut jb).unwrap().is_empty());

        for seq in [20u16, 21] {
            Transform::transform(&mut jb, create_rtp_buffer(seq, 0, &[0])).unwrap();
        }
        let out: Vec<Buffer> = Transform::flush(&mut jb).unwrap().into_iter().collect();
        assert_eq!(seqs(&out), [20, 21]);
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
    /// given up the moment it appeared and nothing was ever reordered. The
    /// clock is passed in, so each wait is held to the millisecond and the
    /// test sleeps through none of it (#660).
    #[test]
    fn a_gap_long_after_start_up_is_still_waited_for() {
        let t0 = Instant::now();
        let push = |jb: &mut RtpJitterBuffer, seq: u16, ms: u64| {
            let now = t0 + Duration::from_millis(ms);
            jb.push_at(create_rtp_buffer(seq, 0, &[0]), now).unwrap()
        };
        let mut jb = RtpJitterBuffer::new().with_latency_ms(500);
        let mut out = Vec::new();
        out.extend(push(&mut jb, 0, 0));
        out.extend(push(&mut jb, 1, 499));
        assert!(out.is_empty(), "the first 500 ms are collected");
        // Start-up is long over: 0 and 1 go out, 3 waits for 2.
        out.extend(push(&mut jb, 3, 10_000));
        assert_eq!(seqs(&out), [0, 1]);
        out.extend(push(&mut jb, 2, 10_499));
        assert_eq!(seqs(&out), [0, 1, 2, 3], "reordered, not skipped");
        assert_eq!(jb.stats().packets_lost, 0);

        // A packet that never comes is given up once the wait has run out,
        // and everything behind it leaves together.
        out.extend(push(&mut jb, 5, 20_000));
        out.extend(push(&mut jb, 6, 20_499));
        assert_eq!(seqs(&out).len(), 4, "4 is waited for, from 5's arrival");
        out.extend(push(&mut jb, 7, 20_500));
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

    /// RFC 3550 A.8's estimate after `n` differences of `d` ms each.
    fn converging(d: f64, n: i32) -> f64 {
        d * (1.0 - (15.0f64 / 16.0).powi(n))
    }

    /// `stats().jitter_ms` is RFC 3550 A.8's interarrival jitter (#757): it
    /// was never computed, and read 0.0 whatever the network did.
    #[test]
    fn the_jitter_is_the_rfc3550_interarrival_estimate() {
        // 20 ms of 90 kHz timestamps between packets, and every other one
        // 10 ms late: each difference is 10 ms, and the estimate moves a
        // sixteenth of the way to it at every packet.
        let t0 = Instant::now();
        let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
        let mut jitter = Vec::new();
        for i in 0..64u16 {
            // The timestamps wrap past `u32::MAX` on the way.
            let ts = (u32::MAX - 10 * 1800).wrapping_add(u32::from(i) * 1800);
            let late = if i % 2 == 1 { 10 } else { 0 };
            let now = t0 + Duration::from_millis(u64::from(i) * 20 + late);
            let _ = jb.push_at(create_rtp_buffer(i, ts, &[0]), now).unwrap();
            jitter.push(jb.stats().jitter_ms);
        }
        assert_eq!(jitter[0], 0.0, "one packet measures nothing");
        for (n, &ms) in jitter.iter().enumerate() {
            let want = converging(10.0, n as i32);
            assert!(
                (ms - want).abs() < 1e-6,
                "after {n} differences: {ms}, not {want}"
            );
        }

        // The receiver report's field is the same estimate in timestamp
        // units (#822): towards 900 ticks of 90 kHz.
        let ticks = (jitter[63] * 90.0) as u32;
        assert!(ticks > 800, "{ticks}");
        let reported = jb.get_loss_info().jitter;
        assert!(reported.abs_diff(ticks) <= 1, "{reported}, not {ticks}");
        jb.reset();
        assert_eq!(jb.get_loss_info().jitter, 0);
    }

    /// The clock rate is what the timestamps are read at (#757): it was
    /// stored and never read. A 48 kHz stream paced exactly has no jitter
    /// read at 48 kHz; read at the default 90 kHz, every packet arrives
    /// 9.33 ms later than its timestamp says.
    #[test]
    fn the_clock_rate_is_what_the_timestamps_are_read_at() {
        let t0 = Instant::now();
        let feed = |mut jb: RtpJitterBuffer| {
            for i in 0..64u16 {
                let now = t0 + Duration::from_millis(u64::from(i) * 20);
                let packet = create_rtp_buffer(i, u32::from(i) * 960, &[0]);
                let _ = jb.push_at(packet, now).unwrap();
            }
            jb.stats().jitter_ms
        };
        let jb = RtpJitterBuffer::new().with_latency_ms(0);
        let at_48k = feed(jb.with_clock_rate(48_000));
        assert!(at_48k.abs() < 1e-9, "paced exactly: {at_48k}");
        let at_90k = feed(RtpJitterBuffer::new().with_latency_ms(0));
        let want = converging(20.0 - 960.0 / 90.0, 63);
        assert!((at_90k - want).abs() < 1e-6, "{at_90k}, not {want}");
    }

    /// A packet that arrives after a later one steps its timestamp back:
    /// a small negative step, not four billion ticks forward (the unsigned
    /// cast `RtcpHandler`'s estimate makes). Late, it is dropped, and still
    /// measured: RFC 3550 counts every packet that arrives.
    #[test]
    fn a_reordered_packet_moves_the_jitter_a_little() {
        let t0 = Instant::now();
        let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
        let mut jitter = Vec::new();
        let order = [0u16, 1, 2, 3, 4, 6, 5, 7, 8];
        for (slot, seq) in (0u64..).zip(order) {
            let now = t0 + Duration::from_millis(slot * 20);
            let packet = create_rtp_buffer(seq, u32::from(seq) * 1800, &[0]);
            let _ = jb.push_at(packet, now).unwrap();
            jitter.push(jb.stats().jitter_ms);
        }
        assert_eq!(jb.stats().packets_dropped, 1, "5 is late");
        // 6 is 20 ms early, 5 then 40 ms late against it, 7 20 ms early
        // against 5: each moves the estimate a sixteenth of the way.
        let six = 20.0 / 16.0;
        let five = six + (40.0 - six) / 16.0;
        let seven = five + (20.0 - five) / 16.0;
        for (got, want) in jitter[5..8].iter().zip([six, five, seven]) {
            assert!((got - want).abs() < 1e-6, "{got}, not {want}");
        }
        assert!(jitter[8] < seven, "then it settles: {}", jitter[8]);
    }

    /// The estimate is of one stream. A jumped packet that turns out to be a
    /// stray is not measured, and a new source starts the estimate again
    /// rather than measure the step between two senders' timestamps.
    #[test]
    fn the_jitter_is_measured_within_one_stream() {
        let t0 = Instant::now();
        let mut jb = RtpJitterBuffer::new().with_latency_ms(0);
        let mut push = |ssrc: u32, seq: u16, ts: u32, ms: u64| {
            let now = t0 + Duration::from_millis(ms);
            let _ = jb.push_at(from_source(ssrc, seq, ts, &[0]), now).unwrap();
            jb.stats().jitter_ms
        };
        for i in 0..4u16 {
            push(1, i, u32::from(i) * 1800, u64::from(i) * 20);
        }
        push(1, 30000, 7_777_777, 70);
        assert_eq!(push(1, 4, 4 * 1800, 80), 0.0, "the stray is not measured");
        assert!(
            (push(1, 5, 5 * 1800, 110) - 10.0 / 16.0).abs() < 1e-6,
            "10 ms late"
        );
        assert_eq!(push(2, 9000, 555, 120), 0.0, "a new stream");
        assert_eq!(push(2, 9001, 555 + 1800, 140), 0.0, "measured from 9000");
    }

    #[test]
    fn test_async_jitter_buffer_creation() {
        let ajb = AsyncJitterBuffer::new()
            .with_latency_ms(50)
            .with_max_packets(100);

        assert_eq!(ajb.stats().packets_received, 0);
    }
}
