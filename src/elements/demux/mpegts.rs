//! MPEG Transport Stream demultiplexer.
//!
//! This module provides an MPEG-TS demuxer that extracts elementary streams
//! (video, audio) from transport stream data.
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::elements::TsDemux;
//!
//! let mut demux = TsDemux::new();
//!
//! // Feed TS packets (188 bytes each)
//! while let Some(ts_data) = source.read().await? {
//!     for frame in demux.push(&ts_data)? {
//!         match frame.stream_type {
//!             TsStreamType::H264 => { /* video frame */ },
//!             TsStreamType::Aac => { /* audio frame */ },
//!             _ => {}
//!         }
//!     }
//! }
//! ```

use crate::buffer::{Buffer, MemoryHandle};
use crate::clock::ClockTime;
use crate::error::Result;
use crate::event::{
    Event, EventResult, SeekEvent, SeekFlags, SeekPosition, SeekType, SegmentFormat,
};
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::{BufferFlags, Metadata};

use mpeg2ts_reader::StreamType;
use mpeg2ts_reader::demultiplex::{
    self, DemuxContext, FilterChangeset, FilterRequest, NullPacketFilter, PacketFilter,
    PatPacketFilter, PmtPacketFilter,
};
use mpeg2ts_reader::pes::{self, ElementaryStreamConsumer, PesContents, PesHeader};
use mpeg2ts_reader::psi::pat::PAT_PID;

use std::collections::VecDeque;

use super::packed_audio::PackedAudio;
use crate::elements::streaming::m3u8::DISCONTINUITY_SEQUENCE;
use std::sync::{Arc, Mutex};

/// Size of a single MPEG-TS packet.
pub const TS_PACKET_SIZE: usize = 188;

// ============================================================================
// Byte index (time → offset, for seeking a fed demuxer)
// ============================================================================

/// Sparse time-to-byte index built from the PCR clock while demuxing (#163).
///
/// A *fed* demuxer cannot seek: it does not own the reader. What it can do is
/// tell the source **where** to seek, which needs a mapping from stream time
/// to byte offset. Bisection — the obvious way to build one — is
/// architecturally unavailable here: each probe would be a full flush round
/// trip through the executor. So the index is built passively from data that
/// already flows past, and answers with a single-shot estimate.
///
/// The anchors come from the PCR, not from PES PTS: PCR is denser (a
/// conformant stream repeats it at least every 100 ms), appears in the
/// adaptation field of packets we can parse without any PSI, and is present
/// from the first packet of the program rather than the first complete access
/// unit.
///
/// # Accuracy
///
/// A linear interpolation between anchors is exact for CBR (the overwhelmingly
/// common case for TS, which pads to a constant rate) and approximate for VBR
/// or ad-spliced streams. **The honesty does not come from the estimate**: it
/// comes from reporting the first PTS that actually arrives after the seek, so
/// an application learns where it really landed even when the guess was off.
#[derive(Debug, Default, Clone)]
pub struct TsByteIndex {
    /// `(stream time in nanoseconds, absolute byte offset)`, sorted.
    ///
    /// The time is the PCR itself, unwrapped — the same clock the PES
    /// timestamps run on, give or take the decoder delay. It used to be
    /// nanoseconds *since the first PCR seen*, while every seek target is an
    /// absolute PTS: the two only agree for a stream that starts at zero,
    /// which is what every test fixture did and what no broadcast or camera
    /// stream does. A capture starting ten hours into its clock looked up
    /// "ten hours" in an index that spanned sixty seconds and landed at the
    /// end of the file (#343).
    anchors: Vec<(u64, u64)>,
    /// The PCR clock, unwrapped across its 33-bit rollover. Deliberately
    /// *not* cleared by a flush: unwrapping the first post-seek PCR against
    /// the last pre-seek one is what keeps post-seek anchors on the same
    /// timeline as the ones before.
    pcr: Unwrap33,
    /// The previous PCR on this timeline, for [`Observed::Jump`]. Cleared by
    /// a flush — a seek is a jump the caller asked for.
    last_pcr: Option<u64>,
    /// The PID the first PCR came from. A multi-program stream carries one
    /// PCR per program; mixing two clocks into one index would corrupt it.
    pcr_pid: Option<u16>,
    /// Stream size in bytes, learned from the source's byte segment.
    total: Option<u64>,
}

/// What [`TsByteIndex::observe`] learned from one packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Observed {
    /// No PCR, or a PCR on another program's PID.
    Nothing,
    /// A PCR that continues the timeline.
    Pcr,
    /// A PCR that does not: it is further from the previous one than the
    /// threshold allows, in either direction. The raw 33-bit values either
    /// side of the jump.
    Jump { from: u64, to: u64 },
}

/// A 33-bit 90 kHz counter, unwrapped into a monotonic 64-bit tick count.
///
/// PTS, DTS and the PCR base are 33 bits, which is 26.5 hours at 90 kHz —
/// and encoders do not start at zero, so a 24/7 channel can roll over at any
/// moment of a session. Read raw, the timestamp then jumps back 26.5 hours:
/// a paced sink drops everything as late, and an audio sink sees a
/// discontinuity and restarts its timeline (#343).
///
/// The rule is the usual one: a new value is whichever of its 2³³-spaced
/// candidates lies nearest the previous one. That is right for any step
/// under 13 hours in either direction, so it survives reordering (a PTS
/// below the one before it) and seeks as well as the rollover.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct Unwrap33 {
    last: Option<u64>,
}

impl Unwrap33 {
    const WRAP: u64 = 1 << 33;

    /// The value congruent to `raw` (mod 2³³) nearest to `reference`.
    fn near(reference: u64, raw: u64) -> u64 {
        let raw = raw & (Self::WRAP - 1);
        let base = reference - (reference % Self::WRAP) + raw;
        let candidates = [
            base.checked_sub(Self::WRAP),
            Some(base),
            base.checked_add(Self::WRAP),
        ];
        candidates
            .into_iter()
            .flatten()
            .min_by_key(|c| c.abs_diff(reference))
            .unwrap_or(base)
    }

    /// Unwrap `raw` against the last value seen, and remember it.
    pub(super) fn unwrap(&mut self, raw: u64) -> u64 {
        let value = match self.last {
            Some(last) => Self::near(last, raw),
            None => raw & (Self::WRAP - 1),
        };
        self.last = Some(value);
        value
    }

    /// Start over: the next value is taken as it is. For a timeline that has
    /// nothing to do with the one before.
    pub(super) fn restart(&mut self) {
        self.last = None;
    }
}

/// 90 kHz ticks → ns, exactly: 1e9 / 90_000 = 100_000 / 9.
pub(super) fn ticks_to_ns(ticks: u64) -> u64 {
    (ticks as u128 * 100_000 / 9) as u64
}

impl TsByteIndex {
    /// Anchors closer together than this are redundant for a linear estimate.
    const MIN_SPACING_NS: u64 = 100_000_000;
    /// Above this the index is decimated (every other anchor dropped), which
    /// halves the resolution and doubles the span it can cover.
    const MAX_ANCHORS: usize = 8192;

    /// Number of anchors currently held.
    pub fn len(&self) -> usize {
        self.anchors.len()
    }

    /// Whether the index holds no anchors at all.
    pub fn is_empty(&self) -> bool {
        self.anchors.is_empty()
    }

    /// Record the stream's total size, learned from a byte-format segment.
    pub fn set_total(&mut self, total: Option<u64>) {
        if let Some(t) = total.filter(|t| *t > 0) {
            self.total = Some(t);
        }
    }

    /// Scan one 188-byte packet at absolute `offset` and record its PCR.
    ///
    /// `jump` is how far a PCR may be from the one before it and still be the
    /// same timeline; `None` never reports a jump.
    fn observe(&mut self, packet: &[u8], offset: u64, jump: Option<u64>) -> Observed {
        let Some((pid, raw)) = packet_pcr(packet) else {
            return Observed::Nothing;
        };
        match self.pcr_pid {
            Some(locked) if locked != pid => return Observed::Nothing,
            Some(_) => {}
            None => self.pcr_pid = Some(pid),
        }
        // Judged on the raw distance round the 33-bit circle, before
        // unwrapping: a rollover is two adjacent ticks, not a jump.
        if let (Some(last), Some(limit)) = (self.last_pcr, jump) {
            let forward = raw.wrapping_sub(last) & (Unwrap33::WRAP - 1);
            if forward.min(Unwrap33::WRAP - forward) > limit {
                // The caller decides what a jump means; the index only
                // reports it, and has recorded nothing from this packet yet.
                return Observed::Jump {
                    from: last,
                    to: raw,
                };
            }
        }
        self.last_pcr = Some(raw);
        let pcr = self.pcr.unwrap(raw);
        self.insert(ticks_to_ns(pcr), offset);
        Observed::Pcr
    }

    /// A flush: the next PCR may be anywhere (a seek is a jump the caller
    /// asked for), but it is still on this timeline — the anchors and the
    /// unwrap reference stay.
    fn expect_any_pcr(&mut self) {
        self.last_pcr = None;
    }

    /// A discontinuity: what follows is another timeline. The anchors place
    /// times on the old one and are no use for the new; the PCR may come from
    /// a different PID. Only the stream size survives.
    fn new_timeline(&mut self) {
        self.anchors.clear();
        self.pcr.restart();
        self.last_pcr = None;
        self.pcr_pid = None;
    }

    fn insert(&mut self, time_ns: u64, offset: u64) {
        let pos = self.anchors.partition_point(|(t, _)| *t < time_ns);
        // Redundant against either neighbour: a linear estimate gains nothing.
        let crowded = |(t, _): &(u64, u64)| t.abs_diff(time_ns) < Self::MIN_SPACING_NS;
        if pos > 0 && crowded(&self.anchors[pos - 1]) {
            return;
        }
        if pos < self.anchors.len() && crowded(&self.anchors[pos]) {
            return;
        }
        self.anchors.insert(pos, (time_ns, offset));
        if self.anchors.len() > Self::MAX_ANCHORS {
            let mut keep = false;
            self.anchors.retain(|_| {
                keep = !keep;
                keep
            });
        }
    }

    /// Estimate the byte offset holding `target_ns` of stream time.
    ///
    /// `None` when the index is too thin to interpolate — fewer than two
    /// anchors, i.e. under ~200 ms of stream seen. The caller must not invent
    /// an offset in that case; refusing the seek is the honest answer.
    ///
    /// The result is clamped to the stream size (when known) and snapped down
    /// to a 188-byte packet boundary, so the source resumes at a sync byte.
    pub fn estimate_byte_offset(&self, target_ns: u64) -> Option<u64> {
        if self.anchors.len() < 2 {
            return None;
        }
        let (first_t, first_o) = self.anchors[0];
        let n = self.anchors.len();
        let raw = if target_ns <= first_t {
            first_o
        } else {
            // Interpolate within the bracketing pair, or extrapolate along the
            // last one when the target is past everything seen so far — which
            // is the normal case for a forward seek into unread data.
            let i = self.anchors.partition_point(|(t, _)| *t <= target_ns);
            let (lo, hi) = if i >= n { (n - 2, n - 1) } else { (i - 1, i) };
            interpolate(self.anchors[lo], self.anchors[hi], target_ns)
        };
        let clamped = match self.total {
            Some(total) => raw.min(total.saturating_sub(TS_PACKET_SIZE as u64)),
            None => raw,
        };
        Some(clamped / TS_PACKET_SIZE as u64 * TS_PACKET_SIZE as u64)
    }
}

/// Linear interpolation (or extrapolation) of an offset at `target`.
fn interpolate((t0, o0): (u64, u64), (t1, o1): (u64, u64), target: u64) -> u64 {
    if t1 <= t0 {
        return o1;
    }
    let span_t = (t1 - t0) as u128;
    let span_o = o1.saturating_sub(o0) as u128;
    let into = (target.saturating_sub(t0)) as u128;
    let offset = o0 as u128 + span_o * into / span_t;
    offset.min(u64::MAX as u128) as u64
}

/// Extract `(PID, PCR base)` from a TS packet's adaptation field.
///
/// The PCR base is the 33-bit 90 kHz counter; the 9-bit 27 MHz extension is
/// deliberately discarded — it buys 11 ns of precision on an estimate whose
/// error is measured in packets.
fn packet_pcr(packet: &[u8]) -> Option<(u16, u64)> {
    if packet.len() < TS_PACKET_SIZE || packet[0] != 0x47 {
        return None;
    }
    // adaptation_field_control: 0b10 = AF only, 0b11 = AF + payload.
    let afc = (packet[3] >> 4) & 0b11;
    if afc != 0b10 && afc != 0b11 {
        return None;
    }
    let af_len = packet[4] as usize;
    // Need the flags byte plus 6 PCR bytes, all inside the packet.
    if af_len < 7 || 5 + af_len > TS_PACKET_SIZE {
        return None;
    }
    if packet[5] & 0x10 == 0 {
        return None; // PCR_flag clear
    }
    let pid = (((packet[1] & 0x1F) as u16) << 8) | packet[2] as u16;
    let b = &packet[6..12];
    let base = ((b[0] as u64) << 25)
        | ((b[1] as u64) << 17)
        | ((b[2] as u64) << 9)
        | ((b[3] as u64) << 1)
        | ((b[4] as u64) >> 7);
    Some((pid, base))
}

/// Continuity counters, watched ahead of the parser, for the one case it
/// cannot judge: a counter that restarts exactly where a PES begins.
///
/// A counter that does not follow the one before it means packets are
/// missing, and the parser answers by dropping the PES it was assembling —
/// right when the hole is in the middle of it. But the commonest counter
/// jump in the world is not a loss at all. An HLS packager that writes each
/// segment with a fresh muxer starts every PID at zero again, so at every
/// segment join the counters jump on the first packet of the new segment —
/// which starts a PES, because a segment starts on one. The PES that was
/// being assembled is the last of the old segment, and it is whole; nothing
/// marks its end but the start of the next. Dropping it loses the last
/// access unit of every stream at every join.
///
/// So a jump on a packet with `payload_unit_start_indicator` is told apart:
/// the unit in flight is judged by its own contents, not by the counter.
/// ffmpeg and GStreamer both read a stream this way.
#[derive(Default)]
struct Continuity {
    pids: std::collections::HashMap<u16, PidContinuity>,
}

struct PidContinuity {
    counter: u8,
    /// Payload bytes the PES now in flight said it has; `None` for an
    /// unbounded one (video, normally), which says nothing.
    declared: Option<usize>,
}

/// A counter restarted on the packet that starts a PES.
struct UnitRestart {
    pid: u16,
    /// What the PES before it declared: see [`PidContinuity::declared`].
    declared: Option<usize>,
}

impl Continuity {
    /// Look at one packet, before the parser does. The rule for "follows"
    /// is the parser's own: the counter advances only on packets with a
    /// payload.
    fn observe(&mut self, packet: &[u8]) -> Option<UnitRestart> {
        if packet.len() < TS_PACKET_SIZE || packet[0] != 0x47 {
            return None;
        }
        let pid = (((packet[1] & 0x1F) as u16) << 8) | packet[2] as u16;
        if pid == 0x1FFF {
            return None; // null packets carry no counter worth the name
        }
        let unit_start = packet[1] & 0x40 != 0;
        let has_payload = packet[3] & 0x10 != 0;
        let counter = packet[3] & 0x0F;
        let starts = (unit_start && has_payload).then(|| pes_declared_payload(packet));

        let Some(state) = self.pids.get_mut(&pid) else {
            self.pids.insert(
                pid,
                PidContinuity {
                    counter,
                    declared: starts.flatten(),
                },
            );
            return None;
        };
        let follows = if has_payload {
            counter == (state.counter + 1) & 0x0F
        } else {
            counter == state.counter
        };
        state.counter = counter;
        let starts = starts?;
        let before = std::mem::replace(&mut state.declared, starts);
        (!follows).then_some(UnitRestart {
            pid,
            declared: before,
        })
    }

    fn clear(&mut self) {
        self.pids.clear();
    }
}

/// The payload length the PES starting in `packet` declares, if it declares
/// one: `PES_packet_length` less the optional header it also counts.
fn pes_declared_payload(packet: &[u8]) -> Option<usize> {
    let at = match (packet[3] >> 4) & 0b11 {
        0b01 => 4,
        0b11 => 5 + packet[4] as usize,
        _ => return None,
    };
    let pes = packet.get(at..)?;
    if pes.len() < 9 || pes[..3] != [0, 0, 1] {
        return None;
    }
    let length = usize::from(u16::from_be_bytes([pes[4], pes[5]]));
    if length == 0 {
        return None; // unbounded
    }
    match pes[3] {
        // Stream ids with no optional header (ISO/IEC 13818-1 table 2-21):
        // everything after the length is payload.
        0xBC | 0xBE | 0xBF | 0xF0 | 0xF1 | 0xF2 | 0xF8 | 0xFF => Some(length),
        _ => length.checked_sub(3 + pes[8] as usize),
    }
}

/// Find a packet boundary in `data`, confirmed by the sync bytes that should
/// follow it.
///
/// A lone 0x47 is worth nothing — it is a perfectly ordinary payload byte, and
/// locking onto one mid-packet desynchronises the parser for the rest of the
/// stream. This checks up to three packets ahead, using as many as the data
/// actually contains (a 200-byte read can only confirm one).
fn find_sync(data: &[u8]) -> Option<usize> {
    const CONFIRM: usize = 3;
    for start in 0..data.len() {
        if data[start] != 0x47 {
            continue;
        }
        let confirmed = (1..CONFIRM).all(|k| {
            let at = start + k * TS_PACKET_SIZE;
            // Beyond the data is "not contradicted", not "confirmed" — with
            // short reads there is nothing else to go on.
            at >= data.len() || data[at] == 0x47
        });
        if confirmed {
            return Some(start);
        }
    }
    None
}

// ============================================================================
// Stream Types
// ============================================================================

/// MPEG-TS stream type classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TsStreamType {
    /// H.264/AVC video.
    H264,
    /// H.265/HEVC video.
    H265,
    /// MPEG-2 video.
    Mpeg2Video,
    /// AAC audio (ADTS).
    AacAdts,
    /// AAC audio (LATM).
    AacLatm,
    /// MPEG audio (layer 1/2/3).
    MpegAudio,
    /// AC-3 audio.
    Ac3,
    /// Private data stream.
    PrivateData,
    /// Unknown or unsupported stream type.
    Unknown(u8),
}

impl TsStreamType {
    /// The pipeline's video codec for this stream type, if it is video (#238).
    ///
    /// MPEG-2 video has no `VideoCodec` variant, so it stays undeclared rather
    /// than being labelled as something it is not.
    fn video_codec(&self) -> Option<crate::format::VideoCodec> {
        use crate::format::VideoCodec;
        Some(match self {
            Self::H264 => VideoCodec::H264,
            Self::H265 => VideoCodec::H265,
            _ => return None,
        })
    }

    /// The pipeline's audio codec for this stream type, if it is audio (#238).
    fn audio_codec(&self) -> Option<crate::format::AudioCodec> {
        use crate::format::AudioCodec;
        Some(match self {
            Self::AacAdts | Self::AacLatm => AudioCodec::Aac,
            Self::MpegAudio => AudioCodec::Mp3,
            // `AudioCodec::Eac3` covers plain AC-3 as well (#311).
            Self::Ac3 => AudioCodec::Eac3,
            _ => return None,
        })
    }
}

impl From<StreamType> for TsStreamType {
    fn from(st: StreamType) -> Self {
        match st {
            StreamType::H264 => TsStreamType::H264,
            StreamType::H265 => TsStreamType::H265,
            StreamType::H262 => TsStreamType::Mpeg2Video,
            StreamType::ADTS => TsStreamType::AacAdts,
            StreamType::LATM => TsStreamType::AacLatm,
            StreamType::ISO_11172_AUDIO | StreamType::ISO_138183_AUDIO => TsStreamType::MpegAudio,
            StreamType::H222_0_PES_PRIVATE_DATA => TsStreamType::PrivateData,
            other => TsStreamType::Unknown(other.0),
        }
    }
}

impl TsStreamType {
    /// Returns true if this is a video stream type.
    pub fn is_video(&self) -> bool {
        matches!(
            self,
            TsStreamType::H264 | TsStreamType::H265 | TsStreamType::Mpeg2Video
        )
    }

    /// Returns true if this is an audio stream type.
    pub fn is_audio(&self) -> bool {
        matches!(
            self,
            TsStreamType::AacAdts
                | TsStreamType::AacLatm
                | TsStreamType::MpegAudio
                | TsStreamType::Ac3
        )
    }
}

// ============================================================================
// Elementary Stream Frame
// ============================================================================

/// A frame extracted from an elementary stream.
#[derive(Debug)]
pub struct TsFrame {
    /// The buffer containing the frame data.
    pub buffer: Buffer,
    /// The PID of the elementary stream.
    pub pid: u16,
    /// The stream type.
    pub stream_type: TsStreamType,
    /// Presentation timestamp (if available).
    pub pts: Option<ClockTime>,
    /// Decode timestamp (if available).
    pub dts: Option<ClockTime>,
}

// ============================================================================
// Program Information
// ============================================================================

/// Information about a program in the transport stream.
#[derive(Debug, Clone)]
pub struct TsProgram {
    /// Program number.
    pub program_number: u16,
    /// PMT PID.
    pub pmt_pid: u16,
    /// Elementary streams in this program.
    pub streams: Vec<TsElementaryStream>,
}

/// Information about an elementary stream.
#[derive(Debug, Clone)]
pub struct TsElementaryStream {
    /// Elementary stream PID.
    pub pid: u16,
    /// Stream type.
    pub stream_type: TsStreamType,
    /// Original MPEG-TS stream type code.
    pub stream_type_code: u8,
}

// ============================================================================
// Statistics
// ============================================================================

/// Statistics for the TS demuxer.
#[derive(Debug, Clone, Default)]
pub struct TsDemuxStats {
    /// Total TS packets processed.
    pub packets_processed: u64,
    /// Total bytes processed.
    pub bytes_processed: u64,
    /// PES packets extracted.
    pub pes_packets: u64,
    /// Video frames extracted.
    pub video_frames: u64,
    /// Audio frames extracted.
    pub audio_frames: u64,
    /// Sync errors (invalid sync bytes).
    pub sync_errors: u64,
}

// ============================================================================
// Output Queue (shared between demuxer and consumers)
// ============================================================================

/// Access units extracted by the collectors, not yet turned into buffers.
///
/// A collector does not allocate. It appends each access unit's bytes to
/// `bytes` and records where they are; [`TsDemux::take_frames`] then copies
/// the whole run into **one** arena slot and hands every frame out as a slice
/// of it — the same shape the RTP payloaders use, for the same reason.
///
/// One input buffer routinely holds dozens of access units: 64 KiB of
/// 128 kbit/s audio is four seconds, some 190 frames. With a slot per frame, all
/// of them are alive at once before the first is routed, and the arena — 64
/// slots standalone, or the executor's budget, which counts buffers *in
/// flight downstream* and knows nothing of a batch — ran out mid-call. The
/// collector's answer to an exhausted arena was to drop the access unit
/// without a word. Splitting ADTS into one buffer per frame (#342) made that
/// four times as likely, which is how it was found. A slot per call is
/// within the budget by construction: every live buffer pins at most one.
///
/// Two costs are accepted for that, knowingly. Every access unit is copied
/// **twice** — collector to `bytes`, `bytes` to the slot — where there used
/// to be one copy; for audio that is nothing, for high-bitrate video it
/// doubles the demuxer's memcpy, and reserving the slot before the
/// collectors run would win it back if a profile ever points here. And a
/// slot is shared by **every PID** in the call, so one audio frame held
/// downstream keeps the video access unit that arrived beside it alive: the
/// number of slots pinned is bounded, the bytes behind each are whatever the
/// call brought.
#[derive(Default)]
struct Staging {
    bytes: Vec<u8>,
    frames: VecDeque<StagedFrame>,
    /// The PES clock, unwrapped across its 33-bit rollover and shared by
    /// every PID: a program's streams run on one clock, and a PES's PTS and
    /// DTS must land in the same epoch. Kept across a flush, like the PCR
    /// index and for the same reason — the first post-seek timestamp is
    /// unwrapped against the last pre-seek one.
    clock: Unwrap33,
    /// Counts discontinuities. A collector that has not emitted since the
    /// count last moved flags its next access unit `DISCONT`, so every PID's
    /// first buffer on a new timeline says so.
    timeline: u64,
}

impl Staging {
    /// Drop what is staged without forgetting where in time the stream is.
    fn clear_frames(&mut self) {
        self.bytes.clear();
        self.frames.clear();
    }
}

/// One access unit in [`Staging::bytes`], with everything known about it.
struct StagedFrame {
    start: usize,
    len: usize,
    pid: u16,
    stream_type: TsStreamType,
    pts: Option<ClockTime>,
    dts: Option<ClockTime>,
    metadata: Metadata,
}

type OutputQueue = Arc<Mutex<Staging>>;
type SharedStats = Arc<Mutex<TsDemuxStats>>;

// ============================================================================
// Elementary Stream Consumer Implementation
// ============================================================================

/// Consumer that collects PES data into frames.
///
/// A thin handle: the state lives behind an `Arc` the demuxer also holds, so
/// [`TsDemux::flush`] can reach the access unit a collector is still
/// assembling. mpeg2ts_reader ends a PES only when the *next* one on the same
/// PID starts, so without that the last access unit of every stream was never
/// emitted (#342).
pub struct FrameCollector {
    state: SharedCollector,
}

/// A collector's state, shared with the demuxer that owns the parser.
type SharedCollector = Arc<Mutex<CollectorState>>;

struct CollectorState {
    pid: u16,
    stream_type: TsStreamType,
    output: OutputQueue,
    stats: SharedStats,
    current_data: Vec<u8>,
    current_pts: Option<u64>,
    current_dts: Option<u64>,
    /// Audio framing state; only used for [`TsStreamType::AacAdts`] and
    /// [`TsStreamType::MpegAudio`].
    frames: FrameSplitter,
    /// Access-unit assembly; only used for H.264 and H.265.
    au: AuAssembler,
    /// The [`Staging::timeline`] this collector last emitted on.
    timeline: u64,
}

/// Putting H.264/H.265 access units back together when a PES packet is not
/// one.
///
/// "One PES, one frame" is how most muxers write video and is not something
/// the format promises. A PES timestamp refers to the first access unit that
/// *commences* in the packet (ISO/IEC 13818-1 §2.4.3.7); where the packet
/// boundaries fall in the byte stream is the muxer's business. Some put them
/// a little late: each packet opens with the tail of the previous picture
/// and only then the delimiter that starts its own. Read as one frame per
/// packet, such a stream hands the decoder a keyframe with its end missing
/// and then a frame that begins with the end of another — every access unit
/// refused, a black screen, and nothing wrong with the stream. (Found on the
/// advertisement a live service stitches in front of its streams, which is
/// to say on the first thing a viewer is sent.)
///
/// What does mark the boundaries is the **access unit delimiter**, which a
/// transport stream's video is required to carry. So once a stream has shown
/// one, units are cut at delimiters and nowhere else: bytes ahead of a
/// packet's first delimiter finish the unit before, and the packet's
/// timestamp goes to the unit that delimiter opens. A stream that never
/// shows one — this crate's own muxer writes none — is taken at its packets'
/// word, as before.
#[derive(Default)]
struct AuAssembler {
    /// The stream marks its own boundaries: it has shown a delimiter.
    delimited: bool,
    /// A unit is being assembled: its delimiter has been seen. False at the
    /// start and after a loss, when what arrives first is the tail of a unit
    /// whose head did not.
    open: bool,
    pending: Vec<u8>,
    /// Timestamps of the PES the pending unit started in, in nanoseconds.
    pts: Option<u64>,
    dts: Option<u64>,
}

impl AuAssembler {
    /// Past this, what is being assembled is not an access unit: the stream
    /// stopped sending delimiters after having sent some.
    const MAX_UNIT: usize = 32 << 20;

    /// Forget the unit being assembled: part of it is not coming.
    fn lose(&mut self) {
        self.open = false;
        self.pending.clear();
    }

    /// Where access units begin in `data`: the offset of each delimiter's
    /// start code.
    fn delimiters(data: &[u8], hevc: bool) -> Vec<usize> {
        let mut found = Vec::new();
        let mut at = 0;
        while let Some(zeros) = data[at..].windows(3).position(|w| w == [0, 0, 1]) {
            let code = at + zeros;
            let Some(header) = data.get(code + 3) else {
                break;
            };
            let delimiter = if hevc {
                (header >> 1) & 0x3F == 35
            } else {
                header & 0x1F == 9
            };
            if delimiter {
                // A four-byte start code's leading zero goes with it.
                let lead = usize::from(code > 0 && data[code - 1] == 0);
                found.push(code - lead);
            }
            at = code + 3;
        }
        found
    }
}

/// What it takes to turn framed-audio PES packets into one buffer per frame:
/// ADTS (#342) and MPEG audio (#323).
///
/// Such a PES is not an access unit: it routinely carries several frames,
/// each behind its own header, under one PES timestamp — and a frame may
/// start in one PES and end in the next.
#[derive(Default)]
struct FrameSplitter {
    /// The head of a frame that did not finish in the previous PES.
    carry: Vec<u8>,
    /// Frame timestamps, counted from the last PES that brought one.
    clock: crate::codec::adts::AdtsClock,
    /// Rate-limits the lost-sync warning.
    resyncs: u64,
}

impl FrameSplitter {
    /// Forget the stream position: the next frames are unstamped until a PES
    /// timestamp re-anchors them.
    fn reset(&mut self) {
        self.carry.clear();
        self.clock.lose_time();
    }
}

/// The two audio framings a transport stream carries with a header on every
/// frame, and what [`FrameSplitter`] needs to know of each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Framing {
    /// AAC in ADTS (stream type 0x0F).
    Adts,
    /// MPEG-1/2 audio, Layers I–III (0x03/0x04).
    Mpa,
}

/// What a frame header says, as far as splitting goes.
struct FrameHead {
    len: usize,
    rate: u32,
    samples: u32,
}

impl Framing {
    fn of(stream_type: TsStreamType) -> Option<Self> {
        match stream_type {
            TsStreamType::AacAdts => Some(Self::Adts),
            TsStreamType::MpegAudio => Some(Self::Mpa),
            _ => None,
        }
    }

    fn header_len(self) -> usize {
        match self {
            Self::Adts => crate::codec::adts::HEADER_LEN,
            Self::Mpa => crate::codec::mpa::HEADER_LEN,
        }
    }

    /// The longest frame a header can describe: ADTS's 13-bit length field;
    /// for MPEG audio, [`crate::codec::mpa::MAX_FRAME_LEN`]. A carry longer
    /// than this is not the head of a frame.
    fn max_frame(self) -> usize {
        match self {
            Self::Adts => 0x1FFF,
            Self::Mpa => crate::codec::mpa::MAX_FRAME_LEN,
        }
    }

    fn parse(self, data: &[u8]) -> Option<FrameHead> {
        match self {
            Self::Adts => crate::codec::adts::AdtsHeader::parse(data).map(|h| FrameHead {
                len: h.frame_len,
                rate: h.config.sample_rate(),
                samples: h.samples(),
            }),
            Self::Mpa => crate::codec::mpa::MpaHeader::parse(data).map(|h| FrameHead {
                len: h.frame_len,
                rate: h.sample_rate,
                samples: h.samples(),
            }),
        }
    }

    fn find_sync(self, data: &[u8]) -> Option<usize> {
        match self {
            Self::Adts => crate::codec::adts::find_sync(data),
            Self::Mpa => crate::codec::mpa::find_sync(data),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Adts => "AAC/ADTS",
            Self::Mpa => "MPEG audio",
        }
    }
}

impl FrameCollector {
    /// `timeline` is the one this collector counts itself as already on: its
    /// first access unit is flagged `DISCONT` only if the stream's timeline
    /// has moved on from that by the time it is emitted.
    fn new(
        pid: u16,
        stream_type: TsStreamType,
        output: OutputQueue,
        stats: SharedStats,
        timeline: u64,
    ) -> Self {
        Self {
            state: Arc::new(Mutex::new(CollectorState {
                pid,
                stream_type,
                output,
                stats,
                current_data: Vec::new(),
                current_pts: None,
                current_dts: None,
                frames: FrameSplitter::default(),
                au: AuAssembler::default(),
                timeline,
            })),
        }
    }

    /// The handle the demuxer keeps, to flush this collector at end of stream.
    fn shared(&self) -> SharedCollector {
        self.state.clone()
    }
}

impl CollectorState {
    fn discard(&mut self) {
        self.current_data.clear();
        self.current_pts = None;
        self.current_dts = None;
    }

    /// The counters restarted on the packet that starts the next PES (see
    /// [`Continuity`]). What is in flight ended where that one begins, so it
    /// is complete — unless it said how long it would be and is not: then
    /// the packets that are missing were its own, and it goes the way of any
    /// other damaged unit.
    fn close_at_restart(&mut self, declared: Option<usize>) {
        match declared {
            Some(declared) if self.current_data.len() < declared => {
                tracing::debug!(
                    "tsdemux: PID {:#x}: PES cut short ({} of {declared} bytes) — dropped",
                    self.pid,
                    self.current_data.len()
                );
                self.discard();
            }
            _ => self.finish(),
        }
        // Either way a frame that was waiting for its other half is not
        // getting it from the far side of a counter jump.
        self.frames.reset();
        self.au.lose();
    }

    /// The stream — or this stretch of it — is over: the PES being assembled
    /// is complete, and so is the access unit it ends.
    ///
    /// [`flush_frame`](Self::flush_frame) is "this PES is complete", which
    /// for delimited video is not the same thing: the unit it ends is only
    /// known to be whole when the next delimiter arrives, or when nothing
    /// more is coming. This is the second case.
    fn finish(&mut self) {
        self.flush_frame();
        self.finish_unit();
    }

    /// Emit the access unit being assembled, if there is one.
    fn finish_unit(&mut self) {
        if self.au.open && !self.au.pending.is_empty() {
            let unit = std::mem::take(&mut self.au.pending);
            let (pts, dts) = (self.au.pts, self.au.dts);
            self.emit(&unit, pts, dts, None);
            // Keep the allocation for the next one.
            self.au.pending = unit;
        }
        self.au.lose();
    }

    /// A finished video PES: cut it into access units at the delimiters, or
    /// take it as one when the stream has none. See [`AuAssembler`].
    fn flush_video(&mut self) {
        let pts = self.current_pts.map(ticks_to_ns);
        let dts = self.current_dts.map(ticks_to_ns);
        let data = std::mem::take(&mut self.current_data);
        let starts = AuAssembler::delimiters(&data, self.stream_type == TsStreamType::H265);

        if !self.au.delimited && starts.is_empty() {
            self.emit(&data, pts, dts, None);
        } else {
            self.au.delimited = true;
            let mut at = 0;
            // The PES timestamp is the first unit's that starts here.
            let mut stamps = Some((pts, dts));
            for start in starts {
                if self.au.open {
                    self.au.pending.extend_from_slice(&data[at..start]);
                }
                self.finish_unit();
                let (pts, dts) = stamps.take().unwrap_or((None, None));
                self.au.open = true;
                self.au.pts = pts;
                self.au.dts = dts;
                at = start;
            }
            if self.au.open {
                self.au.pending.extend_from_slice(&data[at..]);
            }
            if self.au.pending.len() > AuAssembler::MAX_UNIT {
                tracing::warn!(
                    "tsdemux: PID {:#x} stopped sending access unit delimiters — \
                     going back to one unit per PES",
                    self.pid
                );
                self.au = AuAssembler::default();
            }
        }
        // Keep the allocation for the next PES.
        self.current_data = data;
    }

    /// The PES being assembled is complete: turn it into output.
    fn flush_frame(&mut self) {
        if self.current_data.is_empty() {
            return;
        }
        self.stats.lock().unwrap().pes_packets += 1;

        if let Some(framing) = Framing::of(self.stream_type) {
            self.flush_framed(framing);
        } else if matches!(self.stream_type, TsStreamType::H264 | TsStreamType::H265) {
            self.flush_video();
        } else {
            let pts = self.current_pts.map(ticks_to_ns);
            let dts = self.current_dts.map(ticks_to_ns);
            let data = std::mem::take(&mut self.current_data);
            self.emit(&data, pts, dts, None);
            // Keep the allocation for the next access unit.
            self.current_data = data;
        }
        self.discard();
    }

    /// Split a finished ADTS or MPEG audio PES into its frames, one buffer
    /// each.
    ///
    /// The PES timestamp belongs to the first frame that *starts* in the PES
    /// (ISO/IEC 13818-1 §2.4.3.7). So a frame completed here out of the
    /// previous PES's tail is stamped from the old anchor, and the count
    /// restarts at the PES timestamp for the frame after it.
    ///
    /// The frame header **stays on the buffer**. It is how a transport stream
    /// carries the codec — `TsMuxElement` takes the same bytes back, so
    /// `tsdemux → tsmux` remuxes without re-wrapping — and it is the only
    /// place the stream's configuration is written down, which is what lets
    /// that configuration change mid-stream.
    fn flush_framed(&mut self, framing: Framing) {
        let pes_pts = self.current_pts.map(ticks_to_ns);
        let mut data = std::mem::take(&mut self.frames.carry);
        // Where this PES's own bytes begin. The PES timestamp belongs to the
        // first frame that *starts* at or after here (§2.4.3.7) — decided by
        // where a frame starts, not by how the loop got to it: a frame found
        // inside the carried bytes started in the previous PES whatever
        // happened on the way.
        let boundary = data.len();
        let mut anchored = false;
        data.extend_from_slice(&self.current_data);

        let mut at = 0;
        loop {
            let rest = &data[at..];
            match framing.parse(rest) {
                Some(head) if rest.len() >= head.len => {
                    if !anchored && at >= boundary {
                        self.frames.clock.reanchor(pes_pts);
                        anchored = true;
                    }
                    let pts = self.frames.clock.stamp_frame(head.rate, head.samples);
                    let duration = u64::from(head.samples) * 1_000_000_000 / u64::from(head.rate);
                    self.emit(&rest[..head.len], pts, pts, Some(duration));
                    at += head.len;
                }
                // A whole header whose frame runs past this PES, or too few
                // bytes to hold a header at all: the head of the next frame.
                Some(_) => break,
                None if rest.len() < framing.header_len()
                    && rest.first().is_none_or(|b| *b == 0xFF) =>
                {
                    break;
                }
                // Not a frame boundary: the stream lost bytes, or this is not
                // what the stream type says. Skip to the next header that
                // leads somewhere.
                None => {
                    self.frames.resyncs += 1;
                    let resyncs = self.frames.resyncs;
                    if resyncs == 1 || resyncs.is_power_of_two() {
                        let what = if framing == Framing::Adts && crate::codec::adts::is_loas(rest)
                        {
                            "this looks like LATM/LOAS framing, which is not supported"
                        } else {
                            "resynchronising"
                        };
                        tracing::warn!(
                            "tsdemux: PID {} is declared {} but lost frame sync \
                             ({resyncs} time(s)); {what}",
                            self.pid,
                            framing.name()
                        );
                    }
                    // Bytes are missing, so the count no longer says where in
                    // time the stream is. Lost among the carried bytes, the
                    // PES timestamp is still good for the first frame that
                    // starts in this PES. Lost among this PES's own, it is
                    // not: what was skipped may have been that frame, and
                    // nothing after the gap can be placed until the next PES
                    // brings a timestamp.
                    self.frames.clock.lose_time();
                    if at >= boundary {
                        anchored = true;
                    }
                    match framing.find_sync(&rest[1..]) {
                        Some(skip) => at += 1 + skip,
                        None => {
                            at = data.len();
                            break;
                        }
                    }
                }
            }
        }

        let tail = &data[at..];
        if tail.len() <= framing.max_frame() {
            self.frames.carry.extend_from_slice(tail);
        }
    }

    /// Stage one access unit for [`TsDemux::take_frames`].
    fn emit(&mut self, data: &[u8], pts: Option<u64>, dts: Option<u64>, duration: Option<u64>) {
        if data.is_empty() {
            return;
        }
        let mut metadata = self.describe(data, pts, dts, duration);
        {
            let mut staging = self.output.lock().unwrap();
            if self.timeline != staging.timeline {
                self.timeline = staging.timeline;
                metadata.flags |= BufferFlags::DISCONT;
            }
            let start = staging.bytes.len();
            staging.bytes.extend_from_slice(data);
            staging.frames.push_back(StagedFrame {
                start,
                len: data.len(),
                pid: self.pid,
                stream_type: self.stream_type,
                pts: pts.map(ClockTime::from_nanos),
                dts: dts.map(ClockTime::from_nanos),
                metadata,
            });
        }

        let mut stats = self.stats.lock().unwrap();
        if self.stream_type.is_video() {
            stats.video_frames += 1;
        } else if self.stream_type.is_audio() {
            stats.audio_frames += 1;
        }
    }

    /// The metadata an access unit leaves with.
    fn describe(
        &self,
        data: &[u8],
        pts: Option<u64>,
        dts: Option<u64>,
        duration: Option<u64>,
    ) -> Metadata {
        let mut metadata = Metadata::new();
        metadata.stream_id = self.pid as u32;

        // No timestamp is `NONE`, not the default zero: zero is a time, and
        // an audio decoder downstream would place an unstamped frame at the
        // start of the stream instead of continuing from the one before it.
        metadata.pts = pts.map_or(ClockTime::NONE, ClockTime::from_nanos);
        if let Some(dts) = dts {
            metadata.dts = ClockTime::from_nanos(dts);
        }
        if let Some(duration) = duration {
            metadata.duration = ClockTime::from_nanos(duration);
        }

        // Declare the codec (#238). Unlike MKV and MP4 there is no geometry to
        // stamp: MPEG-TS carries no sequence header this demuxer parses, so a
        // consumer that needs dimensions must read the bitstream. The codec
        // alone is still what makes `encoding_for_format` produce `video/h264`
        // instead of `zenoh/bytes`.
        if let Some(codec) = self.stream_type.video_codec() {
            metadata.format = Some(crate::format::MediaFormat::Video(codec));
            // The elementary stream is Annex-B here, so the keyframe verdict
            // can be read from the bytes — this demuxer set no SYNC_POINT at
            // all before, so every consumer gating on one saw a stream with no
            // entry points.
            let nal_codec = match codec {
                crate::format::VideoCodec::H265 => crate::codec::annexb::NalCodec::H265,
                _ => crate::codec::annexb::NalCodec::H264,
            };
            if crate::codec::annexb::is_entry_point(data, nal_codec) {
                metadata.flags |= BufferFlags::SYNC_POINT;
            }
        } else if let Some(codec) = self.stream_type.audio_codec() {
            metadata.format = Some(crate::format::MediaFormat::Audio(codec));
        }

        metadata
    }
}

impl<Ctx: DemuxContext> ElementaryStreamConsumer<Ctx> for FrameCollector {
    fn start_stream(&mut self, _ctx: &mut Ctx) {
        // Stream started, clear any partial data
        let mut state = self.state.lock().unwrap();
        state.discard();
        state.frames.reset();
        state.au.lose();
    }

    fn begin_packet(&mut self, _ctx: &mut Ctx, header: PesHeader<'_>) {
        let mut state = self.state.lock().unwrap();
        // Flush previous frame if any
        state.flush_frame();

        // Extract timestamps and payload
        match header.contents() {
            PesContents::Parsed(Some(parsed)) => {
                // Extract PTS/DTS
                //
                // Both are unwrapped here (#343). The DTS is the clock that
                // only moves forward, so it is what advances the shared
                // reference; the PTS is then placed nearest *it*, which keeps
                // the two in one epoch when a rollover falls between them.
                if let Ok(pts_dts) = parsed.pts_dts() {
                    let output = state.output.clone();
                    let mut staging = output.lock().unwrap();
                    match pts_dts {
                        pes::PtsDts::PtsOnly(Ok(pts)) => {
                            state.current_pts = Some(staging.clock.unwrap(pts.value()));
                        }
                        pes::PtsDts::Both {
                            pts: Ok(pts),
                            dts: Ok(dts),
                        } => {
                            let dts = staging.clock.unwrap(dts.value());
                            state.current_dts = Some(dts);
                            state.current_pts = Some(Unwrap33::near(dts, pts.value()));
                        }
                        _ => {}
                    }
                }

                // Append payload
                state.current_data.extend_from_slice(parsed.payload());
            }
            PesContents::Parsed(None) => {
                // No parsed content
            }
            PesContents::Payload(payload) => {
                // Raw payload without header
                state.current_data.extend_from_slice(payload);
            }
        }
    }

    fn continue_packet(&mut self, _ctx: &mut Ctx, data: &[u8]) {
        // Continuation of PES packet
        self.state
            .lock()
            .unwrap()
            .current_data
            .extend_from_slice(data);
    }

    fn end_packet(&mut self, _ctx: &mut Ctx) {
        // Packet complete, flush the frame
        self.state.lock().unwrap().flush_frame();
    }

    fn continuity_error(&mut self, _ctx: &mut Ctx) {
        // Continuity error, discard partial data. Packets are missing, so
        // whatever an ADTS frame was waiting for is not coming either, and
        // the sample count no longer says where in time the stream is.
        let mut state = self.state.lock().unwrap();
        state.discard();
        state.frames.reset();
        // And an access unit with a hole in it is not one.
        state.au.lose();
    }
}

// ============================================================================
// Packet Filter Switch
// ============================================================================

/// Packet filter for handling different PID types.
pub enum TsPacketFilter {
    /// PAT filter.
    Pat(PatPacketFilter<TsDemuxContext>),
    /// PMT filter.
    Pmt(PmtPacketFilter<TsDemuxContext>),
    /// PES filter for elementary streams.
    Pes(pes::PesPacketFilter<TsDemuxContext, FrameCollector>),
    /// Null filter for ignored streams.
    Null(NullPacketFilter<TsDemuxContext>),
}

impl PacketFilter for TsPacketFilter {
    type Ctx = TsDemuxContext;

    fn consume(&mut self, ctx: &mut Self::Ctx, pk: &mpeg2ts_reader::packet::Packet<'_>) {
        match self {
            TsPacketFilter::Pat(f) => f.consume(ctx, pk),
            TsPacketFilter::Pmt(f) => f.consume(ctx, pk),
            TsPacketFilter::Pes(f) => f.consume(ctx, pk),
            TsPacketFilter::Null(f) => f.consume(ctx, pk),
        }
    }
}

// ============================================================================
// Demux Context
// ============================================================================

/// Context for the TS demuxer.
pub struct TsDemuxContext {
    /// Output queue for extracted frames.
    output: OutputQueue,
    /// Statistics.
    stats: SharedStats,
    /// Stream type filter (None = accept all).
    stream_filter: Option<Vec<TsStreamType>>,
    /// Filter changeset for dynamic filter updates.
    changeset: FilterChangeset<TsPacketFilter>,
    /// Every collector this context built, so the demuxer can flush the
    /// access unit each is still holding when the stream ends.
    collectors: Vec<SharedCollector>,
    /// The timeline the collectors this context builds are born on. A
    /// parser rebuilt by a *flush* builds them on the current one — a seek
    /// is not a discontinuity, and what follows it must not be flagged as
    /// one. A parser rebuilt by a *discontinuity* builds them on the one
    /// that just ended, so that each announces the new one with its first
    /// access unit.
    born: u64,
}

impl TsDemuxContext {
    /// Close the unit `restart.pid` is assembling; see [`Continuity`].
    fn close_unit(&mut self, restart: &UnitRestart) {
        for collector in &self.collectors {
            let mut state = collector.lock().unwrap();
            if state.pid == restart.pid {
                state.close_at_restart(restart.declared);
            }
        }
    }

    fn new(output: OutputQueue, stats: SharedStats) -> Self {
        Self {
            output,
            stats,
            stream_filter: None,
            changeset: FilterChangeset::default(),
            collectors: Vec::new(),
            born: 0,
        }
    }

    fn with_filter(output: OutputQueue, stats: SharedStats, filter: Vec<TsStreamType>) -> Self {
        Self {
            output,
            stats,
            stream_filter: Some(filter),
            changeset: FilterChangeset::default(),
            collectors: Vec::new(),
            born: 0,
        }
    }

    fn should_handle_stream(&self, stream_type: TsStreamType) -> bool {
        match &self.stream_filter {
            Some(filter) => filter.contains(&stream_type),
            None => true,
        }
    }
}

impl TsDemuxContext {
    /// Keep `collector`, in place of the one this PID had before.
    ///
    /// The parser builds a new filter for every stream each time the PMT's
    /// version changes, and drops the old one without ending the PES it was
    /// assembling. A list that only grew therefore kept every collector the
    /// parser had ever replaced: one more per PID per PMT change for the
    /// life of a live stream, and at end of stream `flush` emitted whatever
    /// each abandoned one had been holding — an access unit from minutes
    /// ago, after everything that followed it.
    ///
    /// What the old collector holds is the last unit of the old programme,
    /// and this is the moment it ends: it is emitted now, in order, and the
    /// collector goes.
    fn register(&mut self, collector: SharedCollector) {
        let pid = collector.lock().unwrap().pid;
        self.collectors.retain(|old| {
            let mut old = old.lock().unwrap();
            if old.pid != pid {
                return true;
            }
            // `finish`, not `flush_frame`: for delimited video the unit the
            // last PES ended is still being held, and nothing more of it is
            // coming.
            old.finish();
            false
        });
        self.collectors.push(collector);
    }
}

impl DemuxContext for TsDemuxContext {
    type F = TsPacketFilter;

    fn filter_changeset(&mut self) -> &mut FilterChangeset<Self::F> {
        &mut self.changeset
    }

    fn construct(&mut self, req: FilterRequest<'_, '_>) -> Self::F {
        match req {
            FilterRequest::ByPid(PAT_PID) => TsPacketFilter::Pat(PatPacketFilter::default()),
            FilterRequest::ByPid(mpeg2ts_reader::STUFFING_PID) => {
                TsPacketFilter::Null(NullPacketFilter::default())
            }
            FilterRequest::ByPid(_) => TsPacketFilter::Null(NullPacketFilter::default()),
            FilterRequest::ByStream {
                stream_type,
                stream_info,
                ..
            } => {
                let ts_type: TsStreamType = stream_type.into();

                if self.should_handle_stream(ts_type) {
                    let collector = FrameCollector::new(
                        stream_info.elementary_pid().into(),
                        ts_type,
                        self.output.clone(),
                        self.stats.clone(),
                        self.born,
                    );
                    self.register(collector.shared());
                    TsPacketFilter::Pes(pes::PesPacketFilter::new(collector))
                } else {
                    TsPacketFilter::Null(NullPacketFilter::default())
                }
            }
            FilterRequest::Pmt {
                pid,
                program_number,
            } => TsPacketFilter::Pmt(PmtPacketFilter::new(pid, program_number)),
            FilterRequest::Nit { .. } => TsPacketFilter::Null(NullPacketFilter::default()),
        }
    }
}

// ============================================================================
// TsDemux Element
// ============================================================================

/// MPEG Transport Stream demultiplexer.
///
/// Extracts elementary streams (video, audio) from MPEG-TS data.
pub struct TsDemux {
    /// The underlying demultiplexer.
    demux: demultiplex::Demultiplex<TsDemuxContext>,
    /// The demux context (must be kept alive and passed to push).
    ctx: TsDemuxContext,
    /// Output queue for extracted frames.
    output: OutputQueue,
    /// Statistics.
    stats: SharedStats,
    /// Per-instance output arena: one slot per [`take_frames`](Self::take_frames)
    /// call, shared by every frame that call returns (see [`Staging`]). Per
    /// instance since #95 — it used to be a process-wide static every
    /// `TsDemux` drew from.
    arena: OutputArena,
    /// Rate-limits the "arena exhausted, frames held back" warning.
    held_back: u64,
    /// How far a PCR may land from the one before it and still be the same
    /// timeline, in 90 kHz ticks; `None` disables jump detection. See
    /// [`with_jump_threshold`](Self::with_jump_threshold).
    jump_ticks: Option<u64>,
    /// Discontinuities seen: flagged on input, or detected from the PCR.
    discontinuities: u64,
    /// Partial packet buffer for handling non-aligned input.
    partial_packet: Vec<u8>,
    /// Whether `partial_packet` starts on the packet grid: it is the head
    /// of a packet, as opposed to bytes sync has not been found in.
    partial_on_grid: bool,
    /// Absolute byte offset of the next byte to be consumed, in the *source's*
    /// address space. Advanced by `push`, re-anchored by
    /// [`set_stream_position`](Self::set_stream_position) after a seek — which
    /// is the only reason it is not just `stats.bytes_processed`.
    stream_pos: u64,
    /// Time-to-byte index built from the PCR clock; see [`TsByteIndex`].
    index: TsByteIndex,
    /// Continuity counters as the parser sees them; see [`Continuity`].
    continuity: Continuity,
}

impl TsDemux {
    /// Create a new TS demuxer.
    pub fn new() -> Self {
        let output = OutputQueue::default();
        let stats = Arc::new(Mutex::new(TsDemuxStats::default()));
        let mut ctx = TsDemuxContext::new(output.clone(), stats.clone());
        let demux = demultiplex::Demultiplex::new(&mut ctx);

        Self {
            demux,
            ctx,
            output,
            stats,
            arena: Self::output_arena(),
            held_back: 0,
            jump_ticks: Some(Self::DEFAULT_JUMP.as_millis() as u64 * 90),
            discontinuities: 0,
            partial_packet: Vec::new(),
            partial_on_grid: false,
            stream_pos: 0,
            index: TsByteIndex::default(),
            continuity: Continuity::default(),
        }
    }

    /// Create a demuxer that only extracts specific stream types.
    pub fn with_stream_filter(stream_types: Vec<TsStreamType>) -> Self {
        let output = OutputQueue::default();
        let stats = Arc::new(Mutex::new(TsDemuxStats::default()));
        let mut ctx = TsDemuxContext::with_filter(output.clone(), stats.clone(), stream_types);
        let demux = demultiplex::Demultiplex::new(&mut ctx);

        Self {
            demux,
            ctx,
            output,
            stats,
            arena: Self::output_arena(),
            held_back: 0,
            jump_ticks: Some(Self::DEFAULT_JUMP.as_millis() as u64 * 90),
            discontinuities: 0,
            partial_packet: Vec::new(),
            partial_on_grid: false,
            stream_pos: 0,
            index: TsByteIndex::default(),
            continuity: Continuity::default(),
        }
    }

    /// The default for [`with_jump_threshold`](Self::with_jump_threshold).
    pub const DEFAULT_JUMP: std::time::Duration = std::time::Duration::from_secs(2);

    /// How far the program clock may jump before it counts as a
    /// discontinuity nobody announced; `None` turns the detection off.
    ///
    /// A well-behaved source says when its timeline breaks: HLS has
    /// `#EXT-X-DISCONTINUITY`, and the source flags the first buffer after
    /// one `DISCONT` (see [`discontinuity`](Self::discontinuity)). Encoders
    /// that restart, and files made by concatenating two captures, say
    /// nothing — the timestamps simply continue somewhere else. Undetected,
    /// a jump forward makes every paced sink wait out the gap, so the picture
    /// freezes for as long as the jump; a jump back drops everything as
    /// below the segment start.
    ///
    /// The test is on the **PCR**, not on PES timestamps: it is one
    /// monotonic clock per program, with no reordering to confuse a
    /// threshold and no question of which PID has crossed over yet. A PCR
    /// more than `threshold` from the one before it, in either direction,
    /// starts a new timeline at that packet. GStreamer's `tsdemux` does the
    /// same.
    ///
    /// On by default at [`DEFAULT_JUMP`](Self::DEFAULT_JUMP). The trade is
    /// lopsided: a false positive costs one re-anchor — a real two-second
    /// hole in a recording is closed up rather than waited out — while a
    /// false negative is a frozen picture.
    pub fn with_jump_threshold(mut self, threshold: Option<std::time::Duration>) -> Self {
        self.jump_ticks = threshold.map(|t| (t.as_nanos() * 9 / 100_000) as u64);
        self
    }

    /// How many discontinuities this demuxer has crossed — announced through
    /// [`discontinuity`](Self::discontinuity) or detected from the PCR.
    pub fn discontinuities(&self) -> u64 {
        self.discontinuities
    }

    /// The elementary streams the programme table has declared so far, of
    /// those this demuxer was built to take. Empty until a PMT has been
    /// read.
    ///
    /// What a stream *holds*, as opposed to what has arrived: a caller
    /// deciding whether to wait for sound can stop waiting the moment the
    /// table says there is none, instead of when its patience runs out.
    pub fn stream_types(&self) -> Vec<TsStreamType> {
        self.ctx
            .collectors
            .iter()
            .map(|collector| collector.lock().unwrap().stream_type)
            .collect()
    }

    /// The input's timeline breaks here: what was pushed so far and what
    /// comes next have unrelated timestamps, and possibly different streams.
    ///
    /// Call it *between* the last byte of the old timeline and the first of
    /// the new — for an HLS source, when a segment follows
    /// `#EXT-X-DISCONTINUITY`. It returns the access units of the old
    /// timeline that were still being assembled (a PES is only known to be
    /// complete when the next one starts, and none will), and then:
    ///
    /// - **rebuilds the parser**. Continuity counters restart and the PMT may
    ///   name new PIDs, new codecs, a new resolution — often under the same
    ///   table version, which a running parser would take for a repeat and
    ///   ignore. Nothing comes out until the new stream's PAT/PMT, which an
    ///   HLS segment carries at its head. Like a seek, a stream with
    ///   head-only PSI does not survive this.
    /// - restarts the 33-bit unwrap and the byte index, both of which
    ///   describe the old timeline;
    /// - flags `DISCONT` on the first access unit each PID emits afterwards,
    ///   so a decoder can drop what it holds of the old one.
    ///
    /// Statistics are kept.
    pub fn discontinuity(&mut self) -> Vec<TsFrame> {
        let ended = self.output.lock().unwrap().timeline;
        let tail = self.close_timeline(None);
        self.partial_packet.clear();
        // The new parser's collectors start out on the timeline that just
        // ended: the first access unit of each is the new one's first.
        self.rebuild(ended);
        tail
    }

    /// Finish the current timeline and start the next, keeping the parser.
    ///
    /// What [`discontinuity`](Self::discontinuity) does around its parser
    /// rebuild, and all a PCR jump gets: nothing announced that the streams
    /// changed, and the new stream's tables may already have gone past — a
    /// rebuild here would throw away the only copy of them.
    ///
    /// `jump` is the PCR either side of a *detected* jump, `(old, new)`. An
    /// announced discontinuity falls between two buffers, so everything in
    /// flight is the old timeline's. A detected one is noticed at the first
    /// PCR of the new timeline, which is not its first packet: a PES on
    /// another PID — audio, usually — may have started on the new timeline a
    /// few packets earlier. Closing *that* as the old timeline's tail hands
    /// downstream a buffer two hours ahead under the old segment, and the
    /// running time it implies becomes the base of the new one. So a PES in
    /// flight belongs to whichever PCR its timestamp is nearer: the old
    /// timeline's are closed here, the new one's are left to finish and come
    /// out flagged like everything after them.
    fn close_timeline(&mut self, jump: Option<(u64, u64)>) -> Vec<TsFrame> {
        const MASK: u64 = Unwrap33::WRAP - 1;
        let apart = |a: u64, b: u64| {
            let forward = a.wrapping_sub(b) & MASK;
            forward.min(Unwrap33::WRAP - forward)
        };
        for collector in &self.ctx.collectors {
            let mut collector = collector.lock().unwrap();
            let stamp = collector.current_dts.or(collector.current_pts);
            let ahead = match (jump, stamp) {
                (Some((old, new)), Some(stamp)) => apart(stamp, new) < apart(stamp, old),
                _ => false,
            };
            if ahead {
                // Unwrapped against the old clock; its siblings will be read
                // raw once the clock restarts below.
                collector.current_pts = collector.current_pts.map(|t| t & MASK);
                collector.current_dts = collector.current_dts.map(|t| t & MASK);
                // The unit before it is the old timeline's, and whole.
                collector.finish_unit();
            } else {
                collector.finish();
            }
            // A carried half-frame is the old timeline's either way.
            collector.frames.reset();
        }
        {
            let mut staging = self.output.lock().unwrap();
            staging.clock.restart();
            staging.timeline += 1;
        }
        self.index.new_timeline();
        self.discontinuities += 1;
        self.take_frames()
    }

    fn output_arena() -> OutputArena {
        OutputArena::new(defaults::TS_DEMUX_SLOT_COUNT)
            .with_min_slot_size(defaults::DEMUX_MIN_SLOT_SIZE)
            .grow_to_fit()
    }

    /// Turn what the collectors staged into buffers: one arena slot for the
    /// whole run, each frame a slice of it.
    ///
    /// With no slot free the frames **stay staged** and come out of a later
    /// call — nothing is dropped. In a pipeline that cannot happen in steady
    /// state (the budget covers every buffer in flight and each pins at most
    /// one slot); it is what a standalone caller holding on to more batches
    /// than the arena has slots sees.
    fn take_frames(&mut self) -> Vec<TsFrame> {
        let mut frames = Vec::new();
        self.take_frames_into(&mut frames);
        frames
    }

    /// [`take_frames`](Self::take_frames), onto the end of `out`.
    fn take_frames_into(&mut self, out: &mut Vec<TsFrame>) {
        let mut staging = self.output.lock().unwrap();
        if staging.frames.is_empty() {
            staging.bytes.clear();
            return;
        }

        let total = staging.bytes.len();
        let mut slot = match self.arena.acquire(total, "tsdemux") {
            Ok(slot) => slot,
            Err(e) => {
                self.held_back += 1;
                if self.held_back == 1 || self.held_back.is_power_of_two() {
                    tracing::warn!(
                        "tsdemux: no output slot free ({e}); {} access unit(s) held back \
                         until one is — the consumer is holding more than the arena has",
                        staging.frames.len()
                    );
                }
                return;
            }
        };
        slot.data_mut()[..total].copy_from_slice(&staging.bytes);
        let run = MemoryHandle::with_len(slot, total);

        out.extend(staging.frames.drain(..).map(|f| TsFrame {
            buffer: Buffer::new(run.slice(f.start, f.len), f.metadata),
            pid: f.pid,
            stream_type: f.stream_type,
            pts: f.pts,
            dts: f.dts,
        }));
        staging.bytes.clear();
    }

    /// Whether extracted access units are waiting for an output slot.
    ///
    /// True only after [`push`](Self::push) or [`flush`](Self::flush) found
    /// no slot free and returned fewer frames than the stream held. Nothing
    /// is lost: they come out of the next call that finds one.
    pub fn has_staged_frames(&self) -> bool {
        !self.output.lock().unwrap().frames.is_empty()
    }

    /// Whether any audio stream gets through this demuxer's filter.
    pub(crate) fn takes_audio(&self) -> bool {
        match &self.ctx.stream_filter {
            Some(filter) => filter.iter().any(TsStreamType::is_audio),
            None => true,
        }
    }

    /// Create a demuxer for video streams only.
    pub fn video_only() -> Self {
        Self::with_stream_filter(vec![
            TsStreamType::H264,
            TsStreamType::H265,
            TsStreamType::Mpeg2Video,
        ])
    }

    /// Create a demuxer for audio streams only.
    pub fn audio_only() -> Self {
        Self::with_stream_filter(vec![
            TsStreamType::AacAdts,
            TsStreamType::AacLatm,
            TsStreamType::MpegAudio,
            TsStreamType::Ac3,
        ])
    }

    /// Size this demuxer's output arena from the graph below it.
    ///
    /// Called by the executor through [`TsDemuxElement`]; standalone users
    /// fall back to [`defaults::TS_DEMUX_SLOT_COUNT`].
    pub fn set_output_budget(&mut self, budget: OutputBudget) {
        self.arena.set_budget(budget);
    }

    /// Get current statistics.
    pub fn stats(&self) -> TsDemuxStats {
        self.stats.lock().unwrap().clone()
    }

    /// Push TS data into the demuxer.
    ///
    /// Returns extracted frames. Input data can be any size; the demuxer
    /// handles packet boundary alignment internally.
    pub fn push(&mut self, data: &[u8]) -> Result<Vec<TsFrame>> {
        let mut frames = Vec::new();
        self.push_into(data, &mut frames)?;
        Ok(frames)
    }

    /// [`push`](Self::push), adding the access units to a list of the
    /// caller's. A caller that keeps the list between calls — the element
    /// does — has it allocated once, where `push` makes one per call.
    pub fn push_into(&mut self, data: &[u8], frames: &mut Vec<TsFrame>) -> Result<()> {
        // The input is read where it lies (#381). It used to be copied
        // whole, every call, so that a packet cut in two by the end of the
        // last call could be put in front of it.
        //
        // That packet is put back together on its own instead: its head is
        // what was left over — less than a packet, starting on the packet
        // grid — and its tail is the first bytes of `data`. Network chunks
        // are never a multiple of 188, so this is the ordinary case and not
        // an edge of it.
        let head = self.partial_packet.len();
        if self.partial_on_grid
            && (1..TS_PACKET_SIZE).contains(&head)
            && self.partial_packet[0] == 0x47
            && data.len() >= TS_PACKET_SIZE - head
            // The byte after the packet is the next one's sync byte, or the
            // stream slipped between the two calls and sync is to be found
            // again — below, the way it is found the first time.
            && data.get(TS_PACKET_SIZE - head).is_none_or(|next| *next == 0x47)
        {
            let tail = TS_PACKET_SIZE - head;
            let mut packet = [0u8; TS_PACKET_SIZE];
            packet[..head].copy_from_slice(&self.partial_packet);
            packet[head..].copy_from_slice(&data[..tail]);
            self.partial_packet.clear();
            self.push_aligned(&packet, frames);
            // With nothing left over now, the rest takes the in-place path.
            return self.push_into(&data[tail..], frames);
        }

        // Anything else left over — bytes that never found the grid — is
        // combined with the input, as before: it is how sync is found again,
        // and it is not the steady state.
        let combined;
        let to_process: &[u8] = if self.partial_packet.is_empty() {
            data
        } else {
            let mut joined = std::mem::take(&mut self.partial_packet);
            joined.extend_from_slice(data);
            combined = joined;
            &combined
        };

        // Find a *confirmed* packet boundary: a lone 0x47 is an ordinary
        // payload byte, and locking onto one desynchronises the rest of the
        // stream. With nothing confirmable, keep the data as partial and wait
        // for more rather than guessing.
        let start = match find_sync(to_process) {
            Some(start) => start,
            None => {
                if !to_process.is_empty() {
                    self.stats.lock().unwrap().sync_errors += 1;
                }
                // Anything before the last possible boundary is unusable.
                let keep = to_process.len().saturating_sub(TS_PACKET_SIZE * 3);
                self.stream_pos += keep as u64;
                self.partial_packet = to_process[keep..].to_vec();
                self.partial_on_grid = false;
                self.take_frames_into(frames);
                return Ok(());
            }
        };
        if start > 0 {
            self.stats.lock().unwrap().sync_errors += 1;
        }

        let aligned = &to_process[start..];
        self.stream_pos += start as u64;

        let complete_bytes = aligned.len() / TS_PACKET_SIZE * TS_PACKET_SIZE;
        self.push_aligned(&aligned[..complete_bytes], frames);

        // What is left is the head of a packet whose tail has not arrived.
        // Kept in the buffer it was kept in last time: no allocation.
        self.partial_packet.clear();
        self.partial_packet
            .extend_from_slice(&aligned[complete_bytes..]);
        self.partial_on_grid = true;
        Ok(())
    }

    /// Demux `aligned`: whole packets, starting on the packet grid. The
    /// access units they completed are added to `frames`.
    fn push_aligned(&mut self, aligned: &[u8], frames: &mut Vec<TsFrame>) {
        // Calculate how many complete packets we have
        let complete_packets = aligned.len() / TS_PACKET_SIZE;
        let complete_bytes = complete_packets * TS_PACKET_SIZE;

        if complete_bytes > 0 {
            // Index before demuxing: the PCR sits in the adaptation field and
            // needs no PSI, so this works from the very first packet — before
            // the parser has even seen a PAT. The same scan is what notices
            // a clock that jumps (#343): everything before the jumping
            // packet is parsed on the old timeline, then the timeline is
            // closed and the packet is looked at again as the first of the
            // new one.
            let mut parsed = 0;
            let mut i = 0;
            while i < complete_packets {
                let at = i * TS_PACKET_SIZE;
                let seen = self.index.observe(
                    &aligned[at..at + TS_PACKET_SIZE],
                    self.stream_pos + at as u64,
                    self.jump_ticks,
                );
                if let Observed::Jump { from, to } = seen {
                    self.demux.push(&mut self.ctx, &aligned[parsed..at]);
                    parsed = at;
                    self.take_frames_into(frames);
                    tracing::info!(
                        "tsdemux: the program clock jumped at byte {} with no discontinuity \
                         announced — starting a new timeline there",
                        self.stream_pos + at as u64
                    );
                    frames.extend(self.close_timeline(Some((from, to))));
                    // Not advancing `i`: this packet is the new timeline's
                    // first PCR, and `new_timeline` made it acceptable.
                    continue;
                }
                if let Some(restart) = self.continuity.observe(&aligned[at..at + TS_PACKET_SIZE]) {
                    // A segment join, most likely. Everything before this
                    // packet is parsed first; then the unit this PID was
                    // assembling is closed, before the parser reaches the
                    // packet and drops it as damaged.
                    self.demux.push(&mut self.ctx, &aligned[parsed..at]);
                    parsed = at;
                    self.ctx.close_unit(&restart);
                }
                i += 1;
            }
            // Process complete packets
            self.demux
                .push(&mut self.ctx, &aligned[parsed..complete_bytes]);
            self.stats.lock().unwrap().packets_processed += complete_packets as u64;
            self.stats.lock().unwrap().bytes_processed += complete_bytes as u64;
            self.stream_pos += complete_bytes as u64;
        }

        // Collect extracted frames
        self.take_frames_into(frames);
    }

    /// End of stream: emit the access unit each PID is still assembling.
    ///
    /// A PES packet has no end marker of its own — the parser learns that
    /// one is complete when the next starts on the same PID. So the last
    /// access unit of every elementary stream is still being held when the
    /// bytes run out, and this used to drain the output queue without it:
    /// every `TsDemux` lost its final video frame and its final audio frame
    /// (#342).
    ///
    /// **Only at end of stream**, or before a [`reset_parser`](Self::reset_parser):
    /// what it emits is closed, so data pushed afterwards that continues the
    /// same PES is not part of anything.
    pub fn flush(&mut self) -> Vec<TsFrame> {
        self.partial_packet.clear();
        for collector in &self.ctx.collectors {
            collector.lock().unwrap().finish();
        }
        self.take_frames()
    }

    /// The time-to-byte index built so far; see [`TsByteIndex`].
    pub fn index(&self) -> &TsByteIndex {
        &self.index
    }

    /// Estimate the byte offset holding `target` of stream time.
    ///
    /// Shorthand for [`TsByteIndex::estimate_byte_offset`]; `None` when the
    /// index is too thin to answer.
    pub fn estimate_byte_offset(&self, target: ClockTime) -> Option<u64> {
        self.index.estimate_byte_offset(target.nanos())
    }

    /// Tell the demuxer where in the source the next pushed byte comes from.
    ///
    /// Called after a seek, from the source's byte-format segment. Without it
    /// every anchor recorded after the seek would be placed at the wrong
    /// offset and the index would degrade with every seek instead of
    /// improving.
    ///
    /// It also tells the clock watch to expect a leap. The source has moved,
    /// so the next PCR may be anywhere — on this same timeline. A flushing
    /// seek has already said so through [`reset_parser`](Self::reset_parser);
    /// a **non-flushing** one (a queued seek, a `SEGMENT` loop) flushes
    /// nothing, and this segment is the only notice the demuxer gets.
    /// Without it the leap looked like an unannounced discontinuity: the
    /// index was wiped, the decoders restarted, and a second segment was
    /// staged on top of the one the seek itself brings.
    pub fn set_stream_position(&mut self, offset: u64) {
        self.stream_pos = offset;
        self.index.expect_any_pcr();
    }

    /// The absolute offset of the next byte this demuxer expects.
    pub fn stream_position(&self) -> u64 {
        self.stream_pos
    }

    /// Record the stream's total size (from a byte segment), so byte
    /// estimates can be clamped to it.
    pub fn set_stream_total(&mut self, total: Option<u64>) {
        self.index.set_total(total);
    }

    /// Rebuild the parser without touching statistics or the byte index.
    ///
    /// What a flush needs: half-assembled access units and PSI state are
    /// invalid after a seek, but the index built from the bytes already read
    /// is exactly what makes the *next* seek possible, and counters are not
    /// timeline state.
    pub fn reset_parser(&mut self) {
        self.partial_packet.clear();
        let current = {
            let mut staging = self.output.lock().unwrap();
            staging.clear_frames();
            staging.timeline
        };
        self.index.expect_any_pcr();
        // On the current timeline: a flush changes where in the stream the
        // parser is, not which timeline it is on. Built at zero — as every
        // collector used to be — a stream that had ever crossed a
        // discontinuity flagged the first access unit of every PID after
        // every later seek.
        self.rebuild(current);
    }

    /// Reset the demuxer state.
    ///
    /// Rebuilds the parser (PAT/PMT included), so the caller must expect
    /// nothing to come out until the next PSI in the stream. Also clears the
    /// statistics and the byte index — use [`reset_parser`](Self::reset_parser)
    /// for a flush, which must keep both.
    ///
    /// The stream filter is carried across: recreating the context
    /// unconditionally with `TsDemuxContext::new` silently turned a
    /// `video_only()` demuxer into one that accepted everything.
    pub fn reset(&mut self) {
        self.partial_packet.clear();
        *self.output.lock().unwrap() = Staging::default();
        *self.stats.lock().unwrap() = TsDemuxStats::default();
        self.index = TsByteIndex::default();
        self.stream_pos = 0;
        self.rebuild(0);
    }

    /// Recreate the parser context, preserving the filter this demuxer was
    /// built with.
    ///
    /// `born` is the timeline its collectors start out on; see
    /// [`TsDemuxContext::born`].
    fn rebuild(&mut self, born: u64) {
        self.ctx = match self.ctx.stream_filter.clone() {
            Some(filter) => {
                TsDemuxContext::with_filter(self.output.clone(), self.stats.clone(), filter)
            }
            None => TsDemuxContext::new(self.output.clone(), self.stats.clone()),
        };
        self.ctx.born = born;
        self.demux = demultiplex::Demultiplex::new(&mut self.ctx);
        // The new parser has seen no counters; neither has this.
        self.continuity.clear();
    }
}

impl Default for TsDemux {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Tests
// ============================================================================

// ============================================================================
// TsDemuxElement (pipeline Demuxer)
// ============================================================================

/// [`TsDemux`] as a pipeline element: 1 TS-byte input, routed A/V outputs.
///
/// Feed it from any byte source (`filesrc ! tsdemux`-style, programmatically):
///
/// ```rust,ignore
/// let src = pipeline.add_source("src", FileSrc::new("capture.ts"));
/// let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
/// pipeline.link(src, demux)?;
/// pipeline.link_pads(demux, "video", video_branch, "sink")?;
/// pipeline.link_pads(demux, "audio", audio_branch, "sink")?;
/// ```
///
/// Video PES streams route to the `"video"` pad, audio to `"audio"`, anything
/// else to `"data"`; a pad with no links drops its frames (the executor warns).
/// Frame metadata carries the PID as `stream_id` plus PTS/DTS.
///
/// # A second input: an HLS audio rendition
///
/// Input buffers whose `stream_id` is not zero are another stream, read
/// beside the transport stream — what `HlsSrc` sends when a presentation
/// keeps its audio in a rendition of its own (#360,
/// [`m3u8::AUDIO_RENDITION_STREAM`]). Its first bytes say what it is:
/// **packed audio** ([`PackedAudio`]) or an audio-only transport stream. Its
/// access units leave by the `"audio"` pad, and the transport stream's own
/// audio, if it has any, is dropped: the rendition replaces it.
///
/// The two are **merged by time**. The rendition's access units wait until
/// the transport stream's have passed them — compared by discontinuity
/// sequence first ([`m3u8::DISCONTINUITY_SEQUENCE`], carried on the first
/// buffer of each segment) and decode time second — and then leave
/// interleaved with them, so routing order is time order, as it is out of a
/// muxed stream. Timestamps of two timelines are never compared: across a
/// discontinuity they are unrelated. Being one node is the point: the two
/// streams share one segment, so whatever re-anchors one re-anchors both.
///
/// [`m3u8::AUDIO_RENDITION_STREAM`]: crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM
/// [`m3u8::DISCONTINUITY_SEQUENCE`]: crate::elements::streaming::m3u8::DISCONTINUITY_SEQUENCE
pub struct TsDemuxElement {
    demux: TsDemux,
    /// Said once: a rendition arrived and this demuxer takes no audio.
    rendition_refused: bool,
    outputs: Vec<(crate::element::PadId, crate::format::Caps)>,
    /// EOS drain state: the executor calls `produce()` until Eos.
    drained: bool,
    /// In-flight ACCURATE seek being iterated on (#173).
    refine: Option<RefineState>,
    /// A corrected seek staged for the executor's `take_upstream_event` poll.
    refined_out: Option<Event>,
    /// Whether anything has been routed since the last flush. Until
    /// something has, there is no outgoing segment for a discontinuity to
    /// replace — the executor anchors one at the first buffer anyway.
    started: bool,
    /// Access units of a new timeline, held until its origin is known and
    /// the segment that re-anchors on it can go out ahead of them (#343).
    held: Vec<TsFrame>,
    /// The list one call's access units are gathered in, kept between
    /// calls so that gathering them allocates nothing (#381).
    scratch: Vec<TsFrame>,
    /// A discontinuity was crossed and its segment has not been staged yet.
    reanchoring: bool,
    /// How many of the demuxer's discontinuities already have their
    /// segment. A break is crossed once, but its `DISCONT` flags arrive one
    /// PID at a time, and not necessarily in one call.
    anchored: u64,
    /// The re-anchoring segment, staged for `take_downstream_event`.
    staged_down: Option<Event>,
    /// What the source counts in, once one of its segments has said (#346).
    ///
    /// Bytes for a file, where a TIME seek becomes a byte estimate. Time
    /// for `HlsSrc` on a finished presentation, where a byte offset
    /// addresses nothing and a TIME seek is passed on as one. `None` until
    /// the first segment — before any data, so there is normally no index
    /// to estimate from either, and then the seek is passed on: a time
    /// source takes it, a byte source would have been refused anyway.
    source_axis: Option<SegmentFormat>,
    /// The second input, once one has arrived (#360).
    rendition: Option<Rendition>,
    /// The discontinuity sequence the transport stream's bytes are on, as
    /// its source last said.
    timeline: u64,
    /// How far the transport stream has got: the (timeline, decode time) of
    /// the furthest access unit out of it. The rendition's wait for it.
    frontier: Option<(u64, ClockTime)>,
    /// The rendition's access units, in order, waiting for the transport
    /// stream to pass them.
    waiting: VecDeque<Waiting>,
    /// What the executor budgeted the output arenas at, for a reader made
    /// after it said.
    budget: Option<OutputBudget>,
    /// A second kept list, for the merge: the transport stream's units are
    /// gathered in `scratch` and merged into this one (#381).
    spare: Vec<TsFrame>,
}

/// The second input of [`TsDemuxElement`]: an HLS audio rendition (#360).
struct Rendition {
    reader: RenditionReader,
    /// The discontinuity sequence its bytes are on.
    timeline: u64,
    /// The time of its last stamped access unit, which an unstamped one is
    /// placed at.
    last: ClockTime,
    /// Times it got further ahead than [`TsDemuxElement::MAX_WAITING`], for
    /// the warning's rate limit.
    overruns: u64,
    /// The list one call's units are read into, kept between calls.
    scratch: Vec<TsFrame>,
}

/// What reads the rendition's bytes.
enum RenditionReader {
    /// Nothing read yet: the first bytes decide.
    Unknown,
    /// ID3 + ADTS, RFC 8216 §3.4.
    Packed(Box<PackedAudio>),
    /// An audio-only transport stream.
    Ts(Box<TsDemux>),
}

impl RenditionReader {
    /// Slots the reader's arena has on top of the executor's budget.
    ///
    /// The budget counts what the graph downstream can hold; the rendition's
    /// units are also held *here*, waiting for the transport stream, up to a
    /// segment of them, and each input buffer's units share one slot. Short
    /// of slots the reader keeps its bytes until the next input, which for a
    /// rendition is the next segment: audio a segment late is a gap at the
    /// clock master. A packed audio slot is a few kilobytes written into a
    /// mapping the size of a frame, so the headroom costs address space,
    /// not memory.
    const HOLD_SLOTS: usize = 64;

    fn held(budget: OutputBudget) -> OutputBudget {
        OutputBudget::new(
            budget.downstream_capacity.saturating_add(Self::HOLD_SLOTS),
            budget.in_flight_margin,
        )
    }

    fn for_bytes(bytes: &[u8], budget: Option<OutputBudget>) -> Self {
        // A transport stream begins on a sync byte; packed audio on an ID3
        // tag or an ADTS header. Anything else is read as packed audio,
        // which resynchronises on the first frame it finds.
        let mut reader = if bytes.first() == Some(&0x47) {
            Self::Ts(Box::new(TsDemux::audio_only()))
        } else {
            Self::Packed(Box::default())
        };
        if let Some(budget) = budget {
            reader.set_output_budget(budget);
        }
        reader
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        let budget = Self::held(budget);
        match self {
            Self::Unknown => {}
            Self::Packed(packed) => packed.set_output_budget(budget),
            Self::Ts(ts) => ts.set_output_budget(budget),
        }
    }

    fn push_into(&mut self, bytes: &[u8], out: &mut Vec<TsFrame>) -> Result<()> {
        match self {
            Self::Unknown => Ok(()),
            Self::Packed(packed) => packed.push_into(bytes, out),
            Self::Ts(ts) => ts.push_into(bytes, out),
        }
    }

    /// What follows does not continue what came before.
    fn discontinuity(&mut self, out: &mut Vec<TsFrame>) {
        match self {
            Self::Unknown => {}
            Self::Packed(packed) => packed.discontinuity(),
            Self::Ts(ts) => out.append(&mut ts.discontinuity()),
        }
    }

    /// The stream ends: what is complete comes out.
    fn flush_into(&mut self, out: &mut Vec<TsFrame>) {
        match self {
            Self::Unknown => {}
            Self::Packed(packed) => packed.flush_into(out),
            Self::Ts(ts) => out.append(&mut ts.flush()),
        }
    }

    /// A flushing seek: forget the position, keep what is known.
    fn reset(&mut self) {
        match self {
            Self::Unknown => {}
            Self::Packed(packed) => packed.reset(),
            Self::Ts(ts) => {
                ts.flush();
                ts.reset_parser();
            }
        }
    }
}

/// One of the rendition's access units, and where it falls.
struct Waiting {
    /// (discontinuity sequence, time): compared with the transport stream's
    /// frontier.
    key: (u64, ClockTime),
    frame: TsFrame,
}

/// State of an [`SeekFlags::ACCURATE`] seek across refinement rounds (#173).
///
/// A single-shot linear estimate is exact for CBR and approximate for VBR.
/// With ACCURATE set, the demuxer keeps the seek in flight after forwarding:
/// each flush re-arms `awaiting_pts`, the first post-flush PTS is compared
/// against the target, and a miss beyond [`TsDemuxElement::REFINE_THRESHOLD`]
/// forwards a corrected BYTES seek — same seqnum, one refinement round
/// deeper — re-estimated from an index that now holds anchors observed at
/// the mis-landing. Bounded by `rounds_left`; the last landing is reported
/// regardless.
///
/// [`SeekFlags::ACCURATE`]: crate::event::SeekFlags::ACCURATE
#[derive(Debug)]
struct RefineState {
    /// The last BYTES seek forwarded (carries seqnum + current round).
    seek: SeekEvent,
    /// The TIME target the application asked for.
    target: ClockTime,
    /// Byte offset of the last estimate, to detect a stalled index.
    last_offset: u64,
    /// Corrections still allowed.
    rounds_left: u8,
    /// Armed by each flush: the next PTS seen is a landing to judge.
    awaiting_pts: bool,
}

impl TsDemuxElement {
    /// Wrap a fresh [`TsDemux`].
    pub fn new() -> Self {
        Self::with_demux(TsDemux::new())
    }

    /// Wrap a configured [`TsDemux`] (stream filters etc.).
    pub fn with_demux(demux: TsDemux) -> Self {
        use crate::element::PadId;
        use crate::format::Caps;
        Self {
            demux,
            outputs: vec![
                (PadId(0), Caps::any()),
                (PadId(1), Caps::any()),
                (PadId(2), Caps::any()),
            ],
            drained: false,
            rendition_refused: false,
            refine: None,
            refined_out: None,
            source_axis: None,
            started: false,
            anchored: 0,
            held: Vec::new(),
            scratch: Vec::new(),
            reanchoring: false,
            staged_down: None,
            rendition: None,
            timeline: 0,
            frontier: None,
            waiting: VecDeque::new(),
            budget: None,
            spare: Vec::new(),
        }
    }

    /// The wrapped demuxer.
    pub fn demux(&self) -> &TsDemux {
        &self.demux
    }

    fn pad_for(stream_type: TsStreamType) -> crate::element::PadId {
        use crate::element::PadId;
        if stream_type.is_video() {
            PadId(0)
        } else if stream_type.is_audio() {
            PadId(1)
        } else {
            PadId(2)
        }
    }

    fn route(mut frames: Vec<TsFrame>) -> crate::element::RoutedOutput {
        Self::route_from(&mut frames)
    }

    /// [`route`](Self::route), leaving the emptied list to be used again.
    fn route_from(frames: &mut Vec<TsFrame>) -> crate::element::RoutedOutput {
        // Exactly as long as it will be: two fit inline, and a longer list —
        // a picture and the rendition's sound it let through (#360) — is one
        // allocation, not a doubling series.
        let mut routed =
            crate::element::RoutedOutput(smallvec::SmallVec::with_capacity(frames.len()));
        for frame in frames.drain(..) {
            routed.push(Self::pad_for(frame.stream_type), frame.buffer);
        }
        routed
    }

    /// Order one call's access units around a discontinuity (#343).
    ///
    /// The demuxer flags the first access unit each PID emits on a new
    /// timeline `DISCONT`. Everything before the first such flag in a batch
    /// belongs to the old timeline and must reach downstream *under the old
    /// segment*; everything from it on needs a new one, anchored at the new
    /// timeline's first timestamp so running time carries on where the old
    /// one stopped.
    ///
    /// The executor emits a staged segment ahead of **the buffers of the
    /// call that staged it**, so the two halves cannot leave in one call.
    /// The old timeline's tail goes out now; the new timeline's head is held
    /// and leaves with its segment on the next call — one input buffer
    /// later, and only when a discontinuity is actually crossed. Holding
    /// until then is also what lets the origin be the *earliest* timestamp
    /// of the head, across pads, rather than whichever PID happened to emit
    /// first: audio a few milliseconds ahead of the keyframe would otherwise
    /// start below its own segment.
    ///
    /// `split` is where the new timeline starts in `frames`, if it does:
    /// [`merge`](Self::merge) says, because with a rendition beside the
    /// transport stream that is not simply the first `DISCONT` flag (a
    /// rendition's segment skipped on its own is flagged, and is no new
    /// timeline).
    fn sequence(
        &mut self,
        mut frames: Vec<TsFrame>,
        split: Option<usize>,
        end_of_stream: bool,
    ) -> Vec<TsFrame> {
        if !self.reanchoring {
            let Some(split) = split else {
                self.started |= !frames.is_empty();
                return frames;
            };
            let crossed = self.demux.discontinuities();
            // Nothing has gone out since the last flush, so there is no
            // segment to replace: the executor anchors its lazy one on this
            // very buffer. This is the first buffer after a seek the source
            // flagged `DISCONT`, or a stream that opens on one.
            if !self.started && split == 0 {
                self.started = true;
                self.anchored = crossed;
                return frames;
            }
            // A break that already has its segment: this is a PID reaching
            // the new timeline a call or more after the others did — audio
            // behind a long keyframe, a sparse data stream. It is the same
            // discontinuity, and takes the segment the first one staged. A
            // second, anchored at *this* frame, would move every pad's
            // origin again for a break that was crossed once.
            if crossed == self.anchored {
                return frames;
            }
            self.anchored = crossed;
            self.held = frames.split_off(split);
            self.reanchoring = true;
            self.started = true;
            if !frames.is_empty() {
                return frames;
            }
        } else {
            self.held.append(&mut frames);
        }

        // Release the head once it can say where the new timeline starts —
        // or, at end of stream, whatever it can or cannot say.
        let origin = self.held.iter().filter_map(|f| f.pts).min();
        if origin.is_none() && !end_of_stream {
            return Vec::new();
        }
        if let Some(origin) = origin {
            // `base` is left at zero for the executor to fill in with the
            // running time already consumed — the same hand-off `with_loop`
            // uses for its rewind (#265).
            self.staged_down = Some(Event::Segment(crate::event::SegmentEvent::new_time(
                origin, None,
            )));
        }
        self.reanchoring = false;
        std::mem::take(&mut self.held)
    }
}

impl Default for TsDemuxElement {
    fn default() -> Self {
        Self::new()
    }
}

impl TsDemuxElement {
    /// More of the rendition than this waiting, and the transport stream is
    /// presumed not to be coming: the oldest are let go, out of order, with
    /// a warning. Some forty seconds of AAC; a source that keeps the two in
    /// step holds a segment's worth.
    const MAX_WAITING: usize = 2048;

    /// The discontinuity sequence a buffer's segment is on, when the buffer
    /// is the first of one.
    fn timeline_of(buffer: &Buffer) -> Option<u64> {
        buffer
            .metadata()
            .get::<u64>(DISCONTINUITY_SEQUENCE)
            .copied()
    }

    /// One buffer of the transport stream.
    fn demux_main(&mut self, buffer: Buffer) -> Result<crate::element::RoutedOutput> {
        // A source that knows its timeline breaks here says so on the first
        // buffer after the break — `HlsSrc` after `#EXT-X-DISCONTINUITY`
        // (the precedent is `RtspSrc`'s resume, #206). The break is *before*
        // this buffer's bytes.
        let mut frames = std::mem::take(&mut self.scratch);
        if buffer.metadata().is_discont() {
            frames.append(&mut self.demux.discontinuity());
        }
        // What the break closed is on the timeline being left.
        let closed = frames.len();
        let left = self.timeline;
        if let Some(timeline) = Self::timeline_of(&buffer) {
            self.timeline = timeline;
        }
        if let Err(e) = self.demux.push_into(buffer.as_bytes(), &mut frames) {
            // The list goes back with whatever is in it: the access units
            // of a discontinuity crossed above are not this error's to lose.
            self.scratch = frames;
            return Err(e);
        }
        self.maybe_refine(&frames);
        let (out, split) = if self.rendition.is_none() {
            let split = frames.iter().position(|f| f.buffer.metadata().is_discont());
            (frames, split)
        } else {
            let mut merged = std::mem::take(&mut self.spare);
            let split = self.merge(&mut frames, left, closed, &mut merged);
            self.spare = frames;
            (merged, split)
        };
        let mut out = self.sequence(out, split, false);
        let routed = Self::route_from(&mut out);
        // Whichever list came back — this call's, emptied, when no timeline
        // is being crossed — is the next call's.
        self.scratch = out;
        Ok(routed)
    }

    /// One buffer of the rendition (#360).
    fn demux_rendition(&mut self, buffer: Buffer) -> Result<crate::element::RoutedOutput> {
        let bytes = buffer.as_bytes();
        let budget = self.budget;
        let rendition = self.rendition.get_or_insert_with(|| Rendition {
            reader: RenditionReader::Unknown,
            timeline: 0,
            last: ClockTime::ZERO,
            overruns: 0,
            scratch: Vec::new(),
        });
        if matches!(rendition.reader, RenditionReader::Unknown) {
            if bytes.is_empty() {
                return Ok(crate::element::RoutedOutput::new());
            }
            rendition.reader = RenditionReader::for_bytes(bytes, budget);
        }
        let mut frames = std::mem::take(&mut rendition.scratch);
        if buffer.metadata().is_discont() {
            rendition.reader.discontinuity(&mut frames);
        }
        let closed = frames.len();
        let left = rendition.timeline;
        if let Some(timeline) = Self::timeline_of(&buffer) {
            rendition.timeline = timeline;
        }
        let read = rendition.reader.push_into(bytes, &mut frames);
        // What was read before an error is kept, as the transport stream's
        // is: it is this stream's, not the error's.
        for (i, frame) in frames.drain(..).enumerate() {
            if !frame.stream_type.is_audio() {
                continue;
            }
            let timeline = if i < closed { left } else { rendition.timeline };
            // An unstamped unit goes with the one before it.
            let time = frame.pts.unwrap_or(rendition.last);
            rendition.last = time;
            self.waiting.push_back(Waiting {
                key: (timeline, time),
                frame,
            });
        }
        rendition.scratch = frames;
        read?;
        let mut out = std::mem::take(&mut self.spare);
        let split = self.release(&mut out, false);
        let mut out = self.sequence(out, split, false);
        let routed = Self::route_from(&mut out);
        self.spare = out;
        Ok(routed)
    }

    /// Put one call's access units of the transport stream — `frames`, the
    /// first `closed` of them on timeline `left` and the rest on the current
    /// one — into `out`, each preceded by the rendition's units it passes.
    /// Returns where in `out` a new timeline starts, if one does.
    fn merge(
        &mut self,
        frames: &mut Vec<TsFrame>,
        left: u64,
        closed: usize,
        out: &mut Vec<TsFrame>,
    ) -> Option<usize> {
        if self.rendition.is_none() {
            let split = frames.iter().position(|f| f.buffer.metadata().is_discont());
            out.append(frames);
            return split;
        }
        let mut split = None;
        for (i, frame) in frames.drain(..).enumerate() {
            let timeline = if i < closed { left } else { self.timeline };
            if let Some(time) = frame.dts.or(frame.pts) {
                let key = (timeline, time);
                if self.frontier.is_none() {
                    self.trim_lead(key);
                }
                while self.waiting.front().is_some_and(|w| w.key <= key) {
                    let waiting = self.waiting.pop_front().expect("just looked");
                    if split.is_none() && waiting.key.0 > left {
                        split = Some(out.len());
                    }
                    out.push(waiting.frame);
                }
                if self.frontier.is_none_or(|frontier| key > frontier) {
                    self.frontier = Some(key);
                }
            }
            // The rendition is this presentation's audio; whatever the
            // variant carries of its own is not played beside it. Its
            // timestamps still count above: they say how far the stream has
            // got, which is all a variant with no picture has to say.
            if frame.stream_type.is_audio() {
                continue;
            }
            if split.is_none() && frame.buffer.metadata().is_discont() {
                split = Some(out.len());
            }
            out.push(frame);
        }
        let released = self.release(out, false);
        split.or(released)
    }

    /// The transport stream's first unit since the start or a flush is at
    /// `first`: the rendition's sound that ends before it is let go.
    ///
    /// The source starts both streams at the same place in the playlist,
    /// but their segments need not be cut at the same places, and a live
    /// rendition may be joined a segment earlier than the picture. What
    /// precedes the first picture has nothing to be shown with, and
    /// leaving first it would open the stream's segment seconds early.
    fn trim_lead(&mut self, first: (u64, ClockTime)) {
        let before = self.waiting.len();
        self.waiting.retain(|w| {
            let end = w.key.1 + w.frame.buffer.metadata().duration;
            w.key.0 != first.0 || end > first.1
        });
        let dropped = before - self.waiting.len();
        if dropped > 0 {
            tracing::debug!(
                "tsdemux: {dropped} access unit(s) of the audio rendition precede the stream \
                 they go with, and are dropped"
            );
        }
    }

    /// Move the rendition's units the transport stream has passed — or, with
    /// `all`, every one — onto the end of `out`. Returns where in `out` the
    /// first of them on a timeline the transport stream had not reached
    /// before this call went, if any did.
    fn release(&mut self, out: &mut Vec<TsFrame>, all: bool) -> Option<usize> {
        let reached = self.timeline;
        let mut split = None;
        let mut take = |me: &mut Self, out: &mut Vec<TsFrame>| {
            let waiting = me.waiting.pop_front().expect("just looked");
            if split.is_none() && waiting.key.0 > reached {
                split = Some(out.len());
            }
            out.push(waiting.frame);
        };
        while let Some(front) = self.waiting.front() {
            let passed = self.frontier.is_some_and(|frontier| front.key <= frontier);
            if !(all || passed) {
                break;
            }
            take(self, out);
        }
        let over = self.waiting.len().saturating_sub(Self::MAX_WAITING);
        if over > 0 {
            if let Some(rendition) = &mut self.rendition {
                rendition.overruns += 1;
                let overruns = rendition.overruns;
                if overruns == 1 || overruns.is_power_of_two() {
                    tracing::warn!(
                        "tsdemux: the audio rendition is {} access units ahead of the \
                         stream it goes with, which has stopped or is on another \
                         timeline; letting it through out of step ({overruns} time(s))",
                        self.waiting.len()
                    );
                }
            }
            for _ in 0..over {
                take(self, out);
            }
        }
        split
    }
}

impl TsDemuxElement {
    /// A landing this far off an ACCURATE target triggers a correction.
    ///
    /// Half a second: comfortably above the jitter between a byte offset and
    /// the first PES PTS behind it (a GOP is typically shorter), and small
    /// enough that a VBR miss of seconds is always corrected.
    const REFINE_THRESHOLD: ClockTime = ClockTime::from_millis(500);
    /// Corrections per seek. Each costs a full flush round trip through the
    /// executor; past this the landing is reported as-is.
    const MAX_REFINE_ROUNDS: u8 = 3;

    /// Judge the first post-flush landing of an in-flight ACCURATE seek and
    /// stage a corrected BYTES seek when it missed (#173).
    fn maybe_refine(&mut self, frames: &[TsFrame]) {
        let Some(state) = &mut self.refine else {
            return;
        };
        if !state.awaiting_pts {
            return;
        }
        // The *video* landing, deliberately (#265). This took whichever
        // stream's PTS came first, which on an interleaved TS is normally
        // audio running ahead of video — so refinement converged on a
        // different instant from the one the segment and the picture are
        // driven by. A stream with no video at all falls back to whatever
        // there is.
        let pts = frames
            .iter()
            .find(|f| f.stream_type.is_video())
            .and_then(|f| f.pts)
            .or_else(|| frames.iter().find_map(|f| f.pts));
        let Some(pts) = pts else {
            return;
        };
        state.awaiting_pts = false;

        let err = ClockTime::from_nanos(pts.nanos().abs_diff(state.target.nanos()));
        if err <= Self::REFINE_THRESHOLD || state.rounds_left == 0 {
            tracing::debug!(
                "tsdemux: ACCURATE seek landed at {pts} for target {} (err {err}), done",
                state.target
            );
            self.refine = None;
            return;
        }
        // The index has been improving the whole time: the mis-landed round's
        // packets were observed at their true offsets, so the anchors now
        // bracket (or closely precede) the target.
        let next = self.demux.estimate_byte_offset(state.target);
        match next {
            Some(offset) if offset != state.last_offset => {
                state.rounds_left -= 1;
                state.last_offset = offset;
                let refined = state
                    .seek
                    .derive_refined(SegmentFormat::Bytes, SeekPosition::set(offset as i64));
                tracing::debug!(
                    "tsdemux: ACCURATE seek landed at {pts} for target {} (err {err}), \
                     round {} corrects to byte {offset}",
                    state.target,
                    refined.refine_round(),
                );
                state.seek = refined.clone();
                self.refined_out = Some(Event::Seek(refined));
            }
            _ => {
                // Same estimate again (or none): the index can do no better,
                // and repeating the seek would loop on the same landing.
                tracing::debug!(
                    "tsdemux: ACCURATE seek stuck at {pts} for target {} (err {err}), \
                     index cannot improve — reporting the landing",
                    state.target
                );
                self.refine = None;
            }
        }
    }
}

impl TsDemuxElement {
    /// A TIME seek, behind a source that takes TIME seeks (#346): passed on
    /// as it is, less one flag.
    ///
    /// The seek's target is a position in the content, and so is what the
    /// source counts in — the timestamps in the stream are neither, and the
    /// executor maps them onto the content from where the source says it
    /// landed (`stream_anchor`). So there is nothing to estimate and nothing
    /// to refine. It still goes through `forward`, for two reasons: the
    /// executor keeps the original's target, rate and stop for the pads'
    /// new segment, and `ACCURATE` comes off. With it, the source's own
    /// segment would start at the *request* rather than at its landing, and
    /// the landing is what the mapping needs. Accuracy is not lost: the
    /// pads' segment starts at the target whichever way it was asked.
    fn pass_on(&mut self, seek: &SeekEvent) -> EventResult {
        let mut passed = seek
            .derive(SegmentFormat::Time, seek.start.clone())
            .with_stop(seek.stop.clone());
        passed.flags = seek.flags.without(SeekFlags::ACCURATE);
        self.refine = None;
        self.refined_out = None;
        EventResult::forward(Event::Seek(passed))
    }
}

impl crate::element::Demuxer for TsDemuxElement {
    fn demux(&mut self, buffer: Buffer) -> Result<crate::element::RoutedOutput> {
        if buffer.metadata().stream_id != 0 {
            if !self.demux.takes_audio() {
                // A demuxer built to give no sound has no `audio` pad linked:
                // read, the rendition would be shed a frame at a time at the
                // pad, and counted as dropped by whoever counts (#419).
                if !std::mem::replace(&mut self.rendition_refused, true) {
                    tracing::warn!(
                        "TsDemuxElement: an audio rendition is arriving at a demuxer that \
                         takes no audio — it is not read. Ask the source for none \
                         (HlsSrcConfig::with_audio(AudioSelect::Off))"
                    );
                }
                return Ok(crate::element::RoutedOutput::new());
            }
            return self.demux_rendition(buffer);
        }
        self.demux_main(buffer)
    }

    fn produce(&mut self) -> Result<crate::element::DemuxerProduce> {
        // Reached at EOS: drain the trailing partial frames once, keeping
        // their routing, then report end of stream.
        if self.drained {
            return Ok(crate::element::DemuxerProduce::Eos);
        }
        self.drained = true;
        let mut tail = self.demux.flush();
        if let Some(rendition) = &mut self.rendition {
            let mut frames = Vec::new();
            rendition.reader.flush_into(&mut frames);
            let timeline = rendition.timeline;
            self.waiting
                .extend(
                    frames
                        .into_iter()
                        .filter(|f| f.stream_type.is_audio())
                        .map(|frame| Waiting {
                            key: (timeline, frame.pts.unwrap_or(ClockTime::MAX)),
                            frame,
                        }),
                );
        }
        let mut out = Vec::new();
        let timeline = self.timeline;
        let split = self.merge(&mut tail, timeline, 0, &mut out);
        // Nothing more is coming to pass what waits: all of it goes.
        let released = self.release(&mut out, true);
        Ok(crate::element::DemuxerProduce::Routed(Self::route(
            self.sequence(out, split.or(released), true),
        )))
    }

    fn pad_name(&self, pad: crate::element::PadId) -> String {
        match pad.0 {
            0 => "video".into(),
            1 => "audio".into(),
            _ => "data".into(),
        }
    }

    fn outputs(&self) -> &[(crate::element::PadId, crate::format::Caps)] {
        &self.outputs
    }

    fn on_pad_added(&mut self, _callback: crate::element::PadAddedCallback) {}

    fn name(&self) -> &str {
        "tsdemux"
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.demux.set_output_budget(budget);
        if let Some(rendition) = &mut self.rendition {
            rendition.reader.set_output_budget(budget);
        }
        self.budget = Some(budget);
    }

    /// TIME in, BYTES out — the whole reason this element participates in
    /// seeking at all. Declared so `filesrc ! tsdemux` reports itself
    /// TIME-seekable before anyone tries.
    fn seek_translations(&self) -> Vec<crate::pipeline::seek::SeekTranslation> {
        vec![crate::pipeline::seek::SeekTranslation {
            from: crate::event::SegmentFormat::Time,
            to: crate::event::SegmentFormat::Bytes,
            // A fed TS demuxer never learns the duration: it sees a byte
            // stream from wherever the source happens to be, and the last PCR
            // it has seen is a floor, not a total.
            duration: None,
        }]
    }

    /// Translate a TIME seek into a BYTES seek on the source.
    ///
    /// Refuses (leaves the event to travel further upstream) when the index
    /// cannot answer — under ~200 ms of stream seen, or a stream with no
    /// usable PCR. Inventing an offset would land the source in the middle of
    /// a packet and desynchronise the parse.
    fn handle_upstream_event(&mut self, event: &Event) -> EventResult {
        let Event::Seek(seek) = event else {
            return EventResult::NotHandled;
        };
        if seek.format != SegmentFormat::Time {
            return EventResult::NotHandled;
        }
        // Only absolute targets: Current/End-relative would need a position
        // and a duration this element does not have.
        if seek.start.seek_type != SeekType::Set {
            return EventResult::NotHandled;
        }
        if self.source_axis == Some(SegmentFormat::Time) {
            return self.pass_on(seek);
        }
        let target = ClockTime::from_nanos(seek.start.position.max(0) as u64);
        let Some(offset) = self.demux.estimate_byte_offset(target) else {
            // Nothing has said what the source counts in — no segment yet,
            // so no data either, which is why there is no estimate. Pass
            // the seek on as it is: a source that counts in time takes it,
            // and one that counts in bytes refuses it, as this would have.
            if self.source_axis.is_none() {
                return self.pass_on(seek);
            }
            tracing::debug!(
                "tsdemux: byte index too thin ({} anchors) to place {target}",
                self.demux.index().len()
            );
            return EventResult::NotHandled;
        };
        tracing::debug!("tsdemux: TIME {target} estimated at byte {offset}");
        let derived = seek.derive(SegmentFormat::Bytes, SeekPosition::set(offset as i64));
        // ACCURATE (#173): keep the seek in flight — the first post-flush PTS
        // is judged in `maybe_refine`, which stages corrections through
        // `take_upstream_event`. A new seek (any flavour) supersedes an old
        // refinement: its epoch outranks every round of the previous seqnum.
        self.refine = if seek.flags.contains(SeekFlags::ACCURATE) {
            Some(RefineState {
                seek: derived.clone(),
                target,
                last_offset: offset,
                rounds_left: Self::MAX_REFINE_ROUNDS,
                awaiting_pts: false,
            })
        } else {
            None
        };
        self.refined_out = None;
        EventResult::forward(Event::Seek(derived))
    }

    /// Learn where the source landed, how big the stream is — and which
    /// axis the source counts on, which is what its next seek has to be in.
    fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
        if let Event::Segment(seg) = &event {
            self.source_axis = Some(seg.format);
            if seg.format == SegmentFormat::Bytes {
                self.demux.set_stream_position(seg.start.max(0) as u64);
                self.demux
                    .set_stream_total(u64::try_from(seg.stop).ok().filter(|_| seg.stop >= 0));
            }
        }
        Some(event)
    }

    /// Drop the half-assembled access unit and the PSI state, keeping the
    /// byte index — that index is what makes the *next* seek possible.
    fn flush(&mut self) -> Result<crate::element::RoutedOutput> {
        let routed = Self::route(self.demux.flush());
        self.demux.reset_parser();
        // The rendition forgets its position with the stream it goes with,
        // and what waited is on the far side of the seek.
        if let Some(rendition) = &mut self.rendition {
            rendition.reader.reset();
        }
        self.waiting.clear();
        self.frontier = None;
        // A post-seek EOS must drain again.
        self.drained = false;
        // Each flush starts a fresh landing: the next PTS judges it (#173).
        if let Some(state) = &mut self.refine {
            state.awaiting_pts = true;
        }
        // Whatever timeline was being crossed into is abandoned with the
        // rest: the executor un-anchors every pad on the flush, and the
        // first buffer after it anchors them again.
        self.started = false;
        self.held.clear();
        self.reanchoring = false;
        self.staged_down = None;
        // And every break so far is behind the flush.
        self.anchored = self.demux.discontinuities();
        Ok(routed)
    }

    fn take_upstream_event(&mut self) -> Option<Event> {
        self.refined_out.take()
    }

    fn take_downstream_event(&mut self) -> Option<Event> {
        self.staged_down.take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The nearest-value rule, at the places it has to be right.
    #[test]
    fn unwrap_follows_the_clock_through_a_rollover_and_back() {
        const WRAP: u64 = Unwrap33::WRAP;
        let mut clock = Unwrap33::default();
        // The first value is taken as it is.
        assert_eq!(clock.unwrap(WRAP - 10), WRAP - 10);
        // Forward across the rollover: the field reads 5, the clock says more.
        assert_eq!(clock.unwrap(5), WRAP + 5);
        // Backward across it again — reordering, or a short seek back.
        assert_eq!(clock.unwrap(WRAP - 3), WRAP - 3);
        // An ordinary step, in a later epoch.
        let mut clock = Unwrap33 {
            last: Some(3 * WRAP + 100),
        };
        assert_eq!(clock.unwrap(250), 3 * WRAP + 250);
        assert_eq!(
            clock.unwrap(40),
            3 * WRAP + 40,
            "a small step back stays put"
        );
        // Nothing below zero: at the very start a "previous epoch" does not exist.
        assert_eq!(Unwrap33::near(10, WRAP - 1), WRAP - 1);
        // Restarting forgets the epoch: an unrelated timeline is read raw.
        clock.restart();
        assert_eq!(clock.unwrap(7), 7);
        // Bits above the field are not timestamp.
        assert_eq!(Unwrap33::default().unwrap(WRAP + 9), 9);
    }

    #[test]
    fn test_ts_demux_creation() {
        let demux = TsDemux::new();
        assert_eq!(demux.stats().packets_processed, 0);
    }

    #[test]
    fn test_ts_demux_video_only() {
        let demux = TsDemux::video_only();
        assert_eq!(demux.stats().video_frames, 0);
    }

    #[test]
    fn test_ts_demux_audio_only() {
        let demux = TsDemux::audio_only();
        assert_eq!(demux.stats().audio_frames, 0);
    }

    #[test]
    fn test_ts_stream_type_classification() {
        assert!(TsStreamType::H264.is_video());
        assert!(TsStreamType::H265.is_video());
        assert!(!TsStreamType::H264.is_audio());

        assert!(TsStreamType::AacAdts.is_audio());
        assert!(TsStreamType::MpegAudio.is_audio());
        assert!(!TsStreamType::AacAdts.is_video());
    }

    #[test]
    fn test_ts_demux_sync_error_handling() {
        let mut demux = TsDemux::new();

        // Feed invalid data (no sync byte)
        let invalid_data = vec![0x00; 188];
        let frames = demux.push(&invalid_data).unwrap();

        assert!(frames.is_empty());
        assert!(demux.stats().sync_errors > 0);
    }

    #[test]
    fn test_ts_demux_partial_packet() {
        let mut demux = TsDemux::new();

        // Feed partial packet (starts with sync but less than 188 bytes)
        let mut partial = vec![0x47];
        partial.extend_from_slice(&[0x00; 99]);
        let frames = demux.push(&partial).unwrap();

        assert!(frames.is_empty());
        assert_eq!(demux.stats().packets_processed, 0);
    }

    #[test]
    fn test_ts_demux_stats_default() {
        let stats = TsDemuxStats::default();
        assert_eq!(stats.packets_processed, 0);
        assert_eq!(stats.bytes_processed, 0);
        assert_eq!(stats.video_frames, 0);
        assert_eq!(stats.audio_frames, 0);
    }

    #[test]
    fn test_ts_demux_reset() {
        let mut demux = TsDemux::new();

        // Feed some data (even invalid)
        let _ = demux.push(&[0x00; 200]);

        // Reset
        demux.reset();

        assert_eq!(demux.stats().packets_processed, 0);
        assert_eq!(demux.stats().sync_errors, 0);
    }

    /// A reset must not widen what the demuxer accepts. `reset()` rebuilds
    /// the parsing context, and rebuilding it unconditionally with
    /// `TsDemuxContext::new` turned a `video_only()` demuxer into one that
    /// accepted audio too — which matters because a seek resets the parser.
    #[test]
    fn reset_preserves_the_stream_filter() {
        let mut demux = TsDemux::video_only();
        let before = demux.ctx.stream_filter.clone();
        assert!(before.is_some(), "video_only() must install a filter");

        demux.reset();

        assert_eq!(
            demux.ctx.stream_filter, before,
            "reset dropped the stream filter"
        );

        // And an unfiltered demuxer stays unfiltered.
        let mut all = TsDemux::new();
        all.reset();
        assert!(all.ctx.stream_filter.is_none());
    }

    // ========================================================================
    // Byte index / sync (#163 phase B)
    // ========================================================================

    /// Build a 188-byte packet on `pid` carrying `pcr` (90 kHz ticks) in its
    /// adaptation field. Payload is 0xFF so a stray 0x47 can never appear.
    fn pcr_packet(pid: u16, pcr: u64) -> Vec<u8> {
        let mut p = vec![0xFFu8; TS_PACKET_SIZE];
        p[0] = 0x47;
        p[1] = ((pid >> 8) as u8) & 0x1F;
        p[2] = (pid & 0xFF) as u8;
        p[3] = 0x20; // adaptation field only
        p[4] = (TS_PACKET_SIZE - 5) as u8;
        p[5] = 0x10; // PCR_flag
        p[6] = (pcr >> 25) as u8;
        p[7] = (pcr >> 17) as u8;
        p[8] = (pcr >> 9) as u8;
        p[9] = (pcr >> 1) as u8;
        p[10] = ((pcr & 1) as u8) << 7;
        p[11] = 0;
        p
    }

    /// A packet with no adaptation field, so no PCR.
    fn plain_packet(pid: u16) -> Vec<u8> {
        let mut p = vec![0xFFu8; TS_PACKET_SIZE];
        p[0] = 0x47;
        p[1] = ((pid >> 8) as u8) & 0x1F;
        p[2] = (pid & 0xFF) as u8;
        p[3] = 0x10; // payload only
        p
    }

    #[test]
    fn pcr_is_parsed_from_the_adaptation_field() {
        // 1 second at 90 kHz.
        let pkt = pcr_packet(0x100, 90_000);
        assert_eq!(packet_pcr(&pkt), Some((0x100, 90_000)));
        assert_eq!(packet_pcr(&plain_packet(0x100)), None);
        // A 33-bit PCR near the wrap point survives the bit shuffling.
        let big = (1u64 << 33) - 1;
        assert_eq!(packet_pcr(&pcr_packet(0x1FFF, big)), Some((0x1FFF, big)));
    }

    #[test]
    fn sync_needs_confirmation_from_the_packets_that_follow() {
        // A lone 0x47 in the middle of payload is not a packet boundary.
        let mut data = vec![0x00u8; 4];
        data.push(0x47); // decoy at 4, contradicted 188 bytes later
        data.extend(vec![0x00u8; TS_PACKET_SIZE * 3]);
        // The real stream starts after it.
        let real = data.len();
        for _ in 0..3 {
            data.extend(plain_packet(0x100));
        }
        assert_eq!(find_sync(&data), Some(real));

        // With too little data to contradict anything, the first 0x47 wins —
        // there is nothing else to go on.
        assert_eq!(find_sync(&[0x00, 0x47, 0x00]), Some(1));
        assert_eq!(find_sync(&[0x00, 0x01, 0x02]), None);
    }

    #[test]
    fn a_decoy_sync_byte_no_longer_desynchronises_the_parse() {
        let mut demux = TsDemux::new();
        // A 0x47 inside 100 bytes of leading junk, deliberately *off* the real
        // packet grid. The old "first 0x47 wins" rule locked onto it and every
        // packet after it was parsed 97 bytes out of phase.
        let mut data = vec![0x00u8; 100];
        data[3] = 0x47;
        for second in 0..3u64 {
            data.extend(pcr_packet(0x100, second * 90_000));
        }
        demux.push(&data).unwrap();

        assert_eq!(demux.stats().sync_errors, 1, "the junk prefix is reported");
        assert_eq!(demux.stats().packets_processed, 3);
        assert_eq!(
            demux.stream_position(),
            100 + 3 * TS_PACKET_SIZE as u64,
            "consumed the junk and exactly three packets"
        );
        // The clincher: a misaligned parse finds no PCR at all, because the
        // adaptation-field bits land on payload.
        assert_eq!(demux.index().len(), 3, "PCRs were found, so alignment held");
    }

    /// A program as a muxer writes it: video access units of every size
    /// from a few bytes to many packets, and a data stream beside them.
    fn muxed_program() -> Vec<u8> {
        use crate::elements::mux::{PesOptions, TsMux, TsMuxConfig, TsMuxStreamType, TsMuxTrack};
        let mut mux = TsMux::new(
            TsMuxConfig::new()
                .add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video())
                .add_track(TsMuxTrack::new(258, TsMuxStreamType::Klv).private_data()),
        );
        let mut stream = Vec::new();
        for n in 0..60usize {
            let len = [9, 150, 700, 3_000, 12_000][n % 5];
            let mut unit = vec![0, 0, 0, 1, 0x41];
            // Never a start code, and never a sync byte.
            unit.extend((0..len).map(|i| 0x80 | ((i + n) as u8 & 0x3f)));
            let pts = ClockTime::from_millis(1_000 + n as u64 * 40);
            let options = PesOptions {
                random_access: n % 10 == 0,
            };
            stream.extend(
                mux.write_pes_with(256, &unit, Some(pts), None, options)
                    .unwrap(),
            );
            if n % 3 == 0 {
                let data: Vec<u8> = (0..40).map(|i| 0x90 | ((i + n) as u8 & 0x0f)).collect();
                stream.extend(mux.write_pes(258, &data, Some(pts), None).unwrap());
            }
        }
        stream
    }

    /// What came out of a demuxer, as something two runs can be compared by.
    fn told(frames: &[TsFrame]) -> Vec<(u16, Option<ClockTime>, Vec<u8>)> {
        frames
            .iter()
            .map(|f| (f.pid, f.pts, f.buffer.as_bytes().to_vec()))
            .collect()
    }

    /// The input is read where it lies now (#381), and a packet cut in two
    /// by the end of a call is put back together on its own. However the
    /// stream is cut — on the packet grid, a byte off it, a byte at a time,
    /// at the sizes a socket delivers — the access units are the ones the
    /// whole stream gives in one call.
    #[test]
    fn however_the_stream_is_cut_the_access_units_are_the_same() {
        let stream = muxed_program();
        let whole = {
            let mut demux = TsDemux::new();
            let mut frames = demux.push(&stream).unwrap();
            frames.extend(demux.flush());
            told(&frames)
        };
        assert!(whole.len() > 70, "{} access units", whole.len());

        for cut in [1, 7, 187, 188, 189, 376, 1_000, 1_316, 4_096, 65_536] {
            let mut demux = TsDemux::new();
            // Told as they come and let go of: a consumer holding every
            // access unit of a stream holds every slot of the arena.
            let mut frames = Vec::new();
            for chunk in stream.chunks(cut) {
                frames.extend(told(&demux.push(chunk).unwrap()));
            }
            frames.extend(told(&demux.flush()));
            assert!(frames == whole, "cut every {cut} bytes");
            let stats = demux.stats();
            assert_eq!(stats.sync_errors, 0, "cut every {cut} bytes");
            assert_eq!(
                stats.bytes_processed,
                stream.len() as u64,
                "cut every {cut} bytes"
            );
        }
    }

    /// A packet's head is only joined to the bytes that follow when those
    /// bytes are its tail. If the stream slipped between two calls — bytes
    /// lost on the way — sync is found again as it is found the first
    /// time, and the stream carries on.
    #[test]
    fn a_stream_that_slips_between_two_calls_is_found_again() {
        let stream = muxed_program();
        let whole = {
            let mut demux = TsDemux::new();
            let mut frames = demux.push(&stream).unwrap();
            frames.extend(demux.flush());
            told(&frames)
        };

        // Sixty bytes into a packet, then fifty bytes that never arrive.
        let cut = 20 * TS_PACKET_SIZE + 60;
        let mut demux = TsDemux::new();
        let mut frames = told(&demux.push(&stream[..cut]).unwrap());
        frames.extend(told(&demux.push(&stream[cut + 50..]).unwrap()));
        frames.extend(told(&demux.flush()));

        assert!(demux.stats().sync_errors >= 1, "the slip was noticed");
        assert!(
            frames.len() + 3 >= whole.len(),
            "{} of {}",
            frames.len(),
            whole.len()
        );
        assert_eq!(frames.last(), whole.last(), "and the stream carried on");
    }

    #[test]
    fn the_index_maps_time_to_bytes_from_pcr() {
        let mut demux = TsDemux::new();
        // 10 seconds of CBR: one PCR packet per second, 1000 packets apart.
        for second in 0..10u64 {
            let mut chunk = pcr_packet(0x100, second * 90_000);
            for _ in 0..999 {
                chunk.extend(plain_packet(0x100));
            }
            demux.push(&chunk).unwrap();
        }
        assert_eq!(demux.index().len(), 10, "one anchor per second");

        // Second 5 sits 5000 packets in, exactly.
        let at5 = demux
            .estimate_byte_offset(ClockTime::from_secs(5))
            .expect("index has 10 anchors");
        assert_eq!(at5, 5000 * TS_PACKET_SIZE as u64);

        // Between anchors, linearly.
        let at_2s5 = demux
            .estimate_byte_offset(ClockTime::from_millis(2500))
            .unwrap();
        assert_eq!(at_2s5, 2500 * TS_PACKET_SIZE as u64);

        // Before the start clamps to the first anchor; every answer is on the
        // packet grid.
        assert_eq!(demux.estimate_byte_offset(ClockTime::ZERO), Some(0));
        for target in [0, 1, 1234, 9_999_999_999u64] {
            let off = demux
                .estimate_byte_offset(ClockTime::from_nanos(target))
                .unwrap();
            assert_eq!(off % TS_PACKET_SIZE as u64, 0, "target {target}");
        }
    }

    /// Hand-build a routed frame carrying only what `maybe_refine` reads.
    fn frame_with_pts(pts: ClockTime) -> TsFrame {
        let arena = crate::memory::SharedArena::new(64, 2).unwrap();
        let slot = arena.acquire().unwrap();
        TsFrame {
            buffer: Buffer::new(MemoryHandle::with_len(slot, 8), Metadata::from_sequence(0)),
            pid: 0x100,
            stream_type: TsStreamType::H264,
            pts: Some(pts),
            dts: None,
        }
    }

    /// #173: an ACCURATE seek that lands off-target stages a corrected BYTES
    /// seek — same seqnum, next refinement round — from an index improved by
    /// the mis-landing itself, and stops once the landing is close enough.
    #[test]
    fn an_accurate_seek_stages_corrections_until_it_lands() {
        let mut el = TsDemuxElement::new();
        use crate::element::Demuxer;

        // A misleadingly slow start: anchors at (0s, 0) and (1s, packet 100).
        // Extrapolating 5s from these lands at packet 500 — far short on a
        // stream whose real rate ramps up.
        let mut head = pcr_packet(0x100, 0);
        for _ in 0..99 {
            head.extend(plain_packet(0x100));
        }
        head.extend(pcr_packet(0x100, 90_000));
        el.demux.push(&head).unwrap();

        let target = ClockTime::from_secs(5);
        let seek = SeekEvent::new_time(target)
            .with_flags(SeekFlags::FLUSH | SeekFlags::KEY_UNIT | SeekFlags::ACCURATE);
        let result = el.handle_upstream_event(&Event::Seek(seek.clone()));
        let EventResult::Forward(translated) = result else {
            panic!("expected a translated seek, got {result:?}");
        };
        let Event::Seek(bytes_seek) = &*translated else {
            panic!("expected a BYTES seek");
        };
        let first_offset = bytes_seek.start.position as u64;
        assert_eq!(first_offset, 500 * TS_PACKET_SIZE as u64);

        // The flush trio arrives; the demuxer arms itself to judge the next
        // PTS. The source's Segment reports where it actually resumed.
        el.flush().unwrap();
        el.handle_downstream_event(Event::Segment(crate::event::SegmentEvent::new_bytes(
            first_offset,
            None,
        )));
        // A PCR observed at the landing: the index learns (2s, packet 500).
        el.demux.push(&pcr_packet(0x100, 2 * 90_000)).unwrap();

        // The first post-flush frame says 2s — a 3-second miss.
        el.maybe_refine(&[frame_with_pts(ClockTime::from_secs(2))]);
        let refined = el.take_upstream_event().expect("a correction was staged");
        let Event::Seek(refined) = refined else {
            panic!("expected a refined seek");
        };
        assert_eq!(refined.seqnum(), seek.seqnum(), "same logical seek");
        assert_eq!(refined.refine_round(), 1);
        assert!(refined.epoch() > seek.epoch(), "the correction outranks");
        // Local slope at the landing: (1s, 100p) -> (2s, 500p) is 400 p/s, so
        // 5s ≈ packet 500 + 3 x 400 = 1700.
        assert_eq!(refined.start.position as u64, 1700 * TS_PACKET_SIZE as u64);
        assert!(el.take_upstream_event().is_none(), "staged exactly once");

        // Round 2 lands within the threshold: refinement ends, nothing more
        // is staged, and the executor is free to post SeekDone.
        el.flush().unwrap();
        el.maybe_refine(&[frame_with_pts(ClockTime::from_millis(4_800))]);
        assert!(el.take_upstream_event().is_none());
        assert!(el.refine.is_none(), "the seek is no longer in flight");
    }

    /// What the element tests below feed and watch.
    mod breaks {
        use super::*;
        use crate::codec::adts::AdtsConfig;
        use crate::element::Demuxer;
        use crate::elements::mux::{TsMux, TsMuxConfig, TsMuxStreamType, TsMuxTrack};
        use crate::memory::SharedArena;

        const VIDEO: u16 = 256;
        const AUDIO: u16 = 257;

        pub fn mux() -> TsMux {
            TsMux::new(
                TsMuxConfig::new()
                    .add_track(TsMuxTrack::new(VIDEO, TsMuxStreamType::H264).video())
                    .add_track(TsMuxTrack::new(AUDIO, TsMuxStreamType::AacAdts).audio()),
            )
        }

        /// One video access unit, as the packets that carry it.
        pub fn video(mux: &mut TsMux, ms: u64) -> Vec<u8> {
            let mut au = vec![0, 0, 0, 1, 0x65];
            au.resize(400, 0x11);
            mux.write_pes(VIDEO, &au, Some(ClockTime::from_millis(ms)), None)
                .unwrap()
        }

        /// One ADTS frame, as the packets that carry it.
        pub fn audio(mux: &mut TsMux, ms: u64) -> Vec<u8> {
            let config = AdtsConfig {
                object_type: 2,
                frequency_index: 3,
                channel_configuration: 2,
            };
            let mut frame = config.header(100).unwrap().to_vec();
            frame.resize(frame.len() + 100, 0x22);
            mux.write_pes(AUDIO, &frame, Some(ClockTime::from_millis(ms)), None)
                .unwrap()
        }

        /// What one call to the element produced.
        pub struct Call {
            /// `(is video, flagged DISCONT)` for each access unit out.
            pub units: Vec<(bool, bool)>,
            /// The segment the call staged, if it staged one.
            pub segment: Option<ClockTime>,
        }

        /// Feed `bytes` as one input buffer and report what came of it.
        pub fn feed(el: &mut TsDemuxElement, bytes: &[u8], discont: bool) -> Call {
            let arena = SharedArena::new(bytes.len().max(188), 1).unwrap();
            let mut slot = arena.acquire().unwrap();
            slot.data_mut()[..bytes.len()].copy_from_slice(bytes);
            let mut metadata = Metadata::from_sequence(0);
            if discont {
                metadata = metadata.discont();
            }
            let routed = el
                .demux(Buffer::new(
                    MemoryHandle::with_len(slot, bytes.len()),
                    metadata,
                ))
                .unwrap();
            let units = routed
                .0
                .iter()
                .map(|(pad, buffer)| (pad.0 == 0, buffer.metadata().is_discont()))
                .collect();
            let segment = el.take_downstream_event().map(|event| match event {
                Event::Segment(segment) => ClockTime::from_nanos(segment.start as u64),
                other => panic!("staged {other:?}"),
            });
            Call { units, segment }
        }

        /// One access unit out of the element, as the rendition tests see it.
        #[derive(Debug, Clone, Copy, PartialEq)]
        pub struct Unit {
            pub video: bool,
            /// Decode time where there is one, else presentation time: the
            /// order the merge keeps.
            pub at: ClockTime,
            pub stream_id: u32,
            pub discont: bool,
        }

        fn units(routed: &crate::element::RoutedOutput) -> Vec<Unit> {
            routed
                .0
                .iter()
                .map(|(pad, buffer)| {
                    let meta = buffer.metadata();
                    Unit {
                        video: pad.0 == 0,
                        at: meta.effective_dts(),
                        stream_id: meta.stream_id,
                        discont: meta.is_discont(),
                    }
                })
                .collect()
        }

        /// Feed `bytes` as one input buffer of stream `stream` — 0 for the
        /// transport stream, [`AUDIO_RENDITION_STREAM`] for the rendition —
        /// the first of a segment on timeline `dsn` when one is given.
        ///
        /// [`AUDIO_RENDITION_STREAM`]: crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM
        pub fn feed_from(
            el: &mut TsDemuxElement,
            bytes: &[u8],
            stream: u32,
            discont: bool,
            dsn: Option<u64>,
        ) -> (Vec<Unit>, Option<ClockTime>) {
            let arena = SharedArena::new(bytes.len().max(188), 1).unwrap();
            let mut slot = arena.acquire().unwrap();
            slot.data_mut()[..bytes.len()].copy_from_slice(bytes);
            let mut metadata = Metadata::from_sequence(0);
            metadata.stream_id = stream;
            if discont {
                metadata = metadata.discont();
            }
            if let Some(dsn) = dsn {
                metadata.set(DISCONTINUITY_SEQUENCE, dsn);
            }
            let routed = el
                .demux(Buffer::new(
                    MemoryHandle::with_len(slot, bytes.len()),
                    metadata,
                ))
                .unwrap();
            let segment = el.take_downstream_event().map(|event| match event {
                Event::Segment(segment) => ClockTime::from_nanos(segment.start as u64),
                other => panic!("staged {other:?}"),
            });
            (units(&routed), segment)
        }

        /// What the element lets out at end of stream.
        pub fn drain(el: &mut TsDemuxElement) -> (Vec<Unit>, Option<ClockTime>) {
            let mut out = Vec::new();
            loop {
                match el.produce().unwrap() {
                    crate::element::DemuxerProduce::Routed(routed) => out.extend(units(&routed)),
                    crate::element::DemuxerProduce::Eos => break,
                    other => panic!("at end of stream: {other:?}"),
                }
            }
            let segment = el.take_downstream_event().map(|event| match event {
                Event::Segment(segment) => ClockTime::from_nanos(segment.start as u64),
                other => panic!("staged {other:?}"),
            });
            (out, segment)
        }

        /// A packed audio segment: a timestamp tag for `ms`, then `count`
        /// ADTS frames.
        pub fn packed(ms: u64, count: usize) -> Vec<u8> {
            let config = AdtsConfig {
                object_type: 2,
                frequency_index: 3,
                channel_configuration: 2,
            };
            let mut bytes = crate::codec::id3::timestamp_tag(ms * 90);
            for _ in 0..count {
                bytes.extend_from_slice(&config.header(60).unwrap());
                bytes.extend(std::iter::repeat_n(0x33, 60));
            }
            bytes
        }

        /// Whether `units` leave in the order of their times, a rendition's
        /// sound ahead of a picture it ties with.
        pub fn in_time_order(units: &[Unit]) -> bool {
            units
                .windows(2)
                .all(|w| w[0].at < w[1].at || (w[0].at == w[1].at && (!w[0].video || w[1].video)))
        }
    }

    /// One break, one segment — however many calls its streams take to
    /// arrive on the far side of it.
    ///
    /// Each PID's first access unit on a new timeline is flagged, and they
    /// need not come out together: sound can trail a long keyframe by
    /// several input buffers. The second flag used to look like a second
    /// discontinuity, and staged a second segment anchored at *that* frame —
    /// every pad's origin moved twice for a break that was crossed once.
    #[test]
    fn a_break_is_anchored_once_however_late_its_other_streams_arrive() {
        use breaks::*;
        let mut el = TsDemuxElement::new();

        let mut old = mux();
        let mut calls = vec![
            feed(&mut el, &video(&mut old, 1_000), false),
            feed(&mut el, &audio(&mut old, 1_000), false),
            feed(&mut el, &video(&mut old, 1_040), false),
            feed(&mut el, &audio(&mut old, 1_021), false),
        ];
        assert!(calls.iter().all(|call| call.segment.is_none()));

        // Another encoder, another clock — and its sound starts three
        // pictures after its first picture.
        let mut new = mux();
        calls.clear();
        calls.push(feed(&mut el, &video(&mut new, 900_000), true));
        calls.push(feed(&mut el, &video(&mut new, 900_040), false));
        calls.push(feed(&mut el, &video(&mut new, 900_080), false));
        calls.push(feed(&mut el, &audio(&mut new, 900_100), false));
        calls.push(feed(&mut el, &audio(&mut new, 900_121), false));
        calls.push(feed(&mut el, &video(&mut new, 900_120), false));

        let staged: Vec<(usize, ClockTime)> = calls
            .iter()
            .enumerate()
            .filter_map(|(i, call)| call.segment.map(|at| (i, at)))
            .collect();
        assert_eq!(staged.len(), 1, "one segment for one break: {staged:?}");
        assert_eq!(staged[0].1, ClockTime::from_millis(900_000));

        // And the case really was the one described: the sound's first
        // access unit on the new timeline came out flagged, in a call after
        // the one that staged the segment.
        let late = calls
            .iter()
            .position(|call| call.units.contains(&(false, true)))
            .expect("the new timeline's first audio frame is flagged");
        assert!(
            late > staged[0].0,
            "audio at call {late}, segment at {}",
            staged[0].0
        );
        assert_eq!(el.demux().discontinuities(), 1);
    }

    /// A rendition's sound leaves interleaved with the pictures, by time,
    /// and the transport stream's own sound does not leave at all (#360).
    ///
    /// The source sends a segment of sound ahead of the pictures it goes
    /// with; out of the element it must not be a segment ahead, or a
    /// pipeline whose branches pace against each other stalls.
    #[test]
    fn a_rendition_leaves_interleaved_with_the_stream_by_time() {
        use crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM as RENDITION;
        use breaks::*;
        let mut el = TsDemuxElement::new();
        let mut out = Vec::new();

        // Six frames of sound, 1000 ms to 1106.7 ms, all at once.
        let (units, _) = feed_from(&mut el, &packed(1_000, 6), RENDITION, false, Some(0));
        assert!(units.is_empty(), "sound waits for the pictures: {units:?}");

        let mut ts = mux();
        let mut first = true;
        for ms in [1_000, 1_040, 1_080, 1_120] {
            let (units, _) = feed_from(&mut el, &video(&mut ts, ms), 0, false, first.then_some(0));
            first = false;
            out.extend(units);
            // The variant's own sound, which the rendition replaces — and
            // which says how far the stream has got.
            let (units, _) = feed_from(&mut el, &audio(&mut ts, ms), 0, false, None);
            out.extend(units);
        }
        out.extend(drain(&mut el).0);

        assert!(in_time_order(&out), "{out:#?}");
        let sound: Vec<_> = out.iter().filter(|u| !u.video).collect();
        assert_eq!(
            sound.len(),
            6,
            "every frame of the rendition, and only those"
        );
        assert!(
            sound
                .iter()
                .all(|u| u.stream_id == u32::from(PackedAudio::PID))
        );
        assert_eq!(out.iter().filter(|u| u.video).count(), 4);
        // A count of samples, not a sum of rounded frame lengths.
        let fifth = 5 * 1024 * 1_000_000_000 / 48_000;
        assert_eq!(sound[5].at, ClockTime::from_nanos(1_000_000_000 + fifth));
    }

    /// A demuxer built for pictures alone does not read a rendition: its
    /// `audio` pad is not linked, so every frame of it would be shed there,
    /// one at a time, and counted as a drop (#419).
    #[test]
    fn a_video_only_demuxer_does_not_read_a_rendition() {
        use crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM as RENDITION;
        use breaks::*;
        let mut el = TsDemuxElement::with_demux(TsDemux::video_only());
        let mut out = Vec::new();

        let (units, _) = feed_from(&mut el, &packed(1_000, 6), RENDITION, false, Some(0));
        out.extend(units);
        let mut ts = mux();
        let mut first = true;
        for ms in [1_000, 1_040, 1_080, 1_120] {
            let (units, _) = feed_from(&mut el, &video(&mut ts, ms), 0, false, first.then_some(0));
            first = false;
            out.extend(units);
            let (units, _) = feed_from(&mut el, &packed(ms + 200, 2), RENDITION, false, None);
            out.extend(units);
        }
        out.extend(drain(&mut el).0);

        assert_eq!(out.iter().filter(|u| u.video).count(), 4);
        assert!(out.iter().all(|u| u.video), "no sound at all: {out:#?}");
        assert!(el.rendition.is_none(), "and none kept waiting");
    }

    /// Across a discontinuity, timestamps are not compared: the rendition's
    /// sound on the far side waits for the pictures to get there, however
    /// small its timestamps — and the break is anchored once, for both.
    #[test]
    fn a_rendition_waits_for_the_stream_to_cross_a_break() {
        use crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM as RENDITION;
        use breaks::*;
        let mut el = TsDemuxElement::new();
        let mut out = Vec::new();
        let mut segments = Vec::new();
        let mut take = |(units, segment): (Vec<Unit>, Option<ClockTime>)| {
            out.extend(units);
            segments.extend(segment);
            out.clone()
        };

        let mut old = mux();
        take(feed_from(
            &mut el,
            &packed(1_000, 3),
            RENDITION,
            false,
            Some(0),
        ));
        take(feed_from(
            &mut el,
            &video(&mut old, 1_000),
            0,
            false,
            Some(0),
        ));
        take(feed_from(&mut el, &video(&mut old, 1_040), 0, false, None));

        // The advertisement: its sound comes first, on timeline 1, with a
        // clock that starts far below the programme's.
        let so_far = take(feed_from(
            &mut el,
            &packed(200, 3),
            RENDITION,
            true,
            Some(1),
        ));
        let before = so_far.len();
        assert!(
            so_far.iter().all(|u| u.at >= ClockTime::from_millis(1_000)),
            "the advertisement's sound waits for its pictures: {so_far:#?}"
        );

        let mut new = mux();
        for (i, ms) in [200, 240, 280].into_iter().enumerate() {
            let first = i == 0;
            take(feed_from(
                &mut el,
                &video(&mut new, ms),
                0,
                first,
                first.then_some(1),
            ));
        }
        take(drain(&mut el));
        drop(take);

        // Everything of the programme, then everything of the advertisement.
        let programme = |u: &Unit| u.at >= ClockTime::from_millis(1_000);
        let first_ad = out.iter().position(|u| !programme(u)).unwrap();
        assert!(first_ad >= before);
        assert!(out[..first_ad].iter().all(programme), "{out:#?}");
        assert!(out[first_ad..].iter().all(|u| !programme(u)), "{out:#?}");
        assert!(in_time_order(&out[first_ad..]), "{out:#?}");
        assert_eq!(out.iter().filter(|u| !u.video).count(), 6);

        // One break, one segment, at the earliest of either stream's first
        // unit beyond it — and each stream's first unit says it is one.
        assert_eq!(segments, [ClockTime::from_millis(200)]);
        let flagged: Vec<_> = out.iter().filter(|u| u.discont).collect();
        assert_eq!(flagged.len(), 2, "{flagged:#?}");
        assert!(flagged.iter().all(|u| u.at == ClockTime::from_millis(200)));
    }

    /// Sound from before the first picture has nothing to be shown with: a
    /// rendition joined a segment early does not open the stream early.
    #[test]
    fn sound_ahead_of_the_first_picture_is_let_go() {
        use crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM as RENDITION;
        use breaks::*;
        let mut el = TsDemuxElement::new();
        // Two seconds of sound before the picture starts, and some after.
        feed_from(&mut el, &packed(8_000, 100), RENDITION, false, Some(0));
        let mut ts = mux();
        let mut out = Vec::new();
        for ms in [10_000, 10_040] {
            out.extend(feed_from(&mut el, &video(&mut ts, ms), 0, false, None).0);
        }
        out.extend(drain(&mut el).0);
        let sound: Vec<_> = out.iter().filter(|u| !u.video).collect();
        // The frame that straddles the first picture stays.
        let first = sound[0].at;
        assert!(first <= ClockTime::from_millis(10_000), "{first:?}");
        assert!(first > ClockTime::from_millis(9_970), "{first:?}");
        assert!(in_time_order(&out), "{out:#?}");
    }

    /// A flushing seek leaves nothing of the rendition waiting: what waited
    /// was on the far side of the seek.
    #[test]
    fn a_flush_lets_go_of_the_waiting_sound() {
        use crate::element::Demuxer;
        use crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM as RENDITION;
        use breaks::*;
        let mut el = TsDemuxElement::new();
        feed_from(&mut el, &packed(1_000, 4), RENDITION, false, Some(0));
        Demuxer::flush(&mut el).unwrap();
        let mut ts = mux();
        let mut out = feed_from(&mut el, &video(&mut ts, 5_000), 0, false, Some(0)).0;
        out.extend(feed_from(&mut el, &video(&mut ts, 5_040), 0, false, None).0);
        out.extend(drain(&mut el).0);
        assert!(out.iter().all(|u| u.video), "{out:#?}");
    }

    /// At end of stream whatever waits leaves, and sound the pictures never
    /// reached is not lost.
    #[test]
    fn at_the_end_the_waiting_sound_leaves() {
        use crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM as RENDITION;
        use breaks::*;
        let mut el = TsDemuxElement::new();
        let mut ts = mux();
        let mut out = feed_from(&mut el, &video(&mut ts, 1_000), 0, false, Some(0)).0;
        out.extend(feed_from(&mut el, &packed(1_000, 10), RENDITION, false, Some(0)).0);
        let (tail, segment) = drain(&mut el);
        out.extend(tail);
        assert_eq!(segment, None);
        assert_eq!(out.iter().filter(|u| !u.video).count(), 10);
        assert!(in_time_order(&out), "{out:#?}");
    }

    /// A stream that stops while its rendition goes on does not hold the
    /// sound for ever: past a bound the oldest leave, out of step.
    #[test]
    fn a_rendition_far_ahead_is_let_through() {
        use crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM as RENDITION;
        use breaks::*;
        let mut el = TsDemuxElement::new();
        let over = 40;
        let (out, _) = feed_from(
            &mut el,
            &packed(1_000, TsDemuxElement::MAX_WAITING + over),
            RENDITION,
            false,
            Some(0),
        );
        assert_eq!(out.len(), over);
        assert_eq!(out[0].at, ClockTime::from_millis(1_000));
        assert_eq!(el.waiting.len(), TsDemuxElement::MAX_WAITING);
    }

    /// A rendition may be a transport stream of its own: its first byte
    /// says so, and its sound is read and merged the same way.
    #[test]
    fn a_rendition_in_a_transport_stream_is_read_as_one() {
        use crate::elements::streaming::m3u8::AUDIO_RENDITION_STREAM as RENDITION;
        use breaks::*;
        let mut el = TsDemuxElement::new();
        let mut rendition = mux();
        let mut bytes = Vec::new();
        for ms in [1_000, 1_021, 1_042] {
            bytes.extend(audio(&mut rendition, ms));
        }
        assert_eq!(bytes[0], 0x47);
        let mut out = feed_from(&mut el, &bytes, RENDITION, false, Some(0)).0;
        let mut ts = mux();
        for ms in [1_000, 1_040, 1_080] {
            out.extend(feed_from(&mut el, &video(&mut ts, ms), 0, false, None).0);
        }
        out.extend(drain(&mut el).0);
        assert!(in_time_order(&out), "{out:#?}");
        assert_eq!(out.iter().filter(|u| !u.video).count(), 3);
        assert!(matches!(
            el.rendition.as_ref().unwrap().reader,
            RenditionReader::Ts(_)
        ));
    }

    /// A seek is not a discontinuity, even on a stream that has had one.
    ///
    /// A flush rebuilds the parser, and with it the collectors. They used to
    /// start out on timeline zero, so once any discontinuity had moved the
    /// stream on from zero, the first access unit of every PID after every
    /// later seek was flagged — restarting the decoders, and re-anchoring a
    /// timeline nothing had happened to.
    #[test]
    fn a_seek_after_a_discontinuity_flags_nothing() {
        use crate::element::Demuxer;
        use breaks::*;
        let mut el = TsDemuxElement::new();

        let mut old = mux();
        feed(&mut el, &video(&mut old, 1_000), false);
        feed(&mut el, &video(&mut old, 1_040), false);
        let mut new = mux();
        feed(&mut el, &video(&mut new, 900_000), true);
        feed(&mut el, &video(&mut new, 900_040), false);
        assert_eq!(el.demux().discontinuities(), 1);

        // The seek: a flush, then the same stream from somewhere else in it.
        // A fresh muxer stands in for "somewhere else": the tables again,
        // then pictures and sound arriving in different calls.
        el.flush().unwrap();
        let mut later = mux();
        let calls = [
            feed(&mut el, &video(&mut later, 950_000), false),
            feed(&mut el, &video(&mut later, 950_040), false),
            feed(&mut el, &audio(&mut later, 950_000), false),
            feed(&mut el, &audio(&mut later, 950_021), false),
            feed(&mut el, &video(&mut later, 950_080), false),
        ];
        let units: Vec<(bool, bool)> = calls.iter().flat_map(|c| c.units.clone()).collect();
        assert!(units.len() >= 3, "{units:?}");
        assert!(
            units.iter().all(|(_, discont)| !discont),
            "nothing after a seek is a discontinuity: {units:?}"
        );
        assert!(calls.iter().all(|call| call.segment.is_none()));
        assert_eq!(el.demux().discontinuities(), 1, "and none was counted");
    }

    /// A source that moves without a flush — a queued seek, a `SEGMENT`
    /// loop — says so with a byte segment and nothing else. The clock's leap
    /// across it is the seek, not a discontinuity; the same leap with no
    /// segment in front of it still is one.
    #[test]
    fn a_reposition_without_a_flush_is_not_a_discontinuity() {
        use crate::element::Demuxer;
        use breaks::*;
        let far = |el: &mut TsDemuxElement, announced: bool| {
            let mut mux = mux();
            feed(el, &video(&mut mux, 1_000), false);
            feed(el, &video(&mut mux, 1_040), false);
            if announced {
                el.handle_downstream_event(Event::Segment(crate::event::SegmentEvent::new_bytes(
                    1 << 20,
                    None,
                )));
            }
            // A minute on, on the same clock.
            let calls = [
                feed(el, &video(&mut mux, 61_000), false),
                feed(el, &video(&mut mux, 61_040), false),
                feed(el, &video(&mut mux, 61_080), false),
            ];
            (
                calls.iter().any(|call| call.segment.is_some()),
                calls
                    .iter()
                    .flat_map(|call| call.units.clone())
                    .any(|(_, discont)| discont),
            )
        };

        let mut el = TsDemuxElement::new();
        let (staged, flagged) = far(&mut el, true);
        assert_eq!(
            el.demux().discontinuities(),
            0,
            "the seek explains the leap"
        );
        assert!(!staged && !flagged);
        assert!(el.demux().index().len() >= 2, "the index kept its anchors");

        // Unannounced, the same minute is a break in the timeline.
        let mut el = TsDemuxElement::new();
        let (staged, flagged) = far(&mut el, false);
        assert_eq!(el.demux().discontinuities(), 1);
        assert!(staged && flagged);
    }

    /// Without ACCURATE nothing changes: one shot, no in-flight state.
    #[test]
    fn a_plain_seek_stages_no_corrections() {
        let mut el = TsDemuxElement::new();
        use crate::element::Demuxer;

        let mut head = pcr_packet(0x100, 0);
        for _ in 0..99 {
            head.extend(plain_packet(0x100));
        }
        head.extend(pcr_packet(0x100, 90_000));
        el.demux.push(&head).unwrap();

        let seek = SeekEvent::new_time(ClockTime::from_secs(5));
        assert!(matches!(
            el.handle_upstream_event(&Event::Seek(seek)),
            EventResult::Forward(_)
        ));
        el.flush().unwrap();
        el.maybe_refine(&[frame_with_pts(ClockTime::from_secs(2))]);
        assert!(el.take_upstream_event().is_none());
    }

    #[test]
    fn a_thin_index_refuses_to_guess() {
        let mut demux = TsDemux::new();
        assert_eq!(demux.estimate_byte_offset(ClockTime::from_secs(1)), None);
        demux.push(&pcr_packet(0x100, 0)).unwrap();
        assert_eq!(
            demux.estimate_byte_offset(ClockTime::from_secs(1)),
            None,
            "one anchor gives a point, not a slope"
        );
    }

    #[test]
    fn estimates_are_clamped_to_the_stream_size() {
        let mut demux = TsDemux::new();
        for second in 0..3u64 {
            let mut chunk = pcr_packet(0x100, second * 90_000);
            for _ in 0..99 {
                chunk.extend(plain_packet(0x100));
            }
            demux.push(&chunk).unwrap();
        }
        let total = 300 * TS_PACKET_SIZE as u64;
        demux.set_stream_total(Some(total));
        // An hour into a 3-second file: the last packet, not past the end.
        let off = demux
            .estimate_byte_offset(ClockTime::from_secs(3600))
            .unwrap();
        assert!(off < total, "{off} must be inside a {total}-byte stream");
        assert_eq!(off, total - TS_PACKET_SIZE as u64);
    }

    #[test]
    fn a_second_pcr_pid_does_not_corrupt_the_index() {
        let mut demux = TsDemux::new();
        // Program A ticks forward; program B carries a wildly different clock
        // on another PID and must be ignored entirely.
        for second in 0..4u64 {
            let mut chunk = pcr_packet(0x100, second * 90_000);
            chunk.extend(pcr_packet(0x200, 9_000_000 + second * 90_000));
            for _ in 0..98 {
                chunk.extend(plain_packet(0x100));
            }
            demux.push(&chunk).unwrap();
        }
        assert_eq!(demux.index().len(), 4);
        assert_eq!(
            demux.estimate_byte_offset(ClockTime::from_secs(1)),
            Some(100 * TS_PACKET_SIZE as u64)
        );
    }

    #[test]
    fn a_flush_keeps_the_index_and_a_reset_drops_it() {
        let mut demux = TsDemux::new();
        for second in 0..3u64 {
            let mut chunk = pcr_packet(0x100, second * 90_000);
            for _ in 0..99 {
                chunk.extend(plain_packet(0x100));
            }
            demux.push(&chunk).unwrap();
        }
        assert_eq!(demux.index().len(), 3);

        demux.reset_parser();
        assert_eq!(
            demux.index().len(),
            3,
            "the index survives a flush — it is what makes the next seek work"
        );
        assert!(
            demux.stats().packets_processed > 0,
            "counters are not timeline state"
        );

        demux.reset();
        assert!(demux.index().is_empty(), "a full reset starts over");
    }

    #[test]
    fn post_seek_anchors_land_at_their_real_offsets() {
        let mut demux = TsDemux::new();
        // Read the first 2 seconds...
        for second in 0..2u64 {
            let mut chunk = pcr_packet(0x100, second * 90_000);
            for _ in 0..99 {
                chunk.extend(plain_packet(0x100));
            }
            demux.push(&chunk).unwrap();
        }
        // ...then the source seeks to second 8 and says where it landed.
        demux.reset_parser();
        demux.set_stream_position(800 * TS_PACKET_SIZE as u64);
        let mut chunk = pcr_packet(0x100, 8 * 90_000);
        for _ in 0..99 {
            chunk.extend(plain_packet(0x100));
        }
        demux.push(&chunk).unwrap();

        assert_eq!(demux.index().len(), 3);
        // The new anchor is placed at 800 packets, so the estimate for second
        // 4 interpolates across the gap instead of being nonsense.
        assert_eq!(
            demux.estimate_byte_offset(ClockTime::from_secs(4)),
            Some(400 * TS_PACKET_SIZE as u64)
        );
    }

    #[test]
    fn test_ts_packet_size() {
        assert_eq!(TS_PACKET_SIZE, 188);
    }

    #[test]
    fn test_ts_stream_type_from_mpeg() {
        let h264: TsStreamType = StreamType::H264.into();
        assert_eq!(h264, TsStreamType::H264);

        let h265: TsStreamType = StreamType::H265.into();
        assert_eq!(h265, TsStreamType::H265);

        let adts: TsStreamType = StreamType::ADTS.into();
        assert_eq!(adts, TsStreamType::AacAdts);
    }

    /// #346: what a TIME seek becomes depends on what the source counts in,
    /// and the source's segments are what say.
    #[test]
    fn a_time_seek_is_passed_on_unless_the_source_counts_in_bytes() {
        use crate::element::Demuxer;
        use crate::event::{SeekPosition, SegmentEvent};

        let seek = SeekEvent::new_time(ClockTime::from_secs(7))
            .with_flags(SeekFlags::FLUSH | SeekFlags::KEY_UNIT | SeekFlags::ACCURATE)
            .with_stop(SeekPosition::set(9_000_000_000));
        let passed = |answer: EventResult| match answer {
            EventResult::Forward(event) => match *event {
                Event::Seek(passed) => passed,
                other => panic!("forwarded a {}", other.name()),
            },
            _ => panic!("not passed on"),
        };
        let check = |passed: SeekEvent| {
            assert_eq!(passed.seqnum(), seek.seqnum());
            assert_eq!(passed.format, SegmentFormat::Time);
            assert_eq!(passed.start.position, 7_000_000_000);
            assert_eq!(passed.stop.position, 9_000_000_000);
            assert!(
                passed
                    .flags
                    .contains(SeekFlags::FLUSH | SeekFlags::KEY_UNIT)
            );
            // The source's segment has to start where it landed.
            assert!(!passed.flags.contains(SeekFlags::ACCURATE));
        };

        // Nothing said yet, and nothing to estimate from: passed on.
        let mut element = TsDemuxElement::new();
        check(passed(
            element.handle_upstream_event(&Event::Seek(seek.clone())),
        ));

        // A source that counts in time: passed on.
        let time = SegmentEvent::new_time(ClockTime::ZERO, Some(ClockTime::from_secs(60)));
        let _ = element.handle_downstream_event(Event::Segment(time));
        check(passed(
            element.handle_upstream_event(&Event::Seek(seek.clone())),
        ));
        assert!(element.take_upstream_event().is_none(), "nothing to refine");

        // A source that counts in bytes: a byte estimate or nothing — and
        // with no index, nothing.
        let bytes = SegmentEvent::new_bytes(0, Some(1 << 20));
        let _ = element.handle_downstream_event(Event::Segment(bytes));
        assert!(matches!(
            element.handle_upstream_event(&Event::Seek(seek.clone())),
            EventResult::NotHandled
        ));
    }
}
