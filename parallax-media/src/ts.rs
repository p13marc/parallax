//! MPEG Transport Stream parsing: packets in, access units out.
//!
//! [`TsDemux`] finds the packet grid, follows PAT and PMT, reassembles PES
//! packets into access units (one buffer per video access unit, one per
//! audio frame), unwraps the 33-bit clock, and keeps a time-to-byte index
//! from the PCR. It names no arena and no pipeline: where an access unit's
//! bytes go is a [`UnitStore`], so the engine writes them into shared memory
//! and a browser into a `Vec`.
//!
//! ```
//! use parallax_media::ts::{TsDemux, TsStreamType};
//!
//! let mut demux: TsDemux = TsDemux::new();
//! # let ts_data = [0u8; 0];
//! for frame in demux.push(&ts_data).unwrap() {
//!     if frame.stream_type == TsStreamType::H264 {
//!         let _access_unit: &[u8] = frame.buffer.as_bytes();
//!     }
//! }
//! ```
//!
//! The pipeline element that wraps this (`TsDemuxElement`: pads, seeking,
//! audio renditions) is in the engine.

use crate::clock::ClockTime;
use crate::error::{Error, Result};
use crate::metadata::{BufferFlags, Metadata};
use crate::output::{UnitStore, VecStore};

use mpeg2ts_reader::StreamType;
use mpeg2ts_reader::demultiplex::{
    self, DemuxContext, FilterChangeset, FilterRequest, NullPacketFilter, PacketFilter,
    PatPacketFilter, PmtPacketFilter,
};
use mpeg2ts_reader::pes::{self, ElementaryStreamConsumer, PesContents, PesHeader};
use mpeg2ts_reader::psi::pat::PAT_PID;

use std::collections::VecDeque;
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
pub(crate) struct Unwrap33 {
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
    pub fn unwrap(&mut self, raw: u64) -> u64 {
        let value = match self.last {
            Some(last) => Self::near(last, raw),
            None => raw & (Self::WRAP - 1),
        };
        self.last = Some(value);
        value
    }

    /// Start over: the next value is taken as it is. For a timeline that has
    /// nothing to do with the one before.
    pub fn restart(&mut self) {
        self.last = None;
    }
}

/// 90 kHz ticks → ns, exactly: 1e9 / 90_000 = 100_000 / 9.
pub(crate) fn ticks_to_ns(ticks: u64) -> u64 {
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
        // Later in time is further into the stream. What says otherwise is on
        // another timeline, reached by a seek rather than by reading over the
        // jump, and between the others it would place times anywhere.
        let before = pos.checked_sub(1).map(|i| self.anchors[i].1);
        let after = self.anchors.get(pos).map(|(_, o)| *o);
        if before.is_some_and(|o| o >= offset) || after.is_some_and(|o| o <= offset) {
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
///
/// `U` is what the demuxer's [`UnitStore`] makes of an access unit: a
/// `Buffer` in the engine, a [`SharedUnit`](crate::output::SharedUnit) with
/// the default store.
#[derive(Debug)]
pub struct TsFrame<U> {
    /// The frame's bytes and metadata.
    pub buffer: U,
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
#[non_exhaustive]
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
/// the whole run into **one** slot of the store and hands every frame out as a
/// slice of it — the same shape the RTP payloaders use, for the same reason.
///
/// One input buffer routinely holds dozens of access units: 64 KiB of
/// 128 kbit/s audio is four seconds, some 190 frames. With a slot per frame, all
/// of them are alive at once before the first is routed, and the engine's arena
/// — 64 slots standalone, or the executor's budget, which counts buffers *in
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
    /// The PES being received passed [`CollectorState::MAX_PES`] and was
    /// dropped: its remaining packets are ignored until the next one starts.
    oversized: bool,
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
    /// The stream delimited until a break, and has not said since whether
    /// it still does. See [`Self::reset`].
    unsure: bool,
    /// PES dropped in a row while `unsure`, for [`Self::GIVE_UP`].
    rejected: u32,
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

    /// While `unsure`, this many PES in a row that neither delimit nor open a
    /// unit [`starts_unit`](Self::starts_unit) knows settle it: the stream
    /// stopped delimiting, and its PES are taken whole from here. A
    /// delimiting stream shows a delimiter every few PES at most, while one
    /// that opens on something the check does not know would otherwise be
    /// dropped for good, which is #556 again.
    const GIVE_UP: u32 = 64;

    /// Forget the unit being assembled: part of it is not coming.
    fn lose(&mut self) {
        self.open = false;
        self.pending.clear();
    }

    /// The stream broke here (lost packets, restarted counters, a new
    /// stream): forget the unit, and that the stream delimits (#556). What
    /// comes next may be another muxer's, one that writes no delimiters;
    /// with `delimited` kept, no unit would ever open again and every PES
    /// after the break would be dropped. A stream that does delimit says so
    /// again at its next delimiter.
    ///
    /// Until then the stream is `unsure`. A delimiting muxer may split one
    /// picture over several PES, the later ones with no delimiter, and the
    /// first of those after a hole is the tail of a picture whose head was
    /// lost. Such a PES is dropped, as when `delimited` was kept: only a
    /// PES that [starts an access unit](Self::starts_unit) is taken whole.
    fn reset(&mut self) {
        self.lose();
        self.unsure |= self.delimited;
        self.delimited = false;
    }

    /// Whether `data` opens where an access unit can open: on a parameter
    /// set, an SEI or a delimiter, or on the first slice of a picture. The
    /// tail of a picture split over PES packets opens mid-NAL, or on a
    /// slice that is not its picture's first.
    fn starts_unit(data: &[u8], hevc: bool) -> bool {
        // A start code, after any number of zero bytes (two at least).
        let zeros = data.iter().take_while(|b| **b == 0).count();
        if zeros < 2 || data.get(zeros) != Some(&1) {
            return false;
        }
        let code = zeros + 1;
        if hevc {
            let (Some(header), Some(first)) = (data.get(code), data.get(code + 2)) else {
                return false;
            };
            match (header >> 1) & 0x3F {
                // VPS, SPS, PPS, AUD, prefix SEI.
                32..=35 | 39 => true,
                // A slice segment: first_slice_segment_in_pic_flag.
                0..=21 => first & 0x80 != 0,
                _ => false,
            }
        } else {
            let (Some(header), Some(first)) = (data.get(code), data.get(code + 1)) else {
                return false;
            };
            match header & 0x1F {
                // SEI, SPS, PPS, AUD; SPS extension, prefix NAL, subset SPS.
                6..=9 | 13..=15 => true,
                // A slice: first_mb_in_slice is ue(v), and 0 is the one bit 1.
                1 | 5 => first & 0x80 != 0,
                _ => false,
            }
        }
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
                oversized: false,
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
    /// Past this, what is being received is not a PES anyone can use (#549).
    /// A video PES states no length and ends only when the next one starts,
    /// so a stream that never starts another on the PID, or a damaged one,
    /// would grow `current_data` for as long as it ran. The same ceiling as
    /// [`AuAssembler::MAX_UNIT`]: a PES holds an access unit or a few.
    const MAX_PES: usize = 32 << 20;

    fn discard(&mut self) {
        self.current_data.clear();
        self.current_pts = None;
        self.current_dts = None;
    }

    /// Take the next bytes of the PES being received, or drop the PES once
    /// it passes [`Self::MAX_PES`].
    fn append(&mut self, bytes: &[u8]) {
        if self.oversized {
            return;
        }
        if self.current_data.len() + bytes.len() > Self::MAX_PES {
            tracing::warn!(
                "tsdemux: PID {:#x}: a PES passed {} MiB without the next one starting — \
                 dropped up to the next one",
                self.pid,
                Self::MAX_PES >> 20
            );
            self.discard();
            // The capacity goes too: it is what this guards.
            self.current_data = Vec::new();
            self.frames.reset();
            // An access unit continued into what was dropped, and the
            // stream is broken here like any other way.
            self.au.reset();
            self.oversized = true;
            return;
        }
        self.current_data.extend_from_slice(bytes);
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
        // getting it from the far side of a counter jump, and what comes
        // after it may be another muxer's.
        self.frames.reset();
        self.au.reset();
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
        let hevc = self.stream_type == TsStreamType::H265;
        let starts = AuAssembler::delimiters(&data, hevc);

        if !self.au.delimited && starts.is_empty() {
            if self.au.unsure
                && !AuAssembler::starts_unit(&data, hevc)
                && self.au.rejected < AuAssembler::GIVE_UP
            {
                self.au.rejected += 1;
                tracing::debug!(
                    "tsdemux: PID {:#x}: the tail of a unit lost in a break — dropped",
                    self.pid
                );
            } else {
                self.au.unsure = false;
                self.au.rejected = 0;
                self.emit(&data, pts, dts, None);
            }
        } else {
            self.au.delimited = true;
            self.au.unsure = false;
            self.au.rejected = 0;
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
        state.au.reset();
    }

    fn begin_packet(&mut self, _ctx: &mut Ctx, header: PesHeader<'_>) {
        let mut state = self.state.lock().unwrap();
        // Flush previous frame if any
        state.flush_frame();
        state.oversized = false;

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
                state.append(parsed.payload());
            }
            PesContents::Parsed(None) => {
                // No parsed content
            }
            PesContents::Payload(payload) => {
                // Raw payload without header
                state.append(payload);
            }
        }
    }

    fn continue_packet(&mut self, _ctx: &mut Ctx, data: &[u8]) {
        // Continuation of PES packet
        self.state.lock().unwrap().append(data);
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
        // And an access unit with a hole in it is not one; what follows the
        // hole may not delimit as what came before did (#556).
        state.au.reset();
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
pub struct TsDemux<S: UnitStore = VecStore> {
    /// The underlying demultiplexer.
    demux: demultiplex::Demultiplex<TsDemuxContext>,
    /// The demux context (must be kept alive and passed to push).
    ctx: TsDemuxContext,
    /// Output queue for extracted frames.
    output: OutputQueue,
    /// Statistics.
    stats: SharedStats,
    /// Where access units go: one run per [`take_frames`](Self::take_frames)
    /// call, shared by every frame that call returns (see [`Staging`]).
    store: S,
    /// Rate-limits the "no output slot free, frames held back" warning.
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

impl<S: UnitStore + Default> TsDemux<S> {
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
            store: S::default(),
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
            store: S::default(),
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
    pub fn discontinuity(&mut self) -> Vec<TsFrame<S::Unit>> {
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
    fn close_timeline(&mut self, jump: Option<(u64, u64)>) -> Vec<TsFrame<S::Unit>> {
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

    /// Turn what the collectors staged into units: one run of the store for
    /// the lot, each frame a slice of it.
    ///
    /// With none free the frames **stay staged** and come out of a later
    /// call — nothing is dropped. In a pipeline that cannot happen in steady
    /// state (the engine's budget covers every buffer in flight and each pins
    /// at most one slot); it is what a standalone caller holding on to more
    /// batches than its store has room for sees.
    ///
    /// A store that **refuses** the run (`Err`: asking again cannot help) is
    /// another matter, and here it has nowhere to be reported — the callers
    /// of this form return frames, not a `Result`. The run is dropped, as
    /// [`take_frames_into`](Self::take_frames_into) leaves it, and logged.
    fn take_frames(&mut self) -> Vec<TsFrame<S::Unit>> {
        let mut frames = Vec::new();
        if let Err(e) = self.take_frames_into(&mut frames) {
            tracing::warn!("tsdemux: {e}");
        }
        frames
    }

    /// [`take_frames`](Self::take_frames), onto the end of `out`.
    ///
    /// `Err` is the store's refusal. What was staged is dropped with it:
    /// held, it would be offered again on every call, larger each time.
    fn take_frames_into(&mut self, out: &mut Vec<TsFrame<S::Unit>>) -> Result<()> {
        let mut staging = self.output.lock().unwrap();
        if staging.frames.is_empty() {
            staging.bytes.clear();
            return Ok(());
        }

        let total = staging.bytes.len();
        let mut slot = match self.store.acquire(total) {
            Ok(Some(slot)) => slot,
            Ok(None) => {
                self.held_back += 1;
                if self.held_back == 1 || self.held_back.is_power_of_two() {
                    tracing::warn!(
                        "tsdemux: no output slot free; {} access unit(s) held back \
                         until there is one — the consumer is holding more than the store has",
                        staging.frames.len()
                    );
                }
                return Ok(());
            }
            Err(e) => {
                let lost = staging.frames.len();
                staging.frames.clear();
                staging.bytes.clear();
                return Err(Error::Element(format!(
                    "tsdemux: the store refused a run of {total} bytes ({e}); \
                     {lost} access unit(s) dropped"
                )));
            }
        };
        S::bytes(&mut slot)[..total].copy_from_slice(&staging.bytes);
        let run = self.store.seal(slot, total);
        let store = &mut self.store;

        out.extend(staging.frames.drain(..).map(|f| TsFrame {
            buffer: store.unit(&run, f.start, f.len, f.metadata),
            pid: f.pid,
            stream_type: f.stream_type,
            pts: f.pts,
            dts: f.dts,
        }));
        staging.bytes.clear();
        Ok(())
    }

    /// Whether extracted access units are waiting for an output slot.
    ///
    /// True only after [`push`](Self::push) or [`flush`](Self::flush) found
    /// the store with none free and returned fewer frames than the stream
    /// held. Nothing is lost: they come out of the next call that finds room.
    pub fn has_staged_frames(&self) -> bool {
        !self.output.lock().unwrap().frames.is_empty()
    }

    /// Whether any audio stream gets through this demuxer's filter.
    pub fn takes_audio(&self) -> bool {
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

    /// The store access units are written to — the engine sizes its arena
    /// through this.
    pub fn store_mut(&mut self) -> &mut S {
        &mut self.store
    }

    /// Get current statistics.
    pub fn stats(&self) -> TsDemuxStats {
        self.stats.lock().unwrap().clone()
    }

    /// Push TS data into the demuxer.
    ///
    /// Returns extracted frames. Input data can be any size; the demuxer
    /// handles packet boundary alignment internally.
    pub fn push(&mut self, data: &[u8]) -> Result<Vec<TsFrame<S::Unit>>> {
        let mut frames = Vec::new();
        self.push_into(data, &mut frames)?;
        Ok(frames)
    }

    /// [`push`](Self::push), adding the access units to a list of the
    /// caller's. A caller that keeps the list between calls — the element
    /// does — has it allocated once, where `push` makes one per call.
    pub fn push_into(&mut self, data: &[u8], frames: &mut Vec<TsFrame<S::Unit>>) -> Result<()> {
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
            self.push_aligned(&packet, frames)?;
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
                self.take_frames_into(frames)?;
                return Ok(());
            }
        };
        if start > 0 {
            self.stats.lock().unwrap().sync_errors += 1;
        }

        let aligned = &to_process[start..];
        self.stream_pos += start as u64;

        let complete_bytes = aligned.len() / TS_PACKET_SIZE * TS_PACKET_SIZE;
        // A refusal is reported once the tail is kept: the packet framing is
        // the stream's, not the run's.
        let pushed = self.push_aligned(&aligned[..complete_bytes], frames);

        // What is left is the head of a packet whose tail has not arrived.
        // Kept in the buffer it was kept in last time: no allocation.
        self.partial_packet.clear();
        self.partial_packet
            .extend_from_slice(&aligned[complete_bytes..]);
        self.partial_on_grid = true;
        pushed
    }

    /// Demux `aligned`: whole packets, starting on the packet grid. The
    /// access units they completed are added to `frames`.
    fn push_aligned(&mut self, aligned: &[u8], frames: &mut Vec<TsFrame<S::Unit>>) -> Result<()> {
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
                    self.take_frames_into(frames)?;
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
        self.take_frames_into(frames)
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
    pub fn flush(&mut self) -> Vec<TsFrame<S::Unit>> {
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

    /// Start with the index another demuxer built from the same bytes.
    ///
    /// An application that read the head of a file to learn what is in it has
    /// an index of it, and the demuxer that then plays the file can answer a
    /// seek with it before it has been fed anything. An index of the head alone
    /// has only the rate of the first pictures, which in a stream of variable
    /// rate can place a seek far off; push the end of the file too, after
    /// [`set_stream_position`](Self::set_stream_position). The offsets must be those
    /// of the same source. Not for a demuxer behind a source that seeks in
    /// time, which has no use for a byte offset.
    pub fn with_index(mut self, index: TsByteIndex) -> Self {
        self.index = index;
        // That demuxer stopped somewhere; this one starts at the beginning.
        self.index.expect_any_pcr();
        self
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

impl<S: UnitStore + Default> Default for TsDemux<S> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What opens an access unit, and what does not (#556).
    #[test]
    fn a_unit_opens_on_a_parameter_set_or_a_first_slice() {
        let opens = |data: &[u8]| AuAssembler::starts_unit(data, false);
        assert!(opens(&[0, 0, 1, 0x67, 0x42]), "SPS");
        assert!(
            opens(&[0, 0, 0, 0, 0, 1, 0x06, 0x05]),
            "SEI after a zero run"
        );
        assert!(opens(&[0, 0, 1, 0x6F, 0x42]), "subset SPS");
        assert!(opens(&[0, 0, 0, 1, 0x65, 0x88]), "an IDR's first slice");
        assert!(
            !opens(&[0, 0, 0, 1, 0x41, 0x40]),
            "a picture's second slice"
        );
        assert!(!opens(&[0x41, 0x88, 0, 0, 1]), "mid-NAL");
        assert!(!opens(&[0, 1, 0x67]), "one zero is no start code");
        let hevc = |data: &[u8]| AuAssembler::starts_unit(data, true);
        assert!(hevc(&[0, 0, 1, 0x40, 0x01, 0x0C]), "VPS");
        assert!(hevc(&[0, 0, 1, 0x26, 0x01, 0xAF]), "an IDR's first segment");
        assert!(!hevc(&[0, 0, 1, 0x02, 0x01, 0x2F]), "a later segment");
    }

    /// The demuxer the tests drive: access units on the heap.
    type TsDemux = super::TsDemux<VecStore>;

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

    /// An index carried over from a demuxer that read the head places a seek
    /// before this one is fed (#947), and reading the head again is no jump
    /// of the clock, however far the other had got.
    #[test]
    fn an_index_carried_over_answers_at_once_and_survives_the_head() {
        let mut head = Vec::new();
        for second in 0..60u64 {
            head.extend(pcr_packet(0x100, second * 90_000));
            head.extend((0..99).flat_map(|_| plain_packet(0x100)));
        }
        let mut probe = TsDemux::new();
        probe.push(&head).unwrap();

        let mut demux = TsDemux::new().with_index(probe.index().clone());
        let at100 = Some(10_000 * TS_PACKET_SIZE as u64);
        let target = ClockTime::from_secs(100);
        assert_eq!(demux.estimate_byte_offset(target), at100);

        demux.push(&head[..TS_PACKET_SIZE * 200]).unwrap();
        assert_eq!(demux.discontinuities(), 0);
        assert_eq!(demux.index().len(), 60);
        assert_eq!(demux.estimate_byte_offset(target), at100);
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

    /// Two recordings joined into one file: a seek into the second, whose
    /// clock started lower, tells nothing about where times of the first are.
    #[test]
    fn an_anchor_out_of_order_is_not_taken() {
        let mut demux = TsDemux::new();
        for second in 10..13u64 {
            let mut chunk = pcr_packet(0x100, second * 90_000);
            chunk.extend((0..99).flat_map(|_| plain_packet(0x100)));
            demux.push(&chunk).unwrap();
        }
        let places = [0, 10, 11, 12, 20].map(ClockTime::from_secs);
        let placed = places.map(|at| demux.estimate_byte_offset(at));

        demux.reset_parser();
        demux.set_stream_position(800 * TS_PACKET_SIZE as u64);
        demux.push(&pcr_packet(0x100, 2 * 90_000)).unwrap();
        assert_eq!(demux.index().len(), 3);
        assert_eq!(
            places.map(|at| demux.estimate_byte_offset(at)),
            placed,
            "the first recording's times are where they were"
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

    // ------------------------------------------------------------------
    // What the demuxer does with each of a store's three answers: "here",
    // "none free now" and "never". The second loses nothing — the access
    // units stay staged and come out of a later call. The third is an error
    // the caller sees, and what was staged goes with it: held, it would be
    // offered again on every push, larger each time.
    // ------------------------------------------------------------------

    const TINY_TS: &[u8] = include_bytes!("../../tests/fixtures/tiny_h264_aac.ts");

    type MoodyDemux = super::TsDemux<crate::output::testing::Moody>;

    fn whole_stream() -> usize {
        let mut demux = MoodyDemux::new();
        let mut frames = demux.push(TINY_TS).unwrap();
        frames.extend(demux.flush());
        assert!(frames.len() > 10, "the fixture holds a stream");
        frames.len()
    }

    #[test]
    fn none_free_holds_the_access_units_and_loses_none() {
        let all = whole_stream();
        let (first, rest) = TINY_TS.split_at(TINY_TS.len() / 2 / 188 * 188);

        let mut demux = MoodyDemux::new();
        demux.store_mut().refuse = Some(false);
        assert!(demux.push(first).unwrap().is_empty());
        assert!(demux.has_staged_frames());

        demux.store_mut().refuse = None;
        let mut frames = demux.push(rest).unwrap();
        frames.extend(demux.flush());
        assert_eq!(frames.len(), all);
    }

    #[test]
    fn a_refusal_is_an_error_and_the_demuxer_carries_on_without_the_run() {
        let all = whole_stream();
        let (first, rest) = TINY_TS.split_at(TINY_TS.len() / 2 / 188 * 188);

        let mut demux = MoodyDemux::new();
        demux.store_mut().refuse = Some(true);
        let err = demux.push(first).unwrap_err().to_string();
        assert!(
            err.contains("refused") && err.contains("too large"),
            "{err}"
        );
        // Not offered again: the next acquisition is for the next run only.
        assert!(!demux.has_staged_frames());

        demux.store_mut().refuse = None;
        let mut frames = demux.push(rest).unwrap();
        frames.extend(demux.flush());
        assert!(
            !frames.is_empty() && frames.len() < all,
            "{} of {all}",
            frames.len()
        );
    }
}
