//! Muxer synchronization support.
//!
//! This module provides types and utilities for implementing N-to-1 muxer elements
//! with PTS-based synchronization.
//!
//! # Overview
//!
//! Muxers combine multiple input streams (e.g., video, audio, metadata) into a
//! single multiplexed output. This requires careful synchronization to ensure
//! data from different streams is interleaved correctly based on timestamps.
//!
//! # Key Types
//!
//! - [`MuxerSyncState`]: Manages PTS-based synchronization across input pads
//! - `PadState`: Per-pad state including buffer queue and EOS tracking (internal)
//! - [`SyncMode`]: Synchronization strategy (strict, loose, timed)
//! - [`MuxerSyncConfig`]: Configuration for sync behavior
//! - [`StreamType`]: Classification of stream types
//! - [`PadInfo`]: Information about a muxer input pad
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::element::muxer::{MuxerSyncState, MuxerSyncConfig, PadInfo, StreamType};
//! use parallax::element::PadId;
//!
//! // Create sync state with 40ms output interval (25fps video)
//! let mut sync = MuxerSyncState::new(MuxerSyncConfig {
//!     output_interval_ms: 40,
//!     ..Default::default()
//! });
//!
//! // Add pads
//! let video_pad = sync.add_pad(PadInfo {
//!     name: "video_0".to_string(),
//!     stream_type: StreamType::Video,
//!     required: true,
//! });
//!
//! let audio_pad = sync.add_pad(PadInfo {
//!     name: "audio_0".to_string(),
//!     stream_type: StreamType::Audio,
//!     required: true,
//! });
//!
//! // Push buffers
//! sync.push(video_pad, video_buffer)?;
//! sync.push(audio_pad, audio_buffer)?;
//!
//! // Check if ready to output
//! if sync.ready_to_output() {
//!     let buffers = sync.collect_for_output();
//!     // Mux buffers...
//!     sync.advance();
//! }
//! ```

use crate::buffer::Buffer;
use crate::clock::ClockTime;
use crate::element::PadId;
use crate::error::{Error, Result};
use crate::format::Caps;

use std::collections::{HashMap, VecDeque};
use std::time::Duration;

// ============================================================================
// Stream Types
// ============================================================================

/// Classification of stream types for muxing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamType {
    /// Video stream (H.264, H.265, AV1, etc.).
    Video,
    /// Audio stream (AAC, MP3, etc.).
    Audio,
    /// Subtitle stream (text, bitmap).
    Subtitle,
    /// Data/metadata stream (KLV, SCTE-35, etc.).
    Data,
}

impl StreamType {
    /// Returns the name of this stream type.
    pub fn name(&self) -> &'static str {
        match self {
            StreamType::Video => "video",
            StreamType::Audio => "audio",
            StreamType::Subtitle => "subtitle",
            StreamType::Data => "data",
        }
    }
}

// ============================================================================
// Pad Info
// ============================================================================

/// Information about a muxer input pad.
#[derive(Debug, Clone)]
pub struct PadInfo {
    /// Name of the pad (e.g., "video_0", "audio_0").
    pub name: String,
    /// Type of stream on this pad.
    pub stream_type: StreamType,
    /// Whether this pad must have data before outputting.
    ///
    /// For strict sync mode, output waits for all required pads.
    /// Video pads are typically required; metadata pads are optional.
    pub required: bool,
}

impl PadInfo {
    /// Create a new pad info.
    pub fn new(name: impl Into<String>, stream_type: StreamType) -> Self {
        Self {
            name: name.into(),
            stream_type,
            required: stream_type == StreamType::Video,
        }
    }

    /// Mark this pad as required.
    pub fn required(mut self) -> Self {
        self.required = true;
        self
    }

    /// Mark this pad as optional.
    pub fn optional(mut self) -> Self {
        self.required = false;
        self
    }
}

// ============================================================================
// Sync Configuration
// ============================================================================

/// Synchronization mode for muxer output timing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SyncMode {
    /// Adaptive: strict for non-live, latency-bounded for live.
    ///
    /// This is the recommended mode for most use cases.
    #[default]
    Auto,

    /// Wait for all required streams before outputting.
    ///
    /// Ensures proper A/V sync but may introduce latency.
    Strict,

    /// Output when primary stream (video) is ready.
    ///
    /// Lower latency but may have brief sync issues.
    Loose,

    /// Output at fixed intervals regardless of input timing.
    ///
    /// Best for real-time streaming with known frame rate.
    Timed {
        /// Output interval in milliseconds.
        interval_ms: u64,
    },
}

/// Configuration for muxer synchronization.
#[derive(Debug, Clone)]
pub struct MuxerSyncConfig {
    /// Synchronization mode.
    pub mode: SyncMode,
    /// Output interval in milliseconds (used for Timed mode and Auto initial interval).
    ///
    /// Default: 40ms (25fps).
    pub output_interval_ms: u64,
    /// Maximum wait time for slow streams in live mode.
    ///
    /// If a required stream doesn't have data within this time, output anyway.
    /// Default: 200ms.
    pub latency: Duration,
    /// Timeout for sparse streams (e.g., metadata at 10Hz).
    ///
    /// If an optional stream doesn't send data within this time, don't wait.
    /// Default: 500ms.
    pub sparse_timeout: Duration,
    /// Whether this is a live pipeline.
    ///
    /// Live pipelines use latency-bounded sync; non-live use strict sync.
    /// Default: false.
    pub is_live: bool,
}

impl Default for MuxerSyncConfig {
    fn default() -> Self {
        Self {
            mode: SyncMode::Auto,
            output_interval_ms: 40, // 25fps
            latency: Duration::from_millis(200),
            sparse_timeout: Duration::from_millis(500),
            is_live: false,
        }
    }
}

impl MuxerSyncConfig {
    /// Create a new configuration with default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the sync mode.
    pub fn with_mode(mut self, mode: SyncMode) -> Self {
        self.mode = mode;
        self
    }

    /// Set the output interval in milliseconds.
    pub fn with_interval_ms(mut self, interval_ms: u64) -> Self {
        self.output_interval_ms = interval_ms;
        self
    }

    /// Set the latency bound for live mode.
    pub fn with_latency(mut self, latency: Duration) -> Self {
        self.latency = latency;
        self
    }

    /// Set sparse stream timeout.
    pub fn with_sparse_timeout(mut self, timeout: Duration) -> Self {
        self.sparse_timeout = timeout;
        self
    }

    /// Mark as live pipeline.
    pub fn live(mut self) -> Self {
        self.is_live = true;
        self
    }
}

// ============================================================================
// Timestamped Buffer
// ============================================================================

/// A buffer with its presentation timestamp extracted.
#[derive(Debug)]
struct TimestampedBuffer {
    /// The buffer data.
    buffer: Buffer,
    /// When it is due: the time it states, or its pad's last where it
    /// states none or a decode time behind that ([`MuxerSyncState::push`]).
    pts: ClockTime,
    /// Its pad's timeline when it was pushed: see [`CollectedInput::timeline`].
    timeline: u32,
}

// ============================================================================
// Pad State
// ============================================================================

/// Runtime state for a muxer input pad.
#[derive(Debug)]
struct PadState {
    /// Pad information.
    info: PadInfo,
    /// Buffered data for this pad.
    queue: VecDeque<TimestampedBuffer>,
    /// Where the pad has got to on its timeline: the furthest time it has
    /// stated there, a PTS or a DTS where a buffer states only that (#760).
    /// Zero until it states one.
    last_pts: ClockTime,
    /// Whether the pad has stated a time. Until it has, `last_pts` is the
    /// zero it started at, not a place: no other pad's `DISCONT` is judged
    /// against it, and behind a written break it is measured from the first
    /// time it states (#761).
    stated: bool,
    /// Whether EOS has been received on this pad.
    eos: bool,
    /// Caps for this pad.
    caps: Caps,
    /// How many discontinuities this pad has announced.
    timeline: u32,
    /// Whether anything has been pushed: a `DISCONT` on a pad's first buffer
    /// breaks nothing.
    started: bool,
    /// A `DISCONT` came on a buffer that states no time (neither a PTS nor a
    /// DTS, #760) and is still to be judged: the pad's next stated time is,
    /// as if it carried the flag (#678).
    discont_pending: bool,
    /// The queued time of this pad's first buffer behind a break the merge
    /// has written past — its old tail, or a pad that never flagged the
    /// break — counted once the pad has stated a time (#761).
    behind_since: ClockTime,
    /// Said so, once: a pad left behind is muxed as it arrives.
    warned_behind: bool,
}

impl PadState {
    fn new(info: PadInfo) -> Self {
        Self {
            info,
            queue: VecDeque::new(),
            last_pts: ClockTime::ZERO,
            stated: false,
            eos: false,
            caps: Caps::any(),
            timeline: 0,
            started: false,
            discont_pending: false,
            behind_since: ClockTime::NONE,
            warned_behind: false,
        }
    }

    /// Check if this pad has data available.
    fn has_data(&self) -> bool {
        !self.queue.is_empty()
    }

    /// Check if this pad has data at or past the target PTS.
    fn has_data_for(&self, target_pts: ClockTime) -> bool {
        // Has buffered data with PTS <= target
        let has_ready_data = self
            .queue
            .front()
            .map(|b| b.pts <= target_pts)
            .unwrap_or(false);

        // Has seen data past the target (so we won't get more data for this interval)
        // Only counts if we've actually seen data (last_pts > 0 or has data in queue)
        let has_passed_target =
            self.last_pts > target_pts || (self.last_pts == target_pts && !self.queue.is_empty());

        // Pad is at EOS (no more data coming)
        has_ready_data || has_passed_target || self.eos
    }

    /// The head's place by timeline, then PTS: the least is the oldest.
    fn oldest(&self) -> Option<(u32, ClockTime)> {
        self.queue.front().map(|b| (b.timeline, b.pts))
    }
}

// ============================================================================
// Collected Input
// ============================================================================

/// A collected input from a muxer pad.
#[derive(Debug)]
pub struct CollectedInput {
    /// The pad ID.
    pub pad_id: PadId,
    /// The buffer.
    pub buffer: Buffer,
    /// The stream type.
    pub stream_type: StreamType,
    /// How many discontinuities its pad had announced when it was pushed: a
    /// buffer flagged [`DISCONT`](crate::metadata::BufferFlags::DISCONT)
    /// starts the next one (#379). A muxer that sees this rise over what it
    /// has written has met a break in the stream.
    pub timeline: u32,
}

/// Where a pad's head stands in the merged sequence: the least goes first.
///
/// The pads are merged **without reordering any of them**. A pad delivers
/// its stream in the order the stream must be written: decode order. For
/// audio that is presentation order too. For video with B-frames it is not —
/// a B-frame presents before the P-frame it was decoded after — and this
/// used to sort everything by PTS, which put that B-frame ahead of its own
/// reference in the muxed output.
///
/// So it is a merge, not a sort: at each step the head of whichever pad is
/// earliest is taken ([`MuxerSyncState::pop_next`]), and a pad's own order
/// is never disturbed. **Earliest is by timeline first** (#379): after a
/// discontinuity the timestamps start again from wherever the new timeline
/// does, often lower, and a pad that has crossed must not go ahead of
/// what another pad still holds from before the break.
///
/// Timelines are counted per pad, from its own `DISCONT` flags — but a flag
/// is a break only if the clock moved. A pad flags `DISCONT` for less than
/// that: a jitter buffer after packet loss, an audio encoder re-anchoring,
/// a reconnect. Those continue on the clock the other pads count on, so a
/// flag is judged against them ([`MuxerSyncState::push`]): a pad behind a
/// break the others have crossed joins it; a pad with nothing to be judged
/// against breaks — a pad that has stated no time is nowhere to judge it
/// against (#761); otherwise it breaks only when its timestamp is more than
/// [`TIMELINE_JUMP`] from where the others are. A pad that never announces a
/// break the others made stays on the old count, and once the merge has
/// written past it its buffers are due as soon as they arrive (see
/// [`MuxerSyncState::pop_next`]).
///
/// A buffer that states a DTS and no PTS states a time (#760): no frame is
/// shown before it is decoded. A flag on it is judged at its DTS. A flag on
/// a buffer that states neither is judged at the pad's next stated time —
/// the one it would inherit is the old timeline's — and the pad stays where
/// it is until then (#678).
///
/// A head is placed by its decode time when the buffer
/// states one (and it is not later than the buffer's PTS, which no decode
/// time is; a buffer that states no PTS has none it could be later than),
/// else by its queued PTS: its own, or its predecessor's when it states none
/// (#557). Ties go to video, then to the lower pad — a keyframe and
/// the audio frame that shares its time come out keyframe first,
/// deterministically, where the pads' hash order used to decide.
fn decode_key(
    metadata: &crate::metadata::Metadata,
    pts: ClockTime,
    stream_type: StreamType,
    pad: PadId,
) -> (ClockTime, bool, u32) {
    // `pts` is the queued one, which for a buffer that states no PTS can be
    // its pad's last time (#557, #760). The decode time is checked against
    // the buffer's own PTS (#678): its predecessor's says nothing about when
    // it decodes, and an unstamped frame that decodes at 40 ms went out at
    // its predecessor's 0, ahead of the audio at 20. `NONE` is `u64::MAX`,
    // so a stated decode time is always earlier than an unstated PTS.
    let dts = metadata.dts;
    // A decode time of zero is one (#357): only `NONE` is "not stated".
    let decode = if dts.is_some() && dts < metadata.pts {
        dts
    } else {
        pts
    };
    (decode, stream_type != StreamType::Video, pad.0)
}

/// The time a buffer states: its PTS, else its DTS — no frame is shown
/// before it is decoded, so a decode time is a time its pad has reached
/// (#760) — else `NONE`.
pub(crate) fn stated_time(metadata: &crate::metadata::Metadata) -> ClockTime {
    if metadata.pts.is_some() {
        metadata.pts
    } else {
        metadata.dts
    }
}

// ============================================================================
// Muxer Sync State
// ============================================================================

/// How far a `DISCONT`-flagged buffer's timestamp must be from where the
/// other pads are for the flag to be a break in the timeline rather than a
/// gap on one pad (#379) — the jump `TsDemux` takes for a new PCR timeline.
pub const TIMELINE_JUMP: ClockTime = ClockTime::from_secs(2);

/// Synchronization state for a muxer element.
///
/// This manages PTS-based synchronization across multiple input pads,
/// ensuring proper interleaving of streams in the output.
#[derive(Debug)]
pub struct MuxerSyncState {
    /// Configuration.
    config: MuxerSyncConfig,
    /// Per-pad state.
    pads: HashMap<PadId, PadState>,
    /// Next pad ID to assign.
    next_pad_id: u32,
    /// Target PTS for next output.
    target_pts: ClockTime,
    /// Output interval as ClockTime.
    interval: ClockTime,
    /// Whether we've seen any data yet.
    started: bool,
    /// The furthest timeline taken off the queues. Anything queued from an
    /// earlier one is from before a break that has been written: it is due
    /// whatever its timestamp says (#379).
    crossed: u32,
}

impl MuxerSyncState {
    /// Create a new sync state with the given configuration.
    pub fn new(config: MuxerSyncConfig) -> Self {
        let interval = ClockTime::from_millis(config.output_interval_ms);
        Self {
            config,
            pads: HashMap::new(),
            next_pad_id: 0,
            target_pts: ClockTime::ZERO,
            interval,
            started: false,
            crossed: 0,
        }
    }

    /// Add a new input pad.
    ///
    /// Returns the pad ID assigned to this pad.
    pub fn add_pad(&mut self, info: PadInfo) -> PadId {
        let pad_id = PadId::new(self.next_pad_id);
        self.next_pad_id += 1;
        self.pads.insert(pad_id, PadState::new(info));
        pad_id
    }

    /// Remove a pad.
    pub fn remove_pad(&mut self, pad_id: PadId) -> bool {
        self.pads.remove(&pad_id).is_some()
    }

    /// Get pad info.
    pub fn pad_info(&self, pad_id: PadId) -> Option<&PadInfo> {
        self.pads.get(&pad_id).map(|s| &s.info)
    }

    /// Get all pad infos.
    pub fn pad_infos(&self) -> Vec<PadInfo> {
        self.pads.values().map(|s| s.info.clone()).collect()
    }

    /// Set caps for a pad.
    pub fn set_pad_caps(&mut self, pad_id: PadId, caps: Caps) {
        if let Some(state) = self.pads.get_mut(&pad_id) {
            state.caps = caps;
        }
    }

    /// Get caps for a pad.
    pub fn pad_caps(&self, pad_id: PadId) -> Option<&Caps> {
        self.pads.get(&pad_id).map(|s| &s.caps)
    }

    /// Push a buffer to a pad.
    ///
    /// A buffer flagged `DISCONT` moves its pad to a new timeline only when
    /// the flag is a break: when the other pads crossed it already, when
    /// there is no started pad that has stated a time to judge it against
    /// (#761), or when its timestamp is more than [`TIMELINE_JUMP`] from
    /// where they are. Short of that it is a gap on this pad — the other
    /// pads count on the same clock.
    ///
    /// A buffer that states a DTS and no PTS is judged at its DTS, and due
    /// at it, or at its pad's last time where that is later (#760): no frame
    /// is shown before it is decoded. A flagged buffer that states neither
    /// has no time to be judged at: the pad's next stated time is, as if it
    /// carried the flag, and until then the pad stays on the timeline it is
    /// on (#678).
    pub fn push(&mut self, pad_id: PadId, buffer: Buffer) -> Result<()> {
        let state = self
            .pads
            .get(&pad_id)
            .ok_or_else(|| Error::Element(format!("Unknown pad ID: {:?}", pad_id)))?;

        if state.eos {
            return Err(Error::Element(format!("Pad {:?} already at EOS", pad_id)));
        }

        // The time the buffer states: its PTS, else its DTS (#760). Read
        // as stating none, a buffer with only a DTS was placed by that DTS
        // (#678) but due and judged at its predecessor's time: due in an
        // interval ahead of what decodes before it, and on the old timeline
        // across a break its DTS was already on the far side of.
        let metadata = buffer.metadata();
        let own = stated_time(metadata);
        let stated = own.is_some();
        let presents = metadata.pts.is_some();
        // A flag is judged at a time the pad states (#678). The one an
        // unstamped buffer inherits is its predecessor's, on the old
        // timeline: judged there, a backward jump read as "not moved", or a
        // pad joining the others' break carried its old high-water mark
        // onto the new timeline, where after a backward jump it was neither
        // due nor late and held the pad. So the flag waits for the pad's
        // next stated time.
        let flagged = (metadata.is_discont() || state.discont_pending) && state.started;
        let moved = (flagged && stated)
            .then(|| self.timeline_after(pad_id, state.timeline, own))
            .flatten();
        let crossed = self.crossed;
        let state = self.pads.get_mut(&pad_id).expect("looked up above");
        state.discont_pending = flagged && !stated;
        // When the buffer is due. A PTS is its own time, and so is the DTS
        // a buffer that states only that opens a timeline at. Otherwise a
        // DTS is no earlier than where the pad has got: a frame decoded
        // after a P-frame that is shown later is due with that P-frame, and
        // the pad's queued times keep its order. A buffer that states no
        // time is due with its predecessor (#557): `NONE` is `u64::MAX`,
        // and taken as a time it became the pad's furthest point, which
        // nothing passes again, or the first target, which no interval ever
        // reached. `TsDemux` leaves the second access unit of a PES
        // unstamped.
        let pts = if presents || moved.is_some() {
            own
        } else if stated {
            own.max(state.last_pts)
        } else {
            state.last_pts
        };
        // A discontinuity starts this pad's next timeline, on which the
        // furthest it has reached is where it is now — the old high-water
        // mark would read as "past the target" for the whole span of a
        // backward jump, and nothing would wait for this pad.
        if let Some(timeline) = moved {
            state.timeline = timeline;
            state.last_pts = pts;
        } else if pts > state.last_pts {
            state.last_pts = pts;
        }
        state.stated |= stated;
        // Behind a break already written, a pad's buffers are due as they
        // arrive. For its old tail that is right; for a pad that never
        // flags the break it is the rest of the stream out of time order —
        // say so once, when it has gone on for longer than a tail does,
        // counted from the first time it states: before that its last time
        // is the zero it started at, not a place (#761).
        if state.timeline < crossed && state.stated {
            if state.behind_since.is_none() {
                state.behind_since = pts;
            } else if !state.warned_behind && pts.saturating_sub(state.behind_since) > TIMELINE_JUMP
            {
                state.warned_behind = true;
                tracing::warn!(
                    "muxer: pad '{}' is still on the timeline before a break the other pads \
                     crossed, {} on — it never flagged DISCONT, and is muxed as it arrives",
                    state.info.name,
                    pts.saturating_sub(state.behind_since)
                );
            }
        } else {
            state.behind_since = ClockTime::NONE;
        }
        state.started = true;
        let ts_buf = TimestampedBuffer {
            buffer,
            pts,
            timeline: state.timeline,
        };

        // The first target is the first buffer's queued time: its own, or
        // for one that states none its pad's last, zero before anything
        // was stated (so a leading unstamped buffer goes first), never
        // `NONE`, which no interval reached (#557). Waiting for a stated
        // time instead held a mux whose inputs state none until the end
        // (review 1036); the driver jumps a target nothing is due at to the
        // oldest buffer queued.
        if !self.started {
            self.target_pts = ts_buf.pts;
            self.started = true;
        }

        state.queue.push_back(ts_buf);
        Ok(())
    }

    /// The timeline a `DISCONT` at `pts` moves `pad` (now on `own`) to, if
    /// it is a break at all. `pts` is one the pad stated: an unstamped flag
    /// waits for one ([`push`](Self::push)).
    ///
    /// The other pads count on the same clock: a flag that leaves the pad
    /// near where they are is a gap on this pad — lost packets, an encoder
    /// re-anchoring, a reconnect — and breaking the stream for it would
    /// write a discontinuity where there is none and order the pads by
    /// arrival until the end, the flagged one always last.
    fn timeline_after(&self, pad: PadId, own: u32, pts: ClockTime) -> Option<u32> {
        debug_assert!(pts.is_some(), "a flag is judged at a stated time");
        let others = || {
            self.pads
                .iter()
                .filter(move |(id, state)| **id != pad && state.started && !state.eos)
                .map(|(_, state)| state)
        };
        // Others have crossed a break this pad had not: this is its side of
        // it.
        if let Some(ahead) = others().map(|s| s.timeline).filter(|&t| t > own).max() {
            return Some(ahead);
        }
        // Where the others are on this pad's timeline. A pad that has stated
        // no time is nowhere: its last time is the zero it started at, and
        // judged against that, a pad restarting near zero was read as a gap
        // (#761). With none to judge against, a flag is taken at its word.
        let Some(position) = others()
            .filter(|s| s.timeline == own && s.stated)
            .map(|s| s.last_pts)
            .max()
        else {
            return Some(own + 1);
        };
        let gap = ClockTime::from_nanos(pts.nanos().abs_diff(position.nanos()));
        if gap > TIMELINE_JUMP {
            Some(own + 1)
        } else {
            tracing::debug!(
                "muxer: pad {pad:?} flagged DISCONT at {pts}, {gap} from the other pads — \
                 a gap on one pad, not a new timeline"
            );
            None
        }
    }

    /// Signal EOS on a pad.
    pub fn set_eos(&mut self, pad_id: PadId) {
        if let Some(state) = self.pads.get_mut(&pad_id) {
            state.eos = true;
        }
    }

    /// Check if a pad is at EOS.
    pub fn is_eos(&self, pad_id: PadId) -> bool {
        self.pads.get(&pad_id).map(|s| s.eos).unwrap_or(true)
    }

    /// Check if all pads are at EOS.
    pub fn all_eos(&self) -> bool {
        self.pads.values().all(|s| s.eos)
    }

    /// Check if there is any buffered data.
    pub fn has_buffered_data(&self) -> bool {
        self.pads.values().any(|s| s.has_data())
    }

    /// Get the current target PTS.
    pub fn target_pts(&self) -> ClockTime {
        self.target_pts
    }

    /// Check if the muxer is ready to produce output.
    ///
    /// The behavior depends on the sync mode:
    /// - **Strict**: All required pads must have data up to target PTS
    /// - **Loose**: Any video pad has data
    /// - **Timed**: Based on elapsed time since last output
    /// - **Auto**: Strict for non-live, latency-bounded for live
    pub fn ready_to_output(&self) -> bool {
        if !self.started {
            return false;
        }

        match self.effective_mode() {
            SyncMode::Strict | SyncMode::Auto => self.strict_ready(),
            SyncMode::Loose => self.loose_ready(),
            SyncMode::Timed { .. } => self.timed_ready(),
        }
    }

    /// Get the effective sync mode (resolves Auto).
    fn effective_mode(&self) -> SyncMode {
        match self.config.mode {
            SyncMode::Auto => {
                if self.config.is_live {
                    SyncMode::Loose
                } else {
                    SyncMode::Strict
                }
            }
            other => other,
        }
    }

    /// Check if ready in strict mode.
    fn strict_ready(&self) -> bool {
        for state in self.pads.values() {
            if state.info.required && !state.eos {
                // Required pad must have data at or past target PTS
                if !state.has_data_for(self.target_pts) {
                    return false;
                }
            }
        }
        true
    }

    /// Check if ready in loose mode.
    fn loose_ready(&self) -> bool {
        // Ready when any video pad has data
        self.pads
            .values()
            .any(|state| state.info.stream_type == StreamType::Video && state.has_data())
    }

    /// Check if ready in timed mode.
    fn timed_ready(&self) -> bool {
        // In timed mode, check if we have any data to output
        // The actual timing is managed externally by a timer
        self.has_buffered_data()
    }

    /// Collect all buffers up to the target PTS for output, interleaved.
    ///
    /// The pads are **merged, never sorted**: a pad's buffers come back in
    /// the order they were pushed, which is the order its stream must be
    /// written in (decode order — for video with B-frames that is not
    /// presentation order). Across pads the earliest goes first, by decode
    /// time where a buffer states one and by PTS otherwise; video wins a tie.
    pub fn collect_for_output(&mut self) -> Vec<CollectedInput> {
        let target = self.target_pts;
        std::iter::from_fn(|| self.pop_next(Some(target))).collect()
    }

    /// The next input to write: the head of whichever pad is earliest, taken
    /// off its queue. With a `limit`, only heads at or before it count — an
    /// interval's worth, one at a time — and those of an older timeline than
    /// one of them, or than one already written; with none, everything, in
    /// order.
    ///
    /// This is [`collect_for_output`](Self::collect_for_output) without the
    /// list: a muxer that takes inputs from here as it writes them asks the
    /// heap for nothing per interval, where collecting them built a vector
    /// per pad and another to merge them into (#381).
    pub fn pop_next(&mut self, limit: Option<ClockTime>) -> Option<CollectedInput> {
        let due = |head: &TimestampedBuffer| limit.is_none_or(|limit| head.pts <= limit);
        // The newest timeline written, or about to be: a head on it is due.
        let newest = self
            .pads
            .values()
            .filter_map(|state| state.queue.front())
            .filter(|head| due(head))
            .map(|head| head.timeline)
            .fold(self.crossed, u32::max);
        let (&pad_id, _) = self
            .pads
            .iter()
            .filter_map(|(pad, state)| {
                let head = state.queue.front()?;
                // A head from before that break is late, not early: its
                // timestamps are the old timeline's, and after a backward
                // jump they would read as seconds ahead of a target that
                // now counts the new one — with the pad's newer buffers
                // stuck behind it. It goes before the break is written, not
                // after it (#818).
                let late = head.timeline < newest;
                (late || due(head)).then(|| {
                    let key = decode_key(
                        head.buffer.metadata(),
                        head.pts,
                        state.info.stream_type,
                        *pad,
                    );
                    (pad, (head.timeline, key))
                })
            })
            .min_by_key(|(_, key)| *key)?;
        let state = self.pads.get_mut(&pad_id)?;
        let stream_type = state.info.stream_type;
        let TimestampedBuffer {
            buffer, timeline, ..
        } = state.queue.pop_front()?;
        self.crossed = self.crossed.max(timeline);
        Some(CollectedInput {
            pad_id,
            buffer,
            stream_type,
            timeline,
        })
    }

    /// Advance the target PTS by one interval.
    pub fn advance(&mut self) {
        self.target_pts += self.interval;
    }

    /// The PTS of the earliest head queued on any pad, if anything is
    /// queued: earliest by timeline, then by PTS, as
    /// [`pop_next`](Self::pop_next) takes them.
    pub fn oldest_pts(&self) -> Option<ClockTime> {
        self.pads
            .values()
            .filter_map(|s| s.oldest())
            .min()
            .map(|(_, pts)| pts)
    }

    /// Advance the target PTS to a specific time.
    pub fn advance_to(&mut self, pts: ClockTime) {
        self.target_pts = pts;
    }

    /// Flush all remaining data.
    ///
    /// Returns all buffered data regardless of target PTS, interleaved the
    /// way [`collect_for_output`](Self::collect_for_output) does.
    pub fn flush(&mut self) -> Vec<CollectedInput> {
        std::iter::from_fn(|| self.pop_next(None)).collect()
    }

    /// Reset the sync state.
    pub fn reset(&mut self) {
        for state in self.pads.values_mut() {
            state.queue.clear();
            state.last_pts = ClockTime::ZERO;
            state.stated = false;
            state.eos = false;
            state.timeline = 0;
            state.started = false;
            state.discont_pending = false;
            state.behind_since = ClockTime::NONE;
            state.warned_behind = false;
        }
        self.target_pts = ClockTime::ZERO;
        self.started = false;
        self.crossed = 0;
    }

    /// Get statistics about the sync state.
    pub fn stats(&self) -> MuxerSyncStats {
        let mut total_queued = 0;
        let mut pads_with_data = 0;
        let mut pads_at_eos = 0;

        for state in self.pads.values() {
            total_queued += state.queue.len();
            if state.has_data() {
                pads_with_data += 1;
            }
            if state.eos {
                pads_at_eos += 1;
            }
        }

        MuxerSyncStats {
            total_pads: self.pads.len(),
            pads_with_data,
            pads_at_eos,
            total_queued_buffers: total_queued,
            target_pts: self.target_pts,
        }
    }
}

/// Statistics about the muxer sync state.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct MuxerSyncStats {
    /// Total number of pads.
    pub total_pads: usize,
    /// Number of pads with queued data.
    pub pads_with_data: usize,
    /// Number of pads at EOS.
    pub pads_at_eos: usize,
    /// Total number of queued buffers across all pads.
    pub total_queued_buffers: usize,
    /// Current target PTS.
    pub target_pts: ClockTime,
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::MemoryHandle;
    use crate::memory::SharedArena;
    use crate::metadata::Metadata;
    use std::sync::OnceLock;

    // Use a shared arena for tests to avoid creating many arenas
    fn test_arena() -> &'static SharedArena {
        static ARENA: OnceLock<SharedArena> = OnceLock::new();
        ARENA.get_or_init(|| SharedArena::new(64, 64).unwrap())
    }

    fn make_buffer(pts_ms: u64, seq: u64) -> Buffer {
        let arena = test_arena();
        arena.reclaim();
        let slot = arena.acquire().unwrap();
        let handle = MemoryHandle::new(slot);
        let mut metadata = Metadata::from_sequence(seq);
        metadata.pts = ClockTime::from_millis(pts_ms);
        Buffer::new(handle, metadata)
    }

    #[test]
    fn test_stream_type_name() {
        assert_eq!(StreamType::Video.name(), "video");
        assert_eq!(StreamType::Audio.name(), "audio");
        assert_eq!(StreamType::Subtitle.name(), "subtitle");
        assert_eq!(StreamType::Data.name(), "data");
    }

    #[test]
    fn test_pad_info_builder() {
        let info = PadInfo::new("video_0", StreamType::Video);
        assert_eq!(info.name, "video_0");
        assert!(info.required); // Video is required by default

        let info = PadInfo::new("data_0", StreamType::Data).required();
        assert!(info.required);

        let info = PadInfo::new("audio_0", StreamType::Audio).optional();
        assert!(!info.required);
    }

    #[test]
    fn test_sync_config_builder() {
        let config = MuxerSyncConfig::new()
            .with_mode(SyncMode::Strict)
            .with_interval_ms(33)
            .with_latency(Duration::from_millis(100))
            .live();

        assert_eq!(config.mode, SyncMode::Strict);
        assert_eq!(config.output_interval_ms, 33);
        assert_eq!(config.latency, Duration::from_millis(100));
        assert!(config.is_live);
    }

    #[test]
    fn test_muxer_sync_add_pads() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::default());

        let video_pad = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let audio_pad = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));

        assert_eq!(video_pad.0, 0);
        assert_eq!(audio_pad.0, 1);

        assert_eq!(sync.pad_infos().len(), 2);
    }

    #[test]
    fn test_muxer_sync_push_buffer() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::default());
        let video_pad = sync.add_pad(PadInfo::new("video_0", StreamType::Video));

        let buffer = make_buffer(0, 0);
        sync.push(video_pad, buffer).unwrap();

        assert!(sync.has_buffered_data());
    }

    #[test]
    fn test_muxer_sync_push_unknown_pad() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::default());
        let buffer = make_buffer(0, 0);

        let result = sync.push(PadId::new(999), buffer);
        assert!(result.is_err());
    }

    #[test]
    fn test_muxer_sync_eos() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::default());
        let video_pad = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let audio_pad = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));

        assert!(!sync.is_eos(video_pad));
        assert!(!sync.all_eos());

        sync.set_eos(video_pad);
        assert!(sync.is_eos(video_pad));
        assert!(!sync.all_eos());

        sync.set_eos(audio_pad);
        assert!(sync.all_eos());
    }

    #[test]
    fn test_muxer_sync_strict_ready() {
        let mut sync = MuxerSyncState::new(
            MuxerSyncConfig::new()
                .with_mode(SyncMode::Strict)
                .with_interval_ms(40),
        );

        let video_pad = sync.add_pad(PadInfo::new("video_0", StreamType::Video).required());
        let audio_pad = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio).required());

        // Not ready initially (no data)
        assert!(!sync.ready_to_output());

        // Push video buffer
        sync.push(video_pad, make_buffer(0, 0)).unwrap();

        // Still not ready (missing audio)
        assert!(!sync.ready_to_output());

        // Push audio buffer
        sync.push(audio_pad, make_buffer(0, 1)).unwrap();

        // Now ready
        assert!(sync.ready_to_output());
    }

    #[test]
    fn test_muxer_sync_loose_ready() {
        let mut sync = MuxerSyncState::new(
            MuxerSyncConfig::new()
                .with_mode(SyncMode::Loose)
                .with_interval_ms(40),
        );

        let video_pad = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let _audio_pad = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));

        // Not ready initially
        assert!(!sync.ready_to_output());

        // Push video buffer only
        sync.push(video_pad, make_buffer(0, 0)).unwrap();

        // Ready (loose mode only needs video)
        assert!(sync.ready_to_output());
    }

    fn make_unstamped(seq: u64) -> Buffer {
        let mut buffer = make_buffer(0, seq);
        buffer.metadata_mut().pts = ClockTime::NONE;
        buffer
    }

    /// A buffer that states no time is due with its predecessor (#557). As a
    /// time, `NONE` was the pad's furthest point for good, so the pad always
    /// read as past the target, and a stream that began unstamped made it
    /// the first target, which no interval reached.
    #[test]
    fn an_unstamped_buffer_is_due_with_its_predecessor() {
        let config = || {
            MuxerSyncConfig::new()
                .with_mode(SyncMode::Strict)
                .with_interval_ms(40)
        };
        let mut sync = MuxerSyncState::new(config());
        let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let audio = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));

        sync.push(video, make_buffer(0, 0)).unwrap();
        sync.push(video, make_unstamped(1)).unwrap();
        // The video pad has reached 0, not the end of time: at the first
        // target nothing is due until audio has been heard from.
        sync.push(audio, make_buffer(0, 2)).unwrap();
        assert_eq!(sync.collect_for_output().len(), 3);
        sync.advance();
        assert!(
            !sync.ready_to_output(),
            "video has stated nothing past 0, so the 40 ms interval waits for it"
        );
        sync.push(video, make_buffer(40, 3)).unwrap();
        sync.push(audio, make_buffer(40, 4)).unwrap();
        assert!(sync.ready_to_output());

        // A stream that begins unstamped starts at zero, its leading
        // buffer first; nothing else is due until the target reaches the
        // first stamped one.
        let mut sync = MuxerSyncState::new(config());
        let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        sync.push(video, make_unstamped(0)).unwrap();
        sync.push(video, make_buffer(1_000, 1)).unwrap();
        assert_eq!(sync.target_pts(), ClockTime::ZERO);
        assert_eq!(sync.collect_for_output().len(), 1);
        sync.advance_to(sync.oldest_pts().unwrap());
        assert_eq!(sync.collect_for_output().len(), 1);

        // Inputs that never state a time start too, everything due at zero
        // (review 1036): waiting for a stated time held them to the end.
        let mut sync = MuxerSyncState::new(config());
        let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let audio = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));
        sync.push(video, make_unstamped(0)).unwrap();
        sync.push(audio, make_unstamped(1)).unwrap();
        sync.push(video, make_unstamped(2)).unwrap();
        assert!(sync.ready_to_output());
        assert_eq!(sync.collect_for_output().len(), 3);
    }

    #[test]
    fn test_muxer_sync_collect_output() {
        let mut sync = MuxerSyncState::new(
            MuxerSyncConfig::new()
                .with_mode(SyncMode::Strict)
                .with_interval_ms(40),
        );

        let video_pad = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let audio_pad = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio).optional());

        // Push buffers
        sync.push(video_pad, make_buffer(0, 0)).unwrap();
        sync.push(video_pad, make_buffer(40, 1)).unwrap();
        sync.push(audio_pad, make_buffer(20, 2)).unwrap();

        // Collect for first interval (target_pts = 0, so collect pts <= 0)
        // After first push, target_pts is set to 0
        let collected = sync.collect_for_output();
        assert_eq!(collected.len(), 1); // Only buffer at pts=0

        // Advance to next interval
        sync.advance();
        assert_eq!(sync.target_pts(), ClockTime::from_millis(40));

        // Collect again
        let collected = sync.collect_for_output();
        assert_eq!(collected.len(), 2); // Buffer at pts=20 and pts=40
    }

    #[test]
    fn test_muxer_sync_flush() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::default());
        let video_pad = sync.add_pad(PadInfo::new("video_0", StreamType::Video));

        sync.push(video_pad, make_buffer(0, 0)).unwrap();
        sync.push(video_pad, make_buffer(100, 1)).unwrap();
        sync.push(video_pad, make_buffer(200, 2)).unwrap();

        let flushed = sync.flush();
        assert_eq!(flushed.len(), 3);
        assert!(!sync.has_buffered_data());
    }

    #[test]
    fn test_muxer_sync_reset() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::default());
        let video_pad = sync.add_pad(PadInfo::new("video_0", StreamType::Video));

        sync.push(video_pad, make_buffer(100, 0)).unwrap();
        sync.advance();

        assert!(sync.has_buffered_data());
        assert!(sync.target_pts() > ClockTime::ZERO);

        sync.reset();

        assert!(!sync.has_buffered_data());
        assert_eq!(sync.target_pts(), ClockTime::ZERO);
    }

    #[test]
    fn test_muxer_sync_stats() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::default());
        let video_pad = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let audio_pad = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));

        sync.push(video_pad, make_buffer(0, 0)).unwrap();
        sync.push(video_pad, make_buffer(40, 1)).unwrap();
        sync.set_eos(audio_pad);

        let stats = sync.stats();
        assert_eq!(stats.total_pads, 2);
        assert_eq!(stats.pads_with_data, 1);
        assert_eq!(stats.pads_at_eos, 1);
        assert_eq!(stats.total_queued_buffers, 2);
    }

    #[test]
    fn test_muxer_sync_eos_satisfies_required() {
        let mut sync = MuxerSyncState::new(
            MuxerSyncConfig::new()
                .with_mode(SyncMode::Strict)
                .with_interval_ms(40),
        );

        let video_pad = sync.add_pad(PadInfo::new("video_0", StreamType::Video).required());
        let audio_pad = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio).required());

        // Push video only
        sync.push(video_pad, make_buffer(0, 0)).unwrap();

        // Not ready (audio required but no data)
        assert!(!sync.ready_to_output());

        // Mark audio as EOS
        sync.set_eos(audio_pad);

        // Now ready (EOS satisfies required)
        assert!(sync.ready_to_output());
    }

    #[test]
    fn test_muxer_sync_auto_mode() {
        // Non-live auto mode should behave like strict
        let sync = MuxerSyncState::new(MuxerSyncConfig::new().with_mode(SyncMode::Auto));
        assert_eq!(sync.effective_mode(), SyncMode::Strict);

        // Live auto mode should behave like loose
        let sync = MuxerSyncState::new(MuxerSyncConfig::new().with_mode(SyncMode::Auto).live());
        assert_eq!(sync.effective_mode(), SyncMode::Loose);
    }

    fn discont(mut buffer: Buffer) -> Buffer {
        let metadata = buffer.metadata_mut();
        *metadata = std::mem::take(metadata).discont();
        buffer
    }

    /// After a break the timestamps start again lower. A pad that has
    /// crossed must not go ahead of what another still holds from before it:
    /// the merge orders by timeline first (#379).
    #[test]
    fn a_timeline_break_is_merged_after_what_came_before_it() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::new());
        let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let audio = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));

        // A pad's first buffer breaks nothing, flagged or not.
        sync.push(video, discont(make_buffer(10_000, 0))).unwrap();
        sync.push(video, make_buffer(10_040, 1)).unwrap();
        sync.push(video, discont(make_buffer(0, 2))).unwrap();
        sync.push(video, make_buffer(40, 3)).unwrap();
        sync.push(audio, make_buffer(10_020, 0)).unwrap();
        sync.push(audio, make_buffer(10_060, 1)).unwrap();
        sync.push(audio, discont(make_buffer(20, 2))).unwrap();

        let order: Vec<(StreamType, u64, u32)> = sync
            .flush()
            .iter()
            .map(|input| {
                (
                    input.stream_type,
                    input.buffer.metadata().pts.millis(),
                    input.timeline,
                )
            })
            .collect();
        assert_eq!(
            order,
            [
                (StreamType::Video, 10_000, 0),
                (StreamType::Audio, 10_020, 0),
                (StreamType::Video, 10_040, 0),
                (StreamType::Audio, 10_060, 0),
                (StreamType::Video, 0, 1),
                (StreamType::Audio, 20, 1),
                (StreamType::Video, 40, 1),
            ]
        );
    }

    /// Once the break has been written, what a pad still sends from before
    /// it is late, not early: its timestamps are the old timeline's, and
    /// after a backward jump they read as far ahead of the target. It is due
    /// at once — held, it would stop its pad for the whole span of the jump.
    #[test]
    fn what_comes_from_before_a_written_break_is_due_at_once() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::new());
        let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let audio = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));
        sync.push(video, make_buffer(10_000, 0)).unwrap();
        sync.push(video, discont(make_buffer(0, 1))).unwrap();
        sync.push(audio, make_buffer(10_000, 0)).unwrap();

        // The target is still the old timeline's.
        let limit = Some(ClockTime::from_millis(10_000));
        let taken: Vec<_> = std::iter::from_fn(|| sync.pop_next(limit))
            .map(|input| (input.stream_type, input.timeline))
            .collect();
        assert_eq!(
            taken,
            [
                (StreamType::Video, 0),
                (StreamType::Audio, 0),
                (StreamType::Video, 1),
            ]
        );

        // The audio's last frame from before the break, which its pad never
        // flagged: past the target, and due all the same.
        sync.push(audio, make_buffer(10_021, 1)).unwrap();
        let straggler = sync.pop_next(limit).expect("due, whatever its PTS");
        assert_eq!(straggler.timeline, 0);
        // What is on the new timeline still waits for its time.
        sync.push(video, make_buffer(10_021, 2)).unwrap();
        assert!(sync.pop_next(limit).is_none());
    }

    /// One pad has crossed a backward jump, and its new timeline's head is
    /// due, a small time now; another pad's last frame from before the jump
    /// is past the target. The old frame goes first all the same (#818): it
    /// was not due until the break had been written, and came after it.
    #[test]
    fn a_new_timeline_waits_for_an_old_tail_past_the_target() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::new());
        let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let audio = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));
        sync.push(video, make_buffer(10_000, 0)).unwrap();
        sync.push(audio, make_buffer(10_000, 0)).unwrap();
        sync.push(audio, make_buffer(10_020, 1)).unwrap();
        sync.push(audio, make_buffer(10_060, 2)).unwrap();
        sync.push(video, discont(make_buffer(0, 1))).unwrap();

        assert_eq!(
            take_due(&mut sync, 10_040),
            [
                (StreamType::Video, Some(10_000), 0),
                (StreamType::Audio, Some(10_000), 0),
                (StreamType::Audio, Some(10_020), 0),
                (StreamType::Audio, Some(10_060), 0),
                (StreamType::Video, Some(0), 1),
            ]
        );
    }

    /// A pad behind a written break is muxed as it arrives. For an old tail
    /// that is right and says nothing; a pad still there more than
    /// [`TIMELINE_JUMP`] of its own stream later never flagged the break,
    /// and is named once.
    #[test]
    fn a_pad_left_behind_a_break_is_named_once() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::new());
        let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let audio = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));
        sync.push(video, make_buffer(10_000, 0)).unwrap();
        sync.push(audio, make_buffer(10_000, 0)).unwrap();
        // The video jumps far, so the flag is a break; the audio never says.
        sync.push(video, discont(make_buffer(60_000, 1))).unwrap();
        while sync.pop_next(None).is_some() {}
        assert_eq!(sync.crossed, 1);

        let behind = |sync: &MuxerSyncState| sync.pads[&audio].warned_behind;
        for (n, at) in [10_021, 10_500, 11_000].into_iter().enumerate() {
            sync.push(audio, make_buffer(at, 1 + n as u64)).unwrap();
        }
        assert!(!behind(&sync), "a second of tail is a tail");
        sync.push(audio, make_buffer(12_100, 4)).unwrap();
        assert!(behind(&sync), "two seconds on, it is a pad left behind");
    }

    /// A `DISCONT` on one pad that leaves it where the others are is a gap
    /// on that pad — packet loss, an encoder re-anchoring — not a new
    /// timeline: the merge stays in time order and nothing reads as a break
    /// (#402's review). One that jumps away from them is still a break.
    #[test]
    fn a_one_sided_discont_on_the_same_clock_breaks_nothing() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::new());
        let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let audio = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));
        sync.push(video, make_buffer(1_000, 0)).unwrap();
        sync.push(audio, make_buffer(1_000, 0)).unwrap();
        // The audio lost half a second of packets; the video did not.
        sync.push(video, make_buffer(1_040, 1)).unwrap();
        sync.push(video, make_buffer(1_080, 2)).unwrap();
        sync.push(audio, discont(make_buffer(1_500, 1))).unwrap();
        sync.push(video, make_buffer(1_520, 3)).unwrap();
        sync.push(audio, make_buffer(1_521, 2)).unwrap();

        let order: Vec<(u64, u32)> = sync
            .flush()
            .iter()
            .map(|i| (i.buffer.metadata().pts.millis(), i.timeline))
            .collect();
        assert_eq!(
            order,
            [
                (1_000, 0),
                (1_000, 0),
                (1_040, 0),
                (1_080, 0),
                (1_500, 0),
                (1_520, 0),
                (1_521, 0),
            ],
            "in time order, all on one timeline"
        );

        // A flag that leaves the clock is a break, flagged on one pad or not.
        sync.push(video, make_buffer(1_560, 4)).unwrap();
        sync.push(audio, discont(make_buffer(60_000, 3))).unwrap();
        let audio_after = sync.flush();
        assert_eq!(audio_after.last().unwrap().timeline, 1);
    }

    /// A decode time of zero is a decode time (#357). The first frame of a
    /// reordered stream decodes at zero and presents later; while "zero"
    /// also meant "not stated" it was placed by its PTS, behind the audio
    /// that plays before it is shown.
    #[test]
    fn a_frame_that_decodes_at_zero_goes_first() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::new());
        let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let audio = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));

        let mut first = make_buffer(80, 0);
        first.metadata_mut().dts = ClockTime::ZERO;
        sync.push(video, first).unwrap();
        // Says nothing about decode order: placed by when it presents.
        let unstated = make_buffer(120, 1);
        assert!(unstated.metadata().dts.is_none());
        sync.push(video, unstated).unwrap();
        sync.push(audio, make_buffer(20, 0)).unwrap();
        sync.push(audio, make_buffer(100, 1)).unwrap();

        let order: Vec<(StreamType, u64)> = sync
            .flush()
            .iter()
            .map(|input| (input.stream_type, input.buffer.metadata().pts.millis()))
            .collect();
        assert_eq!(
            order,
            [
                (StreamType::Video, 80),
                (StreamType::Audio, 20),
                (StreamType::Audio, 100),
                (StreamType::Video, 120),
            ]
        );
    }

    /// What came out, in order: stream, PTS in ms (`None` unstamped) and
    /// timeline.
    fn merged(inputs: &[CollectedInput]) -> Vec<(StreamType, Option<u64>, u32)> {
        inputs
            .iter()
            .map(|input| {
                let pts = input.buffer.metadata().pts;
                (
                    input.stream_type,
                    pts.is_some().then(|| pts.millis()),
                    input.timeline,
                )
            })
            .collect()
    }

    /// A buffer that states no PTS but a decode time is placed by that
    /// decode time (#678). Since #557 it is queued at its predecessor's
    /// PTS, and the decode time was checked against that instead of the
    /// buffer's own: a frame that decodes at 40 ms went out at 0, ahead of
    /// the audio at 20 ms.
    #[test]
    fn an_unstamped_buffer_that_states_a_dts_is_placed_by_it() {
        let run = |dts: ClockTime| {
            let mut sync = MuxerSyncState::new(MuxerSyncConfig::new());
            let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
            let audio = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));
            let mut first = make_buffer(0, 0);
            first.metadata_mut().dts = ClockTime::ZERO;
            sync.push(video, first).unwrap();
            let mut second = make_unstamped(1);
            second.metadata_mut().dts = dts;
            sync.push(video, second).unwrap();
            sync.push(audio, make_buffer(20, 0)).unwrap();
            merged(&sync.flush())
        };

        assert_eq!(
            run(ClockTime::from_millis(40)),
            [
                (StreamType::Video, Some(0), 0),
                (StreamType::Audio, Some(20), 0),
                (StreamType::Video, None, 0),
            ],
            "it decodes at 40 ms, after the audio at 20"
        );
        // Stating neither, it still goes with its predecessor (#557).
        assert_eq!(
            run(ClockTime::NONE),
            [
                (StreamType::Video, Some(0), 0),
                (StreamType::Video, None, 0),
                (StreamType::Audio, Some(20), 0),
            ]
        );
    }

    /// A `DISCONT` buffer that states no PTS has no time to judge the flag
    /// by (#678): it was judged at its predecessor's, on the old timeline,
    /// so a pad that jumped back from 10 s was read as not having moved,
    /// and its new timeline was merged ahead of the other pad's old tail.
    /// The pad's next stated time decides, as if it carried the flag.
    #[test]
    fn an_unstamped_discont_is_judged_at_the_pads_next_stated_time() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::new());
        let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let audio = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));
        sync.push(video, make_buffer(10_000, 0)).unwrap();
        sync.push(audio, make_buffer(10_000, 0)).unwrap();
        sync.push(audio, make_buffer(10_020, 1)).unwrap();
        sync.push(video, discont(make_unstamped(1))).unwrap();
        sync.push(video, make_buffer(0, 2)).unwrap();
        sync.push(audio, discont(make_buffer(20, 2))).unwrap();
        assert_eq!(
            merged(&sync.flush()),
            [
                (StreamType::Video, Some(10_000), 0),
                (StreamType::Video, None, 0),
                (StreamType::Audio, Some(10_000), 0),
                (StreamType::Audio, Some(10_020), 0),
                (StreamType::Video, Some(0), 1),
                (StreamType::Audio, Some(20), 1),
            ]
        );

        // With no other pad to judge it against the flag is taken at its
        // word, still at the next stated time: the new timeline starts on
        // a buffer that says where it is, which a muxer can follow.
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::new());
        let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        sync.push(video, make_buffer(10_000, 0)).unwrap();
        sync.push(video, discont(make_unstamped(1))).unwrap();
        sync.push(video, make_unstamped(2)).unwrap();
        sync.push(video, make_buffer(0, 3)).unwrap();
        assert_eq!(sync.pads[&video].last_pts, ClockTime::ZERO);
        assert_eq!(
            merged(&sync.flush()),
            [
                (StreamType::Video, Some(10_000), 0),
                (StreamType::Video, None, 0),
                (StreamType::Video, None, 0),
                (StreamType::Video, Some(0), 1),
            ]
        );
    }

    /// An unstamped `DISCONT` on a pad behind a break the others have
    /// written (#678) used to move the pad at once, queued at its old
    /// high-water mark on the new timeline: after a backward jump that head
    /// was neither late nor due, and held its pad for the whole span of
    /// the jump. It stays on the old timeline, late and due at once, and
    /// the pad crosses with its next stated time.
    #[test]
    fn an_unstamped_discont_behind_a_written_break_does_not_hold_its_pad() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::new());
        let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let audio = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));
        sync.push(video, make_buffer(10_000, 0)).unwrap();
        sync.push(audio, make_buffer(10_000, 0)).unwrap();
        sync.push(audio, discont(make_buffer(0, 1))).unwrap();
        let limit = Some(ClockTime::from_millis(10_000));
        while sync.pop_next(limit).is_some() {}
        assert_eq!(sync.crossed, 1);

        sync.push(video, discont(make_unstamped(1))).unwrap();
        sync.push(video, make_buffer(40, 2)).unwrap();
        let limit = Some(ClockTime::from_millis(40));
        let taken: Vec<CollectedInput> = std::iter::from_fn(|| sync.pop_next(limit)).collect();
        assert_eq!(
            merged(&taken),
            [
                (StreamType::Video, None, 0),
                (StreamType::Video, Some(40), 1)
            ]
        );
        assert_eq!(
            sync.pads[&video].last_pts,
            ClockTime::from_millis(40),
            "the pad is where its new timeline is, not at the old high-water mark"
        );
    }

    /// A buffer that states a decode time and no PTS.
    fn make_dts_only(dts_ms: u64, seq: u64) -> Buffer {
        let mut buffer = make_unstamped(seq);
        buffer.metadata_mut().dts = ClockTime::from_millis(dts_ms);
        buffer
    }

    /// Drain everything due by `limit_ms`, one interval's worth.
    fn take_due(sync: &mut MuxerSyncState, limit_ms: u64) -> Vec<(StreamType, Option<u64>, u32)> {
        let limit = Some(ClockTime::from_millis(limit_ms));
        let taken: Vec<CollectedInput> = std::iter::from_fn(|| sync.pop_next(limit)).collect();
        merged(&taken)
    }

    /// A buffer that states a DTS and no PTS states a time (#760): no frame
    /// is shown before it is decoded, so its pad has got at least that far.
    /// It was queued at its predecessor's PTS, and since #678 placed by its
    /// DTS: due at the predecessor's 0, it went out in the first interval,
    /// ahead of the audio at 20 ms that decodes before it.
    #[test]
    fn a_buffer_that_states_only_a_dts_is_due_at_it() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::new());
        let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let audio = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));
        let mut first = make_buffer(0, 0);
        first.metadata_mut().dts = ClockTime::ZERO;
        sync.push(video, first).unwrap();
        sync.push(video, make_dts_only(40, 1)).unwrap();
        sync.push(audio, make_buffer(20, 0)).unwrap();

        assert_eq!(
            take_due(&mut sync, 0),
            [(StreamType::Video, Some(0), 0)],
            "the frame that decodes at 40 ms is not due at 0"
        );
        assert_eq!(
            take_due(&mut sync, 40),
            [
                (StreamType::Audio, Some(20), 0),
                (StreamType::Video, None, 0)
            ]
        );
        assert_eq!(
            sync.pads[&video].last_pts,
            ClockTime::from_millis(40),
            "the video pad has reached its decode time"
        );

        // A decode time behind where the pad has got to (a frame decoded
        // after a P-frame that is shown later) leaves the pad there, and
        // the frame is due with that P-frame, as an unstamped one is with
        // its predecessor (#557): a pad's queued times keep its order.
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::new());
        let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let mut reference = make_buffer(120, 0);
        reference.metadata_mut().dts = ClockTime::ZERO;
        sync.push(video, reference).unwrap();
        sync.push(video, make_dts_only(40, 1)).unwrap();
        assert_eq!(sync.pads[&video].last_pts, ClockTime::from_millis(120));
        assert_eq!(take_due(&mut sync, 40), []);
        let limit = Some(ClockTime::from_millis(120));
        assert!(sync.pop_next(limit).is_some(), "the P-frame");
        assert_eq!(sync.oldest_pts(), Some(ClockTime::from_millis(120)));
        assert_eq!(take_due(&mut sync, 120), [(StreamType::Video, None, 0)]);
    }

    /// A `DISCONT` on a buffer that states only a DTS is judged at that DTS
    /// (#760). It waited for the pad's next stated time, as a buffer that
    /// states nothing does (#678), so the buffer stayed on the old timeline
    /// while its DTS, a time on the new one, placed it there: after a jump
    /// back from 10 s it went out ahead of the other pad's old tail.
    #[test]
    fn a_discont_that_states_only_a_dts_is_judged_at_it() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::new());
        let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let audio = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));
        sync.push(video, make_buffer(10_000, 0)).unwrap();
        sync.push(audio, make_buffer(10_000, 0)).unwrap();
        sync.push(audio, make_buffer(10_020, 1)).unwrap();
        sync.push(video, discont(make_dts_only(40, 1))).unwrap();
        sync.push(audio, discont(make_buffer(20, 2))).unwrap();
        sync.push(video, make_buffer(80, 2)).unwrap();
        assert_eq!(
            sync.pads[&video].last_pts,
            ClockTime::from_millis(80),
            "the pad is on its new timeline"
        );
        assert_eq!(
            merged(&sync.flush()),
            [
                (StreamType::Video, Some(10_000), 0),
                (StreamType::Audio, Some(10_000), 0),
                (StreamType::Audio, Some(10_020), 0),
                (StreamType::Audio, Some(20), 1),
                (StreamType::Video, None, 1),
                (StreamType::Video, Some(80), 1),
            ]
        );
    }

    /// A started pad that has stated no time is not where a `DISCONT` is
    /// judged against (#761). Since #557 its last time reads as the zero it
    /// started at, so a pad restarting near zero was taken to be within
    /// reach of it, a gap on one pad: the video's jump back from 10 s to
    /// 1 s was written on the old timeline, with no discontinuity. With no
    /// pad that has stated a time to judge it against, the flag is taken at
    /// its word.
    #[test]
    fn a_pad_that_has_stated_no_time_is_not_judged_against() {
        let run = |heard: Buffer| {
            let mut sync = MuxerSyncState::new(MuxerSyncConfig::new());
            let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
            let audio = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));
            sync.push(video, make_buffer(10_000, 0)).unwrap();
            sync.push(audio, heard).unwrap();
            sync.push(video, discont(make_buffer(1_000, 1))).unwrap();
            let state = &sync.pads[&video];
            let at = (state.timeline, state.last_pts.millis());
            (at, merged(&sync.flush()))
        };

        assert_eq!(
            run(make_unstamped(0)),
            (
                (1, 1_000),
                vec![
                    (StreamType::Audio, None, 0),
                    (StreamType::Video, Some(10_000), 0),
                    (StreamType::Video, Some(1_000), 1),
                ]
            )
        );
        // An audio pad that has said it is at 0, by its PTS or by its DTS
        // (#760), is one to judge against: 1 s from it, the flag is a gap on
        // the video pad.
        let gap = |audio_pts| {
            (
                (0, 10_000),
                vec![
                    (StreamType::Audio, audio_pts, 0),
                    (StreamType::Video, Some(10_000), 0),
                    (StreamType::Video, Some(1_000), 0),
                ],
            )
        };
        assert_eq!(run(make_buffer(0, 0)), gap(Some(0)));
        assert_eq!(run(make_dts_only(0, 0)), gap(None));
    }

    /// A pad left behind a written break is measured from the first time it
    /// states (#761), not from the zero it started at: a pad that had
    /// stated nothing was named as left behind by its first stated time
    /// past [`TIMELINE_JUMP`], from a time it never stated.
    #[test]
    fn a_pad_behind_a_break_measures_from_the_first_time_it_states() {
        let mut sync = MuxerSyncState::new(MuxerSyncConfig::new());
        let video = sync.add_pad(PadInfo::new("video_0", StreamType::Video));
        let audio = sync.add_pad(PadInfo::new("audio_0", StreamType::Audio));
        sync.push(video, make_buffer(10_000, 0)).unwrap();
        sync.push(audio, make_unstamped(0)).unwrap();
        // Far from anything, a break whoever it is judged against.
        sync.push(video, discont(make_buffer(60_000, 1))).unwrap();
        while sync.pop_next(None).is_some() {}
        assert_eq!(sync.crossed, 1);

        sync.push(audio, make_unstamped(1)).unwrap();
        sync.push(audio, make_buffer(3_000, 2)).unwrap();
        let state = &sync.pads[&audio];
        assert!(
            !state.warned_behind,
            "its first stated time is where it starts"
        );
        assert_eq!(state.behind_since, ClockTime::from_millis(3_000));
        sync.push(audio, make_buffer(5_100, 3)).unwrap();
        assert!(
            sync.pads[&audio].warned_behind,
            "more than two seconds on from it, it is a pad left behind"
        );
    }
}
