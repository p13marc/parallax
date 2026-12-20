//! MPEG-TS muxer element wrapper.
//!
//! This module provides [`TsMuxElement`], a pipeline element that wraps the
//! low-level [`TsMux`] for use in pipelines with proper N-to-1 synchronization.
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::elements::mux::{TsMuxElement, TsMuxConfig, TsMuxTrack, TsMuxStreamType};
//! use parallax::pipeline::Pipeline;
//!
//! // Create muxer element
//! let config = TsMuxConfig::new()
//!     .add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video())
//!     .add_track(TsMuxTrack::new(257, TsMuxStreamType::Klv).private_data());
//!
//! let mux_element = TsMuxElement::new(config)?;
//!
//! // In a pipeline
//! let mut pipeline = Pipeline::new();
//! let mux = pipeline.add_muxer("mux", mux_element);
//!
//! // Link each input to the pad of the track it carries…
//! pipeline.link_pads(video_encoder, "src", mux, "video_0")?;
//! pipeline.link_pads(klv_source, "src", mux, "data_0")?;
//! // …or use plain `link`, which fills the pads in track order.
//! ```

use crate::buffer::{Buffer, MemoryHandle};
use crate::element::muxer::{
    CollectedInput, MuxerSyncConfig, MuxerSyncState, PadInfo, StreamType, stated_time,
};
use crate::element::{Muxer, MuxerInput, PadAddedCallback, PadId};
use crate::elements::mux::{PesOptions, TsMux, TsMuxConfig, TsMuxStreamType, TsMuxTrack};
use crate::error::{Error, Result};
use crate::format::{AudioCodec, Caps, MediaFormat, VideoCodec};
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::Metadata;
use parallax_media::ts_mux::pes_timestamps;

use std::collections::HashMap;

// ============================================================================
// TsMuxElement
// ============================================================================

/// MPEG-TS muxer element for pipeline use.
///
/// This wraps [`TsMux`] with proper input pad management and PTS-based
/// synchronization for N-to-1 muxing.
///
/// # Input Pads
///
/// Pads are created automatically based on the configured tracks:
/// - Video tracks: `video_0`, `video_1`, etc.
/// - Audio tracks: `audio_0`, `audio_1`, etc.
/// - Data tracks: `data_0`, `data_1`, etc.
///
/// # Synchronization
///
/// The element uses [`MuxerSyncState`] to synchronize inputs:
/// - Video pads are required by default
/// - Audio/data pads are optional
/// - Output is produced when all required pads have data for the target PTS
///
/// # Output buffers and entry points
///
/// One output buffer holds the transport packets of one sync interval, the
/// pads interleaved by time and each pad in the order it arrived (decode
/// order) — **except that a video keyframe always starts a buffer
/// of its own**, with PAT/PMT and a PCR written ahead of it and
/// [`BufferFlags::SYNC_POINT`](crate::metadata::BufferFlags::SYNC_POINT) set
/// on it. That is the contract a segmenter needs (#344): a consumer that
/// starts a new file at a `SYNC_POINT` buffer gets a file a decoder can open
/// cold. `HlsSink` cuts on exactly that flag; before this, the muxer's output
/// carried no flags at all and every HLS segment was force-cut mid-GOP.
///
/// A program with no video track has no keyframes to cut on, so there the
/// flag follows the tables instead: a buffer is a sync point when it begins
/// with PAT/PMT, which `TsMuxConfig::psi_interval` controls.
///
/// A buffer's PTS is the time the first access unit in it states: its PTS,
/// else its DTS (#760).
///
/// # Example
///
/// ```rust,ignore
/// // Raw AAC access units (`AacEncoder::new`) need the track to know the
/// // stream, to write each ADTS header; ADTS frames (`AacEncoder::adts`,
/// // or a TS demuxer's output) need nothing.
/// let config = TsMuxConfig::new()
///     .add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video())
///     .add_track(
///         TsMuxTrack::new(257, TsMuxStreamType::AacAdts)
///             .audio()
///             .with_aac_config(aac.adts_config().unwrap()),
///     );
///
/// let mut mux = TsMuxElement::new(config)?;
///
/// // Push video frame
/// mux.push(MuxerInput::new(video_pad, video_buffer))?;
///
/// // Push audio frame
/// mux.push(MuxerInput::new(audio_pad, audio_buffer))?;
///
/// // Check if ready and pull
/// while mux.can_output() {
///     if let Some(output) = mux.pull()? {
///         // output.data contains TS packets
///     }
/// }
/// ```
pub struct TsMuxElement {
    /// Inner TS muxer.
    inner: TsMux,
    /// Synchronization state.
    sync: MuxerSyncState,
    /// Mapping from pad ID to track PID.
    pad_to_pid: HashMap<PadId, u16>,
    /// Mapping from track PID to pad ID.
    pid_to_pad: HashMap<u16, PadId>,
    /// Input pads with their caps.
    inputs: Vec<(PadId, Caps)>,
    /// Callback for pad added events.
    pad_added_callback: Option<PadAddedCallback>,
    /// Counters for pad naming.
    video_count: u32,
    audio_count: u32,
    data_count: u32,
    /// Arena for output buffer allocation.
    output: OutputArena,
    /// Finished output awaiting handout. `Muxer::mux` and `Muxer::flush`
    /// return one buffer per call, and one interval can yield several — the
    /// part before a keyframe and the part from it — so the rest waits here.
    ///
    /// As buffers: the packets are written straight into an arena slot
    /// (#381). They used to be assembled as bytes and copied into a slot at
    /// handout, so that a backlog would not hold slots the executor sized
    /// for buffers in flight — which bought that by putting every output
    /// byte through the heap, several times. The backlog is small (a round
    /// yields at most one chunk per input it consumed, and every call that
    /// pushes an input hands a chunk out), and when it does meet a full
    /// arena nothing is lost: see `held`.
    ready: std::collections::VecDeque<Buffer>,
    /// Inputs collected for output and not yet muxed, with whether each is
    /// the last of the interval it was collected in. Normally empty between
    /// calls. An input stays here only while there is no slot to mux it
    /// into — untouched, so the stream's continuity counters and PCR have
    /// not moved, and it is muxed as soon as a slot is free.
    held: std::collections::VecDeque<(CollectedInput, bool)>,
    /// The furthest timeline written ([`CollectedInput::timeline`]): an
    /// input beyond it is the first after a break, and breaks the stream
    /// once (#379).
    timeline: u32,
}

impl TsMuxElement {
    /// Create a new TS mux element with the given configuration.
    pub fn new(config: TsMuxConfig) -> Result<Self> {
        Self::with_sync_config(config, MuxerSyncConfig::default())
    }

    /// Create a new TS mux element with custom sync configuration.
    pub fn with_sync_config(config: TsMuxConfig, sync_config: MuxerSyncConfig) -> Result<Self> {
        let mut sync = MuxerSyncState::new(sync_config);
        let mut pad_to_pid = HashMap::new();
        let mut pid_to_pad = HashMap::new();
        let mut inputs = Vec::new();

        let mut video_count = 0u32;
        let mut audio_count = 0u32;
        let mut data_count = 0u32;

        // Create pads from configured tracks
        for track in &config.tracks {
            let (name, stream_type, required) = if track.stream_type.is_video() {
                let name = format!("video_{}", video_count);
                video_count += 1;
                (name, StreamType::Video, true)
            } else if track.stream_type.is_audio() {
                let name = format!("audio_{}", audio_count);
                audio_count += 1;
                (name, StreamType::Audio, false)
            } else {
                let name = format!("data_{}", data_count);
                data_count += 1;
                (name, StreamType::Data, false)
            };

            let pad_info = PadInfo {
                name,
                stream_type,
                required,
            };

            let pad_id = sync.add_pad(pad_info);
            pad_to_pid.insert(pad_id, track.pid);
            pid_to_pad.insert(track.pid, pad_id);

            // Create caps based on stream type
            let caps = Self::caps_for_stream_type(&track.stream_type);
            inputs.push((pad_id, caps));
        }

        Ok(Self {
            inner: TsMux::new(config),
            sync,
            pad_to_pid,
            pid_to_pad,
            inputs,
            pad_added_callback: None,
            video_count,
            audio_count,
            data_count,
            output: OutputArena::new(defaults::TS_MUX_SLOT_COUNT)
                .with_min_slot_size(188 * 64)
                .grow_to_fit(),
            ready: std::collections::VecDeque::new(),
            held: std::collections::VecDeque::new(),
            timeline: 0,
        })
    }

    /// Get caps for a stream type.
    fn caps_for_stream_type(stream_type: &TsMuxStreamType) -> Caps {
        match stream_type {
            TsMuxStreamType::H264 => Caps::new(MediaFormat::Video(VideoCodec::H264)),
            TsMuxStreamType::H265 => Caps::new(MediaFormat::Video(VideoCodec::H265)),
            TsMuxStreamType::Av1 => Caps::new(MediaFormat::Video(VideoCodec::Av1)),
            TsMuxStreamType::AacAdts | TsMuxStreamType::AacLatm => {
                Caps::new(MediaFormat::Audio(AudioCodec::Aac))
            }
            TsMuxStreamType::MpegAudio => Caps::new(MediaFormat::Audio(AudioCodec::Mp3)),
            _ => Caps::any(),
        }
    }

    /// Check if the muxer can produce output.
    pub fn can_output(&self) -> bool {
        self.sync.ready_to_output()
    }

    /// Push a buffer to the muxer.
    pub fn push(&mut self, input: MuxerInput) -> Result<()> {
        self.sync.push(input.pad, input.buffer)
    }

    /// Pull muxed output.
    ///
    /// Returns `None` if not ready to output.
    pub fn pull(&mut self) -> Result<Option<Buffer>> {
        let filled = self.fill_ready();
        self.hand_out(filled)
    }

    /// Hand out the oldest finished buffer, given how the muxing that
    /// preceded it went.
    ///
    /// A muxer must not shed: a lost batch breaks continuity counters and
    /// PCR. So running out of slots is not a loss here — the inputs that
    /// found none are still in `held`, unmuxed — and while there is finished
    /// output it is not even an error: handing that out is what frees a
    /// slot. With nothing to hand out it is reported, as it always was.
    fn hand_out(&mut self, muxed: Result<()>) -> Result<Option<Buffer>> {
        match muxed {
            Ok(()) => {}
            Err(Error::PoolExhausted) if !self.ready.is_empty() => {}
            Err(e) => return Err(e),
        }
        Ok(self.ready.pop_front())
    }

    /// Mux every interval that is complete into `ready`.
    ///
    /// The target advances one interval per round whether or not the round
    /// collected anything. It used to stop dead on an empty one — `pull`
    /// returned before `advance()` — so the first gap longer than the interval
    /// (any stream under 25 fps at the default 40 ms) froze the target behind
    /// the data for good, and the muxer buffered the whole stream until
    /// `flush` (#344). A gap far longer than the interval is crossed in one
    /// step rather than walked.
    fn fill_ready(&mut self) -> Result<()> {
        // Whatever found no slot last time goes first.
        self.mux_held()?;
        while self.sync.ready_to_output() {
            if !self.hold(Some(self.sync.target_pts())) {
                match self.sync.oldest_pts() {
                    Some(next) if next > self.sync.target_pts() => self.sync.advance_to(next),
                    // Ready with nothing queued: every required pad is at EOS.
                    _ => break,
                }
                continue;
            }
            // Collected is collected: the interval is over whether or not
            // there is a slot for it this instant.
            self.sync.advance();
            self.mux_held()?;
        }
        Ok(())
    }

    /// Take the inputs due by `limit` (all of them, with none) for muxing,
    /// one at a time off the sync queues — no list of them is made. `false`
    /// if there were none.
    fn hold(&mut self, limit: Option<crate::clock::ClockTime>) -> bool {
        let before = self.held.len();
        while let Some(input) = self.sync.pop_next(limit) {
            self.held.push_back((input, false));
        }
        if self.held.len() == before {
            return false;
        }
        // The last of them ends the interval, and with it the buffer.
        if let Some((_, last)) = self.held.back_mut() {
            *last = true;
        }
        true
    }

    /// Whether `input` is a video keyframe: where an output buffer begins.
    fn is_keyframe(input: &CollectedInput) -> bool {
        input.stream_type == StreamType::Video && input.buffer.metadata().is_keyframe()
    }

    /// Mux what is held into `ready`, one buffer per entry point, each
    /// written straight into the arena slot it leaves in.
    ///
    /// A buffer is an interval's inputs up to the next video keyframe. Its
    /// slot is taken before any of them is touched, sized for the most they
    /// can come to ([`TsMux::pes_bound`]) — so with no slot to be had,
    /// nothing has been consumed and nothing has been counted.
    fn mux_held(&mut self) -> Result<()> {
        while !self.held.is_empty() {
            // How many inputs this buffer takes: to the end of the interval,
            // or to what opens the next one — a keyframe, or the first input
            // on a timeline not yet written (#379).
            let mut count = 0;
            let mut timeline = self.timeline;
            for (n, (input, last)) in self.held.iter().enumerate() {
                let breaks = input.timeline > timeline;
                if n > 0 && (Self::is_keyframe(input) || breaks) {
                    break;
                }
                timeline = timeline.max(input.timeline);
                count = n + 1;
                if *last {
                    break;
                }
            }
            let bound: usize = self
                .held
                .iter()
                .take(count)
                .map(|(input, _)| TsMux::pes_bound(input.buffer.len()))
                .sum();
            let mut slot = self.output.acquire(bound, "tsmux")?;

            let mut written = 0;
            // The time the first access unit in the buffer states: its PTS,
            // else its DTS (#760). It used to be the sync target *after*
            // `advance()` — the next interval's — so every buffer was stamped
            // one interval late. Stamped with only a PTS, a break opened by a
            // unit that states only a DTS went out with none, and `HlsSink`
            // took that for the old timeline's time and cut a second time.
            let mut first_pts = crate::clock::ClockTime::NONE;
            let mut sync_point = false;
            let mut discont = false;
            for (n, (input, _)) in self.held.drain(..count).enumerate() {
                let pid = *self
                    .pad_to_pid
                    .get(&input.pad_id)
                    .ok_or_else(|| Error::Element(format!("Unknown pad: {:?}", input.pad_id)))?;

                let metadata = input.buffer.metadata();
                // The first input on a new timeline: the stream breaks here,
                // once, however many pads announce it.
                if input.timeline > self.timeline {
                    self.timeline = input.timeline;
                    self.inner.discontinuity();
                    discont = true;
                    // The sync target follows: it was counting on the old
                    // timeline, and after a backward jump everything new
                    // would be "due" for as long as the old one had run. It
                    // follows to the time the input states, which for one
                    // that states only a DTS is that DTS (#760).
                    let at = stated_time(metadata);
                    if at.is_some() {
                        self.sync.advance_to(at);
                    }
                }
                let keyframe = Self::is_keyframe(&input);
                // Every audio frame is an entry point; a data PES makes no claim.
                let random_access = keyframe || input.stream_type == StreamType::Audio;

                let tables_before = self.inner.stats().pat_packets;
                let (pts, dts) = pes_timestamps(metadata, input.stream_type != StreamType::Data);
                written += self.inner.write_unit_into(
                    pid,
                    input.buffer.as_bytes(),
                    pts,
                    dts,
                    PesOptions { random_access },
                    &mut slot.data_mut()[written..bound],
                )?;

                if n == 0 {
                    first_pts = stated_time(metadata);
                    let opens_with_tables = self.inner.stats().pat_packets > tables_before;
                    // With no video track there are no keyframes; the sync point
                    // follows the tables instead (see the type docs).
                    sync_point = keyframe || (self.video_count == 0 && opens_with_tables);
                }
            }

            let mut metadata = Metadata::from_pts(first_pts).with_format(MediaFormat::MpegTs);
            if sync_point {
                metadata = metadata.keyframe();
            }
            if discont {
                metadata = metadata.discont();
            }
            self.ready
                .push_back(Buffer::new(MemoryHandle::with_len(slot, written), metadata));
        }
        Ok(())
    }

    /// Flush all remaining data.
    pub fn flush_all(&mut self) -> Result<Vec<Buffer>> {
        self.drain_sync()?;
        Ok(self.ready.drain(..).collect())
    }

    /// Mux whatever the sync state still holds, regardless of the target.
    fn drain_sync(&mut self) -> Result<()> {
        self.hold(None);
        self.mux_held()
    }

    /// Add a dynamic track.
    ///
    /// Returns the pad ID for the new track.
    pub fn add_track(&mut self, track: TsMuxTrack) -> Result<PadId> {
        let (name, stream_type, required) = if track.stream_type.is_video() {
            let name = format!("video_{}", self.video_count);
            self.video_count += 1;
            (name, StreamType::Video, true)
        } else if track.stream_type.is_audio() {
            let name = format!("audio_{}", self.audio_count);
            self.audio_count += 1;
            (name, StreamType::Audio, false)
        } else {
            let name = format!("data_{}", self.data_count);
            self.data_count += 1;
            (name, StreamType::Data, false)
        };

        let pad_info = PadInfo {
            name,
            stream_type,
            required,
        };

        let pad_id = self.sync.add_pad(pad_info);
        self.pad_to_pid.insert(pad_id, track.pid);
        self.pid_to_pad.insert(track.pid, pad_id);

        let caps = Self::caps_for_stream_type(&track.stream_type);
        self.inputs.push((pad_id, caps.clone()));

        // Notify callback
        if let Some(callback) = &mut self.pad_added_callback {
            callback(pad_id, caps);
        }

        Ok(pad_id)
    }

    /// Get the pad ID for a given PID.
    pub fn pad_for_pid(&self, pid: u16) -> Option<PadId> {
        self.pid_to_pad.get(&pid).copied()
    }

    /// Get the PID for a given pad ID.
    pub fn pid_for_pad(&self, pad_id: PadId) -> Option<u16> {
        self.pad_to_pid.get(&pad_id).copied()
    }

    /// Signal EOS on a pad.
    pub fn set_eos(&mut self, pad_id: PadId) {
        self.sync.set_eos(pad_id);
    }

    /// Check if all pads are at EOS.
    pub fn all_eos(&self) -> bool {
        self.sync.all_eos()
    }

    /// Get inner TsMux reference for advanced operations.
    pub fn inner(&self) -> &TsMux {
        &self.inner
    }

    /// Get inner TsMux mutable reference.
    pub fn inner_mut(&mut self) -> &mut TsMux {
        &mut self.inner
    }

    /// Reset the muxer state.
    pub fn reset(&mut self) {
        self.inner.reset();
        self.sync.reset();
        self.ready.clear();
        self.held.clear();
        self.timeline = 0;
    }
}

impl Muxer for TsMuxElement {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn mux(&mut self, input: MuxerInput) -> Result<Option<Buffer>> {
        // Push the buffer
        self.push(input)?;

        // Try to pull output
        self.pull()
    }

    fn name(&self) -> &str {
        "TsMuxElement"
    }

    fn inputs(&self) -> &[(PadId, Caps)] {
        &self.inputs
    }

    fn output_media_caps(&self) -> crate::format::ElementMediaCaps {
        Caps::new(MediaFormat::MpegTs).into()
    }

    fn on_pad_added(&mut self, callback: PadAddedCallback) {
        self.pad_added_callback = Some(callback);
    }

    /// `video_0`, `audio_0`, `data_0`, … — the names the type docs give, and
    /// what `pipeline.link_pads(encoder, "src", mux, "audio_0")` matches.
    fn pad_name(&self, pad: PadId) -> String {
        self.sync
            .pad_info(pad)
            .map(|info| info.name.clone())
            .unwrap_or_else(|| format!("sink_{}", pad.0))
    }

    /// Without this a required pad that ends early — video, in strict sync —
    /// holds every other input until the whole run is over (#351).
    fn input_ended(&mut self, pad: PadId) {
        self.sync.set_eos(pad);
    }

    fn flush(&mut self) -> Result<Option<Buffer>> {
        // One buffer per call until drained (the Muxer::flush contract).
        // Draining the sync state fills `ready`, which already holds whatever
        // `mux` had finished and not yet handed out — those go first.
        let drained = self.drain_sync();
        self.hand_out(drained)
    }
}

// ============================================================================
// Convenience Functions
// ============================================================================

/// Create a simple video + KLV muxer element.
///
/// This creates a TS muxer with:
/// - Video track on PID 256 (H.264 or H.265 based on `h265` flag)
/// - KLV data track on PID 257
pub fn create_video_klv_muxer(h265: bool) -> Result<TsMuxElement> {
    let video_type = if h265 {
        TsMuxStreamType::H265
    } else {
        TsMuxStreamType::H264
    };

    let config = TsMuxConfig::new()
        .add_track(TsMuxTrack::new(256, video_type).video())
        .add_track(TsMuxTrack::new(257, TsMuxStreamType::Klv).private_data());

    TsMuxElement::new(config)
}

/// Create a video + audio + KLV muxer element.
///
/// This creates a TS muxer with:
/// - Video track on PID 256
/// - Audio track on PID 257 (AAC, carried as ADTS)
/// - KLV data track on PID 258
///
/// `aac` is the audio's configuration when it arrives as raw access units
/// (`AacEncoder::new`, an MP4 demuxer): the muxer writes each one's ADTS
/// header from it. `None` takes ADTS frames only (`AacEncoder::adts`, a TS
/// demuxer), and a raw unit is then an error (#361).
pub fn create_av_klv_muxer(
    h265: bool,
    aac: Option<crate::codec::adts::AdtsConfig>,
) -> Result<TsMuxElement> {
    let video_type = if h265 {
        TsMuxStreamType::H265
    } else {
        TsMuxStreamType::H264
    };

    let config = TsMuxConfig::new()
        .add_track(TsMuxTrack::new(256, video_type).video())
        .add_track(TsMuxTrack {
            aac_config: aac,
            ..TsMuxTrack::new(257, TsMuxStreamType::AacAdts).audio()
        })
        .add_track(TsMuxTrack::new(258, TsMuxStreamType::Klv).private_data());

    TsMuxElement::new(config)
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::ClockTime;
    use crate::element::muxer::SyncMode;
    use crate::memory::SharedArena;
    use std::sync::OnceLock;

    fn test_arena() -> &'static SharedArena {
        static ARENA: OnceLock<SharedArena> = OnceLock::new();
        // One arena for every test in the module, and they run in parallel:
        // sized for all of them holding their inputs at once.
        ARENA.get_or_init(|| SharedArena::new(1024, 512).unwrap())
    }

    fn make_buffer(pts_ms: u64, data: &[u8]) -> Buffer {
        let arena = test_arena();
        arena.reclaim();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..data.len()].copy_from_slice(data);
        let handle = MemoryHandle::with_len(slot, data.len());
        let mut metadata = Metadata::from_sequence(0);
        metadata.pts = ClockTime::from_millis(pts_ms);
        Buffer::new(handle, metadata)
    }

    #[test]
    fn test_ts_mux_element_creation() {
        let config =
            TsMuxConfig::new().add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video());
        let mux = TsMuxElement::new(config).unwrap();

        assert_eq!(mux.inputs().len(), 1);
        assert_eq!(mux.name(), "TsMuxElement");
    }

    #[test]
    fn test_ts_mux_element_pads() {
        let config = TsMuxConfig::new()
            .add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video())
            .add_track(TsMuxTrack::new(257, TsMuxStreamType::AacAdts).audio())
            .add_track(TsMuxTrack::new(258, TsMuxStreamType::Klv).private_data());

        let mux = TsMuxElement::new(config).unwrap();

        assert_eq!(mux.inputs().len(), 3);

        // Check pad-to-pid mapping
        let video_pad = mux.inputs()[0].0;
        assert_eq!(mux.pid_for_pad(video_pad), Some(256));

        let audio_pad = mux.inputs()[1].0;
        assert_eq!(mux.pid_for_pad(audio_pad), Some(257));

        let data_pad = mux.inputs()[2].0;
        assert_eq!(mux.pid_for_pad(data_pad), Some(258));
    }

    #[test]
    fn test_ts_mux_element_push_pull() {
        let config =
            TsMuxConfig::new().add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video());
        let mut mux = TsMuxElement::new(config).unwrap();

        let video_pad = mux.inputs()[0].0;

        // Push a video frame (NAL unit)
        let nal_data = vec![0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1f];
        let buffer = make_buffer(0, &nal_data);

        mux.push(MuxerInput::new(video_pad, buffer)).unwrap();

        // Should be ready (only one required pad)
        assert!(mux.can_output());

        // Pull output
        let output = mux.pull().unwrap();
        assert!(output.is_some());

        let output_buffer = output.unwrap();
        let ts_data = output_buffer.as_bytes();

        // Should have TS packets (PSI + PES)
        assert!(ts_data.len() >= 188 * 2);
        // Verify sync byte
        assert_eq!(ts_data[0], 0x47);
    }

    #[test]
    fn test_ts_mux_element_sync() {
        let config = TsMuxConfig::new()
            .add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video())
            .add_track(TsMuxTrack::new(257, TsMuxStreamType::Klv).private_data());

        let sync_config = MuxerSyncConfig::new()
            .with_mode(SyncMode::Strict)
            .with_interval_ms(40);

        let mut mux = TsMuxElement::with_sync_config(config, sync_config).unwrap();

        let video_pad = mux.inputs()[0].0;
        let data_pad = mux.inputs()[1].0;

        // Push video (required)
        let video_data = vec![0x00, 0x00, 0x00, 0x01, 0x67];
        mux.push(MuxerInput::new(video_pad, make_buffer(0, &video_data)))
            .unwrap();

        // Should be ready (data pad is optional)
        assert!(mux.can_output());

        // Push data
        let klv_data = vec![0x06, 0x0E, 0x2B];
        mux.push(MuxerInput::new(data_pad, make_buffer(0, &klv_data)))
            .unwrap();

        // Pull output (should include both)
        let output = mux.pull().unwrap();
        assert!(output.is_some());
    }

    #[test]
    fn test_ts_mux_element_eos() {
        let config =
            TsMuxConfig::new().add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video());
        let mut mux = TsMuxElement::new(config).unwrap();

        let video_pad = mux.inputs()[0].0;

        assert!(!mux.all_eos());

        mux.set_eos(video_pad);

        assert!(mux.all_eos());
    }

    #[test]
    fn test_ts_mux_element_flush() {
        let config =
            TsMuxConfig::new().add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video());
        let mut mux = TsMuxElement::new(config).unwrap();

        let video_pad = mux.inputs()[0].0;

        // Push multiple frames
        for i in 0..3 {
            let data = vec![0x00, 0x00, 0x00, 0x01, 0x67 + i as u8];
            mux.push(MuxerInput::new(video_pad, make_buffer(i * 40, &data)))
                .unwrap();
        }

        // Flush all
        let outputs = mux.flush_all().unwrap();

        // Should have produced output
        assert!(!outputs.is_empty());
    }

    #[test]
    fn test_ts_mux_element_reset() {
        let config =
            TsMuxConfig::new().add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video());
        let mut mux = TsMuxElement::new(config).unwrap();

        let video_pad = mux.inputs()[0].0;

        // Push and pull
        let data = vec![0x00, 0x00, 0x00, 0x01, 0x67];
        mux.push(MuxerInput::new(video_pad, make_buffer(0, &data)))
            .unwrap();
        let _ = mux.pull().unwrap();

        // Reset
        mux.reset();

        // Stats should be reset
        assert_eq!(mux.inner().stats().packets_written, 0);
    }

    #[test]
    fn test_create_video_klv_muxer() {
        let mux = create_video_klv_muxer(false).unwrap();
        assert_eq!(mux.inputs().len(), 2);
    }

    #[test]
    fn test_create_av_klv_muxer() {
        let mux = create_av_klv_muxer(true, None).unwrap();
        assert_eq!(mux.inputs().len(), 3);
    }

    #[test]
    fn test_ts_mux_element_muxer_trait() {
        let config =
            TsMuxConfig::new().add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video());
        let mut mux = TsMuxElement::new(config).unwrap();

        let video_pad = mux.inputs()[0].0;

        // Use Muxer trait method
        let data = vec![0x00, 0x00, 0x00, 0x01, 0x67];
        let result = mux.mux(MuxerInput::new(video_pad, make_buffer(0, &data)));

        assert!(result.is_ok());
        // May or may not have output depending on sync state
    }

    // ------------------------------------------------------------------
    // #344: an output buffer a segmenter can cut on
    // ------------------------------------------------------------------

    const IDR: [u8; 5] = [0, 0, 0, 1, 0x65];
    const SLICE: [u8; 5] = [0, 0, 0, 1, 0x41];

    fn frame(pts_ms: u64, data: &[u8], keyframe: bool) -> Buffer {
        let mut buffer = make_buffer(pts_ms, data);
        if keyframe {
            let metadata = buffer.metadata_mut();
            *metadata = std::mem::take(metadata).keyframe();
        }
        buffer
    }

    /// The stream the tests' placeholder audio is said to be: they feed raw
    /// access units, which an ADTS track frames from this (#361).
    fn aac_config() -> crate::codec::adts::AdtsConfig {
        crate::codec::adts::AdtsConfig::lc(48_000, 2).unwrap()
    }

    fn av_element() -> (TsMuxElement, PadId, PadId) {
        let config = TsMuxConfig::new()
            .add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video())
            .add_track(
                TsMuxTrack::new(257, TsMuxStreamType::AacAdts)
                    .audio()
                    .with_aac_config(aac_config()),
            );
        let mux = TsMuxElement::new(config).unwrap();
        let (video, audio) = (mux.inputs()[0].0, mux.inputs()[1].0);
        (mux, video, audio)
    }

    fn pid_of(packet: &[u8]) -> u16 {
        (u16::from(packet[1] & 0x1F) << 8) | u16::from(packet[2])
    }

    /// What one output buffer said and held. Copied out so the buffer itself
    /// can be dropped at once: a test that kept them all would be holding more
    /// of the muxer's output arena than any pipeline does.
    struct Out {
        pts: ClockTime,
        sync_point: bool,
        discont: bool,
        format: Option<MediaFormat>,
        ts: Vec<u8>,
    }

    impl From<Buffer> for Out {
        fn from(buffer: Buffer) -> Self {
            Self {
                pts: buffer.metadata().pts,
                sync_point: buffer.metadata().is_keyframe(),
                discont: buffer.metadata().is_discont(),
                format: buffer.metadata().format.clone(),
                ts: buffer.as_bytes().to_vec(),
            }
        }
    }

    /// Drive `Muxer::mux` then `Muxer::flush` the way the executor does and
    /// return everything that came out.
    fn run(mux: &mut TsMuxElement, inputs: Vec<(PadId, Buffer)>) -> Vec<Out> {
        let mut out = Vec::new();
        for (pad, buffer) in inputs {
            out.extend(
                mux.mux(MuxerInput::new(pad, buffer))
                    .unwrap()
                    .map(Out::from),
            );
        }
        while let Some(buffer) = Muxer::flush(mux).unwrap() {
            out.push(buffer.into());
        }
        out
    }

    /// A keyframe arriving mid-interval, behind audio that sorts ahead of it,
    /// still opens a buffer: tables first, flagged, stamped with its own PTS.
    #[test]
    fn a_keyframe_opens_a_buffer_of_its_own() {
        let (mut mux, video, audio) = av_element();
        let out = run(
            &mut mux,
            vec![
                (video, frame(0, &IDR, true)),
                (audio, frame(0, &[0xA0; 32], true)),
                (audio, frame(21, &[0xA1; 32], true)),
                (video, frame(33, &SLICE, false)),
                (audio, frame(42, &[0xA2; 32], true)),
                (audio, frame(64, &[0xA3; 32], true)),
                // The second keyframe shares the interval with the audio above.
                (video, frame(66, &IDR, true)),
                (audio, frame(85, &[0xA4; 32], true)),
                (video, frame(100, &SLICE, false)),
            ],
        );

        let sync: Vec<_> = out.iter().filter(|b| b.sync_point).collect();
        assert_eq!(sync.len(), 2, "one sync point per video keyframe");
        assert_eq!(sync[0].pts, ClockTime::ZERO);
        assert_eq!(sync[1].pts, ClockTime::from_millis(66));
        for buffer in &sync {
            let ts = &buffer.ts;
            assert_eq!(pid_of(&ts[..188]), 0, "PAT leads a sync point");
            assert_eq!(pid_of(&ts[188..376]), 0x1000, "then PMT");
            assert_eq!(pid_of(&ts[376..564]), 256, "then the keyframe itself");
            assert_eq!(ts[376 + 5] & 0x40, 0x40, "random_access_indicator");
        }

        // Nothing was lost or reordered across the split: the video PES come
        // out in order, each exactly once.
        let video_starts = out
            .iter()
            .flat_map(|b| b.ts.as_chunks::<188>().0)
            .filter(|p| pid_of(*p) == 256 && p[1] & 0x40 != 0)
            .count();
        assert_eq!(video_starts, 4);
        let pts: Vec<_> = out.iter().map(|b| b.pts).collect();
        assert!(
            pts.is_sorted(),
            "buffers leave in presentation order: {pts:?}"
        );
        for buffer in &out {
            assert_eq!(buffer.format, Some(MediaFormat::MpegTs));
        }
    }

    /// A break announced on the inputs (#379) opens one output buffer,
    /// flagged `DISCONT` — a segmenter ends its segment there and says so —
    /// and the transport stream says it too: the discontinuity indicator on
    /// each PID's first packet after it, a PCR on the new clock. Every pad
    /// flags the break; it is still one break.
    #[test]
    fn a_break_opens_one_buffer_flagged_discont() {
        let discont = |mut buffer: Buffer| {
            let metadata = buffer.metadata_mut();
            *metadata = std::mem::take(metadata).discont();
            buffer
        };
        let (mut mux, video, audio) = av_element();
        let out = run(
            &mut mux,
            vec![
                (video, frame(10_000, &IDR, true)),
                (audio, frame(10_000, &[0xA0; 32], true)),
                (video, frame(10_033, &SLICE, false)),
                (audio, frame(10_021, &[0xA1; 32], true)),
                // A second encoder run, its clock elsewhere — a forward jump,
                // which the timestamp rule in a segmenter cannot see.
                (video, discont(frame(60_000, &IDR, true))),
                (audio, discont(frame(60_000, &[0xA2; 32], true))),
                (video, frame(60_033, &SLICE, false)),
                (audio, frame(60_021, &[0xA3; 32], true)),
            ],
        );

        let flagged: Vec<_> = out.iter().filter(|b| b.discont).collect();
        assert_eq!(flagged.len(), 1, "one break, one buffer");
        let at = out.iter().position(|b| b.discont).unwrap();
        assert_eq!(out[at].pts, ClockTime::from_millis(60_000));
        assert!(
            out[..at]
                .iter()
                .all(|b| b.pts < ClockTime::from_millis(60_000)),
            "nothing from after the break before it"
        );

        let after: Vec<u8> = out[at..].iter().flat_map(|b| b.ts.clone()).collect();
        let packets = after.as_chunks::<188>().0;
        let indicated = |pid| {
            packets
                .iter()
                .filter(|p| pid_of(&p[..]) == pid && p[3] & 0x20 != 0 && p[4] > 0)
                .filter(|p| p[5] & 0x80 != 0)
                .count()
        };
        assert_eq!(indicated(256), 1, "the video PID, on its first packet");
        assert_eq!(indicated(257), 1, "the audio PID, on its first packet");
        let before: Vec<u8> = out[..at].iter().flat_map(|b| b.ts.clone()).collect();
        assert!(
            before
                .as_chunks::<188>()
                .0
                .iter()
                .all(|p| !(p[3] & 0x20 != 0 && p[4] > 0 && p[5] & 0x80 != 0)),
            "and nowhere before the break"
        );
    }

    /// A break backwards — a looped file, an encoder restarted on a clock
    /// that starts lower: the sync target moves back with it. Left on the
    /// old clock, every input of the new run would be "due" for as long as
    /// the old one had lasted, and leave in a burst.
    #[test]
    fn a_break_backwards_moves_the_target_back() {
        let discont = |mut buffer: Buffer| {
            let metadata = buffer.metadata_mut();
            *metadata = std::mem::take(metadata).discont();
            buffer
        };
        let (mut mux, video, audio) = av_element();
        let mut inputs = vec![
            (video, frame(60_000, &IDR, true)),
            (audio, frame(60_000, &[0xA0; 32], true)),
            (video, frame(60_033, &SLICE, false)),
            (audio, frame(60_021, &[0xA1; 32], true)),
            (video, discont(frame(10_000, &IDR, true))),
            (audio, discont(frame(10_000, &[0xA2; 32], true))),
        ];
        for n in 1..30u64 {
            inputs.push((video, frame(10_000 + n * 33, &SLICE, false)));
            inputs.push((audio, frame(10_000 + n * 21, &[0xA3; 32], true)));
        }
        let mut out = Vec::new();
        for (pad, buffer) in inputs {
            out.extend(
                mux.mux(MuxerInput::new(pad, buffer))
                    .unwrap()
                    .map(Out::from),
            );
        }
        let target = mux.sync.target_pts();
        // On the new clock — at most an interval past its last input
        // (10.957 s) — and nowhere near the old one's 60 s.
        assert!(
            (ClockTime::from_millis(10_000)..ClockTime::from_millis(12_000)).contains(&target),
            "the target is on the new clock: {target}"
        );
        while let Some(buffer) = Muxer::flush(&mut mux).unwrap() {
            out.push(buffer.into());
        }
        let at = out.iter().position(|b| b.discont).expect("a break");
        assert_eq!(out.iter().filter(|b| b.discont).count(), 1);
        assert_eq!(out[at].pts, ClockTime::from_millis(10_000));
        assert!(
            out[..at]
                .iter()
                .all(|b| b.pts >= ClockTime::from_millis(60_000))
        );
        assert!(
            out[at..]
                .iter()
                .all(|b| b.pts < ClockTime::from_millis(60_000))
        );
    }

    /// A break whose first video frame states only a DTS is a break at that
    /// DTS (#760): the keyframe opens the buffer flagged `DISCONT`, stamped
    /// with that DTS, and the sync target follows it back. The frame was
    /// left on the old timeline, written ahead of the break, and the audio
    /// opened the break instead. Stamped with its PTS, the buffer that opens
    /// the break had none, and `HlsSink` read it as the old timeline's time.
    #[test]
    fn a_break_on_a_frame_that_states_only_a_dts_opens_at_it() {
        let discont = |mut buffer: Buffer| {
            let metadata = buffer.metadata_mut();
            *metadata = std::mem::take(metadata).discont();
            buffer
        };
        let dts_only = |mut buffer: Buffer| {
            let metadata = buffer.metadata_mut();
            metadata.dts = metadata.pts;
            metadata.pts = ClockTime::NONE;
            buffer
        };
        let (mut mux, video, audio) = av_element();
        let mut inputs = vec![
            (video, frame(60_000, &IDR, true)),
            (audio, frame(60_000, &[0xA0; 32], true)),
            (video, frame(60_033, &SLICE, false)),
            (audio, frame(60_021, &[0xA1; 32], true)),
            (video, discont(dts_only(frame(10_000, &IDR, true)))),
            (audio, discont(frame(10_000, &[0xA2; 32], true))),
        ];
        for n in 1..30u64 {
            inputs.push((video, frame(10_000 + n * 33, &SLICE, false)));
            inputs.push((audio, frame(10_000 + n * 21, &[0xA3; 32], true)));
        }
        let mut out = Vec::new();
        for (pad, buffer) in inputs {
            out.extend(
                mux.mux(MuxerInput::new(pad, buffer))
                    .unwrap()
                    .map(Out::from),
            );
        }
        // Followed only to a stated PTS, the target stayed on the old clock,
        // and the new run was due at once for as long as the old one lasted.
        let target = mux.sync.target_pts();
        assert!(
            (ClockTime::from_millis(10_000)..ClockTime::from_millis(12_000)).contains(&target),
            "the target is on the new clock: {target}"
        );
        while let Some(buffer) = Muxer::flush(&mut mux).unwrap() {
            out.push(buffer.into());
        }
        let at = out.iter().position(|b| b.discont).expect("a break");
        assert_eq!(out.iter().filter(|b| b.discont).count(), 1);
        assert!(out[at].sync_point, "the keyframe opens the break");
        assert_eq!(
            pid_of(&out[at].ts[376..564]),
            256,
            "tables, then the keyframe"
        );
        assert!(
            out[..at]
                .iter()
                .all(|b| b.pts.is_some() && b.pts >= ClockTime::from_millis(60_000)),
            "nothing from after the break before it"
        );
        assert_eq!(
            out[at].pts,
            ClockTime::from_millis(10_000),
            "the break is stamped with the time its keyframe states"
        );
        assert!(
            out[at..]
                .iter()
                .all(|b| b.pts < ClockTime::from_millis(60_000))
        );
    }

    /// A `DISCONT` on one pad that stays on the others' clock — an RTP
    /// jitter buffer after loss, an audio encoder re-anchoring — breaks
    /// nothing: no buffer flagged `DISCONT`, no discontinuity indicator. A
    /// segmenter downstream would otherwise write `#EXT-X-DISCONTINUITY` for
    /// a lost packet.
    #[test]
    fn a_gap_on_one_pad_is_not_a_break() {
        let discont = |mut buffer: Buffer| {
            let metadata = buffer.metadata_mut();
            *metadata = std::mem::take(metadata).discont();
            buffer
        };
        let (mut mux, video, audio) = av_element();
        let out = run(
            &mut mux,
            vec![
                (video, frame(10_000, &IDR, true)),
                (audio, frame(10_000, &[0xA0; 32], true)),
                (video, frame(10_033, &SLICE, false)),
                (audio, frame(10_021, &[0xA1; 32], true)),
                (video, frame(10_066, &SLICE, false)),
                // Three audio frames lost.
                (audio, discont(frame(10_106, &[0xA2; 32], true))),
                (video, frame(10_100, &SLICE, false)),
                (audio, frame(10_127, &[0xA3; 32], true)),
            ],
        );
        assert!(out.iter().all(|b| !b.discont), "no break");
        let ts: Vec<u8> = out.iter().flat_map(|b| b.ts.clone()).collect();
        assert!(
            ts.as_chunks::<188>()
                .0
                .iter()
                .all(|p| !(p[3] & 0x20 != 0 && p[4] > 0 && p[5] & 0x80 != 0)),
            "no discontinuity indicator"
        );
    }

    /// A buffer's PTS is its first access unit's. It used to be the *next*
    /// interval's target, one interval late.
    #[test]
    fn a_buffer_is_stamped_with_its_first_access_unit() {
        let (mut mux, video, _) = av_element();
        let out = run(
            &mut mux,
            (0..5)
                .map(|i| (video, frame(1000 + i * 40, &SLICE, false)))
                .collect(),
        );
        let pts: Vec<_> = out.iter().map(|b| b.pts.millis()).collect();
        assert_eq!(pts, [1000, 1040, 1080, 1120, 1160]);
    }

    /// Frames further apart than the sync interval. The target used to stall
    /// on the first empty interval and never move again, so a 10 fps stream
    /// produced one buffer and then nothing until `flush`.
    #[test]
    fn a_slow_stream_is_not_held_until_flush() {
        let (mut mux, video, _) = av_element();
        let mut live = 0;
        for i in 0..20u64 {
            let buffer = frame(i * 100, &SLICE, false);
            if mux.mux(MuxerInput::new(video, buffer)).unwrap().is_some() {
                live += 1;
            }
        }
        assert_eq!(live, 20, "every frame leaves as it arrives");
        assert!(Muxer::flush(&mut mux).unwrap().is_none());
    }

    /// A gap of hours is one step, not a walk of 40 ms intervals.
    #[test]
    fn a_long_gap_is_crossed_in_one_step() {
        let (mut mux, video, _) = av_element();
        let hours = 3 * 3600 * 1000;
        let out = run(
            &mut mux,
            vec![
                (video, frame(0, &IDR, true)),
                (video, frame(hours, &IDR, true)),
                (video, frame(hours + 40, &SLICE, false)),
            ],
        );
        assert_eq!(out.len(), 3);
    }

    /// A reordered stream is muxed in decode order. The B-frame presents
    /// before the P-frame it references and is decoded after it; sorted by
    /// PTS — which is what this did — it left the muxer ahead of its own
    /// reference.
    #[test]
    fn reordered_video_is_muxed_in_decode_order() {
        let (mut mux, video, audio) = av_element();
        let reordered = |pts_ms: u64, dts_ms: u64, tag: u8| {
            let mut buffer = frame(pts_ms, &[0, 0, 0, 1, 0x41, tag], false);
            buffer.metadata_mut().dts = ClockTime::from_millis(dts_ms);
            buffer
        };
        // Decode order: I, P, b, B — with the two Bs presenting before the P.
        // The first frame's DTS is zero, which reads as "none stated": the
        // order must not depend on it. Everything is queued before anything
        // is pulled, so it is muxed in one round, with audio to interleave.
        for buffer in [
            reordered(80, 0, b'I'),
            reordered(200, 40, b'P'),
            reordered(120, 80, b'b'),
            reordered(160, 120, b'B'),
        ] {
            mux.push(MuxerInput::new(video, buffer)).unwrap();
        }
        for pts in [0u64, 60, 130, 190] {
            mux.push(MuxerInput::new(audio, frame(pts, &[0xA0; 16], true)))
                .unwrap();
        }
        let out: Vec<Out> = mux
            .flush_all()
            .unwrap()
            .into_iter()
            .map(Out::from)
            .collect();

        // The sixth byte of each video access unit, in the order the PES
        // packets were written.
        let starts = |pid: u16| {
            out.iter()
                .flat_map(|b| b.ts.as_chunks::<188>().0)
                .filter(move |p| pid_of(*p) == pid && p[1] & 0x40 != 0)
        };
        let tags: Vec<u8> = starts(256)
            .map(|p| {
                let field = if p[3] & 0x20 != 0 {
                    1 + p[4] as usize
                } else {
                    0
                };
                let payload = &p[4 + field..];
                payload[9 + payload[8] as usize + 5]
            })
            .collect();
        assert_eq!(
            tags,
            [b'I', b'P', b'b', b'B'],
            "decode order, not presentation order"
        );
        // Audio interleaves by time around them: nothing was lost.
        assert_eq!(starts(257).count(), 4);
    }

    /// With no video track there are no keyframes; the sync point follows the
    /// tables instead, so an audio-only segmenter has something to cut on
    /// when `psi_interval` asks for repeats.
    #[test]
    fn an_audio_only_program_marks_the_buffers_that_carry_tables() {
        let config = TsMuxConfig::new()
            .add_track(
                TsMuxTrack::new(257, TsMuxStreamType::AacAdts)
                    .audio()
                    .with_aac_config(aac_config())
                    .with_pcr(),
            )
            .psi_interval(10);
        let mut mux = TsMuxElement::new(config).unwrap();
        let audio = mux.inputs()[0].0;
        let out = run(
            &mut mux,
            (0..40)
                .map(|i| (audio, frame(i * 21, &[0xA0; 32], true)))
                .collect(),
        );
        let marked = out.iter().filter(|b| b.sync_point).count();
        assert!(
            (3..out.len()).contains(&marked),
            "some buffers carry tables and some do not: {marked} of {}",
            out.len()
        );
        for buffer in &out {
            let leads_with_pat = pid_of(&buffer.ts[..188]) == 0;
            assert_eq!(buffer.sync_point, leads_with_pat);
        }
    }

    /// The packets go straight into arena slots now (#381), so finished
    /// output holds slots while it waits — and a consumer that holds every
    /// slot leaves none to mux into. That must cost nothing but time: the
    /// inputs wait unmuxed, with the stream's counters where they were, and
    /// the stream that comes out in the end is the one an unhurried muxer
    /// writes.
    #[test]
    fn a_full_arena_delays_the_stream_and_changes_nothing_in_it() {
        fn run(budget: OutputBudget, hold: bool) -> (Vec<u8>, usize) {
            let config =
                TsMuxConfig::new().add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video());
            let mut mux = TsMuxElement::new(config).unwrap();
            mux.set_output_budget(budget);
            let pad = mux.inputs()[0].0;

            let mut stream = Vec::new();
            let mut kept: Vec<Buffer> = Vec::new();
            let mut refused = 0;
            let mut take = |output: Result<Option<Buffer>>, kept: &mut Vec<Buffer>| match output {
                Ok(Some(buffer)) if hold => kept.push(buffer),
                Ok(Some(buffer)) => stream.extend_from_slice(buffer.as_bytes()),
                Ok(None) => {}
                Err(Error::PoolExhausted) => {
                    assert!(hold, "nothing was held: there is always a slot");
                    refused += 1;
                    // The consumer lets go; nothing was lost meanwhile.
                    for buffer in kept.drain(..) {
                        stream.extend_from_slice(buffer.as_bytes());
                    }
                }
                Err(e) => panic!("{e}"),
            };
            for n in 0..40u64 {
                let mut unit = make_buffer(n * 40, &[0, 0, 0, 1, 0x41, n as u8, 0x80, 0x81]);
                if n % 10 == 0 {
                    unit.metadata_mut().flags |= crate::metadata::BufferFlags::SYNC_POINT;
                }
                take(mux.mux(MuxerInput::new(pad, unit)), &mut kept);
            }
            loop {
                match Muxer::flush(&mut mux) {
                    Ok(None) => break,
                    output => take(output, &mut kept),
                }
            }
            for buffer in kept.drain(..) {
                stream.extend_from_slice(buffer.as_bytes());
            }
            (stream, refused)
        }

        let (unhurried, _) = run(OutputBudget::new(64, 4), false);
        let (starved, refused) = run(OutputBudget::new(1, 1), true);
        assert!(refused > 3, "the arena ran out {refused} time(s)");
        assert!(unhurried.len() > 40 * 188);
        assert_eq!(starved, unhurried);
    }
}
