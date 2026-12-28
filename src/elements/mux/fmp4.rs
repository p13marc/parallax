//! Fragmented MP4, muxed: access units in, an init segment and fragments out
//! (#353).
//!
//! See [`FMp4Mux`].

use std::time::Duration;

use parallax_media::fmp4_mux::{FMp4TrackKind, FMp4Writer};
use parallax_media::output::UnitStore;

pub use parallax_media::fmp4_mux::FMp4MuxStats;

use crate::buffer::Buffer;
use crate::codec::adts::AdtsConfig;
use crate::element::{Muxer, MuxerInput, PadAddedCallback, PadId};
use crate::error::Result;
use crate::format::{AudioCodec, Caps, MediaFormat, VideoCodec};
use crate::memory::{ArenaProfile, ArenaStore, OutputBudget, SharedSlotRef, defaults};

/// How [`FMp4Mux`]'s arena is sized and named.
#[derive(Debug, Clone, Copy, Default)]
pub struct FMp4MuxProfile;

impl ArenaProfile for FMp4MuxProfile {
    const NAME: &'static str = "fmp4mux";
    const SLOTS: usize = defaults::MIN_OUTPUT_SLOT_COUNT;
    // No floor: `ArenaStore` grows a slot to the run it is asked for, and a
    // fragment is as large as what it holds — megabytes for a second of
    // video. Growth is what sizes the slots, not this.
    const MIN_SLOT_SIZE: usize = 0;
}

/// [`ArenaStore`] for a writer: what cannot wait gets an arena of its own.
///
/// A fragment not written at the end of the stream is lost, and the init
/// segment holds everything back, so for those the writer asks
/// [`UnitStore::acquire_now`] — and one arena more is the lesser cost, as
/// in `Mp4MuxTransform::flush`.
#[derive(Default)]
struct MuxStore(ArenaStore<FMp4MuxProfile>);

impl UnitStore for MuxStore {
    type Slot = SharedSlotRef;
    type Run = <ArenaStore<FMp4MuxProfile> as UnitStore>::Run;
    type Unit = Buffer;

    fn acquire(&mut self, len: usize) -> Result<Option<SharedSlotRef>> {
        self.0.acquire(len)
    }

    fn acquire_now(&mut self, len: usize) -> Result<SharedSlotRef> {
        if let Some(slot) = self.0.acquire(len)? {
            return Ok(slot);
        }
        crate::memory::SharedArena::new(len, 1)?
            .acquire()
            .ok_or(crate::error::Error::PoolExhausted)
    }

    fn bytes(slot: &mut SharedSlotRef) -> &mut [u8] {
        ArenaStore::<FMp4MuxProfile>::bytes(slot)
    }

    fn seal(&mut self, slot: SharedSlotRef, len: usize) -> Self::Run {
        self.0.seal(slot, len)
    }

    fn unit(
        &mut self,
        run: &Self::Run,
        start: usize,
        len: usize,
        metadata: crate::metadata::Metadata,
    ) -> Buffer {
        self.0.unit(run, start, len, metadata)
    }
}

/// Fragmented MP4 muxer: an init segment, then `moof` + `mdat` fragments (#353).
///
/// The writing side of [`FMp4Demux`]. [`Mp4MuxTransform`] holds the whole
/// stream and writes one file at the end — the shape a download wants. A
/// stream wants the other one: an **init segment** (`ftyp` + a `moov` whose
/// sample tables are empty, with an `mvex` saying the samples are in
/// fragments) as soon as the tracks are known, then a **fragment** (`moof` +
/// `mdat`) every so often, each playable as soon as it arrives. It is what
/// [`DashSink`] writes to disk and what an HLS fMP4 variant serves.
///
/// [`FMp4Mux`] is a [`Muxer`] with a pad per track — `video_0` (H.264) and
/// `audio_0` (AAC), the names `TsMuxElement` gives the same tracks, so a
/// graph changes container by changing that one element. Its first buffer is
/// the init segment, flagged `HEADER`; each one after is a fragment, flagged
/// `SYNC_POINT` when it opens with a keyframe — which, with a video track, is
/// every one.
///
/// # When a fragment ends
///
/// At a video keyframe, once the fragment holds at least
/// [`with_fragment_duration`](FMp4Mux::with_fragment_duration) of video (one
/// second by default: with the usual GOP of a second or two, a fragment per
/// keyframe). Without video, or once the video pad has ended and the audio
/// has got as far, as soon as the audio reaches that duration.
///
/// A sample's duration is the next sample's decode time minus its own, so
/// each track keeps its newest sample back until the next one arrives — the
/// one after a fragment's end opens the next fragment. That is why a
/// fragment's timing is exact without any sample stating a duration, and
/// why a track's very last sample is the only one whose duration is taken
/// on trust (its `Metadata::duration`, else its predecessor's).
///
/// # A stream that states no decode times
///
/// Matroska stores presentation times only. An H.264 stream read from it
/// whose SPS says how deep it reorders is given decode times as `Mp4Mux`
/// gives them, by ffmpeg's rule (#650). Its first frames decode before the
/// first one is shown, so the track's timeline is moved on by that lead-in,
/// and the init segment carries an edit list that takes it back off: each
/// frame is presented at its own time (#780; measured with ffmpeg and with
/// Firefox's MSE).
///
/// # First decode times a demuxer clamped at zero
///
/// A reordered stream decodes its first frames before it shows the first,
/// and a demuxer that counts from zero clamps their decode times there:
/// `Mp4Demux` reads an x264 MP4 with B-frames so, and [`FMp4Demux`] reads
/// back a track shifted as above so. Their first samples state one decode
/// time, and each but the last would last nothing. They are given back as
/// `Mp4Mux` gives them back (#716, #886): a run of the track's first samples
/// that state the first one's decode time, each after the first shown later
/// than it, at most [`MAX_TIED_RUN`](parallax_media::reorder::MAX_TIED_RUN)
/// (the frames a decoder may hold back and one more),
/// is decoded back from the first decode time that advances, each its
/// stated duration before the next. The track's timeline is moved on by
/// the earliest, which is before zero, and the init segment's edit list
/// takes it back off, as for a derived track. A tie that gives back no
/// lead-in — every frame shown at the time it is decoded, as from a
/// producer that stamps nothing, or a longer run — is written as stated,
/// a sample of no duration, as before.
///
/// # The init segment waits for every track
///
/// The `moov` describes every track — the H.264 parameter sets and picture
/// size, the AAC configuration — so it goes out once each declared track
/// has said what it is: the video at its first keyframe (anything before one
/// is dropped and counted; a stream cannot start mid-GOP), the audio at its
/// first ADTS frame or at construction ([`with_audio`](FMp4Mux::with_audio)
/// with a configuration, for raw AAC — which states nothing about itself).
/// A declared track that ends without having said, or stays silent while
/// ten seconds of the others go by, is left out of the init segment, with a
/// warning, rather than holding the stream back for good. A video track
/// that states its decode times holds it back until its edit is known
/// (above): to its second sample, or past a tied run at its start — at most
/// 17 samples — or to the end of the track. Nothing is cut meanwhile: no
/// fragment ends before the video's second sample. One that states none —
/// an encoder's, which decodes each frame when it is shown — has no edit to
/// wait for, and does not hold it back.
///
/// # Bytes
///
/// The writing is `parallax_media`'s [`FMp4Writer`] (#448), which knows
/// nothing of arenas; this element gives it one.
///
/// A fragment's samples are copied into a staging buffer per track as they
/// arrive and into an arena slot when the fragment ends. Holding the input
/// buffers instead would save the first copy and pin the encoder's arena for
/// a whole GOP, which is far more slots than the executor sized it for. The
/// staging buffers keep their capacity, so a steady stream asks the heap for
/// nothing. H.264 is written as the `avcC` record says — length-prefixed,
/// with the parameter sets that record already holds left out of the
/// samples; parameter sets that *differ* from it stay in band, where a
/// decoder can still find them.
///
/// # Not here
///
/// HEVC, AV1, Opus; more than one track of a kind; a timeline that goes
/// backwards (a `DISCONT` that restarts the clock) — a track's decode time
/// in a fragmented MP4 only moves forward, so that is an error; a `sidx`
/// index.
///
/// [`FMp4Demux`]: crate::elements::FMp4Demux
/// [`Mp4MuxTransform`]: super::Mp4MuxTransform
/// [`Muxer`]: crate::element::Muxer
/// [`DashSink`]: crate::elements::streaming::DashSink
///
/// ```rust,ignore
/// use parallax::elements::mux::FMp4Mux;
///
/// let mux = pipeline.add_muxer("mux", FMp4Mux::new().with_video().with_audio(None));
/// pipeline.link_pads(enc, "src", mux, "video_0")?;
/// pipeline.link_pads(aenc, "src", mux, "audio_0")?;
/// pipeline.link(mux, dash)?;
/// ```
pub struct FMp4Mux {
    writer: FMp4Writer<MuxStore>,
    inputs: Vec<(PadId, Caps)>,
}

impl Default for FMp4Mux {
    fn default() -> Self {
        Self::new()
    }
}

impl FMp4Mux {
    /// A muxer with no tracks yet: declare them with [`with_video`] and
    /// [`with_audio`].
    ///
    /// [`with_video`]: Self::with_video
    /// [`with_audio`]: Self::with_audio
    pub fn new() -> Self {
        Self {
            writer: FMp4Writer::new(MuxStore::default()),
            inputs: Vec::new(),
        }
    }

    /// An H.264 track, on pad `video_0`. Its parameter sets come from its
    /// first keyframe, its picture size from that buffer's
    /// `Metadata::coded_video_dims` — what every encoder and container
    /// demuxer in the tree stamps.
    pub fn with_video(mut self) -> Self {
        self.writer = self.writer.with_video();
        self.pads()
    }

    /// An AAC track, on pad `audio_0`.
    ///
    /// ADTS describes itself, so `None` is enough for it
    /// (`AacEncoder::adts()`, a transport stream's audio). Raw access units
    /// (`AacEncoder::new`, an MP4 or Matroska track) do not: give their
    /// configuration — a raw unit arriving with none is an error that says
    /// so.
    pub fn with_audio(mut self, config: Option<AdtsConfig>) -> Self {
        self.writer = self.writer.with_audio(config);
        self.pads()
    }

    /// One input pad per track the writer accepted, in track order.
    fn pads(mut self) -> Self {
        self.inputs = self
            .writer
            .tracks()
            .enumerate()
            .map(|(n, kind)| {
                let format = match kind {
                    FMp4TrackKind::Video => MediaFormat::Video(VideoCodec::H264),
                    FMp4TrackKind::Audio => MediaFormat::Audio(AudioCodec::Aac),
                };
                (PadId(n as u32), Caps::new(format))
            })
            .collect();
        self
    }

    /// How much video a fragment holds before the next keyframe ends it —
    /// or audio, with no video. One second by default.
    pub fn with_fragment_duration(mut self, duration: Duration) -> Self {
        self.writer = self.writer.with_fragment_duration(duration);
        self
    }

    /// Counters.
    pub fn stats(&self) -> &FMp4MuxStats {
        self.writer.stats()
    }
}

impl Muxer for FMp4Mux {
    fn mux(&mut self, input: MuxerInput) -> Result<Option<Buffer>> {
        self.writer.push(
            input.pad.0 as usize,
            input.buffer.as_bytes(),
            input.buffer.metadata(),
        )?;
        Ok(self.writer.pop())
    }

    fn name(&self) -> &str {
        "FMp4Mux"
    }

    fn inputs(&self) -> &[(PadId, Caps)] {
        &self.inputs
    }

    /// Nothing to report: the pads are the ones declared at construction
    /// (`with_video`, `with_audio`), and none is ever added after.
    fn on_pad_added(&mut self, _callback: PadAddedCallback) {}

    fn pad_name(&self, pad: PadId) -> String {
        match self.writer.tracks().nth(pad.0 as usize) {
            Some(FMp4TrackKind::Video) => "video_0".into(),
            Some(FMp4TrackKind::Audio) => "audio_0".into(),
            None => format!("sink_{}", pad.0),
        }
    }

    fn input_ended(&mut self, pad: PadId) {
        self.writer.end_track(pad.0 as usize);
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.writer.store_mut().0.set_budget(budget);
    }

    /// Called until it answers `None`: the init segment, if it had not gone
    /// out, then what is left — a fragment that found no slot, then the
    /// last.
    fn flush(&mut self) -> Result<Option<Buffer>> {
        self.writer.finish()?;
        Ok(self.writer.pop())
    }
}

impl std::fmt::Debug for FMp4Mux {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FMp4Mux")
            .field("writer", &self.writer)
            .finish()
    }
}
