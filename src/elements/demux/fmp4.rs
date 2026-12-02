//! Fragmented MP4 (CMAF), fed: bytes in, access units out.
//!
//! [`Mp4Demux`] reads a *file*: one `moov` with every sample in its tables,
//! and a reader to seek in. Streaming MP4 is the other shape — an **init
//! segment** (`ftyp` + a `moov` whose tables are empty) that says what the
//! tracks are, then any number of **fragments**, each a `moof` that lists a
//! few samples and an `mdat` that holds them. It is what HLS serves when it
//! does not serve MPEG-TS, what every DASH stream is, and what a low-latency
//! part is.
//!
//! [`FMp4Demux`] is a *fed* demuxer, the counterpart of [`TsDemuxElement`]:
//! it is handed the bytes in whatever pieces the source cut them into, finds
//! the boxes, and emits one buffer per sample on its `video` and `audio`
//! pads — H.264 and HEVC as Annex-B with their parameter sets in band on
//! keyframes, everything else as stored, each stamped the way [`Mp4Demux`]
//! stamps the same track in a file. The init segment is read *by*
//! `Mp4Demux`, so a track means the same thing in both.
//!
//! # What it holds
//!
//! One fragment. A `moof` says where its samples are in the `mdat` behind
//! it, and tracks are stored one after the other there — all of the
//! fragment's video, then all of its audio. Emitted in that order, a
//! two-second fragment is two seconds of picture ahead of any sound, and a
//! pipeline whose branches wait on each other stalls on it. So a fragment is
//! emitted when it is whole, with its tracks interleaved by decode time.
//! With the short fragments low latency uses, that is little; with one
//! fragment per segment, it is one segment.
//!
//! # Time
//!
//! A sample's decode time is the fragment's `tfdt` plus the durations before
//! it; its presentation time adds the composition offset; both come back by
//! the track's edit list, as in a file. What that number is counted *from*
//! is the encoder's business — see `SegmentEvent::position` for how a
//! pipeline's position is kept apart from it.
//!
//! A `DISCONT` on the input is a new timeline: what was half-read is
//! dropped, the first sample out on each pad is flagged, and a segment that
//! re-anchors the pads at the new first timestamp is staged for the
//! executor — the same contract as [`TsDemuxElement`].
//!
//! # What it does not do
//!
//! Seek by itself (a fragmented *file* has an index in `sidx`/`mfra`; this
//! reads neither — behind a source that seeks in time it passes the seek
//! on), encrypted samples (`senc`/`pssh` are skipped, and the samples would
//! not decode), or more than one video and one audio track.
//!
//! [`TsDemuxElement`]: super::TsDemuxElement

use std::collections::HashMap;
use std::io::Cursor;

use super::mp4::{Mp4Demux, Mp4Track, Mp4TrackType, sample_times_ns};
use crate::buffer::{Buffer, MemoryHandle};
use crate::codec::annexb;
use crate::element::{Demuxer, PadAddedCallback, PadId, RoutedOutput};
use crate::error::{Error, Result};
use crate::event::{
    Event, EventResult, SeekEvent, SeekFlags, SeekType, SegmentEvent, SegmentFormat,
};
use crate::format::Caps;
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::{BufferFlags, Metadata};

const VIDEO: PadId = PadId(0);
const AUDIO: PadId = PadId(1);

/// The largest box this will wait for. A fragment is a few megabytes at the
/// outside; a box that claims more is either a progressive file's `mdat`
/// (handled separately) or not a box.
const MAX_BOX: u64 = 256 * 1024 * 1024;

/// What an input that begins with no `ftyp` is given in its place: the mp4
/// reader will not start without one, and nothing downstream reads it.
const DEFAULT_FTYP: [u8; 16] = *b"\0\0\0\x10ftypisom\0\0\0\0";

/// The most samples one `moof` may list. A two-second fragment has a couple
/// of hundred; a whole film written as one fragment has a few hundred
/// thousand. Past this, a count is a number off the network and not a
/// fragment — a run can state four billion samples in twelve bytes.
const MAX_FRAGMENT_SAMPLES: usize = 1 << 19;

/// `sample_is_non_sync_sample`, in a sample's flags (ISO 14496-12 §8.8.3.1).
const NON_SYNC: u32 = 0x0001_0000;

/// A box header.
struct BoxHead {
    kind: [u8; 4],
    /// Length of the header itself: 8, or 16 with a 64-bit size.
    header: usize,
    /// Length of the whole box, header included.
    size: u64,
}

/// The box at the front of `data`. `Ok(None)`: not enough of it has arrived
/// to say.
fn box_head(data: &[u8]) -> Result<Option<BoxHead>> {
    if data.len() < 8 {
        return Ok(None);
    }
    let kind = [data[4], data[5], data[6], data[7]];
    let (header, size) = match u32::from_be_bytes([data[0], data[1], data[2], data[3]]) {
        1 => {
            if data.len() < 16 {
                return Ok(None);
            }
            let mut wide = [0u8; 8];
            wide.copy_from_slice(&data[8..16]);
            (16, u64::from_be_bytes(wide))
        }
        // "To the end of the file" — and a stream has no end to run to.
        0 => {
            return Err(Error::Element(format!(
                "fmp4demux: a '{}' box that runs to the end of the file cannot be read from a stream",
                String::from_utf8_lossy(&kind)
            )));
        }
        n => (8, u64::from(n)),
    };
    // Four printable characters: every box type there is, and what a stream
    // that has lost its place almost never shows by accident.
    let printable = kind.iter().all(|b| b.is_ascii_graphic() || *b == b' ');
    if size < header as u64 || !printable {
        return Err(Error::Element(
            "fmp4demux: the stream is not at a box boundary".into(),
        ));
    }
    Ok(Some(BoxHead { kind, header, size }))
}

/// Call `each` with every child box of `payload`: its type and its own
/// payload. Stops at the first that does not fit — a truncated container
/// yields the children that were whole.
fn children<'a>(mut payload: &'a [u8], mut each: impl FnMut(&[u8; 4], &'a [u8])) {
    while let Ok(Some(head)) = box_head(payload) {
        let Ok(size) = usize::try_from(head.size) else {
            return;
        };
        if size > payload.len() {
            return;
        }
        each(&head.kind, &payload[head.header..size]);
        payload = &payload[size..];
    }
}

/// Big-endian fields off the front of a box payload.
struct Fields<'a>(&'a [u8]);

impl Fields<'_> {
    fn u32(&mut self) -> Option<u32> {
        let (head, rest) = self.0.split_first_chunk::<4>()?;
        self.0 = rest;
        Some(u32::from_be_bytes(*head))
    }

    fn u64(&mut self) -> Option<u64> {
        let (head, rest) = self.0.split_first_chunk::<8>()?;
        self.0 = rest;
        Some(u64::from_be_bytes(*head))
    }

    /// A full box's version and 24 bits of flags.
    fn version_flags(&mut self) -> Option<(u8, u32)> {
        let word = self.u32()?;
        Some(((word >> 24) as u8, word & 0x00FF_FFFF))
    }
}

/// A track's defaults for what a fragment leaves unsaid (`trex`).
#[derive(Clone, Copy, Default)]
struct Defaults {
    duration: u32,
    size: u32,
    flags: u32,
}

/// What the init segment said.
struct Init {
    /// The init segment as `Mp4Demux` reads it: the tracks, their decoder
    /// configuration, their edit lists.
    tracks: Mp4Demux<Cursor<Vec<u8>>>,
    video: Option<u32>,
    audio: Option<u32>,
    defaults: HashMap<u32, Defaults>,
}

impl Init {
    fn read(ftyp: &[u8], moov: &[u8]) -> Result<Self> {
        let ftyp: &[u8] = if ftyp.is_empty() { &DEFAULT_FTYP } else { ftyp };
        let mut file = Vec::with_capacity(ftyp.len() + moov.len());
        file.extend_from_slice(ftyp);
        file.extend_from_slice(moov);
        let size = file.len() as u64;
        let tracks = Mp4Demux::new(Cursor::new(file), size)?;
        let first = |kind: Mp4TrackType| {
            tracks
                .tracks()
                .iter()
                .find(|t| t.track_type == kind)
                .map(|t| t.id)
        };

        let mut defaults = HashMap::new();
        if let Ok(Some(head)) = box_head(moov) {
            children(&moov[head.header..], |kind, mvex| {
                if kind != b"mvex" {
                    return;
                }
                children(mvex, |kind, trex| {
                    if kind != b"trex" {
                        return;
                    }
                    let mut f = Fields(trex);
                    let parsed = (|| {
                        f.version_flags()?;
                        let track = f.u32()?;
                        let _description = f.u32()?;
                        Some((
                            track,
                            Defaults {
                                duration: f.u32()?,
                                size: f.u32()?,
                                flags: f.u32()?,
                            },
                        ))
                    })();
                    if let Some((track, values)) = parsed {
                        defaults.insert(track, values);
                    }
                });
            });
        }

        Ok(Self {
            video: first(Mp4TrackType::Video),
            audio: first(Mp4TrackType::Audio),
            tracks,
            defaults,
        })
    }

    fn pad_of(&self, track: u32) -> Option<PadId> {
        if self.video == Some(track) {
            Some(VIDEO)
        } else if self.audio == Some(track) {
            Some(AUDIO)
        } else {
            None
        }
    }
}

/// One sample a `moof` lists.
#[derive(Debug, Clone, Copy, PartialEq)]
struct SampleRef {
    track: u32,
    /// Where its bytes are, counted from the start of the stream.
    offset: u64,
    size: u32,
    /// Decode time, in the track's ticks.
    decode: u64,
    /// Composition offset: presentation − decode.
    composition: i32,
    duration: u32,
    sync: bool,
}

/// `tfhd`: which track a fragment's run belongs to, and its defaults.
#[derive(Default)]
struct TrackFragment {
    track: u32,
    base_data_offset: Option<u64>,
    duration: Option<u32>,
    size: Option<u32>,
    flags: Option<u32>,
    base_is_moof: bool,
}

fn read_tfhd(payload: &[u8]) -> Option<TrackFragment> {
    let mut f = Fields(payload);
    let (_, flags) = f.version_flags()?;
    let mut header = TrackFragment {
        track: f.u32()?,
        base_is_moof: flags & 0x02_0000 != 0,
        ..Default::default()
    };
    if flags & 0x01 != 0 {
        header.base_data_offset = Some(f.u64()?);
    }
    if flags & 0x02 != 0 {
        let _description = f.u32()?;
    }
    if flags & 0x08 != 0 {
        header.duration = Some(f.u32()?);
    }
    if flags & 0x10 != 0 {
        header.size = Some(f.u32()?);
    }
    if flags & 0x20 != 0 {
        header.flags = Some(f.u32()?);
    }
    Some(header)
}

fn read_tfdt(payload: &[u8]) -> Option<u64> {
    let mut f = Fields(payload);
    let (version, _) = f.version_flags()?;
    if version == 0 {
        f.u32().map(u64::from)
    } else {
        f.u64()
    }
}

/// The samples a `moof` lists, in the order it lists them.
///
/// `moof_start` is where the box begins in the stream: sample positions are
/// relative to it in every CMAF fragment (`default-base-is-moof`). The
/// older form states a position in the *file* (`base-data-offset`), and a
/// stream of segments is many files end to end — so that one is counted
/// from `resource_start`, where the file this fragment is in began. A track
/// with no `tfdt` carries on from where its last fragment ended
/// (`next_decode`).
///
/// Every number in here came off the network. None of them is trusted to
/// be small, or to add up.
fn read_moof(
    payload: &[u8],
    moof_start: u64,
    resource_start: u64,
    init: &Init,
    next_decode: &mut HashMap<u32, u64>,
    mut samples: Vec<SampleRef>,
) -> Vec<SampleRef> {
    // The caller's list, emptied: a stream is thousands of fragments, and
    // the list one of them needs is the list the next one needs.
    samples.clear();
    // Where the previous track fragment's data ended: the base for one that
    // names none of its own.
    let mut previous_end: Option<u64> = None;

    children(payload, |kind, traf| {
        if kind != b"traf" {
            return;
        }
        let mut header = None;
        let mut base_decode = None;
        let mut runs = smallvec::SmallVec::<[&[u8]; 4]>::new();
        children(traf, |kind, payload| match kind {
            b"tfhd" => header = read_tfhd(payload),
            b"tfdt" => base_decode = read_tfdt(payload),
            b"trun" => runs.push(payload),
            _ => {}
        });
        let Some(header) = header else {
            return;
        };
        let defaults = init
            .defaults
            .get(&header.track)
            .copied()
            .unwrap_or_default();
        let base = match (header.base_data_offset, previous_end) {
            (Some(offset), _) => resource_start.saturating_add(offset),
            (None, Some(end)) if !header.base_is_moof => end,
            _ => moof_start,
        };
        let mut decode =
            base_decode.unwrap_or_else(|| next_decode.get(&header.track).copied().unwrap_or(0));
        let mut offset = base;

        for run in runs {
            let mut f = Fields(run);
            let Some((version, flags)) = f.version_flags() else {
                continue;
            };
            let Some(count) = f.u32() else {
                continue;
            };
            if flags & 0x01 != 0 {
                let Some(data_offset) = f.u32() else {
                    continue;
                };
                offset = base.wrapping_add_signed(i64::from(data_offset as i32));
            }
            let first_flags = if flags & 0x04 != 0 { f.u32() } else { None };
            // A count the box cannot hold is a corrupt box — and a run
            // whose samples all take the defaults holds nothing per sample,
            // so the box's size bounds nothing: the fragment's own ceiling
            // does. Either way, not a reason to reserve room for four
            // billion samples.
            let per_sample = (flags >> 8 & 0x0F).count_ones() as usize * 4;
            let room = MAX_FRAGMENT_SAMPLES.saturating_sub(samples.len());
            let fits = match per_sample {
                0 => room,
                n => room.min(f.0.len() / n),
            };
            if count as usize > fits {
                tracing::warn!(
                    "fmp4demux: a run claims {count} samples in {} bytes — skipped",
                    f.0.len()
                );
                continue;
            }
            for index in 0..count {
                let field = |on: u32, f: &mut Fields<'_>| {
                    if flags & on != 0 { f.u32() } else { None }
                };
                let duration = field(0x100, &mut f)
                    .or(header.duration)
                    .unwrap_or(defaults.duration);
                let size = field(0x200, &mut f)
                    .or(header.size)
                    .unwrap_or(defaults.size);
                let sample_flags = field(0x400, &mut f)
                    .or(first_flags.filter(|_| index == 0))
                    .or(header.flags)
                    .unwrap_or(defaults.flags);
                // Unsigned in version 0, signed from version 1 — and written
                // signed by encoders that say version 0, so read it signed.
                let _ = version;
                let composition = field(0x800, &mut f).map_or(0, |raw| raw as i32);
                samples.push(SampleRef {
                    track: header.track,
                    offset,
                    size,
                    decode,
                    composition,
                    duration,
                    sync: sample_flags & NON_SYNC == 0,
                });
                offset = offset.saturating_add(u64::from(size));
                decode = decode.saturating_add(u64::from(duration));
            }
        }
        previous_end = Some(offset);
        next_decode.insert(header.track, decode);
    });
    samples
}

/// A sample on its way out of a fragment: when it decodes and where it
/// stood in the fragment's list (together, the order it leaves in), its
/// pad, its times, its track's timescale, and where it is.
type Timed = (u64, usize, PadId, Option<(u64, u64)>, u32, SampleRef);

/// A sample copied out of its fragment, waiting for an arena slot.
struct Staged {
    pad: PadId,
    start: usize,
    len: usize,
    metadata: Metadata,
}

/// Counters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FMp4DemuxStats {
    /// Init segments read.
    pub init_segments: u64,
    /// Fragments (`moof` + `mdat`) read.
    pub fragments: u64,
    /// Samples emitted on the video pad.
    pub video_samples: u64,
    /// Samples emitted on the audio pad.
    pub audio_samples: u64,
    /// Samples a fragment listed that could not be emitted: outside its
    /// `mdat`, or not what its track's configuration says it is.
    pub bad_samples: u64,
}

/// A fed demuxer for fragmented MP4. See the module docs.
pub struct FMp4Demux {
    name: String,
    /// Bytes not yet made into boxes.
    pending: Vec<u8>,
    /// Where `pending[0]` is in the stream.
    base: u64,
    /// Bytes of a box still to throw away as they arrive.
    skip: u64,
    /// The stream is not at a box boundary: wait for something that is.
    lost: bool,
    /// Where the file the stream is in began — a segment is a file, and a
    /// stream is many of them end to end. `None` until the next box says:
    /// after a break, the first box is the top of one.
    resource: Option<u64>,
    ftyp: Vec<u8>,
    init: Option<Init>,
    /// A `moof`'s samples, waiting for the `mdat` behind it.
    fragment: Option<Vec<SampleRef>>,
    /// The last fragment's list, for the next to be read into.
    spare: Vec<SampleRef>,
    /// A fragment's samples in the order they leave: [`Self::stage`]'s
    /// working list, kept between fragments.
    timed: Vec<Timed>,
    next_decode: HashMap<u32, u64>,
    /// One call's samples, back to back, and where each is.
    staging: Vec<u8>,
    staged: Vec<Staged>,
    output: OutputArena,
    outputs: Vec<(PadId, Caps)>,
    /// The next sample out on each pad starts a timeline.
    discont: [bool; 2],
    /// A new timeline began: its first batch wants a segment.
    reanchor: bool,
    /// Something has been routed since the last flush.
    started: bool,
    staged_down: Option<Event>,
    /// What the source counts in, from its segments.
    source_axis: Option<SegmentFormat>,
    stats: FMp4DemuxStats,
    warned_unfragmented: bool,
    held_back: u64,
    /// Emit the audio track. Off for a graph with nothing to play it
    /// through: an unlinked pad would have every sample dropped into it.
    audio: bool,
}

impl Default for FMp4Demux {
    fn default() -> Self {
        Self::new()
    }
}

impl FMp4Demux {
    /// A demuxer that has seen nothing yet.
    pub fn new() -> Self {
        Self {
            name: "fmp4demux".into(),
            pending: Vec::new(),
            base: 0,
            skip: 0,
            lost: false,
            resource: None,
            ftyp: Vec::new(),
            init: None,
            fragment: None,
            spare: Vec::new(),
            timed: Vec::new(),
            next_decode: HashMap::new(),
            staging: Vec::new(),
            staged: Vec::new(),
            output: OutputArena::new(defaults::MP4_DEMUX_SLOT_COUNT)
                .with_min_slot_size(defaults::DEMUX_MIN_SLOT_SIZE)
                .grow_to_fit(),
            outputs: vec![(VIDEO, Caps::any()), (AUDIO, Caps::any())],
            discont: [false; 2],
            reanchor: false,
            started: false,
            staged_down: None,
            source_axis: None,
            stats: FMp4DemuxStats::default(),
            warned_unfragmented: false,
            held_back: 0,
            audio: true,
        }
    }

    /// A demuxer with a `video` pad only: the audio track is read past.
    pub fn video_only() -> Self {
        Self {
            outputs: vec![(VIDEO, Caps::any())],
            audio: false,
            ..Self::new()
        }
    }

    /// Name the element.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// The tracks the init segment described. Empty until one has been
    /// read.
    pub fn tracks(&self) -> &[Mp4Track] {
        self.init.as_ref().map_or(&[], |init| init.tracks.tracks())
    }

    /// The track on the `video` pad.
    pub fn video_track(&self) -> Option<&Mp4Track> {
        let init = self.init.as_ref()?;
        init.tracks.track(init.video?)
    }

    /// The track on the `audio` pad.
    pub fn audio_track(&self) -> Option<&Mp4Track> {
        let init = self.init.as_ref()?;
        init.tracks.track(init.audio?)
    }

    /// Counters.
    pub fn stats(&self) -> &FMp4DemuxStats {
        &self.stats
    }

    /// Take in the next bytes of the stream, in pieces of any size, and
    /// return the samples of every fragment they complete.
    pub fn push(&mut self, data: &[u8]) -> Result<RoutedOutput> {
        self.read(data)?;
        Ok(self.take())
    }

    /// What follows does not continue what came before: another timeline,
    /// or the stream taken up somewhere else.
    ///
    /// The half-read box goes, the tracks stay — a discontinuity does not
    /// change what the stream is, and if it does, an init segment says so.
    pub fn discontinuity(&mut self) {
        self.pending.clear();
        self.skip = 0;
        self.lost = false;
        self.resource = None;
        self.fragment = None;
        self.next_decode.clear();
        self.discont = [true; 2];
        self.reanchor = true;
    }

    fn read(&mut self, data: &[u8]) -> Result<()> {
        if self.lost {
            // A source cuts its buffers where segments begin, and a segment
            // begins with one of these: the place to take the stream up.
            let starts = |kind: &[u8; 4]| data.len() >= 8 && &data[4..8] == kind;
            if !(starts(b"styp") || starts(b"moof") || starts(b"ftyp") || starts(b"moov")) {
                return Ok(());
            }
            self.lost = false;
            self.resource = None;
        }
        self.pending.extend_from_slice(data);

        loop {
            if self.skip > 0 {
                let n = self.skip.min(self.pending.len() as u64) as usize;
                self.pending.drain(..n);
                self.base += n as u64;
                self.skip -= n as u64;
                if self.skip > 0 {
                    return Ok(());
                }
            }
            let head = match box_head(&self.pending) {
                Ok(Some(head)) => head,
                Ok(None) => return Ok(()),
                Err(e) => {
                    // Not fatal: a live stream that loses its place for one
                    // segment is one segment short, not over.
                    tracing::warn!("{e} — dropping input until a segment begins");
                    self.pending.clear();
                    self.fragment = None;
                    self.lost = true;
                    return Ok(());
                }
            };
            if &head.kind == b"mdat" && self.fragment.is_none() {
                // Samples nothing describes: an ordinary (progressive) MP4,
                // whose tables are in a `moov` that may not even have come
                // yet. Not held — it can be the whole film.
                if !self.warned_unfragmented {
                    self.warned_unfragmented = true;
                    tracing::warn!(
                        "fmp4demux: an 'mdat' with no 'moof' before it — this is not a \
                         fragmented MP4 (a plain .mp4 file wants Mp4DemuxSource)"
                    );
                }
                self.skip = head.size;
                continue;
            }
            if head.size > MAX_BOX {
                // The same as a header that is not one: this is not where a
                // box begins, whatever the four letters spell.
                tracing::warn!(
                    "fmp4demux: a '{}' box of {} bytes is not something to wait for — \
                     dropping input until a segment begins",
                    String::from_utf8_lossy(&head.kind),
                    head.size
                );
                self.pending.clear();
                self.fragment = None;
                self.lost = true;
                return Ok(());
            }
            if (self.pending.len() as u64) < head.size {
                return Ok(());
            }

            let size = head.size as usize;
            let start = self.base;
            // A file opens with one of these; anything else continues the
            // file the stream was already in.
            if matches!(&head.kind, b"ftyp" | b"styp") {
                self.resource = Some(start);
            }
            let resource = *self.resource.get_or_insert(start);

            // The box is read where it lies. It used to be copied out of
            // `pending` into a `Vec` of its own first — every box, and an
            // `mdat` is the media: the whole stream through the heap once
            // more than it needed (#381). `pending` is set aside while the
            // box is read so that the rest of `self` can be worked on.
            let pending = std::mem::take(&mut self.pending);
            let read = self.read_box(&head, start, resource, &pending[..size]);
            self.pending = pending;
            self.pending.drain(..size);
            self.base += size as u64;
            read?;
        }
    }

    /// Act on one whole box. `start` is where it begins in the stream.
    fn read_box(&mut self, head: &BoxHead, start: u64, resource: u64, boxed: &[u8]) -> Result<()> {
        match &head.kind {
            b"ftyp" => {
                self.ftyp.clear();
                self.ftyp.extend_from_slice(boxed);
            }
            b"moov" => {
                let mut init = Init::read(&self.ftyp, boxed)?;
                if !self.audio {
                    init.audio = None;
                }
                self.init = Some(init);
                self.next_decode.clear();
                self.stats.init_segments += 1;
            }
            b"moof" => match &self.init {
                Some(init) => {
                    // A fragment whose `mdat` never came leaves its list
                    // here; it is as good a list as the spare one.
                    let list = self
                        .fragment
                        .take()
                        .unwrap_or_else(|| std::mem::take(&mut self.spare));
                    self.fragment = Some(read_moof(
                        &boxed[head.header..],
                        start,
                        resource,
                        init,
                        &mut self.next_decode,
                        list,
                    ));
                }
                None => tracing::warn!(
                    "fmp4demux: a fragment before any init segment — it cannot be read"
                ),
            },
            b"mdat" => {
                let samples = self.fragment.take().unwrap_or_default();
                self.stage(&samples, start, boxed);
                self.spare = samples;
                self.stats.fragments += 1;
            }
            // styp, sidx, emsg, prft, free…: nothing a demuxer acts on.
            _ => {}
        }
        Ok(())
    }

    /// Copy a fragment's samples out of its `mdat`, interleaved by decode
    /// time across its tracks.
    fn stage(&mut self, samples: &[SampleRef], mdat_start: u64, mdat: &[u8]) {
        let Self {
            init,
            staging,
            staged,
            timed,
            discont,
            stats,
            ..
        } = self;
        let Some(init) = init.as_ref() else {
            return;
        };

        timed.clear();
        timed.extend(samples.iter().enumerate().filter_map(|(listed, &sample)| {
            let pad = init.pad_of(sample.track)?;
            let timescale = init.tracks.track(sample.track)?.timescale;
            let times = sample_times_ns(
                sample.decode,
                sample.composition,
                init.tracks.edit_shift(sample.track),
                timescale,
            );
            Some((
                times.map_or(0, |t| t.1),
                listed,
                pad,
                times,
                timescale,
                sample,
            ))
        }));
        // By decode time; within a track, and between samples of one
        // instant, the fragment's own order stands. Sorted in place on
        // that pair: a stable sort on the time alone says the same thing
        // and allocates to say it.
        timed.sort_unstable_by_key(|&(decode, listed, ..)| (decode, listed));

        for &(_, _, pad, times, timescale, sample) in timed.iter() {
            let data = sample
                .offset
                .checked_sub(mdat_start)
                .and_then(|at| usize::try_from(at).ok())
                .and_then(|at| mdat.get(at..)?.get(..sample.size as usize));
            let Some(data) = data else {
                stats.bad_samples += 1;
                if stats.bad_samples.is_power_of_two() {
                    tracing::warn!(
                        "fmp4demux: a sample lies outside its fragment's data ({} so far)",
                        stats.bad_samples
                    );
                }
                continue;
            };

            let start = staging.len();
            if let Some(config) = init.tracks.nal_config(sample.track) {
                // Length-prefixed NAL units, parameter sets out of band:
                // Annex-B, with the sets in front of every entry point.
                let Ok(len) = annexb::annex_b_len(data, config.length_size) else {
                    stats.bad_samples += 1;
                    continue;
                };
                if sample.sync {
                    for nal in &config.params {
                        staging.extend_from_slice(&[0, 0, 0, 1]);
                        staging.extend_from_slice(nal);
                    }
                }
                let at = staging.len();
                staging.resize(at + len, 0);
                if annexb::avcc_to_annex_b_into_slice(data, config.length_size, &mut staging[at..])
                    .is_err()
                {
                    staging.truncate(start);
                    stats.bad_samples += 1;
                    continue;
                }
            } else {
                staging.extend_from_slice(data);
            }

            let mut metadata = init.tracks.sample_metadata(
                sample.track,
                times,
                sample.duration,
                timescale,
                sample.sync,
            );
            if std::mem::take(&mut discont[pad.0 as usize]) {
                metadata.flags |= BufferFlags::DISCONT;
            }
            if pad == VIDEO {
                stats.video_samples += 1;
            } else {
                stats.audio_samples += 1;
            }
            staged.push(Staged {
                pad,
                start,
                len: staging.len() - start,
                metadata,
            });
        }
    }

    /// Hand over what is staged: one arena slot for the lot, a slice of it
    /// per sample. With no slot free the samples stay staged — a consumer
    /// holding every slot gets them with the next call, not never.
    fn take(&mut self) -> RoutedOutput {
        let mut routed = RoutedOutput::new();
        if self.staged.is_empty() {
            self.staging.clear();
            return routed;
        }
        let total = self.staging.len().max(1);
        let mut slot = match self.output.acquire(total, "fmp4demux") {
            Ok(slot) => slot,
            Err(e) => {
                self.held_back += 1;
                if self.held_back.is_power_of_two() {
                    tracing::warn!(
                        "fmp4demux: no output slot free ({e}); {} sample(s) held back until \
                         one is",
                        self.staged.len()
                    );
                }
                return routed;
            }
        };
        slot.data_mut()[..self.staging.len()].copy_from_slice(&self.staging);
        let run = MemoryHandle::with_len(slot, total);
        // A fragment is tens of samples and the list is of handles: asked
        // for once at its size, not grown to it.
        routed.0.reserve_exact(self.staged.len());

        // A new timeline's first batch: tell the executor where it starts,
        // so the pads re-anchor there and running time carries on. Not for
        // the first batch after a flush — nothing is anchored yet, and the
        // ordinary lazy anchor does it.
        if std::mem::take(&mut self.reanchor) && self.started {
            let first = self
                .staged
                .iter()
                .filter_map(|s| s.metadata.pts.to_option())
                .min();
            if let Some(first) = first {
                self.staged_down = Some(Event::Segment(SegmentEvent::new_time(first, None)));
            }
        }
        for sample in self.staged.drain(..) {
            routed.push(
                sample.pad,
                Buffer::new(run.slice(sample.start, sample.len), sample.metadata),
            );
        }
        self.staging.clear();
        self.started = true;
        routed
    }
}

impl std::fmt::Debug for FMp4Demux {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FMp4Demux")
            .field("name", &self.name)
            .field("tracks", &self.tracks().len())
            .field("pending", &self.pending.len())
            .field("stats", &self.stats)
            .finish()
    }
}

impl Demuxer for FMp4Demux {
    fn demux(&mut self, buffer: Buffer) -> Result<RoutedOutput> {
        if buffer.metadata().is_discont() {
            self.discontinuity();
        }
        self.push(buffer.as_bytes())
    }

    fn pad_name(&self, pad: PadId) -> String {
        match pad {
            VIDEO => "video".into(),
            _ => "audio".into(),
        }
    }

    /// A TIME seek behind a source that takes them (`HlsSrc`): passed on as
    /// it is, less `ACCURATE` — the same answer, for the same reasons, as
    /// `TsDemuxElement` gives behind such a source. Behind one that counts
    /// in bytes there is nothing to translate with: this reads no index.
    fn handle_upstream_event(&mut self, event: &Event) -> EventResult {
        let Event::Seek(seek) = event else {
            return EventResult::NotHandled;
        };
        if seek.format != SegmentFormat::Time
            || seek.start.seek_type != SeekType::Set
            || self.source_axis == Some(SegmentFormat::Bytes)
        {
            return EventResult::NotHandled;
        }
        let mut passed: SeekEvent = seek
            .derive(SegmentFormat::Time, seek.start.clone())
            .with_stop(seek.stop.clone());
        passed.flags = seek.flags.without(SeekFlags::ACCURATE);
        EventResult::forward(Event::Seek(passed))
    }

    fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
        if let Event::Segment(segment) = &event {
            self.source_axis = Some(segment.format);
        }
        Some(event)
    }

    /// Whatever is staged, and then a clean slate for what comes next: a
    /// box cut in half by a seek is not the start of anything.
    fn flush(&mut self) -> Result<RoutedOutput> {
        let routed = self.take();
        self.pending.clear();
        self.skip = 0;
        self.lost = false;
        self.resource = None;
        self.fragment = None;
        self.next_decode.clear();
        self.staged.clear();
        self.staging.clear();
        self.discont = [false; 2];
        self.reanchor = false;
        self.started = false;
        self.staged_down = None;
        Ok(routed)
    }

    fn take_downstream_event(&mut self) -> Option<Event> {
        self.staged_down.take()
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn outputs(&self) -> &[(PadId, Caps)] {
        &self.outputs
    }

    fn on_pad_added(&mut self, _callback: PadAddedCallback) {}

    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::ClockTime;
    use crate::format::{AudioCodec, MediaFormat, VideoCodec};

    const H264: [&[u8]; 3] = [
        include_bytes!("../../../tests/fixtures/fmp4/h264/init.mp4"),
        include_bytes!("../../../tests/fixtures/fmp4/h264/seg0.m4s"),
        include_bytes!("../../../tests/fixtures/fmp4/h264/seg1.m4s"),
    ];
    const H264_PACKETS: &str = include_str!("../../../tests/fixtures/fmp4/h264/packets.csv");
    const AV1: [&[u8]; 3] = [
        include_bytes!("../../../tests/fixtures/fmp4/av1/init.mp4"),
        include_bytes!("../../../tests/fixtures/fmp4/av1/seg0.m4s"),
        include_bytes!("../../../tests/fixtures/fmp4/av1/seg1.m4s"),
    ];
    const AV1_PACKETS: &str = include_str!("../../../tests/fixtures/fmp4/av1/packets.csv");

    /// One packet as ffprobe saw it in the same files: the ground truth the
    /// fixtures were made with (`tests/fixtures/fmp4/make.sh`).
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Packet {
        stream: u32,
        pts: i64,
        dts: i64,
        size: usize,
        key: bool,
    }

    fn packets(csv: &str, stream: u32) -> Vec<Packet> {
        csv.lines()
            .filter_map(|line| {
                let f: Vec<&str> = line.split(',').collect();
                Some(Packet {
                    stream: f.first()?.parse().ok()?,
                    pts: f.get(1)?.parse().ok()?,
                    dts: f.get(2)?.parse().ok()?,
                    size: f.get(4)?.parse().ok()?,
                    key: f.get(5)?.starts_with('K'),
                })
            })
            .filter(|p| p.stream == stream)
            .collect()
    }

    /// What came out on one pad, as `(pts ns, dts ns, bytes, keyframe)`.
    fn on_pad(out: &[(PadId, Buffer)], pad: PadId) -> Vec<(u64, u64, usize, bool)> {
        out.iter()
            .filter(|(p, _)| *p == pad)
            .map(|(_, b)| {
                let m = b.metadata();
                (m.pts.nanos(), m.dts.nanos(), b.len(), m.is_keyframe())
            })
            .collect()
    }

    fn feed(demux: &mut FMp4Demux, pieces: &[&[u8]], chunk: usize) -> Vec<(PadId, Buffer)> {
        let mut out = Vec::new();
        for piece in pieces {
            for part in piece.chunks(chunk) {
                out.extend(demux.push(part).unwrap().0);
            }
        }
        out
    }

    fn ticks_to_ns(ticks: i64, timescale: u64) -> u64 {
        (ticks.max(0) as u128 * 1_000_000_000 / timescale as u128) as u64
    }

    /// The init segment says what the tracks are — read the way a file's
    /// header is, so they mean the same thing.
    #[test]
    fn the_init_segment_describes_the_tracks() {
        let mut demux = FMp4Demux::new();
        assert!(demux.tracks().is_empty());
        assert!(feed(&mut demux, &H264[..1], usize::MAX).is_empty());

        let video = demux.video_track().expect("a video track");
        assert_eq!(video.codec, super::super::Mp4Codec::H264);
        assert_eq!(video.timescale, 12_800);
        let info = video.video_info.as_ref().unwrap();
        assert_eq!((info.width, info.height), (64, 64));
        let audio = demux.audio_track().expect("an audio track");
        assert_eq!(audio.codec, super::super::Mp4Codec::Aac);
        let info = audio.audio_info.as_ref().unwrap();
        assert_eq!((info.sample_rate, info.channels), (48_000, 1));
        assert!(
            info.audio_specific_config.is_some(),
            "what a decoder is built from"
        );
        assert_eq!(demux.stats().init_segments, 1);

        let mut demux = FMp4Demux::new();
        feed(&mut demux, &AV1[..1], usize::MAX);
        assert_eq!(
            demux.video_track().unwrap().codec,
            super::super::Mp4Codec::Av1
        );
        let audio = demux.audio_track().unwrap();
        assert_eq!(audio.codec, super::super::Mp4Codec::Opus);
        assert!(audio.audio_info.as_ref().unwrap().codec_private.is_some());
    }

    /// Every sample ffprobe found in the same files, with the times, sizes
    /// and entry points it found — for a stream with B-frames, so that a
    /// sample's presentation time is not its decode time, and whatever the
    /// size of the pieces the bytes arrive in.
    #[test]
    fn fragments_yield_the_samples_ffprobe_sees() {
        for chunk in [usize::MAX, 4096, 1000, 37] {
            let mut demux = FMp4Demux::new();
            let out = feed(&mut demux, &H264, chunk);
            let params: usize = {
                let init = demux.init.as_ref().unwrap();
                let config = init.tracks.nal_config(init.video.unwrap()).unwrap();
                config.params.iter().map(|nal| 4 + nal.len()).sum()
            };

            let expected = packets(H264_PACKETS, 0);
            let video = on_pad(&out, VIDEO);
            assert_eq!(video.len(), expected.len(), "chunk {chunk}");
            assert_eq!(video.len(), 50);
            for (got, want) in video.iter().zip(&expected) {
                assert_eq!(got.0, ticks_to_ns(want.pts, 12_800), "pts of {want:?}");
                assert_eq!(got.1, ticks_to_ns(want.dts, 12_800), "dts of {want:?}");
                assert_eq!(got.3, want.key, "{want:?}");
                // A four-byte length becomes a four-byte start code; an
                // entry point also gets the parameter sets.
                let extra = if want.key { params } else { 0 };
                assert_eq!(got.2, want.size + extra, "{want:?}");
            }
            // B-frames: some frame is shown later than one decoded after it.
            assert!(video.windows(2).any(|w| w[1].0 < w[0].0));
            assert_eq!(video.iter().filter(|s| s.3).count(), 2, "one per segment");

            let expected = packets(H264_PACKETS, 1);
            let audio = on_pad(&out, AUDIO);
            assert_eq!(audio.len(), expected.len());
            for (got, want) in audio.iter().zip(&expected) {
                assert_eq!(got.0, ticks_to_ns(want.pts, 48_000), "{want:?}");
                assert_eq!(got.2, want.size, "raw AAC, as stored");
                assert!(got.3);
            }
            assert_eq!(demux.stats().fragments, 2);
            assert_eq!(demux.stats().bad_samples, 0);
        }
    }

    /// The same for AV1 and Opus, which pass through as stored.
    #[test]
    fn av1_and_opus_pass_through_as_stored() {
        let mut demux = FMp4Demux::new();
        let out = feed(&mut demux, &AV1, 1500);
        for (pad, stream, timescale) in [(VIDEO, 0, 12_800), (AUDIO, 1, 48_000)] {
            let expected = packets(AV1_PACKETS, stream);
            let got = on_pad(&out, pad);
            assert_eq!(got.len(), expected.len());
            for (got, want) in got.iter().zip(&expected) {
                // To within a tick: this file's edit list delays the
                // picture by "6 ms", which is 76.8 ticks of its timescale —
                // the presentation time is the one the edit list gives, and
                // an edit list counts in milliseconds.
                let tick = 1_000_000_000 / timescale;
                assert!(
                    got.0.abs_diff(ticks_to_ns(want.pts, timescale)) <= tick,
                    "{got:?} against {want:?}"
                );
                assert_eq!(got.2, want.size, "{want:?}");
                assert_eq!(got.3, want.key, "{want:?}");
            }
        }
    }

    /// What a buffer says it is: the codec, the picture size on encoded
    /// video, the track it came from.
    #[test]
    fn samples_say_what_they_are() {
        let mut demux = FMp4Demux::new();
        let out = feed(&mut demux, &H264, usize::MAX);
        let (_, video) = out.iter().find(|(pad, _)| *pad == VIDEO).unwrap();
        assert_eq!(
            video.metadata().format,
            Some(MediaFormat::Video(VideoCodec::H264))
        );
        assert_eq!(video.metadata().coded_video_dims(), Some((64, 64)));
        // An entry point opens with its parameter sets, in Annex-B.
        assert!(video.as_bytes().starts_with(&[0, 0, 0, 1, 0x67]));
        assert!(crate::codec::annexb::has_idr(video.as_bytes()));
        let (_, audio) = out.iter().find(|(pad, _)| *pad == AUDIO).unwrap();
        assert_eq!(
            audio.metadata().format,
            Some(MediaFormat::Audio(AudioCodec::Aac))
        );
    }

    /// A fragment's tracks are stored one after the other. They leave
    /// interleaved: no pad runs a whole fragment ahead of the other.
    #[test]
    fn a_fragments_tracks_leave_interleaved() {
        let mut demux = FMp4Demux::new();
        let out = feed(&mut demux, &H264[..2], usize::MAX);
        let decode: Vec<u64> = out.iter().map(|(_, b)| b.metadata().dts.nanos()).collect();
        assert!(decode.windows(2).all(|w| w[0] <= w[1]), "in decode order");
        // And so the pads alternate, long before either is finished.
        let first_audio = out.iter().position(|(pad, _)| *pad == AUDIO).unwrap();
        let last_video = out.iter().rposition(|(pad, _)| *pad == VIDEO).unwrap();
        assert!(first_audio < 6, "sound starts with the picture");
        assert!(last_video > out.len() - 6, "and the picture ends with it");
    }

    /// With nothing to play sound through, there is no audio pad and no
    /// audio sample: the track is read past.
    #[test]
    fn a_video_only_demuxer_has_no_audio_pad() {
        let mut demux = FMp4Demux::video_only();
        assert_eq!(demux.outputs().len(), 1);
        let out = feed(&mut demux, &H264, usize::MAX);
        assert_eq!(out.len(), 50);
        assert!(out.iter().all(|(pad, _)| *pad == VIDEO));
        assert!(demux.audio_track().is_none());
        assert_eq!(demux.stats().audio_samples, 0);
    }

    /// A discontinuity: the half-read box is dropped, the tracks are kept,
    /// the first sample out on each pad says so — and a segment is staged
    /// at the new timeline's first timestamp, but only once something has
    /// played, as after a seek nothing has.
    #[test]
    fn a_discontinuity_starts_a_timeline_without_forgetting_the_tracks() {
        let mut demux = FMp4Demux::new();
        // The init segment and the first media segment…
        let before = feed(&mut demux, &H264[..2], usize::MAX);
        assert!(!before.is_empty());
        assert!(before.iter().all(|(_, b)| !b.metadata().is_discont()));
        assert!(demux.take_downstream_event().is_none());
        // …half of something…
        assert!(demux.push(&H264[2][..500]).unwrap().0.is_empty());
        // …and then the stream is taken up elsewhere, with no init segment.
        demux.discontinuity();
        let after = demux.push(H264[2]).unwrap().0;
        assert_eq!(on_pad(&after, VIDEO).len(), 25);

        for pad in [VIDEO, AUDIO] {
            let flagged: Vec<bool> = after
                .iter()
                .filter(|(p, _)| *p == pad)
                .map(|(_, b)| b.metadata().is_discont())
                .collect();
            assert!(flagged[0], "the first on the pad");
            assert!(!flagged[1..].iter().any(|f| *f), "and only the first");
        }
        let first = after
            .iter()
            .filter_map(|(_, b)| b.metadata().pts.to_option())
            .min()
            .unwrap();
        match demux.take_downstream_event() {
            Some(Event::Segment(segment)) => {
                assert_eq!(segment.format, SegmentFormat::Time);
                assert_eq!(segment.start as u64, first.nanos());
            }
            other => panic!("no segment staged: {other:?}"),
        }

        // After a flush nothing is anchored, so nothing is re-anchored.
        Demuxer::flush(&mut demux).unwrap();
        demux.discontinuity();
        assert!(!demux.push(H264[1]).unwrap().0.is_empty());
        assert!(demux.take_downstream_event().is_none());
    }

    /// Input that is not at a box boundary is dropped until a segment
    /// begins — not an error: a live stream short a segment is not over.
    #[test]
    fn a_stream_that_loses_its_place_finds_it_at_the_next_segment() {
        let mut demux = FMp4Demux::new();
        feed(&mut demux, &H264[..1], usize::MAX);
        assert!(demux.push(&[0xFF; 64]).unwrap().0.is_empty());
        // More of the same is ignored…
        assert!(demux.push(&H264[1][100..]).unwrap().0.is_empty());
        // …and a segment from its first byte is read.
        let out = demux.push(H264[2]).unwrap().0;
        assert_eq!(on_pad(&out, VIDEO).len(), 25);
    }

    /// An ordinary MP4 is not a fragmented one. Its `mdat` — which can be
    /// the whole film — is skipped, not held.
    #[test]
    fn a_plain_mp4_is_not_buffered_whole() {
        let mut demux = FMp4Demux::new();
        let mut file = Vec::new();
        file.extend_from_slice(&(16u32 + 1_000_000).to_be_bytes()[..]);
        file.extend_from_slice(b"mdat");
        file.extend_from_slice(&[0u8; 8]);
        assert!(demux.push(&file).unwrap().0.is_empty());
        for _ in 0..1000 {
            assert!(demux.push(&[0u8; 1000]).unwrap().0.is_empty());
            assert!(demux.pending.len() < 2_000, "{}", demux.pending.len());
        }
        // And what follows it is read.
        let out = feed(&mut demux, &H264[..2], usize::MAX);
        assert_eq!(on_pad(&out, VIDEO).len(), 25);
    }

    /// A box: its size, its four letters, its payload.
    fn boxed(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out
    }

    /// A `moof` payload with one track fragment for track 1: a `tfhd` with
    /// these flags and fields, an optional `tfdt`, and one `trun`.
    fn moof_with(tfhd: &[u8], tfdt: Option<u64>, trun: &[u8]) -> Vec<u8> {
        let mut traf = boxed(b"tfhd", tfhd);
        if let Some(decode) = tfdt {
            let mut payload = vec![1, 0, 0, 0];
            payload.extend_from_slice(&decode.to_be_bytes());
            traf.extend(boxed(b"tfdt", &payload));
        }
        traf.extend(boxed(b"trun", trun));
        boxed(b"traf", &traf)
    }

    fn init() -> Init {
        let mut demux = FMp4Demux::new();
        feed(&mut demux, &H264[..1], usize::MAX);
        demux.init.take().unwrap()
    }

    /// What a fragment says about its samples came off the network, and a
    /// run can claim four billion of them in a dozen bytes when each takes
    /// the track's defaults. It is refused, at once, with nothing reserved.
    #[test]
    fn a_run_that_claims_more_samples_than_a_fragment_has_is_refused() {
        let init = init();
        // tfhd: default duration and size present; track 1.
        let tfhd = [
            &[0, 0, 0, 0x18][..],
            &1u32.to_be_bytes(),
            &512u32.to_be_bytes(),
            &100u32.to_be_bytes(),
        ]
        .concat();
        // trun: no per-sample fields at all, and every sample there could be.
        let trun = [&[0, 0, 0, 0][..], &u32::MAX.to_be_bytes()].concat();
        let began = std::time::Instant::now();
        let samples = read_moof(
            &moof_with(&tfhd, Some(0), &trun),
            0,
            0,
            &init,
            &mut HashMap::new(),
            Vec::new(),
        );
        assert!(samples.is_empty());
        assert!(began.elapsed() < std::time::Duration::from_secs(1));

        // One that fits is read: three samples of the default size.
        let trun = [&[0, 0, 0, 0][..], &3u32.to_be_bytes()].concat();
        let samples = read_moof(
            &moof_with(&tfhd, Some(0), &trun),
            1_000,
            0,
            &init,
            &mut HashMap::new(),
            Vec::new(),
        );
        let at: Vec<(u64, u32, u64)> = samples
            .iter()
            .map(|s| (s.offset, s.size, s.decode))
            .collect();
        assert_eq!(
            at,
            [(1_000, 100, 0), (1_100, 100, 512), (1_200, 100, 1_024)]
        );
    }

    /// Nor do its numbers have to add up: a decode time or a position at
    /// the top of the range stays there rather than wrapping round, or
    /// stopping a debug build.
    #[test]
    fn numbers_at_the_top_of_their_range_do_not_overflow() {
        let init = init();
        // tfhd with an explicit base data offset, at the very top.
        let tfhd = [
            &[0, 0, 0, 0x19][..],
            &1u32.to_be_bytes(),
            &(u64::MAX - 10).to_be_bytes(),
            &u32::MAX.to_be_bytes(),
            &u32::MAX.to_be_bytes(),
        ]
        .concat();
        let trun = [&[0, 0, 0, 0][..], &4u32.to_be_bytes()].concat();
        let samples = read_moof(
            &moof_with(&tfhd, Some(u64::MAX - 5), &trun),
            0,
            u64::MAX - 3,
            &init,
            &mut HashMap::new(),
            Vec::new(),
        );
        assert_eq!(samples.len(), 4);
        assert!(samples.iter().all(|s| s.offset >= u64::MAX - 10));
        assert_eq!(samples[3].decode, u64::MAX);

        // And fed as a stream, such a fragment is samples that are not
        // there — counted, not fatal.
        let mut demux = FMp4Demux::new();
        feed(&mut demux, &H264[..1], usize::MAX);
        let mut stream = boxed(b"moof", &moof_with(&tfhd, Some(u64::MAX - 5), &trun));
        stream.extend(boxed(b"mdat", &[0u8; 64]));
        assert!(demux.push(&stream).unwrap().0.is_empty());
        assert_eq!(demux.stats().bad_samples, 4);
    }

    /// The older way to say where a fragment's samples are is a position in
    /// the *file* — and in a stream of segments each segment is a file. The
    /// position is counted from where that file began, not from where the
    /// stream did.
    #[test]
    fn an_absolute_data_offset_is_counted_from_its_own_segment() {
        let mut demux = FMp4Demux::new();
        feed(&mut demux, &H264[..1], usize::MAX);
        let track = demux.init.as_ref().unwrap().video.unwrap();

        // A segment: styp, then a moof whose two 4-byte samples are said to
        // be at byte `at` of the segment, then the mdat that holds them.
        let segment = |payload: [u8; 8]| {
            let styp = boxed(b"styp", b"msdhmsdh");
            // tfhd: base data offset, default duration and size.
            let tfhd = |at: u64| {
                [
                    &[0, 0, 0, 0x19][..],
                    &track.to_be_bytes(),
                    &at.to_be_bytes(),
                    &512u32.to_be_bytes(),
                    &4u32.to_be_bytes(),
                ]
                .concat()
            };
            let trun = [&[0, 0, 0, 0][..], &2u32.to_be_bytes()].concat();
            let moof_len = boxed(b"moof", &moof_with(&tfhd(0), Some(0), &trun)).len();
            let at = (styp.len() + moof_len + 8) as u64;
            let mut out = styp;
            out.extend(boxed(b"moof", &moof_with(&tfhd(at), Some(0), &trun)));
            out.extend(boxed(b"mdat", &payload));
            out
        };
        // The samples are H.264 as stored: a length, then that many bytes.
        let first = segment([0, 0, 0, 0, 0, 0, 0, 0]);
        let second = segment([0, 0, 0, 0, 0, 0, 0, 0]);

        // Two segments, one after the other: the second's positions are in
        // *its* file, a few hundred bytes into the stream.
        let out = demux.push(&first).unwrap().0;
        assert_eq!(out.len(), 2, "{:?}", demux.stats());
        let out = demux.push(&second).unwrap().0;
        assert_eq!(out.len(), 2, "{:?}", demux.stats());
        assert_eq!(demux.stats().bad_samples, 0);
    }

    /// A header that claims a box too large to be one is the stream out of
    /// place, like any other header that is not one — not the end of it.
    #[test]
    fn a_box_too_large_to_be_one_is_lost_alignment_not_an_error() {
        let mut demux = FMp4Demux::new();
        feed(&mut demux, &H264[..1], usize::MAX);
        let mut huge = vec![0, 0, 0, 1];
        huge.extend_from_slice(b"moof");
        huge.extend_from_slice(&(MAX_BOX + 1).to_be_bytes());
        assert!(demux.push(&huge).unwrap().0.is_empty());
        let out = demux.push(H264[1]).unwrap().0;
        assert_eq!(on_pad(&out, VIDEO).len(), 25);
    }

    /// A TIME seek is the source's when the source counts in time.
    #[test]
    fn a_time_seek_is_passed_on_to_a_source_that_takes_them() {
        let seek = SeekEvent::new_time(ClockTime::from_secs(7))
            .with_flags(SeekFlags::FLUSH | SeekFlags::KEY_UNIT | SeekFlags::ACCURATE);
        let mut demux = FMp4Demux::new();
        let time = SegmentEvent::new_time(ClockTime::ZERO, None);
        let _ = demux.handle_downstream_event(Event::Segment(time));
        match demux.handle_upstream_event(&Event::Seek(seek.clone())) {
            EventResult::Forward(event) => match *event {
                Event::Seek(passed) => {
                    assert_eq!(passed.seqnum(), seek.seqnum());
                    assert_eq!(passed.format, SegmentFormat::Time);
                    assert!(!passed.flags.contains(SeekFlags::ACCURATE));
                }
                other => panic!("forwarded a {}", other.name()),
            },
            _ => panic!("not passed on"),
        }
        let bytes = SegmentEvent::new_bytes(0, None);
        let _ = demux.handle_downstream_event(Event::Segment(bytes));
        assert!(matches!(
            demux.handle_upstream_event(&Event::Seek(seek)),
            EventResult::NotHandled
        ));
    }
}
