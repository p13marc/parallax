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
//! [`FMp4Parser`] is *fed*, the counterpart of `ts::TsDemux`:
//! it is handed the bytes in whatever pieces the source cut them into, finds
//! the boxes, and emits one unit per sample of its video and audio
//! tracks — H.264 and HEVC as Annex-B with their parameter sets in band on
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
//! is the encoder's business.
//!
//! A [`discontinuity`](FMp4Parser::discontinuity) is a new timeline: what
//! was half-read is dropped, the first sample out of each track is flagged
//! `DISCONT`, and the next [`Batch`] says where the timeline starts.
//!
//! # What it does not do
//!
//! Seek by itself (a fragmented *file* has an index in `sidx`/`mfra`; this
//! reads neither), encrypted samples (`senc`/`pssh` are skipped, and the samples would
//! not decode), or more than one video and one audio track.
//!
//! The pipeline element that wraps this (`FMp4Demux`: pads, seek
//! pass-through, the re-anchoring segment) is in the engine.
//!
//! [`Mp4Demux`]: crate::mp4::Mp4Demux

use std::collections::HashMap;
use std::io::Cursor;

use crate::clock::ClockTime;
use crate::codec::annexb;
use crate::error::{Error, Result};
use crate::metadata::{BufferFlags, Metadata};
use crate::mp4::{Mp4Demux, Mp4Track, Mp4TrackType, sample_times_ns};
use crate::output::{UnitStore, VecStore};

/// Which of the two tracks a sample belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FMp4Track {
    /// The first video track.
    Video = 0,
    /// The first audio track.
    Audio = 1,
}

const VIDEO: FMp4Track = FMp4Track::Video;
const AUDIO: FMp4Track = FMp4Track::Audio;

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

/// The most staged bytes a new fragment is added to. Staged samples wait
/// while the store has no room, and each fragment that arrives meanwhile
/// stages on top (#548): with no limit, a stall downstream grew the staging
/// for as long as the stream came in. Past this a fragment is dropped and
/// the next one is flagged discontinuous, so the decoder takes up the stream
/// at the next keyframe. Five fragments of two seconds of 4K at 50 Mbit/s.
/// The check comes before a fragment is staged, so the most ever staged is
/// this plus one fragment.
const MAX_STAGED: usize = 64 << 20;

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
pub(crate) struct Defaults {
    pub(crate) duration: u32,
    pub(crate) size: u32,
    pub(crate) flags: u32,
}

/// What the init segment said.
struct Init {
    /// The init segment as `Mp4Demux` reads it: the tracks, their decoder
    /// configuration, their edit lists.
    tracks: Mp4Demux<Cursor<Vec<u8>>, VecStore>,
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
                if kind == b"mvex" {
                    defaults.extend(trex_defaults(mvex));
                }
            });
        }

        Ok(Self {
            video: first(Mp4TrackType::Video),
            audio: first(Mp4TrackType::Audio),
            tracks,
            defaults,
        })
    }

    fn pad_of(&self, track: u32) -> Option<FMp4Track> {
        if self.video == Some(track) {
            Some(VIDEO)
        } else if self.audio == Some(track) {
            Some(AUDIO)
        } else {
            None
        }
    }
}

/// Each track's defaults for what its fragments leave unsaid: the `trex`
/// boxes of an `mvex` (`mvex` is the payload, its children inside).
pub(crate) fn trex_defaults(mvex: &[u8]) -> HashMap<u32, Defaults> {
    let mut defaults = HashMap::new();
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
    defaults
}

/// One sample a `moof` lists.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SampleRef {
    pub(crate) track: u32,
    /// Where its bytes are, counted from the start of the stream.
    pub(crate) offset: u64,
    pub(crate) size: u32,
    /// Decode time, in the track's ticks.
    pub(crate) decode: u64,
    /// Composition offset: presentation − decode.
    pub(crate) composition: i32,
    pub(crate) duration: u32,
    pub(crate) sync: bool,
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
/// Read for a stream by [`FMp4Parser`], and for a fragmented file by the
/// file reader, `Mp4Demux` (#551). `defaults` are the tracks' `trex`
/// defaults ([`trex_defaults`]).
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
pub(crate) fn read_moof(
    payload: &[u8],
    moof_start: u64,
    resource_start: u64,
    defaults: &HashMap<u32, Defaults>,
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
        let defaults = defaults.get(&header.track).copied().unwrap_or_default();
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
            let Some((_, flags)) = f.version_flags() else {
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
type Timed = (u64, usize, FMp4Track, Option<(u64, u64)>, u32, SampleRef);

/// A sample copied out of its fragment, waiting for a run of the store.
struct Staged {
    pad: FMp4Track,
    start: usize,
    len: usize,
    metadata: Metadata,
}

/// Counters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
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
    /// `mdat`'s payload (the box's header is no sample's data), empty, past
    /// what the payload holds once the samples before them are counted, not
    /// what its track's configuration says it is, or in a fragment that was
    /// dropped.
    pub bad_samples: u64,
    /// Fragments dropped whole: they arrived while 64 MiB was already staged
    /// and waiting for room downstream.
    pub dropped_fragments: u64,
}

/// A fed parser for fragmented MP4. See the module docs.
pub struct FMp4Parser<S: UnitStore = VecStore> {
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
    /// [`MAX_STAGED`], lowered by tests.
    max_staged: usize,
    staged: Vec<Staged>,
    store: S,
    /// The next sample out on each pad starts a timeline.
    discont: [bool; 2],
    /// A new timeline began: its first batch wants a segment.
    reanchor: bool,
    stats: FMp4DemuxStats,
    warned_unfragmented: bool,
    held_back: u64,
    /// Emit the audio track. Off for a graph with nothing to play it
    /// through: an unlinked pad would have every sample dropped into it.
    audio: bool,
}

impl<S: UnitStore + Default> Default for FMp4Parser<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: UnitStore + Default> FMp4Parser<S> {
    /// A parser that has seen nothing yet.
    pub fn new() -> Self {
        Self {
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
            max_staged: MAX_STAGED,
            staged: Vec::new(),
            store: S::default(),
            discont: [false; 2],
            reanchor: false,
            stats: FMp4DemuxStats::default(),
            warned_unfragmented: false,
            held_back: 0,
            audio: true,
        }
    }

    /// A parser that reads past the audio track.
    pub fn video_only() -> Self {
        Self {
            audio: false,
            ..Self::new()
        }
    }

    /// The store samples are written to — the engine sizes its arena
    /// through this.
    pub fn store_mut(&mut self) -> &mut S {
        &mut self.store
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

    /// Take in the next bytes of the stream, in pieces of any size. The
    /// samples of every fragment they complete are staged; [`take`](Self::take)
    /// hands them over.
    pub fn push(&mut self, data: &[u8]) -> Result<()> {
        self.read(data)
    }

    /// [`push`](Self::push) and [`take`](Self::take) into a list: the samples
    /// `data` completes, in the order they leave.
    pub fn push_all(&mut self, data: &[u8]) -> Result<Vec<(FMp4Track, S::Unit)>> {
        self.read(data)?;
        let mut out = Vec::with_capacity(self.staged());
        self.take(|track, unit| out.push((track, unit)))?;
        Ok(out)
    }

    /// How many samples are staged, waiting for [`take`](Self::take).
    pub fn staged(&self) -> usize {
        self.staged.len()
    }

    /// Forget everything but the tracks: what a flushing seek does. A box
    /// cut in half is not the start of anything, and what was staged is
    /// from before.
    pub fn reset(&mut self) {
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
                         fragmented MP4 (a plain .mp4 file wants the file reader, Mp4Demux)"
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
                        &init.defaults,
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
                // The payload alone: the header is no sample's data, and
                // what a fragment may stage is what the payload holds
                // (#723). `box_head` saw to it that the box holds its header.
                let payload_start = start + head.header as u64;
                self.stage(&samples, payload_start, &boxed[head.header..]);
                self.spare = samples;
                self.stats.fragments += 1;
            }
            // styp, sidx, emsg, prft, free…: nothing a demuxer acts on.
            _ => {}
        }
        Ok(())
    }

    /// Copy a fragment's samples out of its `mdat`, interleaved by decode
    /// time across its tracks. `payload` is the box's payload, its header
    /// left out, and `payload_start` is where it begins in the stream: a
    /// sample that reaches outside it, into the header or past the end, is
    /// refused.
    fn stage(&mut self, samples: &[SampleRef], payload_start: u64, payload: &[u8]) {
        if self.staging.len() >= self.max_staged {
            self.stats.bad_samples += samples.len() as u64;
            self.stats.dropped_fragments += 1;
            // What follows does not continue what went out: each pad's next
            // unit says so. The timeline goes on (`next_decode` advanced as
            // the `moof` was read), so nothing re-anchors.
            self.discont = [true; 2];
            if self.stats.dropped_fragments.is_power_of_two() {
                tracing::warn!(
                    "fmp4demux: {} MiB staged and no room downstream — a fragment dropped \
                     ({} so far)",
                    self.staging.len() >> 20,
                    self.stats.dropped_fragments
                );
            }
            return;
        }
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

        // What one fragment may stage (#548). Its samples together hold at
        // most its `mdat`'s payload, the box's header not counted (#723): a
        // run may list half a million samples, and each may name the whole
        // `mdat` again, so without this one fragment off the network staged
        // its `mdat` once per sample. Samples that do not overlap can never
        // add up to more, so a real fragment never meets the limit. The
        // bytes are counted as they lie in the `mdat`: Annex-B start codes
        // make a sample with one- or two-byte NAL lengths larger once staged
        // (2.5 times at most), and charging that would refuse the end of a
        // real fragment. Samples may overlap within the budget; overlap
        // itself is not looked for. The parameter sets put in front of entry
        // points may add as much again: a stream of tiny keyframes is legal,
        // a copy of the sets per byte of `mdat` is not.
        let mut data_left = payload.len();
        let mut sets_left = payload.len();
        // Each track's first entry point in the fragment carries the sets
        // whatever the budget: nothing before it may have (the first
        // fragment, or the first after a seek), and a tiny keyframe with
        // large sets is legal. It is exempt from the budget's check, not
        // from its charge (#648): it spends the budget like any other, so in
        // a small fragment a later keyframe of the same track may go without
        // the sets, which the decoder has from the first a moment before.
        let mut entered: smallvec::SmallVec<[u32; 4]> = smallvec::SmallVec::new();
        let refuse = |stats: &mut FMp4DemuxStats, why: &str| {
            stats.bad_samples += 1;
            if stats.bad_samples.is_power_of_two() {
                tracing::warn!("fmp4demux: a sample {why} ({} so far)", stats.bad_samples);
            }
        };

        for &(_, _, pad, times, timescale, sample) in timed.iter() {
            let data = sample
                .offset
                .checked_sub(payload_start)
                .and_then(|at| usize::try_from(at).ok())
                .and_then(|at| payload.get(at..)?.get(..sample.size as usize));
            let Some(data) = data else {
                refuse(stats, "lies outside its fragment's data");
                continue;
            };
            if data.is_empty() {
                // Nothing to decode, and a unit's worth of metadata (and
                // parameter sets) to stage for it.
                refuse(stats, "is empty");
                continue;
            }
            if data.len() > data_left {
                refuse(stats, "takes its fragment past the data it holds");
                continue;
            }

            let start = staging.len();
            if let Some(config) = init.tracks.nal_config(sample.track) {
                // Length-prefixed NAL units, parameter sets out of band:
                // Annex-B, with the sets in front of every entry point.
                let Ok(len) = annexb::annex_b_len(data, config.length_size) else {
                    refuse(stats, "is not length-prefixed NAL units");
                    continue;
                };
                // The sets this entry point carries, recorded only once the
                // sample is staged: a refused one neither enters its track
                // nor spends the budget.
                let mut granted = None;
                if sample.sync {
                    let sets: usize = config.params.iter().map(|nal| 4 + nal.len()).sum();
                    let first = !entered.contains(&sample.track);
                    // Past the budget a later entry point goes without: the
                    // decoder has the sets from the track's first.
                    if first || sets <= sets_left {
                        granted = Some((first, sets));
                        for nal in &config.params {
                            staging.extend_from_slice(&[0, 0, 0, 1]);
                            staging.extend_from_slice(nal);
                        }
                    }
                }
                let at = staging.len();
                staging.resize(at + len, 0);
                if annexb::avcc_to_annex_b_into_slice(data, config.length_size, &mut staging[at..])
                    .is_err()
                {
                    staging.truncate(start);
                    refuse(stats, "is not length-prefixed NAL units");
                    continue;
                }
                if let Some((first, sets)) = granted {
                    if first {
                        entered.push(sample.track);
                    }
                    sets_left = sets_left.saturating_sub(sets);
                }
            } else {
                staging.extend_from_slice(data);
            }
            // Charged once staged: a sample refused on the way spends none.
            data_left -= data.len();

            let mut metadata = init.tracks.sample_metadata(
                sample.track,
                times,
                sample.duration,
                timescale,
                sample.sync,
            );
            if std::mem::take(&mut discont[pad as usize]) {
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

    /// Hand over what is staged: one run for the lot, a slice of it per
    /// sample, each given to `each` with its track. With no room in the
    /// store the samples stay staged — a consumer holding every slot gets
    /// them with the next call, not never — and `None` comes back.
    ///
    /// # Errors
    ///
    /// The store's refusal (asking again cannot help). The staged samples
    /// are dropped with it: held, the same run would be offered on every
    /// call, larger each time.
    ///
    /// The [`Batch`] says whether these are the first samples of a new
    /// timeline, and when it starts: the engine re-anchors its pads there.
    pub fn take(&mut self, mut each: impl FnMut(FMp4Track, S::Unit)) -> Result<Option<Batch>> {
        if self.staged.is_empty() {
            self.staging.clear();
            return Ok(None);
        }
        let total = self.staging.len().max(1);
        let mut slot = match self.store.acquire(total) {
            Ok(Some(slot)) => slot,
            Ok(None) => {
                self.held_back += 1;
                if self.held_back.is_power_of_two() {
                    tracing::warn!(
                        "fmp4demux: no output slot free; {} sample(s) held back until \
                         there is one",
                        self.staged.len()
                    );
                }
                return Ok(None);
            }
            Err(e) => {
                let lost = self.staged.len();
                self.staged.clear();
                self.staging.clear();
                return Err(Error::Element(format!(
                    "fmp4demux: the store refused a run of {total} bytes ({e}); \
                     {lost} sample(s) dropped"
                )));
            }
        };
        S::bytes(&mut slot)[..self.staging.len()].copy_from_slice(&self.staging);
        let run = self.store.seal(slot, total);

        let new_timeline = std::mem::take(&mut self.reanchor);
        let first_pts = if new_timeline {
            self.staged
                .iter()
                .filter_map(|s| s.metadata.pts.to_option())
                .min()
        } else {
            None
        };
        for sample in self.staged.drain(..) {
            let unit = self
                .store
                .unit(&run, sample.start, sample.len, sample.metadata);
            each(sample.pad, unit);
        }
        self.staging.clear();
        Ok(Some(Batch {
            new_timeline,
            first_pts,
        }))
    }
}

/// What one [`FMp4Parser::take`] handed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Batch {
    /// These are the first samples since a discontinuity.
    pub new_timeline: bool,
    /// The earliest presentation time among them, when `new_timeline`.
    pub first_pts: Option<ClockTime>,
}

impl<S: UnitStore> std::fmt::Debug for FMp4Parser<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FMp4Parser")
            .field("pending", &self.pending.len())
            .field("stats", &self.stats)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{AudioCodec, MediaFormat, VideoCodec};
    use crate::mp4::Mp4Codec;
    use crate::output::SharedUnit;

    // The names the tests were written with, when parser and element were one type.
    type FMp4Demux = FMp4Parser<VecStore>;
    type PadId = FMp4Track;
    type Buffer = SharedUnit;

    const H264: [&[u8]; 3] = [
        include_bytes!("../../tests/fixtures/fmp4/h264/init.mp4"),
        include_bytes!("../../tests/fixtures/fmp4/h264/seg0.m4s"),
        include_bytes!("../../tests/fixtures/fmp4/h264/seg1.m4s"),
    ];
    const H264_PACKETS: &str = include_str!("../../tests/fixtures/fmp4/h264/packets.csv");
    const AV1: [&[u8]; 3] = [
        include_bytes!("../../tests/fixtures/fmp4/av1/init.mp4"),
        include_bytes!("../../tests/fixtures/fmp4/av1/seg0.m4s"),
        include_bytes!("../../tests/fixtures/fmp4/av1/seg1.m4s"),
    ];
    const AV1_PACKETS: &str = include_str!("../../tests/fixtures/fmp4/av1/packets.csv");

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
                out.extend(demux.push_all(part).unwrap());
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
        assert_eq!(video.codec, Mp4Codec::H264);
        assert_eq!(video.timescale, 12_800);
        let info = video.video_info.as_ref().unwrap();
        assert_eq!((info.width, info.height), (64, 64));
        let audio = demux.audio_track().expect("an audio track");
        assert_eq!(audio.codec, Mp4Codec::Aac);
        let info = audio.audio_info.as_ref().unwrap();
        assert_eq!((info.sample_rate, info.channels), (48_000, 1));
        assert!(
            info.audio_specific_config.is_some(),
            "what a decoder is built from"
        );
        assert_eq!(demux.stats().init_segments, 1);

        let mut demux = FMp4Demux::new();
        feed(&mut demux, &AV1[..1], usize::MAX);
        assert_eq!(demux.video_track().unwrap().codec, Mp4Codec::Av1);
        let audio = demux.audio_track().unwrap();
        assert_eq!(audio.codec, Mp4Codec::Opus);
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

    /// Input that is not at a box boundary is dropped until a segment
    /// begins — not an error: a live stream short a segment is not over.
    #[test]
    fn a_stream_that_loses_its_place_finds_it_at_the_next_segment() {
        let mut demux = FMp4Demux::new();
        feed(&mut demux, &H264[..1], usize::MAX);
        assert!(demux.push_all(&[0xFF; 64]).unwrap().is_empty());
        // More of the same is ignored…
        assert!(demux.push_all(&H264[1][100..]).unwrap().is_empty());
        // …and a segment from its first byte is read.
        let out = demux.push_all(H264[2]).unwrap();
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
        assert!(demux.push_all(&file).unwrap().is_empty());
        for _ in 0..1000 {
            assert!(demux.push_all(&[0u8; 1000]).unwrap().is_empty());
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
            &init.defaults,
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
            &init.defaults,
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
            &init.defaults,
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
        assert!(demux.push_all(&stream).unwrap().is_empty());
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
        let out = demux.push_all(&first).unwrap();
        assert_eq!(out.len(), 2, "{:?}", demux.stats());
        let out = demux.push_all(&second).unwrap();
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
        assert!(demux.push_all(&huge).unwrap().is_empty());
        let out = demux.push_all(H264[1]).unwrap();
        assert_eq!(on_pad(&out, VIDEO).len(), 25);
    }

    /// A fragment stages at most what its `mdat` holds (#548). Here a
    /// thousand runs each place one sample over the whole `mdat`: every run
    /// may state its own data offset, so nothing in a fragment stops its
    /// samples overlapping. Each used to be staged in full, the `mdat` once
    /// per sample, and a fragment may list half a million. The first is
    /// read and the rest are refused. An empty sample is refused as well:
    /// nothing to decode, and a unit's metadata to stage for it.
    #[test]
    fn a_fragment_stages_no_more_than_its_mdat_holds() {
        const RUNS: usize = 1_000;
        const PAYLOAD: usize = 4_096;
        let mut demux = FMp4Demux::new();
        feed(&mut demux, &H264[..1], usize::MAX);
        let track = demux.init.as_ref().unwrap().video.unwrap();

        // tfhd: default duration and size; the size is the whole mdat.
        let tfhd = |size: u32| {
            [
                &[0, 0, 0, 0x18][..],
                &track.to_be_bytes(),
                &512u32.to_be_bytes(),
                &size.to_be_bytes(),
            ]
            .concat()
        };
        let fragment = |size: u32| {
            // Every run: one sample, at a data offset filled in below.
            let trun = |offset: u32| {
                [
                    &[0, 0, 0, 1][..],
                    &1u32.to_be_bytes(),
                    &offset.to_be_bytes(),
                ]
                .concat()
            };
            let traf = |offset: u32| {
                let mut traf = boxed(b"tfhd", &tfhd(size));
                let mut tfdt = vec![1, 0, 0, 0];
                tfdt.extend_from_slice(&0u64.to_be_bytes());
                traf.extend(boxed(b"tfdt", &tfdt));
                for _ in 0..RUNS {
                    traf.extend(boxed(b"trun", &trun(offset)));
                }
                boxed(b"moof", &boxed(b"traf", &traf))
            };
            // The offset is from the moof's start to the mdat's payload.
            let offset = (traf(0).len() + 8) as u32;
            // One NAL unit filling the mdat: a length, then that many bytes.
            let mut payload = ((PAYLOAD - 4) as u32).to_be_bytes().to_vec();
            payload.resize(PAYLOAD, 0x41);
            let mut out = traf(offset);
            out.extend(boxed(b"mdat", &payload));
            out
        };

        let out = demux.push_all(&fragment(PAYLOAD as u32)).unwrap();
        let staged: usize = out.iter().map(|(_, unit)| unit.len()).sum();
        assert_eq!(out.len(), 1, "one sample read, {staged} bytes staged");
        assert!(staged <= 2 * PAYLOAD, "{staged} bytes staged");
        assert_eq!(demux.stats().bad_samples, (RUNS - 1) as u64);

        let before = demux.stats().bad_samples;
        assert!(demux.push_all(&fragment(0)).unwrap().is_empty());
        assert_eq!(
            demux.stats().bad_samples - before,
            RUNS as u64,
            "empty samples"
        );
    }

    /// A fragment's first keyframe carries the parameter sets even when they
    /// are larger than its `mdat` (#548, review 1004): nothing before it may
    /// have delivered them, as after a seek. It is exempt from the budget's
    /// check; it still spends the budget (#648).
    #[test]
    fn a_tiny_first_keyframe_keeps_its_parameter_sets() {
        let mut demux = FMp4Demux::new();
        feed(&mut demux, &H264[..1], usize::MAX);
        let track = demux.init.as_ref().unwrap().video.unwrap();
        // One IDR NAL of four bytes, length-prefixed: eight bytes of mdat.
        let payload = [0, 0, 0, 4, 0x65, 0x88, 0x80, 0x00];
        // tfhd: default duration, size and flags (0: a sync sample).
        let tfhd = [
            &[0, 0, 0, 0x38][..],
            &track.to_be_bytes(),
            &512u32.to_be_bytes(),
            &(payload.len() as u32).to_be_bytes(),
            &0u32.to_be_bytes(),
        ]
        .concat();
        let traf = |offset: u32| {
            let mut traf = boxed(b"tfhd", &tfhd);
            let mut tfdt = vec![1, 0, 0, 0];
            tfdt.extend_from_slice(&0u64.to_be_bytes());
            traf.extend(boxed(b"tfdt", &tfdt));
            let trun = [
                &[0, 0, 0, 1][..],
                &1u32.to_be_bytes(),
                &offset.to_be_bytes(),
            ]
            .concat();
            traf.extend(boxed(b"trun", &trun));
            boxed(b"moof", &boxed(b"traf", &traf))
        };
        let offset = (traf(0).len() + 8) as u32;
        let mut fragment = traf(offset);
        fragment.extend(boxed(b"mdat", &payload));

        let out = demux.push_all(&fragment).unwrap();
        assert_eq!(out.len(), 1);
        let unit = out[0].1.as_bytes();
        let sets: usize = {
            let init = demux.init.as_ref().unwrap();
            let config = init.tracks.nal_config(track).unwrap();
            assert!(
                config.params.iter().map(|nal| 4 + nal.len()).sum::<usize>() > payload.len(),
                "the sets are larger than the mdat"
            );
            config.params.iter().map(|nal| 4 + nal.len()).sum()
        };
        assert_eq!(unit.len(), sets + 8, "the sets, then the IDR");
        assert_eq!(&unit[sets..], &[0, 0, 0, 1, 0x65, 0x88, 0x80, 0x00]);
    }

    /// A track's first entry point is exempt from the sets budget's check,
    /// not from its charge (#648): in a fragment whose `mdat`'s payload holds
    /// the sets once but not twice, the track's second keyframe goes without
    /// them. The decoder has them from the first, a moment before.
    #[test]
    fn a_later_keyframe_past_the_sets_budget_goes_without() {
        let mut demux = FMp4Demux::new();
        feed(&mut demux, &H264[..1], usize::MAX);
        let track = demux.init.as_ref().unwrap().video.unwrap();
        let sets: usize = {
            let init = demux.init.as_ref().unwrap();
            let config = init.tracks.nal_config(track).unwrap();
            config.params.iter().map(|nal| 4 + nal.len()).sum()
        };
        // Two keyframes a byte smaller than the sets, in an mdat whose
        // payload holds the sets once and not twice: the budget counts the
        // payload alone, the box's header left out (#723).
        let size = sets - 1;
        let mut keyframe = ((size - 4) as u32).to_be_bytes().to_vec();
        keyframe.push(0x65);
        keyframe.resize(size, 0x88);
        let payload = keyframe.repeat(2);
        assert!(
            sets <= payload.len() && payload.len() < 2 * sets,
            "{sets} bytes of sets"
        );
        // tfhd: default duration, size and flags (0: a sync sample).
        let tfhd = [
            &[0, 0, 0, 0x38][..],
            &track.to_be_bytes(),
            &512u32.to_be_bytes(),
            &(size as u32).to_be_bytes(),
            &0u32.to_be_bytes(),
        ]
        .concat();
        let traf = |offset: u32| {
            let mut traf = boxed(b"tfhd", &tfhd);
            let mut tfdt = vec![1, 0, 0, 0];
            tfdt.extend_from_slice(&0u64.to_be_bytes());
            traf.extend(boxed(b"tfdt", &tfdt));
            let trun = [
                &[0, 0, 0, 1][..],
                &2u32.to_be_bytes(),
                &offset.to_be_bytes(),
            ]
            .concat();
            traf.extend(boxed(b"trun", &trun));
            boxed(b"moof", &boxed(b"traf", &traf))
        };
        let offset = (traf(0).len() + 8) as u32;
        let mut fragment = traf(offset);
        fragment.extend(boxed(b"mdat", &payload));

        let out = demux.push_all(&fragment).unwrap();
        assert_eq!(out.len(), 2);
        let (first, second) = (out[0].1.as_bytes(), out[1].1.as_bytes());
        assert_eq!(first.len(), sets + size, "the sets, then the IDR");
        assert_eq!(&first[sets..sets + 5], &[0, 0, 0, 1, 0x65]);
        assert_eq!(second.len(), size, "the IDR alone");
        assert_eq!(&second[..5], &[0, 0, 0, 1, 0x65]);
        assert_eq!(demux.stats().bad_samples, 0);
    }

    /// A fragment of `track` with one run per `(at, size)`: each places one
    /// sample of `size` bytes `at` bytes from where its `mdat`'s payload
    /// begins (negative: in front of it, over the box's header). Then the
    /// `mdat`, holding `payload` behind an 8-byte header, or a 16-byte one
    /// if `wide` (a 64-bit size).
    fn fragment_over(track: u32, runs: &[(i32, u32)], payload: &[u8], wide: bool) -> Vec<u8> {
        let moof = |payload_at: i32| {
            // tfhd: a default duration; each run gives its sample's size.
            let tfhd = [
                &[0, 0, 0, 0x08][..],
                &track.to_be_bytes(),
                &512u32.to_be_bytes(),
            ];
            let mut traf = boxed(b"tfhd", &tfhd.concat());
            let mut tfdt = vec![1, 0, 0, 0];
            tfdt.extend_from_slice(&0u64.to_be_bytes());
            traf.extend(boxed(b"tfdt", &tfdt));
            for &(at, size) in runs {
                // trun: one sample, a data offset and the sample's size.
                let trun = [
                    &[0, 0, 0x02, 0x01][..],
                    &1u32.to_be_bytes(),
                    &(payload_at + at).to_be_bytes(),
                    &size.to_be_bytes(),
                ];
                traf.extend(boxed(b"trun", &trun.concat()));
            }
            boxed(b"moof", &boxed(b"traf", &traf))
        };
        let mdat = if wide {
            let mut mdat = 1u32.to_be_bytes().to_vec();
            mdat.extend_from_slice(b"mdat");
            mdat.extend_from_slice(&(payload.len() as u64 + 16).to_be_bytes());
            mdat.extend_from_slice(payload);
            mdat
        } else {
            boxed(b"mdat", payload)
        };
        // A data offset counts from the moof's first byte, and the payload
        // begins after the moof and the mdat's header.
        let header = mdat.len() - payload.len();
        let mut out = moof((moof(0).len() + header) as i32);
        out.extend(mdat);
        out
    }

    /// A sample's data offset is resolved in its `mdat`'s payload, not in
    /// the whole box (#723): one that points into the box's header lies
    /// outside the fragment's data. It used to be staged, with header bytes
    /// as its first. AV1 is copied as stored, so nothing after the offset
    /// check refuses it either.
    #[test]
    fn a_sample_over_the_mdat_header_lies_outside_its_data() {
        let mut demux = FMp4Demux::new();
        feed(&mut demux, &AV1[..1], usize::MAX);
        let track = demux.init.as_ref().unwrap().video.unwrap();
        let payload = [0x12; 16];

        for wide in [false, true] {
            // At the payload: read, and the payload is what it holds.
            let out = demux
                .push_all(&fragment_over(track, &[(0, 16)], &payload, wide))
                .unwrap();
            assert_eq!(out.len(), 1, "wide {wide}: {:?}", demux.stats());
            assert_eq!(out[0].1.as_bytes(), payload);

            // Eight bytes in front of it, in the box's header: refused. That
            // is its size and type, or the 64-bit size of a wide one.
            let before = demux.stats().bad_samples;
            let out = demux
                .push_all(&fragment_over(track, &[(-8, 16)], &payload, wide))
                .unwrap();
            let staged: Vec<&[u8]> = out.iter().map(|(_, unit)| unit.as_bytes()).collect();
            assert!(staged.is_empty(), "wide {wide}: staged {staged:?}");
            assert_eq!(demux.stats().bad_samples - before, 1, "wide {wide}");
        }
    }

    /// What a fragment may stage is what its `mdat`'s payload holds, the
    /// box's header not counted (#723). Of two samples over a 16-byte
    /// payload, the first all of it and the second its first half, the
    /// second is refused. With the header counted there were eight bytes
    /// left for it, or sixteen behind a wide header.
    #[test]
    fn a_fragments_budget_is_its_mdat_payload() {
        let mut demux = FMp4Demux::new();
        feed(&mut demux, &AV1[..1], usize::MAX);
        let track = demux.init.as_ref().unwrap().video.unwrap();
        let payload: Vec<u8> = (1..=16).collect();

        for wide in [false, true] {
            let before = demux.stats().bad_samples;
            let out = demux
                .push_all(&fragment_over(track, &[(0, 16), (0, 8)], &payload, wide))
                .unwrap();
            assert_eq!(out.len(), 1, "wide {wide}: {:?}", demux.stats());
            assert_eq!(out[0].1.as_bytes(), payload);
            assert_eq!(demux.stats().bad_samples - before, 1, "wide {wide}");
        }
    }

    /// What waits for room is bounded across fragments (#548, review 1005):
    /// a fragment that arrives while the limit's worth is staged is dropped,
    /// and what was staged before it leaves whole once there is room.
    #[test]
    fn a_stall_downstream_stages_no_more_than_the_limit() {
        use crate::output::testing::Moody;

        let mut parser = FMp4Parser::<Moody>::new();
        parser.store_mut().refuse = Some(false);
        parser.push(H264[0]).unwrap();
        parser.push(H264[1]).unwrap();
        let staged = parser.staged();
        assert!(staged > 0);
        assert!(parser.take(|_, _| {}).unwrap().is_none(), "no room");

        parser.max_staged = parser.staging.len();
        let bytes = parser.staging.len();
        parser.push(H264[2]).unwrap();
        assert_eq!(parser.staged(), staged, "the next fragment is dropped");
        assert_eq!(parser.staging.len(), bytes);
        assert_eq!(parser.stats().dropped_fragments, 1);
        assert_eq!(parser.discont, [true; 2], "what follows says so");

        parser.store_mut().refuse = None;
        let mut got = 0;
        assert!(parser.take(|_, _| got += 1).unwrap().is_some());
        assert_eq!(got, staged, "what was staged before leaves whole");
    }

    /// "None free" keeps the samples staged; a refusal is an error, and the
    /// samples of that run are not offered again.
    #[test]
    fn a_store_with_none_free_waits_and_one_that_refuses_errors() {
        use crate::output::testing::Moody;

        let mut parser = FMp4Parser::<Moody>::new();
        parser.push(H264[0]).unwrap();
        parser.push(H264[1]).unwrap();
        let staged = parser.staged();
        assert!(staged > 0);

        parser.store_mut().refuse = Some(false);
        let mut got = 0;
        assert!(parser.take(|_, _| got += 1).unwrap().is_none());
        assert_eq!((got, parser.staged()), (0, staged), "still staged");

        parser.store_mut().refuse = None;
        assert!(parser.take(|_, _| got += 1).unwrap().is_some());
        assert_eq!(got, staged, "nothing lost while waiting");

        parser.push(H264[2]).unwrap();
        assert!(parser.staged() > 0);
        parser.store_mut().refuse = Some(true);
        let err = parser.take(|_, _| got += 1).unwrap_err().to_string();
        assert!(
            err.contains("refused") && err.contains("too large"),
            "{err}"
        );
        assert_eq!(parser.staged(), 0, "the refused run is gone, not retried");
    }
}
