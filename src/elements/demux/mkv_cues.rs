//! Parallax-owned Matroska cue index + shared reader for [`MkvDemux`].
//!
//! matroska-demuxer 0.8 mis-resolves `CueRelativePosition` against the
//! *first* cluster in its seek broad phase (ffmpeg-muxed files carry that
//! element), so its cue seek either errors or silently lands wrong. The old
//! fallback — rewind to byte 0 and skip below the target — re-parsed the
//! whole file per seek. Instead, this module reads the `Cues` element
//! itself with a small EBML walker *before* the crate ever sees the reader
//! (the same sidestep `mp4_extra.rs` performs on the mp4 crate), and
//! [`SharedReader`] keeps a second handle to the reader so `MkvDemux` can
//! reposition it at a cue's cluster directly.
//!
//! `CueRelativePosition` is deliberately ignored: landing mid-cluster would
//! skip the cluster's own Timestamp element and leave the parser's notion
//! of time stale, while landing at the cluster element start costs at most
//! one cluster of intra-cluster skipping — which the seek's per-track skip
//! performs anyway.
//!
//! Two more things the crate does not model are read here the same way:
//! each video track's rotation ([`scan_rotations`]) and the chapter list with
//! its edition and display flags ([`scan_chapters`]).
//!
//! [`MkvDemux`]: super::MkvDemux

use std::io::{Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex, PoisonError};

// Element IDs, raw (marker bit kept), per the Matroska spec.
const EBML_HEADER: u64 = 0x1A45_DFA3;
const SEGMENT: u64 = 0x1853_8067;
const SEEK_HEAD: u64 = 0x114D_9B74;
const SEEK: u64 = 0x4DBB;
const SEEK_ID: u64 = 0x53AB;
const SEEK_POSITION: u64 = 0x53AC;
const CUES: u64 = 0x1C53_BB6B;
const CUE_POINT: u64 = 0xBB;
const CUE_TIME: u64 = 0xB3;
const CUE_TRACK_POSITIONS: u64 = 0xB7;
const CUE_CLUSTER_POSITION: u64 = 0xF1;
const CUE_TRACK: u64 = 0xF7;
const CLUSTER: u64 = 0x1F43_B675;
const TRACKS: u64 = 0x1654_AE6B;
const TRACK_ENTRY: u64 = 0xAE;
const TRACK_NUMBER: u64 = 0xD7;
const VIDEO: u64 = 0xE0;
const PROJECTION: u64 = 0x7670;
const PROJECTION_TYPE: u64 = 0x7671;
const PROJECTION_POSE_ROLL: u64 = 0x7675;
const CHAPTERS: u64 = 0x1043_A770;
const EDITION_ENTRY: u64 = 0x45B9;
const EDITION_FLAG_HIDDEN: u64 = 0x45BD;
const EDITION_FLAG_DEFAULT: u64 = 0x45DB;
const CHAPTER_ATOM: u64 = 0xB6;
const CHAPTER_TIME_START: u64 = 0x91;
const CHAPTER_FLAG_HIDDEN: u64 = 0x98;
const CHAPTER_FLAG_ENABLED: u64 = 0x4598;
const CHAPTER_DISPLAY: u64 = 0x80;
const CHAP_STRING: u64 = 0x85;
const VOID: u64 = 0xEC;
const SIMPLE_BLOCK: u64 = 0xA3;
const BLOCK_GROUP: u64 = 0xA0;
const BLOCK: u64 = 0xA1;
const CRC32: u64 = 0xBF;

/// The most of one chapter title that is read: a title is a line of text,
/// and a length field is not a reason to allocate.
const MAX_TITLE: u64 = 4096;

/// One cue: a stream time and the absolute file offset of the Cluster
/// element that contains it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CueEntry {
    /// Cue time in Matroska ticks (the same unit as block timestamps).
    pub time_ticks: u64,
    /// Absolute offset of the target Cluster *element* (ID byte), i.e.
    /// `segment data offset + CueClusterPosition`.
    pub cluster_offset: u64,
}

/// One `CueTrackPositions` as the file states it: the track it indexes, and
/// where.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TrackCue {
    /// `CueTrack`. Mandatory in the format; `None` when a file leaves it out.
    pub track: Option<u64>,
    pub entry: CueEntry,
}

/// The landings a seek may use: the cues on `video`, or every cue when there
/// is no video track (#555).
///
/// A cue indexes one track's block, and only a video track's cue is a video
/// keyframe. mkvmerge writes cues for subtitle blocks, among others; taken
/// for video keyframes, a forward seek landed on one and reported it as the
/// landing, every track's skip floor went there while video waited for the
/// next real keyframe, and reverse playback scanned its cluster for a
/// keyframe that was not in it. A cue that names no track is kept: before
/// this every cue was, and such a file says nothing better.
///
/// The filter picks the *times*. Each kept time lands at the smallest
/// cluster any position at that time names, whichever track it indexes, so
/// one landing still covers every track's blocks from that time on.
pub(crate) fn cue_table(cues: &[TrackCue], video: Option<u64>) -> Vec<CueEntry> {
    let landings: std::collections::BTreeSet<u64> = cues
        .iter()
        .filter(|cue| video.is_none() || cue.track.is_none() || cue.track == video)
        .map(|cue| cue.entry.time_ticks)
        .collect();
    let mut table: Vec<CueEntry> = cues
        .iter()
        .filter(|cue| landings.contains(&cue.entry.time_ticks))
        .map(|cue| cue.entry)
        .collect();
    table.sort_by_key(|e| (e.time_ticks, e.cluster_offset));
    table.dedup_by_key(|e| e.time_ticks);
    if table.is_empty() && !cues.is_empty() {
        tracing::debug!(
            "mkvdemux: {} cues, none on the video track — seeking without an index",
            cues.len()
        );
    }
    table
}

/// Read the file's cues, tolerating anything. [`cue_table`] makes them the
/// table a seek reads.
///
/// Infallible by policy: any structural surprise returns the entries found
/// so far (usually none), and the seek path falls back to the crate. The
/// reader is rewound to the start before returning, whatever happened.
pub(crate) fn scan_cues<R: Read + Seek>(r: &mut R) -> Vec<TrackCue> {
    let entries = scan_cues_inner(r).unwrap_or_default();
    let _ = r.seek(SeekFrom::Start(0));
    entries
}

fn scan_cues_inner<R: Read + Seek>(r: &mut R) -> Option<Vec<TrackCue>> {
    let file_len = r.seek(SeekFrom::End(0)).ok()?;
    r.seek(SeekFrom::Start(0)).ok()?;

    // EBML header, skipped whole.
    let (id, size) = read_element_header(r)?;
    if id != EBML_HEADER {
        return None;
    }
    skip(r, size?)?;

    // Segment: everything below is offset-relative to its data start.
    let (id, size) = read_element_header(r)?;
    if id != SEGMENT {
        return None;
    }
    // An unknown segment size (live streams) still has a defined data
    // offset; the walk below is bounded by hitting the first Cluster.
    let _ = size;
    let segment_data_offset = pos(r)?;

    // Walk the segment's top level. A SeekHead may point straight at the
    // Cues (ffmpeg writes them at the end of the file); reaching a Cluster
    // without either means scanning the whole file — give up instead.
    let mut cues_offset: Option<u64> = None;
    loop {
        let at = pos(r)?;
        if at >= file_len {
            return None;
        }
        let (id, size) = read_element_header(r)?;
        match id {
            SEEK_HEAD => {
                if let Some(offset) = parse_seek_head(r, size?, segment_data_offset, CUES)? {
                    cues_offset = Some(offset);
                }
            }
            CUES => {
                return parse_cues(r, size?, segment_data_offset, file_len);
            }
            CLUSTER => match cues_offset {
                Some(offset) if offset < file_len => {
                    r.seek(SeekFrom::Start(offset)).ok()?;
                    let (id, size) = read_element_header(r)?;
                    if id != CUES {
                        return None;
                    }
                    return parse_cues(r, size?, segment_data_offset, file_len);
                }
                _ => return None,
            },
            _ => skip(r, size?)?,
        }
    }
}

/// SeekHead → the absolute offset of the `target` element, if indexed.
fn parse_seek_head<R: Read + Seek>(
    r: &mut R,
    size: u64,
    segment_data_offset: u64,
    target: u64,
) -> Option<Option<u64>> {
    let end = pos(r)? + size;
    let mut found = None;
    while pos(r)? < end {
        let (id, sz) = read_element_header(r)?;
        let sz = sz?;
        match id {
            SEEK => {
                let seek_end = pos(r)? + sz;
                let mut target_id = 0u64;
                let mut position = None;
                while pos(r)? < seek_end {
                    let (id, sz) = read_element_header(r)?;
                    let sz = sz?;
                    match id {
                        SEEK_ID => target_id = read_uint(r, sz)?,
                        SEEK_POSITION => position = Some(read_uint(r, sz)?),
                        _ => skip(r, sz)?,
                    }
                }
                if target_id == target
                    && let Some(p) = position
                {
                    // A position past what a file can hold is no entry,
                    // and does not erase one read before it.
                    if let Some(offset) = segment_data_offset.checked_add(p) {
                        found = Some(offset);
                    }
                }
            }
            _ => skip(r, sz)?,
        }
    }
    Some(found)
}

/// Cues → every bounds-checked track position, in file order.
fn parse_cues<R: Read + Seek>(
    r: &mut R,
    size: u64,
    segment_data_offset: u64,
    file_len: u64,
) -> Option<Vec<TrackCue>> {
    let end = pos(r)? + size;
    let mut entries = Vec::new();
    while pos(r)? < end {
        let (id, sz) = read_element_header(r)?;
        let sz = sz?;
        if id != CUE_POINT {
            skip(r, sz)?;
            continue;
        }
        let point_end = pos(r)? + sz;
        let mut time = None;
        // `CueTime` may follow the positions it times, so they wait for it.
        let mut positions: Vec<(Option<u64>, u64)> = Vec::new();
        while pos(r)? < point_end {
            let (id, sz) = read_element_header(r)?;
            let sz = sz?;
            match id {
                CUE_TIME => time = Some(read_uint(r, sz)?),
                CUE_TRACK_POSITIONS => {
                    let tp_end = pos(r)? + sz;
                    let mut track = None;
                    let mut cluster_pos = None;
                    while pos(r)? < tp_end {
                        let (id, sz) = read_element_header(r)?;
                        let sz = sz?;
                        match id {
                            CUE_TRACK => track = Some(read_uint(r, sz)?),
                            CUE_CLUSTER_POSITION => cluster_pos = Some(read_uint(r, sz)?),
                            _ => skip(r, sz)?,
                        }
                    }
                    if let Some(p) = cluster_pos {
                        positions.push((track, p));
                    }
                }
                _ => skip(r, sz)?,
            }
        }
        let Some(time_ticks) = time else {
            continue;
        };
        for (track, p) in positions {
            if let Some(cluster_offset) = segment_data_offset.checked_add(p)
                && cluster_offset < file_len
            {
                entries.push(TrackCue {
                    track,
                    entry: CueEntry {
                        time_ticks,
                        cluster_offset,
                    },
                });
            }
        }
    }
    Some(entries)
}

/// Each video track's rotation, by track number — the tracks that state one.
///
/// Matroska carries a rotation as `Video > Projection > ProjectionPoseRoll`,
/// which `matroska-demuxer` does not model, so it is read here, off the raw
/// file, the way the cues are (#327). Infallible by the same policy: a
/// surprise answers what was found, and the reader is rewound.
///
/// The roll is the angle the picture is turned by, counter-clockwise
/// positive (it is what ffmpeg writes from a display matrix, and what it
/// reports back negated as `rotation`); [`Rotation`](crate::format::Rotation)
/// is clockwise. Only a right angle is a rotation here — see that type.
pub(crate) fn scan_rotations<R: Read + Seek>(r: &mut R) -> Vec<(u64, crate::format::Rotation)> {
    let found = scan_rotations_inner(r).unwrap_or_default();
    let _ = r.seek(SeekFrom::Start(0));
    found
}

fn scan_rotations_inner<R: Read + Seek>(r: &mut R) -> Option<Vec<(u64, crate::format::Rotation)>> {
    let file_len = r.seek(SeekFrom::End(0)).ok()?;
    r.seek(SeekFrom::Start(0)).ok()?;
    let (id, size) = read_element_header(r)?;
    if id != EBML_HEADER {
        return None;
    }
    skip(r, size?)?;
    let (id, _) = read_element_header(r)?;
    if id != SEGMENT {
        return None;
    }
    // The track table comes before the first Cluster in every file a muxer
    // writes in one pass; one that put it after is not walked for.
    loop {
        if pos(r)? >= file_len {
            return None;
        }
        let (id, size) = read_element_header(r)?;
        match id {
            TRACKS => {
                let end = pos(r)?.checked_add(size?)?.min(file_len);
                let mut found = Vec::new();
                // What a damaged table held before the damage is still
                // what those tracks said: a step that fails ends the walk,
                // not the answer.
                let step = |r: &mut R, found: &mut Vec<_>| -> Option<bool> {
                    if pos(r)? >= end {
                        return Some(false);
                    }
                    let (id, size) = read_element_header(r)?;
                    let size = size?;
                    if id == TRACK_ENTRY {
                        let entry_end = pos(r)?.checked_add(size)?.min(end);
                        if let Some(entry) = track_rotation(r, entry_end) {
                            found.push(entry);
                        }
                        r.seek(SeekFrom::Start(entry_end)).ok()?;
                    } else {
                        skip(r, size)?;
                    }
                    Some(true)
                };
                while step(r, &mut found) == Some(true) {}
                return Some(found);
            }
            CLUSTER => return None,
            _ => skip(r, size?)?,
        }
    }
}

/// One TrackEntry: its number and its roll, if it has both.
fn track_rotation<R: Read + Seek>(r: &mut R, end: u64) -> Option<(u64, crate::format::Rotation)> {
    let mut number = None;
    let mut roll = None;
    while pos(r)? < end {
        let (id, size) = read_element_header(r)?;
        let size = size?;
        let next = pos(r)?.checked_add(size)?;
        match id {
            TRACK_NUMBER => number = read_uint(r, size),
            VIDEO => roll = flat_roll(r, next.min(end)),
            _ => {}
        }
        r.seek(SeekFrom::Start(next)).ok()?;
    }
    Some((number?, rotation_of_roll(roll?)?))
}

/// The roll of the `Projection` under the `Video` element the reader is
/// inside of, which ends at `end` — if the picture is a flat one.
///
/// `ProjectionType` 0 (rectangular, and the default when absent) is an
/// ordinary picture, and its roll is how to turn it: what ffmpeg writes for
/// a display matrix. Any other type is a sphere or a mesh, whose roll
/// orients the *projection*; turning the flat frame by it would be wrong.
fn flat_roll<R: Read + Seek>(r: &mut R, end: u64) -> Option<f64> {
    while pos(r)? < end {
        let (id, size) = read_element_header(r)?;
        let next = pos(r)?.checked_add(size?)?.min(end);
        if id != PROJECTION {
            r.seek(SeekFrom::Start(next)).ok()?;
            continue;
        }
        let mut kind = 0;
        let mut roll = None;
        while pos(r)? < next {
            let (id, size) = read_element_header(r)?;
            let size = size?;
            let after = pos(r)?.checked_add(size)?;
            match id {
                PROJECTION_TYPE => kind = read_uint(r, size)?,
                PROJECTION_POSE_ROLL => roll = read_float(r, size),
                _ => {}
            }
            r.seek(SeekFrom::Start(after)).ok()?;
        }
        return if kind == 0 { roll } else { None };
    }
    None
}

/// The file's chapters, in time order: the top-level atoms of the edition
/// a player shows (#327).
///
/// `matroska-demuxer` reads chapters but none of their flags, so the list is
/// read here, off the raw file. The edition is the one flagged default
/// (`EditionFlagDefault`), else the first; an edition flagged hidden is not
/// offered either way. An atom flagged hidden (`ChapterFlagHidden`) or not
/// enabled (`ChapterFlagEnabled` 0) is left out. Nested atoms (sub-chapters)
/// are not part of the list. A title is the first of the atom's displays
/// that carries a `ChapString`.
///
/// The Chapters element is found before the first Cluster, or through the
/// first SeekHead; one that is neither is not looked for — that would mean
/// reading the whole file — and the answer is then `None`, which is not
/// "no chapters": the caller asks `matroska-demuxer`, which follows a
/// SeekHead's own SeekHead and walks a file that has none, and takes its
/// unfiltered list (review of #528). Infallible by the policy of the scans
/// above: a damaged edition ends the walk, the editions read whole before
/// it are still chosen from, and the reader is rewound.
pub(crate) fn scan_chapters<R: Read + Seek>(r: &mut R) -> Option<Vec<super::Chapter>> {
    let found = scan_chapters_inner(r);
    let _ = r.seek(SeekFrom::Start(0));
    found
}

fn scan_chapters_inner<R: Read + Seek>(r: &mut R) -> Option<Vec<super::Chapter>> {
    let file_len = r.seek(SeekFrom::End(0)).ok()?;
    r.seek(SeekFrom::Start(0)).ok()?;
    let (id, size) = read_element_header(r)?;
    if id != EBML_HEADER {
        return None;
    }
    skip(r, size?)?;
    let (id, _) = read_element_header(r)?;
    if id != SEGMENT {
        return None;
    }
    let segment_data_offset = pos(r)?;
    let mut indexed: Option<u64> = None;
    loop {
        if pos(r)? >= file_len {
            return None;
        }
        let (id, size) = read_element_header(r)?;
        match id {
            SEEK_HEAD => {
                if let Some(offset) = parse_seek_head(r, size?, segment_data_offset, CHAPTERS)? {
                    indexed = Some(offset);
                }
            }
            CHAPTERS => return Some(parse_chapters(r, size?, file_len)),
            CLUSTER => {
                let offset = indexed.filter(|&offset| offset < file_len)?;
                r.seek(SeekFrom::Start(offset)).ok()?;
                let (id, size) = read_element_header(r)?;
                if id != CHAPTERS {
                    return None;
                }
                return Some(parse_chapters(r, size?, file_len));
            }
            _ => skip(r, size?)?,
        }
    }
}

/// One edition as read: its flags and its top-level chapters.
struct Edition {
    default: bool,
    hidden: bool,
    chapters: Vec<super::Chapter>,
}

/// The Chapters element the reader is inside of → the chosen edition's
/// chapters, in time order.
fn parse_chapters<R: Read + Seek>(r: &mut R, size: u64, file_len: u64) -> Vec<super::Chapter> {
    let mut editions = Vec::new();
    let mut walk = || -> Option<()> {
        let end = pos(r)?.checked_add(size)?.min(file_len);
        while pos(r)? < end {
            let (id, size) = read_element_header(r)?;
            let next = pos(r)?.checked_add(size?)?.min(end);
            if id == EDITION_ENTRY {
                editions.push(edition(r, next)?);
            }
            r.seek(SeekFrom::Start(next)).ok()?;
        }
        Some(())
    };
    let _ = walk();
    let Some(chosen) = editions
        .iter()
        .position(|e| e.default && !e.hidden)
        .or_else(|| editions.iter().position(|e| !e.hidden))
    else {
        return Vec::new();
    };
    let mut chapters = editions.swap_remove(chosen).chapters;
    chapters.sort_by_key(|c| c.start);
    chapters
}

/// One EditionEntry, which ends at `end`.
fn edition<R: Read + Seek>(r: &mut R, end: u64) -> Option<Edition> {
    let mut edition = Edition {
        default: false,
        hidden: false,
        chapters: Vec::new(),
    };
    while pos(r)? < end {
        let (id, size) = read_element_header(r)?;
        let size = size?;
        let next = pos(r)?.checked_add(size)?.min(end);
        match id {
            EDITION_FLAG_DEFAULT => edition.default = read_uint(r, size)? == 1,
            EDITION_FLAG_HIDDEN => edition.hidden = read_uint(r, size)? == 1,
            CHAPTER_ATOM => {
                if let Some(chapter) = atom(r, next)? {
                    edition.chapters.push(chapter);
                }
            }
            _ => {}
        }
        r.seek(SeekFrom::Start(next)).ok()?;
    }
    Some(edition)
}

/// One ChapterAtom, which ends at `end`: `Some(None)` for one that is not
/// shown — hidden, disabled, or with no start.
fn atom<R: Read + Seek>(r: &mut R, end: u64) -> Option<Option<super::Chapter>> {
    let mut start = None;
    let mut hidden = false;
    let mut enabled = true;
    let mut title = None;
    while pos(r)? < end {
        let (id, size) = read_element_header(r)?;
        let size = size?;
        let next = pos(r)?.checked_add(size)?.min(end);
        match id {
            CHAPTER_TIME_START => start = Some(read_uint(r, size)?),
            CHAPTER_FLAG_HIDDEN => hidden = read_uint(r, size)? == 1,
            CHAPTER_FLAG_ENABLED => enabled = read_uint(r, size)? != 0,
            CHAPTER_DISPLAY if title.is_none() => title = display_string(r, next),
            _ => {}
        }
        r.seek(SeekFrom::Start(next)).ok()?;
    }
    let shown = !hidden && enabled;
    Some(start.filter(|_| shown).map(|start| super::Chapter {
        // `ChapterTimeStart` is nanoseconds, whatever the segment's
        // timestamp scale.
        start: crate::clock::ClockTime::from_nanos(start),
        title: title.unwrap_or_default(),
    }))
}

/// The `ChapString` of the ChapterDisplay the reader is inside of.
fn display_string<R: Read + Seek>(r: &mut R, end: u64) -> Option<String> {
    while pos(r)? < end {
        let (id, size) = read_element_header(r)?;
        let size = size?;
        let next = pos(r)?.checked_add(size)?.min(end);
        if id == CHAP_STRING {
            let mut bytes = vec![0; size.min(MAX_TITLE).min(next.saturating_sub(pos(r)?)) as usize];
            r.read_exact(&mut bytes).ok()?;
            // A title cut at `MAX_TITLE` can end inside a character: keep
            // what is whole rather than end it in U+FFFD.
            if (bytes.len() as u64) < size
                && let Err(e) = std::str::from_utf8(&bytes)
                && e.error_len().is_none()
            {
                bytes.truncate(e.valid_up_to());
            }
            // An EBML string may be padded with zero bytes.
            let text = String::from_utf8_lossy(&bytes);
            return Some(text.trim_end_matches('\0').to_owned());
        }
        r.seek(SeekFrom::Start(next)).ok()?;
    }
    None
}

/// An EBML float: 4 or 8 bytes, big-endian. (Zero bytes is 0.0.)
fn read_float<R: Read>(r: &mut R, size: u64) -> Option<f64> {
    match size {
        0 => Some(0.0),
        4 => Some(f64::from(f32::from_bits(read_uint(r, 4)? as u32))),
        8 => Some(f64::from_bits(read_uint(r, 8)?)),
        _ => None,
    }
}

/// A roll in degrees, counter-clockwise positive, as a clockwise right
/// angle. Anything that is not within half a degree of one is `None`.
fn rotation_of_roll(roll: f64) -> Option<crate::format::Rotation> {
    if !roll.is_finite() {
        return None;
    }
    let clockwise = (-roll).rem_euclid(360.0);
    let quarter = (clockwise / 90.0).round();
    if (clockwise - quarter * 90.0).abs() > 0.5 {
        return None;
    }
    crate::format::Rotation::from_degrees((quarter as u16 % 4) * 90)
}

/// The first bytes of each track's first frame, by track number: what a
/// codec says about itself only in its bitstream. VP9 in WebM states its bit
/// depth nowhere else — no `CodecPrivate`, and `BitsPerChannel` is optional
/// and ffmpeg does not write it — and the first frame of a track is a
/// keyframe, whose header does (#324).
///
/// From the first [`FIRST_FRAME_CLUSTERS`] clusters, and only unlaced
/// blocks (video is not laced). At most [`FIRST_FRAME_BYTES`] of each. Empty
/// when the file is not Matroska or has no such blocks; the reader is left
/// at the start.
pub(crate) fn scan_first_frames<R: Read + Seek>(r: &mut R) -> Vec<(u64, Vec<u8>)> {
    let mut found = Vec::new();
    let _ = scan_first_frames_inner(r, &mut found);
    let _ = r.seek(SeekFrom::Start(0));
    found
}

/// How many clusters [`scan_first_frames`] reads: the first holds a frame
/// of every track in a file muxed for playback.
const FIRST_FRAME_CLUSTERS: usize = 4;

/// What [`scan_first_frames`] keeps of a frame: more than any codec's
/// leading header needs.
const FIRST_FRAME_BYTES: usize = 64;

fn scan_first_frames_inner<R: Read + Seek>(
    r: &mut R,
    found: &mut Vec<(u64, Vec<u8>)>,
) -> Option<()> {
    let file_len = r.seek(SeekFrom::End(0)).ok()?;
    r.seek(SeekFrom::Start(0)).ok()?;
    let (id, size) = read_element_header(r)?;
    if id != EBML_HEADER {
        return None;
    }
    skip(r, size?)?;
    let (id, _) = read_element_header(r)?;
    if id != SEGMENT {
        return None;
    }
    let mut clusters = 0;
    while clusters < FIRST_FRAME_CLUSTERS && pos(r)? < file_len {
        let (id, size) = read_element_header(r)?;
        if id != CLUSTER {
            skip(r, size?)?;
            continue;
        }
        clusters += 1;
        // A live file's clusters may say no size: such a cluster runs until
        // the next one starts, which this walk meets as a child.
        let end = size
            .and_then(|size| pos(r)?.checked_add(size))
            .unwrap_or(file_len)
            .min(file_len);
        while pos(r)? < end {
            let at = pos(r)?;
            let (id, size) = read_element_header(r)?;
            match id {
                // The next cluster, after one of unknown size: the outer
                // walk reads it again.
                CLUSTER => {
                    r.seek(SeekFrom::Start(at)).ok()?;
                    break;
                }
                BLOCK_GROUP => {
                    let group_end = pos(r)?.checked_add(size?)?.min(end);
                    while pos(r)? < group_end {
                        let (id, size) = read_element_header(r)?;
                        let size = size?;
                        if id == BLOCK {
                            let block_end = pos(r)?.checked_add(size)?;
                            first_frame(r, size, found)?;
                            r.seek(SeekFrom::Start(block_end)).ok()?;
                        } else {
                            skip(r, size)?;
                        }
                    }
                    r.seek(SeekFrom::Start(group_end)).ok()?;
                }
                SIMPLE_BLOCK => {
                    let size = size?;
                    let block_end = pos(r)?.checked_add(size)?;
                    first_frame(r, size, found)?;
                    r.seek(SeekFrom::Start(block_end)).ok()?;
                }
                _ => skip(r, size?)?,
            }
        }
    }
    Some(())
}

/// A block's track and, the first time that track is met, the head of its
/// frame. The reader is inside the block, `size` bytes from its end.
fn first_frame<R: Read + Seek>(
    r: &mut R,
    size: u64,
    found: &mut Vec<(u64, Vec<u8>)>,
) -> Option<()> {
    let start = pos(r)?;
    let track = read_vint(r, true)?;
    // Timecode (2) and flags (1).
    let mut header = [0u8; 3];
    r.read_exact(&mut header).ok()?;
    let laced = header[2] & 0x06 != 0;
    if laced || found.iter().any(|(seen, _)| *seen == track) {
        return Some(());
    }
    let left = start.checked_add(size)?.checked_sub(pos(r)?)?;
    let mut head = vec![0u8; left.min(FIRST_FRAME_BYTES as u64) as usize];
    r.read_exact(&mut head).ok()?;
    found.push((track, head));
    Some(())
}

/// One element header: raw ID (marker kept) and size (`None` = unknown).
fn read_element_header<R: Read>(r: &mut R) -> Option<(u64, Option<u64>)> {
    let id = read_vint(r, false)?;
    let size = read_vint_size(r)?;
    Some((id, size))
}

/// EBML variable-length integer. `strip_marker` removes the length-marker
/// bit (sizes); IDs keep it (that is how they are written in the spec).
fn read_vint<R: Read>(r: &mut R, strip_marker: bool) -> Option<u64> {
    let mut first = [0u8; 1];
    r.read_exact(&mut first).ok()?;
    let byte = first[0];
    if byte == 0 {
        return None;
    }
    let extra = byte.leading_zeros() as usize;
    if extra > 7 {
        return None;
    }
    let mut value = if strip_marker {
        u64::from(byte & (0x7F >> extra))
    } else {
        u64::from(byte)
    };
    for _ in 0..extra {
        let mut next = [0u8; 1];
        r.read_exact(&mut next).ok()?;
        value = (value << 8) | u64::from(next[0]);
    }
    Some(value)
}

/// A size vint; all-ones payload means "unknown size" (`None`).
fn read_vint_size<R: Read>(r: &mut R) -> Option<Option<u64>> {
    let mut first = [0u8; 1];
    r.read_exact(&mut first).ok()?;
    let byte = first[0];
    if byte == 0 {
        return None;
    }
    let extra = byte.leading_zeros() as usize;
    if extra > 7 {
        return None;
    }
    let mut value = u64::from(byte & (0x7F >> extra));
    let mut all_ones = value == u64::from(0x7Fu8 >> extra);
    for _ in 0..extra {
        let mut next = [0u8; 1];
        r.read_exact(&mut next).ok()?;
        all_ones &= next[0] == 0xFF;
        value = (value << 8) | u64::from(next[0]);
    }
    Some(if all_ones { None } else { Some(value) })
}

/// Big-endian unsigned integer payload (0–8 bytes).
fn read_uint<R: Read>(r: &mut R, size: u64) -> Option<u64> {
    if size > 8 {
        return None;
    }
    let mut value = 0u64;
    for _ in 0..size {
        let mut b = [0u8; 1];
        r.read_exact(&mut b).ok()?;
        value = (value << 8) | u64::from(b[0]);
    }
    Some(value)
}

fn skip<R: Seek>(r: &mut R, size: u64) -> Option<()> {
    r.seek(SeekFrom::Current(size as i64)).ok()?;
    Some(())
}

fn pos<R: Seek>(r: &mut R) -> Option<u64> {
    r.stream_position().ok()
}

/// A cloneable `Read + Seek` handle over one underlying reader.
///
/// One clone goes into `MatroskaFile::open`, the other stays on `MkvDemux`
/// so a cue seek can reposition the stream directly. Both handles live on
/// the single demuxer task, so the mutex is never contended — it exists to
/// make the type `Send` and the sharing sound.
#[derive(Debug)]
pub struct SharedReader<R>(Arc<Mutex<R>>);

impl<R> SharedReader<R> {
    pub(crate) fn new(inner: R) -> Self {
        Self(Arc::new(Mutex::new(inner)))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, R> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<R> Clone for SharedReader<R> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<R: Read> Read for SharedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.lock().read(buf)
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> std::io::Result<()> {
        self.lock().read_exact(buf)
    }
}

impl<R: Seek> Seek for SharedReader<R> {
    fn seek(&mut self, from: SeekFrom) -> std::io::Result<u64> {
        self.lock().seek(from)
    }

    // The forwards below matter when the inner reader is a `BufReader`: the
    // trait defaults would reach it as plain `seek` calls, and
    // `BufReader::seek` discards its buffer. matroska-demuxer calls
    // `stream_position()` on every frame (`remaining_len`) and seeks by small
    // deltas between blocks, so without these the 1 MiB buffer is thrown away
    // and refilled several times per frame (#195).

    fn stream_position(&mut self) -> std::io::Result<u64> {
        self.lock().stream_position()
    }

    fn seek_relative(&mut self, offset: i64) -> std::io::Result<()> {
        self.lock().seek_relative(offset)
    }
}

// The 0xEC/0xBF constants document the IDs the walker tolerates by falling
// into the generic skip arm; referenced here so they stay named.
const _: [u64; 2] = [VOID, CRC32];

#[cfg(test)]
mod tests {
    use super::rotation_tests::{el, file};
    use super::*;
    use std::io::Cursor;

    const H264_AAC_MKV: &[u8] = include_bytes!("../../../tests/fixtures/tiny_h264_aac.mkv");
    const VP9_OPUS_WEBM: &[u8] = include_bytes!("../../../tests/fixtures/tiny_vp9_opus.webm");
    const VP8_VORBIS_WEBM: &[u8] = include_bytes!("../../../tests/fixtures/tiny_vp8_vorbis.webm");

    fn cues(data: &[u8]) -> Vec<CueEntry> {
        cue_table(&scan_cues(&mut Cursor::new(data.to_vec())), None)
    }

    #[test]
    fn h264_fixture_cue_table_is_exact() {
        // ffmpeg wrote 4 cue points over 2 clusters; the offsets are the
        // Cluster element starts (verified against a raw EBML dump).
        let entries = cues(H264_AAC_MKV);
        assert_eq!(entries.len(), 4, "{entries:?}");
        let times: Vec<u64> = entries.iter().map(|e| e.time_ticks).collect();
        assert_eq!(times, [0, 500, 1000, 1500]);
        assert_eq!(entries[0].cluster_offset, entries[1].cluster_offset);
        assert_eq!(entries[2].cluster_offset, entries[3].cluster_offset);
        assert!(entries[1].cluster_offset < entries[2].cluster_offset);
    }

    #[test]
    fn webm_fixtures_have_cues() {
        for (name, data) in [("vp9", VP9_OPUS_WEBM), ("vp8", VP8_VORBIS_WEBM)] {
            let entries = cues(data);
            assert!(!entries.is_empty(), "{name}: no cues found");
            assert_eq!(entries[0].time_ticks, 0, "{name}: first cue at 0");
            for pair in entries.windows(2) {
                assert!(pair[0].time_ticks <= pair[1].time_ticks, "{name}: sorted");
            }
        }
    }

    /// A cue point: its time and `(track, cluster position)` pairs, a
    /// `None` track leaving `CueTrack` out.
    fn cue_point(time: u8, positions: &[(Option<u8>, u8)]) -> Vec<u8> {
        let mut point = el(&[0xB3], &[time]);
        for (track, cluster) in positions {
            let mut tp = track.map(|t| el(&[0xF7], &[t])).unwrap_or_default();
            tp.extend(el(&[0xF1], &[*cluster]));
            point.extend(el(&[0xB7], &tp));
        }
        el(&[0xBB], &point)
    }

    /// `(time, cluster offset from the lowest landing)` for each landing.
    fn landings(table: Vec<CueEntry>) -> Vec<(u64, u64)> {
        let base = table.iter().map(|e| e.cluster_offset).min().unwrap_or(0);
        table
            .iter()
            .map(|e| (e.time_ticks, e.cluster_offset - base))
            .collect()
    }

    /// Only the video track's cues are keyframe landings (#555). Here track
    /// 1 is video, 2 audio and 3 subtitles: the cue at 70 indexes a subtitle
    /// block, which a seek used to take for a video keyframe.
    #[test]
    fn only_the_video_tracks_cues_are_landings() {
        let mut points = cue_point(0, &[(Some(1), 0), (Some(2), 0)]);
        points.extend(cue_point(70, &[(Some(3), 5)]));
        points.extend(cue_point(100, &[(Some(1), 9), (Some(2), 5)]));
        let data = file(&el(&[0x1C, 0x53, 0xBB, 0x6B], &points));
        let all = scan_cues(&mut Cursor::new(data));
        assert_eq!(all.len(), 5, "{all:?}");

        // Video picks the times; the landing is the point's smallest
        // cluster, which covers the audio block that sits before the
        // keyframe's (review 1001).
        assert_eq!(landings(cue_table(&all, Some(1))), [(0, 0), (100, 5)]);
        // No video track: every cue, one per time, the smallest cluster.
        assert_eq!(landings(cue_table(&all, None)), [(0, 0), (70, 5), (100, 5)]);
    }

    /// A cue that leaves out `CueTrack` says nothing better than before,
    /// when every cue was a landing: it stays one.
    #[test]
    fn a_cue_that_names_no_track_stays_a_landing() {
        let points = [cue_point(0, &[(Some(1), 0)]), cue_point(40, &[(None, 3)])].concat();
        let data = file(&el(&[0x1C, 0x53, 0xBB, 0x6B], &points));
        let all = scan_cues(&mut Cursor::new(data));
        assert_eq!(landings(cue_table(&all, Some(1))), [(0, 0), (40, 3)]);
    }

    #[test]
    fn scan_rewinds_the_reader_and_tolerates_garbage() {
        let mut cursor = Cursor::new(H264_AAC_MKV.to_vec());
        let _ = scan_cues(&mut cursor);
        assert_eq!(cursor.position(), 0, "reader handed onward at the start");

        assert!(cues(b"not matroska at all").is_empty());
        assert!(cues(&[]).is_empty());
        // Truncated header: valid EBML magic, then nothing.
        assert!(cues(&[0x1A, 0x45, 0xDF, 0xA3]).is_empty());
    }

    #[test]
    fn shared_reader_clones_share_position() {
        let mut a = SharedReader::new(Cursor::new(vec![1u8, 2, 3, 4]));
        let mut b = a.clone();
        let mut buf = [0u8; 2];
        a.read_exact(&mut buf).unwrap();
        assert_eq!(buf, [1, 2]);
        b.read_exact(&mut buf).unwrap();
        assert_eq!(buf, [3, 4], "clone continues where the other stopped");
        b.seek(SeekFrom::Start(1)).unwrap();
        a.read_exact(&mut buf).unwrap();
        assert_eq!(buf, [2, 3], "seek through one handle moves both");
    }

    /// `stream_position()` must reach `BufReader`'s no-discard override.
    /// Before the forward existed, the trait default turned it into
    /// `seek(Current(0))`, which discards the BufReader buffer — the next
    /// read then hit the inner reader again (#195).
    #[test]
    fn shared_reader_stream_position_keeps_bufreader_buffer() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingReader {
            inner: Cursor<Vec<u8>>,
            reads: Arc<AtomicUsize>,
        }
        impl Read for CountingReader {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.reads.fetch_add(1, Ordering::Relaxed);
                self.inner.read(buf)
            }
        }
        impl Seek for CountingReader {
            fn seek(&mut self, from: SeekFrom) -> std::io::Result<u64> {
                self.inner.seek(from)
            }
        }

        let reads = Arc::new(AtomicUsize::new(0));
        let counting = CountingReader {
            inner: Cursor::new(vec![0u8; 4096]),
            reads: reads.clone(),
        };
        let mut r = SharedReader::new(std::io::BufReader::with_capacity(1024, counting));

        let mut buf = [0u8; 10];
        r.read_exact(&mut buf).unwrap();
        assert_eq!(reads.load(Ordering::Relaxed), 1, "one buffered fill");

        for _ in 0..3 {
            assert_eq!(r.stream_position().unwrap(), 10);
        }
        r.read_exact(&mut buf).unwrap();
        assert_eq!(
            reads.load(Ordering::Relaxed),
            1,
            "stream_position must not discard the BufReader buffer"
        );

        r.seek_relative(100).unwrap();
        r.read_exact(&mut buf).unwrap();
        assert_eq!(
            reads.load(Ordering::Relaxed),
            1,
            "small forward seek_relative stays inside the buffer"
        );
    }
}

#[cfg(test)]
mod rotation_tests {
    use super::*;
    use crate::format::Rotation;
    use std::io::Cursor;

    #[test]
    fn a_roll_is_counter_clockwise_and_a_rotation_is_not() {
        assert_eq!(rotation_of_roll(0.0), Some(Rotation::None));
        assert_eq!(rotation_of_roll(-90.0), Some(Rotation::Cw90));
        assert_eq!(rotation_of_roll(90.0), Some(Rotation::Cw270));
        assert_eq!(rotation_of_roll(180.0), Some(Rotation::Cw180));
        assert_eq!(rotation_of_roll(-180.0), Some(Rotation::Cw180));
        assert_eq!(rotation_of_roll(270.0), Some(Rotation::Cw90));
        // What a float round trip leaves of a right angle is still one.
        assert_eq!(rotation_of_roll(-89.9999), Some(Rotation::Cw90));
        assert_eq!(rotation_of_roll(359.9), Some(Rotation::None));
        // A tilt is not a rotation this tree can apply.
        assert_eq!(rotation_of_roll(45.0), None);
        assert_eq!(rotation_of_roll(f64::NAN), None);
    }

    /// An element: id bytes, a one-byte size, the payload.
    pub(super) fn el(id: &[u8], payload: &[u8]) -> Vec<u8> {
        assert!(payload.len() < 127);
        let mut out = id.to_vec();
        out.push(0x80 | payload.len() as u8);
        out.extend_from_slice(payload);
        out
    }

    /// An EBML header and a segment holding `children`.
    pub(super) fn file(tracks: &[u8]) -> Vec<u8> {
        let mut out = el(&[0x1A, 0x45, 0xDF, 0xA3], &[]);
        out.extend(el(&[0x18, 0x53, 0x80, 0x67], tracks));
        out
    }

    #[test]
    fn the_roll_is_found_under_video_projection_by_track() {
        let roll = el(&[0x76, 0x75], &(-90.0f64).to_be_bytes());
        let projection = el(&[0x76, 0x70], &roll);
        let mut video = el(&[0xB0], &[0x40]); // PixelWidth, skipped
        video.extend(projection);
        let mut entry = el(&[0xD7], &[2]);
        entry.extend(el(&[0xE0], &video));
        // A second track with no projection says nothing.
        let other = el(&[0xD7], &[1]);
        let mut tracks = el(&[0xAE], &other);
        tracks.extend(el(&[0xAE], &entry));
        let data = file(&el(&[0x16, 0x54, 0xAE, 0x6B], &tracks));

        let mut reader = Cursor::new(data);
        assert_eq!(scan_rotations(&mut reader), vec![(2, Rotation::Cw90)]);
        assert_eq!(reader.position(), 0, "rewound for the demuxer");
    }

    /// A 360° picture's roll orients its sphere; the flat frame is not
    /// turned by it. A type that says "rectangular" is the ordinary case.
    #[test]
    fn a_roll_of_a_projection_that_is_not_flat_turns_nothing() {
        let scan = |kind: Option<u8>, type_first: bool| {
            let roll = el(&[0x76, 0x75], &90.0f64.to_be_bytes());
            let kind = kind.map(|k| el(&[0x76, 0x71], &[k])).unwrap_or_default();
            let inside = if type_first {
                [kind, roll].concat()
            } else {
                [roll, kind].concat()
            };
            let mut entry = el(&[0xD7], &[1]);
            entry.extend(el(&[0xE0], &el(&[0x76, 0x70], &inside)));
            let data = file(&el(&[0x16, 0x54, 0xAE, 0x6B], &el(&[0xAE], &entry)));
            scan_rotations(&mut Cursor::new(data))
        };
        for type_first in [true, false] {
            assert_eq!(scan(Some(0), type_first), vec![(1, Rotation::Cw270)]);
            // Equirectangular, cubemap, mesh.
            for kind in [1, 2, 3] {
                assert!(scan(Some(kind), type_first).is_empty(), "type {kind}");
            }
        }
        assert_eq!(scan(None, true), vec![(1, Rotation::Cw270)]);
    }

    /// A table cut short after a whole entry still answers that entry.
    #[test]
    fn what_was_read_before_the_damage_is_kept() {
        let roll = el(&[0x76, 0x75], &180.0f64.to_be_bytes());
        let mut entry = el(&[0xD7], &[1]);
        entry.extend(el(&[0xE0], &el(&[0x76, 0x70], &roll)));
        let mut tracks = el(&[0xAE], &entry);
        // A second entry whose declared size runs past what is there, in
        // an unknown-size form the walk cannot step over.
        tracks.extend([0xAE, 0xFF]);
        let data = file(&el(&[0x16, 0x54, 0xAE, 0x6B], &tracks));
        assert_eq!(
            scan_rotations(&mut Cursor::new(data)),
            vec![(1, Rotation::Cw180)]
        );
    }

    #[test]
    fn a_four_byte_roll_and_a_broken_file_are_both_taken_in_stride() {
        let roll = el(&[0x76, 0x75], &180.0f32.to_be_bytes());
        let video = el(&[0x76, 0x70], &roll);
        let mut entry = el(&[0xD7], &[1]);
        entry.extend(el(&[0xE0], &video));
        let data = file(&el(&[0x16, 0x54, 0xAE, 0x6B], &el(&[0xAE], &entry)));
        assert_eq!(
            scan_rotations(&mut Cursor::new(data.clone())),
            vec![(1, Rotation::Cw180)]
        );

        // Cut anywhere, it answers something and does not panic.
        for cut in 0..data.len() {
            let _ = scan_rotations(&mut Cursor::new(data[..cut].to_vec()));
        }
        assert!(scan_rotations(&mut Cursor::new(b"not matroska".to_vec())).is_empty());
    }

    /// A block: track number as a one-byte vint, timecode, flags, frame.
    fn block(track: u8, flags: u8, frame: &[u8]) -> Vec<u8> {
        [&[0x80 | track, 0, 0, flags][..], frame].concat()
    }

    /// Each track's first frame, from a SimpleBlock or a BlockGroup's
    /// Block, and not from a laced block (#324).
    #[test]
    fn the_first_frame_of_each_track_is_found() {
        let mut cluster = el(&[0xE7], &[0]); // Timestamp, skipped
        cluster.extend(el(&[0xA3], &block(2, 0x06, b"laced"))); // EBML lacing
        cluster.extend(el(&[0xA3], &block(1, 0x80, b"first of 1")));
        cluster.extend(el(&[0xA0], &el(&[0xA1], &block(2, 0, b"first of 2"))));
        cluster.extend(el(&[0xA3], &block(1, 0, b"second of 1")));
        let data = file(&el(&[0x1F, 0x43, 0xB6, 0x75], &cluster));

        let mut reader = Cursor::new(data);
        assert_eq!(
            scan_first_frames(&mut reader),
            vec![(1, b"first of 1".to_vec()), (2, b"first of 2".to_vec())]
        );
        assert_eq!(reader.position(), 0, "rewound for the demuxer");
    }

    /// A live file's cluster may say no size; the next cluster ends it.
    #[test]
    fn a_cluster_of_unknown_size_ends_where_the_next_begins() {
        let mut data = file(&[]);
        // Clusters after the (empty) segment header, the first of unknown
        // size written in eight bytes.
        data.extend([
            0x1F, 0x43, 0xB6, 0x75, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        ]);
        data.extend(el(&[0xA3], &block(1, 0, b"video")));
        data.extend(el(
            &[0x1F, 0x43, 0xB6, 0x75],
            &el(&[0xA3], &block(2, 0, b"audio")),
        ));
        // The segment above was written with no payload; give it an unknown
        // size so the clusters are its children.
        let segment = data
            .windows(4)
            .position(|w| w == [0x18, 0x53, 0x80, 0x67])
            .unwrap();
        data[segment + 4] = 0xFF;

        assert_eq!(
            scan_first_frames(&mut Cursor::new(data)),
            vec![(1, b"video".to_vec()), (2, b"audio".to_vec())]
        );
        assert!(scan_first_frames(&mut Cursor::new(b"not matroska".to_vec())).is_empty());
    }
}

#[cfg(test)]
mod chapter_tests {
    use super::rotation_tests::el;
    use super::*;
    use std::io::Cursor;

    /// An element of any size: an eight-byte size field.
    fn big(id: &[u8], payload: &[u8]) -> Vec<u8> {
        let mut out = id.to_vec();
        out.push(0x01);
        out.extend_from_slice(&(payload.len() as u64).to_be_bytes()[1..]);
        out.extend_from_slice(payload);
        out
    }

    /// A ChapterAtom: start in ms, a title, and the flags given.
    fn chapter(ms: u64, title: &str, flags: &[(&[u8], u8)]) -> Vec<u8> {
        let mut atom = el(&[0x73, 0xC4], &[1]); // ChapterUID, skipped
        atom.extend(el(&[0x91], &(ms * 1_000_000).to_be_bytes()));
        for (id, value) in flags {
            atom.extend(el(id, &[*value]));
        }
        let mut display = big(&[0x85], title.as_bytes());
        display.extend(el(&[0x43, 0x7C], b"eng"));
        atom.extend(big(&[0x80], &display));
        big(&[0xB6], &atom)
    }

    fn edition(flags: &[(&[u8], u8)], atoms: &[Vec<u8>]) -> Vec<u8> {
        let mut body = Vec::new();
        for (id, value) in flags {
            body.extend(el(id, &[*value]));
        }
        for atom in atoms {
            body.extend_from_slice(atom);
        }
        big(&[0x45, 0xB9], &body)
    }

    fn chapters_of(editions: &[Vec<u8>]) -> Vec<u8> {
        big(&[0x10, 0x43, 0xA7, 0x70], &editions.concat())
    }

    /// A file whose segment holds `children`, of any size.
    fn segment(children: &[u8]) -> Vec<u8> {
        let mut out = el(&[0x1A, 0x45, 0xDF, 0xA3], &[]);
        out.extend(big(&[0x18, 0x53, 0x80, 0x67], children));
        out
    }

    fn titles(data: Vec<u8>) -> Vec<(u64, String)> {
        scan_chapters(&mut Cursor::new(data))
            .unwrap_or_default()
            .into_iter()
            .map(|c| (c.start.millis(), c.title))
            .collect()
    }

    /// A title past `MAX_TITLE` is cut on a character boundary, not into a
    /// replacement character.
    #[test]
    fn a_long_title_is_cut_between_characters() {
        let title = format!("a{}", "é".repeat(2048)); // 4097 bytes
        let data = chapters_of(&[edition(&[], &[chapter(0, &title, &[])])]);
        let got = titles(segment(&data));
        assert_eq!(got.len(), 1);
        let cut = &got[0].1;
        assert!(
            !cut.contains('\u{FFFD}'),
            "the cut left a replacement character"
        );
        assert_eq!(cut.len(), 4095, "the last whole character before byte 4096");
        assert!(title.starts_with(cut.as_str()));
    }

    const DEFAULT: &[u8] = &[0x45, 0xDB];
    const EDITION_HIDDEN: &[u8] = &[0x45, 0xBD];
    const HIDDEN: &[u8] = &[0x98];
    const ENABLED: &[u8] = &[0x45, 0x98];

    #[test]
    fn the_default_edition_is_read_without_its_hidden_or_disabled_chapters() {
        let first = edition(&[], &[chapter(0, "Director's cut", &[])]);
        let default = edition(
            &[(DEFAULT, 1)],
            &[
                chapter(1_400, "Ending", &[]),
                chapter(0, "Opening", &[]),
                chapter(300, "Hidden", &[(HIDDEN, 1)]),
                chapter(500, "Disabled", &[(ENABLED, 0)]),
                chapter(600, "The middle", &[(HIDDEN, 0), (ENABLED, 1)]),
            ],
        );
        assert_eq!(
            titles(segment(&chapters_of(&[first, default]))),
            [(0, "Opening"), (600, "The middle"), (1_400, "Ending")]
                .map(|(ms, t)| (ms, t.to_string()))
        );
    }

    #[test]
    fn with_no_default_the_first_edition_shown_is_read() {
        let hidden = edition(
            &[(DEFAULT, 1), (EDITION_HIDDEN, 1)],
            &[chapter(0, "Secret", &[])],
        );
        let shown = edition(&[], &[chapter(0, "Shown", &[])]);
        let data = segment(&chapters_of(&[hidden.clone(), shown]));
        assert_eq!(titles(data), [(0, "Shown".to_string())]);

        // Every edition hidden: nothing to show.
        let data = segment(&chapters_of(&[hidden]));
        assert!(titles(data).is_empty());
    }

    #[test]
    fn chapters_after_the_clusters_are_found_through_the_seek_head() {
        let chapters = chapters_of(&[edition(&[], &[chapter(250, "Late", &[])])]);
        // Segment children: SeekHead → Cluster → Chapters. The SeekHead's
        // position is relative to the segment's data, and is filled in
        // once the lengths before the chapters are known.
        let cluster = el(&[0x1F, 0x43, 0xB6, 0x75], &[0xE7, 0x81, 0x00]);
        let seek_head = |at: u64| {
            let mut seek = el(&[0x53, 0xAB], &[0x10, 0x43, 0xA7, 0x70]);
            seek.extend(el(&[0x53, 0xAC], &at.to_be_bytes()));
            el(&[0x11, 0x4D, 0x9B, 0x74], &el(&[0x4D, 0xBB], &seek))
        };
        let at = (seek_head(0).len() + cluster.len()) as u64;
        let mut children = seek_head(at);
        children.extend(&cluster);
        children.extend(&chapters);
        let data = segment(&children);
        assert_eq!(titles(data.clone()), [(250, "Late".to_string())]);

        // Without the SeekHead the walk stops at the Cluster, and says it
        // found nothing rather than that there is nothing: the demuxer then
        // asks the crate.
        assert_eq!(
            scan_chapters(&mut Cursor::new(segment(&[cluster, chapters].concat()))),
            None
        );

        // Cut anywhere, it answers something and does not panic.
        for cut in 0..data.len() {
            let _ = scan_chapters(&mut Cursor::new(data[..cut].to_vec()));
        }
    }

    #[test]
    fn a_damaged_edition_leaves_the_ones_read_before_it() {
        let whole = edition(&[], &[chapter(0, "Whole", &[])]);
        // A second edition whose size runs past what is there, in an
        // unknown-size form the walk cannot step over.
        let mut body = whole;
        body.extend([0x45, 0xB9, 0xFF]);
        let data = segment(&big(&[0x10, 0x43, 0xA7, 0x70], &body));
        assert_eq!(titles(data), [(0, "Whole".to_string())]);
    }

    #[test]
    fn the_fixtures_chapters_are_read_and_a_file_without_has_none() {
        const CHAPTERS_MKV: &[u8] =
            include_bytes!("../../../tests/fixtures/tiny_h264_aac_chapters.mkv");
        assert_eq!(
            titles(CHAPTERS_MKV.to_vec()),
            [(0, "Opening"), (600, "The middle"), (1_400, "Ending")]
                .map(|(ms, t)| (ms, t.to_string()))
        );
        assert!(
            titles(include_bytes!("../../../tests/fixtures/tiny_h264_aac.mkv").to_vec()).is_empty()
        );
    }
}
