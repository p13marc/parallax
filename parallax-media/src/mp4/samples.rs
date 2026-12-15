//! Where an MP4 sample is, read from the track's tables (#389).
//!
//! The `mp4` crate will read a sample for us, and to do it allocates a
//! `Vec` the size of the sample, reads into that, and hands it over — from
//! where it was copied into its output slot. Every sample of every file
//! played went through the heap on its way to pipeline memory.
//!
//! The crate's lookups are private; the tables they read are not. This is
//! those lookups again, over `stbl`, answering *where* a sample is rather
//! than reading it — so that the demuxer can read it into the slot it
//! leaves in. A test holds every answer to the crate's, sample for sample,
//! over the fixtures.
//!
//! Two differences from the crate's, both on purpose:
//!
//! - **A cursor.** The crate walks `stts`, `ctts` and the chunk's sizes
//!   from the top for every sample; `ctts` has an entry per sample in a
//!   stream with B-frames, so reading a file in order is quadratic in its
//!   length. Read in order — which is how a file is played — each lookup
//!   here continues from the last. Out of order it starts over, once.
//! - **No panics.** Every number in these tables came out of a file. The
//!   crate divides by a `samples_per_chunk` of zero, indexes chunk zero
//!   minus one, and unwraps a time the `stts` does not cover. Each of
//!   those is an error here.

use crate::error::{Error, Result};
use mp4::Mp4Track;

// The crate exports `Mp4Track` and not the boxes inside it: their fields
// are public and their types cannot be named. So everything here takes the
// track and reaches in.
macro_rules! stbl {
    ($track:expr) => {
        &$track.trak.mdia.minf.stbl
    };
}

/// One sample: where its bytes are in the file, and what the tables say
/// about it. Times are in the track's own ticks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Located {
    /// Offset of the sample's first byte, from the start of the file.
    pub offset: u64,
    pub size: u32,
    /// Decode time.
    pub start_time: u64,
    pub duration: u32,
    /// Presentation − decode.
    pub rendering_offset: i32,
    pub is_sync: bool,
}

/// Where the last lookup in one track's tables stopped.
#[derive(Debug, Clone, Copy)]
pub(super) struct SampleCursor {
    /// `stts`: the entry the last sample was in, the id of that entry's
    /// first sample, and the ticks elapsed before it.
    time_entry: usize,
    time_first: u32,
    time_elapsed: u64,
    /// `ctts`: likewise.
    comp_entry: usize,
    comp_first: u32,
    /// The chunk the last sample was in, named by its first sample (0:
    /// none yet); the sample the running total is up to; and the bytes of
    /// the chunk before that sample.
    chunk_first: u32,
    chunk_upto: u32,
    chunk_bytes: u64,
}

impl Default for SampleCursor {
    fn default() -> Self {
        Self {
            time_entry: 0,
            time_first: 1,
            time_elapsed: 0,
            comp_entry: 0,
            comp_first: 1,
            chunk_first: 0,
            chunk_upto: 0,
            chunk_bytes: 0,
        }
    }
}

fn corrupt(what: &str) -> Error {
    Error::Config(format!("MP4 sample tables: {what}"))
}

/// The size of sample `id` (1-based), or `None` past the end of `stsz`.
fn size_of(track: &Mp4Track, id: u32) -> Option<u32> {
    let stsz = &stbl!(track).stsz;
    if stsz.sample_size > 0 {
        return Some(stsz.sample_size);
    }
    stsz.sample_sizes.get(id.checked_sub(1)? as usize).copied()
}

/// A track whose samples are in fragments (#551): where each of them is,
/// the `moov`'s own samples first if it has any, then each fragment's, in
/// the order the file lists them.
///
/// Read from the file by `scan_fragments`, not by the crate: it reads every
/// sample of a fragment at the `tfhd`'s base offset, which is no offset at
/// all in a fragment whose positions count from its `moof`, and times them
/// by sample number from zero, whatever the `tfdt` says.
#[derive(Debug, Default)]
pub(super) struct Listed {
    samples: Vec<Located>,
    /// The sync samples' ids, in order; `None` when every sample is one.
    sync: Option<Vec<u32>>,
}

impl Listed {
    pub fn new(samples: Vec<Located>) -> Self {
        let sync = (!samples.iter().all(|s| s.is_sync)).then(|| {
            (1..)
                .zip(&samples)
                .filter(|(_, s)| s.is_sync)
                .map(|(id, _)| id)
                .collect()
        });
        Self { samples, sync }
    }

    /// How many samples there are.
    pub fn len(&self) -> u32 {
        u32::try_from(self.samples.len()).unwrap_or(u32::MAX)
    }

    /// Sample `id` (1-based), or `None` past the last.
    pub fn get(&self, id: u32) -> Option<Located> {
        self.samples.get(id.checked_sub(1)? as usize).copied()
    }

    /// Where the track ends in decode ticks: what its header would call its
    /// duration, which a fragmented file's header was written too early to
    /// know.
    pub fn end(&self) -> u64 {
        self.samples
            .iter()
            .map(|s| s.start_time.saturating_add(u64::from(s.duration)))
            .max()
            .unwrap_or(0)
    }

    /// The last sample that decodes at or before `ticks`; the first when
    /// they all decode after it; `None` for no samples.
    pub fn at_time(&self, ticks: u64) -> Option<u32> {
        let after = self.samples.partition_point(|s| s.start_time <= ticks);
        (!self.samples.is_empty()).then(|| u32::try_from(after.max(1)).unwrap_or(u32::MAX))
    }

    /// The sync samples' ids, as `stss` would list them.
    pub fn sync(&self) -> Option<&[u32]> {
        self.sync.as_deref()
    }
}

impl SampleCursor {
    /// Sample `id` (1-based) of `track`, by its `stbl` tables. For a track
    /// whose samples are in fragments those tables hold the `moov`'s own
    /// samples, if any: the rest are in a [`Listed`].
    ///
    /// `Ok(None)` where the tables simply end — the sample has no size or
    /// its chunk has no offset: the end of the track, as the crate reads
    /// it. `Err` where they contradict themselves.
    pub(super) fn locate(&mut self, track: &Mp4Track, id: u32) -> Result<Option<Located>> {
        if id == 0 {
            return Err(corrupt("samples are numbered from one"));
        }
        let Some(size) = size_of(track, id) else {
            return Ok(None);
        };
        let Some(offset) = self.offset(track, id)? else {
            return Ok(None);
        };
        let (start_time, duration) = self.time(track, id)?;
        Ok(Some(Located {
            offset,
            size,
            start_time,
            duration,
            rendering_offset: self.rendering_offset(track, id),
            is_sync: match &stbl!(track).stss {
                Some(stss) => stss.entries.binary_search(&id).is_ok(),
                // No table: every sample is a sync sample.
                None => true,
            },
        }))
    }

    fn offset(&mut self, track: &Mp4Track, id: u32) -> Result<Option<u64>> {
        let stbl = stbl!(track);
        // The run of chunks the sample is in: the last entry that starts at
        // or before it. A handful of entries in any ordinary file.
        let entries = &stbl.stsc.entries;
        if entries.is_empty() {
            return Err(corrupt("no stsc entries"));
        }
        let entry = match entries.iter().position(|entry| id < entry.first_sample) {
            Some(0) => return Err(corrupt("a sample before the first chunk")),
            Some(next) => &entries[next - 1],
            None => &entries[entries.len() - 1],
        };
        if entry.samples_per_chunk == 0 {
            return Err(corrupt("a chunk of no samples"));
        }
        let into_run = id
            .checked_sub(entry.first_sample)
            .ok_or_else(|| corrupt("a sample before its chunk run"))?;
        let chunk = (into_run / entry.samples_per_chunk)
            .checked_add(entry.first_chunk)
            .and_then(|chunk| chunk.checked_sub(1))
            .ok_or_else(|| corrupt("a chunk number out of range"))? as usize;
        let chunk_offset = match (&stbl.stco, &stbl.co64) {
            (Some(stco), _) => stco.entries.get(chunk).map(|offset| u64::from(*offset)),
            (None, Some(co64)) => co64.entries.get(chunk).copied(),
            (None, None) => return Err(corrupt("neither stco nor co64")),
        };
        let Some(chunk_offset) = chunk_offset else {
            return Ok(None);
        };

        // The sizes of the samples before it in its chunk: carried on from
        // the last lookup when that was earlier in the same chunk.
        let first = id - into_run % entry.samples_per_chunk;
        if self.chunk_first != first || self.chunk_upto > id {
            self.chunk_first = first;
            self.chunk_upto = first;
            self.chunk_bytes = 0;
        }
        while self.chunk_upto < id {
            let Some(size) = size_of(track, self.chunk_upto) else {
                self.chunk_first = 0;
                return Ok(None);
            };
            self.chunk_bytes += u64::from(size);
            self.chunk_upto += 1;
        }
        chunk_offset
            .checked_add(self.chunk_bytes)
            .map(Some)
            .ok_or_else(|| corrupt("a sample offset out of range"))
    }

    /// Decode time and duration.
    fn time(&mut self, track: &Mp4Track, id: u32) -> Result<(u64, u32)> {
        let stbl = stbl!(track);
        if id < self.time_first {
            (self.time_entry, self.time_first, self.time_elapsed) = (0, 1, 0);
        }
        loop {
            let entry = stbl
                .stts
                .entries
                .get(self.time_entry)
                .ok_or_else(|| corrupt("a sample the stts gives no time"))?;
            let end = self
                .time_first
                .checked_add(entry.sample_count)
                .ok_or_else(|| corrupt("stts counts more samples than can be numbered"))?;
            if id < end {
                let within = u64::from(id - self.time_first) * u64::from(entry.sample_delta);
                return Ok((self.time_elapsed.saturating_add(within), entry.sample_delta));
            }
            self.time_elapsed = self
                .time_elapsed
                .saturating_add(u64::from(entry.sample_count) * u64::from(entry.sample_delta));
            self.time_first = end;
            self.time_entry += 1;
        }
    }

    /// Presentation − decode: zero with no `ctts`, and for a sample one
    /// does not reach.
    fn rendering_offset(&mut self, track: &Mp4Track, id: u32) -> i32 {
        let Some(ctts) = &stbl!(track).ctts else {
            return 0;
        };
        if id < self.comp_first {
            (self.comp_entry, self.comp_first) = (0, 1);
        }
        while let Some(entry) = ctts.entries.get(self.comp_entry) {
            let Some(end) = self.comp_first.checked_add(entry.sample_count) else {
                return 0;
            };
            if id < end {
                return entry.sample_offset;
            }
            self.comp_first = end;
            self.comp_entry += 1;
        }
        0
    }
}

/// The MP4 fixtures the sample tables are checked against, here and in
/// the demuxer's own tests.
#[cfg(test)]
pub(super) const FILES: [(&str, &[u8]); 4] = [
    (
        "tiny_h264_ac3.mp4",
        include_bytes!("../../../tests/fixtures/tiny_h264_ac3.mp4"),
    ),
    (
        "tiny_h264_eac3.mp4",
        include_bytes!("../../../tests/fixtures/tiny_h264_eac3.mp4"),
    ),
    (
        "tiny_hevc.mp4",
        include_bytes!("../../../tests/fixtures/tiny_hevc.mp4"),
    ),
    (
        "tiny_av1_opus.mp4",
        include_bytes!("../../../tests/fixtures/tiny_av1_opus.mp4"),
    ),
];

#[cfg(test)]
mod tests {
    use super::*;
    use mp4::Mp4Reader;
    use std::io::{Cursor, Read, Seek, SeekFrom};

    fn bytes_at(file: &[u8], at: &Located) -> Vec<u8> {
        let mut reader = Cursor::new(file);
        reader.seek(SeekFrom::Start(at.offset)).unwrap();
        let mut bytes = vec![0; at.size as usize];
        reader.read_exact(&mut bytes).unwrap();
        bytes
    }

    /// Every sample of every track of every fixture, found here, is the
    /// sample the crate reads: the same bytes, times and sync flag — read
    /// in order, backwards, and jumping about.
    #[test]
    fn every_sample_is_where_the_crate_reads_it() {
        let mut compared = 0;
        for (name, file) in FILES {
            let mut reader = Mp4Reader::read_header(Cursor::new(file), file.len() as u64).unwrap();
            let tracks: Vec<u32> = reader.tracks().keys().copied().collect();
            for track in tracks {
                let count = reader.sample_count(track).unwrap();
                let forward: Vec<u32> = (1..=count).collect();
                let backward: Vec<u32> = (1..=count).rev().collect();
                // A stride that visits every sample, never in order.
                let stride = (1..=count).find(|s| *s > count / 3 && gcd(*s, count) == 1);
                let hopping: Vec<u32> = (0..count)
                    .map(|n| (n * stride.unwrap_or(1)) % count + 1)
                    .collect();

                for order in [forward, backward, hopping] {
                    let mut cursor = SampleCursor::default();
                    for id in order {
                        let theirs = reader.read_sample(track, id).unwrap().unwrap();
                        let tables = &reader.tracks()[&track];
                        let ours = cursor.locate(tables, id).unwrap().unwrap_or_else(|| {
                            panic!("{name} track {track} sample {id}: not found")
                        });
                        let at = format!("{name} track {track} sample {id}");
                        assert_eq!(bytes_at(file, &ours), &theirs.bytes[..], "{at}");
                        assert_eq!(ours.start_time, theirs.start_time, "{at}");
                        assert_eq!(ours.duration, theirs.duration, "{at}");
                        assert_eq!(ours.rendering_offset, theirs.rendering_offset, "{at}");
                        assert_eq!(ours.is_sync, theirs.is_sync, "{at}");
                        compared += 1;
                    }
                }
                // And past the end it is the end, not an error.
                let tables = &reader.tracks()[&track];
                let past = SampleCursor::default().locate(tables, count + 1);
                assert!(matches!(past, Ok(None)), "{name} track {track}: {past:?}");
            }
        }
        assert!(compared > 400, "{compared} samples compared");
    }

    fn gcd(a: u32, b: u32) -> u32 {
        if b == 0 { a } else { gcd(b, a % b) }
    }

    /// Tables by hand, for the shapes the fixtures do not have: several
    /// runs of chunks, a fixed sample size, 64-bit offsets, composition
    /// offsets in runs, a sync table.
    ///
    /// The crate's box types cannot be named from here, so they are made
    /// by `Default` and filled in.
    fn table() -> Mp4Track {
        let mut track = Mp4Track {
            trak: Default::default(),
            trafs: Vec::new(),
            default_sample_duration: 0,
        };
        let stbl = &mut track.trak.mdia.minf.stbl;
        // Ten samples: chunks of 3, 3, then chunks of 2, 2.
        for (first_chunk, samples_per_chunk, first_sample) in [(1, 3, 1), (3, 2, 7)] {
            stbl.stsc.entries.push(Default::default());
            let entry = stbl.stsc.entries.last_mut().unwrap();
            entry.first_chunk = first_chunk;
            entry.samples_per_chunk = samples_per_chunk;
            entry.sample_description_index = 1;
            entry.first_sample = first_sample;
        }
        stbl.stco = Some(Default::default());
        stbl.stco.as_mut().unwrap().entries = vec![1_000, 2_000, 3_000, 4_000];
        stbl.stsz.sample_count = 10;
        stbl.stsz.sample_sizes = (1..=10).map(|n| n * 10).collect();
        for (sample_count, sample_delta) in [(4, 100), (6, 50)] {
            stbl.stts.entries.push(Default::default());
            let entry = stbl.stts.entries.last_mut().unwrap();
            entry.sample_count = sample_count;
            entry.sample_delta = sample_delta;
        }
        stbl.ctts = Some(Default::default());
        for (sample_count, sample_offset) in [(1, 200), (8, -100)] {
            let entries = &mut stbl.ctts.as_mut().unwrap().entries;
            entries.push(Default::default());
            let entry = entries.last_mut().unwrap();
            entry.sample_count = sample_count;
            entry.sample_offset = sample_offset;
        }
        stbl.stss = Some(Default::default());
        stbl.stss.as_mut().unwrap().entries = vec![1, 7];
        track
    }

    #[test]
    fn a_sample_is_found_by_its_chunk_and_what_precedes_it_there() {
        let stbl = table();
        let mut cursor = SampleCursor::default();
        let all: Vec<Located> = (1u32..=10)
            .map(|id| cursor.locate(&stbl, id).unwrap().unwrap())
            .collect();
        let offsets: Vec<u64> = all.iter().map(|s| s.offset).collect();
        assert_eq!(
            offsets,
            [
                1_000, 1_010, 1_030, // chunk 1: samples of 10, 20, 30 bytes
                2_000, 2_040, 2_090, // chunk 2: 40, 50, 60
                3_000, 3_070, // chunk 3: 70, 80
                4_000, 4_090, // chunk 4: 90, 100
            ]
        );
        let times: Vec<(u64, u32)> = all.iter().map(|s| (s.start_time, s.duration)).collect();
        assert_eq!(
            times,
            [
                (0, 100),
                (100, 100),
                (200, 100),
                (300, 100),
                (400, 50),
                (450, 50),
                (500, 50),
                (550, 50),
                (600, 50),
                (650, 50)
            ]
        );
        let composition: Vec<i32> = all.iter().map(|s| s.rendering_offset).collect();
        // The ctts covers nine samples; the tenth takes none.
        assert_eq!(
            composition,
            [200, -100, -100, -100, -100, -100, -100, -100, -100, 0]
        );
        let sync: Vec<bool> = all.iter().map(|s| s.is_sync).collect();
        assert_eq!(
            sync,
            [
                true, false, false, false, false, false, true, false, false, false
            ]
        );

        // In any order, from any state, the same answers.
        for id in [9, 2, 10, 1, 6, 6, 5, 8, 3, 7, 4] {
            assert_eq!(
                cursor.locate(&stbl, id).unwrap().unwrap(),
                all[id as usize - 1]
            );
        }

        // Past the tables it is the end of the track.
        assert!(matches!(cursor.locate(&stbl, 11), Ok(None)));
    }

    #[test]
    fn fixed_sizes_and_64_bit_offsets_are_read_too() {
        let mut track = table();
        let stbl = &mut track.trak.mdia.minf.stbl;
        stbl.stsz.sample_size = 25;
        stbl.stsz.sample_sizes.clear();
        stbl.stco = None;
        stbl.co64 = Some(Default::default());
        stbl.co64.as_mut().unwrap().entries = vec![1 << 33, 1 << 34, 1 << 35, 1 << 36];
        stbl.ctts = None;
        stbl.stss = None;
        let stbl = track;
        let mut cursor = SampleCursor::default();
        let sixth = cursor.locate(&stbl, 6).unwrap().unwrap();
        assert_eq!(sixth.offset, (1 << 34) + 50);
        assert_eq!(sixth.size, 25);
        assert_eq!(sixth.rendering_offset, 0);
        assert!(sixth.is_sync, "with no sync table every sample is one");
        let ninth = cursor.locate(&stbl, 9).unwrap().unwrap();
        assert_eq!(ninth.offset, 1 << 36);
    }

    /// The tables came out of a file. What the crate panics on is an error
    /// here, and what it reads as the end of the track is the end.
    #[test]
    fn tables_that_contradict_themselves_are_errors_not_panics() {
        let locate = |track: &Mp4Track, id| SampleCursor::default().locate(track, id);
        // A track with one thing wrong with its tables.
        let broken = |spoil: &dyn Fn(&mut Mp4Track)| {
            let mut track = table();
            spoil(&mut track);
            track
        };

        let stbl = broken(&|t| {
            t.trak.mdia.minf.stbl.stsc.entries[0].samples_per_chunk = 0;
        });
        assert!(locate(&stbl, 2).is_err(), "a chunk of no samples");

        let stbl = broken(&|t| {
            t.trak.mdia.minf.stbl.stsc.entries[0].first_chunk = 0;
        });
        assert!(locate(&stbl, 1).is_err(), "chunk zero");

        let stbl = broken(&|t| {
            t.trak.mdia.minf.stbl.stsc.entries.clear();
        });
        assert!(locate(&stbl, 1).is_err(), "no stsc");

        let stbl = broken(&|t| {
            t.trak.mdia.minf.stbl.stsc.entries[0].first_sample = 2;
        });
        assert!(locate(&stbl, 1).is_err(), "a sample before the first chunk");

        let stbl = broken(&|t| {
            t.trak.mdia.minf.stbl.stco = None;
        });
        assert!(locate(&stbl, 1).is_err(), "no chunk offsets at all");

        let stbl = broken(&|t| {
            t.trak.mdia.minf.stbl.stts.entries.truncate(1);
        });
        assert!(locate(&stbl, 5).is_err(), "a sample with no time");
        assert!(locate(&stbl, 4).is_ok());

        let stbl = broken(&|t| {
            t.trak.mdia.minf.stbl.stts.entries[0].sample_count = u32::MAX;
        });
        assert!(
            locate(&stbl, 3).is_err(),
            "more samples than can be numbered"
        );

        assert!(locate(&table(), 0).is_err(), "there is no sample zero");

        // Fewer chunk offsets than chunks: the track ends there.
        let stbl = broken(&|t| {
            t.trak
                .mdia
                .minf
                .stbl
                .stco
                .as_mut()
                .unwrap()
                .entries
                .truncate(2);
        });
        assert!(matches!(locate(&stbl, 7), Ok(None)));
        assert!(matches!(locate(&stbl, 6), Ok(Some(_))));
    }
}
