//! A PES packet is not an access unit (#345).
//!
//! `TsDemux` emitted one buffer per video PES, which is how most muxers
//! write video and is not something MPEG-TS promises: a PES timestamp
//! refers to the first access unit that *commences* in the packet, and where
//! the packet boundaries fall in the byte stream is the muxer's business.
//! The advertisement a live service stitches in front of its streams puts
//! them late — every packet opens with the tail of the previous picture —
//! and through this demuxer not one of its frames decoded.
//!
//! The streams here are muxed by the test, with `write_pes` handed payloads
//! that are deliberately not access units.
#![cfg(feature = "mpeg-ts")]

use parallax::clock::ClockTime;
use parallax::elements::mux::{TsMux, TsMuxConfig, TsMuxStreamType, TsMuxTrack};
use parallax::elements::{TsDemux, TsFrame};

const VIDEO_PID: u16 = 256;
const PACKET: usize = 188;

fn mux() -> TsMux {
    TsMux::new(
        TsMuxConfig::new().add_track(TsMuxTrack::new(VIDEO_PID, TsMuxStreamType::H264).video()),
    )
}

/// Access unit `n`: a delimiter, then one slice NAL (an IDR for the first)
/// filled with `n`. 700 bytes, so it spans several packets.
fn unit(n: u8) -> Vec<u8> {
    let mut au = vec![0, 0, 0, 1, 0x09, 0xF0];
    au.extend_from_slice(&[0, 0, 0, 1, if n == 0 { 0x65 } else { 0x41 }]);
    au.resize(700, n);
    au
}

fn pts(n: u64) -> Option<ClockTime> {
    Some(ClockTime::from_millis(1_000 + n * 40))
}

/// What came out, copied: bytes, timestamp, keyframe flag.
fn demux(ts: &[u8]) -> Vec<(Vec<u8>, ClockTime, bool)> {
    let mut demux = TsDemux::new();
    let mut out = Vec::new();
    let mut keep = |frames: Vec<TsFrame>| {
        out.extend(frames.into_iter().map(|f| {
            let meta = f.buffer.metadata();
            (f.buffer.as_bytes().to_vec(), meta.pts, meta.is_keyframe())
        }));
    };
    for piece in ts.chunks(1000) {
        keep(demux.push(piece).unwrap());
    }
    keep(demux.flush());
    out
}

/// The layout that broke: each PES opens with the last 150 bytes of the
/// previous access unit, and only then its own delimiter. The units come
/// out whole, each with the timestamp of the PES it *started* in.
#[test]
fn a_unit_that_spills_into_the_next_pes_is_put_back_together() {
    const UNITS: u8 = 12;
    const SPILL: usize = 150;
    let units: Vec<Vec<u8>> = (0..UNITS).map(unit).collect();

    let mut mux = mux();
    let mut ts = Vec::new();
    for (n, au) in units.iter().enumerate() {
        let mut payload = match n {
            0 => Vec::new(),
            _ => units[n - 1][700 - SPILL..].to_vec(),
        };
        payload.extend_from_slice(&au[..700 - SPILL]);
        ts.extend(
            mux.write_pes(VIDEO_PID, &payload, pts(n as u64), None)
                .unwrap(),
        );
    }
    // And the last unit's tail, in a packet of its own with nothing after.
    let tail = &units[usize::from(UNITS) - 1][700 - SPILL..];
    ts.extend(mux.write_pes(VIDEO_PID, tail, None, None).unwrap());

    let out = demux(&ts);
    assert_eq!(out.len(), usize::from(UNITS), "one buffer per access unit");
    for (n, ((bytes, stamp, keyframe), want)) in out.iter().zip(&units).enumerate() {
        assert_eq!(
            bytes, want,
            "unit {n}: whole, and nothing of its neighbours"
        );
        assert_eq!(
            Some(*stamp),
            pts(n as u64),
            "unit {n}: the PES it started in"
        );
        assert_eq!(*keyframe, n == 0, "unit {n}");
    }
}

/// The ordinary layout with delimiters — one unit per PES — is the same
/// stream it always was.
#[test]
fn delimited_units_that_fill_their_packets_are_unchanged() {
    let units: Vec<Vec<u8>> = (0..8).map(unit).collect();
    let mut mux = mux();
    let mut ts = Vec::new();
    for (n, au) in units.iter().enumerate() {
        ts.extend(mux.write_pes(VIDEO_PID, au, pts(n as u64), None).unwrap());
    }
    let out = demux(&ts);
    assert_eq!(out.len(), units.len());
    for (n, ((bytes, stamp, _), want)) in out.iter().zip(&units).enumerate() {
        assert_eq!(bytes, want, "unit {n}");
        assert_eq!(Some(*stamp), pts(n as u64));
    }
}

/// Two units in one PES are two buffers. The PES has one timestamp, and it
/// is the first unit's; the second has none of its own.
#[test]
fn two_units_in_one_pes_are_two_buffers() {
    let units: Vec<Vec<u8>> = (0..4).map(unit).collect();
    let mut mux = mux();
    let mut ts = Vec::new();
    for pair in 0..2u64 {
        let both = [
            &units[pair as usize * 2][..],
            &units[pair as usize * 2 + 1][..],
        ]
        .concat();
        ts.extend(
            mux.write_pes(VIDEO_PID, &both, pts(pair * 2), None)
                .unwrap(),
        );
    }
    let out = demux(&ts);
    let bytes: Vec<&Vec<u8>> = out.iter().map(|(bytes, ..)| bytes).collect();
    assert_eq!(bytes, units.iter().collect::<Vec<_>>());
    let stamps: Vec<ClockTime> = out.iter().map(|(_, stamp, _)| *stamp).collect();
    assert_eq!(
        stamps,
        [
            pts(0).unwrap(),
            ClockTime::NONE,
            pts(2).unwrap(),
            ClockTime::NONE
        ]
    );
}

/// A stream that never shows a delimiter — this crate's own muxer writes
/// none — is taken at its packets' word: a PES is a unit.
#[test]
fn a_stream_without_delimiters_is_one_unit_per_pes() {
    let bare = |n: u8| {
        let mut au = vec![0, 0, 0, 1, if n == 0 { 0x65 } else { 0x41 }];
        au.resize(700, n);
        au
    };
    let units: Vec<Vec<u8>> = (0..6).map(bare).collect();
    let mut mux = mux();
    let mut ts = Vec::new();
    for (n, au) in units.iter().enumerate() {
        ts.extend(mux.write_pes(VIDEO_PID, au, pts(n as u64), None).unwrap());
    }
    let out = demux(&ts);
    let bytes: Vec<&Vec<u8>> = out.iter().map(|(bytes, ..)| bytes).collect();
    assert_eq!(bytes, units.iter().collect::<Vec<_>>());
}

/// A lost packet takes with it every unit it touches — in the spilling
/// layout, the unit whose tail it carried as well as the one it started —
/// and nothing stitched together out of what is left either side.
#[test]
fn a_hole_takes_the_units_it_touches_and_no_others() {
    const SPILL: usize = 150;
    let units: Vec<Vec<u8>> = (0..10).map(unit).collect();
    let mut mux = mux();
    let mut ts = Vec::new();
    let mut starts = Vec::new();
    for (n, au) in units.iter().enumerate() {
        let mut payload = match n {
            0 => Vec::new(),
            _ => units[n - 1][700 - SPILL..].to_vec(),
        };
        payload.extend_from_slice(&au[..700 - SPILL]);
        starts.push(ts.len() / PACKET);
        ts.extend(
            mux.write_pes(VIDEO_PID, &payload, pts(n as u64), None)
                .unwrap(),
        );
    }
    ts.extend(
        mux.write_pes(VIDEO_PID, &units[9][700 - SPILL..], None, None)
            .unwrap(),
    );

    // Drop the second packet of PES 5: the one carrying unit 4's tail and
    // the start of unit 5.
    let hole = starts[5] + 1;
    let damaged: Vec<u8> = ts
        .chunks(PACKET)
        .enumerate()
        .filter(|(i, _)| *i != hole)
        .flat_map(|(_, p)| p.iter().copied())
        .collect();

    let out = demux(&damaged);
    let tags: Vec<u8> = out
        .iter()
        .map(|(bytes, ..)| *bytes.last().unwrap())
        .collect();
    assert_eq!(
        tags,
        [0, 1, 2, 3, 6, 7, 8, 9],
        "units 4 and 5 are gone, and only they"
    );
    assert!(
        out.iter().all(|(bytes, ..)| bytes.len() == 700),
        "nothing partial, nothing glued"
    );
}

/// Delimited units `0..4`, one per PES, and a hole in PES 4; after it, a
/// stream with no delimiters (an advertisement spliced in by another
/// muxer, say). `fresh` muxes the second part with a new muxer, so its
/// counters restart instead: the join a playlist makes between segments.
fn delimited_then_bare(fresh: bool) -> (Vec<u8>, Vec<Vec<u8>>) {
    // A slice that opens its picture: first_mb_in_slice is 0, the bit 1.
    let bare = |n: u8| {
        let mut au = vec![0, 0, 0, 1, 0x41, 0x88];
        au.resize(700, n);
        au
    };
    let mut mux = mux();
    let mut ts = Vec::new();
    let mut starts = Vec::new();
    for n in 0..5u8 {
        starts.push(ts.len() / PACKET);
        ts.extend(
            mux.write_pes(VIDEO_PID, &unit(n), pts(u64::from(n)), None)
                .unwrap(),
        );
    }
    if fresh {
        mux = self::mux();
    }
    let bare_units: Vec<Vec<u8>> = (5..10).map(bare).collect();
    for (n, au) in (5u64..).zip(&bare_units) {
        ts.extend(mux.write_pes(VIDEO_PID, au, pts(n), None).unwrap());
    }
    if !fresh {
        let hole = starts[4] + 1;
        ts = ts
            .chunks(PACKET)
            .enumerate()
            .filter(|(i, _)| *i != hole)
            .flat_map(|(_, p)| p.iter().copied())
            .collect();
    }
    (ts, bare_units)
}

/// A stream that has shown delimiters and then, after a loss, stops sending
/// them is still read (#556). No unit is open after a loss until the next
/// delimiter, so every PES after it used to be dropped, for good: the
/// `MAX_UNIT` valve never fired because nothing was pending.
#[test]
fn a_stream_that_stops_delimiting_after_a_loss_is_still_read() {
    let (ts, bare) = delimited_then_bare(false);
    let out = demux(&ts);
    let tags: Vec<u8> = out
        .iter()
        .map(|(bytes, ..)| *bytes.last().unwrap())
        .collect();
    // Units 3 and 4: 3 ends only at PES 4's delimiter, and PES 4 has the hole.
    assert_eq!(tags, [0, 1, 2, 5, 6, 7, 8, 9], "{tags:?}");
    let after: Vec<&Vec<u8>> = out[3..].iter().map(|(bytes, ..)| bytes).collect();
    assert_eq!(
        after,
        bare.iter().collect::<Vec<_>>(),
        "each bare PES, whole"
    );
}

/// The same across a join, where the counters restart rather than skip: the
/// muxer on the far side may be another one, writing no delimiters.
#[test]
fn a_join_to_a_stream_without_delimiters_is_read() {
    let (ts, bare) = delimited_then_bare(true);
    let out = demux(&ts);
    let tags: Vec<u8> = out
        .iter()
        .map(|(bytes, ..)| *bytes.last().unwrap())
        .collect();
    assert_eq!(tags, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], "{tags:?}");
    let after: Vec<&Vec<u8>> = out[5..].iter().map(|(bytes, ..)| bytes).collect();
    assert_eq!(after, bare.iter().collect::<Vec<_>>());
}

/// Units `0..6`, each split over two PES: the first with the delimiter and
/// the picture's first slice, the second with the rest and no delimiter. A
/// hole takes the first packet of unit 3's first PES. `on_a_slice` splits at
/// the start code of the picture's second slice; otherwise the split falls
/// inside that slice.
fn split_units_with_a_hole(on_a_slice: bool) -> Vec<(Vec<u8>, ClockTime, bool)> {
    let unit = |n: u8| {
        let mut au = vec![0, 0, 0, 1, 0x09, 0xF0, 0, 0, 0, 1];
        au.extend_from_slice(&[if n == 0 { 0x65 } else { 0x41 }, 0x88]);
        au.resize(350, n);
        // The second slice: first_mb_in_slice is not 0.
        au.extend_from_slice(&[0, 0, 0, 1, 0x41, 0x40]);
        au.resize(700, n);
        au
    };
    let split = if on_a_slice { 350 } else { 500 };
    let mut mux = mux();
    let mut ts = Vec::new();
    let mut starts = Vec::new();
    for n in 0..6u8 {
        let au = unit(n);
        starts.push(ts.len() / PACKET);
        ts.extend(
            mux.write_pes(VIDEO_PID, &au[..split], pts(u64::from(n)), None)
                .unwrap(),
        );
        ts.extend(mux.write_pes(VIDEO_PID, &au[split..], None, None).unwrap());
    }
    let hole = starts[3];
    let damaged: Vec<u8> = ts
        .chunks(PACKET)
        .enumerate()
        .filter(|(i, _)| *i != hole)
        .flat_map(|(_, p)| p.iter().copied())
        .collect();
    demux(&damaged)
}

/// After a hole, the tail of a picture split over PES packets is not taken
/// for a unit (#556, review 998). A break forgets that the stream delimits,
/// so that one that stops is read; until a delimiter says it still does, a
/// PES with none is taken whole only if it opens where an access unit can.
/// This one opens inside a slice, or on a picture's second slice.
#[test]
fn the_tail_of_a_split_picture_after_a_hole_is_dropped() {
    for on_a_slice in [false, true] {
        let out = split_units_with_a_hole(on_a_slice);
        let units: Vec<(u8, usize)> = out
            .iter()
            .map(|(bytes, ..)| (*bytes.last().unwrap(), bytes.len()))
            .collect();
        // Unit 2 ends only at unit 3's delimiter, which the hole took.
        assert_eq!(
            units,
            [(0, 700), (1, 700), (4, 700), (5, 700)],
            "split on a slice: {on_a_slice}"
        );
    }
}

/// A stream that stops delimiting at a break, and whose PES open on
/// something `starts_unit` does not know, is taken whole after 64 PES rather
/// than dropped for good (#556, review 999).
#[test]
fn a_stream_that_opens_on_nothing_known_is_read_after_a_while() {
    let mut mux = mux();
    let mut ts = Vec::new();
    for n in 0..3u8 {
        ts.extend(
            mux.write_pes(VIDEO_PID, &unit(n), pts(u64::from(n)), None)
                .unwrap(),
        );
    }
    // A counter restart, then PES that open on filler data (NAL 12).
    mux = self::mux();
    for n in 0..70u64 {
        let mut au = vec![0, 0, 1, 0x0C, 0xFF, 0x80, 0, 0, 1, 0x41, 0x88];
        au.resize(300, (n % 200) as u8 + 10);
        ts.extend(mux.write_pes(VIDEO_PID, &au, pts(10 + n), None).unwrap());
    }
    let out = demux(&ts);
    let tags: Vec<u8> = out
        .iter()
        .map(|(bytes, ..)| *bytes.last().unwrap())
        .collect();
    let mut want = vec![0, 1, 2];
    want.extend((64..70).map(|n| n as u8 + 10));
    assert_eq!(tags, want, "64 dropped, then taken whole");
}

/// A video PES states no length and ends only when the next one starts, so
/// one that runs on was kept whole however large it grew (#549). Past 32 MiB
/// it is dropped, its remaining packets ignored, and the stream goes on at
/// the next PES.
#[test]
fn a_pes_that_never_ends_is_dropped_at_the_ceiling() {
    let bare = |n: u8, len: usize| {
        let mut au = vec![0, 0, 0, 1, 0x41];
        au.resize(len, n);
        au
    };
    let mut mux = mux();
    let mut ts = Vec::new();
    ts.extend(
        mux.write_pes(VIDEO_PID, &bare(0, 700), pts(0), None)
            .unwrap(),
    );
    ts.extend(
        mux.write_pes(VIDEO_PID, &bare(1, (32 << 20) + 4096), pts(1), None)
            .unwrap(),
    );
    // The stream may also end inside the dropped PES.
    let ends_inside = ts.len();
    ts.extend(
        mux.write_pes(VIDEO_PID, &bare(2, 700), pts(2), None)
            .unwrap(),
    );
    let units = |ts: &[u8]| -> Vec<(u8, usize)> {
        demux(ts)
            .iter()
            .map(|(bytes, ..)| (*bytes.last().unwrap(), bytes.len()))
            .collect()
    };
    assert_eq!(
        units(&ts),
        [(0, 700), (2, 700)],
        "the oversized PES is not emitted"
    );
    // The end-of-stream flush finds nothing to emit: no zero-length unit.
    assert_eq!(
        units(&ts[..ends_inside]),
        [(0, 700)],
        "the end of the stream inside a dropped PES emits nothing for it"
    );
}
