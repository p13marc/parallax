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
