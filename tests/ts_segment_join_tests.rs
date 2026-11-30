//! A segment join is not packet loss (#345).
//!
//! An HLS packager that writes each segment with a fresh muxer starts every
//! PID's continuity counter at zero again. Played back as one stream — which
//! is what `HlsSrc` hands `TsDemuxElement` — the counters jump at every join,
//! and `TsDemux` read that the way a transport stream over UDP means it:
//! packets are missing, drop the access unit being assembled. But that unit
//! is the last of the old segment and it is whole; nothing marks its end
//! except the start of the next. A public test stream lost one video frame
//! and seven audio frames at each join that way — 22 of 862 audio frames in
//! forty seconds, each a 23 ms hole.
//!
//! The streams here are muxed by the test: two `TsMux`es are two sets of
//! counters.
#![cfg(feature = "mpeg-ts")]

use parallax::clock::ClockTime;
use parallax::codec::adts::AdtsConfig;
use parallax::elements::mux::{PesOptions, TsMux, TsMuxConfig, TsMuxStreamType, TsMuxTrack};
use parallax::elements::{TsDemux, TsFrame};

const VIDEO_PID: u16 = 256;
const AUDIO_PID: u16 = 257;
const PACKET: usize = 188;
const FPS: u64 = 25;
/// ADTS frames to a PES, as real muxers pack them.
const FRAMES_PER_PES: u64 = 3;
const AUDIO_RATE: u64 = 48_000;

fn av_mux() -> TsMux {
    TsMux::new(
        TsMuxConfig::new()
            .add_track(TsMuxTrack::new(VIDEO_PID, TsMuxStreamType::H264).video())
            .add_track(TsMuxTrack::new(AUDIO_PID, TsMuxStreamType::AacAdts).audio()),
    )
}

/// Video access unit `n`: Annex-B, 600 bytes, so it spans four packets.
fn video_au(n: u64, keyframe: bool) -> Vec<u8> {
    let mut au = if keyframe {
        vec![0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1f, 0, 0, 0, 1, 0x65]
    } else {
        vec![0, 0, 0, 1, 0x41]
    };
    au.resize(600, n as u8);
    au
}

/// ADTS frame `n`: 207 bytes, the payload filled with `n`.
fn adts_frame(n: u64) -> Vec<u8> {
    let config = AdtsConfig {
        object_type: 2,
        frequency_index: 3, // 48 kHz
        channel_configuration: 2,
    };
    let mut frame = config.header(200).unwrap().to_vec();
    frame.resize(frame.len() + 200, n as u8);
    frame
}

/// One second of the stream, starting at second `index`: 25 video access
/// units, the first a keyframe, interleaved with the audio that goes with
/// them. Written by `mux`, so with `mux`'s counters.
fn second(mux: &mut TsMux, index: u64) -> Vec<u8> {
    let frame_ns = 1024 * 1_000_000_000 / AUDIO_RATE;
    let audio_per_second = AUDIO_RATE / 1024 / FRAMES_PER_PES; // PES packets
    let mut out = Vec::new();
    let mut audio = 0;
    for frame in 0..FPS {
        let n = index * FPS + frame;
        let pts = ClockTime::from_millis(10_000 + n * 1000 / FPS);
        let options = PesOptions {
            random_access: frame == 0,
        };
        out.extend(
            mux.write_pes_with(
                VIDEO_PID,
                &video_au(n, frame == 0),
                Some(pts),
                None,
                options,
            )
            .unwrap(),
        );
        // The audio due by the end of this video frame.
        while audio < (frame + 1) * audio_per_second / FPS {
            let first = (index * audio_per_second + audio) * FRAMES_PER_PES;
            let pes: Vec<u8> = (first..first + FRAMES_PER_PES)
                .flat_map(adts_frame)
                .collect();
            let pts = ClockTime::from_nanos(10_000_000_000 + first * frame_ns);
            out.extend(
                mux.write_pes_with(AUDIO_PID, &pes, Some(pts), None, PesOptions::default())
                    .unwrap(),
            );
            audio += 1;
        }
    }
    out
}

fn pid_of(packet: &[u8]) -> u16 {
    (u16::from(packet[1] & 0x1F) << 8) | u16::from(packet[2])
}

fn starts_unit(packet: &[u8]) -> bool {
    packet[1] & 0x40 != 0
}

/// The continuity counter `pid` ends `ts` on, and the one it starts on.
fn counters(ts: &[u8], pid: u16) -> (u8, u8) {
    let mut of_pid = ts.chunks(PACKET).filter(|p| pid_of(p) == pid);
    let first = of_pid.next().expect("the PID appears")[3] & 0x0F;
    let last = of_pid.next_back().map_or(first, |p| p[3] & 0x0F);
    (first, last)
}

/// One access unit, copied out. The demuxer's arena is sized for a pipeline
/// that passes buffers on, not for a test that keeps every one.
struct Unit {
    pid: u16,
    bytes: Vec<u8>,
    pts: u64,
    discont: bool,
}

fn demux(ts: &[u8], chunk: usize) -> (TsDemux, Vec<Unit>) {
    let mut demux = TsDemux::new();
    let mut units = Vec::new();
    let mut keep = |frames: Vec<TsFrame>| {
        units.extend(frames.into_iter().map(|f| Unit {
            pid: f.pid,
            bytes: f.buffer.as_bytes().to_vec(),
            pts: f.buffer.metadata().pts.nanos(),
            discont: f.buffer.metadata().is_discont(),
        }));
    };
    for piece in ts.chunks(chunk) {
        keep(demux.push(piece).unwrap());
    }
    keep(demux.flush());
    (demux, units)
}

fn of_pid(units: &[Unit], pid: u16) -> Vec<&Unit> {
    units.iter().filter(|u| u.pid == pid).collect()
}

/// Three segments from three muxers, played as one stream: every access
/// unit comes out, in order, and nothing is called a discontinuity — the
/// timeline never broke, only the counters did.
#[test]
fn restarted_counters_at_a_segment_join_lose_nothing() {
    let segments: Vec<Vec<u8>> = (0..3).map(|i| second(&mut av_mux(), i)).collect();

    // The premise, checked rather than assumed: at each join both PIDs'
    // counters really do fail to follow. (A sixteenth of the time they
    // would line up by accident, and the test would prove nothing.)
    for join in segments.windows(2) {
        for pid in [VIDEO_PID, AUDIO_PID] {
            let (_, last) = counters(&join[0], pid);
            let (first, _) = counters(&join[1], pid);
            assert_ne!(first, (last + 1) & 0x0F, "PID {pid}: the counters jump");
        }
        assert!(starts_unit(
            join[1]
                .chunks(PACKET)
                .find(|p| pid_of(p) == VIDEO_PID)
                .unwrap()
        ));
    }

    let stream = segments.concat();
    // Whole, in network-sized pieces, and in pieces that split packets.
    for chunk in [stream.len(), 64 * 1024, 1000] {
        let (demux, frames) = demux(&stream, chunk);
        let video = of_pid(&frames, VIDEO_PID);
        let audio = of_pid(&frames, AUDIO_PID);

        assert_eq!(video.len() as u64, 3 * FPS, "every video access unit");
        for (n, frame) in video.iter().enumerate() {
            let bytes = &frame.bytes;
            assert_eq!(bytes.len(), 600, "video {n} is whole");
            assert_eq!(*bytes.last().unwrap(), n as u8, "video {n} is in its place");
        }

        let audio_frames = 3 * (AUDIO_RATE / 1024 / FRAMES_PER_PES) * FRAMES_PER_PES;
        assert_eq!(audio.len() as u64, audio_frames, "every audio frame");
        for (n, frame) in audio.iter().enumerate() {
            let bytes = &frame.bytes;
            assert_eq!(bytes.len(), 207, "audio {n} is one whole ADTS frame");
            assert_eq!(*bytes.last().unwrap(), n as u8, "audio {n} is in its place");
        }
        let stamps: Vec<u64> = audio.iter().map(|f| f.pts).collect();
        assert!(stamps.windows(2).all(|w| w[1] > w[0]), "audio time runs on");
        let step = 1024 * 1_000_000_000 / AUDIO_RATE;
        assert!(
            stamps
                .windows(2)
                .all(|w| (w[1] - w[0]).abs_diff(step) < 20_000),
            "with no hole at a join"
        );

        assert!(
            frames.iter().all(|f| !f.discont),
            "a join is not a discontinuity"
        );
        assert_eq!(demux.discontinuities(), 0);
    }
}

/// The other side of the rule, unchanged: a hole in the *middle* of an
/// access unit is damage, and the unit is dropped rather than handed to a
/// decoder with a piece missing.
#[test]
fn a_hole_inside_a_unit_still_drops_it() {
    let stream = second(&mut av_mux(), 0);
    let packets: Vec<&[u8]> = stream.chunks(PACKET).collect();
    // The second packet of the sixth video access unit.
    let start = packets
        .iter()
        .enumerate()
        .filter(|(_, p)| pid_of(p) == VIDEO_PID && starts_unit(p))
        .map(|(i, _)| i)
        .nth(5)
        .unwrap();
    let hole = (start + 1..)
        .find(|&i| pid_of(packets[i]) == VIDEO_PID)
        .unwrap();
    assert!(!starts_unit(packets[hole]));
    let damaged: Vec<u8> = packets
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != hole)
        .flat_map(|(_, p)| p.iter().copied())
        .collect();

    let (_, frames) = demux(&damaged, 64 * 1024);
    let video: Vec<u8> = of_pid(&frames, VIDEO_PID)
        .iter()
        .map(|f| *f.bytes.last().unwrap())
        .collect();
    let expected: Vec<u8> = (0..FPS as u8).filter(|n| *n != 5).collect();
    assert_eq!(video, expected, "unit 5 is gone, and only unit 5");
    assert!(
        of_pid(&frames, VIDEO_PID)
            .iter()
            .all(|f| f.bytes.len() == 600),
        "nothing short got through"
    );
}

/// A loss that ends exactly where the next PES begins looks like a join.
/// When the unit said how long it would be — audio does — it is held to
/// that: cut short, it is dropped, not passed on as if it were whole.
///
/// (An unbounded unit, which is what video normally is, says nothing, and
/// is passed on. That is the trade: ffmpeg and GStreamer make the same one,
/// and the alternative loses a frame at every join of every HLS stream
/// packaged this way.)
#[test]
fn a_bounded_unit_cut_short_before_a_restart_is_dropped() {
    let stream = second(&mut av_mux(), 0);
    let packets: Vec<&[u8]> = stream.chunks(PACKET).collect();
    let audio: Vec<usize> = (0..packets.len())
        .filter(|&i| pid_of(packets[i]) == AUDIO_PID)
        .collect();
    // The last packet of the third audio PES: the audio packet just before
    // the fourth one starts.
    let fourth = audio
        .iter()
        .position(|&i| starts_unit(packets[i]))
        .map(|_| {
            audio
                .iter()
                .enumerate()
                .filter(|(_, i)| starts_unit(packets[**i]))
                .map(|(at, _)| at)
                .nth(3)
                .unwrap()
        })
        .unwrap();
    let hole = audio[fourth - 1];
    assert!(
        !starts_unit(packets[hole]),
        "the tail of a PES, not a whole one"
    );
    let damaged: Vec<u8> = packets
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != hole)
        .flat_map(|(_, p)| p.iter().copied())
        .collect();

    let (_, frames) = demux(&damaged, 64 * 1024);
    let audio = of_pid(&frames, AUDIO_PID);
    let tags: Vec<u8> = audio.iter().map(|f| *f.bytes.last().unwrap()).collect();
    let total = (AUDIO_RATE / 1024 / FRAMES_PER_PES) * FRAMES_PER_PES;
    let expected: Vec<u8> = (0..total as u8).filter(|n| !(6..9).contains(n)).collect();
    assert_eq!(tags, expected, "the third PES's three frames are gone");
    assert!(
        audio.iter().all(|f| f.bytes.len() == 207),
        "and nothing partial came out"
    );
    assert_eq!(
        of_pid(&frames, VIDEO_PID).len() as u64,
        FPS,
        "video is untouched"
    );
}
