//! `FMp4Mux`: fragmented MP4 written, then read back (#353).
//!
//! Every check reads the muxer's output with `FMp4Demux` — the reader the
//! tree already trusts against ffmpeg's own fragments (#348) — so a write →
//! read round trip says the boxes mean what they were meant to.
#![cfg(feature = "mp4-demux")]

use std::time::Duration;

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::clock::ClockTime;
use parallax::codec::adts::AdtsConfig;
use parallax::element::{Demuxer, Muxer, MuxerInput, PadId};
use parallax::elements::{FMp4Demux, FMp4Mux};
use parallax::memory::SharedArena;
use parallax::metadata::Metadata;

const VIDEO: PadId = PadId(0);
const AUDIO: PadId = PadId(1);

fn fixture(name: &str) -> Vec<u8> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fmp4/h264");
    std::fs::read(dir.join(name)).expect("fixture")
}

/// Everything a fragmented stream holds, as `FMp4Demux` reads it.
fn read_back(bytes: &[u8]) -> (FMp4Demux, Vec<(PadId, Buffer)>) {
    let mut demux = FMp4Demux::new();
    let mut out: Vec<_> = demux.push(bytes).expect("demux").0.into_iter().collect();
    out.extend(Demuxer::flush(&mut demux).expect("flush").0);
    (demux, out)
}

/// ffmpeg's H.264 (with B-frames) + AAC fragments, as samples.
fn source() -> (Vec<(PadId, Buffer)>, AdtsConfig) {
    let mut bytes = fixture("init.mp4");
    bytes.extend(fixture("seg0.m4s"));
    bytes.extend(fixture("seg1.m4s"));
    let (demux, samples) = read_back(&bytes);
    let audio = demux
        .audio_track()
        .and_then(|t| t.audio_info.clone())
        .expect("an audio track");
    let config = AdtsConfig {
        object_type: audio.object_type.expect("esds"),
        frequency_index: audio.freq_index.expect("esds"),
        channel_configuration: audio.channel_config.expect("esds"),
    };
    (samples, config)
}

/// Run `samples` through `mux`: its buffers, in order, EOS drained.
fn mux_all(mut mux: FMp4Mux, samples: &[(PadId, Buffer)]) -> Vec<Buffer> {
    let mut out = Vec::new();
    for (pad, buffer) in samples {
        out.extend(mux.mux(MuxerInput::new(*pad, buffer.clone())).expect("mux"));
    }
    while let Some(buffer) = mux.flush().expect("flush") {
        out.push(buffer);
    }
    out
}

fn concat(buffers: &[Buffer]) -> Vec<u8> {
    buffers.iter().flat_map(|b| b.as_bytes().to_vec()).collect()
}

fn on(samples: &[(PadId, Buffer)], pad: PadId) -> Vec<&Buffer> {
    samples
        .iter()
        .filter(|(p, _)| *p == pad)
        .map(|(_, b)| b)
        .collect()
}

/// The bodies of the boxes at `path`, from the top of `data`.
fn boxes<'a>(data: &'a [u8], path: &[&[u8; 4]]) -> Vec<&'a [u8]> {
    let Some((first, rest)) = path.split_first() else {
        return vec![data];
    };
    let mut found = Vec::new();
    let mut at = 0;
    while at + 8 <= data.len() {
        let len = be32(&data[at..]) as usize;
        assert!(len >= 8 && at + len <= data.len(), "a box at {at}");
        if &data[at + 4..at + 8] == *first {
            found.extend(boxes(&data[at + 8..at + len], rest));
        }
        at += len;
    }
    found
}

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes(b[..4].try_into().unwrap())
}

/// Each track's edit list, as `(segment_duration, media_time)`.
fn edit_lists(stream: &[u8]) -> Vec<Vec<(u64, i64)>> {
    boxes(stream, &[b"moov", b"trak", b"edts", b"elst"])
        .into_iter()
        .map(|elst| {
            let long = elst[0] == 1;
            let entry = if long { 20 } else { 12 };
            (0..be32(&elst[4..]) as usize)
                .map(|i| {
                    let e = &elst[8 + i * entry..];
                    if long {
                        let field = |at: usize| e[at..at + 8].try_into().unwrap();
                        (u64::from_be_bytes(field(0)), i64::from_be_bytes(field(8)))
                    } else {
                        (u64::from(be32(e)), i64::from(be32(&e[4..]) as i32))
                    }
                })
                .collect()
        })
        .collect()
}

/// Every `trun`'s version, and each sample's decode time and composition
/// offset as the fragments write them: its `tfdt` plus the durations before
/// it, and its offset (0 when the `trun` carries none).
fn written_times(stream: &[u8]) -> (Vec<u8>, Vec<(u64, i64)>) {
    let (mut versions, mut times) = (Vec::new(), Vec::new());
    for traf in boxes(stream, &[b"moof", b"traf"]) {
        let tfdt = boxes(traf, &[b"tfdt"])[0];
        let mut dts = u64::from_be_bytes(tfdt[4..12].try_into().unwrap());
        for trun in boxes(traf, &[b"trun"]) {
            versions.push(trun[0]);
            let flags = be32(trun) & 0x00FF_FFFF;
            let mut at = 8 + if flags & 0x001 != 0 { 4 } else { 0 };
            at += if flags & 0x004 != 0 { 4 } else { 0 };
            for _ in 0..be32(&trun[4..]) {
                let mut field = |bit: u32| {
                    (flags & bit != 0).then(|| {
                        at += 4;
                        be32(&trun[at - 4..])
                    })
                };
                let duration = field(0x100).expect("a duration per sample");
                field(0x200);
                field(0x400);
                let cts = field(0x800).map_or(0, |cts| match trun[0] {
                    0 => i64::from(cts),
                    _ => i64::from(cts as i32),
                });
                times.push((dts, cts));
                dts += u64::from(duration);
            }
        }
    }
    (versions, times)
}

/// The whole stream comes back as it went in: every sample's bytes, its
/// presentation and decode times, and which are keyframes — B-frames and
/// all, so the composition offsets are exercised.
#[test]
fn a_stream_comes_back_sample_for_sample() {
    let (samples, config) = source();
    let out = mux_all(
        FMp4Mux::new().with_video().with_audio(Some(config)),
        &samples,
    );

    assert!(
        out[0].metadata().flags.is_header(),
        "the init segment first"
    );
    assert!(out[1..].iter().all(|b| !b.metadata().flags.is_header()));
    assert!(
        out[1..].iter().all(|b| b.metadata().is_keyframe()),
        "with video, every fragment opens with a keyframe"
    );

    // A stream that states its decode times has nothing to shift (#780):
    // no edit list, and no offset is negative.
    let bytes = concat(&out);
    assert!(edit_lists(&bytes).is_empty());
    let (versions, _) = written_times(&bytes);
    assert!(versions.iter().all(|&v| v == 0), "{versions:?}");

    let (_, back) = read_back(&bytes);
    // What ffprobe counts in the fixture (`packets.csv`).
    assert_eq!(on(&samples, VIDEO).len(), 50);
    assert_eq!(on(&samples, AUDIO).len(), 95);
    for pad in [VIDEO, AUDIO] {
        let (before, after) = (on(&samples, pad), on(&back, pad));
        assert_eq!(before.len(), after.len(), "{pad:?}: every sample");
        for (i, (a, b)) in before.iter().zip(&after).enumerate() {
            assert_eq!(a.as_bytes(), b.as_bytes(), "{pad:?} sample {i}: bytes");
            let (a, b) = (a.metadata(), b.metadata());
            assert_eq!(a.pts, b.pts, "{pad:?} sample {i}: pts");
            assert_eq!(
                a.effective_dts(),
                b.effective_dts(),
                "{pad:?} sample {i}: dts"
            );
            assert_eq!(a.is_keyframe(), b.is_keyframe(), "{pad:?} sample {i}: sync");
        }
    }
}

/// `tests/fixtures/tiny_h264_bframes.mkv`'s video, as `MkvDemux` gives it:
/// x264 with B-frames, presentation times only.
#[cfg(feature = "mkv-demux")]
fn matroska_b_frames() -> Vec<(PadId, Buffer)> {
    use parallax::element::DemuxerProduce;
    let file = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/tiny_h264_bframes.mkv"),
    )
    .expect("fixture");
    let mut demux = parallax::elements::MkvDemux::new(std::io::Cursor::new(file)).unwrap();
    let mut video = Vec::new();
    loop {
        match demux.produce().unwrap() {
            DemuxerProduce::Routed(routed) => {
                video.extend(routed.into_iter().map(|(_, b)| (VIDEO, b)));
            }
            DemuxerProduce::Eos => return video,
            DemuxerProduce::WouldBlock => unreachable!("MkvDemux never blocks"),
        }
    }
}

/// An x264 stream with B-frames read from Matroska, which states no decode
/// times, muxes to fragmented MP4 (#650): the writer derives them from the
/// reorder depth its SPS states (2), and every frame comes back at its own
/// presentation time. It took the missing DTS as the PTS and refused the
/// first B-frame: "decode time went back".
///
/// The decode times are moved on by the lead-in, so none is before zero,
/// and the composition times with them, so no offset is negative; the init
/// segment's edit list takes the lead-in back off (#780) — the form
/// `Mp4Mux` writes. Each B-frame had a negative offset and there was no
/// edit list, which ffmpeg presents a frame late: ffprobe gave the video a
/// start of 0.042333 where the source starts at 0.
#[cfg(feature = "mkv-demux")]
#[test]
fn a_matroska_stream_with_b_frames_muxes_to_fragmented_mp4() {
    let video = matroska_b_frames();
    assert_eq!(video.len(), 24);
    assert!(video.iter().all(|(_, b)| b.metadata().dts.is_none()));
    assert!(
        video
            .windows(2)
            .any(|w| w[1].1.metadata().pts < w[0].1.metadata().pts),
        "the fixture reorders"
    );

    let out = mux_all(FMp4Mux::new().with_video(), &video);
    let bytes = concat(&out);
    // FMP4_BFRAMES_KEEP=<file> keeps the stream, for ffprobe or a browser.
    if let Some(keep) = std::env::var_os("FMP4_BFRAMES_KEEP") {
        std::fs::write(keep, &bytes).unwrap();
    }
    // One edit, to the end of whatever the fragments bring (a duration of
    // zero), its media time the lead-in: two frames, at 90 kHz.
    let edits = edit_lists(&bytes);
    assert_eq!(edits.len(), 1, "{edits:?}");
    assert_eq!(edits[0].len(), 1, "{edits:?}");
    let (span, lead) = edits[0][0];
    assert_eq!(span, 0);
    let ticks = |t: ClockTime| ((t.nanos() * 9 + 50_000) / 100_000) as i64;
    // A frame: what the first buffer says it lasts, else a 30th of a second.
    let frame = video[0].1.metadata().duration;
    let frame = if frame.is_some() && frame > ClockTime::ZERO {
        ticks(frame)
    } else {
        3000
    };
    assert_eq!(lead, 2 * frame);
    // No offset is negative, so every trun is version 0.
    let (versions, times) = written_times(&bytes);
    assert!(!versions.is_empty());
    assert!(versions.iter().all(|&v| v == 0), "{versions:?}");
    assert!(times.iter().all(|&(_, cts)| cts >= 0), "{times:?}");
    // ffmpeg's start: the earliest composition time less the edit, which
    // is the first frame's presentation time.
    let earliest = times.iter().map(|&(dts, cts)| dts as i64 + cts).min();
    let first = video.iter().map(|(_, b)| b.metadata().pts).min().unwrap();
    assert_eq!(earliest.map(|t| t - lead), Some(ticks(first)));

    let (_, back) = read_back(&bytes);
    assert_eq!(back.len(), video.len());
    for (i, ((_, sent), (_, got))) in video.iter().zip(&back).enumerate() {
        let (sent, got) = (sent.metadata(), got.metadata());
        assert_eq!(sent.pts, got.pts, "frame {i}: presented at its own time");
        assert_eq!(sent.is_keyframe(), got.is_keyframe(), "frame {i}: sync");
        // The lead-in decodes before zero, which the reader clamps (#716).
        assert!(got.dts <= got.pts, "frame {i}: decoded no later than shown");
    }
    let decode: Vec<_> = back.iter().map(|(_, b)| b.metadata().dts).collect();
    assert!(decode.windows(2).all(|w| w[0] <= w[1]), "{decode:?}");
}

/// A Matroska stream with B-frames, muxed to fragmented MP4, read back and
/// muxed again to a whole MP4 (#780, #716): every frame keeps its own PTS.
/// `FMp4Mux` derives the decode times and shifts the track with an edit
/// list, so `FMp4Demux` reads the lead-in's decode times before zero,
/// clamped to it; `Mp4Mux` rebuilds them.
#[cfg(feature = "mkv-demux")]
#[test]
fn a_matroska_stream_through_fragments_remuxes_to_mp4() {
    use parallax::codec::annexb::extract_param_sets;
    use parallax::elements::demux::Mp4Demux;
    use parallax::elements::mux::{Mp4Mux, Mp4MuxConfig, Mp4VideoTrackConfig};
    let video = matroska_b_frames();
    let fragments = concat(&mux_all(FMp4Mux::new().with_video(), &video));
    let (_, back) = read_back(&fragments);
    assert_eq!(back.len(), video.len());
    let decode: Vec<_> = back.iter().map(|(_, b)| b.metadata().dts).collect();
    assert_eq!(decode[0], decode[1], "the lead-in is clamped: {decode:?}");

    let first = back[0].1.as_bytes();
    let (Some(sps), Some(pps)) = extract_param_sets(first) else {
        panic!("the first sample is a keyframe with its parameter sets");
    };
    let mut mux = Mp4Mux::new(std::io::Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
    let track = mux
        .add_video_track(Mp4VideoTrackConfig::h264(64, 64, &sps, &pps))
        .unwrap();
    for (_, b) in &back {
        let m = b.metadata();
        mux.write_video_sample_annex_b(
            track,
            b.as_bytes(),
            m.pts,
            m.dts,
            m.duration,
            m.is_keyframe(),
        )
        .expect("Mp4Mux takes what FMp4Demux reads back");
    }
    let file = mux.finish().unwrap().into_inner();

    let mut demux = Mp4Demux::new(std::io::Cursor::new(file.clone()), file.len() as u64).unwrap();
    let id = demux.video_track_id().unwrap();
    let mut shown = Vec::new();
    while let Some(s) = demux.read_sample(id).unwrap() {
        shown.push(s.pts_ns);
    }
    let want: Vec<u64> = video
        .iter()
        .map(|(_, b)| b.metadata().pts.nanos())
        .collect();
    assert_eq!(shown, want, "every frame at its own PTS");
}

/// A Matroska stream with B-frames through fragmented MP4 twice (#886):
/// `FMp4Mux` derives its decode times and shifts the track by an edit list
/// (#780), so `FMp4Demux` reads the first three back tied at zero, the
/// lead-in's clamped there. The second `FMp4Mux` decodes them back from the
/// first that advances and shifts the track by its own edit list: every
/// frame is presented at its source PTS, no sample lasts nothing, the
/// decode times it writes rise, and the stream is the first one's, byte for
/// byte. It closed the first two at a duration of zero, their decode times
/// tied.
#[cfg(feature = "mkv-demux")]
#[test]
fn a_matroska_stream_through_fragments_twice_keeps_its_times() {
    let video = matroska_b_frames();
    let once = concat(&mux_all(FMp4Mux::new().with_video(), &video));
    let (_, back) = read_back(&once);
    let decode: Vec<_> = back.iter().map(|(_, b)| b.metadata().dts).collect();
    assert!(
        decode[0] == decode[2] && decode[2] < decode[3],
        "the lead-in is clamped: {decode:?}"
    );
    let back: Vec<(PadId, Buffer)> = back.into_iter().map(|(_, b)| (VIDEO, b)).collect();
    let twice = concat(&mux_all(FMp4Mux::new().with_video(), &back));
    // FMP4_TWICE_KEEP=<file> keeps the stream, for ffprobe.
    if let Some(keep) = std::env::var_os("FMP4_TWICE_KEEP") {
        std::fs::write(keep, &twice).unwrap();
    }

    let (_, again) = read_back(&twice);
    assert_eq!(again.len(), video.len());
    for (i, (((_, sent), (_, given)), (_, got))) in video.iter().zip(&back).zip(&again).enumerate()
    {
        let (sent, given, got) = (sent.metadata(), given.metadata(), got.metadata());
        assert!(got.duration > ClockTime::ZERO, "frame {i} lasts nothing");
        assert_eq!(sent.pts, got.pts, "frame {i}: presented at its own time");
        assert_eq!(given.dts, got.dts, "frame {i}: read back as it was given");
    }
    let (versions, times) = written_times(&twice);
    assert!(
        times.windows(2).all(|w| w[0].0 < w[1].0),
        "the decode times written rise: {times:?}"
    );
    assert!(versions.iter().all(|&v| v == 0), "{versions:?}");
    // The lead-in the first muxer derived, given back as the same edit: one,
    // to the end of whatever the fragments bring.
    let edits = edit_lists(&twice);
    assert_eq!(edits, edit_lists(&once));
    assert_eq!((edits.len(), edits[0].len()), (1, 1), "{edits:?}");
    let (span, lead) = edits[0][0];
    assert_eq!(span, 0);
    let earliest = times.iter().map(|&(dts, cts)| dts as i64 + cts).min();
    let first = video.iter().map(|(_, b)| b.metadata().pts).min().unwrap();
    let ticks = |t: ClockTime| ((t.nanos() * 9 + 50_000) / 100_000) as i64;
    assert_eq!(
        earliest.map(|t| t - lead),
        Some(ticks(first)),
        "ffmpeg's start"
    );
    // What the second muxer was given is what the first one wrote, read
    // back: it writes the same bytes.
    assert!(twice == once, "the same stream, written twice");
}

/// A buffer the muxer refuses leaves nothing behind (#411's review): a
/// video access unit and a raw AAC unit, each stamped behind its track, are
/// refused mid-stream, and the stream around them still comes back sample
/// for sample — the refused bytes, left staged, would shift every later
/// sample's.
#[test]
fn a_refused_buffer_leaves_nothing_behind() {
    let (samples, config) = source();
    let mut mux = FMp4Mux::new().with_video().with_audio(Some(config));
    let mut out = Vec::new();
    let (mut video, mut audio, mut refused) = (0, 0, 0);
    for (pad, buffer) in &samples {
        out.extend(mux.mux(MuxerInput::new(*pad, buffer.clone())).expect("mux"));
        let count = if *pad == VIDEO {
            &mut video
        } else {
            &mut audio
        };
        *count += 1;
        if *count == 10 {
            let mut behind = buffer.clone();
            let meta = behind.metadata_mut();
            meta.pts = ClockTime::ZERO;
            meta.dts = ClockTime::ZERO;
            let err = mux
                .mux(MuxerInput::new(*pad, behind))
                .expect_err("a decode time going back is refused");
            assert!(err.to_string().contains("went back"), "{err}");
            refused += 1;
        }
    }
    while let Some(buffer) = mux.flush().expect("flush") {
        out.push(buffer);
    }
    assert_eq!(refused, 2, "one of each");

    let (_, back) = read_back(&concat(&out));
    for pad in [VIDEO, AUDIO] {
        let (before, after) = (on(&samples, pad), on(&back, pad));
        assert_eq!(
            before.len(),
            after.len(),
            "{pad:?}: every sample, and no more"
        );
        for (i, (a, b)) in before.iter().zip(&after).enumerate() {
            assert_eq!(a.as_bytes(), b.as_bytes(), "{pad:?} sample {i}: bytes");
            assert_eq!(
                a.metadata().pts,
                b.metadata().pts,
                "{pad:?} sample {i}: pts"
            );
        }
    }
}

/// A fragment ends at a keyframe once it holds the duration asked for: at
/// every keyframe by default (the fixture's GOP is a second), at every
/// other one when two seconds are asked for.
#[test]
fn fragments_end_at_keyframes_once_long_enough() {
    let (samples, config) = source();
    let keyframes = on(&samples, VIDEO)
        .iter()
        .filter(|b| b.metadata().is_keyframe())
        .count();
    assert!(keyframes >= 2, "the fixture has {keyframes} keyframes");

    let every = mux_all(
        FMp4Mux::new().with_video().with_audio(Some(config)),
        &samples,
    );
    assert_eq!(every.len() - 1, keyframes, "a fragment per keyframe");

    let fewer = mux_all(
        FMp4Mux::new()
            .with_video()
            .with_audio(Some(config))
            .with_fragment_duration(Duration::from_secs(5)),
        &samples,
    );
    assert_eq!(fewer.len() - 1, 1, "five seconds: the whole fixture in one");

    // A fragment's buffer says where it starts and how long it lasts.
    let first = every[1].metadata();
    let second = every[2].metadata();
    assert_eq!(first.pts + first.duration, second.pts);
}

fn arena() -> SharedArena {
    SharedArena::new(4096, 64).unwrap()
}

fn buffer(arena: &SharedArena, data: &[u8], pts: ClockTime) -> Buffer {
    arena.reclaim();
    let mut slot = arena.acquire().expect("a slot");
    slot.data_mut()[..data.len()].copy_from_slice(data);
    let mut meta = Metadata::default();
    meta.pts = pts;
    Buffer::new(MemoryHandle::with_len(slot, data.len()), meta)
}

/// ADTS says what it is: an audio-only muxer needs no configuration, takes
/// a buffer holding several frames apart, and cuts by duration.
#[test]
fn adts_audio_describes_itself() {
    let config = AdtsConfig {
        object_type: 2,
        frequency_index: 3, // 48 kHz
        channel_configuration: 2,
    };
    let frame = |fill: u8| {
        let payload = [fill; 20];
        let mut f = config.header(payload.len()).unwrap().to_vec();
        f.extend_from_slice(&payload);
        f
    };
    let arena = arena();
    let frame_ns = 1024 * 1_000_000_000 / 48_000;
    let mut mux = FMp4Mux::new()
        .with_audio(None)
        .with_fragment_duration(Duration::from_millis(500));
    let mut out = Vec::new();
    // Two frames a buffer, for two seconds.
    for i in 0..47u64 {
        let mut two = frame(2 * i as u8);
        two.extend(frame(2 * i as u8 + 1));
        let pts = ClockTime::from_nanos(2 * i * frame_ns);
        out.extend(
            mux.mux(MuxerInput::new(PadId(0), buffer(&arena, &two, pts)))
                .unwrap(),
        );
    }
    while let Some(b) = mux.flush().unwrap() {
        out.push(b);
    }
    assert!(out[0].metadata().flags.is_header());
    assert!(
        out.len() >= 4,
        "half-second fragments of two seconds: {}",
        out.len()
    );

    let mut demux = FMp4Demux::new();
    let back: Vec<_> = demux.push(&concat(&out)).unwrap().0.into_iter().collect();
    let info = demux
        .audio_track()
        .and_then(|t| t.audio_info.clone())
        .unwrap();
    assert_eq!(info.sample_rate, 48_000);
    assert_eq!(info.channels, 2);
    let back: Vec<_> = back
        .iter()
        .chain(Demuxer::flush(&mut demux).unwrap().0.iter())
        .map(|(_, b)| b.clone())
        .collect();
    assert_eq!(back.len(), 94, "every frame, one sample each");
    for (i, b) in back.iter().enumerate() {
        assert_eq!(
            b.as_bytes(),
            [i as u8; 20],
            "frame {i}: the payload, no header"
        );
    }
}

/// Raw AAC states nothing about itself: without a configuration it is an
/// error that names both ways out.
#[test]
fn raw_aac_without_a_configuration_says_what_to_do() {
    let arena = arena();
    let mut mux = FMp4Mux::new().with_audio(None);
    let err = mux
        .mux(MuxerInput::new(
            PadId(0),
            buffer(&arena, &[0x21, 0x10, 0x05], ClockTime::ZERO),
        ))
        .unwrap_err()
        .to_string();
    assert!(err.contains("with_audio") && err.contains("adts"), "{err}");
}

/// A stream cannot start mid-GOP: what comes before the first keyframe is
/// dropped and counted, and the init segment waits for that keyframe.
#[test]
fn video_before_the_first_keyframe_is_dropped() {
    let (samples, _) = source();
    let video = on(&samples, VIDEO);
    let second_gop = video
        .iter()
        .skip(1)
        .position(|b| b.metadata().is_keyframe())
        .expect("a second keyframe")
        + 1;

    let mut mux = FMp4Mux::new().with_video();
    let mut out = Vec::new();
    // Joined after the first keyframe.
    for b in &video[1..] {
        out.extend(mux.mux(MuxerInput::new(PadId(0), (*b).clone())).unwrap());
    }
    while let Some(b) = mux.flush().unwrap() {
        out.push(b);
    }
    assert_eq!(mux.stats().before_keyframe, second_gop as u64 - 1);
    let (_, back) = read_back(&concat(&out));
    assert_eq!(back.len(), video.len() - second_gop);
    assert!(back[0].1.metadata().is_keyframe());
}

/// A declared track that never says what it is does not hold the stream
/// back past its end: the init segment goes out without it.
#[test]
fn a_silent_track_is_left_out_at_the_end() {
    let (samples, _) = source();
    let video: Vec<_> = samples
        .iter()
        .filter(|(p, _)| *p == VIDEO)
        .cloned()
        .collect();
    let out = mux_all(FMp4Mux::new().with_video().with_audio(None), &video);
    assert!(out[0].metadata().flags.is_header());
    let (demux, back) = read_back(&concat(&out));
    assert!(
        demux.audio_track().is_none(),
        "no audio track in the init segment"
    );
    assert_eq!(back.len(), video.len());
}

/// The pipeline #353 was filed for: test video, encoded, muxed and written
/// as DASH. Every segment on disk is then read **on its own** after the
/// init segment — the way a player that joins there reads it — and decoded.
#[cfg(feature = "h264")]
mod dash {
    use super::*;
    use parallax::converters::PixelFormat;
    use parallax::element::Transform;
    use parallax::elements::VideoTestSrc;
    use parallax::elements::codec::{H264Decoder, H264Encoder, H264EncoderConfig};
    use parallax::elements::streaming::{
        DashAdaptationSet, DashConfig, DashRepresentation, DashSink,
    };
    use parallax::elements::transform::VideoConvertElement;
    use parallax::pipeline::Pipeline;

    const FPS: u32 = 25;
    const SECONDS: u64 = 4;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_encoder_through_the_muxer_into_dash_plays_from_every_segment() {
        let dir = tempfile::tempdir().unwrap();
        let config = DashConfig {
            output_dir: dir.path().to_path_buf(),
            segment_duration: 2.0,
            segment_window: 0,
            adaptation_sets: vec![
                DashAdaptationSet::video(0, "avc1.42c01e")
                    .with_representation(DashRepresentation::video("v", 500_000, 160, 120)),
            ],
            ..DashConfig::default()
        };

        let src = VideoTestSrc::new()
            .with_resolution(160, 120)
            .with_framerate(FPS, 1)
            .with_num_frames(SECONDS * u64::from(FPS));
        let convert = VideoConvertElement::new().with_output_format(PixelFormat::I420);
        let mut encoder_config = H264EncoderConfig::new()
            .bitrate(300_000)
            .keyframe_interval(FPS);
        encoder_config.scene_change_detect = false;
        let encoder = H264Encoder::new(encoder_config).unwrap();

        let mut pipeline = Pipeline::new();
        let s = pipeline.add_source("src", src);
        let c = pipeline.add_transform("convert", convert);
        let e = pipeline.add_transform("enc", encoder);
        let m = pipeline.add_muxer("mux", FMp4Mux::new().with_video());
        let k = pipeline.add_sink("dash", DashSink::new(config).unwrap());
        pipeline.link(s, c).unwrap();
        pipeline.link(c, e).unwrap();
        pipeline.link_pads(e, "src", m, "video_0").unwrap();
        pipeline.link(m, k).unwrap();
        pipeline.run().await.unwrap();

        let init = std::fs::read(dir.path().join("init.mp4")).expect("an init segment");
        let mut segments: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "m4s"))
            .collect();
        segments.sort();
        assert_eq!(segments.len(), 2, "four seconds in two-second segments");

        // The manifest names the files that are there: its initialization
        // segment, and its media template at each segment's number.
        let manifest = std::fs::read_to_string(dir.path().join("manifest.mpd")).unwrap();
        assert!(
            manifest.contains(r#"initialization="init.mp4""#),
            "{manifest}"
        );
        let template = manifest
            .split(r#"media=""#)
            .nth(1)
            .and_then(|rest| rest.split('"').next())
            .expect("a media template");
        for (n, segment) in segments.iter().enumerate() {
            let named = template.replace("$Number%06d$", &format!("{:06}", n + 1));
            assert_eq!(
                segment.file_name().unwrap().to_str(),
                Some(named.as_str()),
                "the manifest's segment {} is the file on disk",
                n + 1
            );
        }

        let mut frames = 0;
        for segment in &segments {
            let mut bytes = init.clone();
            bytes.extend(std::fs::read(segment).unwrap());
            let (_, samples) = read_back(&bytes);
            assert!(
                samples[0].1.metadata().is_keyframe(),
                "{}: opens with a keyframe",
                segment.display()
            );
            // A decoder that has seen nothing else decodes all of it.
            let mut decoder = H264Decoder::new().unwrap();
            let mut pictures = 0;
            for (_, sample) in &samples {
                if let Some(picture) = decoder.transform(sample.clone()).unwrap().into_single() {
                    assert_eq!(picture.metadata().video_dims(), Some((160, 120)));
                    pictures += 1;
                }
            }
            for picture in decoder.flush().unwrap() {
                assert_eq!(picture.metadata().video_dims(), Some((160, 120)));
                pictures += 1;
            }
            assert_eq!(
                pictures,
                samples.len(),
                "{}: every frame decodes",
                segment.display()
            );
            frames += samples.len();
            if let Some(keep) = std::env::var_os("FMP4_DASH_KEEP") {
                let keep = std::path::PathBuf::from(keep);
                std::fs::create_dir_all(&keep).unwrap();
                std::fs::copy(dir.path().join("init.mp4"), keep.join("init.mp4")).unwrap();
                std::fs::copy(segment, keep.join(segment.file_name().unwrap())).unwrap();
            }
        }
        assert_eq!(
            frames,
            (SECONDS * u64::from(FPS)) as usize,
            "every frame, once"
        );
    }
}

/// Synthetic H.264 access units, 25 a second, a keyframe (with SPS and PPS)
/// every second: enough for the muxer, which reads NAL headers, not slices.
fn synthetic_video(arena: &SharedArena, n: u64) -> Buffer {
    let key = n.is_multiple_of(25);
    let mut au: Vec<u8> = Vec::new();
    if key {
        au.extend([0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1e, 0xab]);
        au.extend([0, 0, 0, 1, 0x68, 0xce, 0x3c, 0x80]);
        au.extend([0, 0, 0, 1, 0x65, 0x88, 0x84, 0x21]);
    } else {
        au.extend([0, 0, 0, 1, 0x41, 0x9a, 0x02, n as u8]);
    }
    let mut buffer = buffer(arena, &au, ClockTime::from_millis(n * 40));
    let meta = buffer.metadata_mut();
    meta.set_coded_video_dims(parallax::format::VideoCodec::H264, 64, 64);
    if key {
        *meta = meta.clone().keyframe();
    }
    buffer
}

/// A declared track that stays silent while the other plays does not hold
/// the stream back for the whole run: ten seconds in, the init segment goes
/// out without it, and fragments follow.
#[test]
fn a_silent_track_holds_the_stream_back_ten_seconds_at_most() {
    let arena = arena();
    let mut mux = FMp4Mux::new().with_video().with_audio(None);
    let mut first = None;
    let mut out = Vec::new();
    for n in 0..15 * 25 {
        if let Some(b) = mux
            .mux(MuxerInput::new(VIDEO, synthetic_video(&arena, n)))
            .unwrap()
        {
            first.get_or_insert(n);
            out.push(b.as_bytes().to_vec());
        }
    }
    let first = first.expect("the init segment before the end of the stream");
    assert!(
        (250..=260).contains(&first),
        "the init segment went out at access unit {first}: ten seconds in"
    );
    assert!(out.len() > 2, "and fragments after it: {}", out.len());
    let mut demux = FMp4Demux::new();
    demux.push(&out.concat()).unwrap();
    assert!(demux.audio_track().is_none());
}

/// A fragment is as large as what it holds, and the muxer's arena grows to
/// it (#448 — the element's store is the writer's, and must size slots as
/// the element's own arena did): 200 KB access units make 5 MB fragments,
/// and they go out as the stream runs, not at its end.
#[test]
fn a_fragment_of_megabytes_goes_out_mid_stream() {
    const UNIT: usize = 200 * 1024;
    let arena = SharedArena::new(UNIT + 4096, 8).unwrap();
    let mut mux = FMp4Mux::new().with_video();
    let (mut mid_stream, mut out) = (0usize, Vec::new());
    for n in 0..3 * 25u64 {
        let key = n.is_multiple_of(25);
        let mut au: Vec<u8> = Vec::new();
        if key {
            au.extend([0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1e, 0xab]);
            au.extend([0, 0, 0, 1, 0x68, 0xce, 0x3c, 0x80]);
            au.extend([0, 0, 0, 1, 0x65, 0x88]);
        } else {
            au.extend([0, 0, 0, 1, 0x41, 0x9a]);
        }
        au.resize(UNIT, 0x55);
        let mut input = buffer(&arena, &au, ClockTime::from_millis(n * 40));
        let meta = input.metadata_mut();
        meta.set_coded_video_dims(parallax::format::VideoCodec::H264, 64, 64);
        if key {
            *meta = meta.clone().keyframe();
        }
        if let Some(b) = mux.mux(MuxerInput::new(VIDEO, input)).expect("mux") {
            mid_stream += 1;
            out.push(b);
        }
    }
    while let Some(b) = mux.flush().expect("flush") {
        out.push(b);
    }

    // The init segment and two whole seconds before the end; the third
    // second at the flush.
    assert_eq!(mid_stream, 3, "init + two fragments while the stream ran");
    assert_eq!(out.len(), 4);
    assert!(
        out[1].len() > 24 * UNIT,
        "a fragment holds its second: {} bytes",
        out[1].len()
    );
    let (_, samples) = read_back(&concat(&out));
    assert_eq!(samples.len(), 75, "every access unit comes back");
}

/// An audio buffer with no timestamp starts where the one before ended.
#[test]
fn unstamped_audio_continues_the_count() {
    let config = AdtsConfig {
        object_type: 2,
        frequency_index: 4, // 44.1 kHz
        channel_configuration: 1,
    };
    let arena = arena();
    let mut mux = FMp4Mux::new()
        .with_audio(Some(config))
        .with_fragment_duration(Duration::from_secs(10));
    let mut out = Vec::new();
    for n in 0..10u8 {
        let mut b = buffer(&arena, &[n; 12], ClockTime::NONE);
        b.metadata_mut().pts = ClockTime::NONE;
        out.extend(mux.mux(MuxerInput::new(PadId(0), b)).unwrap());
    }
    while let Some(b) = mux.flush().unwrap() {
        out.push(b);
    }
    let (_, back) = read_back(&concat(&out));
    let pts: Vec<_> = back.iter().map(|(_, b)| b.metadata().pts.nanos()).collect();
    assert_eq!(pts.len(), 10);
    for (i, at) in pts.iter().enumerate() {
        let expected = i as u64 * 1024 * 1_000_000_000 / 44_100;
        assert!(
            at.abs_diff(expected) <= 1,
            "frame {i} at {at}, not {expected}"
        );
    }
}

/// The same with ADTS, several frames to a buffer: each frame a frame
/// after the one before, and the last one as long as its header says.
#[test]
fn unstamped_adts_continues_the_count() {
    let config = AdtsConfig {
        object_type: 2,
        frequency_index: 4, // 44.1 kHz
        channel_configuration: 1,
    };
    let frame = |fill: u8| {
        let mut f = config.header(12).unwrap().to_vec();
        f.extend_from_slice(&[fill; 12]);
        f
    };
    let arena = arena();
    let mut mux = FMp4Mux::new()
        .with_audio(None)
        .with_fragment_duration(Duration::from_secs(10));
    let mut out = Vec::new();
    for n in 0..5u8 {
        let mut three = frame(3 * n);
        three.extend(frame(3 * n + 1));
        three.extend(frame(3 * n + 2));
        let mut b = buffer(&arena, &three, ClockTime::NONE);
        b.metadata_mut().pts = ClockTime::NONE;
        out.extend(mux.mux(MuxerInput::new(PadId(0), b)).unwrap());
    }
    while let Some(b) = mux.flush().unwrap() {
        out.push(b);
    }
    let (_, back) = read_back(&concat(&out));
    assert_eq!(back.len(), 15);
    for (i, (_, b)) in back.iter().enumerate() {
        let expected = i as u64 * 1024 * 1_000_000_000 / 44_100;
        let at = b.metadata().pts.nanos();
        assert!(
            at.abs_diff(expected) <= 1,
            "frame {i} at {at}, not {expected}"
        );
        let length = b.metadata().duration.nanos();
        assert!(
            length.abs_diff(1024 * 1_000_000_000 / 44_100) <= 1,
            "frame {i} lasts {length}"
        );
    }
}
