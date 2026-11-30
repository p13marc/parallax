//! A transport stream whose timeline does not run in a straight line (#343).
//!
//! Two things break one, and `TsDemux` handled neither:
//!
//! - **The 33-bit rollover.** PTS, DTS and the PCR wrap every 26.5 hours and
//!   encoders do not start at zero, so a 24/7 channel can wrap at any moment
//!   of a session. Read raw, the timestamp jumps back 26.5 hours.
//! - **A discontinuity.** An ad break in an HLS playlist, an encoder restart,
//!   two captures concatenated: the timestamps restart somewhere unrelated,
//!   the continuity counters reset, the PMT may name different PIDs.
//!
//! Either way the jump ran straight into the segment the demuxer anchored at
//! its first PTS. Forward, every paced sink waits out the gap — the picture
//! freezes for as long as the jump. Backward, everything is below the segment
//! start and is dropped.
//!
//! What is asserted here is what a sink would see: **running time**, the
//! thing presentation is paced by. Timestamps may jump freely; running time
//! has to carry on.
#![cfg(feature = "mpeg-ts")]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::clock::ClockTime;
use parallax::codec::adts::AdtsConfig;
use parallax::element::{ConsumeContext, Sink};
use parallax::elements::app::AppSrc;
use parallax::elements::mux::{TsMux, TsMuxConfig, TsMuxStreamType, TsMuxTrack};
use parallax::elements::{TsDemux, TsDemuxElement};
use parallax::error::Result;
use parallax::event::{Event, SegmentEvent, SegmentFormat};
use parallax::memory::SharedArena;
use parallax::metadata::Metadata;
use parallax::pipeline::{Executor, Pipeline};

const LIMIT: Duration = Duration::from_secs(10);
const FPS: u64 = 25;
const FRAME_NS: u64 = 1_000_000_000 / FPS;
/// One 90 kHz tick, the resolution a timestamp survives a TS at.
const TICK_NS: u64 = 1_000_000_000 / 90_000 + 1;

/// 2³³ ticks of the 90 kHz clock, in nanoseconds: where the timestamps wrap.
const WRAP_NS: u64 = (1u64 << 33) * 100_000 / 9;

/// The PIDs of one programme.
#[derive(Clone, Copy)]
struct Pids {
    video: u16,
    audio: u16,
}

const MAIN: Pids = Pids {
    video: 0x100,
    audio: 0x101,
};
/// What an ad insert from another encoder looks like: other PIDs.
const OTHER: Pids = Pids {
    video: 0x200,
    audio: 0x201,
};

/// Mux `seconds` of 25 fps video and 48 kHz AAC starting at `base`, as its
/// own stream: its own tables at the head, its own continuity counters.
fn clip(pids: Pids, base: ClockTime, seconds: u64) -> Vec<u8> {
    let mut mux = TsMux::new(
        TsMuxConfig::new()
            .add_track(TsMuxTrack::new(pids.video, TsMuxStreamType::H264).video())
            .add_track(TsMuxTrack::new(pids.audio, TsMuxStreamType::AacAdts).audio()),
    );
    let adts = AdtsConfig {
        object_type: 2,
        frequency_index: 3,
        channel_configuration: 1,
    };
    let audio_ns = 1024 * 1_000_000_000 / 48_000u64;

    let mut ts = Vec::new();
    let mut audio_t = 0u64;
    for frame in 0..seconds * FPS {
        let t = frame * FRAME_NS;
        // Audio up to this video frame first, so the two interleave the way
        // a real mux does.
        while audio_t <= t {
            let mut au = adts.header(64).unwrap().to_vec();
            au.resize(au.len() + 64, 0xA0);
            let pts = ClockTime::from_nanos(base.nanos() + audio_t);
            ts.extend(mux.write_pes(pids.audio, &au, Some(pts), None).unwrap());
            audio_t += audio_ns;
        }
        let keyframe = frame % FPS == 0;
        let mut au = if keyframe {
            vec![0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1f, 0, 0, 0, 1, 0x65]
        } else {
            vec![0, 0, 0, 1, 0x41]
        };
        au.resize(600, (frame % 251) as u8);
        let pts = ClockTime::from_nanos(base.nanos() + t);
        let options = parallax::elements::mux::PesOptions {
            random_access: keyframe,
        };
        ts.extend(
            mux.write_pes_with(pids.video, &au, Some(pts), None, options)
                .unwrap(),
        );
    }
    ts
}

/// What one sink was handed, in the order it was handed it.
#[derive(Debug, Clone)]
enum Seen {
    Segment(SegmentEvent),
    Buffer {
        pid: u32,
        pts: ClockTime,
        discont: bool,
    },
}

/// A sink that records its segments and buffers in arrival order — the order
/// that decides which segment a buffer is placed by.
struct Recorder(Arc<Mutex<Vec<Seen>>>);

impl Sink for Recorder {
    fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
        let meta = ctx.metadata();
        self.0.lock().unwrap().push(Seen::Buffer {
            pid: meta.stream_id,
            pts: meta.pts,
            discont: meta.is_discont(),
        });
        Ok(())
    }

    fn handle_downstream_event(&mut self, event: Event) -> Option<Event> {
        if let Event::Segment(seg) = &event
            && seg.format == SegmentFormat::Time
        {
            self.0.lock().unwrap().push(Seen::Segment(seg.clone()));
        }
        Some(event)
    }
}

/// One buffer as a sink would place it.
#[derive(Debug, Clone, Copy)]
struct Placed {
    pid: u32,
    pts: u64,
    /// Running time under the segment in force when it left.
    running: u64,
    /// How many Time segments had gone out before it.
    segment: usize,
    discont: bool,
}

/// Feed `parts` through `AppSrc → TsDemuxElement → two sinks`, one buffer per
/// chunk; the first buffer of a part whose flag is set carries `DISCONT`.
/// Returns every buffer with the running time its segment gives it, and the
/// segments the video pad saw.
async fn play(demux: TsDemuxElement, parts: &[(&[u8], bool)]) -> (Vec<Placed>, Vec<SegmentEvent>) {
    let video_log: Arc<Mutex<Vec<Seen>>> = Arc::default();
    let audio_log: Arc<Mutex<Vec<Seen>>> = Arc::default();

    let mut pipeline = Pipeline::new();
    let appsrc = AppSrc::with_max_buffers(8);
    let feed = appsrc.handle();
    let src = pipeline.add_source("src", appsrc);
    let demux = pipeline.add_demuxer("tsdemux", demux);
    let video = pipeline.add_sink("video", Recorder(video_log.clone()));
    let audio = pipeline.add_sink("audio", Recorder(audio_log.clone()));
    pipeline.link(src, demux).unwrap();
    pipeline.link_pads(demux, "video", video, "sink").unwrap();
    pipeline.link_pads(demux, "audio", audio, "sink").unwrap();

    let handle = Executor::new().start(&mut pipeline).unwrap();

    let arena = SharedArena::new(4096, 32).unwrap();
    for (bytes, discont) in parts {
        // Not a multiple of the packet size: the demuxer must cope.
        for (i, chunk) in bytes.chunks(3000).enumerate() {
            let mut slot = loop {
                arena.reclaim();
                match arena.acquire() {
                    Some(slot) => break slot,
                    None => tokio::time::sleep(Duration::from_millis(1)).await,
                }
            };
            slot.data_mut()[..chunk.len()].copy_from_slice(chunk);
            let mut metadata = Metadata::new();
            if *discont && i == 0 {
                metadata = metadata.discont();
            }
            let buffer = Buffer::new(MemoryHandle::with_len(slot, chunk.len()), metadata);
            feed.push_buffer(buffer).await.unwrap();
        }
    }
    feed.end_stream();
    tokio::time::timeout(LIMIT, handle.wait())
        .await
        .expect("the pipeline must reach EOS")
        .expect("and reach it cleanly");

    let (video, video_segments) = place(&video_log.lock().unwrap());
    let (audio, audio_segments) = place(&audio_log.lock().unwrap());
    // One node, one segment: both pads are told the same thing.
    let shape = |segs: &[SegmentEvent]| segs.iter().map(|s| (s.start, s.base)).collect::<Vec<_>>();
    assert_eq!(
        shape(&video_segments),
        shape(&audio_segments),
        "the two pads re-anchor at the same instant"
    );
    (video.into_iter().chain(audio).collect(), video_segments)
}

/// Give each buffer the running time of the segment in force when it arrived.
fn place(log: &[Seen]) -> (Vec<Placed>, Vec<SegmentEvent>) {
    let mut placed = Vec::new();
    let mut segments: Vec<SegmentEvent> = Vec::new();
    for seen in log {
        match seen {
            Seen::Segment(seg) => segments.push(seg.clone()),
            Seen::Buffer { pid, pts, discont } => {
                let seg = segments.last().expect("a segment before the first buffer");
                placed.push(Placed {
                    pid: *pid,
                    pts: pts.nanos(),
                    running: seg.to_running_time(*pts).nanos(),
                    segment: segments.len(),
                    discont: *discont,
                });
            }
        }
    }
    (placed, segments)
}

fn of(placed: &[Placed], pid: u16) -> Vec<Placed> {
    placed
        .iter()
        .copied()
        .filter(|p| p.pid == u32::from(pid))
        .collect()
}

/// Running time never steps back and never opens a hole, for one stream.
/// Returns the largest step between consecutive buffers.
fn assert_continuous(stream: &[Placed], period_ns: u64, what: &str) -> u64 {
    assert!(!stream.is_empty(), "{what}: no buffers at all");
    let mut largest = 0;
    for pair in stream.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        assert!(
            b.running >= a.running,
            "{what}: running time went back, {} → {} (pts {} → {})",
            a.running,
            b.running,
            a.pts,
            b.pts
        );
        largest = largest.max(b.running - a.running);
    }
    // A frame period, plus the A/V interleave at the splice: the new segment
    // starts at the earliest timestamp of *either* stream and its base is the
    // furthest either had got.
    assert!(
        largest <= period_ns + 80_000_000,
        "{what}: a {largest} ns hole in running time — the picture would freeze for it"
    );
    largest
}

/// The splice every HLS ad break is: a second stream with an unrelated clock,
/// announced by `DISCONT` on its first buffer. Forward by hours, then back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_announced_discontinuity_keeps_running_time_going() {
    let a = clip(MAIN, ClockTime::from_secs(10), 2);
    let b = clip(MAIN, ClockTime::from_secs(7_200), 2); // two hours ahead
    let c = clip(MAIN, ClockTime::from_secs(3), 2); // and back behind the start

    let (placed, segments) = play(
        TsDemuxElement::new(),
        &[(&a, false), (&b, true), (&c, true)],
    )
    .await;

    assert_eq!(segments.len(), 3, "one segment per timeline: {segments:#?}");
    assert_eq!(segments[0].start, 10_000_000_000);
    assert_eq!(segments[0].base, 0);
    assert_eq!(segments[1].start, 7_200_000_000_000);
    assert_eq!(segments[2].start, 3_000_000_000);
    assert!(
        segments[1].base > 1_900_000_000 && segments[2].base > segments[1].base,
        "each new segment's base is the running time already played: {segments:#?}"
    );

    let video = of(&placed, MAIN.video);
    let audio = of(&placed, MAIN.audio);
    assert_eq!(video.len() as u64, 3 * 2 * FPS, "no frame lost at a splice");
    assert_continuous(&video, FRAME_NS, "video");
    assert_continuous(&audio, 1024 * 1_000_000_000 / 48_000, "audio");

    // Six seconds went in; six seconds of running time came out.
    let total = video.last().unwrap().running - video[0].running;
    assert!(
        total.abs_diff(6_000_000_000 - FRAME_NS) < 200_000_000,
        "{total} ns of running time for 6 s of video"
    );

    // Both pads cross together: nothing of the new timeline leaves under the
    // old segment, on either pad, and the first buffer each pad emits on a
    // new timeline says so.
    for stream in [&video, &audio] {
        for p in stream.iter() {
            let timeline = match p.pts {
                t if t >= 7_000_000_000_000 => 2,
                t if t >= 10_000_000_000 => 1,
                _ => 3,
            };
            assert_eq!(
                p.segment, timeline,
                "pts {} left under segment {}",
                p.pts, p.segment
            );
        }
        let flagged: Vec<_> = stream
            .iter()
            .filter(|p| p.discont)
            .map(|p| p.segment)
            .collect();
        assert_eq!(
            flagged,
            [2, 3],
            "DISCONT on the first buffer of each new timeline"
        );
    }
}

/// The new stream names different PIDs — an ad from another encoder — and
/// its tables carry the same version number as the old ones, which a parser
/// that kept running would take for a repeat and ignore.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_discontinuity_may_change_the_pids() {
    let a = clip(MAIN, ClockTime::from_secs(10), 2);
    let b = clip(OTHER, ClockTime::from_secs(500), 2);
    let c = clip(MAIN, ClockTime::from_secs(12), 2); // back to the programme

    let (placed, segments) = play(
        TsDemuxElement::new(),
        &[(&a, false), (&b, true), (&c, true)],
    )
    .await;
    assert_eq!(segments.len(), 3);

    let ad_video = of(&placed, OTHER.video);
    let ad_audio = of(&placed, OTHER.audio);
    assert_eq!(ad_video.len() as u64, 2 * FPS, "the ad's video is demuxed");
    assert!(!ad_audio.is_empty(), "and its audio");
    assert_eq!(of(&placed, MAIN.video).len() as u64, 2 * 2 * FPS);

    // The video pad as a sink sees it — whatever PID is feeding it.
    let video: Vec<_> = placed
        .iter()
        .copied()
        .filter(|p| p.pid == u32::from(MAIN.video) || p.pid == u32::from(OTHER.video))
        .collect();
    assert_continuous(&video, FRAME_NS, "video across a PID change");
}

/// Nobody announced it: two captures concatenated, an encoder that restarted.
/// The program clock jumps, and that is all there is to go on.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unannounced_jump_of_the_clock_is_a_discontinuity_too() {
    let a = clip(MAIN, ClockTime::from_secs(10), 2);
    let b = clip(MAIN, ClockTime::from_secs(7_200), 2);
    let joined = [a, b].concat();

    let (placed, segments) = play(TsDemuxElement::new(), &[(&joined, false)]).await;
    assert_eq!(
        segments.len(),
        2,
        "the jump starts a segment: {segments:#?}"
    );
    let video = of(&placed, MAIN.video);
    assert_continuous(&video, FRAME_NS, "video");
    assert_continuous(
        &of(&placed, MAIN.audio),
        1024 * 1_000_000_000 / 48_000,
        "audio",
    );
    // The one access unit a jump can cost is whatever was mid-assembly on a
    // PID other than the clock's when it jumped. Nothing more.
    assert!(
        video.len() as u64 >= 2 * 2 * FPS - 1,
        "{} video frames",
        video.len()
    );

    // Off: the stream is taken at its word, and the hole is in running time —
    // which is what every stream got before.
    let demux = TsDemuxElement::with_demux(TsDemux::new().with_jump_threshold(None));
    let (placed, segments) = play(demux, &[(&joined, false)]).await;
    assert_eq!(segments.len(), 1);
    let video = of(&placed, MAIN.video);
    let hole = video
        .windows(2)
        .map(|p| p[1].running - p[0].running)
        .max()
        .unwrap();
    assert!(
        hole > 7_000_000_000_000,
        "the two-hour hole is still there: {hole} ns"
    );
}

/// A stream that opens on a `DISCONT` buffer — the first after a seek, from a
/// source that flags it — has no old timeline to finish. It anchors once, the
/// ordinary way.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_discont_on_the_first_buffer_is_not_a_second_segment() {
    let a = clip(MAIN, ClockTime::from_secs(10), 2);
    let (placed, segments) = play(TsDemuxElement::new(), &[(&a, true)]).await;
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].base, 0);
    assert_eq!(of(&placed, MAIN.video).len() as u64, 2 * FPS);
}

/// PTS from two seconds before the 33-bit rollover to two seconds after: the
/// timestamps that come out keep counting up.
#[test]
fn timestamps_are_unwrapped_across_the_33_bit_rollover() {
    let start = WRAP_NS - 2_000_000_000;
    let mut mux = TsMux::new(
        TsMuxConfig::new().add_track(TsMuxTrack::new(MAIN.video, TsMuxStreamType::H264).video()),
    );
    let mut ts = Vec::new();
    let mut sent = Vec::new();
    for frame in 0..4 * FPS {
        // Two frames of reordering: the PTS leads the DTS, so near the wrap
        // one is past it while the other is not.
        let dts = start + frame * FRAME_NS;
        let pts = dts + 2 * FRAME_NS;
        sent.push((pts, dts));
        ts.extend(
            mux.write_pes(
                MAIN.video,
                &[0, 0, 0, 1, 0x41, frame as u8],
                Some(ClockTime::from_nanos(pts)),
                Some(ClockTime::from_nanos(dts)),
            )
            .unwrap(),
        );
    }

    let mut demux = TsDemux::new();
    let mut frames = demux.push(&ts).unwrap();
    frames.extend(demux.flush());
    assert_eq!(frames.len(), sent.len());

    for (frame, (pts, dts)) in frames.iter().zip(&sent) {
        let got_pts = frame.pts.unwrap().nanos();
        let got_dts = frame.dts.unwrap().nanos();
        // The first timestamp is taken as it is; the rest follow it, so the
        // values are the true ones — past 2³³ ticks, where the field is not.
        assert!(
            got_pts.abs_diff(*pts) <= TICK_NS,
            "pts {got_pts}, sent {pts}"
        );
        assert!(
            got_dts.abs_diff(*dts) <= TICK_NS,
            "dts {got_dts}, sent {dts}"
        );
        assert!(got_pts > got_dts, "a PES's PTS and DTS share one epoch");
    }
    let dts: Vec<_> = frames.iter().map(|f| f.dts.unwrap().nanos()).collect();
    assert!(dts.is_sorted(), "monotonic through the wrap");
    assert!(*dts.last().unwrap() > WRAP_NS, "and past it");
    assert_eq!(
        demux.discontinuities(),
        0,
        "a rollover is not a discontinuity"
    );
}

/// The byte index places a time on the stream's own clock. It used to count
/// from the first PCR it saw while seek targets are absolute timestamps, so
/// any stream that did not start at zero — every real one — mis-seeked.
#[test]
fn the_byte_index_speaks_the_streams_own_time() {
    let origin = 10 * 3600; // ten hours into its clock
    let ts = clip(MAIN, ClockTime::from_secs(origin), 20);

    let mut demux = TsDemux::new();
    for chunk in ts.chunks(188 * 50) {
        let _ = demux.push(chunk).unwrap();
    }
    assert!(demux.index().len() > 50, "{} anchors", demux.index().len());

    let total = ts.len() as u64;
    for seconds in [0u64, 5, 10, 15] {
        let target = ClockTime::from_secs(origin + seconds);
        let offset = demux.estimate_byte_offset(target).unwrap();
        let expect = total * seconds / 20;
        assert!(
            offset.abs_diff(expect) < total / 20,
            "{seconds} s into a 20 s stream estimated at byte {offset} of {total}"
        );
    }
    // And through the rollover: the anchors keep climbing, so a target past
    // it is placed past one before it.
    let ts = clip(MAIN, ClockTime::from_nanos(WRAP_NS - 5_000_000_000), 10);
    let mut demux = TsDemux::new();
    let _ = demux.push(&ts).unwrap();
    let before = demux
        .estimate_byte_offset(ClockTime::from_nanos(WRAP_NS - 3_000_000_000))
        .unwrap();
    let after = demux
        .estimate_byte_offset(ClockTime::from_nanos(WRAP_NS + 3_000_000_000))
        .unwrap();
    assert!(after > before + ts.len() as u64 / 3, "{before} → {after}");
}
