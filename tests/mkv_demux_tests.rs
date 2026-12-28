//! Integration tests for the Matroska/WebM demuxer (#121).
//!
//! Fixtures are tiny ffmpeg-generated files checked into `tests/fixtures/`:
//! - `tiny_h264_aac.mkv` — 2 s, 20 frames @ 10 fps, keyframe every 5, AAC audio
//! - `tiny_h264_aac_ccw90.mkv` — the first, remuxed with `-display_rotation 90`
//! - `tiny_vp9_opus.webm` — 1 s VP9 + Opus
//! - `tiny_vp8_vorbis.webm` — 1 s VP8 + Vorbis

#![cfg(feature = "mkv-demux")]

use parallax::elements::demux::{MkvCodec, MkvDemux, MkvTrackType};
use parallax::elements::{AppSink, Pulled};
use parallax::pipeline::{Executor, Pipeline};
use std::io::Cursor;

const H264_AAC_MKV: &[u8] = include_bytes!("fixtures/tiny_h264_aac.mkv");
const VP9_OPUS_WEBM: &[u8] = include_bytes!("fixtures/tiny_vp9_opus.webm");
const VP8_VORBIS_WEBM: &[u8] = include_bytes!("fixtures/tiny_vp8_vorbis.webm");

fn open(data: &[u8]) -> MkvDemux<Cursor<Vec<u8>>> {
    MkvDemux::new(Cursor::new(data.to_vec())).expect("fixture parses")
}

#[test]
fn mkv_probe_h264_aac_track_table() {
    let demux = open(H264_AAC_MKV);

    let video = demux.video_track().expect("video track");
    assert_eq!(video.codec, MkvCodec::H264);
    assert_eq!(video.track_type, MkvTrackType::Video);
    let vinfo = video.video_info.as_ref().expect("video info");
    assert_eq!((vinfo.width, vinfo.height), (64, 64));

    let audio = demux.audio_track().expect("audio track");
    assert_eq!(audio.codec, MkvCodec::Aac);
    let ainfo = audio.audio_info.as_ref().expect("audio info");
    assert_eq!(ainfo.sample_rate, 44100);
    assert!(
        ainfo.codec_private.is_some(),
        "AAC CodecPrivate (AudioSpecificConfig) exposed"
    );

    let duration = demux.duration_ns().expect("segment declares duration");
    assert!(
        (1_800_000_000..=2_300_000_000).contains(&duration),
        "~2 s duration, got {duration}"
    );
}

#[test]
fn webm_probe_vp9_opus_and_vp8_vorbis() {
    let demux = open(VP9_OPUS_WEBM);
    assert_eq!(demux.video_track().unwrap().codec, MkvCodec::Vp9);
    let audio = demux.audio_track().unwrap();
    assert_eq!(audio.codec, MkvCodec::Opus);
    let ainfo = audio.audio_info.as_ref().unwrap();
    assert_eq!(ainfo.sample_rate, 48000);
    assert!(ainfo.codec_private.is_some(), "OpusHead exposed");

    let demux = open(VP8_VORBIS_WEBM);
    assert_eq!(demux.video_track().unwrap().codec, MkvCodec::Vp8);
    let audio = demux.audio_track().unwrap();
    assert_eq!(audio.codec, MkvCodec::Vorbis);
    assert!(
        audio.audio_info.as_ref().unwrap().codec_private.is_some(),
        "Xiph-laced Vorbis headers exposed"
    );
}

/// A/V frames route to their own pads; H.264 comes out as Annex-B with
/// in-band parameter sets on keyframes; PTS is monotonic per branch.
#[tokio::test(flavor = "multi_thread")]
async fn mkv_routes_av_branches() {
    let demux = open(H264_AAC_MKV);

    let mut pipeline = Pipeline::new();
    let video_sink = AppSink::with_max_buffers(64);
    let video_handle = video_sink.handle();
    let audio_sink = AppSink::with_max_buffers(128);
    let audio_handle = audio_sink.handle();

    let node = pipeline.add_demuxer("mkvdemux", demux);
    let vs = pipeline.add_async_sink("video_sink", video_sink);
    let as_ = pipeline.add_async_sink("audio_sink", audio_sink);
    pipeline.link_pads(node, "video", vs, "sink").unwrap();
    pipeline.link_pads(node, "audio", as_, "sink").unwrap();

    let executor = Executor::new();
    let handle = executor.start(&mut pipeline).unwrap();

    // Drain both branches concurrently and extract per-buffer facts instead
    // of holding the buffers: a held Buffer pins its arena slot, and the
    // demuxer arena is sized for in-flight frames, not the whole file.
    let (video, audio_pts) = tokio::join!(
        async {
            // (first 5 payload bytes, pts_ms, sync flag)
            let mut v: Vec<([u8; 5], u64, bool)> = Vec::new();
            while let Pulled::Buffer(b) = video_handle.pull_buffer().await {
                let mut head = [0u8; 5];
                head.copy_from_slice(&b.as_bytes()[..5]);
                v.push((
                    head,
                    b.metadata().pts.nanos() / 1_000_000,
                    b.metadata()
                        .flags
                        .contains(parallax::metadata::BufferFlags::SYNC_POINT),
                ));
            }
            v
        },
        async {
            let mut a: Vec<u64> = Vec::new();
            while let Pulled::Buffer(b) = audio_handle.pull_buffer().await {
                a.push(b.metadata().pts.nanos());
            }
            a
        }
    );
    handle.wait().await.unwrap();

    assert_eq!(video.len(), 20, "all video frames on video branch");
    assert!(
        !audio_pts.is_empty(),
        "audio frames arrived on the audio branch"
    );

    for (head, _, _) in &video {
        assert_eq!(&head[..4], &[0, 0, 0, 1], "video is Annex-B");
    }
    // Keyframes (every 5th frame at 10 fps → 0/500/1000/1500 ms) carry the
    // sync flag and lead with an SPS NAL (type 7).
    let keyframes: Vec<u64> = video
        .iter()
        .filter(|(_, _, sync)| *sync)
        .map(|(_, pts, _)| *pts)
        .collect();
    assert_eq!(keyframes, vec![0, 500, 1000, 1500], "keyframe cadence");
    assert_eq!(video[0].0[4] & 0x1f, 7, "keyframe leads with in-band SPS");

    for pair in video.windows(2) {
        assert!(pair[0].1 < pair[1].1, "video PTS monotonic");
    }
    for pair in audio_pts.windows(2) {
        assert!(pair[0] <= pair[1], "audio PTS monotonic");
    }
}

/// Runtime seek: PipelineHandle::seek_time reaches the demuxer, video
/// restarts at a keyframe at/after the target, and playback runs to EOS.
#[tokio::test(flavor = "multi_thread")]
async fn mkv_seeks_at_runtime() {
    use parallax::clock::ClockTime;
    use parallax::pipeline::bus::MessageKind;

    let demux = open(H264_AAC_MKV).video_only();

    let mut pipeline = Pipeline::new();
    let video_sink = AppSink::with_max_buffers(2);
    let video_handle = video_sink.handle();
    let node = pipeline.add_demuxer("mkvdemux", demux);
    let vs = pipeline.add_async_sink("video_sink", video_sink);
    // Capacity 2: with the default 16 the whole 20-frame fixture fits in
    // flight and a fast demuxer can hit EOS before the seek arrives (the
    // race that made this test flake under load). Back-pressure guarantees
    // the producer is parked when the seek lands.
    pipeline
        .link_pads_full(
            node,
            "video",
            vs,
            "sink",
            parallax::pipeline::LinkPolicy::Block,
            Some(2),
        )
        .unwrap();

    let executor = Executor::new();
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();

    for _ in 0..2 {
        assert!(matches!(
            video_handle.pull_buffer().await,
            Pulled::Buffer(_)
        ));
    }
    assert!(handle.seek_time(ClockTime::from_millis(1200)).await);

    // Pre-seek in-flight frames may still surface; after the flush, video
    // resumes at the first keyframe at/after the seek point (1500 ms).
    let mut pts = Vec::new();
    let mut sync = Vec::new();
    while let Pulled::Buffer(b) = video_handle.pull_buffer().await {
        pts.push(b.metadata().pts.nanos() / 1_000_000);
        sync.push(
            b.metadata()
                .flags
                .contains(parallax::metadata::BufferFlags::SYNC_POINT),
        );
    }
    handle.wait().await.unwrap();

    let landing = pts
        .iter()
        .rposition(|p| *p == 1500)
        .expect("landing keyframe was presented");
    assert!(sync[landing], "landing frame is a keyframe");
    assert_eq!(
        &pts[landing..],
        &[1500, 1600, 1700, 1800, 1900],
        "playback continued from the landing keyframe to EOS: {pts:?}"
    );

    let mut seek_done = false;
    while let Some(msg) = bus.poll() {
        if matches!(msg.kind, MessageKind::SeekDone { .. }) {
            seek_done = true;
        }
    }
    assert!(seek_done, "SeekDone posted");
}

/// Runtime SNAP_BEFORE: the seek lands on the prior cue keyframe (1000 ms)
/// and, because the backward snap reports its landing, SeekDone carries the
/// honest position instead of the requested one (#166).
#[tokio::test(flavor = "multi_thread")]
async fn mkv_snap_before_seeks_at_runtime() {
    use parallax::clock::ClockTime;
    use parallax::event::{SeekEvent, SeekFlags};
    use parallax::pipeline::bus::MessageKind;

    let demux = open(H264_AAC_MKV).video_only();

    let mut pipeline = Pipeline::new();
    let video_sink = AppSink::with_max_buffers(2);
    let video_handle = video_sink.handle();
    let node = pipeline.add_demuxer("mkvdemux", demux);
    let vs = pipeline.add_async_sink("video_sink", video_sink);
    // Capacity 2: with the default 16 the whole 20-frame fixture fits in
    // flight and a fast demuxer can hit EOS before the seek arrives (the
    // race that made this test flake under load). Back-pressure guarantees
    // the producer is parked when the seek lands.
    pipeline
        .link_pads_full(
            node,
            "video",
            vs,
            "sink",
            parallax::pipeline::LinkPolicy::Block,
            Some(2),
        )
        .unwrap();

    let executor = Executor::new();
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();

    for _ in 0..2 {
        assert!(matches!(
            video_handle.pull_buffer().await,
            Pulled::Buffer(_)
        ));
    }
    let seek = SeekEvent::new_time(ClockTime::from_millis(1200))
        .with_flags(SeekFlags::FLUSH | SeekFlags::KEY_UNIT | SeekFlags::SNAP_BEFORE);
    assert!(handle.seek(seek).await);

    let mut pts = Vec::new();
    while let Pulled::Buffer(b) = video_handle.pull_buffer().await {
        pts.push(b.metadata().pts.nanos() / 1_000_000);
    }
    handle.wait().await.unwrap();

    let landing = pts
        .iter()
        .rposition(|p| *p == 1000)
        .expect("landing keyframe was presented");
    assert_eq!(
        &pts[landing..],
        &[1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900],
        "playback continued from the prior cue keyframe to EOS: {pts:?}"
    );

    let mut seek_done_pos = None;
    while let Some(msg) = bus.poll() {
        if let MessageKind::SeekDone { position, .. } = msg.kind {
            seek_done_pos = Some(position);
        }
    }
    assert_eq!(
        seek_done_pos,
        Some(Some(1_000_000_000)),
        "SeekDone reports the cue landing, not the request"
    );
}

/// with_loop: the stream rewinds at EOS instead of ending, until stopped.
#[tokio::test(flavor = "multi_thread")]
async fn mkv_video_only_loops_at_eos() {
    let demux = open(VP9_OPUS_WEBM).video_only().with_loop(true);

    let mut pipeline = Pipeline::new();
    let sink = AppSink::with_max_buffers(4);
    let sink_handle = sink.handle();
    let node = pipeline.add_demuxer("mkvdemux", demux);
    let vs = pipeline.add_async_sink("video_sink", sink);
    pipeline.link_pads(node, "video", vs, "sink").unwrap();

    let executor = Executor::new();
    let handle = executor.start(&mut pipeline).unwrap();

    // More buffers than the 10-frame file holds: only looping supplies them.
    let mut pts = Vec::new();
    for _ in 0..25 {
        match sink_handle.pull_buffer().await {
            Pulled::Buffer(b) => pts.push(b.metadata().pts.nanos() / 1_000_000),
            other => panic!("stream ended early: {other:?}"),
        }
    }
    assert!(
        pts.windows(2).any(|w| w[1] < w[0]),
        "PTS wrapped across pulls of a 10-frame file: {pts:?}"
    );

    handle.stop();
    while let Pulled::Buffer(_) = sink_handle.pull_buffer().await {}
    handle.wait().await.unwrap();
}

/// The loop is a live switch: `LoopControl`, cloned before the run, turns it
/// on mid-file (the stream carries on past the end) and off mid-lap (that lap
/// finishes, then the stream ends). Driven through the `Demuxer` trait
/// directly, so lap boundaries are exact rather than timing-dependent.
#[test]
fn mkv_loop_switches_at_runtime() {
    use parallax::control::Controllable;
    use parallax::element::{Demuxer, DemuxerProduce};

    /// Up to `limit` buffers' PTS in ms, and whether the stream ended.
    fn pull(demux: &mut impl Demuxer, limit: usize) -> (Vec<u64>, bool) {
        let mut pts = Vec::new();
        for _ in 0..10_000 {
            if pts.len() >= limit {
                return (pts, false);
            }
            match demux.produce().expect("produce") {
                DemuxerProduce::Routed(routed) => {
                    for (_, buffer) in routed {
                        pts.push(buffer.metadata().pts.nanos() / 1_000_000);
                    }
                }
                DemuxerProduce::Eos => return (pts, true),
                DemuxerProduce::WouldBlock => panic!("MkvDemux never blocks"),
            }
        }
        panic!("produce() made no progress");
    }

    let mut demux = open(VP9_OPUS_WEBM).video_only();
    let control = demux.control();
    assert!(!control.is_enabled(), "off unless asked for");

    let (_, ended) = pull(&mut demux, 3);
    assert!(!ended);

    // On before the end: the 10-frame file keeps producing.
    control.set_enabled(true);
    let (looped, ended) = pull(&mut demux, 25);
    assert!(!ended, "a switched-on loop does not end: {looped:?}");
    assert!(
        looped.windows(2).any(|w| w[1] < w[0]),
        "PTS wrapped: {looped:?}"
    );

    // Off mid-lap: the current lap plays out, then the stream ends.
    control.set_enabled(false);
    let (tail, ended) = pull(&mut demux, 100);
    assert!(ended, "a switched-off loop ends: {tail:?}");
    assert!(tail.len() <= 10, "at most the rest of one lap: {tail:?}");
    assert!(
        !tail.windows(2).any(|w| w[1] < w[0]),
        "no further rewind once switched off: {tail:?}"
    );
}

// ============================================================================
// Cue-indexed seek (#158) — driving the Demuxer trait directly, so the
// assertions are deterministic (no pipeline, no wall clock).
// ============================================================================

mod cue_seek {
    use super::*;
    use parallax::buffer::Buffer;
    use parallax::clock::ClockTime;
    use parallax::element::{Demuxer, DemuxerProduce};
    use parallax::event::{Event, EventResult, SeekEvent, SeekFlags};
    use parallax::metadata::BufferFlags;
    use std::io::{Read, Seek, SeekFrom};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Counts every byte read, to prove a seek is indexed, not a rescan.
    struct CountingReader {
        inner: Cursor<Vec<u8>>,
        read: Arc<AtomicU64>,
    }

    impl Read for CountingReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.inner.read(buf)?;
            self.read.fetch_add(n as u64, Ordering::Relaxed);
            Ok(n)
        }
    }

    impl Seek for CountingReader {
        fn seek(&mut self, from: SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(from)
        }
    }

    fn counting(data: &[u8]) -> (MkvDemux<CountingReader>, Arc<AtomicU64>) {
        let read = Arc::new(AtomicU64::new(0));
        let reader = CountingReader {
            inner: Cursor::new(data.to_vec()),
            read: read.clone(),
        };
        (MkvDemux::new(reader).expect("fixture parses"), read)
    }

    /// `(pad, pts_ms, sync)` facts; the buffer itself is dropped so the
    /// demuxer's own arena never runs out of slots.
    fn facts(buffer: &Buffer) -> (u64, bool) {
        (
            buffer.metadata().pts.nanos() / 1_000_000,
            buffer.metadata().flags.contains(BufferFlags::SYNC_POINT),
        )
    }

    /// Produce until the next routed buffer; count empty yields on the way.
    fn next_buffer<R: Read + Seek + Send>(
        demux: &mut MkvDemux<R>,
        yields: &mut usize,
    ) -> Option<(u32, u64, bool)> {
        for _ in 0..10_000 {
            match demux.produce().expect("produce") {
                DemuxerProduce::Routed(routed) if routed.is_empty() => *yields += 1,
                DemuxerProduce::Routed(routed) => {
                    let (pad, buffer) = routed.into_iter().next().unwrap();
                    let (pts, sync) = facts(&buffer);
                    return Some((pad.0, pts, sync));
                }
                DemuxerProduce::Eos => return None,
                DemuxerProduce::WouldBlock => panic!("MkvDemux never blocks"),
            }
        }
        panic!("produce() made no progress");
    }

    fn seek_with(
        demux: &mut MkvDemux<impl Read + Seek + Send>,
        millis: u64,
        flags: SeekFlags,
    ) -> EventResult {
        let event =
            Event::Seek(SeekEvent::new_time(ClockTime::from_millis(millis)).with_flags(flags));
        demux.handle_upstream_event(&event)
    }

    fn seek_to(demux: &mut MkvDemux<impl Read + Seek + Send>, millis: u64) {
        let result = seek_with(demux, millis, SeekFlags::FLUSH | SeekFlags::KEY_UNIT);
        assert!(result.is_handled(), "seek handled");
    }

    /// (A) BlockGroup fixture: a cue-indexed seek lands on the keyframe at
    /// or after the target and reads only the target cluster — not the file.
    #[test]
    fn mkv_cue_seek_lands_without_rescan() {
        let (mut demux, read) = counting(H264_AAC_MKV);
        let mut yields = 0;

        // Play a couple of frames from the head first.
        for _ in 0..2 {
            next_buffer(&mut demux, &mut yields).expect("head frames");
        }

        let before = read.load(Ordering::Relaxed);
        seek_to(&mut demux, 1200);

        // First post-seek VIDEO buffer: the 1500 ms keyframe, sync-flagged;
        // nothing on any pad below the 1200 ms target.
        loop {
            let (pad, pts, sync) = next_buffer(&mut demux, &mut yields).expect("post-seek data");
            assert!(pts >= 1200, "pre-target frame leaked: pad {pad} pts {pts}");
            if pad == 0 {
                assert_eq!(pts, 1500, "landing keyframe");
                assert!(sync, "landing frame is a keyframe");
                break;
            }
        }

        // Cluster 2 spans ~7.6 KB; the old rewind fallback re-read the whole
        // file (≥ 15 KB) frame by frame.
        let delta = read.load(Ordering::Relaxed) - before;
        assert!(delta < 9_000, "seek re-read {delta} bytes — a rescan");
    }

    /// "At or after" is at, when a keyframe is there: Home went to the second
    /// keyframe of a film.
    #[test]
    fn a_forward_seek_to_a_keyframe_lands_on_it() {
        for at in [0, 1500] {
            let (mut demux, _) = counting(H264_AAC_MKV);
            let mut yields = 0;
            next_buffer(&mut demux, &mut yields).expect("head frame");
            seek_to(&mut demux, at);
            let landing = std::iter::from_fn(|| next_buffer(&mut demux, &mut yields))
                .find(|(pad, ..)| *pad == 0);
            assert_eq!(landing, Some((0, at, true)));
        }
    }

    /// (B) SimpleBlock fixtures: same landing contract on both WebM codecs
    /// (keyframes verified at 0 and 500 ms).
    #[test]
    fn webm_cue_seek_simpleblock() {
        for (name, data) in [("vp9", VP9_OPUS_WEBM), ("vp8", VP8_VORBIS_WEBM)] {
            let (mut demux, _) = counting(data);
            let mut yields = 0;
            next_buffer(&mut demux, &mut yields).expect("head frame");

            seek_to(&mut demux, 300);
            loop {
                let (pad, pts, sync) = next_buffer(&mut demux, &mut yields)
                    .unwrap_or_else(|| panic!("{name}: stream ended before the seek landed"));
                assert!(pts >= 300, "{name}: pre-target frame leaked: {pts}");
                if pad == 0 {
                    assert_eq!(pts, 500, "{name}: landing keyframe");
                    assert!(sync, "{name}: sync-flagged");
                    break;
                }
            }
        }
    }

    /// (C) Per-track skip + resync composition: a seek past the last
    /// keyframe emits NO video at all (never a stale or mid-GOP frame),
    /// while audio at/after the target still flows.
    #[test]
    fn seek_no_pre_target_video_leak() {
        let (mut demux, _) = counting(H264_AAC_MKV);
        let mut yields = 0;
        next_buffer(&mut demux, &mut yields).expect("head frame");

        seek_to(&mut demux, 1600);
        let mut audio = 0u64;
        while let Some((pad, pts, _)) = next_buffer(&mut demux, &mut yields) {
            assert_ne!(
                pad, 0,
                "video emitted after a seek past the last keyframe (pts {pts})"
            );
            assert!(pts >= 1600, "pre-target audio leaked: {pts}");
            audio += 1;
        }
        assert!(audio > 0, "audio at/after the target still flows");
    }

    /// #265: a forward-snapped seek opens both branches on the same instant.
    ///
    /// The default snap is forward, and the skip floor used to be the
    /// *requested* tick for every track while `video_resync` held video back
    /// to the next keyframe. Audio therefore started at the request and video
    /// up to a whole GOP later, with nothing anywhere reconciling them — a
    /// permanent lip-sync error the size of the gap. Cues *are* video
    /// keyframes, so the landing is knowable up front and becomes the floor
    /// for every track.
    #[test]
    fn a_forward_seek_opens_audio_and_video_together() {
        let (mut demux, _) = counting(H264_AAC_MKV);
        let mut yields = 0;
        next_buffer(&mut demux, &mut yields).expect("head frame");

        // 1200 ms sits between the 1000 and 1500 ms cues; forward lands on
        // 1500, and says so rather than leaving it scan-determined.
        assert!(
            matches!(
                seek_with(&mut demux, 1200, SeekFlags::FLUSH | SeekFlags::KEY_UNIT),
                EventResult::Handled {
                    position: Some(1_500_000_000)
                }
            ),
            "the forward landing is the cue"
        );

        let mut first_audio = None;
        let mut first_video = None;
        while first_audio.is_none() || first_video.is_none() {
            let Some((pad, pts, _)) = next_buffer(&mut demux, &mut yields) else {
                break;
            };
            let slot = if pad == 0 {
                &mut first_video
            } else {
                &mut first_audio
            };
            slot.get_or_insert(pts);
        }

        let video = first_video.expect("video resumed");
        let audio = first_audio.expect("audio resumed");
        assert_eq!(video, 1500, "video lands on the cue keyframe");
        assert!(
            audio >= 1500,
            "audio opened {} ms before the video keyframe",
            1500 - audio as i64
        );
        assert!(
            audio - 1500 < 100,
            "audio opened {} ms after the video keyframe",
            audio - 1500
        );
    }

    /// (D) The scan yields within its budget, so a superseding seek gets a
    /// produce() boundary to land on instead of queueing behind the scan.
    #[test]
    fn seek_scan_yields_within_budget() {
        let read = Arc::new(AtomicU64::new(0));
        let reader = CountingReader {
            inner: Cursor::new(H264_AAC_MKV.to_vec()),
            read,
        };
        let mut demux = MkvDemux::new(reader)
            .expect("fixture parses")
            .with_scan_budget(4);
        let mut yields = 0;
        next_buffer(&mut demux, &mut yields).expect("head frame");

        seek_to(&mut demux, 1600);
        // Draining to the first post-seek buffer discards more than 4 frames
        // (skips + resync), so at least one empty yield must interleave.
        while next_buffer(&mut demux, &mut yields).is_some() {}
        assert!(
            yields > 0,
            "a bounded scan must yield between produce() calls"
        );
    }

    /// (E) SNAP_BEFORE lands on the prior cue and — unlike the forward
    /// default — reports the landing up front, so the executor's Segment
    /// and SeekDone carry the honest position (#166). Cues in the fixture
    /// sit at 0/500/1000/1500 ms.
    #[test]
    fn cue_seek_snap_before_lands_on_prior_cue() {
        let (mut demux, _) = counting(H264_AAC_MKV);
        let mut yields = 0;
        next_buffer(&mut demux, &mut yields).expect("head frame");

        let result = seek_with(
            &mut demux,
            1200,
            SeekFlags::FLUSH | SeekFlags::KEY_UNIT | SeekFlags::SNAP_BEFORE,
        );
        assert!(
            matches!(
                result,
                EventResult::Handled {
                    position: Some(1_000_000_000)
                }
            ),
            "backward snap knows its landing up front, got {result:?}"
        );

        // First post-seek video buffer is the 1000 ms cue keyframe; nothing
        // below the cue leaks on any pad.
        loop {
            let (pad, pts, sync) = next_buffer(&mut demux, &mut yields).expect("post-seek data");
            assert!(pts >= 1000, "pre-cue frame leaked: pad {pad} pts {pts}");
            if pad == 0 {
                assert_eq!(pts, 1000, "landing keyframe");
                assert!(sync, "landing frame is a keyframe");
                break;
            }
        }
    }

    /// (F) Both SNAP bits = nearest, resolved at cue granularity: 1200 ms is
    /// closer to the 1000 ms cue, 1300 ms to the 1500 ms one.
    #[test]
    fn cue_seek_snap_nearest() {
        let nearest =
            SeekFlags::FLUSH | SeekFlags::KEY_UNIT | SeekFlags::SNAP_BEFORE | SeekFlags::SNAP_AFTER;

        let (mut demux, _) = counting(H264_AAC_MKV);
        let mut yields = 0;
        next_buffer(&mut demux, &mut yields).expect("head frame");
        assert!(
            matches!(
                seek_with(&mut demux, 1200, nearest),
                EventResult::Handled {
                    position: Some(1_000_000_000)
                }
            ),
            "1200 ms resolves backward (200 ms) over forward (300 ms)"
        );

        let (mut demux, _) = counting(H264_AAC_MKV);
        let mut yields = 0;
        next_buffer(&mut demux, &mut yields).expect("head frame");
        assert!(
            matches!(
                seek_with(&mut demux, 1300, nearest),
                EventResult::Handled {
                    position: Some(1_500_000_000)
                }
            ),
            "1300 ms resolves forward, to the cue that IS the landing keyframe"
        );
        loop {
            let (pad, pts, sync) = next_buffer(&mut demux, &mut yields).expect("post-seek data");
            assert!(pts >= 1300, "pre-target frame leaked: pad {pad} pts {pts}");
            if pad == 0 {
                assert_eq!(pts, 1500, "forward landing keyframe");
                assert!(sync);
                break;
            }
        }
    }
}

/// A demuxer-rooted pipeline reports seekable + duration through the
/// running handle — it used to report `seekable() == false` while seeking
/// perfectly well, because `DemuxerAdapter` never forwarded the queries
/// (#162).
#[tokio::test(flavor = "multi_thread")]
async fn demuxer_rooted_pipeline_reports_seekable() {
    let demux = open(H264_AAC_MKV).video_only();

    let mut pipeline = Pipeline::new();
    let sink = AppSink::with_max_buffers(4);
    let sink_handle = sink.handle();
    let node = pipeline.add_demuxer("mkvdemux", demux);
    let vs = pipeline.add_async_sink("video_sink", sink);
    pipeline.link_pads(node, "video", vs, "sink").unwrap();

    let executor = Executor::new();
    let handle = executor.start(&mut pipeline).unwrap();

    assert!(handle.seekable(), "MkvDemux declares seek support");
    let q = handle.query_seekable();
    assert!(q.seekable);
    assert!(
        (1_800_000_000..=2_300_000_000).contains(&q.stop),
        "range bounded by the ~2 s duration, got {}",
        q.stop
    );
    let duration = handle.duration().to_option().expect("Time duration known");
    assert!((1_800_000_000..=2_300_000_000).contains(&duration.nanos()));

    handle.stop();
    while let Pulled::Buffer(_) = sink_handle.pull_buffer().await {}
    handle.wait().await.unwrap();
}

/// Subtitle tracks are listed but never routed.
#[test]
fn subtitle_tracks_listed_not_routed() {
    use parallax::element::Demuxer;

    let demux = open(H264_AAC_MKV);
    // The fixture has no subtitle track, but the routing table must only
    // ever hold the selected A/V pads regardless of extra tracks.
    assert!(demux.outputs().len() <= 2);
    for t in demux.tracks() {
        if t.codec.is_subtitle() {
            unreachable!("fixture has no subtitle track");
        }
    }
}

/// #165 fast-forward: a rate>1 seek switches MkvDemux to keyframe-only
/// output; a rate-1.0 seek restores every frame. Looping for the same
/// reason as the MP4 twin: trick-mode discards generate no backpressure.
#[tokio::test(flavor = "multi_thread")]
async fn mkv_fast_forward_emits_keyframes_only() {
    use parallax::clock::ClockTime;
    use parallax::event::SeekEvent;

    let demux = open(H264_AAC_MKV).video_only().with_loop(true);

    let mut pipeline = Pipeline::new();
    let video_sink = AppSink::with_max_buffers(2);
    let video_handle = video_sink.handle();
    let node = pipeline.add_demuxer("mkvdemux", demux);
    let vs = pipeline.add_async_sink("video_sink", video_sink);
    pipeline
        .link_pads_full(
            node,
            "video",
            vs,
            "sink",
            parallax::pipeline::LinkPolicy::Block,
            Some(2),
        )
        .unwrap();

    let executor = Executor::new();
    let handle = executor.start(&mut pipeline).unwrap();

    for _ in 0..2 {
        assert!(matches!(
            video_handle.pull_buffer().await,
            Pulled::Buffer(_)
        ));
    }

    // Phase 1: fast-forward. MKV's forward snap lands the first keyframe
    // at/after 600 ms (1000 ms); while rate > 1 only keyframes flow.
    let seek = SeekEvent::new_time(ClockTime::from_millis(600)).with_rate(2.0);
    assert!(handle.seek(seek).await);

    let mut pts = Vec::new();
    while pts.len() < 12 {
        match video_handle.pull_buffer().await {
            Pulled::Buffer(b) => pts.push(b.metadata().pts.nanos() / 1_000_000),
            Pulled::Flushing | Pulled::Empty => tokio::task::yield_now().await,
            other => panic!("stream ended during fast-forward: {other:?}"),
        }
    }
    let landing = pts
        .iter()
        .position(|p| *p == 1000)
        .expect("landing at 1000");
    assert!(
        pts.len() - landing >= 6,
        "expected several trick frames after the landing: {pts:?}"
    );
    assert!(
        pts[landing..].iter().all(|p| p.is_multiple_of(500)),
        "fast-forward emitted a non-keyframe: {pts:?}"
    );

    // Phase 2: a rate-1.0 seek restores normal playback (forward snap lands
    // the 1500 ms keyframe, then every 100 ms frame follows).
    assert!(handle.seek_time(ClockTime::from_millis(1200)).await);
    let mut pts2 = Vec::new();
    while pts2.len() < 16 {
        match video_handle.pull_buffer().await {
            Pulled::Buffer(b) => pts2.push(b.metadata().pts.nanos() / 1_000_000),
            Pulled::Flushing | Pulled::Empty => tokio::task::yield_now().await,
            other => panic!("stream ended after the restore seek: {other:?}"),
        }
    }
    handle.stop();
    while let Pulled::Buffer(_) = video_handle.pull_buffer().await {}
    handle.wait().await.unwrap();

    let expected = [1500, 1600, 1700, 1800, 1900];
    assert!(
        pts2.windows(expected.len()).any(|w| w == expected),
        "normal playback restored after the rate-1.0 seek: {pts2:?}"
    );
}

/// #165: a seek with a stop ends playback at the stop, not the file's end.
/// (SEGMENT-flag behavior is pinned on the MP4 twin; here we pin the
/// stop-honoring half for Matroska.)
#[tokio::test(flavor = "multi_thread")]
async fn mkv_seek_with_stop_ends_at_stop() {
    use parallax::clock::ClockTime;
    use parallax::event::{SeekEvent, SeekPosition};

    let demux = open(H264_AAC_MKV).video_only();

    let mut pipeline = Pipeline::new();
    // Small queue + Block link so startup playback stalls a few frames in
    // and the seek's flush sheds what little is in flight.
    let video_sink = AppSink::with_max_buffers(2);
    let video_handle = video_sink.handle();
    let node = pipeline.add_demuxer("mkvdemux", demux);
    let vs = pipeline.add_async_sink("video_sink", video_sink);
    pipeline
        .link_pads_full(
            node,
            "video",
            vs,
            "sink",
            parallax::pipeline::LinkPolicy::Block,
            Some(2),
        )
        .unwrap();

    let executor = Executor::new();
    let handle = executor.start(&mut pipeline).unwrap();

    for _ in 0..2 {
        assert!(matches!(
            video_handle.pull_buffer().await,
            Pulled::Buffer(_)
        ));
    }

    // Fixture: 2 s, 20 frames at 10 fps. Stop at 1 s -> frames 0..=900 ms.
    let seek = SeekEvent::new_time(ClockTime::ZERO).with_stop(SeekPosition::set(1_000_000_000));
    assert!(handle.seek(seek).await);

    let mut pts = Vec::new();
    loop {
        match video_handle.pull_buffer().await {
            Pulled::Buffer(b) => pts.push(b.metadata().pts.nanos() / 1_000_000),
            Pulled::Flushing | Pulled::Empty => tokio::task::yield_now().await,
            Pulled::Ended(_) => break,
        }
    }
    // Judge the post-landing tail (last restart at 0) — a stale pre-seek
    // frame can race the flush.
    let landing = pts.iter().rposition(|p| *p == 0).unwrap_or(0);
    let tail = &pts[landing..];
    assert!(
        tail.iter().all(|p| *p < 1_000),
        "nothing at/past the stop: {pts:?}"
    );
    assert!(
        tail.iter().any(|p| *p >= 900),
        "playback reached the last pre-stop frame: {pts:?}"
    );
    handle.wait().await.unwrap();
}

/// #165 reverse playback (cue walk): a rate<0 seek walks cue keyframes
/// backward from the range's top; PTS strictly decrease, every frame is a
/// keyframe, mapped running times strictly increase, and the walk ends with
/// EOS after the t=0 cue. The MP4 twin walks stss exactly; here granularity
/// is the cue table's — this fixture cues every keyframe, so the tails match.
#[tokio::test(flavor = "multi_thread")]
async fn mkv_reverse_seek_walks_cue_keyframes_backward() {
    use parallax::clock::ClockTime;
    use parallax::event::{Event, SeekEvent, SegmentEvent};
    use parallax::pipeline::bus::MessageKind;
    use parallax::pipeline::probe::{PadRef, ProbeData, ProbeReturn, ProbeType};
    use std::sync::{Arc, Mutex};

    let demux = open(H264_AAC_MKV).video_only();

    let mut pipeline = Pipeline::new();
    let video_sink = AppSink::with_max_buffers(2);
    let video_handle = video_sink.handle();
    let node = pipeline.add_demuxer("mkvdemux", demux);
    let vs = pipeline.add_async_sink("video_sink", video_sink);
    pipeline
        .link_pads_full(
            node,
            "video",
            vs,
            "sink",
            parallax::pipeline::LinkPolicy::Block,
            Some(2),
        )
        .unwrap();

    let segments: Arc<Mutex<Vec<SegmentEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let segments_probe = segments.clone();
    let _ = pipeline.add_probe(PadRef::sink(vs), ProbeType::EVENT_DOWN, move |data| {
        if let ProbeData::Event(Event::Segment(seg)) = data {
            segments_probe.lock().unwrap().push(seg.clone());
        }
        ProbeReturn::Ok
    });

    let executor = Executor::new();
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();

    for _ in 0..2 {
        assert!(matches!(
            video_handle.pull_buffer().await,
            Pulled::Buffer(_)
        ));
    }

    // Reverse over the whole file: stop unset -> resolved from the segment
    // duration and reported as the landing.
    let seek = SeekEvent::new_time(ClockTime::ZERO).with_rate(-1.0);
    assert!(handle.seek(seek).await);

    let mut pts = Vec::new();
    loop {
        match video_handle.pull_buffer().await {
            Pulled::Buffer(b) => pts.push(b.metadata().pts.nanos() / 1_000_000),
            Pulled::Flushing | Pulled::Empty => tokio::task::yield_now().await,
            Pulled::Ended(_) => break,
        }
    }

    // Post-seek tail: everything from the first top-of-range keyframe on.
    let top = pts
        .iter()
        .position(|p| *p == 1_500)
        .unwrap_or_else(|| panic!("reverse walk starts at the last cue keyframe: {pts:?}"));
    let tail = &pts[top..];
    assert_eq!(
        tail,
        &[1_500, 1_000, 500, 0],
        "cue keyframes backward: {pts:?}"
    );

    // SeekDone reports the range top (the fixture's ~2 s duration).
    let mut seek_done_pos = None;
    while let Some(msg) = bus.poll() {
        if let MessageKind::SeekDone { position, .. } = msg.kind {
            seek_done_pos = Some(position);
        }
    }
    let pos = seek_done_pos
        .flatten()
        .expect("SeekDone carries the reverse landing");
    assert!(
        (1_800_000_000..=2_300_000_000).contains(&pos),
        "reverse SeekDone reports the range top, got {pos}"
    );

    // The reverse segment maps the decreasing PTS to increasing running
    // times.
    let segs = segments.lock().unwrap().clone();
    let rseg = segs
        .iter()
        .find(|s| s.rate < 0.0)
        .unwrap_or_else(|| panic!("a reverse segment was emitted: {segs:?}"));
    assert_eq!(rseg.start, 0);
    assert!((1_800_000_000..=2_300_000_000).contains(&rseg.stop));
    let rts: Vec<u64> = tail
        .iter()
        .map(|p| rseg.to_running_time(ClockTime::from_millis(*p)).nanos())
        .collect();
    assert!(
        rts.windows(2).all(|w| w[0] < w[1]),
        "running time increases in reverse: {rts:?}"
    );

    handle.wait().await.unwrap();
}

/// #481: a routed pad says what its track is, and negotiation holds a link
/// to it — the video pad of an H.264 file does not go into a VP9 decoder.
#[test]
fn mkv_pads_declare_their_tracks_codecs() {
    use parallax::element::Demuxer;
    use parallax::format::{AudioCodec, MediaFormat, VideoCodec};

    let demux = open(H264_AAC_MKV);
    let formats: Vec<_> = demux
        .outputs()
        .iter()
        .map(|(pad, caps)| (pad.0, caps.formats().to_vec()))
        .collect();
    assert_eq!(
        formats,
        vec![
            (0, vec![MediaFormat::Video(VideoCodec::H264)]),
            (1, vec![MediaFormat::Audio(AudioCodec::Aac)]),
        ]
    );

    let webm = open(VP9_OPUS_WEBM);
    assert_eq!(
        webm.outputs()[0].1.formats(),
        [MediaFormat::Video(VideoCodec::Vp9)]
    );
    assert_eq!(
        webm.outputs()[1].1.formats(),
        [MediaFormat::Audio(AudioCodec::Opus)]
    );
}

#[cfg(feature = "vpx")]
#[test]
fn an_h264_pad_into_a_vp9_decoder_is_refused_at_negotiation() {
    use parallax::elements::codec::VpxDecoder;

    let link = |file: &[u8]| {
        let mut pipeline = Pipeline::new();
        let demux = pipeline.add_demuxer("demux", open(file));
        let dec = pipeline.add_transform("dec", VpxDecoder::vp9().expect("libvpx"));
        let sink = pipeline.add_async_sink("sink", AppSink::with_max_buffers(4));
        pipeline.link_pads(demux, "video", dec, "sink").unwrap();
        pipeline.link(dec, sink).unwrap();
        pipeline.negotiate()
    };
    link(VP9_OPUS_WEBM).expect("VP9 into the VP9 decoder");
    let refused = link(H264_AAC_MKV).expect_err("H.264 into the VP9 decoder");
    assert!(
        matches!(refused, parallax::error::Error::Negotiation(_)),
        "{refused}"
    );
}

/// #327: a file whose picture is turned says so in the track's `Projection`
/// roll, and the frames carry it. The fixture is `tiny_h264_aac.mkv`
/// remuxed with `ffmpeg -display_rotation 90` (a quarter counter-clockwise,
/// which the MP4 reader reports as the same `Cw270` for the same matrix).
#[tokio::test]
async fn mkv_rotation_reaches_the_frames() {
    use parallax::format::{DisplayGeometry, Rotation};
    const TURNED: &[u8] = include_bytes!("fixtures/tiny_h264_aac_ccw90.mkv");

    let demux = open(TURNED);
    let expected = DisplayGeometry {
        par: (1, 1),
        rotation: Rotation::Cw270,
    };
    assert_eq!(
        demux
            .video_track()
            .unwrap()
            .video_info
            .as_ref()
            .unwrap()
            .display,
        Some(expected)
    );
    // The file it was made from says nothing, and gets nothing.
    assert_eq!(
        open(H264_AAC_MKV)
            .video_track()
            .unwrap()
            .video_info
            .as_ref()
            .unwrap()
            .display,
        None
    );

    let mut pipeline = Pipeline::new();
    let node = pipeline.add_demuxer("demux", demux.video_only());
    let sink = AppSink::with_max_buffers(64);
    let frames = sink.handle();
    let sink = pipeline.add_async_sink("sink", sink);
    pipeline.link_pads(node, "video", sink, "sink").unwrap();
    let handle = Executor::new().start(&mut pipeline).unwrap();
    let mut seen = 0;
    while let Pulled::Buffer(buffer) = frames.pull_buffer().await {
        assert_eq!(buffer.metadata().display_geometry(), Some(expected));
        seen += 1;
    }
    handle.wait().await.unwrap();
    assert_eq!(seen, 20);
}

/// A laced block — several audio frames stored as one, as mkvmerge writes
/// audio — gave every frame the block's time, so a decoder laid them on top
/// of each other and the sink trimmed most of the sound away (#552). The
/// frames after the first are `DefaultDuration` apart when the track states
/// it, and carry no time otherwise ("straight after the last").
#[test]
fn the_frames_of_a_lace_are_not_all_at_the_block_time() {
    use parallax::element::{Demuxer, DemuxerProduce};

    /// An element with an eight-byte size.
    fn el(id: &[u8], payload: &[u8]) -> Vec<u8> {
        let mut out = id.to_vec();
        out.push(0x01);
        out.extend_from_slice(&(payload.len() as u64).to_be_bytes()[1..]);
        out.extend_from_slice(payload);
        out
    }
    fn uint(id: &[u8], value: u64) -> Vec<u8> {
        el(id, &value.to_be_bytes())
    }
    /// A file of an AC-3 track whose first block laces three 4-byte frames
    /// at 0 ms in a block group that says the block lasts 96 ms, and whose
    /// second is one frame at 96 ms in a block group that says 20 ms; and of
    /// a UTF-8 subtitle track with two cues at 0 ms, in blocks of their own.
    fn laced_file(default_duration_ns: Option<u64>) -> Vec<u8> {
        let header = [
            uint(&[0x42, 0x86], 1),
            uint(&[0x42, 0xF7], 1),
            uint(&[0x42, 0xF2], 4),
            uint(&[0x42, 0xF3], 8),
            el(&[0x42, 0x82], b"matroska"),
            uint(&[0x42, 0x87], 4),
            uint(&[0x42, 0x85], 2),
        ]
        .concat();
        let info = [
            uint(&[0x2A, 0xD7, 0xB1], 1_000_000),
            el(&[0x4D, 0x80], b"test"),
            el(&[0x57, 0x41], b"test"),
        ]
        .concat();
        let audio = [el(&[0xB5], &48_000f64.to_be_bytes()), uint(&[0x9F], 2)].concat();
        let mut entry = [
            uint(&[0xD7], 1),
            uint(&[0x73, 0xC5], 1),
            uint(&[0x83], 2),
            el(&[0x86], b"A_AC3"),
            el(&[0xE1], &audio),
        ]
        .concat();
        if let Some(ns) = default_duration_ns {
            entry.extend(uint(&[0x23, 0xE3, 0x83], ns));
        }
        let subtitles = [
            uint(&[0xD7], 2),
            uint(&[0x73, 0xC5], 2),
            uint(&[0x83], 0x11),
            el(&[0x86], b"S_TEXT/UTF8"),
        ]
        .concat();
        let cue = |text: &[u8]| el(&[0xA3], &[&[0x82, 0, 0, 0x80][..], text].concat());
        // Track 1, timecode 0, fixed-size lacing, three frames, in a block
        // group with a BlockDuration of 96 ms.
        let laced = [&[0x81, 0, 0, 0x04, 2][..], b"aaaabbbbcccc"].concat();
        let laced = [el(&[0xA1], &laced), uint(&[0x9B], 96)].concat();
        let single = [&[0x81, 0, 0, 0x00][..], b"dddd"].concat();
        let single = [el(&[0xA1], &single), uint(&[0x9B], 20)].concat();
        let clusters = [
            el(
                &[0x1F, 0x43, 0xB6, 0x75],
                &[
                    uint(&[0xE7], 0),
                    el(&[0xA0], &laced),
                    cue(b"one"),
                    cue(b"two"),
                ]
                .concat(),
            ),
            el(
                &[0x1F, 0x43, 0xB6, 0x75],
                &[uint(&[0xE7], 96), el(&[0xA0], &single)].concat(),
            ),
        ]
        .concat();
        let tracks = [el(&[0xAE], &entry), el(&[0xAE], &subtitles)].concat();
        let segment = [
            el(&[0x15, 0x49, 0xA9, 0x66], &info),
            el(&[0x16, 0x54, 0xAE, 0x6B], &tracks),
            clusters,
        ]
        .concat();
        [
            el(&[0x1A, 0x45, 0xDF, 0xA3], &header),
            el(&[0x18, 0x53, 0x80, 0x67], &segment),
        ]
        .concat()
    }
    /// Every buffer's payload, PTS and duration in ms (`None` for none),
    /// with the subtitle track routed or not.
    fn frames(file: Vec<u8>, subtitles: bool) -> Vec<(Vec<u8>, Option<u64>, Option<u64>)> {
        let mut demux = MkvDemux::new(Cursor::new(file))
            .expect("the file opens")
            .with_subtitle_track(subtitles.then_some(2))
            .expect("track 2 is a subtitle track");
        let mut out = Vec::new();
        for _ in 0..100 {
            match demux.produce().expect("produce") {
                DemuxerProduce::Routed(routed) => {
                    for (_, buffer) in routed {
                        let ms = |t: parallax::clock::ClockTime| {
                            t.to_option().map(|t| t.nanos() / 1_000_000)
                        };
                        let m = buffer.metadata();
                        let duration = ms(m.duration).filter(|d| *d > 0);
                        out.push((buffer.as_bytes().to_vec(), ms(m.pts), duration));
                    }
                }
                DemuxerProduce::Eos => return out,
                DemuxerProduce::WouldBlock => panic!("MkvDemux never blocks"),
            }
        }
        panic!("no end after {out:?}");
    }

    let frame = |bytes: &[u8], pts, duration| (bytes.to_vec(), pts, duration);
    // Each frame of the lace lasts the track's DefaultDuration, not the
    // block's 96 ms; the unlaced block keeps its own 20.
    assert_eq!(
        frames(laced_file(Some(32_000_000)), false),
        [
            frame(b"aaaa", Some(0), Some(32)),
            frame(b"bbbb", Some(32), Some(32)),
            frame(b"cccc", Some(64), Some(32)),
            frame(b"dddd", Some(96), Some(20)),
        ]
    );
    // With none, the later frames have no time and no length. Nor does the
    // first: the crate hands a laced block group's first frame out before it
    // reads the group's BlockDuration, so no frame claims the whole block.
    assert_eq!(
        frames(laced_file(None), false),
        [
            frame(b"aaaa", Some(0), None),
            frame(b"bbbb", None, None),
            frame(b"cccc", None, None),
            frame(b"dddd", Some(96), Some(20)),
        ]
    );
    // Two cues at one time are two blocks, each meant at it: the lace rule
    // is audio's alone.
    let cues: Vec<_> = frames(laced_file(None), true)
        .into_iter()
        .filter(|(bytes, ..)| bytes.len() == 3)
        .collect();
    assert_eq!(
        cues,
        [frame(b"one", Some(0), None), frame(b"two", Some(0), None)]
    );
}

/// Matroska stores presentation times only, and the demuxer says so: no
/// buffer states a decode time (#650). It used to give each buffer its PTS
/// as its DTS, which a muxer could not tell from a stream that really is
/// decoded in the order it is shown, so `Mp4Mux` refused a B-frame stream
/// at its first B-frame instead of working its decode times out.
#[test]
fn matroska_states_no_decode_time() {
    use parallax::element::{Demuxer, DemuxerProduce};

    for (what, file) in [("H.264 + AAC", H264_AAC_MKV), ("VP9 + Opus", VP9_OPUS_WEBM)] {
        let mut demux = open(file);
        let mut seen = 0;
        loop {
            match demux.produce().expect("produce") {
                DemuxerProduce::Routed(routed) => {
                    for (_, buffer) in routed {
                        let meta = buffer.metadata();
                        assert!(
                            meta.dts.is_none(),
                            "{what}: a DTS of {} on the buffer at {}",
                            meta.dts,
                            meta.pts
                        );
                        seen += 1;
                    }
                }
                DemuxerProduce::Eos => break,
                DemuxerProduce::WouldBlock => panic!("MkvDemux never blocks"),
            }
        }
        assert!(seen > 10, "{what}: {seen} buffers");
    }
}
