//! HLS segments start at keyframes (#344).
//!
//! `HlsSink` used to decide where a segment may start from a custom metadata
//! key, `"video/keyframe"`, that nothing in the tree ever set. Every segment
//! was therefore force-cut at twice the target duration, in the middle of a
//! GOP, with nothing in front of the cut a decoder could start from — and no
//! test noticed, because the only thing that ever fed the sink was an example
//! writing fake packets and setting the key itself.
//!
//! These tests feed it the real thing: `TsMuxElement`'s output, which now
//! flags the buffer that opens with a video keyframe and writes PAT/PMT ahead
//! of it. Each segment file is then read back **on its own**, the way a
//! player joining at the live edge reads it.
#![cfg(feature = "mpeg-ts")]

use std::path::Path;

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::clock::ClockTime;
use parallax::codec::adts::AdtsConfig;
use parallax::codec::annexb::{self, NalCodec};
use parallax::element::{ConsumeContext, Muxer, MuxerInput, PadId, Sink};
use parallax::elements::TsDemux;
use parallax::elements::mux::{TsMuxConfig, TsMuxElement, TsMuxStreamType, TsMuxTrack};
use parallax::elements::streaming::{HlsConfig, HlsSink};
use parallax::memory::SharedArena;
use parallax::metadata::Metadata;
use parallax::pipeline::EndReason;

const VIDEO_PID: u16 = 256;
const AUDIO_PID: u16 = 257;
const TARGET: f64 = 2.0;

/// What one segment file turned out to be when read cold.
struct Segment {
    /// The `#EXTINF` duration the playlist gives it.
    duration: f64,
    /// Whether the file's first two packets are PAT and PMT.
    opens_with_tables: bool,
    /// The video access units a fresh demuxer finds in it, in order.
    video: Vec<Vec<u8>>,
    /// The first of them's PTS.
    first_video_pts: Option<ClockTime>,
}

impl Segment {
    fn first_video(&self) -> Option<&[u8]> {
        self.video.first().map(Vec::as_slice)
    }
}

/// Read the playlist and demux every segment it lists, each with a demuxer
/// that has seen nothing else.
fn read_segments(dir: &Path, playlist: &str) -> Vec<Segment> {
    let text = std::fs::read_to_string(dir.join(playlist)).expect("a playlist on disk");
    assert!(text.contains("#EXT-X-ENDLIST"), "finished playlist: {text}");

    let mut segments = Vec::new();
    let mut duration = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("#EXTINF:") {
            duration = Some(rest.trim_end_matches(',').parse::<f64>().expect("EXTINF"));
        } else if !line.starts_with('#') && !line.is_empty() {
            let bytes = std::fs::read(dir.join(line)).expect("the segment the playlist names");
            assert_eq!(bytes.len() % 188, 0, "{line}: whole transport packets");

            let pid = |p: &[u8]| (u16::from(p[1] & 0x1F) << 8) | u16::from(p[2]);
            let opens_with_tables =
                bytes.len() >= 376 && pid(&bytes[..188]) == 0 && pid(&bytes[188..376]) == 0x1000;

            let mut demux = TsDemux::new();
            let mut frames = demux.push(&bytes).expect("demux");
            frames.extend(demux.flush());
            let video = frames
                .iter()
                .filter(|f| f.pid == VIDEO_PID)
                .map(|f| f.buffer.as_bytes().to_vec())
                .collect();
            let first_video_pts = frames
                .iter()
                .find(|f| f.pid == VIDEO_PID)
                .map(|f| f.buffer.metadata().pts);

            segments.push(Segment {
                duration: duration.take().expect("an EXTINF before each segment"),
                opens_with_tables,
                video,
                first_video_pts,
            });
        }
    }
    segments
}

/// The assertions both tests share: what #344 promises about every segment.
fn assert_segments_start_clean(segments: &[Segment]) {
    assert!(segments.len() >= 3, "got {} segments", segments.len());
    for (i, segment) in segments.iter().enumerate() {
        assert!(
            segment.opens_with_tables,
            "segment {i} must open with PAT/PMT, or a player joining there finds no streams"
        );
        let first = segment
            .first_video()
            .unwrap_or_else(|| panic!("segment {i} holds no video a cold demuxer can find"));
        assert!(
            annexb::is_entry_point(first, NalCodec::H264),
            "segment {i} must start at an IDR; it starts with {:02x?}",
            &first[..first.len().min(8)]
        );
        assert!(
            annexb::has_param_sets(first, NalCodec::H264),
            "segment {i}'s IDR needs its SPS/PPS in band to decode on its own"
        );
        // A forced cut lands at twice the target. Nothing may come near it.
        assert!(
            segment.duration <= TARGET + 0.05,
            "segment {i} is {:.3}s against a {TARGET}s target — a forced cut",
            segment.duration
        );
    }
    // Every segment but the last runs the full target: cuts are *at* the
    // keyframe that reaches it, not at whichever one comes first.
    for (i, segment) in segments[..segments.len() - 1].iter().enumerate() {
        assert!(
            segment.duration >= TARGET * 0.9,
            "segment {i} is only {:.3}s",
            segment.duration
        );
    }
}

fn arena() -> &'static SharedArena {
    static ARENA: std::sync::OnceLock<SharedArena> = std::sync::OnceLock::new();
    // Big enough for an encoded 320x240 keyframe as well as the hand-built
    // access units.
    ARENA.get_or_init(|| SharedArena::new(256 * 1024, 64).unwrap())
}

fn buffer(bytes: &[u8], pts: ClockTime, keyframe: bool) -> Buffer {
    let arena = arena();
    arena.reclaim();
    let mut slot = arena.acquire().expect("test arena slot");
    slot.data_mut()[..bytes.len()].copy_from_slice(bytes);
    let mut metadata = Metadata::from_pts(pts);
    if keyframe {
        metadata = metadata.keyframe();
    }
    Buffer::new(MemoryHandle::with_len(slot, bytes.len()), metadata)
}

/// Hand-built Annex-B through the real muxer into the real sink.
///
/// Runs with `mpeg-ts` alone — no encoder — so it is in the default media job.
/// The access units are the smallest thing a demuxer recognises: SPS + PPS +
/// IDR every 30 frames, a non-IDR slice otherwise, with AAC-sized audio frames
/// interleaved so a keyframe routinely shares a sync interval with audio that
/// sorts ahead of it. That interleaving is the case the muxer has to split.
#[test]
fn segments_cut_from_the_muxer_start_at_keyframes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = HlsConfig {
        output_dir: dir.path().to_path_buf(),
        segment_duration: TARGET,
        playlist_length: 0,
        is_vod: true,
        ..Default::default()
    };
    let playlist = config.playlist_name.clone();
    let mut sink = HlsSink::new(config).expect("hls sink");

    let mut mux = TsMuxElement::new(
        TsMuxConfig::new()
            .add_track(TsMuxTrack::new(VIDEO_PID, TsMuxStreamType::H264).video())
            // The audio below is placeholder access units, raw: the muxer
            // writes their ADTS headers (#361).
            .add_track(
                TsMuxTrack::new(AUDIO_PID, TsMuxStreamType::AacAdts)
                    .audio()
                    .with_aac_config(AdtsConfig::lc(48_000, 2).unwrap()),
            ),
    )
    .expect("mux");
    let (video_pad, audio_pad) = (mux.inputs()[0].0, mux.inputs()[1].0);

    const FPS: u64 = 30;
    const SECONDS: u64 = 9;
    // 1024 samples at 48 kHz.
    let audio_period = 1_000_000_000u64 * 1024 / 48_000;

    let mut inputs = Vec::new();
    for frame in 0..FPS * SECONDS {
        let keyframe = frame % FPS == 0;
        let mut au = Vec::new();
        if keyframe {
            au.extend_from_slice(&[0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1f]);
            au.extend_from_slice(&[0, 0, 0, 1, 0x68, 0xce, 0x3c, 0x80]);
            au.extend_from_slice(&[0, 0, 0, 1, 0x65]);
        } else {
            au.extend_from_slice(&[0, 0, 0, 1, 0x41]);
        }
        au.resize(if keyframe { 3000 } else { 400 }, (frame % 251) as u8);
        let pts = ClockTime::from_nanos(frame * 1_000_000_000 / FPS);
        inputs.push((pts, video_pad, au, keyframe));
    }
    let mut t = 0;
    while t < SECONDS * 1_000_000_000 {
        // Every audio frame is a sync point, as a real AAC stream's are. The
        // muxer must not mistake one for a place to cut.
        inputs.push((ClockTime::from_nanos(t), audio_pad, vec![0xAC; 200], true));
        t += audio_period;
    }
    inputs.sort_by_key(|(pts, pad, ..)| (*pts, *pad != video_pad));

    for (pts, pad, bytes, keyframe) in inputs {
        let input = MuxerInput::new(pad, buffer(&bytes, pts, keyframe));
        if let Some(out) = mux.mux(input).expect("mux") {
            Sink::consume(&mut sink, &ConsumeContext::new(&out)).expect("consume");
        }
    }
    while let Some(out) = mux.flush().expect("flush") {
        Sink::consume(&mut sink, &ConsumeContext::new(&out)).expect("consume");
    }
    Sink::finish(&mut sink, EndReason::Eos).expect("finish");

    let segments = read_segments(dir.path(), &playlist);
    assert_segments_start_clean(&segments);
    // 9 s at a 2 s target with a keyframe every second: 2+2+2+2+1.
    assert_eq!(segments.len(), 5);
}

/// One access unit to feed: its pad, bytes, PTS, and whether it is a
/// keyframe. Built into a buffer only when fed — a whole stream of buffers
/// would hold more than the test arena has.
type Unit = (ClockTime, PadId, Vec<u8>, bool);

/// Hand-built access units for `seconds` of stream from `start`: SPS + PPS +
/// IDR once a second at 30 fps, AAC-sized raw audio frames interleaved, in
/// the order a muxer is fed them.
fn stream(start: ClockTime, seconds: u64, video: PadId, audio: PadId) -> Vec<Unit> {
    const FPS: u64 = 30;
    let audio_period = 1_000_000_000u64 * 1024 / 48_000;
    let mut inputs = Vec::new();
    for frame in 0..FPS * seconds {
        let keyframe = frame % FPS == 0;
        let mut au = Vec::new();
        if keyframe {
            au.extend_from_slice(&[0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1f]);
            au.extend_from_slice(&[0, 0, 0, 1, 0x68, 0xce, 0x3c, 0x80]);
            au.extend_from_slice(&[0, 0, 0, 1, 0x65]);
        } else {
            au.extend_from_slice(&[0, 0, 0, 1, 0x41]);
        }
        au.resize(if keyframe { 3000 } else { 400 }, (frame % 251) as u8);
        let pts = start + ClockTime::from_nanos(frame * 1_000_000_000 / FPS);
        inputs.push((pts, video, au, keyframe));
    }
    let mut t = 0;
    while t < seconds * 1_000_000_000 {
        inputs.push((
            start + ClockTime::from_nanos(t),
            audio,
            vec![0xAC; 200],
            true,
        ));
        t += audio_period;
    }
    inputs.sort_by_key(|(pts, pad, ..)| (*pts, *pad != video));
    inputs
}

/// Two runs of an encoder, back to back into one muxer and one sink: four
/// seconds from zero, then four from 100 s — another run's clock, *ahead*,
/// which no timestamp rule in a segmenter can tell from a stream that just
/// went on. The second run's first buffers are flagged `DISCONT`, as a
/// restarted encoder's are. Returns the playlist's name.
fn write_two_runs(dir: &Path) -> String {
    let config = HlsConfig {
        output_dir: dir.to_path_buf(),
        segment_duration: TARGET,
        playlist_length: 0,
        is_vod: true,
        ..Default::default()
    };
    let playlist = config.playlist_name.clone();
    let mut sink = HlsSink::new(config).expect("hls sink");
    let mut mux = TsMuxElement::new(
        TsMuxConfig::new()
            .add_track(TsMuxTrack::new(VIDEO_PID, TsMuxStreamType::H264).video())
            .add_track(
                TsMuxTrack::new(AUDIO_PID, TsMuxStreamType::AacAdts)
                    .audio()
                    .with_aac_config(AdtsConfig::lc(48_000, 2).unwrap()),
            ),
    )
    .expect("mux");
    let (video, audio) = (mux.inputs()[0].0, mux.inputs()[1].0);

    let first = stream(ClockTime::ZERO, 4, video, audio);
    let second = stream(ClockTime::from_secs(100), 4, video, audio);
    let mut flagged = Vec::new();
    for (pts, pad, bytes, keyframe) in first.into_iter().chain(second) {
        let mut buffer = buffer(&bytes, pts, keyframe);
        if pts >= ClockTime::from_secs(100) && !flagged.contains(&pad) {
            flagged.push(pad);
            let metadata = buffer.metadata_mut();
            *metadata = std::mem::take(metadata).discont();
        }
        if let Some(out) = mux.mux(MuxerInput::new(pad, buffer)).expect("mux") {
            Sink::consume(&mut sink, &ConsumeContext::new(&out)).expect("consume");
        }
    }
    while let Some(out) = mux.flush().expect("flush") {
        Sink::consume(&mut sink, &ConsumeContext::new(&out)).expect("consume");
    }
    Sink::finish(&mut sink, EndReason::Eos).expect("finish");
    playlist
}

/// A break announced on the muxer's inputs reaches the playlist (#379): one
/// `#EXT-X-DISCONTINUITY`, in front of the second run's first segment —
/// which starts clean like every other.
#[test]
fn a_break_on_the_muxer_inputs_is_a_discontinuity_in_the_playlist() {
    let dir = tempfile::tempdir().expect("tempdir");
    let playlist = write_two_runs(dir.path());

    let text = std::fs::read_to_string(dir.path().join(&playlist)).unwrap();
    let mut uris_before_tag = Vec::new();
    let mut uris = 0;
    for line in text.lines() {
        if line == "#EXT-X-DISCONTINUITY" {
            uris_before_tag.push(uris);
        } else if !line.starts_with('#') && !line.is_empty() {
            uris += 1;
        }
    }
    assert_eq!(
        uris_before_tag,
        [2],
        "one break, ahead of segment 2:\n{text}"
    );

    let segments = read_segments(dir.path(), &playlist);
    assert_segments_start_clean(&segments);
    let starts: Vec<_> = segments.iter().map(|s| s.first_video_pts).collect();
    assert_eq!(
        starts,
        [0, 2, 100, 102].map(|s| Some(ClockTime::from_secs(s))),
        "the first run's two segments, then the second's"
    );
}

/// The same presentation, played: `HlsSrc → TsDemuxElement` crosses the
/// break with one re-anchor — one segment for the start, one for the break —
/// and the first picture after it is the one flagged.
///
/// The break is now said three ways — the playlist's tag (a `DISCONT` from
/// `HlsSrc`), the transport stream's discontinuity indicator and its PCR
/// restarting — and it is still one break.
#[cfg(feature = "hls")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_presentation_with_a_break_plays_with_one_reanchor() {
    use parallax::elements::streaming::{HlsSrc, HlsSrcConfig};
    use parallax::elements::{AppSink, Pulled, TsDemuxElement};
    use parallax::event::Event;
    use parallax::pipeline::{Executor, PadRef, Pipeline, ProbeData, ProbeReturn, ProbeType};
    use std::sync::{Arc, Mutex};

    let dir = tempfile::tempdir().expect("tempdir");
    let playlist = write_two_runs(dir.path());
    let base = serve(dir.path().to_path_buf());

    let src = HlsSrc::open(format!("{base}/{playlist}"), HlsSrcConfig::default())
        .await
        .expect("open the playlist");
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_async_source("hls", src);
    let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
    let sink = AppSink::with_max_buffers(8);
    let pull = sink.handle();
    let snk = pipeline.add_async_sink("video", sink);
    pipeline.link(src, demux).unwrap();
    pipeline.link_pads(demux, "video", snk, "sink").unwrap();

    let segments = Arc::new(Mutex::new(Vec::new()));
    let seen = segments.clone();
    let _ = pipeline.add_probe(PadRef::sink(snk), ProbeType::EVENT_DOWN, move |data| {
        if let ProbeData::Event(Event::Segment(segment)) = data {
            seen.lock().unwrap().push(segment.clone());
        }
        ProbeReturn::Ok
    });

    let handle = Executor::new().start(&mut pipeline).unwrap();
    let mut pictures = Vec::new();
    let reason = loop {
        match pull.pull_buffer().await {
            Pulled::Buffer(buffer) => {
                pictures.push((buffer.metadata().pts, buffer.metadata().is_discont()))
            }
            Pulled::Flushing | Pulled::Empty => tokio::task::yield_now().await,
            Pulled::Ended(reason) => break reason,
        }
    };
    handle.wait().await.unwrap();
    assert!(matches!(reason, EndReason::Eos), "{reason:?}");

    assert_eq!(pictures.len(), 240, "every picture of both runs");
    let flagged: Vec<_> = pictures.iter().filter(|(_, d)| *d).collect();
    assert_eq!(
        flagged,
        [&(ClockTime::from_secs(100), true)],
        "the first picture after the break, and no other"
    );

    let segments = segments.lock().unwrap();
    assert_eq!(segments.len(), 2, "{segments:#?}");
    let (first, after) = (&segments[0], &segments[1]);
    assert_eq!(after.start, 100_000_000_000, "{after:?}");
    // Running time goes on across the break: the second run starts where
    // the first one ended, not at zero.
    let at_break = after.base;
    assert!(
        (3_900_000_000..=4_100_000_000).contains(&at_break),
        "the break is four seconds in: {first:?} then {after:?}"
    );
}

/// Serve `dir` over HTTP/1.1 on a local port, keep-alive, a thread per
/// connection. Returns the base URL.
#[cfg(feature = "hls")]
fn serve(dir: std::path::PathBuf) -> String {
    use std::io::{BufRead, BufReader, Write};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let dir = dir.clone();
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                loop {
                    let mut request = String::new();
                    if reader.read_line(&mut request).unwrap_or(0) == 0 {
                        return;
                    }
                    loop {
                        let mut header = String::new();
                        if reader.read_line(&mut header).unwrap_or(0) == 0 {
                            return;
                        }
                        if header == "\r\n" {
                            break;
                        }
                    }
                    let path = request.split_whitespace().nth(1).unwrap_or("/");
                    let response = match std::fs::read(dir.join(path.trim_start_matches('/'))) {
                        Ok(body) => [
                            format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len())
                                .into_bytes(),
                            body,
                        ]
                        .concat(),
                        Err(_) => b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".to_vec(),
                    };
                    if stream.write_all(&response).is_err() {
                        return;
                    }
                }
            });
        }
    });
    format!("http://{addr}")
}

/// The pipeline the issue asks for: `videotestsrc → h264enc → tsmux → hlssink`.
///
/// Everything above the sink is real here — openh264's own IDRs and parameter
/// sets, its `SYNC_POINT` flags, the executor driving the muxer's `mux` and
/// `flush`. A 1 s GOP against a 2 s target: every segment must open with the
/// tables and an IDR, and none may run past the target.
#[cfg(feature = "h264")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_real_encoder_pipeline_writes_segments_that_decode_on_their_own() {
    use parallax::converters::PixelFormat;
    use parallax::element::Transform;
    use parallax::elements::VideoTestSrc;
    use parallax::elements::codec::{H264Decoder, H264Encoder, H264EncoderConfig};
    use parallax::elements::transform::VideoConvertElement;
    use parallax::pipeline::Pipeline;

    const FPS: u32 = 30;
    const FRAMES: u64 = 7 * FPS as u64;

    let dir = tempfile::tempdir().expect("tempdir");
    let config = HlsConfig {
        output_dir: dir.path().to_path_buf(),
        segment_duration: TARGET,
        playlist_length: 0,
        is_vod: true,
        ..Default::default()
    };
    let playlist = config.playlist_name.clone();

    let src = VideoTestSrc::new()
        .with_resolution(320, 240)
        .with_framerate(FPS, 1)
        .with_num_frames(FRAMES);
    // The test source draws RGB; the encoder takes planar YUV.
    let convert = VideoConvertElement::new().with_output_format(PixelFormat::I420);

    let mut encoder_config = H264EncoderConfig::new().keyframe_interval(FPS);
    // Only the periodic IDRs: a scene-change keyframe would be a legitimate
    // place to cut, and would make the expected segment count a guess.
    encoder_config.scene_change_detect = false;
    let encoder = H264Encoder::new(encoder_config).expect("openh264");

    let mux = TsMuxElement::new(
        TsMuxConfig::new().add_track(TsMuxTrack::new(VIDEO_PID, TsMuxStreamType::H264).video()),
    )
    .expect("mux");

    let mut pipeline = Pipeline::new();
    let s = pipeline.add_source("src", src);
    let c = pipeline.add_transform("convert", convert);
    let e = pipeline.add_transform("enc", encoder);
    let m = pipeline.add_muxer("tsmux", mux);
    let k = pipeline.add_sink("hls", HlsSink::new(config).expect("hls sink"));
    pipeline.link(s, c).unwrap();
    pipeline.link(c, e).unwrap();
    pipeline.link(e, m).unwrap();
    pipeline.link(m, k).unwrap();
    pipeline.run().await.expect("the pipeline runs to EOS");

    let segments = read_segments(dir.path(), &playlist);
    assert_segments_start_clean(&segments);
    // 7 s: 2+2+2+1.
    assert_eq!(segments.len(), 4);

    // Nothing fell between the segments: every frame the source made is in
    // exactly one of them.
    let frames: usize = segments.iter().map(|s| s.video.len()).sum();
    assert_eq!(frames, FRAMES as usize);

    // And the claim in this test's name, taken literally: every segment goes
    // through a decoder that has seen nothing else, and every access unit in
    // it comes out as a picture. A segment cut mid-GOP gives a fresh decoder
    // nothing until the next IDR — openh264 refuses each one with dsRefLost.
    for (i, segment) in segments.iter().enumerate() {
        let mut decoder = H264Decoder::new().expect("openh264");
        let mut pictures = 0;
        for (n, au) in segment.video.iter().enumerate() {
            let pts = ClockTime::from_nanos(n as u64 * 1_000_000_000 / u64::from(FPS));
            let input = buffer(au, pts, n == 0);
            if let Some(picture) = decoder.transform(input).expect("decode").into_single() {
                assert_eq!(picture.metadata().video_dims(), Some((320, 240)));
                pictures += 1;
            }
        }
        for _picture in decoder.flush().expect("drain") {
            pictures += 1;
        }
        assert_eq!(
            pictures,
            segment.video.len(),
            "segment {i}: every access unit decodes, starting from the first"
        );
    }
}
