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
use parallax::element::{Muxer, MuxerInput, SimpleSink};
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

            segments.push(Segment {
                duration: duration.take().expect("an EXTINF before each segment"),
                opens_with_tables,
                video,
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
            SimpleSink::consume(&mut sink, &out).expect("consume");
        }
    }
    while let Some(out) = mux.flush().expect("flush") {
        SimpleSink::consume(&mut sink, &out).expect("consume");
    }
    SimpleSink::finish(&mut sink, EndReason::Eos).expect("finish");

    let segments = read_segments(dir.path(), &playlist);
    assert_segments_start_clean(&segments);
    // 9 s at a 2 s target with a keyframe every second: 2+2+2+2+1.
    assert_eq!(segments.len(), 5);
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
    use parallax::element::{Element, Snk};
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
    let c = pipeline.add_filter("convert", convert);
    let e = pipeline.add_filter("enc", encoder);
    let m = pipeline.add_muxer("tsmux", mux);
    let k = pipeline.add_element("hls", Snk(HlsSink::new(config).expect("hls sink")));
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
            if let Some(picture) = decoder.process(input).expect("decode") {
                assert_eq!(picture.metadata().video_dims(), Some((320, 240)));
                pictures += 1;
            }
        }
        while let Some(_picture) = decoder.flush().expect("drain") {
            pictures += 1;
        }
        assert_eq!(
            pictures,
            segment.video.len(),
            "segment {i}: every access unit decodes, starting from the first"
        );
    }
}
