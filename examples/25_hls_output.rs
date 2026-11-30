//! Example 25: HLS Output
//!
//! A real HLS encode: test pattern → H.264 → MPEG-TS → segments and a playlist.
//!
//! ```text
//! videotestsrc → videoconvert → H264Encoder → TsMuxElement → HlsSink
//! ```
//!
//! # What This Example Shows
//!
//! 1. Building the pipeline programmatically (a muxer has pads, which the
//!    pipeline-string grammar cannot express)
//! 2. How a segment boundary is chosen: `HlsSink` starts a new segment on a
//!    buffer flagged `SYNC_POINT`, and `TsMuxElement` flags exactly the
//!    buffers that open with a video keyframe — with PAT/PMT and a PCR
//!    written ahead of it, so every segment decodes on its own
//! 3. Matching the encoder's GOP to the segment duration: a segment can only
//!    be cut where there is a keyframe, so the keyframe interval has to
//!    divide the target
//! 4. The playlist and the files it names
//!
//! # Output Structure
//!
//! ```text
//! /tmp/hls_example/
//! ├── playlist.m3u8      # Media playlist
//! ├── segment_000001.ts  # Media segment
//! ├── segment_000002.ts
//! └── ...
//! ```
//!
//! # Run
//!
//! ```bash
//! cargo run --example 25_hls_output --features h264,mpeg-ts
//! ```
//!
//! Then play with:
//! ```bash
//! ffplay /tmp/hls_example/playlist.m3u8
//! # or
//! vlc /tmp/hls_example/playlist.m3u8
//! ```

use std::path::PathBuf;

use parallax::converters::PixelFormat;
use parallax::element::Snk;
use parallax::elements::VideoTestSrc;
use parallax::elements::codec::{H264Encoder, H264EncoderConfig};
use parallax::elements::mux::{TsMuxConfig, TsMuxElement, TsMuxStreamType, TsMuxTrack};
use parallax::elements::streaming::{HlsConfig, HlsSink, HlsVariant};
use parallax::elements::transform::VideoConvertElement;
use parallax::pipeline::Pipeline;

const FPS: u32 = 30;
const SECONDS: u64 = 10;
const SEGMENT_SECONDS: f64 = 2.0;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== HLS Output Example ===\n");

    let output_dir = PathBuf::from("/tmp/hls_example");
    // Start clean: a VOD playlist lists every segment, and a stale one from
    // an earlier run would sit in the directory looking like part of it.
    let _ = std::fs::remove_dir_all(&output_dir);
    std::fs::create_dir_all(&output_dir)?;

    let config = HlsConfig {
        output_dir: output_dir.clone(),
        segment_duration: SEGMENT_SECONDS,
        playlist_length: 0, // keep every segment: this is a VOD
        playlist_name: "playlist.m3u8".to_string(),
        segment_prefix: "segment".to_string(),
        is_vod: true,
        ..Default::default()
    };

    println!("HLS Configuration:");
    println!("  Segment duration: {}s", config.segment_duration);
    println!(
        "  Output: {:?}",
        config.output_dir.join(&config.playlist_name)
    );
    println!();

    // The source draws RGB and the encoder takes planar YUV.
    let src = VideoTestSrc::new()
        .with_resolution(640, 360)
        .with_framerate(FPS, 1)
        .with_num_frames(SECONDS * u64::from(FPS));
    let convert = VideoConvertElement::new().with_output_format(PixelFormat::I420);

    // One keyframe a second. A segment starts at the first keyframe that
    // reaches the target duration, so with a 2 s target every segment is
    // exactly two GOPs. A GOP longer than the target would overshoot it.
    let mut encoder_config = H264EncoderConfig::new()
        .bitrate(1_500_000)
        .keyframe_interval(FPS);
    // Only the periodic keyframes, so the segment lengths below are exact.
    encoder_config.scene_change_detect = false;
    let encoder = H264Encoder::new(encoder_config)?;

    let mux = TsMuxElement::new(
        TsMuxConfig::new().add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video()),
    )?;

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", src);
    let convert = pipeline.add_filter("convert", convert);
    let encoder = pipeline.add_filter("encoder", encoder);
    let mux = pipeline.add_muxer("tsmux", mux);
    let sink = pipeline.add_element("hlssink", Snk(HlsSink::new(config)?));
    pipeline.link(src, convert)?;
    pipeline.link(convert, encoder)?;
    // The muxer's pads are named after its tracks.
    pipeline.link_pads(encoder, "src", mux, "video_0")?;
    pipeline.link(mux, sink)?;

    println!("Encoding {SECONDS} s of test pattern...\n");
    pipeline.run().await?;

    let playlist_path = output_dir.join("playlist.m3u8");
    println!("=== Generated Playlist ===\n");
    println!("{}", std::fs::read_to_string(&playlist_path)?);

    println!("=== Generated Files ===\n");
    let mut entries: Vec<_> = std::fs::read_dir(&output_dir)?.collect::<Result<_, _>>()?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        println!(
            "  {:30} {:>10} bytes",
            entry.file_name().to_string_lossy(),
            entry.metadata()?.len()
        );
    }

    println!("\n=== Master Playlist ===\n");
    println!("For adaptive bitrate, run one such pipeline per rendition, each into");
    println!("its own directory, and list them as variants on one of the sinks:\n");
    let variant = HlsVariant::new("720p", 2_500_000)
        .with_resolution(1280, 720)
        .with_codecs("avc1.64001f,mp4a.40.2");
    println!("  {variant:?}");
    println!("\n`HlsConfig::variants` writes them to master.m3u8 at end of stream.");

    println!("\nDone! Play with: ffplay {:?}", playlist_path);

    Ok(())
}
