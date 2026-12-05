//! Example 26: DASH Output
//!
//! A real DASH encode: test pattern → H.264 → fragmented MP4 → segments and
//! a manifest.
//!
//! ```text
//! videotestsrc → videoconvert → H264Encoder → FMp4Mux → DashSink
//! ```
//!
//! # What This Example Shows
//!
//! 1. Building the pipeline programmatically (a muxer has pads, which the
//!    pipeline-string grammar cannot express)
//! 2. What `FMp4Mux` hands `DashSink`: first an **init segment** (`ftyp` +
//!    `moov`, flagged `HEADER`), which the sink writes once as `init.mp4`,
//!    then a **fragment** (`moof` + `mdat`) per keyframe, each flagged
//!    `SYNC_POINT`
//! 3. How a segment boundary is chosen: the sink starts a new segment on a
//!    `SYNC_POINT` buffer once the current one is long enough, so with a GOP
//!    of a second and a two-second target every segment is two fragments
//! 4. The manifest and the files it names
//!
//! # Output Structure
//!
//! ```text
//! /tmp/dash_example/
//! ├── manifest.mpd       # MPD manifest
//! ├── init.mp4           # Initialization segment
//! ├── chunk_000001.m4s   # Media segment
//! ├── chunk_000002.m4s
//! └── ...
//! ```
//!
//! # Run
//!
//! ```bash
//! cargo run --example 26_dash_output --features h264,mp4-demux
//! ```
//!
//! Then play with:
//! ```bash
//! ffplay /tmp/dash_example/manifest.mpd
//! # or, without the manifest: the init segment and the segments, end to end
//! cat /tmp/dash_example/init.mp4 /tmp/dash_example/chunk_*.m4s | ffplay -
//! ```

use std::path::PathBuf;

use parallax::converters::PixelFormat;
use parallax::element::Snk;
use parallax::elements::VideoTestSrc;
use parallax::elements::codec::{H264Encoder, H264EncoderConfig};
use parallax::elements::mux::FMp4Mux;
use parallax::elements::streaming::{DashAdaptationSet, DashConfig, DashRepresentation, DashSink};
use parallax::elements::transform::VideoConvertElement;
use parallax::pipeline::Pipeline;

const FPS: u32 = 30;
const SECONDS: u64 = 10;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== DASH Output Example ===\n");

    let output_dir = PathBuf::from("/tmp/dash_example");
    if output_dir.exists() {
        std::fs::remove_dir_all(&output_dir)?;
    }
    std::fs::create_dir_all(&output_dir)?;

    let config = DashConfig {
        output_dir: output_dir.clone(),
        segment_duration: 2.0,
        segment_window: 0, // VOD: keep every segment
        adaptation_sets: vec![
            // openh264 writes Constrained Baseline; level 3.0 covers 640x360
            // at 30 fps.
            DashAdaptationSet::video(0, "avc1.42c01e").with_representation(
                DashRepresentation::video("360p", 1_500_000, 640, 360)
                    .with_frame_rate(&format!("{FPS}/1")),
            ),
        ],
        ..DashConfig::default()
    };

    println!("DASH Configuration:");
    println!("  Segment duration: {}s", config.segment_duration);
    println!(
        "  Output: {:?}",
        config.output_dir.join(&config.manifest_name)
    );
    println!();

    // The source draws RGB and the encoder takes planar YUV.
    let src = VideoTestSrc::new()
        .with_resolution(640, 360)
        .with_framerate(FPS, 1)
        .with_num_frames(SECONDS * u64::from(FPS));
    let convert = VideoConvertElement::new().with_output_format(PixelFormat::I420);

    // One keyframe a second: the muxer ends a fragment at each, and the
    // sink cuts a segment at the first fragment past its target.
    let mut encoder_config = H264EncoderConfig::new()
        .bitrate(1_500_000)
        .keyframe_interval(FPS);
    // Only the periodic keyframes, so the segment lengths below are exact.
    encoder_config.scene_change_detect = false;
    let encoder = H264Encoder::new(encoder_config)?;

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", src);
    let convert = pipeline.add_filter("convert", convert);
    let encoder = pipeline.add_filter("encoder", encoder);
    let mux = pipeline.add_muxer("fmp4mux", FMp4Mux::new().with_video());
    let sink = pipeline.add_element("dashsink", Snk(DashSink::new(config)?));
    pipeline.link(src, convert)?;
    pipeline.link(convert, encoder)?;
    // The muxer's pads are named after its tracks, as TsMuxElement's are.
    pipeline.link_pads(encoder, "src", mux, "video_0")?;
    pipeline.link(mux, sink)?;

    println!("Encoding {SECONDS} s of test pattern...\n");
    pipeline.run().await?;

    let manifest_path = output_dir.join("manifest.mpd");
    println!("=== Generated MPD Manifest ===\n");
    println!("{}", std::fs::read_to_string(&manifest_path)?);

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

    println!("\n=== Audio ===\n");
    println!("Declare an AAC track and link an encoder to its pad:");
    println!();
    println!("    FMp4Mux::new().with_video().with_audio(None)  // ADTS: AacEncoder::adts()");
    println!("    pipeline.link_pads(aac, \"src\", mux, \"audio_0\")?;");
    println!();
    println!("Raw AAC (AacEncoder::new) states nothing about itself, so it needs");
    println!("with_audio(Some(config)).");

    println!("\nDone! Play with: ffplay {}", manifest_path.display());

    Ok(())
}
