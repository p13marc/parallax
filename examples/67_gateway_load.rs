//! # Does the gateway keep up?
//!
//! `66_camera_gateway` needs cameras, a router and somebody watching. This is
//! its branch — decode, scale, encode — fed from memory at a camera's pace,
//! so the one question it answers has nothing else in it: **given this
//! picture size and rate, does a branch keep up, and what does it cost?**
//!
//! A clip is encoded once up front (that is the "camera"), then replayed in
//! a loop into each branch at exactly the frame rate. A branch that cannot
//! keep up falls behind its feeder; how far behind is the answer.
//!
//! ```sh
//! # one 1080p60 camera, scaled to 720p
//! cargo run --release --example 67_gateway_load --features h264
//!
//! # four of them to 360p, 30 a second each
//! cargo run --release --example 67_gateway_load --features h264 -- \
//!     --branches 4 --fps 30 --height 360
//!
//! # no scaling, and an encoder that may use four threads
//! cargo run --release --example 67_gateway_load --features h264 -- \
//!     --height 1080 --encoder-threads 4
//! ```
//!
//! Add `simd-colorspace` to the features when a conversion is in the path;
//! this one has none. Numbers from a laptop on battery are not numbers.

use std::time::{Duration, Instant};

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::clock::ClockTime;
use parallax::element::Transform;
use parallax::elements::transform::VideoScale;
use parallax::elements::{
    AppSrc, AppSrcHandle, H264Decoder, H264Encoder, H264EncoderConfig, NullSink,
};
use parallax::error::Result;
use parallax::format::PixelFormat;
use parallax::memory::SharedArena;
use parallax::metadata::Metadata;
use parallax::pipeline::{ExecutorConfig, Pipeline};

struct Options {
    width: u32,
    height: u32,
    fps: u32,
    max_height: u32,
    bitrate: u32,
    encoder_threads: u32,
    branches: usize,
    seconds: u64,
}

const USAGE: &str = "usage: 67_gateway_load [--size <W>x<H>] [--fps <rate>] [--height <rows>] \
[--bitrate <bits/s>] [--encoder-threads <n>] [--branches <n>] [--seconds <n>]";

fn options() -> std::result::Result<Options, String> {
    let mut options = Options {
        width: 1920,
        height: 1080,
        fps: 60,
        max_height: 720,
        bitrate: 4_000_000,
        encoder_threads: 1,
        branches: 1,
        seconds: 10,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut number = |what: &str| -> std::result::Result<u32, String> {
            args.next()
                .ok_or(format!("{what} needs a value"))?
                .parse()
                .map_err(|e| format!("{what}: {e}"))
        };
        match arg.as_str() {
            "--fps" => options.fps = number("--fps")?,
            "--height" => options.max_height = number("--height")?,
            "--bitrate" => options.bitrate = number("--bitrate")?,
            "--encoder-threads" => options.encoder_threads = number("--encoder-threads")?,
            "--branches" => options.branches = number("--branches")? as usize,
            "--seconds" => options.seconds = u64::from(number("--seconds")?),
            "--size" => {
                let size = args.next().ok_or("--size needs a value")?;
                let (w, h) = size.split_once('x').ok_or("--size: expected <W>x<H>")?;
                options.width = w.parse().map_err(|e| format!("--size: {e}"))?;
                options.height = h.parse().map_err(|e| format!("--size: {e}"))?;
            }
            other => return Err(format!("unknown argument {other:?}\n{USAGE}")),
        }
    }
    if options.fps == 0 || options.branches == 0 || options.seconds == 0 {
        return Err(format!(
            "--fps, --branches and --seconds must be at least 1\n{USAGE}"
        ));
    }
    if !options.width.is_multiple_of(2)
        || !options.height.is_multiple_of(2)
        || options.width == 0
        || options.height == 0
    {
        return Err("--size: both sides must be even and non-zero".into());
    }
    Ok(options)
}

/// The same picture `benches/media_path.rs` times the stages on (its
/// `gateway::raw_frame`): keep the two alike, or they stop answering one
/// question. Frame `i` of a clip an encoder has to work for: a textured background
/// that pans, and a block that crosses it.
fn raw_frame(arena: &SharedArena, width: u32, height: u32, i: usize) -> Buffer {
    arena.reclaim();
    let (w, h) = (width as usize, height as usize);
    let size = w * h * 3 / 2;
    let mut slot = arena.acquire().expect("clip arena slot");
    let (luma, chroma) = slot.data_mut()[..size].split_at_mut(w * h);
    let block = (i * 12) % w.saturating_sub(160).max(1);
    for (y, row) in luma.chunks_exact_mut(w).enumerate() {
        for (x, value) in row.iter_mut().enumerate() {
            let texture = ((x + i * 3) / 8 + y / 8) * 37 % 64;
            let inside = (block..block + 160).contains(&x) && (h / 3..h / 3 + 160).contains(&y);
            *value = if inside { 220 } else { 64 + texture as u8 };
        }
    }
    for (n, value) in chroma.iter_mut().enumerate() {
        *value = 96 + (n / (w / 2).max(1) % 64) as u8;
    }
    let mut metadata = Metadata::new();
    metadata.set_video_dims(width, height, PixelFormat::I420);
    Buffer::new(MemoryHandle::with_len(slot, size), metadata)
}

/// Two seconds of the clip as H.264 access units, opening with a keyframe —
/// so it loops: every lap starts where a decoder can.
fn camera_clip(options: &Options) -> Result<Vec<Vec<u8>>> {
    let frames = options.fps as usize * 2;
    let arena = SharedArena::new(options.width as usize * options.height as usize * 3 / 2, 2)?;
    let mut encoder = H264Encoder::new(
        H264EncoderConfig::low_latency()
            .frame_rate(options.fps as f32)
            .bitrate(8_000_000)
            .keyframe_interval(frames as u32)
            .threads(4),
    )?;
    let mut clip = Vec::with_capacity(frames);
    for i in 0..frames {
        if let Some(unit) = encoder
            .transform(raw_frame(&arena, options.width, options.height, i))?
            .into_single()
        {
            clip.push(unit.as_bytes().to_vec());
        }
    }
    Ok(clip)
}

/// What one branch's feeder saw.
struct Fed {
    pushed: u64,
    /// The furthest a frame left behind its due time: how far the branch
    /// made its camera wait.
    worst_late: Duration,
    /// How late the last frame left. Near zero for a branch that keeps up;
    /// growing with the run for one that does not.
    last_late: Duration,
}

/// Push the clip, looped, one access unit per frame period.
async fn feed(
    source: AppSrcHandle,
    clip: std::sync::Arc<Vec<Vec<u8>>>,
    fps: u32,
    seconds: u64,
) -> Result<Fed> {
    // One slot per unit of the clip, filled once; every push is a clone of a
    // handle. More slots than the pipeline can hold at once would be needed
    // if each push took a fresh one — and a feeder short of slots stalls in a
    // way that reads as the pipeline's.
    let largest = clip.iter().map(Vec::len).max().unwrap_or(1);
    let arena = SharedArena::new(largest, clip.len())?;
    let units: Vec<MemoryHandle> = clip
        .iter()
        .map(|unit| {
            let mut slot = arena.acquire().expect("one slot per unit");
            slot.data_mut()[..unit.len()].copy_from_slice(unit);
            MemoryHandle::with_len(slot, unit.len())
        })
        .collect();

    let period = Duration::from_secs(1) / fps;
    let total = u64::from(fps) * seconds;
    let started = Instant::now();
    let mut fed = Fed {
        pushed: 0,
        worst_late: Duration::ZERO,
        last_late: Duration::ZERO,
    };
    for n in 0..total {
        let due = started + period * n as u32;
        tokio::time::sleep_until(due.into()).await;
        let mut metadata = Metadata::new();
        metadata.pts = ClockTime::from_nanos(n * 1_000_000_000 / u64::from(fps));
        let unit = units[n as usize % units.len()].clone();
        // Waits when the branch is full: a camera's frames back up behind a
        // gateway that is slow, and that wait is what is being measured.
        source.push_buffer(Buffer::new(unit, metadata)).await?;
        fed.last_late = due.elapsed();
        fed.worst_late = fed.worst_late.max(fed.last_late);
        fed.pushed += 1;
    }
    source.end_stream();
    Ok(fed)
}

/// Seconds of CPU this process has used, user and system.
fn cpu_seconds() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    // Past the command name, which may itself hold spaces and brackets.
    let fields: Vec<&str> = stat
        .rsplit(')')
        .next()
        .unwrap_or("")
        .split_whitespace()
        .collect();
    let ticks = |n: usize| {
        fields
            .get(n)
            .and_then(|f| f.parse::<f64>().ok())
            .unwrap_or(0.0)
    };
    // USER_HZ is 100 on every Linux this runs on.
    (ticks(11) + ticks(12)) / 100.0
}

#[tokio::main]
async fn main() -> Result<()> {
    let options = match options() {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(2);
        }
    };

    eprintln!(
        "encoding two seconds of {}x{} at {} fps to play the camera...",
        options.width, options.height, options.fps
    );
    let clip = std::sync::Arc::new(camera_clip(&options)?);

    let mut handles = Vec::new();
    let mut feeders = Vec::new();
    let mut stats = Vec::new();
    let cpu_before = cpu_seconds();
    let started = Instant::now();
    for _ in 0..options.branches {
        let source = AppSrc::with_max_buffers(4);
        let feeder = source.handle();
        let scale = VideoScale::new();
        scale.control().set_max_height(options.max_height);
        let encoder = H264Encoder::new(
            H264EncoderConfig::low_latency()
                .frame_rate(options.fps as f32)
                .bitrate(options.bitrate)
                .keyframe_interval(options.fps * 2)
                .threads(options.encoder_threads),
        )?;
        stats.push(encoder.stats());

        let mut pipeline = Pipeline::new();
        let src = pipeline.add_source_with_arena("camera", source, SharedArena::new(64, 4)?);
        let dec = pipeline.add_transform("decode", H264Decoder::new()?);
        let scale = pipeline.add_transform("scale", scale);
        let enc = pipeline.add_transform("encode", encoder);
        let sink = pipeline.add_sink("out", NullSink::new());
        pipeline.link(src, dec)?;
        pipeline.link(dec, scale)?;
        pipeline.link(scale, enc)?;
        pipeline.link(enc, sink)?;

        // The preset the gateway runs its branches under.
        let executor = parallax::pipeline::Executor::with_config(ExecutorConfig::live_video());
        handles.push(executor.start(&mut pipeline)?);
        feeders.push(tokio::spawn(feed(
            feeder,
            clip.clone(),
            options.fps,
            options.seconds,
        )));
    }

    let mut fed = Vec::new();
    for feeder in feeders {
        fed.push(feeder.await.expect("feeder task")?);
    }
    for handle in handles {
        handle.wait().await?;
    }
    let wall = started.elapsed().as_secs_f64();
    let cores = (cpu_seconds() - cpu_before) / wall;

    let period = Duration::from_secs(1) / options.fps;
    let mut kept_up = true;
    for (n, (fed, stats)) in fed.iter().zip(&stats).enumerate() {
        // Two frame periods of slack on the last frame: scheduling, not falling
        // behind. More than that at the end of the run is a branch that was
        // still losing ground when it stopped.
        let ok = fed.last_late <= period * 2
            && stats.frames_encoded() + stats.frames_dropped_by_rc() == fed.pushed;
        kept_up &= ok;
        println!(
            "branch {n}: {} in, {} out, latest {:.0} ms behind (worst {:.0} ms) — {}",
            fed.pushed,
            stats.frames_encoded(),
            fed.last_late.as_secs_f64() * 1e3,
            fed.worst_late.as_secs_f64() * 1e3,
            if ok { "kept up" } else { "FELL BEHIND" },
        );
    }
    println!(
        "{} branch(es) of {}x{} at {} fps to {} rows, {} encoder thread(s): {:.2} cores over {:.1} s — {}",
        options.branches,
        options.width,
        options.height,
        options.fps,
        options.max_height.min(options.height),
        options.encoder_threads.max(1),
        cores,
        wall,
        if kept_up { "kept up" } else { "FELL BEHIND" },
    );
    std::process::exit(if kept_up { 0 } else { 1 });
}
