//! Example 65: playing an HLS stream
//!
//! Opens an HLS playlist — a master playlist or a media playlist, live or on
//! demand — and demuxes it:
//!
//! ```text
//! HlsSrc → TsDemuxElement ─┬─ video → (counted)
//!                          └─ audio → (counted)
//! ```
//!
//! `HlsSrc` hands the pipeline one continuous MPEG-TS byte stream, so the
//! graph behind it is the one a `.ts` file plays through. This example stops
//! at the demuxer and reports what came out — access units per pad,
//! keyframes, discontinuities, the download rate and, for a live stream
//! whose playlist carries date-times, how far behind the encoder it is. Put
//! `H264Decoder` and `AacDecoder::adts()` behind the two pads to decode.
//!
//! The graph is built programmatically: a demuxer has pads, and the
//! pipeline-string grammar is a linear chain.
//!
//! # Run
//!
//! ```bash
//! cargo run --example 65_hls_play --features hls -- <playlist-url> [seconds] [variant]
//! ```
//!
//! `seconds` (default 15) is how long to play a live stream before stopping;
//! an on-demand one also ends when it ends. `variant` is `best` (default),
//! `lowest`, a height such as `720`, a bandwidth such as `3000k`, or a
//! variant's name.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use parallax::control::Controllable;
use parallax::element::{ConsumeContext, Sink};
use parallax::elements::TsDemuxElement;
use parallax::elements::streaming::m3u8::Container;
use parallax::elements::streaming::{AudioSelect, HlsSrc, HlsSrcConfig, VariantSelect};
use parallax::error::Result;
use parallax::pipeline::bus::MessageKind;
use parallax::pipeline::{Executor, Pipeline};

/// What reached one pad.
#[derive(Default)]
struct Tally {
    units: AtomicU64,
    bytes: AtomicU64,
    keyframes: AtomicU64,
    discontinuities: AtomicU64,
    /// First and last timestamp seen, in nanoseconds.
    first_pts: AtomicU64,
    last_pts: AtomicU64,
}

struct Counter(Arc<Tally>);

impl Sink for Counter {
    fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
        let tally = &self.0;
        let meta = ctx.metadata();
        if tally.units.fetch_add(1, Ordering::Relaxed) == 0 {
            tally.first_pts.store(meta.pts.nanos(), Ordering::Relaxed);
        }
        tally.last_pts.store(meta.pts.nanos(), Ordering::Relaxed);
        tally
            .bytes
            .fetch_add(ctx.input().len() as u64, Ordering::Relaxed);
        if meta.is_keyframe() {
            tally.keyframes.fetch_add(1, Ordering::Relaxed);
        }
        if meta.is_discont() {
            tally.discontinuities.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }
}

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let Some(url) = args.next() else {
        eprintln!("usage: 65_hls_play <playlist-url> [seconds] [variant]");
        std::process::exit(2);
    };
    let seconds: u64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(15);
    // The same reading as `hlssrc variant=…`: `best`, `lowest`, a height
    // (`720`, `720p`), a bandwidth (`3000k`), or a variant's name.
    let variant: VariantSelect = match args.next() {
        Some(text) => text.parse().unwrap_or_default(),
        None => VariantSelect::Best,
    };

    // Opening fetches the playlists and picks the variant: anything that
    // cannot be played fails here, before there is a pipeline.
    // A variant whose sound is in a separate rendition gets it: the TS
    // demuxer below reads the second stream the source then emits.
    let config = HlsSrcConfig::default()
        .with_variant(variant)
        .with_audio(AudioSelect::Auto);
    let src = HlsSrc::open(url, config).await?;
    let stats = src.control();

    println!("=== HLS ===\n");
    println!("{}", if stats.is_live() { "live" } else { "on demand" });
    for v in stats.variants() {
        let size = v
            .resolution
            .map_or("audio".to_string(), |(w, h)| format!("{w}x{h}"));
        println!(
            "  {} {:<20} {:>9} {:>6} kbit/s  {}",
            if v.selected { "▶" } else { " " },
            v.name,
            size,
            v.bandwidth / 1000,
            v.codecs.join(",")
        );
    }
    println!();

    let (video, audio) = (Arc::new(Tally::default()), Arc::new(Tally::default()));
    let mut pipeline = Pipeline::new();
    // The playlist says what its segments are, and that is which demuxer
    // goes behind the source: the bytes mean nothing to the other one.
    let container = src.container();
    let hls = pipeline.add_async_source("hls", src);
    let demux = match container {
        Container::MpegTs => pipeline.add_demuxer("demux", TsDemuxElement::new()),
        #[cfg(feature = "mp4-demux")]
        Container::FragmentedMp4 => {
            pipeline.add_demuxer("demux", parallax::elements::FMp4Demux::new())
        }
        #[cfg(not(feature = "mp4-demux"))]
        Container::FragmentedMp4 => {
            return Err(
                "this presentation is fragmented MP4: build with --features mp4-demux".into(),
            );
        }
    };
    let video_sink = pipeline.add_sink("video", Counter(video.clone()));
    let audio_sink = pipeline.add_sink("audio", Counter(audio.clone()));
    pipeline.link(hls, demux)?;
    pipeline.link_pads(demux, "video", video_sink, "sink")?;
    pipeline.link_pads(demux, "audio", audio_sink, "sink")?;

    let mut handle = Executor::new().start(&mut pipeline)?;
    let mut bus = handle.take_bus().expect("a bus");
    let stopper = handle.stopper();
    let run = tokio::spawn(handle.wait());

    // A line a second until the time is up or the stream ends.
    for second in 1..=seconds {
        tokio::time::sleep(Duration::from_secs(1)).await;
        while let Some(message) = bus.poll() {
            match message.kind {
                MessageKind::Warning { warning, .. } => println!("  ! {warning}"),
                MessageKind::Error { error, .. } => println!("  ✗ {error}"),
                MessageKind::Tag { tags } => println!("  · {tags}"),
                _ => {}
            }
        }
        let latency = stats.live_latency().map_or(String::new(), |l| {
            format!("  {:.1} s behind live", l.as_secs_f64())
        });
        println!(
            "{second:>3} s  segment {:>8}  {:>6} video  {:>6} audio  {:>7.0} kbit/s{latency}",
            stats.media_sequence().map_or("-".into(), |s| s.to_string()),
            video.units.load(Ordering::Relaxed),
            audio.units.load(Ordering::Relaxed),
            stats.bits_per_second() / 1000.0,
        );
        if run.is_finished() {
            break;
        }
    }
    stopper.stop();
    run.await??;

    println!("\n=== Result ===\n");
    for (name, tally) in [("video", &video), ("audio", &audio)] {
        let units = tally.units.load(Ordering::Relaxed);
        let span = tally
            .last_pts
            .load(Ordering::Relaxed)
            .saturating_sub(tally.first_pts.load(Ordering::Relaxed));
        println!(
            "{name}: {units} access units, {} keyframes, {} KiB, {:.2} s of timestamps, {} discontinuities",
            tally.keyframes.load(Ordering::Relaxed),
            tally.bytes.load(Ordering::Relaxed) / 1024,
            span as f64 / 1e9,
            tally.discontinuities.load(Ordering::Relaxed),
        );
    }
    println!(
        "segments: {} fetched, {} skipped, {} retried; {} playlist reloads; {} KiB",
        stats.segments_fetched(),
        stats.segments_skipped(),
        stats.segments_retried(),
        stats.reloads(),
        stats.bytes() / 1024,
    );
    if video.units.load(Ordering::Relaxed) == 0 && audio.units.load(Ordering::Relaxed) == 0 {
        return Err("nothing was demuxed".into());
    }
    Ok(())
}
