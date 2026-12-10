//! MPEG-TS across a machine boundary, engine to engine.
//!
//! The `@media` plane carries bare access units, which is what a browser
//! wants. Between two parallax processes there is another choice: mux on one
//! side, publish the transport stream on the parallax plane, demux on the
//! other —
//!
//! ```text
//! encoder ─▶ tsmux ─▶ zenohsink  ══ zenoh ══▶  zenohsrc ─▶ tsdemux ─▶ decoder
//! ```
//!
//! — and one key then carries a whole programme (video, sound, data) with the
//! container's own timestamps. This runs that pair over a private link and
//! holds it to three things: every picture arrives, at the size it was sent,
//! with the time it was given.

#![cfg(all(feature = "zenoh", feature = "mpeg-ts", feature = "h264"))]

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use parallax::converters::PixelFormat;
use parallax::elements::codec::{H264Decoder, H264Encoder, H264EncoderConfig};
use parallax::elements::mux::{TsMuxConfig, TsMuxElement, TsMuxStreamType, TsMuxTrack};
use parallax::elements::transform::VideoConvertElement;
use parallax::elements::{AppSink, AsyncVideoTestSrc, Pulled, TsDemuxElement, ZenohSink, ZenohSrc};
use parallax::memory::SharedArena;
use parallax::pipeline::{EndReason, Pipeline};

const FPS: u32 = 30;
const FRAMES: u64 = 90;

/// A listening session and one connected to it over a private unix socket,
/// with scouting off so nothing else on the machine joins in.
async fn session_pair() -> (zenoh::Session, zenoh::Session) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "parallax-zenoh-ts-{}-{}.sock",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_file(&path);
    let endpoint = format!("unixsock-stream/{}", path.display());

    let quiet = |mut config: zenoh::Config, role: &str| {
        config
            .insert_json5("scouting/multicast/enabled", "false")
            .unwrap();
        config
            .insert_json5("scouting/gossip/enabled", "false")
            .unwrap();
        config
            .insert_json5(&format!("{role}/endpoints"), &format!("[\"{endpoint}\"]"))
            .unwrap();
        config
    };

    let publisher = zenoh::open(quiet(
        parallax::elements::network::session_config().unwrap(),
        "listen",
    ))
    .await
    .expect("listening session");
    let subscriber = zenoh::open(quiet(zenoh::Config::default(), "connect"))
        .await
        .expect("connecting session");
    // Both ends hold the connection; the name is no longer needed.
    let _ = std::fs::remove_file(&path);
    (publisher, subscriber)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_transport_stream_published_over_zenoh_demuxes_and_decodes_on_the_far_side() {
    let (publisher, subscriber) = session_pair().await;
    let key = format!("parallax-test/{}/programme/ts", std::process::id());

    // The far side first: a sample published before its subscriber exists is
    // gone, and this stream is finite.
    let source = ZenohSrc::with_session(subscriber, key.clone())
        .await
        .unwrap();
    let counters = source.control();
    let pictures = AppSink::with_max_buffers(8);
    let pull = pictures.handle();

    let mut consumer = Pipeline::new();
    let src = consumer.add_async_source("zenoh", source);
    let demux = consumer.add_demuxer("tsdemux", TsDemuxElement::new());
    let dec = consumer.add_transform("decode", H264Decoder::new().unwrap());
    let out = consumer.add_async_sink("pictures", pictures);
    consumer.link(src, demux).unwrap();
    consumer.link_pads(demux, "video", dec, "sink").unwrap();
    consumer.link(dec, out).unwrap();
    let consuming = consumer.start().unwrap();

    // The publisher's end of stream crosses too: nothing here stops the
    // consumer but the terminal sample. Pulled while the publisher runs —
    // pictures left in the sink would back the consumer up into its receive
    // queue, which drops rather than waits.
    let watching = tokio::spawn(async move {
        let mut seen = Vec::new();
        loop {
            match pull.pull_buffer().await {
                Pulled::Buffer(picture) => {
                    seen.push((picture.metadata().pts, picture.metadata().video_dims()))
                }
                Pulled::Flushing | Pulled::Empty => tokio::task::yield_now().await,
                Pulled::Ended(reason) => break (seen, reason),
            }
        }
    });

    // The near side.
    let mut sink = ZenohSink::with_session(publisher, key).await.unwrap();
    sink.ensure_publisher().await.unwrap();
    // Declarations travel the link in order, but not instantly.
    tokio::time::sleep(Duration::from_millis(500)).await;

    let mut encoder_config = H264EncoderConfig::new().keyframe_interval(FPS);
    encoder_config.scene_change_detect = false;

    let mut producer = Pipeline::new();
    // Paced like a camera. A receiver cannot push back on a publisher —
    // its samples arrive on zenoh's thread, and what the pipeline has not
    // taken is dropped oldest-first — so a stream sent faster than it plays
    // is a stream with holes, here as anywhere.
    let src = producer.add_async_source_with_arena(
        "pattern",
        AsyncVideoTestSrc::new()
            .with_resolution(320, 240)
            .with_framerate(FPS, 1)
            .with_num_frames(FRAMES)
            .live(true),
        SharedArena::new(320 * 240 * 3, 16).unwrap(),
    );
    let convert = producer.add_transform(
        "convert",
        VideoConvertElement::new().with_output_format(PixelFormat::I420),
    );
    let enc = producer.add_transform("encode", H264Encoder::new(encoder_config).unwrap());
    let mux = producer.add_muxer(
        "tsmux",
        TsMuxElement::new(
            TsMuxConfig::new().add_track(TsMuxTrack::new(0x100, TsMuxStreamType::H264).video()),
        )
        .unwrap(),
    );
    let out = producer.add_async_sink("zenoh", sink);
    producer.link(src, convert).unwrap();
    producer.link(convert, enc).unwrap();
    producer.link(enc, mux).unwrap();
    producer.link(mux, out).unwrap();
    producer.run().await.expect("the publisher runs to its end");

    let (seen, reason) = tokio::time::timeout(Duration::from_secs(30), watching)
        .await
        .expect("the consumer ends when the publisher does")
        .unwrap();
    consuming.wait().await.unwrap();
    assert!(matches!(reason, EndReason::Eos), "{reason:?}");

    assert_eq!(counters.dropped_queue(), 0, "the consumer kept up");
    assert_eq!(
        counters.lost_wire(),
        0,
        "nothing was lost on a private link"
    );
    assert_eq!(seen.len(), FRAMES as usize, "every picture");
    for (_, dims) in &seen {
        assert_eq!(*dims, Some((320, 240)));
    }

    // The times it was given: a transport stream counts in 90 kHz ticks, so a
    // thirtieth of a second survives to within one of them.
    let tick = 1_000_000_000 / 90_000 + 1;
    let frame = 1_000_000_000 / u64::from(FPS);
    let first = seen[0].0.nanos();
    for (n, (pts, _)) in seen.iter().enumerate() {
        let expected = first + n as u64 * frame;
        assert!(
            pts.nanos().abs_diff(expected) <= tick,
            "picture {n}: {} ns, expected {expected}",
            pts.nanos()
        );
    }
}
