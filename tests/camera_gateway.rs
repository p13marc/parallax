//! The camera gateway's graph, without cameras.
//!
//! `examples/66_camera_gateway.rs` takes several RTSP cameras, decodes them,
//! thins and scales them, re-encodes, and publishes each on its own `@media`
//! key — encoding only the ones somebody is watching. Everything in that graph
//! after the decoder is exercised here, with a test pattern standing where the
//! decoded camera would be:
//!
//! ```text
//! videotestsrc ─▶ videoconvert ─▶ valve ─▶ throttle ─▶ videoscale ─▶ h264enc ─▶ zenohsink (@media)
//!                                  ▲                                              │
//!                                  └────────── open while watched ◀───────────────┘
//! ```
//!
//! The consumer is a bare zenoh subscriber, not a `ZenohSrc`: what it sees is
//! what a browser sees — payload bytes and a CBOR attachment.

#![cfg(all(feature = "zenoh-unstable", feature = "h264"))]

#[cfg(feature = "rtsp")]
mod support;

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parallax::codec::annexb;
use parallax::converters::PixelFormat;
use parallax::elements::transform::VideoConvertElement;
use parallax::elements::{
    AsyncVideoTestSrc, H264Encoder, H264EncoderConfig, Throttle, Valve, ValveControl, VideoScale,
    ZenohSink, ZenohSinkHandle,
};
use parallax::memory::SharedArena;
use parallax::pipeline::{ExecutorConfig, Pipeline};
use parallax::wire::FrameMeta;

/// A listening session and one connected to it over a private unix socket,
/// with scouting off so nothing else on the machine joins in.
async fn session_pair() -> (zenoh::Session, zenoh::Session) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "parallax-gateway-{}-{}.sock",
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
    (publisher, subscriber)
}

/// One camera's worth of the gateway, and the handles that steer it.
struct Branch {
    key: String,
    valve: ValveControl,
    sink: ZenohSinkHandle,
    encoded: parallax::elements::EncoderStatsHandle,
}

async fn add_branch(pipeline: &mut Pipeline, session: &zenoh::Session, index: usize) -> Branch {
    let key = format!(
        "gateway/v1/h-{:012x}/@media/parallax/cam{index}/video/h264/low",
        std::process::id()
    );

    // The pattern is drawn in RGB; the converter makes it the I420 a decoder
    // would have handed over.
    let source = AsyncVideoTestSrc::new()
        .with_resolution(320, 240)
        .with_framerate(30, 1)
        .live(true);

    // Shut until somebody watches.
    let valve = Valve::with_state(false);
    let valve_control = valve.control();

    let scale = VideoScale::new();
    scale.control().set_max_height(120);

    let encoder = H264Encoder::new(
        H264EncoderConfig::low_latency()
            .bitrate(300_000)
            .keyframe_interval(30),
    )
    .unwrap();
    let encoded = encoder.stats();

    let mut sink = ZenohSink::media_with_session(session.clone(), key.clone())
        .await
        .unwrap();
    // Behind a closed valve the sink sees no buffer, so the publisher that
    // would notice a viewer has to exist before the first one.
    sink.ensure_publisher().await.unwrap();
    let sink_control = sink.control();

    let n = |what: &str| format!("{what}{index}");
    let src = pipeline.add_async_source_with_arena(
        n("camera"),
        source,
        SharedArena::new(320 * 240 * 3, 16).unwrap(),
    );
    let decoded = pipeline.add_transform(
        n("decoded"),
        VideoConvertElement::new().with_output_format(PixelFormat::I420),
    );
    let gate = pipeline.add_transform(n("valve"), valve);
    let scale = pipeline.add_transform(n("scale"), scale);
    let thin = pipeline.add_transform(n("throttle"), Throttle::rate(10.0));
    let enc = pipeline.add_transform(n("encode"), encoder);
    let out = pipeline.add_async_sink(n("publish"), sink);
    pipeline.link(src, decoded).unwrap();
    pipeline.link(decoded, gate).unwrap();
    // Thin first: a frame the throttle drops is one nobody had to scale.
    pipeline.link(gate, thin).unwrap();
    pipeline.link(thin, scale).unwrap();
    pipeline.link(scale, enc).unwrap();
    pipeline.link(enc, out).unwrap();

    Branch {
        key,
        valve: valve_control,
        sink: sink_control,
        encoded,
    }
}

/// What one sample looked like from the far side.
struct Seen {
    at: Instant,
    meta: Option<FrameMeta>,
    payload: Vec<u8>,
}

async fn until(what: &str, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !condition() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn only_the_watched_camera_is_encoded_and_it_arrives_scaled_and_thinned() {
    let (publisher, subscriber) = session_pair().await;

    let mut pipeline = Pipeline::new();
    let watched = add_branch(&mut pipeline, &publisher, 0).await;
    let ignored = add_branch(&mut pipeline, &publisher, 1).await;

    let gates = [
        watched.sink.open_valve_while_watched(watched.valve.clone()),
        ignored.sink.open_valve_while_watched(ignored.valve.clone()),
    ];

    let handle = pipeline
        .start_with_config(ExecutorConfig::live_video())
        .unwrap();

    // Nobody is watching: both sources run, neither encoder is fed.
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(!watched.sink.has_viewers());
    assert_eq!(watched.sink.samples_offered(), 0);
    assert_eq!(ignored.sink.samples_offered(), 0);
    assert!(
        watched.valve.stats().dropped > 0,
        "the source runs whether or not anyone watches"
    );

    // A viewer arrives on camera 0 only.
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let viewer = subscriber
        .declare_subscriber(watched.key.clone())
        .callback(move |sample| {
            let _ = tx.send(Seen {
                at: Instant::now(),
                meta: sample
                    .attachment()
                    .and_then(|a| FrameMeta::from_cbor(&a.to_bytes())),
                payload: sample.payload().to_bytes().into_owned(),
            });
        })
        .await
        .unwrap();

    let mut seen = Vec::new();
    while seen.len() < 25 {
        let sample = tokio::time::timeout(Duration::from_secs(10), rx.recv())
            .await
            .expect("a sample within 10 s of subscribing")
            .unwrap();
        seen.push(sample);
    }

    // A decoder can start on the first thing that arrived.
    let first = &seen[0];
    let meta = first.meta.as_ref().expect("a FrameMeta attachment");
    assert!(
        meta.keyframe,
        "the first sample a viewer gets is a keyframe"
    );
    assert!(annexb::has_idr(&first.payload));
    let (sps, pps) = annexb::extract_param_sets(&first.payload);
    assert!(sps.is_some() && pps.is_some(), "parameter sets in band");

    // Scaled: 320x240 fitted within 120 rows.
    for sample in &seen {
        let meta = sample.meta.as_ref().unwrap();
        assert_eq!((meta.width, meta.height), (160, 120));
    }

    // In order. Not gap-free: the plane drops under congestion by contract,
    // and a loaded runner is allowed to make it.
    for pair in seen.windows(2) {
        assert!(pair[1].meta.as_ref().unwrap().sequence > pair[0].meta.as_ref().unwrap().sequence);
    }

    // Thinned: a 30 fps source through a 10 fps throttle. Wall time between
    // arrivals is noisy on a loaded runner, so the bound is loose — but 24
    // intervals at 30 fps would take 0.8 s, and at 10 fps they take 2.4.
    let span = seen.last().unwrap().at - seen[0].at;
    assert!(
        span > Duration::from_millis(1600),
        "25 samples arrived in {span:?}: the throttle is not thinning"
    );
    // The PTS step is judged per published sample and by its median: a
    // sample the plane dropped doubles the step either side of it, and a
    // source frame that came late makes the throttle pass the next one, a
    // third of a step on. Either moved the mean out of bounds on a loaded
    // runner (148 ms over 24 intervals) with the throttle doing its job.
    let mut steps = seen
        .windows(2)
        .map(|pair| {
            let (a, b) = (
                pair[0].meta.as_ref().unwrap(),
                pair[1].meta.as_ref().unwrap(),
            );
            (b.pts_ns.unwrap() - a.pts_ns.unwrap()) / (b.sequence - a.sequence)
        })
        .collect::<Vec<_>>();
    steps.sort_unstable();
    let step = steps[steps.len() / 2];
    assert!(
        (80_000_000..=140_000_000).contains(&step),
        "median PTS step {step} ns is not about a tenth of a second ({steps:?})"
    );

    // The other camera was never encoded.
    assert!(watched.valve.is_open());
    assert!(!ignored.valve.is_open());
    assert_eq!(ignored.sink.samples_offered(), 0);
    assert_eq!(ignored.encoded.frames_encoded(), 0);
    assert!(watched.encoded.frames_encoded() >= 25);

    // The viewer leaves, and the encoder goes idle again.
    drop(viewer);
    until("the valve to close behind the last viewer", || {
        !watched.valve.is_open()
    })
    .await;
    assert!(!watched.sink.has_viewers());
    tokio::time::sleep(Duration::from_millis(300)).await;
    let idle = watched.sink.samples_offered();
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(watched.sink.samples_offered(), idle);

    handle.stopper().stop();
    tokio::time::timeout(Duration::from_secs(10), handle.wait())
        .await
        .expect("the pipeline stops")
        .unwrap();

    // The sinks are gone, so their gate tasks end on their own.
    for gate in gates {
        tokio::time::timeout(Duration::from_secs(5), gate)
            .await
            .expect("the gate task ends with its sink")
            .unwrap();
    }
}

/// The front of the branch, which the test above replaces with a pattern: a
/// camera over RTSP, decoded, and only then scaled and re-encoded.
///
/// The fixture server streams three 64x64 frames and says goodbye, so the
/// viewer is in place before the pipeline starts — the valve opens at once —
/// and the run ends by itself.
#[cfg(feature = "rtsp")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_camera_over_rtsp_is_decoded_scaled_and_published() {
    use parallax::elements::{H264Decoder, RtspSrc, RtspTransport};
    use support::rtsp_server::{self, Behaviour};

    let (publisher, subscriber) = session_pair().await;
    let key = format!(
        "gateway/v1/h-{:012x}/@media/parallax/rtsp/video/h264/low",
        std::process::id()
    );

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let _viewer = subscriber
        .declare_subscriber(key.clone())
        .callback(move |sample| {
            let _ = tx.send((
                sample
                    .attachment()
                    .and_then(|a| FrameMeta::from_cbor(&a.to_bytes())),
                sample.payload().to_bytes().into_owned(),
            ));
        })
        .await
        .unwrap();

    let server = rtsp_server::start(Behaviour {
        packet_interval: Duration::from_millis(20),
        ..Behaviour::good()
    });
    let camera = RtspSrc::new(server.url())
        .with_transport(RtspTransport::TcpInterleaved)
        .video_only()
        .without_reconnect()
        .connect()
        .await
        .unwrap();

    let valve = Valve::with_state(false);
    let valve_control = valve.control();
    let scale = VideoScale::new();
    scale.control().set_max_height(32);
    let encoder = H264Encoder::new(H264EncoderConfig::low_latency()).unwrap();
    let encoded = encoder.stats();
    let mut sink = ZenohSink::media_with_session(publisher.clone(), key)
        .await
        .unwrap();
    sink.ensure_publisher().await.unwrap();
    let sink_control = sink.control();
    until("the publisher to see its viewer", || {
        sink_control.has_viewers()
    })
    .await;
    let gate = sink_control.open_valve_while_watched(valve_control.clone());
    until("the valve to open", || valve_control.is_open()).await;

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_async_source("rtsp", camera);
    let dec = pipeline.add_transform("decode", H264Decoder::new().unwrap());
    let valve = pipeline.add_transform("valve", valve);
    let scale = pipeline.add_transform("scale", scale);
    let enc = pipeline.add_transform("encode", encoder);
    let out = pipeline.add_async_sink("publish", sink);
    pipeline.link(src, dec).unwrap();
    pipeline.link(dec, valve).unwrap();
    pipeline.link(valve, scale).unwrap();
    pipeline.link(scale, enc).unwrap();
    pipeline.link(enc, out).unwrap();

    let handle = pipeline
        .start_with_config(ExecutorConfig::live_video())
        .unwrap();
    tokio::time::timeout(Duration::from_secs(20), handle.wait())
        .await
        .expect("the stream ends when the camera does")
        .unwrap();

    assert_eq!(encoded.frames_encoded(), 3, "every frame the camera sent");
    let mut seen = Vec::new();
    while seen.len() < 3 {
        let sample = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("three samples")
            .unwrap();
        seen.push(sample);
    }
    let (first_meta, first_payload) = &seen[0];
    assert!(first_meta.as_ref().unwrap().keyframe);
    assert!(annexb::has_idr(first_payload));
    for (meta, _) in &seen {
        let meta = meta.as_ref().unwrap();
        assert_eq!((meta.width, meta.height), (32, 32));
    }

    tokio::time::timeout(Duration::from_secs(5), gate)
        .await
        .expect("the gate task ends with its sink")
        .unwrap();
}
