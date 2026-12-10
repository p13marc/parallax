//! Camera gateway: several RTSP cameras in, scaled-down `@media` streams out.
//!
//! One pipeline, one branch per camera:
//!
//! ```text
//! rtsp ─▶ h264dec ─▶ valve ─▶ throttle ─▶ videoscale ─▶ h264enc ─▶ zenohsink (@media)
//!                      ▲                                              │
//!                      └────────── open while watched ◀───────────────┘
//! ```
//!
//! Each camera is published on `<prefix>/@media/gateway/<name>/video/h264/low`,
//! as whole H.264 access units with parameter sets on every keyframe — what
//! `parallax-web`'s viewer, `63_media_consume` or any `zenohsrc profile=media`
//! plays.
//!
//! **A camera nobody watches is not encoded.** The valve sits behind the
//! decoder and opens only while its stream has a subscriber
//! (`ZenohSinkHandle::open_valve_while_watched`). The decoder keeps running on
//! purpose: it has to hold the camera's reference pictures, or a viewer would
//! wait out the camera's GOP — often several seconds — before seeing anything.
//! When the first viewer arrives the sink asks the encoder for a keyframe, so
//! the picture starts at once. (Viewer detection needs the `zenoh-unstable`
//! feature; without it every valve stays open.)
//!
//! **Sound is not carried**: the sessions are opened video-only, and the
//! `@media` plane is pictures.
//!
//! **A camera that drops is retried**, forever and with backoff — `RtspSrc`'s
//! default — and its branch resumes on the next keyframe. A camera that cannot
//! be reached at start-up is left out with a message; the others run.
//!
//! What stays adjustable while it runs: every branch's `ScaleControl`,
//! `ThrottleControl` and `EncoderControl` are kept in `Branch` below, which is
//! where an application would hang its own policy (a smaller picture for a
//! mosaic, a lower rate on a slow link).
//!
//! ```sh
//! cargo run --example 66_camera_gateway --features rtsp,h264,zenoh,zenoh-unstable -- \
//!     --prefix site/v1/hall --height 360 --fps 10 --bitrate 600000 \
//!     door=rtsp://10.0.0.11/stream1 yard=rtsp://user:secret@10.0.0.12/h264
//! ```
//!
//! With no router in between, a viewer on the same network finds the gateway by
//! zenoh's own scouting; `PARALLAX_ZENOH_CONFIG` names a zenoh config file when
//! it should connect somewhere instead.

use std::time::Duration;

use parallax::elements::network::shared_session;
use parallax::elements::{
    EncoderControl, H264Decoder, H264Encoder, H264EncoderConfig, MediaType, RtspSrc, RtspTransport,
    ScaleControl, Throttle, ThrottleControl, Valve, ValveControl, VideoScale, ZenohSink,
    ZenohSinkHandle,
};
use parallax::error::{Error, Result};
use parallax::pipeline::{ExecutorConfig, Pipeline};

struct Options {
    prefix: String,
    max_height: u32,
    fps: f64,
    bitrate: u32,
    /// Threads (and slices) per encoder; 1 leaves pictures whole.
    encoder_threads: u32,
    /// `(name, url)`.
    cameras: Vec<(String, String)>,
}

const USAGE: &str = "usage: 66_camera_gateway [--prefix <key prefix>] [--height <rows>] \
[--fps <rate>] [--bitrate <bits/s>] [--encoder-threads <n>] <name>=<rtsp url>...";

fn options() -> std::result::Result<Options, String> {
    let mut options = Options {
        prefix: "demo/v1/local".into(),
        max_height: 360,
        fps: 10.0,
        bitrate: 600_000,
        encoder_threads: 1,
        cameras: Vec::new(),
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = |what: &str| args.next().ok_or(format!("{what} needs a value"));
        match arg.as_str() {
            "--prefix" => options.prefix = value("--prefix")?,
            "--height" => {
                options.max_height = value("--height")?
                    .parse()
                    .map_err(|e| format!("--height: {e}"))?
            }
            "--fps" => options.fps = value("--fps")?.parse().map_err(|e| format!("--fps: {e}"))?,
            "--bitrate" => {
                options.bitrate = value("--bitrate")?
                    .parse()
                    .map_err(|e| format!("--bitrate: {e}"))?
            }
            "--encoder-threads" => {
                options.encoder_threads = value("--encoder-threads")?
                    .parse()
                    .map_err(|e| format!("--encoder-threads: {e}"))?
            }
            camera => {
                let (name, url) = camera
                    .split_once('=')
                    .ok_or(format!("\"{camera}\" is not <name>=<rtsp url>"))?;
                // The name becomes one chunk of a key expression.
                if name.is_empty()
                    || !name
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
                {
                    return Err(format!(
                        "camera name \"{name}\": letters, digits, '-' and '_' only"
                    ));
                }
                options.cameras.push((name.into(), url.into()));
            }
        }
    }
    // NaN passes every comparison but this one.
    if !(options.fps.is_finite() && options.fps > 0.0) {
        return Err(format!("--fps: {} is not a frame rate", options.fps));
    }
    if options.max_height == 0 {
        return Err("--height: 0 rows is not a picture".into());
    }
    if options.cameras.is_empty() {
        return Err("no cameras given".into());
    }
    Ok(options)
}

/// The camera's host and nothing else: an RTSP address routinely carries a
/// password in front of the host and a token behind it.
fn host_of(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host)
}

/// One camera's branch, as seen from outside the running pipeline.
struct Branch {
    name: String,
    key: String,
    sink: ZenohSinkHandle,
    valve: ValveControl,
    // Not used below — they are what an application steers a live branch with.
    #[allow(dead_code)]
    scale: ScaleControl,
    #[allow(dead_code)]
    rate: ThrottleControl,
    #[allow(dead_code)]
    encoder: EncoderControl,
}

async fn add_camera(
    pipeline: &mut Pipeline,
    session: &zenoh::Session,
    options: &Options,
    name: &str,
    url: &str,
) -> Result<Branch> {
    let camera = RtspSrc::new(url)
        .with_transport(RtspTransport::TcpInterleaved)
        .video_only()
        .connect()
        .await?;
    let video = camera
        .streams()
        .iter()
        .find(|s| s.media_type == MediaType::Video)
        .ok_or_else(|| Error::Element("the camera offers no video".into()))?;
    if video.codec != "h264" {
        return Err(Error::Element(format!(
            "the camera offers {}, and this gateway decodes H.264",
            video.codec
        )));
    }

    // Shut until somebody watches.
    let valve = Valve::with_state(false);
    let valve_control = valve.control();

    let scale = VideoScale::new();
    let scale_control = scale.control();
    scale_control.set_max_height(options.max_height);

    let throttle = Throttle::rate(options.fps);
    let rate_control = throttle.control();

    // A keyframe every two seconds: the wait of a viewer who is not the first
    // (the first one gets a keyframe asked for on its behalf).
    let gop = (options.fps * 2.0).round().max(1.0) as u32;
    let encoder = H264Encoder::new(
        H264EncoderConfig::low_latency()
            .frame_rate(options.fps as f32)
            .bitrate(options.bitrate)
            // One camera at full size wants several; a wall of small ones
            // already has an encoder per core.
            .threads(options.encoder_threads)
            .keyframe_interval(gop),
    )?;
    let encoder_control = {
        use parallax::control::Controllable;
        encoder.control()
    };

    let key = format!("{}/@media/gateway/{name}/video/h264/low", options.prefix);
    let mut sink = ZenohSink::media_with_session(session.clone(), key.clone()).await?;
    // Behind a closed valve the sink sees no buffer, so the publisher that
    // notices a viewer has to exist before the first one.
    sink.ensure_publisher().await?;
    let sink_control = sink.control();

    // Everything that can fail is built before the first node is added: a
    // camera that is left out leaves nothing of itself in the graph.
    let decoder = H264Decoder::new()?;

    let node = |what: &str| format!("{name}-{what}");
    let src = pipeline.add_async_source(node("rtsp"), camera);
    let dec = pipeline.add_transform(node("decode"), decoder);
    let gate = pipeline.add_transform(node("valve"), valve);
    let scale = pipeline.add_transform(node("scale"), scale);
    let thin = pipeline.add_transform(node("throttle"), throttle);
    let enc = pipeline.add_transform(node("encode"), encoder);
    let out = pipeline.add_async_sink(node("publish"), sink);
    pipeline.link(src, dec)?;
    pipeline.link(dec, gate)?;
    // Thin first: a frame the throttle drops is one nobody had to scale.
    pipeline.link(gate, thin)?;
    pipeline.link(thin, scale)?;
    pipeline.link(scale, enc)?;
    pipeline.link(enc, out)?;

    Ok(Branch {
        name: name.into(),
        key,
        sink: sink_control,
        valve: valve_control,
        scale: scale_control,
        rate: rate_control,
        encoder: encoder_control,
    })
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "parallax=warn".into()),
        )
        .init();

    let options = match options() {
        Ok(options) => options,
        Err(why) => {
            eprintln!("{why}\n{USAGE}");
            std::process::exit(2);
        }
    };

    let session = shared_session().await?;
    let mut pipeline = Pipeline::new();
    let mut branches = Vec::new();
    for (name, url) in &options.cameras {
        // Never the address as given: it may carry a password.
        match add_camera(&mut pipeline, &session, &options, name, url).await {
            Ok(branch) => {
                println!("{name}: {} -> {}", host_of(url), branch.key);
                branches.push(branch);
            }
            Err(e) => eprintln!("{name}: {} left out: {e}", host_of(url)),
        }
    }
    if branches.is_empty() {
        return Err(Error::Element("no camera could be opened".into()));
    }

    // The tasks end with their sinks, so the handles are let go: nothing here
    // would do anything with one but wait for the pipeline, which `wait` does.
    for branch in &branches {
        drop(branch.sink.open_valve_while_watched(branch.valve.clone()));
    }

    let handle = pipeline.start_with_config(ExecutorConfig::live_video())?;

    let stopper = handle.stopper();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            println!("\nstopping…");
            stopper.stop();
        }
    });

    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(5));
        tick.tick().await;
        loop {
            tick.tick().await;
            for b in &branches {
                if b.sink.has_viewers() {
                    println!(
                        "{}: watched, {:.1} fps, {:.0} kbit/s",
                        b.name,
                        b.sink.samples_per_second(),
                        b.sink.bits_per_second() / 1000.0
                    );
                } else {
                    println!("{}: idle", b.name);
                }
            }
        }
    });

    let ended = handle.ended();
    handle.wait().await?;
    println!("ended: {:?}", ended.await);
    Ok(())
}
