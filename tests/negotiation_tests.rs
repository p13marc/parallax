//! Integration tests for automatic converter insertion (#37).
//!
//! A pipeline whose source pins one geometry and pixel format and whose sink
//! pins another cannot run as linked. Negotiation must notice *which axes*
//! disagree and splice a chain that covers all of them — or refuse. Before this
//! the registry held one converter per `(VideoRaw, VideoRaw, Cpu, Cpu)` key, so
//! a scaler could not even be registered without evicting `videoconvert`, and
//! the single converter it did insert was hardcoded to RGBA regardless of what
//! the sink asked for.

use std::sync::{Arc, Mutex};

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::element::{AsyncSink, ConsumeContext, ProduceContext, ProduceResult, Sink, Source};
use parallax::elements::transform::{AudioConvertElement, AudioResampleElement};
use parallax::error::Result;
use parallax::format::{
    AudioFormat, AudioFormatCaps, CapsValue, ElementMediaCaps, FormatMemoryCap, Framerate,
    MediaFormat, MemoryCaps, PixelFormat, SampleFormat, VideoFormat, VideoFormatCaps,
};
use parallax::memory::SharedArena;
use parallax::metadata::Metadata;
use parallax::pipeline::{ConverterPolicy, LinkPolicy, Pipeline, PipelineState};

/// Bytes in one frame of this geometry and pixel format.
fn frame_size(width: u32, height: u32, pixel_format: PixelFormat) -> usize {
    VideoFormat::new(width, height, pixel_format, Framerate::FPS_30).frame_size()
}

/// Caps pinning exactly one geometry and pixel format, like a camera or an
/// `EncoderElement` does.
fn pinned(width: u32, height: u32, pixel_format: PixelFormat) -> ElementMediaCaps {
    ElementMediaCaps::single(FormatMemoryCap::new(
        VideoFormatCaps {
            width: CapsValue::Fixed(width),
            height: CapsValue::Fixed(height),
            pixel_format: CapsValue::Fixed(pixel_format),
            ..VideoFormatCaps::any()
        }
        .into(),
        MemoryCaps::cpu_only(),
    ))
}

/// A source that emits a fixed number of frames at a fixed size and pixel
/// format, and declares both — the way a camera or a screen grabber does.
struct PinnedSource {
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    remaining: usize,
    arena: SharedArena,
}

impl PinnedSource {
    fn new(width: u32, height: u32, pixel_format: PixelFormat, frames: usize) -> Self {
        let size = frame_size(width, height, pixel_format);
        Self {
            width,
            height,
            pixel_format,
            remaining: frames,
            arena: SharedArena::new(size, 16).unwrap(),
        }
    }
}

impl Source for PinnedSource {
    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        if self.remaining == 0 {
            return Ok(ProduceResult::Eos);
        }
        let size = frame_size(self.width, self.height, self.pixel_format);
        self.arena.reclaim();
        // Every slot out in the pipeline is not an error: it is a pipeline
        // with deep queues, and the frame waits for one to come back.
        let Some(mut slot) = self.arena.acquire() else {
            return Ok(ProduceResult::WouldBlock);
        };
        self.remaining -= 1;
        slot.data_mut().fill(0x40);

        let mut metadata = Metadata::from_sequence(self.remaining as u64);
        metadata.set_video_dims(self.width, self.height, self.pixel_format);
        Ok(ProduceResult::OwnBuffer(Buffer::new(
            MemoryHandle::with_len(slot, size),
            metadata,
        )))
    }

    fn output_media_caps(&self) -> ElementMediaCaps {
        pinned(self.width, self.height, self.pixel_format)
    }
}

/// A sink that only accepts one geometry and pixel format, and records what it
/// actually received.
struct PinnedSink {
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    seen: Arc<Mutex<Vec<(u32, u32, usize)>>>,
}

impl Sink for PinnedSink {
    fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
        let buffer = ctx.buffer();
        let (width, height) = buffer
            .metadata()
            .video_dims()
            .expect("geometry in metadata");
        self.seen
            .lock()
            .unwrap()
            .push((width, height, buffer.as_bytes().len()));
        Ok(())
    }

    fn input_media_caps(&self) -> ElementMediaCaps {
        pinned(self.width, self.height, self.pixel_format)
    }
}

/// Node names of every auto-inserted converter, in graph order.
fn auto_nodes(pipeline: &Pipeline) -> Vec<String> {
    pipeline
        .nodes()
        .map(|(_, node)| node.name().to_string())
        .filter(|name| name.starts_with("auto_"))
        .collect()
}

/// The zensight case: a 1080p RGB camera into a 720p I420 encoder. Both axes
/// disagree, so both converters must be inserted — and the scale must come
/// first, because converting 1280x720 pixels beats converting 1920x1080 of them.
#[tokio::test]
async fn a_format_and_geometry_mismatch_inserts_a_scaler_and_a_converter() {
    let seen = Arc::new(Mutex::new(Vec::new()));

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "camera",
        PinnedSource::new(1920, 1080, PixelFormat::Rgb24, 3),
    );
    let sink = pipeline.add_sink(
        "encoder",
        PinnedSink {
            width: 1280,
            height: 720,
            pixel_format: PixelFormat::I420,
            seen: seen.clone(),
        },
    );
    pipeline.link(src, sink).unwrap();

    pipeline.set_converter_policy(ConverterPolicy::Allow);
    pipeline.prepare().unwrap();

    let inserted = auto_nodes(&pipeline);
    assert_eq!(
        inserted.len(),
        2,
        "both the format and the geometry axis need covering, got {inserted:?}"
    );
    assert!(inserted.iter().any(|n| n.starts_with("auto_videoscale")));
    assert!(inserted.iter().any(|n| n.starts_with("auto_videoconvert")));

    pipeline.run().await.unwrap();

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 3, "every frame reaches the sink");
    for (width, height, len) in seen.iter() {
        assert_eq!((*width, *height), (1280, 720), "scaled to the sink's size");
        assert_eq!(
            *len,
            frame_size(1280, 720, PixelFormat::I420),
            "and converted to the sink's pixel format"
        );
    }
}

/// Only the geometry disagrees: one scaler, no converter.
#[tokio::test]
async fn a_geometry_only_mismatch_inserts_only_a_scaler() {
    let seen = Arc::new(Mutex::new(Vec::new()));

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("camera", PinnedSource::new(640, 480, PixelFormat::I420, 1));
    let sink = pipeline.add_sink(
        "encoder",
        PinnedSink {
            width: 320,
            height: 240,
            pixel_format: PixelFormat::I420,
            seen: seen.clone(),
        },
    );
    pipeline.link(src, sink).unwrap();

    pipeline.prepare_with_auto_converters().unwrap();

    let inserted = auto_nodes(&pipeline);
    assert_eq!(inserted.len(), 1, "geometry is the only conflict");
    assert!(inserted[0].starts_with("auto_videoscale"));

    pipeline.run().await.unwrap();

    let seen = seen.lock().unwrap();
    assert_eq!(seen[0].0, 320);
    assert_eq!(seen[0].1, 240);
    assert_eq!(seen[0].2, frame_size(320, 240, PixelFormat::I420));
}

/// Two chains in one graph would both have been named `auto_videoscale`, and
/// `nodes_by_name` is last-write-wins — so the earlier node became
/// unaddressable. Names must be unique.
#[tokio::test]
async fn converters_inserted_on_several_links_get_unique_names() {
    let seen_a = Arc::new(Mutex::new(Vec::new()));
    let seen_b = Arc::new(Mutex::new(Vec::new()));

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("camera", PinnedSource::new(640, 480, PixelFormat::I420, 1));
    let low = pipeline.add_sink(
        "low",
        PinnedSink {
            width: 320,
            height: 240,
            pixel_format: PixelFormat::I420,
            seen: seen_a.clone(),
        },
    );
    let lower = pipeline.add_sink(
        "lower",
        PinnedSink {
            width: 160,
            height: 120,
            pixel_format: PixelFormat::I420,
            seen: seen_b.clone(),
        },
    );
    pipeline.link(src, low).unwrap();
    pipeline.link(src, lower).unwrap();

    pipeline.prepare_with_auto_converters().unwrap();

    let mut inserted = auto_nodes(&pipeline);
    inserted.sort();
    inserted.dedup();
    assert_eq!(
        inserted.len(),
        2,
        "one scaler per branch, distinctly named: {inserted:?}"
    );
    for name in &inserted {
        assert!(
            pipeline.get_node_id(name).is_some(),
            "{name} must be addressable by name"
        );
    }

    pipeline.run().await.unwrap();
    assert_eq!(seen_a.lock().unwrap()[0].0, 320);
    assert_eq!(seen_b.lock().unwrap()[0].0, 160);
}

/// Under the default Deny policy the mismatch is an error naming the converters
/// that *would* have fixed it, not a silently mis-wired pipeline.
#[test]
fn the_default_policy_refuses_and_explains() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "camera",
        PinnedSource::new(1920, 1080, PixelFormat::Rgb24, 1),
    );
    let sink = pipeline.add_sink(
        "encoder",
        PinnedSink {
            width: 1280,
            height: 720,
            pixel_format: PixelFormat::I420,
            seen: Arc::new(Mutex::new(Vec::new())),
        },
    );
    pipeline.link(src, sink).unwrap();

    let error = pipeline.prepare().unwrap_err().to_string();
    assert!(error.contains("videoscale"), "got: {error}");
    assert!(error.contains("videoconvert"), "got: {error}");
}

/// #800: a run that negotiation refuses leaves the pipeline its bus, so the
/// one after `set_converter_policy` is heard.
#[tokio::test]
async fn run_with_bus_hears_the_run_after_one_negotiation_refused() {
    use parallax::pipeline::bus::MessageKind;
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("camera", PinnedSource::new(640, 480, PixelFormat::Rgb24, 1));
    let sink = pipeline.add_sink(
        "encoder",
        PinnedSink {
            width: 320,
            height: 240,
            pixel_format: PixelFormat::I420,
            seen: Arc::new(Mutex::new(Vec::new())),
        },
    );
    pipeline.link(src, sink).unwrap();
    assert!(pipeline.run_with_bus(|_| true).await.is_err());

    pipeline.set_converter_policy(ConverterPolicy::Allow);
    let mut ended = false;
    pipeline
        .run_with_bus(|msg| {
            ended |= matches!(msg.kind, MessageKind::Eos);
            true
        })
        .await
        .unwrap();
    assert!(ended, "the second run's end never reached the handler");
}

/// A sink that takes one geometry in any pixel format, and records the format
/// of every frame it is handed.
struct SizedSink {
    width: u32,
    height: u32,
    seen: Arc<Mutex<Vec<VideoFormat>>>,
}

impl Sink for SizedSink {
    fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
        let Some(MediaFormat::VideoRaw(format)) = &ctx.buffer().metadata().format else {
            panic!("a frame that does not say what it is");
        };
        self.seen.lock().unwrap().push(*format);
        Ok(())
    }

    fn input_media_caps(&self) -> ElementMediaCaps {
        ElementMediaCaps::single(FormatMemoryCap::new(
            VideoFormatCaps {
                width: CapsValue::Fixed(self.width),
                height: CapsValue::Fixed(self.height),
                ..VideoFormatCaps::any()
            }
            .into(),
            MemoryCaps::cpu_only(),
        ))
    }
}

/// A chain negotiation splices in is negotiated again, and a converter can
/// disagree with its own neighbour (#739). A 10-bit source into a smaller
/// sink of any pixel format disagrees on the size alone, so the first pass
/// plans a scaler, and the scaler takes no 10-bit format. The second pass
/// finds that and asks for a `videoconvert` in front of it. `prepare()` never
/// looked again: it returned `Ok` with that conversion still pending, and the
/// run failed at the first frame ("P010 cannot be scaled").
#[tokio::test]
async fn prepare_inserts_the_converters_a_later_pass_finds() {
    let seen = Arc::new(Mutex::new(Vec::new()));

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("camera", PinnedSource::new(640, 480, PixelFormat::P010, 2));
    let sink = pipeline.add_sink(
        "display",
        SizedSink {
            width: 320,
            height: 240,
            seen: seen.clone(),
        },
    );
    pipeline.link(src, sink).unwrap();

    pipeline.set_converter_policy(ConverterPolicy::Allow);
    pipeline.prepare().unwrap();

    assert!(
        pipeline.pending_converters().is_empty(),
        "what every pass found is spliced in: {:?}",
        pipeline.pending_converters()
    );
    // The scaler is fed 8 bits, by a converter in front of it.
    let into_scaler = pipeline
        .links()
        .find(|link| link.sink_name.starts_with("auto_videoscale"))
        .expect("a scaler was inserted");
    assert!(
        into_scaler.source_name.starts_with("auto_videoconvert"),
        "the scaler reads from {}, not a converter",
        into_scaler.source_name
    );
    match into_scaler.negotiated_format {
        Some(MediaFormat::VideoRaw(format)) => assert!(
            PixelFormat::CONVERTIBLE.contains(&format.pixel_format),
            "the scaler is fed {:?}",
            format.pixel_format
        ),
        other => panic!("the link into the scaler negotiated {other:?}"),
    }

    pipeline.run().await.unwrap();

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2, "every frame reaches the sink");
    for format in seen.iter() {
        assert_eq!((format.width, format.height), (320, 240));
        assert!(
            PixelFormat::CONVERTIBLE.contains(&format.pixel_format),
            "{format:?}"
        );
    }
}

/// A 10-bit downscale into an 8-bit sink converts first, because the scaler
/// takes no 10-bit format (#808). It was planned scaler first, like every
/// downscale: the next pass put a second converter in front of the scaler,
/// and the one behind it copied I420 to I420.
#[tokio::test]
async fn a_10_bit_downscale_converts_once() {
    let seen = Arc::new(Mutex::new(Vec::new()));

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("camera", PinnedSource::new(640, 480, PixelFormat::P010, 2));
    let sink = pipeline.add_sink(
        "encoder",
        PinnedSink {
            width: 320,
            height: 240,
            pixel_format: PixelFormat::I420,
            seen: seen.clone(),
        },
    );
    pipeline.link(src, sink).unwrap();

    pipeline.set_converter_policy(ConverterPolicy::Allow);
    pipeline.prepare().unwrap();

    let mut inserted = auto_nodes(&pipeline);
    inserted.sort();
    assert_eq!(inserted, ["auto_videoconvert", "auto_videoscale"]);
    let into_scaler = pipeline
        .links()
        .find(|link| link.sink_name == "auto_videoscale")
        .expect("something feeds the scaler");
    assert_eq!(into_scaler.source_name, "auto_videoconvert");

    pipeline.run().await.unwrap();

    let expected = (320, 240, frame_size(320, 240, PixelFormat::I420));
    assert_eq!(*seen.lock().unwrap(), [expected, expected]);
}

/// `videoconvert` reads P010 and does not write it, so nothing is inserted
/// for a sink that takes only P010, and `prepare()` says what each end takes
/// (#807). One was planned all the same, emitted its default RGBA, and
/// `prepare()` spliced four of them before it gave up.
#[test]
fn a_pixel_format_no_converter_writes_fails_prepare_naming_it() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("camera", PinnedSource::new(64, 48, PixelFormat::I420, 1));
    let sink = pipeline.add_sink(
        "encoder",
        PinnedSink {
            width: 64,
            height: 48,
            pixel_format: PixelFormat::P010,
            seen: Arc::default(),
        },
    );
    pipeline.link(src, sink).unwrap();
    pipeline.set_converter_policy(ConverterPolicy::Allow);

    let error = pipeline.prepare().unwrap_err().to_string();
    assert!(!error.contains("do not settle"), "got: {error}");
    for named in ["camera", "I420", "encoder", "P010"] {
        assert!(error.contains(named), "{named} is not in: {error}");
    }
    assert_eq!(auto_nodes(&pipeline), Vec::<String>::new());
    assert_eq!(pipeline.state(), PipelineState::Suspended);
}

// ---------------------------------------------------------------------------
// Audio: a device that pins its sample format (#70)
// ---------------------------------------------------------------------------

/// Caps pinning one rate, channel count and sample format, the way an ALSA
/// device does — it is opened in exactly one configuration.
fn pinned_audio(rate: u32, channels: u16, sample_format: SampleFormat) -> ElementMediaCaps {
    audio_caps(
        rate,
        CapsValue::Fixed(channels),
        CapsValue::Fixed(sample_format),
    )
}

/// Caps pinning one rate, and saying this of the channel count and the
/// sample format.
fn audio_caps(
    rate: u32,
    channels: CapsValue<u16>,
    sample_format: CapsValue<SampleFormat>,
) -> ElementMediaCaps {
    ElementMediaCaps::single(FormatMemoryCap::new(
        AudioFormatCaps {
            sample_rate: CapsValue::Fixed(rate),
            channels,
            sample_format,
        }
        .into(),
        MemoryCaps::cpu_only(),
    ))
}

/// An audio source that declares the format it emits.
struct PinnedAudioSource {
    rate: u32,
    channels: u16,
    sample_format: SampleFormat,
    remaining: usize,
    arena: SharedArena,
}

impl PinnedAudioSource {
    fn new(rate: u32, channels: u16, sample_format: SampleFormat, buffers: usize) -> Self {
        Self {
            rate,
            channels,
            sample_format,
            remaining: buffers,
            arena: SharedArena::new(4096, 16).unwrap(),
        }
    }
}

impl Source for PinnedAudioSource {
    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        if self.remaining == 0 {
            return Ok(ProduceResult::Eos);
        }
        self.remaining -= 1;

        self.arena.reclaim();
        let mut slot = self.arena.acquire().expect("arena slot");
        slot.data_mut().fill(0);

        Ok(ProduceResult::OwnBuffer(Buffer::new(
            MemoryHandle::with_len(slot, 4096),
            Metadata::from_sequence(self.remaining as u64),
        )))
    }

    fn output_media_caps(&self) -> ElementMediaCaps {
        pinned_audio(self.rate, self.channels, self.sample_format)
    }
}

/// An audio sink that only accepts one format — an `AlsaSink` in miniature.
struct PinnedAudioSink {
    rate: u32,
    channels: u16,
    sample_format: SampleFormat,
}

impl Sink for PinnedAudioSink {
    fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
        Ok(())
    }

    fn input_media_caps(&self) -> ElementMediaCaps {
        pinned_audio(self.rate, self.channels, self.sample_format)
    }
}

fn f32_into_s16_pipeline() -> Pipeline {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "app",
        PinnedAudioSource::new(48_000, 2, SampleFormat::F32Le, 2),
    );
    let sink = pipeline.add_sink(
        "alsasink",
        PinnedAudioSink {
            rate: 48_000,
            channels: 2,
            sample_format: SampleFormat::S16Le,
        },
    );
    pipeline.link(src, sink).unwrap();
    pipeline
}

/// An f32 stream into an S16 device gains an `audioconvert` instead of playing
/// reinterpreted noise. Nothing in the tree declared `FormatCaps::AudioRaw`
/// before #70, so this path had never been exercised.
#[test]
fn an_audio_format_mismatch_inserts_an_audioconvert() {
    let mut pipeline = f32_into_s16_pipeline();
    pipeline.set_converter_policy(ConverterPolicy::Allow);
    pipeline.prepare().unwrap();

    let inserted = auto_nodes(&pipeline);
    assert_eq!(
        inserted.len(),
        1,
        "only the format axis disagrees, got {inserted:?}"
    );
    assert!(inserted[0].starts_with("auto_audioconvert"), "{inserted:?}");
}

/// Under the default policy the mismatch is a prepare error naming the axis,
/// not a device quietly rendering garbage.
#[test]
fn an_audio_format_mismatch_is_an_error_under_deny() {
    let mut pipeline = f32_into_s16_pipeline();
    // Deny is the default; being explicit is the point of the test.
    pipeline.set_converter_policy(ConverterPolicy::Deny);

    let err = pipeline.prepare().unwrap_err().to_string();
    assert!(
        err.to_lowercase().contains("convert") || err.to_lowercase().contains("negotiat"),
        "error should point at the missing conversion, got: {err}"
    );
}

/// A matching format needs no converter at all.
#[test]
fn matching_audio_formats_insert_nothing() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "app",
        PinnedAudioSource::new(48_000, 2, SampleFormat::S16Le, 2),
    );
    let sink = pipeline.add_sink(
        "alsasink",
        PinnedAudioSink {
            rate: 48_000,
            channels: 2,
            sample_format: SampleFormat::S16Le,
        },
    );
    pipeline.link(src, sink).unwrap();

    pipeline.prepare().unwrap();
    assert!(auto_nodes(&pipeline).is_empty());
}

// ---------------------------------------------------------------------------
// #653: a channel-count mismatch is mixed, not passed through
// ---------------------------------------------------------------------------

/// Frames in each buffer a [`RampAudioSource`] emits.
const RAMP_FRAMES: usize = 256;

/// The S16 sample a [`RampAudioSource`] writes at `frame` on `channel`: even,
/// so that the average of two neighbouring channels is a whole sample.
fn ramp_sample(frame: usize, channel: u16) -> i16 {
    (frame as i16) * 4 + (channel as i16) * 2 - 1000
}

/// An S16 source of one channel count (and at 48 kHz unless told another)
/// that writes a known ramp, and states its format on every buffer when
/// `stamped`, the way a decoder does (unstamped, it is a source that leaves
/// the converter to its fallbacks). It declares that count, or the counts
/// it is told to ([`Self::declaring`]).
struct RampAudioSource {
    rate: u32,
    channels: u16,
    declared: CapsValue<u16>,
    /// What its caps say of the sample format; it writes S16 whatever they
    /// say.
    sample_format: CapsValue<SampleFormat>,
    stamped: bool,
    remaining: usize,
    next_frame: usize,
    arena: SharedArena,
}

impl RampAudioSource {
    fn new(channels: u16, stamped: bool, buffers: usize) -> Self {
        Self {
            rate: 48_000,
            channels,
            declared: CapsValue::Fixed(channels),
            sample_format: CapsValue::Fixed(SampleFormat::S16Le),
            stamped,
            remaining: buffers,
            next_frame: 0,
            arena: SharedArena::new(RAMP_FRAMES * usize::from(channels) * 2, 16).unwrap(),
        }
    }

    /// The same ramp at `rate`, with caps that leave the sample format open.
    fn open_format_at(mut self, rate: u32) -> Self {
        self.rate = rate;
        self.sample_format = CapsValue::Any;
        self
    }

    /// Declares `channels` on its pad, whatever count it writes.
    fn declaring(mut self, channels: CapsValue<u16>) -> Self {
        self.declared = channels;
        self
    }
}

impl Source for RampAudioSource {
    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        if self.remaining == 0 {
            return Ok(ProduceResult::Eos);
        }
        self.arena.reclaim();
        let Some(mut slot) = self.arena.acquire() else {
            return Ok(ProduceResult::WouldBlock);
        };
        self.remaining -= 1;

        let len = RAMP_FRAMES * usize::from(self.channels) * 2;
        let data = &mut slot.data_mut()[..len];
        for (i, frame) in data
            .chunks_exact_mut(usize::from(self.channels) * 2)
            .enumerate()
        {
            for (c, sample) in frame.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                *sample = ramp_sample(self.next_frame + i, c as u16).to_le_bytes();
            }
        }
        self.next_frame += RAMP_FRAMES;

        let mut metadata = Metadata::from_sequence(self.remaining as u64);
        if self.stamped {
            metadata.format = Some(MediaFormat::AudioRaw(AudioFormat::new(
                self.rate,
                self.channels,
                SampleFormat::S16Le,
            )));
        }
        Ok(ProduceResult::OwnBuffer(Buffer::new(
            MemoryHandle::with_len(slot, len),
            metadata,
        )))
    }

    fn output_media_caps(&self) -> ElementMediaCaps {
        audio_caps(self.rate, self.declared.clone(), self.sample_format.clone())
    }
}

/// What a [`RecordingAudioSink`] received: every S16 sample, and the format
/// each buffer stated.
#[derive(Default)]
struct Received {
    samples: Vec<i16>,
    formats: Vec<Option<MediaFormat>>,
}

/// An audio sink at one rate that keeps what it is handed.
struct RecordingAudioSink {
    rate: u32,
    channels: CapsValue<u16>,
    sample_format: CapsValue<SampleFormat>,
    received: Arc<Mutex<Received>>,
}

impl Sink for RecordingAudioSink {
    fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
        let buffer = ctx.buffer();
        let mut received = self.received.lock().unwrap();
        received.samples.extend(
            buffer
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_le_bytes(*b)),
        );
        received.formats.push(buffer.metadata().format.clone());
        Ok(())
    }

    fn input_media_caps(&self) -> ElementMediaCaps {
        audio_caps(self.rate, self.channels.clone(), self.sample_format.clone())
    }
}

/// Runs `source` into a [`RecordingAudioSink`] at `rate` taking `channels`,
/// with caps saying `sample_format` of the sample format and auto-insertion
/// allowed, and returns the converters inserted and what the sink received.
async fn run_audio(
    source: RampAudioSource,
    rate: u32,
    channels: CapsValue<u16>,
    sample_format: CapsValue<SampleFormat>,
) -> (Vec<String>, Received) {
    let received = Arc::new(Mutex::new(Received::default()));
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("app", source);
    let sink = pipeline.add_sink(
        "alsasink",
        RecordingAudioSink {
            rate,
            channels,
            sample_format,
            received: received.clone(),
        },
    );
    pipeline.link(src, sink).unwrap();
    pipeline.set_converter_policy(ConverterPolicy::Allow);
    pipeline.prepare().unwrap();
    let inserted = auto_nodes(&pipeline);
    pipeline.run().await.unwrap();
    let received = std::mem::take(&mut *received.lock().unwrap());
    (inserted, received)
}

/// A mono source into a stereo device is upmixed: each sample lands on both
/// channels. The planner covered the channel conflict with an `audioconvert`
/// that only converted sample formats, so the mono bytes reached the device
/// unchanged and played as stereo at twice the speed. Run with the format
/// stated on every buffer, and with none (the converter's fallbacks, which
/// its factory sets from the link).
#[tokio::test]
async fn a_channel_count_mismatch_upmixes_mono_into_stereo() {
    for stamped in [true, false] {
        let source = RampAudioSource::new(1, stamped, 4);
        let (inserted, received) = run_audio(
            source,
            48_000,
            CapsValue::Fixed(2),
            CapsValue::Fixed(SampleFormat::S16Le),
        )
        .await;
        assert_eq!(inserted.len(), 1, "{inserted:?}");
        assert!(inserted[0].starts_with("auto_audioconvert"), "{inserted:?}");

        let frames = 4 * RAMP_FRAMES;
        assert_eq!(
            received.samples.len(),
            frames * 2,
            "stamped={stamped}: {frames} mono frames should arrive as {frames} stereo frames"
        );
        for (i, frame) in received.samples.as_chunks::<2>().0.iter().enumerate() {
            let expected = ramp_sample(i, 0);
            assert_eq!(*frame, [expected, expected], "stamped={stamped}: frame {i}");
        }
        if stamped {
            let stereo = Some(MediaFormat::AudioRaw(AudioFormat::new(
                48_000,
                2,
                SampleFormat::S16Le,
            )));
            assert!(
                received.formats.iter().all(|f| *f == stereo),
                "the output states two channels: {:?}",
                received.formats
            );
        }
    }
}

/// A stereo source into a mono device is downmixed: each frame is the
/// average of its two channels.
#[tokio::test]
async fn a_channel_count_mismatch_downmixes_stereo_into_mono() {
    for stamped in [true, false] {
        let source = RampAudioSource::new(2, stamped, 4);
        let (inserted, received) = run_audio(
            source,
            48_000,
            CapsValue::Fixed(1),
            CapsValue::Fixed(SampleFormat::S16Le),
        )
        .await;
        assert_eq!(inserted.len(), 1, "{inserted:?}");

        let frames = 4 * RAMP_FRAMES;
        assert_eq!(
            received.samples.len(),
            frames,
            "stamped={stamped}: {frames} stereo frames should arrive as {frames} mono frames"
        );
        for (i, sample) in received.samples.iter().enumerate() {
            let expected = (ramp_sample(i, 0) + ramp_sample(i, 1)) / 2;
            assert_eq!(*sample, expected, "stamped={stamped}: frame {i}");
        }
    }
}

/// A channel conflict between ends that leave the sample format open is
/// mixed in the input's format (#741, #777). The `audioconvert` the planner
/// put on it kept its default output, F32, and so converted the S16 stream
/// as well as mixing it, though nothing asked for F32. Run with the format
/// stated on every buffer, and with none (the converter then reads the
/// buffer as S16, its fallback, and keeps that).
#[tokio::test]
async fn a_channel_conflict_with_open_sample_formats_keeps_the_format() {
    for stamped in [true, false] {
        let source = RampAudioSource::new(1, stamped, 4).open_format_at(48_000);
        let (inserted, received) =
            run_audio(source, 48_000, CapsValue::Fixed(2), CapsValue::Any).await;
        assert_eq!(inserted.len(), 1, "{inserted:?}");
        assert!(inserted[0].starts_with("auto_audioconvert"), "{inserted:?}");

        if stamped {
            let stereo_s16 = Some(MediaFormat::AudioRaw(AudioFormat::new(
                48_000,
                2,
                SampleFormat::S16Le,
            )));
            assert!(
                received.formats.iter().all(|f| *f == stereo_s16),
                "the output stays S16: {:?}",
                received.formats
            );
        }
        let frames = 4 * RAMP_FRAMES;
        assert_eq!(
            received.samples.len(),
            frames * 2,
            "stamped={stamped}: {frames} mono S16 frames should arrive as {frames} stereo S16 frames"
        );
        for (i, frame) in received.samples.as_chunks::<2>().0.iter().enumerate() {
            let expected = ramp_sample(i, 0);
            assert_eq!(*frame, [expected, expected], "stamped={stamped}: frame {i}");
        }
    }
}

/// The same with the rate in conflict too: the planner chains an
/// `audioconvert` and an `audioresample`, and the stream stays S16 through
/// both (#741). For a buffer that states no format the resampler must read
/// what the converter in front of it handed on, the S16 the converter read
/// the buffer as; it read its own default, F32, once the converter stopped
/// turning the stream into F32.
#[tokio::test]
async fn a_channel_and_rate_conflict_with_open_sample_formats_keeps_the_format() {
    for stamped in [true, false] {
        let source = RampAudioSource::new(1, stamped, 4).open_format_at(44_100);
        let (inserted, received) =
            run_audio(source, 48_000, CapsValue::Fixed(2), CapsValue::Any).await;
        assert_eq!(inserted.len(), 2, "{inserted:?}");
        assert!(inserted[0].starts_with("auto_audioconvert"), "{inserted:?}");
        assert!(
            inserted[1].starts_with("auto_audioresample"),
            "{inserted:?}"
        );

        // The resampler states its output whether or not its input did.
        let stereo_s16 = Some(MediaFormat::AudioRaw(AudioFormat::new(
            48_000,
            2,
            SampleFormat::S16Le,
        )));
        assert!(
            !received.formats.is_empty() && received.formats.iter().all(|f| *f == stereo_s16),
            "stamped={stamped}: the output stays S16: {:?}",
            received.formats
        );
        assert!(!received.samples.is_empty(), "stamped={stamped}");
        for (i, frame) in received.samples.as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(
                frame[0], frame[1],
                "stamped={stamped}: frame {i} is the mono ramp on both channels"
            );
        }
    }
}

/// A channel conflict `audioconvert` cannot mix is refused at `prepare()`,
/// not planned: 5.1 into a stereo device got an `auto_audioconvert` that
/// failed on its first buffer (#653's review). The error names both formats.
#[test]
fn a_channel_conflict_no_converter_mixes_is_refused_at_prepare() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "app",
        PinnedAudioSource::new(48_000, 6, SampleFormat::S16Le, 2),
    );
    let sink = pipeline.add_sink(
        "alsasink",
        RecordingAudioSink {
            rate: 48_000,
            channels: CapsValue::Fixed(2),
            sample_format: CapsValue::Fixed(SampleFormat::S16Le),
            received: Arc::new(Mutex::new(Received::default())),
        },
    );
    pipeline.link(src, sink).unwrap();
    pipeline.set_converter_policy(ConverterPolicy::Allow);
    let err = pipeline
        .prepare()
        .expect_err("6 channels into 2 has no converter");
    let message = err.to_string();
    assert!(
        message.contains("channels: Fixed(6)") && message.contains("channels: Fixed(2)"),
        "{message}"
    );
    assert!(auto_nodes(&pipeline).is_empty(), "nothing was inserted");
}

/// A source that may deliver a count `audioconvert` cannot mix is refused
/// at `prepare()` too (#778): declaring 1 or 6 into a stereo device was
/// planned because the source *could* be mono, and the converter failed on
/// the first 6-channel buffer.
#[test]
fn a_source_that_may_deliver_an_unmixable_count_is_refused_at_prepare() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "app",
        RampAudioSource::new(6, true, 2).declaring(CapsValue::List(vec![1, 6])),
    );
    let sink = pipeline.add_sink(
        "alsasink",
        RecordingAudioSink {
            rate: 48_000,
            channels: CapsValue::Fixed(2),
            sample_format: CapsValue::Fixed(SampleFormat::S16Le),
            received: Arc::new(Mutex::new(Received::default())),
        },
    );
    pipeline.link(src, sink).unwrap();
    pipeline.set_converter_policy(ConverterPolicy::Allow);
    let err = pipeline
        .prepare()
        .expect_err("a 6-channel stream into 2 has no converter");
    assert!(err.to_string().contains("List([1, 6])"), "{err}");
    assert!(auto_nodes(&pipeline).is_empty(), "nothing was inserted");
}

/// A sink that lists a count no converter mixes into, ahead of one it
/// does, is given the one it can be mixed into (#778): a mono source into
/// a sink taking 6 or 2 channels was told to mix into 6, and failed on its
/// first buffer.
#[tokio::test]
async fn a_sink_listing_several_counts_is_mixed_into_the_one_it_can_be() {
    let source = RampAudioSource::new(1, true, 4);
    let (inserted, received) = run_audio(
        source,
        48_000,
        CapsValue::List(vec![6, 2]),
        CapsValue::Fixed(SampleFormat::S16Le),
    )
    .await;
    assert_eq!(inserted.len(), 1, "{inserted:?}");
    assert_eq!(received.samples.len(), 4 * RAMP_FRAMES * 2, "stereo frames");
    let stereo = Some(MediaFormat::AudioRaw(AudioFormat::new(
        48_000,
        2,
        SampleFormat::S16Le,
    )));
    assert!(
        received.formats.iter().all(|f| *f == stereo),
        "{:?}",
        received.formats
    );
}

// ---------------------------------------------------------------------------
// #654: audioconvert and audioresample declare what they take and emit
// ---------------------------------------------------------------------------

/// An `audioconvert` placed by hand between an F32 source and an S16 device
/// is all the link needs. It declared `AudioFormat::default()`, which is
/// Fixed(0 Hz, 0 channels, S16) whatever its output format, so both of its
/// links conflicted and `prepare()` asked for the converter already there.
#[test]
fn an_explicit_audioconvert_needs_no_converter() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "app",
        PinnedAudioSource::new(48_000, 2, SampleFormat::F32Le, 2),
    );
    let convert = pipeline.add_transform(
        "convert",
        AudioConvertElement::new().with_output_format(SampleFormat::S16Le),
    );
    let sink = pipeline.add_sink(
        "alsasink",
        PinnedAudioSink {
            rate: 48_000,
            channels: 2,
            sample_format: SampleFormat::S16Le,
        },
    );
    pipeline.link(src, convert).unwrap();
    pipeline.link(convert, sink).unwrap();
    pipeline.set_converter_policy(ConverterPolicy::Deny);

    pipeline.prepare().unwrap();
    assert!(
        auto_nodes(&pipeline).is_empty(),
        "{:?}",
        auto_nodes(&pipeline)
    );
}

/// `examples/41_format_converters.rs`'s third example in miniature: S16 mono
/// at 48 kHz, converted to F32 and resampled to 44.1 kHz by hand. The
/// resampler pinned its input to the rate, channels and format it was built
/// with, and the converter's output was Fixed(0 Hz, 0 channels, S16), so the
/// link between them conflicted on every axis.
#[tokio::test]
async fn an_explicit_convert_then_resample_chain_runs() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "app",
        PinnedAudioSource::new(48_000, 1, SampleFormat::S16Le, 2),
    );
    let convert = pipeline.add_transform(
        "convert",
        AudioConvertElement::new()
            .with_input_format(SampleFormat::S16Le)
            .with_output_format(SampleFormat::F32Le)
            .with_channels(1),
    );
    let resample = pipeline.add_transform(
        "resample",
        AudioResampleElement::new()
            .with_input_rate(48_000)
            .with_output_rate(44_100)
            .with_channels(1)
            .with_format(SampleFormat::F32Le),
    );
    let sink = pipeline.add_sink(
        "sink",
        PinnedAudioSink {
            rate: 44_100,
            channels: 1,
            sample_format: SampleFormat::F32Le,
        },
    );
    pipeline.link(src, convert).unwrap();
    pipeline.link(convert, resample).unwrap();
    pipeline.link(resample, sink).unwrap();
    pipeline.set_converter_policy(ConverterPolicy::Deny);

    pipeline.prepare().unwrap();
    assert!(
        auto_nodes(&pipeline).is_empty(),
        "{:?}",
        auto_nodes(&pipeline)
    );
    pipeline.run().await.unwrap();
}

/// The resampler negotiation inserts states what it emits: the input's
/// sample format at the output rate. It was never told the format, so it
/// declared its default F32 while it emitted the buffer's S16; the second
/// negotiation pass then found an F32 → S16 conflict that does not exist,
/// left it pending, and reported the link into the device as F32.
#[test]
fn the_auto_inserted_audioresample_states_what_it_emits() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "app",
        PinnedAudioSource::new(44_100, 2, SampleFormat::S16Le, 2),
    );
    let sink = pipeline.add_sink(
        "alsasink",
        PinnedAudioSink {
            rate: 48_000,
            channels: 2,
            sample_format: SampleFormat::S16Le,
        },
    );
    pipeline.link(src, sink).unwrap();
    pipeline.set_converter_policy(ConverterPolicy::Allow);
    pipeline.prepare().unwrap();

    let inserted = auto_nodes(&pipeline);
    assert_eq!(inserted.len(), 1, "only the rate disagrees: {inserted:?}");
    assert!(
        inserted[0].starts_with("auto_audioresample"),
        "{inserted:?}"
    );
    assert!(
        pipeline.pending_converters().is_empty(),
        "nothing is left to convert: {:?}",
        pipeline.pending_converters()
    );
    let into_sink = pipeline
        .links()
        .find(|link| link.sink_name == "alsasink")
        .expect("a link into the sink");
    assert_eq!(
        into_sink.negotiated_format,
        Some(MediaFormat::AudioRaw(AudioFormat::new(
            48_000,
            2,
            SampleFormat::S16Le
        )))
    );
}

/// A stream that states no format comes out of an auto-inserted
/// `audioresample` as the link says (#743), alone and behind an
/// `audioconvert` that downmixes it first. Its factory tells it the sample
/// format and channel count that reach it; nothing else does, since the
/// converter ahead of it leaves an unstamped buffer unstamped and its caps
/// leave both open. Left to its defaults it would read every such buffer
/// as F32 stereo, and no earlier test would notice.
#[tokio::test]
async fn an_unstamped_stream_is_resampled_as_the_link_says() {
    let mono_44k = Some(MediaFormat::AudioRaw(AudioFormat::new(
        44_100,
        1,
        SampleFormat::S16Le,
    )));
    for (channels, expected) in [
        (1, &["auto_audioresample"][..]),
        (2, &["auto_audioconvert", "auto_audioresample"][..]),
    ] {
        let source = RampAudioSource::new(channels, false, 4);
        let (inserted, received) = run_audio(
            source,
            44_100,
            CapsValue::Fixed(1),
            CapsValue::Fixed(SampleFormat::S16Le),
        )
        .await;
        assert_eq!(inserted.len(), expected.len(), "{inserted:?}");
        for (node, kind) in inserted.iter().zip(expected) {
            assert!(node.starts_with(kind), "{inserted:?}");
        }

        assert!(
            received.formats.iter().all(|f| *f == mono_44k),
            "{channels} channels in: {:?}",
            received.formats
        );
        // 1024 frames at 48 kHz are about 941 at 44.1 (the filter holds a
        // few back), every one on the ramp the source wrote: read as F32,
        // the bytes would be noise.
        let frames = received.samples.len();
        assert!(
            (920..=945).contains(&frames),
            "{channels} channels in: {frames} frames"
        );
        assert!(
            received.samples.iter().all(|s| (-1200..=3200).contains(s)),
            "{channels} channels in: off the ramp: {:?}",
            received.samples
        );
    }
}

// ---------------------------------------------------------------------------
// #362: a converter spliced into a link leaves the link what it was
// ---------------------------------------------------------------------------

/// The link the application made keeps its shape when negotiation puts a
/// converter on it: the hop that enters the consumer is still lossy, still
/// two deep, still the one its `LinkId` names and its flow handle watches.
#[test]
fn a_spliced_link_keeps_its_policy_capacity_and_id() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("camera", PinnedSource::new(64, 48, PixelFormat::I420, 1));
    let plain_sink = |name: &str, pipeline: &mut Pipeline| {
        pipeline.add_sink(
            name,
            PinnedSink {
                width: 64,
                height: 48,
                pixel_format: PixelFormat::I420,
                seen: Arc::default(),
            },
        )
    };
    // Three links off one source, and the one that needs a converter is
    // the *middle* one. Taking an edge out of the graph moves the last
    // edge into its place, so the splice renumbers the third link too —
    // which is what an id that was an edge index could not survive.
    let before = plain_sink("before", &mut pipeline);
    let first = pipeline.link(src, before).unwrap();
    let sink = pipeline.add_sink(
        "encoder",
        PinnedSink {
            width: 32,
            height: 24,
            pixel_format: PixelFormat::I420,
            seen: Arc::default(),
        },
    );
    let link = pipeline
        .link_pads_full(src, "src", sink, "sink", LinkPolicy::DropOldest, Some(2))
        .unwrap();
    let after = plain_sink("after", &mut pipeline);
    let last = pipeline.link(src, after).unwrap();
    let watched = pipeline.monitor_link(link).unwrap();
    let watched_last = pipeline.monitor_link(last).unwrap();

    pipeline.prepare_with_auto_converters().unwrap();
    assert_eq!(auto_nodes(&pipeline).len(), 1);

    // The id still names a link, and it is the one into the consumer.
    let info = pipeline.get_link(link).expect("the id survives the splice");
    assert_eq!(info.sink_name, "encoder");
    assert!(info.source_name.starts_with("auto_videoscale"), "{info:?}");
    assert!(info.negotiated_format.is_some(), "and it was negotiated");
    // The links beside it are still themselves — the one made after it
    // included, whose edge the splice moved.
    assert_eq!(pipeline.get_link(first).unwrap().sink_name, "before");
    let moved = pipeline.get_link(last).unwrap();
    assert_eq!(
        (moved.source_name.as_str(), moved.sink_name.as_str()),
        ("camera", "after")
    );
    assert!(Arc::ptr_eq(
        &watched_last,
        &pipeline.monitor_link(last).unwrap()
    ));
    assert!(!Arc::ptr_eq(&watched_last, &watched));

    let parents = pipeline.parents(sink);
    let (_, hop) = parents.first().expect("the consumer has an input");
    assert_eq!(hop.policy, LinkPolicy::DropOldest);
    assert_eq!(hop.capacity, Some(2));
    // Monitoring it again is the same watch, not a second one on some
    // other edge.
    let again = pipeline.monitor_link(link).unwrap();
    assert!(Arc::ptr_eq(&watched, &again));

    // The hop into the converter is the chain's own: it blocks, like any
    // link nobody said otherwise about.
    let scaler = pipeline.get_node_id(&auto_nodes(&pipeline)[0]).unwrap();
    let parents = pipeline.parents(scaler);
    assert_eq!(parents[0].1.policy, LinkPolicy::Block);
    assert_eq!(parents[0].1.capacity, None);
    // Every link is one link: no two share an id.
    let mut ids: Vec<_> = pipeline.links().map(|link| link.id).collect();
    ids.sort_by_key(|id| id.index());
    ids.dedup();
    assert_eq!(ids.len(), pipeline.links().count());
}

/// A consumer that takes nothing until it is told to — then everything.
struct HeldSink {
    width: u32,
    height: u32,
    release: Arc<std::sync::atomic::AtomicBool>,
    seen: Arc<std::sync::atomic::AtomicUsize>,
}

impl AsyncSink for HeldSink {
    async fn consume(&mut self, _ctx: &ConsumeContext<'_>) -> Result<()> {
        use std::sync::atomic::Ordering;
        while !self.release.load(Ordering::Acquire) {
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
        self.seen.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    fn input_media_caps(&self) -> ElementMediaCaps {
        pinned(self.width, self.height, PixelFormat::I420)
    }
}

/// A consumer that counts, and says when it has had them all.
struct CountingSink {
    expect: usize,
    seen: usize,
    done: Arc<std::sync::atomic::AtomicBool>,
}

impl Sink for CountingSink {
    fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
        self.seen += 1;
        if self.seen == self.expect {
            self.done.store(true, std::sync::atomic::Ordering::Release);
        }
        Ok(())
    }

    fn input_media_caps(&self) -> ElementMediaCaps {
        pinned(64, 48, PixelFormat::I420)
    }
}

/// What the policy is *for*. One source, two branches: a recorder that must
/// see every frame, and a preview that is allowed to fall behind — declared
/// lossy — and here needs a scaler in front of it. The preview takes nothing
/// until the recorder has had the whole stream. Lossy all the way to the
/// preview, that costs the recorder nothing; with the splice's hop into the
/// preview back to `Block`, the scaler fills, the source waits on it, and
/// the recorder never gets its frames at all.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lossy_branch_stays_lossy_behind_a_spliced_converter() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    const FRAMES: usize = 200;

    let recorded = Arc::new(AtomicBool::new(false));
    let previewed = Arc::new(AtomicUsize::new(0));

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "camera",
        PinnedSource::new(64, 48, PixelFormat::I420, FRAMES),
    );
    let recorder = pipeline.add_sink(
        "recorder",
        CountingSink {
            expect: FRAMES,
            seen: 0,
            done: recorded.clone(),
        },
    );
    let preview = pipeline.add_async_sink(
        "preview",
        HeldSink {
            width: 32,
            height: 24,
            release: recorded.clone(),
            seen: previewed.clone(),
        },
    );
    pipeline.link(src, recorder).unwrap();
    pipeline
        .link_pads_full(src, "src", preview, "sink", LinkPolicy::DropOldest, Some(2))
        .unwrap();
    pipeline.prepare_with_auto_converters().unwrap();
    assert_eq!(auto_nodes(&pipeline).len(), 1, "the preview needs a scaler");

    tokio::time::timeout(std::time::Duration::from_secs(20), pipeline.run())
        .await
        .expect("the recorder is not held up by the preview")
        .unwrap();
    assert!(recorded.load(Ordering::Acquire), "every frame was recorded");
    let previewed = previewed.load(Ordering::Acquire);
    assert!(
        (1..FRAMES).contains(&previewed),
        "the preview fell behind and dropped: it saw {previewed} of {FRAMES}"
    );
}
