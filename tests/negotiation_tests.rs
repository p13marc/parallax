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
use parallax::error::Result;
use parallax::format::{
    AudioFormatCaps, CapsValue, ElementMediaCaps, FormatMemoryCap, Framerate, MemoryCaps,
    PixelFormat, SampleFormat, VideoFormat, VideoFormatCaps,
};
use parallax::memory::SharedArena;
use parallax::metadata::Metadata;
use parallax::pipeline::{ConverterPolicy, LinkPolicy, Pipeline};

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

// ---------------------------------------------------------------------------
// Audio: a device that pins its sample format (#70)
// ---------------------------------------------------------------------------

/// Caps pinning one rate, channel count and sample format, the way an ALSA
/// device does — it is opened in exactly one configuration.
fn pinned_audio(rate: u32, channels: u16, sample_format: SampleFormat) -> ElementMediaCaps {
    ElementMediaCaps::single(FormatMemoryCap::new(
        AudioFormatCaps {
            sample_rate: CapsValue::Fixed(rate),
            channels: CapsValue::Fixed(channels),
            sample_format: CapsValue::Fixed(sample_format),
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
