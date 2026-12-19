//! A muxer is told which pad a buffer arrived on (#351).
//!
//! The executor kept a muxer's inputs per pad and then called
//! `AsyncElementDyn::process`, which has no pad argument; `MuxerAdapter`
//! filled the gap with a counter that advanced on every **buffer**. So the
//! first buffer arrived on `PadId(0)`, the second on `PadId(1)`, the third on
//! `PadId(2)` — and any muxer that looked (`TsMuxElement` is the one in the
//! tree) failed on the second buffer of every pipeline it was ever put in.
//! Nothing noticed, because every test muxer ignored its pad and every
//! `TsMuxElement` test drove `push`/`pull` by hand.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::element::{
    Muxer, MuxerInput, PadAddedCallback, PadId, ProduceContext, ProduceResult, Source,
};
use parallax::elements::NullSink;
use parallax::error::Result;
use parallax::format::Caps;
use parallax::memory::SharedArena;
use parallax::metadata::Metadata;
use parallax::pipeline::bus::MessageKind;
use parallax::pipeline::{Executor, Pipeline};

const LIMIT: Duration = Duration::from_secs(10);

/// Emits `count` one-byte buffers, every one holding `tag`.
struct TaggedSource {
    tag: u8,
    count: u64,
    produced: u64,
    arena: SharedArena,
}

impl TaggedSource {
    fn new(tag: u8, count: u64) -> Self {
        Self {
            tag,
            count,
            produced: 0,
            arena: SharedArena::new(64, 64).unwrap(),
        }
    }
}

impl Source for TaggedSource {
    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        if self.produced >= self.count {
            return Ok(ProduceResult::Eos);
        }
        self.arena.reclaim();
        let Some(mut slot) = self.arena.acquire() else {
            return Ok(ProduceResult::WouldBlock);
        };
        slot.data_mut()[0] = self.tag;
        self.produced += 1;
        Ok(ProduceResult::OwnBuffer(Buffer::new(
            MemoryHandle::with_len(slot, 1),
            Metadata::from_sequence(self.produced),
        )))
    }
}

/// What the muxer was told, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Seen {
    /// A buffer holding `tag` arrived on `pad`.
    Buffer { pad: u32, tag: u8 },
    /// `pad` reached end of stream.
    Ended { pad: u32 },
}

/// A muxer with three named pads that records what reaches each.
///
/// Its `PadId`s are deliberately not `0, 1, 2`: the executor hands back an
/// index into `mux_pads`, and the adapter has to translate that to the
/// muxer's own id rather than assume the two coincide.
struct RecordingMuxer {
    inputs: Vec<(PadId, Caps)>,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl RecordingMuxer {
    const VIDEO: u32 = 10;
    const AUDIO: u32 = 20;
    const DATA: u32 = 30;

    fn new(seen: Arc<Mutex<Vec<Seen>>>) -> Self {
        Self {
            inputs: [Self::VIDEO, Self::AUDIO, Self::DATA]
                .into_iter()
                .map(|id| (PadId::new(id), Caps::any()))
                .collect(),
            seen,
        }
    }
}

impl Muxer for RecordingMuxer {
    fn mux(&mut self, input: MuxerInput) -> Result<Option<Buffer>> {
        self.seen.lock().unwrap().push(Seen::Buffer {
            pad: input.pad.0,
            tag: input.buffer.as_bytes()[0],
        });
        Ok(Some(input.buffer))
    }

    fn name(&self) -> &str {
        "recording-muxer"
    }

    fn inputs(&self) -> &[(PadId, Caps)] {
        &self.inputs
    }

    fn on_pad_added(&mut self, _callback: PadAddedCallback) {}

    fn pad_name(&self, pad: PadId) -> String {
        match pad.0 {
            Self::VIDEO => "video".into(),
            Self::AUDIO => "audio".into(),
            _ => "data".into(),
        }
    }

    fn input_ended(&mut self, pad: PadId) {
        self.seen.lock().unwrap().push(Seen::Ended { pad: pad.0 });
    }
}

/// Three tagged sources into the recording muxer, linked by `link`.
///
/// `link` gets `(pipeline, source node, muxer node, source index)` and makes
/// the link however the test wants it made.
async fn run_with(
    link: impl Fn(&mut Pipeline, parallax::pipeline::NodeId, parallax::pipeline::NodeId, usize),
) -> Vec<Seen> {
    run_counts([20; 3], link).await
}

/// [`run_with`], with a buffer count per source.
async fn run_counts(
    counts: [u64; 3],
    link: impl Fn(&mut Pipeline, parallax::pipeline::NodeId, parallax::pipeline::NodeId, usize),
) -> Vec<Seen> {
    const TAGS: [u8; 3] = *b"abc";
    let seen = Arc::new(Mutex::new(Vec::new()));

    let mut pipeline = Pipeline::new();
    let sources: Vec<_> = TAGS
        .iter()
        .zip(counts)
        .map(|(tag, count)| {
            pipeline.add_source(
                format!("src-{}", *tag as char),
                TaggedSource::new(*tag, count),
            )
        })
        .collect();
    let mux = pipeline.add_muxer("mux", RecordingMuxer::new(seen.clone()));
    let sink = pipeline.add_sink("sink", NullSink::new());
    for (i, src) in sources.into_iter().enumerate() {
        link(&mut pipeline, src, mux, i);
    }
    pipeline.link(mux, sink).unwrap();

    let handle = Executor::new().start(&mut pipeline).unwrap();
    tokio::time::timeout(LIMIT, handle.wait())
        .await
        .expect("the pipeline must reach EOS")
        .expect("and reach it cleanly");

    seen.lock().unwrap().clone()
}

/// Every buffer holding `tag` arrived on `pad`, all 20 of them, and the pad
/// then ended exactly once — after its last buffer.
fn assert_routed(seen: &[Seen], tag: u8, pad: u32) {
    let on_pad: Vec<_> = seen
        .iter()
        .filter(|s| matches!(s, Seen::Buffer { tag: t, .. } if *t == tag))
        .collect();
    assert_eq!(on_pad.len(), 20, "all of '{}' arrives", tag as char);
    for s in &on_pad {
        assert_eq!(
            **s,
            Seen::Buffer { pad, tag },
            "'{}' belongs on pad {pad}",
            tag as char
        );
    }
    let ended: Vec<_> = seen
        .iter()
        .enumerate()
        .filter(|(_, s)| **s == Seen::Ended { pad })
        .map(|(i, _)| i)
        .collect();
    assert_eq!(ended.len(), 1, "pad {pad} ends once");
    let last_buffer = seen
        .iter()
        .rposition(|s| matches!(s, Seen::Buffer { pad: p, .. } if *p == pad))
        .unwrap();
    assert!(
        ended[0] > last_buffer,
        "pad {pad} ends after its last buffer"
    );
}

/// `link_pads` naming each pad, in an order that is *not* the pad order.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_named_link_delivers_to_the_pad_it_names() {
    let seen = run_with(|p, src, mux, i| {
        let pad = ["data", "video", "audio"][i];
        p.link_pads(src, "src", mux, pad).unwrap();
    })
    .await;
    assert_routed(&seen, b'a', RecordingMuxer::DATA);
    assert_routed(&seen, b'b', RecordingMuxer::VIDEO);
    assert_routed(&seen, b'c', RecordingMuxer::AUDIO);
}

/// Plain `link`, three times: the pads fill in link order.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn plain_links_fill_the_pads_in_link_order() {
    let seen = run_with(|p, src, mux, _| {
        p.link(src, mux).unwrap();
    })
    .await;
    assert_routed(&seen, b'a', RecordingMuxer::VIDEO);
    assert_routed(&seen, b'b', RecordingMuxer::AUDIO);
    assert_routed(&seen, b'c', RecordingMuxer::DATA);
}

/// "Link order" means the order the links were *made*. The executor builds
/// its channels by walking the graph from the sources, so the order it
/// reaches a muxer's inputs in is the order the sources were *added* — and
/// here that is the reverse.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn link_order_is_the_order_the_links_were_made() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut pipeline = Pipeline::new();
    let a = pipeline.add_source("src-a", TaggedSource::new(b'a', 20));
    let b = pipeline.add_source("src-b", TaggedSource::new(b'b', 20));
    let c = pipeline.add_source("src-c", TaggedSource::new(b'c', 20));
    let mux = pipeline.add_muxer("mux", RecordingMuxer::new(seen.clone()));
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(mux, sink).unwrap();
    pipeline.link(c, mux).unwrap();
    pipeline.link(a, mux).unwrap();
    pipeline.link(b, mux).unwrap();

    let handle = Executor::new().start(&mut pipeline).unwrap();
    tokio::time::timeout(LIMIT, handle.wait())
        .await
        .expect("the pipeline must reach EOS")
        .expect("and reach it cleanly");

    let seen = seen.lock().unwrap().clone();
    assert_routed(&seen, b'c', RecordingMuxer::VIDEO);
    assert_routed(&seen, b'a', RecordingMuxer::AUDIO);
    assert_routed(&seen, b'b', RecordingMuxer::DATA);
}

/// One named link and two plain ones: the plain ones take what is left.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn plain_links_take_the_pads_no_link_named() {
    let seen = run_with(|p, src, mux, i| {
        if i == 0 {
            p.link_pads(src, "src", mux, "audio").unwrap();
        } else {
            p.link(src, mux).unwrap();
        }
    })
    .await;
    assert_routed(&seen, b'a', RecordingMuxer::AUDIO);
    assert_routed(&seen, b'b', RecordingMuxer::VIDEO);
    assert_routed(&seen, b'c', RecordingMuxer::DATA);
}

/// A pad's end is reported when it happens, not when the run does.
///
/// The short input ends after 5 buffers while the long one has 2000 to go.
/// A muxer that waits on a pad — `TsMuxElement` on its video track — needs
/// to hear that before the other input is over, or it holds everything that
/// input sends until the whole run has ended.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pad_that_ends_early_is_reported_while_the_others_still_run() {
    let seen = run_counts([5, 2000, 5], |p, src, mux, _| {
        p.link(src, mux).unwrap();
    })
    .await;

    let ended_short = seen
        .iter()
        .position(|s| {
            *s == Seen::Ended {
                pad: RecordingMuxer::VIDEO,
            }
        })
        .expect("the short pad's end is reported");
    let long_buffers_after = seen[ended_short..]
        .iter()
        .filter(|s| matches!(s, Seen::Buffer { pad, .. } if *pad == RecordingMuxer::AUDIO))
        .count();
    // "While the other still runs" is the property: at least one of the long
    // input's buffers comes after. How many depends on scheduling — in
    // practice nearly all 2000 — and a tighter bound would only test the
    // runner's load.
    assert!(
        long_buffers_after >= 1,
        "the short pad's end was only reported once the long input was over"
    );
}

/// `examples/16_mpegts.rs`, as a test: two sources that write into the buffer
/// the context hands them, each with an arena smaller than its frame count,
/// plain-linked into a `TsMuxElement`.
///
/// The example hit both bugs this file's PR fixes, in order. The muxer
/// refused its second buffer (`Unknown pad ID: PadId(1)`); with that fixed,
/// the sources starved on their ninth frame, because an arena-backed source
/// never reclaimed the slots its consumer had dropped. `ts_mux_element_runs_
/// in_a_pipeline` below covers the first with sources that bring their own
/// memory; this is the path the example itself takes.
#[cfg(feature = "mpeg-ts")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_mpegts_example_runs_to_eos() {
    use parallax::clock::ClockTime;
    use parallax::elements::TsDemux;
    use parallax::elements::app::{AppSink, Pulled};
    use parallax::elements::mux::{TsMuxConfig, TsMuxElement, TsMuxStreamType, TsMuxTrack};

    const FRAMES: u64 = 60;

    /// The example's source: `ctx.output()`, `Produced(n)`, 40 ms apart.
    struct ContextSource {
        payload: [u8; 8],
        produced: u64,
    }

    impl Source for ContextSource {
        fn produce(&mut self, ctx: &mut ProduceContext) -> Result<ProduceResult> {
            if self.produced >= FRAMES {
                return Ok(ProduceResult::Eos);
            }
            if !ctx.has_buffer() {
                return Ok(ProduceResult::WouldBlock);
            }
            ctx.output()[..8].copy_from_slice(&self.payload);
            ctx.metadata_mut().pts = ClockTime::from_millis(40 + self.produced * 40);
            self.produced += 1;
            Ok(ProduceResult::Produced(8))
        }
    }

    let config = TsMuxConfig::new()
        .add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video())
        .add_track(TsMuxTrack::new(257, TsMuxStreamType::Klv).private_data());

    let mut pipeline = Pipeline::new();
    // Eight slots each, as in the example, for sixty frames.
    let video = pipeline.add_source_with_arena(
        "video_src",
        ContextSource {
            payload: [0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1f],
            produced: 0,
        },
        SharedArena::new(256, 8).unwrap(),
    );
    let data = pipeline.add_source_with_arena(
        "data_src",
        ContextSource {
            payload: [0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01],
            produced: 0,
        },
        SharedArena::new(256, 8).unwrap(),
    );
    let mux = pipeline.add_muxer("tsmux", TsMuxElement::new(config).unwrap());
    let sink = AppSink::with_max_buffers(256);
    let pulled = sink.handle();
    let sink = pipeline.add_async_sink("sink", sink);
    // Plain links, in track order.
    pipeline.link(video, mux).unwrap();
    pipeline.link(data, mux).unwrap();
    pipeline.link(mux, sink).unwrap();

    let handle = Executor::new().start(&mut pipeline).unwrap();
    let mut ts = Vec::new();
    let drained = tokio::time::timeout(LIMIT, async {
        while let Pulled::Buffer(buffer) = pulled.pull_buffer().await {
            ts.extend_from_slice(buffer.as_bytes());
        }
    })
    .await;
    assert!(
        drained.is_ok(),
        "the sources starved: {} bytes out",
        ts.len()
    );
    tokio::time::timeout(LIMIT, handle.wait())
        .await
        .expect("the pipeline must reach EOS")
        .expect("and reach it cleanly");

    // Read it back: every frame of each track, the last included.
    let mut demux = TsDemux::new();
    let mut frames = demux.push(&ts).unwrap();
    frames.extend(demux.flush());
    let video = frames.iter().filter(|f| f.pid == 256).count() as u64;
    let data = frames.iter().filter(|f| f.pid == 257).count() as u64;
    assert_eq!(video, FRAMES, "video frames");
    assert_eq!(data, FRAMES, "data packets");
}

/// A link to a pad the muxer does not have is refused when it is made, and
/// the error says which pads exist. The muxer's pads used not to be
/// registered on its node at all, so *every* named link was refused — there
/// was no way to say which input was the audio.
#[test]
fn a_link_to_a_pad_that_does_not_exist_is_refused() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", TaggedSource::new(b'a', 1));
    let mux = pipeline.add_muxer("mux", RecordingMuxer::new(Arc::default()));

    let message = pipeline
        .link_pads(src, "src", mux, "subtitles")
        .expect_err("a link to a missing pad")
        .to_string();
    assert!(
        message.contains("subtitles"),
        "names the bad pad: {message}"
    );
    for pad in ["video", "audio", "data"] {
        assert!(message.contains(pad), "lists '{pad}': {message}");
    }
}

/// More plain links than pads is the same class of mistake.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn more_inputs_than_pads_fails_at_start() {
    let mut pipeline = Pipeline::new();
    let mux = pipeline.add_muxer("mux", RecordingMuxer::new(Arc::default()));
    let sink = pipeline.add_sink("sink", NullSink::new());
    for i in 0..4u8 {
        let src = pipeline.add_source(format!("src-{i}"), TaggedSource::new(i, 1));
        pipeline.link(src, mux).unwrap();
    }
    pipeline.link(mux, sink).unwrap();

    let message = match Executor::new().start(&mut pipeline) {
        Ok(_) => panic!("four inputs into three pads must not start"),
        Err(e) => e.to_string(),
    };
    assert!(message.contains("3 sink pad"), "{message}");
    nothing_was_started(&mut pipeline, 4).await;
}

/// Two links into one named pad: two streams on one track, and whichever
/// ended first would close the pad on the other.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_inputs_on_one_named_pad_fail_at_start() {
    let mut pipeline = Pipeline::new();
    let mux = pipeline.add_muxer("mux", RecordingMuxer::new(Arc::default()));
    let sink = pipeline.add_sink("sink", NullSink::new());
    for i in 0..2u8 {
        let src = pipeline.add_source(format!("src-{i}"), TaggedSource::new(i, 1));
        pipeline.link_pads(src, "src", mux, "audio").unwrap();
    }
    pipeline.link(mux, sink).unwrap();

    let message = match Executor::new().start(&mut pipeline) {
        Ok(_) => panic!("two inputs on one pad must not start"),
        Err(e) => e.to_string(),
    };
    assert!(message.contains("'audio'"), "{message}");
    nothing_was_started(&mut pipeline, 2).await;
}

/// #536: a `start()` that fails leaves the pipeline as it was. The check
/// used to come while the tasks were being spawned, after the sources'
/// tasks: they ran on behind the error, with their elements taken out of
/// the pipeline.
///
/// #755: and it reports no end of a run on the bus. The muxer's check comes
/// after `prepare()`, and the bus held `StateChanged { Suspended -> Idle }`
/// and then an `Eos` for a stream that never ran.
async fn nothing_was_started(pipeline: &mut Pipeline, sources: u8) {
    // Time for a task that had been spawned to run.
    tokio::time::sleep(Duration::from_millis(50)).await;
    for i in 0..sources {
        let source = pipeline
            .get_element::<TaggedSource>(&format!("src-{i}"))
            .unwrap_or_else(|| panic!("src-{i} was taken out of the pipeline"));
        assert_eq!(source.produced, 0, "src-{i} ran after start() failed");
    }
    let mut bus = pipeline.take_bus().expect("the bus stays in the pipeline");
    while let Some(msg) = bus.poll() {
        assert!(
            !matches!(msg.kind, MessageKind::Eos | MessageKind::Error { .. }),
            "a start that failed posted a terminal message: {:?}",
            msg.kind
        );
    }
}

/// The real muxer in a real pipeline: two inputs, linked by name, to EOS.
///
/// This is `examples/16_mpegts.rs`'s shape. It failed with
/// `Unknown pad ID: PadId(1)` on its second buffer.
#[cfg(feature = "mpeg-ts")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ts_mux_element_runs_in_a_pipeline() {
    use parallax::clock::ClockTime;
    use parallax::elements::app::{AppSink, Pulled};
    use parallax::elements::mux::{TsMuxConfig, TsMuxElement, TsMuxStreamType, TsMuxTrack};
    use parallax::elements::{TsDemux, TsStreamType};

    /// 25 timestamped buffers: a fake access unit, or a fake KLV packet.
    struct Track {
        payload: Vec<u8>,
        produced: u64,
        arena: SharedArena,
    }

    impl Source for Track {
        fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
            if self.produced >= 25 {
                return Ok(ProduceResult::Eos);
            }
            self.arena.reclaim();
            let Some(mut slot) = self.arena.acquire() else {
                return Ok(ProduceResult::WouldBlock);
            };
            slot.data_mut()[..self.payload.len()].copy_from_slice(&self.payload);
            let metadata = Metadata::from_pts(ClockTime::from_millis(40 + self.produced * 40));
            self.produced += 1;
            Ok(ProduceResult::OwnBuffer(Buffer::new(
                MemoryHandle::with_len(slot, self.payload.len()),
                metadata,
            )))
        }
    }

    let track = |payload: &[u8]| Track {
        payload: payload.to_vec(),
        produced: 0,
        arena: SharedArena::new(256, 64).unwrap(),
    };

    let config = TsMuxConfig::new()
        .add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video())
        .add_track(TsMuxTrack::new(257, TsMuxStreamType::Klv).private_data());

    let mut pipeline = Pipeline::new();
    let video = pipeline.add_source("video", track(&[0, 0, 0, 1, 0x41, 0x9A, 0x01, 0x02]));
    let data = pipeline.add_source("data", track(&[0x06, 0x0E, 0x2B, 0x34, 0x01]));
    let mux = pipeline.add_muxer("tsmux", TsMuxElement::new(config).unwrap());
    let sink = AppSink::with_max_buffers(256);
    let pulled = sink.handle();
    let sink = pipeline.add_async_sink("sink", sink);
    // Deliberately the reverse of track order: the names decide, not the order.
    pipeline.link_pads(data, "src", mux, "data_0").unwrap();
    pipeline.link_pads(video, "src", mux, "video_0").unwrap();
    pipeline.link(mux, sink).unwrap();

    let handle = Executor::new().start(&mut pipeline).unwrap();
    let mut ts = Vec::new();
    while let Pulled::Buffer(buffer) = pulled.pull_buffer().await {
        ts.extend_from_slice(buffer.as_bytes());
    }
    tokio::time::timeout(LIMIT, handle.wait())
        .await
        .expect("the pipeline must reach EOS")
        .expect("TsMuxElement must accept every buffer, not just the first");

    // Read it back: each track's bytes came out on its own PID.
    let mut demux = TsDemux::new();
    let mut frames = demux.push(&ts).unwrap();
    frames.extend(demux.flush());
    let video: Vec<_> = frames.iter().filter(|f| f.pid == 256).collect();
    let data: Vec<_> = frames.iter().filter(|f| f.pid == 257).collect();
    assert_eq!(video.len(), 25, "every video access unit");
    assert_eq!(data.len(), 25, "every data packet");
    for frame in &video {
        assert_eq!(frame.stream_type, TsStreamType::H264);
        assert!(frame.buffer.as_bytes().starts_with(&[0, 0, 0, 1, 0x41]));
    }
    for frame in &data {
        assert!(
            frame
                .buffer
                .as_bytes()
                .starts_with(&[0x06, 0x0E, 0x2B, 0x34])
        );
    }
}
