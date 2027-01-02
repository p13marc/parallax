//! #163 phase B, end to end: `filesrc ! tsdemux ! appsink` seeks in TIME.
//!
//! Nothing in this pipeline can seek in time. `FileSrc` seeks in bytes and
//! `TsDemuxElement` does not own the reader — the seek only works because the
//! demuxer *translates* it, which is the whole point of the phase.
//!
//! The fixture is muxed here rather than checked in so its shape is visible:
//! **`psi_interval` must be non-zero**. The default (0) writes PAT/PMT once at
//! the head, and a seek resets the parser — after which a head-only stream
//! never delivers another frame, because the tables that describe it are
//! thousands of packets behind the read cursor.

#![cfg(feature = "mpeg-ts")]

#[path = "support/decoder.rs"]
mod decoder;

use std::time::Duration;

use decoder::StubDecoder;
use parallax::clock::ClockTime;
use parallax::elements::{
    AppSink, FileSrc, Pulled, TsDemuxElement, TsMux, TsMuxConfig, TsMuxStreamType, TsMuxTrack,
};
use parallax::event::SegmentFormat;
use parallax::pipeline::bus::MessageKind;
use parallax::pipeline::{Executor, Pipeline};
use tempfile::NamedTempFile;

const VIDEO_PID: u16 = 0x100;
const FPS: u64 = 25;
const FRAMES: u64 = 500; // 20 seconds

/// Mux a 10-second single-track TS whose PSI repeats often enough to survive
/// a mid-stream parser reset.
fn fixture() -> NamedTempFile {
    let config = TsMuxConfig::new()
        .add_track(TsMuxTrack::new(VIDEO_PID, TsMuxStreamType::H264).video())
        // Every 50 packets: frequent enough that a post-seek parser sees a
        // PAT/PMT within a few reads.
        .psi_interval(50)
        // Denser than the 100 ms conformance floor, so 10 seconds of stream
        // gives the byte index plenty of anchors.
        .pcr_interval_ms(40);
    let mut mux = TsMux::new(config);

    // The payload is inert: this test is about where the demuxer lands, not
    // about decoding. Each frame is distinctly sized so nothing accidentally
    // aliases.
    let mut out = Vec::new();
    for frame in 0..FRAMES {
        let pts = ClockTime::from_nanos(frame * 1_000_000_000 / FPS);
        // 4 KB per frame, so the whole fixture (~2 MB) cannot fit in the
        // pipeline's channel buffers: the seek is meant to land mid-play.
        // (A file that fits is read to the end before the seek arrives —
        // `a_seek_after_the_whole_file_was_read_is_translated_and_lands`.)
        let payload = vec![(frame % 251) as u8; 4096];
        out.extend(
            mux.write_pes(VIDEO_PID, &payload, Some(pts), Some(pts))
                .unwrap(),
        );
    }

    let mut file = NamedTempFile::new().unwrap();
    std::io::Write::write_all(file.as_file_mut(), &out).unwrap();
    std::io::Write::flush(file.as_file_mut()).unwrap();
    file
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_fed_ts_demuxer_seeks_in_time() {
    let file = fixture();
    let size = file.as_file().metadata().unwrap().len();
    assert!(
        size > 1_500_000,
        "fixture is {size} bytes, too small to seek in"
    );

    let mut pipeline = Pipeline::new();
    // Small reads: 100 packets each, so the demuxer is pushed often and the
    // seek lands within a read or two of the estimate.
    let src = pipeline.add_source("src", FileSrc::new(file.path()).with_chunk_size(100 * 188));
    let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
    let sink = AppSink::with_max_buffers(4);
    let sink_handle = sink.handle();
    let snk = pipeline.add_async_sink("sink", sink);
    pipeline.link(src, demux).unwrap();
    pipeline.link_pads(demux, "video", snk, "sink").unwrap();

    // Before start, with only FileSrc's answer to go on, the graph already
    // reports TIME — the demuxer's declared translation replaced BYTES.
    let pre = pipeline.query_seekable();
    assert!(pre.seekable);
    assert_eq!(pre.format, SegmentFormat::Time);

    let executor = Executor::new();
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();

    // Pull in the background: the sink must keep draining or the graph
    // back-pressures and the seek never reaches the demuxer.
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let puller = tokio::spawn(async move {
        loop {
            match sink_handle.pull_buffer().await {
                Pulled::Buffer(b) => {
                    if tx.send(b.metadata().pts).is_err() {
                        break;
                    }
                    // Paced on purpose. Unthrottled, the whole 10-second
                    // fixture is read and demuxed in about ten milliseconds,
                    // and the seek races end-of-stream instead of landing
                    // mid-play. A bounded AppSink with Block policy turns
                    // this delay into back-pressure on the source.
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
                Pulled::Ended(_) => break,
                Pulled::Empty | Pulled::Flushing => tokio::task::yield_now().await,
            }
        }
    });

    // Let a couple of seconds of stream go past so the index has anchors.
    let mut seen = 0;
    while seen < 20 {
        match tokio::time::timeout(Duration::from_secs(5), rx.recv()).await {
            Ok(Some(_)) => seen += 1,
            Ok(None) => panic!("stream ended before the seek could be issued"),
            Err(_) => panic!("no frames within 5s; got {seen}"),
        }
    }

    let target = ClockTime::from_secs(7);
    assert!(handle.seek_time(target).await, "the seek was dispatched");

    // Drain until a frame lands at or after the target. Pre-seek frames
    // already in flight are stamped with the old epoch and dropped by the
    // executor, but the ones already pulled are still in `rx`.
    let mut landed = None;
    let mut after_seek = 0u32;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while tokio::time::Instant::now() < deadline {
        match tokio::time::timeout(Duration::from_secs(5), rx.recv()).await {
            Ok(Some(pts)) if pts >= ClockTime::from_secs(6) => {
                landed = Some(pts);
                break;
            }
            Ok(Some(_)) => after_seek += 1,
            Ok(None) => break,
            Err(_) => break,
        }
    }
    let landed = landed.expect("no frame at or after the seek target arrived");
    assert!(
        landed >= ClockTime::from_secs(6) && landed <= ClockTime::from_secs(9),
        "landed at {landed}, which is not near the 7s target"
    );
    // Playing through from 0.8s to 6s would have delivered ~130 frames. The
    // pre-seek buffers still in flight are epoch-dropped, so only a handful
    // of already-pulled ones can precede the landing.
    assert!(
        after_seek < 30,
        "{after_seek} frames before the landing: this played through rather than seeking"
    );

    handle.stop();
    let _ = puller.await;
    handle.wait().await.unwrap();

    // The completion is reported in TIME — the format the application asked
    // in — carrying the position actually reached, not the byte estimate.
    let mut time_done = None;
    while let Some(msg) = bus.poll() {
        if let MessageKind::SeekDone {
            format, position, ..
        } = msg.kind
            && format == SegmentFormat::Time
        {
            time_done = Some(position);
        }
    }
    let position = time_done.expect("a TIME SeekDone was posted");
    let position = position.expect("the demuxer reported where it landed");
    assert!(
        (6_000_000_000..=9_000_000_000).contains(&position),
        "SeekDone reported {position} ns, which is not near the 7s target"
    );
}

/// #173: on a VBR stream the single-shot linear estimate is badly wrong, and
/// `SeekFlags::ACCURATE` iterates until the landing is honest.
///
/// The fixture's frame size grows linearly, so the byte curve is quadratic in
/// time: extrapolating from the early (small-frame) anchors undershoots a
/// far target by many seconds. Each refinement round observes the
/// mis-landing's PCRs, re-estimates from the local slope, and converges —
/// Newton's method by flush round trip.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_accurate_seek_on_vbr_iterates_to_the_target() {
    use parallax::event::{SeekEvent, SeekFlags};

    // 20 seconds at 25 fps, ramping 512 B → ~12.5 KB per frame (~3.3 MB).
    let config = TsMuxConfig::new()
        .add_track(TsMuxTrack::new(VIDEO_PID, TsMuxStreamType::H264).video())
        .psi_interval(50)
        .pcr_interval_ms(40);
    let mut mux = TsMux::new(config);
    let mut out = Vec::new();
    for frame in 0..FRAMES {
        let pts = ClockTime::from_nanos(frame * 1_000_000_000 / FPS);
        let payload = vec![(frame % 251) as u8; 512 + frame as usize * 24];
        out.extend(
            mux.write_pes(VIDEO_PID, &payload, Some(pts), Some(pts))
                .unwrap(),
        );
    }
    let mut file = NamedTempFile::new().unwrap();
    std::io::Write::write_all(file.as_file_mut(), &out).unwrap();
    std::io::Write::flush(file.as_file_mut()).unwrap();

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", FileSrc::new(file.path()).with_chunk_size(100 * 188));
    let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
    let sink = AppSink::with_max_buffers(4);
    let sink_handle = sink.handle();
    let snk = pipeline.add_async_sink("sink", sink);
    pipeline.link(src, demux).unwrap();
    pipeline.link_pads(demux, "video", snk, "sink").unwrap();

    let executor = Executor::new();
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let puller = tokio::spawn(async move {
        loop {
            match sink_handle.pull_buffer().await {
                Pulled::Buffer(b) => {
                    if tx.send(b.metadata().pts).is_err() {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
                Pulled::Ended(_) => break,
                Pulled::Empty | Pulled::Flushing => tokio::task::yield_now().await,
            }
        }
    });

    // Anchor the index on the slow early stream, then aim deep into the
    // fast region.
    let mut seen = 0;
    while seen < 20 {
        match tokio::time::timeout(Duration::from_secs(5), rx.recv()).await {
            Ok(Some(_)) => seen += 1,
            Ok(None) => panic!("stream ended before the seek could be issued"),
            Err(_) => panic!("no frames within 5s; got {seen}"),
        }
    }

    let target = ClockTime::from_secs(15);
    let seek = SeekEvent::new_time(target)
        .with_flags(SeekFlags::FLUSH | SeekFlags::KEY_UNIT | SeekFlags::ACCURATE);
    assert!(handle.seek(seek).await, "the seek was dispatched");

    // The intermediate rounds' mis-landed frames are epoch-stale and shed;
    // wait for a frame near the target.
    let mut landed = None;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    while tokio::time::Instant::now() < deadline {
        match tokio::time::timeout(Duration::from_secs(5), rx.recv()).await {
            Ok(Some(pts)) if pts >= ClockTime::from_millis(14_400) => {
                landed = Some(pts);
                break;
            }
            Ok(Some(_)) => {}
            Ok(None) => break,
            Err(_) => break,
        }
    }
    let landed = landed.expect("no frame near the accurate target arrived");
    assert!(
        landed <= ClockTime::from_millis(15_700),
        "landed at {landed}, past the 15s target's tolerance"
    );

    // A frame near the target is not yet the end of the seek. A round that
    // lands within reach of the target but outside the refinement threshold
    // — 14.3 s, say — delivers its first frames before the corrected seek
    // flushes them, and one of those is what the loop above may have seen.
    // Stopping there stops the pipeline mid-refinement, with the completion
    // never posted: this test did exactly that, about one run in eight on a
    // loaded machine, from the day the demuxer stopped reading ahead of its
    // own arena (#342) and the rounds began landing where they do now. So
    // wait for the completion itself; the puller keeps the stream moving.
    let mut time_dones = Vec::new();
    let collect = |bus: &mut parallax::pipeline::bus::Bus, into: &mut Vec<Option<u64>>| {
        while let Some(msg) = bus.poll() {
            if let MessageKind::SeekDone {
                format, position, ..
            } = msg.kind
                && format == SegmentFormat::Time
            {
                into.push(position);
            }
        }
    };
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    while time_dones.is_empty() && tokio::time::Instant::now() < deadline {
        collect(&mut bus, &mut time_dones);
        while rx.try_recv().is_ok() {}
        tokio::time::sleep(Duration::from_millis(2)).await;
    }

    handle.stop();
    let _ = puller.await;
    handle.wait().await.unwrap();

    // Exactly one TIME completion, reported near the target — the refinement
    // rounds held it back until the landing was worth reporting.
    collect(&mut bus, &mut time_dones);
    assert_eq!(
        time_dones.len(),
        1,
        "refinement must complete once: {time_dones:?}"
    );
    let position = time_dones[0].expect("the demuxer reported where it landed");
    assert!(
        (14_400_000_000..=15_700_000_000).contains(&position),
        "SeekDone reported {position} ns — the ACCURATE landing missed 15s"
    );
}

/// A seek issued before the index has anything in it must not be answered
/// with a made-up offset. The demuxer refuses, the seek travels on to
/// `FileSrc`, which cannot service a TIME seek either — and the pipeline says
/// so instead of silently landing somewhere wrong.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_seek_before_any_pcr_is_refused_rather_than_guessed() {
    let file = fixture();

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", FileSrc::new(file.path()));
    let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
    let sink = AppSink::with_max_buffers(4).drop_on_full(true);
    let sink_handle = sink.handle();
    let snk = pipeline.add_async_sink("sink", sink);
    pipeline.link(src, demux).unwrap();
    pipeline.link_pads(demux, "video", snk, "sink").unwrap();

    let executor = Executor::new();
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();

    // Immediately, before a single buffer has been demuxed.
    handle.seek_time(ClockTime::from_secs(5)).await;

    handle.stop();
    let _ = sink_handle;
    handle.wait().await.unwrap();

    // No TIME completion was posted: nothing claimed to have landed anywhere.
    while let Some(msg) = bus.poll() {
        if let MessageKind::SeekDone { format, .. } = msg.kind {
            assert_ne!(
                format,
                SegmentFormat::Time,
                "an unindexed seek must not report a TIME landing"
            );
        }
    }
}

/// The same seek, with an index of the head carried over from a demuxer that
/// read it (#947) — as an application has that probed the file first. It is
/// answered before this demuxer has been fed, and before the file is open.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_seek_before_any_data_lands_with_an_index_from_the_probe() {
    use parallax::elements::TsDemux;

    let file = fixture();
    let bytes = std::fs::read(file.path()).unwrap();
    let mut probe = TsDemux::new();
    probe.push(&bytes[..64 * 1024]).unwrap();
    probe.set_stream_total(Some(bytes.len() as u64));
    let demux = TsDemux::new().with_index(probe.index().clone());

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", FileSrc::new(file.path()).with_chunk_size(100 * 188));
    let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::with_demux(demux));
    let sink = AppSink::with_max_buffers(4);
    let sink_handle = sink.handle();
    let snk = pipeline.add_async_sink("sink", sink);
    pipeline.link(src, demux).unwrap();
    pipeline.link_pads(demux, "video", snk, "sink").unwrap();

    let mut handle = Executor::new().start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();
    handle.pause();
    let target = ClockTime::from_secs(5);
    assert!(handle.seek_time(target).await, "the seek was dispatched");
    handle.resume();

    // Read on until the landing is reported. What was made before the seek
    // arrived comes first, if anything was.
    let landed = tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            while let Some(msg) = bus.poll() {
                if let MessageKind::SeekDone {
                    format: SegmentFormat::Time,
                    position,
                    ..
                } = msg.kind
                {
                    return position;
                }
            }
            match sink_handle.pull_buffer().await {
                Pulled::Buffer(_) | Pulled::Flushing => {}
                Pulled::Empty => tokio::task::yield_now().await,
                Pulled::Ended(reason) => panic!("ended with no landing: {reason:?}"),
            }
        }
    })
    .await
    .expect("the seek lands");
    let landed = landed.expect("a measured landing") as u64;
    assert!(
        landed.abs_diff(target.nanos()) <= 1_000_000_000,
        "landed at {landed} ns"
    );
    handle.stop();
    while !matches!(sink_handle.pull_buffer().await, Pulled::Ended(_)) {}
    handle.wait().await.unwrap();
}

/// #165: a fed demuxer's pads re-anchor with the translated seek's shape.
///
/// Two regressions pinned here. A flushing rate-2.0 TIME seek must come back
/// out of the demuxer's video pad as a Time segment carrying rate 2.0 — the
/// re-anchor used to be a hardcoded rate-1.0 `initial_segment_for`, so every
/// fed demuxer silently dropped trick-play rate. And a follow-up NON-flushing
/// seek must produce a new pad segment at all (pads only re-anchored on
/// FlushStop, which a queued seek never sends) with `base` = the running time
/// already consumed, taken at the in-band byte-Segment boundary so running
/// time stays monotonic across the queued handoff.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_fed_demuxer_reanchors_with_rate_and_base() {
    use std::sync::{Arc, Mutex};

    use parallax::event::{Event, SeekEvent, SeekFlags, SegmentEvent};
    use parallax::pipeline::probe::{PadRef, ProbeData, ProbeReturn, ProbeType};

    let file = fixture();
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", FileSrc::new(file.path()).with_chunk_size(100 * 188));
    let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
    let sink = AppSink::with_max_buffers(4);
    let sink_handle = sink.handle();
    let snk = pipeline.add_async_sink("sink", sink);
    pipeline.link(src, demux).unwrap();
    pipeline.link_pads(demux, "video", snk, "sink").unwrap();

    // The demuxer's own pad segments. The upstream byte segment is swallowed
    // before src-pad probes, so only Time re-anchors land here.
    let segments: Arc<Mutex<Vec<SegmentEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let segments_probe = segments.clone();
    let _ = pipeline.add_probe(PadRef::src(demux), ProbeType::EVENT_DOWN, move |data| {
        if let ProbeData::Event(Event::Segment(seg)) = data
            && seg.format == SegmentFormat::Time
        {
            segments_probe.lock().unwrap().push(seg.clone());
        }
        ProbeReturn::Ok
    });

    let executor = Executor::new();
    let handle = executor.start(&mut pipeline).unwrap();

    // Pull in the background, paced (see a_fed_ts_demuxer_seeks_in_time).
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let puller = tokio::spawn(async move {
        loop {
            match sink_handle.pull_buffer().await {
                Pulled::Buffer(b) => {
                    if tx.send(b.metadata().pts).is_err() {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
                Pulled::Ended(_) => break,
                Pulled::Empty | Pulled::Flushing => tokio::task::yield_now().await,
            }
        }
    });

    let mut seen = 0;
    while seen < 20 {
        match tokio::time::timeout(Duration::from_secs(5), rx.recv()).await {
            Ok(Some(_)) => seen += 1,
            Ok(None) => panic!("stream ended before the first seek"),
            Err(_) => panic!("no frames within 5s; got {seen}"),
        }
    }

    // Flushing trick-play seek: 2x from 7s.
    let seek = SeekEvent::new_time(ClockTime::from_secs(7)).with_rate(2.0);
    assert!(handle.seek(seek).await, "the flushing seek was dispatched");

    // Drain until post-seek data lands.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    let mut landed = false;
    while tokio::time::Instant::now() < deadline {
        match tokio::time::timeout(Duration::from_secs(5), rx.recv()).await {
            Ok(Some(pts)) if pts >= ClockTime::from_secs(6) => {
                landed = true;
                break;
            }
            Ok(Some(_)) => {}
            _ => break,
        }
    }
    assert!(landed, "no frame at or after the 7s target arrived");

    let trick_seg = segments
        .lock()
        .unwrap()
        .last()
        .cloned()
        .expect("a re-anchor segment after the flushing seek");
    assert_eq!(
        trick_seg.rate, 2.0,
        "the pad re-anchor carries the translated seek's rate: {trick_seg:?}"
    );
    assert_eq!(trick_seg.base, 0, "a flushing seek restarts running time");
    assert!(
        (6_000_000_000..=9_000_000_000).contains(&trick_seg.start),
        "re-anchor starts near the 7s target: {trick_seg:?}"
    );
    let n_before = segments.lock().unwrap().len();

    // Queued (non-flushing) seek back to 2s at rate 1.0. Nothing is flushed:
    // the source's byte segment rides FIFO behind the queued data and the
    // pad re-anchors exactly at that boundary.
    let queued = SeekEvent::new_time(ClockTime::from_secs(2)).with_flags(SeekFlags::KEY_UNIT); // no FLUSH
    assert!(handle.seek(queued).await, "the queued seek was dispatched");

    // Post-seek data shows up as a PTS drop back below 5s.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    let mut dropped_back = false;
    while tokio::time::Instant::now() < deadline {
        match tokio::time::timeout(Duration::from_secs(5), rx.recv()).await {
            Ok(Some(pts)) if pts <= ClockTime::from_secs(5) => {
                dropped_back = true;
                break;
            }
            Ok(Some(_)) => {}
            _ => break,
        }
    }
    assert!(dropped_back, "no post-seek frame near 2s arrived");

    handle.stop();
    let _ = puller.await;
    handle.wait().await.unwrap();

    let segs = segments.lock().unwrap().clone();
    assert!(
        segs.len() > n_before,
        "a NON-flushing translated seek re-anchors the pad (got {} segments, had {n_before})",
        segs.len()
    );
    let queued_seg = &segs[n_before];
    assert_eq!(queued_seg.rate, 1.0, "rate restored: {queued_seg:?}");
    assert!(
        queued_seg.base > 0,
        "the queued re-anchor accumulates consumed running time: {queued_seg:?}"
    );
    assert!(
        (500_000_000..=4_000_000_000).contains(&queued_seg.start),
        "re-anchor starts near the 2s target: {queued_seg:?}"
    );
    // Monotonic across the boundary: mapping the new segment's own start
    // through it must not run backwards past the base it inherited.
    let mapped = queued_seg
        .to_running_time(ClockTime::from_nanos(queued_seg.start as u64))
        .nanos() as i64;
    assert!(
        mapped >= queued_seg.base,
        "running time continues from the accumulated base ({mapped} < {})",
        queued_seg.base
    );
}

/// A file that plays nothing until told to, and says when it has been asked
/// to seek — so "before the first buffer" is a state, not a race.
struct Gated {
    inner: FileSrc,
    open: std::sync::Arc<std::sync::atomic::AtomicBool>,
    asked: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl parallax::element::Source for Gated {
    fn produce(
        &mut self,
        ctx: &mut parallax::element::ProduceContext,
    ) -> parallax::error::Result<parallax::element::ProduceResult> {
        if !self.open.load(std::sync::atomic::Ordering::Acquire) {
            return Ok(parallax::element::ProduceResult::WouldBlock);
        }
        self.inner.produce(ctx)
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn handle_upstream_event(
        &mut self,
        event: &parallax::event::Event,
    ) -> parallax::event::EventResult {
        let answer = self.inner.handle_upstream_event(event);
        self.asked.store(true, std::sync::atomic::Ordering::Release);
        answer
    }

    fn is_seekable(&self) -> bool {
        self.inner.is_seekable()
    }

    fn query_duration(&self) -> Option<parallax::pipeline::seek::DurationQuery> {
        self.inner.query_duration()
    }
}

/// #346: a TIME seek that arrives before any data has nothing to be
/// translated from — no index, and not yet a word from the source about
/// what it counts in — so the demuxer passes it on as it is. A source that
/// counts in time takes it. A file does not, and then **nothing happened**:
/// the stream opens at its beginning, in a segment that begins where the
/// stream does.
///
/// The second half is the one that needed a test. The demuxer's task had
/// noted a seek on its way upstream, and the next segment to come down was
/// the file's ordinary opening one; taken for the seek's answer, it would
/// have re-anchored the pads around a target nobody went to, and every frame
/// before that target would have been out of segment.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_time_seek_no_source_took_leaves_the_stream_alone() {
    use parallax::event::{Event, SeekEvent};
    use parallax::pipeline::probe::{PadRef, ProbeData, ProbeReturn, ProbeType};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    let file = fixture();
    let (open, asked) = (
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
    );
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "src",
        Gated {
            inner: FileSrc::new(file.path()),
            open: open.clone(),
            asked: asked.clone(),
        },
    );
    let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
    let sink = AppSink::with_max_buffers(4);
    let sink_handle = sink.handle();
    let snk = pipeline.add_async_sink("sink", sink);
    pipeline.link(src, demux).unwrap();
    pipeline.link_pads(demux, "video", snk, "sink").unwrap();
    let starts = Arc::new(Mutex::new(Vec::new()));
    let seen = starts.clone();
    let _ = pipeline.add_probe(PadRef::sink(snk), ProbeType::EVENT_DOWN, move |data| {
        if let ProbeData::Event(Event::Segment(segment)) = data {
            seen.lock().unwrap().push(segment.start);
        }
        ProbeReturn::Ok
    });

    let executor = Executor::new();
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();

    // Dispatched — the file is seekable, in bytes — and refused by everyone.
    assert!(
        handle
            .seek(SeekEvent::new_time(ClockTime::from_secs(12)))
            .await
    );
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !asked.load(Ordering::Acquire) {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the seek never reached the source"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    open.store(true, Ordering::Release);

    let first = loop {
        let pulled = tokio::time::timeout(Duration::from_secs(10), sink_handle.pull_buffer())
            .await
            .expect("a frame within ten seconds");
        match pulled {
            Pulled::Buffer(buffer) => break buffer.metadata().pts,
            Pulled::Ended(_) => panic!("ended with nothing played"),
            Pulled::Empty | Pulled::Flushing => tokio::task::yield_now().await,
        }
    };
    assert_eq!(first, ClockTime::ZERO, "the stream opens at its beginning");
    assert_eq!(
        starts.lock().unwrap().as_slice(),
        [0],
        "in a segment that begins there"
    );
    while let Some(message) = bus.poll() {
        assert!(
            !matches!(message.kind, MessageKind::SeekDone { .. }),
            "no seek was done"
        );
    }
    handle.stop();
}

/// A transport stream that arrives *stamped* — off a socket, each buffer
/// timed at arrival — has a Time segment on its way into the demuxer too.
struct Stamped {
    inner: FileSrc,
    produced: u64,
}

impl parallax::element::Source for Stamped {
    fn produce(
        &mut self,
        ctx: &mut parallax::element::ProduceContext,
    ) -> parallax::error::Result<parallax::element::ProduceResult> {
        // Arrival times, from somewhere that has nothing to do with the
        // stream: five hundred seconds in, ten milliseconds apart.
        let stamp = ClockTime::from_millis(500_000 + self.produced * 10);
        let produced = match self.inner.produce(ctx)? {
            parallax::element::ProduceResult::OwnBuffer(mut buffer) => {
                buffer.metadata_mut().pts = stamp;
                parallax::element::ProduceResult::OwnBuffer(buffer)
            }
            other => {
                ctx.set_pts(stamp);
                other
            }
        };
        self.produced += 1;
        Ok(produced)
    }

    fn name(&self) -> &str {
        "stamped"
    }
}

/// #346 maps a demuxer's timestamps onto its source's Time segment — when
/// that segment says where the *content* is, which only a source that
/// stamps nothing can mean by it (`HlsSrc`). A source that stamps its
/// buffers has a Time segment as well, and that one is about the stamps:
/// arrival times. Mapped onto those, the position of a stream off a socket
/// would be the wall clock it arrived by.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stamped_source_does_not_move_the_position() {
    use parallax::event::Event;
    use parallax::pipeline::probe::{PadRef, ProbeData, ProbeReturn, ProbeType};
    use std::sync::{Arc, Mutex};

    let file = fixture();
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "src",
        Stamped {
            inner: FileSrc::new(file.path()),
            produced: 0,
        },
    );
    let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
    let sink = AppSink::with_max_buffers(4);
    let sink_handle = sink.handle();
    let snk = pipeline.add_async_sink("sink", sink);
    pipeline.link(src, demux).unwrap();
    pipeline.link_pads(demux, "video", snk, "sink").unwrap();
    // What goes into the demuxer, and what comes out of it.
    let (into, out) = (
        Arc::new(Mutex::new(Vec::new())),
        Arc::new(Mutex::new(Vec::new())),
    );
    for (pad, seen) in [
        (PadRef::sink(demux), into.clone()),
        (PadRef::sink(snk), out.clone()),
    ] {
        let _ = pipeline.add_probe(pad, ProbeType::EVENT_DOWN, move |data| {
            if let ProbeData::Event(Event::Segment(segment)) = data {
                seen.lock()
                    .unwrap()
                    .push((segment.format, segment.start, segment.position));
            }
            ProbeReturn::Ok
        });
    }

    let executor = Executor::new();
    let handle = executor.start(&mut pipeline).unwrap();
    for _ in 0..10 {
        loop {
            let pulled = tokio::time::timeout(Duration::from_secs(10), sink_handle.pull_buffer())
                .await
                .expect("a frame within ten seconds");
            match pulled {
                Pulled::Buffer(_) => break,
                Pulled::Ended(_) => panic!("ended early"),
                Pulled::Empty | Pulled::Flushing => tokio::task::yield_now().await,
            }
        }
    }

    // The premise: the source's segment is in time, at its own stamps.
    assert_eq!(
        into.lock().unwrap().as_slice(),
        [(SegmentFormat::Time, 500_000_000_000, 500_000_000_000)]
    );
    // And the demuxer's is the stream's: it begins at the stream's first
    // timestamp and says nothing else about where that is.
    assert_eq!(
        out.lock().unwrap().as_slice(),
        [(SegmentFormat::Time, 0, 0)]
    );
    let position = handle.position();
    assert!(
        position < ClockTime::from_secs(2),
        "position {position} is an arrival time"
    );
    handle.stop();
}

/// #391: a file small enough to sit whole in the pipeline's links is read to
/// the end, and both the source and the demuxer have passed their end on,
/// before the seek reaches them. It is still translated and still lands:
/// neither task has finished while the sink is still playing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_seek_after_the_whole_file_was_read_is_translated_and_lands() {
    const SHORT: u64 = 50; // two seconds
    let config = TsMuxConfig::new()
        .add_track(TsMuxTrack::new(VIDEO_PID, TsMuxStreamType::H264).video())
        .psi_interval(10)
        .pcr_interval_ms(40);
    let mut mux = TsMux::new(config);
    let mut bytes = Vec::new();
    for frame in 0..SHORT {
        let pts = ClockTime::from_nanos(frame * 1_000_000_000 / FPS);
        let payload = vec![(frame % 251) as u8; 300];
        bytes.extend(
            mux.write_pes(VIDEO_PID, &payload, Some(pts), Some(pts))
                .unwrap(),
        );
    }
    let mut file = NamedTempFile::new().unwrap();
    std::io::Write::write_all(file.as_file_mut(), &bytes).unwrap();

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", FileSrc::new(file.path()).with_chunk_size(20 * 188));
    let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
    // One buffer and the sink waits inside `consume` until it is pulled.
    let sink = AppSink::with_max_buffers(1);
    let pull = sink.handle();
    let snk = pipeline.add_async_sink("sink", sink);
    pipeline.link(src, demux).unwrap();
    pipeline.link_pads(demux, "video", snk, "sink").unwrap();
    let demuxed = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let counter = demuxed.clone();
    let _ = pipeline.add_probe(
        parallax::pipeline::probe::PadRef::src(demux),
        parallax::pipeline::probe::ProbeType::BUFFER,
        move |_| {
            counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            parallax::pipeline::probe::ProbeReturn::Ok
        },
    );

    let executor = Executor::with_config(
        parallax::pipeline::ExecutorConfig::default().with_channel_capacity(128),
    );
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();

    // Every access unit but the last demuxed: the file has been read to its
    // end. (The last leaves with the end itself, in the drain: a video PES
    // has no length, and only the end of the file says it is complete.)
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while demuxed.load(std::sync::atomic::Ordering::SeqCst) < SHORT - 1 {
        assert!(
            std::time::Instant::now() < deadline,
            "the file was not read: {} demuxed",
            demuxed.load(std::sync::atomic::Ordering::SeqCst)
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::sleep(Duration::from_millis(50)).await;

    assert!(handle.seek_time(ClockTime::from_millis(1_200)).await);
    let mut pts = Vec::new();
    let reason = loop {
        match pull.pull_buffer().await {
            Pulled::Buffer(buffer) => pts.push(buffer.metadata().pts.millis()),
            Pulled::Flushing | Pulled::Empty => tokio::task::yield_now().await,
            Pulled::Ended(reason) => break reason,
        }
    };
    tokio::time::timeout(Duration::from_secs(5), handle.wait())
        .await
        .expect("the run winds down")
        .unwrap();

    let mut time_done = Vec::new();
    while let Some(msg) = bus.poll() {
        if let MessageKind::SeekDone { format, .. } = msg.kind
            && format == SegmentFormat::Time
        {
            time_done.push(());
        }
    }
    assert_eq!(time_done.len(), 1, "answered once, in the format asked in");
    assert!(
        matches!(reason, parallax::pipeline::EndReason::Eos),
        "{reason:?}"
    );
    assert_eq!(pts.last(), Some(&1_960), "it ends at the end: {pts:?}");
    // Frames 40 ms apart until the flush caught up with what was queued,
    // then near the target, then on to the end. Played through, the
    // cadence never breaks.
    let jump = pts
        .windows(2)
        .position(|w| w[1] != w[0] + 40)
        .unwrap_or_else(|| panic!("the stream played through: {pts:?}"));
    let landing = pts[jump + 1];
    assert!(
        (1_000..=1_600).contains(&landing),
        "landed at {landing} ms, not near 1.2 s: {pts:?}"
    );
    assert!(
        pts[jump + 1..].windows(2).all(|w| w[1] == w[0] + 40),
        "and from there, every frame to the end: {pts:?}"
    );
}

/// A file source that takes its time over a refinement round — a seek
/// whose epoch is not its seqnum's first (`SeekEvent::epoch`) — so the
/// round is on its way, and recorded nowhere but by whoever sent it, for
/// long enough that the sink reaches the end in front of it. The wait is
/// `block_in_place`, so the worker's other tasks move to another thread
/// rather than wait with it.
struct Slow(FileSrc);

impl parallax::element::Source for Slow {
    fn produce(
        &mut self,
        ctx: &mut parallax::element::ProduceContext,
    ) -> parallax::error::Result<parallax::element::ProduceResult> {
        self.0.produce(ctx)
    }

    fn name(&self) -> &str {
        self.0.name()
    }

    fn handle_upstream_event(
        &mut self,
        event: &parallax::event::Event,
    ) -> parallax::event::EventResult {
        if let parallax::event::Event::Seek(seek) = event
            && seek.epoch() % 16 != 0
        {
            tokio::task::block_in_place(|| std::thread::sleep(Duration::from_millis(600)));
        }
        self.0.handle_upstream_event(event)
    }

    fn is_seekable(&self) -> bool {
        self.0.is_seekable()
    }

    fn query_duration(&self) -> Option<parallax::pipeline::seek::DurationQuery> {
        self.0.query_duration()
    }
}

/// #391, as #398's review found it: an ACCURATE refinement round is a seek
/// no sink sent, and
/// it can be on its way while the end of the stream is too. A short file
/// whose frames grow fast, read whole into the link in front of the
/// demuxer while the demuxer — held back by a one-buffer link — has
/// indexed only its start: a far ACCURATE seek is estimated from the slow
/// early slope, lands short, and is refined. The source reached its end
/// again after the first round's flush, and takes its time over the next
/// round, so the sink holds the first round's end while the next round is
/// recorded only by the demuxer that sent it. It must wait for that
/// round's flush rather than end the run on the mis-landing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_refinement_round_after_the_end_still_lands() {
    use parallax::event::{SeekEvent, SeekFlags};
    use parallax::pipeline::LinkPolicy;

    const SHORT: u64 = 75; // three seconds
    let config = TsMuxConfig::new()
        .add_track(TsMuxTrack::new(VIDEO_PID, TsMuxStreamType::H264).video())
        .psi_interval(10)
        .pcr_interval_ms(40);
    let mut mux = TsMux::new(config);
    let mut bytes = Vec::new();
    for frame in 0..SHORT {
        let pts = ClockTime::from_nanos(frame * 1_000_000_000 / FPS);
        // 64 B to 33 kB: the byte curve is a cubic in time.
        let payload = vec![(frame % 251) as u8; 64 + 6 * (frame * frame) as usize];
        bytes.extend(
            mux.write_pes(VIDEO_PID, &payload, Some(pts), Some(pts))
                .unwrap(),
        );
    }
    let total = bytes.len() as u64;
    let mut file = NamedTempFile::new().unwrap();
    std::io::Write::write_all(file.as_file_mut(), &bytes).unwrap();

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source(
        "src",
        Slow(FileSrc::new(file.path()).with_chunk_size(350 * 188)),
    );
    let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
    let sink = AppSink::with_max_buffers(1);
    let pull = sink.handle();
    let snk = pipeline.add_async_sink("sink", sink);
    // Room for the whole file in front of the demuxer, one buffer behind it.
    pipeline
        .link_pads_full(src, "src", demux, "sink", LinkPolicy::Block, Some(64))
        .unwrap();
    pipeline
        .link_pads_full(demux, "video", snk, "sink", LinkPolicy::Block, Some(1))
        .unwrap();
    let demuxed = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let out = demuxed.clone();
    let _ = pipeline.add_probe(
        parallax::pipeline::probe::PadRef::src(demux),
        parallax::pipeline::probe::ProbeType::BUFFER,
        move |_| {
            out.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            parallax::pipeline::probe::ProbeReturn::Ok
        },
    );
    let read = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let counter = read.clone();
    let _ = pipeline.add_probe(
        parallax::pipeline::probe::PadRef::src(src),
        parallax::pipeline::probe::ProbeType::BUFFER,
        move |data| {
            if let parallax::pipeline::probe::ProbeData::Buffer(buffer) = data {
                counter.fetch_add(buffer.len() as u64, std::sync::atomic::Ordering::SeqCst);
            }
            parallax::pipeline::probe::ProbeReturn::Ok
        },
    );

    let executor = Executor::new();
    let mut handle = executor.start(&mut pipeline).unwrap();
    let mut bus = handle.take_bus().unwrap();

    // The whole file read, nothing pulled. The demuxer has taken the first
    // chunk (frames to 1.2 s), indexed all of it, and is stuck routing its
    // frames into the one-buffer link: it reaches its loop head again only
    // after some thirty pulls, and the sink, biased to its inbox, forwards
    // the seek at the first. So the seek is translated from the first
    // chunk's anchors, whatever the scheduling — the slow start of the
    // curve — and lands short (at 1.96 s) by more than the refinement
    // threshold.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while read.load(std::sync::atomic::Ordering::SeqCst) < total {
        assert!(
            std::time::Instant::now() < deadline,
            "the file was not read: {} of {total}",
            read.load(std::sync::atomic::Ordering::SeqCst)
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::sleep(Duration::from_millis(50)).await;
    let held = demuxed.load(std::sync::atomic::Ordering::SeqCst);
    assert!(
        held <= 8,
        "precondition: the demuxer should be held at the start of the first chunk, \
         and {held} frames are out — the link behind it holds more than it did"
    );

    let target = ClockTime::from_millis(2_600);
    let seek = SeekEvent::new_time(target)
        .with_flags(SeekFlags::FLUSH | SeekFlags::KEY_UNIT | SeekFlags::ACCURATE);
    let started = std::time::Instant::now();
    assert!(handle.seek(seek).await, "the seek was dispatched");
    let mut pts = Vec::new();
    let reason = loop {
        match pull.pull_buffer().await {
            Pulled::Buffer(buffer) => pts.push(buffer.metadata().pts.millis()),
            Pulled::Flushing | Pulled::Empty => tokio::task::yield_now().await,
            Pulled::Ended(reason) => break reason,
        }
    };
    tokio::time::timeout(Duration::from_secs(5), handle.wait())
        .await
        .expect("the run winds down")
        .unwrap();
    let took = started.elapsed();

    let (mut time_done, mut rounds) = (Vec::new(), 0);
    while let Some(msg) = bus.poll() {
        if let MessageKind::SeekDone {
            format, position, ..
        } = msg.kind
        {
            match format {
                SegmentFormat::Time => time_done.push(position),
                SegmentFormat::Bytes => rounds += 1,
                _ => {}
            }
        }
    }
    assert!(
        rounds >= 2,
        "precondition not met: {rounds} round(s) placed — the first landing was \
         close enough to stop at, so no refinement round ran and nothing was \
         tested; the estimator changed, and the target or the curve should follow"
    );
    assert!(
        matches!(reason, parallax::pipeline::EndReason::Eos),
        "{reason:?}"
    );
    assert_eq!(time_done.len(), 1, "answered once, when refinement stopped");
    let landed = time_done[0].expect("a landing") / 1_000_000;
    assert!(
        (2_100..=3_000).contains(&landed),
        "SeekDone at {landed} ms, not near 2.6 s"
    );
    assert_eq!(pts.last(), Some(&2_960), "it ends at the end: {pts:?}");
    assert!(
        took < Duration::from_secs(8),
        "{took:?}: the run ended by the backstop, not by the flush it waited for"
    );
}

/// A paused seek through a fed demuxer shows its picture (#950). The demuxer
/// is not gated; what has to go on is the file source above it, which hears
/// of a sink two tasks down, whoever answered the seek and however many
/// rounds it took.
///
/// A picture near the place, not the one at it: the demuxer finds its way by
/// byte rate, and calls half a second off an ACCURATE seek's landing. A
/// landing behind the target leaves the next keyframe for the first picture.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_paused_seek_through_a_fed_demuxer_shows_its_picture() {
    use parallax::elements::AppVideoSink;
    use parallax::event::{SeekEvent, SeekFlags};

    async fn until(mut cond: impl FnMut() -> bool, what: &str) {
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while !cond() {
            assert!(std::time::Instant::now() < deadline, "no {what}");
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }

    let file = fixture();
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", FileSrc::new(file.path()).with_chunk_size(20 * 188));
    let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
    let decode = pipeline.add_transform("decode", StubDecoder::new());
    let sink = AppVideoSink::new().with_sync(true);
    let mailbox = sink.mailbox();
    let display = pipeline.add_async_sink("display", sink);
    pipeline.link(src, demux).unwrap();
    pipeline.link_pads(demux, "video", decode, "sink").unwrap();
    pipeline.link(decode, display).unwrap();
    let handle = Executor::new().start(&mut pipeline).unwrap();

    let shown = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let (screen, drained) = (shown.clone(), mailbox.clone());
    let host = tokio::spawn(async move {
        while drained.end_reason().is_none() {
            if let Some(clock) = drained.clock() {
                while let Some(frame) = drained.take_due(clock.now(), Duration::from_millis(40)) {
                    screen.lock().unwrap().push(frame.frame.data.metadata().pts);
                }
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    });
    let count = || shown.lock().unwrap().len();
    // Far enough for the demuxer to have measured the byte rate.
    until(|| count() >= 10, "playback").await;
    handle.pause();
    tokio::time::sleep(Duration::from_millis(100)).await;

    let accurate = SeekFlags::FLUSH | SeekFlags::KEY_UNIT | SeekFlags::ACCURATE;
    for (secs, flags) in [(7, None), (3, Some(accurate)), (12, Some(accurate))] {
        let before = count();
        let target = ClockTime::from_secs(secs);
        let mut seek = SeekEvent::new_time(target);
        if let Some(flags) = flags {
            seek = seek.with_flags(flags);
        }
        assert!(handle.seek(seek).await);
        until(|| count() > before, "picture while paused").await;
        // A refinement round is a flush of its own and brings its picture.
        tokio::time::sleep(Duration::from_millis(200)).await;
        let last = *shown.lock().unwrap().last().unwrap();
        let off = last.nanos().abs_diff(target.nanos());
        assert!(off <= 1_000_000_000, "{last} for a seek to {target}");
        let settled = count();
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(count(), settled, "and then it holds");
        assert!(handle.is_paused());
        assert_eq!(handle.position(), last);
    }

    let before = count();
    handle.resume();
    until(|| count() >= before + 5, "playback after the resume").await;
    handle.stop();
    handle.wait().await.unwrap();
    host.await.unwrap();
}
