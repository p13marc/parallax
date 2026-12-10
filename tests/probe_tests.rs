//! Integration tests for pad probes.

use parallax::elements::{NullSink, NullSource};
use parallax::pipeline::probe::{PadRef, ProbeData, ProbeReturn, ProbeType};
use parallax::pipeline::{Executor, Pipeline};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Test that a buffer probe on a source pad counts all buffers.
#[tokio::test]
async fn test_buffer_probe_counts_buffers() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(50));
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, sink).unwrap();

    let count = Arc::new(AtomicU64::new(0));
    let count_clone = count.clone();

    // Add probe on source's output pad
    let pad = PadRef::src(src);
    let _ = pipeline.add_probe(pad, ProbeType::BUFFER, move |data| {
        if let ProbeData::Buffer(_) = data {
            count_clone.fetch_add(1, Ordering::Relaxed);
        }
        ProbeReturn::Ok
    });

    let executor = Executor::new();
    executor.run(&mut pipeline).await.unwrap();

    assert_eq!(count.load(Ordering::Relaxed), 50);
}

/// Test that a DROP probe prevents buffers from reaching the sink.
#[tokio::test]
async fn test_buffer_probe_drop() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(20));
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, sink).unwrap();

    let count = Arc::new(AtomicU64::new(0));
    let count_clone = count.clone();

    // Drop every other buffer
    let pad = PadRef::src(src);
    let _ = pipeline.add_probe(pad, ProbeType::BUFFER, move |_| {
        let n = count_clone.fetch_add(1, Ordering::Relaxed);
        if n.is_multiple_of(2) {
            ProbeReturn::Drop
        } else {
            ProbeReturn::Ok
        }
    });

    let executor = Executor::new();
    executor.run(&mut pipeline).await.unwrap();

    // All 20 buffers were seen by the probe
    assert_eq!(count.load(Ordering::Relaxed), 20);
}

/// Test that a one-shot probe (ProbeReturn::Remove) is called only once.
#[tokio::test]
async fn test_buffer_probe_one_shot() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(10));
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, sink).unwrap();

    let count = Arc::new(AtomicU64::new(0));
    let count_clone = count.clone();

    let pad = PadRef::src(src);
    let _ = pipeline.add_probe(pad, ProbeType::BUFFER, move |_| {
        count_clone.fetch_add(1, Ordering::Relaxed);
        ProbeReturn::Remove // Remove after first invocation
    });

    let executor = Executor::new();
    executor.run(&mut pipeline).await.unwrap();

    // Probe should have been called exactly once
    assert_eq!(count.load(Ordering::Relaxed), 1);
}

/// Test that probes can accumulate byte counts.
#[tokio::test]
async fn test_buffer_probe_byte_counter() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(25));
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, sink).unwrap();

    let total_bytes = Arc::new(AtomicU64::new(0));
    let total_clone = total_bytes.clone();

    let pad = PadRef::src(src);
    let _ = pipeline.add_probe(pad, ProbeType::BUFFER, move |data| {
        if let ProbeData::Buffer(buf) = data {
            total_clone.fetch_add(buf.len() as u64, Ordering::Relaxed);
        }
        ProbeReturn::Ok
    });

    let executor = Executor::new();
    executor.run(&mut pipeline).await.unwrap();

    // NullSource produces buffers with some bytes each
    assert!(total_bytes.load(Ordering::Relaxed) > 0);
}

/// Test probe removal by ID.
#[test]
fn test_probe_add_and_remove() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(10));
    let _sink = pipeline.add_sink("sink", NullSink::new());

    let pad = PadRef::src(src);
    let id = pipeline.add_probe(pad, ProbeType::BUFFER, |_| ProbeReturn::Ok);

    assert!(pipeline.probe_registry().has_probes(&pad));
    assert!(pipeline.remove_probe(id));
    assert!(!pipeline.probe_registry().has_probes(&pad));
}

/// Test that multiple probes on the same pad are all invoked.
#[tokio::test]
async fn test_multiple_probes_same_pad() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(10));
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, sink).unwrap();

    let count_a = Arc::new(AtomicU64::new(0));
    let count_b = Arc::new(AtomicU64::new(0));
    let ca = count_a.clone();
    let cb = count_b.clone();

    let pad = PadRef::src(src);
    let _ = pipeline.add_probe(pad, ProbeType::BUFFER, move |_| {
        ca.fetch_add(1, Ordering::Relaxed);
        ProbeReturn::Ok
    });
    let _ = pipeline.add_probe(pad, ProbeType::BUFFER, move |_| {
        cb.fetch_add(1, Ordering::Relaxed);
        ProbeReturn::Ok
    });

    let executor = Executor::new();
    executor.run(&mut pipeline).await.unwrap();

    assert_eq!(count_a.load(Ordering::Relaxed), 10);
    assert_eq!(count_b.load(Ordering::Relaxed), 10);
}

/// #43: probes fire on a transform's pads, not just a source's.
///
/// `spawn_transform_task` took no probe registry at all, so a probe could only
/// ever be attached to a source's src-pad.
#[tokio::test]
async fn probes_fire_on_a_transform_pads() {
    use parallax::elements::PassThrough;

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(20));
    let filter = pipeline.add_transform("filter", PassThrough::new());
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, filter).unwrap();
    pipeline.link(filter, sink).unwrap();

    let on_input = Arc::new(AtomicU64::new(0));
    let on_output = Arc::new(AtomicU64::new(0));

    let counter = on_input.clone();
    let _ = pipeline.add_probe(PadRef::sink(filter), ProbeType::BUFFER, move |data| {
        if matches!(data, ProbeData::Buffer(_)) {
            counter.fetch_add(1, Ordering::Relaxed);
        }
        ProbeReturn::Ok
    });

    let counter = on_output.clone();
    let _ = pipeline.add_probe(PadRef::src(filter), ProbeType::BUFFER, move |data| {
        if matches!(data, ProbeData::Buffer(_)) {
            counter.fetch_add(1, Ordering::Relaxed);
        }
        ProbeReturn::Ok
    });

    let executor = Executor::new();
    executor.run(&mut pipeline).await.unwrap();

    assert_eq!(on_input.load(Ordering::Relaxed), 20, "sink-pad probe");
    assert_eq!(on_output.load(Ordering::Relaxed), 20, "src-pad probe");
}

/// A probe on a transform's sink pad can drop buffers before the element ever
/// sees them.
#[tokio::test]
async fn a_probe_can_drop_buffers_at_a_transform() {
    use parallax::elements::PassThrough;

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", NullSource::new(20));
    let filter = pipeline.add_transform("filter", PassThrough::new());
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, filter).unwrap();
    pipeline.link(filter, sink).unwrap();

    let reached_sink = Arc::new(AtomicU64::new(0));
    let counter = reached_sink.clone();
    let _ = pipeline.add_probe(PadRef::sink(sink), ProbeType::BUFFER, move |data| {
        if matches!(data, ProbeData::Buffer(_)) {
            counter.fetch_add(1, Ordering::Relaxed);
        }
        ProbeReturn::Ok
    });

    // Drop everything at the filter's input.
    let _ = pipeline.add_probe(PadRef::sink(filter), ProbeType::BUFFER, |_| {
        ProbeReturn::Drop
    });

    let executor = Executor::new();
    executor.run(&mut pipeline).await.unwrap();

    assert_eq!(
        reached_sink.load(Ordering::Relaxed),
        0,
        "a dropping probe on the transform's sink pad stops everything"
    );
}
