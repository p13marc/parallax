# Parallax Architecture

This document describes how the pieces of Parallax fit together. Detailed guides for each subsystem are linked throughout.

## Overview

```
┌────────────────────────────────────────────────────────────────────┐
│                            Application                             │
│      Pipeline::parse("...") / programmatic API / typed API         │
└──────────────────────────────┬─────────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────────┐
│  Pipeline (daggy DAG)                                              │
│    nodes = elements (type-erased DynAsyncElement)                  │
│    edges = links (negotiated format + memory type)                 │
│    state machine: Suspended ⇄ Idle ⇄ Running (+ Error)             │
│    caps negotiation · converter policy · clock selection · bus     │
└──────────────────────────────┬─────────────────────────────────────┘
                               │  Executor (auto strategy)
        ┌──────────────────────┴──────────────────────┐
        ▼                                             ▼
┌───────────────────────┐    AsyncRtBridge    ┌───────────────────────┐
│  Tokio runtime        │◄══ lock-free SPSC ═►│  RT data thread(s)    │
│  I/O-bound elements   │    ring + eventfd   │  rt_safe + low-latency│
│  (network, file, …)   │                     │  elements, driver-    │
│                       │                     │  paced cycles         │
└───────────────────────┘                     └───────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────────┐
│  Shared-memory foundation (all CPU buffers are memfd-backed)       │
│  SharedArena · FixedBufferPool · DmaBufSegment · IpcChannel │
│  cross-process refcounts + lock-free release queue in shared mem   │
└────────────────────────────────────────────────────────────────────┘
```

## Crates and layers

Parallax is a small stack of crates, each allowed to depend only on the ones under it:

| Crate | Rule | Holds |
|-------|------|-------|
| `parallax-core` (`parallax-pipeline-core`) | Names no operating system and no runtime: no tokio, no fds, no `Buffer`. Compiled for `wasm32-unknown-unknown` in CI. | The vocabulary: formats and caps, `Metadata`, errors, codec header parsers, timed text, `ClockTime`, the wire code table, the presentation maths, the m3u8 parser. |
| `parallax-media` (`parallax-pipeline-media`, lib `parallax_media`) | The core's rule with one word relaxed: no operating system, no runtime, but it may allocate. Compiled for wasm32 in CI, with and without SIMD. | Code that turns bytes into bytes. Today the converters (`parallax::converters`), the MPEG-TS and packed-audio parsers, the MP4 reader and the fragmented-MP4 parser, and KLV metadata (read and written). The parsers write through `output::UnitStore` so they do not know whose memory it is. |
| the engine (`parallax-pipeline`, lib `parallax`) | Linux. Owns memory and the runtime. | memfd arenas and `Buffer`, the pipeline graph and executor, negotiation, every element, devices, network, plugins. Re-exports the core, so `parallax::format::…` is one path. |
| `parallax-web` | wasm. Depends on the core and the media crate, never the engine. | wasm-bindgen bindings (wire, codec strings, the MPEG-TS and fragmented-MP4 demuxers, KLV) and the browser viewer (zenoh-ts → WebCodecs). |
| `parallax-iced`, `parallax-player` | Applications on the engine. | The Iced video widget and the player. |

**Where this is going** (epic [#446](https://git.marcpardo.eu/marcpardo/parallax/issues/446)). A good deal of the engine only turns bytes into bytes and is out of a browser's reach because of where it lives, not what it does. A third library crate sits between the two. It exists and holds the converters; the rest of its row is still to come:

| Crate | Rule | Receives |
|-------|------|----------|
| `parallax-media` (`parallax-pipeline-media`) | No operating system, no runtime; may allocate. Compiled for wasm32 in CI like the core. | Done: the converters — colourspace, scale, audio convert, resample ([#447](https://git.marcpardo.eu/marcpardo/parallax/issues/447)). Done too: the MPEG-TS, packed-audio, MP4 and fragmented-MP4 parsers, behind a small "give me N writable bytes" trait (`output::UnitStore`) that the engine implements with arena slots. KLV, read and written ([#449](https://git.marcpardo.eu/marcpardo/parallax/issues/449)). To come: the writers (`TsMux`, `FMp4Mux`), behind the same trait ([#448](https://git.marcpardo.eu/marcpardo/parallax/issues/448)). |

The engine keeps thin element wrappers around that crate and re-exports it, so public paths do not move.

Two things are deliberately **not** planned:

- **The executor and `Buffer` on wasm.** Memory is memfd arenas, the executor wants a multi-threaded runtime with timers, and in a browser WebCodecs plus JavaScript already is the pipeline.
- **One crate per element domain.** It would cut build times and CI's feature matrix, at the price of many crates to publish and a reworked factory. To be looked at again once the media crate shows where the seams are.

The same epic removes what the code itself calls legacy: the `Element` trait in favour of `Transform`, and the second "simple" trait generation ([#452](https://git.marcpardo.eu/marcpardo/parallax/issues/452)). New code should be written against `Source`/`Sink`/`Transform`/`Demuxer`/`Muxer` and their async forms.

## Layers

### 1. Memory (`src/memory/`, `src/buffer.rs`, `parallax-core/src/metadata.rs`)

Everything above sits on the shared-memory foundation:

- **`SharedArena`** — one memfd per pool, `MAP_SHARED`. Slot refcounts and a lock-free MPSC release queue live *inside* the mapping, so clone/drop work identically from any process that maps the arena. Layout: `ArenaHeader | ReleaseQueue | SlotHeader[N] | SlotData[N]`.
- **`Buffer<T = ()>`** — a `MemoryHandle` (arena slot + offset + len) plus `Metadata`. Cloning is an atomic increment; `slice()` produces zero-copy sub-buffers. `Buffer<()>` is the dynamic form used throughout the pipeline; `Buffer<T>` carries a compile-time type tag.
- **`Metadata`** — PTS/DTS/duration (`ClockTime`), sequence, stream id, `BufferFlags`, optional RTP header info and negotiated format, plus a typed extensible map for custom data (KLV, SEI, captions, app data).
- **`FixedBufferPool`** — pipeline-level pool on top of `SharedArena` with blocking `acquire()` (backpressure) and statistics.
- **DMA-BUF** (`DmaBufSegment`/`DmaBufSlot`, `MemoryHandle::DmaBuf`) — device/GPU fds flow through the pipeline as first-class buffers (#145), release-hook recycled back to the producer.
- **External memory** (`ExternalSlot`, `MemoryHandle::External`) — codec-owned frames (a dav1d picture) pinned into the pipeline without the de-stride copy (#194); strided plane layout rides `Metadata::plane_layout()`, and negotiation only delivers External to consumers that explicitly opt in.

Details: [memory.md](memory.md).

### 2. Elements (`src/element/`, `src/elements/`)

An element is a `Source`, `Sink`, `Transform`, `Demuxer`, or `Muxer` implementation (or their async variants). Author traits are wrapped by adapters into a single type-erased runtime trait (`DynAsyncElement`, generated with trait-variant + dynosaur) that the executor drives.

- Sources produce into pool-provided buffers via `ProduceContext` (`ProduceResult::Produced(n)`) or hand over their own buffers (`OwnBuffer` — CPU-arena or dmabuf-backed alike, #145).
- Elements declare **`ExecutionHints`** — `rt_safe`, `processing` (CPU/IO/memory-bound), `latency`, `memory` — which the executor uses to pick a strategy.
- Elements may also expose caps (`output_media_caps`/`input_media_caps`), seeking (`is_seekable`/`query_duration` on the source traits), flow policies for live sources, and clocks (`as_clock_provider`).
- Two things in `src/element/` are on their way out ([#452](https://git.marcpardo.eu/marcpardo/parallax/issues/452)) and should not be used for new elements: the `Element` trait (`process` returning `Option<Buffer>` — most built-in transforms still implement it and are being moved to `Transform`), and the "simple" generation (`SimpleSource`/`SimpleSink`/`SimpleTransform` with the `Src`/`Snk`/`Xfm` wrappers).

The built-in library (~100 elements across io/network/rtp/flow/transform/timing/mux/demux/codec/device/streaming categories) is cataloged in [elements.md](elements.md).

### 3. Pipeline graph (`src/pipeline/graph.rs`)

`Pipeline` owns a daggy DAG (cycles are rejected at link time). Each node carries the type-erased element, its unique name, cached execution hints, and (optionally) the clock it can provide. Each edge records the negotiated format and memory type once `prepare()` has run.

The pipeline also owns:

- the **state machine** — `Suspended ⇄ Idle ⇄ Running` with `Error`; `prepare()` runs validation, caps negotiation, and allocation,
- the **bus** (element→application messages) and the typed event channel,
- the **probe registry** (buffer/event interception) and **tracer registry**,
- **clock selection** — the highest-priority `ClockProvider` among elements wins (e.g. an ALSA sink's hardware clock),
- introspection — `to_dot()`, `to_json()`, `describe()`, `stats_snapshot()`.

Details: [pipeline.md](pipeline.md).

### 4. Caps negotiation (`parallax-core/src/format.rs`, `src/negotiation/`)

Elements declare preference-ordered lists of `FormatMemoryCap` (a format constraint coupled with acceptable memory types). During `prepare()`, the solver walks each link and picks the first intersection of source and sink capabilities, fixating ranges/lists into concrete formats and choosing a memory type (e.g. DMA-BUF when both ends support it, CPU otherwise).

If no intersection exists, behavior follows the `ConverterPolicy`: `Deny` (default) fails with a message listing every attempted combination; `Warn`/`Allow` consult the `ConverterRegistry` and auto-insert the cheapest converter *chain* that covers every conflicting axis (format, geometry, rate, memory) — or fail if none covers them all.

Negotiation is per-link (first-match, preference-ordered) — not a global constraint solve. Details: [formats.md](formats.md).

### 5. Executor (`src/pipeline/executor/`, `rt_scheduler.rs`, `rt_bridge.rs`, `driver.rs`)

One executor, two element strategies:

| Strategy | Runs as | Chosen when (auto) |
|----------|---------|--------------------|
| `Async` | Tokio task | I/O-bound, or anything not RT-eligible (default) |
| `RealTime` | dedicated RT thread | `rt_safe` **and** latency `UltraLow`/`Low` |

With `auto_strategy` (default), the executor analyzes hints, partitions the graph, inserts `AsyncRtBridge`s (lock-free SPSC ring + eventfd) at async↔RT boundaries, and runs RT cycles paced by a `TimerDriver` (or a hardware/manual driver) using PipeWire-style activation records. RT threads can request `SCHED_FIFO` priority.

All execution is in-process. (A process-isolation strategy for untrusted elements was prototyped and removed, and so — in 0.11 — were the `trust_level`/`uses_native_code` hints that once asked for it.)

Details: [scheduling.md](scheduling.md).

### 6. Links across boundaries

| Link | Transport | Copy semantics |
|------|-----------|----------------|
| pipeline link | `tokio::sync::mpsc` channel, one per graph edge (in-process) | move — refcount only |
| `IpcSrc`/`IpcSink` elements | shm descriptor + ack rings with eventfd doorbells (#179); Unix socket for registration/fd-passing only | zero-copy — a 128-byte descriptor in shared memory per buffer; arena fds passed once via SCM_RIGHTS |
| network elements (`AsyncTcpSrc`/`TcpSink`, `ZenohSrc`/`ZenohSink`, …) | TCP / Zenoh | serialized (rkyv) |

(The old `src/link/` layer — `IpcPublisher`/`IpcSubscriber`, `NetworkSender`/`NetworkReceiver` — was a second, unused implementation of the same protocols and was removed with #179.) Why an engine built on shared memory moves in-process buffers through tokio channels — the data-plane/signaling-plane split — is design.md's principle 8, [Data plane, signaling plane](design.md#8-data-plane-signaling-plane).

### 7. Typed layer (`src/typed/`, `src/temporal/`)

An independent, compile-time-checked pipeline builder: `pipeline(source).then(transform).sink(sink).run()`, with `>>` as `.then` sugar. Transform chains are typed cons-lists (`Chain<T, Tail>`), so type mismatches between stages are compile errors. Multi-source combinators include `zip`, `merge` (two-source interleave), hash `join`, and `temporal_join` — timestamp-aligned joining with configurable tolerance windows (`src/temporal/`), useful for sensor fusion. Bridges (`source_to_dyn` etc.) connect typed stages into dynamic pipelines.

Execution is a synchronous pull loop (`run()`); `run_async()` wraps it in `spawn_blocking`.

### 8. Plugins (`src/plugin/`)

Dynamic element loading from `cdylib`s over a versioned `#[repr(C)]` ABI: a plugin exports `parallax_plugin_descriptor` returning a `PluginDescriptor` (ABI version, element list, `extern "C"` constructors). `PluginLoader` (libloading) validates the ABI version and descriptor before use; `PluginRegistry` indexes elements and can extend `Pipeline::parse` names. Details: [plugins.md](plugins.md).

### 9. Observability (`src/observability/`, `src/pipeline/tracer.rs`)

- metrics-rs counters/histograms (`parallax_buffers_*`, `parallax_processing_time_ns`, …) and tracing spans.
- Runtime tracers (latency, framerate, drops) activated programmatically or via `PARALLAX_TRACERS`.
- DOT graph export (`pipeline.to_dot()`), auto-dumped on state transitions when `PARALLAX_DOT_DIR` is set.

## Data flow walkthrough

What happens for one buffer in `filesrc ! passthrough ! filesink`:

1. **prepare()** — graph validated, caps negotiated per link, buffer pool allocated, clock selected, converters inserted (policy permitting). State → `Idle`.
2. **activate()/run()** — executor analyzes hints (all three elements here are async), spawns one Tokio task per element connected by channels. State → `Running`.
3. The source task calls `FileSrc::produce(ctx)`; the file chunk is read directly into an arena slot; `Produced(n)` finalizes a `Buffer` (slot ref + metadata).
4. The buffer moves through the channel (refcount move, no copy). Probes registered on the pads run before forwarding; tracers observe timestamps.
5. `passthrough` returns the same buffer; `FileSink::consume(ctx)` writes it out.
6. On EOS the source returns `ProduceResult::Eos`; downstream elements get `flush()` calls until drained; the bus posts `Eos`; `run()` resolves. A failure takes the same shape: the bus posts `Error` naming the element instead, and `run()` resolves with it. Exactly one of the two per run.

For a hybrid pipeline, step 2 additionally partitions the graph, spawns RT data threads, and connects domains with bridges; the RT side is driven in fixed quanta by the driver instead of being channel-driven.

## Design lineage

Parallax borrows deliberately:

- **From GStreamer**: element/pad/caps vocabulary, the bus, probes, typefind, seeking/segment semantics, converter auto-insertion (as an opt-in), tracer subsystem.
- **From PipeWire**: the 3-state model (paused = idle), quantum/driver-based RT scheduling, activation records, fd-based buffer sharing — extended with refcounts stored directly in shared memory rather than coordinated per-process.

The rationale and competitive landscape are in [design.md](design.md).
