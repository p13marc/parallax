# API Overview

A map of the public API surface. For complete signatures and doc comments, run `cargo doc --open` — every public item is documented (`#![warn(missing_docs)]` is enforced).

## Prelude

```rust
use parallax::prelude::*;
```

brings in: `Buffer`, `Metadata`/`BufferFlags`/`RtpMeta`, clock types (`Clock`, `ClockTime`, `ClockProvider`, `PipelineClock`, `SystemClock`), element traits (`Source`, `Sink`, `Element`, `Transform`, async variants, `DynAsyncElement`), `Event`/`PipelineItem`/`TagList`, format types (`Caps`, `MediaCaps`, `ElementMediaCaps`, `FormatMemoryCap`, …), `MemoryType`, `Pipeline`/`Executor`, and `Error`/`Result`.

## Modules

### `parallax::pipeline`

| Item | Purpose |
|------|---------|
| `Pipeline` | The graph: `new()`, `parse(desc)`, `parse_with_factory`, `add_source[_with_arena/_with_pool]`, `add_sink`, `add_transform`, `add_filter`, `add_element`, `link`, `link_pads`, `get_element::<T>`, state methods (`prepare`/`activate`/`pause`/`suspend`), `run()`, `run_with_bus`, `start()`, seek/query surface, probes, `to_dot`/`to_json`, `select_clock`/`set_clock`, `set_converter_policy` |
| `Executor`, `ExecutorConfig`, `SchedulingMode`, `RtConfig` | Execution: strategy config, hybrid RT setup; `Executor::start` (sync) → `PipelineHandle`; `run` (async) |
| `PipelineHandle` | `wait()`, `ended()`/`end_reason()` (terminal outcome, retained), `stop()`/`stopper()`, `abort()`, `subscribe()` (typed events), bus access |
| `PipelineState`, `ConverterPolicy`, `DotOptions` | State enum; Deny/Warn/Allow; DOT export options |
| `PipelineBuilder` | Typestate fluent builder (`source().then().tee().sink().build()`) |
| `bus::{Bus, BusHandle, BusStream, Message, MessageKind, BufferingMode}` | Element→app messaging; `poll`/`next().await`/`subscribe`/`into_stream` |
| `parser::{parse_pipeline, ParsedPipeline, PropertyValue}` | The string grammar (linear chains only) |
| `factory::{ElementFactory, PluginRegistry integration}` | Registered element names for `parse` |
| `probe::{ProbeType, ProbeReturn, ProbeData, PadRef, ProbeRegistry, ProbeId}` | Pad probes |
| `tracer::{Tracer, TracerRegistry, LatencyTracer, FramerateTracer, DropTracer, PipelineStats}` | Runtime tracing; `PARALLAX_TRACERS` |
| `seek::{PositionQuery, DurationQuery, SeekableQuery}` | Seeking |
| `typefind::{TypeFindRegistry, MediaType, TypeFindResult, TypeFindProbability}` | Content detection |
| `flow::{FlowSignal, FlowStateHandle, WaterMarks}` | Backpressure primitives (produced by `Pipeline::monitor_link`) |
| `driver::{TimerDriver, ManualDriver, DriverConfig, DriverStats}` | RT cycle pacing |
| `rt_bridge::{AsyncRtBridge, BridgeConfig}` | Async↔RT boundary (`EventFd` lives in `parallax::memory`) |
| `events::{PipelineEvent, EventSender, EventReceiver, EventStream}` | Typed event channel (distinct from the bus) |

### `parallax::element`

| Item | Purpose |
|------|---------|
| `Source`, `Sink`, `Transform` | Sync author traits (ctx-based produce/consume; `transform`) |
| `Element` | The older transform trait (`process` → `Option<Buffer>`). Being removed in favour of `Transform` ([#452](https://git.marcpardo.eu/marcpardo/parallax/issues/452)); not for new code |
| `AsyncSource`, `AsyncSink`, `AsyncTransform` | Async variants for real I/O |
| `Demuxer`, `Muxer`, `SyncElement` | 1-to-N (`RoutedOutput`, `PadId`), N-to-1 (`MuxerInput`), RT-path processing |
| `SimpleSource`, `SimpleSink`, `SimpleTransform` + `Src`/`Snk`/`Xfm`, `PipelineElement` / `SendPipelineElement` | A second generation of the element API. Being removed ([#452](https://git.marcpardo.eu/marcpardo/parallax/issues/452)); not for new code |
| `ProduceContext`, `ConsumeContext`, `ProcessContext`, `ElementContext` | Contexts: pooled buffers, metadata setters, clock access, bus posting |
| `ProduceResult` | `Produced(n)` / `Eos` / `OwnBuffer` / `WouldBlock` |
| `Output`, `ProcessOutput`, `SourceResult` | Multi-output enums |
| `ExecutionHints`, `ProcessingHint`, `LatencyHint`, `MemoryHint` | Scheduling hints (profiles: `rt_safe()`, `io_bound()`, …) |
| `*Adapter` (Source/Sink/Element/Transform/Muxer/…) | Wrap author traits into `DynAsyncElement` |
| `muxer::{MuxerSyncState, MuxerSyncConfig, SyncMode, PadInfo, StreamType, CollectedInput}` | PTS-based N-to-1 synchronization |
| `pad::{Pad, PadTemplate, PadDirection, PadPresence}` | Pad descriptions |

### `parallax::memory`

| Item | Purpose |
|------|---------|
| `SharedArena`, `SharedSlotRef`, `SharedIpcSlotRef`, `SharedArenaCache`, `ArenaMetrics` | memfd arena with cross-process refcounting |
| `BufferPool` (trait), `FixedBufferPool`, `PooledBuffer`, `PoolStats` | Pipeline buffer pools with backpressure |
| `DmaBufSegment` | DMA-BUF fd wrapper (CPU-mapped) |
| `ExternalSlot`, `ExternalReleaseHook` | Producer-owned memory pinned into the pipeline (#194) |
| `MemoryType` | Memory vocabulary for caps negotiation |
| `IpcChannel`, `IpcDescriptor`, `EventFd` | The IPC data plane (#179): shm descriptor/ack rings + doorbells |
| `ipc::{send_fds, recv_fds, send_segment_handle, recv_segment_handle}` | SCM_RIGHTS fd passing |
| `defaults::*` | Slot size/count constants for common media |

### `parallax::buffer` / `parallax::metadata`

`Buffer<T = ()>` (`new`, `as_bytes[_mut]`, `try_as_bytes_mut`, `copy_to_cpu`, `slice`, `metadata[_mut]`, `into_dynamic`), `MemoryHandle::{Cpu, DmaBuf, External}` (#145/#194); `Metadata` (pts/dts/duration/sequence/stream_id/flags + `planes: Option<PlaneLayout>` for strided video (#194: `set_video_planes`/`plane_layout`/`has_strided_planes`; `PlaneLayout::{packed, resolved, required_len, full_span_len, repack_into}` is the geometry toolkit — #196 added `full_span_len`, the length at which every plane is addressable by whole rows) + typed custom map: `set`/`get`/`get_mut`/`remove`/`set_bytes`/`set_klv`/`set_sei`), `BufferFlags`, `RtpMeta`.

### `parallax::format` / `parallax::negotiation`

`CapsValue<T>`, `VideoFormatCaps`/`AudioFormatCaps`/`FormatCaps`, `MemoryCaps`, `MemoryLayout`, `FormatMemoryCap`, `ElementMediaCaps`, `MediaCaps`, `Caps`; concrete `MediaFormat`/`VideoFormat`/`AudioFormat`/`PixelFormat`/`VideoCodec`/`AudioCodec`/`Framerate`/`RtpFormat`; `NegotiationSolver`, `ConverterRegistry`, `ConverterElement`, `builtin_registry()`. See [formats.md](formats.md).

### `parallax::event` / `parallax::clock`

`Event` (StreamStart/Segment/Tags/Eos/Error/CapsChanged/Gap | Seek | FlushStart/FlushStop/Pause/Resume/Custom), `SegmentEvent` (`to_running_time`/`to_stream_time`), `SeekEvent`/`SeekFlags`, `PipelineItem`, `TagList`/`TagValue`/`TagMergeMode`; `ClockTime`, `Clock`, `ClockFlags`, `ClockProvider`, `SystemClock`, `PipelineClock`.

### `parallax::elements`

The built-in element library — full catalog in [elements.md](elements.md).

### `parallax::control`

Runtime control handles, cloned from an element *before* `Executor::start` moves
it into its task. `Controllable` (so the accessor is always `control()`),
`EncoderControl`, `EncoderStatsHandle`/`EncoderStats`/`EncodeLatency`,
`KeyframeHandle`, `ScaleControl`, `ThrottleControl`, `ValveControl`,
`GainControl`, `Queue2RangesHandle`, `FlowStateHandle`, and the rate primitives
`RateMeter`/`RATE_WINDOW`/`RATE_TIME_CONSTANT`. See
[elements.md](elements.md#runtime-control-bandwidth-knobs).

### `parallax::codec`

Bitstream helpers that need no codec feature: `annexb::{nal_units, has_idr,
is_entry_point, extract_param_sets, annex_b_to_avcc, NalConfig, parse_avcc,
parse_hvcc, ParamSetCache, h264_profile_level_id}` and `vpx::{vp8_is_keyframe,
vp9_is_keyframe}`.

### `parallax::wire`

What a `Metadata` means on a wire, always compiled: `FrameMeta` (the `@media`
plane's CBOR attachment), `WireMetadata`/`WireFormat`/`WireTerminal` (the
parallax plane's rkyv form), the `IpcDescriptor` projection, the `codes` table
and `WIRE_VERSION`. See [zenoh-wire.md](zenoh-wire.md).

### `parallax::temporal`

Typed temporal joins: `Timestamp` (distinct from `clock::ClockTime` — no
conversion is provided), `TemporalJoin`, `AlignmentStrategy`, `Lerp`.

### `parallax::converters`

`VideoConvert`, `AudioConvert`/`AudioChannelMix`/`ChannelLayout`, `AudioResample`/`ResampleQuality`, `ScaleEngine`/`ScaleMode`, plus this module's own `PixelFormat`/`SampleFormat`/`ColorMatrix` (distinct from `format::` — see [formats.md](formats.md#pitfalls)).

### `parallax::plugin`

`PluginDescriptor`/`ElementDescriptor` (`#[repr(C)]`), `PARALLAX_ABI_VERSION`, `Plugin`, `PluginLoader`, `PluginRegistry`, `PluginError`, `PluginInfo`/`ElementInfo`, `define_plugin!`. See [plugins.md](plugins.md).

### `parallax::observability`

`metrics::{init_metrics, ElementMetrics, PipelineMetrics, record_*}` (metric names `parallax_buffers_*`, `parallax_bytes_*`, `parallax_processing_time_ns`, …); `tracing_support::{TracingConfig, span_pipeline, span_element, …}`.

### `parallax::gpu` (feature `vulkan-video`)

`Codec`/`VideoProfile`/`ChromaFormat`, `GpuFrame`/`GpuPixelFormat`, traits `GpuMemory`/`HwVideoDecoder`, `vulkan::{VulkanContext, VulkanH264Decoder, VideoSession, Dpb, VulkanGpuMemory}`. H.264 decode really submits work; **hardware-unvalidated** (see #3), no encode/H.265/AV1.

### `parallax::error`

```rust
#[non_exhaustive]
pub enum Error {
    PoolExhausted,
    BufferPool(String),
    AllocationFailed(String),
    Memory(String),
    Negotiation(String),
    ValidationFailed(String),
    InvalidCaps(String),
    Config(String),
    Pipeline(String),
    Element(String),
    Io(std::io::Error),
    System(rustix::io::Errno),
    Device(DeviceError),        // only with device features enabled
}
pub type Result<T> = std::result::Result<T, Error>;
```

## Typed pipelines

`parallax::typed`:

| Kind | Items |
|------|-------|
| Traits | `TypedSource` (`produce() -> Result<Option<T>>`), `TypedSink`, `TypedTransform` |
| Builder | `pipeline(source)` → `.then(t)` / `>>` operator → `.sink(k)` → `RunnablePipeline::run()` (sync) / `run_async()` (spawn_blocking) |
| Operators | `map`, `filter`, `filter_map`, `inspect`, `take`, `skip` |
| Sources | `from_iter`, `range`, `once`, `repeat_with` |
| Sinks | `collect`, `discard`, `for_each`, `fold` |
| Multi-source | `zip` (pairwise), `merge` (two-source interleave), `join` (hash join), `temporal_join[_with_window]` (timestamp-aligned) |
| Bridge | `source_to_dyn`, `sink_to_dyn`, `transform_to_dyn`, `DynamicPipelineBuilder` — connect typed stages into dynamic pipelines |
| Caps markers | `Bytes`, `Typed<T>`, `Video<F, W, H, FPS>`, `Audio<F, RATE>`, `TypedBuffer<C>` |

`parallax::temporal`: `Timestamp` (ns + `ClockSource`; **a separate type from `clock::ClockTime`**), `TimeRange`, `TemporalJoin`, `JoinWindow`, `AlignmentStrategy` (`Exact`/`Tolerance`/`Nearest`/`Interpolate`), `Lerp`, `JoinResult`, `TimestampedItem`. `Interpolate` resamples the **right** stream onto the left stream's timestamps and is honoured by `TemporalJoin::try_emit_interpolated`, available when `B: Lerp`; the unbounded `try_emit` declines that variant rather than substituting another strategy.

## Environment variables

| Variable | Effect |
|----------|--------|
| `PARALLAX_TRACERS` | Activate tracers, e.g. `"latency;framerate;drops"` |
| `PARALLAX_DOT_DIR` | Dump DOT graphs on pipeline state transitions |
