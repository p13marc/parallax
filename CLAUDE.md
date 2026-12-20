# CLAUDE.md

This file provides guidance to Claude Code when working with code in this repository.

## Project Overview

**Parallax** is a Rust-native streaming pipeline engine (a GStreamer alternative) built on zero-copy shared memory, hybrid async+realtime scheduling, and progressive typing. Linux-only. Workspace: the root crate (package **`parallax-pipeline`** on crates.io, `[lib] name = "parallax"` — the bare crates.io name is squatted, so package and lib names intentionally differ; imports stay `use parallax::`), `parallax-macros/` (package `parallax-pipeline-macros`, lib `parallax_macros`), `examples/example-plugin` (cdylib plugin demo, publish = false), and three crates for consumers that cannot link the engine: **`parallax-core/`** (package `parallax-pipeline-core`, lib `parallax_core`), **`parallax-media/`** (package `parallax-pipeline-media`, lib `parallax_media` — the converters, wasm-clean like the core but allowed to allocate; re-exported as `parallax::converters`) and **`parallax-web/`** (wasm-bindgen bindings over the core and the media crate + a browser viewer, publish = false).

**`parallax-core` is the OS-free half, and the engine re-exports it.** Formats, caps, `Metadata`, `Error`, the codec header parsers, timed text, `ClockTime`, the wire code table, the presentation maths and the m3u8 parser live under `parallax-core/src/`, and the engine `pub use`s them, so `crate::format::…` and every public path are what they were. The rule: **it names no operating system and no runtime** — no tokio, no fds, no `Buffer` — and CI's `web` job compiles it for `wasm32-unknown-unknown` to hold it to that. An inherent `impl` on a core type cannot be written in the engine; its unit tests run only under `-p parallax-pipeline-core`. Detail: `parallax-core/CLAUDE.md`; the browser side: `parallax-web/CLAUDE.md`.

- Edition **2024**, MSRV **1.97** (`Cargo.toml` `rust-version`, enforced by the CI `msrv` job; do not claim 1.75/1.85/1.95 — all stale).
- Default features are empty; most media functionality is feature-gated.

### Core Principles

1. **Shared memory first**: all CPU buffers are memfd-backed (always IPC-ready, one fd per arena)
2. **Cross-process refcounting**: refcounts live *inside* shared memory (atomics), release via lock-free MPSC queue
3. **Progressive typing**: dynamic pipelines (string/programmatic) + typed pipelines (compile-time checked)
4. **Sync processing, async orchestration**: element hot paths are sync; orchestration is Tokio; RT-safe elements can run on dedicated RT threads
5. **Pure Rust codecs where possible**; C libraries only when unavoidable

### Key Design Decisions

Dependencies are in `Cargo.toml`; these two are the ones the code alone would mislead you about:

| Aspect | Choice |
|--------|--------|
| Plugin ABI | **Hand-rolled `#[repr(C)]` descriptor + `extern "C"` fns, loaded via libloading.** NOT stabby (old docs claiming stabby are wrong; stabby appears in Cargo.lock only as a transitive dep of zenoh). |
| GPU | Vulkan Video via ash — **experimental scaffold** (see Gotchas) |

## Build & Test Commands

**The toolchain is pinned, and the pin is not the MSRV.** `rust-toolchain.toml` names **1.100** (since #310, ahead of the fleet's shared rustc; the MSRV stays **1.97** — the two move independently), and rustup applies it to every `cargo` call inside the repo — so a developer's clippy *is* CI's clippy, by construction. It used to be `stable` in CI and the MSRV locally, which meant a lint added by a new stable was invisible until it turned CI red: 1.98 did exactly that to seven jobs, against a tree everyone's machine called clean. Bumping Rust is now a one-line PR that runs the whole matrix.

The version is written three times — the file, `.forgejo/images/rust.sh` (what the CI images are built with: every CI job runs in one and none installs a toolchain) and the `toolchain:` of `publish-crates.yml`, because `dtolnay/rust-toolchain` requires an explicit `toolchain:` and will not read the file — so `tests/toolchain_pin.rs` fails if any of them drift, if the images lack the pin's components or the MSRV, if the pin drops below the MSRV, if a CI job installs a toolchain, or if the publish lane takes the action at anything but a full commit id — its branches are named for toolchains (`@stable` installs today's stable), and `@master` is still a branch. The images set `RUSTUP_AUTO_INSTALL=0`, so a pin the image lacks fails the job instead of downloading in it. The `msrv` job sets `RUSTUP_TOOLCHAIN: "1.97"`, which outranks the file; without that it would silently re-test the pin instead of the MSRV. `Cargo.toml`'s `rust-version` remains the MSRV contract. `just lint-ci` runs CI's clippy set, `just check-msrv` the MSRV build.

Recipes live in `justfile` (`just --list`); `just check` now includes **`just check-docs`** — rustdoc with `-D warnings` over three feature combos, because an intra-doc link into a gated module resolves in one build and breaks in another, and CI's `docs` job was the only thing checking it. `just check-sensor` mirrors the CI sensor combo, `just check-simd` the `simd-colorspace` one (the second implementation of every conversion arm — the default-feature scalar arms are its twin, so a conversion change needs both; #265 is what happens when only one is checked).

Feature-gated code is NOT compiled by default — after touching gated modules (codecs, devices, rtp, vulkan…), check with the relevant features enabled. CI (`.forgejo/workflows/ci.yml` — GitHub is a mirror) runs default tests plus the sensor, media, display (with `display-gpu`), simd, vaapi, vulkan, libcamera/pipewire, feature-gates (`aac-encode`/`websocket`/`alsa`/`v4l2-m2m`/`eac3`/`audio-flac`/`audio-mp3`/`cli`/`macros`/`zenoh`/`image-png`/`mpeg-ts`/`audio-aac`/`http`/`http-server` — `http` there is `http` without `hls`, a build no other job makes) and `codec-libs` (`opus`/`av1-*`/`vpx`/`h264`) combos, a `workspace-members` job that clippies the crates `default-members = ["."]` keeps out of a bare `cargo build`, plus a `zenoh-degraded` job that builds `zenoh` **without** `zenoh-unstable` (#230 — every other zenoh job enables both, so nothing else asks whether the no-matching-listener path still compiles; `just check-zenoh-degraded` mirrors it); it deliberately does NOT run `--all-features` (dav1d/alsa/pipewire/libcamera need system libs, and vulkan-video carries lint debt tracked in #3). The Flatpak is built by `.forgejo/workflows/flatpak.yml` on pull requests that touch `flatpak/` (#415) and otherwise only by `release.yml`, from a tag.

**CI runs the jobs a change needs** (borrowed from nlink). `ci.yml` starts with a `changes` job: `scripts/ci_changes.py` maps the files a pull request touches to the jobs that read them, and every other job but `audits` and `image` has an `if:` on its own output. A change to the player, `parallax-iced` or `flatpak/` runs `iced` alone; a `src/` file runs the jobs that compile it — its gate is the `#[cfg]`s on the `mod` declarations from `src/lib.rs` to it (or its binary's `required-features`), tested against each feature set ci.yml's own cargo lines build, so `src/elements/codec/vaapi.rs` runs `vaapi-check`, `feature-union` and the player, a `cfg(test)` file skips `docs`, and an ungated file runs every job that builds the root crate, and the player's, but not `web`; a test, example or bench runs the jobs that build it with no features, with a feature it names or requires, or whose test run selects it; `parallax-web/` runs `web`; prose runs nothing but `audits`. `parallax-core`, `parallax-media`, a manifest, the lockfile, the toolchain, a workflow, or a file with no rule runs everything, and so do the weekly scheduled run and a manual one. A skipped job reports success; each gate reads `always() && … != 'false'` (and `needs.image.result != 'cancelled'`), so a job is skipped only when `changes` said so, never because it failed — a failed `image` fails every job at its pull. **`audits` runs on every change** — once its image exists (it waits for `image`, below): `cargo fmt`, the classifier's `--self-test` (which holds `ci.yml`'s outputs and gates to the script's `JOBS`), and the four tests that read the repository rather than run the code — `no_second_paths` greps every crate's source, the player's included, which is why a player change may skip `test`. A file that Rust source names — `include_str!`/`include_bytes!`, a literal path off `CARGO_MANIFEST_DIR`, a `read_to_string` — also runs the jobs that run that source (`read_by_source`, from every string literal that names a tracked path), so a test that starts reading `docs/elements.md` takes that file out of "prose" with no rule written; Markdown that `include_str!` compiles runs what the including file runs; what the four audit tests read needs nothing more (`README.md` is compiled only by `tests/readme_features.rs`, so a README edit runs `audits` alone). `just ci-plan` (`python3 scripts/ci_changes.py --base origin/master`) says what a branch will run; a new job gets a line in the script's `JOBS`, an output in `changes`, and its gate. Jobs are written longest first, because the runner starts them in file order, three at a time. **It picks tests inside a job too**: in a pull request, every test run but `test`'s first, default-feature `cargo nextest run` passes `$(python3 scripts/ci_changes.py --tests "<its features>")`, which builds `--lib --bins` and only the integration tests that combination can change — those that name one of its features or whose `required-features` it meets, those that parse or list factory elements it registers, and those a `TEST_RULES` pattern says reach code it changes without naming it (`simd-colorspace`, through `VideoConvert`); a run with an `-E` filter passes it as `--filter` and drops the tests with no name it can match. The weekly and manual runs, and a pull request that touches a manifest, the lockfile, the toolchain, a workflow or the script, select nothing (`changes`' `select_tests` output, read as `CI_SELECT_TESTS`): the whole matrix, which is the backstop for a hole in the selection. The self-test fails on a feature `cfg` that changes code a default build compiles — anything but a gated item at a module's top level, where it only adds the item (the exceptions are a gated `impl Drop`, inherent `impl`, glob import, or item beside a glob; see `scan_rust`) — and that no rule covers (`FEATURE_SWITCHES`, which counts the places per file), and on a featured test run that does not select or does not read `CI_SELECT_TESTS`. Clippy and check keep `--all-targets`, so every target still compiles in every combination; `--test-plan` lists what each run builds. A pull request restores the Rust cache but does not save it (`save-if`): only the weekly and manual runs write the one every run reads.

**Every CI job runs in a prebuilt image** (#519). `.forgejo/images/` holds `ubuntu.Containerfile` (the runner's act-24.04, pinned by digest, plus every apt package a job needs), `fedora.Containerfile` (the `libcamera` job's) and `rust.sh` (the toolchain, the MSRV, the wasm32 target, cargo-nextest, cargo-deny and wasm-bindgen-cli, each download checked against a written checksum). No job runs apt, dnf, `dtolnay/rust-toolchain` or `install-action`, and the self-test fails one that does: a job that needs a package gets it added to the image. The tag is a hash of that directory (`parallax-ci:ubuntu-<h>`, `scripts/ci_changes.py --image-tag`), so a change there is a new image; the self-test fails until every job names it, and `--retag` rewrites them. `changes` asks the registry whether the tags exist (`--images-missing`); the `image` job builds and pushes what is missing with buildah, which takes the `REGISTRY_TOKEN` secret (a write:package token — the automatic one cannot push packages); every other job waits for it. So the pull request that changes an image builds and tests it before it merges. `podman build -f .forgejo/images/ubuntu.Containerfile .forgejo/images` builds one locally.

**The player is `parallax-player` again** (#277): the crossterm/winit demo is gone and the Iced one took its name and its binary path, so `scripts/decode_matrix.py` and every `cargo run -p parallax-player` are unchanged. Two things it left behind had to be re-homed. Its Cargo.toml was CI's only build of the 14-feature union — every feature in it is built by *some* job, but only `-p parallax-player` put `display-gpu`, `vaapi` and `simd-colorspace` in one dependency graph — so a **`feature-union`** job clippies that union against the root crate, `--all-targets`, which also compiles `present/dmabuf_import.rs`'s `hardware_tests` for the first time (a `cfg(test)` module the old job could never reach, because it built the root crate as a dependency). And the player now has a real **`--headless`**: it drains the `FrameMailbox` itself, at the same due times and lateness budget `VideoView` uses, so a run with no compositor, no GPU and no sound card reports the same frame counts a windowed one does — `just play-smoke` and CI's `iced` job run it, while `just play-headless` still drives the real widget under weston, which is the only thing that exercises the shader and the swapchain. `scripts/decode_matrix.py`'s own compositor flag is `--weston` now; it used to be `--headless`, which meant the opposite of the player's.

## Element System

**The author traits** (`element/traits.rs`): `Source`/`Sink`/`Transform` plus async variants, `Demuxer` (1-to-N), `Muxer` (N-to-1); author traits reach the runtime through per-trait adapters (`SourceAdapter`, `SinkAdapter`, …) that erase into `DynAsyncElement`. Two things the signatures won't tell you:
- Muxer and demuxer nodes keep channels **per pad** and route by pad name (`Muxer::pad_name`, `Demuxer::pad_name`); `LinkId` is a link's creation order, not an edge index. Detail: `src/pipeline/CLAUDE.md`.

**One family** (#452): the `Element` trait (`process` → `Option<Buffer>`), `SyncElement`, and the second generation (`PipelineElement`, `SimpleSource`/`SimpleSink`/`SimpleTransform` behind `Src`/`Snk`/`Xfm`, `pipeline.add_element`, `add_filter`) are **gone** — a transform is a `Transform` (`transform` → `Output`: none, one or several), added with `add_transform`. The RT thread calls a sync author trait's inline body (`dispatches_inline`/`process_inline`); there is no separate RT trait. The layering the tree is moving to (core → `parallax-media` → engine, epic #446) is in `docs/architecture.md` § Crates and layers.

**ProduceResult** (pool-aware sources): `Produced(usize)` (wrote into ctx buffer), `Eos`, `OwnBuffer(Buffer)` (own memory — CPU-arena or dmabuf-backed alike, #145), `WouldBlock`.

**ExecutionHints** — declare via the profiles (`ExecutionHints::rt_safe()`, `io_bound()`, `cpu_intensive()`, `low_latency()`, …). There is **no `Affinity` type/`affinity()` method** — scheduling derives purely from hints.

**Flush**: at EOS the author-trait `flush()` drains buffered data. A `Muxer` is called until `Ok(None)`; a `Transform::flush` is called ONCE and returns everything (`Output::drain` turns a one-at-a-time drain into that). **Terminal goodbye**: a sink's last act is `finish(EndReason)`, awaited from every exit but two (an `abort()` of a task, a `start()` that fails after spawning), never in `Drop`. Detail for both: `src/pipeline/CLAUDE.md`.

**Runtime control** (`src/control/`): `Executor::start()` *moves* elements into their tasks, so the only way to mutate a live element is an `Arc<Atomic*>` handle cloned **before** `start()` — `control()` on every `Controllable` element. The roster is in `src/pipeline/CLAUDE.md`.

**GPU presentation and dma-buf import** (feature `display-gpu`): `AutoVideoSink` renders through wgpu with a CPU fallback; the presentation maths is in `parallax::video` (public, unfeatured) so a host on another wgpu major shares it. Detail: `src/elements/app/CLAUDE.md`.

**Geometry-in-Metadata invariant**: geometry travels in-band. Since #194 that includes plane layout: `Metadata::set_video_planes(w,h,fmt,PlaneLayout)` declares a strided frame (a producer whose frames stay where they were written: External, or dma-buf from VA-API and V4L2), `set_video_dims` clears the layout (packed), and `plane_layout()` is the ONE reader — consumers must never re-derive strides from width. Since #196 the raw-video transforms and the encoders **read** strided input rather than refusing it: `VideoConvert`/`ScaleEngine` address planes by stride, `VideoFrameRef` carries the layout (its `stride_y/u/v` fields are gone — use `plane(i) -> FramePlane`), and `EncoderElement` advertises `external_or_cpu()` only when its wrapped encoder answers `VideoEncoder::accepts_strided_input()`. **Planes must be addressable for their whole `stride * rows`** (`PlaneLayout::full_span_len`, not `required_len`): the SIMD colorspace backend walks planes with `chunks_exact(stride)` and silently drops a partial trailing row. Real producers allocate that way (dav1d aligns plane heights to 128 rows, V4L2 gives `bytesperline * height`); a frame that does not is repacked by the element. `has_strided_planes()` survives as the `ipcsink` wire-invariant assert and `memorycopy`'s repack trigger. **No element takes dimensions at construction** — `H264EncoderConfig::new()`, `JpegEncoder::new()`, `PngEncoder::new()`, `VideoScale::new()`, `EncoderElement::new(enc)`, `Rav1eConfig::default()`, `V4l2M2mEncoderConfig::new()`, `Mp4FileSinkConfig::new()` and `Mp4MuxTransformConfig::new()` are all dimension-free. An element that cannot determine its geometry from `Metadata` **errors**; it never falls back to a stale constructor value. Lazily-built state (an output arena, a rav1e context, the V4L2 M2M driver queues) is created on the first frame and rebuilt on a resize.

## Pipeline

### Construction

- Either `Pipeline::parse("…")` (see grammar limits below) or the programmatic `add_source`/`add_transform`/`add_sink` (and the async, muxer and demuxer forms) + `link`. `add_source_with_arena`/`_with_pool` supply the source's memory.
- `p.link(a, b)` is shorthand for `p.link_pads(a, "src", b, "sink")`.
- `get_element::<T>(name)` / `get_element_mut::<T>(name)` downcast by node name; `name=` in parse strings sets the name, otherwise `{factory}_{index}`.
- Fluent alternative: `PipelineBuilder` (typestate; `source().then().tee(..).sink().build()`), see `pipeline/builder.rs`.
- `add_node` is `pub(crate)` — never show it in docs/examples.

### Parse grammar (IMPORTANT limitations)

- Strictly **linear chains**: `elem prop=val ! elem ...`. NO caps filters, NO tee branching (`t. !`), NO bins. Fan-out requires the programmatic API.
- Property values: quoted strings, bare words, ints, floats, bools (`true/false/yes/no`). A typed value is one only up to whitespace, `!` or the end: `notes.mp4` and `1080p.mp4` are bare strings (#533).
- The factory registers most of the element library (`src/pipeline/factory/`, table in `docs/elements.md`); **an unknown property is a hard error**, and network elements need `Pipeline::parse_async`. Detail: `src/pipeline/CLAUDE.md`.
- **`parallax-launch` binary** (feature `cli`, `src/bin/parallax_launch.rs`): gst-launch equivalent — `parallax-launch videotestsrc num-buffers=100 ! videoconvert ! nullsink`. `-v` all bus messages / default warnings+errors / `-q` errors only; `--list-elements` (registered + unavailable-gated); `--dot` prints the graph and exits. Exit codes 0 EOS, 1 error, 2 usage, 130 interrupted (first ^C graceful `stop()`, second hard-exits). Network/device constructors do real I/O at parse time (like the programmatic API). Tests: `tests/launch_cli.rs` (`cargo test --features cli`).

### States (PipeWire-inspired)

`Suspended <-> Idle <-> Running`, plus `Error` (recover via Suspended).
`prepare()` (validate+negotiate+allocate; converter policy applies), `activate()`, `pause()`, `suspend()`. `run()`/`start()` auto-prepare from Suspended and refuse `Error` before spawning anything (#756); a `start()` that fails posts nothing terminal of its own on the bus (#755).

### Execution

- `pipeline.run().await` — run to completion. `pipeline.run_with_bus(|msg| bool).await` — the handler runs *while* the pipeline runs, and returning `false` really stops it (cooperative stop → EOS).
- `Executor::with_config(cfg)`; **`executor.start(&mut p)` is SYNC** and returns `PipelineHandle`; `handle.wait().await`. Only `executor.run()` is async. Never write `executor.start(...).await`.
- `ExecutorConfig` presets: `low_latency_audio()`, `video(fps)`, `hybrid()`, **`live_video()`** (#237 — Async + `channel_capacity=4`, the camera-to-network preset applications kept hand-rolling). `auto_strategy` defaults to true.
- A source that waits inside `produce` is delivered frame by frame, and stopping a live pipeline needs no source wrapper: **`stop()` drains, `abort()` cuts** (`PipelineHandle::stopper()`, `abort_and_wait()`). Detail: `src/pipeline/CLAUDE.md`.
- **`ElementStrategy` has exactly two variants: `Async` and `RealTime`.** Auto rule: `rt_safe && latency ∈ {UltraLow, Low}` → RealTime; else Async. there are no trust/isolation hints (`trust_level`/`crash_safe`/`uses_native_code` were deleted in #322, ABI 15 — process isolation was removed in commit da6df59; never document an "isolated process" strategy).
- Hybrid mode: `RtScheduler::partition_graph` splits nodes, boundary edges get `AsyncRtBridge` (lock-free SPSC + eventfd), RT threads use PipeWire-style `ActivationRecord`s, paced by `TimerDriver`/`ManualDriver`.
- `SchedulingMode::RealTime` with zero RT-safe nodes falls back to fully-async and logs a `warn!` (it does not error). `ExecutorConfig::scheduling` is authoritative — the executor overrides `RtConfig::mode` from it, so `with_scheduling(RealTime)` works on its own. `auto_strategy` only *reports* that RT-safe elements exist; it does not promote an Async config to Hybrid.

### Bus & events

- `Bus`/`BusHandle` carry `MessageKind` variants. Consume with `poll()`, `next().await`, `subscribe()` (broadcast), `wait_for_eos_or_error().await`, or `into_stream()` — a `futures::Stream`, so it composes with `select!`.
- Separate typed event channel: `PipelineHandle::subscribe() -> EventReceiver` (`pipeline/events.rs`) — distinct from the bus.
- **Terminal outcome**: `PipelineHandle::ended() -> Ended` (a `Future<Output = EndReason>`) / `end_reason()`. Backed by a `watch`, so it **retains** the answer — a late observer still gets it. `EndReason::{Eos, Error(StreamError), Aborted}` lives in `pipeline::events` (re-exported from `elements`); `stop()` ends as `Eos`, `abort()` as `Aborted`. Prefer it to `EventReceiver::wait_eos()`, which is broadcast-backed and loses a terminal event sent before you subscribed. `PipelineHandle::stopper() -> Stopper` outlives the handle, which `wait()` consumes.
- In-band events live in `src/event/` (downstream, upstream, and bidirectional families). `PipelineItem::{Buffer, Event}` keeps buffers and events ordered through channels.

### Seeking / probes / tracers / typefind / flow control

- **Seeking, segments, pause, QoS**: seeks are gated on a seekable source, travel hop by hop from the sinks, may be *translated* mid-graph (`EventResult::Forward`), and the end of the stream does not end a task — the sinks end the run. Every buffer is preceded by a Segment; position is stream time. **Never put `Sender::send().await` in a `select!` branch.** All of it, at length: `src/pipeline/CLAUDE.md`.
- Probes: `pipeline.add_probe(PadRef::src(node), ProbeType::BUFFER, |data| ProbeReturn::Ok)`. A probe returning `Remove` unregisters itself; `Drop` sheds the buffer.
- Tracers: `TracerRegistry` + `LatencyTracer`/`FramerateTracer`/`DropTracer`; env `PARALLAX_TRACERS="latency;framerate;drops"`; DOT dumps via `PARALLAX_DOT_DIR`; `pipeline.to_dot()`/`to_json()`; `pipeline.stats_snapshot()`.
- Typefind: `TypeFindRegistry::with_builtins()`, then `detect`/`detect_from_extension`/`detect_with_fallback`.
- Flow control (`pipeline/flow.rs`): **there is no `Queue` element** — the link channel is the queue (capacity via `link_pads_full`, loss via `LinkPolicy`); `monitor_link(id)` gives a `FlowStateHandle`. A panicking probe or tracer callback is caught and removed. Detail: `src/pipeline/CLAUDE.md`.
- `Queue2` (elements/flow) is the buffering variant — `stream`/`download`/`timeshift` constructors — and posts `MessageKind::Buffering`.

**Wire, network, streaming, player** — each has its own file: the wire schema (`src/wire/`, one code table, two encodings) in `parallax-core/CLAUDE.md`; the zenoh planes, end of stream across the wire and HTTP in `src/elements/network/CLAUDE.md`; HLS playback in `src/elements/streaming/CLAUDE.md`; fragmented MP4, audio renditions and what demuxers declare in `src/elements/demux/CLAUDE.md`; Twitch, YouTube, addresses and MPRIS in `parallax-player/CLAUDE.md`. Timed text (`MediaFormat::Text`, `parallax::subtitle`) is in `parallax-core/CLAUDE.md`.

## Memory Model

- `SharedArena` (memfd + MAP_SHARED, refcounts in the shared memory) → `OutputArena` for every element's output → `Buffer`. **`SharedArena::acquire` does not reclaim**; `FixedBufferPool` is for sources only. **Output arenas are executor-sized** (`OutputBudget`, `retained_buffers()`, `passthrough()`), and **per buffer an element asks the heap for nothing that grows with the payload** (`Buffer::lend()` for a library that wants to own bytes; `tests/media_alloc_tests.rs` measures it). `MemoryHandle` is `Cpu | DmaBuf | External`. Detail: `src/memory/CLAUDE.md`.
- `Buffer<T=()>` = `MemoryHandle` (slot+offset+len) + `Metadata`; clone = two atomic increments (slot refcount + the process's mapping `Arc`, #540) plus a `Metadata` clone — no payload copy and **no syscall** (the arena fd is shared via `Arc`, not dup'd; `benches/memory_pool.rs` guards this). `slice()` = zero-copy sub-buffer.
- `Metadata`: timestamps plus a typed custom map keyed by `&'static str` on a `"domain/type"` convention (`stanag/*`, `h264/*`, `app/*`, …). Transforms MUST clone/propagate metadata or PTS is lost. **`Metadata::default()` is not all zeros** (#357): `dts` is `ClockTime::NONE` — nothing has said when the buffer decodes — while `pts` and `duration` stay `ZERO`. So `dts.is_some()` means a producer stated a decode time (zero is one), `effective_dts()` answers the PTS otherwise, and nothing may guard on `dts > ZERO` any more; `pts` keeps its zero default on purpose ("`Metadata::default().pts` is ZERO not NONE" under Segment discipline still holds).
- **What `Metadata` carries beyond timestamps** — custom values cross a boundary only as BYTES; encoded video geometry is `Metadata.coded`; colorimetry is `Metadata.color` (one module, `video::color`, owns the numbers for the shader and both converter arms); pixel aspect ratio and rotation are `Metadata.display`; every demuxer stamps `Metadata.format`. Detail: `parallax-core/CLAUDE.md` and `src/elements/demux/CLAUDE.md`.
- **Video dimensions in metadata**: ONE representation (#160) — `Metadata.format` (`MediaFormat::VideoRaw`). Write with `Metadata::set_video_dims()`, read with `video_dims()`; the `"width"`/`"height"` `u64` custom keys of before #160 are retired and carry no geometry (they are ordinary app data now). An element that touches `format` directly instead of `set_video_dims()` loses the framerate a source negotiated.

## Caps & Negotiation

- Constraint model: `CapsValue<T>::{Fixed, Range, List, Any}`; `VideoFormatCaps`/`AudioFormatCaps` → `FormatCaps`; `MemoryCaps` (`cpu_only()`, `dmabuf_only()`, `dmabuf_preferred()`, `any()`); pair = `FormatMemoryCap`; element declares preference-ordered `ElementMediaCaps` via `output_media_caps()`/`input_media_caps()` — **the one declaration per pad** (#474): the format-only `input_caps()`/`output_caps()` and `MediaCaps` are gone. `Caps` (a list of concrete `MediaFormat`s) survives as what a *found* stream is — a demuxer's `outputs()`, a muxer's `inputs()`, the pad-added callback, the IPC descriptor — and converts with `.into()` (CPU-pinned unless it is `any`). **Per-pad `Caps` feed negotiation** (#481): `add_demuxer`/`add_muxer` record each pad's formats on its `Pad` (`Pad::with_caps`), and a pad that has them negotiates with them instead of the node's one declaration — `MkvDemux` and `Mp4DemuxSource` declare each track's codec, the stream decoders declare the bitstream they take (`AudioDecoder::codec()`; the image decoders and `HwDecoderElement` still take anything), so `demux.video → AAC decoder` fails at `prepare()`. A pad declared `Caps::any()` (MPEG-TS and fragmented MP4, whose streams are found in the data) keeps the node's caps. The formats are read when the node is added: select tracks before `add_demuxer`.
- Solver (`negotiation/solver.rs`) negotiates **per link, first intersection wins** (NOT a global constraint solver).
- On a mismatch, `diff_caps()` reports which **`ConvertAxes`** (`FORMAT|GEOMETRY|RATE|MEMORY`) conflict, and `ConverterRegistry::plan()` covers them with the cheapest **chain** (several converters per link). It returns `None` — a negotiation error — if it cannot cover them ALL; a partial chain is never emitted. Chain order: downscale ⇒ scale-then-convert, upscale ⇒ convert-then-scale.
- **A spliced chain is negotiated again, and `prepare()` inserts what that pass finds too** (#739), until a pass finds nothing — a converter can disagree with its own neighbour (the scaler a 10-bit downscale puts first takes no 10-bit input, so a `videoconvert` goes in front of it). Four rounds that do not settle are an `Error::Negotiation` naming the links; a successful `prepare()` leaves `pending_converters()` empty.
- Registered: `videoconvert` (FORMAT), `videoscale` (GEOMETRY), `audioconvert` (FORMAT), `audioresample` (RATE), `memorycopy` (MEMORY), `identity` (NONE — so it can never be auto-inserted). Factories take a `ConversionRequest` and configure themselves from the sink's caps.
- Auto-insertion only fires when the **source** side pins the property (`Any ∩ Fixed = Fixed` never conflicts) — i.e. v4l2/screen-capture-rooted graphs and `EncoderElement`.
- `ConverterPolicy::{Deny (default), Warn, Allow}`; `pipeline.prepare()` fails with a helpful error under Deny; `prepare_with_auto_converters()` = Warn; `set_converter_policy(...)`.
- `MemoryLayout::{NONE, SSE, AVX, AVX512}` requests aligned buffers. Nothing in the tree calls `SharedArena::new_avx`/`new_avx512` any more: plain `new` is already 64-byte aligned, which covers all four.

## Clock System

- `ClockTime` is ns with `ZERO`/`MAX`/`NONE` sentinels; arithmetic saturates and propagates `NONE` rather than panicking.
- `SystemClock` (monotonic) and `PipelineClock` (base_time, `running_time()`, async `wait_until`/`wait_for`) implement the `Clock` trait.
- `ClockProvider::{provide_clock, clock_priority}` — priority bands: 0–99 software, 100–199 hardware audio, 200–299 network, 300+ PTP.
- **Automatic selection**: the executor picks the highest-priority element-provided clock (`AlsaSink` or `PipeWireSink`, 150 — both an `AudioClock` over a `PlayedPosition`, #330) and records which node provided it — that node is the sync master. Every element gets the clock; the running-time origin is one shared, re-anchorable `SyncBase`, and a paced sink's wait is interruptible by a flush. Detail: `src/pipeline/CLAUDE.md`.

## Codecs & Devices (feature-gated)

Per-codec and per-device specifics — supported types, their feature flags, encoder defaults and control semantics, and container/RTP/RTSP behaviour — live in `src/elements/CLAUDE.md`, loaded when working under that directory.

## Plugin System

- ABI: `PluginDescriptor`/`ElementDescriptor` (`#[repr(C)]`), `PARALLAX_ABI_VERSION = 23`, entry symbol `parallax_plugin_descriptor`, loaded with libloading. Element instances cross the boundary as double-boxed `DynAsyncElement` raw pointers — so **adding a method to `AsyncElementDyn` changes the vtable and requires an ABI bump**, and so does changing the layout of anything one returns (full history in `src/plugin/descriptor.rs`; recent: 9 `set_negotiated_memory` #145, 10 `retained_buffers`+`passthrough` #189, 11 `MemoryType::External` #194 — a by-value enum grew a variant, 12 `finish` #221 — a new vtable slot, 13 `set_clock` takes an `Arc<SyncBase>` #265 — a slot's *signature* changed, plus `Demuxer::take_downstream_event`, 14 `MediaFormat`/`FormatCaps` grew a `Text` variant #279 — caps cross by value, so an old plugin could be handed a discriminant with no arm, 15 `ExecutionHints` lost its isolation fields #322 — returned by value, 16 `mux_pads`/`process_mux`/`process_mux_inline`/`mux_pad_ended` #351 — the muxer pad slots, 17 `AudioCodec::Flac` #323 — by value, the #279 reason, 18 `take_pending` #463 — a new slot: a transform's further outputs for one input, 19 `as_sync_element` removed #452 — a slot gone, 20 `SampleFormat` grew byte-order and 64-bit variants #462 — by value, 21 `input_caps`/`output_caps` removed #474 — two slots gone, 22 `MessageKind::Chapters` #327 — a plugin posts bus messages by value, so a variant added mid-enum is the #279 reason again, 23 `SyncBase` grew a playout delay #347 — a plugin reads the `Arc<SyncBase>` `set_clock` hands it inline, so a new field moved its offsets). `tests/pipeline_integration.rs::test_plugin_abi_version` pins the constant to force the decision.
- Authoring: `define_plugin!` macro_rules (uses `paste`; what `examples/example-plugin` uses) or `parallax-macros` proc-macros (`#[pipeline_element(...)]` + `plugin!{}`, feature `macros`).
- `PluginLoader::load_from_path` (unsafe) validates ABI version + descriptor; `PluginRegistry` indexes elements and can back `Pipeline::parse` names.
- Search paths for `load_by_name`: `.`, `/usr/lib/parallax/plugins`, `/usr/local/lib/parallax/plugins`.

## Observability

- `observability::metrics` (call `init_metrics()` first) and `observability::tracing_support`. Emitted metric names are prefixed `parallax_`.
- Env vars: `PARALLAX_TRACERS` (tracer activation), `PARALLAX_DOT_DIR` (DOT dumps on state transitions).

## Gotchas & Pitfalls (read before writing code or docs)

1. **No process isolation.** Removed in da6df59. `ElementStrategy` = Async|RealTime only. Old docs mentioning `run_isolated`, `ElementSandbox`, "isolated process" strategy, or `src/execution/` are describing deleted code.
2. **One `PixelFormat`, one `SampleFormat`**: the converters work on `format::PixelFormat` itself (`converters::PixelFormat` is a re-export, #447) — it has 15 variants and conversion code for 11: `PixelFormat::CONVERTIBLE` is the 9 read *and* written, `HIGH_BIT_DEPTH` the two 10-bit formats only read (#324), and `VideoConvert::new`/`ScaleEngine::new` refuse the rest with `UnsupportedPixelFormat`. `SampleFormat` is one enum too (#462): 9 variants with the byte order in the name (`S16Le`, `F32Be`, `F64Le`, …), used by caps, `Metadata.format`, the wire, the converters, the audio codec traits and the ALSA/PipeWire elements — there is no `AudioSampleFormat`, `AlsaSampleFormat` or `converters::audio::SampleFormat` to map to. Everything the tree produces is little-endian; an element that takes only some formats says so with an error naming the format, not with a narrower enum.
3. **`Tee` no longer exists**; fan-out needs no element — link one src pad to several sinks, and use `link_lossy()`/`LinkPolicy::DropOldest` on a branch allowed to fall behind (a `Block` branch back-pressures every sibling). Detail: `src/pipeline/CLAUDE.md`.
4. **`temporal::Timestamp` ≠ `clock::ClockTime`** — separate types, no conversion provided. Typed temporal joins use `Timestamp`; buffers/events use `ClockTime`.
5. **`typed::merge` is 2-source alternating interleave**, not N-way funnel. `typed::run_async` is `spawn_blocking` around the sync loop, not native async.
6. **`Executor::start` is sync**; only `run()` is async.
7. **Arena format is v5** (`ARENA_VERSION`). Detail: `src/memory/CLAUDE.md`.
8. **The segment abstraction is gone**: `MemorySegment`, `IpcHandle`, `MappedFileSegment`, `HugePageSegment`, `MemorySrc`/`MemorySink` do not exist. Detail: `src/memory/CLAUDE.md`.
9. **Vulkan Video decode is wired but hardware-unvalidated**, and **VA-API output is Y-tiled and ships without HEVC** — read `src/gpu/CLAUDE.md` before touching either.
10. **Every example file has an `[[example]]` entry in Cargo.toml**, feature-gated ones carrying `required-features`. Add one when you add an example: without it, cargo builds the file under default features and there is nowhere to hang the gate — which is how 42/43/44 ended up hand-rolling `#[cfg(not(feature))]` stub `main`s that printed a message instead of failing.
11. **All four benches are real** (`memory_pool`, `throughput`, `colorspace` — rewritten in 67f9e26 — and `media_path`, the demux/decode/convert path behind `just bench-media`): arena acquire/reclaim, `Buffer` clone cost (guards the no-syscall invariant), pool contention, `from_fd` attach; pipeline EOS throughput async+hybrid, fan-out per `LinkPolicy`, `AsyncRtBridge`/eventfd.
12. **`AlignmentStrategy::Interpolate` needs `B: Lerp`** — it resamples the *right* stream onto the left's timestamps, and only `TemporalJoin::try_emit_interpolated` honours it. Plain `try_emit` returns `None` for that variant (it used to silently run `Nearest(10ms)`, discarding the caller's `Duration`).
13. **`Error::PoolExhausted` is recoverable (the buffer is shed), `Error::Shutdown` is a clean quit; every other `Err` from `process()` ends the run.** Encoders call `OutputArena::admit()` *before* encoding; decoders never skip an input. Detail: `src/pipeline/CLAUDE.md`.
14. **`elements::codec` is compiled only when at least one codec feature is enabled** (see the `#[cfg(any(...))]` on `pub mod codec` in `elements/mod.rs`). Consequence: unit tests inside codec modules (including the always-present `EncoderElement`) do NOT run under default features — they run in CI's sensor combo and feature-specific jobs. When adding a codec feature, add it to that cfg list or the module silently won't compile.
14b. **The codec header parsers are always compiled** (`parallax-core/src/codec/`: `annexb`, `adts`, `vpx`, `av1`, `h264`) — don't feature-gate code that only uses them. Detail: `parallax-core/CLAUDE.md`.
14c. **`ScaleEngine` (converters/) is the slice-level scaler; the `VideoScale` *element* wraps it** — one `ScaleMode` enum is shared by both, so a change to scaling behaviour touches both surfaces.
15. **Sinks that wait are `AsyncSink`s** — `AppSink` (`add_async_sink`), `IpcSink`/`IpcSrc`, `FileSink`, `AutoVideoSink`, `HttpSink`, `WebSocketSink`. Never block a tokio worker in `consume`. Detail: `src/elements/app/CLAUDE.md`.
15b. **HTTP is `reqwest` behind `elements::HttpClient`**; error messages carry a URL only through `elements::redact_url`. Detail: `src/elements/network/CLAUDE.md`.
16. **Data plane vs signaling plane** (#182, design.md principle 8): shared memory carries payloads, channels carry ~400 B `Buffer` handles — zero copies/allocs per hop. Don't propose replacing in-process links with a shm queue; the kanal experiment settled it (cancel-unsafe recv loses messages), and any replacement must meet the six invariants in design.md § 8.
17. Types that do NOT exist (stale docs may mention them): `CpuArena`, `HeapSegment`, `MemoryPool`, `SharedMemorySegment`, `PipelineExecutor`, `ElementSandbox`, `Affinity`, `VideoDecoder`/`DecoderElement` (video decoders impl `Transform` directly, #160), `Element`/`ElementAdapter`/`SyncElement`/`PipelineElement`/`Simple*`/`Src`/`Snk`/`Xfm` (#452 — one trait family), `ControlSignal` (superseded by the flush epoch, #157), `PendingRecv` (the kanal-era stashed-future workaround), `LocalLink`/`LocalSender`/`LocalReceiver` (deleted with kanal — in-process links are the executor's per-edge `tokio::sync::mpsc` channels), `parallax-inspect`/`parallax-top` binaries (`parallax-launch` EXISTS since #187 — feature `cli`).

## Code Style

- thiserror for errors; tracing for logs; keep element `process()` sync (async only for real I/O).
- Derive rkyv traits for IPC-crossing types.
- **One way of doing a thing** (#454): what a change replaces is deleted in that change and the break goes in the CHANGELOG — no deprecated aliases, no second path kept "for compatibility". `tests/no_second_paths.rs` fails if a source file uses the word such paths were labelled with.
- Tests colocated per module + integration tests in `tests/`; run `just check` before committing.

## Documentation Map

**This file is the map; the detail is beside the code** and is loaded when you work there:

| File | Holds |
|------|-------|
| `parallax-core/CLAUDE.md` | what the core owns, the wire schema, timed text, what `Metadata` carries, codec header parsers |
| `parallax-media/CLAUDE.md` | the media crate's rule, where its tests run, what moves into it |
| `parallax-web/CLAUDE.md` | the wasm bindings, the viewer, `web-e2e` |
| `src/pipeline/CLAUDE.md` | pads, flush/finish, runtime control, the factory, stopping, seeking, segments, pause, QoS, clocks and `SyncBase` |
| `src/wire/CLAUDE.md` | a pointer: the IPC descriptor's rules are in the core's file |
| `src/memory/CLAUDE.md` | arenas, pools, output budgets, the allocation rule, dma-buf/External, IPC |
| `src/elements/CLAUDE.md` | the per-codec and per-device table |
| `src/elements/demux/CLAUDE.md` | what demuxers declare, discontinuities, fragmented MP4, audio renditions |
| `src/elements/streaming/CLAUDE.md` | `HlsSrc`: follower, low latency, the live edge |
| `src/elements/network/CLAUDE.md` | the zenoh planes, end of stream across the wire, HTTP |
| `src/elements/app/CLAUDE.md` | GPU presentation, dma-buf import, async sinks |
| `src/gpu/CLAUDE.md` | Vulkan Video, VA-API |
| `src/server/CLAUDE.md` | the HTTP server service: routes, limits, shutdown |
| `parallax-player/CLAUDE.md` | Twitch, YouTube, addresses, MPRIS |

A change that crosses areas (a demuxer that seeks, a sink that paces) needs the other area's file too — read it, the summaries here are not enough to work from.

User guides in `docs/` (`docs/README.md` is the index; `docs/design.md` carries the design rationale).
`docs/research/` is **historical** — it may describe superseded designs. Active implementation plans in `plans/` (`plans/README.md` for status).
