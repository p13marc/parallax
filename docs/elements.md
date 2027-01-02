# Element Catalog

Complete reference of built-in elements, organized by module under `src/elements/`. Feature gates are shown as `[feature]`; unmarked elements are always available (default features).

For the element *trait system* (how to write your own), see [getting-started.md](getting-started.md) and [api.md](api.md).

## Pipeline-string factory names

`Pipeline::parse` (and the `parallax-launch` binary, feature `cli`) instantiate elements by factory name. Unknown properties are **hard errors**; `name=` sets the node name on any element. Feature-gated names error with the feature to enable. The grammar is a strictly linear chain — mux/demux, fan-out, and closure-taking elements (Map/Filter, AppSrc/AppSink) need the programmatic API.

Always available:

| Factory name | Type | Properties |
|---|---|---|
| `nullsource` | `NullSource` | `count` (default 100), `buffer-size` |
| `nullsink` | `NullSink` | — |
| `passthrough` | `PassThrough` | — |
| `identity` | `Identity` | — |
| `inspect` | `Inspect` | — |
| `filesrc` | `FileSrc` | `location` (req), `chunk-size` |
| `filesink` | `FileSink` | `location` (req) |
| `fdsrc` / `fdsink` | `FdSrc`/`FdSink` | `fd` (req) |
| `consolesink` | `ConsoleSink` | `format` = metadata\|hex\|text\|full, `prefix` |
| `datasrc` | `DataSrc` | `data` (req), `chunk-size`, `repeat` (bool), `repeat-count` |
| `testsrc` | `TestSrc` | `pattern` = zero\|ones\|counter\|random\|alternating\|sequence, `num-buffers`, `buffer-size`, `rate` (bytes/s), `seed` |
| `videotestsrc` | `VideoTestSrc` | `pattern` = smpte\|checkerboard\|solid\|ball\|gradient\|black\|white\|red\|green\|blue\|circular\|snow, `width`+`height`, `num-buffers`, `framerate` (int or `"num/den"`), `format` = rgba\|rgb\|bgra\|bgr, `is-live` (pace at the framerate; default false = as fast as downstream takes them) |
| `videoconvert` | `VideoConvertElement` | `in-format`/`out-format` = rgb\|rgba\|bgr\|bgra\|i420\|nv12\|yuyv\|uyvy\|gray8, `width`+`height`; nothing is converted *to* yuyv, uyvy or gray8 |
| `videoscale` | `VideoScale` | `width`+`height` (target), `max-width`, `max-height`, `method` = bilinear\|nearest; no props = passthrough |
| `audioconvert` | `AudioConvertElement` | `from`/`to` = u8\|s16\|s16be\|s32\|s32be\|f32\|f32be, `channels`, `out-channels` (mixes mono ↔ stereo); without `to` the samples keep their format, without `out-channels` their channel count |
| `audioresample` | `AudioResampleElement` | `in-rate` (req), `out-rate` (req), `channels` (req when the buffers state no format), `format`, `quality` = fast\|medium |
| `audiodownmix` | `AudioDownmix` | — |
| `gain` | `Gain` | `gain` (req, linear factor) |
| `valve` | `Valve` | `open` (default true) |
| `queue2` | `Queue2` (stream mode) | `max-size-bytes` (default 4 MiB), `low-percent`+`high-percent` |
| `batch` / `unbatch` | `Batch`/`Unbatch` | `max-count` (req), `max-bytes`, `timeout-ms` / `chunk-size` (req) |
| `buffertrim` | `BufferTrim` | `max-size` (req) |
| `bufferslice` | `BufferSlice` | `offset` (req), `length` (req) |
| `bufferpad` | `BufferPad` | `min-size` (req), `fill` (byte, default 0) |
| `timestamper` | `Timestamper` | `mode` = system\|monotonic\|preserve\|pts\|dts |
| `sequencenumber` | `SequenceNumber` | `increment` |
| `delay` | `Delay` | `ms` (req) |
| `throttle` | `Throttle` | exactly one of `interval-ms` \| `rate` (buffers/s) |
| `ratelimiter` | `RateLimiter` | exactly one of `buffers-per-second` \| `bytes-per-second` \| `delay-ms` |
| `tcpsrc` / `tcpsink` | `TcpSrc`/`AsyncTcpSink` | `address` (req), `listen` (bool), `timeout-ms` (src: ends the run when the peer sends nothing for it; sink: when the peer takes nothing); src: `buffer-size` |
| `udpsrc` / `udpsink` | `UdpSrc`/`UdpSink` | `address` (req); src: `buffer-size`; sink: `timeout-ms` (write timeout) |
| `unixsrc` / `unixsink` | `UnixSrc`/`UnixSink` | `path` (req), `listen` (bool), `timeout-ms`; src: `buffer-size` |
| `multicastsrc` / `multicastsink` | `UdpMulticastSrc`/`Sink` | `group` (req), `port` (req); src: `buffer-size`; sink: `ttl`, `loopback` |
| `ipcsrc` / `ipcsink` | `IpcSrc`/`IpcSink` | `path` (req); sink: `capacity` |
| `hlssink` | `HlsSink` | `location` (dir), `target-duration` (s), `playlist-length`, `playlist-name`, `segment-prefix`, `vod` (bool), `discontinuity` (bool, default true), `program-date-time` (bool) |
| `dashsink` | `DashSink` | `location` (dir), `segment-duration` (s), `segment-window`, `manifest-name`, `segment-prefix`, `live` (bool) |

Feature-gated:

| Factory name | Feature | Properties |
|---|---|---|
| `autovideosink` | `display` | `title`, `width`+`height`, `sync`, `max-lateness-ms`, `gpu` (bool, default true — GPU presentation when `display-gpu` is compiled and an adapter exists) |
| `v4l2src` | `v4l2` | `device` (default /dev/video0), `width`+`height`, `format` (fourcc, default YUYV), `buffer-count`, `framerate`, `dmabuf-export` |
| `alsasrc` / `alsasink` | `alsa` | `device` (default "default"), `rate` (48000), `channels` (2), `format` = s16\|s32\|f32\|u8, `buffer-frames`, `period-frames` |
| `screencapsrc` | `screen-capture` | `source-type` = monitor\|window\|any, `cursor` (bool), `max-frames` |
| `pipewiresrc` / `pipewiresink` | `pipewire` | `device` (audio only — video needs a portal target); the sink also takes `rate`/`channels`/`format` (`s16`/`s32`/`f32`/`u8`) to pin a format — unset, it plays each buffer in the format the buffer declares |
| `libcamerasrc` | `libcamera` | `camera` (id) |
| `httpsrc` / `httpsink` | `http` | src: `location` (req), `chunk-size`, `timeout-ms` — **async constructor, needs `parse_async`**; sink: `location` (req), `method` = post\|put\|patch, `content-type`, `timeout-ms` |
| `httpcachesrc` | `http` | `location` (req), `cache-file`, `chunk-size`, `timeout-ms` — async constructor, needs `parse_async` |
| `hlssrc` | `hls` | `location` (req), `variant` = best\|lowest\|a height (`720`, `720p`)\|a bandwidth (`3000k`, `3m`)\|a variant name, `start` = auto\|beginning, `live-edge` (segments, default 3), `segments-ahead` (downloads at once ahead of the one being fed, default 1), `low-latency` (bool: play announced segments as they are made, join 2 back; play LL-HLS parts and preload hints, joined `PART-HOLD-BACK` from the end, with blocking reloads where the server offers them), `timeout-ms`, `stream-timeout-ms`, `chunk-size`, `audio` = off (default here)\|auto\|languages, best first (`en`, `fr,en`)\|a rendition name — a separate audio rendition (#360), which comes out as a second stream only `TsDemuxElement` reads — async constructor, needs `parse_async`. Emits MPEG-TS bytes; the demuxer behind it has pads, so a pipeline string can only do `hlssrc ! filesink` |
| `wssrc` / `wssink` | `websocket` | `url` (req); sink: `mode` = binary\|text |
| `h264enc` | `h264` | `bitrate` (bps), `fps`, `qp`, `keyframe-interval`, `threads` (≥ 2 = that many slices a picture, encoded in parallel; 0/1 = one), `scene-change` (bool), `max-slice-len`, `skip-frames` (bool), `profile` = baseline\|main\|high, `complexity` = low\|medium\|high, `usage` = camera\|screen\|camera-offline\|screen-offline |
| `h264dec` | `h264` | — |
| `av1enc` | `av1-encode` | `speed`, `quantizer`, `bitrate`, `keyframe-interval` (frames; default rav1e's 240), `low-latency` (bool: no reordering, one frame of lookahead — a packet out per frame in, for a live viewer) |
| `av1dec` | `av1-decode` | `threads` (0 = auto), `max-frame-delay` (0 = auto; small values bound dav1d's picture pool and latency but measurably raise decode CPU — constrained frame-threading keeps the workers busier), `apply-grain` (bool, default true) |
| `vp8dec` / `vp9dec` | `vpx` | — |
| `vaapih264dec` / `vaapivp8dec` / `vaapivp9dec` | `vaapi` | — (naming one asks for the video engine: construction failing is an error, not a fallback) |
| `opusenc` | `opus` | `rate` (48000), `channels` (2), `bitrate` (128000), `application` = audio\|voip\|lowdelay (S16 input) |
| `opusdec` | `opus` | `rate` (48000), `channels` (2) |
| `mp3dec` | `audio-mp3` | — (MPEG audio Layers I–III; configured by the stream) |
| `jpegenc` / `jpegdec` | `image-jpeg` | enc: `quality` |
| `pngenc` / `pngdec` | `image-png` | — |
| `rtpsrc` | `rtp` | `address` (req, bind), `payload-type`, `clock-rate`, `buffer-size` |
| `rtpsink` | `rtp` | `address` (req, dest), `payload-type`, `ssrc`, `clock-rate` |
| `rtpjitterbuffer` | `rtp` | `latency-ms`, `max-packets`, `clock-rate` (90000; what the jitter estimate reads the timestamps at, not 0) |
| `rtp{h264,h265,vp8,vp9,opus,av1}pay` | `rtp` | `mtu` |
| `rtp{h264,h265,vp8,vp9,opus}depay` | `rtp` | `donl` (bool, `rtph265depay` only — the sender's `sprop-max-don-diff > 0`) |

`rtspsrc`, `zenohsrc`, `zenohsink`, `httpsrc`, `httpcachesrc` and `hlssrc` build by **awaiting** real I/O, so they need `Pipeline::parse_async` (which is what `parallax-launch` uses); the synchronous `Pipeline::parse` meets one and says so rather than pretending the feature is missing.

| Factory name | Feature | Properties |
|---|---|---|
| `rtspsrc` | `rtsp` | `location` (req), `transport` = tcp\|udp, `timeout-ms`, `video-only`, `audio-only`, `skip-until-keyframe`, `reconnect` (bool, **default true**), `reconnect-max-retries`, `reconnect-initial-backoff-ms`, `reconnect-max-backoff-ms` |
| `zenohsrc` | `zenoh` | `key` (req), `profile` = parallax\|media, `resync-on-discont`, `timeout-ms` (heartbeat, keeps the stream open), `stream-timeout-ms` (ends it), `on-publisher-loss` = wait\|eos |
| `zenohsink` | `zenoh` | `key` (req), `profile` = parallax\|media, `congestion` = block\|drop, `priority`, `express`, `fatal-publish-errors` |

`profile=media` selects the `@media` plane: the codec comes from the key expression (so caps are known before the first sample), the attachment is a CBOR `FrameMeta`, the QoS profile is set (best-effort, drop, interactive-high — **not** express since #262, though `express=true` still overrides it), and wildcards are refused. Both zenoh elements share one process-wide session, opened on first use and configurable with `PARALLAX_ZENOH_CONFIG`. Every session parallax opens enables zenoh **session timestamping** (#245) — the `@media` plane's `FrameMeta` carries no wallclock, so the HLC stamp on the sample is a consumer's only clock for frame age. An operator's config file wins, and gets one warning if it turns timestamping off.

Not registered (use the programmatic API): mux/demux elements (the linear grammar cannot name pads), closure-taking transforms, `AppSrc`/`AppSink`, v4l2-m2m and Vulkan hardware codecs.

Network and device constructors do their I/O (connect/bind/open) at parse time, so a bad address fails the parse rather than the run.

## I/O — `elements::io`

| Element | Description |
|---------|-------------|
| `FileSrc` | Reads a file in chunks; seekable (bytes), reports position/duration |
| `FileSink` | Writes buffers to a file (async sink — `add_async_sink`; tokio::fs, flushed per buffer) |
| `FdSrc` / `FdSink` | Read/write a raw file descriptor. `FdSink` is an async sink: pollable fds (pipes, sockets, ttys) wait on the reactor, regular files fall back to direct writes |
| `ConsoleSink` | Debug-prints buffers (`ConsoleFormat`: text/hex/…) |

## Testing — `elements::testing`

| Element | Description |
|---------|-------------|
| `TestSrc` | Test-pattern byte buffers (`TestPattern`) |
| `VideoTestSrc` / `AsyncVideoTestSrc` | Video test patterns (`VideoPattern`), RGBA output |
| `DataSrc` | Emits buffers from inline data |
| `NullSource` / `NullSink` | Produce empty buffers / discard everything |

## Application integration — `elements::app`

| Element | Description |
|---------|-------------|
| `AppSrc` (+ `AppSrcHandle`) | Push buffers from application code into a pipeline |
| `AppSink` (+ `AppSinkHandle`) | Pull buffers out of a pipeline into application code — add it with `add_async_sink`; a full queue back-pressures upstream by awaiting space (never parking a worker), or use `drop_on_full(true)` to shed instead. See [Reading the end of a stream](#reading-the-end-of-a-stream) |
| `AppVideoSink` (+ `FrameMailbox`) | Hand paced video frames to application code for rendering — add it with `add_async_sink`, take `sink.mailbox()` **before** `Executor::start`. Unfeatured: no winit, no wgpu. It exists because `AutoVideoSink` owns the process's one winit event loop, so a GUI application (Iced, egui, …) that owns that loop itself cannot use it. The sink keeps everything that needs a `ConsumeContext` — the anchor handshake, segment mapping, flush generations, out-of-segment clipping, QoS — and publishes each frame with the running time it is due at; the *host* decides when to show it, because only the host knows when the next vertical blank is (`FrameMailbox::{clock, take_due, next_due}`, and `pipeline::schedule` is a pure function it can call). Back-pressure is the wait for mailbox space, which is what makes the pipeline run at playback speed — and it is **abandoned**, not merely bounded, once the host stops: an occluded window stops redrawing, and waiting there starves the audio branch and freezes the master clock. Bounding each wait is not enough, because every rate in a paced graph is defined by every other one, so shedding one frame per deadline just picks a slow rate and stays at it (that is the bug #293 fixed: a backgrounded player ran at 0.08x and never recovered). Past `with_shed_after` (500 ms with a *due* frame untaken) the sink stops waiting on the host and paces itself instead: it holds each frame until its presentation time, then sheds it, so the pipeline runs at exactly playback speed with nobody watching. Pacing rather than shedding freely is deliberate — with no back-pressure the demuxer runs ahead by the *other* branch's link depth (2.05 s of audio against 1.24 s of video in `parallax-player`), `schedule`'s `MAX_WAIT` presents those frames on arrival, and the picture ends up two seconds ahead of the sound. `with_acceptance` injects what the host can render into the caps, since the sink cannot know. See `examples/64_appvideosink.rs` |
| `AutoVideoSink` `[display]` | Display video in a window (winit; render backends behind a trait since #190 — feature `display-gpu` adds a wgpu backend that takes **I420/NV12 directly**, converts colorspace + letterbox-scales bilinearly in a fragment shader, and presents via swapchain [Mailbox else Fifo]; softbuffer + the CPU blit remain the fallback, with an in-sink YUV→BGRA convert if the GPU was negotiated but init failed at runtime). Caps flip to `[I420, Nv12, Bgra, Rgba]` when the feature + a pre-window adapter probe (`PARALLAX_NO_GPU`/`PARALLAX_FORCE_GPU` override; llvmpipe rejected) + `with_gpu(true)` (default) agree — `parallax::elements::gpu_present_available()` is the same answer, which the player uses to skip `videoconvert` entirely. With the GPU path the sink also opts into `MemoryType::External` (#194: `external_or_cpu` caps), so an External-capable decoder (dav1d) delivers its strided codec-owned frames zero-copy — wgpu uploads them with real `bytes_per_row`; since #196 the CPU runtime-degradation path converts them in place too. YUV frames require `Metadata::video_dims`; RGBA/BGRA keep the size-guess fallback. BT.709/601 chosen by height (≥720 → 709), limited range. `sync=true` paces presentation — see below. Async sink since #172: the pacing wait is an await, so a frozen clock pends the future instead of parking a worker |

### Reading the end of a stream

A pull returns a `Pulled`, not an `Option`, because there are four distinct ways
one can end and a consumer needs to act differently on each:

```rust,ignore
match handle.pull_buffer_timeout(Duration::from_millis(100)).await {
    Pulled::Buffer(buf) => process(buf),
    Pulled::Empty      => {}                    // timed out; the stream is still live
    Pulled::Flushing   => {}                    // app-initiated, recoverable
    Pulled::Ended(EndReason::Eos)        => break,
    Pulled::Ended(EndReason::Error(err)) => return Err(err),
}
```

`EndReason` is sticky and first-writer-wins, so a clean EOS arriving after a
failure cannot hide it. Buffers queued before an element died are still valid and
are handed over **before** the end is reported.

Two ways to observe termination, and the difference matters:

- `end_reason()` — `Some` as soon as the reason is known, even with buffers still
  queued. Use it to react early (tear down, report status).
- `ended()` — resolves only once the queue is *also* drained, i.e. exactly when a
  pull would return `Pulled::Ended`. That is what makes it safe to `select!`
  against `pull_buffer()` without losing frames:

```rust,ignore
loop {
    tokio::select! {
        pulled = handle.pull_buffer() => match pulled {
            Pulled::Buffer(b) => process(b),
            Pulled::Ended(reason) => break reason,
            _ => continue,
        },
        reason = handle.ended() => break reason,
        _ = shutdown.cancelled() => break EndReason::Aborted,
    }
}
```

No polling, and no watchdog: an element that panics is caught and reported as
`EndReason::Error` like any other failure.

`EndReason` lives in `parallax::pipeline` (re-exported unchanged from
`parallax::elements`) because it is the whole graph's answer as much as one
sink's: `PipelineHandle::ended()` is the pipeline-level twin, with the same three
outcomes. A sink only ever sees `Eos` or `Error` — an aborted task cannot deliver
anything, so `Aborted` comes from the handle alone.

## Network — `elements::network`

| Element | Description |
|---------|-------------|
| `TcpSrc` / `AsyncTcpSrc` / `AsyncTcpSink` | TCP client/server streaming (`TcpMode`). `AsyncTcpSink` is the one TCP sink, an async sink (`add_async_sink`): connect, accept and write all await, so `abort()` reaches one waiting for its peer, and `with_write_timeout` ends the run when the peer takes nothing for that long (the sync `TcpSink`, which waited inside `consume`, is deleted, #764) |
| `UdpSrc` / `UdpSink` / `AsyncUdpSrc` / `AsyncUdpSink` | UDP datagrams |
| `UnixSrc` / `UnixSink` | Unix domain sockets (`UnixMode`). `UnixSink` is an async sink — accept/connect/write all await, a client waits for room in a server's full accept queue (#826; `abort()` cuts that wait, the write timeout does not bound it), and `with_write_timeout` ends the run when the peer takes nothing for that long, as `AsyncTcpSink`'s does (#828) (the old broken `AsyncUnixSrc`/`AsyncUnixSink` pair, which re-connected per call, is deleted) |
| `UdpMulticastSrc` / `UdpMulticastSink` | Multicast group receive/send |
| `HttpClient` `[http]` | The HTTP client every HTTP element runs on (#341): a cheap-to-clone handle to one connection pool, passed with `with_client(..)` so elements and application code reuse connections. `client.get(url).header(..).timeout(..).send().await` → `HttpResponse` (`status`, `header`, `url` after redirects, `chunk`/`chunk_within`/`bytes`/`text`); a non-2xx is an error unless `accept_any_status()`. No reqwest type appears in the API. **TLS: rustls with the `ring` provider, never installed as the process default; roots are Mozilla's, compiled in (`webpki-roots`) — not the system store**, so a private CA is not trusted |
| `HttpSrc` `[http]` | HTTP GET source, an **`AsyncSource`** (`add_async_source`). `HttpSrc::open(url).await` / `HttpSrc::builder(url).with_….open().await` issues the request: that response answers seekability (a `206` whose `Content-Range` gives its start, or a `200` with `Accept-Ranges: bytes`) and length, and is the one `produce` then reads — so `Executor::start` does no network I/O. Byte-seekable via `Range`; a body chunk larger than `chunk-size` is split, a smaller one is emitted at once; waits are bounded (100 ms) so `stop()` and seeks are prompt whatever the server does; `with_timeout` bounds the wait for headers and how long the body may go quiet, not the download |
| `HttpCacheSrc` `[http]` | `HttpSrc` + a sparse on-disk cache (#188): everything downloaded is written through at true stream offsets, and a seek into an already-downloaded span is served **from disk** — no reconnect, no re-download. Forward/hole seeks reconnect lazily at the target. Against a server that offers no ranges (a 200 without `Accept-Ranges: bytes`, or a 206 that does not say where its bytes start) the source is not seekable, so, when no other source in the pipeline is, `PipelineHandle::seek*` dispatches nothing and returns `false`, even for a cached target: send a seek into the cache with `send_event_upstream` (`control().ranges()` says what is cached), and one outside it is refused with a bus warning while the stream plays on. Cache is an unlinked temp file by default; `with_cache_file` names a path. Progress: `Queue2RangesHandle` via `control()` + throttled `DownloadProgress`. Built like `HttpSrc`: `HttpCacheSrc::builder(url).with_cache_file(..).open().await`, an `AsyncSource` |
| `HttpReader` `[http]` | Not an element: a remote file as `Read + Seek` for `Mp4Demux`/`MkvDemux`. Downloads on its own thread into a sparse cache, moves the download with `Range` requests, resumes a broken connection. `open`/`read` block. |
| `HttpSink` `[http]` | HTTP POST/PUT/PATCH sink (async sink — one request per buffer, awaited on the element's task and cancelled by stopping the pipeline; bounded by `with_timeout`, 30 s default; a non-2xx ends the run) |
| `WebSocketSrc` / `WebSocketSink` `[websocket]` | WebSocket message I/O. The sink is an async sink: connect/send run on the blocking pool, so a stalled peer pends the element, not a runtime worker |
| `ZenohSrc` / `ZenohSink` `[zenoh]` | Zenoh subscribe/publish on key expressions. Two `WireProfile`s — `Parallax` (rkyv `WireMetadata`) and `Media` (the `@media` plane: CBOR `FrameMeta`, exact keys, `frame` QoS, byte-level keyframe promise); see `docs/zenoh-wire.md`. `ZenohSrc::control()` → `ZenohSrcHandle` (three distinct drop counters, receive rates, `publisher_losses()`, `end_stream()`), `ZenohSink::control()` → `ZenohSinkHandle` (demand signal, publish counters, `request_keyframe()`). End of stream crosses the wire (#224): a terminal sample on the parallax plane, a liveliness token on both — `on_publisher_loss` is `Wait` by default. Publishing copies nothing (#226) |
| `ZenohQueryable` / `ZenohQuerier` `[zenoh]` | Zenoh query handling / querying |

**Stopping an idle sync source** (#572, #639, #640, #762, #763): `TcpSrc`, `UdpSrc`, `UnixSrc`, `UdpMulticastSrc` and `RtpSrc` wait at most 100 ms in one `produce`: for data, a listener for a connection, a client-mode `TcpSrc` for its connect (one non-blocking handshake followed across calls, so a slow one still completes), and a client-mode `UnixSrc` for room in its listener's full accept queue (the connect is tried again on the next call, and a refused or missing socket still fails the run). The call that makes the connection answers `WouldBlock`, and the next one reads (#869). So `stop()` and `abort()` reach an idle one within 100 ms. `UdpSrc`/`UdpMulticastSrc`/`RtpSrc` have no read timeout: a wait that hears nothing answers `WouldBlock`. `UnixSrc` and `TcpSrc` have one, and it does not lengthen the wait: `UnixSrc` sends an empty `TIMEOUT` heartbeat and `TcpSrc` ends the run once the peer has been silent for it, measured across calls.

## RTP / RTCP / RTSP — `elements::rtp` `[rtp]`

| Element | Description |
|---------|-------------|
| `RtpSrc` / `RtpSink` / `AsyncRtpSrc` / `AsyncRtpSink` | RTP over UDP receive/send |
| `RtpJitterBuffer` / `AsyncJitterBuffer` | Reordering + loss detection (`JitterBufferConfig`): a gap is waited for `latency_ms` from when it was first seen, then counted lost; a packet whose place has gone out is dropped; five jumped packets close together are a sender restart, fewer are dropped; `stats().jitter_ms` is the RFC 3550 interarrival jitter at `clock_rate`. `AsyncJitterBuffer` sets no timer: its `recv` takes what may leave now |
| `RtcpHandler` | RTCP sender/receiver reports |
| `RtpH264Pay` / `RtpH264Depay` | H.264 payloading (RFC 6184) |
| `RtpH265Pay` / `RtpH265Depay` | H.265/HEVC payloading |
| `RtpVp8Pay` / `RtpVp8Depay`, `RtpVp9Pay` / `RtpVp9Depay` | VP8/VP9 payloading; a depayloader puts a frame back together from its packets (same RTP timestamp, no sequence gap, up to the marker or VP9's `E` bit) and drops a frame missing a packet (#560) |
| `RtpOpusDepay` | Opus depayloading (no payloader yet) |
| `RtspSrc` `[rtsp]` | RTSP client source (retina): DESCRIBE/SETUP/PLAY, TCP-interleaved or UDP, Basic/Digest auth (also lifted from `rtsp://user:pass@host/...` URLs), `connect_timeout` enforced on each RTSP operation |

`RtspSrc` output framing is controlled by `RtspFrameFormat`: the default
`AnnexB` is self-describing (start codes, SPS/PPS prepended to every keyframe,
ADTS-wrapped AAC), so frames feed `H264Decoder`, typefind, or a raw file dump
directly; `LengthPrefixed` emits 4-byte-length NALs for MP4 muxing. See
`examples/57_rtsp_capture.rs` (record a playable `.h264` file) and
`examples/58_rtsp_display.rs` (decode and display in a window via
`AppSrc → H264Decoder → VideoConvert → AutoVideoSink`). A local test stream is
one command away: `just rtsp-server` (= `scripts/rtsp_test_server.py`).

**Dimensions can arrive after `connect()`.** Many cameras ship an SDP with no
`a=framesize` and no usable `sprop-parameter-sets`, leaving
`StreamInfo::dimensions` as `None`. The stream still announces its geometry in the
first in-band SPS, and parallax adopts it as soon as it arrives — usually within
one keyframe — so `None` is a "not yet", not a permanent property of the stream.

Because `RtspSession` is an `AsyncSource`, adding it to a pipeline moves it and
`session.streams()` becomes unreachable. Take a handle first, exactly as you would
a control handle:

```rust,ignore
let session = RtspSrc::new(url).connect().await?;
let info = session.stream_info_handle();      // BEFORE the move
pipeline.add_async_source("rtsp", session);

// Resolves at once if the SDP had geometry, otherwise one keyframe later.
// `None` means the session ended first.
let (w, h) = info.wait_for_dimensions(0).await.ok_or("session ended")?;
```

`RtspStreamInfoHandle` also has `streams()` and `stream(index)` for a snapshot.

## Flow — `elements::flow`

| Element | Description |
|---------|-------------|
| `Queue2` | Network buffering: `stream` (memory ring), `download` (progressive file), `timeshift` (circular file); posts `Buffering` messages. Download mode is seek-aware (#164): buffers' `Metadata.offset` (stamped by `FileSrc`/`HttpSrc`) keeps `DownloadedRanges` in true stream offsets across seeks (sparse download file, honest holes), a forward byte seek within `seek_forward_threshold` (default 512 KiB) is **absorbed** — the queue answers `Handled`, flushes downstream from its own task, and skips through arriving data to the target with no upstream traffic — while everything else passes through to the source. Progress: clone `Queue2RangesHandle` via `control()` before start (ranges/total/write_pos), or watch throttled `DownloadProgress` bus messages. Serve-from-disk for *backward* seeks is structurally impossible mid-pipeline — that half is `HttpCacheSrc` (#188), a source that owns the cache |
| `Inspect` | 1-in/1-out passthrough counter (buffers/bytes). **Not** a fan-out — it was called `Tee` and never was one. Fan-out needs no element: link one src-pad to several sinks (see [pipeline.md](pipeline.md#fan-out)). The `tee` parse alias was removed in 0.11 |
| `Funnel` | N-to-1 merge (`FunnelInput` handles) |
| `InputSelector` / `OutputSelector` | Switch between N inputs / route to one of N outputs |
| `Concat` | Sequential stream concatenation |
| `Valve` | On/off flow gate (`ValveControl`) |

## Transforms — `elements::transform`

| Element | Description |
|---------|-------------|
| `Map` / `FilterMap` / `FlatMap` / `Chunk` | Functional buffer transforms; 1→N; fixed-size splitting |
| `Filter` / `SampleFilter` / `MetadataFilter` | Predicate, statistical (every-Nth/random/first-N), and metadata-based filtering |
| `DuplicateFilter` / `RangeFilter` / `RegexFilter` | Dedup by content hash; size/sequence ranges; regex match |
| `Batch` / `Unbatch` | Aggregate N buffers into one and back |
| `BufferTrim` / `BufferSlice` / `BufferPad` | Trim to max / extract range / pad to min |
| `BufferSplit` / `BufferJoin` / `BufferConcat` | Split/join at delimiters; concatenate |
| `Gain` | RT-safe audio gain (PCM multiply) |
| `AudioConform` | Bring whatever audio arrives to one fixed rate and channel count — `AudioConform::new(AudioFormat::new(48_000, 2, SampleFormat::F32Le))`. The input format is read **per buffer** from `MediaFormat::AudioRaw`, so a stream that changes under it (a 44.1 kHz advertisement spliced into a 48 kHz programme) is followed; a buffer already in the target format passes through untouched, no copy. Mono ↔ stereo and cubic resampling; surround belongs to `AudioDownmix` in front of it and sample-format conversion to `audioconvert`, and both are refused by naming the element that does them. For the sink behind an HLS or MPEG-TS source: `AlsaSink` plays every sample at the format it was opened with |
| `AudioDownmix` | 5.1/7.1 → stereo fold-down (ITU-R BS.775, LFE dropped, clip-safe normalization); channel count and sample format read per buffer from `MediaFormat::AudioRaw` metadata, rewritten to 2 ch on output; mono/stereo pass through zero-copy |
| `VideoScale` | Resize frames in **any** format the scaler engine supports (I420, NV12, RGB24, BGR24, RGBA, BGRA, Gray8, YUYV, UYVY) — it reads the pixel format from the buffer and errors if the buffer does not declare one. `ScaleMode` picks the filter; source geometry comes from the buffer, target is retargetable at runtime via `ScaleControl` (see [Runtime control](#runtime-control-bandwidth-knobs)). Target == source is a zero-copy passthrough — except for a strided or producer-owned input, which is landed in the arena because the output side is packed CPU. Input caps are `MemoryCaps::external_or_cpu()` since #196: a codec-owned frame is resampled through its own strides, no repack |
| `VideoConvertElement` | Pixel-format conversion (see [formats.md](formats.md)); format and dimensions from buffer metadata, then `with_input_format`/`with_size`, then — only for a buffer that states no format to an element told none — buffer-size auto-detection; a stated format it cannot read is `UnsupportedPixelFormat`, and one stated without dimensions is an error (#567). Re-negotiated when they change mid-stream. Input caps are `MemoryCaps::external_or_cpu()` since #196, so a decoder's strided frame converts in place; output is always a packed arena slot (`cpu_only()`). The no-op arm (same format in and out) forwards the buffer only when it is already packed CPU |
| `AudioConvertElement` | Sample-format conversion (S16 ↔ F32, …) and mono ↔ stereo mixing (`with_output_channels`); negotiation inserts it for either conflict, a channel one only when every count the source declares is mono or stereo and the sink takes mono or stereo (#778), whether or not the sink takes some of those counts as they are (#812), and tells it to assume, for a buffer that states no format, the one count the source declares, or the sink's when the source leaves it open (#742), and the sample format the link delivers, unless the source declares only others (#811). Another channel count is an error at the first buffer, naming `audiodownmix` (the `AudioDownmix` element). The input's sample format and channels are read per buffer from `MediaFormat::AudioRaw`, the constructor's only for a buffer that states none; one that states none in an element told no input count (`with_channels`) is an error when there is a mix to make (#812). Told no output sample format (`with_output_format`) it keeps the input's (#810): negotiation builds it that way for a channel conflict between ends that leave the sample format open (#741). A buffer with nothing to change is forwarded. Caps: any input, and out the output sample format and channel count, each when set (#654) |
| `AudioResampleElement` | Sample-rate conversion. The input is read per buffer from `MediaFormat::AudioRaw`; the constructor's rate, channels and format are only for a buffer that states none, and one that states none in an element told no channel count is an error (#812). Caps: any input, and out the output rate, the channels and sample format passing through (#654) |
| `SequenceNumber` / `Timestamper` | Stamp sequence numbers / timestamps (`TimestampMode`) |
| `MetadataInject` / `MetadataExtract` | Inject stream id/duration/offset; extract metadata to a sideband channel |
| `TimestampDebug` | Log/collect PTS statistics (missing, backwards, jitter); `TimestampDebugLevel` |

## Timing — `elements::timing`

| Element | Description |
|---------|-------------|
| `Delay` | Fixed delay per buffer. An async transform (`add_async_transform`): it waits on the tokio timer, not on the thread |
| `Throttle` | Drop buffers arriving faster than a rate; rate tunable at runtime via `ThrottleControl` (rate 0 drops everything) |
| `RateLimiter` | Limit throughput (`RateLimitMode`). An async transform, like `Delay` |

## Utility — `elements::util`

| Element | Description |
|---------|-------------|
| `PassThrough` | Identity (also a parse-string element: `passthrough`) |
| `Identity` | Pass-through with inspection callbacks (`IdentityStats`) |

## IPC & memory — `elements::ipc`

| Element | Description |
|---------|-------------|
| `IpcSrc` / `IpcSink` | Zero-copy cross-process transport (#179): payloads in shared arenas, per-buffer descriptors + acks in a shared-memory SPSC ring pair with eventfd doorbells; the Unix socket carries only registration/fd-passing/overflow-metadata/teardown. `IpcSink` is an **async sink** (`add_async_sink`), `IpcSrc` an **async source** (`add_async_source`); both await their peer rather than parking a worker, warn after 5 s of silence, and are start-order independent (a client retries until the server binds) |

## Mux / Demux — `elements::mux`, `elements::demux`

| Element | Description |
|---------|-------------|
| `TsMux` / `TsMuxElement` `[mpeg-ts]` | MPEG-TS muxer (config: `TsMuxConfig`/`TsMuxTrack`/`TsMuxStreamType` incl. H.264, AAC, KLV private data); `TsMuxElement` is the pipeline-ready `Muxer` (`pipeline.add_muxer`), with one input pad per track named `video_N` / `audio_N` / `data_N` in track order — link by name with `link_pads`, or with plain `link` to fill them in order. **A video keyframe always opens an output buffer**, flagged `SYNC_POINT`, with PAT/PMT and a PCR ahead of it and `random_access_indicator` set, so a consumer that cuts there gets a stream a decoder can open cold (`TsMux::write_pes_with(.., PesOptions::random_access())` is the same thing one layer down); a buffer's PTS is its first access unit's. **An `AacAdts` track writes ADTS** (#361): ADTS frames go as they come, raw access units (`AacEncoder::new`, an MP4 demuxer) need `TsMuxTrack::with_aac_config(AdtsConfig)` and are given their header, and a raw unit on a track without one is an error rather than a file whose audio nothing decodes — that rule is `TsMux::write_unit_into` (and `write_unit`); `write_pes*` still writes the PES payload exactly as given. **A `DISCONT` input breaks the output** (#379): a new output buffer flagged `DISCONT` (so `HlsSink` writes `#EXT-X-DISCONTINUITY` for a forward jump too), the discontinuity indicator on each PID's first packet after it, and the PCR restarted on the new clock — each pad is expected to flag the break once, and a flag on one pad that leaves it within 2 s of the others (packet loss, an encoder re-anchoring) is a gap on that pad, not a break; helpers `create_av_klv_muxer(h265, aac)` (`aac`: the `AdtsConfig` of raw AAC input, `None` for ADTS frames), `create_video_klv_muxer` |
| `TsDemux` / `TsDemuxElement` `[mpeg-ts]` | MPEG-TS demuxer; `TsDemuxElement` is the pipeline `Demuxer` (pads `video` / `audio` / `data`), fed bytes from any source. One buffer per access unit: a video PES is one, and an **AAC/ADTS or MPEG audio PES is split into its frames** — each with its header still on (so `tsdemux → tsmux` remuxes as is, and `AacDecoder::adts()`/`Mp3Decoder` read their configuration from it), stamped from the PES timestamp plus a sample count. The last access unit on each PID comes out at end of stream (`TsDemux::flush`). All frames from one input share one arena slot. **Timestamps are unwrapped across the 33-bit rollover**, and a **discontinuity** — an input buffer flagged `DISCONT`, or the program clock jumping more than `TsDemux::with_jump_threshold` (default 2 s) — re-anchors every pad with a new `Segment` so running time carries on while the timestamps jump (`TsDemux::discontinuity`, `discontinuities()`). **A second input** (#360): buffers with a non-zero `stream_id` are an HLS audio rendition beside the transport stream — **packed audio** (`PackedAudio`: an ID3 tag whose `PRIV` frame carries the segment's 90 kHz timestamp, then ADTS frames) or an audio-only transport stream, told apart by their first byte. Their access units leave by the `audio` pad, the transport stream's own audio is dropped, and the two are merged by time: the rendition's wait until the transport stream has passed them, compared by discontinuity sequence first (`m3u8::DISCONTINUITY_SEQUENCE`, which `HlsSrc` puts on each segment's first buffer) and decode time second; sound from before the first picture is let go; past 2048 waiting, the oldest leave out of step with a warning |
| `PackedAudio` `[mpeg-ts]` | HLS packed audio (RFC 8216 §3.4) → one buffer per ADTS frame, stamped from the segment's ID3 timestamp plus a sample count, as `TsDemux` stamps the frames of a PES; `TsFrame`s with PID `PackedAudio::PID`. What `TsDemuxElement` reads a rendition with; usable by hand (`push_into`, `discontinuity`, `flush_into`) |
| `Mp4Mux` / `Mp4MuxTransform` / `Mp4FileSink` `[mp4-demux]` | MP4 muxing: `Mp4Mux` is the library writer (over `Write + Seek`, not a `Muxer` element) of H.264, VP9 and AAC tracks; `Mp4MuxTransform` (a transform) and `Mp4FileSink` (a file sink) are the elements, and write H.264. A stream that states no decode times (Matroska input) is given them from the reorder depth its H.264 SPS states, as ffmpeg does (#650), one that opens with frames shown before its first keyframe (an open GOP) included (#717). The first samples of a stream that states its decode times may share one, as `Mp4Demux` gives an x264 MP4 with B-frames (it clamps the decode times before zero at zero): they are decoded back from the first decode time that advances, each its stated duration before the next, so an MP4 remuxes with its own decode times and edit list (#716). **No HEVC** (#715): the `mp4` crate writes a one-byte `hvcC`, which no reader opens, so there is no HEVC track config, and the elements refuse a stream whose `Metadata::format` states H.265, or any video codec but H.264 (`TsMuxElement` writes H.265). **A VP9 track's `vpcC` record always says profile 0, 8-bit, level 3.1** (#868), whatever the stream is: a 10-bit, 4:4:4 or higher-level stream is described wrongly. An AAC rate or channel count the `esds` has no code for is refused, not written as 44.1 kHz or stereo (#719) |
| `FMp4Mux` `[mp4-demux]` | **Fragmented** MP4 muxer (#353), the writing side of `FMp4Demux` and what `DashSink` takes: `FMp4Mux::new().with_video().with_audio(config)`, pads `video_0` (H.264) and `audio_0` (AAC) — `TsMuxElement`'s names, so a graph changes container by changing that element. Its first buffer is the **init segment** (`ftyp` + `moov` with an `mvex`), flagged `HEADER`, written once every declared track has said what it is: the video at its first keyframe (access units before one are dropped and counted — a stream cannot open mid-GOP), the audio at its first ADTS frame, or at construction for raw AAC (`with_audio(Some(AdtsConfig))`; raw AAC with no configuration is an error naming both fixes). A declared track that stays silent for ten seconds of the others, or ends without a word, is left out rather than holding the stream back. Then a **fragment** (`moof` + `mdat`) at each video keyframe once `with_fragment_duration` (default 1 s) has passed — every buffer flagged `SYNC_POINT`, stamped with its first sample's time and its length; audio alone, or audio that goes on after the video pad has ended (#910), is cut by duration. Sample durations come from the next sample's decode time, so only a track's last is taken on trust. H.264 is written as its `avcC` says, length-prefixed, with in-band parameter sets that repeat the record left out. A stream that states no decode times (Matroska) is given them from the reorder depth its SPS states, as `Mp4Mux` gives them (#650), and the init segment carries an edit list that presents each frame at its own time, as `Mp4Mux` writes one (#780). First decode times a demuxer clamped at zero (an x264 MP4 read by `Mp4Demux`, or such a stream read back by `FMp4Demux`) are given back from the first that advances, as `Mp4Mux` gives them back, under the same kind of edit list (#886); for a video track that states its decode times the init segment so waits for its second sample, or past a tied run at its start (one that states none, an encoder's, cannot tie and does not wait). Not yet: HEVC/AV1/Opus, a decode time that goes backwards (an error), `sidx`. `examples/26_dash_output.rs` is the whole pipeline |
| `Mp4Demux` `[mp4-demux]` | MP4/MOV demuxer (tracks, samples, codec info) |
| `FMp4Demux` `[mp4-demux]` | **Fragmented** MP4 (CMAF), fed: bytes in — an init segment, then `moof`+`mdat` fragments, in pieces of any size — and one buffer per sample out on `video`/`audio` pads, stamped as `Mp4Demux` stamps the same track in a file. What goes behind `HlsSrc` when `container()` is `FragmentedMp4`. A fragment leaves whole, its tracks interleaved by decode time. `video_only()` drops the audio pad |
| `MkvDemux` `[mkv-demux]` | Matroska/WebM demuxer (pure Rust via `matroska-demuxer`); source-style `Demuxer` with `video`/`audio` pads (the tracks flagged default, else the first of each: `video_track()`/`audio_track()`, or `with_tracks`), cue-based seek with linear fallback, H.264 → Annex-B conversion; subtitle tracks routed on request (#279). States no DTS: Matroska stores presentation times only (#650). `has_cues()`/`cue_count()` report whether the file carries a cue table — a cue-less file still seeks, by rewinding and scanning, so a caller that seeks at interaction rates should ask first (#282) |
| `StreamIdDemux` | Route buffers by `stream_id` metadata |

N-to-1 synchronization (PTS alignment across pads) is provided by `element::muxer::MuxerSyncState` — see [pipeline.md](pipeline.md#muxing-n-to-1).

## Codecs — `elements::codec`

Codec surface rule (#160): video decoders implement `Transform` directly; audio codecs implement `AudioDecoder`/`AudioEncoder` wrapped by `AudioDecoderElement`/`AudioEncoderElement`; video encoders implement `VideoEncoder` wrapped by `EncoderElement`. All codec traits have `flush()` for EOS draining. Encoder input is borrowed (#146): `VideoEncoder::encode` takes a `VideoFrameRef<'_>` and `AudioEncoder::encode` an `AudioSamplesRef<'_>`, so the wrappers feed the input buffer's bytes without copying; the owned `VideoFrame`/`AudioSamples` remain the decoder-output types and convert with `as_view()`.

| Codec | Types | Feature | Notes |
|-------|-------|---------|-------|
| H.264 | `H264Encoder`, `H264Decoder` (impl `Transform` directly) | `h264` | OpenH264 (BSD-2); needs a C++ compiler. Live bitrate/GOP/QP via `EncoderControl`; resolution follows the buffer's metadata. Knobs: `rate_control`, `skip_frames`, `max_slice_len`, `profile`, `complexity`, `usage_type` |
| H.264 hardware encode | `V4l2M2mH264Encoder` (impl `VideoEncoder`; wrap: `EncoderElement::new(enc)`) | `v4l2-m2m` | V4L2 M2M stateful encoder (RPi, i.MX, Rockchip…); locate with `find_m2m_encoder(b"H264")`; building needs libclang + kernel headers; VAAPI backend planned |
| AV1 encode | `Rav1eEncoder` — a `Transform` itself: `pipeline.add_transform("av1enc", Rav1eEncoder::new(cfg)?)`. Each packet carries the timestamps of the frame it encodes (rav1e looks ahead), `SYNC_POINT` on key frames only, and `Video(Av1)` with its coded size. It also implements `VideoEncoder`, and behind `EncoderElement` the packets are described the same way | `av1-encode` | rav1e, pure Rust; install nasm for SIMD |
| AV1 decode | `Dav1dDecoder` (impl `Transform`) | `av1-decode` | libdav1d system library. A 10-bit stream decodes to `I420_10Le`, which no display draws: put a `VideoConvertElement` to I420 between them (#324) — `Mp4VideoInfo`/`MkvVideoInfo::bit_depth` (from the `av1C` record) says when, before decoding anything, and `AppVideoSink` refuses a format its host does not draw instead of showing noise |
| VP8/VP9 decode | `VpxDecoder::vp8()/vp9()` (impl `Transform`) | `vpx` | libvpx system library (`libvpx-devel`; bindings generated via bindgen, needs libclang at build time); I420 output — `I420_10Le` for 10-bit VP9 (Profile 2) where libvpx is built with high bit depth (`VpxDecoder::decodes_high_bit_depth()`; Debian/Ubuntu yes, Fedora no — elsewhere such a stream is refused in words that say why; no display draws it, so put a `VideoConvertElement` after it, as for 10-bit AV1 — `MkvVideoInfo`/`Mp4VideoInfo::bit_depth` say which streams need one, a WebM's from its first keyframe or intra-only frame) — display-order 1:1 timestamps, mid-stream resolution changes. **VP9 emits `MemoryType::External` zero-copy** when the link negotiates it (#198) — libvpx decodes into buffers parallax supplies and the frame carries their strides; VP8 cannot (libvpx's caller-supplied frame buffers are VP9-only) and declares CPU-only caps |
| FLAC/MP3/AAC/Vorbis one-shot file decode | `SymphoniaDecoder::decode_chunk` (convenience, not an element) | `audio-flac`/`-mp3`/`-aac`/`-vorbis` | Symphonia, pure Rust |
| AAC streaming decode | `AacDecoder::from_asc(&asc)` for raw access units with the configuration out of band (MP4, Matroska); **`AacDecoder::adts()`** for ADTS (MPEG-TS, HLS, RTSP) — no configuration to hand over, it is read from the first frame's header and the decoder is **rebuilt when it changes mid-stream** (impl `AudioDecoder`; wrap: `AudioDecoderElement`) | `audio-aac` | Symphonia packet-level, pure Rust. AAC-LC, mono or stereo. HE-AAC in ADTS is signalled implicitly (the header says LC), so it decodes its **core only** — right speed and pitch, half the sampling rate, no top octave. LATM framing is refused by name |
| Vorbis streaming decode | `VorbisDecoder::from_codec_private` (impl `AudioDecoder`; wrap: `AudioDecoderElement`) | `audio-vorbis` | Symphonia packet-level; takes the Xiph-laced Matroska CodecPrivate directly |
| MP3 / MP2 / MP1 streaming decode | `Mp3Decoder::new()` (impl `AudioDecoder`; wrap: `AudioDecoderElement`) — no configuration: every frame's header says what it is, and the decoder is **rebuilt when the layer, rate or channel count changes** | `audio-mp3` | Symphonia packet-level. Takes Matroska's `A_MPEG/L1`..`L3` blocks and an MPEG-TS's MPEG audio (stream types 0x03/0x04 — broadcast MP2). Input is cut into frames inside: bytes before sync are skipped, a frame split across buffers waits for its rest. A frame that does not decode is skipped with a warning; 64 in a row end the run |
| FLAC streaming decode | `FlacDecoder::from_codec_private(&private)` (impl `AudioDecoder`; wrap: `AudioDecoderElement`) | `audio-flac` | Symphonia packet-level. The configuration is Matroska's `A_FLAC` CodecPrivate (`fLaC` + metadata blocks), an MP4 `dfLa` body, or the 34-byte STREAMINFO alone. One frame per buffer, as Matroska stores it. F32 out whatever the bit depth |
| AC-3 / E-AC-3 decode | `Eac3Decoder::stereo(rate)` / `::passthrough(rate, ch)` (impl `AudioDecoder`; wrap: `AudioDecoderElement`) | `eac3` | oxideav-ac3, pure Rust; self-describing bitstream, no extradata; `stereo` runs the spec LoRo fold-down in-decoder; S16 out |
| Opus | `OpusEncoder::new(rate, ch, bitrate, OpusApplication)`, `OpusDecoder` (impl audio traits) | `opus` | libopus; 48 kHz frame sizes 120–2880 samples |
| AAC encode | `AacEncoder` (impl `AudioEncoder`) | `aac-encode` | FDK-AAC — **license restrictions for commercial use**. `new` emits raw access units (MP4, Matroska), `adts` ADTS frames (MPEG-TS, HLS); `adts_config()` is the stream as an ADTS header names it, for `TsMuxTrack::with_aac_config` |
| JPEG | `JpegEncoder` / `JpegDecoder` | `image-jpeg` | zune-jpeg + jpeg-encoder, pure Rust |
| PNG | `PngEncoder` / `PngDecoder` | `image-png` | png crate, pure Rust |
| **Hardware decode (VA-API)** | `VaapiDecoder::{h264,vp8,vp9}()` / `open(Codec)` (impl `Transform`) | `vaapi` | Intel/AMD video engine, one element for any codec. Packed NV12 out, or P010 for a 10-bit VP9 stream where the GPU decodes Profile 2 (#201, `decodes_bit_depth` says): the depth is read from each keyframe and intra-only frame, and a P010 frame is only ever read back, never sent as a dma-buf (nothing imports one). Construction returns `Err` with the reason so the caller can fall back to software. HEVC is **not** built — see below. Needs libva-devel + libclang to build, a VA driver and `/dev/udmabuf` at runtime. Measured −77% player CPU at 1080p H.264, −47% at 1440p VP9 on Comet Lake Gen9.5 |
| GPU H.264 decode (Vulkan Video) | `HwDecoderElement` | `vulkan-video` | Fully wired but **unvalidated on hardware** (#3); needs Gen12+/RADV. Prefer `vaapi` where it is available |

### Hardware decode: what your driver decodes is a packaging question

`VaapiDecoder` reports what it can do by asking the driver, not by asking the
hardware, and the two differ. A patent-free driver build — Fedora's
`libva-intel-media-driver` is one — omits H.264 and HEVC on a chip whose
engines are perfectly capable of both; the same GPU gains them under RPM
Fusion's `intel-media-driver`. `vainfo` is the ground truth, and the error
string from a failed construction says which codecs the driver admitted to.

The player treats that as a fallback: `--hwdec auto` (the default) tries
hardware, logs the reason if there isn't any, and uses the software decoder.
`--hwdec off` never mentions VA-API at all.

Two limitations are dependency-shaped rather than hardware-shaped, both
tracked in #200:

- **HEVC is not built.** `cros-codecs`' `h265` feature does not compile
  against its published release, so `VaapiDecoder::open(Codec::H265)` errors
  and there is no software HEVC decoder behind it. The demuxers still parse
  the track (`hvcC` from both Matroska and MP4), so this is a clean "not
  supported" rather than a demux failure.
- **A driver with no H.264 gets no VA-API at all.** `cros-codecs` initialises
  every decoder backend with a hardcoded H.264 config and panics when the
  driver has none, whatever codec was requested, so `VaDisplay::
  supports_backend_init()` is checked first and VP8/VP9 fall back to software
  on such a driver. RPM Fusion's `intel-media-driver` avoids it entirely.

Decode output is **Y-tiled** on this driver regardless of the modifier
requested, so the readback de-tiles as it copies (see the root `CLAUDE.md`
gotcha). That is why a VA-API frame cannot ride the pipeline as
`MemoryType::External` the way a dav1d picture can: a `PlaneLayout` describes
strides, not tiles.

Every `VaapiDecoder` in a process runs on one VA display, opened by the first
to ask for it and kept open until the process exits (#733). When each opened
its own, decoders built and dropped on several threads at once could crash
the driver: one display's teardown ran while another thread was using its
own.

### Playing at the stream's speed, not the decoder's

`AutoVideoSink` blits every frame the moment it arrives, so playback speed equals
decode speed — right for a camera preview, wrong for a media player. `sync=true`
(off by default) makes it hold each frame until its PTS comes round on the pipeline
clock:

```rust,ignore
Pipeline::parse("filesrc location=clip.h264 ! … ! autovideosink sync=true max-lateness-ms=40")?
// or programmatically
AutoVideoSink::new().with_sync(true).with_max_lateness(Duration::from_millis(40))
```

Three things to know:

- **The wait is blocking, and that is the mechanism.** Holding the sink's task is
  what back-pressures the decoder and the source down to real time.
- **Late frames are dropped, not shown.** Past `max-lateness-ms` (default 40 ms —
  one frame at 25 fps) the frame is shed and counted via `parallax_buffers_dropped`,
  because showing it would also cost the *next* frame its slot.
- **It degrades rather than stalling.** No clock, no PTS, or `sync=false` all keep
  the historical blit-on-arrival path, and a PTS that jumps more than a second into
  the future is presented instead of slept through.

Pacing is **absolute**: the sink presents when `running_time()` reaches the buffer's
segment running time, against the pipeline's shared origin (`SyncBase`). The origin
is what makes a stream whose timestamps do not start at zero play immediately rather
than stalling for its start offset, and what makes a seek land both branches of an
A/V graph on the same instant — see [pipeline.md](pipeline.md) § A/V synchronization.
The sink used to hold a private anchor pinning its own first frame's mapped time to
whenever it arrived, which threw the segment's absolute mapping away on every seek.

## Reading the clock from an element

The executor selects the pipeline clock before start (highest-priority
`ClockProvider` wins) and hands it to **every** element, so both ends of a graph can
schedule against the same time base.

| Context | Accessors |
|---------|-----------|
| `ProduceContext` (sources) | `clock()`, `running_time()`, `clock_time()`, `base_time()` |
| `ConsumeContext` (sinks) | `clock()`, `running_time()`, `clock_time()`, `base_time()` |

`running_time()` is the one to compare a buffer's PTS against — it is `clock_time()`
minus the pipeline's running-time origin. That origin is shared and re-anchored on a
flushing seek (`ctx.sync()`), not a value captured once at start. Both return `ClockTime::NONE`
when no clock is available (the pipeline was never started, or a unit test built the
context by hand), and a sink that paces presentation must treat that as "consume as
fast as buffers arrive" rather than stalling:

```rust,ignore
fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
    let (Some(_), Some(pts)) = (ctx.clock(), ctx.metadata().pts.to_option()) else {
        return self.present(ctx.input());     // no clock, or no timestamp: blit now
    };
    let now = ctx.running_time();
    // ...wait until `pts`, or drop the frame if it is already too late
}
```

## Runtime control (bandwidth knobs)

Everything here lives in one module: **`parallax::control`**.

`Executor::start()` **moves** each element into its executor task, so
`pipeline.get_element_mut()` returns `None` for anything that is running. To change an
element while it runs you must clone a **control handle from it before `start()`**. The handle
is an `Arc<Atomic…>` — lock-free, allocation-free, safe to call from any thread or task, and
free on the hot path when nothing has changed.

Every controllable element implements `Controllable`, so the accessor is always `control()`.

| Handle | From | Changes |
|--------|------|---------|
| `EncoderControl` | `H264Encoder::control()`, `EncoderElement::control()` | `set_bitrate`, `set_keyframe_interval`, `set_qp`, `set_rate_control`, `set_skip_frames`, `request_keyframe` |
| `EncoderStatsHandle` | `H264Encoder::stats()`, `EncoderElement::stats()` | *read-only*: counters (`frames_encoded`, `bytes_encoded`, `frames_dropped_by_rc`, `last_encode_ns`), rates (`frames_encoded_per_second`, `bits_per_second`, `rc_drops_per_second`) and `encode_latency()` — see the table below |
| `KeyframeHandle` | `…::keyframe_handle()` | `request()` — force the next frame to be an IDR |
| `ScaleControl` | `VideoScale::control()` | `set_target(w, h)`, `set_max_height(h)` / `set_max_width(w)` (aspect-preserving, never upscale), `passthrough()`, `resolve(src_w, src_h)` |
| `ThrottleControl` | `Throttle::control()` | `set_rate(fps)`, `set_min_interval(d)` |
| `JpegQualityControl` | `JpegEncoder::control()` | `set_quality(1..=100)` |
| `ValveControl` | `Valve::control()` | `open()` / `close()` |
| `LoopControl` | `Mp4DemuxSource::control()`, `MkvDemux::control()` `[mp4-demux]`/`[mkv-demux]` | `set_enabled(bool)`, `is_enabled()` — the `with_loop` gapless rewind, switchable while running. Read only at end of file: off mid-lap finishes the lap, on after the demuxer already ended changes nothing |
| `GainControl` | `Gain::control()` | `set_factor(f)` / `set_db(db)`, `factor()` / `db()` |
| `FlowStateHandle` | `Pipeline::monitor_link` | backpressure signalling to live sources |
| `ZenohSinkHandle` | `ZenohSink::control()` `[zenoh]` | *read-only* except `request_keyframe()`: `has_viewers`, rise/fall edge counters, `samples_offered`/`bytes_offered` + their rates, `keyframes_sent`, `publish_errors` + its rate |
| `ZenohSrcHandle` | `ZenohSrc::control()` `[zenoh]` | *read-only*: `samples_received`/`bytes_received` + their rates, three distinct drop counters, `lost_wire`, `last_frame_age`, `publisher_losses`; plus `end_stream()` |
| `Queue2RangesHandle` | `Queue2::control()` (download mode) | *read-only*: downloaded byte ranges, total, write position |
| `CaptureStatsHandle` | `V4l2Src::control()` `[v4l2]`, `LibCameraSrc::control()` `[libcamera]` | *read-only*: frames dropped, by cause — `frames_dropped_backpressure()` (the consumer is behind), `frames_dropped_arena_full()` (the output budget is too small for what downstream holds), `frames_dropped_incomplete()` (the driver did not finish the frame, or says it overran its buffer; `V4l2Src`) — and `frames_dropped()`, their sum |
| `AppSinkHandle` / `AppSrcHandle` | `AppSink::handle()` / `AppSrc::handle()` | async-first `pull_buffer`/`push_buffer` (+`_timeout`; `*_blocking` twins for plain threads), `try_pull_buffer`/`try_push_buffer`, `stats()` |
| `FrameMailbox` | `AppVideoSink::mailbox()` | `clock()` → `PresentationClock` (`None` until the first buffer — an element only sees the clock through its consume context), `take_due(now, max_lateness)`, `next_due()`, `stats()` → `FrameStats` (presented/late/stale/full/clipped), `end_reason()`, `doorbell()`, `id()` (process-unique, so a rebuilt pipeline cannot be mistaken for the old one) |
| `AutoVideoSinkHandle` | `AutoVideoSink::handle()` `[display]` | window events (`try_event`/`event_timeout` → `VideoWindowEvent`: keys as `VideoKey`, mouse, close, resize; bounded and sender-side lossy), `set_fullscreen(bool)`, `is_open()`. No handle taken ⇒ no events |

```rust,ignore
use parallax::control::Controllable;

// No dimensions anywhere: geometry travels in-band, in Metadata.
let scaler  = VideoScale::new();
let encoder = H264Encoder::new(H264EncoderConfig::new().bitrate(4_000_000))?;

// Clone the handles BEFORE the pipeline starts.
let scale   = scaler.control();
let control = encoder.control();
let stats   = encoder.stats();

pipeline.add_transform("scale", scaler);
pipeline.add_transform("enc", encoder);
let handle = executor.start(&mut pipeline)?;   // sync — elements move into their tasks here

// ...later, on a viewer's request or a congested link:
scale.set_max_height(360);      // quarter the pixels, aspect preserved
control.set_bitrate(800_000);   // and a fifth of the bits — no IDR, the GOP survives
println!("{} frames, {:.0} kbps", stats.frames_encoded(), stats.bits_per_second() / 1000.0);
```

Both changes take effect on the next frame, with no teardown.

**Counters, rates, and the window.** Every figure a handle reports is one of two
kinds, and both are there because they answer different questions. A **counter**
is monotonic and never resets: difference it over whatever interval you like, and
hand it to an exporter unchanged. A **rate** is an exponentially-weighted moving
average over a fixed 500 ms window with a 0.72 s time constant
(`control::RATE_WINDOW`, `control::RATE_TIME_CONSTANT`) — deliberately *not* a
caller's choice, because three consumers each picking their own window is three
chances to disagree about what "encoded fps" means. Rates decay toward zero when
writes stop, so a stalled sender reads as stalled rather than freezing at its
last value; counters do not decay, which is why you want both.

| Handle | Counter | Rate — 500 ms EWMA, τ 0.72 s |
|---|---|---|
| `EncoderStatsHandle` | `frames_encoded()` | `frames_encoded_per_second()` |
| `EncoderStatsHandle` | `bytes_encoded()` | `bits_per_second()` — the same units as `EncoderControl::set_bitrate`, so the two are directly comparable |
| `EncoderStatsHandle` | `frames_dropped_by_rc()` | `rc_drops_per_second()` |
| `EncoderStatsHandle` | `last_encode_ns()` — one sample | `encode_latency()` → `EncodeLatency` — a **distribution**, not a rate: p50/p95/p99 + min/max, all-time, each quantised **up** to its bucket (≤19% high, never low) |
| `ZenohSinkHandle` | `samples_offered()` | `samples_per_second()` — **offered, not delivered** (#289): under `CongestionControl::Drop` zenoh discards a sample internally and `put()` still returns success, so on a congested link this and *delivered* diverge silently. No sender-side counter can see the difference; the receiver's `lost_wire()` and `last_frame_age()` can |
| `ZenohSinkHandle` | `bytes_offered()` | `bits_per_second()` — payload only, excluding zenoh framing and the CBOR attachment; offered, not delivered |
| `ZenohSinkHandle` | `keyframes_sent()` | *none* — one per GOP is not a figure anyone reads per second |
| `ZenohSinkHandle` | `publish_errors()` | `publish_errors_per_second()` — real and unbounded since #258, where a failed publish began dropping the sample rather than ending the run (`with_fatal_publish_errors(true)` restores that). Still **not** a congestion signal: under `CongestionControl::Drop`, which the `@media` profile pins, a congested link drops the sample and returns success |
| `ZenohSinkHandle` | `keyframe_requests()`, `rising_edges()`, `falling_edges()` | *none* |
| `ZenohSrcHandle` | `samples_received()` | `samples_per_second()` |
| `ZenohSrcHandle` | `bytes_received()` | `bits_per_second()` — payload only, so it is comparable across the wire to the publisher's own figure; the gap between them is loss |
| `ZenohSrcHandle` | `last_frame_age()` | *is* the smoothing-free reading: how stale the last sample was on arrival. Paired with `lost_wire()` it separates congestion (high loss, seconds of age) from in-flight packet loss (high loss, sub-millisecond age) — the distinction the sender cannot make. Only as good as the clock sync between the two machines |
| `ZenohSrcHandle` | `dropped_queue()`, `dropped_no_slot()`, `lost_wire()`, `dropped_pre_keyframe()`, `publisher_losses()`, `heartbeats()` | *none* — these mean deliberately different things and point at different machines (too slow / arena undersized / never arrived); a smoothed version of any of them says less, not more |

A distribution rather than `last_encode_ns` alone because a single last value
cannot show a tail, and the tail is what causes a dropped frame: one 900 ms
first frame among a thousand 4 ms ones moves `max_ns` and leaves `p95_ns` where
it belongs. Percentiles report the top of their bucket rather than interpolating
inside it — guessing a position across a 1.19× span would make the number look
more precise than it is.

**Predicting the scaled geometry.** If you advertise a stream's size ahead of the frames
— a catalogue, per-tier status, wire metadata — ask the scaler rather than reimplementing
its rounding:

```rust,ignore
let (w, h) = scale.resolve(src_width, src_height);   // exactly what process() will emit
```

`ScaleControl::resolve` is pure and `ScaleControl::new()` needs no element, so this works
without a pipeline. The contract is committed: the derived axis is computed with
`div_ceil`, **then** both axes round *down* to even, and a bound never upscales. Those
first two steps round in opposite directions, which is what makes hand-mirroring the
arithmetic go wrong — 1280×720 bounded to height 480 is **854**×480, not 852×480.

**What costs an IDR and what does not:**

- **A bitrate change is seamless.** It goes in through OpenH264's `SetOption(ENCODER_OPTION_BITRATE)`,
  so the GOP is not broken. Setting the bitrate to the value it already has does nothing at all.
- **Everything else rebuilds the encoder** (GOP length, QP, rate-control mode, frame skipping),
  and a rebuilt encoder leads with an IDR so decoders pick up the new parameter sets.
- **A resolution change rebuilds too**, and must: the encoder re-initialises, and the IDR is what
  makes the new size a clean decoder entry point.

Resolution travels **in-band**: `VideoScale` stamps the produced size into the buffer's metadata
(`Metadata::set_video_dims`), and `H264Encoder` encodes at the size the buffer declares. No
element takes dimensions at construction; one that cannot determine its geometry from the buffer
errors rather than falling back to a stale constructor value.

Things worth knowing:

- **Defaults.** `rate_control` defaults to `RateControlMode::Bitrate` and `bitrate_bps` to 2 Mbps
  — for a crate whose headline feature is live bandwidth control, "the bitrate is a hint" is the
  wrong default. `Bitrate` mode with a zero target is a hard error (OpenH264 would silently fall
  back to ~120 kbps and drop most frames).
- **Frame skipping is off by default.** OpenH264 holds a bitrate target by dropping frames —
  emitting *nothing* for some inputs, which quietly breaks every downstream fps/kbps figure.
  Parallax spends quality instead; use an upstream `Throttle` to shed frames deliberately.
  `EncoderStatsHandle::frames_dropped_by_rc()` counts any that rate control does swallow.
- **In `Bitrate` mode with skipping off**, `qp` is a quality *ceiling*, not a target: the encoder
  may fall below it to make budget. (With a tight ±4 band it simply misses the target instead.)
- **Hardware.** `V4l2M2mH264Encoder` accepts live `set_bitrate`/`set_keyframe_interval` (V4L2
  permits control changes at any time), but some drivers accept the ioctl and then ignore it
  mid-stream — GOP is the usual casualty. Best-effort; verify on your driver.

## Devices — `elements::device`

Gated by any of `pipewire`, `libcamera`, `v4l2`, `alsa`. Backend detection/enumeration helpers: `detect_video_backend`, `enumerate_video_devices`, `detect_audio_backend`, `enumerate_audio_devices`.

| Element | Feature | Capabilities |
|---------|---------|--------------|
| `V4l2Src` | `v4l2` | Camera capture; **DMA-BUF flow-through** (#145: `dmabuf_export: true` + a downstream link that negotiated DmaBuf → zero-copy `MemoryHandle::DmaBuf` buffers, explicit QBUF/DQBUF with release-hook recycling; otherwise CPU copy); configurable frame rate (`framerate: Some((30, 1))`, clamped rate read back via `framerate()`); declares only the format it was opened at (#725: a raw fourcc at the opened size, MJPG as `VideoCodec::Mjpeg`; `supported_formats()` lists the rest); waits for the driver at most 100 ms per `produce`, so a camera that stops delivering does not hold `stop()` (#783), and asks for at least 2 buffers; drops counted by cause in `control()` → `CaptureStatsHandle` (#711, #712) |
| `LibCameraSrc` | `libcamera` | Modern camera API (Raspberry Pi, embedded, UVC); configurable frame rate via `FrameDurationLimits` (best-effort — UVC pipelines may ignore it); PTS from `SensorTimestamp`; drops counted by cause in `control()` → `CaptureStatsHandle`, frames its capture thread had no room for among them (#712, #713) |
| `PipeWireSrc` / `PipeWireSink` | `pipewire` | Audio/video via PipeWire. The source copies each buffer once, on PipeWire's thread, into a slot (#394); its PTS is the buffer's `spa_meta_header` timestamp relative to the first (audio without one: counted in samples, a dropped buffer left as a gap). Audio is the format asked for (PipeWire converts; a different grant is stamped as granted); `video()` offers YUY2, UYVY and packed RGB and each frame leaves packed in the granted format and size, with a duration at a fixed rate (#444). Screen capture is `ScreenCaptureSrc`'s. The sink connects in the stream's own declared format (`with_format` pins one), queues 100 ms beyond the graph's cycle, clips to the segment, pauses, drains at EOS; a named `device` that is absent is an error, never a fallback. It provides the pipeline clock at priority 150, as `AlsaSink` does (#330): what the device has played, counted from the stream's time report each graph cycle, so an underrun stops the clock instead of moving the audio later. It anchors the running-time origin, fills gaps and trims overlaps (`with_gap_fill`/`with_max_gap`) |
| `ScreenCaptureSrc` | `screen-capture` | XDG portal ScreenCast (Wayland-safe); cursor modes, session restore tokens. An `AsyncSource` (`add_async_source`); each frame is copied once, on PipeWire's thread, into a slot of its own arena — packed, in the format PipeWire granted (BGRx/BGRA → `Bgra`, RGBx/RGBA → `Rgba`, RGB, BGR), with PTS and, at a fixed rate, duration (#394) |
| `AlsaSrc` / `AlsaSink` | `alsa` | Audio capture/playback in S16/S32/F32/U8, each pinned in the element's caps so a mismatched upstream gets an `audioconvert` (or a clear `prepare()` error). Both open the device non-blocking and wait for it on the reactor, never on a worker thread, and both resume a device after a system suspend (#571). `AlsaSrc` owns its buffers (a period each) and needs no arena; when downstream is behind it still reads the device, so that it does not overrun, and drops the period. `AlsaSink` plays out what the device holds in `finish`, and an abort drops it. `AlsaSink` **provides a hardware clock** (priority 150) that the pipeline auto-selects: its time base is frames the device actually consumed (`snd_pcm_delay`), so it stops when the device stalls and never runs backwards across an underrun. At a playback rate other than 1x (#280) it writes `frames / |rate|` frames of silence instead of the audio: it plays at the hardware rate and has no pitch-preserving time-stretch, but its clock is its own write cursor, so advancing that cursor at the running-time rate is what keeps the video branch locked. A bus warning says so once per change |

All capture sources default to a `Drop` flow policy and accept `set_flow_state(handle)` for downstream backpressure — see [pipeline.md](pipeline.md#flow-control--backpressure).

Both camera sources stamp `Metadata.duration` with the configured frame duration; PTS is relative to the first captured frame.

### Hotplug monitoring — `DeviceMonitor` (feature `hotplug`)

`DeviceMonitor::new()` watches udev's `video4linux` subsystem on a background thread and emits `DeviceEvent::Added(VideoCaptureDevice)` / `DeviceEvent::Removed { id }` over an unbounded channel (async `recv().await`, `blocking_recv()`, or `try_recv()`). Only capture-capable nodes produce `Added` — metadata-only `/dev/video*` nodes are filtered out. With the `libcamera` feature also enabled, libcamera's own hotplug events are folded into the same stream (backend `LibCamera`, opaque libcamera ids), so one physical USB camera yields one `Added` per backend — filter on `VideoCaptureDevice::backend`. Event latency is ≤ 500 ms.

## Streaming input — `elements::streaming`

| Element | Description |
|---------|-------------|
| `HlsSrc` (feature `hls`) | An HLS **client**: plays a master or media playlist, live or on demand, as one continuous MPEG-TS byte stream — so the graph behind it is the one a `.ts` file plays through: `add_async_source(HlsSrc::open(url, HlsSrcConfig::default()).await?)` → `TsDemuxElement` → decoders. **Variant selection** is at construction (`VariantSelect::{Best, Lowest, MaxHeight, MaxBandwidth, Named}`), among the variants whose `CODECS` the graph can decode (`with_codecs`, default H.264 + AAC); a different variant can be a different codec, so switching is a rebuild, and the menu is posted as a `StreamCollection` (and available before start as `variants()`). **Live**: joins `with_live_edge` segments (default 3) back from the end (`with_start(HlsStart::Beginning)` plays a still-growing recording from its first segment instead), reloads one segment duration after a load that brought something new and half a target duration after one that did not (`with_reload_interval` overrides), and ends at `#EXT-X-ENDLIST`. One segment is downloaded ahead of the one being fed to the pipeline — one, because a download does not slow down for the pipeline, so memory use is bounded at two segments; `with_segments_ahead(n)` downloads `n` at once, for an origin that serves each request slower than the stream plays (YouTube: four at once outrun what one cannot). `control().buffered()` → `HlsBuffer` says how much is in hand: `ahead` (downloaded, not yet emitted, up to the first segment still arriving), `runway` (how long playing can go on before it catches up with the downloads, at the pace each is arriving), `full` (every place taken by a whole download), `complete` (the end of a finished presentation is in) and `emitted_to` (how far into the playlist's time what was emitted reaches — less the position played, what the pipeline holds). `#EXT-X-DISCONTINUITY` — and any skip the source itself had to make — flags the next buffer `DISCONT`, which `TsDemuxElement` re-anchors on. A source that falls out of the window takes up at the oldest segment still listed, or — `with_rejoin(HlsRejoin::LiveEdge)`, what a viewer wants after a long pause — near the live edge; and one that was not read from for longer than its playlist lasts reloads the playlist before asking for anything it listed. A segment that cannot be fetched is retried (`with_segment_retries`), then skipped with a bus warning on a live stream and fatal on demand; a failing reload backs off and keeps trying, for as long as `with_stream_timeout` allows (default: forever). `with_url_refresher` is called for a new playlist URL when a reload is refused (401/403) — signed URLs expire. `control()` → `HlsSrcHandle`: variant, media sequence, segments fetched/skipped/retried, reloads, bytes, bit rate, and `live_latency()` from `EXT-X-PROGRAM-DATE-TIME`. `#EXT-X-DATERANGE` goes to the bus as a `Tag` (`hls-daterange/<ATTRIBUTE>`) for the application to interpret. A **finished** presentation is seekable in time (#346): the landing is a segment's start, positions and seeks are in the playlist's time (zero at the top) whatever the transport stream's own timestamps say, and `TsDemuxElement` passes the seek through. **Low latency** (#347, `with_low_latency`): an origin that names its upcoming segments (Twitch's `#EXT-X-TWITCH-PREFETCH`) is asked for them while they are being encoded, and each chunk leaves as it arrives — about three seconds behind the broadcast instead of seven on a live channel, at the price of nothing held in reserve. **Two containers** (#348): `HlsSrc::container()` says whether the segments are MPEG-TS (→ `TsDemuxElement`) or fragmented MP4 (→ `FMp4Demux`, feature `mp4-demux`); for fMP4 the initialization segment is sent first and again after any break. A segment that is a byte range of a larger file is cut out of whatever the server answers (#371): a `200` with the whole file is skipped through, a `206` is held to the length asked for — and to where it was asked to start (#753), as `HttpSrc` holds one: a `206` whose `Content-Range` starts elsewhere, or that does not say where it starts for a range past byte zero, is refused and retried, then fails the segment (an init segment's range alike). **Back to the live edge**: a live source takes one seek — TIME, to the end (`SeekPosition::end(0)`), sent with `send_event_upstream` because the source is not *seekable* — and rejoins `with_live_edge` segments from the end of a freshly loaded playlist; with `FLUSH` the jump is immediate. **Another variant, same session**: `master()` (on the source or its handle) is the multivariant playlist as read, and `HlsSrc::open_master(master, config)` opens another variant from it without asking the origin again — which on an origin that starts a viewing session per request (Twitch, each with an advertisement) is the difference between changing quality and starting over. **Audio in a rendition of its own** (#360 — every YouTube stream): when the variant's sound is an `EXT-X-MEDIA` audio rendition, the one `with_audio(AudioSelect::{Auto, Languages, Named, Off})` picks is fetched beside it (`Auto`: the group's `DEFAULT=YES`, else its first `AUTOSELECT=YES`, else the first with a playlist — which on a YouTube video with dubbed sound, where no rendition is default, is whichever dub sorts first, so a player passes its viewer's `Languages`, best first; **the default is `Off`**, because only `TsDemuxElement` reads the second stream — a variant left silent by it is said so on the bus), by a second follower in the same task, and its bytes come out as `Metadata::stream_id` 1 (the variant's are 0) — packed audio (ID3 + ADTS) or an audio-only transport stream. The two are interleaved a segment at a time, sound first, by `PROGRAM-DATE-TIME`, playlist time, or segments since each lane's first; every buffer that begins a segment carries its discontinuity sequence (`m3u8::DISCONTINUITY_SEQUENCE`); a seek lands both on the same moment. `TsDemuxElement` merges them by time and sends the rendition's sound out of its `audio` pad. `control().audio()` says which rendition plays, `control().audio_renditions()` lists the group with that one marked (a language menu; another choice is a rebuild). A rendition beside fragmented MP4, or in it, is not played: the stream says so and has no sound. **Not yet**: LL-HLS parts (#347), seeking inside a live window; encrypted playlists are refused by name. `examples/65_hls_play.rs` |
| `m3u8` (module, no feature) | The playlist parser `HlsSrc` uses, public on its own: `m3u8::parse(text)` → `Playlist::{Master, Media}`. URIs are returned as written — resolving them against the playlist's URL is the caller's. Unknown tags are kept (`vendor`), not dropped: what a service adds is the application's to read |

## Streaming output — `elements::streaming`

Not feature-gated (pure Rust).

| Element | Description |
|---------|-------------|
| `HlsSink` | HLS: MPEG-TS segments + M3U8 playlists; live (sliding window) or VOD; multi-variant master playlist for ABR (`HlsVariant`). **A segment starts on a buffer flagged `SYNC_POINT`** once the target duration is reached — feed it `TsMuxElement`, which flags the buffers that open with a video keyframe and writes PAT/PMT ahead of them, and set the encoder's keyframe interval to divide the segment duration. With no sync points it force-cuts at twice the target and warns. **A break in the timeline** — a buffer flagged `DISCONT`, or a timestamp more than a segment behind the last — starts a segment whatever its length and is written as `#EXT-X-DISCONTINUITY` (`HlsConfig::enable_discontinuity`, on by default), with `EXT-X-DISCONTINUITY-SEQUENCE` counting the ones that have left a live window. **A segment that leaves a live window keeps its file** for its own length and that of the longest playlist that listed it (RFC 8216 §6.2.2; `playlist_length + 1` more segments when they are equally long, #862), deleted after a later playlist is written, and a file that cannot be deleted is logged (#748). **A VOD (`is_vod`, factory: `vod`) lists and keeps every segment**, whatever `playlist_length` says (#802). `HlsConfig::program_date_time` (factory: `program-date-time`) writes `#EXT-X-PROGRAM-DATE-TIME` on every segment, which is what a client measures live latency from. `examples/25_hls_output.rs` is the whole pipeline |
| `DashSink` | MPEG-DASH: fragmented MP4 + MPD manifest; live or static; adaptation sets with multiple representations. Cuts on `SYNC_POINT` like `HlsSink`; an initialization segment arriving in band is the buffer flagged `HEADER` (or call `write_init_segment`). Its producer is `FMp4Mux` (#353); `examples/26_dash_output.rs` is the whole pipeline, and its manifest plays in ffmpeg. The manifest's media template now names the files the sink writes (`{prefix}_{number}.m4s` — it said `{prefix}{number}`, so no manifest it had written ever reached a segment). Its timeline is in the stream's own timestamps, with `presentationTimeOffset` at the first segment's start, and a run of equal segments is one `S` with a repeat count (#669). **A break in the timeline** — a buffer flagged `DISCONT`, or a timestamp more than a segment behind the last — starts a `Period` with its own `presentationTimeOffset`, starting where the one before it ends, as `HlsSink` writes `#EXT-X-DISCONTINUITY` (#751; ffmpeg's DASH reader plays only the last Period). Live, `availabilityStartTime` is the wall clock at the first media buffer (#750), and the manifest `finish()` writes is `type="static"` with its `mediaPresentationDuration`, the counterpart of `HlsSink`'s `#EXT-X-ENDLIST` (#749) |
| `SegmentWriter` / `SegmentBoundaryDetector` | Keyframe-aligned segmentation helpers shared by both |

## Metadata — `elements::metadata`

| Element | Description |
|---------|-------------|
| `KlvEncoder` | KLV (Key-Length-Value) encoding for STANAG 4609 / MISB metadata (`KlvTag`, `Uls`, BER lengths); `write_to(uls, &mut store)` puts a packet in a `UnitStore` (`ArenaStore::<KlvProfile>` for a `Buffer`) |
| `KlvPacket` / `Uas0601` | Read a KLV packet back: key, items, checksum verdict; and its MISB ST 0601 fields in engineering units |
| `StanagMetadataBuilder` | Fluent builder for common MISB 0601 fields |

Attach KLV to buffers via `metadata.set_klv(bytes)` and mux it as a private data track in MPEG-TS (`TsMuxStreamType::Klv`).

## Converters — `parallax::converters`

Not elements themselves, but the engines behind `VideoConvertElement`/`AudioConvertElement`/`AudioResampleElement`: `VideoConvert` (YUV↔RGB, SIMD with feature `simd-colorspace`), `AudioConvert`, `AudioResample`, `ScaleEngine` (behind the `VideoScale` element). See [formats.md](formats.md#converters).
