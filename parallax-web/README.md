# parallax-web

The browser end of a parallax stream.

The engine does not run in a browser — its buffers are memfd-backed and its
scheduler is a thread pool — and it does not need to. A browser already has a
transport (zenoh-ts), a decoder (WebCodecs) and a display (canvas). What it
lacks is parallax's *definitions*: what an `@media` key says, what the sample
attachment holds, where a decoder may start, which codec string a stream
needs. Those live in [`parallax-core`](../parallax-core), which names no
operating system, and this crate puts them behind a `wasm-bindgen` surface.

```
zenoh-ts ── sample ──▶ decodeFrameMeta(attachment)  ─┐
                       codecString / isKeyframe(au)  ├─▶ WebCodecs ─▶ canvas
                       parseMediaKey(key)            ─┘      letterbox()
```

| Function | Answers |
|---|---|
| `parseMediaKey(key)` | codec, tier, and whether it is a `preview/` key |
| `decodeFrameMeta(attachment)` | keyframe flag, timestamps (µs), sequence, size — or `undefined` for a foreign attachment |
| `codecString(codec, accessUnit)` | the `VideoDecoderConfig.codec` string; `undefined` until a keyframe's headers arrive; throws for a profile no browser decodes |
| `isKeyframe(codec, accessUnit)` | whether a decoder can start here, from the bytes |
| `decodeKlv(bytes)` | a KLV packet's MISB ST 0601 fields in engineering units (`timestampUs`, `missionId`, `sensorLatitude`, `platformHeading`, …), plus `isSt0601`, `checksumOk` and `length`; throws for bytes that are not a packet, reports a bad checksum instead of throwing |
| `new TsDemuxer()` → `push(bytes)`, `flush()`, `discontinuity()` | MPEG-TS in, access units out (`TsUnit`: `codec`, `video`, `pid`, `timestampUs`, `decodeTimestampUs`, `keyframe`, `discontinuity`, `data`) — the parser the engine's `tsdemux` runs |
| `new FMp4Demuxer()` → `push(bytes)`, `discontinuity()` | fragmented MP4 (CMAF) in — init segment first — samples out (`Mp4Unit`: `codec`, `video`, `timestampUs`, `decodeTimestampUs`, `durationUs`, `keyframe`, `discontinuity`, `data`) — the parser the engine's `fmp4demux` runs |
| `letterbox(sw, sh, dw, dh)` | `[x, y, w, h]`, the same arithmetic the native player uses |

Codec strings are read from the stream itself for every codec the plane
names: `avc1.…` and `hev1.…` from the SPS, `vp09.…` from a keyframe's header,
`av01.…` from the sequence header, and plain `vp8`. VP9 is the one with a
caveat — its level is not in the bitstream, so the string carries the smallest
level that fits the frame size.

## The viewer

`viewer/` is a small live viewer built on those functions: one tile per
`@media` key, each gated on keyframes and sequence gaps (`viewer/gate.js`),
decoded with WebCodecs, its newest frame drawn each animation frame.

Give it several keys, separated by spaces, and it lays them out as a wall.
The tiles share a session and nothing else: each has its own decoder, its own
counts, and its own word for how the stream is doing (`viewer/streams.js`) —

| | |
|---|---|
| *no publisher yet* / *waiting for the first picture* | nothing has arrived |
| *live* | samples are arriving |
| *stalled* | nothing for three seconds, from a publisher that is still there or cannot be told |
| *publisher gone* | the publisher's liveliness token was withdrawn — a parallax `ZenohSink` declares one on its key — and nothing has come since |

A stalled or abandoned tile dims its last picture rather than leave it
looking current, and comes back by itself when samples do.

`index.html?router=ws://host:10000&key=<key>&key=<key>` fills the form in and
starts, so a wall is a link.

Live only. No seek and no pause — nothing travels upstream across a machine
boundary — and no sound: the `@media` plane carries pictures.

```sh
just build-web      # the .wasm, its JS glue, and the page's bundle
just serve-web      # http://localhost:8080
```

It needs two things on the other end:

1. **A zenoh router with the remote-api plugin**, which is what zenoh-ts
   speaks WebSocket to (port 10000 by default):

   ```sh
   zenohd --cfg 'plugins/remote_api/websocket_port:"10000"'
   ```

2. **A publisher on the `@media` plane.** With no camera, a test pattern:

   ```sh
   cargo run --features cli,zenoh,h264 --bin parallax-launch -- \
     videotestsrc is-live=true pattern=ball ! videoconvert out-format=i420 ! h264enc ! \
     zenohsink key=demo/v1/local/@media/test/pattern/video/h264/main profile=media
   ```

   With one, `rtspsrc location=rtsp://… ! zenohsink key=… profile=media` —
   the camera's own H.264, not re-encoded.

`examples/66_camera_gateway.rs` publishes several cameras this way, scaled
down, and encodes only the ones somebody is watching.

Then give the page the same key. A viewer that joins mid-GOP waits for the
next keyframe; the publisher asks its encoder for one when its *first* viewer
arrives, not for later ones.

**WebGPU.** Where the browser has WebGPU the tiles are drawn with it — one
device, one submission a repaint, the decoder's frame imported without a
copy where the browser can (`importExternalTexture`), copied once on the
GPU side where it cannot — and with the 2D canvas otherwise, per tile; the
caption says which (`gpu, imported`, `gpu, copied`, `2d`). `?renderer=2d`
asks for 2D everywhere. When a tile's metadata names the place the sensor
is looking at, the centre of its picture is marked. `just web-gpu-check`
paints through that code in headless Firefox and reads the pixels back.

**Metadata over a picture.** A tile may name a second key: `<picture
key>#<metadata key>` shows what arrives on the second one over the first.
Each sample there is one KLV packet (MISB ST 0601) — what a `ZenohSink` on
the parallax plane publishes when it is fed `KlvEncoder`'s packets — read
with `decodeKlv` and shown as a few lines: platform and mission, where the
sensor is and how it is turned, what it looks at, and the packet's time. The
key is given rather than derived because the `@media` plane carries pictures
and nothing else, so the metadata lives wherever the deployment put it. A
packet with a bad checksum is counted and not shown; metadata that has
stopped arriving is shown with its age. In a link the `#` is `%23`.

## Checking it

```sh
just check-web
```

runs the crate's tests on the host, builds it for `wasm32-unknown-unknown`,
generates Node glue, and drives the generated module — and the viewer's gate
and stream-health logic — from `smoke.mjs` against the fixtures the engine itself is tested with,
including the `FrameMeta` vectors shared with zensight.

What that does **not** cover is the page decoding a real stream. That is

```sh
just web-e2e
```

(`scripts/web_e2e.py`): a private `zenohd` with the remote-api plugin, a
`parallax-launch` test pattern published on `@media`, and the viewer in
headless Firefox on a throwaway profile, all on loopback. It passes when the
page has *drawn* frames — the tile's own count, and more than one colour on
its canvas — and skips (exit 77) when `zenohd`, the plugin or Firefox is
missing. `ZENOH_HOME` names the directory holding `zenohd` and
`libzenoh_plugin_remote_api.so`; both come from the eclipse-zenoh release
archives (`zenoh` and `zenoh-ts`, the `…-standalone.zip` of each), at the
version of the `zenoh` crate. CI does not run it: the runner has neither.

`python3 scripts/web_e2e.py --streams 4 --stop-one` is the wall: four
publishers, four tiles that each have to draw, then one publisher stopped —
its tile has to say so and the others have to go on.

`--codec av1` publishes AV1 instead (`av1enc low-latency=true`; the launcher
then needs `av1-encode`, and a release build — rav1e unoptimised makes a
frame every few seconds).

## Tooling

- `rustup target add wasm32-unknown-unknown`
- `just install-wasm-bindgen` — the CLI must match the `wasm-bindgen` version
  pinned in `Cargo.toml` exactly, or it refuses the module.
- node and npm, for the smoke test and the viewer's bundle. The bundle step
  exists because zenoh-ts imports a WebAssembly module of its own as an ES
  module, which browsers do not load yet; `viewer/build.mjs` resolves that at
  bundle time.
