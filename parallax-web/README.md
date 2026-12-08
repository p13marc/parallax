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
| `letterbox(sw, sh, dw, dh)` | `[x, y, w, h]`, the same arithmetic the native player uses |

Codec strings are read from the stream itself for every codec the plane
names: `avc1.…` and `hev1.…` from the SPS, `vp09.…` from a keyframe's header,
`av01.…` from the sequence header, and plain `vp8`. VP9 is the one with a
caveat — its level is not in the bitstream, so the string carries the smallest
level that fits the frame size.

## The viewer

`viewer/` is a small live viewer built on those functions: one `@media` key,
gated on keyframes and sequence gaps (`viewer/gate.js`), decoded with
WebCodecs, the newest frame drawn each animation frame.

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

Then give the page the same key. A viewer that joins mid-GOP waits for the
next keyframe; the publisher asks its encoder for one when its *first* viewer
arrives, not for later ones.

## Checking it

```sh
just check-web
```

runs the crate's tests on the host, builds it for `wasm32-unknown-unknown`,
generates Node glue, and drives the generated module — and the viewer's gate —
from `smoke.mjs` against the fixtures the engine itself is tested with,
including the `FrameMeta` vectors shared with zensight.

What that does **not** cover is the page decoding a real stream: that needs a
router, a publisher and a browser, and is checked by hand.

## Tooling

- `rustup target add wasm32-unknown-unknown`
- `just install-wasm-bindgen` — the CLI must match the `wasm-bindgen` version
  pinned in `Cargo.toml` exactly, or it refuses the module.
- node and npm, for the smoke test and the viewer's bundle. The bundle step
  exists because zenoh-ts imports a WebAssembly module of its own as an ES
  module, which browsers do not load yet; `viewer/build.mjs` resolves that at
  bundle time.
