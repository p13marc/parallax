# parallax-pipeline-core

The half of [Parallax](https://github.com/p13marc/parallax) that names no
operating system: what a stream *is*, without anything that moves one.

```toml
[dependencies]
parallax-pipeline-core = "0.17"   # the library is `parallax_core`
```

| Module | Holds |
|---|---|
| `format`, `metadata` | `MediaFormat`, codecs, pixel and sample formats, colour and display geometry; `Metadata`, the timestamps and flags every buffer carries |
| `codec` | Bitstream readers: Annex-B (H.264/H.265), the H.264 SPS (picture size, reorder depth), ADTS, MPEG audio, VP8/VP9, AV1, ID3 — and `webcodecs::codec_string`, the RFC 6381 string a browser's decoder is configured with |
| `wire` | The stable code table, `WireMetadata` (rkyv) and `FrameMeta` (CBOR, behind the `cbor` feature) — what crosses a process or a machine |
| `video` | Plane layout, letterboxing, colour matrices and the presentation shader (`PRESENT_WGSL`) |
| `subtitle` | Timed-text cues, SRT, ASS dialogue text |
| `m3u8`, `media_key` | The HLS playlist parser; the `@media` key reader |
| `clock`, `memory`, `error` | `ClockTime`, `MemoryType`, `Error` |

There is no tokio in it, no file descriptor and no buffer, and it builds for
`wasm32-unknown-unknown` — which is the point: a browser, or anything else
that cannot link the engine, reads a Parallax stream with the same code the
engine does.

**If you are writing a pipeline, depend on
[`parallax-pipeline`](https://crates.io/crates/parallax-pipeline) instead.**
It re-exports all of this under its own paths (`parallax::format`,
`parallax::codec`, …), and the two are released together at the same
version.

Rust 1.97 or later. MIT or Apache-2.0.
