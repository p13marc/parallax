# parallax-pipeline-media

The half of [Parallax](https://github.com/p13marc/parallax) that turns bytes
into bytes without an operating system under it.

```toml
[dependencies]
parallax-pipeline-media = "0.17"   # the library is `parallax_media`
```

| Module | Holds |
|---|---|
| `converters` | `VideoConvert` (pixel formats, with the stream's colorimetry), `ScaleEngine`, `AudioConvert`, `AudioChannelMix`, `AudioResample` |
| `ts`, `packed_audio` | MPEG-TS parsing, and HLS audio segments that are the bare stream (feature `mpeg-ts`) |
| `mp4`, `fmp4`, `fmp4_mux` | MP4/MOV reading, fragmented MP4 reading and writing (feature `mp4`) |
| `ts_mux` | The MPEG-TS multiplexer |
| `reorder` | Decode times for a stream that states none, or whose first ones a demuxer clamped |
| `klv`, `output` | KLV metadata (STANAG 4609 / MISB), written and read; where a parser's output bytes go |

It sits between [`parallax-pipeline-core`](https://crates.io/crates/parallax-pipeline-core)
(the vocabulary: formats, metadata, header parsers) and the engine (memory,
the executor, devices). There is no tokio in it, no file descriptor and no
`Buffer`; it works on slices, and it builds for `wasm32-unknown-unknown`.

**If you are writing a pipeline, depend on
[`parallax-pipeline`](https://crates.io/crates/parallax-pipeline) instead.**
It re-exports this crate under its own paths (`parallax::converters`), wraps
it in elements, and the three are released together at the same version.
