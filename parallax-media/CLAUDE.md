# parallax-media

The bytes-to-bytes crate (package `parallax-pipeline-media`, lib `parallax_media`), between the core and the engine (epic #446). The engine re-exports it, so `parallax::converters::…` is the public path and nothing outside this crate names `parallax_media`.

**The rule: no operating system and no runtime — no tokio, no fds, no `Buffer` — but it may allocate.** CI's `web` job and `just check-wasm` compile it for `wasm32-unknown-unknown`, with and without `simd-colorspace` (the `yuv` crate builds there).

- `src/lib.rs` re-imports the core's `clock`, `codec`, `error`, `format`, `metadata` and `video` as `crate::…`, so a file moved here from the engine keeps its `use crate::format::…` lines.
- A doc link from here into the engine cannot resolve: write the engine item as plain code.
- An inherent `impl` on a type from here cannot be written in the engine (add it here, or use a free function).
- **Its unit tests run only under `-p parallax-pipeline-media`** — a bare `cargo test` compiles the crate and does not test it. That includes every converter test and `whichever_arm_is_compiled_agrees_with_the_reference`, so a conversion change needs `cargo test -p parallax-pipeline-media` twice: plain and `--features simd-colorspace`.
- `converters::testutil` is behind the `test-util` feature (and `cfg(test)` here): the engine's `videoconvert` tests use `strided_twin`, another crate's tests cannot see a `cfg(test)` item, so the engine's dev-dependency turns the feature on. Nothing else should.
- The engine's `simd-colorspace` feature only forwards to this crate's.

**A parser here does not know where its output goes** (#448). `output::UnitStore` is the engine's allocation rule as a trait: `acquire(len)` for one run per call however many access units the call completes, `Ok(None)` for "none free" (the parser keeps what it staged and offers it again — nothing is dropped) and `Err` for "never", `seal`, then `unit(run, start, len, metadata)` per access unit. The engine's impl is `memory::ArenaStore<P>` (an `OutputArena` slot, units are `Buffer`s slicing it; `P: ArenaProfile` is the standalone slot count and the name in errors); `output::VecStore` is the heap one, for wasm and for tests here. So `ts::TsDemux<S>`, `packed_audio::PackedAudio<S>`, `mp4::Mp4Demux<R, S>` and `fmp4::FMp4Parser<S>` are generic, `TsFrame<U>`/`Mp4Sample<U>` carry whatever the store calls a unit, and the engine's `TsDemux`/`TsFrame`/`PackedAudio`/`Mp4Demux`/`Mp4Sample` are **type aliases** — which is why an engine-side method on them is impossible and the arena is reached through `store_mut()`.

- Feature `mpeg-ts` (the `mpeg2ts-reader` crate) gates `ts` and `packed_audio`; feature `mp4` (the `mp4` crate) gates `mp4` and `fmp4`. The engine's `mpeg-ts` and `mp4-demux` forward to them.
- **`fmp4::FMp4Parser` is the parser, the engine's `FMp4Demux` is the element around it**: `push` stages, `take(|track, unit|)` hands over and returns a `Batch` (new timeline? first PTS) — the engine turns that into the re-anchoring segment, which is an event and so not this crate's. `Mp4DemuxSource` likewise stays in the engine; `Mp4Demux` (the reader) is here whole, with all of its tests.
- `SeekSnap` and `TrackLabel` moved to the **core** (`parallax_core::seek`, `::track`) for the reader to name; the engine re-exports both where they were. `TrackLabel::to_tags` could not follow (it returns the engine's `TagList`): it is the free function `elements::track_tags`.
- The parser's tests that need a muxer (`TsMux` is still in the engine) stayed in `src/elements/demux/mpegts.rs` and run through the alias; the ones that need only bytes are here.

- **`klv` (#449) is unfeatured and reads no clock**: `KlvEncoder`/`StanagMetadataBuilder` write, `KlvPacket::parse` + `Uas0601::read` read. The checksum covers the packet from the key's first byte through the checksum item's length byte (it used to cover the local set only — wrong, and every conforming receiver said so); pitch is ±20° and roll ±50° (they were ±90°), and out of range is the indicator value, never a clamp. `tests/fixtures/klv/st0601.klv` is what the encoder writes — `parallax-web`'s test fails if they part, and regenerates it under `PARALLAX_WRITE_FIXTURES=1`. No packet from another implementation has been checked against it.

What is here: `converters` (#447), `output`, `ts`, `packed_audio`, `mp4`, `fmp4` (#448), `klv` (#449). The muxers (`TsMux`, `FMp4Mux`) are still in the engine.
