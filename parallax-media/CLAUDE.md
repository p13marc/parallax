# parallax-media

The bytes-to-bytes crate (package `parallax-pipeline-media`, lib `parallax_media`), between the core and the engine (epic #446). The engine re-exports it, so `parallax::converters::…` is the public path and nothing outside this crate names `parallax_media`.

**The rule: no operating system and no runtime — no tokio, no fds, no `Buffer` — but it may allocate.** CI's `web` job and `just check-wasm` compile it for `wasm32-unknown-unknown`, with and without `simd-colorspace` (the `yuv` crate builds there).

- `src/lib.rs` re-imports the core's `error`, `format` and `video` as `crate::…`, so a file moved here from the engine keeps its `use crate::format::…` lines.
- A doc link from here into the engine cannot resolve: write the engine item as plain code.
- An inherent `impl` on a type from here cannot be written in the engine (add it here, or use a free function).
- **Its unit tests run only under `-p parallax-pipeline-media`** — a bare `cargo test` compiles the crate and does not test it. That includes every converter test and `whichever_arm_is_compiled_agrees_with_the_reference`, so a conversion change needs `cargo test -p parallax-pipeline-media` twice: plain and `--features simd-colorspace`.
- `converters::testutil` is behind the `test-util` feature (and `cfg(test)` here): the engine's `videoconvert` tests use `strided_twin`, another crate's tests cannot see a `cfg(test)` item, so the engine's dev-dependency turns the feature on. Nothing else should.
- The engine's `simd-colorspace` feature only forwards to this crate's.

What is here: `converters` (#447). What is coming: the MPEG-TS and fMP4 parsers behind an output-memory trait (#448), KLV (#449).
