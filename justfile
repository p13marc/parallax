# Parallax - Justfile
# Run `just --list` to see available recipes

# Default recipe: run tests
default: test

# Build the project
build:
    cargo build

# Build in release mode
build-release:
    cargo build --release

# Run all tests with nextest. tests/plugin_load.rs loads the example
# plugin's library, built first with the same (default) features (#735).
test:
    cargo build -p example-plugin
    PARALLAX_TEST_PLUGIN="${CARGO_TARGET_DIR:-target}/debug/libexample_plugin.so" cargo nextest run

# Run tests with verbose output
test-verbose:
    cargo nextest run --no-capture

# Run a specific test
test-one NAME:
    cargo nextest run {{NAME}}

# Run tests matching a pattern
test-filter PATTERN:
    cargo nextest run -E 'test({{PATTERN}})'

# Run tests with coverage (requires cargo-llvm-cov)
coverage:
    cargo llvm-cov nextest

# Run clippy lints
lint:
    cargo clippy -- -D warnings

# Feature combo the zensight video sensor builds against (mirrors CI)
sensor_features := "zenoh,h264,v4l2,rtp,rtsp,image-jpeg,hotplug,zenoh-unstable,mpeg-ts"

# Check + test + lint the sensor feature combo (mirrors CI's test-sensor/clippy jobs)
check-sensor:
    cargo check --all-targets --features {{sensor_features}}
    cargo nextest run --features {{sensor_features}}
    cargo clippy --all-targets --features {{sensor_features}},image-codecs -- -D warnings

# Which CI jobs this branch's pull request will run, and which file asked
# for which: the `changes` job's answer, worked out here.
ci-plan:
    python3 scripts/ci_changes.py --base origin/master

# Which integration tests each CI test run of a pull request builds: every
# one it can build in `test`'s default-feature run, and in every other only
# what its features can change (`--tests`; `python3 scripts/ci_changes.py
# --tests "f1,f2"` for one combo, with why each test is in). A scheduled or
# manual run, or a change to CI or the build, builds them all everywhere.
ci-test-plan:
    python3 scripts/ci_changes.py --test-plan

# The degraded zenoh build: `zenoh` WITHOUT `zenoh-unstable` (#230). Every
# other recipe enables both, so this is the only one that asks whether the
# no-matching-listener path still compiles and passes — `has_viewers()` failing
# open, the always-empty demand-event stream.
check-zenoh-degraded:
    cargo nextest run --features zenoh
    cargo clippy --all-targets --features zenoh -- -D warnings

# Pure-Rust media/container feature combo (mirrors CI's media checks)
media_features := "mp4-demux,mkv-demux,mpeg-ts,audio-aac,audio-vorbis,audio-mp3,audio-flac,http,eac3,hls"

# Check + test + lint the media/container combo (mirrors CI)
check-media:
    cargo check --all-targets --features {{media_features}}
    cargo nextest run --features {{media_features}}
    cargo clippy --all-targets --features {{media_features}} -- -D warnings

# Media combo plus the system-library codecs (libvpx/libdav1d/libopus dev
# packages + libclang required, and nasm for rav1e). Mirrors CI's `codec-libs`
# job, which reuses `$MEDIA_FEATURES` so the two cannot drift (#255).
media_full_features := media_features + ",vpx,av1-decode,av1-encode,opus,h264"

check-media-full:
    cargo nextest run --features {{media_full_features}}
    cargo clippy --all-targets --features {{media_full_features}} -- -D warnings

# Media-path benchmarks (demux/decode/convert) — needs the codec system libs
bench-media:
    cargo bench --features h264,mkv-demux --bench media_path

# The camera gateway's branch (decode, scale, encode) a stage at a time, at
# 1080p, in frames a second: every row reads against the camera's rate.
bench-gateway:
    cargo bench --features h264 --bench media_path -- gateway/

# Check + test + lint the display combo, GPU backend included (#190).
# Compiles headless (wgpu loads drivers at runtime); the GPU path itself
# needs a real session to exercise.
#
# `display` ALONE is linted too, and not for completeness: everything under
# `present/` behind `display-gpu` is invisible to the combined build, so a
# module that loses its cfg gate compiles here and breaks CI's display-check.
# That has happened.
check-display:
    cargo nextest run --features display,display-gpu
    cargo clippy --all-targets --features display,display-gpu -- -D warnings
    cargo clippy --all-targets --features display -- -D warnings

# The OS-free core (`parallax-core`) and its browser bindings (`parallax-web`).
#
# The wasm32 build is the load-bearing line: `parallax-core` promises to name
# no operating system, and nothing but compiling it for a target without one
# holds it to that — a `tokio` or `rustix` import added to a moved module
# builds fine everywhere else. Needs `rustup target add wasm32-unknown-unknown`
# (once per toolchain); `check-web` also needs node and the wasm-bindgen CLI
# at the version `parallax-web/Cargo.toml` pins (`just install-wasm-bindgen`).
check-wasm:
    cargo clippy -p parallax-pipeline-core --all-targets --features cbor -- -D warnings
    cargo test -p parallax-pipeline-core --features cbor
    cargo check -p parallax-pipeline-core --features cbor --target wasm32-unknown-unknown
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p parallax-pipeline-core --features cbor
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items -p parallax-pipeline-core --features cbor
    cargo clippy -p parallax-pipeline-media --all-targets -- -D warnings
    cargo clippy -p parallax-pipeline-media --all-targets --features simd-colorspace,mpeg-ts,mp4 -- -D warnings
    cargo test -p parallax-pipeline-media
    cargo test -p parallax-pipeline-media --features simd-colorspace,mpeg-ts,mp4
    cargo check -p parallax-pipeline-media --target wasm32-unknown-unknown
    cargo check -p parallax-pipeline-media --features simd-colorspace,mpeg-ts,mp4 --target wasm32-unknown-unknown
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p parallax-pipeline-media
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p parallax-pipeline-media --features simd-colorspace,mpeg-ts,mp4

wasm_bindgen_version := `sed -n 's/^wasm-bindgen = "=\(.*\)"$/\1/p' parallax-web/Cargo.toml`

install-wasm-bindgen:
    cargo install wasm-bindgen-cli --version {{wasm_bindgen_version}} --locked

# Host tests, then the module as JavaScript sees it: built for wasm32, glued
# for Node, and driven by `parallax-web/smoke.mjs` against the same fixtures.
check-web: check-wasm
    cargo clippy -p parallax-web --all-targets -- -D warnings
    cargo test -p parallax-web
    cargo build -p parallax-web --target wasm32-unknown-unknown --release
    wasm-bindgen --target nodejs --out-dir target/parallax-web/node target/wasm32-unknown-unknown/release/parallax_web.wasm
    node parallax-web/smoke.mjs target/parallax-web/node

# Build the viewer: the browser module into `parallax-web/viewer/pkg`, then
# the page's bundle (zenoh-ts included) into `parallax-web/viewer/dist`.
build-web:
    cargo build -p parallax-web --target wasm32-unknown-unknown --release
    wasm-bindgen --target web --out-dir parallax-web/viewer/pkg target/wasm32-unknown-unknown/release/parallax_web.wasm
    cd parallax-web/viewer && npm ci --no-audit --no-fund && npm run build

# The viewer's WebGPU painter drawing real pixels, read back: headless
# Firefox with WebGPU switched on in a throwaway profile, loopback only.
# Exits 77 without firefox or an adapter.
web-gpu-check: build-web
    python3 scripts/web_gpu_check.py

# The viewer decoding a real stream: a private router, a test-pattern
# publisher and headless Firefox, on loopback. Builds the viewer and the
# publisher first (that part fails like any build). Without zenohd, its
# remote-api plugin (ZENOH_HOME) or firefox it exits 77 — and so does this
# recipe: nothing was checked, and that must not read as a pass. Not in CI —
# the runner has neither.
web-e2e: build-web
    cargo build --features cli,zenoh,zenoh-unstable,h264 --bin parallax-launch
    python3 scripts/web_e2e.py

# Serve the viewer on http://localhost:8080 (see parallax-web/README.md for
# the router and publisher it needs on the other end).
serve-web: build-web
    python3 -m http.server 8080 --bind 127.0.0.1 --directory parallax-web/viewer

# The Iced integration crate and the player built on it (#267). Neither is in
# `default-members`, so a bare `cargo` invocation never sees them — same
# reason the `workspace-members` CI job exists.
#
# The `cargo tree -d` line is the load-bearing one: this crate compiles
# against *Iced's* wgpu and parallax's `display-gpu` backend against a
# different major, so "exactly one wgpu" has to be asserted rather than hoped
# for. Duplicates would compile and quietly double the build.
check-iced:
    cargo clippy -p parallax-iced --all-targets -- -D warnings
    cargo clippy -p parallax-player --all-targets -- -D warnings
    cargo nextest run -p parallax-iced
    cargo nextest run -p parallax-player
    ! cargo tree -p parallax-iced -d 2>/dev/null | grep -q '^wgpu'
    ! cargo tree -p parallax-player -d 2>/dev/null | grep -q '^wgpu'
    ! cargo tree -p parallax-player -d 2>/dev/null | grep -q '^ashpd'

# Run the player against a fixture with no display attached, and check it
# actually played. weston's headless backend plus Mesa's software Vulkan is
# enough to drive the real thing end to end — window, shader, pacing.
#
# It needs a *live* compositor: weston stops repainting when it goes idle, and
# a client that never gets a frame callback never draws. That looks exactly
# like a stalled pipeline, so start it fresh.
play-headless FILE="tests/fixtures/tiny_h264_aac.mkv" SECS="5":
    #!/usr/bin/env bash
    set -euo pipefail
    export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
    cargo build -p parallax-player
    weston --backend=headless --width=1280 --height=720 --socket=wayland-check &
    weston_pid=$!
    trap 'kill $weston_pid 2>/dev/null || true' EXIT
    sleep 3
    WAYLAND_DISPLAY=wayland-check ./target/debug/parallax-player --exit-after={{SECS}} {{FILE}} \
        | tee /dev/stderr | grep -qE 'presented=[1-9]' \
        || { echo 'no frames were presented'; exit 1; }

# The same player with no window at all (#277). It drains the frame mailbox
# itself, at the same due times and with the same lateness budget the widget
# uses, so the two report the same frame counts for the same file — which is
# the assertion that keeps the null host honest.
#
# Unlike `play-headless` it needs no compositor, no GPU and no sound card, so
# CI runs it. It exercises none of `parallax-iced`; that is what the weston
# recipe above is for.
play-smoke FILE="tests/fixtures/tiny_h264_aac.mkv" SECS="5":
    cargo build -p parallax-player
    ./target/debug/parallax-player --headless --exit-after={{SECS}} {{FILE}} \
        | tee /dev/stderr | grep -qE 'presented=[1-9]' \
        || { echo 'no frames were presented'; exit 1; }

# Resolve a live Twitch channel and play it (#349, #350): the human check
# for the resolver, since no test may talk to Twitch. It needs the network
# and a channel that is live, so it is not part of any `check`.
#
# This is the player itself, headless: the whole graph — resolver, `HlsSrc`,
# demuxer, decoder — with this process draining the frames, so it needs no
# display and no sound card. `presented=` must be more than zero. A channel
# that will not play says why (offline, no such channel, region, subscribers
# only); `parallax-player --resolve <address>` tests the resolver alone.
# Anything after the seconds goes to the player: `just play-twitch x 30
# --quality 720`.
play-twitch CHANNEL SECS="20" *ARGS:
    cargo build -p parallax-player
    ./target/debug/parallax-player --headless --exit-after={{SECS}} {{ARGS}} "https://twitch.tv/{{CHANNEL}}" \
        | tee /dev/stderr | grep -qE 'presented=[1-9]' \
        || { echo 'no frames were presented'; exit 1; }

# The same for a YouTube video or broadcast, resolved through yt-dlp (#395;
# PARALLAX_YTDLP if it is not on PATH): `just play-youtube youtu.be/<id>`.
play-youtube ADDRESS SECS="20" *ARGS:
    cargo build -p parallax-player
    ./target/debug/parallax-player --headless --exit-after={{SECS}} {{ARGS}} "{{ADDRESS}}" \
        | tee /dev/stderr | grep -qE 'presented=[1-9]' \
        || { echo 'no frames were presented'; exit 1; }

# Pin the Flatpak's bundled yt-dlp to its latest release (#415), or to the
# release named. YouTube breaks old yt-dlp releases within weeks, and the
# Flatpak's copy is only as fresh as the last release, so run this before
# tagging one. `just update-yt-dlp --check` only reports (exit 1 = behind).
update-yt-dlp *ARGS:
    scripts/update_yt_dlp.py {{ARGS}}

# Vulkan Video (#3). Mirrors CI's vulkan-check, and exists because of root
# src/gpu/CLAUDE.md (was gotcha 11b): `elements::codec::hw_encoder`/`hw_decoder` need
# `vulkan-video` AND a codec feature, so this combination is the only one
# that compiles them. They had rotted before; a `gpu::Codec` variant added
# for VA-API broke them again.
check-vulkan:
    cargo nextest run --features image-jpeg,vulkan-video
    cargo check --all-targets --features image-jpeg,vulkan-video

# Colorspace SIMD combo (the `yuv` crate): the second implementation of every
# conversion arm. The scalar arms are the default-feature fallback — what a
# bare `cargo build` ships — so both families need running: a stride, format
# or colorimetry change touches two twins, and #265 is what happens when only
# one of them is checked. The converters live in the media crate (#447) and
# their unit tests run only under `-p`: both arms, here, or this recipe would
# test no conversion code at all.
check-simd:
    cargo test -p parallax-pipeline-media
    cargo test -p parallax-pipeline-media --features simd-colorspace,mpeg-ts,mp4
    cargo nextest run --features simd-colorspace
    cargo clippy --all-targets --features simd-colorspace -- -D warnings

# Feature gates no other recipe or CI job compiled before this existed.
# `aac-encode` had rotted un-compiled against an fdk-aac signature that never
# shipped; mirrors CI's feature-gates job. Needs g++ (fdk-aac builds FDK from
# source), libclang + kernel headers (v4l2r bindgen) and libasound2/alsa-lib.
#
# `zenoh` rides along for `cli`'s sake: `tests/launch_cli.rs` is
# `required-features = ["cli"]` and its async-constructor tests are
# additionally `cfg(feature = "zenoh")`, so without both they never run (#255).
# `mpeg-ts,audio-aac` likewise for `aac-encode`: the encoder → TS → decoder
# round trip in `tests/ts_aac_tests.rs` needs all three (#361).
check-feature-gates:
    cargo nextest run --features aac-encode,websocket,alsa,v4l2-m2m,eac3,audio-flac,audio-mp3,cli,macros,zenoh,image-png,mpeg-ts,audio-aac,http,http-server
    cargo clippy --all-targets --features aac-encode,websocket,alsa,v4l2-m2m,eac3,audio-flac,audio-mp3,cli,macros,zenoh,image-png,mpeg-ts,audio-aac,http,http-server -- -D warnings

# Check + test + lint VA-API hardware decode (#193). Build needs libva-devel
# + libclang (cros-libva runs bindgen); the tests green-skip when no VA driver
# is present, so this is meaningful on any machine.
#
# NOTE what your driver actually decodes: Fedora's libva-intel-media-driver is
# built WITHOUT H.264/HEVC (patent-encumbered) — the same hardware exposes them
# under RPM Fusion's intel-media-driver-freeworld. `vainfo` is the ground truth.
# `mkv-demux` rides along because the decode integration tests need a
# container to read a fixture out of; `vpx` and `h264` because the strongest
# test there is a bit-exact comparison against the software decoder, and video
# decoding is normative enough that "close enough" is not a thing.
check-vaapi:
    cargo nextest run --features vaapi,mkv-demux,mp4-demux,vpx,h264
    cargo clippy --all-targets --features vaapi,mkv-demux,mp4-demux,vpx,h264 -- -D warnings

# Check + test + lint the V4L2 M2M hardware encoder (mirrors the `v4l2-m2m` arm of CI's `feature-gates` job).
# Needs libclang + kernel headers (on immutable Fedora: run inside a toolbox).
# Live queue test: modprobe vicodec, then PARALLAX_VICODEC_TEST_DEVICE=auto just check-m2m
check-m2m:
    cargo clippy --all-targets --features v4l2-m2m -- -D warnings
    cargo nextest run --features v4l2-m2m -E 'test(v4l2_m2m)'

# Lint + test PipeWire and the screen capture (mirrors the PipeWire steps of
# CI's `libcamera` job). Two clippy combinations, because with
# `screen-capture` on, an item only the screen capture reads looks used: a
# dead one shows only in the build with `pipewire` alone (#765). Needs the
# PipeWire development files (on immutable Fedora: run inside a toolbox).
# The tests that play to a sink are `#[ignore]`d; run them against a null
# sink as `tests/pipewire_clock_tests.rs` says, never a speaker.
check-pipewire:
    cargo clippy --all-targets --features pipewire,screen-capture -- -D warnings
    cargo clippy --all-targets --features pipewire -- -D warnings
    cargo nextest run --features pipewire,screen-capture -E 'test(/pipewire|screen_capture/)'

# Run clippy with all features
lint-all:
    cargo clippy --all-features -- -D warnings

# Format code
fmt:
    cargo fmt

# Check formatting without modifying
fmt-check:
    cargo fmt --check

# Run all checks (format, lint, test)
# The clippy invocations CI runs on a machine with no extra system libraries.
# Not the whole matrix: the system-library combos live in `check-vaapi`,
# `check-media-full`, `check-feature-gates` and `check-display`, and CI also
# clippies the workspace members (`cargo clippy -p …`).
#
# No `rustup run` needed any more: `rust-toolchain.toml` pins the toolchain and
# rustup applies it to every cargo call in this repo, so this *is* CI's clippy.
# Before the pin it was not — the default toolchain here was the MSRV while CI
# linted with `stable`, and when stable moved to 1.98 seven jobs went red on
# lints no one could reproduce locally.
lint-ci:
    cargo clippy --all-targets -- -D warnings
    cargo clippy --all-targets --features {{sensor_features}},image-codecs -- -D warnings
    cargo clippy --all-targets --features {{media_features}} -- -D warnings
    cargo clippy --all-targets --features display -- -D warnings
    cargo clippy --all-targets --features simd-colorspace -- -D warnings

# Build on the MSRV, which the pin deliberately is not. `RUSTUP_TOOLCHAIN`
# outranks `rust-toolchain.toml`; this mirrors CI's `msrv` job.
check-msrv:
    RUSTUP_TOOLCHAIN=1.97 cargo check --all-targets
    RUSTUP_TOOLCHAIN=1.97 cargo check --all-targets --features {{sensor_features}}

# Rustdoc with warnings denied — mirrors CI's `docs` job, which is the only
# thing that was checking this and therefore the only thing that caught it.
#
# Three combos, not one: an intra-doc link into a feature-gated module resolves
# in a build that has the feature and breaks in one that does not, so a single
# combo cannot tell you the doc set is sound. CI runs the sensor one; the other
# two are what a reader actually types (`cargo doc` with no features) and what
# the media path uses.
#
# Plus one `--document-private-items` build of the sensor combo (#789), which
# CI's `docs` job runs too: a link in a private item's or a private module's
# docs is invisible to the public builds, so a renamed method or a moved type
# left it broken with every check green. It is not a replacement for the public
# sensor build — that one alone reports a public doc linking to a private item.
# It runs before the last public build, so `target/doc` ends up public.
check-docs:
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --features {{sensor_features}},image-codecs,http-server
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items --features {{sensor_features}},image-codecs,http-server
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --features {{media_features}}

check: fmt-check lint test check-docs

# Run benchmarks
bench:
    cargo bench

# Run a specific benchmark
bench-one NAME:
    cargo bench --bench {{NAME}}

# Clean build artifacts
clean:
    cargo clean

# Generate documentation
doc:
    cargo doc --no-deps

# Open documentation in browser
doc-open:
    cargo doc --no-deps --open

# Watch for changes and run tests
watch:
    cargo watch -x 'nextest run'

# Watch for changes and run clippy
watch-lint:
    cargo watch -x 'clippy -- -D warnings'

# Install development dependencies
dev-deps:
    cargo install cargo-nextest cargo-watch cargo-llvm-cov

# Show project statistics
stats:
    @echo "Lines of code:"
    @tokei src/
    @echo ""
    @echo "Dependencies:"
    @cargo tree --depth 1

# Run memory pool benchmark
bench-pool:
    cargo bench --bench memory_pool

# Run throughput benchmark
bench-throughput:
    cargo bench --bench throughput

# Serve a local H.264 RTSP test stream (for the RTSP examples; needs
# python3-gobject + gstreamer1-rtsp-server)
rtsp-server:
    ./scripts/rtsp_test_server.py

# Decode-perf matrix (#192): build the player, run interleaved A/B/A
# measurement passes over FILE. Extra configs via the script directly.
decode-matrix FILE="~/Videos/boss_pokemon.webm":
    cargo build -p parallax-player --release
    ./scripts/decode_matrix.py --file {{FILE}} \
        --config "baseline:" \
        --config "t4:--dav1d-threads 4" \
        --config "ahead16:--decode-ahead 16" \
        --config "t4-ahead16:--dav1d-threads 4 --decode-ahead 16"
