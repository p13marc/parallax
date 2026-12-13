#!/bin/sh
# The Rust half of both CI images: the pinned toolchain, and the tools the
# jobs used to download on every run. Each version is written here once:
# `tests/toolchain_pin.rs` holds RUST to `rust-toolchain.toml` and MSRV to
# `Cargo.toml`'s `rust-version`, and the `web` job's own step holds
# WASM_BINDGEN to the version parallax-web pins.
#
# Arguments name the extras an image wants beyond the toolchain and nextest:
# `msrv` (the oldest toolchain, for the `msrv` job), `wasm` (the wasm32
# standard library), `deny`, `wasm-bindgen`.
set -eu

RUST=1.100
MSRV=1.97
RUSTUP=1.29.3
RUSTUP_SHA=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55
NEXTEST=0.9.152
NEXTEST_SHA=521c5f790ed07ee69d0a88403d9d86a8c8ab27977f12fc73f22aa4e7e14a0f71
DENY=0.22.3
DENY_SHA=f035cdae94653ba549241b4ef9e442b35649e9f7f5c1ee462381571763a9ff8c
WASM_BINDGEN=0.2.130
WASM_BINDGEN_SHA=9687f3bb551b9f66f37ed32a40d7913a00f7962db653054e56857bc306c3227f

# Every download is checked against the checksum written above: the image
# is built where the registry token is, and what it holds runs in every job.
fetch() {
    curl --proto '=https' --tlsv1.2 -sSfL --retry 3 -o "$2" "$1"
    echo "$3  $2" | sha256sum -c -
}

work="$(mktemp -d)"
cd "$work"

# The proxies go to /usr/local/cargo/bin, which is on PATH; CARGO_HOME is
# left to default at run time, so a job's registry cache is ~/.cargo as it
# always was and rust-cache never packs the toolchain into its archive.
export CARGO_HOME=/usr/local/cargo
fetch "https://static.rust-lang.org/rustup/archive/$RUSTUP/x86_64-unknown-linux-gnu/rustup-init" rustup-init "$RUSTUP_SHA"
chmod +x rustup-init
targets=""
for extra in "$@"; do [ "$extra" = wasm ] && targets="--target wasm32-unknown-unknown"; done
# shellcheck disable=SC2086 # $targets is empty or one flag and its value
./rustup-init -y --no-modify-path --profile minimal --default-toolchain "$RUST" \
    --component clippy,rustfmt $targets
for extra in "$@"; do
    [ "$extra" = msrv ] && rustup toolchain install "$MSRV" --profile minimal
done

fetch "https://github.com/nextest-rs/nextest/releases/download/cargo-nextest-$NEXTEST/cargo-nextest-$NEXTEST-x86_64-unknown-linux-musl.tar.gz" nextest.tar.gz "$NEXTEST_SHA"
tar -xzf nextest.tar.gz -C /usr/local/bin cargo-nextest
for extra in "$@"; do
    case "$extra" in
        deny)
            fetch "https://github.com/EmbarkStudios/cargo-deny/releases/download/$DENY/cargo-deny-$DENY-x86_64-unknown-linux-musl.tar.gz" deny.tar.gz "$DENY_SHA"
            tar -xzf deny.tar.gz --strip-components=1 -C /usr/local/bin "cargo-deny-$DENY-x86_64-unknown-linux-musl/cargo-deny"
            ;;
        wasm-bindgen)
            fetch "https://github.com/wasm-bindgen/wasm-bindgen/releases/download/$WASM_BINDGEN/wasm-bindgen-$WASM_BINDGEN-x86_64-unknown-linux-musl.tar.gz" wasm-bindgen.tar.gz "$WASM_BINDGEN_SHA"
            tar -xzf wasm-bindgen.tar.gz --strip-components=1 -C /usr/local/bin "wasm-bindgen-$WASM_BINDGEN-x86_64-unknown-linux-musl/wasm-bindgen"
            ;;
        msrv | wasm) ;;
        *) echo "rust.sh: no extra called $extra" >&2; exit 1 ;;
    esac
done

cd /
rm -rf "$work" "$CARGO_HOME/registry" "$RUSTUP_HOME/downloads" "$RUSTUP_HOME/tmp"
rustup --version
rustup toolchain list
cargo nextest --version
