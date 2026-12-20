# The `libcamera` job's image: Fedora, because Ubuntu 24.04's libcamera and
# PipeWire are older than the crates bind, with node for the actions and
# the Rust toolchain installed once rather than on every run.
#
# Built by ci.yml's `image` job beside the Ubuntu one, under the same tag
# (a hash of this directory).
#
# Packages float: an image is what the archive held when its tag was first
# built, and the image job never builds a tag the registry has. To take
# updates, change this directory; the date is there to be changed.
# Refreshed: 2026-12-20
FROM docker.io/library/fedora:44@sha256:15da97ed9aa94dd3d92c3925eb89520f6c80e07ea7ee24cba848d1f8b6912b3e

# python3 for `scripts/ci_changes.py --tests` (3.11 or newer, for tomllib),
# listed rather than left to come with clang-devel: without it every test
# run would quietly build every test (#775). pipewire, wireplumber and
# pipewire-utils for the tests that play to a sink: the job starts a
# private daemon and null sinks, and WirePlumber links the stream to the
# one it names (#766).
RUN dnf install -y --setopt=install_weak_deps=False \
      nodejs git gcc gcc-c++ clang-devel libcamera-devel systemd-devel pipewire-devel \
      pkgconf-pkg-config tar xz zstd python3 \
      pipewire pipewire-utils wireplumber \
 && dnf clean all

ENV RUSTUP_HOME=/usr/local/rustup \
    PATH=/usr/local/cargo/bin:$PATH \
    RUSTUP_AUTO_INSTALL=0
# Mounted, not copied: a COPY is one more layer, and a layer is a whole
# copy of the filesystem in the vfs storage the image job builds with.
RUN --mount=type=bind,target=/tmp/images \
    sh /tmp/images/rust.sh
