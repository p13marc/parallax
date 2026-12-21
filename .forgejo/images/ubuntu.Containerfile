# The image every job of ci.yml but `changes`, `image` and `libcamera` runs
# in: the runner's own act-24.04 image (it carries node, which the actions
# need, and the C toolchain) with the apt packages and the Rust toolchain the
# jobs used to install on every run — a third to a half of each job, most of
# it upgrading packages the base image ships older than the archive.
#
# Built by ci.yml's `image` job when its tag is missing from the registry.
# The tag is a hash of this directory, so a change here is a new image, and
# `scripts/ci_changes.py --self-test` fails until ci.yml names it.
#
# Packages float: an image is what the archive held when its tag was first
# built, and the image job never builds a tag the registry has. To take
# updates, change this directory; the date is there to be changed.
# Refreshed: 2026-12-20
FROM ghcr.io/catthehacker/ubuntu:act-24.04@sha256:7154a5197902e106c298da92907693aa61ca21b632dc4f824098782a64df0741

# The union of what the jobs installed: the engine's system libraries
# (udev, ALSA, VA-API, dav1d, opus, vpx; libclang for bindgen), nasm for
# openh264, the player's window libraries and what its CI step runs (weston,
# Mesa's Vulkan drivers, desktop-file-utils, appstream, dbus). Not npm: the
# base image's node, the one the actions run on, carries its own. python3,
# which the base image carries too, is listed all the same: the jobs run
# `scripts/ci_changes.py --tests` on it, and without it every test run would
# quietly build every test (#775).
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      -o Dpkg::Options::=--force-unsafe-io \
      pkg-config libclang-dev nasm python3 \
      libudev-dev libasound2-dev libva-dev libdav1d-dev libopus-dev libvpx-dev \
      libxkbcommon-dev libwayland-dev libx11-dev libvulkan1 fonts-dejavu-core \
      weston mesa-vulkan-drivers desktop-file-utils appstream dbus \
 && rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/usr/local/rustup \
    PATH=/usr/local/cargo/bin:$PATH \
    RUSTUP_AUTO_INSTALL=0
# Mounted, not copied: a COPY is one more layer, and a layer is a whole
# copy of the filesystem in the vfs storage the image job builds with.
RUN --mount=type=bind,target=/tmp/images \
    sh /tmp/images/rust.sh msrv wasm deny wasm-bindgen
