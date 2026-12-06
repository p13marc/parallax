# Flatpak packaging

`com.github.p13marc.ParallaxPlayer` — the `parallax-player` workspace member
as a flatpak, on freedesktop Platform/Sdk 25.08 with the rust-stable SDK
extension (fleet-standard manifest shape, mirroring tcgui/zensight).

Built by the `flatpak` job in `.forgejo/workflows/release.yml` on every
release tag: an unsigned export is force-pushed to the `flatpak-export`
branch (vm-edge signs and publishes it to https://flatpak.marcpardo.eu), and
a versioned `parallax-player-<tag>.flatpak` bundle is attached to the
release. `.forgejo/workflows/flatpak.yml` runs the same build on every pull
request that changes this directory (#415), and checks that the player and
its bundled yt-dlp start in the sandbox, so a manifest that does not build
is caught before a tag is cut from it.

**CI builds with software rendering only** — the runner has no GPU. wgpu
falls back to Mesa llvmpipe from the runtime and VA-API probing fails over
to the software decoders; a "no suitable adapter"/black-window symptom in a
GPU-less environment is expected, not a bug. GPU paths are validated on the
workstation hardware lane (`PARALLAX_FORCE_GPU=1`).

Codec system libraries (libvpx, dav1d, libopus, alsa-lib, libva) come from
the 25.08 Platform; their headers and the libclang that bindgen needs come
from the Sdk. Nothing GPU-related is bundled.

Local build (needs flatpak-builder + the 25.08 runtime/Sdk + rust-stable
extension):

    flatpak-builder --user --force-clean --install-deps-from=flathub \
      builddir flatpak/com.github.p13marc.ParallaxPlayer.yml

## YouTube: the bundled yt-dlp

The player resolves YouTube addresses by running `yt-dlp` (#395). The
sandbox cannot see the host's, so the Flatpak ships its own (#415): the
release zipapp, pinned by version and sha256 in the manifest and run by the
Platform's `python3`.

- **Keeping it fresh.** YouTube breaks old yt-dlp releases within weeks, and
  the bundled copy is only as fresh as the last player release. Run
  `just update-yt-dlp` before tagging one (`--check` only reports). It takes
  the sha256 from the release's `SHA2-256SUMS` and checks it against the
  asset before writing it. `renovate.json` has a custom manager that makes
  the same bump, but the fleet's Renovate ignores repo configs until
  myserver#35 is resolved.
- **No JavaScript runtime.** yt-dlp warns that YouTube extraction without
  one is deprecated. The HLS manifest the player plays still comes back
  without it, for videos and broadcasts alike (checked 2026-12-06). If that
  changes, a runtime (yt-dlp defaults to deno) has to be bundled too.
- **A newer yt-dlp between releases.** With `--filesystem=home` the player
  can run one from your home directory. Download the `yt-dlp` zipapp from
  its releases page, make it executable, and point the player at it:

      flatpak override --user --env=PARALLAX_YTDLP=$HOME/bin/yt-dlp com.github.p13marc.ParallaxPlayer

  `flatpak override --user --unset-env=PARALLAX_YTDLP com.github.p13marc.ParallaxPlayer`
  goes back to the bundled one.
- **Its configuration.** Inside the sandbox `XDG_CONFIG_HOME` is
  `~/.var/app/com.github.p13marc.ParallaxPlayer/config`, so yt-dlp reads
  `yt-dlp/config` there, or else `~/.yt-dlp/config`. It never reads
  `~/.config/yt-dlp/config`. Settings such as `--cookies-from-browser` go
  in one of those two.
