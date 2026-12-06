#!/usr/bin/env python3
"""Pin the Flatpak's bundled yt-dlp to a release (#415).

The Flatpak carries its own yt-dlp, because the sandbox cannot see the
host's, and YouTube breaks old yt-dlp releases within weeks. So the pin in
the manifest is bumped before every release:

    scripts/update_yt_dlp.py            # to the latest release
    scripts/update_yt_dlp.py 2026.12.06 # to that release
    scripts/update_yt_dlp.py --check    # exit 1 if a newer one exists

The new sha256 is the `yt-dlp` line of the release's own `SHA2-256SUMS`, and
it is only written once the asset itself has been downloaded and hashed to
the same value (and to the digest GitHub reports, when it reports one).
flatpak-builder checks it again when it fetches the file.

Stdlib only. renovate.json carries a custom manager that makes the same
change, for when the fleet's Renovate reads repo configs (myserver#35).
"""

import argparse
import hashlib
import json
import pathlib
import re
import sys
import urllib.error
import urllib.request

REPO = "yt-dlp/yt-dlp"
ASSET = "yt-dlp"
MANIFEST = (
    pathlib.Path(__file__).resolve().parent.parent
    / "flatpak"
    / "com.github.p13marc.ParallaxPlayer.yml"
)
# The url line and the sha256 line under it, as the manifest writes them.
PIN = re.compile(
    r"(url: https://github\.com/yt-dlp/yt-dlp/releases/download/)"
    r"(?P<version>[^/\s]+)"
    r"(/yt-dlp\n\s+sha256: )"
    r"(?P<sha256>[0-9a-f]{64})"
)
HEADERS = {"User-Agent": "parallax-update-yt-dlp"}


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        # A mistyped tag is a 404; GitHub's rate limit a 403.
        sys.exit(f"{url}: HTTP {e.code} {e.reason}")
    except urllib.error.URLError as e:
        sys.exit(f"{url}: {e.reason}")


def version_key(tag: str) -> tuple:
    """yt-dlp tags are dates (`2026.12.06`, sometimes a fourth part)."""
    try:
        return tuple(int(part) for part in tag.split("."))
    except ValueError:
        sys.exit(f"{tag!r} does not read as a yt-dlp release tag")


def release(tag: str | None) -> dict:
    path = f"tags/{tag}" if tag else "latest"
    return json.loads(fetch(f"https://api.github.com/repos/{REPO}/releases/{path}"))


def asset_url(rel: dict, name: str) -> str:
    for asset in rel["assets"]:
        if asset["name"] == name:
            return asset["browser_download_url"]
    sys.exit(f"release {rel['tag_name']} has no asset named {name!r}")


def pinned_sha256(rel: dict) -> str:
    """The `yt-dlp` line of SHA2-256SUMS, checked against the asset."""
    sums = fetch(asset_url(rel, "SHA2-256SUMS")).decode()
    listed = [
        line.split()[0]
        for line in sums.splitlines()
        if len(line.split()) == 2 and line.split()[1] == ASSET
    ]
    if len(listed) != 1:
        sys.exit(f"SHA2-256SUMS of {rel['tag_name']} lists {ASSET!r} {len(listed)} times")
    digest = listed[0]
    actual = hashlib.sha256(fetch(asset_url(rel, ASSET))).hexdigest()
    if actual != digest:
        sys.exit(f"{ASSET} of {rel['tag_name']} hashes to {actual}, SHA2-256SUMS says {digest}")
    github = next(
        (a.get("digest") for a in rel["assets"] if a["name"] == ASSET), None
    )
    if github and github != f"sha256:{digest}":
        sys.exit(f"GitHub reports {github} for {ASSET}, SHA2-256SUMS says {digest}")
    return digest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("version", nargs="?", help="a release tag (default: the latest)")
    parser.add_argument(
        "--check", action="store_true", help="only report; exit 1 if the pin is behind"
    )
    parser.add_argument("--manifest", type=pathlib.Path, default=MANIFEST)
    args = parser.parse_args()

    text = args.manifest.read_text()
    pins = list(PIN.finditer(text))
    if len(pins) != 1:
        sys.exit(f"{args.manifest}: expected one yt-dlp url/sha256 pair, found {len(pins)}")
    pin = pins[0]
    current = pin["version"]

    rel = release(args.version)
    wanted = rel["tag_name"]
    if args.check:
        if version_key(wanted) <= version_key(current):
            named = "the latest release" if args.version is None else f"not older than {wanted}"
            print(f"yt-dlp {current} is {named}")
            return 0
        print(f"yt-dlp {current} is pinned; {wanted} is out (scripts/update_yt_dlp.py)")
        return 1

    digest = pinned_sha256(rel)
    if wanted == current and digest == pin["sha256"]:
        print(f"yt-dlp {current} already pinned")
        return 0
    updated = (
        text[: pin.start()]
        + f"{pin.group(1)}{wanted}{pin.group(3)}{digest}"
        + text[pin.end() :]
    )
    args.manifest.write_text(updated)
    print(f"yt-dlp {current} -> {wanted} ({digest})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
