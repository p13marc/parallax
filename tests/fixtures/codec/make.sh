#!/bin/sh
# Regenerate the raw-bitstream fixtures in this directory from the container
# fixtures one level up: the first keyframe and the first delta frame of each
# stream, as the bytes a decoder is handed (HEVC in Annex-B, VP9 as a bare
# frame, AV1 as a temporal unit of OBUs). `ffmpeg` copies; nothing is
# re-encoded, so the bytes are the container fixtures' own.
#
#   sh tests/fixtures/codec/make.sh        (needs ffmpeg and python3)
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
src="$here/.."
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

ffmpeg -v error -y -i "$src/tiny_hevc.mkv" -c:v copy -an -bsf:v hevc_mp4toannexb -frames:v 2 -f hevc "$tmp/hevc.h265"
ffmpeg -v error -y -i "$src/tiny_vp9_opus.webm" -c:v copy -an -frames:v 2 -f ivf "$tmp/vp9.ivf"
ffmpeg -v error -y -i "$src/tiny_av1_opus.mp4" -c:v copy -an -frames:v 2 -f ivf "$tmp/av1_8.ivf"
ffmpeg -v error -y -i "$src/tiny_av1_10bit.mkv" -c:v copy -an -frames:v 2 -f ivf "$tmp/av1_10.ivf"

python3 - "$tmp" "$here" <<'PY'
import struct, sys
tmp, out = sys.argv[1], sys.argv[2]

def ivf_frames(path):
    data = open(path, "rb").read()
    at = struct.unpack("<H", data[6:8])[0]
    while at < len(data):
        size = struct.unpack("<I", data[at:at + 4])[0]
        yield data[at + 12:at + 12 + size]
        at += 12 + size

for name in ("vp9", "av1_8", "av1_10"):
    key, delta = list(ivf_frames(f"{tmp}/{name}.ivf"))[:2]
    open(f"{out}/{name}_key.bin", "wb").write(key)
    open(f"{out}/{name}_delta.bin", "wb").write(delta)

# HEVC: split the two access units at the second VCL NAL (types 0..=31).
data = open(f"{tmp}/hevc.h265", "rb").read()
starts = []
i = 0
while True:
    i = data.find(b"\x00\x00\x01", i)
    if i < 0:
        break
    starts.append(i - 1 if i > 0 and data[i - 1] == 0 else i)
    i += 3
# Cut at the second VCL NAL: right while each picture is one slice, which
# these tiny frames are. A multi-slice encode needs first_slice_segment_in_pic_flag.
vcl = [s for s in starts if (data[data.index(b"\x00\x00\x01", s) + 3] >> 1) & 0x3F < 32]
open(f"{out}/hevc_key.h265", "wb").write(data[:vcl[1]])
open(f"{out}/hevc_delta.h265", "wb").write(data[vcl[1]:])
PY
# A VP9 superframe, the one fixture here that is encoded: no container
# fixture has one. libvpx writes a hidden alt-ref and the next frame shown
# as one chunk when it places alt-refs, which its two-pass mode does.
for pass in 1 2; do
    ffmpeg -v error -y -f lavfi -i testsrc2=size=64x64:rate=10 -frames:v 30 \
        -pix_fmt yuv420p -c:v libvpx-vp9 -b:v 100k -auto-alt-ref 1 -lag-in-frames 25 \
        -pass "$pass" -passlogfile "$tmp/vp9pass" -f ivf "$tmp/vp9_alt.ivf"
done
python3 - "$tmp/vp9_alt.ivf" "$here/vp9_superframe.bin" <<'PY'
import struct, sys
data = open(sys.argv[1], "rb").read()
at = struct.unpack("<H", data[6:8])[0]
while at < len(data):
    size = struct.unpack("<I", data[at:at + 4])[0]
    frame = data[at + 12:at + 12 + size]
    at += 12 + size
    marker = frame[-1]
    if marker & 0xE0 == 0xC0:
        index = 2 + ((marker >> 3 & 3) + 1) * ((marker & 7) + 1)
        if len(frame) >= index and frame[-index] == marker:
            open(sys.argv[2], "wb").write(frame)
            break
else:
    sys.exit("libvpx wrote no superframe")
PY

ls -l "$here"
