#!/bin/sh
# Ten frames of one flat colour, 64x64, 10-bit 4:2:0, VP9 Profile 2, encoded
# LOSSLESS — the AV1 fixture's samples (make_av1_10bit.sh), so a decoder
# hands back exactly Y=325 U=361 V=961 and a test can check what the 8-bit
# downshift makes of them (#324).
#
# Needs an ffmpeg whose libvpx is built with --enable-vp9-highbitdepth
# (Ubuntu's is; Fedora's is not — `ffmpeg -h encoder=libvpx-vp9` lists
# yuv420p10le when it is).
set -eu
out=${1:-.}
python3 -I -c '
import struct, sys
y = struct.pack("<H", 325) * (64 * 64)
u = struct.pack("<H", 361) * (32 * 32)
v = struct.pack("<H", 961) * (32 * 32)
sys.stdout.buffer.write((y + u + v) * 10)
' > "$out/frames.yuv"
ffmpeg -hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p10le -s 64x64 -r 10 \
  -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -i "$out/frames.yuv" -c:v libvpx-vp9 -profile:v 2 -lossless 1 -g 5 \
  "$out/tiny_vp9_10bit.webm"
rm "$out/frames.yuv"
# The same stream in MP4, where a `vpcC` box states the depth; a remux needs
# no high bit depth of this ffmpeg.
ffmpeg -hide_banner -loglevel error -y -i "$out/tiny_vp9_10bit.webm" -c copy \
  -movflags +faststart "$out/tiny_vp9_10bit.mp4"

# Three frames of a pattern instead of a flat colour, for a reader that must
# be shown to put every sample in its place (the VA-API P010 readback, #201,
# which de-tiles): lossless, so the decoded samples are exactly the formula's
# and a test computes them instead of needing a second decoder. 196x118 is
# deliberately off every grid — the coded size is 200x120, a row of P010 is
# 392 bytes across four 128-byte tiles, and the chroma planes are 98x59.
python3 -I -c '
import struct, sys
W, H = 196, 118
def plane(w, h, f):
    return b"".join(struct.pack("<H", f(x, y)) for y in range(h) for x in range(w))
for n in range(3):
    sys.stdout.buffer.write(plane(W, H, lambda x, y: (x * 5 + y * 3 + n * 64) % 1024))
    sys.stdout.buffer.write(plane(W // 2, H // 2, lambda x, y: (x * 11 + y * 2 + n * 32 + 100) % 1024))
    sys.stdout.buffer.write(plane(W // 2, H // 2, lambda x, y: (x * 3 + y * 13 + n * 16 + 900) % 1024))
' > "$out/pattern.yuv"
ffmpeg -hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p10le -s 196x118 -r 10 \
  -i "$out/pattern.yuv" -c:v libvpx-vp9 -profile:v 2 -lossless 1 -g 3 \
  "$out/tiny_vp9_10bit_pattern.webm"
rm "$out/pattern.yuv"
