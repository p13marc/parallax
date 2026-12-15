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
