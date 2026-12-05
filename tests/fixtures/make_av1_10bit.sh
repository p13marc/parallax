#!/bin/sh
# Ten frames of one flat colour, 64x64, 10-bit 4:2:0, encoded LOSSLESS — so a
# decoder hands back exactly these samples and a test can check the bytes
# the 8-bit downshift makes of them (#324). Y=325 U=361 V=961: none is a
# multiple of four, so a conversion that drops the low bits before rounding
# shows, and none fits in a byte, so a byte-order slip shows.
set -eu
out=${1:-.}
python3 -I -c '
import struct, sys
y = struct.pack("<H", 325) * (64 * 64)
u = struct.pack("<H", 361) * (32 * 32)
v = struct.pack("<H", 961) * (32 * 32)
sys.stdout.buffer.write((y + u + v) * 10)
' > "$out/frames.yuv"
for ext in mkv mp4; do
  # The colour is said about the *input*, so nothing converts it on the way.
  ffmpeg -hide_banner -loglevel error -y -f rawvideo -pix_fmt yuv420p10le -s 64x64 -r 10 \
    -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
    -i "$out/frames.yuv" -c:v libaom-av1 -aom-params lossless=1 -cpu-used 8 -g 5 \
    "$out/tiny_av1_10bit.$ext"
done
rm "$out/frames.yuv"
