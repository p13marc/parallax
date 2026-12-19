#!/bin/sh
# One second of x264 at 24 fps, 64x64, with two B-frames between references
# and a B-pyramid — x264's defaults, so its SPS states
# max_num_reorder_frames=2 — in Matroska, which stores presentation times
# only. The stream is stored in decode order and its times are out of
# order: 0, 125, 42, 83, 250, … ms. What an MKV-to-MP4 remux has to derive
# decode times for (#650).
set -eu
out=${1:-.}
ffmpeg -hide_banner -loglevel error -y -f lavfi -i testsrc=s=64x64:r=24 -frames:v 24 \
  -pix_fmt yuv420p -c:v libx264 -bf 2 -x264-params b-pyramid=normal \
  -bitexact -fflags +bitexact -map_metadata -1 "$out/tiny_h264_bframes.mkv"
