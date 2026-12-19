#!/bin/sh
# Twenty 64x64 frames of H.264 High with B-frames, for a decoder that
# reorders (#664): three B-frames in a pyramid and an IDR every fifth frame.
# A decoder holds frames back for reorder and gives up those still waiting
# at each IDR, together; VA-API's (cros-codecs) holds back the whole group
# of pictures, so five frames leave with each IDR and none in between. The
# SEI x264 writes (its version and settings) is cut, and the muxer writes no
# date, so a rerun with the same x264 writes the same file.
set -eu
out=${1:-.}
ffmpeg -hide_banner -loglevel error -y -f lavfi -i testsrc=size=64x64:rate=10 \
  -frames:v 20 -pix_fmt yuv420p -c:v libx264 -profile:v high -bf 3 \
  -x264-params keyint=5:min-keyint=5:scenecut=0:b-adapt=0:b-pyramid=normal \
  -bsf:v filter_units=remove_types=6 -fflags +bitexact -flags:v +bitexact \
  "$out/tiny_h264_gop5_bframes.mkv"
