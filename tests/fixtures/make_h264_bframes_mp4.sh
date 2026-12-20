#!/bin/sh
# One second of x264 at 24 fps, 64x64, with two B-frames between references
# and a B-pyramid — the stream of make_h264_bframes.sh — in MP4, as ffmpeg
# writes it: the track's timescale is 12288, a frame 512 ticks, and the
# first three samples decode at -1024, -512 and 0, the first frame two
# frames after it is decoded. An edit list (media_time 1024) starts the
# track at that frame. Mp4Demux clamps the two decode times before zero at
# zero, so the first three samples it gives share a DTS: what a remux into
# Mp4Mux has to rebuild (#716). The SEI x264 writes (its version and
# settings) is cut, and the muxer writes no date, so a rerun with the same
# x264 writes the same file.
set -eu
out=${1:-.}
ffmpeg -hide_banner -loglevel error -y -f lavfi -i testsrc=s=64x64:r=24 -frames:v 24 \
  -pix_fmt yuv420p -c:v libx264 -bf 2 -x264-params b-pyramid=normal \
  -bsf:v filter_units=remove_types=6 -fflags +bitexact -flags:v +bitexact \
  -map_metadata -1 "$out/tiny_h264_bframes.mp4"
