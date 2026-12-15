#!/bin/sh
# tiny_h264_aac_chapters.mp4's picture and sound, remuxed into a fragmented
# file as ffmpeg's `frag_keyframe` writes one (#551): a `moov` with empty
# sample tables and a `mvex`, then a `moof` + `mdat` per keyframe, each
# fragment naming its data by `base-data-offset` (a position in the file).
# `-use_editlist 1` keeps the video's edit list, so the picture is timed as
# in the source.
# The other fragmented case, positions counted from the `moof`
# (`default-base-is-moof`), is fmp4/h264's segments end to end.
set -eu
out=${1:-.}
ffmpeg -hide_banner -loglevel error -y -i "$out/tiny_h264_aac_chapters.mp4" \
  -map 0:v -map 0:a -map_chapters -1 -c copy -movflags frag_keyframe+empty_moov -use_editlist 1 \
  "$out/tiny_h264_aac_fragmented.mp4"
# The same without `empty_moov`: the first fragment's samples are in the
# `moov`'s own tables, and the rest in fragments behind them.
ffmpeg -hide_banner -loglevel error -y -i "$out/tiny_h264_aac_chapters.mp4" \
  -map 0:v -map 0:a -map_chapters -1 -c copy -movflags frag_keyframe -use_editlist 1 \
  "$out/tiny_h264_aac_fragmented_moov.mp4"
# What ffprobe reads of the first, the timing the tests hold the reader to: the
# remux keeps every sample's bytes, but not quite the source's timing (the
# audio's priming edit is not written in fragments).
ffprobe -v error -show_entries packet=stream_index,pts,dts,duration -of csv=p=0 \
  "$out/tiny_h264_aac_fragmented.mp4" > "$out/tiny_h264_aac_fragmented.csv"
