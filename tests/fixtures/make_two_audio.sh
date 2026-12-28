#!/bin/sh
# One film with two soundtracks of different codecs and a text subtitle, for
# choosing between tracks (#937): the picture and the AAC (44.1 kHz, mono) of
# tiny_h264_aac.mkv, the AC-3 (48 kHz, stereo) of tiny_h264_ac3.mkv, and two
# SubRip cues. The *second* soundtrack carries the default flag, so "the
# first" and "the default" are different answers. Streams are copied and the
# muxer writes no date, so a rerun with the same ffmpeg writes the same file.
#
# Run in tests/fixtures.
set -eu
out=${1:-.}
cat > "$out/two_audio.srt" <<'SRT'
1
00:00:00,200 --> 00:00:00,900
First line

2
00:00:01,100 --> 00:00:01,800
Second line
SRT
ffmpeg -hide_banner -loglevel error -y \
  -i tiny_h264_aac.mkv -i tiny_h264_ac3.mkv -i "$out/two_audio.srt" \
  -map 0:v -map 0:a -map 1:a -map 2:s -c copy \
  -disposition:v:0 default -disposition:a:0 0 -disposition:a:1 default -disposition:s:0 0 \
  -default_mode passthrough -fflags +bitexact \
  "$out/tiny_h264_aac_ac3_srt.mkv"
rm "$out/two_audio.srt"
