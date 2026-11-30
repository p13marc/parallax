set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null
apt-get install -y -qq --no-install-recommends ffmpeg >/dev/null
cd /out
ffmpeg -version | head -1
# H.264 (with B-frames, so composition offsets are non-zero) + AAC
mkdir -p h264 av1
ffmpeg -loglevel error -y -f lavfi -i testsrc2=size=64x64:rate=25 -f lavfi -i sine=frequency=440:sample_rate=48000 -t 2 \
  -c:v libx264 -profile:v main -preset veryslow -bf 2 -g 25 -keyint_min 25 -sc_threshold 0 -pix_fmt yuv420p -b:v 40k \
  -c:a aac -b:a 24k -ac 1 \
  -f hls -hls_time 1 -hls_segment_type fmp4 -hls_fmp4_init_filename init.mp4 -hls_playlist_type vod -hls_segment_filename 'h264/seg%d.m4s' h264/playlist.m3u8
# AV1 + Opus
ffmpeg -loglevel error -y -f lavfi -i testsrc2=size=64x64:rate=25 -f lavfi -i sine=frequency=440:sample_rate=48000 -t 2 \
  -c:v libaom-av1 -cpu-used 8 -g 25 -keyint_min 25 -pix_fmt yuv420p -b:v 40k \
  -c:a libopus -b:a 24k -ac 1 \
  -f hls -hls_time 1 -hls_segment_type fmp4 -hls_fmp4_init_filename init.mp4 -hls_playlist_type vod -hls_segment_filename 'av1/seg%d.m4s' av1/playlist.m3u8
ls -la h264 av1
# ground truth for the tests: per-packet pts/dts/flags/size
for d in h264 av1; do
  cat $d/init.mp4 $d/seg0.m4s $d/seg1.m4s > /tmp/$d.mp4
  ffprobe -loglevel error -show_entries packet=stream_index,pts,dts,duration,size,flags -of csv=p=0 /tmp/$d.mp4 > $d/packets.csv
  ffprobe -loglevel error -show_entries stream=index,codec_name,time_base,width,height,sample_rate,channels -of csv=p=0 /tmp/$d.mp4 > $d/streams.csv
done
chmod -R a+rw /out
