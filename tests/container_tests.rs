//! Integration tests for container format elements (MP4 demuxer/muxer).
//!
//! These tests verify the container format elements work correctly.

// ============================================================================
// MP4 Demuxer Tests
// ============================================================================

/// Milliseconds as the muxer's times.
#[cfg(feature = "mp4-demux")]
fn ms(n: u64) -> parallax::clock::ClockTime {
    parallax::clock::ClockTime::from_millis(n)
}

#[cfg(feature = "mp4-demux")]
mod mp4_demux_tests {
    use parallax::elements::demux::{Mp4Codec, Mp4TrackType};

    #[test]
    fn test_mp4_codec_is_video() {
        assert!(Mp4Codec::H264.is_video());
        assert!(Mp4Codec::H265.is_video());
        assert!(Mp4Codec::Vp9.is_video());
        assert!(!Mp4Codec::Aac.is_video());
        assert!(!Mp4Codec::Ttxt.is_video());
    }

    #[test]
    fn test_mp4_codec_is_audio() {
        assert!(!Mp4Codec::H264.is_audio());
        assert!(!Mp4Codec::H265.is_audio());
        assert!(Mp4Codec::Aac.is_audio());
    }

    #[test]
    fn test_mp4_track_type_debug() {
        assert_eq!(format!("{:?}", Mp4TrackType::Video), "Video");
        assert_eq!(format!("{:?}", Mp4TrackType::Audio), "Audio");
        assert_eq!(format!("{:?}", Mp4TrackType::Subtitle), "Subtitle");
        assert_eq!(format!("{:?}", Mp4TrackType::Unknown), "Unknown");
    }

    #[test]
    fn test_mp4_codec_display() {
        assert_eq!(format!("{}", Mp4Codec::H264), "H.264/AVC");
        assert_eq!(format!("{}", Mp4Codec::H265), "H.265/HEVC");
        assert_eq!(format!("{}", Mp4Codec::Vp9), "VP9");
        assert_eq!(format!("{}", Mp4Codec::Aac), "AAC");
        assert_eq!(format!("{}", Mp4Codec::Ttxt), "TTXT");
        assert_eq!(format!("{}", Mp4Codec::Unknown), "Unknown");
    }
}

// ============================================================================
// MP4 Muxer Tests
// ============================================================================

#[cfg(feature = "mp4-demux")]
mod mp4_mux_tests {
    use super::ms;
    use std::io::Cursor;

    use parallax::elements::mux::{
        AudioCodecConfig, Mp4AudioTrackConfig, Mp4Mux, Mp4MuxConfig, Mp4VideoTrackConfig,
        VideoCodecConfig,
    };

    #[test]
    fn test_mp4_mux_config_h264() {
        let config = Mp4MuxConfig::h264();
        assert_eq!(config.major_brand, "isom");
        assert_eq!(config.timescale, 90_000);
        assert!(config.compatible_brands.contains(&"avc1".to_string()));
    }

    #[test]
    fn test_mp4_mux_config_vp9() {
        let config = Mp4MuxConfig::vp9();
        assert_eq!(config.major_brand, "isom");
        // VP9 config should not include codec-specific brands
        assert!(!config.compatible_brands.contains(&"avc1".to_string()));
    }

    #[test]
    fn test_video_track_config_h264() {
        let sps = vec![0x67, 0x42, 0x00, 0x1f]; // Example SPS
        let pps = vec![0x68, 0xce, 0x3c, 0x80]; // Example PPS

        let config = Mp4VideoTrackConfig::h264(1920, 1080, &sps, &pps);
        assert_eq!(config.width, 1920);
        assert_eq!(config.height, 1080);

        match config.codec {
            VideoCodecConfig::H264 { sps: s, pps: p } => {
                assert_eq!(s, sps);
                assert_eq!(p, pps);
            }
            _ => panic!("Expected H264 codec config"),
        }
    }

    #[test]
    fn test_video_track_config_vp9() {
        let config = Mp4VideoTrackConfig::vp9(1280, 720);
        assert_eq!(config.width, 1280);
        assert_eq!(config.height, 720);
        assert!(matches!(config.codec, VideoCodecConfig::Vp9));
    }

    #[test]
    fn test_audio_track_config_aac() {
        let config = Mp4AudioTrackConfig::aac(48000, 2);
        assert_eq!(config.sample_rate, 48000);
        assert_eq!(config.channels, 2);

        match config.codec {
            AudioCodecConfig::Aac { profile } => {
                assert_eq!(profile, 2); // AAC-LC
            }
        }
    }

    #[test]
    fn test_audio_track_config_aac_custom_profile() {
        let config = Mp4AudioTrackConfig::aac_with_profile(44100, 1, 5);
        assert_eq!(config.sample_rate, 44100);
        assert_eq!(config.channels, 1);

        match config.codec {
            AudioCodecConfig::Aac { profile } => {
                assert_eq!(profile, 5); // HE-AAC
            }
        }
    }

    #[test]
    fn test_mp4_mux_create_and_add_tracks() {
        let buffer = Cursor::new(Vec::new());
        let mut mux = Mp4Mux::new(buffer, Mp4MuxConfig::default()).expect("Should create muxer");

        // Add video track
        let sps = vec![0x67, 0x42, 0x00, 0x1f];
        let pps = vec![0x68, 0xce, 0x3c, 0x80];
        let video_config = Mp4VideoTrackConfig::h264(1920, 1080, &sps, &pps);
        let video_track_id = mux
            .add_video_track(video_config)
            .expect("Should add video track");
        assert_eq!(video_track_id, 1);

        // Add audio track
        let audio_config = Mp4AudioTrackConfig::aac(48000, 2);
        let audio_track_id = mux
            .add_audio_track(audio_config)
            .expect("Should add audio track");
        assert_eq!(audio_track_id, 2);
    }

    #[test]
    fn test_mp4_mux_write_samples() {
        let buffer = Cursor::new(Vec::new());
        let mut mux = Mp4Mux::new(buffer, Mp4MuxConfig::default()).expect("Should create muxer");

        // Add video track
        let sps = vec![0x67, 0x42, 0x00, 0x1f];
        let pps = vec![0x68, 0xce, 0x3c, 0x80];
        let video_config = Mp4VideoTrackConfig::h264(640, 480, &sps, &pps);
        let video_track = mux
            .add_video_track(video_config)
            .expect("Should add video track");

        // Write some video samples (30fps = 33ms per frame)
        let frame_data = vec![0u8; 1000]; // Dummy frame data
        mux.write_video_sample(video_track, &frame_data, ms(0), ms(0), ms(33), true)
            .expect("Should write keyframe");
        mux.write_video_sample(video_track, &frame_data, ms(33), ms(33), ms(33), false)
            .expect("Should write P-frame");
        mux.write_video_sample(video_track, &frame_data, ms(66), ms(66), ms(33), false)
            .expect("Should write P-frame");

        // Check stats
        let stats = mux.stats();
        assert_eq!(stats.video_samples, 3);
        assert_eq!(stats.keyframes, 1);
        assert_eq!(stats.samples_written, 3);
        assert_eq!(stats.bytes_written, 3000);
    }

    #[test]
    fn test_mp4_mux_write_audio_samples() {
        let buffer = Cursor::new(Vec::new());
        let mut mux = Mp4Mux::new(buffer, Mp4MuxConfig::default()).expect("Should create muxer");

        // Add audio track
        let audio_config = Mp4AudioTrackConfig::aac(44100, 2);
        let audio_track = mux
            .add_audio_track(audio_config)
            .expect("Should add audio track");

        // Write some audio samples (AAC frame ~23ms at 44100Hz)
        let audio_data = vec![0u8; 512]; // Dummy AAC frame
        for i in 0..10 {
            mux.write_audio_sample(audio_track, &audio_data, ms(i * 23), ms(23))
                .expect("Should write audio sample");
        }

        // Check stats
        let stats = mux.stats();
        assert_eq!(stats.audio_samples, 10);
        assert_eq!(stats.samples_written, 10);
        // Audio samples are always sync points
        assert_eq!(stats.keyframes, 10);
    }

    #[test]
    fn test_mp4_mux_finish() {
        let buffer = Cursor::new(Vec::new());
        let mut mux = Mp4Mux::new(buffer, Mp4MuxConfig::default()).expect("Should create muxer");

        // Add a track and write a sample
        let sps = vec![0x67, 0x42, 0x00, 0x1f];
        let pps = vec![0x68, 0xce, 0x3c, 0x80];
        let video_config = Mp4VideoTrackConfig::h264(320, 240, &sps, &pps);
        let video_track = mux
            .add_video_track(video_config)
            .expect("Should add video track");

        let frame_data = vec![0u8; 100];
        mux.write_video_sample(video_track, &frame_data, ms(0), ms(0), ms(33), true)
            .expect("Should write frame");

        // Finish the file
        let output = mux.finish().expect("Should finalize MP4");

        // Verify the output has MP4 data
        let data = output.into_inner();
        assert!(!data.is_empty(), "Output should not be empty");

        // Check for ftyp box (should start near the beginning)
        let ftyp_found = data.windows(4).any(|w| w == b"ftyp");
        assert!(ftyp_found, "Should contain ftyp box");

        // Check for moov box (metadata)
        let moov_found = data.windows(4).any(|w| w == b"moov");
        assert!(moov_found, "Should contain moov box");
    }

    #[test]
    fn test_mp4_mux_multiple_tracks() {
        let buffer = Cursor::new(Vec::new());
        let mut mux = Mp4Mux::new(buffer, Mp4MuxConfig::default()).expect("Should create muxer");

        // Add multiple tracks
        let sps = vec![0x67, 0x42, 0x00, 0x1f];
        let pps = vec![0x68, 0xce, 0x3c, 0x80];

        let video1 = mux
            .add_video_track(Mp4VideoTrackConfig::h264(1920, 1080, &sps, &pps))
            .expect("Track 1");
        let video2 = mux
            .add_video_track(Mp4VideoTrackConfig::vp9(1920, 1080))
            .expect("Track 2");
        let audio1 = mux
            .add_audio_track(Mp4AudioTrackConfig::aac(48000, 2))
            .expect("Track 3");
        let audio2 = mux
            .add_audio_track(Mp4AudioTrackConfig::aac(44100, 1))
            .expect("Track 4");

        assert_eq!(video1, 1);
        assert_eq!(video2, 2);
        assert_eq!(audio1, 3);
        assert_eq!(audio2, 4);
    }
}

// ============================================================================
// MP4 Round-trip Tests (Mux then Demux)
// ============================================================================

#[cfg(feature = "mp4-demux")]
mod mp4_roundtrip_tests {
    use super::ms;
    use std::io::Cursor;

    use parallax::elements::demux::{Mp4Codec, Mp4Demux, Mp4TrackType};
    use parallax::elements::mux::{Mp4AudioTrackConfig, Mp4Mux, Mp4MuxConfig, Mp4VideoTrackConfig};
    use parallax::event::SeekSnap;

    #[test]
    fn test_mp4_roundtrip_video_only() {
        // Create an MP4 with video track
        let buffer = Cursor::new(Vec::new());
        let mut mux = Mp4Mux::new(buffer, Mp4MuxConfig::default()).expect("Should create muxer");

        let sps = vec![0x67, 0x42, 0x00, 0x1f, 0xe9, 0x01, 0x40, 0x7a, 0xc1, 0x00];
        let pps = vec![0x68, 0xce, 0x3c, 0x80];
        let video_config = Mp4VideoTrackConfig::h264(320, 240, &sps, &pps);
        let video_track = mux
            .add_video_track(video_config)
            .expect("Should add video track");

        // Write some frames
        let frame1 = vec![0x00, 0x00, 0x00, 0x01, 0x65]; // IDR frame marker
        let frame2 = vec![0x00, 0x00, 0x00, 0x01, 0x41]; // P frame marker
        let frame3 = vec![0x00, 0x00, 0x00, 0x01, 0x41]; // P frame marker

        mux.write_video_sample(video_track, &frame1, ms(0), ms(0), ms(33), true)
            .unwrap();
        mux.write_video_sample(video_track, &frame2, ms(33), ms(33), ms(33), false)
            .unwrap();
        mux.write_video_sample(video_track, &frame3, ms(66), ms(66), ms(33), false)
            .unwrap();

        let output = mux.finish().expect("Should finalize");
        let mp4_data = output.into_inner();

        // Now demux the MP4
        let reader = Cursor::new(mp4_data.clone());
        let mut demux =
            Mp4Demux::new(reader, mp4_data.len() as u64).expect("Should create demuxer");

        // Check tracks
        let tracks = demux.tracks();
        assert_eq!(tracks.len(), 1, "Should have 1 track");
        assert_eq!(tracks[0].track_type, Mp4TrackType::Video);
        assert_eq!(tracks[0].codec, Mp4Codec::H264);
        assert_eq!(tracks[0].video_info.as_ref().unwrap().width, 320);
        assert_eq!(tracks[0].video_info.as_ref().unwrap().height, 240);

        // Read samples
        let video_id = demux.video_track_id().expect("Should have video track");

        let sample1 = demux.read_sample(video_id).expect("Should read sample 1");
        assert!(sample1.is_some());
        let s1 = sample1.unwrap();
        assert!(s1.is_keyframe);

        // The demuxer must emit Annex-B with in-band parameter sets: the mux
        // wrote real AVCC, so the keyframe comes back as SPS, PPS, IDR.
        let s1_types: Vec<u8> = parallax::codec::annexb::nal_units(s1.buffer.as_bytes())
            .map(|n| n.nal_type())
            .collect();
        assert_eq!(
            s1_types,
            vec![7, 8, 5],
            "keyframe is self-contained Annex-B"
        );

        let sample2 = demux.read_sample(video_id).expect("Should read sample 2");
        assert!(sample2.is_some());
        let s2 = sample2.unwrap();
        assert!(!s2.is_keyframe);

        let s2_types: Vec<u8> = parallax::codec::annexb::nal_units(s2.buffer.as_bytes())
            .map(|n| n.nal_type())
            .collect();
        assert_eq!(
            s2_types,
            vec![1],
            "delta frame gets no parameter-set prefix"
        );

        let sample3 = demux.read_sample(video_id).expect("Should read sample 3");
        assert!(sample3.is_some());

        // Should be end of track
        let sample4 = demux.read_sample(video_id).expect("Should handle end");
        assert!(sample4.is_none());
    }

    #[test]
    fn test_mp4_roundtrip_audio_only() {
        // Create an MP4 with audio track
        let buffer = Cursor::new(Vec::new());
        let mut mux = Mp4Mux::new(buffer, Mp4MuxConfig::default()).expect("Should create muxer");

        let audio_config = Mp4AudioTrackConfig::aac(44100, 2);
        let audio_track = mux
            .add_audio_track(audio_config)
            .expect("Should add audio track");

        // Write some audio frames (dummy AAC data, ~23ms each)
        for i in 0..5 {
            let audio_data = vec![0xFF, 0xF1, 0x50, 0x80]; // AAC ADTS header start
            mux.write_audio_sample(audio_track, &audio_data, ms(i * 23), ms(23))
                .unwrap();
        }

        let output = mux.finish().expect("Should finalize");
        let mp4_data = output.into_inner();

        // Now demux the MP4
        let reader = Cursor::new(mp4_data.clone());
        let mut demux =
            Mp4Demux::new(reader, mp4_data.len() as u64).expect("Should create demuxer");

        // Check tracks
        let tracks = demux.tracks();
        assert_eq!(tracks.len(), 1, "Should have 1 track");
        assert_eq!(tracks[0].track_type, Mp4TrackType::Audio);
        assert_eq!(tracks[0].codec, Mp4Codec::Aac);

        let audio_info = tracks[0]
            .audio_info
            .as_ref()
            .expect("Should have audio info");
        assert_eq!(audio_info.sample_rate, 44100);
        assert_eq!(audio_info.channels, 2);

        // Read all samples
        let audio_id = demux.audio_track_id().expect("Should have audio track");
        let samples = demux
            .read_all_samples(audio_id)
            .expect("Should read samples");
        assert_eq!(samples.len(), 5);
    }

    #[test]
    fn test_mp4_roundtrip_av() {
        // Create an MP4 with both video and audio
        let buffer = Cursor::new(Vec::new());
        let mut mux = Mp4Mux::new(buffer, Mp4MuxConfig::default()).expect("Should create muxer");

        let sps = vec![0x67, 0x42, 0x00, 0x1f];
        let pps = vec![0x68, 0xce, 0x3c, 0x80];
        let video_config = Mp4VideoTrackConfig::h264(640, 480, &sps, &pps);
        let video_track = mux
            .add_video_track(video_config)
            .expect("Should add video track");

        let audio_config = Mp4AudioTrackConfig::aac(48000, 2);
        let audio_track = mux
            .add_audio_track(audio_config)
            .expect("Should add audio track");

        // Interleave video and audio samples
        let video_data = vec![0u8; 100];
        let audio_data = vec![0u8; 50];

        mux.write_video_sample(video_track, &video_data, ms(0), ms(0), ms(33), true)
            .unwrap();
        mux.write_audio_sample(audio_track, &audio_data, ms(0), ms(21))
            .unwrap();
        mux.write_video_sample(video_track, &video_data, ms(33), ms(33), ms(33), false)
            .unwrap();
        mux.write_audio_sample(audio_track, &audio_data, ms(21), ms(21))
            .unwrap();
        mux.write_video_sample(video_track, &video_data, ms(66), ms(66), ms(33), false)
            .unwrap();
        mux.write_audio_sample(audio_track, &audio_data, ms(42), ms(21))
            .unwrap();

        let output = mux.finish().expect("Should finalize");
        let mp4_data = output.into_inner();

        // Demux
        let reader = Cursor::new(mp4_data.clone());
        let mut demux =
            Mp4Demux::new(reader, mp4_data.len() as u64).expect("Should create demuxer");

        // Check we have both tracks
        let tracks = demux.tracks();
        assert_eq!(tracks.len(), 2, "Should have 2 tracks");

        let video_track_id = demux.video_track_id().expect("Should have video");
        let audio_track_id = demux.audio_track_id().expect("Should have audio");

        // Read video samples
        let video_samples = demux
            .read_all_samples(video_track_id)
            .expect("Should read video");
        assert_eq!(video_samples.len(), 3);
        assert!(video_samples[0].is_keyframe);
        assert!(!video_samples[1].is_keyframe);

        // Read audio samples
        demux.seek_to_start(audio_track_id); // Reset position
        let audio_samples = demux
            .read_all_samples(audio_track_id)
            .expect("Should read audio");
        assert_eq!(audio_samples.len(), 3);
    }

    /// A/V fixture with a real GOP structure: 20 video frames at 100 ms with
    /// a keyframe every 5 (t = 0, 500, 1000, 1500 ms), plus audio frames of
    /// 21 ms covering the same 2 s span.
    fn seekable_av_fixture() -> Vec<u8> {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::default())
            .expect("Should create muxer");

        let sps = vec![0x67, 0x42, 0x00, 0x1f];
        let pps = vec![0x68, 0xce, 0x3c, 0x80];
        let video_track = mux
            .add_video_track(Mp4VideoTrackConfig::h264(320, 240, &sps, &pps))
            .expect("Should add video track");
        let audio_track = mux
            .add_audio_track(Mp4AudioTrackConfig::aac(48000, 2))
            .expect("Should add audio track");

        // AVCC samples: 4-byte length prefix, then the NAL.
        let keyframe = vec![0x00, 0x00, 0x00, 0x02, 0x65, 0xAA];
        let delta = vec![0x00, 0x00, 0x00, 0x02, 0x41, 0x9A];
        for i in 0..20u64 {
            let is_key = i % 5 == 0;
            let data = if is_key { &keyframe } else { &delta };
            mux.write_video_sample(video_track, data, ms(i * 100), ms(i * 100), ms(100), is_key)
                .unwrap();
        }
        let audio_data = vec![0xFFu8, 0xF1, 0x50, 0x80];
        for i in 0..95u64 {
            mux.write_audio_sample(audio_track, &audio_data, ms(i * 21), ms(21))
                .unwrap();
        }

        mux.finish().expect("Should finalize").into_inner()
    }

    #[test]
    fn test_seek_to_time_lands_on_prior_keyframe() {
        let mp4_data = seekable_av_fixture();
        let mut demux = Mp4Demux::new(Cursor::new(mp4_data.clone()), mp4_data.len() as u64)
            .expect("Should create demuxer");
        let video_id = demux.video_track_id().unwrap();

        // 1234 ms sits in the third GOP; its keyframe is at 1000 ms.
        let point = demux
            .seek_to_time(video_id, 1_234_000_000, SeekSnap::Before)
            .unwrap();
        assert!(point.is_sync);
        assert_eq!(point.time_ns, 1_000_000_000);
        assert!(point.time_ns <= 1_234_000_000);

        // The next read returns exactly that keyframe, self-contained
        // (SPS/PPS re-emitted in-band so a decoder can restart here).
        let sample = demux.read_sample(video_id).unwrap().unwrap();
        assert!(sample.is_keyframe);
        assert_eq!(sample.pts_ns, 1_000_000_000);
        let nal_types: Vec<u8> = parallax::codec::annexb::nal_units(sample.buffer.as_bytes())
            .map(|n| n.nal_type())
            .collect();
        assert_eq!(nal_types, vec![7, 8, 5]);

        // ...and reading continues sequentially from there.
        let next = demux.read_sample(video_id).unwrap().unwrap();
        assert!(!next.is_keyframe);
        assert_eq!(next.pts_ns, 1_100_000_000);
    }

    #[test]
    fn test_seek_to_time_edges() {
        let mp4_data = seekable_av_fixture();
        let mut demux = Mp4Demux::new(Cursor::new(mp4_data.clone()), mp4_data.len() as u64)
            .expect("Should create demuxer");
        let video_id = demux.video_track_id().unwrap();

        // Exactly on a keyframe.
        let point = demux
            .seek_to_time(video_id, 500_000_000, SeekSnap::Before)
            .unwrap();
        assert_eq!(point.time_ns, 500_000_000);
        assert!(point.is_sync);

        // Zero lands on the first sample.
        let point = demux.seek_to_time(video_id, 0, SeekSnap::Before).unwrap();
        assert_eq!(point.time_ns, 0);
        assert_eq!(point.sample_index, 1);

        // Past the end clamps to the last keyframe.
        let point = demux
            .seek_to_time(video_id, 99_000_000_000, SeekSnap::Before)
            .unwrap();
        assert_eq!(point.time_ns, 1_500_000_000);
        assert!(point.is_sync);

        // Unknown track errors.
        assert!(demux.seek_to_time(42, 0, SeekSnap::Before).is_err());
    }

    #[test]
    fn test_seek_to_time_snap_after() {
        let mp4_data = seekable_av_fixture();
        let mut demux = Mp4Demux::new(Cursor::new(mp4_data.clone()), mp4_data.len() as u64)
            .expect("Should create demuxer");
        let video_id = demux.video_track_id().unwrap();

        // 1234 ms sits in the third GOP; the next keyframe is at 1500 ms.
        let point = demux
            .seek_to_time(video_id, 1_234_000_000, SeekSnap::After)
            .unwrap();
        assert!(point.is_sync);
        assert_eq!(point.time_ns, 1_500_000_000);
        let sample = demux.read_sample(video_id).unwrap().unwrap();
        assert!(sample.is_keyframe);
        assert_eq!(sample.pts_ns, 1_500_000_000);

        // Exactly on a keyframe stays put.
        let point = demux
            .seek_to_time(video_id, 500_000_000, SeekSnap::After)
            .unwrap();
        assert_eq!(point.time_ns, 500_000_000);

        // Past the last keyframe clamps back to it.
        let point = demux
            .seek_to_time(video_id, 99_000_000_000, SeekSnap::After)
            .unwrap();
        assert_eq!(point.time_ns, 1_500_000_000);
        assert!(point.is_sync);

        // Zero lands on the first sample.
        let point = demux.seek_to_time(video_id, 0, SeekSnap::After).unwrap();
        assert_eq!(point.time_ns, 0);
        assert_eq!(point.sample_index, 1);
    }

    #[test]
    fn test_seek_to_time_snap_nearest() {
        let mp4_data = seekable_av_fixture();
        let mut demux = Mp4Demux::new(Cursor::new(mp4_data.clone()), mp4_data.len() as u64)
            .expect("Should create demuxer");
        let video_id = demux.video_track_id().unwrap();

        // 1234 ms: 234 ms back to 1000, 266 ms forward to 1500 — backward wins.
        let point = demux
            .seek_to_time(video_id, 1_234_000_000, SeekSnap::Nearest)
            .unwrap();
        assert_eq!(point.time_ns, 1_000_000_000);

        // 1300 ms: 300 back vs 200 forward — forward wins.
        let point = demux
            .seek_to_time(video_id, 1_300_000_000, SeekSnap::Nearest)
            .unwrap();
        assert_eq!(point.time_ns, 1_500_000_000);

        // Exactly on a keyframe stays put.
        let point = demux
            .seek_to_time(video_id, 1_000_000_000, SeekSnap::Nearest)
            .unwrap();
        assert_eq!(point.time_ns, 1_000_000_000);
    }

    #[test]
    fn test_seek_all_snap_after_keeps_audio_at_or_before_video() {
        let mp4_data = seekable_av_fixture();
        let mut demux = Mp4Demux::new(Cursor::new(mp4_data.clone()), mp4_data.len() as u64)
            .expect("Should create demuxer");
        let audio_id = demux.audio_track_id().unwrap();

        // Forward snap steers only the reference (video) track...
        let point = demux
            .seek_all_to_time(1_234_000_000, SeekSnap::After)
            .unwrap();
        assert_eq!(point.time_ns, 1_500_000_000);

        // ...audio still lands at or just before the video keyframe.
        let audio = demux.read_sample(audio_id).unwrap().unwrap();
        assert!(audio.pts_ns <= point.time_ns);
        assert!(
            point.time_ns - audio.pts_ns < audio.duration_ns,
            "audio ({} ns) more than one frame behind video ({} ns)",
            audio.pts_ns,
            point.time_ns
        );
    }

    #[test]
    fn test_audio_info_exposes_esds_configuration() {
        let mp4_data = seekable_av_fixture();
        let demux = Mp4Demux::new(Cursor::new(mp4_data.clone()), mp4_data.len() as u64)
            .expect("Should create demuxer");
        let audio_id = demux.audio_track_id().unwrap();
        let info = demux.track(audio_id).unwrap().audio_info.as_ref().unwrap();

        assert_eq!(info.sample_rate, 48000);
        assert_eq!(info.channels, 2);
        assert_eq!(info.object_type, Some(2), "AAC-LC");
        assert_eq!(info.freq_index, Some(3), "48 kHz");
        assert_eq!(info.channel_config, Some(2), "stereo");
        // AudioSpecificConfig for LC/48k/stereo — what #68's decoder
        // initializes from.
        assert_eq!(info.audio_specific_config, Some(vec![0x11, 0x90]));
    }

    #[test]
    fn test_adts_wrapping_makes_aac_self_describing() {
        let mp4_data = seekable_av_fixture();

        // Raw (default): samples come back exactly as written.
        let mut demux = Mp4Demux::new(Cursor::new(mp4_data.clone()), mp4_data.len() as u64)
            .expect("Should create demuxer");
        let audio_id = demux.audio_track_id().unwrap();
        let raw = demux.read_sample(audio_id).unwrap().unwrap();
        assert_eq!(raw.buffer.as_bytes(), &[0xFF, 0xF1, 0x50, 0x80]);

        // Wrapped: a 7-byte ADTS header precedes the same payload, and its
        // length field covers header + payload.
        let mut demux = Mp4Demux::new(Cursor::new(mp4_data.clone()), mp4_data.len() as u64)
            .expect("Should create demuxer")
            .with_adts_aac(true);
        let framed = demux.read_sample(audio_id).unwrap().unwrap();
        let bytes = framed.buffer.as_bytes();
        assert_eq!(bytes.len(), 4 + 7);
        assert_eq!(&bytes[..2], &[0xFF, 0xF1], "ADTS syncword");
        let len =
            ((bytes[3] as u16 & 0x3) << 11) | ((bytes[4] as u16) << 3) | (bytes[5] as u16 >> 5);
        assert_eq!(len, 11);
        assert_eq!(&bytes[7..], &[0xFF, 0xF1, 0x50, 0x80]);

        // Video is untouched by the toggle.
        let video_id = demux.video_track_id().unwrap();
        let video = demux.read_sample(video_id).unwrap().unwrap();
        assert!(video.is_keyframe);
    }

    /// The #69 → #68 chain: the demuxer's synthesized ASC initializes the
    /// streaming AAC decoder, and demuxed access units decode to PCM with the
    /// right stream parameters. The fixture's zero-byte payloads parse as
    /// valid silent AAC frames, so no binary fixture is needed.
    #[cfg(feature = "audio-aac")]
    #[test]
    fn test_asc_from_demuxer_initializes_streaming_aac_decoder() {
        use parallax::elements::AacDecoder;
        use parallax::elements::codec::AudioDecoder;
        use parallax::format::SampleFormat;

        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::default())
            .expect("Should create muxer");
        let audio_track = mux
            .add_audio_track(Mp4AudioTrackConfig::aac(48000, 1))
            .expect("Should add audio track");
        // A hand-built silent AAC-LC frame for mono: an SCE whose fields are
        // all zero, then the END element (0b111) padding the fourth byte.
        for i in 0..5u64 {
            // 1024 samples at 48 kHz ≈ 21 ms per frame.
            mux.write_audio_sample(audio_track, &[0x00, 0x00, 0x00, 0x07], ms(i * 21), ms(21))
                .unwrap();
        }
        let mp4_data = mux.finish().expect("Should finalize").into_inner();

        let mut demux = Mp4Demux::new(Cursor::new(mp4_data.clone()), mp4_data.len() as u64)
            .expect("Should create demuxer");
        let audio_id = demux.audio_track_id().unwrap();
        let asc = demux
            .track(audio_id)
            .unwrap()
            .audio_info
            .as_ref()
            .unwrap()
            .audio_specific_config
            .clone()
            .expect("fixture has an esds configuration");

        let mut decoder = AacDecoder::from_asc(&asc).expect("ASC initializes the decoder");
        assert_eq!(decoder.output_sample_rate(), 48000);
        assert_eq!(decoder.output_channels(), 1);

        let mut frames = 0;
        while let Some(sample) = demux.read_sample(audio_id).unwrap() {
            let pcm = decoder.decode(sample.buffer.as_bytes()).unwrap();
            assert_eq!(pcm.sample_rate, 48000);
            assert_eq!(pcm.channels, 1);
            assert_eq!(pcm.format, SampleFormat::F32Le);
            assert_eq!(pcm.samples_per_channel, 1024);
            frames += 1;
        }
        assert_eq!(frames, 5);
    }

    /// Same chain as a running pipeline: AppSrc(raw AAC) →
    /// AudioDecoderElement → AppSink, with rate/channels/format landing in
    /// each output buffer's `Metadata.format`.
    #[cfg(feature = "audio-aac")]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_aac_decoder_element_populates_metadata_format() {
        use parallax::buffer::{Buffer, MemoryHandle};
        use parallax::elements::codec::AudioDecoderElement;
        use parallax::elements::{AacDecoder, AppSink, AppSrc, Pulled};
        use parallax::format::{MediaFormat, SampleFormat};
        use parallax::memory::SharedArena;
        use parallax::metadata::Metadata;
        use parallax::pipeline::{Executor, Pipeline};

        // AAC-LC, 48 kHz, mono.
        let decoder = AacDecoder::from_asc(&[0x11, 0x88]).unwrap();

        let mut pipeline = Pipeline::new();
        let appsrc = AppSrc::with_max_buffers(8);
        let src_handle = appsrc.handle();
        let appsink = AppSink::with_max_buffers(8);
        let sink_handle = appsink.handle();
        let src = pipeline.add_source("src", appsrc);
        let dec = pipeline.add_transform("aacdec", AudioDecoderElement::new(decoder));
        let sink = pipeline.add_async_sink("sink", appsink);
        pipeline.link(src, dec).unwrap();
        pipeline.link(dec, sink).unwrap();

        let executor = Executor::new();
        let handle = executor.start(&mut pipeline).unwrap();

        // Silent mono SCE frames (see the aac_decoder unit tests).
        let arena = SharedArena::new(64, 8).unwrap();
        for _ in 0..3 {
            let mut slot = arena.acquire().unwrap();
            slot.data_mut()[..4].copy_from_slice(&[0x00, 0x00, 0x00, 0x07]);
            let buffer = Buffer::new(MemoryHandle::with_len(slot, 4), Metadata::new());
            src_handle.push_buffer(buffer).await.unwrap();
        }
        src_handle.end_stream();

        let mut seen = 0;
        while let Pulled::Buffer(out) = sink_handle.pull_buffer().await {
            let Some(MediaFormat::AudioRaw(format)) = out.metadata().format else {
                panic!("decoded buffer carries no AudioRaw format");
            };
            assert_eq!(format.sample_rate, 48000);
            assert_eq!(format.channels, 1);
            assert_eq!(format.sample_format, SampleFormat::F32Le);
            assert_eq!(out.len(), 1024 * 4, "one silent mono f32 frame");
            seen += 1;
        }
        assert_eq!(seen, 3);
        handle.wait().await.unwrap();
    }

    #[test]
    fn test_seek_all_lands_av_together() {
        let mp4_data = seekable_av_fixture();
        let mut demux = Mp4Demux::new(Cursor::new(mp4_data.clone()), mp4_data.len() as u64)
            .expect("Should create demuxer");
        let video_id = demux.video_track_id().unwrap();
        let audio_id = demux.audio_track_id().unwrap();

        let point = demux
            .seek_all_to_time(1_234_000_000, SeekSnap::Before)
            .unwrap();
        assert_eq!(point.track_id, video_id);
        assert_eq!(
            point.time_ns, 1_000_000_000,
            "video snapped to its keyframe"
        );

        // Audio landed at or before the video keyframe, within one frame.
        let audio = demux.read_sample(audio_id).unwrap().unwrap();
        assert!(audio.pts_ns <= point.time_ns);
        assert!(
            point.time_ns - audio.pts_ns < audio.duration_ns,
            "audio ({} ns) more than one frame ({} ns) behind video ({} ns)",
            audio.pts_ns,
            audio.duration_ns,
            point.time_ns
        );

        let video = demux.read_sample(video_id).unwrap().unwrap();
        assert!(video.is_keyframe);
        assert_eq!(video.pts_ns, point.time_ns);
    }

    /// #304: B-frame GOPs in decode order — I P B B P B B, 100 ms a frame,
    /// each shown one frame after it is decoded — twice, so the second I
    /// frame is a seek target. Returns the MP4 and every sample's
    /// `(pts_ms, dts_ms)`, in the order they were written.
    fn b_frame_fixture() -> (Vec<u8>, Vec<(u64, u64)>) {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::default())
            .expect("Should create muxer");

        let sps = vec![0x67, 0x42, 0x00, 0x1f];
        let pps = vec![0x68, 0xce, 0x3c, 0x80];
        let video_track = mux
            .add_video_track(Mp4VideoTrackConfig::h264(320, 240, &sps, &pps))
            .expect("Should add video track");

        // Where each sample of a GOP is shown, in the order it is decoded.
        const GOP: [u64; 7] = [0, 3, 1, 2, 6, 4, 5];
        let keyframe = vec![0x00, 0x00, 0x00, 0x02, 0x65, 0xAA];
        let delta = vec![0x00, 0x00, 0x00, 0x02, 0x41, 0x9A];
        let mut written = Vec::new();
        for gop in 0..2u64 {
            for (i, shown) in GOP.iter().enumerate() {
                let dts = (gop * 7 + i as u64) * 100;
                // One frame of reorder delay keeps every PTS at or above its DTS.
                let pts = (gop * 7 + shown) * 100 + 100;
                let is_key = i == 0;
                let data = if is_key { &keyframe } else { &delta };
                mux.write_sample(video_track, data, ms(pts), ms(dts), ms(100), is_key)
                    .unwrap();
                written.push((pts, dts));
            }
        }

        let mp4_data = mux.finish().expect("Should finalize").into_inner();
        (mp4_data, written)
    }

    /// #304: `start_time` is decode time, so a demuxer that stamped it as the
    /// PTS handed a decoder monotonic times in decode order — and a
    /// reordering decoder dropped half the frames as late.
    ///
    /// The fixture's first frame is shown 100 ms after it is decoded, so the
    /// muxer gives the track an edit list that starts it there: every time
    /// comes back 100 ms earlier than written, a decode time before the
    /// first frame clamped at zero (`sample_times_ns`).
    #[test]
    fn b_frames_come_back_on_their_composition_times() {
        let (mp4_data, written) = b_frame_fixture();
        let mut demux = Mp4Demux::new(Cursor::new(mp4_data.clone()), mp4_data.len() as u64)
            .expect("Should create demuxer");
        let video_id = demux.video_track_id().unwrap();

        for (pts_ms, dts_ms) in written {
            let sample = demux.read_sample(video_id).unwrap().unwrap();
            assert_eq!(
                sample.pts_ns,
                (pts_ms - 100) * 1_000_000,
                "PTS of the sample decoded at {dts_ms} ms"
            );
            assert_eq!(sample.dts_ns, dts_ms.saturating_sub(100) * 1_000_000);
            // The buffer carries the same pair: it is what a decoder sees.
            let meta = sample.buffer.metadata();
            assert_eq!(meta.pts.nanos(), sample.pts_ns);
            assert_eq!(meta.dts.nanos(), sample.dts_ns);
        }
        assert!(demux.read_sample(video_id).unwrap().is_none());
    }

    /// A seek reports its landing on the clock `read_sample` stamps. Before
    /// #304 the two differed by the landing sample's ctts offset.
    #[test]
    fn a_seek_lands_on_the_pts_of_the_sample_it_returns() {
        let (mp4_data, _) = b_frame_fixture();
        let mut demux = Mp4Demux::new(Cursor::new(mp4_data.clone()), mp4_data.len() as u64)
            .expect("Should create demuxer");
        let video_id = demux.video_track_id().unwrap();

        // The second GOP's I frame is decoded at 600 ms and shown at 700 ms
        // (written at 700 and 800; the edit list takes 100 ms off).
        let point = demux
            .seek_to_time(video_id, 1_000_000_000, SeekSnap::Before)
            .unwrap();
        assert!(point.is_sync);
        assert_eq!(point.time_ns, 700_000_000);

        let sample = demux.read_sample(video_id).unwrap().unwrap();
        assert!(sample.is_keyframe);
        assert_eq!(sample.pts_ns, point.time_ns);
    }

    /// The target is presentation time and `stts` is decode time. The second
    /// I frame is decoded at 600 ms and shown at 700 ms (after the edit
    /// list), so a target between the two found it in `stts` and landed on
    /// it: `SeekSnap::Before` answering 50 ms *after* what it was asked for.
    #[test]
    fn a_seek_resolves_its_target_on_the_clock_it_reports_on() {
        let (mp4_data, _) = b_frame_fixture();
        let mut demux = Mp4Demux::new(Cursor::new(mp4_data.clone()), mp4_data.len() as u64)
            .expect("Should create demuxer");
        let video_id = demux.video_track_id().unwrap();
        let mut land = |ms: u64, snap| {
            let point = demux.seek_to_time(video_id, ms * 1_000_000, snap).unwrap();
            assert!(point.is_sync);
            point.time_ns / 1_000_000
        };

        // Not yet shown at 650 ms, so the keyframe before it is the answer —
        // the first I frame, shown at zero.
        assert_eq!(land(650, SeekSnap::Before), 0);
        assert_eq!(land(650, SeekSnap::After), 700);
        // On its presentation time exactly, both directions agree.
        assert_eq!(land(700, SeekSnap::Before), 700);
        assert_eq!(land(700, SeekSnap::After), 700);
        // Nearest measures on the same clock: 400 ms is 400 from the first
        // keyframe and 300 from the second.
        assert_eq!(land(400, SeekSnap::Nearest), 700);
        assert_eq!(land(300, SeekSnap::Nearest), 0);
    }

    /// #305: a muxed file rewritten so that its `avc1` entry has a `pasp`
    /// child before its `avcC`, as some muxers write it. Every box on the
    /// path grows by 16 bytes; `Mp4Mux` writes `moov` after `mdat`, so no
    /// chunk offset moves.
    fn with_pasp_before_avcc(mp4: &[u8]) -> Vec<u8> {
        // 4:3 pixels, so the box is told apart from the square default.
        const PASP: [u8; 16] = [0, 0, 0, 16, b'p', b'a', b's', b'p', 0, 0, 0, 4, 0, 0, 0, 3];
        let size_at = |pos: usize| {
            let size = u32::from_be_bytes(mp4[pos..pos + 4].try_into().unwrap()) as usize;
            assert!(size >= 8, "the fixture only has plain 32-bit box sizes");
            size
        };
        let find = |from: usize, to: usize, name: &[u8; 4]| {
            let mut pos = from;
            while &mp4[pos + 4..pos + 8] != name {
                pos += size_at(pos);
                assert!(pos + 8 <= to, "no {} box", String::from_utf8_lossy(name));
            }
            pos
        };

        let moov = find(0, mp4.len(), b"moov");
        assert!(moov > find(0, mp4.len(), b"mdat"), "moov must follow mdat");
        let mut path = vec![moov];
        for name in [b"trak", b"mdia", b"minf", b"stbl", b"stsd"] {
            let parent = *path.last().unwrap();
            path.push(find(parent + 8, parent + size_at(parent), name));
        }
        // The first sample entry: past stsd's fullbox header and entry count.
        let avc1 = path.last().unwrap() + 16;
        assert_eq!(&mp4[avc1 + 4..avc1 + 8], b"avc1");
        path.push(avc1);
        let children = avc1 + 8 + 78;
        assert_eq!(&mp4[children + 4..children + 8], b"avcC");

        let mut out = mp4[..children].to_vec();
        out.extend_from_slice(&PASP);
        out.extend_from_slice(&mp4[children..]);
        for pos in path {
            let grown = (size_at(pos) + PASP.len()) as u32;
            out[pos..pos + 4].copy_from_slice(&grown.to_be_bytes());
        }
        out
    }

    /// Before #305 this was `Failed to read MP4 header: avcc not found`:
    /// mp4 0.14 takes the first child of `avc1` for its `avcC`.
    #[test]
    fn an_avc1_entry_with_pasp_before_avcc_opens() {
        let mp4_data = with_pasp_before_avcc(&seekable_av_fixture());
        let mut demux = Mp4Demux::new(Cursor::new(mp4_data.clone()), mp4_data.len() as u64)
            .expect("an avc1 entry may put pasp before avcC");
        let video_id = demux.video_track_id().unwrap();

        let track = demux.tracks().iter().find(|t| t.id == video_id).unwrap();
        assert_eq!(track.codec, Mp4Codec::H264);
        // The pasp still counts: it is read from the file as written.
        let video = track.video_info.as_ref().unwrap();
        assert_eq!(video.display.unwrap().par, (4, 3));

        // The parameter sets came out of the avcC that was not first.
        let sample = demux.read_sample(video_id).unwrap().unwrap();
        let nal_types: Vec<u8> = parallax::codec::annexb::nal_units(sample.buffer.as_bytes())
            .map(|n| n.nal_type())
            .collect();
        assert_eq!(nal_types, vec![7, 8, 5]);
    }
}

// ============================================================================
// MP4 to MP4 (#716)
// ============================================================================

#[cfg(feature = "mp4-demux")]
mod mp4_remux_tests {
    use std::io::Cursor;

    use parallax::clock::ClockTime;
    use parallax::codec::annexb::extract_param_sets;
    use parallax::elements::demux::{Mp4Demux, Mp4DemuxSource};
    use parallax::elements::mux::{
        Mp4FileSink, Mp4FileSinkConfig, Mp4Mux, Mp4MuxConfig, Mp4VideoTrackConfig,
    };
    use parallax::pipeline::Pipeline;

    /// x264 with B-frames in MP4, made by
    /// `fixtures/make_h264_bframes_mp4.sh`: its first three samples decode
    /// at -1024, -512 and 0 of 12288 ticks a second, and its edit list
    /// starts it two frames in, at the first frame shown.
    const H264_BFRAMES_MP4: &[u8] = include_bytes!("fixtures/tiny_h264_bframes.mp4");

    /// A sample as `Mp4Demux` gives it: its bytes (Annex-B), PTS, DTS and
    /// duration in nanoseconds, and whether it is a keyframe.
    type Sample = (Vec<u8>, u64, u64, u64, bool);

    /// Every sample of the video track of `file`, in decode order, as
    /// `Mp4Demux` gives it.
    fn demux(file: &[u8]) -> Vec<Sample> {
        let mut demux =
            Mp4Demux::new(Cursor::new(file.to_vec()), file.len() as u64).expect("a readable MP4");
        let track = demux.video_track_id().expect("a video track");
        let mut out = Vec::new();
        while let Some(s) = demux.read_sample(track).unwrap() {
            let bytes = s.buffer.as_bytes().to_vec();
            out.push((bytes, s.pts_ns, s.dts_ns, s.duration_ns, s.is_keyframe));
        }
        out
    }

    /// `(pts, dts)` in nanoseconds of every sample of the first track of
    /// `file`, as the file times them: counted from the track's edit, a
    /// decode time before the first frame shown negative. These are the
    /// packet times ffprobe gives; `Mp4Demux` clamps a negative one at zero.
    fn file_times(file: &[u8]) -> Vec<(i64, i64)> {
        let mut reader = mp4::Mp4Reader::read_header(Cursor::new(file), file.len() as u64)
            .expect("a readable MP4");
        let trak = &reader.moov.traks[0];
        let (track, timescale) = (trak.tkhd.track_id, i128::from(trak.mdia.mdhd.timescale));
        let edit = trak.edts.as_ref().and_then(|edts| edts.elst.as_ref());
        let shift = edit.map_or(0, |elst| elst.entries[0].media_time as i64);
        let ns = |ticks: i64| (i128::from(ticks) * 1_000_000_000 / timescale) as i64;
        (1..=reader.sample_count(track).unwrap())
            .map(|id| {
                let sample = reader.read_sample(track, id).unwrap().unwrap();
                let dts = sample.start_time as i64 - shift;
                (ns(dts + i64::from(sample.rendering_offset)), ns(dts))
            })
            .collect()
    }

    /// `samples`, written to an H.264 track of a new `Mp4Mux` at the times
    /// `Mp4Demux` gave them.
    fn remux(samples: &[Sample]) -> parallax::Result<Vec<u8>> {
        let (Some(sps), Some(pps)) = extract_param_sets(&samples[0].0) else {
            panic!("the first sample is a keyframe with its parameter sets");
        };
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264())?;
        let track = mux.add_video_track(Mp4VideoTrackConfig::h264(64, 64, &sps, &pps))?;
        for (bytes, pts, dts, duration, key) in samples {
            let ns = |n: &u64| ClockTime::from_nanos(*n);
            mux.write_video_sample_annex_b(track, bytes, ns(pts), ns(dts), ns(duration), *key)?;
        }
        Ok(mux.finish()?.into_inner())
    }

    /// An x264 MP4 with B-frames remuxes through `Mp4Mux` (#716). Its first
    /// three samples decode before its first frame is shown, and
    /// `Mp4Demux` clamps the two before zero at zero, so the three share a
    /// DTS; the muxer refused the second as two samples decoded at once.
    /// It now rebuilds their decode times back from the first that
    /// advances, each a sample's duration before the next: the file it
    /// writes decodes and presents every frame when the source does, its
    /// decode times increasing, and it demuxes to the same times.
    #[test]
    fn an_x264_mp4_with_b_frames_remuxes_through_mp4mux() {
        let source = demux(H264_BFRAMES_MP4);
        assert_eq!(source.len(), 24);
        let dts: Vec<u64> = source.iter().map(|s| s.2).collect();
        assert!(
            dts[0] == dts[2] && dts[2] < dts[3],
            "the demuxer clamps the first two decode times: {dts:?}"
        );

        let file = remux(&source).expect("the remux is written");
        let (written, stored) = (file_times(&file), file_times(H264_BFRAMES_MP4));
        assert_eq!(written, stored, "decoded and presented as the source is");
        assert!(written.windows(2).all(|w| w[0].1 < w[1].1), "{written:?}");
        assert!(written[0].1 < 0 && written[2].1 == 0, "{written:?}");
        // Read back, every buffer has the times the source's had.
        let times = |samples: &[Sample]| -> Vec<(u64, u64)> {
            samples.iter().map(|s| (s.1, s.2)).collect()
        };
        assert_eq!(times(&demux(&file)), times(&source));
    }

    /// A file `Mp4Mux` wrote with B-frames, read back, is written again
    /// (#716): its first frame is shown a frame after it is decoded, so its
    /// first two samples demux at a DTS of zero.
    #[test]
    fn a_b_frame_mp4_mp4mux_wrote_remuxes_through_it() {
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::h264()).unwrap();
        let sps = [0x67, 0x42, 0x00, 0x1f];
        let track = mux
            .add_video_track(Mp4VideoTrackConfig::h264(64, 64, &sps, &[0x68, 0xce]))
            .unwrap();
        // I P B B P B B, 40 ms a frame, each shown a frame after it is
        // decoded.
        for (n, shown) in [0u64, 3, 1, 2, 6, 4, 5].into_iter().enumerate() {
            let unit = [0, 0, 0, 2, if n == 0 { 0x65 } else { 0x41 }, n as u8];
            let (pts, dts) = ((shown + 1) * 40, n as u64 * 40);
            let ms = ClockTime::from_millis;
            mux.write_video_sample(track, &unit, ms(pts), ms(dts), ms(40), n == 0)
                .unwrap();
        }
        let first = mux.finish().unwrap().into_inner();
        let source = demux(&first);
        assert_eq!((source[0].2, source[1].2), (0, 0), "clamped at zero");

        let file = remux(&source).expect("the remux is written");
        assert_eq!(file_times(&file), file_times(&first));
        assert_eq!(file_times(&file)[0], (0, -40_000_000));
    }

    /// An x264 MP4 with B-frames remuxes through `FMp4Mux` (#886). Its
    /// first three samples demux at DTS zero, the two decoded before it
    /// clamped there; the fragmented muxer closed the first two at a
    /// duration of zero, their decode times tied. It now decodes them back
    /// from the first that advances, as `Mp4Mux` does (#716), and moves the
    /// track's media timeline on by the earliest, which is before zero, with
    /// an edit list taking it back off: the decode times it writes rise
    /// from zero, no sample lasts nothing, and the fragments read back with
    /// every frame at its own presentation time. The `mp4` crate reads the
    /// boxes, so the check is not the tree reading itself.
    #[test]
    fn an_x264_mp4_with_b_frames_remuxes_through_fmp4mux() {
        use parallax::element::{Demuxer, Muxer, MuxerInput, PadId};
        use parallax::elements::{FMp4Demux, FMp4Mux};

        let len = H264_BFRAMES_MP4.len() as u64;
        let mut demux = Mp4Demux::new(Cursor::new(H264_BFRAMES_MP4.to_vec()), len).unwrap();
        let track = demux.video_track_id().expect("a video track");
        let mut mux = FMp4Mux::new().with_video();
        let (mut source, mut stream) = (Vec::new(), Vec::new());
        while let Some(s) = demux.read_sample(track).unwrap() {
            source.push((s.pts_ns, s.dts_ns));
            let out = mux.mux(MuxerInput::new(PadId(0), s.buffer));
            if let Some(out) = out.expect("FMp4Mux takes what Mp4Demux reads") {
                stream.extend_from_slice(out.as_bytes());
            }
        }
        while let Some(out) = mux.flush().unwrap() {
            stream.extend_from_slice(out.as_bytes());
        }
        assert_eq!(source.len(), 24);
        assert!(
            source[0].1 == source[2].1 && source[2].1 < source[3].1,
            "the demuxer clamps the first two decode times: {source:?}"
        );
        // FMP4_FROM_MP4_KEEP=<file> keeps the stream, for ffprobe.
        if let Some(keep) = std::env::var_os("FMP4_FROM_MP4_KEEP") {
            std::fs::write(keep, &stream).unwrap();
        }

        let reader = mp4::Mp4Reader::read_header(Cursor::new(&stream), stream.len() as u64)
            .expect("the mp4 crate reads the fragments");
        // Each sample's decode time as the fragments write it: its tfdt plus
        // the durations before it in its run.
        let (mut decode, mut durations) = (Vec::new(), Vec::new());
        for traf in reader.moofs.iter().flat_map(|moof| &moof.trafs) {
            let mut at = traf.tfdt.as_ref().expect("a tfdt").base_media_decode_time;
            for &duration in &traf.trun.as_ref().expect("a trun").sample_durations {
                decode.push(at);
                durations.push(duration);
                at += u64::from(duration);
            }
        }
        assert_eq!(decode.len(), source.len());
        assert!(durations.iter().all(|&d| d > 0), "{durations:?}");
        assert_eq!(decode[0], 0, "{decode:?}");
        assert!(decode.windows(2).all(|w| w[0] < w[1]), "{decode:?}");
        // The two frames decoded before zero (512 of the source's 12288
        // ticks a second each, 3750 at 90 kHz), taken back off by the edit.
        let edit = reader.moov.traks[0]
            .edts
            .as_ref()
            .and_then(|e| e.elst.as_ref());
        let edit = edit.expect("an edit list");
        let entries: Vec<(u64, i64)> = edit
            .entries
            .iter()
            .map(|e| (e.segment_duration, e.media_time as i64))
            .collect();
        assert_eq!(entries, [(0, 7500)]);

        let mut demux = FMp4Demux::new();
        let mut back: Vec<_> = demux.push(&stream).expect("demux").0.into_iter().collect();
        back.extend(Demuxer::flush(&mut demux).expect("flush").0);
        let back: Vec<(u64, u64)> = back
            .iter()
            .map(|(_, b)| (b.metadata().pts.nanos(), b.metadata().dts.nanos()))
            .collect();
        assert_eq!(back, source, "every frame read back at the source's times");
    }

    /// The issue's own graph (#716): `Mp4DemuxSource` into `Mp4FileSink`,
    /// which ended the run at the second sample.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_x264_mp4_with_b_frames_remuxes_through_mp4filesink() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("remux.mp4");
        let mut pipeline = Pipeline::new();
        let len = H264_BFRAMES_MP4.len() as u64;
        let demux = Mp4Demux::new(Cursor::new(H264_BFRAMES_MP4.to_vec()), len).unwrap();
        let demux = pipeline.add_demuxer("mp4demux", Mp4DemuxSource::video_only(demux));
        let sink = Mp4FileSink::new(&path, Mp4FileSinkConfig::new()).unwrap();
        let sink = pipeline.add_sink("mp4filesink", sink);
        pipeline.link_pads(demux, "video", sink, "sink").unwrap();
        pipeline.run().await.expect("the remux runs to its end");

        let file = std::fs::read(&path).unwrap();
        assert_eq!(file_times(&file), file_times(H264_BFRAMES_MP4));
    }
}

// ============================================================================
// Matroska to MP4 (#650)
// ============================================================================

#[cfg(all(feature = "mp4-demux", feature = "mkv-demux"))]
mod mkv_to_mp4_tests {
    use std::io::Cursor;

    use parallax::element::{Demuxer, DemuxerProduce};
    use parallax::elements::demux::{MkvDemux, Mp4Demux};
    use parallax::elements::mux::{
        Mp4AudioTrackConfig, Mp4FileSink, Mp4FileSinkConfig, Mp4Mux, Mp4MuxConfig,
        Mp4VideoTrackConfig,
    };
    use parallax::format::MediaFormat;
    use parallax::metadata::Metadata;
    use parallax::pipeline::Pipeline;

    /// x264 with B-frames, made by `fixtures/make_h264_bframes.sh`.
    const H264_BFRAMES_MKV: &[u8] = include_bytes!("fixtures/tiny_h264_bframes.mkv");
    const H264_AAC_MKV: &[u8] = include_bytes!("fixtures/tiny_h264_aac.mkv");
    const VP9_OPUS_WEBM: &[u8] = include_bytes!("fixtures/tiny_vp9_opus.webm");

    /// The bytes and metadata of every buffer `MkvDemux` gives for `file`,
    /// in order: copied, as holding the buffers would hold its arena.
    fn demux_all(file: &[u8]) -> Vec<(Vec<u8>, Metadata)> {
        let mut demux = MkvDemux::new(Cursor::new(file.to_vec())).expect("the file opens");
        let mut out = Vec::new();
        loop {
            match demux.produce().expect("produce") {
                DemuxerProduce::Routed(routed) => out.extend(
                    routed
                        .into_iter()
                        .map(|(_, b)| (b.as_bytes().to_vec(), b.metadata().clone())),
                ),
                DemuxerProduce::Eos => return out,
                DemuxerProduce::WouldBlock => panic!("MkvDemux never blocks"),
            }
        }
    }

    /// `(pts, dts)` in nanoseconds of every sample of the MP4's video or
    /// audio track, in decode order.
    fn mp4_times(bytes: Vec<u8>, video: bool) -> Vec<(u64, u64)> {
        let len = bytes.len() as u64;
        let mut demux = Mp4Demux::new(Cursor::new(bytes), len).expect("a readable MP4");
        let track = if video {
            demux.video_track_id()
        } else {
            demux.audio_track_id()
        }
        .expect("the track");
        let mut out = Vec::new();
        while let Some(sample) = demux.read_sample(track).unwrap() {
            out.push((sample.pts_ns, sample.dts_ns));
        }
        out
    }

    /// An x264 stream with B-frames remuxes from Matroska to MP4 (#650).
    /// Matroska states no decode times; the muxer gives them from the
    /// reorder depth the SPS states (2), as ffmpeg does, and every frame is
    /// presented at its own time. It ended the run at the first B-frame:
    /// "decode time went back". Then, with no edit list, it presented every
    /// frame two frames late (review 1105).
    #[tokio::test(flavor = "multi_thread")]
    async fn a_matroska_stream_with_b_frames_remuxes_to_mp4() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("remux.mp4");
        let mut pipeline = Pipeline::new();
        let demux = MkvDemux::new(Cursor::new(H264_BFRAMES_MKV.to_vec())).unwrap();
        let demux = pipeline.add_demuxer("mkvdemux", demux);
        let sink = Mp4FileSink::new(&path, Mp4FileSinkConfig::new()).unwrap();
        let sink = pipeline.add_sink("mp4filesink", sink);
        pipeline.link_pads(demux, "video", sink, "sink").unwrap();
        pipeline.run().await.expect("the remux runs to its end");

        let mkv: Vec<(u64, u64)> = demux_all(H264_BFRAMES_MKV)
            .iter()
            .map(|(_, m)| (m.pts.nanos(), m.duration.nanos()))
            .collect();
        let mp4 = mp4_times(std::fs::read(&path).unwrap(), true);
        assert_eq!((mkv.len(), mp4.len()), (24, 24));
        assert!(
            mkv.windows(2).any(|w| w[1].0 < w[0].0),
            "the fixture reorders"
        );
        // The decode times never run back, and advance once past the two
        // frames decoded before the first is shown, which the demuxer clamps
        // at zero (`sample_times_ns`).
        assert!(mp4.windows(2).all(|w| w[0].1 <= w[1].1), "{mp4:?}");
        assert!(mp4[2..].windows(2).all(|w| w[0].1 < w[1].1), "{mp4:?}");
        assert!(mp4.iter().all(|(pts, dts)| dts <= pts), "{mp4:?}");
        // The edit list takes the decode delay away: every frame is
        // presented when the Matroska file shows it.
        let presented: Vec<u64> = mp4.iter().map(|(pts, _)| *pts).collect();
        let stored: Vec<u64> = mkv.iter().map(|(pts, _)| *pts).collect();
        assert_eq!(presented, stored);
    }

    /// Matroska tracks that do not reorder still mux to MP4 now that the
    /// demuxer states no DTS (#650): `Mp4Mux` decodes a sample that states
    /// none at its PTS on a track it cannot derive decode times for — VP9
    /// and AAC here — so a caller that hands it `Metadata::dts` as it comes
    /// is not refused.
    #[test]
    fn matroska_tracks_that_do_not_reorder_still_mux_to_mp4() {
        let video = |(_, m): &(Vec<u8>, Metadata)| matches!(m.format, Some(MediaFormat::Video(_)));
        let audio = |(_, m): &(Vec<u8>, Metadata)| matches!(m.format, Some(MediaFormat::Audio(_)));

        let vp9: Vec<_> = demux_all(VP9_OPUS_WEBM).into_iter().filter(video).collect();
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::vp9()).unwrap();
        let track = mux
            .add_video_track(Mp4VideoTrackConfig::vp9(64, 64))
            .unwrap();
        for (bytes, m) in &vp9 {
            mux.write_video_sample(track, bytes, m.pts, m.dts, m.duration, m.is_keyframe())
                .unwrap();
        }
        let file = mux.finish().unwrap().into_inner();
        let presented: Vec<u64> = mp4_times(file, true).iter().map(|(pts, _)| *pts).collect();
        let first = vp9[0].1.pts.nanos();
        let stored: Vec<u64> = vp9.iter().map(|(_, m)| m.pts.nanos() - first).collect();
        assert!(stored.len() > 5);
        assert_eq!(presented, stored, "VP9");

        let demux = MkvDemux::new(Cursor::new(H264_AAC_MKV.to_vec())).unwrap();
        let info = demux.audio_track().unwrap().audio_info.clone().unwrap();
        let aac: Vec<_> = demux_all(H264_AAC_MKV).into_iter().filter(audio).collect();
        let mut mux = Mp4Mux::new(Cursor::new(Vec::new()), Mp4MuxConfig::default()).unwrap();
        let channels = info.channels as u8;
        let track = mux
            .add_audio_track(Mp4AudioTrackConfig::aac(info.sample_rate, channels))
            .unwrap();
        for (bytes, m) in &aac {
            mux.write_sample(track, bytes, m.pts, m.dts, m.duration, true)
                .unwrap();
        }
        let file = mux.finish().unwrap().into_inner();
        let presented = mp4_times(file, false);
        assert!(aac.len() > 5);
        assert_eq!(presented.len(), aac.len());
        let first = aac[0].1.pts.nanos();
        for ((pts, _), (_, m)) in presented.iter().zip(&aac) {
            // A 44.1 kHz tick is 22.7 µs.
            let stored = m.pts.nanos() - first;
            assert!(
                pts.abs_diff(stored) < 25_000,
                "AAC at {stored} ns written at {pts}"
            );
        }
    }
}
