//! AC-3 and E-AC-3 play from Matroska and MP4 (#311).
//!
//! `MkvDemux` recognised `A_AC3` and then declared no format for it, and the
//! player mapped only E-AC-3 to a decoder, so the most common audio track in
//! disc rips played as silence. MP4 did not recognise `ac-3`/`ec-3` at all —
//! the mp4 crate drops both — and would have opened the device at 44.1 kHz
//! for a 48 kHz stream. Each fixture is one second of a 440 Hz tone at
//! 48 kHz stereo beside 64x64 H.264; these tests demux it, decode it with the
//! decoder the player uses, and check the tone is there.

#![cfg(all(feature = "eac3", any(feature = "mkv-demux", feature = "mp4-demux")))]

use parallax::elements::{AudioDecoder, Eac3Decoder};
use parallax::format::SampleFormat;
use parallax::format::{AudioCodec, MediaFormat};

/// Decode `packets` and check they hold one second of a 440 Hz tone.
fn assert_tone(packets: &[Vec<u8>], what: &str) {
    assert!(!packets.is_empty(), "{what}: no audio packets");
    let mut decoder = Eac3Decoder::stereo(48_000).unwrap();
    let mut left = Vec::new();
    for packet in packets {
        let samples = decoder.decode(packet).unwrap();
        assert_eq!(samples.format, SampleFormat::S16Le);
        assert_eq!(samples.sample_rate, 48_000, "{what}");
        assert_eq!(samples.channels, 2, "{what}");
        left.extend(
            samples
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|frame| i16::from_le_bytes([frame[0], frame[1]])),
        );
    }
    // AC-3 frames are 1536 samples, so one second is 31.25 frames: allow the
    // encoder's padding either side.
    let seconds = left.len() as f64 / 48_000.0;
    assert!(
        (0.95..1.1).contains(&seconds),
        "{what}: {seconds:.3} s decoded, expected about 1"
    );
    let rms = (left.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / left.len() as f64).sqrt();
    assert!(
        rms > 1000.0,
        "{what}: decoded audio is silent (rms {rms:.0})"
    );
    // Zero crossings over the steady middle of the tone.
    let middle = &left[left.len() / 4..left.len() * 3 / 4];
    let crossings = middle
        .windows(2)
        .filter(|w| (w[0] < 0) != (w[1] < 0))
        .count();
    let hz = crossings as f64 / 2.0 / (middle.len() as f64 / 48_000.0);
    assert!(
        (430.0..450.0).contains(&hz),
        "{what}: {hz:.1} Hz, expected 440"
    );
}

#[cfg(feature = "mkv-demux")]
mod mkv {
    use super::*;
    use parallax::elements::demux::{MkvCodec, MkvDemux};
    use parallax::elements::{AppSink, Pulled};
    use parallax::pipeline::{Executor, Pipeline};
    use std::io::Cursor;

    const AC3_MKV: &[u8] = include_bytes!("fixtures/tiny_h264_ac3.mkv");

    #[test]
    fn the_track_is_ac3_at_48_khz_stereo() {
        let demux = MkvDemux::new(Cursor::new(AC3_MKV.to_vec())).unwrap();
        let audio = demux.audio_track().expect("the AC-3 track is selected");
        assert_eq!(audio.codec, MkvCodec::Ac3);
        let info = audio.audio_info.as_ref().unwrap();
        assert_eq!((info.sample_rate, info.channels), (48_000, 2));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn it_declares_a_format_and_decodes_to_the_tone() {
        let demux = MkvDemux::new(Cursor::new(AC3_MKV.to_vec())).unwrap();
        let mut pipeline = Pipeline::new();
        let video_sink = AppSink::with_max_buffers(64);
        let video = video_sink.handle();
        let audio_sink = AppSink::with_max_buffers(128);
        let audio = audio_sink.handle();
        let node = pipeline.add_demuxer("mkvdemux", demux);
        let vs = pipeline.add_async_sink("video_sink", video_sink);
        let as_ = pipeline.add_async_sink("audio_sink", audio_sink);
        pipeline.link_pads(node, "video", vs, "sink").unwrap();
        pipeline.link_pads(node, "audio", as_, "sink").unwrap();
        let handle = Executor::new().start(&mut pipeline).unwrap();

        let ((), packets) = tokio::join!(
            async { while let Pulled::Buffer(_) = video.pull_buffer().await {} },
            async {
                let mut packets = Vec::new();
                while let Pulled::Buffer(b) = audio.pull_buffer().await {
                    // Undeclared, a consumer that routes by format — the
                    // player's decoder choice, a zenoh publisher — cannot
                    // tell what this is.
                    assert_eq!(
                        b.metadata().format,
                        Some(MediaFormat::Audio(AudioCodec::Eac3))
                    );
                    packets.push(b.as_bytes().to_vec());
                }
                packets
            }
        );
        handle.wait().await.unwrap();
        assert_tone(&packets, "MKV AC-3");
    }
}

#[cfg(feature = "mp4-demux")]
mod mp4 {
    use super::*;
    use parallax::elements::demux::{Mp4Codec, Mp4Demux};
    use std::io::Cursor;

    const AC3_MP4: &[u8] = include_bytes!("fixtures/tiny_h264_ac3.mp4");
    const EAC3_MP4: &[u8] = include_bytes!("fixtures/tiny_h264_eac3.mp4");

    fn open(data: &[u8]) -> Mp4Demux<Cursor<Vec<u8>>> {
        Mp4Demux::new(Cursor::new(data.to_vec()), data.len() as u64).unwrap()
    }

    /// The rate is the regression: it came from AAC's esds fields, which an
    /// AC-3 entry does not have, and defaulted to 44.1 kHz.
    #[test]
    fn the_tracks_are_recognised_at_their_real_rate() {
        for (data, codec) in [(AC3_MP4, Mp4Codec::Ac3), (EAC3_MP4, Mp4Codec::Eac3)] {
            let demux = open(data);
            let id = demux.audio_track_id().expect("an audio track");
            let track = demux.track(id).unwrap();
            assert_eq!(track.codec, codec);
            assert!(track.codec.is_audio());
            let info = track.audio_info.as_ref().unwrap();
            assert_eq!((info.sample_rate, info.channels), (48_000, 2), "{codec}");
            // The video beside it is unaffected.
            let video = demux.track(demux.video_track_id().unwrap()).unwrap();
            assert_eq!(video.codec, Mp4Codec::H264);
        }
    }

    #[test]
    fn both_decode_to_the_tone() {
        for (data, what) in [(AC3_MP4, "MP4 AC-3"), (EAC3_MP4, "MP4 E-AC-3")] {
            let mut demux = open(data);
            let id = demux.audio_track_id().unwrap();
            let mut packets = Vec::new();
            while let Some(sample) = demux.read_sample(id).unwrap() {
                assert_eq!(
                    sample.buffer.metadata().format,
                    Some(MediaFormat::Audio(AudioCodec::Eac3)),
                    "{what}"
                );
                packets.push(sample.buffer.as_bytes().to_vec());
            }
            assert_tone(&packets, what);
        }
    }
}
