//! MP4 `tx3g` subtitles (#327).
//!
//! The fixture is `tiny_h264_aac.mkv` remuxed to MP4 with a two-cue SRT
//! encoded as `mov_text` (ffmpeg's name for `tx3g`):
//!
//! ```text
//! 00:00:00,200 --> 00:00:00,900   First line
//! 00:00:01,100 --> 00:00:01,800   Second <i>line</i> / of two
//! ```
//!
//! ffmpeg turns the italics into a style box after the text and writes an
//! empty sample for each gap between cues — both of which have to go.

#![cfg(feature = "mp4-demux")]

use std::io::Cursor;

use parallax::clock::ClockTime;
use parallax::element::{Demuxer, DemuxerProduce, PadId};
use parallax::elements::demux::{Mp4Demux, Mp4DemuxSource, Mp4TrackType};
use parallax::format::{MediaFormat, TextCodec};
use parallax::metadata::Metadata;

const FILE: &[u8] = include_bytes!("fixtures/tiny_h264_aac_tx3g.mp4");

fn open() -> Mp4DemuxSource<Cursor<Vec<u8>>> {
    let demux = Mp4Demux::new(Cursor::new(FILE.to_vec()), FILE.len() as u64).expect("it parses");
    Mp4DemuxSource::new(demux)
}

fn subtitle_track() -> u32 {
    let demux = Mp4Demux::new(Cursor::new(FILE.to_vec()), FILE.len() as u64).unwrap();
    let ids: Vec<u32> = demux.subtitle_track_ids().collect();
    assert_eq!(ids.len(), 1, "the fixture has one text track");
    assert_eq!(
        demux.track(ids[0]).unwrap().track_type,
        Mp4TrackType::Subtitle
    );
    ids[0]
}

/// Everything the source routes, by pad.
fn drain(mut source: Mp4DemuxSource<Cursor<Vec<u8>>>) -> Vec<(u32, Metadata, Vec<u8>)> {
    let mut out = Vec::new();
    for _ in 0..4096 {
        match source.produce().expect("it produces") {
            DemuxerProduce::Routed(routed) => {
                for (pad, buffer) in routed.0 {
                    out.push((pad.0, buffer.metadata().clone(), buffer.as_bytes().to_vec()));
                }
            }
            DemuxerProduce::Eos => return out,
            DemuxerProduce::WouldBlock => continue,
        }
    }
    panic!("the file never ended");
}

#[test]
fn subtitles_are_off_until_asked_for() {
    let source = open();
    assert!(source.outputs().iter().all(|(pad, _)| pad.0 != 2));
    assert!(drain(source).iter().all(|(pad, ..)| *pad != 2));

    let source = open().with_subtitle_track(Some(subtitle_track())).unwrap();
    let (_, caps) = source
        .outputs()
        .iter()
        .find(|(pad, _)| pad.0 == 2)
        .expect("the pad exists once a track is routed");
    assert_eq!(caps.formats(), [MediaFormat::Text(TextCodec::Utf8)]);
    assert_eq!(source.pad_name(PadId(2)), "subtitle");

    // And off again.
    let source = source.with_subtitle_track(None).unwrap();
    assert!(source.outputs().iter().all(|(pad, _)| pad.0 != 2));
}

#[test]
fn a_cue_arrives_as_its_text_with_the_samples_timing() {
    let source = open().with_subtitle_track(Some(subtitle_track())).unwrap();
    let routed = drain(source);

    // Picture and sound still come out beside the cues.
    assert_eq!(routed.iter().filter(|(pad, ..)| *pad == 0).count(), 20);
    assert!(routed.iter().any(|(pad, ..)| *pad == 1));

    let cues: Vec<_> = routed.iter().filter(|(pad, ..)| *pad == 2).collect();
    assert_eq!(
        cues.len(),
        2,
        "two cues: the empty samples between them are not cues"
    );

    let (_, meta, text) = cues[0];
    assert_eq!(std::str::from_utf8(text).unwrap(), "First line");
    assert_eq!(meta.pts, ClockTime::from_millis(200));
    assert_eq!(meta.duration, ClockTime::from_millis(700));
    assert_eq!(meta.format, Some(MediaFormat::Text(TextCodec::Utf8)));

    // The text alone: no length prefix in front, no style box behind.
    let (_, meta, text) = cues[1];
    assert_eq!(std::str::from_utf8(text).unwrap(), "Second line\nof two");
    assert_eq!(meta.pts, ClockTime::from_millis(1_100));
    assert_eq!(meta.duration, ClockTime::from_millis(700));
}

#[test]
fn a_track_that_is_not_text_is_refused() {
    let demux = Mp4Demux::new(Cursor::new(FILE.to_vec()), FILE.len() as u64).unwrap();
    let video = demux.video_track_id().unwrap();
    let refused = Mp4DemuxSource::new(demux).with_subtitle_track(Some(video));
    assert!(refused.is_err(), "the video track is not a subtitle track");
    assert!(open().with_subtitle_track(Some(999)).is_err());
}

/// Choosing the picture and the sound again after a subtitle was routed
/// keeps the subtitle — and every pad still gets its own track's samples,
/// whichever order the tracks were chosen in.
#[test]
fn choosing_the_other_tracks_again_keeps_each_pad_on_its_track() {
    let by_pad = |source: Mp4DemuxSource<Cursor<Vec<u8>>>| {
        let mut pads: Vec<(u32, usize, Vec<MediaFormat>)> = Vec::new();
        for (pad, metadata, _) in drain(source) {
            let format = metadata
                .format
                .clone()
                .expect("every sample says what it is");
            match pads.iter_mut().find(|(p, ..)| *p == pad) {
                Some((_, count, formats)) => {
                    *count += 1;
                    if !formats.contains(&format) {
                        formats.push(format);
                    }
                }
                None => pads.push((pad, 1, vec![format])),
            }
        }
        pads.sort_by_key(|(pad, ..)| *pad);
        pads
    };

    let plain = by_pad(open().with_subtitle_track(Some(subtitle_track())).unwrap());
    let again = by_pad(
        open()
            .with_subtitle_track(Some(subtitle_track()))
            .unwrap()
            .with_tracks(None, None)
            .unwrap(),
    );
    assert_eq!(again, plain, "the same samples on the same pads");

    assert_eq!(again.len(), 3);
    for (pad, count, formats) in &again {
        assert!(*count > 0);
        assert_eq!(formats.len(), 1, "pad {pad} carried {formats:?}");
        match pad {
            0 => assert!(matches!(formats[0], MediaFormat::Video(_)), "{formats:?}"),
            1 => assert!(matches!(formats[0], MediaFormat::Audio(_)), "{formats:?}"),
            _ => assert_eq!(formats[0], MediaFormat::Text(TextCodec::Utf8)),
        }
    }
}
