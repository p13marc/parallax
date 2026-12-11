//! Chapters (#327): Matroska's `Chapters` and MP4's `chpl`, read as one list.
//!
//! Both fixtures are `tiny_h264_aac.mkv` remuxed with the same ffmetadata
//! file: `Opening` at 0, `The middle` at 0.6 s, `Ending` at 1.4 s.

#![cfg(all(feature = "mp4-demux", feature = "mkv-demux"))]

use std::io::Cursor;

use parallax::clock::ClockTime;
use parallax::elements::NullSink;
use parallax::elements::demux::{Chapter, MkvDemux, Mp4Demux, Mp4DemuxSource};
use parallax::pipeline::Pipeline;
use parallax::pipeline::bus::MessageKind;

const MKV: &[u8] = include_bytes!("fixtures/tiny_h264_aac_chapters.mkv");
const MP4: &[u8] = include_bytes!("fixtures/tiny_h264_aac_chapters.mp4");
const PLAIN_MKV: &[u8] = include_bytes!("fixtures/tiny_h264_aac.mkv");
const PLAIN_MP4: &[u8] = include_bytes!("fixtures/tiny_h264_aac_tx3g.mp4");

fn expected() -> Vec<Chapter> {
    [(0, "Opening"), (600, "The middle"), (1_400, "Ending")]
        .into_iter()
        .map(|(ms, title)| Chapter {
            start: ClockTime::from_millis(ms),
            title: title.into(),
        })
        .collect()
}

fn mp4(data: &[u8]) -> Mp4Demux<Cursor<Vec<u8>>> {
    Mp4Demux::new(Cursor::new(data.to_vec()), data.len() as u64).expect("it parses")
}

#[test]
fn both_containers_read_the_same_chapters() {
    let mkv = MkvDemux::new(Cursor::new(MKV.to_vec())).expect("it parses");
    assert_eq!(mkv.chapters(), expected());
    assert_eq!(mp4(MP4).chapters(), expected());
}

#[test]
fn a_file_without_chapters_has_none() {
    let mkv = MkvDemux::new(Cursor::new(PLAIN_MKV.to_vec())).unwrap();
    assert!(mkv.chapters().is_empty());
    assert!(mp4(PLAIN_MP4).chapters().is_empty());
}

/// The chapter list still leaves the MP4 playable: ffmpeg also writes it as
/// a text track, which is neither offered as subtitles nor routed.
#[test]
fn the_mp4_chapter_track_is_not_a_subtitle_track() {
    assert_eq!(mp4(MP4).subtitle_track_ids().count(), 0);
}

/// What the bus was told while a pipeline ran `demuxer`'s video to nothing.
async fn chapters_on_the_bus<D>(demuxer: D) -> Vec<Vec<Chapter>>
where
    D: parallax::element::Demuxer + Send + 'static,
{
    let mut pipeline = Pipeline::new();
    let node = pipeline.add_demuxer("demux", demuxer);
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link_pads(node, "video", sink, "sink").unwrap();
    let mut told = Vec::new();
    pipeline
        .run_with_bus(|message| {
            if let MessageKind::Chapters { chapters } = &message.kind {
                told.push(chapters.clone());
            }
            true
        })
        .await
        .expect("it runs to its end");
    told
}

#[tokio::test]
async fn a_demuxer_tells_the_bus_its_chapters_once() {
    let mkv = MkvDemux::new(Cursor::new(MKV.to_vec()))
        .unwrap()
        .video_only();
    assert_eq!(chapters_on_the_bus(mkv).await, [expected()]);

    let source = Mp4DemuxSource::video_only(mp4(MP4));
    assert_eq!(chapters_on_the_bus(source).await, [expected()]);

    // And a file with none says nothing.
    let plain = MkvDemux::new(Cursor::new(PLAIN_MKV.to_vec()))
        .unwrap()
        .video_only();
    assert!(chapters_on_the_bus(plain).await.is_empty());
}
