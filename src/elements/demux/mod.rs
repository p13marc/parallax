//! Demultiplexing elements.
//!
//! - [`StreamIdDemux`]: Demultiplex by stream ID
//! - `TsDemux`: MPEG Transport Stream demultiplexer (requires `mpeg-ts` feature)
//! - `Mp4Demux`: MP4/MOV container demultiplexer (requires `mp4-demux` feature)
//! - `MkvDemux`: Matroska/WebM container demultiplexer (requires `mkv-demux` feature)

pub use parallax_core::track::{Chapter, TrackLabel};

/// Fold a [`TrackLabel`] into a [`TagList`](crate::pipeline::tags::TagList).
///
/// The bus's `StreamInfo` has no language or flag fields — it carries a
/// `TagList` and expects the vocabulary to live there, which is why these
/// keys exist.
pub fn track_tags(label: &TrackLabel) -> crate::pipeline::tags::TagList {
    use crate::pipeline::tags::{TagValue, tag_keys};
    let mut tags = crate::pipeline::tags::TagList::new();
    if let Some(language) = label.spoken_language() {
        tags.set(tag_keys::LANGUAGE_CODE, TagValue::String(language.into()));
    }
    if let Some(name) = &label.name {
        tags.set(tag_keys::TITLE, TagValue::String(name.clone()));
    }
    tags.set(tag_keys::TRACK_DEFAULT, TagValue::Bool(label.default));
    tags.set(tag_keys::TRACK_FORCED, TagValue::Bool(label.forced));
    tags
}

/// Build a bus stream collection from a container's tracks (#278).
///
/// Only the file demuxers report streams, so this compiles with them.
///
/// Shared by the file demuxers so a picker sees one vocabulary whichever
/// container it opened. `StreamInfo` has no "which one is playing" field, so
/// that rides `tag_keys::TRACK_SELECTED` — a collection that cannot say what
/// is selected is only half an answer.
#[cfg(any(feature = "mkv-demux", feature = "mp4-demux"))]
pub(crate) struct StreamReport {
    /// A stable identifier for the stream, unique within the container.
    pub id: String,
    /// Video, audio, subtitle or data.
    pub kind: crate::element::muxer::StreamType,
    /// Language, name and flags.
    pub label: TrackLabel,
    /// A one-line description of what it holds.
    pub caps: String,
    /// Whether this is the track the demuxer routed.
    pub selected: bool,
}

#[cfg(any(feature = "mkv-demux", feature = "mp4-demux"))]
impl StreamReport {
    fn into_stream_info(self) -> crate::pipeline::bus::StreamInfo {
        use crate::pipeline::tags::{TagValue, tag_keys};
        let mut tags = track_tags(&self.label);
        tags.set(tag_keys::TRACK_SELECTED, TagValue::Bool(self.selected));
        tags.set(tag_keys::CODEC, TagValue::String(self.caps.clone()));
        crate::pipeline::bus::StreamInfo {
            stream_id: self.id,
            stream_type: self.kind,
            tags,
            caps: Some(self.caps),
        }
    }
}

/// Post what a container holds, once.
///
/// Both messages, because they answer different questions: the collection is
/// "what tracks exist and which is playing", the tag list is "what is this
/// file". Neither had ever been posted by anything.
#[cfg(any(feature = "mkv-demux", feature = "mp4-demux"))]
pub(crate) fn post_streams(
    bus: &crate::pipeline::bus::BusHandle,
    container: &str,
    duration: crate::clock::ClockTime,
    reports: Vec<StreamReport>,
    chapters: &[Chapter],
) {
    use crate::pipeline::bus::MessageKind;
    use crate::pipeline::tags::{TagList, TagValue, tag_keys};

    let mut tags = TagList::new();
    tags.set(
        tag_keys::CONTAINER_FORMAT,
        TagValue::String(container.into()),
    );
    if duration.to_option().is_some() {
        tags.set(tag_keys::DURATION, TagValue::ClockTime(duration));
    }
    // The selected tracks' codecs, which is what a title bar wants.
    for report in reports.iter().filter(|r| r.selected) {
        let key = match report.kind {
            crate::element::muxer::StreamType::Video => tag_keys::VIDEO_CODEC,
            crate::element::muxer::StreamType::Audio => tag_keys::AUDIO_CODEC,
            _ => continue,
        };
        tags.set(key, TagValue::String(report.caps.clone()));
    }
    bus.post_tags(tags);

    // Only a file that has chapters says so (#327).
    if !chapters.is_empty() {
        bus.post(MessageKind::Chapters {
            chapters: chapters.to_vec(),
        });
    }
    bus.post(MessageKind::StreamCollection {
        streams: reports.into_iter().map(|r| r.into_stream_info()).collect(),
    });
}

mod streamid_demux;

#[cfg(feature = "mp4-demux")]
mod mp4;
#[cfg(feature = "mpeg-ts")]
mod mpegts;

#[cfg(feature = "mp4-demux")]
mod fmp4;

#[cfg(feature = "mkv-demux")]
mod mkv;

#[cfg(feature = "mkv-demux")]
mod mkv_cues;

pub use streamid_demux::{StreamIdDemux, StreamIdDemuxStats, StreamOutput};

#[cfg(feature = "mpeg-ts")]
pub use mpegts::PackedAudio;
#[cfg(feature = "mpeg-ts")]
pub use mpegts::{
    TS_PACKET_SIZE, TsByteIndex, TsDemux, TsDemuxElement, TsDemuxStats, TsElementaryStream,
    TsFrame, TsProgram, TsStreamType,
};

#[cfg(feature = "mp4-demux")]
pub use fmp4::{FMp4Demux, FMp4DemuxStats};
#[cfg(feature = "mp4-demux")]
pub use mp4::{
    Mp4AudioInfo, Mp4Codec, Mp4Demux, Mp4DemuxSource, Mp4DemuxStats, Mp4Sample, Mp4SeekPoint,
    Mp4Track, Mp4TrackType, Mp4VideoInfo,
};

#[cfg(feature = "mkv-demux")]
pub use mkv::{MkvAudioInfo, MkvCodec, MkvDemux, MkvTrack, MkvTrackType, MkvVideoInfo};
