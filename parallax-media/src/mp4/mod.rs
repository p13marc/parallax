//! MP4/MOV container demuxer.
//!
//! This module provides an MP4 demuxer that extracts elementary streams
//! (video, audio) from MP4/MOV container files — and the one box the MP4
//! writers add to the `mp4` crate's `moov`, an edit list
//! ([`with_edit_lists`]).
//!
//! # Supported Codecs
//!
//! | Type | Codec | Notes |
//! |------|-------|-------|
//! | Video | H.264/AVC | Samples converted to Annex-B with in-band SPS/PPS on keyframes |
//! | Video | H.265/HEVC | Passes through in container (length-prefixed) form |
//! | Video | VP9 | WebM compatible |
//! | Video | AV1 | `av01` recovered by the stsd side-scan; samples are plain OBUs |
//! | Audio | AAC | Most common |
//! | Audio | Opus | `Opus`/`dOps` recovered by the stsd side-scan; raw Opus packets |
//! | Audio | AC-3 / E-AC-3 | `ac-3`/`ec-3` recovered by the stsd side-scan, rate and layout from `dac3`/`dec3`; raw syncframes |
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax_media::mp4::Mp4Demux;
//! use parallax_media::output::VecStore;
//! use std::fs::File;
//! use std::io::BufReader;
//!
//! let file = File::open("video.mp4")?;
//! let size = file.metadata()?.len();
//! let reader = BufReader::new(file);
//! // The second parameter is where the samples go: the heap here, the
//! // engine's arena store in a pipeline.
//! let mut demux: Mp4Demux<_, VecStore> = Mp4Demux::new(reader, size)?;
//!
//! // Get track information
//! for track in demux.tracks() {
//!     println!("Track {}: {:?}", track.id, track.codec);
//! }
//!
//! // Read samples
//! while let Some(sample) = demux.read_sample(track_id)? {
//!     // Process sample.data, sample.pts, sample.dts, etc.
//! }
//! ```

mod edit_list;
mod extra;
mod samples;
mod tx3g;

pub use self::edit_list::{TrackEdit, with_edit_lists};
pub use self::tx3g::{Tx3gText, tx3g_payload};

use crate::clock::ClockTime;
use crate::error::{Error, Result};
use crate::metadata::{BufferFlags, Metadata};
use crate::output::{UnitStore, VecStore};
use crate::seek::SeekSnap;

use self::extra::{PatchedReader, SharedReader, config_first_patches};
use self::samples::{Listed, Located, SampleCursor};
use mp4::{MediaType, Mp4Reader, TrackType};
use std::io::{Read, Seek};

// ============================================================================
// Codec Types
// ============================================================================

/// MP4 codec type classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mp4Codec {
    /// H.264/AVC video.
    H264,
    /// H.265/HEVC video.
    H265,
    /// VP9 video.
    Vp9,
    /// AV1 video (`av01` sample entry, recovered by the stsd scan — the
    /// mp4 crate itself does not model it).
    Av1,
    /// AAC audio.
    Aac,
    /// Opus audio (`Opus` sample entry, recovered by the stsd scan).
    Opus,
    /// AC-3 / Dolby Digital (`ac-3` sample entry, recovered by the stsd
    /// scan, #311).
    Ac3,
    /// E-AC-3 / Dolby Digital Plus (`ec-3` sample entry, recovered by the
    /// stsd scan).
    Eac3,
    /// 3GPP timed text (`tx3g`, what ffmpeg calls `mov_text`).
    Ttxt,
    /// Unknown codec.
    Unknown,
}

/// What one step through a track's samples came to.
enum Step<U> {
    Sample(Mp4Sample<U>),
    /// A text sample with no text: nothing to hand on, and not the end.
    Empty,
    End,
}

impl Mp4Codec {
    /// What a track of this codec carries, as a pad declares it (#481).
    ///
    /// `None` for a codec parallax has no variant for.
    pub fn media_format(&self) -> Option<crate::format::MediaFormat> {
        self.video_codec()
            .map(crate::format::MediaFormat::Video)
            .or_else(|| self.audio_codec().map(crate::format::MediaFormat::Audio))
            // A `tx3g` sample leaves this reader as its text alone.
            .or_else(|| {
                (*self == Mp4Codec::Ttxt).then_some(crate::format::MediaFormat::Text(
                    crate::format::TextCodec::Utf8,
                ))
            })
    }

    /// The pipeline's video codec for this track, if it is video (#238).
    ///
    /// `None` for audio, subtitles, and codecs parallax has no variant for —
    /// an undeclared format beats a mislabelled one.
    fn video_codec(&self) -> Option<crate::format::VideoCodec> {
        use crate::format::VideoCodec;
        Some(match self {
            Self::H264 => VideoCodec::H264,
            Self::H265 => VideoCodec::H265,
            Self::Vp9 => VideoCodec::Vp9,
            Self::Av1 => VideoCodec::Av1,
            _ => return None,
        })
    }

    /// The pipeline's audio codec for this track, if it is audio (#238).
    fn audio_codec(&self) -> Option<crate::format::AudioCodec> {
        use crate::format::AudioCodec;
        Some(match self {
            Self::Aac => AudioCodec::Aac,
            Self::Opus => AudioCodec::Opus,
            // `AudioCodec::Eac3` covers plain AC-3 as well: one decoder takes
            // both bitstreams.
            Self::Ac3 | Self::Eac3 => AudioCodec::Eac3,
            _ => return None,
        })
    }

    /// Returns true if this is a video codec.
    pub fn is_video(&self) -> bool {
        matches!(
            self,
            Mp4Codec::H264 | Mp4Codec::H265 | Mp4Codec::Vp9 | Mp4Codec::Av1
        )
    }

    /// Returns true if this is an audio codec.
    pub fn is_audio(&self) -> bool {
        matches!(
            self,
            Mp4Codec::Aac | Mp4Codec::Opus | Mp4Codec::Ac3 | Mp4Codec::Eac3
        )
    }

    /// Returns true if this is a subtitle codec.
    pub fn is_subtitle(&self) -> bool {
        matches!(self, Mp4Codec::Ttxt)
    }
}

impl std::fmt::Display for Mp4Codec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Mp4Codec::H264 => write!(f, "H.264/AVC"),
            Mp4Codec::H265 => write!(f, "H.265/HEVC"),
            Mp4Codec::Vp9 => write!(f, "VP9"),
            Mp4Codec::Av1 => write!(f, "AV1"),
            Mp4Codec::Aac => write!(f, "AAC"),
            Mp4Codec::Opus => write!(f, "Opus"),
            Mp4Codec::Ac3 => write!(f, "AC-3"),
            Mp4Codec::Eac3 => write!(f, "E-AC-3"),
            Mp4Codec::Ttxt => write!(f, "TTXT"),
            Mp4Codec::Unknown => write!(f, "Unknown"),
        }
    }
}

impl From<MediaType> for Mp4Codec {
    fn from(mt: MediaType) -> Self {
        match mt {
            MediaType::H264 => Mp4Codec::H264,
            MediaType::H265 => Mp4Codec::H265,
            MediaType::VP9 => Mp4Codec::Vp9,
            MediaType::AAC => Mp4Codec::Aac,
            MediaType::TTXT => Mp4Codec::Ttxt,
        }
    }
}

// ============================================================================
// Track Information
// ============================================================================

/// What the container says about a track, beyond its codec (#278).
///
/// MP4 spreads this across three boxes and mp4-rs exposes one of them
/// directly: `mdhd`'s packed 5-bit-per-letter language code comes through
/// `track.language()`, while `hdlr`'s name — where several muxers write a
/// track title — and `tkhd`'s enabled flag are reachable only because
/// `mp4::Mp4Track::trak` is a public field. There is no forced flag in MP4 at
/// all, and `elng` (the BCP-47 extended language tag) is not modelled by the
/// crate; both are an honest `None`/`false` rather than something invented.
fn track_label(track: &mp4::Mp4Track) -> crate::track::TrackLabel {
    const TKHD_TRACK_ENABLED: u32 = 0x0000_0001;
    let hdlr = &track.trak.mdia.hdlr;
    // Muxers write "VideoHandler"/"SoundHandler"/"Core Media Video" here as a
    // matter of course; that is the tool talking about itself, not a title
    // anybody wants in a menu.
    let name = Some(hdlr.name.trim())
        .filter(|name| {
            !name.is_empty()
                && !name.ends_with("Handler")
                && !name.eq_ignore_ascii_case("core media video")
                && !name.eq_ignore_ascii_case("core media audio")
        })
        .map(str::to_string);

    crate::track::TrackLabel {
        language: Some(track.language().to_string()),
        name,
        // MP4 has no per-track default flag; `alternate_group` says which
        // tracks are alternatives to each other, not which one to pick.
        default: false,
        forced: false,
        enabled: track.trak.tkhd.flags & TKHD_TRACK_ENABLED != 0,
    }
}

/// Information about a track in the MP4 file.
#[derive(Debug, Clone)]
pub struct Mp4Track {
    /// Track ID (1-based).
    pub id: u32,
    /// Track type (video, audio, subtitle).
    pub track_type: Mp4TrackType,
    /// Codec used by this track.
    pub codec: Mp4Codec,
    /// Duration in nanoseconds.
    pub duration_ns: u64,
    /// Timescale (ticks per second).
    pub timescale: u32,
    /// Number of samples in this track.
    pub sample_count: u32,
    /// Video-specific information (if applicable).
    pub video_info: Option<Mp4VideoInfo>,
    /// Audio-specific information (if applicable).
    pub audio_info: Option<Mp4AudioInfo>,
    /// Language, name and flags — what a picker labels a row with (#278).
    pub label: crate::track::TrackLabel,
}

/// Track type classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mp4TrackType {
    /// Video track.
    Video,
    /// Audio track.
    Audio,
    /// Subtitle track.
    Subtitle,
    /// Unknown track type.
    Unknown,
}

impl From<TrackType> for Mp4TrackType {
    fn from(tt: TrackType) -> Self {
        match tt {
            TrackType::Video => Mp4TrackType::Video,
            TrackType::Audio => Mp4TrackType::Audio,
            TrackType::Subtitle => Mp4TrackType::Subtitle,
        }
    }
}

/// Video track information.
#[derive(Debug, Clone)]
pub struct Mp4VideoInfo {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Frame rate (frames per second), if available.
    pub frame_rate: Option<f64>,
    /// What the sample entry's `colr` box said (#265), if it carried one.
    pub color: Option<crate::format::ColorInfo>,
    /// Pixel aspect ratio (`pasp`) and rotation (`tkhd` matrix), #266.
    pub display: Option<crate::format::DisplayGeometry>,
    /// Bits per sample, when the sample entry says (#324): an AV1 track's
    /// `av1C` record, a VP9 track's `vpcC`.
    pub bit_depth: Option<u8>,
}

/// Audio track information.
///
/// For AAC tracks the esds `DecoderSpecificDescriptor` fields are lifted so a
/// decoder can be initialized from what the demuxer provides — the audio
/// equivalent of the avcC treatment H.264 tracks get.
#[derive(Debug, Clone)]
pub struct Mp4AudioInfo {
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Number of channels.
    pub channels: u16,
    /// AAC audio object type from the esds box (2 = AAC-LC), if present.
    pub object_type: Option<u8>,
    /// AAC sampling-frequency index from the esds box, if present.
    pub freq_index: Option<u8>,
    /// AAC channel configuration from the esds box, if present.
    pub channel_config: Option<u8>,
    /// The `AudioSpecificConfig` bytes an AAC decoder initializes from.
    ///
    /// Rebuilt from the three esds fields above (the mp4 crate parses the
    /// descriptor into fields rather than keeping the raw bytes), which is
    /// exact for the plain AAC family — object types 1–30 with a standard
    /// frequency index. An explicit-frequency stream (index 15) or an ASC
    /// with extension payloads (HE-AAC's SBR block) cannot be reconstructed
    /// from the parsed fields, so those stay `None`.
    pub audio_specific_config: Option<Vec<u8>>,
    /// Raw codec configuration for non-esds codecs — the `dOps` payload for
    /// Opus tracks (mirrors `MkvAudioInfo::codec_private`).
    pub codec_private: Option<Vec<u8>>,
}

impl Mp4AudioInfo {
    /// Build the 7-byte ADTS header for a raw AAC frame of `frame_len` bytes.
    ///
    /// `None` when the track carried no esds configuration, or when the frame
    /// is too large for the 13-bit ADTS length field. See
    /// [`Mp4Demux::with_adts_aac`] to have the demuxer prepend this to every
    /// AAC sample instead.
    pub fn adts_header(&self, frame_len: usize) -> Option<[u8; 7]> {
        Self::adts_header_from(
            self.object_type?,
            self.freq_index?,
            self.channel_config?,
            frame_len,
        )
    }

    /// [`adts_header`](Self::adts_header) from the bare esds fields — lets
    /// `read_sample` keep per-track Copy state instead of cloning the whole
    /// track (config Vecs included) per sample (#144).
    ///
    /// The header itself is [`codec::adts`](crate::codec::adts)'s, which owns
    /// both directions of the format since #342. It refuses what ADTS cannot
    /// say — the profile field is two bits, so object types past 4 (HE-AAC's
    /// 5 and 29 among them) have no header. This used to mask the object
    /// type into those two bits and write one anyway, labelling an SBR
    /// stream AAC Main.
    pub fn adts_header_from(
        object_type: u8,
        freq_index: u8,
        chan_conf: u8,
        frame_len: usize,
    ) -> Option<[u8; 7]> {
        crate::codec::adts::AdtsConfig {
            object_type,
            frequency_index: freq_index,
            channel_configuration: chan_conf,
        }
        .header(frame_len)
    }
}

/// Rebuild the two-byte `AudioSpecificConfig` from parsed esds fields.
///
/// Layout: 5 bits object type, 4 bits frequency index, 4 bits channel
/// configuration, 3 zero bits (frame length 1024, no core coder, no
/// extension). Only valid for object types 1–30 and frequency indices 0–14 —
/// the escape encodings need bytes the parsed fields no longer carry.
fn synthesize_asc(object_type: u8, freq_index: u8, chan_conf: u8) -> Option<Vec<u8>> {
    if object_type == 0 || object_type > 30 || freq_index > 14 || chan_conf > 15 {
        return None;
    }
    Some(vec![
        (object_type << 3) | (freq_index >> 1),
        ((freq_index & 1) << 7) | (chan_conf << 3),
    ])
}

// ============================================================================
// Seeking
// ============================================================================

/// Where a time-based seek landed.
///
/// Returned by [`Mp4Demux::seek_to_time`] and [`Mp4Demux::seek_all_to_time`].
/// The landing time is on a sync sample in the direction the caller's
/// [`SeekSnap`] chose: `Before` lands at or before the target (except when
/// the target precedes the track's first sync sample, where the first sync
/// sample is the earliest decodable position), `After` at or after it
/// (clamped back to the last sync sample past the end of the track), and
/// `Nearest` on whichever is closer in time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mp4SeekPoint {
    /// Track the seek was resolved on.
    pub track_id: u32,
    /// 1-based sample index the next [`Mp4Demux::read_sample`] will return.
    pub sample_index: u32,
    /// Start time of that sample in nanoseconds.
    pub time_ns: u64,
    /// Whether the landing sample is a sync sample (keyframe).
    pub is_sync: bool,
}

/// What a seek reads of a track: when each sample decodes, its composition
/// offset, and which samples are sync samples. Its `stbl` tables say, or,
/// for a track in fragments, the list of its samples (#551).
enum SeekTimes<'a> {
    Tables(&'a mp4::Mp4Track),
    Listed(&'a Listed),
}

impl SeekTimes<'_> {
    fn stts(track: &mp4::Mp4Track) -> impl Iterator<Item = (u32, u32)> + '_ {
        track
            .trak
            .mdia
            .minf
            .stbl
            .stts
            .entries
            .iter()
            .map(|e| (e.sample_count, e.sample_delta))
    }

    /// The last sample that decodes at or before `ticks`, clamped to the
    /// track's samples; `None` for none.
    fn at_time(&self, ticks: u64) -> Option<u32> {
        match self {
            Self::Tables(track) => stts_locate(Self::stts(track), ticks).map(|(sample, _)| sample),
            Self::Listed(listed) => listed.at_time(ticks),
        }
    }

    /// When sample `id` decodes.
    fn decode_time(&self, id: u32) -> Option<u64> {
        match self {
            Self::Tables(track) => stts_time_of(Self::stts(track), id),
            Self::Listed(listed) => listed.get(id).map(|s| s.start_time),
        }
    }

    /// Sample `id`'s composition offset: presentation − decode.
    fn composition(&self, id: u32) -> i64 {
        match self {
            Self::Tables(track) => ctts_offset_of(
                track
                    .trak
                    .mdia
                    .minf
                    .stbl
                    .ctts
                    .iter()
                    .flat_map(|c| c.entries.iter().map(|e| (e.sample_count, e.sample_offset))),
                id,
            ),
            Self::Listed(listed) => listed.get(id).map_or(0, |s| i64::from(s.rendering_offset)),
        }
    }

    /// The sync samples, as `stss` lists them; `None` when all are.
    fn sync(&self) -> Option<&[u32]> {
        match self {
            Self::Tables(track) => {
                (track.trak.mdia.minf.stbl.stss.as_ref()).map(|s| s.entries.as_slice())
            }
            Self::Listed(listed) => listed.sync(),
        }
    }
}

/// The list of every sample of each track in fragments (#551): a file with
/// an `mvex`. The `moov`'s own samples come first, by the track's tables;
/// then the fragments', as `scan_fragments` reads them. A track the `moov`
/// does not declare is not read.
fn fragment_lists<R: Read + Seek>(
    reader: &Mp4Reader<R>,
    file: &mut (impl Read + Seek),
    file_len: u64,
) -> std::collections::HashMap<u32, Listed> {
    // A fragment that does not say when it starts carries on from where
    // the tables end.
    let table_ends = reader
        .tracks()
        .iter()
        .map(|(id, track)| {
            let end = SeekTimes::stts(track)
                .map(|(count, delta)| u64::from(count) * u64::from(delta))
                .fold(0u64, u64::saturating_add);
            (*id, end)
        })
        .collect();
    let fragments = self::extra::scan_fragments(file, table_ends);
    // The tables' sample count is the file's word: a constant `stsz` sample
    // size has no table behind it, and a `stsc` run can claim billions of
    // samples a chunk. So the count reserves nothing a table does not hold,
    // and a sample the tables place past the end of the file ends the list.
    fragments
        .into_iter()
        .filter_map(|(id, fragmented)| {
            let track = reader.tracks().get(&id)?;
            let mut cursor = SampleCursor::default();
            let stsz = &track.trak.mdia.minf.stbl.stsz;
            let mut samples = Vec::with_capacity(stsz.sample_sizes.len() + fragmented.len());
            for n in 1..=stsz.sample_count {
                match cursor.locate(track, n) {
                    Ok(Some(at)) if at.offset.saturating_add(u64::from(at.size)) <= file_len => {
                        samples.push(at)
                    }
                    _ => break,
                }
            }
            samples.extend(fragmented.iter().map(|s| Located {
                offset: s.offset,
                size: s.size,
                start_time: s.decode,
                duration: s.duration,
                rendering_offset: s.composition,
                is_sync: s.sync,
            }));
            Some((id, Listed::new(samples)))
        })
        .collect()
}

/// Locate the last sample whose start time is at or before `target_ticks`.
///
/// `entries` are stts runs as `(sample_count, sample_delta)`. Returns the
/// 1-based sample index and its start time in ticks, clamped to the last
/// sample; `None` for a track with no samples.
fn stts_locate(
    entries: impl IntoIterator<Item = (u32, u32)>,
    target_ticks: u64,
) -> Option<(u32, u64)> {
    let mut index: u64 = 1;
    let mut time: u64 = 0;
    let mut last: Option<(u32, u64)> = None;
    for (count, delta) in entries {
        let (count, delta) = (count as u64, delta as u64);
        if count == 0 {
            continue;
        }
        let span = count * delta;
        if delta > 0 && target_ticks < time + span {
            let n = (target_ticks - time) / delta;
            return Some(((index + n) as u32, time + n * delta));
        }
        // Target lies beyond this run: remember the run's last sample.
        last = Some(((index + count - 1) as u32, time + span - delta));
        index += count;
        time += span;
    }
    last
}

/// Start time in ticks of a 1-based sample index, per the stts runs.
fn stts_time_of(entries: impl IntoIterator<Item = (u32, u32)>, sample: u32) -> Option<u64> {
    let mut index: u64 = 1;
    let mut time: u64 = 0;
    for (count, delta) in entries {
        let (count, delta) = (count as u64, delta as u64);
        if (sample as u64) < index + count {
            return Some(time + (sample as u64 - index) * delta);
        }
        index += count;
        time += count * delta;
    }
    None
}

/// Composition-time offset of a 1-based sample index, per the ctts runs.
///
/// `entries` are ctts runs as `(sample_count, sample_offset)`. Zero for a
/// track with no `ctts` box — no reordering, so composition time *is* decode
/// time.
///
/// This exists because the seek tables and the emitted timestamps are on
/// different clocks (#265). `stts_locate` and `stts_time_of` walk `stts`
/// only, which is **decode** time, while `read_sample` stamps
/// **composition** time (see `sample_times_ns`). So `Mp4SeekPoint.time_ns`
/// — which becomes the synthesized segment's `start`, the `SeekDone`
/// position, and the target every non-reference track is re-sought to —
/// has to add the ctts offset, or it is a DTS being compared against CTS
/// everywhere downstream. On any stream with B-frames that puts audio ahead
/// of video by the reorder delay, and leaves the first video frame above the
/// segment start where nothing would clip it.
///
/// Before #304, `read_sample` stamped the decode time as the PTS, so adding
/// this offset was what made a seek's landing disagree with the sample it
/// landed on.
fn ctts_offset_of(entries: impl IntoIterator<Item = (u32, i32)>, sample: u32) -> i64 {
    let mut index: u64 = 1;
    for (count, offset) in entries {
        let count = count as u64;
        if (sample as u64) < index + count {
            return offset as i64;
        }
        index += count;
    }
    0
}

/// A header's `duration` of `timescale` ticks in nanoseconds — zero, which
/// every reader takes as "not stated", for a zero timescale.
///
/// Not the `mp4` crate's `Mp4Track::duration()`/`Mp4Reader::duration()`:
/// they divide by the timescale unchecked and multiply the duration in a
/// `u64`, and both numbers are the file's to choose. A zero `mdhd` panicked
/// `Mp4Demux::new` — and every HLS init segment `FMp4Demux` reads goes
/// through it, so a remote server could (#550).
fn header_duration_ns(duration: u64, timescale: u32) -> u64 {
    (u128::from(duration) * 1_000_000_000)
        .checked_div(u128::from(timescale))
        .map_or(0, |ns| u64::try_from(ns).unwrap_or(u64::MAX))
}

/// Where a sample is ([`Mp4Demux::locate`]).
enum Whereabouts {
    File(Located),
    /// Past the track's last sample.
    End,
    /// Wherever the crate finds it: the tests' reference.
    #[cfg(test)]
    ByTheCrate,
}

/// A track's frames per second, as the crate's `Mp4Track::frame_rate()`
/// reckoned them — whole frames per second of the `mdhd` duration counted
/// in milliseconds — with its division by the timescale checked. `None`
/// when there is no duration to divide by.
fn header_frame_rate(samples: u32, duration: u64, timescale: u32) -> Option<f64> {
    let millis = header_duration_ns(duration, timescale) / 1_000_000;
    (millis > 0).then(|| (u64::from(samples) * 1000 / millis) as f64)
}

/// A sample's `(pts, dts)` in nanoseconds, or `None` for a zero timescale.
///
/// `mp4::Mp4Sample::start_time` is the sample's **decode** time — the crate
/// sums `stts` deltas for it — and `rendering_offset` is its `ctts` entry, so
/// composition time is their sum. `shift` is the track's edit-list shift
/// (`edit_shift_ticks`), taken off both so that the first frame shown is
/// presented at zero. `read_sample` computes them once, for both the
/// buffer's `Metadata` and the `Mp4Sample` it returns, so they cannot
/// disagree.
///
/// It used to be read the other way round (#304): `start_time` as the PTS and
/// `start_time - rendering_offset` as the DTS. A B-frame stream then reached
/// the decoder with monotonic decode times in decode order, a reordering
/// decoder (VA-API) carried them into display order, and every frame that
/// came out behind its predecessor was dropped as late — about half of them.
/// `Mp4Mux::write_sample` has always written the crate's meaning, so the two
/// ends of a round trip disagreed.
///
/// A time that comes out negative clamps to zero: the DTS of the first
/// frames of any reordered stream with an edit list, or the PTS of samples
/// an edit cuts off, which this demuxer does not discard.
///
/// So the first frames of an x264 file share a DTS of zero, and that is the
/// honest limit of an unsigned clock rather than an oversight: their decode
/// times really are before the presentation origin, which is what "the first
/// frame is shown at zero and something had to be decoded before it" means.
/// The two ways out both give up something worth more. Leaving the DTS
/// unshifted puts it *after* the PTS on every B frame, which is not a decode
/// time at all. Shifting both by less, so the DTS stays positive, hands the
/// reorder delay back to the PTS — the A/V offset the edit list is there to
/// remove. What the clamp keeps is what a consumer can actually lean on: the
/// DTS never runs backwards and never passes the PTS
/// (`under_an_edit_shift_the_dts_neither_runs_backwards_nor_passes_the_pts`).
/// A muxer that needs it *strictly* increasing has to rebuild what was
/// clamped. The engine's `Mp4Mux` does (#716): it holds the samples that
/// share the first decode time and decodes them back from the first that
/// advances, each its duration — the `stts` delta `sample_metadata` stamps
/// — before the next, which gives back the times clamped here.
pub fn sample_times_ns(
    start_time: u64,
    rendering_offset: i32,
    shift: i64,
    timescale: u32,
) -> Option<(u64, u64)> {
    if timescale == 0 {
        return None;
    }
    let to_ns = |ticks: i128| (ticks.max(0) as u128 * 1_000_000_000 / timescale as u128) as u64;
    let dts = start_time as i128 - shift as i128;
    Some((to_ns(dts + rendering_offset as i128), to_ns(dts)))
}

/// How far a track's composition timeline sits ahead of its presentation
/// timeline, in track ticks: presentation = composition − shift.
///
/// From the edit list (`edts/elst`), as `(segment_duration, media_time)`
/// pairs. A reordering encoder writes one: ffmpeg's x264 output sets the
/// first edit's `media_time` to the first frame's ctts offset, so that the
/// first frame shown is presented at zero. Ignoring it puts a correctly
/// composed B-frame stream (#304) one to three frames behind its audio.
/// Leading empty edits (`media_time` of -1) delay the presentation by their
/// duration, which is in the **movie** timescale.
///
/// Only the first media edit is honoured: a multi-segment edit list (cuts,
/// repeats) needs a timeline, not a shift.
fn edit_shift_ticks(
    entries: impl IntoIterator<Item = (u64, i64)>,
    track_timescale: u32,
    movie_timescale: u32,
) -> i64 {
    // Leading empty edits, in the movie timescale.
    let mut empty: u64 = 0;
    for (segment_duration, media_time) in entries {
        if media_time < 0 {
            empty = empty.saturating_add(segment_duration);
            continue;
        }
        let delay = (empty as u128 * track_timescale as u128)
            .checked_div(movie_timescale as u128)
            .unwrap_or(0) as i64;
        return media_time.saturating_sub(delay);
    }
    0
}

/// An `elst` entry's `media_time`, with an empty edit's -1 restored: mp4 0.14
/// reads both box versions as unsigned and widens them to `u64`.
fn elst_media_time(version: u8, raw: u64) -> i64 {
    if version == 1 {
        raw as i64
    } else {
        raw as u32 as i32 as i64
    }
}

/// A track's edit list as `(segment_duration, media_time)` pairs.
fn elst_entries(track: &mp4::Mp4Track) -> Vec<(u64, i64)> {
    let Some(elst) = track.trak.edts.as_ref().and_then(|e| e.elst.as_ref()) else {
        return Vec::new();
    };
    let version = elst.version;
    elst.entries
        .iter()
        .map(|e| (e.segment_duration, elst_media_time(version, e.media_time)))
        .collect()
}

/// A seek target, moved from the clock the pipeline speaks onto the one
/// `stts` is written in.
///
/// `read_sample` stamps presentation time: decode + ctts − shift
/// (`sample_times_ns`). The time-to-sample table knows decode time only, so a
/// target has to be taken back through the same arithmetic before
/// `stts_locate` can be asked about it — or the lookup answers a different
/// question from the one the landing is then reported on. `sync_ctts` is the
/// composition offset of the track's sync samples, which are the only samples
/// a seek lands on; the caller reads it off the first one.
///
/// For ffmpeg's x264 output the two terms cancel (the edit's media time *is*
/// the keyframes' ctts offset), which is why looking the target up as a
/// decode time appeared to work. They do not cancel on a track with no ctts
/// and an edit list — audio behind a leading empty edit was looked up that
/// edit's whole duration late, and audio is re-sought to the video's landing
/// on every seek, so it opened that far from the picture — nor on a B-frame
/// track with no edit list, where a target between a keyframe's decode time
/// and its presentation time landed on that keyframe and `SeekSnap::Before`
/// came back *after* the target.
fn seek_target_on_decode_clock(target_ticks: u64, shift: i64, sync_ctts: i64) -> u64 {
    (target_ticks as i128 + shift as i128 - sync_ctts as i128).max(0) as u64
}

/// Snap a 1-based sample index back to the nearest sync sample at or before
/// it. `sync_samples` is the sorted stss entry list; `None` means every
/// sample is a sync sample. A target before the first sync sample snaps
/// *forward* to it — there is nothing decodable earlier.
fn snap_to_sync(sync_samples: Option<&[u32]>, sample: u32) -> (u32, bool) {
    match sync_samples {
        None => (sample, true),
        Some([]) => (sample, false),
        Some(entries) => match entries.binary_search(&sample) {
            Ok(_) => (sample, true),
            Err(0) => (entries[0], true),
            Err(i) => (entries[i - 1], true),
        },
    }
}

/// Snap a 1-based sample index forward to the nearest sync sample at or
/// after it. A target past the last sync sample clamps *back* to it — there
/// is nothing decodable later.
fn snap_to_sync_after(sync_samples: Option<&[u32]>, sample: u32) -> (u32, bool) {
    match sync_samples {
        None => (sample, true),
        Some([]) => (sample, false),
        Some(entries) => match entries.binary_search(&sample) {
            Ok(_) => (sample, true),
            Err(i) if i < entries.len() => (entries[i], true),
            Err(_) => (*entries.last().expect("non-empty stss"), true),
        },
    }
}

// ============================================================================
// Sample
// ============================================================================

/// A sample (frame) extracted from an MP4 track.
///
/// `U` is what the demuxer's [`UnitStore`] makes of a sample: a `Buffer` in
/// the engine, a [`SharedUnit`](crate::output::SharedUnit) with the default
/// store.
#[derive(Debug)]
pub struct Mp4Sample<U> {
    /// The sample's bytes and metadata.
    pub buffer: U,
    /// Track ID this sample belongs to.
    pub track_id: u32,
    /// Presentation timestamp in nanoseconds.
    pub pts_ns: u64,
    /// Decode timestamp in nanoseconds (may differ from PTS for B-frames).
    pub dts_ns: u64,
    /// Duration of this sample in nanoseconds.
    pub duration_ns: u64,
    /// Whether this is a keyframe (sync sample).
    pub is_keyframe: bool,
    /// Sample index within the track.
    pub sample_index: u32,
}

// ============================================================================
// Statistics
// ============================================================================

/// Statistics for the MP4 demuxer.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct Mp4DemuxStats {
    /// Total samples read.
    pub samples_read: u64,
    /// Total bytes read.
    pub bytes_read: u64,
    /// Video samples read.
    pub video_samples: u64,
    /// Audio samples read.
    pub audio_samples: u64,
    /// Keyframes read.
    pub keyframes: u64,
}

// ============================================================================
// MP4 Demuxer
// ============================================================================

/// What the tables (or the crate) say of one sample, apart from its bytes.
struct SampleFacts {
    /// Decode time, in the track's ticks.
    start_time: u64,
    duration: u32,
    /// Presentation − decode.
    rendering_offset: i32,
    is_sync: bool,
    /// The sample's length in the file.
    len: usize,
}

/// The parameter sets, each behind a start code, at the front of `out`.
/// Returns how much of it they took.
fn write_params(cfg: &crate::codec::annexb::NalConfig, out: &mut [u8]) -> usize {
    let mut pos = 0;
    for nal in &cfg.params {
        out[pos..pos + 4].copy_from_slice(&[0, 0, 0, 1]);
        out[pos + 4..pos + 4 + nal.len()].copy_from_slice(nal);
        pos += 4 + nal.len();
    }
    pos
}

/// MP4/MOV container demuxer.
///
/// Extracts elementary streams from MP4 containers using the `mp4` crate (pure Rust).
///
/// # Example
///
/// ```rust,ignore
/// use parallax_media::mp4::Mp4Demux;
/// use parallax_media::output::VecStore;
/// use std::fs::File;
/// use std::io::BufReader;
///
/// let file = File::open("video.mp4")?;
/// let size = file.metadata()?.len();
/// let reader = BufReader::new(file);
///
/// let mut demux: Mp4Demux<_, VecStore> = Mp4Demux::new(reader, size)?;
///
/// // Iterate through tracks
/// for track in demux.tracks() {
///     println!("Track {}: {} ({:?})", track.id, track.codec, track.track_type);
/// }
///
/// // Read video samples
/// if let Some(video_track) = demux.video_track_id() {
///     while let Some(sample) = demux.read_sample(video_track)? {
///         println!("Frame: pts={}ns, keyframe={}", sample.pts_ns, sample.is_keyframe);
///     }
/// }
/// ```
pub struct Mp4Demux<R: Read + Seek, S: UnitStore = VecStore> {
    /// The crate's reader, over the file with each first sample entry's
    /// configuration box moved to the front (#305, `config_first_patches`).
    reader: Mp4Reader<SharedReader<PatchedReader<R>>>,
    /// The same reader, for reading samples into the store's slots (#389).
    file: SharedReader<PatchedReader<R>>,
    /// The file's length, as the reader has it: no sample lies past it,
    /// whatever a table says.
    file_len: u64,
    /// Where the last lookup in each track's sample tables stopped. A
    /// track is in here when its samples are found that way — which is
    /// every track but one whose samples are in fragments.
    cursors: std::collections::HashMap<u32, SampleCursor>,
    /// Every sample of each track whose samples are in fragments (#551).
    fragments: std::collections::HashMap<u32, Listed>,
    /// Read every sample through the crate, into a `Vec`, and copy it: the
    /// reference the tests hold the reading from the file to (#389).
    #[cfg(test)]
    by_the_crate: bool,
    /// A sample on its way to a slot when it cannot be read into one
    /// directly (NAL lengths of one or two bytes: its Annex-B form is
    /// longer than it is). Kept, so that it is asked for once.
    scratch: Vec<u8>,
    tracks: Vec<Mp4Track>,
    /// The file's chapter list (`chpl`), in time order.
    chapters: Vec<crate::track::Chapter>,
    stats: Mp4DemuxStats,
    /// Current sample index per track (track_id -> next sample index).
    sample_indices: std::collections::HashMap<u32, u32>,
    /// H.264 decoder configuration per track, lifted from the avcC box.
    /// Tracks in the map get their samples converted to Annex-B.
    nal_configs: std::collections::HashMap<u32, crate::codec::annexb::NalConfig>,
    /// Edit-list shift per track, in track ticks (`edit_shift_ticks`).
    edit_shifts: std::collections::HashMap<u32, i64>,
    /// Where samples go: one run per sample.
    store: S,
    /// Prepend an ADTS header to every AAC sample (see [`with_adts_aac`](Self::with_adts_aac)).
    adts_aac: bool,
}

impl<R: Read + Seek, S: UnitStore + Default> Mp4Demux<R, S> {
    /// Create a new MP4 demuxer from a reader.
    ///
    /// # Arguments
    ///
    /// * `reader` - A reader implementing `Read + Seek` (e.g., `BufReader<File>`).
    /// * `size` - Total size of the MP4 data in bytes.
    ///
    /// # Errors
    ///
    /// Returns an error if the MP4 header cannot be parsed.
    pub fn new(reader: R, size: u64) -> Result<Self> {
        // Recover sample entries the mp4 crate drops (av01, Opus) before it
        // consumes the reader; tolerant — an unscannable file just leaves
        // the affected tracks Unknown, as before.
        let mut reader = reader;
        let stsd_extras = self::extra::scan(&mut reader).unwrap_or_default();
        let chapters = self::extra::scan_chapters(&mut reader);

        // mp4-rs takes a sample entry's first child for its configuration
        // and rejects the whole file when it is not (#305). Show it the
        // entries with that box first; tolerant like the scan above, so an
        // unwalkable file reaches the crate exactly as before.
        let patches = config_first_patches(&mut reader).unwrap_or_default();
        let reader = PatchedReader::new(reader, patches)
            .map_err(|e| Error::Config(format!("Failed to read MP4 header: {}", e)))?;
        let file = SharedReader::new(reader);

        let mp4_reader = Mp4Reader::read_header(file.share(), size)
            .map_err(|e| Error::Config(format!("Failed to read MP4 header: {}", e)))?;
        // A track whose samples are in fragments is read from a list of
        // them (#551): the `moov`'s own samples, if it has any, then each
        // fragment's. Every other track is read by its tables.
        // The bound on where a sample may lie is the reader's own length,
        // not `size`: that argument only ever told the header parse where
        // to stop looking for boxes, and a caller who passed less than the
        // file — enough to cover the `moov` — has always been able to play
        // all of it.
        let file_len = file.len().unwrap_or(size);
        let fragments = match mp4_reader.moov.mvex {
            Some(_) => fragment_lists(&mp4_reader, &mut file.share(), file_len),
            None => std::collections::HashMap::new(),
        };
        let cursors = mp4_reader
            .tracks()
            .keys()
            .filter(|id| !fragments.contains_key(*id))
            .map(|id| (*id, SampleCursor::default()))
            .collect();

        let mut tracks = Vec::new();
        let mut sample_indices = std::collections::HashMap::new();
        let mut nal_configs = std::collections::HashMap::new();
        let mut edit_shifts = std::collections::HashMap::new();
        let movie_timescale = mp4_reader.timescale();

        for track in mp4_reader.tracks().values() {
            let track_type = track
                .track_type()
                .map(Mp4TrackType::from)
                .unwrap_or(Mp4TrackType::Unknown);

            let mut codec = track
                .media_type()
                .map(Mp4Codec::from)
                .unwrap_or(Mp4Codec::Unknown);
            let extra = stsd_extras
                .iter()
                .find(|(id, _)| *id == track.track_id())
                .map(|(_, e)| e);
            if codec == Mp4Codec::Unknown
                && let Some(extra) = extra
            {
                codec = match &extra.fourcc {
                    b"av01" => Mp4Codec::Av1,
                    b"Opus" => Mp4Codec::Opus,
                    b"ac-3" => Mp4Codec::Ac3,
                    b"ec-3" => Mp4Codec::Eac3,
                    _ => Mp4Codec::Unknown,
                };
            }

            // H.264 tracks: lift the avcC record so samples can be converted
            // to Annex-B with in-band parameter sets. A track without one
            // passes through unconverted (and undecodable — say so).
            if codec == Mp4Codec::H265 {
                // HEVC is stored exactly like H.264 — length-prefixed NALs
                // with the parameter sets out of band — so it wants the same
                // Annex-B conversion. Only the record differs, and the mp4
                // crate does not expose it, so the raw scan recovers it.
                match extra.and_then(|e| e.hvcc.as_ref()) {
                    Some(hvcc) => {
                        nal_configs
                            .insert(track.track_id(), crate::codec::annexb::parse_hvcc(hvcc)?);
                    }
                    None => tracing::warn!(
                        "HEVC track {} has no hvcC record; samples pass through \
                         length-prefixed and will not decode",
                        track.track_id()
                    ),
                }
            }
            if codec == Mp4Codec::H264 {
                match &track.trak.mdia.minf.stbl.stsd.avc1 {
                    Some(avc1) => {
                        let avcc = &avc1.avcc;
                        nal_configs.insert(
                            track.track_id(),
                            crate::codec::annexb::NalConfig {
                                length_size: avcc.length_size_minus_one + 1,
                                params: avcc
                                    .sequence_parameter_sets
                                    .iter()
                                    .chain(avcc.picture_parameter_sets.iter())
                                    .map(|n| n.bytes.clone())
                                    .collect(),
                            },
                        );
                    }
                    None => tracing::warn!(
                        "H.264 track {} has no avc1/avcC box; samples pass through \
                         length-prefixed and will not decode",
                        track.track_id()
                    ),
                }
            }

            // A fragmented file's header is written before its samples:
            // what it says of them, its list knows (#551).
            let (sample_count, duration) = match fragments.get(&track.track_id()) {
                Some(listed) => (listed.len(), listed.end()),
                None => (track.sample_count(), track.trak.mdia.mdhd.duration),
            };
            let video_info = if track_type == Mp4TrackType::Video {
                Some(Mp4VideoInfo {
                    width: track.width() as u32,
                    height: track.height() as u32,
                    frame_rate: header_frame_rate(sample_count, duration, track.timescale()),
                    color: extra.and_then(|e| e.color),
                    display: extra.and_then(|e| e.display),
                    // AV1's `av1C`, read by the raw scan; VP9's `vpcC`, which
                    // the crate parses and requires of a `vp09` entry.
                    bit_depth: extra
                        .and_then(|e| e.av1c.as_deref())
                        .and_then(crate::codec::av1::Av1Config::parse)
                        .map(|config| config.bit_depth())
                        .or_else(|| {
                            let vp09 = track.trak.mdia.minf.stbl.stsd.vp09.as_ref()?;
                            Some(vp09.vpcc.bit_depth).filter(|&bits| bits > 0)
                        }),
                })
            } else {
                None
            };

            let audio_info = if track_type == Mp4TrackType::Audio {
                // Lift the esds DecoderSpecificDescriptor fields directly —
                // this is what an AAC decoder needs to initialize (#69).
                let dec_specific = track
                    .trak
                    .mdia
                    .minf
                    .stbl
                    .stsd
                    .mp4a
                    .as_ref()
                    .and_then(|mp4a| mp4a.esds.as_ref())
                    .map(|esds| &esds.es_desc.dec_config.dec_specific);
                let dops = extra.and_then(|e| e.dops.as_ref());
                // What the raw scan read off an entry the crate drops. For
                // AAC the crate's own esds reading stays authoritative.
                let entry = extra
                    .and_then(|e| e.audio)
                    .filter(|_| matches!(codec, Mp4Codec::Ac3 | Mp4Codec::Eac3));
                Some(Mp4AudioInfo {
                    sample_rate: match codec {
                        // Opus always decodes at 48 kHz regardless of the
                        // original input rate the dOps box records.
                        Mp4Codec::Opus => 48_000,
                        // The esds-derived rate below means nothing for these
                        // — it defaulted every AC-3 track to 44.1 kHz (#311).
                        Mp4Codec::Ac3 | Mp4Codec::Eac3 => entry.map_or(48_000, |e| e.sample_rate),
                        _ => track
                            .sample_freq_index()
                            .map(|i| Self::sample_rate_from_index(i))
                            .unwrap_or(44100),
                    },
                    channels: dops
                        .map(|d| d.channels as u16)
                        .or(entry.map(|e| e.channels))
                        .unwrap_or_else(|| {
                            track
                                .channel_config()
                                .map(|c| Self::channel_count(c))
                                .unwrap_or(2)
                        }),
                    object_type: dec_specific.map(|d| d.profile),
                    freq_index: dec_specific.map(|d| d.freq_index),
                    channel_config: dec_specific.map(|d| d.chan_conf),
                    audio_specific_config: dec_specific
                        .and_then(|d| synthesize_asc(d.profile, d.freq_index, d.chan_conf)),
                    codec_private: dops.map(|d| d.raw.clone()),
                })
            } else {
                None
            };

            let duration_ns = header_duration_ns(duration, track.timescale());

            tracks.push(Mp4Track {
                id: track.track_id(),
                track_type,
                codec,
                duration_ns,
                timescale: track.timescale(),
                sample_count,
                video_info,
                audio_info,
                label: track_label(track),
            });

            sample_indices.insert(track.track_id(), 1); // Samples are 1-indexed

            let edits = elst_entries(track);
            let shift = edit_shift_ticks(edits, track.timescale(), movie_timescale);
            edit_shifts.insert(track.track_id(), shift);
        }

        Ok(Self {
            fragments,
            #[cfg(test)]
            by_the_crate: false,
            reader: mp4_reader,
            file,
            file_len,
            cursors,
            scratch: Vec::new(),
            tracks,
            chapters,
            stats: Mp4DemuxStats::default(),
            sample_indices,
            nal_configs,
            edit_shifts,
            store: S::default(),
            adts_aac: false,
        })
    }

    /// Wrap every AAC sample in an ADTS header on the way out.
    ///
    /// MP4 stores AAC raw (the configuration lives out-of-band in the esds
    /// box); consumers that expect a self-describing stream — ADTS parsers,
    /// files meant to be playable on their own — need the 7-byte header back
    /// on every frame. Samples of tracks with no esds configuration pass
    /// through unwrapped.
    pub fn with_adts_aac(mut self, adts: bool) -> Self {
        self.adts_aac = adts;
        self
    }

    /// The store samples are written to — the engine sizes its arena
    /// through this.
    pub fn store_mut(&mut self) -> &mut S {
        &mut self.store
    }

    /// Convert one AVCC video sample to a self-contained Annex-B access unit.
    ///
    /// Sync samples get every SPS/PPS from the avcC record prepended so a
    /// decoder can join at any keyframe (MP4 keeps parameter sets out-of-band;
    /// Annex-B consumers expect them in-band).
    #[cfg(test)] // production converts straight into the slot (#144)
    fn avcc_sample_to_annex_b(
        cfg: &crate::codec::annexb::NalConfig,
        data: &[u8],
        is_sync: bool,
    ) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(data.len() + 64);
        if is_sync {
            for nal in &cfg.params {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(nal);
            }
        }
        out.extend_from_slice(&crate::codec::annexb::avcc_to_annex_b(
            data,
            cfg.length_size,
        )?);
        Ok(out)
    }

    /// Convert AAC sample frequency index to Hz.
    fn sample_rate_from_index(index: mp4::SampleFreqIndex) -> u32 {
        match index {
            mp4::SampleFreqIndex::Freq96000 => 96000,
            mp4::SampleFreqIndex::Freq88200 => 88200,
            mp4::SampleFreqIndex::Freq64000 => 64000,
            mp4::SampleFreqIndex::Freq48000 => 48000,
            mp4::SampleFreqIndex::Freq44100 => 44100,
            mp4::SampleFreqIndex::Freq32000 => 32000,
            mp4::SampleFreqIndex::Freq24000 => 24000,
            mp4::SampleFreqIndex::Freq22050 => 22050,
            mp4::SampleFreqIndex::Freq16000 => 16000,
            mp4::SampleFreqIndex::Freq12000 => 12000,
            mp4::SampleFreqIndex::Freq11025 => 11025,
            mp4::SampleFreqIndex::Freq8000 => 8000,
            mp4::SampleFreqIndex::Freq7350 => 7350,
        }
    }

    /// Convert AAC channel config to channel count.
    fn channel_count(config: mp4::ChannelConfig) -> u16 {
        match config {
            mp4::ChannelConfig::Mono => 1,
            mp4::ChannelConfig::Stereo => 2,
            mp4::ChannelConfig::Three => 3,
            mp4::ChannelConfig::Four => 4,
            mp4::ChannelConfig::Five => 5,
            mp4::ChannelConfig::FiveOne => 6,
            mp4::ChannelConfig::SevenOne => 8,
        }
    }

    /// Get all tracks in the MP4 file.
    pub fn tracks(&self) -> &[Mp4Track] {
        &self.tracks
    }

    /// Get the first video track ID, if any.
    pub fn video_track_id(&self) -> Option<u32> {
        self.tracks
            .iter()
            .find(|t| t.track_type == Mp4TrackType::Video)
            .map(|t| t.id)
    }

    /// Get the first audio track ID, if any.
    pub fn audio_track_id(&self) -> Option<u32> {
        self.tracks
            .iter()
            .find(|t| t.track_type == Mp4TrackType::Audio)
            .map(|t| t.id)
    }

    /// The file's chapters, in time order; empty when it names none (#327).
    pub fn chapters(&self) -> &[crate::track::Chapter] {
        &self.chapters
    }

    /// The text subtitle tracks (`tx3g`), in file order.
    pub fn subtitle_track_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.tracks
            .iter()
            .filter(|t| t.track_type == Mp4TrackType::Subtitle && t.codec == Mp4Codec::Ttxt)
            .map(|t| t.id)
    }

    /// Get track information by ID.
    pub fn track(&self, track_id: u32) -> Option<&Mp4Track> {
        self.tracks.iter().find(|t| t.id == track_id)
    }

    /// Get demuxer statistics.
    pub fn stats(&self) -> &Mp4DemuxStats {
        &self.stats
    }

    /// Get total duration of the MP4 file in nanoseconds.
    ///
    /// For a file in fragments, the longest track's, when that is longer
    /// than the header says: the header was written before the fragments.
    pub fn duration_ns(&self) -> u64 {
        let mvhd = &self.reader.moov.mvhd;
        let header = header_duration_ns(mvhd.duration, mvhd.timescale);
        if self.fragments.is_empty() {
            return header;
        }
        self.tracks
            .iter()
            .map(|t| t.duration_ns)
            .fold(header, u64::max)
    }

    /// Reset the read position for a track to the beginning.
    pub fn seek_to_start(&mut self, track_id: u32) {
        self.sample_indices.insert(track_id, 1);
    }

    /// Seek one track to a target time, landing on a decodable sample.
    ///
    /// Resolves `target_ns` to a sample via the time-to-sample table (stts)
    /// — after moving it onto that table's clock, which is decode time
    /// (`seek_target_on_decode_clock`) — then snaps to a sync sample via the sync-sample table (stss) in the
    /// direction `snap` chose — when a track has no stss box every sample is
    /// a sync sample, which is the normal case for audio, and the snap is a
    /// no-op. `SeekSnap::Before` lands at or before the target (a target
    /// before the first sync sample snaps forward to it — nothing earlier is
    /// decodable), `After` at or after it (a target past the last sync
    /// sample clamps back to it), `Nearest` on whichever is closer in time,
    /// ties breaking toward `Before`.
    ///
    /// The next [`read_sample`](Self::read_sample) on this track returns the
    /// landing sample. On a video track the demuxer re-emits SPS/PPS in-band
    /// on keyframes, so a decoder can restart cleanly at the landing point.
    ///
    /// To seek several tracks consistently, use
    /// [`seek_all_to_time`](Self::seek_all_to_time) — seeking each track to
    /// the same target independently can land video and audio a whole GOP
    /// apart, because only video snaps to keyframes.
    ///
    /// # Errors
    ///
    /// Returns an error if the track does not exist, has no samples, or has
    /// a zero timescale.
    pub fn seek_to_time(
        &mut self,
        track_id: u32,
        target_ns: u64,
        snap: SeekSnap,
    ) -> Result<Mp4SeekPoint> {
        let track = self
            .reader
            .tracks()
            .get(&track_id)
            .ok_or_else(|| Error::Config(format!("Track {} not found", track_id)))?;

        let timescale = track.timescale();
        if timescale == 0 {
            return Err(Error::Config(format!(
                "Track {} has a zero timescale",
                track_id
            )));
        }

        let target_ticks = (target_ns as u128 * timescale as u128 / 1_000_000_000) as u64;

        let times = match self.fragments.get(&track_id) {
            Some(listed) => SeekTimes::Listed(listed),
            None => SeekTimes::Tables(track),
        };
        let sync_entries = times.sync();
        let shift = self.edit_shifts.get(&track_id).copied().unwrap_or(0);

        // `stts` is decode time and the target is presentation time: convert
        // before looking it up. See `seek_target_on_decode_clock`.
        let first_sync = sync_entries.and_then(|s| s.first().copied()).unwrap_or(1);
        let target_ticks =
            seek_target_on_decode_clock(target_ticks, shift, times.composition(first_sync));

        let sample = times.at_time(target_ticks).ok_or_else(|| {
            Error::Config(format!("Track {} has no samples to seek in", track_id))
        })?;

        let (landing, is_sync) = match snap {
            SeekSnap::Before => snap_to_sync(sync_entries, sample),
            SeekSnap::After => snap_to_sync_after(sync_entries, sample),
            SeekSnap::Nearest => {
                let before = snap_to_sync(sync_entries, sample);
                let after = snap_to_sync_after(sync_entries, sample);
                if before.0 == after.0 {
                    before
                } else {
                    // Compare distances in time, not sample indices — GOP
                    // lengths vary. Ties break toward Before.
                    let dist = |s: u32| {
                        times
                            .decode_time(s)
                            .map(|t| t.abs_diff(target_ticks))
                            .unwrap_or(u64::MAX)
                    };
                    if dist(after.0) < dist(before.0) {
                        after
                    } else {
                        before
                    }
                }
            }
        };

        // The snap changed the index, so recompute its start time — in
        // *presentation* time (composition time less the edit-list shift),
        // because that is the clock `read_sample` stamps its buffers on and
        // therefore the only one the rest of the pipeline ever sees. See
        // `ctts_offset_of` and `sample_times_ns`.
        let landing_dts = times.decode_time(landing).unwrap_or(0) as i64;
        let landing_ticks = landing_dts
            .saturating_add(times.composition(landing))
            .saturating_sub(shift)
            .max(0) as u64;
        let time_ns = (landing_ticks as u128 * 1_000_000_000 / timescale as u128) as u64;

        self.sample_indices.insert(track_id, landing);

        Ok(Mp4SeekPoint {
            track_id,
            sample_index: landing,
            time_ns,
            is_sync,
        })
    }

    /// Seek every track to a consistent position around `target_ns`.
    ///
    /// The target is first resolved on the video track with the caller's
    /// `snap` direction (keyframe snap via
    /// [`seek_to_time`](Self::seek_to_time)); every other track is then
    /// sought to the video's landing time with `SeekSnap::Before` — audio
    /// must start at or just before the video keyframe or playback opens
    /// with an audio gap, so the snap direction only steers the *reference*
    /// track. Files without a video track resolve the target on the first
    /// track instead.
    ///
    /// A track without samples is left out: a recording whose microphone
    /// never delivered has one. Where no track has any, that is the error.
    /// A seek that fails moves no track.
    ///
    /// Returns the seek point of the reference track.
    pub fn seek_all_to_time(&mut self, target_ns: u64, snap: SeekSnap) -> Result<Mp4SeekPoint> {
        let before = self.sample_indices.clone();
        let sought = self.seek_tracks_to_time(target_ns, snap);
        if sought.is_err() {
            self.sample_indices = before;
        }
        sought
    }

    fn seek_tracks_to_time(&mut self, target_ns: u64, snap: SeekSnap) -> Result<Mp4SeekPoint> {
        let with_samples = |id: &u32| {
            self.tracks
                .iter()
                .any(|track| track.id == *id && track.sample_count > 0)
        };
        let reference = self
            .video_track_id()
            .filter(with_samples)
            .or_else(|| self.tracks.iter().map(|t| t.id).find(with_samples))
            .ok_or_else(|| Error::Config("MP4 has no samples to seek in".into()))?;

        let point = self.seek_to_time(reference, target_ns, snap)?;

        let other_ids: Vec<u32> = self
            .tracks
            .iter()
            .filter(|t| t.id != reference && t.sample_count > 0)
            .map(|t| t.id)
            .collect();
        for id in other_ids {
            self.seek_to_time(id, point.time_ns, SeekSnap::Before)?;
        }

        Ok(point)
    }

    /// Read the next sample from a track.
    ///
    /// Returns `None` when all samples have been read.
    ///
    /// # Arguments
    ///
    /// * `track_id` - The track ID to read from.
    ///
    /// # Errors
    ///
    /// Returns an error if the track doesn't exist or sample reading fails.
    pub fn read_sample(&mut self, track_id: u32) -> Result<Option<Mp4Sample<S::Unit>>> {
        loop {
            match self.read_next(track_id)? {
                Step::Sample(sample) => return Ok(Some(sample)),
                Step::End => return Ok(None),
                // A text sample with nothing in it: the next one.
                Step::Empty => {}
            }
        }
    }

    /// One step through `track_id`'s samples.
    fn read_next(&mut self, track_id: u32) -> Result<Step<S::Unit>> {
        // Plain-Copy per-track state only — cloning the whole Mp4Track
        // re-allocated its config Vecs on every sample (#144).
        let (sample_count, timescale, codec, track_type, adts_fields) = {
            let t = self
                .tracks
                .iter()
                .find(|t| t.id == track_id)
                .ok_or_else(|| Error::Config(format!("Track {} not found", track_id)))?;
            let adts = t
                .audio_info
                .as_ref()
                .and_then(|i| Some((i.object_type?, i.freq_index?, i.channel_config?)));
            (t.sample_count, t.timescale, t.codec, t.track_type, adts)
        };

        let sample_index = *self.sample_indices.get(&track_id).unwrap_or(&1);

        if sample_index > sample_count {
            return Ok(Step::End); // No more samples
        }

        // Where the sample is and what it is, and then its bytes into the
        // slot they leave in (#144, #389).
        let adts = (self.adts_aac && codec == Mp4Codec::Aac)
            .then_some(adts_fields)
            .flatten();
        let (sample, handle) = match self.locate(track_id, sample_index)? {
            // The sample is read from the file into the slot. The crate
            // would read it for us — into a `Vec` of its own, the size of
            // the sample, per sample.
            Whereabouts::File(at) => {
                let handle = if codec == Mp4Codec::Ttxt {
                    match self.text_from_file(track_id, &at)? {
                        Some(handle) => handle,
                        None => {
                            self.sample_indices.insert(track_id, sample_index + 1);
                            return Ok(Step::Empty);
                        }
                    }
                } else {
                    self.slot_from_file(track_id, &at, adts)?
                };
                (
                    SampleFacts {
                        start_time: at.start_time,
                        duration: at.duration,
                        rendering_offset: at.rendering_offset,
                        is_sync: at.is_sync,
                        len: at.size as usize,
                    },
                    handle,
                )
            }
            Whereabouts::End => return Ok(Step::End),
            #[cfg(test)]
            Whereabouts::ByTheCrate => {
                let sample = self
                    .reader
                    .read_sample(track_id, sample_index)
                    .map_err(|e| Error::Config(format!("Failed to read sample: {}", e)))?;
                let Some(sample) = sample else {
                    return Ok(Step::End);
                };
                let handle = if codec == Mp4Codec::Ttxt {
                    match self.slot_from_text(&sample.bytes)? {
                        Some(handle) => handle,
                        None => {
                            self.sample_indices.insert(track_id, sample_index + 1);
                            return Ok(Step::Empty);
                        }
                    }
                } else {
                    self.slot_from_bytes(track_id, &sample.bytes, sample.is_sync, adts)?
                };
                (
                    SampleFacts {
                        start_time: sample.start_time,
                        duration: sample.duration,
                        rendering_offset: sample.rendering_offset,
                        is_sync: sample.is_sync,
                        len: sample.bytes.len(),
                    },
                    handle,
                )
            }
        };
        // Presentation time for the PTS, decode time for the DTS (#304) —
        // once, for both the buffer's metadata and the returned sample.
        let shift = self.edit_shifts.get(&track_id).copied().unwrap_or(0);
        let times = sample_times_ns(sample.start_time, sample.rendering_offset, shift, timescale);
        let metadata =
            self.sample_metadata(track_id, times, sample.duration, timescale, sample.is_sync);
        let (run, len) = handle;
        let buffer = self.store.unit(&run, 0, len, metadata);
        let (pts_ns, dts_ns) = times.unwrap_or((0, 0));

        let timescale = timescale as u128;
        let duration_ns = (sample.duration as u128 * 1_000_000_000)
            .checked_div(timescale)
            .unwrap_or(0) as u64;

        // Update statistics
        self.stats.samples_read += 1;
        self.stats.bytes_read += sample.len as u64;

        if track_type == Mp4TrackType::Video {
            self.stats.video_samples += 1;
        } else if track_type == Mp4TrackType::Audio {
            self.stats.audio_samples += 1;
        }

        if sample.is_sync {
            self.stats.keyframes += 1;
        }

        // Advance to next sample
        self.sample_indices.insert(track_id, sample_index + 1);

        Ok(Step::Sample(Mp4Sample {
            buffer,
            track_id,
            pts_ns,
            dts_ns,
            duration_ns,
            is_keyframe: sample.is_sync,
            sample_index,
        }))
    }

    /// A `tx3g` sample still in the file, as the text it carries, in UTF-8:
    /// read without its length prefix, its byte-order mark and the style
    /// boxes after it, UTF-16 converted where it lands ([`Tx3gText`]).
    /// `None` for a sample with no text — how the format clears the screen,
    /// which a cue's own duration already does here.
    fn text_from_file(
        &mut self,
        track_id: u32,
        at: &self::samples::Located,
    ) -> Result<Option<(S::Run, usize)>> {
        let failed = |e: std::io::Error| Error::Config(format!("Failed to read sample: {e}"));
        if at
            .offset
            .checked_add(u64::from(at.size))
            .is_none_or(|end| end > self.file_len)
        {
            return Err(Error::Config(format!(
                "MP4 track {track_id}: a text sample of {} bytes at {} lies outside the file \
                 ({} bytes)",
                at.size, at.offset, self.file_len
            )));
        }
        if at.size < 2 {
            return Ok(None);
        }
        let mut prefix = [0u8; 2];
        self.file.read_at(at.offset, &mut prefix).map_err(failed)?;
        let len = usize::from(u16::from_be_bytes(prefix)).min(at.size as usize - 2);
        let mut head = [0u8; 3];
        let head = &mut head[..len.min(3)];
        self.file.read_at(at.offset + 2, head).map_err(failed)?;
        let Some(text) = Tx3gText::of(head, len) else {
            return Ok(None);
        };
        let mut slot = self
            .store
            .acquire(text.room())?
            .ok_or(Error::PoolExhausted)?;
        let out = &mut S::bytes(&mut slot)[..text.room()];
        self.file
            .read_at(
                at.offset + 2 + text.mark() as u64,
                &mut out[text.at()..text.at() + text.body()],
            )
            .map_err(failed)?;
        let len = text.convert(out);
        Ok(Some((self.store.seal(slot, len), len)))
    }

    /// Where sample `sample_index` of `track_id` is: by the track's tables,
    /// or by its list if its samples are in fragments.
    fn locate(&mut self, track_id: u32, sample_index: u32) -> Result<Whereabouts> {
        #[cfg(test)]
        if self.by_the_crate {
            return Ok(Whereabouts::ByTheCrate);
        }
        let at = match self.fragments.get(&track_id) {
            Some(listed) => listed.get(sample_index),
            None => {
                let cursor = self
                    .cursors
                    .get_mut(&track_id)
                    .ok_or_else(|| Error::Config(format!("Track {} not found", track_id)))?;
                let tables = self
                    .reader
                    .tracks()
                    .get(&track_id)
                    .ok_or_else(|| Error::Config(format!("Track {} not found", track_id)))?;
                cursor.locate(tables, sample_index)?
            }
        };
        Ok(at.map_or(Whereabouts::End, Whereabouts::File))
    }

    /// [`text_from_file`](Self::text_from_file) for a sample held in memory.
    #[cfg(test)]
    fn slot_from_text(&mut self, sample: &[u8]) -> Result<Option<(S::Run, usize)>> {
        let Some(payload) = tx3g_payload(sample) else {
            return Ok(None);
        };
        let Some(text) = Tx3gText::of(&payload[..payload.len().min(3)], payload.len()) else {
            return Ok(None);
        };
        let mut slot = self
            .store
            .acquire(text.room())?
            .ok_or(Error::PoolExhausted)?;
        let out = &mut S::bytes(&mut slot)[..text.room()];
        out[text.at()..text.at() + text.body()]
            .copy_from_slice(&payload[text.mark()..text.mark() + text.body()]);
        let len = text.convert(out);
        Ok(Some((self.store.seal(slot, len), len)))
    }

    /// A sample's bytes, held in memory, as the buffer they leave in: a
    /// self-contained Annex-B access unit for a track of length-prefixed
    /// NAL units (exact size by a pre-pass over the prefixes), the sample
    /// behind an ADTS header where that was asked for, the sample as it is
    /// otherwise.
    fn slot_from_bytes(
        &mut self,
        track_id: u32,
        bytes: &[u8],
        is_sync: bool,
        adts: Option<(u8, u8, u8)>,
    ) -> Result<(S::Run, usize)> {
        use crate::codec::annexb;
        if let Some(cfg) = self.nal_configs.get(&track_id) {
            let params_len: usize = if is_sync {
                cfg.params.iter().map(|n| 4 + n.len()).sum()
            } else {
                0
            };
            let total = params_len + annexb::annex_b_len(bytes, cfg.length_size)?;
            let mut slot = self.store.acquire(total)?.ok_or(Error::PoolExhausted)?;
            let out = &mut S::bytes(&mut slot)[..total];
            let pos = if is_sync { write_params(cfg, out) } else { 0 };
            annexb::avcc_to_annex_b_into_slice(bytes, cfg.length_size, &mut out[pos..])?;
            Ok((self.store.seal(slot, total), total))
        } else {
            let adts_header = adts
                .and_then(|(ot, fi, cc)| Mp4AudioInfo::adts_header_from(ot, fi, cc, bytes.len()));
            let header = adts_header.as_ref().map(|h| &h[..]).unwrap_or(&[]);
            let total = header.len() + bytes.len();
            let mut slot = self.store.acquire(total)?.ok_or(Error::PoolExhausted)?;
            let out = &mut S::bytes(&mut slot)[..total];
            out[..header.len()].copy_from_slice(header);
            out[header.len()..].copy_from_slice(bytes);
            Ok((self.store.seal(slot, total), total))
        }
    }

    /// [`slot_from_bytes`](Self::slot_from_bytes) for a sample still in
    /// the file: read into the slot, and made what it has to be there.
    ///
    /// The slot is taken before anything is read, so with none to be had
    /// nothing has moved and the sample is read when it is asked for again.
    fn slot_from_file(
        &mut self,
        track_id: u32,
        at: &self::samples::Located,
        adts: Option<(u8, u8, u8)>,
    ) -> Result<(S::Run, usize)> {
        use crate::codec::annexb;
        let size = at.size as usize;
        // Checked before a slot is sized by it: these numbers are the
        // file's, and a slot is real memory.
        if at
            .offset
            .checked_add(u64::from(at.size))
            .is_none_or(|end| end > self.file_len)
        {
            return Err(Error::Config(format!(
                "MP4 track {track_id}: a sample of {size} bytes at {} lies outside the file \
                 ({} bytes)",
                at.offset, self.file_len
            )));
        }
        let failed = |e: std::io::Error| Error::Config(format!("Failed to read sample: {e}"));

        match self.nal_configs.get(&track_id) {
            // Four-byte lengths, which is nearly every file: a start code
            // is four bytes too, so the sample is converted where it was
            // read.
            Some(cfg) if cfg.length_size == 4 => {
                let params_len: usize = if at.is_sync {
                    cfg.params.iter().map(|n| 4 + n.len()).sum()
                } else {
                    0
                };
                let total = params_len + size;
                let mut slot = self.store.acquire(total)?.ok_or(Error::PoolExhausted)?;
                let out = &mut S::bytes(&mut slot)[..total];
                let pos = if at.is_sync {
                    write_params(cfg, out)
                } else {
                    0
                };
                self.file
                    .read_at(at.offset, &mut out[pos..])
                    .map_err(failed)?;
                let len = annexb::avcc4_to_annex_b_in_place(&mut out[pos..])?;
                Ok((self.store.seal(slot, pos + len), pos + len))
            }
            // Shorter lengths: the Annex-B form is longer than the sample,
            // so it cannot be made in place. By way of a buffer kept for
            // the purpose.
            Some(_) => {
                let mut scratch = std::mem::take(&mut self.scratch);
                scratch.resize(size, 0);
                let read = self.file.read_at(at.offset, &mut scratch).map_err(failed);
                let handle =
                    read.and_then(|()| self.slot_from_bytes(track_id, &scratch, at.is_sync, adts));
                self.scratch = scratch;
                handle
            }
            None => {
                let adts_header =
                    adts.and_then(|(ot, fi, cc)| Mp4AudioInfo::adts_header_from(ot, fi, cc, size));
                let header = adts_header.as_ref().map(|h| &h[..]).unwrap_or(&[]);
                let total = header.len() + size;
                let mut slot = self.store.acquire(total)?.ok_or(Error::PoolExhausted)?;
                let out = &mut S::bytes(&mut slot)[..total];
                out[..header.len()].copy_from_slice(header);
                self.file
                    .read_at(at.offset, &mut out[header.len()..])
                    .map_err(failed)?;
                Ok((self.store.seal(slot, total), total))
            }
        }
    }

    /// The decoder configuration of a track whose samples are
    /// length-prefixed NAL units (H.264, HEVC): what turns one into Annex-B.
    pub fn nal_config(&self, track_id: u32) -> Option<&crate::codec::annexb::NalConfig> {
        self.nal_configs.get(&track_id)
    }

    /// The track's edit-list shift, in its own ticks (`edit_shift_ticks`).
    pub fn edit_shift(&self, track_id: u32) -> i64 {
        self.edit_shifts.get(&track_id).copied().unwrap_or(0)
    }

    /// What a sample of `track_id` says about itself: its times, whether it
    /// is an entry point, and what the track header said it is.
    ///
    /// Shared with the fragment reader (#348), whose samples come from
    /// `moof` boxes rather than this reader's tables but belong to tracks
    /// described the same way.
    pub fn sample_metadata(
        &self,
        track_id: u32,
        times: Option<(u64, u64)>,
        duration: u32,
        timescale: u32,
        is_sync: bool,
    ) -> Metadata {
        let timescale = timescale as u128;

        let mut metadata = Metadata::new();
        metadata.stream_id = track_id;

        if let Some((pts, dts)) = times {
            metadata.pts = ClockTime::from_nanos(pts);
            metadata.dts = ClockTime::from_nanos(dts);

            metadata.duration = ClockTime::from_nanos(
                (duration as u128 * 1_000_000_000)
                    .checked_div(timescale)
                    .unwrap_or(0) as u64,
            );
        }

        if is_sync {
            metadata.flags |= BufferFlags::SYNC_POINT;
        }

        // Say what this is (#238) — the codec and the geometry were both
        // parsed out of the track header and then discarded, so a
        // `mp4demux ! zenohsink` published H.264 as `zenoh/bytes`.
        if let Some(track) = self.tracks.iter().find(|t| t.id == track_id) {
            if let Some(codec) = track.codec.video_codec() {
                match &track.video_info {
                    Some(v) if v.width > 0 && v.height > 0 => {
                        metadata.set_coded_video_dims(codec, v.width, v.height)
                    }
                    _ => metadata.format = Some(crate::format::MediaFormat::Video(codec)),
                }
                // What the sample entry's `colr` box said (#265). It rides the
                // *encoded* buffer, so each decoder carries it across onto the
                // frame it produces — the demuxer never emits raw video.
                if let Some(color) = track.video_info.as_ref().and_then(|v| v.color) {
                    metadata.set_color_info(color);
                }
                // Non-square pixels and rotation (#266) ride the encoded
                // buffer alongside the colour, and reach the display the same
                // way — via the decoder's inherited metadata.
                if let Some(display) = track.video_info.as_ref().and_then(|v| v.display) {
                    metadata.set_display_geometry(display);
                }
            } else if let Some(codec) = track.codec.audio_codec() {
                metadata.format = Some(crate::format::MediaFormat::Audio(codec));
            } else if track.codec == Mp4Codec::Ttxt {
                // One cue per buffer, its times the sample's (#327).
                metadata.format = Some(crate::format::MediaFormat::Text(
                    crate::format::TextCodec::Utf8,
                ));
            }
        }

        metadata
    }

    /// Read all samples from a track into a vector.
    ///
    /// This is a convenience method for reading entire tracks at once.
    /// For large files, prefer using `read_sample` in a loop.
    pub fn read_all_samples(&mut self, track_id: u32) -> Result<Vec<Mp4Sample<S::Unit>>> {
        self.seek_to_start(track_id);
        let mut samples = Vec::new();

        while let Some(sample) = self.read_sample(track_id)? {
            samples.push(sample);
        }

        Ok(samples)
    }
}

impl<R: Read + Seek, S: UnitStore> std::fmt::Debug for Mp4Demux<R, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mp4Demux")
            .field("tracks", &self.tracks)
            .field("stats", &self.stats)
            .finish()
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use super::samples::FILES;

    /// The reader the tests drive: samples on the heap.
    type Mp4Demux<R> = super::Mp4Demux<R, VecStore>;

    /// Every sample of `file` two ways: read from the file into its slot,
    /// and read by the crate into a `Vec` and copied — which is how all of
    /// them were read before #389. `prepare` is applied to both demuxers.
    fn both_ways(
        name: &str,
        file: &[u8],
        prepare: impl Fn(&mut Mp4Demux<std::io::Cursor<Vec<u8>>>),
    ) -> usize {
        let open = || {
            let mut demux =
                Mp4Demux::new(std::io::Cursor::new(file.to_vec()), file.len() as u64).unwrap();
            prepare(&mut demux);
            demux
        };
        let (mut ours, mut theirs) = (open(), open());
        assert!(!ours.cursors.is_empty(), "{name}: read by the tables");
        theirs.by_the_crate = true;

        let mut compared = 0;
        let tracks: Vec<u32> = ours.tracks().iter().map(|track| track.id).collect();
        for track in tracks {
            loop {
                let (a, b) = (
                    ours.read_sample(track).unwrap(),
                    theirs.read_sample(track).unwrap(),
                );
                assert_eq!(
                    a.is_some(),
                    b.is_some(),
                    "{name} track {track}: one ended before the other"
                );
                let (Some(a), Some(b)) = (a, b) else {
                    break;
                };
                let at = format!("{name} track {track} sample {}", a.sample_index);
                assert_eq!(a.buffer.as_bytes(), b.buffer.as_bytes(), "{at}");
                assert_eq!(
                    format!("{:?}", a.buffer.metadata()),
                    format!("{:?}", b.buffer.metadata()),
                    "{at}"
                );
                assert_eq!(
                    (
                        a.pts_ns,
                        a.dts_ns,
                        a.duration_ns,
                        a.is_keyframe,
                        a.sample_index
                    ),
                    (
                        b.pts_ns,
                        b.dts_ns,
                        b.duration_ns,
                        b.is_keyframe,
                        b.sample_index
                    ),
                    "{at}"
                );
                compared += 1;
            }
        }
        assert_eq!(ours.stats().bytes_read, theirs.stats().bytes_read, "{name}");
        compared
    }

    /// One sample as a test compares it: its bytes, PTS, DTS, duration and
    /// whether it is a keyframe.
    type Seen = (Vec<u8>, u64, u64, u64, bool);

    fn seen(sample: &Mp4Sample<crate::output::SharedUnit>) -> Seen {
        (
            sample.buffer.as_bytes().to_vec(),
            sample.pts_ns,
            sample.dts_ns,
            sample.duration_ns,
            sample.is_keyframe,
        )
    }

    /// The rest of `track`'s samples.
    fn rest_of<R: Read + Seek>(demux: &mut Mp4Demux<R>, track: u32) -> Vec<Seen> {
        std::iter::from_fn(|| demux.read_sample(track).unwrap())
            .map(|sample| seen(&sample))
            .collect()
    }

    fn open(file: &[u8]) -> Mp4Demux<std::io::Cursor<Vec<u8>>> {
        Mp4Demux::new(std::io::Cursor::new(file.to_vec()), file.len() as u64).unwrap()
    }

    const WHOLE: &[u8] = include_bytes!("../../../tests/fixtures/tiny_h264_aac_chapters.mp4");
    /// `WHOLE`'s picture and sound in fragments, as ffmpeg's `frag_keyframe`
    /// writes them: positions counted from the start of the file
    /// (`tests/fixtures/make_fragmented_mp4.sh`).
    const FRAGMENTED: &[u8] =
        include_bytes!("../../../tests/fixtures/tiny_h264_aac_fragmented.mp4");
    /// What ffprobe reads of `FRAGMENTED`: `stream,pts,dts,duration`, in
    /// each stream's ticks. The remux kept every sample's bytes, but not
    /// quite `WHOLE`'s timing: the audio's priming edit is not written in
    /// fragments.
    const FRAGMENTED_PACKETS: &str =
        include_str!("../../../tests/fixtures/tiny_h264_aac_fragmented.csv");

    /// ffprobe's `(pts, dts, duration)` of `stream`, in its ticks.
    fn probed(stream: u32) -> Vec<(u64, u64, u64)> {
        FRAGMENTED_PACKETS
            .lines()
            .map(|line| {
                let f: Vec<u64> = line.split(',').map(|f| f.parse().unwrap()).collect();
                (f[0], (f[1], f[2], f[3]))
            })
            .filter(|(s, _)| *s == u64::from(stream))
            .map(|(_, times)| times)
            .collect()
    }

    /// Ticks in nanoseconds, the way the reader counts them.
    fn ns(ticks: u64, timescale: u32) -> u64 {
        (u128::from(ticks) * 1_000_000_000 / u128::from(timescale)) as u64
    }

    type TrackOf = fn(&Mp4Demux<std::io::Cursor<Vec<u8>>>) -> Option<u32>;
    /// The tracks both files have, with ffprobe's stream number in
    /// `FRAGMENTED`.
    const TRACKS: [(&str, TrackOf, u32); 2] = [
        ("video", Mp4Demux::video_track_id, 0),
        ("audio", Mp4Demux::audio_track_id, 1),
    ];

    /// A fragmented file is read sample for sample (#551): each one's bytes
    /// are the ones the file it was remuxed from holds, and its times what
    /// ffprobe reads. The crate read every sample of a fragment at the
    /// `tfhd`'s base offset and timed them by their number.
    #[test]
    fn a_fragmented_file_reads_sample_for_sample() {
        let (mut whole, mut cut) = (open(WHOLE), open(FRAGMENTED));
        assert!(!cut.fragments.is_empty(), "read from fragments");
        for (kind, track, stream) in TRACKS {
            let (a, b) = (track(&whole).unwrap(), track(&cut).unwrap());
            let fact = |d: &Mp4Demux<_>, id: u32| d.tracks().iter().find(|t| t.id == id).cloned();
            let (ours, theirs) = (fact(&cut, b).unwrap(), fact(&whole, a).unwrap());
            let timescale = ours.timescale;
            let probed = probed(stream);
            assert_eq!(ours.sample_count, theirs.sample_count, "{kind}: samples");
            assert_eq!(
                ours.duration_ns,
                ns(
                    probed.iter().map(|(_, dts, d)| dts + d).max().unwrap(),
                    timescale
                ),
                "{kind}: the track ends where its last sample does"
            );
            assert_eq!(
                ours.video_info.map(|v| v.frame_rate),
                theirs.video_info.map(|v| v.frame_rate),
                "{kind}: frame rate"
            );

            let (ours, theirs) = (rest_of(&mut cut, b), rest_of(&mut whole, a));
            assert!(ours.len() > 10, "{kind}: {} samples", ours.len());
            assert_eq!(
                ours.len(),
                theirs.len(),
                "{kind}: as many samples as the source"
            );
            assert_eq!(ours.len(), probed.len(), "{kind}: as many as ffprobe reads");
            for (n, ((ours, theirs), probed)) in ours.iter().zip(&theirs).zip(&probed).enumerate() {
                let at = format!("{kind} sample {}", n + 1);
                assert_eq!(
                    (&ours.0, ours.4),
                    (&theirs.0, theirs.4),
                    "{at}: bytes, keyframe"
                );
                let (pts, dts, duration) = *probed;
                assert_eq!(
                    (ours.1, ours.2, ours.3),
                    (
                        ns(pts, timescale),
                        ns(dts, timescale),
                        ns(duration, timescale)
                    ),
                    "{at}: pts, dts, duration"
                );
            }
        }
        assert_eq!(
            cut.duration_ns(),
            2_043_151_927,
            "the file lasts as its longest track"
        );
    }

    /// A file whose `moov` holds the first samples and whose fragments hold
    /// the rest — ffmpeg's `frag_keyframe` without `empty_moov` — is read
    /// whole, the `moov`'s samples first: each one's bytes are the source's,
    /// and the picture, whose edit list the remux kept, is timed as there.
    #[test]
    fn a_file_with_samples_in_its_moov_and_in_fragments_reads_them_all() {
        const BOTH: &[u8] =
            include_bytes!("../../../tests/fixtures/tiny_h264_aac_fragmented_moov.mp4");
        let (mut whole, mut cut) = (open(WHOLE), open(BOTH));
        for (kind, track, _) in TRACKS {
            let (a, b) = (track(&whole).unwrap(), track(&cut).unwrap());
            let in_moov = cut.reader.tracks()[&b]
                .trak
                .mdia
                .minf
                .stbl
                .stsz
                .sample_count;
            assert!(in_moov > 0, "{kind}: some samples in the moov");
            let (ours, theirs) = (rest_of(&mut cut, b), rest_of(&mut whole, a));
            assert!(
                ours.len() > in_moov as usize,
                "{kind}: and some in fragments"
            );
            assert_eq!(
                ours.len(),
                theirs.len(),
                "{kind}: as many samples as the source"
            );
            for (n, (ours, theirs)) in ours.iter().zip(&theirs).enumerate() {
                let at = format!("{kind} sample {}", n + 1);
                assert_eq!(
                    (&ours.0, ours.4),
                    (&theirs.0, theirs.4),
                    "{at}: bytes, keyframe"
                );
                if kind == "video" {
                    assert_eq!(ours, theirs, "{at}");
                }
            }
        }
    }

    /// A `moov` whose tables claim billions of samples is read for the ones
    /// the file holds: the count reserves nothing (a constant `stsz` size
    /// has no table behind it), and a sample the tables place past the end
    /// of the file ends the list. The first track's `stsz` is rewritten to a
    /// constant size and a count of `u32::MAX`, its last `stsc` run to
    /// `u32::MAX` samples a chunk and its last `stts` run to two billion
    /// samples; before, opening the file asked for a reservation of
    /// `u32::MAX` samples, and without the end of the file the list went on
    /// for billions.
    #[test]
    fn tables_that_claim_billions_of_samples_list_only_what_the_file_holds() {
        const BOTH: &[u8] =
            include_bytes!("../../../tests/fixtures/tiny_h264_aac_fragmented_moov.mp4");
        let mut file = BOTH.to_vec();
        let at = |file: &[u8], fourcc: &[u8]| {
            file.windows(4)
                .position(|w| w == fourcc)
                .expect("the box is in the file")
        };
        // stsz: fourcc, version and flags, sample_size, sample_count.
        let stsz = at(&file, b"stsz");
        file[stsz + 8..stsz + 12].copy_from_slice(&1_000u32.to_be_bytes());
        file[stsz + 12..stsz + 16].copy_from_slice(&u32::MAX.to_be_bytes());
        // stsc: fourcc, version and flags, entry_count, then 12-byte
        // entries of (first_chunk, samples_per_chunk, description).
        let stsc = at(&file, b"stsc");
        let entries = u32::from_be_bytes(file[stsc + 8..stsc + 12].try_into().unwrap()) as usize;
        assert!(entries > 0, "the first track's chunks are described");
        let last = stsc + 12 + (entries - 1) * 12;
        file[last + 4..last + 8].copy_from_slice(&u32::MAX.to_be_bytes());
        // stts: fourcc, version and flags, entry_count, then 8-byte entries
        // of (sample_count, sample_delta): the last run goes on for two
        // billion samples, which still number within a `u32`.
        let stts = at(&file, b"stts");
        let runs = u32::from_be_bytes(file[stts + 8..stts + 12].try_into().unwrap()) as usize;
        assert!(runs > 0, "the first track's samples are timed");
        let last = stts + 12 + (runs - 1) * 8;
        file[last..last + 4].copy_from_slice(&(u32::MAX / 2).to_be_bytes());

        // The rewritten track's samples are garbage now (a constant size
        // cuts its pictures anywhere), so what is checked is the list.
        let cut = open(&file);
        assert_eq!(cut.fragments.len(), 2, "both tracks are listed");
        for (id, listed) in &cut.fragments {
            assert!(listed.len() > 0, "track {id} lists its samples");
            assert!(
                (listed.len() as usize) < file.len(),
                "track {id}: {} samples, from a {}-byte file",
                listed.len(),
                file.len()
            );
        }
    }

    /// A seek in a fragmented file lands where it does in the file it was
    /// remuxed from, whose video is timed the same, and every track reads
    /// on from there as it does when read from the start.
    #[test]
    fn a_fragmented_file_seeks_as_the_file_it_was_remuxed_from() {
        let from_the_start: Vec<Vec<Seen>> = TRACKS
            .iter()
            .map(|(_, track, _)| {
                let mut cut = open(FRAGMENTED);
                let id = track(&cut).unwrap();
                rest_of(&mut cut, id)
            })
            .collect();
        for target_ms in [0, 250, 900, 1_500, 5_000] {
            for snap in [SeekSnap::Before, SeekSnap::After, SeekSnap::Nearest] {
                let (mut whole, mut cut) = (open(WHOLE), open(FRAGMENTED));
                let at = format!("{target_ms} ms {snap:?}");
                let target = target_ms * 1_000_000;
                let (ours, theirs) = (
                    cut.seek_all_to_time(target, snap).unwrap(),
                    whole.seek_all_to_time(target, snap).unwrap(),
                );
                assert_eq!(
                    (ours.sample_index, ours.time_ns, ours.is_sync),
                    (theirs.sample_index, theirs.time_ns, theirs.is_sync),
                    "{at}"
                );
                let (video, theirs) = (cut.video_track_id(), whole.video_track_id());
                let (ours_video, theirs_video) = (
                    rest_of(&mut cut, video.unwrap()),
                    rest_of(&mut whole, theirs.unwrap()),
                );
                assert_eq!(ours_video, theirs_video, "{at}: video");
                assert_eq!(
                    from_the_start[0][from_the_start[0].len() - ours_video.len()..],
                    ours_video[..],
                    "{at}: video"
                );
                // The audio, sought to the video's landing: from the last
                // sample that starts at or before it.
                let audio = cut.audio_track_id().unwrap();
                let audio = rest_of(&mut cut, audio);
                let all = &from_the_start[1];
                let first = all.iter().rposition(|s| s.1 <= ours.time_ns).unwrap_or(0);
                assert_eq!(audio[..], all[first..], "{at}: audio");
            }
        }
    }

    /// CMAF segments end to end — positions counted from each `moof`
    /// (`default-base-is-moof`), times from each `tfdt` — are read as the
    /// fragment reader reads the same bytes. The crate read every sample at
    /// the start of the file: `AVCC NAL length 1836019574 overruns sample`,
    /// which is the bytes `moov`.
    #[test]
    fn segments_end_to_end_read_as_the_fragment_reader_reads_them() {
        let file = [
            &include_bytes!("../../../tests/fixtures/fmp4/h264/init.mp4")[..],
            include_bytes!("../../../tests/fixtures/fmp4/h264/seg0.m4s"),
            include_bytes!("../../../tests/fixtures/fmp4/h264/seg1.m4s"),
        ]
        .concat();
        let mut demux = open(&file);
        let video = demux.video_track_id().unwrap();
        let ours: Vec<(Vec<u8>, u64, u64, bool)> = rest_of(&mut demux, video)
            .into_iter()
            .map(|(bytes, pts, dts, _, key)| (bytes, pts, dts, key))
            .collect();

        let mut parser = crate::fmp4::FMp4Parser::<VecStore>::video_only();
        let theirs: Vec<(Vec<u8>, u64, u64, bool)> = parser
            .push_all(&file)
            .unwrap()
            .into_iter()
            .map(|(_, unit)| {
                let m = unit.metadata();
                (
                    unit.as_bytes().to_vec(),
                    m.pts.nanos(),
                    m.dts.nanos(),
                    m.is_keyframe(),
                )
            })
            .collect();
        assert!(ours.len() > 10, "{} samples", ours.len());
        assert_eq!(ours.len(), theirs.len(), "as many samples");
        for (n, (ours, theirs)) in ours.iter().zip(&theirs).enumerate() {
            assert_eq!(ours, theirs, "sample {}", n + 1);
        }
    }

    /// A sample read from the file straight into its slot is, to the byte
    /// and to the last field of its metadata, the sample the crate read
    /// into a `Vec` for us to copy.
    #[test]
    fn a_sample_read_into_its_slot_is_the_sample_that_was_copied_there() {
        let mut compared = 0;
        for (name, file) in FILES {
            compared += both_ways(name, file, |_| {});
        }
        assert!(compared > 100, "{compared} samples compared");
    }

    /// NAL lengths of two bytes cannot be converted in place — the Annex-B
    /// form is longer than the sample — and go by way of a kept buffer.
    /// No fixture is written that way, but a sample with four-byte lengths
    /// *is* one with two-byte lengths in which every unit is preceded by
    /// an empty one, as long as no unit reaches 64 kB: so the fixtures are
    /// read as that.
    #[test]
    fn short_nal_lengths_go_by_the_kept_buffer_and_arrive_the_same() {
        let mut compared = 0;
        for (name, file) in &FILES[..3] {
            compared += both_ways(name, file, |demux| {
                assert!(!demux.nal_configs.is_empty(), "{name}: a NAL track");
                for config in demux.nal_configs.values_mut() {
                    assert_eq!(config.length_size, 4);
                    config.length_size = 2;
                }
            });
        }
        assert!(compared > 60, "{compared} samples compared");
    }

    /// The `size` a caller gives bounds the header parse and nothing
    /// else: with less than the file, as long as the `moov` is inside it,
    /// every sample is still read — where it lies is checked against the
    /// reader, not against that number.
    #[test]
    fn a_size_short_of_the_file_still_plays_all_of_it() {
        let mut played = 0;
        for (name, file) in FILES {
            let open =
                |size: usize| Mp4Demux::new(std::io::Cursor::new(file.to_vec()), size as u64);
            let mut whole = open(file.len()).unwrap();
            // The shortest sizes under which the header still parses are
            // the interesting ones; a file whose `moov` is at its end has
            // none, and is skipped.
            let Some(mut short) = [file.len() / 4, file.len() / 2, file.len() - 1]
                .into_iter()
                .find_map(|size| open(size).ok().filter(|demux| !demux.tracks().is_empty()))
            else {
                continue;
            };
            assert!(short.file_len == file.len() as u64, "{name}");
            let tracks: Vec<u32> = whole.tracks().iter().map(|track| track.id).collect();
            for track in tracks {
                loop {
                    let (a, b) = (
                        whole.read_sample(track).unwrap(),
                        short.read_sample(track).unwrap(),
                    );
                    assert_eq!(a.is_some(), b.is_some(), "{name} track {track}");
                    let (Some(a), Some(b)) = (a, b) else { break };
                    assert_eq!(
                        a.buffer.as_bytes(),
                        b.buffer.as_bytes(),
                        "{name} track {track}"
                    );
                }
            }
            played += 1;
        }
        assert!(played > 0, "no fixture opens with a short size");
    }

    /// `file` with the timescale of every `name` box (`mdhd`, `mvhd`) zero.
    fn zero_timescales(file: &[u8], name: &[u8; 4]) -> Vec<u8> {
        let mut file = file.to_vec();
        let mut found = 0;
        let mut at = 0;
        while let Some(i) = file[at..].windows(4).position(|w| w == name) {
            let name_at = at + i;
            // version(1) flags(3), then two times of 4 bytes (version 0)
            // or 8 (version 1), then the timescale.
            let times = if file[name_at + 4] == 1 { 16 } else { 8 };
            let timescale = name_at + 8 + times;
            file[timescale..timescale + 4].fill(0);
            found += 1;
            at = name_at + 4;
        }
        assert!(found > 0, "no {} box", String::from_utf8_lossy(name));
        file
    }

    /// A timescale of zero is a header saying nothing about time, not a
    /// division by zero inside `Mp4Demux::new` (#550).
    #[test]
    fn a_zero_timescale_is_no_duration_not_a_panic() {
        for (name, file) in FILES {
            let file = zero_timescales(file, b"mdhd");
            let demux = Mp4Demux::new(std::io::Cursor::new(file.clone()), file.len() as u64)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            for track in demux.tracks() {
                assert_eq!(track.duration_ns, 0, "{name}: track {}", track.id);
                if let Some(video) = &track.video_info {
                    assert_eq!(video.frame_rate, None, "{name}: track {}", track.id);
                }
            }

            let file = zero_timescales(&file, b"mvhd");
            let demux = Mp4Demux::new(std::io::Cursor::new(file.clone()), file.len() as u64)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(demux.duration_ns(), 0, "{name}: unknown");
        }
    }

    /// The durations the header states are read as the crate read them.
    #[test]
    fn a_header_duration_is_its_ticks_over_its_timescale() {
        assert_eq!(header_duration_ns(90_000, 90_000), 1_000_000_000);
        assert_eq!(header_duration_ns(1, 3), 333_333_333);
        assert_eq!(header_duration_ns(u64::MAX, 1), u64::MAX, "saturates");
        assert_eq!(header_duration_ns(5, 0), 0);
        assert_eq!(header_frame_rate(10, 1000, 1000), Some(10.0));
        assert_eq!(header_frame_rate(10, 0, 1000), None);
    }

    /// A table that puts a sample past the end of the file is refused
    /// before a slot is sized by it.
    #[test]
    fn a_sample_the_file_does_not_hold_is_an_error() {
        let (_, file) = FILES[0];
        let mut demux =
            Mp4Demux::new(std::io::Cursor::new(file.to_vec()), file.len() as u64).unwrap();
        demux.file_len = 64;
        let track = demux.tracks()[0].id;
        let error = demux.read_sample(track).unwrap_err().to_string();
        assert!(error.contains("lies outside the file"), "{error}");
    }

    #[test]
    fn test_mp4_codec_display() {
        assert_eq!(format!("{}", Mp4Codec::H264), "H.264/AVC");
        assert_eq!(format!("{}", Mp4Codec::H265), "H.265/HEVC");
        assert_eq!(format!("{}", Mp4Codec::Vp9), "VP9");
        assert_eq!(format!("{}", Mp4Codec::Aac), "AAC");
        assert_eq!(format!("{}", Mp4Codec::Ttxt), "TTXT");
    }

    #[test]
    fn test_mp4_codec_classification() {
        assert!(Mp4Codec::H264.is_video());
        assert!(Mp4Codec::H265.is_video());
        assert!(Mp4Codec::Vp9.is_video());
        assert!(!Mp4Codec::Aac.is_video());

        assert!(Mp4Codec::Aac.is_audio());
        assert!(Mp4Codec::Ac3.is_audio());
        assert!(Mp4Codec::Eac3.is_audio());
        assert!(!Mp4Codec::H264.is_audio());

        assert!(Mp4Codec::Ttxt.is_subtitle());
        assert!(!Mp4Codec::H264.is_subtitle());
    }

    #[test]
    fn test_sample_rate_from_index() {
        assert_eq!(
            Mp4Demux::<std::io::Cursor<Vec<u8>>>::sample_rate_from_index(
                mp4::SampleFreqIndex::Freq44100
            ),
            44100
        );
        assert_eq!(
            Mp4Demux::<std::io::Cursor<Vec<u8>>>::sample_rate_from_index(
                mp4::SampleFreqIndex::Freq48000
            ),
            48000
        );
        assert_eq!(
            Mp4Demux::<std::io::Cursor<Vec<u8>>>::sample_rate_from_index(
                mp4::SampleFreqIndex::Freq96000
            ),
            96000
        );
    }

    #[test]
    fn test_mp4_track_type_from() {
        assert_eq!(Mp4TrackType::from(TrackType::Video), Mp4TrackType::Video);
        assert_eq!(Mp4TrackType::from(TrackType::Audio), Mp4TrackType::Audio);
        assert_eq!(
            Mp4TrackType::from(TrackType::Subtitle),
            Mp4TrackType::Subtitle
        );
    }

    #[test]
    fn test_mp4_codec_from_media_type() {
        assert_eq!(Mp4Codec::from(MediaType::H264), Mp4Codec::H264);
        assert_eq!(Mp4Codec::from(MediaType::H265), Mp4Codec::H265);
        assert_eq!(Mp4Codec::from(MediaType::VP9), Mp4Codec::Vp9);
        assert_eq!(Mp4Codec::from(MediaType::AAC), Mp4Codec::Aac);
        assert_eq!(Mp4Codec::from(MediaType::TTXT), Mp4Codec::Ttxt);
    }

    type TestDemux = Mp4Demux<std::io::Cursor<Vec<u8>>>;

    fn test_avc_config() -> crate::codec::annexb::NalConfig {
        crate::codec::annexb::NalConfig {
            length_size: 4,
            params: vec![vec![0x67, 0x42, 0x00, 0x1F], vec![0x68, 0xCE, 0x3C, 0x80]],
        }
    }

    #[test]
    fn avcc_sync_sample_gets_in_band_parameter_sets() {
        // One IDR NAL, 4-byte length prefix.
        let sample = [0u8, 0, 0, 2, 0x65, 0xAA];
        let out = TestDemux::avcc_sample_to_annex_b(&test_avc_config(), &sample, true).unwrap();

        let types: Vec<u8> = crate::codec::annexb::nal_units(&out)
            .map(|n| n.nal_type())
            .collect();
        assert_eq!(types, vec![7, 8, 5], "SPS, PPS, then the slice");
    }

    #[test]
    fn avcc_delta_sample_converts_without_prefix() {
        let sample = [0u8, 0, 0, 3, 0x41, 0x9A, 0x02];
        let out = TestDemux::avcc_sample_to_annex_b(&test_avc_config(), &sample, false).unwrap();
        assert_eq!(out, vec![0, 0, 0, 1, 0x41, 0x9A, 0x02]);
    }

    #[test]
    fn avcc_truncated_sample_errors() {
        // Length prefix claims 9 bytes; only 1 remains.
        let sample = [0u8, 0, 0, 9, 0x41];
        assert!(TestDemux::avcc_sample_to_annex_b(&test_avc_config(), &sample, false).is_err());
    }

    // 10 samples of 100 ticks, then 5 of 200 ticks: track spans 0..2000.
    const STTS: [(u32, u32); 2] = [(10, 100), (5, 200)];

    #[test]
    fn stts_locate_finds_containing_sample() {
        assert_eq!(stts_locate(STTS, 0), Some((1, 0)));
        assert_eq!(
            stts_locate(STTS, 99),
            Some((1, 0)),
            "mid-sample rounds down"
        );
        assert_eq!(stts_locate(STTS, 100), Some((2, 100)));
        assert_eq!(stts_locate(STTS, 999), Some((10, 900)), "last of first run");
        assert_eq!(
            stts_locate(STTS, 1000),
            Some((11, 1000)),
            "first of second run"
        );
        assert_eq!(stts_locate(STTS, 1350), Some((12, 1200)));
    }

    #[test]
    fn stts_locate_clamps_past_the_end() {
        assert_eq!(
            stts_locate(STTS, 5000),
            Some((15, 1800)),
            "clamps to last sample"
        );
        assert_eq!(stts_locate([], 0), None, "no samples");
        assert_eq!(
            stts_locate([(0, 100)], 50),
            None,
            "empty runs carry no samples"
        );
    }

    #[test]
    fn stts_time_of_inverts_locate() {
        assert_eq!(stts_time_of(STTS, 1), Some(0));
        assert_eq!(stts_time_of(STTS, 10), Some(900));
        assert_eq!(stts_time_of(STTS, 11), Some(1000));
        assert_eq!(stts_time_of(STTS, 15), Some(1800));
        assert_eq!(stts_time_of(STTS, 16), None, "past the end");
    }

    /// #265: the seek tables are in decode time, the emitted timestamps in
    /// composition time, and the landing has to be reported on the second.
    #[test]
    fn ctts_offset_of_walks_the_runs() {
        // Three samples offset by two frame durations (a typical B-frame
        // reorder delay), then five with no offset.
        const CTTS: [(u32, i32); 2] = [(3, 200), (5, 0)];
        assert_eq!(ctts_offset_of(CTTS, 1), 200);
        assert_eq!(ctts_offset_of(CTTS, 3), 200);
        assert_eq!(ctts_offset_of(CTTS, 4), 0);
        assert_eq!(ctts_offset_of(CTTS, 8), 0);
    }

    #[test]
    fn a_track_without_ctts_composes_at_its_decode_time() {
        // No ctts box at all — the common case, and the one where the old
        // DTS-only arithmetic happened to be right.
        assert_eq!(ctts_offset_of([], 1), 0);
        // Past the last run: no reordering left to describe.
        assert_eq!(ctts_offset_of([(2u32, 300i32)], 9), 0);
    }

    #[test]
    fn a_negative_ctts_offset_is_honoured() {
        // Version-1 ctts allows negative offsets (composition before decode).
        assert_eq!(ctts_offset_of([(4u32, -150i32)], 2), -150);
    }

    /// #304: `start_time` is decode time; composition is decode + ctts.
    #[test]
    fn a_sample_is_presented_at_decode_time_plus_its_ctts_offset() {
        // 90 kHz, 24 fps (3750 ticks a frame): a P frame decoded at 1 s and
        // shown three frames later, as in a B-frame pyramid.
        assert_eq!(
            sample_times_ns(90_000, 11_250, 0, 90_000),
            Some((1_125_000_000, 1_000_000_000))
        );
    }

    #[test]
    fn a_sample_without_ctts_has_equal_pts_and_dts() {
        assert_eq!(
            sample_times_ns(45_000, 0, 0, 90_000),
            Some((500_000_000, 500_000_000))
        );
    }

    #[test]
    fn a_negative_composition_time_clamps_to_zero() {
        // Version-1 ctts on the first frame, with no edit list to shift it.
        assert_eq!(sample_times_ns(0, -3_750, 0, 90_000), Some((0, 0)));
        assert_eq!(
            sample_times_ns(3_750, -3_750, 0, 90_000),
            Some((0, 41_666_666))
        );
    }

    /// The edit list is what puts an x264 file's first frame at zero: ffmpeg
    /// writes the first frame's ctts offset as the first edit's media time.
    #[test]
    fn the_edit_shift_brings_the_first_frame_to_zero() {
        // 15360 Hz, 30 fps (512 ticks a frame), two frames of reorder delay.
        assert_eq!(sample_times_ns(0, 1024, 1024, 15_360), Some((0, 0)));
        // The next frame decoded is a P frame shown third: composition 2560,
        // presented at 1536 (100 ms). Its decode time clamps to zero.
        assert_eq!(
            sample_times_ns(512, 2048, 1024, 15_360),
            Some((100_000_000, 0))
        );
    }

    /// What the clamp leaves a consumer to rely on. An x264-style stream:
    /// 512 ticks a frame, decoded I P B B P B B, two frames of reorder delay,
    /// and the edit list taking those two frames back off.
    #[test]
    fn under_an_edit_shift_the_dts_neither_runs_backwards_nor_passes_the_pts() {
        const FRAME: i64 = 512;
        const DELAY: i64 = 2;
        // Where each frame is shown, in the order it is decoded.
        let shown = [0i64, 3, 1, 2, 6, 4, 5];
        let mut last_dts = 0;
        for (decoded, shown) in shown.into_iter().enumerate() {
            let decoded = decoded as i64;
            let ctts = (shown - decoded + DELAY) * FRAME;
            let (pts, dts) =
                sample_times_ns((decoded * FRAME) as u64, ctts as i32, DELAY * FRAME, 15_360)
                    .unwrap();
            assert_eq!(pts, shown as u64 * 100_000_000 / 3, "frame {decoded}");
            assert!(dts <= pts, "frame {decoded}: DTS {dts} is past PTS {pts}");
            assert!(dts >= last_dts, "frame {decoded}: DTS ran backwards");
            last_dts = dts;
        }
        // The frames decoded at or before the origin are the ones that tie at
        // zero; the first one decoded after it is the first to move.
        assert_eq!(
            sample_times_ns(1024, 512, 1024, 15_360),
            Some((33_333_333, 0))
        );
        assert!(sample_times_ns(1536, 512, 1024, 15_360).unwrap().1 > 0);
    }

    /// The x264 case: the edit's media time is the keyframes' ctts offset,
    /// so a keyframe is presented at its decode time and the target is
    /// already on the decode clock.
    #[test]
    fn a_seek_target_is_unchanged_when_the_edit_cancels_the_reorder_delay() {
        assert_eq!(seek_target_on_decode_clock(15_360, 1024, 1024), 15_360);
        assert_eq!(seek_target_on_decode_clock(15_360, 0, 0), 15_360);
    }

    /// Audio delayed 100 ms by a leading empty edit (shift −4800 at 48 kHz):
    /// the sample heard at 1 s is the one decoded at 900 ms.
    #[test]
    fn a_seek_target_behind_an_empty_edit_is_looked_up_that_much_earlier() {
        assert_eq!(seek_target_on_decode_clock(48_000, -4_800, 0), 43_200);
        // Inside the silence the edit inserts, the first sample is the answer.
        assert_eq!(seek_target_on_decode_clock(2_400, -4_800, 0), 0);
        // Opus pre-skip is the other direction: 312 samples are never heard.
        assert_eq!(seek_target_on_decode_clock(48_000, 312, 0), 48_312);
    }

    /// B frames and no edit list: a keyframe is shown one reorder delay after
    /// it is decoded, so the target comes back by that delay.
    #[test]
    fn a_seek_target_on_a_reordered_track_comes_back_by_the_keyframe_offset() {
        assert_eq!(seek_target_on_decode_clock(90_000, 0, 3_750), 86_250);
        assert_eq!(seek_target_on_decode_clock(1_000, 0, 3_750), 0);
    }

    #[test]
    fn a_zero_timescale_has_no_times() {
        assert_eq!(sample_times_ns(1_000, 0, 0, 0), None);
    }

    #[test]
    fn a_media_edit_is_the_shift() {
        assert_eq!(edit_shift_ticks([(165_267, 512)], 15_360, 1_000), 512);
        assert_eq!(edit_shift_ticks([], 15_360, 1_000), 0, "no edit list");
    }

    #[test]
    fn a_leading_empty_edit_delays_the_presentation() {
        // 100 ms of nothing (movie timescale 1000), then the media from its
        // start: the track's samples are presented 100 ms late.
        assert_eq!(
            edit_shift_ticks([(100, -1), (145_074, 0)], 48_000, 1_000),
            -4_800
        );
    }

    #[test]
    fn only_empty_edits_mean_no_shift() {
        assert_eq!(edit_shift_ticks([(100, -1)], 48_000, 1_000), 0);
        // A zero movie timescale cannot convert the delay; it is dropped.
        assert_eq!(edit_shift_ticks([(100, -1), (0, 312)], 48_000, 0), 312);
    }

    #[test]
    fn an_empty_edit_reads_as_minus_one_in_both_box_versions() {
        assert_eq!(elst_media_time(0, u32::MAX as u64), -1);
        assert_eq!(elst_media_time(1, u64::MAX), -1);
        assert_eq!(elst_media_time(0, 512), 512);
        assert_eq!(elst_media_time(1, 512), 512);
    }

    #[test]
    fn snap_to_sync_snaps_backwards() {
        let stss = [1u32, 6, 11];
        assert_eq!(
            snap_to_sync(Some(&stss), 6),
            (6, true),
            "already a keyframe"
        );
        assert_eq!(snap_to_sync(Some(&stss), 9), (6, true), "snaps back");
        assert_eq!(snap_to_sync(Some(&stss), 15), (11, true));
        assert_eq!(
            snap_to_sync(None, 7),
            (7, true),
            "no stss: everything is sync"
        );
    }

    #[test]
    fn asc_synthesis_matches_the_spec_layout() {
        // AAC-LC (2), 48 kHz (index 3), stereo (2):
        // 00010 0011 0010 000 → 0x11 0x90.
        assert_eq!(synthesize_asc(2, 3, 2), Some(vec![0x11, 0x90]));
        // AAC-LC, 44.1 kHz (index 4), mono (1): 00010 0100 0001 000.
        assert_eq!(synthesize_asc(2, 4, 1), Some(vec![0x12, 0x08]));
    }

    #[test]
    fn asc_synthesis_refuses_escape_encodings() {
        assert_eq!(synthesize_asc(31, 3, 2), None, "object-type escape");
        assert_eq!(synthesize_asc(2, 15, 2), None, "explicit frequency");
        assert_eq!(synthesize_asc(0, 3, 2), None, "null object type");
    }

    #[test]
    fn adts_header_round_trips_its_fields() {
        let info = Mp4AudioInfo {
            sample_rate: 48000,
            channels: 2,
            object_type: Some(2),
            freq_index: Some(3),
            channel_config: Some(2),
            audio_specific_config: synthesize_asc(2, 3, 2),
            codec_private: None,
        };
        let header = info.adts_header(100).unwrap();

        assert_eq!(header[0], 0xFF);
        assert_eq!(header[1], 0xF1, "MPEG-4, layer 0, no CRC");
        assert_eq!(header[2] >> 6, 1, "profile = object type - 1");
        assert_eq!((header[2] >> 2) & 0xF, 3, "frequency index");
        let chan = ((header[2] & 0x1) << 2) | (header[3] >> 6);
        assert_eq!(chan, 2, "channel configuration");
        let len =
            ((header[3] as u16 & 0x3) << 11) | ((header[4] as u16) << 3) | (header[5] as u16 >> 5);
        assert_eq!(len, 107, "13-bit length includes the header");
    }

    #[test]
    fn adts_header_needs_esds_and_a_representable_length() {
        let no_esds = Mp4AudioInfo {
            sample_rate: 44100,
            channels: 2,
            object_type: None,
            freq_index: None,
            channel_config: None,
            audio_specific_config: None,
            codec_private: None,
        };
        assert_eq!(no_esds.adts_header(100), None);

        let info = Mp4AudioInfo {
            sample_rate: 48000,
            channels: 2,
            object_type: Some(2),
            freq_index: Some(3),
            channel_config: Some(2),
            audio_specific_config: None,
            codec_private: None,
        };
        assert!(info.adts_header(0x1FFF - 6).is_none(), "overflows 13 bits");
        assert!(info.adts_header(0x1FFF - 7).is_some());
    }

    #[test]
    fn snap_to_sync_before_first_keyframe_goes_forward() {
        // Pathological file whose first sync sample is not sample 1: nothing
        // before it is decodable, so the seek moves forward.
        let stss = [4u32, 8];
        assert_eq!(snap_to_sync(Some(&stss), 2), (4, true));
    }

    #[test]
    fn snap_to_sync_after_snaps_forward() {
        let stss = [1u32, 6, 11];
        assert_eq!(
            snap_to_sync_after(Some(&stss), 6),
            (6, true),
            "already a keyframe"
        );
        assert_eq!(
            snap_to_sync_after(Some(&stss), 9),
            (11, true),
            "snaps forward"
        );
        assert_eq!(
            snap_to_sync_after(Some(&stss), 15),
            (11, true),
            "past the last keyframe clamps back"
        );
        assert_eq!(
            snap_to_sync_after(Some(&stss), 2),
            (6, true),
            "between the first two"
        );
        assert_eq!(
            snap_to_sync_after(None, 7),
            (7, true),
            "no stss: everything is sync"
        );
        assert_eq!(
            snap_to_sync_after(Some(&[]), 7),
            (7, false),
            "empty stss: nothing to snap to"
        );
    }
}
