//! DASH (Dynamic Adaptive Streaming over HTTP) output sink.
//!
//! This module provides the [`DashSink`] element for outputting media
//! as DASH streams with MPD (Media Presentation Description) manifests.
//!
//! # DASH Overview
//!
//! DASH segments media into `.m4s` (fragmented MP4) files and generates
//! an MPD manifest that players use to discover and download segments.
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────┐
//! │                        DASH Structure                           │
//! ├─────────────────────────────────────────────────────────────────┤
//! │  output_dir/                                                     │
//! │    ├── manifest.mpd       (MPD manifest)                        │
//! │    ├── init.mp4           (Initialization segment)              │
//! │    ├── chunk_000001.m4s   (Media segment)                       │
//! │    ├── chunk_000002.m4s                                         │
//! │    └── chunk_000003.m4s                                         │
//! └─────────────────────────────────────────────────────────────────┘
//! ```
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::elements::streaming::{DashSink, DashConfig};
//!
//! let config = DashConfig {
//!     output_dir: "/var/www/stream".into(),
//!     segment_duration: 4.0,
//!     ..Default::default()
//! };
//!
//! let sink = DashSink::new(config)?;
//! pipeline.add_sink("dash", sink);
//! ```

use std::collections::VecDeque;
use std::fs;
use std::io::Write;
use std::path::PathBuf;

use quick_xml::Writer;
use quick_xml::events::{BytesDecl, BytesEnd, BytesStart, Event};

use super::segment::{SegmentBoundaryDetector, SegmentInfo, SegmentWriter, replace_file};
use crate::element::{ConsumeContext, ExecutionHints, Sink};
use crate::error::{Error, Result};

/// DASH output sink configuration.
#[derive(Debug, Clone)]
pub struct DashConfig {
    /// Output directory for segments and manifests.
    pub output_dir: PathBuf,
    /// Target segment duration in seconds (default: 4.0).
    pub segment_duration: f64,
    /// Number of segments a live stream lists (default: 5); 0 keeps every
    /// one. A segment that leaves the list stays on disk for one window
    /// more, for a client that read the manifest before, so up to twice
    /// this many are on disk. A static manifest (`is_live: false`) keeps
    /// every segment whatever this says: it is the whole recording (#553).
    pub segment_window: u32,
    /// Manifest filename (default: "manifest.mpd").
    pub manifest_name: String,
    /// Segment filename prefix (default: "chunk").
    pub segment_prefix: String,
    /// Initialization segment filename (default: "init.mp4").
    pub init_segment_name: String,
    /// Whether this is a live stream (dynamic) or VOD (static). A live
    /// stream's last manifest, the one [`Sink::finish`] writes, is static:
    /// it says the stream ended (#749).
    pub is_live: bool,
    /// Minimum buffer time in seconds (default: 6.0).
    pub min_buffer_time: f64,
    /// Suggested presentation delay for live (default: 10.0).
    pub suggested_presentation_delay: f64,
    /// Adaptation sets.
    pub adaptation_sets: Vec<DashAdaptationSet>,
    /// DASH profile (default: "urn:mpeg:dash:profile:isoff-live:2011").
    pub profile: String,
}

impl Default for DashConfig {
    fn default() -> Self {
        Self {
            output_dir: PathBuf::from("."),
            segment_duration: 4.0,
            segment_window: 5,
            manifest_name: "manifest.mpd".to_string(),
            segment_prefix: "chunk".to_string(),
            init_segment_name: "init.mp4".to_string(),
            is_live: false,
            min_buffer_time: 6.0,
            suggested_presentation_delay: 10.0,
            adaptation_sets: Vec::new(),
            profile: "urn:mpeg:dash:profile:isoff-live:2011".to_string(),
        }
    }
}

/// DASH adaptation set configuration.
#[derive(Debug, Clone)]
pub struct DashAdaptationSet {
    /// Adaptation set ID.
    pub id: u32,
    /// Content type ("video", "audio", "text").
    pub content_type: String,
    /// MIME type (e.g., "video/mp4", "audio/mp4").
    pub mime_type: String,
    /// Codec string (e.g., "avc1.64001f").
    pub codecs: String,
    /// Representations (quality levels).
    pub representations: Vec<DashRepresentation>,
}

impl DashAdaptationSet {
    /// Create a video adaptation set.
    pub fn video(id: u32, codecs: &str) -> Self {
        Self {
            id,
            content_type: "video".to_string(),
            mime_type: "video/mp4".to_string(),
            codecs: codecs.to_string(),
            representations: Vec::new(),
        }
    }

    /// Create an audio adaptation set.
    pub fn audio(id: u32, codecs: &str) -> Self {
        Self {
            id,
            content_type: "audio".to_string(),
            mime_type: "audio/mp4".to_string(),
            codecs: codecs.to_string(),
            representations: Vec::new(),
        }
    }

    /// Add a representation.
    pub fn with_representation(mut self, rep: DashRepresentation) -> Self {
        self.representations.push(rep);
        self
    }
}

/// DASH representation (quality level).
#[derive(Debug, Clone)]
pub struct DashRepresentation {
    /// Representation ID.
    pub id: String,
    /// Bandwidth in bits per second.
    pub bandwidth: u32,
    /// Video width (for video).
    pub width: Option<u32>,
    /// Video height (for video).
    pub height: Option<u32>,
    /// Frame rate (for video, e.g., "30/1").
    pub frame_rate: Option<String>,
    /// Audio sample rate (for audio).
    pub sample_rate: Option<u32>,
    /// Audio channels (for audio).
    pub channels: Option<u32>,
}

impl DashRepresentation {
    /// Create a video representation.
    pub fn video(id: &str, bandwidth: u32, width: u32, height: u32) -> Self {
        Self {
            id: id.to_string(),
            bandwidth,
            width: Some(width),
            height: Some(height),
            frame_rate: None,
            sample_rate: None,
            channels: None,
        }
    }

    /// Create an audio representation.
    pub fn audio(id: &str, bandwidth: u32, sample_rate: u32, channels: u32) -> Self {
        Self {
            id: id.to_string(),
            bandwidth,
            width: None,
            height: None,
            frame_rate: None,
            sample_rate: Some(sample_rate),
            channels: Some(channels),
        }
    }

    /// Set frame rate.
    pub fn with_frame_rate(mut self, frame_rate: &str) -> Self {
        self.frame_rate = Some(frame_rate.to_string());
        self
    }
}

/// DASH output sink.
///
/// Receives fragmented MP4 data and splits it into segments with an MPD manifest.
///
/// # Input Requirements
///
/// The input should be fragmented MP4 (fMP4) data. For raw encoded data,
/// use an fMP4 muxer before this element.
///
/// # Output
///
/// Creates:
/// - `manifest.mpd` - MPD manifest
/// - `init.mp4` - Initialization segment (codec parameters)
/// - `chunk_XXXXXX.m4s` - Media segments
///
/// # Timeline
///
/// The manifest's `SegmentTimeline` counts the stream's own timestamps in
/// nanoseconds, so like the fragments' `tfdt` (in each track's timescale)
/// it starts where the stream does, not at zero, and its
/// `presentationTimeOffset` is the first segment's start: presentation
/// time zero is where the stream began, whatever its first timestamp was.
/// Equal segments back to back are one `S` with a repeat count (`r`), so a
/// regular stream's manifest stays one line a Representation however long
/// it runs (#669).
///
/// A break in the timeline, a buffer flagged
/// [`DISCONT`](crate::metadata::BufferFlags) or one more than a segment
/// behind the last (#355), ends the segment there and starts a `Period`
/// with its own `presentationTimeOffset` (#751): one timeline cannot hold
/// timestamps that went back, and a jump forward would stretch the segment
/// before it over the gap. Each Period starts where the one before it
/// ends, so the presentation plays across the break as an HLS playlist
/// does across `#EXT-X-DISCONTINUITY`, and a static manifest's
/// `mediaPresentationDuration` is where the last one ends.
///
/// # Live
///
/// A live manifest is `type="dynamic"`. Its `availabilityStartTime` is the
/// wall clock when the first media buffer arrived (#750), the moment
/// presentation time zero stands for, and a Period after a break starts no
/// sooner than its own first buffer arrived, so a client that places a
/// segment by that clock does not ask for it before it is written. The
/// manifest [`Sink::finish`] writes is `type="static"`, with the
/// presentation's duration and no `minimumUpdatePeriod` (#749): a dynamic
/// one reads as still running, and a client keeps asking for the segment
/// after the last.
pub struct DashSink {
    /// Configuration.
    config: DashConfig,
    /// Segment writer.
    segment_writer: SegmentWriter,
    /// Segment boundary detector.
    boundary_detector: SegmentBoundaryDetector,
    /// Recent segments for manifest.
    segments: VecDeque<SegmentInfo>,
    /// Files of segments that left a live window, kept for one window more
    /// before they are deleted (#553, before review).
    retired: VecDeque<PathBuf>,
    /// Current buffer for accumulating data.
    current_buffer: Vec<u8>,
    /// Current segment start PTS.
    current_pts: i64,
    /// Last keyframe PTS.
    last_keyframe_pts: Option<i64>,
    /// Segment sequence number (1-based for DASH).
    segment_number: u64,
    /// Whether we've received initialization data.
    has_init_segment: bool,
    /// Whether we've written the first media segment.
    first_segment: bool,
    /// Statistics: total segments written.
    total_segments: u64,
    /// Statistics: total bytes written.
    total_bytes: u64,
    /// A live manifest's `availabilityStartTime`, in nanoseconds since the
    /// Unix epoch: the wall clock when the first media buffer arrived,
    /// rounded up to the millisecond it is written in (#750). `None` before
    /// then, and for a static manifest. It was the wall clock in `new`, so
    /// every segment was announced as long before it was written as the
    /// pipeline took to start.
    availability_start: Option<u64>,
    /// The durations of every segment listed, summed, for [`DashStats`].
    total_duration: f64,
    /// The manifest's Periods, oldest first: the first opens with the first
    /// segment, and each break in the timeline opens another (#751). Kept
    /// apart from `segments` because a live window slides past a Period's
    /// first segment, and its `presentationTimeOffset` must not move with
    /// it (#669); one goes when the window lists none of its segments.
    periods: VecDeque<DashPeriod>,
    /// The stream ended: the manifest `finalize` writes is the last, and
    /// says so (#749).
    finished: bool,
}

/// One `Period` of the manifest: a stretch of the stream on one timeline
/// (#751).
#[derive(Debug, Clone, Copy)]
struct DashPeriod {
    /// `Period@id`: how many Periods were opened before it, so a live
    /// window that drops one leaves the others' ids as they were.
    id: u64,
    /// `Period@start`: where it starts in the presentation, in nanoseconds.
    start: i64,
    /// Where its first segment starts on the stream's timeline, in
    /// nanoseconds: its `presentationTimeOffset`, the timestamp at `start`.
    origin: i64,
    /// Its first segment's sequence number. The segments from there to the
    /// next Period's first are its own.
    first_sequence: u64,
}

/// A Period and the segments the manifest lists in it, in order.
struct Listing<'a> {
    period: &'a DashPeriod,
    /// Never empty.
    segments: Vec<&'a SegmentInfo>,
}

impl Listing<'_> {
    /// Where the Period's first listed segment starts in the presentation,
    /// in nanoseconds: past `Period@start` once a live window has slid into
    /// it.
    fn start(&self) -> i64 {
        let first = self
            .segments
            .first()
            .map_or(self.period.origin, |segment| segment.start_pts);
        self.period.start + (first - self.period.origin)
    }

    /// Where the Period's last listed segment ends in the presentation, in
    /// nanoseconds.
    fn end(&self) -> i64 {
        let last = self
            .segments
            .last()
            .map_or(self.period.origin, |segment| segment.end_pts);
        self.period.start + (last - self.period.origin)
    }

    /// The segments as `SegmentTimeline` runs (#669): a segment as long as
    /// the run before it, starting where that run ends, is one more repeat
    /// of it. A static manifest lists the whole recording and is written
    /// again at every cut, and one `S` per segment made a day of
    /// four-second segments 21,600 lines a Representation. Segments cut at
    /// a fixed duration on regular keyframes are one line now; irregular
    /// ones (keyframes at scene cuts) are still one each.
    fn timeline(&self) -> Vec<TimelineRun> {
        let mut runs: Vec<TimelineRun> = Vec::new();
        for segment in &self.segments {
            let duration = segment.end_pts - segment.start_pts;
            match runs.last_mut() {
                Some(run) if run.duration == duration && run.end() == segment.start_pts => {
                    run.repeat += 1;
                }
                _ => runs.push(TimelineRun {
                    start: segment.start_pts,
                    duration,
                    repeat: 0,
                }),
            }
        }
        runs
    }
}

/// One `S` of a `SegmentTimeline`: `repeat + 1` segments of `duration`
/// nanoseconds each, back to back from `start` (#669).
#[derive(Debug, Clone, Copy)]
struct TimelineRun {
    start: i64,
    duration: i64,
    /// The `S@r`: how many segments follow the first.
    repeat: i64,
}

impl TimelineRun {
    /// Where the run's last segment ends.
    fn end(&self) -> i64 {
        self.start + self.duration * (self.repeat + 1)
    }
}

impl DashSink {
    /// Create a new DASH sink.
    pub fn new(config: DashConfig) -> Result<Self> {
        // Create output directory
        fs::create_dir_all(&config.output_dir).map_err(|e| {
            Error::Element(format!(
                "Failed to create DASH output directory {:?}: {}",
                config.output_dir, e
            ))
        })?;

        let segment_writer =
            SegmentWriter::new(config.output_dir.clone(), &config.segment_prefix, "m4s")?;

        let boundary_detector = SegmentBoundaryDetector::new(config.segment_duration);

        Ok(Self {
            config,
            segment_writer,
            boundary_detector,
            segments: VecDeque::new(),
            retired: VecDeque::new(),
            current_buffer: Vec::with_capacity(1024 * 1024), // 1MB initial
            current_pts: 0,
            last_keyframe_pts: None,
            segment_number: 1,
            has_init_segment: false,
            first_segment: true,
            total_segments: 0,
            total_bytes: 0,
            availability_start: None,
            total_duration: 0.0,
            periods: VecDeque::new(),
            finished: false,
        })
    }

    /// Write initialization segment.
    ///
    /// Call this once with the codec initialization data (SPS/PPS for H.264,
    /// or the moov atom for fMP4).
    pub fn write_init_segment(&mut self, data: &[u8]) -> Result<()> {
        let init_path = self.config.output_dir.join(&self.config.init_segment_name);
        let mut file = fs::File::create(&init_path).map_err(|e| {
            Error::Element(format!(
                "Failed to create init segment {:?}: {}",
                init_path, e
            ))
        })?;

        file.write_all(data)
            .map_err(|e| Error::Element(format!("Failed to write init segment: {}", e)))?;

        self.has_init_segment = true;
        self.total_bytes += data.len() as u64;

        Ok(())
    }

    /// Write the MPD manifest.
    fn write_manifest(&self) -> Result<()> {
        let manifest_path = self.config.output_dir.join(&self.config.manifest_name);
        replace_file(&manifest_path, self.generate_mpd()?.as_bytes())
    }

    /// Generate MPD manifest content.
    fn generate_mpd(&self) -> Result<String> {
        let mut buffer = Vec::new();
        let mut writer = Writer::new_with_indent(&mut buffer, ' ', 2);

        // XML declaration
        writer
            .write_event(Event::Decl(BytesDecl::new("1.0", Some("UTF-8"), None)))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        // MPD element
        let mut mpd = BytesStart::new("MPD");
        mpd.push_attribute(("xmlns", "urn:mpeg:dash:schema:mpd:2011"));
        mpd.push_attribute(("xmlns:xsi", "http://www.w3.org/2001/XMLSchema-instance"));
        mpd.push_attribute((
            "xsi:schemaLocation",
            "urn:mpeg:dash:schema:mpd:2011 DASH-MPD.xsd",
        ));
        mpd.push_attribute(("profiles", self.config.profile.as_str()));

        let listed = self.listed_periods();
        // A live stream's manifest is dynamic until the stream ends, and
        // the last one is static (#749), as ffmpeg's DASH muxer writes it.
        // A dynamic manifest says more is coming: ffmpeg, reading a
        // finished live output that said so, asked for the segment after
        // the last listed one, and the one after that, without end.
        if self.config.is_live && !self.finished {
            mpd.push_attribute(("type", "dynamic"));
            // A dynamic manifest must state it. Before the first media
            // there is no segment to announce, so the time of writing
            // announces nothing.
            let start = self.availability_start.unwrap_or_else(wall_clock);
            mpd.push_attribute((
                "availabilityStartTime",
                super::m3u8::format_date_time(start).as_str(),
            ));
            mpd.push_attribute((
                "suggestedPresentationDelay",
                format!("PT{}S", self.config.suggested_presentation_delay).as_str(),
            ));
            mpd.push_attribute((
                "minimumUpdatePeriod",
                format!("PT{}S", self.config.segment_duration).as_str(),
            ));
            // What the window holds: without it a client reads the time
            // shift as unbounded, and may start further back than is kept.
            // From where the first listed segment starts to where the last
            // one ends: a sum of the durations would leave out the wait
            // between two Periods (#864). With nothing listed (a stream
            // that ended before its first segment) there is no window to
            // state (#680).
            if self.config.segment_window > 0
                && let (Some(first), Some(last)) = (listed.first(), listed.last())
            {
                let window = (last.end() - first.start()) as f64 / 1e9;
                mpd.push_attribute(("timeShiftBufferDepth", format!("PT{window:.3}S").as_str()));
            }
        } else {
            mpd.push_attribute(("type", "static"));
            // Where the last Period ends: a sum of the durations would
            // ignore where each Period starts (#751).
            let end = listed.last().map_or(0, Listing::end);
            mpd.push_attribute((
                "mediaPresentationDuration",
                format!("PT{:.3}S", end as f64 / 1e9).as_str(),
            ));
        }

        mpd.push_attribute((
            "minBufferTime",
            format!("PT{}S", self.config.min_buffer_time).as_str(),
        ));

        writer
            .write_event(Event::Start(mpd))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        // One Period a timeline (#751); with nothing listed yet, one with
        // no timeline.
        if listed.is_empty() {
            self.write_period(&mut writer, None)?;
        }
        for listing in &listed {
            self.write_period(&mut writer, Some(listing))?;
        }

        // Close MPD
        writer
            .write_event(Event::End(BytesEnd::new("MPD")))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        String::from_utf8(buffer).map_err(|e| Error::Element(format!("UTF-8 error: {}", e)))
    }

    /// The Periods that list a segment, each with its segments, in order
    /// (#751).
    fn listed_periods(&self) -> Vec<Listing<'_>> {
        let mut listed: Vec<Listing<'_>> = Vec::new();
        let mut periods = self.periods.iter().peekable();
        let mut current = None;
        for segment in &self.segments {
            // The Period a segment is in is the last one opened at or
            // before it; both lists are in order.
            while let Some(period) = periods.next_if(|p| p.first_sequence <= segment.sequence) {
                current = Some(period);
            }
            let Some(period) = current else { continue };
            match listed.last_mut() {
                Some(listing) if listing.period.id == period.id => listing.segments.push(segment),
                _ => listed.push(Listing {
                    period,
                    segments: vec![segment],
                }),
            }
        }
        listed
    }

    /// Write one `Period`, listing `listing`'s segments, or with no
    /// timeline when there is none.
    fn write_period<W: std::io::Write>(
        &self,
        writer: &mut Writer<W>,
        listing: Option<&Listing<'_>>,
    ) -> Result<()> {
        let (id, start) = listing.map_or((0, 0), |l| (l.period.id, l.period.start));
        let mut period = BytesStart::new("Period");
        period.push_attribute(("id", id.to_string().as_str()));
        period.push_attribute(("start", xs_duration(start).as_str()));
        writer
            .write_event(Event::Start(period))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        self.write_adaptation_sets(writer, listing)?;

        writer
            .write_event(Event::End(BytesEnd::new("Period")))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;
        Ok(())
    }

    /// Write adaptation sets to MPD.
    fn write_adaptation_sets<W: std::io::Write>(
        &self,
        writer: &mut Writer<W>,
        listing: Option<&Listing<'_>>,
    ) -> Result<()> {
        // If no adaptation sets configured, create a default one
        if self.config.adaptation_sets.is_empty() {
            self.write_default_adaptation_set(writer, listing)?;
        } else {
            for adaptation_set in &self.config.adaptation_sets {
                self.write_adaptation_set(writer, adaptation_set, listing)?;
            }
        }
        Ok(())
    }

    /// Write default adaptation set (when none configured).
    fn write_default_adaptation_set<W: std::io::Write>(
        &self,
        writer: &mut Writer<W>,
        listing: Option<&Listing<'_>>,
    ) -> Result<()> {
        let mut as_elem = BytesStart::new("AdaptationSet");
        as_elem.push_attribute(("id", "0"));
        as_elem.push_attribute(("contentType", "video"));
        as_elem.push_attribute(("mimeType", "video/mp4"));
        as_elem.push_attribute(("segmentAlignment", "true"));
        as_elem.push_attribute(("startWithSAP", "1"));
        writer
            .write_event(Event::Start(as_elem))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        // Default representation
        let mut rep = BytesStart::new("Representation");
        rep.push_attribute(("id", "1"));
        rep.push_attribute(("bandwidth", "2000000"));
        writer
            .write_event(Event::Start(rep))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        // Segment template
        self.write_segment_template(writer, listing)?;

        writer
            .write_event(Event::End(BytesEnd::new("Representation")))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        writer
            .write_event(Event::End(BytesEnd::new("AdaptationSet")))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        Ok(())
    }

    /// Write a configured adaptation set.
    fn write_adaptation_set<W: std::io::Write>(
        &self,
        writer: &mut Writer<W>,
        adaptation_set: &DashAdaptationSet,
        listing: Option<&Listing<'_>>,
    ) -> Result<()> {
        let mut as_elem = BytesStart::new("AdaptationSet");
        as_elem.push_attribute(("id", adaptation_set.id.to_string().as_str()));
        as_elem.push_attribute(("contentType", adaptation_set.content_type.as_str()));
        as_elem.push_attribute(("mimeType", adaptation_set.mime_type.as_str()));
        as_elem.push_attribute(("codecs", adaptation_set.codecs.as_str()));
        as_elem.push_attribute(("segmentAlignment", "true"));
        as_elem.push_attribute(("startWithSAP", "1"));
        writer
            .write_event(Event::Start(as_elem))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        // Write representations
        for representation in &adaptation_set.representations {
            self.write_representation(writer, representation, listing)?;
        }

        writer
            .write_event(Event::End(BytesEnd::new("AdaptationSet")))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        Ok(())
    }

    /// Write a representation.
    fn write_representation<W: std::io::Write>(
        &self,
        writer: &mut Writer<W>,
        representation: &DashRepresentation,
        listing: Option<&Listing<'_>>,
    ) -> Result<()> {
        let mut rep = BytesStart::new("Representation");
        rep.push_attribute(("id", representation.id.as_str()));
        rep.push_attribute(("bandwidth", representation.bandwidth.to_string().as_str()));

        if let Some(width) = representation.width {
            rep.push_attribute(("width", width.to_string().as_str()));
        }
        if let Some(height) = representation.height {
            rep.push_attribute(("height", height.to_string().as_str()));
        }
        if let Some(ref frame_rate) = representation.frame_rate {
            rep.push_attribute(("frameRate", frame_rate.as_str()));
        }
        if let Some(sample_rate) = representation.sample_rate {
            rep.push_attribute(("audioSamplingRate", sample_rate.to_string().as_str()));
        }

        writer
            .write_event(Event::Start(rep))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        // Audio channel configuration
        if let Some(channels) = representation.channels {
            let mut acc = BytesStart::new("AudioChannelConfiguration");
            acc.push_attribute((
                "schemeIdUri",
                "urn:mpeg:dash:23003:3:audio_channel_configuration:2011",
            ));
            acc.push_attribute(("value", channels.to_string().as_str()));
            writer
                .write_event(Event::Empty(acc))
                .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;
        }

        // Segment template
        self.write_segment_template(writer, listing)?;

        writer
            .write_event(Event::End(BytesEnd::new("Representation")))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        Ok(())
    }

    /// Write the segment template of a Period, listing `listing`'s
    /// segments.
    fn write_segment_template<W: std::io::Write>(
        &self,
        writer: &mut Writer<W>,
        listing: Option<&Listing<'_>>,
    ) -> Result<()> {
        let mut st = BytesStart::new("SegmentTemplate");

        // Timescale (nanoseconds to match our PTS)
        st.push_attribute(("timescale", "1000000000"));
        // Where the Period's start is on the stream's timeline: its first
        // segment. Each `S@t` below, like the `tfdt` inside the fragment,
        // is the stream's own timestamp, which need not start at zero (a
        // TS remux, a recording begun after a seek). Without the offset a
        // stream opening at 3600 s listed every segment after a six-second
        // presentation had ended, and a live one an hour after its
        // `availabilityStartTime` (#669).
        if let Some(listing) = listing {
            st.push_attribute((
                "presentationTimeOffset",
                listing.period.origin.to_string().as_str(),
            ));
        }
        st.push_attribute(("initialization", self.config.init_segment_name.as_str()));
        st.push_attribute((
            "media",
            // The name `SegmentWriter` gives each file: `{prefix}_{:06}.m4s`.
            format!("{}_$Number%06d$.m4s", self.config.segment_prefix).as_str(),
        ));
        // The number of the first segment listed in the Period: once a live
        // window has slid, `$Number$` counted from 1 named files already
        // deleted (#553).
        let first = listing
            .and_then(|l| l.segments.first())
            .map_or(1, |segment| segment.sequence);
        st.push_attribute(("startNumber", first.to_string().as_str()));

        writer
            .write_event(Event::Start(st))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        // Segment timeline
        if let Some(listing) = listing {
            let stl = BytesStart::new("SegmentTimeline");
            writer
                .write_event(Event::Start(stl))
                .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

            for run in listing.timeline() {
                let mut s = BytesStart::new("S");
                s.push_attribute(("t", run.start.to_string().as_str()));
                s.push_attribute(("d", run.duration.to_string().as_str()));
                if run.repeat > 0 {
                    s.push_attribute(("r", run.repeat.to_string().as_str()));
                }
                writer
                    .write_event(Event::Empty(s))
                    .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;
            }

            writer
                .write_event(Event::End(BytesEnd::new("SegmentTimeline")))
                .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;
        }

        writer
            .write_event(Event::End(BytesEnd::new("SegmentTemplate")))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        Ok(())
    }

    /// List a finished segment, and slide a live window past the oldest.
    /// The last segment counts too: `finalize` used to list it beyond the
    /// window. A static manifest lists the whole recording (#553).
    ///
    /// A segment that leaves the window keeps its file for one window more,
    /// as ffmpeg's `extra_window_size` does (#553, before review). Deleted
    /// at once, before the manifest that no longer lists it was written,
    /// it was gone for a client that had just been told to start there.
    /// A file that cannot be deleted then is logged (#680); one already
    /// gone is not. A Period the window no longer lists a segment of goes
    /// with them (#751).
    fn add_segment(&mut self, segment: SegmentInfo) {
        self.total_duration += segment.duration;
        self.segments.push_back(segment);
        self.total_segments += 1;
        if self.config.is_live && self.config.segment_window > 0 {
            let window = self.config.segment_window as usize;
            while self.segments.len() > window {
                if let Some(old) = self.segments.pop_front() {
                    self.retired.push_back(old.path);
                }
            }
            while self.periods.len() > 1
                && self
                    .segments
                    .front()
                    .is_some_and(|first| first.sequence >= self.periods[1].first_sequence)
            {
                self.periods.pop_front();
            }
            while self.retired.len() > window {
                if let Some(path) = self.retired.pop_front()
                    && let Err(e) = fs::remove_file(&path)
                    && e.kind() != std::io::ErrorKind::NotFound
                {
                    tracing::warn!(
                        "DashSink: retired segment {} left on disk: {e}",
                        path.display()
                    );
                }
            }
        }
    }

    /// Open the Period of the segment just started at `origin` on the
    /// stream's timeline (#751). The first starts the presentation. One
    /// after a break starts where the Period before it ends, so the
    /// presentation plays across the break, and live, no sooner than now
    /// counted from `availabilityStartTime`: a source that took a while to
    /// come back would otherwise have its segments announced before they
    /// were written (#750).
    fn open_period(&mut self, origin: i64) {
        let first_sequence = self.segment_writer.current_sequence();
        let (id, start) = match self.periods.back() {
            None => (0, 0),
            Some(before) => {
                // The segment that ended the old timeline was just listed.
                let end = self
                    .segments
                    .back()
                    .map_or(before.origin, |segment| segment.end_pts);
                let mut start = before.start + (end - before.origin);
                if let Some(available) = self.availability_start {
                    start = start.max(wall_clock().saturating_sub(available) as i64);
                }
                (before.id + 1, start)
            }
        };
        self.periods.push_back(DashPeriod {
            id,
            start,
            origin,
            first_sequence,
        });
    }

    /// Rotate to a new segment, which starts at `pts`. `broke`: the buffer
    /// at `pts` does not continue the stream (#355), so the segment being
    /// closed ends where it had got to, not at `pts`, and the new one opens
    /// a Period (#751).
    fn rotate_segment(&mut self, pts: i64, broke: bool) -> Result<()> {
        // Finalize current segment if open
        if self.segment_writer.is_open() {
            // Write buffered data
            if !self.current_buffer.is_empty() {
                self.segment_writer.write(&self.current_buffer)?;
                self.total_bytes += self.current_buffer.len() as u64;
                self.current_buffer.clear();
            }

            let end = if broke {
                self.boundary_detector.segment_end()
            } else {
                pts
            };
            if let Some(segment_info) = self.segment_writer.finalize(end)? {
                self.add_segment(segment_info);
                self.write_manifest()?;
            }
        }

        // Start new segment
        let is_keyframe = self.last_keyframe_pts == Some(pts);
        self.segment_writer.start_segment(pts, is_keyframe)?;
        self.boundary_detector.segment_cut(pts);
        self.current_pts = pts;
        self.segment_number += 1;
        if broke {
            self.open_period(pts);
        }

        Ok(())
    }

    /// Get statistics.
    pub fn stats(&self) -> DashStats {
        DashStats {
            total_segments: self.total_segments,
            total_bytes: self.total_bytes,
            current_segments: self.segments.len(),
            segment_number: self.segment_number,
            total_duration: self.total_duration,
        }
    }

    /// Finalize the stream (call at EOS).
    pub fn finalize(&mut self) -> Result<()> {
        // Write any remaining buffered data
        if !self.current_buffer.is_empty() && self.segment_writer.is_open() {
            self.segment_writer.write(&self.current_buffer)?;
            self.total_bytes += self.current_buffer.len() as u64;
            self.current_buffer.clear();
        }

        // Finalize last segment: to the end of its last buffer, not that
        // buffer's start (#355).
        if self.segment_writer.is_open()
            && let Some(segment_info) = self
                .segment_writer
                .finalize(self.boundary_detector.segment_end())?
        {
            self.add_segment(segment_info);
        }

        // Set before the write: this manifest is the last, so it says the
        // stream ended (#749).
        self.finished = true;
        self.write_manifest()?;

        Ok(())
    }
}

impl Sink for DashSink {
    fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
        let buffer = ctx.buffer();
        let data = buffer.as_bytes();
        let pts = if buffer.metadata().pts.is_none() {
            self.current_pts
        } else {
            buffer.metadata().pts.nanos() as i64
        };

        // An initialization segment (`ftyp` + `moov`) arriving in band is
        // flagged `HEADER`. Like the keyframe below, this used to be a custom
        // key (`"mp4/init_segment"`) that nothing wrote (#344).
        let is_init = buffer.metadata().flags.is_header();

        if is_init && !self.has_init_segment {
            self.write_init_segment(data)?;
            return Ok(());
        }

        // A segment may start here if a decoder can: `SYNC_POINT`, the one
        // keyframe signal in the tree, which demuxers, encoders and (since
        // #344) `TsMuxElement` set. This used to read a custom
        // `"video/keyframe"` key that no element ever wrote, so it was always
        // false and every segment was force-cut mid-GOP at twice the target.
        let is_keyframe = buffer.metadata().is_keyframe();

        if is_keyframe {
            self.last_keyframe_pts = Some(pts);
        }

        if self.first_segment {
            // The first media: presentation time zero, and, live, the
            // moment `availabilityStartTime` says it is (#750). A break in
            // front of the first thing there is has nothing before it to
            // be discontinuous with.
            if self.config.is_live {
                self.availability_start = Some(wall_clock().div_ceil(1_000_000) * 1_000_000);
            }
            self.segment_writer.start_segment(pts, is_keyframe)?;
            self.boundary_detector.segment_cut(pts);
            self.current_pts = pts;
            self.open_period(pts);
            self.first_segment = false;
        } else if buffer.metadata().is_discont() || self.boundary_detector.is_break(pts) {
            // The timeline breaks here (#355): the source said so, or the
            // timestamps did. What follows is another Period (#751),
            // whatever the segment's length and whether or not this is a
            // keyframe: a timeline cannot go back, and a jump forward
            // would stretch the segment before it over the gap.
            self.rotate_segment(pts, true)?;
        } else if self.boundary_detector.should_cut(pts, is_keyframe) {
            self.rotate_segment(pts, false)?;
        }
        if let Some(duration) = buffer.metadata().duration.to_option() {
            self.boundary_detector
                .note_duration(duration.nanos() as i64);
        }

        // Buffer the data
        self.current_buffer.extend_from_slice(data);
        self.current_pts = pts;

        // Periodically flush buffer to disk to prevent excessive memory use
        if self.current_buffer.len() >= 512 * 1024 {
            // 512KB threshold
            self.segment_writer.write(&self.current_buffer)?;
            self.total_bytes += self.current_buffer.len() as u64;
            self.current_buffer.clear();
        }

        Ok(())
    }

    fn name(&self) -> &str {
        "DashSink"
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::io_bound()
    }

    /// Write the last segment and the final manifest (#221), which for a
    /// live stream is static: the end the dynamic ones never stated (#749).
    ///
    /// Same reasoning as [`HlsSink::finish`](super::HlsSink): a manifest that
    /// never learns the stream ended keeps every player waiting, and doing it
    /// in `Drop` discarded the error.
    fn finish(&mut self, _reason: crate::pipeline::EndReason) -> Result<()> {
        self.finalize()
    }
}

/// Last-resort finalization; the real one is [`Sink::finish`] (#221).
/// `abort()` runs no hook, nor does a `start()` that fails after spawning
/// (#623).
impl Drop for DashSink {
    fn drop(&mut self) {
        // Try to finalize on drop
        let _ = self.finalize();
    }
}

/// Nanoseconds since the Unix epoch, now.
fn wall_clock() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos() as u64)
}

/// Nanoseconds as an `xs:duration` in seconds, exactly: `PT0S`, `PT10S`,
/// `PT0.4S`. A Period's start is where its timeline lines up with the
/// presentation, so it is not rounded.
fn xs_duration(nanos: i64) -> String {
    let nanos = nanos.max(0);
    let (seconds, fraction) = (nanos / 1_000_000_000, nanos % 1_000_000_000);
    if fraction == 0 {
        format!("PT{seconds}S")
    } else {
        let digits = format!("{fraction:09}");
        format!("PT{seconds}.{}S", digits.trim_end_matches('0'))
    }
}

/// DASH sink statistics.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct DashStats {
    /// Total segments written.
    pub total_segments: u64,
    /// Total bytes written.
    pub total_bytes: u64,
    /// Current segment count in window.
    pub current_segments: usize,
    /// Current segment number.
    pub segment_number: u64,
    /// Total stream duration.
    pub total_duration: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::Buffer;

    /// A buffer of `bytes` at `pts_ms`, with `flags`.
    fn fragment(bytes: &[u8], pts_ms: u64, flags: crate::metadata::BufferFlags) -> Buffer {
        use crate::buffer::MemoryHandle;
        use crate::memory::SharedArena;
        use crate::metadata::Metadata;

        static ARENA: std::sync::OnceLock<SharedArena> = std::sync::OnceLock::new();
        let arena = ARENA.get_or_init(|| SharedArena::new(256, 16).unwrap());
        arena.reclaim();
        let mut slot = arena.acquire().expect("test arena slot");
        slot.data_mut()[..bytes.len()].copy_from_slice(bytes);
        let metadata =
            Metadata::from_pts(crate::clock::ClockTime::from_millis(pts_ms)).with_flags(flags);
        Buffer::new(MemoryHandle::with_len(slot, bytes.len()), metadata)
    }

    /// The sink cuts where the stream says a decoder can start (#344).
    ///
    /// Thirty fragments a second for seven seconds, a sync point every
    /// second, a two-second target: four segments of 2 + 2 + 2 + 1. Reading
    /// the old `"video/keyframe"` key — which nothing set — the sink saw no
    /// keyframe at all and force-cut at twice the target: two segments, each
    /// starting wherever four seconds happened to land.
    ///
    /// There is no fMP4 muxer in the tree to feed this sink a real stream, so
    /// the fragments are opaque bytes; what is under test is the cutting.
    #[test]
    fn segments_are_cut_at_sync_points() {
        use crate::metadata::BufferFlags;

        let dir = tempfile::tempdir().unwrap();
        let mut sink = DashSink::new(DashConfig {
            output_dir: dir.path().to_path_buf(),
            segment_duration: 2.0,
            segment_window: 0,
            ..Default::default()
        })
        .unwrap();

        // An initialization segment in band is the `HEADER` buffer.
        Sink::consume(
            &mut sink,
            &ConsumeContext::new(&fragment(b"ftyp+moov", 0, BufferFlags::HEADER)),
        )
        .unwrap();

        for frame in 0..7 * 30u64 {
            let flags = if frame % 30 == 0 {
                BufferFlags::SYNC_POINT
            } else {
                BufferFlags::DELTA
            };
            let pts_ms = frame * 1000 / 30;
            Sink::consume(
                &mut sink,
                &ConsumeContext::new(&fragment(b"moof+mdat", pts_ms, flags)),
            )
            .unwrap();
        }
        sink.finalize().unwrap();

        assert_eq!(
            std::fs::read(dir.path().join("init.mp4")).unwrap(),
            b"ftyp+moov",
            "the HEADER buffer is the init segment, not media"
        );
        let stats = sink.stats();
        assert_eq!(
            stats.total_segments, 4,
            "cut at the 2 s, 4 s and 6 s keyframes"
        );
        for segment in &sink.segments {
            assert!(
                segment.duration <= 2.05,
                "a {:.3}s segment against a 2 s target is a forced cut",
                segment.duration
            );
        }
        // The init segment once, then 210 fragments — every byte, once.
        assert_eq!(stats.total_bytes, 9 + 210 * 9);
    }

    /// A live window that has slid numbers its first segment where it is,
    /// and a static manifest does not slide at all (#553). `startNumber`
    /// was always 1, so once the window slid a client asked for
    /// `chunk_000001.m4s`, deleted by then; and with the defaults a
    /// recording's static manifest kept only its last five segments.
    #[test]
    fn the_listed_segments_are_numbered_from_the_first_kept() {
        use crate::metadata::BufferFlags;

        let run = |is_live: bool| {
            let dir = tempfile::tempdir().unwrap();
            let mut sink = DashSink::new(DashConfig {
                output_dir: dir.path().to_path_buf(),
                segment_duration: 1.0,
                segment_window: 2,
                is_live,
                ..Default::default()
            })
            .unwrap();
            Sink::consume(
                &mut sink,
                &ConsumeContext::new(&fragment(b"ftyp+moov", 0, BufferFlags::HEADER)),
            )
            .unwrap();
            // A sync point a second for six seconds: six one-second segments.
            for second in 0..6u64 {
                Sink::consume(
                    &mut sink,
                    &ConsumeContext::new(&fragment(
                        b"moof+mdat",
                        second * 1000,
                        BufferFlags::SYNC_POINT,
                    )),
                )
                .unwrap();
            }
            // While it runs, a live manifest lists segments 4 and 5.
            let running = sink.generate_mpd().unwrap();
            sink.finalize().unwrap();
            let mpd = sink.generate_mpd().unwrap();
            let on_disk = (1..=6)
                .filter(|n| dir.path().join(format!("chunk_{n:06}.m4s")).exists())
                .collect::<Vec<_>>();
            (running, mpd, sink.segments.len(), on_disk)
        };

        let (running, mpd, listed, on_disk) = run(true);
        assert!(running.contains(r#"startNumber="4""#), "{running}");
        assert!(
            running.contains(r#"timeShiftBufferDepth="PT2.000S""#),
            "{running}"
        );
        assert_eq!(listed, 2);
        // Two listed, and the two that left last still on disk for a client
        // that read the manifest before (before review: [5, 6]).
        assert_eq!(on_disk, [3, 4, 5, 6]);
        // The last manifest is static (#749), and lists what is kept.
        assert!(mpd.contains(r#"type="static""#), "{mpd}");
        assert!(mpd.contains(r#"startNumber="5""#), "{mpd}");

        let (_, mpd, listed, on_disk) = run(false);
        assert_eq!(listed, 6, "a static manifest is the whole recording");
        assert_eq!(on_disk, [1, 2, 3, 4, 5, 6]);
        assert!(mpd.contains(r#"startNumber="1""#), "{mpd}");
    }

    /// A sink writing to `dir`, one-second segments, its init segment
    /// already taken.
    fn opened(dir: &tempfile::TempDir, is_live: bool, segment_window: u32) -> DashSink {
        let mut sink = DashSink::new(DashConfig {
            output_dir: dir.path().to_path_buf(),
            segment_duration: 1.0,
            segment_window,
            is_live,
            ..Default::default()
        })
        .unwrap();
        Sink::consume(
            &mut sink,
            &ConsumeContext::new(&fragment(
                b"ftyp+moov",
                0,
                crate::metadata::BufferFlags::HEADER,
            )),
        )
        .unwrap();
        sink
    }

    /// One fragment at `pts_ms`, where a segment may start.
    fn sync_point(sink: &mut DashSink, pts_ms: u64) {
        Sink::consume(
            sink,
            &ConsumeContext::new(&fragment(
                b"moof+mdat",
                pts_ms,
                crate::metadata::BufferFlags::SYNC_POINT,
            )),
        )
        .unwrap();
    }

    /// The manifest the sink wrote to `dir`.
    fn manifest(dir: &tempfile::TempDir) -> String {
        std::fs::read_to_string(dir.path().join("manifest.mpd")).unwrap()
    }

    /// The `S` elements of a manifest's (first) timeline, as written.
    fn timeline(mpd: &str) -> Vec<&str> {
        let first = mpd.split("</SegmentTimeline>").next().unwrap_or_default();
        first
            .lines()
            .map(str::trim)
            .filter(|line| line.starts_with("<S "))
            .collect()
    }

    /// Every value of the attribute `name` in `mpd`, in order.
    fn attribute<'a>(mpd: &'a str, name: &str) -> Vec<&'a str> {
        let key = format!(" {name}=\"");
        mpd.split(key.as_str())
            .skip(1)
            .filter_map(|rest| rest.split('"').next())
            .collect()
    }

    /// A stream that does not start at zero is offset to it (#669).
    ///
    /// `S@t` is the fragment's own timestamp, and so is the `tfdt` inside
    /// it, but the manifest said nothing of where presentation time zero
    /// was on that timeline: a stream opening at 3600 s (a TS remux that
    /// does not rebase) listed every segment an hour after a six-second
    /// presentation had ended, and a live one an hour after its
    /// `availabilityStartTime`. The offset is the first segment's start,
    /// and a live window that slides past that segment keeps it.
    #[test]
    fn a_timeline_that_does_not_start_at_zero_is_offset() {
        const START_MS: u64 = 3_600_000;

        let dir = tempfile::tempdir().unwrap();
        let mut sink = opened(&dir, false, 2);
        for second in 0..6 {
            sync_point(&mut sink, START_MS + second * 1000);
        }
        sink.finalize().unwrap();
        let mpd = manifest(&dir);
        assert_eq!(
            attribute(&mpd, "presentationTimeOffset"),
            ["3600000000000"],
            "{mpd}"
        );
        assert_eq!(
            attribute(&mpd, "mediaPresentationDuration"),
            ["PT6.000S"],
            "{mpd}"
        );
        // The first segment is at presentation time zero, and the last
        // ends where the presentation does.
        let offset: i64 = attribute(&mpd, "presentationTimeOffset")[0]
            .parse()
            .unwrap();
        let start: i64 = attribute(&mpd, "t")[0].parse().unwrap();
        assert_eq!(start - offset, 0, "{mpd}");
        let end: i64 = sink.segments.back().unwrap().end_pts;
        assert_eq!(end - offset, 6_000_000_000, "{mpd}");

        let dir = tempfile::tempdir().unwrap();
        let mut sink = opened(&dir, true, 2);
        for second in 0..6 {
            sync_point(&mut sink, START_MS + second * 1000);
        }
        sink.finalize().unwrap();
        let mpd = manifest(&dir);
        assert!(mpd.contains(r#"startNumber="5""#), "{mpd}");
        assert_eq!(attribute(&mpd, "t")[0], "3604000000000", "{mpd}");
        assert_eq!(
            attribute(&mpd, "presentationTimeOffset"),
            ["3600000000000"],
            "the offset stays where the stream began: {mpd}"
        );
    }

    /// A run of equal segments is one `S` with a repeat count (#669).
    ///
    /// A static manifest lists the whole recording, and it is written again
    /// at every cut: one `S` per segment was 21,600 lines a Representation
    /// for a day of four-second segments. Segments cut at a fixed duration
    /// on regular keyframes are now one line. A segment of another length
    /// starts a new `S` with its own `t`, and one after the stream went back
    /// (#355) a new Period with its own timeline (#751): two runs from the
    /// same `t` in one timeline was what the sink wrote before.
    #[test]
    fn a_regular_timeline_is_run_length_encoded() {
        let run = |pts_ms: &[u64]| {
            let dir = tempfile::tempdir().unwrap();
            let mut sink = opened(&dir, false, 0);
            for &pts in pts_ms {
                sync_point(&mut sink, pts);
            }
            sink.finalize().unwrap();
            manifest(&dir)
        };

        let mpd = run(&[0, 1000, 2000, 3000, 4000, 5000]);
        assert_eq!(
            timeline(&mpd),
            [r#"<S t="0" d="1000000000" r="5"/>"#],
            "{mpd}"
        );

        // 1 + 1, then 1.5, then 1 + 1.
        let mpd = run(&[0, 1000, 2000, 3500, 4500]);
        assert_eq!(
            timeline(&mpd),
            [
                r#"<S t="0" d="1000000000" r="1"/>"#,
                r#"<S t="2000000000" d="1500000000"/>"#,
                r#"<S t="3500000000" d="1000000000" r="1"/>"#,
            ],
            "{mpd}"
        );

        // Four seconds, then the stream starts again at zero: the same
        // length, but another timeline.
        let mpd = run(&[0, 1000, 2000, 3000, 0, 1000]);
        let periods = periods_of(&mpd);
        assert_eq!(periods.len(), 2, "{mpd}");
        assert_eq!(
            timeline(periods[0]),
            [r#"<S t="0" d="1000000000" r="3"/>"#],
            "{mpd}"
        );
        assert_eq!(
            timeline(periods[1]),
            [r#"<S t="0" d="1000000000" r="1"/>"#],
            "{mpd}"
        );
    }

    /// The manifest's Periods, each as its text up to the next one's, with
    /// a leading space so that `attribute` finds its `id` first.
    fn periods_of(mpd: &str) -> Vec<&str> {
        mpd.split("<Period").skip(1).collect()
    }

    /// An `xs:duration` in seconds as the sink writes it (`PT…S`), in
    /// nanoseconds.
    fn duration_ns(text: &str) -> i64 {
        let seconds = text
            .strip_prefix("PT")
            .and_then(|rest| rest.strip_suffix('S'))
            .unwrap_or_else(|| panic!("not a duration in seconds: {text}"));
        let (whole, fraction) = seconds.split_once('.').unwrap_or((seconds, ""));
        whole.parse::<i64>().unwrap() * 1_000_000_000
            + format!("{fraction:0<9}").parse::<i64>().unwrap()
    }

    /// A timeline that goes back starts a Period (#751).
    ///
    /// Ten seconds, then the stream starts again at 2 s (a source restart,
    /// #355). The sink cut there, but wrote the new timeline into its one
    /// Period, after segments that had reached 10 s and before its
    /// `presentationTimeOffset`: a client could not place it. Each timeline
    /// is a Period of its own now, with its own offset, and the second
    /// starts where the first ends, so the presentation plays across the
    /// break as an HLS one does across a discontinuity.
    #[test]
    fn a_timeline_that_goes_back_starts_a_period() {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = opened(&dir, false, 0);
        for second in (0..10).chain(2..5) {
            sync_point(&mut sink, second * 1000);
        }
        sink.finalize().unwrap();
        let mpd = manifest(&dir);
        let periods = periods_of(&mpd);
        assert_eq!(periods.len(), 2, "{mpd}");

        assert_eq!(attribute(periods[0], "id")[0], "0", "{mpd}");
        assert_eq!(attribute(periods[0], "start"), ["PT0S"], "{mpd}");
        assert_eq!(
            attribute(periods[0], "presentationTimeOffset"),
            ["0"],
            "{mpd}"
        );
        assert_eq!(attribute(periods[0], "startNumber"), ["1"], "{mpd}");
        assert_eq!(
            timeline(periods[0]),
            [r#"<S t="0" d="1000000000" r="9"/>"#],
            "{mpd}"
        );

        assert_eq!(attribute(periods[1], "id")[0], "1", "{mpd}");
        assert_eq!(attribute(periods[1], "start"), ["PT10S"], "{mpd}");
        assert_eq!(
            attribute(periods[1], "presentationTimeOffset"),
            ["2000000000"],
            "{mpd}"
        );
        assert_eq!(attribute(periods[1], "startNumber"), ["11"], "{mpd}");
        assert_eq!(
            timeline(periods[1]),
            [r#"<S t="2000000000" d="1000000000" r="2"/>"#],
            "{mpd}"
        );
        // The end of the last Period, not a sum that ignores where they
        // start.
        assert_eq!(
            attribute(&mpd, "mediaPresentationDuration"),
            ["PT13.000S"],
            "{mpd}"
        );
    }

    /// A buffer flagged `DISCONT` starts a Period too (#751), as it starts
    /// an `#EXT-X-DISCONTINUITY` in `HlsSink`; on the very first buffer it
    /// has nothing before it to break from.
    ///
    /// The sink never read the flag. A jump forward from 3 s to an hour was
    /// cut as an ordinary keyframe would be, and the segment before it
    /// ended at the buffer that cut it: a 3597-second `S` in the timeline
    /// and in the presentation's duration.
    #[test]
    fn a_discont_buffer_starts_a_period() {
        use crate::metadata::BufferFlags;

        let jump = |sink: &mut DashSink, pts_ms| {
            Sink::consume(
                sink,
                &ConsumeContext::new(&fragment(
                    b"moof+mdat",
                    pts_ms,
                    BufferFlags::SYNC_POINT | BufferFlags::DISCONT,
                )),
            )
            .unwrap();
        };

        let dir = tempfile::tempdir().unwrap();
        let mut sink = opened(&dir, false, 0);
        jump(&mut sink, 0);
        for second in 1..4 {
            sync_point(&mut sink, second * 1000);
        }
        jump(&mut sink, 3_600_000);
        for second in 1..3 {
            sync_point(&mut sink, 3_600_000 + second * 1000);
        }
        sink.finalize().unwrap();
        let mpd = manifest(&dir);
        let periods = periods_of(&mpd);
        assert_eq!(periods.len(), 2, "{mpd}");
        assert_eq!(
            timeline(periods[0]),
            [r#"<S t="0" d="1000000000" r="3"/>"#],
            "the segment before the jump does not stretch over it: {mpd}"
        );
        assert_eq!(attribute(periods[1], "start"), ["PT4S"], "{mpd}");
        assert_eq!(
            attribute(periods[1], "presentationTimeOffset"),
            ["3600000000000"],
            "{mpd}"
        );
        assert_eq!(
            timeline(periods[1]),
            [r#"<S t="3600000000000" d="1000000000" r="2"/>"#],
            "{mpd}"
        );
        assert_eq!(
            attribute(&mpd, "mediaPresentationDuration"),
            ["PT7.000S"],
            "{mpd}"
        );
    }

    /// A live window lists the Periods of the segments it holds, and one it
    /// has slid past goes, leaving the others' ids and starts as they were
    /// (#751): a client that read the manifest before still finds them.
    #[test]
    fn a_live_window_lists_the_periods_it_holds() {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = opened(&dir, true, 2);
        for second in 0..5 {
            sync_point(&mut sink, second * 1000);
        }
        // Back to half a second: segment 5, [4 s, 5 s), ends the first
        // timeline, and segment 6 starts the second.
        sync_point(&mut sink, 500);
        sync_point(&mut sink, 1500);
        let mpd = manifest(&dir);
        let periods = periods_of(&mpd);
        assert_eq!(periods.len(), 2, "segments 5 and 6 are listed: {mpd}");
        assert_eq!(attribute(periods[0], "startNumber"), ["5"], "{mpd}");
        assert_eq!(
            attribute(periods[0], "presentationTimeOffset"),
            ["0"],
            "{mpd}"
        );
        assert_eq!(
            timeline(periods[0]),
            [r#"<S t="4000000000" d="1000000000"/>"#],
            "{mpd}"
        );
        assert_eq!(attribute(periods[1], "id")[0], "1", "{mpd}");
        assert_eq!(attribute(periods[1], "start"), ["PT5S"], "{mpd}");
        assert_eq!(
            attribute(periods[1], "presentationTimeOffset"),
            ["500000000"],
            "{mpd}"
        );
        assert_eq!(attribute(periods[1], "startNumber"), ["6"], "{mpd}");

        // One cut more and the window holds the second timeline alone.
        sync_point(&mut sink, 2500);
        let mpd = manifest(&dir);
        let periods = periods_of(&mpd);
        assert_eq!(periods.len(), 1, "{mpd}");
        assert_eq!(attribute(periods[0], "id")[0], "1", "{mpd}");
        assert_eq!(attribute(periods[0], "start"), ["PT5S"], "{mpd}");
        assert_eq!(
            attribute(periods[0], "presentationTimeOffset"),
            ["500000000"],
            "{mpd}"
        );
        assert_eq!(attribute(periods[0], "startNumber"), ["6"], "{mpd}");
        assert_eq!(
            timeline(periods[0]),
            [r#"<S t="500000000" d="1000000000" r="1"/>"#],
            "{mpd}"
        );
    }

    /// A live stream's `availabilityStartTime` is when its first media
    /// arrived, not when the sink was built (#750).
    ///
    /// A client places segment k at that time plus its place on the
    /// timeline. Taken in `new`, it announced every segment as long before
    /// it was written as the pipeline took to start: a camera, an encoder
    /// or a network source that took seconds put the live edge seconds
    /// ahead of what was listed.
    #[test]
    fn a_live_availability_start_is_when_the_first_media_arrived() {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = opened(&dir, true, 0);
        std::thread::sleep(std::time::Duration::from_millis(300));
        let arrived = wall_clock();
        for second in 0..3 {
            sync_point(&mut sink, second * 1000);
        }
        let mpd = manifest(&dir);
        let ast = attribute(&mpd, "availabilityStartTime");
        assert_eq!(ast.len(), 1, "{mpd}");
        let ast = crate::elements::streaming::m3u8::parse_date_time(ast[0]).unwrap();
        // Written to the millisecond, and read back through a float.
        assert!(
            ast + 1_000_000 >= arrived,
            "announced {} ms before its first media arrived: {mpd}",
            (arrived - ast) / 1_000_000
        );
    }

    /// A live Period after a break starts no sooner than its first media
    /// arrived (#750, #751). Its segments are announced from
    /// `availabilityStartTime` plus its `start`, so a source that took
    /// 400 ms to come back after 300 ms of media starts its Period at
    /// 400 ms, not at the 300 ms where the first timeline ended.
    #[test]
    fn a_live_period_starts_no_sooner_than_its_media_arrived() {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = DashSink::new(DashConfig {
            output_dir: dir.path().to_path_buf(),
            segment_duration: 0.1,
            segment_window: 0,
            is_live: true,
            ..Default::default()
        })
        .unwrap();
        for pts_ms in [0, 100, 200] {
            sync_point(&mut sink, pts_ms);
        }
        std::thread::sleep(std::time::Duration::from_millis(400));
        // The source comes back on a timeline that starts at zero again.
        sync_point(&mut sink, 0);
        sync_point(&mut sink, 100);
        let mpd = manifest(&dir);
        let periods = periods_of(&mpd);
        assert_eq!(periods.len(), 2, "{mpd}");
        let start = duration_ns(attribute(periods[1], "start")[0]);
        assert!(start >= 399_000_000, "{mpd}");

        // The last manifest keeps the Periods where they were, and the
        // presentation ends where the last one does: 200 ms after its
        // start, not at the 500 ms the segments add up to.
        sink.finalize().unwrap();
        let mpd = manifest(&dir);
        assert_eq!(
            attribute(periods_of(&mpd)[1], "start")[0],
            xs_duration(start),
            "{mpd}"
        );
        assert_eq!(
            attribute(&mpd, "mediaPresentationDuration"),
            [format!("PT{:.3}S", (start + 200_000_000) as f64 / 1e9)],
            "{mpd}"
        );
    }

    /// The time shift a live manifest states is from where its first listed
    /// segment starts to where its last one ends (#864). The sum of the
    /// segments' durations left out the wait between two Periods, so a
    /// client read the oldest listed segments as out of reach.
    #[test]
    fn the_time_shift_covers_the_wait_between_two_periods() {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = DashSink::new(DashConfig {
            output_dir: dir.path().to_path_buf(),
            segment_duration: 0.1,
            segment_window: 3,
            is_live: true,
            ..Default::default()
        })
        .unwrap();
        for pts_ms in [0, 100, 200] {
            sync_point(&mut sink, pts_ms);
        }
        std::thread::sleep(std::time::Duration::from_millis(400));
        // The source comes back on a timeline that starts at zero again.
        sync_point(&mut sink, 0);
        sync_point(&mut sink, 100);

        // Four segments closed and three listed: the window opens 100 ms
        // into the first Period and ends 100 ms into the second.
        let mpd = manifest(&dir);
        let periods = periods_of(&mpd);
        assert_eq!(periods.len(), 2, "{mpd}");
        let start = duration_ns(attribute(periods[1], "start")[0]);
        assert!(start >= 399_000_000, "{mpd}");
        assert_eq!(
            attribute(&mpd, "timeShiftBufferDepth"),
            [format!("PT{:.3}S", start as f64 / 1e9)],
            "{mpd}"
        );
    }

    /// A live manifest with no segment states no time shift (#680): there
    /// is no window to state, and the sum of no durations wrote
    /// `timeShiftBufferDepth="PT-0.000S"`. It still states the
    /// `availabilityStartTime` a dynamic manifest must have (#750), and a
    /// stream that ends there ends with a static manifest of nothing
    /// (#749).
    #[test]
    fn a_live_manifest_with_no_segment_states_no_time_shift() {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = opened(&dir, true, 2);
        let mpd = sink.generate_mpd().unwrap();
        assert!(mpd.contains(r#"type="dynamic""#), "{mpd}");
        assert_eq!(attribute(&mpd, "availabilityStartTime").len(), 1, "{mpd}");
        assert!(!mpd.contains("timeShiftBufferDepth"), "{mpd}");
        assert!(!mpd.contains("presentationTimeOffset"), "{mpd}");
        assert!(timeline(&mpd).is_empty(), "{mpd}");

        sink.finalize().unwrap();
        let mpd = manifest(&dir);
        assert!(mpd.contains(r#"type="static""#), "{mpd}");
        assert_eq!(
            attribute(&mpd, "mediaPresentationDuration"),
            ["PT0.000S"],
            "{mpd}"
        );
        assert_eq!(periods_of(&mpd).len(), 1, "{mpd}");
        assert!(!mpd.contains("presentationTimeOffset"), "{mpd}");
        assert!(timeline(&mpd).is_empty(), "{mpd}");
    }

    /// A retired segment the sink cannot delete is logged (#680); one
    /// already gone is not. The error was dropped, so a file left behind
    /// in a live output directory went unseen.
    #[test]
    fn a_retired_segment_that_cannot_be_removed_is_logged() {
        use std::sync::{Arc, Mutex};

        #[derive(Clone, Default)]
        struct Log(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Log {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        // A window of one: a segment leaves the list when the next is
        // listed, and its file goes when the one after that leaves.
        let dir = tempfile::tempdir().unwrap();
        let mut sink = opened(&dir, true, 1);
        for second in 0..3 {
            sync_point(&mut sink, second * 1000);
        }
        // Segment 1 has left the list and segment 2 is listed; the next
        // two cuts delete their files. The first cannot be deleted (a
        // directory took its name), the second is gone already.
        let first = dir.path().join("chunk_000001.m4s");
        std::fs::remove_file(&first).unwrap();
        std::fs::create_dir(&first).unwrap();
        std::fs::remove_file(dir.path().join("chunk_000002.m4s")).unwrap();

        let log = Log::default();
        let writer = log.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(move || writer.clone())
            .with_ansi(false)
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            // Deletes segment 1's file, then segment 2's.
            sync_point(&mut sink, 3000);
            sync_point(&mut sink, 4000);
        });

        let log = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
        assert!(log.contains("chunk_000001.m4s"), "logged: {log:?}");
        assert!(!log.contains("chunk_000002.m4s"), "logged: {log:?}");
        assert!(first.is_dir());
    }

    #[test]
    fn test_config_default() {
        let config = DashConfig::default();
        assert_eq!(config.segment_duration, 4.0);
        assert_eq!(config.segment_window, 5);
        assert_eq!(config.manifest_name, "manifest.mpd");
        assert!(!config.is_live);
    }

    #[test]
    fn test_adaptation_set_video() {
        let as_ = DashAdaptationSet::video(0, "avc1.64001f")
            .with_representation(DashRepresentation::video("1080p", 5_000_000, 1920, 1080));

        assert_eq!(as_.id, 0);
        assert_eq!(as_.content_type, "video");
        assert_eq!(as_.mime_type, "video/mp4");
        assert_eq!(as_.representations.len(), 1);
        assert_eq!(as_.representations[0].bandwidth, 5_000_000);
    }

    #[test]
    fn test_adaptation_set_audio() {
        let as_ = DashAdaptationSet::audio(1, "mp4a.40.2")
            .with_representation(DashRepresentation::audio("audio", 128_000, 48000, 2));

        assert_eq!(as_.id, 1);
        assert_eq!(as_.content_type, "audio");
        assert_eq!(as_.representations.len(), 1);
        assert_eq!(as_.representations[0].sample_rate, Some(48000));
    }

    /// A Period's start is written to the nanosecond, with no trailing
    /// zeros (#751).
    #[test]
    fn a_period_start_is_written_exactly() {
        assert_eq!(xs_duration(0), "PT0S");
        assert_eq!(xs_duration(10_000_000_000), "PT10S");
        assert_eq!(xs_duration(400_000_000), "PT0.4S");
        assert_eq!(xs_duration(3_600_000_000_001), "PT3600.000000001S");
        for nanos in [0, 400_000_000, 3_600_000_000_001] {
            assert_eq!(duration_ns(&xs_duration(nanos)), nanos);
        }
    }

    #[test]
    fn test_mpd_generation() {
        let config = DashConfig {
            output_dir: PathBuf::from("/tmp/dash_test"),
            is_live: false,
            ..Default::default()
        };

        // We can't fully test without creating a sink (needs filesystem)
        // but we can verify config is correct
        assert!(!config.is_live);
        assert_eq!(config.profile, "urn:mpeg:dash:profile:isoff-live:2011");
    }
}
