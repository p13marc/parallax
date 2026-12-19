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

use super::segment::{SegmentBoundaryDetector, SegmentInfo, SegmentWriter};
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
    /// Whether this is a live stream (dynamic) or VOD (static).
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
    /// Stream start time for live manifest.
    availability_start_time: Option<String>,
    /// Total duration for VOD.
    total_duration: f64,
    /// Where the first segment starts on the stream's timeline, in
    /// nanoseconds: presentation time zero, the manifest's
    /// `presentationTimeOffset` (#669). Kept apart from `segments` because
    /// a live window slides past that segment, and the offset must not
    /// move with it.
    timeline_origin: Option<i64>,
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

        // Generate availability start time for live streams
        let availability_start_time = if config.is_live {
            Some(chrono_format_now())
        } else {
            None
        };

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
            availability_start_time,
            total_duration: 0.0,
            timeline_origin: None,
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
        let mut file = fs::File::create(&manifest_path).map_err(|e| {
            Error::Element(format!(
                "Failed to create manifest {:?}: {}",
                manifest_path, e
            ))
        })?;

        let content = self.generate_mpd()?;
        file.write_all(content.as_bytes())
            .map_err(|e| Error::Element(format!("Failed to write manifest: {}", e)))?;

        Ok(())
    }

    /// Generate MPD manifest content.
    fn generate_mpd(&self) -> Result<String> {
        let mut buffer = Vec::new();
        let mut writer = Writer::new_with_indent(&mut buffer, b' ', 2);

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

        if self.config.is_live {
            mpd.push_attribute(("type", "dynamic"));
            if let Some(ref ast) = self.availability_start_time {
                mpd.push_attribute(("availabilityStartTime", ast.as_str()));
            }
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
            // With nothing listed (a stream that ended before its first
            // segment) there is no window to state: the sum of no
            // durations wrote `PT-0.000S` (#680).
            if self.config.segment_window > 0 && !self.segments.is_empty() {
                let window: f64 = self.segments.iter().map(|s| s.duration).sum();
                mpd.push_attribute(("timeShiftBufferDepth", format!("PT{window:.3}S").as_str()));
            }
        } else {
            mpd.push_attribute(("type", "static"));
            mpd.push_attribute((
                "mediaPresentationDuration",
                format!("PT{:.3}S", self.total_duration).as_str(),
            ));
        }

        mpd.push_attribute((
            "minBufferTime",
            format!("PT{}S", self.config.min_buffer_time).as_str(),
        ));

        writer
            .write_event(Event::Start(mpd))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        // Period element
        let mut period = BytesStart::new("Period");
        period.push_attribute(("id", "0"));
        period.push_attribute(("start", "PT0S"));
        writer
            .write_event(Event::Start(period))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        // Write adaptation sets
        self.write_adaptation_sets(&mut writer)?;

        // Close Period
        writer
            .write_event(Event::End(BytesEnd::new("Period")))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        // Close MPD
        writer
            .write_event(Event::End(BytesEnd::new("MPD")))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        String::from_utf8(buffer).map_err(|e| Error::Element(format!("UTF-8 error: {}", e)))
    }

    /// Write adaptation sets to MPD.
    fn write_adaptation_sets<W: std::io::Write>(&self, writer: &mut Writer<W>) -> Result<()> {
        // If no adaptation sets configured, create a default one
        if self.config.adaptation_sets.is_empty() {
            self.write_default_adaptation_set(writer)?;
        } else {
            for adaptation_set in &self.config.adaptation_sets {
                self.write_adaptation_set(writer, adaptation_set)?;
            }
        }
        Ok(())
    }

    /// Write default adaptation set (when none configured).
    fn write_default_adaptation_set<W: std::io::Write>(
        &self,
        writer: &mut Writer<W>,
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
        self.write_segment_template(writer)?;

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
            self.write_representation(writer, representation)?;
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
        self.write_segment_template(writer)?;

        writer
            .write_event(Event::End(BytesEnd::new("Representation")))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        Ok(())
    }

    /// Write segment template.
    fn write_segment_template<W: std::io::Write>(&self, writer: &mut Writer<W>) -> Result<()> {
        let mut st = BytesStart::new("SegmentTemplate");

        // Timescale (nanoseconds to match our PTS)
        st.push_attribute(("timescale", "1000000000"));
        // Where presentation time zero is on the stream's timeline: its
        // first segment. Each `S@t` below, like the `tfdt` inside the
        // fragment, is the stream's own timestamp, which need not start
        // at zero (a TS remux, a recording begun after a seek). Without
        // the offset a stream opening at 3600 s listed every segment after
        // a six-second presentation had ended, and a live one an hour
        // after its `availabilityStartTime` (#669).
        if let Some(origin) = self.timeline_origin {
            st.push_attribute(("presentationTimeOffset", origin.to_string().as_str()));
        }
        st.push_attribute(("initialization", self.config.init_segment_name.as_str()));
        st.push_attribute((
            "media",
            // The name `SegmentWriter` gives each file: `{prefix}_{:06}.m4s`.
            format!("{}_$Number%06d$.m4s", self.config.segment_prefix).as_str(),
        ));
        // The number of the first segment listed: once a live window has
        // slid, `$Number$` counted from 1 named files already deleted
        // (#553).
        let first = self.segments.front().map_or(1, |segment| segment.sequence);
        st.push_attribute(("startNumber", first.to_string().as_str()));

        writer
            .write_event(Event::Start(st))
            .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

        // Segment timeline
        if !self.segments.is_empty() {
            let stl = BytesStart::new("SegmentTimeline");
            writer
                .write_event(Event::Start(stl))
                .map_err(|e| Error::Element(format!("XML write error: {}", e)))?;

            for run in self.timeline() {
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

    /// The listed segments as `SegmentTimeline` runs (#669): a segment as
    /// long as the run before it, starting where that run ends, is one more
    /// repeat of it. A static manifest lists the whole recording and is
    /// written again at every cut, and one `S` per segment made a day of
    /// four-second segments 21,600 lines a Representation. Segments cut at
    /// a fixed duration on regular keyframes are one line now; irregular
    /// ones (keyframes at scene cuts) are still one each. Every run states
    /// its `t`, so a timeline that went back (#355) stays explicit.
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

    /// List a finished segment, and slide a live window past the oldest.
    /// The last segment counts too: `finalize` used to list it beyond the
    /// window. A static manifest lists the whole recording (#553).
    ///
    /// A segment that leaves the window keeps its file for one window more,
    /// as ffmpeg's `extra_window_size` does (#553, before review). Deleted
    /// at once, before the manifest that no longer lists it was written,
    /// it was gone for a client that had just been told to start there.
    /// A file that cannot be deleted then is logged (#680); one already
    /// gone is not.
    ///
    /// The first segment ever listed sets the timeline's origin, the
    /// manifest's `presentationTimeOffset` (#669). A segment after a break
    /// back in time (#355) can start before it; that timeline would need a
    /// Period of its own, which the sink does not write.
    fn add_segment(&mut self, segment: SegmentInfo) {
        self.timeline_origin.get_or_insert(segment.start_pts);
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

    /// Rotate to a new segment.
    fn rotate_segment(&mut self, pts: i64) -> Result<()> {
        // Finalize current segment if open
        if self.segment_writer.is_open() {
            // Write buffered data
            if !self.current_buffer.is_empty() {
                self.segment_writer.write(&self.current_buffer)?;
                self.total_bytes += self.current_buffer.len() as u64;
                self.current_buffer.clear();
            }

            // Finalize segment. Cut by a buffer that continues the stream,
            // it ends at that buffer; cut because the timeline went back
            // (#355), it ends where it had got to.
            let end = if self.boundary_detector.is_break(pts) {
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

        // Write final manifest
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

        // Start first segment
        if self.first_segment {
            self.segment_writer.start_segment(pts, is_keyframe)?;
            self.boundary_detector.segment_cut(pts);
            self.current_pts = pts;
            self.first_segment = false;
        }

        // Check if we should rotate segments
        if self.boundary_detector.should_cut(pts, is_keyframe) {
            self.rotate_segment(pts)?;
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

    /// Write the last segment and the final manifest (#221).
    ///
    /// Same reasoning as [`HlsSink::finish`](super::HlsSink): a manifest that
    /// never learns the stream ended keeps every player waiting, and doing it
    /// in `Drop` discarded the error.
    fn finish(&mut self, _reason: crate::pipeline::EndReason) -> Result<()> {
        self.finalize()
    }
}

/// Last-resort finalization; the real one is [`Sink::finish`] (#221).
impl Drop for DashSink {
    fn drop(&mut self) {
        // Try to finalize on drop
        let _ = self.finalize();
    }
}

/// Format current time as ISO 8601 for MPD.
fn chrono_format_now() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();

    // Simple ISO 8601 format: 2024-01-15T12:00:00Z
    let secs = now.as_secs();
    let days_since_epoch = secs / 86400;
    let time_of_day = secs % 86400;

    // Approximate date calculation (good enough for DASH)
    let mut year = 1970u32;
    let mut remaining_days = days_since_epoch as u32;

    loop {
        let days_in_year =
            if year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400)) {
                366
            } else {
                365
            };
        if remaining_days < days_in_year {
            break;
        }
        remaining_days -= days_in_year;
        year += 1;
    }

    let is_leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let days_in_months: [u32; 12] = if is_leap {
        [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    } else {
        [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    };

    let mut month = 1u32;
    for days in days_in_months.iter() {
        if remaining_days < *days {
            break;
        }
        remaining_days -= *days;
        month += 1;
    }
    let day = remaining_days + 1;

    let hours = (time_of_day / 3600) as u32;
    let minutes = ((time_of_day % 3600) / 60) as u32;
    let seconds = (time_of_day % 60) as u32;

    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        year, month, day, hours, minutes, seconds
    )
}

/// DASH sink statistics.
#[derive(Debug, Clone)]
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
            sink.finalize().unwrap();
            let mpd = sink.generate_mpd().unwrap();
            let on_disk = (1..=6)
                .filter(|n| dir.path().join(format!("chunk_{n:06}.m4s")).exists())
                .collect::<Vec<_>>();
            (mpd, sink.segments.len(), on_disk)
        };

        let (mpd, listed, on_disk) = run(true);
        assert_eq!(listed, 2);
        // Two listed, and the two that left last still on disk for a client
        // that read the manifest before (before review: [5, 6]).
        assert_eq!(on_disk, [3, 4, 5, 6]);
        assert!(mpd.contains(r#"startNumber="5""#), "{mpd}");
        assert!(mpd.contains(r#"timeShiftBufferDepth="PT2.000S""#), "{mpd}");

        let (mpd, listed, on_disk) = run(false);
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
    /// on regular keyframes are now one line. A segment of another length,
    /// or one that does not start where the run ends (the stream went back,
    /// #355), starts a new `S` with its own `t`.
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
        // length, but not where the run ends.
        let mpd = run(&[0, 1000, 2000, 3000, 0, 1000]);
        assert_eq!(
            timeline(&mpd),
            [
                r#"<S t="0" d="1000000000" r="3"/>"#,
                r#"<S t="0" d="1000000000" r="1"/>"#,
            ],
            "{mpd}"
        );
    }

    /// A live stream that ends before its first segment states no time
    /// shift (#680): there is no window to state, and the sum of no
    /// durations wrote `timeShiftBufferDepth="PT-0.000S"`.
    #[test]
    fn a_live_manifest_with_no_segment_states_no_time_shift() {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = opened(&dir, true, 2);
        sink.finalize().unwrap();
        let mpd = manifest(&dir);
        assert!(!mpd.contains("timeShiftBufferDepth"), "{mpd}");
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

    #[test]
    fn test_chrono_format() {
        let formatted = chrono_format_now();
        // Should be ISO 8601 format
        assert!(formatted.contains("T"));
        assert!(formatted.ends_with("Z"));
        assert_eq!(formatted.len(), 20); // YYYY-MM-DDTHH:MM:SSZ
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
