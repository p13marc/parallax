//! HLS (HTTP Live Streaming) output sink.
//!
//! This module provides the [`HlsSink`] element for outputting media
//! as HLS streams with M3U8 playlists.
//!
//! # HLS Overview
//!
//! HLS segments media into `.ts` (MPEG-TS) files and generates M3U8
//! playlists that players use to discover and download segments.
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────┐
//! │                        HLS Structure                             │
//! ├─────────────────────────────────────────────────────────────────┤
//! │  output_dir/                                                     │
//! │    ├── playlist.m3u8      (Media playlist)                      │
//! │    ├── segment_000001.ts  (Media segment)                       │
//! │    ├── segment_000002.ts                                        │
//! │    └── segment_000003.ts                                        │
//! └─────────────────────────────────────────────────────────────────┘
//! ```
//!
//! For adaptive bitrate (ABR), a master playlist references multiple
//! variant streams at different bitrates.
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::elements::streaming::{HlsSink, HlsConfig};
//!
//! let config = HlsConfig {
//!     output_dir: "/var/www/stream".into(),
//!     segment_duration: 6.0,
//!     playlist_length: 5,
//!     ..Default::default()
//! };
//!
//! let sink = HlsSink::new(config)?;
//! pipeline.add_sink("hls", sink);
//! ```

use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;

use super::segment::{SegmentBoundaryDetector, SegmentInfo, SegmentWriter, replace_file};
use crate::element::{ConsumeContext, ExecutionHints, Sink};
use crate::error::{Error, Result};

/// HLS output sink configuration.
///
/// One default is not what the name of its field suggests:
/// [`enable_discontinuity`](Self::enable_discontinuity) is **on**. It was
/// off until #355, and nothing read it, so `..Default::default()` now gets
/// `#EXT-X-DISCONTINUITY` tags where it got none — in a stream whose
/// timeline breaks, which without them does not play correctly anywhere.
#[derive(Debug, Clone)]
pub struct HlsConfig {
    /// Output directory for segments and playlists.
    pub output_dir: PathBuf,
    /// Target segment duration in seconds (default: 6.0).
    pub segment_duration: f64,
    /// Number of segments to keep in playlist for live streams (default: 5).
    /// 0 keeps every segment, and so does [`is_vod`](Self::is_vod) whatever
    /// this says.
    ///
    /// A segment that leaves the playlist keeps its file while a client
    /// that read a playlist listing it may still ask for it: for as long as
    /// the segment lasts and the longest playlist that listed it does (RFC
    /// 8216 §6.2.2), in stream time. That is `playlist_length + 1` more
    /// segments when they are equally long. The file is deleted once the
    /// playlist of that later cut has been written. A file that cannot be
    /// deleted is logged; the files still kept when the stream ends stay on
    /// disk.
    pub playlist_length: u32,
    /// Playlist filename (default: "playlist.m3u8").
    pub playlist_name: String,
    /// Segment filename prefix (default: "segment").
    pub segment_prefix: String,
    /// HLS version (default: 3).
    pub hls_version: u32,
    /// Whether this is a VOD stream (adds EXT-X-ENDLIST). Its playlist is
    /// the whole recording: every segment is listed and kept, whatever
    /// [`playlist_length`](Self::playlist_length) says.
    pub is_vod: bool,
    /// Multiple variants for ABR (optional).
    pub variants: Vec<HlsVariant>,
    /// Write `#EXT-X-DISCONTINUITY` where the stream's timeline breaks
    /// (default: `true`).
    ///
    /// A break is a buffer flagged [`DISCONT`](crate::metadata::BufferFlags),
    /// or one whose timestamp is more than a segment behind the last. Either
    /// way a new segment starts there; this decides whether the playlist
    /// says so. A playlist that hides a break plays it wrong — a player
    /// reads the new timestamps against the old timeline — so the reason to
    /// turn this off is a consumer that cannot read the tag.
    pub enable_discontinuity: bool,
    /// Write `#EXT-X-PROGRAM-DATE-TIME` on every segment (default: `false`).
    ///
    /// The first segment is dated when its first buffer arrives, by the
    /// wall clock; the ones after it by how far their timestamps are from
    /// the first one's — media time, so a pipeline running faster or slower
    /// than real time still dates its segments a segment apart. After a
    /// break the wall clock is read again. It is what a client measures its
    /// distance from the live edge against (`HlsSrcHandle::live_latency`,
    /// behind the `hls` feature — which is why that is not a link).
    pub program_date_time: bool,
}

impl Default for HlsConfig {
    fn default() -> Self {
        Self {
            output_dir: PathBuf::from("."),
            segment_duration: 6.0,
            playlist_length: 5,
            playlist_name: "playlist.m3u8".to_string(),
            segment_prefix: "segment".to_string(),
            hls_version: 3,
            is_vod: false,
            variants: Vec::new(),
            enable_discontinuity: true,
            program_date_time: false,
        }
    }
}

/// HLS variant for adaptive bitrate streaming.
#[derive(Debug, Clone)]
pub struct HlsVariant {
    /// Variant name (used for subdirectory).
    pub name: String,
    /// Bandwidth in bits per second.
    pub bandwidth: u32,
    /// Video width (optional).
    pub width: Option<u32>,
    /// Video height (optional).
    pub height: Option<u32>,
    /// Codec string (e.g., "avc1.64001f,mp4a.40.2").
    pub codecs: Option<String>,
}

impl HlsVariant {
    /// Create a new HLS variant.
    pub fn new(name: &str, bandwidth: u32) -> Self {
        Self {
            name: name.to_string(),
            bandwidth,
            width: None,
            height: None,
            codecs: None,
        }
    }

    /// Set video resolution.
    pub fn with_resolution(mut self, width: u32, height: u32) -> Self {
        self.width = Some(width);
        self.height = Some(height);
        self
    }

    /// Set codec string.
    pub fn with_codecs(mut self, codecs: &str) -> Self {
        self.codecs = Some(codecs.to_string());
        self
    }
}

/// HLS output sink.
///
/// Receives MPEG-TS data and splits it into segments with M3U8 playlists.
///
/// # Input Requirements
///
/// The input must be MPEG-TS muxed data. Use `TsMux` before this element.
///
/// # Output
///
/// Creates:
/// - `playlist.m3u8` - Media playlist
/// - `segment_XXXXXX.ts` - Media segments
/// - `master.m3u8` - Master playlist (if variants are configured)
pub struct HlsSink {
    /// Configuration.
    config: HlsConfig,
    /// Segment writer.
    segment_writer: SegmentWriter,
    /// Segment boundary detector.
    boundary_detector: SegmentBoundaryDetector,
    /// Recent segments for playlist.
    segments: VecDeque<Listed>,
    /// Segments that have left the live window, oldest first, whose files
    /// are kept until a client can no longer ask for them (#748).
    retired: VecDeque<Retired>,
    /// What the playlist will say of the segment being written.
    open: Marks,
    /// `#EXT-X-DISCONTINUITY` tags that have slid out of the window with
    /// their segments: `EXT-X-DISCONTINUITY-SEQUENCE`.
    discontinuity_sequence: u64,
    /// Where wall-clock time and the stream's timestamps were last tied
    /// together: `(pts, nanoseconds since the Unix epoch)`.
    date_anchor: Option<(i64, u64)>,
    /// Current buffer for accumulating data.
    current_buffer: Vec<u8>,
    /// Current segment start PTS.
    current_pts: i64,
    /// Last keyframe PTS.
    last_keyframe_pts: Option<i64>,
    /// Media sequence number for playlist.
    media_sequence: u64,
    /// Whether we've written the first segment.
    first_segment: bool,
    /// Statistics: total segments written.
    total_segments: u64,
    /// Statistics: total bytes written.
    total_bytes: u64,
    /// The stream is over: `finalize` has run, so the playlist may close.
    ///
    /// Separate from `is_vod`, which says the playlist was *always* complete.
    /// A live stream that ends is also complete — from that moment — and HLS
    /// has one way to say so.
    finished: bool,
}

impl HlsSink {
    /// Create a new HLS sink.
    pub fn new(config: HlsConfig) -> Result<Self> {
        // Create output directory
        fs::create_dir_all(&config.output_dir).map_err(|e| {
            Error::Element(format!(
                "Failed to create HLS output directory {:?}: {}",
                config.output_dir, e
            ))
        })?;

        let segment_writer =
            SegmentWriter::new(config.output_dir.clone(), &config.segment_prefix, "ts")?;

        let boundary_detector = SegmentBoundaryDetector::new(config.segment_duration);

        Ok(Self {
            config,
            segment_writer,
            boundary_detector,
            segments: VecDeque::new(),
            retired: VecDeque::new(),
            open: Marks::default(),
            discontinuity_sequence: 0,
            date_anchor: None,
            current_buffer: Vec::with_capacity(1024 * 1024), // 1MB initial
            current_pts: 0,
            last_keyframe_pts: None,
            media_sequence: 1,
            first_segment: true,
            total_segments: 0,
            total_bytes: 0,
            finished: false,
        })
    }

    /// Write the media playlist (M3U8).
    fn write_playlist(&self) -> Result<()> {
        let playlist_path = self.config.output_dir.join(&self.config.playlist_name);
        replace_file(&playlist_path, self.generate_media_playlist().as_bytes())
    }

    /// Generate media playlist content.
    fn generate_media_playlist(&self) -> String {
        let mut playlist = String::new();

        playlist.push_str("#EXTM3U\n");
        playlist.push_str(&format!("#EXT-X-VERSION:{}\n", self.config.hls_version));

        // Calculate target duration (must be >= max segment duration)
        let target_duration = self
            .segments
            .iter()
            .map(|s| s.info.duration.ceil() as u32)
            .max()
            .unwrap_or(self.config.segment_duration.ceil() as u32);

        playlist.push_str(&format!("#EXT-X-TARGETDURATION:{}\n", target_duration));
        playlist.push_str(&format!("#EXT-X-MEDIA-SEQUENCE:{}\n", self.media_sequence));
        // How many breaks came before the first segment listed: without it
        // a client that joins after one has slid out of the window cannot
        // line this playlist's timelines up with another rendition's.
        if self.discontinuity_sequence > 0 {
            playlist.push_str(&format!(
                "#EXT-X-DISCONTINUITY-SEQUENCE:{}\n",
                self.discontinuity_sequence
            ));
        }

        // Add segments
        for segment in &self.segments {
            if segment.marks.discontinuity {
                playlist.push_str("#EXT-X-DISCONTINUITY\n");
            }
            if let Some(at) = segment.marks.date_time {
                playlist.push_str(&format!(
                    "#EXT-X-PROGRAM-DATE-TIME:{}\n",
                    super::m3u8::format_date_time(at)
                ));
            }
            playlist.push_str(&format!("#EXTINF:{:.3},\n", segment.info.duration));
            playlist.push_str(&format!("{}\n", segment.info.filename));
        }

        // `#EXT-X-ENDLIST` means "no more segments are coming". That is true
        // of a VOD playlist from the start, and true of a live one from the
        // moment the stream ends — and a live playlist that ends without it
        // reads as still-running to every player, which keeps them polling a
        // stream that will never grow again (#221).
        if self.config.is_vod || self.finished {
            playlist.push_str("#EXT-X-ENDLIST\n");
        }

        playlist
    }

    /// Write master playlist for ABR.
    pub fn write_master_playlist(&self) -> Result<()> {
        if self.config.variants.is_empty() {
            return Ok(());
        }

        let master_path = self.config.output_dir.join("master.m3u8");
        replace_file(&master_path, self.generate_master_playlist().as_bytes())
    }

    /// Generate master playlist content.
    fn generate_master_playlist(&self) -> String {
        let mut playlist = String::new();

        playlist.push_str("#EXTM3U\n");

        for variant in &self.config.variants {
            let mut stream_inf = format!("#EXT-X-STREAM-INF:BANDWIDTH={}", variant.bandwidth);

            if let (Some(w), Some(h)) = (variant.width, variant.height) {
                stream_inf.push_str(&format!(",RESOLUTION={}x{}", w, h));
            }

            if let Some(ref codecs) = variant.codecs {
                stream_inf.push_str(&format!(",CODECS=\"{}\"", codecs));
            }

            playlist.push_str(&stream_inf);
            playlist.push('\n');
            playlist.push_str(&format!("{}/{}\n", variant.name, self.config.playlist_name));
        }

        playlist
    }

    /// Rotate to a new segment, which starts at `pts`. `broke`: the buffer
    /// at `pts` does not continue the stream — the segment being closed ends
    /// where it had got to, not at `pts`, and the new one follows a break.
    fn rotate_segment(&mut self, pts: i64, broke: bool) -> Result<()> {
        // Finalize current segment if open
        if self.segment_writer.is_open() {
            // Write buffered data
            if !self.current_buffer.is_empty() {
                self.segment_writer.write(&self.current_buffer)?;
                self.total_bytes += self.current_buffer.len() as u64;
                self.current_buffer.clear();
            }

            // Finalize segment
            let end = if broke {
                self.boundary_detector.segment_end()
            } else {
                pts
            };
            if let Some(segment_info) = self.segment_writer.finalize(end)? {
                self.list(segment_info);

                // The segments already retired have been so for as long as
                // the one just closed lasts.
                let closed = self.segments.back().map_or(0, Listed::length);
                for retired in &mut self.retired {
                    retired.keep -= closed;
                }

                // Slide a live window; a VOD has none, it lists the whole
                // recording (#802). What leaves it is not deleted yet: a
                // client may have just read the playlist that listed it.
                if !self.config.is_vod && self.config.playlist_length > 0 {
                    while self.segments.len() > self.config.playlist_length as usize {
                        if let Some(old) = self.segments.pop_front() {
                            self.retired.push_back(Retired {
                                keep: old.length() + old.longest_playlist,
                                path: old.info.path,
                            });
                            self.media_sequence += 1;
                            // Its tag went with it.
                            if old.marks.discontinuity {
                                self.discontinuity_sequence += 1;
                            }
                        }
                    }
                }

                // Update playlist, and only then delete the files it has
                // long stopped listing: a cut whose playlist cannot be
                // written deletes nothing.
                self.write_playlist()?;
                let playlist = self.segments.iter().map(Listed::length).sum();
                for listed in &mut self.segments {
                    listed.longest_playlist = listed.longest_playlist.max(playlist);
                }
                self.delete_retired();
            }
        }

        // Start new segment
        let is_keyframe = self.last_keyframe_pts == Some(pts);
        self.open_segment(pts, is_keyframe, broke)
    }

    /// Delete the files of segments that left the live window long enough
    /// ago (#748).
    ///
    /// RFC 8216 §6.2.2: a segment removed from the playlist must stay
    /// available for its own duration and that of the longest playlist that
    /// listed it; [`Retired::keep`] is what is left of that. It used to be
    /// deleted at once, before the playlist that no longer listed it was
    /// written, so a client that had just been told to start at the oldest
    /// segment asked for a file that was gone. Files go in order: one that
    /// is due waits for a longer one retired before it, which keeps it
    /// longer than it must, never shorter. A file already gone is passed
    /// over; one that cannot be deleted is logged, where the error used to
    /// be dropped.
    fn delete_retired(&mut self) {
        while let Some(Retired { path, .. }) = self.retired.pop_front_if(|old| old.keep <= 0) {
            if let Err(e) = fs::remove_file(&path)
                && e.kind() != std::io::ErrorKind::NotFound
            {
                tracing::warn!(
                    "HlsSink: retired segment {} left on disk: {e}",
                    path.display()
                );
            }
        }
    }

    /// Start writing the segment that begins at `pts`.
    fn open_segment(&mut self, pts: i64, is_keyframe: bool, broke: bool) -> Result<()> {
        self.segment_writer.start_segment(pts, is_keyframe)?;
        self.boundary_detector.segment_cut(pts);
        self.current_pts = pts;

        let date_time = self.config.program_date_time.then(|| {
            // Dated from the wall clock where the timeline starts — at the
            // top, and again after a break, where the old tie between the
            // two says nothing — and from the timestamps in between.
            let (from, at) = match self.date_anchor {
                Some(anchor) if !broke => anchor,
                _ => {
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |since| since.as_nanos() as u64);
                    *self.date_anchor.insert((pts, now))
                }
            };
            at.saturating_add_signed(pts - from)
        });
        self.open = Marks {
            discontinuity: broke && self.config.enable_discontinuity,
            date_time,
        };
        Ok(())
    }

    /// Add a finished segment to the playlist, as the segment that was
    /// being written.
    fn list(&mut self, info: SegmentInfo) {
        self.segments.push_back(Listed {
            info,
            marks: self.open,
            longest_playlist: 0,
        });
        self.total_segments += 1;
    }

    /// Get statistics.
    pub fn stats(&self) -> HlsStats {
        HlsStats {
            total_segments: self.total_segments,
            total_bytes: self.total_bytes,
            current_segments: self.segments.len(),
            media_sequence: self.media_sequence,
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

        // Finalize last segment. It ends where its last buffer does: at
        // that buffer's PTS it would be one frame short of what it holds.
        if self.segment_writer.is_open()
            && let Some(segment_info) = self
                .segment_writer
                .finalize(self.boundary_detector.segment_end())?
        {
            self.list(segment_info);
        }

        // Set before the write: this playlist is the final one, so it closes.
        self.finished = true;
        self.write_playlist()?;

        // Write master playlist if configured
        self.write_master_playlist()?;

        Ok(())
    }
}

impl Sink for HlsSink {
    fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
        let buffer = ctx.buffer();
        let data = buffer.as_bytes();
        // An unstamped buffer is where the last one was: it belongs to the
        // segment being written and moves nothing — in particular it is not
        // a step back to zero, which would read as a break.
        let pts = if buffer.metadata().pts.is_none() {
            self.current_pts
        } else {
            buffer.metadata().pts.nanos() as i64
        };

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
            // Start first segment. A break in front of the first thing
            // there is has nothing before it to be discontinuous with.
            self.open_segment(pts, is_keyframe, false)?;
            self.first_segment = false;
        } else if buffer.metadata().is_discont() || self.boundary_detector.is_break(pts) {
            // The timeline breaks here (#355): the source said so, or the
            // timestamps did. What follows cannot share a segment with what
            // came before — a segment has one timeline — whatever its
            // length and whether or not this is a keyframe.
            self.rotate_segment(pts, true)?;
        } else if self.boundary_detector.should_cut(pts, is_keyframe) {
            // Check if we should rotate segments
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
        "HlsSink"
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::io_bound()
    }

    /// Write the last segment and close the playlist (#221).
    ///
    /// A live playlist without its `#EXT-X-ENDLIST` reads as still-running to
    /// every player, so this has to happen on the error paths too — and it
    /// used to happen only in `Drop`, where the error went nowhere.
    fn finish(&mut self, _reason: crate::pipeline::EndReason) -> Result<()> {
        self.finalize()
    }
}

/// Last-resort finalization; the real one is [`Sink::finish`] (#221).
/// `abort()` runs no hook, nor does a `start()` that fails after spawning
/// (#623), and `finalize` is idempotent.
impl Drop for HlsSink {
    fn drop(&mut self) {
        // Try to finalize on drop
        let _ = self.finalize();
    }
}

/// What a playlist says about a segment besides its length and its name.
#[derive(Debug, Clone, Copy, Default)]
struct Marks {
    /// `#EXT-X-DISCONTINUITY` in front of it.
    discontinuity: bool,
    /// `#EXT-X-PROGRAM-DATE-TIME`: nanoseconds since the Unix epoch.
    date_time: Option<u64>,
}

/// A segment in the playlist.
#[derive(Debug, Clone)]
struct Listed {
    info: SegmentInfo,
    marks: Marks,
    /// How long the longest playlist written with it in it was, in
    /// nanoseconds.
    longest_playlist: i64,
}

impl Listed {
    /// How long it lasts, in nanoseconds. Never negative: a segment that
    /// seems to end before it starts must not shorten what is kept.
    fn length(&self) -> i64 {
        (self.info.end_pts - self.info.start_pts).max(0)
    }
}

/// A segment that has left the playlist and whose file is kept (#862).
#[derive(Debug)]
struct Retired {
    path: PathBuf,
    /// For how much more of the stream, in nanoseconds.
    keep: i64,
}

/// HLS sink statistics.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct HlsStats {
    /// Total segments written.
    pub total_segments: u64,
    /// Total bytes written.
    pub total_bytes: u64,
    /// Current segment count in playlist.
    pub current_segments: usize,
    /// Current media sequence number.
    pub media_sequence: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::Buffer;

    #[test]
    fn test_config_default() {
        let config = HlsConfig::default();
        assert_eq!(config.segment_duration, 6.0);
        assert_eq!(config.playlist_length, 5);
        assert_eq!(config.playlist_name, "playlist.m3u8");
    }

    #[test]
    fn test_variant() {
        let variant = HlsVariant::new("720p", 2_000_000)
            .with_resolution(1280, 720)
            .with_codecs("avc1.64001f,mp4a.40.2");

        assert_eq!(variant.name, "720p");
        assert_eq!(variant.bandwidth, 2_000_000);
        assert_eq!(variant.width, Some(1280));
        assert_eq!(variant.height, Some(720));
    }

    #[test]
    fn test_media_playlist_generation() {
        // Somewhere of its own: the sink writes its playlist when it is
        // dropped, and that used to be the directory the tests ran in.
        let dir = tempfile::tempdir().unwrap();
        let config = HlsConfig {
            output_dir: dir.path().to_path_buf(),
            ..Default::default()
        };
        let listed = |info| Listed {
            info,
            marks: Marks::default(),
            longest_playlist: 0,
        };
        let sink = HlsSink {
            config,
            segment_writer: SegmentWriter::new(dir.path().to_path_buf(), "seg", "ts").unwrap(),
            boundary_detector: SegmentBoundaryDetector::new(6.0),
            retired: VecDeque::new(),
            open: Marks::default(),
            discontinuity_sequence: 0,
            date_anchor: None,
            segments: VecDeque::from([
                listed(SegmentInfo {
                    sequence: 1,
                    duration: 6.0,
                    filename: "segment_000001.ts".to_string(),
                    path: PathBuf::from("/tmp/segment_000001.ts"),
                    start_pts: 0,
                    end_pts: 6_000_000_000,
                    starts_with_keyframe: true,
                }),
                listed(SegmentInfo {
                    sequence: 2,
                    duration: 6.0,
                    filename: "segment_000002.ts".to_string(),
                    path: PathBuf::from("/tmp/segment_000002.ts"),
                    start_pts: 6_000_000_000,
                    end_pts: 12_000_000_000,
                    starts_with_keyframe: true,
                }),
            ]),
            current_buffer: Vec::new(),
            current_pts: 0,
            last_keyframe_pts: None,
            media_sequence: 1,
            first_segment: false,
            total_segments: 2,
            total_bytes: 0,
            finished: false,
        };

        let playlist = sink.generate_media_playlist();

        assert!(playlist.contains("#EXTM3U"));
        assert!(playlist.contains("#EXT-X-VERSION:3"));
        assert!(playlist.contains("#EXT-X-TARGETDURATION:6"));
        assert!(playlist.contains("#EXT-X-MEDIA-SEQUENCE:1"));
        assert!(playlist.contains("#EXTINF:6.000"));
        assert!(playlist.contains("segment_000001.ts"));
        assert!(playlist.contains("segment_000002.ts"));
        // Not VOD, so no ENDLIST
        assert!(!playlist.contains("#EXT-X-ENDLIST"));

        // And it is a playlist the parser next door reads back as what was
        // written — the writer and the reader share a vocabulary, and this
        // is where that is checked (#345).
        use crate::elements::streaming::m3u8::{self, Playlist};
        let Playlist::Media(parsed) = m3u8::parse(&playlist).unwrap() else {
            panic!("a media playlist");
        };
        assert_eq!(parsed.version, 3);
        assert_eq!(parsed.target_duration, 6.0);
        assert_eq!(parsed.media_sequence, 1);
        assert!(!parsed.end_list);
        let listed: Vec<_> = parsed
            .segments
            .iter()
            .map(|s| (s.sequence, s.uri.as_str(), s.duration))
            .collect();
        assert_eq!(
            listed,
            [(1, "segment_000001.ts", 6.0), (2, "segment_000002.ts", 6.0)]
        );
        assert_eq!(parsed.unsupported(), None);
    }

    #[test]
    fn test_master_playlist_generation() {
        let dir = tempfile::tempdir().unwrap();
        let config = HlsConfig {
            output_dir: dir.path().to_path_buf(),
            variants: vec![
                HlsVariant::new("1080p", 5_000_000)
                    .with_resolution(1920, 1080)
                    .with_codecs("avc1.640028,mp4a.40.2"),
                HlsVariant::new("720p", 2_500_000)
                    .with_resolution(1280, 720)
                    .with_codecs("avc1.64001f,mp4a.40.2"),
            ],
            ..Default::default()
        };

        let sink = HlsSink {
            config,
            segment_writer: SegmentWriter::new(dir.path().to_path_buf(), "seg", "ts").unwrap(),
            boundary_detector: SegmentBoundaryDetector::new(6.0),
            retired: VecDeque::new(),
            open: Marks::default(),
            discontinuity_sequence: 0,
            date_anchor: None,
            segments: VecDeque::new(),
            current_buffer: Vec::new(),
            current_pts: 0,
            last_keyframe_pts: None,
            media_sequence: 1,
            first_segment: true,
            total_segments: 0,
            total_bytes: 0,
            finished: false,
        };

        let master = sink.generate_master_playlist();

        assert!(master.contains("#EXTM3U"));
        assert!(master.contains("BANDWIDTH=5000000"));
        assert!(master.contains("RESOLUTION=1920x1080"));
        assert!(master.contains("1080p/playlist.m3u8"));
        assert!(master.contains("720p/playlist.m3u8"));

        // Read back by the parser (#345).
        use crate::elements::streaming::m3u8::{self, Playlist};
        let Playlist::Master(parsed) = m3u8::parse(&master).unwrap() else {
            panic!("a master playlist");
        };
        assert_eq!(parsed.variants.len(), 2);
        assert_eq!(parsed.variants[0].uri, "1080p/playlist.m3u8");
        assert_eq!(parsed.variants[0].bandwidth, 5_000_000);
        assert_eq!(parsed.variants[0].resolution, Some((1920, 1080)));
        assert_eq!(parsed.variants[1].codecs, ["avc1.64001f", "mp4a.40.2"]);
    }

    // ---- #355 ---------------------------------------------------------

    use crate::buffer::MemoryHandle;
    use crate::clock::ClockTime;
    use crate::elements::streaming::m3u8::{self, MediaPlaylist, Playlist};
    use crate::memory::SharedArena;
    use crate::metadata::Metadata;

    /// A sink writing one-second segments into `dir`, keeping them all.
    fn sink_in(dir: &tempfile::TempDir, config: HlsConfig) -> HlsSink {
        HlsSink::new(HlsConfig {
            output_dir: dir.path().to_path_buf(),
            segment_duration: 1.0,
            playlist_length: 0,
            ..config
        })
        .unwrap()
    }

    /// Feed `sink` ten buffers a second from `from_ms` for `count` buffers,
    /// every tenth a keyframe; `first` is put on the first one's metadata.
    fn feed(sink: &mut HlsSink, from_ms: u64, count: u64, first: impl Fn(Metadata) -> Metadata) {
        let arena = SharedArena::new(64, 4).unwrap();
        for n in 0..count {
            let mut metadata =
                Metadata::from_sequence(n).with_pts(ClockTime::from_millis(from_ms + n * 100));
            if n % 10 == 0 {
                metadata = metadata.keyframe();
            }
            if n == 0 {
                metadata = first(metadata);
            }
            let slot = arena.acquire().unwrap();
            sink.consume(&ConsumeContext::new(&Buffer::new(
                MemoryHandle::with_len(slot, 64),
                metadata,
            )))
            .unwrap();
            arena.reclaim();
        }
    }

    /// The playlist `sink` leaves behind, as the parser next door reads it.
    fn written(mut sink: HlsSink, dir: &tempfile::TempDir) -> MediaPlaylist {
        sink.finalize().unwrap();
        let text = std::fs::read_to_string(dir.path().join("playlist.m3u8")).unwrap();
        match m3u8::parse(&text).unwrap() {
            Playlist::Media(playlist) => playlist,
            Playlist::Master(_) => panic!("a media playlist"),
        }
    }

    /// Every segment's length says what is in it — the last one too. It
    /// used to end at its last buffer's *start*, so every stream's final
    /// `EXTINF` was one frame short: `…1.000, 1.000, 0.900`.
    #[test]
    fn the_last_segment_is_as_long_as_what_it_holds() {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = sink_in(&dir, HlsConfig::default());
        feed(&mut sink, 0, 30, |m| m);
        let playlist = written(sink, &dir);
        let lengths: Vec<f64> = playlist.segments.iter().map(|s| s.duration).collect();
        assert_eq!(lengths, [1.0, 1.0, 1.0]);
        assert!(playlist.end_list);

        // A buffer that says how long it lasts is believed over the step
        // between the two before it.
        let dir = tempfile::tempdir().unwrap();
        let mut sink = sink_in(&dir, HlsConfig::default());
        feed(&mut sink, 0, 10, |m| m);
        feed(&mut sink, 1_000, 1, |m| {
            m.with_duration(ClockTime::from_millis(250))
        });
        let playlist = written(sink, &dir);
        let lengths: Vec<f64> = playlist.segments.iter().map(|s| s.duration).collect();
        assert_eq!(lengths, [1.0, 0.25]);
    }

    /// A break in the timeline starts a segment and is written as one.
    /// Two kinds: a buffer the source flagged `DISCONT`, and one that is
    /// simply an hour behind the last — which, measured as this segment's
    /// length, was a negative number that nothing cut on until the new
    /// timeline had caught up with the old.
    #[test]
    fn a_break_in_the_stream_is_a_discontinuity_in_the_playlist() {
        let stream = |sink: &mut HlsSink| {
            feed(sink, 0, 15, |m| m);
            // Flagged, mid-segment, and far ahead.
            feed(sink, 3_600_000, 10, Metadata::discont);
            // Unflagged, and back to the top.
            feed(sink, 0, 12, |m| m);
        };

        let dir = tempfile::tempdir().unwrap();
        let mut sink = sink_in(&dir, HlsConfig::default());
        stream(&mut sink);
        let playlist = written(sink, &dir);
        let segments: Vec<(f64, bool)> = playlist
            .segments
            .iter()
            .map(|s| (s.duration, s.discontinuity))
            .collect();
        assert_eq!(
            segments,
            [
                (1.0, false),
                // Cut short by the break, and as long as what it holds —
                // not an hour, and not less than nothing.
                (0.5, false),
                (1.0, true),
                (1.0, true),
                (0.2, false),
            ]
        );
        assert_eq!(playlist.discontinuity_sequence, 0);

        // Switched off, the segments are the same ones and the playlist
        // does not say why.
        let dir = tempfile::tempdir().unwrap();
        let mut sink = sink_in(
            &dir,
            HlsConfig {
                enable_discontinuity: false,
                ..Default::default()
            },
        );
        stream(&mut sink);
        let playlist = written(sink, &dir);
        assert_eq!(playlist.segments.len(), 5);
        assert!(playlist.segments.iter().all(|s| !s.discontinuity));
    }

    /// A step back that is interleave — sound a little behind picture — is
    /// not a break.
    #[test]
    fn a_small_step_back_is_not_a_break() {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = sink_in(&dir, HlsConfig::default());
        feed(&mut sink, 0, 8, |m| m);
        feed(&mut sink, 500, 1, |m| m);
        feed(&mut sink, 800, 12, |m| m);
        let playlist = written(sink, &dir);
        assert!(playlist.segments.iter().all(|s| !s.discontinuity));
        assert_eq!(playlist.segments.len(), 2);
    }

    /// A buffer with no timestamp — bytes a muxer emitted between two
    /// stamped ones — belongs to the segment being written. It is not a
    /// timestamp of zero: read as one, an hour into a stream it would be a
    /// step back of an hour, and every such buffer a break and a
    /// one-buffer segment.
    #[test]
    fn an_unstamped_buffer_is_not_a_break() {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = sink_in(&dir, HlsConfig::default());
        let arena = SharedArena::new(64, 4).unwrap();
        let unstamped = |sink: &mut HlsSink| {
            let slot = arena.acquire().unwrap();
            let metadata = Metadata::new().with_pts(ClockTime::NONE);
            sink.consume(&ConsumeContext::new(&Buffer::new(
                MemoryHandle::with_len(slot, 64),
                metadata,
            )))
            .unwrap();
            arena.reclaim();
        };
        // An hour in, so that "zero" would be far behind.
        feed(&mut sink, 3_600_000, 5, |m| m);
        unstamped(&mut sink);
        feed(&mut sink, 3_600_500, 5, |m| m);
        unstamped(&mut sink);
        feed(&mut sink, 3_601_000, 10, |m| m);
        let playlist = written(sink, &dir);
        let segments: Vec<(f64, bool)> = playlist
            .segments
            .iter()
            .map(|s| (s.duration, s.discontinuity))
            .collect();
        assert_eq!(segments, [(1.0, false), (1.0, false)]);
    }

    /// In a live window the tag leaves with its segment, and the playlist
    /// counts the ones that have gone.
    #[test]
    fn discontinuities_that_left_the_window_are_counted() {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = HlsSink::new(HlsConfig {
            output_dir: dir.path().to_path_buf(),
            segment_duration: 1.0,
            playlist_length: 2,
            ..Default::default()
        })
        .unwrap();
        // Four timelines of one segment each: three breaks.
        for timeline in 0..4u64 {
            feed(&mut sink, timeline * 100_000, 10, Metadata::discont);
        }
        // Listed while live: the last two finished segments, the second and
        // third timelines'. The first break's tag is in the window still —
        // it is on the second timeline's segment — so none has left.
        let live = |sink: &HlsSink| match m3u8::parse(&sink.generate_media_playlist()).unwrap() {
            Playlist::Media(playlist) => playlist,
            Playlist::Master(_) => unreachable!(),
        };
        let playlist = live(&sink);
        assert_eq!(playlist.media_sequence, 2);
        assert_eq!(playlist.discontinuity_sequence, 0);
        assert!(playlist.segments.iter().all(|s| s.discontinuity));

        // Two more timelines push two tagged segments out.
        for timeline in 4..6u64 {
            feed(&mut sink, timeline * 100_000, 10, Metadata::discont);
        }
        let playlist = live(&sink);
        assert_eq!(playlist.media_sequence, 4);
        assert_eq!(playlist.discontinuity_sequence, 2);
    }

    /// Dated segments: the first by the wall clock when it began, the rest
    /// by how far their timestamps are from it — and the wall clock again
    /// after a break, where timestamps say nothing about elapsed time.
    #[test]
    fn segments_are_dated_from_the_wall_clock_and_the_timestamps() {
        let now = || {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos() as u64
        };
        let dir = tempfile::tempdir().unwrap();
        let mut sink = sink_in(
            &dir,
            HlsConfig {
                program_date_time: true,
                ..Default::default()
            },
        );
        let before = now();
        feed(&mut sink, 5_000, 30, |m| m);
        let between = now();
        feed(&mut sink, 900_000, 10, Metadata::discont);
        let after = now();
        let playlist = written(sink, &dir);

        // In milliseconds, which is what the tag is written to (and the
        // reader goes through a float, so the last digits of a nanosecond
        // count are not to be compared).
        let ms = |ns: u64| (ns + 500_000) / 1_000_000;
        let dates: Vec<u64> = playlist
            .segments
            .iter()
            .map(|s| ms(s.program_date_time.expect("every segment is dated")))
            .collect();
        assert_eq!(dates.len(), 4);
        assert!(
            (before / 1_000_000..=ms(between)).contains(&dates[0]),
            "{dates:?}"
        );
        // A second of stream is a second of date, however fast it was fed.
        assert_eq!(dates[1] - dates[0], 1_000);
        assert_eq!(dates[2] - dates[0], 2_000);
        // The break is dated when it happened, not fifteen minutes on.
        assert!(
            (between / 1_000_000..=ms(after)).contains(&dates[3]),
            "{dates:?}"
        );

        // Not asked for, not written.
        let dir = tempfile::tempdir().unwrap();
        let mut sink = sink_in(&dir, HlsConfig::default());
        feed(&mut sink, 0, 10, |m| m);
        let playlist = written(sink, &dir);
        assert!(
            playlist
                .segments
                .iter()
                .all(|s| s.program_date_time.is_none())
        );
    }

    // ---- #748 ---------------------------------------------------------

    /// A live sink writing one-second segments into `dir`, listing the last
    /// `playlist_length` of them.
    fn live_sink_in(dir: &tempfile::TempDir, playlist_length: u32) -> HlsSink {
        HlsSink::new(HlsConfig {
            output_dir: dir.path().to_path_buf(),
            segment_duration: 1.0,
            playlist_length,
            ..Default::default()
        })
        .unwrap()
    }

    /// The segments the playlist on disk lists, by file name; none before
    /// one has been written.
    fn listed_on_disk(dir: &tempfile::TempDir) -> Vec<String> {
        let Ok(text) = std::fs::read_to_string(dir.path().join("playlist.m3u8")) else {
            return Vec::new();
        };
        match m3u8::parse(&text).unwrap() {
            Playlist::Media(playlist) => playlist.segments.into_iter().map(|s| s.uri).collect(),
            Playlist::Master(_) => panic!("a media playlist"),
        }
    }

    /// The number in a segment's file name.
    fn number(uri: &str) -> u64 {
        uri.trim_start_matches("segment_")
            .trim_end_matches(".ts")
            .parse()
            .unwrap()
    }

    /// Which of `segment_000001.ts` up to `segment_{last}.ts` are on disk.
    fn segments_on_disk(dir: &tempfile::TempDir, last: u64) -> Vec<u64> {
        (1..=last)
            .filter(|n| dir.path().join(format!("segment_{n:06}.ts")).exists())
            .collect()
    }

    /// A segment that leaves a live playlist stays on disk for as long as a
    /// client that read a playlist listing it may still ask for it: its own
    /// length and the playlist's (RFC 8216 §6.2.2), `playlist_length + 1`
    /// segments. It was deleted the moment it left, before the playlist
    /// that no longer lists it was written, so a client that had just been
    /// told to start at the oldest segment asked for a file that was gone.
    #[test]
    fn a_segment_that_leaves_the_playlist_stays_on_disk() {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = live_sink_in(&dir, 2);
        // Every playlist a client could have read, oldest first.
        let mut read: Vec<Vec<String>> = Vec::new();
        for second in 0..8u64 {
            read.extend(Some(listed_on_disk(&dir)).filter(|listed| !listed.is_empty()));
            // A second of stream, a keyframe first: past the first second
            // it closes segment `second`, and the playlist is written again.
            feed(&mut sink, second * 1_000, 10, |m| m);
            // The last three playlists — read a moment ago, or as long ago
            // as a playlist lasts and a segment — list nothing that is gone.
            for (cuts, listed) in read.iter().rev().take(3).enumerate() {
                for uri in listed {
                    assert!(
                        dir.path().join(uri).exists(),
                        "{uri}, listed by the playlist {} cut(s) back, is gone \
                         once segment {second} is closed",
                        cuts + 1
                    );
                }
            }
            // And nothing else is kept: on disk is what those list, what the
            // new one lists, and the segment being written.
            let now = listed_on_disk(&dir);
            let mut kept: Vec<u64> = read
                .iter()
                .rev()
                .take(3)
                .chain([&now])
                .flatten()
                .map(|uri| number(uri))
                .chain([second + 1])
                .collect();
            kept.sort_unstable();
            kept.dedup();
            assert_eq!(
                segments_on_disk(&dir, second + 2),
                kept,
                "once segment {second} is closed"
            );
        }

        // Seven segments closed and the eighth open: two listed, the three
        // that left last kept.
        assert_eq!(segments_on_disk(&dir, 9), [3, 4, 5, 6, 7, 8]);
        // The window itself moves as it did.
        assert_eq!(
            listed_on_disk(&dir),
            ["segment_000006.ts", "segment_000007.ts"]
        );
        assert_eq!(sink.stats().media_sequence, 6);

        // The end of the stream deletes nothing: a client may be playing
        // the last playlist but one.
        sink.finalize().unwrap();
        assert_eq!(segments_on_disk(&dir, 9), [3, 4, 5, 6, 7, 8]);
    }

    /// A segment longer than those after it is kept for as long as it lasts
    /// and the longest playlist that listed it does (RFC 8216 §6.2.2,
    /// #862). Counted in segments, it was deleted two seconds early here.
    #[test]
    fn a_long_segment_is_kept_by_its_length_not_by_a_count() {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = live_sink_in(&dir, 3);
        // Segment 1 is two seconds long: there is no keyframe at one second.
        feed(&mut sink, 0, 10, |m| m);
        feed(&mut sink, 1_000, 10, |mut m| {
            m.flags = m.flags.remove(crate::metadata::BufferFlags::SYNC_POINT);
            m
        });
        // Then a segment a second. It leaves the playlist at five seconds,
        // and the longest one that listed it is four seconds long, so its
        // file is due at 5 + 2 + 4.
        for second in 2..11u64 {
            feed(&mut sink, second * 1_000, 10, |m| m);
        }
        assert_eq!(
            listed_on_disk(&dir),
            [
                "segment_000007.ts",
                "segment_000008.ts",
                "segment_000009.ts"
            ]
        );
        assert_eq!(segments_on_disk(&dir, 11), (1..=10).collect::<Vec<_>>());

        // Segment 2 left a second later and lasts a second less: due too.
        // Segment 3 is not: it left at seven, and what counts is the
        // four-second playlist that listed it first, not the three-second
        // one that listed it last.
        feed(&mut sink, 11_000, 10, |m| m);
        assert_eq!(segments_on_disk(&dir, 12), (3..=11).collect::<Vec<_>>());

        // At twelve seconds it is, and segment 4, which only playlists of
        // three seconds listed and which left at eight.
        feed(&mut sink, 12_000, 10, |m| m);
        assert_eq!(segments_on_disk(&dir, 13), (5..=12).collect::<Vec<_>>());
    }

    /// A VOD playlist is the whole recording, whatever `playlist_length`
    /// says (#802): with `is_vod` alone set, the default of five slid it
    /// and deleted the start of the recording.
    #[test]
    fn a_vod_keeps_every_segment() {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = HlsSink::new(HlsConfig {
            output_dir: dir.path().to_path_buf(),
            segment_duration: 1.0,
            playlist_length: 1,
            is_vod: true,
            ..Default::default()
        })
        .unwrap();
        feed(&mut sink, 0, 80, |m| m);
        let playlist = written(sink, &dir);
        assert_eq!(playlist.media_sequence, 1);
        assert_eq!(playlist.segments.len(), 8);
        assert_eq!(segments_on_disk(&dir, 9), [1, 2, 3, 4, 5, 6, 7, 8]);
    }

    /// A retired segment the sink cannot delete is logged; one already gone
    /// is not. The error was dropped, so a file left behind in a live
    /// output directory went unseen.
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

        // A window of one: a segment leaves the playlist when the next is
        // closed, and its file goes two cuts after that.
        let dir = tempfile::tempdir().unwrap();
        let mut sink = live_sink_in(&dir, 1);
        feed(&mut sink, 0, 10, |m| m);
        feed(&mut sink, 1_000, 10, |m| m);
        // Segment 1 is closed and listed. A directory takes its name, so it
        // cannot be deleted.
        let first = dir.path().join("segment_000001.ts");
        std::fs::remove_file(&first).unwrap();
        std::fs::create_dir(&first).unwrap();

        let log = Log::default();
        let writer = log.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(move || writer.clone())
            .with_ansi(false)
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            // Closes segment 2: segment 1 leaves the playlist.
            feed(&mut sink, 2_000, 10, |m| m);
            // Segment 2's file goes before the sink deletes it.
            std::fs::remove_file(dir.path().join("segment_000002.ts")).unwrap();
            // Segment 1's file is deleted at the fourth cut, segment 2's at
            // the fifth.
            for second in 3..6u64 {
                feed(&mut sink, second * 1_000, 10, |m| m);
            }
        });

        let log = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
        assert!(log.contains("segment_000001.ts"), "logged: {log:?}");
        assert!(!log.contains("segment_000002.ts"), "logged: {log:?}");
        assert!(first.is_dir());
        // Segment 3 is kept still, and 6 is being written.
        assert_eq!(segments_on_disk(&dir, 7), [1, 3, 4, 5, 6]);
    }

    /// The files go after the playlist is written, never before: a cut
    /// whose playlist cannot be written deletes nothing, since clients are
    /// still reading the one before it.
    #[test]
    fn a_playlist_that_cannot_be_written_deletes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = live_sink_in(&dir, 1);
        for second in 0..4u64 {
            feed(&mut sink, second * 1_000, 10, |m| m);
        }
        // Segments 1 and 2 have left the playlist; the next cut would delete
        // segment 1's file. But the playlist cannot be written: a directory
        // took its name.
        let playlist = dir.path().join("playlist.m3u8");
        std::fs::remove_file(&playlist).unwrap();
        std::fs::create_dir(&playlist).unwrap();

        let arena = SharedArena::new(64, 1).unwrap();
        let cut = Buffer::new(
            MemoryHandle::with_len(arena.acquire().unwrap(), 64),
            Metadata::from_sequence(40)
                .with_pts(ClockTime::from_millis(4_000))
                .keyframe(),
        );
        let err = sink.consume(&ConsumeContext::new(&cut)).unwrap_err();
        assert!(err.to_string().contains("playlist"), "{err}");
        // Segment 4 closed and segment 3 retired, and nothing deleted.
        assert_eq!(segments_on_disk(&dir, 5), [1, 2, 3, 4]);
    }
}
