//! M3U8 playlists, read (#345).
//!
//! `HlsSink` writes these; this is the other direction, and
//! what an HLS client is built on. Hand-rolled on purpose: the format is
//! line-oriented and small, the writer next door already owns its
//! vocabulary, and a playlist written by `HlsSink` and read back here is
//! test coverage neither would have alone.
//!
//! It is a **parser, not a policy**. A playlist using something the client
//! cannot play — encrypted segments, fragmented-MP4 with an `EXT-X-MAP` — is
//! parsed faithfully, and [`MediaPlaylist::unsupported`] says what the
//! obstacle is; refusing to play it is the client's decision, with a reason
//! it can show. Tags this module does not know are ignored, as RFC 8216 §4.1
//! requires, except vendor tags (`#EXT-X-TWITCH-…` and the like), which are
//! kept verbatim on the segment or playlist they belong to: they are how a
//! service says things the standard has no tag for.
//!
//! URIs are returned **as written**. Resolving a relative one needs the URL
//! the playlist was actually served from — after redirects — which the
//! parser does not have.
//!
//! No feature gate and no dependencies: it is text in, structs out.

use crate::error::{Error, Result};

/// The custom `Metadata` entry, a `u64`, in which `HlsSrc` gives the first
/// buffer of each segment that segment's **discontinuity sequence number**
/// ([`MediaPlaylist::discontinuity_sequence_of`]).
///
/// It is how a demuxer reading two renditions at once (#360) knows which
/// of their timestamps can be compared: two segments with the same number
/// share a timeline, whichever playlist lists them, and across a change of
/// number timestamps are unrelated — an advertisement stitched in starts
/// its clock wherever it likes.
pub const DISCONTINUITY_SEQUENCE: &str = "hls/discontinuity-sequence";

/// The `Metadata::stream_id` of the bytes `HlsSrc` reads from a separate
/// **audio rendition** (#360). The variant's own segments are stream 0.
pub const AUDIO_RENDITION_STREAM: u32 = 1;

/// A parsed playlist: one or the other, decided by what it contains.
#[derive(Debug, Clone, PartialEq)]
pub enum Playlist {
    /// A multivariant ("master") playlist: a menu of renditions.
    Master(MasterPlaylist),
    /// A media playlist: the segments of one rendition.
    Media(MediaPlaylist),
}

/// A multivariant playlist (RFC 8216 §4.3.4).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MasterPlaylist {
    /// The variants, in playlist order.
    pub variants: Vec<Variant>,
    /// `EXT-X-MEDIA` alternate renditions.
    pub renditions: Vec<Rendition>,
    /// `EXT-X-SESSION-DATA` entries as `(DATA-ID, VALUE or URI)`.
    pub session_data: Vec<(String, String)>,
    /// Vendor tags that are not attached to a variant, as `(name, value)`.
    pub vendor: Vec<(String, String)>,
}

/// One `EXT-X-STREAM-INF` entry: a rendition of the whole presentation.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Variant {
    /// The media playlist, as written.
    pub uri: String,
    /// `BANDWIDTH`: peak bits per second.
    pub bandwidth: u64,
    /// `AVERAGE-BANDWIDTH`.
    pub average_bandwidth: Option<u64>,
    /// `RESOLUTION` as `(width, height)`.
    pub resolution: Option<(u32, u32)>,
    /// `FRAME-RATE`.
    pub frame_rate: Option<f64>,
    /// `CODECS`, split: `["avc1.64002A", "mp4a.40.2"]`.
    pub codecs: Vec<String>,
    /// `VIDEO` group id.
    pub video: Option<String>,
    /// `AUDIO` group id.
    pub audio: Option<String>,
}

impl Variant {
    /// The human name of this variant: the `NAME` of the `EXT-X-MEDIA` entry
    /// its `VIDEO` group points at (`"1080p60 (source)"`), when there is one.
    pub fn name<'a>(&self, master: &'a MasterPlaylist) -> Option<&'a str> {
        let group = self.video.as_deref()?;
        master
            .renditions
            .iter()
            .find(|r| r.media_type == "VIDEO" && r.group_id == group)
            .map(|r| r.name.as_str())
    }

    /// Whether every codec this variant declares starts with one of
    /// `prefixes` (`["avc1", "mp4a"]`). A variant that declares none is
    /// taken at its word: there is nothing to refuse it on.
    pub fn uses_only(&self, prefixes: &[&str]) -> bool {
        self.codecs
            .iter()
            .all(|codec| prefixes.iter().any(|p| codec.starts_with(p)))
    }

    /// Whether this variant says it has sound and no picture: it declares
    /// codecs, every one of them an audio codec, and no resolution. A
    /// variant that declares nothing is not assumed to be anything.
    ///
    /// Services list one beside the video variants (a radio mode), and it
    /// is always the lowest bandwidth — so "the lowest quality" has to know
    /// not to mean it.
    pub fn is_audio_only(&self) -> bool {
        const AUDIO: [&str; 7] = ["mp4a", "ac-3", "ec-3", "opus", "Opus", "fLaC", "alac"];
        self.resolution.is_none()
            && !self.codecs.is_empty()
            && self
                .codecs
                .iter()
                .all(|codec| AUDIO.iter().any(|p| codec.starts_with(p)))
    }
}

/// One `EXT-X-MEDIA` entry: an alternate rendition.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Rendition {
    /// `TYPE`: `AUDIO`, `VIDEO`, `SUBTITLES` or `CLOSED-CAPTIONS`.
    pub media_type: String,
    /// `GROUP-ID`.
    pub group_id: String,
    /// `NAME`.
    pub name: String,
    /// `URI`, as written; absent when the rendition is muxed into the
    /// variant itself.
    pub uri: Option<String>,
    /// `LANGUAGE`.
    pub language: Option<String>,
    /// `DEFAULT=YES`.
    pub default: bool,
    /// `AUTOSELECT=YES`.
    pub autoselect: bool,
}

/// `EXT-X-PLAYLIST-TYPE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaylistType {
    /// Segments are only ever appended.
    Event,
    /// The playlist will not change.
    Vod,
}

/// A media playlist (RFC 8216 §4.3.3).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MediaPlaylist {
    /// `EXT-X-VERSION`.
    pub version: u32,
    /// `EXT-X-TARGETDURATION` in seconds: an upper bound on every segment,
    /// and what the reload cadence is derived from.
    pub target_duration: f64,
    /// `EXT-X-MEDIA-SEQUENCE`: the sequence number of the first segment
    /// listed. A live window slides by raising it.
    pub media_sequence: u64,
    /// `EXT-X-DISCONTINUITY-SEQUENCE`.
    pub discontinuity_sequence: u64,
    /// `EXT-X-ENDLIST`: no more segments are coming.
    pub end_list: bool,
    /// `EXT-X-PLAYLIST-TYPE`.
    pub playlist_type: Option<PlaylistType>,
    /// The segments, in order.
    pub segments: Vec<Segment>,
    /// `EXT-X-DATERANGE` entries, each its attribute list.
    pub date_ranges: Vec<Vec<(String, String)>>,
    /// Vendor tags that precede no segment — after the last one, usually —
    /// as `(name, value)`. This is where `#EXT-X-TWITCH-PREFETCH` lands.
    pub vendor: Vec<(String, String)>,
    /// `EXT-X-PART-INF`'s `PART-TARGET`, seconds: an upper bound on every
    /// part, as the target duration is on every segment (LL-HLS).
    pub part_target: Option<f64>,
    /// `EXT-X-SERVER-CONTROL`: what the server offers a client.
    pub server_control: ServerControl,
    /// `EXT-X-PRELOAD-HINT`s: resources the server names before it has
    /// them, whose request it holds open until it does.
    pub preload_hints: Vec<PreloadHint>,
    /// The segment being written (LL-HLS): the parts listed after the last
    /// segment, which has no URI yet. Its sequence number is
    /// [`end_sequence`](Self::end_sequence), and its `duration` the sum of
    /// its parts so far. `None` when no part follows the last segment.
    /// Boxed: most playlists have none, and a `Segment` is large.
    pub in_progress: Option<Box<Segment>>,
}

/// One `EXT-X-PART` (draft-pantos-hls-rfc8216bis §4.4.4.9): a piece of a
/// segment, published as soon as it is encoded, so that a client can play
/// a segment before it is complete.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PartialSegment {
    /// `URI`, as written.
    pub uri: String,
    /// `DURATION`, seconds.
    pub duration: f64,
    /// `INDEPENDENT=YES`: it begins with a frame that needs no other, so
    /// playback may start here.
    pub independent: bool,
    /// `BYTERANGE`: the part is a piece of its resource.
    pub byte_range: Option<PartRange>,
    /// `GAP=YES`: the server has nothing for it. A part whose tag cannot
    /// be read is one too: it keeps its place, because parts are counted
    /// (a blocking reload asks for one by its index), and nothing asks for
    /// it.
    pub gap: bool,
    /// Named by `EXT-X-PRELOAD-HINT`, not listed yet
    /// ([`MediaPlaylist::promote_preload_hint`]). Its duration is the part
    /// target, and a request for it is answered when it exists.
    pub hinted: bool,
}

/// A piece of a resource: `length` bytes from `offset`, or everything from
/// `offset` on when the length is not known (a preload hint's
/// `BYTERANGE-START` with no `BYTERANGE-LENGTH`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartRange {
    /// The first byte.
    pub offset: u64,
    /// How many bytes; `None` for the rest of the resource.
    pub length: Option<u64>,
}

/// `EXT-X-SERVER-CONTROL`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ServerControl {
    /// `CAN-BLOCK-RELOAD=YES`: a reload asking for a segment or part not
    /// yet published (`_HLS_msn`, `_HLS_part`) is held until it is.
    pub can_block_reload: bool,
    /// `PART-HOLD-BACK`, seconds: how far from the end a client playing
    /// parts should start, at the least.
    pub part_hold_back: Option<f64>,
    /// `HOLD-BACK`, seconds: the same, for a client playing segments.
    pub hold_back: Option<f64>,
    /// `CAN-SKIP-UNTIL`, seconds: a reload may skip older segments
    /// (`_HLS_skip`). Read, not used.
    pub can_skip_until: Option<f64>,
}

/// One `EXT-X-PRELOAD-HINT`.
#[derive(Debug, Clone, PartialEq)]
pub struct PreloadHint {
    /// `TYPE`: `PART` or `MAP`.
    pub kind: String,
    /// `URI`, as written.
    pub uri: String,
    /// `BYTERANGE-START` and `BYTERANGE-LENGTH`.
    pub byte_range: Option<PartRange>,
}

/// Why a client that plays plain MPEG-TS cannot play a playlist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unsupported {
    /// Segments are encrypted (`EXT-X-KEY` with this `METHOD`).
    Encrypted(String),
}

/// What a playlist's segments are.
///
/// HLS has two containers and one way to tell them apart: fragmented MP4
/// needs an initialization segment, named by `EXT-X-MAP`; MPEG-TS has no
/// use for one. It decides the demuxer, so it decides the graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Container {
    /// MPEG transport stream segments.
    #[default]
    MpegTs,
    /// Fragmented MP4 (CMAF): an init segment, then `moof` + `mdat`.
    FragmentedMp4,
}

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Encrypted(method) => {
                write!(f, "segments are encrypted (EXT-X-KEY METHOD={method})")
            }
        }
    }
}

impl MediaPlaylist {
    /// The total duration of the listed segments, in seconds.
    pub fn duration(&self) -> f64 {
        self.segments.iter().map(|s| s.duration).sum()
    }

    /// The segment playing at `seconds` into the playlist, as `(index into
    /// `segments`, the time that segment starts at)`.
    ///
    /// Times are the running sum of `EXTINF`, which is all a playlist says
    /// about time: a segment's stated length is rounded (to a whole second,
    /// in old playlists), so this is where the *playlist* puts `seconds`,
    /// good to within what the rounding adds up to. Past the end it is the
    /// last segment; `None` only for a playlist that lists nothing.
    pub fn locate(&self, seconds: f64) -> Option<(usize, f64)> {
        let mut start = 0.0;
        let last = self.segments.len().checked_sub(1)?;
        for (index, segment) in self.segments.iter().enumerate() {
            if seconds < start + segment.duration || index == last {
                return Some((index, start));
            }
            start += segment.duration;
        }
        None
    }

    /// When the segment with this sequence number starts, in seconds after
    /// the first one listed: the running sum of `EXTINF`, as
    /// [`locate`](Self::locate) counts. `None` if it is not listed.
    pub fn start_of(&self, sequence: u64) -> Option<f64> {
        let index = usize::try_from(sequence.checked_sub(self.media_sequence)?).ok()?;
        (index < self.segments.len())
            .then(|| self.segments[..index].iter().map(|s| s.duration).sum())
    }

    /// The **discontinuity sequence number** of the segment with this
    /// sequence number: `EXT-X-DISCONTINUITY-SEQUENCE` plus the
    /// `EXT-X-DISCONTINUITY` tags up to and including its own (RFC 8216
    /// §6.2.2). `None` if it is not listed.
    ///
    /// The number renditions agree on. Their playlists need not number
    /// their segments alike, or cut them at the same places, but the
    /// discontinuities are the presentation's, so a segment of the video
    /// and a segment of the audio with the same number are on the same
    /// timeline — which is what the tag was made for.
    ///
    /// The segment being written ([`in_progress`](Self::in_progress)) has
    /// one too: it follows every listed segment.
    pub fn discontinuity_sequence_of(&self, sequence: u64) -> Option<u64> {
        let index = usize::try_from(sequence.checked_sub(self.media_sequence)?).ok()?;
        let (upto, own) = match self.segments.get(..=index) {
            Some(upto) => (upto, false),
            // The segment being written, and nothing further on.
            None if sequence == self.end_sequence() => {
                let writing = self.in_progress.as_deref()?;
                (&self.segments[..], writing.discontinuity)
            }
            None => return None,
        };
        let breaks = upto.iter().filter(|s| s.discontinuity).count() as u64 + u64::from(own);
        Some(self.discontinuity_sequence.saturating_add(breaks))
    }

    /// Segments the origin has announced ahead of finishing them, as their
    /// URIs, in order.
    ///
    /// A hint is a promise that the URI will be a segment: asked for now,
    /// the origin holds the request and sends the segment as it is encoded,
    /// which is how a client gets under the latency of "a segment exists
    /// once it is complete". The only source read is Twitch's vendor tag;
    /// LL-HLS's `EXT-X-PRELOAD-HINT` names a *part*, which is another
    /// mechanism.
    pub fn prefetch_hints(&self) -> impl Iterator<Item = &str> {
        self.vendor
            .iter()
            .filter(|(name, _)| name == TWITCH_PREFETCH)
            .map(|(_, uri)| uri.as_str())
            .filter(|uri| !uri.is_empty())
    }

    /// List the hinted segments as segments, after the last one, and
    /// return how many there were.
    ///
    /// Each takes the next sequence number — which is the one it will have
    /// when a later playlist lists it properly, so a client that follows
    /// sequence numbers fetches it once. What a hint does not say is
    /// extrapolated from the last listed segment: its duration, and its
    /// date from that. It cannot say that a discontinuity precedes it,
    /// either; one that turns out to have is noticed downstream by the
    /// leap in its timestamps, not here.
    ///
    /// The hints are consumed, so this can be called twice. A finished
    /// playlist has nothing upcoming, whatever it says.
    ///
    /// Nor is anything promoted beside a segment in progress
    /// ([`in_progress`](Self::in_progress), LL-HLS parts): its parts
    /// already describe the edge, and it holds the sequence number a hint
    /// would take, so the two would share it and the segment in progress
    /// could no longer be reached by it. A `PART` preload hint counts as
    /// one, listed or not yet: it is the first part of a segment in
    /// progress, and [`promote_preload_hint`](Self::promote_preload_hint)
    /// makes it one (#608).
    pub fn promote_hints(&mut self) -> usize {
        let hints: Vec<String> = self.prefetch_hints().map(str::to_string).collect();
        self.vendor.retain(|(name, _)| name != TWITCH_PREFETCH);
        let part_hinted = self
            .preload_hints
            .iter()
            .any(|hint| hint.kind == "PART" && !hint.uri.is_empty());
        if self.end_list || self.in_progress.is_some() || part_hinted {
            return 0;
        }
        for uri in &hints {
            let last = self.segments.last();
            let duration = last.map_or(self.target_duration, |s| s.duration);
            let segment = Segment {
                uri: uri.clone(),
                duration,
                sequence: self.end_sequence(),
                program_date_time: last.and_then(|s| {
                    let length = (s.duration * 1e9) as u64;
                    Some(s.program_date_time?.saturating_add(length))
                }),
                key_method: last.and_then(|s| s.key_method.clone()),
                map_uri: last.and_then(|s| s.map_uri.clone()),
                map_byte_range: last.and_then(|s| s.map_byte_range),
                prefetch: true,
                ..Default::default()
            };
            self.segments.push(segment);
        }
        hints.len()
    }

    /// The sequence number one past the last segment the playlist *lists* —
    /// [`end_sequence`](Self::end_sequence) less any promoted hints. What
    /// the origin has committed to, as opposed to what it has announced.
    pub fn listed_end_sequence(&self) -> u64 {
        let hinted = self
            .segments
            .iter()
            .rev()
            .take_while(|s| s.prefetch)
            .count();
        self.end_sequence() - hinted as u64
    }

    /// The sequence number one past the last listed segment.
    pub fn end_sequence(&self) -> u64 {
        self.media_sequence + self.segments.len() as u64
    }

    /// The segment with this sequence number, if it is still listed.
    pub fn segment(&self, sequence: u64) -> Option<&Segment> {
        let index = sequence.checked_sub(self.media_sequence)?;
        self.segments.get(usize::try_from(index).ok()?)
    }

    /// The segment with this sequence number, listed or being written: the
    /// one whose parts a client playing parts reads.
    pub fn segment_or_in_progress(&self, sequence: u64) -> Option<&Segment> {
        self.segment(sequence).or_else(|| {
            self.in_progress
                .as_deref()
                .filter(|_| sequence == self.end_sequence())
        })
    }

    /// Whether the playlist lists parts (LL-HLS).
    pub fn has_parts(&self) -> bool {
        self.in_progress.is_some() || self.segments.iter().any(|s| !s.parts.is_empty())
    }

    /// Where the next part to be published will be, as `(sequence number,
    /// part index)`: after the last part listed, hinted ones aside. What a
    /// blocking reload asks for (`_HLS_msn`, `_HLS_part`).
    ///
    /// The segment being written may turn out to end where it is, and the
    /// part to belong to the next one; a server that holds the request
    /// answers it then too.
    pub fn next_part(&self) -> (u64, usize) {
        let listed = self.in_progress.as_ref().map_or(0, |writing| {
            writing.parts.iter().filter(|p| !p.hinted).count()
        });
        (self.end_sequence(), listed)
    }

    /// Where a client playing parts joins a live playlist, as `(sequence
    /// number, part index)`: `PART-HOLD-BACK` from the end (three part
    /// targets where the server states none, the draft's minimum
    /// recommendation), moved back to a part playback can start at — one
    /// marked `INDEPENDENT`, or the first of a segment. `None` without
    /// parts, or without a part target to measure the hold-back by.
    pub fn part_edge(&self) -> Option<(u64, usize)> {
        let hold_back = self
            .server_control
            .part_hold_back
            .or(self.part_target.map(|target| 3.0 * target))?;
        let parts: Vec<(u64, usize, &PartialSegment)> = self
            .segments
            .iter()
            .chain(self.in_progress.as_deref())
            .flat_map(|segment| {
                segment
                    .parts
                    .iter()
                    .enumerate()
                    .filter(|(_, part)| !part.hinted)
                    .map(move |(index, part)| (segment.sequence, index, part))
            })
            .collect();
        let mut at = parts.len();
        let mut behind = 0.0;
        while at > 0 && behind < hold_back {
            at -= 1;
            behind += parts[at].2.duration.max(0.0);
        }
        // No hold-back at all: the newest part, not one past it.
        at = at.min(parts.len().checked_sub(1)?);
        while at > 0 && !(parts[at].2.independent || parts[at].1 == 0) {
            at -= 1;
        }
        parts.get(at).map(|&(sequence, index, _)| (sequence, index))
    }

    /// List the `EXT-X-PRELOAD-HINT` of type `PART` as the next part of
    /// the segment being written, and say whether there was one.
    ///
    /// The hint does not say which segment its part belongs to: it is the
    /// part after the last one listed, which is the segment being written's
    /// — unless the server ends that segment where it is, and the part
    /// opens the next. A client that started it finds it in a later
    /// playlist by its URI. Consumed, so this can be called twice; a
    /// finished playlist has nothing upcoming.
    pub fn promote_preload_hint(&mut self) -> bool {
        // The first `PART` hint with a URI, the one `promote_hints` defers
        // to: a hint without one names nothing to fetch (before review, the
        // first `PART` hint was taken, and a URI-less one ahead of a real
        // one left neither promotion to run).
        let Some(at) = self
            .preload_hints
            .iter()
            .position(|h| h.kind == "PART" && !h.uri.is_empty())
        else {
            return false;
        };
        let hint = self.preload_hints.remove(at);
        if self.end_list {
            return false;
        }
        let part = PartialSegment {
            uri: hint.uri,
            duration: self.part_target.unwrap_or(0.0),
            byte_range: hint.byte_range,
            hinted: true,
            ..Default::default()
        };
        if self.in_progress.is_none() {
            let last = self.segments.last();
            self.in_progress = Some(Box::new(Segment {
                sequence: self.end_sequence(),
                program_date_time: last.and_then(|s| {
                    Some(
                        s.program_date_time?
                            .saturating_add((s.duration.max(0.0) * 1e9) as u64),
                    )
                }),
                key_method: last.and_then(|s| s.key_method.clone()),
                map_uri: last.and_then(|s| s.map_uri.clone()),
                map_byte_range: last.and_then(|s| s.map_byte_range),
                ..Default::default()
            }));
        }
        let writing = self.in_progress.as_mut().expect("just made");
        writing.duration += part.duration;
        writing.parts.push(part);
        true
    }

    /// What stands between this playlist and a client that does not
    /// decrypt, if anything.
    pub fn unsupported(&self) -> Option<Unsupported> {
        self.segments.iter().find_map(|s| {
            s.key_method
                .as_deref()
                .filter(|m| *m != "NONE")
                .map(|method| Unsupported::Encrypted(method.to_string()))
        })
    }

    /// What the segments are: fragmented MP4 if any of them has an
    /// initialization segment, MPEG-TS otherwise.
    pub fn container(&self) -> Container {
        if self.segments.iter().any(|s| s.map_uri.is_some()) {
            Container::FragmentedMp4
        } else {
            Container::MpegTs
        }
    }
}

/// One media segment.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Segment {
    /// The segment, as written.
    pub uri: String,
    /// `EXTINF` duration in seconds.
    pub duration: f64,
    /// `EXTINF` title, when not empty.
    pub title: Option<String>,
    /// This segment's media sequence number.
    pub sequence: u64,
    /// `EXT-X-DISCONTINUITY` precedes it: its timestamps, and possibly its
    /// streams, have nothing to do with the segment before.
    pub discontinuity: bool,
    /// `EXT-X-PROGRAM-DATE-TIME` of its first sample, as nanoseconds since
    /// the Unix epoch. Carried forward from an earlier segment's tag by
    /// adding the durations in between, as §4.3.2.6 says a client should.
    pub program_date_time: Option<u64>,
    /// `EXT-X-BYTERANGE` as `(length, offset)`.
    pub byte_range: Option<(u64, u64)>,
    /// The `METHOD` of the `EXT-X-KEY` in force (`"NONE"` included).
    pub key_method: Option<String>,
    /// The `URI` of the `EXT-X-MAP` in force: the initialization segment a
    /// fragmented-MP4 segment cannot be read without.
    pub map_uri: Option<String>,
    /// That tag's `BYTERANGE`, as `(length, offset)`: the init segment is
    /// part of a larger resource.
    pub map_byte_range: Option<(u64, u64)>,
    /// Vendor tags that precede it, as `(name, value)`.
    pub vendor: Vec<(String, String)>,
    /// Announced, not yet listed: the origin has named this segment ahead
    /// of finishing it ([`MediaPlaylist::promote_hints`]). Its duration and
    /// date are extrapolated, and a request for it is answered as the
    /// segment is encoded.
    pub prefetch: bool,
    /// Its `EXT-X-PART`s, in order: the pieces it was published in before
    /// it was complete. A server lists them for the newest segments only.
    pub parts: Vec<PartialSegment>,
}

/// The tag Twitch names upcoming segments with. Undocumented; its shape —
/// `#EXT-X-TWITCH-PREFETCH:<uri>`, after the last segment, in order — is
/// the one streamlink's Twitch plugin reads, and the one seen on the wire.
const TWITCH_PREFETCH: &str = "EXT-X-TWITCH-PREFETCH";

/// The largest `EXT-X-MEDIA-SEQUENCE` taken (#559). Every sequence number in
/// the playlist, and every one a client counts on from it, is this plus a
/// count, so the headroom above it is what keeps that sum from overflowing.
const MAX_MEDIA_SEQUENCE: u64 = 1 << 62;

/// Parse a playlist.
///
/// It is a master playlist if it has any `EXT-X-STREAM-INF`, a media
/// playlist otherwise. The text must begin with `#EXTM3U`.
pub fn parse(text: &str) -> Result<Playlist> {
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    match lines.next() {
        // A byte-order mark in front of the tag is tolerated; some origin
        // servers write one.
        Some(first) if first.trim_start_matches('\u{feff}').starts_with("#EXTM3U") => {}
        _ => {
            return Err(Error::Parse(
                "not an M3U8 playlist: it does not begin with #EXTM3U".into(),
            ));
        }
    }

    let lines: Vec<&str> = lines.collect();
    if lines.iter().any(|l| l.starts_with("#EXT-X-STREAM-INF:")) {
        Ok(Playlist::Master(parse_master(&lines)))
    } else {
        Ok(Playlist::Media(parse_media(&lines)?))
    }
}

/// `#EXT-X-FOO:value` → `("EXT-X-FOO", "value")`; a tag with no value has an
/// empty one. `None` for a comment or a URI.
fn tag(line: &str) -> Option<(&str, &str)> {
    let rest = line.strip_prefix("#EXT")?;
    let (name, value) = match rest.split_once(':') {
        Some((name, value)) => (name, value),
        None => (rest, ""),
    };
    // `name` lost its `#EXT` to `strip_prefix`; give the caller the tag as
    // it is spelled, minus the `#`.
    let whole = &line[1..4 + name.len()];
    Some((whole, value))
}

/// Whether a tag is a vendor extension: `EXT-X-` followed by a name this
/// module does not define. Standard tags it does not *handle* are ignored;
/// these are kept.
fn is_vendor(name: &str) -> bool {
    const STANDARD: &[&str] = &[
        "EXT-X-VERSION",
        "EXT-X-TARGETDURATION",
        "EXT-X-MEDIA-SEQUENCE",
        "EXT-X-DISCONTINUITY-SEQUENCE",
        "EXT-X-ENDLIST",
        "EXT-X-PLAYLIST-TYPE",
        "EXT-X-I-FRAMES-ONLY",
        "EXT-X-DISCONTINUITY",
        "EXT-X-PROGRAM-DATE-TIME",
        "EXT-X-BYTERANGE",
        "EXT-X-KEY",
        "EXT-X-MAP",
        "EXT-X-DATERANGE",
        "EXT-X-GAP",
        "EXT-X-BITRATE",
        "EXT-X-PART",
        "EXT-X-PART-INF",
        "EXT-X-PRELOAD-HINT",
        "EXT-X-RENDITION-REPORT",
        "EXT-X-SERVER-CONTROL",
        "EXT-X-SKIP",
        "EXT-X-START",
        "EXT-X-INDEPENDENT-SEGMENTS",
        "EXT-X-DEFINE",
        "EXT-X-MEDIA",
        "EXT-X-STREAM-INF",
        "EXT-X-I-FRAME-STREAM-INF",
        "EXT-X-SESSION-DATA",
        "EXT-X-SESSION-KEY",
        "EXT-X-CONTENT-STEERING",
    ];
    name.starts_with("EXT-X-") && !STANDARD.contains(&name)
}

fn parse_master(lines: &[&str]) -> MasterPlaylist {
    let mut master = MasterPlaylist::default();
    let mut pending: Option<Variant> = None;

    for line in lines {
        let Some((name, value)) = tag(line) else {
            // A URI line belongs to the STREAM-INF before it; anything else
            // that is not a tag is a comment.
            if !line.starts_with('#')
                && let Some(mut variant) = pending.take()
            {
                variant.uri = line.to_string();
                master.variants.push(variant);
            }
            continue;
        };
        match name {
            "EXT-X-STREAM-INF" => {
                let attrs = attributes(value);
                let get = |key: &str| attr(&attrs, key);
                pending = Some(Variant {
                    uri: String::new(),
                    bandwidth: get("BANDWIDTH").and_then(|v| v.parse().ok()).unwrap_or(0),
                    average_bandwidth: get("AVERAGE-BANDWIDTH").and_then(|v| v.parse().ok()),
                    resolution: get("RESOLUTION").and_then(|v| {
                        let (w, h) = v.split_once(['x', 'X'])?;
                        Some((w.parse().ok()?, h.parse().ok()?))
                    }),
                    frame_rate: get("FRAME-RATE").and_then(|v| v.parse().ok()),
                    codecs: get("CODECS")
                        .map(|v| v.split(',').map(|c| c.trim().to_string()).collect())
                        .unwrap_or_default(),
                    video: get("VIDEO").map(str::to_string),
                    audio: get("AUDIO").map(str::to_string),
                });
            }
            "EXT-X-MEDIA" => {
                let attrs = attributes(value);
                let get = |key: &str| attr(&attrs, key);
                master.renditions.push(Rendition {
                    media_type: get("TYPE").unwrap_or_default().to_string(),
                    group_id: get("GROUP-ID").unwrap_or_default().to_string(),
                    name: get("NAME").unwrap_or_default().to_string(),
                    uri: get("URI").map(str::to_string),
                    language: get("LANGUAGE").map(str::to_string),
                    default: get("DEFAULT") == Some("YES"),
                    autoselect: get("AUTOSELECT") == Some("YES"),
                });
            }
            "EXT-X-SESSION-DATA" => {
                let attrs = attributes(value);
                if let Some(id) = attr(&attrs, "DATA-ID") {
                    let data = attr(&attrs, "VALUE")
                        .or_else(|| attr(&attrs, "URI"))
                        .unwrap_or_default();
                    master.session_data.push((id.to_string(), data.to_string()));
                }
            }
            other if is_vendor(other) => {
                master.vendor.push((other.to_string(), value.to_string()));
            }
            _ => {}
        }
    }
    master
}

fn parse_media(lines: &[&str]) -> Result<MediaPlaylist> {
    let mut playlist = MediaPlaylist {
        version: 1,
        ..Default::default()
    };
    // State that applies to the *next* segment.
    let mut next = Segment::default();
    let mut have_inf = false;
    // State that persists across segments until changed.
    let mut key_method: Option<String> = None;
    let mut map_uri: Option<String> = None;
    let mut map_byte_range: Option<(u64, u64)> = None;
    // The date-time the next segment starts at, when one has been stated:
    // set by a tag, then advanced by each segment's duration.
    let mut clock: Option<u64> = None;
    // BYTERANGE without an offset continues from the previous range's end.
    let mut next_range_offset = 0u64;
    // The same for a part's: from the end of the previous part's range,
    // which must have been of the same resource.
    let mut part_range_end: Option<(String, u64)> = None;

    for line in lines {
        let Some((name, value)) = tag(line) else {
            if line.starts_with('#') {
                continue; // a comment
            }
            // A URI line: the segment is complete.
            let mut segment = std::mem::take(&mut next);
            segment.uri = line.to_string();
            segment.sequence = playlist.media_sequence + playlist.segments.len() as u64;
            segment.key_method = key_method.clone();
            segment.map_uri = map_uri.clone();
            segment.map_byte_range = map_byte_range;
            segment.program_date_time = clock;
            if let Some(start) = clock {
                // Saturating: the duration is the playlist's, and a float
                // cast to an integer is as large as the playlist likes.
                clock = Some(start.saturating_add((segment.duration * 1e9) as u64));
            }
            if !have_inf {
                // RFC 8216 requires an EXTINF per segment; a URI without one
                // is taken as a segment of unknown (zero) duration rather
                // than dropped — dropping it would renumber every segment
                // after it.
                segment.duration = 0.0;
            }
            have_inf = false;
            playlist.segments.push(segment);
            continue;
        };
        match name {
            "EXTINF" => {
                let (duration, title) = value.split_once(',').unwrap_or((value, ""));
                next.duration = seconds(duration);
                next.title = Some(title.trim())
                    .filter(|t| !t.is_empty())
                    .map(str::to_string);
                have_inf = true;
            }
            "EXT-X-VERSION" => playlist.version = value.trim().parse().unwrap_or(1),
            "EXT-X-TARGETDURATION" => {
                playlist.target_duration = seconds(value);
            }
            "EXT-X-MEDIA-SEQUENCE" => {
                let sequence = value.trim().parse().unwrap_or(0);
                // A remote server's number (#559): the sequence numbers of
                // the segments, and of everything a client counts after
                // them, are added to it. Real ones are a counter or a Unix
                // time, nowhere near this.
                if sequence > MAX_MEDIA_SEQUENCE {
                    return Err(Error::Element(format!(
                        "M3U8: EXT-X-MEDIA-SEQUENCE:{sequence} leaves no room for the sequence \
                         numbers that follow it"
                    )));
                }
                playlist.media_sequence = sequence;
            }
            "EXT-X-DISCONTINUITY-SEQUENCE" => {
                playlist.discontinuity_sequence = value.trim().parse().unwrap_or(0);
            }
            "EXT-X-ENDLIST" => playlist.end_list = true,
            "EXT-X-PLAYLIST-TYPE" => {
                playlist.playlist_type = match value.trim() {
                    "VOD" => Some(PlaylistType::Vod),
                    "EVENT" => Some(PlaylistType::Event),
                    _ => None,
                };
            }
            "EXT-X-DISCONTINUITY" => next.discontinuity = true,
            "EXT-X-PROGRAM-DATE-TIME" => {
                if let Some(time) = parse_date_time(value.trim()) {
                    clock = Some(time);
                }
            }
            "EXT-X-BYTERANGE" => {
                let (len, offset) = match value.trim().split_once('@') {
                    Some((len, offset)) => (len.parse().ok(), offset.parse().ok()),
                    None => (value.trim().parse().ok(), Some(next_range_offset)),
                };
                // A range of nothing, or one that runs off the end of the
                // number line, names no bytes that could be asked for. These
                // are a remote server's numbers: checked, not trusted.
                let end = match (len, offset) {
                    (Some(len), Some(offset)) if len > 0 => offset.checked_add(len),
                    _ => None,
                };
                let (Some(len), Some(offset), Some(end)) = (len, offset, end) else {
                    return Err(Error::Element(format!(
                        "M3U8: EXT-X-BYTERANGE:{} is not a byte range",
                        value.trim()
                    )));
                };
                next.byte_range = Some((len, offset));
                next_range_offset = end;
            }
            "EXT-X-KEY" => {
                let attrs = attributes(value);
                key_method = attr(&attrs, "METHOD").map(str::to_string);
            }
            "EXT-X-MAP" => {
                let attrs = attributes(value);
                map_uri = attr(&attrs, "URI").map(str::to_string);
                // `n[@o]`, and for this tag a missing offset is zero — there
                // is no previous range to continue from.
                map_byte_range = match attr(&attrs, "BYTERANGE") {
                    None => None,
                    Some(range) => {
                        let (len, offset) = match range.split_once('@') {
                            Some((len, offset)) => (len.parse().ok(), offset.parse().ok()),
                            None => (range.parse().ok(), Some(0u64)),
                        };
                        match (len, offset) {
                            (Some(len), Some(offset))
                                if len > 0 && offset.checked_add(len).is_some() =>
                            {
                                Some((len, offset))
                            }
                            _ => {
                                return Err(Error::Element(format!(
                                    "M3U8: EXT-X-MAP BYTERANGE=\"{range}\" is not a byte range"
                                )));
                            }
                        }
                    }
                };
            }
            "EXT-X-DATERANGE" => playlist.date_ranges.push(
                attributes(value)
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), v.to_string()))
                    .collect(),
            ),
            "EXT-X-PART" => {
                // One unreadable part costs that part, not the playlist: a
                // client that plays whole segments never asks for it, and
                // one that plays parts goes around it (#347).
                let part = parse_part(value, &mut part_range_end).unwrap_or_else(|e| {
                    tracing::warn!("{e}; the part is taken as a gap");
                    part_range_end = None;
                    let attrs = attributes(value);
                    PartialSegment {
                        uri: attr(&attrs, "URI").unwrap_or_default().to_string(),
                        duration: attr(&attrs, "DURATION").map_or(0.0, seconds),
                        gap: true,
                        ..PartialSegment::default()
                    }
                });
                next.parts.push(part);
            }
            "EXT-X-PART-INF" => {
                let attrs = attributes(value);
                playlist.part_target = attr(&attrs, "PART-TARGET").map(seconds);
            }
            "EXT-X-SERVER-CONTROL" => {
                let attrs = attributes(value);
                let get = |key: &str| attr(&attrs, key);
                playlist.server_control = ServerControl {
                    can_block_reload: get("CAN-BLOCK-RELOAD") == Some("YES"),
                    part_hold_back: get("PART-HOLD-BACK").map(seconds),
                    hold_back: get("HOLD-BACK").map(seconds),
                    can_skip_until: get("CAN-SKIP-UNTIL").map(seconds),
                };
            }
            "EXT-X-PRELOAD-HINT" => {
                let attrs = attributes(value);
                let get = |key: &str| attr(&attrs, key);
                let number = |key: &str| -> std::result::Result<Option<u64>, String> {
                    get(key)
                        .map(|v| v.parse().map_err(|_| format!("{key}={v} is not a number")))
                        .transpose()
                };
                // An unreadable hint is dropped, not the playlist: a hint
                // is a head start, and the part it names is listed in a
                // later playlist anyway (#347).
                let range = number("BYTERANGE-START").and_then(|start| {
                    let length = number("BYTERANGE-LENGTH")?;
                    match (start, length) {
                        (Some(offset), Some(length))
                            if length == 0 || offset.checked_add(length).is_none() =>
                        {
                            Err(format!("it names no bytes ({length} at {offset})"))
                        }
                        _ => Ok((start, length)),
                    }
                });
                let (start, length) = match range {
                    Ok(range) => range,
                    Err(why) => {
                        tracing::warn!(
                            "M3U8: EXT-X-PRELOAD-HINT:{value}: {why}; the hint is dropped"
                        );
                        continue;
                    }
                };
                playlist.preload_hints.push(PreloadHint {
                    kind: get("TYPE").unwrap_or_default().to_string(),
                    uri: get("URI").unwrap_or_default().to_string(),
                    // A length with no start starts at the top.
                    byte_range: (start.is_some() || length.is_some()).then(|| PartRange {
                        offset: start.unwrap_or(0),
                        length,
                    }),
                });
            }
            other if is_vendor(other) => next.vendor.push((other.to_string(), value.to_string())),
            _ => {}
        }
    }
    // Vendor tags after the last segment belong to the playlist.
    playlist.vendor = std::mem::take(&mut next.vendor);
    // Parts after the last segment are the segment being written.
    if !next.parts.is_empty() {
        next.uri = String::new();
        next.sequence = playlist.end_sequence();
        next.duration = next.parts.iter().map(|p| p.duration).sum();
        next.title = None;
        next.key_method = key_method;
        next.map_uri = map_uri;
        next.map_byte_range = map_byte_range;
        next.program_date_time = clock;
        playlist.in_progress = Some(Box::new(next));
    }
    Ok(playlist)
}

/// One `EXT-X-PART`'s attribute list. `previous` is where the last part's
/// byte range ended, and in what: a `BYTERANGE` with no offset continues
/// from there, and must name the same resource.
fn parse_part(value: &str, previous: &mut Option<(String, u64)>) -> Result<PartialSegment> {
    let attrs = attributes(value);
    let get = |key: &str| attr(&attrs, key);
    // A part without its URI or duration cannot be skipped either: the
    // parts are counted, and a blocking reload asks for one by its index.
    let (Some(uri), Some(duration)) = (get("URI"), get("DURATION")) else {
        return Err(Error::Element(format!(
            "M3U8: EXT-X-PART:{value} lacks a URI or a DURATION"
        )));
    };
    let byte_range = match get("BYTERANGE") {
        None => None,
        Some(range) => {
            let (length, offset) = match range.split_once('@') {
                Some((length, offset)) => (length.parse().ok(), offset.parse().ok()),
                None => (
                    range.parse().ok(),
                    previous
                        .as_ref()
                        .filter(|(last, _)| last == uri)
                        .map(|&(_, end)| end),
                ),
            };
            let end = match (length, offset) {
                (Some(length), Some(offset)) if length > 0 => offset.checked_add(length),
                _ => None,
            };
            let (Some(length), Some(offset), Some(end)) = (length, offset, end) else {
                return Err(Error::Element(format!(
                    "M3U8: EXT-X-PART BYTERANGE=\"{range}\" is not a byte range"
                )));
            };
            *previous = Some((uri.to_string(), end));
            Some(PartRange {
                offset,
                length: Some(length),
            })
        }
    };
    if byte_range.is_none() {
        *previous = None;
    }
    Ok(PartialSegment {
        uri: uri.to_string(),
        duration: seconds(duration),
        independent: get("INDEPENDENT") == Some("YES"),
        byte_range,
        gap: get("GAP") == Some("YES"),
        hinted: false,
    })
}

/// Split an attribute list — `KEY=VALUE,KEY="quoted, with commas"` — into
/// pairs, unquoting the values. Malformed pieces are skipped.
fn attributes(list: &str) -> Vec<(&str, &str)> {
    let mut out = Vec::new();
    let mut rest = list.trim();
    while !rest.is_empty() {
        let Some((key, after)) = rest.split_once('=') else {
            break;
        };
        let key = key.trim();
        let (value, tail) = if let Some(quoted) = after.strip_prefix('"') {
            match quoted.split_once('"') {
                Some((value, tail)) => (value, tail),
                None => (quoted, ""), // unterminated: take what there is
            }
        } else {
            match after.split_once(',') {
                Some((value, tail)) => {
                    out.push((key, value.trim()));
                    rest = tail.trim_start();
                    continue;
                }
                None => (after.trim(), ""),
            }
        };
        out.push((key, value));
        rest = tail.trim_start().trim_start_matches(',').trim_start();
    }
    out
}

fn attr<'a>(attrs: &[(&'a str, &'a str)], key: &str) -> Option<&'a str> {
    attrs.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

/// An ISO 8601 / RFC 3339 date-time → nanoseconds since the Unix epoch.
///
/// A duration in seconds, as a playlist states it — or zero, when what it
/// states is not a length of time.
///
/// `"inf"` and `"NaN"` both parse as an `f64`, and so does `-3`. These
/// numbers end up in arithmetic and in `Duration`s (whose constructor
/// panics on all three), and they are a remote server's to choose: a
/// playlist must not be able to stop the client by claiming a segment
/// lasts for ever. Zero is what a missing `EXTINF` already means.
fn seconds(text: &str) -> f64 {
    match text.trim().parse::<f64>() {
        Ok(value) if value.is_finite() && value >= 0.0 => value,
        _ => 0.0,
    }
}

/// `2026-11-30T12:34:56.789Z`, with `Z`, `+01:00` or `+0100`. A time before
/// 1970 or one that does not parse is `None` — a client that cannot place a
/// segment in wall-clock time simply reports no latency.
pub fn parse_date_time(text: &str) -> Option<u64> {
    let (date, time) = text.split_once(['T', 't', ' '])?;
    let mut date = date.split('-');
    let year: i64 = date.next()?.parse().ok()?;
    let month: i64 = date.next()?.parse().ok()?;
    let day: i64 = date.next()?.parse().ok()?;
    // Four digits, as ISO 8601 writes a year: the day count below is `i64`
    // arithmetic on it, and an absurd year overflowed it (#559).
    if !(0..=9999).contains(&year) || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }

    // Split the zone off the time of day.
    let (clock, offset_seconds) = if let Some(clock) = time.strip_suffix(['Z', 'z']) {
        (clock, 0i64)
    } else if let Some(at) = time.rfind(['+', '-']) {
        let (clock, zone) = time.split_at(at);
        let sign = if zone.starts_with('-') { -1 } else { 1 };
        let digits: String = zone[1..].chars().filter(char::is_ascii_digit).collect();
        if digits.len() < 2 {
            return None;
        }
        let hours: i64 = digits[..2].parse().ok()?;
        let minutes: i64 = digits.get(2..4).and_then(|m| m.parse().ok()).unwrap_or(0);
        (clock, sign * (hours * 3600 + minutes * 60))
    } else {
        (time, 0)
    };

    let mut parts = clock.split(':');
    let hour: i64 = parts.next()?.parse().ok()?;
    let minute: i64 = parts.next()?.parse().ok()?;
    let seconds: f64 = parts.next().unwrap_or("0").parse().ok()?;
    if hour > 23 || minute > 59 || !(0.0..61.0).contains(&seconds) {
        return None;
    }

    // Days from the civil date (Howard Hinnant's algorithm).
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;

    let whole = days * 86_400 + hour * 3600 + minute * 60 - offset_seconds;
    let nanos = whole as f64 * 1e9 + seconds * 1e9;
    (nanos >= 0.0).then_some(nanos as u64)
}

/// The reverse of [`parse_date_time`]: nanoseconds since the Unix epoch as
/// `2026-11-30T12:34:56.789Z` — UTC, to the millisecond, which is what
/// `EXT-X-PROGRAM-DATE-TIME` is written with.
pub fn format_date_time(unix_ns: u64) -> String {
    let millis = unix_ns / 1_000_000;
    let (days, of_day) = ((millis / 86_400_000) as i64, millis % 86_400_000);

    // The civil date from days since the epoch (Howard Hinnant's algorithm,
    // the other way round).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);

    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z",
        of_day / 3_600_000,
        of_day / 60_000 % 60,
        of_day / 1_000 % 60,
        of_day % 1_000
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What `HlsSink` writes, `parse_date_time` reads back — across a leap
    /// day, a year's end and the epoch itself.
    #[test]
    fn a_date_time_is_written_the_way_it_is_read() {
        assert_eq!(format_date_time(0), "1970-01-01T00:00:00.000Z");
        for text in [
            "2024-02-29T23:59:59.999Z",
            "2026-12-01T12:34:56.789Z",
            "1999-12-31T00:00:00.001Z",
            "2000-03-01T06:07:08.090Z",
            "2100-01-01T00:00:00.000Z",
        ] {
            let ns = parse_date_time(text).unwrap();
            // The reader goes through a float; to the millisecond is what
            // the tag carries.
            let ns = (ns + 500_000) / 1_000_000 * 1_000_000;
            assert_eq!(format_date_time(ns), text);
        }
    }

    fn media(text: &str) -> MediaPlaylist {
        match parse(text).unwrap() {
            Playlist::Media(m) => m,
            other => panic!("expected a media playlist, got {other:?}"),
        }
    }

    fn master(text: &str) -> MasterPlaylist {
        match parse(text).unwrap() {
            Playlist::Master(m) => m,
            other => panic!("expected a master playlist, got {other:?}"),
        }
    }

    /// RFC 8216 §8.1, the simplest playlist there is.
    #[test]
    fn the_rfc_simple_media_playlist() {
        let p = media(
            "#EXTM3U\n\
             #EXT-X-TARGETDURATION:10\n\
             #EXT-X-VERSION:3\n\
             #EXTINF:9.009,\n\
             http://media.example.com/first.ts\n\
             #EXTINF:9.009,\n\
             http://media.example.com/second.ts\n\
             #EXTINF:3.003,\n\
             http://media.example.com/third.ts\n\
             #EXT-X-ENDLIST\n",
        );
        assert_eq!(p.version, 3);
        assert_eq!(p.target_duration, 10.0);
        assert!(p.end_list);
        assert_eq!(p.segments.len(), 3);
        assert_eq!(p.segments[2].uri, "http://media.example.com/third.ts");
        assert_eq!(p.segments[2].duration, 3.003);
        assert_eq!(p.segments[2].sequence, 2);
        assert!((p.duration() - 21.021).abs() < 1e-9);
        assert_eq!(p.unsupported(), None);
    }

    /// RFC 8216 §8.2: a live window. The first segment listed is 2680, and
    /// nothing says the stream has ended.
    #[test]
    fn the_rfc_live_playlist_counts_from_its_media_sequence() {
        let p = media(
            "#EXTM3U\n\
             #EXT-X-VERSION:3\n\
             #EXT-X-TARGETDURATION:8\n\
             #EXT-X-MEDIA-SEQUENCE:2680\n\
             \n\
             #EXTINF:7.975,\n\
             https://priv.example.com/fileSequence2680.ts\n\
             #EXTINF:7.941,\n\
             https://priv.example.com/fileSequence2681.ts\n\
             #EXTINF:7.975,\n\
             https://priv.example.com/fileSequence2682.ts\n",
        );
        assert!(!p.end_list);
        assert_eq!(p.media_sequence, 2680);
        assert_eq!(p.end_sequence(), 2683);
        assert_eq!(p.segments[1].sequence, 2681);
        assert_eq!(p.segment(2682).unwrap().uri, p.segments[2].uri);
        assert!(p.segment(2679).is_none(), "slid out of the window");
        assert!(p.segment(2683).is_none(), "not published yet");
    }

    /// RFC 8216 §8.4, with the attributes real services add.
    #[test]
    fn a_master_playlist_lists_its_variants() {
        let m = master(
            "#EXTM3U\n\
             #EXT-X-STREAM-INF:BANDWIDTH=1280000,AVERAGE-BANDWIDTH=1000000\n\
             http://example.com/low.m3u8\n\
             #EXT-X-STREAM-INF:BANDWIDTH=2560000,RESOLUTION=1280x720,FRAME-RATE=29.97,CODECS=\"avc1.4d401f,mp4a.40.2\"\n\
             mid/index.m3u8\n\
             #EXT-X-STREAM-INF:BANDWIDTH=65000,CODECS=\"mp4a.40.5\"\n\
             http://example.com/audio-only.m3u8\n",
        );
        assert_eq!(m.variants.len(), 3);
        assert_eq!(m.variants[0].bandwidth, 1_280_000);
        assert_eq!(m.variants[0].average_bandwidth, Some(1_000_000));
        assert!(m.variants[0].codecs.is_empty());
        let mid = &m.variants[1];
        assert_eq!(mid.uri, "mid/index.m3u8", "URIs are returned as written");
        assert_eq!(mid.resolution, Some((1280, 720)));
        assert_eq!(mid.frame_rate, Some(29.97));
        assert_eq!(mid.codecs, ["avc1.4d401f", "mp4a.40.2"]);
        assert!(mid.uses_only(&["avc1", "mp4a"]));
        assert!(!mid.uses_only(&["hvc1", "mp4a"]));
        assert!(
            m.variants[0].uses_only(&["avc1"]),
            "no CODECS: taken at its word"
        );
    }

    /// What Twitch's usher serves: a variant's human name lives on an
    /// `EXT-X-MEDIA` entry its `VIDEO` group points at, the quoted values
    /// contain commas, and there are vendor tags at the top.
    #[test]
    fn a_twitch_shaped_master_playlist() {
        let m = master(
            "#EXTM3U\n\
             #EXT-X-TWITCH-INFO:NODE=\"video-edge-abc.fra05\",MANIFEST-NODE-TYPE=\"weaver_cluster\",SERVER-TIME=\"1764500000.12\",STREAM-TIME=\"4321.5\"\n\
             #EXT-X-SESSION-DATA:DATA-ID=\"NAME\",VALUE=\"some channel, live\"\n\
             #EXT-X-MEDIA:TYPE=VIDEO,GROUP-ID=\"chunked\",NAME=\"1080p60 (source)\",AUTOSELECT=YES,DEFAULT=YES\n\
             #EXT-X-STREAM-INF:BANDWIDTH=8534030,RESOLUTION=1920x1080,CODECS=\"avc1.64002A,mp4a.40.2\",VIDEO=\"chunked\",FRAME-RATE=60.000\n\
             https://video-weaver.fra05.hls.ttvnw.net/v1/playlist/chunked.m3u8\n\
             #EXT-X-MEDIA:TYPE=VIDEO,GROUP-ID=\"720p60\",NAME=\"720p60\",AUTOSELECT=YES,DEFAULT=YES\n\
             #EXT-X-STREAM-INF:BANDWIDTH=3422999,RESOLUTION=1280x720,CODECS=\"avc1.4D401F,mp4a.40.2\",VIDEO=\"720p60\",FRAME-RATE=60.000\n\
             https://video-weaver.fra05.hls.ttvnw.net/v1/playlist/720p60.m3u8\n\
             #EXT-X-MEDIA:TYPE=VIDEO,GROUP-ID=\"audio_only\",NAME=\"audio_only\",AUTOSELECT=NO,DEFAULT=NO\n\
             #EXT-X-STREAM-INF:BANDWIDTH=160000,CODECS=\"mp4a.40.2\",VIDEO=\"audio_only\"\n\
             https://video-weaver.fra05.hls.ttvnw.net/v1/playlist/audio_only.m3u8\n",
        );
        assert_eq!(m.variants.len(), 3);
        assert_eq!(m.variants[0].name(&m), Some("1080p60 (source)"));
        assert_eq!(m.variants[1].name(&m), Some("720p60"));
        assert_eq!(m.variants[1].resolution, Some((1280, 720)));
        assert_eq!(m.variants[2].resolution, None);
        assert_eq!(
            m.session_data,
            [("NAME".to_string(), "some channel, live".to_string())],
            "a comma inside quotes is not a separator"
        );
        assert_eq!(m.vendor.len(), 1);
        assert_eq!(m.vendor[0].0, "EXT-X-TWITCH-INFO");
        assert!(m.renditions[0].default && !m.renditions[2].default);
    }

    /// A live Twitch media playlist: date-times, an ad break behind a
    /// discontinuity, a date range marking it, and prefetch tags at the end.
    #[test]
    fn a_twitch_shaped_media_playlist() {
        let p = media(
            "#EXTM3U\n\
             #EXT-X-VERSION:3\n\
             #EXT-X-TARGETDURATION:6\n\
             #EXT-X-MEDIA-SEQUENCE:21370\n\
             #EXT-X-TWITCH-LIVE-SEQUENCE:21370\n\
             #EXT-X-TWITCH-ELAPSED-SECS:42740.000\n\
             #EXT-X-TWITCH-TOTAL-SECS:42756.000\n\
             #EXT-X-DATERANGE:ID=\"source-1764500000\",CLASS=\"timestamp\",START-DATE=\"2026-11-30T10:53:20.000Z\",END-ON-NEXT=YES,X-SERVER-TIME=\"1764500012.00\"\n\
             #EXT-X-PROGRAM-DATE-TIME:2026-11-30T10:53:20.000Z\n\
             #EXTINF:2.000,live\n\
             https://edge.example/v1/segment/a.ts\n\
             #EXTINF:2.000,live\n\
             https://edge.example/v1/segment/b.ts\n\
             #EXT-X-DISCONTINUITY\n\
             #EXT-X-DATERANGE:ID=\"stitched-ad-1764500004-1\",CLASS=\"twitch-stitched-ad\",START-DATE=\"2026-11-30T10:53:24.000Z\",DURATION=30.000,X-TV-TWITCH-AD-ROLL-TYPE=\"MIDROLL\"\n\
             #EXT-X-PROGRAM-DATE-TIME:2026-11-30T10:53:24.000Z\n\
             #EXTINF:2.002,Amazon|9876543210\n\
             https://edge.example/v1/segment/ad-1.ts\n\
             #EXT-X-TWITCH-PREFETCH:https://edge.example/v1/segment/c.ts\n\
             #EXT-X-TWITCH-PREFETCH:https://edge.example/v1/segment/d.ts\n",
        );
        assert_eq!(p.media_sequence, 21370);
        assert_eq!(p.segments.len(), 3);
        assert!(!p.end_list);

        let epoch = parse_date_time("2026-11-30T10:53:20.000Z").unwrap();
        assert_eq!(p.segments[0].program_date_time, Some(epoch));
        assert_eq!(
            p.segments[1].program_date_time,
            Some(epoch + 2_000_000_000),
            "carried forward by the segment before it"
        );
        assert_eq!(p.segments[2].program_date_time, Some(epoch + 4_000_000_000));

        assert!(!p.segments[1].discontinuity);
        assert!(
            p.segments[2].discontinuity,
            "the ad is behind a discontinuity"
        );
        assert_eq!(p.segments[2].title.as_deref(), Some("Amazon|9876543210"));
        assert_eq!(p.segments[0].title.as_deref(), Some("live"));

        // Vendor tags stay with what they precede; the standard tags they
        // sit between are not swallowed.
        assert_eq!(p.segments[0].vendor.len(), 3);
        assert_eq!(p.segments[0].vendor[0].0, "EXT-X-TWITCH-LIVE-SEQUENCE");
        assert_eq!(
            p.vendor,
            [
                (
                    "EXT-X-TWITCH-PREFETCH".to_string(),
                    "https://edge.example/v1/segment/c.ts".to_string()
                ),
                (
                    "EXT-X-TWITCH-PREFETCH".to_string(),
                    "https://edge.example/v1/segment/d.ts".to_string()
                ),
            ]
        );

        assert_eq!(p.date_ranges.len(), 2);
        let ad = &p.date_ranges[1];
        assert!(ad.contains(&("CLASS".to_string(), "twitch-stitched-ad".to_string())));
        assert!(ad.contains(&("DURATION".to_string(), "30.000".to_string())));
    }

    /// Things an MPEG-TS client cannot play are parsed, and named.
    #[test]
    fn encryption_and_fragmented_mp4_are_reported_not_hidden() {
        let encrypted = media(
            "#EXTM3U\n#EXT-X-TARGETDURATION:6\n\
             #EXT-X-KEY:METHOD=AES-128,URI=\"https://keys.example/k1\",IV=0x0123\n\
             #EXTINF:6.0,\nseg1.ts\n#EXTINF:6.0,\nseg2.ts\n",
        );
        assert_eq!(encrypted.segments[1].key_method.as_deref(), Some("AES-128"));
        assert_eq!(
            encrypted.unsupported(),
            Some(Unsupported::Encrypted("AES-128".into()))
        );
        assert!(
            encrypted
                .unsupported()
                .unwrap()
                .to_string()
                .contains("AES-128")
        );

        // METHOD=NONE says the segments are in the clear.
        let clear = media(
            "#EXTM3U\n#EXT-X-TARGETDURATION:6\n#EXT-X-KEY:METHOD=NONE\n#EXTINF:6.0,\nseg1.ts\n",
        );
        assert_eq!(clear.unsupported(), None);

        let fmp4 = media(
            "#EXTM3U\n#EXT-X-VERSION:7\n#EXT-X-TARGETDURATION:6\n\
             #EXT-X-MAP:URI=\"init.mp4\"\n#EXTINF:6.0,\nseg1.m4s\n",
        );
        assert_eq!(fmp4.segments[0].map_uri.as_deref(), Some("init.mp4"));
        // Not an obstacle: another container, and another demuxer.
        assert_eq!(fmp4.unsupported(), None);
        assert_eq!(fmp4.container(), Container::FragmentedMp4);
        assert_eq!(clear.container(), Container::MpegTs);
    }

    /// An init segment can be a range of a larger file, and can change part
    /// way down a playlist.
    #[test]
    fn the_map_in_force_is_carried_by_each_segment() {
        let playlist = media(
            "#EXTM3U\n#EXT-X-VERSION:7\n#EXT-X-TARGETDURATION:6\n\
             #EXT-X-MAP:URI=\"main.mp4\",BYTERANGE=\"718@0\"\n\
             #EXTINF:6.0,\n#EXT-X-BYTERANGE:1000@718\nmain.mp4\n\
             #EXT-X-MAP:URI=\"other.mp4\",BYTERANGE=\"600\"\n\
             #EXTINF:6.0,\nother-1.m4s\n\
             #EXT-X-MAP:URI=\"third.mp4\"\n\
             #EXTINF:6.0,\nthird-1.m4s\n",
        );
        let maps: Vec<_> = playlist
            .segments
            .iter()
            .map(|s| (s.map_uri.as_deref(), s.map_byte_range))
            .collect();
        assert_eq!(
            maps,
            [
                (Some("main.mp4"), Some((718, 0))),
                (Some("other.mp4"), Some((600, 0))),
                (Some("third.mp4"), None),
            ]
        );
        for bad in ["0@0", "x", "10@", "18446744073709551615@2"] {
            let text = format!(
                "#EXTM3U\n#EXT-X-TARGETDURATION:6\n#EXT-X-MAP:URI=\"i.mp4\",BYTERANGE=\"{bad}\"\n\
                 #EXTINF:6.0,\ns.m4s\n"
            );
            assert!(parse(&text).is_err(), "{bad}");
        }
    }

    /// A playlist is a remote server's text, and its numbers are whatever
    /// the server likes. `inf` and `NaN` parse as floats, and a float that
    /// reaches a `Duration` or an integer sum unexamined is a panic or an
    /// overflow on somebody else's say-so.
    #[test]
    fn numbers_that_are_not_lengths_or_ranges_are_not_believed() {
        let p = media(
            "#EXTM3U\n#EXT-X-TARGETDURATION:inf\n\
             #EXT-X-PROGRAM-DATE-TIME:2026-01-01T00:00:00Z\n\
             #EXTINF:inf,\na.ts\n#EXTINF:NaN,\nb.ts\n#EXTINF:-4,\nc.ts\n\
             #EXTINF:1e300,\nd.ts\n#EXTINF:2.5,\ne.ts\n",
        );
        assert_eq!(p.target_duration, 0.0);
        let durations: Vec<f64> = p.segments.iter().map(|s| s.duration).collect();
        assert_eq!(durations, [0.0, 0.0, 0.0, 1e300, 2.5]);
        assert!(p.duration().is_finite());
        // The clock ran off the end of time at `d.ts`, and stayed there
        // rather than wrapping round to 1970.
        assert_eq!(p.segments[4].program_date_time, Some(u64::MAX));

        // A range of nothing, and one past the end of the number line.
        for range in ["0@0", "0", "5@18446744073709551615", "x@3", "7@"] {
            let text = format!(
                "#EXTM3U\n#EXT-X-TARGETDURATION:4\n#EXTINF:4,\n#EXT-X-BYTERANGE:{range}\na.ts\n"
            );
            let error = parse(&text).unwrap_err().to_string();
            assert!(error.contains("EXT-X-BYTERANGE"), "{range}: {error}");
        }
    }

    #[test]
    fn byte_ranges_continue_where_the_last_one_ended() {
        let p = media(
            "#EXTM3U\n#EXT-X-VERSION:4\n#EXT-X-TARGETDURATION:10\n\
             #EXTINF:10,\n#EXT-X-BYTERANGE:1000@0\nall.ts\n\
             #EXTINF:10,\n#EXT-X-BYTERANGE:1500\nall.ts\n\
             #EXTINF:10,\n#EXT-X-BYTERANGE:500@9000\nall.ts\n",
        );
        assert_eq!(p.segments[0].byte_range, Some((1000, 0)));
        assert_eq!(p.segments[1].byte_range, Some((1500, 1000)));
        assert_eq!(p.segments[2].byte_range, Some((500, 9000)));
    }

    #[test]
    fn what_is_not_a_playlist_is_refused_and_noise_is_tolerated() {
        assert!(parse("").is_err());
        assert!(parse("<html>404</html>").is_err());
        assert!(parse("#EXTINF:5,\nseg.ts\n").is_err(), "no #EXTM3U");

        // CRLF, a BOM, blank lines, comments, tags from the future.
        let p = media(
            "\u{feff}#EXTM3U\r\n\r\n# a comment\r\n#EXT-X-TARGETDURATION:4\r\n\
             #EXT-X-SOMETHING-FROM-2031:WHATEVER=1\r\n#EXTINF:4.0,\r\nseg.ts\r\n#EXT-X-ENDLIST\r\n",
        );
        assert_eq!(p.segments.len(), 1);
        assert_eq!(p.segments[0].uri, "seg.ts");
        assert!(p.end_list);
        // An unknown `EXT-X-` tag is a vendor tag: kept, never an error.
        assert_eq!(p.segments[0].vendor.len(), 1);

        // A playlist with no segments yet is a playlist.
        let empty = media("#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXT-X-MEDIA-SEQUENCE:7\n");
        assert!(empty.segments.is_empty());
        assert_eq!(empty.end_sequence(), 7);
    }

    #[test]
    fn date_times_in_every_shape_a_server_writes() {
        // 2026-11-30T00:00:00Z is 20 787 days after the epoch.
        let midnight = 20_787u64 * 86_400 * 1_000_000_000;
        assert_eq!(parse_date_time("2026-11-30T00:00:00Z"), Some(midnight));
        assert_eq!(
            parse_date_time("2026-11-30T00:00:01.5Z"),
            Some(midnight + 1_500_000_000)
        );
        // The same instant, said from two other time zones.
        assert_eq!(parse_date_time("2026-11-30T01:00:00+01:00"), Some(midnight));
        assert_eq!(parse_date_time("2026-11-29T19:00:00-0500"), Some(midnight));
        assert_eq!(parse_date_time("1970-01-01T00:00:00Z"), Some(0));
        // A leap day, and the day after it.
        let leap = parse_date_time("2024-02-29T12:00:00Z").unwrap();
        let next = parse_date_time("2024-03-01T12:00:00Z").unwrap();
        assert_eq!(next - leap, 86_400 * 1_000_000_000);

        assert_eq!(parse_date_time("yesterday"), None);
        assert_eq!(parse_date_time("2026-13-01T00:00:00Z"), None);
        assert_eq!(parse_date_time("1969-12-31T23:59:59Z"), None);
    }

    #[test]
    fn attribute_lists_survive_quotes_commas_and_sloppiness() {
        let attrs = attributes("A=1,B=\"x,y\",C=YES , D=\"unterminated");
        assert_eq!(
            attrs,
            [
                ("A", "1"),
                ("B", "x,y"),
                ("C", "YES"),
                ("D", "unterminated")
            ]
        );
        assert!(attributes("").is_empty());
        assert_eq!(attributes("LONE"), []);
    }

    /// The shape of a Twitch low-latency playlist: the segments, then the
    /// two the origin is about to make.
    #[test]
    fn announced_segments_can_be_listed_as_segments() {
        let text = "#EXTM3U\n\
                    #EXT-X-VERSION:3\n\
                    #EXT-X-TARGETDURATION:6\n\
                    #EXT-X-MEDIA-SEQUENCE:10744\n\
                    #EXT-X-TWITCH-LIVE-SEQUENCE:10744\n\
                    #EXT-X-PROGRAM-DATE-TIME:2026-11-30T11:17:50.053Z\n\
                    #EXTINF:2.000,live\n\
                    https://video.example/v1/segment/a.ts\n\
                    #EXT-X-PROGRAM-DATE-TIME:2026-11-30T11:17:52.053Z\n\
                    #EXTINF:2.000,live\n\
                    https://video.example/v1/segment/b.ts\n\
                    #EXT-X-TWITCH-PREFETCH:https://video.example/v1/segment/c.ts\n\
                    #EXT-X-TWITCH-PREFETCH:https://video.example/v1/segment/d.ts\n";
        let mut playlist = media(text);
        assert_eq!(
            playlist.prefetch_hints().collect::<Vec<_>>(),
            [
                "https://video.example/v1/segment/c.ts",
                "https://video.example/v1/segment/d.ts"
            ]
        );
        // Untouched until asked: a client that does not want them sees two
        // segments and two vendor tags.
        assert_eq!(playlist.end_sequence(), 10_746);

        assert_eq!(playlist.listed_end_sequence(), 10_746);
        assert_eq!(playlist.promote_hints(), 2);
        assert_eq!(playlist.end_sequence(), 10_748);
        assert_eq!(
            playlist.listed_end_sequence(),
            10_746,
            "hints are not listings"
        );
        let [.., b, c, d] = playlist.segments.as_slice() else {
            panic!("four segments");
        };
        assert!(!b.prefetch);
        for (hint, name, sequence) in [(c, "c.ts", 10_746), (d, "d.ts", 10_747)] {
            assert!(hint.prefetch);
            assert!(hint.uri.ends_with(name));
            assert_eq!(hint.sequence, sequence);
            assert_eq!(
                hint.duration, 2.0,
                "the last segment's, for want of its own"
            );
            assert!(!hint.discontinuity);
        }
        // Dated from the segment before, two seconds apiece.
        let second = 1_000_000_000;
        assert_eq!(
            c.program_date_time,
            b.program_date_time.map(|at| at + 2 * second)
        );
        assert_eq!(
            d.program_date_time,
            b.program_date_time.map(|at| at + 4 * second)
        );
        // Consumed: asking again adds nothing.
        assert_eq!(playlist.promote_hints(), 0);
        assert_eq!(playlist.segments.len(), 4);
        assert_eq!(playlist.prefetch_hints().count(), 0);

        // A finished playlist has nothing coming, whatever it says.
        let mut ended = media(&format!("{text}#EXT-X-ENDLIST\n"));
        assert_eq!(ended.promote_hints(), 0);
        assert_eq!(ended.segments.len(), 2);
    }

    #[test]
    fn segments_know_where_they_start_and_which_timeline_they_are_on() {
        let p = media(
            "#EXTM3U\n#EXT-X-TARGETDURATION:6\n#EXT-X-MEDIA-SEQUENCE:40\n\
             #EXT-X-DISCONTINUITY-SEQUENCE:7\n\
             #EXTINF:4.0,\na.ts\n#EXTINF:5.5,\nb.ts\n\
             #EXT-X-DISCONTINUITY\n#EXTINF:6.0,\nad.ts\n\
             #EXT-X-DISCONTINUITY\n#EXTINF:2.0,\nc.ts\n",
        );
        assert_eq!(p.start_of(40), Some(0.0));
        assert_eq!(p.start_of(42), Some(9.5));
        assert_eq!(p.start_of(43), Some(15.5));
        assert_eq!(p.start_of(44), None);
        assert_eq!(p.start_of(39), None);
        let numbers: Vec<_> = (40..44).map(|n| p.discontinuity_sequence_of(n)).collect();
        assert_eq!(numbers, [Some(7), Some(7), Some(8), Some(9)]);
        assert_eq!(p.discontinuity_sequence_of(44), None);

        // A discontinuity ahead of the first segment counts: RFC 8216 counts
        // the tags "preceding the URI line of the segment".
        let first =
            media("#EXTM3U\n#EXT-X-TARGETDURATION:6\n#EXT-X-DISCONTINUITY\n#EXTINF:4,\na.ts\n");
        assert_eq!(first.discontinuity_sequence_of(0), Some(1));
    }

    /// The LL-HLS example of draft-pantos-hls-rfc8216bis (§9.10), cut to
    /// its last two segments and the one being written.
    const LOW_LATENCY: &str = "#EXTM3U
#EXT-X-TARGETDURATION:4
#EXT-X-VERSION:6
#EXT-X-SERVER-CONTROL:CAN-BLOCK-RELOAD=YES,PART-HOLD-BACK=1.0,CAN-SKIP-UNTIL=12.0
#EXT-X-PART-INF:PART-TARGET=0.33334
#EXT-X-MEDIA-SEQUENCE:266
#EXT-X-PROGRAM-DATE-TIME:2019-02-14T02:13:36.106Z
#EXTINF:4.00008,
fileSequence266.mp4
#EXT-X-PART:DURATION=0.33334,URI=\"filePart267.0.mp4\",INDEPENDENT=YES
#EXT-X-PART:DURATION=0.33334,URI=\"filePart267.1.mp4\"
#EXT-X-PART:DURATION=0.33334,URI=\"filePart267.2.mp4\"
#EXTINF:1.00002,
fileSequence267.mp4
#EXT-X-PART:DURATION=0.33334,URI=\"filePart268.0.mp4\",INDEPENDENT=YES
#EXT-X-PART:DURATION=0.33334,URI=\"filePart268.1.mp4\"
#EXT-X-PRELOAD-HINT:TYPE=PART,URI=\"filePart268.2.mp4\"
";

    #[test]
    fn parts_belong_to_the_segment_they_precede() {
        let playlist = media(LOW_LATENCY);
        assert_eq!(playlist.part_target, Some(0.33334));
        assert_eq!(
            playlist.server_control,
            ServerControl {
                can_block_reload: true,
                part_hold_back: Some(1.0),
                hold_back: None,
                can_skip_until: Some(12.0),
            }
        );
        assert!(playlist.has_parts());
        assert!(playlist.segments[0].parts.is_empty());
        let parts: Vec<&str> = playlist.segments[1]
            .parts
            .iter()
            .map(|p| p.uri.as_str())
            .collect();
        assert_eq!(
            parts,
            [
                "filePart267.0.mp4",
                "filePart267.1.mp4",
                "filePart267.2.mp4"
            ]
        );
        assert!(playlist.segments[1].parts[0].independent);
        assert!(!playlist.segments[1].parts[1].independent);

        // The parts after the last segment are the one being written.
        let writing = playlist
            .in_progress
            .as_deref()
            .expect("a segment being written");
        assert_eq!(writing.sequence, 268);
        assert_eq!(writing.uri, "");
        assert_eq!(writing.parts.len(), 2);
        assert!((writing.duration - 0.66668).abs() < 1e-9);
        // Its date follows the last segment's.
        let last = playlist.segments[1].program_date_time.unwrap();
        assert_eq!(
            writing.program_date_time,
            Some(last + (1.00002f64 * 1e9) as u64)
        );
        assert_eq!(playlist.segment_or_in_progress(268), Some(writing));
        assert_eq!(playlist.segment(268), None);
        assert_eq!(playlist.discontinuity_sequence_of(268), Some(0));
        // Past the segment being written, nothing is known.
        assert_eq!(playlist.discontinuity_sequence_of(269), None);

        assert_eq!(
            playlist.preload_hints,
            [PreloadHint {
                kind: "PART".into(),
                uri: "filePart268.2.mp4".into(),
                byte_range: None,
            }]
        );
        // A blocking reload asks for the part after the last one listed.
        assert_eq!(playlist.next_part(), (268, 2));
    }

    #[test]
    fn the_preload_hint_is_the_next_part_of_the_segment_being_written() {
        let mut playlist = media(LOW_LATENCY);
        assert!(playlist.promote_preload_hint());
        assert!(!playlist.promote_preload_hint(), "consumed");
        let writing = playlist.in_progress.as_ref().unwrap();
        let hinted = &writing.parts[2];
        assert_eq!(hinted.uri, "filePart268.2.mp4");
        assert!(hinted.hinted);
        assert_eq!(hinted.duration, 0.33334);
        // Still asked for by the blocking reload: it is not listed yet.
        assert_eq!(playlist.next_part(), (268, 2));
    }

    #[test]
    fn a_hint_after_a_whole_segment_opens_the_next_one() {
        let text = LOW_LATENCY
            .lines()
            .filter(|l| !l.starts_with("#EXT-X-PART:DURATION=0.33334,URI=\"filePart268"))
            .collect::<Vec<_>>()
            .join("\n");
        let mut playlist = media(&text);
        assert_eq!(playlist.in_progress, None);
        assert_eq!(playlist.next_part(), (268, 0));
        assert!(playlist.promote_preload_hint());
        let writing = playlist.in_progress.as_ref().unwrap();
        assert_eq!(writing.sequence, 268);
        assert_eq!(writing.parts.len(), 1);
        let after_last = playlist.segments[1]
            .program_date_time
            .map(|d| d + (1.00002f64 * 1e9) as u64);
        assert_eq!(writing.program_date_time, after_last);
    }

    #[test]
    fn a_client_playing_parts_joins_its_hold_back_from_the_end() {
        let playlist = media(LOW_LATENCY);
        // PART-HOLD-BACK=1.0 is three parts back from 268.1: 267.2, 268.0
        // and 268.1 make 1.00002 s. 267.2 is not independent; 267.0 is.
        assert_eq!(playlist.part_edge(), Some((267, 0)));

        // With the hold-back met exactly at an independent part, it is that.
        let short = LOW_LATENCY.replace("PART-HOLD-BACK=1.0", "PART-HOLD-BACK=0.6");
        assert_eq!(media(&short).part_edge(), Some((268, 0)));

        // No hold-back stated: three part targets.
        let unstated = LOW_LATENCY.replace("PART-HOLD-BACK=1.0,", "");
        assert_eq!(media(&unstated).part_edge(), Some((267, 0)));

        // A hold-back of nothing: the newest part a client can start at,
        // 268.0 (268.1 is not independent).
        let none = LOW_LATENCY.replace("PART-HOLD-BACK=1.0", "PART-HOLD-BACK=0");
        assert_eq!(media(&none).part_edge(), Some((268, 0)));

        // A hinted part is not a place to join at.
        let mut hinted = media(&short);
        hinted.promote_preload_hint();
        assert_eq!(hinted.part_edge(), Some((268, 0)));

        assert_eq!(media("#EXTM3U\n#EXTINF:4,\na.ts\n").part_edge(), None);
    }

    #[test]
    fn a_part_byte_range_continues_the_previous_one() {
        let playlist = media(
            "#EXTM3U
#EXT-X-TARGETDURATION:2
#EXT-X-PART-INF:PART-TARGET=0.5
#EXT-X-PART:DURATION=0.5,URI=\"seg.mp4\",BYTERANGE=\"1000@0\"
#EXT-X-PART:DURATION=0.5,URI=\"seg.mp4\",BYTERANGE=\"800\"
#EXT-X-PRELOAD-HINT:TYPE=PART,URI=\"seg.mp4\",BYTERANGE-START=1800
",
        );
        let parts = &playlist.in_progress.as_ref().unwrap().parts;
        assert_eq!(
            parts[0].byte_range,
            Some(PartRange {
                offset: 0,
                length: Some(1000)
            })
        );
        assert_eq!(
            parts[1].byte_range,
            Some(PartRange {
                offset: 1000,
                length: Some(800)
            })
        );
        assert_eq!(
            playlist.preload_hints[0].byte_range,
            Some(PartRange {
                offset: 1800,
                length: None
            })
        );

        // An offset to continue from must be in the same resource. One
        // that is not is a gap: where its bytes are is not known.
        let other = media(
            "#EXTM3U
#EXT-X-PART:DURATION=0.5,URI=\"a.mp4\",BYTERANGE=\"1000@0\"
#EXT-X-PART:DURATION=0.5,URI=\"b.mp4\",BYTERANGE=\"800\"
",
        );
        let parts = &other.in_progress.as_ref().unwrap().parts;
        assert!(!parts[0].gap);
        assert!(parts[1].gap);
        assert_eq!(parts[1].byte_range, None);
    }

    /// #347 review: a prefetch hint beside a segment in progress is not
    /// promoted, so the segment in progress keeps its sequence number to
    /// itself.
    #[test]
    fn no_hint_is_promoted_beside_a_segment_in_progress() {
        let mut playlist = media(
            "#EXTM3U
#EXT-X-TARGETDURATION:2
#EXT-X-PART-INF:PART-TARGET=0.5
#EXT-X-MEDIA-SEQUENCE:7
#EXTINF:2,
s7.ts
#EXT-X-PART:DURATION=0.5,URI=\"s8.0.ts\"
#EXT-X-TWITCH-PREFETCH:s8.ts
",
        );
        assert_eq!(playlist.end_sequence(), 8);
        assert_eq!(playlist.promote_hints(), 0);
        assert_eq!(playlist.end_sequence(), 8);
        assert_eq!(
            playlist.prefetch_hints().count(),
            0,
            "consumed all the same"
        );
        let writing = playlist.segment_or_in_progress(8).expect("in progress");
        assert_eq!(writing.parts.len(), 1);
    }

    /// #608: a prefetch hint and a `PART` preload hint with no part listed
    /// after the last segment. Promoted prefetch first, the prefetch took the
    /// next sequence number and the hint opened a segment in progress one
    /// further on. The preload hint is the segment in progress, whichever
    /// is promoted first.
    #[test]
    fn a_prefetch_beside_a_preload_hint_is_not_promoted() {
        let text = "#EXTM3U
#EXT-X-TARGETDURATION:2
#EXT-X-PART-INF:PART-TARGET=0.5
#EXT-X-MEDIA-SEQUENCE:7
#EXTINF:2,
s7.ts
#EXT-X-PRELOAD-HINT:TYPE=PART,URI=\"s8.0.ts\"
#EXT-X-TWITCH-PREFETCH:s8.ts
";
        let mut prefetch_first = media(text);
        assert_eq!(prefetch_first.promote_hints(), 0);
        assert!(prefetch_first.promote_preload_hint());
        let mut hint_first = media(text);
        assert!(hint_first.promote_preload_hint());
        assert_eq!(hint_first.promote_hints(), 0);
        for playlist in [prefetch_first, hint_first] {
            assert_eq!(playlist.end_sequence(), 8);
            let writing = playlist.segment_or_in_progress(8).expect("in progress");
            assert_eq!(writing.parts[0].uri, "s8.0.ts");
        }

        // A hint with no URI ahead of the real one (before review): the
        // prefetch deferred to the real one, and the preload promotion took
        // the URI-less one and gave up, so neither ran.
        let text = text.replace(
            "#EXT-X-PRELOAD-HINT:TYPE=PART,",
            "#EXT-X-PRELOAD-HINT:TYPE=PART\n#EXT-X-PRELOAD-HINT:TYPE=PART,",
        );
        let mut prefetch_first = media(&text);
        assert_eq!(prefetch_first.promote_hints(), 0);
        assert!(prefetch_first.promote_preload_hint());
        let mut hint_first = media(&text);
        assert!(hint_first.promote_preload_hint());
        assert_eq!(hint_first.promote_hints(), 0);
        for playlist in [prefetch_first, hint_first] {
            let writing = playlist.segment_or_in_progress(8).expect("in progress");
            assert_eq!(writing.parts[0].uri, "s8.0.ts");
        }
    }

    /// #559: a remote server's numbers are checked, not trusted. A media
    /// sequence at the top of the range overflowed the first segment's
    /// sequence number (a panic in a debug build, a wrap in a release one),
    /// and an absurd year overflowed the day count.
    #[test]
    fn numbers_at_the_top_of_their_range_are_refused() {
        let text = format!(
            "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXT-X-MEDIA-SEQUENCE:{}\n#EXTINF:2,\na.ts\n",
            u64::MAX
        );
        let error = parse(&text).unwrap_err().to_string();
        assert!(error.contains("EXT-X-MEDIA-SEQUENCE"), "{error}");
        let fine = format!(
            "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXT-X-MEDIA-SEQUENCE:{}\n#EXTINF:2,\na.ts\n",
            MAX_MEDIA_SEQUENCE
        );
        assert_eq!(media(&fine).end_sequence(), MAX_MEDIA_SEQUENCE + 1);

        assert_eq!(parse_date_time("9223372036854775807-01-01T00:00:00Z"), None);
        assert_eq!(parse_date_time("10000-01-01T00:00:00Z"), None);
        assert!(parse_date_time("9999-12-31T23:59:59Z").is_some());
    }

    /// A part or a hint that cannot be read costs that part or hint, not the
    /// playlist: the segments a client playing whole segments wants are all
    /// there. A bad part keeps its place as a gap, so the index of every
    /// part after it, and the part a blocking reload asks for, stay right.
    /// A part that continues a bad one's byte range is a gap too.
    #[test]
    fn an_unreadable_part_or_hint_costs_only_itself() {
        let playlist = media(
            "#EXTM3U
#EXT-X-TARGETDURATION:2
#EXT-X-PART-INF:PART-TARGET=0.5
#EXT-X-MEDIA-SEQUENCE:7
#EXT-X-PART:DURATION=0.5,URI=\"s7.mp4\",BYTERANGE=\"1000@0\"
#EXT-X-PART:DURATION=0.5,URI=\"s7.mp4\",BYTERANGE=\"junk\"
#EXT-X-PART:DURATION=0.5,URI=\"s7.mp4\",BYTERANGE=\"800\"
#EXT-X-PART:DURATION=0.5,URI=\"s7.mp4\",BYTERANGE=\"600@2600\"
#EXTINF:2,
s7.mp4
#EXT-X-PART:DURATION=0.5
#EXT-X-PART:DURATION=0.5,URI=\"s8.1.mp4\",INDEPENDENT=YES
#EXT-X-PRELOAD-HINT:TYPE=PART,URI=\"s8.2.mp4\",BYTERANGE-START=x
",
        );
        assert_eq!(playlist.segments.len(), 1);
        assert_eq!(playlist.segments[0].uri, "s7.mp4");
        let gaps: Vec<bool> = playlist.segments[0].parts.iter().map(|p| p.gap).collect();
        assert_eq!(gaps, [false, true, true, false]);
        assert_eq!(
            playlist.segments[0].parts[3].byte_range,
            Some(PartRange {
                offset: 2600,
                length: Some(600)
            })
        );
        let writing = playlist.in_progress.as_ref().unwrap();
        let gaps: Vec<bool> = writing.parts.iter().map(|p| p.gap).collect();
        assert_eq!(gaps, [true, false]);
        assert_eq!(writing.parts[0].duration, 0.5);
        assert!(playlist.preload_hints.is_empty(), "the bad hint is dropped");
        // The part after the two listed is the one asked for next.
        assert_eq!(playlist.next_part(), (8, 2));
    }

    #[test]
    fn a_finished_playlist_promotes_no_hint() {
        let mut playlist = media(&format!("{LOW_LATENCY}#EXT-X-ENDLIST\n"));
        assert!(!playlist.promote_preload_hint());
        assert_eq!(playlist.in_progress.as_ref().unwrap().parts.len(), 2);
    }
}
