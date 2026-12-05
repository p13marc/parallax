//! An HLS client source (#345).
//!
//! [`HlsSrc`] plays an HLS presentation — a master playlist or a media
//! playlist, live or on demand — as **one continuous MPEG-TS byte stream**.
//! It is not a demuxer: transport stream is transport stream whether it came
//! from a file or from a playlist, and [`TsDemuxElement`] already owns the
//! tables, the PES assembly, the pads and the timeline. So the graph is the
//! one a `.ts` file plays through, with a different source in front:
//!
//! ```rust,ignore
//! let src = HlsSrc::open(url, HlsSrcConfig::default()).await?;
//! let stats = src.control();                      // before the pipeline takes it
//! let hls = pipeline.add_async_source("hls", src);
//! let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
//! pipeline.link(hls, demux)?;
//! pipeline.link_pads(demux, "video", video_decoder, "sink")?;
//! pipeline.link_pads(demux, "audio", audio_decoder, "sink")?;
//! ```
//!
//! Nothing here knows the name of any service. What a service adds — vendor
//! tags, date ranges that mark ad breaks — is passed through for the
//! application to interpret.
//!
//! # What it does
//!
//! - **Variant selection** at construction ([`VariantSelect`]), among the
//!   variants this build can decode. A different variant can mean a
//!   different codec, hence a different graph, so switching is a rebuild —
//!   the model track selection already follows (#278). The menu is posted as
//!   a `StreamCollection`; there is no mid-stream adaptation.
//! - **The live loop** of RFC 8216 §6.3.4, as its successor draft has it:
//!   join no closer than three segments from the end; reload the playlist
//!   one *segment* duration after a load that brought something new and
//!   half a target duration after one that did not; follow the media
//!   sequence; stop at `#EXT-X-ENDLIST`.
//! - **Discontinuities**: the first buffer of a segment behind
//!   `#EXT-X-DISCONTINUITY` — an ad break, an encoder restart — carries
//!   [`BufferFlags::DISCONT`](crate::metadata::BufferFlags::DISCONT), and
//!   `TsDemuxElement` re-anchors on it (#343). So does the first buffer
//!   after this source had to skip: a segment that could not be fetched, a
//!   window that slid past where it was reading.
//! - **Downloading ahead**, by one segment: the next is already arriving
//!   while the current one is fed to the pipeline, so its request does not
//!   wait behind the last byte of the one in front — and no further, since
//!   a download does not slow down for the pipeline.
//! - **Failures**: a segment is retried, then skipped (live) or fatal (on
//!   demand, where a hole is a wrong file); a playlist reload is retried
//!   with backoff for as long as [`with_stream_timeout`] allows.
//! - **A separate audio rendition** (#360): see below.
//!
//! # Audio in a rendition of its own
//!
//! A master playlist may keep a variant's sound out of its segments, in an
//! `EXT-X-MEDIA` audio rendition with a playlist of its own — YouTube does
//! it for every stream, so the picture alone is all a client that ignores
//! renditions gets. The source plays the rendition
//! [`with_audio`](HlsSrcConfig::with_audio) picks beside the variant: a
//! second follower and forwarder in the same task, and its bytes in the
//! same stream of buffers, told apart by `Metadata::stream_id`
//! ([`m3u8::AUDIO_RENDITION_STREAM`], 1; the variant's are 0). Only
//! `TsDemuxElement` reads that: it merges the two by time. `stream_id`
//! aside, every buffer that begins a segment carries the segment's
//! discontinuity sequence ([`m3u8::DISCONTINUITY_SEQUENCE`]), because a
//! timestamp of one stream can be compared with one of the other only on
//! the same timeline.
//!
//! The two are interleaved **a segment at a time**, in the order the
//! segments start — by `PROGRAM-DATE-TIME` where both playlists have one,
//! by playlist time on a finished presentation, by media sequence
//! otherwise — the sound first when the two start together. A demuxer
//! holds the sound until the picture passes it, so it must not get a
//! segment of picture ahead of the sound that goes with it: a pipeline
//! whose branches pace against each other would wait for a clock that the
//! sound drives. A stream whose next segment is late is waited for, up to
//! a target duration, and then the other goes on without it.
//!
//! # Seeking
//!
//! A finished presentation (`#EXT-X-ENDLIST`) is seekable in time (#346).
//! The time is the **playlist's** — the running sum of `EXTINF`, zero at
//! the first segment — and the landing is the start of a segment. The
//! transport stream's timestamps are another axis, which starts wherever
//! the encoder's clock did; [`TsDemuxElement`] passes the seek through and
//! the executor maps one axis onto the other from where this source says it
//! landed, so that a pipeline's position, its duration and its seeks are
//! all in content time. A live presentation, and a recording still being
//! written, are not seekable.
//!
//! # Low latency
//!
//! [`HlsSrcConfig::with_low_latency`] plays segments the origin has
//! announced but not finished (#347): a hint is listed as a segment, asked
//! for at once, and forwarded chunk by chunk as the origin encodes it. The
//! only hint read is Twitch's `#EXT-X-TWITCH-PREFETCH`.
//!
//! # Two containers
//!
//! A presentation's segments are MPEG-TS or fragmented MP4, and
//! [`HlsSrc::container`] says which — from the playlist, when the source
//! opens. It is the caller's to read: it decides the demuxer.
//!
//! - **MPEG-TS** → [`TsDemuxElement`].
//! - **Fragmented MP4** (#348, a playlist with `EXT-X-MAP`) → `FMp4Demux`
//!   (feature `mp4-demux`). The initialization segment is fetched once and
//!   sent ahead of the first media segment, of the first one after it
//!   changes, and of any segment that does not continue the one before it —
//!   after a discontinuity, a skipped segment or a seek, a demuxer that
//!   has just been told to forget what it was reading is told again what
//!   it is reading.
//!
//! # What it does not do, yet
//!
//! LL-HLS parts and blocking reloads (#347), seeking inside a live window.
//! Encrypted playlists are refused by name. An audio rendition beside a
//! fragmented-MP4 presentation, or in fragmented MP4 itself, is not played
//! (the stream says so, and has no sound); neither are subtitle and video
//! renditions.
//!
//! [`TsDemuxElement`]: crate::elements::TsDemuxElement
//! [`with_stream_timeout`]: HlsSrcConfig::with_stream_timeout

#![cfg(feature = "hls")]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime};

use bytes::Bytes;
use futures::future::BoxFuture;
use tokio::sync::mpsc;

use super::m3u8::{
    self, Container, MasterPlaylist, MediaPlaylist, Playlist, Rendition, Segment, Variant,
};
use crate::buffer::{Buffer, MemoryHandle};
use crate::clock::ClockTime;
use crate::control::{Controllable, RateMeter};
use crate::element::{AsyncSource, ProduceContext, ProduceResult};
use crate::elements::network::backoff::full_jitter;
use crate::elements::network::http::{POLL_SLICE, name_from_url};
use crate::elements::network::http_client::{BodyChunk, HttpClient, HttpResponse, redact};
use crate::error::{Error, Result};
use crate::event::{Event, EventResult, SeekSnap, SeekType, SegmentFormat};
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::Metadata;
use crate::pipeline::bus::{MessageKind, StreamInfo};
use crate::pipeline::seek::DurationQuery;
use crate::pipeline::tags::{TagList, TagValue, tag_keys as tags};

/// Which variant of a master playlist to play.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum VariantSelect {
    /// The highest bandwidth.
    #[default]
    Best,
    /// The lowest bandwidth.
    Lowest,
    /// The best whose picture is at most this tall; if none is, the smallest.
    MaxHeight(u32),
    /// The best that fits in this many bits per second; if none does, the
    /// lowest.
    MaxBandwidth(u64),
    /// The variant with this name — its `EXT-X-MEDIA` `NAME`
    /// (`"720p60"`), or failing that its `VIDEO` group id. No such variant
    /// is an error: asked for by name, a substitute is the wrong answer.
    Named(String),
}

/// A selection as text, the one way everywhere it is typed — the `hlssrc`
/// factory's `variant=`, a command line:
///
/// - `best`, `lowest`;
/// - a number, with or without a `p` — `720`, `720p` — is a height: the
///   best variant no taller than that;
/// - a number with a rate — `3000k`, `3m`, `2500000bps` — is a bandwidth;
/// - anything else is a variant's name (`720p60` is a name: it does not
///   end in a bare `p`).
///
/// It never fails: text that is nothing else is a name, and a name that
/// matches no variant is refused where the variants are known.
impl std::str::FromStr for VariantSelect {
    type Err = std::convert::Infallible;

    fn from_str(text: &str) -> std::result::Result<Self, Self::Err> {
        let text = text.trim();
        let lower = text.to_ascii_lowercase();
        let rate = |suffix: &str, scale: u64| {
            lower
                .strip_suffix(suffix)
                .and_then(|digits| digits.trim().parse::<u64>().ok())
                .and_then(|n| n.checked_mul(scale))
        };
        Ok(match lower.as_str() {
            "best" => Self::Best,
            "lowest" => Self::Lowest,
            _ => {
                if let Ok(height) = lower.strip_suffix('p').unwrap_or(&lower).parse() {
                    Self::MaxHeight(height)
                } else if let Some(bits) = rate("kbps", 1_000)
                    .or_else(|| rate("mbps", 1_000_000))
                    .or_else(|| rate("bps", 1))
                    .or_else(|| rate("k", 1_000))
                    .or_else(|| rate("m", 1_000_000))
                {
                    Self::MaxBandwidth(bits)
                } else {
                    Self::Named(text.to_string())
                }
            }
        })
    }
}

/// Where in the presentation to start.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HlsStart {
    /// Near the live edge of a playlist that is still being written (see
    /// [`HlsSrcConfig::with_live_edge`]); the beginning of a finished one.
    #[default]
    Auto,
    /// The oldest segment the playlist lists, finished or not.
    ///
    /// For the recording of a broadcast still in progress: an `EVENT`
    /// playlist that keeps everything and has no `#EXT-X-ENDLIST` yet looks
    /// exactly like a live one, and only the caller knows it was asked for
    /// as a recording.
    Beginning,
}

/// Where to take a live stream up again after falling out of its window.
///
/// A live playlist lists only its last few segments. A source that could
/// not keep up — a slow network, or a pipeline that was paused — finds on
/// its next reload that the segment it wanted is no longer listed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HlsRejoin {
    /// At the oldest segment still listed: as little lost as can be, and
    /// as far behind the broadcast as the window is long. What a recorder
    /// wants.
    #[default]
    Oldest,
    /// Near the live edge, as when the stream was first joined: more is
    /// skipped, and what plays is current. What a viewer wants — nobody
    /// who pauses a broadcast for ten minutes means to watch it half a
    /// minute late for the rest of the evening.
    LiveEdge,
}

/// Which audio rendition to play beside a variant whose sound is in one of
/// its own (#360).
///
/// The choice is among the renditions of the variant's `AUDIO` group; one
/// with no `URI` means the sound is in the variant's own segments, and then
/// there is nothing to fetch whatever is chosen.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum AudioSelect {
    /// The group's `DEFAULT=YES` rendition, or else its first.
    #[default]
    Auto,
    /// The first rendition in this language (`LANGUAGE`, compared on its
    /// primary subtag and case-blind: `en` is `en-US`), or else as `Auto`.
    Language(String),
    /// The rendition with this `NAME`, or else as `Auto`. Unlike a
    /// variant's, a substitute is offered: the sound in another language
    /// is a better answer than none.
    Named(String),
    /// None: the variant plays with whatever sound its own segments carry.
    Off,
}

/// A selection as text — the `hlssrc` factory's `audio=`, a command line:
/// `auto`, `off` (or `none`), a language tag (`en`, `pt-BR`: two or three
/// letters, then subtags), or anything else, which is a `NAME`.
impl std::str::FromStr for AudioSelect {
    type Err = std::convert::Infallible;

    fn from_str(text: &str) -> std::result::Result<Self, Self::Err> {
        let text = text.trim();
        let lower = text.to_ascii_lowercase();
        let mut subtags = text.split('-');
        let primary = subtags.next().unwrap_or_default();
        let language = (2..=3).contains(&primary.len())
            && primary.chars().all(|c| c.is_ascii_alphabetic())
            && subtags.all(|t| {
                (1..=8).contains(&t.len()) && t.chars().all(|c| c.is_ascii_alphanumeric())
            });
        Ok(match lower.as_str() {
            "auto" => Self::Auto,
            "off" | "none" => Self::Off,
            _ if language => Self::Language(text.to_string()),
            _ => Self::Named(text.to_string()),
        })
    }
}

/// Asked for a new playlist URL when the old one stops being accepted.
///
/// A signed URL embeds an expiry, and a long session outlives it: the
/// playlist reload starts answering 403. Rebuilding the pipeline would
/// interrupt playback, so the source asks whoever resolved the URL to do it
/// again — see [`HlsSrcConfig::with_url_refresher`].
pub type UrlRefresher = Arc<dyn Fn() -> BoxFuture<'static, Result<String>> + Send + Sync>;

/// Options for an [`HlsSrc`].
#[derive(Clone)]
pub struct HlsSrcConfig {
    variant: VariantSelect,
    codecs: Vec<String>,
    client: Option<HttpClient>,
    headers: Vec<(String, String)>,
    start: HlsStart,
    rejoin: HlsRejoin,
    live_edge: usize,
    low_latency: bool,
    timeout: Duration,
    stream_timeout: Option<Duration>,
    segment_retries: u32,
    reload_interval: Option<Duration>,
    chunk_size: usize,
    url_refresher: Option<UrlRefresher>,
    name: Option<String>,
    audio: AudioSelect,
}

impl std::fmt::Debug for HlsSrcConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HlsSrcConfig")
            .field("variant", &self.variant)
            .field("audio", &self.audio)
            .field("codecs", &self.codecs)
            .field("start", &self.start)
            .field("rejoin", &self.rejoin)
            .field("live_edge", &self.live_edge)
            .field("low_latency", &self.low_latency)
            .field("timeout", &self.timeout)
            .field("stream_timeout", &self.stream_timeout)
            .field("segment_retries", &self.segment_retries)
            .field("reload_interval", &self.reload_interval)
            .finish_non_exhaustive()
    }
}

impl Default for HlsSrcConfig {
    fn default() -> Self {
        Self {
            variant: VariantSelect::Best,
            // What `TsDemuxElement` can hand to a decoder this tree has.
            codecs: vec!["avc1".into(), "mp4a".into()],
            client: None,
            headers: Vec::new(),
            start: HlsStart::Auto,
            rejoin: HlsRejoin::Oldest,
            live_edge: 3,
            low_latency: false,
            timeout: Duration::from_secs(10),
            stream_timeout: None,
            segment_retries: 2,
            reload_interval: None,
            chunk_size: 64 * 1024,
            url_refresher: None,
            name: None,
            // One byte stream unless asked: a second lane is a second
            // stream (`stream_id` 1), which only `TsDemuxElement` reads.
            audio: AudioSelect::Off,
        }
    }
}

impl HlsSrcConfig {
    /// Which variant of a master playlist to play. Default: [`VariantSelect::Best`].
    pub fn with_variant(mut self, variant: VariantSelect) -> Self {
        self.variant = variant;
        self
    }

    /// Which audio rendition to play, when the variant's sound is in one
    /// of its own (#360). Default: [`AudioSelect::Off`] — a second lane is
    /// a second stream in the source's output (`stream_id` 1), which only
    /// `TsDemuxElement` reads; anything else would take it for corruption.
    /// A variant left silent by that is said so on the bus.
    ///
    /// Its bytes come out of the source beside the variant's, as
    /// `stream_id` 1: what reads them is `TsDemuxElement`. Anything else
    /// behind the source — a file sink writing the stream down — wants
    /// [`AudioSelect::Off`].
    pub fn with_audio(mut self, audio: AudioSelect) -> Self {
        self.audio = audio;
        self
    }

    /// The codecs the graph behind this source can decode, as `CODECS`
    /// prefixes. Variants declaring anything else are not offered. Default:
    /// `["avc1", "mp4a"]` — H.264 and AAC.
    pub fn with_codecs<S: Into<String>>(mut self, prefixes: impl IntoIterator<Item = S>) -> Self {
        self.codecs = prefixes.into_iter().map(Into::into).collect();
        self
    }

    /// Use this client — and so its connection pool — instead of the
    /// process-wide default.
    pub fn with_client(mut self, client: HttpClient) -> Self {
        self.client = Some(client);
        self
    }

    /// Add a request header, sent with every playlist and segment request.
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// Where to start. Default: [`HlsStart::Auto`].
    pub fn with_start(mut self, start: HlsStart) -> Self {
        self.start = start;
        self
    }

    /// Where to resume after falling out of the live window. Default:
    /// [`HlsRejoin::Oldest`].
    pub fn with_rejoin(mut self, rejoin: HlsRejoin) -> Self {
        self.rejoin = rejoin;
        self
    }

    /// How many segments back from the end of a live playlist to start.
    ///
    /// Default 3, which is what RFC 8216 §6.3.3 requires as a minimum: a
    /// client that starts at the very last segment has nothing buffered when
    /// the next reload is a moment late. Ignored for on-demand playlists,
    /// which start at the beginning.
    pub fn with_live_edge(mut self, segments: usize) -> Self {
        self.live_edge = segments.max(1);
        self
    }

    /// Play segments the origin has announced but not finished (#347).
    ///
    /// Under the plain rules a segment exists once it is complete and a
    /// client joins three back, so a viewer is three segments and a reload
    /// behind the camera — six to ten seconds on two-second segments. An
    /// origin that names its upcoming segments
    /// ([`MediaPlaylist::prefetch_hints`]) will answer a request for one
    /// while it is still being encoded, sending it as it is made; this
    /// source then treats the hints as the end of the playlist, and each
    /// chunk of such a segment leaves as a buffer when it arrives.
    ///
    /// Turning it on also joins closer: [`with_live_edge`] becomes 2 if it
    /// was more, which with two hints listed is the segment being encoded
    /// now. Call `with_live_edge` afterwards to choose otherwise. The price
    /// is the one the three-segment rule exists to avoid — nothing in hand
    /// when the network hesitates — and it is the pipeline's to keep the
    /// latency this buys: a deep queue or a late sink gives it back.
    ///
    /// On a playlist with no hints it changes only where a live stream is
    /// joined.
    ///
    /// [`with_live_edge`]: Self::with_live_edge
    pub fn with_low_latency(mut self, on: bool) -> Self {
        self.low_latency = on;
        if on {
            self.live_edge = self.live_edge.min(2);
        }
        self
    }

    /// How long to wait for a response's headers, and how long a segment's
    /// body may go quiet. Default: 10 s.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// End the stream when a live playlist has offered no new segment for
    /// this long.
    ///
    /// Default: never — a live source waits, because an encoder restarting
    /// is normal operation and the playlist will move again. An application
    /// that would rather be told sets this; the stream then ends cleanly,
    /// with a bus warning saying why.
    pub fn with_stream_timeout(mut self, timeout: impl Into<Option<Duration>>) -> Self {
        self.stream_timeout = timeout.into();
        self
    }

    /// How many times to retry a segment that fails before any of it was
    /// forwarded. Default: 2.
    pub fn with_segment_retries(mut self, retries: u32) -> Self {
        self.segment_retries = retries;
        self
    }

    /// Reload the playlist on this cadence — a full interval after a load
    /// that brought something new, half of one after a load that did not —
    /// instead of the one the playlist itself implies (its last segment's
    /// duration, and half its target duration).
    pub fn with_reload_interval(mut self, interval: impl Into<Option<Duration>>) -> Self {
        self.reload_interval = interval.into();
        self
    }

    /// The largest buffer the source emits. Default: 64 KiB.
    pub fn with_chunk_size(mut self, size: usize) -> Self {
        self.chunk_size = size.max(1);
        self
    }

    /// Call this for a fresh playlist URL when a reload is refused with
    /// 401 or 403. See [`UrlRefresher`].
    pub fn with_url_refresher(mut self, refresher: UrlRefresher) -> Self {
        self.url_refresher = Some(refresher);
        self
    }

    /// Set the element's name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }
}

/// A multivariant playlist as a source read it: what another source is
/// opened from to play **another variant of the same presentation**
/// ([`HlsSrc::open_master`]) without asking the origin for it again.
///
/// That matters where the request for the multivariant playlist is what
/// starts a viewing session. Twitch is such an origin: every fetch of it
/// answers with new media playlist addresses whose timeline begins at an
/// advertisement, while every variant listed by *one* answer is the same
/// session at another bitrate. A quality change that fetches again sits
/// through the advertisement again; one that reuses the answer does not.
///
/// Taken from [`HlsSrc::master`] or [`HlsSrcHandle::master`]. The addresses
/// in it are the origin's to expire: a source opened from one that no longer
/// works fails to open, and the application starts over from the URL.
#[derive(Clone)]
pub struct HlsMaster {
    /// Where it was served from, which its relative URIs resolve against.
    url: String,
    playlist: Arc<MasterPlaylist>,
}

impl HlsMaster {
    /// The playlist itself.
    pub fn playlist(&self) -> &MasterPlaylist {
        &self.playlist
    }
}

impl std::fmt::Debug for HlsMaster {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The address carries the session's token in its query.
        f.debug_struct("HlsMaster")
            .field("url", &redact(&self.url))
            .field("variants", &self.playlist.variants.len())
            .finish()
    }
}

/// One variant of the presentation, as offered to the application.
#[derive(Debug, Clone, PartialEq)]
pub struct HlsVariantInfo {
    /// The name to select it by: its `EXT-X-MEDIA` `NAME`, its `VIDEO`
    /// group, or — for a playlist that names nothing — its height or
    /// bandwidth.
    pub name: String,
    /// `BANDWIDTH`, bits per second.
    pub bandwidth: u64,
    /// `RESOLUTION`.
    pub resolution: Option<(u32, u32)>,
    /// `FRAME-RATE`.
    pub frame_rate: Option<f64>,
    /// `CODECS`.
    pub codecs: Vec<String>,
    /// Whether this is the one being played.
    pub selected: bool,
}

/// The audio rendition a source plays beside its variant (#360).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HlsRenditionInfo {
    /// `NAME`.
    pub name: String,
    /// `LANGUAGE`.
    pub language: Option<String>,
    /// `GROUP-ID`: the variant's `AUDIO` group.
    pub group: String,
}

/// Counters and gauges of a running [`HlsSrc`].
struct HlsCounters {
    bytes: RateMeter,
    segments_fetched: AtomicU64,
    segments_skipped: AtomicU64,
    segments_retried: AtomicU64,
    segments_prefetched: AtomicU64,
    reloads: AtomicU64,
    discontinuities: AtomicU64,
    /// Sequence number of the segment being emitted; `u64::MAX` before any.
    media_sequence: AtomicU64,
    /// `PROGRAM-DATE-TIME` of the segment being emitted, Unix ns; 0 = none.
    program_date_time: AtomicU64,
}

impl HlsCounters {
    fn new() -> Self {
        Self {
            bytes: RateMeter::new(),
            segments_fetched: AtomicU64::new(0),
            segments_skipped: AtomicU64::new(0),
            segments_retried: AtomicU64::new(0),
            segments_prefetched: AtomicU64::new(0),
            reloads: AtomicU64::new(0),
            discontinuities: AtomicU64::new(0),
            media_sequence: AtomicU64::new(u64::MAX),
            program_date_time: AtomicU64::new(0),
        }
    }
}

/// A view of a running [`HlsSrc`], cloned before the pipeline takes it.
#[derive(Clone)]
pub struct HlsSrcHandle {
    counters: Arc<HlsCounters>,
    variants: Arc<Vec<HlsVariantInfo>>,
    master: Option<HlsMaster>,
    live: bool,
    container: Container,
    audio: Option<HlsRenditionInfo>,
}

impl std::fmt::Debug for HlsSrcHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HlsSrcHandle")
            .field("live", &self.live)
            .field("media_sequence", &self.media_sequence())
            .field("segments_fetched", &self.segments_fetched())
            .finish_non_exhaustive()
    }
}

impl HlsSrcHandle {
    /// The variants offered, with the one being played marked.
    pub fn variants(&self) -> &[HlsVariantInfo] {
        &self.variants
    }

    /// The variant being played.
    pub fn variant(&self) -> Option<&HlsVariantInfo> {
        self.variants.iter().find(|v| v.selected)
    }

    /// The multivariant playlist the variants came from, to open another
    /// of them with ([`HlsSrc::open_master`]). `None` when the source was
    /// given a media playlist, which has no other variants.
    pub fn master(&self) -> Option<HlsMaster> {
        self.master.clone()
    }

    /// Whether the presentation is live (no `#EXT-X-ENDLIST` when opened).
    pub fn is_live(&self) -> bool {
        self.live
    }

    /// The audio rendition played beside the variant, if there is one
    /// (#360). When there is, the source's buffers are two streams, and
    /// only `TsDemuxElement` reads them.
    pub fn audio(&self) -> Option<&HlsRenditionInfo> {
        self.audio.as_ref()
    }

    /// What the bytes this source emits are: see [`HlsSrc::container`].
    pub fn container(&self) -> Container {
        self.container
    }

    /// Sequence number of the segment being emitted.
    pub fn media_sequence(&self) -> Option<u64> {
        match self.counters.media_sequence.load(Ordering::Relaxed) {
            u64::MAX => None,
            sequence => Some(sequence),
        }
    }

    /// Segments whose download completed.
    pub fn segments_fetched(&self) -> u64 {
        self.counters.segments_fetched.load(Ordering::Relaxed)
    }

    /// Segments given up on: unreachable, or slid out of the live window
    /// before they were read.
    pub fn segments_skipped(&self) -> u64 {
        self.counters.segments_skipped.load(Ordering::Relaxed)
    }

    /// Segments asked for on a hint, ahead of being listed
    /// ([`HlsSrcConfig::with_low_latency`]).
    pub fn segments_prefetched(&self) -> u64 {
        self.counters.segments_prefetched.load(Ordering::Relaxed)
    }

    /// Segment requests that had to be made again.
    pub fn segments_retried(&self) -> u64 {
        self.counters.segments_retried.load(Ordering::Relaxed)
    }

    /// Playlist reloads that returned a playlist.
    pub fn reloads(&self) -> u64 {
        self.counters.reloads.load(Ordering::Relaxed)
    }

    /// Discontinuities crossed: announced by the playlist, or caused by a
    /// skip.
    pub fn discontinuities(&self) -> u64 {
        self.counters.discontinuities.load(Ordering::Relaxed)
    }

    /// Bytes of media downloaded.
    pub fn bytes(&self) -> u64 {
        self.counters.bytes.total()
    }

    /// The download rate, in bits per second.
    pub fn bits_per_second(&self) -> f64 {
        self.counters.bytes.per_second() * 8.0
    }

    /// How far behind the encoder the segment being emitted is: now minus
    /// its `EXT-X-PROGRAM-DATE-TIME`. `None` when the playlist carries no
    /// date-times — or when the clocks disagree enough to make it negative.
    ///
    /// This is latency *into the pipeline*; what the pipeline adds between
    /// here and the screen is `PipelineHandle::latency`.
    pub fn live_latency(&self) -> Option<Duration> {
        let stamped = match self.counters.program_date_time.load(Ordering::Relaxed) {
            0 => return None,
            ns => Duration::from_nanos(ns),
        };
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .ok()?
            .checked_sub(stamped)
    }
}

/// What the fetch task hands the source, one stream of these per lane.
enum Item {
    /// A segment begins: where it sits, and whether it continues the one
    /// before.
    Segment { place: Place, discont: bool },
    /// Bytes of the segment that last began.
    Data(Bytes),
    /// The segment that last began is over, whole or not. Sent only when
    /// there are two lanes ([`Forwarder::ends`]).
    Done,
    /// Something for the bus.
    Message(MessageKind),
    /// The presentation is over.
    End,
    /// It cannot continue.
    Failed(String),
}

/// Where a segment sits in the presentation, as far as two playlists can
/// say it to each other (#360).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Place {
    /// The discontinuity sequence number: which timeline.
    timeline: u64,
    sequence: u64,
    /// Segments since the first its lane read. Two playlists need not
    /// number their segments alike — a rendition's start is mapped onto
    /// the variant's by position ([`rendition_start`]) for that reason —
    /// so this, not `sequence`, is what compares across lanes.
    count: u64,
    /// `PROGRAM-DATE-TIME`, Unix ns.
    date: Option<u64>,
    /// Playlist time, seconds: a finished playlist's only, where it is the
    /// same for every rendition.
    at: Option<f64>,
    /// `EXTINF`, seconds.
    duration: f64,
}

impl Place {
    /// Where the next segment starts, at the earliest: right after this
    /// one, on this timeline. Its length is not known, so it counts as
    /// none.
    fn next(&self) -> Place {
        let length = (self.duration.max(0.0) * 1e9) as u64;
        Place {
            timeline: self.timeline,
            sequence: self.sequence.saturating_add(1),
            count: self.count.saturating_add(1),
            date: self.date.map(|date| date.saturating_add(length)),
            at: self.at.map(|at| at + self.duration.max(0.0)),
            duration: 0.0,
        }
    }
}

/// A lane's segments counted by position: [`Place::count`].
///
/// Forward, a count moves as the sequence number does, skipped segments
/// included — a lane that fell out of the window and rejoined further on
/// is further on. Backwards it carries on by one instead: a numbering that
/// went back (an origin that restarted, a refreshed address that opened a
/// new session) says nothing about position, and counted from the
/// sequence number the lane would sit at zero from then on, winning or
/// losing every tie with the other.
#[derive(Debug, Default, Clone, Copy)]
struct Positions {
    /// The last segment counted: its sequence number and its count.
    last: Option<(u64, u64)>,
}

impl Positions {
    /// The count of the segment numbered `sequence`, started now.
    fn of(&mut self, sequence: u64) -> u64 {
        let count = match self.last {
            None => 0,
            Some((last, count)) if sequence >= last => count.saturating_add(sequence - last),
            Some((_, count)) => count.saturating_add(1),
        };
        self.last = Some((sequence, count));
        count
    }
}

/// Whether the rendition's segment at `audio` goes ahead of the variant's
/// at `video`: on an earlier timeline, or starting before the middle of
/// it. Sound first on a tie — the demuxer holds it until the picture
/// passes, and holding it is cheap; picture held for want of sound is a
/// stall.
fn audio_first(audio: &Place, video: &Place) -> bool {
    if audio.timeline != video.timeline {
        return audio.timeline < video.timeline;
    }
    let half = video.duration.max(0.0) / 2.0;
    // A predicted place has no length ([`Place::next`]); the segment that
    // turns up there will have one, so a tie at its start is the sound's.
    let ahead = |a: f64, v: f64| if half > 0.0 { a < v + half } else { a <= v };
    match (audio.date, video.date) {
        (Some(a), Some(v)) => ahead(a as f64 / 1e9, v as f64 / 1e9),
        _ => match (audio.at, video.at) {
            (Some(a), Some(v)) => ahead(a, v),
            _ => audio.count <= video.count,
        },
    }
}

#[cfg(test)]
mod order_tests {
    use super::*;

    fn place(sequence: u64, count: u64) -> Place {
        Place {
            timeline: 0,
            sequence,
            count,
            date: None,
            at: None,
            duration: 2.0,
        }
    }

    /// A live presentation without dates: the two playlists' own numbers
    /// say nothing about each other — here the rendition's run thousands
    /// ahead. Segments since each lane's first do (#397's review).
    #[test]
    fn lanes_numbered_differently_are_ordered_by_position() {
        let video = place(120, 0);
        assert!(
            audio_first(&place(7_480, 0), &video),
            "a tie is the sound's"
        );
        assert!(!audio_first(&place(7_481, 1), &video));
        assert!(audio_first(&place(7_481, 1), &place(121, 1)));
        // The other way round, numbers far below.
        assert!(!audio_first(&place(3, 2), &place(122, 1)));
    }

    #[test]
    fn positions_count_skips_forward() {
        let mut lane = Positions::default();
        let counts: Vec<u64> = [40, 41, 42, 45, 46].iter().map(|&s| lane.of(s)).collect();
        assert_eq!(
            counts,
            [0, 1, 2, 5, 6],
            "three segments skipped are three on"
        );
        assert_eq!(lane.of(46), 6, "the same segment, the same place");
    }

    /// A numbering that goes back — the origin restarted, or a refreshed
    /// address opened a new session — must not pin the lane at zero
    /// (#360): it carries on from where it was.
    #[test]
    fn positions_carry_on_when_the_numbering_goes_back() {
        let mut lane = Positions::default();
        for sequence in 500..510 {
            lane.of(sequence);
        }
        assert_eq!(lane.of(0), 10, "the restart is the next segment");
        assert_eq!(lane.of(1), 11);
        assert_eq!(lane.of(3), 13, "and counts forward from there");
    }
}

/// One stream of segments the source reads: the variant's, or the audio
/// rendition's (#360).
struct Lane {
    items: mpsc::Receiver<Item>,
    /// What its buffers carry as `Metadata::stream_id`.
    stream_id: u32,
    /// The segment it will forward next, once it has said: where, and
    /// whether it is discontinuous.
    head: Option<(Place, bool)>,
    /// Where the next segment starts at the earliest, once one has been
    /// forwarded.
    next: Option<Place>,
    ended: bool,
    /// The next buffer begins a segment on this timeline.
    first_of: Option<u64>,
    /// The next buffer is not continuous with the last.
    discont_next: bool,
}

impl Lane {
    fn new(items: mpsc::Receiver<Item>, stream_id: u32, discont: bool) -> Self {
        Self {
            items,
            stream_id,
            head: None,
            next: None,
            ended: false,
            first_of: None,
            discont_next: discont,
        }
    }
}

/// What to do when no segment is being forwarded.
enum Pick {
    /// Forward this lane's next segment.
    Lane(usize),
    /// Wait to hear what this lane has next.
    Wait(usize),
    /// Wait to hear from either.
    Either,
    /// Every lane has ended.
    End,
}

/// An HLS client source. See the module docs.
pub struct HlsSrc {
    name: String,
    chunk_size: usize,
    /// The variant's segments, and the audio rendition's when there is one.
    lanes: Vec<Lane>,
    /// The lane whose segment is being forwarded, and where that segment
    /// sits.
    current: Option<(usize, Place)>,
    /// Since when a lane has been waited for, to keep the two in order.
    waiting_since: Option<Instant>,
    /// How long that wait may last.
    align_wait: Duration,
    /// Times the wait ran out, for the warning's rate limit.
    misaligned: u64,
    /// The fetch task. Aborted on drop, which cancels whatever request it
    /// has in flight — that is what stopping a pipeline does to this source.
    task: tokio::task::JoinHandle<()>,
    /// The rest of a body chunk larger than one buffer.
    leftover: Bytes,
    sequence: u64,
    output: OutputArena,
    handle: HlsSrcHandle,
    /// What a seek restarts the fetch task from.
    launch: Launch,
    /// The variant menu, posted on the first `produce`.
    collection: Option<MessageKind>,
    /// Total duration, for a presentation that has one.
    duration: Option<ClockTime>,
    ended: bool,
}

impl Drop for HlsSrc {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Where a fetch task starts reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Start {
    /// At this segment of the playlist in hand.
    At(u64),
    /// At the live edge of a playlist loaded for the purpose: the one in
    /// hand is as old as the source is, and says nothing about where the
    /// broadcast is now.
    LiveEdge,
}

/// Where a live playlist is joined: `back` segments from its end (§6.3.3).
fn live_edge(playlist: &MediaPlaylist, back: usize) -> u64 {
    playlist
        .end_sequence()
        .saturating_sub(back as u64)
        .max(playlist.media_sequence)
}

/// What it takes to start the fetch task: at `open`, and again at a seek.
struct Launch {
    loader: Loader,
    config: HlsSrcConfig,
    media_url: String,
    playlist: MediaPlaylist,
    counters: Arc<HlsCounters>,
    live: bool,
    /// The audio rendition, when one is played (#360).
    audio: Option<AudioLaunch>,
}

/// What it takes to fetch the audio rendition beside the variant.
struct AudioLaunch {
    media_url: String,
    playlist: MediaPlaylist,
    /// Its own: the handle's counters are the variant's.
    counters: Arc<HlsCounters>,
}

/// Which of a presentation's playlists a follower follows: what it looks
/// for again in a refreshed master playlist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Variant,
    Audio,
}

/// Where the audio rendition starts when the variant starts at `start`:
/// the segment playing at the same moment — by date where both playlists
/// have them, by playlist time on a finished presentation, as far from the
/// end otherwise. The live edge is each playlist's own.
fn rendition_start(variant: &MediaPlaylist, audio: &MediaPlaylist, start: Start) -> Start {
    let Start::At(sequence) = start else {
        return start;
    };
    let first = Start::At(audio.media_sequence);
    if let Some(date) = variant.segment(sequence).and_then(|s| s.program_date_time)
        && audio.segments.iter().any(|s| s.program_date_time.is_some())
    {
        // The last to start by then; a millisecond's grace for rounding.
        let by = date.saturating_add(1_000_000);
        return audio
            .segments
            .iter()
            .rev()
            .find(|s| s.program_date_time.is_some_and(|d| d <= by))
            .map_or(first, |s| Start::At(s.sequence));
    }
    if variant.end_list
        && let Some(at) = variant.start_of(sequence)
    {
        return audio.locate(at + 1e-3).map_or(first, |(index, _)| {
            Start::At(audio.media_sequence + index as u64)
        });
    }
    let back = variant.end_sequence().saturating_sub(sequence);
    Start::At(
        audio
            .end_sequence()
            .saturating_sub(back)
            .max(audio.media_sequence),
    )
}

impl Launch {
    /// Start fetching at `start`: one receiver per lane, the variant's
    /// first.
    fn spawn(
        &self,
        start: Start,
        notice: Option<String>,
    ) -> (Vec<mpsc::Receiver<Item>>, tokio::task::JoinHandle<()>) {
        let (items, variant) = self.lane(
            &self.media_url,
            &self.playlist,
            start,
            notice,
            &self.counters,
            Role::Variant,
        );
        let mut receivers = vec![items];
        let mut lanes = vec![variant];
        if let Some(audio) = &self.audio {
            let start = rendition_start(&self.playlist, &audio.playlist, start);
            let (items, lane) = self.lane(
                &audio.media_url,
                &audio.playlist,
                start,
                None,
                &audio.counters,
                Role::Audio,
            );
            receivers.push(items);
            lanes.push(lane);
        }
        (receivers, tokio::spawn(fetch(lanes)))
    }

    /// A follower and a forwarder for one playlist.
    fn lane(
        &self,
        media_url: &str,
        playlist: &MediaPlaylist,
        start: Start,
        notice: Option<String>,
        counters: &Arc<HlsCounters>,
        role: Role,
    ) -> (mpsc::Receiver<Item>, (Follower, Forwarder)) {
        // A few chunks of slack between the fetch task and the pipeline.
        // Past it the forwarder waits on `send`, which is the backpressure
        // that stops a source faster than its pipeline from buffering the
        // stream. Counted in chunks, and a chunk is whatever the network
        // delivered at once, so it is kept small.
        let (tx, items) = mpsc::channel(4);
        // One download queued behind the one being forwarded: see `fetch`.
        let (downloads_tx, downloads) = mpsc::channel(1);
        let follower = Follower {
            loader: self.loader.clone(),
            config: self.config.clone(),
            media_url: media_url.to_string(),
            playlist: playlist.clone(),
            next_sequence: match start {
                Start::At(sequence) => sequence,
                // Decided by the playlist the task loads first.
                Start::LiveEdge => playlist.media_sequence,
            },
            to_edge: start == Start::LiveEdge,
            pending_discont: false,
            counters: counters.clone(),
            tx: tx.clone(),
            downloads: downloads_tx,
            loaded_at: Instant::now(),
            date_ranges: Default::default(),
            notice,
            listed: playlist.listed_end_sequence(),
            init: None,
            role,
            positions: Positions::default(),
        };
        let forwarder = Forwarder {
            downloads,
            tx,
            counters: counters.clone(),
            live: self.live,
            pending_discont: false,
            sent_init: None,
            ends: self.audio.is_some(),
        };
        (items, (follower, forwarder))
    }
}

impl HlsSrc {
    /// Fetch the playlist at `url` — and, if it is a master playlist, the
    /// media playlist of the variant `config` selects — and start
    /// downloading.
    ///
    /// Fails here, before there is a pipeline, when the URL is not a
    /// playlist, when no variant is decodable, or when the presentation
    /// uses something this source cannot play.
    pub async fn open(url: impl Into<String>, config: HlsSrcConfig) -> Result<Self> {
        let url = url.into();
        let loader = Loader::new(&config)?;
        let (first_url, first) = loader.playlist(&url).await?;
        let first = match first {
            Playlist::Media(playlist) => Opened::Media(first_url, playlist),
            Playlist::Master(master) => Opened::Master(HlsMaster {
                url: first_url,
                playlist: Arc::new(master),
            }),
        };
        Self::start(&url, loader, first, config).await
    }

    /// Open another variant of a presentation a source has already opened,
    /// from the multivariant playlist that source read ([`HlsMaster`]) —
    /// which is not fetched again; only the media playlist of the variant
    /// `config` selects is.
    ///
    /// This is how a quality change stays in one viewing session on an
    /// origin that starts a session per multivariant request. It fails as
    /// [`open`](Self::open) does, and also when the origin no longer
    /// accepts the addresses the playlist holds: then the session is over,
    /// and `open` starts another.
    pub async fn open_master(master: HlsMaster, config: HlsSrcConfig) -> Result<Self> {
        let loader = Loader::new(&config)?;
        let url = master.url.clone();
        Self::start(&url, loader, Opened::Master(master), config).await
    }

    /// The rest of opening, from the first playlist: `url` is what the
    /// source is named after.
    async fn start(url: &str, loader: Loader, first: Opened, config: HlsSrcConfig) -> Result<Self> {
        let name = config
            .name
            .clone()
            .unwrap_or_else(|| name_from_url("hlssrc", url));

        let (media_url, playlist, variants, notice, master, rendition) = match first {
            Opened::Media(url, playlist) => (url, playlist, Vec::new(), None, None, None),
            Opened::Master(master) => {
                let listed = &master.playlist;
                let (chosen, variants) = choose(listed, &config)?;
                let (rendition, notice) =
                    audio_rendition(listed, &listed.variants[chosen], &config.audio);
                let rendition = rendition.cloned();
                let media_url = join(&master.url, &listed.variants[chosen].uri)?;
                let (media_url, media) = loader.playlist(&media_url).await?;
                match media {
                    Playlist::Media(playlist) => (
                        media_url,
                        playlist,
                        variants,
                        notice,
                        Some(master),
                        rendition,
                    ),
                    Playlist::Master(_) => {
                        return Err(Error::Element(format!(
                            "HLS: {} is a master playlist inside a master playlist",
                            redact(&media_url)
                        )));
                    }
                }
            }
        };
        if let Some(obstacle) = playlist.unsupported() {
            return Err(Error::Element(format!(
                "HLS: cannot play {}: {obstacle}",
                redact(&media_url)
            )));
        }

        let live = !playlist.end_list;
        // A float-to-integer cast saturates, so a playlist that claims an
        // absurd length gets an absurd duration and nothing worse.
        let duration = (!live).then(|| ClockTime::from_nanos((playlist.duration() * 1e9) as u64));
        // Live joins `live_edge` segments back from the end (§6.3.3); on
        // demand — or when told to — starts at the beginning.
        let start = if live && config.start == HlsStart::Auto {
            live_edge(&playlist, config.live_edge)
        } else {
            playlist.media_sequence
        };

        let mut notices: Vec<String> = notice.into_iter().collect();
        let mut audio = None;
        let mut audio_info = None;
        if let (Some(rendition), Some(master)) = (rendition, &master) {
            match open_rendition(&loader, master, &rendition, &playlist).await {
                Ok((media_url, audio_playlist)) => {
                    audio_info = Some(HlsRenditionInfo {
                        name: rendition.name.clone(),
                        language: rendition.language.clone(),
                        group: rendition.group_id.clone(),
                    });
                    audio = Some(AudioLaunch {
                        media_url,
                        playlist: audio_playlist,
                        counters: Arc::new(HlsCounters::new()),
                    });
                }
                Err(why) => notices.push(format!(
                    "the audio rendition {:?} (group {:?}) is not played: {why} — the \
                     stream will have no sound",
                    rendition.name, rendition.group_id
                )),
            }
        }
        let notice = (!notices.is_empty()).then(|| notices.join("; "));

        let counters = Arc::new(HlsCounters::new());
        let handle = HlsSrcHandle {
            counters: counters.clone(),
            variants: Arc::new(variants),
            master,
            live,
            container: playlist.container(),
            audio: audio_info,
        };
        let collection = stream_collection(&handle.variants);

        // How long one lane waits for the other to say what comes next.
        let align_wait =
            span(playlist.target_duration).clamp(Duration::from_secs(1), Duration::from_secs(10));
        let launch = Launch {
            loader,
            config: config.clone(),
            media_url,
            playlist,
            counters,
            live,
            audio,
        };
        let (receivers, task) = launch.spawn(Start::At(start), notice);

        Ok(Self {
            name,
            chunk_size: config.chunk_size,
            lanes: lanes(receivers, false),
            current: None,
            waiting_since: None,
            align_wait,
            misaligned: 0,
            task,
            launch,
            leftover: Bytes::new(),
            sequence: 0,
            output: OutputArena::new(defaults::SOURCE_SLOT_COUNT),
            handle,
            collection,
            duration,
            ended: false,
        })
    }

    /// The element's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether the presentation is live.
    pub fn is_live(&self) -> bool {
        self.handle.live
    }

    /// What the bytes this source emits are, and so which demuxer goes
    /// behind it: MPEG-TS for `TsDemuxElement`, or fragmented MP4 (#348)
    /// for `FMp4Demux` — the initialization segment first, and again
    /// whenever what follows could not be read without it.
    ///
    /// Known when the source opens, from the playlist. It does not change:
    /// a presentation that switched containers part way would need another
    /// graph, and none does.
    pub fn container(&self) -> Container {
        self.handle.container
    }

    /// The variants offered, with the one being played marked.
    pub fn variants(&self) -> &[HlsVariantInfo] {
        self.handle.variants()
    }

    /// The multivariant playlist the variants came from: see
    /// [`HlsSrcHandle::master`].
    pub fn master(&self) -> Option<HlsMaster> {
        self.handle.master()
    }
}

/// The receivers of a freshly spawned fetch task, as lanes.
fn lanes(receivers: Vec<mpsc::Receiver<Item>>, discont: bool) -> Vec<Lane> {
    receivers
        .into_iter()
        .enumerate()
        .map(|(index, items)| {
            let stream_id = if index == 0 {
                0
            } else {
                m3u8::AUDIO_RENDITION_STREAM
            };
            Lane::new(items, stream_id, discont)
        })
        .collect()
}

impl HlsSrc {
    /// Take in what lane `index` has said, without waiting for it to say
    /// more.
    fn listen(&mut self, index: usize, ctx: &mut ProduceContext<'_>) -> Result<()> {
        while self.lanes[index].head.is_none() && !self.lanes[index].ended {
            match self.lanes[index].items.try_recv() {
                Ok(item) => self.heard(index, item, ctx)?,
                // Disconnected is the task gone, which the wait that
                // follows finds out and reports.
                Err(_) => break,
            }
        }
        Ok(())
    }

    /// Lane `index` said `item` between segments.
    fn heard(&mut self, index: usize, item: Item, ctx: &mut ProduceContext<'_>) -> Result<()> {
        let lane = &mut self.lanes[index];
        match item {
            Item::Segment { place, discont } => lane.head = Some((place, discont)),
            Item::Message(message) => ctx.post_message(message),
            Item::End => lane.ended = true,
            Item::Failed(reason) => {
                self.ended = true;
                return Err(Error::Element(reason));
            }
            // Bytes belong to a segment that has begun; there is none.
            Item::Data(_) | Item::Done => {
                tracing::debug!("hlssrc: a lane spoke out of turn; ignored");
            }
        }
        Ok(())
    }

    /// Which lane forwards next.
    fn pick(&mut self) -> Pick {
        let open: Vec<usize> = (0..self.lanes.len())
            .filter(|i| !self.lanes[*i].ended)
            .collect();
        let ready = |i: &usize| self.lanes[*i].head.is_some();
        match open.as_slice() {
            [] => return Pick::End,
            [only] => {
                return if ready(only) {
                    Pick::Lane(*only)
                } else {
                    Pick::Wait(*only)
                };
            }
            _ => {}
        }
        let (video, audio) = (&self.lanes[0], &self.lanes[1]);
        // The other lane's next segment starts no earlier than where its
        // last one ended; a ready lane that goes before even that does
        // not need to hear from it.
        let (late, waiting_for) = match (video.head, audio.head) {
            (Some((v, _)), Some((a, _))) => {
                return Pick::Lane(if audio_first(&a, &v) { 1 } else { 0 });
            }
            (Some((v, _)), None) => {
                if audio.next.is_some_and(|a| !audio_first(&a, &v)) {
                    return Pick::Lane(0);
                }
                (0, 1)
            }
            (None, Some((a, _))) => {
                if video.next.is_some_and(|v| audio_first(&a, &v)) {
                    return Pick::Lane(1);
                }
                (1, 0)
            }
            (None, None) => return Pick::Either,
        };
        // The lane that may go first has not said what it has: wait for it,
        // but not for ever. A rendition whose playlist stopped growing must
        // not freeze the picture, nor the reverse.
        let since = *self.waiting_since.get_or_insert_with(Instant::now);
        if since.elapsed() < self.align_wait {
            return Pick::Wait(waiting_for);
        }
        self.misaligned += 1;
        let misaligned = self.misaligned;
        if misaligned == 1 || misaligned.is_power_of_two() {
            let (ahead, behind) = if late == 0 {
                ("picture", "sound")
            } else {
                ("sound", "picture")
            };
            tracing::warn!(
                "hlssrc: the {behind} has had nothing new for {:?}; the {ahead} goes on \
                 without it ({misaligned} time(s))",
                since.elapsed()
            );
        }
        Pick::Lane(late)
    }

    /// Start forwarding lane `index`'s next segment.
    fn begin(&mut self, index: usize) {
        let lane = &mut self.lanes[index];
        let (place, discont) = lane.head.take().expect("a lane is picked once it is ready");
        lane.discont_next |= discont;
        lane.first_of = Some(place.timeline);
        if index == 0 {
            let counters = &self.handle.counters;
            counters
                .media_sequence
                .store(place.sequence, Ordering::Relaxed);
            counters
                .program_date_time
                .store(place.date.unwrap_or(0), Ordering::Relaxed);
        }
        self.current = Some((index, place));
        self.waiting_since = None;
    }

    /// A lane's channel closed without the stream ending. The task always
    /// says how it ends, and only `Drop` aborts it — after which nobody is
    /// here to ask — so this is the task having panicked. That is not an
    /// end of stream, and must not look like one: a pipeline that reached
    /// EOS finalises its files.
    async fn task_stopped(&mut self) -> Result<ProduceResult> {
        self.ended = true;
        let why = match (&mut self.task).await {
            Err(e) => e.to_string(),
            Ok(()) => "it returned without ending the stream".into(),
        };
        Err(Error::Element(format!(
            "hlssrc: the download task stopped: {why}"
        )))
    }
}

/// The first playlist of a presentation, however it was come by.
enum Opened {
    /// A media playlist, and where it was served from.
    Media(String, MediaPlaylist),
    Master(HlsMaster),
}

impl Controllable for HlsSrc {
    type Control = HlsSrcHandle;

    fn control(&self) -> HlsSrcHandle {
        self.handle.clone()
    }
}

impl AsyncSource for HlsSrc {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    async fn produce(&mut self, ctx: &mut ProduceContext<'_>) -> Result<ProduceResult> {
        if let Some(collection) = self.collection.take() {
            ctx.post_message(collection);
        }
        loop {
            if !self.leftover.is_empty() {
                let Some(mut slot) = self.output.try_acquire(self.chunk_size, "hlssrc")? else {
                    return Ok(ProduceResult::WouldBlock);
                };
                let n = self.chunk_size.min(self.leftover.len());
                let bytes = self.leftover.split_to(n);
                slot.data_mut()[..n].copy_from_slice(&bytes);
                let index = self.current.map_or(0, |(lane, _)| lane);
                let lane = &mut self.lanes[index];

                // Bytes of a transport stream have no timestamp of their own
                // (`NONE`, not the default zero, which is a time) and no
                // meaningful offset: an offset across segments addresses
                // nothing.
                let mut metadata = Metadata::from_sequence(self.sequence).with_pts(ClockTime::NONE);
                metadata.stream_id = lane.stream_id;
                // Fragmented MP4 has no word in `MediaFormat`, and an audio
                // rendition may be packed audio; saying nothing beats saying
                // the wrong container.
                if lane.stream_id == 0 && self.handle.container == Container::MpegTs {
                    metadata = metadata.with_format(crate::format::MediaFormat::MpegTs);
                }
                if std::mem::take(&mut lane.discont_next) {
                    metadata = metadata.discont();
                }
                if let Some(timeline) = lane.first_of.take() {
                    metadata.set(m3u8::DISCONTINUITY_SEQUENCE, timeline);
                }
                self.sequence += 1;
                return Ok(ProduceResult::OwnBuffer(Buffer::new(
                    MemoryHandle::with_len(slot, n),
                    metadata,
                )));
            }
            if self.ended {
                return Ok(ProduceResult::Eos);
            }

            let Some((index, place)) = self.current else {
                // Between segments: which lane goes next.
                for index in 0..self.lanes.len() {
                    self.listen(index, ctx)?;
                }
                let waited = match self.pick() {
                    Pick::Lane(index) => {
                        self.begin(index);
                        continue;
                    }
                    Pick::End => {
                        self.ended = true;
                        continue;
                    }
                    Pick::Wait(index) => {
                        tokio::time::timeout(POLL_SLICE, self.lanes[index].items.recv())
                            .await
                            .map(|item| (index, item))
                    }
                    Pick::Either => {
                        let [variant, audio] = &mut self.lanes[..] else {
                            unreachable!("two lanes to wait on")
                        };
                        tokio::time::timeout(POLL_SLICE, async {
                            tokio::select! {
                                item = variant.items.recv() => (0, item),
                                item = audio.items.recv() => (1, item),
                            }
                        })
                        .await
                    }
                };
                match waited {
                    // Bounded, like every wait in an async source: the
                    // executor sees `stop()` and seeks between `produce`
                    // calls, not during one.
                    Err(_) => return Ok(ProduceResult::WouldBlock),
                    Ok((_, None)) => return self.task_stopped().await,
                    Ok((index, Some(item))) => self.heard(index, item, ctx)?,
                }
                continue;
            };

            let item = match tokio::time::timeout(POLL_SLICE, self.lanes[index].items.recv()).await
            {
                Err(_) => return Ok(ProduceResult::WouldBlock),
                Ok(None) => return self.task_stopped().await,
                Ok(Some(item)) => item,
            };
            match item {
                Item::Data(bytes) => self.leftover = bytes,
                Item::Done => {
                    self.lanes[index].next = Some(place.next());
                    self.current = None;
                }
                // A forwarder ends a segment before it begins another; this
                // is that, said once.
                Item::Segment { .. } => {
                    self.lanes[index].next = Some(place.next());
                    self.current = None;
                    self.heard(index, item, ctx)?;
                }
                Item::Message(message) => ctx.post_message(message),
                Item::End => {
                    self.lanes[index].ended = true;
                    self.current = None;
                }
                Item::Failed(reason) => {
                    self.ended = true;
                    return Err(Error::Element(reason));
                }
            }
        }
    }

    fn name(&self) -> &str {
        &self.name
    }

    /// A finished presentation (`#EXT-X-ENDLIST`) is seekable, in time.
    ///
    /// A live one is not, and neither is one still being written
    /// (`PLAYLIST-TYPE:EVENT` with no end yet): seeking inside a window that
    /// moves, or back into a recording in progress, is a different feature.
    /// The one place in such a presentation that can be asked for is its
    /// live edge — see [`handle_upstream_event`](Self::handle_upstream_event)
    /// — and that is not what "seekable" promises an application: there is
    /// no range to draw a bar over.
    fn is_seekable(&self) -> bool {
        !self.launch.live
    }

    /// Seek, in **playlist time** — the running sum of `EXTINF`, zero at
    /// the first segment listed.
    ///
    /// The landing is the start of a segment, and by default the one the
    /// target falls in (`SNAP_AFTER` and nearest are honoured). That is the
    /// granularity a playlist has; a segment starts with a keyframe, and
    /// what lies between the landing and the target is the decoders' to
    /// drop. The first buffer afterwards is flagged `DISCONT`.
    ///
    /// A seek **without `FLUSH`** is taken too, and takes effect where the
    /// source is reading, not where the pipeline is playing: what has been
    /// downloaded and not yet handed over — the rest of the segment in
    /// hand, the one fetched ahead — is let go, as a file source lets go of
    /// the bytes it has not read. Everything already produced plays out.
    ///
    /// The transport stream's own timestamps are another axis — they start
    /// wherever the encoder's clock did — and mapping one onto the other is
    /// `TsDemuxElement`'s side of this, not the source's.
    ///
    /// # A live presentation: back to the edge
    ///
    /// A live presentation has no time to seek to, but it has an end, and
    /// a viewer who has fallen behind it — a pause does that; so does a
    /// pipeline slower than the broadcast — wants to be put back there. A
    /// TIME seek **to the end** (`SeekPosition::end(0)`) is that request:
    /// the playlist is loaded again and the stream is taken up
    /// [`with_live_edge`](HlsSrcConfig::with_live_edge) segments from its
    /// end, as at `open`. With `FLUSH`, which is the point of asking — what
    /// the pipeline holds of the old position is dropped, so the jump is
    /// seen at once.
    ///
    /// The source does not declare itself seekable for this, so
    /// [`PipelineHandle::seek`](crate::pipeline::PipelineHandle::seek)
    /// declines it; send it with `send_event_upstream`. It is answered
    /// before the playlist has been read, so what it reports is a position
    /// of zero: the content clock of a live stream is counted from where it
    /// was last joined. An offset back from the end is not taken — that is
    /// a seek inside the window.
    fn handle_upstream_event(&mut self, event: &Event) -> EventResult {
        let Event::Seek(seek) = event else {
            return EventResult::NotHandled;
        };
        // Played forwards, in time: the only questions a playlist can
        // answer. A reverse walk would be the segments backwards, each
        // decoded whole; nothing here does that.
        if seek.format != SegmentFormat::Time || seek.rate <= 0.0 {
            return EventResult::NotHandled;
        }
        let launch = &self.launch;
        let (start, landing) = if launch.live {
            if seek.start.seek_type != SeekType::End || seek.start.position < 0 {
                return EventResult::NotHandled;
            }
            tracing::debug!("hlssrc: seek to the live edge");
            (Start::LiveEdge, Duration::ZERO)
        } else {
            // An absolute time. `End` has a meaning here too, and nobody has
            // needed it.
            if seek.start.seek_type != SeekType::Set {
                return EventResult::NotHandled;
            }
            let target = seek.start.position.max(0) as f64 / 1e9;
            let playlist = &launch.playlist;
            let Some((mut index, mut start)) = playlist.locate(target) else {
                return EventResult::NotHandled;
            };
            let length = playlist.segments[index].duration;
            let next = index + 1 < playlist.segments.len();
            let forward = match seek.flags.snap() {
                Some(SeekSnap::After) => target > start,
                Some(SeekSnap::Nearest) => target - start > start + length - target,
                Some(SeekSnap::Before) | None => false,
            };
            if forward && next {
                index += 1;
                start += length;
            }
            let sequence = playlist.media_sequence + index as u64;
            tracing::debug!(
                "hlssrc: seek to {target:.3}s lands on segment {sequence}, at {start:.3}s"
            );
            (Start::At(sequence), span(start))
        };

        // The old task goes, and with it every download it had under way;
        // what it already handed over goes too.
        self.task.abort();
        let (receivers, task) = launch.spawn(start, None);
        // Whatever follows is not continuous with what came before, and
        // nothing else will tell the demuxer so.
        self.lanes = lanes(receivers, true);
        self.current = None;
        self.waiting_since = None;
        self.task = task;
        self.leftover = Bytes::new();
        self.ended = false;
        EventResult::handled_at(landing.as_nanos() as i64)
    }

    /// The presentation's length, in **time**, when it has one.
    ///
    /// Never in bytes: a byte duration would make the executor open this
    /// source's timeline with a bytes-from-zero segment, over a stream that
    /// may never end and whose bytes address nothing.
    fn query_duration(&self) -> Option<DurationQuery> {
        self.duration.map(|duration| DurationQuery {
            format: SegmentFormat::Time,
            duration: Some(duration.nanos()),
        })
    }
}

/// Fetches playlists.
#[derive(Clone)]
struct Loader {
    client: HttpClient,
    headers: Vec<(String, String)>,
    timeout: Duration,
    /// List hinted segments as segments, in every media playlist loaded:
    /// done here so that the playlist a reload is compared against and the
    /// one it brings are counted the same way.
    hints: bool,
}

impl Loader {
    fn new(config: &HlsSrcConfig) -> Result<Self> {
        Ok(Self {
            client: match &config.client {
                Some(client) => client.clone(),
                None => HttpClient::shared()?,
            },
            headers: config.headers.clone(),
            timeout: config.timeout,
            hints: config.low_latency,
        })
    }

    fn get(&self, url: &str) -> crate::elements::network::http_client::HttpRequest {
        self.client
            .get(url)
            .headers(self.headers.iter().cloned())
            .timeout(Some(self.timeout))
    }

    /// Fetch and parse a playlist. Returns the URL it was actually served
    /// from — after redirects — which is what its relative URIs resolve
    /// against.
    async fn playlist(&self, url: &str) -> std::result::Result<(String, Playlist), LoadError> {
        // Any status is accepted here and judged below, so that "refused"
        // is a number and not a phrase in an error message.
        let response = self.get(url).accept_any_status().send().await?;
        let status = response.status();
        if !(200..300).contains(&status) {
            return Err(LoadError {
                refused: matches!(status, 401 | 403),
                error: Error::Element(format!("HLS: {} answered {status}", redact(url))),
            });
        }
        let served_from = response.url().to_string();
        let text = tokio::time::timeout(self.timeout, response.text())
            .await
            .map_err(|_| {
                Error::Element(format!(
                    "HLS: {} did not finish sending its playlist within {:?}",
                    redact(url),
                    self.timeout
                ))
            })??;
        let mut playlist = m3u8::parse(&text)
            .map_err(|e| Error::Element(format!("HLS: {}: {e}", redact(&served_from))))?;
        if self.hints
            && let Playlist::Media(media) = &mut playlist
        {
            media.promote_hints();
        }
        Ok((served_from, playlist))
    }
}

/// Why a playlist could not be loaded.
struct LoadError {
    /// The server refused the request (401/403) — what an expired signed
    /// URL looks like, and the one failure retrying cannot fix.
    refused: bool,
    error: Error,
}

impl From<Error> for LoadError {
    fn from(error: Error) -> Self {
        Self {
            refused: false,
            error,
        }
    }
}

impl From<LoadError> for Error {
    fn from(e: LoadError) -> Self {
        e.error
    }
}

/// How long after starting to load a playlist to load it again.
///
/// After a load that brought something new: **the duration of the last
/// segment**. After one that did not: half the target duration. That is
/// draft-pantos-hls-rfc8216bis §6.3.4, and what ffmpeg and hls.js do.
///
/// RFC 8216 itself says "the target duration" for the first case, and the
/// difference is not academic. The target duration is an upper bound on a
/// segment, and services set it loosely: a stream of 2-second segments
/// under a 6-second target is ordinary. Reloading that every 6 seconds
/// finds three new segments each time — they arrive in bursts, and the
/// source swings between 2 and 7 seconds behind the encoder instead of
/// sitting at 2.
///
/// `forced` is [`HlsSrcConfig::with_reload_interval`]: that interval, and
/// half of it.
fn reload_delay(playlist: &MediaPlaylist, forced: Option<Duration>, changed: bool) -> Duration {
    if let Some(interval) = forced {
        return if changed { interval } else { interval / 2 };
    }
    let target = playlist.target_duration.max(0.5);
    let seconds = if changed {
        // Never past the target (a segment longer than it is a broken
        // playlist), never so short that a slip becomes a busy loop.
        playlist
            .segments
            .last()
            .map_or(target, |last| last.duration.clamp(0.5, target))
    } else {
        target / 2.0
    };
    span(seconds)
}

/// A span of `seconds`, when the number is one — and zero when it is not.
///
/// These numbers come out of a playlist. The parser already turns a
/// duration that is not a length of time into zero, but a *sum* of honest
/// durations can still overflow a `Duration`, and `Duration::from_secs_f64`
/// answers that — as it answers `NaN` — by panicking. A panic here is the
/// fetch task gone, on a remote server's say-so.
fn span(seconds: f64) -> Duration {
    Duration::try_from_secs_f64(seconds).unwrap_or(Duration::ZERO)
}

/// Resolve `reference` against the URL of the playlist it was written in.
fn join(base: &str, reference: &str) -> Result<String> {
    let base = url::Url::parse(base)
        .map_err(|e| Error::Element(format!("HLS: bad playlist URL {}: {e}", redact(base))))?;
    base.join(reference)
        .map(String::from)
        .map_err(|e| Error::Element(format!("HLS: bad URI {reference:?} in playlist: {e}")))
}

/// Pick a variant: filter to what can be decoded, then apply the policy.
/// Returns its index in the master playlist and the menu to offer.
fn choose(master: &MasterPlaylist, config: &HlsSrcConfig) -> Result<(usize, Vec<HlsVariantInfo>)> {
    let prefixes: Vec<&str> = config.codecs.iter().map(String::as_str).collect();
    let playable: Vec<(usize, &Variant)> = master
        .variants
        .iter()
        .enumerate()
        .filter(|(_, v)| v.uses_only(&prefixes))
        .collect();
    if playable.is_empty() {
        let offered: Vec<String> = master.variants.iter().map(|v| v.codecs.join("+")).collect();
        return Err(Error::Element(format!(
            "HLS: no variant uses only {:?} (offered: {})",
            config.codecs,
            offered.join(", ")
        )));
    }

    let names: Vec<String> = playable
        .iter()
        .map(|(_, v)| display_name(v, master))
        .collect();
    // A policy chooses among the variants with a picture, when there are
    // any: an audio-only variant is the lowest bandwidth and the smallest
    // height of every menu it appears in, and none of "lowest", "at most
    // 480 lines" or "at most 1 Mbit/s" means "no video". It is still on the
    // menu, and still there to be asked for by name.
    let pictured: Vec<usize> = (0..playable.len())
        .filter(|i| !playable[*i].1.is_audio_only())
        .collect();
    let candidates: Vec<usize> = if pictured.is_empty() {
        (0..playable.len()).collect()
    } else {
        pictured
    };
    let pool = || candidates.iter().copied();
    let height = |v: &Variant| v.resolution.map_or(0, |(_, h)| h);
    let best = |candidates: &mut dyn Iterator<Item = usize>| {
        candidates.max_by_key(|i| playable[*i].1.bandwidth)
    };
    let lowest = || pool().min_by_key(|i| playable[*i].1.bandwidth);

    let pick = match &config.variant {
        VariantSelect::Best => best(&mut pool()),
        VariantSelect::Lowest => lowest(),
        VariantSelect::MaxHeight(limit) => {
            best(&mut pool().filter(|i| height(playable[*i].1) <= *limit))
                .or_else(|| pool().min_by_key(|i| height(playable[*i].1)))
        }
        VariantSelect::MaxBandwidth(limit) => {
            best(&mut pool().filter(|i| playable[*i].1.bandwidth <= *limit)).or_else(lowest)
        }
        VariantSelect::Named(wanted) => {
            let found = names.iter().position(|n| n == wanted).or_else(|| {
                playable
                    .iter()
                    .position(|(_, v)| v.video.as_deref() == Some(wanted.as_str()))
            });
            if found.is_none() {
                return Err(Error::Element(format!(
                    "HLS: no variant named {wanted:?} (offered: {})",
                    names.join(", ")
                )));
            }
            found
        }
    }
    .expect("a non-empty candidate list always yields a pick");

    let menu = playable
        .iter()
        .zip(names)
        .enumerate()
        .map(|(i, ((_, v), name))| HlsVariantInfo {
            name,
            bandwidth: v.bandwidth,
            resolution: v.resolution,
            frame_rate: v.frame_rate,
            codecs: v.codecs.clone(),
            selected: i == pick,
        })
        .collect();
    Ok((playable[pick].0, menu))
}

/// The audio rendition to play beside `variant`, if its sound is in one of
/// its own; and something to say when the one asked for is not there.
///
/// `None` when the variant names no `AUDIO` group, when the group has no
/// rendition, when audio is [`AudioSelect::Off`], and when the rendition
/// chosen has no `URI` — which means its sound is in the variant's own
/// segments.
///
/// [`AudioSelect::Auto`] takes the group's `DEFAULT=YES` rendition, else its
/// first `AUTOSELECT=YES` one, else the first that has a playlist of its own.
/// With audio off, a variant whose sound would have come from a rendition is
/// said to be silent.
fn audio_rendition<'a>(
    master: &'a MasterPlaylist,
    variant: &Variant,
    select: &AudioSelect,
) -> (Option<&'a Rendition>, Option<String>) {
    let Some(group) = variant.audio.as_deref() else {
        return (None, None);
    };
    let offered: Vec<&Rendition> = master
        .renditions
        .iter()
        .filter(|r| r.media_type == "AUDIO" && r.group_id == group)
        .collect();
    let primary = |tag: &str| {
        tag.split('-')
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase()
    };
    let asked = match select {
        AudioSelect::Language(wanted) => offered
            .iter()
            .find(|r| r.language.as_deref().map(primary) == Some(primary(wanted)))
            .map(|r| (*r, ())),
        AudioSelect::Named(wanted) => offered.iter().find(|r| r.name == *wanted).map(|r| (*r, ())),
        AudioSelect::Auto | AudioSelect::Off => None,
    };
    let notice = match (select, &asked) {
        (AudioSelect::Language(what) | AudioSelect::Named(what), None) if !offered.is_empty() => {
            let names: Vec<String> = offered
                .iter()
                .map(|r| match &r.language {
                    Some(language) => format!("{:?} ({language})", r.name),
                    None => format!("{:?}", r.name),
                })
                .collect();
            Some(format!(
                "no audio rendition matches {what:?} (offered: {}); playing the default",
                names.join(", ")
            ))
        }
        _ => None,
    };
    let chosen = asked
        .map(|(r, ())| r)
        .or_else(|| offered.iter().find(|r| r.default).copied())
        .or_else(|| offered.iter().find(|r| r.autoselect).copied())
        .or_else(|| offered.iter().find(|r| r.uri.is_some()).copied())
        .filter(|r| r.uri.is_some());
    if *select == AudioSelect::Off {
        let notice = chosen.map(|r| {
            format!(
                "this variant's sound is in the audio rendition {:?} (group {:?}), and \
                 audio is off — the stream will have no sound \
                 (HlsSrcConfig::with_audio(AudioSelect::Auto), or audio=auto, plays it)",
                r.name, r.group_id
            )
        });
        return (None, notice);
    }
    (chosen, notice)
}

/// Load the media playlist of the audio rendition `rendition`, to be played
/// beside a variant whose playlist is `variant` — or say why it will not be.
async fn open_rendition(
    loader: &Loader,
    master: &HlsMaster,
    rendition: &Rendition,
    variant: &MediaPlaylist,
) -> std::result::Result<(String, MediaPlaylist), String> {
    // `TsDemuxElement` reads a rendition beside a transport stream;
    // `FMp4Demux` reads one stream of bytes.
    if variant.container() == Container::FragmentedMp4 {
        return Err("it is not played beside fragmented MP4 yet".into());
    }
    let uri = rendition.uri.as_deref().ok_or("it has no playlist")?;
    let url = join(&master.url, uri).map_err(|e| e.to_string())?;
    let (url, playlist) = match loader.playlist(&url).await {
        Ok((url, Playlist::Media(playlist))) => (url, playlist),
        Ok((_, Playlist::Master(_))) => return Err("its playlist is a master playlist".into()),
        Err(e) => return Err(format!("its playlist did not load: {}", e.error)),
    };
    if let Some(obstacle) = playlist.unsupported() {
        return Err(obstacle.to_string());
    }
    if playlist.container() == Container::FragmentedMp4 {
        return Err("it is fragmented MP4, which is not played as a rendition yet".into());
    }
    Ok((url, playlist))
}

/// What to call a variant in a menu.
fn display_name(variant: &Variant, master: &MasterPlaylist) -> String {
    if let Some(name) = variant.name(master) {
        return name.to_string();
    }
    if let Some(group) = &variant.video {
        return group.clone();
    }
    match variant.resolution {
        Some((_, height)) => format!("{height}p"),
        None => format!("{} kbit/s", variant.bandwidth / 1000),
    }
}

/// The variant menu as a bus message, for an application to build a quality
/// selector from (#278's model: selecting one means rebuilding).
fn stream_collection(variants: &[HlsVariantInfo]) -> Option<MessageKind> {
    if variants.is_empty() {
        return None;
    }
    let streams = variants
        .iter()
        .map(|v| {
            let mut list = TagList::new();
            list.set(tags::TITLE, TagValue::String(v.name.clone()));
            list.set(tags::BITRATE, TagValue::Uint(v.bandwidth));
            if let Some((width, height)) = v.resolution {
                list.set(tags::VIDEO_WIDTH, TagValue::Uint(u64::from(width)));
                list.set(tags::VIDEO_HEIGHT, TagValue::Uint(u64::from(height)));
            }
            if let Some(rate) = v.frame_rate {
                list.set(tags::FRAMERATE, TagValue::Float(rate));
            }
            if !v.codecs.is_empty() {
                list.set(tags::CODEC, TagValue::String(v.codecs.join(",")));
            }
            list.set(tags::TRACK_SELECTED, TagValue::Bool(v.selected));
            StreamInfo {
                stream_id: v.name.clone(),
                stream_type: crate::element::muxer::StreamType::Video,
                tags: list,
                caps: Some("video/mp2t".to_string()),
            }
        })
        .collect();
    Some(MessageKind::StreamCollection { streams })
}

/// The fetch task: two halves, run side by side.
///
/// The **follower** owns the playlist. It starts each segment's download as
/// the playlist lists it and hands the download — already running — to the
/// forwarder, through a queue that holds one. The **forwarder** streams each
/// download's bytes to the source, in order, at whatever pace the pipeline
/// takes them.
///
/// So while the pipeline is still being fed one segment the next is already
/// arriving: its request does not wait behind the first one's last byte, and
/// a segment that is going to fail fails a segment early. It is bounded at
/// that — one being forwarded, one ahead — because a download does not slow
/// down for the pipeline, and "ahead" with no limit is the whole stream in
/// memory.
///
/// Joined, not spawned apart: aborting the one task that runs both, which is
/// what dropping the source does, drops every download with it. With an
/// audio rendition (#360) there are two such pairs, one per lane, and the
/// one task runs all four.
async fn fetch(lanes: Vec<(Follower, Forwarder)>) {
    futures::future::join_all(lanes.into_iter().map(|(follower, forwarder)| async move {
        tokio::join!(follower.run(), forwarder.run());
    }))
    .await;
}

/// The consumer went away: stop quietly.
struct Gone;

/// What the follower hands the forwarder.
enum Step {
    /// A segment, its download under way.
    Segment(Download),
    /// Nothing follows: the item that ends the stream.
    End(Item),
}

/// A segment being downloaded by a task of its own.
struct Download {
    place: Place,
    /// Not continuous with the segment before it: the playlist said so, or
    /// the follower skipped to get here.
    discont: bool,
    /// The initialization segment this one is read with, for a
    /// fragmented-MP4 presentation. Carried by every download and sent by
    /// the forwarder only where it is needed — the forwarder is the one
    /// that knows what the consumer last saw.
    init: Option<(MapKey, Bytes)>,
    /// The body as it arrives. Unbounded, which means bounded by the
    /// segment: the download runs at the network's pace, not the pipeline's.
    parts: mpsc::UnboundedReceiver<Part>,
    _task: Option<AbortOnDrop>,
}

/// Which initialization segment: its resolved address and its byte range.
type MapKey = (String, Option<(u64, u64)>);

/// An initialization segment is a header. One that claims to be larger
/// than this is not one.
const MAX_INIT_SEGMENT: usize = 16 * 1024 * 1024;

/// How far into an answer a segment's byte range is looked for when the
/// server sent the whole resource instead of the range. Past this the
/// segment fails: every segment would cost the file up to it.
const MAX_RANGE_SKIP: u64 = 32 * 1024 * 1024;

enum Part {
    Data(Bytes),
    /// The segment arrived whole.
    Done,
    /// It did not: why. Before any `Data`, nothing of it was received.
    Failed(String),
}

/// Aborts the task when dropped, so that a download nobody is waiting for
/// stops.
struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Download one segment into `parts`.
struct SegmentJob {
    loader: Loader,
    url: String,
    byte_range: Option<(u64, u64)>,
    retries: u32,
    timeout: Duration,
    counters: Arc<HlsCounters>,
    /// What to call the segment in a message.
    what: String,
}

impl SegmentJob {
    async fn run(self, parts: mpsc::UnboundedSender<Part>) {
        let what = &self.what;
        let mut attempt = 0;
        let mut response = loop {
            let mut request = self.loader.get(&self.url);
            if let Some((len, offset)) = self.byte_range {
                // The parser refuses an empty or overflowing range; checked
                // again here because a `Segment` can also be built by hand.
                let Some(last) = offset.checked_add(len).and_then(|end| end.checked_sub(1)) else {
                    let _ = parts.send(Part::Failed(format!(
                        "{what}: a byte range of {len} bytes at {offset} names nothing"
                    )));
                    return;
                };
                request = request.header("Range", format!("bytes={offset}-{last}"));
            }
            match request.send().await {
                Ok(response) => break response,
                Err(e) if attempt < self.retries => {
                    attempt += 1;
                    self.counters
                        .segments_retried
                        .fetch_add(1, Ordering::Relaxed);
                    tracing::debug!("hlssrc: {what}: {e}, retry {attempt}");
                    tokio::time::sleep(full_jitter(
                        Duration::from_millis(200),
                        Duration::from_secs(2),
                        attempt,
                    ))
                    .await;
                }
                Err(e) => {
                    let _ = parts.send(Part::Failed(format!("{what}: {e}")));
                    return;
                }
            }
        };
        // A range is a request (#371). A server, or a cache in front of
        // one, may answer with the whole resource instead — 200, not 206 —
        // and forwarded as it came that is the whole file once per segment
        // that names a piece of it. So the range is cut out of whatever the
        // answer is: `skip` bytes are let go by, and at most `left` are
        // forwarded, which also holds a 206 to the length that was asked
        // for.
        let (mut skip, mut left) = match self.byte_range {
            Some((len, offset)) if response.status() != 206 => (offset, Some(len)),
            Some((len, _)) => (0, Some(len)),
            None => (0, None),
        };
        if skip > MAX_RANGE_SKIP {
            // Reading up to each segment from the top of the file is the
            // file downloaded once per segment.
            let _ = parts.send(Part::Failed(format!(
                "{what}: its byte range was not honoured (status {}), and it starts \
                 {skip} bytes in",
                response.status()
            )));
            return;
        }
        let mut forwarded = false;
        // From here on the segment has begun, and may already be on its way
        // downstream, so a failure cannot be retried from the first byte
        // without sending those bytes twice. It ends the segment where it
        // is, and the forwarder starts the next one discontinuous.
        loop {
            let part = match body_chunk(&mut response, self.timeout).await {
                Ok(Some(mut bytes)) => {
                    self.counters.bytes.add(bytes.len() as u64);
                    if skip > 0 {
                        let gone = skip.min(bytes.len() as u64);
                        let _ = bytes.split_to(gone as usize);
                        skip -= gone;
                    }
                    if let Some(left) = &mut left {
                        bytes.truncate((*left).min(bytes.len() as u64) as usize);
                        *left -= bytes.len() as u64;
                    }
                    if bytes.is_empty() && left != Some(0) {
                        continue;
                    }
                    forwarded |= !bytes.is_empty();
                    Part::Data(bytes)
                }
                // The body ended before the range began: the resource is
                // shorter than the playlist says, and there is nothing of
                // this segment to play. (One that ends part way through
                // the range is a short segment, as a short 206 is.)
                Ok(None) if !forwarded && left.is_some_and(|left| left > 0) => Part::Failed(
                    format!("{what}: its byte range starts past the end of what the server sent"),
                ),
                Ok(None) => {
                    self.counters
                        .segments_fetched
                        .fetch_add(1, Ordering::Relaxed);
                    Part::Done
                }
                Err(e) => Part::Failed(format!("{what}: {e}")),
            };
            let last = !matches!(part, Part::Data(_));
            if parts.send(part).is_err() || last {
                return;
            }
            if left == Some(0) {
                // All of the range: the rest of the answer, if there is
                // any, is not this segment's and is not read.
                self.counters
                    .segments_fetched
                    .fetch_add(1, Ordering::Relaxed);
                let _ = parts.send(Part::Done);
                return;
            }
        }
    }
}

/// The forwarding half of [`fetch`].
struct Forwarder {
    downloads: mpsc::Receiver<Step>,
    tx: mpsc::Sender<Item>,
    counters: Arc<HlsCounters>,
    /// A live presentation skips what it cannot get; an on-demand one fails.
    live: bool,
    /// The next segment forwarded is not continuous with the last one that
    /// was: something between them was skipped or cut short.
    pending_discont: bool,
    /// The initialization segment the consumer was last sent.
    sent_init: Option<MapKey>,
    /// Say where each segment ends ([`Item::Done`]). Only a source with two
    /// lanes needs to hear it — with one, the next segment's beginning says
    /// the same — and it costs a place in a channel counted in chunks.
    ends: bool,
}

impl Forwarder {
    async fn run(mut self) {
        if let Ok(end) = self.forward().await {
            let _ = self.tx.send(end).await;
        }
    }

    /// Forward downloads until there are no more. Returns the item that
    /// ends the stream.
    async fn forward(&mut self) -> std::result::Result<Item, Gone> {
        loop {
            let download = match self.downloads.recv().await {
                Some(Step::Segment(download)) => download,
                Some(Step::End(end)) => return Ok(end),
                // The follower left without a word: it was dropped.
                None => return Err(Gone),
            };
            if let Err(reason) = self.segment(download).await? {
                // On demand a hole is a wrong file: stop and say so.
                if !self.live {
                    return Ok(Item::Failed(reason));
                }
                self.counters
                    .segments_skipped
                    .fetch_add(1, Ordering::Relaxed);
                self.pending_discont = true;
                let warning = format!("{reason} — skipped");
                tracing::warn!("hlssrc: {warning}");
                let message = MessageKind::Warning {
                    warning,
                    debug: None,
                };
                self.tx
                    .send(Item::Message(message))
                    .await
                    .map_err(|_| Gone)?;
            }
        }
    }

    /// Forward one segment as it arrives. The outer result is "the consumer
    /// is gone"; the inner one is the segment's own failure, as a reason.
    async fn segment(
        &mut self,
        mut download: Download,
    ) -> std::result::Result<std::result::Result<(), String>, Gone> {
        let mut begun = false;
        loop {
            let part = download
                .parts
                .recv()
                .await
                .unwrap_or_else(|| Part::Failed("the download stopped".into()));
            // Announced with its first byte, not before: a segment that
            // never answers is skipped without a trace downstream.
            if !begun && !matches!(part, Part::Failed(_)) {
                begun = true;
                let discont = download.discont || std::mem::take(&mut self.pending_discont);
                if discont {
                    self.counters
                        .discontinuities
                        .fetch_add(1, Ordering::Relaxed);
                }
                let item = Item::Segment {
                    place: download.place,
                    discont,
                };
                self.tx.send(item).await.map_err(|_| Gone)?;
                // The initialization segment goes ahead of the first media
                // segment, of the first one after it changes, and of any
                // that does not continue the one before — a demuxer that
                // has just been told to forget what it was reading is told
                // again what it is reading (#348).
                if let Some((key, init)) = download.init.take()
                    && (discont || self.sent_init.as_ref() != Some(&key))
                {
                    self.tx.send(Item::Data(init)).await.map_err(|_| Gone)?;
                    self.sent_init = Some(key);
                }
            }
            match part {
                Part::Data(bytes) => self.tx.send(Item::Data(bytes)).await.map_err(|_| Gone)?,
                Part::Done => {
                    if self.ends {
                        self.tx.send(Item::Done).await.map_err(|_| Gone)?;
                    }
                    return Ok(Ok(()));
                }
                Part::Failed(reason) => {
                    // A segment that never began was never announced, and
                    // has nothing to end.
                    if begun && self.ends {
                        self.tx.send(Item::Done).await.map_err(|_| Gone)?;
                    }
                    return Ok(Err(reason));
                }
            }
        }
    }
}

/// The playlist half of [`fetch`].
struct Follower {
    loader: Loader,
    config: HlsSrcConfig,
    media_url: String,
    playlist: MediaPlaylist,
    /// The next segment to start downloading.
    next_sequence: u64,
    /// Nothing is started from the playlist in hand: the next one loaded
    /// says where the live edge is, and that is where reading begins
    /// ([`Start::LiveEdge`]).
    to_edge: bool,
    /// The next segment started is not continuous with the last.
    pending_discont: bool,
    counters: Arc<HlsCounters>,
    /// For bus messages; the media goes through `downloads`.
    tx: mpsc::Sender<Item>,
    downloads: mpsc::Sender<Step>,
    /// When the playlist in hand was loaded: reloads are timed from here,
    /// not from when its segments finished downloading.
    loaded_at: Instant,
    /// Date ranges already posted, by `ID`, with what they said.
    date_ranges: std::collections::HashMap<String, String>,
    /// Something to say on the bus before the first segment.
    notice: Option<String>,
    /// How far any playlist so far has *listed*, hints aside
    /// ([`MediaPlaylist::listed_end_sequence`]).
    listed: u64,
    /// The initialization segment last fetched: one request per map, not
    /// one per segment.
    init: Option<(MapKey, Bytes)>,
    /// Which playlist of the presentation this is.
    role: Role,
    /// Where its segments sit, counted from the first it started.
    positions: Positions,
}

impl Follower {
    /// Where `segment`, listed in the playlist in hand, sits.
    ///
    /// Counts it ([`Positions`]): call it once per segment started, in the
    /// order they are started — never to look ahead.
    fn place(&mut self, segment: &Segment) -> Place {
        let playlist = &self.playlist;
        Place {
            timeline: playlist
                .discontinuity_sequence_of(segment.sequence)
                .unwrap_or(playlist.discontinuity_sequence),
            sequence: segment.sequence,
            count: self.positions.of(segment.sequence),
            date: segment.program_date_time,
            // A live playlist's time is counted from a top that moves.
            at: if playlist.end_list {
                playlist.start_of(segment.sequence)
            } else {
                None
            },
            duration: segment.duration,
        }
    }

    async fn run(mut self) {
        if let Ok(end) = self.follow().await {
            let _ = self.downloads.send(Step::End(end)).await;
        }
    }

    async fn send(&self, item: Item) -> std::result::Result<(), Gone> {
        self.tx.send(item).await.map_err(|_| Gone)
    }

    async fn warn(&self, message: String) -> std::result::Result<(), Gone> {
        tracing::warn!("hlssrc: {message}");
        self.send(Item::Message(MessageKind::Warning {
            warning: message,
            debug: None,
        }))
        .await
    }

    /// Start downloads until the presentation ends. Returns the item that
    /// ends it.
    async fn follow(&mut self) -> std::result::Result<Item, Gone> {
        if let Some(notice) = self.notice.take() {
            self.warn(notice).await?;
        }
        if self.to_edge {
            // The playlist in hand is only good for its address.
            if let Some(end) = self.reload().await? {
                return Ok(end);
            }
        } else {
            self.announce_date_ranges().await?;
        }
        let downloads = self.downloads.clone();
        loop {
            // Everything the playlist lists that has not been started.
            while let Some(segment) = self.playlist.segment(self.next_sequence).cloned() {
                // A place in the queue first, the request second: while the
                // queue is full, the segment after next is not asked for.
                let place = downloads.reserve().await.map_err(|_| Gone)?;
                // That wait is as long as the pipeline makes it — a paused
                // one makes it minutes. A live playlist read that long ago
                // lists segments the origin has since thrown away, and
                // asking for them one by one is a 404, two retries and a
                // warning each. Read it again first: if the window has moved
                // on, the reload says so once and takes up where it should.
                if self.is_stale() {
                    break;
                }
                self.next_sequence += 1;
                let download = match self.init_for(&segment).await {
                    Ok(init) => self.start(&segment, init),
                    // Without it the segment is unreadable: it fails as a
                    // segment that could not be fetched does — skipped on a
                    // live stream, the end of an on-demand one.
                    Err(reason) => self.failed(&segment, reason),
                };
                place.send(Step::Segment(download));
            }
            if self.playlist.end_list {
                return Ok(Item::End);
            }
            if let Some(end) = self.reload().await? {
                return Ok(end);
            }
        }
    }

    /// Whether the playlist in hand is too old to act on: a live one, read
    /// longer ago than everything it lists lasts — so that its oldest entry,
    /// at least, has been pushed out of the window since.
    fn is_stale(&self) -> bool {
        if self.playlist.end_list {
            return false;
        }
        let window = span(self.playlist.duration());
        let floor = reload_delay(&self.playlist, self.config.reload_interval, true);
        self.loaded_at.elapsed() > window.max(floor)
    }

    /// Start downloading `segment`.
    /// The initialization segment `segment` is read with, fetched once and
    /// kept: `None` for MPEG-TS, which has none.
    async fn init_for(
        &mut self,
        segment: &Segment,
    ) -> std::result::Result<Option<(MapKey, Bytes)>, String> {
        let Some(uri) = &segment.map_uri else {
            return Ok(None);
        };
        let url = join(&self.media_url, uri).map_err(|e| e.to_string())?;
        let key: MapKey = (url, segment.map_byte_range);
        if let Some((have, bytes)) = &self.init
            && *have == key
        {
            return Ok(Some((key, bytes.clone())));
        }

        let what = format!("initialization segment ({})", redact(&key.0));
        let mut attempt = 0;
        let bytes = loop {
            match self.fetch_init(&key).await {
                Ok(bytes) => break bytes,
                Err(e) if attempt < self.config.segment_retries => {
                    attempt += 1;
                    tracing::debug!("hlssrc: {what}: {e}, retry {attempt}");
                    tokio::time::sleep(full_jitter(
                        Duration::from_millis(200),
                        Duration::from_secs(2),
                        attempt,
                    ))
                    .await;
                }
                Err(e) => return Err(format!("{what}: {e}")),
            }
        };
        self.init = Some((key.clone(), bytes.clone()));
        Ok(Some((key, bytes)))
    }

    async fn fetch_init(&self, (url, range): &MapKey) -> Result<Bytes> {
        let mut request = self.loader.get(url);
        if let Some((len, offset)) = range {
            let last = offset
                .checked_add(*len)
                .and_then(|end| end.checked_sub(1))
                .ok_or_else(|| Error::Element("its byte range names nothing".into()))?;
            request = request.header("Range", format!("bytes={offset}-{last}"));
        }
        // Anything but success is an error from `send` itself: an error
        // page never gets as far as being read for an init segment.
        let mut response = request.send().await?;

        // A range is a request, and a server — or a cache in front of one —
        // is free to answer with the whole resource instead (200, not 206).
        // Taken as it came, that would be a film's worth of fragments sent
        // ahead of every segment in the name of an init segment. So when
        // the answer is not the range, the range is cut out of it here; and
        // when it is, it is still no longer than was asked for.
        let (skip, want) = match range {
            Some((len, offset)) if response.status() != 206 => (*offset, Some(*len)),
            Some((len, _)) => (0, Some(*len)),
            None => (0, None),
        };
        let needed = want.map(|len| skip.saturating_add(len));
        if needed.is_some_and(|needed| needed > MAX_INIT_SEGMENT as u64) {
            return Err(Error::Element(format!(
                "its byte range was not honoured, and it lies beyond the first \
                 {MAX_INIT_SEGMENT} bytes"
            )));
        }
        let mut body = Vec::new();
        while let Some(chunk) = body_chunk(&mut response, self.config.timeout).await? {
            if body.len() + chunk.len() > MAX_INIT_SEGMENT {
                // Enough to cut the range from is enough; with no range, an
                // init segment this size is not one.
                if needed.is_some() {
                    body.extend_from_slice(&chunk);
                    break;
                }
                return Err(Error::Element(format!(
                    "it is larger than {MAX_INIT_SEGMENT} bytes"
                )));
            }
            body.extend_from_slice(&chunk);
            if needed.is_some_and(|needed| body.len() as u64 >= needed) {
                break;
            }
        }
        let Some(len) = want else {
            return Ok(Bytes::from(body));
        };
        let start = skip as usize;
        match body.get(start..).and_then(|rest| rest.get(..len as usize)) {
            Some(range) => Ok(Bytes::copy_from_slice(range)),
            None => Err(Error::Element(format!(
                "its byte range ({len} bytes at {}) runs past the {} the server sent",
                range.map_or(0, |(_, offset)| offset),
                body.len()
            ))),
        }
    }

    /// A download that has already failed, for `reason`.
    fn failed(&mut self, segment: &Segment, reason: String) -> Download {
        let (tx, parts) = mpsc::unbounded_channel();
        let _ = tx.send(Part::Failed(reason));
        Download {
            place: self.place(segment),
            discont: segment.discontinuity || std::mem::take(&mut self.pending_discont),
            init: None,
            parts,
            _task: None,
        }
    }

    fn start(&mut self, segment: &Segment, init: Option<(MapKey, Bytes)>) -> Download {
        if segment.prefetch {
            self.counters
                .segments_prefetched
                .fetch_add(1, Ordering::Relaxed);
        }
        let (tx, parts) = mpsc::unbounded_channel();
        let task = match join(&self.media_url, &segment.uri) {
            Ok(url) => {
                let job = SegmentJob {
                    what: format!("segment {} ({})", segment.sequence, redact(&url)),
                    loader: self.loader.clone(),
                    url,
                    byte_range: segment.byte_range,
                    retries: self.config.segment_retries,
                    timeout: self.config.timeout,
                    counters: self.counters.clone(),
                };
                Some(AbortOnDrop(tokio::spawn(job.run(tx))))
            }
            Err(e) => {
                let _ = tx.send(Part::Failed(e.to_string()));
                None
            }
        };
        Download {
            place: self.place(segment),
            discont: segment.discontinuity || std::mem::take(&mut self.pending_discont),
            init,
            parts,
            _task: task,
        }
    }

    async fn reload(&mut self) -> std::result::Result<Option<Item>, Gone> {
        /// Reloads in a row that may list less than was already played
        /// before that is believed.
        const STALE_LIMIT: u32 = 3;

        let forced = self.config.reload_interval;
        // Timed from when the load began, not from now: the playlist in
        // hand brought segments, and downloading them has already used some
        // of the wait. Counting from here instead adds a download time to
        // every cycle, and the source drifts back from the live edge until
        // a reload brings two segments at once.
        let mut due = if self.to_edge {
            // Asked for now, and the playlist in hand times nothing.
            Instant::now()
        } else {
            self.loaded_at + reload_delay(&self.playlist, forced, true)
        };
        // The stream timeout counts time spent *here*, asking and being
        // told nothing new — not time since a segment last went by, which
        // a paused pipeline stretches without the origin having stopped.
        let waiting_since = Instant::now();
        let mut failures = 0u32;
        let mut stale = 0u32;
        loop {
            tokio::time::sleep(due.saturating_duration_since(Instant::now())).await;
            if let Some(limit) = self.config.stream_timeout
                && waiting_since.elapsed() >= limit
            {
                self.warn(format!(
                    "no new segment for {:?} — ending the stream",
                    waiting_since.elapsed()
                ))
                .await?;
                return Ok(Some(Item::End));
            }

            let began = Instant::now();
            let loaded = self.loader.playlist(&self.media_url).await;
            let playlist = match loaded {
                Ok((url, Playlist::Media(playlist))) => {
                    self.media_url = url;
                    playlist
                }
                Ok((_, Playlist::Master(_))) => {
                    return Ok(Some(Item::Failed(
                        "HLS: the media playlist turned into a master playlist".into(),
                    )));
                }
                Err(e) => {
                    failures += 1;
                    let wait = full_jitter(
                        Duration::from_millis(500),
                        Duration::from_secs(30),
                        failures,
                    )
                    .max(Duration::from_millis(100));
                    // A signed URL that has expired is refused, and no
                    // amount of retrying the same URL will change that: ask
                    // for a fresh one. The first time, at once, and it is
                    // tried at once. But a fresh address that is refused in
                    // its turn is no fresher than the last, and asking for
                    // another on every refusal would hammer the origin and
                    // whoever hands the addresses out as fast as the network
                    // goes — so from the second refusal on, the wait comes
                    // first.
                    let mut waited = false;
                    if e.refused && self.config.url_refresher.is_some() {
                        if failures > 1 {
                            tokio::time::sleep(wait).await;
                            waited = true;
                        }
                        if self.refresh().await? {
                            due = Instant::now();
                            continue;
                        }
                    }
                    if failures == 1 || failures.is_power_of_two() {
                        self.warn(format!("playlist reload failed ({failures}): {}", e.error))
                            .await?;
                    }
                    due = Instant::now() + if waited { Duration::ZERO } else { wait };
                    continue;
                }
            };
            failures = 0;
            self.loaded_at = began;
            self.counters.reloads.fetch_add(1, Ordering::Relaxed);
            if let Some(obstacle) = playlist.unsupported() {
                return Ok(Some(Item::Failed(format!(
                    "HLS: the playlist changed to something unplayable: {obstacle}"
                ))));
            }

            // "Less than has been played" has to mean less than has been
            // *listed*. With hints (#347), what has been started runs ahead
            // of the listing — and an origin stops hinting whenever it
            // likes: Twitch sends none during a stitched advertisement. A
            // playlist that merely has no hints ends before `next_sequence`
            // without having gone back at all; taken for a restart, the
            // window would be played again from its top.
            if std::mem::take(&mut self.to_edge) {
                // Asked to go to the edge of whatever this is: nothing in
                // it is "less than was played", and nothing was skipped.
                self.next_sequence = live_edge(&playlist, self.config.live_edge);
                self.listed = playlist.listed_end_sequence();
                self.playlist = playlist;
            } else if playlist.end_sequence() < self.next_sequence
                && playlist.listed_end_sequence() < self.listed
            {
                // It lists less than has already been played. Almost always
                // that is one cache serving a copy a moment older than the
                // last one's — not a stream that started over — and taking
                // it at its word would play the last few segments again.
                // Believed only once it has said so several times running.
                stale += 1;
                if stale < STALE_LIMIT {
                    due = self.loaded_at + reload_delay(&self.playlist, forced, false);
                    continue;
                }
                self.playlist = playlist;
                self.next_sequence = self.playlist.media_sequence;
                self.listed = self.playlist.listed_end_sequence();
                self.pending_discont = true;
                self.warn("the playlist's media sequence restarted".to_string())
                    .await?;
            } else {
                self.playlist = playlist;
                self.listed = self.listed.max(self.playlist.listed_end_sequence());
            }
            stale = 0;
            self.announce_date_ranges().await?;

            if self.next_sequence < self.playlist.media_sequence {
                // The window slid past where we were reading: those
                // segments are gone. Take up where the policy says.
                let (resume, at) = match self.config.rejoin {
                    HlsRejoin::Oldest => (
                        self.playlist.media_sequence,
                        "the oldest segment still listed",
                    ),
                    HlsRejoin::LiveEdge => (
                        live_edge(&self.playlist, self.config.live_edge),
                        "the live edge",
                    ),
                };
                let lost = resume - self.next_sequence;
                self.counters
                    .segments_skipped
                    .fetch_add(lost, Ordering::Relaxed);
                self.next_sequence = resume;
                self.pending_discont = true;
                self.warn(format!(
                    "fell behind the live window: {lost} segment(s) skipped, resuming at {at}"
                ))
                .await?;
            }

            let changed = self.next_sequence < self.playlist.end_sequence();
            if changed || self.playlist.end_list {
                return Ok(None);
            }
            due = self.loaded_at + reload_delay(&self.playlist, forced, false);
        }
    }

    /// Ask for a fresh playlist URL. `Ok(true)` if there is now a new one
    /// to try.
    async fn refresh(&mut self) -> std::result::Result<bool, Gone> {
        let Some(refresher) = self.config.url_refresher.clone() else {
            return Ok(false);
        };
        let fresh = match refresher().await {
            Ok(url) => url,
            Err(e) => {
                self.warn(format!("refreshing the playlist URL failed: {e}"))
                    .await?;
                return Ok(false);
            }
        };
        // The fresh URL stands in for the one the application gave. If that
        // was a master playlist, the variant has to be found in it again.
        let role = self.role;
        let resolved = match self.loader.playlist(&fresh).await {
            // A media playlist is the variant's; the rendition has no
            // other address to go to.
            Ok((url, Playlist::Media(_))) if role == Role::Variant => Ok(url),
            Ok((_, Playlist::Media(_))) => Err(Error::Element(
                "the refreshed URL is a media playlist, with no audio rendition in it".into(),
            )),
            Ok((url, Playlist::Master(master))) => {
                choose(&master, &self.config).and_then(|(chosen, _)| {
                    let variant = &master.variants[chosen];
                    let uri = match role {
                        Role::Variant => Some(variant.uri.as_str()),
                        Role::Audio => audio_rendition(&master, variant, &self.config.audio)
                            .0
                            .and_then(|r| r.uri.as_deref()),
                    };
                    let uri = uri.ok_or_else(|| {
                        Error::Element(
                            "the refreshed master playlist has no audio rendition for the \
                             variant"
                                .into(),
                        )
                    })?;
                    join(&url, uri)
                })
            }
            Err(e) => Err(e.error),
        };
        match resolved {
            Ok(url) => {
                tracing::info!("hlssrc: playlist URL refreshed");
                self.media_url = url;
                Ok(true)
            }
            Err(e) => {
                self.warn(format!("the refreshed playlist URL does not work: {e}"))
                    .await?;
                Ok(false)
            }
        }
    }

    /// Post the playlist's date ranges that have not been posted — or that
    /// say something new: a range is repeated under its `ID` as attributes
    /// are added to it (an end date, once the break is over). What one
    /// means — an ad break, a programme boundary — is the application's to
    /// say.
    async fn announce_date_ranges(&mut self) -> std::result::Result<(), Gone> {
        let mut current = std::collections::HashMap::new();
        for range in &self.playlist.date_ranges {
            let said: String = range.iter().map(|(k, v)| format!("{k}={v};")).collect();
            let id = range
                .iter()
                .find(|(key, _)| key == "ID")
                .map_or_else(|| said.clone(), |(_, id)| id.clone());
            if self.date_ranges.get(&id) != Some(&said) {
                let mut list = TagList::new();
                for (key, value) in range {
                    list.set(
                        format!("hls-daterange/{key}"),
                        TagValue::String(value.clone()),
                    );
                }
                self.send(Item::Message(MessageKind::Tag { tags: list }))
                    .await?;
            }
            current.insert(id, said);
        }
        // Only what the playlist still lists is remembered, so this cannot
        // grow with the length of the stream.
        self.date_ranges = current;
        Ok(())
    }
}

/// The next piece of a segment's body; `None` at its end. A body that goes
/// quiet for `limit` is an error.
async fn body_chunk(response: &mut HttpResponse, limit: Duration) -> Result<Option<Bytes>> {
    match response.chunk_within(limit).await? {
        Some(BodyChunk::Data(bytes)) => Ok(Some(bytes)),
        Some(BodyChunk::End) => Ok(None),
        None => Err(Error::Element(format!("sent nothing for {limit:?}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elements::mux::{PesOptions, TsMux, TsMuxConfig, TsMuxStreamType, TsMuxTrack};
    use crate::elements::network::http::testserver::{Request, Response, TestServer, serve_with};
    use std::sync::Mutex;

    const VIDEO_PID: u16 = 256;
    const FRAMES_PER_SEGMENT: u64 = 10;
    const FPS: u64 = 25;

    /// Segment `index` of a continuous stream: ten 25 fps frames, the first
    /// a keyframe with the tables ahead of it — what `TsMuxElement` writes.
    /// `base_ms` moves its timestamps, for a segment from another timeline.
    fn ts_segment(mux: &mut TsMux, index: u64, base_ms: u64) -> Vec<u8> {
        let mut out = Vec::new();
        for frame in 0..FRAMES_PER_SEGMENT {
            let n = index * FRAMES_PER_SEGMENT + frame;
            let keyframe = frame == 0;
            let mut au = if keyframe {
                vec![0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1f, 0, 0, 0, 1, 0x65]
            } else {
                vec![0, 0, 0, 1, 0x41]
            };
            au.resize(300, (n % 251) as u8);
            let pts = ClockTime::from_millis(base_ms + n * 1000 / FPS);
            out.extend(
                mux.write_pes_with(
                    VIDEO_PID,
                    &au,
                    Some(pts),
                    None,
                    PesOptions {
                        random_access: keyframe,
                    },
                )
                .unwrap(),
            );
        }
        out
    }

    fn segments(count: u64) -> Vec<Vec<u8>> {
        let mut mux = TsMux::new(
            TsMuxConfig::new().add_track(TsMuxTrack::new(VIDEO_PID, TsMuxStreamType::H264).video()),
        );
        (0..count).map(|i| ts_segment(&mut mux, i, 1_000)).collect()
    }

    /// What a live origin is doing right now. Tests move it by hand.
    #[derive(Default)]
    struct Origin {
        segments: Vec<Vec<u8>>,
        /// The window: `[first, published)` is listed.
        first: usize,
        published: usize,
        ended: bool,
        /// Segments that sit behind `#EXT-X-DISCONTINUITY`.
        discontinuities: Vec<usize>,
        /// Segments that answer 404.
        missing: Vec<usize>,
        /// Segments whose body stalls after this many bytes.
        stalling: Vec<(usize, usize)>,
        /// Segments that take this long to answer.
        slow: Vec<(usize, Duration)>,
        /// Answer the playlist with this status instead, this many times.
        playlist_failures: (u16, u32),
        /// The statuses the next playlist requests get, in order; 200 is
        /// "serve it". Empty: serve.
        playlist_script: std::collections::VecDeque<u16>,
        /// With date-times, starting here (Unix seconds).
        date_time: Option<u64>,
        /// Extra lines for the head of the playlist.
        extra: String,
        /// How many segments past the last listed one are announced ahead
        /// (`#EXT-X-TWITCH-PREFETCH`), for as long as the stream is live.
        hints: usize,
        /// How long each segment says it is; one second unless set.
        extinf: Option<f64>,
        /// Windows `(first, published)` to answer the next playlist requests
        /// with instead of the current one: a cache that is behind.
        stale: std::collections::VecDeque<(usize, usize)>,
        /// What was asked for, in order.
        log: Vec<String>,
    }

    impl Origin {
        fn playlist(&self) -> String {
            self.render(self.first, self.published)
        }

        fn render(&self, first: usize, published: usize) -> String {
            let mut text = String::from("#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:1\n");
            text.push_str(&format!("#EXT-X-MEDIA-SEQUENCE:{first}\n"));
            text.push_str(&self.extra);
            for index in first..published {
                if self.discontinuities.contains(&index) {
                    text.push_str("#EXT-X-DISCONTINUITY\n");
                }
                if let Some(start) = self.date_time
                    && index == first
                {
                    let at = start + index as u64;
                    let (h, m, s) = (at / 3600 % 24, at / 60 % 60, at % 60);
                    text.push_str(&format!(
                        "#EXT-X-PROGRAM-DATE-TIME:1970-01-01T{h:02}:{m:02}:{s:02}.000Z\n"
                    ));
                }
                let extinf = self.extinf.unwrap_or(1.0);
                text.push_str(&format!("#EXTINF:{extinf:.3},\nseg/{index}.ts\n"));
            }
            if self.ended {
                text.push_str("#EXT-X-ENDLIST\n");
            } else {
                for index in published..(published + self.hints).min(self.segments.len()) {
                    text.push_str(&format!("#EXT-X-TWITCH-PREFETCH:seg/{index}.ts\n"));
                }
            }
            text
        }
    }

    /// Serve `origin` at `/live/playlist.m3u8` and `/live/seg/N.ts`.
    fn serve_origin(origin: Arc<Mutex<Origin>>) -> TestServer {
        serve_with(move |request: &Request| {
            let (response, delay) = answer(&mut origin.lock().unwrap(), request);
            // Slept outside the lock: a slow segment must not hold up the
            // playlist request that arrives while it is being slow.
            if let Some(delay) = delay {
                std::thread::sleep(delay);
            }
            response
        })
    }

    fn answer(origin: &mut Origin, request: &Request) -> (Response, Option<Duration>) {
        origin.log.push(request.path.clone());
        let path = request.path.split('?').next().unwrap_or_default();
        if path == "/live/playlist.m3u8" {
            if origin.playlist_failures.1 > 0 {
                origin.playlist_failures.1 -= 1;
                return (Response::status(origin.playlist_failures.0, "no"), None);
            }
            if let Some(status) = origin.playlist_script.pop_front()
                && status != 200
            {
                return (Response::status(status, "no"), None);
            }
            let text = match origin.stale.pop_front() {
                Some((first, published)) => origin.render(first, published),
                None => origin.playlist(),
            };
            let response =
                Response::ok(text).header("Content-Type", "application/vnd.apple.mpegurl");
            return (response, None);
        }
        let index = path
            .strip_prefix("/live/seg/")
            .and_then(|name| name.strip_suffix(".ts"))
            .and_then(|n| n.parse::<usize>().ok());
        match index {
            Some(index) if origin.missing.contains(&index) => (Response::not_found(), None),
            Some(index) if index < origin.segments.len() => {
                let response = Response::ok(origin.segments[index].clone());
                let response = match origin.stalling.iter().find(|(i, _)| *i == index) {
                    Some((_, sent)) => response.stalling_after(*sent),
                    None => response,
                };
                let delay = origin
                    .slow
                    .iter()
                    .find(|(i, _)| *i == index)
                    .map(|(_, d)| *d);
                (response, delay)
            }
            _ => (Response::not_found(), None),
        }
    }

    fn origin(count: u64, published: usize) -> Arc<Mutex<Origin>> {
        Arc::new(Mutex::new(Origin {
            segments: segments(count),
            published,
            ..Default::default()
        }))
    }

    fn config() -> HlsSrcConfig {
        HlsSrcConfig::default()
            .with_reload_interval(Duration::from_millis(60))
            .with_timeout(Duration::from_secs(5))
    }

    async fn open(server: &TestServer, config: HlsSrcConfig) -> HlsSrc {
        HlsSrc::open(format!("http://{}/live/playlist.m3u8", server.addr), config)
            .await
            .expect("the source opens")
    }

    /// What the source emitted: the bytes, and the byte offset of every
    /// buffer that was flagged `DISCONT`.
    #[derive(Default)]
    struct Played {
        bytes: Vec<u8>,
        disconts: Vec<usize>,
        messages: Vec<MessageKind>,
        error: Option<String>,
        ended: bool,
    }

    /// Run `produce` until the stream ends, errors, or `done` says enough.
    async fn play(src: &mut HlsSrc, played: &mut Played, done: impl Fn(&Played) -> bool) {
        let (mut bus, handle) = crate::pipeline::bus::Bus::new();
        let deadline = Instant::now() + Duration::from_secs(20);
        while !done(played) {
            assert!(
                Instant::now() < deadline,
                "the stream stopped making progress"
            );
            let mut ctx = ProduceContext::without_buffer();
            ctx.set_bus(handle.clone());
            match src.produce(&mut ctx).await {
                Ok(ProduceResult::OwnBuffer(buffer)) => {
                    if buffer.metadata().is_discont() {
                        played.disconts.push(played.bytes.len());
                    }
                    assert_eq!(buffer.metadata().pts, ClockTime::NONE);
                    played.bytes.extend_from_slice(buffer.as_bytes());
                }
                Ok(ProduceResult::WouldBlock) => {}
                Ok(ProduceResult::Eos) => {
                    played.ended = true;
                    break;
                }
                Ok(other) => panic!("unexpected {other:?}"),
                Err(e) => {
                    played.error = Some(e.to_string());
                    break;
                }
            }
            while let Some(message) = bus.poll() {
                played.messages.push(message.kind);
            }
        }
        while let Some(message) = bus.poll() {
            played.messages.push(message.kind);
        }
    }

    fn warnings(played: &Played) -> Vec<&str> {
        played
            .messages
            .iter()
            .filter_map(|m| match m {
                MessageKind::Warning { warning, .. } => Some(warning.as_str()),
                _ => None,
            })
            .collect()
    }

    /// Which segments were asked for, sorted. Not in the order asked: two
    /// downloads are in flight at once, and which request reaches the
    /// server first is the network's business. The order that matters —
    /// the order the bytes come out in — is what `played.bytes` shows.
    fn segment_requests(origin: &Mutex<Origin>) -> Vec<usize> {
        let mut asked: Vec<usize> = origin
            .lock()
            .unwrap()
            .log
            .iter()
            .filter_map(|p| {
                p.strip_prefix("/live/seg/")?
                    .strip_suffix(".ts")?
                    .parse()
                    .ok()
            })
            .collect();
        asked.sort_unstable();
        asked
    }

    /// On demand: every segment, in order, as one continuous byte stream,
    /// and then the end.
    #[tokio::test]
    async fn an_on_demand_playlist_plays_from_the_start_to_the_end() {
        let origin = origin(5, 5);
        origin.lock().unwrap().ended = true;
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config()).await;
        assert!(!src.is_live());
        assert!(src.is_seekable());
        let duration = src.query_duration().expect("on demand has a duration");
        assert_eq!(duration.format, SegmentFormat::Time);
        assert_eq!(duration.duration, Some(5_000_000_000));

        let mut played = Played::default();
        play(&mut src, &mut played, |_| false).await;
        assert!(played.ended);
        assert_eq!(played.bytes, origin.lock().unwrap().segments.concat());
        assert!(played.disconts.is_empty(), "one timeline, no breaks");
        assert_eq!(segment_requests(&origin), [0, 1, 2, 3, 4]);

        let stats = src.control();
        assert_eq!(stats.segments_fetched(), 5);
        assert_eq!(stats.bytes(), played.bytes.len() as u64);
        assert_eq!(stats.media_sequence(), Some(4));
        assert_eq!(stats.reloads(), 0, "a finished playlist is not reloaded");
    }

    /// Live: join three segments back from the end, follow the playlist as
    /// it grows, and end when it says it has.
    #[tokio::test]
    async fn a_live_playlist_is_joined_near_its_edge_and_followed() {
        let origin = origin(12, 6);
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config()).await;
        assert!(src.is_live());
        assert_eq!(src.query_duration(), None, "live has no duration to claim");

        // What is listed now: 0..6. Joined at 3.
        let all = origin.lock().unwrap().segments.clone();
        let through = |n: usize| all[3..n].concat().len();
        let mut played = Played::default();
        play(&mut src, &mut played, |p| p.bytes.len() >= through(6)).await;
        assert_eq!(
            segment_requests(&origin),
            [3, 4, 5],
            "the live edge is three back"
        );

        // Nothing new: the source waits, reloading, without ending.
        let reloads = src.control().reloads();
        play(&mut src, &mut played, |_| src_reloads(&origin) >= 5).await;
        assert!(!played.ended && played.error.is_none());
        assert!(src.control().reloads() > reloads);
        assert_eq!(played.bytes.len(), through(6));

        // The origin publishes two more, sliding its window.
        {
            let mut origin = origin.lock().unwrap();
            origin.published = 8;
            origin.first = 2;
        }
        play(&mut src, &mut played, |p| p.bytes.len() >= through(8)).await;
        assert_eq!(segment_requests(&origin), [3, 4, 5, 6, 7]);

        // And then ends.
        {
            let mut origin = origin.lock().unwrap();
            origin.published = 9;
            origin.ended = true;
        }
        play(&mut src, &mut played, |_| false).await;
        assert!(played.ended, "ENDLIST on a live playlist ends the stream");
        assert_eq!(played.bytes, all[3..9].concat());
        assert!(played.disconts.is_empty());
        assert!(warnings(&played).is_empty(), "{:?}", warnings(&played));
    }

    /// A playlist still being written, played as the recording it is: from
    /// its first segment, and then on as it grows.
    #[tokio::test]
    async fn a_growing_playlist_can_be_played_from_its_beginning() {
        let origin = origin(8, 6);
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config().with_start(HlsStart::Beginning)).await;
        assert!(src.is_live(), "it has not ended");
        let all = origin.lock().unwrap().segments.clone();

        let mut played = Played::default();
        play(&mut src, &mut played, |p| {
            p.bytes.len() >= all[..6].concat().len()
        })
        .await;
        assert_eq!(
            segment_requests(&origin),
            [0, 1, 2, 3, 4, 5],
            "from the first"
        );
        {
            let mut origin = origin.lock().unwrap();
            origin.published = 8;
            origin.ended = true;
        }
        play(&mut src, &mut played, |_| false).await;
        assert!(played.ended);
        assert_eq!(played.bytes, all.concat());
        assert!(played.disconts.is_empty());
    }

    /// Playlist requests seen so far, less the one that opened the source.
    fn src_reloads(origin: &Mutex<Origin>) -> usize {
        origin
            .lock()
            .unwrap()
            .log
            .iter()
            .filter(|p| p.ends_with("playlist.m3u8"))
            .count()
            .saturating_sub(1)
    }

    /// The reload rule: a segment's duration after a load that brought
    /// something, half the target after one that did not.
    #[test]
    fn the_reload_delay_follows_the_segments_not_the_target() {
        let playlist = |target: f64, durations: &[f64]| {
            let mut text = format!("#EXTM3U\n#EXT-X-TARGETDURATION:{target}\n");
            for (i, d) in durations.iter().enumerate() {
                text.push_str(&format!("#EXTINF:{d},\n{i}.ts\n"));
            }
            match m3u8::parse(&text).unwrap() {
                Playlist::Media(playlist) => playlist,
                _ => unreachable!(),
            }
        };
        let secs = Duration::from_secs_f64;

        // What a live service looks like: 2 s segments under a 6 s target.
        let live = playlist(6.0, &[2.0, 2.0, 2.0]);
        assert_eq!(reload_delay(&live, None, true), secs(2.0), "one segment");
        assert_eq!(
            reload_delay(&live, None, false),
            secs(3.0),
            "half the target"
        );

        // The last segment is the one that counts; it is bounded by the
        // target above and by half a second below.
        assert_eq!(
            reload_delay(&playlist(6.0, &[2.0, 4.0]), None, true),
            secs(4.0)
        );
        assert_eq!(reload_delay(&playlist(6.0, &[9.0]), None, true), secs(6.0));
        assert_eq!(reload_delay(&playlist(6.0, &[0.04]), None, true), secs(0.5));
        assert_eq!(reload_delay(&playlist(6.0, &[]), None, true), secs(6.0));

        // An interval set by hand replaces both.
        let forced = Some(secs(1.0));
        assert_eq!(reload_delay(&live, forced, true), secs(1.0));
        assert_eq!(reload_delay(&live, forced, false), secs(0.5));
    }

    /// And the loop keeps to it. The bounds are wide on purpose — this runs
    /// beside two thousand other tests — and still tell the two rules
    /// apart: one full interval then four halves is 1.2 s, five full
    /// intervals would be 2 s.
    #[tokio::test]
    async fn an_unchanged_playlist_is_reloaded_twice_as_often() {
        let origin = origin(6, 4);
        let server = serve_origin(origin.clone());
        let config = config().with_reload_interval(Duration::from_millis(400));
        let started = Instant::now();
        let mut src = open(&server, config).await;

        let mut played = Played::default();
        play(&mut src, &mut played, |_| src_reloads(&origin) >= 5).await;
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_millis(1150) && elapsed < Duration::from_millis(1800),
            "five reloads of an unchanged playlist took {elapsed:?}"
        );
    }

    /// The wait is counted from when the playlist was loaded, not from when
    /// its segments finished downloading: a slow download must not push the
    /// next reload back, or every cycle runs long by a download time and
    /// the source drifts away from the live edge.
    #[tokio::test]
    async fn the_reload_is_timed_from_the_load_not_from_the_download() {
        let origin = origin(6, 4);
        // Segment 3 takes most of the reload interval to arrive.
        origin.lock().unwrap().slow = vec![(3, Duration::from_millis(300))];
        let server = serve_origin(origin.clone());
        let config = config().with_reload_interval(Duration::from_millis(400));
        let started = Instant::now();
        let mut src = open(&server, config).await;

        let mut played = Played::default();
        play(&mut src, &mut played, |_| src_reloads(&origin) >= 1).await;
        let elapsed = started.elapsed();
        // 400 ms after the load. Counted from the end of the download it
        // would be 700.
        assert!(
            elapsed >= Duration::from_millis(390) && elapsed < Duration::from_millis(650),
            "the first reload came {elapsed:?} after the load"
        );
    }

    /// A cache serving a copy a moment older than the last lists less than
    /// has already been played. That is not the stream starting over, and
    /// the segments it lists are not played again.
    #[tokio::test]
    async fn a_stale_playlist_is_not_a_restart() {
        let origin = origin(10, 6);
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config()).await;
        let all = origin.lock().unwrap().segments.clone();

        let mut played = Played::default();
        play(&mut src, &mut played, |p| {
            p.bytes.len() >= all[3..6].concat().len()
        })
        .await;
        {
            let mut origin = origin.lock().unwrap();
            origin.stale = [(0, 4), (0, 5)].into();
            origin.published = 8;
            origin.ended = true;
        }
        play(&mut src, &mut played, |_| false).await;
        assert!(played.ended);
        assert_eq!(played.bytes, all[3..8].concat(), "nothing played twice");
        assert!(played.disconts.is_empty());
        assert!(warnings(&played).is_empty(), "{:?}", warnings(&played));
        assert_eq!(segment_requests(&origin), [3, 4, 5, 6, 7]);
    }

    /// A playlist that goes on listing less than was played has started
    /// over: what it lists now is a new stream, taken from its start.
    #[tokio::test]
    async fn a_playlist_that_starts_over_is_followed() {
        let origin = origin(10, 8);
        origin.lock().unwrap().first = 4;
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config()).await;
        let all = origin.lock().unwrap().segments.clone();

        let mut played = Played::default();
        let before = all[5..8].concat().len();
        play(&mut src, &mut played, |p| p.bytes.len() >= before).await;
        {
            let mut origin = origin.lock().unwrap();
            origin.first = 0;
            origin.published = 2;
            origin.ended = true;
        }
        play(&mut src, &mut played, |_| false).await;
        assert!(played.ended);
        assert_eq!(
            played.bytes,
            [all[5..8].concat(), all[0..2].concat()].concat()
        );
        assert_eq!(played.disconts, [before], "a new stream is a discontinuity");
        assert!(warnings(&played).iter().any(|w| w.contains("restarted")));
    }

    /// Durations that are not durations do not stop the client. `inf` and
    /// `NaN` are valid floats and were, until checked, a panic in the
    /// download task the first time one reached a `Duration` — a remote
    /// playlist ending the stream, and ending it as a clean EOS.
    #[tokio::test]
    async fn a_playlist_with_nonsense_durations_still_plays() {
        for nonsense in [f64::INFINITY, f64::NAN] {
            let origin = origin(6, 4);
            origin.lock().unwrap().extinf = Some(nonsense);
            let server = serve_origin(origin.clone());
            // No override: the reload interval is the playlist's own, which
            // is where the nonsense has to be survived.
            let config = HlsSrcConfig::default().with_timeout(Duration::from_secs(5));
            let mut src = open(&server, config).await;
            let all = origin.lock().unwrap().segments.clone();

            let mut played = Played::default();
            play(&mut src, &mut played, |p| {
                p.bytes.len() >= all[1..4].concat().len()
            })
            .await;
            {
                let mut origin = origin.lock().unwrap();
                origin.published = 6;
                origin.ended = true;
            }
            play(&mut src, &mut played, |_| false).await;
            assert!(played.ended && played.error.is_none(), "{:?}", played.error);
            assert_eq!(played.bytes, all[1..6].concat());
        }
    }

    /// A refusal that a fresh address does not cure is not retried flat
    /// out. The first fresh address is tried at once; from the second
    /// refusal on there is a wait, like any other failure — or a server
    /// that keeps saying no is asked, and the refresher with it, as fast as
    /// the network will go.
    #[tokio::test]
    async fn a_fresh_url_that_is_refused_too_backs_off() {
        let origin = origin(8, 4);
        let server = serve_origin(origin.clone());
        let asked = Arc::new(Mutex::new(Vec::<Instant>::new()));
        let fresh = format!("http://{}/live/playlist.m3u8?token=fresh", server.addr);
        let refresher: UrlRefresher = {
            let (asked, fresh) = (asked.clone(), fresh.clone());
            Arc::new(move || {
                asked.lock().unwrap().push(Instant::now());
                let fresh = fresh.clone();
                Box::pin(async move { Ok(fresh) })
            })
        };
        let mut src = open(&server, config().with_url_refresher(refresher)).await;
        let all = origin.lock().unwrap().segments.clone();

        let mut played = Played::default();
        play(&mut src, &mut played, |p| {
            p.bytes.len() >= all[1..4].concat().len()
        })
        .await;
        {
            let mut origin = origin.lock().unwrap();
            // The reload is refused; the fresh address answers when it is
            // looked at, and is refused in its turn when it is used; the
            // second fresh address is looked at, and then let in.
            origin.playlist_script = [403, 200, 403, 200].into();
            origin.published = 6;
            origin.ended = true;
        }
        play(&mut src, &mut played, |_| false).await;
        assert!(played.ended && played.error.is_none(), "{:?}", played.error);
        assert_eq!(played.bytes, all[1..6].concat());

        let asked = asked.lock().unwrap();
        assert_eq!(asked.len(), 2, "asked again when the first did not help");
        assert!(
            asked[1] - asked[0] >= Duration::from_millis(100),
            "the second came {:?} after the first",
            asked[1] - asked[0]
        );
    }

    /// A download task that dies is an error, not the end of the stream.
    /// A pipeline that reaches EOS finalises what it was writing; one whose
    /// source broke must not.
    #[tokio::test]
    async fn a_download_task_that_dies_is_an_error_not_an_ending() {
        let origin = origin(6, 4);
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config()).await;
        let mut played = Played::default();
        play(&mut src, &mut played, |p| !p.bytes.is_empty()).await;

        // Stand-in for a panic: the task goes away without a word.
        src.task.abort();
        play(&mut src, &mut played, |_| false).await;
        assert!(!played.ended, "not an end of stream");
        let error = played.error.expect("an error");
        assert!(error.contains("download task stopped"), "{error}");
    }

    /// One way to write a selection, wherever it is typed.
    #[test]
    fn a_selection_is_read_from_text_one_way() {
        let read = |text: &str| text.parse::<VariantSelect>().unwrap();
        assert_eq!(read("best"), VariantSelect::Best);
        assert_eq!(read(" Lowest "), VariantSelect::Lowest);
        // A number is a height, with or without its `p`.
        assert_eq!(read("720"), VariantSelect::MaxHeight(720));
        assert_eq!(read("720p"), VariantSelect::MaxHeight(720));
        // A bandwidth says its unit.
        assert_eq!(read("3000k"), VariantSelect::MaxBandwidth(3_000_000));
        assert_eq!(read("3m"), VariantSelect::MaxBandwidth(3_000_000));
        assert_eq!(read("2500000bps"), VariantSelect::MaxBandwidth(2_500_000));
        assert_eq!(read("800kbps"), VariantSelect::MaxBandwidth(800_000));
        // Everything else is a name — including one that starts like a height.
        assert_eq!(read("720p60"), VariantSelect::Named("720p60".into()));
        assert_eq!(
            read("audio_only"),
            VariantSelect::Named("audio_only".into())
        );
        assert_eq!(
            read("1080p60 (source)"),
            VariantSelect::Named("1080p60 (source)".into())
        );
        // A number too large to be a rate is not silently something else.
        assert_eq!(
            read("99999999999999999999m"),
            VariantSelect::Named("99999999999999999999m".into())
        );
    }

    /// A date range is posted once, however often the playlist repeats it —
    /// and again when it says something new.
    #[tokio::test]
    async fn a_date_range_is_posted_once_until_it_changes() {
        const RANGE: &str = "#EXT-X-DATERANGE:ID=\"ad-1\",CLASS=\"stitched-ad\",\
                             START-DATE=\"2026-01-01T00:00:00.000Z\"";
        let origin = origin(6, 4);
        origin.lock().unwrap().extra = format!("{RANGE}\n");
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config()).await;
        let ranges = |played: &Played| {
            played
                .messages
                .iter()
                .filter(|m| matches!(m, MessageKind::Tag { .. }))
                .count()
        };

        let mut played = Played::default();
        play(&mut src, &mut played, |_| src_reloads(&origin) >= 4).await;
        assert_eq!(ranges(&played), 1, "four reloads, one announcement");

        origin.lock().unwrap().extra = format!("{RANGE},END-DATE=\"2026-01-01T00:00:30.000Z\"\n");
        let seen = src_reloads(&origin);
        play(&mut src, &mut played, |_| src_reloads(&origin) >= seen + 3).await;
        assert_eq!(ranges(&played), 2, "it gained an end date");
        let last = played
            .messages
            .iter()
            .rev()
            .find_map(|m| match m {
                MessageKind::Tag { tags } => Some(tags),
                _ => None,
            })
            .unwrap();
        assert!(last.get_string("hls-daterange/END-DATE").is_some());
    }

    /// `Auto` without a `DEFAULT=YES`: the first `AUTOSELECT=YES`, else the
    /// first with a playlist of its own — never a playlist-less entry ahead
    /// of one that has a playlist (#397's review: that played silent).
    #[test]
    fn auto_takes_autoselect_then_the_first_with_a_playlist() {
        let choose = |media: &str| {
            let text = format!(
                "#EXTM3U\n{media}\
                 #EXT-X-STREAM-INF:BANDWIDTH=2000000,CODECS=\"avc1.4D401F,mp4a.40.2\",AUDIO=\"aac\"\n\
                 video.m3u8\n"
            );
            let Playlist::Master(master) = m3u8::parse(&text).unwrap() else {
                unreachable!()
            };
            let (rendition, _) = audio_rendition(&master, &master.variants[0], &AudioSelect::Auto);
            rendition.map(|r| r.name.clone())
        };
        let entry = |name: &str, extra: &str| {
            format!("#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"aac\",NAME=\"{name}\"{extra}\n")
        };
        let uri = |name: &str| format!(",URI=\"{name}.m3u8\"");

        let listed = [
            entry("Muxed", ""),
            entry("Commentary", &uri("c")),
            entry("Main", &format!(",AUTOSELECT=YES{}", uri("m"))),
        ]
        .concat();
        assert_eq!(choose(&listed).as_deref(), Some("Main"));

        let listed = [entry("Muxed", ""), entry("Commentary", &uri("c"))].concat();
        assert_eq!(choose(&listed).as_deref(), Some("Commentary"));

        // A default with no playlist means the sound is the variant's own.
        let listed = [
            entry("Muxed", ",DEFAULT=YES"),
            entry("Commentary", &uri("c")),
        ]
        .concat();
        assert_eq!(choose(&listed), None);
    }

    /// Which rendition plays beside a variant, and what is said when the one
    /// asked for is not there.
    #[test]
    fn an_audio_rendition_is_chosen_from_the_variants_group() {
        let text = "#EXTM3U\n\
            #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"aac\",NAME=\"English\",LANGUAGE=\"en-US\",URI=\"audio/en.m3u8\"\n\
            #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"aac\",NAME=\"Deutsch\",LANGUAGE=\"de\",DEFAULT=YES,URI=\"audio/de.m3u8\"\n\
            #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"other\",NAME=\"Elsewhere\",URI=\"audio/x.m3u8\"\n\
            #EXT-X-STREAM-INF:BANDWIDTH=2000000,CODECS=\"avc1.4D401F,mp4a.40.2\",AUDIO=\"aac\"\n\
            video.m3u8\n";
        let Playlist::Master(apart) = m3u8::parse(text).unwrap() else {
            unreachable!()
        };
        let variant = &apart.variants[0];
        let pick = |select: AudioSelect| {
            let (rendition, notice) = audio_rendition(&apart, variant, &select);
            (rendition.map(|r| r.name.clone()), notice)
        };
        assert_eq!(pick(AudioSelect::Auto), (Some("Deutsch".into()), None));
        assert_eq!(
            pick(AudioSelect::Language("en".into())).0.as_deref(),
            Some("English")
        );
        assert_eq!(
            pick(AudioSelect::Named("English".into())).0.as_deref(),
            Some("English")
        );
        let (off, notice) = pick(AudioSelect::Off);
        assert_eq!(off, None);
        let notice = notice.expect("a silent variant is said to be");
        assert!(
            notice.contains("\"Deutsch\"") && notice.contains("no sound"),
            "{notice}"
        );
        // Another group's rendition is not this variant's.
        let (fallback, notice) = pick(AudioSelect::Named("Elsewhere".into()));
        assert_eq!(fallback.as_deref(), Some("Deutsch"));
        let notice = notice.expect("said");
        assert!(
            notice.contains("Elsewhere") && notice.contains("English"),
            "{notice}"
        );

        // Muxed audio — a group with no URI, or no group at all — is the
        // ordinary case: nothing to fetch, nothing to say.
        let together = master();
        assert_eq!(pick_for(&together), (None, None));
    }

    fn pick_for(master: &MasterPlaylist) -> (Option<String>, Option<String>) {
        let (rendition, notice) = audio_rendition(master, &master.variants[0], &AudioSelect::Auto);
        (rendition.map(|r| r.name.clone()), notice)
    }

    #[test]
    fn an_audio_selection_is_read_from_text() {
        let read = |text: &str| text.parse::<AudioSelect>().unwrap();
        assert_eq!(read("auto"), AudioSelect::Auto);
        assert_eq!(read("OFF"), AudioSelect::Off);
        assert_eq!(read("none"), AudioSelect::Off);
        assert_eq!(read("en"), AudioSelect::Language("en".into()));
        assert_eq!(read("pt-BR"), AudioSelect::Language("pt-BR".into()));
        assert_eq!(read("deu"), AudioSelect::Language("deu".into()));
        assert_eq!(read("Default"), AudioSelect::Named("Default".into()));
        assert_eq!(
            read("English (AD)"),
            AudioSelect::Named("English (AD)".into())
        );
    }

    /// `#EXT-X-DISCONTINUITY` reaches the pipeline as `DISCONT` on the first
    /// buffer of the segment behind it — and nowhere else.
    #[tokio::test]
    async fn a_discontinuity_flags_the_first_buffer_of_its_segment() {
        let origin = origin(5, 5);
        {
            let mut origin = origin.lock().unwrap();
            origin.ended = true;
            origin.discontinuities = vec![2, 4];
        }
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config().with_chunk_size(1024)).await;

        let mut played = Played::default();
        play(&mut src, &mut played, |_| false).await;
        let all = origin.lock().unwrap().segments.clone();
        assert_eq!(played.bytes, all.concat());
        assert_eq!(
            played.disconts,
            [all[..2].concat().len(), all[..4].concat().len()],
            "flagged exactly at the first byte of segments 2 and 4"
        );
        assert_eq!(src.control().discontinuities(), 2);
    }

    /// The window slid past where the source was reading. The segments in
    /// between are gone: take up at the oldest still listed, and say so.
    #[tokio::test]
    async fn falling_behind_the_window_resumes_at_its_start() {
        let origin = origin(20, 6);
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config()).await;
        let all = origin.lock().unwrap().segments.clone();

        let mut played = Played::default();
        let first = all[3..6].concat().len();
        play(&mut src, &mut played, |p| p.bytes.len() >= first).await;

        // The origin races ahead: 6..12 are published and gone before the
        // source reloads. It next expects 6; the window starts at 12.
        {
            let mut origin = origin.lock().unwrap();
            origin.first = 12;
            origin.published = 15;
            origin.ended = true;
        }
        play(&mut src, &mut played, |_| false).await;
        assert!(played.ended);
        assert_eq!(
            played.bytes,
            [all[3..6].concat(), all[12..15].concat()].concat()
        );
        assert_eq!(played.disconts, [first], "the jump is a discontinuity");
        assert_eq!(src.control().segments_skipped(), 6);
        assert!(
            warnings(&played).iter().any(|w| w.contains("fell behind")),
            "{:?}",
            warnings(&played)
        );
    }

    /// The same fall, with the other policy: a viewer is taken to the live
    /// edge, not to the back of the window.
    #[tokio::test]
    async fn falling_behind_can_rejoin_at_the_live_edge() {
        let origin = origin(20, 6);
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config().with_rejoin(HlsRejoin::LiveEdge)).await;
        let all = origin.lock().unwrap().segments.clone();

        let mut played = Played::default();
        let first = all[3..6].concat().len();
        play(&mut src, &mut played, |p| p.bytes.len() >= first).await;
        {
            let mut origin = origin.lock().unwrap();
            origin.first = 8;
            origin.published = 15;
            origin.ended = true;
        }
        play(&mut src, &mut played, |_| false).await;
        assert!(played.ended);
        // The window is 8..15; three back from its end is 12.
        assert_eq!(
            played.bytes,
            [all[3..6].concat(), all[12..15].concat()].concat()
        );
        assert_eq!(played.disconts, [first]);
        assert_eq!(src.control().segments_skipped(), 6);
        assert!(
            warnings(&played)
                .iter()
                .any(|w| w.contains("the live edge")),
            "{:?}",
            warnings(&played)
        );
    }

    /// A source nobody read from for longer than its playlist lasts — a
    /// paused pipeline — does not go on to ask for what that playlist
    /// listed. It reads the playlist again, finds the window gone, and takes
    /// up in the new one: one warning, and not a 404 for every segment the
    /// origin threw away in the meantime.
    #[tokio::test]
    async fn a_playlist_gone_stale_while_nobody_read_is_reloaded_first() {
        let origin = origin(30, 12);
        origin.lock().unwrap().extinf = Some(0.1);
        let server = serve_origin(origin.clone());
        let config = config().with_start(HlsStart::Beginning);
        let mut src = open(&server, config).await;
        let all = origin.lock().unwrap().segments.clone();

        // Nothing reads. The hand-off fills, and the source stops asking.
        let deadline = Instant::now() + Duration::from_secs(10);
        while segment_requests(&origin).len() < 4 {
            assert!(Instant::now() < deadline, "the source never started");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        // Meanwhile the broadcast moves on, and what was listed is gone.
        {
            let mut origin = origin.lock().unwrap();
            origin.missing = (0..20).collect();
            origin.first = 20;
            origin.published = 26;
            origin.ended = true;
        }
        // Longer than the twelve tenths of a second the playlist covered.
        tokio::time::sleep(Duration::from_millis(1500)).await;
        let started = segment_requests(&origin);
        assert_eq!(
            started,
            [0, 1, 2, 3],
            "one ahead of the hand-off, and no more"
        );

        let mut played = Played::default();
        play(&mut src, &mut played, |_| false).await;
        assert!(played.ended && played.error.is_none(), "{:?}", played.error);
        assert_eq!(
            segment_requests(&origin),
            [0, 1, 2, 3, 20, 21, 22, 23, 24, 25],
            "nothing between was asked for"
        );
        assert_eq!(
            played.bytes,
            [all[0..4].concat(), all[20..26].concat()].concat()
        );
        let said = warnings(&played);
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].contains("fell behind"), "{said:?}");
        assert_eq!(src.control().segments_retried(), 0);
    }

    /// A segment that cannot be fetched. Live: skip it and carry on, flagged.
    #[tokio::test]
    async fn a_missing_segment_is_skipped_on_a_live_stream() {
        let origin = origin(8, 6);
        origin.lock().unwrap().missing = vec![4];
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config().with_segment_retries(2)).await;
        let all = origin.lock().unwrap().segments.clone();

        {
            let mut origin = origin.lock().unwrap();
            origin.published = 7;
            origin.ended = true;
        }
        let mut played = Played::default();
        play(&mut src, &mut played, |_| false).await;
        assert!(played.ended, "one bad segment does not end a live stream");
        assert_eq!(
            played.bytes,
            [&all[3][..], &all[5][..], &all[6][..]].concat()
        );
        assert_eq!(
            played.disconts,
            [all[3].len()],
            "the gap is a discontinuity"
        );

        let stats = src.control();
        assert_eq!(stats.segments_skipped(), 1);
        assert_eq!(stats.segments_retried(), 2, "tried three times in all");
        assert_eq!(
            segment_requests(&origin),
            [3, 4, 4, 4, 5, 6],
            "three tries at 4"
        );
        assert!(warnings(&played).iter().any(|w| w.contains("404")));
    }

    /// On demand a hole is a wrong file: the same failure is fatal.
    #[tokio::test]
    async fn a_missing_segment_fails_an_on_demand_stream() {
        let origin = origin(5, 5);
        {
            let mut origin = origin.lock().unwrap();
            origin.ended = true;
            origin.missing = vec![2];
        }
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config().with_segment_retries(0)).await;

        let mut played = Played::default();
        play(&mut src, &mut played, |_| false).await;
        let error = played.error.expect("the stream fails");
        assert!(
            error.contains("segment 2") && error.contains("404"),
            "{error}"
        );
        let all = origin.lock().unwrap().segments.clone();
        assert_eq!(
            played.bytes,
            all[..2].concat(),
            "what came before it is intact"
        );
    }

    /// A segment whose body stops arriving. What was received is kept, the
    /// rest is given up on after the timeout, and the next segment starts
    /// discontinuous.
    #[tokio::test]
    async fn a_segment_that_stalls_is_abandoned_not_waited_for() {
        let origin = origin(6, 6);
        {
            let mut origin = origin.lock().unwrap();
            origin.stalling = vec![(4, 188 * 3)];
        }
        let server = serve_origin(origin.clone());
        let config = config().with_timeout(Duration::from_millis(300));
        let mut src = open(&server, config).await;
        let all = origin.lock().unwrap().segments.clone();
        origin.lock().unwrap().ended = true;

        let started = Instant::now();
        let mut played = Played::default();
        play(&mut src, &mut played, |_| false).await;
        assert!(played.ended);
        assert!(started.elapsed() < Duration::from_secs(5));
        let head = [&all[3][..], &all[4][..188 * 3]].concat();
        assert_eq!(played.bytes, [&head[..], &all[5][..]].concat());
        assert_eq!(played.disconts, [head.len()]);
        assert!(warnings(&played).iter().any(|w| w.contains("sent nothing")));
    }

    /// The playlist stops answering for a while. That is not the end of a
    /// live stream: back off, keep asking, carry on when it returns.
    #[tokio::test]
    async fn a_failing_playlist_reload_is_retried() {
        let origin = origin(8, 4);
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config()).await;
        let all = origin.lock().unwrap().segments.clone();

        let mut played = Played::default();
        play(&mut src, &mut played, |p| {
            p.bytes.len() >= all[1..4].concat().len()
        })
        .await;
        {
            let mut origin = origin.lock().unwrap();
            origin.playlist_failures = (500, 2);
            origin.published = 6;
            origin.ended = true;
        }
        play(&mut src, &mut played, |_| false).await;
        assert!(played.ended && played.error.is_none());
        assert_eq!(played.bytes, all[1..6].concat());
        assert!(
            warnings(&played)
                .iter()
                .any(|w| w.contains("reload failed"))
        );
    }

    /// A live playlist that stops growing ends the stream only when asked
    /// to — and then cleanly, with the reason on the bus.
    #[tokio::test]
    async fn a_stream_timeout_ends_a_playlist_that_stopped_growing() {
        let origin = origin(4, 4);
        let server = serve_origin(origin.clone());
        let config = config().with_stream_timeout(Duration::from_millis(400));
        let mut src = open(&server, config).await;

        let started = Instant::now();
        let mut played = Played::default();
        play(&mut src, &mut played, |_| false).await;
        assert!(played.ended && played.error.is_none(), "{:?}", played.error);
        assert!(started.elapsed() >= Duration::from_millis(400));
        assert!(
            warnings(&played)
                .iter()
                .any(|w| w.contains("no new segment"))
        );
    }

    /// A signed URL expires mid-session: the reload is refused, the
    /// application is asked for a fresh URL, and playback carries on.
    #[tokio::test]
    async fn a_refused_reload_asks_for_a_fresh_url() {
        let origin = origin(8, 4);
        let server = serve_origin(origin.clone());
        let asked = Arc::new(AtomicU64::new(0));
        let fresh = format!("http://{}/live/playlist.m3u8?token=fresh", server.addr);
        let refresher: UrlRefresher = {
            let (asked, fresh) = (asked.clone(), fresh.clone());
            Arc::new(move || {
                asked.fetch_add(1, Ordering::SeqCst);
                let fresh = fresh.clone();
                Box::pin(async move { Ok(fresh) })
            })
        };
        let mut src = open(&server, config().with_url_refresher(refresher)).await;
        let all = origin.lock().unwrap().segments.clone();

        let mut played = Played::default();
        play(&mut src, &mut played, |p| {
            p.bytes.len() >= all[1..4].concat().len()
        })
        .await;
        {
            let mut origin = origin.lock().unwrap();
            // The next reload is refused once; the refreshed URL then works.
            origin.playlist_failures = (403, 1);
            origin.published = 6;
            origin.ended = true;
        }
        play(&mut src, &mut played, |_| false).await;
        assert!(played.ended && played.error.is_none(), "{:?}", played.error);
        assert_eq!(played.bytes, all[1..6].concat());
        assert_eq!(asked.load(Ordering::SeqCst), 1);
        assert!(
            origin
                .lock()
                .unwrap()
                .log
                .iter()
                .any(|p| p.contains("token=fresh")),
            "the fresh URL is the one in use"
        );
    }

    /// Date-times give the latency into the pipeline; date ranges go to the
    /// bus for the application to read.
    #[tokio::test]
    async fn date_times_and_date_ranges_are_reported() {
        let origin = origin(4, 4);
        {
            let mut origin = origin.lock().unwrap();
            origin.ended = true;
            origin.date_time = Some(3600);
            origin.extra = "#EXT-X-DATERANGE:ID=\"ad-1\",CLASS=\"stitched-ad\",\
                            START-DATE=\"1970-01-01T01:00:02.000Z\",DURATION=30.0\n"
                .into();
        }
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config()).await;
        let stats = src.control();
        assert_eq!(stats.live_latency(), None, "nothing emitted yet");

        let mut played = Played::default();
        play(&mut src, &mut played, |_| false).await;
        // Segment 3 started at 01:00:03 on 1 January 1970.
        let latency = stats.live_latency().expect("the playlist has date-times");
        let since_then = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            - Duration::from_secs(3603);
        assert!(latency.abs_diff(since_then) < Duration::from_secs(5));

        let range = played
            .messages
            .iter()
            .find_map(|m| match m {
                MessageKind::Tag { tags } => Some(tags),
                _ => None,
            })
            .expect("the date range is posted");
        assert_eq!(range.get_string("hls-daterange/CLASS"), Some("stitched-ad"));
        assert_eq!(range.get_string("hls-daterange/DURATION"), Some("30.0"));
    }

    const MASTER: &str = "#EXTM3U\n\
        #EXT-X-MEDIA:TYPE=VIDEO,GROUP-ID=\"chunked\",NAME=\"1080p60 (source)\",AUTOSELECT=YES,DEFAULT=YES\n\
        #EXT-X-STREAM-INF:BANDWIDTH=8000000,RESOLUTION=1920x1080,CODECS=\"avc1.64002A,mp4a.40.2\",VIDEO=\"chunked\",FRAME-RATE=60.000\n\
        hi/playlist.m3u8\n\
        #EXT-X-MEDIA:TYPE=VIDEO,GROUP-ID=\"720p60\",NAME=\"720p60\",AUTOSELECT=YES,DEFAULT=YES\n\
        #EXT-X-STREAM-INF:BANDWIDTH=3400000,RESOLUTION=1280x720,CODECS=\"avc1.4D401F,mp4a.40.2\",VIDEO=\"720p60\"\n\
        mid/playlist.m3u8\n\
        #EXT-X-MEDIA:TYPE=VIDEO,GROUP-ID=\"hevc\",NAME=\"1440p60\",AUTOSELECT=YES,DEFAULT=YES\n\
        #EXT-X-STREAM-INF:BANDWIDTH=12000000,RESOLUTION=2560x1440,CODECS=\"hvc1.1.6.L150.90,mp4a.40.2\",VIDEO=\"hevc\"\n\
        hevc/playlist.m3u8\n\
        #EXT-X-MEDIA:TYPE=VIDEO,GROUP-ID=\"160p30\",NAME=\"160p\",AUTOSELECT=YES,DEFAULT=YES\n\
        #EXT-X-STREAM-INF:BANDWIDTH=230000,RESOLUTION=284x160,CODECS=\"avc1.4D400C,mp4a.40.2\",VIDEO=\"160p30\"\n\
        low/playlist.m3u8\n\
        #EXT-X-MEDIA:TYPE=VIDEO,GROUP-ID=\"audio_only\",NAME=\"audio_only\",AUTOSELECT=NO,DEFAULT=NO\n\
        #EXT-X-STREAM-INF:BANDWIDTH=160000,CODECS=\"mp4a.40.2\",VIDEO=\"audio_only\"\n\
        audio/playlist.m3u8\n";

    fn master() -> MasterPlaylist {
        match m3u8::parse(MASTER).unwrap() {
            Playlist::Master(master) => master,
            _ => unreachable!(),
        }
    }

    fn chosen(select: VariantSelect) -> Result<String> {
        let master = master();
        let config = HlsSrcConfig::default().with_variant(select);
        choose(&master, &config).map(|(index, _)| master.variants[index].uri.clone())
    }

    /// Selection is among what the build can decode: the HEVC variant is the
    /// best on paper and is never offered.
    #[test]
    fn a_variant_is_chosen_among_those_that_can_be_decoded() {
        assert_eq!(chosen(VariantSelect::Best).unwrap(), "hi/playlist.m3u8");
        assert_eq!(chosen(VariantSelect::Lowest).unwrap(), "low/playlist.m3u8");
        assert_eq!(
            chosen(VariantSelect::MaxHeight(720)).unwrap(),
            "mid/playlist.m3u8"
        );
        assert_eq!(
            chosen(VariantSelect::MaxHeight(1000)).unwrap(),
            "mid/playlist.m3u8"
        );
        assert_eq!(
            chosen(VariantSelect::MaxHeight(100)).unwrap(),
            "low/playlist.m3u8",
            "nothing fits: the smallest, not an error"
        );
        assert_eq!(
            chosen(VariantSelect::MaxBandwidth(4_000_000)).unwrap(),
            "mid/playlist.m3u8"
        );
        assert_eq!(
            chosen(VariantSelect::MaxBandwidth(1)).unwrap(),
            "low/playlist.m3u8"
        );
        assert_eq!(
            chosen(VariantSelect::Named("720p60".into())).unwrap(),
            "mid/playlist.m3u8"
        );
        assert_eq!(
            chosen(VariantSelect::Named("chunked".into())).unwrap(),
            "hi/playlist.m3u8",
            "the group id works as a name too"
        );

        // The audio-only variant is the lowest of everything, and no policy
        // lands on it: every "lowest" above stopped at the smallest picture.
        // It plays when it is asked for.
        assert_eq!(
            chosen(VariantSelect::Named("audio_only".into())).unwrap(),
            "audio/playlist.m3u8"
        );

        let missing = chosen(VariantSelect::Named("4K".into()))
            .unwrap_err()
            .to_string();
        assert!(
            missing.contains("4K") && missing.contains("720p60"),
            "{missing}"
        );
        let hevc = chosen(VariantSelect::Named("1440p60".into()))
            .unwrap_err()
            .to_string();
        assert!(
            hevc.contains("1440p60"),
            "not decodable, so not on the menu: {hevc}"
        );

        // The menu itself.
        let (_, menu) = choose(&master(), &HlsSrcConfig::default()).unwrap();
        let names: Vec<_> = menu.iter().map(|v| v.name.as_str()).collect();
        assert_eq!(names, ["1080p60 (source)", "720p60", "160p", "audio_only"]);
        assert_eq!(menu.iter().filter(|v| v.selected).count(), 1);
        assert!(menu[0].selected);

        // With nothing decodable there is nothing to open.
        let none = choose(&master(), &HlsSrcConfig::default().with_codecs(["av01"]));
        assert!(none.unwrap_err().to_string().contains("av01"));
    }

    /// Through a master playlist: the variant's playlist is resolved against
    /// the master's URL, its segments against its own, and the menu is
    /// posted for the application.
    #[tokio::test]
    async fn a_master_playlist_is_followed_to_its_variant() {
        let segments = segments(3);
        let served = segments.clone();
        let server = serve_with(move |request: &Request| match request.path.as_str() {
            "/show/master.m3u8" => Response::ok(MASTER),
            "/show/mid/playlist.m3u8" => Response::ok(
                "#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1.0,\n0.ts\n#EXTINF:1.0,\n1.ts\n\
                 #EXTINF:1.0,\n../shared/2.ts\n#EXT-X-ENDLIST\n",
            ),
            "/show/mid/0.ts" => Response::ok(served[0].clone()),
            "/show/mid/1.ts" => Response::ok(served[1].clone()),
            "/show/shared/2.ts" => Response::ok(served[2].clone()),
            _ => Response::not_found(),
        });
        let mut src = HlsSrc::open(
            format!("http://{}/show/master.m3u8", server.addr),
            config().with_variant(VariantSelect::MaxHeight(720)),
        )
        .await
        .unwrap();
        assert_eq!(src.control().variant().unwrap().name, "720p60");
        assert_eq!(src.variants().len(), 4);

        let mut played = Played::default();
        play(&mut src, &mut played, |_| false).await;
        assert_eq!(played.bytes, segments.concat());

        let menu = played
            .messages
            .iter()
            .find_map(|m| match m {
                MessageKind::StreamCollection { streams } => Some(streams),
                _ => None,
            })
            .expect("the variant menu is posted");
        assert_eq!(menu.len(), 4);
        assert_eq!(menu[1].stream_id, "720p60");
        assert_eq!(menu[1].tags.get_uint(tags::BITRATE), Some(3_400_000));
        assert_eq!(menu[1].tags.get_uint(tags::VIDEO_HEIGHT), Some(720));
        assert_eq!(menu[1].tags.get_bool(tags::TRACK_SELECTED), Some(true));
        assert_eq!(menu[0].tags.get_bool(tags::TRACK_SELECTED), Some(false));
    }

    /// An origin that starts a viewing session with every request for the
    /// multivariant playlist — each answer lists addresses of its own.
    /// Another variant of the *same* answer is the same session; this is
    /// how it is opened without asking again.
    #[tokio::test]
    async fn another_variant_is_opened_from_the_master_already_read() {
        let segments = segments(2);
        let served = segments.clone();
        let sessions = Arc::new(AtomicU64::new(0));
        let closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (count, shut) = (sessions.clone(), closed.clone());
        let server = serve_with(move |request: &Request| {
            let path = request.path.as_str();
            if path == "/show/master.m3u8" {
                let session = count.fetch_add(1, Ordering::SeqCst) + 1;
                return Response::ok(
                    MASTER.replace("/playlist.m3u8", &format!("/s{session}.m3u8")),
                );
            }
            if shut.load(Ordering::SeqCst) {
                return Response::status(403, "the session is over");
            }
            let one = |segment: &str| {
                Response::ok(format!(
                    "#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1.0,\n{segment}\n#EXT-X-ENDLIST\n"
                ))
            };
            match path {
                "/show/mid/s1.m3u8" => one("0.ts"),
                "/show/low/s1.m3u8" => one("1.ts"),
                "/show/mid/0.ts" => Response::ok(served[0].clone()),
                "/show/low/1.ts" => Response::ok(served[1].clone()),
                _ => Response::not_found(),
            }
        });
        let mut src = HlsSrc::open(
            format!("http://{}/show/master.m3u8", server.addr),
            config().with_variant(VariantSelect::MaxHeight(720)),
        )
        .await
        .unwrap();
        let master = src.master().expect("it was opened from a master playlist");
        assert_eq!(master.playlist().variants.len(), 5);
        let mut played = Played::default();
        play(&mut src, &mut played, |_| false).await;
        assert_eq!(played.bytes, segments[0]);

        // Another quality: the second session's addresses (`s2`) do not
        // exist on this server, so playing at all means none was started.
        let mut low =
            HlsSrc::open_master(master.clone(), config().with_variant(VariantSelect::Lowest))
                .await
                .unwrap();
        assert_eq!(sessions.load(Ordering::SeqCst), 1, "asked for once");
        assert_eq!(low.control().variant().unwrap().name, "160p");
        assert_eq!(low.variants().len(), 4, "the menu is the same one");
        assert!(low.master().is_some(), "and can be handed on again");
        let mut played = Played::default();
        play(&mut low, &mut played, |_| false).await;
        assert_eq!(played.bytes, segments[1]);

        // Its token is not in what a log line shows of it.
        let shown = format!("{master:?}");
        assert!(
            shown.contains("variants: 5") && !shown.contains('?'),
            "{shown}"
        );

        // When the origin stops honouring those addresses, opening fails —
        // which is the application's cue to start over from the URL.
        closed.store(true, Ordering::SeqCst);
        let gone = HlsSrc::open_master(master, config()).await;
        assert!(gone.is_err());
        assert_eq!(sessions.load(Ordering::SeqCst), 1);

        // A media playlist has no other variants to open.
        closed.store(false, Ordering::SeqCst);
        let media = HlsSrc::open(format!("http://{}/show/mid/s1.m3u8", server.addr), config())
            .await
            .unwrap();
        assert!(media.master().is_none());
    }

    /// What cannot be played is refused when it is opened, by name.
    #[tokio::test]
    async fn an_unplayable_presentation_is_refused_at_open() {
        let server = serve_with(|request: &Request| match request.path.as_str() {
            "/enc.m3u8" => Response::ok(
                "#EXTM3U\n#EXT-X-TARGETDURATION:6\n\
                 #EXT-X-KEY:METHOD=AES-128,URI=\"k\"\n#EXTINF:6.0,\ns.ts\n#EXT-X-ENDLIST\n",
            ),
            "/page.m3u8" => Response::ok("<html>not a playlist</html>"),
            _ => Response::not_found(),
        });
        let open = |path: &str| {
            let url = format!("http://{}{path}", server.addr);
            async move {
                HlsSrc::open(url, config())
                    .await
                    .err()
                    .map(|e| e.to_string())
            }
        };
        let encrypted = open("/enc.m3u8").await.expect("refused");
        assert!(encrypted.contains("AES-128"), "{encrypted}");
        let page = open("/page.m3u8").await.expect("refused");
        assert!(page.contains("#EXTM3U"), "{page}");
        let gone = open("/nothing.m3u8").await.expect("refused");
        assert!(gone.contains("404"), "{gone}");
    }

    /// The whole loop, both directions of it: `TsMuxElement → HlsSink` writes
    /// a presentation to disk, a server hands the directory out, and
    /// `HlsSrc → TsDemuxElement` plays it back through the executor. Every
    /// video frame and every audio frame that went in comes out, once, in
    /// order, on its own pad.
    ///
    /// This is what #344 was for: `HlsSink` cutting at keyframes, with the
    /// tables ahead of each cut, is what lets a segment be fetched and
    /// demuxed without the one before it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_presentation_written_by_hls_sink_plays_back_whole() {
        use crate::buffer::Buffer;
        use crate::element::{ConsumeContext, Muxer, MuxerInput, SimpleSink, Sink};
        use crate::elements::TsDemuxElement;
        use crate::elements::mux::TsMuxElement;
        use crate::elements::streaming::{HlsConfig, HlsSink};
        use crate::memory::SharedArena;
        use crate::pipeline::{EndReason, Executor, Pipeline};

        const SECONDS: u64 = 6;
        const AUDIO_PID: u16 = 257;

        // --- Write it.
        let dir = tempfile::tempdir().unwrap();
        let mut sink = HlsSink::new(HlsConfig {
            output_dir: dir.path().to_path_buf(),
            segment_duration: 2.0,
            playlist_length: 0,
            is_vod: true,
            ..Default::default()
        })
        .unwrap();
        let mut mux = TsMuxElement::new(
            TsMuxConfig::new()
                .add_track(TsMuxTrack::new(VIDEO_PID, TsMuxStreamType::H264).video())
                .add_track(TsMuxTrack::new(AUDIO_PID, TsMuxStreamType::AacAdts).audio()),
        )
        .unwrap();
        let (video_pad, audio_pad) = (mux.inputs()[0].0, mux.inputs()[1].0);

        let arena = SharedArena::new(4096, 64).unwrap();
        let buffer = |bytes: &[u8], pts: ClockTime, keyframe: bool| {
            arena.reclaim();
            let mut slot = arena.acquire().unwrap();
            slot.data_mut()[..bytes.len()].copy_from_slice(bytes);
            let mut metadata = Metadata::from_pts(pts);
            if keyframe {
                metadata = metadata.keyframe();
            }
            Buffer::new(MemoryHandle::with_len(slot, bytes.len()), metadata)
        };
        let adts = crate::codec::adts::AdtsConfig {
            object_type: 2,
            frequency_index: 3,
            channel_configuration: 2,
        };

        let mut inputs = Vec::new();
        for frame in 0..SECONDS * FPS {
            let keyframe = frame % FPS == 0;
            let mut au = if keyframe {
                vec![0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1f, 0, 0, 0, 1, 0x65]
            } else {
                vec![0, 0, 0, 1, 0x41]
            };
            au.resize(500, (frame % 251) as u8);
            let pts = ClockTime::from_millis(1_000 + frame * 1000 / FPS);
            inputs.push((pts, video_pad, au, keyframe));
        }
        let audio_ns = 1024 * 1_000_000_000 / 48_000u64;
        let mut audio_frames = 0u64;
        while audio_frames * audio_ns < SECONDS * 1_000_000_000 {
            let mut au = adts.header(100).unwrap().to_vec();
            au.resize(au.len() + 100, audio_frames as u8);
            let pts = ClockTime::from_nanos(1_000_000_000 + audio_frames * audio_ns);
            inputs.push((pts, audio_pad, au, true));
            audio_frames += 1;
        }
        inputs.sort_by_key(|(pts, pad, ..)| (*pts, *pad != video_pad));
        for (pts, pad, bytes, keyframe) in inputs {
            let input = MuxerInput::new(pad, buffer(&bytes, pts, keyframe));
            if let Some(out) = mux.mux(input).unwrap() {
                SimpleSink::consume(&mut sink, &out).unwrap();
            }
        }
        while let Some(out) = Muxer::flush(&mut mux).unwrap() {
            SimpleSink::consume(&mut sink, &out).unwrap();
        }
        SimpleSink::finish(&mut sink, EndReason::Eos).unwrap();

        // --- Serve it.
        let root = dir.path().to_path_buf();
        let server = serve_with(move |request: &Request| {
            let name = request.path.trim_start_matches("/vod/");
            match std::fs::read(root.join(name)) {
                Ok(bytes) => Response::ok(bytes),
                Err(_) => Response::not_found(),
            }
        });

        // --- Play it.
        struct Count(Arc<Mutex<Vec<(u32, ClockTime)>>>);
        impl Sink for Count {
            fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
                let meta = ctx.metadata();
                self.0.lock().unwrap().push((meta.stream_id, meta.pts));
                Ok(())
            }
        }
        let seen = Arc::new(Mutex::new(Vec::new()));

        let src = HlsSrc::open(
            format!("http://{}/vod/playlist.m3u8", server.addr),
            config(),
        )
        .await
        .unwrap();
        let stats = src.control();
        let mut pipeline = Pipeline::new();
        let hls = pipeline.add_async_source("hls", src);
        let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
        let video = pipeline.add_sink("video", Count(seen.clone()));
        let audio = pipeline.add_sink("audio", Count(seen.clone()));
        pipeline.link(hls, demux).unwrap();
        pipeline.link_pads(demux, "video", video, "sink").unwrap();
        pipeline.link_pads(demux, "audio", audio, "sink").unwrap();

        let handle = Executor::new().start(&mut pipeline).unwrap();
        assert!(handle.seekable(), "a finished presentation seeks (#346)");
        tokio::time::timeout(Duration::from_secs(20), handle.wait())
            .await
            .expect("the presentation plays to its end")
            .expect("cleanly");

        let seen = seen.lock().unwrap();
        let pts_of = |pid: u16| -> Vec<u64> {
            seen.iter()
                .filter(|(id, _)| *id == u32::from(pid))
                .map(|(_, pts)| pts.nanos())
                .collect()
        };
        let (video, audio) = (pts_of(VIDEO_PID), pts_of(AUDIO_PID));
        assert_eq!(video.len() as u64, SECONDS * FPS, "every video frame");
        assert_eq!(audio.len() as u64, audio_frames, "every audio frame");
        assert!(video.is_sorted() && audio.is_sorted(), "in order");
        assert!(
            video[0].abs_diff(1_000_000_000) < 20_000,
            "from the first frame"
        );
        assert_eq!(stats.segments_fetched(), 3, "6 s in 2 s segments");
        assert_eq!(stats.segments_skipped() + stats.discontinuities(), 0);
    }

    /// The same loop with nothing synthetic in it: an H.264 encoder and AAC
    /// frames go through `TsMuxElement → HlsSink`, the directory is served,
    /// and `HlsSrc → TsDemuxElement` feeds real decoders. As many pictures
    /// come out as frames went in, and as many samples.
    ///
    /// (The AAC is silence, hand-assembled: the only AAC encoder in the
    /// tree is FDK, behind a licence this job does not take on. The decoder
    /// neither knows nor cares.)
    #[cfg(all(feature = "h264", feature = "audio-aac"))]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_encoded_presentation_decodes_frame_for_frame() {
        use crate::buffer::Buffer;
        use crate::codec::adts::AdtsConfig;
        use crate::converters::PixelFormat;
        use crate::element::{ConsumeContext, Sink, Snk, Source};
        use crate::elements::codec::{
            AacDecoder, AudioDecoderElement, H264Decoder, H264Encoder, H264EncoderConfig,
        };
        use crate::elements::mux::TsMuxElement;
        use crate::elements::streaming::{HlsConfig, HlsSink};
        use crate::elements::transform::VideoConvertElement;
        use crate::elements::{TsDemuxElement, VideoTestSrc};
        use crate::memory::SharedArena;
        use crate::pipeline::{Executor, Pipeline};

        const VIDEO_FPS: u32 = 30;
        const VIDEO_FRAMES: u64 = 5 * VIDEO_FPS as u64;
        const AUDIO_RATE: u64 = 48_000;
        const AUDIO_PID: u16 = 257;
        // Five seconds of 1024-sample frames, rounded up.
        const AUDIO_FRAMES: u64 = (5 * AUDIO_RATE).div_ceil(1024);

        /// Silent AAC-LC mono, one ADTS frame per buffer: an SCE whose
        /// fields are all zero, then the END element.
        struct SilentAac {
            arena: SharedArena,
            produced: u64,
        }
        impl Source for SilentAac {
            fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
                if self.produced >= AUDIO_FRAMES {
                    return Ok(ProduceResult::Eos);
                }
                self.arena.reclaim();
                let Some(mut slot) = self.arena.acquire() else {
                    return Ok(ProduceResult::WouldBlock);
                };
                let config = AdtsConfig {
                    object_type: 2,
                    frequency_index: 3, // 48 kHz
                    channel_configuration: 1,
                };
                let payload = [0x00, 0x00, 0x00, 0x07];
                let mut frame = config.header(payload.len()).unwrap().to_vec();
                frame.extend_from_slice(&payload);
                slot.data_mut()[..frame.len()].copy_from_slice(&frame);
                let pts = ClockTime::from_nanos(self.produced * 1024 * 1_000_000_000 / AUDIO_RATE);
                self.produced += 1;
                Ok(ProduceResult::OwnBuffer(Buffer::new(
                    MemoryHandle::with_len(slot, frame.len()),
                    Metadata::from_pts(pts).keyframe(),
                )))
            }
        }

        // --- Write it.
        let dir = tempfile::tempdir().unwrap();
        let hls = HlsSink::new(HlsConfig {
            output_dir: dir.path().to_path_buf(),
            segment_duration: 2.0,
            playlist_length: 0,
            is_vod: true,
            ..Default::default()
        })
        .unwrap();
        let mut encoder = H264EncoderConfig::new().keyframe_interval(VIDEO_FPS);
        encoder.scene_change_detect = false;
        let mux = TsMuxElement::new(
            TsMuxConfig::new()
                .add_track(TsMuxTrack::new(VIDEO_PID, TsMuxStreamType::H264).video())
                .add_track(TsMuxTrack::new(AUDIO_PID, TsMuxStreamType::AacAdts).audio()),
        )
        .unwrap();

        let mut write = Pipeline::new();
        let picture = write.add_source(
            "picture",
            VideoTestSrc::new()
                .with_resolution(320, 240)
                .with_framerate(VIDEO_FPS, 1)
                .with_num_frames(VIDEO_FRAMES),
        );
        let convert = write.add_filter(
            "convert",
            VideoConvertElement::new().with_output_format(PixelFormat::I420),
        );
        let encode = write.add_filter("encode", H264Encoder::new(encoder).unwrap());
        let sound = write.add_source(
            "sound",
            SilentAac {
                arena: SharedArena::new(64, 64).unwrap(),
                produced: 0,
            },
        );
        let mux = write.add_muxer("tsmux", mux);
        let sink = write.add_element("hls", Snk(hls));
        write.link(picture, convert).unwrap();
        write.link(convert, encode).unwrap();
        write.link_pads(encode, "src", mux, "video_0").unwrap();
        write.link_pads(sound, "src", mux, "audio_0").unwrap();
        write.link(mux, sink).unwrap();
        write.run().await.expect("the presentation is written");

        // --- Serve it.
        let root = dir.path().to_path_buf();
        let server = serve_with(move |request: &Request| {
            let name = request.path.trim_start_matches("/vod/");
            match std::fs::read(root.join(name)) {
                Ok(bytes) => Response::ok(bytes),
                Err(_) => Response::not_found(),
            }
        });

        // --- Play it, through decoders.
        #[derive(Default)]
        struct Decoded {
            pictures: AtomicU64,
            wrong_size: AtomicU64,
            audio_bytes: AtomicU64,
        }
        struct Pictures(Arc<Decoded>);
        impl Sink for Pictures {
            fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
                self.0.pictures.fetch_add(1, Ordering::Relaxed);
                if ctx.metadata().video_dims() != Some((320, 240)) {
                    self.0.wrong_size.fetch_add(1, Ordering::Relaxed);
                }
                Ok(())
            }
        }
        struct Samples(Arc<Decoded>);
        impl Sink for Samples {
            fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
                let bytes = ctx.input().len() as u64;
                self.0.audio_bytes.fetch_add(bytes, Ordering::Relaxed);
                Ok(())
            }
        }
        let decoded = Arc::new(Decoded::default());

        let src = HlsSrc::open(
            format!("http://{}/vod/playlist.m3u8", server.addr),
            config(),
        )
        .await
        .unwrap();
        let stats = src.control();
        let mut play = Pipeline::new();
        let hls = play.add_async_source("hls", src);
        let demux = play.add_demuxer("tsdemux", TsDemuxElement::new());
        let h264 = play.add_filter("h264dec", H264Decoder::new().unwrap());
        let aac = play.add_transform("aacdec", AudioDecoderElement::new(AacDecoder::adts()));
        let pictures = play.add_sink("pictures", Pictures(decoded.clone()));
        let samples = play.add_sink("samples", Samples(decoded.clone()));
        play.link(hls, demux).unwrap();
        play.link_pads(demux, "video", h264, "sink").unwrap();
        play.link_pads(demux, "audio", aac, "sink").unwrap();
        play.link(h264, pictures).unwrap();
        play.link(aac, samples).unwrap();

        let handle = Executor::new().start(&mut play).unwrap();
        tokio::time::timeout(Duration::from_secs(60), handle.wait())
            .await
            .expect("the presentation plays to its end")
            .expect("cleanly");

        assert_eq!(stats.segments_fetched(), 3, "5 s in 2 s segments");
        assert_eq!(
            decoded.pictures.load(Ordering::Relaxed),
            VIDEO_FRAMES,
            "every frame encoded is a picture decoded"
        );
        assert_eq!(decoded.wrong_size.load(Ordering::Relaxed), 0);
        assert_eq!(
            decoded.audio_bytes.load(Ordering::Relaxed),
            AUDIO_FRAMES * 1024 * 4,
            "every audio frame, as 1024 mono f32 samples"
        );
    }

    /// The next segment downloads while the current one is still being fed
    /// to the pipeline — and the one after that is not asked for until
    /// there is room. Ahead by one: not by none, not by the whole stream.
    #[tokio::test]
    async fn one_segment_is_downloaded_ahead_and_no_more() {
        // Large enough that a segment cannot fit in the hand-off queue
        // however the network chunks it: the forwarder is still inside
        // segment 0 until the test reads.
        let segments: Vec<Vec<u8>> = (0..4u8).map(|i| vec![i; 4 << 20]).collect();
        let origin = Arc::new(Mutex::new(Origin {
            segments: segments.clone(),
            published: 4,
            ended: true,
            ..Default::default()
        }));
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config()).await;

        // Nothing is read. Segment 1 is requested all the same…
        let deadline = Instant::now() + Duration::from_secs(10);
        while !segment_requests(&origin).contains(&1) {
            assert!(Instant::now() < deadline, "segment 1 was never requested");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        // …and segment 2 is not, however long nothing is read.
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(segment_requests(&origin), [0, 1]);
        assert!(
            src.control().bytes() >= 8 << 20,
            "both were downloaded whole, with nobody reading"
        );

        // Reading lets the rest through, in order and intact.
        let mut played = Played::default();
        play(&mut src, &mut played, |_| false).await;
        assert!(played.ended);
        assert_eq!(segment_requests(&origin), [0, 1, 2, 3]);
        assert_eq!(played.bytes.len(), 16 << 20);
        assert!(played.bytes == segments.concat(), "in order, nothing lost");
    }

    /// Stopping a live pipeline: `stop()` ends the run promptly — the
    /// source is never stuck in a wait the executor cannot see past — and
    /// the downloading stops with it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stopping_a_live_pipeline_stops_the_source() {
        use crate::element::{ConsumeContext, Sink};
        use crate::elements::TsDemuxElement;
        use crate::pipeline::{Executor, Pipeline};

        struct Count(Arc<AtomicU64>);
        impl Sink for Count {
            fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        }

        // Live, and it never ends: after the first three segments the
        // source is polling a playlist that does not grow.
        let origin = origin(6, 6);
        let server = serve_origin(origin.clone());
        let src = open(&server, config()).await;
        let frames = Arc::new(AtomicU64::new(0));

        let mut pipeline = Pipeline::new();
        let hls = pipeline.add_async_source("hls", src);
        let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
        let video = pipeline.add_sink("video", Count(frames.clone()));
        pipeline.link(hls, demux).unwrap();
        pipeline.link_pads(demux, "video", video, "sink").unwrap();
        let handle = Executor::new().start(&mut pipeline).unwrap();
        let stopper = handle.stopper();
        let run = tokio::spawn(handle.wait());

        let deadline = Instant::now() + Duration::from_secs(10);
        while frames.load(Ordering::Relaxed) < 2 * FRAMES_PER_SEGMENT || src_reloads(&origin) < 2 {
            assert!(Instant::now() < deadline, "the live stream never got going");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        let stopped = Instant::now();
        stopper.stop();
        tokio::time::timeout(Duration::from_secs(5), run)
            .await
            .expect("stop() ends a live HLS pipeline")
            .unwrap()
            .unwrap();
        assert!(
            stopped.elapsed() < Duration::from_secs(2),
            "stopping took {:?}",
            stopped.elapsed()
        );

        // The pipeline is gone, and so is the task that was polling.
        tokio::time::sleep(Duration::from_millis(200)).await;
        let before = server.requests();
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert_eq!(
            server.requests(),
            before,
            "the fetch task outlived its pipeline"
        );
    }

    /// Dropping the source — which is what stopping a pipeline does — stops
    /// the downloading with it.
    #[tokio::test]
    async fn dropping_the_source_stops_the_downloads() {
        let origin = origin(6, 4);
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config()).await;
        let mut played = Played::default();
        play(&mut src, &mut played, |_| src_reloads(&origin) >= 2).await;
        drop(src);

        tokio::time::sleep(Duration::from_millis(200)).await;
        let before = server.requests();
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert_eq!(
            server.requests(),
            before,
            "the fetch task outlived its source"
        );
    }

    fn seek_to(seconds: f64, flags: crate::event::SeekFlags) -> Event {
        let at = ClockTime::from_nanos((seconds * 1e9) as u64);
        Event::Seek(crate::event::SeekEvent::new_time(at).with_flags(flags))
    }

    /// A finished presentation of `count` segments, each saying 0.4 s —
    /// which is what ten frames at 25 fps are.
    fn finished(count: u64) -> Arc<Mutex<Origin>> {
        let origin = origin(count, count as usize);
        {
            let mut origin = origin.lock().unwrap();
            origin.ended = true;
            origin.extinf = Some(0.4);
        }
        origin
    }

    /// #346: a finished playlist is seekable, to the start of a segment —
    /// the one the time falls in, unless the seek says which way to round.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_seek_lands_on_the_segment_the_time_falls_in() {
        use crate::event::SeekFlags;
        let origin = finished(8);
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config()).await;
        assert!(src.is_seekable());

        let flush = SeekFlags::FLUSH | SeekFlags::KEY_UNIT;
        let landings = [
            // (asked, flags, landed) in milliseconds
            (1_000, flush, 800),
            (800, flush, 800),
            (0, flush, 0),
            (1_000, flush | SeekFlags::SNAP_BEFORE, 800),
            (1_000, flush | SeekFlags::SNAP_AFTER, 1_200),
            // Already on a boundary: "after" has nowhere further to go.
            (800, flush | SeekFlags::SNAP_AFTER, 800),
            (
                950,
                flush | SeekFlags::SNAP_BEFORE | SeekFlags::SNAP_AFTER,
                800,
            ),
            (
                1_050,
                flush | SeekFlags::SNAP_BEFORE | SeekFlags::SNAP_AFTER,
                1_200,
            ),
            // Past the end is the last segment, whichever way it rounds.
            (60_000, flush, 2_800),
            (60_000, flush | SeekFlags::SNAP_AFTER, 2_800),
        ];
        for (asked, flags, landed) in landings {
            let answer = src.handle_upstream_event(&seek_to(asked as f64 / 1e3, flags));
            let EventResult::Handled { position } = answer else {
                panic!("a seek to {asked} ms was not handled");
            };
            let position = position.expect("the landing is reported");
            assert_eq!(position / 1_000_000, landed, "asked for {asked} ms");
        }

        // What it will not do: bytes, a position relative to somewhere, and
        // backwards.
        let bytes = crate::event::SeekEvent::new_bytes(4096);
        assert!(matches!(
            src.handle_upstream_event(&Event::Seek(bytes)),
            EventResult::NotHandled
        ));
        let backwards = crate::event::SeekEvent::new_time(ClockTime::from_secs(1)).with_rate(-1.0);
        assert!(matches!(
            src.handle_upstream_event(&Event::Seek(backwards)),
            EventResult::NotHandled
        ));

        // And then it plays from where it landed: segment 2 to the end, the
        // first buffer saying it does not follow what came before.
        let answer = src.handle_upstream_event(&seek_to(1.0, flush));
        assert!(matches!(answer, EventResult::Handled { .. }));
        let mut played = Played::default();
        play(&mut src, &mut played, |p| p.ended).await;
        let expected = origin.lock().unwrap().segments[2..].concat();
        assert_eq!(played.bytes, expected);
        assert_eq!(played.disconts, vec![0]);
        assert!(played.error.is_none(), "{:?}", played.error);
    }

    /// A seek after the end has been reached starts it again.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_seek_after_the_end_plays_again() {
        let origin = finished(4);
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config()).await;
        let mut played = Played::default();
        play(&mut src, &mut played, |p| p.ended).await;
        assert_eq!(played.bytes, origin.lock().unwrap().segments.concat());

        let flags = crate::event::SeekFlags::FLUSH;
        assert!(matches!(
            src.handle_upstream_event(&seek_to(1.3, flags)),
            EventResult::Handled { .. }
        ));
        let mut played = Played::default();
        play(&mut src, &mut played, |p| p.ended).await;
        assert_eq!(played.bytes, origin.lock().unwrap().segments[3..].concat());
    }

    /// A live presentation is not seekable, and neither is a recording
    /// still being written: the window moves, and where "ten seconds in" is
    /// moves with it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_live_playlist_is_not_seekable() {
        let origin = origin(8, 5);
        origin.lock().unwrap().extra = "#EXT-X-PLAYLIST-TYPE:EVENT\n".into();
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config().with_start(HlsStart::Beginning)).await;
        assert!(!src.is_seekable());
        assert!(matches!(
            src.handle_upstream_event(&seek_to(1.0, crate::event::SeekFlags::FLUSH)),
            EventResult::NotHandled
        ));
    }

    /// The one seek a live presentation takes: to its end, which is "put
    /// me back at the live edge". The playlist is read again and the stream
    /// taken up where it would be joined now.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_seek_to_the_end_of_a_live_playlist_rejoins_at_its_edge() {
        use crate::event::{SeekEvent, SeekPosition};

        let origin = origin(30, 6);
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config()).await;
        let all = origin.lock().unwrap().segments.clone();

        // Joined at 3, and read no further than its first segment.
        let mut played = Played::default();
        play(&mut src, &mut played, |p| p.bytes.len() >= all[3].len()).await;

        let to_end = |offset: i64| {
            Event::Seek(SeekEvent::new(
                SegmentFormat::Time,
                SeekPosition::end(offset),
            ))
        };
        {
            // The broadcast goes on without us: the window is now 12..20.
            // The origin is held while the seek is taken — it answers
            // nobody meanwhile — so the task being replaced cannot learn of
            // the new window first and skip ahead by itself.
            let mut origin = origin.lock().unwrap();
            origin.first = 12;
            origin.published = 20;
            // Back from the end is a seek inside the window: not this.
            assert!(matches!(
                src.handle_upstream_event(&to_end(-2_000_000_000)),
                EventResult::NotHandled
            ));
            // Answered at once, before the playlist is read: the position
            // a live stream is counted from is wherever it was last joined.
            assert!(matches!(
                src.handle_upstream_event(&to_end(0)),
                EventResult::Handled { position: Some(0) }
            ));
        }
        assert!(!src.is_seekable(), "it still has no range to seek in");

        // Three back from the end of what is listed *now*: 17, 18, 19 —
        // nothing of what was in hand, and nothing in between.
        let mut after = Played::default();
        let edge = all[17..20].concat();
        play(&mut src, &mut after, |p| p.bytes.len() >= edge.len()).await;
        assert_eq!(after.bytes, edge);
        assert_eq!(after.disconts, [0], "the jump is flagged, once");
        assert!(warnings(&after).is_empty(), "{:?}", warnings(&after));
        assert_eq!(src.control().segments_skipped(), 0, "asked for, not lost");

        // And it is followed from there like any live stream.
        origin.lock().unwrap().published = 22;
        let more = all[17..22].concat();
        play(&mut src, &mut after, |p| p.bytes.len() >= more.len()).await;
        assert_eq!(after.bytes, more);
        assert_eq!(after.disconts, [0]);
    }

    /// The same through a pipeline, `hlssrc → tsdemux → appsink`: the seek
    /// is not the demuxer's to place — it has no time to translate — so it
    /// reaches the source as it was sent, and the source's flush is what
    /// the pads re-anchor behind.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[expect(
        clippy::await_holding_lock,
        reason = "holding the origin still while a seek is taken is the point: \
                  only the fixture's server threads ever wait for it"
    )]
    async fn a_seek_to_the_live_edge_flushes_through_the_demuxer() {
        use crate::elements::{AppSink, Pulled, TsDemuxElement};
        use crate::event::{SeekEvent, SeekPosition};
        use crate::pipeline::probe::{PadRef, ProbeData, ProbeReturn, ProbeType};
        use crate::pipeline::{Executor, Pipeline};

        // Where segment `n` starts on the stream's own clock, in ms.
        let starts = |n: u64| 1_000 + n * FRAMES_PER_SEGMENT * 1000 / FPS;

        let origin = origin(60, 6);
        let server = serve_origin(origin.clone());
        let src = open(&server, config().with_name("hls")).await;

        let mut pipeline = Pipeline::new();
        let src = pipeline.add_async_source("hls", src);
        let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
        let sink = AppSink::with_max_buffers(4);
        let pulls = sink.handle();
        let snk = pipeline.add_async_sink("sink", sink);
        pipeline.link(src, demux).unwrap();
        pipeline.link_pads(demux, "video", snk, "sink").unwrap();
        // Every segment the sink is handed: (start, stream time), in ms.
        let segments = Arc::new(Mutex::new(Vec::<(i64, i64)>::new()));
        let seen = segments.clone();
        let _ = pipeline.add_probe(PadRef::sink(snk), ProbeType::EVENT_DOWN, move |data| {
            if let ProbeData::Event(Event::Segment(segment)) = data {
                seen.lock()
                    .unwrap()
                    .push((segment.start / 1_000_000, segment.position / 1_000_000));
            }
            ProbeReturn::Ok
        });

        let mut handle = Executor::new().start(&mut pipeline).unwrap();
        let mut bus = handle.take_bus().unwrap();
        assert!(!handle.seekable(), "a live presentation has no range");

        // The first frame at or past `from` ms, letting go of whatever is
        // still on its way from before.
        let landing = |from: u64| {
            let pulls = &pulls;
            async move {
                loop {
                    let pulled = tokio::time::timeout(Duration::from_secs(10), pulls.pull_buffer())
                        .await
                        .expect("a frame within ten seconds");
                    match pulled {
                        Pulled::Buffer(buffer) => {
                            let pts = buffer.metadata().pts.nanos() / 1_000_000;
                            if pts >= from {
                                return pts;
                            }
                        }
                        Pulled::Ended(_) => panic!("a live stream ended"),
                        Pulled::Empty | Pulled::Flushing => tokio::task::yield_now().await,
                    }
                }
            }
        };
        let to_edge = || Event::Seek(SeekEvent::new(SegmentFormat::Time, SeekPosition::end(0)));

        // Joined three back from the end of 0..6, and then not read: the
        // pipeline fills, and the broadcast leaves it behind.
        assert_eq!(landing(0).await, starts(3));
        // The gate is for seeks to a position; this is not one.
        let gated = SeekEvent::new(SegmentFormat::Time, SeekPosition::end(0));
        assert!(!handle.seek(gated).await);
        // Move the broadcast on and send the seek, with the origin held
        // until the source has taken it: it answers nobody meanwhile, so
        // the fetch task being replaced cannot find the new window first
        // and go there by itself, ahead of the flush.
        let mut done = Vec::new();
        let pulls = &pulls;
        let mut jump = async |first: usize, published: usize, events: Vec<Event>| {
            let mut origin = origin.lock().unwrap();
            origin.first = first;
            origin.published = published;
            for event in events {
                assert!(handle.send_event_upstream(event).await);
            }
            let deadline = Instant::now() + Duration::from_secs(10);
            let taken = done.len();
            while done.len() == taken {
                assert!(Instant::now() < deadline, "the seek was never taken");
                // Taking frames meanwhile: a sink waiting for room in its
                // queue is not looking at its seeks. They are the old
                // position's — nothing new can be fetched while the origin
                // is held.
                let _ = tokio::time::timeout(Duration::from_millis(2), pulls.pull_buffer()).await;
                while let Some(message) = bus.poll() {
                    if let MessageKind::SeekDone {
                        source, position, ..
                    } = message.kind
                    {
                        done.push((source, position));
                    }
                }
            }
        };
        jump(40, 50, vec![to_edge()]).await;
        assert_eq!(landing(starts(47)).await, starts(47), "three back from 50");
        // The pads' segment begins at the first frame of the edge, and the
        // content clock starts again there.
        assert_eq!(
            segments.lock().unwrap().last(),
            Some(&(starts(47) as i64, 0))
        );

        // A seek to a *time* is refused by the source — after the demuxer,
        // which now knows its source counts in time, has passed it on and
        // is waiting for an answer. The next seek to the edge is not that
        // answer: its segment must not be shaped around five seconds
        // nobody went to.
        let refused = SeekEvent::new_time(ClockTime::from_secs(5));
        jump(50, 60, vec![Event::Seek(refused), to_edge()]).await;
        assert_eq!(landing(starts(57)).await, starts(57));
        assert_eq!(
            segments.lock().unwrap().last(),
            Some(&(starts(57) as i64, 0))
        );
        // Still a stream: the frames after the landing follow it.
        assert_eq!(landing(0).await, starts(57) + 1000 / FPS);

        // Each seek to the edge was answered once, by the source, and the
        // seek to a time by nobody.
        assert_eq!(
            done,
            [("hls".to_string(), Some(0)), ("hls".to_string(), Some(0))]
        );
        handle.stop();
    }

    /// #346, end to end: `hlssrc → tsdemux → appsink`, sought in time.
    ///
    /// Two clocks are in play and the test keeps them apart on purpose. The
    /// fixture's timestamps start at **one second** — a transport stream's
    /// clock starts wherever the encoder's did — while the playlist, like
    /// every playlist, starts at zero. A seek, the reported position and the
    /// duration are all on the playlist's axis; the buffers keep the
    /// stream's own timestamps, and the segment says how one maps onto the
    /// other.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_seek_through_the_demuxer_is_in_content_time() {
        use crate::elements::{AppSink, Pulled, TsDemuxElement};
        use crate::event::{SeekEvent, SeekFlags};
        use crate::pipeline::probe::{PadRef, ProbeData, ProbeReturn, ProbeType};
        use crate::pipeline::{Executor, Pipeline};

        const ORIGIN_MS: u64 = 1_000;
        const SEGMENTS: u64 = 150;
        // Long, on purpose. A source that has read everything is gone, and
        // a seek sent to it then is sent to nobody: what is left after
        // each seek here has to be more than the channels between the
        // source and the sink can hold, or whether the source is still
        // there for the next seek is a matter of scheduling. Forty
        // segments were not enough — fifteen remained after the first seek,
        // which is one link's worth, and on a loaded machine it finished.
        let origin = finished(SEGMENTS);
        let server = serve_origin(origin.clone());
        let src = open(&server, config().with_name("hls")).await;

        let mut pipeline = Pipeline::new();
        let src = pipeline.add_async_source("hls", src);
        let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
        let sink = AppSink::with_max_buffers(4);
        let pulls = sink.handle();
        let snk = pipeline.add_async_sink("sink", sink);
        pipeline.link(src, demux).unwrap();
        pipeline.link_pads(demux, "video", snk, "sink").unwrap();

        // Every segment the sink is handed: (start, stream time), in ms.
        let segments = Arc::new(Mutex::new(Vec::<(i64, i64)>::new()));
        let seen = segments.clone();
        let _ = pipeline.add_probe(PadRef::sink(snk), ProbeType::EVENT_DOWN, move |data| {
            if let ProbeData::Event(Event::Segment(segment)) = data {
                seen.lock()
                    .unwrap()
                    .push((segment.start / 1_000_000, segment.position / 1_000_000));
            }
            ProbeReturn::Ok
        });

        let mut handle = Executor::new().start(&mut pipeline).unwrap();
        let mut bus = handle.take_bus().unwrap();
        assert!(handle.seekable(), "a finished presentation seeks");
        // A hundred and fifty times "0.400", added up in floating point:
        // a minute, give or take the last bit.
        let length = handle.duration().nanos() / 1_000_000;
        assert!(length.abs_diff(SEGMENTS * 400) <= 1, "{length} ms");

        // The next frame's timestamp in ms; `None` at the end.
        let pull = || async {
            loop {
                let pulled = tokio::time::timeout(Duration::from_secs(10), pulls.pull_buffer())
                    .await
                    .expect("a frame within ten seconds");
                match pulled {
                    Pulled::Buffer(buffer) => {
                        return Some(buffer.metadata().pts.nanos() / 1_000_000);
                    }
                    Pulled::Ended(_) => return None,
                    Pulled::Empty | Pulled::Flushing => tokio::task::yield_now().await,
                }
            }
        };
        // The landing of a seek: the first frame at or past `from`, with
        // everything still queued from before it let go.
        let landing = |from: u64, until: u64| {
            let pull = &pull;
            async move {
                loop {
                    let pts = pull().await.expect("the stream goes on");
                    if (from..until).contains(&pts) {
                        return pts;
                    }
                }
            }
        };
        // Exactly the completions posted so far, as (who, position in ms).
        let completions = |bus: &mut crate::pipeline::bus::Bus| {
            let mut done = Vec::new();
            while let Some(message) = bus.poll() {
                if let MessageKind::SeekDone {
                    source,
                    format,
                    position,
                    ..
                } = message.kind
                {
                    assert_eq!(format, SegmentFormat::Time);
                    done.push((source, position.map(|p| p / 1_000_000)));
                }
            }
            done
        };

        // From the top: the first frame carries the stream's own timestamp,
        // and the segment says that is position zero.
        assert_eq!(pull().await, Some(ORIGIN_MS));
        assert_eq!(segments.lock().unwrap().as_slice(), [(1_000, 0)]);
        // So the position is how far into the content, not the timestamp —
        // a handful of frames in, where the raw timestamp is past a second.
        let position = handle.position().nanos() / 1_000_000;
        assert!(position < 500, "position {position} ms is a timestamp");

        // Forward, to 10.1 s of content: segment 25, which starts at 10.0.
        let flags = SeekFlags::FLUSH | SeekFlags::KEY_UNIT;
        let seek = SeekEvent::new_time(ClockTime::from_millis(10_100)).with_flags(flags);
        assert!(handle.seek(seek).await);
        // Data starts at the segment's first frame: 10.0 s in, stamped 11.0.
        assert_eq!(landing(10_000, 20_000).await, 11_000);
        // One completion, the source's, at its landing in content time.
        assert_eq!(completions(&mut bus), [("hls".to_string(), Some(10_000))]);
        // And the pads' segment begins at the *request* — 10.1 s, stamped
        // 11.1 — so a decoder drops the hundred milliseconds before it.
        assert_eq!(segments.lock().unwrap().last(), Some(&(11_100, 10_100)));
        let position = handle.position().nanos() / 1_000_000;
        assert!(
            (10_000..10_700).contains(&position),
            "position {position} ms"
        );

        // Backward, and asked for exactly: no different.
        let seek = SeekEvent::new_time(ClockTime::from_millis(2_100))
            .with_flags(flags | SeekFlags::ACCURATE);
        assert!(handle.seek(seek).await);
        assert_eq!(landing(0, 10_000).await, 3_000);
        assert_eq!(completions(&mut bus), [("hls".to_string(), Some(2_000))]);
        assert_eq!(segments.lock().unwrap().last(), Some(&(3_100, 2_100)));
        let position = handle.position().nanos() / 1_000_000;
        assert!((2_000..2_700).contains(&position), "position {position} ms");

        // It plays on from there to the end of the presentation.
        let mut last = 0;
        while let Some(pts) = pull().await {
            last = pts;
        }
        assert_eq!(last, ORIGIN_MS + SEGMENTS * 400 - 40, "the last frame");
        handle.wait().await.unwrap();
        assert!(completions(&mut bus).is_empty());
    }

    /// A source that produces nothing until it is told to, and says when it
    /// has been asked to seek: what makes "before the first buffer" a state
    /// a test can be in, rather than a race it hopes to win.
    struct Gated {
        inner: HlsSrc,
        open: Arc<std::sync::atomic::AtomicBool>,
        asked: Arc<std::sync::atomic::AtomicBool>,
        /// Wait *inside* `produce` for the gate, instead of answering
        /// "nothing yet". A source loop looks at its seeks between calls,
        /// so a seek that arrives meanwhile is seen only after this call
        /// has returned its buffer — the seek overtaken by the stream's
        /// opening, rather than the other way round.
        hold: bool,
        /// Set once `produce` has been entered: the moment from which a
        /// seek is one that arrives *during* the call.
        inside: Arc<std::sync::atomic::AtomicBool>,
        /// In `hold` mode, a seek is not answered until this is set: the
        /// test sets it when what was produced has got where it was going.
        answer: Arc<std::sync::atomic::AtomicBool>,
    }

    impl AsyncSource for Gated {
        fn set_output_budget(&mut self, budget: OutputBudget) {
            self.inner.set_output_budget(budget);
        }

        async fn produce(&mut self, ctx: &mut ProduceContext<'_>) -> Result<ProduceResult> {
            self.inside.store(true, Ordering::Release);
            while !self.open.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(5)).await;
                if !self.hold {
                    return Ok(ProduceResult::WouldBlock);
                }
            }
            self.inner.produce(ctx).await
        }

        fn name(&self) -> &str {
            self.inner.name()
        }

        fn is_seekable(&self) -> bool {
            self.inner.is_seekable()
        }

        fn handle_upstream_event(&mut self, event: &Event) -> EventResult {
            if self.hold {
                // And do not answer yet: the buffer just produced is on its
                // way down, and it has to get there before the seek's flush
                // is sent after it. `block_in_place`, because the demuxer's
                // task was just woken into this worker's own slot, and a
                // worker that merely sleeps takes it along.
                tokio::task::block_in_place(|| {
                    let deadline = Instant::now() + Duration::from_secs(10);
                    while !self.answer.load(Ordering::Acquire) && Instant::now() < deadline {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                });
            }
            let answer = self.inner.handle_upstream_event(event);
            self.asked.store(true, Ordering::Release);
            answer
        }

        fn query_duration(&self) -> Option<DurationQuery> {
            self.inner.query_duration()
        }
    }

    /// A seek before anything has played — which is what resuming where a
    /// film was left off is. Nothing has told the demuxer what its source
    /// counts in yet, and it has no data to estimate from; the seek still
    /// has to arrive at the source as what it is, and land as any other.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_seek_before_the_first_buffer_lands_like_any_other() {
        use crate::elements::{AppSink, Pulled, TsDemuxElement};
        use crate::event::{SeekEvent, SeekFlags};
        use crate::pipeline::probe::{PadRef, ProbeData, ProbeReturn, ProbeType};
        use crate::pipeline::{Executor, Pipeline};
        use std::sync::atomic::AtomicBool;

        let origin = finished(40);
        let server = serve_origin(origin.clone());
        let (open_gate, asked) = (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        );
        let src = Gated {
            inner: open(&server, config().with_name("hls")).await,
            open: open_gate.clone(),
            asked: asked.clone(),
            hold: false,
            inside: Default::default(),
            answer: Default::default(),
        };

        let mut pipeline = Pipeline::new();
        let src = pipeline.add_async_source("hls", src);
        let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
        let sink = AppSink::with_max_buffers(4);
        let pulls = sink.handle();
        let snk = pipeline.add_async_sink("sink", sink);
        pipeline.link(src, demux).unwrap();
        pipeline.link_pads(demux, "video", snk, "sink").unwrap();
        let segments = Arc::new(Mutex::new(Vec::<(i64, i64)>::new()));
        let seen = segments.clone();
        let _ = pipeline.add_probe(PadRef::sink(snk), ProbeType::EVENT_DOWN, move |data| {
            if let ProbeData::Event(Event::Segment(segment)) = data {
                seen.lock()
                    .unwrap()
                    .push((segment.start / 1_000_000, segment.position / 1_000_000));
            }
            ProbeReturn::Ok
        });

        let mut handle = Executor::new().start(&mut pipeline).unwrap();
        let mut bus = handle.take_bus().unwrap();
        let seek = SeekEvent::new_time(ClockTime::from_millis(10_100))
            .with_flags(SeekFlags::FLUSH | SeekFlags::KEY_UNIT | SeekFlags::ACCURATE);
        assert!(handle.seek(seek).await);
        let deadline = Instant::now() + Duration::from_secs(10);
        while !asked.load(Ordering::Acquire) {
            assert!(
                Instant::now() < deadline,
                "the seek never reached the source"
            );
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        open_gate.store(true, Ordering::Release);

        // The first frame out is the landing: nothing from the top.
        let first = loop {
            let pulled = tokio::time::timeout(Duration::from_secs(10), pulls.pull_buffer())
                .await
                .expect("a frame within ten seconds");
            match pulled {
                Pulled::Buffer(buffer) => break buffer.metadata().pts.nanos() / 1_000_000,
                Pulled::Ended(_) => panic!("ended with nothing played"),
                Pulled::Empty | Pulled::Flushing => tokio::task::yield_now().await,
            }
        };
        assert_eq!(first, 11_000);
        // One segment, the seek's — begun at the request, on both axes.
        assert_eq!(segments.lock().unwrap().as_slice(), [(11_100, 10_100)]);
        let mut done = Vec::new();
        while let Some(message) = bus.poll() {
            if let MessageKind::SeekDone {
                source, position, ..
            } = message.kind
            {
                done.push((source, position.map(|p| p / 1_000_000)));
            }
        }
        assert_eq!(done, [("hls".to_string(), Some(10_000))]);
        handle.stop();
    }

    /// A finished presentation with a break in it — an advertisement
    /// spliced in front of a film, each with its own clock. The timestamps
    /// leap at the join; the position does not, because the content did
    /// not: it is as far into the playlist as it was a frame ago. And a
    /// seek past the join lands by the playlist's time, on timestamps from
    /// the far side of it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_position_runs_on_through_a_break_in_the_timestamps() {
        use crate::elements::{AppSink, Pulled, TsDemuxElement};
        use crate::event::{SeekEvent, SeekFlags};
        use crate::pipeline::probe::{PadRef, ProbeData, ProbeReturn, ProbeType};
        use crate::pipeline::{Executor, Pipeline};

        // Five segments stamped from 1 s, then a hundred and fifty stamped
        // from 50 s — enough of them that the source is still reading when
        // the seek below is sent (see the test above for why that needs
        // saying).
        let track = || {
            TsMuxConfig::new().add_track(TsMuxTrack::new(VIDEO_PID, TsMuxStreamType::H264).video())
        };
        let (mut ad, mut film) = (TsMux::new(track()), TsMux::new(track()));
        let mut segments: Vec<Vec<u8>> = (0..5).map(|i| ts_segment(&mut ad, i, 1_000)).collect();
        segments.extend((0..150).map(|i| ts_segment(&mut film, i, 50_000)));
        let origin = Arc::new(Mutex::new(Origin {
            published: segments.len(),
            segments,
            ended: true,
            extinf: Some(0.4),
            discontinuities: vec![5],
            ..Default::default()
        }));
        let server = serve_origin(origin.clone());
        let src = open(&server, config().with_name("hls")).await;

        let mut pipeline = Pipeline::new();
        let src = pipeline.add_async_source("hls", src);
        let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
        let sink = AppSink::with_max_buffers(4);
        let pulls = sink.handle();
        let snk = pipeline.add_async_sink("sink", sink);
        pipeline.link(src, demux).unwrap();
        pipeline.link_pads(demux, "video", snk, "sink").unwrap();
        let segments = Arc::new(Mutex::new(Vec::<(i64, i64)>::new()));
        let seen = segments.clone();
        let _ = pipeline.add_probe(PadRef::sink(snk), ProbeType::EVENT_DOWN, move |data| {
            if let ProbeData::Event(Event::Segment(segment)) = data {
                seen.lock()
                    .unwrap()
                    .push((segment.start / 1_000_000, segment.position / 1_000_000));
            }
            ProbeReturn::Ok
        });
        let handle = Executor::new().start(&mut pipeline).unwrap();

        let pull = || async {
            loop {
                let pulled = tokio::time::timeout(Duration::from_secs(10), pulls.pull_buffer())
                    .await
                    .expect("a frame within ten seconds");
                match pulled {
                    Pulled::Buffer(buffer) => {
                        return Some(buffer.metadata().pts.nanos() / 1_000_000);
                    }
                    Pulled::Ended(_) => return None,
                    Pulled::Empty | Pulled::Flushing => tokio::task::yield_now().await,
                }
            }
        };

        // Across the join. The position never goes back, and never leaps
        // the forty-seven seconds the timestamps do.
        let mut before = 0;
        loop {
            let pts = pull().await.expect("the film follows the advertisement");
            let position = handle.position().nanos() / 1_000_000;
            assert!(
                position >= before,
                "the position went back: {before} → {position}"
            );
            assert!(
                position < 10_000,
                "the position took a timestamp's leap: {position}"
            );
            before = position;
            if pts >= 50_400 {
                break;
            }
        }
        // The film's segment begins at its own first timestamp and says
        // that is two seconds in — to within the frame the advertisement
        // ended on, which is all the old timeline can vouch for.
        assert_eq!(
            segments.lock().unwrap().as_slice(),
            [(1_000, 0), (50_000, 1_960)]
        );

        // A seek to 3 s of content: the eighth segment, which starts 2.8 s
        // in and is stamped 50.8 s.
        let seek = SeekEvent::new_time(ClockTime::from_millis(3_000))
            .with_flags(SeekFlags::FLUSH | SeekFlags::KEY_UNIT);
        // Further on first, so that the seek back is one.
        while pull().await.expect("still playing") < 52_000 {}
        assert!(handle.seek(seek).await);
        let landed = loop {
            let pts = pull().await.expect("the stream goes on");
            if pts < 52_000 {
                break pts;
            }
        };
        assert_eq!(landed, 50_800);
        assert_eq!(segments.lock().unwrap().last(), Some(&(51_000, 3_000)));
        handle.stop();
    }

    /// The other order: the seek is on its way up while the stream's
    /// opening segment and first buffer are on their way down, and they
    /// pass each other. The demuxer has passed the seek on and is waiting
    /// for the source's answer when a Time segment arrives — the opening
    /// one. It is not the answer, and what arrives with it is the top of
    /// the stream, not the landing: the answer is what follows the seek's
    /// own flush.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_opening_segment_is_not_taken_for_a_seeks_answer() {
        use crate::elements::{AppSink, Pulled, TsDemuxElement};
        use crate::event::{SeekEvent, SeekFlags};
        use crate::pipeline::probe::{PadRef, ProbeData, ProbeReturn, ProbeType};
        use crate::pipeline::{Executor, Pipeline};
        use std::sync::atomic::AtomicBool;

        let origin = finished(40);
        let server = serve_origin(origin.clone());
        let open_gate = Arc::new(AtomicBool::new(false));
        let asked = Arc::new(AtomicBool::new(false));
        let inside = Arc::new(AtomicBool::new(false));
        // Set when the sink has been handed its first segment — which is
        // when the stream's opening has made it all the way down.
        let arrived = Arc::new(AtomicBool::new(false));
        let src = Gated {
            inner: open(&server, config().with_name("hls")).await,
            open: open_gate.clone(),
            asked: asked.clone(),
            hold: true,
            inside: inside.clone(),
            answer: arrived.clone(),
        };

        let mut pipeline = Pipeline::new();
        let src = pipeline.add_async_source("hls", src);
        let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
        let sink = AppSink::with_max_buffers(4);
        let pulls = sink.handle();
        let snk = pipeline.add_async_sink("sink", sink);
        pipeline.link(src, demux).unwrap();
        pipeline.link_pads(demux, "video", snk, "sink").unwrap();
        let segments = Arc::new(Mutex::new(Vec::<(i64, i64)>::new()));
        let (seen, there) = (segments.clone(), arrived.clone());
        let _ = pipeline.add_probe(PadRef::sink(snk), ProbeType::EVENT_DOWN, move |data| {
            if let ProbeData::Event(Event::Segment(segment)) = data {
                seen.lock()
                    .unwrap()
                    .push((segment.start / 1_000_000, segment.position / 1_000_000));
                there.store(true, Ordering::Release);
            }
            ProbeReturn::Ok
        });

        let mut handle = Executor::new().start(&mut pipeline).unwrap();
        let mut bus = handle.take_bus().unwrap();
        // Not before the source is inside `produce`, waiting on the gate:
        // a source looks at its seeks at the top of its loop, and one that
        // is already there when the loop first runs is simply handled
        // first — the other test's order, not this one's.
        let deadline = Instant::now() + Duration::from_secs(10);
        while !inside.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline, "the source never started");
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        // Now the seek goes up to the demuxer, is passed on, and waits at
        // the source.
        let seek = SeekEvent::new_time(ClockTime::from_millis(10_100))
            .with_flags(SeekFlags::FLUSH | SeekFlags::KEY_UNIT | SeekFlags::ACCURATE);
        assert!(handle.seek(seek).await);
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(
            !asked.load(Ordering::Acquire),
            "the source is still in produce"
        );
        // Now the stream opens — segment, first buffer — and only then
        // does the source get to the seek.
        open_gate.store(true, Ordering::Release);

        let landed = loop {
            let pulled = tokio::time::timeout(Duration::from_secs(10), pulls.pull_buffer())
                .await
                .expect("a frame within ten seconds");
            match pulled {
                Pulled::Buffer(buffer) => {
                    let pts = buffer.metadata().pts.nanos() / 1_000_000;
                    if pts >= 11_000 {
                        break pts;
                    }
                }
                Pulled::Ended(_) => panic!("ended before the landing"),
                Pulled::Empty | Pulled::Flushing => tokio::task::yield_now().await,
            }
        };
        assert_eq!(landed, 11_000);
        // What opened the stream opened it as the top of the stream; the
        // seek's segment is the second one, behind its flush.
        assert_eq!(
            segments.lock().unwrap().as_slice(),
            [(1_000, 0), (11_100, 10_100)]
        );
        let mut done = Vec::new();
        while let Some(message) = bus.poll() {
            if let MessageKind::SeekDone {
                source, position, ..
            } = message.kind
            {
                done.push((source, position.map(|p| p / 1_000_000)));
            }
        }
        assert_eq!(done, [("hls".to_string(), Some(10_000))]);
        handle.stop();
    }

    /// A seek without `FLUSH` moves the source and throws nothing away
    /// downstream — and what the source had fetched but not handed over is
    /// its own to let go, like a file's unread bytes.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_seek_without_flush_takes_effect_where_the_source_is_reading() {
        let origin = finished(8);
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config()).await;
        let segments = origin.lock().unwrap().segments.clone();

        // Into the first segment, and no further.
        let mut played = Played::default();
        play(&mut src, &mut played, |p| !p.bytes.is_empty()).await;
        let before = played.bytes.len();
        let answer = src.handle_upstream_event(&seek_to(2.0, crate::event::SeekFlags::KEY_UNIT));
        assert!(matches!(
            answer,
            EventResult::Handled {
                position: Some(2_000_000_000)
            }
        ));

        play(&mut src, &mut played, |p| p.ended).await;
        // What had been produced is still what was produced, and it is the
        // top of the stream; everything after it is from the landing on.
        let old: Vec<u8> = segments.concat();
        assert_eq!(played.bytes[..before], old[..before]);
        assert_eq!(played.bytes[before..], segments[5..].concat());
        assert_eq!(played.disconts, vec![before], "and it says so");
    }

    /// #347: a segment the origin has announced is asked for before it is
    /// listed, and not again once it is.
    ///
    /// The playlist lists four segments and names the next two. Joined two
    /// from the end — hints counted — that is the first hint: the segment
    /// being made now. Every later reload lists as a segment what the one
    /// before it hinted at, and none of them is fetched a second time.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_hinted_segment_is_played_before_it_is_listed_and_fetched_once() {
        let origin = origin(10, 4);
        origin.lock().unwrap().hints = 2;
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config().with_low_latency(true)).await;
        let stats = src.control();

        let through = |last: usize| {
            let origin = origin.clone();
            move |played: &Played| {
                let expected: usize = origin.lock().unwrap().segments[4..=last]
                    .iter()
                    .map(Vec::len)
                    .sum();
                played.bytes.len() >= expected
            }
        };
        // Segments 4 and 5, which no playlist has listed yet.
        let mut played = Played::default();
        play(&mut src, &mut played, through(5)).await;
        assert_eq!(segment_requests(&origin), vec![4, 5]);
        assert_eq!(stats.segments_prefetched(), 2);

        // The broadcast goes on: 4 and 5 are listed now, 6 and 7 hinted.
        origin.lock().unwrap().published = 6;
        play(&mut src, &mut played, through(7)).await;
        // And ends: everything is listed, nothing is hinted.
        {
            let mut origin = origin.lock().unwrap();
            origin.published = 10;
            origin.ended = true;
        }
        play(&mut src, &mut played, |p| p.ended).await;

        let expected = origin.lock().unwrap().segments[4..].concat();
        assert_eq!(played.bytes, expected, "each segment once, in order");
        assert_eq!(segment_requests(&origin), (4..10).collect::<Vec<_>>());
        assert!(played.disconts.is_empty(), "{:?}", played.disconts);
        assert!(warnings(&played).is_empty(), "{:?}", warnings(&played));
        // 4 to 7 were hints when they were asked for; 8 and 9 never were.
        assert_eq!(stats.segments_prefetched(), 4);
    }

    /// An origin stops hinting whenever it likes — Twitch sends no hints
    /// during a stitched advertisement — and then its playlist ends before
    /// the segments already started from earlier hints. That is not a
    /// playlist that went backwards. Read as one, three such reloads in a
    /// row are "the stream restarted", and the window is played again.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_playlist_that_stops_hinting_has_not_gone_backwards() {
        let origin = origin(10, 4);
        origin.lock().unwrap().hints = 2;
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config().with_low_latency(true)).await;
        let stats = src.control();

        let through = |last: usize| {
            let origin = origin.clone();
            move |played: &Played| {
                let expected: usize = origin.lock().unwrap().segments[4..=last]
                    .iter()
                    .map(Vec::len)
                    .sum();
                played.bytes.len() >= expected
            }
        };
        // 4 and 5 on a hint, ahead of any listing.
        let mut played = Played::default();
        play(&mut src, &mut played, through(5)).await;

        // Now the hints stop, and the listing has not caught up: the
        // playlist ends at 4, two short of what has been started. For a
        // good many reloads — more than it takes to call a restart.
        origin.lock().unwrap().hints = 0;
        let seen = stats.reloads();
        let deadline = Instant::now() + Duration::from_secs(20);
        while stats.reloads() < seen + 6 {
            assert!(Instant::now() < deadline, "the source stopped reloading");
            let mut ctx = ProduceContext::without_buffer();
            assert!(
                !matches!(src.produce(&mut ctx).await, Ok(ProduceResult::OwnBuffer(_))),
                "something was played again"
            );
        }

        // The listing catches up and goes on, and so does the stream —
        // from where it was.
        {
            let mut origin = origin.lock().unwrap();
            origin.published = 10;
            origin.ended = true;
        }
        play(&mut src, &mut played, |p| p.ended).await;
        let expected = origin.lock().unwrap().segments[4..].concat();
        assert_eq!(played.bytes, expected, "each segment once, in order");
        assert_eq!(segment_requests(&origin), (4..10).collect::<Vec<_>>());
        assert!(played.disconts.is_empty(), "{:?}", played.disconts);
        assert!(warnings(&played).is_empty(), "{:?}", warnings(&played));
    }

    /// A hinted segment is sent as it is encoded, and what has arrived of
    /// it leaves as it arrives: the point of asking early. Here the origin
    /// sends the first kilobyte and then nothing — a segment still being
    /// made — and that kilobyte is out of the source regardless.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_head_of_a_segment_still_being_made_is_not_held_back() {
        let origin = origin(10, 4);
        {
            let mut origin = origin.lock().unwrap();
            origin.hints = 1;
            origin.stalling = vec![(4, 1_024)];
        }
        let server = serve_origin(origin.clone());
        let config = config().with_low_latency(true).with_live_edge(1);
        let mut src = open(&server, config).await;

        let mut played = Played::default();
        play(&mut src, &mut played, |p| p.bytes.len() >= 1_024).await;
        let whole = origin.lock().unwrap().segments[4].clone();
        assert!(whole.len() > 2_048, "the segment is longer than its head");
        assert_eq!(played.bytes, whole[..1_024]);
        assert!(!played.ended && played.error.is_none());
    }

    /// Without `with_low_latency` a hint is a vendor tag like any other:
    /// the playlist ends where its segments do, and is joined three back.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn hints_are_ignored_unless_asked_for() {
        let origin = origin(10, 4);
        origin.lock().unwrap().hints = 2;
        let server = serve_origin(origin.clone());
        let mut src = open(&server, config()).await;
        let stats = src.control();

        let listed: usize = origin.lock().unwrap().segments[1..4]
            .iter()
            .map(Vec::len)
            .sum();
        let mut played = Played::default();
        play(&mut src, &mut played, |p| p.bytes.len() >= listed).await;
        // Until a reload or two has come and gone: the hints are still
        // there, and still not acted on.
        let deadline = Instant::now() + Duration::from_secs(10);
        while stats.reloads() < 2 {
            assert!(Instant::now() < deadline, "no reload");
            let mut ctx = ProduceContext::without_buffer();
            let _ = src.produce(&mut ctx).await;
        }
        assert_eq!(segment_requests(&origin), vec![1, 2, 3]);
        assert_eq!(stats.segments_prefetched(), 0);
    }

    // ---- fragmented MP4 (#348) -------------------------------------------

    const FMP4_INIT: &[u8] = include_bytes!("../../../tests/fixtures/fmp4/h264/init.mp4");
    const FMP4_SEGMENTS: [&[u8]; 2] = [
        include_bytes!("../../../tests/fixtures/fmp4/h264/seg0.m4s"),
        include_bytes!("../../../tests/fixtures/fmp4/h264/seg1.m4s"),
    ];

    /// The ffmpeg-made presentation in `tests/fixtures/fmp4/h264`, served
    /// with `playlist` as its playlist. Returns what was asked for, too.
    fn serve_fmp4(playlist: &str) -> (TestServer, Arc<Mutex<Vec<String>>>) {
        let playlist = playlist.to_string();
        let log = Arc::new(Mutex::new(Vec::new()));
        let asked = log.clone();
        let server = serve_with(move |request: &Request| {
            asked.lock().unwrap().push(request.path.clone());
            match request.path.as_str() {
                "/v/playlist.m3u8" => Response::ok(playlist.clone()),
                "/v/init.mp4" | "/v/again.mp4" => Response::ok(FMP4_INIT.to_vec()),
                "/v/seg0.m4s" => Response::ok(FMP4_SEGMENTS[0].to_vec()),
                "/v/seg1.m4s" => Response::ok(FMP4_SEGMENTS[1].to_vec()),
                _ => Response::not_found(),
            }
        });
        (server, log)
    }

    const FMP4_PLAYLIST: &str = "#EXTM3U\n#EXT-X-VERSION:7\n#EXT-X-TARGETDURATION:1\n\
        #EXT-X-MEDIA-SEQUENCE:0\n#EXT-X-PLAYLIST-TYPE:VOD\n#EXT-X-MAP:URI=\"init.mp4\"\n\
        #EXTINF:1.000000,\nseg0.m4s\n#EXTINF:1.000000,\nseg1.m4s\n#EXT-X-ENDLIST\n";

    async fn open_fmp4(server: &TestServer) -> HlsSrc {
        HlsSrc::open(format!("http://{}/v/playlist.m3u8", server.addr), config())
            .await
            .expect("the source opens")
    }

    /// A fragmented-MP4 presentation is the initialization segment and then
    /// the segments, as one stream of bytes — and the source says which
    /// container it is, because that is which demuxer goes behind it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_fragmented_mp4_presentation_opens_with_its_init_segment() {
        let (server, log) = serve_fmp4(FMP4_PLAYLIST);
        let mut src = open_fmp4(&server).await;
        assert_eq!(src.container(), Container::FragmentedMp4);
        assert_eq!(src.control().container(), Container::FragmentedMp4);

        let mut played = Played::default();
        play(&mut src, &mut played, |p| p.ended).await;
        assert!(played.error.is_none(), "{:?}", played.error);
        let expected = [FMP4_INIT, FMP4_SEGMENTS[0], FMP4_SEGMENTS[1]].concat();
        assert_eq!(played.bytes, expected);
        // Asked for once, not once a segment.
        let inits = log
            .lock()
            .unwrap()
            .iter()
            .filter(|p| p.ends_with("init.mp4"))
            .count();
        assert_eq!(inits, 1);

        // A transport-stream presentation says so too.
        let ts = finished(2);
        let server = serve_origin(ts);
        assert_eq!(open(&server, config()).await.container(), Container::MpegTs);
    }

    /// After anything that makes a demuxer forget what it was reading — a
    /// discontinuity, a seek — it is told again what it is reading: the
    /// initialization segment is sent ahead of the next segment, from the
    /// copy in hand.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_init_segment_is_sent_again_after_a_break_and_after_a_seek() {
        let broken = FMP4_PLAYLIST.replace(
            "#EXTINF:1.000000,\nseg1.m4s",
            "#EXT-X-DISCONTINUITY\n#EXTINF:1.000000,\nseg1.m4s",
        );
        let (server, log) = serve_fmp4(&broken);
        let mut src = open_fmp4(&server).await;
        let mut played = Played::default();
        play(&mut src, &mut played, |p| p.ended).await;
        let expected = [FMP4_INIT, FMP4_SEGMENTS[0], FMP4_INIT, FMP4_SEGMENTS[1]].concat();
        assert_eq!(played.bytes, expected);
        // The flag is on the init segment: the first bytes of the break.
        assert_eq!(
            played.disconts,
            vec![FMP4_INIT.len() + FMP4_SEGMENTS[0].len()]
        );

        // A seek into the second segment: init, then that segment.
        let answer = src.handle_upstream_event(&seek_to(1.5, crate::event::SeekFlags::FLUSH));
        assert!(matches!(
            answer,
            EventResult::Handled {
                position: Some(1_000_000_000)
            }
        ));
        let mut played = Played::default();
        play(&mut src, &mut played, |p| p.ended).await;
        assert_eq!(played.bytes, [FMP4_INIT, FMP4_SEGMENTS[1]].concat());
        assert_eq!(played.disconts, vec![0]);
        // Fetched once more for the seek: the task it restarted has no
        // copy. Not once per segment.
        let inits = log
            .lock()
            .unwrap()
            .iter()
            .filter(|p| p.ends_with("init.mp4"))
            .count();
        assert_eq!(inits, 2);
    }

    /// A playlist can change its initialization segment part way down — a
    /// new encoding, new tracks. Whatever it now is goes ahead of the first
    /// segment that needs it, with nothing else to announce it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_changed_init_segment_is_sent_where_it_changes() {
        let changed = FMP4_PLAYLIST.replace(
            "#EXTINF:1.000000,\nseg1.m4s",
            "#EXT-X-MAP:URI=\"again.mp4\"\n#EXTINF:1.000000,\nseg1.m4s",
        );
        let (server, log) = serve_fmp4(&changed);
        let mut src = open_fmp4(&server).await;
        let mut played = Played::default();
        play(&mut src, &mut played, |p| p.ended).await;
        let expected = [FMP4_INIT, FMP4_SEGMENTS[0], FMP4_INIT, FMP4_SEGMENTS[1]].concat();
        assert_eq!(played.bytes, expected);
        assert!(
            played.disconts.is_empty(),
            "a new map is not a discontinuity"
        );
        let log = log.lock().unwrap();
        assert_eq!(log.iter().filter(|p| p.ends_with("/init.mp4")).count(), 1);
        assert_eq!(log.iter().filter(|p| p.ends_with("/again.mp4")).count(), 1);
    }

    /// An init segment can be a byte range of a larger file — and a server,
    /// or a cache in front of it, is free to ignore the range and send the
    /// file. What is sent ahead of the segments is the range all the same:
    /// cut out of whatever came, not the whole of it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_init_segments_byte_range_is_kept_to_when_the_server_ignores_it() {
        // One file: sixteen bytes of something else, the init segment, and
        // then the rest of a film. This server answers any request for it
        // with all of it, whatever range was asked for.
        let whole: Vec<u8> = [
            &[0xEEu8; 16][..],
            FMP4_INIT,
            FMP4_SEGMENTS[0],
            FMP4_SEGMENTS[1],
        ]
        .concat();
        let playlist = FMP4_PLAYLIST.replace(
            "#EXT-X-MAP:URI=\"init.mp4\"",
            &format!(
                "#EXT-X-MAP:URI=\"whole.mp4\",BYTERANGE=\"{}@16\"",
                FMP4_INIT.len()
            ),
        );
        let ranges = Arc::new(Mutex::new(Vec::new()));
        let asked = ranges.clone();
        let server = serve_with(move |request: &Request| match request.path.as_str() {
            "/v/playlist.m3u8" => Response::ok(playlist.clone()),
            "/v/whole.mp4" => {
                asked.lock().unwrap().push(request.range_start);
                Response::ok(whole.clone())
            }
            "/v/seg0.m4s" => Response::ok(FMP4_SEGMENTS[0].to_vec()),
            "/v/seg1.m4s" => Response::ok(FMP4_SEGMENTS[1].to_vec()),
            _ => Response::not_found(),
        });
        let mut src = open_fmp4(&server).await;
        let mut played = Played::default();
        play(&mut src, &mut played, |p| p.ended).await;
        assert!(played.error.is_none(), "{:?}", played.error);
        assert_eq!(
            played.bytes,
            [FMP4_INIT, FMP4_SEGMENTS[0], FMP4_SEGMENTS[1]].concat(),
            "the init segment and nothing around it"
        );
        // It did ask for the range.
        assert_eq!(ranges.lock().unwrap().as_slice(), [Some(16)]);
    }

    /// A presentation kept in one file, each segment a byte range of it
    /// (#371). What is played is the ranges, whatever the server makes of
    /// being asked for them: honoured; ignored, with the whole file sent
    /// each time; or honoured at the start only, with the file sent from
    /// there to its end.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_segments_byte_range_is_kept_to_whatever_the_server_sends() {
        let segments = segments(3);
        // Something that is no segment's in front, as an init segment or
        // an index would be.
        let whole: Vec<u8> = [&[0xEEu8; 48][..], &segments.concat()].concat();
        let mut playlist = String::from("#EXTM3U\n#EXT-X-VERSION:4\n#EXT-X-TARGETDURATION:1\n");
        let mut offset = 48;
        for segment in &segments {
            playlist.push_str(&format!(
                "#EXTINF:0.400,\n#EXT-X-BYTERANGE:{}@{offset}\nwhole.ts\n",
                segment.len()
            ));
            offset += segment.len();
        }
        playlist.push_str("#EXT-X-ENDLIST\n");

        #[derive(Clone, Copy, Debug)]
        enum Server {
            Honours,
            Ignores,
            OpenEnded,
        }
        for kind in [Server::Honours, Server::Ignores, Server::OpenEnded] {
            let (file, list) = (whole.clone(), playlist.clone());
            let lengths: Vec<usize> = segments.iter().map(Vec::len).collect();
            // By where it starts, not by which request it is: two downloads
            // are in flight, and they need not arrive in order.
            let sizes: std::collections::HashMap<usize, usize> = lengths
                .iter()
                .scan(48usize, |at, len| {
                    let start = *at;
                    *at += len;
                    Some((start, *len))
                })
                .collect();
            let asked = Arc::new(Mutex::new(Vec::new()));
            let log = asked.clone();
            let server = serve_with(move |request: &Request| match request.path.as_str() {
                "/v/playlist.m3u8" => Response::ok(list.clone()),
                "/v/whole.ts" => {
                    let start = request.range_start.unwrap_or(0) as usize;
                    log.lock().unwrap().push(request.range_start);
                    match kind {
                        Server::Honours => {
                            Response::status(206, file[start..start + sizes[&start]].to_vec())
                        }
                        Server::Ignores => Response::ok(file.clone()),
                        Server::OpenEnded => Response::status(206, file[start..].to_vec()),
                    }
                }
                _ => Response::not_found(),
            });
            let mut src = HlsSrc::open(format!("http://{}/v/playlist.m3u8", server.addr), config())
                .await
                .unwrap();
            let mut played = Played::default();
            play(&mut src, &mut played, |p| p.ended).await;
            assert!(played.error.is_none(), "{kind:?}: {:?}", played.error);
            assert!(
                played.bytes == segments.concat(),
                "{kind:?}: {} bytes played, {} in the segments",
                played.bytes.len(),
                segments.concat().len()
            );
            assert_eq!(src.control().segments_fetched(), 3, "{kind:?}");
            // The range was asked for each time, in order.
            let mut starts = asked.lock().unwrap().clone();
            starts.sort();
            let expected: Vec<Option<u64>> = lengths
                .iter()
                .scan(48u64, |at, len| {
                    let start = *at;
                    *at += *len as u64;
                    Some(Some(start))
                })
                .collect();
            assert_eq!(starts, expected, "{kind:?}");
        }
    }

    /// A range that lies past the end of what the server has is a segment
    /// that is not there — said so, not played as nothing.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_byte_range_past_the_end_of_the_file_fails_the_segment() {
        let segment = segments(1).remove(0);
        let playlist = format!(
            "#EXTM3U\n#EXT-X-VERSION:4\n#EXT-X-TARGETDURATION:1\n\
             #EXTINF:0.400,\n#EXT-X-BYTERANGE:{len}@0\nwhole.ts\n\
             #EXTINF:0.400,\n#EXT-X-BYTERANGE:{len}@{past}\nwhole.ts\n#EXT-X-ENDLIST\n",
            len = segment.len(),
            past = segment.len() * 4
        );
        let file = segment.clone();
        let server = serve_with(move |request: &Request| match request.path.as_str() {
            "/v/playlist.m3u8" => Response::ok(playlist.clone()),
            // The whole file, whatever was asked for.
            "/v/whole.ts" => Response::ok(file.clone()),
            _ => Response::not_found(),
        });
        let mut src = HlsSrc::open(format!("http://{}/v/playlist.m3u8", server.addr), config())
            .await
            .unwrap();
        let mut played = Played::default();
        play(&mut src, &mut played, |p| p.ended || p.error.is_some()).await;
        assert_eq!(played.bytes, segment, "the first one is whole");
        let error = played.error.expect("on demand, a hole is an error");
        assert!(error.contains("byte range starts past the end"), "{error}");
    }

    /// Without its initialization segment a fragment cannot be read, so a
    /// presentation whose init segment cannot be had fails saying which
    /// file that was.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_missing_init_segment_is_named() {
        let (server, _) = serve_fmp4(&FMP4_PLAYLIST.replace("init.mp4", "gone.mp4"));
        let mut src = HlsSrc::open(
            format!("http://{}/v/playlist.m3u8", server.addr),
            config().with_segment_retries(0),
        )
        .await
        .unwrap();
        let mut played = Played::default();
        play(&mut src, &mut played, |p| p.ended || p.error.is_some()).await;
        let error = played.error.expect("it fails");
        assert!(error.contains("initialization segment"), "{error}");
        assert!(error.contains("gone.mp4"), "{error}");
        assert!(played.bytes.is_empty());
    }

    /// Everything a pad delivers until its stream ends, as timestamps in
    /// milliseconds.
    #[cfg(feature = "mp4-demux")]
    async fn drain_pad(pulls: &crate::elements::AppSinkHandle) -> Vec<u64> {
        use crate::elements::Pulled;
        let mut seen = Vec::new();
        loop {
            let pulled = tokio::time::timeout(Duration::from_secs(10), pulls.pull_buffer())
                .await
                .expect("a buffer within ten seconds");
            match pulled {
                Pulled::Buffer(buffer) => seen.push(buffer.metadata().pts.nanos() / 1_000_000),
                Pulled::Ended(_) => return seen,
                Pulled::Empty | Pulled::Flushing => tokio::task::yield_now().await,
            }
        }
    }

    /// `source → fmp4demux → an AppSink per pad`.
    #[cfg(feature = "mp4-demux")]
    fn fmp4_pipeline(
        src: impl AsyncSource + 'static,
    ) -> (
        crate::pipeline::Pipeline,
        crate::elements::AppSinkHandle,
        crate::elements::AppSinkHandle,
    ) {
        use crate::elements::{AppSink, FMp4Demux};
        let mut pipeline = crate::pipeline::Pipeline::new();
        let src = pipeline.add_async_source("hls", src);
        let demux = pipeline.add_demuxer("fmp4demux", FMp4Demux::new());
        let video = AppSink::with_max_buffers(64);
        let video_pulls = video.handle();
        let video = pipeline.add_async_sink("video", video);
        let audio = AppSink::with_max_buffers(128);
        let audio_pulls = audio.handle();
        let audio = pipeline.add_async_sink("audio", audio);
        pipeline.link(src, demux).unwrap();
        pipeline.link_pads(demux, "video", video, "sink").unwrap();
        pipeline.link_pads(demux, "audio", audio, "sink").unwrap();
        (pipeline, video_pulls, audio_pulls)
    }

    /// End to end: `hlssrc → fmp4demux → sinks`, every sample of both
    /// tracks, a length, and a position that counts from the top.
    #[cfg(feature = "mp4-demux")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_fragmented_mp4_presentation_plays_through_its_demuxer() {
        use crate::pipeline::Executor;

        let (server, _) = serve_fmp4(FMP4_PLAYLIST);
        let (mut pipeline, video, audio) = fmp4_pipeline(open_fmp4(&server).await);
        let handle = Executor::new().start(&mut pipeline).unwrap();
        assert!(handle.seekable());
        assert_eq!(handle.duration(), ClockTime::from_secs(2));

        let (video, audio) = tokio::join!(drain_pad(&video), drain_pad(&audio));
        assert_eq!(video.len(), 50);
        assert_eq!(audio.len(), 95);
        // In decode order, so with B-frames not in presentation order: the
        // first frame decoded is the one shown at 80 ms.
        assert_eq!(video[0], 80);
        assert_eq!(*video.iter().max().unwrap(), 2_040);
        // Content time: the stream's first timestamp is position zero, so
        // its last is just under two seconds — the presentation's length.
        let position = handle.position().nanos() / 1_000_000;
        assert!(
            (1_900..=2_000).contains(&position),
            "position {position} ms"
        );
        handle.wait().await.unwrap();
    }

    /// And a seek, taken before anything has played — which is a film
    /// resumed where it was left, and the one way to seek in a presentation
    /// this short before it is over.
    #[cfg(feature = "mp4-demux")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_fragmented_mp4_presentation_seeks_in_content_time() {
        use crate::event::{SeekEvent, SeekFlags};
        use crate::pipeline::Executor;
        use std::sync::atomic::AtomicBool;

        let (server, _) = serve_fmp4(FMP4_PLAYLIST);
        let (open_gate, asked) = (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        );
        let src = Gated {
            inner: open_fmp4(&server).await,
            open: open_gate.clone(),
            asked: asked.clone(),
            hold: false,
            inside: Default::default(),
            answer: Default::default(),
        };
        let (mut pipeline, video, audio) = fmp4_pipeline(src);
        let mut handle = Executor::new().start(&mut pipeline).unwrap();
        let mut bus = handle.take_bus().unwrap();

        let seek = SeekEvent::new_time(ClockTime::from_millis(1_200))
            .with_flags(SeekFlags::FLUSH | SeekFlags::KEY_UNIT);
        assert!(handle.seek(seek).await);
        let deadline = Instant::now() + Duration::from_secs(10);
        while !asked.load(Ordering::Acquire) {
            assert!(
                Instant::now() < deadline,
                "the seek never reached the source"
            );
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        open_gate.store(true, Ordering::Release);

        let (video, audio) = tokio::join!(drain_pad(&video), drain_pad(&audio));
        handle.wait().await.unwrap();
        // The second segment and nothing else: its twenty-five frames, from
        // the keyframe at its top.
        assert_eq!(video.len(), 25, "{video:?}");
        assert_eq!(video[0], 1_080);
        assert!(audio.iter().all(|pts| *pts >= 1_000), "{audio:?}");
        assert!(audio.len() >= 45);

        let mut done = Vec::new();
        while let Some(message) = bus.poll() {
            if let MessageKind::SeekDone { position, .. } = message.kind {
                done.push(position);
            }
        }
        assert_eq!(
            done,
            [Some(1_000_000_000)],
            "the segment's start, in content time"
        );
    }

    /// #360: a presentation whose sound is a rendition of its own — packed
    /// audio beside a transport stream with no sound in it, as YouTube
    /// serves every stream.
    mod rendition {
        use super::*;
        use crate::codec::adts::AdtsConfig;

        /// The module's configuration, sound on: a rendition is played only
        /// when asked for.
        fn config() -> HlsSrcConfig {
            super::config().with_audio(AudioSelect::Auto)
        }

        /// ADTS frames in a rendition segment: 18 × 1024 samples at 48 kHz
        /// is 384 ms, a little under the 400 ms a segment lasts, so the
        /// timestamps never step back at a join.
        const FRAMES: u64 = 18;

        /// Segment `index` of the rendition: the timestamp tag, then the
        /// frames, on the clock `ts_segment` uses.
        fn packed_segment(index: u64, base_ms: u64) -> Vec<u8> {
            let config = AdtsConfig {
                object_type: 2,
                frequency_index: 3,
                channel_configuration: 2,
            };
            let ms = base_ms + index * FRAMES_PER_SEGMENT * 1000 / FPS;
            let mut out = crate::codec::id3::timestamp_tag(ms * 90);
            for frame in 0..FRAMES {
                out.extend_from_slice(&config.header(40).unwrap());
                out.extend(std::iter::repeat_n((index * FRAMES + frame) as u8, 40));
            }
            out
        }

        const MASTER: &str = "#EXTM3U\n\
            #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"233\",NAME=\"Default\",DEFAULT=YES,AUTOSELECT=YES,URI=\"audio.m3u8\"\n\
            #EXT-X-STREAM-INF:BANDWIDTH=2000000,CODECS=\"avc1.4D401F,mp4a.40.2\",RESOLUTION=1280x720,AUDIO=\"233\"\n\
            video.m3u8\n";

        /// A presentation as an origin serves it, moved by hand.
        struct Show {
            video: Vec<Vec<u8>>,
            audio: Vec<Vec<u8>>,
            /// Segments behind `#EXT-X-DISCONTINUITY`, in both playlists.
            breaks: Vec<usize>,
            /// How many segments are listed, and whether that is all.
            listed: usize,
            ended: bool,
            /// The rendition's playlist answers 404.
            no_audio: bool,
            /// The rendition's first media sequence number: two playlists
            /// need not number their segments alike.
            audio_sequence: u64,
            log: Vec<String>,
        }

        impl Show {
            fn finished(count: u64) -> Arc<Mutex<Self>> {
                Arc::new(Mutex::new(Self {
                    video: segments(count),
                    audio: (0..count).map(|i| packed_segment(i, 1_000)).collect(),
                    breaks: Vec::new(),
                    listed: count as usize,
                    ended: true,
                    no_audio: false,
                    audio_sequence: 0,
                    log: Vec::new(),
                }))
            }

            fn playlist(&self, dir: &str) -> String {
                let first = if dir == "a" { self.audio_sequence } else { 0 };
                let mut text = format!(
                    "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:1\n#EXT-X-MEDIA-SEQUENCE:{first}\n"
                );
                for index in 0..self.listed {
                    if self.breaks.contains(&index) {
                        text.push_str("#EXT-X-DISCONTINUITY\n");
                    }
                    text.push_str(&format!("#EXTINF:0.400,\n{dir}/{index}.ts\n"));
                }
                if self.ended {
                    text.push_str("#EXT-X-ENDLIST\n");
                }
                text
            }
        }

        fn serve_show(show: Arc<Mutex<Show>>) -> TestServer {
            serve_with(move |request: &Request| {
                let mut show = show.lock().unwrap();
                show.log.push(request.path.clone());
                let path = request.path.as_str();
                let segment = |prefix: &str| {
                    path.strip_prefix(prefix)
                        .and_then(|n| n.strip_suffix(".ts"))
                        .and_then(|n| n.parse::<usize>().ok())
                };
                match path {
                    "/show/master.m3u8" => Response::ok(MASTER),
                    "/show/video.m3u8" => Response::ok(show.playlist("v")),
                    "/show/audio.m3u8" if show.no_audio => Response::not_found(),
                    "/show/audio.m3u8" => Response::ok(show.playlist("a")),
                    _ => match (segment("/show/v/"), segment("/show/a/")) {
                        (Some(i), _) if i < show.video.len() => Response::ok(show.video[i].clone()),
                        (_, Some(i)) if i < show.audio.len() => Response::ok(show.audio[i].clone()),
                        _ => Response::not_found(),
                    },
                }
            })
        }

        async fn open_show(server: &TestServer, config: HlsSrcConfig) -> HlsSrc {
            HlsSrc::open(format!("http://{}/show/master.m3u8", server.addr), config)
                .await
                .expect("the source opens")
        }

        /// One buffer out of the source.
        #[derive(Debug)]
        struct Got {
            stream: u32,
            /// The discontinuity sequence, on a buffer that begins a segment.
            timeline: Option<u64>,
            discont: bool,
            bytes: Vec<u8>,
        }

        /// Everything the source produces, to the end.
        async fn gather(src: &mut HlsSrc) -> (Vec<Got>, Vec<String>) {
            let (mut bus, post) = crate::pipeline::bus::Bus::new();
            let mut got = Vec::new();
            let mut warnings = Vec::new();
            let deadline = Instant::now() + Duration::from_secs(20);
            loop {
                assert!(
                    Instant::now() < deadline,
                    "the stream stopped making progress"
                );
                let mut ctx = ProduceContext::without_buffer();
                ctx.set_bus(post.clone());
                let produced = src.produce(&mut ctx).await;
                while let Some(message) = bus.poll() {
                    if let MessageKind::Warning { warning, .. } = message.kind {
                        warnings.push(warning);
                    }
                }
                match produced.expect("the stream plays") {
                    ProduceResult::OwnBuffer(buffer) => {
                        let meta = buffer.metadata();
                        assert_eq!(meta.pts, ClockTime::NONE);
                        got.push(Got {
                            stream: meta.stream_id,
                            timeline: meta.get::<u64>(m3u8::DISCONTINUITY_SEQUENCE).copied(),
                            discont: meta.is_discont(),
                            bytes: buffer.as_bytes().to_vec(),
                        });
                    }
                    ProduceResult::WouldBlock => {}
                    ProduceResult::Eos => break,
                    other => panic!("unexpected {other:?}"),
                }
            }
            (got, warnings)
        }

        /// One stream's bytes, put back together.
        fn stream(got: &[Got], id: u32) -> Vec<u8> {
            got.iter()
                .filter(|g| g.stream == id)
                .flat_map(|g| g.bytes.iter().copied())
                .collect()
        }

        /// Where segments begin, in the order they were sent: (stream,
        /// timeline).
        fn starts(got: &[Got]) -> Vec<(u32, u64)> {
            got.iter()
                .filter_map(|g| Some((g.stream, g.timeline?)))
                .collect()
        }

        #[tokio::test]
        async fn the_sound_goes_ahead_of_the_picture_a_segment_at_a_time() {
            let show = Show::finished(3);
            let server = serve_show(show.clone());
            let mut src = open_show(&server, config()).await;
            let audio = src
                .control()
                .audio()
                .cloned()
                .expect("a rendition is played");
            assert_eq!(audio.name, "Default");
            assert_eq!(audio.group, "233");

            let (got, warnings) = gather(&mut src).await;
            let show = show.lock().unwrap();
            assert_eq!(stream(&got, 0), show.video.concat());
            assert_eq!(stream(&got, 1), show.audio.concat());
            assert_eq!(
                starts(&got),
                [(1, 0), (0, 0), (1, 0), (0, 0), (1, 0), (0, 0)]
            );
            assert!(got.iter().all(|g| !g.discont));
            assert!(warnings.is_empty(), "{warnings:?}");
        }

        #[tokio::test]
        async fn both_streams_cross_a_discontinuity_and_say_onto_which_timeline() {
            let show = Show::finished(4);
            show.lock().unwrap().breaks = vec![2];
            let server = serve_show(show.clone());
            let mut src = open_show(&server, config()).await;

            let (got, _) = gather(&mut src).await;
            assert_eq!(
                starts(&got),
                [
                    (1, 0),
                    (0, 0),
                    (1, 0),
                    (0, 0),
                    (1, 1),
                    (0, 1),
                    (1, 1),
                    (0, 1)
                ]
            );
            let flagged: Vec<_> = got
                .iter()
                .filter(|g| g.discont)
                .map(|g| (g.stream, g.timeline))
                .collect();
            assert_eq!(flagged, [(1, Some(1)), (0, Some(1))]);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_seek_lands_both_streams_on_the_same_segment() {
            use crate::event::SeekFlags;
            let show = Show::finished(6);
            let server = serve_show(show.clone());
            let mut src = open_show(&server, config()).await;

            // 1.0 s is in segment 2, which starts at 0.8 s.
            let answer = src.handle_upstream_event(&seek_to(1.0, SeekFlags::FLUSH));
            let EventResult::Handled { position } = answer else {
                panic!("the seek was not handled");
            };
            assert_eq!(position, Some(800_000_000));

            let (got, _) = gather(&mut src).await;
            let show = show.lock().unwrap();
            assert_eq!(stream(&got, 0), show.video[2..].concat());
            assert_eq!(stream(&got, 1), show.audio[2..].concat());
            assert_eq!(starts(&got)[..2], [(1, 0), (0, 0)]);
            // Each stream's first buffer says it does not follow on.
            for id in [0, 1] {
                let first = got.iter().find(|g| g.stream == id).unwrap();
                assert!(first.discont, "stream {id}");
            }
            assert_eq!(got.iter().filter(|g| g.discont).count(), 2);
        }

        #[tokio::test]
        async fn a_rendition_that_will_not_load_leaves_the_picture_and_says_so() {
            let show = Show::finished(2);
            show.lock().unwrap().no_audio = true;
            let server = serve_show(show.clone());
            let mut src = open_show(&server, config()).await;
            assert!(src.control().audio().is_none());

            let (got, warnings) = gather(&mut src).await;
            assert!(got.iter().all(|g| g.stream == 0));
            assert_eq!(stream(&got, 0), show.lock().unwrap().video.concat());
            assert!(
                warnings
                    .iter()
                    .any(|w| w.contains("\"Default\"") && w.contains("no sound")),
                "{warnings:?}"
            );
        }

        /// Off — the default — fetches the variant alone, and says the
        /// stream is silent: its sound is in the rendition left unread.
        #[tokio::test]
        async fn with_the_audio_off_only_the_variant_is_fetched() {
            let show = Show::finished(2);
            let server = serve_show(show.clone());
            let mut src = open_show(&server, HlsSrcConfig::default()).await;
            assert!(src.control().audio().is_none());

            let (got, warnings) = gather(&mut src).await;
            assert!(got.iter().all(|g| g.stream == 0));
            assert!(
                matches!(&warnings[..], [w] if w.contains("audio is off") && w.contains("no sound")),
                "{warnings:?}"
            );
            let show = show.lock().unwrap();
            assert!(!show.log.iter().any(|path| path.contains("audio")));
        }

        /// Live, each playlist is followed by its own follower, reloaded on
        /// its own schedule — and the two still come out a segment at a
        /// time, sound first.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_live_presentation_keeps_its_two_streams_in_step() {
            let show = Show::finished(8);
            {
                let mut show = show.lock().unwrap();
                show.listed = 3;
                show.ended = false;
            }
            let server = serve_show(show.clone());
            let mut src = open_show(&server, config().with_start(HlsStart::Beginning)).await;
            assert!(src.is_live());

            let publisher = {
                let show = show.clone();
                tokio::spawn(async move {
                    for listed in 4..=8 {
                        tokio::time::sleep(Duration::from_millis(150)).await;
                        show.lock().unwrap().listed = listed;
                    }
                    show.lock().unwrap().ended = true;
                })
            };
            let (got, warnings) = gather(&mut src).await;
            publisher.await.unwrap();

            let show = show.lock().unwrap();
            assert_eq!(stream(&got, 0), show.video.concat());
            assert_eq!(stream(&got, 1), show.audio.concat());
            assert_eq!(starts(&got), [(1, 0), (0, 0)].repeat(8));
            assert!(warnings.is_empty(), "{warnings:?}");
        }

        /// Live, with no dates, the lanes are ordered by position — and
        /// they stay in step across a seek to the live edge, which starts
        /// both lanes again, when their playlists number the same moment
        /// thousands apart (#360). Out of step, one lane would lose every
        /// tie and be waited for, a target duration each time.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn lanes_numbered_apart_stay_in_step_across_a_seek_to_the_edge() {
            use crate::event::{SeekEvent, SeekFlags, SeekPosition, SegmentFormat};
            let show = Show::finished(10);
            {
                let mut show = show.lock().unwrap();
                show.listed = 4;
                show.ended = false;
                show.audio_sequence = 5_000;
            }
            let server = serve_show(show.clone());
            let mut src = open_show(&server, config().with_start(HlsStart::Beginning)).await;
            assert!(src.is_live());

            // Two segments of each, from the top.
            let mut before = Vec::new();
            let deadline = Instant::now() + Duration::from_secs(10);
            while starts(&before).len() < 4 {
                assert!(Instant::now() < deadline, "the stream did not start");
                let mut ctx = ProduceContext::without_buffer();
                if let ProduceResult::OwnBuffer(buffer) =
                    src.produce(&mut ctx).await.expect("the stream plays")
                {
                    let meta = buffer.metadata();
                    before.push(Got {
                        stream: meta.stream_id,
                        timeline: meta.get::<u64>(m3u8::DISCONTINUITY_SEQUENCE).copied(),
                        discont: meta.is_discont(),
                        bytes: buffer.as_bytes().to_vec(),
                    });
                }
            }
            assert_eq!(starts(&before), [(1, 0), (0, 0), (1, 0), (0, 0)]);

            // The broadcast moves on; the viewer goes to the edge, three
            // back from 7: segment 4 of the picture, 5004 of the sound.
            show.lock().unwrap().listed = 7;
            let edge = SeekEvent::new(SegmentFormat::Time, SeekPosition::end(0))
                .with_flags(SeekFlags::FLUSH);
            assert!(matches!(
                src.handle_upstream_event(&Event::Seek(edge)),
                EventResult::Handled { .. }
            ));
            let publisher = {
                let show = show.clone();
                tokio::spawn(async move {
                    for listed in 8..=10 {
                        tokio::time::sleep(Duration::from_millis(150)).await;
                        show.lock().unwrap().listed = listed;
                    }
                    show.lock().unwrap().ended = true;
                })
            };
            let (got, warnings) = gather(&mut src).await;
            publisher.await.unwrap();

            let show = show.lock().unwrap();
            assert_eq!(stream(&got, 0), show.video[4..].concat());
            assert_eq!(stream(&got, 1), show.audio[4..].concat());
            assert_eq!(starts(&got), [(1, 0), (0, 0)].repeat(6));
            assert_eq!(src.misaligned, 0, "a lane was waited out");
            assert!(warnings.is_empty(), "{warnings:?}");
        }

        /// The whole way: through `TsDemuxElement`, the rendition's frames
        /// reach the audio pad stamped from their tags, and the picture's
        /// reach the video pad.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn the_rendition_reaches_the_audio_pad() {
            use crate::elements::{AppSink, Pulled, TsDemuxElement};
            use crate::pipeline::{Executor, Pipeline};

            const SEGMENTS: u64 = 5;
            let show = Show::finished(SEGMENTS);
            let server = serve_show(show.clone());
            let src = open_show(&server, config()).await;

            let mut pipeline = Pipeline::new();
            let src = pipeline.add_async_source("hls", src);
            let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
            let video = AppSink::with_max_buffers(8);
            let audio = AppSink::with_max_buffers(8);
            let (pictures, sounds) = (video.handle(), audio.handle());
            let video = pipeline.add_async_sink("video", video);
            let audio = pipeline.add_async_sink("audio", audio);
            pipeline.link(src, demux).unwrap();
            pipeline.link_pads(demux, "video", video, "sink").unwrap();
            pipeline.link_pads(demux, "audio", audio, "sink").unwrap();
            let _handle = Executor::new().start(&mut pipeline).unwrap();

            async fn stamps(sink: crate::elements::AppSinkHandle) -> Vec<ClockTime> {
                let mut out = Vec::new();
                loop {
                    let pulled = tokio::time::timeout(Duration::from_secs(10), sink.pull_buffer())
                        .await
                        .expect("a buffer within ten seconds");
                    match pulled {
                        Pulled::Buffer(buffer) => out.push(buffer.metadata().pts),
                        Pulled::Ended(_) => return out,
                        Pulled::Empty | Pulled::Flushing => tokio::task::yield_now().await,
                    }
                }
            }
            let (pictures, sounds) = tokio::join!(stamps(pictures), stamps(sounds));

            assert_eq!(pictures.len() as u64, SEGMENTS * FRAMES_PER_SEGMENT);
            assert_eq!(sounds.len() as u64, SEGMENTS * FRAMES);
            assert_eq!(pictures[0], ClockTime::from_millis(1_000));
            assert_eq!(sounds[0], ClockTime::from_millis(1_000));
            assert!(sounds.windows(2).all(|w| w[0] < w[1]), "{sounds:?}");
            // The last segment's sound starts where its picture does.
            let last = (SEGMENTS - 1) * FRAMES_PER_SEGMENT * 1000 / FPS;
            assert_eq!(
                sounds[((SEGMENTS - 1) * FRAMES) as usize],
                ClockTime::from_millis(1_000 + last)
            );
        }
    }
}
