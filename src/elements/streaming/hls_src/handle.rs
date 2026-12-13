//! What an `HlsSrc` reports while it runs: the master it opened, its variants
//! and renditions, and the handle that reads and steers it.

use super::*;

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
    pub(super) url: String,
    pub(super) playlist: Arc<MasterPlaylist>,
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

/// An audio rendition of the variant's `AUDIO` group (#360): one a source
/// could play beside its variant, and whether it does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HlsRenditionInfo {
    /// `NAME` — what to ask for with [`AudioSelect::Named`](super::AudioSelect::Named).
    pub name: String,
    /// `LANGUAGE`.
    pub language: Option<String>,
    /// `GROUP-ID`: the variant's `AUDIO` group.
    pub group: String,
    /// The one being played.
    pub selected: bool,
}

/// Counters and gauges of a running [`HlsSrc`].
pub(super) struct HlsCounters {
    pub(super) bytes: RateMeter,
    pub(super) segments_fetched: AtomicU64,
    pub(super) segments_skipped: AtomicU64,
    pub(super) segments_retried: AtomicU64,
    pub(super) segments_prefetched: AtomicU64,
    pub(super) reloads: AtomicU64,
    pub(super) discontinuities: AtomicU64,
    /// Sequence number of the segment being emitted; `u64::MAX` before any.
    pub(super) media_sequence: AtomicU64,
    /// `PROGRAM-DATE-TIME` of the segment being emitted, Unix ns; 0 = none.
    pub(super) program_date_time: AtomicU64,
}

impl HlsCounters {
    pub(super) fn new() -> Self {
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
    pub(super) counters: Arc<HlsCounters>,
    pub(super) variants: Arc<Vec<HlsVariantInfo>>,
    pub(super) master: Option<HlsMaster>,
    pub(super) live: bool,
    pub(super) container: Container,
    pub(super) renditions: Arc<Vec<HlsRenditionInfo>>,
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

    /// The audio renditions of the variant's group, in playlist order, with
    /// the one being played marked — a language menu. Empty when the
    /// variant's sound is in its own segments.
    pub fn audio_renditions(&self) -> &[HlsRenditionInfo] {
        &self.renditions
    }

    /// The audio rendition played beside the variant, if there is one
    /// (#360). When there is, the source's buffers are two streams, and
    /// only `TsDemuxElement` reads them.
    pub fn audio(&self) -> Option<&HlsRenditionInfo> {
        self.renditions.iter().find(|r| r.selected)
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
