//! What an `HlsSrc` is asked for: which variant, where to start, how to
//! rejoin, which audio.

use super::*;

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
    /// The group's `DEFAULT=YES` rendition, else its first `AUTOSELECT=YES`
    /// one, else the first that has a playlist of its own.
    ///
    /// Note that a group may name no default: YouTube's, when a video has
    /// dubbed tracks, lists every one `DEFAULT=NO,AUTOSELECT=YES` in the
    /// order of their language codes, the original last — and `Auto` then
    /// plays the first, an Arabic dub as often as not. A player that knows
    /// what its viewer speaks says so with [`Languages`](Self::Languages).
    #[default]
    Auto,
    /// The first of these languages that the group offers, in the order
    /// given — a viewer's preferences, best first. A rendition's
    /// `LANGUAGE` is compared case-blind, the whole tag first and then its
    /// primary subtag (`pt-BR` takes `pt-BR` over `pt-PT`, and `en` takes
    /// `en-US`); among several in one language, the `DEFAULT=YES` one,
    /// else the `AUTOSELECT=YES` one, else the first. None offered: as
    /// `Auto`.
    Languages(Vec<String>),
    /// The rendition with this `NAME`, or else as `Auto`. Unlike a
    /// variant's, a substitute is offered: the sound in another language
    /// is a better answer than none.
    Named(String),
    /// None: the variant plays with whatever sound its own segments carry.
    Off,
}

/// A selection as text — the `hlssrc` factory's `audio=`, a command line:
/// `auto`, `off` (or `none`), language tags separated by commas, best
/// first (`fr`, `pt-BR,en`: each two or three letters, then subtags), or
/// anything else, which is a `NAME`.
impl std::str::FromStr for AudioSelect {
    type Err = std::convert::Infallible;

    fn from_str(text: &str) -> std::result::Result<Self, Self::Err> {
        let text = text.trim();
        let languages: Option<Vec<String>> = text
            .split(',')
            .map(str::trim)
            .map(|tag| is_language_tag(tag).then(|| tag.to_string()))
            .collect();
        Ok(match text.to_ascii_lowercase().as_str() {
            "auto" => Self::Auto,
            "off" | "none" => Self::Off,
            _ => match languages {
                Some(languages) => Self::Languages(languages),
                None => Self::Named(text.to_string()),
            },
        })
    }
}

/// Whether `tag` reads as a language tag: two or three letters, then
/// subtags of one to eight letters or digits (`en`, `pt-BR`, `zh-Hant`).
fn is_language_tag(tag: &str) -> bool {
    let mut subtags = tag.split('-');
    let primary = subtags.next().unwrap_or_default();
    (2..=3).contains(&primary.len())
        && primary.chars().all(|c| c.is_ascii_alphabetic())
        && subtags
            .all(|t| (1..=8).contains(&t.len()) && t.chars().all(|c| c.is_ascii_alphanumeric()))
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
    pub(super) variant: VariantSelect,
    pub(super) codecs: Vec<String>,
    pub(super) client: Option<HttpClient>,
    pub(super) headers: Vec<(String, String)>,
    pub(super) start: HlsStart,
    pub(super) rejoin: HlsRejoin,
    pub(super) live_edge: usize,
    pub(super) segments_ahead: usize,
    pub(super) low_latency: bool,
    pub(super) timeout: Duration,
    pub(super) stream_timeout: Option<Duration>,
    pub(super) segment_retries: u32,
    pub(super) reload_interval: Option<Duration>,
    pub(super) chunk_size: usize,
    pub(super) url_refresher: Option<UrlRefresher>,
    pub(super) name: Option<String>,
    pub(super) audio: AudioSelect,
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
            .field("segments_ahead", &self.segments_ahead)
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
            segments_ahead: 1,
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

    /// How many segments to download ahead of the one being fed to the
    /// pipeline, at once. Default 1; at least 1.
    ///
    /// Each is a request of its own, running at the network's pace, so the
    /// memory this costs is up to this many segments. An origin that caps
    /// each request's throughput below the stream's bit rate needs more
    /// than one: YouTube serves many 1080p segments at 1–2 Mb/s each, a
    /// third of what the stream needs — one at a time it plays at 0.8×
    /// real time, four at once at 1.9×. It is also as much as a paused
    /// source holds: [`HlsSrcHandle::buffered`] is `full` once these and
    /// the segment being fed are whole.
    pub fn with_segments_ahead(mut self, segments: usize) -> Self {
        self.segments_ahead = segments.max(1);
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
    /// A Low-Latency HLS playlist is played by its parts (`EXT-X-PART`),
    /// joined `PART-HOLD-BACK` from the end ([`MediaPlaylist::part_edge`]).
    /// The part its `EXT-X-PRELOAD-HINT` names is asked for before it
    /// exists, and the segment the parts add up to is never fetched. Where
    /// the server offers `CAN-BLOCK-RELOAD`, each reload asks for the next
    /// part (`_HLS_msn`, `_HLS_part`) and is held until it exists, in place
    /// of the reload timer. A source that joined by whole segments switches
    /// to parts when it reaches the segment being written.
    ///
    /// On a playlist with neither hints nor parts it changes only where a
    /// live stream is joined.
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
