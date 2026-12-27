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
    /// Where it was served from. A signed address is a credential: do not
    /// log it whole.
    pub fn url(&self) -> &str {
        &self.url
    }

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
    /// `NAME` — what to ask for with [`AudioSelect::Named`].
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
    pub(super) parts_started: AtomicU64,
    pub(super) reloads: AtomicU64,
    pub(super) blocking_reloads: AtomicU64,
    pub(super) discontinuities: AtomicU64,
    /// Sequence number of the segment being emitted; `u64::MAX` before any.
    pub(super) media_sequence: AtomicU64,
    /// `PROGRAM-DATE-TIME` of the segment being emitted, Unix ns; 0 = none.
    pub(super) program_date_time: AtomicU64,
    /// What the fetch task has started and not yet handed on: what the
    /// buffer level is counted from ([`HlsSrcHandle::buffered`]).
    pub(super) ahead: Mutex<Ahead>,
    /// How far into a finished presentation what was handed on reaches,
    /// ns of playlist time; `u64::MAX` when that is not known.
    pub(super) handed_on: AtomicU64,
}

/// The segments of one fetch task that have started downloading and have
/// not been handed on whole, in order.
#[derive(Default)]
pub(super) struct Ahead {
    /// Which fetch task's: a seek or a jump to the live edge starts a new
    /// one, and a follower of the old one that has not stopped yet — an
    /// abort lands at its next await, perhaps on another thread — must not
    /// count into the new one's list.
    generation: u64,
    pending: VecDeque<Arc<Pending>>,
    /// How many downloads the task holds at once: the one being forwarded
    /// and those queued behind it.
    places: usize,
    /// The follower has started the last segment of a finished playlist.
    all_started: bool,
}

/// A segment whose download has started and that has not been handed on
/// whole: shared by the follower that started it, the job downloading it
/// and the forwarder sending it on.
pub(super) struct Pending {
    /// `EXTINF`, seconds.
    duration: f64,
    /// When its request was made: what its pace is measured from.
    started: Instant,
    /// Bytes of the segment received so far.
    pub(super) received: AtomicU64,
    /// Bytes it will have, when the answer said (its length, or the byte
    /// range asked for); 0 when it did not.
    pub(super) expected: AtomicU64,
    /// Bytes of it handed on towards the pipeline.
    pub(super) forwarded: AtomicU64,
    /// Its download is over: whole, or failed — either way nothing more of
    /// it is waited for.
    pub(super) done: AtomicBool,
}

impl Pending {
    fn new(duration: f64) -> Arc<Self> {
        Arc::new(Self {
            duration: if duration.is_finite() {
                duration.max(0.0)
            } else {
                0.0
            },
            started: Instant::now(),
            received: AtomicU64::new(0),
            expected: AtomicU64::new(0),
            forwarded: AtomicU64::new(0),
            done: AtomicBool::new(false),
        })
    }
}

/// What [`HlsCounters::level`] measures of one lane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Level {
    /// Seconds downloaded and not yet handed on.
    pub(super) ahead: f64,
    /// Seconds of playing before the forwarding catches up with the
    /// downloads, at the pace they are arriving.
    pub(super) runway: f64,
    /// Every place is taken by a whole download.
    pub(super) full: bool,
    /// Nothing more will be downloaded.
    pub(super) complete: bool,
}

/// A segment as [`measure`] reads it: one moment of a [`Pending`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Snapshot {
    /// Seconds of media.
    pub(super) duration: f64,
    pub(super) received: u64,
    /// What it will come to: what arrived, once it is done; what its answer
    /// said, until then; 0 when that is not known.
    pub(super) size: u64,
    pub(super) forwarded: u64,
    pub(super) done: bool,
    /// Seconds since its request was made.
    pub(super) elapsed: f64,
}

/// A download's pace is not believed before it has run this long: the
/// first chunk alone, over the moments since the request, can say
/// anything.
const PACE_AFTER: f64 = 0.5;

/// Measure one lane's `segments`, in order, the first the one being
/// forwarded; `places` is how many the lane holds at once, and
/// `all_started` whether its playlist's last segment is among them.
///
/// The runway is how long forwarding at real time can go on before it
/// reaches a byte not yet downloaded, if every download keeps the pace it
/// has had so far. Forwarding reaches a segment once everything before it
/// has gone, and from then on takes it at one second a second while its
/// download adds `pace` seconds a second; with `pace` under one, it runs
/// out where the two meet — unless the segment ends first. A segment of no
/// known length runs out as soon as it is reached. When nothing runs out,
/// the runway is everything held: past it are segments not yet asked for.
pub(super) fn measure(segments: &[Snapshot], places: usize, all_started: bool) -> Level {
    let mut ahead = 0.0;
    let mut contiguous = true;
    let mut whole = 0;
    // When forwarding reaches the segment in hand, seconds from now.
    let mut reached = 0.0;
    let mut runway = None;
    for segment in segments {
        let forwarded = segment.forwarded.min(segment.received);
        if segment.done {
            whole += 1;
        }
        if segment.size == 0 {
            if !segment.done {
                contiguous = false;
                runway.get_or_insert(reached);
            }
            continue;
        }
        let size = segment.size.max(segment.received) as f64;
        let seconds = |bytes: u64| segment.duration * bytes as f64 / size;
        // Of it, what is downloaded and not forwarded, and what is left
        // to forward.
        let in_hand = seconds(segment.received - forwarded);
        let to_go = seconds(segment.size.max(segment.received) - forwarded);
        if contiguous {
            ahead += in_hand;
            contiguous = segment.done;
        }
        if !segment.done && runway.is_none() {
            let pace = if segment.elapsed >= PACE_AFTER {
                seconds(segment.received) / segment.elapsed
            } else {
                0.0
            };
            if pace < 1.0 {
                let meets = (reached + in_hand) / (1.0 - pace);
                if meets < reached + to_go {
                    runway = Some(meets);
                }
            }
        }
        reached += to_go;
    }
    let all_done = whole == segments.len();
    Level {
        ahead,
        runway: runway.unwrap_or(reached),
        full: all_done && places > 0 && whole >= places,
        complete: all_done && all_started,
    }
}

impl HlsCounters {
    /// A fetch task is starting, with `places` downloads at once: what an
    /// earlier one had started is not ahead of anything now. Returns the
    /// task's generation, which its follower counts its segments under.
    pub(super) fn restart(&self, places: usize) -> u64 {
        self.handed_on.store(u64::MAX, Ordering::Relaxed);
        let mut ahead = self.ahead();
        ahead.generation += 1;
        ahead.pending.clear();
        ahead.places = places;
        ahead.all_started = false;
        ahead.generation
    }

    /// A segment of `duration` seconds is starting to download, for the
    /// fetch task of `generation`.
    pub(super) fn started(&self, generation: u64, duration: f64) -> Arc<Pending> {
        let pending = Pending::new(duration);
        let mut ahead = self.ahead();
        if ahead.generation == generation {
            ahead.pending.push_back(pending.clone());
        }
        pending
    }

    /// The fetch task of `generation` has started the last segment of a
    /// finished playlist.
    pub(super) fn all_started(&self, generation: u64) {
        let mut ahead = self.ahead();
        if ahead.generation == generation {
            ahead.all_started = true;
        }
    }

    /// The share `fraction` of the segment at `place` has been handed on.
    pub(super) fn handed_on(&self, place: &Place, fraction: f64) {
        if let Some(at) = place.at {
            let to = at + place.duration * fraction.clamp(0.0, 1.0);
            self.handed_on
                .store((to.max(0.0) * 1e9) as u64, Ordering::Relaxed);
        }
    }

    /// `pending` has been handed on whole, or given up on.
    pub(super) fn retired(&self, pending: &Arc<Pending>) {
        self.ahead().pending.retain(|p| !Arc::ptr_eq(p, pending));
    }

    fn ahead(&self) -> std::sync::MutexGuard<'_, Ahead> {
        self.ahead
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// How much is downloaded and not yet handed on, and how long that
    /// lasts ([`measure`]).
    pub(super) fn level(&self) -> Level {
        let now = Instant::now();
        let ahead = self.ahead();
        let segments: Vec<Snapshot> = ahead
            .pending
            .iter()
            .map(|segment| {
                // `done` first: a download marked done has stored all it
                // received before it was.
                let done = segment.done.load(Ordering::Acquire);
                let received = segment.received.load(Ordering::Relaxed);
                Snapshot {
                    duration: segment.duration,
                    received,
                    size: if done {
                        received
                    } else {
                        segment.expected.load(Ordering::Relaxed)
                    },
                    forwarded: segment.forwarded.load(Ordering::Relaxed),
                    done,
                    elapsed: now.saturating_duration_since(segment.started).as_secs_f64(),
                }
            })
            .collect();
        measure(&segments, ahead.places, ahead.all_started)
    }

    pub(super) fn new() -> Self {
        Self {
            bytes: RateMeter::new(),
            segments_fetched: AtomicU64::new(0),
            segments_skipped: AtomicU64::new(0),
            segments_retried: AtomicU64::new(0),
            segments_prefetched: AtomicU64::new(0),
            parts_started: AtomicU64::new(0),
            blocking_reloads: AtomicU64::new(0),
            reloads: AtomicU64::new(0),
            discontinuities: AtomicU64::new(0),
            media_sequence: AtomicU64::new(u64::MAX),
            program_date_time: AtomicU64::new(0),
            ahead: Mutex::new(Ahead::default()),
            handed_on: AtomicU64::new(u64::MAX),
        }
    }
}

/// How much of a presentation a source has downloaded ahead of what it has
/// emitted ([`HlsSrcHandle::buffered`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HlsBuffer {
    /// Media downloaded and not yet emitted — of the variant and its audio
    /// rendition, the less: the one that runs out first stops both. Past
    /// the segment being emitted only whole downloads count, so one still
    /// arriving ends it.
    pub ahead: Duration,
    /// How long playing can go on before it catches up with the downloads,
    /// if each keeps the pace it has had: `ahead`, and what the segments
    /// still arriving will have added by the time they are reached — the
    /// least of the two streams', as `ahead` is. At least `ahead`; when
    /// nothing runs out, everything the source holds.
    ///
    /// The measure to wait on: an origin that serves each request at a
    /// fraction of the stream's rate (YouTube) is played from several
    /// downloads at once, and a segment a third downloaded is enough if it
    /// will be whole by the time it is reached.
    pub runway: Duration,
    /// Nothing more will download until some of what is `ahead` is played:
    /// every download the source holds at once
    /// ([`HlsSrcConfig::with_segments_ahead`], and the one being emitted)
    /// is whole. As much as the source will hold, however little that is;
    /// never true with `complete`, which says more.
    pub full: bool,
    /// Every segment to the end of a finished presentation is downloaded:
    /// nothing will be waited for, however little is `ahead`. Never true
    /// of a live one.
    pub complete: bool,
    /// How far into a finished presentation, in its playlist's time, what
    /// the source has emitted reaches — of the two streams, the one behind.
    /// Less the position being played, it is what the pipeline holds in
    /// front of the screen, which `ahead` and `runway` do not count: right
    /// after a pause the source refills the pipeline's queues faster than
    /// real time and its `runway` can run short with seconds still queued.
    /// `None` on a live presentation, whose playlist has no time of its
    /// own, and before anything is emitted.
    pub emitted_to: Option<Duration>,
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
    /// The audio rendition's counters, when one is played.
    pub(super) audio_counters: Option<Arc<HlsCounters>>,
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

    /// Segments whose download completed. A segment played by its parts
    /// is not one ([`parts_started`](Self::parts_started)).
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

    /// Parts of segments asked for, hinted ones included (LL-HLS,
    /// [`HlsSrcConfig::with_low_latency`]).
    pub fn parts_started(&self) -> u64 {
        self.counters.parts_started.load(Ordering::Relaxed)
    }

    /// Playlist reloads asked for as blocking requests: held by the server
    /// until the next part or segment exists (LL-HLS `CAN-BLOCK-RELOAD`).
    pub fn blocking_reloads(&self) -> u64 {
        self.counters.blocking_reloads.load(Ordering::Relaxed)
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

    /// How much is downloaded ahead of what the source has emitted — the
    /// level a player holds a stream that runs dry against, until there is
    /// enough to go on.
    ///
    /// What the pipeline holds past the source is not counted: a few
    /// chunks in its links and what the decoders and the sound device
    /// keep, well under a second. On a live stream at its edge the next
    /// segment does not exist yet, and `ahead` near zero is how a live
    /// stream is played, not a stall.
    pub fn buffered(&self) -> HlsBuffer {
        let lanes = std::iter::once(&self.counters).chain(self.audio_counters.as_ref());
        let levels: Vec<Level> = lanes.map(|counters| counters.level()).collect();
        let complete = levels.iter().all(|level| level.complete);
        // A lane with nothing more to download holds nothing back: unless
        // both are done, the measure is the least of those still
        // downloading.
        // A sum of a playlist's durations is the server's number: `span`
        // answers one too large for a `Duration` with zero, where
        // `from_secs_f64` panicked — in whoever asked, the player's UI (#582).
        // No lane still downloading (the fold's infinity) is zero too.
        let least = |of: fn(&Level) -> f64| {
            span(
                levels
                    .iter()
                    .filter(|level| complete || !level.complete)
                    .map(of)
                    .fold(f64::INFINITY, f64::min),
            )
        };
        let emitted_to = std::iter::once(&self.counters)
            .chain(self.audio_counters.as_ref())
            .map(
                |counters| match counters.handed_on.load(Ordering::Relaxed) {
                    u64::MAX => None,
                    ns => Some(Duration::from_nanos(ns)),
                },
            )
            .try_fold(Duration::MAX, |least, lane| Some(least.min(lane?)));
        HlsBuffer {
            ahead: least(|level| level.ahead),
            runway: least(|level| level.runway),
            full: !complete && levels.iter().all(|level| level.full || level.complete),
            complete,
            emitted_to,
        }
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
