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

mod config;
mod fetch;
mod handle;
mod order;
mod playlist;

pub use config::*;
use fetch::*;
pub use handle::*;
use order::*;
use playlist::*;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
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
use crate::elements::network::http::{
    POLL_SLICE, name_from_url, parse_content_range_total, partial_start,
};
use crate::elements::network::http_client::{BodyChunk, HttpClient, HttpResponse, redact};
use crate::error::{Error, Result};
use crate::event::{Event, EventResult, SeekSnap, SeekType, SegmentFormat};
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::Metadata;
use crate::pipeline::bus::{MessageKind, StreamInfo};
use crate::pipeline::seek::DurationQuery;
use crate::pipeline::tags::{TagList, TagValue, tag_keys as tags};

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
    /// At this part of this segment, listed or being written (LL-HLS):
    /// what [`MediaPlaylist::part_edge`] says.
    Part(u64, usize),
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
///
/// Where the variant plays parts, so does a rendition that has them, from
/// its own hold-back. One that has none, beside a variant starting on a
/// part of the segment being written, starts with the segment playing then:
/// most often the next it lists, as the variant's is not finished either.
fn rendition_start(variant: &MediaPlaylist, audio: &MediaPlaylist, start: Start) -> Start {
    let sequence = match start {
        Start::At(sequence) => sequence,
        Start::Part(sequence, _) => match audio.part_edge() {
            Some((at, part)) => return Start::Part(at, part),
            None => sequence,
        },
        Start::LiveEdge => return start,
    };
    let first = Start::At(audio.media_sequence);
    // The segment being written has a date too: the variant may start on
    // one of its parts (#347).
    if let Some(date) = variant
        .segment_or_in_progress(sequence)
        .and_then(|s| s.program_date_time)
        && audio.segments.iter().any(|s| s.program_date_time.is_some())
    {
        // The last to start by then; a millisecond's grace for rounding.
        let by = date.saturating_add(1_000_000);
        return match audio
            .segments
            .iter()
            .rev()
            .find(|s| s.program_date_time.is_some_and(|d| d <= by))
        {
            // The last listed, and over by then: what plays then is the
            // next, which is not listed yet.
            Some(last)
                if last.sequence + 1 == audio.end_sequence()
                    && last.program_date_time.is_some_and(|d| {
                        d.saturating_add((last.duration * 1e9) as u64) <= date
                    }) =>
            {
                Start::At(audio.end_sequence())
            }
            Some(s) => Start::At(s.sequence),
            None => first,
        };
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
        // Downloads queued behind the one being forwarded, each under way:
        // `segments_ahead` (see `fetch`).
        let (downloads_tx, downloads) = mpsc::channel(self.config.segments_ahead);
        // What the task this lane belonged to had started is not ahead of
        // anything the new one will play.
        let generation = counters.restart(self.config.segments_ahead + 1);
        let follower = Follower {
            loader: self.loader.clone(),
            config: self.config.clone(),
            media_url: media_url.to_string(),
            playlist: playlist.clone(),
            next_sequence: match start {
                Start::At(sequence) | Start::Part(sequence, _) => sequence,
                // Decided by the playlist the task loads first.
                Start::LiveEdge => playlist.media_sequence,
            },
            part: match start {
                Start::Part(_, part) => Some(part),
                _ => None,
            },
            last_part: None,
            streaming: None,
            to_edge: start == Start::LiveEdge,
            pending_discont: false,
            counters: counters.clone(),
            generation,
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

        let (media_url, playlist, variants, notice, master, rendition, group) = match first {
            Opened::Media(url, playlist) => {
                (url, playlist, Vec::new(), None, None, None, Vec::new())
            }
            Opened::Master(master) => {
                let listed = &master.playlist;
                let (chosen, variants) = choose(listed, &config)?;
                let (rendition, notice) =
                    audio_rendition(listed, &listed.variants[chosen], &config.audio);
                let rendition = rendition.cloned();
                let group: Vec<Rendition> = audio_group(listed, &listed.variants[chosen])
                    .into_iter()
                    .cloned()
                    .collect();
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
                        group,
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
        // Live joins `live_edge` segments back from the end (§6.3.3), or
        // `PART-HOLD-BACK` from it when playing parts; on demand — or when
        // told to — starts at the beginning.
        let start = if live && config.start == HlsStart::Auto {
            match playlist.part_edge().filter(|_| config.low_latency) {
                Some((sequence, part)) => Start::Part(sequence, part),
                None => Start::At(live_edge(&playlist, config.live_edge)),
            }
        } else {
            Start::At(playlist.media_sequence)
        };

        let mut notices: Vec<String> = notice.into_iter().collect();
        let mut audio = None;
        let mut playing = None;
        if let (Some(rendition), Some(master)) = (rendition, &master) {
            match open_rendition(&loader, master, &rendition, &playlist).await {
                Ok((media_url, audio_playlist)) => {
                    tracing::debug!(
                        "hlssrc: audio rendition {:?} ({}), of {} offered",
                        rendition.name,
                        rendition.language.as_deref().unwrap_or("no language"),
                        group.len()
                    );
                    playing = Some(rendition.clone());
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
        let renditions = group
            .iter()
            .map(|r| HlsRenditionInfo {
                name: r.name.clone(),
                language: r.language.clone(),
                group: r.group_id.clone(),
                selected: playing.as_ref() == Some(r),
            })
            .collect();

        let counters = Arc::new(HlsCounters::new());
        let handle = HlsSrcHandle {
            counters: counters.clone(),
            variants: Arc::new(variants),
            master,
            live,
            container: playlist.container(),
            renditions: Arc::new(renditions),
            audio_counters: audio.as_ref().map(|audio| audio.counters.clone()),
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
        let (receivers, task) = launch.spawn(start, notice);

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

#[cfg(test)]
mod tests;
