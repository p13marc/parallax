//! Transport streams: a `.ts` file, or HLS from the network (#350).
//!
//! Both are the same graph behind a different source —
//! `FileSrc`/`HlsSrc → TsDemuxElement → decoders` — and both have the same
//! problem the file containers do not: nothing says up front what is in
//! them. An MP4 has an index; a transport stream has to be read to find out
//! whether it carries sound at all, and at what rate. The pipeline needs
//! both answers before it exists: a sound device is opened with a format,
//! and an audio branch with nothing to play is a master clock that never
//! moves.
//!
//! So the head of the stream is read first, off any pipeline — from the
//! file, or by driving the `HlsSrc` by hand — through a `TsDemux` that is
//! then thrown away, but for a file's byte index, which the pipeline's own
//! demuxer starts with. For HLS those bytes have been taken out of a live
//! stream that cannot be rewound, so [`Replayed`] hands them back before
//! anything new.
//!
//! An HLS presentation may keep its sound in a rendition of its own (#360 —
//! YouTube does): then the source's buffers are two streams, told apart by
//! `stream_id`, and the sound is read from the second one — with
//! [`PackedAudio`], usually, the way `TsDemuxElement` will read it.

use std::collections::VecDeque;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::clock::ClockTime;
use parallax::codec::adts::AdtsHeader;
use parallax::codec::mpa::{self, MpaHeader};
use parallax::control::Controllable;
use parallax::element::{AsyncSource, ProduceContext, ProduceResult};
use parallax::elements::streaming::m3u8::{AUDIO_RENDITION_STREAM, Container};
use parallax::elements::streaming::{
    AudioSelect, HlsMaster, HlsRejoin, HlsSrc, HlsSrcConfig, HlsSrcHandle, HlsStart, VariantSelect,
};
use parallax::elements::{
    FMp4Demux, HttpClient, PackedAudio, TsByteIndex, TsDemux, TsFrame, TsStreamType,
};
use parallax::memory::{OutputArena, OutputBudget, defaults};
use parallax::metadata::Metadata;
use parallax::pipeline::bus::{Bus, MessageKind};
use parallax::pipeline::seek::DurationQuery;

use crate::engine::{
    About, AudioCodecKind, AudioStream, Quality, SourceDescription, VideoCodecKind, VideoStream,
};
use crate::location::Location;
use crate::signin::{self, SignIn};
use crate::{twitch, youtube};

/// How much of a stream is read to find out what is in it.
///
/// Sound follows picture within a fraction of a second in any stream meant
/// to be played, so a megabyte or two past the first keyframe with no audio
/// frame means there is none coming. Bounded, because the alternative to an
/// answer here is not a better answer — it is not starting.
const HEAD_BYTES: usize = 3 << 20;
/// How much of a file is read at its middle, and at its end, for the time
/// there: several clock references (they come every 100 ms) at any rate a
/// film has.
const SAMPLE_BYTES: u64 = 1 << 20;
/// And how long, for a stream that trickles.
const HEAD_TIME: Duration = Duration::from_secs(15);

/// What the head of a transport stream turned out to hold.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Head {
    /// The first video stream seen.
    pub video: Option<TsStreamType>,
    /// The first audio stream seen.
    pub audio: Option<TsStreamType>,
    /// Its sampling frequency and channel count, when its frames say: AAC
    /// in ADTS, MPEG audio.
    pub sound: Option<(u32, u32)>,
    /// What the programme table says the stream holds, once it has been
    /// read: `(a picture, sound)`.
    declared: Option<(bool, bool)>,
    /// The sound is an HLS audio rendition's (#360): the transport stream's
    /// own, if it has any, is not what plays.
    rendition: bool,
}

impl Head {
    /// Note what `demux` has learned from the stream's tables.
    fn declare(&mut self, demux: &TsDemux) {
        let streams = demux.stream_types();
        if !streams.is_empty() {
            self.declared = Some((
                streams.iter().any(|kind| kind.is_video()),
                streams.iter().any(|kind| kind.is_audio()),
            ));
        }
    }

    /// Note what `frames` — fresh out of a demuxer — say.
    fn take(&mut self, frames: &[TsFrame]) {
        for frame in frames {
            if frame.stream_type.is_video() {
                self.video.get_or_insert(frame.stream_type);
            } else if !self.rendition {
                self.hear(frame);
            }
        }
    }

    /// Note what `frames` of the audio rendition say.
    fn take_rendition(&mut self, frames: &[TsFrame]) {
        for frame in frames {
            self.hear(frame);
        }
    }

    /// Note what an access unit of the sound that plays says.
    fn hear(&mut self, frame: &TsFrame) {
        let kind = frame.stream_type;
        if kind.is_audio() {
            self.audio.get_or_insert(kind);
            // The rate in the ADTS header is the rate the decoder puts
            // out. For HE-AAC the header carries the *core* rate and
            // SBR would double it — but the decoder here is AAC-LC
            // only: it skips the SBR payload and decodes the core, at
            // the header's rate (band-limited, not mis-pitched). And
            // were that ever to change, `AudioConform` converts what
            // actually arrives, buffer by buffer; this is the device's
            // format, not a promise about the stream's.
            if kind == TsStreamType::AacAdts && self.sound.is_none() {
                self.sound = AdtsHeader::parse(frame.buffer.as_bytes()).map(|header| {
                    let channels = header.config.channels().unwrap_or(2);
                    (header.config.sample_rate(), u32::from(channels))
                });
            }
            if kind == TsStreamType::MpegAudio && self.sound.is_none() {
                let bytes = frame.buffer.as_bytes();
                self.sound = mpa::find_sync(bytes)
                    .and_then(|at| MpaHeader::parse(&bytes[at..]))
                    .map(|header| (header.sample_rate, header.channels));
            }
        }
    }

    /// Every stream the table declares has been heard from: the picture
    /// is there, and the sound has said what it is — or the table says
    /// there is none, which is an answer too. Without the table that last
    /// case is indistinguishable from "not yet", and a stream with no sound
    /// would be waited on until the reading ran out.
    ///
    /// With an audio rendition the table speaks only for the picture: the
    /// sound is the rendition's, and it is there until it has been heard.
    fn settled(&self) -> bool {
        match self.declared {
            Some((picture, sound)) => {
                let sound = sound || self.rendition;
                (!picture || self.video.is_some()) && (!sound || self.audio.is_some())
            }
            None => false,
        }
    }

    /// The streams as the player describes them. `picture` is what a
    /// playlist said about the video, when there was one to say it.
    fn describe(
        &self,
        location: Location,
        picture: Option<(u32, u32)>,
        frame_rate: Option<f64>,
        duration: ClockTime,
    ) -> SourceDescription {
        let video = self.video.map(|kind| VideoStream {
            codec: match kind {
                TsStreamType::H264 => VideoCodecKind::H264,
                TsStreamType::H265 => VideoCodecKind::H265,
                other => VideoCodecKind::Other(format!("{other:?}")),
            },
            // A transport stream states its picture size only inside the
            // video bitstream. The decoder reads it; this is for the label.
            width: picture.map_or(0, |(width, _)| width),
            height: picture.map_or(0, |(_, height)| height),
            frame_rate,
            // Neither codec's decoder here gives more than 8 bits.
            bit_depth: None,
        });
        let audio = self.audio.map(|kind| match (kind, self.sound) {
            (TsStreamType::AacAdts, Some((sample_rate, channels))) => AudioStream {
                codec: AudioCodecKind::AacAdts,
                sample_rate,
                channels,
                extradata: None,
            },
            (TsStreamType::MpegAudio, Some((sample_rate, channels))) => AudioStream {
                codec: AudioCodecKind::Mp3,
                sample_rate,
                channels,
                extradata: None,
            },
            (other, _) => AudioStream {
                codec: AudioCodecKind::Other(match other {
                    TsStreamType::AacLatm => "AAC (LATM)".into(),
                    TsStreamType::MpegAudio => "MPEG audio".into(),
                    TsStreamType::Ac3 => "AC-3 in MPEG-TS".into(),
                    other => format!("{other:?}"),
                }),
                sample_rate: 0,
                channels: 0,
                extradata: None,
            },
        });
        SourceDescription {
            location,
            video,
            audio,
            duration,
            tracks: Vec::new(),
            chapters: Vec::new(),
            about: About::default(),
            notices: Vec::new(),
        }
    }
}

/// The source in front of the demuxer.
pub(crate) enum TsFront {
    /// A file on disk.
    File {
        path: std::path::PathBuf,
        /// Where its times are, from reading parts of it. With it the
        /// demuxer can place a seek that comes before any data has (#947).
        index: TsByteIndex,
    },
    /// An HLS presentation, with the bytes already read out of it.
    Hls(Box<Replayed>),
}

/// An opened stream of bytes for a fed demuxer, ready for a pipeline: a
/// transport stream, or — from HLS — fragmented MP4 (#348).
pub(crate) struct TsSource {
    pub front: TsFront,
    /// Which demuxer the bytes are for.
    pub container: Container,
    /// The HLS source's counters and menu, when that is what it is.
    pub hls: Option<HlsSrcHandle>,
}

/// Read the head of a `.ts` file. Blocking.
pub(crate) fn probe_file(path: &Path) -> anyhow::Result<(TsSource, SourceDescription)> {
    let mut file =
        std::fs::File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut demux = TsDemux::new();
    let size = file.metadata()?.len();
    demux.set_stream_total(Some(size));
    let mut head = Head::default();
    let mut block = vec![0u8; 64 * 1024];
    let mut read = 0;
    // Two places in the index make a byte rate, which is what places a seek.
    while read < HEAD_BYTES && !(head.settled() && demux.index().len() >= 2) {
        let n = file.read(&mut block)?;
        if n == 0 {
            break;
        }
        read += n;
        head.take(&demux.push(&block[..n])?);
        head.declare(&demux);
    }
    head.take(&demux.flush());

    let index = demux.index().clone();
    let index = index_to_the_end(&mut file, &mut demux, read as u64, size).unwrap_or(index);

    let description = head.describe(path.into(), None, None, ClockTime::NONE);
    let source = TsSource {
        container: Container::MpegTs,
        front: TsFront::File {
            path: path.to_path_buf(),
            index,
        },
        hls: None,
    };
    Ok((source, description))
}

/// The index `demux` has of the first `read` bytes of `file`, and of its
/// middle and its end.
///
/// The head alone gives the rate of its first pictures, and the first is a
/// keyframe: a seek placed by that lands too far on, past the last keyframe
/// if the film is short, where there is nothing to show and nothing to
/// correct it by. Between the head and the end it is the film's own rate.
///
/// `None` when that cannot be had. The file may also be several recordings
/// joined, or one whose clock was set while it ran: the time at its end is
/// then no measure of how far the first goes, and a seek placed by it may not
/// move at all. What gives that away is the middle.
fn index_to_the_end(
    file: &mut std::fs::File,
    demux: &mut TsDemux,
    read: u64,
    size: u64,
) -> Option<TsByteIndex> {
    /// How many times the byte rate of one half may be that of the other.
    const UNEVEN: f64 = 3.0;

    let rest = size.saturating_sub(read);
    let sample = SAMPLE_BYTES.min(rest / 2);
    let head = *demux.index().anchors().first()?;
    let middle = time_at(file, demux, read + (rest - sample) / 2, sample)?;
    let end = time_at(file, demux, size - sample, sample)?;
    let rate = |from: (u64, u64), to: (u64, u64)| (to.1 - from.1) as f64 / (to.0 - from.0) as f64;
    let ratio = rate(head, middle) / rate(middle, end);
    (1.0 / UNEVEN..=UNEVEN)
        .contains(&ratio)
        .then(|| demux.index().clone())
}

/// Read `len` bytes of `file` at `from` into `demux`, and give the last clock
/// reference in them, as the index has it: its time and its offset.
///
/// `None` when there is none, or it is not later than all before it.
fn time_at(
    file: &mut std::fs::File,
    demux: &mut TsDemux,
    from: u64,
    len: u64,
) -> Option<(u64, u64)> {
    let breaks = demux.discontinuities();
    demux.reset_parser();
    demux.set_stream_position(from);
    file.seek(SeekFrom::Start(from)).ok()?;
    let mut sample = file.take(len);
    let mut block = vec![0u8; 64 * 1024];
    loop {
        match sample.read(&mut block).ok()? {
            0 => break,
            n => drop(demux.push(&block[..n]).ok()?),
        }
    }
    let last = *demux.index().anchors().last()?;
    (last.1 >= from && demux.discontinuities() == breaks).then_some(last)
}

/// Segments downloaded at once ahead of the one playing. YouTube caps the
/// throughput of each request — measured 2026-12, at 1–2 Mb/s for most
/// segments of a 4.7 Mb/s 1080p stream — so one at a time plays at 0.8× real
/// time and four at once at 1.9×. What runs dry even so waits
/// ([`crate::rebuffer`]).
const SEGMENTS_AHEAD: usize = 4;

/// What to ask of a network stream.
#[derive(Debug, Clone, Default)]
pub struct StreamOptions {
    /// The quality to play: `None` for the best.
    pub quality: Option<String>,
    /// Play a live stream as close to the broadcast as the origin allows
    /// (`--low-latency`, #347).
    pub low_latency: bool,
    /// The multivariant playlist this address was last opened from, when
    /// what is being opened is the stream already playing — another
    /// quality of it, most often. Opened from that, it stays in the
    /// viewing session it was in; asked for again, Twitch starts a new
    /// one, and a new one starts with the advertisement.
    pub session: Option<HlsMaster>,
    /// The graph will have no audio branch (`--no-audio`), so a separate
    /// audio rendition is not fetched: downloaded, it is a second lane of
    /// requests for buffers nothing reads (#419).
    pub no_audio: bool,
    /// The audio rendition to play, by its `NAME`: one chosen from the
    /// menu, or the one playing when the stream is opened again.
    pub audio: Option<String>,
    /// The languages the viewer understands, best first: `--audio-lang`,
    /// else the remembered ones, else the system's ([`system_languages`]).
    pub languages: Vec<String>,
    /// Whose session a service is asked as (#506): a browser's, or a
    /// `cookies.txt`'s. `None` asks as nobody.
    pub sign_in: Option<SignIn>,
    /// Signed in to Twitch (#507): a Twitch address is asked for with the
    /// session the keyring keeps.
    pub twitch: bool,
}

impl StreamOptions {
    /// Which audio rendition to ask for. `original` is the language the
    /// stream was made in, when its service says (YouTube does; its
    /// playlist marks no rendition default when a video has dubbed sound,
    /// and lists the original last). A video made in a language the viewer
    /// understands plays as it was made, whichever of theirs that is
    /// (#929); any other plays dubbed in the first of theirs it offers,
    /// and with no such dub as it was made, rather than in whatever dub is
    /// listed first.
    fn audio_select(&self, original: Option<&str>) -> AudioSelect {
        if self.no_audio {
            return AudioSelect::Off;
        }
        if let Some(name) = &self.audio {
            return AudioSelect::Named(name.clone());
        }
        let mut languages = self.languages.clone();
        if let Some(original) = original {
            let understood = languages.iter().any(|tag| same_language(tag, original));
            let at = if understood { 0 } else { languages.len() };
            languages.insert(at, original.to_string());
        }
        if languages.is_empty() {
            AudioSelect::Auto
        } else {
            AudioSelect::Languages(languages)
        }
    }

    fn variant(&self) -> VariantSelect {
        match self.quality.as_deref() {
            // What people call "the best one", beside the library's word.
            None | Some("auto" | "source") => VariantSelect::Best,
            Some("worst") => VariantSelect::Lowest,
            // The rest is read as the library reads it everywhere: `best`,
            // `lowest`, a height (`720`, `720p`), a bandwidth (`3000k`), or
            // a variant's name.
            Some(other) => other.parse().unwrap_or_default(),
        }
    }
}

/// Whether two tags name one language, whatever the region or script: who
/// understands `en` understands `en-US`.
pub(crate) fn same_language(a: &str, b: &str) -> bool {
    let primary = |tag: &str| {
        tag.split('-')
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase()
    };
    primary(a) == primary(b)
}

/// One language tag, as `HlsSrc` compares them.
pub(crate) fn language_tag(text: &str) -> Result<String, String> {
    match text.trim().parse::<AudioSelect>() {
        Ok(AudioSelect::Languages(tags)) if tags.len() == 1 => Ok(tags[0].clone()),
        _ => Err(format!(
            "{text:?} is not a language tag — two or three letters, then any \
             region or script: fr, pt-BR, zh-Hant"
        )),
    }
}

/// A list of language tags as a person types one — `fr, en` — each kept
/// once. Nothing typed is no languages.
pub(crate) fn read_languages(text: &str) -> Result<Vec<String>, String> {
    let mut languages: Vec<String> = Vec::new();
    for item in text.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let tag = language_tag(item)?;
        if !languages.iter().any(|kept| kept.eq_ignore_ascii_case(&tag)) {
            languages.push(tag);
        }
    }
    Ok(languages)
}

/// The first of `lists` that names any language, else the system's.
pub(crate) fn languages_in_use(lists: [&Vec<String>; 2]) -> Vec<String> {
    lists
        .into_iter()
        .find(|list| !list.is_empty())
        .cloned()
        .unwrap_or_else(system_languages)
}

/// The languages this system's user reads, best first, as language tags
/// (`fr-FR`): gettext's `LANGUAGE` list, then the locale messages are shown
/// in (`LC_ALL`, else `LC_MESSAGES`, else `LANG`). None under the `C` or
/// `POSIX` locale, which says nothing about a language — and makes gettext
/// ignore `LANGUAGE`, as it does here.
pub(crate) fn system_languages() -> Vec<String> {
    languages_of(|name| std::env::var(name).ok())
}

fn languages_of(var: impl Fn(&str) -> Option<String>) -> Vec<String> {
    let set = |name: &str| var(name).filter(|value| !value.trim().is_empty());
    let Some(locale) = set("LC_ALL")
        .or_else(|| set("LC_MESSAGES"))
        .or_else(|| set("LANG"))
    else {
        return Vec::new();
    };
    // `fr_FR.UTF-8@euro` is `fr-FR`; `C.UTF-8` is `C`, no language.
    let tag = |name: &str| {
        let name = name.split(['.', '@']).next().unwrap_or_default().trim();
        let tag = name.replace('_', "-");
        match tag.parse::<AudioSelect>() {
            Ok(AudioSelect::Languages(tags)) if tags.len() == 1 => Some(tag),
            _ => None,
        }
    };
    let Some(locale) = tag(&locale) else {
        return Vec::new();
    };
    let mut languages: Vec<String> = set("LANGUAGE")
        .map(|list| list.split(':').filter_map(tag).collect())
        .unwrap_or_default();
    languages.push(locale);
    let mut seen = std::collections::HashSet::new();
    languages.retain(|tag| seen.insert(tag.to_ascii_lowercase()));
    languages
}

/// Open an address and read the head of what it serves.
///
/// A `twitch.tv` or YouTube page is resolved first; anything else must be
/// an HLS playlist. A progressive file over HTTP is not played yet, and
/// says so.
pub(crate) async fn probe_url(
    url: &str,
    options: &StreamOptions,
) -> anyhow::Result<(TsSource, SourceDescription)> {
    if let Some(scheme) = crate::location::foreign_scheme(url) {
        anyhow::bail!(
            "{scheme}:// is not something this player opens — only files and http(s) \
             addresses. Open it from a folder it is mounted in"
        );
    }
    let client = HttpClient::shared()?;
    // Signed in to Twitch, its session is asked of the keyring now, for
    // this address: it lives nowhere else, not even in this process
    // between streams. Asked on a reopen from the session too, which asks
    // Twitch nothing — but the refresher it installs does, once the
    // session's addresses expire. Never for a clip: a clip is public, asked
    // for as a guest (`engine::probe_url` resolves one before this, and
    // this keeps it so).
    let mut notices = Vec::new();
    let token = match twitch::Target::parse(url) {
        Some(target) if options.twitch && !matches!(target, twitch::Target::Clip(_)) => {
            match signin::kept_twitch_token().await {
                Ok(Some(token)) => Some(token),
                Ok(None) => {
                    notices.push(
                        "The keyring has no Twitch sign-in any more; this plays as a guest. Sign \
                     in again under Accounts"
                            .to_string(),
                    );
                    None
                }
                Err(why) => {
                    notices.push(format!(
                        "Could not read the Twitch sign-in from the keyring ({why}); this plays as \
                     a guest"
                    ));
                    None
                }
            }
        }
        _ => None,
    };
    let service = Service::of(url, client.clone(), options, token);
    let (source, mut description) = probe_through(url, client, options, service).await?;
    notices.append(&mut description.notices);
    description.notices = notices;
    Ok((source, description))
}

/// [`probe_url`] past choosing the service: what a test enters with a
/// service pointed at servers of its own.
pub(crate) async fn probe_through(
    url: &str,
    client: HttpClient,
    options: &StreamOptions,
    service: Option<Service>,
) -> anyhow::Result<(TsSource, SourceDescription)> {
    let location = Location::Url(url.to_string());
    let mut config = HlsSrcConfig::default()
        .with_client(client.clone())
        .with_variant(options.variant())
        // A viewer who falls out of the window — after a long pause, most
        // often — wants the broadcast as it is now, not as it was at the
        // back of the window.
        .with_rejoin(HlsRejoin::LiveEdge)
        .with_low_latency(options.low_latency)
        .with_segments_ahead(SEGMENTS_AHEAD)
        // A separate audio rendition is played: the graph behind the source
        // is `TsDemuxElement`, which reads the second stream (#360). Unless
        // nothing will play it.
        .with_audio(options.audio_select(None));

    if let Some(service) = &service {
        config = service.configure(config);
    }

    // The stream that is already playing, opened again: from the playlist
    // it was opened from, so that it is the same session. That playlist's
    // addresses are the origin's to expire, and when they have, this is a
    // new session after all.
    let again = match &options.session {
        Some(master) => {
            let config = match &service {
                Some(service) => service.bind(config.clone(), master.url())?,
                None => config.clone(),
            };
            match HlsSrc::open_master(master.clone(), config).await {
                Ok(src) => Some(src),
                Err(e) => {
                    tracing::info!("the session this stream was playing in is over ({e})");
                    None
                }
            }
        }
        None => None,
    };
    // Opened again from the session, the service was not asked, and has
    // said nothing: the player keeps what it said the first time.
    let (src, about, notices) = match again {
        Some(src) => (src, About::default(), Vec::new()),
        None => open_anew(url, &location, config, options, service.as_ref()).await?,
    };
    let (source, mut description) = head_of(src, location).await?;
    description.about = about;
    description.notices = notices;
    Ok((source, description))
}

/// A Twitch clip's address (#504), resolved: the file to play — the
/// quality `options` asks for — and what Twitch says about it. `None` for
/// any other address. A clip is an MP4 file, not a stream, so it is
/// played as a film on a web server is (#327); this is the one step
/// before that.
pub(crate) async fn resolve_clip(
    url: &str,
    options: &StreamOptions,
) -> anyhow::Result<Option<(String, About)>> {
    let Some(target @ twitch::Target::Clip(_)) = twitch::Target::parse(url) else {
        return Ok(None);
    };
    let resolved = twitch::Resolver::new(HttpClient::shared()?)
        .resolve(&target)
        .await?;
    let Some(file) = twitch::pick_clip_quality(&resolved.clip_qualities, &options.variant()) else {
        let offered: Vec<String> = resolved.clip_qualities.iter().map(|q| q.name()).collect();
        bail!(
            "{}: no quality called {:?} — the clip has {}",
            target.address(),
            options.quality.as_deref().unwrap_or_default(),
            offered.join(", ")
        );
    };
    tracing::info!(
        "{}: {} ({})",
        target.address(),
        resolved.about.name().unwrap_or("untitled"),
        file.name()
    );
    let about = About {
        title: resolved.about.title,
        by: Some(resolved.about.channel).filter(|name| !name.is_empty()),
        category: resolved.about.category,
        qualities: clip_qualities(&resolved.clip_qualities, file),
        ..About::default()
    };
    Ok(Some((file.url.clone(), about)))
}

/// A clip's files as the options menu offers them (#504): by name and
/// height, the one chosen marked, the signed addresses left behind.
fn clip_qualities(files: &[twitch::ClipQuality], chosen: &twitch::ClipQuality) -> Vec<Quality> {
    files
        .iter()
        .map(|file| Quality {
            name: file.name(),
            height: Some(file.height),
            playing: file == chosen,
        })
        .collect()
}

impl From<twitch::Broadcast> for About {
    fn from(broadcast: twitch::Broadcast) -> Self {
        Self {
            title: broadcast.title,
            by: Some(broadcast.channel).filter(|name| !name.is_empty()),
            category: broadcast.category,
            viewers: broadcast.viewers,
            started: broadcast.started,
            ..Self::default()
        }
    }
}

/// What to tell the viewer about the qualities Twitch keeps for the
/// channel's subscribers (#508), which its playlist then does not offer:
/// a guest that signing in as a subscriber gets them, a signed-in viewer
/// that their account is not one. Nothing when there are none.
fn held_back(qualities: &[String], signed_in: bool) -> Option<String> {
    if qualities.is_empty() {
        return None;
    }
    let names: Vec<&str> = qualities.iter().map(|q| twitch::quality_name(q)).collect();
    let (names, verb, them) = match names.as_slice() {
        [one] => (one.to_string(), "is", "it"),
        _ => (names.join(", "), "are", "them"),
    };
    Some(if signed_in {
        format!("{names} {verb} for the channel's subscribers, and your account is not one")
    } else {
        format!(
            "{names} {verb} for the channel's subscribers; sign in to Twitch under Accounts as \
             one to be offered {them}"
        )
    })
}

/// A page that names a stream without being its playlist: the service is
/// asked for the playlist first.
pub(crate) enum Service {
    Twitch(twitch::Target, twitch::Resolver),
    /// Through yt-dlp (#395).
    YouTube(youtube::Target, youtube::Resolver),
}

impl Service {
    /// The service `url` is a page of, asked as the viewer: with `token`
    /// for Twitch (#507), with the sign-in for YouTube (#506).
    fn of(
        url: &str,
        client: HttpClient,
        options: &StreamOptions,
        token: Option<twitch::AuthToken>,
    ) -> Option<Self> {
        if let Some(target) = twitch::Target::parse(url) {
            let resolver = twitch::Resolver::new(client)
                .low_latency(options.low_latency)
                .with_token(token);
            return Some(Self::Twitch(target, resolver));
        }
        youtube::Target::parse(url).map(|target| {
            let resolver = youtube::Resolver::new().with_sign_in(options.sign_in.clone());
            Self::YouTube(target, resolver)
        })
    }

    /// What the source needs to know about the service: how to get a
    /// fresh address when this one expires, and where to start.
    fn configure(&self, config: HlsSrcConfig) -> HlsSrcConfig {
        match self {
            Self::Twitch(target, resolver) => {
                let config = config.with_url_refresher(resolver.refresher(target.clone()));
                if matches!(target, twitch::Target::Channel(_)) {
                    config
                } else {
                    // A recording plays from its start, including one of a
                    // broadcast still going — which looks live to the
                    // playlist.
                    config.with_start(HlsStart::Beginning)
                }
            }
            // Nothing to say here about where to start: a video's playlist
            // ends and a broadcast's does not, and `HlsSrc` reads live from
            // that (`ENDLIST`), playing a finished one from its start and
            // joining a window at its edge — `HlsStart`'s default. The one
            // case the playlist cannot be trusted on is known only once
            // yt-dlp has answered: `Opening::from_start`.
            Self::YouTube(target, resolver) => {
                config.with_url_refresher(resolver.refresher(target.clone()))
            }
        }
    }

    /// `config` for the playlist at `url`, which this service handed out.
    ///
    /// YouTube's is good only from the IP address yt-dlp asked from, so on
    /// a machine with both IPv4 and IPv6 everything fetched from it goes
    /// over the one it names, and so does asking for a fresh one.
    fn bind(&self, config: HlsSrcConfig, url: &str) -> anyhow::Result<HlsSrcConfig> {
        match self {
            Self::Twitch(..) => Ok(config),
            Self::YouTube(target, resolver) => Ok(match youtube::family_of(url) {
                Some(family) => config
                    .with_client(family.client()?)
                    .with_url_refresher(resolver.clone().over(family).refresher(target.clone())),
                None => config,
            }),
        }
    }

    /// The playlist to open: a new viewing session.
    async fn resolve(&self) -> anyhow::Result<Opening> {
        match self {
            Self::Twitch(target, resolver) => {
                let resolved = resolver.resolve(target).await?;
                let mut notices: Vec<String> = resolved
                    .played_as_guest
                    .iter()
                    .map(|why| match why {
                        twitch::TwitchError::SignInRefused(why) => format!(
                            "Twitch did not accept the sign-in ({why}), so this plays as a \
                             guest. Sign in to twitch.tv in the browser again, then under \
                             Accounts"
                        ),
                        // Signing in again cannot answer this one.
                        twitch::TwitchError::IntegrityRequired => "Twitch asks a signed-in \
                             viewer for a browser integrity check, which only a web browser \
                             can pass, so this plays as a guest"
                            .to_string(),
                        why => format!(
                            "Twitch would not take the sign-in ({why}), so this plays as a guest"
                        ),
                    })
                    .collect();
                notices.extend(held_back(
                    &resolved.restricted_qualities,
                    resolved.viewing.as_ref().is_some_and(|it| it.signed_in),
                ));
                Ok(Opening {
                    url: resolved.playlist_url,
                    from_start: false,
                    language: None,
                    notices,
                    about: About {
                        viewing: resolved.viewing.as_ref().map(twitch::Viewing::describe),
                        ..About::from(resolved.about)
                    },
                })
            }
            Self::YouTube(target, resolver) => {
                let resolved = resolver.resolve(target).await?;
                tracing::info!(
                    "{}: {} ({})",
                    target.address(),
                    resolved.title,
                    resolved.kind()
                );
                Ok(Opening {
                    from_start: resolved.plays_from_start(),
                    language: resolved.language.clone(),
                    url: resolved.playlist_url,
                    notices: Vec::new(),
                    about: About {
                        title: Some(resolved.title).filter(|title| !title.is_empty()),
                        by: resolved.channel.filter(|channel| !channel.is_empty()),
                        chapters: resolved.chapters,
                        captions: resolved.captions,
                        language: resolved.language,
                        ..About::default()
                    },
                })
            }
        }
    }

    /// Why the playlist at `url`, from [`resolve`](Self::resolve), will
    /// not open — in the service's own terms, where it has any.
    async fn explain(&self, url: &str) -> anyhow::Result<()> {
        match self {
            Self::Twitch(target, resolver) => Ok(resolver.check(target, url).await?),
            Self::YouTube(..) => Ok(()),
        }
    }
}

/// What a service answered: the playlist, and what it knows about it that
/// the playlist may not say.
struct Opening {
    url: String,
    /// Play from the oldest segment even if the playlist looks live.
    from_start: bool,
    /// The language the stream was made in, which the playlist may not
    /// say: see [`StreamOptions::audio_select`].
    language: Option<String>,
    /// Its title and whose it is (#502).
    about: About,
    /// What the viewer should hear about the opening (#507).
    notices: Vec<String>,
}

impl Opening {
    /// Where to start, when the service knows better than the playlist.
    fn start(&self) -> Option<HlsStart> {
        self.from_start.then_some(HlsStart::Beginning)
    }
}

/// Open `url` from the top: a service's page through its resolver, which
/// is a new viewing session; anything else as the playlist it must be.
async fn open_anew(
    url: &str,
    location: &Location,
    config: HlsSrcConfig,
    options: &StreamOptions,
    service: Option<&Service>,
) -> anyhow::Result<(HlsSrc, About, Vec<String>)> {
    let resolved = match service {
        Some(service) => Some(service.resolve().await?),
        None => None,
    };
    let address = resolved
        .as_ref()
        .map_or(url, |opening| opening.url.as_str());
    let config = match resolved.as_ref().and_then(Opening::start) {
        Some(start) => config.with_start(start),
        None => config,
    };
    let original = resolved
        .as_ref()
        .and_then(|opening| opening.language.as_deref());
    let config = config.with_audio(options.audio_select(original));
    let config = match service {
        Some(service) => service.bind(config, address)?,
        None => config,
    };

    match HlsSrc::open(address, config).await {
        Ok(src) => {
            let (about, notices) = resolved
                .map(|opening| (opening.about, opening.notices))
                .unwrap_or_default();
            Ok((src, about, notices))
        }
        Err(e) => {
            // The service said this would play and the playlist server
            // says otherwise: ask it why, in its own terms.
            if let (Some(service), Some(resolved)) = (service, &resolved) {
                service.explain(&resolved.url).await?;
            }
            if service.is_none() && !looks_like_a_playlist(url) {
                return Err(NoPlaylist {
                    label: location.label(),
                    cause: e,
                }
                .into());
            }
            Err(e).with_context(|| format!("cannot open {}", location.label()))
        }
    }
}

/// Read the head of what `src` serves: what it holds, and the source with
/// those bytes put back in front of it.
async fn head_of(
    mut src: HlsSrc,
    location: Location,
) -> anyhow::Result<(TsSource, SourceDescription)> {
    let hls = src.control();

    let picked = hls.variant();
    let duration = src
        .query_duration()
        .and_then(|query| query.duration)
        .map_or(ClockTime::NONE, ClockTime::from_nanos);
    let container = src.container();
    let (taken, description) = match container {
        Container::MpegTs => {
            let (taken, head) = read_head(&mut src).await?;
            let description = head.describe(
                location,
                picked.and_then(|variant| variant.resolution),
                picked.and_then(|variant| variant.frame_rate),
                duration,
            );
            (taken, description)
        }
        // Fragmented MP4 says what it is up front, in its initialization
        // segment — the first thing the source sends.
        Container::FragmentedMp4 => {
            let (taken, tracks) = read_init(&mut src).await?;
            let video = tracks.video_track().map(|track| {
                let mut stream = crate::engine::mp4_video_stream(track);
                // An init segment has no samples to take a rate from; the
                // playlist says, when anything does.
                stream.frame_rate = picked.and_then(|variant| variant.frame_rate);
                stream
            });
            let audio = tracks
                .audio_track()
                .and_then(crate::engine::mp4_audio_stream);
            let description = SourceDescription {
                location,
                video,
                audio,
                duration,
                tracks: Vec::new(),
                chapters: Vec::new(),
                about: About::default(),
                notices: Vec::new(),
            };
            (taken, description)
        }
    };
    let source = TsSource {
        front: TsFront::Hls(Box::new(Replayed::new(taken, src))),
        container,
        hls: Some(hls),
    };
    Ok((source, description))
}

/// An address that names no playlist, asked for as one, was none (#327).
///
/// Its own type because whether it may say "neither an MP4 nor a Matroska
/// file" depends on who asks: after the file half read the first bytes and
/// found no film it is the whole answer, but after the file half could not
/// read them at all it is not true of bytes nobody saw — that caller
/// answers with the reader's reason and takes only [`cause`](Self::cause)
/// from here.
#[derive(Debug)]
pub(crate) struct NoPlaylist {
    label: String,
    /// What the playlist reader made of the address.
    pub(crate) cause: parallax::Error,
}

impl std::fmt::Display for NoPlaylist {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: neither an MP4 nor a Matroska file, nor an HLS playlist (.m3u8) — those, \
             twitch.tv and YouTube addresses are what plays from the network ({})",
            self.label, self.cause
        )
    }
}

impl std::error::Error for NoPlaylist {}

/// Whether `url` could be a file on a server: an http(s) address that is
/// neither a playlist by its name nor a page of a service this player
/// resolves.
pub(crate) fn may_be_a_file(url: &str) -> bool {
    crate::location::foreign_scheme(url).is_none()
        && !looks_like_a_playlist(url)
        && twitch::Target::parse(url).is_none()
        && youtube::Target::parse(url).is_none()
}

fn looks_like_a_playlist(url: &str) -> bool {
    let path = url.split(['?', '#']).next().unwrap_or(url);
    path.to_ascii_lowercase().ends_with(".m3u8")
}

/// A piece of the stream taken out during the probe: its bytes, and the
/// metadata the source put on them — kept whole, not rebuilt from what this
/// module happens to know the source sets today.
struct Chunk {
    data: Vec<u8>,
    metadata: Metadata,
}

/// What the probe took out of the source before there was a pipeline.
#[derive(Default)]
struct Taken {
    chunks: VecDeque<Chunk>,
    /// What the source said on the bus meanwhile: its variant menu, and any
    /// warning it had — that the stream will be silent, say. Read off a bus
    /// of the probe's own, because there is no pipeline bus yet; posted to
    /// the real one when there is.
    messages: Vec<MessageKind>,
}

/// Read a fragmented-MP4 presentation as far as its initialization segment,
/// which is where it says what its tracks are. Returns what was read, to be
/// replayed, and a demuxer that has read it.
async fn read_init(src: &mut HlsSrc) -> anyhow::Result<(Taken, FMp4Demux)> {
    let mut demux = FMp4Demux::new();
    let mut taken = Taken::default();
    let (mut bus, post) = Bus::new();
    let mut read = 0;
    let deadline = Instant::now() + HEAD_TIME;
    while read < HEAD_BYTES && demux.tracks().is_empty() && Instant::now() < deadline {
        let mut ctx = ProduceContext::without_buffer();
        ctx.set_bus(post.clone());
        let produced = src.produce(&mut ctx).await;
        while let Some(message) = bus.poll() {
            taken.messages.push(message.kind);
        }
        match produced? {
            ProduceResult::OwnBuffer(buffer) => {
                let data = buffer.as_bytes().to_vec();
                let metadata = buffer.metadata().clone();
                drop(buffer);
                if metadata.is_discont() {
                    demux.discontinuity();
                }
                demux.push(&data)?;
                read += data.len();
                taken.chunks.push_back(Chunk { data, metadata });
            }
            ProduceResult::Eos => break,
            _ => {}
        }
    }
    if demux.video_track().is_none() && demux.audio_track().is_none() {
        bail!("the stream sent {read} bytes and no initialization segment was in them");
    }
    Ok((taken, demux))
}

/// What the probe reads an audio rendition with (#360): its first byte
/// says which, as it does for `TsDemuxElement`.
enum RenditionReader {
    Packed(Box<PackedAudio>),
    Ts(Box<TsDemux>),
}

impl RenditionReader {
    fn for_bytes(bytes: &[u8]) -> Self {
        if bytes.first() == Some(&0x47) {
            Self::Ts(Box::new(TsDemux::audio_only()))
        } else {
            Self::Packed(Box::default())
        }
    }

    fn push(&mut self, bytes: &[u8]) -> anyhow::Result<Vec<TsFrame>> {
        let mut frames = Vec::new();
        match self {
            Self::Packed(packed) => packed.push_into(bytes, &mut frames)?,
            Self::Ts(ts) => ts.push_into(bytes, &mut frames)?,
        }
        Ok(frames)
    }
}

/// Drive `src` by hand until the head of the stream has said what it holds.
async fn read_head(src: &mut HlsSrc) -> anyhow::Result<(Taken, Head)> {
    let mut demux = TsDemux::new();
    let mut head = Head {
        rendition: src.control().audio().is_some(),
        ..Head::default()
    };
    let mut rendition: Option<RenditionReader> = None;
    let mut taken = Taken::default();
    let (mut bus, post) = Bus::new();
    let mut read = 0;
    let deadline = Instant::now() + HEAD_TIME;
    while read < HEAD_BYTES && !head.settled() && Instant::now() < deadline {
        let mut ctx = ProduceContext::without_buffer();
        ctx.set_bus(post.clone());
        let produced = src.produce(&mut ctx).await;
        while let Some(message) = bus.poll() {
            taken.messages.push(message.kind);
        }
        match produced? {
            ProduceResult::OwnBuffer(buffer) => {
                let data = buffer.as_bytes().to_vec();
                // Copied, and the buffer let go: it is a slot of the
                // source's own arena, and holding a megabyte of them would
                // leave it none to produce into.
                let metadata = buffer.metadata().clone();
                drop(buffer);
                if metadata.stream_id == AUDIO_RENDITION_STREAM {
                    // After a break, what came before is another stream's.
                    if rendition.is_none() || metadata.is_discont() {
                        rendition = Some(RenditionReader::for_bytes(&data));
                    }
                    if let Some(reader) = &mut rendition {
                        head.take_rendition(&reader.push(&data)?);
                    }
                } else {
                    if metadata.is_discont() {
                        demux = TsDemux::new();
                    }
                    head.take(&demux.push(&data)?);
                    head.declare(&demux);
                }
                read += data.len();
                taken.chunks.push_back(Chunk { data, metadata });
            }
            ProduceResult::Eos => break,
            // Nothing yet; `produce` has already waited its slice.
            _ => {}
        }
    }
    head.take(&demux.flush());
    if head.video.is_none() && head.audio.is_none() {
        bail!("the stream sent {read} bytes and nothing in them is audio or video");
    }
    Ok((taken, head))
}

/// An HLS source with the bytes the probe read put back in front of it.
pub(crate) struct Replayed {
    head: VecDeque<Chunk>,
    inner: HlsSrc,
    /// What the source posted during the probe, for the pipeline's bus.
    messages: Vec<MessageKind>,
    arena: OutputArena,
    /// What every slot is asked for at: the largest chunk to replay. An
    /// arena is built for the first size it is asked for, and the chunks
    /// are whatever sizes the network delivered.
    slot: usize,
}

impl Replayed {
    fn new(taken: Taken, inner: HlsSrc) -> Self {
        let Taken { chunks, messages } = taken;
        Self {
            slot: chunks
                .iter()
                .map(|chunk| chunk.data.len())
                .max()
                .unwrap_or(1),
            head: chunks,
            inner,
            messages,
            arena: OutputArena::new(defaults::SOURCE_SLOT_COUNT),
        }
    }
}

// Everything `HlsSrc` overrides on `AsyncSource` is forwarded: the budget,
// `produce`, the name, seekability, seeks and the duration. Its messages are not a
// method — it posts them through the `ProduceContext` it is handed, which
// here is the pipeline's own — so they pass through `produce` untouched.
// If `HlsSrc` grows another override, it wants a line here.
impl AsyncSource for Replayed {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.arena.set_budget(budget);
        self.inner.set_output_budget(budget);
    }

    async fn produce(
        &mut self,
        ctx: &mut ProduceContext<'_>,
    ) -> parallax::error::Result<ProduceResult> {
        // First, what the source said while it was being probed.
        for message in self.messages.drain(..) {
            ctx.post_message(message);
        }
        let Some(chunk) = self.head.front() else {
            return self.inner.produce(ctx).await;
        };
        let len = chunk.data.len();
        let Some(mut slot) = self.arena.try_acquire(self.slot, "hls")? else {
            return Ok(ProduceResult::WouldBlock);
        };
        slot.data_mut()[..len].copy_from_slice(&chunk.data);
        // With the metadata the source gave it the first time round.
        let chunk = self.head.pop_front().expect("just looked at it");
        Ok(ProduceResult::OwnBuffer(Buffer::new(
            MemoryHandle::with_len(slot, len),
            chunk.metadata,
        )))
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn is_seekable(&self) -> bool {
        self.inner.is_seekable()
    }

    /// A seek is the source's to answer. If it takes it, what was read for
    /// the probe is the top of a presentation that playback has just left:
    /// replayed now, it would arrive in front of where the seek landed.
    fn handle_upstream_event(
        &mut self,
        event: &parallax::event::Event,
    ) -> parallax::event::EventResult {
        let answer = self.inner.handle_upstream_event(event);
        if matches!(answer, parallax::event::EventResult::Handled { .. }) {
            self.head.clear();
        }
        answer
    }

    fn query_duration(&self) -> Option<DurationQuery> {
        self.inner.query_duration()
    }
}

#[cfg(test)]
pub(crate) mod fixture {
    //! An HLS presentation to play in tests: written by a real H.264
    //! encoder through `TsMuxElement → HlsSink`, and served back by a
    //! server small enough to read in one go.

    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use parallax::buffer::{Buffer, MemoryHandle};
    use parallax::clock::ClockTime;
    use parallax::codec::adts::AdtsConfig;
    use parallax::converters::PixelFormat;
    use parallax::element::{ProduceContext, ProduceResult, Source};
    use parallax::elements::VideoTestSrc;
    use parallax::elements::codec::{H264Encoder, H264EncoderConfig};
    use parallax::elements::mux::{TsMuxConfig, TsMuxElement, TsMuxStreamType, TsMuxTrack};
    use parallax::elements::streaming::{HlsConfig, HlsSink};
    use parallax::elements::transform::VideoConvertElement;
    use parallax::memory::SharedArena;
    use parallax::metadata::Metadata;
    use parallax::pipeline::Pipeline;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    pub const FPS: u32 = 30;

    /// `seconds` of test pattern as one-second HLS segments, in order.
    pub async fn segments(seconds: u64) -> Vec<Vec<u8>> {
        write(seconds, false).await
    }

    /// The same with a sound track beside the picture: silent AAC, 48 kHz
    /// mono, in ADTS — what a transport stream carries.
    pub async fn segments_with_sound(seconds: u64) -> Vec<Vec<u8>> {
        write(seconds, true).await
    }

    pub const AUDIO_RATE: u64 = 48_000;

    /// Silent AAC-LC, one ADTS frame per buffer: an SCE whose fields are
    /// all zero, then the END element. (The only AAC *encoder* in the tree
    /// is FDK, behind a licence a test does not take on; the decoder
    /// neither knows nor cares.)
    struct Silence {
        arena: SharedArena,
        produced: u64,
        frames: u64,
    }

    impl Source for Silence {
        fn produce(&mut self, _ctx: &mut ProduceContext) -> parallax::error::Result<ProduceResult> {
            if self.produced >= self.frames {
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

    async fn write(seconds: u64, sound: bool) -> Vec<Vec<u8>> {
        let dir = tempfile::tempdir().unwrap();
        let config = HlsConfig {
            output_dir: dir.path().to_path_buf(),
            segment_duration: 1.0,
            playlist_length: 0,
            is_vod: true,
            ..Default::default()
        };
        let mut encoder = H264EncoderConfig::new().keyframe_interval(FPS);
        encoder.scene_change_detect = false;
        let mut tracks =
            TsMuxConfig::new().add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video());
        if sound {
            tracks = tracks.add_track(TsMuxTrack::new(257, TsMuxStreamType::AacAdts).audio());
        }
        let mux = TsMuxElement::new(tracks).unwrap();

        let mut pipeline = Pipeline::new();
        let src = pipeline.add_source(
            "src",
            VideoTestSrc::new()
                .with_resolution(160, 120)
                .with_framerate(FPS, 1)
                .with_num_frames(seconds * u64::from(FPS)),
        );
        let convert = pipeline.add_transform(
            "convert",
            VideoConvertElement::new().with_output_format(PixelFormat::I420),
        );
        let encode = pipeline.add_transform("encode", H264Encoder::new(encoder).unwrap());
        let mux = pipeline.add_muxer("mux", mux);
        let sink = pipeline.add_sink("hls", HlsSink::new(config).unwrap());
        pipeline.link(src, convert).unwrap();
        pipeline.link(convert, encode).unwrap();
        pipeline.link_pads(encode, "src", mux, "video_0").unwrap();
        if sound {
            let silence = pipeline.add_source(
                "silence",
                Silence {
                    arena: SharedArena::new(64, 64).unwrap(),
                    produced: 0,
                    frames: (seconds * AUDIO_RATE).div_ceil(1024),
                },
            );
            pipeline.link_pads(silence, "src", mux, "audio_0").unwrap();
        }
        pipeline.link(mux, sink).unwrap();
        pipeline.run().await.unwrap();

        let mut names: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|path| path.extension().is_some_and(|ext| ext == "ts"))
            .collect();
        names.sort();
        assert_eq!(names.len() as u64, seconds, "one segment a second");
        names
            .iter()
            .map(|name| std::fs::read(name).unwrap())
            .collect()
    }

    /// A segment of an audio rendition as YouTube serves one (#360): packed
    /// audio — an ID3 tag saying when it starts, on the video's 90 kHz
    /// clock, then silent AAC-LC at 48 kHz mono in ADTS, a little under
    /// `seconds` of it, so that one segment's sound never overlaps the
    /// next's.
    pub fn packed_audio(start: ClockTime, seconds: f64) -> Vec<u8> {
        let config = AdtsConfig {
            object_type: 2,
            frequency_index: 3,
            channel_configuration: 1,
        };
        let payload = [0x00, 0x00, 0x00, 0x07];
        let ticks = start.nanos() * 9 / 100_000;
        let mut out = parallax::codec::id3::timestamp_tag(ticks);
        let frames = (seconds * AUDIO_RATE as f64 / 1024.0).floor() as usize;
        for _ in 0..frames {
            out.extend_from_slice(&config.header(payload.len()).unwrap());
            out.extend_from_slice(&payload);
        }
        out
    }

    /// What the server hands out, by path. The test changes it as it goes.
    pub type Site = Arc<Mutex<HashMap<String, Vec<u8>>>>;

    /// A media playlist of `listed` segments, named `seg/<n>.ts` from
    /// `first`, with a discontinuity in front of each of `breaks`.
    pub fn playlist(first: usize, listed: usize, breaks: &[usize], ended: bool) -> Vec<u8> {
        playlist_of(first, listed, breaks, ended, 1.0)
    }

    /// The same, with each segment claiming to last `seconds` — a short
    /// claim makes the playlist go stale, and be reloaded, quickly.
    pub fn playlist_of(
        first: usize,
        listed: usize,
        breaks: &[usize],
        ended: bool,
        seconds: f64,
    ) -> Vec<u8> {
        let mut text = format!(
            "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:1\n#EXT-X-MEDIA-SEQUENCE:{first}\n"
        );
        for n in first..first + listed {
            if breaks.contains(&n) {
                text.push_str("#EXT-X-DISCONTINUITY\n");
            }
            text.push_str(&format!("#EXTINF:{seconds:.3},\nseg/{n}.ts\n"));
        }
        if ended {
            text.push_str("#EXT-X-ENDLIST\n");
        }
        text.into_bytes()
    }

    /// Serve `site`; returns the address to reach it at.
    pub async fn serve(site: Site) -> std::net::SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                let site = site.clone();
                tokio::spawn(async move {
                    let mut request = Vec::new();
                    let mut buffer = [0u8; 2048];
                    while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                        match socket.read(&mut buffer).await {
                            Ok(n) if n > 0 => request.extend_from_slice(&buffer[..n]),
                            _ => return,
                        }
                    }
                    // A request with a body (a POST, as the Twitch resolver
                    // sends) is read whole before it is answered: closing
                    // on unread bytes resets the connection under the reply.
                    let head_end = request.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
                    let text = String::from_utf8_lossy(&request[..head_end]).into_owned();
                    let length = text
                        .lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.eq_ignore_ascii_case("content-length")
                                .then(|| value.trim().parse::<usize>().ok())?
                        })
                        .unwrap_or(0);
                    while request.len() < head_end + length {
                        match socket.read(&mut buffer).await {
                            Ok(n) if n > 0 => request.extend_from_slice(&buffer[..n]),
                            _ => return,
                        }
                    }
                    let path = text.split_whitespace().nth(1).unwrap_or("/").to_string();
                    // Asked as a signed-in viewer (#507), it is first looked
                    // up as `<path> as <token>`, and as `401 <path> as
                    // <token>` for a sign-in the server refuses; `401
                    // <path>` is refused to anyone, guest or not; from a
                    // device (`X-Device-Id`, #509), as `<path> as <token> on
                    // a device` before that.
                    let header = |wanted: &str| {
                        text.lines().find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.eq_ignore_ascii_case(wanted)
                                .then(|| value.trim().to_string())
                        })
                    };
                    let token = header("authorization")
                        .and_then(|value| value.strip_prefix("OAuth ").map(str::to_string));
                    let device = header("x-device-id").is_some();
                    let (refused, signed) = {
                        let site = site.lock().unwrap();
                        let anyone = site.get(&format!("401 {path}")).cloned();
                        match &token {
                            Some(token) => (
                                site.get(&format!("401 {path} as {token}"))
                                    .cloned()
                                    .or(anyone),
                                device
                                    .then(|| site.get(&format!("{path} as {token} on a device")))
                                    .flatten()
                                    .or_else(|| site.get(&format!("{path} as {token}")))
                                    .cloned(),
                            ),
                            None => (anyone, None),
                        }
                    };
                    // Served by its whole path, else without its query: an
                    // address a resolver signs is still the same file.
                    let body = signed.or_else(|| {
                        let site = site.lock().unwrap();
                        site.get(&path)
                            .or_else(|| site.get(path.split('?').next().unwrap_or_default()))
                            .cloned()
                    });
                    let (status, body) = match (refused, body) {
                        (Some(body), _) => ("401 Unauthorized", body),
                        (None, Some(body)) => ("200 OK", body),
                        (None, None) => {
                            // What was asked for and is not there is kept, so
                            // a test can say that something was never asked for.
                            site.lock().unwrap().insert(missed(&path), Vec::new());
                            ("404 Not Found", Vec::new())
                        }
                    };
                    // A path under `/unsized/` is served without its length,
                    // as some servers serve a file: the end is the close.
                    let head = if path.starts_with("/unsized/") {
                        format!("HTTP/1.1 {status}\r\nConnection: close\r\n\r\n")
                    } else {
                        format!(
                            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        )
                    };
                    let _ = socket.write_all(head.as_bytes()).await;
                    let _ = socket.write_all(&body).await;
                });
            }
        });
        addr
    }

    /// The entry a site gains when `path` was asked for and it had none.
    pub fn missed(path: &str) -> String {
        format!("missed:{path}")
    }

    /// A site holding `segments` as `/live/seg/<n>.ts`.
    pub fn site(segments: &[Vec<u8>]) -> Site {
        let mut files = HashMap::new();
        for (n, segment) in segments.iter().enumerate() {
            files.insert(format!("/live/seg/{n}.ts"), segment.clone());
        }
        Arc::new(Mutex::new(files))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::fixture::{self, FPS};
    use super::*;

    use crate::engine::{self, Engine, HwDec, Options};
    use parallax::elements::EndReason;
    use parallax::pipeline::bus::MessageKind;
    use parallax_iced::DEFAULT_MAX_LATENESS;

    /// Transport packets with a clock reference every half second, and
    /// `stretches` of them: from which second, how many, at what byte rate.
    fn clocked(stretches: &[(u64, u64, usize)]) -> Vec<u8> {
        let mut stream = Vec::new();
        for &(from, seconds, rate) in stretches {
            for half in 0..seconds * 2 {
                let clock = (from * 2 + half) * 45_000;
                let mut packet = [0xFF; 188];
                // PID 256, an adaptation field alone, with a clock in it.
                packet[..6].copy_from_slice(&[0x47, 0x01, 0x00, 0x20, 183, 0x10]);
                packet[6..10].copy_from_slice(&((clock >> 1) as u32).to_be_bytes());
                packet[10..12].copy_from_slice(&[((clock & 1) as u8) << 7, 0]);
                stream.extend_from_slice(&packet);
                // Null packets.
                packet[1..4].copy_from_slice(&[0x1F, 0xFF, 0x10]);
                for _ in 1..rate / 2 / 188 {
                    stream.extend_from_slice(&packet);
                }
            }
        }
        stream
    }

    /// Where the index of a probed file places `second`, as a byte offset.
    fn placed(stream: &[u8], second: u64) -> usize {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("film.ts");
        std::fs::write(&path, stream).unwrap();
        let (source, _) = probe_file(&path).unwrap();
        let TsFront::File { index, .. } = source.front else {
            panic!("a file");
        };
        let target = ClockTime::from_secs(second).nanos();
        index.estimate_byte_offset(target).unwrap() as usize
    }

    /// The film's own rate places a seek (#947), not that of its first
    /// seconds: here the rest has half of it.
    #[test]
    fn a_files_index_goes_from_end_to_end() {
        let film = clocked(&[(0, 40, 100_000), (40, 120, 50_000)]);
        let at = placed(&film, 100);
        assert!(at.abs_diff(7_000_000) < 300_000, "{at}");
    }

    /// Recordings joined into one file: the clock at its end is another one,
    /// and says nothing about where the times of the first are.
    #[test]
    fn the_end_of_another_recording_places_nothing() {
        // The second starts ten hours on, ten hours back, and at the same
        // time as the first. Second 50 of the first is at 5 MB in each.
        let first = 36_000;
        for second in [2 * first, 0, first] {
            let film = clocked(&[(first, 60, 100_000), (second, 60, 100_000)]);
            let at = placed(&film, first + 50);
            assert!(at.abs_diff(5_000_000) < 300_000, "{second}: {at}");
        }
    }

    /// A clip's files as the options menu offers them (#504): every one,
    /// by name and height, the one chosen marked — and none of the signed
    /// addresses, which carry a token.
    #[test]
    fn a_clips_qualities_are_offered_without_their_addresses() {
        let file = |height, frame_rate| twitch::ClipQuality {
            height,
            frame_rate,
            url: format!("https://clips.example/{height}.mp4?sig=SECRET&token=SECRET"),
        };
        let files = [file(1080, Some(60)), file(720, Some(30)), file(360, None)];
        let offered = clip_qualities(&files, &files[1]);
        let seen: Vec<_> = offered
            .iter()
            .map(|quality| (quality.name.as_str(), quality.height, quality.playing))
            .collect();
        assert_eq!(
            seen,
            [
                ("1080p60", Some(1080), false),
                ("720p30", Some(720), true),
                ("360p", Some(360), false),
            ]
        );
        assert!(!format!("{offered:?}").contains("SECRET"));
    }

    /// No sound card and no GPU in a test, and no pacing: frames are taken
    /// as they come, so a run is as fast as the decoder.
    fn options() -> Options {
        Options {
            hwdec: HwDec::Off,
            audio: false,
            sync: false,
            ..Options::default()
        }
    }

    /// How Twitch sees the viewer, the whole way (#508): recorded answers,
    /// as a guest, signed in without a subscription, and signed in as a
    /// subscriber, through `Resolver::resolve` and `probe_through`. A
    /// subscriber is granted what the channel keeps back (`restricted_bitrates`
    /// empty) and shown no advertisements, and is told nothing; the others
    /// are told what is kept back, each in their own words.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_subscription_is_seen_and_what_it_withholds_is_said() {
        let segments = fixture::segments(3).await;
        let site = fixture::site(&segments);
        {
            let mut files = site.lock().unwrap();
            for (n, segment) in segments.iter().enumerate() {
                files.insert(format!("/api/channel/hls/seg/{n}.ts"), segment.clone());
            }
            files.insert(
                "/api/channel/hls/pgl.m3u8".into(),
                fixture::playlist(0, 3, &[], true),
            );
            // The recorded token's claims (`twitch.rs`), cut to what is read.
            let answer = |claims: serde_json::Value| {
                serde_json::json!({"data": {
                    "user": {"displayName": "PGL", "stream": {
                        "id": "316468360170",
                        "title": "Grand Final",
                        "viewersCount": 73484,
                        "createdAt": "2026-12-13T05:24:47Z",
                        "game": {"displayName": "Counter-Strike"},
                    }},
                    "streamPlaybackAccessToken": {
                        "value": claims.to_string(),
                        "signature": "0123",
                    },
                }})
                .to_string()
                .into_bytes()
            };
            let claims = |user: Option<u64>, subscriber: bool, kept: &[&str]| {
                serde_json::json!({
                    "authorization": {"forbidden": false, "reason": ""},
                    "chansub": {"restricted_bitrates": kept},
                    "expires": 1796038625,
                    "user_id": user,
                    "subscriber": subscriber,
                    "turbo": false,
                    "show_ads": !subscriber,
                    "hide_ads": subscriber,
                    "maximum_resolution": "FULL_HD",
                })
            };
            files.insert("/gql".into(), answer(claims(None, false, &["chunked"])));
            files.insert(
                "/gql as notasubscriber".into(),
                answer(claims(Some(1), false, &["chunked"])),
            );
            files.insert(
                "/gql as asubscriber0".into(),
                answer(claims(Some(1), true, &[])),
            );
        }
        let addr = fixture::serve(site).await;
        let client = HttpClient::shared().unwrap();
        let resolver = |token: Option<&str>| {
            twitch::Resolver::new(client.clone())
                .with_endpoints(format!("http://{addr}/gql"), format!("http://{addr}"))
                .with_token(token.and_then(twitch::AuthToken::new))
        };
        let pgl = twitch::Target::Channel("pgl".into());

        // What the resolver reads off each token.
        let guest = resolver(None).resolve(&pgl).await.unwrap();
        assert!(!guest.viewing.as_ref().unwrap().signed_in && guest.viewing.as_ref().unwrap().ads);
        assert_eq!(guest.restricted_qualities, ["chunked"]);
        let refused = resolver(Some("notasubscriber"))
            .resolve(&pgl)
            .await
            .unwrap();
        assert!(
            refused.viewing.as_ref().unwrap().signed_in
                && !refused.viewing.as_ref().unwrap().subscriber
        );
        assert_eq!(refused.restricted_qualities, ["chunked"]);
        let granted = resolver(Some("asubscriber0")).resolve(&pgl).await.unwrap();
        assert!(
            granted.viewing.as_ref().unwrap().signed_in
                && granted.viewing.as_ref().unwrap().subscriber
        );
        assert!(
            !granted.viewing.as_ref().unwrap().ads,
            "a subscriber is shown none"
        );
        assert!(
            granted.restricted_qualities.is_empty(),
            "nothing is kept back"
        );

        // And what the viewer is told, opening the stream.
        let open = |token: Option<&'static str>| {
            let client = client.clone();
            let service = Service::Twitch(pgl.clone(), resolver(token));
            async move {
                probe_through(
                    "https://twitch.tv/pgl",
                    client,
                    &StreamOptions::default(),
                    Some(service),
                )
                .await
                .expect("the stream opens")
                .1
            }
        };
        let as_guest = open(None).await;
        assert_eq!(
            as_guest.notices,
            [
                "Source is for the channel's subscribers; sign in to Twitch under Accounts as one \
              to be offered it"
            ]
        );
        let not_one = open(Some("notasubscriber")).await;
        assert_eq!(
            not_one.notices,
            ["Source is for the channel's subscribers, and your account is not one"]
        );
        let one = open(Some("asubscriber0")).await;
        assert!(one.notices.is_empty(), "{:?}", one.notices);
        let viewing = one.about.viewing.as_deref().unwrap_or_default();
        assert!(
            viewing.starts_with("signed in · subscriber · no advertisements"),
            "{viewing}"
        );
    }

    /// What the service says reaches the description (#502), the whole way:
    /// a Twitch resolver pointed at the fixture's server answers for the
    /// GraphQL API and for usher both, and `probe_through` does the rest.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn what_twitch_says_reaches_the_description() {
        let segments = fixture::segments(3).await;
        let site = fixture::site(&segments);
        {
            let mut files = site.lock().unwrap();
            for (n, segment) in segments.iter().enumerate() {
                files.insert(format!("/api/channel/hls/seg/{n}.ts"), segment.clone());
            }
            files.insert(
                "/api/channel/hls/pgl.m3u8".into(),
                fixture::playlist(0, 3, &[], true),
            );
            // The recorded answer's shape (`twitch.rs`), cut to what is read.
            let claims = serde_json::json!({
                "authorization": {"forbidden": false, "reason": ""},
                "chansub": {"restricted_bitrates": []},
                "expires": 1796038625,
            });
            let answer = serde_json::json!({"data": {
                "user": {"displayName": "PGL", "stream": {
                    "id": "316468360170",
                    "title": "Grand Final",
                    "viewersCount": 73484,
                    "createdAt": "2026-12-13T05:24:47Z",
                    "game": {"displayName": "Counter-Strike"},
                }},
                "streamPlaybackAccessToken": {"value": claims.to_string(), "signature": "0123"},
            }});
            files.insert("/gql".into(), answer.to_string().into_bytes());
            // Signed in (#507), the same answer under the viewer's own
            // title, so a test can tell whose it got; and a session Twitch
            // no longer takes, refused as it refuses one.
            let mut signed = answer.clone();
            signed["data"]["user"]["stream"]["title"] = "Asked as the viewer".into();
            files.insert(
                "/gql as goodtoken0123".into(),
                signed.to_string().into_bytes(),
            );
            files.insert(
                "401 /gql as expiredtoken".into(),
                br#"{"error":"Unauthorized","status":401,"message":"The \"Authorization\" token is invalid."}"#
                    .to_vec(),
            );
            // An integrity check asked of signed-in viewers only.
            files.insert(
                "401 /gql as wantsintegrity".into(),
                br#"{"error":"Unauthorized","status":401,"message":"Client-Integrity token is missing"}"#
                    .to_vec(),
            );
        }
        let addr = fixture::serve(site).await;
        let client = HttpClient::shared().unwrap();
        let resolver = twitch::Resolver::new(client.clone())
            .with_endpoints(format!("http://{addr}/gql"), format!("http://{addr}"));
        let service = Service::Twitch(twitch::Target::Channel("pgl".into()), resolver);

        let (_, description) = probe_through(
            "https://twitch.tv/pgl",
            client.clone(),
            &StreamOptions::default(),
            Some(service),
        )
        .await
        .expect("the stream opens");
        let about = &description.about;
        assert_eq!(about.title.as_deref(), Some("Grand Final"));
        assert_eq!(about.by.as_deref(), Some("PGL"));
        assert_eq!(about.category.as_deref(), Some("Counter-Strike"));
        assert_eq!(about.viewers, Some(73484));
        assert_eq!(about.name().as_deref(), Some("Grand Final — PGL"));
        // What is shown and remembered is the page, not the playlist.
        assert_eq!(
            description.location,
            Location::Url("https://twitch.tv/pgl".into())
        );
        assert!(description.notices.is_empty());

        // Signed in, the request carries the session and the answer is the
        // viewer's; refused, the stream is asked for again as a guest, and
        // the viewer is told.
        let signed_in = |token: &str| {
            let resolver = twitch::Resolver::new(client.clone())
                .with_endpoints(format!("http://{addr}/gql"), format!("http://{addr}"))
                .with_token(twitch::AuthToken::new(token));
            Some(Service::Twitch(
                twitch::Target::Channel("pgl".into()),
                resolver,
            ))
        };
        let options = StreamOptions::default();
        let (_, description) = probe_through(
            "https://twitch.tv/pgl",
            client.clone(),
            &options,
            signed_in("goodtoken0123"),
        )
        .await
        .expect("the stream opens");
        assert_eq!(
            description.about.title.as_deref(),
            Some("Asked as the viewer")
        );
        assert!(description.notices.is_empty());
        let (_, description) = probe_through(
            "https://twitch.tv/pgl",
            client.clone(),
            &options,
            signed_in("expiredtoken"),
        )
        .await
        .expect("the stream opens anyway");
        assert_eq!(description.about.title.as_deref(), Some("Grand Final"));
        assert_eq!(description.notices.len(), 1, "{:?}", description.notices);
        assert!(
            description.notices[0].contains("did not accept the sign-in"),
            "{:?}",
            description.notices
        );
        // Asked for an integrity check signed in, it plays as a guest too,
        // and the notice does not send the viewer to sign in again.
        let (_, description) = probe_through(
            "https://twitch.tv/pgl",
            client.clone(),
            &options,
            signed_in("wantsintegrity"),
        )
        .await
        .expect("the stream opens as a guest");
        assert_eq!(description.about.title.as_deref(), Some("Grand Final"));
        assert_eq!(description.notices.len(), 1, "{:?}", description.notices);
        let notice = &description.notices[0];
        assert!(notice.contains("integrity check"), "{notice}");
        assert!(!notice.contains("Sign in"), "{notice}");
    }

    /// Who of those followed is live (#509): asked with the session and a
    /// device id, which is what makes the answer the viewer's; nothing is
    /// asked signed out.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_followed_channels_are_asked_as_the_viewer_on_a_device() {
        let site = fixture::Site::default();
        {
            let mut files = site.lock().unwrap();
            let sections = |id: &str| {
                serde_json::json!({"data": {"sideNav": {"sections": {"edges": [
                    {"node": {"id": id, "content": {"edges": [{"node": {
                        "__typename": "Stream",
                        "title": "Grand Final",
                        "viewersCount": 73484,
                        "createdAt": "2026-12-13T05:24:47Z",
                        "game": {"displayName": "Counter-Strike"},
                        "broadcaster": {"login": "pgl", "displayName": "PGL"},
                    }}]}}},
                ]}}}})
                .to_string()
                .into_bytes()
            };
            files.insert(
                "/gql as goodtoken0123 on a device".into(),
                sections("provider-side-nav-followed-channels-1"),
            );
            // Without a device id, the popular channels: what a guest gets.
            files.insert("/gql as goodtoken0123".into(), sections(""));
        }
        let addr = fixture::serve(site).await;
        let resolver = |token: Option<&str>| {
            twitch::Resolver::new(HttpClient::shared().unwrap())
                .with_endpoints(format!("http://{addr}/gql"), format!("http://{addr}"))
                .with_token(token.and_then(twitch::AuthToken::new))
        };
        let live = resolver(Some("goodtoken0123")).followed().await.unwrap();
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].login, "pgl");
        assert_eq!(live[0].about.title.as_deref(), Some("Grand Final"));
        assert_eq!(
            resolver(None).followed().await,
            Err(twitch::TwitchError::NotSignedIn)
        );
    }

    /// Who Twitch sees (#507): the viewer a session belongs to, nobody
    /// without one, and a session it no longer takes said as that.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn twitch_says_whose_session_it_is() {
        let site = fixture::Site::default();
        {
            let mut files = site.lock().unwrap();
            files.insert(
                "/gql as goodtoken0123".into(),
                br#"{"data":{"currentUser":{"login":"somebody","displayName":"Somebody"}}}"#
                    .to_vec(),
            );
            files.insert("/gql".into(), br#"{"data":{"currentUser":null}}"#.to_vec());
            files.insert(
                "401 /gql as wantsintegrity".into(),
                br#"{"error":"Unauthorized","status":401,"message":"Client-Integrity token is missing"}"#
                    .to_vec(),
            );
            // A display name the settings could not keep is the login.
            files.insert(
                "/gql as blankname0123".into(),
                br#"{"data":{"currentUser":{"login":"somebody","displayName":"  \n "}}}"#.to_vec(),
            );
            files.insert(
                "401 /gql as expiredtoken".into(),
                br#"{"error":"Unauthorized","status":401,"message":"The \"Authorization\" token is invalid."}"#
                    .to_vec(),
            );
        }
        let addr = fixture::serve(site).await;
        let resolver = |token: Option<&str>| {
            twitch::Resolver::new(HttpClient::shared().unwrap())
                .with_endpoints(format!("http://{addr}/gql"), format!("http://{addr}"))
                .with_token(token.and_then(twitch::AuthToken::new))
        };
        assert_eq!(
            resolver(Some("goodtoken0123")).viewer().await,
            Ok(twitch::Viewer {
                login: "somebody".into(),
                display_name: "Somebody".into(),
            })
        );
        assert_eq!(
            resolver(None).viewer().await,
            Err(twitch::TwitchError::NotSignedIn)
        );
        assert_eq!(
            resolver(Some("wantsintegrity")).viewer().await,
            Err(twitch::TwitchError::IntegrityRequired)
        );
        assert_eq!(
            resolver(Some("blankname0123"))
                .viewer()
                .await
                .map(|viewer| viewer.display_name),
            Ok("somebody".into())
        );
        assert_eq!(
            resolver(Some("expiredtoken")).viewer().await,
            Err(twitch::TwitchError::SignInRefused(
                "The \"Authorization\" token is invalid.".into()
            ))
        );
    }

    /// A 401 to a guest refused no sign-in (#507): it is Twitch's answer,
    /// in its words — never "sign in again" to someone who never did.
    #[tokio::test]
    async fn a_guest_refused_is_not_told_to_sign_in_again() {
        let site = fixture::Site::default();
        site.lock().unwrap().insert(
            "401 /gql".into(),
            br#"{"error":"Unauthorized","status":401,"message":"Client-ID is not allowed"}"#
                .to_vec(),
        );
        let addr = fixture::serve(site).await;
        let resolver = twitch::Resolver::new(HttpClient::shared().unwrap())
            .with_endpoints(format!("http://{addr}/gql"), format!("http://{addr}"));
        for target in [
            twitch::Target::Channel("pgl".into()),
            twitch::Target::Clip("SomeSlug-abc".into()),
        ] {
            assert_eq!(
                resolver.resolve(&target).await.map(drop),
                Err(twitch::TwitchError::Api("Client-ID is not allowed".into())),
                "{target:?}"
            );
        }
        // Signed in, refused, and refused again as a guest: the guest's
        // refusal is the one said.
        let signed = resolver.with_token(twitch::AuthToken::new("expiredtoken"));
        assert_eq!(
            signed
                .resolve(&twitch::Target::Channel("pgl".into()))
                .await
                .map(drop),
            Err(twitch::TwitchError::Api("Client-ID is not allowed".into()))
        );
    }

    async fn open(addr: std::net::SocketAddr) -> Engine {
        let url = format!("http://{addr}/live/playlist.m3u8");
        let probed = engine::probe_url(&url, &StreamOptions::default())
            .await
            .expect("the stream opens");
        Engine::build(probed, &options()).expect("the pipeline builds")
    }

    /// Take frames, as a host does, until `done` or the stream ends.
    /// Returns how the stream ended, if it did.
    pub(crate) async fn watch(engine: &Engine, done: impl Fn(u64) -> bool) -> Option<EndReason> {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            while engine
                .mailbox
                .take_due(ClockTime::NONE, DEFAULT_MAX_LATENESS)
                .is_some()
            {}
            let presented = engine.mailbox.stats().presented;
            if let Some(reason) = engine.mailbox.end_reason()
                && !engine.mailbox.has_frame()
            {
                return Some(reason);
            }
            if done(presented) {
                return None;
            }
            assert!(Instant::now() < deadline, "stuck at {presented} frames");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// An on-demand presentation through the player's own graph: every
    /// frame the encoder made is a frame the host is handed, and the run
    /// ends because the playlist does.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_finished_presentation_plays_to_its_end() {
        let segments = fixture::segments(4).await;
        let site = fixture::site(&segments);
        site.lock().unwrap().insert(
            "/live/playlist.m3u8".into(),
            fixture::playlist(0, 4, &[], true),
        );
        let addr = fixture::serve(site).await;
        let engine = open(addr).await;

        assert!(!engine.is_live());
        assert_eq!(engine.source.duration, ClockTime::from_secs(4));
        let video = engine.source.video.as_ref().expect("a picture");
        assert_eq!(video.codec, VideoCodecKind::H264);
        assert!(engine.source.audio.is_none(), "the fixture has no sound");
        assert_eq!(
            engine.source.location.label(),
            format!("{addr}/.../playlist.m3u8")
        );

        let end = watch(&engine, |_| false).await;
        assert!(matches!(end, Some(EndReason::Eos)), "{end:?}");
        assert_eq!(engine.mailbox.stats().presented, 4 * u64::from(FPS));
        engine.teardown().await;
    }

    /// #346: a finished presentation seeks, and shows the frame that was
    /// asked for — not the one at the top of the segment it falls in, a
    /// second earlier.
    ///
    /// The seek goes in before the player has taken a frame, the way a
    /// film is resumed where it was left: whether it reaches the source
    /// before the first buffer or after a few, what follows is the same.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_seek_in_a_finished_presentation_shows_the_frame_asked_for() {
        use parallax::event::{SeekEvent, SeekFlags};

        let seconds = 6;
        let segments = fixture::segments(seconds).await;
        let site = fixture::site(&segments);
        site.lock().unwrap().insert(
            "/live/playlist.m3u8".into(),
            fixture::playlist(0, seconds as usize, &[], true),
        );
        let mut engine = open(fixture::serve(site).await).await;
        assert!(!engine.is_live());
        assert!(engine.handle().seekable(), "a finished presentation seeks");

        let target = ClockTime::from_millis(2_500);
        let seek = SeekEvent::new_time(target).with_flags(
            SeekFlags::FLUSH | SeekFlags::KEY_UNIT | SeekFlags::ACCURATE | SeekFlags::SNAP_BEFORE,
        );
        let seqnum = seek.seqnum();
        assert!(engine.handle().dispatch_seek(seek));

        // Take frames as a host does, sorted by the flush generation they
        // belong to: the last generation is what the seek produced.
        let mut frames: Vec<(u64, ClockTime)> = Vec::new();
        let mut done = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            while let Some(paced) = engine
                .mailbox
                .take_due(ClockTime::NONE, DEFAULT_MAX_LATENESS)
            {
                frames.push((paced.generation, paced.frame.data.metadata().pts));
            }
            for message in engine.poll_bus() {
                if let MessageKind::SeekDone {
                    seqnum, position, ..
                } = message.kind
                {
                    done.push((seqnum, position));
                }
            }
            if engine.mailbox.end_reason().is_some() && !engine.mailbox.has_frame() {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "stuck at {} frames",
                frames.len()
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        // Said once, and where it landed: the top of the third segment.
        assert_eq!(done, [(seqnum, Some(2_000_000_000))]);
        let after = frames
            .iter()
            .map(|(generation, _)| *generation)
            .max()
            .unwrap();
        let shown: Vec<ClockTime> = frames
            .iter()
            .filter(|(generation, _)| *generation == after)
            .map(|(_, pts)| *pts)
            .collect();
        // The first frame shown is the one asked for; the half second
        // between the segment's keyframe and it was decoded and dropped.
        assert_eq!(shown[0], target);
        assert_eq!(
            shown.len() as u64,
            (seconds * 1000 - 2_500) * u64::from(FPS) / 1000,
            "and from there to the end, every frame"
        );
        // Where it ends is the end, on the axis the seek was asked on.
        assert_eq!(engine.source.duration, ClockTime::from_secs(seconds));
        let position = engine.position();
        assert!(
            position > ClockTime::from_millis(5_900) && position <= ClockTime::from_secs(seconds),
            "position {position}"
        );
        engine.teardown().await;
    }

    /// #348: an HLS presentation in fragmented MP4 — made by ffmpeg, not by
    /// anything here — through the player's own graph. The graph is chosen
    /// by what the playlist says its segments are; the tracks come from the
    /// initialization segment; and every frame is shown, B-frames and all.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_fragmented_mp4_presentation_plays() {
        let fixture = |name: &str| {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../tests/fixtures/fmp4/h264")
                .join(name);
            std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        };
        let site = fixture::site(&[]);
        {
            let mut files = site.lock().unwrap();
            for name in ["playlist.m3u8", "init.mp4", "seg0.m4s", "seg1.m4s"] {
                files.insert(format!("/live/{name}"), fixture(name));
            }
        }
        let engine = open(fixture::serve(site).await).await;

        let video = engine.source.video.as_ref().expect("a picture");
        assert_eq!(video.codec, VideoCodecKind::H264);
        assert_eq!((video.width, video.height), (64, 64));
        let audio = engine
            .source
            .audio
            .as_ref()
            .expect("the tracks say there is sound");
        assert_eq!(audio.codec, AudioCodecKind::Aac);
        assert_eq!((audio.sample_rate, audio.channels), (48_000, 1));
        assert!(audio.extradata.is_some(), "what the decoder is built from");
        assert!(!engine.is_live());
        assert_eq!(engine.source.duration, ClockTime::from_secs(2));
        assert!(engine.handle().seekable());

        let end = watch(&engine, |_| false).await;
        assert!(matches!(end, Some(EndReason::Eos)), "{end:?}");
        assert_eq!(
            engine.mailbox.stats().presented,
            50,
            "two seconds at 25 fps"
        );
        engine.teardown().await;
    }

    /// The break an advertisement makes: two encodings, each starting its
    /// timestamps from zero, spliced behind `#EXT-X-DISCONTINUITY`. The
    /// picture does not freeze at the join — every frame of both is shown.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_discontinuity_mid_stream_does_not_freeze_the_picture() {
        let first = fixture::segments(2).await;
        let second = fixture::segments(3).await;
        let both: Vec<Vec<u8>> = first.into_iter().chain(second).collect();
        let site = fixture::site(&both);
        site.lock().unwrap().insert(
            "/live/playlist.m3u8".into(),
            fixture::playlist(0, 5, &[2], true),
        );
        let engine = open(fixture::serve(site).await).await;

        let end = watch(&engine, |_| false).await;
        assert!(matches!(end, Some(EndReason::Eos)), "{end:?}");
        assert_eq!(
            engine.mailbox.stats().presented,
            5 * u64::from(FPS),
            "both sides of the break, whole"
        );
        engine.teardown().await;
    }

    /// A playlist still being written: joined near its edge, followed as it
    /// grows, and over when it says it is.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_live_presentation_is_followed_until_it_ends() {
        let segments = fixture::segments(8).await;
        let site = fixture::site(&segments);
        let list = |listed, ended| fixture::playlist(0, listed, &[], ended);
        site.lock()
            .unwrap()
            .insert("/live/playlist.m3u8".into(), list(5, false));
        let engine = open(fixture::serve(site.clone()).await).await;

        assert!(engine.is_live());
        assert_eq!(
            engine.source.duration,
            ClockTime::NONE,
            "live has no length"
        );
        // Joined three segments back from the end: 2, 3 and 4.
        let fps = u64::from(FPS);
        assert!(watch(&engine, |shown| shown >= 3 * fps - 1).await.is_none());
        let hls = engine.hls.clone().expect("an HLS source");
        assert!(hls.is_live());

        // The broadcast goes on, then stops.
        site.lock()
            .unwrap()
            .insert("/live/playlist.m3u8".into(), list(8, true));
        let end = watch(&engine, |_| false).await;
        assert!(matches!(end, Some(EndReason::Eos)), "{end:?}");
        assert_eq!(engine.mailbox.stats().presented, 6 * fps, "segments 2 to 7");
        assert_eq!(hls.segments_skipped(), 0);
        engine.teardown().await;
    }

    /// A stream with no sound says so in its tables, and the probe takes
    /// its word: it does not read on, megabyte after megabyte, for an audio
    /// frame that is not coming.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stream_with_no_sound_is_not_waited_on() {
        let segment = fixture::segments(1).await.remove(0);
        let mut demux = TsDemux::new();
        let mut head = Head::default();
        let mut read = 0;
        for packet in segment.chunks(188 * 8) {
            head.take(&demux.push(packet).unwrap());
            head.declare(&demux);
            read += packet.len();
            if head.settled() {
                break;
            }
        }
        assert!(head.settled(), "the table and the first picture are enough");
        assert_eq!(head.video, Some(TsStreamType::H264));
        assert_eq!(head.audio, None);
        // Settled on the first access unit that completed — a keyframe and
        // the start of the next — not at the end of the segment.
        assert!(
            read < segment.len() / 2,
            "read {read} of {} bytes",
            segment.len()
        );

        // Before any table has been read, nothing is settled: "no audio
        // yet" is not "no audio".
        assert!(!Head::default().settled());
    }

    /// What the probe took out of the source goes back exactly as it came:
    /// the same bytes, in the same buffers, with the metadata the source
    /// put on them. Checked against a second source that was never probed.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn what_the_probe_read_is_replayed_as_the_source_produced_it() {
        let segments = fixture::segments(3).await;
        let site = fixture::site(&segments);
        // The first segment sits behind a discontinuity, as a stream that
        // opens on an advertisement does: its first buffer is flagged.
        site.lock().unwrap().insert(
            "/live/playlist.m3u8".into(),
            fixture::playlist(0, 3, &[0], true),
        );
        let addr = fixture::serve(site).await;
        let url = format!("http://{addr}/live/playlist.m3u8");

        async fn drain(source: &mut impl AsyncSource) -> Vec<(Vec<u8>, bool, ClockTime, bool)> {
            let mut out = Vec::new();
            loop {
                let mut ctx = ProduceContext::without_buffer();
                match source.produce(&mut ctx).await.unwrap() {
                    ProduceResult::OwnBuffer(buffer) => {
                        let meta = buffer.metadata();
                        out.push((
                            buffer.as_bytes().to_vec(),
                            meta.is_discont(),
                            meta.pts,
                            meta.format.is_some(),
                        ));
                    }
                    ProduceResult::Eos => return out,
                    _ => {}
                }
            }
        }

        let mut plain = HlsSrc::open(&url, HlsSrcConfig::default()).await.unwrap();
        let expected = drain(&mut plain).await;
        assert!(expected[0].1, "the stream opens on a discontinuity");
        assert_eq!(expected[0].2, ClockTime::NONE);

        let mut probed = HlsSrc::open(&url, HlsSrcConfig::default()).await.unwrap();
        let (taken, head) = read_head(&mut probed).await.unwrap();
        assert!(!taken.chunks.is_empty(), "the probe took something");
        assert_eq!(head.video, Some(TsStreamType::H264));
        let mut replayed = Replayed::new(taken, probed);
        assert_eq!(drain(&mut replayed).await, expected);
    }

    /// The stream that is playing, opened again — for another quality —
    /// is opened from the playlist it was first opened from. Where a
    /// request for that playlist starts a viewing session (Twitch, which
    /// starts every one with an advertisement), asking again is sitting
    /// through the opening again.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stream_opened_again_stays_in_its_session() {
        let site = fixture::site(&fixture::segments(2).await);
        let master = |low: &str| {
            format!(
                "#EXTM3U\n\
                 #EXT-X-STREAM-INF:BANDWIDTH=900000,RESOLUTION=160x120,CODECS=\"avc1.42001f\"\n\
                 playlist.m3u8\n\
                 #EXT-X-STREAM-INF:BANDWIDTH=400000,RESOLUTION=80x60,CODECS=\"avc1.42001f\"\n\
                 {low}.m3u8\n"
            )
            .into_bytes()
        };
        {
            let mut files = site.lock().unwrap();
            files.insert("/live/master.m3u8".into(), master("low"));
            for name in ["playlist", "low"] {
                files.insert(
                    format!("/live/{name}.m3u8"),
                    fixture::playlist(0, 2, &[], true),
                );
            }
        }
        let addr = fixture::serve(site.clone()).await;
        let url = format!("http://{addr}/live/master.m3u8");
        let size = |engine: &Engine| {
            let video = engine.source.video.as_ref().unwrap();
            (video.width, video.height)
        };

        let probed = engine::probe_url(&url, &StreamOptions::default())
            .await
            .unwrap();
        let engine = Engine::build(probed, &options()).unwrap();
        assert_eq!(size(&engine), (160, 120));
        let session = engine.hls.as_ref().unwrap().master();
        assert!(session.is_some());
        engine.teardown().await;

        // Asked again, this origin has nothing to answer with: opening at
        // all means it was not asked.
        site.lock().unwrap().remove("/live/master.m3u8");
        let again = StreamOptions {
            quality: Some("lowest".into()),
            session,
            ..Default::default()
        };
        let probed = engine::probe_url(&url, &again)
            .await
            .expect("opened from the playlist in hand");
        let engine = Engine::build(probed, &options()).unwrap();
        assert_eq!(size(&engine), (80, 60), "and it is the quality asked for");
        engine.teardown().await;

        // A session ends when the origin says so: its addresses stop
        // working. Then the address is opened as if for the first time.
        {
            let mut files = site.lock().unwrap();
            files.remove("/live/low.m3u8");
            files.insert("/live/master.m3u8".into(), master("fresh"));
            files.insert(
                "/live/fresh.m3u8".into(),
                fixture::playlist(0, 2, &[], true),
            );
        }
        let probed = engine::probe_url(&url, &again)
            .await
            .expect("a new session, since the old one is over");
        let engine = Engine::build(probed, &options()).unwrap();
        assert_eq!(size(&engine), (80, 60));
        engine.teardown().await;
    }

    /// What the source says while it is being probed is not lost with the
    /// probe: its variant menu, and — here — its warning that the variant's
    /// sound is somewhere this player does not fetch it from. Dropped, that
    /// warning is a stream that plays silent with no reason given.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn what_the_source_said_during_the_probe_reaches_the_bus() {
        let segments = fixture::segments(2).await;
        let site = fixture::site(&segments);
        {
            let mut files = site.lock().unwrap();
            files.insert(
                "/live/master.m3u8".into(),
                b"#EXTM3U\n\
                  #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"aac\",NAME=\"English\",URI=\"audio.m3u8\"\n\
                  #EXT-X-STREAM-INF:BANDWIDTH=900000,RESOLUTION=160x120,CODECS=\"avc1.42001f\",AUDIO=\"aac\"\n\
                  playlist.m3u8\n\
                  #EXT-X-STREAM-INF:BANDWIDTH=400000,RESOLUTION=80x60,CODECS=\"avc1.42001f\",AUDIO=\"aac\"\n\
                  playlist.m3u8\n"
                    .to_vec(),
            );
            files.insert(
                "/live/playlist.m3u8".into(),
                fixture::playlist(0, 2, &[], true),
            );
        }
        let addr = fixture::serve(site).await;
        let url = format!("http://{addr}/live/master.m3u8");
        let probed = engine::probe_url(&url, &StreamOptions::default())
            .await
            .unwrap();
        let mut engine = Engine::build(probed, &options()).unwrap();
        // The picture size came from the playlist, the stream not saying.
        let video = engine.source.video.clone().unwrap();
        assert_eq!((video.width, video.height), (160, 120));

        let mut said = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(30);
        while engine.mailbox.end_reason().is_none() || engine.mailbox.has_frame() {
            assert!(Instant::now() < deadline);
            while engine
                .mailbox
                .take_due(ClockTime::NONE, DEFAULT_MAX_LATENESS)
                .is_some()
            {}
            said.extend(engine.poll_bus().into_iter().map(|message| message.kind));
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        said.extend(engine.poll_bus().into_iter().map(|message| message.kind));

        assert!(
            said.iter().any(|kind| matches!(
                kind,
                MessageKind::Warning { warning, .. } if warning.contains("no sound")
            )),
            "the silent-stream warning: {said:?}"
        );
        assert!(
            said.iter().any(|kind| matches!(
                kind,
                MessageKind::StreamCollection { streams } if streams.len() == 2
            )),
            "the variant menu"
        );
        engine.teardown().await;
    }

    /// A stream with sound, through the player's own audio branch: the ADTS
    /// decoder, the downmix, the conform stage, the gain and the sink. The
    /// device is ALSA's `null`, which needs no sound card and takes samples
    /// as fast as they are written — so this shows the branch *plays*, every
    /// frame of it, and nothing about whether sound and picture stay in
    /// step: that needs a device that keeps time.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stream_with_sound_plays_through_the_audio_branch() {
        let seconds = 3;
        let segments = fixture::segments_with_sound(seconds).await;
        let site = fixture::site(&segments);
        site.lock().unwrap().insert(
            "/live/playlist.m3u8".into(),
            fixture::playlist(0, seconds as usize, &[], true),
        );
        let addr = fixture::serve(site).await;
        let url = format!("http://{addr}/live/playlist.m3u8");
        let probed = engine::probe_url(&url, &StreamOptions::default())
            .await
            .unwrap();

        // The probe heard the sound and what it is.
        let audio = probed
            .description
            .audio
            .clone()
            .expect("the stream has sound");
        assert_eq!(audio.codec, AudioCodecKind::AacAdts);
        assert_eq!((audio.sample_rate, audio.channels), (48_000, 1));

        let options = Options {
            audio: true,
            audio_device: "null".into(),
            ..options()
        };
        let engine = Engine::build(probed, &options).unwrap();
        if let Some(why) = &engine.audio_problem {
            // No ALSA configuration at all on this machine: there is no
            // audio branch to test, and saying so beats pretending.
            eprintln!("skipped: ALSA's null device is unavailable ({why})");
            engine.teardown().await;
            return;
        }
        assert!(engine.has_audio());

        let end = watch(&engine, |_| false).await;
        assert!(matches!(end, Some(EndReason::Eos)), "{end:?}");
        assert_eq!(
            engine.mailbox.stats().presented,
            seconds * u64::from(FPS),
            "every picture, with the audio branch running beside it"
        );
        engine.teardown().await;
    }

    /// A presentation whose sound is a rendition of its own, as YouTube
    /// serves every stream (#360): the probe hears the rendition, so the
    /// audio branch is built, and every picture plays beside it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stream_whose_sound_is_a_rendition_plays_through_the_audio_branch() {
        let seconds = 3;
        let segments = fixture::segments(seconds).await;
        let site = fixture::site(&segments);
        {
            let mut files = site.lock().unwrap();
            files.insert(
                "/live/master.m3u8".into(),
                b"#EXTM3U\n\
                  #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"233\",NAME=\"Default\",DEFAULT=YES,URI=\"audio.m3u8\"\n\
                  #EXT-X-STREAM-INF:BANDWIDTH=300000,CODECS=\"avc1.42c00d,mp4a.40.2\",RESOLUTION=160x120,AUDIO=\"233\"\n\
                  video.m3u8\n"
                    .to_vec(),
            );
            let video = fixture::playlist(0, seconds as usize, &[], true);
            let audio = String::from_utf8(video.clone())
                .unwrap()
                .replace("seg/", "a/");
            files.insert("/live/video.m3u8".into(), video);
            files.insert("/live/audio.m3u8".into(), audio.into_bytes());
            // Each segment's sound starts where its picture does.
            for (n, segment) in segments.iter().enumerate() {
                let mut demux = TsDemux::new();
                let mut frames = demux.push(segment).unwrap();
                frames.extend(demux.flush());
                let start = frames.iter().filter_map(|f| f.pts).min().unwrap();
                files.insert(format!("/live/a/{n}.ts"), fixture::packed_audio(start, 1.0));
            }
        }
        let addr = fixture::serve(site).await;
        let url = format!("http://{addr}/live/master.m3u8");
        let probed = engine::probe_url(&url, &StreamOptions::default())
            .await
            .unwrap();

        let audio = probed
            .description
            .audio
            .clone()
            .expect("the rendition's sound is heard");
        assert_eq!(audio.codec, AudioCodecKind::AacAdts);
        assert_eq!((audio.sample_rate, audio.channels), (48_000, 1));

        let options = Options {
            audio: true,
            audio_device: "null".into(),
            ..options()
        };
        let engine = Engine::build(probed, &options).unwrap();
        if let Some(why) = &engine.audio_problem {
            eprintln!("skipped: ALSA's null device is unavailable ({why})");
            engine.teardown().await;
            return;
        }
        assert!(engine.has_audio());

        let end = watch(&engine, |_| false).await;
        assert!(matches!(end, Some(EndReason::Eos)), "{end:?}");
        assert_eq!(
            engine.mailbox.stats().presented,
            seconds * u64::from(FPS),
            "every picture, with the rendition's sound playing beside it"
        );
        engine.teardown().await;
    }

    /// With no audio branch to play it, the rendition is not asked for at
    /// all (#419): the origin here has none, and remembers being asked.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn with_no_audio_a_rendition_is_not_fetched() {
        let seconds = 2;
        let segments = fixture::segments(seconds).await;
        let site = fixture::site(&segments);
        {
            let mut files = site.lock().unwrap();
            files.insert(
                "/live/master.m3u8".into(),
                b"#EXTM3U\n\
                  #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"233\",NAME=\"Default\",DEFAULT=YES,URI=\"audio.m3u8\"\n\
                  #EXT-X-STREAM-INF:BANDWIDTH=300000,CODECS=\"avc1.42c00d,mp4a.40.2\",RESOLUTION=160x120,AUDIO=\"233\"\n\
                  video.m3u8\n"
                    .to_vec(),
            );
            let video = fixture::playlist(0, seconds as usize, &[], true);
            files.insert("/live/video.m3u8".into(), video);
        }
        let asked = |site: &fixture::Site| {
            site.lock()
                .unwrap()
                .contains_key(&fixture::missed("/live/audio.m3u8"))
        };
        let addr = fixture::serve(site.clone()).await;
        let url = format!("http://{addr}/live/master.m3u8");

        let quiet = StreamOptions {
            no_audio: true,
            ..Default::default()
        };
        let probed = engine::probe_url(&url, &quiet).await.unwrap();
        assert!(probed.description.audio.is_none());
        let engine = Engine::build(probed, &options()).unwrap();
        let end = watch(&engine, |_| false).await;
        assert!(matches!(end, Some(EndReason::Eos)), "{end:?}");
        assert_eq!(engine.mailbox.stats().presented, seconds * u64::from(FPS));
        engine.teardown().await;
        assert!(
            !asked(&site),
            "the rendition's playlist was never requested"
        );

        // And the test can tell: asked the usual way, it is requested.
        let _ = engine::probe_url(&url, &StreamOptions::default()).await;
        assert!(asked(&site));
    }

    /// A video with dubbed sound, as YouTube serves one: no rendition is
    /// default, the dubs come first in the order of their language codes
    /// and the original last. The viewer's language is the one fetched —
    /// and no other is asked for.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stream_plays_in_the_viewers_language() {
        let seconds = 2;
        let segments = fixture::segments(seconds).await;
        let site = fixture::site(&segments);
        {
            let mut files = site.lock().unwrap();
            files.insert(
                "/live/master.m3u8".into(),
                "#EXTM3U\n\
                 #EXT-X-MEDIA:URI=\"ar.m3u8\",TYPE=AUDIO,GROUP-ID=\"234\",LANGUAGE=\"ar\",NAME=\"Arabic - dubbed\",DEFAULT=NO,AUTOSELECT=YES\n\
                 #EXT-X-MEDIA:URI=\"fr.m3u8\",TYPE=AUDIO,GROUP-ID=\"234\",LANGUAGE=\"fr\",NAME=\"Français - dubbed\",DEFAULT=NO,AUTOSELECT=YES\n\
                 #EXT-X-MEDIA:URI=\"en.m3u8\",TYPE=AUDIO,GROUP-ID=\"234\",LANGUAGE=\"en-US\",NAME=\"English - original\",DEFAULT=NO,AUTOSELECT=YES\n\
                 #EXT-X-STREAM-INF:BANDWIDTH=300000,CODECS=\"avc1.42c00d,mp4a.40.2\",RESOLUTION=160x120,AUDIO=\"234\"\n\
                 video.m3u8\n"
                    .as_bytes()
                    .to_vec(),
            );
            let video = fixture::playlist(0, seconds as usize, &[], true);
            let audio = String::from_utf8(video.clone())
                .unwrap()
                .replace("seg/", "a/");
            files.insert("/live/video.m3u8".into(), video);
            files.insert("/live/fr.m3u8".into(), audio.into_bytes());
            for (n, segment) in segments.iter().enumerate() {
                let mut demux = TsDemux::new();
                let mut frames = demux.push(segment).unwrap();
                frames.extend(demux.flush());
                let start = frames.iter().filter_map(|f| f.pts).min().unwrap();
                files.insert(format!("/live/a/{n}.ts"), fixture::packed_audio(start, 1.0));
            }
        }
        let asked = |path: &str| site.lock().unwrap().contains_key(&fixture::missed(path));
        let addr = fixture::serve(site.clone()).await;
        let url = format!("http://{addr}/live/master.m3u8");

        let french = StreamOptions {
            languages: vec!["sv".into(), "fr-CA".into()],
            ..Default::default()
        };
        let probed = engine::probe_url(&url, &french).await.unwrap();
        assert!(
            probed.description.audio.is_some(),
            "the French dub is heard"
        );
        let engine = Engine::build(probed, &options()).unwrap();
        let hls = engine.hls.clone().expect("a stream");
        assert_eq!(
            hls.audio().map(|r| r.name.as_str()),
            Some("Français - dubbed")
        );
        assert_eq!(hls.audio_renditions().len(), 3, "the menu offers all three");
        engine.teardown().await;
        assert!(!asked("/live/ar.m3u8") && !asked("/live/en.m3u8"));

        // Chosen by name — from the menu — it is what plays, whatever the
        // viewer's languages say.
        let chosen = StreamOptions {
            audio: Some("English - original".into()),
            ..french
        };
        let _ = engine::probe_url(&url, &chosen).await;
        assert!(asked("/live/en.m3u8"), "the rendition chosen was asked for");
        assert!(!asked("/live/ar.m3u8"));
    }

    /// Qualities kept for subscribers are told to the viewer (#508), in
    /// words that fit whether they are signed in, with the source by name.
    #[test]
    fn qualities_kept_for_subscribers_are_said() {
        assert_eq!(held_back(&[], false), None);
        let guest = held_back(&["chunked".into()], false).unwrap();
        assert!(
            guest.starts_with("Source is for the channel's subscribers"),
            "{guest}"
        );
        assert!(guest.contains("Accounts"), "{guest}");
        let signed = held_back(&["chunked".into(), "720p60".into()], true).unwrap();
        assert_eq!(
            signed,
            "Source, 720p60 are for the channel's subscribers, and your account is not one"
        );
        assert_eq!(
            held_back(&["chunked".into(), "720p60".into()], false).unwrap(),
            "Source, 720p60 are for the channel's subscribers; sign in to Twitch under Accounts \
             as one to be offered them"
        );
    }

    /// The original where the viewer understands it (#929), else the
    /// viewer's languages and then the original; a rendition chosen by name
    /// over both; nothing at all without sound.
    #[test]
    fn the_audio_asked_for_is_the_original_when_it_is_understood() {
        let options = StreamOptions {
            languages: vec!["fr".into(), "de".into()],
            ..Default::default()
        };
        let languages =
            |tags: &[&str]| AudioSelect::Languages(tags.iter().map(|t| t.to_string()).collect());
        assert_eq!(
            options.audio_select(Some("en-US")),
            languages(&["fr", "de", "en-US"])
        );
        // German is understood, so a German video is not heard in French.
        assert_eq!(
            options.audio_select(Some("de")),
            languages(&["de", "fr", "de"])
        );
        // Whatever the region, on either side.
        assert_eq!(
            options.audio_select(Some("de-AT")),
            languages(&["de-AT", "fr", "de"])
        );
        let british = StreamOptions {
            languages: vec!["fr".into(), "en-GB".into()],
            ..Default::default()
        };
        assert_eq!(
            british.audio_select(Some("en-US")),
            languages(&["en-US", "fr", "en-GB"])
        );
        // `fil` is not `fi`.
        assert!(!same_language("fi", "fil"));
        assert_eq!(options.audio_select(None), languages(&["fr", "de"]));
        assert_eq!(
            StreamOptions::default().audio_select(Some("ja")),
            languages(&["ja"])
        );
        assert_eq!(
            StreamOptions::default().audio_select(None),
            AudioSelect::Auto
        );
        let chosen = StreamOptions {
            audio: Some("Deutsch - dubbed".into()),
            ..options.clone()
        };
        assert_eq!(
            chosen.audio_select(Some("en")),
            AudioSelect::Named("Deutsch - dubbed".into())
        );
        let quiet = StreamOptions {
            no_audio: true,
            ..chosen
        };
        assert_eq!(quiet.audio_select(Some("en")), AudioSelect::Off);
    }

    /// A list of languages, as a person types it.
    #[test]
    fn a_typed_list_of_languages_is_read() {
        assert_eq!(read_languages(" fr, en ,FR,").unwrap(), ["fr", "en"]);
        assert!(read_languages("  ").unwrap().is_empty());
        let why = read_languages("fr, english").unwrap_err();
        assert!(why.contains("\"english\""), "{why}");
        // A word `AudioSelect` reads otherwise is no language.
        assert!(read_languages("fr, auto").is_err());
        assert!(read_languages("off").is_err());
    }

    /// What the system says its user reads, as gettext reads it.
    #[test]
    fn the_systems_languages_are_read_from_the_locale() {
        let read = |vars: &[(&str, &str)]| {
            languages_of(|name| {
                vars.iter()
                    .find(|(var, _)| *var == name)
                    .map(|(_, value)| value.to_string())
            })
        };
        assert_eq!(read(&[("LANG", "fr_FR.UTF-8")]), ["fr-FR"]);
        assert_eq!(read(&[("LANG", "de_DE@euro")]), ["de-DE"]);
        assert_eq!(read(&[("LANG", "es")]), ["es"]);
        // `LC_ALL` over `LC_MESSAGES` over `LANG`; an empty one is unset.
        assert_eq!(
            read(&[("LANG", "en_GB.UTF-8"), ("LC_MESSAGES", "it_IT.UTF-8")]),
            ["it-IT"]
        );
        assert_eq!(
            read(&[
                ("LANG", "en_GB.UTF-8"),
                ("LC_MESSAGES", "it_IT"),
                ("LC_ALL", "pt_BR.UTF-8")
            ]),
            ["pt-BR"]
        );
        assert_eq!(read(&[("LANG", "en_GB.UTF-8"), ("LC_ALL", "")]), ["en-GB"]);
        // `LANGUAGE` is a list, best first, ahead of the locale.
        assert_eq!(
            read(&[("LANG", "en_US.UTF-8"), ("LANGUAGE", "fr_CA:fr:en")]),
            ["fr-CA", "fr", "en", "en-US"]
        );
        assert_eq!(
            read(&[("LANG", "fr_FR.UTF-8"), ("LANGUAGE", "fr_FR")]),
            ["fr-FR"]
        );
        // The C locale names no language, and gettext then ignores
        // `LANGUAGE` too.
        assert!(read(&[("LANG", "C.UTF-8"), ("LANGUAGE", "fr")]).is_empty());
        assert!(read(&[("LC_ALL", "POSIX")]).is_empty());
        assert!(read(&[]).is_empty());
    }

    /// A network share that nothing has mounted is refused by name, not
    /// handed to an HTTP client to fail in its own words.
    #[tokio::test]
    async fn a_share_that_is_not_mounted_is_refused_in_words() {
        let probed = engine::probe_url("smb://nas/films/a.mkv", &StreamOptions::default()).await;
        let Err(error) = probed else {
            panic!("a share was opened as a stream");
        };
        let text = format!("{error:#}");
        assert!(text.contains("smb://"), "{text}");
        assert!(text.contains("mounted"), "{text}");
    }

    /// What is not a stream says so before there is a pipeline.
    #[tokio::test]
    async fn an_address_that_is_not_a_playlist_is_refused_in_words() {
        let site = fixture::site(&[]);
        site.lock()
            .unwrap()
            .insert("/film.mp4".into(), b"not a playlist".to_vec());
        let addr = fixture::serve(site.clone()).await;
        let options = StreamOptions::default();

        let film = engine::probe_url(&format!("http://{addr}/film.mp4"), &options)
            .await
            .unwrap_err();
        assert!(
            format!("{film:#}").contains("neither an MP4 nor a Matroska file, nor an HLS playlist"),
            "{film:#}"
        );

        // A real film that could not be read as a file — its server states
        // no length — is not told it is no film: the reader's reason is the
        // answer, and what the playlist reader made of it follows.
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures");
        let film = std::fs::read(fixtures.join("tiny_h264_aac_chapters.mp4")).unwrap();
        site.lock()
            .unwrap()
            .insert("/unsized/film.mp4".into(), film);
        let unsized_film = engine::probe_url(&format!("http://{addr}/unsized/film.mp4"), &options)
            .await
            .unwrap_err();
        let text = format!("{unsized_film:#}");
        let reason = text.find("the server does not say how long the file is");
        let playlist = text.find("as an HLS playlist");
        assert!(
            matches!((reason, playlist), (Some(r), Some(p)) if r < p),
            "the reader's reason leads, the playlist reader's follows: {text}"
        );
        assert!(
            !text.contains("neither an MP4 nor a Matroska file"),
            "nobody read its bytes, so nothing may say what it is not: {text}"
        );

        let gone = engine::probe_url(&format!("http://{addr}/live/playlist.m3u8"), &options)
            .await
            .unwrap_err();
        assert!(format!("{gone:#}").contains("404"), "{gone:#}");
    }

    /// #327: an address that is a film — an MP4 or a Matroska file on a
    /// server — is opened as the file it is: its length, its chapters, and
    /// every frame, through the demuxers a local file plays through.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_file_on_a_server_plays_as_a_file() {
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures");
        let site = fixture::site(&[]);
        for (path, file) in [
            ("/films/film.mkv", "tiny_h264_aac_chapters.mkv"),
            ("/films/film.mp4", "tiny_h264_aac_chapters.mp4"),
            // No extension: what it is comes from its bytes, not its name.
            ("/films/watch", "tiny_h264_aac.mkv"),
        ] {
            let bytes = std::fs::read(fixtures.join(file)).unwrap();
            site.lock().unwrap().insert(path.into(), bytes);
        }
        let addr = fixture::serve(site).await;

        for (path, chapters) in [
            ("/films/film.mkv", 3),
            ("/films/film.mp4", 3),
            ("/films/watch", 0),
        ] {
            let url = format!("http://{addr}{path}");
            let probed = engine::probe_url(&url, &StreamOptions::default())
                .await
                .unwrap_or_else(|e| panic!("{path} opens: {e:#}"));
            assert_eq!(probed.description.chapters.len(), chapters, "{path}");
            assert!(
                matches!(probed.description.location, Location::Url(ref at) if *at == url),
                "{path}"
            );
            let engine = Engine::build(probed, &options()).expect("the pipeline builds");
            assert!(!engine.is_live(), "{path}: a file has an end");
            assert!(engine.source.duration.to_option().is_some(), "{path}");

            let end = watch(&engine, |_| false).await;
            assert!(matches!(end, Some(EndReason::Eos)), "{path}: {end:?}");
            assert_eq!(engine.mailbox.stats().presented, 20, "{path}");
            engine.teardown().await;
        }
    }

    /// What a service says about where to start outranks the playlist only
    /// when it says something (#412).
    #[test]
    fn an_opening_names_a_start_only_when_the_service_knows_one() {
        let opening = |from_start| Opening {
            notices: Vec::new(),
            url: "https://example.org/index.m3u8".into(),
            from_start,
            language: None,
            about: About::default(),
        };
        assert_eq!(opening(true).start(), Some(HlsStart::Beginning));
        assert_eq!(opening(false).start(), None);
    }

    #[test]
    fn a_quality_is_read_the_way_it_is_written() {
        let pick = |quality: Option<&str>| {
            StreamOptions {
                quality: quality.map(str::to_string),
                ..Default::default()
            }
            .variant()
        };
        assert_eq!(pick(None), VariantSelect::Best);
        assert_eq!(pick(Some("best")), VariantSelect::Best);
        assert_eq!(pick(Some("lowest")), VariantSelect::Lowest);
        assert_eq!(pick(Some("720")), VariantSelect::MaxHeight(720));
        assert_eq!(pick(Some("480p")), VariantSelect::MaxHeight(480));
        // A name that happens to start with a height is still a name.
        assert_eq!(pick(Some("720p60")), VariantSelect::Named("720p60".into()));
        assert_eq!(
            pick(Some("1080p60 (source)")),
            VariantSelect::Named("1080p60 (source)".into())
        );
        assert_eq!(
            pick(Some("audio_only")),
            VariantSelect::Named("audio_only".into())
        );
    }

    #[test]
    fn only_a_playlist_address_is_taken_for_one() {
        assert!(looks_like_a_playlist(
            "https://x.example/live/master.m3u8?token=1"
        ));
        assert!(looks_like_a_playlist("https://x.example/A.M3U8"));
        assert!(!looks_like_a_playlist("https://x.example/film.mp4"));
        assert!(!looks_like_a_playlist("https://x.example/watch?v=a.m3u8"));
    }
}
