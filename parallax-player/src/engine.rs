//! Opening a file, building its pipeline, and taking it down again.
//!
//! The interesting part is that this can happen more than once. The old
//! player looped inside the demuxer because winit allows one event loop per
//! process, ever — `AutoVideoSink` owned it, so the pipeline could never be
//! rebuilt without losing the window. With Iced owning the loop there is no
//! window in the pipeline at all, and an [`Engine`] is ordinary disposable
//! state: open a file, tear it down, open another.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, anyhow, bail};

use parallax::clock::ClockTime;
use parallax::control::Controllable;
use parallax::converters::PixelFormat;
use parallax::elements::streaming::HlsSrcHandle;
use parallax::elements::streaming::m3u8::Container;
use parallax::elements::transform::{AudioConform, AudioDownmix, VideoConvertElement};
use parallax::elements::{
    AacDecoder, AlsaFormat, AlsaSink, AppVideoSink, AudioDecoderElement, Dav1dDecoder, Eac3Decoder,
    FileSrc, Gain, GainControl, H264Decoder, MkvCodec, MkvDemux, MkvTrack, MkvTrackType, Mp4Codec,
    Mp4Demux, Mp4DemuxSource, Mp4TrackType, OpusDecoder, TsDemux, TsDemuxElement, VorbisDecoder,
    VpxDecoder,
};
use parallax::elements::{FMp4Demux, FlacDecoder, Mp3Decoder, Mp4Track};
use parallax::format::{AudioFormat, SampleFormat};
use parallax::pipeline::typefind::{MediaType, TypeFindRegistry};
use parallax::pipeline::{Bus, Executor, ExecutorConfig, LinkPolicy, Pipeline, PipelineHandle};
use parallax::video::FrameMailbox;

use crate::location::Location;
use crate::stream::{self, StreamOptions, TsFront, TsSource};

/// Whether to attempt hardware decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum HwDec {
    /// Try hardware, fall back to software.
    Auto,
    /// Software only.
    Off,
}

/// How to build a pipeline, from the command line.
#[derive(Debug, Clone)]
pub struct Options {
    /// Try the GPU video engine for the video track.
    pub hwdec: HwDec,
    /// Play the audio track, when there is one.
    pub audio: bool,
    /// Start with the demuxer's gapless loop switched on.
    ///
    /// Only the starting position: the loop is a live switch
    /// ([`Engine::set_looping`]), which the windowed player keeps in step
    /// with the playlist's repeat mode. While it is on the demuxer rewinds
    /// instead of ending, so the player never sees end-of-stream — which is
    /// exactly why it is on only when the next file would be this one again.
    pub looping: bool,
    /// Finished frames the decoder may run ahead of the screen.
    pub decode_ahead: usize,
    /// dav1d thread count; 0 picks by resolution.
    pub dav1d_threads: u32,
    /// dav1d frame-delay bound; 0 leaves the decoder's own choice.
    pub frame_delay: u32,
    /// Executor link capacity for edges that do not set their own.
    pub channel_capacity: usize,
    /// Present frames at their due time. Off is the batch-decode floor — the
    /// pipeline runs as fast as it can, which is how #192 was measured.
    pub sync: bool,
    /// ALSA device to play through. `"default"` is whatever ALSA is
    /// configured to mean, which is usually dmix or PipeWire's bridge.
    pub audio_device: String,
    /// Video track to play, by container id. `None` takes the container's
    /// default (#278), and so does an id the file does not have, here and
    /// below: the choice outlives the film it was made in (#937).
    pub video_track: Option<u64>,
    /// Audio track to play, by container id. `None` takes the default.
    pub audio_track: Option<u64>,
    /// Subtitle track to show, by container id. `None` shows none — off is
    /// the right default, and the container's "default subtitle" flag is a
    /// hint about a language preference the player does not have (#279).
    pub subtitle_track: Option<u64>,
    /// How long a live stream is held before it starts playing, as a reserve
    /// against a network that hesitates (#347): the executor's playout
    /// delay. Applied only to a live HLS source; a file or a finished
    /// presentation starts at once whatever this says.
    pub playout_delay: Duration,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            hwdec: HwDec::Auto,
            audio: true,
            looping: false,
            decode_ahead: 4,
            dav1d_threads: 0,
            frame_delay: 0,
            channel_capacity: 4,
            sync: true,
            audio_device: "default".into(),
            video_track: None,
            audio_track: None,
            subtitle_track: None,
            playout_delay: Duration::ZERO,
        }
    }
}

/// Video codec of the selected track, container-agnostic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VideoCodecKind {
    /// H.264 / AVC.
    H264,
    /// H.265 / HEVC — recognised, and not playable here.
    H265,
    /// VP8.
    Vp8,
    /// VP9.
    Vp9,
    /// AV1.
    Av1,
    /// Something with no decoder in this tree.
    Other(String),
}

impl std::fmt::Display for VideoCodecKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VideoCodecKind::H264 => write!(f, "H.264"),
            VideoCodecKind::H265 => write!(f, "H.265"),
            VideoCodecKind::Vp8 => write!(f, "VP8"),
            VideoCodecKind::Vp9 => write!(f, "VP9"),
            VideoCodecKind::Av1 => write!(f, "AV1"),
            VideoCodecKind::Other(s) => write!(f, "{s}"),
        }
    }
}

/// Audio codec of the selected track, container-agnostic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioCodecKind {
    /// AAC-LC.
    Aac,
    /// AAC-LC in ADTS framing — what a transport stream carries. The same
    /// codec, configured by the stream instead of by the container.
    AacAdts,
    /// Opus.
    Opus,
    /// Vorbis.
    Vorbis,
    /// E-AC-3 (Dolby Digital Plus).
    Eac3,
    /// AC-3 (Dolby Digital) — the same decoder as E-AC-3, named apart so
    /// the track list says what the file holds.
    Ac3,
    /// MPEG audio: MP3, or MP2 as broadcast carries it. Configured by the
    /// stream, like ADTS.
    Mp3,
    /// FLAC.
    Flac,
    /// Something with no decoder in this tree.
    Other(String),
}

impl std::fmt::Display for AudioCodecKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AudioCodecKind::Aac | AudioCodecKind::AacAdts => write!(f, "AAC"),
            AudioCodecKind::Opus => write!(f, "Opus"),
            AudioCodecKind::Vorbis => write!(f, "Vorbis"),
            AudioCodecKind::Eac3 => write!(f, "E-AC-3"),
            AudioCodecKind::Ac3 => write!(f, "AC-3"),
            AudioCodecKind::Mp3 => write!(f, "MPEG audio"),
            AudioCodecKind::Flac => write!(f, "FLAC"),
            AudioCodecKind::Other(s) => write!(f, "{s}"),
        }
    }
}

impl From<Mp4Codec> for VideoCodecKind {
    fn from(c: Mp4Codec) -> Self {
        match c {
            Mp4Codec::H264 => VideoCodecKind::H264,
            Mp4Codec::H265 => VideoCodecKind::H265,
            Mp4Codec::Vp9 => VideoCodecKind::Vp9,
            Mp4Codec::Av1 => VideoCodecKind::Av1,
            other => VideoCodecKind::Other(other.to_string()),
        }
    }
}

impl From<&MkvCodec> for VideoCodecKind {
    fn from(c: &MkvCodec) -> Self {
        match c {
            MkvCodec::H264 => VideoCodecKind::H264,
            MkvCodec::H265 => VideoCodecKind::H265,
            MkvCodec::Vp8 => VideoCodecKind::Vp8,
            MkvCodec::Vp9 => VideoCodecKind::Vp9,
            MkvCodec::Av1 => VideoCodecKind::Av1,
            other => VideoCodecKind::Other(other.to_string()),
        }
    }
}

impl From<&MkvCodec> for AudioCodecKind {
    fn from(c: &MkvCodec) -> Self {
        match c {
            MkvCodec::Aac => AudioCodecKind::Aac,
            MkvCodec::Opus => AudioCodecKind::Opus,
            MkvCodec::Vorbis => AudioCodecKind::Vorbis,
            MkvCodec::Eac3 => AudioCodecKind::Eac3,
            MkvCodec::Ac3 => AudioCodecKind::Ac3,
            MkvCodec::Mp3 => AudioCodecKind::Mp3,
            MkvCodec::Flac => AudioCodecKind::Flac,
            other => AudioCodecKind::Other(other.to_string()),
        }
    }
}

/// The selected video track.
#[derive(Debug, Clone)]
pub struct VideoStream {
    /// Codec of the track.
    pub codec: VideoCodecKind,
    /// Coded width, or 0 when the container did not say.
    pub width: u32,
    /// Coded height, or 0 when the container did not say.
    pub height: u32,
    /// Frames per second, when the container said.
    ///
    /// `None` is *unknown*, and has to stay distinguishable from a real rate:
    /// nothing on the buffer path carries a framerate at all — the demuxers
    /// emit encoded buffers, whose `MediaFormat::Video` has no slot for one,
    /// and `Framerate::default()` is 30 fps, so a decoded frame cannot be
    /// asked either. This is read from the container header and is the only
    /// honest source the player has. Frame stepping refuses rather than
    /// guessing 30 (#281).
    pub frame_rate: Option<f64>,
    /// Bits per sample, when the container said (#324). Past 8 the picture
    /// is brought to 8 bits before the display, which takes 8-bit planes.
    pub bit_depth: Option<u8>,
}

impl VideoStream {
    /// How long one frame lasts, when the framerate is known and sane.
    pub fn frame_duration(&self) -> Option<Duration> {
        let fps = self.frame_rate?;
        // A container that states 0 fps, or something absurd, has said
        // nothing useful. 1000 fps is well past any real file and keeps the
        // arithmetic away from zero-length steps.
        (fps.is_finite() && fps > 0.0 && fps <= 1000.0).then(|| Duration::from_secs_f64(1.0 / fps))
    }
}

/// The selected audio track.
///
/// `extradata` is the codec's out-of-band configuration: the
/// AudioSpecificConfig for AAC (esds-synthesized for MP4, raw CodecPrivate
/// for MKV), Vorbis's header triple, and so on.
#[derive(Debug, Clone)]
pub struct AudioStream {
    /// Codec of the track.
    pub codec: AudioCodecKind,
    /// Declared sample rate.
    pub sample_rate: u32,
    /// Declared channel count.
    pub channels: u32,
    /// Out-of-band decoder configuration.
    pub extradata: Option<Vec<u8>>,
}

/// What a file or a stream holds, and what the player will do with it.
#[derive(Debug, Clone)]
pub struct SourceDescription {
    /// What this describes — as the user named it.
    pub location: Location,
    /// The selected video track.
    pub video: Option<VideoStream>,
    /// The selected audio track.
    pub audio: Option<AudioStream>,
    /// Duration, or `ClockTime::NONE` when the container did not say.
    pub duration: ClockTime,
    /// Every track the container holds, for the picker (#278).
    pub tracks: Vec<TrackChoice>,
    /// The file's chapters, in time order (#327). Empty for most files.
    pub chapters: Vec<parallax::elements::demux::Chapter>,
    /// What the service it came from says about it (#502). Empty for a
    /// file, and for a playlist opened by its own address.
    pub about: About,
    /// What opening it had to say to the viewer, once: that a sign-in was
    /// refused and it plays as a guest (#507). Shown when it opens.
    pub notices: Vec<String>,
}

/// What a service says about a stream — its title, whose it is — that the
/// stream itself does not carry.
///
/// Text from the service, to be shown as it is: never parsed, never put
/// in a log beside a whole address.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct About {
    /// The video's or the broadcast's title.
    pub title: Option<String>,
    /// Whose it is: the channel.
    pub by: Option<String>,
    /// What is being streamed: Twitch's category ("game").
    pub category: Option<String>,
    /// How many were watching when it was opened: a live Twitch channel.
    pub viewers: Option<u64>,
    /// When the broadcast began: a live Twitch channel.
    pub started: Option<std::time::SystemTime>,
    /// Chapters the service knows and the stream does not carry: a
    /// YouTube video's (#503).
    pub chapters: Vec<parallax::elements::demux::Chapter>,
    /// The subtitles the service has for it: a YouTube video's (#930).
    /// None is on screen until it is chosen.
    pub captions: Vec<crate::youtube::Caption>,
    /// The language it was made in, when the service says: which of its
    /// audio renditions is the original's.
    pub language: Option<String>,
    /// How the service sees the viewer for it (#508): "signed in ·
    /// advertisements · up to 2160p", for the statistics panel.
    pub viewing: Option<String>,
    /// The qualities the service offers when the stream itself lists none:
    /// a Twitch clip's files (#504). Choosing one asks the service again.
    pub qualities: Vec<Quality>,
}

/// A quality the options menu offers: a stream's variant, or a file a
/// service offers in several (a Twitch clip). Never an address — a clip's
/// carry a token — only what it is called and how tall it is.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Quality {
    /// What it is called, and what choosing it asks for: `720p60`.
    pub name: String,
    /// The picture's height, when known.
    pub height: Option<u32>,
    /// Whether it is the one playing.
    pub playing: bool,
}

impl About {
    /// Whether the service said anything at all.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// What to call it where a person reads it — the window, the queue,
    /// Recently Played: "Title — Channel" when the service named both (a
    /// broadcast's title is often no name on its own), else whichever it
    /// named.
    pub fn name(&self) -> Option<String> {
        match (&self.title, &self.by) {
            (Some(title), Some(by)) if title != by => Some(format!("{title} — {by}")),
            (Some(title), _) => Some(title.clone()),
            (None, by) => by.clone(),
        }
    }

    /// What is on, for the statistics panel: the category, how long the
    /// broadcast has been going at `now`, how many were watching. `None`
    /// when the service said none of it.
    pub fn broadcast(&self, now: std::time::SystemTime) -> Option<String> {
        self.on_air(now, "watching when opened")
    }

    /// What is on now, for a list of live channels (#509): as
    /// [`broadcast`](Self::broadcast), with the viewers counted just now.
    pub fn live_now(&self, now: std::time::SystemTime) -> Option<String> {
        self.on_air(now, "watching")
    }

    fn on_air(&self, now: std::time::SystemTime, watching: &str) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(category) = &self.category {
            parts.push(category.clone());
        }
        if let Some(started) = self.started
            && let Ok(since) = now.duration_since(started)
        {
            let minutes = since.as_secs() / 60;
            parts.push(match minutes / 60 {
                0 => format!("live for {minutes} min"),
                hours => format!("live for {hours} h {:02} min", minutes % 60),
            });
        }
        if let Some(viewers) = self.viewers {
            parts.push(format!("{} {watching}", thousands(viewers)));
        }
        (!parts.is_empty()).then(|| parts.join(" · "))
    }
}

/// `73484` as `73,484`.
fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

/// One track a picker can offer.
#[derive(Debug, Clone)]
pub struct TrackChoice {
    /// Container track id, which is what selection is by.
    pub id: u64,
    /// Video, audio or subtitle.
    pub kind: TrackKind,
    /// What to show for it.
    pub label: String,
    /// Whether it is the one playing.
    pub selected: bool,
}

/// What a track carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackKind {
    /// Pictures.
    Video,
    /// Sound.
    Audio,
    /// Timed text.
    Subtitle,
}

impl SourceDescription {
    /// A one-line summary for the interface.
    pub fn summary(&self) -> String {
        let name = self.location.label();
        let video = self
            .video
            .as_ref()
            // A transport stream does not state its picture size anywhere
            // the probe reads; say the codec and leave the rest out.
            .map(|v| match (v.width, v.height) {
                (0, _) | (_, 0) => v.codec.to_string(),
                (width, height) => format!("{} {width}x{height}", v.codec),
            })
            .unwrap_or_else(|| "no video".into());
        let audio = self
            .audio
            .as_ref()
            .map(|a| format!("{} {} Hz", a.codec, a.sample_rate))
            .unwrap_or_else(|| "no audio".into());
        format!("{name} · {video} · {audio}")
    }
}

/// The opened demuxer, by container.
// Both boxed: each carries its own index and parser state, so bare variants
// would make every `Probed` the size of the larger one.
pub(crate) enum ProbedSource {
    Mp4(Box<ThumbMp4>),
    Mkv(Box<ThumbMkv>),
    /// A transport stream: a `.ts` file, or HLS (#350).
    Ts(Box<TsSource>),
}

/// The MP4 demuxer shape `probe` builds, named so another module can hold one.
pub(crate) type ThumbMp4 = Mp4Demux<BufReader<Media>>;
/// The Matroska demuxer shape `probe` builds.
pub(crate) type ThumbMkv = MkvDemux<BufReader<Media>>;

/// Where a container's bytes are read from: a file here, or one on a web
/// server (#327). One type, so the demuxers and everything that holds one
/// are the same for both.
pub(crate) enum Media {
    File(File),
    Http(parallax::elements::HttpReader),
}

impl Read for Media {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::File(file) => file.read(buf),
            Self::Http(remote) => remote.read(buf),
        }
    }
}

impl Seek for Media {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        match self {
            Self::File(file) => file.seek(to),
            Self::Http(remote) => remote.seek(to),
        }
    }
}

/// An opened, described file, ready to be built into a pipeline.
///
/// `Debug` is shallow on purpose: an Iced `Message` must be `Debug`, and the
/// demuxers inside carry whole sample indices.
pub struct Probed {
    source: ProbedSource,
    /// What the probe found.
    pub description: SourceDescription,
}

impl Probed {
    /// An opened transport stream — a `.ts` file, or HLS (#350) — and what
    /// was found in it.
    pub(crate) fn stream(source: crate::stream::TsSource, description: SourceDescription) -> Self {
        Self {
            source: ProbedSource::Ts(Box::new(source)),
            description,
        }
    }

    /// Split into the open demuxer and what the probe found.
    ///
    /// The thumbnailer (#282) probes a second time for a second, independent
    /// file handle, and then wants the demuxer rather than a whole pipeline.
    pub(crate) fn into_parts(self) -> (ProbedSource, SourceDescription) {
        (self.source, self.description)
    }
}

impl std::fmt::Debug for Probed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Probed")
            .field("description", &self.description)
            .finish()
    }
}

/// A software decoder for `codec`, off any pipeline (#282).
///
/// The thumbnailer's decoder. Software only and deliberately: probing VA-API
/// per preview is the wrong trade, and `hw_decoder`'s fallback logging would
/// fire a second time for a decision the playback path has already made.
///
/// `Transform` is what a video decoder implements directly (#160), so the box
/// is enough off a pipeline, where the caller drives `transform`/`flush`/
/// `set_output_budget` by hand. `build` keeps its own construction; only the
/// dav1d arm, which is the one with real configuration, is shared.
pub(crate) fn software_decoder(
    codec: &VideoCodecKind,
    height: u32,
) -> anyhow::Result<Box<dyn parallax::element::Transform + Send>> {
    Ok(match codec {
        VideoCodecKind::H264 => Box::new(H264Decoder::new()?),
        VideoCodecKind::Vp8 => Box::new(VpxDecoder::vp8()?),
        VideoCodecKind::Vp9 => Box::new(VpxDecoder::vp9()?),
        // One frame at a time, so the lookahead that pays off at paced rates
        // is pure latency here.
        VideoCodecKind::Av1 => Box::new(
            Dav1dDecoder::new()?
                .with_threads(dav1d_threads(height, 0))?
                .with_max_frame_delay(1)?,
        ),
        VideoCodecKind::H265 => bail!("H.265 has no software decoder in this tree (#200)"),
        VideoCodecKind::Other(name) => bail!("no decoder for {name}"),
    })
}

/// How many dav1d workers a stream of this height wants.
///
/// At paced rates dav1d worker CPU scales with pool size (idle-worker
/// task-queue churn), so the pool is sized to the stream rather than to the
/// machine (#192). `requested = 0` means "decide from the height".
fn dav1d_threads(height: u32, requested: u32) -> u32 {
    match requested {
        0 if height > 0 && height <= 1440 => 2,
        explicit_or_auto => explicit_or_auto,
    }
}

/// Open a file and describe it. Blocking — an MP4 index parse is not quick.
pub fn probe(path: &Path) -> anyhow::Result<Probed> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let size = file.metadata()?.len();
    let name = path.display().to_string();
    match probe_media(Media::File(file), size, &name, path.into())? {
        Some(probed) => Ok(probed),
        // A transport stream is read by the stream half, from the path.
        None => {
            let (source, mut description) = stream::probe_file(path)?;
            description.location = path.into();
            playable(&description)?;
            Ok(Probed::stream(source, description))
        }
    }
}

/// Open a container read from `media`: an MP4 or a Matroska file. `None`
/// for a transport stream, which is not read this way; an error for
/// anything else, naming what it is.
fn probe_media(
    mut media: Media,
    size: u64,
    name: &str,
    location: Location,
) -> anyhow::Result<Option<Probed>> {
    // Name what the file actually is before the demuxer's parse error can:
    // "AVI detected" beats "not a readable MP4".
    let mut head = [0u8; 8192];
    let mut n = 0;
    // A remote reader hands over what has arrived; ask until the head is
    // whole or the file has ended.
    while n < head.len() {
        match media.read(&mut head[n..])? {
            0 => break,
            more => n += more,
        }
    }
    let media_type = match TypeFindRegistry::with_builtins().detect(&head[..n]) {
        Some(found) => found.media_type,
        None => bail!("{name}: not a media file this player recognizes"),
    };
    media.seek(SeekFrom::Start(0))?;

    let (source, description) = match media_type {
        MediaType::Mp4 => {
            let demux = Mp4Demux::new(BufReader::with_capacity(1 << 20, media), size)
                .with_context(|| format!("{name} is not a readable MP4"))?;
            let description = describe_mp4(location, &demux);
            (ProbedSource::Mp4(Box::new(demux)), description)
        }
        MediaType::Matroska | MediaType::WebM => {
            // 1 MiB: the matroska parser issues many small reads through a
            // mutex'd SharedReader, inline on a tokio worker.
            let demux = MkvDemux::new(BufReader::with_capacity(1 << 20, media))
                .with_context(|| format!("{name} is not a readable Matroska/WebM"))?;
            let description = describe_mkv(location, &demux);
            (ProbedSource::Mkv(Box::new(demux)), description)
        }
        MediaType::MpegTs => return Ok(None),
        other => bail!(
            "{name}: {other:?} detected — only MP4, MKV/WebM and MPEG-TS are supported for now"
        ),
    };
    playable(&description)?;

    Ok(Some(Probed {
        source,
        description,
    }))
}

/// What asking an address "are you a file?" came to.
enum RemoteFile {
    /// It is one, and this is what probing it gave.
    Is(Box<anyhow::Result<Probed>>),
    /// It is something else: its first bytes are no MP4 or Matroska file's.
    IsNot,
    /// It could not be asked — refused, unreachable, of no stated length,
    /// cut off inside its head. The stream half is asked next, and if that
    /// fails too this leads the answer: it may well have been a file.
    Unread(String),
}

/// An address that is a file — an MP4 or a Matroska file on a web server
/// (#327) — opened as the file it is, and described as `location`: the
/// address itself, or the page that named it (a Twitch clip, #504).
/// **Blocks.**
fn probe_remote_file(url: &str, location: Location) -> RemoteFile {
    let label = location.label();
    let mut remote = match parallax::elements::HttpReader::open(url) {
        Ok(remote) => remote,
        Err(e) => return RemoteFile::Unread(e.to_string()),
    };
    let size = remote.len();
    // Decided as a file on disk is — by what its first bytes are, with the
    // same detector — so an MP4 that opens with `moov` or `free` is one
    // here too.
    let mut head = [0u8; 8192];
    let mut n = 0;
    while n < head.len() {
        match remote.read(&mut head[n..]) {
            Ok(0) => break,
            Ok(more) => n += more,
            Err(e) => return RemoteFile::Unread(e.to_string()),
        }
    }
    if let Err(e) = remote.seek(SeekFrom::Start(0)) {
        return RemoteFile::Unread(e.to_string());
    }
    let is_a_file = TypeFindRegistry::with_builtins()
        .detect(&head[..n])
        .is_some_and(|found| {
            matches!(
                found.media_type,
                MediaType::Mp4 | MediaType::Matroska | MediaType::WebM
            )
        });
    if !is_a_file {
        return RemoteFile::IsNot;
    }
    RemoteFile::Is(Box::new(
        probe_media(Media::Http(remote), size, &label, location)
            .and_then(|probed| probed.context("a file that is no transport stream")),
    ))
}

/// Open an address and describe what it serves (#350).
pub async fn probe_url(url: &str, options: &StreamOptions) -> anyhow::Result<Probed> {
    // A Twitch clip is a file at an address Twitch signs: asked for that
    // first, then opened as any film on a server is, under the clip's own
    // address — the signed one carries a token.
    if let Some((file, about)) = stream::resolve_clip(url, options).await? {
        let location = Location::Url(url.to_string());
        let label = location.label();
        let found = tokio::task::spawn_blocking(move || probe_remote_file(&file, location))
            .await
            .context("the probe task panicked")?;
        let mut probed = match found {
            RemoteFile::Is(probed) => (*probed)?,
            RemoteFile::IsNot => bail!("{label}: Twitch's file for this clip is no MP4"),
            RemoteFile::Unread(why) => bail!("{label}: {why}"),
        };
        probed.description.about = about;
        return Ok(probed);
    }
    // A film on a web server is a file, and plays through the demuxers a
    // file does (#327). Asked first of an address that does not name a
    // playlist or a service — those are never files, and are not fetched
    // twice to find that out.
    if stream::may_be_a_file(url) {
        let address = url.to_string();
        let location = Location::Url(url.to_string());
        let found = tokio::task::spawn_blocking(move || probe_remote_file(&address, location))
            .await
            .context("the probe task panicked")?;
        match found {
            RemoteFile::Is(probed) => return *probed,
            RemoteFile::IsNot => {}
            // Not readable as a file — refused, unreachable, of no stated
            // length — and then not a stream either. The reader's reason is
            // the answer: nobody saw the bytes, so "neither an MP4 nor a
            // Matroska file" would tell a film served without a length that
            // it is no film (#327). What the playlist reader made of the
            // address follows it.
            RemoteFile::Unread(why) => {
                return match stream::probe_url(url, options).await {
                    Ok((source, description)) => {
                        playable(&description)?;
                        Ok(Probed::stream(source, description))
                    }
                    Err(e) => Err(match e.downcast::<stream::NoPlaylist>() {
                        Ok(none) => anyhow!("{why} (and as an HLS playlist: {})", none.cause),
                        Err(e) => e.context(format!("read as a file, it gave: {why}")),
                    }),
                };
            }
        }
    }
    let (source, description) = stream::probe_url(url, options).await?;
    playable(&description)?;
    Ok(Probed::stream(source, description))
}

/// Open whatever `location` is. The file half blocks, so it runs on the
/// blocking pool; the network half is async all the way down.
pub async fn probe_location(location: Location, options: StreamOptions) -> anyhow::Result<Probed> {
    match location {
        Location::File(path) => tokio::task::spawn_blocking(move || probe(&path))
            .await
            .context("the probe task panicked")?,
        Location::Url(url) => probe_url(&url, &options).await,
    }
}

/// Refuse now what would otherwise fail three seconds into playback.
fn playable(description: &SourceDescription) -> anyhow::Result<()> {
    let Some(video) = &description.video else {
        bail!("no video track — nothing to play");
    };
    match &video.codec {
        VideoCodecKind::Other(codec) => bail!("video track is {codec} — no decoder for it yet"),
        // HEVC has neither a software decoder in this tree nor, for now, a
        // hardware one: `cros-codecs`' `h265` feature does not compile against
        // its published release (#200). The container side still reads the
        // track, which is why this is a clean message rather than a failure
        // three seconds into playback.
        VideoCodecKind::H265 => bail!(
            "H.265 is not supported: parallax has no software HEVC decoder, and \
             hardware HEVC is disabled pending an upstream cros-codecs fix (#200)"
        ),
        _ => {}
    }
    Ok(())
}

/// What an MP4 video track is, for the graph: the same answer for a track
/// read out of a file's header and one read out of an initialization
/// segment (#348).
pub(crate) fn mp4_video_stream(track: &Mp4Track) -> VideoStream {
    let info = track.video_info.as_ref();
    VideoStream {
        codec: track.codec.into(),
        width: info.map(|i| i.width).unwrap_or(0),
        height: info.map(|i| i.height).unwrap_or(0),
        frame_rate: info.and_then(|i| i.frame_rate),
        bit_depth: info.and_then(|i| i.bit_depth),
    }
}

/// The audio half of [`mp4_video_stream`].
pub(crate) fn mp4_audio_stream(track: &Mp4Track) -> Option<AudioStream> {
    let info = track.audio_info.as_ref()?;
    Some(AudioStream {
        codec: match track.codec {
            Mp4Codec::Aac => AudioCodecKind::Aac,
            Mp4Codec::Opus => AudioCodecKind::Opus,
            Mp4Codec::Ac3 => AudioCodecKind::Ac3,
            Mp4Codec::Eac3 => AudioCodecKind::Eac3,
            other => AudioCodecKind::Other(other.to_string()),
        },
        sample_rate: info.sample_rate,
        channels: info.channels as u32,
        extradata: info.audio_specific_config.clone(),
    })
}

fn describe_mp4(location: Location, demux: &ThumbMp4) -> SourceDescription {
    let video = demux
        .video_track_id()
        .and_then(|id| demux.track(id))
        .map(mp4_video_stream);
    let audio = demux
        .audio_track_id()
        .and_then(|id| demux.track(id))
        .and_then(mp4_audio_stream);
    SourceDescription {
        location,
        video,
        audio,
        duration: ClockTime::from_nanos(demux.duration_ns()),
        chapters: demux.chapters().to_vec(),
        about: About::default(),
        notices: Vec::new(),
        tracks: demux
            .tracks()
            .iter()
            .filter_map(|track| {
                let kind = match track.track_type {
                    Mp4TrackType::Video => TrackKind::Video,
                    Mp4TrackType::Audio => TrackKind::Audio,
                    // Only what can be shown is offered: `tx3g` text.
                    Mp4TrackType::Subtitle
                        if demux.subtitle_track_ids().any(|id| id == track.id) =>
                    {
                        TrackKind::Subtitle
                    }
                    Mp4TrackType::Subtitle | Mp4TrackType::Unknown => return None,
                };
                Some(TrackChoice {
                    id: track.id as u64,
                    kind,
                    label: choice_label(&track.label, &track.codec.to_string()),
                    selected: match kind {
                        TrackKind::Video => demux.video_track_id() == Some(track.id),
                        TrackKind::Audio => demux.audio_track_id() == Some(track.id),
                        TrackKind::Subtitle => false,
                    },
                })
            })
            .collect(),
    }
}

/// What to show for a track: what the container said, else the codec.
fn choice_label(label: &parallax::elements::TrackLabel, codec: &str) -> String {
    match label.describe() {
        Some(described) => format!("{described} · {codec}"),
        None => codec.to_string(),
    }
}

/// What a Matroska video track is, for the graph.
fn mkv_video_stream(track: &MkvTrack) -> VideoStream {
    let info = track.video_info.as_ref();
    VideoStream {
        codec: (&track.codec).into(),
        width: info.map(|i| i.width).unwrap_or(0),
        height: info.map(|i| i.height).unwrap_or(0),
        frame_rate: info.and_then(|i| i.frame_rate),
        bit_depth: info.and_then(|i| i.bit_depth),
    }
}

/// The audio half of [`mkv_video_stream`].
fn mkv_audio_stream(track: &MkvTrack) -> Option<AudioStream> {
    let info = track.audio_info.as_ref()?;
    Some(AudioStream {
        codec: (&track.codec).into(),
        sample_rate: info.sample_rate,
        channels: info.channels as u32,
        extradata: info.codec_private.clone(),
    })
}

fn describe_mkv(location: Location, demux: &ThumbMkv) -> SourceDescription {
    SourceDescription {
        location,
        video: demux.video_track().map(mkv_video_stream),
        audio: demux.audio_track().and_then(mkv_audio_stream),
        // MKV without a Segment Duration legitimately does not know: that is
        // NONE, not zero, and clamping a seek against zero sends every one to
        // the start.
        duration: demux
            .duration_ns()
            .map(ClockTime::from_nanos)
            .unwrap_or(ClockTime::NONE),
        chapters: demux.chapters().to_vec(),
        about: About::default(),
        notices: Vec::new(),
        tracks: demux
            .tracks()
            .iter()
            .filter_map(|track| {
                let kind = match track.track_type {
                    MkvTrackType::Video => TrackKind::Video,
                    MkvTrackType::Audio => TrackKind::Audio,
                    // Only what can be shown is offered: text, not the
                    // bitmaps of a disc.
                    MkvTrackType::Subtitle if ThumbMkv::text_codec(&track.codec_id).is_some() => {
                        TrackKind::Subtitle
                    }
                    MkvTrackType::Subtitle | MkvTrackType::Unknown => return None,
                };
                Some(TrackChoice {
                    id: track.id,
                    kind,
                    label: choice_label(&track.label, &track.codec.to_string()),
                    selected: match kind {
                        TrackKind::Video => demux.video_track().map(|t| t.id) == Some(track.id),
                        TrackKind::Audio => demux.audio_track().map(|t| t.id) == Some(track.id),
                        TrackKind::Subtitle => false,
                    },
                })
            })
            .collect(),
    }
}

/// The tracks asked for that a file has, by container id. `None` is its
/// default, or for a subtitle none.
struct Chosen {
    video: Option<u64>,
    audio: Option<u64>,
    subtitle: Option<u64>,
}

impl Chosen {
    /// What `opts` asks for, less what `description` does not have (#937).
    ///
    /// A choice belongs to the player and outlives the film it was made in,
    /// so that a series keeps its language; a film without that track plays
    /// its default. The demuxers refuse an id they do not have, and one bad
    /// id used to stop every film after it from opening.
    fn among(description: &SourceDescription, opts: &Options) -> Self {
        let keep = |kind: TrackKind, chosen: Option<u64>| {
            let id = chosen?;
            let has = description
                .tracks
                .iter()
                .any(|t| t.kind == kind && t.id == id);
            if !has {
                tracing::warn!(
                    "{}: no {kind:?} track {id}; the choice is ignored",
                    description.location.label()
                );
            }
            has.then_some(id)
        };
        Self {
            video: keep(TrackKind::Video, opts.video_track),
            audio: keep(TrackKind::Audio, opts.audio_track),
            subtitle: keep(TrackKind::Subtitle, opts.subtitle_track),
        }
    }

    /// Make `description` that of the tracks that will be routed (#937): the
    /// probe described the defaults, and the decoders are built from this.
    fn describe(&self, source: &ProbedSource, description: &mut SourceDescription) {
        match source {
            ProbedSource::Mp4(demux) => {
                let track = |id: Option<u64>| id.and_then(|id| demux.track(id as u32));
                if let Some(track) = track(self.video) {
                    description.video = Some(mp4_video_stream(track));
                }
                if let Some(track) = track(self.audio) {
                    description.audio = mp4_audio_stream(track);
                }
            }
            ProbedSource::Mkv(demux) => {
                let track =
                    |id: Option<u64>| id.and_then(|id| demux.tracks().iter().find(|t| t.id == id));
                if let Some(track) = track(self.video) {
                    description.video = Some(mkv_video_stream(track));
                }
                if let Some(track) = track(self.audio) {
                    description.audio = mkv_audio_stream(track);
                }
            }
            // Its streams are renditions, chosen before it is opened.
            ProbedSource::Ts(_) => {}
        }
    }
}

/// The audio decoder chosen for the stream — one variant per codec, so each
/// concrete `AudioDecoderElement<D>` can be added to the pipeline.
enum AudioDec {
    Aac(AudioDecoderElement<AacDecoder>),
    Opus(AudioDecoderElement<OpusDecoder>),
    Vorbis(AudioDecoderElement<VorbisDecoder>),
    Eac3(AudioDecoderElement<Eac3Decoder>),
    Mp3(AudioDecoderElement<Mp3Decoder>),
    Flac(AudioDecoderElement<FlacDecoder>),
}

/// The hardware decoder for `codec` at `bit_depth`, if this machine offers
/// one.
///
/// Every failure is a reason to use software, not a reason to stop: no DRM
/// node, no driver, or — commonly — a driver built without the codec the
/// backend needs to initialise, or without the profile a deep stream needs
/// (VP9 Profile 2 on a GPU that decodes Profile 0 alone).
fn hw_decoder(
    mode: HwDec,
    codec: parallax::gpu::Codec,
    label: &str,
    bit_depth: u8,
    chosen: &mut String,
) -> Option<parallax::elements::VaapiDecoder> {
    if mode == HwDec::Off {
        *chosen = format!("{label} · software (--hwdec off)");
        return None;
    }
    match parallax::elements::VaapiDecoder::open(codec) {
        Ok(dec) if !dec.decodes_bit_depth(bit_depth) => {
            tracing::warn!("{label}: software decode (VA-API does not decode {bit_depth}-bit)");
            *chosen = format!("{label} · software (VA-API does not decode {bit_depth}-bit)");
            None
        }
        Ok(dec) => {
            tracing::info!("{label}: decoding on the GPU video engine");
            *chosen = format!("{label} · VA-API");
            Some(dec)
        }
        Err(e) => {
            tracing::warn!("{label}: software decode ({e})");
            // The reason travels with the answer: "software" on a machine
            // with a GPU is a question, and this is the answer to it.
            *chosen = format!("{label} · software ({e})");
            None
        }
    }
}

/// Build the audio branch's fallible pieces, explaining a fallback to
/// video-only instead of failing playback.
///
/// The decoder's output format decides the ALSA configuration, so no
/// conversion sits in between. The sink also provides the pipeline clock at
/// priority 150 — once this branch exists, video paces off audio hardware.
/// The audio decoder and sink for `audio`, if it is to be heard.
///
/// `Ok(None)` is "no sound was asked for, or the file has none"; `Err` is
/// "there is a track and it cannot be played", with the reason — which the
/// player shows, because a film that plays silently with the cause in a log
/// nobody reads looks like a broken player (#317).
fn audio_branch(
    opts: &Options,
    audio: Option<&AudioStream>,
) -> Result<Option<(AudioDec, AlsaSink)>, String> {
    if !opts.audio {
        return Ok(None);
    }
    let Some(stream) = audio else {
        return Ok(None);
    };

    let (decoder, alsa_sample_format) = match &stream.codec {
        AudioCodecKind::Aac => {
            let asc = stream
                .extradata
                .as_ref()
                .ok_or("the AAC track has no decoder configuration")?;
            match AacDecoder::from_asc(asc) {
                Ok(d) => (
                    AudioDec::Aac(AudioDecoderElement::new(d)),
                    SampleFormat::F32Le,
                ),
                Err(e) => {
                    return Err(format!(
                        "the {} decoder could not start ({e})",
                        stream.codec
                    ));
                }
            }
        }
        // A transport stream's AAC configures itself from the stream; the
        // rate and channel count here are what its first frame said, and
        // `AudioConform` is what holds the device to them if a later one
        // says otherwise.
        AudioCodecKind::AacAdts => (
            AudioDec::Aac(AudioDecoderElement::new(AacDecoder::adts())),
            SampleFormat::F32Le,
        ),
        AudioCodecKind::Opus => {
            // Opus always decodes at 48 kHz; the track's declared rate is the
            // original input rate, not the decode rate.
            match OpusDecoder::new(48_000, stream.channels) {
                Ok(d) => (
                    AudioDec::Opus(AudioDecoderElement::new(d)),
                    SampleFormat::S16Le,
                ),
                Err(e) => {
                    return Err(format!(
                        "the {} decoder could not start ({e})",
                        stream.codec
                    ));
                }
            }
        }
        AudioCodecKind::Vorbis => {
            let private = stream
                .extradata
                .as_ref()
                .ok_or("the Vorbis track has no codec headers")?;
            match VorbisDecoder::from_codec_private(private) {
                Ok(d) => (
                    AudioDec::Vorbis(AudioDecoderElement::new(d)),
                    SampleFormat::F32Le,
                ),
                Err(e) => {
                    return Err(format!(
                        "the {} decoder could not start ({e})",
                        stream.codec
                    ));
                }
            }
        }
        AudioCodecKind::Eac3 | AudioCodecKind::Ac3 => {
            // One decoder takes both bitstreams (#311). It folds 5.1 down to stereo internally (spec LoRo
            // matrix), so ALSA always gets 2 channels here.
            match Eac3Decoder::stereo(stream.sample_rate) {
                Ok(d) => (
                    AudioDec::Eac3(AudioDecoderElement::new(d)),
                    SampleFormat::S16Le,
                ),
                Err(e) => {
                    return Err(format!(
                        "the {} decoder could not start ({e})",
                        stream.codec
                    ));
                }
            }
        }
        // Every frame says what it is; the rate and channels here are the
        // container's word for them, held to by `AudioConform`.
        AudioCodecKind::Mp3 => (
            AudioDec::Mp3(AudioDecoderElement::new(Mp3Decoder::new())),
            SampleFormat::F32Le,
        ),
        AudioCodecKind::Flac => {
            let private = stream
                .extradata
                .as_ref()
                .ok_or("the FLAC track has no stream information")?;
            match FlacDecoder::from_codec_private(private) {
                Ok(d) => (
                    AudioDec::Flac(AudioDecoderElement::new(d)),
                    SampleFormat::F32Le,
                ),
                Err(e) => {
                    return Err(format!(
                        "the {} decoder could not start ({e})",
                        stream.codec
                    ));
                }
            }
        }
        other => return Err(format!("{other} audio is not supported")),
    };

    let (sample_rate, channels) = match decoder {
        AudioDec::Aac(_) | AudioDec::Vorbis(_) | AudioDec::Mp3(_) | AudioDec::Flac(_) => {
            (stream.sample_rate, stream.channels)
        }
        AudioDec::Opus(_) => (48_000, stream.channels),
        AudioDec::Eac3(_) => (stream.sample_rate, 2),
    };
    // The AudioDownmix behind the decoder folds anything above stereo, so
    // ALSA never opens with more than 2 channels.
    let format = AlsaFormat {
        sample_rate,
        channels: channels.min(2),
        format: alsa_sample_format,
        ..AlsaFormat::default()
    };
    match AlsaSink::new(&opts.audio_device, format) {
        Ok(sink) => Ok(Some((decoder, sink))),
        Err(e) => Err(format!(
            "the audio device '{}' is unavailable ({e})",
            opts.audio_device
        )),
    }
}

/// Counts every buffer the pipeline sheds, for the diagnostics panel.
struct DropCounter(Arc<AtomicU64>);

impl parallax::pipeline::tracer::Tracer for DropCounter {
    // Drops only: without this, registering the tracer puts a mutex and a
    // clock read on every buffer at every hop for two hooks it ignores.
    fn interests(&self) -> parallax::pipeline::tracer::TracerInterests {
        parallax::pipeline::tracer::TracerInterests::DROP
    }

    fn on_drop(&self, _element: &str, _ts: std::time::Instant) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }

    fn name(&self) -> &str {
        "player-drops"
    }
}

/// One running pipeline and everything the interface needs to drive it.
pub struct Engine {
    handle: PipelineHandle,
    bus: Option<Bus>,
    /// The frames, for the widget.
    pub mailbox: Arc<FrameMailbox>,
    volume: Option<GainControl>,
    /// What is playing.
    pub source: SourceDescription,
    dropped: Arc<AtomicU64>,
    /// The subtitle cues on screen, for the host to draw (#279).
    ///
    /// Always present, even with no subtitle track, so the host has one code
    /// path. Sidecar files do not come through here since #316: the player
    /// looks them up by media position itself.
    pub cues: Arc<parallax::subtitle::CueTrack>,
    /// Why the file plays without sound, when it has a track that cannot be
    /// heard — for the player to say (#317).
    pub audio_problem: Option<String>,
    /// Which decoder actually won — hardware or software, and which one.
    ///
    /// The choice is made once and then consumed by `add_transform`, so it has
    /// to be recorded on the way past. It used to be logged and forgotten,
    /// which meant the only way to find out whether VA-API was live was to
    /// read the logs at startup.
    pub decoder: String,
    /// The graph as GraphViz, captured before `start` moved the elements.
    dot: String,
    /// The demuxer's gapless-loop switch, cloned before `start`. A
    /// transport stream has none: it is not a thing with an end to loop at.
    looping: Option<parallax::control::LoopControl>,
    /// The network source's counters and quality menu, when the source is
    /// HLS (#350) — which is also how the interface knows a stream is live.
    pub hls: Option<HlsSrcHandle>,
}

impl Engine {
    /// Build a pipeline for a probed file and start it.
    ///
    /// Synchronous on purpose. `Executor::start` is sync and fast, and calling
    /// it from Iced's `update` — which runs inside `runtime.enter()` when the
    /// `tokio` feature is on, so `tokio::spawn` finds a runtime — means the
    /// `Engine` and its `PipelineHandle` never have to be `Send`.
    pub fn build(probed: Probed, opts: &Options) -> anyhow::Result<Self> {
        let Probed {
            source,
            mut description,
        } = probed;
        let chosen = Chosen::among(&description, opts);
        chosen.describe(&source, &mut description);
        let (audio, audio_problem) = match audio_branch(opts, description.audio.as_ref()) {
            Ok(audio) => (audio, None),
            Err(why) => {
                tracing::warn!("{why} — video only");
                (None, Some(why))
            }
        };

        let mut pipeline = Pipeline::new();
        // Set when a container track is routed to the subtitle pad.
        let mut subtitle_routed = false;
        let dropped = Arc::new(AtomicU64::new(0));
        pipeline
            .tracer_registry()
            .add(Box::new(DropCounter(Arc::clone(&dropped))));

        // Assigned by whichever demuxer arm runs.
        let looping;
        let mut hls = None;
        // Without an audio branch the video-only source keeps the audio pad
        // from existing at all, so nothing warns about an unlinked pad.
        let src = match source {
            ProbedSource::Mp4(demux) => {
                let selected = Mp4DemuxSource::new(*demux).with_tracks(
                    chosen.video.map(|id| id as u32),
                    chosen.audio.map(|id| id as u32),
                )?;
                // Without an audio branch the audio pad must not exist, or
                // every audio buffer is dropped into an unlinked pad. Note
                // `drop_audio()`, not `with_tracks(v, None)`: the latter means
                // "the container's default audio track", not "no audio".
                let selected = if audio.is_some() {
                    selected
                } else {
                    selected.drop_audio()
                };
                // `tx3g` text (#327), on the same pad name MKV uses.
                let selected = match chosen.subtitle {
                    Some(id) => {
                        subtitle_routed = true;
                        selected.with_subtitle_track(Some(id as u32))?
                    }
                    None => selected,
                };
                let s = selected.with_loop(opts.looping);
                looping = Some(s.control());
                pipeline.add_demuxer("demux", s)
            }
            ProbedSource::Mkv(demux) => {
                let selected = demux.with_tracks(chosen.video, chosen.audio)?;
                let selected = if audio.is_some() {
                    selected
                } else {
                    selected.drop_audio()
                };
                let selected = match chosen.subtitle {
                    Some(id) => {
                        subtitle_routed = true;
                        selected.with_subtitle_track(Some(id))?
                    }
                    None => selected,
                };
                let selected = selected.with_loop(opts.looping);
                looping = Some(selected.control());
                pipeline.add_demuxer("demux", selected)
            }
            // A transport stream (#350): the bytes come from a file or from
            // HLS, and the demuxer is fed them. The rest of the graph links
            // to its `video` and `audio` pads exactly as it does to a
            // container demuxer's.
            ProbedSource::Ts(ts) => {
                let TsSource {
                    front,
                    hls: handle,
                    container,
                } = *ts;
                hls = handle;
                // No index for HLS: its source seeks in time, and the
                // demuxer would ask it for a byte offset.
                let (front, index) = match front {
                    TsFront::File { path, index } => {
                        (pipeline.add_source("file", FileSrc::new(path)), Some(index))
                    }
                    TsFront::Hls(src) => (pipeline.add_async_source("hls", *src), None),
                };
                // With nothing to play the sound through, the audio stream is
                // not demuxed at all: an unlinked pad would warn about every
                // frame it dropped.
                // Two containers, one shape: bytes in, a `video` and an
                // `audio` pad out (#348).
                let node = match container {
                    Container::MpegTs => {
                        let demux = if audio.is_some() {
                            TsDemux::new()
                        } else {
                            TsDemux::video_only()
                        };
                        let demux = match index {
                            Some(index) => demux.with_index(index),
                            None => demux,
                        };
                        pipeline.add_demuxer("demux", TsDemuxElement::with_demux(demux))
                    }
                    Container::FragmentedMp4 => {
                        let demux = if audio.is_some() {
                            FMp4Demux::new()
                        } else {
                            FMp4Demux::video_only()
                        };
                        pipeline.add_demuxer("demux", demux)
                    }
                };
                pipeline.link(front, node)?;
                looping = None;
                node
            }
        };

        let video = description
            .video
            .as_ref()
            .expect("probe guarantees a video track");
        let height = video.height;
        // A depth the probe could not find is taken as 8 on purpose: that is
        // how a VP9 track went to VA-API before the depth was read at all,
        // and a 10-bit keyframe on a GPU without Profile 2 now fails with an
        // error naming the cause (#614), where it used to fail obscurely.
        let depth = video.bit_depth.unwrap_or(8);
        let mut decoder = String::new();
        let dec = match &video.codec {
            VideoCodecKind::H264 => {
                match hw_decoder(
                    opts.hwdec,
                    parallax::gpu::Codec::H264,
                    "H.264",
                    depth,
                    &mut decoder,
                ) {
                    Some(hw) => pipeline.add_transform("decode", hw),
                    None => pipeline.add_transform("decode", H264Decoder::new()?),
                }
            }
            VideoCodecKind::Vp8 => {
                match hw_decoder(
                    opts.hwdec,
                    parallax::gpu::Codec::Vp8,
                    "VP8",
                    depth,
                    &mut decoder,
                ) {
                    Some(hw) => pipeline.add_transform("decode", hw),
                    None => pipeline.add_transform("decode", VpxDecoder::vp8()?),
                }
            }
            VideoCodecKind::Vp9 => {
                // Either depth, where the GPU decodes it: VA-API decodes a
                // 10-bit VP9 into P010 (#201), and the conversion below takes
                // it to 8 bits like libvpx's.
                match hw_decoder(
                    opts.hwdec,
                    parallax::gpu::Codec::Vp9,
                    "VP9",
                    depth,
                    &mut decoder,
                ) {
                    Some(hw) => pipeline.add_transform("decode", hw),
                    None => pipeline.add_transform("decode", VpxDecoder::vp9()?),
                }
            }
            VideoCodecKind::Av1 => {
                let threads = dav1d_threads(height, opts.dav1d_threads);
                let mut dav1d = Dav1dDecoder::new()?.with_threads(threads)?;
                if opts.frame_delay > 0 {
                    dav1d = dav1d.with_max_frame_delay(opts.frame_delay)?;
                }
                decoder = format!("AV1 · dav1d, {threads} threads");
                pipeline.add_transform("decode", dav1d)
            }
            // `probe` rejects these, so reaching here is a bug rather than a
            // user error.
            other => bail!("video track is {other} — no decoder for it yet"),
        };

        // A picture of more than 8 bits a sample is brought to 8 before the
        // display, which draws 8-bit planes (#324) — until HDR exists, that
        // is all a 10-bit encode can be. An 8-bit picture goes straight on,
        // still in the decoder's own memory. dav1d and libvpx hand the depth
        // on (a VP9 track's comes from its first keyframe when the container
        // says nothing), and so does VA-API for VP9 — as P010, read back from
        // the GPU because nothing imports a 10-bit dma-buf, which the link to
        // the converter (memory only) is what decides; H.264 decodes 8 bits
        // or refuses, so a container that says 10 about it buys a copy and
        // nothing else.
        let deep = match video.codec {
            VideoCodecKind::Av1 | VideoCodecKind::Vp9 => video.bit_depth.filter(|&bits| bits > 8),
            _ => None,
        };
        let to_screen = match deep {
            Some(bits) => {
                decoder.push_str(&format!(" · {bits}-bit shown at 8"));
                let convert = pipeline.add_transform(
                    "eightbit",
                    VideoConvertElement::new().with_output_format(PixelFormat::I420),
                );
                // One frame between them: the decode-ahead window below is
                // what bounds how far the decoder runs ahead of the screen.
                pipeline.link_pads_full(dec, "src", convert, "sink", LinkPolicy::Block, Some(1))?;
                convert
            }
            None => dec,
        };

        let sink = AppVideoSink::new()
            .with_sync(opts.sync)
            .with_host_retention(parallax_iced::HOST_RETENTION);
        let mailbox = sink.mailbox();
        let snk = pipeline.add_async_sink("display", sink);

        // Subtitles (#279). The branch exists only when a track was asked
        // for; the cue store exists either way, so the host reads one.
        let subtitles = parallax::elements::AppSubtitleSink::new();
        let cues = subtitles.cues();
        if subtitle_routed {
            let subs = pipeline.add_async_sink("subtitles", subtitles);
            // Lossy and shallow: a cue is a short string and there is nothing
            // to be gained by back-pressuring the demuxer for one, while a
            // blocked subtitle branch would stall the picture.
            pipeline.link_pads_full(
                src,
                "subtitle",
                subs,
                "sink",
                LinkPolicy::DropNewest,
                Some(8),
            )?;
        }

        // Deep branch links decouple the two consumers: the demuxer emits in
        // DTS order, so if the video branch back-pressures at its exact rate
        // the audio branch starves, the device underruns, the audio-master
        // clock freezes, and the paced video sink waits on that frozen clock.
        pipeline.link_pads_full(src, "video", dec, "sink", LinkPolicy::Block, Some(24))?;
        // The decode-ahead window: the decoder blocks in send_output once it
        // is this many finished frames ahead of the screen (#192).
        let ahead = Some(opts.decode_ahead.max(1));
        pipeline.link_pads_full(to_screen, "src", snk, "sink", LinkPolicy::Block, ahead)?;

        let mut volume = None;
        if let Some((audio_decoder, alsa_sink)) = audio {
            let adec = match audio_decoder {
                AudioDec::Aac(d) => pipeline.add_transform("audiodec", d),
                AudioDec::Opus(d) => pipeline.add_transform("audiodec", d),
                AudioDec::Vorbis(d) => pipeline.add_transform("audiodec", d),
                AudioDec::Eac3(d) => pipeline.add_transform("audiodec", d),
                AudioDec::Mp3(d) => pipeline.add_transform("audiodec", d),
                AudioDec::Flac(d) => pipeline.add_transform("audiodec", d),
            };
            let adownmix = pipeline.add_transform("adownmix", AudioDownmix::new());
            // A stream is several encodings spliced together and they need
            // not agree: an advertisement at 44.1 kHz in a 48 kHz programme
            // would play fast and sharp through a device opened for the
            // programme. Whatever arrives is brought to the device's format;
            // audio already in it passes through untouched.
            let conform = description
                .audio
                .as_ref()
                .filter(|a| a.codec == AudioCodecKind::AacAdts)
                .map(|a| {
                    AudioFormat::new(a.sample_rate, a.channels.min(2) as u16, SampleFormat::F32Le)
                })
                .map(|target| pipeline.add_transform("aconform", AudioConform::new(target)));
            // Format-aware software volume: it reads each buffer's AudioRaw
            // metadata, so it sits safely on the S16 and F32 branches alike.
            // The handle must be taken BEFORE start moves the element.
            let gain = Gain::new(1.0).with_name("volume");
            volume = Some(gain.control());
            let avolume = pipeline.add_transform("volume", gain);
            let aout = pipeline.add_async_sink("speaker", alsa_sink);
            // ~2 s of audio read-ahead at ~20 ms per packet.
            pipeline.link_pads_full(src, "audio", adec, "sink", LinkPolicy::Block, Some(96))?;
            pipeline.link(adec, adownmix)?;
            match conform {
                Some(conform) => {
                    pipeline.link(adownmix, conform)?;
                    pipeline.link(conform, avolume)?;
                }
                None => {
                    pipeline.link(adownmix, avolume)?;
                }
            }
            pipeline.link(avolume, aout)?;
        }

        // Before `start`: it moves the elements into their tasks, and the
        // pipeline is a local that goes out of scope here.
        let dot = pipeline.to_dot();

        let playout_delay = if hls.as_ref().is_some_and(HlsSrcHandle::is_live) {
            opts.playout_delay
        } else {
            Duration::ZERO
        };
        let executor = Executor::with_config(
            ExecutorConfig::default()
                .with_channel_capacity(opts.channel_capacity)
                .with_playout_delay(playout_delay),
        );
        let mut handle = executor.start(&mut pipeline)?;
        let bus = handle.take_bus();

        let mut source = description;
        // The pipeline's own answer beats the container header's.
        if let Some(d) = handle.duration().to_option() {
            source.duration = d;
        }

        Ok(Self {
            handle,
            bus,
            mailbox,
            cues,
            audio_problem,
            volume,
            source,
            dropped,
            decoder,
            dot,
            looping,
            hls,
        })
    }

    /// The transport, for seeks and pause.
    pub fn handle(&self) -> &PipelineHandle {
        &self.handle
    }

    /// Drain whatever the pipeline has posted since the last look.
    pub fn poll_bus(&mut self) -> Vec<parallax::pipeline::Message> {
        let mut out = Vec::new();
        if let Some(bus) = self.bus.as_mut() {
            while let Some(msg) = bus.poll() {
                out.push(msg);
            }
        }
        out
    }

    /// Buffers the pipeline has shed, all causes, all elements.
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Set the output level as a linear factor. No-op on a video-only run.
    pub fn set_volume(&self, factor: f32) {
        if let Some(volume) = &self.volume {
            volume.set_factor(factor);
        }
    }

    /// The running graph as GraphViz, for `to_dot` dumps.
    pub fn dot(&self) -> &str {
        &self.dot
    }

    /// Switch the demuxer's gapless loop on or off while it plays.
    ///
    /// Read by the demuxer only at the end of the file: off lets the current
    /// lap finish, and on after the stream already ended changes nothing —
    /// the player's end-of-stream path replays the file in that case.
    pub fn set_looping(&self, on: bool) {
        if let Some(looping) = &self.looping {
            looping.set_enabled(on);
        }
    }

    /// Whether this is a live stream: nowhere to seek to, no length, and an
    /// end that is somebody else's decision.
    pub fn is_live(&self) -> bool {
        self.hls.as_ref().is_some_and(HlsSrcHandle::is_live)
    }

    /// Whether this run has audio at all.
    pub fn has_audio(&self) -> bool {
        self.volume.is_some()
    }

    /// Where playback has reached.
    pub fn position(&self) -> ClockTime {
        self.handle.position()
    }

    /// End the pipeline now and wait until it is gone, bounded.
    ///
    /// `abort_and_wait`, not `stop()` (#400): a stop ends the run as the
    /// end of the file would, and the sound sink plays out everything
    /// queued in front of it first — a segment of audio behind a live
    /// stream's rendition, seconds of the old stream heard over the
    /// player opening the next. This drops it, and returns once the sound
    /// device is released, which the next stream may want.
    ///
    /// Consuming, because a torn-down engine has nothing left to offer: the
    /// mailbox is ended, the handle is spent.
    pub async fn teardown(self) {
        let Self { handle, .. } = self;
        // A teardown that does not land is a bug somewhere, but it must not
        // become a frozen interface.
        let gone = handle.abort_and_wait();
        match tokio::time::timeout(std::time::Duration::from_secs(5), gone).await {
            Ok(()) => {}
            Err(_) => tracing::warn!("pipeline was not torn down within 5s"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// The 2 s H.264/AAC fixture: 20 frames at 10 fps, keyframe every 5.
    fn fixture() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/tiny_h264_aac.mkv")
    }

    /// A Twitch clip's file is signed (#504): whatever goes wrong reading
    /// it — a server that answers 404, one that is not there — what the
    /// player is told carries no signature and no token.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_signed_files_failure_names_no_token() {
        use crate::stream::fixture;
        let served = fixture::serve(fixture::site(&[])).await;
        let gone = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        for base in [format!("http://{served}"), format!("http://{gone}")] {
            let url = format!(
                "{base}/AT-cm%7C123.mp4?sig=SIGNATURE&token=%7B%22clip_uri%22%3A%22TOKEN%22%7D"
            );
            let location = Location::Url("https://clips.twitch.tv/Slug".into());
            let found = tokio::task::spawn_blocking(move || probe_remote_file(&url, location))
                .await
                .unwrap();
            let RemoteFile::Unread(why) = found else {
                panic!("{base}: read as something");
            };
            assert!(
                !why.contains("SIGNATURE") && !why.contains("TOKEN") && !why.contains("sig="),
                "{why}"
            );
        }
    }

    #[test]
    fn a_broadcast_says_what_is_on_and_since_when() {
        use std::time::{Duration, SystemTime};
        let started = SystemTime::UNIX_EPOCH + Duration::from_secs(1_797_139_487);
        let about = About {
            title: Some("Grand Final".into()),
            by: Some("PGL".into()),
            category: Some("Counter-Strike".into()),
            viewers: Some(73_484),
            started: Some(started),
            ..About::default()
        };
        assert_eq!(
            about
                .broadcast(started + Duration::from_secs(3 * 3600 + 7 * 60 + 59))
                .as_deref(),
            Some("Counter-Strike · live for 3 h 07 min · 73,484 watching when opened")
        );
        let young = About {
            category: None,
            viewers: Some(999),
            ..about.clone()
        };
        assert_eq!(
            young
                .broadcast(started + Duration::from_secs(125))
                .as_deref(),
            Some("live for 2 min · 999 watching when opened")
        );
        // A clock behind the service's says nothing about how long.
        assert_eq!(
            young.broadcast(started - Duration::from_secs(5)).as_deref(),
            Some("999 watching when opened")
        );
        // A video says none of it.
        let video = About {
            title: Some("A film".into()),
            by: Some("Blender".into()),
            ..About::default()
        };
        assert_eq!(video.broadcast(started), None);
        assert!(!video.is_empty() && About::default().is_empty());

        // Named by title and channel, or whichever there is.
        assert_eq!(video.name().as_deref(), Some("A film — Blender"));
        let untitled = About {
            title: None,
            ..video.clone()
        };
        assert_eq!(untitled.name().as_deref(), Some("Blender"));
        let same = About {
            title: Some("Blender".into()),
            ..video.clone()
        };
        assert_eq!(same.name().as_deref(), Some("Blender"));
        assert_eq!(About::default().name(), None);
        assert_eq!(thousands(1_234_567), "1,234,567");
        assert_eq!(thousands(12), "12");
    }

    #[test]
    fn the_container_states_a_frame_rate_and_it_reaches_the_transport() {
        let probed = probe(&fixture()).expect("the fixture probes");
        let video = probed.description.video.expect("it has video");
        // 10 fps, so one frame is 100 ms — the step size (#281).
        assert_eq!(
            video.frame_duration(),
            Some(Duration::from_millis(100)),
            "frame rate {:?} did not survive the probe",
            video.frame_rate
        );
    }

    /// A file whose sound is MP3, FLAC or MP2 is described as such and
    /// plays through the audio branch (#323): ten pictures, each presented,
    /// with ALSA's null device taking the sound.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mp3_flac_and_mp2_play_through_the_audio_branch() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures");
        for (file, codec, rate, channels) in [
            ("tiny_mp3.mkv", AudioCodecKind::Mp3, 44_100, 2),
            ("tiny_flac.mkv", AudioCodecKind::Flac, 48_000, 1),
            ("tiny_mp2.ts", AudioCodecKind::Mp3, 48_000, 2),
        ] {
            let probed = probe(&fixtures.join(file)).expect("the fixture probes");
            let audio = probed.description.audio.clone().expect("it has sound");
            assert_eq!(
                (&audio.codec, audio.sample_rate, audio.channels),
                (&codec, rate, channels),
                "{file}"
            );

            let options = Options {
                hwdec: HwDec::Off,
                audio: true,
                audio_device: "null".into(),
                sync: false,
                ..Options::default()
            };
            let engine = Engine::build(probed, &options).expect("the pipeline builds");
            if let Some(why) = &engine.audio_problem {
                // No ALSA configuration at all on this machine.
                eprintln!("skipped: ALSA's null device is unavailable ({why})");
                engine.teardown().await;
                return;
            }
            assert!(engine.has_audio(), "{file}");
            let end = crate::stream::tests::watch(&engine, |_| false).await;
            assert!(
                matches!(end, Some(parallax::elements::EndReason::Eos)),
                "{file}: {end:?}"
            );
            assert_eq!(engine.mailbox.stats().presented, 10, "{file}");
            engine.teardown().await;
        }
    }

    /// The film with AAC, then AC-3 flagged as the default, then SubRip
    /// (`make_two_audio.sh`).
    fn two_audio() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/tiny_h264_aac_ac3_srt.mkv")
    }

    /// The id of the first `kind` track whose label contains `codec`.
    fn track_named(description: &SourceDescription, kind: TrackKind, codec: &str) -> u64 {
        description
            .tracks
            .iter()
            .find(|t| t.kind == kind && t.label.contains(codec))
            .unwrap_or_else(|| panic!("no {codec} track in {:?}", description.tracks))
            .id
    }

    /// Tracks chosen in one film do not stop the next from opening (#937):
    /// an id this file does not have, or has for another kind of track, is
    /// the default again. One of each, in both containers.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_choice_left_over_from_another_film_is_dropped() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures");
        for file in ["tiny_h264_aac.mkv", "tiny_h264_aac_tx3g.mp4"] {
            let probe = || probe(&fixtures.join(file)).expect("the fixture probes");
            let sound = track_named(&probe().description, TrackKind::Audio, "");
            for (video, audio, subtitle) in [
                (Some(99), None, None),
                (None, Some(99), None),
                (None, None, Some(99)),
                (Some(sound), None, None),
                (None, None, Some(sound)),
            ] {
                let options = Options {
                    hwdec: HwDec::Off,
                    audio: false,
                    sync: false,
                    video_track: video,
                    audio_track: audio,
                    subtitle_track: subtitle,
                    ..Options::default()
                };
                let engine = Engine::build(probe(), &options)
                    .unwrap_or_else(|e| panic!("{file} {video:?} {audio:?} {subtitle:?}: {e}"));
                engine.teardown().await;
            }
        }
    }

    /// The decoder is the chosen soundtrack's, not the default's (#937), and
    /// with nothing chosen it is that of the track the file calls default.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_sound_is_decoded_as_the_track_that_was_chosen() {
        let description = probe(&two_audio()).expect("the fixture probes").description;
        let playing: Vec<&str> = description
            .tracks
            .iter()
            .filter(|t| t.kind == TrackKind::Audio && t.selected)
            .map(|t| t.label.as_str())
            .collect();
        assert_eq!(playing.len(), 1);
        assert!(playing[0].contains("AC-3"), "ticked: {playing:?}");
        let aac = track_named(&description, TrackKind::Audio, "AAC");
        let ac3 = track_named(&description, TrackKind::Audio, "AC-3");

        for (chosen, codec, rate, channels) in [
            (None, AudioCodecKind::Ac3, 48_000, 2),
            (Some(ac3), AudioCodecKind::Ac3, 48_000, 2),
            (Some(aac), AudioCodecKind::Aac, 44_100, 1),
        ] {
            let options = Options {
                hwdec: HwDec::Off,
                audio: true,
                audio_device: "null".into(),
                sync: false,
                audio_track: chosen,
                ..Options::default()
            };
            let probed = probe(&two_audio()).expect("the fixture probes");
            let engine = Engine::build(probed, &options).expect("the pipeline builds");
            let audio = engine.source.audio.clone().expect("it has sound");
            assert_eq!(
                (&audio.codec, audio.sample_rate, audio.channels),
                (&codec, rate, channels),
                "{chosen:?}"
            );
            if let Some(why) = &engine.audio_problem {
                // No ALSA configuration at all on this machine.
                eprintln!("skipped: ALSA's null device is unavailable ({why})");
                engine.teardown().await;
                continue;
            }
            assert!(engine.has_audio(), "{chosen:?}");
            let end = crate::stream::tests::watch(&engine, |_| false).await;
            assert!(
                matches!(end, Some(parallax::elements::EndReason::Eos)),
                "{chosen:?}: {end:?}"
            );
            assert_eq!(engine.mailbox.stats().presented, 20, "{chosen:?}");
            engine.teardown().await;
        }
    }

    /// A chosen soundtrack nothing here decodes still plays the film,
    /// without sound and saying why (#937, #317).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_chosen_track_that_cannot_be_decoded_plays_without_sound() {
        // The AAC track relabelled as a codec there is no decoder for, and
        // no name.
        let film = patched(b"A_AAC", b"A_DTS");
        let probed = probe(film.path()).expect("it probes");
        let dts = track_named(&probed.description, TrackKind::Audio, "Unknown");
        let options = Options {
            hwdec: HwDec::Off,
            audio: true,
            audio_device: "null".into(),
            sync: false,
            audio_track: Some(dts),
            ..Options::default()
        };
        let engine = Engine::build(probed, &options).expect("the pipeline builds");
        let why = engine.audio_problem.clone().expect("a reason is given");
        assert!(why.contains("not supported"), "{why}");
        assert!(!engine.has_audio());
        engine.teardown().await;
    }

    /// Only subtitles that can be drawn are offered (#937): choosing a
    /// bitmap track closed the film, and it would not open again.
    #[test]
    fn a_bitmap_subtitle_track_is_not_offered() {
        let subtitles = |path: &Path| {
            let tracks = probe(path).expect("it probes").description.tracks;
            tracks
                .iter()
                .filter(|t| t.kind == TrackKind::Subtitle)
                .count()
        };
        assert_eq!(subtitles(&two_audio()), 1, "SubRip is offered");
        let film = patched(b"S_TEXT/UTF8", b"S_HDMV/PGS\0");
        assert_eq!(subtitles(film.path()), 0, "PGS is not");
    }

    /// A copy of [`two_audio`] with one codec id written over another of the
    /// same length: ffmpeg cannot make these tracks out of nothing.
    fn patched(from: &[u8], to: &[u8]) -> tempfile::NamedTempFile {
        assert_eq!(from.len(), to.len());
        let mut bytes = std::fs::read(two_audio()).unwrap();
        let at = bytes
            .windows(from.len())
            .position(|w| w == from)
            .expect("the codec id is in the file");
        bytes[at..at + to.len()].copy_from_slice(to);
        let film = tempfile::NamedTempFile::with_suffix(".mkv").unwrap();
        std::fs::write(film.path(), bytes).unwrap();
        film
    }

    /// A 10-bit AV1 file plays (#324): the container says how deep it is,
    /// the graph brings it to 8 bits, and the display gets I420 it can draw
    /// — the fixture's lossless samples, divided by four.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_ten_bit_file_reaches_the_display_as_eight_bit_planes() {
        reaches_the_display_as_eight_bit_planes("tiny_av1_10bit.mkv", true).await;
    }

    /// A 10-bit VP9 WebM plays the same way: WebM states the depth nowhere
    /// but in the first keyframe, which the demuxer reads for it. Played
    /// where something decodes it — VA-API on a GPU with VP9 Profile 2
    /// (#201), else a libvpx built with high bit depth (Ubuntu's, so CI's);
    /// elsewhere the graph is still checked.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_ten_bit_vp9_file_reaches_the_display_as_eight_bit_planes() {
        let software = parallax::elements::VpxDecoder::decodes_high_bit_depth();
        reaches_the_display_as_eight_bit_planes("tiny_vp9_10bit.webm", software).await;
    }

    /// `software` says whether the software decoder can decode the file; a
    /// graph that chose VA-API plays it regardless.
    async fn reaches_the_display_as_eight_bit_planes(fixture: &str, software: bool) {
        use parallax::format::PixelFormat;
        use parallax_iced::DEFAULT_MAX_LATENESS;

        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures")
            .join(fixture);
        let probed = probe(&path).expect("the fixture probes");
        assert_eq!(
            probed.description.video.as_ref().unwrap().bit_depth,
            Some(10)
        );
        // Hardware decode allowed: where VA-API takes the track, its P010
        // readback goes through the same conversion as a software decode.
        let options = Options {
            hwdec: HwDec::Auto,
            audio: false,
            sync: false,
            ..Options::default()
        };
        let engine = Engine::build(probed, &options).expect("the pipeline builds");
        assert!(engine.decoder.contains("10-bit"), "{}", engine.decoder);
        if !(software || engine.decoder.contains(" · VA-API")) {
            engine.teardown().await;
            return;
        }

        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let mut frames = 0;
        loop {
            while let Some(paced) = engine
                .mailbox
                .take_due(ClockTime::NONE, DEFAULT_MAX_LATENESS)
            {
                let frame = paced.frame;
                assert_eq!(frame.format, PixelFormat::I420);
                assert_eq!((frame.width, frame.height), (64, 64));
                let luma = &frame.data.as_bytes()[..64 * 64];
                assert!(luma.iter().all(|&y| y == 81), "Y is (325 + 2) / 4");
                frames += 1;
            }
            if engine.mailbox.end_reason().is_some() && !engine.mailbox.has_frame() {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "{frames} frames in 30 s"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let end = engine.mailbox.end_reason();
        assert!(
            matches!(end, Some(parallax::elements::EndReason::Eos)),
            "{end:?}"
        );
        assert_eq!(frames, 10, "every frame");
        engine.teardown().await;
    }

    /// Why there is no end-to-end frame-step test here.
    ///
    /// The player links the demuxer to the decoder 24 buffers deep
    /// (`Engine::build`), and the only fixture in the tree is two seconds —
    /// twenty frames. The whole file therefore fits in the link buffer, so
    /// the demuxer reads it to EOS within milliseconds of `start()` and there
    /// is nothing left to reposition by the time a seek could be issued;
    /// frames then drain out of the buffers at pace and playback looks
    /// perfectly normal. `tests/av_sync_tests.rs` hits the same wall and
    /// works around it by building its own pipeline with 4/8-deep links,
    /// which is exactly what makes it *not* the player's pipeline.
    ///
    /// So the arithmetic is tested here and the seek behaviour it depends on
    /// — ACCURATE landing on the requested time rather than a keyframe — is
    /// tested against a real MKV in `av_sync_tests`. Proving the two together
    /// needs a fixture longer than the link depth.
    const _: () = ();
}
