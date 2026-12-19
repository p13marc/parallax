//! Playlists: loading and reloading them, choosing a variant and an audio
//! rendition, and what is announced about the choice.

use super::*;

/// Fetches playlists.
#[derive(Clone)]
pub(super) struct Loader {
    pub(super) client: HttpClient,
    pub(super) headers: Vec<(String, String)>,
    pub(super) timeout: Duration,
    /// List hinted segments as segments, and a preload hint as the next
    /// part, in every media playlist loaded: done here so that the playlist
    /// a reload is compared against and the one it brings are counted the
    /// same way.
    pub(super) hints: bool,
}

impl Loader {
    pub(super) fn new(config: &HlsSrcConfig) -> Result<Self> {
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

    pub(super) fn get(&self, url: &str) -> crate::elements::network::http_client::HttpRequest {
        self.get_within(url, self.timeout)
    }

    fn get_within(
        &self,
        url: &str,
        timeout: Duration,
    ) -> crate::elements::network::http_client::HttpRequest {
        self.client
            .get(url)
            .headers(self.headers.iter().cloned())
            .timeout(Some(timeout))
    }

    /// Fetch and parse a playlist. Returns the URL it was actually served
    /// from — after redirects, and without the delivery directives a
    /// blocking reload adds — which is what its relative URIs resolve
    /// against and the next reload asks.
    pub(super) async fn playlist(
        &self,
        url: &str,
    ) -> std::result::Result<(String, Playlist), LoadError> {
        self.playlist_within(url, self.timeout).await
    }

    /// [`playlist`](Self::playlist), waiting up to `timeout` for the
    /// answer: a blocking reload is held by the server until what it asks
    /// for exists.
    pub(super) async fn playlist_within(
        &self,
        url: &str,
        timeout: Duration,
    ) -> std::result::Result<(String, Playlist), LoadError> {
        // Any status is accepted here and judged below, so that "refused"
        // is a number and not a phrase in an error message.
        let response = self
            .get_within(url, timeout)
            .accept_any_status()
            .send()
            .await?;
        let status = response.status();
        if !(200..300).contains(&status) {
            return Err(LoadError {
                refused: matches!(status, 401 | 403),
                error: Error::Element(format!("HLS: {} answered {status}", redact(url))),
            });
        }
        let served_from = without_directives(response.url());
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
            media.promote_preload_hint();
        }
        Ok((served_from, playlist))
    }
}

/// `url` asking for the playlist that holds segment `msn` — and its part
/// `part`, when given (draft-pantos-hls-rfc8216bis §6.2.5.2): a server
/// that offers `CAN-BLOCK-RELOAD` holds the request until it does. Only
/// to be asked of such a server; any directives `url` carried are
/// replaced.
pub(super) fn with_directives(url: &str, msn: u64, part: Option<usize>) -> String {
    let mut url = without_directives(url);
    let (url_part, fragment) = match url.find('#') {
        Some(at) => {
            let fragment = url.split_off(at);
            (url, fragment)
        }
        None => (url, String::new()),
    };
    let separator = if url_part.contains('?') { '&' } else { '?' };
    let mut out = format!("{url_part}{separator}_HLS_msn={msn}");
    if let Some(part) = part {
        out.push_str(&format!("&_HLS_part={part}"));
    }
    out + &fragment
}

/// The query parameters a blocking reload puts in a playlist's address
/// (draft-pantos-hls-rfc8216bis §6.2.5).
const DIRECTIVES: [&str; 3] = ["_HLS_msn", "_HLS_part", "_HLS_skip"];

/// `url` without the delivery directives a blocking reload put in it. Any
/// other parameter stays, an `_HLS_` one the address came with included
/// (#608).
pub(super) fn without_directives(url: &str) -> String {
    let (head, fragment) = url.split_at(url.find('#').unwrap_or(url.len()));
    let Some((path, query)) = head.split_once('?') else {
        return url.to_string();
    };
    let kept: Vec<&str> = query
        .split('&')
        .filter(|pair| {
            let name = pair.split_once('=').map_or(*pair, |(name, _)| name);
            !pair.is_empty() && !DIRECTIVES.contains(&name)
        })
        .collect();
    if kept.is_empty() {
        format!("{path}{fragment}")
    } else {
        format!("{path}?{}{fragment}", kept.join("&"))
    }
}

/// Why a playlist could not be loaded.
pub(super) struct LoadError {
    /// The server refused the request (401/403) — what an expired signed
    /// URL looks like, and the one failure retrying cannot fix.
    pub(super) refused: bool,
    pub(super) error: Error,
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
pub(super) fn reload_delay(
    playlist: &MediaPlaylist,
    forced: Option<Duration>,
    changed: bool,
) -> Duration {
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
pub(super) fn span(seconds: f64) -> Duration {
    Duration::try_from_secs_f64(seconds).unwrap_or(Duration::ZERO)
}

/// Resolve `reference` against the URL of the playlist it was written in.
pub(super) fn join(base: &str, reference: &str) -> Result<String> {
    let base = url::Url::parse(base)
        .map_err(|e| Error::Element(format!("HLS: bad playlist URL {}: {e}", redact(base))))?;
    base.join(reference)
        .map(String::from)
        .map_err(|e| Error::Element(format!("HLS: bad URI {reference:?} in playlist: {e}")))
}

/// Pick a variant: filter to what can be decoded, then apply the policy.
/// Returns its index in the master playlist and the menu to offer.
pub(super) fn choose(
    master: &MasterPlaylist,
    config: &HlsSrcConfig,
) -> Result<(usize, Vec<HlsVariantInfo>)> {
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
/// said to be silent. A language or a name that is not offered is said only
/// when the group offered a choice: with one rendition there was nothing
/// else to play — and a rendition that names no language (YouTube's lone
/// `"Default"`) may well be in the one asked for.
pub(super) fn audio_rendition<'a>(
    master: &'a MasterPlaylist,
    variant: &Variant,
    select: &AudioSelect,
) -> (Option<&'a Rendition>, Option<String>) {
    let offered = audio_group(master, variant);
    if offered.is_empty() {
        return (None, None);
    }
    let asked = match select {
        AudioSelect::Languages(wanted) => wanted.iter().find_map(|tag| in_language(&offered, tag)),
        AudioSelect::Named(wanted) => offered.iter().find(|r| r.name == *wanted).copied(),
        AudioSelect::Auto | AudioSelect::Off => None,
    };
    let what = match select {
        AudioSelect::Languages(wanted) => Some(format!("{:?}", wanted.join(","))),
        AudioSelect::Named(wanted) => Some(format!("{wanted:?}")),
        AudioSelect::Auto | AudioSelect::Off => None,
    };
    let notice = match (what, asked) {
        (Some(what), None) if offered.len() >= 2 => {
            let names: Vec<String> = offered
                .iter()
                .map(|r| match &r.language {
                    Some(language) => format!("{:?} ({language})", r.name),
                    None => format!("{:?}", r.name),
                })
                .collect();
            Some(format!(
                "no audio rendition matches {what} (offered: {}); playing the default",
                names.join(", ")
            ))
        }
        _ => None,
    };
    let chosen = asked
        .or_else(|| most_wanted(&offered))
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

/// The audio renditions of `variant`'s `AUDIO` group, in playlist order;
/// none when it names no group.
pub(super) fn audio_group<'a>(master: &'a MasterPlaylist, variant: &Variant) -> Vec<&'a Rendition> {
    let Some(group) = variant.audio.as_deref() else {
        return Vec::new();
    };
    master
        .renditions
        .iter()
        .filter(|r| r.media_type == "AUDIO" && r.group_id == group)
        .collect()
}

/// The rendition of `offered` in the language `tag`: one whose `LANGUAGE`
/// is the whole tag, else one whose primary subtag is the tag's — and of
/// several, the one the playlist would rather play.
fn in_language<'a>(offered: &[&'a Rendition], tag: &str) -> Option<&'a Rendition> {
    let primary = |tag: &str| {
        tag.split('-')
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase()
    };
    let exact: Vec<&Rendition> = offered
        .iter()
        .filter(|r| {
            r.language
                .as_deref()
                .is_some_and(|l| l.eq_ignore_ascii_case(tag))
        })
        .copied()
        .collect();
    let close: Vec<&Rendition> = offered
        .iter()
        .filter(|r| r.language.as_deref().map(primary) == Some(primary(tag)))
        .copied()
        .collect();
    most_wanted(&exact).or_else(|| most_wanted(&close))
}

/// Of `among`, the one the playlist would rather play: `DEFAULT=YES`, else
/// `AUTOSELECT=YES`, else the first with a playlist of its own, else the
/// first — which, playlist-less, means the variant's own sound.
fn most_wanted<'a>(among: &[&'a Rendition]) -> Option<&'a Rendition> {
    among
        .iter()
        .find(|r| r.default)
        .or_else(|| among.iter().find(|r| r.autoselect))
        .or_else(|| among.iter().find(|r| r.uri.is_some()))
        .or_else(|| among.first())
        .copied()
}

/// Load the media playlist of the audio rendition `rendition`, to be played
/// beside a variant whose playlist is `variant` — or say why it will not be.
pub(super) async fn open_rendition(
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
pub(super) fn display_name(variant: &Variant, master: &MasterPlaylist) -> String {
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
pub(super) fn stream_collection(variants: &[HlsVariantInfo]) -> Option<MessageKind> {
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
