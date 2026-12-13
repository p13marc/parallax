//! Turning a `twitch.tv` address into an HLS playlist (#349).
//!
//! This lives in the player and not in the library on purpose. `HlsSrc`
//! plays HLS and knows the name of no service; what is here depends on
//! Twitch's web-client API, which is undocumented, belongs to them, and
//! changes without notice. When it does, this file is the only thing that
//! has to follow.
//!
//! # The sequence
//!
//! Two requests, as the web player makes them — and as streamlink and
//! yt-dlp do, whose current sources this was checked against (2026-11):
//!
//! 1. `POST https://gql.twitch.tv/gql` with the web client's public
//!    `Client-ID`: one GraphQL document asking for the channel (does it
//!    exist, is it live) and a **playback access token** — a JSON value and
//!    its signature. The query travels as text, the way yt-dlp sends it.
//!    streamlink sends a *persisted query*, a hash standing for a query the
//!    server already knows, and that hash has changed under it more than
//!    once.
//! 2. The playlist itself is `https://usher.ttvnw.net/api/channel/hls/
//!    <login>.m3u8?sig=…&token=…` (`/vod/<id>.m3u8` for a recording; a
//!    clip is no playlist but an MP4 file per quality, signed the same way,
//!    #504). That
//!    URL is what [`resolve`](Resolver::resolve) returns, and `HlsSrc`
//!    fetches it: resolving does not fetch the playlist, so opening a
//!    stream does not start two viewing sessions. (`--resolve` is the one
//!    caller that does both, on purpose: it is a diagnostic, and a
//!    diagnostic that hands over an address about to refuse is no use. The
//!    extra session costs a request.)
//!
//! # Saying what went wrong
//!
//! "HTTP 404" is not an answer to "why won't it play". The first request
//! already says whether the channel exists and whether it is live, and the
//! token says whether it may be watched from here; [`TwitchError`] names
//! each. The playlist request can still fail — the API's idea of "live"
//! lags by up to a minute — so [`Resolver::check`] asks again *after* a
//! failed open and names that too.
//!
//! # What it asks for
//!
//! `supported_codecs=h264`: what the graph behind `HlsSrc` decodes. Most
//! channels then answer in MPEG-TS. A channel on Twitch's multi-codec
//! ladder answers in fragmented MP4 whatever is asked; `HlsSrc` plays
//! either and says which (#348), and the graph follows.
//!
//! The token is the web player's own (`playerType: "site"`), so the stream
//! is the one the web player gets, pre-roll included: an advertisement
//! stitched in front of the stream, behind an `#EXT-X-DISCONTINUITY`. It
//! plays, like any other segment. Nothing here filters it, signs in, or
//! reads chat.

use std::fmt;
use std::time::{Duration, SystemTime};

use parallax::elements::HttpClient;
use parallax::elements::streaming::m3u8::parse_date_time;
use parallax::elements::streaming::{UrlRefresher, VariantSelect};
use percent_encoding::{NON_ALPHANUMERIC, utf8_percent_encode};
use serde_json::Value;

/// The web client's public id: sent by every browser that opens twitch.tv,
/// and the same one streamlink uses.
const CLIENT_ID: &str = "kimne78kx3ncx6brgo4mv6wki5h1ko";
const GQL: &str = "https://gql.twitch.tv/gql";
const USHER: &str = "https://usher.ttvnw.net";
/// How the token is asked for: as the web player on twitch.tv.
const PLAYER: &str =
    r#"params: {platform: "web", playerBackend: "mediaplayer", playerType: "site"}"#;

/// What a `twitch.tv` address points at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// A channel's live stream, by login — lower-cased.
    Channel(String),
    /// A recording, by id.
    Video(String),
    /// A clip, by its slug (#504): an MP4 file, not a stream.
    Clip(String),
}

impl Target {
    /// Read a `twitch.tv` address. `None` for anything else — including the
    /// parts of twitch.tv that are not a stream or a clip (the directory,
    /// settings).
    ///
    /// Accepts what people paste: with or without the scheme, `www.`, `m.`
    /// or `go.`, a trailing slash, a query string.
    pub fn parse(address: &str) -> Option<Self> {
        let rest = address.trim();
        let rest = rest
            .strip_prefix("https://")
            .or_else(|| rest.strip_prefix("http://"))
            .unwrap_or(rest);
        let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
        let host = host.to_ascii_lowercase();
        let path = path.split(['?', '#']).next().unwrap_or_default();
        let mut parts = path.split('/').filter(|part| !part.is_empty());

        if host == "player.twitch.tv" {
            // The embedded player: `?channel=<login>` or `?video=<id>`.
            let query = rest.split_once('?')?.1;
            // Up to the fragment: `?channel=pgl#chat` asks for `pgl`.
            let query = query.split('#').next().unwrap_or(query);
            return query
                .split('&')
                .find_map(|pair| match pair.split_once('=')? {
                    ("channel", login) => channel(login),
                    ("video", id) => video(id),
                    _ => None,
                });
        }
        if host == "clips.twitch.tv" {
            // clips.twitch.tv/<slug>
            return match (parts.next(), parts.next()) {
                (Some(slug), None) => clip(slug),
                _ => None,
            };
        }
        if !matches!(
            host.as_str(),
            "twitch.tv" | "www.twitch.tv" | "m.twitch.tv" | "go.twitch.tv"
        ) {
            return None;
        }
        let segments = (parts.next()?, parts.next(), parts.next());
        // No address of Twitch's has a fourth segment: one that does is
        // not one of these, whatever its first three say.
        if parts.next().is_some() {
            return None;
        }
        match segments {
            // twitch.tv/<login>/clip/<slug>, and the mobile site's
            // m.twitch.tv/clip/<slug>
            (_, Some("clip"), Some(slug)) | ("clip", Some(slug), None) => clip(slug),
            // twitch.tv/videos/<id>
            ("videos", Some(id), None) => video(id),
            // twitch.tv/<login>/video/<id>, and the older /v/<id>
            (_, Some("video" | "videos" | "v"), Some(id)) => video(id),
            // twitch.tv/<login>
            (login, None, None) if !RESERVED.contains(&login.to_ascii_lowercase().as_str()) => {
                channel(login)
            }
            _ => None,
        }
    }

    /// The address a person would recognise.
    pub fn address(&self) -> String {
        match self {
            Target::Channel(login) => format!("twitch.tv/{login}"),
            Target::Video(id) => format!("twitch.tv/videos/{id}"),
            Target::Clip(slug) => format!("clips.twitch.tv/{slug}"),
        }
    }
}

/// First path segments that are part of the site, not somebody's channel.
const RESERVED: &[&str] = &[
    "directory",
    "videos",
    "settings",
    "subscriptions",
    "inventory",
    "wallet",
    "drops",
    "downloads",
    "jobs",
    "turbo",
    "store",
    "search",
    "friends",
    "payments",
    "privacy",
    "p",
    "team",
    "collections",
    "clip",
    "popout",
    "embed",
];

/// A login is 1–25 of `[A-Za-z0-9_]`. Checked before it goes anywhere near
/// a query: the GraphQL document is text, and this is what keeps a pasted
/// address from being able to write in it.
fn channel(login: &str) -> Option<Target> {
    let ok = (1..=25).contains(&login.len())
        && login
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_');
    ok.then(|| Target::Channel(login.to_ascii_lowercase()))
}

/// A clip's slug is words and a suffix — `HomelyIgnorantCheeseDatSheffy-
/// ZX6janH_sOWEtThP` — of `[A-Za-z0-9_-]`, kept as it is: it is
/// case-sensitive, and checked for the reason a login is.
fn clip(slug: &str) -> Option<Target> {
    let ok = (1..=100).contains(&slug.len())
        && slug
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    ok.then(|| Target::Clip(slug.to_string()))
}

/// A video id is digits (an old `v` prefix is tolerated).
fn video(id: &str) -> Option<Target> {
    let id = id.strip_prefix('v').unwrap_or(id);
    let ok = (1..=20).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_digit());
    ok.then(|| Target::Video(id.to_string()))
}

/// Why a Twitch address could not be played.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TwitchError {
    /// There is no channel by that name.
    NoSuchChannel(String),
    /// The channel exists and is not broadcasting.
    Offline(String),
    /// There is no recording with that id (or it has expired).
    NoSuchVideo(String),
    /// There is no clip with that slug (or it was deleted).
    NoSuchClip(String),
    /// Not available in this region; the service's own reason.
    GeoBlocked(String),
    /// Needs a subscription or an account that the viewer does not have:
    /// Twitch's reason, and whether they were signed in (#508) — a guest is
    /// told to sign in, a signed-in viewer that their account may not.
    Restricted { reason: String, signed_in: bool },
    /// The API wants a browser integrity token for this request.
    IntegrityRequired,
    /// The playlist server did not accept the token: it has expired, or it
    /// was never good.
    TokenRejected,
    /// The API did not accept the viewer's sign-in (#507): it has expired,
    /// or they signed out of twitch.tv. Twitch's reason.
    SignInRefused(String),
    /// Asked who is signed in, Twitch saw nobody.
    NotSignedIn,
    /// The API answered with an error of its own.
    Api(String),
    /// The answer was not in the shape this was written against.
    Unexpected(String),
    /// The request did not get an answer.
    Network(String),
}

impl fmt::Display for TwitchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSuchChannel(login) => write!(f, "There is no Twitch channel called {login}"),
            Self::Offline(login) => write!(f, "{login} is not live right now"),
            Self::NoSuchVideo(id) => {
                write!(f, "Twitch has no video {id} — it may have expired")
            }
            Self::NoSuchClip(slug) => {
                write!(f, "Twitch has no clip {slug} — it may have been deleted")
            }
            Self::GeoBlocked(reason) => {
                write!(
                    f,
                    "Twitch does not show this stream in your region ({reason})"
                )
            }
            Self::Restricted {
                reason,
                signed_in: false,
            } => write!(
                f,
                "This stream is not open to everyone ({reason}). Signed in to Twitch under \
                 Accounts, it plays if your account may watch it"
            ),
            Self::Restricted {
                reason,
                signed_in: true,
            } => write!(
                f,
                "This stream is not open to everyone ({reason}), and your Twitch account may \
                 not watch it"
            ),
            Self::IntegrityRequired => f.write_str(
                "Twitch now asks for a browser integrity check before it hands out this stream, \
                 which only a web browser can pass",
            ),
            Self::TokenRejected => {
                f.write_str("Twitch did not accept the playback token — it may have expired")
            }
            Self::SignInRefused(why) => write!(
                f,
                "Twitch did not accept the sign-in ({why}) — sign in to twitch.tv in the \
                 browser again, then under Accounts"
            ),
            Self::NotSignedIn => f.write_str(
                "The browser is not signed in to Twitch — sign in to twitch.tv in it first",
            ),
            Self::Api(message) => write!(f, "Twitch answered with an error: {message}"),
            Self::Unexpected(what) => write!(
                f,
                "Twitch answered in a way this player does not understand ({what}) — its API \
                 changes without notice, and the player may need updating"
            ),
            Self::Network(why) => write!(f, "Could not reach Twitch: {why}"),
        }
    }
}

impl std::error::Error for TwitchError {}

/// A playlist to hand to `HlsSrc`, and what is known about it.
#[derive(Clone, PartialEq, Eq)]
pub struct Resolved {
    /// The master playlist — for a clip, its best file. Carries the token:
    /// do not log it whole.
    pub playlist_url: String,
    /// What Twitch says about it: title, channel, category.
    pub about: Broadcast,
    /// Live, or a recording.
    pub live: bool,
    /// When the token stops being accepted. A session that outlives it
    /// needs [`Resolver::refresher`].
    pub expires: Option<SystemTime>,
    /// Qualities the playlist lists that need a subscription to watch.
    pub restricted_qualities: Vec<String>,
    /// A clip's files, best first, each signed (#504). Empty for a stream.
    pub clip_qualities: Vec<ClipQuality>,
    /// The resolver had a sign-in and Twitch would not take it, so this was
    /// asked for as a guest (#507): why — `SignInRefused` (with Twitch's
    /// reason) or `IntegrityRequired` — for the viewer to hear.
    pub played_as_guest: Option<TwitchError>,
    /// How Twitch sees the viewer for this stream (#508). None for a clip:
    /// its token carries no `show_ads`, `subscriber` or
    /// `maximum_resolution`, and read as a stream's it would say
    /// "advertisements" of a file that has none.
    pub viewing: Option<Viewing>,
}

/// How Twitch sees the viewer for one stream (#508), as the playback
/// token's claims say: signed in or a guest, a subscriber, Turbo, shown
/// advertisements or not, and the tallest picture it allows. Checked
/// 2026-12-13: a guest's token stops at `FULL_HD` with
/// `AUTHZ_NOT_LOGGED_IN` holding back `QUAD_HD` and `ULTRA_HD`; the same
/// stream signed in allows `ULTRA_HD`; advertisements are shown to both,
/// without Turbo or a subscription.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Viewing {
    pub signed_in: bool,
    pub subscriber: bool,
    pub turbo: bool,
    pub ads: bool,
    /// The tallest picture allowed, as a person says it: `1080p`.
    pub ceiling: Option<String>,
    /// A taller picture is held back only for not being signed in.
    pub sign_in_lifts_ceiling: bool,
}

impl Viewing {
    fn from_claims(claims: &Value) -> Self {
        let held_back = &claims["maximum_resolution_reasons"];
        Self {
            signed_in: !claims["user_id"].is_null(),
            subscriber: claims["subscriber"].as_bool() == Some(true),
            turbo: claims["turbo"].as_bool() == Some(true),
            ads: claims["show_ads"].as_bool() != Some(false),
            ceiling: claims["maximum_resolution"].as_str().map(|name| {
                match name {
                    "HD" => "720p",
                    "FULL_HD" => "1080p",
                    "QUAD_HD" => "1440p",
                    "ULTRA_HD" => "2160p",
                    other => other,
                }
                .to_string()
            }),
            sign_in_lifts_ceiling: held_back.as_object().is_some_and(|reasons| {
                reasons
                    .values()
                    .flat_map(|why| why.as_array().into_iter().flatten())
                    .any(|why| why.as_str() == Some("AUTHZ_NOT_LOGGED_IN"))
            }),
        }
    }

    /// The statistics panel's line: "as a guest · advertisements · up to
    /// 1080p, more signed in".
    pub fn describe(&self) -> String {
        let mut parts = vec![
            if self.signed_in {
                "signed in"
            } else {
                "as a guest"
            }
            .to_string(),
        ];
        if self.subscriber {
            parts.push("subscriber".into());
        }
        if self.turbo {
            parts.push("Turbo".into());
        }
        parts.push(
            if self.ads {
                "advertisements"
            } else {
                "no advertisements"
            }
            .into(),
        );
        if let Some(ceiling) = &self.ceiling {
            parts.push(if self.sign_in_lifts_ceiling {
                format!("up to {ceiling}, more signed in")
            } else {
                format!("up to {ceiling}")
            });
        }
        parts.join(" · ")
    }
}

/// Whether the playback token in a signed playlist address is a signed-in
/// viewer's: its claims, the `token` parameter, name a user.
fn asked_signed_in(url: &str) -> bool {
    let Some((_, query)) = url.split_once('?') else {
        return false;
    };
    query
        .split('&')
        .find_map(|pair| pair.strip_prefix("token="))
        .and_then(|token| {
            percent_encoding::percent_decode_str(token)
                .decode_utf8()
                .ok()
        })
        .and_then(|token| serde_json::from_str::<Value>(&token).ok())
        .is_some_and(|claims| !claims["user_id"].is_null())
}

/// The side bar's query (#509), cut to what is read: each section's id, and
/// a live channel's broadcast. A followed channel that is not live comes as
/// a `User`, and is not asked about.
const FOLLOWED_QUERY: &str = r#"{"query":"{ sideNav(input: {recommendationContext: {platform: \"web\"}, followSortOrder: CCV}) { sections { edges { node { id content { edges { node { __typename ... on Stream { title viewersCount createdAt game { displayName } broadcaster { login displayName } } } } } } } } } }"}"#;

/// The side bar's followed-channels section.
const FOLLOWED_SECTION: &str = "provider-side-nav-followed-channels-1";

/// A device id for one ask, as the site makes one: 32 hex digits, random.
/// Nothing ties it to this machine, and none is kept.
fn device_id() -> String {
    use std::hash::{BuildHasher, Hasher};
    let half = || {
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u128(
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
        );
        hasher.finish()
    };
    format!("{:016x}{:016x}", half(), half())
}

/// A channel the viewer follows, live now (#509).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Followed {
    /// Its login, checked as an address's is: the channel opens by it.
    pub login: String,
    pub about: Broadcast,
}

impl Followed {
    /// The channel's address, as it is opened.
    pub fn address(&self) -> String {
        format!("https://twitch.tv/{}", self.login)
    }
}

/// The side bar's answer, read: the live channels of its followed section.
/// An answer with no section of the viewer's own — the popular channels a
/// guest gets — is said, not read as following nobody: it is what a
/// session or a device id Twitch stopped honouring looks like.
fn read_followed(status: u16, body: &str) -> Result<Vec<Followed>, TwitchError> {
    if let Some(refused) = session_refused(status, body) {
        return Err(refused);
    }
    let json: Value = serde_json::from_str(body)
        .map_err(|_| TwitchError::Unexpected(format!("HTTP {status}, and not JSON")))?;
    if let Some(message) = json.pointer("/errors/0/message").and_then(Value::as_str) {
        return Err(TwitchError::Api(message.to_string()));
    }
    // A server's failure is not the guest's side bar.
    if !(200..300).contains(&status) {
        return Err(TwitchError::Unexpected(format!("HTTP {status}")));
    }
    let sections: Vec<&Value> = json
        .pointer("/data/sideNav/sections/edges")
        .and_then(Value::as_array)
        .map(|edges| edges.iter().map(|edge| &edge["node"]).collect())
        .unwrap_or_default();
    // The viewer's side bar holds the followed section, offline channels
    // and all; a guest's does not, and with a device id it holds the
    // recommended one (checked 2026-12-14), which must not read as "no one
    // you follow is live".
    let Some(section) = sections.iter().find(|s| s["id"] == FOLLOWED_SECTION) else {
        return Err(TwitchError::Unexpected(
            "Twitch sent no list of the channels you follow, as it answers a guest".into(),
        ));
    };
    let text = |value: &Value| {
        value
            .as_str()
            .filter(|text| !text.is_empty())
            .map(str::to_string)
    };
    let mut live: Vec<Followed> = section["content"]["edges"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|edge| &edge["node"])
        .filter(|node| node["__typename"] == "Stream")
        .filter_map(|stream| {
            let broadcaster = &stream["broadcaster"];
            let Some(Target::Channel(login)) = broadcaster["login"].as_str().and_then(channel)
            else {
                return None;
            };
            Some(Followed {
                about: Broadcast {
                    title: text(&stream["title"]),
                    channel: text(&broadcaster["displayName"]).unwrap_or_else(|| login.clone()),
                    category: text(&stream["game"]["displayName"]),
                    viewers: stream["viewersCount"].as_u64(),
                    started: stream["createdAt"]
                        .as_str()
                        .and_then(parse_date_time)
                        .map(|ns| SystemTime::UNIX_EPOCH + Duration::from_nanos(ns)),
                },
                login,
            })
        })
        .collect();
    live.sort_by_key(|followed| std::cmp::Reverse(followed.about.viewers));
    Ok(live)
}

/// What a quality Twitch holds back is called: its `restricted_bitrates`
/// name the source `chunked`.
pub fn quality_name(name: &str) -> &str {
    if name == "chunked" { "Source" } else { name }
}

/// One of a clip's files (#504).
#[derive(Clone, PartialEq, Eq)]
pub struct ClipQuality {
    /// The picture's height: `1080`.
    pub height: u32,
    /// Frames per second, rounded: Twitch says `60.0058…`.
    pub frame_rate: Option<u32>,
    /// The file, signed. Carries the token: do not log it whole.
    pub url: String,
}

impl ClipQuality {
    /// What it is called, as a stream's variant is: `720p60`.
    pub fn name(&self) -> String {
        match self.frame_rate {
            Some(rate) => format!("{}p{rate}", self.height),
            None => format!("{}p", self.height),
        }
    }
}

impl fmt::Debug for ClipQuality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name())
    }
}

/// The file of a clip that `select` asks for — chosen as a stream's
/// variant is, by the same words: the best, the lowest, the best no taller
/// than a height, or one by name (`720p60`, or the bare `720` Twitch calls
/// it). A clip states no bandwidth, so a bandwidth is the best. `None`
/// only for a name the clip has no file by.
pub fn pick_clip_quality<'a>(
    qualities: &'a [ClipQuality],
    select: &VariantSelect,
) -> Option<&'a ClipQuality> {
    match select {
        VariantSelect::Best | VariantSelect::MaxBandwidth(_) => qualities.first(),
        VariantSelect::Lowest => qualities.last(),
        VariantSelect::MaxHeight(height) => qualities
            .iter()
            .find(|quality| quality.height <= *height)
            .or(qualities.last()),
        VariantSelect::Named(name) => qualities.iter().find(|quality| {
            quality.name().eq_ignore_ascii_case(name) || quality.height.to_string() == *name
        }),
    }
}

impl fmt::Debug for Resolved {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The query string is the credential.
        let shown = self.playlist_url.split('?').next().unwrap_or_default();
        f.debug_struct("Resolved")
            .field("playlist_url", &format_args!("{shown}?…"))
            .field("about", &self.about)
            .field("live", &self.live)
            .field("expires", &self.expires)
            .field("restricted_qualities", &self.restricted_qualities)
            .field("clip_qualities", &self.clip_qualities)
            .field("played_as_guest", &self.played_as_guest)
            .field("viewing", &self.viewing)
            .finish()
    }
}

/// What Twitch says about a broadcast or a recording, beside the token:
/// asked in the same request, so knowing it costs nothing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Broadcast {
    /// The broadcast's or the recording's title. `None` when the streamer
    /// gave it none.
    pub title: Option<String>,
    /// The channel's display name.
    pub channel: String,
    /// What is being streamed: Twitch's category, which its API calls the
    /// game.
    pub category: Option<String>,
    /// How many are watching: a live channel, as the token was issued.
    pub viewers: Option<u64>,
    /// When the broadcast began: a live channel.
    pub started: Option<SystemTime>,
}

impl Broadcast {
    /// What to call it: the title, or else the channel. `None` when Twitch
    /// gave neither.
    pub fn name(&self) -> Option<&str> {
        self.title
            .as_deref()
            .or(Some(self.channel.as_str()).filter(|channel| !channel.is_empty()))
    }
}

/// The viewer's Twitch session (#507): the `auth-token` cookie twitch.tv
/// sets at sign-in, which its own web player sends as `Authorization:
/// OAuth <token>`. A credential: `Debug` shows none of it.
#[derive(Clone, PartialEq, Eq)]
pub struct AuthToken(String);

impl AuthToken {
    /// `text`, if it could be a token: 1–100 ASCII letters and digits (one
    /// is 30 lower-case today). Checked because it goes into a header.
    pub fn new(text: &str) -> Option<Self> {
        let text = text.trim();
        ((1..=100).contains(&text.len()) && text.bytes().all(|b| b.is_ascii_alphanumeric()))
            .then(|| Self(text.to_string()))
    }

    /// The token itself, for the keyring.
    pub fn secret(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for AuthToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("AuthToken(…)")
    }
}

/// Who Twitch sees signed in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Viewer {
    /// The name in their address: `twitch.tv/<login>`.
    pub login: String,
    /// What they are called on the site.
    pub display_name: String,
}

/// Resolves Twitch addresses. Cheap to clone; clones share the HTTP client.
#[derive(Clone)]
pub struct Resolver {
    client: HttpClient,
    gql: String,
    usher: String,
    timeout: Duration,
    low_latency: bool,
    /// The viewer's session (#507), sent with every API request.
    token: Option<AuthToken>,
}

impl Resolver {
    /// A resolver that makes its requests through `client`.
    pub fn new(client: HttpClient) -> Self {
        Self {
            client,
            gql: GQL.to_string(),
            usher: USHER.to_string(),
            timeout: Duration::from_secs(10),
            low_latency: false,
            token: None,
        }
    }

    /// Ask as the signed-in viewer (#507): the playback token is then
    /// theirs, with what their account allows — a subscription's
    /// qualities, Turbo's or a subscription's freedom from advertisements.
    pub fn with_token(mut self, token: Option<AuthToken>) -> Self {
        self.token = token;
        self
    }

    /// Who Twitch sees with this resolver's sign-in.
    pub async fn viewer(&self) -> Result<Viewer, TwitchError> {
        let query = r#"{"query":"{ currentUser { login displayName } }"}"#;
        let (status, body) = self.ask(query.to_string(), self.token.as_ref()).await?;
        if let Some(refused) = session_refused(status, &body) {
            return Err(refused);
        }
        let json: Value = serde_json::from_str(&body)
            .map_err(|_| TwitchError::Unexpected(format!("HTTP {status}, and not JSON")))?;
        if let Some(message) = json.pointer("/errors/0/message").and_then(Value::as_str) {
            return Err(TwitchError::Api(message.to_string()));
        }
        // A server's failure answers no question about the viewer: "not
        // signed in" would send them to their browser for nothing.
        if !(200..300).contains(&status) {
            return Err(TwitchError::Unexpected(format!("HTTP {status}")));
        }
        let user = &json["data"]["currentUser"];
        if user.is_null() {
            return Err(TwitchError::NotSignedIn);
        }
        // One line of text, by the rule the settings keep a name by: a name
        // they would drop shows as signed in now and signed out after a
        // restart.
        let one_line = crate::settings::one_line;
        let login = user["login"]
            .as_str()
            .and_then(one_line)
            .ok_or_else(|| TwitchError::Unexpected("a viewer with no login".into()))?;
        let display_name = user["displayName"]
            .as_str()
            .and_then(one_line)
            .unwrap_or_else(|| login.clone());
        Ok(Viewer {
            login,
            display_name,
        })
    }

    /// The channels the signed-in viewer follows that are live now (#509),
    /// most watched first.
    ///
    /// The list is the site's own: the side bar's `sideNav` query, sent
    /// inline like every query here, and its followed-channels section. The
    /// site sends it by the hash of its text (a persisted query), which
    /// changes whenever the text does; the text itself is what that hash is
    /// of. Two things make the answer the viewer's rather than a guest's
    /// "Popular Channels" (observed 2026-12-13): the session, and an
    /// `X-Device-Id`, as the site sends one. Without the session the
    /// followed section is not there; without a device id no section but
    /// the popular one is. `currentUser { followedLiveUsers }` and `follows`
    /// answer "service error" to a web session, and Helix's
    /// `/streams/followed` wants a scope the web session's token lacks.
    pub async fn followed(&self) -> Result<Vec<Followed>, TwitchError> {
        let token = self.token.as_ref().ok_or(TwitchError::NotSignedIn)?;
        let (status, body) = self
            .ask_as(FOLLOWED_QUERY.to_string(), Some(token), Some(&device_id()))
            .await?;
        read_followed(status, &body)
    }

    /// POST `body` to the API, as `token` if there is one; the status and
    /// what came back.
    async fn ask(
        &self,
        body: String,
        token: Option<&AuthToken>,
    ) -> Result<(u16, String), TwitchError> {
        self.ask_as(body, token, None).await
    }

    /// [`ask`](Self::ask), from the device `device` names when it names one.
    async fn ask_as(
        &self,
        body: String,
        token: Option<&AuthToken>,
        device: Option<&str>,
    ) -> Result<(u16, String), TwitchError> {
        let mut request = self
            .client
            .post(&self.gql)
            .header("Client-ID", CLIENT_ID)
            .header("Content-Type", "text/plain;charset=UTF-8");
        if let Some(token) = token {
            request = request.header("Authorization", format!("OAuth {}", token.0));
        }
        if let Some(device) = device {
            request = request.header("X-Device-Id", device);
        }
        let response = request
            .body(body)
            .timeout(Some(self.timeout))
            // A refusal comes with a body that says why; read it.
            .accept_any_status()
            .send()
            .await
            .map_err(|e| TwitchError::Network(e.to_string()))?;
        let status = response.status();
        let body = response
            .text()
            .await
            .map_err(|e| TwitchError::Network(e.to_string()))?;
        Ok((status, body))
    }

    /// Ask for the low-latency playlist (#347): `fast_bread=true`, which is
    /// what makes the server name its upcoming segments
    /// (`#EXT-X-TWITCH-PREFETCH`) for `HlsSrc` to ask for early. It is the
    /// parameter the site's own player and streamlink send; without it a
    /// playlist lists finished segments only.
    pub fn low_latency(mut self, on: bool) -> Self {
        self.low_latency = on;
        self
    }

    /// Point it at other servers: the tests' own.
    #[cfg(test)]
    pub(crate) fn with_endpoints(
        mut self,
        gql: impl Into<String>,
        usher: impl Into<String>,
    ) -> Self {
        self.gql = gql.into();
        self.usher = usher.into();
        self
    }

    /// Ask for a playback token and build the playlist URL it unlocks —
    /// as the viewer when signed in, and as a guest when Twitch will not
    /// take the sign-in (said in [`Resolved::played_as_guest`]): an expired
    /// session, or an integrity check asked of signed-in viewers only, is no
    /// reason not to play what anyone may watch.
    pub async fn resolve(&self, target: &Target) -> Result<Resolved, TwitchError> {
        // Asked as a guest, a 401 refused no sign-in, and must not tell the
        // viewer to sign in again: it is Twitch's answer, in its words.
        let as_guest = |answer: Result<Token, TwitchError>| match answer {
            Err(TwitchError::SignInRefused(why)) => Err(TwitchError::Api(why)),
            answer => answer,
        };
        let (status, body) = self.ask(token_request(target), self.token.as_ref()).await?;
        let (token, played_as_guest) = match read_token_response(target, status, &body) {
            Err(why @ (TwitchError::SignInRefused(_) | TwitchError::IntegrityRequired))
                if self.token.is_some() =>
            {
                tracing::warn!("Twitch would not take the sign-in ({why}); asking as a guest");
                let (status, body) = self.ask(token_request(target), None).await?;
                (
                    as_guest(read_token_response(target, status, &body))?,
                    Some(why),
                )
            }
            answer if self.token.is_none() => (as_guest(answer)?, None),
            answer => (answer?, None),
        };
        let clip_qualities = signed_files(&token);
        let playlist_url = match target {
            Target::Clip(slug) => clip_qualities
                .first()
                .map(|best| best.url.clone())
                .ok_or_else(|| TwitchError::Unexpected(format!("no file for clip {slug}")))?,
            Target::Channel(_) | Target::Video(_) => {
                playlist_url(&self.usher, target, &token, nonce(), self.low_latency)
            }
        };
        Ok(Resolved {
            playlist_url,
            about: token.about,
            live: matches!(target, Target::Channel(_)),
            expires: token.expires,
            restricted_qualities: token.restricted_qualities,
            clip_qualities,
            played_as_guest,
            viewing: token.viewing,
        })
    }

    /// Why the playlist at `url` will not open, in Twitch's terms.
    ///
    /// For *after* `HlsSrc::open` has failed on a URL from
    /// [`resolve`](Self::resolve): it fetches the playlist once more and
    /// reads the refusal. `Ok` means the playlist answered — whatever went
    /// wrong was not Twitch saying no.
    pub async fn check(&self, target: &Target, url: &str) -> Result<(), TwitchError> {
        let response = self
            .client
            .get(url)
            .timeout(Some(self.timeout))
            .accept_any_status()
            .send()
            .await
            .map_err(|e| TwitchError::Network(e.to_string()))?;
        let status = response.status();
        if (200..300).contains(&status) {
            return Ok(());
        }
        let body = response.text().await.unwrap_or_default();
        Err(match playlist_error(target, status, &body) {
            // The playlist server says only "subscribers": who asked is the
            // token's to say — not the resolver's, whose sign-in may have
            // been refused and the playlist asked for as a guest.
            TwitchError::Restricted { reason, .. } => TwitchError::Restricted {
                reason,
                signed_in: asked_signed_in(url),
            },
            other => other,
        })
    }

    /// A hook for `HlsSrcConfig::with_url_refresher`: resolves `target`
    /// again when the playlist stops accepting the token it was opened
    /// with, so a long session does not end when the token does.
    pub fn refresher(&self, target: Target) -> UrlRefresher {
        let resolver = self.clone();
        std::sync::Arc::new(move || {
            let (resolver, target) = (resolver.clone(), target.clone());
            Box::pin(async move {
                resolver
                    .resolve(&target)
                    .await
                    .map(|resolved| resolved.playlist_url)
                    .map_err(|e| parallax::error::Error::Element(e.to_string()))
            })
        })
    }
}

/// A different number for every playlist request: the web player sends one,
/// and it keeps a cache from answering one viewer with another's playlist.
fn nonce() -> u32 {
    let since = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default();
    since.subsec_nanos() % 10_000_000
}

/// The body of the token request: one GraphQL document, as JSON.
///
/// `target`'s contents were validated by [`Target::parse`] — a login is
/// `[a-z0-9_]`, an id is digits — so they are written into the document
/// as they are.
fn token_request(target: &Target) -> String {
    let query = match target {
        Target::Channel(login) => format!(
            "{{ user(login: \"{login}\") {{ displayName stream {{ id title viewersCount \
             createdAt game {{ displayName }} }} }} \
             streamPlaybackAccessToken(channelName: \"{login}\", {PLAYER}) \
             {{ value signature }} }}"
        ),
        Target::Video(id) => format!(
            "{{ video(id: \"{id}\") {{ title owner {{ displayName }} game {{ displayName }} }} \
             videoPlaybackAccessToken(id: \"{id}\", {PLAYER}) {{ value signature }} }}"
        ),
        // A clip's token is a field of the clip, beside its files.
        Target::Clip(slug) => format!(
            "{{ clip(slug: \"{slug}\") {{ title broadcaster {{ displayName }} \
             game {{ displayName }} videoQualities {{ quality frameRate sourceURL }} \
             playbackAccessToken({PLAYER}) {{ value signature }} }} }}"
        ),
    };
    serde_json::json!({ "query": query }).to_string()
}

/// What the token request established.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Token {
    value: String,
    signature: String,
    about: Broadcast,
    expires: Option<SystemTime>,
    restricted_qualities: Vec<String>,
    /// A clip's files, best first, not yet signed.
    files: Vec<ClipQuality>,
    viewing: Option<Viewing>,
}

/// A session Twitch refused (#507), as `viewer` and the side bar read one:
/// a 401 whatever came with it — an edge's error page has no JSON to say so
/// in — in Twitch's words when it has some. An integrity demand is its own,
/// as `read_token_response` reads one: signing in again in the browser
/// cannot answer it.
fn session_refused(status: u16, body: &str) -> Option<TwitchError> {
    if status != 401 {
        return None;
    }
    let why = serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|json| json["message"].as_str().map(str::to_string))
        .unwrap_or_else(|| "HTTP 401".into());
    Some(if why.to_ascii_lowercase().contains("integrity") {
        TwitchError::IntegrityRequired
    } else {
        TwitchError::SignInRefused(why)
    })
}

/// Read the answer to [`token_request`].
fn read_token_response(target: &Target, status: u16, body: &str) -> Result<Token, TwitchError> {
    // A 401 is a refused sign-in whatever came with it — an edge's error
    // page has no JSON to say so in — unless it says it wants integrity.
    let refused = || TwitchError::SignInRefused(format!("HTTP {status}"));
    let Ok(json) = serde_json::from_str::<Value>(body) else {
        if status == 401 {
            return Err(refused());
        }
        return Err(TwitchError::Unexpected(format!(
            "HTTP {status}, and not JSON"
        )));
    };

    // An error is `{"errors": [{"message": …}]}` from GraphQL itself, or
    // `{"error": …, "message": …}` from in front of it.
    let message = json
        .pointer("/errors/0/message")
        .or_else(|| json.get("message").filter(|_| json.get("error").is_some()))
        .and_then(Value::as_str);
    if let Some(message) = message {
        return Err(if message.to_ascii_lowercase().contains("integrity") {
            TwitchError::IntegrityRequired
        } else if status == 401 {
            // `{"error":"Unauthorized","status":401,"message":"The
            // \"Authorization\" token is invalid."}` (checked 2026-12-13).
            TwitchError::SignInRefused(message.to_string())
        } else {
            TwitchError::Api(message.to_string())
        });
    }
    if status == 401 {
        return Err(refused());
    }
    // `{"data": null}` is the API answering nothing at all, not a channel
    // that does not exist: indexing a null says "null" to every question.
    let Some(data) = json.get("data").filter(|data| !data.is_null()) else {
        return Err(TwitchError::Unexpected(format!(
            "HTTP {status}, with no data"
        )));
    };

    // Text the streamer typed: kept as it is, but an empty or blank one is
    // no title.
    let text = |value: &Value| {
        value
            .as_str()
            .filter(|text| !text.trim().is_empty())
            .map(str::to_string)
    };
    let (subject, token, about) = match target {
        Target::Channel(login) => {
            let user = &data["user"];
            if user.is_null() {
                return Err(TwitchError::NoSuchChannel(login.clone()));
            }
            // Asked before the token is looked at: a channel that is off
            // air is still given one, and it unlocks nothing.
            let stream = &user["stream"];
            if stream.is_null() {
                return Err(TwitchError::Offline(login.clone()));
            }
            let about = Broadcast {
                title: text(&stream["title"]),
                channel: text(&user["displayName"]).unwrap_or_else(|| login.clone()),
                category: text(&stream["game"]["displayName"]),
                viewers: stream["viewersCount"].as_u64(),
                started: stream["createdAt"]
                    .as_str()
                    .and_then(parse_date_time)
                    .map(|ns| SystemTime::UNIX_EPOCH + Duration::from_nanos(ns)),
            };
            (login, &data["streamPlaybackAccessToken"], about)
        }
        Target::Video(id) => {
            let video = &data["video"];
            if video.is_null() {
                return Err(TwitchError::NoSuchVideo(id.clone()));
            }
            let about = Broadcast {
                title: text(&video["title"]),
                channel: text(&video["owner"]["displayName"]).unwrap_or_default(),
                category: text(&video["game"]["displayName"]),
                viewers: None,
                started: None,
            };
            (id, &data["videoPlaybackAccessToken"], about)
        }
        Target::Clip(slug) => {
            let clip = &data["clip"];
            if clip.is_null() {
                return Err(TwitchError::NoSuchClip(slug.clone()));
            }
            let about = Broadcast {
                title: text(&clip["title"]),
                channel: text(&clip["broadcaster"]["displayName"]).unwrap_or_default(),
                category: text(&clip["game"]["displayName"]),
                viewers: None,
                started: None,
            };
            (slug, &clip["playbackAccessToken"], about)
        }
    };
    let (Some(value), Some(signature)) = (token["value"].as_str(), token["signature"].as_str())
    else {
        return Err(TwitchError::Unexpected(format!(
            "no playback token for {subject}"
        )));
    };

    // The token is itself JSON, and says who may watch.
    let claims: Value = serde_json::from_str(value)
        .map_err(|_| TwitchError::Unexpected("a token that is not JSON".into()))?;
    if let Some(reason) = claims["geoblock_reason"].as_str().filter(|r| !r.is_empty()) {
        return Err(TwitchError::GeoBlocked(reason.to_string()));
    }
    if claims["authorization"]["forbidden"].as_bool() == Some(true) {
        let reason = claims["authorization"]["reason"]
            .as_str()
            .filter(|r| !r.is_empty())
            .unwrap_or("not authorised");
        return Err(TwitchError::Restricted {
            reason: reason.to_string(),
            signed_in: !claims["user_id"].is_null(),
        });
    }
    if claims["private"]["allowed_to_view"].as_bool() == Some(false) {
        return Err(TwitchError::Restricted {
            reason: "a private stream".into(),
            signed_in: !claims["user_id"].is_null(),
        });
    }

    Ok(Token {
        value: value.to_string(),
        signature: signature.to_string(),
        about,
        expires: claims["expires"]
            .as_u64()
            .map(|at| SystemTime::UNIX_EPOCH + Duration::from_secs(at)),
        files: clip_files(&data["clip"]["videoQualities"]),
        viewing: (!matches!(target, Target::Clip(_))).then(|| Viewing::from_claims(&claims)),
        restricted_qualities: claims["chansub"]["restricted_bitrates"]
            .as_array()
            .map(|list| {
                list.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default(),
    })
}

/// A clip's `videoQualities`, best first: tallest, then fastest. A file
/// that is not https, or states no height, is not offered.
fn clip_files(list: &Value) -> Vec<ClipQuality> {
    let mut files: Vec<ClipQuality> = list
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|quality| {
            let url = quality["sourceURL"].as_str()?;
            if !url.starts_with("https://") {
                return None;
            }
            Some(ClipQuality {
                height: quality["quality"].as_str()?.parse().ok()?,
                frame_rate: quality["frameRate"]
                    .as_f64()
                    .filter(|rate| rate.is_finite() && *rate > 0.0)
                    .map(|rate| rate.round() as u32),
                url: url.to_string(),
            })
        })
        .collect();
    files.sort_by_key(|file| std::cmp::Reverse((file.height, file.frame_rate)));
    files
}

/// A clip's files with the token on, as the web player fetches them.
fn signed_files(token: &Token) -> Vec<ClipQuality> {
    let escape = |text: &str| utf8_percent_encode(text, NON_ALPHANUMERIC).to_string();
    token
        .files
        .iter()
        .map(|file| ClipQuality {
            url: format!(
                "{}{}sig={}&token={}",
                file.url,
                if file.url.contains('?') { '&' } else { '?' },
                escape(&token.signature),
                escape(&token.value),
            ),
            ..file.clone()
        })
        .collect()
}

/// The playlist URL a token unlocks.
fn playlist_url(
    usher: &str,
    target: &Target,
    token: &Token,
    nonce: u32,
    low_latency: bool,
) -> String {
    let path = match target {
        Target::Channel(login) => format!("api/channel/hls/{login}.m3u8"),
        Target::Video(id) => format!("vod/{id}.m3u8"),
        // Never asked: a clip is files, which `signed_files` signs.
        Target::Clip(slug) => format!("clip/{slug}"),
    };
    let escape = |text: &str| utf8_percent_encode(text, NON_ALPHANUMERIC).to_string();
    // Only a live channel has segments still to come.
    let fast = match target {
        Target::Channel(_) if low_latency => "&fast_bread=true",
        _ => "",
    };
    format!(
        "{usher}/{path}?allow_source=true&allow_audio_only=true&platform=web&player=twitchweb\
         &playlist_include_framerate=true&supported_codecs=h264{fast}&p={nonce}&sig={}&token={}",
        escape(&token.signature),
        escape(&token.value),
    )
}

/// What a refusal from the playlist server means.
///
/// Its errors are a JSON array of one object: `[{"error": "Can not find
/// channel"}]` with a 404, `[{"error": …, "error_code": …}]` with a 403.
fn playlist_error(target: &Target, status: u16, body: &str) -> TwitchError {
    let detail: Value = serde_json::from_str(body).unwrap_or(Value::Null);
    let code = detail[0]["error_code"].as_str().unwrap_or_default();
    let said = detail[0]["error"].as_str().unwrap_or_default();
    match (status, target) {
        // "Can not find channel": there is no stream to make a playlist of.
        (404, Target::Channel(login)) => TwitchError::Offline(login.clone()),
        (404, Target::Video(id)) => TwitchError::NoSuchVideo(id.clone()),
        (404, Target::Clip(slug)) => TwitchError::NoSuchClip(slug.clone()),
        (403, _) if code.starts_with("nauth_") => TwitchError::TokenRejected,
        (403, _) if code.contains("geoblock") => TwitchError::GeoBlocked(said.to_string()),
        (403, _)
            if matches!(
                code,
                "vod_manifest_restricted" | "unauthorized_entitlements"
            ) =>
        {
            TwitchError::Restricted {
                reason: "subscribers only".into(),
                signed_in: false,
            }
        }
        _ if !said.is_empty() => TwitchError::Api(format!("{said} (HTTP {status})")),
        _ => TwitchError::Unexpected(format!("the playlist server answered HTTP {status}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    // The responses below are Twitch's own, recorded on 2026-11-30 (the
    // broadcast's title, category, viewers and start on 2026-12-13, when
    // the query first asked for them) and then scrubbed: the viewer's
    // address, the device and user ids and the signatures are
    // placeholders, and nothing else was changed. Where a response could
    // not be provoked from here — a geo-block, an integrity challenge —
    // the test says it is built from the shape streamlink and yt-dlp
    // parse, not recorded.

    fn channel_target() -> Target {
        Target::Channel("pgl".into())
    }

    /// The claims of a live channel's token.
    fn live_claims() -> Value {
        json!({
            "adblock": false,
            "authorization": {"forbidden": false, "reason": ""},
            "blackout_enabled": false,
            "channel": "pgl",
            "channel_id": 21681549,
            "chansub": {"restricted_bitrates": [], "view_until": 1924905600},
            "ci_gb": false,
            "geoblock_reason": "",
            "device_id": "0000000000000000",
            "expires": 1796038625,
            "extended_history_allowed": false,
            "game": "",
            "hide_ads": false,
            "https_required": true,
            "mature": false,
            "partner": false,
            "platform": "web",
            "player_type": "site",
            "private": {"allowed_to_view": true},
            "privileged": false,
            "role": "",
            "server_ads": true,
            "show_ads": true,
            "subscriber": false,
            "turbo": false,
            "user_id": null,
            "user_ip": "203.0.113.7",
            "version": 3,
            "maximum_resolution": "FULL_HD",
            // What a guest's token said on 2026-12-13 (#508).
            "maximum_resolution_reasons": {
                "QUAD_HD": ["AUTHZ_NOT_LOGGED_IN"],
                "ULTRA_HD": ["AUTHZ_NOT_LOGGED_IN"],
            },
            "maximum_video_bitrate_kbps": 12500
        })
    }

    /// The side bar's answer (#509): its followed section's live channels,
    /// most watched first; a followed channel that is not live, or with a
    /// login that is not one, left out; following nobody live is an empty
    /// list, and a guest's answer an error. The shape is what Twitch
    /// answered on 2026-12-13, with the viewer's channels replaced.
    #[test]
    fn the_side_bar_says_who_is_live() {
        let section =
            |id: &str, nodes: Value| json!({"node": {"id": id, "content": {"edges": nodes}}});
        let stream = |login: &str, name: &str, viewers: u64| {
            json!({"node": {
                "__typename": "Stream",
                "title": format!("{name} live"),
                "viewersCount": viewers,
                "createdAt": "2026-12-13T05:24:47Z",
                "game": {"displayName": "Just Chatting"},
                "broadcaster": {"login": login, "displayName": name},
            }})
        };
        let answer = |sections: Vec<Value>| {
            json!({"data": {"sideNav": {"sections": {"edges": sections}}}}).to_string()
        };
        let body = answer(vec![
            section(
                FOLLOWED_SECTION,
                json!([
                    stream("smaller", "Smaller", 120),
                    {"node": {"__typename": "User", "login": "asleep"}},
                    stream("bigger", "Bigger", 9000),
                    stream("not a login", "Odd", 5),
                ]),
            ),
            section(
                "provider-side-nav-recommended-streams-1",
                json!([stream("other", "Other", 1)]),
            ),
        ]);
        let live = read_followed(200, &body).unwrap();
        let logins: Vec<&str> = live.iter().map(|f| f.login.as_str()).collect();
        assert_eq!(logins, ["bigger", "smaller"]);
        assert_eq!(live[0].address(), "https://twitch.tv/bigger");
        assert_eq!(live[0].about.title.as_deref(), Some("Bigger live"));
        assert_eq!(live[0].about.category.as_deref(), Some("Just Chatting"));
        assert_eq!(live[0].about.viewers, Some(9000));
        assert!(live[0].about.started.is_some());

        // Following nobody who is live: the section is all `User`s.
        let nobody = answer(vec![section(
            FOLLOWED_SECTION,
            json!([{"node": {"__typename": "User", "login": "asleep"}}]),
        )]);
        assert_eq!(read_followed(200, &nobody), Ok(Vec::new()));

        // What a guest gets is not "following nobody". Asked anonymously on
        // 2026-12-14: one section with no id, or, with a device id, the
        // recommended streams alone.
        for guest in ["", "provider-side-nav-recommended-streams-1"] {
            let guest = answer(vec![section(
                guest,
                json!([stream("popular", "Popular", 50000)]),
            )]);
            assert!(matches!(
                read_followed(200, &guest),
                Err(TwitchError::Unexpected(_))
            ));
        }
        let refused = r#"{"error":"Unauthorized","status":401,"message":"The \"Authorization\" token is invalid."}"#;
        assert!(matches!(
            read_followed(401, refused),
            Err(TwitchError::SignInRefused(_))
        ));
        assert!(matches!(
            read_followed(200, r#"{"errors":[{"message":"service error"}]}"#),
            Err(TwitchError::Api(_))
        ));
        // A 401 is a refused session whatever its body; a server's failure
        // is no guest's side bar.
        assert_eq!(
            read_followed(401, "<html>Unauthorized</html>"),
            Err(TwitchError::SignInRefused("HTTP 401".into()))
        );
        assert_eq!(
            read_followed(
                401,
                r#"{"error":"Unauthorized","status":401,"message":"Client-Integrity token is missing"}"#
            ),
            Err(TwitchError::IntegrityRequired)
        );
        assert_eq!(
            read_followed(503, "{}"),
            Err(TwitchError::Unexpected("HTTP 503".into()))
        );

        let id = device_id();
        assert_eq!(id.len(), 32);
        assert!(id.bytes().all(|b| b.is_ascii_hexdigit()));
    }

    /// Who asked for a refused playlist is read off its address's token.
    #[test]
    fn a_playlist_address_says_whose_token_it_carries() {
        let address = |claims: &Value| {
            format!(
                "https://usher.ttvnw.net/vod/1.m3u8?sig={SIGNATURE}&token={}",
                utf8_percent_encode(&claims.to_string(), NON_ALPHANUMERIC)
            )
        };
        let mut claims = live_claims();
        assert!(!asked_signed_in(&address(&claims)));
        claims["user_id"] = json!(12345);
        assert!(asked_signed_in(&address(&claims)));
        assert!(!asked_signed_in("https://usher.ttvnw.net/vod/1.m3u8"));
        assert!(!asked_signed_in(
            "https://usher.ttvnw.net/vod/1.m3u8?token=%7B"
        ));
    }

    /// How Twitch sees the viewer, from the claims (#508): a guest with
    /// advertisements, held at 1080p for not being signed in; signed in,
    /// the same stream to 2160p (both as observed 2026-12-13); a
    /// subscriber with no advertisements.
    #[test]
    fn the_token_says_how_twitch_sees_the_viewer() {
        let guest = Viewing::from_claims(&live_claims());
        assert_eq!(
            guest,
            Viewing {
                signed_in: false,
                subscriber: false,
                turbo: false,
                ads: true,
                ceiling: Some("1080p".into()),
                sign_in_lifts_ceiling: true,
            }
        );
        assert_eq!(
            guest.describe(),
            "as a guest · advertisements · up to 1080p, more signed in"
        );

        let mut signed = live_claims();
        signed["user_id"] = json!(12345);
        signed["maximum_resolution"] = json!("ULTRA_HD");
        signed["maximum_resolution_reasons"] = json!({});
        assert_eq!(
            Viewing::from_claims(&signed).describe(),
            "signed in · advertisements · up to 2160p"
        );

        signed["subscriber"] = json!(true);
        signed["show_ads"] = json!(false);
        signed["hide_ads"] = json!(true);
        assert_eq!(
            Viewing::from_claims(&signed).describe(),
            "signed in · subscriber · no advertisements · up to 2160p"
        );

        // A resolution name not known here is shown as Twitch says it.
        signed["maximum_resolution"] = json!("EIGHT_K");
        assert_eq!(
            Viewing::from_claims(&signed).ceiling.as_deref(),
            Some("EIGHT_K")
        );
    }

    const SIGNATURE: &str = "0123456789abcdef0123456789abcdef01234567";

    /// The answer for a live channel, around `claims`.
    fn live_response(claims: &Value) -> String {
        json!({
            "data": {
                "user": {
                    "displayName": "PGL",
                    "stream": {
                        "id": "316468360170",
                        "title": "Natus Vincere vs. FURIA - PGL Major Singapore 2026 - Grand Final",
                        "viewersCount": 73484,
                        "createdAt": "2026-12-13T05:24:47Z",
                        "game": {"displayName": "Counter-Strike"}
                    }
                },
                "streamPlaybackAccessToken": {"value": claims.to_string(), "signature": SIGNATURE}
            },
            "extensions": {"durationMilliseconds": 32, "requestID": "01M8P2R4H9M0JR9M89RF4P5AA1"}
        })
        .to_string()
    }

    #[test]
    fn addresses_people_paste_are_understood() {
        let channel = |login: &str| Some(Target::Channel(login.into()));
        let video = |id: &str| Some(Target::Video(id.into()));

        assert_eq!(Target::parse("https://www.twitch.tv/pgl"), channel("pgl"));
        assert_eq!(Target::parse("twitch.tv/pgl"), channel("pgl"));
        assert_eq!(Target::parse("  https://twitch.tv/PGL/  "), channel("pgl"));
        assert_eq!(
            Target::parse("http://m.twitch.tv/some_one?tt_medium=x"),
            channel("some_one")
        );
        assert_eq!(Target::parse("https://go.twitch.tv/a1#chat"), channel("a1"));
        assert_eq!(
            Target::parse("https://player.twitch.tv/?channel=pgl&parent=x"),
            channel("pgl")
        );
        // A fragment after the query is not part of the last value.
        assert_eq!(
            Target::parse("https://player.twitch.tv/?channel=pgl#chat"),
            channel("pgl")
        );

        assert_eq!(
            Target::parse("https://www.twitch.tv/videos/2945038398"),
            video("2945038398")
        );
        assert_eq!(
            Target::parse("twitch.tv/videos/2945038398?t=1h2m"),
            video("2945038398")
        );
        assert_eq!(
            Target::parse("https://www.twitch.tv/pgl/video/2945038398"),
            video("2945038398")
        );
        assert_eq!(
            Target::parse("https://www.twitch.tv/pgl/v/2945038398"),
            video("2945038398")
        );
        assert_eq!(
            Target::parse("https://player.twitch.tv/?video=v2945038398"),
            video("2945038398")
        );

        // A clip (#504): its slug is case-sensitive, and kept so.
        let clip = |slug: &str| Some(Target::Clip(slug.into()));
        let slug = "HomelyIgnorantCheeseDatSheffy-ZX6janH_sOWEtThP";
        for address in [
            format!("https://clips.twitch.tv/{slug}"),
            format!("clips.twitch.tv/{slug}?tt_medium=x"),
            format!("https://www.twitch.tv/pgl/clip/{slug}"),
            format!("twitch.tv/pgl/clip/{slug}?filter=clips&range=7d"),
            format!("https://m.twitch.tv/clip/{slug}"),
            format!("https://www.twitch.tv/pgl/clip/{slug}/"),
            format!("https://clips.twitch.tv/{slug}/"),
        ] {
            assert_eq!(Target::parse(&address), clip(slug), "{address}");
        }
        assert_eq!(
            Target::Clip(slug.into()).address(),
            format!("clips.twitch.tv/{slug}")
        );

        // Not a stream, not Twitch, or not something to put in a query.
        for other in [
            "https://www.twitch.tv/",
            "https://www.twitch.tv/directory",
            "https://www.twitch.tv/directory/game/Chess",
            "https://www.twitch.tv/videos",
            "https://www.twitch.tv/videos/abc",
            "https://www.twitch.tv/pgl/clip",
            "https://clips.twitch.tv/",
            "https://clips.twitch.tv/Some/Thing",
            "https://www.twitch.tv/pgl/clip/HomelyIgnorantCheese/more",
            "https://www.twitch.tv/pgl/video/2945038398/more",
            "https://clips.twitch.tv/a\")%20{%20evil",
            "https://www.twitch.tv/pgl/clip/has%20space",
            "https://www.twitch.tv/pgl/about",
            "https://nottwitch.tv/pgl",
            "https://twitch.tv.example.com/pgl",
            "https://example.com/twitch.tv/pgl",
            "https://www.twitch.tv/a\")%20{%20evil",
            "https://www.twitch.tv/name-with-dash",
            "https://www.twitch.tv/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "/home/user/twitch.tv",
            "",
        ] {
            assert_eq!(Target::parse(other), None, "{other:?}");
        }

        assert_eq!(channel("pgl").unwrap().address(), "twitch.tv/pgl");
        assert_eq!(video("42").unwrap().address(), "twitch.tv/videos/42");
    }

    #[test]
    fn the_token_request_is_one_document_naming_the_target() {
        let body: Value = serde_json::from_str(&token_request(&channel_target())).unwrap();
        let query = body["query"].as_str().unwrap();
        assert!(query.contains(r#"user(login: "pgl")"#), "{query}");
        assert!(query.contains(r#"streamPlaybackAccessToken(channelName: "pgl""#));
        assert!(query.contains(r#"playerType: "site""#));
        assert!(query.contains("value signature"));
        // What is on: asked in the same request, which costs nothing.
        assert!(query.contains("stream { id title viewersCount createdAt game { displayName } }"));

        let body: Value =
            serde_json::from_str(&token_request(&Target::Video("2945038398".into()))).unwrap();
        let query = body["query"].as_str().unwrap();
        assert!(query.contains(r#"video(id: "2945038398")"#), "{query}");
        assert!(query.contains(r#"videoPlaybackAccessToken(id: "2945038398""#));

        let body: Value =
            serde_json::from_str(&token_request(&Target::Clip("Some-Clip_1".into()))).unwrap();
        let query = body["query"].as_str().unwrap();
        assert!(query.contains(r#"clip(slug: "Some-Clip_1")"#), "{query}");
        assert!(query.contains("videoQualities { quality frameRate sourceURL }"));
        assert!(query.contains(r#"playbackAccessToken(params: {platform: "web""#));
    }

    /// A clip's answer (#504), recorded on 2026-12-13 for `pgl`'s clip
    /// "device noscope collateral" and scrubbed as the others are: the
    /// device and user ids and the signature are placeholders, and the
    /// file addresses keep their shape with a placeholder id.
    fn clip_response() -> String {
        let claims = json!({
            "authorization": {"forbidden": false, "reason": ""},
            "clip_slug": "HomelyIgnorantCheeseDatSheffy-ZX6janH_sOWEtThP",
            "device_id": "0000000000000000",
            "expires": 1797235249,
            "user_id": null,
            "version": 3
        });
        let file = |height: u32| {
            format!(
                "https://d1ndex63qxojbr.cloudfront.net/nauth/00000000-0000-0000-0000-000000000000/landscape/h264/{height}/index.mp4"
            )
        };
        json!({
            "data": {"clip": {
                "title": "device noscope collateral",
                "broadcaster": {"displayName": "PGL"},
                "game": {"displayName": "Counter-Strike"},
                // Twitch's order, and its frame rates, as they came.
                "videoQualities": [
                    {"quality": "1080", "frameRate": 60, "sourceURL": file(1080)},
                    {"quality": "720", "frameRate": 60.00586700439453, "sourceURL": file(720)},
                    {"quality": "480", "frameRate": 30.002933502197266, "sourceURL": file(480)},
                    {"quality": "360", "frameRate": 30.002933502197266, "sourceURL": file(360)}
                ],
                "playbackAccessToken": {"value": claims.to_string(), "signature": SIGNATURE}
            }},
            "extensions": {"durationMilliseconds": 80, "requestID": "01M9QMDVN6MR0X5BAWZXEJA52E"}
        })
        .to_string()
    }

    #[test]
    fn a_clip_resolves_to_its_files_signed() {
        let target = Target::Clip("HomelyIgnorantCheeseDatSheffy-ZX6janH_sOWEtThP".into());
        let token = read_token_response(&target, 200, &clip_response()).expect("a token");
        assert_eq!(
            token.about.title.as_deref(),
            Some("device noscope collateral")
        );
        // Its claims say nothing of ads or a subscription (#508).
        assert!(token.viewing.is_none());
        assert_eq!(token.about.channel, "PGL");
        assert_eq!(token.about.category.as_deref(), Some("Counter-Strike"));

        let files = signed_files(&token);
        let names: Vec<String> = files.iter().map(ClipQuality::name).collect();
        assert_eq!(names, ["1080p60", "720p60", "480p30", "360p30"]);
        let best = &files[0];
        let (path, query) = best.url.split_once('?').unwrap();
        assert!(path.ends_with("/h264/1080/index.mp4"), "{path}");
        assert!(
            query.starts_with(&format!("sig={SIGNATURE}&token=%7B")),
            "{query}"
        );
        // The token is the credential, and stays out of what is printed.
        assert_eq!(format!("{best:?}"), "1080p60");
    }

    #[test]
    fn a_deleted_clip_says_so() {
        let target = Target::Clip("Gone-abc".into());
        assert_eq!(
            read_token_response(&target, 200, r#"{"data":{"clip":null}}"#),
            Err(TwitchError::NoSuchClip("Gone-abc".into()))
        );
        assert!(
            TwitchError::NoSuchClip("Gone-abc".into())
                .to_string()
                .contains("no clip Gone-abc")
        );
    }

    #[test]
    fn a_clips_file_is_chosen_by_the_words_a_variant_is() {
        let file = |height, frame_rate| ClipQuality {
            height,
            frame_rate,
            url: String::new(),
        };
        // Best first, as `clip_files` leaves them.
        let files = [
            file(1080, Some(60)),
            file(720, Some(60)),
            file(720, Some(30)),
            file(360, None),
        ];
        let pick = |text: &str| {
            let select: VariantSelect = text.parse().unwrap();
            pick_clip_quality(&files, &select).map(ClipQuality::name)
        };
        assert_eq!(pick("best").as_deref(), Some("1080p60"));
        assert_eq!(pick("lowest").as_deref(), Some("360p"));
        assert_eq!(pick("720").as_deref(), Some("720p60"));
        assert_eq!(pick("480p").as_deref(), Some("360p"));
        assert_eq!(pick("100").as_deref(), Some("360p"), "else the smallest");
        assert_eq!(
            pick("3000k").as_deref(),
            Some("1080p60"),
            "no bandwidth to go by"
        );
        assert_eq!(pick("720p30").as_deref(), Some("720p30"));
        assert_eq!(pick("900p99"), None);

        // Twitch's list, sorted: tallest, then fastest; a file that is not
        // https, or names no height, is not offered.
        let listed = json!([
            {"quality": "720", "frameRate": 30.0, "sourceURL": "https://a/720-30.mp4"},
            {"quality": "1080", "frameRate": 60.0, "sourceURL": "https://a/1080.mp4"},
            {"quality": "720", "frameRate": 60.0, "sourceURL": "https://a/720-60.mp4"},
            {"quality": "480", "frameRate": 30.0, "sourceURL": "http://a/480.mp4"},
            {"quality": "source", "frameRate": 30.0, "sourceURL": "https://a/x.mp4"}
        ]);
        let names: Vec<String> = clip_files(&listed).iter().map(ClipQuality::name).collect();
        assert_eq!(names, ["1080p60", "720p60", "720p30"]);
    }

    #[test]
    fn a_broadcast_with_no_title_is_named_by_its_channel() {
        let body = live_response(&live_claims()).replace(
            "Natus Vincere vs. FURIA - PGL Major Singapore 2026 - Grand Final",
            "  ",
        );
        let token = read_token_response(&channel_target(), 200, &body).expect("a token");
        assert_eq!(token.about.title, None);
        assert_eq!(token.about.name(), Some("PGL"));
        // A recording with neither has no name, not an empty one.
        let nameless = Broadcast::default();
        assert_eq!(nameless.name(), None);
    }

    #[test]
    fn a_live_channel_resolves_to_its_playlist() {
        let token = read_token_response(&channel_target(), 200, &live_response(&live_claims()))
            .expect("a token");
        assert_eq!(token.signature, SIGNATURE);
        assert_eq!(
            token.about,
            Broadcast {
                title: Some(
                    "Natus Vincere vs. FURIA - PGL Major Singapore 2026 - Grand Final".into()
                ),
                channel: "PGL".into(),
                category: Some("Counter-Strike".into()),
                viewers: Some(73484),
                // 2026-12-13T05:24:47Z
                started: Some(SystemTime::UNIX_EPOCH + Duration::from_secs(1_797_139_487)),
            }
        );
        assert_eq!(
            token.expires,
            Some(SystemTime::UNIX_EPOCH + Duration::from_secs(1796038625))
        );
        assert!(token.restricted_qualities.is_empty());

        let url = playlist_url(USHER, &channel_target(), &token, 1234567, false);
        let (path, query) = url.split_once('?').unwrap();
        assert_eq!(path, "https://usher.ttvnw.net/api/channel/hls/pgl.m3u8");
        let params: Vec<(&str, &str)> =
            query.split('&').filter_map(|p| p.split_once('=')).collect();
        let get = |name: &str| params.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
        assert_eq!(get("sig"), Some(SIGNATURE));
        assert_eq!(get("supported_codecs"), Some("h264"));
        assert_eq!(get("fast_bread"), None, "not unless asked");
        // Asked: the parameter that makes the playlist name what is coming.
        let fast = playlist_url(USHER, &channel_target(), &token, 1234567, true);
        assert!(
            fast.contains("&fast_bread=true&"),
            "{}",
            fast.split("&sig=").next().unwrap()
        );
        assert_eq!(get("allow_source"), Some("true"));
        assert_eq!(get("p"), Some("1234567"));
        // The token is JSON, and arrives as the JSON it was.
        let sent = percent_encoding::percent_decode_str(get("token").unwrap())
            .decode_utf8()
            .unwrap();
        assert_eq!(serde_json::from_str::<Value>(&sent).unwrap(), live_claims());
        assert!(!get("token").unwrap().contains(['{', '"', '&', '=']));
    }

    /// Recorded: a channel that exists and is off air is still given a
    /// token. The token unlocks a 404; the answer is in `stream`.
    #[test]
    fn an_offline_channel_is_called_offline() {
        let login = Target::Channel("twitchpresents".into());
        let body = json!({
            "data": {
                "user": {"displayName": "TwitchPresents", "stream": null},
                "streamPlaybackAccessToken": {"value": live_claims().to_string(), "signature": SIGNATURE}
            }
        })
        .to_string();
        assert_eq!(
            read_token_response(&login, 200, &body),
            Err(TwitchError::Offline("twitchpresents".into()))
        );
        // And the playlist server's own word for it, also recorded.
        assert_eq!(
            playlist_error(&login, 404, r#"[{"error":"Can not find channel"}]"#),
            TwitchError::Offline("twitchpresents".into())
        );
    }

    /// Recorded: no such login.
    #[test]
    fn a_channel_that_does_not_exist_is_called_that() {
        let nobody = Target::Channel("thischanneldoesnotexist_zz9".into());
        let body = r#"{"data":{"user":null,"streamPlaybackAccessToken":null},"extensions":{"durationMilliseconds":33,"requestID":"01M8P2RE28JMXV2S1XBVQMD5TS"}}"#;
        assert_eq!(
            read_token_response(&nobody, 200, body),
            Err(TwitchError::NoSuchChannel(
                "thischanneldoesnotexist_zz9".into()
            ))
        );
    }

    /// Recorded: a recording, and an id that names none.
    #[test]
    fn a_recording_resolves_and_a_missing_one_is_named() {
        let video = Target::Video("2945038398".into());
        let claims = json!({
            "authorization": {"forbidden": false, "reason": ""},
            "chansub": {"restricted_bitrates": []},
            "device_id": "0000000000000000",
            "expires": 1796110525,
            "https_required": true,
            "privileged": false,
            "user_id": null,
            "version": 3,
            "vod_id": 2945038398u64,
            "maximum_resolution": "FULL_HD",
            "channel_name": "pgl",
            "is_dvr": true
        });
        let body = json!({
            "data": {
                "video": {
                    "title": "[A] PGL Major Singapore 2026 - Stage 2 - Day 2",
                    "owner": {"displayName": "PGL"},
                    "game": {"displayName": "Counter-Strike"}
                },
                "videoPlaybackAccessToken": {"value": claims.to_string(), "signature": SIGNATURE}
            }
        })
        .to_string();
        let token = read_token_response(&video, 200, &body).unwrap();
        assert_eq!(
            token.about.title.as_deref(),
            Some("[A] PGL Major Singapore 2026 - Stage 2 - Day 2")
        );
        assert_eq!(token.about.channel, "PGL");
        assert_eq!(token.about.category.as_deref(), Some("Counter-Strike"));
        assert_eq!(token.about.viewers, None);
        let url = playlist_url(USHER, &video, &token, 1, true);
        assert!(
            url.starts_with("https://usher.ttvnw.net/vod/2945038398.m3u8?"),
            "{url}"
        );
        // A recording has no segments still to come, however it is asked.
        assert!(!url.contains("fast_bread"));

        let missing = Target::Video("1".into());
        let body = r#"{"data":{"video":null,"videoPlaybackAccessToken":null},"extensions":{"durationMilliseconds":23,"requestID":"01M8P3T2EAD7KSA5SK53HPXDBB"}}"#;
        assert_eq!(
            read_token_response(&missing, 200, body),
            Err(TwitchError::NoSuchVideo("1".into()))
        );
        assert_eq!(
            playlist_error(&missing, 404, "[]"),
            TwitchError::NoSuchVideo("1".into())
        );
    }

    /// Not recorded — these cannot be provoked from here. The token's
    /// fields are the recorded ones with the restriction set; the field
    /// names are what streamlink and yt-dlp read.
    #[test]
    fn a_token_that_says_no_is_believed() {
        let mut blocked = live_claims();
        blocked["geoblock_reason"] = json!("content_not_available_in_region");
        assert_eq!(
            read_token_response(&channel_target(), 200, &live_response(&blocked)),
            Err(TwitchError::GeoBlocked(
                "content_not_available_in_region".into()
            ))
        );

        let mut forbidden = live_claims();
        forbidden["authorization"] = json!({"forbidden": true, "reason": "SUBSCRIBER_ONLY"});
        assert_eq!(
            read_token_response(&channel_target(), 200, &live_response(&forbidden)),
            Err(TwitchError::Restricted {
                reason: "SUBSCRIBER_ONLY".into(),
                signed_in: false,
            })
        );
        // Signed in, the same refusal is said as the account's (#508).
        forbidden["user_id"] = json!(12345);
        assert_eq!(
            read_token_response(&channel_target(), 200, &live_response(&forbidden)),
            Err(TwitchError::Restricted {
                reason: "SUBSCRIBER_ONLY".into(),
                signed_in: true,
            })
        );

        let mut private = live_claims();
        private["private"] = json!({"allowed_to_view": false});
        assert!(matches!(
            read_token_response(&channel_target(), 200, &live_response(&private)),
            Err(TwitchError::Restricted { .. })
        ));

        // A stream that may be watched, with qualities that may not.
        let mut partly = live_claims();
        partly["chansub"]["restricted_bitrates"] = json!(["chunked", "720p60"]);
        let token = read_token_response(&channel_target(), 200, &live_response(&partly)).unwrap();
        assert_eq!(token.restricted_qualities, ["chunked", "720p60"]);
    }

    /// The API's own errors. The first shape is recorded (a query it does
    /// not know); the integrity ones are built from what streamlink
    /// handles, since the challenge cannot be provoked on demand.
    #[test]
    fn api_errors_are_told_apart() {
        let unknown = r#"{"errors": [{"message": "Cannot query field \"nonsense\" on type \"Query\".", "path": ["query"]}]}"#;
        assert_eq!(
            read_token_response(&channel_target(), 200, unknown),
            Err(TwitchError::Api(
                "Cannot query field \"nonsense\" on type \"Query\".".into()
            ))
        );

        let integrity = r#"{"errors":[{"message":"failed integrity check"}]}"#;
        assert_eq!(
            read_token_response(&channel_target(), 200, integrity),
            Err(TwitchError::IntegrityRequired)
        );
        let gateway = r#"{"error":"Unauthorized","status":401,"message":"Client-Integrity token is missing"}"#;
        assert_eq!(
            read_token_response(&channel_target(), 401, gateway),
            Err(TwitchError::IntegrityRequired)
        );
        // A 401 that says nothing, or not in JSON, is a refused sign-in all
        // the same: `resolve` asks again as a guest on it.
        for body in ["<html>401 Unauthorized</html>", "{}", ""] {
            assert_eq!(
                read_token_response(&channel_target(), 401, body),
                Err(TwitchError::SignInRefused("HTTP 401".into())),
                "{body:?}"
            );
        }

        // And the shapes nobody planned for say so, rather than panicking
        // or calling it something it is not.
        for (status, body) in [
            (502, "<html>Bad Gateway</html>"),
            (200, "{}"),
            // Nothing at all is not "no such channel".
            (200, r#"{"data":null}"#),
            (
                200,
                r#"{"data":{"user":{"displayName":"PGL","stream":{"id":"1"}},"streamPlaybackAccessToken":null}}"#,
            ),
            (
                200,
                r#"{"data":{"user":{"displayName":"PGL","stream":{"id":"1"}},"streamPlaybackAccessToken":{"value":"not json","signature":"x"}}}"#,
            ),
        ] {
            assert!(
                matches!(
                    read_token_response(&channel_target(), status, body),
                    Err(TwitchError::Unexpected(_))
                ),
                "{body}"
            );
        }
    }

    /// The playlist server's refusals. The first is recorded (a token it
    /// does not accept); the subscriber one is the code yt-dlp checks for.
    #[test]
    fn playlist_refusals_are_named() {
        let rejected = r#"[{"url":"/api/channel/hls/pgl.m3u8?sig=0000&token=%7B%7D&allow_source=true","error":"Bad auth token","error_code":"nauth_token_invalid","type":"error"}]"#;
        assert_eq!(
            playlist_error(&channel_target(), 403, rejected),
            TwitchError::TokenRejected
        );
        let subscribers = r#"[{"error":"Manifest is restricted","error_code":"vod_manifest_restricted","type":"error"}]"#;
        assert_eq!(
            playlist_error(&Target::Video("1".into()), 403, subscribers),
            TwitchError::Restricted {
                reason: "subscribers only".into(),
                signed_in: false,
            }
        );
        assert_eq!(
            playlist_error(&channel_target(), 500, r#"[{"error":"internal"}]"#),
            TwitchError::Api("internal (HTTP 500)".into())
        );
        assert!(matches!(
            playlist_error(&channel_target(), 503, "busy"),
            TwitchError::Unexpected(_)
        ));
    }

    #[test]
    fn every_error_reads_as_a_sentence_about_the_stream() {
        let offline = TwitchError::Offline("pgl".into()).to_string();
        assert_eq!(offline, "pgl is not live right now");
        for error in [
            TwitchError::NoSuchChannel("x".into()),
            TwitchError::NoSuchVideo("1".into()),
            TwitchError::GeoBlocked("r".into()),
            TwitchError::Restricted {
                reason: "r".into(),
                signed_in: false,
            },
            TwitchError::Restricted {
                reason: "r".into(),
                signed_in: true,
            },
            TwitchError::IntegrityRequired,
            TwitchError::TokenRejected,
            TwitchError::Api("m".into()),
            TwitchError::Unexpected("w".into()),
            TwitchError::Network("n".into()),
        ] {
            let text = error.to_string();
            assert!(!text.contains("HTTP 4") && text.len() > 20, "{text}");
        }
    }

    #[test]
    fn a_resolved_playlist_does_not_print_its_token() {
        let resolved = Resolved {
            playlist_url:
                "https://usher.ttvnw.net/api/channel/hls/pgl.m3u8?sig=SECRET&token=SECRET".into(),
            about: Broadcast::default(),
            live: true,
            expires: None,
            restricted_qualities: Vec::new(),
            clip_qualities: vec![ClipQuality {
                height: 720,
                frame_rate: Some(60),
                url: "https://example.cloudfront.net/x/720/index.mp4?sig=SECRET&token=SECRET"
                    .into(),
            }],
            played_as_guest: None,
            viewing: None,
        };
        let shown = format!("{resolved:?}");
        assert!(
            shown.contains("pgl.m3u8") && !shown.contains("SECRET"),
            "{shown}"
        );
    }

    /// What a server was asked, and what it should say.
    struct Canned {
        requests: Arc<Mutex<Vec<String>>>,
        addr: std::net::SocketAddr,
    }

    /// A server that answers every request with `status` and `body`, and
    /// remembers what it was sent.
    async fn serve(status: u16, body: String) -> Canned {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let seen = requests.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                let (seen, body) = (seen.clone(), body.clone());
                tokio::spawn(async move {
                    let mut request = Vec::new();
                    let mut buffer = [0u8; 4096];
                    // Headers, then as much body as Content-Length says.
                    loop {
                        let Ok(n) = socket.read(&mut buffer).await else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        request.extend_from_slice(&buffer[..n]);
                        let text = String::from_utf8_lossy(&request);
                        let Some(end) = text.find("\r\n\r\n") else {
                            continue;
                        };
                        let length = text[..end]
                            .lines()
                            .find_map(|line| {
                                let (name, value) = line.split_once(':')?;
                                name.eq_ignore_ascii_case("content-length")
                                    .then(|| value.trim().parse::<usize>().ok())?
                            })
                            .unwrap_or(0);
                        if request.len() >= end + 4 + length {
                            break;
                        }
                    }
                    seen.lock()
                        .unwrap()
                        .push(String::from_utf8_lossy(&request).into_owned());
                    let reply = format!(
                        "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(reply.as_bytes()).await;
                });
            }
        });
        Canned { requests, addr }
    }

    /// The whole of `resolve`, over a real socket: what is sent, and what
    /// comes back.
    #[tokio::test]
    async fn resolve_asks_as_the_web_player_and_returns_the_playlist() {
        let api = serve(200, live_response(&live_claims())).await;
        let resolver = Resolver::new(HttpClient::new().unwrap())
            .with_endpoints(format!("http://{}/gql", api.addr), "http://usher.invalid");

        let resolved = resolver.resolve(&channel_target()).await.expect("resolved");
        assert_eq!(resolved.about.channel, "PGL");
        assert!(resolved.live);
        assert!(resolved.expires.is_some());
        assert!(
            resolved
                .playlist_url
                .starts_with("http://usher.invalid/api/channel/hls/pgl.m3u8?"),
            "{resolved:?}"
        );
        assert!(resolved.playlist_url.contains(&format!("sig={SIGNATURE}")));

        let requests = api.requests.lock().unwrap();
        assert_eq!(
            requests.len(),
            1,
            "one request, and the playlist is not fetched"
        );
        let request = requests[0].to_ascii_lowercase();
        assert!(request.starts_with("post /gql "), "{request}");
        assert!(
            request.contains(&format!("client-id: {CLIENT_ID}")),
            "{request}"
        );
        assert!(request.contains("streamplaybackaccesstoken"), "{request}");
    }

    /// A refusal with a body is read, not reported as its status.
    #[tokio::test]
    async fn resolve_reads_the_reason_out_of_a_refusal() {
        let api = serve(
            401,
            r#"{"error":"Unauthorized","status":401,"message":"failed integrity check"}"#.into(),
        )
        .await;
        let resolver = Resolver::new(HttpClient::new().unwrap())
            .with_endpoints(format!("http://{}/gql", api.addr), "http://usher.invalid");
        assert_eq!(
            resolver.resolve(&channel_target()).await,
            Err(TwitchError::IntegrityRequired)
        );

        // Nobody answering at all is a network error, and says which.
        let nowhere = Resolver::new(HttpClient::new().unwrap())
            .with_endpoints("http://127.0.0.1:9/gql", "http://usher.invalid");
        assert!(matches!(
            nowhere.resolve(&channel_target()).await,
            Err(TwitchError::Network(_))
        ));
    }

    /// A request that never gets an answer says so without quoting the
    /// address it was sent to — which is the token, and inside the token
    /// the viewer's own address. These strings reach stderr and the bus.
    #[tokio::test]
    async fn a_network_failure_does_not_print_the_token() {
        let resolver = Resolver::new(HttpClient::new().unwrap())
            .with_endpoints("http://127.0.0.1:9/gql", "http://127.0.0.1:9");
        let url = "http://127.0.0.1:9/api/channel/hls/pgl.m3u8?sig=SIGNED&token=SECRET";
        let error = resolver.check(&channel_target(), url).await.unwrap_err();
        assert!(matches!(error, TwitchError::Network(_)), "{error:?}");
        let said = error.to_string();
        for leaked in ["SECRET", "SIGNED", "token=", "sig="] {
            assert!(!said.contains(leaked), "{leaked:?} is in: {said}");
        }
        assert!(said.contains("pgl.m3u8"), "it still says where: {said}");
    }

    /// `check` turns the playlist server's answer into the reason, and the
    /// refresher is `resolve` in the shape `HlsSrc` asks for.
    #[tokio::test]
    async fn check_names_a_playlist_refusal_and_the_refresher_resolves_again() {
        let usher = serve(404, r#"[{"error":"Can not find channel"}]"#.into()).await;
        let api = serve(200, live_response(&live_claims())).await;
        let resolver = Resolver::new(HttpClient::new().unwrap()).with_endpoints(
            format!("http://{}/gql", api.addr),
            format!("http://{}", usher.addr),
        );

        let resolved = resolver.resolve(&channel_target()).await.unwrap();
        // The API said live; the playlist server says there is no stream.
        assert_eq!(
            resolver
                .check(&channel_target(), &resolved.playlist_url)
                .await,
            Err(TwitchError::Offline("pgl".into()))
        );
        let asked = usher.requests.lock().unwrap()[0].clone();
        assert!(
            asked.starts_with("GET /api/channel/hls/pgl.m3u8?"),
            "{asked}"
        );

        let refresh = resolver.refresher(channel_target());
        let fresh = refresh().await.expect("a fresh URL");
        assert!(fresh.contains("/api/channel/hls/pgl.m3u8?"));
        assert_eq!(api.requests.lock().unwrap().len(), 2, "it asked again");
    }
}
