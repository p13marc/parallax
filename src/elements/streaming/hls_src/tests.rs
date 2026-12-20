//! `HlsSrc`'s unit tests.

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
        let response = Response::ok(text).header("Content-Type", "application/vnd.apple.mpegurl");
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

/// A finite `EXTINF` too long for a `Duration` is the server's to write,
/// and asking how much is buffered panicked on it — in whoever asked, the
/// player's UI (#582). The seconds count only while downloaded and not yet
/// handed on, so nothing here is read until the buffer is full.
#[tokio::test]
async fn a_segment_longer_than_a_duration_does_not_panic_the_buffer_level() {
    let origin = Arc::new(Mutex::new(Origin {
        segments: (0..4u8).map(|i| vec![i; 1 << 20]).collect(),
        published: 4,
        ended: true,
        extinf: Some(1e300),
        ..Default::default()
    }));
    let server = serve_origin(origin.clone());
    let src = open(&server, config().with_segments_ahead(2)).await;
    let handle = src.control();

    let deadline = Instant::now() + Duration::from_secs(10);
    while !handle.buffered().full {
        assert!(Instant::now() < deadline, "{:?}", handle.buffered());
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    // Seconds no `Duration` holds are reported as none, not panicked on.
    assert_eq!(handle.buffered().ahead, Duration::ZERO);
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
        pick(AudioSelect::Languages(vec!["en".into()])).0.as_deref(),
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
    let languages =
        |tags: &[&str]| AudioSelect::Languages(tags.iter().map(|t| t.to_string()).collect());
    assert_eq!(read("en"), languages(&["en"]));
    assert_eq!(read("pt-BR"), languages(&["pt-BR"]));
    assert_eq!(read("deu"), languages(&["deu"]));
    // Preferences, best first.
    assert_eq!(read("fr,en"), languages(&["fr", "en"]));
    assert_eq!(read(" pt-BR , es "), languages(&["pt-BR", "es"]));
    assert_eq!(read("Default"), AudioSelect::Named("Default".into()));
    assert_eq!(
        read("English (AD)"),
        AudioSelect::Named("English (AD)".into())
    );
    // A list is languages only when every item is one.
    assert_eq!(
        read("English, US"),
        AudioSelect::Named("English, US".into())
    );
    assert_eq!(read("fr,"), AudioSelect::Named("fr,".into()));
}

/// YouTube's audio group for a video with dubbed tracks, as served
/// (2026-12, addresses cut): no rendition is `DEFAULT=YES`, every one is
/// `AUTOSELECT=YES`, in the order of their language codes — the original
/// last. `Auto` plays an Arabic dub; a viewer's languages are what choose.
const DUBBED: &str = "#EXTM3U\n\
    #EXT-X-MEDIA:URI=\"ar.m3u8\",TYPE=AUDIO,GROUP-ID=\"234\",LANGUAGE=\"ar\",NAME=\"العربية - dubbed\",DEFAULT=NO,AUTOSELECT=YES\n\
    #EXT-X-MEDIA:URI=\"de.m3u8\",TYPE=AUDIO,GROUP-ID=\"234\",LANGUAGE=\"de\",NAME=\"Deutsch - dubbed\",DEFAULT=NO,AUTOSELECT=YES\n\
    #EXT-X-MEDIA:URI=\"fr.m3u8\",TYPE=AUDIO,GROUP-ID=\"234\",LANGUAGE=\"fr\",NAME=\"Français - dubbed\",DEFAULT=NO,AUTOSELECT=YES\n\
    #EXT-X-MEDIA:URI=\"pt.m3u8\",TYPE=AUDIO,GROUP-ID=\"234\",LANGUAGE=\"pt\",NAME=\"Português - dubbed\",DEFAULT=NO,AUTOSELECT=YES\n\
    #EXT-X-MEDIA:URI=\"zh-Hans.m3u8\",TYPE=AUDIO,GROUP-ID=\"234\",LANGUAGE=\"zh-Hans\",NAME=\"简体中文 - dubbed\",DEFAULT=NO,AUTOSELECT=YES\n\
    #EXT-X-MEDIA:URI=\"zh-Hant.m3u8\",TYPE=AUDIO,GROUP-ID=\"234\",LANGUAGE=\"zh-Hant\",NAME=\"zh-Hant - dubbed\",DEFAULT=NO,AUTOSELECT=YES\n\
    #EXT-X-MEDIA:URI=\"en.m3u8\",TYPE=AUDIO,GROUP-ID=\"234\",LANGUAGE=\"en-US\",NAME=\"American English - original\",DEFAULT=NO,AUTOSELECT=YES\n\
    #EXT-X-STREAM-INF:BANDWIDTH=813923,CODECS=\"avc1.4D401E,mp4a.40.2\",RESOLUTION=640x360,AUDIO=\"234\"\n\
    video.m3u8\n";

#[test]
fn a_viewers_languages_choose_among_renditions_with_no_default() {
    let Playlist::Master(dubbed) = m3u8::parse(DUBBED).unwrap() else {
        unreachable!()
    };
    let pick = |select: AudioSelect| {
        let (rendition, notice) = audio_rendition(&dubbed, &dubbed.variants[0], &select);
        (rendition.map(|r| r.name.clone()), notice)
    };
    let prefer = |tags: &[&str]| {
        pick(AudioSelect::Languages(
            tags.iter().map(|t| t.to_string()).collect(),
        ))
    };

    // What used to play.
    assert_eq!(
        pick(AudioSelect::Auto).0.as_deref(),
        Some("العربية - dubbed")
    );

    assert_eq!(prefer(&["fr"]), (Some("Français - dubbed".into()), None));
    // In the order given: the first offered wins, wherever it is listed.
    assert_eq!(
        prefer(&["sv", "pt", "fr"]).0.as_deref(),
        Some("Português - dubbed")
    );
    // A primary subtag finds a regional rendition, and a region finds the
    // language when that region is not offered: `en-GB` is not `en-US`,
    // but it is English.
    assert_eq!(
        prefer(&["en"]).0.as_deref(),
        Some("American English - original")
    );
    assert_eq!(
        prefer(&["en-GB"]).0.as_deref(),
        Some("American English - original")
    );
    // The whole tag is tried before the primary subtag, so a script (or a
    // region) offered as asked for is the one played.
    assert_eq!(prefer(&["zh-Hant"]).0.as_deref(), Some("zh-Hant - dubbed"));
    assert_eq!(prefer(&["ZH-HANT"]).0.as_deref(), Some("zh-Hant - dubbed"));

    // Nothing offered in any of them: the default, and a choice there
    // was is said to have been missed.
    let (fallback, notice) = prefer(&["sv", "nl"]);
    assert_eq!(fallback.as_deref(), Some("العربية - dubbed"));
    let notice = notice.expect("said");
    assert!(
        notice.contains("sv,nl") && notice.contains("(fr)"),
        "{notice}"
    );
}

/// Of several renditions in the language asked for, the one the playlist
/// would rather play — and with one rendition, nothing to say.
#[test]
fn a_language_takes_its_default_rendition_and_a_lone_one_quietly() {
    let parse = |text: &str| {
        let Playlist::Master(master) = m3u8::parse(text).unwrap() else {
            unreachable!()
        };
        master
    };
    let several = parse(
        "#EXTM3U\n\
         #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"a\",NAME=\"Português (Portugal)\",LANGUAGE=\"pt-PT\",URI=\"pt.m3u8\"\n\
         #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"a\",NAME=\"English (AD)\",LANGUAGE=\"en\",URI=\"ad.m3u8\"\n\
         #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"a\",NAME=\"English\",LANGUAGE=\"en\",AUTOSELECT=YES,URI=\"en.m3u8\"\n\
         #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"a\",NAME=\"Português (Brasil)\",LANGUAGE=\"pt-BR\",DEFAULT=YES,URI=\"br.m3u8\"\n\
         #EXT-X-STREAM-INF:BANDWIDTH=2000000,CODECS=\"avc1.4D401F,mp4a.40.2\",AUDIO=\"a\"\n\
         video.m3u8\n",
    );
    let pick = |master: &MasterPlaylist, tags: &[&str]| {
        let select = AudioSelect::Languages(tags.iter().map(|t| t.to_string()).collect());
        let (rendition, notice) = audio_rendition(master, &master.variants[0], &select);
        (rendition.map(|r| r.name.clone()), notice)
    };
    assert_eq!(pick(&several, &["en"]).0.as_deref(), Some("English"));
    assert_eq!(
        pick(&several, &["pt"]).0.as_deref(),
        Some("Português (Brasil)")
    );
    assert_eq!(
        pick(&several, &["pt-PT"]).0.as_deref(),
        Some("Português (Portugal)")
    );

    // YouTube's lone rendition names no language — it may well be in the
    // one asked for — and there was nothing else to play.
    let lone = parse(
        "#EXTM3U\n\
         #EXT-X-MEDIA:URI=\"a.m3u8\",TYPE=AUDIO,GROUP-ID=\"234\",NAME=\"Default\",DEFAULT=YES,AUTOSELECT=YES\n\
         #EXT-X-STREAM-INF:BANDWIDTH=2000000,CODECS=\"avc1.4D401F,mp4a.40.2\",AUDIO=\"234\"\n\
         video.m3u8\n",
    );
    assert_eq!(pick(&lone, &["fr"]), (Some("Default".into()), None));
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
            return Response::ok(MASTER.replace("/playlist.m3u8", &format!("/s{session}.m3u8")));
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
    let mut low = HlsSrc::open_master(master.clone(), config().with_variant(VariantSelect::Lowest))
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
    use crate::element::{ConsumeContext, Muxer, MuxerInput, Sink};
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
            Sink::consume(&mut sink, &ConsumeContext::new(&out)).unwrap();
        }
    }
    while let Some(out) = Muxer::flush(&mut mux).unwrap() {
        Sink::consume(&mut sink, &ConsumeContext::new(&out)).unwrap();
    }
    Sink::finish(&mut sink, EndReason::Eos).unwrap();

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
    use crate::element::{ConsumeContext, Sink, Source};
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
    let convert = write.add_transform(
        "convert",
        VideoConvertElement::new().with_output_format(PixelFormat::I420),
    );
    let encode = write.add_transform("encode", H264Encoder::new(encoder).unwrap());
    let sound = write.add_source(
        "sound",
        SilentAac {
            arena: SharedArena::new(64, 64).unwrap(),
            produced: 0,
        },
    );
    let mux = write.add_muxer("tsmux", mux);
    let sink = write.add_sink("hls", hls);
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
    let h264 = play.add_transform("h264dec", H264Decoder::new().unwrap());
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

/// Asked to, the source downloads several segments at once — an origin
/// that caps each request's throughput is outrun by asking for more than
/// one — and no more than it was asked to. What it holds is what
/// `buffered` reports: full once every place is taken by a whole
/// download, complete once the presentation's last segment is in.
#[tokio::test]
async fn segments_ahead_download_at_once_and_the_buffer_says_how_much() {
    let segments: Vec<Vec<u8>> = (0..6u8).map(|i| vec![i; 4 << 20]).collect();
    let origin = Arc::new(Mutex::new(Origin {
        segments: segments.clone(),
        published: 6,
        ended: true,
        extinf: Some(2.0),
        ..Default::default()
    }));
    let server = serve_origin(origin.clone());
    let mut src = open(&server, config().with_segments_ahead(3)).await;
    let handle = src.control();

    // Nothing is read: the one being fed and three behind it, whole.
    let deadline = Instant::now() + Duration::from_secs(10);
    while !handle.buffered().full {
        assert!(Instant::now() < deadline, "{:?}", handle.buffered());
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(segment_requests(&origin), [0, 1, 2, 3], "four at most");
    let buffered = handle.buffered();
    assert!(!buffered.complete, "{buffered:?}");
    let emitted = buffered.emitted_to.expect("a finished playlist has a time");
    assert!(
        emitted < Duration::from_secs(1),
        "a few chunks: {buffered:?}"
    );
    // Four segments of two seconds, less the few chunks of the first
    // that are already in the hand-off.
    assert!(
        buffered.ahead > Duration::from_secs(7) && buffered.ahead <= Duration::from_secs(8),
        "{buffered:?}"
    );

    let mut played = Played::default();
    play(&mut src, &mut played, |_| false).await;
    assert!(played.ended);
    assert!(played.bytes == segments.concat(), "in order, nothing lost");
    assert_eq!(
        handle.buffered(),
        HlsBuffer {
            ahead: Duration::ZERO,
            runway: Duration::ZERO,
            full: false,
            complete: true,
            // All twelve seconds.
            emitted_to: Some(Duration::from_secs(12)),
        }
    );
}

/// The buffer level of a lane, worked by hand: five-second segments of
/// 100 bytes, so a byte is 50 ms.
mod measure {
    use super::super::handle::{Snapshot, measure};

    fn segment(received: u64, size: u64, forwarded: u64, elapsed: f64) -> Snapshot {
        Snapshot {
            duration: 5.0,
            received,
            size,
            forwarded,
            done: size != 0 && received == size,
            elapsed,
        }
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn whole_downloads_last_as_long_as_they_play() {
        let level = measure(
            &[segment(100, 100, 40, 9.0), segment(100, 100, 0, 9.0)],
            3,
            false,
        );
        assert!(
            close(level.ahead, 8.0) && close(level.runway, 8.0),
            "{level:?}"
        );
        assert!(!level.full && !level.complete, "two of three places");
        let level = measure(&[segment(100, 100, 0, 9.0); 3], 3, true);
        assert!(level.full && level.complete, "{level:?}");
    }

    /// One second in hand, arriving at half real time: forwarding catches
    /// up after two seconds, short of the segment's end.
    #[test]
    fn a_slow_download_runs_out_where_forwarding_meets_it() {
        let level = measure(&[segment(30, 100, 10, 3.0)], 2, false);
        assert!(close(level.ahead, 1.0), "{level:?}");
        assert!(close(level.runway, 2.0), "{level:?}");
    }

    /// A download faster than real time never runs out: everything held
    /// lasts, the segment arriving and the whole one behind it.
    #[test]
    fn a_fast_download_lasts_to_the_end_of_what_is_held() {
        let level = measure(
            &[segment(60, 100, 10, 1.0), segment(100, 100, 0, 1.0)],
            2,
            false,
        );
        assert!(
            close(level.ahead, 2.5),
            "only up to the segment arriving: {level:?}"
        );
        assert!(close(level.runway, 4.5 + 5.0), "{level:?}");
    }

    /// Forwarding reaches the second segment after the five seconds of the
    /// first, by when a quarter-pace download has added more of it: it
    /// runs out three seconds into the second segment, not one.
    #[test]
    fn a_segment_behind_has_until_forwarding_reaches_it() {
        let level = measure(
            &[segment(100, 100, 0, 9.0), segment(20, 100, 0, 4.0)],
            3,
            false,
        );
        assert!(close(level.ahead, 6.0), "{level:?}");
        assert!(close(level.runway, 8.0), "{level:?}");
    }

    /// A download of no known length, and one too young to have a pace,
    /// count for no more than is in hand.
    #[test]
    fn what_cannot_be_measured_is_not_counted_on() {
        let level = measure(
            &[segment(100, 100, 0, 9.0), segment(50, 0, 0, 9.0)],
            3,
            false,
        );
        assert!(close(level.runway, 5.0), "{level:?}");
        let level = measure(&[segment(20, 100, 0, 0.1)], 3, false);
        assert!(close(level.runway, 1.0), "{level:?}");
    }
}

/// A segment still arriving ends the count: what lies behind it cannot be
/// played before it, however much of that is in. It counts for what has
/// arrived of it, against the length its answer declared.
#[tokio::test]
async fn a_segment_still_arriving_ends_the_buffer() {
    let segments: Vec<Vec<u8>> = (0..4u8).map(|i| vec![i; 4 << 20]).collect();
    let origin = Arc::new(Mutex::new(Origin {
        segments,
        published: 4,
        ended: true,
        extinf: Some(4.0),
        // A quarter of segment 1, and then nothing.
        stalling: vec![(1, 1 << 20)],
        ..Default::default()
    }));
    let server = serve_origin(origin.clone());
    let src = open(
        &server,
        config()
            .with_segments_ahead(3)
            .with_timeout(Duration::from_secs(30)),
    )
    .await;
    let handle = src.control();

    let deadline = Instant::now() + Duration::from_secs(10);
    while segment_requests(&origin) != [0, 1, 2, 3] || handle.bytes() < (13 << 20) {
        assert!(Instant::now() < deadline, "{:?}", segment_requests(&origin));
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let buffered = handle.buffered();
    assert!(!buffered.full && !buffered.complete, "{buffered:?}");
    // Segment 0 (less what is in the hand-off) and a quarter of segment
    // 1; segments 2 and 3, though whole, are not counted.
    assert!(
        buffered.ahead > Duration::from_secs(4) && buffered.ahead <= Duration::from_secs(5),
        "{buffered:?}"
    );
    drop(src);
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
    let seek =
        SeekEvent::new_time(ClockTime::from_millis(2_100)).with_flags(flags | SeekFlags::ACCURATE);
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
    let track =
        || TsMuxConfig::new().add_track(TsMuxTrack::new(VIDEO_PID, TsMuxStreamType::H264).video());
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

const FMP4_INIT: &[u8] = include_bytes!("../../../../tests/fixtures/fmp4/h264/init.mp4");
const FMP4_SEGMENTS: [&[u8]; 2] = [
    include_bytes!("../../../../tests/fixtures/fmp4/h264/seg0.m4s"),
    include_bytes!("../../../../tests/fixtures/fmp4/h264/seg1.m4s"),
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

/// A presentation kept in one file, `whole.ts` (#371): 48 bytes that are
/// no segment's in front, as an init segment or an index would be, then
/// `segments`, each listed as a byte range of the file. Returns the file
/// and its on-demand playlist.
fn one_file_presentation(segments: &[Vec<u8>]) -> (Vec<u8>, String) {
    let whole: Vec<u8> = [&[0xEEu8; 48][..], &segments.concat()].concat();
    let mut playlist = String::from("#EXTM3U\n#EXT-X-VERSION:4\n#EXT-X-TARGETDURATION:1\n");
    let mut offset = 48;
    for segment in segments {
        playlist.push_str(&format!(
            "#EXTINF:0.400,\n#EXT-X-BYTERANGE:{}@{offset}\nwhole.ts\n",
            segment.len()
        ));
        offset += segment.len();
    }
    playlist.push_str("#EXT-X-ENDLIST\n");
    (whole, playlist)
}

/// A presentation kept in one file, each segment a byte range of it
/// (#371). What is played is the ranges, whatever the server makes of
/// being asked for them: honoured; ignored, with the whole file sent
/// each time; or honoured at the start only, with the file sent from
/// there to its end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_segments_byte_range_is_kept_to_whatever_the_server_sends() {
    let segments = segments(3);
    let (whole, playlist) = one_file_presentation(&segments);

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
                // A 206 says which bytes it carries (#753).
                let total = file.len();
                match kind {
                    Server::Honours => {
                        let end = start + sizes[&start];
                        Response::status(206, file[start..end].to_vec()).header(
                            "Content-Range",
                            format!("bytes {start}-{}/{total}", end - 1),
                        )
                    }
                    Server::Ignores => Response::ok(file.clone()),
                    Server::OpenEnded => Response::status(206, file[start..].to_vec()).header(
                        "Content-Range",
                        format!("bytes {start}-{}/{total}", total - 1),
                    ),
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

/// `one_file_presentation(segments)` served with every request for
/// `whole.ts` answered by `answer(file)`, and played on demand, with one
/// retry a segment, until it ends or fails.
async fn played_from_one_file(
    segments: &[Vec<u8>],
    answer: impl Fn(&[u8]) -> Response + Send + Sync + 'static,
) -> (Played, HlsSrc) {
    let (file, playlist) = one_file_presentation(segments);
    let server = serve_with(move |request: &Request| match request.path.as_str() {
        "/v/playlist.m3u8" => Response::ok(playlist.clone()),
        "/v/whole.ts" => answer(&file),
        _ => Response::not_found(),
    });
    let mut src = HlsSrc::open(
        format!("http://{}/v/playlist.m3u8", server.addr),
        config().with_segment_retries(1),
    )
    .await
    .unwrap();
    let mut played = Played::default();
    play(&mut src, &mut played, |p| p.ended || p.error.is_some()).await;
    (played, src)
}

/// A 206 whose bytes start somewhere other than the range asked for is
/// refused (#753), as `HttpSrc` refuses one (#579). Taken as the range,
/// the head of the file was played as the first segment, the next as the
/// second, with nothing said.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_segments_range_answered_from_elsewhere_is_refused() {
    // Always the whole file, as a 206 that says so.
    let (played, src) = played_from_one_file(&segments(2), |file| {
        let total = file.len();
        Response::status(206, file.to_vec())
            .header("Content-Range", format!("bytes 0-{}/{total}", total - 1))
    })
    .await;
    let error = played.error.expect("on demand, a refused segment fails");
    assert!(
        error.contains("byte 48") && error.contains("bytes from 0"),
        "{error}"
    );
    assert!(played.bytes.is_empty(), "nothing of the wrong bytes plays");
    // Refused before anything was forwarded, so it was asked again.
    assert!(src.control().segments_retried() >= 1);
    assert_eq!(src.control().segments_fetched(), 0);
}

/// A 206 that does not say where its bytes start is refused for a range
/// that does not start at byte zero (#753), as `HttpSrc` refuses one past
/// the first byte (#670). Every request asks for one range, and HTTP has
/// the 206 for one range say which bytes it carries.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_segments_range_answered_without_a_readable_start_is_refused() {
    #[derive(Clone, Copy, Debug)]
    enum Unreadable {
        Missing,
        Garbage,
        /// `bytes */N`: a total, and no range.
        NoRange,
    }
    for unreadable in [
        Unreadable::Missing,
        Unreadable::Garbage,
        Unreadable::NoRange,
    ] {
        // The whole file, as a 206 whose start cannot be read.
        let (played, _src) = played_from_one_file(&segments(2), move |file| {
            let answer = Response::status(206, file.to_vec());
            match unreadable {
                Unreadable::Missing => answer,
                Unreadable::Garbage => answer.header("Content-Range", "garbage"),
                Unreadable::NoRange => {
                    answer.header("Content-Range", format!("bytes */{}", file.len()))
                }
            }
        })
        .await;
        let error = played
            .error
            .unwrap_or_else(|| panic!("{unreadable:?}: on demand, a refused segment fails"));
        assert!(
            error.contains("byte 48") && error.contains("does not say where"),
            "{unreadable:?}: {error}"
        );
        assert!(played.bytes.is_empty(), "{unreadable:?}");
    }
}

/// From byte zero, the body of a 206 that does not say where it starts
/// is the range asked for (#753), as it is `HttpSrc`'s first bytes
/// (#670): those are the bytes the request named, and a server that
/// leaves out the header still plays. It is still held to the length
/// asked for.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_range_from_byte_zero_answered_without_a_start_is_played() {
    let segments = segments(2);
    let mut playlist = String::from("#EXTM3U\n#EXT-X-VERSION:4\n#EXT-X-TARGETDURATION:1\n");
    for (index, segment) in segments.iter().enumerate() {
        playlist.push_str(&format!(
            "#EXTINF:0.400,\n#EXT-X-BYTERANGE:{}@0\nseg{index}.ts\n",
            segment.len()
        ));
    }
    playlist.push_str("#EXT-X-ENDLIST\n");
    let files = segments.clone();
    let server = serve_with(move |request: &Request| {
        let index = match request.path.as_str() {
            "/v/playlist.m3u8" => return Response::ok(playlist.clone()),
            "/v/seg0.ts" => 0,
            "/v/seg1.ts" => 1,
            _ => return Response::not_found(),
        };
        // The segment and something after it, with no `Content-Range`.
        Response::status(206, [&files[index][..], &[0xEE; 64]].concat())
    });
    let mut src = HlsSrc::open(format!("http://{}/v/playlist.m3u8", server.addr), config())
        .await
        .unwrap();
    let mut played = Played::default();
    play(&mut src, &mut played, |p| p.ended || p.error.is_some()).await;
    assert!(played.error.is_none(), "{:?}", played.error);
    assert!(
        played.bytes == segments.concat(),
        "the ranges, and only them"
    );
    assert_eq!(src.control().segments_retried(), 0);
}

/// An init segment's range is held to the same rule (#753): a 206 that
/// starts elsewhere, or does not say where it starts, is not the init
/// segment: sent ahead of the fragments as one, it was the head of the
/// file. It fails, naming the init segment.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_init_segments_range_answered_from_elsewhere_is_refused() {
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
    let total = whole.len();
    for content_range in [Some(format!("bytes 0-{}/{total}", total - 1)), None] {
        let (file, list, said) = (whole.clone(), playlist.clone(), content_range.clone());
        let server = serve_with(move |request: &Request| match request.path.as_str() {
            "/v/playlist.m3u8" => Response::ok(list.clone()),
            // The whole file, as a 206.
            "/v/whole.mp4" => {
                let answer = Response::status(206, file.clone());
                match &said {
                    Some(value) => answer.header("Content-Range", value.clone()),
                    None => answer,
                }
            }
            "/v/seg0.m4s" => Response::ok(FMP4_SEGMENTS[0].to_vec()),
            "/v/seg1.m4s" => Response::ok(FMP4_SEGMENTS[1].to_vec()),
            _ => Response::not_found(),
        });
        let mut src = HlsSrc::open(
            format!("http://{}/v/playlist.m3u8", server.addr),
            config().with_segment_retries(0),
        )
        .await
        .unwrap();
        let mut played = Played::default();
        play(&mut src, &mut played, |p| p.ended || p.error.is_some()).await;
        let error = played
            .error
            .unwrap_or_else(|| panic!("{content_range:?}: the init segment is refused"));
        let why = match content_range {
            Some(_) => "bytes from 0",
            None => "does not say where",
        };
        assert!(
            error.contains("initialization segment")
                && error.contains("byte 16")
                && error.contains(why),
            "{content_range:?}: {error}"
        );
        assert!(played.bytes.is_empty(), "{content_range:?}");
    }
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
        /// The multivariant playlist; [`MASTER`] unless a test says.
        master: String,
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
                master: MASTER.to_string(),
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
                "/show/master.m3u8" => Response::ok(show.master.clone()),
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

    /// Asked for a language, the source fetches that rendition and no
    /// other, and its handle lists the group with the one playing marked —
    /// what a player's language menu is made of.
    #[tokio::test]
    async fn the_rendition_in_the_language_asked_for_is_the_one_fetched() {
        let show = Show::finished(2);
        show.lock().unwrap().master = "#EXTM3U\n\
            #EXT-X-MEDIA:URI=\"ar.m3u8\",TYPE=AUDIO,GROUP-ID=\"234\",LANGUAGE=\"ar\",NAME=\"Arabic - dubbed\",DEFAULT=NO,AUTOSELECT=YES\n\
            #EXT-X-MEDIA:URI=\"audio.m3u8\",TYPE=AUDIO,GROUP-ID=\"234\",LANGUAGE=\"fr\",NAME=\"Français - dubbed\",DEFAULT=NO,AUTOSELECT=YES\n\
            #EXT-X-MEDIA:URI=\"en.m3u8\",TYPE=AUDIO,GROUP-ID=\"234\",LANGUAGE=\"en-US\",NAME=\"English - original\",DEFAULT=NO,AUTOSELECT=YES\n\
            #EXT-X-STREAM-INF:BANDWIDTH=2000000,CODECS=\"avc1.4D401F,mp4a.40.2\",RESOLUTION=1280x720,AUDIO=\"234\"\n\
            video.m3u8\n"
            .to_string();
        let server = serve_show(show.clone());
        let config =
            super::config().with_audio(AudioSelect::Languages(vec!["fr".into(), "en".into()]));
        let mut src = open_show(&server, config).await;

        let handle = src.control();
        assert_eq!(
            handle
                .audio()
                .map(|r| (r.name.as_str(), r.language.as_deref())),
            Some(("Français - dubbed", Some("fr")))
        );
        let menu: Vec<(&str, bool)> = handle
            .audio_renditions()
            .iter()
            .map(|r| (r.name.as_str(), r.selected))
            .collect();
        assert_eq!(
            menu,
            [
                ("Arabic - dubbed", false),
                ("Français - dubbed", true),
                ("English - original", false)
            ]
        );

        let (got, warnings) = gather(&mut src).await;
        assert!(warnings.is_empty(), "{warnings:?}");
        let show = show.lock().unwrap();
        assert_eq!(stream(&got, 1), show.audio.concat());
        assert!(
            !show
                .log
                .iter()
                .any(|p| p.ends_with("/ar.m3u8") || p.ends_with("/en.m3u8")),
            "{:?}",
            show.log
        );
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
        let edge =
            SeekEvent::new(SegmentFormat::Time, SeekPosition::end(0)).with_flags(SeekFlags::FLUSH);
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

/// A low-latency origin (LL-HLS, #347): every segment is published a
/// quarter at a time, as `EXT-X-PART`s, and the part to come next is
/// named by `EXT-X-PRELOAD-HINT` — a request for it is held until it
/// exists.
struct LlOrigin {
    segments: Vec<Vec<u8>>,
    /// Parts published, counted from the first part of the first segment.
    published: usize,
    /// `CAN-BLOCK-RELOAD=YES`: a playlist request that asks for a part
    /// (`_HLS_msn`, `_HLS_part`) is held until it is published.
    blocking: bool,
    /// Parts are byte ranges of their segment's resource, and the hint is
    /// open-ended: the rest of the segment, sent as it is published.
    ranges: bool,
    ended: bool,
    /// Open-ended answers still to cut short: each sends what is published
    /// of its segment past its start, at least a part, then goes silent
    /// with the connection held, until the client gives up on it.
    stalls: usize,
    /// Open-ended answers still to end early: each sends what is published
    /// of its segment past its start, at least a part, and closes cleanly,
    /// its `Content-Range` stating the whole segment's length (none with
    /// `no_total`).
    closes: usize,
    /// Open-ended answers state no total (`bytes a-b/*`), those that end
    /// early (`closes`) included.
    no_total: bool,
    /// A request from a segment's end is answered with the whole segment
    /// (200), as a cache that ignores ranges does, not with a 416.
    whole_past_end: bool,
    /// The segment whose open-ended requests past its first byte are
    /// answered with what is published of it from its top, in a 206 whose
    /// `Content-Range` says so: a cache that ignores where a range starts.
    misplaced: Option<usize>,
    /// Open-ended requests still to refuse with a 416, as a server that
    /// does not hold a hinted request answers one for a part it has not
    /// made yet.
    refusals: usize,
    /// A part written without its URI, as `(segment, part)`: a tag the
    /// client cannot read.
    unreadable: Option<(usize, usize)>,
    /// What was asked for, in order: path, and `Range` when sent.
    log: Vec<String>,
    /// Media bytes sent, every answer counted.
    served: usize,
}

const PARTS: usize = 4;

impl LlOrigin {
    fn new(count: u64, published: usize) -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self {
            segments: segments(count),
            published,
            blocking: false,
            ranges: false,
            ended: false,
            stalls: 0,
            closes: 0,
            no_total: false,
            whole_past_end: false,
            misplaced: None,
            refusals: 0,
            unreadable: None,
            log: Vec::new(),
            served: 0,
        }))
    }

    /// Where part `part` of segment `segment` starts and ends in it.
    fn bounds(&self, segment: usize, part: usize) -> (usize, usize) {
        let len = self.segments[segment].len();
        (len * part / PARTS, len * (part + 1) / PARTS)
    }

    /// How many bytes of `segment` are published.
    fn available(&self, segment: usize) -> usize {
        match self.published.saturating_sub(segment * PARTS).min(PARTS) {
            0 => 0,
            parts => self.bounds(segment, parts - 1).1,
        }
    }

    fn part_line(&self, segment: usize, part: usize) -> String {
        if self.unreadable == Some((segment, part)) {
            return "#EXT-X-PART:DURATION=0.250\n".to_string();
        }
        let independent = if part == 0 { ",INDEPENDENT=YES" } else { "" };
        if self.ranges {
            let (start, end) = self.bounds(segment, part);
            format!(
                "#EXT-X-PART:DURATION=0.250,URI=\"seg/{segment}.ts\",BYTERANGE=\"{}@{start}\"{independent}\n",
                end - start
            )
        } else {
            format!("#EXT-X-PART:DURATION=0.250,URI=\"part/{segment}.{part}.ts\"{independent}\n")
        }
    }

    fn playlist(&self) -> String {
        let mut text = String::from(
            "#EXTM3U\n#EXT-X-VERSION:9\n#EXT-X-TARGETDURATION:1\n#EXT-X-PART-INF:PART-TARGET=0.25\n",
        );
        let block = if self.blocking {
            "CAN-BLOCK-RELOAD=YES,"
        } else {
            ""
        };
        text.push_str(&format!(
            "#EXT-X-SERVER-CONTROL:{block}PART-HOLD-BACK=0.75\n"
        ));
        text.push_str("#EXT-X-MEDIA-SEQUENCE:0\n");
        let complete = (self.published / PARTS).min(self.segments.len());
        for segment in 0..complete {
            for part in 0..PARTS {
                text.push_str(&self.part_line(segment, part));
            }
            text.push_str(&format!("#EXTINF:1.000,\nseg/{segment}.ts\n"));
        }
        if self.ended {
            text.push_str("#EXT-X-ENDLIST\n");
            return text;
        }
        if complete < self.segments.len() {
            let written = self.published % PARTS;
            for part in 0..written {
                text.push_str(&self.part_line(complete, part));
            }
            let hint = if self.ranges {
                let start = self.bounds(complete, written).0;
                format!("URI=\"seg/{complete}.ts\",BYTERANGE-START={start}")
            } else {
                format!("URI=\"part/{complete}.{written}.ts\"")
            };
            text.push_str(&format!("#EXT-X-PRELOAD-HINT:TYPE=PART,{hint}\n"));
        }
        text
    }
}

/// Wait, outside the lock, until `ready` says so — what a server holding a
/// request does. Gives up after five seconds, as a server would.
fn hold(origin: &Mutex<LlOrigin>, ready: impl Fn(&LlOrigin) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !ready(&origin.lock().unwrap()) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Serve `origin` at `/live/playlist.m3u8`, `/live/seg/N.ts` (whole, or a
/// range of it) and `/live/part/N.P.ts`.
fn serve_ll(origin: Arc<Mutex<LlOrigin>>) -> TestServer {
    serve_with(move |request: &Request| {
        let range = match (request.range_start, request.range_end) {
            (Some(start), Some(end)) => format!(" bytes={start}-{end}"),
            (Some(start), None) => format!(" bytes={start}-"),
            _ => String::new(),
        };
        origin
            .lock()
            .unwrap()
            .log
            .push(format!("{}{range}", request.path));
        let (path, query) = request
            .path
            .split_once('?')
            .unwrap_or((request.path.as_str(), ""));
        let directive = |name: &str| -> Option<usize> {
            query
                .split('&')
                .find_map(|pair| pair.strip_prefix(name)?.strip_prefix('=')?.parse().ok())
        };
        if path == "/live/playlist.m3u8" {
            if let Some(msn) = directive("_HLS_msn") {
                // The part after the last of a segment is the next
                // segment's first: the same count either way.
                let wanted = match directive("_HLS_part") {
                    Some(part) => msn * PARTS + part + 1,
                    None => (msn + 1) * PARTS,
                };
                hold(&origin, |o| o.ended || o.published >= wanted);
            }
            let text = origin.lock().unwrap().playlist();
            return Response::ok(text).header("Content-Type", "application/vnd.apple.mpegurl");
        }
        if let Some(name) = path
            .strip_prefix("/live/part/")
            .and_then(|n| n.strip_suffix(".ts"))
        {
            let Some((segment, part)) = name
                .split_once('.')
                .and_then(|(s, p)| Some((s.parse::<usize>().ok()?, p.parse::<usize>().ok()?)))
            else {
                return Response::not_found();
            };
            hold(&origin, |o| o.published > segment * PARTS + part);
            let mut o = origin.lock().unwrap();
            let (start, end) = o.bounds(segment, part);
            let body = o.segments[segment][start..end].to_vec();
            o.served += body.len();
            return Response::ok(body);
        }
        let Some(segment) = path
            .strip_prefix("/live/seg/")
            .and_then(|n| n.strip_suffix(".ts"))
            .and_then(|n| n.parse::<usize>().ok())
        else {
            return Response::not_found();
        };
        let len = origin.lock().unwrap().segments[segment].len();
        match (request.range_start, request.range_end) {
            (None, _) => {
                hold(&origin, |o| o.available(segment) == len);
                let mut o = origin.lock().unwrap();
                let body = o.segments[segment].clone();
                o.served += body.len();
                Response::ok(body)
            }
            (Some(start), Some(end)) => {
                let (start, end) = (start as usize, end as usize + 1);
                hold(&origin, |o| o.available(segment) >= end);
                let mut o = origin.lock().unwrap();
                let body = o.segments[segment][start..end].to_vec();
                o.served += body.len();
                Response::status(206, body)
                    .header("Content-Range", format!("bytes {start}-{}/{len}", end - 1))
            }
            (Some(_), None) if origin.lock().unwrap().refusals > 0 => {
                let mut o = origin.lock().unwrap();
                o.refusals -= 1;
                let page = b"<html>416 Range Not Satisfiable</html>".repeat(len / 16);
                Response::status(416, page).header("Content-Range", format!("bytes */{len}"))
            }
            (Some(start), None)
                if start as usize >= len && origin.lock().unwrap().whole_past_end =>
            {
                let mut o = origin.lock().unwrap();
                let body = o.segments[segment].clone();
                o.served += body.len();
                Response::ok(body)
            }
            // Past the end: nothing there, and the client is told so, with
            // an error page as servers send one. Long enough that, read as
            // a whole answer, it would reach past where the range starts.
            (Some(start), None) if start as usize >= len => {
                let page = b"<html>416 Range Not Satisfiable</html>".repeat(len / 16);
                Response::status(416, page).header("Content-Range", format!("bytes */{len}"))
            }
            (Some(start), None) if origin.lock().unwrap().closes > 0 => {
                let start = start as usize;
                hold(&origin, |o| o.available(segment) > start);
                let mut o = origin.lock().unwrap();
                o.closes -= 1;
                let available = o.available(segment);
                let body = o.segments[segment][start..available].to_vec();
                o.served += body.len();
                let total = if o.no_total {
                    "*".to_string()
                } else {
                    len.to_string()
                };
                Response::status(206, body).header(
                    "Content-Range",
                    format!("bytes {start}-{}/{total}", available - 1),
                )
            }
            (Some(start), None)
                if start > 0 && origin.lock().unwrap().misplaced == Some(segment) =>
            {
                let start = start as usize;
                hold(&origin, |o| o.available(segment) > start);
                let mut o = origin.lock().unwrap();
                let available = o.available(segment);
                let body = o.segments[segment][..available].to_vec();
                o.served += body.len();
                Response::status(206, body)
                    .header("Content-Range", format!("bytes 0-{}/{len}", available - 1))
            }
            (Some(start), None) if origin.lock().unwrap().stalls > 0 => {
                let start = start as usize;
                hold(&origin, |o| o.available(segment) > start);
                let mut o = origin.lock().unwrap();
                o.stalls -= 1;
                let sent = o.available(segment) - start;
                o.served += sent;
                let mut answer = Response::status(206, o.segments[segment][start..].to_vec())
                    .header("Content-Range", format!("bytes {start}-{}/{len}", len - 1));
                answer.stall_after = Some(sent);
                answer
            }
            (Some(start), None) => {
                // The rest of the segment, sent as it is written.
                let mut sent = start as usize;
                let total = if origin.lock().unwrap().no_total {
                    "*".to_string()
                } else {
                    len.to_string()
                };
                let origin = origin.clone();
                // Capped like `hold`: a regression that never publishes the
                // whole segment ends the answer, not the test run.
                let deadline = Instant::now() + Duration::from_secs(5);
                Response::status(206, Vec::new())
                    .header(
                        "Content-Range",
                        format!("bytes {start}-{}/{total}", len - 1),
                    )
                    .followed_by(move || {
                        loop {
                            {
                                let mut o = origin.lock().unwrap();
                                let available = o.available(segment);
                                if sent >= len || Instant::now() >= deadline {
                                    return None;
                                }
                                if available > sent {
                                    let piece = o.segments[segment][sent..available].to_vec();
                                    sent = available;
                                    o.served += piece.len();
                                    return Some(piece);
                                }
                            }
                            std::thread::sleep(Duration::from_millis(5));
                        }
                    })
            }
        }
    })
}

/// How many times `path` was asked for.
fn asked(origin: &Mutex<LlOrigin>, path: &str) -> usize {
    origin
        .lock()
        .unwrap()
        .log
        .iter()
        .filter(|entry| entry.as_str() == path)
        .count()
}

/// #347: playing parts, a segment is played while it is being written —
/// the part the origin names next is asked for before it exists — and the
/// segment it adds up to is never fetched.
///
/// Two segments and two parts are out. `PART-HOLD-BACK` is three parts,
/// which reach back to the last part of segment 1; that part does not
/// start with a keyframe, so playback joins at segment 1's first.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn parts_are_played_as_they_are_written_and_their_segment_is_not_fetched() {
    let origin = LlOrigin::new(6, 2 * PARTS + 2);
    let server = serve_ll(origin.clone());
    let mut src = open(&server, config().with_low_latency(true)).await;
    let stats = src.control();
    let segments = origin.lock().unwrap().segments.clone();

    let mut played = Played::default();
    let so_far = segments[1].len() + origin.lock().unwrap().bounds(2, 1).1;
    play(&mut src, &mut played, |p| p.bytes.len() >= so_far).await;
    assert_eq!(played.bytes.len(), so_far);
    assert_eq!(
        played.bytes,
        [&segments[1][..], &segments[2][..so_far - segments[1].len()]].concat()
    );
    // The hinted part is asked for while it does not exist yet.
    let deadline = Instant::now() + Duration::from_secs(5);
    while asked(&origin, "/live/part/2.2.ts") == 0 {
        assert!(
            Instant::now() < deadline,
            "the preload hint was not asked for"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(origin.lock().unwrap().published, 2 * PARTS + 2);

    // The rest is published, and the stream ends.
    {
        let mut o = origin.lock().unwrap();
        o.published = 6 * PARTS;
        o.ended = true;
    }
    play(&mut src, &mut played, |p| p.ended).await;
    assert_eq!(played.error, None);
    assert_eq!(played.bytes, segments[1..].concat(), "every byte, once");
    for segment in 1..6 {
        for part in 0..PARTS {
            assert_eq!(
                asked(&origin, &format!("/live/part/{segment}.{part}.ts")),
                1
            );
        }
    }
    let wholes: Vec<String> = origin
        .lock()
        .unwrap()
        .log
        .iter()
        .filter(|p| p.starts_with("/live/seg/"))
        .cloned()
        .collect();
    assert!(wholes.is_empty(), "a segment was fetched whole: {wholes:?}");
    assert_eq!(stats.parts_started(), 5 * PARTS as u64);
    assert_eq!(stats.segments_fetched(), 0);
}

/// #347: a part whose tag cannot be read costs that part, not the
/// playlist. It is never asked for, and the stream goes on from the part
/// after it, marked discontinuous there. Every other part is asked for
/// once, and no segment is fetched whole. The part is in the segment being
/// written when playback starts, and stays in its place once that segment
/// is complete.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_part_that_cannot_be_read_is_gone_around() {
    let origin = LlOrigin::new(4, 2 * PARTS + 2);
    origin.lock().unwrap().unreadable = Some((2, 1));
    let server = serve_ll(origin.clone());
    let mut src = open(&server, config().with_low_latency(true)).await;
    let segments = origin.lock().unwrap().segments.clone();
    let (start, end) = origin.lock().unwrap().bounds(2, 1);

    let mut played = Played::default();
    play(&mut src, &mut played, |p| {
        p.bytes.len() >= segments[1].len() + start
    })
    .await;
    {
        let mut o = origin.lock().unwrap();
        o.published = 4 * PARTS;
        o.ended = true;
    }
    play(&mut src, &mut played, |p| p.ended).await;
    assert_eq!(played.error, None);
    let expected = [
        &segments[1][..],
        &segments[2][..start],
        &segments[2][end..],
        &segments[3][..],
    ]
    .concat();
    assert_eq!(played.bytes, expected, "everything but the unreadable part");
    assert!(
        played.disconts.contains(&(segments[1].len() + start)),
        "the stream is discontinuous where the part was: {:?}",
        played.disconts
    );
    for segment in 1..4 {
        for part in 0..PARTS {
            let wanted = usize::from((segment, part) != (2, 1));
            assert_eq!(
                asked(&origin, &format!("/live/part/{segment}.{part}.ts")),
                wanted,
                "part {segment}.{part}"
            );
        }
    }
    let log = origin.lock().unwrap().log.clone();
    assert!(
        !log.iter().any(|p| p.starts_with("/live/seg/")),
        "a segment was fetched whole: {log:?}"
    );
}

/// #347: parts that are byte ranges of their segment, with an open-ended
/// hint — the rest of the segment, sent as it is written — and a server
/// that holds a reload until the part it asks for exists.
///
/// The hint's answer carries the parts listed after it, and the next
/// segment's hint starts a new resource: every byte of the stream crosses
/// the network once. The reloads ask for the part after the last listed,
/// and are not timed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_open_ended_hint_and_blocking_reloads_fetch_every_byte_once() {
    let origin = LlOrigin::new(4, PARTS + 2);
    {
        let mut o = origin.lock().unwrap();
        o.blocking = true;
        o.ranges = true;
    }
    let server = serve_ll(origin.clone());
    // A reload interval this long would show: the reloads are not timed.
    let config = config()
        .with_low_latency(true)
        .with_reload_interval(Duration::from_secs(30));
    let mut src = open(&server, config).await;
    let stats = src.control();
    let segments = origin.lock().unwrap().segments.clone();

    // The origin goes on publishing, a part every 40 ms, then ends.
    let publisher = {
        let origin = origin.clone();
        std::thread::spawn(move || {
            for published in PARTS + 3..=4 * PARTS {
                std::thread::sleep(Duration::from_millis(40));
                let mut o = origin.lock().unwrap();
                o.published = published;
                o.ended = published == 4 * PARTS;
            }
        })
    };
    let mut played = Played::default();
    play(&mut src, &mut played, |p| p.ended).await;
    publisher.join().unwrap();
    assert_eq!(played.error, None);

    // Joined at segment 0 — three parts back is its last, which is not
    // independent — and played to the end, every byte once.
    let all = segments.concat();
    assert_eq!(played.bytes, all);
    assert_eq!(
        origin.lock().unwrap().served,
        all.len(),
        "a byte was sent twice"
    );
    let log = origin.lock().unwrap().log.clone();
    let start = origin.lock().unwrap().bounds(1, 2).0;
    assert!(
        log.contains(&format!("/live/seg/1.ts bytes={start}-")),
        "the hint was asked for open-ended: {log:#?}"
    );
    // The first reload asks for the part after the two listed of
    // segment 1, and every reload is a blocking one.
    let reloads: Vec<&String> = log
        .iter()
        .filter(|p| p.starts_with("/live/playlist.m3u8"))
        .skip(1)
        .collect();
    assert_eq!(
        reloads.first().map(|p| p.as_str()),
        Some("/live/playlist.m3u8?_HLS_msn=1&_HLS_part=2")
    );
    assert!(
        reloads.iter().all(|p| p.contains("_HLS_msn=")),
        "{reloads:?}"
    );
    assert_eq!(stats.blocking_reloads(), reloads.len() as u64);
    // A playlist reloaded every 30 s could not have kept up.
    assert!(reloads.len() >= 3, "{reloads:?}");
}

/// #347: an open-ended hint whose answer stops short. The parts of its
/// segment listed after it are passed over as on their way, so the rest is
/// asked for again from where it stopped: nothing is lost and nothing is
/// sent twice.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_hint_that_stops_short_is_asked_for_again_from_where_it_stopped() {
    let origin = LlOrigin::new(4, PARTS + 2);
    {
        let mut o = origin.lock().unwrap();
        o.blocking = true;
        o.ranges = true;
        o.stalls = 1;
    }
    let server = serve_ll(origin.clone());
    let config = config()
        .with_low_latency(true)
        .with_reload_interval(Duration::from_secs(30))
        // How long the stalled answer takes to be given up on.
        .with_timeout(Duration::from_millis(400))
        .with_segment_retries(1);
    let mut src = open(&server, config).await;
    let stats = src.control();
    let segments = origin.lock().unwrap().segments.clone();

    let publisher = {
        let origin = origin.clone();
        std::thread::spawn(move || {
            for published in PARTS + 3..=4 * PARTS {
                std::thread::sleep(Duration::from_millis(40));
                let mut o = origin.lock().unwrap();
                o.published = published;
                o.ended = published == 4 * PARTS;
            }
        })
    };
    let mut played = Played::default();
    play(&mut src, &mut played, |p| p.ended).await;
    publisher.join().unwrap();
    assert_eq!(played.error, None);

    let all = segments.concat();
    let o = origin.lock().unwrap();
    assert!(
        played.bytes == all,
        "every byte, in order: played {} of {}: {:#?}",
        played.bytes.len(),
        all.len(),
        o.log
    );
    assert_eq!(o.served, all.len(), "a byte was sent twice");
    // The rest arrived as it would have: nothing was skipped.
    assert_eq!(played.disconts, Vec::<usize>::new());
    // The hint (part 2 of segment 1) was asked for open-ended and sent
    // part 2 before it stalled; the rest was then asked for from there.
    let hint = o.bounds(1, 2).0;
    let resumed = o.bounds(1, 3).0;
    assert!(
        o.log.contains(&format!("/live/seg/1.ts bytes={hint}-")),
        "{:#?}",
        o.log
    );
    assert!(
        o.log.contains(&format!("/live/seg/1.ts bytes={resumed}-")),
        "the rest was not asked for from where it stopped: {:#?}",
        o.log
    );
    assert_eq!(stats.segments_retried(), 1);
}

/// The early-end tests' origin and source: blocking reloads, parts that are
/// byte ranges, and a publisher that adds a part every 40 ms from part 2 of
/// segment 1 on, to the end of segment 3.
async fn played_by_ranges(origin: &Arc<Mutex<LlOrigin>>) -> (Played, HlsSrc) {
    {
        let mut o = origin.lock().unwrap();
        o.blocking = true;
        o.ranges = true;
    }
    let server = serve_ll(origin.clone());
    let config = config()
        .with_low_latency(true)
        .with_reload_interval(Duration::from_secs(30))
        .with_segment_retries(1);
    let mut src = open(&server, config).await;
    let publisher = {
        let origin = origin.clone();
        std::thread::spawn(move || {
            for published in PARTS + 3..=4 * PARTS {
                std::thread::sleep(Duration::from_millis(40));
                let mut o = origin.lock().unwrap();
                o.published = published;
                o.ended = published == 4 * PARTS;
            }
        })
    };
    let mut played = Played::default();
    play(&mut src, &mut played, |p| p.ended).await;
    publisher.join().unwrap();
    // The server is dropped here, the source with the caller.
    drop(server);
    (played, src)
}

/// #347: an open-ended hint whose answer ends cleanly, early — a proxy that
/// closed, or a server that sends only the hinted part — while its
/// `Content-Range` says the resource is longer. That is a cut, not the end:
/// the rest is asked for from where it ended, as after a stall, so nothing
/// is lost and nothing is sent twice.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_open_ended_answer_that_ends_early_is_asked_for_the_rest() {
    let origin = LlOrigin::new(4, PARTS + 2);
    origin.lock().unwrap().closes = 1;
    let (played, src) = played_by_ranges(&origin).await;
    assert_eq!(played.error, None);

    let o = origin.lock().unwrap();
    let all = o.segments.concat();
    assert!(
        played.bytes == all,
        "every byte, in order: played {} of {}: {:#?}",
        played.bytes.len(),
        all.len(),
        o.log
    );
    assert_eq!(o.served, all.len(), "a byte was sent twice");
    assert_eq!(played.disconts, Vec::<usize>::new());
    let hint = o.bounds(1, 2).0;
    let resumed = o.bounds(1, 3).0;
    assert!(
        o.log.contains(&format!("/live/seg/1.ts bytes={hint}-")),
        "{:#?}",
        o.log
    );
    assert!(
        o.log.contains(&format!("/live/seg/1.ts bytes={resumed}-")),
        "the rest was not asked for from where it ended: {:#?}",
        o.log
    );
    assert_eq!(src.control().segments_retried(), 1);
}

/// #347: an open-ended answer that states no total ends cleanly. Whether
/// that is the end of the resource is not known, so it is asked once more
/// from where it ended. A 416 to that is the end, and nothing is lost,
/// sent twice or counted as a retry.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn with_no_total_the_end_of_an_open_ended_answer_is_confirmed() {
    let origin = LlOrigin::new(4, PARTS + 2);
    origin.lock().unwrap().no_total = true;
    let (played, src) = played_by_ranges(&origin).await;
    assert_eq!(played.error, None);

    let o = origin.lock().unwrap();
    let all = o.segments.concat();
    assert!(played.bytes == all, "every byte, in order: {:#?}", o.log);
    assert_eq!(o.served, all.len(), "a byte was sent twice");
    assert_eq!(played.disconts, Vec::<usize>::new());
    let end = o.segments[1].len();
    assert!(
        o.log.contains(&format!("/live/seg/1.ts bytes={end}-")),
        "the end was not confirmed: {:#?}",
        o.log
    );
    assert_eq!(src.control().segments_retried(), 0);
}

/// #347 review: the question whether an answer with no total was the end,
/// answered with the whole resource, is taken as the end. Read from its top
/// to skip what was forwarded already, a resource past `MAX_RANGE_SKIP`
/// failed the segment after every byte of it had been played.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_confirmation_answered_with_the_whole_resource_is_the_end() {
    let origin = LlOrigin::new(4, PARTS + 2);
    {
        let mut o = origin.lock().unwrap();
        o.no_total = true;
        o.whole_past_end = true;
    }
    let (played, src) = played_by_ranges(&origin).await;
    assert_eq!(played.error, None);

    let o = origin.lock().unwrap();
    let all = o.segments.concat();
    assert!(played.bytes == all, "every byte, in order: {:#?}", o.log);
    assert_eq!(played.disconts, Vec::<usize>::new());
    let end = o.segments[1].len();
    assert!(
        o.log.contains(&format!("/live/seg/1.ts bytes={end}-")),
        "the end was not asked about: {:#?}",
        o.log
    );
    assert!(
        o.served > all.len(),
        "the origin answered with a whole segment"
    );
    assert_eq!(
        src.control().bytes(),
        all.len() as u64,
        "the whole answer was read to be skipped"
    );
    assert_eq!(src.control().segments_retried(), 0);
}

/// #347 review: a 416 to the first request of an open-ended hint is a
/// refusal, not the end of the resource. A server that does not hold a
/// hinted request answers one for a part it has not made; taken as the
/// end, the parts the hint covers were lost without a word. Retried, the
/// hint is answered, and every byte plays once.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_hint_refused_before_its_part_exists_is_asked_again() {
    let origin = LlOrigin::new(4, PARTS + 2);
    origin.lock().unwrap().refusals = 1;
    let (played, src) = played_by_ranges(&origin).await;
    assert_eq!(played.error, None);

    let o = origin.lock().unwrap();
    assert_eq!(o.refusals, 0, "the hint was refused once");
    let all = o.segments.concat();
    assert!(played.bytes == all, "every byte, in order: {:#?}", o.log);
    assert_eq!(played.disconts, Vec::<usize>::new());
    assert_eq!(src.control().segments_retried(), 1);
}

/// #753: the rest of an open-ended answer, asked for from where it ended,
/// must start there. A cache that answered with the segment from its top,
/// and said so, had its bytes joined on as the rest, and the head of the
/// segment played twice. It is refused as any 206 that starts elsewhere
/// is, and asked again while the retries last; then the segment ends
/// where it was cut and the next one starts discontinuous, as after any
/// segment broken part way.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_rest_of_an_open_ended_answer_from_elsewhere_ends_the_segment() {
    let origin = LlOrigin::new(4, PARTS + 2);
    {
        let mut o = origin.lock().unwrap();
        o.closes = 1;
        o.misplaced = Some(1);
    }
    let (played, src) = played_by_ranges(&origin).await;
    // Live: a segment cut short is skipped from there, not fatal.
    assert_eq!(played.error, None);

    let o = origin.lock().unwrap();
    // The hint (part 2 of segment 1) ended early, after part 2; the rest
    // was asked for from part 3, and refused.
    let resumed = o.bounds(1, 3).0;
    let expected = [
        &o.segments[0][..],
        &o.segments[1][..resumed],
        &o.segments[2][..],
        &o.segments[3][..],
    ]
    .concat();
    assert!(
        played.bytes == expected,
        "played {} bytes, expected {}: {:#?}",
        played.bytes.len(),
        expected.len(),
        o.log
    );
    assert_eq!(played.disconts, vec![o.segments[0].len() + resumed]);
    assert_eq!(
        o.log
            .iter()
            .filter(|line| **line == format!("/live/seg/1.ts bytes={resumed}-"))
            .count(),
        2,
        "the rest was asked for, and asked again: {:#?}",
        o.log
    );
    let warnings = warnings(&played);
    assert!(
        warnings
            .iter()
            .any(|w| w.contains(&format!("byte {resumed}")) && w.contains("bytes from 0")),
        "{warnings:?}"
    );
    // The early end, then the refusal.
    assert_eq!(src.control().segments_retried(), 2);
    assert_eq!(src.control().segments_skipped(), 1);
}

/// #753 review: the question whether an answer with no total was the end
/// (`bytes=<reached>-`) is held to where a 206 starts too. Answered with
/// the segment from its top, it is refused and asked again, as any 206
/// from elsewhere is; then the segment ends where the answer before it
/// did, and the next one starts discontinuous, as after a segment broken
/// part way. (Answered with a 200 instead, the question is the end:
/// `a_confirmation_answered_with_the_whole_resource_is_the_end`.)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_confirmation_answered_from_elsewhere_ends_the_segment() {
    let origin = LlOrigin::new(4, PARTS + 2);
    {
        let mut o = origin.lock().unwrap();
        o.no_total = true;
        o.closes = 1;
        o.misplaced = Some(1);
    }
    let (played, src) = played_by_ranges(&origin).await;
    // Live: a segment cut short is skipped from there, not fatal.
    assert_eq!(played.error, None);

    let o = origin.lock().unwrap();
    // The hint (part 2 of segment 1) ended cleanly after part 2, with no
    // total; whether there was more was asked from part 3, and refused.
    let resumed = o.bounds(1, 3).0;
    let expected = [
        &o.segments[0][..],
        &o.segments[1][..resumed],
        &o.segments[2][..],
        &o.segments[3][..],
    ]
    .concat();
    assert!(
        played.bytes == expected,
        "played {} bytes, expected {}: {:#?}",
        played.bytes.len(),
        expected.len(),
        o.log
    );
    assert_eq!(played.disconts, vec![o.segments[0].len() + resumed]);
    assert_eq!(
        o.log
            .iter()
            .filter(|line| **line == format!("/live/seg/1.ts bytes={resumed}-"))
            .count(),
        2,
        "the question was asked, and asked again: {:#?}",
        o.log
    );
    let warnings = warnings(&played);
    assert!(
        warnings
            .iter()
            .any(|w| w.contains(&format!("byte {resumed}")) && w.contains("bytes from 0")),
        "{warnings:?}"
    );
    // The question is no retry; the refusal is one.
    assert_eq!(src.control().segments_retried(), 1);
    assert_eq!(src.control().segments_skipped(), 1);
}

/// #347: a client that joined by whole segments — from the beginning, here
/// — plays them up to the edge, and the segment being written by its parts.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn whole_segments_up_to_the_edge_then_parts() {
    let origin = LlOrigin::new(5, 3 * PARTS + 2);
    let server = serve_ll(origin.clone());
    let config = config()
        .with_low_latency(true)
        .with_start(HlsStart::Beginning);
    let mut src = open(&server, config).await;
    let segments = origin.lock().unwrap().segments.clone();

    let mut played = Played::default();
    let so_far = segments[..3].concat().len() + origin.lock().unwrap().bounds(3, 1).1;
    play(&mut src, &mut played, |p| p.bytes.len() >= so_far).await;
    {
        let mut o = origin.lock().unwrap();
        o.published = 5 * PARTS;
        o.ended = true;
    }
    play(&mut src, &mut played, |p| p.ended).await;
    assert_eq!(played.error, None);
    assert_eq!(played.bytes, segments.concat(), "every byte, once");
    for segment in 0..3 {
        assert_eq!(asked(&origin, &format!("/live/seg/{segment}.ts")), 1);
    }
    for segment in 3..5 {
        assert_eq!(asked(&origin, &format!("/live/seg/{segment}.ts")), 0);
        for part in 0..PARTS {
            assert_eq!(
                asked(&origin, &format!("/live/part/{segment}.{part}.ts")),
                1
            );
        }
    }
}

/// #347: the hinted part turns out to open the next segment — the origin
/// ended the one being written before it — and is found there by its
/// address: played once, and the part after it is next.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_hinted_part_that_opens_the_next_segment_is_not_played_twice() {
    const HEAD: &str = "#EXTM3U\n#EXT-X-VERSION:9\n#EXT-X-TARGETDURATION:1\n\
        #EXT-X-PART-INF:PART-TARGET=0.25\n#EXT-X-SERVER-CONTROL:PART-HOLD-BACK=0.5\n\
        #EXT-X-MEDIA-SEQUENCE:0\n\
        #EXT-X-PART:DURATION=0.250,URI=\"p/0.ts\",INDEPENDENT=YES\n\
        #EXT-X-PART:DURATION=0.250,URI=\"p/1.ts\"\n";
    // Segment 0 being written, its third part named ahead.
    let before = format!("{HEAD}#EXT-X-PRELOAD-HINT:TYPE=PART,URI=\"p/2.ts\"\n");
    // Segment 0 ended after two parts; the hinted one is segment 1's first.
    let after = format!(
        "{HEAD}#EXTINF:0.500,\ns/0.ts\n\
         #EXT-X-PART:DURATION=0.250,URI=\"p/2.ts\",INDEPENDENT=YES\n\
         #EXT-X-PART:DURATION=0.250,URI=\"p/3.ts\"\n#EXTINF:0.500,\ns/1.ts\n#EXT-X-ENDLIST\n"
    );
    let parts: Vec<Vec<u8>> = (0..4u8).map(|n| vec![n; 1000]).collect();
    let log: Arc<Mutex<Vec<String>>> = Arc::default();
    let server = {
        let (log, parts) = (log.clone(), parts.clone());
        serve_with(move |request: &Request| {
            let mut log = log.lock().unwrap();
            log.push(request.path.clone());
            if request.path.starts_with("/live/playlist.m3u8") {
                let ended = log.iter().any(|p| p == "/live/p/2.ts");
                return Response::ok(if ended { after.clone() } else { before.clone() });
            }
            match request
                .path
                .strip_prefix("/live/p/")
                .and_then(|n| n.strip_suffix(".ts"))
                .and_then(|n| n.parse::<usize>().ok())
            {
                Some(n) if n < parts.len() => Response::ok(parts[n].clone()),
                _ => Response::not_found(),
            }
        })
    };
    let mut src = open(&server, config().with_low_latency(true)).await;
    let mut played = Played::default();
    play(&mut src, &mut played, |p| p.ended).await;
    assert_eq!(played.error, None);
    // Each part is a thousand bytes of its own number.
    let order: Vec<u8> = played.bytes.chunks(1000).map(|chunk| chunk[0]).collect();
    assert_eq!(order, [0, 1, 2, 3], "every part, once");
    assert_eq!(played.bytes, parts.concat());
    let log = log.lock().unwrap();
    for n in 0..4 {
        let path = format!("/live/p/{n}.ts");
        assert_eq!(log.iter().filter(|p| **p == path).count(), 1, "{log:#?}");
    }
    assert!(!log.iter().any(|p| p.starts_with("/live/s/")), "{log:#?}");
}

/// #347: the delivery directives of a blocking reload go in the query —
/// beside what an address already carries, a signature say — and come out
/// of the address the playlist is stored under.
#[test]
fn delivery_directives_are_added_and_taken_away() {
    use super::playlist::{with_directives, without_directives};
    assert_eq!(
        with_directives("http://o/live.m3u8", 268, Some(2)),
        "http://o/live.m3u8?_HLS_msn=268&_HLS_part=2"
    );
    assert_eq!(
        with_directives("http://o/live.m3u8?sig=abc", 268, None),
        "http://o/live.m3u8?sig=abc&_HLS_msn=268"
    );
    // Asked again, the old ones are replaced, not added to.
    assert_eq!(
        with_directives(
            "http://o/live.m3u8?_HLS_msn=1&sig=abc&_HLS_part=0",
            2,
            Some(0)
        ),
        "http://o/live.m3u8?sig=abc&_HLS_msn=2&_HLS_part=0"
    );
    assert_eq!(
        with_directives("http://o/live.m3u8#t", 3, None),
        "http://o/live.m3u8?_HLS_msn=3#t"
    );
    assert_eq!(
        without_directives("http://o/live.m3u8?_HLS_msn=268&_HLS_part=2"),
        "http://o/live.m3u8"
    );
    assert_eq!(
        without_directives("http://o/live.m3u8?a=1&_HLS_msn=268&b=2"),
        "http://o/live.m3u8?a=1&b=2"
    );
    assert_eq!(
        without_directives("http://o/live.m3u8"),
        "http://o/live.m3u8"
    );
}

/// #608: only the directives a blocking reload adds are stripped, not every
/// `_HLS_` parameter: one the address came with is the address's own.
#[test]
fn an_hls_parameter_the_address_came_with_stays() {
    use super::playlist::without_directives;
    assert_eq!(
        without_directives("http://o/live.m3u8?_HLS_token=t&_HLS_msn=4&_HLS_skip=YES"),
        "http://o/live.m3u8?_HLS_token=t"
    );
}

/// #347 review: a rendition without parts, beside a variant that starts on
/// a part of the segment being written (12 here), starts with the audio
/// segment playing then. Not listed yet, that is the next the rendition
/// lists. Listed already, it is that one, not one past the end: counted
/// back from the end of each playlist, the rendition started a segment
/// late.
#[test]
fn a_rendition_without_parts_starts_with_what_plays_beside_the_part() {
    fn media(text: &str) -> MediaPlaylist {
        match m3u8::parse(text).unwrap() {
            Playlist::Media(playlist) => playlist,
            other => panic!("expected a media playlist, got {other:?}"),
        }
    }
    const HEAD: &str = "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXT-X-VERSION:9\n\
                        #EXT-X-MEDIA-SEQUENCE:10\n\
                        #EXT-X-PROGRAM-DATE-TIME:2026-12-15T00:00:00.000Z\n";
    let variant = media(&format!(
        "{HEAD}#EXT-X-PART-INF:PART-TARGET=0.5\n\
         #EXTINF:2.000,\nv10.ts\n#EXTINF:2.000,\nv11.ts\n\
         #EXT-X-PART:DURATION=0.5,URI=\"v12.0.ts\",INDEPENDENT=YES\n\
         #EXT-X-PART:DURATION=0.5,URI=\"v12.1.ts\"\n"
    ));
    assert_eq!(variant.end_sequence(), 12);
    let start = Start::Part(12, 1);

    // Segment 11 is over when 12 begins: 12 is next, and not listed yet.
    let behind = media(&format!(
        "{HEAD}#EXTINF:2.000,\na10.ts\n#EXTINF:2.000,\na11.ts\n"
    ));
    assert!(behind.part_edge().is_none());
    assert_eq!(rendition_start(&variant, &behind, start), Start::At(12));

    // Segment 12 is listed: it is the one, not 13.
    let listed = media(&format!(
        "{HEAD}#EXTINF:2.000,\na10.ts\n#EXTINF:2.000,\na11.ts\n#EXTINF:2.000,\na12.ts\n"
    ));
    assert_eq!(rendition_start(&variant, &listed, start), Start::At(12));
}
