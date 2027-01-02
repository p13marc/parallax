//! The player's unit tests.

use super::remote::*;
use super::*;

/// The TS reader's per-packet warning stays out of a log unless the
/// crate is asked for by name.
#[test]
fn the_ts_reader_is_quiet_unless_asked_for() {
    assert!(
        log_filter(None)
            .to_string()
            .contains("mpeg2ts_reader::packet=error")
    );
    assert!(
        log_filter(Some("info"))
            .to_string()
            .contains("mpeg2ts_reader::packet=error")
    );
    let asked = log_filter(Some("info,mpeg2ts_reader=warn")).to_string();
    assert!(!asked.contains("=error"), "{asked}");
}

#[test]
fn the_controls_only_get_out_of_the_way_of_playback() {
    let long = CONTROLS_LINGER + Duration::from_secs(1);
    assert!(
        controls_visible(false, false, long),
        "nothing playing: nothing to hide for"
    );
    assert!(
        controls_visible(true, true, long),
        "paused: someone is about to touch it"
    );
    assert!(controls_visible(true, false, Duration::ZERO), "just used");
    assert!(
        !controls_visible(true, false, long),
        "playing and idle: get out of the way"
    );
}

#[test]
fn an_unknown_duration_reads_as_unknown_not_as_zero() {
    // The distinction matters beyond cosmetics: clamping a seek against a
    // zero duration sends every one of them to the start.
    assert_eq!(ui::timecode(ClockTime::NONE, ClockTime::NONE), "--:--");
    assert_eq!(ui::timecode(ClockTime::ZERO, ClockTime::NONE), "0:00");
    let short = ClockTime::from_secs(7 * 60);
    assert_eq!(ui::timecode(ClockTime::from_millis(125_500), short), "2:05");
}

#[test]
fn a_clock_grows_an_hours_field_for_a_long_file() {
    let film = ClockTime::from_secs(2 * 3600);
    // Both labels share the long format, so neither changes width when
    // the hour turns.
    assert_eq!(ui::timecode(ClockTime::from_secs(65), film), "0:01:05");
    assert_eq!(ui::timecode(film, film), "2:00:00");
    // An hour in with no known length still needs the hours.
    assert_eq!(
        ui::timecode(ClockTime::from_secs(3725), ClockTime::NONE),
        "1:02:05"
    );
}

#[test]
fn the_speed_menu_spells_rates_like_showtime() {
    assert_eq!(ui::speed_label(1.0), "1.0×");
    assert_eq!(ui::speed_label(0.5), "0.5×");
    assert_eq!(ui::speed_label(1.25), "1.25×");
    assert_eq!(ui::speed_label(2.0), "2.0×");
}

/// The sheet is built from the same table the keys are matched against,
/// so it cannot advertise a key that does nothing.
#[test]
fn every_key_on_the_shortcuts_sheet_does_something() {
    for (group, entries) in SHORTCUTS {
        for (keys, action) in *entries {
            for hotkey in *keys {
                let (key, modifiers) = hotkey.event();
                assert!(
                    shortcut_with(&key, modifiers).is_some(),
                    "{group}: {} ({action}) is listed but unbound",
                    hotkey.label()
                );
            }
        }
    }
}

#[test]
fn the_track_keys_go_round_sound_and_through_subtitles_to_off() {
    // Sound: round its tracks, never off, and one track is nowhere to go.
    assert_eq!(next_track(&[1, 2, 5], Some(1), false), Some(Some(2)));
    assert_eq!(next_track(&[1, 2, 5], Some(5), false), Some(Some(1)));
    assert_eq!(next_track(&[1, 2, 5], None, false), Some(Some(1)));
    assert_eq!(next_track(&[1], Some(1), false), None);
    assert_eq!(next_track(&[], None, false), None);
    // Subtitles: off, each track, off again — one track is enough.
    assert_eq!(next_track(&[3, 4], None, true), Some(Some(3)));
    assert_eq!(next_track(&[3, 4], Some(3), true), Some(Some(4)));
    assert_eq!(next_track(&[3, 4], Some(4), true), Some(None));
    assert_eq!(next_track(&[3], Some(3), true), Some(None));
    assert_eq!(next_track(&[], None, true), None);
    // A choice left over from another file is not among these tracks.
    assert_eq!(next_track(&[3, 4], Some(9), true), Some(Some(3)));
    // …so the key starts from what is playing instead, and the first
    // press moves on from it.
    assert_eq!(current_track(&[1, 2], Some(9), Some(1)), Some(1));
    assert_eq!(current_track(&[1, 2], Some(2), Some(1)), Some(2));
    assert_eq!(current_track(&[1, 2], None, Some(1)), Some(1));
    assert_eq!(current_track(&[3, 4], Some(9), None), None);
    assert_eq!(
        next_track(&[1, 2], current_track(&[1, 2], Some(9), Some(1)), false),
        Some(Some(2))
    );

    assert!(matches!(
        shortcut(&Key::Character("a".into())),
        Some(Message::CycleTrack(engine::TrackKind::Audio))
    ));
    assert!(matches!(
        shortcut(&Key::Character("j".into())),
        Some(Message::CycleTrack(engine::TrackKind::Subtitle))
    ));
}

#[test]
fn shift_f10_opens_the_options_and_plain_f10_does_not() {
    assert!(matches!(
        shortcut_with(&Key::Named(Named::F10), Modifiers::SHIFT),
        Some(Message::OpenMenu(Menu::Options(Page::Root)))
    ));
    assert!(shortcut_with(&Key::Named(Named::F10), Modifiers::empty()).is_none());
    assert!(matches!(
        shortcut_with(&Key::Character("?".into()), Modifiers::SHIFT),
        Some(Message::ToggleShortcuts)
    ));
}

/// A press as Iced reports it: `key` is what the key types with nothing
/// held, `modified` what it types as pressed.
fn press(key: Key, modified: Key, modifiers: Modifiers) -> keyboard::Event {
    keyboard::Event::KeyPressed {
        key,
        modified_key: modified,
        physical_key: keyboard::key::Physical::Unidentified(
            keyboard::key::NativeCode::Unidentified,
        ),
        location: keyboard::Location::Standard,
        modifiers,
        text: None,
        repeat: false,
    }
}

/// A key is the character it types, whatever the keyboard needs held for
/// it: `?` is Shift+`,` on a French keyboard and Shift+`/` on an American
/// one, and a numpad with NumLock on types digits (#940).
#[test]
fn a_key_is_the_character_it_types() {
    let character = |c: &str| Key::Character(c.into());
    let none = Modifiers::empty();
    for in_menu in [false, true] {
        let pressed =
            |key, modified, modifiers| key_pressed(press(key, modified, modifiers), false, in_menu);
        for unshifted in [",", "/"] {
            assert!(matches!(
                pressed(character(unshifted), character("?"), Modifiers::SHIFT),
                Some(Message::ToggleShortcuts)
            ));
        }
        assert!(matches!(
            pressed(character(";"), character("."), Modifiers::SHIFT),
            Some(Message::StepBy(1))
        ));
        assert!(!matches!(
            pressed(Key::Named(Named::Home), character("7"), none),
            Some(Message::JumpTo(_) | Message::MenuEdge(_))
        ));
        // Caps Lock and Shift do not take the letters away.
        for modifiers in [none, Modifiers::SHIFT] {
            assert!(matches!(
                pressed(character("f"), character("F"), modifiers),
                Some(Message::ToggleFullscreen)
            ));
        }
        // Nor the space bar, where Shift makes its space a no-break one.
        assert!(matches!(
            pressed(
                Key::Named(Named::Space),
                character("\u{a0}"),
                Modifiers::SHIFT
            ),
            Some(Message::TogglePause)
        ));
        // A chord is the key, not what it types: Ctrl+Q may type a control
        // character.
        assert!(matches!(
            pressed(character("q"), character("\u{11}"), Modifiers::CTRL),
            Some(Message::Quit)
        ));
        let left = Key::Named(Named::ArrowLeft);
        assert!(matches!(
            pressed(left.clone(), left, Modifiers::SHIFT),
            Some(Message::SeekFine(-1))
        ));
    }
    // And none of it while an address is typed.
    assert!(
        key_pressed(
            press(character(","), character("?"), Modifiers::SHIFT),
            true,
            false
        )
        .is_none()
    );
}

#[test]
fn a_seek_target_leads_the_position_it_has_not_reached_yet() {
    let mut seek = SeekState::default();
    assert_eq!(seek.target(), None);
    seek.in_flight = Some((7, 5_000_000_000));
    assert_eq!(seek.target(), Some(5_000_000_000));
    // A newer press supersedes the one in flight, so the bar leads to the
    // newest target rather than snapping back to the old one.
    seek.pending = Some(9_000_000_000);
    assert_eq!(seek.target(), Some(9_000_000_000));
}

#[test]
fn the_key_map_is_the_one_people_already_know() {
    use iced::keyboard::key::Named;
    assert!(matches!(
        shortcut(&Key::Named(Named::Space)),
        Some(Message::TogglePause)
    ));
    assert!(matches!(
        shortcut(&Key::Named(Named::ArrowLeft)),
        Some(Message::SeekBy(-10))
    ));
    assert!(matches!(
        shortcut(&Key::Character("q".into())),
        Some(Message::Quit)
    ));
    assert!(matches!(
        shortcut(&Key::Character("s".into())),
        Some(Message::CycleSpeed)
    ));
    assert!(matches!(
        shortcut(&Key::Character("n".into())),
        Some(Message::Next)
    ));
    assert!(matches!(
        shortcut(&Key::Character("b".into())),
        Some(Message::Previous)
    ));
    assert!(matches!(
        shortcut(&Key::Character("p".into())),
        Some(Message::TogglePlaylist)
    ));
    assert!(matches!(
        shortcut(&Key::Character(".".into())),
        Some(Message::StepBy(1))
    ));
    assert!(matches!(
        shortcut(&Key::Character(",".into())),
        Some(Message::StepBy(-1))
    ));
    assert!(shortcut(&Key::Character("y".into())).is_none());
}

/// `s` walks the speeds and wraps, so one key reaches every rate (#280).
#[test]
fn the_speed_key_cycles_through_every_rate_and_wraps() {
    // The table is deliberately not sorted: 1x first, because that is
    // where a player starts and where a user most wants to get back to.
    // The cycle follows the table's own order.
    let mut speed = 1.0;
    let mut reached = Vec::new();
    for _ in SPEEDS {
        speed = seeking::next_speed(speed);
        reached.push(speed);
    }
    assert_eq!(reached, [1.25, 1.5, 2.0, 0.5, 1.0]);
    // A rate the desktop's media controls set, between two of these or past
    // them all.
    assert_eq!(seeking::next_speed(1.3), 1.5);
    assert_eq!(seeking::next_speed(3.0), 1.0);
    assert!(SPEEDS.iter().all(|s| *s > 0.0), "no reverse: see SPEEDS");
}

/// A speed chosen with nothing running to play at it is the next film's
/// (#939): the readout names a speed that is set.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_speed_chosen_with_nothing_running_is_kept() {
    let mut player = idle_player();
    let _ = player.update(Message::CycleSpeed);
    assert_eq!(player.speed, 1.25);
    assert_eq!(player.osd_label(), Some("Speed 1.25×"));

    // The film has run out: its pipeline is there, and its tasks are not.
    let mut player = playing_file();
    let deadline = Instant::now() + Duration::from_secs(20);
    while !player.ended {
        assert!(Instant::now() < deadline, "the file never ended");
        host_turn(&mut player).await;
    }
    let _ = player.update(Message::CycleSpeed);
    assert_eq!(player.speed, 1.25);
    assert_eq!(last_notice(&player), "");
}

/// Sound is muted away from 1x, and the readout says so (#939) — for a speed
/// remembered from the last run too, which nobody has just chosen.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_speed_without_sound_says_so() {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/tiny_h264_aac.mkv");
    let mut player = idle_player();
    player.options = Options {
        hwdec: engine::HwDec::Off,
        audio_device: "null".into(),
        sync: false,
        ..Options::default()
    };
    player.speed = 1.5;
    player.playlist.extend([path.clone()]);
    let _ = player.update(Message::PlayIndex(0));
    answer(
        &mut player,
        engine::probe(&path).map_err(|e| format!("{e:#}")),
    );
    if !player.has_audio() {
        // No ALSA configuration at all on this machine.
        eprintln!("skipped: {}", last_notice(&player));
        return;
    }
    assert_eq!(player.osd_label(), Some("Speed 1.5× · no sound"));
    let _ = player.update(Message::SpeedTo(1.0));
    assert_eq!(player.osd_label(), Some("Speed 1.0×"));
    player.engine.take().unwrap().teardown().await;
}

/// A rebuild plays at the speed the film had, and leaves the readout of the
/// key that asked for it up (#939).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rebuild_does_not_say_the_speed_again() {
    let mut player = playing_file();
    player.speed = 1.5;
    player.ended = true;
    player.aim(200_000_000);
    player.flash("Chapter 2");
    let _ = player.restart_if_ended(true);
    let path = player.playlist.entries()[0].location.path().unwrap();
    let probed = engine::probe(path).map_err(|e| format!("{e:#}"));
    answer(&mut player, probed);
    assert!(player.engine.is_some());
    assert_eq!(player.osd_label(), Some("Chapter 2"));
    player.engine.take().unwrap().teardown().await;
}

/// The rule that keeps two pipelines from being alive at once (#276).
///
/// `PipelineHandle` has no `Drop`: dropping one detaches its tasks and
/// leaves a live pipeline behind, sound device and all. So an engine
/// exists only in `Stage::Playing`, and every path out of it goes through
/// a teardown — of which there is never more than one.
#[test]
fn pressing_next_during_a_teardown_does_not_start_a_second_one() {
    assert_eq!(Stage::Playing.open(), Open::Teardown);
    // The second, third and tenth press all land here: the target is
    // replaced, nothing is spawned.
    assert_eq!(Stage::TearingDown { next: None }.open(), Open::Wait);
    assert_eq!(
        Stage::TearingDown {
            next: Some(request(7))
        }
        .open(),
        Open::Wait
    );
    // Nothing is running, so there is nothing to wind down first.
    assert_eq!(Stage::Idle.open(), Open::Probe);
    assert_eq!(Stage::Probing(request(1)).open(), Open::Probe);
}

/// An Iced task cannot be cancelled, so a superseded probe still answers.
#[test]
fn only_the_probe_being_waited_for_is_built() {
    let stage = Stage::Probing(request(4));
    assert!(stage.accepts_probe(4));
    assert!(!stage.accepts_probe(3), "an older request was superseded");
    assert!(!stage.accepts_probe(5), "and there is no newer one yet");

    // Nothing else accepts one at all — building while a pipeline is
    // running or winding down is the leak this prevents.
    assert!(!Stage::Playing.accepts_probe(4));
    assert!(!Stage::Idle.accepts_probe(4));
    assert!(!Stage::TearingDown { next: None }.accepts_probe(4));
}

/// A cloned message must be harmless, not an error (#276).
#[test]
fn a_probe_result_can_only_be_taken_once() {
    let cell = ProbeCell::new(Err("no".into()));
    let clone = cell.clone();
    assert!(cell.take().is_some());
    // The clone finds it emptied and does nothing, which is right: the
    // request it answers has already been dealt with.
    assert!(clone.take().is_none());
    assert!(cell.take().is_none());
}

/// One bad file in a directory is normal; a whole directory of them is
/// not a reason to spin forever (#276).
#[test]
fn skipping_stops_after_a_full_lap_of_failures() {
    // A single file has nowhere to skip to.
    assert!(!give_up(1, 1));
    assert!(!give_up(9, 1));
    // Part way through a list, keep going.
    assert!(!give_up(1, 3));
    assert!(!give_up(2, 3));
    // A full lap with nothing playable is the end of it.
    assert!(give_up(3, 3));
    assert!(give_up(4, 3));
}

fn request(seq: u64) -> Request {
    Request {
        seq,
        location: "f.mp4".into(),
        quality: None,
        low_latency: false,
        session: None,
        no_audio: false,
        audio: None,
        languages: Vec::new(),
        sign_in: None,
        twitch: false,
        offer: false,
    }
}

/// Stepping refuses rather than guessing (#281).
///
/// `Framerate::default()` is 30 fps, so "unknown" and "30" are the same
/// value on the buffer path — which is why the step size comes from the
/// container header and why `None` has to mean no.
#[test]
fn a_file_that_states_no_frame_rate_cannot_be_stepped() {
    let stream = |rate| engine::VideoStream {
        codec: engine::VideoCodecKind::H264,
        width: 64,
        height: 64,
        frame_rate: rate,
        bit_depth: None,
    };
    assert_eq!(stream(None).frame_duration(), None);
    assert_eq!(
        stream(Some(25.0)).frame_duration(),
        Some(Duration::from_millis(40))
    );
    // A container stating nonsense has said nothing useful.
    assert_eq!(stream(Some(0.0)).frame_duration(), None);
    assert_eq!(stream(Some(-24.0)).frame_duration(), None);
    assert_eq!(stream(Some(f64::NAN)).frame_duration(), None);
    assert_eq!(stream(Some(f64::INFINITY)).frame_duration(), None);
    // Past any real file, and the guard that keeps steps off zero.
    assert_eq!(stream(Some(100_000.0)).frame_duration(), None);
    assert!(stream(Some(1000.0)).frame_duration().is_some());
}

/// Where a step lands (#281).
#[test]
fn a_step_moves_by_exactly_one_frame_and_stops_at_the_ends() {
    let frame = Duration::from_millis(100);
    let two_seconds = ClockTime::from_nanos(2_000_000_000);

    // Forward and back, one frame at a time.
    assert_eq!(step_target(500_000_000, frame, 1, two_seconds), 600_000_000);
    assert_eq!(
        step_target(500_000_000, frame, -1, two_seconds),
        400_000_000
    );
    assert_eq!(step_target(500_000_000, frame, 4, two_seconds), 900_000_000);

    // The start is a floor, not a wrap.
    assert_eq!(step_target(50_000_000, frame, -1, two_seconds), 0);
    assert_eq!(step_target(0, frame, -10, two_seconds), 0);

    // The end is a ceiling, one nanosecond inside the duration.
    assert_eq!(
        step_target(1_950_000_000, frame, 1, two_seconds),
        1_999_999_999
    );

    // An unknown duration does not clamp to zero — that is the trap a
    // Segment-Duration-less MKV sets, and it would send every step to
    // the start of the file.
    assert_eq!(
        step_target(1_950_000_000, frame, 1, ClockTime::NONE),
        2_050_000_000
    );
}

/// Steps at 23.976 frames a second, over timestamps in nanoseconds and as
/// Matroska rounds them, to the millisecond: every step is one picture on,
/// or one back (#950). Aimed at the target itself, a step back from the
/// picture at 125 ms asks for 83.3 ms, and the picture at 83 is before that:
/// the same picture came up again, and the key stuck.
#[test]
fn a_step_is_one_picture_whatever_the_timestamps_were_rounded_to() {
    let frame = Duration::from_secs_f64(1_001.0 / 24_000.0);
    let exact = |n: u64| n * 1_001_000_000_000 / 24_000;
    let rounded = |n: u64| (exact(n) + 500_000) / 1_000_000 * 1_000_000;
    let early = (frame / 2).as_nanos() as u64;
    let mut stuck = 0;
    for stamps in [
        (0..5_000).map(exact).collect::<Vec<u64>>(),
        (0..5_000).map(rounded).collect(),
    ] {
        let shown = |aim: u64| stamps.partition_point(|pts| *pts < aim);
        for (n, &from) in stamps.iter().enumerate().take(4_999).skip(1) {
            for (frames, to) in [(1, n + 1), (-1, n - 1)] {
                let target = step_target(from as i64, frame, frames, ClockTime::NONE);
                assert_eq!(shown(target.saturating_sub(early)), to, "{frames} from {n}");
                stuck += u32::from(shown(target) != to);
            }
        }
    }
    assert!(stuck > 0, "the half frame is what this is about");
}

/// A wheel notch is an arrow key, and a touchpad flick is not a lurch.
#[test]
fn the_wheel_moves_the_volume_the_way_the_arrow_keys_do() {
    use iced::mouse::ScrollDelta;
    assert_eq!(volume_step(ScrollDelta::Lines { x: 0.0, y: 1.0 }), 2.0);
    assert_eq!(volume_step(ScrollDelta::Lines { x: 0.0, y: -1.0 }), -2.0);
    // Horizontal scrolling is not a volume gesture.
    assert_eq!(volume_step(ScrollDelta::Lines { x: 5.0, y: 0.0 }), 0.0);
    // Pixels: 50 to a notch.
    assert_eq!(volume_step(ScrollDelta::Pixels { x: 0.0, y: 50.0 }), 2.0);
    assert_eq!(volume_step(ScrollDelta::Pixels { x: 0.0, y: 25.0 }), 1.0);
    // An inertial flick is clamped rather than swinging the whole range.
    assert_eq!(volume_step(ScrollDelta::Pixels { x: 0.0, y: 5000.0 }), 6.0);
    assert_eq!(volume_step(ScrollDelta::Lines { x: 0.0, y: -40.0 }), -6.0);
}

/// A player with nothing open, as the window starts.
fn idle_player() -> Player {
    let args = Args::try_parse_from(["parallax-player"]).expect("no arguments parse");
    Player::boot(args, None).0
}

/// A player in the middle of a live stream: a real pipeline, fed by a
/// playlist on a local server that lists five segments and has not
/// ended. The site is returned so a test can move the broadcast along.
async fn live_player() -> (Player, stream::fixture::Site) {
    use stream::fixture;
    let site = fixture::site(&fixture::segments(6).await);
    site.lock().unwrap().insert(
        "/live/playlist.m3u8".into(),
        fixture::playlist(0, 5, &[], false),
    );
    let player = playing(&site, "/live/playlist.m3u8").await;
    (player, site)
}

/// A player playing what `site` serves at `path`.
async fn playing(site: &stream::fixture::Site, path: &str) -> Player {
    let addr = stream::fixture::serve(site.clone()).await;
    let url = format!("http://{addr}{path}");
    let probed = engine::probe_url(&url, &stream::StreamOptions::default())
        .await
        .expect("the stream opens");
    let options = Options {
        hwdec: engine::HwDec::Off,
        audio: false,
        sync: false,
        ..Options::default()
    };
    let mut player = idle_player();
    player.playlist.extend([Location::Url(url)]);
    player.playlist.select(0);
    player.engine = Some(Engine::build(probed, &options).expect("the pipeline builds"));
    player.stage = Stage::Playing;
    player
}

/// The host's frame half, by hand: take every frame the mailbox holds,
/// unpaced.
fn take_frames(player: &Player) {
    if let Some(engine) = &player.engine {
        while engine
            .mailbox
            .take_due(ClockTime::NONE, parallax_iced::DEFAULT_MAX_LATENESS)
            .is_some()
        {}
    }
}

/// One turn of a host, by hand: take the frames, wait a tick's interval,
/// and tick.
///
/// The tick comes an interval after the drain, as it can in a window
/// whose redraw and timer are separate. So the frames the sink delivers
/// with the end of the stream are usually still queued when the tick
/// reads that end from the bus and sets `player.ended`. A test that
/// counts what was presented takes them with [`take_frames`] once the
/// loop sees the end, and that drain is complete: the bus says `Eos`
/// only once every task has finished, so no frame arrives after it.
async fn host_turn(player: &mut Player) {
    take_frames(player);
    tokio::time::sleep(Duration::from_millis(10)).await;
    let _ = player.update(Message::Tick);
}

/// Answer the probe `player` is waiting for: open the Twitch recording at
/// `address` through a stand-in Twitch at `addr`, as `probe_url` would
/// through the real one.
async fn answer_probe(player: &mut Player, address: &str, addr: std::net::SocketAddr) {
    // Leaving a pipeline tears it down in a task the window runs; here the
    // engine went with the task, unrun, and what it would end with is said.
    if matches!(player.stage, Stage::TearingDown { .. }) {
        let _ = player.update(Message::TornDown);
    }
    let Stage::Probing(request) = &player.stage else {
        panic!("not probing: {:?}", player.stage);
    };
    let seq = request.seq;
    let client = parallax::elements::HttpClient::shared().unwrap();
    let resolver = twitch::Resolver::new(client.clone())
        .with_endpoints(format!("http://{addr}/gql"), format!("http://{addr}"));
    let target = twitch::Target::parse(address).expect("a Twitch address");
    let service = stream::Service::Twitch(target, resolver);
    let (source, description) = stream::probe_through(
        address,
        client,
        &stream::StreamOptions::default(),
        Some(service),
    )
    .await
    .expect("the recording opens");
    let probed = engine::Probed::stream(source, description);
    let _ = player.update(Message::Probed(seq, ProbeCell::new(Ok(probed))));
}

/// A player playing the H.264/AAC fixture file, as a freshly opened file
/// is: its track serial taken, nothing seeked yet.
fn playing_file() -> Player {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/tiny_h264_aac.mkv");
    let probed = engine::probe(&path).expect("the fixture probes");
    let mut player = idle_player();
    // The player's own, so that a rebuild opens no sound device either.
    player.options = Options {
        hwdec: engine::HwDec::Off,
        audio: false,
        sync: false,
        ..Options::default()
    };
    player.playlist.extend([Location::File(path)]);
    player.playlist.select(0);
    player.engine = Some(Engine::build(probed, &player.options).expect("the pipeline builds"));
    player.stage = Stage::Playing;
    player.track_serial = 1;
    player
}

/// What the desktop's media controls are shown (#318): nothing, then the
/// file — its name, where it is, how long, and that it can be moved in.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_media_controls_are_shown_what_is_open() {
    let idle = idle_player().remote_state();
    assert_eq!(idle.status, mpris::Status::Stopped);
    assert_eq!(idle.track, None);
    assert!(!idle.can_seek && !idle.can_next && !idle.can_previous);
    assert_eq!(idle.rates, (0.5, 2.0), "the slowest and fastest of SPEEDS");

    let mut player = playing_file();
    let state = player.remote_state();
    assert_eq!(state.status, mpris::Status::Playing);
    let track = state.track.expect("a track");
    assert_eq!(track.id, 1);
    assert_eq!(track.title, "tiny_h264_aac");
    assert!(
        track.url.as_deref().is_some_and(
            |u| u.starts_with("file:///") && u.ends_with("/tests/fixtures/tiny_h264_aac.mkv")
        ),
        "{:?}",
        track.url
    );
    // What the container states: a little over its two seconds.
    assert_eq!(
        track.length_us,
        Some((player.duration().nanos() / 1000) as i64)
    );
    assert!(
        track
            .length_us
            .is_some_and(|l| (2_000_000..2_100_000).contains(&l))
    );
    assert!(state.can_seek);

    player.paused = true;
    assert_eq!(player.remote_state().status, mpris::Status::Paused);
    player.ended = true;
    assert_eq!(player.remote_state().status, mpris::Status::Stopped);
}

/// A position is for the track it names: an answer about another one is
/// ignored, as is a position past the end (#318).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_remote_position_moves_only_the_track_it_names() {
    let mut player = playing_file();
    let at = |track: u64, at_us: i64| {
        Message::Remote(mpris::Command::SetPosition {
            track: mpris::track_path(track),
            at_us,
        })
    };
    let _ = player.update(at(2, 500_000));
    assert_eq!(player.seek.target(), None, "another track's position");
    let _ = player.update(at(1, 3_000_000));
    assert_eq!(player.seek.target(), None, "past the end");
    let _ = player.update(at(1, -1));
    assert_eq!(player.seek.target(), None, "before the start");
    let _ = player.update(at(1, 500_000));
    assert_eq!(player.seek.target(), Some(500_000_000));

    // A relative seek is the arrow keys' at any offset.
    let _ = player.update(Message::Remote(mpris::Command::Seek(250_000)));
    assert_eq!(player.seek.target(), Some(750_000_000));
}

/// Volume over the bus is linear, the player's is in dB: the two must
/// name the same level, and zero is a mute (#318).
#[test]
fn a_remote_volume_is_the_players_volume() {
    let mut player = idle_player();
    let _ = player.update(Message::Remote(mpris::Command::Volume(0.5)));
    assert!(
        (player.volume_db - -6.0206).abs() < 1e-3,
        "{}",
        player.volume_db
    );
    assert!(!player.muted);
    assert!((player.remote_state().volume - 0.5).abs() < 1e-6);

    let _ = player.update(Message::Remote(mpris::Command::Volume(0.0)));
    assert!(player.muted);
    assert_eq!(player.remote_state().volume, 0.0);
    assert!(
        (player.volume_db - -6.0206).abs() < 1e-3,
        "a mute keeps the level"
    );

    // Past the player's range is held at its top.
    let _ = player.update(Message::Remote(mpris::Command::Volume(10.0)));
    assert_eq!(player.volume_db, 6.0);
    assert!(!player.muted);

    // A value that is not a number is not a volume.
    for volume in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let _ = player.update(Message::Remote(mpris::Command::Volume(volume)));
        assert_eq!(player.volume_db, 6.0, "{volume}");
        assert!(!player.muted, "{volume}");
    }
}

/// Nor is it a rate, a position or anything else the bus can send.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_the_bus_sends_is_checked_before_it_is_used() {
    let mut player = playing_file();
    let before = player.notices.len();
    for rate in [f64::NAN, f64::INFINITY] {
        let _ = player.update(Message::Remote(mpris::Command::Rate(rate)));
        assert_eq!(player.speed, 1.0, "{rate}");
    }
    assert_eq!(player.notices.len(), before, "nothing was tried");

    assert_eq!(remote_position_ns(500_000), Some(500_000_000));
    assert_eq!(remote_position_ns(-1), None);
    assert_eq!(remote_position_ns(i64::MAX), None, "past the clock");
    let _ = player.update(Message::Remote(mpris::Command::SetPosition {
        track: mpris::track_path(1),
        at_us: i64::MAX,
    }));
    assert_eq!(player.seek.target(), None);
}

#[test]
fn the_remote_loop_status_is_the_repeat_mode() {
    let mut player = idle_player();
    use playlist::Repeat;
    for repeat in [Repeat::One, Repeat::All, Repeat::Off] {
        let _ = player.update(Message::Remote(mpris::Command::Loop(repeat)));
        assert_eq!(player.playlist.repeat, repeat);
        assert_eq!(player.remote_state().repeat, repeat);
    }
}

/// An address goes on the bus as opened — unless it carries a user and
/// password.
#[test]
fn credentials_stay_off_the_bus() {
    assert_eq!(
        remote_url(&Location::Url("https://twitch.tv/somebody".into())).as_deref(),
        Some("https://twitch.tv/somebody")
    );
    assert_eq!(
        remote_url(&Location::Url(
            "https://me:secret@cdn.example/live.m3u8".into()
        )),
        None
    );
    // An `@` further along is not a user.
    assert!(remote_url(&Location::Url("https://example.com/@channel/live".into())).is_some());
    // A query may be a token: none goes out.
    assert_eq!(
        remote_url(&Location::Url(
            "https://cdn.example/live.m3u8?token=x".into()
        )),
        None
    );
    assert_eq!(
        remote_url(&Location::File(PathBuf::from("/films/a b.mkv"))).as_deref(),
        Some("file:///films/a%20b.mkv")
    );
}

#[test]
fn the_media_keys_are_the_transport() {
    let key = |named| shortcut(&Key::Named(named));
    assert!(matches!(
        key(Named::MediaPlayPause),
        Some(Message::TogglePause)
    ));
    assert!(matches!(
        key(Named::MediaPlay),
        Some(Message::Remote(mpris::Command::Play))
    ));
    assert!(matches!(
        key(Named::MediaPause),
        Some(Message::Remote(mpris::Command::Pause))
    ));
    assert!(matches!(
        key(Named::MediaStop),
        Some(Message::Remote(mpris::Command::Stop))
    ));
    assert!(matches!(key(Named::MediaTrackNext), Some(Message::Next)));
    assert!(matches!(
        key(Named::MediaTrackPrevious),
        Some(Message::Previous)
    ));
    assert!(matches!(
        key(Named::MediaFastForward),
        Some(Message::SeekBy(10))
    ));
    assert!(matches!(
        key(Named::MediaRewind),
        Some(Message::SeekBy(-10))
    ));
}

fn last_notice(player: &Player) -> &str {
    player
        .notices
        .back()
        .map_or("", |notice| notice.text.as_str())
}

/// The seek keys, the frame step and the speed control do nothing on a
/// live stream — and say so, because a key that silently does nothing
/// looks like a broken key.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_live_stream_refuses_what_it_cannot_do_and_says_why() {
    let (mut player, _site) = live_player().await;
    assert!(player.live());
    assert!(player.live_badge().unwrap().starts_with("● LIVE"));
    assert_eq!(player.duration(), ClockTime::NONE);

    let _ = player.update(Message::SeekBy(-10));
    assert!(
        last_notice(&player).contains("live stream") && last_notice(&player).contains("wound back"),
        "{}",
        last_notice(&player)
    );
    assert_eq!(player.seek.target(), None, "nothing was aimed at");

    let before = player.notices.len();
    let _ = player.update(Message::StepBy(1));
    assert_eq!(player.notices.len(), before + 1);
    assert!(last_notice(&player).contains("stepped"));

    // A digit goes to a part of the film, and this has none.
    let _ = player.update(Message::SeekTo(0.5));
    assert!(
        last_notice(&player).contains("live stream") && last_notice(&player).contains("part"),
        "{}",
        last_notice(&player)
    );
    assert_eq!(player.seek.target(), None);

    for message in [Message::SpeedTo(2.0), Message::CycleSpeed] {
        let _ = player.update(message);
        assert_eq!(player.speed, 1.0);
        assert!(last_notice(&player).contains("speed"));
        assert_eq!(player.osd_label(), None, "no speed is announced");
    }

    // Pausing is the one transport control a live stream has.
    let _ = player.update(Message::TogglePause);
    assert!(player.paused);
    let _ = player.update(Message::TogglePause);
    assert!(!player.paused);

    player.engine.take().unwrap().teardown().await;
}

/// → on a live stream is "take me to where the broadcast is now" —
/// what a viewer who paused wants next. It is a seek, not a rebuild:
/// the pipeline that was playing goes on playing, from the live edge,
/// and what lay between is never fetched.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_forward_key_puts_a_live_stream_back_at_its_edge() {
    use stream::fixture;
    let site = fixture::site(&fixture::segments(14).await);
    let list = |listed| fixture::playlist(0, listed, &[], false);
    site.lock()
        .unwrap()
        .insert("/live/playlist.m3u8".into(), list(5));
    let mut player = playing(&site, "/live/playlist.m3u8").await;

    // Joined at segment 2 of five, and paused there; the broadcast
    // goes on to fourteen. Nothing has slid out of the window, so
    // nothing but the viewer says "skip ahead".
    let _ = player.update(Message::TogglePause);
    assert!(player.paused);
    site.lock()
        .unwrap()
        .insert("/live/playlist.m3u8".into(), list(14));

    let _ = player.update(Message::SeekBy(10));
    assert!(!player.paused, "going live is watching live");
    assert_eq!(
        player.osd.as_ref().map(|(label, _)| label.as_str()),
        Some("Live")
    );
    assert!(matches!(player.stage, Stage::Playing), "not a rebuild");
    assert!(player.notices.is_empty(), "{:?}", last_notice(&player));
    // A held key is one jump, not thirty playlist requests a second.
    let jumped = player.live_jump;
    let _ = player.update(Message::SeekBy(10));
    assert_eq!(player.live_jump, jumped);

    // Three back from the end of fourteen is segment 11: the picture
    // gets there, and nothing from segments 6 to 10 is ever shown.
    let second = |n: u64| ClockTime::from_secs(n);
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut shown = Vec::new();
    while shown.last().is_none_or(|pts| *pts < second(11)) {
        assert!(
            Instant::now() < deadline,
            "never got to the edge: {shown:?}"
        );
        if let Some(engine) = &player.engine {
            while let Some(paced) = engine
                .mailbox
                .take_due(ClockTime::NONE, parallax_iced::DEFAULT_MAX_LATENESS)
            {
                shown.push(paced.frame.data.metadata().pts);
            }
        }
        let _ = player.update(Message::Tick);
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let between: Vec<_> = shown
        .iter()
        .filter(|pts| (second(6)..second(11)).contains(*pts))
        .collect();
    assert!(between.is_empty(), "played on the way: {between:?}");
    let hls = player.engine.as_ref().unwrap().hls.clone().unwrap();
    assert!(hls.media_sequence() >= Some(11));
    assert_eq!(hls.segments_skipped(), 0);

    player.engine.take().unwrap().teardown().await;
}

/// Changing quality rebuilds the pipeline, and the rebuild asks for the
/// stream in the session it was playing in — the playlist it was opened
/// from goes with the request. Choosing the entry again does not: that
/// is opening it, and an opening is a new session.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_quality_change_stays_in_the_streams_session() {
    use stream::fixture;
    let site = fixture::site(&fixture::segments(6).await);
    {
        let mut files = site.lock().unwrap();
        files.insert(
            "/live/master.m3u8".into(),
            b"#EXTM3U\n\
              #EXT-X-STREAM-INF:BANDWIDTH=900000,RESOLUTION=160x120,CODECS=\"avc1.42001f\"\n\
              playlist.m3u8\n\
              #EXT-X-STREAM-INF:BANDWIDTH=400000,RESOLUTION=80x60,CODECS=\"avc1.42001f\"\n\
              low.m3u8\n"
                .to_vec(),
        );
        for name in ["playlist", "low"] {
            files.insert(
                format!("/live/{name}.m3u8"),
                fixture::playlist(0, 5, &[], false),
            );
        }
    }
    let mut player = playing(&site, "/live/master.m3u8").await;
    assert_eq!(player.qualities().len(), 2);
    let next = |player: &Player| match &player.stage {
        Stage::TearingDown {
            next: Some(request),
        } => request.clone(),
        other => panic!("not rebuilding: {other:?}"),
    };

    let _ = player.update(Message::SelectQuality(Some("lowest".into())));
    let request = next(&player);
    assert_eq!(request.quality.as_deref(), Some("lowest"));
    let session = request.session.expect("the playlist it was opened from");
    assert_eq!(session.playlist().variants.len(), 2);

    // Nor does a second rebuild leave it, asked for before the first is done.
    let _ = player.reopen_current();
    assert!(next(&player).session.is_some(), "the same session");

    let _ = player.update(Message::PlayIndex(0));
    assert!(next(&player).session.is_none(), "an opening, not a rebuild");

    // A session is one address's. Left over — however that came about —
    // it is not what another entry is opened from, and it does not
    // outlive the attempt that passed it by.
    let stream = player.playlist.entries()[0].location.clone();
    let other = Location::Url("https://example.com/other/master.m3u8".into());
    player.playlist.extend([other]);
    player.session = Some((stream.clone(), session.clone()));
    let _ = player.update(Message::PlayIndex(1));
    assert!(next(&player).session.is_none(), "another stream's session");
    assert!(player.session.is_none());
    // Nor does one survive a request that could not be made.
    player.session = Some((stream, session));
    let _ = player.play(99);
    assert!(player.session.is_none());
}

/// A broadcast that stops is a stream that has ended: said in those
/// words, as information — not an error, and not a reason to start the
/// same address again because "repeat" is on.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_live_stream_that_ends_is_over_not_failed() {
    use stream::fixture;
    let (mut player, site) = live_player().await;
    player.playlist.repeat = playlist::Repeat::One;
    site.lock().unwrap().insert(
        "/live/playlist.m3u8".into(),
        fixture::playlist(0, 6, &[], true),
    );

    let deadline = Instant::now() + Duration::from_secs(30);
    while !player.ended {
        assert!(Instant::now() < deadline, "the end never arrived");
        host_turn(&mut player).await;
    }
    assert_eq!(player.status, "the stream has ended");
    assert!(player.paused, "the transport offers Play");
    assert!(
        matches!(player.stage, Stage::Playing),
        "nothing was reopened"
    );
    assert!(
        player
            .notices
            .iter()
            .all(|notice| notice.level != Level::Error),
        "an ending is not an error"
    );
    assert!(
        player
            .notices
            .iter()
            .any(|n| n.text == "The stream has ended")
    );

    player.engine.take().unwrap().teardown().await;
}

/// A live stream paused until its window has moved on is rejoined at
/// the live edge when it resumes — and says so, because the picture
/// jumps and the viewer should know it was not a fault.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_live_stream_paused_past_its_window_rejoins_at_the_edge() {
    use stream::fixture;
    let site = fixture::site(&fixture::segments(12).await);
    let list = |first, listed, ended| fixture::playlist_of(first, listed, &[], ended, 0.2);
    site.lock()
        .unwrap()
        .insert("/live/playlist.m3u8".into(), list(0, 5, false));
    let addr = fixture::serve(site.clone()).await;
    let url = format!("http://{addr}/live/playlist.m3u8");
    let probed = engine::probe_url(&url, &stream::StreamOptions::default())
        .await
        .unwrap();
    let options = Options {
        hwdec: engine::HwDec::Off,
        audio: false,
        sync: false,
        ..Options::default()
    };
    let mut player = idle_player();
    player.playlist.extend([Location::Url(url)]);
    player.playlist.select(0);
    player.engine = Some(Engine::build(probed, &options).unwrap());
    player.stage = Stage::Playing;

    let _ = player.update(Message::TogglePause);
    assert!(player.paused);
    // While it is paused the broadcast goes on, and then stops: what the
    // player joined at (segments 2 to 4) is long out of the window.
    site.lock()
        .unwrap()
        .insert("/live/playlist.m3u8".into(), list(8, 4, true));
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let _ = player.update(Message::TogglePause);
    assert!(!player.paused);

    let deadline = Instant::now() + Duration::from_secs(30);
    while !player.ended {
        assert!(Instant::now() < deadline, "the stream never ended");
        host_turn(&mut player).await;
    }
    // The frames delivered with the end, which the tick that saw it left.
    take_frames(&player);
    assert!(
        player
            .notices
            .iter()
            .any(|n| n.text.contains("fell behind") && n.text.contains("the live edge")),
        "{:?}",
        player.notices.iter().map(|n| &n.text).collect::<Vec<_>>()
    );
    let engine = player.engine.take().unwrap();
    // What was already in hand (2, 3, 4), then three from the edge
    // (9, 10, 11): six seconds of picture, none of it from in between.
    let stats = engine.mailbox.stats();
    assert_eq!(stats.presented, 6 * u64::from(fixture::FPS), "{stats:?}");
    let hls = engine.hls.clone().unwrap();
    assert_eq!(hls.segments_skipped(), 4, "5 to 8 were never asked for");
    engine.teardown().await;
}

/// The network goes away and comes back. The stream is not over and the
/// run has not failed: the source keeps asking, the player says what is
/// happening while it does, and the picture carries on when it can.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_live_stream_survives_the_playlist_going_away() {
    use stream::fixture;
    let (mut player, site) = live_player().await;
    // The playlist answers 404 from here on: the origin is unreachable.
    let playlist = site.lock().unwrap().remove("/live/playlist.m3u8");
    assert!(playlist.is_some());

    let said = |player: &Player, what: &str| {
        player
            .notices
            .iter()
            .any(|notice| notice.text.contains(what))
    };

    let deadline = Instant::now() + Duration::from_secs(30);
    while !said(&player, "playlist reload failed") {
        assert!(Instant::now() < deadline, "the failure was never reported");
        host_turn(&mut player).await;
    }
    // Said as a warning, with the run still going.
    assert!(!player.ended, "an unreachable playlist is not the end");
    assert!(matches!(player.stage, Stage::Playing));
    assert!(
        player
            .notices
            .iter()
            .all(|notice| notice.level != Level::Error),
        "and not an error"
    );

    // It comes back, with what was broadcast meanwhile, and then ends.
    site.lock().unwrap().insert(
        "/live/playlist.m3u8".into(),
        fixture::playlist(0, 6, &[], true),
    );
    while !player.ended {
        assert!(Instant::now() < deadline, "the stream never resumed");
        host_turn(&mut player).await;
    }
    // The frames delivered with the end, which the tick that saw it left.
    take_frames(&player);
    assert_eq!(player.status, "the stream has ended");
    let engine = player.engine.take().unwrap();
    // Joined at 2 of 0..5; segment 5 arrived after the outage.
    let stats = engine.mailbox.stats();
    assert_eq!(
        stats.presented,
        4 * u64::from(fixture::FPS),
        "nothing was lost to the outage: {stats:?}"
    );
    assert_eq!(engine.hls.as_ref().unwrap().segments_skipped(), 0);
    engine.teardown().await;
}

/// A quality is chosen for the stream it was chosen on. `720p60` is one
/// channel's name for one of its variants; carried over to the next
/// address opened it would be refused, or mean something else.
#[test]
fn a_quality_belongs_to_the_stream_it_was_chosen_for() {
    let asked = |player: &Player| match &player.stage {
        Stage::Probing(request) => request.quality.clone(),
        other => panic!("not probing: {other:?}"),
    };
    let streams = || {
        [
            Location::Url("https://example.com/a/master.m3u8".into()),
            Location::Url("https://example.com/b/master.m3u8".into()),
        ]
    };

    let mut player = idle_player();
    open_now(&mut player, Then::Play, streams().into());
    assert_eq!(asked(&player), None, "nothing chosen: the best");
    assert!(player.quality_is_auto());

    let _ = player.update(Message::SelectQuality(Some("720p60".into())));
    assert_eq!(asked(&player).as_deref(), Some("720p60"));
    assert!(!player.quality_is_auto());

    // The next stream starts from nothing chosen.
    let _ = player.update(Message::PlayIndex(1));
    assert_eq!(asked(&player), None);
    assert!(player.quality_is_auto());
    // And the first one still has its choice when it is come back to.
    let _ = player.update(Message::PlayIndex(0));
    assert_eq!(asked(&player).as_deref(), Some("720p60"));

    // "Auto" is the way back.
    let _ = player.update(Message::SelectQuality(None));
    assert_eq!(asked(&player).as_deref(), Some("best"));
    assert!(player.quality_is_auto());

    // A quality given on the command line is every stream's starting
    // point — and Auto undoes that too, for the stream it is chosen on.
    let args = Args::try_parse_from(["parallax-player", "--quality", "480"]).unwrap();
    let mut player = Player::boot(args, None).0;
    open_now(&mut player, Then::Play, streams().into());
    assert_eq!(asked(&player).as_deref(), Some("480"));
    assert!(!player.quality_is_auto());
    let _ = player.update(Message::SelectQuality(None));
    assert_eq!(asked(&player).as_deref(), Some("best"));
    let _ = player.update(Message::PlayIndex(1));
    assert_eq!(asked(&player).as_deref(), Some("480"));
}

/// A Twitch clip's files are offered as a stream's qualities are (#504),
/// and choosing one asks for it: a clip is resolved anew when it is
/// reopened, so the entry's choice is all the next probe needs.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_clips_qualities_are_in_the_menu_and_a_choice_asks_for_it() {
    let mut player = playing_file();
    assert!(player.qualities().is_empty(), "a file comes in one quality");
    let offered = vec![
        engine::Quality {
            name: "1080p60".into(),
            height: Some(1080),
            playing: true,
        },
        engine::Quality {
            name: "360p30".into(),
            height: Some(360),
            playing: false,
        },
    ];
    player.engine.as_mut().unwrap().source.about.qualities = offered.clone();
    assert_eq!(player.qualities(), offered);
    assert!(player.quality_is_auto());

    let _ = player.update(Message::SelectQuality(Some("360p30".into())));
    match &player.stage {
        Stage::TearingDown {
            next: Some(request),
        } => assert_eq!(request.quality.as_deref(), Some("360p30")),
        other => panic!("not rebuilding: {other:?}"),
    }
}

/// A language chosen from the menu is the stream's it was chosen on, and
/// the viewer's languages go with every request.
#[test]
fn an_audio_rendition_belongs_to_the_stream_it_was_chosen_for() {
    let asked = |player: &Player| match &player.stage {
        Stage::Probing(request) => (request.audio.clone(), request.languages.clone()),
        other => panic!("not probing: {other:?}"),
    };
    let streams = || {
        [
            Location::Url("https://example.com/a/master.m3u8".into()),
            Location::Url("https://example.com/b/master.m3u8".into()),
        ]
    };

    let args = Args::try_parse_from(["parallax-player", "--audio-lang", "fr,pt-BR"]).unwrap();
    let mut player = Player::boot(args, None).0;
    open_now(&mut player, Then::Play, streams().into());
    let french = vec!["fr".to_string(), "pt-BR".to_string()];
    assert_eq!(asked(&player), (None, french.clone()));

    let _ = player.update(Message::SelectAudio("English - original".into()));
    assert_eq!(
        asked(&player),
        (Some("English - original".into()), french.clone())
    );
    // The next stream starts from nothing chosen.
    let _ = player.update(Message::PlayIndex(1));
    assert_eq!(asked(&player), (None, french.clone()));
    // And the first one still has its choice when it is come back to.
    let _ = player.update(Message::PlayIndex(0));
    assert_eq!(asked(&player).0.as_deref(), Some("English - original"));

    // What is not a language tag is refused, not silently never matched.
    assert!(Args::try_parse_from(["parallax-player", "--audio-lang", "french"]).is_err());
}

/// "Languages I Understand…" (#929): typed once, used from the next
/// address opened and remembered; the command line's win for their run, until some are typed in it.
#[test]
fn the_languages_the_viewer_understands_are_typed_once() {
    let state = tempfile::tempdir().unwrap();
    recent::keep_state_in(state.path());
    let args = |line: &[&str]| {
        Args::try_parse_from(std::iter::once(&"parallax-player").chain(line)).unwrap()
    };
    let mut player = Player::boot(args(&[]), None).0;
    player.persist = true;

    let _ = player.update(Message::EditLanguages);
    assert_eq!(player.languages_input.as_deref(), Some(""));
    // A word is not a code: it says so, and the line stays to be put right.
    let _ = player.update(Message::LanguagesEdited("fr, english".into()));
    let _ = player.update(Message::LanguagesSubmitted);
    assert!(last_notice(&player).contains("english"));
    assert_eq!(player.languages_input.as_deref(), Some("fr, english"));
    assert!(player.languages.is_empty());

    let _ = player.update(Message::LanguagesEdited("fr, en".into()));
    let _ = player.update(Message::LanguagesSubmitted);
    assert_eq!(player.languages_input, None);
    assert_eq!(player.stream.languages, ["fr", "en"]);
    let saved = settings::load();
    assert_eq!(saved.languages, ["fr", "en"]);
    assert_eq!(args(&[]).stream_options(&saved).languages, ["fr", "en"]);
    assert_eq!(
        args(&["--audio-lang", "de"])
            .stream_options(&saved)
            .languages,
        ["de"]
    );

    // It opens on what is set, Escape changes nothing, and emptied it goes
    // back to the system's.
    let _ = player.update(Message::EditLanguages);
    assert_eq!(player.languages_input.as_deref(), Some("fr, en"));
    let _ = player.update(Message::LanguagesEdited("de".into()));
    let _ = player.update(Message::Escape);
    assert_eq!(player.languages_input, None);
    assert_eq!(player.languages, ["fr", "en"]);
    let _ = player.update(Message::EditLanguages);
    let _ = player.update(Message::LanguagesEdited(String::new()));
    let _ = player.update(Message::LanguagesSubmitted);
    assert_eq!(player.stream.languages, stream::system_languages());
    assert!(settings::load().languages.is_empty());

    // Typed over the command line's, they are in use at once; cleared, the
    // command line's are again.
    let mut player = Player::boot(args(&["--audio-lang", "de"]), None).0;
    for (typed, used) in [("fr", "fr"), ("", "de")] {
        let _ = player.update(Message::EditLanguages);
        let _ = player.update(Message::LanguagesEdited(typed.into()));
        let _ = player.update(Message::LanguagesSubmitted);
        assert_eq!(player.stream.languages, [used]);
    }
}

/// "Open Location…" takes an address, and while it is being typed the
/// key map is off: it is made of letters, and so is an address.
#[test]
fn typing_an_address_does_not_press_the_keys_it_is_made_of() {
    let mut player = idle_player();
    let (key, modifiers) = Hotkey::Ctrl("l").event();
    assert!(matches!(
        shortcut_with(&key, modifiers),
        Some(Message::OpenLocation)
    ));
    let _ = player.update(Message::OpenLocation);
    assert_eq!(player.location_input.as_deref(), Some(""));

    // `q` quits and `f` goes fullscreen — from the key map. Not from here.
    for letter in ["q", "f", "o", " "] {
        assert!(shortcut_while_typing(&Key::Character(letter.into())).is_none());
    }
    assert!(matches!(
        shortcut_while_typing(&Key::Named(Named::Escape)),
        Some(Message::Escape)
    ));
    // And a chord that is not the player's does not fall through to its
    // letter: Ctrl+F is somebody else's business, not `f`.
    assert!(shortcut_with(&Key::Character("f".into()), Modifiers::CTRL).is_none());

    let _ = player.update(Message::LocationEdited("twitch.tv/somebody".into()));
    assert_eq!(player.location_input.as_deref(), Some("twitch.tv/somebody"));
    // Escape puts the line away and nothing else: the window stays.
    let _ = player.update(Message::Escape);
    assert_eq!(player.location_input, None);

    // Enter opens what was typed, as an address, at the front.
    let _ = player.update(Message::OpenLocation);
    let _ = player.update(Message::LocationEdited(" twitch.tv/somebody ".into()));
    let _ = player.update(Message::LocationSubmitted);
    assert_eq!(player.location_input, None);
    // It is opened as anything is: listed on a blocking thread first,
    // since a typed path may be a folder — that answer, given here.
    let typed = vec![typed_location(" twitch.tv/somebody ").unwrap()];
    let seq = player.listings;
    let _ = player.update(Message::Listed(Then::Play, seq, Ok(folder::expand(typed))));
    let entry = player.playlist.current_entry().expect("it was opened");
    assert_eq!(
        entry.location,
        Location::Url("https://twitch.tv/somebody".into())
    );
    assert_eq!(entry.label(), "twitch.tv/somebody");
    assert_eq!(player.status, "opening twitch.tv/somebody…");

    // An empty line opens nothing.
    let mut player = idle_player();
    let _ = player.update(Message::OpenLocation);
    let _ = player.update(Message::LocationSubmitted);
    assert_eq!(player.listings, 0);
    assert_eq!(typed_location("  "), None);

    // A path typed there is remembered by where it is (#938).
    let here = std::env::current_dir().unwrap();
    assert_eq!(
        typed_location("films/a.mkv"),
        Some(Location::File(here.join("films/a.mkv")))
    );
}

/// Ctrl+V opens what is on the clipboard, an address or a file (#940).
#[test]
fn an_address_on_the_clipboard_opens() {
    let (key, modifiers) = Hotkey::Ctrl("v").event();
    assert!(matches!(
        shortcut_with(&key, modifiers),
        Some(Message::Paste)
    ));
    // In the address line it is the text field's own.
    assert!(shortcut_while_typing(&key).is_none());

    let here = env!("CARGO_MANIFEST_DIR");
    for opens in [
        " https://youtu.be/aqz-KE-bpKQ\n".to_string(),
        "\n\nyoutu.be/aqz-KE-bpKQ\nand more".to_string(),
        format!("{here}/Cargo.toml"),
        // A folder opens too.
        here.to_string(),
    ] {
        let mut player = idle_player();
        let _ = player.update(Message::Pasted(Some(opens.clone())));
        assert_eq!(player.listings, 1, "{opens:?}");
        assert_eq!(last_notice(&player), "");
    }

    // As Ctrl+L does, it puts an open menu away.
    let mut player = idle_player();
    player.menu = Some(Menu::Main);
    let _ = player.update(Message::Paste);
    assert_eq!(player.menu, None);

    // Anything else is refused without being shown: a clipboard may hold
    // a password.
    for refused in [Some("hello there".to_string()), Some(" \n".into()), None] {
        let mut player = idle_player();
        let _ = player.update(Message::Pasted(refused));
        assert_eq!(player.listings, 0);
        assert_eq!(
            last_notice(&player),
            "The clipboard holds no address or file to open"
        );
    }
}

/// A dropped or handed-over address is played, not looked for on disk;
/// a subtitle file beside it is still a subtitle file.
#[test]
fn addresses_and_files_are_told_apart_when_opened() {
    let (subtitles, films) = split_subtitles(vec![
        Location::Url("https://example.com/live/master.m3u8".into()),
        "film.mkv".into(),
        "film.en.srt".into(),
        // An address that ends like a subtitle is still an address.
        Location::Url("https://example.com/subs.srt".into()),
    ]);
    assert_eq!(subtitles, [PathBuf::from("film.en.srt")]);
    assert_eq!(films.len(), 3);

    let parsed = Args::try_parse_from([
        "parallax-player",
        "https://example.com/a.m3u8",
        "twitch.tv/somebody",
        "film.mkv",
        "--quality",
        "720p60",
    ])
    .unwrap();
    assert_eq!(
        parsed.files,
        [
            Location::Url("https://example.com/a.m3u8".into()),
            Location::Url("https://twitch.tv/somebody".into()),
            Location::File("film.mkv".into()),
        ]
    );
    assert_eq!(
        parsed
            .stream_options(&settings::Settings::default())
            .quality
            .as_deref(),
        Some("720p60")
    );
}

/// The sign-in (#506): the command line's for this run, else the one
/// remembered; a browser yt-dlp does not read, or a cookies path the
/// settings cannot hold, is refused when parsed.
#[test]
fn the_sign_in_is_the_command_lines_else_the_remembered_one() {
    let remembered = signin::SignIn::browser("firefox:/home/me/.config/mozilla/firefox").ok();
    let saved = settings::Settings {
        sign_in: remembered.clone(),
        twitch: Some("Somebody".into()),
        ..settings::Settings::default()
    };
    let plain = Args::try_parse_from(["parallax-player"]).unwrap();
    assert_eq!(plain.stream_options(&saved).sign_in, remembered);
    assert!(plain.stream_options(&saved).twitch);
    assert!(!plain.stream_options(&settings::Settings::default()).twitch);

    let flagged =
        Args::try_parse_from(["parallax-player", "--cookies-from-browser", "chromium"]).unwrap();
    assert_eq!(
        flagged.stream_options(&saved).sign_in,
        signin::SignIn::browser("chromium").ok()
    );
    let file = Args::try_parse_from(["parallax-player", "--cookies", "/tmp/c.txt"]).unwrap();
    assert_eq!(
        file.stream_options(&saved).sign_in,
        signin::SignIn::cookies("/tmp/c.txt".into()).ok()
    );

    assert!(
        Args::try_parse_from(["parallax-player", "--cookies-from-browser", "netscape"]).is_err()
    );
    // Nor a cookies file the settings could not hold: said at once, not
    // dropped for the remembered sign-in.
    assert!(Args::try_parse_from(["parallax-player", "--cookies", "/tmp/a\nb.txt"]).is_err());
    assert!(
        Args::try_parse_from([
            "parallax-player",
            "--cookies-from-browser",
            "firefox",
            "--cookies",
            "/tmp/c.txt"
        ])
        .is_err(),
        "one or the other"
    );
}

/// Choosing in the Accounts panel (#506) is what the next address is
/// opened as, and what is remembered; an answer to a check that another
/// has overtaken is dropped.
#[test]
fn a_sign_in_chosen_in_the_panel_is_what_streams_are_opened_as() {
    let mut player = idle_player();
    let _ = player.update(Message::ToggleAccounts);
    assert!(player.accounts.open);
    assert_eq!(
        player.accounts.youtube,
        accounts::Check::Unknown,
        "nothing to check"
    );

    let firefox = signin::SignIn::browser("firefox:/home/me/.config/mozilla/firefox").ok();
    let _ = player.update(Message::SignInWith(firefox.clone()));
    assert_eq!(player.stream.sign_in, firefox);
    assert_eq!(player.settings().sign_in, firefox, "remembered");
    assert_eq!(player.accounts.youtube, accounts::Check::Checking);

    // The viewer checks again before the first answer is back: the first
    // answer is stale.
    let first = player.accounts.checks;
    let _ = player.update(Message::CheckSignIn);
    let _ = player.update(Message::SignInChecked(first, Err("stale".into())));
    assert_eq!(player.accounts.youtube, accounts::Check::Checking);
    let _ = player.update(Message::SignInChecked(player.accounts.checks, Ok(())));
    assert_eq!(player.accounts.youtube, accounts::Check::SignedIn);

    // What a probe is asked with.
    player
        .playlist
        .extend([Location::Url("https://youtu.be/aqz-KE-bpKQ".into())]);
    let _ = player.update(Message::PlayIndex(0));
    match &player.stage {
        Stage::Probing(request) => assert_eq!(request.sign_in, firefox),
        other => panic!("not probing: {other:?}"),
    }

    let _ = player.update(Message::SignInWith(None));
    assert_eq!(player.stream.sign_in, None);
    assert_eq!(player.accounts.youtube, accounts::Check::Unknown);

    // Escape closes the panel before it does anything else.
    let _ = player.update(Message::Escape);
    assert!(!player.accounts.open);

    // A run signed in from the command line, already checked: choosing
    // that same sign-in in the panel makes it the remembered one, and asks
    // nothing again.
    let mut player = idle_player();
    let cookies = signin::SignIn::cookies("/home/me/cookies.txt".into()).ok();
    player.stream.sign_in = cookies.clone();
    player.accounts.youtube = accounts::Check::SignedIn;
    assert_eq!(player.settings().sign_in, None);
    let _ = player.update(Message::SignInWith(cookies.clone()));
    assert_eq!(player.settings().sign_in, cookies, "remembered");
    assert_eq!(
        player.accounts.youtube,
        accounts::Check::SignedIn,
        "not asked again"
    );
}

/// Twitch (#507): signing in needs a browser chosen; what it found is
/// remembered and what streams are asked with; an answer overtaken by
/// another ask is dropped; signing out is at once.
#[test]
fn signing_in_to_twitch_is_remembered_and_used() {
    let mut player = idle_player();
    let _ = player.update(Message::TwitchSignIn);
    assert!(
        matches!(&player.accounts.twitch, accounts::Work::Failed(why) if why.contains("choose")),
        "{:?}",
        player.accounts.twitch
    );

    player.stream.sign_in = signin::SignIn::browser("firefox").ok();
    let _ = player.update(Message::TwitchSignIn);
    assert_eq!(player.accounts.twitch, accounts::Work::Busy);
    let first = player.accounts.twitch_asks;
    let viewer = twitch::Viewer {
        login: "somebody".into(),
        display_name: "Somebody".into(),
    };
    // Asked again before the first answer came: the first is stale.
    let _ = player.update(Message::TwitchSignIn);
    let _ = player.update(Message::TwitchSignedIn(first, Err("stale".into())));
    assert_eq!(player.accounts.twitch, accounts::Work::Busy);
    let _ = player.update(Message::TwitchSignedIn(
        player.accounts.twitch_asks,
        Ok(viewer),
    ));
    assert_eq!(player.twitch.as_deref(), Some("Somebody"));
    assert!(player.stream.twitch);
    assert_eq!(player.settings().twitch.as_deref(), Some("Somebody"));
    assert_eq!(player.accounts.twitch, accounts::Work::Idle);

    player
        .playlist
        .extend([Location::Url("https://twitch.tv/somebody".into())]);
    let _ = player.update(Message::PlayIndex(0));
    match &player.stage {
        Stage::Probing(request) => assert!(request.twitch),
        other => panic!("not probing: {other:?}"),
    }

    // Signed out here at once; the keyring would not forget the session,
    // and that is offered again — then forgotten.
    let _ = player.update(Message::TwitchSignOut);
    assert_eq!(player.twitch, None);
    assert!(!player.stream.twitch);
    assert_eq!(player.settings().twitch, None);
    let _ = player.update(Message::TwitchSignedOut(
        player.accounts.twitch_asks,
        Err("the keyring did not answer within 150 s".into()),
    ));
    assert!(
        matches!(&player.accounts.twitch, accounts::Work::LeftBehind(why) if why.contains("150 s")),
        "{:?}",
        player.accounts.twitch
    );
    assert_eq!(player.twitch, None, "still signed out here");
    let _ = player.update(Message::TwitchSignOut);
    assert_eq!(player.accounts.twitch, accounts::Work::Busy);
    let _ = player.update(Message::TwitchSignedOut(
        player.accounts.twitch_asks,
        Ok(()),
    ));
    assert_eq!(player.accounts.twitch, accounts::Work::Idle);
}

/// The Twitch line's buttons (#507): signed in, the notices' "sign in again
/// under Accounts" has a button to press, beside Sign out.
#[test]
fn signed_in_to_twitch_the_panel_offers_to_sign_in_again() {
    let labels = |twitch: Option<&str>, work: accounts::Work, sign_in: Option<signin::SignIn>| {
        ui::panels::twitch_buttons(&twitch.map(str::to_string), &work, &sign_in)
            .into_iter()
            .map(|(label, message)| (label, message.is_some()))
            .collect::<Vec<_>>()
    };
    let firefox = Some(signin::SignIn::Browser("firefox".into()));
    assert_eq!(
        labels(Some("Somebody"), accounts::Work::Idle, firefox.clone()),
        [
            ("Sign in again".to_string(), true),
            ("Sign out".to_string(), true)
        ]
    );
    assert_eq!(
        labels(Some("Somebody"), accounts::Work::Idle, None),
        [("Sign out".to_string(), true)]
    );
    assert_eq!(
        labels(
            None,
            accounts::Work::LeftBehind("x".into()),
            firefox.clone()
        ),
        [("Forget it".to_string(), true)]
    );
    assert_eq!(
        labels(None, accounts::Work::Idle, None),
        [("Sign in".to_string(), false)]
    );
}

#[test]
fn a_failed_check_says_what_to_do() {
    let refused = youtube::YoutubeError::Refused(
        "Login details are needed to download this content. Use --cookies-from-browser or \
         --cookies for the authentication. See  https://github.com/yt-dlp/yt-dlp/wiki/FAQ"
            .into(),
    );
    assert!(accounts::why_not_signed_in(&refused).starts_with("not signed in there"));
    let unreadable = youtube::YoutubeError::Refused(
        "could not find firefox cookies database in '/home/me/x'".into(),
    );
    assert_eq!(
        accounts::why_not_signed_in(&unreadable),
        "YouTube: could not find firefox cookies database in '/home/me/x'"
    );
}

#[test]
fn a_menu_button_opens_its_menu_and_closes_it_again() {
    let mut player = idle_player();
    let _ = player.update(Message::OpenMenu(Menu::Main));
    assert_eq!(player.menu, Some(Menu::Main));
    // Pressing the same button again is how a popover is put away.
    let _ = player.update(Message::OpenMenu(Menu::Main));
    assert_eq!(player.menu, None);
    // Another button swaps one menu for the other: one at a time.
    let _ = player.update(Message::OpenMenu(Menu::Main));
    let _ = player.update(Message::OpenMenu(Menu::Volume));
    assert_eq!(player.menu, Some(Menu::Volume));
    let _ = player.update(Message::CloseMenu);
    assert_eq!(player.menu, None);
}

#[test]
fn choosing_a_menu_entry_closes_the_menu_and_does_it() {
    let mut player = idle_player();
    let _ = player.update(Message::OpenMenu(Menu::Main));
    let _ = player.update(Message::FromMenu(Box::new(Message::ToggleShortcuts)));
    assert_eq!(player.menu, None);
    assert!(player.show_shortcuts);
}

/// Escape takes away the nearest thing first: the menu, then the
/// shortcuts sheet — and only then leaves (or quits).
#[test]
fn escape_closes_the_nearest_thing_first() {
    let mut player = idle_player();
    let _ = player.update(Message::ToggleShortcuts);
    let _ = player.update(Message::OpenMenu(Menu::Main));

    let _ = player.update(Message::Escape);
    assert_eq!(player.menu, None, "the menu goes first");
    assert!(player.show_shortcuts, "the sheet is still up");

    let _ = player.update(Message::Escape);
    assert!(!player.show_shortcuts, "then the sheet");
}

/// With nothing left to close, Escape does nothing (#325): it backs out
/// of things, and a stray press must not close the film.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn escape_never_closes_the_window() {
    let mut player = playing_file();
    let _ = player.update(Message::ToggleAbout);
    let _ = player.update(Message::Escape);
    assert!(!player.show_about, "the About sheet is a thing to close");
    let task = player.update(Message::Escape);
    assert_eq!(task.units(), 0, "and then nothing: no exit");
    assert!(player.engine.is_some());

    let task = idle_player().update(Message::Escape);
    assert_eq!(task.units(), 0, "nor from the start page");
}

/// One sheet on screen at a time: opening one closes the other.
#[test]
fn the_sheets_take_turns() {
    let mut player = idle_player();
    let _ = player.update(Message::ToggleShortcuts);
    let _ = player.update(Message::ToggleAbout);
    assert!(player.show_about && !player.show_shortcuts);
    let _ = player.update(Message::ToggleShortcuts);
    assert!(player.show_shortcuts && !player.show_about);
}

/// The keys #325 added: F11, Ctrl+Q, Home/End, Shift+←/→.
#[test]
fn the_keys_other_players_have_are_here_too() {
    let key = |key: Key, modifiers| shortcut_with(&key, modifiers);
    assert!(matches!(
        key(Key::Named(Named::F11), Modifiers::empty()),
        Some(Message::ToggleFullscreen)
    ));
    assert!(matches!(
        key(Key::Character("q".into()), Modifiers::CTRL),
        Some(Message::Quit)
    ));
    assert!(matches!(
        key(Key::Named(Named::Home), Modifiers::empty()),
        Some(Message::JumpTo(Edge::Start))
    ));
    assert!(matches!(
        key(Key::Named(Named::End), Modifiers::empty()),
        Some(Message::JumpTo(Edge::End))
    ));
    assert!(matches!(
        key(Key::Named(Named::ArrowLeft), Modifiers::SHIFT),
        Some(Message::SeekFine(-1))
    ));
    assert!(matches!(
        key(Key::Named(Named::ArrowRight), Modifiers::SHIFT),
        Some(Message::SeekFine(1))
    ));
    // A chord with more in it is somebody else's.
    assert!(
        key(
            Key::Named(Named::ArrowLeft),
            Modifiers::SHIFT | Modifiers::CTRL
        )
        .is_none()
    );
    assert!(
        key(
            Key::Named(Named::ArrowRight),
            Modifiers::SHIFT | Modifiers::ALT
        )
        .is_none()
    );
    assert!(
        key(
            Key::Character("q".into()),
            Modifiers::CTRL | Modifiers::SHIFT
        )
        .is_none()
    );
    // Without Shift the arrows are still the ten-second ones.
    assert!(matches!(
        key(Key::Named(Named::ArrowRight), Modifiers::empty()),
        Some(Message::SeekBy(10))
    ));
}

/// #505's acceptance: a recording opened through its page, left part-way
/// and opened again, offers to resume where it was left, and accepting
/// lands there — held until it does, so nothing of the opening plays. An
/// address naming a start (`t=`) starts there instead, and offers nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_recording_opened_again_resumes_where_it_was_left() {
    use stream::fixture;
    let state = tempfile::tempdir().unwrap();
    recent::keep_state_in(state.path());

    // A finished recording of 20 one-second segments, behind a stand-in
    // Twitch: the recorded answer's shape (`twitch.rs`), cut to what is read.
    let segments = fixture::segments(20).await;
    let site = fixture::Site::default();
    {
        let mut files = site.lock().unwrap();
        for (n, segment) in segments.iter().enumerate() {
            files.insert(format!("/vod/seg/{n}.ts"), segment.clone());
        }
        files.insert("/vod/123.m3u8".into(), fixture::playlist(0, 20, &[], true));
        let claims = serde_json::json!({
            "authorization": {"forbidden": false, "reason": ""},
            "chansub": {"restricted_bitrates": []},
            "expires": 1796038625,
            "vod_id": 123,
        });
        let answer = serde_json::json!({"data": {
            "video": {
                "title": "Stage 2",
                "owner": {"displayName": "PGL"},
                "game": {"displayName": "Counter-Strike"},
            },
            "videoPlaybackAccessToken": {"value": claims.to_string(), "signature": "0123"},
        }});
        files.insert("/gql".into(), answer.to_string().into_bytes());
    }
    let addr = fixture::serve(site).await;

    let mut player = idle_player();
    player.options = Options {
        hwdec: engine::HwDec::Off,
        audio: false,
        sync: false,
        ..Options::default()
    };
    let page = "https://www.twitch.tv/videos/123";
    player.playlist.extend([Location::Url(page.into())]);

    // Opened the first time: nothing to offer.
    let _ = player.update(Message::PlayIndex(0));
    answer_probe(&mut player, page, addr).await;
    assert!(matches!(player.stage, Stage::Playing));
    assert_eq!(player.resume_offer, None);

    // Left at 12 s: opening it again is what leaves it, and remembers where.
    player.position = ClockTime::from_secs(12);
    let _ = player.update(Message::PlayIndex(0));
    assert_eq!(
        recent::position_of(&recent::load(), &Location::Url(page.into())),
        Some(12_000)
    );
    answer_probe(&mut player, page, addr).await;
    assert_eq!(
        player.resume_offer,
        Some(12_000_000_000),
        "the offer names it"
    );
    assert!(player.paused, "held while the viewer decides");

    // Accepted: a seek to 12 s, held until it lands, then playing — and the
    // first picture after the seek's flush is from there.
    let landed = player.seeks_landed.0;
    let _ = player.update(Message::Resume(true));
    assert!(player.paused, "still held: the seek is on its way");
    let shown = first_after_the_seek(&mut player, landed).await;
    assert_eq!(
        player.seeks_landed.1, 12_000_000,
        "landed where it was left"
    );
    assert_eq!(shown, ClockTime::from_secs(12));

    // The same recording at `t=15`: it starts there, and offers nothing,
    // though a position is still remembered for it.
    let at_fifteen = "https://www.twitch.tv/videos/123?t=15s";
    player.position = ClockTime::from_secs(13);
    player.playlist.extend([Location::Url(at_fifteen.into())]);
    let landed = player.seeks_landed.0;
    let _ = player.update(Message::PlayIndex(1));
    assert_eq!(
        recent::position_of(&recent::load(), &Location::Url(at_fifteen.into())),
        Some(13_000),
        "one video, however its address is spelt"
    );
    answer_probe(&mut player, at_fifteen, addr).await;
    assert_eq!(player.resume_offer, None, "the address outranks the offer");
    let shown = first_after_the_seek(&mut player, landed).await;
    assert_eq!(player.seeks_landed.1, 15_000_000);
    assert_eq!(shown, ClockTime::from_secs(15));
    // The recents keep the video, not the start: opened from there, it
    // offers to resume again.
    let kept = &recent::load()[0];
    assert_eq!(kept.location, Location::Url(page.into()));

    // A start past the end of the recording is no start: the offer, as
    // though the address named none.
    let past_the_end = "https://www.twitch.tv/videos/123?t=1h";
    player.position = ClockTime::from_secs(14);
    player.playlist.extend([Location::Url(past_the_end.into())]);
    let _ = player.update(Message::PlayIndex(2));
    answer_probe(&mut player, past_the_end, addr).await;
    assert_eq!(player.resume_offer, Some(14_000_000_000));
}

/// Present what the player's pipeline makes until a seek has landed after
/// `landed` and playing has resumed; then the time of the first picture
/// after the seek's flush, which comes up while the pipeline is still held
/// (#950). A test has no widget to drain the mailbox, and
/// a full one stops the pipeline; what is taken here ignores the clock, so
/// what the opening made before the flush comes out too, and is skipped by
/// its generation.
async fn first_after_the_seek(player: &mut Player, landed: u64) -> ClockTime {
    let before = player
        .engine
        .as_ref()
        .expect("playing")
        .mailbox
        .generation();
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut first = None;
    loop {
        assert!(Instant::now() < deadline, "the seek never landed");
        let engine = player.engine.as_ref().expect("playing");
        while let Some(paced) = engine
            .mailbox
            .take_due(ClockTime::NONE, parallax_iced::DEFAULT_MAX_LATENESS)
        {
            if paced.generation > before {
                first.get_or_insert(paced.frame.data.metadata().pts);
            }
        }
        if let Some(first) = first
            && player.seeks_landed.0 > landed
            && !player.paused
        {
            return first;
        }
        let _ = player.update(Message::Tick);
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// A `.ts` file opens at its place too (#947). The seek is sent before the
/// demuxer has read anything, so what it goes by is what the probe read: with
/// nothing to go by it was refused, and the film started at its beginning.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_transport_stream_opens_at_its_place() {
    // Null packets bring each second to 1.5 MB, a broadcast's rate. As the
    // encoder writes it, the first read would hold seconds of the film, and
    // the demuxer could place the seek after that one read.
    let mut null = [0xFF; 188];
    null[..4].copy_from_slice(&[0x47, 0x1F, 0xFF, 0x10]);
    let mut stream = Vec::new();
    for second in stream::fixture::segments(8).await {
        let packets = second.as_chunks::<188>().0;
        for packet in packets {
            stream.extend_from_slice(packet);
            for _ in 0..8_000 / packets.len() {
                stream.extend_from_slice(&null);
            }
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let film = dir.path().join("film.ts");
    std::fs::write(&film, stream).unwrap();

    let mut player = idle_player();
    player.options = Options {
        hwdec: engine::HwDec::Off,
        audio: false,
        sync: false,
        ..Options::default()
    };
    player.playlist.extend([film.clone()]);
    let _ = player.play(0);
    let at = 5_000_000_000;
    player.resume_at = Some(ResumeAt { at, play: true });
    answer(
        &mut player,
        engine::probe(&film).map_err(|e| format!("{e:#}")),
    );
    assert!(matches!(player.stage, Stage::Playing));

    let shown = first_after_the_seek(&mut player, 0).await;
    assert_eq!(player.seeks_landed.1, 5_000_000);
    // Placed by byte rate, to the nearest keyframe of one a second.
    let off = shown.nanos().abs_diff(at);
    assert!(off <= 1_500_000_000, "{shown} is the first picture");
}

/// Resuming, or changing a track, goes on where it was (#937) and not at the
/// next keyframe: a Matroska file's own snap is forward, and here there is a
/// keyframe every 500 ms.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_held_seek_lands_on_the_frame_it_was_left_at() {
    let mut player = playing_file();
    let landed = player.seeks_landed.0;
    player.seek_held(600_000_000, true);
    assert_eq!(
        first_after_the_seek(&mut player, landed).await,
        ClockTime::from_millis(600)
    );
}

/// A pipeline that cannot be sought, rebuilt to stay paused, stays paused:
/// it used to be let go, as one that is to play is (#950). A live stream is
/// one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_cannot_be_sought_is_still_held() {
    let (mut player, _site) = live_player().await;
    let held = |player: &Player| {
        let handle_paused = player.engine.as_ref().unwrap().handle().is_paused();
        assert_eq!(player.paused, handle_paused);
        handle_paused
    };
    for at in [0, 600_000_000] {
        player.seek_held(at, false);
        assert!(held(&player), "at {at}");
    }
    player.seek_held(600_000_000, true);
    assert!(!held(&player), "and one that is to play does");

    // A step after its end does not start it again.
    player.ended = true;
    let _ = player.update(Message::StepBy(-1));
    assert!(last_notice(&player).contains("stepped"));
    assert_eq!(player.resume_at, None);
    assert!(player.engine.is_some());
    player.engine.take().unwrap().teardown().await;
}

/// One turn of a window: take the pictures that are due, as the video widget
/// does, wait, and tick.
async fn window_turn(player: &mut Player) {
    if let Some(engine) = &player.engine
        && let Some(clock) = engine.mailbox.clock()
    {
        let lateness = parallax_iced::DEFAULT_MAX_LATENESS;
        while engine.mailbox.take_due(clock.now(), lateness).is_some() {}
    }
    tokio::time::sleep(Duration::from_millis(5)).await;
    let _ = player.update(Message::Tick);
}

/// How many pictures have been on screen, and the time of the last one, in
/// milliseconds.
fn on_screen(player: &Player) -> (u64, Option<u64>) {
    let Some(engine) = &player.engine else {
        return (0, None);
    };
    let last = engine.mailbox.last_presented();
    let pts = last.map(|paced| paced.frame.data.metadata().pts.nanos() / 1_000_000);
    (engine.mailbox.stats().presented, pts)
}

/// Turn the window until `count` pictures have been on screen.
async fn until_shown(player: &mut Player, count: u64, what: &str) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while on_screen(player).0 < count {
        assert!(Instant::now() < deadline, "no picture: {what}");
        window_turn(player).await;
    }
}

/// Turn the window for a while.
async fn look_on(player: &mut Player, ms: u64) {
    let until = Instant::now() + Duration::from_millis(ms);
    while Instant::now() < until {
        window_turn(player).await;
    }
}

/// The fixture file (ten pictures a second, two seconds of it, a keyframe
/// every five), played at its own speed for a moment and paused.
async fn paused_file() -> Player {
    let mut player = playing_file();
    player.options.sync = true;
    let path = player.playlist.entries()[0].location.path().unwrap();
    let probed = engine::probe(path).expect("the fixture probes");
    player.engine = Some(Engine::build(probed, &player.options).expect("the pipeline builds"));
    until_shown(&mut player, 4, "playback").await;
    let _ = player.update(Message::TogglePause);
    look_on(&mut player, 60).await;
    player
}

/// A seek while paused brings one picture, and the film stays paused (#950):
/// the step keys, a digit, an arrow, and the bar, which sends what a digit
/// does.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_seek_while_paused_shows_its_picture() {
    let mut player = paused_file().await;
    let mut at = on_screen(&player).1.unwrap();
    for frames in [1, 1, 1, -1, -1, -1, -1, 1] {
        let (count, _) = on_screen(&player);
        let _ = player.update(Message::StepBy(frames));
        until_shown(&mut player, count + 1, "a step").await;
        look_on(&mut player, 60).await;
        at = at.saturating_add_signed(100 * i64::from(frames));
        assert_eq!(on_screen(&player), (count + 1, Some(at)), "by {frames}");
        assert!(player.paused);
    }
    // Which keyframe a coarse seek picks is the container's affair. The
    // picture is the one the position names.
    for message in [
        Message::SeekTo(0.7),
        Message::SeekTo(0.2),
        Message::SeekBy(-10),
        Message::SeekFine(1),
        Message::JumpTo(Edge::Start),
    ] {
        let (count, _) = on_screen(&player);
        let what = format!("{message:?}");
        let _ = player.update(message);
        until_shown(&mut player, count + 1, &what).await;
        look_on(&mut player, 60).await;
        let place = player.position.nanos() / 1_000_000;
        assert_eq!(on_screen(&player), (count + 1, Some(place)), "{what}");
        assert!(player.paused, "{what}");
    }
    let (count, _) = on_screen(&player);
    let _ = player.update(Message::TogglePause);
    until_shown(&mut player, count + 3, "playback after the resume").await;
    player.engine.take().unwrap().teardown().await;
}

/// The key held down (#950): each step waits for the picture of the one
/// before, so there is something to see on the way and not only at the end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_held_step_key_shows_pictures_on_the_way() {
    let mut player = paused_file().await;
    let (count, at) = on_screen(&player);
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut steps = 0;
    while on_screen(&player).0 < count + 3 {
        assert!(Instant::now() < deadline, "{:?}", on_screen(&player));
        // The key does not repeat past the end of the film.
        if steps < 12 {
            let _ = player.update(Message::StepBy(1));
            steps += 1;
        }
        look_on(&mut player, 30).await;
    }
    let last = at.unwrap() + 100 * steps;
    while on_screen(&player).1 != Some(last) {
        assert!(Instant::now() < deadline, "{:?}", on_screen(&player));
        window_turn(&mut player).await;
    }
    assert!(player.paused);
    player.engine.take().unwrap().teardown().await;
}

/// Ticks are 50 ms apart and the picture comes between two of them. The next
/// press counts from that picture, not from the place aimed at, which is
/// half a frame ahead of it: `.` showed the same picture twice, and `,` left
/// one out (#950).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_step_counts_from_a_picture_no_tick_has_seen() {
    let mut player = paused_file().await;
    let mut at = on_screen(&player).1.unwrap();
    for frames in [1, 1, 1, -1, -1, -1, 1] {
        let (count, _) = on_screen(&player);
        let _ = player.update(Message::StepBy(frames));
        let deadline = Instant::now() + Duration::from_secs(20);
        // The seek is reported done, and its place read, with no picture yet.
        while player.seek.in_flight.is_some() || player.seek.pending.is_some() {
            assert!(Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(1)).await;
            let _ = player.update(Message::Tick);
        }
        while on_screen(&player).0 == count {
            assert!(Instant::now() < deadline, "no picture");
            let mailbox = &player.engine.as_ref().unwrap().mailbox;
            let now = mailbox.clock().unwrap().now();
            let _ = mailbox.take_due(now, parallax_iced::DEFAULT_MAX_LATENESS);
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        at = at.saturating_add_signed(100 * i64::from(frames));
        assert_eq!(on_screen(&player).1, Some(at), "by {frames}");
    }
    player.engine.take().unwrap().teardown().await;
}

/// `.` past the last picture has nothing to show, however often it is
/// pressed: `,` then goes back one from the picture still there.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_step_back_from_where_there_is_no_picture_counts_from_the_last() {
    let mut player = paused_file().await;
    let (count, _) = on_screen(&player);
    player.seek_held(1_900_000_000, false);
    until_shown(&mut player, count + 1, "the last picture").await;
    for _ in 0..2 {
        let _ = player.update(Message::StepBy(1));
        look_on(&mut player, 1_100).await;
        assert_eq!(on_screen(&player), (count + 1, Some(1_900)));
    }
    let _ = player.update(Message::StepBy(-1));
    until_shown(&mut player, count + 2, "a step back").await;
    assert_eq!(on_screen(&player).1, Some(1_800));
    player.engine.take().unwrap().teardown().await;
}

/// A step back over a dropped frame brings up the picture it started from.
/// The next press goes on back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_step_back_gets_past_a_gap() {
    let mut player = paused_file().await;
    let (count, _) = on_screen(&player);
    player.seek_held(1_000_000_000, false);
    until_shown(&mut player, count + 1, "a picture").await;
    look_on(&mut player, 60).await;
    assert_eq!(on_screen(&player).1, Some(1_000));
    // As though `,` had been pressed here and aimed at 900, where this film
    // had none.
    player.seek.stepped_from = Some(1_000_000_000);
    player.seek.landed = Some(900_000_000);
    assert_eq!(player.step_origin(1), 1_000_000_000);
    let _ = player.update(Message::StepBy(-1));
    until_shown(&mut player, count + 2, "a step back").await;
    assert_eq!(on_screen(&player).1, Some(800));
    player.engine.take().unwrap().teardown().await;
}

/// A track changed after a step has landed and before its picture is there:
/// the film comes back at the picture stepped to.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_track_changed_before_a_steps_picture_keeps_the_step() {
    let mut player = paused_file().await;
    let at = on_screen(&player).1.unwrap();
    let _ = player.update(Message::StepBy(1));
    let deadline = Instant::now() + Duration::from_secs(20);
    while player.seek.target().is_some() {
        assert!(Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(1)).await;
        let _ = player.update(Message::Tick);
    }
    let _ = player.reopen_current();
    let expected = ResumeAt {
        at: (at + 100) * 1_000_000,
        play: false,
    };
    assert_eq!(player.resume_at, Some(expected));
}

/// A step from the last picture has none to show. The film stays open and
/// paused there, the list does not go on, and a step back works.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_step_at_the_last_picture_does_not_open_the_next_film() {
    let mut player = paused_file().await;
    player.playlist.extend([Location::File("next.mkv".into())]);
    let (count, _) = on_screen(&player);
    let _ = player.update(Message::JumpTo(Edge::End));
    look_on(&mut player, 400).await;
    let _ = player.update(Message::StepBy(-1));
    until_shown(&mut player, count + 1, "a step back from the end").await;
    for _ in 0..3 {
        let _ = player.update(Message::StepBy(1));
        look_on(&mut player, 400).await;
    }
    assert_eq!(player.playlist.current(), Some(0));
    assert!(player.paused && !player.ended);
    assert!(matches!(player.stage, Stage::Playing));
    let (count, _) = on_screen(&player);
    let _ = player.update(Message::SeekTo(0.0));
    until_shown(&mut player, count + 1, "the start").await;
    player.engine.take().unwrap().teardown().await;
}

/// Changing a track of a paused film rebuilds it with its picture on screen,
/// at a place or at the very start, and nothing of it is ever played (#950):
/// it used to run for a picture, without sound, and pause again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_paused_rebuild_shows_one_picture_and_never_plays() {
    for at in [0, 700] {
        let mut player = paused_file().await;
        // With a soundtrack this time, on ALSA's device that is none: a sink
        // that must stay silent. Without ALSA the film is built without one.
        player.options.audio = true;
        player.options.audio_device = "null".into();
        let (count, _) = on_screen(&player);
        let _ = player.update(Message::StepBy(1));
        until_shown(&mut player, count + 1, "a step").await;
        player.engine.take().unwrap().teardown().await;
        player.engine = None;
        player.stage = Stage::Idle;
        let _ = player.restart_at(at * 1_000_000, false);
        let Stage::Probing(request) = &player.stage else {
            panic!("not probing: {:?}", player.stage);
        };
        let seq = request.seq;
        let probed = engine::probe(request.location.path().unwrap()).unwrap();
        let _ = player.update(Message::Probed(seq, ProbeCell::new(Ok(probed))));
        assert!(player.paused, "from the start");
        assert!(player.engine.as_ref().unwrap().handle().is_paused());
        let deadline = Instant::now() + Duration::from_secs(20);
        while on_screen(&player).0 == 0 {
            assert!(Instant::now() < deadline, "no picture at {at}");
            window_turn(&mut player).await;
            assert!(player.paused && player.engine.as_ref().unwrap().handle().is_paused());
        }
        look_on(&mut player, 200).await;
        assert_eq!(on_screen(&player), (1, Some(at)));
        assert!(player.paused && player.engine.as_ref().unwrap().handle().is_paused());
        let _ = player.update(Message::TogglePause);
        // That device's clock races, so the pictures come too late to be
        // shown: playing is seen by the film getting to its end.
        while !player.ended {
            assert!(Instant::now() < deadline, "it does not play from {at}");
            window_turn(&mut player).await;
        }
        player.engine.take().unwrap().teardown().await;
    }
}

/// A rebuild that stays paused goes to a place with a picture (#937): the
/// sound runs on past the last one, and an accurate seek to where the sound
/// is would show nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_paused_rebuild_goes_no_further_than_the_picture() {
    let last = 1_900_000_000;
    let select = || Message::SelectTrack(engine::TrackKind::Audio, 2);
    for (message, ended, at) in [
        (Message::StepBy(-1), true, last - 100_000_000),
        (Message::StepBy(1), true, last),
        (select(), true, last),
        // Paused in the tail, before the end.
        (select(), false, last),
    ] {
        let mut player = playing_file();
        let deadline = Instant::now() + Duration::from_secs(20);
        while !player.ended {
            assert!(Instant::now() < deadline, "the file never ended");
            let mailbox = &player.engine.as_ref().expect("playing").mailbox;
            while mailbox
                .take_due(ClockTime::NONE, parallax_iced::DEFAULT_MAX_LATENESS)
                .is_some()
            {}
            let _ = player.update(Message::Tick);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        player.ended = ended;
        // Where the sound sink leaves the position.
        player.position = ClockTime::from_millis(2_020);
        let what = format!("{message:?}, ended: {ended}");
        let _ = player.update(message);
        assert_eq!(
            player.resume_at,
            Some(ResumeAt { at, play: false }),
            "{what}"
        );
    }
}

/// A fine seek lands on the frame; Home and End go to the ends.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_fine_seek_is_accurate_and_the_ends_are_the_ends() {
    let mut player = playing_file();
    let _ = player.update(Message::SeekFine(1));
    assert_eq!(player.seek.target(), Some(1_000_000_000));
    assert!(
        player.seek.accurate,
        "a second would snap back to its keyframe"
    );
    let _ = player.update(Message::SeekFine(-1));
    assert_eq!(player.seek.target(), Some(0));

    let _ = player.update(Message::JumpTo(Edge::End));
    let total = player.duration().nanos();
    assert_eq!(player.seek.target(), Some(total - 1));
    assert!(!player.seek.accurate, "the coarse seeks stay coarse");
    let _ = player.update(Message::JumpTo(Edge::Start));
    assert_eq!(player.seek.target(), Some(0));
}

/// A double-click is fullscreen and nothing else: the two presses in it
/// do not pause and resume the film (#325). A single click still pauses,
/// once it is known to be one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_double_click_does_not_pause_on_the_way_to_fullscreen() {
    let mut player = playing_file();
    let _ = player.update(Message::VideoPressed);
    let _ = player.update(Message::VideoPressed);
    let _ = player.update(Message::VideoDoubleClicked);
    assert!(player.fullscreen);
    // The interval passes for both presses.
    let _ = player.update(Message::ClickSettled(1));
    let _ = player.update(Message::ClickSettled(2));
    assert!(!player.paused, "neither press was a click");

    let task = player.update(Message::VideoPressed);
    assert_eq!(task.units(), 1, "the press waits out the interval");
    assert!(!player.paused, "not yet");
    let _ = player.update(Message::ClickSettled(3));
    assert!(player.paused, "then it was a click");
    // A stale settle — an older press — does nothing.
    let _ = player.update(Message::ClickSettled(2));
    assert!(player.paused);
}

/// A soundtrack chosen in another film is not this one's (#937): the menu
/// ticks the one that plays.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_left_over_choice_leaves_the_playing_soundtrack_ticked() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../tests/fixtures/tiny_h264_aac_ac3_srt.mkv");
    let mut player = idle_player();
    player.options = Options {
        hwdec: engine::HwDec::Off,
        audio: false,
        sync: false,
        audio_track: Some(9),
        ..Options::default()
    };
    let probed = engine::probe(&path).expect("the fixture probes");
    let engine = Engine::build(probed, &player.options).expect("the pipeline builds");
    player.engine = Some(engine);
    let sound = engine::TrackKind::Audio;
    let ids: Vec<u64> = player.tracks(sound).map(|track| track.id).collect();
    let [aac, ac3] = ids[..] else {
        panic!("two soundtracks: {ids:?}")
    };
    assert_eq!(player.track_in_force(sound), Some(ac3), "the default");
    player.options.audio_track = Some(aac);
    assert_eq!(player.track_in_force(sound), Some(aac), "one it has");
}

/// `Open` or `Enqueue` as the window sends it, then the listing its
/// blocking task would have answered with.
fn open_now(player: &mut Player, then: Then, items: Vec<Location>) {
    let message = match then {
        Then::Play => Message::Open(items.clone()),
        Then::Queue => Message::Enqueue(items.clone()),
    };
    let _ = player.update(message);
    let seq = player.listings;
    let _ = player.update(Message::Listed(then, seq, Ok(folder::expand(items))));
}

/// Listings answer in the order they finish (#325): an open overtaken by
/// a newer one is queued behind it, and a listing that failed says so.
#[test]
fn the_last_thing_opened_is_what_plays() {
    let mut player = idle_player();
    let _ = player.update(Message::Open(vec!["slow-folder.mkv".into()]));
    let _ = player.update(Message::Open(vec!["quick.mkv".into()]));
    let listed = |name: &str| {
        Ok(folder::Listed {
            items: vec![name.into()],
            ..folder::Listed::default()
        })
    };
    let _ = player.update(Message::Listed(Then::Play, 2, listed("quick.mkv")));
    let _ = player.update(Message::Listed(Then::Play, 1, listed("slow-folder.mkv")));
    let names: Vec<_> = player
        .playlist
        .entries()
        .iter()
        .map(|e| e.label())
        .collect();
    assert_eq!(names, ["quick.mkv", "slow-folder.mkv"]);
    assert_eq!(player.playlist.current(), Some(0), "the newer one plays");

    let _ = player.update(Message::Listed(Then::Play, 3, Err("it panicked".into())));
    assert_eq!(last_notice(&player), "it panicked");
}

/// A folder opens as the videos in it (#325).
#[test]
fn a_folder_opens_as_its_videos() {
    let dir = tempfile::tempdir().unwrap();
    for name in ["2.mkv", "10.mkv", "1.mkv", "cover.jpg"] {
        std::fs::write(dir.path().join(name), b"").unwrap();
    }
    let mut player = idle_player();
    open_now(
        &mut player,
        Then::Queue,
        vec![Location::File(dir.path().into())],
    );
    let names: Vec<_> = player
        .playlist
        .entries()
        .iter()
        .map(|e| e.label())
        .collect();
    assert_eq!(names, ["1.mkv", "2.mkv", "10.mkv"]);

    let empty = tempfile::tempdir().unwrap();
    open_now(
        &mut player,
        Then::Queue,
        vec![Location::File(empty.path().into())],
    );
    assert_eq!(player.playlist.entries().len(), 3);
    assert!(
        last_notice(&player).starts_with("no videos in"),
        "{}",
        last_notice(&player)
    );
}

/// "Open…" and a drop play what they were given; they do not queue it
/// behind what is playing — which looked exactly like the dialog failing.
#[test]
fn opening_plays_the_file_rather_than_queueing_it() {
    let mut player = idle_player();
    open_now(&mut player, Then::Queue, vec!["a.mp4".into()]);
    assert_eq!(player.playlist.current(), Some(0));

    open_now(
        &mut player,
        Then::Play,
        vec!["b.mp4".into(), "c.mp4".into()],
    );
    assert_eq!(player.playlist.current(), Some(1), "b plays now");
    assert_eq!(player.playlist.entries().len(), 3, "c is queued after it");
    assert!(!player.drop_hover, "a drop ends the drag highlight");
}

#[test]
fn the_remaining_time_is_a_toggle() {
    let mut player = idle_player();
    assert!(!player.show_remaining, "the length is the default");
    let _ = player.update(Message::ToggleRemaining);
    assert!(player.show_remaining);
    let _ = player.update(Message::ToggleRemaining);
    assert!(!player.show_remaining);
}

#[test]
fn repeat_starts_at_one_when_asked_on_the_command_line() {
    let args = Args::try_parse_from(["parallax-player", "--repeat"]).unwrap();
    assert_eq!(
        Player::boot(args, None).0.playlist.repeat,
        playlist::Repeat::One
    );
    assert_eq!(idle_player().playlist.repeat, playlist::Repeat::Off);
}

/// 0 to 9 go to that many tenths of the film (#940).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_digits_go_to_tenths_of_the_film() {
    let digit = |d: &str| shortcut(&Key::Character(d.into()));
    assert!(matches!(digit("0"), Some(Message::SeekTo(f)) if f == 0.0));
    assert!(matches!(digit("5"), Some(Message::SeekTo(f)) if f == 0.5));
    assert!(matches!(digit("9"), Some(Message::SeekTo(f)) if f == 0.9));

    let mut player = playing_file();
    let total = player.duration_ns();
    assert!(total > 0);
    let _ = player.update(digit("5").unwrap());
    assert_eq!(player.seek.target(), Some(total / 2));

    // No length, so no tenths of it: said, as End says it.
    player.seek = SeekState::default();
    player.engine.as_mut().unwrap().source.duration = ClockTime::NONE;
    let _ = player.update(digit("5").unwrap());
    assert_eq!(player.seek.target(), None);
    assert_eq!(last_notice(&player), "this file does not state its length");
    player.engine.take().unwrap().teardown().await;

    // With nothing open there is nothing to say it of.
    let mut player = idle_player();
    let _ = player.update(digit("5").unwrap());
    assert_eq!(last_notice(&player), "");
}

/// Moving the transport answers the resume prompt: the user has started
/// using the file, so the question is withdrawn rather than left hanging.
#[test]
fn seeking_withdraws_the_resume_offer() {
    let mut player = idle_player();
    player.resume_offer = Some(45_000_000_000);
    let _ = player.update(Message::SeekBy(10));
    assert_eq!(player.resume_offer, None);
}

/// A key that goes nowhere is no answer: a file that does not state its
/// length has no tenths and no end to go to, and the place it was left at is
/// still on offer (#940).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refused_seek_keeps_the_resume_offer() {
    let mut player = playing_file();
    let length = player.duration();
    let offer = Some(1_000_000_000);
    for key in [Key::Character("5".into()), Key::Named(Named::End)] {
        player.resume_offer = offer;
        player.engine.as_mut().unwrap().source.duration = ClockTime::NONE;
        let _ = player.update(shortcut(&key).unwrap());
        assert_eq!(last_notice(&player), "this file does not state its length");
        assert_eq!(player.resume_offer, offer, "{key:?}");

        player.engine.as_mut().unwrap().source.duration = length;
        let _ = player.update(shortcut(&key).unwrap());
        assert_eq!(player.resume_offer, None, "{key:?}");
    }
    player.engine.take().unwrap().teardown().await;
}

/// The question can be answered yes from the keyboard too (#940): Space has
/// always been no.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn enter_resumes_where_the_film_was_left() {
    let mut player = playing_file();
    player.resume_offer = Some(1_000_000_000);
    let answer = shortcut(&Key::Named(Named::Enter)).expect("Enter is bound");
    assert!(matches!(answer, Message::Resume(true)));
    let _ = player.update(answer);
    assert_eq!(player.resume_offer, None);
    assert_eq!(player.seek.target(), Some(1_000_000_000));
    player.engine.take().unwrap().teardown().await;
}

/// Escape leaves fullscreen; it does not enter it (#274).
#[test]
fn escape_is_a_way_out_not_a_toggle() {
    assert!(matches!(
        shortcut(&Key::Named(Named::Escape)),
        Some(Message::Escape)
    ));
    // `f` remains the toggle, in both directions.
    assert!(matches!(
        shortcut(&Key::Character("f".into())),
        Some(Message::ToggleFullscreen)
    ));
    assert!(matches!(
        shortcut(&Key::Character("o".into())),
        Some(Message::OpenDialog)
    ));
}

/// A warning is passing news; an error is the end of the run (#275).
#[test]
fn an_error_waits_to_be_read_and_a_warning_does_not() {
    // Fresh: everything stays.
    assert!(!notice_expired(Level::Info, Duration::ZERO));
    assert!(!notice_expired(Level::Warning, Duration::from_secs(1)));
    assert!(!notice_expired(Level::Error, Duration::ZERO));

    // Past the linger, only the passing kinds go.
    assert!(notice_expired(Level::Info, NOTICE_LINGER));
    assert!(notice_expired(Level::Warning, NOTICE_LINGER * 2));
    assert!(
        !notice_expired(Level::Error, NOTICE_LINGER * 1000),
        "an error that vanished before it was read is the same as no error"
    );
}

/// The `stats:` line is a contract with `scripts/decode_matrix.py`, so it
/// is pinned here rather than only described in a comment above the
/// format string.
#[test]
fn the_summary_line_is_the_shape_the_matrix_runner_parses() {
    // `FrameStats` is `#[non_exhaustive]` (#648): built from its default.
    let mut stats = parallax::video::FrameStats::default();
    stats.queued = 2;
    stats.presented = 20;
    stats.dropped_late = 3;
    stats.dropped_full = 4;
    stats.dropped_stale = 5;
    stats.clipped = 6;
    stats.worst_late_ns = 7;
    let line = stats_line(ClockTime::from_nanos(1_900_000_000), 1, &stats);
    assert_eq!(
        line,
        "stats: position_ns=1900000000 dropped=1 presented=20 queued=2 \
         late=3 full=4 stale=5 clipped=6"
            .replace("             ", "")
    );
    // The pair the runner's regex requires, adjacent and in this order.
    assert!(line.contains("stats: position_ns=1900000000 dropped=1"));
    // An unknown position reads as zero, not as a panic or a sentinel.
    assert!(
        stats_line(ClockTime::NONE, 0, &Default::default())
            .starts_with("stats: position_ns=0 dropped=0")
    );
}

/// The measurement flags the crossterm player had (#277). They vanished
/// once already, silently, which is why they are asserted rather than
/// trusted.
#[test]
fn the_measurement_flags_survive_the_rewrite() {
    use clap::CommandFactory;
    Args::command().debug_assert();

    let args = Args::try_parse_from([
        "parallax-player",
        "--no-sync",
        "--channel-capacity=16",
        "--frame-delay=2",
        "--headless",
        "movie.mp4",
    ])
    .expect("the measurement flags parse");
    let options = args.options();
    assert!(!options.sync, "--no-sync turns pacing off");
    assert_eq!(options.channel_capacity, 16);
    assert_eq!(options.frame_delay, 2);
    assert!(args.headless);

    // A capacity of zero would be a link that can hold nothing; the
    // executor wants at least one slot.
    let zero = Args::try_parse_from(["parallax-player", "--channel-capacity=0", "f.mp4"])
        .unwrap()
        .options();
    assert_eq!(zero.channel_capacity, 1);

    // `--loop` is what the old player called `--repeat`, and scripts
    // outlive rewrites.
    assert!(
        Args::try_parse_from(["parallax-player", "--loop", "movie.mp4"])
            .expect("--loop still parses")
            .repeat
    );
}

/// #315: a dropped `.srt` stopped the film, then failed to probe.
#[test]
fn a_subtitle_file_attaches_to_the_film_instead_of_replacing_it() {
    let mut player = idle_player();
    open_now(&mut player, Then::Play, vec!["film.mkv".into()]);
    let seq = player.seq;
    open_now(&mut player, Then::Play, vec!["film.en.srt".into()]);
    assert_eq!(
        player.playlist.entries().len(),
        1,
        "no playlist entry for it"
    );
    assert_eq!(player.playlist.current(), Some(0));
    assert_eq!(player.seq, seq, "nothing was torn down or re-probed");
    let entry = player.playlist.current_entry().unwrap();
    assert_eq!(entry.subtitle, Some(Subtitle::File("film.en.srt".into())));
    assert_eq!(entry.sidecars.len(), 1);
}

/// #316: `--sub` belonged to the process and showed over every entry.
#[test]
fn a_command_line_sub_attaches_to_the_first_film_only() {
    let args = Args::try_parse_from(["parallax-player", "a.mp4", "b.mp4", "--sub", "a.srt"])
        .expect("arguments parse");
    let (mut player, _) = Player::boot(args.clone(), None);
    open_now(&mut player, Then::Queue, args.to_open());
    let entries = player.playlist.entries();
    assert_eq!(entries.len(), 2);
    let here = std::env::current_dir().unwrap();
    assert_eq!(
        entries[0].subtitle,
        Some(Subtitle::File(here.join("a.srt")))
    );
    assert_eq!(entries[1].subtitle, None);
}

/// A file named from the directory the player was started in is remembered by
/// where it is (#938): from the dock, that directory is another one.
#[test]
fn a_command_line_file_is_known_by_its_whole_path() {
    let args = Args::try_parse_from(["parallax-player", "01.mkv", "https://example.com/a.m3u8"])
        .expect("arguments parse");
    let mut player = idle_player();
    open_now(&mut player, Then::Queue, args.to_open());
    let opened: Vec<_> = player
        .playlist
        .entries()
        .iter()
        .map(|entry| entry.location.clone())
        .collect();
    let here = std::env::current_dir().unwrap();
    assert_eq!(
        opened,
        [
            Location::File(here.join("01.mkv")),
            Location::Url("https://example.com/a.m3u8".into())
        ]
    );
}

/// A YouTube video's own subtitles (#930): offered in the menu and on `j`,
/// the viewer's languages first; downloaded when chosen; drawn by media
/// position; and off, with the reason said, when they cannot be had.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_services_subtitles_are_shown_once_chosen() {
    let site = stream::fixture::site(&[]);
    site.lock().unwrap().insert(
        "/en".into(),
        b"1\n00:00:00,000 --> 00:01:00,000\nHello\n\n".to_vec(),
    );
    let addr = stream::fixture::serve(site).await;
    let caption = |key: &str, language: &str, name: &str| youtube::Caption {
        id: format!("aqz-KE-bpKQ/{key}"),
        language: language.into(),
        name: name.into(),
        generated: key.ends_with("-orig"),
        url: format!("http://{addr}/{key}?signature=SECRET"),
        family: None,
    };
    let mut player = playing_file();
    player.stream.languages = vec!["fr".into(), "en".into()];
    player.playlist.current_entry_mut().unwrap().about.captions = vec![
        caption("de", "de", "German"),
        caption("en-orig", "en", "English"),
        caption("en", "en", "English"),
    ];
    let shown = |player: &Player| player.playlist.current_entry().unwrap().subtitle.clone();
    let id = |key: &str| Subtitle::Caption(format!("aqz-KE-bpKQ/{key}"));

    // Nothing is on until it is chosen.
    assert_eq!(shown(&player), None);
    let page = Menu::Options(Page::Subtitles { all: false });
    let rows: Vec<String> = ui::menu_actions(&player, page)
        .into_iter()
        .filter_map(|row| match row {
            Message::FromMenu(inner) => match *inner {
                Message::ShowCaption(id) => Some(id),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(
        rows,
        ["aqz-KE-bpKQ/en", "aqz-KE-bpKQ/en-orig", "aqz-KE-bpKQ/de"]
    );

    // `j` goes round the ones in the viewer's languages, then off.
    for on in [Some("en"), Some("en-orig"), None] {
        let _ = player.update(Message::CycleTrack(engine::TrackKind::Subtitle));
        assert_eq!(shown(&player), on.map(id));
    }

    // Chosen, downloaded, drawn — and there after the stream is reopened,
    // without another download.
    let load = |player: &Player, key: &str| {
        let wanted = format!("aqz-KE-bpKQ/{key}");
        let captions = &player.playlist.current_entry().unwrap().about.captions;
        captions.iter().find(|c| c.id == wanted).unwrap().clone()
    };
    let _ = player.update(Message::ShowCaption("aqz-KE-bpKQ/en".into()));
    let parsed = load(&player, "en").load().await;
    let _ = player.update(Message::SidecarLoaded(id("en"), parsed));
    let _ = player.update(Message::Tick);
    assert_eq!(player.cues.len(), 1);
    assert_eq!(player.cues[0].text, "Hello");
    let _ = player.reopen_current();
    let _ = player.update(Message::TornDown);
    let Stage::Probing(request) = &player.stage else {
        panic!("not probing: {:?}", player.stage);
    };
    // The probe says nothing about the video, as one from the same session
    // does not.
    let seq = request.seq;
    let path = request.location.path().unwrap().to_path_buf();
    let probed = engine::probe(&path).map_err(|e| format!("{e:#}"));
    let _ = player.update(Message::Probed(seq, ProbeCell::new(probed)));
    assert!(matches!(player.stage, Stage::Playing));
    assert_eq!(shown(&player), Some(id("en")));
    assert_eq!(player.captions().len(), 3, "still offered");
    player.cues.clear();
    let _ = player.update(Message::Tick);
    assert_eq!(player.cues.len(), 1, "and still drawn");

    // One YouTube will not give: said, without its address, and off.
    let _ = player.update(Message::ShowCaption("aqz-KE-bpKQ/de".into()));
    let refused = load(&player, "de").load().await;
    let _ = player.update(Message::SidecarLoaded(id("de"), refused));
    assert_eq!(shown(&player), None);
    let said = last_notice(&player);
    assert!(said.contains("German") && said.contains("404"), "{said}");
    assert!(!said.contains("SECRET"), "{said}");
}

#[test]
fn a_subtitle_with_no_film_is_refused_and_said_so() {
    let mut player = idle_player();
    open_now(&mut player, Then::Play, vec!["lonely.srt".into()]);
    assert!(player.playlist.entries().is_empty());
    assert!(
        player
            .notices
            .iter()
            .any(|n| n.text.contains("open a video first")),
        "the user is told why nothing happened"
    );
}

/// The end of the list with repeat off was a dead end: a Pause icon, a
/// seek that "cannot seek", no way back to the start page (#315).
#[test]
fn the_end_of_the_list_is_a_state_with_ways_out() {
    let mut player = idle_player();
    player.playlist.extend([PathBuf::from("a.mp4")]);
    player.playlist.select(0);
    let _ = player.advance();
    assert!(player.ended);
    assert!(player.paused, "the transport shows Play");
    assert!(player.controls_visible(), "the chrome stays up");
    assert!(!player.keeps_screen_awake());

    // Space plays it again, from the start.
    let _ = player.update(Message::TogglePause);
    assert!(!player.ended);
    assert!(matches!(player.stage, Stage::Probing(_)), "rebuilt");
    assert_eq!(player.resume_at, Some(ResumeAt { at: 0, play: true }));
}

#[test]
fn seeking_after_the_end_rebuilds_at_the_target() {
    let mut player = idle_player();
    player.playlist.extend([PathBuf::from("a.mp4")]);
    player.playlist.select(0);
    let _ = player.advance();
    player.position = ClockTime::from_secs(60);
    let _ = player.update(Message::SeekBy(-10));
    assert!(!player.ended);
    assert_eq!(
        player.resume_at,
        Some(ResumeAt {
            at: 50_000_000_000,
            play: true
        })
    );
    assert!(
        player.seek.pending.is_none(),
        "not sent to the finished pipeline"
    );
}

/// End `player`'s run as a failing element does, and let it hear of it.
fn break_the_run(player: &mut Player) {
    let engine = player.engine.as_ref().expect("playing");
    engine.handle().bus_handle().post_error("boom", None);
    let _ = player.update(Message::Tick);
}

/// A run that fails in mid-film is over (#939): it showed Pause and kept the
/// screen awake, and Space paused nothing. Space tries again from there.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_that_fails_stops_and_space_tries_again() {
    // Nobody takes the frames, so the film cannot reach its end meanwhile.
    let mut player = playing_file();
    let deadline = Instant::now() + Duration::from_secs(20);
    while player.position.to_option().is_none_or(|at| at.nanos() == 0) {
        assert!(Instant::now() < deadline, "nothing was played");
        tokio::time::sleep(Duration::from_millis(5)).await;
        let _ = player.update(Message::Tick);
    }
    assert!(player.keeps_screen_awake());
    break_the_run(&mut player);
    assert!(player.ended);
    assert!(player.paused, "the transport shows Play");
    assert!(!player.keeps_screen_awake());
    assert!(player.notices.iter().any(|n| n.level == Level::Error));
    assert!(
        matches!(player.stage, Stage::Playing),
        "nothing was reopened"
    );

    let at = player.position.nanos();
    assert!(at > 0);
    let _ = player.update(Message::TogglePause);
    assert_eq!(player.resume_at, Some(ResumeAt { at, play: true }));
    assert!(!player.ended);
}

/// The same while the film was still on its way to where it was left (#939):
/// that is the place to try again from, and to remember.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_that_fails_on_its_way_to_a_place_keeps_the_place() {
    let at = 1_000_000_000;
    let mut player = playing_file();
    player.paused = true;
    player.seek.in_flight = Some((u64::MAX, at));
    // Long enough for the wait for it to be given up on this very tick.
    player.resume_after = Some((u64::MAX, Instant::now() - SEEK_SUPERSEDE));
    break_the_run(&mut player);
    let _ = player.update(Message::Tick);
    assert!(player.ended && player.paused, "nothing sets it going again");
    assert_eq!(player.position.nanos(), at);
    assert_eq!(player.seek.target(), None);

    let _ = player.update(Message::TogglePause);
    assert_eq!(player.resume_at, Some(ResumeAt { at, play: true }));
}

/// A real failure: the seek is taken, and the origin then refuses what is
/// there (#939) — an address that expired while the film was paused. No
/// picture came from the new place, so the position does not say where it is.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_recording_refused_after_a_seek_is_tried_again_at_the_target() {
    use stream::fixture;
    let all = fixture::segments(8).await;
    // The rest is listed, and answers 404.
    let site = fixture::site(&all[..3]);
    site.lock().unwrap().insert(
        "/live/playlist.m3u8".into(),
        fixture::playlist(0, 8, &[], true),
    );
    let mut player = playing(&site, "/live/playlist.m3u8").await;
    player.aim(5_000_000_000);
    let deadline = Instant::now() + Duration::from_secs(30);
    while !player.ended {
        assert!(Instant::now() < deadline, "the run never failed");
        host_turn(&mut player).await;
    }
    assert!(player.notices.iter().any(|n| n.level == Level::Error));
    let at = 5_000_000_000;
    assert_eq!(player.position.nanos(), at, "which is what is remembered");
    let _ = player.update(Message::TogglePause);
    assert_eq!(player.resume_at, Some(ResumeAt { at, play: true }));
}

/// A seek back that was reported done, in a run that failed before a picture
/// from there: the target is where to try again, though the position is still
/// the later place that was left. A picture taken since makes it right again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_that_fails_after_a_seek_back_does_not_go_forward() {
    let mut player = playing_file();
    let mailbox = player.engine.as_ref().expect("playing").mailbox.clone();
    let deadline = Instant::now() + Duration::from_secs(20);
    let a_picture = async |after: Option<u64>| {
        loop {
            assert!(Instant::now() < deadline, "no picture");
            if let Some(paced) = mailbox.take_due(ClockTime::NONE, Duration::MAX)
                && after.is_none_or(|old| paced.generation > old)
            {
                return paced.generation;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let old = a_picture(None).await;
    player.aim(0);
    player.seek.due = None;
    player.dispatch_seek();
    let left = ClockTime::from_nanos(1_500_000_000);
    player.seek.in_flight = None;
    player.seek.landed = Some(0);
    player.position = left;
    player.run_failed();
    assert_eq!(player.position.nanos(), 0, "nothing was shown from there");

    a_picture(Some(old)).await;
    player.seek.left_generation = old;
    player.seek.landed = Some(0);
    player.position = left;
    player.run_failed();
    assert_eq!(player.position, left, "a picture was shown since");
}

/// The resume prompt still means what it says when the run behind it has
/// failed (#939).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_resume_prompt_outlives_a_run_that_fails() {
    let offer = 1_000_000_000;
    for (from_there, at) in [(true, offer), (false, 0)] {
        let mut player = playing_file();
        player.paused = true;
        player.resume_offer = Some(offer);
        break_the_run(&mut player);
        assert_eq!(player.resume_offer, Some(offer));
        let _ = player.update(Message::Resume(from_there));
        assert_eq!(player.resume_at, Some(ResumeAt { at, play: true }));
    }
}

/// A live stream has no place to go back to: it is opened again where the
/// broadcast is (#939).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_live_stream_that_fails_is_joined_again_at_the_edge() {
    let (mut player, _site) = live_player().await;
    player.position = ClockTime::from_secs(5);
    break_the_run(&mut player);
    assert!(player.ended && player.paused);
    let _ = player.update(Message::TogglePause);
    assert_eq!(player.resume_at, Some(ResumeAt { at: 0, play: true }));
}

#[test]
fn escape_after_the_end_goes_back_to_the_start_page() {
    let mut player = idle_player();
    player.playlist.extend([PathBuf::from("a.mp4")]);
    player.playlist.select(0);
    let _ = player.advance();
    let _ = player.update(Message::Escape);
    assert!(matches!(player.stage, Stage::Idle));
    assert!(!player.ended);
}

/// #317: ↑/↓, `m`, `s`, `r` changed state with nothing on screen.
#[test]
fn a_key_leaves_a_readout_of_what_it_changed() {
    let mut player = idle_player();
    let _ = player.update(Message::VolumeBy(-6.0));
    assert_eq!(player.osd_label(), Some("Volume 50 %"));
    let _ = player.update(Message::ToggleMute);
    assert_eq!(player.osd_label(), Some("Muted"));
    let _ = player.update(Message::CycleRepeat);
    assert_eq!(player.osd_label(), Some(player.playlist.repeat.label()));
    let _ = player.update(Message::CycleSpeed);
    assert!(player.osd_label().unwrap().starts_with("Speed "));
    // And it goes away on its own.
    player.now = Instant::now() + OSD_FOR;
    assert_eq!(player.osd_label(), None);
}

/// An address takes seconds to resolve and probe, with the start page up as
/// if the click had done nothing (#939). A file that opens at once says
/// nothing.
#[test]
fn opening_an_address_says_so_until_it_opens() {
    let mut player = idle_player();
    player
        .playlist
        .extend([Location::Url("https://example.com/a.m3u8".into())]);
    let _ = player.play(0);
    let waited = |player: &mut Player| {
        player.now = player.opening_since + Duration::from_secs(1);
        player.osd_label().map(str::to_owned)
    };

    player.now = player.opening_since;
    assert_eq!(player.osd_label(), None, "not at once");
    let said = waited(&mut player).expect("said by now");
    assert!(said.contains("opening"), "{said}");

    // While the film before it is wound down too, but not when nothing
    // comes after it.
    let next = Some(request(1));
    player.stage = Stage::TearingDown { next };
    assert!(waited(&mut player).is_some());
    player.stage = Stage::TearingDown { next: None };
    assert_eq!(waited(&mut player), None);
    player.stage = Stage::Idle;
    assert_eq!(waited(&mut player), None);

    // A key's readout goes first.
    player.stage = Stage::Probing(request(1));
    let _ = player.update(Message::ToggleMute);
    assert_eq!(player.osd_label(), Some("Muted"));
}

#[test]
fn the_title_is_the_application_until_a_film_plays() {
    assert_eq!(idle_player().title(), "Parallax Player");
}

/// A YouTube or Twitch recording is somewhere to come back to (#505); a
/// live stream, or a playlist's own address, is not.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_recording_from_a_service_is_somewhere_to_come_back_to() {
    use stream::fixture;
    let site = fixture::site(&fixture::segments(6).await);
    // Six segments said to last ten seconds each: a minute to be in.
    site.lock().unwrap().insert(
        "/live/video.m3u8".into(),
        fixture::playlist_of(0, 6, &[], true, 10.0),
    );
    let mut player = playing(&site, "/live/video.m3u8").await;
    let playlist = player.source().unwrap().location.clone();
    let video = Location::Url("https://www.youtube.com/watch?v=aqz-KE-bpKQ".into());
    player.engine.as_mut().unwrap().source.location = video.clone();
    player.position = ClockTime::from_secs(20);
    assert_eq!(player.position_to_save(), Some((video, Some(20_000))));
    // Barely started: kept, as having nothing to resume.
    player.position = ClockTime::from_secs(3);
    assert!(matches!(player.position_to_save(), Some((_, None))));

    // The playlist's own address expires with its token.
    player.engine.as_mut().unwrap().source.location = playlist;
    player.position = ClockTime::from_secs(20);
    assert_eq!(player.position_to_save(), None);

    // A broadcast has no position to come back to, whatever its address.
    let (mut live, _site) = live_player().await;
    live.engine.as_mut().unwrap().source.location =
        Location::Url("https://www.youtube.com/watch?v=aqz-KE-bpKQ".into());
    live.position = ClockTime::from_secs(20);
    assert_eq!(live.position_to_save(), None);
}

/// A stream is called what its service calls it (#502) — in the window's
/// title, the queue and the desktop's media controls — and a reopen that
/// asked the service nothing keeps the name, and the service's chapters
/// (#503).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_is_called_what_its_service_calls_it() {
    use parallax::elements::demux::Chapter;
    let mut player = playing_file();
    assert_eq!(player.title(), "tiny_h264_aac — Parallax Player");
    let chapter = |secs, title: &str| Chapter {
        start: ClockTime::from_secs(secs),
        title: title.into(),
    };

    let about = engine::About {
        title: Some("Big Buck Bunny 60fps 4K".into()),
        by: Some("Blender".into()),
        chapters: vec![chapter(0, "Intro"), chapter(1, "The bunny")],
        ..engine::About::default()
    };
    let plain = player.source().unwrap().clone();
    assert!(plain.chapters.is_empty(), "the fixture has none of its own");
    let mut fresh = engine::SourceDescription {
        about: about.clone(),
        notices: Vec::new(),
        ..plain.clone()
    };
    let entry = player.playlist.current_entry_mut().unwrap();
    entry.settle_about(&mut fresh);
    assert_eq!(entry.label(), "Big Buck Bunny 60fps 4K — Blender");
    assert_eq!(
        fresh.chapters, about.chapters,
        "the service's chapters are the source's"
    );
    player.engine.as_mut().unwrap().source = fresh;

    assert_eq!(
        player.title(),
        "Big Buck Bunny 60fps 4K — Blender — Parallax Player"
    );
    // The media controls have a field for the channel.
    let track = player.remote_state().track.expect("a track");
    assert_eq!(track.title, "Big Buck Bunny 60fps 4K");
    assert_eq!(track.artist.as_deref(), Some("Blender"));
    // Untitled, it is not the channel twice.
    player.engine.as_mut().unwrap().source.about.title = None;
    let track = player.remote_state().track.expect("a track");
    assert_eq!(track.title, "tiny_h264_aac.mkv");
    assert_eq!(track.artist.as_deref(), Some("Blender"));
    player.engine.as_mut().unwrap().source.about.title = about.title.clone();

    // Opened again from the same session, the service said nothing.
    let mut reopened = plain.clone();
    let entry = player.playlist.current_entry_mut().unwrap();
    entry.settle_about(&mut reopened);
    assert_eq!(reopened.about, about);
    assert_eq!(reopened.chapters, about.chapters);

    // A stream's own chapters outrank the service's.
    let mut own = engine::SourceDescription {
        chapters: vec![chapter(5, "Its own")],
        ..plain
    };
    entry.settle_about(&mut own);
    assert_eq!(own.chapters, [chapter(5, "Its own")]);

    // A fresh answer with chapters and nothing else is an answer: its
    // chapters are not traded for what the entry kept.
    let chapters_only = engine::About {
        chapters: vec![chapter(7, "Only this")],
        ..engine::About::default()
    };
    assert!(!chapters_only.is_empty());
    let mut fresh = engine::SourceDescription {
        about: chapters_only.clone(),
        chapters: Vec::new(),
        ..own
    };
    entry.settle_about(&mut fresh);
    assert_eq!(fresh.chapters, [chapter(7, "Only this")]);
    assert_eq!(entry.about, chapters_only, "and the entry keeps it");
}

#[test]
fn remembered_settings_apply_and_the_command_line_wins() {
    let saved = settings::Settings {
        volume_db: -12.0,
        muted: true,
        speed: 1.5,
        subtitle_size: 30.0,
        repeat: playlist::Repeat::All,
        window: Some((900.0, 600.0)),
        sign_in: signin::SignIn::browser("firefox").ok(),
        twitch: Some("Somebody".into()),
        languages: vec!["fr".into(), "en".into()],
    };
    let args = Args::try_parse_from(["parallax-player"]).unwrap();
    let (player, _) = Player::boot(args, Some(saved.clone()));
    assert_eq!(player.settings(), saved, "everything remembered comes back");
    assert_eq!(player.stream.sign_in, saved.sign_in);
    // A sign-in on the command line is this run's, not remembered over
    // the one chosen in the panel.
    let args = Args::try_parse_from(["parallax-player", "--cookies", "/tmp/c.txt"]).unwrap();
    let (player, _) = Player::boot(args, Some(saved.clone()));
    assert_eq!(
        player.stream.sign_in,
        signin::SignIn::cookies("/tmp/c.txt".into()).ok()
    );
    assert_eq!(player.settings().sign_in, saved.sign_in);

    let args = Args::try_parse_from(["parallax-player", "--repeat"]).unwrap();
    let (player, _) = Player::boot(args, Some(saved));
    assert_eq!(player.playlist.repeat, playlist::Repeat::One);
}

/// The app store page, `--version` and the crate all name the same
/// release (#309): the metainfo had stopped at 0.9.0 while the workspace
/// was at 0.10.1, and `--version` printed nothing at all.
#[test]
fn every_place_that_names_the_release_agrees() {
    let ours = env!("CARGO_PKG_VERSION");
    let metainfo = include_str!("../../flatpak/com.github.p13marc.ParallaxPlayer.metainfo.xml");
    let newest = metainfo
        .split("<release version=\"")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .expect("the metainfo lists a release");
    assert_eq!(newest, ours, "the newest metainfo release is this version");
    let engine = include_str!("../../Cargo.toml");
    let engine_version = engine
        .split("[package]")
        .nth(1)
        .and_then(|pkg| pkg.lines().find_map(|l| l.strip_prefix("version = \"")))
        .and_then(|v| v.strip_suffix('"'))
        .expect("the engine names its version");
    assert_eq!(
        engine_version, ours,
        "the player is released with the engine"
    );
    let help = Args::try_parse_from(["parallax-player", "--version"]).unwrap_err();
    assert!(help.to_string().contains(ours), "--version prints {ours}");
}

/// #327: an MP4's `tx3g` track is offered, and choosing it puts its cues on
/// screen — the same branch a Matroska text track goes down.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_mp4_text_track_is_offered_and_shown() {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/tiny_h264_aac_tx3g.mp4");
    let probed = engine::probe(&path).expect("the fixture probes");
    let subtitle = probed
        .description
        .tracks
        .iter()
        .find(|track| track.kind == engine::TrackKind::Subtitle)
        .expect("the text track is offered")
        .id;

    let options = Options {
        hwdec: engine::HwDec::Off,
        audio: false,
        sync: false,
        subtitle_track: Some(subtitle),
        ..Options::default()
    };
    let engine = Engine::build(probed, &options).expect("the pipeline builds");

    // Unpaced, the file is through in moments; the cues stay in the track.
    let mut shown = Vec::new();
    for _ in 0..400 {
        shown = engine.cues.active(ClockTime::from_millis(500));
        if !shown.is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(shown.len(), 1, "one cue is on screen at half a second");
    assert_eq!(shown[0].text, "First line");
    engine.teardown().await;
}

/// Answer the probe `player` is waiting for with `result`, after whatever
/// it left has been torn down.
fn answer(player: &mut Player, result: Result<engine::Probed, String>) {
    if matches!(player.stage, Stage::TearingDown { .. }) {
        let _ = player.update(Message::TornDown);
    }
    let Stage::Probing(request) = &player.stage else {
        panic!("not probing: {:?}", player.stage);
    };
    let seq = request.seq;
    let _ = player.update(Message::Probed(seq, ProbeCell::new(result)));
}

/// A rebuild comes back to its place in its own film (#938): when it does not
/// get that far, the film after it starts at its own beginning.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_place_of_a_rebuild_is_not_the_next_films() {
    let rebuilding = || {
        let mut player = playing_file();
        player.playlist.extend([PathBuf::from("next.mp4")]);
        player.position = ClockTime::from_secs(1);
        let _ = player.reopen_current();
        assert!(player.resume_at.is_some());
        player
    };

    // Another film is chosen first.
    let mut player = rebuilding();
    let _ = player.update(Message::Next);
    assert_eq!(player.playlist.current(), Some(1));
    assert_eq!(player.resume_at, None);

    // The rebuild fails, and the list moves on.
    let mut player = rebuilding();
    answer(&mut player, Err("gone".into()));
    assert_eq!(player.playlist.current(), Some(1));
    assert_eq!(player.resume_at, None);

    // The film is taken off the list.
    let mut player = rebuilding();
    let _ = player.update(Message::Remove(0));
    assert_eq!(player.resume_at, None);
}

/// A rebuild asked for while another is still on its way (#947) — a subtitle
/// file dropped just after a change of track — finds no engine to ask where
/// the film was, and comes back to the place the first was coming back to.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_second_rebuild_keeps_the_place_of_the_first() {
    let place = Some(ResumeAt {
        at: 1_000_000_000,
        play: true,
    });
    let mut player = playing_file();
    player.position = ClockTime::from_secs(1);
    let _ = player.reopen_current();
    assert_eq!(player.resume_at, place);

    assert!(matches!(player.stage, Stage::TearingDown { .. }));
    let _ = player.reopen_current();
    assert_eq!(player.resume_at, place);

    let _ = player.update(Message::TornDown);
    assert!(matches!(player.stage, Stage::Probing(_)));
    let _ = player.reopen_current();
    assert_eq!(player.resume_at, place);
}

/// The list may change while an entry is opening (#938): one removed does not
/// play, and what is learnt of another is not said of its neighbour.
#[test]
fn a_probe_answers_for_its_own_entry_whatever_the_list_did() {
    let mut player = idle_player();
    player.playlist.extend(["a.mp4"]);
    let _ = player.update(Message::PlayIndex(0));
    assert!(matches!(player.stage, Stage::Probing(_)));
    let _ = player.update(Message::Remove(0));
    assert!(matches!(player.stage, Stage::Idle), "{:?}", player.stage);

    let mut player = idle_player();
    player.playlist.extend(["a.mp4", "b.mp4", "c.mp4"]);
    let _ = player.update(Message::PlayIndex(1));
    let _ = player.update(Message::Remove(0));
    answer(&mut player, Err("no".into()));
    let failed: Vec<_> = player.playlist.entries().iter().map(|e| e.failed).collect();
    assert_eq!(failed, [true, false], "b.mp4 failed, c.mp4 did not");
    assert_eq!(player.playlist.current(), Some(1), "and c.mp4 is next");
}

/// The subtitles beside a film are offered for that film, although one before
/// it left the list while it opened (#938).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_film_keeps_its_subtitles_when_the_list_moves_under_it() {
    let dir = tempfile::tempdir().unwrap();
    let film = dir.path().join("film.mkv");
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/tiny_h264_aac.mkv");
    std::fs::copy(fixture, &film).unwrap();
    std::fs::write(dir.path().join("film.srt"), "").unwrap();

    let mut player = idle_player();
    player.options = Options {
        hwdec: engine::HwDec::Off,
        audio: false,
        sync: false,
        ..Options::default()
    };
    player
        .playlist
        .extend(["a.mp4".into(), film.clone(), PathBuf::from("c.mp4")]);
    let _ = player.update(Message::PlayIndex(1));
    let _ = player.update(Message::Remove(0));
    answer(
        &mut player,
        engine::probe(&film).map_err(|e| format!("{e:#}")),
    );
    assert!(matches!(player.stage, Stage::Playing));
    let offered: Vec<_> = player
        .playlist
        .entries()
        .iter()
        .map(|e| e.sidecars.len())
        .collect();
    assert_eq!(offered, [1, 0]);
}

/// The line on screen goes with its film (#939): not over the start page, nor
/// over the wait for the next one.
#[test]
fn a_subtitle_leaves_the_screen_with_its_film() {
    let subtitled = || {
        let mut player = idle_player();
        player.playlist.extend(["a.mp4", "b.mp4"]);
        player.playlist.select(0);
        player.cues = vec![parallax::subtitle::Cue::new(
            "a line",
            ClockTime::ZERO,
            ClockTime::from_secs(5),
        )];
        player
    };

    let mut player = subtitled();
    let _ = player.stop_playback();
    assert!(player.cues.is_empty());

    let mut player = subtitled();
    let _ = player.update(Message::PlayIndex(1));
    assert!(player.cues.is_empty());
}

/// "Repeat one" repeats a file that plays (#938): one that cannot be opened is
/// passed over like any other, not tried until the player gives up.
#[test]
fn repeat_one_does_not_repeat_a_file_that_cannot_be_opened() {
    let mut player = idle_player();
    player.playlist.repeat = playlist::Repeat::One;
    player.playlist.extend(["a.mp4", "b.mp4", "c.mp4"]);
    let _ = player.update(Message::PlayIndex(0));
    answer(&mut player, Err("no".into()));
    assert_eq!(player.playlist.current(), Some(1));
    assert!(matches!(player.stage, Stage::Probing(_)));
}

/// An entry that opens is not listed as one that could not be, whatever
/// happened the time before (#938).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_that_opens_after_all_is_not_marked_as_failed() {
    let mut player = playing_file();
    let film = player.playlist.entries()[0].location.clone();
    let _ = player.update(Message::PlayIndex(0));
    answer(&mut player, Err("no".into()));
    assert!(player.playlist.entries()[0].failed);
    let _ = player.update(Message::PlayIndex(0));
    let probed = engine::probe(film.path().unwrap()).map_err(|e| format!("{e:#}"));
    answer(&mut player, probed);
    assert!(matches!(player.stage, Stage::Playing));
    assert!(!player.playlist.entries()[0].failed);
}

/// A language picked while the resume prompt is up (#938) is not an answer to
/// it: the film comes back asking the same question.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rebuild_asks_again_whether_to_resume() {
    let state = tempfile::tempdir().unwrap();
    recent::keep_state_in(state.path());
    let mut player = playing_file();
    let film = player.playlist.entries()[0].location.clone();
    let probed = || engine::probe(film.path().unwrap()).map_err(|e| format!("{e:#}"));
    let _ = player.update(Message::PlayIndex(0));
    recent::set_position(&film, Some(754_321));
    player.recent = recent::load();
    answer(&mut player, probed());
    assert_eq!(player.resume_offer, Some(754_321_000_000));

    let _ = player.update(Message::SelectTrack(engine::TrackKind::Audio, 2));
    answer(&mut player, probed());
    assert_eq!(player.resume_offer, Some(754_321_000_000));
    assert!(player.paused, "held while the viewer decides");
    assert_eq!(player.resume_at, None);

    // Nor is one picked before the question could be asked (#947).
    let _ = player.update(Message::PlayIndex(0));
    let _ = player.reopen_current();
    let _ = player.update(Message::TornDown);
    let _ = player.reopen_current();
    answer(&mut player, probed());
    assert_eq!(player.resume_offer, Some(754_321_000_000));
    assert_eq!(
        recent::position_of(&recent::load(), &film),
        Some(754_321),
        "and nothing forgot it"
    );
}

/// #327: a file's chapters are probed, mark the seek bar, and PgUp/PgDn
/// step through them to the frame.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chapters_are_probed_and_stepped_through() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../tests/fixtures/tiny_h264_aac_chapters.mkv");
    let probed = engine::probe(&path).expect("the fixture probes");
    let titles: Vec<&str> = probed
        .description
        .chapters
        .iter()
        .map(|c| c.title.as_str())
        .collect();
    assert_eq!(titles, ["Opening", "The middle", "Ending"]);
    assert_eq!(
        chapters::marks(&probed.description.chapters, probed.description.duration),
        [293, 685],
        "the second and third chapters; the file runs a little over two seconds"
    );

    let options = Options {
        hwdec: engine::HwDec::Off,
        audio: false,
        sync: false,
        ..Options::default()
    };
    let mut player = idle_player();
    player.playlist.extend([Location::File(path)]);
    player.playlist.select(0);
    player.engine = Some(Engine::build(probed, &options).expect("the pipeline builds"));
    player.stage = Stage::Playing;
    player.track_serial = 1;

    assert!(matches!(
        shortcut(&Key::Named(Named::PageUp)),
        Some(Message::Chapter(true))
    ));
    assert!(matches!(
        shortcut(&Key::Named(Named::PageDown)),
        Some(Message::Chapter(false))
    ));
    let _ = player.update(Message::Chapter(true));
    assert_eq!(player.seek.target(), Some(600_000_000));
    assert!(player.seek.accurate, "a chapter starts where the file says");
    assert_eq!(player.osd.as_ref().unwrap().0, "Chapter 2: The middle");
    // Each press counts from where the last one aimed.
    let _ = player.update(Message::Chapter(true));
    assert_eq!(player.seek.target(), Some(1_400_000_000));
    let _ = player.update(Message::Chapter(true));
    assert_eq!(
        player.seek.target(),
        Some(1_400_000_000),
        "there is no fourth"
    );
    assert_eq!(player.osd.as_ref().unwrap().0, "Last chapter");
    // Just into the third: back is the second.
    let _ = player.update(Message::Chapter(false));
    assert_eq!(player.seek.target(), Some(600_000_000));

    // ⚙ → Chapters (#935): a row for each, the keyboard on the one playing,
    // and choosing one goes to its start — the one playing too.
    let _ = player.update(Message::OpenMenu(Menu::Options(Page::Root)));
    let root = ui::menu_actions(&player, Menu::Options(Page::Root));
    assert!(matches!(root[0], Message::OpenPage(Page::Chapters)));
    let _ = player.update(Message::MenuMove(1));
    let _ = player.update(Message::MenuInto);
    assert_eq!(player.menu, Some(Menu::Options(Page::Chapters)));
    assert_eq!(
        ui::menu_actions(&player, Menu::Options(Page::Chapters)).len(),
        3
    );
    assert_eq!(player.menu_row(), Some(1), "The middle");
    player.seek.pending = Some(1_000_000_000);
    let _ = player.update(Message::MenuActivate);
    assert_eq!(player.seek.target(), Some(600_000_000), "from its start");
    assert!(player.seek.accurate);
    assert_eq!(player.menu, None);
    let _ = player.update(Message::ToChapter(2));
    assert_eq!(player.seek.target(), Some(1_400_000_000));
    assert_eq!(player.osd.as_ref().unwrap().0, "Chapter 3: Ending");
    let _ = player.update(Message::ToChapter(3));
    assert_eq!(player.seek.target(), Some(1_400_000_000), "there is none");

    // Going to one answers the resume prompt, like any other seek (#938); a
    // press with nowhere to go leaves it up.
    let offer = Some(45_000_000_000);
    player.resume_offer = offer;
    let _ = player.update(Message::ToChapter(3));
    assert_eq!(player.resume_offer, offer);
    let _ = player.update(Message::ToChapter(0));
    assert_eq!(player.resume_offer, None);
    player.resume_offer = offer;
    let _ = player.update(Message::Chapter(true));
    assert_eq!(player.resume_offer, None);

    // A file with none says so and aims nowhere.
    let mut plain = playing_file();
    plain.resume_offer = offer;
    let _ = plain.update(Message::Chapter(true));
    assert_eq!(plain.resume_offer, offer);
    assert_eq!(plain.seek.target(), None);
    assert_eq!(plain.osd.as_ref().unwrap().0, "No chapters");
    let root = ui::menu_actions(&plain, Menu::Options(Page::Root));
    assert!(matches!(root[0], Message::OpenPage(Page::Speed)));
}

fn player_listed(seq: u64, listed: folder::Listed) -> Message {
    Message::Listed(Then::Queue, seq, Ok(listed))
}

/// A YouTube list opened (#510) is its videos: queued with the titles the
/// list gave them, the first played, the rest of the list a menu row away;
/// signed in, the feeds are rows of their own; a video opened from a
/// playlist offers the playlist.
#[test]
fn a_youtube_list_opens_as_its_videos() {
    let mut player = idle_player();
    let rows = |player: &Player| -> Vec<Message> {
        ui::menu_actions(player, Menu::Main)
            .into_iter()
            .filter_map(|row| match row {
                Message::FromMenu(inner) => Some(*inner),
                _ => None,
            })
            .collect()
    };
    assert!(
        !rows(&player)
            .iter()
            .any(|row| matches!(row, Message::QueueMore))
    );

    let watch = |id: &str| Location::Url(format!("https://www.youtube.com/watch?v={id}"));
    let titled = |id: &str, title: &str| {
        (
            watch(id),
            engine::About {
                title: Some(title.into()),
                by: Some("Blender".into()),
                ..engine::About::default()
            },
        )
    };
    let more = feeds::More {
        list: youtube::List::Playlist("PLa1F2ddGya_-Ymw4YlOjqrdQxiRMJql5x".into()),
        title: "Blender Conference 2024".into(),
        next: 51,
    };
    let listed = folder::Listed {
        items: vec![watch("VZ5022VaMmA"), watch("o_a-mslVsA0")],
        about: vec![
            titled("VZ5022VaMmA", "Keynote"),
            titled("o_a-mslVsA0", "Virtual Crafting"),
        ],
        lists: vec!["Blender Conference 2024".into()],
        more: Some(more.clone()),
        ..folder::Listed::default()
    };
    let _ = player.update(Message::Listed(Then::Play, 1, Ok(listed)));
    let labels: Vec<String> = player
        .playlist
        .entries()
        .iter()
        .map(|e| e.label())
        .collect();
    assert_eq!(labels, ["Keynote — Blender", "Virtual Crafting — Blender"]);
    assert!(matches!(player.stage, Stage::Probing(_)), "the first plays");
    assert_eq!(player.more, Some(more.clone()));

    // The rest of the list is a row, and queues the next page once.
    assert!(
        rows(&player)
            .iter()
            .any(|row| matches!(row, Message::QueueMore))
    );
    let _ = player.update(Message::QueueMore);
    assert_eq!(player.more, None);
    assert!(
        !rows(&player)
            .iter()
            .any(|row| matches!(row, Message::QueueMore))
    );

    // A list that could not be listed is said.
    let refused = folder::Listed {
        refused: vec!["youtube.com/playlist?list=WL: sign in".into()],
        ..folder::Listed::default()
    };
    let _ = player.update(Message::Listed(Then::Queue, 2, Ok(refused)));
    assert_eq!(player.playlist.len(), 2);

    // A next page that could not be had hands the rest back, for the row to
    // offer again (`feeds::more`).
    let failed = folder::Listed {
        refused: vec!["Blender Conference 2024: timed out".into()],
        more: Some(more.clone()),
        ..folder::Listed::default()
    };
    let _ = player.update(Message::Listed(Then::Queue, 3, Ok(failed)));
    assert_eq!(player.more, Some(more.clone()), "the rest is not lost");
    // Files alone leave the row be.
    let files = folder::Listed {
        items: vec![Location::File("/films/a.mkv".into())],
        ..folder::Listed::default()
    };
    let _ = player.update(Message::Listed(Then::Queue, 4, Ok(files)));
    assert_eq!(player.more, Some(more.clone()));
    // A newer list that has no more takes the row away: it is the last
    // list's, and that one is whole.
    let short = folder::Listed {
        items: vec![watch("dQw4w9WgXcQ")],
        lists: vec!["A short list".into()],
        ..folder::Listed::default()
    };
    let _ = player.update(Message::Listed(Then::Queue, 5, Ok(short)));
    assert_eq!(player.more, None, "an older list's rest is not offered");
    // Answers come back in the order they finish: one asked for before
    // the newest list does not replace that list's rest.
    let newer = feeds::More {
        title: "The newer list".into(),
        ..more.clone()
    };
    let with_more = |seq, more: &feeds::More| {
        player_listed(
            seq,
            folder::Listed {
                lists: vec![more.title.clone()],
                more: Some(more.clone()),
                ..folder::Listed::default()
            },
        )
    };
    let _ = player.update(with_more(7, &newer));
    let _ = player.update(with_more(6, &more));
    assert_eq!(player.more, Some(newer), "the late answer is older");

    // Signed in, the feeds; and nothing of the sort before.
    let feed = |address: &str| Message::Open(vec![Location::parse(address)]);
    let has = |player: &Player, wanted: &Message| {
        rows(player)
            .iter()
            .any(|row| format!("{row:?}") == format!("{wanted:?}"))
    };
    let subscriptions = feed("youtube.com/feed/subscriptions");
    assert!(!has(&player, &subscriptions));
    player.stream.sign_in = signin::SignIn::browser("firefox").ok();
    assert!(has(&player, &subscriptions));
    assert!(has(&player, &feed("youtube.com/playlist?list=WL")));
    assert!(has(&player, &feed("youtube.com/feed/history")));

    // A video opened from a playlist offers the playlist.
    let queue_its = Message::QueueRestOfPlaylist;
    assert!(!has(&player, &queue_its));
    let from_a_playlist = player.playlist.len();
    player.playlist.extend([Location::Url(
        "https://www.youtube.com/watch?v=aqz-KE-bpKQ&list=PLx1".into(),
    )]);
    let _ = player.update(Message::PlayIndex(from_a_playlist));
    assert!(has(&player, &queue_its));

    // The keyboard walks the rows in the order they are drawn (#325):
    // the YouTube rows after Queue, before Accounts.
    let order: Vec<String> = rows(&player).iter().map(|row| format!("{row:?}")).collect();
    let at = |wanted: &Message| {
        let wanted = format!("{wanted:?}");
        order.iter().position(|row| *row == wanted).unwrap()
    };
    assert_eq!(at(&Message::NewWindow), 0);
    assert_eq!(at(&Message::OpenDialog), 1);
    assert_eq!(at(&subscriptions), at(&Message::TogglePlaylist) + 1);
    assert!(at(&queue_its) < at(&Message::ToggleAccounts));
}

/// The followed Twitch channels that are live (#509): asked for only while
/// on screen and signed in, again after a minute, the answer to an ask
/// overtaken by a sign-out dropped; the panel and its row only signed in.
#[test]
fn who_is_live_is_asked_for_while_it_is_shown() {
    let mut player = idle_player();
    let rows = |player: &Player| format!("{:?}", ui::menu_actions(player, Menu::Main));
    let asks = |player: &mut Player| {
        let before = format!("{:?}", player.following);
        let _ = player.update(Message::Tick);
        before != format!("{:?}", player.following)
    };
    // Signed out: nothing asked, no row, no panel.
    assert!(!asks(&mut player));
    assert!(!rows(&player).contains("ToggleFollowing"));
    let _ = player.update(Message::ToggleFollowing);
    assert!(player.following.live.is_empty());
    assert!(!player.following.open, "no panel signed out");

    player.twitch = Some("Somebody".into());
    assert!(rows(&player).contains("ToggleFollowing"));
    // The welcome screen is up: asked at the next tick, and once.
    assert!(asks(&mut player));
    assert!(player.following.busy());
    assert!(!asks(&mut player), "one ask at a time");

    let channel = twitch::Followed {
        login: "pgl".into(),
        about: twitch::Broadcast {
            title: Some("Grand Final".into()),
            channel: "PGL".into(),
            category: Some("Counter-Strike".into()),
            viewers: Some(73484),
            started: None,
        },
    };
    let serial = |player: &Player| player.following.last_ask();
    let _ = player.update(Message::Following(
        serial(&player),
        Ok(vec![channel.clone()]),
    ));
    assert_eq!(player.following.live, std::slice::from_ref(&channel));
    assert!(!player.following.busy());
    assert!(!asks(&mut player), "not again within the minute");

    // A channel opened from the panel puts the panel away.
    let _ = player.update(Message::ToggleFollowing);
    assert!(player.following.open);
    let _ = player.update(Message::Open(vec![Location::Url(channel.address())]));
    assert!(!player.following.open);

    // An error keeps what was listed, and says why.
    player.following = following::Following::default();
    player.following.live = vec![channel.clone()];
    assert!(asks(&mut player));
    let _ = player.update(Message::Following(
        serial(&player),
        Err("Twitch: no".into()),
    ));
    assert_eq!(player.following.problem.as_deref(), Some("Twitch: no"));
    assert_eq!(player.following.live, std::slice::from_ref(&channel));

    // Signed out while an ask is out: its answer is dropped.
    player.following = following::Following::default();
    assert!(asks(&mut player));
    let late = serial(&player);
    let _ = player.update(Message::TwitchSignOut);
    let _ = player.update(Message::Following(late, Ok(vec![channel])));
    assert!(player.following.live.is_empty());
    assert!(!rows(&player).contains("ToggleFollowing"));
    assert!(!asks(&mut player));
}

/// #325: the keyboard walks a menu. The rows it stands on are the rows that
/// are drawn — built by the same code — so what Enter sends is what a click
/// on the lit row would.
#[test]
fn the_keyboard_walks_the_main_menu() {
    let mut player = idle_player();
    let _ = player.handle(Message::OpenMenu(Menu::Main));
    assert_eq!(player.menu_row(), None, "a menu opens with no row lit");

    // Nothing is playing: "Take Snapshot" and "Show in Files" are greyed
    // and are not rows.
    let rows = ui::menu_actions(&player, Menu::Main);
    assert_eq!(rows.len(), 9);
    assert!(
        rows.iter().all(|row| !matches!(
            row,
            Message::FromMenu(inner) if matches!(**inner, Message::Snapshot | Message::ShowInFiles)
        )),
        "{rows:?}"
    );

    // ↓ from outside starts at the top, ↑ at the bottom, and both go round.
    let _ = player.handle(Message::MenuMove(1));
    assert_eq!(player.menu_row(), Some(0));
    let _ = player.handle(Message::MenuMove(-1));
    assert_eq!(player.menu_row(), Some(8));
    let _ = player.handle(Message::MenuMove(1));
    assert_eq!(player.menu_row(), Some(0));
    let _ = player.handle(Message::MenuEdge(Edge::End));
    assert_eq!(player.menu_row(), Some(8));
    let _ = player.handle(Message::MenuEdge(Edge::Start));
    assert_eq!(player.menu_row(), Some(0));

    // Enter on "Keyboard Shortcuts" does what clicking it does: the menu
    // closes and the sheet opens.
    let shortcuts = rows
        .iter()
        .position(|row| {
            matches!(row, Message::FromMenu(inner) if matches!(**inner, Message::ToggleShortcuts))
        })
        .expect("the entry is a row");
    for _ in 0..shortcuts {
        let _ = player.handle(Message::MenuMove(1));
    }
    let _ = player.handle(Message::MenuActivate);
    assert!(player.show_shortcuts);
    assert_eq!(player.menu, None);
}

/// "Show in Files" is for a file: an address is in no folder (#940).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_is_not_shown_in_files() {
    let offered = |player: &Player| {
        ui::menu_actions(player, Menu::Main).iter().any(
            |row| matches!(row, Message::FromMenu(inner) if matches!(**inner, Message::ShowInFiles)),
        )
    };
    let mut file = playing_file();
    assert!(offered(&file));
    file.engine.take().unwrap().teardown().await;

    let (mut stream, _site) = live_player().await;
    assert!(!offered(&stream));
    stream.engine.take().unwrap().teardown().await;
}

#[test]
fn a_cursor_does_not_outlive_its_menu() {
    let mut player = idle_player();
    let _ = player.handle(Message::OpenMenu(Menu::Main));
    let _ = player.handle(Message::MenuMove(1));
    let _ = player.handle(Message::Escape);
    assert_eq!(player.menu, None);

    // Enter with no menu chooses nothing.
    let _ = player.handle(Message::MenuActivate);
    assert!(!player.show_shortcuts && !player.show_about);

    // Another menu, or the same one again, starts with no row lit.
    let _ = player.handle(Message::OpenMenu(Menu::Options(Page::Root)));
    assert_eq!(player.menu_row(), None);
    let _ = player.handle(Message::OpenMenu(Menu::Options(Page::Root)));
    let _ = player.handle(Message::OpenMenu(Menu::Main));
    assert_eq!(player.menu_row(), None);

    // The volume popover has no rows: its control is the level.
    assert!(ui::menu_actions(&player, Menu::Volume).is_empty());
    let _ = player.handle(Message::OpenMenu(Menu::Volume));
    let _ = player.handle(Message::MenuMove(1));
    assert_eq!(player.menu_row(), None);
}

/// With nothing playing the ⚙ menu is down to the speed and the languages
/// the next video opens in, and walking a menu with no rows at all must not
/// divide by their count.
#[test]
fn a_menu_with_little_in_it_takes_the_keys_quietly() {
    let mut player = idle_player();
    let rows = ui::menu_actions(&player, Menu::Options(Page::Root));
    assert!(
        matches!(
            &rows[..],
            [Message::OpenPage(Page::Speed), Message::FromMenu(languages)]
                if matches!(**languages, Message::EditLanguages)
        ),
        "{rows:?}"
    );
    let _ = player.handle(Message::OpenMenu(Menu::Volume));
    let _ = player.handle(Message::MenuMove(1));
    let _ = player.handle(Message::MenuEdge(Edge::End));
    assert_eq!(player.menu_row(), None);
    // Enter with nothing lit chooses nothing, and closes nothing.
    let _ = player.handle(Message::MenuActivate);
    let _ = player.handle(Message::MenuInto);
    let _ = player.handle(Message::MenuBack);
    assert_eq!(player.menu, Some(Menu::Volume));
}

#[test]
fn in_a_menu_the_arrows_are_the_menus() {
    let none = Modifiers::empty();
    assert!(matches!(
        shortcut_in_menu(&Key::Named(Named::ArrowDown), none),
        Some(Message::MenuMove(1))
    ));
    assert!(matches!(
        shortcut_in_menu(&Key::Named(Named::ArrowUp), none),
        Some(Message::MenuMove(-1))
    ));
    assert!(matches!(
        shortcut_in_menu(&Key::Named(Named::Enter), none),
        Some(Message::MenuActivate)
    ));
    assert!(matches!(
        shortcut_in_menu(&Key::Named(Named::Home), none),
        Some(Message::MenuEdge(Edge::Start))
    ));
    // Into a page and out of it; no seeking from under a menu.
    assert!(matches!(
        shortcut_in_menu(&Key::Named(Named::ArrowRight), none),
        Some(Message::MenuInto)
    ));
    assert!(matches!(
        shortcut_in_menu(&Key::Named(Named::ArrowLeft), none),
        Some(Message::MenuBack)
    ));
    // Everything else keeps its meaning — Esc closes, `s` changes speed —
    // and Shift+→ is still the fine seek, which is not a bare arrow.
    assert!(matches!(
        shortcut_in_menu(&Key::Named(Named::Escape), none),
        Some(Message::Escape)
    ));
    assert!(matches!(
        shortcut_in_menu(&Key::Character("s".into()), none),
        Some(Message::CycleSpeed)
    ));
    assert!(matches!(
        shortcut_in_menu(&Key::Named(Named::ArrowRight), Modifiers::SHIFT),
        Some(Message::SeekFine(1))
    ));
}

/// The ⚙ menu by keyboard (#933): a row for each thing there is a choice
/// of; Enter or → into its page, onto what is in force; ← and Esc back,
/// onto the row it was opened from; Enter on what is in force closes the
/// menu, as a click on it does.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_keyboard_walks_the_options_menu_in_pages() {
    let mut player = playing_file();
    player.audio_devices.clear();
    let _ = player.handle(Message::OpenMenu(Menu::Options(Page::Root)));
    player.audio_devices.clear(); // this machine's own are not the test's
    let subtitles = Page::Subtitles { all: false };
    let rows = ui::menu_actions(&player, Menu::Options(Page::Root));
    // One quality, one audio track, no outputs: no rows for those.
    assert!(
        matches!(
            rows[..],
            [Message::OpenPage(Page::Speed), Message::OpenPage(page)] if page == subtitles
        ),
        "{rows:?}"
    );

    // Nothing is lit until a key is pressed, and → then does nothing.
    let _ = player.handle(Message::MenuInto);
    assert_eq!(player.menu, Some(Menu::Options(Page::Root)));

    // Into the speeds, onto 1.0×; ← back onto the row it came from.
    let _ = player.handle(Message::MenuMove(1));
    let _ = player.handle(Message::MenuInto);
    assert_eq!(player.menu, Some(Menu::Options(Page::Speed)));
    let speeds = ui::menu_actions(&player, Menu::Options(Page::Speed));
    let lit = &speeds[player.menu_row().expect("a row is lit")];
    assert!(matches!(lit, Message::CloseMenu), "{lit:?}");
    let _ = player.handle(Message::MenuBack);
    assert_eq!(player.menu, Some(Menu::Options(Page::Root)));
    assert_eq!(player.menu_row(), Some(0));
    // There is nothing before the first page.
    let _ = player.handle(Message::MenuBack);
    assert_eq!(player.menu, Some(Menu::Options(Page::Root)));

    // Into the subtitles with Enter: off is in force. Esc goes back a page
    // and then closes.
    let _ = player.handle(Message::MenuMove(1));
    let _ = player.handle(Message::MenuActivate);
    assert_eq!(player.menu, Some(Menu::Options(subtitles)));
    assert_eq!(player.menu_row(), Some(0));
    let _ = player.handle(Message::Escape);
    assert_eq!(player.menu, Some(Menu::Options(Page::Root)));
    assert_eq!(player.menu_row(), Some(1));
    let _ = player.handle(Message::MenuActivate);
    let _ = player.handle(Message::MenuActivate);
    assert_eq!(player.menu, None, "Off is in force already");

    // A page opened with the pointer lights no row, and ⚙ closes the menu
    // from it.
    let _ = player.handle(Message::OpenMenu(Menu::Options(Page::Root)));
    let _ = player.handle(Message::OpenPage(Page::Speed));
    assert_eq!(player.menu_row(), None);
    let _ = player.handle(Message::OpenMenu(Menu::Options(Page::Root)));
    assert_eq!(player.menu, None);

    // A choice on a page closes the menu.
    let _ = player.handle(Message::OpenMenu(Menu::Options(Page::Speed)));
    let _ = player.handle(Message::MenuEdge(Edge::End));
    let _ = player.handle(Message::MenuActivate);
    assert_eq!(player.speed, 2.0);
    assert_eq!(player.menu, None);
}

/// The first page of a dubbed video with subtitles and two qualities, as
/// YouTube serves one: a row for each, and the Audio page opens on the
/// original, the viewer's language and the one playing (#933).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dubbed_stream_has_a_page_for_each_choice() {
    use stream::fixture;
    let segments = fixture::segments(2).await;
    let site = fixture::site(&segments);
    {
        let mut files = site.lock().unwrap();
        let mut master = String::from("#EXTM3U\n");
        for tag in ["ar", "de", "es", "fr", "hi", "ja", "en-US"] {
            master += &format!(
                "#EXT-X-MEDIA:URI=\"audio.m3u8\",TYPE=AUDIO,GROUP-ID=\"a\",\
                 LANGUAGE=\"{tag}\",NAME=\"{tag}\",DEFAULT=NO,AUTOSELECT=YES\n"
            );
        }
        for (rate, size) in [(900_000, "160x120"), (400_000, "80x60")] {
            master += &format!(
                "#EXT-X-STREAM-INF:BANDWIDTH={rate},RESOLUTION={size},\
                 CODECS=\"avc1.42c00d,mp4a.40.2\",AUDIO=\"a\"\nvideo.m3u8\n"
            );
        }
        files.insert("/live/master.m3u8".into(), master.into_bytes());
        let video = fixture::playlist(0, 2, &[], true);
        let audio = String::from_utf8(video.clone()).unwrap();
        files.insert("/live/video.m3u8".into(), video);
        files.insert(
            "/live/audio.m3u8".into(),
            audio.replace("seg/", "a/").into_bytes(),
        );
        for (n, segment) in segments.iter().enumerate() {
            let mut demux = parallax::elements::TsDemux::new();
            let mut frames = demux.push(segment).unwrap();
            frames.extend(demux.flush());
            let start = frames.iter().filter_map(|f| f.pts).min().unwrap();
            files.insert(format!("/live/a/{n}.ts"), fixture::packed_audio(start, 1.0));
        }
    }
    let mut player = playing(&site, "/live/master.m3u8").await;
    player.stream.languages = vec!["fr".into(), "en".into()];
    let playing = player
        .audio_renditions()
        .iter()
        .find(|r| r.selected)
        .map(|r| r.name.clone())
        .expect("one is playing");
    player.playlist.current_entry_mut().unwrap().about.language = Some("en-US".into());

    let rows = ui::menu_actions(&player, Menu::Options(Page::Root));
    let pages: Vec<Page> = rows
        .iter()
        .map(|row| match row {
            Message::OpenPage(page) => *page,
            other => panic!("not a page: {other:?}"),
        })
        .collect();
    assert_eq!(
        pages,
        [
            Page::Speed,
            Page::Quality,
            Page::Audio { all: false },
            Page::Subtitles { all: false }
        ]
    );
    // Auto and the two there are.
    let qualities = ui::menu_actions(&player, Menu::Options(Page::Quality));
    assert_eq!(qualities.len(), 3);

    // `None` is the one playing: its row closes the menu.
    let languages = |all| -> Vec<Option<String>> {
        ui::menu_actions(&player, Menu::Options(Page::Audio { all }))
            .into_iter()
            .filter_map(|row| match row {
                Message::CloseMenu => Some(None),
                Message::FromMenu(inner) => match *inner {
                    Message::SelectAudio(name) => Some(Some(name)),
                    _ => None,
                },
                _ => None,
            })
            .collect()
    };
    let short = languages(false);
    let mut expected = vec!["en-US".to_string(), "fr".to_string()];
    if !expected.contains(&playing) {
        expected.push(playing.clone());
    }
    let named: Vec<String> = short
        .into_iter()
        .map(|name| name.unwrap_or_else(|| playing.clone()))
        .collect();
    assert_eq!(named, expected);
    assert_eq!(languages(true).len(), 7);
}

/// A long page opens on what the viewer understands, with the rest a row
/// away (#933).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_long_page_opens_on_what_the_viewer_wants() {
    let mut player = playing_file();
    player.stream.languages = vec!["fr".into(), "en".into()];
    let languages = ["ar", "de", "en", "es", "fr", "hi"];
    player.playlist.current_entry_mut().unwrap().about.captions = languages
        .map(|tag| youtube::Caption {
            id: tag.into(),
            language: tag.into(),
            name: tag.into(),
            generated: false,
            url: String::new(),
            family: None,
        })
        .into();
    let rows = |player: &Player, all| -> Vec<Message> {
        ui::menu_actions(player, Menu::Options(Page::Subtitles { all }))
    };
    let captions = |rows: &[Message]| -> Vec<String> {
        rows.iter()
            .filter_map(|row| match row {
                Message::FromMenu(inner) => match &**inner {
                    Message::ShowCaption(id) => Some(id.clone()),
                    _ => None,
                },
                _ => None,
            })
            .collect()
    };
    let more = Page::Subtitles { all: true };
    let opens_more = |row: &Message| matches!(row, Message::OpenPage(page) if *page == more);
    let short = rows(&player, false);
    assert_eq!(captions(&short), ["fr", "en"]);
    assert!(short.iter().any(opens_more));
    let long = rows(&player, true);
    assert_eq!(captions(&long), ["fr", "en", "ar", "de", "es", "hi"]);
    assert!(!long.iter().any(opens_more));

    // The one on screen is on the short page too, whatever its language:
    // it is the row that closes the menu.
    player.playlist.current_entry_mut().unwrap().subtitle = Some(Subtitle::Caption("hi".into()));
    let short = rows(&player, false);
    assert_eq!(captions(&short), ["fr", "en"]);
    assert!(matches!(short[3], Message::CloseMenu), "{short:?}");
}

/// The bar's subtitles button (#933): on with the first there is, off, and
/// on again with the ones that were on.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_subtitles_button_turns_the_same_ones_on_again() {
    let mut player = playing_file();
    let _ = player.update(Message::ToggleSubtitles);
    assert_eq!(player.subtitles_on(), None, "there are none");

    let file = |name: &str| Shown::Own(Subtitle::File(name.into()));
    player
        .playlist
        .current_entry_mut()
        .unwrap()
        .offer(["a.srt".into(), "b.srt".into()]);
    let _ = player.update(Message::ToggleSubtitles);
    assert_eq!(player.subtitles_on(), Some(file("a.srt")));
    let _ = player.update(Message::ShowSidecar("b.srt".into()));
    let _ = player.update(Message::ToggleSubtitles);
    assert_eq!(player.subtitles_on(), None);
    let _ = player.update(Message::ToggleSubtitles);
    assert_eq!(player.subtitles_on(), Some(file("b.srt")));
    // Turned off from the menu, it is remembered as well.
    let _ = player.update(Message::TrackOff(engine::TrackKind::Subtitle));
    let _ = player.update(Message::ToggleSubtitles);
    assert_eq!(player.subtitles_on(), Some(file("b.srt")));

    // And off with `j`, after the last of a video's own.
    let caption = |id: &str| youtube::Caption {
        id: id.into(),
        language: id.into(),
        name: id.into(),
        generated: false,
        url: String::new(),
        family: None,
    };
    let about = &mut player.playlist.current_entry_mut().unwrap().about;
    about.captions = vec![caption("de"), caption("es")];
    let last = Some(Shown::Own(Subtitle::Caption("es".into())));
    let _ = player.update(Message::ShowCaption("es".into()));
    assert_eq!(player.subtitles_on(), last);
    let _ = player.update(Message::CycleTrack(engine::TrackKind::Subtitle));
    assert_eq!(player.subtitles_on(), None);
    let _ = player.update(Message::ToggleSubtitles);
    assert_eq!(player.subtitles_on(), last);
}

/// #327: the loop key against a real file. Where the film "is" is where
/// the last seek aimed, so the marks are put down exactly.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_loop_key_marks_loops_and_lets_go() {
    use abloop::AbLoop;
    const MS: u64 = 1_000_000;
    let mut player = playing_file();

    player.seek.pending = Some(200 * MS);
    let _ = player.handle(Message::LoopMark);
    assert_eq!(player.ab, AbLoop::From(200 * MS));

    // Too close to the start: refused, said, and the start stays.
    player.seek.pending = Some(300 * MS);
    let _ = player.handle(Message::LoopMark);
    assert_eq!(player.ab, AbLoop::From(200 * MS));
    assert!(
        player
            .notices
            .iter()
            .any(|n| n.text.contains("after its start")),
        "the refusal is said"
    );

    // Far enough: the loop is on, and playback is sent back to its start —
    // to the frame.
    player.seek.pending = Some(1500 * MS);
    let _ = player.handle(Message::LoopMark);
    assert_eq!(player.ab, AbLoop::Between(200 * MS, 1500 * MS));
    assert_eq!(player.seek.pending, Some(200 * MS));
    assert!(player.seek.accurate);

    let _ = player.handle(Message::LoopMark);
    assert_eq!(player.ab, AbLoop::Off);
}

/// The loop's end may be marked once the film has run out (#939): it is
/// opened again at the loop's start, as any seek after the end does.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_loop_key_after_the_end_plays_the_loop() {
    const MS: u64 = 1_000_000;
    let mut player = playing_file();
    player.ab = abloop::AbLoop::From(200 * MS);
    player.ab_of = player.playlist.current_entry().map(|e| e.location.clone());
    player.ended = true;
    player.paused = true;
    player.position = ClockTime::from_millis(1500);

    let _ = player.update(Message::LoopMark);
    let at = 200 * MS;
    assert_eq!(player.resume_at, Some(ResumeAt { at, play: true }));
    assert!(!player.ended);
    assert_eq!(player.ab, abloop::AbLoop::Between(at, 1500 * MS));
}

/// The file plays at decode speed here, until the mailbox nobody is
/// draining fills — a few frames in, which is past this loop's end: a tick
/// that finds the position there sends it back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_tick_past_the_loops_end_goes_back_to_its_start() {
    use abloop::AbLoop;
    const MS: u64 = 1_000_000;
    let mut player = playing_file();
    player.ab = AbLoop::Between(100 * MS, 500 * MS);
    player.ab_of = player.playlist.current_entry().map(|e| e.location.clone());

    let mut went_back = false;
    for _ in 0..400 {
        let _ = player.poll();
        if player.seek.target() == Some(100 * MS) {
            went_back = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(went_back, "position {:?}", player.position);
    assert_eq!(
        player.ab,
        AbLoop::Between(100 * MS, 500 * MS),
        "still looping"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_live_stream_has_nothing_to_loop() {
    let (mut player, _site) = live_player().await;
    let _ = player.handle(Message::LoopMark);
    assert_eq!(player.ab, abloop::AbLoop::Off);
    assert!(
        player
            .notices
            .iter()
            .any(|n| n.text.contains("live stream"))
    );

    // And with nothing open the key does nothing at all.
    let mut idle = idle_player();
    let _ = idle.handle(Message::LoopMark);
    assert_eq!(idle.ab, abloop::AbLoop::Off);
}

/// #327: the picture keys change how the film is shown, go round, and do
/// nothing with no film open.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_picture_keys_turn_zoom_and_reshape() {
    use parallax::format::Rotation;
    use parallax::video::fit::{ViewAdjust, Zoom};

    let mut idle = idle_player();
    for message in [Message::Turn, Message::ToggleZoom, Message::CycleAspect] {
        let _ = idle.handle(message);
    }
    assert_eq!(idle.view, ViewAdjust::default());

    let mut player = playing_file();
    let _ = player.handle(Message::Turn);
    assert_eq!(player.view.turn, Rotation::Cw90);
    for _ in 0..3 {
        let _ = player.handle(Message::Turn);
    }
    assert_eq!(player.view.turn, Rotation::None, "four quarters is upright");

    let _ = player.handle(Message::ToggleZoom);
    assert_eq!(player.view.zoom, Zoom::Fill);
    let _ = player.handle(Message::ToggleZoom);
    assert_eq!(player.view.zoom, Zoom::Fit);

    let mut shapes = Vec::new();
    for _ in 0..4 {
        let _ = player.handle(Message::CycleAspect);
        shapes.push(player.view.aspect);
    }
    assert_eq!(
        shapes,
        [Some((16, 9)), Some((4, 3)), Some((235, 100)), None],
        "through the shapes and back to the film's own"
    );

    // It is remembered for this film and no other.
    let _ = player.handle(Message::Turn);
    assert_eq!(
        player.view_of,
        player.playlist.current_entry().map(|e| e.location.clone())
    );
}

#[test]
fn the_shapes_go_round() {
    assert_eq!(next_aspect(None), Some((16, 9)));
    assert_eq!(next_aspect(Some((235, 100))), None);
    // A shape that is not on the list — nothing sets one — goes home.
    assert_eq!(next_aspect(Some((5, 4))), None);
}

/// #325: a right-click on the title band opens a window menu on X11 too.
/// winit can ask the desktop for its menu on Wayland only, so where there
/// is no Wayland display the player draws one — and it works from the
/// keyboard like the others.
#[test]
fn the_title_bands_right_click_opens_a_window_menu_on_x11() {
    let mut player = idle_player();
    assert!(player.wayland.is_none(), "no Wayland display: X11");
    let _ = player.update(Message::WindowMenu);
    assert_eq!(player.menu, Some(Menu::Window));

    let rows = ui::menu_actions(&player, Menu::Window);
    let names: Vec<String> = rows.iter().map(|row| format!("{row:?}")).collect();
    assert_eq!(rows.len(), 4, "{names:?}");
    assert!(names[0].contains("WindowMinimize"), "{names:?}");
    assert!(names[1].contains("ToggleMaximize"), "{names:?}");
    assert!(names[2].contains("ToggleFullscreen"), "{names:?}");
    assert!(names[3].contains("Quit"), "{names:?}");

    // Down and Enter reach a row, as in the other menus.
    let _ = player.update(Message::MenuMove(1));
    assert_eq!(player.menu_cursor, Some((Menu::Window, 0)));

    // A second right-click puts it away.
    let _ = player.update(Message::WindowMenu);
    assert_eq!(player.menu, None);

    // On Wayland the desktop's own menu is asked for and none is drawn.
    player.wayland = Some(dnd::Display(1));
    let _ = player.update(Message::WindowMenu);
    assert_eq!(player.menu, None);
}
