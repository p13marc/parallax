//! MPRIS (#318): the desktop's media controls drive the player and see what
//! it plays — GNOME's top bar, KDE's applet, a headset's buttons, the
//! keyboard's play key (which the desktop, not the focused window, usually
//! receives), `playerctl`.
//!
//! `org.mpris.MediaPlayer2` and `org.mpris.MediaPlayer2.Player` at
//! `/org/mpris/MediaPlayer2`, under `org.mpris.MediaPlayer2.ParallaxPlayer` —
//! or, when another player already holds that name (`--new-window`), a name
//! of this process's own beneath it, as the specification asks.
//!
//! Two directions, neither of which touches the player's state from the bus:
//! what a controller asks becomes a [`Command`] on a channel the interface
//! reads as a subscription, and what the player is doing is a [`State`] it
//! publishes after every update into a `watch`. A task turns each change into
//! `PropertiesChanged` — so the bus reads a copy, and a controller sees a
//! change once it has happened, not when it was asked for. Position is the
//! one value read live and never announced, as the specification has it: a
//! controller polls it, and is told of a jump by `Seeked`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use iced::futures::Stream;
use tokio::runtime::Runtime;
use tokio::sync::{mpsc, watch};
use zbus::fdo::{RequestNameFlags, RequestNameReply};
use zbus::object_server::{InterfaceRef, SignalEmitter};
use zbus::{ObjectPath, OwnedVariant, Str, Variant};

use crate::playlist::Repeat;

/// The well-known name, and the stem of a second instance's.
pub const BUS_NAME: &str = "org.mpris.MediaPlayer2.ParallaxPlayer";

/// Where both interfaces are served — fixed by the specification.
const PATH: &str = "/org/mpris/MediaPlayer2";

/// The track id of nothing, fixed by the specification.
const NO_TRACK: &str = "/org/mpris/MediaPlayer2/TrackList/NoTrack";

/// The `mpris:trackid` of the track with this serial.
pub fn track_path(id: u64) -> String {
    format!("/com/github/p13marc/ParallaxPlayer/track/{id}")
}

/// What a controller asked for.
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    /// Come to the front.
    Raise,
    /// Quit, as the window's close would.
    Quit,
    /// Pause if playing, else play.
    PlayPause,
    /// Play; nothing if already playing.
    Play,
    /// Pause; nothing if not playing.
    Pause,
    /// Stop: pause, back at the start.
    Stop,
    /// The next entry.
    Next,
    /// The previous entry.
    Previous,
    /// Move by this many microseconds.
    Seek(i64),
    /// Go to this many microseconds into the track this path names.
    SetPosition {
        /// Whose position: a controller that answers late about a track
        /// that is no longer playing must not move the next one.
        track: String,
        /// Microseconds from the start.
        at_us: i64,
    },
    /// Open this URI and play it.
    OpenUri(String),
    /// Linear volume, 1.0 the unity gain; 0 or less mutes.
    Volume(f64),
    /// Playback rate; 0 or less pauses, as the specification has it.
    Rate(f64),
    /// What happens at the end of the track.
    Loop(Repeat),
    /// Enter or leave fullscreen.
    Fullscreen(bool),
}

/// `PlaybackStatus`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Status {
    /// Nothing open, or a file that played to its end.
    #[default]
    Stopped,
    /// Playing.
    Playing,
    /// Paused.
    Paused,
}

impl Status {
    fn name(self) -> &'static str {
        match self {
            Status::Stopped => "Stopped",
            Status::Playing => "Playing",
            Status::Paused => "Paused",
        }
    }
}

/// What is playing, for `Metadata`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Track {
    /// A serial that changes when another file is opened, and only then.
    pub id: u64,
    /// What to call it.
    pub title: String,
    /// Whose it is: a stream's channel (#502).
    pub artist: Option<String>,
    /// Where it is, as a URI.
    pub url: Option<String>,
    /// How long, in microseconds; `None` for a stream with no end.
    pub length_us: Option<i64>,
}

/// What the player is doing, as a controller is shown it.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    /// Playing, paused or stopped.
    pub status: Status,
    /// What is open.
    pub track: Option<Track>,
    /// Linear volume: 1.0 the unity gain, 0 muted.
    pub volume: f64,
    /// Playback rate.
    pub rate: f64,
    /// The slowest and fastest rates the player offers.
    pub rates: (f64, f64),
    /// What happens at the end of the track.
    pub repeat: Repeat,
    /// Whether Next would go anywhere.
    pub can_next: bool,
    /// Whether Previous would.
    pub can_previous: bool,
    /// Whether the position can be moved: not on a live stream.
    pub can_seek: bool,
    /// Whether the window fills the screen.
    pub fullscreen: bool,
    /// How many seeks have landed, and where the last one did, in
    /// microseconds — each landing is one `Seeked`.
    pub seeked: (u64, i64),
}

impl Default for State {
    fn default() -> Self {
        Self {
            status: Status::Stopped,
            track: None,
            volume: 1.0,
            rate: 1.0,
            rates: (1.0, 1.0),
            repeat: Repeat::Off,
            can_next: false,
            can_previous: false,
            can_seek: false,
            fullscreen: false,
            seeked: (0, 0),
        }
    }
}

/// The player's end of the bridge.
pub struct Bridge {
    state: watch::Sender<State>,
    position_us: Arc<AtomicI64>,
    commands: Mutex<Option<mpsc::UnboundedReceiver<Command>>>,
    /// The name this player is reachable by.
    pub name: String,
    _connection: zbus::Connection,
}

impl Bridge {
    /// Show controllers this state. Nothing is sent for a state they have.
    pub fn publish(&self, state: State, position_us: i64) {
        self.position_us.store(position_us, Ordering::Relaxed);
        self.state.send_if_modified(|shown| {
            let changed = *shown != state;
            if changed {
                *shown = state;
            }
            changed
        });
    }

    /// What controllers ask: the receiver, to the first caller only.
    pub fn take_commands(&self) -> Option<mpsc::UnboundedReceiver<Command>> {
        self.commands
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }
}

/// Everything the interfaces read, and where they send what they are asked.
#[derive(Clone)]
struct Shared {
    state: watch::Receiver<State>,
    position_us: Arc<AtomicI64>,
    commands: mpsc::UnboundedSender<Command>,
}

impl Shared {
    fn send(&self, command: Command) {
        // The player is gone and the process is on its way out.
        let _ = self.commands.send(command);
    }

    fn state(&self) -> watch::Ref<'_, State> {
        self.state.borrow()
    }
}

/// `org.mpris.MediaPlayer2`.
struct Root(Shared);

#[zbus::interface(name = "org.mpris.MediaPlayer2")]
impl Root {
    fn raise(&self) {
        self.0.send(Command::Raise);
    }

    fn quit(&self) {
        self.0.send(Command::Quit);
    }

    #[zbus(property(emits_changed_signal = "const"))]
    fn can_quit(&self) -> bool {
        true
    }

    #[zbus(property(emits_changed_signal = "const"))]
    fn can_raise(&self) -> bool {
        true
    }

    #[zbus(property)]
    fn fullscreen(&self) -> bool {
        self.0.state().fullscreen
    }

    #[zbus(property)]
    fn set_fullscreen(&self, fullscreen: bool) {
        self.0.send(Command::Fullscreen(fullscreen));
    }

    #[zbus(property(emits_changed_signal = "const"))]
    fn can_set_fullscreen(&self) -> bool {
        true
    }

    #[zbus(property(emits_changed_signal = "const"))]
    fn has_track_list(&self) -> bool {
        false
    }

    #[zbus(property(emits_changed_signal = "const"))]
    fn identity(&self) -> &str {
        "Parallax Player"
    }

    #[zbus(property(emits_changed_signal = "const"))]
    fn desktop_entry(&self) -> &str {
        crate::instance::APP_ID
    }

    #[zbus(property(emits_changed_signal = "const"))]
    fn supported_uri_schemes(&self) -> Vec<&str> {
        vec!["file", "http", "https"]
    }

    /// The desktop file's list.
    #[zbus(property(emits_changed_signal = "const"))]
    fn supported_mime_types(&self) -> Vec<&str> {
        vec![
            "video/mp4",
            "video/x-matroska",
            "video/webm",
            "video/quicktime",
            "video/x-m4v",
            "video/mp2t",
            "application/vnd.apple.mpegurl",
            "application/x-mpegurl",
        ]
    }
}

/// `org.mpris.MediaPlayer2.Player`.
struct Player(Shared);

#[zbus::interface(name = "org.mpris.MediaPlayer2.Player")]
impl Player {
    fn next(&self) {
        self.0.send(Command::Next);
    }

    fn previous(&self) {
        self.0.send(Command::Previous);
    }

    fn pause(&self) {
        self.0.send(Command::Pause);
    }

    fn play_pause(&self) {
        self.0.send(Command::PlayPause);
    }

    fn stop(&self) {
        self.0.send(Command::Stop);
    }

    fn play(&self) {
        self.0.send(Command::Play);
    }

    fn seek(&self, offset: i64) {
        self.0.send(Command::Seek(offset));
    }

    fn set_position(&self, track_id: ObjectPath<'_>, position: i64) {
        self.0.send(Command::SetPosition {
            track: track_id.as_str().to_owned(),
            at_us: position,
        });
    }

    fn open_uri(&self, uri: String) {
        self.0.send(Command::OpenUri(uri));
    }

    #[zbus(signal)]
    async fn seeked(emitter: &SignalEmitter<'_>, position: i64) -> zbus::Result<()>;

    #[zbus(property)]
    fn playback_status(&self) -> &'static str {
        self.0.state().status.name()
    }

    #[zbus(property)]
    fn loop_status(&self) -> &'static str {
        match self.0.state().repeat {
            Repeat::Off => "None",
            Repeat::One => "Track",
            Repeat::All => "Playlist",
        }
    }

    #[zbus(property)]
    fn set_loop_status(&self, status: String) -> zbus::Result<()> {
        let repeat = match status.as_str() {
            "None" => Repeat::Off,
            "Track" => Repeat::One,
            "Playlist" => Repeat::All,
            other => {
                return Err(
                    zbus::fdo::Error::InvalidArgs(format!("no loop status {other:?}")).into(),
                );
            }
        };
        self.0.send(Command::Loop(repeat));
        Ok(())
    }

    #[zbus(property)]
    fn rate(&self) -> f64 {
        self.0.state().rate
    }

    #[zbus(property)]
    fn set_rate(&self, rate: f64) {
        self.0.send(Command::Rate(rate));
    }

    #[zbus(property)]
    fn minimum_rate(&self) -> f64 {
        self.0.state().rates.0
    }

    #[zbus(property)]
    fn maximum_rate(&self) -> f64 {
        self.0.state().rates.1
    }

    #[zbus(property)]
    fn metadata(&self) -> HashMap<String, OwnedVariant> {
        metadata(self.0.state().track.as_ref())
    }

    #[zbus(property)]
    fn volume(&self) -> f64 {
        self.0.state().volume
    }

    #[zbus(property)]
    fn set_volume(&self, volume: f64) {
        self.0.send(Command::Volume(volume));
    }

    /// Read live, never announced: a controller polls it.
    #[zbus(property(emits_changed_signal = "false"))]
    fn position(&self) -> i64 {
        self.0.position_us.load(Ordering::Relaxed)
    }

    #[zbus(property)]
    fn can_go_next(&self) -> bool {
        self.0.state().can_next
    }

    #[zbus(property)]
    fn can_go_previous(&self) -> bool {
        self.0.state().can_previous
    }

    #[zbus(property)]
    fn can_play(&self) -> bool {
        self.0.state().track.is_some()
    }

    #[zbus(property)]
    fn can_pause(&self) -> bool {
        self.0.state().track.is_some()
    }

    #[zbus(property)]
    fn can_seek(&self) -> bool {
        self.0.state().can_seek
    }

    #[zbus(property(emits_changed_signal = "const"))]
    fn can_control(&self) -> bool {
        true
    }
}

/// `Metadata` for `track`: the id always (the specification requires one,
/// and names the one for nothing), the rest when known.
fn metadata(track: Option<&Track>) -> HashMap<String, OwnedVariant> {
    let mut map = HashMap::new();
    let id = track.map_or_else(|| NO_TRACK.to_owned(), |t| track_path(t.id));
    let path = ObjectPath::try_from(id).expect("a track path is an object path");
    map.insert("mpris:trackid".to_owned(), OwnedVariant::from(path));
    let Some(track) = track else {
        return map;
    };
    map.insert(
        "xesam:title".to_owned(),
        OwnedVariant::from(Str::from(track.title.clone())),
    );
    // A list, by the specification: a song can have several.
    if let Some(artist) = &track.artist
        && let Ok(artists) = OwnedVariant::try_from(Variant::from(vec![artist.clone()]))
    {
        map.insert("xesam:artist".to_owned(), artists);
    }
    if let Some(url) = &track.url {
        map.insert(
            "xesam:url".to_owned(),
            OwnedVariant::from(Str::from(url.clone())),
        );
    }
    if let Some(length) = track.length_us {
        map.insert("mpris:length".to_owned(), OwnedVariant::from(length));
    }
    map
}

/// Serve both interfaces on `connection` and take a name for them.
///
/// The name is the well-known one if it is free, else one of this process's
/// own beneath it. Must run on a runtime that outlives the bridge: the task
/// that announces changes is spawned there.
pub async fn serve(connection: zbus::Connection) -> zbus::Result<Bridge> {
    let (state_tx, state_rx) = watch::channel(State::default());
    let (commands_tx, commands_rx) = mpsc::unbounded_channel();
    let shared = Shared {
        state: state_rx.clone(),
        position_us: Arc::new(AtomicI64::new(0)),
        commands: commands_tx,
    };
    let server = connection.object_server();
    // Serve before taking the name: a controller that sees the name appear
    // asks for the properties at once.
    server.at(PATH, Root(shared.clone())).await?;
    server.at(PATH, Player(shared.clone())).await?;
    let name = take_name(&connection).await?;

    let root = server.interface::<_, Root>(PATH).await?;
    let player = server.interface::<_, Player>(PATH).await?;
    tokio::spawn(announce_changes(root, player, state_rx));

    Ok(Bridge {
        state: state_tx,
        position_us: shared.position_us,
        commands: Mutex::new(Some(commands_rx)),
        name,
        _connection: connection,
    })
}

/// The well-known name, else `….instance<pid>` (the specification's
/// convention), else one made of the connection's unique name. The last is
/// for the Flatpak: every sandbox has its own PID namespace, so instances
/// share a PID and a third would find both names taken; a unique name is
/// unique on the bus by definition.
async fn take_name(connection: &zbus::Connection) -> zbus::Result<String> {
    let unique = connection
        .unique_name()
        .map(|name| name.trim_start_matches(':').replace(['.', '-'], "_"));
    let names = [
        Some(BUS_NAME.to_owned()),
        Some(format!("{BUS_NAME}.instance{}", std::process::id())),
        unique.map(|unique| format!("{BUS_NAME}.instance_{unique}")),
    ];
    for name in names.into_iter().flatten() {
        match connection
            .request_name_with_flags(name.as_str(), RequestNameFlags::DO_NOT_QUEUE)
            .await
        {
            Ok(RequestNameReply::PrimaryOwner | RequestNameReply::AlreadyOwner) => {
                return Ok(name);
            }
            Ok(RequestNameReply::Exists | RequestNameReply::InQueue)
            | Err(zbus::Error::NameTaken) => continue,
            Err(e) => return Err(e),
        }
    }
    Err(zbus::Error::NameTaken)
}

/// Turn each published change into `PropertiesChanged`, and each landed seek
/// into `Seeked`. Ends when the bridge is dropped.
async fn announce_changes(
    root: InterfaceRef<Root>,
    player: InterfaceRef<Player>,
    mut state: watch::Receiver<State>,
) {
    let mut shown = state.borrow_and_update().clone();
    while state.changed().await.is_ok() {
        let now = state.borrow_and_update().clone();
        if let Err(e) = announce(&root, &player, &shown, &now).await {
            tracing::debug!("could not announce a player change over MPRIS: {e}");
        }
        shown = now;
    }
}

async fn announce(
    root: &InterfaceRef<Root>,
    player: &InterfaceRef<Player>,
    was: &State,
    now: &State,
) -> zbus::Result<()> {
    let emitter = player.signal_emitter();
    let iface = player.get().await;
    if was.status != now.status {
        iface.playback_status_changed(emitter).await?;
    }
    if was.track != now.track {
        iface.metadata_changed(emitter).await?;
        iface.can_play_changed(emitter).await?;
        iface.can_pause_changed(emitter).await?;
    }
    if was.volume != now.volume {
        iface.volume_changed(emitter).await?;
    }
    if was.rate != now.rate {
        iface.rate_changed(emitter).await?;
    }
    if was.rates != now.rates {
        iface.minimum_rate_changed(emitter).await?;
        iface.maximum_rate_changed(emitter).await?;
    }
    if was.repeat != now.repeat {
        iface.loop_status_changed(emitter).await?;
    }
    if was.can_next != now.can_next {
        iface.can_go_next_changed(emitter).await?;
    }
    if was.can_previous != now.can_previous {
        iface.can_go_previous_changed(emitter).await?;
    }
    if was.can_seek != now.can_seek {
        iface.can_seek_changed(emitter).await?;
    }
    if was.seeked.0 != now.seeked.0 {
        Player::seeked(emitter, now.seeked.1).await?;
    }
    drop(iface);
    if was.fullscreen != now.fullscreen {
        root.get()
            .await
            .fullscreen_changed(root.signal_emitter())
            .await?;
    }
    Ok(())
}

/// The player's bridge, once [`start`] made one.
static BRIDGE: OnceLock<Bridge> = OnceLock::new();

/// Serve MPRIS on the session bus for the life of the process.
///
/// `runtime` carries the bus connection and must outlive the player. Without
/// a session bus the player runs without media controls.
pub fn start(runtime: &Runtime) {
    let served = runtime.block_on(async {
        let connection = zbus::Connection::session().await?;
        serve(connection).await
    });
    match served {
        Ok(bridge) => {
            tracing::debug!("media controls as {}", bridge.name);
            let _ = BRIDGE.set(bridge);
        }
        Err(e) => tracing::info!("no media controls: {e}"),
    }
}

/// Show controllers this state. Nothing happens without [`start`].
pub fn publish(state: State, position_us: i64) {
    if let Some(bridge) = BRIDGE.get() {
        bridge.publish(state, position_us);
    }
}

/// What controllers ask, for a `Subscription`. Ends at once without
/// [`start`].
pub fn commands() -> impl Stream<Item = Command> {
    let rx = BRIDGE.get().and_then(Bridge::take_commands);
    iced::futures::stream::unfold(rx, |rx| async move {
        let mut rx = rx?;
        let command = rx.recv().await?;
        Some((command, Some(rx)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_names_the_track_or_says_there_is_none() {
        let none = metadata(None);
        assert_eq!(none.len(), 1);
        let id: ObjectPath<'_> = none["mpris:trackid"].downcast_ref().unwrap();
        assert_eq!(id.as_str(), NO_TRACK);

        let track = Track {
            id: 7,
            title: "a film".into(),
            artist: None,
            url: Some("file:///tmp/a%20film.mkv".into()),
            length_us: Some(90_000_000),
        };
        let map = metadata(Some(&track));
        let id: ObjectPath<'_> = map["mpris:trackid"].downcast_ref().unwrap();
        assert_eq!(id.as_str(), track_path(7));
        let title: &str = map["xesam:title"].downcast_ref().unwrap();
        assert_eq!(title, "a film");
        assert!(!map.contains_key("xesam:artist"));
        let by = metadata(Some(&Track {
            artist: Some("Blender".into()),
            ..track.clone()
        }));
        let artists: Vec<String> = by["xesam:artist"].clone().try_into().unwrap();
        assert_eq!(artists, ["Blender"]);
        let length: i64 = map["mpris:length"].downcast_ref().unwrap();
        assert_eq!(length, 90_000_000);

        // A live stream has no length, and says nothing rather than zero.
        let live = metadata(Some(&Track {
            length_us: None,
            ..track
        }));
        assert!(!live.contains_key("mpris:length"));
    }

    /// A `dbus-daemon` of the test's own, on a socket in a fresh directory:
    /// nothing here can reach the user's session bus, or a player on it.
    struct PrivateBus {
        daemon: std::process::Child,
        address: String,
        _dir: tempfile::TempDir,
    }

    impl PrivateBus {
        fn start() -> Option<Self> {
            use std::io::BufRead;
            let dir = tempfile::tempdir().ok()?;
            let socket = dir.path().join("bus");
            let mut daemon = std::process::Command::new("dbus-daemon")
                .args(["--session", "--nofork", "--print-address=1"])
                .arg(format!("--address=unix:path={}", socket.display()))
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::null())
                .spawn()
                .ok()?;
            let mut line = String::new();
            std::io::BufReader::new(daemon.stdout.take()?)
                .read_line(&mut line)
                .ok()?;
            Some(Self {
                daemon,
                address: line.trim().to_owned(),
                _dir: dir,
            })
        }

        async fn connect(&self) -> zbus::Connection {
            zbus::connection::Builder::address(self.address.as_str())
                .build()
                .await
                .unwrap()
        }
    }

    impl Drop for PrivateBus {
        fn drop(&mut self) {
            let _ = self.daemon.kill();
            let _ = self.daemon.wait();
        }
    }

    const PLAYER: &str = "org.mpris.MediaPlayer2.Player";

    fn playing() -> State {
        State {
            status: Status::Playing,
            track: Some(Track {
                id: 3,
                title: "a film".into(),
                artist: None,
                url: None,
                length_us: Some(60_000_000),
            }),
            volume: 0.5,
            can_next: true,
            can_seek: true,
            rates: (0.5, 2.0),
            ..State::default()
        }
    }

    /// The whole round trip on a real bus: a controller reads what the
    /// player published, what it asks arrives as commands, a change is
    /// announced, a landed seek is a `Seeked`, and a second player takes a
    /// name of its own. Skips where there is no `dbus-daemon`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_controller_sees_the_player_and_drives_it() {
        use iced::futures::StreamExt;
        use std::time::Duration;
        use zbus::names::InterfaceName;

        let Some(bus) = PrivateBus::start() else {
            // CI installs it: there, a skip would be a green test that
            // exercised nothing.
            assert!(
                std::env::var_os("CI").is_none(),
                "dbus-daemon is missing on CI, and this test needs it"
            );
            eprintln!("skipping: no dbus-daemon");
            return;
        };
        let bridge = serve(bus.connect().await).await.expect("serving");
        assert_eq!(bridge.name, BUS_NAME);
        let mut commands = bridge.take_commands().unwrap();
        bridge.publish(playing(), 1_500_000);

        let client = bus.connect().await;
        let props = zbus::fdo::PropertiesProxy::builder(&client)
            .destination(BUS_NAME)
            .path(PATH)
            .build()
            .await
            .unwrap();
        let player = InterfaceName::from_static_str_unchecked(PLAYER);
        let get = |name: &'static str| {
            let props = props.clone();
            let player = player.clone();
            async move { props.get(player, name).await.unwrap() }
        };
        let status: String = get("PlaybackStatus").await.try_into().unwrap();
        assert_eq!(status, "Playing");
        let position: i64 = get("Position").await.try_into().unwrap();
        assert_eq!(position, 1_500_000);
        let next: bool = get("CanGoNext").await.try_into().unwrap();
        assert!(next);
        let metadata: HashMap<String, OwnedVariant> = get("Metadata").await.try_into().unwrap();
        let id: ObjectPath<'_> = metadata["mpris:trackid"].downcast_ref().unwrap();
        assert_eq!(id.as_str(), track_path(3));
        let identity: String = props
            .get(
                InterfaceName::from_static_str_unchecked("org.mpris.MediaPlayer2"),
                "Identity",
            )
            .await
            .unwrap()
            .try_into()
            .unwrap();
        assert_eq!(identity, "Parallax Player");

        // What a controller asks, as commands.
        let call = |member: &'static str, body: Option<(i64,)>| {
            let client = client.clone();
            async move {
                match body {
                    Some(body) => client
                        .call_method(Some(BUS_NAME), PATH, Some(PLAYER), member, &body)
                        .await
                        .unwrap(),
                    None => client
                        .call_method(Some(BUS_NAME), PATH, Some(PLAYER), member, &())
                        .await
                        .unwrap(),
                };
            }
        };
        call("PlayPause", None).await;
        call("Seek", Some((-5_000_000,))).await;
        client
            .call_method(
                Some(BUS_NAME),
                PATH,
                Some(PLAYER),
                "SetPosition",
                &(ObjectPath::try_from(track_path(3)).unwrap(), 42i64),
            )
            .await
            .unwrap();
        props
            .set(player.clone(), "Volume", &zbus::Variant::from(0.25f64))
            .await
            .unwrap();
        props
            .set(player.clone(), "LoopStatus", &zbus::Variant::from("Track"))
            .await
            .unwrap();
        assert!(
            props
                .set(
                    player.clone(),
                    "LoopStatus",
                    &zbus::Variant::from("Sometimes")
                )
                .await
                .is_err(),
            "an unknown loop status is refused"
        );
        let mut got = Vec::new();
        for _ in 0..5 {
            got.push(
                tokio::time::timeout(Duration::from_secs(5), commands.recv())
                    .await
                    .unwrap()
                    .unwrap(),
            );
        }
        assert_eq!(
            got,
            [
                Command::PlayPause,
                Command::Seek(-5_000_000),
                Command::SetPosition {
                    track: track_path(3),
                    at_us: 42
                },
                Command::Volume(0.25),
                Command::Loop(Repeat::One),
            ]
        );

        // Changes are announced; a landed seek is a `Seeked`.
        let rule = zbus::MatchRule::builder()
            .msg_type(zbus::message::Type::Signal)
            .path(PATH)
            .build()
            .unwrap();
        let mut signals = zbus::MessageStream::for_match_rule(rule, &client, None)
            .await
            .unwrap();
        let paused = State {
            status: Status::Paused,
            seeked: (1, 7_000_000),
            ..playing()
        };
        bridge.publish(paused, 7_000_000);
        let (mut status_changed, mut seeked) = (None, None);
        while status_changed.is_none() || seeked.is_none() {
            let message = tokio::time::timeout(Duration::from_secs(5), signals.next())
                .await
                .expect("the changes are announced")
                .unwrap()
                .unwrap();
            let header = message.header();
            match header.member().map(|m| m.as_str()) {
                Some("PropertiesChanged") => {
                    let (iface, changed, _): (String, HashMap<String, OwnedVariant>, Vec<String>) =
                        message.body().deserialize().unwrap();
                    assert_eq!(iface, PLAYER);
                    if let Some(value) = changed.get("PlaybackStatus") {
                        let value: &str = value.downcast_ref().unwrap();
                        status_changed = Some(value.to_owned());
                    }
                }
                Some("Seeked") => seeked = Some(message.body().deserialize::<i64>().unwrap()),
                _ => {}
            }
        }
        assert_eq!(status_changed.as_deref(), Some("Paused"));
        assert_eq!(seeked, Some(7_000_000));

        // A second player on the same bus answers under a name of its own,
        // and a third with the same PID — every Flatpak sandbox counts PIDs
        // from 1 — under one made of its connection's unique name.
        let second = serve(bus.connect().await).await.expect("serving again");
        assert_eq!(
            second.name,
            format!("{BUS_NAME}.instance{}", std::process::id())
        );
        let third = serve(bus.connect().await).await.expect("serving a third");
        assert!(
            third.name.starts_with(&format!("{BUS_NAME}.instance_")),
            "{}",
            third.name
        );
        assert!(zbus::names::WellKnownName::try_from(third.name.as_str()).is_ok());
    }
}
