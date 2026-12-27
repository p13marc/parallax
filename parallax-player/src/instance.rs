//! One player per session (#313), unless another window is asked for.
//!
//! Opening a file from the file manager while the player runs used to start a
//! second player — five files selected, five windows, five soundtracks — and
//! the two then raced each other's `recent` file. The first instance now owns
//! the application id on the session bus and serves
//! `org.freedesktop.Application`, the interface GApplication uses; a second
//! launch hands its files to that one with `Open` (or raises it with
//! `Activate`) and exits.
//!
//! The desktop file is not `DBusActivatable`: that would need a D-Bus service
//! file the Flatpak and a `cargo install` would each have to install. Plain
//! `Exec=… %F` plus this hand-off gives the same behaviour from both.
//!
//! A second *window* is a second player: ☰ → New Window, Ctrl+N and the
//! desktop file's "New Window" action start this program again with
//! `--new-window` ([`open_window`]), so two films share nothing but the
//! state on disk (`settings`, `recent`), and one that stalls leaves the
//! other alone. Such a player waits in line for the name ([`stand_by`]):
//! what the file manager opens goes to the oldest window still there.

use std::collections::HashMap;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Mutex;

use crate::location::Location;

use iced::futures::Stream;
use tokio::runtime::Runtime;
use tokio::sync::mpsc;
use zbus::fdo::{RequestNameFlags, RequestNameReply};
use zbus::{OwnedVariant, Variant};

/// The application id: the desktop file's name, the Wayland `app_id`, the
/// X11 `WM_CLASS`, and the bus name the running instance owns.
pub const APP_ID: &str = "com.github.p13marc.ParallaxPlayer";

/// `org.freedesktop.Application`'s object path: the id with `/` for `.`.
const OBJECT_PATH: &str = "/com/github/p13marc/ParallaxPlayer";

const INTERFACE: &str = "org.freedesktop.Application";

/// What another launch asked of this one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Request {
    /// Play these files now, as the file manager's "Open" means.
    Open(Vec<Location>),
    /// Come to the front.
    Activate,
}

/// What [`claim`] found.
pub enum Claim {
    /// This is the instance. The connection holds the name; keep it alive.
    Primary(zbus::Connection),
    /// Another instance took the request; this process is done.
    Forwarded,
    /// No session bus, or it refused: run on our own.
    Alone(String),
}

/// Requests for this player, taken once by [`requests`].
static REQUESTS: Mutex<Option<mpsc::UnboundedReceiver<Request>>> = Mutex::new(None);

struct Application {
    requests: mpsc::UnboundedSender<Request>,
}

#[zbus::interface(name = "org.freedesktop.Application")]
impl Application {
    fn activate(&self, _platform_data: HashMap<String, OwnedVariant>) {
        let _ = self.requests.send(Request::Activate);
    }

    fn open(&self, uris: Vec<String>, _platform_data: HashMap<String, OwnedVariant>) {
        let files: Vec<Location> = uris.iter().filter_map(|u| location_of(u)).collect();
        tracing::info!("another launch handed over {} file(s)", files.len());
        let request = if files.is_empty() {
            Request::Activate
        } else {
            Request::Open(files)
        };
        let _ = self.requests.send(request);
    }

    /// The player exports no actions.
    fn activate_action(
        &self,
        _action_name: String,
        _parameter: Vec<OwnedVariant>,
        _platform_data: HashMap<String, OwnedVariant>,
    ) {
    }
}

/// Become the instance, or hand `files` to the one that already is.
///
/// Runs on `runtime`, which must outlive the returned connection: zbus
/// drives the connection from tasks spawned there.
pub fn claim(runtime: &Runtime, files: &[Location]) -> Claim {
    runtime.block_on(async {
        let connection = match zbus::Connection::session().await {
            Ok(connection) => connection,
            Err(e) => return Claim::Alone(format!("no session bus: {e}")),
        };
        let rx = match serve(&connection).await {
            Ok(rx) => rx,
            Err(e) => return Claim::Alone(format!("could not serve {INTERFACE}: {e}")),
        };
        match connection
            .request_name_with_flags(APP_ID, RequestNameFlags::DO_NOT_QUEUE)
            .await
        {
            Ok(RequestNameReply::PrimaryOwner | RequestNameReply::AlreadyOwner) => {
                *REQUESTS.lock().unwrap_or_else(|e| e.into_inner()) = Some(rx);
                Claim::Primary(connection)
            }
            Ok(RequestNameReply::Exists | RequestNameReply::InQueue)
            | Err(zbus::Error::NameTaken) => {
                match forward(&connection, files).await {
                    Ok(()) => Claim::Forwarded,
                    // The owner is there but not answering — hung, or not a
                    // player at all. Opening a window beats doing nothing.
                    Err(e) => Claim::Alone(format!("the running player did not answer: {e}")),
                }
            }
            Err(e) => Claim::Alone(format!("could not claim {APP_ID}: {e}")),
        }
    })
}

/// Serve [`INTERFACE`] on `connection`; what is asked arrives on the channel.
///
/// Before the name is asked for: a launch that finds the name must find the
/// object behind it, or its `Open` is lost.
async fn serve(connection: &zbus::Connection) -> zbus::Result<mpsc::UnboundedReceiver<Request>> {
    let (tx, rx) = mpsc::unbounded_channel();
    connection
        .object_server()
        .at(OBJECT_PATH, Application { requests: tx })
        .await?;
    Ok(rx)
}

/// Another window beside the instance: wait in line for its name, to be the
/// instance once every older window has closed — or at once, when there is
/// none. The connection keeps the place; `None` where there is no bus to
/// wait on, which costs nothing but that.
pub fn stand_by(runtime: &Runtime) -> Option<zbus::Connection> {
    let waited = runtime.block_on(async {
        let connection = zbus::Connection::session().await?;
        let rx = wait_in_line(&connection).await?;
        zbus::Result::Ok((connection, rx))
    });
    match waited {
        Ok((connection, rx)) => {
            *REQUESTS.lock().unwrap_or_else(|e| e.into_inner()) = Some(rx);
            Some(connection)
        }
        Err(e) => {
            tracing::debug!("not in line for {APP_ID}: {e}");
            None
        }
    }
}

/// [`stand_by`] on a connection: serve, then ask for the name with no flag
/// at all, so that its owner keeps it and the bus hands it over when that
/// one leaves. Not zbus's *default* flags, which are the opposite: replace
/// the owner, and do not queue.
async fn wait_in_line(
    connection: &zbus::Connection,
) -> zbus::Result<mpsc::UnboundedReceiver<Request>> {
    let rx = serve(connection).await?;
    connection
        .request_name_with_flags(APP_ID, RequestNameFlags::empty())
        .await?;
    Ok(rx)
}

/// Open another window: this program again, as a player of its own.
///
/// It outlives this one, in the Flatpak too, whose sandbox stays until the
/// last process in it is gone.
pub fn open_window() -> std::io::Result<()> {
    let mut child = window_command(&std::env::current_exe()?).spawn()?;
    // Wait for it somewhere, or it stays a zombie once its window closes.
    // The window is open by now, whatever becomes of the thread.
    let waiting = std::thread::Builder::new()
        .name("player-window".into())
        .spawn(move || child.wait());
    if let Err(e) = waiting {
        tracing::warn!("no thread to wait for the new window: {e}");
    }
    Ok(())
}

/// The command [`open_window`] runs.
fn window_command(program: &Path) -> Command {
    use std::os::unix::process::CommandExt;
    let mut command = Command::new(program);
    command
        .arg("--new-window")
        // This window's launch, long since answered: not the new one's.
        .env_remove("XDG_ACTIVATION_TOKEN")
        .env_remove("DESKTOP_STARTUP_ID")
        .stdin(Stdio::null())
        // stdout is this run's `stats:` line, which something may parse.
        .stdout(Stdio::null())
        // ^C in the terminal this one was started from closes this one.
        .process_group(0);
    command
}

/// Hand `files` (or a bare activation) to the running instance.
async fn forward(connection: &zbus::Connection, files: &[Location]) -> zbus::Result<()> {
    let mut platform_data: HashMap<&str, Variant<'_>> = HashMap::new();
    // The launcher's token, per the spec, so the running instance may take
    // focus. Wayland refuses focus to a window that asks without one.
    let token = std::env::var("XDG_ACTIVATION_TOKEN")
        .or_else(|_| std::env::var("DESKTOP_STARTUP_ID"))
        .ok();
    if let Some(token) = &token {
        platform_data.insert("activation-token", Variant::from(token.as_str()));
        platform_data.insert("desktop-startup-id", Variant::from(token.as_str()));
    }
    if files.is_empty() {
        connection
            .call_method(
                Some(APP_ID),
                OBJECT_PATH,
                Some(INTERFACE),
                "Activate",
                &(platform_data,),
            )
            .await?;
    } else {
        // Absolute: the running instance has its own working directory.
        // An address is already a URI, and goes as it is.
        let uris: Vec<String> = files
            .iter()
            .map(|f| match f {
                Location::File(path) => file_uri(path),
                Location::Url(url) => url.clone(),
            })
            .collect();
        connection
            .call_method(
                Some(APP_ID),
                OBJECT_PATH,
                Some(INTERFACE),
                "Open",
                &(uris, platform_data),
            )
            .await?;
    }
    Ok(())
}

/// Tell the desktop that the player could not start (#317).
///
/// Launched from the dock, stderr goes nowhere and a failure looks like
/// nothing happened. Skipped when stderr is a terminal: whoever is there has
/// already read the error.
pub fn notify_failure(runtime: &Runtime, summary: &str, body: &str) {
    use std::io::IsTerminal;
    if std::io::stderr().is_terminal() {
        return;
    }
    let sent = runtime.block_on(async {
        let connection = zbus::Connection::session().await?;
        let hints: HashMap<&str, Variant<'_>> = HashMap::new();
        connection
            .call_method(
                Some("org.freedesktop.Notifications"),
                "/org/freedesktop/Notifications",
                Some("org.freedesktop.Notifications"),
                "Notify",
                &(
                    "Parallax Player",
                    0u32,
                    APP_ID,
                    summary,
                    body,
                    Vec::<&str>::new(),
                    hints,
                    -1i32,
                ),
            )
            .await?;
        zbus::Result::Ok(())
    });
    if let Err(e) = sent {
        tracing::debug!("could not post the failure notification: {e}");
    }
}

/// What a URI handed over by another launch points at: a file, or — since
/// the player opens them (#350) — a network address.
fn location_of(uri: &str) -> Option<Location> {
    Location::of_uri(uri)
}

/// A `file://` URI for `path`, made absolute against this process's
/// working directory. The inverse of [`crate::dialog::path_of`].
pub fn file_uri(path: &Path) -> String {
    use percent_encoding::{NON_ALPHANUMERIC, percent_encode};
    // Everything but the unreserved characters and the separator.
    const PATH: &percent_encoding::AsciiSet = &NON_ALPHANUMERIC
        .remove(b'/')
        .remove(b'-')
        .remove(b'.')
        .remove(b'_')
        .remove(b'~');
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    format!(
        "file://{}",
        percent_encode(absolute.as_os_str().as_bytes(), PATH)
    )
}

/// What other launches ask of this one, for a `Subscription`.
///
/// The receiver is taken the first time; Iced keeps a subscription running
/// for as long as `subscription()` returns it, so it is taken once.
pub fn requests() -> impl Stream<Item = Request> {
    let rx = REQUESTS.lock().unwrap_or_else(|e| e.into_inner()).take();
    iced::futures::stream::unfold(rx, |rx| async move {
        let mut rx = rx?;
        let request = rx.recv().await?;
        Some((request, Some(rx)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn a_path_round_trips_through_its_uri() {
        for path in [
            "/home/me/a movie.mp4",
            "/srv/video/50% off #1 + extras.mkv",
            "/tmp/naïve café.webm",
        ] {
            let uri = file_uri(Path::new(path));
            assert!(uri.starts_with("file:///"), "{uri}");
            assert!(!uri.contains(' '), "{uri}");
            assert_eq!(crate::dialog::path_of(&uri), Some(PathBuf::from(path)));
        }
    }

    #[test]
    fn a_relative_path_is_made_absolute_here() {
        let uri = file_uri(Path::new("clip.mp4"));
        let path = crate::dialog::path_of(&uri).unwrap();
        assert!(path.is_absolute());
        assert_eq!(path, std::env::current_dir().unwrap().join("clip.mp4"));
    }

    /// Another window waits behind the instance, and is what a launch finds
    /// once the instance has gone.
    #[tokio::test]
    async fn a_second_window_takes_over_when_the_first_closes() {
        let Some(bus) = crate::test_bus::private_bus_or_skip() else {
            return;
        };
        let within = std::time::Duration::from_secs(5);
        let film = |name: &str| vec![Location::File(PathBuf::from(name))];
        let first = bus.connect().await;
        let mut to_first = wait_in_line(&first).await.unwrap();
        let second = bus.connect().await;
        let mut to_second = wait_in_line(&second).await.unwrap();
        let launch = bus.connect().await;

        forward(&launch, &film("/tmp/one.mp4")).await.unwrap();
        let got = tokio::time::timeout(within, to_first.recv()).await.unwrap();
        assert_eq!(got, Some(Request::Open(film("/tmp/one.mp4"))));
        assert!(to_second.try_recv().is_err(), "the first is the instance");

        first.close().await.unwrap();
        // The bus hands the name over once it has seen the first one go; a
        // call in between finds nobody.
        tokio::time::timeout(within, async {
            while forward(&launch, &film("/tmp/two.mp4")).await.is_err() {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        let got = tokio::time::timeout(within, to_second.recv())
            .await
            .unwrap();
        assert_eq!(got, Some(Request::Open(film("/tmp/two.mp4"))));
    }

    #[test]
    fn another_window_is_this_program_as_a_player_of_its_own() {
        use clap::Parser;
        let command = window_command(Path::new("/opt/parallax-player"));
        assert_eq!(command.get_program(), "/opt/parallax-player");
        let args = crate::cli::Args::try_parse_from(
            std::iter::once(command.get_program()).chain(command.get_args()),
        )
        .unwrap();
        assert!(args.new_window);
        assert!(args.files.is_empty());
        for token in ["XDG_ACTIVATION_TOKEN", "DESKTOP_STARTUP_ID"] {
            assert!(
                command
                    .get_envs()
                    .any(|(name, value)| name == token && value.is_none()),
                "{token} was this window's"
            );
        }
    }

    /// Two "launches" on one private bus: the first claims the name, the
    /// second hands its files over and is told it is done, and the first
    /// receives them as an `Open`. Skips without a session bus.
    #[test]
    fn a_second_launch_hands_its_files_to_the_first() {
        if std::env::var_os("DBUS_SESSION_BUS_ADDRESS").is_none() {
            eprintln!("skipping: no session bus");
            return;
        }
        if std::env::var_os("PARALLAX_PLAYER_INSTANCE_TEST").is_none() {
            // Claiming the real application id on the user's own bus would
            // hand a running player these files. Opt in, on a private bus.
            eprintln!("skipping: set PARALLAX_PLAYER_INSTANCE_TEST on a private bus");
            return;
        }
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let Claim::Primary(_held) = claim(&runtime, &[]) else {
            panic!("the first launch must own the name");
        };
        let mut incoming = Box::pin(requests());
        let files = vec![
            Location::File(PathBuf::from("/tmp/one.mp4")),
            Location::File(PathBuf::from("/tmp/two words.mkv")),
            Location::Url("https://twitch.tv/somebody".into()),
        ];
        assert!(matches!(claim(&runtime, &files), Claim::Forwarded));
        let got = runtime.block_on(async {
            use iced::futures::StreamExt;
            tokio::time::timeout(std::time::Duration::from_secs(5), incoming.next()).await
        });
        assert_eq!(got.ok().flatten(), Some(Request::Open(files)));
        assert!(matches!(claim(&runtime, &[]), Claim::Forwarded));
        let got = runtime.block_on(async {
            use iced::futures::StreamExt;
            tokio::time::timeout(std::time::Duration::from_secs(5), incoming.next()).await
        });
        assert_eq!(got.ok().flatten(), Some(Request::Activate));
    }
}
