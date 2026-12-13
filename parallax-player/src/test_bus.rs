//! A D-Bus of a test's own (`mpris`, `secret`): a `dbus-daemon` on a socket
//! in a fresh directory, so nothing a test does can reach the user's session
//! bus — their real player, their real keyring.

/// A `dbus-daemon` of the test's own, on a socket in a fresh directory:
/// nothing here can reach the user's session bus, or a player on it.
pub(crate) struct PrivateBus {
    daemon: std::process::Child,
    address: String,
    _dir: tempfile::TempDir,
}

impl PrivateBus {
    pub(crate) fn start() -> Option<Self> {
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

    pub(crate) async fn connect(&self) -> zbus::Connection {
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

/// A private bus, or `None` where there is no `dbus-daemon` — which on CI
/// is a failure: its `iced` job installs one, and a skip there would be a
/// green test that exercised nothing.
pub(crate) fn private_bus_or_skip() -> Option<PrivateBus> {
    let bus = PrivateBus::start();
    if bus.is_none() {
        assert!(
            std::env::var_os("CI").is_none(),
            "dbus-daemon is missing on CI, and this test needs it"
        );
        eprintln!("skipping: no dbus-daemon");
    }
    bus
}
