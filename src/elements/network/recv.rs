//! How long a sync network source waits: never more than [`RECV_POLL`] in
//! one `produce`.
//!
//! A sync source's `produce` runs on a tokio worker, and the source task
//! checks `stop()` and its seek inbox only between calls. `abort()` cannot
//! cancel a task inside a blocking syscall. A socket read with no timeout
//! therefore made a source with no traffic impossible to stop: `stop()`
//! waited for the next datagram, and so did `abort_and_wait()` (#572). Each
//! wait is bounded now: for data, for a connection to accept, for a
//! `TcpSrc`'s connect to complete (#639, which [`start_connect`] and
//! [`connected_within`] answer), and for room in the accept queue a
//! `UnixSrc` connects to (#763, [`connect_unix_within`]). A source that
//! heard nothing in it answers `ProduceResult::WouldBlock` (as
//! `HttpStream::read` does after its `POLL_SLICE`), and so does the call that
//! makes the connection: it has had its wait, and a read would be a second
//! one (#869).
//!
//! `IpcSink` and `IpcSrc` make their connect here too, with a wait of 1 ms:
//! they are async elements, which must not hold a tokio worker (#825).
//!
//! A caller's read timeout does not lengthen the wait (#640): it used to be
//! the wait, and so also how long `stop()` could take. Where a source has
//! one — `UnixSrc`'s heartbeat, `TcpSrc`'s end of the run — it is a
//! [`Silence`], measured across calls. `UdpSrc`, `UdpMulticastSrc` and
//! `RtpSrc` have none (#762): there it could only have shortened the poll.

use std::io;
use std::net::SocketAddr;
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::{Duration, Instant};

/// The longest one `produce` call of a sync network source waits: for data,
/// for a connection to accept, for a TCP connect to complete, or for room
/// in the accept queue of a Unix listener. `stop()` and `abort()` take
/// effect within it, whatever read timeout the caller set.
pub(crate) const RECV_POLL: Duration = Duration::from_millis(100);

/// Whether a receive error is the wait running out (or a signal), not a
/// failure. A socket receive timeout is `EAGAIN` on Linux.
pub(crate) fn nothing_yet(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted
    )
}

/// How long a peer has been silent, against the timeout its caller set:
/// a read timeout measured across `produce` calls, each of which waits at
/// most one [`slice`](Self::slice).
pub(crate) struct Silence {
    timeout: Duration,
    since: Instant,
}

impl Silence {
    /// A clock for `timeout`, running from now. A zero timeout is 1 ms.
    pub(crate) fn new(timeout: Duration) -> Self {
        Self {
            timeout: timeout.max(Duration::from_millis(1)),
            since: Instant::now(),
        }
    }

    /// The timeout the caller set.
    pub(crate) fn timeout(&self) -> Duration {
        self.timeout
    }

    /// How long the next wait may be: what is left of the timeout, at most
    /// [`RECV_POLL`] and at least 1 ms.
    pub(crate) fn slice(&self) -> Duration {
        self.timeout
            .saturating_sub(self.since.elapsed())
            .clamp(Duration::from_millis(1), RECV_POLL)
    }

    /// Whether the peer has been silent for the whole timeout.
    pub(crate) fn expired(&self) -> bool {
        self.since.elapsed() >= self.timeout
    }

    /// Start the clock again: the peer was heard, or the silence was acted on.
    pub(crate) fn restart(&mut self) {
        self.since = Instant::now();
    }
}

/// Wait up to `within` for `fd` to become readable. For a listener, that is
/// a connection waiting to be accepted: `accept()` on its own blocks for as
/// long as nobody connects.
pub(crate) fn readable_within(fd: impl AsFd, within: Duration) -> io::Result<bool> {
    ready_within(fd, rustix::event::PollFlags::IN, within)
}

/// Wait up to `within` for `fd` to be ready for `events` (or in error).
fn ready_within(
    fd: impl AsFd,
    events: rustix::event::PollFlags,
    within: Duration,
) -> io::Result<bool> {
    use rustix::event::{PollFd, Timespec};
    // A wait past what a `timespec` holds is the longest it holds, as std
    // does for `set_read_timeout`: the seconds used to wrap to a negative
    // count, which `poll` refuses with `EINVAL` (#640).
    let ts = Timespec {
        tv_sec: i64::try_from(within.as_secs()).unwrap_or(i64::MAX),
        tv_nsec: within.subsec_nanos() as _,
    };
    let mut fds = [PollFd::new(&fd, events)];
    match rustix::event::poll(&mut fds, Some(&ts)) {
        Ok(n) => Ok(n > 0),
        Err(rustix::io::Errno::INTR) => Ok(false),
        Err(e) => Err(e.into()),
    }
}

/// Start a TCP connect to `addr` without waiting for the handshake: a
/// non-blocking socket whose connect is under way, for [`connected_within`]
/// to follow. A blocking `connect()` waited out the kernel's SYN retries
/// (about two minutes) against a host that does not answer (#639).
pub(crate) fn start_connect(addr: &SocketAddr) -> io::Result<OwnedFd> {
    use rustix::io::Errno;
    use rustix::net::{AddressFamily, SocketFlags, SocketType, ipproto};
    let family = if addr.is_ipv4() {
        AddressFamily::INET
    } else {
        AddressFamily::INET6
    };
    let fd = rustix::net::socket_with(
        family,
        SocketType::STREAM,
        SocketFlags::NONBLOCK | SocketFlags::CLOEXEC,
        Some(ipproto::TCP),
    )?;
    match rustix::net::connect(&fd, addr) {
        // An interrupted connect carries on by itself, as one in progress.
        Ok(()) | Err(Errno::INPROGRESS) | Err(Errno::INTR) => Ok(fd),
        Err(e) => Err(e.into()),
    }
}

/// Wait up to `within` for a connect begun by [`start_connect`] to finish.
/// `Ok(false)`: still under way, so the same handshake goes on and a slow
/// one is not failed early. An `Err` is the connect's own failure: refused,
/// unreachable, or timed out by the kernel.
pub(crate) fn connected_within(fd: &OwnedFd, within: Duration) -> io::Result<bool> {
    if !ready_within(fd, rustix::event::PollFlags::OUT, within)? {
        return Ok(false);
    }
    match rustix::net::sockopt::socket_error(fd)? {
        Ok(()) => Ok(true),
        Err(e) => Err(e.into()),
    }
}

/// Connect to the Unix socket at `path`, waiting up to `within` for room in
/// its listener's accept queue. `Ok(None)`: the queue stayed full (or a
/// signal came), and the socket is closed; the next call tries a new one.
/// An `Err` is the connect's own failure: nothing at `path`, or nobody
/// listening there.
///
/// A blocking `connect()` to a listener whose queue is full waits for room
/// for as long as the socket's send timeout allows, which by default is
/// forever (#763). A non-blocking one answers `EAGAIN` at once and leaves no
/// connect under way, so the TCP scheme ([`start_connect`],
/// [`connected_within`]) has nothing to follow. The connect blocks, then,
/// under a send timeout of `within`, after which the kernel answers
/// `EAGAIN`; a listener that accepts wakes it at once.
pub(crate) fn connect_unix_within(path: &Path, within: Duration) -> io::Result<Option<UnixStream>> {
    use rustix::io::Errno;
    use rustix::net::sockopt::{Timeout, set_socket_timeout};
    use rustix::net::{AddressFamily, SocketAddrUnix, SocketFlags, SocketType};
    let addr = SocketAddrUnix::new(path)?;
    let fd = rustix::net::socket_with(
        AddressFamily::UNIX,
        SocketType::STREAM,
        SocketFlags::CLOEXEC,
        None,
    )?;
    // rustix refuses a send timeout of zero with EINVAL (the kernel would
    // read it as no timeout, a wait forever), so the shortest is 1 ms.
    set_socket_timeout(
        &fd,
        Timeout::Send,
        Some(within.max(Duration::from_millis(1))),
    )?;
    match rustix::net::connect(&fd, &addr) {
        Ok(()) => {
            // Connected: what is left is a plain stream.
            set_socket_timeout(&fd, Timeout::Send, None)?;
            Ok(Some(UnixStream::from(fd)))
        }
        Err(Errno::AGAIN) | Err(Errno::INTR) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_silence_waits_in_slices_of_the_poll() {
        let silence = Silence::new(Duration::from_secs(30));
        assert_eq!(silence.slice(), RECV_POLL);
        assert!(!silence.expired());

        // The last slice is what is left of the timeout.
        let silence = Silence::new(Duration::from_millis(50));
        assert!(silence.slice() <= Duration::from_millis(50));
        std::thread::sleep(Duration::from_millis(60));
        assert!(silence.expired());
        assert_eq!(silence.slice(), Duration::from_millis(1));

        let mut silence = Silence::new(Duration::from_millis(50));
        std::thread::sleep(Duration::from_millis(60));
        silence.restart();
        assert!(!silence.expired());

        // Neither the longest timeout nor none at all breaks the arithmetic.
        let silence = Silence::new(Duration::MAX);
        assert_eq!(silence.slice(), RECV_POLL);
        assert!(!silence.expired());
        assert_eq!(
            Silence::new(Duration::ZERO).timeout(),
            Duration::from_millis(1)
        );
    }

    #[test]
    fn a_listener_nobody_connects_to_is_not_readable() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let started = std::time::Instant::now();
        assert!(!readable_within(&listener, Duration::from_millis(30)).unwrap());
        assert!(started.elapsed() >= Duration::from_millis(25));

        let _client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        assert!(readable_within(&listener, Duration::from_secs(2)).unwrap());
    }

    /// A wait longer than a `timespec` holds is the longest one, not an
    /// error: its seconds used to wrap to a negative count, which `poll`
    /// refuses with `EINVAL` (#640).
    #[test]
    fn a_wait_past_what_a_timespec_holds_still_waits() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let _client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        assert!(readable_within(&listener, Duration::MAX).unwrap());
    }

    /// A connect to a listener completes; one to a port nobody listens on
    /// fails with the refusal, not with a wait.
    #[test]
    fn a_connect_finishes_or_fails() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let fd = start_connect(&listener.local_addr().unwrap()).unwrap();
        assert!(connected_within(&fd, Duration::from_secs(2)).unwrap());

        let addr = listener.local_addr().unwrap();
        drop(listener);
        // Refused by `connect()` itself, or by the handshake it started.
        let refused = match start_connect(&addr) {
            Ok(fd) => connected_within(&fd, Duration::from_secs(2)).unwrap_err(),
            Err(e) => e,
        };
        assert_eq!(refused.kind(), io::ErrorKind::ConnectionRefused);
    }
}
