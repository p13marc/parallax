//! How long a sync network source waits: [`RECV_POLL`] unless told otherwise.
//!
//! A sync source's `produce` runs on a tokio worker, and the source task
//! checks `stop()` and its seek inbox only between calls. `abort()` cannot
//! cancel a task inside a blocking syscall. A socket read with no timeout
//! therefore made a source with no traffic impossible to stop: `stop()`
//! waited for the next datagram, and so did `abort_and_wait()` (#572). Every
//! wait is bounded now, by the caller's read timeout or by [`RECV_POLL`], and
//! a source that heard nothing in it answers `ProduceResult::WouldBlock` (as
//! `HttpStream::read` does after its `POLL_SLICE`), unless the caller's
//! timeout means something else for that element.

use std::io;
use std::os::fd::AsFd;
use std::time::Duration;

/// How long one `produce` call of a sync network source waits for data, or
/// for a connection to accept, when its caller set no read timeout. `stop()`
/// and `abort()` take effect within it; with a read timeout set, within that.
pub(crate) const RECV_POLL: Duration = Duration::from_millis(100);

/// The wait for a source whose caller asked for `timeout`. A zero timeout
/// is refused by `set_read_timeout` (and is no poll), so it becomes 1 ms.
pub(crate) fn wait_for(timeout: Option<Duration>) -> Duration {
    timeout.unwrap_or(RECV_POLL).max(Duration::from_millis(1))
}

/// Whether a receive error is the wait running out (or a signal), not a
/// failure. A socket receive timeout is `EAGAIN` on Linux.
pub(crate) fn nothing_yet(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted
    )
}

/// Wait up to `within` for `fd` to become readable. For a listener, that is
/// a connection waiting to be accepted: `accept()` on its own blocks for as
/// long as nobody connects.
pub(crate) fn readable_within(fd: impl AsFd, within: Duration) -> io::Result<bool> {
    use rustix::event::{PollFd, PollFlags, Timespec};
    let ts = Timespec {
        tv_sec: within.as_secs() as _,
        tv_nsec: within.subsec_nanos() as _,
    };
    let mut fds = [PollFd::new(&fd, PollFlags::IN)];
    match rustix::event::poll(&mut fds, Some(&ts)) {
        Ok(n) => Ok(n > 0),
        Err(rustix::io::Errno::INTR) => Ok(false),
        Err(e) => Err(e.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_wait_is_the_poll() {
        assert_eq!(wait_for(None), RECV_POLL);
        assert_eq!(
            wait_for(Some(Duration::from_secs(5))),
            Duration::from_secs(5)
        );
        assert_eq!(wait_for(Some(Duration::ZERO)), Duration::from_millis(1));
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
}
