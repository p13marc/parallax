//! Helpers the crate's unit tests share.

/// A wait that spins for a while, then yields the core.
///
/// When two threads that wait on each other with a bare spin share a core,
/// each handover waits for the spinner's timeslice to end: 20 000 rounds of
/// `busy_is_seen_with_its_event_counted` (`pipeline::flow`) took over three
/// minutes on one core (#634), and `a_full_ring_loses_nothing_while_it_drains`
/// (`memory::shared_refcount`) reported a jam at its 20 s deadline that was
/// not there (#734). With a core each, the handover comes within the spins
/// and the wait stays as tight as a bare spin.
pub(crate) struct Backoff {
    spins: u32,
}

impl Backoff {
    /// How many times [`snooze`](Self::snooze) spins before it yields.
    const SPINS: u32 = 1 << 10;

    pub(crate) fn new() -> Self {
        Self { spins: 0 }
    }

    /// Wait a little: a spin while the budget lasts, a yield after.
    pub(crate) fn snooze(&mut self) {
        if self.spins < Self::SPINS {
            self.spins += 1;
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }

    /// Start spinning again: the wait made progress.
    pub(crate) fn reset(&mut self) {
        self.spins = 0;
    }
}

/// Wait until `ready` holds, with a [`Backoff`] between the looks.
pub(crate) fn wait_until(ready: impl Fn() -> bool) {
    let mut backoff = Backoff::new();
    while !ready() {
        backoff.snooze();
    }
}

/// The CPU the calling thread is running on: one it is allowed on.
pub(crate) fn current_cpu() -> usize {
    // SAFETY: no arguments and no memory: it reads the calling thread's CPU.
    let cpu = unsafe { libc::sched_getcpu() };
    assert!(
        cpu >= 0,
        "sched_getcpu: {}",
        std::io::Error::last_os_error()
    );
    cpu as usize
}

/// Pin the calling thread to `cpu`. Threads pinned to the same CPU share
/// one core, however many the machine has: a test can see what a small or
/// loaded runner does to it.
pub(crate) fn pin_this_thread_to(cpu: usize) {
    // SAFETY: `cpu_set_t` is a plain bit array, valid all zeroes.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: both only write into `set`, which is ours, and `CPU_SET`
    // indexes its bits with a bounds check.
    unsafe {
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu, &mut set);
    }
    // SAFETY: pid 0 is the calling thread, and the size given is `set`'s.
    let rc = unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) };
    assert_eq!(
        rc,
        0,
        "sched_setaffinity to CPU {cpu}: {}",
        std::io::Error::last_os_error()
    );
}

/// A Unix listener whose accept queue is full, and the connections that
/// fill it. A backlog of zero holds one connection; with that one never
/// accepted, a blocking connect waits for room and a non-blocking one
/// answers `EAGAIN`. That is Linux's behaviour, not a promise: a kernel
/// that queues more leaves the queue unfilled, and the test that asked is
/// skipped with a note rather than failed.
pub(crate) fn a_listener_with_a_full_backlog(
    path: &std::path::Path,
) -> Option<(std::os::unix::net::UnixListener, Vec<std::os::fd::OwnedFd>)> {
    use rustix::io::Errno;
    use rustix::net::{
        AddressFamily, SocketAddrUnix, SocketFlags, SocketType, bind, connect, listen, socket_with,
    };
    use std::os::unix::net::UnixListener;
    let addr = SocketAddrUnix::new(path).unwrap();
    let fd = socket_with(
        AddressFamily::UNIX,
        SocketType::STREAM,
        SocketFlags::CLOEXEC,
        None,
    )
    .unwrap();
    bind(&fd, &addr).unwrap();
    listen(&fd, 0).unwrap();
    let mut queued = Vec::new();
    for _ in 0..8 {
        let client = socket_with(
            AddressFamily::UNIX,
            SocketType::STREAM,
            SocketFlags::NONBLOCK | SocketFlags::CLOEXEC,
            None,
        )
        .unwrap();
        match connect(&client, &addr) {
            Ok(()) => queued.push(client),
            Err(Errno::AGAIN) => return Some((UnixListener::from(fd), queued)),
            Err(e) => panic!("filling the accept queue: {e}"),
        }
    }
    eprintln!("skipping: the listener's accept queue never filled on this kernel");
    None
}
