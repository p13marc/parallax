//! A sync network source with no traffic can be stopped (#572).
//!
//! Each source used to wait in a socket call with no timeout: `recv_from`,
//! `read` or `accept`. The source task checks `stop()` only between `produce`
//! calls, and `abort()` cannot cancel a task inside a syscall, so with nobody
//! sending, `stop()` never took effect. Each test stops an idle source and
//! waits for the run to end. If it does not end, the test first sends what
//! the source is waiting for, so the stuck worker is freed and the runtime
//! can shut down, and then fails.
//!
//! Three waits stayed long after that: a client-mode `TcpSrc`'s connect, which
//! waited out the kernel's SYN retries against a host that does not answer
//! (#639), any wait of a source whose caller set a long read timeout, which
//! was that long (#640), and a client-mode `UnixSrc`'s connect to a listener
//! whose accept queue is full, which waited for the server to accept (#763).

use parallax::element::Source;
use parallax::elements::{NullSink, TcpSrc, UdpSrc, UnixSrc};
use parallax::pipeline::{Executor, Pipeline};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::time::Duration;

/// Run `source` into a `NullSink`, stop it after it has been idle for a
/// while, and report whether the run ended within two seconds. `unstick`
/// gives the source what it is waiting for if it did not.
async fn stops_while_idle(source: impl Source + 'static, unstick: impl FnOnce()) -> bool {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", source);
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, sink).unwrap();
    pipeline_stops_while_idle(pipeline, unstick).await
}

/// The same for a pipeline already built.
async fn pipeline_stops_while_idle(mut pipeline: Pipeline, unstick: impl FnOnce()) -> bool {
    let handle = Executor::new().start(&mut pipeline).unwrap();
    let stopper = handle.stopper();
    tokio::time::sleep(Duration::from_millis(300)).await;
    stopper.stop();

    let wait = tokio::spawn(handle.wait());
    let ended = tokio::time::timeout(Duration::from_secs(2), async {
        // Poll rather than await the join handle, so the timeout can win.
        while !wait.is_finished() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .is_ok();
    if !ended {
        unstick();
    }
    let _ = tokio::time::timeout(Duration::from_secs(5), wait).await;
    ended
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_idle_udpsrc_stops() {
    let src = UdpSrc::bind("127.0.0.1:0").unwrap();
    let addr = src.local_addr().unwrap();
    let ended = stops_while_idle(src, move || {
        let socket = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        socket.send_to(b"wake", addr).unwrap();
    })
    .await;
    assert!(ended, "stop() did not reach a udpsrc with no traffic");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_tcpsrc_nobody_connects_to_stops() {
    // Listening on a port of its own, which it says.
    let src = TcpSrc::listen("127.0.0.1:0").unwrap();
    let port = src.local_addr().expect("listening").port();
    let ended = stops_while_idle(src, move || {
        let _ = std::net::TcpStream::connect(("127.0.0.1", port));
    })
    .await;
    assert!(
        ended,
        "stop() did not reach a tcpsrc waiting for a connection"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_connected_tcpsrc_with_no_data_stops() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let src = TcpSrc::connect(addr).unwrap();
    let peer = std::thread::spawn(move || listener.accept().unwrap().0);
    let ended = stops_while_idle(src, || {}).await;
    // Closing the peer ends a read that is still waiting.
    drop(peer.join().unwrap());
    assert!(ended, "stop() did not reach a tcpsrc with no data");
}

/// The `tcpsrc` of a pipeline string (#830). It was built from `AsyncTcpSrc`,
/// whose read awaits for as long as the peer is silent.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_parsed_tcpsrc_with_no_data_stops() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let pipeline = Pipeline::parse(&format!("tcpsrc address={addr} ! nullsink")).unwrap();
    let peer = std::thread::spawn(move || listener.accept().unwrap().0);
    // Closing the peer ends a read that is still waiting.
    let ended = pipeline_stops_while_idle(pipeline, move || drop(peer.join().unwrap())).await;
    assert!(ended, "stop() did not reach a parsed tcpsrc with no data");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_unixsrc_nobody_connects_to_stops() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("idle.sock");
    let src = UnixSrc::listen(&path).unwrap();
    let ended = stops_while_idle(src, || {
        let _ = std::os::unix::net::UnixStream::connect(&path);
    })
    .await;
    assert!(
        ended,
        "stop() did not reach a unixsrc waiting for a connection"
    );
}

/// A loopback listener that answers no new connection, and the connections
/// that make it so. A backlog of zero holds one connection; with that one
/// never accepted, Linux drops every further SYN, and a client's connect
/// waits out the kernel's SYN retries (about two minutes).
/// That is Linux's behaviour, not a promise: a kernel that queues more, or
/// answers otherwise, leaves the queue unfilled, and the test that asked is
/// skipped with a note rather than failed (review 1110).
fn a_listener_that_answers_no_one() -> Option<(TcpListener, Vec<TcpStream>)> {
    use rustix::net::{AddressFamily, SocketFlags, SocketType, bind, listen, socket_with};
    let fd = socket_with(
        AddressFamily::INET,
        SocketType::STREAM,
        SocketFlags::CLOEXEC,
        None,
    )
    .unwrap();
    bind(&fd, &SocketAddr::from(([127, 0, 0, 1], 0))).unwrap();
    listen(&fd, 0).unwrap();
    let listener = TcpListener::from(fd);
    let addr = listener.local_addr().unwrap();
    let mut queued = Vec::new();
    for _ in 0..8 {
        match TcpStream::connect_timeout(&addr, Duration::from_millis(200)) {
            Ok(stream) => queued.push(stream),
            // The first timing out says only that the machine is slow.
            Err(_) if !queued.is_empty() => return Some((listener, queued)),
            Err(_) => {}
        }
    }
    eprintln!("skipping: the listener's accept queue never filled on this kernel");
    None
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_tcpsrc_whose_connect_gets_no_answer_stops() {
    let Some((listener, queued)) = a_listener_that_answers_no_one() else {
        return;
    };
    let src = TcpSrc::connect(listener.local_addr().unwrap()).unwrap();
    let ended = stops_while_idle(src, move || {
        // The next SYN retry is refused, which ends a blocked connect.
        drop(queued);
        drop(listener);
    })
    .await;
    assert!(
        ended,
        "stop() did not reach a tcpsrc whose connect gets no answer"
    );
}

/// A Unix listener whose accept queue is full, and the connections that fill
/// it. A backlog of zero holds one connection; with that one never accepted,
/// a blocking connect waits for room for as long as nobody accepts, and a
/// non-blocking one answers `EAGAIN`. That is Linux's behaviour, not a
/// promise: a kernel that queues more leaves the queue unfilled, and the test
/// that asked is skipped with a note rather than failed.
fn a_unix_listener_with_a_full_backlog(path: &Path) -> Option<(UnixListener, Vec<OwnedFd>)> {
    use rustix::io::Errno;
    use rustix::net::{
        AddressFamily, SocketAddrUnix, SocketFlags, SocketType, bind, connect, listen, socket_with,
    };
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_unixsrc_whose_listener_has_a_full_backlog_stops() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("full.sock");
    let Some((listener, queued)) = a_unix_listener_with_a_full_backlog(&path) else {
        return;
    };
    let src = UnixSrc::connect(&path).unwrap();
    let ended = stops_while_idle(src, move || {
        // A closed listener refuses the blocked connect, which ends it.
        drop(queued);
        drop(listener);
    })
    .await;
    assert!(
        ended,
        "stop() did not reach a unixsrc whose listener has a full accept queue"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_unixsrc_with_a_long_heartbeat_stops() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("heartbeat.sock");
    let src = UnixSrc::listen(&path)
        .unwrap()
        .with_read_timeout(Duration::from_secs(30));
    let client = std::os::unix::net::UnixStream::connect(&path).unwrap();
    // Closing the client ends a read that is still waiting.
    let ended = stops_while_idle(src, move || drop(client)).await;
    assert!(ended, "stop() waited for a unixsrc's 30 s heartbeat");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_tcpsrc_with_a_long_read_timeout_stops() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let src = TcpSrc::connect(addr)
        .unwrap()
        .with_read_timeout(Duration::from_secs(30));
    let peer = std::thread::spawn(move || listener.accept().unwrap().0);
    // Closing the peer ends a read that is still waiting.
    let ended = stops_while_idle(src, move || drop(peer.join().unwrap())).await;
    assert!(ended, "stop() waited for a tcpsrc's 30 s read timeout");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_listening_tcpsrc_with_a_long_read_timeout_stops() {
    let src = TcpSrc::listen("127.0.0.1:0")
        .unwrap()
        .with_read_timeout(Duration::from_secs(30));
    let port = src.local_addr().expect("listening").port();
    let ended = stops_while_idle(src, move || {
        // Connected and closed at once: the accept, then the read, return.
        let _ = TcpStream::connect(("127.0.0.1", port));
    })
    .await;
    assert!(
        ended,
        "stop() waited for a connection to a tcpsrc with a 30 s read timeout"
    );
}
