//! A sync network source with no traffic can be stopped (#572).
//!
//! Each source used to wait in a socket call with no timeout: `recv_from`,
//! `read` or `accept`. The source task checks `stop()` only between `produce`
//! calls, and `abort()` cannot cancel a task inside a syscall, so with nobody
//! sending, `stop()` never took effect. Each test stops an idle source and
//! waits for the run to end. If it does not end, the test first sends what
//! the source is waiting for, so the stuck worker is freed and the runtime
//! can shut down, and then fails.

use parallax::element::Source;
use parallax::elements::{NullSink, TcpSrc, UdpSrc, UnixSrc};
use parallax::pipeline::{Executor, Pipeline};
use std::time::Duration;

/// Run `source` into a `NullSink`, stop it after it has been idle for a
/// while, and report whether the run ended within two seconds. `unstick`
/// gives the source what it is waiting for if it did not.
async fn stops_while_idle(source: impl Source + 'static, unstick: impl FnOnce()) -> bool {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", source);
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, sink).unwrap();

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
