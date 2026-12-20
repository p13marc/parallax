//! A TCP sink waiting for its peer can be aborted (#764).
//!
//! The sync `TcpSink` waited for its peer inside `consume`, on a tokio
//! worker: in `accept()` until somebody connected, and in `connect()` until
//! the kernel gave up on its SYN retries (about two minutes) against a host
//! that does not answer. `abort()` cannot cancel a task inside a synchronous
//! call, so the run could not be cut and the worker stayed parked.
//! `AsyncTcpSink`, the one TCP sink now, awaits both, and `abort()` cancels
//! it at the await.
//!
//! Each test aborts a sink that is waiting for its peer and checks that
//! `abort_and_wait` returns. If it does not, the test first gives the sink
//! what it is waiting for, so the stuck worker is freed and the runtime can
//! shut down, and then fails.

use parallax::elements::{AsyncTcpSink, TestSrc};
use parallax::memory::SharedArena;
use parallax::pipeline::{Executor, Pipeline};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::Duration;

/// Run a test source into `sink`, abort the run once the sink has waited for
/// its peer a while, and report whether `abort_and_wait` returned within two
/// seconds. `unstick` gives the sink what it is waiting for if it did not.
async fn aborts_while_waiting(sink: AsyncTcpSink, unstick: impl FnOnce()) -> bool {
    let mut pipeline = Pipeline::new();
    // A few buffers, fewer than the arena's slots: `TestSrc` writes into a
    // slot it is given and panics with none, so the source must not run the
    // arena dry while the sink waits. Its end of stream queues behind them.
    let arena = SharedArena::new(1024, 8).unwrap();
    let source = TestSrc::new().with_buffer_size(1024).with_num_buffers(4);
    let src = pipeline.add_source_with_arena("src", source, arena);
    let sink = pipeline.add_async_sink("sink", sink);
    pipeline.link(src, sink).unwrap();

    let handle = Executor::new().start(&mut pipeline).unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    // Still running: the sink is waiting for its peer, not failed.
    assert_eq!(handle.end_reason(), None, "the run ended before the abort");

    let aborted = tokio::spawn(handle.abort_and_wait());
    let ended = tokio::time::timeout(Duration::from_secs(2), async {
        // Poll rather than await the join handle, so the timeout can win.
        while !aborted.is_finished() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .is_ok();
    if !ended {
        unstick();
    }
    let _ = tokio::time::timeout(Duration::from_secs(5), aborted).await;
    ended
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_listening_tcp_sink_nobody_connects_to_aborts() {
    // Listening on a port of its own, which it says before the run.
    let sink = AsyncTcpSink::listen("127.0.0.1:0").unwrap();
    let port = sink.local_addr().expect("listening").port();
    let ended = aborts_while_waiting(sink, move || {
        let _ = TcpStream::connect(("127.0.0.1", port));
    })
    .await;
    assert!(
        ended,
        "abort() did not reach a tcp sink waiting for a connection"
    );
    // `abort_and_wait` returned, so the sink has been dropped, and with it
    // the listener: nothing answers on its port any more.
    let refused = TcpStream::connect(("127.0.0.1", port)).unwrap_err();
    assert_eq!(refused.kind(), std::io::ErrorKind::ConnectionRefused);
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
async fn a_tcp_sink_whose_connect_gets_no_answer_aborts() {
    let Some((listener, queued)) = a_listener_that_answers_no_one() else {
        return;
    };
    let sink = AsyncTcpSink::connect(listener.local_addr().unwrap()).unwrap();
    let ended = aborts_while_waiting(sink, move || {
        // The next SYN retry is refused, which ends a blocked connect.
        drop(queued);
        drop(listener);
    })
    .await;
    assert!(
        ended,
        "abort() did not reach a tcp sink whose connect gets no answer"
    );
}
