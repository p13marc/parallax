//! The HTTP server service, driven over real sockets with requests written
//! by hand — what a browser sends, and what something that is not a browser
//! sends.

#![cfg(feature = "http-server")]

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use parallax::server::{
    Cors, HttpServer, HttpServerHandle, Method, Request, Response, StaticBytes,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// A response as it came off the wire.
#[derive(Debug)]
struct Answer {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Answer {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn text(&self) -> &str {
        std::str::from_utf8(&self.body).unwrap()
    }
}

/// Read one response: the head, then as many body bytes as it declares —
/// none for the answer to a `HEAD`, which declares a length it does not send.
async fn read_answer(stream: &mut TcpStream, head_only: bool) -> Answer {
    let mut raw = Vec::new();
    let head_end = loop {
        if let Some(at) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break at + 4;
        }
        let mut chunk = [0u8; 4096];
        let n = stream.read(&mut chunk).await.expect("read");
        assert!(
            n > 0,
            "closed inside a head: {:?}",
            String::from_utf8_lossy(&raw)
        );
        raw.extend_from_slice(&chunk[..n]);
    };
    let head = std::str::from_utf8(&raw[..head_end]).unwrap();
    let mut lines = head.split("\r\n");
    let status = lines
        .next()
        .and_then(|line| line.split(' ').nth(1))
        .and_then(|code| code.parse().ok())
        .expect("a status line");
    let headers: Vec<(String, String)> = lines
        .filter_map(|line| line.split_once(": "))
        .map(|(n, v)| (n.to_string(), v.to_string()))
        .collect();
    let length: usize = headers
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case("content-length"))
        .map(|(_, v)| v.parse().unwrap())
        .unwrap_or(0);
    let mut body = raw[head_end..].to_vec();
    if head_only {
        assert!(body.is_empty(), "a HEAD was answered with a body");
    } else {
        while body.len() < length {
            let mut chunk = [0u8; 4096];
            let n = stream.read(&mut chunk).await.expect("read");
            assert!(n > 0, "closed inside a body");
            body.extend_from_slice(&chunk[..n]);
        }
        assert_eq!(body.len(), length, "more than the declared body");
    }
    Answer {
        status,
        headers,
        body,
    }
}

/// One request on a connection of its own.
async fn ask(addr: SocketAddr, request: &str) -> Answer {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    read_answer(&mut stream, request.starts_with("HEAD ")).await
}

/// A server with the routes these tests ask for.
async fn serve(configure: impl FnOnce(HttpServer) -> HttpServer) -> HttpServerHandle {
    let server = HttpServer::bind("127.0.0.1:0".parse().unwrap())
        .await
        .unwrap();
    let mut server = configure(server);
    server
        .route(
            Method::Get,
            "/",
            StaticBytes::new("text/html", "<p>page</p>"),
        )
        .route(
            Method::Get,
            "/hello/{name}",
            |request: Request| async move {
                Response::text(200, format!("hello, {}", request.param("name").unwrap()))
            },
        )
        .route(Method::Post, "/echo", |request: Request| async move {
            let kind = request
                .header("content-type")
                .unwrap_or("application/octet-stream")
                .to_string();
            let query = request.query().unwrap_or("").to_string();
            Response::bytes(&kind, request.into_body()).header("X-Query", query)
        })
        .route(Method::Delete, "/echo", |_: Request| async {
            Response::status(204)
        })
        // A handler that states a length of its own, and a wrong one.
        .route(Method::Get, "/length", |_: Request| async {
            Response::text(200, "five!").header("Content-Length", "500")
        })
        .route(Method::Get, "/panic", |_: Request| async {
            if true {
                panic!("a handler with a bug");
            }
            Response::status(200)
        })
        // One that panics before it has a future to return.
        .route(Method::Get, "/panic-early", |request: Request| {
            let name = request
                .param("nothing-by-this-name")
                .expect("a handler with a bug")
                .to_string();
            async move { Response::text(200, name) }
        });
    let handle = server.handle();
    server.spawn();
    handle
}

#[tokio::test]
async fn a_route_answers_and_a_parameter_is_read() {
    let server = serve(|s| s).await;
    let addr = server.local_addr();
    assert_ne!(addr.port(), 0, "port 0 is answered with the real one");

    let page = ask(addr, "GET / HTTP/1.1\r\nHost: x\r\n\r\n").await;
    assert_eq!(page.status, 200);
    assert_eq!(page.header("content-type"), Some("text/html"));
    assert_eq!(page.text(), "<p>page</p>");

    let hello = ask(addr, "GET /hello/world?x=1 HTTP/1.1\r\nHost: x\r\n\r\n").await;
    assert_eq!((hello.status, hello.text()), (200, "hello, world"));

    let echo = ask(
        addr,
        "POST /echo?a=b HTTP/1.1\r\nHost: x\r\nContent-Type: application/sdp\r\nContent-Length: 5\r\n\r\nv=0\r\n",
    )
    .await;
    assert_eq!(echo.status, 200);
    assert_eq!(echo.header("content-type"), Some("application/sdp"));
    assert_eq!(echo.header("x-query"), Some("a=b"));
    assert_eq!(echo.body, b"v=0\r\n");

    // A body sent in chunks is a body.
    let chunked = ask(
        addr,
        "POST /echo HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n",
    )
    .await;
    assert_eq!((chunked.status, chunked.text()), (200, "abcde"));
}

#[tokio::test]
async fn what_has_no_route_is_told_so() {
    let server = serve(|s| s).await;
    let addr = server.local_addr();

    let missing = ask(addr, "GET /nothing HTTP/1.1\r\nHost: x\r\n\r\n").await;
    assert_eq!(missing.status, 404);
    // A parameter is one segment, and not an empty one.
    for path in ["/hello/", "/hello/a/b", "/hello"] {
        let answer = ask(addr, &format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n")).await;
        assert_eq!(answer.status, 404, "{path}");
    }

    // The path exists, the method does not: which ones do is said.
    let wrong = ask(
        addr,
        "PUT /echo HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n",
    )
    .await;
    assert_eq!(wrong.status, 405);
    assert_eq!(wrong.header("allow"), Some("POST, DELETE, OPTIONS"));
    // A method this server has no name for is the same case.
    let odd = ask(addr, "PROPFIND /echo HTTP/1.1\r\nHost: x\r\n\r\n").await;
    assert_eq!(odd.status, 405);

    // OPTIONS on a path with routes and none for OPTIONS is answered.
    let options = ask(addr, "OPTIONS /hello/x HTTP/1.1\r\nHost: x\r\n\r\n").await;
    assert_eq!(options.status, 204);
    assert_eq!(options.header("allow"), Some("GET, HEAD, OPTIONS"));

    let stats = server.stats();
    assert_eq!(stats.not_found, 6, "{stats:?}");
    assert_eq!(stats.requests, 7, "{stats:?}");
}

#[tokio::test]
async fn head_is_get_without_the_body() {
    let server = serve(|s| s).await;
    let head = ask(server.local_addr(), "HEAD / HTTP/1.1\r\nHost: x\r\n\r\n").await;
    assert_eq!(head.status, 200);
    assert_eq!(head.header("content-type"), Some("text/html"));
    assert_eq!(head.header("content-length"), Some("11"));
    assert!(head.body.is_empty());
}

#[tokio::test]
async fn a_connection_carries_several_requests() {
    let server = serve(|s| s).await;
    let mut stream = TcpStream::connect(server.local_addr()).await.unwrap();
    for name in ["one", "two", "three"] {
        let request = format!("GET /hello/{name} HTTP/1.1\r\nHost: x\r\n\r\n");
        stream.write_all(request.as_bytes()).await.unwrap();
        let answer = read_answer(&mut stream, false).await;
        assert_eq!(answer.text(), format!("hello, {name}"));
    }
    // Two at once, answered in the order asked.
    stream
        .write_all(
            b"GET /hello/a HTTP/1.1\r\nHost: x\r\n\r\nGET /hello/b HTTP/1.1\r\nHost: x\r\n\r\n",
        )
        .await
        .unwrap();
    assert_eq!(read_answer(&mut stream, false).await.text(), "hello, a");
    assert_eq!(read_answer(&mut stream, false).await.text(), "hello, b");

    let stats = server.stats();
    assert_eq!((stats.connections, stats.requests), (1, 5));
}

#[tokio::test]
async fn a_body_over_the_limit_is_refused() {
    let server = serve(|s| s.with_max_body(16)).await;
    let addr = server.local_addr();

    // It says so up front: refused before a byte of it is read.
    let declared = ask(
        addr,
        "POST /echo HTTP/1.1\r\nHost: x\r\nContent-Length: 1000000\r\n\r\n",
    )
    .await;
    assert_eq!(declared.status, 413);
    assert_eq!(declared.header("connection"), Some("close"));

    // It does not say: refused where the limit is passed.
    let chunked = ask(
        addr,
        "POST /echo HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n14\r\n01234567890123456789\r\n0\r\n\r\n",
    )
    .await;
    assert_eq!(chunked.status, 413);

    // At the limit is not over it.
    let fits = ask(
        addr,
        "POST /echo HTTP/1.1\r\nHost: x\r\nContent-Length: 16\r\n\r\n0123456789abcdef",
    )
    .await;
    assert_eq!((fits.status, fits.text()), (200, "0123456789abcdef"));
    assert_eq!(server.stats().refused, 2);
}

#[tokio::test]
async fn a_peer_that_sends_nothing_is_not_waited_for() {
    let server = serve(|s| s.with_read_timeout(Duration::from_millis(200))).await;
    let addr = server.local_addr();

    // Half a head, then silence: the connection is closed.
    let mut silent = TcpStream::connect(addr).await.unwrap();
    silent.write_all(b"GET / HTTP/1.1\r\nHo").await.unwrap();
    let mut rest = Vec::new();
    tokio::time::timeout(Duration::from_secs(5), silent.read_to_end(&mut rest))
        .await
        .expect("the server gave up on it")
        .unwrap();

    // A head, a promised body, then silence: told so, and closed.
    let mut stalled = TcpStream::connect(addr).await.unwrap();
    stalled
        .write_all(b"POST /echo HTTP/1.1\r\nHost: x\r\nContent-Length: 10\r\n\r\nabc")
        .await
        .unwrap();
    let answer = tokio::time::timeout(Duration::from_secs(5), read_answer(&mut stalled, false))
        .await
        .expect("the server answered");
    assert_eq!(answer.status, 408);

    // And the server is as it was.
    let page = ask(addr, "GET / HTTP/1.1\r\nHost: x\r\n\r\n").await;
    assert_eq!(page.status, 200);
}

#[tokio::test]
async fn a_handler_that_panics_is_a_500_and_the_server_goes_on() {
    let server = serve(|s| s).await;
    let addr = server.local_addr();
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream
        .write_all(b"GET /panic HTTP/1.1\r\nHost: x\r\n\r\n")
        .await
        .unwrap();
    assert_eq!(read_answer(&mut stream, false).await.status, 500);
    // The same connection, even.
    stream
        .write_all(b"GET /hello/still HTTP/1.1\r\nHost: x\r\n\r\n")
        .await
        .unwrap();
    assert_eq!(read_answer(&mut stream, false).await.text(), "hello, still");
    assert_eq!(server.stats().handler_panics, 1);
    // A handler that panics before it returns its future is the same 500.
    stream
        .write_all(b"GET /panic-early HTTP/1.1\r\nHost: x\r\n\r\n")
        .await
        .unwrap();
    assert_eq!(read_answer(&mut stream, false).await.status, 500);
    assert_eq!(server.stats().handler_panics, 2);
}

/// The length written is the body's, whatever a handler says.
#[tokio::test]
async fn a_handlers_own_length_is_not_believed() {
    let server = serve(|s| s).await;
    let mut stream = TcpStream::connect(server.local_addr()).await.unwrap();
    stream
        .write_all(b"GET /length HTTP/1.1\r\nHost: x\r\n\r\n")
        .await
        .unwrap();
    let answer = read_answer(&mut stream, false).await;
    assert_eq!(answer.header("content-length"), Some("5"));
    assert_eq!(answer.text(), "five!");
}

/// A server whose task is aborted has stopped, and says so.
#[tokio::test]
async fn an_aborted_server_has_stopped() {
    let server = HttpServer::bind("127.0.0.1:0".parse().unwrap())
        .await
        .unwrap();
    let handle = server.handle();
    let task = server.spawn();
    task.abort();
    tokio::time::timeout(Duration::from_secs(5), handle.stopped())
        .await
        .expect("an aborted server is a stopped one");

    // And one that was never started.
    let server = HttpServer::bind("127.0.0.1:0".parse().unwrap())
        .await
        .unwrap();
    let handle = server.handle();
    drop(server);
    tokio::time::timeout(Duration::from_secs(5), handle.stopped())
        .await
        .expect("a dropped server is a stopped one");
}

#[tokio::test]
async fn a_page_on_another_origin_may_ask() {
    let cors = Cors::any_origin([Method::Post, Method::Delete])
        .allow_headers(["Content-Type"])
        .expose_headers(["Location"]);
    let mut server = HttpServer::bind("127.0.0.1:0".parse().unwrap())
        .await
        .unwrap();
    let preflight = cors.clone();
    server
        .route(Method::Options, "/whep", move |_: Request| {
            let answer = preflight.preflight();
            async move { answer }
        })
        .route(Method::Post, "/whep", move |_: Request| {
            let answer = cors.apply(Response::status(201).header("Location", "/whep/1"));
            async move { answer }
        });
    let addr = server.local_addr();
    server.spawn();

    let asked = ask(
        addr,
        "OPTIONS /whep HTTP/1.1\r\nHost: x\r\nOrigin: https://page.example\r\nAccess-Control-Request-Method: POST\r\n\r\n",
    )
    .await;
    assert_eq!(asked.status, 204);
    assert_eq!(asked.header("access-control-allow-origin"), Some("*"));
    assert_eq!(
        asked.header("access-control-allow-methods"),
        Some("POST, DELETE, OPTIONS")
    );
    assert_eq!(
        asked.header("access-control-allow-headers"),
        Some("Content-Type")
    );

    let made = ask(
        addr,
        "POST /whep HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n",
    )
    .await;
    assert_eq!(made.status, 201);
    assert_eq!(made.header("location"), Some("/whep/1"));
    assert_eq!(
        made.header("access-control-expose-headers"),
        Some("Location")
    );
}

#[tokio::test]
async fn shutdown_lets_a_request_finish_and_takes_no_more() {
    let mut server = HttpServer::bind("127.0.0.1:0".parse().unwrap())
        .await
        .unwrap();
    let entered = Arc::new(tokio::sync::Notify::new());
    let calls = Arc::new(AtomicU32::new(0));
    {
        let entered = Arc::clone(&entered);
        let calls = Arc::clone(&calls);
        server.route(Method::Get, "/slow", move |_: Request| {
            let entered = Arc::clone(&entered);
            let calls = Arc::clone(&calls);
            async move {
                calls.fetch_add(1, Ordering::SeqCst);
                entered.notify_one();
                tokio::time::sleep(Duration::from_millis(300)).await;
                Response::text(200, "done")
            }
        });
    }
    let handle = server.handle();
    let addr = server.local_addr();
    let task = server.spawn();

    // An idle connection, and one with a request in the handler.
    let mut idle = TcpStream::connect(addr).await.unwrap();
    let mut busy = TcpStream::connect(addr).await.unwrap();
    busy.write_all(b"GET /slow HTTP/1.1\r\nHost: x\r\n\r\n")
        .await
        .unwrap();
    entered.notified().await;

    handle.shutdown();
    // The request in hand is answered…
    let answer = read_answer(&mut busy, false).await;
    assert_eq!((answer.status, answer.text()), (200, "done"));
    // …the idle connection is closed without being asked anything…
    let mut rest = Vec::new();
    tokio::time::timeout(Duration::from_secs(2), idle.read_to_end(&mut rest))
        .await
        .expect("the idle connection was closed")
        .unwrap();
    assert!(rest.is_empty());
    // …and the server ends, well inside the grace period.
    tokio::time::timeout(Duration::from_secs(2), handle.stopped())
        .await
        .expect("stopped");
    tokio::time::timeout(Duration::from_secs(2), task)
        .await
        .expect("the task ended")
        .unwrap();
    assert!(TcpStream::connect(addr).await.is_err(), "nothing listens");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_route_that_is_not_a_path_is_an_error() {
    let mut server = HttpServer::bind("127.0.0.1:0".parse().unwrap())
        .await
        .unwrap();
    let page = || StaticBytes::new("text/plain", "x");
    assert!(server.try_route(Method::Get, "no-slash", page()).is_err());
    assert!(server.try_route(Method::Get, "/a/{}", page()).is_err());
    assert!(server.try_route(Method::Get, "/a/{id}", page()).is_ok());
}
