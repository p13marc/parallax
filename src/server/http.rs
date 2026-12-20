//! An HTTP/1.1 server: a listener, a table of routes, and handlers.
//!
//! ```rust,no_run
//! # async fn demo() -> parallax::error::Result<()> {
//! use parallax::server::{HttpServer, Method, Request, Response};
//!
//! let mut server = HttpServer::bind("127.0.0.1:8080".parse().unwrap()).await?;
//! server.route(Method::Get, "/hello/{name}", |request: Request| async move {
//!     Response::text(200, format!("hello, {}", request.param("name").unwrap_or("you")))
//! });
//! let handle = server.handle();
//! let task = server.spawn();
//! // … later
//! handle.shutdown();
//! let _ = task.await;
//! # Ok(()) }
//! ```
//!
//! HTTP itself — keep-alive, framing, `HEAD`, header parsing, timeouts on a
//! peer that sends nothing — is hyper's. No hyper type is public: the
//! request and the response a handler sees are parallax's, as the client
//! side's are, so the dependency stays one that can be swapped.
//!
//! What it does not do: TLS (put a proxy in front), HTTP/2, streamed bodies
//! in either direction. A request body is read whole, up to a limit; a
//! response body is bytes.

use std::collections::HashMap;
use std::convert::Infallible;
use std::future::Future;
use std::net::SocketAddr;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use bytes::Bytes;
use futures::FutureExt;
use futures::future::BoxFuture;
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio::task::{JoinHandle, JoinSet};

use crate::error::{Error, Result};

/// A request body larger than this is refused with `413`, by default.
///
/// An SDP offer is a few kilobytes; nothing this server is for sends more.
pub const DEFAULT_MAX_BODY: usize = 256 * 1024;

/// How long a peer may take to send its request, by default: the head, and
/// then the body.
pub const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(10);

/// How long open connections are given to finish after `shutdown()`.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(5);

/// The request methods routes are written for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Method {
    /// `GET`
    Get,
    /// `HEAD` — answered by the `GET` route when there is no route of its own.
    Head,
    /// `POST`
    Post,
    /// `PUT`
    Put,
    /// `PATCH`
    Patch,
    /// `DELETE`
    Delete,
    /// `OPTIONS` — answered with `Allow` when there is no route of its own.
    Options,
}

impl Method {
    /// The method as it is written in a request line.
    pub fn as_str(self) -> &'static str {
        match self {
            Method::Get => "GET",
            Method::Head => "HEAD",
            Method::Post => "POST",
            Method::Put => "PUT",
            Method::Patch => "PATCH",
            Method::Delete => "DELETE",
            Method::Options => "OPTIONS",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "GET" => Method::Get,
            "HEAD" => Method::Head,
            "POST" => Method::Post,
            "PUT" => Method::Put,
            "PATCH" => Method::Patch,
            "DELETE" => Method::Delete,
            "OPTIONS" => Method::Options,
            _ => return None,
        })
    }
}

/// A request, whole: a handler is called once its body has arrived.
#[derive(Debug, Clone)]
pub struct Request {
    method: Method,
    path: String,
    query: Option<String>,
    /// Names in lower case, in the order they arrived.
    headers: Vec<(String, String)>,
    body: Bytes,
    params: HashMap<String, String>,
    remote: SocketAddr,
}

impl Request {
    /// The method.
    pub fn method(&self) -> Method {
        self.method
    }

    /// The path, as sent: no query, not percent-decoded.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// What followed `?`, as sent.
    pub fn query(&self) -> Option<&str> {
        self.query.as_deref()
    }

    /// The first header of this name, whatever its case.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// Every header, names in lower case.
    pub fn headers(&self) -> &[(String, String)] {
        &self.headers
    }

    /// The body.
    pub fn body(&self) -> &Bytes {
        &self.body
    }

    /// The body, taken.
    pub fn into_body(self) -> Bytes {
        self.body
    }

    /// What a `{name}` segment of the route's path matched, as sent.
    pub fn param(&self, name: &str) -> Option<&str> {
        self.params.get(name).map(String::as_str)
    }

    /// Who sent it: the peer of the connection, which behind a proxy is
    /// the proxy.
    pub fn remote_addr(&self) -> SocketAddr {
        self.remote
    }
}

/// A response: a status, headers, and a body that is bytes.
///
/// `Content-Length` is written for you; a handler sets what describes the
/// body (`Content-Type`) and what the protocol it speaks asks for.
#[derive(Debug, Clone)]
pub struct Response {
    status: u16,
    headers: Vec<(String, String)>,
    body: Bytes,
}

impl Response {
    /// A response with this status, no headers and no body.
    pub fn status(status: u16) -> Self {
        Self {
            status,
            headers: Vec::new(),
            body: Bytes::new(),
        }
    }

    /// `text/plain`, with this status.
    pub fn text(status: u16, text: impl Into<String>) -> Self {
        Self::status(status)
            .header("Content-Type", "text/plain; charset=utf-8")
            .body(text.into())
    }

    /// `200` with a body of the given type.
    pub fn bytes(content_type: &str, body: impl Into<Bytes>) -> Self {
        Self::status(200)
            .header("Content-Type", content_type)
            .body(body)
    }

    /// Add a header. One of the same name already there stays: a response
    /// may carry several (`Link`, `Set-Cookie`).
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// Set the body.
    pub fn body(mut self, body: impl Into<Bytes>) -> Self {
        self.body = body.into();
        self
    }

    /// The status code.
    pub fn status_code(&self) -> u16 {
        self.status
    }

    /// The first header of this name, whatever its case.
    pub fn header_value(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// The body.
    pub fn body_bytes(&self) -> &Bytes {
        &self.body
    }

    /// As hyper sends it. A header a handler wrote that is not a header —
    /// a newline in a value — is a bug in the handler, answered `500`
    /// rather than put on the wire.
    fn into_hyper(self) -> hyper::Response<Full<Bytes>> {
        let mut builder = hyper::Response::builder().status(self.status);
        for (name, value) in &self.headers {
            // (So a route of its own for `HEAD` cannot state the length a
            // `GET` would have: leave `HEAD` to the `GET` route, which is
            // answered without its body and with its length.)
            // The length is the body's, and is written from it: a handler's
            // own figure, if it is not that, is a response cut short or one
            // that never ends.
            if name.eq_ignore_ascii_case("content-length") {
                continue;
            }
            builder = builder.header(name, value);
        }
        builder.body(Full::new(self.body)).unwrap_or_else(|e| {
            tracing::error!("a handler's response could not be sent: {e}");
            let mut failed = hyper::Response::new(Full::new(Bytes::new()));
            *failed.status_mut() = hyper::StatusCode::INTERNAL_SERVER_ERROR;
            failed
        })
    }
}

/// What answers a route.
///
/// Implemented for every `Fn(Request) -> impl Future<Output = Response>`,
/// so a closure is a handler; implement it by hand for a handler with a
/// name.
pub trait RouteHandler: Send + Sync {
    /// Answer `request`.
    fn call(&self, request: Request) -> BoxFuture<'static, Response>;
}

impl<F, Fut> RouteHandler for F
where
    F: Fn(Request) -> Fut + Send + Sync,
    Fut: Future<Output = Response> + Send + 'static,
{
    fn call(&self, request: Request) -> BoxFuture<'static, Response> {
        Box::pin(self(request))
    }
}

/// A handler that answers the same bytes every time: a page, a script.
#[derive(Debug, Clone)]
pub struct StaticBytes {
    content_type: String,
    body: Bytes,
}

impl StaticBytes {
    /// `body`, served as `content_type`.
    pub fn new(content_type: impl Into<String>, body: impl Into<Bytes>) -> Self {
        Self {
            content_type: content_type.into(),
            body: body.into(),
        }
    }
}

impl RouteHandler for StaticBytes {
    fn call(&self, _request: Request) -> BoxFuture<'static, Response> {
        let response = Response::bytes(&self.content_type, self.body.clone());
        Box::pin(async move { response })
    }
}

/// What a browser on another origin is allowed to do with a route.
///
/// A page served from one place that talks to a server at another is the
/// ordinary case for a media endpoint, and the browser enforces this from
/// the response's headers: [`preflight`](Self::preflight) answers its
/// `OPTIONS` question, [`apply`](Self::apply) marks the real response.
#[derive(Debug, Clone)]
pub struct Cors {
    allow_origin: String,
    allow_methods: Vec<Method>,
    allow_headers: Vec<String>,
    expose_headers: Vec<String>,
    max_age: Duration,
}

impl Cors {
    /// Any origin, the given methods (`OPTIONS` is implied).
    pub fn any_origin(methods: impl IntoIterator<Item = Method>) -> Self {
        Self {
            allow_origin: "*".into(),
            allow_methods: methods.into_iter().collect(),
            allow_headers: Vec::new(),
            expose_headers: Vec::new(),
            max_age: Duration::from_secs(600),
        }
    }

    /// One origin only (`https://example.org`).
    pub fn origin(mut self, origin: impl Into<String>) -> Self {
        self.allow_origin = origin.into();
        self
    }

    /// Request headers a page may send beyond the ones a browser always
    /// allows (`Content-Type` for anything but a form, `Authorization`).
    pub fn allow_headers<S: Into<String>>(mut self, headers: impl IntoIterator<Item = S>) -> Self {
        self.allow_headers = headers.into_iter().map(Into::into).collect();
        self
    }

    /// Response headers a page's script may read. Without this a script
    /// sees only a handful — and not `Location` or `ETag`.
    pub fn expose_headers<S: Into<String>>(mut self, headers: impl IntoIterator<Item = S>) -> Self {
        self.expose_headers = headers.into_iter().map(Into::into).collect();
        self
    }

    /// How long a browser may remember the preflight's answer.
    pub fn max_age(mut self, max_age: Duration) -> Self {
        self.max_age = max_age;
        self
    }

    /// The answer to a preflight `OPTIONS`: `204`, with what is allowed.
    pub fn preflight(&self) -> Response {
        let mut methods: Vec<&str> = self.allow_methods.iter().map(|m| m.as_str()).collect();
        if !methods.contains(&"OPTIONS") {
            methods.push("OPTIONS");
        }
        let mut response = Response::status(204)
            .header("Access-Control-Allow-Methods", methods.join(", "))
            .header("Access-Control-Max-Age", self.max_age.as_secs().to_string());
        if !self.allow_headers.is_empty() {
            response = response.header(
                "Access-Control-Allow-Headers",
                self.allow_headers.join(", "),
            );
        }
        self.apply(response)
    }

    /// Mark `response` as readable from the allowed origin.
    pub fn apply(&self, mut response: Response) -> Response {
        response = response.header("Access-Control-Allow-Origin", self.allow_origin.clone());
        if self.allow_origin != "*" {
            // The answer depends on who asked: a cache must not hand one
            // origin's answer to another.
            response = response.header("Vary", "Origin");
        }
        if !self.expose_headers.is_empty() {
            response = response.header(
                "Access-Control-Expose-Headers",
                self.expose_headers.join(", "),
            );
        }
        response
    }
}

/// Wait until `shutdown` says stop. The watch's guard ends here, not in the
/// caller's `select!`, where it would be held across the other arm's await.
async fn stop_asked(shutdown: &mut watch::Receiver<bool>) {
    // The sender is in `Shared`; it going away is a stop as well.
    let _ = shutdown.wait_for(|stop| *stop).await;
}

/// One segment of a route's path.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Segment {
    Literal(String),
    Param(String),
}

struct Route {
    method: Method,
    segments: Vec<Segment>,
    handler: Arc<dyn RouteHandler>,
}

impl Route {
    /// The `{name}` values if `path` is this route's.
    fn matches(&self, path: &[&str]) -> Option<HashMap<String, String>> {
        if path.len() != self.segments.len() {
            return None;
        }
        let mut params = HashMap::new();
        for (segment, part) in self.segments.iter().zip(path) {
            match segment {
                Segment::Literal(literal) if literal == part => {}
                Segment::Literal(_) => return None,
                // A parameter is a name for something: nothing is not one.
                Segment::Param(_) if part.is_empty() => return None,
                Segment::Param(name) => {
                    params.insert(name.clone(), (*part).to_string());
                }
            }
        }
        Some(params)
    }
}

/// `/a/b` as `["a", "b"]`; `/` as `[]`. A trailing slash is a segment of
/// its own (empty), so `/a/` is not `/a`.
fn split(path: &str) -> Vec<&str> {
    let path = path.strip_prefix('/').unwrap_or(path);
    if path.is_empty() {
        Vec::new()
    } else {
        path.split('/').collect()
    }
}

fn parse_pattern(pattern: &str) -> Result<Vec<Segment>> {
    if !pattern.starts_with('/') {
        return Err(Error::Config(format!(
            "a route's path starts with '/': {pattern:?}"
        )));
    }
    split(pattern)
        .into_iter()
        .map(
            |part| match part.strip_prefix('{').and_then(|p| p.strip_suffix('}')) {
                Some("") => Err(Error::Config(format!(
                    "a route parameter needs a name: {pattern:?}"
                ))),
                Some(name) => Ok(Segment::Param(name.to_string())),
                None if part.contains(['{', '}']) => Err(Error::Config(format!(
                    "a route parameter is a whole segment, {{name}}: {pattern:?}"
                ))),
                None => Ok(Segment::Literal(part.to_string())),
            },
        )
        .collect()
}

#[derive(Default)]
struct Counters {
    connections: AtomicU64,
    requests: AtomicU64,
    not_found: AtomicU64,
    refused: AtomicU64,
    handler_panics: AtomicU64,
}

/// What a server has seen, so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct HttpServerStats {
    /// Connections accepted.
    pub connections: u64,
    /// Requests whose head arrived.
    pub requests: u64,
    /// Requests for a path no route has, or with a method the path's
    /// routes do not take.
    pub not_found: u64,
    /// Requests refused before a handler saw them: a body over the limit,
    /// or one that did not arrive in time.
    pub refused: u64,
    /// Handlers that panicked; each was answered `500`.
    pub handler_panics: u64,
}

struct Shared {
    counters: Counters,
    local_addr: SocketAddr,
    shutdown: watch::Sender<bool>,
    /// Flips when the accept loop and every connection are done.
    stopped: watch::Sender<bool>,
}

/// A handle on a server: clone it before [`HttpServer::spawn`], which
/// takes the server.
#[derive(Clone)]
pub struct HttpServerHandle {
    shared: Arc<Shared>,
}

impl HttpServerHandle {
    /// The address the server listens on — with the port the system chose,
    /// when it was bound to port 0.
    pub fn local_addr(&self) -> SocketAddr {
        self.shared.local_addr
    }

    /// Stop accepting, and let requests in progress finish (for a few
    /// seconds; after that their connections are closed). Idle
    /// connections are closed at once.
    pub fn shutdown(&self) {
        self.shared.shutdown.send_replace(true);
    }

    /// Wait until the server has stopped: no listener, no connection.
    ///
    /// After [`shutdown`](Self::shutdown) that is exact — requests in
    /// progress have finished. A server whose task was aborted, or that was
    /// dropped, is reported stopped as its connections are being cut, which
    /// may be a moment before the last of them is gone.
    pub async fn stopped(&self) {
        let mut stopped = self.shared.stopped.subscribe();
        // The sender lives in `Shared`, which this handle holds.
        let _ = stopped.wait_for(|done| *done).await;
    }

    /// What it has seen.
    pub fn stats(&self) -> HttpServerStats {
        let c = &self.shared.counters;
        HttpServerStats {
            connections: c.connections.load(Ordering::Relaxed),
            requests: c.requests.load(Ordering::Relaxed),
            not_found: c.not_found.load(Ordering::Relaxed),
            refused: c.refused.load(Ordering::Relaxed),
            handler_panics: c.handler_panics.load(Ordering::Relaxed),
        }
    }
}

impl std::fmt::Debug for HttpServerHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpServerHandle")
            .field("local_addr", &self.shared.local_addr)
            .finish()
    }
}

/// An HTTP/1.1 server, bound and not yet serving.
///
/// Add routes, take a [`handle`](Self::handle), then [`spawn`](Self::spawn).
pub struct HttpServer {
    listener: TcpListener,
    routes: Vec<Route>,
    max_body: usize,
    read_timeout: Duration,
    shared: Arc<Shared>,
    /// Says "stopped" when the server is gone, however it went.
    stopped: Stopped,
}

/// Flips `stopped` when dropped. The server holds it, and so does the
/// future serving it — so a server that ran to its end, one whose task was
/// aborted (before it first ran, even), one whose runtime was dropped and
/// one that was never spawned at all are each a stopped server to a handle
/// waiting on [`HttpServerHandle::stopped`], which would otherwise wait on
/// something that is not there.
struct Stopped(Arc<Shared>);

impl Drop for Stopped {
    fn drop(&mut self) {
        self.0.stopped.send_replace(true);
    }
}

/// What every connection's task shares.
struct Serving {
    routes: Vec<Route>,
    max_body: usize,
    read_timeout: Duration,
    shared: Arc<Shared>,
}

impl HttpServer {
    /// Bind `addr`. Port 0 asks the system for a free one, which
    /// [`local_addr`](Self::local_addr) then names.
    pub async fn bind(addr: SocketAddr) -> Result<Self> {
        let listener = TcpListener::bind(addr).await?;
        let local_addr = listener.local_addr()?;
        let shared = Arc::new(Shared {
            counters: Counters::default(),
            local_addr,
            shutdown: watch::Sender::new(false),
            stopped: watch::Sender::new(false),
        });
        Ok(Self {
            listener,
            routes: Vec::new(),
            max_body: DEFAULT_MAX_BODY,
            read_timeout: DEFAULT_READ_TIMEOUT,
            stopped: Stopped(Arc::clone(&shared)),
            shared,
        })
    }

    /// Refuse a request body larger than this (`413`).
    ///
    /// A body whose declared length is over the limit is refused before any
    /// of it is read, and the connection is closed: a client still sending
    /// it may see a reset connection instead of the `413`.
    pub fn with_max_body(mut self, bytes: usize) -> Self {
        self.max_body = bytes;
        self
    }

    /// How long a peer may take over its request's head, and then over its
    /// body, before the connection is given up on.
    pub fn with_read_timeout(mut self, timeout: Duration) -> Self {
        self.read_timeout = timeout;
        self
    }

    /// Answer `method` on `path` with `handler`.
    ///
    /// A path is `/`-separated segments; a segment written `{name}`
    /// matches any one non-empty segment, which the handler reads with
    /// [`Request::param`]. The first route added that matches is the one
    /// that answers, so a literal path goes before the pattern it would
    /// also fit.
    ///
    /// # Panics
    ///
    /// On a path that is not one — no leading `/`, a `{` that is not a
    /// whole `{name}` segment. A route table is written once, in code;
    /// [`try_route`](Self::try_route) is for one that is not.
    pub fn route(
        &mut self,
        method: Method,
        path: &str,
        handler: impl RouteHandler + 'static,
    ) -> &mut Self {
        self.try_route(method, path, handler)
            .unwrap_or_else(|e| panic!("{e}"));
        self
    }

    /// [`route`](Self::route), for a path that came from configuration.
    pub fn try_route(
        &mut self,
        method: Method,
        path: &str,
        handler: impl RouteHandler + 'static,
    ) -> Result<()> {
        self.routes.push(Route {
            method,
            segments: parse_pattern(path)?,
            handler: Arc::new(handler),
        });
        Ok(())
    }

    /// The address it listens on.
    pub fn local_addr(&self) -> SocketAddr {
        self.shared.local_addr
    }

    /// A handle: the address, `shutdown()`, the counters.
    pub fn handle(&self) -> HttpServerHandle {
        HttpServerHandle {
            shared: Arc::clone(&self.shared),
        }
    }

    /// Start serving, on the runtime this is called from. The task ends
    /// after [`HttpServerHandle::shutdown`].
    pub fn spawn(self) -> JoinHandle<()> {
        tokio::spawn(self.serve())
    }

    async fn serve(self) {
        // Dropped last: after the connections have been waited for.
        let _stopped = self.stopped;
        let serving = Arc::new(Serving {
            routes: self.routes,
            max_body: self.max_body,
            read_timeout: self.read_timeout,
            shared: Arc::clone(&self.shared),
        });
        let mut shutdown = self.shared.shutdown.subscribe();
        let mut connections = JoinSet::new();

        loop {
            tokio::select! {
                _ = stop_asked(&mut shutdown) => break,
                // Finished connections are collected as they end, not kept
                // until the server stops.
                Some(_) = connections.join_next(), if !connections.is_empty() => {}
                accepted = self.listener.accept() => match accepted {
                    Ok((stream, remote)) => {
                        serving.shared.counters.connections.fetch_add(1, Ordering::Relaxed);
                        connections.spawn(connection(stream, remote, Arc::clone(&serving)));
                    }
                    Err(e) => {
                        // Out of descriptors, or a peer that left between
                        // the handshake and the accept: neither ends a
                        // server, and the first must not spin.
                        tracing::warn!("http server: accept failed: {e}");
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                },
            }
        }

        // No new connections from here on.
        drop(self.listener);
        let finished = async { while connections.join_next().await.is_some() {} };
        if tokio::time::timeout(SHUTDOWN_GRACE, finished)
            .await
            .is_err()
        {
            connections.shutdown().await;
        }
    }
}

impl std::fmt::Debug for HttpServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpServer")
            .field("local_addr", &self.shared.local_addr)
            .field("routes", &self.routes.len())
            .finish()
    }
}

/// One connection: requests answered in turn until either side is done.
async fn connection(stream: tokio::net::TcpStream, remote: SocketAddr, serving: Arc<Serving>) {
    let mut shutdown = serving.shared.shutdown.subscribe();
    let service = {
        let serving = Arc::clone(&serving);
        service_fn(move |request| {
            let serving = Arc::clone(&serving);
            async move { Ok::<_, Infallible>(answer(request, remote, &serving).await) }
        })
    };
    let conn = http1::Builder::new()
        .timer(TokioTimer::new())
        .header_read_timeout(serving.read_timeout)
        .serve_connection(TokioIo::new(stream), service);
    tokio::pin!(conn);

    tokio::select! {
        result = conn.as_mut() => {
            if let Err(e) = result {
                // A peer that hung up, sent something that is not HTTP, or
                // sent nothing in time: its business, not an error of ours.
                tracing::debug!("http server: connection from {remote} ended: {e}");
            }
        }
        _ = stop_asked(&mut shutdown) => {
            // Finish the request in hand, take no other.
            conn.as_mut().graceful_shutdown();
            let _ = conn.await;
        }
    }
}

/// One request: find its route, read its body, call the handler.
async fn answer(
    request: hyper::Request<Incoming>,
    remote: SocketAddr,
    serving: &Serving,
) -> hyper::Response<Full<Bytes>> {
    let counters = &serving.shared.counters;
    counters.requests.fetch_add(1, Ordering::Relaxed);

    let (head, body) = request.into_parts();
    let path = head.uri.path().to_string();
    let parts = split(&path);
    let method = Method::from_name(head.method.as_str());

    // Every route this path has, whatever its method.
    let here: Vec<(&Route, HashMap<String, String>)> = serving
        .routes
        .iter()
        .filter_map(|route| route.matches(&parts).map(|params| (route, params)))
        .collect();
    if here.is_empty() {
        counters.not_found.fetch_add(1, Ordering::Relaxed);
        return Response::text(404, "not found\n").into_hyper();
    }

    let pick = |wanted: Method| here.iter().find(|(route, _)| route.method == wanted);
    let chosen = match method {
        Some(Method::Head) => pick(Method::Head).or_else(|| pick(Method::Get)),
        Some(method) => pick(method),
        None => None,
    };
    let Some((route, params)) = chosen else {
        let mut allowed: Vec<&str> = Vec::new();
        for (route, _) in &here {
            if !allowed.contains(&route.method.as_str()) {
                allowed.push(route.method.as_str());
            }
        }
        if allowed.contains(&"GET") && !allowed.contains(&"HEAD") {
            allowed.push("HEAD");
        }
        if !allowed.contains(&"OPTIONS") {
            allowed.push("OPTIONS");
        }
        let allow = allowed.join(", ");
        // `OPTIONS` on a path that has routes is a question with an answer.
        if method == Some(Method::Options) {
            return Response::status(204).header("Allow", allow).into_hyper();
        }
        counters.not_found.fetch_add(1, Ordering::Relaxed);
        return Response::text(405, "method not allowed\n")
            .header("Allow", allow)
            .into_hyper();
    };
    // `chosen` is `Some` only for a method that parsed.
    let method = method.unwrap_or(route.method);

    // A body that says it is too large is refused unread; one that does not
    // say is read up to the limit and refused there.
    let declared = head
        .headers
        .get(hyper::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    let too_large = || {
        counters.refused.fetch_add(1, Ordering::Relaxed);
        // The rest of the body is not read, so the connection cannot carry
        // another request.
        Response::text(
            413,
            format!("the body is larger than {} bytes\n", serving.max_body),
        )
        .header("Connection", "close")
        .into_hyper()
    };
    if declared.is_some_and(|len| len > serving.max_body as u64) {
        return too_large();
    }
    let collected = tokio::time::timeout(
        serving.read_timeout,
        Limited::new(body, serving.max_body).collect(),
    )
    .await;
    let body = match collected {
        Ok(Ok(body)) => body.to_bytes(),
        Ok(Err(e)) if e.is::<http_body_util::LengthLimitError>() => return too_large(),
        Ok(Err(e)) => {
            counters.refused.fetch_add(1, Ordering::Relaxed);
            tracing::debug!("http server: body from {remote} not read: {e}");
            return Response::text(400, "the body could not be read\n")
                .header("Connection", "close")
                .into_hyper();
        }
        Err(_) => {
            counters.refused.fetch_add(1, Ordering::Relaxed);
            return Response::text(408, "the body did not arrive in time\n")
                .header("Connection", "close")
                .into_hyper();
        }
    };

    let headers = head
        .headers
        .iter()
        .filter_map(|(name, value)| {
            // A value that is not text is not one a handler here reads.
            Some((name.as_str().to_string(), value.to_str().ok()?.to_string()))
        })
        .collect();
    let request = Request {
        method,
        path,
        query: head.uri.query().map(str::to_string),
        headers,
        body,
        params: params.clone(),
        remote,
    };

    // A handler that panics takes its request with it, not the connection's
    // task — and the peer is told, rather than left with a closed socket.
    // The call is inside what is guarded, not only the future it returns:
    // a handler may do its work, and its panicking, before it has one.
    let handler = Arc::clone(&route.handler);
    match AssertUnwindSafe(async move { handler.call(request).await })
        .catch_unwind()
        .await
    {
        Ok(response) => response.into_hyper(),
        Err(_) => {
            counters.handler_panics.fetch_add(1, Ordering::Relaxed);
            tracing::error!(
                "http server: the handler for {} {} panicked",
                method.as_str(),
                head.uri.path()
            );
            Response::text(500, "internal error\n").into_hyper()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route(pattern: &str) -> Route {
        Route {
            method: Method::Get,
            segments: parse_pattern(pattern).unwrap(),
            handler: Arc::new(StaticBytes::new("text/plain", "x")),
        }
    }

    #[test]
    fn a_path_matches_segment_by_segment() {
        let literal = route("/whep");
        assert!(literal.matches(&split("/whep")).is_some());
        assert!(literal.matches(&split("/whep/")).is_none());
        assert!(literal.matches(&split("/whep/x")).is_none());
        assert!(literal.matches(&split("/")).is_none());

        let root = route("/");
        assert!(root.matches(&split("/")).is_some());
        assert!(root.matches(&split("/x")).is_none());

        let session = route("/whep/{session}");
        let params = session.matches(&split("/whep/abc-123")).unwrap();
        assert_eq!(params["session"], "abc-123");
        // A parameter names something.
        assert!(session.matches(&split("/whep/")).is_none());
        assert!(session.matches(&split("/whep")).is_none());
        assert!(session.matches(&split("/whep/a/b")).is_none());

        let two = route("/{a}/x/{b}");
        let params = two.matches(&split("/1/x/2")).unwrap();
        assert_eq!((params["a"].as_str(), params["b"].as_str()), ("1", "2"));
    }

    #[test]
    fn a_pattern_that_is_not_one_is_refused() {
        for wrong in ["whep", "", "/a/{}", "/a/{b", "/a/x{b}", "/a/{b}x"] {
            assert!(parse_pattern(wrong).is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn cors_answers_the_preflight_and_marks_the_response() {
        let cors = Cors::any_origin([Method::Post, Method::Delete])
            .allow_headers(["Content-Type", "Authorization"])
            .expose_headers(["Location", "ETag"]);
        let preflight = cors.preflight();
        assert_eq!(preflight.status_code(), 204);
        assert_eq!(
            preflight.header_value("access-control-allow-methods"),
            Some("POST, DELETE, OPTIONS")
        );
        assert_eq!(
            preflight.header_value("Access-Control-Allow-Headers"),
            Some("Content-Type, Authorization")
        );
        assert_eq!(
            preflight.header_value("Access-Control-Allow-Origin"),
            Some("*")
        );
        assert_eq!(preflight.header_value("Vary"), None);

        let marked = cors.apply(Response::status(201).header("Location", "/whep/1"));
        assert_eq!(
            marked.header_value("Access-Control-Expose-Headers"),
            Some("Location, ETag")
        );

        // One origin: the answer varies by who asks.
        let one = cors
            .origin("https://example.org")
            .apply(Response::status(200));
        assert_eq!(
            one.header_value("Access-Control-Allow-Origin"),
            Some("https://example.org")
        );
        assert_eq!(one.header_value("Vary"), Some("Origin"));
    }
}
