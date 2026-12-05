//! The HTTP client every HTTP element runs on (#341).
//!
//! [`HttpClient`] is a handle to one connection pool: cheap to clone, and the
//! clones share it. Every HTTP element takes one (`HttpSrc::builder(url)
//! .with_client(c)`, and so on), so an HLS source fetching playlists and segments
//! from one CDN host, or an application that resolves a URL and then plays
//! it, reuses connections instead of paying a TLS handshake per request.
//!
//! # Why this is not `reqwest::Client`
//!
//! It wraps one, and nothing of reqwest's appears in a signature here: the
//! request, the response and the errors are parallax's own. The dependency
//! stays swappable — it replaced `ureq` once already — and an application
//! does not have to match parallax's reqwest major to hand it a client.
//! (The HTTP *server* side, #210, sets itself the same rule.)
//!
//! # Why it is async, and what that buys
//!
//! `ureq` arrived when every element was synchronous. A blocking client in a
//! sync `produce()` parks a tokio worker for as long as the server takes —
//! up to the timeout against one that has stopped answering — and a request
//! running on the blocking pool cannot be cancelled at all: `stop()` and
//! `abort()` wait for it. Here a request is a future. Dropping it cancels
//! it, and a body can be read as it arrives rather than once it is complete,
//! which is what a low-latency HLS segment — held open by the server and
//! streamed as it is encoded — requires.
//!
//! # TLS
//!
//! rustls, with two decisions made deliberately:
//!
//! - **The `ring` crypto provider.** reqwest's own default is aws-lc-rs,
//!   which needs cmake and a C toolchain wherever parallax is built (every
//!   CI runner, the flatpak) and carries a licence expression `deny.toml`
//!   does not allow. `ring` is already in the dependency graph through
//!   zenoh. It is given to the client in a prebuilt `rustls::ClientConfig`
//!   and **never installed as the process default** — which provider a
//!   process uses is its host's decision, not a library's.
//! - **Mozilla's root store, compiled in** (`webpki-roots`), not the
//!   platform's. That is what the `ureq` client did, so nothing a pipeline
//!   could reach before becomes unreachable; and it behaves the same in a
//!   minimal container with no `ca-certificates`, in the flatpak sandbox and
//!   on a developer's machine. The cost is the mirror image: a private CA
//!   installed in the system store — a corporate TLS-inspecting proxy — is
//!   not trusted, and neither is a self-signed bench server. There is
//!   deliberately no switch here for either. reqwest's own
//!   `danger_accept_invalid_certs` and `add_root_certificate` apply only to
//!   a TLS configuration reqwest builds; handed a finished one, as it is
//!   here, it uses it as it stands and ignores them — so a builder method
//!   that forwarded to them would be a switch wired to nothing. Trusting an
//!   extra root, or none, means building that into `tls_config` with a
//!   test against a server that needs it; it is waiting for someone who
//!   does.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;

use crate::error::{Error, Result};

/// A handle to an HTTP connection pool. Cheap to clone; clones share the pool.
#[derive(Clone)]
pub struct HttpClient {
    inner: reqwest::Client,
}

impl std::fmt::Debug for HttpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpClient").finish_non_exhaustive()
    }
}

/// Options for an [`HttpClient`].
#[derive(Debug, Clone)]
pub struct HttpClientBuilder {
    user_agent: String,
    connect_timeout: Option<Duration>,
    pool_idle_timeout: Option<Duration>,
}

impl Default for HttpClientBuilder {
    fn default() -> Self {
        Self {
            user_agent: concat!("parallax/", env!("CARGO_PKG_VERSION")).to_string(),
            connect_timeout: Some(Duration::from_secs(10)),
            pool_idle_timeout: Some(Duration::from_secs(90)),
        }
    }
}

impl HttpClientBuilder {
    /// The `User-Agent` sent with every request. Default: `parallax/<version>`.
    pub fn user_agent(mut self, user_agent: impl Into<String>) -> Self {
        self.user_agent = user_agent.into();
        self
    }

    /// How long to wait for a TCP + TLS connection. Default: 10 s. This is
    /// separate from a request's own timeout, which starts once the request
    /// is on its way.
    pub fn connect_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.connect_timeout = timeout;
        self
    }

    /// How long an idle connection stays in the pool. Default: 90 s.
    pub fn pool_idle_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.pool_idle_timeout = timeout;
        self
    }

    /// Build the client.
    pub fn build(self) -> Result<HttpClient> {
        let builder = reqwest::Client::builder()
            .tls_backend_preconfigured(tls_config()?)
            .user_agent(self.user_agent)
            .pool_idle_timeout(self.pool_idle_timeout);
        let builder = match self.connect_timeout {
            Some(timeout) => builder.connect_timeout(timeout),
            None => builder,
        };
        let inner = builder
            .build()
            .map_err(|e| Error::Config(format!("HTTP client: {}", describe(e))))?;
        Ok(HttpClient { inner })
    }
}

/// The rustls configuration: `ring`, Mozilla's roots, HTTP/2 then HTTP/1.1.
fn tls_config() -> Result<rustls::ClientConfig> {
    // rustls 0.23.48 deprecates its `ring` provider: ring has no
    // post-quantum key exchange, and aws-lc-rs, the provider that has one,
    // is what rustls now recommends. It is not used here: it needs cmake
    // to build and carries a licence `deny.toml` does not accept. Moving
    // to it, or to a ring that grows ML-KEM, is a decision of its own;
    // until then this is a choice, stated, rather than a warning.
    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let roots = rustls::RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
    let mut config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| Error::Config(format!("HTTP client: TLS setup failed: {e}")))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    // reqwest negotiates ALPN itself only for a configuration it built.
    config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(config)
}

impl HttpClient {
    /// A client with the default options.
    ///
    /// Building one sets up TLS, which is the only thing that can fail.
    pub fn new() -> Result<Self> {
        Self::builder().build()
    }

    /// Start from the default options.
    pub fn builder() -> HttpClientBuilder {
        HttpClientBuilder::default()
    }

    /// The client the HTTP elements use when they are given none.
    ///
    /// One per process, built on first use, so elements that were not handed
    /// a client still share a pool with each other.
    pub fn shared() -> Result<Self> {
        static SHARED: std::sync::OnceLock<HttpClient> = std::sync::OnceLock::new();
        if let Some(client) = SHARED.get() {
            return Ok(client.clone());
        }
        let client = Self::new()?;
        Ok(SHARED.get_or_init(|| client).clone())
    }

    /// A `GET` request for `url`.
    pub fn get(&self, url: impl Into<String>) -> HttpRequest {
        self.request(Method::Get, url)
    }

    /// A `POST` request for `url`.
    pub fn post(&self, url: impl Into<String>) -> HttpRequest {
        self.request(Method::Post, url)
    }

    /// A `PUT` request for `url`.
    pub fn put(&self, url: impl Into<String>) -> HttpRequest {
        self.request(Method::Put, url)
    }

    /// A `PATCH` request for `url`.
    pub fn patch(&self, url: impl Into<String>) -> HttpRequest {
        self.request(Method::Patch, url)
    }

    fn request(&self, method: Method, url: impl Into<String>) -> HttpRequest {
        HttpRequest {
            client: self.clone(),
            method,
            url: url.into(),
            headers: Vec::new(),
            body: None,
            timeout: None,
            accept_any_status: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Method {
    Get,
    Post,
    Put,
    Patch,
}

/// A request being put together; [`send`](Self::send) issues it.
#[derive(Debug, Clone)]
pub struct HttpRequest {
    client: HttpClient,
    method: Method,
    url: String,
    headers: Vec<(String, String)>,
    body: Option<Bytes>,
    timeout: Option<Duration>,
    accept_any_status: bool,
}

impl HttpRequest {
    /// Add a header.
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// Add several headers.
    pub fn headers<N, V>(mut self, headers: impl IntoIterator<Item = (N, V)>) -> Self
    where
        N: Into<String>,
        V: Into<String>,
    {
        self.headers
            .extend(headers.into_iter().map(|(n, v)| (n.into(), v.into())));
        self
    }

    /// The request body.
    pub fn body(mut self, body: impl Into<Bytes>) -> Self {
        self.body = Some(body.into());
        self
    }

    /// How long to wait for the **response headers**.
    ///
    /// Not a deadline on the whole exchange: a body may be a film, or a live
    /// segment the server holds open, and a total timeout would cut either
    /// short. Bound each read of the body with
    /// [`HttpResponse::chunk_within`].
    pub fn timeout(mut self, timeout: Option<Duration>) -> Self {
        self.timeout = timeout;
        self
    }

    /// Return a 4xx/5xx response instead of an error.
    ///
    /// By default a response that is not a success is an [`Error`] — a 404
    /// page must never be streamed as media. Ask for this when the status
    /// *is* the answer: an API that says "offline" with a 404.
    pub fn accept_any_status(mut self) -> Self {
        self.accept_any_status = true;
        self
    }

    /// Issue the request and wait for the response headers.
    ///
    /// Dropping the returned future cancels the request.
    pub async fn send(self) -> Result<HttpResponse> {
        let HttpRequest {
            client,
            method,
            url,
            headers,
            body,
            timeout,
            accept_any_status,
        } = self;

        let mut request = match method {
            Method::Get => client.inner.get(&url),
            Method::Post => client.inner.post(&url),
            Method::Put => client.inner.put(&url),
            Method::Patch => client.inner.patch(&url),
        };
        for (name, value) in &headers {
            request = request.header(name.as_str(), value.as_str());
        }
        if let Some(body) = body {
            request = request.body(body);
        }

        let sending = request.send();
        let response = match timeout {
            Some(limit) => tokio::time::timeout(limit, sending).await.map_err(|_| {
                Error::Element(format!(
                    "HTTP error: no response from {} within {limit:?}",
                    redact(&url)
                ))
            })?,
            None => sending.await,
        }
        .map_err(|e| Error::Element(format!("HTTP error: {}: {}", redact(&url), describe(e))))?;

        let status = response.status().as_u16();
        if !accept_any_status && !(200..300).contains(&status) {
            return Err(Error::Element(format!(
                "HTTP error: {} answered {status}",
                redact(&url)
            )));
        }
        Ok(HttpResponse { inner: response })
    }
}

/// A response whose headers have arrived; the body is read on demand.
pub struct HttpResponse {
    inner: reqwest::Response,
}

impl std::fmt::Debug for HttpResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpResponse")
            .field("status", &self.status())
            .finish_non_exhaustive()
    }
}

impl HttpResponse {
    /// The status code.
    pub fn status(&self) -> u16 {
        self.inner.status().as_u16()
    }

    /// A response header, when it is present and valid UTF-8.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.inner.headers().get(name)?.to_str().ok()
    }

    /// The URL the response came from — after redirects. Relative references
    /// in the body (a playlist's segment URIs) resolve against this.
    pub fn url(&self) -> &str {
        self.inner.url().as_str()
    }

    /// The body's length, when the server declared one.
    pub fn content_length(&self) -> Option<u64> {
        self.inner.content_length()
    }

    /// The next piece of the body as it arrives; `None` at the end.
    ///
    /// Cancel-safe: dropping the future loses nothing — a piece is taken off
    /// the connection only by the poll that returns it.
    pub async fn chunk(&mut self) -> Result<Option<Bytes>> {
        self.inner
            .chunk()
            .await
            .map_err(|e| Error::Element(format!("HTTP error: reading body: {}", describe(e))))
    }

    /// [`chunk`](Self::chunk), giving up after `limit`: `Ok(None)` means
    /// nothing arrived in time, and the body is still there to ask again.
    pub async fn chunk_within(&mut self, limit: Duration) -> Result<Option<BodyChunk>> {
        match tokio::time::timeout(limit, self.chunk()).await {
            Err(_) => Ok(None),
            Ok(chunk) => Ok(Some(match chunk? {
                Some(bytes) => BodyChunk::Data(bytes),
                None => BodyChunk::End,
            })),
        }
    }

    /// Read the whole body.
    pub async fn bytes(self) -> Result<Bytes> {
        self.inner
            .bytes()
            .await
            .map_err(|e| Error::Element(format!("HTTP error: reading body: {}", describe(e))))
    }

    /// Read the whole body as text (lossily, if it is not UTF-8).
    pub async fn text(self) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.bytes().await?).into_owned())
    }
}

/// What [`HttpResponse::chunk_within`] found.
#[derive(Debug, Clone)]
pub enum BodyChunk {
    /// The next piece of the body.
    Data(Bytes),
    /// The body is complete.
    End,
}

/// A reqwest error with its cause chain: the top-level message alone is
/// "error sending request", which says nothing about *why*.
///
/// **Without its URL.** reqwest's own text ends "for url (…)" with the URL
/// whole, query string and all — and the query string is where a signed
/// URL keeps its credential. Callers name the URL themselves, through
/// [`redact`]; this must not put back what that took out.
fn describe(error: reqwest::Error) -> String {
    use std::error::Error as _;
    let error = error.without_url();
    let mut message = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        let cause_text = cause.to_string();
        if !message.contains(&cause_text) {
            message.push_str(": ");
            message.push_str(&cause_text);
        }
        source = cause.source();
    }
    message
}

/// A URL fit for a log line or an error: without its query string, and
/// without the user and password in front of its host.
///
/// Signed URLs carry their credential in the query — a playback token, a
/// CDN signature — and `https://user:secret@host/…` carries one in plain
/// sight, which the client sends as Basic auth. An error message travels:
/// to a bus, a log file, a bug report.
pub(crate) fn redact(url: &str) -> std::borrow::Cow<'_, str> {
    fn without_query(url: &str) -> &str {
        url.split_once('?').map_or(url, |(base, _)| base)
    }
    let Some(scheme) = url.find("://") else {
        return without_query(url).into();
    };
    let host = scheme + 3;
    let rest = &url[host..];
    // The authority runs to the first `/`, `?` or `#`; userinfo is what
    // precedes its last `@`. An `@` further on is part of a path, and stays.
    let authority = &rest[..rest.find(['/', '?', '#']).unwrap_or(rest.len())];
    let cut = match authority.rfind('@') {
        Some(at) => Some(at + 1),
        // A password pasted raw may hold one of those three characters,
        // and then the authority *appears* to end inside it:
        // `http://u:pa/ss@host` reads as host `u`, port `pa`. No such URL
        // parses — and the parse error is just the message that quotes it.
        // What gives it away is a "port" that is not a number; the userinfo
        // then runs to the last `@` there is.
        None if cut_short(authority) => rest.rfind('@').map(|at| at + 1),
        None => None,
    };
    match cut {
        Some(cut) => format!("{}{}", &url[..host], without_query(&rest[cut..])).into(),
        None => without_query(url).into(),
    }
}

/// Whether `authority` — with no `@` in it — ends where a host and port
/// cannot: after a `:` followed by something that is not a port number.
fn cut_short(authority: &str) -> bool {
    // An IPv6 literal is colons all the way through.
    !authority.starts_with('[')
        && authority
            .rsplit_once(':')
            .is_some_and(|(_, port)| !port.is_empty() && !port.bytes().all(|b| b.is_ascii_digit()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The error from a request that never got an answer says where it was
    /// going — without the query string. `redact` was applied to the URL the
    /// message names, and then reqwest's own text was appended, which names
    /// the URL again, whole: `error sending request for url (https://…?sig=…
    /// &token=…)`. So the credential the message took care to leave out was
    /// in it anyway, on its way to a bus, a log, a bug report.
    #[tokio::test]
    async fn a_failed_request_does_not_quote_the_query_it_was_sent_with() {
        let client = HttpClient::new().unwrap();
        // Nothing listens on the discard port: the connection is refused.
        let error = client
            .get("http://127.0.0.1:9/v1/playlist.m3u8?sig=SIGNED&token=SECRET")
            .timeout(Some(Duration::from_secs(5)))
            .send()
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("127.0.0.1:9/v1/playlist.m3u8"), "{error}");
        for leaked in ["SECRET", "SIGNED", "token=", "sig="] {
            assert!(!error.contains(leaked), "{leaked:?} is in: {error}");
        }
        // And it still says why.
        assert!(error.to_lowercase().contains("connect"), "{error}");
    }

    #[test]
    fn a_url_is_logged_without_its_query() {
        assert_eq!(
            redact("https://cdn.example/v1/playlist.m3u8?sig=abc&token=secret"),
            "https://cdn.example/v1/playlist.m3u8"
        );
        assert_eq!(redact("http://host/path"), "http://host/path");
    }

    /// `https://user:secret@host/…` is a legal URL and the client sends it
    /// as Basic auth; quoted whole, the password is in every error and
    /// element name that mentions the address.
    #[test]
    fn a_url_is_logged_without_its_user_and_password() {
        for (url, shown) in [
            (
                "https://user:secret@host/live/a.m3u8",
                "https://host/live/a.m3u8",
            ),
            ("https://user@host:8443/a?t=1", "https://host:8443/a"),
            // A password may hold an `@` of its own: the host follows the
            // last one.
            ("http://u:p@ss@host/a", "http://host/a"),
            ("http://u:p@host", "http://host"),
            ("http://u:p@host#top", "http://host#top"),
            // An `@` past the authority is a path, and stays.
            ("https://host/@handle/video", "https://host/@handle/video"),
            ("https://host/a?next=x@y", "https://host/a"),
            ("https://host:8443/@handle", "https://host:8443/@handle"),
            ("http://[::1]:8080/@handle?t=1", "http://[::1]:8080/@handle"),
            // A password pasted raw, with a character that ends an
            // authority in it. The URL will not parse, and the error that
            // says so is where it would be read.
            ("http://u:pa/ss@host/a", "http://host/a"),
            ("http://u:p#w@host", "http://host"),
            ("http://u:p?w@host/a?t=1", "http://host/a"),
            // Not a URL with an authority: nothing to take out.
            ("user@host/path", "user@host/path"),
        ] {
            assert_eq!(redact(url), shown, "{url}");
        }
        assert_eq!(
            crate::elements::network::http::name_from_url("httpsrc", "http://u:pw@host/a.ts"),
            "httpsrc-http://host/a.ts"
        );
    }

    /// And the same end to end: a request that fails names where it was
    /// going, not who it was going as.
    #[tokio::test]
    async fn a_failed_request_does_not_quote_the_password_it_was_sent_with() {
        let client = HttpClient::new().unwrap();
        let error = client
            .get("http://viewer:hunter2@127.0.0.1:9/v1/playlist.m3u8")
            .timeout(Some(Duration::from_secs(5)))
            .send()
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("127.0.0.1:9/v1/playlist.m3u8"), "{error}");
        for leaked in ["viewer", "hunter2", "@"] {
            assert!(!error.contains(leaked), "{leaked:?} is in: {error}");
        }
    }

    /// Real TLS against the real internet: certificate verification with the
    /// compiled-in roots, the `ring` provider, ALPN. Nothing in-tree can
    /// stand in for this — the test server speaks plain HTTP — so it is run
    /// by hand: `cargo test --features http -- --ignored live_https`.
    #[tokio::test]
    #[ignore = "needs the network"]
    async fn live_https_request_succeeds() {
        let client = HttpClient::new().unwrap();
        let response = client
            .get("https://example.com/")
            .timeout(Some(Duration::from_secs(15)))
            .send()
            .await
            .expect("an HTTPS GET with the bundled roots");
        assert_eq!(response.status(), 200);
        assert!(response.url().starts_with("https://example.com"));
        let body = response.text().await.unwrap();
        assert!(body.contains("Example Domain"), "{body}");

        // And a certificate nobody vouches for is refused.
        let refused = client
            .get("https://self-signed.badssl.com/")
            .timeout(Some(Duration::from_secs(15)))
            .send()
            .await;
        assert!(refused.is_err(), "a self-signed certificate was accepted");
    }

    /// Building a client sets up TLS with the ring provider and no process
    /// default installed — the thing that panics inside reqwest when no
    /// provider can be found.
    #[test]
    fn a_client_builds_without_a_process_wide_crypto_provider() {
        let client = HttpClient::new().expect("the client builds");
        let _ = client.clone();
        assert!(HttpClient::shared().is_ok());
        assert!(
            rustls::crypto::CryptoProvider::get_default().is_none(),
            "the library must not install a process-wide provider"
        );
    }
}
