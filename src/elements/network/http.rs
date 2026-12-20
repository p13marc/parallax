//! HTTP source and sink elements.
//!
//! - [`HttpSrc`]: streams the body of a `GET`, byte-seekable through `Range`
//!   requests when the server honours them
//! - [`HttpSink`]: sends each buffer as a `POST`/`PUT`/`PATCH`
//!
//! Both run on [`HttpClient`] (#341), and neither blocks a runtime worker:
//! `HttpSrc` is an [`AsyncSource`] — add it with
//! `pipeline.add_async_source` — and its waits are bounded, so `stop()` and a
//! seek are seen within a tenth of a second however silent the server is.
//!
//! # Opening is the probe
//!
//! [`HttpSrc::open`] issues the first `GET` and waits for its headers. That
//! response answers everything the pipeline asks before a byte has flowed —
//! is the server seekable (a `206` with a `Content-Range`, or
//! `Accept-Ranges: bytes`), how long is the resource — and it is the
//! response `produce` then reads: opening does not cost a request of its
//! own. `Executor::start`, which is synchronous, therefore does no network
//! I/O; it used to block for up to the timeout against a server that had
//! stopped answering, because the blocking client this replaced could only
//! probe from inside `is_seekable(&self)`.
//!
//! Requires the `http` feature flag.

#![cfg(feature = "http")]

use std::time::{Duration, Instant};

use bytes::Bytes;
use futures::future::BoxFuture;

use super::http_client::{BodyChunk, HttpClient, HttpResponse, redact};
use crate::buffer::{Buffer, MemoryHandle};
use crate::element::{AsyncSink, AsyncSource, ConsumeContext, ProduceContext, ProduceResult};
use crate::error::{Error, Result};
use crate::event::{Event, EventResult, SeekEvent, SeekType, SegmentFormat};
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::Metadata;
use crate::pipeline::seek::{DurationQuery, PositionQuery};

/// HTTP method for sink operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpMethod {
    /// HTTP POST
    Post,
    /// HTTP PUT
    Put,
    /// HTTP PATCH
    Patch,
}

impl HttpMethod {
    #[cfg_attr(not(test), allow(dead_code))]
    fn as_str(&self) -> &'static str {
        match self {
            HttpMethod::Post => "POST",
            HttpMethod::Put => "PUT",
            HttpMethod::Patch => "PATCH",
        }
    }
}

/// The default wait for response headers, and the default limit on how long
/// a body may go quiet.
pub(crate) const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

/// A display name for an element built from a URL: the first 30 characters,
/// without the query.
///
/// Characters, not bytes — slicing a URL at byte 30 panics when that byte is
/// in the middle of a multi-byte character, which the three constructors
/// this replaces all did. And [`redact`]ed: an element's name ends up in
/// logs, and a signed URL keeps its credential in the query or the path.
pub(crate) fn name_from_url(prefix: &str, url: &str) -> String {
    let head: String = redact(url).chars().take(30).collect();
    format!("{prefix}-{head}")
}

// ============================================================================
// HttpStream — one resource, read as a byte stream
// ============================================================================

/// How long one `read` waits before answering [`Read::Pending`].
///
/// The executor's source loop checks its stop flag and its seek inbox
/// *between* `produce` calls, and deliberately does not race them against one
/// in progress (a lost race would lose a buffer). So a `produce` that awaits
/// the network without bound makes `stop()` wait for the network. Bounding
/// each wait and answering `WouldBlock` gives the loop its turn back.
pub(crate) const POLL_SLICE: Duration = Duration::from_millis(100);

/// What [`HttpStream::read`] found.
pub(crate) enum Read {
    /// Bytes of the body, in order. Never empty.
    Data(Bytes),
    /// Nothing arrived within [`POLL_SLICE`]; ask again.
    Pending,
    /// The resource is exhausted.
    End,
}

enum StreamState {
    /// No request in flight; the next `read` issues one at `position`.
    Idle,
    /// A request is on its way. Held across `read` calls: abandoning it on
    /// every [`POLL_SLICE`] would mean a slow server is never reached.
    Connecting(BoxFuture<'static, Result<HttpResponse>>),
    /// A response whose body is being read.
    Open(HttpResponse),
    /// The body ended.
    Ended,
}

/// One HTTP resource read as a seekable byte stream: `GET` with
/// `Range: bytes=N-`, reconnecting lazily after a seek.
///
/// Shared by [`HttpSrc`] and `HttpCacheSrc` (#188), which differ only in
/// what they do with the bytes.
pub(crate) struct HttpStream {
    client: HttpClient,
    url: String,
    headers: Vec<(String, String)>,
    timeout: Option<Duration>,
    /// Status of the most recent response.
    pub(crate) status_code: Option<u16>,
    /// The server honours `Range` requests: it answered a 206 that says
    /// where its bytes start, or advertised `Accept-Ranges: bytes`.
    pub(crate) seekable: bool,
    /// Total resource length from `Content-Range` (206) or `Content-Length`
    /// (200); `None` for chunked/unknown.
    pub(crate) total_len: Option<u64>,
    /// Stream offset of the next byte `read` returns.
    position: u64,
    /// Where the response being read began: a body that ends short of the
    /// total with nothing past here is not worth asking again.
    opened_at: u64,
    state: StreamState,
    /// The rest of a body chunk larger than the caller asked for.
    leftover: Bytes,
    /// When the body last went quiet, for the inactivity limit.
    quiet_since: Option<Instant>,
    /// The total of the response being continued: the next one must state
    /// the same, or its bytes are another version of the resource.
    continuing: Option<u64>,
}

impl HttpStream {
    /// Issue the first `GET` and wait for its headers.
    pub(crate) async fn open(
        client: HttpClient,
        url: String,
        headers: Vec<(String, String)>,
        timeout: Option<Duration>,
    ) -> Result<Self> {
        let mut stream = Self {
            client,
            url,
            headers,
            timeout,
            status_code: None,
            seekable: false,
            total_len: None,
            position: 0,
            opened_at: 0,
            continuing: None,
            state: StreamState::Idle,
            leftover: Bytes::new(),
            quiet_since: None,
        };
        let response = stream.request().await?;
        stream.accept(response)?;
        Ok(stream)
    }

    pub(crate) fn url(&self) -> &str {
        &self.url
    }

    /// Stream offset of the next byte [`read`](Self::read) returns.
    pub(crate) fn position(&self) -> u64 {
        self.position
    }

    /// `GET` from `position`.
    ///
    /// Every request carries `Range: bytes=N-`, the first included: an
    /// offset-0 Range doubles as the capability probe, and a server that
    /// ignores it answers a harmless 200. `Accept-Encoding: identity`
    /// because byte offsets are offsets into the *stored* resource — a
    /// compressed representation would make every one of them wrong.
    fn request(&self) -> BoxFuture<'static, Result<HttpResponse>> {
        let request = self
            .client
            .get(self.url.clone())
            .headers(self.headers.iter().cloned())
            .header("Range", format!("bytes={}-", self.position))
            .header("Accept-Encoding", "identity")
            .timeout(self.timeout);
        Box::pin(request.send())
    }

    /// Take a response's headers as the answer to "what is this resource",
    /// and its body as the bytes from `position`.
    ///
    /// A response refused leaves the stream as it was, `continuing`
    /// included, so a read after the error is refused again rather than
    /// joining what the refusal kept out (#579, review 1022).
    fn accept(&mut self, response: HttpResponse) -> Result<()> {
        let continuing = self.continuing;
        let status = response.status();
        self.status_code = Some(status);
        // After a real seek a 200 means the server ignored the Range and is
        // sending the resource from its first byte. That must fail loudly:
        // the alternative is to hand downstream the wrong part of the file.
        if self.position > 0 && status != 206 {
            self.state = StreamState::Idle;
            return Err(Error::Element(format!(
                "HTTP server ignored Range request (status {status}) — cannot resume at byte {}",
                self.position
            )));
        }

        // A 206 must carry the bytes from `position` and say so
        // (`partial_start`, #579, #670): taken for them, an answer that
        // starts elsewhere shifts the stream, and the cache records it at
        // the wrong offset. From the first byte, the body of a 206 that
        // does not say where it starts is read as a 200's is there. Its
        // length is not: a 206's total comes from `Content-Range` alone, so
        // with none it stays unknown. Nor is it an offer of ranges
        // (`seekable`, below).
        let start = match partial_start(status, response.header("content-range"), self.position) {
            Ok(start) => start,
            Err(refused) => {
                self.state = StreamState::Idle;
                return Err(refused);
            }
        };

        let accept_ranges = response
            .header("accept-ranges")
            .is_some_and(|v| v.contains("bytes"));
        let total_len = if status == 206 {
            response
                .header("content-range")
                .and_then(parse_content_range_total)
        } else {
            response.content_length()
        };
        // The rest of a response must be the rest of the same resource: a
        // total that changed is a new version, and its bytes would be
        // joined to the old one's without a seam (#579, before review).
        if let Some(expected) = continuing
            && total_len != Some(expected)
        {
            self.state = StreamState::Idle;
            return Err(Error::Element(format!(
                "HTTP error: {} changed size while it was read ({expected} bytes, now {}); \
                 the parts would not fit together",
                redact(&self.url),
                total_len.map_or_else(|| "unknown".to_string(), |total| total.to_string())
            )));
        }
        // A 206 that does not say where its bytes start offers no ranges,
        // whatever its `Accept-Ranges` says: the answer to every seek past
        // the first byte would be refused (review 1109).
        self.seekable = start.is_some() || (accept_ranges && status != 206);
        self.total_len = total_len;
        self.continuing = None;
        self.state = StreamState::Open(response);
        self.opened_at = self.position;
        self.quiet_since = None;
        Ok(())
    }

    /// Move to `offset`. The reconnect is lazy — the next `read` issues the
    /// Range request — so a scrub storm of seeks coalesces into one
    /// connection, and whatever was in flight is cancelled by being dropped.
    pub(crate) fn seek_to(&mut self, offset: u64) {
        self.state = StreamState::Idle;
        self.leftover = Bytes::new();
        self.quiet_since = None;
        self.continuing = None;
        self.position = offset;
    }

    /// The body ended before a length was known: now it is.
    pub(crate) fn learn_total(&mut self) {
        if self.total_len.is_none() {
            self.total_len = Some(self.position);
        }
    }

    /// The next bytes of the stream, at most `max` of them, waiting no more
    /// than [`POLL_SLICE`].
    ///
    /// A body chunk longer than `max` is handed out across several calls; a
    /// shorter one is returned as it is. Nothing here waits for *more* bytes
    /// to fill a request — on a live stream the next byte may be a long time
    /// coming, and the bytes in hand are already late.
    pub(crate) async fn read(&mut self, max: usize) -> Result<Read> {
        loop {
            if !self.leftover.is_empty() {
                let n = max.max(1).min(self.leftover.len());
                self.position += n as u64;
                return Ok(Read::Data(self.leftover.split_to(n)));
            }

            match &mut self.state {
                StreamState::Ended => return Ok(Read::End),
                StreamState::Idle => {
                    // A seek to (or past) the end needs no request: there is
                    // nothing there to ask for.
                    if self.total_len.is_some_and(|total| self.position >= total) {
                        return Ok(Read::End);
                    }
                    self.state = StreamState::Connecting(self.request());
                }
                StreamState::Connecting(pending) => {
                    // The request bounds itself (`timeout` covers the wait
                    // for headers), so this only has to give the caller its
                    // turn back.
                    match tokio::time::timeout(POLL_SLICE, pending.as_mut()).await {
                        Err(_) => return Ok(Read::Pending),
                        Ok(Err(e)) => {
                            self.state = StreamState::Idle;
                            return Err(e);
                        }
                        Ok(Ok(response)) => self.accept(response)?,
                    }
                }
                StreamState::Open(response) => match response.chunk_within(POLL_SLICE).await {
                    Err(e) => {
                        self.state = StreamState::Idle;
                        // A connection dropped mid-body is an error from
                        // the client, not an end (#579, before review).
                        if let Some(total) = self.resumable() {
                            // At warn: should the rest be refused, this is
                            // where the cause is (review 1022).
                            tracing::warn!(
                                "http: {} broke off a response at byte {} of {total} ({e}); \
                                 asking for the rest",
                                redact(&self.url),
                                self.position
                            );
                            self.continuing = Some(total);
                            continue;
                        }
                        return Err(e);
                    }
                    Ok(None) => return self.still_quiet(),
                    Ok(Some(BodyChunk::End)) => self.body_ended()?,
                    Ok(Some(BodyChunk::Data(bytes))) => {
                        self.quiet_since = None;
                        self.leftover = bytes;
                    }
                },
            }
        }
    }

    /// Where a response that stopped short is worth continuing: it brought
    /// something, and the resource's stated total is not reached. Each
    /// continuation must make progress, so they end.
    fn resumable(&self) -> Option<u64> {
        self.total_len
            .filter(|&total| self.position < total && self.position > self.opened_at)
    }

    /// The body ended. At the stated total, so did the resource. Short of it
    /// is a server that answered a shorter range than was asked for (HTTP
    /// allows that) or delimited the body by closing early (#579): the rest
    /// is asked for from where this one stopped, as it is after a dropped
    /// connection ([`read`](Self::read)). A response that brought nothing at
    /// all is not asked again; that is an error.
    fn body_ended(&mut self) -> Result<()> {
        if let Some(total) = self.resumable() {
            tracing::debug!(
                "http: {} ended a response at byte {} of {total}; asking for the rest",
                redact(&self.url),
                self.position
            );
            self.state = StreamState::Idle;
            self.continuing = Some(total);
            return Ok(());
        }
        match self.total_len {
            Some(total) if self.position < total => {
                self.state = StreamState::Idle;
                Err(Error::Element(format!(
                    "HTTP error: {} ended the resource at byte {} of {total}",
                    redact(&self.url),
                    self.position
                )))
            }
            _ => {
                self.state = StreamState::Ended;
                Ok(())
            }
        }
    }

    /// The body produced nothing this slice: `Pending`, until it has been
    /// quiet for longer than the timeout allows.
    fn still_quiet(&mut self) -> Result<Read> {
        let since = *self.quiet_since.get_or_insert_with(Instant::now);
        match self.timeout {
            Some(limit) if since.elapsed() > limit => {
                self.state = StreamState::Idle;
                self.quiet_since = None;
                Err(Error::Element(format!(
                    "HTTP error: {} sent nothing for {limit:?}",
                    redact(&self.url)
                )))
            }
            _ => Ok(Read::Pending),
        }
    }
}

/// `"bytes 100-199/1000"` → `Some(1000)`; `"bytes 0-99/*"` → `None`.
pub(crate) fn parse_content_range_total(value: &str) -> Option<u64> {
    value.rsplit_once('/')?.1.trim().parse().ok()
}

/// `"bytes 100-199/1000"` → `Some(100)`; `"bytes */1000"` → `None`. The
/// unit is case-insensitive (RFC 9110 § 14.1).
fn parse_content_range_start(value: &str) -> Option<u64> {
    let (unit, range) = value.trim().split_at_checked(5)?;
    if !unit.eq_ignore_ascii_case("bytes") {
        return None;
    }
    range.trim_start().split_once('-')?.0.trim().parse().ok()
}

/// Where the answer to a request for the bytes from `requested` says they
/// start: the one rule every range request in the tree holds a `206` to
/// (`HttpStream`, and `HlsSrc`'s segment and init fetches, #753).
///
/// Anything but a 206 is `Ok(None)`: what a 200 means is the caller's. A
/// 206 says which bytes it carries, and HTTP lets a server choose other
/// ones than were asked for (#579): taken for the bytes asked for, an
/// answer that starts elsewhere shifts the stream, so it is refused. So is
/// one whose start cannot be read — no `Content-Range`, or one with no
/// range in it — past byte zero (#670): every request asks for one range,
/// and RFC 9110 § 15.3.7 has the 206 for one range say which bytes it
/// carries. From byte zero its body is the bytes asked for, as a 200's
/// would be, and the answer is `Ok(None)`: nothing says a range was
/// honoured.
pub(crate) fn partial_start(
    status: u16,
    content_range: Option<&str>,
    requested: u64,
) -> Result<Option<u64>> {
    if status != 206 {
        return Ok(None);
    }
    match content_range.and_then(parse_content_range_start) {
        Some(start) if start == requested => Ok(Some(start)),
        Some(start) => Err(Error::Element(format!(
            "HTTP server answered a request for byte {requested} with the bytes from {start}"
        ))),
        None if requested == 0 => Ok(None),
        None => {
            let said = content_range.map_or_else(
                || "no Content-Range".to_string(),
                |value| format!("Content-Range: {value}"),
            );
            Err(Error::Element(format!(
                "HTTP server answered a request for byte {requested} with a 206 that does not \
                 say where its bytes start ({said})"
            )))
        }
    }
}

/// Resolve a byte seek against a stream: the target offset, or the answer to
/// give instead.
///
/// `current` is the position `Current`-relative seeks count from. Past the
/// end clamps to the end (the next read is then a clean EOS); `End`-relative
/// needs a known total.
pub(crate) fn seek_target(
    seek: &SeekEvent,
    current: u64,
    total_len: Option<u64>,
) -> std::result::Result<u64, EventResult> {
    let target = match seek.start.seek_type {
        SeekType::Set => u64::try_from(seek.start.position).map_err(|_| EventResult::Error)?,
        SeekType::Current => current
            .checked_add_signed(seek.start.position)
            .ok_or(EventResult::Error)?,
        SeekType::End => total_len
            .ok_or(EventResult::Error)?
            .checked_add_signed(seek.start.position)
            .ok_or(EventResult::Error)?,
        SeekType::None => return Err(EventResult::handled()),
    };
    Ok(match total_len {
        Some(total) => target.min(total),
        None => target,
    })
}

// ============================================================================
// HttpSrc
// ============================================================================

/// An HTTP source: the body of a `GET`, as a stream of buffers.
///
/// Built by [`open`](Self::open), which issues the request — see the module
/// docs for why the constructor is where the probe happens.
///
/// ```rust,ignore
/// use parallax::elements::HttpSrc;
///
/// let src = HttpSrc::builder("https://example.com/film.mp4")
///     .with_header("Authorization", "Bearer …")
///     .open()
///     .await?;
/// pipeline.add_async_source("http", src);
/// ```
///
/// Buffers carry their absolute stream offset in `Metadata::offset`. A body
/// chunk larger than [`with_chunk_size`](HttpSrcBuilder::with_chunk_size) is
/// split across buffers; a smaller one becomes a short buffer at once.
pub struct HttpSrc {
    name: String,
    chunk_size: usize,
    stream: HttpStream,
    sequence: u64,
    output: OutputArena,
}

/// Options for an [`HttpSrc`]; [`open`](Self::open) issues the request.
#[derive(Debug, Clone)]
pub struct HttpSrcBuilder {
    url: String,
    name: Option<String>,
    chunk_size: usize,
    timeout: Option<Duration>,
    headers: Vec<(String, String)>,
    client: Option<HttpClient>,
}

impl HttpSrcBuilder {
    /// The largest buffer the source emits. Default: 64 KiB.
    pub fn with_chunk_size(mut self, size: usize) -> Self {
        self.chunk_size = size.max(1);
        self
    }

    /// How long to wait for response headers, and how long the body may go
    /// quiet before the stream is an error. Default: 30 s; `None` waits
    /// forever.
    ///
    /// Not a limit on the download: a film takes as long as it takes.
    pub fn with_timeout(mut self, timeout: impl Into<Option<Duration>>) -> Self {
        self.timeout = timeout.into();
        self
    }

    /// Add a request header, sent with every request this source makes.
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// Set the element's name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Use this client — and so its connection pool — instead of the
    /// process-wide default.
    pub fn with_client(mut self, client: HttpClient) -> Self {
        self.client = Some(client);
        self
    }

    /// Issue the `GET` and wait for its headers.
    ///
    /// Fails if the server cannot be reached or answers 4xx/5xx: a source
    /// that cannot produce is better refused here than discovered by the
    /// running pipeline.
    pub async fn open(self) -> Result<HttpSrc> {
        let client = match self.client {
            Some(client) => client,
            None => HttpClient::shared()?,
        };
        let name = self
            .name
            .unwrap_or_else(|| name_from_url("httpsrc", &self.url));
        let stream = HttpStream::open(client, self.url, self.headers, self.timeout).await?;
        Ok(HttpSrc {
            name,
            chunk_size: self.chunk_size,
            stream,
            sequence: 0,
            output: OutputArena::new(defaults::SOURCE_SLOT_COUNT),
        })
    }
}

impl HttpSrc {
    /// Start configuring a source for `url`.
    pub fn builder(url: impl Into<String>) -> HttpSrcBuilder {
        HttpSrcBuilder {
            url: url.into(),
            name: None,
            chunk_size: 64 * 1024,
            timeout: Some(DEFAULT_TIMEOUT),
            headers: Vec::new(),
            client: None,
        }
    }

    /// Open `url` with the default options.
    pub async fn open(url: impl Into<String>) -> Result<Self> {
        Self::builder(url).open().await
    }

    /// Get the URL.
    pub fn url(&self) -> &str {
        self.stream.url()
    }

    /// The status code of the most recent response.
    pub fn status_code(&self) -> Option<u16> {
        self.stream.status_code
    }

    /// The absolute stream position: the offset of the next byte to emit.
    pub fn bytes_read(&self) -> u64 {
        self.stream.position()
    }

    /// Get the element name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Handle a byte seek: record the new offset and drop the connection.
    ///
    /// The reported landing is exact (byte seeks do not snap). A server that
    /// then ignores the Range surfaces as a produce error: fatal, and
    /// rightly so — the pipeline was told this source can seek.
    fn handle_seek(&mut self, seek: &SeekEvent) -> EventResult {
        if seek.format != SegmentFormat::Bytes {
            return EventResult::NotHandled;
        }
        if !self.stream.seekable {
            tracing::warn!("httpsrc: server does not accept byte ranges; seek refused");
            return EventResult::Error;
        }
        match seek_target(seek, self.stream.position(), self.stream.total_len) {
            Ok(target) => {
                self.stream.seek_to(target);
                EventResult::handled_at(target as i64)
            }
            Err(answer) => answer,
        }
    }
}

impl AsyncSource for HttpSrc {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    async fn produce(&mut self, _ctx: &mut ProduceContext<'_>) -> Result<ProduceResult> {
        let Some(mut slot) = self.output.try_acquire(self.chunk_size, "httpsrc")? else {
            return Ok(ProduceResult::WouldBlock);
        };
        let bytes = match self.stream.read(self.chunk_size).await? {
            Read::Data(bytes) => bytes,
            Read::Pending => return Ok(ProduceResult::WouldBlock),
            Read::End => return Ok(ProduceResult::Eos),
        };
        slot.data_mut()[..bytes.len()].copy_from_slice(&bytes);

        // The position is absolute (a seek moves it to the Range target), so
        // this is the chunk's true offset — stamped for byte-aware consumers
        // (Queue2, #164).
        let mut metadata = Metadata::from_sequence(self.sequence);
        metadata.offset = Some(self.stream.position() - bytes.len() as u64);
        self.sequence += 1;
        Ok(ProduceResult::OwnBuffer(Buffer::new(
            MemoryHandle::with_len(slot, bytes.len()),
            metadata,
        )))
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn is_seekable(&self) -> bool {
        self.stream.seekable
    }

    fn handle_upstream_event(&mut self, event: &Event) -> EventResult {
        match event {
            Event::Seek(seek) => self.handle_seek(seek),
            _ => EventResult::NotHandled,
        }
    }

    fn query_position(&self) -> Option<PositionQuery> {
        Some(PositionQuery {
            format: SegmentFormat::Bytes,
            position: Some(self.stream.position()),
        })
    }

    fn query_duration(&self) -> Option<DurationQuery> {
        Some(DurationQuery {
            format: SegmentFormat::Bytes,
            duration: self.stream.total_len,
        })
    }
}

// ============================================================================
// HttpSink
// ============================================================================

/// An HTTP sink that posts data to a URL.
///
/// Each buffer is sent as a separate request, awaited on the element's own
/// task: a slow server stalls this element, not a runtime worker, and
/// stopping the pipeline cancels a request in flight. A response that is not
/// a success ends the run.
///
/// ```rust,ignore
/// use parallax::elements::{HttpSink, HttpMethod};
///
/// let sink = HttpSink::new("https://example.com/upload", HttpMethod::Post)?;
/// pipeline.add_async_sink("upload", sink);
/// ```
pub struct HttpSink {
    name: String,
    url: String,
    method: HttpMethod,
    timeout: Option<Duration>,
    headers: Vec<(String, String)>,
    content_type: String,
    client: HttpClient,
    bytes_written: u64,
    requests_sent: u64,
    last_status: Option<u16>,
}

impl HttpSink {
    /// Create a new HTTP sink. No request is made until a buffer arrives.
    pub fn new(url: impl Into<String>, method: HttpMethod) -> Result<Self> {
        let url = url.into();
        Ok(Self {
            name: name_from_url("httpsink", &url),
            url,
            method,
            timeout: Some(DEFAULT_TIMEOUT),
            headers: Vec::new(),
            content_type: "application/octet-stream".to_string(),
            client: HttpClient::shared()?,
            bytes_written: 0,
            requests_sent: 0,
            last_status: None,
        })
    }

    /// How long to wait for the response to each request.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Add a custom header.
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// Set the Content-Type header.
    pub fn with_content_type(mut self, content_type: impl Into<String>) -> Self {
        self.content_type = content_type.into();
        self
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Use this client — and so its connection pool — instead of the
    /// process-wide default.
    pub fn with_client(mut self, client: HttpClient) -> Self {
        self.client = client;
        self
    }

    /// Get the URL.
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Get the HTTP method.
    pub fn method(&self) -> HttpMethod {
        self.method
    }

    /// Get the number of bytes written.
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Get the number of requests sent.
    pub fn requests_sent(&self) -> u64 {
        self.requests_sent
    }

    /// Get the last HTTP status code.
    pub fn last_status(&self) -> Option<u16> {
        self.last_status
    }

    /// Get the element name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Get statistics.
    pub fn stats(&self) -> HttpSinkStats {
        HttpSinkStats {
            bytes_written: self.bytes_written,
            requests_sent: self.requests_sent,
            last_status: self.last_status,
        }
    }
}

impl AsyncSink for HttpSink {
    async fn consume(&mut self, ctx: &ConsumeContext<'_>) -> Result<()> {
        let len = ctx.input().len() as u64;
        let request = match self.method {
            HttpMethod::Post => self.client.post(self.url.clone()),
            HttpMethod::Put => self.client.put(self.url.clone()),
            HttpMethod::Patch => self.client.patch(self.url.clone()),
        };
        // The body is the buffer's own memory, lent (#381): it has to
        // outlive the send, and it used to be made to by copying the
        // payload into a `Bytes` — every buffer posted, once through the
        // heap.
        //
        // The request is awaited here, and a server answers a request it
        // has read: by then the connection has written the body and let it
        // go, so in a run that goes on the slot is back when this returns
        // and nothing is declared through `retained_buffers`. It can be
        // held a little longer where this returns an error — a refusal
        // sent before the body was read, the timeout — until the
        // connection task drops the request it was writing. Those end the
        // run, and a run that is ending has no producer waiting for a
        // slot.
        let response = request
            .header("Content-Type", self.content_type.clone())
            .headers(self.headers.iter().cloned())
            .body(ctx.buffer().lend())
            .timeout(self.timeout)
            .send()
            .await?;

        self.last_status = Some(response.status());
        self.bytes_written += len;
        self.requests_sent += 1;
        Ok(())
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Statistics for HTTP sink.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct HttpSinkStats {
    /// Total bytes written.
    pub bytes_written: u64,
    /// Total requests sent.
    pub requests_sent: u64,
    /// Last HTTP status code.
    pub last_status: Option<u16>,
}

/// Minimal blocking HTTP/1.1 test server (no dev-dependency; the same
/// TcpListener-thread pattern as the tcp.rs tests), one thread per
/// connection.
///
/// It speaks keep-alive, so it can tell a request from a connection — which
/// is how a test proves two elements shared a pool — and its failure modes
/// are the point: a status to force, a server that ignores `Range`, a body
/// that stops half way and says nothing more. Shared with the `HttpCacheSrc`
/// tests (#188), which count requests to prove serve-from-disk.
#[cfg(test)]
pub(crate) mod testserver {
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;

    #[derive(Clone)]
    pub(crate) struct ServerOpts {
        /// Honor `Range: bytes=N-` with a 206 + Content-Range.
        pub(crate) support_range: bool,
        /// Advertise `Accept-Ranges: bytes` on 200 responses.
        pub(crate) advertise_accept_ranges: bool,
        /// Force this status on every response (with a tiny error body).
        pub(crate) status: u16,
        /// Include Content-Length (200) / Content-Range total (206).
        pub(crate) send_length: bool,
        /// Send the headers and this many bytes of body, then go silent with
        /// the connection held open — a server that has stopped answering.
        pub(crate) stall_after: Option<usize>,
    }

    impl Default for ServerOpts {
        fn default() -> Self {
            Self {
                support_range: true,
                advertise_accept_ranges: true,
                status: 200,
                send_length: true,
                stall_after: None,
            }
        }
    }

    /// A running test server and what it has seen.
    pub(crate) struct TestServer {
        pub(crate) addr: SocketAddr,
        /// Requests whose head was read.
        pub(crate) requests: Arc<AtomicU64>,
        /// TCP connections accepted.
        pub(crate) connections: Arc<AtomicU64>,
        /// The bodies of the requests that had one, in arrival order.
        pub(crate) bodies: Arc<Mutex<Vec<Vec<u8>>>>,
    }

    impl TestServer {
        pub(crate) fn url(&self) -> String {
            format!("http://{}/data", self.addr)
        }

        pub(crate) fn requests(&self) -> u64 {
            self.requests.load(Ordering::SeqCst)
        }

        pub(crate) fn connections(&self) -> u64 {
            self.connections.load(Ordering::SeqCst)
        }
    }

    /// [`serve`], returning just the address and the request counter.
    pub(crate) fn range_server_counted(
        body: Vec<u8>,
        opts: ServerOpts,
    ) -> (SocketAddr, Arc<AtomicU64>) {
        let server = serve(body, opts);
        (server.addr, server.requests)
    }

    /// What a handler is told about a request.
    pub(crate) struct Request {
        /// The request target: path and query, as sent.
        #[cfg_attr(
            not(feature = "hls"),
            expect(dead_code, reason = "read by HlsSrc's routes only")
        )]
        pub(crate) path: String,
        /// `Range: bytes=N-`, when present.
        pub(crate) range_start: Option<u64>,
        /// The last byte of `Range: bytes=N-M`, when it names one.
        #[cfg_attr(
            not(feature = "hls"),
            expect(dead_code, reason = "read by HlsSrc's routes only")
        )]
        pub(crate) range_end: Option<u64>,
    }

    /// What a handler answers.
    pub(crate) struct Response {
        pub(crate) status: u16,
        pub(crate) headers: Vec<(String, String)>,
        pub(crate) body: Vec<u8>,
        /// Send `Content-Length`. Without it the body is delimited by
        /// closing the connection.
        pub(crate) length: bool,
        /// Send this much of the body, then go silent with the connection
        /// held open.
        pub(crate) stall_after: Option<usize>,
        /// State the whole body's length, send this much of it, then hang
        /// up: a connection dropped mid-body.
        pub(crate) drop_after: Option<usize>,
        /// More of the body, sent after `body` a piece at a time as this
        /// hands it over, until it answers `None`; the body is then
        /// delimited by closing the connection. A resource still being
        /// written, sent as it is.
        pub(crate) more: Option<Box<dyn FnMut() -> Option<Vec<u8>> + Send>>,
    }

    impl Response {
        pub(crate) fn ok(body: impl Into<Vec<u8>>) -> Self {
            Self::status(200, body)
        }

        pub(crate) fn status(status: u16, body: impl Into<Vec<u8>>) -> Self {
            Self {
                status,
                headers: Vec::new(),
                body: body.into(),
                length: true,
                stall_after: None,
                drop_after: None,
                more: None,
            }
        }

        #[cfg_attr(
            not(feature = "hls"),
            expect(dead_code, reason = "answered by HlsSrc's routes only")
        )]
        pub(crate) fn not_found() -> Self {
            Self::status(404, "not found")
        }

        pub(crate) fn header(mut self, name: &str, value: impl Into<String>) -> Self {
            self.headers.push((name.to_string(), value.into()));
            self
        }

        #[cfg_attr(
            not(feature = "hls"),
            expect(dead_code, reason = "used by HlsSrc's routes only")
        )]
        pub(crate) fn stalling_after(mut self, sent: usize) -> Self {
            self.stall_after = Some(sent);
            self
        }

        /// Hang up after `sent` bytes of a body whose whole length was
        /// stated ([`Response::drop_after`]).
        pub(crate) fn dropping_after(mut self, sent: usize) -> Self {
            self.drop_after = Some(sent);
            self
        }

        /// Follow the body with what `more` hands over, until it answers
        /// `None` ([`Response::more`]).
        #[cfg_attr(
            not(feature = "hls"),
            expect(dead_code, reason = "used by HlsSrc's routes only")
        )]
        pub(crate) fn followed_by(
            mut self,
            more: impl FnMut() -> Option<Vec<u8>> + Send + 'static,
        ) -> Self {
            self.length = false;
            self.more = Some(Box::new(more));
            self
        }
    }

    /// One resource at every path, with [`ServerOpts`]' failure modes.
    pub(crate) fn serve(body: Vec<u8>, opts: ServerOpts) -> TestServer {
        serve_with(move |request| {
            if opts.status != 200 {
                return Response::status(opts.status, "error");
            }
            let mut response = match (request.range_start, opts.support_range) {
                (Some(start), true) => {
                    // 206 with the requested suffix. An out-of-range start
                    // yields an empty body (tests seek-to-end).
                    let start = start.min(body.len() as u64) as usize;
                    let part = &body[start..];
                    let total = if opts.send_length {
                        body.len().to_string()
                    } else {
                        "*".to_string()
                    };
                    let range = format!(
                        "bytes {}-{}/{}",
                        start,
                        (start + part.len()).saturating_sub(1),
                        total
                    );
                    Response::status(206, part).header("Content-Range", range)
                }
                // Plain 200 from the start (Range absent or unsupported).
                _ => {
                    let mut response = Response::ok(body.clone());
                    if opts.advertise_accept_ranges {
                        response = response.header("Accept-Ranges", "bytes");
                    }
                    response.length = opts.send_length;
                    response
                }
            };
            response.stall_after = opts.stall_after;
            response
        })
    }

    /// A server whose every answer comes from `handler` — for tests that
    /// need more than one resource, or one that changes: a directory of
    /// segments, a playlist whose window slides.
    pub(crate) fn serve_with(
        handler: impl Fn(&Request) -> Response + Send + Sync + 'static,
    ) -> TestServer {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let server = TestServer {
            addr: listener.local_addr().unwrap(),
            requests: Arc::default(),
            connections: Arc::default(),
            bodies: Arc::default(),
        };
        let (requests, connections, bodies) = (
            server.requests.clone(),
            server.connections.clone(),
            server.bodies.clone(),
        );
        let handler: Arc<dyn Fn(&Request) -> Response + Send + Sync> = Arc::new(handler);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { break };
                connections.fetch_add(1, Ordering::SeqCst);
                let handler = handler.clone();
                let (requests, bodies) = (requests.clone(), bodies.clone());
                thread::spawn(move || connection(stream, &*handler, &requests, &bodies));
            }
        });
        server
    }

    /// Serve requests on one connection until the client goes away.
    fn connection(
        mut stream: TcpStream,
        handler: &(dyn Fn(&Request) -> Response + Send + Sync),
        requests: &AtomicU64,
        bodies: &Mutex<Vec<Vec<u8>>>,
    ) {
        loop {
            // Read the request head.
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") {
                match stream.read(&mut byte) {
                    Ok(1) => head.push(byte[0]),
                    // The client closed an idle connection: not a request.
                    _ => return,
                }
            }
            requests.fetch_add(1, Ordering::SeqCst);
            let head = String::from_utf8_lossy(&head).into_owned();
            let header = |wanted: &str| {
                head.lines().find_map(|l| {
                    let (name, value) = l.split_once(':')?;
                    name.eq_ignore_ascii_case(wanted)
                        .then(|| value.trim().to_string())
                })
            };
            let request = Request {
                path: head
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or_default()
                    .to_string(),
                range_start: header("range").and_then(|value| {
                    let spec = value.strip_prefix("bytes=")?;
                    spec.split_once('-')?.0.parse().ok()
                }),
                range_end: header("range").and_then(|value| {
                    let spec = value.strip_prefix("bytes=")?;
                    spec.split_once('-')?.1.parse().ok()
                }),
            };
            if let Some(len) = header("content-length").and_then(|v| v.parse::<usize>().ok())
                && len > 0
            {
                let mut sent = vec![0u8; len];
                if stream.read_exact(&mut sent).is_err() {
                    return;
                }
                bodies.lock().unwrap().push(sent);
            }

            let mut answer = handler(&request);
            let reason = match answer.status {
                200 => "OK",
                206 => "Partial Content",
                _ => "Error",
            };
            let mut response = Vec::new();
            write!(response, "HTTP/1.1 {} {reason}\r\n", answer.status).unwrap();
            for (name, value) in &answer.headers {
                write!(response, "{name}: {value}\r\n").unwrap();
            }
            if answer.length {
                write!(response, "Content-Length: {}\r\n", answer.body.len()).unwrap();
            } else {
                // Without a length the body is delimited by closing.
                write!(response, "Connection: close\r\n").unwrap();
            }
            write!(response, "\r\n").unwrap();

            if let Some(sent) = answer.stall_after {
                response.extend_from_slice(&answer.body[..sent.min(answer.body.len())]);
                let _ = stream.write_all(&response);
                let _ = stream.flush();
                // Say nothing more, and do not hang up: hold the connection
                // until the client gives up on it.
                let mut sink = [0u8; 64];
                while matches!(stream.read(&mut sink), Ok(n) if n > 0) {}
                return;
            }

            if let Some(sent) = answer.drop_after {
                response.extend_from_slice(&answer.body[..sent.min(answer.body.len())]);
                let _ = stream.write_all(&response);
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Both);
                return;
            }

            response.extend_from_slice(&answer.body);
            if stream.write_all(&response).is_err() {
                return;
            }
            if let Some(more) = &mut answer.more {
                let _ = stream.flush();
                while let Some(piece) = more() {
                    if stream
                        .write_all(&piece)
                        .and_then(|()| stream.flush())
                        .is_err()
                    {
                        return;
                    }
                }
            }
            if !answer.length {
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testserver::{Response, ServerOpts, TestServer, serve, serve_with};
    use super::*;

    fn body_of(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8).collect()
    }

    fn builder_for(server: &TestServer) -> HttpSrcBuilder {
        HttpSrc::builder(server.url())
            .with_chunk_size(64)
            .with_timeout(Duration::from_secs(5))
    }

    async fn open(server: &TestServer) -> HttpSrc {
        builder_for(server).open().await.expect("the source opens")
    }

    /// One `produce` that yields data; `None` at EOS.
    async fn next(src: &mut HttpSrc) -> Option<Buffer> {
        loop {
            let mut ctx = ProduceContext::without_buffer();
            match src.produce(&mut ctx).await.unwrap() {
                ProduceResult::OwnBuffer(buffer) => return Some(buffer),
                ProduceResult::Eos => return None,
                ProduceResult::WouldBlock => tokio::task::yield_now().await,
                other => panic!("unexpected produce result: {other:?}"),
            }
        }
    }

    /// Drain produce() to EOS, appending payloads.
    async fn drain(src: &mut HttpSrc, out: &mut Vec<u8>) {
        while let Some(buffer) = next(src).await {
            out.extend_from_slice(buffer.as_bytes());
        }
    }

    fn seek(src: &mut HttpSrc, seek: SeekEvent) -> EventResult {
        src.handle_upstream_event(&Event::Seek(seek))
    }

    /// `produce` until it fails, with nothing produced first.
    async fn produce_error(src: &mut HttpSrc) -> Error {
        loop {
            let mut ctx = ProduceContext::without_buffer();
            match src.produce(&mut ctx).await {
                Ok(ProduceResult::WouldBlock) => tokio::task::yield_now().await,
                Ok(other) => panic!("unexpected {other:?}"),
                Err(e) => return e,
            }
        }
    }

    #[tokio::test]
    async fn http_src_streams_body_to_eos() {
        let body = body_of(1000);
        let server = serve(body.clone(), ServerOpts::default());
        let mut src = open(&server).await;
        assert_eq!(src.status_code(), Some(206), "offset-0 Range honored");

        let mut out = Vec::new();
        drain(&mut src, &mut out).await;
        assert_eq!(out, body);
        assert_eq!(src.bytes_read(), 1000);
        assert_eq!(server.requests(), 1, "opening is the streaming request");
    }

    /// A body chunk larger than the slot is split; nothing is merged.
    #[tokio::test]
    async fn a_long_chunk_is_split_across_buffers() {
        let body = body_of(1000);
        let server = serve(body.clone(), ServerOpts::default());
        let mut src = open(&server).await;

        let mut out = Vec::new();
        let mut offsets = Vec::new();
        while let Some(buffer) = next(&mut src).await {
            assert!(
                buffer.len() <= 64,
                "a {}-byte buffer from 64-byte slots",
                buffer.len()
            );
            offsets.push(buffer.metadata().offset.unwrap());
            out.extend_from_slice(buffer.as_bytes());
        }
        assert_eq!(out, body);
        assert!(offsets.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(offsets[0], 0);
    }

    /// The bytes that have arrived leave at once. On a live stream the next
    /// one may be a long time coming, and these are already late.
    #[tokio::test]
    async fn a_short_chunk_is_emitted_without_waiting_for_more() {
        let server = serve(
            body_of(1000),
            ServerOpts {
                stall_after: Some(10),
                ..Default::default()
            },
        );
        let mut src = open(&server).await;
        let started = Instant::now();
        let first = next(&mut src).await.expect("the ten bytes that were sent");
        assert_eq!(first.as_bytes(), &body_of(10)[..]);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "waited {:?} for a slot's worth that was never coming",
            started.elapsed()
        );
        // And the silence after them is `WouldBlock`, not a parked worker.
        let mut ctx = ProduceContext::without_buffer();
        let started = Instant::now();
        assert!(matches!(
            src.produce(&mut ctx).await.unwrap(),
            ProduceResult::WouldBlock
        ));
        assert!(started.elapsed() < Duration::from_millis(500));
    }

    /// A body that goes quiet for longer than the timeout is an error — but
    /// only then, and only for being quiet.
    #[tokio::test]
    async fn a_body_that_goes_silent_times_out() {
        let server = serve(
            body_of(1000),
            ServerOpts {
                stall_after: Some(10),
                ..Default::default()
            },
        );
        let mut src = builder_for(&server)
            .with_timeout(Duration::from_millis(300))
            .open()
            .await
            .unwrap();
        assert!(next(&mut src).await.is_some());

        let started = Instant::now();
        let error = loop {
            let mut ctx = ProduceContext::without_buffer();
            match src.produce(&mut ctx).await {
                Ok(ProduceResult::WouldBlock) => {}
                Ok(other) => panic!("unexpected {other:?}"),
                Err(e) => break e.to_string(),
            }
            assert!(
                started.elapsed() < Duration::from_secs(5),
                "never timed out"
            );
        };
        assert!(error.contains("sent nothing"), "{error}");
        assert!(started.elapsed() >= Duration::from_millis(300));
    }

    #[tokio::test]
    async fn http_src_is_seekable_with_range_support() {
        let server = serve(body_of(100), ServerOpts::default());
        assert!(open(&server).await.is_seekable());

        // Accept-Ranges alone (200) also qualifies.
        let server = serve(
            body_of(100),
            ServerOpts {
                support_range: false,
                advertise_accept_ranges: true,
                ..Default::default()
            },
        );
        assert!(open(&server).await.is_seekable());
    }

    #[tokio::test]
    async fn http_src_not_seekable_when_ranges_ignored() {
        let server = serve(
            body_of(100),
            ServerOpts {
                support_range: false,
                advertise_accept_ranges: false,
                ..Default::default()
            },
        );
        let mut src = open(&server).await;
        assert!(!src.is_seekable());

        // ...and a seek against it is refused.
        let result = seek(&mut src, SeekEvent::new_bytes(10));
        assert!(matches!(result, EventResult::Error));
    }

    #[tokio::test]
    async fn http_src_query_duration_reports_length() {
        let server = serve(body_of(1234), ServerOpts::default());
        let src = open(&server).await;
        let q = src.query_duration().unwrap();
        assert_eq!(q.format, SegmentFormat::Bytes);
        assert_eq!(q.duration, Some(1234));

        // Unknown when the server sends no length.
        let server = serve(
            body_of(100),
            ServerOpts {
                support_range: false,
                advertise_accept_ranges: true,
                send_length: false,
                ..Default::default()
            },
        );
        let mut src = open(&server).await;
        assert_eq!(src.query_duration().unwrap().duration, None);
        // The body still arrives whole, delimited by the close.
        let mut out = Vec::new();
        drain(&mut src, &mut out).await;
        assert_eq!(out, body_of(100));
    }

    #[tokio::test]
    async fn http_src_seek_set_resumes_at_offset() {
        let body = body_of(1000);
        let server = serve(body.clone(), ServerOpts::default());
        let mut src = open(&server).await;

        // Read one chunk from the head first.
        let first = next(&mut src).await.expect("data");
        assert_eq!(first.as_bytes(), &body[..64]);
        assert_eq!(
            first.metadata().offset,
            Some(0),
            "buffers carry their absolute stream offset (#164)"
        );

        let result = seek(&mut src, SeekEvent::new_bytes(700));
        assert!(matches!(
            result,
            EventResult::Handled {
                position: Some(700)
            }
        ));
        assert_eq!(src.query_position().unwrap().position, Some(700));

        // The first post-seek buffer is stamped with the seek target.
        let resumed = next(&mut src).await.expect("post-seek data");
        assert_eq!(resumed.metadata().offset, Some(700), "post-seek offset");
        assert_eq!(resumed.as_bytes(), &body[700..764]);

        let mut out = Vec::new();
        drain(&mut src, &mut out).await;
        assert_eq!(
            out,
            &body[764..],
            "stream continues after the stamped chunk"
        );
        assert_eq!(src.bytes_read(), 1000);
        assert_eq!(server.requests(), 2, "one to open, one for the seek");
    }

    /// Seeks are free until something is read: ten of them cost one request.
    #[tokio::test]
    async fn a_storm_of_seeks_is_one_request() {
        let body = body_of(1000);
        let server = serve(body.clone(), ServerOpts::default());
        let mut src = open(&server).await;
        for target in (100..=1000).step_by(100) {
            seek(&mut src, SeekEvent::new_bytes(target / 2));
        }
        let mut out = Vec::new();
        drain(&mut src, &mut out).await;
        assert_eq!(out, &body[500..]);
        assert_eq!(server.requests(), 2);
    }

    #[tokio::test]
    async fn http_src_seek_current_and_end() {
        let body = body_of(500);
        let server = serve(body.clone(), ServerOpts::default());
        let mut src = open(&server).await;

        // Current-relative from a known position.
        assert!(next(&mut src).await.is_some());
        let current = SeekEvent::new(
            SegmentFormat::Bytes,
            crate::event::SeekPosition::current(100),
        );
        assert!(
            matches!(
                seek(&mut src, current),
                EventResult::Handled {
                    position: Some(164)
                }
            ),
            "64 read + 100 forward"
        );

        // End-relative needs the total.
        let end = SeekEvent::new(SegmentFormat::Bytes, crate::event::SeekPosition::end(-100));
        assert!(matches!(
            seek(&mut src, end),
            EventResult::Handled {
                position: Some(400)
            }
        ));
        let mut out = Vec::new();
        drain(&mut src, &mut out).await;
        assert_eq!(out, &body[400..]);

        // Past-the-end clamps and the next produce is a clean EOS — with no
        // request made to find that out.
        let requests = server.requests();
        assert!(matches!(
            seek(&mut src, SeekEvent::new_bytes(9_999)),
            EventResult::Handled {
                position: Some(500)
            }
        ));
        let mut out = Vec::new();
        drain(&mut src, &mut out).await;
        assert!(out.is_empty());
        assert_eq!(server.requests(), requests);

        // End-relative against an unknown total errors.
        let server = serve(
            body_of(100),
            ServerOpts {
                support_range: false,
                advertise_accept_ranges: true,
                send_length: false,
                ..Default::default()
            },
        );
        let mut src = open(&server).await;
        let end = SeekEvent::new(SegmentFormat::Bytes, crate::event::SeekPosition::end(-10));
        assert!(matches!(seek(&mut src, end), EventResult::Error));
    }

    #[tokio::test]
    async fn http_src_errors_when_server_ignores_range_after_seek() {
        // Server advertises Accept-Ranges (so the seek is accepted) but
        // answers every request with 200 — the post-seek produce must fail
        // loudly instead of silently restarting from byte 0.
        let server = serve(
            body_of(300),
            ServerOpts {
                support_range: false,
                advertise_accept_ranges: true,
                ..Default::default()
            },
        );
        let mut src = open(&server).await;
        assert!(src.is_seekable(), "server lies about ranges");

        assert!(matches!(
            seek(&mut src, SeekEvent::new_bytes(100)),
            EventResult::Handled {
                position: Some(100)
            }
        ));
        let err = produce_error(&mut src).await;
        assert!(
            err.to_string().contains("ignored Range"),
            "unexpected error: {err}"
        );
    }

    /// A server may answer a range request with fewer bytes than were asked
    /// for (#579). The stream asks for the rest from where each answer
    /// stopped; it used to take the first short answer for the end of the
    /// resource. An answer with nothing in it is an error, not a loop.
    #[tokio::test]
    async fn a_shorter_range_than_asked_for_is_continued() {
        let body = body_of(300);
        let served = body.clone();
        // At most 100 bytes an answer, and nothing past byte 200, while
        // every answer claims 300.
        let server = serve_with(move |request| {
            let start = request.range_start.unwrap_or(0).min(200) as usize;
            let part = served[start..(start + 100).min(200)].to_vec();
            let end = (start + part.len()).saturating_sub(1);
            Response::status(206, part).header("Content-Range", format!("bytes {start}-{end}/300"))
        });
        let mut src = open(&server).await;
        let mut out = Vec::new();
        let err = loop {
            let mut ctx = ProduceContext::without_buffer();
            match src.produce(&mut ctx).await {
                Ok(ProduceResult::OwnBuffer(buffer)) => out.extend_from_slice(buffer.as_bytes()),
                Ok(ProduceResult::WouldBlock) => tokio::task::yield_now().await,
                Ok(other) => panic!("unexpected {other:?} after {} bytes", out.len()),
                Err(e) => break e,
            }
        };
        assert_eq!(out, body[..200], "both answers read, in order");
        assert!(err.to_string().contains("byte 200 of 300"), "{err}");
        assert_eq!(server.requests(), 3);
    }

    /// A connection dropped mid-body is continued from where it broke off
    /// (#579, before review): the client reports it as an error, not an
    /// end, and the run used to end with it.
    #[tokio::test]
    async fn a_dropped_connection_is_continued() {
        let body = body_of(300);
        let served = body.clone();
        let server = serve_with(move |request| {
            let start = request.range_start.unwrap_or(0) as usize;
            let answer = Response::status(206, served[start..].to_vec())
                .header("Content-Range", format!("bytes {start}-299/300"));
            if start == 0 {
                answer.dropping_after(120)
            } else {
                answer
            }
        });
        let mut src = open(&server).await;
        let mut out = Vec::new();
        loop {
            let mut ctx = ProduceContext::without_buffer();
            match src.produce(&mut ctx).await.expect("continued, not ended") {
                ProduceResult::OwnBuffer(buffer) => out.extend_from_slice(buffer.as_bytes()),
                ProduceResult::WouldBlock => tokio::task::yield_now().await,
                ProduceResult::Eos => break,
                other => panic!("unexpected {other:?} after {} bytes", out.len()),
            }
        }
        assert_eq!(out, body);
        assert_eq!(server.requests(), 2);
    }

    /// The rest of a response must come from the same resource (#579,
    /// before review): a total that changed is another version, and its
    /// bytes would have been joined to the first one's.
    #[tokio::test]
    async fn a_resource_that_changes_size_is_not_joined() {
        let body = body_of(400);
        let served = body.clone();
        let server = serve_with(move |request| {
            let start = request.range_start.unwrap_or(0) as usize;
            if start == 0 {
                // A shorter range than asked for, of a 300-byte resource.
                Response::status(206, served[..100].to_vec())
                    .header("Content-Range", "bytes 0-99/300")
            } else {
                Response::status(206, served[start..].to_vec())
                    .header("Content-Range", format!("bytes {start}-399/400"))
            }
        });
        let mut src = open(&server).await;
        let mut out = Vec::new();
        let err = loop {
            let mut ctx = ProduceContext::without_buffer();
            match src.produce(&mut ctx).await {
                Ok(ProduceResult::OwnBuffer(buffer)) => out.extend_from_slice(buffer.as_bytes()),
                Ok(ProduceResult::WouldBlock) => tokio::task::yield_now().await,
                Ok(other) => panic!("unexpected {other:?} after {} bytes", out.len()),
                Err(e) => break e,
            }
        };
        assert_eq!(out, body[..100]);
        assert!(err.to_string().contains("changed size"), "{err}");
        // Read again, the new version is refused again (review 1022): the
        // refusal took `continuing` and kept the new total, so the retry
        // joined its bytes on.
        let mut ctx = ProduceContext::without_buffer();
        match src.produce(&mut ctx).await {
            Err(again) => assert!(again.to_string().contains("changed size"), "{again}"),
            Ok(other) => panic!("the retry was accepted: {other:?}"),
        }
    }

    /// A 206 whose bytes start somewhere other than where they were asked
    /// for is refused (#579). Taken as asked, the stream was shifted.
    #[tokio::test]
    async fn a_range_that_starts_elsewhere_is_refused() {
        let body = body_of(300);
        let served = body.clone();
        // Always the whole resource, as a 206.
        let server = serve_with(move |_| {
            Response::status(206, served.clone()).header("Content-Range", "bytes 0-299/300")
        });
        let mut src = open(&server).await;
        assert!(matches!(
            seek(&mut src, SeekEvent::new_bytes(100)),
            EventResult::Handled { .. }
        ));
        let err = produce_error(&mut src).await;
        assert!(err.to_string().contains("bytes from 0"), "{err}");
    }

    /// A 206 that does not say where its bytes start is refused past the
    /// first byte (#670). Every request asks for one range, and RFC 9110
    /// has a 206 for one range say which bytes it carries. Taken for the
    /// bytes asked for, an answer with no readable `Content-Range` shifted
    /// the stream as silently as one that starts elsewhere.
    #[tokio::test]
    async fn a_range_without_a_readable_start_is_refused() {
        for unreadable in [None, Some("garbage"), Some("bytes */300")] {
            let served = body_of(300);
            // A proper answer from the first byte, so the source is
            // seekable; past it, the whole resource as a 206 whose start
            // cannot be read.
            let server = serve_with(move |request| match request.range_start {
                None | Some(0) => {
                    Response::status(206, served.clone()).header("Content-Range", "bytes 0-299/300")
                }
                Some(_) => match unreadable {
                    Some(value) => {
                        Response::status(206, served.clone()).header("Content-Range", value)
                    }
                    None => Response::status(206, served.clone()),
                },
            });
            let mut src = open(&server).await;
            assert!(matches!(
                seek(&mut src, SeekEvent::new_bytes(100)),
                EventResult::Handled { .. }
            ));
            let err = produce_error(&mut src).await.to_string();
            assert!(
                err.contains("byte 100") && err.contains("does not say where"),
                "{unreadable:?}: {err}"
            );
            // Read again, it is refused again: the refusal left the stream
            // where it was (review 1022).
            let again = produce_error(&mut src).await.to_string();
            assert!(
                again.contains("does not say where"),
                "{unreadable:?}: {again}"
            );
        }
    }

    /// The rest of a short answer must say where it starts too (#670). It
    /// was refused already, but as a resource that changed size, which it
    /// had not.
    #[tokio::test]
    async fn a_continuation_without_a_readable_start_is_refused() {
        let body = body_of(300);
        let served = body.clone();
        let server = serve_with(move |request| match request.range_start {
            None | Some(0) => Response::status(206, served[..100].to_vec())
                .header("Content-Range", "bytes 0-99/300"),
            Some(start) => Response::status(206, served[start as usize..].to_vec()),
        });
        let mut src = open(&server).await;
        let mut out = Vec::new();
        let err = loop {
            let mut ctx = ProduceContext::without_buffer();
            match src.produce(&mut ctx).await {
                Ok(ProduceResult::OwnBuffer(buffer)) => out.extend_from_slice(buffer.as_bytes()),
                Ok(ProduceResult::WouldBlock) => tokio::task::yield_now().await,
                Ok(other) => panic!("unexpected {other:?} after {} bytes", out.len()),
                Err(e) => break e.to_string(),
            }
        };
        assert_eq!(out, body[..100]);
        assert!(
            err.contains("byte 100") && err.contains("does not say where"),
            "{err}"
        );
    }

    /// From the first byte, the body of a 206 that does not say where it
    /// starts is read as a 200's is there (#670): those are the bytes a 200
    /// carries, and a server that leaves out the header can still be
    /// played. It is no offer of ranges, though: the answer to every seek
    /// would be refused, so the seek is, up front.
    #[tokio::test]
    async fn a_first_answer_without_a_readable_start_is_read_but_not_seekable() {
        // Not with `Accept-Ranges: bytes` either (review 1109): it is the
        // answers that cannot be placed.
        let advertised =
            serve_with(|_| Response::status(206, body_of(300)).header("Accept-Ranges", "bytes"));
        assert!(!open(&advertised).await.is_seekable());

        let body = body_of(300);
        let served = body.clone();
        let server = serve_with(move |_| Response::status(206, served.clone()));
        let mut src = open(&server).await;
        assert!(!src.is_seekable());
        assert!(matches!(
            seek(&mut src, SeekEvent::new_bytes(100)),
            EventResult::Error
        ));
        let mut out = Vec::new();
        drain(&mut src, &mut out).await;
        assert_eq!(out, body);
    }

    /// A 404 page must never stream as data. The blocking client this
    /// replaced made that its default; here it is `HttpRequest::send`'s.
    #[tokio::test]
    async fn http_src_non_2xx_is_an_error() {
        let server = serve(
            body_of(100),
            ServerOpts {
                status: 404,
                ..Default::default()
            },
        );
        let error = builder_for(&server)
            .open()
            .await
            .err()
            .expect("a 404 is not a source")
            .to_string();
        assert!(error.contains("404"), "{error}");
    }

    /// An unreachable server is an error from `open`, promptly — not a
    /// pipeline that starts and then cannot produce.
    #[tokio::test]
    async fn an_unreachable_server_fails_to_open() {
        // Bound, then dropped: nothing is listening there now.
        let addr = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        let started = Instant::now();
        let result = HttpSrc::builder(format!("http://{addr}/data"))
            .with_timeout(Duration::from_secs(5))
            .open()
            .await;
        assert!(result.is_err());
        assert!(started.elapsed() < Duration::from_secs(4));
    }

    #[test]
    fn parse_content_range_total_cases() {
        assert_eq!(parse_content_range_total("bytes 100-199/1000"), Some(1000));
        assert_eq!(parse_content_range_total("bytes 0-0/1"), Some(1));
        assert_eq!(parse_content_range_total("bytes 0-99/*"), None);
        assert_eq!(parse_content_range_total("garbage"), None);
        assert_eq!(parse_content_range_start("bytes 100-199/1000"), Some(100));
        assert_eq!(parse_content_range_start("Bytes 100-199/1000"), Some(100));
        assert_eq!(parse_content_range_start("bytes 0-0/1"), Some(0));
        assert_eq!(parse_content_range_start("bytes */1000"), None);
        assert_eq!(parse_content_range_start("garbage"), None);
    }

    /// The one rule a 206 is held to (#753), `HttpStream`'s and `HlsSrc`'s
    /// alike: it starts where it was asked to and says so, or, from byte
    /// zero only, says nothing.
    #[test]
    fn partial_start_cases() {
        let refused = |status, content_range, requested| {
            partial_start(status, content_range, requested)
                .expect_err("refused")
                .to_string()
        };
        // Not a 206: nothing to hold to.
        assert_eq!(partial_start(200, None, 100).unwrap(), None);
        assert_eq!(partial_start(200, Some("bytes 0-9/10"), 100).unwrap(), None);
        // Where it was asked to.
        let at = partial_start(206, Some("bytes 100-199/1000"), 100);
        assert_eq!(at.unwrap(), Some(100));
        assert_eq!(partial_start(206, Some("bytes 0-9/*"), 0).unwrap(), Some(0));
        // Elsewhere, from byte zero as from anywhere.
        let elsewhere = refused(206, Some("bytes 0-999/1000"), 100);
        assert!(
            elsewhere.contains("byte 100 with the bytes from 0"),
            "{elsewhere}"
        );
        let elsewhere = refused(206, Some("bytes 100-199/1000"), 0);
        assert!(
            elsewhere.contains("byte 0 with the bytes from 100"),
            "{elsewhere}"
        );
        // Saying nothing: read as asked from byte zero, refused past it.
        assert_eq!(partial_start(206, None, 0).unwrap(), None);
        assert_eq!(partial_start(206, Some("bytes */1000"), 0).unwrap(), None);
        for (content_range, said) in [
            (None, "(no Content-Range)"),
            (Some("garbage"), "(Content-Range: garbage)"),
            (Some("bytes */1000"), "(Content-Range: bytes */1000)"),
        ] {
            let unsaid = refused(206, content_range, 48);
            assert!(
                unsaid.contains("byte 48") && unsaid.contains("does not say where"),
                "{unsaid}"
            );
            assert!(unsaid.contains(said), "{unsaid}");
        }
    }

    /// A name is built from characters, and without the query: the old
    /// `&url[..30]` panicked on a multi-byte character at byte 30, and put a
    /// signed URL's token in every log line that named the element.
    #[test]
    fn an_element_name_is_safe_to_build_and_to_log() {
        let name = name_from_url(
            "httpsrc",
            "http://example.com/ünïcödé/ünïcödé/ünïcödéünïcödé.ts?token=secret",
        );
        assert!(name.starts_with("httpsrc-http://example.com/.../ünïcödé"));
        assert!(!name.contains("secret"));
        assert_eq!(name.chars().count(), "httpsrc-".len() + 30);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn http_src_seeks_at_runtime() {
        use crate::elements::{AppSink, Pulled};
        use crate::pipeline::bus::MessageKind;
        use crate::pipeline::{Executor, LinkPolicy, Pipeline};

        let body = body_of(4096);
        let server = serve(body.clone(), ServerOpts::default());
        let src = builder_for(&server)
            .with_chunk_size(256)
            .open()
            .await
            .unwrap();

        let mut pipeline = Pipeline::new();
        let sink = AppSink::with_max_buffers(2);
        let sink_handle = sink.handle();
        let s = pipeline.add_async_source("httpsrc", src);
        let k = pipeline.add_async_sink("appsink", sink);
        // Tight link capacity: backpressure parks the source mid-stream, so
        // the seek deterministically lands before EOS.
        pipeline
            .link_pads_full(s, "src", k, "sink", LinkPolicy::Block, Some(2))
            .unwrap();

        // `start` is synchronous and asks the source whether it can seek and
        // how long it is. Both are answered from what `open` already learned:
        // no request is made on this thread.
        let before = server.requests();
        let executor = Executor::new();
        let mut handle = executor.start(&mut pipeline).unwrap();
        assert_eq!(server.requests(), before, "start made a request");
        let mut bus = handle.take_bus().unwrap();
        assert!(handle.seekable());
        assert_eq!(handle.query_duration().unwrap().duration, Some(4096));

        // Pull a couple of chunks, then seek.
        for _ in 0..2 {
            assert!(matches!(sink_handle.pull_buffer().await, Pulled::Buffer(_)));
        }
        assert!(handle.seek_bytes(3000).await);

        // Everything after the seek point: the tail of the collected stream
        // must be exactly body[3000..].
        let mut collected = Vec::new();
        while let Pulled::Buffer(b) = sink_handle.pull_buffer().await {
            collected.extend_from_slice(b.as_bytes());
        }
        handle.wait().await.unwrap();
        assert!(
            collected.ends_with(&body[3000..]),
            "stream did not resume at the seek offset"
        );

        let mut seek_done = None;
        while let Some(msg) = bus.poll() {
            if let MessageKind::SeekDone {
                format, position, ..
            } = msg.kind
            {
                seek_done = Some((format, position));
            }
        }
        assert_eq!(
            seek_done,
            Some((SegmentFormat::Bytes, Some(3000))),
            "SeekDone carries the byte landing"
        );
    }

    /// The point of the whole change. The server has answered, sent the
    /// start of the body, and gone silent — connection open, nothing coming.
    /// A blocking read sat there for the 30 s timeout with a runtime worker
    /// parked under it, and `stop()` waited with it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stop_does_not_wait_for_a_silent_server() {
        use crate::elements::NullSink;
        use crate::pipeline::{Executor, Pipeline};

        let server = serve(
            body_of(1 << 20),
            ServerOpts {
                stall_after: Some(4096),
                ..Default::default()
            },
        );
        let src = HttpSrc::builder(server.url())
            .with_timeout(Duration::from_secs(30))
            .open()
            .await
            .unwrap();

        let mut pipeline = Pipeline::new();
        let s = pipeline.add_async_source("httpsrc", src);
        let k = pipeline.add_sink("sink", NullSink::new());
        pipeline.link(s, k).unwrap();
        let handle = Executor::new().start(&mut pipeline).unwrap();
        let stopper = handle.stopper();

        // Long enough for the 4 KiB to have gone through and the source to
        // be waiting on the silence.
        tokio::time::sleep(Duration::from_millis(300)).await;
        let started = Instant::now();
        stopper.stop();
        tokio::time::timeout(Duration::from_secs(5), handle.wait())
            .await
            .expect("stop() must not wait out the server")
            .expect("a stopped pipeline ends cleanly");
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "stop took {:?}",
            started.elapsed()
        );
    }

    /// Two sources given one client reuse its connection: two requests, one
    /// TCP connection.
    #[tokio::test]
    async fn sources_sharing_a_client_share_a_connection() {
        let body = body_of(500);
        let server = serve(body.clone(), ServerOpts::default());
        let client = HttpClient::new().unwrap();

        for _ in 0..2 {
            let mut src = builder_for(&server)
                .with_client(client.clone())
                .open()
                .await
                .unwrap();
            let mut out = Vec::new();
            drain(&mut src, &mut out).await;
            assert_eq!(out, body);
        }
        assert_eq!(server.requests(), 2);
        assert_eq!(
            server.connections(),
            1,
            "the second request reused the first's"
        );

        // A client of its own is a pool of its own.
        let mut src = builder_for(&server)
            .with_client(HttpClient::new().unwrap())
            .open()
            .await
            .unwrap();
        drain(&mut src, &mut Vec::new()).await;
        assert_eq!(server.connections(), 2);
    }

    fn payload(bytes: &[u8]) -> Buffer {
        let arena = crate::memory::SharedArena::new(256, 4).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..bytes.len()].copy_from_slice(bytes);
        Buffer::new(MemoryHandle::with_len(slot, bytes.len()), Metadata::new())
    }

    /// One request per buffer, each body exactly the buffer.
    #[tokio::test]
    async fn http_sink_sends_each_buffer_as_a_request() {
        let server = serve(Vec::new(), ServerOpts::default());
        let mut sink = HttpSink::new(server.url(), HttpMethod::Post)
            .unwrap()
            .with_content_type("application/x-test")
            .with_timeout(Duration::from_secs(5));

        for body in [&b"first"[..], b"second buffer"] {
            let buffer = payload(body);
            sink.consume(&ConsumeContext::new(&buffer)).await.unwrap();
        }
        assert_eq!(sink.requests_sent(), 2);
        assert_eq!(sink.bytes_written(), 18);
        assert_eq!(sink.last_status(), Some(200));
        assert_eq!(
            *server.bodies.lock().unwrap(),
            [b"first".to_vec(), b"second buffer".to_vec()]
        );
    }

    /// The request body is the buffer's own memory, lent to the client
    /// (#381) — and given back by the time the request is answered: from an
    /// arena of one slot, the next buffer can only be made if it was.
    #[tokio::test]
    async fn http_sink_lends_the_slot_for_the_request_and_no_longer() {
        let server = serve(Vec::new(), ServerOpts::default());
        let mut sink = HttpSink::new(server.url(), HttpMethod::Post).unwrap();
        let arena = crate::memory::SharedArena::new(256 * 1024, 1).unwrap();

        let mut sent = Vec::new();
        for n in 0..4u8 {
            let body: Vec<u8> = (0..200_000u32).map(|i| (i as u8).wrapping_add(n)).collect();
            let mut slot = arena.acquire().expect("the slot came back");
            // Not at the front of the slot: a buffer is where its handle
            // says, and so is what is lent of it.
            slot.data_mut()[7..7 + body.len()].copy_from_slice(&body);
            let whole = Buffer::new(
                MemoryHandle::with_len(slot, 7 + body.len()),
                Metadata::new(),
            );
            let buffer = whole.slice(7, body.len());
            drop(whole);
            sink.consume(&ConsumeContext::new(&buffer)).await.unwrap();
            drop(buffer);
            arena.reclaim();
            sent.push(body);
        }
        assert_eq!(*server.bodies.lock().unwrap(), sent);
    }

    /// A server that refuses the upload ends the run; it is not counted as
    /// sent.
    #[tokio::test]
    async fn http_sink_fails_on_a_refusal() {
        let server = serve(
            Vec::new(),
            ServerOpts {
                status: 500,
                ..Default::default()
            },
        );
        let mut sink = HttpSink::new(server.url(), HttpMethod::Put).unwrap();
        let buffer = payload(b"data");
        let error = sink
            .consume(&ConsumeContext::new(&buffer))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("500"), "{error}");
        assert_eq!(sink.requests_sent(), 0);
    }

    #[test]
    fn test_http_sink_creation() {
        let sink = HttpSink::new("https://example.com/upload", HttpMethod::Post).unwrap();
        assert_eq!(sink.url(), "https://example.com/upload");
        assert_eq!(sink.method(), HttpMethod::Post);
        assert_eq!(sink.name(), "httpsink-https://example.com/...");
        let sink = sink.with_name("uploader");
        assert_eq!(sink.name(), "uploader");
    }

    #[test]
    fn test_http_method_as_str() {
        assert_eq!(HttpMethod::Post.as_str(), "POST");
        assert_eq!(HttpMethod::Put.as_str(), "PUT");
        assert_eq!(HttpMethod::Patch.as_str(), "PATCH");
    }
}
