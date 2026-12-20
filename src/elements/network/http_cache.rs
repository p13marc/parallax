//! HTTP source with a local sparse cache — serve-from-disk seeks (#188).
//!
//! [`HttpCacheSrc`] fuses [`HttpSrc`](super::HttpSrc)'s ranged download with
//! download-mode `Queue2`'s sparse-cache bookkeeping into one **seekable
//! source**: everything downloaded is written through to a sparse cache file
//! at true stream offsets, and a seek into an already-downloaded span is
//! answered **from disk** — no reconnect, no re-download. This is the half
//! `Queue2` structurally cannot do (a transform cannot emit without input;
//! its backward seeks go `NotHandled` to the source and re-download).
//!
//! Semantics:
//! - Forward/hole seeks move the download cursor: the reader is dropped and
//!   the next `produce` reconnects with `Range: bytes=target-` (lazy, so a
//!   scrub storm coalesces into one connection — same as `HttpSrc`).
//! - Seeks into a downloaded span move the read cursor only; when the span
//!   runs out, the network resumes from there.
//! - Buffers are stamped with `Metadata.offset` (true stream offsets), and
//!   throttled [`MessageKind::DownloadProgress`] messages report the span
//!   map; a [`Queue2RangesHandle`] (via
//!   [`Controllable`](crate::control::Controllable), cloned before start)
//!   offers the same poll-anytime.
//! - Against a server that offers no ranges (a `200` without
//!   `Accept-Ranges: bytes`, or a `206` that does not say where its bytes
//!   start) the source is **not seekable**, so, when no other source in
//!   the pipeline is, [`PipelineHandle::seek`] dispatches nothing, even for
//!   a cached target (#754). A seek into the cache is served all the same
//!   when sent with [`PipelineHandle::send_event_upstream`] (the
//!   [`Queue2RangesHandle`] says what is cached); one outside it is
//!   refused, with a bus warning, and the stream plays on.
//!
//! The cache is an **unlinked** temp file by default (the kernel reclaims it
//! when the element drops — Linux-only crate); [`with_cache_file`] names a
//! visible path instead (always truncated at construction: a cache that
//! outlives a run would need URL/validator checks nothing implements).
//!
//! [`with_cache_file`]: HttpCacheSrcBuilder::with_cache_file
//! [`PipelineHandle::seek`]: crate::pipeline::PipelineHandle::seek
//! [`PipelineHandle::send_event_upstream`]: crate::pipeline::PipelineHandle::send_event_upstream
//! [`MessageKind::DownloadProgress`]: crate::pipeline::bus::MessageKind::DownloadProgress

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use super::http::{DEFAULT_TIMEOUT, HttpStream, Read, name_from_url, seek_target};
use super::http_client::HttpClient;
use crate::buffer::{Buffer, MemoryHandle};
use crate::element::{AsyncSource, ProduceContext, ProduceResult};
use crate::elements::flow::{Queue2RangesHandle, RangesShared};
use crate::error::{Error, Result};
use crate::event::{Event, EventResult, SeekEvent, SegmentFormat};
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::Metadata;
use crate::pipeline::seek::{DurationQuery, PositionQuery};

/// Progress posts are throttled to this interval.
const PROGRESS_INTERVAL: Duration = Duration::from_millis(500);

/// A seekable HTTP source with a sparse on-disk cache (#188).
///
/// See this module's docs for the serve-from-disk contract. Like
/// [`HttpSrc`](super::HttpSrc) it is an [`AsyncSource`] built by an async
/// `open` that issues the first request (#341):
///
/// ```rust,ignore
/// let src = HttpCacheSrc::builder("https://example.com/film.mkv")
///     .open()
///     .await?;
/// let progress = src.control();           // before the pipeline takes it
/// pipeline.add_async_source("http", src);
/// ```
pub struct HttpCacheSrc {
    name: String,
    chunk_size: usize,
    /// The download: positioned wherever the network last read to, which is
    /// the cursor only while the cursor is past everything cached.
    stream: HttpStream,
    /// Sparse cache, written at true stream offsets (`write_at`); holes are
    /// honest — `ranges` is the truth about what is local.
    cache: File,
    /// Downloaded-span map shared with [`Queue2RangesHandle`]s.
    ranges: Arc<RangesShared>,
    /// Stream offset of the next byte to emit.
    cursor: u64,
    sequence: u64,
    output: OutputArena,
    last_progress: Option<Instant>,
}

/// Options for an [`HttpCacheSrc`]; [`open`](Self::open) issues the request.
#[derive(Debug, Clone)]
pub struct HttpCacheSrcBuilder {
    url: String,
    name: Option<String>,
    chunk_size: usize,
    timeout: Option<Duration>,
    headers: Vec<(String, String)>,
    client: Option<HttpClient>,
    cache_file: Option<std::path::PathBuf>,
}

impl HttpCacheSrcBuilder {
    /// Use a named cache file instead of an unlinked temp file. Created (or
    /// truncated) at the given path and left on disk when the element drops.
    pub fn with_cache_file(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.cache_file = Some(path.into());
        self
    }

    /// Set the download/read chunk size. Default: 64 KiB.
    pub fn with_chunk_size(mut self, size: usize) -> Self {
        self.chunk_size = size.max(1);
        self
    }

    /// How long to wait for response headers, and how long the body may go
    /// quiet. Default: 30 s; `None` waits forever. Not a limit on the
    /// download.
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

    /// Create the cache file, issue the `GET` and wait for its headers.
    pub async fn open(self) -> Result<HttpCacheSrc> {
        let cache = match &self.cache_file {
            Some(path) => File::options()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(path)
                .map_err(Error::Io)?,
            None => scratch_file()?,
        };
        let client = match self.client {
            Some(client) => client,
            None => HttpClient::shared()?,
        };
        let name = self
            .name
            .unwrap_or_else(|| name_from_url("httpcachesrc", &self.url));
        let stream = HttpStream::open(client, self.url, self.headers, self.timeout).await?;
        let ranges = Arc::new(RangesShared::default());
        if let Some(total) = stream.total_len {
            ranges.total.store(total, Ordering::Relaxed);
        }
        Ok(HttpCacheSrc {
            name,
            chunk_size: self.chunk_size,
            stream,
            cache,
            ranges,
            cursor: 0,
            sequence: 0,
            output: OutputArena::new(defaults::SOURCE_SLOT_COUNT),
            last_progress: None,
        })
    }
}

impl HttpCacheSrc {
    /// Start configuring a cache-backed source for `url`.
    pub fn builder(url: impl Into<String>) -> HttpCacheSrcBuilder {
        HttpCacheSrcBuilder {
            url: url.into(),
            name: None,
            chunk_size: 64 * 1024,
            timeout: Some(DEFAULT_TIMEOUT),
            headers: Vec::new(),
            client: None,
            cache_file: None,
        }
    }

    /// Open `url` with the default options, over an unlinked temp file.
    pub async fn open(url: impl Into<String>) -> Result<Self> {
        Self::builder(url).open().await
    }

    /// The URL this source downloads.
    pub fn url(&self) -> &str {
        self.stream.url()
    }

    /// Emit `n` bytes from `slot` as the buffer at the current cursor.
    fn emit(&mut self, slot: crate::memory::SharedSlotRef, n: usize) -> ProduceResult {
        let offset = self.cursor;
        self.cursor += n as u64;
        let seq = self.sequence;
        self.sequence += 1;
        let mut metadata = Metadata::from_sequence(seq);
        metadata.offset = Some(offset);
        ProduceResult::OwnBuffer(Buffer::new(MemoryHandle::with_len(slot, n), metadata))
    }

    /// Post a throttled `DownloadProgress`.
    fn post_progress(&mut self, ctx: &ProduceContext) {
        let due = self
            .last_progress
            .is_none_or(|t| t.elapsed() >= PROGRESS_INTERVAL);
        if !due {
            return;
        }
        self.last_progress = Some(Instant::now());
        let ranges = self.ranges.ranges.lock().unwrap().as_slice().to_vec();
        ctx.post_message(crate::pipeline::bus::MessageKind::DownloadProgress {
            ranges,
            total: match self.ranges.total.load(Ordering::Relaxed) {
                0 => None,
                n => Some(n),
            },
            write_pos: self.ranges.write_pos.load(Ordering::Relaxed),
        });
    }

    /// Handle a byte seek. The whole point of this element: a target inside
    /// a downloaded span moves the read cursor and touches no connection at
    /// all; anything else moves the download cursor with a lazy reconnect.
    fn handle_seek(&mut self, seek: &SeekEvent) -> EventResult {
        if seek.format != SegmentFormat::Bytes {
            return EventResult::NotHandled;
        }
        let target = match seek_target(seek, self.cursor, self.stream.total_len) {
            Ok(target) => target,
            Err(answer) => return answer,
        };

        // Outside the cache the server must honor Range requests; inside,
        // it does not matter what the server can do.
        let cached = self.ranges.ranges.lock().unwrap().contains(target);
        if !cached && !self.stream.seekable && target != 0 {
            tracing::warn!(
                "httpcachesrc: server does not accept byte ranges and byte {target} \
                 is not cached; seek refused"
            );
            return EventResult::Error;
        }

        // The download is repositioned lazily: produce() moves it only when
        // the network is actually needed and it is not already there, so a
        // scrub storm coalesces and a cached backward seek never disturbs a
        // running download more than necessary.
        self.cursor = target;
        EventResult::handled_at(target as i64)
    }
}

/// An unlinked temp file: reachable only through the returned handle, so the
/// kernel reclaims it when the element drops (Linux-only crate).
pub(super) fn scratch_file() -> Result<File> {
    use std::sync::atomic::AtomicU64;
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "parallax-httpcache-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let file = File::options()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(Error::Io)?;
    std::fs::remove_file(&path).map_err(Error::Io)?;
    Ok(file)
}

impl AsyncSource for HttpCacheSrc {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    async fn produce(&mut self, ctx: &mut ProduceContext<'_>) -> Result<ProduceResult> {
        if let Some(total) = self.stream.total_len
            && self.cursor >= total
        {
            return Ok(ProduceResult::Eos);
        }

        // Serve from disk while the cursor sits inside a downloaded span —
        // the #188 contract. The download (if any) is left alone; it is
        // repositioned lazily when the span runs out.
        let run_end = self
            .ranges
            .ranges
            .lock()
            .unwrap()
            .contiguous_run_end(self.cursor);
        if let Some(end) = run_end
            && end > self.cursor
        {
            let want = (end - self.cursor).min(self.chunk_size as u64) as usize;
            let Some(mut slot) = self.output.try_acquire(self.chunk_size, "httpcachesrc")? else {
                return Ok(ProduceResult::WouldBlock);
            };
            // A page-cache read of bytes this process just wrote; bounded
            // and local, like `Mp4FileSink`'s writes.
            let n = self
                .cache
                .read_at(&mut slot.data_mut()[..want], self.cursor)
                .map_err(Error::Io)?;
            if n == 0 {
                return Err(Error::Element(format!(
                    "httpcachesrc: cache file has no data at recorded offset {}",
                    self.cursor
                )));
            }
            return Ok(self.emit(slot, n));
        }

        // Network. The download must sit exactly at the cursor: a seek or a
        // disk-served span may have moved us since the last read.
        if self.stream.position() != self.cursor {
            self.stream.seek_to(self.cursor);
        }

        let Some(mut slot) = self.output.try_acquire(self.chunk_size, "httpcachesrc")? else {
            return Ok(ProduceResult::WouldBlock);
        };
        match self.stream.read(self.chunk_size).await? {
            Read::Pending => Ok(ProduceResult::WouldBlock),
            Read::End => {
                // Chunked/unknown length: the end of the body is the total.
                self.stream.learn_total();
                if let Some(total) = self.stream.total_len {
                    self.ranges.total.store(total, Ordering::Relaxed);
                }
                Ok(ProduceResult::Eos)
            }
            Read::Data(bytes) => {
                let n = bytes.len();
                slot.data_mut()[..n].copy_from_slice(&bytes);
                if let Some(total) = self.stream.total_len {
                    self.ranges.total.store(total, Ordering::Relaxed);
                }
                // Write-through at the true stream offset; holes stay holes.
                self.cache
                    .write_all_at(&bytes, self.cursor)
                    .map_err(Error::Io)?;
                self.ranges
                    .ranges
                    .lock()
                    .unwrap()
                    .add(self.cursor, n as u64);
                self.ranges
                    .write_pos
                    .store(self.cursor + n as u64, Ordering::Relaxed);
                self.post_progress(ctx);
                Ok(self.emit(slot, n))
            }
        }
    }

    /// What the server can do, not what is cached: the executor reads this
    /// once, at start, while the cache is empty, and a seekable source
    /// offers the pipeline the whole resource as its range. Against a
    /// server that offers no ranges only the cache can be reached, so this
    /// answers `false` and the cache is reached through
    /// `PipelineHandle::send_event_upstream` (#754).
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
            position: Some(self.cursor),
        })
    }

    fn query_duration(&self) -> Option<DurationQuery> {
        Some(DurationQuery {
            format: SegmentFormat::Bytes,
            duration: self.stream.total_len,
        })
    }

    fn name(&self) -> &str {
        &self.name
    }
}

impl crate::control::Controllable for HttpCacheSrc {
    type Control = Queue2RangesHandle;

    /// A poll-anytime view of download progress (ranges/total/write_pos) —
    /// the same handle shape download-mode `Queue2` hands out. Clone it
    /// *before* `executor.start()`.
    fn control(&self) -> Queue2RangesHandle {
        Queue2RangesHandle::from_shared(Arc::clone(&self.ranges))
    }
}

#[cfg(test)]
mod tests {
    use super::super::http::testserver::{Response, ServerOpts, range_server_counted, serve_with};
    use super::*;
    use std::net::SocketAddr;

    fn body_of(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8).collect()
    }

    async fn src_for(addr: SocketAddr) -> HttpCacheSrc {
        HttpCacheSrc::builder(format!("http://{addr}/data"))
            .with_chunk_size(64)
            .with_timeout(Duration::from_secs(5))
            .open()
            .await
            .expect("the source opens")
    }

    /// Produce until `until` bytes have been collected; panics on EOS first.
    async fn drain_until(src: &mut HttpCacheSrc, out: &mut Vec<u8>, until: usize) {
        while out.len() < until {
            let mut ctx = crate::element::ProduceContext::without_buffer();
            match src.produce(&mut ctx).await.unwrap() {
                ProduceResult::OwnBuffer(buffer) => out.extend_from_slice(buffer.as_bytes()),
                ProduceResult::WouldBlock => tokio::task::yield_now().await,
                other => panic!("unexpected produce result: {other:?}"),
            }
        }
    }

    async fn drain_to_eos(src: &mut HttpCacheSrc, out: &mut Vec<u8>) {
        loop {
            let mut ctx = crate::element::ProduceContext::without_buffer();
            match src.produce(&mut ctx).await.unwrap() {
                ProduceResult::OwnBuffer(buffer) => out.extend_from_slice(buffer.as_bytes()),
                ProduceResult::Eos => break,
                ProduceResult::WouldBlock => tokio::task::yield_now().await,
                other => panic!("unexpected produce result: {other:?}"),
            }
        }
    }

    /// THE #188 contract: a backward seek into a downloaded span is served
    /// from disk — bytes are correct and the request count does not move.
    #[tokio::test]
    async fn backward_seek_serves_from_disk_without_a_request() {
        let body = body_of(10_000);
        let (addr, requests) = range_server_counted(body.clone(), ServerOpts::default());
        let mut src = src_for(addr).await;

        let mut all = Vec::new();
        drain_to_eos(&mut src, &mut all).await;
        assert_eq!(all, body);
        let after_download = requests.load(std::sync::atomic::Ordering::SeqCst);
        assert_eq!(after_download, 1, "one streaming GET downloads everything");

        // Backward into the fully-downloaded stream: disk only.
        let seek = SeekEvent::new_bytes(1_000);
        assert!(matches!(
            src.handle_upstream_event(&Event::Seek(seek)),
            EventResult::Handled { .. }
        ));
        let mut replay = Vec::new();
        drain_to_eos(&mut src, &mut replay).await;
        assert_eq!(replay, body[1_000..], "replayed bytes match the stream");
        assert_eq!(
            requests.load(std::sync::atomic::Ordering::SeqCst),
            after_download,
            "serve-from-disk must not touch the network"
        );
    }

    /// A forward seek past the download cursor reconnects at the target and
    /// leaves an honest hole in the span map; playing on from a mid-span
    /// position serves disk first, then resumes the network exactly at the
    /// span's end.
    #[tokio::test]
    async fn forward_seek_reconnects_and_leaves_an_honest_hole() {
        let body = body_of(10_000);
        let (addr, requests) = range_server_counted(body.clone(), ServerOpts::default());
        let mut src = src_for(addr).await;
        let handle = crate::control::Controllable::control(&src);

        let mut head = Vec::new();
        drain_until(&mut src, &mut head, 1_024).await;
        assert_eq!(head, body[..head.len()]);
        let downloaded = head.len() as u64;

        // Jump over a hole.
        let seek = SeekEvent::new_bytes(5_000);
        assert!(matches!(
            src.handle_upstream_event(&Event::Seek(seek)),
            EventResult::Handled { .. }
        ));
        let mut tail = Vec::new();
        drain_to_eos(&mut src, &mut tail).await;
        assert_eq!(tail, body[5_000..]);
        assert_eq!(
            requests.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "the hole forced exactly one reconnect"
        );
        let ranges = handle.ranges();
        assert_eq!(
            ranges,
            vec![(0, downloaded), (5_000, 10_000)],
            "two spans, one honest hole"
        );

        // Back into the first span: disk serves it, and when the span runs
        // out at `downloaded`, the network resumes there (request 3).
        let seek = SeekEvent::new_bytes(0);
        assert!(matches!(
            src.handle_upstream_event(&Event::Seek(seek)),
            EventResult::Handled { .. }
        ));
        let mut replay = Vec::new();
        drain_until(&mut src, &mut replay, downloaded as usize + 512).await;
        assert_eq!(replay, body[..replay.len()]);
        assert_eq!(
            requests.load(std::sync::atomic::Ordering::SeqCst),
            3,
            "disk first, then one resume request at the span end"
        );
    }

    /// End-relative and past-the-end seeks behave like HttpSrc's: End
    /// resolves against the probed total, past-the-end clamps and EOSes.
    #[tokio::test]
    async fn end_relative_seek_and_clamp() {
        let body = body_of(2_000);
        let (addr, _requests) = range_server_counted(body.clone(), ServerOpts::default());
        let mut src = src_for(addr).await;

        let seek = SeekEvent::new(SegmentFormat::Bytes, crate::event::SeekPosition::end(-100));
        match src.handle_upstream_event(&Event::Seek(seek)) {
            EventResult::Handled { position } => assert_eq!(position, Some(1_900)),
            other => panic!("end-relative seek failed: {other:?}"),
        }
        let mut tail = Vec::new();
        drain_to_eos(&mut src, &mut tail).await;
        assert_eq!(tail, body[1_900..]);

        let seek = SeekEvent::new_bytes(1_000_000);
        match src.handle_upstream_event(&Event::Seek(seek)) {
            EventResult::Handled { position } => assert_eq!(position, Some(2_000)),
            other => panic!("past-the-end seek failed: {other:?}"),
        }
        let mut ctx = crate::element::ProduceContext::without_buffer();
        assert!(matches!(
            src.produce(&mut ctx).await.unwrap(),
            ProduceResult::Eos
        ));
    }

    /// A cached span is servable even when the server refused ranges — but
    /// an uncached target is honestly refused. The source is not seekable,
    /// so in a pipeline the seek is sent with `send_event_upstream`
    /// (`pipeline_cache_seek_on_a_rangeless_server_goes_upstream`).
    #[tokio::test]
    async fn rangeless_server_still_replays_the_cache() {
        let body = body_of(3_000);
        let opts = ServerOpts {
            support_range: false,
            advertise_accept_ranges: false,
            ..Default::default()
        };
        let (addr, requests) = range_server_counted(body.clone(), opts);
        let mut src = src_for(addr).await;

        let mut all = Vec::new();
        drain_to_eos(&mut src, &mut all).await;
        assert_eq!(all, body);

        // Cached: served regardless of server capability.
        let seek = SeekEvent::new_bytes(500);
        assert!(matches!(
            src.handle_upstream_event(&Event::Seek(seek)),
            EventResult::Handled { .. }
        ));
        let mut replay = Vec::new();
        drain_to_eos(&mut src, &mut replay).await;
        assert_eq!(replay, body[500..]);
        assert_eq!(requests.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    /// A server whose 206 does not say where its bytes start offers no
    /// ranges (#670), so the source is not seekable and
    /// `PipelineHandle::seek` does not reach it. As for a server that
    /// refuses ranges outright, a seek sent upstream is still served from
    /// the cache, and one outside it is refused up front.
    #[tokio::test]
    async fn a_206_without_a_readable_start_offers_no_ranges() {
        let body = body_of(3_000);
        let served = body.clone();
        let server = serve_with(move |_| Response::status(206, served.clone()));
        let mut src = src_for(server.addr).await;
        assert!(!src.is_seekable());

        let mut all = Vec::new();
        drain_until(&mut src, &mut all, 1_000).await;
        // Not downloaded yet, and the server cannot be asked for it.
        let seek = SeekEvent::new_bytes(2_500);
        assert!(matches!(
            src.handle_upstream_event(&Event::Seek(seek)),
            EventResult::Error
        ));
        drain_to_eos(&mut src, &mut all).await;
        assert_eq!(all, body);

        let seek = SeekEvent::new_bytes(500);
        assert!(matches!(
            src.handle_upstream_event(&Event::Seek(seek)),
            EventResult::Handled { .. }
        ));
        let mut replay = Vec::new();
        drain_to_eos(&mut src, &mut replay).await;
        assert_eq!(replay, body[500..]);
        assert_eq!(server.requests(), 1);
    }

    /// Full pipeline: a runtime backward byte seek is absorbed by the cache
    /// — SeekDone posts, playback restarts at the target from disk, and the
    /// request count does not move while replaying cached data.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn pipeline_backward_seek_replays_from_cache() {
        use crate::elements::{AppSink, Pulled};
        use crate::pipeline::bus::MessageKind;
        use crate::pipeline::{Executor, LinkPolicy, Pipeline};

        let body = body_of(50_000);
        let (addr, requests) = range_server_counted(body.clone(), ServerOpts::default());

        let mut pipeline = Pipeline::new();
        let src = pipeline.add_async_source(
            "src",
            HttpCacheSrc::builder(format!("http://{addr}/data"))
                .with_chunk_size(256)
                .with_timeout(Duration::from_secs(5))
                .open()
                .await
                .unwrap(),
        );
        let sink = AppSink::with_max_buffers(4);
        let sink_handle = sink.handle();
        let snk = pipeline.add_async_sink("sink", sink);
        pipeline
            .link_pads_full(src, "src", snk, "sink", LinkPolicy::Block, Some(2))
            .unwrap();

        let executor = Executor::new();
        let mut handle = executor.start(&mut pipeline).unwrap();
        let mut bus = handle.take_bus().unwrap();

        // Pull a few KB so a prefix span exists.
        let mut pulled = 0usize;
        while pulled < 4_096 {
            match sink_handle.pull_buffer().await {
                Pulled::Buffer(b) => pulled += b.len(),
                Pulled::Flushing | Pulled::Empty => tokio::task::yield_now().await,
                other => panic!("stream ended early: {other:?}"),
            }
        }
        let before = requests.load(std::sync::atomic::Ordering::SeqCst);

        assert!(handle.seek_bytes(0).await, "the seek was dispatched");

        // The first post-seek buffer restarts at offset 0 with the right
        // bytes; pre-seek stragglers are recognizable by their offsets.
        let mut restarted = None;
        for _ in 0..1_000 {
            match sink_handle.pull_buffer().await {
                Pulled::Buffer(b) => {
                    if b.metadata().offset == Some(0) {
                        restarted = Some(b.as_bytes().to_vec());
                        break;
                    }
                }
                Pulled::Flushing | Pulled::Empty => tokio::task::yield_now().await,
                other => panic!("stream ended before the replay: {other:?}"),
            }
        }
        let restarted = restarted.expect("a buffer restarting at offset 0");
        assert_eq!(restarted, body[..restarted.len()]);
        assert_eq!(
            requests.load(std::sync::atomic::Ordering::SeqCst),
            before,
            "the backward seek was served from the cache"
        );

        handle.stop();
        loop {
            match sink_handle.pull_buffer().await {
                Pulled::Buffer(_) => {}
                Pulled::Flushing | Pulled::Empty => tokio::task::yield_now().await,
                _ => break,
            }
        }
        handle.wait().await.unwrap();

        let mut seek_done = false;
        while let Some(msg) = bus.poll() {
            if let MessageKind::SeekDone { position, .. } = msg.kind {
                seek_done = true;
                assert_eq!(position, Some(0));
            }
        }
        assert!(seek_done, "SeekDone posted");
    }

    /// Full pipeline against a server that offers no ranges (#754). The
    /// source is not seekable, so `PipelineHandle::seek_bytes` dispatches
    /// nothing, even to a byte that is cached. The cache is reached by a
    /// seek sent with `send_event_upstream`, which replays from disk with
    /// no request; one outside the cache is refused with a bus warning, and
    /// the stream plays on to its end.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn pipeline_cache_seek_on_a_rangeless_server_goes_upstream() {
        use crate::elements::{AppSink, EndReason, Pulled};
        use crate::pipeline::bus::MessageKind;
        use crate::pipeline::{Executor, LinkPolicy, Pipeline};

        let body = body_of(50_000);
        let opts = ServerOpts {
            support_range: false,
            advertise_accept_ranges: false,
            ..Default::default()
        };
        let (addr, requests) = range_server_counted(body.clone(), opts);

        let mut pipeline = Pipeline::new();
        let src = pipeline.add_async_source(
            "src",
            HttpCacheSrc::builder(format!("http://{addr}/data"))
                .with_chunk_size(256)
                .with_timeout(Duration::from_secs(5))
                .open()
                .await
                .unwrap(),
        );
        let sink = AppSink::with_max_buffers(4);
        let sink_handle = sink.handle();
        let snk = pipeline.add_async_sink("sink", sink);
        pipeline
            .link_pads_full(src, "src", snk, "sink", LinkPolicy::Block, Some(2))
            .unwrap();

        let executor = Executor::new();
        let mut handle = executor.start(&mut pipeline).unwrap();
        let mut bus = handle.take_bus().unwrap();
        assert!(
            !handle.seekable(),
            "a server with no ranges offers no seeks"
        );
        assert!(!handle.query_seekable().seekable);

        // Pull a few KB so a prefix span exists.
        let mut pulled = 0usize;
        while pulled < 4_096 {
            match sink_handle.pull_buffer().await {
                Pulled::Buffer(b) => pulled += b.len(),
                Pulled::Flushing | Pulled::Empty => tokio::task::yield_now().await,
                other => panic!("stream ended early: {other:?}"),
            }
        }
        let before = requests.load(std::sync::atomic::Ordering::SeqCst);

        // Byte 1000 is cached, but the gate sends nothing to an unseekable
        // source.
        assert!(!handle.seek_bytes(1_000).await, "the seek gate drops it");
        assert!(
            handle
                .send_event_upstream(Event::Seek(SeekEvent::new_bytes(1_000)))
                .await,
            "the seek was sent upstream"
        );

        // Every buffer queued before the seek starts past byte 4096, so a
        // buffer at offset 1000 is the replay.
        let mut restarted = None;
        for _ in 0..1_000 {
            match sink_handle.pull_buffer().await {
                Pulled::Buffer(b) => {
                    if b.metadata().offset == Some(1_000) {
                        restarted = Some(b.as_bytes().to_vec());
                        break;
                    }
                }
                Pulled::Flushing | Pulled::Empty => tokio::task::yield_now().await,
                other => panic!("stream ended before the replay: {other:?}"),
            }
        }
        let restarted = restarted.expect("a buffer restarting at offset 1000");
        assert_eq!(restarted, body[1_000..1_000 + restarted.len()]);
        assert_eq!(
            requests.load(std::sync::atomic::Ordering::SeqCst),
            before,
            "the seek was served from the cache"
        );

        // Not downloaded, and the server cannot be asked for it: refused,
        // and the stream plays on.
        assert!(
            handle
                .send_event_upstream(Event::Seek(SeekEvent::new_bytes(45_000)))
                .await
        );
        let (mut seek_done, mut refused) = (false, false);
        for _ in 0..1_000 {
            while let Some(msg) = bus.poll() {
                match msg.kind {
                    MessageKind::Warning { warning, .. } if warning.contains("seek") => {
                        assert!(warning.contains("failed"), "{warning}");
                        refused = true;
                    }
                    MessageKind::SeekDone { position, .. } => {
                        assert_eq!(position, Some(1_000));
                        seek_done = true;
                    }
                    _ => {}
                }
            }
            if refused {
                break;
            }
            match sink_handle.pull_buffer().await {
                Pulled::Buffer(_) => {}
                Pulled::Flushing | Pulled::Empty => tokio::task::yield_now().await,
                other => panic!("the refused seek ended the stream: {other:?}"),
            }
        }
        assert!(seek_done, "the cached seek posted SeekDone");
        assert!(refused, "the uncached seek was refused with a warning");

        // The stream plays on to the end of the resource, every byte where
        // it belongs. One buffer would not show it: what was queued before
        // the refusal is handed over before an end, so a source the refusal
        // had stopped would still deliver a few.
        let mut expected = None;
        loop {
            match sink_handle.pull_buffer().await {
                Pulled::Buffer(b) => {
                    let offset = b.metadata().offset.expect("stamped with its offset") as usize;
                    if let Some(expected) = expected {
                        assert_eq!(offset, expected, "the stream skipped or went back");
                    }
                    assert_eq!(b.as_bytes(), &body[offset..offset + b.len()]);
                    expected = Some(offset + b.len());
                }
                Pulled::Flushing | Pulled::Empty => tokio::task::yield_now().await,
                Pulled::Ended(reason) => {
                    assert_eq!(reason, EndReason::Eos);
                    break;
                }
            }
        }
        assert_eq!(
            expected,
            Some(body.len()),
            "the stream plays on after the refusal, to its end"
        );
        handle.wait().await.unwrap();
    }
}
