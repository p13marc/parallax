//! A file on a web server as `Read + Seek` (#327).
//!
//! The file demuxers ([`Mp4Demux`], [`MkvDemux`]) read a container the way
//! a container is laid out: an index here, a sample there, back and forth.
//! They take any `Read + Seek`. [`HttpReader`] is one over HTTP, so a film
//! on a server plays through the demuxers that play it from a disk — the
//! same seeking, the same tracks, the same chapters.
//!
//! How it reads:
//! - A thread of its own downloads the file in order from wherever the
//!   reader last had to wait, and writes what arrives into a sparse cache
//!   file at its true offset. A `read` is answered from that file; it waits
//!   only for bytes that have not arrived.
//! - A `read` far from the download — the index at the end of an MP4, a
//!   seek — moves the download there with a `Range` request. One a little
//!   ahead of it waits instead: the bytes are already on their way, and a
//!   new connection would cost more than they do.
//! - What was downloaded once is never asked for again, and the download
//!   steps over it.
//! - The download keeps [`READ_AHEAD`] in front of the reader and no more,
//!   so a film that is paused, or abandoned, is not fetched to its end.
//!
//! A server that ignores `Range` still works, as a file read front to back:
//! a `read` further on waits for the download to reach it. That download
//! cannot be picked up again, so it is not paused ahead of the reader
//! either — the whole file is fetched. A server that
//! does not say how long the file is cannot be read this way at all, and
//! [`open`](HttpReaderBuilder::open) says so.
//!
//! **`open` and `read` block.** The demuxers are synchronous, and so is
//! this. Inside a multi-threaded tokio runtime the wait is declared with
//! `block_in_place`, so the runtime keeps its other tasks moving; the
//! download never runs on the caller's runtime, so the two cannot wait on
//! each other. Call `open` from `spawn_blocking` when the caller is async.
//!
//! The cache is an unlinked temporary file, like
//! [`HttpCacheSrc`](super::HttpCacheSrc)'s: the kernel reclaims it when the
//! reader is dropped.
//!
//! [`Mp4Demux`]: crate::elements::demux::Mp4Demux
//! [`MkvDemux`]: crate::elements::demux::MkvDemux

use std::fs::File;
use std::io::{self, SeekFrom};
use std::os::unix::fs::FileExt;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

use super::http::{DEFAULT_TIMEOUT, HttpStream, Read as StreamRead};
use super::http_cache::scratch_file;
use super::http_client::{HttpClient, redact_url};
use crate::error::{Error, Result};

/// How far in front of the reader the download runs.
pub const READ_AHEAD: u64 = 32 << 20;

/// A read this close in front of the download waits for it; one further
/// off, or behind it, moves it.
const NEAR: u64 = 512 << 10;

/// The most taken from the connection at once.
const CHUNK: usize = 64 << 10;

/// How many times in a row the download is started again before a `read`
/// is told it failed.
const ATTEMPTS: u32 = 3;

/// A remote file, read and seeked like a local one. See the module docs.
///
/// ```rust,ignore
/// let reader = HttpReader::builder("https://example.com/film.mp4").open()?;
/// let len = reader.len();
/// let demux = Mp4Demux::new(BufReader::new(reader), len)?;
/// ```
pub struct HttpReader {
    shared: Arc<Shared>,
    /// Where the next `read` starts.
    pos: u64,
    len: u64,
    ranged: bool,
}

/// Options for an [`HttpReader`]; [`open`](Self::open) issues the request.
pub struct HttpReaderBuilder {
    url: String,
    headers: Vec<(String, String)>,
    timeout: Option<Duration>,
    read_ahead: u64,
}

/// Held by the download thread for as long as it runs. However it ends —
/// its loop returning, or a panic somewhere under it — a `read` that is
/// waiting hears of it, rather than waiting on a download nobody is doing.
struct Running(Arc<Shared>);

impl Drop for Running {
    fn drop(&mut self) {
        self.0.state().gone = true;
        self.0.changed.notify_all();
    }
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
    /// Written by the download at true offsets, read by the reader.
    cache: File,
}

struct State {
    /// What is in the cache: sorted, disjoint, half-open.
    spans: Vec<(u64, u64)>,
    /// The byte a `read` is waiting for.
    want: Option<u64>,
    /// Where the reader last read from: what [`READ_AHEAD`] is ahead of.
    reader_at: u64,
    /// Why the download stopped, for the `read` that is waiting on it.
    failed: Option<String>,
    /// The reader is gone.
    closed: bool,
    /// The download thread is no more.
    gone: bool,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        // Nothing here panics with the lock held; a poisoned lock is still
        // a usable one.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The end of the cached span that holds `at`, or `at` when none does.
fn cached_to(spans: &[(u64, u64)], at: u64) -> u64 {
    let after = spans.partition_point(|&(start, _)| start <= at);
    match after.checked_sub(1).map(|i| spans[i]) {
        Some((_, end)) if end > at => end,
        _ => at,
    }
}

/// Record `[start, end)` as cached, joined to what it touches.
fn record(spans: &mut Vec<(u64, u64)>, mut start: u64, mut end: u64) {
    if start >= end {
        return;
    }
    let first = spans.partition_point(|&(_, e)| e < start);
    let last = spans.partition_point(|&(s, _)| s <= end);
    if first < last {
        start = start.min(spans[first].0);
        end = end.max(spans[last - 1].1);
    }
    spans.splice(first..last, [(start, end)]);
}

/// Run `wait`, telling a multi-threaded runtime that this thread is about
/// to block. Anywhere else it simply blocks.
fn blocking<T>(wait: impl FnOnce() -> T) -> T {
    use tokio::runtime::{Handle, RuntimeFlavor};
    match Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(wait)
        }
        _ => wait(),
    }
}

impl HttpReaderBuilder {
    /// Add a request header, sent with every request for the file.
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// How long the server may send nothing before the download is taken
    /// to have failed. `None` waits for ever.
    pub fn with_timeout(mut self, timeout: impl Into<Option<Duration>>) -> Self {
        self.timeout = timeout.into();
        self
    }

    /// How far in front of the reader the download runs before it waits
    /// ([`READ_AHEAD`] unless a test says otherwise).
    #[cfg(test)]
    fn with_read_ahead(mut self, bytes: u64) -> Self {
        self.read_ahead = bytes;
        self
    }

    /// Ask for the file and wait for the server's answer. **Blocks.**
    ///
    /// Fails when the server refuses, and when it does not say how long
    /// the file is — a seek from the end has nothing to count from.
    pub fn open(self) -> Result<HttpReader> {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                spans: Vec::new(),
                want: None,
                reader_at: 0,
                failed: None,
                closed: false,
                gone: false,
            }),
            changed: Condvar::new(),
            cache: scratch_file()?,
        });

        let (answer, answered) = std::sync::mpsc::channel::<Result<(u64, bool)>>();
        let download = Arc::clone(&shared);
        let Self {
            url,
            headers,
            timeout,
            read_ahead,
        } = self;
        let shown = redact_url(&url).into_owned();
        std::thread::Builder::new()
            .name("parallax-http-reader".into())
            .spawn(move || {
                let _running = Running(Arc::clone(&download));
                // A runtime of its own: the reader blocks its caller, and a
                // download on the caller's runtime could be the very task
                // that is blocked.
                let runtime = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(runtime) => runtime,
                    Err(e) => {
                        let _ = answer.send(Err(Error::Io(e)));
                        return;
                    }
                };
                runtime.block_on(async move {
                    // Its own client too: a pooled connection belongs to
                    // the runtime that made it.
                    let opened = match HttpClient::new() {
                        Ok(client) => HttpStream::open(client, url, headers, timeout).await,
                        Err(e) => Err(e),
                    };
                    let stream = match opened {
                        Ok(stream) => stream,
                        Err(e) => {
                            let _ = answer.send(Err(e));
                            return;
                        }
                    };
                    let Some(len) = stream.total_len else {
                        let _ = answer.send(Err(Error::Element(format!(
                            "{shown}: the server does not say how long the file is, so it \
                             cannot be read as a file"
                        ))));
                        return;
                    };
                    let ranged = stream.seekable;
                    if answer.send(Ok((len, ranged))).is_err() {
                        return;
                    }
                    download_into(stream, &download, len, ranged, read_ahead, &shown).await;
                });
            })
            .map_err(Error::Io)?;

        let (len, ranged) = blocking(|| answered.recv()).map_err(|_| {
            Error::Element("the HTTP reader's download thread ended before it answered".into())
        })??;
        Ok(HttpReader {
            shared,
            pos: 0,
            len,
            ranged,
        })
    }
}

/// The download: fill the cache from wherever the reader needs it next.
///
/// `shown` is the address as an error may show it.
async fn download_into(
    mut stream: HttpStream,
    shared: &Shared,
    len: u64,
    ranged: bool,
    read_ahead: u64,
    shown: &str,
) {
    // Where the next byte from the connection belongs.
    let mut at = stream.position();
    let mut failures = 0u32;
    // After a failure that was reported: nothing more until a `read` asks.
    let mut stopped = false;

    loop {
        {
            let mut state = shared.state();
            loop {
                if state.closed {
                    return;
                }
                if let Some(want) = state.want {
                    if cached_to(&state.spans, want) > want {
                        // It arrived; the reader will see so itself.
                        state.want = None;
                        continue;
                    }
                    stopped = false;
                    if ranged && (want < at || want - at > NEAR) {
                        at = want;
                    }
                }
                // Never fetch twice: step over what is already here.
                if ranged {
                    at = cached_to(&state.spans, at);
                }
                // The pause far ahead of the reader is for a download that
                // can be picked up again. One that cannot — no ranges — is
                // read to its end without a break: a connection left unread
                // is one a server or a proxy closes, and every byte behind
                // it would be gone for good.
                let far_ahead = ranged
                    && state.want.is_none()
                    && at > state.reader_at.saturating_add(read_ahead);
                let idle = stopped || at >= len || far_ahead;
                if !idle {
                    break;
                }
                state = shared
                    .changed
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }
        if at != stream.position() {
            stream.seek_to(at);
        }

        let failure = match stream.read(CHUNK).await {
            Ok(StreamRead::Data(bytes)) => {
                // A server that sends more than it said: the file is as
                // long as it said.
                let keep = (len.saturating_sub(at)).min(bytes.len() as u64) as usize;
                match shared.cache.write_all_at(&bytes[..keep], at) {
                    Ok(()) => {
                        failures = 0;
                        let end = at + bytes.len() as u64;
                        record(&mut shared.state().spans, at, end.min(len));
                        at = end;
                        shared.changed.notify_all();
                        continue;
                    }
                    // A full disk does not get better by asking again.
                    Err(e) => {
                        failures = ATTEMPTS;
                        format!("{shown}: the download's cache file cannot be written: {e}")
                    }
                }
            }
            Ok(StreamRead::Pending) => continue,
            Ok(StreamRead::End) if at >= len => continue,
            Ok(StreamRead::End) => {
                failures += 1;
                format!("{shown}: the server ended the file at byte {at} of {len}")
            }
            Err(e) => {
                failures += 1;
                format!("{shown}: {e}")
            }
        };

        // Start again where it broke off; after a few of those in a row —
        // or with a server that cannot resume — the reader is told.
        //
        // Without ranges nothing here can put a wrong byte at `at`: the
        // stream asks again from its own position, and `HttpStream` refuses
        // a 200 answered to a request past byte zero — the file from its
        // start — as an error. So a later `read` fails again, and a
        // download that broke before its first byte starts over, rightly.
        if failures < ATTEMPTS && ranged {
            stream.seek_to(at);
            continue;
        }
        failures = 0;
        stopped = true;
        if ranged {
            stream.seek_to(at);
        }
        let mut state = shared.state();
        state.failed = Some(failure);
        state.want = None;
        drop(state);
        shared.changed.notify_all();
    }
}

impl HttpReader {
    /// Start from the default options.
    pub fn builder(url: impl Into<String>) -> HttpReaderBuilder {
        HttpReaderBuilder {
            url: url.into(),
            headers: Vec::new(),
            timeout: Some(DEFAULT_TIMEOUT),
            read_ahead: READ_AHEAD,
        }
    }

    /// Open `url` with the default options. **Blocks.**
    pub fn open(url: impl Into<String>) -> Result<Self> {
        Self::builder(url).open()
    }

    /// The file's length in bytes, as the server stated it.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether the server answers `Range` requests. Without them the file
    /// is read front to back, and a read far ahead waits for all of it.
    pub fn is_ranged(&self) -> bool {
        self.ranged
    }

    /// The parts of the file that have been downloaded: sorted, disjoint,
    /// half-open byte ranges.
    pub fn downloaded(&self) -> Vec<(u64, u64)> {
        self.shared.state().spans.clone()
    }

    /// Wait until the byte at `at` is in the cache, and answer how far the
    /// cache runs from there.
    fn wait_for(&self, at: u64) -> io::Result<u64> {
        {
            let mut state = self.shared.state();
            state.reader_at = at;
            let end = cached_to(&state.spans, at);
            if end > at {
                drop(state);
                // The download may have been waiting for the reader to
                // catch up with it.
                self.shared.changed.notify_all();
                return Ok(end);
            }
        }
        blocking(|| {
            let mut state = self.shared.state();
            // What an earlier read was told is not this read's failure.
            state.failed = None;
            loop {
                let end = cached_to(&state.spans, at);
                if end > at {
                    state.want = None;
                    return Ok(end);
                }
                if let Some(why) = state.failed.take() {
                    state.want = None;
                    return Err(io::Error::other(why));
                }
                if state.gone {
                    return Err(io::Error::other(
                        "the download thread ended; nothing more of the file will arrive",
                    ));
                }
                state.want = Some(at);
                self.shared.changed.notify_all();
                state = self
                    .shared
                    .changed
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
            }
        })
    }
}

impl io::Read for HttpReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() || self.pos >= self.len {
            return Ok(0);
        }
        let end = self.wait_for(self.pos)?;
        let n = buf.len().min((end - self.pos) as usize);
        self.shared.cache.read_exact_at(&mut buf[..n], self.pos)?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl io::Seek for HttpReader {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let target = match to {
            SeekFrom::Start(offset) => Some(offset),
            SeekFrom::End(delta) => self.len.checked_add_signed(delta),
            SeekFrom::Current(delta) => self.pos.checked_add_signed(delta),
        };
        // Moving is free: nothing is fetched until something is read.
        self.pos = target.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "seek to before the start of the file",
            )
        })?;
        Ok(self.pos)
    }
}

impl Drop for HttpReader {
    fn drop(&mut self) {
        self.shared.state().closed = true;
        self.shared.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::super::http::testserver::{Response, ServerOpts, serve, serve_with};
    use super::*;
    use std::io::{Read, Seek};

    fn body_of(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 7 % 251) as u8).collect()
    }

    fn open(url: String) -> HttpReader {
        HttpReader::builder(url)
            .with_timeout(Duration::from_secs(5))
            .open()
            .expect("the reader opens")
    }

    #[test]
    fn spans_join_what_they_touch() {
        let mut spans = Vec::new();
        record(&mut spans, 10, 20);
        record(&mut spans, 40, 50);
        assert_eq!(spans, [(10, 20), (40, 50)]);
        assert_eq!(cached_to(&spans, 10), 20);
        assert_eq!(cached_to(&spans, 19), 20);
        assert_eq!(cached_to(&spans, 20), 20, "the end is not in the span");
        assert_eq!(cached_to(&spans, 5), 5);
        assert_eq!(cached_to(&spans, 45), 50);
        // Touching on the left, overlapping on the right: one span.
        record(&mut spans, 20, 45);
        assert_eq!(spans, [(10, 50)]);
        record(&mut spans, 0, 5);
        record(&mut spans, 60, 60);
        assert_eq!(spans, [(0, 5), (10, 50)]);
        record(&mut spans, 0, 100);
        assert_eq!(spans, [(0, 100)]);
    }

    #[test]
    fn a_file_reads_front_to_back() {
        let body = body_of(300_000);
        let server = serve(body.clone(), ServerOpts::default());
        let mut reader = open(server.url());
        assert_eq!(reader.len(), body.len() as u64);
        assert!(reader.is_ranged());

        let mut out = Vec::new();
        reader.read_to_end(&mut out).unwrap();
        assert_eq!(out, body);
        assert_eq!(reader.downloaded(), [(0, body.len() as u64)]);
        assert_eq!(server.requests(), 1, "in order is one request");
    }

    /// What a container reader does: the end first, then the start, then
    /// somewhere in the middle — each the right bytes, and nothing asked of
    /// the server twice.
    #[test]
    fn reads_out_of_order_are_the_files_bytes() {
        // A window far smaller than the file, so the end is a real hole
        // however fast the download is: it stops this far in front of the
        // reader, which has not read anything yet.
        let body = body_of(4 << 20);
        let len = body.len() as u64;
        let server = serve(body.clone(), ServerOpts::default());
        let mut reader = HttpReader::builder(server.url())
            .with_read_ahead(64 << 10)
            .open()
            .unwrap();

        let mut tail = [0u8; 1000];
        reader.seek(SeekFrom::End(-1000)).unwrap();
        reader.read_exact(&mut tail).unwrap();
        assert_eq!(tail[..], body[body.len() - 1000..]);
        assert!(server.requests() >= 2, "the end was asked for by range");

        let mut head = [0u8; 1000];
        reader.seek(SeekFrom::Start(0)).unwrap();
        reader.read_exact(&mut head).unwrap();
        assert_eq!(head[..], body[..1000]);

        let middle = 3 << 20;
        let mut some = vec![0u8; 5000];
        reader.seek(SeekFrom::Start(middle)).unwrap();
        reader.read_exact(&mut some).unwrap();
        assert_eq!(some[..], body[middle as usize..middle as usize + 5000]);

        // Everything, in the end, and all of it right.
        let mut out = Vec::new();
        reader.seek(SeekFrom::Start(0)).unwrap();
        reader.read_to_end(&mut out).unwrap();
        assert!(out == body, "the whole file reads back as it was served");
        assert_eq!(reader.downloaded(), [(0, len)]);

        // And what is here is not fetched again.
        let before = server.requests();
        reader.seek(SeekFrom::Start(1 << 20)).unwrap();
        reader.read_exact(&mut some).unwrap();
        reader.seek(SeekFrom::End(-1000)).unwrap();
        reader.read_exact(&mut tail).unwrap();
        assert_eq!(server.requests(), before, "served from the cache");
    }

    #[test]
    fn a_read_at_or_past_the_end_is_empty() {
        let server = serve(body_of(1000), ServerOpts::default());
        let mut reader = open(server.url());
        let mut buf = [0u8; 16];
        reader.seek(SeekFrom::End(0)).unwrap();
        assert_eq!(reader.read(&mut buf).unwrap(), 0);
        reader.seek(SeekFrom::Start(5000)).unwrap();
        assert_eq!(reader.read(&mut buf).unwrap(), 0);
        assert!(reader.seek(SeekFrom::Current(-6000)).is_err());
        // A refused seek leaves the position where it was.
        assert_eq!(reader.stream_position().unwrap(), 5000);
    }

    /// A server that ignores `Range` is a file read front to back: a read
    /// further on waits for the download, and is still the right bytes.
    #[test]
    fn a_server_without_ranges_is_read_in_order() {
        let body = body_of(200_000);
        let opts = ServerOpts {
            support_range: false,
            advertise_accept_ranges: false,
            ..ServerOpts::default()
        };
        let server = serve(body.clone(), opts);
        let mut reader = open(server.url());
        assert!(!reader.is_ranged());

        let mut tail = [0u8; 500];
        reader.seek(SeekFrom::End(-500)).unwrap();
        reader.read_exact(&mut tail).unwrap();
        assert_eq!(tail[..], body[body.len() - 500..]);
        let mut head = [0u8; 500];
        reader.seek(SeekFrom::Start(0)).unwrap();
        reader.read_exact(&mut head).unwrap();
        assert_eq!(head[..], body[..500]);
        assert_eq!(server.requests(), 1);
    }

    /// A 206 that does not say where its bytes start is no offer of ranges
    /// (#670). When it still states a total the file is read front to back,
    /// as from a server that ignores `Range`; when it states none it is
    /// refused at open, as a file of unstated length is.
    #[test]
    fn a_206_without_a_readable_start_is_read_in_order() {
        let body = body_of(200_000);
        let served = body.clone();
        let server = serve_with(move |_| {
            Response::status(206, served.clone())
                .header("Content-Range", format!("bytes */{}", served.len()))
        });
        let mut reader = open(server.url());
        assert!(!reader.is_ranged());
        let mut tail = [0u8; 500];
        reader.seek(SeekFrom::End(-500)).unwrap();
        reader.read_exact(&mut tail).unwrap();
        assert_eq!(tail[..], body[body.len() - 500..]);
        let mut head = [0u8; 500];
        reader.seek(SeekFrom::Start(0)).unwrap();
        reader.read_exact(&mut head).unwrap();
        assert_eq!(head[..], body[..500]);
        assert_eq!(server.requests(), 1);

        let served = body_of(1000);
        let server = serve_with(move |_| Response::status(206, served.clone()));
        let refused = HttpReader::open(server.url()).err().expect("it is refused");
        assert!(
            refused.to_string().contains("how long the file is"),
            "{refused}"
        );
    }

    #[test]
    fn a_file_of_unstated_length_is_refused_in_words() {
        let opts = ServerOpts {
            send_length: false,
            ..ServerOpts::default()
        };
        let server = serve(body_of(1000), opts);
        let refused = HttpReader::open(server.url()).err().expect("it is refused");
        assert!(
            refused.to_string().contains("how long the file is"),
            "{refused}"
        );
    }

    #[test]
    fn a_refusal_from_the_server_is_an_error_at_open() {
        let opts = ServerOpts {
            status: 404,
            ..ServerOpts::default()
        };
        let server = serve(body_of(10), opts);
        assert!(HttpReader::open(server.url()).is_err());
    }

    /// A connection that goes silent mid-file is given up on after the
    /// time the reader was told, and the download resumes where it stopped.
    #[test]
    fn a_connection_that_goes_silent_is_resumed() {
        let body = body_of(4000);
        let opts = ServerOpts {
            stall_after: Some(1000),
            ..ServerOpts::default()
        };
        let server = serve(body.clone(), opts);
        let mut reader = HttpReader::builder(server.url())
            .with_timeout(Duration::from_millis(200))
            .open()
            .expect("the headers arrive");
        let mut out = Vec::new();
        reader.read_to_end(&mut out).unwrap();
        assert_eq!(out, body);
        assert!(server.requests() >= 4, "a thousand bytes a connection");
    }

    /// With nowhere to resume from — a server without ranges — the read
    /// that is waiting is told, rather than waiting for ever; and the one
    /// after it is told again, not left with the first one's news.
    #[test]
    fn a_download_that_cannot_resume_fails_the_read() {
        let opts = ServerOpts {
            support_range: false,
            advertise_accept_ranges: false,
            stall_after: Some(1000),
            ..ServerOpts::default()
        };
        let body = body_of(100_000);
        let server = serve(body.clone(), opts);
        let mut reader = HttpReader::builder(server.url())
            .with_timeout(Duration::from_millis(200))
            .open()
            .expect("the headers arrive");
        let mut buf = vec![0u8; 50_000];
        let failed = reader
            .read_exact(&mut buf)
            .expect_err("the body never comes");
        // The error says which download, as much of it as may be shown.
        assert!(failed.to_string().contains("127.0.0.1"), "{failed}");
        // What did arrive is still there to read.
        reader.seek(SeekFrom::Start(0)).unwrap();
        let mut head = [0u8; 500];
        reader.read_exact(&mut head).unwrap();
        assert!(head[..] == body[..500]);

        // Asking again for what never came asks the server again — which
        // answers from the file's first byte, having no ranges. Those bytes
        // are refused, not written where the missing ones belong: the read
        // fails again, and what is in the cache is still the file.
        let spans = reader.downloaded();
        assert_eq!(spans.len(), 1, "{spans:?}");
        let have = spans[0].1;
        assert!(spans[0].0 == 0 && have > 0 && have < 50_000, "{spans:?}");
        reader.seek(SeekFrom::Start(have)).unwrap();
        let mut more = [0u8; 4096];
        reader
            .read_exact(&mut more)
            .expect_err("a server without ranges cannot resume");
        assert_eq!(reader.downloaded(), spans, "nothing was added");
        reader.seek(SeekFrom::Start(0)).unwrap();
        let mut again = vec![0u8; have as usize];
        reader.read_exact(&mut again).unwrap();
        assert!(again[..] == body[..have as usize]);
    }

    /// A download that cannot be resumed is not paused either: left unread
    /// far ahead of the reader, its connection would be closed on it, and
    /// the rest of the file with it.
    #[test]
    fn a_download_that_cannot_resume_is_read_to_its_end() {
        // A window small enough that the file is many times past it.
        let window = 64 << 10;
        let len = 1 << 20;
        let opts = ServerOpts {
            support_range: false,
            advertise_accept_ranges: false,
            ..ServerOpts::default()
        };
        let server = serve(body_of(len), opts);
        let mut reader = HttpReader::builder(server.url())
            .with_read_ahead(window)
            .open()
            .unwrap();
        assert!(!reader.is_ranged());
        let mut first = [0u8; 1];
        reader.read_exact(&mut first).unwrap();
        // The reader stays at byte one; the download does not wait for it.
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        loop {
            let spans = reader.downloaded();
            if spans == [(0, len as u64)] {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the download stopped at {spans:?} of {len}"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// The same window does hold a download that can be picked up again.
    #[test]
    fn a_download_that_can_resume_waits_ahead_of_the_reader() {
        let window = 64 << 10;
        let len = 1 << 20;
        let server = serve(body_of(len), ServerOpts::default());
        let mut reader = HttpReader::builder(server.url())
            .with_read_ahead(window)
            .open()
            .unwrap();
        assert!(reader.is_ranged());
        let mut first = [0u8; 1];
        reader.read_exact(&mut first).unwrap();
        std::thread::sleep(Duration::from_millis(300));
        let spans = reader.downloaded();
        assert_eq!(spans.len(), 1, "{spans:?}");
        assert!(spans[0].1 < len as u64, "it ran to the end: {spans:?}");
        // And the reader moving on lets it go on.
        let mut rest = Vec::new();
        reader.read_to_end(&mut rest).unwrap();
        assert_eq!(rest.len(), len - 1);
    }

    /// A download thread that ended — a panic under it — is an error to the
    /// read that waits, not a wait without end.
    #[test]
    fn a_read_is_told_when_the_download_thread_is_gone() {
        // A server that sends a thousand bytes and then nothing, cannot
        // resume, and is never given up on: the rest of the file will not
        // arrive, whatever the real thread does.
        let opts = ServerOpts {
            support_range: false,
            advertise_accept_ranges: false,
            stall_after: Some(1000),
            ..ServerOpts::default()
        };
        let server = serve(body_of(100_000), opts);
        let mut reader = HttpReader::builder(server.url())
            .with_timeout(None)
            .open()
            .unwrap();
        let mut first = [0u8; 1];
        reader.read_exact(&mut first).unwrap();
        // What the thread's guard does when the thread unwinds.
        drop(Running(Arc::clone(&reader.shared)));
        // Cached bytes are still read…
        reader.seek(SeekFrom::Start(0)).unwrap();
        reader.read_exact(&mut first).unwrap();
        // …and what the cache will never hold is an error, not a wait.
        reader.seek(SeekFrom::Start(50_000)).unwrap();
        let mut more = [0u8; 1];
        let told = reader
            .read_exact(&mut more)
            .expect_err("nothing is downloading it");
        assert!(told.to_string().contains("download thread ended"), "{told}");
    }

    /// The reader blocks; inside a multi-threaded runtime it says so, and
    /// the runtime's other tasks keep running while it waits.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn it_reads_from_inside_a_runtime() {
        let body = body_of(500_000);
        let server = serve(body.clone(), ServerOpts::default());
        let mut reader = open(server.url());
        let mut out = Vec::new();
        reader.read_to_end(&mut out).unwrap();
        assert!(out == body);
    }

    /// The point of it: a demuxer that wants `Read + Seek` reads a file off
    /// a server as it reads it off a disk.
    #[cfg(feature = "mp4-demux")]
    #[test]
    fn an_mp4_demuxer_reads_a_file_off_a_server() {
        use crate::elements::demux::Mp4Demux;
        let file = std::fs::read("tests/fixtures/tiny_h264_ac3.mp4").unwrap();
        let server = serve(file.clone(), ServerOpts::default());
        let reader = open(server.url());
        let len = reader.len();

        let mut remote = Mp4Demux::new(std::io::BufReader::new(reader), len).unwrap();
        let mut local = Mp4Demux::new(std::io::Cursor::new(file.clone()), len).unwrap();
        assert_eq!(remote.tracks().len(), local.tracks().len());
        let track = local.video_track_id().unwrap();
        assert_eq!(remote.video_track_id(), Some(track));
        let mut samples = 0;
        while let Some(here) = local.read_sample(track).unwrap() {
            let there = remote
                .read_sample(track)
                .unwrap()
                .expect("the same samples");
            assert_eq!(there.buffer.as_bytes(), here.buffer.as_bytes());
            assert_eq!(there.pts_ns, here.pts_ns);
            samples += 1;
        }
        assert!(remote.read_sample(track).unwrap().is_none());
        assert!(samples > 0);
    }
}
