//! TCP source and sink elements.
//!
//! Provides network-based streaming via TCP sockets.
//!
//! - [`TcpSrc`]: Reads data from a TCP connection (client or listener)
//! - [`TcpSink`]: Writes data to a TCP connection

use super::recv;
use crate::buffer::{Buffer, MemoryHandle};
use crate::element::{AsyncSource, ConsumeContext, ProduceContext, ProduceResult};
use crate::error::{Error, Result};
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::Metadata;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::os::fd::OwnedFd;
use std::time::Duration;

/// Mode of operation for TCP source.
#[derive(Debug, Clone)]
pub enum TcpMode {
    /// Connect to a remote address as a client.
    Client(SocketAddr),
    /// Listen on an address and accept one connection.
    Server(SocketAddr),
}

/// A TCP source that reads data from a network connection.
///
/// Can operate in two modes:
/// - **Client mode**: Connects to a remote TCP server
/// - **Server mode**: Listens for an incoming connection
///
/// # Example
///
/// ```rust,ignore
/// // Client mode - connect to a server
/// let src = TcpSrc::connect("127.0.0.1:8080")?;
///
/// // Server mode - wait for a connection
/// let src = TcpSrc::listen("0.0.0.0:8080")?;
/// ```
pub struct TcpSrc {
    name: String,
    stream: Option<TcpStream>,
    listener: Option<TcpListener>,
    mode: TcpMode,
    buffer_size: usize,
    connected: bool,
    /// A client connect under way, carried across `produce` calls (#639).
    connecting: Option<OwnedFd>,
    bytes_read: u64,
    sequence: u64,
    /// The caller's read timeout, measured across `produce` calls (#640).
    silence: Option<recv::Silence>,
    /// Arena for buffer allocation.
    output: OutputArena,
}

impl TcpSrc {
    /// Create a new TCP source in client mode.
    ///
    /// Does not connect immediately - connection happens on first `produce()` call.
    pub fn connect<A: ToSocketAddrs>(addr: A) -> Result<Self> {
        let addr = addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| Error::Config("invalid address".into()))?;

        Ok(Self {
            name: format!("tcpsrc-{}", addr),
            stream: None,
            listener: None,
            mode: TcpMode::Client(addr),
            buffer_size: 64 * 1024, // 64KB default
            connected: false,
            connecting: None,
            bytes_read: 0,
            sequence: 0,
            silence: None,
            output: OutputArena::new(defaults::SOURCE_SLOT_COUNT),
        })
    }

    /// Create a new TCP source in server mode.
    ///
    /// Binds immediately but does not accept - acceptance happens on first `produce()` call.
    pub fn listen<A: ToSocketAddrs>(addr: A) -> Result<Self> {
        let addr = addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| Error::Config("invalid address".into()))?;

        let listener = TcpListener::bind(addr)?;
        // The accept waits in `recv::readable_within`, never in `accept()`.
        listener.set_nonblocking(true)?;

        Ok(Self {
            name: format!("tcpsrc-listener-{}", addr),
            stream: None,
            listener: Some(listener),
            mode: TcpMode::Server(addr),
            buffer_size: 64 * 1024,
            connected: false,
            connecting: None,
            bytes_read: 0,
            sequence: 0,
            silence: None,
            output: OutputArena::new(defaults::SOURCE_SLOT_COUNT),
        })
    }

    /// Set the buffer size for reads.
    pub fn with_buffer_size(mut self, size: usize) -> Self {
        self.buffer_size = size;
        self
    }

    /// Set a custom name for this source.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// End the run when the peer sends nothing for `timeout`, counted from
    /// the connection or the last data.
    ///
    /// Without one the source waits for as long as the connection lasts.
    /// Either way it waits 100 ms at a time, so `stop()` and `abort()`
    /// reach it within that, whatever the timeout (#640: each wait used to
    /// be the whole timeout, and so was the time `stop()` could take).
    pub fn with_read_timeout(mut self, timeout: Duration) -> Self {
        self.silence = Some(recv::Silence::new(timeout));
        self
    }

    /// Get the number of bytes read so far.
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// Get the local address (if bound/connected).
    pub fn local_addr(&self) -> Option<SocketAddr> {
        self.stream
            .as_ref()
            .and_then(|s| s.local_addr().ok())
            .or_else(|| self.listener.as_ref().and_then(|l| l.local_addr().ok()))
    }

    /// Get the peer address (if connected).
    pub fn peer_addr(&self) -> Option<SocketAddr> {
        self.stream.as_ref().and_then(|s| s.peer_addr().ok())
    }

    /// Connect, or accept the one connection. `Ok(false)`: not connected
    /// within one [`recv::RECV_POLL`], and the next call carries on. Out of
    /// reach of `stop()`, `accept()` used to block until somebody connected
    /// (#572), and `connect()` until the kernel gave up on its SYN retries
    /// against a host that does not answer (#639).
    fn ensure_connected(&mut self) -> Result<bool> {
        if self.connected {
            return Ok(true);
        }
        let stream = match &self.mode {
            TcpMode::Client(addr) => {
                // One handshake, kept across calls: a connect started afresh
                // each call would fail a handshake slower than the poll.
                let fd = match self.connecting.take() {
                    Some(fd) => fd,
                    None => recv::start_connect(addr)?,
                };
                if !recv::connected_within(&fd, recv::RECV_POLL)? {
                    self.connecting = Some(fd);
                    return Ok(false);
                }
                TcpStream::from(fd)
            }
            TcpMode::Server(_) => {
                let listener = self
                    .listener
                    .as_ref()
                    .ok_or_else(|| Error::Pipeline("TCP listener is gone".into()))?;
                if !recv::readable_within(listener, recv::RECV_POLL)? {
                    return Ok(false);
                }
                match listener.accept() {
                    Ok((stream, _peer)) => stream,
                    // Readable, then gone (a reset before the accept).
                    Err(ref e) if recv::nothing_yet(e) => return Ok(false),
                    Err(e) => return Err(e.into()),
                }
            }
        };
        stream.set_nonblocking(false)?;
        stream.set_read_timeout(Some(recv::RECV_POLL))?;
        if let Some(silence) = &mut self.silence {
            silence.restart();
        }
        self.stream = Some(stream);
        self.connected = true;
        Ok(true)
    }
}

impl crate::element::Source for TcpSrc {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn produce(&mut self, ctx: &mut ProduceContext) -> Result<ProduceResult> {
        if !self.ensure_connected()? {
            return Ok(ProduceResult::WouldBlock);
        }

        let stream = self
            .stream
            .as_mut()
            .ok_or_else(|| Error::Pipeline("TCP stream not connected".into()))?;

        // With a read timeout, wait one slice of it; a peer silent for all
        // of it ends the run.
        if let Some(silence) = &self.silence
            && !recv::readable_within(&*stream, silence.slice())?
        {
            if !silence.expired() {
                return Ok(ProduceResult::WouldBlock);
            }
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!(
                    "{}: nothing received for {:?}",
                    self.name,
                    silence.timeout()
                ),
            )));
        }

        // Check if context has a buffer
        if ctx.has_buffer() {
            // Use the provided buffer from the context
            let output = ctx.output();
            match stream.read(output) {
                Ok(0) => {
                    // Connection closed
                    Ok(ProduceResult::Eos)
                }
                Ok(n) => {
                    self.bytes_read += n as u64;
                    if let Some(silence) = &mut self.silence {
                        silence.restart();
                    }
                    ctx.set_sequence(self.sequence);
                    self.sequence += 1;
                    Ok(ProduceResult::Produced(n))
                }
                Err(ref e) if recv::nothing_yet(e) => Ok(ProduceResult::WouldBlock),
                Err(e) => Err(Error::Io(e)),
            }
        } else {
            // No buffer provided, allocate from arena
            // Initialize arena lazily if needed
            let Some(mut slot) = self.output.try_acquire(self.buffer_size, "tcpsrc")? else {
                return Ok(ProduceResult::WouldBlock);
            };
            let slice = slot.data_mut();

            match stream.read(slice) {
                Ok(0) => {
                    // Connection closed
                    Ok(ProduceResult::Eos)
                }
                Ok(n) => {
                    self.bytes_read += n as u64;
                    if let Some(silence) = &mut self.silence {
                        silence.restart();
                    }
                    let seq = self.sequence;
                    self.sequence += 1;

                    let handle = MemoryHandle::with_len(slot, n);
                    let metadata = Metadata::from_sequence(seq);
                    Ok(ProduceResult::OwnBuffer(Buffer::new(handle, metadata)))
                }
                Err(ref e) if recv::nothing_yet(e) => Ok(ProduceResult::WouldBlock),
                Err(e) => Err(Error::Io(e)),
            }
        }
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Async TCP source for use with async runtimes.
pub struct AsyncTcpSrc {
    name: String,
    stream: Option<tokio::net::TcpStream>,
    listener: Option<tokio::net::TcpListener>,
    mode: TcpMode,
    buffer_size: usize,
    connected: bool,
    bytes_read: u64,
    sequence: u64,
    /// Arena for buffer allocation.
    output: OutputArena,
}

impl AsyncTcpSrc {
    /// Create a new async TCP source in client mode.
    pub fn connect<A: ToSocketAddrs>(addr: A) -> Result<Self> {
        let addr = addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| Error::Config("invalid address".into()))?;

        Ok(Self {
            name: format!("async-tcpsrc-{}", addr),
            stream: None,
            listener: None,
            mode: TcpMode::Client(addr),
            buffer_size: 64 * 1024,
            connected: false,
            bytes_read: 0,
            sequence: 0,
            output: OutputArena::new(defaults::SOURCE_SLOT_COUNT),
        })
    }

    /// Create a new async TCP source in server mode.
    pub async fn listen<A: ToSocketAddrs>(addr: A) -> Result<Self> {
        let addr = addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| Error::Config("invalid address".into()))?;

        let listener = tokio::net::TcpListener::bind(addr).await?;

        Ok(Self {
            name: format!("async-tcpsrc-listener-{}", addr),
            stream: None,
            listener: Some(listener),
            mode: TcpMode::Server(addr),
            buffer_size: 64 * 1024,
            connected: false,
            bytes_read: 0,
            sequence: 0,
            output: OutputArena::new(defaults::SOURCE_SLOT_COUNT),
        })
    }

    /// Set the buffer size for reads.
    pub fn with_buffer_size(mut self, size: usize) -> Self {
        self.buffer_size = size;
        self
    }

    /// Set a custom name for this source.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Get the number of bytes read so far.
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    async fn ensure_connected(&mut self) -> Result<()> {
        if self.connected {
            return Ok(());
        }

        match &self.mode {
            TcpMode::Client(addr) => {
                let stream = tokio::net::TcpStream::connect(addr).await?;
                self.stream = Some(stream);
            }
            TcpMode::Server(_) => {
                if let Some(ref listener) = self.listener {
                    let (stream, _peer) = listener.accept().await?;
                    self.stream = Some(stream);
                }
            }
        }

        self.connected = true;
        Ok(())
    }
}

impl AsyncSource for AsyncTcpSrc {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    async fn produce(&mut self, ctx: &mut ProduceContext<'_>) -> Result<ProduceResult> {
        use tokio::io::AsyncReadExt;

        self.ensure_connected().await?;

        let stream = self
            .stream
            .as_mut()
            .ok_or_else(|| Error::Pipeline("TCP stream not connected".into()))?;

        // Check if context has a buffer
        if ctx.has_buffer() {
            // Use the provided buffer from the context
            let output = ctx.output();
            match stream.read(output).await {
                Ok(0) => {
                    // Connection closed
                    Ok(ProduceResult::Eos)
                }
                Ok(n) => {
                    self.bytes_read += n as u64;
                    ctx.set_sequence(self.sequence);
                    self.sequence += 1;
                    Ok(ProduceResult::Produced(n))
                }
                Err(e) => Err(Error::Io(e)),
            }
        } else {
            // No buffer provided, allocate from arena
            // Initialize arena lazily if needed
            let Some(mut slot) = self.output.try_acquire(self.buffer_size, "tcpsrc")? else {
                return Ok(ProduceResult::WouldBlock);
            };
            let slice = slot.data_mut();

            match stream.read(slice).await {
                Ok(0) => {
                    // Connection closed
                    Ok(ProduceResult::Eos)
                }
                Ok(n) => {
                    self.bytes_read += n as u64;
                    let seq = self.sequence;
                    self.sequence += 1;

                    let handle = MemoryHandle::with_len(slot, n);
                    let metadata = Metadata::from_sequence(seq);
                    Ok(ProduceResult::OwnBuffer(Buffer::new(handle, metadata)))
                }
                Err(e) => Err(Error::Io(e)),
            }
        }
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// A TCP sink that writes data to a network connection.
///
/// Can operate in two modes:
/// - **Client mode**: Connects to a remote TCP server
/// - **Server mode**: Listens for an incoming connection
pub struct TcpSink {
    name: String,
    stream: Option<TcpStream>,
    listener: Option<TcpListener>,
    mode: TcpMode,
    connected: bool,
    bytes_written: u64,
    write_timeout: Option<Duration>,
}

impl TcpSink {
    /// Create a new TCP sink in client mode.
    pub fn connect<A: ToSocketAddrs>(addr: A) -> Result<Self> {
        let addr = addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| Error::Config("invalid address".into()))?;

        Ok(Self {
            name: format!("tcpsink-{}", addr),
            stream: None,
            listener: None,
            mode: TcpMode::Client(addr),
            connected: false,
            bytes_written: 0,
            write_timeout: None,
        })
    }

    /// Create a new TCP sink in server mode.
    pub fn listen<A: ToSocketAddrs>(addr: A) -> Result<Self> {
        let addr = addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| Error::Config("invalid address".into()))?;

        let listener = TcpListener::bind(addr)?;

        Ok(Self {
            name: format!("tcpsink-listener-{}", addr),
            stream: None,
            listener: Some(listener),
            mode: TcpMode::Server(addr),
            connected: false,
            bytes_written: 0,
            write_timeout: None,
        })
    }

    /// Set a custom name for this sink.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Set the write timeout.
    pub fn with_write_timeout(mut self, timeout: Duration) -> Self {
        self.write_timeout = Some(timeout);
        self
    }

    /// Get the number of bytes written so far.
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Get the local address (if bound/connected).
    pub fn local_addr(&self) -> Option<SocketAddr> {
        self.stream
            .as_ref()
            .and_then(|s| s.local_addr().ok())
            .or_else(|| self.listener.as_ref().and_then(|l| l.local_addr().ok()))
    }

    /// Get the peer address (if connected).
    pub fn peer_addr(&self) -> Option<SocketAddr> {
        self.stream.as_ref().and_then(|s| s.peer_addr().ok())
    }

    fn ensure_connected(&mut self) -> Result<()> {
        if self.connected {
            return Ok(());
        }

        match &self.mode {
            TcpMode::Client(addr) => {
                let stream = TcpStream::connect(addr)?;
                if let Some(timeout) = self.write_timeout {
                    stream.set_write_timeout(Some(timeout))?;
                }
                self.stream = Some(stream);
            }
            TcpMode::Server(_) => {
                if let Some(ref listener) = self.listener {
                    let (stream, _peer) = listener.accept()?;
                    if let Some(timeout) = self.write_timeout {
                        stream.set_write_timeout(Some(timeout))?;
                    }
                    self.stream = Some(stream);
                }
            }
        }

        self.connected = true;
        Ok(())
    }
}

impl crate::element::Sink for TcpSink {
    fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
        self.ensure_connected()?;

        let stream = self
            .stream
            .as_mut()
            .ok_or_else(|| Error::Pipeline("TCP stream not connected".into()))?;

        let data = ctx.input();
        stream.write_all(data)?;
        self.bytes_written += data.len() as u64;

        Ok(())
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Async TCP sink for use with async runtimes.
pub struct AsyncTcpSink {
    name: String,
    stream: Option<tokio::net::TcpStream>,
    listener: Option<tokio::net::TcpListener>,
    mode: TcpMode,
    connected: bool,
    bytes_written: u64,
}

impl AsyncTcpSink {
    /// Create a new async TCP sink in client mode.
    pub fn connect<A: ToSocketAddrs>(addr: A) -> Result<Self> {
        let addr = addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| Error::Config("invalid address".into()))?;

        Ok(Self {
            name: format!("async-tcpsink-{}", addr),
            stream: None,
            listener: None,
            mode: TcpMode::Client(addr),
            connected: false,
            bytes_written: 0,
        })
    }

    /// Create a new async TCP sink in server mode.
    pub async fn listen<A: ToSocketAddrs>(addr: A) -> Result<Self> {
        let addr = addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| Error::Config("invalid address".into()))?;

        let listener = tokio::net::TcpListener::bind(addr).await?;

        Ok(Self {
            name: format!("async-tcpsink-listener-{}", addr),
            stream: None,
            listener: Some(listener),
            mode: TcpMode::Server(addr),
            connected: false,
            bytes_written: 0,
        })
    }

    /// Set a custom name for this sink.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Get the number of bytes written so far.
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    async fn ensure_connected(&mut self) -> Result<()> {
        if self.connected {
            return Ok(());
        }

        match &self.mode {
            TcpMode::Client(addr) => {
                let stream = tokio::net::TcpStream::connect(addr).await?;
                self.stream = Some(stream);
            }
            TcpMode::Server(_) => {
                if let Some(ref listener) = self.listener {
                    let (stream, _peer) = listener.accept().await?;
                    self.stream = Some(stream);
                }
            }
        }

        self.connected = true;
        Ok(())
    }

    /// Write a buffer asynchronously.
    pub async fn write(&mut self, buffer: &Buffer) -> Result<()> {
        let ctx = ConsumeContext::new(buffer);
        <Self as crate::element::AsyncSink>::consume(self, &ctx).await
    }
}

impl crate::element::AsyncSink for AsyncTcpSink {
    async fn consume(&mut self, ctx: &ConsumeContext<'_>) -> Result<()> {
        use tokio::io::AsyncWriteExt;

        self.ensure_connected().await?;

        let stream = self
            .stream
            .as_mut()
            .ok_or_else(|| Error::Pipeline("TCP stream not connected".into()))?;

        let data = ctx.input();
        stream.write_all(data).await?;
        self.bytes_written += data.len() as u64;

        Ok(())
    }

    fn name(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::element::Source;
    use crate::memory::SharedArena;
    use std::thread;

    #[test]
    fn test_tcp_client_mode_creation() {
        let src = TcpSrc::connect("127.0.0.1:0").unwrap();
        assert!(src.name.contains("tcpsrc"));
        assert!(!src.connected);
    }

    #[test]
    fn test_tcp_server_mode_creation() {
        let src = TcpSrc::listen("127.0.0.1:0").unwrap();
        assert!(src.name.contains("tcpsrc-listener"));
        assert!(!src.connected);
        // Should have a listener bound
        assert!(src.local_addr().is_some());
    }

    #[test]
    fn test_tcp_sink_creation() {
        let sink = TcpSink::connect("127.0.0.1:0").unwrap();
        assert!(sink.name.contains("tcpsink"));
        assert!(!sink.connected);
    }

    #[test]
    fn test_tcp_roundtrip() {
        use std::sync::OnceLock;

        fn test_arena() -> &'static SharedArena {
            static ARENA: OnceLock<SharedArena> = OnceLock::new();
            ARENA.get_or_init(|| SharedArena::new(1024, 16).unwrap())
        }

        // Create a server source
        let mut src = TcpSrc::listen("127.0.0.1:0").unwrap();
        let addr = src.local_addr().unwrap();

        // Spawn a client in another thread to send data
        let handle = thread::spawn(move || {
            let mut stream = TcpStream::connect(addr).unwrap();
            stream.write_all(b"hello world").unwrap();
            // Close the connection
            drop(stream);
        });

        // Read from the source using the new context-based API
        let slot = test_arena().acquire().unwrap();
        let mut ctx = ProduceContext::new(slot);
        let result = src.produce(&mut ctx).unwrap();

        match result {
            ProduceResult::Produced(n) => {
                let buffer = ctx.finalize(n);
                assert_eq!(buffer.as_bytes(), b"hello world");
            }
            _ => panic!("expected Produced result"),
        }

        // Next read should return Eos (connection closed)
        let slot2 = test_arena().acquire().unwrap();
        let mut ctx2 = ProduceContext::new(slot2);
        let next = src.produce(&mut ctx2).unwrap();
        assert!(matches!(next, ProduceResult::Eos));

        handle.join().unwrap();
    }

    #[test]
    fn test_tcp_sink_roundtrip() {
        use crate::element::Sink;
        use std::io::Read;
        use std::sync::OnceLock;

        fn test_arena() -> &'static SharedArena {
            static ARENA: OnceLock<SharedArena> = OnceLock::new();
            ARENA.get_or_init(|| SharedArena::new(1024, 16).unwrap())
        }

        // Create a server that will receive data
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        // Spawn receiver
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            stream.read_to_end(&mut buf).unwrap();
            buf
        });

        // Create sink and send data
        let mut sink = TcpSink::connect(addr).unwrap();
        let mut slot = test_arena().acquire().unwrap();
        slot.data_mut()[..11].copy_from_slice(b"hello world");
        let handle_mem = crate::buffer::MemoryHandle::with_len(slot, 11);
        let buffer = Buffer::new(handle_mem, Metadata::default());
        let ctx = ConsumeContext::new(&buffer);
        sink.consume(&ctx).unwrap();

        // Close connection
        drop(sink);

        // Verify received data
        let received = handle.join().unwrap();
        assert_eq!(received, b"hello world");
    }

    #[test]
    fn test_tcp_with_buffer_size() {
        let src = TcpSrc::connect("127.0.0.1:0")
            .unwrap()
            .with_buffer_size(1024);
        assert_eq!(src.buffer_size, 1024);
    }

    #[test]
    fn test_tcp_with_name() {
        let src = TcpSrc::connect("127.0.0.1:0")
            .unwrap()
            .with_name("my-tcp-source");
        assert_eq!(src.name(), "my-tcp-source");
    }

    /// With a read timeout, each `produce` still comes back within the poll,
    /// and the run ends once the peer has been silent for the timeout (#640).
    /// The first call used to wait the whole timeout, and so did `stop()`.
    #[test]
    fn a_read_timeout_ends_the_run_after_short_waits() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        // Connected (the listener queues it) and never sent anything.
        let mut src = TcpSrc::connect(listener.local_addr().unwrap())
            .unwrap()
            .with_read_timeout(Duration::from_secs(1));
        let started = std::time::Instant::now();
        loop {
            let call = std::time::Instant::now();
            let mut ctx = ProduceContext::without_buffer();
            let result = src.produce(&mut ctx);
            assert!(
                call.elapsed() < Duration::from_millis(500),
                "one produce waited {:?}",
                call.elapsed()
            );
            match result {
                Ok(ProduceResult::WouldBlock) => {
                    assert!(started.elapsed() < Duration::from_secs(5), "never ended");
                }
                Err(Error::Io(e)) => {
                    assert_eq!(e.kind(), std::io::ErrorKind::TimedOut);
                    assert!(e.to_string().contains("nothing received for 1s"), "{e}");
                    assert!(started.elapsed() >= Duration::from_secs(1));
                    break;
                }
                other => panic!("expected WouldBlock, then the timeout; got {other:?}"),
            }
        }
    }

    /// A read timeout too long for a `timespec` waits, and does not fail the
    /// run: the accept's wait used to refuse it with `EINVAL` (#640).
    #[test]
    fn a_read_timeout_of_duration_max_is_not_an_error() {
        let mut src = TcpSrc::listen("127.0.0.1:0")
            .unwrap()
            .with_read_timeout(Duration::MAX);
        let mut client = TcpStream::connect(src.local_addr().unwrap()).unwrap();
        client.write_all(b"hi").unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            let mut ctx = ProduceContext::without_buffer();
            match src.produce(&mut ctx) {
                Ok(ProduceResult::OwnBuffer(buffer)) => {
                    assert_eq!(buffer.as_bytes(), b"hi");
                    break;
                }
                Ok(ProduceResult::WouldBlock) if std::time::Instant::now() < deadline => {}
                other => panic!("expected the data, got {other:?}"),
            }
        }
    }

    /// A loopback listener that answers no new connection, and the
    /// connections that make it so. A backlog of zero holds one connection;
    /// with that one never accepted, Linux drops every further SYN, and a
    /// client's connect waits out the kernel's SYN retries.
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

    /// A connect that gets no answer is one handshake, carried on across
    /// `produce` calls that each come back within the poll, and it completes
    /// once the listener makes room (#639). `produce` used to block in
    /// `TcpStream::connect` until the kernel gave up on its SYN retries.
    #[test]
    fn a_connect_that_gets_no_answer_is_kept_across_calls() {
        let Some((listener, _queued)) = a_listener_that_answers_no_one() else {
            return;
        };
        let mut src = TcpSrc::connect(listener.local_addr().unwrap()).unwrap();
        let mut handshake = None;
        for _ in 0..2 {
            let call = std::time::Instant::now();
            let mut ctx = ProduceContext::without_buffer();
            assert!(matches!(
                src.produce(&mut ctx),
                Ok(ProduceResult::WouldBlock)
            ));
            assert!(call.elapsed() < Duration::from_secs(1));
            // The handshake's own port, fixed when it started: a new socket
            // could reuse the fd number, but a new connect takes a new port.
            let local = rustix::net::getsockname(src.connecting.as_ref().expect("a handshake"))
                .and_then(SocketAddr::try_from)
                .unwrap();
            assert_eq!(
                *handshake.get_or_insert(local),
                local,
                "the connect restarted"
            );
        }

        // Room in the accept queue: the next SYN retry gets through. Linux
        // retries after 1 s, 3 s and 7 s, so the deadline covers three.
        listener.set_nonblocking(true).unwrap();
        while listener.accept().is_ok() {}
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while !src.connected {
            assert!(std::time::Instant::now() < deadline, "never connected");
            let mut ctx = ProduceContext::without_buffer();
            assert!(matches!(
                src.produce(&mut ctx),
                Ok(ProduceResult::WouldBlock)
            ));
        }
        assert!(src.connecting.is_none());
        assert!(src.peer_addr().is_some());
    }

    /// A refused connect still fails the run: the handshake no longer waits
    /// in `connect()`, and its failure must not become a wait (#639).
    #[test]
    fn a_refused_connect_is_an_error_not_a_wait() {
        let port = {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().port()
        };
        let mut src = TcpSrc::connect(("127.0.0.1", port)).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        loop {
            let mut ctx = ProduceContext::without_buffer();
            match src.produce(&mut ctx) {
                Ok(ProduceResult::WouldBlock) if std::time::Instant::now() < deadline => {}
                Err(Error::Io(e)) => {
                    assert_eq!(e.kind(), std::io::ErrorKind::ConnectionRefused);
                    break;
                }
                other => panic!("expected a refused connect, got {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn test_async_tcp_roundtrip() {
        use std::sync::OnceLock;
        use tokio::io::AsyncWriteExt;

        fn test_arena() -> &'static SharedArena {
            static ARENA: OnceLock<SharedArena> = OnceLock::new();
            ARENA.get_or_init(|| SharedArena::new(1024, 16).unwrap())
        }

        // Create async server source
        let mut src = AsyncTcpSrc::listen("127.0.0.1:0").await.unwrap();
        let _addr = match &src.mode {
            TcpMode::Server(a) => *a,
            _ => panic!("expected server mode"),
        };
        // Get the actual bound address from the listener
        let actual_addr = src.listener.as_ref().unwrap().local_addr().unwrap();

        // Spawn client task
        let client = tokio::spawn(async move {
            let mut stream = tokio::net::TcpStream::connect(actual_addr).await.unwrap();
            stream.write_all(b"async hello").await.unwrap();
            stream.shutdown().await.unwrap();
        });

        // Read from async source using the new context-based API
        let slot = test_arena().acquire().unwrap();
        let mut ctx = ProduceContext::new(slot);
        let result = src.produce(&mut ctx).await.unwrap();

        match result {
            ProduceResult::Produced(n) => {
                let buffer = ctx.finalize(n);
                assert_eq!(buffer.as_bytes(), b"async hello");
            }
            _ => panic!("expected Produced result"),
        }

        client.await.unwrap();
    }
}
