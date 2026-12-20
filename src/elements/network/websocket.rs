//! WebSocket source and sink elements.
//!
//! Provides WebSocket-based bidirectional communication.
//!
//! - [`WebSocketSrc`]: Receives messages from a WebSocket connection
//! - [`WebSocketSink`]: Sends messages to a WebSocket connection
//!
//! Note: These elements use `tungstenite` for WebSocket protocol support.
//!
//! Requires the `websocket` feature flag.

#![cfg(feature = "websocket")]

use crate::buffer::{Buffer, MemoryHandle};
use crate::element::{AsyncSink, ConsumeContext, ProduceContext, ProduceResult, Source};
use crate::error::{Error, Result};
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::Metadata;
use std::net::TcpStream;
use tungstenite::stream::MaybeTlsStream;
use tungstenite::{Bytes, Message, WebSocket, connect};

/// Message type for WebSocket communication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WsMessageType {
    /// Binary message
    Binary,
    /// Text message
    Text,
}

/// A WebSocket source that receives messages from a WebSocket server.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::WebSocketSrc;
///
/// let mut src = WebSocketSrc::connect("ws://localhost:8080/stream")?;
/// while let Some(buffer) = src.produce()? {
///     // Process received messages
/// }
/// ```
pub struct WebSocketSrc {
    name: String,
    url: String,
    socket: Option<WebSocket<MaybeTlsStream<TcpStream>>>,
    connected: bool,
    bytes_read: u64,
    messages_received: u64,
    sequence: u64,
    output: OutputArena,
}

impl WebSocketSrc {
    /// Create a new WebSocket source.
    ///
    /// Does not connect immediately - connection happens on first `produce()` call.
    pub fn new(url: impl Into<String>) -> Result<Self> {
        let url = url.into();
        Ok(Self {
            name: format!("wssrc-{}", &url[..url.len().min(30)]),
            url,
            socket: None,
            connected: false,
            bytes_read: 0,
            messages_received: 0,
            sequence: 0,
            output: OutputArena::new(defaults::SOURCE_SLOT_COUNT)
                .with_min_slot_size(defaults::NETWORK_SLOT_SIZE)
                .grow_to_fit(),
        })
    }

    /// Create and immediately connect to a WebSocket server.
    pub fn connect(url: impl Into<String>) -> Result<Self> {
        let mut src = Self::new(url)?;
        src.ensure_connected()?;
        Ok(src)
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Get the URL.
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Get the number of bytes received.
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// Get the number of messages received.
    pub fn messages_received(&self) -> u64 {
        self.messages_received
    }

    /// Check if connected.
    pub fn is_connected(&self) -> bool {
        self.connected
    }

    /// Get statistics.
    pub fn stats(&self) -> WebSocketStats {
        WebSocketStats {
            bytes_transferred: self.bytes_read,
            messages: self.messages_received,
        }
    }

    /// Close the WebSocket connection.
    pub fn close(&mut self) -> Result<()> {
        if let Some(ref mut socket) = self.socket {
            socket
                .close(None)
                .map_err(|e| Error::Element(format!("close error: {}", e)))?;
        }
        self.connected = false;
        Ok(())
    }

    fn ensure_connected(&mut self) -> Result<()> {
        if self.connected {
            return Ok(());
        }

        let (socket, _response) = connect(self.url.as_str())
            .map_err(|e| Error::Element(format!("WebSocket connect error: {}", e)))?;

        self.socket = Some(socket);
        self.connected = true;
        Ok(())
    }

    /// Copy one received message payload into an arena buffer.
    ///
    /// `None` means no output slot was free. The message is already off the
    /// socket, so it is lost — but a WebSocket source that died on a full arena
    /// would lose the rest of the stream with it.
    fn buffer_from_message(&mut self, data: &[u8]) -> Result<Option<Buffer>> {
        // A message has no MTU, so the arena grows to whatever arrives; the
        // explicit oversize check this replaces is now `acquire`'s job.
        let Some(mut slot) = self.output.try_acquire(data.len(), "websocketsrc")? else {
            return Ok(None);
        };

        // Counters advance only once the slot is secured, or a dropped message
        // leaves a permanent hole in the sequence.
        self.bytes_read += data.len() as u64;
        self.messages_received += 1;
        let seq = self.sequence;
        self.sequence += 1;

        slot.data_mut()[..data.len()].copy_from_slice(data);

        let handle = MemoryHandle::with_len(slot, data.len());
        Ok(Some(Buffer::new(handle, Metadata::from_sequence(seq))))
    }
}

impl Source for WebSocketSrc {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        self.ensure_connected()?;

        loop {
            let socket = self
                .socket
                .as_mut()
                .ok_or_else(|| Error::Element("not connected".into()))?;

            match socket.read() {
                Ok(Message::Binary(data)) => {
                    let Some(buffer) = self.buffer_from_message(&data)? else {
                        return Ok(ProduceResult::WouldBlock);
                    };
                    return Ok(ProduceResult::OwnBuffer(buffer));
                }
                Ok(Message::Text(text)) => {
                    let Some(buffer) = self.buffer_from_message(text.as_bytes())? else {
                        return Ok(ProduceResult::WouldBlock);
                    };
                    return Ok(ProduceResult::OwnBuffer(buffer));
                }
                Ok(Message::Close(_)) => {
                    self.connected = false;
                    return Ok(ProduceResult::Eos);
                }
                Ok(Message::Ping(data)) => {
                    // Respond to ping with pong
                    let _ = socket.send(Message::Pong(data));
                    continue;
                }
                Ok(Message::Pong(_)) => {
                    // Ignore pong messages
                    continue;
                }
                Ok(Message::Frame(_)) => {
                    // Raw frame, skip
                    continue;
                }
                Err(tungstenite::Error::ConnectionClosed) => {
                    self.connected = false;
                    return Ok(ProduceResult::Eos);
                }
                Err(e) => {
                    return Err(Error::Element(format!("WebSocket read error: {}", e)));
                }
            }
        }
    }
}

impl WebSocketSrc {
    /// Get the element name.
    pub fn name(&self) -> &str {
        &self.name
    }
}

impl Drop for WebSocketSrc {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// A WebSocket sink that sends messages to a WebSocket server.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::{WebSocketSink, WsMessageType};
///
/// let mut sink = WebSocketSink::connect("ws://localhost:8080/stream")?;
/// sink.consume(buffer)?;
/// ```
pub struct WebSocketSink {
    name: String,
    url: String,
    socket: Option<WebSocket<MaybeTlsStream<TcpStream>>>,
    message_type: WsMessageType,
    connected: bool,
    bytes_written: u64,
    messages_sent: u64,
}

impl WebSocketSink {
    /// Create a new WebSocket sink.
    ///
    /// Does not connect immediately - connection happens on first `consume()` call.
    pub fn new(url: impl Into<String>) -> Result<Self> {
        let url = url.into();
        Ok(Self {
            name: format!("wssink-{}", &url[..url.len().min(30)]),
            url,
            socket: None,
            message_type: WsMessageType::Binary,
            connected: false,
            bytes_written: 0,
            messages_sent: 0,
        })
    }

    /// Create and immediately connect to a WebSocket server.
    pub fn connect(url: impl Into<String>) -> Result<Self> {
        let mut sink = Self::new(url)?;
        sink.ensure_connected()?;
        Ok(sink)
    }

    /// Set the message type (binary or text).
    pub fn with_message_type(mut self, msg_type: WsMessageType) -> Self {
        self.message_type = msg_type;
        self
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Get the URL.
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Get the number of bytes sent.
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Get the number of messages sent.
    pub fn messages_sent(&self) -> u64 {
        self.messages_sent
    }

    /// Check if connected.
    pub fn is_connected(&self) -> bool {
        self.connected
    }

    /// Get statistics.
    pub fn stats(&self) -> WebSocketStats {
        WebSocketStats {
            bytes_transferred: self.bytes_written,
            messages: self.messages_sent,
        }
    }

    /// Send a ping message.
    pub fn ping(&mut self) -> Result<()> {
        if let Some(ref mut socket) = self.socket {
            socket
                .send(Message::Ping(Bytes::new()))
                .map_err(|e| Error::Element(format!("ping error: {}", e)))?;
        }
        Ok(())
    }

    /// Close the WebSocket connection.
    pub fn close(&mut self) -> Result<()> {
        if let Some(ref mut socket) = self.socket {
            socket
                .close(None)
                .map_err(|e| Error::Element(format!("close error: {}", e)))?;
        }
        self.connected = false;
        Ok(())
    }

    fn ensure_connected(&mut self) -> Result<()> {
        if self.connected {
            return Ok(());
        }

        let (socket, _response) = connect(self.url.as_str())
            .map_err(|e| Error::Element(format!("WebSocket connect error: {}", e)))?;

        self.socket = Some(socket);
        self.connected = true;
        Ok(())
    }

    /// Get the element name.
    pub fn name(&self) -> &str {
        &self.name
    }
}

impl AsyncSink for WebSocketSink {
    /// The blocking tungstenite connect/send runs on tokio's blocking pool
    /// (#172): the socket moves into the closure and back, so a peer that
    /// stops reading stalls this element's future — and one pool thread —
    /// instead of a runtime worker.
    async fn consume(&mut self, ctx: &ConsumeContext<'_>) -> Result<()> {
        let data = ctx.input();
        let len = data.len() as u64;

        // The message is the buffer's own memory, lent (#381); it was a
        // copy of the payload into a `Vec`, per message. The send is
        // awaited here and the message dropped with it, so the slot is
        // back when this returns. The exception is this future being
        // dropped mid-send, which only `abort()` does: the blocking task
        // then keeps the message until its write returns.
        let lent = ctx.buffer().lend();
        let message = match self.message_type {
            WsMessageType::Binary => Message::Binary(lent),
            // Text has to be UTF-8, which is checked where it lies. What is
            // not is sent as it always was: repaired, in a copy.
            WsMessageType::Text => match tungstenite::Utf8Bytes::try_from(lent) {
                Ok(text) => Message::Text(text),
                Err(_) => Message::text(String::from_utf8_lossy(data).into_owned()),
            },
        };

        let taken = self.socket.take();
        let url = self.url.clone();
        let (socket, result) = tokio::task::spawn_blocking(move || {
            let mut socket = match taken {
                Some(socket) => socket,
                None => match connect(url.as_str()) {
                    Ok((socket, _response)) => socket,
                    Err(e) => {
                        return (
                            None,
                            Err(Error::Element(format!("WebSocket connect error: {}", e))),
                        );
                    }
                },
            };
            let result = socket
                .send(message)
                .map_err(|e| Error::Element(format!("WebSocket send error: {}", e)));
            (Some(socket), result)
        })
        .await
        .map_err(|e| Error::Element(format!("websocket sink task join error: {}", e)))?;

        self.socket = socket;
        self.connected = self.socket.is_some();
        result?;

        self.bytes_written += len;
        self.messages_sent += 1;

        Ok(())
    }

    /// Send the Close frame (#221).
    ///
    /// `close()` is blocking tungstenite, so it goes to the blocking pool for
    /// the same reason `consume` does — and the socket has to come back, or
    /// `Drop` would try to close a socket this already closed. Before this
    /// hook existed, `Drop` was the only close path: a peer learned the stream
    /// had ended only when the TCP connection dropped, with no status code.
    async fn finish(&mut self, _reason: crate::pipeline::EndReason) -> Result<()> {
        let Some(mut socket) = self.socket.take() else {
            self.connected = false;
            return Ok(());
        };
        let result = tokio::task::spawn_blocking(move || {
            socket
                .close(None)
                .map_err(|e| Error::Element(format!("close error: {}", e)))
        })
        .await
        .map_err(|e| Error::Element(format!("websocket sink close join error: {}", e)))?;
        self.connected = false;
        result
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Last-resort close for the paths no hook runs on (`abort()`, a `start()`
/// that fails after spawning, #623); the real one is [`AsyncSink::finish`]
/// (#221), which took the socket, so this is a no-op after a normal end.
impl Drop for WebSocketSink {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// Statistics for WebSocket elements.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct WebSocketStats {
    /// Total bytes transferred.
    pub bytes_transferred: u64,
    /// Total messages transferred.
    pub messages: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A server that takes one connection and hands back what it read.
    fn listen() -> (String, std::sync::mpsc::Receiver<Message>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("ws://{}/", listener.local_addr().unwrap());
        let (messages, received) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut socket = tungstenite::accept(stream).unwrap();
            while let Ok(message) = socket.read() {
                if messages.send(message).is_err() {
                    return;
                }
            }
        });
        (url, received)
    }

    fn buffer_of(arena: &crate::memory::SharedArena, bytes: &[u8]) -> crate::buffer::Buffer {
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..bytes.len()].copy_from_slice(bytes);
        crate::buffer::Buffer::new(
            crate::buffer::MemoryHandle::with_len(slot, bytes.len()),
            crate::metadata::Metadata::new(),
        )
    }

    /// A message is the buffer's bytes — sent from the slot, which the
    /// sink has let go of by the time `consume` returns: with an arena of
    /// one slot, the next buffer can only be made if it has.
    #[tokio::test]
    async fn a_binary_message_is_the_buffer_and_the_slot_comes_back() {
        let (url, received) = listen();
        let mut sink = WebSocketSink::new(url).unwrap();
        let arena = crate::memory::SharedArena::new(64 * 1024, 1).unwrap();

        for n in 0..3u8 {
            let body: Vec<u8> = (0..40_000u32)
                .map(|i| (i as u8).wrapping_mul(n + 1))
                .collect();
            let buffer = buffer_of(&arena, &body);
            sink.consume(&ConsumeContext::new(&buffer)).await.unwrap();
            drop(buffer);
            arena.reclaim();

            let message = received
                .recv_timeout(std::time::Duration::from_secs(10))
                .unwrap();
            assert!(matches!(&message, Message::Binary(got) if got[..] == body[..]));
        }
        assert_eq!(sink.messages_sent(), 3);
        assert_eq!(sink.stats().bytes_transferred, 120_000);
    }

    /// Text that is UTF-8 goes as it is. Text that is not goes as it
    /// always did: with the bytes that are not replaced.
    #[tokio::test]
    async fn text_is_sent_as_it_is_or_repaired() {
        let (url, received) = listen();
        let mut sink = WebSocketSink::new(url)
            .unwrap()
            .with_message_type(WsMessageType::Text);
        let arena = crate::memory::SharedArena::new(1024, 2).unwrap();

        let cases: [(&[u8], &str); 2] = [
            ("hé, wörld — ok".as_bytes(), "hé, wörld — ok"),
            (b"ok \xff\xfe then more", "ok \u{fffd}\u{fffd} then more"),
        ];
        for (bytes, expected) in cases {
            let buffer = buffer_of(&arena, bytes);
            sink.consume(&ConsumeContext::new(&buffer)).await.unwrap();
            let message = received
                .recv_timeout(std::time::Duration::from_secs(10))
                .unwrap();
            assert!(
                matches!(&message, Message::Text(text) if text.as_str() == expected),
                "{message:?}"
            );
        }
    }

    #[test]
    fn test_websocket_src_creation() {
        let src = WebSocketSrc::new("ws://localhost:8080").unwrap();
        assert_eq!(src.url(), "ws://localhost:8080");
        assert!(!src.is_connected());
    }

    #[test]
    fn test_websocket_sink_creation() {
        let sink = WebSocketSink::new("ws://localhost:8080").unwrap();
        assert_eq!(sink.url(), "ws://localhost:8080");
        assert!(!sink.is_connected());
    }

    #[test]
    fn test_websocket_sink_message_type() {
        let sink = WebSocketSink::new("ws://localhost:8080")
            .unwrap()
            .with_message_type(WsMessageType::Text);

        assert_eq!(sink.message_type, WsMessageType::Text);
    }

    #[test]
    fn test_websocket_src_with_name() {
        let src = WebSocketSrc::new("ws://localhost:8080")
            .unwrap()
            .with_name("my-ws-source");

        assert_eq!(src.name(), "my-ws-source");
    }

    #[test]
    fn test_websocket_stats_default() {
        let stats = WebSocketStats::default();
        assert_eq!(stats.bytes_transferred, 0);
        assert_eq!(stats.messages, 0);
    }
}
