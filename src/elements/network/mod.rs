//! Network transport elements.
//!
//! - [`TcpSrc`], [`AsyncTcpSrc`], [`AsyncTcpSink`]: TCP socket I/O
//! - [`UdpSrc`], [`UdpSink`]: UDP datagram I/O
//! - [`UnixSrc`], [`UnixSink`]: Unix domain socket I/O
//! - [`UdpMulticastSrc`], [`UdpMulticastSink`]: UDP multicast
//! - `HttpSrc`, `HttpCacheSrc`, `HttpSink`, `HttpClient`: HTTP (requires `http` feature)
//! - `WebSocketSrc`, `WebSocketSink`: WebSocket (requires `websocket` feature)
//! - `ZenohSrc`, `ZenohSink`: Zenoh pub/sub (requires `zenoh` feature)

// Used by the two things that reconnect: the RTSP session and the HLS source.
#[cfg(any(feature = "rtsp", feature = "hls"))]
pub(crate) mod backoff;
mod multicast;
pub(crate) mod recv;
mod send;
mod tcp;
mod udp;
mod unix;

#[cfg(feature = "http")]
pub(crate) mod http;
#[cfg(feature = "http")]
mod http_cache;
#[cfg(feature = "http")]
pub(crate) mod http_client;
#[cfg(feature = "http")]
mod http_reader;

#[cfg(feature = "websocket")]
mod websocket;

#[cfg(feature = "zenoh")]
pub use parallax_core::media_key;

#[cfg(feature = "zenoh")]
mod zenoh;

#[cfg(feature = "zenoh")]
pub mod zenoh_wire;

// TCP
pub use tcp::{AsyncTcpSink, AsyncTcpSrc, TcpMode, TcpSrc};

// UDP
pub use udp::{AsyncUdpSink, AsyncUdpSrc, UdpSink, UdpSrc};

// Unix domain sockets
pub use unix::{UnixMode, UnixSink, UnixSrc};

// Multicast
pub use multicast::{UdpMulticastSink, UdpMulticastSrc, UdpMulticastStats};

// HTTP (feature-gated)
#[cfg(feature = "http")]
pub use http::{HttpMethod, HttpSink, HttpSinkStats, HttpSrc, HttpSrcBuilder};
#[cfg(feature = "http")]
pub use http_cache::{HttpCacheSrc, HttpCacheSrcBuilder};
#[cfg(feature = "http")]
pub use http_client::{
    BodyChunk, HttpClient, HttpClientBuilder, HttpRequest, HttpResponse, redact_url,
};
#[cfg(feature = "http")]
pub use http_reader::{HttpReader, HttpReaderBuilder};

// WebSocket (feature-gated)
#[cfg(feature = "websocket")]
pub use websocket::{WebSocketSink, WebSocketSrc, WebSocketStats, WsMessageType};

// Zenoh (feature-gated)
#[cfg(feature = "zenoh")]
pub use media_key::MediaKeyShape;
#[cfg(feature = "zenoh-unstable")]
pub use zenoh::ZenohReliability;
#[cfg(feature = "zenoh")]
pub use zenoh::{
    PublisherLoss, WireProfile, ZenohCongestionControl, ZenohDemandEvent, ZenohPriority,
    ZenohQuerier, ZenohQuery, ZenohQueryable, ZenohSink, ZenohSinkHandle, ZenohSrc, ZenohSrcHandle,
    ZenohStats,
};
#[cfg(feature = "zenoh")]
pub use zenoh::{ZENOH_CONFIG_ENV, session_config, shared_session};
#[cfg(feature = "zenoh")]
pub use zenoh_wire::{WireFormat, WireMetadata};
