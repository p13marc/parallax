//! Services that listen: what a pipeline's output is fetched *from*.
//!
//! Not elements. A server has no pads, no buffers and no caps, and it
//! outlives any one pipeline — several may publish through it, and it may
//! be up before the first and after the last. So it lives here, beside
//! `memory` and `control`, and elements that need one are handed it.
//!
//! - [`HttpServer`] (feature `http-server`): HTTP/1.1 on tokio, routes to
//!   handlers over parallax's own [`Request`] and [`Response`].

mod http;

pub use http::{
    Cors, DEFAULT_MAX_BODY, DEFAULT_READ_TIMEOUT, HttpServer, HttpServerHandle, HttpServerStats,
    Method, Request, Response, RouteHandler, StaticBytes,
};
