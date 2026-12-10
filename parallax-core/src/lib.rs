//! The OS-free half of Parallax.
//!
//! Everything in this crate is arithmetic over bytes and plain data: what a
//! buffer's [`metadata`] says, what a [`format`](mod@format) is, how to read an encoded
//! bitstream's headers ([`codec`]), what crosses a wire and how ([`wire`]),
//! how a frame is laid out and coloured on screen ([`video`]), timed text
//! ([`subtitle`]), HLS playlists ([`m3u8`]) and what an `@media` key says about
//! its payload ([`media_key`]).
//!
//! None of it names an operating system — no file descriptors, no memory
//! mapping, no async runtime — so it builds for `wasm32-unknown-unknown`, and
//! a browser consumer of a parallax stream links the same parsers, the same
//! wire schema and the same colour maths as the engine that produced it.
//!
//! The engine crate (`parallax-pipeline`, imported as `parallax`) re-exports
//! every module here under its historical path: `parallax::format`,
//! `parallax::metadata`, `parallax::codec`, and so on. Depend on this crate
//! directly only when the engine itself cannot be linked.

#![warn(missing_docs)]
#![warn(clippy::all)]
#![forbid(unsafe_code)]
#![allow(clippy::result_large_err)]

pub mod clock;
pub mod codec;
pub mod error;
pub mod format;
pub mod m3u8;
pub mod media_key;
pub mod memory;
pub mod metadata;
pub mod seek;
pub mod subtitle;
pub mod track;
pub mod video;
pub mod wire;

pub use error::{Error, Result};
