//! The bytes-to-bytes half of Parallax.
//!
//! Code that does real work on payloads and needs nothing from an operating
//! system to do it: today the [`converters`] — pixel-format conversion,
//! scaling, sample-format conversion, channel mixing and resampling, all over
//! plain slices.
//!
//! The rule for this crate is the core's, relaxed by one word: it names **no
//! operating system and no runtime** — no tokio, no file descriptors, no
//! `Buffer` — but it may allocate. So it builds for
//! `wasm32-unknown-unknown`, and a browser consumer links the same
//! conversion code the engine does.
//!
//! The engine crate (`parallax-pipeline`, imported as `parallax`) re-exports
//! every module here under its historical path: `parallax::converters`.
//! Depend on this crate directly only when the engine itself cannot be
//! linked.

#![warn(missing_docs)]
#![warn(clippy::all)]
#![allow(clippy::result_large_err)]

pub mod converters;
#[cfg(feature = "mp4")]
pub mod fmp4;
pub mod klv;
#[cfg(feature = "mp4")]
pub mod mp4;
pub mod output;
#[cfg(feature = "mpeg-ts")]
pub mod packed_audio;
#[cfg(feature = "mpeg-ts")]
pub mod ts;

// The modules of the core that code here names as `crate::…`, so a file
// reads the same whichever of the three crates it lives in.
#[cfg(any(feature = "mpeg-ts", feature = "mp4"))]
pub(crate) use parallax_core::{clock, codec};
pub(crate) use parallax_core::{error, format, metadata, video};
#[cfg(feature = "mp4")]
pub(crate) use parallax_core::{seek, track};
