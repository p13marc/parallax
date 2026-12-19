//! Codec-adjacent utilities that depend on no codec library.
//!
//! Everything here is pure byte arithmetic over encoded bitstreams, so it is
//! compiled unconditionally — unlike `crate::elements::codec`, which exists
//! only when a codec feature is enabled. A consumer that receives an H.264
//! packet over the network must be able to ask whether it is a keyframe without
//! linking an encoder.

pub mod adts;
pub mod annexb;
pub mod av1;
pub mod h264;
pub mod id3;
pub mod mpa;
pub mod vpx;
pub mod webcodecs;
