//! Metadata encoding and decoding: KLV (STANAG 4609 / MISB).
//!
//! The code is [`parallax_media::klv`]; this module is its place in the
//! engine's element namespace.
//!
//! - [`KlvEncoder`], [`StanagMetadataBuilder`]: write packets
//! - [`KlvPacket`], [`Uas0601`]: read them
//!
//! A packet becomes a `Buffer` through [`KlvEncoder::write_to`] and a
//! [`crate::memory::ArenaStore`] (`KlvProfile` sizes one for metadata).

pub use parallax_media::klv::{
    KlvEncoder, KlvPacket, KlvTag, StanagMetadataBuilder, Uas0601, Uls, decode_ber_length,
};
