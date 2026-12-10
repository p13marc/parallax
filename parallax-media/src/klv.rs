//! KLV (Key-Length-Value) metadata: STANAG 4609 / MISB, written and read.
//!
//! A KLV packet is a 16-byte universal label, a BER length, and a *local
//! set* of tag-length-value items — the form sensor metadata takes beside
//! the video in an MPEG-TS stream:
//!
//! - STANAG 4609 (NATO motion imagery)
//! - MISB ST 0601 (UAS Datalink Local Set)
//! - MISB ST 0102 (Security Metadata Local Set)
//!
//! [`KlvEncoder`] and [`StanagMetadataBuilder`] write packets;
//! [`KlvPacket::parse`] reads one back, and [`Uas0601`] is its ST 0601
//! fields in engineering units.
//!
//! ```
//! use parallax_media::klv::{KlvPacket, StanagMetadataBuilder, Uas0601};
//!
//! let bytes = StanagMetadataBuilder::new()
//!     .timestamp(1_700_000_000_000_000)
//!     .sensor_position(37.2350, -115.8111, 1500.0)
//!     .build_st0601();
//!
//! let packet = KlvPacket::parse(&bytes).unwrap();
//! assert_eq!(packet.checksum_ok, Some(true));
//! let fields = Uas0601::read(&packet);
//! assert!((fields.sensor_latitude.unwrap() - 37.2350).abs() < 1e-6);
//! ```
//!
//! Nothing here reads a clock: a timestamp is the caller's to give
//! ([`KlvEncoder::add_timestamp`]), which is also what makes a packet
//! reproducible.

use crate::error::{Error, Result};
use crate::metadata::Metadata;
use crate::output::UnitStore;

use std::collections::BTreeMap;

// ============================================================================
// Universal Label (UL) / Universal Label Set (ULS)
// ============================================================================

/// Universal Label Set identifiers for KLV data.
///
/// These 16-byte keys identify the type of KLV data according to SMPTE and MISB standards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Uls {
    /// MISB ST 0601 - UAS Datalink Local Set (most common).
    MisbSt0601,
    /// MISB ST 0102 - Security Metadata Local Set.
    MisbSt0102,
    /// MISB ST 0104 - Predator UAV Basic Universal Set.
    MisbSt0104,
    /// MISB ST 0903 - Video Moving Target Indicator Local Set.
    MisbSt0903,
    /// SMPTE ST 336 generic.
    SmpteGeneric,
    /// Custom ULS (16 bytes).
    Custom([u8; 16]),
}

impl Uls {
    /// Get the 16-byte Universal Label for this ULS.
    pub fn as_bytes(&self) -> &[u8; 16] {
        match self {
            // MISB ST 0601.17 UAS Datalink Local Set
            Uls::MisbSt0601 => &[
                0x06, 0x0E, 0x2B, 0x34, // SMPTE designator
                0x02, 0x0B, 0x01, 0x01, // Registry category + designation
                0x0E, 0x01, 0x03, 0x01, // Organization (MISB)
                0x01, 0x00, 0x00, 0x00, // ST 0601 Local Set
            ],
            // MISB ST 0102 Security Metadata Local Set
            Uls::MisbSt0102 => &[
                0x06, 0x0E, 0x2B, 0x34, 0x02, 0x01, 0x01, 0x01, 0x0E, 0x01, 0x03, 0x03, 0x02, 0x00,
                0x00, 0x00,
            ],
            // MISB ST 0104 Predator Basic
            Uls::MisbSt0104 => &[
                0x06, 0x0E, 0x2B, 0x34, 0x02, 0x01, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x02, 0x01, 0x01,
                0x00, 0x00,
            ],
            // MISB ST 0903 VMTI
            Uls::MisbSt0903 => &[
                0x06, 0x0E, 0x2B, 0x34, 0x02, 0x0B, 0x01, 0x01, 0x0E, 0x01, 0x03, 0x03, 0x06, 0x00,
                0x00, 0x00,
            ],
            // SMPTE ST 336 generic key
            Uls::SmpteGeneric => &[
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00,
            ],
            Uls::Custom(bytes) => bytes,
        }
    }
}

// ============================================================================
// KLV Tags (MISB ST 0601)
// ============================================================================

/// Common KLV tag identifiers from MISB ST 0601.
///
/// These are the local set tags for UAS Datalink metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum KlvTag {
    /// Checksum (tag 1) - calculated automatically.
    Checksum = 1,
    /// Unix timestamp (tag 2) - microseconds since epoch.
    UnixTimeStamp = 2,
    /// Mission ID (tag 3).
    MissionId = 3,
    /// Platform tail number (tag 4).
    PlatformTailNumber = 4,
    /// Platform heading angle (tag 5).
    PlatformHeadingAngle = 5,
    /// Platform pitch angle (tag 6).
    PlatformPitchAngle = 6,
    /// Platform roll angle (tag 7).
    PlatformRollAngle = 7,
    /// Platform true airspeed (tag 8).
    PlatformTrueAirspeed = 8,
    /// Platform indicated airspeed (tag 9).
    PlatformIndicatedAirspeed = 9,
    /// Platform designation (tag 10).
    PlatformDesignation = 10,
    /// Image source sensor (tag 11).
    ImageSourceSensor = 11,
    /// Image coordinate system (tag 12).
    ImageCoordinateSystem = 12,
    /// Sensor latitude (tag 13).
    SensorLatitude = 13,
    /// Sensor longitude (tag 14).
    SensorLongitude = 14,
    /// Sensor true altitude (tag 15).
    SensorTrueAltitude = 15,
    /// Sensor horizontal FOV (tag 16).
    SensorHorizontalFov = 16,
    /// Sensor vertical FOV (tag 17).
    SensorVerticalFov = 17,
    /// Sensor relative azimuth angle (tag 18).
    SensorRelativeAzimuth = 18,
    /// Sensor relative elevation angle (tag 19).
    SensorRelativeElevation = 19,
    /// Sensor relative roll angle (tag 20).
    SensorRelativeRoll = 20,
    /// Slant range (tag 21).
    SlantRange = 21,
    /// Target width (tag 22).
    TargetWidth = 22,
    /// Frame center latitude (tag 23).
    FrameCenterLatitude = 23,
    /// Frame center longitude (tag 24).
    FrameCenterLongitude = 24,
    /// Frame center elevation (tag 25).
    FrameCenterElevation = 25,
    /// Offset corner latitude point 1 (tag 26).
    OffsetCornerLatitude1 = 26,
    /// Offset corner longitude point 1 (tag 27).
    OffsetCornerLongitude1 = 27,
    /// Offset corner latitude point 2 (tag 28).
    OffsetCornerLatitude2 = 28,
    /// Offset corner longitude point 2 (tag 29).
    OffsetCornerLongitude2 = 29,
    /// Offset corner latitude point 3 (tag 30).
    OffsetCornerLatitude3 = 30,
    /// Offset corner longitude point 3 (tag 31).
    OffsetCornerLongitude3 = 31,
    /// Offset corner latitude point 4 (tag 32).
    OffsetCornerLatitude4 = 32,
    /// Offset corner longitude point 4 (tag 33).
    OffsetCornerLongitude4 = 33,
    /// Security local set (tag 48).
    SecurityLocalSet = 48,
    /// UAS local set version (tag 65).
    UasLsVersion = 65,
    /// Custom tag.
    Custom(u8),
}

impl From<KlvTag> for u8 {
    fn from(tag: KlvTag) -> u8 {
        match tag {
            KlvTag::Checksum => 1,
            KlvTag::UnixTimeStamp => 2,
            KlvTag::MissionId => 3,
            KlvTag::PlatformTailNumber => 4,
            KlvTag::PlatformHeadingAngle => 5,
            KlvTag::PlatformPitchAngle => 6,
            KlvTag::PlatformRollAngle => 7,
            KlvTag::PlatformTrueAirspeed => 8,
            KlvTag::PlatformIndicatedAirspeed => 9,
            KlvTag::PlatformDesignation => 10,
            KlvTag::ImageSourceSensor => 11,
            KlvTag::ImageCoordinateSystem => 12,
            KlvTag::SensorLatitude => 13,
            KlvTag::SensorLongitude => 14,
            KlvTag::SensorTrueAltitude => 15,
            KlvTag::SensorHorizontalFov => 16,
            KlvTag::SensorVerticalFov => 17,
            KlvTag::SensorRelativeAzimuth => 18,
            KlvTag::SensorRelativeElevation => 19,
            KlvTag::SensorRelativeRoll => 20,
            KlvTag::SlantRange => 21,
            KlvTag::TargetWidth => 22,
            KlvTag::FrameCenterLatitude => 23,
            KlvTag::FrameCenterLongitude => 24,
            KlvTag::FrameCenterElevation => 25,
            KlvTag::OffsetCornerLatitude1 => 26,
            KlvTag::OffsetCornerLongitude1 => 27,
            KlvTag::OffsetCornerLatitude2 => 28,
            KlvTag::OffsetCornerLongitude2 => 29,
            KlvTag::OffsetCornerLatitude3 => 30,
            KlvTag::OffsetCornerLongitude3 => 31,
            KlvTag::OffsetCornerLatitude4 => 32,
            KlvTag::OffsetCornerLongitude4 => 33,
            KlvTag::SecurityLocalSet => 48,
            KlvTag::UasLsVersion => 65,
            KlvTag::Custom(v) => v,
        }
    }
}

impl From<u8> for KlvTag {
    fn from(v: u8) -> Self {
        match v {
            1 => KlvTag::Checksum,
            2 => KlvTag::UnixTimeStamp,
            3 => KlvTag::MissionId,
            4 => KlvTag::PlatformTailNumber,
            5 => KlvTag::PlatformHeadingAngle,
            6 => KlvTag::PlatformPitchAngle,
            7 => KlvTag::PlatformRollAngle,
            8 => KlvTag::PlatformTrueAirspeed,
            9 => KlvTag::PlatformIndicatedAirspeed,
            10 => KlvTag::PlatformDesignation,
            11 => KlvTag::ImageSourceSensor,
            12 => KlvTag::ImageCoordinateSystem,
            13 => KlvTag::SensorLatitude,
            14 => KlvTag::SensorLongitude,
            15 => KlvTag::SensorTrueAltitude,
            16 => KlvTag::SensorHorizontalFov,
            17 => KlvTag::SensorVerticalFov,
            18 => KlvTag::SensorRelativeAzimuth,
            19 => KlvTag::SensorRelativeElevation,
            20 => KlvTag::SensorRelativeRoll,
            21 => KlvTag::SlantRange,
            22 => KlvTag::TargetWidth,
            23 => KlvTag::FrameCenterLatitude,
            24 => KlvTag::FrameCenterLongitude,
            25 => KlvTag::FrameCenterElevation,
            26 => KlvTag::OffsetCornerLatitude1,
            27 => KlvTag::OffsetCornerLongitude1,
            28 => KlvTag::OffsetCornerLatitude2,
            29 => KlvTag::OffsetCornerLongitude2,
            30 => KlvTag::OffsetCornerLatitude3,
            31 => KlvTag::OffsetCornerLongitude3,
            32 => KlvTag::OffsetCornerLatitude4,
            33 => KlvTag::OffsetCornerLongitude4,
            48 => KlvTag::SecurityLocalSet,
            65 => KlvTag::UasLsVersion,
            v => KlvTag::Custom(v),
        }
    }
}

// ============================================================================
// BER Length Encoding
// ============================================================================

/// Encode a length using BER (Basic Encoding Rules).
///
/// - 0-127: Single byte
/// - 128-255: 0x81 + 1 byte
/// - 256-65535: 0x82 + 2 bytes
/// - 65536+: 0x84 + 4 bytes
fn encode_ber_length(length: usize) -> Vec<u8> {
    if length < 128 {
        vec![length as u8]
    } else if length < 256 {
        vec![0x81, length as u8]
    } else if length < 65536 {
        vec![0x82, (length >> 8) as u8, (length & 0xFF) as u8]
    } else {
        vec![
            0x84,
            (length >> 24) as u8,
            (length >> 16) as u8,
            (length >> 8) as u8,
            (length & 0xFF) as u8,
        ]
    }
}

/// Decode a BER-encoded length, returning (length, bytes_consumed).
pub fn decode_ber_length(data: &[u8]) -> Option<(usize, usize)> {
    if data.is_empty() {
        return None;
    }

    let first = data[0];
    if first < 128 {
        Some((first as usize, 1))
    } else {
        let num_bytes = (first & 0x7F) as usize;
        if data.len() < 1 + num_bytes {
            return None;
        }

        let mut length = 0usize;
        for i in 0..num_bytes {
            length = (length << 8) | data[1 + i] as usize;
        }
        Some((length, 1 + num_bytes))
    }
}

// ============================================================================
// KLV Encoder
// ============================================================================

/// KLV encoder for creating STANAG 4609 / MISB metadata packets.
#[derive(Debug, Clone, Default)]
pub struct KlvEncoder {
    /// Tags and their values (BTreeMap for deterministic ordering).
    tags: BTreeMap<u8, Vec<u8>>,
}

impl KlvEncoder {
    /// Create a new empty KLV encoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a tag with raw bytes value.
    pub fn add_tag(&mut self, tag: KlvTag, value: Vec<u8>) -> &mut Self {
        self.tags.insert(tag.into(), value);
        self
    }

    /// Add a tag with a u8 value.
    pub fn add_u8(&mut self, tag: KlvTag, value: u8) -> &mut Self {
        self.tags.insert(tag.into(), vec![value]);
        self
    }

    /// Add a tag with a u16 value (big-endian).
    pub fn add_u16(&mut self, tag: KlvTag, value: u16) -> &mut Self {
        self.tags.insert(tag.into(), value.to_be_bytes().to_vec());
        self
    }

    /// Add a tag with a u32 value (big-endian).
    pub fn add_u32(&mut self, tag: KlvTag, value: u32) -> &mut Self {
        self.tags.insert(tag.into(), value.to_be_bytes().to_vec());
        self
    }

    /// Add a tag with a u64 value (big-endian).
    pub fn add_u64(&mut self, tag: KlvTag, value: u64) -> &mut Self {
        self.tags.insert(tag.into(), value.to_be_bytes().to_vec());
        self
    }

    /// Add a tag with a string value.
    pub fn add_string(&mut self, tag: KlvTag, value: &str) -> &mut Self {
        self.tags.insert(tag.into(), value.as_bytes().to_vec());
        self
    }

    /// Add Unix timestamp (microseconds since epoch).
    pub fn add_timestamp(&mut self, micros: u64) -> &mut Self {
        self.add_u64(KlvTag::UnixTimeStamp, micros)
    }

    /// Add sensor latitude (degrees, -90 to +90).
    ///
    /// Encoded as IMAPB per MISB ST 0601.
    pub fn add_sensor_latitude(&mut self, degrees: f64) -> &mut Self {
        let encoded = encode_latitude(degrees);
        self.add_tag(KlvTag::SensorLatitude, encoded.to_be_bytes().to_vec())
    }

    /// Add sensor longitude (degrees, -180 to +180).
    ///
    /// Encoded as IMAPB per MISB ST 0601.
    pub fn add_sensor_longitude(&mut self, degrees: f64) -> &mut Self {
        let encoded = encode_longitude(degrees);
        self.add_tag(KlvTag::SensorLongitude, encoded.to_be_bytes().to_vec())
    }

    /// Add sensor altitude (meters HAE).
    ///
    /// Encoded as IMAPB per MISB ST 0601.
    pub fn add_sensor_altitude(&mut self, meters: f64) -> &mut Self {
        let encoded = encode_altitude(meters);
        self.add_tag(KlvTag::SensorTrueAltitude, encoded.to_be_bytes().to_vec())
    }

    /// Add frame center latitude (degrees).
    pub fn add_frame_center_latitude(&mut self, degrees: f64) -> &mut Self {
        let encoded = encode_latitude(degrees);
        self.add_tag(KlvTag::FrameCenterLatitude, encoded.to_be_bytes().to_vec())
    }

    /// Add frame center longitude (degrees).
    pub fn add_frame_center_longitude(&mut self, degrees: f64) -> &mut Self {
        let encoded = encode_longitude(degrees);
        self.add_tag(KlvTag::FrameCenterLongitude, encoded.to_be_bytes().to_vec())
    }

    /// Add platform heading angle (degrees, 0 to 360).
    pub fn add_platform_heading(&mut self, degrees: f64) -> &mut Self {
        let encoded = encode_heading(degrees);
        self.add_tag(KlvTag::PlatformHeadingAngle, encoded.to_be_bytes().to_vec())
    }

    /// Add platform pitch angle (degrees, -90 to +90).
    pub fn add_platform_pitch(&mut self, degrees: f64) -> &mut Self {
        let encoded = encode_pitch(degrees);
        self.add_tag(KlvTag::PlatformPitchAngle, encoded.to_be_bytes().to_vec())
    }

    /// Add platform roll angle (degrees, -90 to +90).
    pub fn add_platform_roll(&mut self, degrees: f64) -> &mut Self {
        let encoded = encode_roll(degrees);
        self.add_tag(KlvTag::PlatformRollAngle, encoded.to_be_bytes().to_vec())
    }

    /// Clear all tags.
    pub fn clear(&mut self) {
        self.tags.clear();
    }

    /// Get the number of tags.
    pub fn len(&self) -> usize {
        self.tags.len()
    }

    /// Check if empty.
    pub fn is_empty(&self) -> bool {
        self.tags.is_empty()
    }

    /// Encode the local set (tags only, without ULS key).
    pub fn encode_local_set(&self) -> Vec<u8> {
        let mut local_set = Vec::new();

        for (&tag, value) in &self.tags {
            if tag == u8::from(KlvTag::Checksum) {
                continue; // Checksum is added at the end
            }

            // Tag: a BER-OID — one byte below 128, two from there (ST 0601
            // defines tags past 127, and a raw high byte would read as the
            // first half of a longer tag).
            if tag < 0x80 {
                local_set.push(tag);
            } else {
                local_set.extend([0x81, tag & 0x7F]);
            }
            // Length (BER encoded)
            local_set.extend(encode_ber_length(value.len()));
            // Value
            local_set.extend(value);
        }

        local_set
    }

    /// Encode as a complete KLV packet with the specified ULS.
    ///
    /// Format: [16-byte ULS key] [BER length] [local set with checksum]
    pub fn encode_with_uls(&self, uls: Uls) -> Vec<u8> {
        let mut packet = Vec::new();

        // ULS key (16 bytes)
        packet.extend_from_slice(uls.as_bytes());

        let local_set = self.encode_local_set();

        // Value length = local set + checksum tag (1) + its length (1) + checksum (2)
        packet.extend(encode_ber_length(local_set.len() + 1 + 1 + 2));
        packet.extend(local_set);

        // The checksum item closes the packet, and covers everything before
        // its own two value bytes — the key and the length included.
        packet.push(u8::from(KlvTag::Checksum));
        packet.push(2);
        let checksum = calculate_checksum(&packet);
        packet.extend(checksum.to_be_bytes());

        packet
    }

    /// Encode as a MISB ST 0601 packet (most common).
    pub fn encode_st0601(&self) -> Vec<u8> {
        self.encode_with_uls(Uls::MisbSt0601)
    }

    /// Write the packet into `store` as one unit.
    ///
    /// `Ok(None)` when the store has no room now — nothing was written, ask
    /// again. The engine's store is an arena slot and the unit a `Buffer`.
    pub fn write_to<S: UnitStore>(&self, uls: Uls, store: &mut S) -> Result<Option<S::Unit>> {
        let data = self.encode_with_uls(uls);
        let Some(mut slot) = store.acquire(data.len())? else {
            return Ok(None);
        };
        S::bytes(&mut slot)[..data.len()].copy_from_slice(&data);
        let run = store.seal(slot, data.len());
        Ok(Some(store.unit(&run, 0, data.len(), Metadata::new())))
    }
}

// ============================================================================
// IMAPB Encoding (MISB ST 1201)
// ============================================================================

/// Encode latitude (-90 to +90 degrees) as 4-byte IMAPB.
fn encode_latitude(degrees: f64) -> i32 {
    let clamped = degrees.clamp(-90.0, 90.0);
    // Scale to [-2^31+1, 2^31-1] range
    let scaled = (clamped / 90.0) * (i32::MAX as f64);
    scaled.round() as i32
}

/// Encode longitude (-180 to +180 degrees) as 4-byte IMAPB.
fn encode_longitude(degrees: f64) -> i32 {
    let clamped = degrees.clamp(-180.0, 180.0);
    // Scale to [-2^31+1, 2^31-1] range
    let scaled = (clamped / 180.0) * (i32::MAX as f64);
    scaled.round() as i32
}

/// Encode altitude (-900 to +19000 meters) as 2-byte IMAPB.
fn encode_altitude(meters: f64) -> u16 {
    let clamped = meters.clamp(-900.0, 19000.0);
    // Offset and scale
    let offset = clamped + 900.0;
    let scaled = (offset / 19900.0) * (u16::MAX as f64);
    scaled.round() as u16
}

/// Encode heading (0 to 360 degrees) as 2-byte IMAPB.
fn encode_heading(degrees: f64) -> u16 {
    let clamped = degrees.clamp(0.0, 360.0);
    let scaled = (clamped / 360.0) * (u16::MAX as f64);
    scaled.round() as u16
}

/// Tag 6's range: platform pitch is ±20°. Steeper is "out of range".
const PITCH_RANGE: f64 = 20.0;
/// Tag 7's range: platform roll is ±50°.
const ROLL_RANGE: f64 = 50.0;

/// Map `degrees` in `±range` onto `±(2^15 - 1)`; outside it, the standard's
/// out-of-range indicator (`-2^15`) — not the nearest limit, which would be
/// a wrong attitude stated with confidence.
fn encode_angle_i16(degrees: f64, range: f64) -> i16 {
    if !(-range..=range).contains(&degrees) {
        return i16::MIN;
    }
    ((degrees / range) * (i16::MAX as f64)).round() as i16
}

/// Encode pitch (±20 degrees) as tag 6's 2 bytes.
fn encode_pitch(degrees: f64) -> i16 {
    encode_angle_i16(degrees, PITCH_RANGE)
}

/// Encode roll (±50 degrees) as tag 7's 2 bytes.
fn encode_roll(degrees: f64) -> i16 {
    encode_angle_i16(degrees, ROLL_RANGE)
}

// ============================================================================
// Checksum Calculation
// ============================================================================

/// The ST 0601 checksum: a running 16-bit sum of the packet **from the first
/// byte of its key through the checksum item's length byte**, even-indexed
/// bytes in the high half and odd-indexed in the low.
fn calculate_checksum(data: &[u8]) -> u16 {
    let mut sum: u16 = 0;
    for (i, &byte) in data.iter().enumerate() {
        // Checksum includes position-weighted bytes
        sum = sum.wrapping_add((byte as u16) << (8 * ((i + 1) % 2)));
    }
    sum
}

// ============================================================================
// Reading
// ============================================================================

/// Decode a BER-OID tag (7 bits a byte, high bit set on all but the last),
/// returning `(tag, bytes consumed)`.
fn decode_ber_oid(data: &[u8]) -> Option<(u32, usize)> {
    let mut tag = 0u32;
    for (i, &byte) in data.iter().enumerate().take(4) {
        tag = (tag << 7) | u32::from(byte & 0x7F);
        if byte & 0x80 == 0 {
            return Some((tag, i + 1));
        }
    }
    None
}

/// One KLV packet, read: its key and the items of its local set.
///
/// Borrowed from the bytes it was parsed from — nothing is copied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KlvPacket<'a> {
    /// The 16-byte universal label.
    pub key: [u8; 16],
    /// The local set's items in the order they were written, the checksum
    /// item included. A tag is a BER-OID, so it can exceed a byte.
    pub items: Vec<(u32, &'a [u8])>,
    /// Whether the checksum item matches the packet: `None` when the packet
    /// has none (it is mandatory in ST 0601, absent in other sets).
    pub checksum_ok: Option<bool>,
    /// How many bytes of the input the packet took: several can follow one
    /// another in a PES payload.
    pub len: usize,
}

impl<'a> KlvPacket<'a> {
    /// Read the packet at the start of `data`.
    ///
    /// Errors on bytes that are not a whole packet: a short key, a length
    /// that runs past the end, an item cut in two. A wrong checksum is not
    /// an error — it is reported in [`checksum_ok`](Self::checksum_ok), and
    /// the caller decides whether a damaged packet is worth showing.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        let bad = |what: &str| Error::Element(format!("KLV: {what}"));
        let key: [u8; 16] = data
            .get(..16)
            .and_then(|k| k.try_into().ok())
            .ok_or_else(|| bad("shorter than a 16-byte key"))?;
        if key[..4] != [0x06, 0x0E, 0x2B, 0x34] {
            return Err(bad("the key is not a SMPTE universal label"));
        }
        let (value_len, len_bytes) =
            decode_ber_length(&data[16..]).ok_or_else(|| bad("a truncated length"))?;
        let start = 16 + len_bytes;
        let end = start
            .checked_add(value_len)
            .filter(|end| *end <= data.len())
            .ok_or_else(|| bad("the length runs past the end of the data"))?;

        let mut items = Vec::new();
        let mut checksum_ok = None;
        let mut at = start;
        while at < end {
            let (tag, tag_bytes) =
                decode_ber_oid(&data[at..end]).ok_or_else(|| bad("a truncated tag"))?;
            let (len, len_bytes) = decode_ber_length(&data[at + tag_bytes..end])
                .ok_or_else(|| bad("a truncated item length"))?;
            let value_at = at + tag_bytes + len_bytes;
            let value_end = value_at
                .checked_add(len)
                .filter(|e| *e <= end)
                .ok_or_else(|| bad("an item runs past the end of its set"))?;
            let value = &data[value_at..value_end];
            if tag == u32::from(u8::from(KlvTag::Checksum)) && len == 2 {
                // It closes the packet (ST 0601): one that has items after
                // it has not covered them, so it vouches for nothing.
                let stated = u16::from_be_bytes([value[0], value[1]]);
                checksum_ok =
                    Some(value_end == end && stated == calculate_checksum(&data[..value_at]));
            }
            items.push((tag, value));
            at = value_end;
        }
        Ok(Self {
            key,
            items,
            checksum_ok,
            len: end,
        })
    }

    /// Whether the key is `uls`'s.
    pub fn is(&self, uls: Uls) -> bool {
        &self.key == uls.as_bytes()
    }

    /// The value of the first item tagged `tag`.
    pub fn get(&self, tag: KlvTag) -> Option<&'a [u8]> {
        let tag = u32::from(u8::from(tag));
        self.items.iter().find(|(t, _)| *t == tag).map(|(_, v)| *v)
    }
}

/// The MISB ST 0601 fields this crate writes, read back in engineering
/// units. A field is `None` when the packet does not carry it, carries it at
/// the wrong length, or carries the standard's "out of range" indicator.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Uas0601 {
    /// Tag 2: microseconds since the Unix epoch.
    pub timestamp_us: Option<u64>,
    /// Tag 3.
    pub mission_id: Option<String>,
    /// Tag 10.
    pub platform_designation: Option<String>,
    /// Tag 5: degrees, 0 to 360.
    pub platform_heading: Option<f64>,
    /// Tag 6: degrees, ±20.
    pub platform_pitch: Option<f64>,
    /// Tag 7: degrees, ±50.
    pub platform_roll: Option<f64>,
    /// Tag 13: degrees, ±90.
    pub sensor_latitude: Option<f64>,
    /// Tag 14: degrees, ±180.
    pub sensor_longitude: Option<f64>,
    /// Tag 15: metres above mean sea level, −900 to 19 000.
    pub sensor_altitude: Option<f64>,
    /// Tag 21: metres, 0 to 5 000 000.
    pub slant_range: Option<f64>,
    /// Tag 23: degrees, ±90.
    pub frame_center_latitude: Option<f64>,
    /// Tag 24: degrees, ±180.
    pub frame_center_longitude: Option<f64>,
    /// Tag 65: the version of ST 0601 the packet was written to.
    pub version: Option<u8>,
}

impl Uas0601 {
    /// Read the fields out of a parsed packet. Does not look at the key or
    /// the checksum: the caller has both in the packet.
    pub fn read(packet: &KlvPacket<'_>) -> Self {
        fn be<const N: usize>(v: Option<&[u8]>) -> Option<[u8; N]> {
            v?.try_into().ok()
        }
        // A signed value's most negative number is "out of range / error".
        let signed32 = |tag, range: f64| {
            let raw = i32::from_be_bytes(be(packet.get(tag))?);
            (raw != i32::MIN).then(|| f64::from(raw) / f64::from(i32::MAX) * range)
        };
        let signed16 = |tag, range: f64| {
            let raw = i16::from_be_bytes(be(packet.get(tag))?);
            (raw != i16::MIN).then(|| f64::from(raw) / f64::from(i16::MAX) * range)
        };
        let unsigned16 = |tag| Some(f64::from(u16::from_be_bytes(be(packet.get(tag))?)));
        let text = |tag| {
            packet
                .get(tag)
                .and_then(|v| std::str::from_utf8(v).ok())
                .map(str::to_owned)
        };
        Self {
            timestamp_us: be(packet.get(KlvTag::UnixTimeStamp)).map(u64::from_be_bytes),
            mission_id: text(KlvTag::MissionId),
            platform_designation: text(KlvTag::PlatformDesignation),
            platform_heading: unsigned16(KlvTag::PlatformHeadingAngle)
                .map(|raw| raw / f64::from(u16::MAX) * 360.0),
            platform_pitch: signed16(KlvTag::PlatformPitchAngle, PITCH_RANGE),
            platform_roll: signed16(KlvTag::PlatformRollAngle, ROLL_RANGE),
            sensor_latitude: signed32(KlvTag::SensorLatitude, 90.0),
            sensor_longitude: signed32(KlvTag::SensorLongitude, 180.0),
            sensor_altitude: unsigned16(KlvTag::SensorTrueAltitude)
                .map(|raw| raw / f64::from(u16::MAX) * 19_900.0 - 900.0),
            slant_range: be(packet.get(KlvTag::SlantRange))
                .map(|raw| f64::from(u32::from_be_bytes(raw)) / f64::from(u32::MAX) * 5_000_000.0),
            frame_center_latitude: signed32(KlvTag::FrameCenterLatitude, 90.0),
            frame_center_longitude: signed32(KlvTag::FrameCenterLongitude, 180.0),
            version: packet
                .get(KlvTag::UasLsVersion)
                .and_then(|v| (v.len() == 1).then(|| v[0])),
        }
    }
}

// ============================================================================
// Convenience Builder
// ============================================================================

/// Builder for creating STANAG 4609 / MISB ST 0601 metadata.
///
/// # Example
///
/// ```
/// use parallax_media::klv::StanagMetadataBuilder;
///
/// let klv = StanagMetadataBuilder::new()
///     .timestamp(1_700_000_000_000_000)
///     .sensor_position(37.2350, -115.8111, 1500.0)
///     .frame_center(37.2300, -115.8100)
///     .platform_attitude(180.0, 5.0, 0.0)
///     .build_st0601();
/// ```
#[derive(Debug, Clone, Default)]
pub struct StanagMetadataBuilder {
    encoder: KlvEncoder,
}

impl StanagMetadataBuilder {
    /// Create a new builder.
    pub fn new() -> Self {
        Self {
            encoder: KlvEncoder::new(),
        }
    }

    /// Add Unix timestamp in microseconds.
    pub fn timestamp(mut self, micros: u64) -> Self {
        self.encoder.add_timestamp(micros);
        self
    }

    /// Add mission ID.
    pub fn mission_id(mut self, id: &str) -> Self {
        self.encoder.add_string(KlvTag::MissionId, id);
        self
    }

    /// Add platform designation.
    pub fn platform_designation(mut self, designation: &str) -> Self {
        self.encoder
            .add_string(KlvTag::PlatformDesignation, designation);
        self
    }

    /// Add sensor position (lat, lon, alt in degrees/meters).
    pub fn sensor_position(mut self, lat: f64, lon: f64, alt: f64) -> Self {
        self.encoder.add_sensor_latitude(lat);
        self.encoder.add_sensor_longitude(lon);
        self.encoder.add_sensor_altitude(alt);
        self
    }

    /// Add frame center coordinates.
    pub fn frame_center(mut self, lat: f64, lon: f64) -> Self {
        self.encoder.add_frame_center_latitude(lat);
        self.encoder.add_frame_center_longitude(lon);
        self
    }

    /// Add platform attitude (heading, pitch, roll in degrees).
    pub fn platform_attitude(mut self, heading: f64, pitch: f64, roll: f64) -> Self {
        self.encoder.add_platform_heading(heading);
        self.encoder.add_platform_pitch(pitch);
        self.encoder.add_platform_roll(roll);
        self
    }

    /// Add slant range (meters).
    pub fn slant_range(mut self, meters: f64) -> Self {
        // Encoded as 4-byte unsigned, 0 to 5,000,000 meters
        let clamped = meters.clamp(0.0, 5_000_000.0);
        let scaled = (clamped / 5_000_000.0) * (u32::MAX as f64);
        self.encoder
            .add_u32(KlvTag::SlantRange, scaled.round() as u32);
        self
    }

    /// Add UAS local set version.
    pub fn version(mut self, version: u8) -> Self {
        self.encoder.add_u8(KlvTag::UasLsVersion, version);
        self
    }

    /// Add a raw tag.
    pub fn raw_tag(mut self, tag: KlvTag, value: Vec<u8>) -> Self {
        self.encoder.add_tag(tag, value);
        self
    }

    /// Build as MISB ST 0601 encoded bytes.
    pub fn build_st0601(self) -> Vec<u8> {
        self.encoder.encode_st0601()
    }

    /// Build with a custom ULS.
    pub fn build_with_uls(self, uls: Uls) -> Vec<u8> {
        self.encoder.encode_with_uls(uls)
    }

    /// Get the underlying encoder.
    pub fn into_encoder(self) -> KlvEncoder {
        self.encoder
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ber_length_encoding() {
        assert_eq!(encode_ber_length(0), vec![0x00]);
        assert_eq!(encode_ber_length(127), vec![0x7F]);
        assert_eq!(encode_ber_length(128), vec![0x81, 0x80]);
        assert_eq!(encode_ber_length(255), vec![0x81, 0xFF]);
        assert_eq!(encode_ber_length(256), vec![0x82, 0x01, 0x00]);
        assert_eq!(encode_ber_length(65535), vec![0x82, 0xFF, 0xFF]);
    }

    #[test]
    fn test_ber_length_decoding() {
        assert_eq!(decode_ber_length(&[0x00]), Some((0, 1)));
        assert_eq!(decode_ber_length(&[0x7F]), Some((127, 1)));
        assert_eq!(decode_ber_length(&[0x81, 0x80]), Some((128, 2)));
        assert_eq!(decode_ber_length(&[0x82, 0x01, 0x00]), Some((256, 3)));
    }

    #[test]
    fn test_klv_encoder_basic() {
        let mut encoder = KlvEncoder::new();
        encoder.add_u8(KlvTag::UasLsVersion, 17);
        encoder.add_string(KlvTag::MissionId, "TEST");

        assert_eq!(encoder.len(), 2);

        let local_set = encoder.encode_local_set();
        assert!(!local_set.is_empty());
    }

    #[test]
    fn test_klv_encoder_st0601() {
        let mut encoder = KlvEncoder::new();
        encoder
            .add_timestamp(1_234_567_890_000_000)
            .add_sensor_latitude(37.2350)
            .add_sensor_longitude(-115.8111);

        let packet = encoder.encode_st0601();

        // Should start with ST 0601 ULS
        assert_eq!(&packet[0..4], &[0x06, 0x0E, 0x2B, 0x34]);

        // Should have content
        assert!(packet.len() > 20);
    }

    #[test]
    fn test_latitude_encoding() {
        // Test 0 degrees
        let zero = encode_latitude(0.0);
        assert_eq!(zero, 0);

        // Test positive
        let pos = encode_latitude(45.0);
        assert!(pos > 0);

        // Test negative
        let neg = encode_latitude(-45.0);
        assert!(neg < 0);

        // Test clamping
        let clamped_hi = encode_latitude(100.0);
        let clamped_max = encode_latitude(90.0);
        assert_eq!(clamped_hi, clamped_max);
    }

    #[test]
    fn test_longitude_encoding() {
        let zero = encode_longitude(0.0);
        assert_eq!(zero, 0);

        let pos = encode_longitude(90.0);
        assert!(pos > 0);

        let neg = encode_longitude(-90.0);
        assert!(neg < 0);
    }

    #[test]
    fn test_altitude_encoding() {
        // -900m should be 0
        let min = encode_altitude(-900.0);
        assert_eq!(min, 0);

        // 19000m should be max
        let max = encode_altitude(19000.0);
        assert_eq!(max, u16::MAX);

        // 0m should be somewhere in between
        let zero = encode_altitude(0.0);
        assert!(zero > 0 && zero < u16::MAX);
    }

    #[test]
    fn test_stanag_builder() {
        let klv = StanagMetadataBuilder::new()
            .version(17)
            .mission_id("TEST_MISSION")
            .sensor_position(37.2350, -115.8111, 1500.0)
            .frame_center(37.2300, -115.8100)
            .platform_attitude(180.0, 5.0, 0.0)
            .build_st0601();

        // Verify it starts with ULS
        assert_eq!(&klv[0..4], &[0x06, 0x0E, 0x2B, 0x34]);

        // Should have reasonable length
        assert!(klv.len() > 40);
    }

    /// The standard's rule, on bytes small enough to add by hand: even
    /// positions are the high byte, odd the low, and the sum wraps.
    #[test]
    fn the_checksum_is_a_running_sum_of_byte_pairs() {
        assert_eq!(calculate_checksum(&[0x01, 0x02, 0x03, 0x04]), 0x0406);
        assert_eq!(calculate_checksum(&[0x01, 0x02, 0x03]), 0x0402);
        assert_eq!(calculate_checksum(&[0xFF, 0xFF, 0x01, 0x01]), 0x0100);
    }

    /// It covers the packet from the key's first byte through the checksum
    /// item's length — not the local set alone, which is what this encoder
    /// summed before: a receiver that checks would have refused every packet.
    #[test]
    fn the_checksum_covers_the_key_and_the_length() {
        let packet = StanagMetadataBuilder::new()
            .timestamp(1_700_000_000_000_000)
            .mission_id("M1")
            .build_st0601();
        let n = packet.len();
        assert_eq!(
            packet[n - 4..n - 2],
            [1, 2],
            "the checksum item closes the packet"
        );
        let stated = u16::from_be_bytes([packet[n - 2], packet[n - 1]]);
        assert_eq!(stated, calculate_checksum(&packet[..n - 2]));

        // Any byte before it is covered: the key's first and last, the
        // packet's length, an item, the checksum item's own length. Asked of
        // the sum itself — damage to the key or a length is no packet at all
        // to the reader.
        for at in [0, 15, 16, 20, n - 3] {
            let mut damaged = packet.clone();
            damaged[at] ^= 0x10;
            assert_ne!(
                calculate_checksum(&damaged[..n - 2]),
                stated,
                "byte {at} is not in the sum"
            );
        }
        // And where the damage leaves a packet, the reader says so.
        let mut damaged = packet.clone();
        damaged[20] ^= 0x10;
        let read = KlvPacket::parse(&damaged).unwrap();
        assert_eq!(read.checksum_ok, Some(false));
    }

    /// A checksum item with items after it is right about what precedes it
    /// and silent about the rest: the packet is not vouched for.
    #[test]
    fn a_checksum_that_does_not_close_the_packet_is_not_ok() {
        let good = StanagMetadataBuilder::new()
            .timestamp(1_700_000_000_000_000)
            .build_st0601();
        assert_eq!(KlvPacket::parse(&good).unwrap().checksum_ok, Some(true));

        // The same packet with one more item (tag 90, one byte) after the
        // checksum, and the set's length raised to match.
        let mut trailing = good.clone();
        assert!(trailing[16] < 0x7D, "a short-form length, with room for 3");
        trailing[16] += 3;
        trailing.extend([90, 1, 0]);
        let read = KlvPacket::parse(&trailing).unwrap();
        assert_eq!(read.items.last().unwrap().0, 90);
        assert_eq!(read.checksum_ok, Some(false));
    }

    /// A tag past 127 is two bytes on the wire, and reads back as itself.
    #[test]
    fn a_tag_above_127_round_trips() {
        let mut encoder = KlvEncoder::new();
        encoder.add_u8(KlvTag::Custom(200), 7);
        encoder.add_u8(KlvTag::Custom(90), 9);
        assert_eq!(
            encoder.encode_local_set(),
            [90, 1, 9, 0x81, 200 & 0x7F, 1, 7]
        );

        let bytes = encoder.encode_st0601();
        let packet = KlvPacket::parse(&bytes).unwrap();
        assert_eq!(packet.checksum_ok, Some(true));
        assert_eq!(packet.get(KlvTag::Custom(200)), Some(&[7u8][..]));
        assert_eq!(packet.get(KlvTag::Custom(90)), Some(&[9u8][..]));
    }

    #[test]
    fn what_the_builder_writes_reads_back() {
        let bytes = StanagMetadataBuilder::new()
            .timestamp(1_700_000_000_123_456)
            .mission_id("OVERWATCH")
            .platform_designation("MQ-9")
            .sensor_position(37.2350, -115.8111, 1500.0)
            .frame_center(37.2300, -115.8100)
            .platform_attitude(182.5, -4.25, 12.5)
            .slant_range(12_345.0)
            .version(17)
            .build_st0601();

        let packet = KlvPacket::parse(&bytes).unwrap();
        assert!(packet.is(Uls::MisbSt0601));
        assert_eq!(packet.checksum_ok, Some(true));
        assert_eq!(packet.len, bytes.len());

        let f = Uas0601::read(&packet);
        let near = |got: Option<f64>, want: f64, tolerance: f64| {
            let got = got.expect("present");
            assert!((got - want).abs() < tolerance, "{got} is not {want}");
        };
        assert_eq!(f.timestamp_us, Some(1_700_000_000_123_456));
        assert_eq!(f.mission_id.as_deref(), Some("OVERWATCH"));
        assert_eq!(f.platform_designation.as_deref(), Some("MQ-9"));
        near(f.sensor_latitude, 37.2350, 1e-7);
        near(f.sensor_longitude, -115.8111, 1e-7);
        near(f.sensor_altitude, 1500.0, 0.2);
        near(f.frame_center_latitude, 37.2300, 1e-7);
        near(f.frame_center_longitude, -115.8100, 1e-7);
        near(f.platform_heading, 182.5, 0.01);
        near(f.platform_pitch, -4.25, 0.001);
        near(f.platform_roll, 12.5, 0.002);
        near(f.slant_range, 12_345.0, 0.01);
        assert_eq!(f.version, Some(17));
    }

    /// Pitch is ±20° and roll ±50° in the standard. Past that the value is
    /// the out-of-range indicator, which reads back as absent — it used to
    /// be scaled over ±90°, so 5° of pitch was written as what a conforming
    /// reader takes for 1.1°.
    #[test]
    fn attitude_outside_the_standards_range_is_out_of_range_not_clamped() {
        assert_eq!(encode_pitch(20.0), i16::MAX);
        assert_eq!(encode_pitch(-20.0), -i16::MAX);
        assert_eq!(encode_pitch(20.5), i16::MIN);
        assert_eq!(encode_roll(50.0), i16::MAX);
        assert_eq!(encode_roll(-75.0), i16::MIN);

        let bytes = StanagMetadataBuilder::new()
            .platform_attitude(10.0, 45.0, 0.0)
            .build_st0601();
        let f = Uas0601::read(&KlvPacket::parse(&bytes).unwrap());
        assert_eq!(f.platform_pitch, None);
        assert_eq!(f.platform_roll, Some(0.0));
    }

    #[test]
    fn bytes_that_are_not_a_packet_are_refused_in_words() {
        let good = StanagMetadataBuilder::new().mission_id("M").build_st0601();
        let refuse = |data: &[u8]| KlvPacket::parse(data).unwrap_err().to_string();
        assert!(refuse(&good[..10]).contains("16-byte key"));
        assert!(refuse(&good[..good.len() - 1]).contains("past the end"));
        let mut not_smpte = good.clone();
        not_smpte[0] = 0x47;
        assert!(refuse(&not_smpte).contains("universal label"));
        // An item whose length overruns its set.
        let mut overrun = good.clone();
        overrun[18] = 0x7F;
        assert!(refuse(&overrun).contains("past the end of its set"));
    }

    /// Two packets back to back, as a PES payload may hold them, and a tag
    /// past 127 — which takes two bytes.
    #[test]
    fn packets_follow_one_another_and_tags_can_be_long() {
        let one = StanagMetadataBuilder::new().mission_id("A").build_st0601();
        let two = StanagMetadataBuilder::new().mission_id("B").build_st0601();
        let both = [one.clone(), two].concat();
        let first = KlvPacket::parse(&both).unwrap();
        assert_eq!(first.len, one.len());
        let second = KlvPacket::parse(&both[first.len..]).unwrap();
        assert_eq!(Uas0601::read(&second).mission_id.as_deref(), Some("B"));

        assert_eq!(decode_ber_oid(&[0x41]), Some((65, 1)));
        assert_eq!(decode_ber_oid(&[0x81, 0x10]), Some((144, 2)));
        assert_eq!(decode_ber_oid(&[0x81]), None);
    }

    #[test]
    fn a_packet_goes_into_a_store_as_one_unit() {
        use crate::output::VecStore;
        let encoder = StanagMetadataBuilder::new().mission_id("M").into_encoder();
        let unit = encoder
            .write_to(Uls::MisbSt0601, &mut VecStore)
            .unwrap()
            .expect("the heap is never full");
        assert_eq!(unit.as_bytes(), encoder.encode_st0601());
    }

    #[test]
    fn test_uls_keys() {
        assert_eq!(Uls::MisbSt0601.as_bytes().len(), 16);
        assert_eq!(Uls::MisbSt0102.as_bytes().len(), 16);

        // All start with SMPTE designator
        assert_eq!(&Uls::MisbSt0601.as_bytes()[0..4], &[0x06, 0x0E, 0x2B, 0x34]);
    }

    #[test]
    fn test_klv_tag_conversion() {
        assert_eq!(u8::from(KlvTag::UnixTimeStamp), 2);
        assert_eq!(u8::from(KlvTag::SensorLatitude), 13);

        let tag: KlvTag = 13.into();
        assert_eq!(tag, KlvTag::SensorLatitude);

        let custom: KlvTag = 100.into();
        assert_eq!(custom, KlvTag::Custom(100));
    }

    #[test]
    fn test_heading_encoding() {
        let zero = encode_heading(0.0);
        assert_eq!(zero, 0);

        let half = encode_heading(180.0);
        assert!(half > 0 && half < u16::MAX);

        let full = encode_heading(360.0);
        assert_eq!(full, u16::MAX);
    }

    #[test]
    fn test_pitch_roll_encoding() {
        let zero_pitch = encode_pitch(0.0);
        assert_eq!(zero_pitch, 0);

        let max_pitch = encode_pitch(20.0);
        assert_eq!(max_pitch, i16::MAX);

        let min_pitch = encode_pitch(-20.0);
        assert_eq!(min_pitch, -i16::MAX);
    }
}
