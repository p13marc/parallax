//! Media format and capabilities types.
//!
//! This module provides type-safe media format descriptions for buffers
//! and element capabilities (caps) for format negotiation.
//!
//! # Design Principles
//!
//! - **Type safety**: Use enums instead of stringly-typed formats
//! - **Zero-cost**: Small, Copy types wherever possible
//! - **Explicit**: Clear format descriptions, no implicit conversions
//!
//! # Caps Negotiation
//!
//! The caps system supports constraint-based negotiation:
//!
//! - [`CapsValue<T>`]: A value that can be fixed, range, list, or any
//! - [`VideoFormatCaps`]: Video format with constraints
//! - [`AudioFormatCaps`]: Audio format with constraints
//! - [`MemoryCaps`]: Memory type constraints
//!
//! ```rust,ignore
//! use parallax_core::format::{CapsValue, VideoFormatCaps, PixelFormat, Framerate};
//!
//! // Element accepts 1080p or 720p, any framerate
//! let caps = VideoFormatCaps {
//!     width: CapsValue::List(vec![1920, 1280]),
//!     height: CapsValue::List(vec![1080, 720]),
//!     pixel_format: CapsValue::Fixed(PixelFormat::I420),
//!     framerate: CapsValue::Any,
//! };
//!
//! // Find common ground with another element
//! let negotiated = caps.intersect(&other_caps)?;
//! let fixed = negotiated.fixate()?;
//! ```

use crate::memory::MemoryType;
use smallvec::SmallVec;

// ============================================================================
// CapsValue - constraint value for negotiation
// ============================================================================

/// A value that can be fixed, range, list, or any.
///
/// Used in caps negotiation to express constraints on format parameters.
/// Supports intersection (finding common ground) and fixation (choosing a value).
///
/// # Examples
///
/// ```rust
/// use parallax_core::format::CapsValue;
///
/// // Fixed value
/// let fixed: CapsValue<u32> = CapsValue::Fixed(1920);
///
/// // Range of acceptable values
/// let range: CapsValue<u32> = CapsValue::Range { min: 720, max: 1920 };
///
/// // List of acceptable values (ordered by preference)
/// let list: CapsValue<u32> = CapsValue::List(vec![1920, 1280, 720]);
///
/// // Any value accepted
/// let any: CapsValue<u32> = CapsValue::Any;
///
/// // Intersection finds common ground
/// assert_eq!(fixed.intersect(&range), Some(CapsValue::Fixed(1920)));
/// ```
#[derive(Clone, Debug, PartialEq, Default)]
pub enum CapsValue<T> {
    /// Exact value (fully constrained).
    Fixed(T),
    /// Range of acceptable values (inclusive).
    Range {
        /// Minimum acceptable value.
        min: T,
        /// Maximum acceptable value.
        max: T,
    },
    /// List of acceptable values (ordered by preference, first is best).
    List(Vec<T>),
    /// Any value accepted (unconstrained).
    #[default]
    Any,
}

impl<T: Clone + Ord> CapsValue<T> {
    /// Check if a value is accepted by this constraint.
    pub fn accepts(&self, value: &T) -> bool {
        match self {
            Self::Fixed(v) => v == value,
            Self::Range { min, max } => value >= min && value <= max,
            Self::List(values) => values.contains(value),
            Self::Any => true,
        }
    }

    /// Intersect two constraints, finding common values.
    ///
    /// Returns `None` if there's no overlap.
    pub fn intersect(&self, other: &Self) -> Option<Self> {
        match (self, other) {
            // Any intersects with anything
            (Self::Any, other) => Some(other.clone()),
            (self_, Self::Any) => Some(self_.clone()),

            // Fixed vs Fixed: must be equal
            (Self::Fixed(a), Self::Fixed(b)) => {
                if a == b {
                    Some(Self::Fixed(a.clone()))
                } else {
                    None
                }
            }

            // Fixed vs Range: fixed must be in range
            (Self::Fixed(v), Self::Range { min, max })
            | (Self::Range { min, max }, Self::Fixed(v)) => {
                if v >= min && v <= max {
                    Some(Self::Fixed(v.clone()))
                } else {
                    None
                }
            }

            // Fixed vs List: fixed must be in list
            (Self::Fixed(v), Self::List(list)) | (Self::List(list), Self::Fixed(v)) => {
                if list.contains(v) {
                    Some(Self::Fixed(v.clone()))
                } else {
                    None
                }
            }

            // Range vs Range: overlap
            (
                Self::Range {
                    min: min1,
                    max: max1,
                },
                Self::Range {
                    min: min2,
                    max: max2,
                },
            ) => {
                let new_min = min1.max(min2);
                let new_max = max1.min(max2);
                if new_min <= new_max {
                    if new_min == new_max {
                        Some(Self::Fixed(new_min.clone()))
                    } else {
                        Some(Self::Range {
                            min: new_min.clone(),
                            max: new_max.clone(),
                        })
                    }
                } else {
                    None
                }
            }

            // Range vs List: filter list to values in range
            (Self::Range { min, max }, Self::List(list))
            | (Self::List(list), Self::Range { min, max }) => {
                let filtered: Vec<T> = list
                    .iter()
                    .filter(|v| *v >= min && *v <= max)
                    .cloned()
                    .collect();
                match filtered.len() {
                    0 => None,
                    1 => Some(Self::Fixed(filtered.into_iter().next().unwrap())),
                    _ => Some(Self::List(filtered)),
                }
            }

            // List vs List: common values (preserving order from first list)
            (Self::List(list1), Self::List(list2)) => {
                let common: Vec<T> = list1
                    .iter()
                    .filter(|v| list2.contains(v))
                    .cloned()
                    .collect();
                match common.len() {
                    0 => None,
                    1 => Some(Self::Fixed(common.into_iter().next().unwrap())),
                    _ => Some(Self::List(common)),
                }
            }
        }
    }

    /// Fixate: choose a single value from the constraint.
    ///
    /// Returns the preferred value (first in list, min in range).
    /// Returns `None` for `Any` (cannot fixate without default).
    pub fn fixate(&self) -> Option<T> {
        match self {
            Self::Fixed(v) => Some(v.clone()),
            Self::Range { min, .. } => Some(min.clone()),
            Self::List(values) => values.first().cloned(),
            Self::Any => None,
        }
    }

    /// Fixate with a default value for `Any`.
    pub fn fixate_with_default(&self, default: T) -> T {
        self.fixate().unwrap_or(default)
    }

    /// Check if this is a fixed value.
    #[inline]
    pub fn is_fixed(&self) -> bool {
        matches!(self, Self::Fixed(_))
    }

    /// Check if this accepts any value.
    #[inline]
    pub fn is_any(&self) -> bool {
        matches!(self, Self::Any)
    }

    /// Get the fixed value if this is fixed.
    #[inline]
    pub fn as_fixed(&self) -> Option<&T> {
        match self {
            Self::Fixed(v) => Some(v),
            _ => None,
        }
    }
}

impl<T: Clone + Ord> From<T> for CapsValue<T> {
    fn from(value: T) -> Self {
        Self::Fixed(value)
    }
}

impl<T: Clone + Ord> From<std::ops::RangeInclusive<T>> for CapsValue<T> {
    fn from(range: std::ops::RangeInclusive<T>) -> Self {
        let (min, max) = range.into_inner();
        Self::Range { min, max }
    }
}

impl<T: Clone + Ord> From<Vec<T>> for CapsValue<T> {
    fn from(values: Vec<T>) -> Self {
        match values.len() {
            0 => Self::Any,
            1 => Self::Fixed(values.into_iter().next().unwrap()),
            _ => Self::List(values),
        }
    }
}

// ============================================================================
// Media Formats
// ============================================================================

/// Media format - describes buffer contents.
///
/// This enum provides type-safe format descriptions for different media types.
/// Each variant carries the specific format details needed for that media type.
#[derive(Clone, Debug, PartialEq)]
pub enum MediaFormat {
    /// Raw video frames (uncompressed).
    VideoRaw(VideoFormat),
    /// Encoded video (compressed).
    Video(VideoCodec),
    /// Raw audio samples (uncompressed).
    AudioRaw(AudioFormat),
    /// Encoded audio (compressed).
    Audio(AudioCodec),
    /// RTP packet.
    Rtp(RtpFormat),
    /// MPEG-TS packet.
    MpegTs,
    /// Timed text — a subtitle cue and its interval (#279).
    Text(TextCodec),
    /// Raw bytes (no format constraints).
    Bytes,
}

/// How a timed-text buffer is encoded (#279).
///
/// The payload is always the *cue*, never the file: a container strips the
/// timing (which becomes the buffer's PTS and duration) and, for ASS, the
/// `Dialogue:` prefix as well.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextCodec {
    /// Plain UTF-8, one cue per buffer. Matroska's `S_TEXT/UTF8`, and what a
    /// parsed SRT file becomes — Matroska never stores SRT *as* SRT. It may
    /// still hold SubRip's styling tags (`<i>`), which
    /// [`srt_payload`](crate::subtitle::text::srt_payload) drops.
    Utf8,
    /// An ASS/SSA event body: everything after `Dialogue:` and its two
    /// timestamps, i.e.
    /// `ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text`.
    Ass,
    /// A WebVTT cue payload.
    WebVtt,
}

impl std::fmt::Display for TextCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Utf8 => write!(f, "text/utf8"),
            Self::Ass => write!(f, "text/ass"),
            Self::WebVtt => write!(f, "text/vtt"),
        }
    }
}

impl MediaFormat {
    /// Check compatibility (can data flow between these formats?).
    ///
    /// Two formats are compatible if:
    /// - Either is `Bytes` (accepts anything)
    /// - They are the same variant with matching parameters
    pub fn compatible(&self, other: &MediaFormat) -> bool {
        match (self, other) {
            (Self::Bytes, _) | (_, Self::Bytes) => true,
            (Self::VideoRaw(a), Self::VideoRaw(b)) => a == b,
            (Self::Video(a), Self::Video(b)) => a == b,
            (Self::AudioRaw(a), Self::AudioRaw(b)) => a == b,
            (Self::Audio(a), Self::Audio(b)) => a == b,
            (Self::Rtp(a), Self::Rtp(b)) => a.payload_type == b.payload_type,
            (Self::MpegTs, Self::MpegTs) => true,
            (Self::Text(a), Self::Text(b)) => a == b,
            _ => false,
        }
    }

    /// Get the buffer size in bytes for this format, if determinable.
    ///
    /// Returns `Some(size)` for formats with known sizes (raw video/audio),
    /// or `None` for variable-size formats (encoded, RTP, etc.).
    pub fn buffer_size(&self) -> Option<usize> {
        match self {
            Self::VideoRaw(vf) => Some(vf.frame_size()),
            Self::AudioRaw(af) => Some(af.frame_size()),
            // Encoded formats have variable size
            Self::Video(_) | Self::Audio(_) => None,
            // RTP packets are variable size
            Self::Rtp(_) => None,
            // MPEG-TS packets are 188 bytes, but typically batched
            Self::MpegTs => Some(188 * 7), // Common batch size
            // A cue is as long as its text
            Self::Text(_) => None,
            // Raw bytes have no size constraint
            Self::Bytes => None,
        }
    }
}

// ============================================================================
// Video Formats
// ============================================================================

/// Raw video format (24 bytes, Copy).
///
/// Describes uncompressed video frames with resolution, pixel format, and framerate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct VideoFormat {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Pixel format (color space and layout).
    pub pixel_format: PixelFormat,
    /// Frame rate.
    pub framerate: Framerate,
}

impl VideoFormat {
    /// Create a new video format.
    pub const fn new(
        width: u32,
        height: u32,
        pixel_format: PixelFormat,
        framerate: Framerate,
    ) -> Self {
        Self {
            width,
            height,
            pixel_format,
            framerate,
        }
    }

    /// Calculate the frame size in bytes for this format.
    pub const fn frame_size(&self) -> usize {
        let pixels = self.width as usize * self.height as usize;
        match self.pixel_format {
            // YUV 4:2:0 (1.5 bytes per pixel)
            PixelFormat::I420 => pixels * 3 / 2,
            PixelFormat::Nv12 => pixels * 3 / 2,
            // YUV 4:2:0 10-bit (2.25 bytes per pixel, rounded up)
            PixelFormat::I420_10Le => pixels * 3, // Each plane is 2 bytes/sample
            PixelFormat::P010 => pixels * 3,
            // YUV 4:2:2 (2 bytes per pixel)
            PixelFormat::I422 => pixels * 2,
            PixelFormat::Yuyv => pixels * 2,
            PixelFormat::Uyvy => pixels * 2,
            // YUV 4:4:4 (3 bytes per pixel)
            PixelFormat::I444 => pixels * 3,
            // RGB (3 or 4 bytes per pixel)
            PixelFormat::Rgb24 | PixelFormat::Bgr24 => pixels * 3,
            PixelFormat::Rgba | PixelFormat::Bgra | PixelFormat::Argb => pixels * 4,
            // Grayscale
            PixelFormat::Gray8 => pixels,
            PixelFormat::Gray16Le => pixels * 2,
        }
    }
}

// ============================================================================
// Colorimetry (#265)
// ============================================================================

/// Which matrix converts between Y'CbCr and R'G'B'.
///
/// Values are the H.273 / ISO 23091-4 `MatrixCoefficients` codes, which is the
/// vocabulary MKV, MP4's `colr`, AV1, VP9 and H.264's VUI all speak — so the
/// container's number, the wire code and this discriminant are one number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum ColorMatrix {
    /// Nothing was signalled. Consumers fall back to a guess; see
    /// [`crate::video::color::matrix_for_height`].
    #[default]
    Unspecified = 2,
    /// ITU-R BT.709 (HD).
    Bt709 = 1,
    /// ITU-R BT.601 / SMPTE 170M (SD).
    Bt601 = 6,
    /// ITU-R BT.2020, non-constant luminance (UHD).
    Bt2020Ncl = 9,
}

impl ColorMatrix {
    /// Read an H.273 `MatrixCoefficients` code, leniently.
    ///
    /// A code with no variant here answers `Unspecified` rather than failing:
    /// "the file said something I do not model" and "the file said nothing"
    /// lead a consumer to the same fallback, and refusing would throw away the
    /// axes alongside it that *were* understood.
    ///
    /// Codes 4, 5 and 6 all collapse to [`Bt601`](Self::Bt601): FCC 73.682,
    /// BT.470BG and SMPTE 170M name the same luma weights to three decimals,
    /// and this enum is the coefficients, not the citation.
    pub const fn from_h273(code: u8) -> Self {
        match code {
            1 => Self::Bt709,
            4..=6 => Self::Bt601,
            9 => Self::Bt2020Ncl,
            _ => Self::Unspecified,
        }
    }
}

/// Whether Y'CbCr occupies the full 0..255 range or the studio subset.
///
/// Getting this wrong is not subtle at the rails: limited-range black (Y=16)
/// rendered as full range comes out dark grey rather than black, and the whole
/// picture loses contrast.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum ColorRange {
    /// Nothing was signalled; limited is the safe assumption for video.
    #[default]
    Unspecified = 0,
    /// Studio range: Y 16..=235, chroma 16..=240.
    Limited = 1,
    /// Full range: 0..=255 throughout.
    Full = 2,
}

impl ColorRange {
    /// Read the range as the containers code it: 1 = limited (broadcast),
    /// 2 = full, anything else unsignalled.
    pub const fn from_code(code: u8) -> Self {
        match code {
            1 => Self::Limited,
            2 => Self::Full,
            _ => Self::Unspecified,
        }
    }

    /// Whether to apply studio-range expansion. Unsignalled reads as limited,
    /// because that is what essentially every decoder in this tree emits.
    pub const fn is_limited(self) -> bool {
        !matches!(self, ColorRange::Full)
    }
}

/// The colour primaries, as H.273 codes. Carried, not yet acted on — a
/// consumer that wants to render wide gamut correctly needs it, and dropping
/// it at the demuxer would make that impossible later.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum ColorPrimaries {
    /// Nothing was signalled.
    #[default]
    Unspecified = 2,
    /// ITU-R BT.709.
    Bt709 = 1,
    /// ITU-R BT.470BG / EBU 3213.
    Bt470bg = 5,
    /// SMPTE 170M.
    Smpte170m = 6,
    /// ITU-R BT.2020.
    Bt2020 = 9,
}

impl ColorPrimaries {
    /// Read an H.273 `ColourPrimaries` code, leniently — see
    /// [`ColorMatrix::from_h273`].
    pub const fn from_h273(code: u8) -> Self {
        match code {
            1 => Self::Bt709,
            5 => Self::Bt470bg,
            6 => Self::Smpte170m,
            9 => Self::Bt2020,
            _ => Self::Unspecified,
        }
    }
}

/// The transfer function, as H.273 codes. Carried, not yet acted on — the same
/// argument as [`ColorPrimaries`], and the door to HDR when someone opens it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum TransferFunction {
    /// Nothing was signalled.
    #[default]
    Unspecified = 2,
    /// ITU-R BT.709.
    Bt709 = 1,
    /// sRGB / IEC 61966-2-1.
    Srgb = 13,
    /// ITU-R BT.2020, 10-bit.
    Bt2020_10 = 14,
    /// SMPTE ST 2084 (PQ).
    Pq = 16,
    /// ARIB STD-B67 (HLG).
    Hlg = 18,
}

impl TransferFunction {
    /// Read an H.273 `TransferCharacteristics` code, leniently — see
    /// [`ColorMatrix::from_h273`].
    pub const fn from_h273(code: u8) -> Self {
        match code {
            1 => Self::Bt709,
            13 => Self::Srgb,
            14 => Self::Bt2020_10,
            16 => Self::Pq,
            18 => Self::Hlg,
            _ => Self::Unspecified,
        }
    }
}

/// What a video stream says about its own colour (#265).
///
/// Travels on [`Metadata`](crate::metadata::Metadata), **not** inside
/// [`VideoFormat`] — the same call [`PlaneLayout`] and
/// [`CodedVideoFormat`] made, for the same reason. `MediaFormat::compatible`
/// compares `VideoRaw` by whole-struct equality, so a field here would become a
/// negotiation axis and a sink declaring "any raw video" would start refusing
/// BT.709; and `Metadata::set_video_dims` rebuilds `VideoFormat` from scratch,
/// so a field there would evaporate at every one of its call sites.
///
/// Every axis defaults to `Unspecified`, which means "nothing said" and *not*
/// "assume the default" — a consumer chooses its own fallback, and a file that
/// actually declared something must outrank that guess.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct ColorInfo {
    /// Y'CbCr ↔ R'G'B' matrix.
    pub matrix: ColorMatrix,
    /// Full or studio range.
    pub range: ColorRange,
    /// Colour primaries.
    pub primaries: ColorPrimaries,
    /// Transfer function.
    pub transfer: TransferFunction,
}

impl ColorInfo {
    /// Whether anything at all was signalled.
    pub const fn is_unspecified(self) -> bool {
        matches!(self.matrix, ColorMatrix::Unspecified)
            && matches!(self.range, ColorRange::Unspecified)
            && matches!(self.primaries, ColorPrimaries::Unspecified)
            && matches!(self.transfer, TransferFunction::Unspecified)
    }

    /// Fill each unsignalled axis from `fallback`, axis by axis.
    ///
    /// How a decoder reconciles what the bitstream said with what the
    /// container said (#265): the bitstream is the closer source and wins
    /// where it spoke, but an axis it left unspecified must not erase the
    /// container's answer. Whole-struct precedence would do exactly that —
    /// AV1 sequence headers routinely signal a matrix and nothing else.
    pub const fn or(self, fallback: ColorInfo) -> ColorInfo {
        ColorInfo {
            matrix: match self.matrix {
                ColorMatrix::Unspecified => fallback.matrix,
                v => v,
            },
            range: match self.range {
                ColorRange::Unspecified => fallback.range,
                v => v,
            },
            primaries: match self.primaries {
                ColorPrimaries::Unspecified => fallback.primaries,
                v => v,
            },
            transfer: match self.transfer {
                TransferFunction::Unspecified => fallback.transfer,
                v => v,
            },
        }
    }

    /// The matrix, or `fallback` when the stream said nothing.
    pub const fn matrix_or(self, fallback: ColorMatrix) -> ColorMatrix {
        match self.matrix {
            ColorMatrix::Unspecified => fallback,
            signalled => signalled,
        }
    }
}

/// How a decoded frame should be turned into a picture on screen (#266).
///
/// Two things a container knows that the pixel grid does not: whether the
/// pixels are square, and which way up the camera was held. Both are properties
/// of *presentation*, so they ride [`Metadata`](crate::metadata::Metadata)
/// beside [`ColorInfo`] rather than sitting in [`VideoFormat`] — same argument,
/// and see [`ColorInfo`] for the two halves of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DisplayGeometry {
    /// Pixel aspect ratio as `(numerator, denominator)`.
    ///
    /// `(1, 1)` is square, and is what a frame that signalled nothing gets.
    /// Anamorphic DVD content is the common non-square case: 720x480 stored
    /// pixels at 32:27 displays as 16:9.
    pub par: (u32, u32),
    /// How far to rotate the stored frame to display it upright.
    pub rotation: Rotation,
}

impl Default for DisplayGeometry {
    fn default() -> Self {
        Self {
            par: (1, 1),
            rotation: Rotation::None,
        }
    }
}

impl DisplayGeometry {
    /// Whether this is the identity — square pixels, no rotation.
    ///
    /// A producer answers `None` rather than stamping this, so a consumer can
    /// tell "nothing to do" from "nobody looked" — and so an element that
    /// forwards metadata does not have to invent a value.
    pub fn is_identity(self) -> bool {
        self == Self::default()
    }

    /// The picture's displayed size, in pixels, for a stored `width`x`height`.
    ///
    /// Applies the aspect ratio and then the rotation's axis swap, which is
    /// the order that matters: a 90-degree rotation of an anamorphic frame is
    /// tall-and-stretched, not wide-and-stretched.
    pub fn display_size(self, width: u32, height: u32) -> (u32, u32) {
        let (num, den) = self.par;
        let scaled = if num == 0 || den == 0 || num == den {
            width
        } else {
            // Round rather than truncate: 720 * 32 / 27 is 853.33, and 853 is
            // the number every other player shows.
            ((u64::from(width) * u64::from(num) + u64::from(den) / 2) / u64::from(den)).max(1)
                as u32
        };
        if self.rotation.swaps_axes() {
            (height, scaled)
        } else {
            (scaled, height)
        }
    }
}

/// Clockwise rotation to apply when displaying a frame (#266).
///
/// Only the four right angles: those are what a container's display matrix can
/// express without resampling, and what every consumer in this tree can apply
/// as a coordinate swap rather than a filter. An arbitrary affine transform is
/// refused by the parsers rather than approximated.
///
/// The discriminants are quarter-turns, not degrees — they double as the wire
/// code, and 270 does not fit in a `u8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum Rotation {
    /// Display as stored.
    #[default]
    None = 0,
    /// Rotate 90 degrees clockwise.
    Cw90 = 1,
    /// Rotate 180 degrees.
    Cw180 = 2,
    /// Rotate 270 degrees clockwise (90 anticlockwise).
    Cw270 = 3,
}

impl Rotation {
    /// Whether displaying swaps width and height.
    pub const fn swaps_axes(self) -> bool {
        matches!(self, Rotation::Cw90 | Rotation::Cw270)
    }

    /// Degrees clockwise: 0, 90, 180 or 270.
    pub const fn degrees(self) -> u16 {
        match self {
            Rotation::None => 0,
            Rotation::Cw90 => 90,
            Rotation::Cw180 => 180,
            Rotation::Cw270 => 270,
        }
    }

    /// This turn and then `other`: the two right angles added.
    ///
    /// How a viewer's own turn sits on top of the one the container asked
    /// for — a phone video stored sideways and turned once more by hand is
    /// upside down, not sideways the other way.
    pub const fn then(self, other: Rotation) -> Rotation {
        match (self as u8 + other as u8) % 4 {
            0 => Rotation::None,
            1 => Rotation::Cw90,
            2 => Rotation::Cw180,
            _ => Rotation::Cw270,
        }
    }

    /// Read a clockwise angle in degrees; anything but a right angle is
    /// `None` — see the type docs.
    pub const fn from_degrees(degrees: u16) -> Option<Self> {
        Some(match degrees % 360 {
            0 => Rotation::None,
            90 => Rotation::Cw90,
            180 => Rotation::Cw180,
            270 => Rotation::Cw270,
            _ => return None,
        })
    }
}

/// Maximum number of planes a [`PlaneLayout`] can describe.
pub const MAX_PLANES: usize = 4;

/// One plane's position within a video buffer: byte offset of its first
/// row and the byte distance between consecutive rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PlaneDesc {
    /// Byte offset of the plane's first row within the buffer.
    pub offset: usize,
    /// Byte stride between consecutive rows (≥ the row's used bytes).
    pub stride: usize,
}

/// A plane resolved against a concrete format + geometry: everything a
/// consumer needs to walk it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedPlane {
    /// Byte offset of the plane's first row within the buffer.
    pub offset: usize,
    /// Byte stride between consecutive rows.
    pub stride: usize,
    /// Number of rows.
    pub rows: usize,
    /// Used bytes per row (≤ stride).
    pub row_bytes: usize,
}

/// Per-buffer plane layout for raw video (#194): where each plane starts
/// and how far apart its rows are. The packed layout — offsets dense,
/// stride == row bytes — is the degenerate case every consumer assumed
/// before strided (External) buffers existed; [`PlaneLayout::packed`] is
/// its single source of truth.
///
/// Travels on `Metadata` (`set_video_planes`/`plane_layout`), NOT inside
/// [`VideoFormat`]: layout is per-buffer state, while `VideoFormat` is the
/// stream format — `Copy + Eq + Hash`, compared for compatibility, and
/// encoded onto the IPC wire. A stride difference must not make two hops
/// "incompatible", and strided buffers never cross IPC anyway.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneLayout {
    planes: [PlaneDesc; MAX_PLANES],
    count: u8,
}

/// `(rows, row_bytes)` per plane for a format at `w`×`h` — the packed
/// geometry both [`PlaneLayout::packed`] and [`PlaneLayout::resolved`]
/// share. Subsumes the per-consumer stride derivations.
fn plane_geometry(
    format: PixelFormat,
    width: u32,
    height: u32,
) -> ([(usize, usize); MAX_PLANES], usize) {
    let w = width as usize;
    let h = height as usize;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let mut planes = [(0usize, 0usize); MAX_PLANES];
    let count = match format {
        PixelFormat::I420 => {
            planes[0] = (h, w);
            planes[1] = (ch, cw);
            planes[2] = (ch, cw);
            3
        }
        PixelFormat::Nv12 => {
            planes[0] = (h, w);
            planes[1] = (ch, cw * 2);
            2
        }
        PixelFormat::I420_10Le => {
            planes[0] = (h, w * 2);
            planes[1] = (ch, cw * 2);
            planes[2] = (ch, cw * 2);
            3
        }
        PixelFormat::P010 => {
            planes[0] = (h, w * 2);
            planes[1] = (ch, cw * 4);
            2
        }
        PixelFormat::I422 => {
            planes[0] = (h, w);
            planes[1] = (h, cw);
            planes[2] = (h, cw);
            3
        }
        PixelFormat::Yuyv | PixelFormat::Uyvy => {
            planes[0] = (h, w * 2);
            1
        }
        PixelFormat::I444 => {
            planes[0] = (h, w);
            planes[1] = (h, w);
            planes[2] = (h, w);
            3
        }
        PixelFormat::Rgb24 | PixelFormat::Bgr24 => {
            planes[0] = (h, w * 3);
            1
        }
        PixelFormat::Rgba | PixelFormat::Bgra | PixelFormat::Argb => {
            planes[0] = (h, w * 4);
            1
        }
        PixelFormat::Gray8 => {
            planes[0] = (h, w);
            1
        }
        PixelFormat::Gray16Le => {
            planes[0] = (h, w * 2);
            1
        }
    };
    (planes, count)
}

impl PlaneLayout {
    /// Build a layout from explicit plane descriptors (producer side).
    ///
    /// # Panics
    ///
    /// Panics on 0 planes or more than [`MAX_PLANES`].
    pub fn from_planes(planes: &[PlaneDesc]) -> Self {
        assert!(
            !planes.is_empty() && planes.len() <= MAX_PLANES,
            "1..={MAX_PLANES} planes required"
        );
        let mut arr = [PlaneDesc::default(); MAX_PLANES];
        arr[..planes.len()].copy_from_slice(planes);
        Self {
            planes: arr,
            count: planes.len() as u8,
        }
    }

    /// A layout another process or machine sent, checked where
    /// [`from_planes`](Self::from_planes) trusts its producer (#539).
    ///
    /// The count must be one [`MAX_PLANES`] can hold — `from_planes` panics
    /// on any other, and the count is the peer's to write. With the frame's
    /// `geometry`, the layout must also have the format's planes, each with
    /// a stride no narrower than its rows: the converters address a row as
    /// `stride * row .. + row_bytes`, and the buffer-length gate
    /// ([`full_span_len`](Self::full_span_len)) cannot see a stride that
    /// makes rows overlap. Nor may a plane end past `usize`, which that gate
    /// would wrap. The error says which rule was broken.
    pub fn received(
        planes: &[PlaneDesc],
        geometry: Option<(PixelFormat, u32, u32)>,
    ) -> Result<Self, String> {
        if planes.is_empty() || planes.len() > MAX_PLANES {
            return Err(format!(
                "{} planes, where 1..={MAX_PLANES} are possible",
                planes.len()
            ));
        }
        if let Some((format, width, height)) = geometry {
            let (geom, count) = plane_geometry(format, width, height);
            if planes.len() != count {
                return Err(format!(
                    "{} planes for {format:?}, which has {count}",
                    planes.len()
                ));
            }
            for (i, (plane, &(rows, row_bytes))) in planes.iter().zip(&geom[..count]).enumerate() {
                if plane.stride < row_bytes {
                    return Err(format!(
                        "plane {i}'s stride of {} bytes is narrower than its rows: \
                         {row_bytes} bytes of {format:?} at {width}x{height}",
                        plane.stride
                    ));
                }
                // `full_span_len` and `required_len` add these unchecked; a
                // plane whose end is past `usize` cannot lie in any buffer.
                // Wire offsets and strides are `u32`, which a 64-bit `usize`
                // always holds, but a 32-bit one (wasm) does not.
                if plane
                    .stride
                    .checked_mul(rows)
                    .and_then(|span| span.checked_add(plane.offset))
                    .is_none()
                {
                    return Err(format!(
                        "plane {i} at offset {} with a stride of {} bytes over {rows} rows \
                         ends past any address",
                        plane.offset, plane.stride
                    ));
                }
            }
        }
        Ok(Self::from_planes(planes))
    }

    /// The plane descriptors.
    pub fn planes(&self) -> &[PlaneDesc] {
        &self.planes[..self.count as usize]
    }

    /// The packed layout for a format at `w`×`h`: offsets dense, stride ==
    /// used row bytes. What every arena-copying producer emits.
    pub fn packed(format: PixelFormat, width: u32, height: u32) -> Self {
        let (geom, count) = plane_geometry(format, width, height);
        let mut planes = [PlaneDesc::default(); MAX_PLANES];
        let mut offset = 0usize;
        for (i, &(rows, row_bytes)) in geom[..count].iter().enumerate() {
            planes[i] = PlaneDesc {
                offset,
                stride: row_bytes,
            };
            offset += rows * row_bytes;
        }
        Self {
            planes,
            count: count as u8,
        }
    }

    /// Whether this layout IS the packed layout for the geometry.
    pub fn is_packed(&self, format: PixelFormat, width: u32, height: u32) -> bool {
        *self == Self::packed(format, width, height)
    }

    /// Minimum buffer length this layout requires: max over planes of
    /// `offset + stride × (rows − 1) + row_bytes`.
    pub fn required_len(&self, format: PixelFormat, width: u32, height: u32) -> usize {
        self.resolved(format, width, height)
            .map(|p| p.offset + p.stride * (p.rows.saturating_sub(1)) + p.row_bytes)
            .max()
            .unwrap_or(0)
    }

    /// Each plane resolved with its packed row geometry: the one
    /// consumer-facing walk. Plane count mismatches between the layout and
    /// the format resolve to the smaller count.
    pub fn resolved(
        &self,
        format: PixelFormat,
        width: u32,
        height: u32,
    ) -> impl Iterator<Item = ResolvedPlane> + '_ {
        let (geom, count) = plane_geometry(format, width, height);
        let n = (self.count as usize).min(count);
        (0..n).map(move |i| ResolvedPlane {
            offset: self.planes[i].offset,
            stride: self.planes[i].stride,
            rows: geom[i].0,
            row_bytes: geom[i].1,
        })
    }

    /// Buffer length at which every plane is addressable for its full
    /// `stride * rows`, not merely up to its last row's used bytes.
    ///
    /// [`required_len`](Self::required_len) is the minimum a row-by-row
    /// reader needs. Some consumers need more: the SIMD colorspace backend
    /// walks planes with `chunks_exact(stride)` and silently drops a final
    /// partial chunk, so a plane whose buffer ends tight against its last
    /// row loses that row. Producers of strided frames should allocate to
    /// this length — real ones already do (dav1d aligns plane heights to
    /// 128 rows, V4L2 gives `bytesperline * height`) — and consumers that
    /// need it check against it and repack when it is not met.
    pub fn full_span_len(&self, format: PixelFormat, width: u32, height: u32) -> usize {
        self.resolved(format, width, height)
            .map(|p| p.offset + p.stride * p.rows)
            .max()
            .unwrap_or(0)
    }

    /// Row-copy a frame in this layout into a packed destination. Returns
    /// the packed length written.
    pub fn repack_into(
        &self,
        src: &[u8],
        format: PixelFormat,
        width: u32,
        height: u32,
        dst: &mut [u8],
    ) -> Result<usize, String> {
        let need_src = self.required_len(format, width, height);
        if src.len() < need_src {
            return Err(format!(
                "strided source too small: layout needs {need_src} bytes, got {}",
                src.len()
            ));
        }
        let mut out = 0usize;
        for plane in self.resolved(format, width, height) {
            let need_dst = out + plane.rows * plane.row_bytes;
            if dst.len() < need_dst {
                return Err(format!(
                    "packed destination too small: need {need_dst} bytes, got {}",
                    dst.len()
                ));
            }
            for row in 0..plane.rows {
                let s = plane.offset + row * plane.stride;
                dst[out..out + plane.row_bytes].copy_from_slice(&src[s..s + plane.row_bytes]);
                out += plane.row_bytes;
            }
        }
        Ok(out)
    }
}

/// Pixel formats (color space and memory layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
#[repr(u8)]
pub enum PixelFormat {
    // ========================================================================
    // YUV 4:2:0 formats (most common)
    // ========================================================================
    /// YUV 4:2:0 planar (Y plane, then U plane, then V plane).
    /// Most common format for video codecs.
    #[default]
    I420 = 0,
    /// YUV 4:2:0 semi-planar (Y plane, then interleaved UV plane).
    /// Common for hardware decoders.
    Nv12,
    /// YUV 4:2:0 planar, 10-bit little endian.
    /// Used by 10-bit HEVC, AV1.
    I420_10Le,
    /// YUV 4:2:0 semi-planar, 10-bit.
    /// Common for 10-bit hardware decoders.
    P010,

    // ========================================================================
    // YUV 4:2:2 formats (broadcast quality)
    // ========================================================================
    /// YUV 4:2:2 planar (Y plane, then U plane, then V plane).
    I422,
    /// YUV 4:2:2 packed (Y0 U Y1 V).
    Yuyv,
    /// YUV 4:2:2 packed (U Y0 V Y1).
    Uyvy,

    // ========================================================================
    // YUV 4:4:4 formats (full chroma)
    // ========================================================================
    /// YUV 4:4:4 planar.
    I444,

    // ========================================================================
    // RGB formats
    // ========================================================================
    /// RGB 8-bit per channel, packed (24 bits/pixel).
    Rgb24,
    /// RGBA 8-bit per channel, packed (32 bits/pixel).
    Rgba,
    /// BGR 8-bit per channel, packed (24 bits/pixel).
    Bgr24,
    /// BGRA 8-bit per channel, packed (32 bits/pixel).
    Bgra,
    /// ARGB 8-bit per channel, packed (32 bits/pixel).
    Argb,

    // ========================================================================
    // Grayscale formats
    // ========================================================================
    /// 8-bit grayscale.
    Gray8,
    /// 16-bit grayscale little endian.
    Gray16Le,
}

impl PixelFormat {
    /// Every 8-bit format the conversion engine reads, and every format the
    /// scaling engine resizes.
    ///
    /// The vocabulary is deliberately wider than this — it can *name* 4:2:2
    /// and 4:4:4 planar formats that no engine handles. This is the subset
    /// an element should advertise on its input if it delegates to the
    /// converters; the [`HIGH_BIT_DEPTH`](Self::HIGH_BIT_DEPTH) formats are
    /// not in it.
    ///
    /// Not all of them are written: the conversion engine turns nothing into
    /// YUYV, UYVY or Gray8, and its `VideoConvert::converts` says which pairs
    /// it has code for.
    pub const CONVERTIBLE: [PixelFormat; 9] = [
        PixelFormat::I420,
        PixelFormat::Nv12,
        PixelFormat::Yuyv,
        PixelFormat::Uyvy,
        PixelFormat::Rgb24,
        PixelFormat::Rgba,
        PixelFormat::Bgr24,
        PixelFormat::Bgra,
        PixelFormat::Gray8,
    ];

    /// Formats of more than 8 bits a sample, which the converter **reads**
    /// (#324): to 8-bit planes of the same layout (I420, NV12) and to RGB.
    /// Nothing writes them and the scaler does not take them, so an element
    /// advertising [`CONVERTIBLE`](Self::CONVERTIBLE) is right to leave them
    /// out.
    pub const HIGH_BIT_DEPTH: [PixelFormat; 2] = [PixelFormat::I420_10Le, PixelFormat::P010];

    /// Whether there is conversion code for this format at all — as input at
    /// least ([`CONVERTIBLE`](Self::CONVERTIBLE) or
    /// [`HIGH_BIT_DEPTH`](Self::HIGH_BIT_DEPTH)). The rest can be named,
    /// negotiated and carried, and not converted.
    pub fn is_convertible(&self) -> bool {
        Self::CONVERTIBLE.contains(self) || Self::HIGH_BIT_DEPTH.contains(self)
    }

    /// Returns the number of bytes per pixel for packed formats.
    /// For planar formats and packed YUV 4:2:2, returns None (use buffer_size instead).
    pub fn bytes_per_pixel(&self) -> Option<usize> {
        match self {
            PixelFormat::I420 | PixelFormat::Nv12 => None,
            PixelFormat::I422 | PixelFormat::I444 => None,
            PixelFormat::Yuyv | PixelFormat::Uyvy => None, // 2 bytes per pixel average
            PixelFormat::Rgb24 | PixelFormat::Bgr24 => Some(3),
            PixelFormat::Rgba | PixelFormat::Bgra | PixelFormat::Argb => Some(4),
            PixelFormat::Gray8 => Some(1),
            PixelFormat::Gray16Le => Some(2),
            PixelFormat::I420_10Le | PixelFormat::P010 => None,
        }
    }

    /// Calculate total buffer size for given dimensions (a packed frame: no
    /// row padding).
    pub fn buffer_size(&self, width: u32, height: u32) -> usize {
        let w = width as usize;
        let h = height as usize;
        match self {
            PixelFormat::I420 => w * h + 2 * (w / 2) * (h / 2), // Y + U + V
            PixelFormat::Nv12 => w * h + (w / 2) * (h / 2) * 2, // Y + UV interleaved
            PixelFormat::I422 => w * h + 2 * (w / 2) * h,
            PixelFormat::I444 => w * h * 3,
            PixelFormat::Yuyv | PixelFormat::Uyvy => w * h * 2, // 4 bytes per 2 pixels
            PixelFormat::Rgb24 | PixelFormat::Bgr24 => w * h * 3,
            PixelFormat::Rgba | PixelFormat::Bgra | PixelFormat::Argb => w * h * 4,
            PixelFormat::Gray8 => w * h,
            PixelFormat::Gray16Le => w * h * 2,
            // Two bytes a sample, the 4:2:0 sample count.
            PixelFormat::I420_10Le | PixelFormat::P010 => 2 * (w * h + 2 * (w / 2) * (h / 2)),
        }
    }

    /// Returns true if this is a YUV format.
    pub fn is_yuv(&self) -> bool {
        matches!(
            self,
            PixelFormat::I420
                | PixelFormat::Nv12
                | PixelFormat::I422
                | PixelFormat::I444
                | PixelFormat::Yuyv
                | PixelFormat::Uyvy
                | PixelFormat::I420_10Le
                | PixelFormat::P010
        )
    }

    /// Returns true for the YUV formats of more than 8 bits a sample — which
    /// the converters read and do not write.
    pub fn is_high_bit_depth(&self) -> bool {
        matches!(self, PixelFormat::I420_10Le | PixelFormat::P010)
    }

    /// The 8-bit format of the same layout — what a high-bit-depth format is
    /// read into with no colour maths (#324). Every other format is its own.
    pub fn eight_bit(&self) -> PixelFormat {
        match self {
            PixelFormat::I420_10Le => PixelFormat::I420,
            PixelFormat::P010 => PixelFormat::Nv12,
            other => *other,
        }
    }

    /// Returns true if this is an RGB format.
    pub fn is_rgb(&self) -> bool {
        matches!(
            self,
            PixelFormat::Rgb24
                | PixelFormat::Rgba
                | PixelFormat::Bgr24
                | PixelFormat::Bgra
                | PixelFormat::Argb
        )
    }

    /// Try to parse a V4L2 fourcc code into a PixelFormat.
    ///
    /// `None` for a format with no variant here, among them `RGBP`, which is
    /// RGB565: two bytes a pixel, not four (#847). `RGB4` is V4L2's RGB32,
    /// whose first byte is the alpha or padding one.
    pub fn from_fourcc(fourcc: &[u8; 4]) -> Option<Self> {
        match fourcc {
            b"YUYV" | b"YUY2" => Some(PixelFormat::Yuyv),
            b"UYVY" => Some(PixelFormat::Uyvy),
            b"I420" | b"YU12" => Some(PixelFormat::I420),
            b"NV12" => Some(PixelFormat::Nv12),
            b"RGB3" => Some(PixelFormat::Rgb24),
            b"BGR3" => Some(PixelFormat::Bgr24),
            b"RGB4" => Some(PixelFormat::Argb),
            b"GREY" | b"Y800" => Some(PixelFormat::Gray8),
            b"P010" => Some(PixelFormat::P010),
            _ => None,
        }
    }
}

/// Video codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum VideoCodec {
    /// H.264 / AVC.
    H264,
    /// H.265 / HEVC.
    H265,
    /// VP8.
    Vp8,
    /// VP9.
    Vp9,
    /// AV1.
    Av1,
    /// Motion JPEG — a stream of independently decodable JPEG frames.
    ///
    /// Appended last on purpose: `descriptor_enum_discriminants_locked` in
    /// `memory::ipc_ring` pins `H264 as u8 == 0` and `Av1 as u8 == 4`, so a
    /// new variant may only go on the end. A peer that predates this variant
    /// decodes it as "unknown codec" and degrades to `format: None` rather
    /// than misreading an existing one.
    Mjpeg,
}

/// Encoded video format: the codec plus the geometry of the pictures it
/// carries (16 bytes, `Copy`).
///
/// The mirror of [`VideoFormat`] for compressed data, and deliberately *not*
/// part of [`MediaFormat::Video`]: caps declarations
/// (`Caps::new(MediaFormat::Video(VideoCodec::H264))`) and producers that know
/// the codec but not the geometry — the RTP depayloaders, for instance — must
/// stay expressible. Geometry rides on [`Metadata::set_coded_video_dims`]
/// instead, next to the codec it describes.
///
/// [`Metadata::set_coded_video_dims`]: crate::metadata::Metadata::set_coded_video_dims
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CodedVideoFormat {
    /// The codec these bytes are encoded with.
    pub codec: VideoCodec,
    /// Coded picture width in pixels.
    pub width: u32,
    /// Coded picture height in pixels.
    pub height: u32,
    /// Frame rate, when the producer knows it.
    pub framerate: Framerate,
}

impl CodedVideoFormat {
    /// Create an encoded video format.
    pub const fn new(codec: VideoCodec, width: u32, height: u32, framerate: Framerate) -> Self {
        Self {
            codec,
            width,
            height,
            framerate,
        }
    }
}

/// Frame rate as numerator/denominator (8 bytes, Copy).
///
/// Using a fraction allows exact representation of common framerates
/// like 29.97 fps (30000/1001) and 23.976 fps (24000/1001).
///
/// Compared, ordered and hashed by value (#585): `30/1 == 60/2`. A zero
/// denominator is no rate: `x/0` sorts after every rate, and `0/0` after
/// that.
#[derive(Clone, Copy, Debug)]
pub struct Framerate {
    /// Numerator (frames).
    pub num: u32,
    /// Denominator (time units).
    pub den: u32,
}

impl Framerate {
    /// Create a new framerate.
    pub const fn new(num: u32, den: u32) -> Self {
        Self { num, den }
    }

    /// 24 fps (film).
    pub const FPS_24: Self = Self::new(24, 1);
    /// 25 fps (PAL).
    pub const FPS_25: Self = Self::new(25, 1);
    /// 30 fps.
    pub const FPS_30: Self = Self::new(30, 1);
    /// 60 fps.
    pub const FPS_60: Self = Self::new(60, 1);
    /// 29.97 fps (NTSC).
    pub const FPS_29_97: Self = Self::new(30000, 1001);
    /// 23.976 fps (film on NTSC).
    pub const FPS_23_976: Self = Self::new(24000, 1001);

    /// Get the framerate as a floating-point value.
    #[inline]
    pub fn fps(&self) -> f64 {
        self.num as f64 / self.den.max(1) as f64
    }

    /// Get frame duration in nanoseconds.
    #[inline]
    pub const fn frame_duration_ns(&self) -> u64 {
        if self.num == 0 {
            return 0;
        }
        (self.den as u64 * 1_000_000_000) / self.num as u64
    }
}

impl Default for Framerate {
    fn default() -> Self {
        Self::FPS_30
    }
}

impl Framerate {
    /// The fraction in lowest terms: what the comparisons and the hash read,
    /// so that the rates they call equal hash alike. `x/0` is `1/0`, `0/0`
    /// stays.
    fn reduced(self) -> (u32, u32) {
        if self.den == 0 {
            return (self.num.min(1), 0);
        }
        let (mut a, mut b) = (self.num, self.den);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        (self.num / a, self.den / a)
    }
}

impl PartialEq for Framerate {
    fn eq(&self, other: &Self) -> bool {
        self.reduced() == other.reduced()
    }
}

impl Eq for Framerate {}

impl std::hash::Hash for Framerate {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.reduced().hash(state);
    }
}

impl PartialOrd for Framerate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Framerate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // No rate (a zero denominator) after every rate: cross-multiplying
        // would call `0/0` equal to all of them.
        match (self.den, other.den) {
            (0, 0) => other.num.min(1).cmp(&self.num.min(1)),
            (0, _) => std::cmp::Ordering::Greater,
            (_, 0) => std::cmp::Ordering::Less,
            // Compare as fractions: a/b vs c/d => a*d vs c*b
            _ => {
                let lhs = (self.num as u64) * (other.den as u64);
                let rhs = (other.num as u64) * (self.den as u64);
                lhs.cmp(&rhs)
            }
        }
    }
}

// ============================================================================
// Audio Formats
// ============================================================================

/// Raw audio format (8 bytes, Copy).
///
/// Describes uncompressed audio samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct AudioFormat {
    /// Sample rate in Hz (e.g., 44100, 48000).
    pub sample_rate: u32,
    /// Number of channels (1 = mono, 2 = stereo).
    pub channels: u16,
    /// Sample format (bit depth and type).
    pub sample_format: SampleFormat,
}

impl AudioFormat {
    /// Create a new audio format.
    pub const fn new(sample_rate: u32, channels: u16, sample_format: SampleFormat) -> Self {
        Self {
            sample_rate,
            channels,
            sample_format,
        }
    }

    /// CD quality: 44100 Hz, stereo, 16-bit signed.
    pub const CD_QUALITY: Self = Self::new(44100, 2, SampleFormat::S16Le);

    /// DVD quality: 48000 Hz, stereo, 16-bit signed.
    pub const DVD_QUALITY: Self = Self::new(48000, 2, SampleFormat::S16Le);

    /// Get bytes per sample (for one channel).
    pub const fn bytes_per_sample(&self) -> usize {
        self.sample_format.bytes_per_sample()
    }

    /// Get bytes per frame (all channels for one sample time).
    pub const fn bytes_per_frame(&self) -> usize {
        self.sample_format.bytes_per_sample() * self.channels as usize
    }

    /// Get a typical buffer size for this audio format.
    ///
    /// Returns size for ~10ms of audio, which is a common buffer duration
    /// used in real-time audio processing.
    pub const fn frame_size(&self) -> usize {
        // 10ms worth of samples
        let samples_per_buffer = self.sample_rate as usize / 100;
        samples_per_buffer * self.bytes_per_frame()
    }
}

/// Audio sample formats: the sample type and its byte order.
///
/// One vocabulary for caps, `Metadata.format`, the wire, the converters and
/// the codecs (#462). Byte order is part of the name because it is part of
/// the bytes: a format that travels between machines cannot mean "whatever
/// this one uses". Every producer in the tree makes little-endian samples;
/// the big-endian variants exist for what arrives from outside (network
/// PCM, some containers) and are what `AudioConvert` reads and writes.
///
/// The first four keep the discriminants — and so the wire codes — they had
/// when the enum carried no byte order and meant little-endian in practice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
#[repr(u8)]
pub enum SampleFormat {
    /// Signed 16-bit integer, little-endian (most common).
    #[default]
    S16Le = 0,
    /// Signed 32-bit integer, little-endian.
    S32Le,
    /// 32-bit floating point (-1.0 to 1.0), little-endian.
    F32Le,
    /// Unsigned 8-bit integer (0-255, centre at 128).
    U8,
    /// Signed 16-bit integer, big-endian.
    S16Be,
    /// Signed 32-bit integer, big-endian.
    S32Be,
    /// 32-bit floating point, big-endian.
    F32Be,
    /// 64-bit floating point (-1.0 to 1.0), little-endian.
    F64Le,
    /// 64-bit floating point, big-endian.
    F64Be,
}

impl SampleFormat {
    /// Every variant, in wire-code order.
    pub const ALL: [SampleFormat; 9] = [
        Self::S16Le,
        Self::S32Le,
        Self::F32Le,
        Self::U8,
        Self::S16Be,
        Self::S32Be,
        Self::F32Be,
        Self::F64Le,
        Self::F64Be,
    ];

    /// Bytes per sample.
    pub const fn bytes_per_sample(&self) -> usize {
        match self {
            Self::U8 => 1,
            Self::S16Le | Self::S16Be => 2,
            Self::S32Le | Self::S32Be | Self::F32Le | Self::F32Be => 4,
            Self::F64Le | Self::F64Be => 8,
        }
    }

    /// Whether the samples are little-endian (`U8` has no byte order and
    /// answers yes).
    pub const fn is_little_endian(&self) -> bool {
        !matches!(self, Self::S16Be | Self::S32Be | Self::F32Be | Self::F64Be)
    }

    /// The byte that, repeated, is digital silence: zero for the signed and
    /// float formats; `U8` is offset-binary, so its zero point is mid-scale.
    pub const fn silence_byte(&self) -> u8 {
        match self {
            Self::U8 => 0x80,
            _ => 0,
        }
    }

    /// Whether the samples are floating point.
    pub const fn is_float(&self) -> bool {
        matches!(self, Self::F32Le | Self::F32Be | Self::F64Le | Self::F64Be)
    }
}

/// Audio codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AudioCodec {
    /// Opus (modern, efficient).
    Opus,
    /// AAC.
    Aac,
    /// MPEG-1/2 audio: Layer III (MP3), and Layers I and II, which carry
    /// the same headers and one decoder reads (#323).
    Mp3,
    /// G.711 μ-law.
    Pcmu,
    /// G.711 A-law.
    Pcma,
    /// Vorbis.
    Vorbis,
    /// E-AC-3 (Dolby Digital Plus); covers plain AC-3 as well.
    Eac3,
    /// FLAC (#323).
    Flac,
}

// ============================================================================
// RTP Format
// ============================================================================

/// RTP stream format (8 bytes, Copy).
///
/// Describes the format of an RTP stream including payload type and encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RtpFormat {
    /// RTP payload type (0-127).
    pub payload_type: u8,
    /// Clock rate in Hz.
    pub clock_rate: u32,
    /// What's inside the RTP payload.
    pub encoding: RtpEncoding,
}

impl RtpFormat {
    /// Create a new RTP format.
    pub const fn new(payload_type: u8, clock_rate: u32, encoding: RtpEncoding) -> Self {
        Self {
            payload_type,
            clock_rate,
            encoding,
        }
    }

    /// H.264 video over RTP (dynamic payload type 96).
    pub const H264: Self = Self::new(96, 90000, RtpEncoding::H264);

    /// H.265 video over RTP (dynamic payload type 97).
    pub const H265: Self = Self::new(97, 90000, RtpEncoding::H265);

    /// Opus audio over RTP (dynamic payload type 111).
    pub const OPUS: Self = Self::new(111, 48000, RtpEncoding::Opus);

    /// PCMU audio (G.711 μ-law, payload type 0).
    pub const PCMU: Self = Self::new(0, 8000, RtpEncoding::Pcmu);

    /// PCMA audio (G.711 A-law, payload type 8).
    pub const PCMA: Self = Self::new(8, 8000, RtpEncoding::Pcma);
}

/// What's inside the RTP payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RtpEncoding {
    /// H.264 / AVC video.
    H264,
    /// H.265 / HEVC video.
    H265,
    /// VP8 video.
    Vp8,
    /// VP9 video.
    Vp9,
    /// Opus audio.
    Opus,
    /// G.711 μ-law audio.
    Pcmu,
    /// G.711 A-law audio.
    Pcma,
    /// AV1 video.
    Av1,
    /// Dynamic/unknown payload type.
    Dynamic(u8),
}

// ============================================================================
// Codec Data
// ============================================================================

/// Codec initialization data (SPS/PPS for H.264, etc.).
///
/// Only allocated when codec requires out-of-band configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct CodecData(Box<[u8]>);

impl CodecData {
    /// Create new codec data from bytes.
    pub fn new(data: impl Into<Box<[u8]>>) -> Self {
        Self(data.into())
    }

    /// Get the data as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }

    /// Get the length of the codec data.
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Check if empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl AsRef<[u8]> for CodecData {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl From<Vec<u8>> for CodecData {
    fn from(v: Vec<u8>) -> Self {
        Self(v.into_boxed_slice())
    }
}

impl From<&[u8]> for CodecData {
    fn from(s: &[u8]) -> Self {
        Self(s.into())
    }
}

// ============================================================================
// Memory Layout - alignment requirements for SIMD optimization
// ============================================================================

/// Memory layout requirements for video buffers.
///
/// SIMD operations require specific memory alignment for optimal performance:
/// - SSE: 16-byte alignment
/// - AVX/AVX2: 32-byte alignment
/// - AVX-512: 64-byte alignment
///
/// Stride padding ensures each row starts at an aligned address.
///
/// # Example
///
/// ```rust
/// use parallax_core::format::MemoryLayout;
///
/// // Request AVX-optimized alignment
/// let layout = MemoryLayout::AVX;
///
/// // Calculate padded stride for 1920-wide RGBA image
/// let stride = layout.padded_stride(1920, 4); // 7680 bytes, already aligned
///
/// // For 1921-wide image, stride would be padded to 7712 (next 32-byte boundary)
/// let stride2 = layout.padded_stride(1921, 4);
/// assert_eq!(stride2, 7712);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemoryLayout {
    /// Required alignment for buffer start address (in bytes).
    /// Common values: 1 (none), 16 (SSE), 32 (AVX), 64 (AVX-512/cache line).
    pub alignment: u32,

    /// Stride alignment for each row (in bytes).
    /// If > 1, stride = align_up(width * bytes_per_pixel, stride_alignment).
    /// Common values: 1 (none), 16, 32, 64.
    pub stride_alignment: u32,

    /// Extra padding at end of each plane (in bytes).
    /// Useful for SIMD that may read past the end of a row.
    pub plane_padding: u32,
}

impl MemoryLayout {
    /// No alignment requirements (any alignment acceptable).
    pub const NONE: Self = Self {
        alignment: 1,
        stride_alignment: 1,
        plane_padding: 0,
    };

    /// SSE-optimized: 16-byte alignment.
    pub const SSE: Self = Self {
        alignment: 16,
        stride_alignment: 16,
        plane_padding: 0,
    };

    /// AVX/AVX2-optimized: 32-byte alignment.
    pub const AVX: Self = Self {
        alignment: 32,
        stride_alignment: 32,
        plane_padding: 0,
    };

    /// AVX-512 / cache-line optimized: 64-byte alignment.
    pub const AVX512: Self = Self {
        alignment: 64,
        stride_alignment: 64,
        plane_padding: 0,
    };

    /// Create a custom layout.
    pub const fn new(alignment: u32, stride_alignment: u32, plane_padding: u32) -> Self {
        Self {
            alignment,
            stride_alignment,
            plane_padding,
        }
    }

    /// Calculate padded stride for given width and bytes per pixel.
    ///
    /// Returns the smallest stride >= width * bytes_per_pixel that
    /// satisfies the stride_alignment requirement.
    #[inline]
    pub const fn padded_stride(&self, width: u32, bytes_per_pixel: u32) -> u32 {
        let raw_stride = width * bytes_per_pixel;
        if self.stride_alignment <= 1 {
            raw_stride
        } else {
            let align = self.stride_alignment;
            raw_stride.div_ceil(align) * align
        }
    }

    /// Calculate total buffer size for a single plane with alignment padding.
    #[inline]
    pub const fn plane_size(&self, width: u32, height: u32, bytes_per_pixel: u32) -> usize {
        let stride = self.padded_stride(width, bytes_per_pixel);
        (stride as usize * height as usize) + self.plane_padding as usize
    }

    /// Merge with another layout, taking the stricter requirements.
    ///
    /// This is used during caps negotiation to find a layout that
    /// satisfies both upstream and downstream requirements.
    #[inline]
    pub const fn merge(&self, other: &Self) -> Self {
        Self {
            alignment: if self.alignment > other.alignment {
                self.alignment
            } else {
                other.alignment
            },
            stride_alignment: if self.stride_alignment > other.stride_alignment {
                self.stride_alignment
            } else {
                other.stride_alignment
            },
            plane_padding: if self.plane_padding > other.plane_padding {
                self.plane_padding
            } else {
                other.plane_padding
            },
        }
    }

    /// Check if a pointer is properly aligned for this layout.
    #[inline]
    pub fn is_aligned(&self, ptr: *const u8) -> bool {
        if self.alignment <= 1 {
            true
        } else {
            (ptr as usize).is_multiple_of(self.alignment as usize)
        }
    }

    /// Check if a stride satisfies the alignment requirement.
    #[inline]
    pub const fn is_stride_aligned(&self, stride: u32) -> bool {
        if self.stride_alignment <= 1 {
            true
        } else {
            stride.is_multiple_of(self.stride_alignment)
        }
    }
}

impl Default for MemoryLayout {
    fn default() -> Self {
        Self::NONE
    }
}

// ============================================================================
// Format Caps - constraint-based format negotiation
// ============================================================================

/// Video format with constraints for negotiation.
///
/// Each field can be fixed, a range, a list of options, or any value.
/// Used during caps negotiation to find compatible formats.
///
/// # Memory Layout
///
/// The `layout` field specifies memory alignment requirements for SIMD
/// optimization. During negotiation, layouts are merged by taking the
/// stricter requirements from both sides.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoFormatCaps {
    /// Width constraint.
    pub width: CapsValue<u32>,
    /// Height constraint.
    pub height: CapsValue<u32>,
    /// Pixel format constraint.
    pub pixel_format: CapsValue<PixelFormat>,
    /// Framerate constraint.
    pub framerate: CapsValue<Framerate>,
    /// Memory layout requirements for SIMD optimization.
    pub layout: MemoryLayout,
}

impl VideoFormatCaps {
    /// Create caps that accept any video format.
    pub fn any() -> Self {
        Self {
            width: CapsValue::Any,
            height: CapsValue::Any,
            pixel_format: CapsValue::Any,
            framerate: CapsValue::Any,
            layout: MemoryLayout::NONE,
        }
    }

    /// Create caps for a fixed video format.
    pub fn fixed(format: VideoFormat) -> Self {
        Self {
            width: CapsValue::Fixed(format.width),
            height: CapsValue::Fixed(format.height),
            pixel_format: CapsValue::Fixed(format.pixel_format),
            framerate: CapsValue::Fixed(format.framerate),
            layout: MemoryLayout::NONE,
        }
    }

    // ========================================================================
    // Convenience constructors for common formats
    // ========================================================================

    /// Create caps for YUV 4:2:0 video (I420) of any size.
    ///
    /// This is the most common format for video codecs.
    pub fn yuv420() -> Self {
        Self {
            pixel_format: CapsValue::Fixed(PixelFormat::I420),
            ..Self::any()
        }
    }

    /// Create caps for YUV 4:2:0 video with specific dimensions.
    pub fn yuv420_size(width: u32, height: u32) -> Self {
        Self {
            width: CapsValue::Fixed(width),
            height: CapsValue::Fixed(height),
            pixel_format: CapsValue::Fixed(PixelFormat::I420),
            framerate: CapsValue::Any,
            layout: MemoryLayout::NONE,
        }
    }

    /// Create caps accepting multiple YUV formats.
    pub fn yuv() -> Self {
        Self {
            pixel_format: CapsValue::List(vec![
                PixelFormat::I420,
                PixelFormat::Nv12,
                PixelFormat::I422,
                PixelFormat::I444,
            ]),
            ..Self::any()
        }
    }

    /// Create caps for RGB formats.
    pub fn rgb() -> Self {
        Self {
            pixel_format: CapsValue::List(vec![PixelFormat::Rgb24, PixelFormat::Rgba]),
            ..Self::any()
        }
    }

    /// Create caps for RGBA video.
    pub fn rgba() -> Self {
        Self {
            pixel_format: CapsValue::Fixed(PixelFormat::Rgba),
            ..Self::any()
        }
    }

    /// Create caps with a specific size constraint.
    pub fn with_size(mut self, width: u32, height: u32) -> Self {
        self.width = CapsValue::Fixed(width);
        self.height = CapsValue::Fixed(height);
        self
    }

    /// Create caps with a size range.
    pub fn with_size_range(mut self, min_w: u32, max_w: u32, min_h: u32, max_h: u32) -> Self {
        self.width = CapsValue::Range {
            min: min_w,
            max: max_w,
        };
        self.height = CapsValue::Range {
            min: min_h,
            max: max_h,
        };
        self
    }

    /// Create caps with a specific framerate.
    pub fn with_framerate(mut self, framerate: Framerate) -> Self {
        self.framerate = CapsValue::Fixed(framerate);
        self
    }

    /// Create caps with specific memory layout requirements.
    ///
    /// Use this to request aligned memory for SIMD optimization.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use parallax_core::format::{VideoFormatCaps, MemoryLayout};
    ///
    /// // Request AVX-aligned buffers for SIMD conversion
    /// let caps = VideoFormatCaps::any().with_layout(MemoryLayout::AVX);
    /// ```
    pub fn with_layout(mut self, layout: MemoryLayout) -> Self {
        self.layout = layout;
        self
    }

    /// Intersect with another video caps.
    ///
    /// Memory layouts are merged by taking the stricter requirements.
    pub fn intersect(&self, other: &Self) -> Option<Self> {
        Some(Self {
            width: self.width.intersect(&other.width)?,
            height: self.height.intersect(&other.height)?,
            pixel_format: self.pixel_format.intersect(&other.pixel_format)?,
            framerate: self.framerate.intersect(&other.framerate)?,
            layout: self.layout.merge(&other.layout),
        })
    }

    /// Fixate to a concrete video format.
    pub fn fixate(&self) -> Option<VideoFormat> {
        Some(VideoFormat {
            width: self.width.fixate()?,
            height: self.height.fixate()?,
            pixel_format: self.pixel_format.fixate()?,
            framerate: self.framerate.fixate()?,
        })
    }

    /// Fixate with defaults for unconstrained values.
    ///
    /// Unlike `fixate()`, this always returns a value by using sensible defaults
    /// for Any constraints: 1920x1080, I420, 30fps.
    pub fn fixate_with_defaults(&self) -> VideoFormat {
        VideoFormat {
            width: self.width.fixate_with_default(1920),
            height: self.height.fixate_with_default(1080),
            pixel_format: self.pixel_format.fixate_with_default(PixelFormat::I420),
            framerate: self.framerate.fixate_with_default(Framerate::FPS_30),
        }
    }

    /// Check if fully fixed.
    pub fn is_fixed(&self) -> bool {
        self.width.is_fixed()
            && self.height.is_fixed()
            && self.pixel_format.is_fixed()
            && self.framerate.is_fixed()
    }
}

impl Default for VideoFormatCaps {
    fn default() -> Self {
        Self::any()
    }
}

impl From<VideoFormat> for VideoFormatCaps {
    fn from(format: VideoFormat) -> Self {
        Self::fixed(format)
    }
}

/// Audio format with constraints for negotiation.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioFormatCaps {
    /// Sample rate constraint.
    pub sample_rate: CapsValue<u32>,
    /// Number of channels constraint.
    pub channels: CapsValue<u16>,
    /// Sample format constraint.
    pub sample_format: CapsValue<SampleFormat>,
}

impl AudioFormatCaps {
    /// Create caps that accept any audio format.
    pub fn any() -> Self {
        Self {
            sample_rate: CapsValue::Any,
            channels: CapsValue::Any,
            sample_format: CapsValue::Any,
        }
    }

    /// Create caps for a fixed audio format.
    pub fn fixed(format: AudioFormat) -> Self {
        Self {
            sample_rate: CapsValue::Fixed(format.sample_rate),
            channels: CapsValue::Fixed(format.channels),
            sample_format: CapsValue::Fixed(format.sample_format),
        }
    }

    // ========================================================================
    // Convenience constructors for common formats
    // ========================================================================

    /// Create caps for S16 audio (most common format).
    pub fn s16() -> Self {
        Self {
            sample_format: CapsValue::Fixed(SampleFormat::S16Le),
            ..Self::any()
        }
    }

    /// Create caps for F32 audio (common for processing).
    pub fn f32() -> Self {
        Self {
            sample_format: CapsValue::Fixed(SampleFormat::F32Le),
            ..Self::any()
        }
    }

    /// Create caps for stereo audio.
    pub fn stereo() -> Self {
        Self {
            channels: CapsValue::Fixed(2),
            ..Self::any()
        }
    }

    /// Create caps for mono audio.
    pub fn mono() -> Self {
        Self {
            channels: CapsValue::Fixed(1),
            ..Self::any()
        }
    }

    /// Create caps for standard rates (44100, 48000).
    pub fn standard_rates() -> Self {
        Self {
            sample_rate: CapsValue::List(vec![48000, 44100]),
            ..Self::any()
        }
    }

    /// Create caps with a specific sample rate.
    pub fn with_rate(mut self, rate: u32) -> Self {
        self.sample_rate = CapsValue::Fixed(rate);
        self
    }

    /// Create caps with a specific channel count.
    pub fn with_channels(mut self, channels: u16) -> Self {
        self.channels = CapsValue::Fixed(channels);
        self
    }

    /// Create caps with a specific sample format.
    pub fn with_format(mut self, format: SampleFormat) -> Self {
        self.sample_format = CapsValue::Fixed(format);
        self
    }

    /// Intersect with another audio caps.
    pub fn intersect(&self, other: &Self) -> Option<Self> {
        Some(Self {
            sample_rate: self.sample_rate.intersect(&other.sample_rate)?,
            channels: self.channels.intersect(&other.channels)?,
            sample_format: self.sample_format.intersect(&other.sample_format)?,
        })
    }

    /// Fixate to a concrete audio format.
    pub fn fixate(&self) -> Option<AudioFormat> {
        Some(AudioFormat {
            sample_rate: self.sample_rate.fixate()?,
            channels: self.channels.fixate()?,
            sample_format: self.sample_format.fixate()?,
        })
    }

    /// Fixate with defaults for unconstrained values.
    ///
    /// Unlike `fixate()`, this always returns a value by using sensible defaults
    /// for Any constraints: 48000 Hz, stereo, S16.
    pub fn fixate_with_defaults(&self) -> AudioFormat {
        AudioFormat {
            sample_rate: self.sample_rate.fixate_with_default(48000),
            channels: self.channels.fixate_with_default(2),
            sample_format: self.sample_format.fixate_with_default(SampleFormat::S16Le),
        }
    }

    /// Check if fully fixed.
    pub fn is_fixed(&self) -> bool {
        self.sample_rate.is_fixed() && self.channels.is_fixed() && self.sample_format.is_fixed()
    }
}

impl Default for AudioFormatCaps {
    fn default() -> Self {
        Self::any()
    }
}

impl From<AudioFormat> for AudioFormatCaps {
    fn from(format: AudioFormat) -> Self {
        Self::fixed(format)
    }
}

/// Format caps - constraints for any format type.
#[derive(Clone, Debug, PartialEq, Default)]
pub enum FormatCaps {
    /// Raw video with constraints.
    VideoRaw(VideoFormatCaps),
    /// Encoded video (codec is fixed, but format params may vary).
    Video(VideoCodec),
    /// Raw audio with constraints.
    AudioRaw(AudioFormatCaps),
    /// Encoded audio.
    Audio(AudioCodec),
    /// RTP stream.
    Rtp(RtpFormat),
    /// MPEG-TS.
    MpegTs,
    /// Timed text (#279).
    Text(TextCodec),
    /// Raw bytes.
    Bytes,
    /// Any format.
    #[default]
    Any,
}

impl FormatCaps {
    /// Intersect with another format caps.
    pub fn intersect(&self, other: &Self) -> Option<Self> {
        match (self, other) {
            (Self::Any, other) => Some(other.clone()),
            (self_, Self::Any) => Some(self_.clone()),

            (Self::VideoRaw(a), Self::VideoRaw(b)) => Some(Self::VideoRaw(a.intersect(b)?)),
            (Self::Video(a), Self::Video(b)) if a == b => Some(Self::Video(*a)),
            (Self::AudioRaw(a), Self::AudioRaw(b)) => Some(Self::AudioRaw(a.intersect(b)?)),
            (Self::Audio(a), Self::Audio(b)) if a == b => Some(Self::Audio(*a)),
            (Self::Rtp(a), Self::Rtp(b)) if a == b => Some(Self::Rtp(*a)),
            // #583: there was no arm, so two `Text` caps never met.
            (Self::Text(a), Self::Text(b)) if a == b => Some(Self::Text(*a)),
            (Self::MpegTs, Self::MpegTs) => Some(Self::MpegTs),
            (Self::Bytes, Self::Bytes) => Some(Self::Bytes),
            (Self::Bytes, other) | (other, Self::Bytes) => Some(other.clone()),

            _ => None,
        }
    }

    /// Fixate to a concrete media format.
    pub fn fixate(&self) -> Option<MediaFormat> {
        match self {
            Self::VideoRaw(caps) => Some(MediaFormat::VideoRaw(caps.fixate()?)),
            Self::Video(codec) => Some(MediaFormat::Video(*codec)),
            Self::AudioRaw(caps) => Some(MediaFormat::AudioRaw(caps.fixate()?)),
            Self::Audio(codec) => Some(MediaFormat::Audio(*codec)),
            Self::Rtp(rtp) => Some(MediaFormat::Rtp(*rtp)),
            Self::MpegTs => Some(MediaFormat::MpegTs),
            Self::Text(codec) => Some(MediaFormat::Text(*codec)),
            Self::Bytes => Some(MediaFormat::Bytes),
            Self::Any => None,
        }
    }

    /// Fixate with defaults for unconstrained values.
    ///
    /// Unlike `fixate()`, this always returns a value by using sensible defaults.
    /// For `Any`, defaults to raw bytes.
    pub fn fixate_with_defaults(&self) -> MediaFormat {
        match self {
            Self::VideoRaw(caps) => MediaFormat::VideoRaw(caps.fixate_with_defaults()),
            Self::Video(codec) => MediaFormat::Video(*codec),
            Self::AudioRaw(caps) => MediaFormat::AudioRaw(caps.fixate_with_defaults()),
            Self::Audio(codec) => MediaFormat::Audio(*codec),
            Self::Rtp(rtp) => MediaFormat::Rtp(*rtp),
            Self::MpegTs => MediaFormat::MpegTs,
            Self::Text(codec) => MediaFormat::Text(*codec),
            Self::Bytes => MediaFormat::Bytes,
            Self::Any => MediaFormat::Bytes,
        }
    }

    /// Check if this is a video format (raw or encoded).
    pub fn is_video(&self) -> bool {
        matches!(self, Self::VideoRaw(_) | Self::Video(_))
    }

    /// Check if this is an audio format (raw or encoded).
    pub fn is_audio(&self) -> bool {
        matches!(self, Self::AudioRaw(_) | Self::Audio(_))
    }
}

impl From<MediaFormat> for FormatCaps {
    fn from(format: MediaFormat) -> Self {
        match format {
            MediaFormat::VideoRaw(v) => Self::VideoRaw(v.into()),
            MediaFormat::Video(c) => Self::Video(c),
            MediaFormat::AudioRaw(a) => Self::AudioRaw(a.into()),
            MediaFormat::Audio(c) => Self::Audio(c),
            MediaFormat::Rtp(r) => Self::Rtp(r),
            MediaFormat::MpegTs => Self::MpegTs,
            MediaFormat::Text(c) => Self::Text(c),
            MediaFormat::Bytes => Self::Bytes,
        }
    }
}

impl From<VideoFormatCaps> for FormatCaps {
    fn from(caps: VideoFormatCaps) -> Self {
        Self::VideoRaw(caps)
    }
}

impl From<AudioFormatCaps> for FormatCaps {
    fn from(caps: AudioFormatCaps) -> Self {
        Self::AudioRaw(caps)
    }
}

// ============================================================================
// Memory Caps - memory type constraints
// ============================================================================

/// Memory capabilities for negotiation.
///
/// Describes what memory types an element can work with.
#[derive(Clone, Debug, PartialEq)]
pub struct MemoryCaps {
    /// Supported memory types (ordered by preference).
    pub types: CapsValue<MemoryType>,
    /// Can import (receive) from these types via conversion.
    pub can_import: Vec<MemoryType>,
    /// Can export (send) to these types via conversion.
    pub can_export: Vec<MemoryType>,
}

impl MemoryCaps {
    /// Accept only CPU memory.
    pub fn cpu_only() -> Self {
        Self {
            types: CapsValue::Fixed(MemoryType::Cpu),
            can_import: vec![MemoryType::Cpu],
            can_export: vec![MemoryType::Cpu],
        }
    }

    /// Accept any memory type.
    pub fn any() -> Self {
        Self {
            types: CapsValue::Any,
            can_import: vec![],
            can_export: vec![],
        }
    }

    /// Prefer GPU memory but can work with CPU.
    pub fn gpu_preferred() -> Self {
        Self {
            types: CapsValue::List(vec![MemoryType::GpuDevice, MemoryType::Cpu]),
            can_import: vec![MemoryType::Cpu, MemoryType::DmaBuf],
            can_export: vec![MemoryType::Cpu, MemoryType::DmaBuf],
        }
    }

    /// Accept only DMA-BUF memory.
    ///
    /// DMA-BUF is the Linux kernel's buffer sharing mechanism, enabling:
    /// - Zero-copy sharing between processes (via SCM_RIGHTS fd passing)
    /// - Direct GPU import (Vulkan, VA-API, etc.)
    /// - Efficient camera/video capture pipelines
    ///
    /// Use this when the element requires DMA-BUF buffers (e.g., GPU encoder).
    pub fn dmabuf_only() -> Self {
        Self {
            types: CapsValue::Fixed(MemoryType::DmaBuf),
            can_import: vec![MemoryType::DmaBuf],
            can_export: vec![MemoryType::DmaBuf],
        }
    }

    /// Prefer DMA-BUF but fall back to CPU.
    ///
    /// Use this for elements that work best with DMA-BUF (for GPU integration
    /// or zero-copy device capture) but can also handle CPU memory.
    ///
    /// The preference order is: DMA-BUF first, CPU second.
    pub fn dmabuf_preferred() -> Self {
        Self {
            types: CapsValue::List(vec![MemoryType::DmaBuf, MemoryType::Cpu]),
            can_import: vec![MemoryType::DmaBuf, MemoryType::Cpu],
            can_export: vec![MemoryType::DmaBuf, MemoryType::Cpu],
        }
    }

    /// Prefer External (producer-owned, strided) but fall back to CPU.
    ///
    /// The producer side of #194: a decoder that can emit its codec's own
    /// refcounted pictures declares this, and packs into its arena when
    /// the link fixates `Cpu` instead.
    pub fn external_preferred() -> Self {
        Self {
            types: CapsValue::List(vec![MemoryType::External, MemoryType::Cpu]),
            can_import: vec![MemoryType::Cpu],
            can_export: vec![MemoryType::External, MemoryType::Cpu],
        }
    }

    /// Accept External or CPU memory — the consumer opt-in of #194.
    ///
    /// Listing `External` here is what lets the solver fixate it (see
    /// [`MemoryType::requires_explicit_optin`]); a consumer that declares
    /// this MUST read plane geometry via `Metadata::plane_layout` instead
    /// of assuming packed bytes.
    pub fn external_or_cpu() -> Self {
        Self {
            types: CapsValue::List(vec![MemoryType::External, MemoryType::Cpu]),
            can_import: vec![MemoryType::External, MemoryType::Cpu],
            can_export: vec![MemoryType::Cpu],
        }
    }

    /// A consumer that can import a dma-buf on the GPU, or read CPU memory.
    ///
    /// The order is the point: `DmaBuf` first means a producer that owns
    /// GPU memory hands it over untouched, and only a consumer that really
    /// can import it advertises this. `External` sits between them because
    /// a producer-owned CPU pointer still beats a copy.
    pub fn gpu_import_or_cpu() -> Self {
        Self {
            types: CapsValue::List(vec![
                MemoryType::DmaBuf,
                MemoryType::External,
                MemoryType::Cpu,
            ]),
            can_import: vec![MemoryType::DmaBuf, MemoryType::External, MemoryType::Cpu],
            can_export: vec![MemoryType::Cpu],
        }
    }

    /// Whether this caps object explicitly names `memory` as a supported
    /// type. `Any` does NOT count — that is the whole point for opt-in
    /// types like [`MemoryType::External`], which a byte-reading `Any`
    /// element would silently misinterpret.
    pub fn lists_memory(&self, memory: MemoryType) -> bool {
        match &self.types {
            CapsValue::Fixed(t) => *t == memory,
            CapsValue::List(ts) => ts.contains(&memory),
            CapsValue::Any => false,
            CapsValue::Range { .. } => false,
        }
    }

    /// Intersect with another memory caps.
    pub fn intersect(&self, other: &Self) -> Option<Self> {
        Some(Self {
            types: self.types.intersect(&other.types)?,
            // For imports/exports, take union (more capable)
            can_import: self
                .can_import
                .iter()
                .chain(other.can_import.iter())
                .cloned()
                .collect::<std::collections::HashSet<_>>()
                .into_iter()
                .collect(),
            can_export: self
                .can_export
                .iter()
                .chain(other.can_export.iter())
                .cloned()
                .collect::<std::collections::HashSet<_>>()
                .into_iter()
                .collect(),
        })
    }

    /// Fixate to a concrete memory type.
    pub fn fixate(&self) -> Option<MemoryType> {
        self.types.fixate()
    }
}

impl Default for MemoryCaps {
    fn default() -> Self {
        Self::any()
    }
}

// ============================================================================
// ElementMediaCaps - format + memory combinations
// ============================================================================

/// A single format+memory capability.
///
/// This couples a format constraint with its supported memory types.
/// This is the key insight from GStreamer's GstCapsFeatures: memory type
/// is part of the format constraint, not separate.
///
/// # Example
///
/// ```rust
/// use parallax_core::format::{FormatMemoryCap, VideoFormatCaps, MemoryCaps, PixelFormat, CapsValue};
/// use parallax_core::memory::MemoryType;
///
/// // RGB format supported on GPU only
/// let gpu_rgb = FormatMemoryCap {
///     format: VideoFormatCaps {
///         pixel_format: CapsValue::Fixed(PixelFormat::Rgba),
///         ..VideoFormatCaps::any()
///     }.into(),
///     memory: MemoryCaps {
///         types: CapsValue::Fixed(MemoryType::GpuDevice),
///         ..MemoryCaps::any()
///     },
/// };
///
/// // YUV formats supported on CPU
/// let cpu_yuv = FormatMemoryCap {
///     format: VideoFormatCaps {
///         pixel_format: CapsValue::List(vec![PixelFormat::I420, PixelFormat::Nv12]),
///         ..VideoFormatCaps::any()
///     }.into(),
///     memory: MemoryCaps::cpu_only(),
/// };
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct FormatMemoryCap {
    /// Format constraints.
    pub format: FormatCaps,
    /// Memory type constraints.
    pub memory: MemoryCaps,
}

impl FormatMemoryCap {
    /// A format constraint with any memory.
    pub fn from_format(format: FormatCaps) -> Self {
        Self {
            format,
            memory: MemoryCaps::any(),
        }
    }

    /// The format this fixates to, if it is fully specified.
    pub fn fixate_format(&self) -> Option<MediaFormat> {
        self.format.fixate()
    }

    /// The format this fixates to, with defaults for what is unconstrained.
    pub fn fixate_format_with_defaults(&self) -> MediaFormat {
        self.format.fixate_with_defaults()
    }

    /// The memory type this fixates to.
    pub fn fixate_memory(&self) -> Option<MemoryType> {
        self.memory.fixate()
    }

    /// Create a new format+memory capability.
    pub fn new(format: FormatCaps, memory: MemoryCaps) -> Self {
        Self { format, memory }
    }

    /// Create a capability for any format with CPU memory.
    pub fn any_cpu() -> Self {
        Self {
            format: FormatCaps::Any,
            memory: MemoryCaps::cpu_only(),
        }
    }

    /// Create a capability for any format and memory.
    pub fn any() -> Self {
        Self {
            format: FormatCaps::Any,
            memory: MemoryCaps::any(),
        }
    }

    /// Try to intersect this capability with another.
    ///
    /// Returns `Some(intersected)` if there's a common format+memory,
    /// or `None` if they're incompatible.
    pub fn intersect(&self, other: &Self) -> Option<Self> {
        Some(Self {
            format: self.format.intersect(&other.format)?,
            memory: self.memory.intersect(&other.memory)?,
        })
    }
}

impl From<MediaFormat> for FormatMemoryCap {
    fn from(format: MediaFormat) -> Self {
        Self::from_format(format.into())
    }
}

/// Element capabilities: multiple format+memory combinations.
///
/// This allows elements to express complex constraints like:
/// - "I support RGB on GPU, but only YUV on CPU"
/// - "I accept YUYV, MJPEG, or NV12"
///
/// Each capability in the list represents an independent option.
/// The list is ordered by preference (first is best).
///
/// # Design Rationale
///
/// This is similar to GStreamer's GstCaps which can contain multiple
/// GstStructure entries, each with its own GstCapsFeatures for memory type.
/// Unlike GStreamer, we couple format and memory tightly in each entry.
///
/// # Examples
///
/// ```rust
/// use parallax_core::format::{ElementMediaCaps, FormatMemoryCap, VideoFormatCaps, MemoryCaps, PixelFormat, CapsValue};
/// use parallax_core::memory::MemoryType;
///
/// // Camera that supports multiple formats
/// let camera_caps = ElementMediaCaps::new(vec![
///     // YUYV at high resolution
///     FormatMemoryCap::new(
///         VideoFormatCaps {
///             width: CapsValue::Fixed(1920),
///             height: CapsValue::Fixed(1080),
///             pixel_format: CapsValue::Fixed(PixelFormat::Yuyv),
///             ..VideoFormatCaps::any()
///         }.into(),
///         MemoryCaps::cpu_only(),
///     ),
///     // NV12 at any resolution (from hardware encoder path)
///     FormatMemoryCap::new(
///         VideoFormatCaps {
///             pixel_format: CapsValue::Fixed(PixelFormat::Nv12),
///             ..VideoFormatCaps::any()
///         }.into(),
///         MemoryCaps::cpu_only(),
///     ),
/// ]);
///
/// // GPU filter that only supports RGB on GPU
/// let gpu_filter_caps = ElementMediaCaps::new(vec![
///     FormatMemoryCap::new(
///         VideoFormatCaps::rgba().into(),
///         MemoryCaps {
///             types: CapsValue::Fixed(MemoryType::GpuDevice),
///             ..MemoryCaps::any()
///         },
///     ),
/// ]);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct ElementMediaCaps {
    /// List of supported format+memory combinations, ordered by preference.
    caps: SmallVec<[FormatMemoryCap; 2]>,
}

impl ElementMediaCaps {
    /// Create new element caps with the given capabilities.
    pub fn new(caps: impl IntoIterator<Item = FormatMemoryCap>) -> Self {
        Self {
            caps: caps.into_iter().collect(),
        }
    }

    /// Create caps that accept any format and memory.
    pub fn any() -> Self {
        Self {
            caps: smallvec::smallvec![FormatMemoryCap::any()],
        }
    }

    /// Create caps that accept any format but only CPU memory.
    pub fn any_cpu() -> Self {
        Self {
            caps: smallvec::smallvec![FormatMemoryCap::any_cpu()],
        }
    }

    /// Whether any of this element's caps explicitly names `memory` as a
    /// supported type (`Any` does not count) — the consumer opt-in check
    /// for [`MemoryType::requires_explicit_optin`] types (#194).
    pub fn lists_memory(&self, memory: MemoryType) -> bool {
        self.caps.iter().any(|c| c.memory.lists_memory(memory))
    }

    /// Create caps for a single format+memory combination.
    pub fn single(cap: FormatMemoryCap) -> Self {
        Self {
            caps: smallvec::smallvec![cap],
        }
    }

    /// Check if this accepts any format (no constraints).
    pub fn is_any(&self) -> bool {
        self.caps.len() == 1
            && matches!(self.caps[0].format, FormatCaps::Any)
            && self.caps[0].memory.types.is_any()
    }

    /// Check if this has exactly one fixed capability.
    pub fn is_fixed(&self) -> bool {
        self.caps.len() == 1
    }

    /// Get the capabilities list.
    pub fn capabilities(&self) -> &[FormatMemoryCap] {
        &self.caps
    }

    /// Iterate over all capabilities.
    pub fn iter(&self) -> impl Iterator<Item = &FormatMemoryCap> {
        self.caps.iter()
    }

    /// Get the number of capabilities.
    pub fn len(&self) -> usize {
        self.caps.len()
    }

    /// Check if empty (no capabilities).
    pub fn is_empty(&self) -> bool {
        self.caps.is_empty()
    }

    /// Get the preferred (first) capability.
    pub fn preferred(&self) -> Option<&FormatMemoryCap> {
        self.caps.first()
    }

    /// Add a capability.
    pub fn add(&mut self, cap: FormatMemoryCap) {
        self.caps.push(cap);
    }

    /// Find the first compatible capability between two caps.
    ///
    /// Returns the intersected capability if one exists, preferring
    /// earlier entries in both lists.
    pub fn intersect(&self, other: &Self) -> Option<FormatMemoryCap> {
        // Try each of our caps against each of theirs
        for our_cap in &self.caps {
            for their_cap in &other.caps {
                if let Some(intersected) = our_cap.intersect(their_cap) {
                    return Some(intersected);
                }
            }
        }
        None
    }

    /// Check if there's any compatible format+memory between two caps.
    pub fn intersects(&self, other: &Self) -> bool {
        self.intersect(other).is_some()
    }

    /// Find all compatible capabilities (not just the first).
    pub fn intersect_all(&self, other: &Self) -> Vec<FormatMemoryCap> {
        let mut result = Vec::new();
        for our_cap in &self.caps {
            for their_cap in &other.caps {
                if let Some(intersected) = our_cap.intersect(their_cap) {
                    result.push(intersected);
                }
            }
        }
        result
    }

    /// Convert from simple Caps (format list without memory).
    ///
    /// Each format in the Caps becomes a separate capability with CPU memory.
    pub fn from_caps(caps: &Caps) -> Self {
        if caps.is_any() {
            // The element declared nothing: any format, any memory (#145).
            // Every `MemoryHandle::DmaBuf` keeps a live CPU mapping, so a
            // byte-reading element genuinely handles dmabuf input, and the
            // solver's fixate-to-Cpu default keeps plain pipelines on CPU
            // memory. Elements that structurally need an arena slot pin
            // cpu_only() explicitly (IpcSink); explicit per-format
            // declarations below stay CPU-pinned.
            return Self::any();
        }

        let caps_vec: SmallVec<[FormatMemoryCap; 2]> = caps
            .formats()
            .iter()
            .map(|f| FormatMemoryCap::new(f.clone().into(), MemoryCaps::cpu_only()))
            .collect();

        if caps_vec.is_empty() {
            Self::any_cpu()
        } else {
            Self { caps: caps_vec }
        }
    }
}

impl Default for ElementMediaCaps {
    fn default() -> Self {
        Self::any()
    }
}

impl From<Caps> for ElementMediaCaps {
    fn from(caps: Caps) -> Self {
        Self::from_caps(&caps)
    }
}

impl From<FormatMemoryCap> for ElementMediaCaps {
    fn from(cap: FormatMemoryCap) -> Self {
        Self::single(cap)
    }
}

// ============================================================================
// Caps: the formats of a stream that was found
// ============================================================================

/// A list of concrete formats: what a stream that was *found* carries.
///
/// This is not how an element declares a pad — that is
/// [`ElementMediaCaps`], through `input_media_caps`/`output_media_caps`,
/// the one declaration negotiation reads (#474). `Caps` is what a demuxer
/// says of each pad it discovered, what a muxer says of each input it was
/// given, what a pad-added callback is handed and what an IPC descriptor
/// carries. It converts into an [`ElementMediaCaps`] with `.into()`: `any`
/// stays any, a list becomes CPU-pinned entries in the same order.
///
/// What a demuxer or a muxer says of a pad this way is what that pad
/// negotiates with (#481); `any` leaves the pad to the element's own caps.
///
/// # Examples
///
/// ```rust
/// use parallax_core::format::{Caps, MediaFormat, VideoCodec};
///
/// // Element that accepts any format
/// let any_caps = Caps::any();
///
/// // Element that only produces H.264
/// let h264_caps = Caps::new(MediaFormat::Video(VideoCodec::H264));
///
/// // Element that accepts multiple formats
/// let multi_caps = Caps::many([
///     MediaFormat::Video(VideoCodec::H264),
///     MediaFormat::Video(VideoCodec::H265),
/// ]);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Caps(SmallVec<[MediaFormat; 2]>);

impl Caps {
    /// Create caps that accept any format.
    ///
    /// This is the default for elements that don't care about format.
    pub fn any() -> Self {
        Self(SmallVec::new())
    }

    /// Create caps with a single format.
    pub fn new(format: MediaFormat) -> Self {
        let mut v = SmallVec::new();
        v.push(format);
        Self(v)
    }

    /// Create caps with multiple acceptable formats.
    ///
    /// The first format is the preferred one.
    pub fn many(formats: impl IntoIterator<Item = MediaFormat>) -> Self {
        Self(formats.into_iter().collect())
    }

    /// Is this "any format"?
    #[inline]
    pub fn is_any(&self) -> bool {
        self.0.is_empty()
    }

    /// Is this a single fixed format?
    #[inline]
    pub fn is_fixed(&self) -> bool {
        self.0.len() == 1
    }

    /// Get the formats.
    #[inline]
    pub fn formats(&self) -> &[MediaFormat] {
        &self.0
    }

    /// Get the preferred format (first one).
    #[inline]
    pub fn preferred(&self) -> Option<&MediaFormat> {
        self.0.first()
    }

    /// Check if compatible with another caps.
    ///
    /// Two caps are compatible if there exists at least one format
    /// that both can handle.
    pub fn intersects(&self, other: &Caps) -> bool {
        if self.is_any() || other.is_any() {
            return true;
        }
        self.0
            .iter()
            .any(|a| other.0.iter().any(|b| a.compatible(b)))
    }

    /// Find the first compatible format between two caps.
    ///
    /// Returns the format from `self` that is compatible with `other`.
    /// If either is "any", returns the other's preferred format.
    pub fn negotiate(&self, other: &Caps) -> Option<MediaFormat> {
        if self.is_any() {
            return other.preferred().cloned();
        }
        if other.is_any() {
            return self.preferred().cloned();
        }
        self.0
            .iter()
            .find(|a| other.0.iter().any(|b| a.compatible(b)))
            .cloned()
    }

    // ========================================================================
    // Convenience constructors for video formats
    // ========================================================================

    /// Create caps for raw video with specific dimensions, pixel format and
    /// framerate.
    ///
    /// Caps list concrete formats, so the framerate binds like the rest: caps
    /// at 30 fps do not meet a 25 fps stream.
    ///
    /// # Example
    ///
    /// ```rust
    /// use parallax_core::format::{Caps, Framerate, PixelFormat};
    ///
    /// let caps = Caps::video_raw(1920, 1080, PixelFormat::Rgba, Framerate::FPS_30);
    /// assert!(!caps.is_any());
    /// ```
    pub fn video_raw(width: u32, height: u32, format: PixelFormat, framerate: Framerate) -> Self {
        Self::new(MediaFormat::VideoRaw(VideoFormat::new(
            width, height, format, framerate,
        )))
    }

    // ========================================================================
    // Convenience constructors for audio formats
    // ========================================================================

    /// Create caps for raw audio with specific parameters.
    ///
    /// # Example
    ///
    /// ```rust
    /// use parallax_core::format::{Caps, SampleFormat};
    ///
    /// let caps = Caps::audio_raw(48000, 2, SampleFormat::F32Le);
    /// assert!(!caps.is_any());
    /// ```
    pub fn audio_raw(sample_rate: u32, channels: u16, format: SampleFormat) -> Self {
        Self::new(MediaFormat::AudioRaw(AudioFormat {
            sample_rate,
            channels,
            sample_format: format,
        }))
    }

    // ========================================================================
    // Inspection methods
    // ========================================================================

    /// Check if this caps represents raw video.
    pub fn is_video_raw(&self) -> bool {
        self.0.iter().any(|f| matches!(f, MediaFormat::VideoRaw(_)))
    }

    /// Check if this caps represents raw audio.
    pub fn is_audio_raw(&self) -> bool {
        self.0.iter().any(|f| matches!(f, MediaFormat::AudioRaw(_)))
    }

    /// Get the pixel format if this is a single video format.
    pub fn video_pixel_format(&self) -> Option<PixelFormat> {
        match self.preferred()? {
            MediaFormat::VideoRaw(v) => Some(v.pixel_format),
            _ => None,
        }
    }

    /// Get the video dimensions if this is a single video format.
    pub fn video_dimensions(&self) -> Option<(u32, u32)> {
        match self.preferred()? {
            MediaFormat::VideoRaw(v) => Some((v.width, v.height)),
            _ => None,
        }
    }
}

impl Default for Caps {
    fn default() -> Self {
        Self::any()
    }
}

// Convenient conversions
impl From<VideoFormat> for MediaFormat {
    fn from(v: VideoFormat) -> Self {
        Self::VideoRaw(v)
    }
}

impl From<AudioFormat> for MediaFormat {
    fn from(v: AudioFormat) -> Self {
        Self::AudioRaw(v)
    }
}

impl From<VideoCodec> for MediaFormat {
    fn from(v: VideoCodec) -> Self {
        Self::Video(v)
    }
}

impl From<AudioCodec> for MediaFormat {
    fn from(v: AudioCodec) -> Self {
        Self::Audio(v)
    }
}

impl From<RtpFormat> for MediaFormat {
    fn from(v: RtpFormat) -> Self {
        Self::Rtp(v)
    }
}

impl From<MediaFormat> for Caps {
    fn from(f: MediaFormat) -> Self {
        Self::new(f)
    }
}

#[cfg(test)]
mod value_tests {
    use super::*;
    use std::collections::HashSet;

    /// One rate stated two ways is one rate (#585). `Ord` already said so
    /// and `==` did not, so two sources stating 30 fps as `30/1` and `60/2`
    /// failed to negotiate.
    #[test]
    fn one_rate_stated_two_ways_is_one_rate() {
        let (a, b) = (Framerate::new(30, 1), Framerate::new(60, 2));
        assert_eq!(a, b);
        assert_eq!(a.cmp(&b), std::cmp::Ordering::Equal);
        assert_eq!(HashSet::from([a, b]).len(), 1);
        assert!(
            CapsValue::Fixed(a)
                .intersect(&CapsValue::Fixed(b))
                .is_some()
        );
        assert_ne!(a, Framerate::new(30_000, 1_001));
        assert!(Framerate::new(30_000, 1_001) < a);

        // No rate after every rate; `0/0` after `x/0`; transitive.
        let (inf, nan, zero) = (
            Framerate::new(5, 0),
            Framerate::new(0, 0),
            Framerate::new(0, 7),
        );
        assert!(a < inf && inf < nan && zero < a);
        assert_eq!(inf, Framerate::new(9, 0));
        assert_ne!(nan, zero);
        assert_ne!(nan, a);
    }

    /// Two `Text` caps of one codec meet (#583); there was no arm for them.
    #[test]
    fn text_caps_of_one_codec_intersect() {
        let utf8 = FormatCaps::Text(TextCodec::Utf8);
        assert_eq!(utf8.intersect(&utf8), Some(utf8.clone()));
        assert_eq!(utf8.intersect(&FormatCaps::Text(TextCodec::Ass)), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A received layout is checked where a producer's is trusted (#539).
    #[test]
    fn a_received_layout_is_refused_when_it_cannot_describe_its_frame() {
        let plane = |offset, stride| PlaneDesc { offset, stride };
        let geometry = Some((PixelFormat::I420, 64, 48));
        let good = [
            plane(0, 64),
            plane(64 * 48, 32),
            plane(64 * 48 + 32 * 24, 32),
        ];
        assert_eq!(
            PlaneLayout::received(&good, geometry),
            Ok(PlaneLayout::from_planes(&good))
        );
        // Padded rows are what a layout is for.
        let padded = [
            plane(0, 128),
            plane(128 * 48, 64),
            plane(128 * 48 + 64 * 24, 64),
        ];
        assert!(PlaneLayout::received(&padded, geometry).is_ok());
        // Without geometry, only the count can be checked.
        assert!(PlaneLayout::received(&good[..1], None).is_ok());

        let refused = |planes: &[PlaneDesc], geometry| {
            PlaneLayout::received(planes, geometry).expect_err("refused")
        };
        assert!(refused(&[], None).contains("0 planes"));
        assert!(refused(&[plane(0, 64); 5], None).contains("5 planes"));
        assert!(refused(&good[..2], geometry).contains("which has 3"));
        let narrow = [plane(0, 63), good[1], good[2]];
        assert!(refused(&narrow, geometry).contains("plane 0's stride of 63"));
        let endless = [plane(0, usize::MAX), good[1], good[2]];
        assert!(refused(&endless, geometry).contains("ends past any address"));
        let far = [good[0], good[1], plane(usize::MAX, 32)];
        assert!(refused(&far, geometry).contains("plane 2 at offset"));
    }

    /// `SampleFormat::ALL` is every variant, in wire-code order, and the
    /// properties agree with the names.
    #[test]
    fn sample_formats_say_what_their_names_say() {
        for (code, format) in SampleFormat::ALL.into_iter().enumerate() {
            assert_eq!(format as usize, code, "{format:?}");
            assert_eq!(
                crate::wire::codes::sample_format_to_code(format) as usize,
                code
            );
            let name = format!("{format:?}");
            assert_eq!(format.is_little_endian(), !name.ends_with("Be"), "{name}");
            assert_eq!(format.is_float(), name.starts_with('F'), "{name}");
            let bits: usize = name
                .trim_start_matches(['U', 'S', 'F'])
                .trim_end_matches(['L', 'B', 'e'])
                .parse()
                .unwrap();
            assert_eq!(format.bytes_per_sample() * 8, bits, "{name}");
        }
        assert_eq!(SampleFormat::U8.silence_byte(), 0x80);
        assert_eq!(SampleFormat::S16Be.silence_byte(), 0);
        assert_eq!(SampleFormat::default(), SampleFormat::S16Le);
    }

    #[test]
    fn test_video_format() {
        let fmt = VideoFormat::new(1920, 1080, PixelFormat::I420, Framerate::FPS_30);
        assert_eq!(fmt.width, 1920);
        assert_eq!(fmt.height, 1080);
        assert_eq!(fmt.frame_size(), 1920 * 1080 * 3 / 2); // I420 = 1.5 bytes per pixel
    }

    #[test]
    fn test_framerate() {
        assert_eq!(Framerate::FPS_30.fps(), 30.0);
        assert!((Framerate::FPS_29_97.fps() - 29.97).abs() < 0.01);
        assert_eq!(Framerate::FPS_30.frame_duration_ns(), 33_333_333);
    }

    /// #847: V4L2's `RGBP` is RGB565, two bytes a pixel, and was read as
    /// RGBA; its `RGB4` is RGB32, whose first byte is not red.
    #[test]
    fn a_v4l2_rgb_fourcc_is_the_format_its_bytes_are() {
        assert_eq!(PixelFormat::from_fourcc(b"RGBP"), None);
        assert_eq!(PixelFormat::from_fourcc(b"RGB4"), Some(PixelFormat::Argb));
        assert_eq!(PixelFormat::from_fourcc(b"RGB3"), Some(PixelFormat::Rgb24));
    }

    const ALL_PIXEL_FORMATS: [PixelFormat; 15] = [
        PixelFormat::I420,
        PixelFormat::Nv12,
        PixelFormat::I420_10Le,
        PixelFormat::P010,
        PixelFormat::I422,
        PixelFormat::Yuyv,
        PixelFormat::Uyvy,
        PixelFormat::I444,
        PixelFormat::Rgb24,
        PixelFormat::Rgba,
        PixelFormat::Bgr24,
        PixelFormat::Bgra,
        PixelFormat::Argb,
        PixelFormat::Gray8,
        PixelFormat::Gray16Le,
    ];

    /// Packed layout must agree with `VideoFormat::frame_size` for every
    /// format at even dimensions — one source of truth, cross-checked.
    #[test]
    fn packed_layout_matches_frame_size() {
        for fmt in ALL_PIXEL_FORMATS {
            let (w, h) = (64, 48);
            let layout = PlaneLayout::packed(fmt, w, h);
            let expected = VideoFormat::new(w, h, fmt, Framerate::default()).frame_size();
            assert_eq!(
                layout.required_len(fmt, w, h),
                expected,
                "{fmt:?}: packed required_len == frame_size"
            );
            assert!(layout.is_packed(fmt, w, h), "{fmt:?}");
            // Offsets are dense: each plane starts where the previous ends.
            let mut expect_offset = 0;
            for p in layout.resolved(fmt, w, h) {
                assert_eq!(p.offset, expect_offset, "{fmt:?}: dense offsets");
                assert_eq!(p.stride, p.row_bytes, "{fmt:?}: packed stride");
                expect_offset += p.rows * p.row_bytes;
            }
        }
    }

    /// Strided → packed repack round-trips byte-exactly against a frame
    /// synthesized with stride = row_bytes + 16 and 0xEE padding.
    #[test]
    fn repack_round_trips_strided_frames() {
        for fmt in [PixelFormat::I420, PixelFormat::Nv12, PixelFormat::I420_10Le] {
            let (w, h) = (32, 16);
            let packed_layout = PlaneLayout::packed(fmt, w, h);
            let packed_len = packed_layout.required_len(fmt, w, h);

            // Reference packed frame with a recognizable per-byte pattern.
            let packed: Vec<u8> = (0..packed_len).map(|i| (i % 251) as u8).collect();

            // Build the strided frame: each plane's rows spaced +16 bytes,
            // planes laid out consecutively with their padding.
            let mut descs = Vec::new();
            let mut offset = 0;
            for p in packed_layout.resolved(fmt, w, h) {
                let stride = p.row_bytes + 16;
                descs.push(PlaneDesc { offset, stride });
                offset += stride * p.rows;
            }
            let strided_layout = PlaneLayout::from_planes(&descs);
            assert!(!strided_layout.is_packed(fmt, w, h), "{fmt:?}");

            let mut strided = vec![0xEEu8; strided_layout.required_len(fmt, w, h)];
            let mut src_pos = 0;
            for (d, p) in descs.iter().zip(packed_layout.resolved(fmt, w, h)) {
                for row in 0..p.rows {
                    let dst = d.offset + row * d.stride;
                    strided[dst..dst + p.row_bytes]
                        .copy_from_slice(&packed[src_pos..src_pos + p.row_bytes]);
                    src_pos += p.row_bytes;
                }
            }

            let mut out = vec![0u8; packed_len];
            let written = strided_layout
                .repack_into(&strided, fmt, w, h, &mut out)
                .unwrap();
            assert_eq!(written, packed_len, "{fmt:?}");
            assert_eq!(out, packed, "{fmt:?}: byte-exact repack");
        }
    }

    #[test]
    fn repack_rejects_short_buffers() {
        let fmt = PixelFormat::I420;
        let layout = PlaneLayout::packed(fmt, 32, 16);
        let need = layout.required_len(fmt, 32, 16);
        let src = vec![0u8; need];
        let mut short_dst = vec![0u8; need - 1];
        assert!(
            layout
                .repack_into(&src, fmt, 32, 16, &mut short_dst)
                .is_err()
        );
        let short_src = vec![0u8; need - 1];
        let mut dst = vec![0u8; need];
        assert!(
            layout
                .repack_into(&short_src, fmt, 32, 16, &mut dst)
                .is_err()
        );
    }

    #[test]
    fn test_audio_format() {
        let fmt = AudioFormat::CD_QUALITY;
        assert_eq!(fmt.sample_rate, 44100);
        assert_eq!(fmt.channels, 2);
        assert_eq!(fmt.bytes_per_frame(), 4); // 2 bytes * 2 channels
    }

    #[test]
    fn test_media_format_compatibility() {
        let h264 = MediaFormat::Video(VideoCodec::H264);
        let h265 = MediaFormat::Video(VideoCodec::H265);
        let bytes = MediaFormat::Bytes;

        assert!(h264.compatible(&h264));
        assert!(!h264.compatible(&h265));
        assert!(h264.compatible(&bytes));
        assert!(bytes.compatible(&h264));
    }

    #[test]
    fn test_caps_any() {
        let any = Caps::any();
        assert!(any.is_any());
        assert!(any.formats().is_empty());
    }

    #[test]
    fn test_caps_fixed() {
        let caps = Caps::new(MediaFormat::Video(VideoCodec::H264));
        assert!(caps.is_fixed());
        assert!(!caps.is_any());
        assert_eq!(caps.formats().len(), 1);
    }

    #[test]
    fn test_caps_intersects() {
        let h264 = Caps::new(MediaFormat::Video(VideoCodec::H264));
        let h265 = Caps::new(MediaFormat::Video(VideoCodec::H265));
        let multi = Caps::many([
            MediaFormat::Video(VideoCodec::H264),
            MediaFormat::Video(VideoCodec::H265),
        ]);
        let any = Caps::any();

        assert!(h264.intersects(&h264));
        assert!(!h264.intersects(&h265));
        assert!(h264.intersects(&multi));
        assert!(h264.intersects(&any));
        assert!(any.intersects(&h264));
    }

    #[test]
    fn test_caps_negotiate() {
        let h264 = Caps::new(MediaFormat::Video(VideoCodec::H264));
        let multi = Caps::many([
            MediaFormat::Video(VideoCodec::H265),
            MediaFormat::Video(VideoCodec::H264),
        ]);
        let any = Caps::any();

        assert_eq!(
            h264.negotiate(&multi),
            Some(MediaFormat::Video(VideoCodec::H264))
        );
        assert_eq!(
            any.negotiate(&h264),
            Some(MediaFormat::Video(VideoCodec::H264))
        );
        assert_eq!(
            h264.negotiate(&any),
            Some(MediaFormat::Video(VideoCodec::H264))
        );
    }

    #[test]
    fn test_codec_data() {
        let data = CodecData::new(vec![0x00, 0x00, 0x01, 0x67]);
        assert_eq!(data.len(), 4);
        assert_eq!(data.as_slice(), &[0x00, 0x00, 0x01, 0x67]);
    }

    #[test]
    fn test_rtp_format() {
        let rtp = RtpFormat::H264;
        assert_eq!(rtp.payload_type, 96);
        assert_eq!(rtp.clock_rate, 90000);
        assert_eq!(rtp.encoding, RtpEncoding::H264);
    }

    // ========================================================================
    // CapsValue tests
    // ========================================================================

    #[test]
    fn test_caps_value_fixed() {
        let fixed: CapsValue<u32> = CapsValue::Fixed(1920);
        assert!(fixed.is_fixed());
        assert!(!fixed.is_any());
        assert!(fixed.accepts(&1920));
        assert!(!fixed.accepts(&1080));
        assert_eq!(fixed.fixate(), Some(1920));
    }

    #[test]
    fn test_caps_value_range() {
        let range: CapsValue<u32> = CapsValue::Range {
            min: 720,
            max: 1920,
        };
        assert!(!range.is_fixed());
        assert!(range.accepts(&720));
        assert!(range.accepts(&1080));
        assert!(range.accepts(&1920));
        assert!(!range.accepts(&480));
        assert!(!range.accepts(&4096));
        assert_eq!(range.fixate(), Some(720)); // min is preferred
    }

    #[test]
    fn test_caps_value_list() {
        let list: CapsValue<u32> = CapsValue::List(vec![1920, 1280, 720]);
        assert!(list.accepts(&1920));
        assert!(list.accepts(&1280));
        assert!(!list.accepts(&1080));
        assert_eq!(list.fixate(), Some(1920)); // first is preferred
    }

    #[test]
    fn test_caps_value_any() {
        let any: CapsValue<u32> = CapsValue::Any;
        assert!(any.is_any());
        assert!(any.accepts(&0));
        assert!(any.accepts(&u32::MAX));
        assert_eq!(any.fixate(), None);
        assert_eq!(any.fixate_with_default(1080), 1080);
    }

    #[test]
    fn test_caps_value_intersect_fixed_fixed() {
        let a: CapsValue<u32> = CapsValue::Fixed(1920);
        let b: CapsValue<u32> = CapsValue::Fixed(1920);
        let c: CapsValue<u32> = CapsValue::Fixed(1080);

        assert_eq!(a.intersect(&b), Some(CapsValue::Fixed(1920)));
        assert_eq!(a.intersect(&c), None);
    }

    #[test]
    fn test_caps_value_intersect_fixed_range() {
        let fixed: CapsValue<u32> = CapsValue::Fixed(1080);
        let range: CapsValue<u32> = CapsValue::Range {
            min: 720,
            max: 1920,
        };
        let out_of_range: CapsValue<u32> = CapsValue::Fixed(480);

        assert_eq!(fixed.intersect(&range), Some(CapsValue::Fixed(1080)));
        assert_eq!(range.intersect(&fixed), Some(CapsValue::Fixed(1080)));
        assert_eq!(out_of_range.intersect(&range), None);
    }

    #[test]
    fn test_caps_value_intersect_range_range() {
        let a: CapsValue<u32> = CapsValue::Range {
            min: 720,
            max: 1920,
        };
        let b: CapsValue<u32> = CapsValue::Range {
            min: 1080,
            max: 4096,
        };
        let c: CapsValue<u32> = CapsValue::Range { min: 100, max: 500 };

        // Overlap: 1080-1920
        assert_eq!(
            a.intersect(&b),
            Some(CapsValue::Range {
                min: 1080,
                max: 1920
            })
        );
        // No overlap
        assert_eq!(a.intersect(&c), None);
    }

    #[test]
    fn test_caps_value_intersect_list_list() {
        let a: CapsValue<u32> = CapsValue::List(vec![1920, 1280, 720]);
        let b: CapsValue<u32> = CapsValue::List(vec![1080, 1280, 720, 480]);

        // Common: 1280, 720 (order from first list)
        assert_eq!(a.intersect(&b), Some(CapsValue::List(vec![1280, 720])));
    }

    #[test]
    fn test_caps_value_intersect_any() {
        let any: CapsValue<u32> = CapsValue::Any;
        let fixed: CapsValue<u32> = CapsValue::Fixed(1920);

        assert_eq!(any.intersect(&fixed), Some(CapsValue::Fixed(1920)));
        assert_eq!(fixed.intersect(&any), Some(CapsValue::Fixed(1920)));
    }

    #[test]
    fn test_caps_value_from() {
        let from_value: CapsValue<u32> = 1920.into();
        assert_eq!(from_value, CapsValue::Fixed(1920));

        let from_range: CapsValue<u32> = (720..=1920).into();
        assert_eq!(
            from_range,
            CapsValue::Range {
                min: 720,
                max: 1920
            }
        );

        let from_vec: CapsValue<u32> = vec![1920, 1080].into();
        assert_eq!(from_vec, CapsValue::List(vec![1920, 1080]));

        let from_single_vec: CapsValue<u32> = vec![1920].into();
        assert_eq!(from_single_vec, CapsValue::Fixed(1920));

        let from_empty_vec: CapsValue<u32> = Vec::new().into();
        assert_eq!(from_empty_vec, CapsValue::Any);
    }

    // ========================================================================
    // VideoFormatCaps tests
    // ========================================================================

    #[test]
    fn test_video_format_caps_any() {
        let caps = VideoFormatCaps::any();
        assert!(caps.width.is_any());
        assert!(caps.height.is_any());
        assert!(caps.pixel_format.is_any());
        assert!(caps.framerate.is_any());
    }

    #[test]
    fn test_video_format_caps_fixed() {
        let format = VideoFormat::new(1920, 1080, PixelFormat::I420, Framerate::FPS_30);
        let caps = VideoFormatCaps::fixed(format);

        assert!(caps.is_fixed());
        assert_eq!(caps.fixate(), Some(format));
    }

    #[test]
    fn test_video_format_caps_intersect() {
        let producer = VideoFormatCaps {
            width: CapsValue::List(vec![1920, 1280]),
            height: CapsValue::List(vec![1080, 720]),
            pixel_format: CapsValue::List(vec![PixelFormat::I420, PixelFormat::Nv12]),
            ..VideoFormatCaps::any()
        };

        let consumer = VideoFormatCaps {
            width: CapsValue::Range {
                min: 1280,
                max: 1920,
            },
            height: CapsValue::Fixed(720),
            pixel_format: CapsValue::Fixed(PixelFormat::I420),
            framerate: CapsValue::Fixed(Framerate::FPS_30),
            ..VideoFormatCaps::any()
        };

        let result = producer.intersect(&consumer).unwrap();
        assert_eq!(result.width, CapsValue::List(vec![1920, 1280]));
        assert_eq!(result.height, CapsValue::Fixed(720));
        assert_eq!(result.pixel_format, CapsValue::Fixed(PixelFormat::I420));
        assert_eq!(result.framerate, CapsValue::Fixed(Framerate::FPS_30));

        let fixed = result.fixate().unwrap();
        assert_eq!(fixed.width, 1920);
        assert_eq!(fixed.height, 720);
    }

    // ========================================================================
    // AudioFormatCaps tests
    // ========================================================================

    #[test]
    fn test_audio_format_caps_fixed() {
        let format = AudioFormat::CD_QUALITY;
        let caps = AudioFormatCaps::fixed(format);

        assert!(caps.is_fixed());
        assert_eq!(caps.fixate(), Some(format));
    }

    #[test]
    fn test_audio_format_caps_intersect() {
        let a = AudioFormatCaps {
            sample_rate: CapsValue::List(vec![48000, 44100]),
            channels: CapsValue::Range { min: 1, max: 8 },
            sample_format: CapsValue::Any,
        };

        let b = AudioFormatCaps {
            sample_rate: CapsValue::Fixed(48000),
            channels: CapsValue::Fixed(2),
            sample_format: CapsValue::Fixed(SampleFormat::S16Le),
        };

        let result = a.intersect(&b).unwrap();
        assert_eq!(result.sample_rate, CapsValue::Fixed(48000));
        assert_eq!(result.channels, CapsValue::Fixed(2));
        assert_eq!(result.sample_format, CapsValue::Fixed(SampleFormat::S16Le));
    }

    // ========================================================================
    // FormatCaps tests
    // ========================================================================

    #[test]
    fn test_format_caps_intersect() {
        let a = FormatCaps::VideoRaw(VideoFormatCaps::any());
        let b = FormatCaps::VideoRaw(VideoFormatCaps::fixed(VideoFormat::new(
            1920,
            1080,
            PixelFormat::I420,
            Framerate::FPS_30,
        )));

        let result = a.intersect(&b).unwrap();
        assert!(matches!(result, FormatCaps::VideoRaw(_)));
    }

    #[test]
    fn test_format_caps_incompatible() {
        let video = FormatCaps::VideoRaw(VideoFormatCaps::any());
        let audio = FormatCaps::AudioRaw(AudioFormatCaps::any());

        assert!(video.intersect(&audio).is_none());
    }

    #[test]
    fn test_format_caps_bytes_compatible() {
        let bytes = FormatCaps::Bytes;
        let video = FormatCaps::VideoRaw(VideoFormatCaps::any());

        // Bytes is compatible with anything
        assert!(bytes.intersect(&video).is_some());
    }

    // ========================================================================
    // MemoryCaps tests
    // ========================================================================

    #[test]
    fn test_memory_caps_cpu_only() {
        let caps = MemoryCaps::cpu_only();
        assert_eq!(caps.fixate(), Some(MemoryType::Cpu));
    }

    #[test]
    fn test_memory_caps_intersect() {
        let a = MemoryCaps::cpu_only();
        let b = MemoryCaps::any();

        let result = a.intersect(&b).unwrap();
        assert_eq!(result.fixate(), Some(MemoryType::Cpu));
    }

    // ========================================================================
    // FormatMemoryCap: one format, one memory
    // ========================================================================

    #[test]
    fn a_format_becomes_a_pair_with_any_memory() {
        let format = MediaFormat::Video(VideoCodec::H264);
        let caps: FormatMemoryCap = format.into();

        assert!(matches!(caps.format, FormatCaps::Video(VideoCodec::H264)));
        assert!(caps.memory.types.is_any());
    }

    #[test]
    fn pairs_intersect_format_and_memory() {
        let a = FormatMemoryCap::new(
            FormatCaps::VideoRaw(VideoFormatCaps::any()),
            MemoryCaps::any(),
        );
        let b = FormatMemoryCap::new(
            FormatCaps::VideoRaw(VideoFormatCaps::fixed(VideoFormat::new(
                1920,
                1080,
                PixelFormat::I420,
                Framerate::FPS_30,
            ))),
            MemoryCaps::cpu_only(),
        );

        let result = a.intersect(&b).unwrap();
        assert_eq!(result.fixate_memory(), Some(MemoryType::Cpu));
        assert!(result.fixate_format().is_some());
    }

    #[test]
    fn test_framerate_ord() {
        assert!(Framerate::FPS_24 < Framerate::FPS_30);
        assert!(Framerate::FPS_30 < Framerate::FPS_60);
        assert!(Framerate::FPS_29_97 < Framerate::FPS_30);
    }

    // ========================================================================
    // FormatMemoryCap tests
    // ========================================================================

    #[test]
    fn test_format_memory_cap_any() {
        let cap = FormatMemoryCap::any();
        assert!(matches!(cap.format, FormatCaps::Any));
        assert!(cap.memory.types.is_any());
    }

    #[test]
    fn test_format_memory_cap_intersect() {
        // GPU RGB
        let gpu_rgb = FormatMemoryCap::new(
            VideoFormatCaps::rgba().into(),
            MemoryCaps {
                types: CapsValue::Fixed(MemoryType::GpuDevice),
                ..MemoryCaps::any()
            },
        );

        // Any format on GPU
        let any_gpu = FormatMemoryCap::new(
            FormatCaps::Any,
            MemoryCaps {
                types: CapsValue::Fixed(MemoryType::GpuDevice),
                ..MemoryCaps::any()
            },
        );

        // Should intersect: RGBA on GPU
        let result = gpu_rgb.intersect(&any_gpu);
        assert!(result.is_some());
        let intersected = result.unwrap();
        assert!(matches!(intersected.format, FormatCaps::VideoRaw(_)));
        assert_eq!(
            intersected.memory.types,
            CapsValue::Fixed(MemoryType::GpuDevice)
        );
    }

    #[test]
    fn test_format_memory_cap_no_intersect_memory_mismatch() {
        // GPU only
        let gpu = FormatMemoryCap::new(
            FormatCaps::Any,
            MemoryCaps {
                types: CapsValue::Fixed(MemoryType::GpuDevice),
                ..MemoryCaps::any()
            },
        );

        // CPU only
        let cpu = FormatMemoryCap::any_cpu();

        // Should NOT intersect: memory types don't match
        assert!(gpu.intersect(&cpu).is_none());
    }

    // ========================================================================
    // ElementMediaCaps tests
    // ========================================================================

    #[test]
    fn test_element_media_caps_any() {
        let caps = ElementMediaCaps::any();
        assert!(caps.is_any());
        assert_eq!(caps.capabilities().len(), 1);
    }

    #[test]
    fn test_element_media_caps_multi_format() {
        // Camera supports YUYV and NV12
        let camera_caps = ElementMediaCaps::new(vec![
            FormatMemoryCap::new(
                VideoFormatCaps {
                    pixel_format: CapsValue::Fixed(PixelFormat::Yuyv),
                    ..VideoFormatCaps::any()
                }
                .into(),
                MemoryCaps::cpu_only(),
            ),
            FormatMemoryCap::new(
                VideoFormatCaps {
                    pixel_format: CapsValue::Fixed(PixelFormat::Nv12),
                    ..VideoFormatCaps::any()
                }
                .into(),
                MemoryCaps::cpu_only(),
            ),
        ]);

        assert!(!camera_caps.is_any());
        assert_eq!(camera_caps.capabilities().len(), 2);

        // Consumer wants NV12
        let consumer = ElementMediaCaps::single(FormatMemoryCap::new(
            VideoFormatCaps {
                pixel_format: CapsValue::Fixed(PixelFormat::Nv12),
                ..VideoFormatCaps::any()
            }
            .into(),
            MemoryCaps::cpu_only(),
        ));

        // Should find NV12 as common format
        let result = camera_caps.intersect(&consumer);
        assert!(result.is_some());
    }

    #[test]
    fn test_element_media_caps_format_memory_coupling() {
        // GPU filter supports RGB on GPU only, but YUV on CPU
        let gpu_filter = ElementMediaCaps::new(vec![
            // RGB on GPU (preferred)
            FormatMemoryCap::new(
                VideoFormatCaps::rgba().into(),
                MemoryCaps {
                    types: CapsValue::Fixed(MemoryType::GpuDevice),
                    ..MemoryCaps::any()
                },
            ),
            // YUV on CPU (fallback)
            FormatMemoryCap::new(VideoFormatCaps::yuv420().into(), MemoryCaps::cpu_only()),
        ]);

        // Source produces RGB on CPU
        let rgb_cpu_source = ElementMediaCaps::single(FormatMemoryCap::new(
            VideoFormatCaps::rgba().into(),
            MemoryCaps::cpu_only(),
        ));

        // Source produces YUV on CPU
        let yuv_cpu_source = ElementMediaCaps::single(FormatMemoryCap::new(
            VideoFormatCaps::yuv420().into(),
            MemoryCaps::cpu_only(),
        ));

        // Source produces RGB on GPU
        let rgb_gpu_source = ElementMediaCaps::single(FormatMemoryCap::new(
            VideoFormatCaps::rgba().into(),
            MemoryCaps {
                types: CapsValue::Fixed(MemoryType::GpuDevice),
                ..MemoryCaps::any()
            },
        ));

        // RGB CPU should NOT match (filter only supports RGB on GPU)
        assert!(gpu_filter.intersect(&rgb_cpu_source).is_none());

        // YUV CPU should match (filter supports YUV on CPU)
        assert!(gpu_filter.intersect(&yuv_cpu_source).is_some());

        // RGB GPU should match (filter's preferred option)
        let result = gpu_filter.intersect(&rgb_gpu_source);
        assert!(result.is_some());
        let intersected = result.unwrap();
        assert_eq!(
            intersected.memory.types,
            CapsValue::Fixed(MemoryType::GpuDevice)
        );
    }

    #[test]
    fn test_element_media_caps_from_simple_caps() {
        let simple = Caps::many([
            MediaFormat::Video(VideoCodec::H264),
            MediaFormat::Video(VideoCodec::H265),
        ]);

        let elem_caps = ElementMediaCaps::from_caps(&simple);
        assert_eq!(elem_caps.capabilities().len(), 2);

        // Each should have CPU memory (default)
        for cap in elem_caps.capabilities() {
            assert_eq!(cap.memory.types, CapsValue::Fixed(MemoryType::Cpu));
        }
    }

    /// Zero is a value, not a wildcard (#737). A `Caps` of raw formats is
    /// what a found stream is, so a zero-filled one (the four `Caps`
    /// constructors named "any" built exactly these) conflicts with every
    /// real stream. "Any" is said field by field in the `*FormatCaps`, and
    /// these are the replacements the CHANGELOG names.
    #[test]
    fn zero_filled_caps_are_not_any_and_the_format_caps_are() {
        let wrap = |format: FormatCaps| {
            ElementMediaCaps::new([FormatMemoryCap::new(format, MemoryCaps::cpu_only())])
        };

        let stereo =
            |rate| ElementMediaCaps::from_caps(&Caps::audio_raw(rate, 2, SampleFormat::F32Le));
        let zero_audio = ElementMediaCaps::from_caps(&Caps::audio_raw(0, 0, SampleFormat::S16Le));
        let zero_rate = ElementMediaCaps::from_caps(&Caps::audio_raw(0, 2, SampleFormat::F32Le));
        assert!(!zero_audio.intersects(&stereo(48_000)));
        assert!(!zero_rate.intersects(&stereo(48_000)));

        let any_audio = wrap(AudioFormatCaps::any().into());
        let any_rate = wrap(
            AudioFormatCaps::any()
                .with_channels(2)
                .with_format(SampleFormat::F32Le)
                .into(),
        );
        for rate in [44_100, 48_000] {
            assert!(any_audio.intersects(&stereo(rate)), "{rate} Hz");
            assert!(any_rate.intersects(&stereo(rate)), "{rate} Hz");
        }
        let mono = ElementMediaCaps::from_caps(&Caps::audio_raw(48_000, 1, SampleFormat::F32Le));
        assert!(!any_rate.intersects(&mono), "the channel count still binds");

        let hd = ElementMediaCaps::from_caps(&Caps::video_raw(
            1920,
            1080,
            PixelFormat::Rgba,
            Framerate::FPS_30,
        ));
        let zero_size = ElementMediaCaps::from_caps(&Caps::video_raw(
            0,
            0,
            PixelFormat::Rgba,
            Framerate::FPS_30,
        ));
        let zero_video =
            ElementMediaCaps::from_caps(&Caps::new(MediaFormat::VideoRaw(VideoFormat::default())));
        assert!(!zero_size.intersects(&hd));
        assert!(!zero_video.intersects(&hd));

        assert!(wrap(VideoFormatCaps::any().into()).intersects(&hd));
        assert!(wrap(VideoFormatCaps::rgba().into()).intersects(&hd));
        let i420 = ElementMediaCaps::from_caps(&Caps::video_raw(
            1920,
            1080,
            PixelFormat::I420,
            Framerate::FPS_30,
        ));
        assert!(
            !wrap(VideoFormatCaps::rgba().into()).intersects(&i420),
            "the pixel format still binds"
        );
    }

    /// `Caps::video_raw` states the rate it is given (#806). It filled in
    /// 30 fps without saying so, and caps for a 25 fps stream met no 25 fps
    /// stream.
    #[test]
    fn video_raw_caps_have_the_framerate_they_were_given() {
        let stream = |framerate| {
            ElementMediaCaps::from_caps(&Caps::new(MediaFormat::VideoRaw(VideoFormat::new(
                1920,
                1080,
                PixelFormat::I420,
                framerate,
            ))))
        };
        let pal = Framerate::new(25, 1);
        let caps =
            ElementMediaCaps::from_caps(&Caps::video_raw(1920, 1080, PixelFormat::I420, pal));
        assert!(caps.intersects(&stream(pal)));
        assert!(!caps.intersects(&stream(Framerate::FPS_30)));
    }

    #[test]
    fn test_element_media_caps_intersect_all() {
        // Source supports both formats on CPU
        let source = ElementMediaCaps::new(vec![
            FormatMemoryCap::new(VideoFormatCaps::rgba().into(), MemoryCaps::cpu_only()),
            FormatMemoryCap::new(VideoFormatCaps::yuv420().into(), MemoryCaps::cpu_only()),
        ]);

        // Sink accepts both too
        let sink = ElementMediaCaps::new(vec![
            FormatMemoryCap::new(VideoFormatCaps::yuv420().into(), MemoryCaps::cpu_only()),
            FormatMemoryCap::new(VideoFormatCaps::rgba().into(), MemoryCaps::cpu_only()),
        ]);

        // Should find both as common (RGBA matches RGBA, YUV matches YUV)
        // Note: RGBA doesn't match YUV and vice versa, so we get 2 matches not 4
        let all = source.intersect_all(&sink);
        assert_eq!(all.len(), 2); // RGBA-RGBA and YUV-YUV

        // First match should be RGBA (source's first preference matched against sink)
        let first = source.intersect(&sink).unwrap();
        assert!(matches!(first.format, FormatCaps::VideoRaw(_)));
    }

    // ========================================================================
    // DMA-BUF negotiation tests
    // ========================================================================

    #[test]
    fn test_dmabuf_negotiation_prefers_dmabuf() {
        // Source offers [DmaBuf, Cpu] (DmaBuf preferred)
        let source = ElementMediaCaps::new(vec![
            FormatMemoryCap::new(VideoFormatCaps::yuv420().into(), MemoryCaps::dmabuf_only()),
            FormatMemoryCap::new(VideoFormatCaps::yuv420().into(), MemoryCaps::cpu_only()),
        ]);

        // Sink accepts [DmaBuf, Cpu] (DmaBuf preferred)
        let sink = ElementMediaCaps::new(vec![
            FormatMemoryCap::new(VideoFormatCaps::any().into(), MemoryCaps::dmabuf_only()),
            FormatMemoryCap::new(VideoFormatCaps::any().into(), MemoryCaps::cpu_only()),
        ]);

        // Negotiation should select DmaBuf (first common match)
        let negotiated = source.intersect(&sink).unwrap();
        assert_eq!(negotiated.memory.types.fixate(), Some(MemoryType::DmaBuf));
    }

    #[test]
    fn test_dmabuf_negotiation_falls_back_to_cpu() {
        // Source offers [DmaBuf, Cpu] (DmaBuf preferred)
        let source = ElementMediaCaps::new(vec![
            FormatMemoryCap::new(VideoFormatCaps::yuv420().into(), MemoryCaps::dmabuf_only()),
            FormatMemoryCap::new(VideoFormatCaps::yuv420().into(), MemoryCaps::cpu_only()),
        ]);

        // Sink only accepts Cpu
        let sink = ElementMediaCaps::new(vec![FormatMemoryCap::new(
            VideoFormatCaps::any().into(),
            MemoryCaps::cpu_only(),
        )]);

        // Negotiation should fall back to CPU (only common option)
        let negotiated = source.intersect(&sink).unwrap();
        assert_eq!(negotiated.memory.types.fixate(), Some(MemoryType::Cpu));
    }

    #[test]
    fn test_dmabuf_negotiation_no_common_memory() {
        // Source only offers DmaBuf
        let source = ElementMediaCaps::new(vec![FormatMemoryCap::new(
            VideoFormatCaps::yuv420().into(),
            MemoryCaps::dmabuf_only(),
        )]);

        // Sink only accepts GpuDevice (not DmaBuf)
        let sink = ElementMediaCaps::new(vec![FormatMemoryCap::new(
            VideoFormatCaps::any().into(),
            MemoryCaps {
                types: CapsValue::Fixed(MemoryType::GpuDevice),
                can_import: vec![MemoryType::GpuDevice],
                can_export: vec![MemoryType::GpuDevice],
            },
        )]);

        // Negotiation should fail (no common memory type)
        let negotiated = source.intersect(&sink);
        assert!(negotiated.is_none());
    }

    #[test]
    fn test_dmabuf_preferred_caps() {
        let caps = MemoryCaps::dmabuf_preferred();

        // Should list DmaBuf first, then Cpu
        assert!(matches!(
            &caps.types,
            CapsValue::List(list) if list.len() == 2
                && list[0] == MemoryType::DmaBuf
                && list[1] == MemoryType::Cpu
        ));

        // Should be able to import/export both
        assert!(caps.can_import.contains(&MemoryType::DmaBuf));
        assert!(caps.can_import.contains(&MemoryType::Cpu));
        assert!(caps.can_export.contains(&MemoryType::DmaBuf));
        assert!(caps.can_export.contains(&MemoryType::Cpu));
    }

    #[test]
    fn test_dmabuf_only_caps() {
        let caps = MemoryCaps::dmabuf_only();

        assert_eq!(caps.types, CapsValue::Fixed(MemoryType::DmaBuf));
        assert_eq!(caps.can_import, vec![MemoryType::DmaBuf]);
        assert_eq!(caps.can_export, vec![MemoryType::DmaBuf]);
    }
}
