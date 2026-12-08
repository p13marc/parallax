//! Parallax in a browser: the parts that make sense there.
//!
//! The engine does not run in a browser and is not meant to — its buffers are
//! memfd-backed and its scheduler is a thread pool. What a browser needs from
//! parallax is narrower: to read a stream a parallax pipeline published, with
//! the publisher's own definitions of what the bytes mean. That is this crate:
//! `parallax-core` behind a `wasm-bindgen` surface.
//!
//! ```text
//! zenoh-ts ── sample ──▶ decodeFrameMeta(attachment)   ─┐
//!                        codecString / isKeyframe(au)   ├─▶ WebCodecs ─▶ canvas
//!                        parseMediaKey(key)             ─┘      letterbox()
//! ```
//!
//! Transport (zenoh-ts), decode (WebCodecs) and display (canvas / WebGPU) are
//! the browser's. Everything here is a pure function of bytes, so every
//! function is tested on the host by `cargo test -p parallax-web` against the
//! same fixtures the engine uses.
//!
//! Times cross as `f64` **microseconds**, which is what WebCodecs speaks; a
//! `u64` of nanoseconds would have to cross as a `BigInt`, and every caller
//! would divide it by a thousand on arrival.

#![warn(missing_docs)]
#![forbid(unsafe_code)]

use parallax_core::codec::{annexb, vpx};
use parallax_core::format::VideoCodec;
use parallax_core::media_key::MediaKeyShape;
use parallax_core::video::fit;
use parallax_core::wire::FrameMeta;
use wasm_bindgen::prelude::*;

/// The `@media` wire name of a codec — the chunk it has in a key expression.
fn codec_name(codec: VideoCodec) -> &'static str {
    match codec {
        VideoCodec::H264 => "h264",
        VideoCodec::H265 => "h265",
        VideoCodec::Vp8 => "vp8",
        VideoCodec::Vp9 => "vp9",
        VideoCodec::Av1 => "av1",
        VideoCodec::Mjpeg => "jpeg",
    }
}

/// The codec an `@media` key chunk names, through the engine's own table.
///
/// Parsing a synthetic key rather than keeping a second table here: the
/// aliases (`avc`, `hevc`, `mjpeg`) are `MediaKeyShape`'s to define.
fn codec_from_name(name: &str) -> Option<VideoCodec> {
    MediaKeyShape::parse(&format!("preview/{name}")).codec()
}

/// What an `@media` key expression says about its payload.
#[wasm_bindgen]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaKey {
    codec: Option<VideoCodec>,
    tier: Option<String>,
    preview: bool,
}

#[wasm_bindgen]
impl MediaKey {
    /// The codec the key names (`"h264"`, `"h265"`, `"vp8"`, `"vp9"`, `"av1"`,
    /// `"jpeg"`), or `undefined` for a key that is not an `@media` one.
    #[wasm_bindgen(getter)]
    pub fn codec(&self) -> Option<String> {
        self.codec.map(|c| codec_name(c).to_owned())
    }

    /// The tier chunk of a `video/<codec>/<tier>` key.
    #[wasm_bindgen(getter)]
    pub fn tier(&self) -> Option<String> {
        self.tier.clone()
    }

    /// Whether this is a `preview/<format>` key: every sample is a whole
    /// picture, and there is no keyframe to wait for.
    #[wasm_bindgen(getter)]
    pub fn preview(&self) -> bool {
        self.preview
    }
}

/// Read the codec and tier out of an `@media` key expression.
///
/// Positional from the right, exactly as the engine's `ZenohSrc` reads it —
/// the base, origin and producer chunks are not looked at.
#[wasm_bindgen(js_name = parseMediaKey)]
pub fn parse_media_key(key: &str) -> MediaKey {
    match MediaKeyShape::parse(key) {
        MediaKeyShape::Video { codec, tier } => MediaKey {
            codec: Some(codec),
            tier: Some(tier),
            preview: false,
        },
        MediaKeyShape::Preview { codec } => MediaKey {
            codec: Some(codec),
            tier: None,
            preview: true,
        },
        MediaKeyShape::Opaque => MediaKey {
            codec: None,
            tier: None,
            preview: false,
        },
    }
}

/// The per-frame sidecar of an `@media` sample, decoded.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameInfo {
    meta: FrameMeta,
}

fn micros(ns: Option<u64>) -> Option<f64> {
    ns.map(|ns| ns as f64 / 1_000.0)
}

#[wasm_bindgen]
impl FrameInfo {
    /// The publisher's promise that a fresh decoder can start on this sample.
    #[wasm_bindgen(getter)]
    pub fn keyframe(&self) -> bool {
        self.meta.keyframe
    }

    /// Presentation time in microseconds — an `EncodedVideoChunk.timestamp`.
    #[wasm_bindgen(getter, js_name = timestampUs)]
    pub fn timestamp_us(&self) -> Option<f64> {
        micros(self.meta.pts_ns)
    }

    /// Decode time in microseconds. Absent on the wire when it equals the
    /// presentation time; this answers the presentation time then.
    #[wasm_bindgen(getter, js_name = decodeTimestampUs)]
    pub fn decode_timestamp_us(&self) -> Option<f64> {
        micros(self.meta.dts_ns.or(self.meta.pts_ns))
    }

    /// Frame duration in microseconds, when the publisher knew it.
    #[wasm_bindgen(getter, js_name = durationUs)]
    pub fn duration_us(&self) -> Option<f64> {
        micros(self.meta.duration_ns)
    }

    /// Per-stream sequence number; a gap means frames were dropped, and the
    /// decoder should be held until the next keyframe.
    ///
    /// An `f64`: exact up to 2^53, which at 60 fps is four million years.
    #[wasm_bindgen(getter)]
    pub fn sequence(&self) -> f64 {
        self.meta.sequence as f64
    }

    /// Encoded width in pixels; 0 when the publisher did not know it.
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> u32 {
        self.meta.width
    }

    /// Encoded height in pixels; 0 when the publisher did not know it.
    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.meta.height
    }
}

/// Decode an `@media` sample's attachment.
///
/// `undefined` for anything that is not a `FrameMeta` — a foreign publisher's
/// attachment, a truncated one, a parallax-plane blob. The engine falls back
/// rather than erroring on those, and so should a viewer.
#[wasm_bindgen(js_name = decodeFrameMeta)]
pub fn decode_frame_meta(attachment: &[u8]) -> Option<FrameInfo> {
    FrameMeta::from_cbor(attachment).map(|meta| FrameInfo { meta })
}

/// Why no codec string could be given for an access unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodecStringError {
    /// The key names no codec this crate knows.
    UnknownCodec(String),
    /// The stream is one no browser decodes; the message says which profile.
    Incompatible(String),
    /// Deriving this codec's string is not implemented.
    Unsupported(&'static str),
}

impl std::fmt::Display for CodecStringError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownCodec(name) => write!(f, "unknown codec {name:?}"),
            Self::Incompatible(why) => f.write_str(why),
            Self::Unsupported(codec) => write!(
                f,
                "no WebCodecs codec string is derived for {codec} yet; \
                 pass one to VideoDecoder.configure yourself"
            ),
        }
    }
}

/// The `VideoDecoderConfig.codec` string for a stream, from one access unit.
///
/// `Ok(None)` means *not yet*: for H.264 the string is the SPS's
/// profile-level-id, and an access unit without an SPS (every delta frame)
/// cannot say. Ask again on the next keyframe.
///
/// Host-callable form of [`codec_string`].
pub fn codec_string_for(
    codec: &str,
    access_unit: &[u8],
) -> Result<Option<String>, CodecStringError> {
    let codec =
        codec_from_name(codec).ok_or_else(|| CodecStringError::UnknownCodec(codec.to_owned()))?;
    match codec {
        VideoCodec::H264 => {
            let Some(id) = annexb::h264_profile_level_id(access_unit) else {
                return Ok(None);
            };
            annexb::h264_browser_compatible(id)
                .map_err(|e| CodecStringError::Incompatible(e.to_string()))?;
            Ok(Some(format!("avc1.{id:06x}")))
        }
        // VP8 has one profile as far as WebCodecs is concerned.
        VideoCodec::Vp8 => Ok(Some("vp8".to_owned())),
        // These need profile, level and bit depth out of the bitstream
        // (`hev1.…`, `vp09.…`, `av01.…`), and guessing them configures a
        // decoder that then rejects the stream. Refuse rather than guess.
        other => Err(CodecStringError::Unsupported(codec_name(other))),
    }
}

/// The `VideoDecoderConfig.codec` string for a stream, from one access unit.
///
/// `codec` is [`MediaKey::codec`]. Returns `undefined` while the string
/// cannot be known yet (an H.264 access unit with no SPS — wait for a
/// keyframe), and throws for a stream no browser can decode.
///
/// Leave `description` out of the decoder configuration: `@media` samples are
/// Annex-B with parameter sets in band, which is what WebCodecs expects then.
#[wasm_bindgen(js_name = codecString)]
pub fn codec_string(codec: &str, access_unit: &[u8]) -> Result<Option<String>, JsError> {
    codec_string_for(codec, access_unit).map_err(|e| JsError::new(&e.to_string()))
}

/// Whether an access unit can start a decoder, read from its own bytes.
///
/// `undefined` when the bytes could not be read as that codec or the codec is
/// not one this can judge (AV1) — then trust [`FrameInfo::keyframe`], which
/// is the publisher's byte-level promise anyway. This is the cross-check, and
/// the only answer on a stream with no `FrameMeta`.
#[wasm_bindgen(js_name = isKeyframe)]
pub fn is_keyframe(codec: &str, access_unit: &[u8]) -> Option<bool> {
    match codec_from_name(codec)? {
        VideoCodec::H264 => Some(annexb::is_entry_point(access_unit, annexb::NalCodec::H264)),
        VideoCodec::H265 => Some(annexb::is_entry_point(access_unit, annexb::NalCodec::H265)),
        VideoCodec::Vp8 => vpx::vp8_is_keyframe(access_unit),
        VideoCodec::Vp9 => vpx::vp9_is_keyframe(access_unit),
        // Every JPEG is a whole picture.
        VideoCodec::Mjpeg => Some(true),
        VideoCodec::Av1 => None,
    }
}

/// Where a `src`-sized picture sits in a `dst`-sized surface, aspect kept.
///
/// `[x, y, width, height]` in surface pixels — the arguments of
/// `CanvasRenderingContext2D.drawImage` after the source. The same function
/// the native player letterboxes with.
#[wasm_bindgen]
pub fn letterbox(src_width: u32, src_height: u32, dst_width: u32, dst_height: u32) -> Vec<u32> {
    if src_width == 0 || src_height == 0 {
        return vec![0, 0, dst_width, dst_height];
    }
    let (x, y, w, h) = fit::letterbox_rect(
        src_width as usize,
        src_height as usize,
        dst_width as usize,
        dst_height as usize,
    );
    vec![x as u32, y as u32, w as u32, h as u32]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Vec<u8> {
        std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/tiny_64x64.h264"
        ))
        .expect("fixture")
    }

    #[test]
    fn a_tier_key_names_its_codec_and_tier() {
        let key = parse_media_key("site/v1/cam-a/@media/gw/front/video/h264/720p");
        assert_eq!(key.codec().as_deref(), Some("h264"));
        assert_eq!(key.tier().as_deref(), Some("720p"));
        assert!(!key.preview());

        let preview = parse_media_key("site/v1/cam-a/@media/gw/front/preview/jpeg");
        assert_eq!(preview.codec().as_deref(), Some("jpeg"));
        assert!(preview.preview());

        assert_eq!(parse_media_key("some/other/key").codec(), None);
    }

    #[test]
    fn every_codec_name_we_give_out_is_one_we_take_back() {
        for codec in [
            VideoCodec::H264,
            VideoCodec::H265,
            VideoCodec::Vp8,
            VideoCodec::Vp9,
            VideoCodec::Av1,
            VideoCodec::Mjpeg,
        ] {
            assert_eq!(codec_from_name(codec_name(codec)), Some(codec));
        }
    }

    #[test]
    fn the_attachment_the_engine_writes_is_the_one_read_here() {
        let meta = FrameMeta {
            keyframe: true,
            pts_ns: Some(40_000_000),
            dts_ns: None,
            duration_ns: Some(40_000_000),
            sequence: 7,
            width: 1280,
            height: 720,
        };
        let info = decode_frame_meta(&meta.to_cbor()).expect("a FrameMeta");
        assert!(info.keyframe());
        assert_eq!(info.timestamp_us(), Some(40_000.0));
        assert_eq!(
            info.decode_timestamp_us(),
            Some(40_000.0),
            "absent dts is the pts"
        );
        assert_eq!(info.duration_us(), Some(40_000.0));
        assert_eq!(info.sequence(), 7.0);
        assert_eq!((info.width(), info.height()), (1280, 720));
    }

    #[test]
    fn what_is_not_a_frame_meta_is_not_an_error() {
        assert!(decode_frame_meta(b"PX\x06not cbor at all").is_none());
        assert!(decode_frame_meta(&[]).is_none());
        // A CBOR value of the wrong shape.
        let mut other = Vec::new();
        ciborium::into_writer(&"a string", &mut other).unwrap();
        assert!(decode_frame_meta(&other).is_none());
    }

    #[test]
    fn the_codec_string_comes_from_the_real_streams_sps() {
        let stream = fixture();
        let codec = codec_string_for("h264", &stream).unwrap().expect("an SPS");
        assert!(codec.starts_with("avc1."), "{codec}");
        assert_eq!(codec.len(), "avc1.".len() + 6);
        assert_eq!(
            u32::from_str_radix(&codec[5..], 16).ok(),
            annexb::h264_profile_level_id(&stream)
        );
        // The alias the key grammar allows reads the same.
        assert_eq!(codec_string_for("avc", &stream).unwrap(), Some(codec));
    }

    #[test]
    fn a_delta_frame_says_not_yet_rather_than_guessing() {
        // One non-IDR slice NAL, no parameter sets.
        let delta = [0, 0, 0, 1, 0x41, 0x9a, 0x00];
        assert_eq!(codec_string_for("h264", &delta), Ok(None));
        assert_eq!(is_keyframe("h264", &delta), Some(false));
    }

    #[test]
    fn a_profile_no_browser_decodes_is_refused_by_name() {
        // An SPS claiming High 4:4:4 Predictive (profile_idc 244).
        let sps = [0, 0, 0, 1, 0x67, 244, 0x00, 0x1f];
        let err = codec_string_for("h264", &sps).unwrap_err();
        assert!(matches!(err, CodecStringError::Incompatible(_)), "{err:?}");
        assert!(err.to_string().contains("244"), "{err}");
    }

    #[test]
    fn codecs_whose_string_needs_the_bitstream_are_refused_not_guessed() {
        assert_eq!(codec_string_for("vp8", &[]), Ok(Some("vp8".to_owned())));
        for codec in ["h265", "vp9", "av1"] {
            assert!(matches!(
                codec_string_for(codec, &[]),
                Err(CodecStringError::Unsupported(_))
            ));
        }
        assert!(matches!(
            codec_string_for("theora", &[]),
            Err(CodecStringError::UnknownCodec(_))
        ));
    }

    #[test]
    fn the_fixture_opens_on_a_keyframe() {
        assert_eq!(is_keyframe("h264", &fixture()), Some(true));
        assert_eq!(is_keyframe("jpeg", &[]), Some(true));
        assert_eq!(is_keyframe("av1", &[]), None);
        assert_eq!(is_keyframe("nonsense", &[]), None);
    }

    #[test]
    fn letterboxing_keeps_the_aspect_and_survives_an_unknown_size() {
        // 16:9 into a square: full width, bars above and below.
        assert_eq!(letterbox(1920, 1080, 1000, 1000), vec![0, 219, 1000, 562]);
        // Geometry not known yet (FrameMeta says 0): fill, do not divide.
        assert_eq!(letterbox(0, 0, 640, 480), vec![0, 0, 640, 480]);
    }
}
