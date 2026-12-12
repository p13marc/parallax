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
//! A stream that arrives in a container instead — an HLS segment, a capture —
//! goes through [`TsDemuxer`] (MPEG-TS) or [`FMp4Demuxer`] (fragmented MP4,
//! CMAF) first: bytes in, access units out, by the same parsers the engine's
//! `tsdemux` and `fmp4demux` elements wrap (`parallax-media`).
//!
//! Sensor metadata that rides beside the picture as KLV (STANAG 4609 /
//! MISB ST 0601) is read by [`decodeKlv`](decode_klv).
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

use parallax_core::codec::{annexb, av1, vpx, webcodecs};
use parallax_core::format::{AudioCodec, MediaFormat, VideoCodec};
use parallax_core::media_key::MediaKeyShape;
use parallax_core::video::fit;
use parallax_core::wire::FrameMeta;
use parallax_media::fmp4::{FMp4Parser, FMp4Track};
use parallax_media::klv::{KlvPacket, Uas0601, Uls};
use parallax_media::output::SharedUnit;
use parallax_media::ts::{TsDemux, TsFrame, TsStreamType};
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

/// The `VideoDecoderConfig.codec` string for a stream, from one access unit.
///
/// `Ok(None)` means *not yet*: the string is read from the stream's sequence
/// header, and an access unit without one (every delta frame) cannot say. Ask
/// again on the next keyframe.
///
/// Host-callable form of [`codec_string`]; the work is
/// `parallax_core::codec::webcodecs::codec_string`.
pub fn codec_string_for(codec: &str, access_unit: &[u8]) -> Result<Option<String>, String> {
    let codec = codec_from_name(codec).ok_or_else(|| format!("unknown codec {codec:?}"))?;
    webcodecs::codec_string(codec, access_unit).map_err(|e| e.to_string())
}

/// The `VideoDecoderConfig.codec` string for a stream, from one access unit.
///
/// `codec` is [`MediaKey::codec`]. Returns `undefined` while the string
/// cannot be known yet (an access unit with no sequence header — wait for a
/// keyframe), and throws for a stream no browser can decode and for `"jpeg"`,
/// which is decoded as an image rather than by a `VideoDecoder`.
///
/// H.264 gives `avc1.PPCCLL`, H.265 `hev1.…`, VP8 `vp8`, VP9 `vp09.PP.LL.DD`
/// (the level is the smallest that fits the frame — VP9 does not carry one),
/// AV1 `av01.P.LLT.DD`.
///
/// Leave `description` out of the decoder configuration: `@media` samples are
/// Annex-B with parameter sets in band, which is what WebCodecs expects then.
#[wasm_bindgen(js_name = codecString)]
pub fn codec_string(codec: &str, access_unit: &[u8]) -> Result<Option<String>, JsError> {
    codec_string_for(codec, access_unit).map_err(|e| JsError::new(&e))
}

/// Whether an access unit can start a decoder, read from its own bytes.
///
/// `undefined` when the bytes could not be read as that codec — then trust
/// [`FrameInfo::keyframe`], which is the publisher's byte-level promise
/// anyway. This is the cross-check, and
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
        VideoCodec::Av1 => av1::av1_is_entry_point(access_unit),
    }
}

/// The WGSL a tile is drawn with under WebGPU (#450): for a frame imported
/// as an external texture (`external`), or for a picture copied into an
/// ordinary one. Entry points `vs` and `fs`; a four-vertex triangle strip.
#[wasm_bindgen(js_name = tileShader)]
pub fn tile_shader(external: bool) -> String {
    parallax_core::video::tile_shader(external)
}

/// The uniform block [`tile_shader`]'s module reads: where the picture goes
/// in the target (`x`, `y`, `width`, `height`, in pixels — what
/// [`letterbox`] answers), the target's size, and where to draw the reticle
/// in the picture's 0..1 space (a negative `mark_x` draws none).
#[wasm_bindgen(js_name = tileParams)]
#[allow(clippy::too_many_arguments)]
pub fn tile_params(
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    target_width: f32,
    target_height: f32,
    mark_x: f32,
    mark_y: f32,
) -> Vec<f32> {
    let mark = (mark_x >= 0.0).then_some((mark_x, mark_y));
    parallax_core::video::tile_params([x, y, width, height], (target_width, target_height), mark)
        .to_vec()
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

/// One access unit out of a [`TsDemuxer`]: a whole video picture, or one
/// audio frame.
#[wasm_bindgen]
#[derive(Debug)]
pub struct TsUnit {
    frame: TsFrame<SharedUnit>,
}

#[wasm_bindgen]
impl TsUnit {
    /// What the bytes are: `"h264"`, `"h265"`, `"mpeg2video"`, `"aac"`
    /// (ADTS), `"aac-latm"`, `"mp3"` (MPEG audio, any layer), `"ac3"` — or
    /// `undefined` for a stream type this does not name.
    #[wasm_bindgen(getter)]
    pub fn codec(&self) -> Option<String> {
        let name = match self.frame.stream_type {
            TsStreamType::H264 => "h264",
            TsStreamType::H265 => "h265",
            TsStreamType::Mpeg2Video => "mpeg2video",
            TsStreamType::AacAdts => "aac",
            TsStreamType::AacLatm => "aac-latm",
            TsStreamType::MpegAudio => "mp3",
            TsStreamType::Ac3 => "ac3",
            TsStreamType::PrivateData | TsStreamType::Unknown(_) => return None,
        };
        Some(name.to_owned())
    }

    /// Whether this is a video access unit; otherwise it is audio or data.
    #[wasm_bindgen(getter)]
    pub fn video(&self) -> bool {
        self.frame.stream_type.is_video()
    }

    /// The elementary stream's PID.
    #[wasm_bindgen(getter)]
    pub fn pid(&self) -> u16 {
        self.frame.pid
    }

    /// Presentation time in microseconds, unwrapped across the 33-bit
    /// rollover; `undefined` when the PES carried none.
    #[wasm_bindgen(getter, js_name = timestampUs)]
    pub fn timestamp_us(&self) -> Option<f64> {
        micros(self.frame.pts.map(|t| t.nanos()))
    }

    /// Decode time in microseconds, when the stream reorders.
    #[wasm_bindgen(getter, js_name = decodeTimestampUs)]
    pub fn decode_timestamp_us(&self) -> Option<f64> {
        micros(self.frame.dts.map(|t| t.nanos()))
    }

    /// Whether a fresh decoder can start here (an IDR or a recovery point).
    /// Audio frames are never flagged: every one is a start.
    #[wasm_bindgen(getter)]
    pub fn keyframe(&self) -> bool {
        self.frame.buffer.metadata().is_keyframe()
    }

    /// Whether the timeline breaks before this unit.
    #[wasm_bindgen(getter)]
    pub fn discontinuity(&self) -> bool {
        self.frame.buffer.metadata().is_discont()
    }

    /// The access unit's bytes: Annex B for H.264/H.265, one ADTS frame for
    /// AAC. A copy — the unit keeps its own.
    #[wasm_bindgen(getter)]
    pub fn data(&self) -> Vec<u8> {
        self.frame.buffer.as_bytes().to_vec()
    }
}

/// An MPEG transport stream demultiplexer: bytes in, access units out.
///
/// Feed it the stream in pieces of any size — a packet cut in two by the end
/// of one call is put back together by the next. It is the parser the
/// engine's `tsdemux` element runs, so what it calls an access unit, and how
/// it stamps one, is the same on both sides.
#[wasm_bindgen]
#[derive(Default)]
pub struct TsDemuxer {
    inner: TsDemux,
}

#[wasm_bindgen]
impl TsDemuxer {
    /// A demuxer at the start of a stream.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// The next bytes of the stream; returns the access units they complete.
    pub fn push(&mut self, data: &[u8]) -> Result<Vec<TsUnit>, JsError> {
        let frames = self
            .inner
            .push(data)
            .map_err(|e| JsError::new(&e.to_string()))?;
        Ok(frames.into_iter().map(|frame| TsUnit { frame }).collect())
    }

    /// The stream ended: the access unit each PID was still assembling.
    ///
    /// A PES packet has no end marker, so the last unit of every stream is
    /// held until this is called.
    pub fn flush(&mut self) -> Vec<TsUnit> {
        let frames = self.inner.flush();
        frames.into_iter().map(|frame| TsUnit { frame }).collect()
    }

    /// The next bytes do not continue the last — a segment was skipped, or
    /// the playlist announced a discontinuity. The next unit of each stream
    /// is flagged.
    pub fn discontinuity(&mut self) -> Vec<TsUnit> {
        let frames = self.inner.discontinuity();
        frames.into_iter().map(|frame| TsUnit { frame }).collect()
    }
}

/// A KLV packet's MISB ST 0601 fields, in engineering units.
///
/// A field is `undefined` when the packet does not carry it, or carries the
/// standard's "out of range" value.
#[wasm_bindgen]
#[derive(Debug, Clone, PartialEq)]
pub struct KlvInfo {
    fields: Uas0601,
    st0601: bool,
    checksum_ok: Option<bool>,
    length: usize,
}

#[wasm_bindgen]
impl KlvInfo {
    /// Whether the packet's key is the ST 0601 UAS Datalink Local Set's.
    /// The fields are read either way; for another set they mean nothing.
    #[wasm_bindgen(getter, js_name = isSt0601)]
    pub fn is_st0601(&self) -> bool {
        self.st0601
    }

    /// Whether the packet's checksum matches; `undefined` when it has none.
    #[wasm_bindgen(getter, js_name = checksumOk)]
    pub fn checksum_ok(&self) -> Option<bool> {
        self.checksum_ok
    }

    /// Bytes the packet took: the next one, if any, starts there.
    #[wasm_bindgen(getter)]
    pub fn length(&self) -> usize {
        self.length
    }

    /// Microseconds since the Unix epoch, as a number: exact until the year
    /// 2255, which is where a `f64` runs out of whole microseconds.
    #[wasm_bindgen(getter, js_name = timestampUs)]
    pub fn timestamp_us(&self) -> Option<f64> {
        self.fields.timestamp_us.map(|us| us as f64)
    }

    /// Mission identifier.
    #[wasm_bindgen(getter, js_name = missionId)]
    pub fn mission_id(&self) -> Option<String> {
        self.fields.mission_id.clone()
    }

    /// Platform designation (the airframe's name).
    #[wasm_bindgen(getter, js_name = platformDesignation)]
    pub fn platform_designation(&self) -> Option<String> {
        self.fields.platform_designation.clone()
    }

    /// Platform heading in degrees, 0 to 360.
    #[wasm_bindgen(getter, js_name = platformHeading)]
    pub fn platform_heading(&self) -> Option<f64> {
        self.fields.platform_heading
    }

    /// Platform pitch in degrees, ±20.
    #[wasm_bindgen(getter, js_name = platformPitch)]
    pub fn platform_pitch(&self) -> Option<f64> {
        self.fields.platform_pitch
    }

    /// Platform roll in degrees, ±50.
    #[wasm_bindgen(getter, js_name = platformRoll)]
    pub fn platform_roll(&self) -> Option<f64> {
        self.fields.platform_roll
    }

    /// Sensor latitude in degrees.
    #[wasm_bindgen(getter, js_name = sensorLatitude)]
    pub fn sensor_latitude(&self) -> Option<f64> {
        self.fields.sensor_latitude
    }

    /// Sensor longitude in degrees.
    #[wasm_bindgen(getter, js_name = sensorLongitude)]
    pub fn sensor_longitude(&self) -> Option<f64> {
        self.fields.sensor_longitude
    }

    /// Sensor altitude in metres above mean sea level.
    #[wasm_bindgen(getter, js_name = sensorAltitude)]
    pub fn sensor_altitude(&self) -> Option<f64> {
        self.fields.sensor_altitude
    }

    /// Slant range to the frame centre, in metres.
    #[wasm_bindgen(getter, js_name = slantRange)]
    pub fn slant_range(&self) -> Option<f64> {
        self.fields.slant_range
    }

    /// Frame centre latitude in degrees.
    #[wasm_bindgen(getter, js_name = frameCenterLatitude)]
    pub fn frame_center_latitude(&self) -> Option<f64> {
        self.fields.frame_center_latitude
    }

    /// Frame centre longitude in degrees.
    #[wasm_bindgen(getter, js_name = frameCenterLongitude)]
    pub fn frame_center_longitude(&self) -> Option<f64> {
        self.fields.frame_center_longitude
    }

    /// The version of ST 0601 the packet was written to.
    #[wasm_bindgen(getter)]
    pub fn version(&self) -> Option<u8> {
        self.fields.version
    }
}

/// Read the KLV packet at the start of `data`.
///
/// Throws for bytes that are not a whole packet. A packet whose checksum
/// does not match is returned, with `checksumOk` false: whether to show
/// damaged metadata is the page's decision.
#[wasm_bindgen(js_name = decodeKlv)]
pub fn decode_klv(data: &[u8]) -> Result<KlvInfo, JsError> {
    read_klv(data).map_err(|e| JsError::new(&e))
}

/// [`decode_klv`] with an error the host tests can read: a `JsError` cannot
/// be built off wasm.
fn read_klv(data: &[u8]) -> Result<KlvInfo, String> {
    let packet = KlvPacket::parse(data).map_err(|e| e.to_string())?;
    Ok(KlvInfo {
        fields: Uas0601::read(&packet),
        st0601: packet.is(Uls::MisbSt0601),
        checksum_ok: packet.checksum_ok,
        length: packet.len,
    })
}

/// One sample out of an [`FMp4Demuxer`].
#[wasm_bindgen]
#[derive(Debug)]
pub struct Mp4Unit {
    track: FMp4Track,
    unit: SharedUnit,
}

#[wasm_bindgen]
impl Mp4Unit {
    /// What the bytes are: a video codec as [`codecString`](codec_string)
    /// takes it (`"h264"`, `"h265"`, `"vp8"`, `"vp9"`, `"av1"`, `"jpeg"`),
    /// or `"aac"`, `"opus"`, `"mp3"`, `"vorbis"`, `"eac3"`, `"flac"`,
    /// `"pcmu"`, `"pcma"` — `undefined` for a track this does not name.
    #[wasm_bindgen(getter)]
    pub fn codec(&self) -> Option<String> {
        let name = match self.unit.metadata().format.as_ref()? {
            MediaFormat::Video(codec) => codec_name(*codec),
            MediaFormat::Audio(codec) => match codec {
                AudioCodec::Aac => "aac",
                AudioCodec::Opus => "opus",
                AudioCodec::Mp3 => "mp3",
                AudioCodec::Vorbis => "vorbis",
                AudioCodec::Eac3 => "eac3",
                AudioCodec::Flac => "flac",
                AudioCodec::Pcmu => "pcmu",
                AudioCodec::Pcma => "pcma",
            },
            _ => return None,
        };
        Some(name.to_owned())
    }

    /// Whether this is a sample of the video track; otherwise the audio one.
    #[wasm_bindgen(getter)]
    pub fn video(&self) -> bool {
        self.track == FMp4Track::Video
    }

    /// Presentation time in microseconds.
    #[wasm_bindgen(getter, js_name = timestampUs)]
    pub fn timestamp_us(&self) -> Option<f64> {
        micros(self.unit.metadata().pts.to_option().map(|t| t.nanos()))
    }

    /// Decode time in microseconds.
    #[wasm_bindgen(getter, js_name = decodeTimestampUs)]
    pub fn decode_timestamp_us(&self) -> Option<f64> {
        micros(self.unit.metadata().dts.to_option().map(|t| t.nanos()))
    }

    /// How long the sample lasts, in microseconds.
    #[wasm_bindgen(getter, js_name = durationUs)]
    pub fn duration_us(&self) -> Option<f64> {
        micros(self.unit.metadata().duration.to_option().map(|t| t.nanos()))
    }

    /// Whether a fresh decoder can start here (a sync sample).
    #[wasm_bindgen(getter)]
    pub fn keyframe(&self) -> bool {
        self.unit.metadata().is_keyframe()
    }

    /// Whether the timeline breaks before this sample.
    #[wasm_bindgen(getter)]
    pub fn discontinuity(&self) -> bool {
        self.unit.metadata().is_discont()
    }

    /// The sample's bytes: Annex B with parameter sets in band on keyframes
    /// for H.264/H.265, as stored for everything else. A copy.
    #[wasm_bindgen(getter)]
    pub fn data(&self) -> Vec<u8> {
        self.unit.as_bytes().to_vec()
    }
}

/// A fragmented-MP4 (CMAF) demultiplexer: an init segment and fragments in,
/// samples out.
///
/// Feed it the stream in pieces of any size, init segment first. A fragment
/// is handed over when it is whole, its tracks interleaved by decode time.
/// It is the parser the engine's `fmp4demux` element runs.
#[wasm_bindgen]
#[derive(Default)]
pub struct FMp4Demuxer {
    inner: FMp4Parser,
}

#[wasm_bindgen]
impl FMp4Demuxer {
    /// A demuxer that has seen nothing yet.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// The next bytes of the stream; returns the samples of every fragment
    /// they complete.
    pub fn push(&mut self, data: &[u8]) -> Result<Vec<Mp4Unit>, JsError> {
        let units = self
            .inner
            .push_all(data)
            .map_err(|e| JsError::new(&e.to_string()))?;
        Ok(units
            .into_iter()
            .map(|(track, unit)| Mp4Unit { track, unit })
            .collect())
    }

    /// The next bytes do not continue the last: the half-read box is
    /// dropped, the tracks are kept, and the next sample of each is flagged.
    pub fn discontinuity(&mut self) {
        self.inner.discontinuity();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KLV_FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/fixtures/klv/st0601.klv"
    );

    /// The packet `tests/fixtures/klv/st0601.klv` holds, as the encoder
    /// writes it today.
    fn klv_packet() -> Vec<u8> {
        parallax_media::klv::StanagMetadataBuilder::new()
            .timestamp(1_700_000_000_123_456)
            .mission_id("OVERWATCH")
            .platform_designation("MQ-9")
            .sensor_position(37.2350, -115.8111, 1500.0)
            .frame_center(37.2300, -115.8100)
            .platform_attitude(182.5, -4.25, 12.5)
            .slant_range(12_345.0)
            .version(17)
            .build_st0601()
    }

    /// The fixture `smoke.mjs` decodes is what the encoder writes: a change
    /// to the encoding fails here, with the file to regenerate
    /// (`PARALLAX_WRITE_FIXTURES=1 cargo test -p parallax-web`).
    #[test]
    fn the_klv_fixture_is_what_the_encoder_writes() {
        let packet = klv_packet();
        if std::env::var_os("PARALLAX_WRITE_FIXTURES").is_some() {
            std::fs::write(KLV_FIXTURE, &packet).expect("write the fixture");
        }
        assert_eq!(std::fs::read(KLV_FIXTURE).expect("fixture"), packet);
    }

    #[test]
    fn a_klv_packet_reads_as_its_fields() {
        let info = read_klv(&klv_packet()).unwrap();
        assert!(info.is_st0601());
        assert_eq!(info.checksum_ok(), Some(true));
        assert_eq!(info.timestamp_us(), Some(1_700_000_000_123_456.0));
        assert_eq!(info.mission_id().as_deref(), Some("OVERWATCH"));
        assert!((info.sensor_latitude().unwrap() - 37.2350).abs() < 1e-6);
        assert!((info.platform_pitch().unwrap() + 4.25).abs() < 1e-3);
        assert_eq!(info.version(), Some(17));

        let mut damaged = klv_packet();
        let last = damaged.len() - 5;
        damaged[last] ^= 1;
        assert_eq!(read_klv(&damaged).unwrap().checksum_ok(), Some(false));
        assert!(read_klv(&[1, 2, 3]).unwrap_err().contains("16-byte key"));
    }

    fn fragmented() -> Vec<Vec<u8>> {
        ["init.mp4", "seg0.m4s", "seg1.m4s"]
            .iter()
            .map(|name| {
                let path = format!(
                    "{}/../tests/fixtures/fmp4/h264/{name}",
                    env!("CARGO_MANIFEST_DIR")
                );
                std::fs::read(path).expect("fixture")
            })
            .collect()
    }

    /// An init segment and two fragments become samples WebCodecs can take:
    /// timed, keyframes marked, H.264 as Annex B with its headers.
    #[test]
    fn fragments_become_samples() {
        let mut demux = FMp4Demuxer::new();
        let mut units = Vec::new();
        for piece in fragmented() {
            for part in piece.chunks(777) {
                let got = demux.inner.push_all(part).unwrap();
                units.extend(got.into_iter().map(|(track, unit)| Mp4Unit { track, unit }));
            }
        }
        let video: Vec<&Mp4Unit> = units.iter().filter(|u| u.video()).collect();
        let audio: Vec<&Mp4Unit> = units.iter().filter(|u| !u.video()).collect();
        assert!(!video.is_empty() && !audio.is_empty());
        assert_eq!(video[0].codec().as_deref(), Some("h264"));
        assert_eq!(audio[0].codec().as_deref(), Some("aac"));
        assert!(video[0].keyframe());
        assert!(video.iter().all(|u| u.timestamp_us().is_some()));
        assert!(video[0].duration_us().unwrap() > 0.0);
        let au = video[0].data();
        assert!(codec_string("h264", &au).unwrap().is_some());
        assert_eq!(is_keyframe("h264", &au), Some(true));
    }

    /// `tiny_h264_aac.mkv` remuxed: `ffmpeg -i tiny_h264_aac.mkv -c copy
    /// -bsf:v h264_mp4toannexb -f mpegts`. 20 pictures, 88 AAC frames.
    fn transport_stream() -> Vec<u8> {
        std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/tiny_h264_aac.ts"
        ))
        .expect("fixture")
    }

    /// Cut anywhere, the stream gives the same access units — and they are
    /// what the bitstream functions above expect to be handed.
    #[test]
    fn a_transport_stream_becomes_access_units() {
        let ts = transport_stream();
        let mut by_chunk = Vec::new();
        for chunk in [ts.len(), 1000, 188, 61] {
            let mut demux = TsDemuxer::new();
            let mut units = Vec::new();
            for piece in ts.chunks(chunk) {
                units.extend(demux.inner.push(piece).unwrap());
            }
            units.extend(demux.inner.flush());
            let units: Vec<TsUnit> = units.into_iter().map(|frame| TsUnit { frame }).collect();
            by_chunk.push(
                units
                    .iter()
                    .map(|u| (u.codec(), u.timestamp_us(), u.data()))
                    .collect::<Vec<_>>(),
            );

            let video: Vec<&TsUnit> = units.iter().filter(|u| u.video()).collect();
            let audio = units.iter().filter(|u| !u.video()).count();
            assert_eq!((video.len(), audio), (20, 88), "cut every {chunk} bytes");
            assert_eq!(video[0].codec().as_deref(), Some("h264"));
            assert!(video[0].keyframe(), "the stream opens on an IDR");
            assert!(video[0].timestamp_us().is_some());
            // What comes out is what `codecString` reads.
            let au = video[0].data();
            assert!(codec_string("h264", &au).unwrap().is_some());
            assert_eq!(is_keyframe("h264", &au), Some(true));
        }
        assert!(by_chunk.windows(2).all(|w| w[0] == w[1]));
    }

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
        assert!(err.contains("244"), "{err}");
    }

    #[test]
    fn every_codec_on_the_plane_is_named_from_its_own_stream() {
        let read = |name: &str| {
            std::fs::read(format!(
                "{}/../tests/fixtures/codec/{name}",
                env!("CARGO_MANIFEST_DIR")
            ))
            .expect("fixture")
        };
        assert_eq!(codec_string_for("vp8", &[]), Ok(Some("vp8".to_owned())));
        for (codec, key, delta, want) in [
            (
                "h265",
                "hevc_key.h265",
                "hevc_delta.h265",
                "hev1.1.6.L60.B0",
            ),
            ("vp9", "vp9_key.bin", "vp9_delta.bin", "vp09.00.10.08"),
            ("av1", "av1_8_key.bin", "av1_8_delta.bin", "av01.0.00M.08"),
        ] {
            assert_eq!(
                codec_string_for(codec, &read(key)),
                Ok(Some(want.to_owned()))
            );
            assert_eq!(codec_string_for(codec, &read(delta)), Ok(None), "{codec}");
            assert_eq!(is_keyframe(codec, &read(key)), Some(true), "{codec}");
            assert_eq!(is_keyframe(codec, &read(delta)), Some(false), "{codec}");
        }
        assert!(codec_string_for("jpeg", &[0xff, 0xd8]).is_err());
        assert!(
            codec_string_for("theora", &[])
                .unwrap_err()
                .contains("theora")
        );
    }

    #[test]
    fn the_fixture_opens_on_a_keyframe() {
        assert_eq!(is_keyframe("h264", &fixture()), Some(true));
        assert_eq!(is_keyframe("jpeg", &[]), Some(true));
        assert_eq!(is_keyframe("av1", &[]), None, "not OBUs at all");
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
