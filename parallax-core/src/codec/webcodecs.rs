//! The codec string a browser's decoder is configured with, read out of the
//! stream it will be given.
//!
//! WebCodecs (`VideoDecoderConfig.codec`) and Media Source both name a stream
//! by an RFC 6381 string — `avc1.640028`, `hev1.1.6.L93.B0`, `vp09.00.31.08`,
//! `av01.0.04M.08` — and refuse to start on a wrong one. Everything in such a
//! string is in the bitstream's own headers (with one exception, below), so a
//! consumer that has an access unit has the string; it should not have to be
//! told out of band, and it must not guess.
//!
//! One function, [`codec_string`], because every caller has the same
//! question. It answers `Ok(None)` for *not yet* — a delta frame carries no
//! sequence header — and an error only for a stream that cannot be named at
//! all.
//!
//! The exception is **VP9's level**, which is not in the bitstream (it lives
//! in a container's `vpcC`). The level given here is the smallest whose
//! picture size holds the frame; decoders do not check it against the stream.

use super::annexb::{self, H264Incompatibility};
use super::{av1, vpx};
use crate::format::VideoCodec;

/// Why a stream has no codec string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodecStringError {
    /// An H.264 profile no browser decodes.
    Incompatible(H264Incompatibility),
    /// Motion JPEG is not a `VideoDecoder` codec: each sample is a picture,
    /// decoded as an image (`createImageBitmap`, an `<img>`).
    NotAVideoDecoderCodec,
}

impl std::fmt::Display for CodecStringError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Incompatible(why) => why.fmt(f),
            Self::NotAVideoDecoderCodec => f.write_str(
                "JPEG has no video-decoder codec string: decode each sample as an image",
            ),
        }
    }
}

impl std::error::Error for CodecStringError {}

/// The RFC 6381 codec string for `codec`, read from one access unit.
///
/// `Ok(None)` when this access unit cannot say — it has no SPS (H.264,
/// H.265), is neither a keyframe nor an intra-only frame (VP9) or carries
/// no sequence header (AV1). Ask again on the next keyframe. The same
/// answer for bytes that are not that codec at all: absent is honest.
///
/// H.264 and H.265 are read as **Annex-B** and named `avc1`/`hev1`, the
/// sample entries whose parameter sets may be in band — which is how a
/// parallax stream carries them. Configure the decoder with no `description`.
///
/// ```
/// use parallax_core::codec::webcodecs::codec_string;
/// use parallax_core::format::VideoCodec;
///
/// // An H.264 SPS: High profile, level 4.0.
/// let sps = [0, 0, 0, 1, 0x67, 0x64, 0x00, 0x28];
/// assert_eq!(codec_string(VideoCodec::H264, &sps), Ok(Some("avc1.640028".into())));
/// // A slice on its own names nothing.
/// let slice = [0, 0, 0, 1, 0x41, 0x9a];
/// assert_eq!(codec_string(VideoCodec::H264, &slice), Ok(None));
/// ```
pub fn codec_string(
    codec: VideoCodec,
    access_unit: &[u8],
) -> Result<Option<String>, CodecStringError> {
    Ok(match codec {
        VideoCodec::H264 => match annexb::h264_profile_level_id(access_unit) {
            Some(id) => {
                annexb::h264_browser_compatible(id).map_err(CodecStringError::Incompatible)?;
                Some(format!("avc1.{id:06x}"))
            }
            None => None,
        },
        VideoCodec::H265 => h265_codec_string(access_unit),
        // One profile as far as a browser is concerned, and nothing to read.
        VideoCodec::Vp8 => Some("vp8".to_owned()),
        VideoCodec::Vp9 => vpx::Vp9KeyframeHeader::find(access_unit).map(|h| h.codec_string()),
        VideoCodec::Av1 => av1::SequenceHeader::find(access_unit).map(|h| h.codec_string()),
        VideoCodec::Mjpeg => return Err(CodecStringError::NotAVideoDecoderCodec),
    })
}

/// A most-significant-bit-first reader over a byte slice.
///
/// Every read is checked: a header that runs off the end of its buffer is a
/// truncated or foreign bitstream, and the callers answer `None` for it.
pub(super) struct BitReader<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> BitReader<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self { data, bit: 0 }
    }

    /// The next `n` bits (`n <= 32`), or `None` past the end.
    pub(super) fn bits(&mut self, n: u32) -> Option<u32> {
        debug_assert!(n <= 32);
        let mut value = 0u32;
        for _ in 0..n {
            let byte = *self.data.get(self.bit / 8)?;
            value = (value << 1) | u32::from((byte >> (7 - self.bit % 8)) & 1);
            self.bit += 1;
        }
        Some(value)
    }

    /// One bit as a flag.
    pub(super) fn flag(&mut self) -> Option<bool> {
        self.bits(1).map(|b| b == 1)
    }

    /// An unsigned Exp-Golomb code, `ue(v)` (H.264 9.1). `None` past the end
    /// or for a code of more than 32 bits.
    pub(super) fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0;
        while !self.flag()? {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        Some(((1u64 << zeros) - 1 + u64::from(self.bits(zeros)?)) as u32)
    }

    /// A signed Exp-Golomb code, `se(v)` (H.264 9.1.1).
    pub(super) fn se(&mut self) -> Option<i32> {
        let k = i64::from(self.ue()?);
        Some(if k % 2 == 1 { (k + 1) / 2 } else { -(k / 2) } as i32)
    }

    /// Skip `n` bits, which may be more than a `bits` call can return.
    pub(super) fn skip(&mut self, n: u32) -> Option<()> {
        let end = self.bit.checked_add(n as usize)?;
        if end > self.data.len() * 8 {
            return None;
        }
        self.bit = end;
        Some(())
    }
}

/// H.265 NAL unit type of a sequence parameter set.
const NAL_SPS_H265: u8 = 33;

/// The leading bytes of a NAL unit's payload with the emulation-prevention
/// bytes taken out (`00 00 03` → `00 00`), as many as `out` holds.
///
/// A profile-tier-level structure is full of zero bytes — every compatibility
/// and constraint flag an encoder did not set — so an HEVC SPS almost always
/// has escapes inside the very fields read here.
fn unescaped_prefix(nal: &[u8], out: &mut [u8]) -> Option<()> {
    let mut zeros = 0;
    let mut written = 0;
    for &byte in nal {
        if written == out.len() {
            break;
        }
        if zeros >= 2 && byte == 0x03 {
            zeros = 0;
            continue;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        out[written] = byte;
        written += 1;
    }
    (written == out.len()).then_some(())
}

/// `hev1.<profile>.<compatibility>.<tier><level>.<constraints>` from the
/// SPS's `profile_tier_level()` (ISO/IEC 14496-15 Annex E).
fn h265_codec_string(access_unit: &[u8]) -> Option<String> {
    let sps = annexb::nal_units(access_unit).find(|nal| {
        nal.data
            .first()
            .is_some_and(|b| (b >> 1) & 0x3F == NAL_SPS_H265)
    })?;

    // Two bytes of NAL header, one of `sps_video_parameter_set_id` /
    // `sps_max_sub_layers_minus1` / nesting flag, then the general
    // profile-tier-level, which is byte-aligned from there:
    //   [3]      profile_space(2) tier_flag(1) profile_idc(5)
    //   [4..8]   profile_compatibility_flags
    //   [8..14]  the 48 constraint-indicator bits
    //   [14]     level_idc
    let mut head = [0u8; 15];
    unescaped_prefix(sps.data, &mut head)?;

    let space = match head[3] >> 6 {
        0 => "",
        1 => "A",
        2 => "B",
        _ => "C",
    };
    let tier = if head[3] & 0x20 != 0 { 'H' } else { 'L' };
    let profile_idc = head[3] & 0x1F;
    // Written in reverse bit order: flag 0 is the string's least significant.
    let compatibility = u32::from_be_bytes([head[4], head[5], head[6], head[7]]).reverse_bits();
    let level_idc = head[14];

    let mut out = format!("hev1.{space}{profile_idc}.{compatibility:X}.{tier}{level_idc}");
    // Trailing zero bytes of the constraint flags are left off.
    let constraints = &head[8..14];
    let used = constraints
        .iter()
        .rposition(|b| *b != 0)
        .map_or(0, |i| i + 1);
    for byte in &constraints[..used] {
        out.push_str(&format!(".{byte:X}"));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Vec<u8> {
        let path = format!("{}/../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
        std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
    }

    /// The longest Exp-Golomb code a stream can send is read, not a panic
    /// (review 1042): 31 leading zeros, then 31 bits, the most `ue` lets
    /// through, give 2^32 - 2. A 32nd zero, or a code cut short, is `None`.
    #[test]
    fn the_longest_exp_golomb_code_is_read_and_a_longer_one_refused() {
        let longest = [0, 0, 0, 0x01, 0xFF, 0xFF, 0xFF, 0xFE];
        assert_eq!(BitReader::new(&longest).ue(), Some(u32::MAX - 1));
        assert_eq!(BitReader::new(&longest).se(), Some(-i32::MAX));
        assert_eq!(BitReader::new(&[0, 0, 0, 0, 0xFF]).ue(), None);
        assert_eq!(BitReader::new(&[0, 0, 0, 0x01, 0xFF]).ue(), None);
        assert_eq!(BitReader::new(&[0; 4]).ue(), None);
    }

    #[test]
    fn the_bit_reader_reads_across_bytes_and_stops_at_the_end() {
        let mut r = BitReader::new(&[0b1010_0000, 0b1111_0001]);
        assert_eq!(r.bits(3), Some(0b101));
        assert_eq!(r.flag(), Some(false));
        assert_eq!(r.bits(8), Some(0b0000_1111));
        assert_eq!(r.skip(3), Some(()));
        assert_eq!(r.bits(1), Some(1));
        assert_eq!(r.bits(1), None);
        assert_eq!(r.skip(1), None);
    }

    #[test]
    fn h264_is_named_from_its_sps_and_refused_by_profile() {
        let stream = fixture("tiny_64x64.h264");
        let id = annexb::h264_profile_level_id(&stream).unwrap();
        assert_eq!(
            codec_string(VideoCodec::H264, &stream),
            Ok(Some(format!("avc1.{id:06x}")))
        );
        // High 4:4:4 Predictive: no browser.
        let sps = [0, 0, 0, 1, 0x67, 244, 0x00, 0x1f];
        assert!(matches!(
            codec_string(VideoCodec::H264, &sps),
            Err(CodecStringError::Incompatible(_))
        ));
    }

    #[test]
    fn hevc_is_named_from_the_real_streams_sps() {
        // ffprobe: Main, level 60 (2.0). The container's `hvcC` says the same
        // in its own fields: profile 1, compatibility 0x60000000, constraint
        // byte 0xB0, level 60 — the textbook `hev1.1.6.L60.B0`.
        assert_eq!(
            codec_string(VideoCodec::H265, &fixture("codec/hevc_key.h265")),
            Ok(Some("hev1.1.6.L60.B0".to_owned()))
        );
        assert_eq!(
            codec_string(VideoCodec::H265, &fixture("codec/hevc_delta.h265")),
            Ok(None),
            "a slice with no SPS names nothing"
        );
    }

    #[test]
    fn hevc_escapes_inside_the_profile_fields_are_taken_out() {
        // The SPS above, as it sits in the stream: three emulation-prevention
        // bytes fall inside the fields being read.
        let sps = [
            0, 0, 0, 1, 0x42, 0x01, 0x01, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00, 0xb0, 0x00, 0x00,
            0x03, 0x00, 0x00, 0x03, 0x00, 0x3c, 0xa0,
        ];
        assert_eq!(
            codec_string(VideoCodec::H265, &sps),
            Ok(Some("hev1.1.6.L60.B0".to_owned()))
        );
    }

    #[test]
    fn hevc_tier_space_and_every_constraint_byte_are_written() {
        // profile_space 1 (A), high tier, Main 10 (2), compatibility flag 2
        // only, constraints 0x90 00 00 00 00 01, level 153 (5.1).
        let sps = [
            0,
            0,
            1,
            0x42,
            0x01,
            0x01,
            0b0110_0010,
            0x20,
            0x00,
            0x00,
            0x03,
            0x00,
            0x90,
            0x00,
            0x00,
            0x03,
            0x00,
            0x00,
            0x03,
            0x01,
            153,
            0xff,
        ];
        assert_eq!(
            codec_string(VideoCodec::H265, &sps),
            Ok(Some("hev1.A2.4.H153.90.0.0.0.0.1".to_owned()))
        );
        // A truncated SPS is not half an answer.
        assert_eq!(codec_string(VideoCodec::H265, &sps[..10]), Ok(None));
    }

    #[test]
    fn vp8_vp9_and_av1_are_named_from_the_real_streams() {
        assert_eq!(
            codec_string(VideoCodec::Vp8, &[]),
            Ok(Some("vp8".to_owned()))
        );
        // ffprobe: Profile 0, 64x64, yuv420p.
        assert_eq!(
            codec_string(VideoCodec::Vp9, &fixture("codec/vp9_key.bin")),
            Ok(Some("vp09.00.10.08".to_owned()))
        );
        assert_eq!(
            codec_string(VideoCodec::Vp9, &fixture("codec/vp9_delta.bin")),
            Ok(None)
        );
        // ffprobe: Main, level 0, yuv420p / yuv420p10le.
        assert_eq!(
            codec_string(VideoCodec::Av1, &fixture("codec/av1_8_key.bin")),
            Ok(Some("av01.0.00M.08".to_owned()))
        );
        assert_eq!(
            codec_string(VideoCodec::Av1, &fixture("codec/av1_10_key.bin")),
            Ok(Some("av01.0.00M.10".to_owned()))
        );
        assert_eq!(
            codec_string(VideoCodec::Av1, &fixture("codec/av1_8_delta.bin")),
            Ok(None)
        );
    }

    #[test]
    fn bytes_of_another_codec_name_nothing() {
        let h264 = fixture("tiny_64x64.h264");
        assert_eq!(codec_string(VideoCodec::H265, &h264), Ok(None));
        assert_eq!(codec_string(VideoCodec::Vp9, &h264), Ok(None));
        assert_eq!(codec_string(VideoCodec::Av1, &[]), Ok(None));
        assert_eq!(
            codec_string(VideoCodec::Mjpeg, &[0xff, 0xd8]),
            Err(CodecStringError::NotAVideoDecoderCodec)
        );
    }
}
