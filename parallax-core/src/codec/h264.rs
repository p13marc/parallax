//! What an H.264 sequence parameter set says about the picture.
//!
//! A muxer that writes the picture size into its header needs it before the
//! first frame is decoded, and not every producer stamps it in `Metadata`:
//! an MPEG-TS stream carries no geometry of its own. The SPS that opens
//! every keyframe states it (ITU-T H.264 7.3.2.1.1).

use super::webcodecs::BitReader;

/// NAL unit type of an H.264 sequence parameter set.
const NAL_SPS: u8 = 7;

/// The most bytes of an SPS read: enough for the fields up to the frame
/// cropping, scaling lists included, and well under what any SPS needs.
const SPS_READ: usize = 1024;

/// The picture size an H.264 SPS states, in pixels, with its frame cropping
/// applied: what a decoder outputs, and what an MP4's `avc1` box and `tkhd`
/// say.
///
/// `sps` is the NAL unit without its start code, header byte first, as
/// [`annexb::extract_param_sets`](super::annexb::extract_param_sets) gives
/// it. `None` for anything else, a truncated SPS, or a size that is zero or
/// cropped away.
///
/// ```
/// use parallax_core::codec::h264::sps_picture_size;
/// // x264, 1920x1080: 68 macroblock rows, cropped by 8 lines.
/// let sps = [
///     0x67, 0x64, 0x00, 0x28, 0xac, 0xd9, 0x40, 0x78, 0x02, 0x27, 0xe5, 0xc0, 0x44, 0x00,
///     0x00, 0x03, 0x00, 0x04, 0x00, 0x00, 0x03, 0x00, 0xc8, 0x3c, 0x60, 0xc6, 0x58,
/// ];
/// assert_eq!(sps_picture_size(&sps), Some((1920, 1080)));
/// ```
pub fn sps_picture_size(sps: &[u8]) -> Option<(u32, u32)> {
    if sps.first()? & 0x1f != NAL_SPS {
        return None;
    }
    let mut buf = [0u8; SPS_READ];
    let len = unescape(&sps[1..], &mut buf);
    let mut r = BitReader::new(&buf[..len]);

    let profile_idc = r.bits(8)?;
    r.skip(16)?; // constraint flags, level_idc
    r.ue()?; // seq_parameter_set_id
    let mut chroma_format_idc = 1;
    let mut separate_colour_plane = false;
    if matches!(
        profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    ) {
        chroma_format_idc = r.ue()?;
        if chroma_format_idc == 3 {
            separate_colour_plane = r.flag()?;
        }
        r.ue()?; // bit_depth_luma_minus8
        r.ue()?; // bit_depth_chroma_minus8
        r.skip(1)?; // qpprime_y_zero_transform_bypass_flag
        if r.flag()? {
            // seq_scaling_matrix_present_flag
            let lists = if chroma_format_idc == 3 { 12 } else { 8 };
            for i in 0..lists {
                if r.flag()? {
                    skip_scaling_list(&mut r, if i < 6 { 16 } else { 64 })?;
                }
            }
        }
    }
    r.ue()?; // log2_max_frame_num_minus4
    match r.ue()? {
        0 => {
            r.ue()?; // log2_max_pic_order_cnt_lsb_minus4
        }
        1 => {
            r.skip(1)?; // delta_pic_order_always_zero_flag
            r.se()?; // offset_for_non_ref_pic
            r.se()?; // offset_for_top_to_bottom_field
            for _ in 0..r.ue()? {
                r.se()?; // offset_for_ref_frame
            }
        }
        _ => {}
    }
    r.ue()?; // max_num_ref_frames
    r.skip(1)?; // gaps_in_frame_num_value_allowed_flag
    let width_mbs = u64::from(r.ue()?) + 1;
    let height_map_units = u64::from(r.ue()?) + 1;
    let frame_mbs_only = r.flag()?;
    if !frame_mbs_only {
        r.skip(1)?; // mb_adaptive_frame_field_flag
    }
    r.skip(1)?; // direct_8x8_inference_flag
    let (mut left, mut right, mut top, mut bottom) = (0, 0, 0, 0);
    if r.flag()? {
        left = u64::from(r.ue()?);
        right = u64::from(r.ue()?);
        top = u64::from(r.ue()?);
        bottom = u64::from(r.ue()?);
    }

    // 7.4.2.1.1: the crop is counted in chroma samples, and in field pairs
    // for a stream that may code fields.
    let fields = if frame_mbs_only { 1 } else { 2 };
    let chroma_array_type = if separate_colour_plane {
        0
    } else {
        chroma_format_idc
    };
    let (crop_x, crop_y) = match chroma_array_type {
        0 => (1, fields),
        1 => (2, 2 * fields),
        2 => (2, fields),
        3 => (1, fields),
        _ => return None,
    };
    let width = (width_mbs * 16).checked_sub(crop_x * (left + right))?;
    let height = (fields * height_map_units * 16).checked_sub(crop_y * (top + bottom))?;
    let size = |n: u64| u32::try_from(n).ok().filter(|&n| n > 0);
    Some((size(width)?, size(height)?))
}

/// Skip a `scaling_list()` of `size` entries (7.3.2.1.1.1).
fn skip_scaling_list(r: &mut BitReader<'_>, size: usize) -> Option<()> {
    let mut last = 8i64;
    let mut next = 8i64;
    for _ in 0..size {
        if next != 0 {
            next = (last + i64::from(r.se()?)).rem_euclid(256);
        }
        if next != 0 {
            last = next;
        }
    }
    Some(())
}

/// `nal` with the emulation-prevention bytes taken out (`00 00 03` →
/// `00 00`), as much as `out` holds; the length written.
fn unescape(nal: &[u8], out: &mut [u8]) -> usize {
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
    written
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    /// Each SPS is ffmpeg/libx264's for a test clip of the size named,
    /// together covering what the size depends on: cropping in 4:2:0, 4:2:2
    /// and 4:4:4, a field-coded stream, a size of whole macroblocks, the
    /// Baseline and Main profiles (no chroma fields), and a scaling matrix.
    #[test]
    fn real_streams_state_their_size() {
        for (what, sps, size) in [
            (
                "high 1920x1080",
                "67640028acd940780227e5c044000003000400000300c83c60c658",
                (1920, 1080),
            ),
            (
                "main 2560x1440",
                "674d4032eca014005ad808800000030080000019078c18cb",
                (2560, 1440),
            ),
            (
                "baseline 320x240",
                "6742c00dd90141fb011000000300100000030320f142a480",
                (320, 240),
            ),
            (
                "high444 642x362",
                "67f4001e919b281485fc7cf808800000030080000019078b16cb",
                (642, 362),
            ),
            (
                "high422 638x358",
                "677a001ebcd940a02fea2f011000000300100000030320f162d960",
                (638, 358),
            ),
            (
                "interlaced 1920x1080",
                "67640028acd94078044fde0220000003002000000643e2c5b2c0",
                (1920, 1080),
            ),
            (
                "scaling matrix 1280x720",
                "6764001facd9405005bb011000000300100000030320f1831960",
                (1280, 720),
            ),
        ] {
            assert_eq!(sps_picture_size(&hex(sps)), Some(size), "{what}");
        }
    }

    #[test]
    fn what_is_not_a_whole_sps_has_no_size() {
        let sps = hex("67640028acd940780227e5c044000003000400000300c83c60c658");
        assert_eq!(sps_picture_size(&sps[..8]), None, "truncated");
        let mut pps = sps.clone();
        pps[0] = 0x68;
        assert_eq!(sps_picture_size(&pps), None, "a PPS");
        assert_eq!(sps_picture_size(&[]), None);
    }
}
