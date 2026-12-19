//! What an H.264 sequence parameter set says about the stream.
//!
//! A muxer that writes the picture size into its header needs it before the
//! first frame is decoded, and not every producer stamps it in `Metadata`:
//! an MPEG-TS stream carries no geometry of its own. The SPS that opens
//! every keyframe states it (ITU-T H.264 7.3.2.1.1). It may also say how
//! far the stream reorders its frames (E.1.1), which a muxer needs to give
//! decode times to a stream whose producer states none (Matroska input).

use super::webcodecs::BitReader;

/// NAL unit type of an H.264 sequence parameter set.
const NAL_SPS: u8 = 7;

/// The most bytes of an SPS read: a whole SPS, scaling lists and VUI
/// included, with room to spare.
const SPS_READ: usize = 1024;

/// `aspect_ratio_idc` of a sample aspect ratio written out in full (E.2.1).
const EXTENDED_SAR: u32 = 255;

/// The most frames a decoded picture buffer holds (`MaxDpbFrames`, A.3.1),
/// so the most a stream can reorder.
const MAX_DPB_FRAMES: u32 = 16;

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
    read_sps(sps, |r| read_to_vui(r)?.picture_size())
}

/// How many frames the stream may hold back before showing one, as its
/// SPS states it: `max_num_reorder_frames` from the VUI's bitstream
/// restriction (E.1.1). A decoder that holds that many frames shows them
/// in order, so it is the depth at which a muxer derives the decode times
/// of a stream that states none.
///
/// `sps` as [`sps_picture_size`] takes it. `None` when the SPS states
/// nothing — no VUI, or a VUI without a bitstream restriction, which is
/// legal and common outside x264 — and for one that cannot be read or
/// breaks the bounds E.2.1 sets (more than `max_dec_frame_buffering`, or a
/// buffer of more than the 16 frames a decoder holds).
///
/// ```
/// use parallax_core::codec::h264::sps_max_num_reorder_frames;
/// // x264 with two B-frames between references (the default).
/// let sps = [
///     0x67, 0x64, 0x00, 0x28, 0xac, 0xd9, 0x40, 0x78, 0x02, 0x27, 0xe5, 0xc0, 0x44, 0x00,
///     0x00, 0x03, 0x00, 0x04, 0x00, 0x00, 0x03, 0x00, 0xc8, 0x3c, 0x60, 0xc6, 0x58,
/// ];
/// assert_eq!(sps_max_num_reorder_frames(&sps), Some(2));
/// ```
pub fn sps_max_num_reorder_frames(sps: &[u8]) -> Option<u32> {
    read_sps(sps, |r| {
        read_to_vui(r)?;
        vui_max_num_reorder_frames(r)
    })
}

/// `read` over `sps`'s payload with its emulation-prevention bytes taken
/// out; `None` if `sps` is not an SPS.
fn read_sps<T>(sps: &[u8], read: impl FnOnce(&mut BitReader<'_>) -> Option<T>) -> Option<T> {
    if sps.first()? & 0x1f != NAL_SPS {
        return None;
    }
    let mut buf = [0u8; SPS_READ];
    let len = unescape(&sps[1..], &mut buf);
    read(&mut BitReader::new(&buf[..len]))
}

/// What the SPS says up to its frame cropping (7.3.2.1.1): what the picture
/// size is computed from.
struct Geometry {
    chroma_format_idc: u32,
    separate_colour_plane: bool,
    width_mbs: u64,
    height_map_units: u64,
    frame_mbs_only: bool,
    /// Left, right, top and bottom, in crop units.
    crop: [u64; 4],
}

impl Geometry {
    /// The cropped size in pixels; `None` if it is zero or cropped away.
    fn picture_size(&self) -> Option<(u32, u32)> {
        // 7.4.2.1.1: the crop is counted in chroma samples, and in field
        // pairs for a stream that may code fields.
        let fields = if self.frame_mbs_only { 1 } else { 2 };
        let chroma_array_type = if self.separate_colour_plane {
            0
        } else {
            self.chroma_format_idc
        };
        let (crop_x, crop_y) = match chroma_array_type {
            0 => (1, fields),
            1 => (2, 2 * fields),
            2 => (2, fields),
            3 => (1, fields),
            _ => return None,
        };
        let [left, right, top, bottom] = self.crop;
        let width = (self.width_mbs * 16).checked_sub(crop_x * (left + right))?;
        let height = (fields * self.height_map_units * 16).checked_sub(crop_y * (top + bottom))?;
        let size = |n: u64| u32::try_from(n).ok().filter(|&n| n > 0);
        Some((size(width)?, size(height)?))
    }
}

/// Read an SPS payload from its start through `frame_cropping`, leaving
/// `r` at `vui_parameters_present_flag`.
fn read_to_vui(r: &mut BitReader<'_>) -> Option<Geometry> {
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
                    skip_scaling_list(r, if i < 6 { 16 } else { 64 })?;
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
    let mut crop = [0; 4];
    if r.flag()? {
        for side in &mut crop {
            *side = u64::from(r.ue()?);
        }
    }
    Some(Geometry {
        chroma_format_idc,
        separate_colour_plane,
        width_mbs,
        height_map_units,
        frame_mbs_only,
        crop,
    })
}

/// `max_num_reorder_frames` from `vui_parameters()` (E.1.1), `r` standing
/// at `vui_parameters_present_flag`. See [`sps_max_num_reorder_frames`].
fn vui_max_num_reorder_frames(r: &mut BitReader<'_>) -> Option<u32> {
    if !r.flag()? {
        return None; // vui_parameters_present_flag
    }
    if r.flag()? && r.bits(8)? == EXTENDED_SAR {
        // aspect_ratio_info_present_flag, aspect_ratio_idc
        r.skip(32)?; // sar_width, sar_height
    }
    if r.flag()? {
        r.skip(1)?; // overscan_info_present_flag, overscan_appropriate_flag
    }
    if r.flag()? {
        // video_signal_type_present_flag
        r.skip(4)?; // video_format, video_full_range_flag
        if r.flag()? {
            r.skip(24)?; // colour_primaries, transfer_characteristics, matrix_coefficients
        }
    }
    if r.flag()? {
        // chroma_loc_info_present_flag
        r.ue()?; // chroma_sample_loc_type_top_field
        r.ue()?; // chroma_sample_loc_type_bottom_field
    }
    if r.flag()? {
        // timing_info_present_flag
        r.skip(65)?; // num_units_in_tick, time_scale, fixed_frame_rate_flag
    }
    let nal_hrd = r.flag()?;
    if nal_hrd {
        skip_hrd_parameters(r)?;
    }
    let vcl_hrd = r.flag()?;
    if vcl_hrd {
        skip_hrd_parameters(r)?;
    }
    if nal_hrd || vcl_hrd {
        r.skip(1)?; // low_delay_hrd_flag
    }
    r.skip(1)?; // pic_struct_present_flag
    if !r.flag()? {
        return None; // bitstream_restriction_flag
    }
    r.skip(1)?; // motion_vectors_over_pic_boundaries_flag
    r.ue()?; // max_bytes_per_pic_denom
    r.ue()?; // max_bits_per_mb_denom
    r.ue()?; // log2_max_mv_length_horizontal
    r.ue()?; // log2_max_mv_length_vertical
    let reorder = r.ue()?;
    let buffering = r.ue()?; // max_dec_frame_buffering
    (reorder <= buffering && buffering <= MAX_DPB_FRAMES).then_some(reorder)
}

/// Skip an `hrd_parameters()` (E.1.2).
fn skip_hrd_parameters(r: &mut BitReader<'_>) -> Option<()> {
    let cpb_cnt_minus1 = r.ue()?;
    if cpb_cnt_minus1 > 31 {
        return None;
    }
    r.skip(8)?; // bit_rate_scale, cpb_size_scale
    for _ in 0..=cpb_cnt_minus1 {
        r.ue()?; // bit_rate_value_minus1
        r.ue()?; // cpb_size_value_minus1
        r.skip(1)?; // cbr_flag
    }
    // initial_cpb_removal_delay_length_minus1, cpb_removal_delay_length_minus1,
    // dpb_output_delay_length_minus1, time_offset_length
    r.skip(20)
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

    /// What each SPS says about reordering, checked against ffmpeg's
    /// `trace_headers`: x264 with its default two B-frames, with none, and
    /// with three B-frames and no pyramid (one frame held back) behind a VUI
    /// that has every optional part before the restriction — an extended
    /// sample aspect ratio, overscan, a colour description, a chroma
    /// location, timing and NAL HRD parameters; openh264, which writes the
    /// restriction; and two SPS written for this test with no VUI, and with
    /// a VUI that has no restriction, which state nothing.
    #[test]
    fn real_streams_state_how_far_they_reorder() {
        for (what, sps, reorder, size) in [
            (
                "x264 -bf 2, b-pyramid",
                "67640028acd940780227e5c044000003000400000300c83c60c658",
                Some(2),
                (1920, 1080),
            ),
            (
                "x264 -bf 0",
                "6764000aacb2084d80880000030008000003019078913240",
                Some(0),
                (64, 64),
            ),
            (
                "x264 -bf 3, every VUI part",
                "6764000dacd10426ffc001c0016d4080806940000003004000000c9810007a10001e84a6c30078a14890",
                Some(1),
                (64, 64),
            ),
            (
                "openh264 baseline",
                "6742c0148c68424c0407844235",
                Some(0),
                (64, 64),
            ),
            ("no VUI", "6742c01eda0507e4", None, (320, 240)),
            (
                "a VUI without a bitstream restriction",
                "6742c01eda0507e8400000fa40003a9821",
                None,
                (320, 240),
            ),
        ] {
            let sps = hex(sps);
            assert_eq!(sps_max_num_reorder_frames(&sps), reorder, "{what}");
            assert_eq!(sps_picture_size(&sps), Some(size), "{what}");
        }
    }

    /// An SPS cut short inside its VUI still has a size, and says nothing
    /// about reordering; nor does what is not an SPS.
    #[test]
    fn a_truncated_vui_states_no_reordering() {
        let sps = hex("67640028acd940780227e5c044000003000400000300c83c60c658");
        assert_eq!(sps_picture_size(&sps[..14]), Some((1920, 1080)));
        assert_eq!(sps_max_num_reorder_frames(&sps[..14]), None);
        assert_eq!(sps_max_num_reorder_frames(&[0x67, 0x42, 0x00, 0x1f]), None);
        let mut pps = sps;
        pps[0] = 0x68;
        assert_eq!(sps_max_num_reorder_frames(&pps), None);
    }
}
