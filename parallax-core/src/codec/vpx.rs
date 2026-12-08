//! Keyframe detection for VP8 and VP9 bitstreams.
//!
//! Pure byte arithmetic over the frame's uncompressed header, so it needs no
//! libvpx — a receiver must be able to ask "can a decoder start here?" without
//! linking a decoder. The Annex-B codecs get the same question answered by
//! [`annexb::is_entry_point`](super::annexb::is_entry_point); this is the VPx
//! half of the same job.

/// Whether a VP8 frame is a keyframe.
///
/// The frame tag's first byte carries `frame_type` in bit 0, inverted: `0`
/// means key frame (RFC 6386 §9.1). `None` for an empty frame — the caller
/// decides what to do with a payload that says nothing.
pub fn vp8_is_keyframe(data: &[u8]) -> Option<bool> {
    Some(data.first()? & 0x01 == 0)
}

/// Whether a VP9 frame is a keyframe.
///
/// Reads the uncompressed header's leading bits (VP9 bitstream spec §6.2):
///
/// ```text
/// frame_marker            f(2)   == 0b10
/// profile_low_bit         f(1)
/// profile_high_bit        f(1)
/// [profile == 3] reserved f(1)
/// show_existing_frame     f(1)
/// [show_existing_frame] frame_to_show_map_idx f(3), and the frame ends
/// frame_type              f(1)   0 = KEY_FRAME
/// ```
///
/// A `show_existing_frame` frame re-displays a reference and carries no coded
/// data at all, so it is never an entry point however the bit that follows it
/// would have read.
///
/// `None` when the bytes are not a VP9 frame header (empty, or a bad frame
/// marker) — absent is honest, and better than guessing "not a keyframe" for
/// something that was never VP9.
pub fn vp9_is_keyframe(data: &[u8]) -> Option<bool> {
    let b = *data.first()?;

    // frame_marker must be 0b10.
    if b >> 6 != 0b10 {
        return None;
    }

    let profile = ((b >> 4) & 0x01) << 1 | ((b >> 5) & 0x01);
    // Profile 3 spends one reserved bit before show_existing_frame.
    let show_existing_shift = if profile == 3 { 2 } else { 3 };
    if (b >> show_existing_shift) & 0x01 == 1 {
        return Some(false);
    }

    Some((b >> (show_existing_shift - 1)) & 0x01 == 0)
}

/// What a VP9 keyframe's uncompressed header says about its stream.
///
/// Only a keyframe carries this: the colour configuration and the frame size
/// are sent once and inherited by every frame until the next one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vp9KeyframeHeader {
    /// Profile 0–3: 0 is 8-bit 4:2:0, 1 other 8-bit subsamplings, 2 and 3
    /// their 10/12-bit counterparts.
    pub profile: u8,
    /// Bits per sample: 8, 10 or 12.
    pub bit_depth: u8,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
}

/// `frame_sync_code`, the three bytes after a keyframe's leading flags.
const VP9_SYNC_CODE: u32 = 0x49_83_42;
/// `color_space` value for sRGB, whose range and subsampling are implied.
const VP9_CS_RGB: u32 = 7;

impl Vp9KeyframeHeader {
    /// Read a keyframe's header. `None` for a frame that is not a keyframe,
    /// and for bytes that are not a VP9 frame.
    ///
    /// After the bits [`vp9_is_keyframe`] reads (VP9 bitstream spec §6.2):
    ///
    /// ```text
    /// show_frame              f(1)
    /// error_resilient_mode    f(1)
    /// frame_sync_code         f(24)  == 0x498342
    /// color_config():
    ///   [profile >= 2] ten_or_twelve_bit f(1)
    ///   color_space           f(3)
    ///   [color_space != RGB]  color_range f(1)
    ///                         [profile 1 or 3] subsampling_x f(1), subsampling_y f(1), reserved f(1)
    ///   [color_space == RGB]  [profile 1 or 3] reserved f(1)
    /// frame_size():
    ///   frame_width_minus_1   f(16)
    ///   frame_height_minus_1  f(16)
    /// ```
    pub fn parse(data: &[u8]) -> Option<Self> {
        use super::webcodecs::BitReader;

        if !vp9_is_keyframe(data)? {
            return None;
        }
        let mut r = BitReader::new(data);
        r.skip(2)?; // frame_marker
        let low = r.bits(1)?;
        let high = r.bits(1)?;
        let profile = (high << 1 | low) as u8;
        if profile == 3 {
            r.skip(1)?; // reserved_zero
        }
        r.skip(4)?; // show_existing_frame, frame_type, show_frame, error_resilient_mode
        if r.bits(24)? != VP9_SYNC_CODE {
            return None;
        }

        let bit_depth = if profile >= 2 {
            if r.flag()? { 12 } else { 10 }
        } else {
            8
        };
        let odd_profile = profile == 1 || profile == 3;
        if r.bits(3)? != VP9_CS_RGB {
            r.skip(1)?; // color_range
            if odd_profile {
                r.skip(3)?; // subsampling_x, subsampling_y, reserved_zero
            }
        } else if odd_profile {
            r.skip(1)?; // reserved_zero
        }

        Some(Self {
            profile,
            bit_depth,
            width: r.bits(16)? + 1,
            height: r.bits(16)? + 1,
        })
    }

    /// The smallest level whose picture size and dimensions hold this frame,
    /// as the two digits a codec string writes (`31` is level 3.1).
    ///
    /// VP9 does not carry a level in its bitstream — it is a property a
    /// container records — so this is a lower bound from the one thing the
    /// header does say. A stream at a high frame rate may properly be one
    /// level up; decoders do not hold a stream to the level it was named with.
    pub fn level(&self) -> u8 {
        // (level, MaxLumaPictureSize, MaxDimension) — VP9 levels, table 1.
        const LEVELS: [(u8, u64, u32); 11] = [
            (10, 36_864, 512),
            (11, 73_728, 768),
            (20, 122_880, 960),
            (21, 245_760, 1_344),
            (30, 552_960, 2_048),
            (31, 983_040, 2_752),
            (40, 2_228_224, 4_160),
            (50, 8_912_896, 8_384),
            (60, 35_651_584, 16_832),
            (61, 35_651_584, 16_832),
            (62, 35_651_584, 16_832),
        ];
        let area = u64::from(self.width) * u64::from(self.height);
        let side = self.width.max(self.height);
        LEVELS
            .iter()
            .find(|(_, max_area, max_side)| area <= *max_area && side <= *max_side)
            .map_or(62, |(level, _, _)| *level)
    }

    /// `vp09.PP.LL.DD`: profile, [level](Self::level), bit depth.
    pub fn codec_string(&self) -> String {
        format!(
            "vp09.{:02}.{:02}.{:02}",
            self.profile,
            self.level(),
            self.bit_depth
        )
    }
}

#[cfg(test)]
mod header_tests {
    use super::*;

    /// A keyframe header: profile, then colour config and size as given.
    fn keyframe(first: u8, rest: &[u8]) -> Vec<u8> {
        let mut out = vec![first, 0x49, 0x83, 0x42];
        out.extend_from_slice(rest);
        out
    }

    #[test]
    fn a_profile_0_keyframe_gives_its_size() {
        // marker 10, profile 0, not show_existing, key, show_frame, no ER.
        // Then color_space 0, range 0, width-1 = 1919, height-1 = 1079:
        // bits 000 0 | 0000 0111 0111 1111 | 0000 0100 0011 0111
        let h = Vp9KeyframeHeader::parse(&keyframe(0x82, &[0x00, 0x77, 0xf0, 0x43, 0x70])).unwrap();
        assert_eq!(
            h,
            Vp9KeyframeHeader {
                profile: 0,
                bit_depth: 8,
                width: 1920,
                height: 1080
            }
        );
        assert_eq!(h.codec_string(), "vp09.00.40.08");
    }

    #[test]
    fn a_profile_2_keyframe_reads_its_bit_depth_first() {
        // marker 10, profile_low 0, profile_high 1 → profile 2.
        // ten_or_twelve_bit 0 (10-bit), color_space 2, range 0, then 64x64:
        // bits 0 010 0 | 0000 0000 0011 1111 | 0000 0000 0011 1111
        let h = Vp9KeyframeHeader::parse(&keyframe(0x92, &[0x20, 0x01, 0xf8, 0x01, 0xf8])).unwrap();
        assert_eq!(
            h,
            Vp9KeyframeHeader {
                profile: 2,
                bit_depth: 10,
                width: 64,
                height: 64
            }
        );
        assert_eq!(h.codec_string(), "vp09.02.10.10");
    }

    #[test]
    fn what_is_not_a_keyframe_has_no_header_to_give() {
        // An inter frame.
        assert_eq!(Vp9KeyframeHeader::parse(&[0x86, 0x00, 0x40, 0x92]), None);
        // A keyframe's flags with the wrong sync code: not VP9.
        assert_eq!(
            Vp9KeyframeHeader::parse(&[0x82, 0x49, 0x83, 0x43, 0, 0, 0, 0, 0]),
            None
        );
        // Truncated inside the size.
        assert_eq!(
            Vp9KeyframeHeader::parse(&keyframe(0x82, &[0x00, 0x77])),
            None
        );
        assert_eq!(Vp9KeyframeHeader::parse(&[]), None);
    }

    #[test]
    fn the_level_follows_the_larger_of_area_and_side() {
        let at = |width, height| {
            Vp9KeyframeHeader {
                profile: 0,
                bit_depth: 8,
                width,
                height,
            }
            .level()
        };
        assert_eq!(at(64, 64), 10);
        assert_eq!(at(640, 360), 21);
        assert_eq!(at(1280, 720), 31);
        assert_eq!(at(1920, 1080), 40);
        assert_eq!(at(3840, 2160), 50);
        // Narrow but long: the area fits level 1, the side does not.
        assert_eq!(at(900, 16), 20);
        assert_eq!(at(20_000, 20_000), 62);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vp8_reads_the_inverted_frame_type_bit() {
        assert_eq!(vp8_is_keyframe(&[0x00]), Some(true));
        assert_eq!(vp8_is_keyframe(&[0x01]), Some(false));
        assert_eq!(vp8_is_keyframe(&[]), None);
    }

    /// Build a VP9 first byte from the fields this reads.
    fn vp9_byte(profile: u8, show_existing: bool, key: bool) -> u8 {
        let mut bits: Vec<u8> = vec![1, 0]; // frame_marker
        bits.push(profile & 0x01); // profile_low_bit
        bits.push((profile >> 1) & 0x01); // profile_high_bit
        if profile == 3 {
            bits.push(0); // reserved_zero
        }
        bits.push(show_existing as u8);
        if !show_existing {
            bits.push(!key as u8); // frame_type: 0 = KEY_FRAME
        }
        let mut byte = 0u8;
        for (i, bit) in bits.iter().take(8).enumerate() {
            byte |= bit << (7 - i);
        }
        byte
    }

    #[test]
    fn vp9_reads_the_frame_type_across_every_profile() {
        for profile in 0..4u8 {
            assert_eq!(
                vp9_is_keyframe(&[vp9_byte(profile, false, true)]),
                Some(true),
                "profile {profile} keyframe"
            );
            assert_eq!(
                vp9_is_keyframe(&[vp9_byte(profile, false, false)]),
                Some(false),
                "profile {profile} inter frame"
            );
        }
    }

    /// A re-displayed reference carries no coded data, so a decoder cannot
    /// start there whatever the following bit would have said.
    #[test]
    fn a_show_existing_frame_is_never_an_entry_point() {
        for profile in 0..4u8 {
            assert_eq!(
                vp9_is_keyframe(&[vp9_byte(profile, true, true)]),
                Some(false),
                "profile {profile}"
            );
        }
    }

    #[test]
    fn a_bad_frame_marker_is_absent_not_false() {
        // 0b00 / 0b01 / 0b11 in the top two bits are not VP9 frames.
        assert_eq!(vp9_is_keyframe(&[0b0000_0000]), None);
        assert_eq!(vp9_is_keyframe(&[0b0100_0000]), None);
        assert_eq!(vp9_is_keyframe(&[0b1100_0000]), None);
        assert_eq!(vp9_is_keyframe(&[]), None);
    }
}
