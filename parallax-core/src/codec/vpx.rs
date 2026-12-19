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

/// The frames of a VP9 chunk: those of a superframe in order, or the chunk
/// itself when it has no superframe index (VP9 bitstream spec, Annex B).
///
/// A superframe ends in an index: a marker byte `0b110mmfff` (`mm` + 1
/// bytes per size, `fff` + 1 frames), the frame sizes little-endian, and
/// the marker again. An index that does not add up (the marker absent at
/// its start, sizes past the frames) is not one, and the chunk is one
/// frame.
///
/// An index entry of size zero names no bytes, and is skipped (#699):
/// every frame this yields has at least one byte, as an empty chunk with
/// no index yields nothing.
pub fn vp9_frames(chunk: &[u8]) -> Vp9Frames<'_> {
    match superframe_index(chunk) {
        Some((frames, sizes, size_bytes)) => Vp9Frames {
            rest: frames,
            sizes,
            size_bytes,
        },
        None => Vp9Frames {
            rest: chunk,
            sizes: &[],
            size_bytes: 0,
        },
    }
}

/// The frames of a VP9 chunk; see [`vp9_frames`].
#[derive(Debug, Clone)]
pub struct Vp9Frames<'a> {
    /// What is left of the frames.
    rest: &'a [u8],
    /// The sizes still to read, `size_bytes` each; empty for a chunk with
    /// no index, which is one frame (`size_bytes == 0`).
    sizes: &'a [u8],
    size_bytes: usize,
}

impl<'a> Iterator for Vp9Frames<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<&'a [u8]> {
        if self.size_bytes == 0 {
            // No index: the chunk once, if there is anything to it.
            return (!self.rest.is_empty()).then(|| std::mem::take(&mut self.rest));
        }
        loop {
            let (size, sizes) = self.sizes.split_at_checked(self.size_bytes)?;
            self.sizes = sizes;
            let (frame, rest) = self.rest.split_at_checked(little_endian(size))?;
            self.rest = rest;
            // A zero-size entry is no frame.
            if !frame.is_empty() {
                return Some(frame);
            }
        }
    }
}

/// A superframe's frames, its sizes and the bytes per size; `None` when the
/// chunk carries no valid index.
fn superframe_index(chunk: &[u8]) -> Option<(&[u8], &[u8], usize)> {
    let &marker = chunk.last()?;
    if marker & 0xe0 != 0xc0 {
        return None;
    }
    let count = usize::from(marker & 0x07) + 1;
    let size_bytes = usize::from((marker >> 3) & 0x03) + 1;
    let start = chunk.len().checked_sub(2 + size_bytes * count)?;
    if chunk[start] != marker {
        return None;
    }
    let sizes = &chunk[start + 1..chunk.len() - 1];
    let total = sizes
        .chunks_exact(size_bytes)
        .try_fold(0usize, |sum, size| sum.checked_add(little_endian(size)))?;
    (total <= start).then(|| (&chunk[..start], sizes, size_bytes))
}

/// An unsigned little-endian number of up to four bytes.
fn little_endian(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .rev()
        .fold(0usize, |n, &b| (n << 8) | usize::from(b))
}

/// What a VP9 keyframe's uncompressed header says about its stream, or an
/// intra-only frame's (#665).
///
/// Only those two carry this: the colour configuration is sent with them
/// and inherited by every inter frame until the next one. An intra-only
/// frame in profile 0 sends none, being 8-bit 4:2:0 by definition, and
/// reads as that.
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

/// `frame_sync_code`, the three bytes after the leading flags of a keyframe
/// or an intra-only frame.
const VP9_SYNC_CODE: u32 = 0x49_83_42;
/// `color_space` value for sRGB, whose range and subsampling are implied.
const VP9_CS_RGB: u32 = 7;

impl Vp9KeyframeHeader {
    /// Read the header of a keyframe or an intra-only frame. `None` for any
    /// other frame (an inter frame, a show-existing one), and for bytes that
    /// are not a VP9 frame.
    ///
    /// After the bits [`vp9_is_keyframe`] reads (VP9 bitstream spec §6.2):
    ///
    /// ```text
    /// show_frame              f(1)
    /// error_resilient_mode    f(1)
    /// [not a keyframe]
    ///   [!show_frame] intra_only f(1)  0, or not coded: an inter frame
    ///   [!error_resilient_mode] reset_frame_context f(2)
    /// frame_sync_code         f(24)  == 0x498342
    /// color_config(), absent from a profile 0 intra-only frame:
    ///   [profile >= 2] ten_or_twelve_bit f(1)
    ///   color_space           f(3)
    ///   [color_space != RGB]  color_range f(1)
    ///                         [profile 1 or 3] subsampling_x f(1), subsampling_y f(1), reserved f(1)
    ///   [color_space == RGB]  [profile 1 or 3] reserved f(1)
    /// [intra-only] refresh_frame_flags f(8)
    /// frame_size():
    ///   frame_width_minus_1   f(16)
    ///   frame_height_minus_1  f(16)
    /// ```
    pub fn parse(data: &[u8]) -> Option<Self> {
        Self::parse_frame(data)
    }

    /// The header in a chunk, which may be a superframe (#614): that of the
    /// first of its frames to state one, a keyframe or an intra-only frame
    /// (#665). [`parse`](Self::parse) reads one frame, and a superframe's
    /// first frame need not be the one.
    ///
    /// What a container block or a decoder's access unit holds is a chunk,
    /// so this is what reads one; the AV1 twin is `SequenceHeader::find`.
    pub fn find(chunk: &[u8]) -> Option<Self> {
        vp9_frames(chunk).find_map(Self::parse_frame)
    }

    fn parse_frame(data: &[u8]) -> Option<Self> {
        use super::webcodecs::BitReader;

        let mut r = BitReader::new(data);
        if r.bits(2)? != 0b10 {
            return None; // frame_marker: not a VP9 frame
        }
        let low = r.bits(1)?;
        let high = r.bits(1)?;
        let profile = (high << 1 | low) as u8;
        if profile == 3 {
            r.skip(1)?; // reserved_zero
        }
        if r.flag()? {
            return None; // show_existing_frame: it has no header to give
        }
        let key = !r.flag()?; // frame_type: 0 = KEY_FRAME
        let show_frame = r.flag()?;
        let error_resilient = r.flag()?;
        if !key {
            // intra_only is coded for a hidden frame alone: a shown frame
            // that is not a keyframe is an inter frame.
            if show_frame || !r.flag()? {
                return None;
            }
            if !error_resilient {
                r.skip(2)?; // reset_frame_context
            }
        }
        if r.bits(24)? != VP9_SYNC_CODE {
            return None;
        }

        // color_config(), which a profile 0 intra-only frame goes without:
        // it is 8-bit 4:2:0 by definition.
        let bit_depth = if profile >= 2 {
            if r.flag()? { 12 } else { 10 }
        } else {
            8
        };
        if key || profile > 0 {
            let odd_profile = profile == 1 || profile == 3;
            if r.bits(3)? != VP9_CS_RGB {
                r.skip(1)?; // color_range
                if odd_profile {
                    r.skip(3)?; // subsampling_x, subsampling_y, reserved_zero
                }
            } else if odd_profile {
                r.skip(1)?; // reserved_zero
            }
        }
        if !key {
            r.skip(8)?; // refresh_frame_flags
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

    /// `frames` as a superframe with `size_bytes` bytes per size.
    fn superframe(frames: &[&[u8]], size_bytes: usize) -> Vec<u8> {
        let marker = 0xc0 | ((size_bytes as u8 - 1) << 3) | (frames.len() as u8 - 1);
        let mut out: Vec<u8> = frames.concat();
        out.push(marker);
        for frame in frames {
            out.extend_from_slice(&frame.len().to_le_bytes()[..size_bytes]);
        }
        out.push(marker);
        out
    }

    /// A superframe is walked to its keyframe (#614). Only the first frame
    /// was read, so a keyframe that changed the depth after a hidden frame
    /// went unseen, and a VA-API pool was allocated at the old depth.
    #[test]
    fn the_keyframe_of_a_superframe_is_found_wherever_it_is() {
        // A hidden non-key frame (marker 10, profile 0, inter, show_frame
        // 0), then a 10-bit profile 2 keyframe of 64x64
        // (`a_profile_2_keyframe_reads_its_bit_depth_first`).
        let inter: &[u8] = &[0x84, 0x00, 0x40, 0x92];
        let key = keyframe(0x92, &[0x20, 0x01, 0xf8, 0x01, 0xf8]);
        for size_bytes in 1..=4 {
            let chunk = superframe(&[inter, &key], size_bytes);
            let frames: Vec<&[u8]> = vp9_frames(&chunk).collect();
            assert_eq!(frames, [inter, &key[..]], "{size_bytes} bytes a size");
            let header = Vp9KeyframeHeader::find(&chunk).expect("the keyframe");
            assert_eq!(Some(header), Vp9KeyframeHeader::parse(&key));
            assert_eq!(header.bit_depth, 10);
        }
        // A chunk with no index is one frame.
        assert_eq!(vp9_frames(&key).count(), 1);
        assert_eq!(
            Vp9KeyframeHeader::find(&key),
            Vp9KeyframeHeader::parse(&key)
        );
        // An index that does not add up is not one: sizes past the frames.
        let mut bad = superframe(&[inter, &key], 1);
        let n = bad.len();
        bad[n - 2] = 0xff;
        assert_eq!(vp9_frames(&bad).count(), 1);
        assert_eq!(vp9_frames(&[]).count(), 0);
        // The marker must open the index too (before review).
        let mut unopened = superframe(&[inter, &key], 1);
        let n = unopened.len();
        unopened[n - 4] ^= 0x01;
        assert_eq!(vp9_frames(&unopened).collect::<Vec<_>>(), [&unopened[..]]);
        // A frame whose last byte looks like a marker is still one frame.
        let mut tail = key.clone();
        tail.push(0xc0);
        assert_eq!(vp9_frames(&tail).collect::<Vec<_>>(), [&tail[..]]);
    }

    /// A superframe index entry of size zero holds no frame, and is skipped
    /// (#699). It was yielded as an empty frame, which a caller reading the
    /// frame's first byte would panic on.
    #[test]
    fn a_zero_size_superframe_entry_is_no_frame() {
        let inter: &[u8] = &[0x84, 0x00, 0x40, 0x92];
        let key = keyframe(0x92, &[0x20, 0x01, 0xf8, 0x01, 0xf8]);
        let (key, empty): (&[u8], &[u8]) = (&key, &[]);
        for size_bytes in 1..=4 {
            for frames in [
                [empty, inter, key],
                [inter, empty, key],
                [inter, key, empty],
            ] {
                let chunk = superframe(&frames, size_bytes);
                assert_eq!(
                    vp9_frames(&chunk).collect::<Vec<_>>(),
                    [inter, key],
                    "{size_bytes} bytes a size, {frames:02x?}"
                );
                assert_eq!(
                    Vp9KeyframeHeader::find(&chunk),
                    Vp9KeyframeHeader::parse(key)
                );
            }
        }
        // An index of nothing but empty entries holds no frame at all.
        assert_eq!(vp9_frames(&superframe(&[&[]], 1)).count(), 0);
        assert_eq!(vp9_frames(&superframe(&[&[], &[]], 2)).count(), 0);
    }

    /// `fields` as `(value, width)` pairs, most significant bit first, the
    /// last byte padded with zeros.
    fn bits(fields: &[(u32, u32)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut at = 0;
        for &(value, width) in fields {
            for i in (0..width).rev() {
                if at % 8 == 0 {
                    out.push(0);
                }
                let bit = ((value >> i) & 1) as u8;
                *out.last_mut().unwrap() |= bit << (7 - at % 8);
                at += 1;
            }
        }
        out
    }

    /// A hidden intra-only frame's header: `profile`, error-resilient or
    /// not, `color` as the colour config's fields (profile 0 has none),
    /// refresh flags 0xff and the size.
    fn intra_only(
        profile: u32,
        error_resilient: bool,
        color: &[(u32, u32)],
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let mut fields = vec![(0b10, 2), (profile & 1, 1), (profile >> 1, 1)];
        if profile == 3 {
            fields.push((0, 1)); // reserved_zero
        }
        fields.extend([
            (0, 1),                          // show_existing_frame
            (1, 1),                          // frame_type: not a keyframe
            (0, 1),                          // show_frame
            (u32::from(error_resilient), 1), // error_resilient_mode
            (1, 1),                          // intra_only
        ]);
        if !error_resilient {
            fields.push((0, 2)); // reset_frame_context
        }
        fields.push((VP9_SYNC_CODE, 24));
        fields.extend_from_slice(color);
        fields.extend([(0xff, 8), (width - 1, 16), (height - 1, 16)]);
        bits(&fields)
    }

    /// An intra-only frame states the stream's depth as a keyframe does
    /// (#665): in profiles 1 to 3 it carries the sync code and a colour
    /// config, and in profile 0 it is 8-bit 4:2:0 by definition. Only
    /// keyframes were read, so a 10-bit stream that opened at one left
    /// `VaapiDecoder` allocating 8-bit frames for it.
    #[test]
    fn an_intra_only_frame_states_its_depth() {
        let header = |profile, bit_depth| {
            Some(Vp9KeyframeHeader {
                profile,
                bit_depth,
                width: 352,
                height: 288,
            })
        };
        // ten_or_twelve_bit 0, color_space BT.709, studio range.
        let ten_bit_709 = [(0, 1), (2, 3), (0, 1)];
        let ten_bit = intra_only(2, false, &ten_bit_709, 352, 288);
        // The issue's example: profile 2, 10-bit.
        assert_eq!(ten_bit[..5], [0x94, 0x89, 0x30, 0x68, 0x44]);
        assert_eq!(Vp9KeyframeHeader::parse(&ten_bit), header(2, 10));
        // Error-resilient: no reset_frame_context.
        let resilient = intra_only(2, true, &ten_bit_709, 352, 288);
        assert_eq!(resilient[0], 0x95);
        assert_eq!(Vp9KeyframeHeader::parse(&resilient), header(2, 10));
        // Profile 0 has no colour config: the refresh flags follow the sync
        // code.
        let profile_0 = intra_only(0, false, &[], 352, 288);
        assert_eq!(Vp9KeyframeHeader::parse(&profile_0), header(0, 8));
        // Profile 1: subsampling and a reserved bit after the range.
        let profile_1 = intra_only(
            1,
            false,
            &[(1, 3), (0, 1), (1, 1), (0, 1), (0, 1)],
            352,
            288,
        );
        assert_eq!(Vp9KeyframeHeader::parse(&profile_1), header(1, 8));
        // Profile 3, 12-bit sRGB: a reserved bit after the colour space.
        let profile_3 = intra_only(3, false, &[(1, 1), (VP9_CS_RGB, 3), (0, 1)], 352, 288);
        assert_eq!(Vp9KeyframeHeader::parse(&profile_3), header(3, 12));
        // Behind a hidden inter frame in a superframe.
        let inter: &[u8] = &[0x84, 0x00, 0x40, 0x92];
        let chunk = superframe(&[inter, &ten_bit], 1);
        assert_eq!(Vp9KeyframeHeader::find(&chunk), header(2, 10));
        // Truncated inside the refresh flags (which start at bit 38 of the
        // error-resilient frame), and inside the size.
        assert_eq!(Vp9KeyframeHeader::parse(&resilient[..5]), None);
        assert_eq!(
            Vp9KeyframeHeader::parse(&ten_bit[..ten_bit.len() - 1]),
            None
        );
        // A wrong sync code: not VP9.
        let mut unsynced = ten_bit.clone();
        unsynced[2] ^= 0x01;
        assert_eq!(Vp9KeyframeHeader::parse(&unsynced), None);
        // The same bits with intra_only 0 are an inter frame, though the
        // sync code follows where an intra-only frame's would.
        let mut inter_bits = ten_bit.clone();
        inter_bits[1] &= 0x7f;
        assert_eq!(Vp9KeyframeHeader::parse(&inter_bits), None);
        // And so are they with show_frame 1: intra_only is not coded then,
        // and the bit where it would be says nothing.
        let mut shown = ten_bit.clone();
        shown[0] |= 0x02;
        assert_eq!(Vp9KeyframeHeader::parse(&shown), None);
    }

    /// A superframe as libvpx writes one (`tests/fixtures/codec/make.sh`):
    /// a hidden alt-ref, then the frame shown, sizes two bytes each.
    #[test]
    fn a_libvpx_superframe_is_split_into_its_frames() {
        let path = format!(
            "{}/../tests/fixtures/codec/vp9_superframe.bin",
            env!("CARGO_MANIFEST_DIR")
        );
        let chunk = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let frames: Vec<&[u8]> = vp9_frames(&chunk).collect();
        assert_eq!(frames.len(), 2);
        // The index: marker, two sizes of two bytes, marker.
        assert_eq!(frames[0].len() + frames[1].len() + 6, chunk.len());
        assert_eq!(frames[0].as_ptr(), chunk.as_ptr());
        let show_frame = |frame: &[u8]| frame[0] & 0x02 != 0;
        assert!(!show_frame(frames[0]), "the alt-ref is hidden");
        assert!(show_frame(frames[1]));
        // Neither is a keyframe.
        assert_eq!(Vp9KeyframeHeader::find(&chunk), None);
    }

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
        // A hidden inter frame: intra_only 0.
        assert_eq!(Vp9KeyframeHeader::parse(&[0x84, 0x00, 0x40, 0x92]), None);
        // A show-existing frame, whatever follows.
        assert_eq!(
            Vp9KeyframeHeader::parse(&[0x88, 0x49, 0x83, 0x42, 0, 0, 0, 0, 0]),
            None
        );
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
