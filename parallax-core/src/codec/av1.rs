//! The AV1 codec configuration record (`av1C`, AV1-ISOBMFF §2.3.3).
//!
//! Matroska stores it as `V_AV1`'s CodecPrivate and MP4 in the `av1C` box;
//! both put the same four fixed bytes first, then the sequence header OBU.
//! Those four bytes are what a player needs before it decodes anything — the
//! bit depth above all, which decides whether frames can go to a sink that
//! takes 8-bit planes (#324). Always compiled, like [`super::annexb`]: the
//! demuxers read it with no codec feature on.

/// What an `av1C` record says about its stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Av1Config {
    /// `seq_profile`: 0 Main (4:2:0, 4:0:0), 1 High (4:4:4), 2 Professional.
    pub seq_profile: u8,
    /// `seq_level_idx[0]`.
    pub seq_level_idx_0: u8,
    /// `high_bitdepth`: 10 bits, or 12 with `twelve_bit` in profile 2.
    pub high_bitdepth: bool,
    /// `twelve_bit`.
    pub twelve_bit: bool,
    /// `mono_chrome`: luma only.
    pub monochrome: bool,
    /// `chroma_subsampling_x`.
    pub chroma_subsampling_x: bool,
    /// `chroma_subsampling_y`.
    pub chroma_subsampling_y: bool,
}

impl Av1Config {
    /// Read the record's fixed part. `None` for anything that is not
    /// version 1 of the record (`marker` set, `version` 1).
    pub fn parse(record: &[u8]) -> Option<Self> {
        let [marker_version, profile_level, flags, ..] = *record else {
            return None;
        };
        if marker_version != 0x81 {
            return None;
        }
        Some(Self {
            seq_profile: profile_level >> 5,
            seq_level_idx_0: profile_level & 0x1F,
            high_bitdepth: flags & 0x40 != 0,
            twelve_bit: flags & 0x20 != 0,
            monochrome: flags & 0x10 != 0,
            chroma_subsampling_x: flags & 0x08 != 0,
            chroma_subsampling_y: flags & 0x04 != 0,
        })
    }

    /// Bits per sample — `BitDepth` as the AV1 specification's
    /// `color_config()` derives it: 12 only in the Professional profile.
    pub fn bit_depth(&self) -> u8 {
        match (self.seq_profile, self.high_bitdepth, self.twelve_bit) {
            (2, true, true) => 12,
            (_, true, _) => 10,
            _ => 8,
        }
    }
}

/// What an AV1 sequence header OBU says about its stream — the part of it a
/// codec string is made of.
///
/// The in-band twin of [`Av1Config`]: a container hands over the `av1C`
/// record, a wire hands over temporal units, and a temporal unit that can
/// start a decoder carries the sequence header itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceHeader {
    /// `seq_profile`: 0 Main, 1 High, 2 Professional.
    pub seq_profile: u8,
    /// `seq_level_idx[0]`: 0 is level 2.0, 1 is 2.1, … 31 means "maximum".
    pub seq_level_idx_0: u8,
    /// `seq_tier[0]`: the High tier, where the level has one.
    pub high_tier: bool,
    /// Bits per sample: 8, 10 or 12.
    pub bit_depth: u8,
}

/// `obu_type` of a sequence header.
const OBU_SEQUENCE_HEADER: u8 = 1;

/// The OBUs of a temporal unit in the low-overhead format: `(obu_type, payload)`.
///
/// Stops at the first OBU that does not parse. An OBU without a size field
/// runs to the end of the unit and is the last one: the Matroska and ISO BMFF
/// mappings allow that for the last OBU of a sample, and a caller here hands
/// over a whole temporal unit.
fn obus(mut data: &[u8]) -> impl Iterator<Item = (u8, &[u8])> {
    std::iter::from_fn(move || {
        let header = *data.first()?;
        // forbidden(1) type(4) extension_flag(1) has_size_field(1) reserved(1)
        if header & 0x80 != 0 {
            return None;
        }
        let mut at = if header & 0x04 != 0 { 2 } else { 1 };
        if header & 0x02 == 0 {
            let payload = data.get(at..)?;
            data = &[];
            return Some(((header >> 3) & 0x0F, payload));
        }
        // leb128, at most eight bytes.
        let mut size = 0u64;
        let mut terminated = false;
        for i in 0..8 {
            let byte = *data.get(at)?;
            at += 1;
            size |= u64::from(byte & 0x7F) << (7 * i);
            if byte & 0x80 == 0 {
                terminated = true;
                break;
            }
        }
        // Eight bytes all asking for a ninth: not a size the format allows.
        if !terminated {
            return None;
        }
        let end = at.checked_add(usize::try_from(size).ok()?)?;
        let payload = data.get(at..end)?;
        data = &data[end..];
        Some(((header >> 3) & 0x0F, payload))
    })
}

impl SequenceHeader {
    /// The sequence header in a temporal unit, if it carries one.
    ///
    /// `None` for a temporal unit without one (a frame that is not a random
    /// access point) and for bytes that are not OBUs.
    pub fn find(temporal_unit: &[u8]) -> Option<Self> {
        obus(temporal_unit)
            .find(|(kind, _)| *kind == OBU_SEQUENCE_HEADER)
            .and_then(|(_, payload)| Self::parse(payload))
    }

    /// Read a sequence header OBU's payload (AV1 specification §5.5.1) as far
    /// as `color_config()`'s bit depth. Everything on the way is a field
    /// whose *length* has to be known to get there, and nothing else.
    pub fn parse(payload: &[u8]) -> Option<Self> {
        use super::webcodecs::BitReader;
        let mut r = BitReader::new(payload);

        let seq_profile = r.bits(3)? as u8;
        r.skip(1)?; // still_picture
        let reduced = r.flag()?;

        let mut seq_level_idx_0 = 0;
        let mut high_tier = false;
        if reduced {
            seq_level_idx_0 = r.bits(5)? as u8;
        } else {
            let mut buffer_delay_bits = None;
            if r.flag()? {
                // timing_info(): num_units_in_display_tick, time_scale
                r.skip(64)?;
                if r.flag()? {
                    // equal_picture_interval: num_ticks_per_picture_minus_1, uvlc()
                    let mut zeros = 0;
                    while !r.flag()? {
                        zeros += 1;
                    }
                    // uvlc(): 32 zeros or more is the largest value, and
                    // no value bits follow.
                    if zeros < 32 {
                        r.skip(zeros)?;
                    }
                }
                if r.flag()? {
                    // decoder_model_info()
                    buffer_delay_bits = Some(r.bits(5)? + 1);
                    r.skip(32 + 5 + 5)?;
                }
            }
            let display_delay = r.flag()?;
            let operating_points = r.bits(5)? + 1;
            for i in 0..operating_points {
                r.skip(12)?; // operating_point_idc
                let level = r.bits(5)? as u8;
                let tier = if level > 7 { r.flag()? } else { false };
                if i == 0 {
                    seq_level_idx_0 = level;
                    high_tier = tier;
                }
                if let Some(n) = buffer_delay_bits
                    && r.flag()?
                {
                    // operating_parameters_info(): two delays and a flag
                    r.skip(2 * n + 1)?;
                }
                if display_delay && r.flag()? {
                    r.skip(4)?;
                }
            }
        }

        let width_bits = r.bits(4)? + 1;
        let height_bits = r.bits(4)? + 1;
        r.skip(width_bits + height_bits)?; // max_frame_{width,height}_minus_1
        if !reduced && r.flag()? {
            r.skip(4 + 3)?; // frame id lengths
        }
        r.skip(3)?; // use_128x128_superblock, enable_filter_intra, enable_intra_edge_filter
        if !reduced {
            r.skip(4)?; // interintra, masked compound, warped motion, dual filter
            let order_hint = r.flag()?;
            if order_hint {
                r.skip(2)?; // enable_jnt_comp, enable_ref_frame_mvs
            }
            // seq_choose_screen_content_tools: chosen per frame, or forced here.
            let screen_content_tools = r.flag()? || r.flag()?;
            if screen_content_tools && !r.flag()? {
                r.skip(1)?; // seq_force_integer_mv
            }
            if order_hint {
                r.skip(3)?; // order_hint_bits_minus_1
            }
        }
        r.skip(3)?; // enable_superres, enable_cdef, enable_restoration

        // color_config()
        let high_bitdepth = r.flag()?;
        let twelve_bit = seq_profile == 2 && high_bitdepth && r.flag()?;
        let bit_depth = match (high_bitdepth, twelve_bit) {
            (true, true) => 12,
            (true, false) => 10,
            _ => 8,
        };

        Some(Self {
            seq_profile,
            seq_level_idx_0,
            high_tier,
            bit_depth,
        })
    }

    /// `av01.P.LLT.DD`: profile, level index and tier, bit depth.
    pub fn codec_string(&self) -> String {
        format!(
            "av01.{}.{:02}{}.{:02}",
            self.seq_profile,
            self.seq_level_idx_0,
            if self.high_tier { 'H' } else { 'M' },
            self.bit_depth
        )
    }
}

/// `obu_type` of a frame header, and of a frame (a header and its tile group).
const OBU_FRAME_HEADER: u8 = 3;
const OBU_FRAME: u8 = 6;

/// Whether an AV1 temporal unit can start a decoder.
///
/// It can if it carries a sequence header **and** its first frame is a shown
/// key frame. Either alone is not enough: a key frame without a sequence
/// header cannot start a decoder that has not seen the stream before, and a
/// sequence header may be repeated in any temporal unit — some encoders and
/// muxers put one in front of inter frames.
///
/// `None` for bytes that are not OBUs, and for a sequence header with no
/// frame header readable behind it: nothing here says which it is.
pub fn av1_is_entry_point(temporal_unit: &[u8]) -> Option<bool> {
    let mut any = false;
    // `reduced_still_picture_header` of the sequence header seen, if one was.
    let mut sequence: Option<bool> = None;
    for (kind, payload) in obus(temporal_unit) {
        any = true;
        match kind {
            // seq_profile(3) still_picture(1) reduced_still_picture_header(1)
            OBU_SEQUENCE_HEADER => sequence = Some(payload.first()? & 0x08 != 0),
            OBU_FRAME_HEADER | OBU_FRAME => {
                let Some(reduced) = sequence else {
                    return Some(false);
                };
                // A reduced still picture is a key frame and says nothing more.
                if reduced {
                    return Some(true);
                }
                // show_existing_frame(1) frame_type(2) show_frame(1)
                let bits = payload.first()? >> 4;
                let show_existing_frame = bits & 0b1000 != 0;
                let key_frame = bits & 0b0110 == 0;
                let show_frame = bits & 0b0001 != 0;
                return Some(!show_existing_frame && key_frame && show_frame);
            }
            _ => {}
        }
    }
    match sequence {
        Some(_) => None,
        None => any.then_some(false),
    }
}

#[cfg(test)]
mod entry_point_tests {
    use super::sequence_header_tests::fixture;
    use super::*;

    /// The key frame's sequence header, as an OBU of its own.
    fn sequence_header_obu(key: &[u8]) -> Vec<u8> {
        let (_, payload) = obus(key)
            .find(|(kind, _)| *kind == OBU_SEQUENCE_HEADER)
            .unwrap();
        assert!(payload.len() < 128, "one size byte");
        let mut obu = vec![(OBU_SEQUENCE_HEADER << 3) | 0x02, payload.len() as u8];
        obu.extend_from_slice(payload);
        obu
    }

    #[test]
    fn a_key_frame_with_its_sequence_header_is_one() {
        for name in ["av1_8_key.bin", "av1_10_key.bin"] {
            assert_eq!(av1_is_entry_point(&fixture(name)), Some(true), "{name}");
        }
        for name in ["av1_8_delta.bin", "av1_10_delta.bin"] {
            assert_eq!(av1_is_entry_point(&fixture(name)), Some(false), "{name}");
        }
    }

    /// The spec allows a sequence header in any temporal unit, and an inter
    /// frame behind one still cannot start a decoder.
    #[test]
    fn a_repeated_sequence_header_does_not_make_a_delta_frame_one() {
        let mut unit = sequence_header_obu(&fixture("av1_8_key.bin"));
        unit.extend_from_slice(&fixture("av1_8_delta.bin"));
        assert_eq!(av1_is_entry_point(&unit), Some(false));
    }

    #[test]
    fn a_sequence_header_alone_is_not_an_answer() {
        let unit = sequence_header_obu(&fixture("av1_8_key.bin"));
        assert_eq!(av1_is_entry_point(&unit), None);
        assert_eq!(av1_is_entry_point(&[]), None);
    }

    /// The last OBU of a container sample may leave its size out.
    #[test]
    fn a_last_obu_without_a_size_runs_to_the_end() {
        for (name, expected) in [("av1_8_key.bin", true), ("av1_8_delta.bin", false)] {
            let unit = fixture(name);
            // Rewrite the last OBU without its size field.
            let mut rest = &unit[..];
            let mut last = 0;
            while !rest.is_empty() {
                last = unit.len() - rest.len();
                let (_, payload) = obus(rest).next().unwrap();
                let end = payload.as_ptr() as usize + payload.len() - rest.as_ptr() as usize;
                rest = &rest[end..];
            }
            let (kind, payload) = obus(&unit[last..]).next().unwrap();
            assert!(
                kind == OBU_FRAME || kind == OBU_FRAME_HEADER,
                "{name}: {kind}"
            );
            let mut sizeless = unit[..last].to_vec();
            sizeless.push(unit[last] & !0x02);
            sizeless.extend_from_slice(payload);
            assert!(sizeless.len() < unit.len());
            assert_eq!(av1_is_entry_point(&sizeless), Some(expected), "{name}");
        }
        // Not OBUs: the forbidden bit, or nothing at all.
        assert_eq!(av1_is_entry_point(&[0xff, 0x00]), None);
    }

    #[test]
    fn a_size_that_never_ends_is_not_an_obu() {
        let mut unit = vec![(OBU_SEQUENCE_HEADER << 3) | 0x02];
        unit.extend_from_slice(&[0x80; 8]);
        unit.extend_from_slice(&[0; 16]);
        assert_eq!(obus(&unit).count(), 0);
    }
}

#[cfg(test)]
mod sequence_header_tests {
    use super::*;

    pub(super) fn fixture(name: &str) -> Vec<u8> {
        let path = format!(
            "{}/../tests/fixtures/codec/{name}",
            env!("CARGO_MANIFEST_DIR")
        );
        std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
    }

    #[test]
    fn the_stream_and_the_container_record_agree() {
        // `av1C` of tiny_av1_10bit.mkv, whose first temporal unit the fixture is.
        let record = Av1Config::parse(&[0x81, 0x00, 0x4c, 0x00]).unwrap();
        let header = SequenceHeader::find(&fixture("av1_10_key.bin")).expect("a sequence header");
        assert_eq!(header.seq_profile, record.seq_profile);
        assert_eq!(header.seq_level_idx_0, record.seq_level_idx_0);
        assert_eq!(header.bit_depth, record.bit_depth());
        assert_eq!(header.bit_depth, 10);

        // `av1C` of tiny_av1_opus.mp4.
        let record = Av1Config::parse(&[0x81, 0x00, 0x0c, 0x00]).unwrap();
        let header = SequenceHeader::find(&fixture("av1_8_key.bin")).expect("a sequence header");
        assert_eq!(header.seq_profile, record.seq_profile);
        assert_eq!(header.seq_level_idx_0, record.seq_level_idx_0);
        assert_eq!(header.bit_depth, 8);
    }

    #[test]
    fn a_delta_frame_carries_no_sequence_header() {
        assert_eq!(SequenceHeader::find(&fixture("av1_8_delta.bin")), None);
    }

    #[test]
    fn a_reduced_header_and_a_high_tier_are_read() {
        // seq_profile 2, still 1, reduced 1, level 9; then 1x1 size fields
        // (4+4 bits of zero, 1+1 bits), three tool flags, three more, then
        // high_bitdepth 1, twelve_bit 1.
        //   010 1 1 01001 | 0000 0000 | 0 0 | 000 | 000 | 1 1
        let reduced = [0b0101_1010, 0b0100_0000, 0b0000_0000, 0b0011_0000];
        let h = SequenceHeader::parse(&reduced).unwrap();
        assert_eq!((h.seq_profile, h.seq_level_idx_0, h.bit_depth), (2, 9, 12));
        assert_eq!(h.codec_string(), "av01.2.09M.12");

        let high = SequenceHeader {
            seq_profile: 0,
            seq_level_idx_0: 13,
            high_tier: true,
            bit_depth: 10,
        };
        assert_eq!(high.codec_string(), "av01.0.13H.10");
    }

    #[test]
    fn a_truncated_header_is_not_half_an_answer() {
        let key = fixture("av1_8_key.bin");
        let (_, payload) = obus(&key)
            .find(|(kind, _)| *kind == OBU_SEQUENCE_HEADER)
            .unwrap();
        assert!(SequenceHeader::parse(payload).is_some());
        assert_eq!(SequenceHeader::parse(&payload[..3]), None);
        // An OBU whose size runs past the buffer ends the walk.
        assert_eq!(SequenceHeader::find(&key[..6]), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bit_depth_is_read_from_the_fixed_part() {
        // Main profile, level 8 (4.0), 8-bit 4:2:0 — what most files are.
        let eight = Av1Config::parse(&[0x81, 0x08, 0x0C, 0x00]).unwrap();
        assert_eq!(eight.seq_profile, 0);
        assert_eq!(eight.seq_level_idx_0, 8);
        assert!(eight.chroma_subsampling_x && eight.chroma_subsampling_y);
        assert_eq!(eight.bit_depth(), 8);
        // The same with high_bitdepth: the 10-bit encodes #324 is about.
        assert_eq!(
            Av1Config::parse(&[0x81, 0x08, 0x4C, 0x00])
                .unwrap()
                .bit_depth(),
            10
        );
        // twelve_bit means something only in the Professional profile.
        assert_eq!(
            Av1Config::parse(&[0x81, 0x08, 0x6C, 0x00])
                .unwrap()
                .bit_depth(),
            10
        );
        assert_eq!(
            Av1Config::parse(&[0x81, 0x48, 0x6C, 0x00])
                .unwrap()
                .bit_depth(),
            12
        );
    }

    #[test]
    fn what_is_not_a_version_one_record_is_refused() {
        assert_eq!(Av1Config::parse(&[]), None);
        assert_eq!(Av1Config::parse(&[0x81, 0x08]), None);
        assert_eq!(Av1Config::parse(&[0x01, 0x08, 0x4C, 0x00]), None);
        assert_eq!(Av1Config::parse(&[0x82, 0x08, 0x4C, 0x00]), None);
    }
}
