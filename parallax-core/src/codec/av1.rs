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
