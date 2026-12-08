//! MPEG-1/2 audio frame headers (layers I, II and III): finding, reading and
//! splitting frames (#323).
//!
//! The audio half of a transport stream's stream types 0x03/0x04, and what
//! Matroska stores under `A_MPEG/L1`, `/L2` and `/L3`. Every frame begins
//! with a four-byte header that says how long the frame is and what it
//! holds, so a run of frames can be cut without decoding any of them — which
//! a decoder taking one frame per call (symphonia's does) needs: a PES or a
//! Matroska block may hold several, or end inside one.
//!
//! Free-format streams (bitrate index 0) carry no frame length in the
//! header and are refused, as are the reserved version and layer codes.
//! MPEG 2.5 (the unofficial low-rate extension) is read.

/// MPEG audio version, from the header's two version bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MpaVersion {
    /// MPEG-1 (32, 44.1, 48 kHz).
    Mpeg1,
    /// MPEG-2 low sampling frequencies (16, 22.05, 24 kHz).
    Mpeg2,
    /// MPEG 2.5 (8, 11.025, 12 kHz).
    Mpeg25,
}

/// Which of the three layers a frame is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MpaLayer {
    /// Layer I: 384 samples a frame.
    Layer1,
    /// Layer II (MP2): 1152 samples a frame; broadcast transport streams.
    Layer2,
    /// Layer III (MP3).
    Layer3,
}

/// Length of a frame header (the optional CRC follows it, inside the frame).
pub const HEADER_LEN: usize = 4;

/// The longest frame a header can describe: MPEG 2.5 Layer II at
/// 160 kbit/s and 8 kHz, padded — `144 * 160000 / 8000 + 1`. Free format,
/// which has no length, is refused.
pub const MAX_FRAME_LEN: usize = 2881;

/// One parsed frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MpaHeader {
    /// MPEG version.
    pub version: MpaVersion,
    /// Layer.
    pub layer: MpaLayer,
    /// Sampling frequency, Hz.
    pub sample_rate: u32,
    /// Bitrate, bits per second.
    pub bitrate: u32,
    /// 1 for single-channel mode, else 2.
    pub channels: u32,
    /// The whole frame, header included, in bytes.
    pub frame_len: usize,
}

/// Kilobits per second by bitrate index (1..=14) for each version/layer.
const BITRATES_V1_L1: [u16; 14] = [
    32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448,
];
const BITRATES_V1_L2: [u16; 14] = [
    32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384,
];
const BITRATES_V1_L3: [u16; 14] = [
    32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
];
const BITRATES_V2_L1: [u16; 14] = [
    32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256,
];
const BITRATES_V2_L23: [u16; 14] = [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];

impl MpaHeader {
    /// Read the header at the start of `data`, if there is a valid one.
    pub fn parse(data: &[u8]) -> Option<Self> {
        let &[b0, b1, b2, b3, ..] = data else {
            return None;
        };
        // Eleven set bits of sync.
        if b0 != 0xFF || b1 & 0xE0 != 0xE0 {
            return None;
        }
        let version = match (b1 >> 3) & 0b11 {
            0b00 => MpaVersion::Mpeg25,
            0b10 => MpaVersion::Mpeg2,
            0b11 => MpaVersion::Mpeg1,
            _ => return None,
        };
        let layer = match (b1 >> 1) & 0b11 {
            0b01 => MpaLayer::Layer3,
            0b10 => MpaLayer::Layer2,
            0b11 => MpaLayer::Layer1,
            _ => return None,
        };
        let index = usize::from(b2 >> 4);
        // 0 is free format (no length in the header), 15 is invalid.
        if index == 0 || index == 15 {
            return None;
        }
        let table = match (version, layer) {
            (MpaVersion::Mpeg1, MpaLayer::Layer1) => &BITRATES_V1_L1,
            (MpaVersion::Mpeg1, MpaLayer::Layer2) => &BITRATES_V1_L2,
            (MpaVersion::Mpeg1, MpaLayer::Layer3) => &BITRATES_V1_L3,
            (_, MpaLayer::Layer1) => &BITRATES_V2_L1,
            _ => &BITRATES_V2_L23,
        };
        let bitrate = u32::from(table[index - 1]) * 1000;
        let base = match (b2 >> 2) & 0b11 {
            0 => 44_100,
            1 => 48_000,
            2 => 32_000,
            _ => return None,
        };
        let sample_rate = match version {
            MpaVersion::Mpeg1 => base,
            MpaVersion::Mpeg2 => base / 2,
            MpaVersion::Mpeg25 => base / 4,
        };
        let padding = u32::from((b2 >> 1) & 1);
        let channels = if b3 >> 6 == 0b11 { 1 } else { 2 };
        let frame_len = match layer {
            MpaLayer::Layer1 => (12 * bitrate / sample_rate + padding) * 4,
            MpaLayer::Layer2 => 144 * bitrate / sample_rate + padding,
            MpaLayer::Layer3 if version == MpaVersion::Mpeg1 => {
                144 * bitrate / sample_rate + padding
            }
            MpaLayer::Layer3 => 72 * bitrate / sample_rate + padding,
        } as usize;
        Some(Self {
            version,
            layer,
            sample_rate,
            bitrate,
            channels,
            frame_len,
        })
    }

    /// Samples per channel in the frame.
    pub fn samples(&self) -> u32 {
        match (self.layer, self.version) {
            (MpaLayer::Layer1, _) => 384,
            (MpaLayer::Layer2, _) | (MpaLayer::Layer3, MpaVersion::Mpeg1) => 1152,
            (MpaLayer::Layer3, _) => 576,
        }
    }

    /// Whether `other` decodes with the same decoder configuration: same
    /// layer, rate and channel count.
    pub fn same_stream(&self, other: &Self) -> bool {
        self.layer == other.layer
            && self.sample_rate == other.sample_rate
            && self.channels == other.channels
    }
}

/// One frame inside a larger byte run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MpaFrame<'a> {
    /// The parsed header.
    pub header: MpaHeader,
    /// The whole frame, header included.
    pub data: &'a [u8],
}

/// Walk the frames in `data`.
///
/// Yields each *complete* frame in order, and stops at the first byte that
/// does not begin one — a frame cut by the end of `data`, or lost sync;
/// [`remainder`](MpaFrames::remainder) is everything from there on.
pub fn frames(data: &[u8]) -> MpaFrames<'_> {
    MpaFrames { rest: data }
}

/// Iterator returned by [`frames`].
#[derive(Debug, Clone)]
pub struct MpaFrames<'a> {
    rest: &'a [u8],
}

impl<'a> MpaFrames<'a> {
    /// The bytes not yet yielded: empty when `data` ended on a frame boundary.
    pub fn remainder(&self) -> &'a [u8] {
        self.rest
    }
}

impl<'a> Iterator for MpaFrames<'a> {
    type Item = MpaFrame<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let header = MpaHeader::parse(self.rest)?;
        if self.rest.len() < header.frame_len {
            return None;
        }
        let (data, rest) = self.rest.split_at(header.frame_len);
        self.rest = rest;
        Some(MpaFrame { header, data })
    }
}

/// Offset of the first plausible frame header in `data`.
///
/// Eleven set bits turn up in compressed audio by chance, and an ID3 tag or
/// a cut can come first. A candidate is taken only when its header parses
/// and the frame it describes is followed by another header of the same
/// stream — or reaches the end of `data`, where nothing can say otherwise.
pub fn find_sync(data: &[u8]) -> Option<usize> {
    (0..data.len().saturating_sub(HEADER_LEN - 1)).find(|&at| {
        let Some(header) = MpaHeader::parse(&data[at..]) else {
            return false;
        };
        match data.get(at + header.frame_len..) {
            None | Some([]) => true,
            Some(next) if next.len() < HEADER_LEN => next[0] == 0xFF,
            Some(next) => MpaHeader::parse(next).is_some_and(|n| n.same_stream(&header)),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A header for MPEG-1 Layer III, 128 kbit/s, 44.1 kHz, stereo.
    const MP3_128K: [u8; 4] = [0xFF, 0xFB, 0x90, 0x00];

    #[test]
    fn a_layer_three_header_names_its_frame() {
        let h = MpaHeader::parse(&MP3_128K).unwrap();
        assert_eq!(h.version, MpaVersion::Mpeg1);
        assert_eq!(h.layer, MpaLayer::Layer3);
        assert_eq!((h.sample_rate, h.bitrate, h.channels), (44_100, 128_000, 2));
        // 144 * 128000 / 44100 = 417.96…
        assert_eq!(h.frame_len, 417);
        assert_eq!(h.samples(), 1152);
        let padded = MpaHeader::parse(&[0xFF, 0xFB, 0x92, 0x00]).unwrap();
        assert_eq!(padded.frame_len, 418);
    }

    #[test]
    fn every_layer_and_version_has_its_own_arithmetic() {
        // MPEG-1 Layer II, 192 kbit/s, 48 kHz, mono (channel mode 11).
        let mp2 = MpaHeader::parse(&[0xFF, 0xFD, 0xA4, 0xC0]).unwrap();
        assert_eq!(mp2.layer, MpaLayer::Layer2);
        assert_eq!(
            (mp2.sample_rate, mp2.bitrate, mp2.channels),
            (48_000, 192_000, 1)
        );
        assert_eq!(mp2.frame_len, 576);
        // MPEG-1 Layer I, 384 kbit/s, 32 kHz: (12 * 384000 / 32000) * 4.
        let mp1 = MpaHeader::parse(&[0xFF, 0xFF, 0xC8, 0x00]).unwrap();
        assert_eq!(mp1.layer, MpaLayer::Layer1);
        assert_eq!((mp1.frame_len, mp1.samples()), (576, 384));
        // MPEG-2 Layer III, 64 kbit/s, 22.05 kHz: 72 * 64000 / 22050.
        let lsf = MpaHeader::parse(&[0xFF, 0xF3, 0x80, 0x00]).unwrap();
        assert_eq!(lsf.version, MpaVersion::Mpeg2);
        assert_eq!(
            (lsf.sample_rate, lsf.frame_len, lsf.samples()),
            (22_050, 208, 576)
        );
        // MPEG 2.5 Layer III, 8 kbit/s, 8 kHz.
        let low = MpaHeader::parse(&[0xFF, 0xE3, 0x18, 0x00]).unwrap();
        assert_eq!(low.version, MpaVersion::Mpeg25);
        assert_eq!((low.sample_rate, low.frame_len), (8_000, 72));
    }

    /// Every header the parser takes, and the longest frame among them.
    #[test]
    fn no_header_describes_a_frame_longer_than_the_bound() {
        let longest = (0xE0..=0xFFu8)
            .flat_map(|b1| (0..=0xFFu8).map(move |b2| [0xFF, b1, b2, 0x00]))
            .filter_map(|bytes| MpaHeader::parse(&bytes))
            .max_by_key(|h| h.frame_len)
            .unwrap();
        assert_eq!(longest.frame_len, MAX_FRAME_LEN);
        assert_eq!(
            (
                longest.version,
                longest.layer,
                longest.bitrate,
                longest.sample_rate
            ),
            (MpaVersion::Mpeg25, MpaLayer::Layer2, 160_000, 8_000)
        );
    }

    #[test]
    fn what_is_not_a_header_is_refused() {
        assert!(MpaHeader::parse(&[0xFF, 0xFB, 0x90]).is_none(), "short");
        assert!(
            MpaHeader::parse(&[0xFE, 0xFB, 0x90, 0x00]).is_none(),
            "sync"
        );
        assert!(
            MpaHeader::parse(&[0xFF, 0xEB, 0x90, 0x00]).is_none(),
            "version 01"
        );
        assert!(
            MpaHeader::parse(&[0xFF, 0xF9, 0x90, 0x00]).is_none(),
            "layer 00"
        );
        assert!(
            MpaHeader::parse(&[0xFF, 0xFB, 0x00, 0x00]).is_none(),
            "free format"
        );
        assert!(
            MpaHeader::parse(&[0xFF, 0xFB, 0xF0, 0x00]).is_none(),
            "bitrate 15"
        );
        assert!(
            MpaHeader::parse(&[0xFF, 0xFB, 0x9C, 0x00]).is_none(),
            "rate 11"
        );
    }

    fn frame(header: [u8; 4]) -> Vec<u8> {
        let len = MpaHeader::parse(&header).unwrap().frame_len;
        let mut frame = header.to_vec();
        frame.resize(len, 0x55);
        frame
    }

    #[test]
    fn a_run_is_cut_into_frames_and_a_cut_one_is_left_over() {
        let run = [frame(MP3_128K), frame(MP3_128K), frame(MP3_128K)].concat();
        let cut = &run[..run.len() - 100];
        let mut it = frames(cut);
        assert_eq!(it.by_ref().count(), 2);
        assert_eq!(it.remainder().len(), 417 - 100);
        assert_eq!(it.remainder()[..4], MP3_128K);
    }

    #[test]
    fn sync_is_found_past_noise_and_confirmed_by_the_next_frame() {
        // A false sync in the noise: a header whose frame is not followed
        // by another.
        let mut data = vec![0x00, 0x11, 0xFF, 0xFB, 0x90, 0x00, 0x22];
        let start = data.len();
        data.extend(frame(MP3_128K));
        data.extend(frame(MP3_128K));
        assert_eq!(find_sync(&data), Some(start));
        assert_eq!(find_sync(&[0x00; 64]), None);
    }
}
