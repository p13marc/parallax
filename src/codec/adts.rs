//! ADTS: the framing AAC travels in when there is no container to hold its
//! configuration.
//!
//! An MP4 or Matroska track states the stream's `AudioSpecificConfig` once, in
//! its header, and then stores bare access units. A transport stream has
//! nowhere to put that header, so each access unit carries a small one of its
//! own — *Audio Data Transport Stream*, ISO/IEC 13818-7 §6.2 — saying what the
//! frame is (object type, sampling frequency, channel configuration) and how
//! long it is. That is what MPEG-TS stream type `0x0F` contains, what HLS
//! audio is, and what RTSP cameras send.
//!
//! This module is both directions of that header and nothing else: it parses
//! one, walks a byte run frame by frame, turns a header into the two-byte
//! `AudioSpecificConfig` a decoder initialises from, and writes one. Like
//! [`annexb`](super::annexb) it needs no codec library, so it is always
//! compiled — a demuxer has to split a PES into frames whether or not an AAC
//! decoder is linked (#342).
//!
//! # What ADTS cannot say
//!
//! The header has two bits of profile, so it can name object types 1–4 and no
//! others. **HE-AAC is therefore signalled implicitly**: the header says
//! AAC-LC at half the output rate, and the SBR data rides inside the frame. A
//! decoder that only knows LC decodes the core — right speed, right pitch, no
//! top octave. Nothing here can tell the two apart; that takes parsing the
//! frame's extension payload.

/// Sampling frequencies by ADTS / `AudioSpecificConfig` index.
///
/// Indices 13 and 14 are reserved and 15 is the explicit-frequency escape,
/// which ADTS has no room for.
pub const SAMPLE_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
    7_350,
];

/// Samples per raw data block: every AAC access unit ADTS can carry is 1024
/// samples per channel (the 960-sample variant has no ADTS signalling).
pub const SAMPLES_PER_BLOCK: u32 = 1024;

/// Length of an ADTS header without a CRC.
pub const HEADER_LEN: usize = 7;

/// Length of an ADTS header that carries a CRC (`protection_absent == 0`).
pub const HEADER_LEN_CRC: usize = 9;

/// The three fields that decide how a decoder must be configured.
///
/// Two frames with equal `AdtsConfig` can go through the same decoder
/// instance; a change in any field — an ad break switching 44.1 ↔ 48 kHz, a
/// programme going from stereo to mono — means a new one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AdtsConfig {
    /// MPEG-4 audio object type: 1 Main, 2 LC, 3 SSR, 4 LTP.
    pub object_type: u8,
    /// Index into [`SAMPLE_RATES`].
    pub frequency_index: u8,
    /// MPEG-4 channel configuration: 1–6 are that many channels, 7 is eight,
    /// and 0 means the layout is described in band by a program config
    /// element.
    pub channel_configuration: u8,
}

impl AdtsConfig {
    /// The configuration of an AAC-LC stream at `sample_rate` Hz with
    /// `channels` channels: what an ADTS header for an encoder's output
    /// says.
    ///
    /// `None` when ADTS cannot name it: a rate outside [`SAMPLE_RATES`]
    /// (ADTS has no room for the explicit-frequency escape), or a channel
    /// count no configuration stands for — 0, 7, or more than 8.
    pub fn lc(sample_rate: u32, channels: u32) -> Option<Self> {
        let frequency_index = SAMPLE_RATES.iter().position(|&r| r == sample_rate)?;
        let channel_configuration = match channels {
            1..=6 => channels,
            8 => 7,
            _ => return None,
        };
        Some(Self {
            object_type: 2,
            frequency_index: frequency_index as u8,
            channel_configuration: channel_configuration as u8,
        })
    }

    /// The sampling frequency in Hz.
    pub fn sample_rate(&self) -> u32 {
        // `AdtsHeader::parse` refuses an index outside the table, and the
        // writer does too, so a constructed-by-hand out-of-range value is the
        // only way here; answer the commonest rate rather than panic.
        SAMPLE_RATES
            .get(usize::from(self.frequency_index))
            .copied()
            .unwrap_or(48_000)
    }

    /// The channel count, or `None` for configuration 0 (described in band).
    pub fn channels(&self) -> Option<u8> {
        match self.channel_configuration {
            0 => None,
            7 => Some(8),
            n => Some(n),
        }
    }

    /// The two-byte `AudioSpecificConfig` equivalent to this header.
    ///
    /// Layout: 5 bits object type, 4 bits frequency index, 4 bits channel
    /// configuration, 3 zero bits (frame length 1024, no core coder, no
    /// extension). This is what an MP4 `esds` box or a Matroska
    /// `CodecPrivate` would have carried for the same stream.
    pub fn audio_specific_config(&self) -> [u8; 2] {
        [
            (self.object_type << 3) | (self.frequency_index >> 1),
            ((self.frequency_index & 1) << 7) | (self.channel_configuration << 3),
        ]
    }

    /// Build the 7-byte header (no CRC) for one raw data block of
    /// `payload_len` bytes.
    ///
    /// `None` when the result is not representable: an object type outside
    /// 1–4 (two bits of profile), a frequency index outside the table, a
    /// channel configuration above 7, or a frame longer than the 13-bit
    /// length field.
    pub fn header(&self, payload_len: usize) -> Option<[u8; HEADER_LEN]> {
        let full_len = payload_len.checked_add(HEADER_LEN)?;
        if full_len > 0x1FFF
            || !(1..=4).contains(&self.object_type)
            || usize::from(self.frequency_index) >= SAMPLE_RATES.len()
            || self.channel_configuration > 7
        {
            return None;
        }
        let len = full_len as u16;
        let profile = self.object_type - 1;
        let chan = self.channel_configuration;

        Some([
            0xFF, // syncword
            0xF1, // syncword end, MPEG-4, layer 0, no CRC
            (profile << 6) | (self.frequency_index << 2) | (chan >> 2),
            ((chan & 0x3) << 6) | ((len >> 11) as u8 & 0x3),
            (len >> 3) as u8,
            (((len & 0x7) as u8) << 5) | 0x1F, // buffer fullness: VBR
            0xFC,                              // buffer fullness end, one raw data block
        ])
    }
}

/// One parsed ADTS header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdtsHeader {
    /// What the decoder needs to know.
    pub config: AdtsConfig,
    /// Length of the whole frame in bytes, header included.
    pub frame_len: usize,
    /// Length of the header: [`HEADER_LEN`], or [`HEADER_LEN_CRC`] when the
    /// frame carries a CRC.
    pub header_len: usize,
    /// How many raw data blocks the frame holds (1–4). Almost always 1.
    pub blocks: u8,
}

impl AdtsHeader {
    /// Parse the header at the start of `data`.
    ///
    /// `None` when `data` is shorter than a header or does not begin with
    /// one: no syncword, a non-zero layer, a reserved frequency index, or a
    /// frame length shorter than its own header. A `Some` does **not** mean
    /// the whole frame is present — compare [`frame_len`](Self::frame_len)
    /// with what you hold, or use [`frames`].
    pub fn parse(data: &[u8]) -> Option<Self> {
        if data.len() < HEADER_LEN {
            return None;
        }
        // 12 bits of syncword, then ID (either MPEG version), then layer,
        // which is always 0 for AAC. The layer check is what keeps an MPEG
        // audio (MP3) header — same syncword, layer 1–3 — from parsing here.
        if data[0] != 0xFF || data[1] & 0xF6 != 0xF0 {
            return None;
        }
        let protection_absent = data[1] & 0x01 != 0;
        let object_type = (data[2] >> 6) + 1;
        let frequency_index = (data[2] >> 2) & 0x0F;
        if usize::from(frequency_index) >= SAMPLE_RATES.len() {
            return None;
        }
        let channel_configuration = ((data[2] & 0x01) << 2) | (data[3] >> 6);
        let frame_len = (usize::from(data[3] & 0x03) << 11)
            | (usize::from(data[4]) << 3)
            | usize::from(data[5] >> 5);
        let header_len = if protection_absent {
            HEADER_LEN
        } else {
            HEADER_LEN_CRC
        };
        if frame_len < header_len {
            return None;
        }

        Some(Self {
            config: AdtsConfig {
                object_type,
                frequency_index,
                channel_configuration,
            },
            frame_len,
            header_len,
            blocks: (data[6] & 0x03) + 1,
        })
    }

    /// Samples per channel this frame decodes to.
    pub fn samples(&self) -> u32 {
        SAMPLES_PER_BLOCK * u32::from(self.blocks)
    }

    /// The frame's duration in nanoseconds.
    pub fn duration_ns(&self) -> u64 {
        u64::from(self.samples()) * 1_000_000_000 / u64::from(self.config.sample_rate())
    }
}

/// One ADTS frame inside a larger byte run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdtsFrame<'a> {
    /// The parsed header.
    pub header: AdtsHeader,
    /// The whole frame, header included.
    pub data: &'a [u8],
}

impl<'a> AdtsFrame<'a> {
    /// The raw access unit: the frame without its header (and CRC).
    pub fn payload(&self) -> &'a [u8] {
        &self.data[self.header.header_len..]
    }
}

/// Walk the ADTS frames in `data`.
///
/// Yields each *complete* frame in order. Iteration stops at the first byte
/// that is not the start of a complete frame — the truncated tail of a frame
/// split across two PES packets, or lost sync — and
/// [`remainder`](AdtsFrames::remainder) returns everything from there on, so
/// the caller can keep a tail for the next PES or resynchronise with
/// [`find_sync`].
pub fn frames(data: &[u8]) -> AdtsFrames<'_> {
    AdtsFrames { rest: data }
}

/// Iterator returned by [`frames`].
#[derive(Debug, Clone)]
pub struct AdtsFrames<'a> {
    rest: &'a [u8],
}

impl<'a> AdtsFrames<'a> {
    /// The bytes not yet yielded: empty when `data` ended on a frame boundary.
    pub fn remainder(&self) -> &'a [u8] {
        self.rest
    }
}

impl<'a> Iterator for AdtsFrames<'a> {
    type Item = AdtsFrame<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let header = AdtsHeader::parse(self.rest)?;
        if self.rest.len() < header.frame_len {
            return None;
        }
        let (data, rest) = self.rest.split_at(header.frame_len);
        self.rest = rest;
        Some(AdtsFrame { header, data })
    }
}

/// Whether `data` is one or more whole ADTS frames and nothing else — how a
/// muxer tells ADTS from a raw access unit.
///
/// A raw access unit cannot pass for one by accident: it would have to open
/// with twelve set bits, a valid header after them, and its length would
/// have to come out at exactly the header's frame length.
pub fn is_whole_frames(data: &[u8]) -> bool {
    let mut frames = frames(data);
    let whole = frames.by_ref().count();
    whole > 0 && frames.remainder().is_empty()
}

/// Offset of the first plausible ADTS header in `data`.
///
/// A syncword alone is twelve set bits, which compressed audio produces by
/// chance about once every few kilobytes. A candidate is therefore accepted
/// only when its header parses **and** the frame it describes is followed by
/// another header — or runs exactly to, or past, the end of `data`, where
/// there is nothing to check it against.
pub fn find_sync(data: &[u8]) -> Option<usize> {
    (0..data.len().saturating_sub(HEADER_LEN - 1)).find(|&at| {
        let Some(header) = AdtsHeader::parse(&data[at..]) else {
            return false;
        };
        match data.get(at + header.frame_len..) {
            // The frame runs past what we hold: cannot be confirmed or denied.
            None => true,
            Some([]) => true,
            Some(next) if next.len() < HEADER_LEN => next[0] == 0xFF,
            Some(next) => AdtsHeader::parse(next).is_some(),
        }
    })
}

/// Timestamps for a run of ADTS frames that carries one timestamp now and
/// then: a transport stream's PES header, a packed audio segment's ID3 tag.
///
/// Each frame is stamped `anchor + samples since the anchor / rate`, a
/// **count**: never a sum of rounded durations. At 44.1 kHz a frame lasts
/// 23.2199546… ms, and adding up the truncated value drifts a millisecond
/// every ~20 seconds of audio.
#[derive(Debug, Default, Clone, Copy)]
pub struct AdtsClock {
    /// Timestamp (ns) of the frame `samples` counts from. `None` until one
    /// is known, and again after the count stopped meaning anything.
    anchor: Option<u64>,
    /// Samples stamped since the anchor, at `rate`.
    samples: u64,
    /// The sampling frequency `samples` is counted in; 0 before any frame.
    rate: u32,
}

impl AdtsClock {
    /// Forget where in time the stream is: frames are unstamped until the
    /// next [`reanchor`](Self::reanchor) with a time.
    pub fn lose_time(&mut self) {
        self.anchor = None;
        self.samples = 0;
    }

    /// Restart the count at `pts` (ns), when there is one. `None` continues
    /// the running count.
    pub fn reanchor(&mut self, pts: Option<u64>) {
        if let Some(pts) = pts {
            self.anchor = Some(pts);
            self.samples = 0;
        }
    }

    /// Stamp the frame `header` describes and advance the count past it.
    pub fn stamp(&mut self, header: &AdtsHeader) -> Option<u64> {
        self.stamp_frame(header.config.sample_rate(), header.samples())
    }

    /// Stamp a frame of `samples` samples at `rate` and advance the count
    /// past it: [`stamp`](Self::stamp) for any framing whose header states
    /// both — MPEG audio's does (#323).
    pub fn stamp_frame(&mut self, rate: u32, samples: u32) -> Option<u64> {
        if rate != self.rate {
            // Samples at two rates do not add: fold what was counted at the
            // old one into the anchor and count from here at the new one.
            if let Some(anchor) = self.anchor
                && self.rate != 0
            {
                self.anchor = Some(anchor + self.samples * 1_000_000_000 / u64::from(self.rate));
            }
            self.rate = rate;
            self.samples = 0;
        }
        let stamp = self
            .anchor
            .map(|anchor| anchor + self.samples * 1_000_000_000 / u64::from(rate));
        self.samples += u64::from(samples);
        stamp
    }
}

/// Whether `data` begins with a LOAS `AudioSyncStream` header — AAC in LATM
/// framing (MPEG-TS stream type `0x11`, DVB).
///
/// LATM is a different transport with its own configuration syntax
/// (`StreamMuxConfig`); none of this module applies to it. This exists so a
/// consumer handed one can say so by name instead of reporting lost ADTS
/// sync.
pub fn is_loas(data: &[u8]) -> bool {
    // An 11-bit syncword, 0x2B7.
    data.len() >= 2 && data[0] == 0x56 && data[1] & 0xE0 == 0xE0
}

#[cfg(test)]
mod tests {
    use super::*;

    const LC_48K_STEREO: AdtsConfig = AdtsConfig {
        object_type: 2,
        frequency_index: 3,
        channel_configuration: 2,
    };

    /// A frame of `payload_len` bytes whose payload is `fill` throughout.
    fn frame(config: AdtsConfig, payload_len: usize, fill: u8) -> Vec<u8> {
        let mut out = config.header(payload_len).unwrap().to_vec();
        out.resize(HEADER_LEN + payload_len, fill);
        out
    }

    #[test]
    fn an_lc_stream_is_named_by_its_rate_and_channels() {
        let config = AdtsConfig::lc(48_000, 2).unwrap();
        assert_eq!(config, LC_48K_STEREO);
        assert_eq!(config.sample_rate(), 48_000);
        assert_eq!(config.channels(), Some(2));
        // Eight channels is configuration 7; there is none for seven.
        assert_eq!(AdtsConfig::lc(44_100, 8).unwrap().channel_configuration, 7);
        assert_eq!(AdtsConfig::lc(44_100, 7), None);
        assert_eq!(AdtsConfig::lc(44_100, 0), None);
        // A rate ADTS has no index for.
        assert_eq!(AdtsConfig::lc(44_000, 2), None);
    }

    /// The writer and the parser agree on every field, at every sampling
    /// frequency and channel configuration ADTS can express.
    #[test]
    fn a_header_round_trips_through_the_writer() {
        for object_type in 1..=4u8 {
            for frequency_index in 0..SAMPLE_RATES.len() as u8 {
                for channel_configuration in 0..=7u8 {
                    let config = AdtsConfig {
                        object_type,
                        frequency_index,
                        channel_configuration,
                    };
                    for payload_len in [0usize, 1, 371, 0x1FFF - HEADER_LEN] {
                        let bytes = config.header(payload_len).unwrap();
                        let header = AdtsHeader::parse(&bytes).unwrap();
                        assert_eq!(header.config, config);
                        assert_eq!(header.frame_len, payload_len + HEADER_LEN);
                        assert_eq!(header.header_len, HEADER_LEN);
                        assert_eq!(header.blocks, 1);
                    }
                }
            }
        }
    }

    #[test]
    fn the_writer_refuses_what_adts_cannot_carry() {
        assert!(
            LC_48K_STEREO.header(0x1FFF - HEADER_LEN + 1).is_none(),
            "13-bit length"
        );
        let mut c = LC_48K_STEREO;
        c.object_type = 5; // SBR: two bits of profile cannot say it
        assert!(c.header(100).is_none());
        c.object_type = 0;
        assert!(c.header(100).is_none());
        let mut c = LC_48K_STEREO;
        c.frequency_index = 13;
        assert!(c.header(100).is_none());
        let mut c = LC_48K_STEREO;
        c.channel_configuration = 8;
        assert!(c.header(100).is_none());
    }

    /// The same two bytes an MP4 `esds` carries for the same stream — the
    /// values `Mp4Demux`'s own ASC synthesis is tested against.
    #[test]
    fn the_audio_specific_config_matches_the_container_form() {
        assert_eq!(LC_48K_STEREO.audio_specific_config(), [0x11, 0x90]);
        let lc_44k_mono = AdtsConfig {
            object_type: 2,
            frequency_index: 4,
            channel_configuration: 1,
        };
        assert_eq!(lc_44k_mono.audio_specific_config(), [0x12, 0x08]);
        assert_eq!(lc_44k_mono.sample_rate(), 44_100);
        assert_eq!(lc_44k_mono.channels(), Some(1));
    }

    #[test]
    fn channel_configuration_seven_is_eight_channels_and_zero_is_in_band() {
        let mut c = LC_48K_STEREO;
        c.channel_configuration = 7;
        assert_eq!(c.channels(), Some(8));
        c.channel_configuration = 0;
        assert_eq!(c.channels(), None);
    }

    /// `protection_absent == 0`: two more header bytes, and the payload
    /// starts after them.
    #[test]
    fn a_crc_header_is_nine_bytes() {
        let payload = [0xAB; 20];
        let mut bytes = LC_48K_STEREO.header(payload.len() + 2).unwrap().to_vec();
        bytes[1] &= !0x01; // protection present
        bytes.extend_from_slice(&[0xDE, 0xAD]); // the CRC
        bytes.extend_from_slice(&payload);

        let mut it = frames(&bytes);
        let frame = it.next().unwrap();
        assert_eq!(frame.header.header_len, HEADER_LEN_CRC);
        assert_eq!(frame.payload(), payload);
        assert!(it.next().is_none());
        assert!(it.remainder().is_empty());
    }

    /// A PES routinely carries several frames back to back.
    #[test]
    fn frames_walks_a_run_and_keeps_each_header() {
        let mut run = Vec::new();
        for (i, len) in [200usize, 13, 371, 1].into_iter().enumerate() {
            run.extend(frame(LC_48K_STEREO, len, i as u8));
        }
        let got: Vec<_> = frames(&run).collect();
        assert_eq!(got.len(), 4);
        for (i, (frame, len)) in got.iter().zip([200usize, 13, 371, 1]).enumerate() {
            assert_eq!(frame.data.len(), len + HEADER_LEN, "the header stays on");
            assert_eq!(frame.payload(), vec![i as u8; len]);
            assert_eq!(frame.header.samples(), 1024);
        }
    }

    /// A frame split across two PES packets: the iterator stops at it and
    /// hands back the tail to carry over.
    #[test]
    fn a_truncated_tail_is_left_in_the_remainder() {
        let mut run = frame(LC_48K_STEREO, 100, 1);
        let second = frame(LC_48K_STEREO, 100, 2);
        for cut in [1usize, HEADER_LEN - 1, HEADER_LEN, 50, second.len() - 1] {
            let mut data = run.clone();
            data.extend_from_slice(&second[..cut]);
            let mut it = frames(&data);
            assert_eq!(it.next().unwrap().payload(), [1u8; 100]);
            assert!(it.next().is_none(), "cut at {cut}");
            assert_eq!(it.remainder(), &second[..cut]);
        }
        // Joined with the rest, the carried tail completes.
        run.extend_from_slice(&second);
        assert_eq!(frames(&run).count(), 2);
    }

    #[test]
    fn a_frame_duration_follows_its_own_header() {
        let header = AdtsHeader::parse(&LC_48K_STEREO.header(10).unwrap()).unwrap();
        assert_eq!(header.duration_ns(), 21_333_333);
        let mut c = LC_48K_STEREO;
        c.frequency_index = 4;
        let header = AdtsHeader::parse(&c.header(10).unwrap()).unwrap();
        assert_eq!(header.duration_ns(), 23_219_954);
    }

    #[test]
    fn things_that_are_not_adts_do_not_parse() {
        assert!(AdtsHeader::parse(&[]).is_none());
        assert!(
            AdtsHeader::parse(&[0xFF, 0xF1, 0x4C]).is_none(),
            "too short"
        );
        assert!(AdtsHeader::parse(&[0x41; 16]).is_none(), "no syncword");
        // An MPEG-1 Layer III header: same twelve bits, layer != 0.
        assert!(AdtsHeader::parse(&[0xFF, 0xFB, 0x90, 0x64, 0, 0, 0]).is_none());
        // A frame length shorter than the header itself.
        let mut bytes = LC_48K_STEREO.header(0).unwrap();
        bytes[4] = 0;
        bytes[5] &= 0x1F;
        assert!(AdtsHeader::parse(&bytes).is_none());
        // LATM is named, not mistaken for ADTS.
        assert!(is_loas(&[0x56, 0xE0, 0x00]));
        assert!(!is_loas(&LC_48K_STEREO.header(10).unwrap()));
    }

    /// Garbage ahead of the first frame, with a false syncword in it.
    #[test]
    fn find_sync_skips_a_syncword_that_leads_nowhere() {
        let mut data = vec![
            0x00, 0x11, 0xFF, 0xF1, 0x4C, 0x80, 0x02, 0x1F, 0xFC, 0x22, 0x33,
        ];
        // The run above "describes" a 16-byte frame that is not followed by a
        // header. The real stream starts here:
        let start = data.len() + 5;
        data.resize(start, 0x44);
        data.extend(frame(LC_48K_STEREO, 30, 7));
        data.extend(frame(LC_48K_STEREO, 30, 8));
        assert_eq!(find_sync(&data), Some(start));
        assert_eq!(frames(&data[start..]).count(), 2);

        assert_eq!(find_sync(&[0x12; 64]), None);
        // A lone frame with nothing after it is accepted: nothing contradicts it.
        assert_eq!(find_sync(&frame(LC_48K_STEREO, 30, 1)), Some(0));
    }
}
