//! MPEG Transport Stream multiplexer.
//!
//! This module provides an MPEG-TS muxer that combines elementary streams
//! (video, audio, metadata/KLV) into transport stream data.
//!
//! # Features
//!
//! - Video streams: H.264, H.265, MPEG-2
//! - Audio streams: AAC, MPEG audio
//! - Private data streams: KLV (SMPTE ST 0336), STANAG 4609
//! - Configurable PCR interval and bitrate
//! - PSI table generation (PAT, PMT)
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::elements::mux::{TsMux, TsMuxConfig, TsMuxTrack, TsMuxStreamType};
//!
//! // Create muxer with video and metadata tracks
//! let config = TsMuxConfig::new()
//!     .add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video())
//!     .add_track(TsMuxTrack::new(257, TsMuxStreamType::Klv).private_data());
//!
//! let mut mux = TsMux::new(config);
//!
//! // Write video frame
//! let ts_packets = mux.write_pes(256, &video_data, Some(pts), None)?;
//!
//! // Write KLV metadata
//! let ts_packets = mux.write_pes(257, &klv_data, Some(pts), None)?;
//! ```

use crate::buffer::Buffer;
use crate::clock::ClockTime;
use crate::codec::adts::{self, AdtsConfig};
use crate::error::{Error, Result};

use std::collections::HashMap;

// ============================================================================
// Constants
// ============================================================================

/// Size of a single MPEG-TS packet.
pub const TS_PACKET_SIZE: usize = 188;

/// Sync byte for TS packets.
const SYNC_BYTE: u8 = 0x47;

/// Maximum payload size in a TS packet (no adaptation field).
const MAX_PAYLOAD_SIZE: usize = 184;

/// PMT default PID.
const PMT_PID_DEFAULT: u16 = 0x1000;

/// Null packet PID.
#[allow(dead_code)]
const NULL_PID: u16 = 0x1FFF;

/// PCR PID (usually same as video PID).
const PCR_INTERVAL_MS: u64 = 40; // 40ms = 25 PCR per second

/// 90kHz clock for PTS/DTS.
const CLOCK_90KHZ: u64 = 90_000;

/// 27MHz clock for PCR.
const CLOCK_27MHZ: u64 = 27_000_000;

// ============================================================================
// Stream Types (ISO/IEC 13818-1)
// ============================================================================

/// MPEG-TS stream type for muxing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TsMuxStreamType {
    /// H.264/AVC video (0x1B).
    H264,
    /// H.265/HEVC video (0x24).
    H265,
    /// AV1 video (0x06 private + descriptor, or custom).
    /// Note: AV1 in MPEG-TS uses private data with AV1 descriptor per AOM spec.
    Av1,
    /// MPEG-2 video (0x02).
    Mpeg2Video,
    /// AAC audio with ADTS transport (0x0F): every access unit behind its
    /// own 7-byte header. Fed raw access units — what an MP4 muxer wants,
    /// and what `AacEncoder::new` makes — the track needs
    /// [`TsMuxTrack::with_aac_config`] to write those headers; see
    /// [`TsMux::write_unit_into`].
    AacAdts,
    /// AAC audio with LATM transport (0x11).
    AacLatm,
    /// MPEG-1/2 audio (0x03/0x04).
    MpegAudio,
    /// AC-3 audio (0x81).
    Ac3,
    /// Private PES data (0x06) - for KLV/STANAG.
    PrivateData,
    /// SMPTE ST 0336 KLV (0x15).
    Klv,
    /// Custom stream type.
    Custom(u8),
}

impl TsMuxStreamType {
    /// Get the ISO/IEC 13818-1 stream type code.
    pub fn stream_type_code(&self) -> u8 {
        match self {
            TsMuxStreamType::H264 => 0x1B,
            TsMuxStreamType::H265 => 0x24,
            TsMuxStreamType::Av1 => 0x06, // Private data, requires AV1 descriptor
            TsMuxStreamType::Mpeg2Video => 0x02,
            TsMuxStreamType::AacAdts => 0x0F,
            TsMuxStreamType::AacLatm => 0x11,
            TsMuxStreamType::MpegAudio => 0x03,
            TsMuxStreamType::Ac3 => 0x81,
            TsMuxStreamType::PrivateData => 0x06,
            TsMuxStreamType::Klv => 0x15, // SMPTE metadata
            TsMuxStreamType::Custom(code) => *code,
        }
    }

    /// Returns true if this is a video stream type.
    pub fn is_video(&self) -> bool {
        matches!(
            self,
            TsMuxStreamType::H264
                | TsMuxStreamType::H265
                | TsMuxStreamType::Av1
                | TsMuxStreamType::Mpeg2Video
        )
    }

    /// Returns true if this is an audio stream type.
    pub fn is_audio(&self) -> bool {
        matches!(
            self,
            TsMuxStreamType::AacAdts
                | TsMuxStreamType::AacLatm
                | TsMuxStreamType::MpegAudio
                | TsMuxStreamType::Ac3
        )
    }

    /// Returns true if this is a data/metadata stream type.
    pub fn is_data(&self) -> bool {
        matches!(self, TsMuxStreamType::PrivateData | TsMuxStreamType::Klv)
    }
}

// ============================================================================
// Track Configuration
// ============================================================================

/// Configuration for a track in the mux.
#[derive(Debug, Clone)]
pub struct TsMuxTrack {
    /// Elementary stream PID (13-bit, 0x0010-0x1FFE).
    pub pid: u16,
    /// Stream type.
    pub stream_type: TsMuxStreamType,
    /// Stream ID for PES header (0xE0-0xEF for video, 0xC0-0xDF for audio).
    pub stream_id: u8,
    /// Optional descriptor data for PMT.
    pub descriptors: Vec<u8>,
    /// Whether this track carries PCR.
    pub is_pcr_pid: bool,
    /// On an [`AacAdts`](TsMuxStreamType::AacAdts) track, the configuration
    /// of the raw access units it is fed, from which the muxer writes each
    /// one's ADTS header. `None` takes ADTS frames only.
    pub aac_config: Option<AdtsConfig>,
}

impl TsMuxTrack {
    /// Create a new track with default settings.
    pub fn new(pid: u16, stream_type: TsMuxStreamType) -> Self {
        let stream_id = match stream_type {
            TsMuxStreamType::H264
            | TsMuxStreamType::H265
            | TsMuxStreamType::Av1
            | TsMuxStreamType::Mpeg2Video => 0xE0,
            TsMuxStreamType::AacAdts
            | TsMuxStreamType::AacLatm
            | TsMuxStreamType::MpegAudio
            | TsMuxStreamType::Ac3 => 0xC0,
            TsMuxStreamType::PrivateData | TsMuxStreamType::Klv => 0xBD,
            TsMuxStreamType::Custom(_) => 0xBD,
        };

        Self {
            pid,
            stream_type,
            stream_id,
            descriptors: Vec::new(),
            is_pcr_pid: false,
            aac_config: None,
        }
    }

    /// The stream this [`AacAdts`](TsMuxStreamType::AacAdts) track carries,
    /// for an encoder that emits **raw** access units (#361).
    ///
    /// Stream type 0x0F promises ADTS: a 7-byte header on every frame,
    /// which is where a decoder learns the object type, the rate and the
    /// channels. An encoder writing for MP4 emits the bare access unit and
    /// hands that configuration over separately, so muxed as given the
    /// stream has no header anywhere and no player can decode its audio.
    /// With the configuration the muxer writes each header itself;
    /// `AacEncoder::adts_config` is this encoder's. Units that already are
    /// ADTS frames are written as they come either way.
    pub fn with_aac_config(mut self, config: AdtsConfig) -> Self {
        self.aac_config = Some(config);
        self
    }

    /// Set this track as the PCR PID.
    pub fn with_pcr(mut self) -> Self {
        self.is_pcr_pid = true;
        self
    }

    /// Set custom stream ID.
    pub fn with_stream_id(mut self, stream_id: u8) -> Self {
        self.stream_id = stream_id;
        self
    }

    /// Add descriptor data for PMT.
    pub fn with_descriptor(mut self, descriptor: Vec<u8>) -> Self {
        self.descriptors = descriptor;
        self
    }

    /// Mark as video track (sets appropriate stream ID).
    pub fn video(mut self) -> Self {
        self.stream_id = 0xE0;
        self.is_pcr_pid = true; // Video typically carries PCR
        self
    }

    /// Mark as audio track (sets appropriate stream ID).
    pub fn audio(mut self) -> Self {
        self.stream_id = 0xC0;
        self
    }

    /// Mark as private data track (for KLV/metadata).
    pub fn private_data(mut self) -> Self {
        self.stream_id = 0xBD;
        self
    }
}

// ============================================================================
// Mux Configuration
// ============================================================================

/// Configuration for the TS muxer.
#[derive(Debug, Clone)]
pub struct TsMuxConfig {
    /// Program number (default: 1).
    pub program_number: u16,
    /// PMT PID (default: 0x1000).
    pub pmt_pid: u16,
    /// Tracks in this program.
    pub tracks: Vec<TsMuxTrack>,
    /// PCR interval in milliseconds (default: 40ms).
    pub pcr_interval_ms: u64,
    /// Transport stream ID (default: 1).
    pub ts_id: u16,
    /// Include PSI at start (PAT/PMT).
    pub include_psi: bool,
    /// PSI repeat interval in packets (0 = only at start).
    pub psi_interval: u32,
}

impl Default for TsMuxConfig {
    fn default() -> Self {
        Self {
            program_number: 1,
            pmt_pid: PMT_PID_DEFAULT,
            tracks: Vec::new(),
            pcr_interval_ms: PCR_INTERVAL_MS,
            ts_id: 1,
            include_psi: true,
            psi_interval: 0,
        }
    }
}

impl TsMuxConfig {
    /// Create a new configuration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a track to the configuration.
    pub fn add_track(mut self, track: TsMuxTrack) -> Self {
        self.tracks.push(track);
        self
    }

    /// Set the program number.
    pub fn program_number(mut self, number: u16) -> Self {
        self.program_number = number;
        self
    }

    /// Set the PMT PID.
    pub fn pmt_pid(mut self, pid: u16) -> Self {
        self.pmt_pid = pid;
        self
    }

    /// Set the PCR interval in milliseconds.
    pub fn pcr_interval_ms(mut self, interval: u64) -> Self {
        self.pcr_interval_ms = interval;
        self
    }

    /// Set PSI repeat interval (in packets, 0 = only at start).
    pub fn psi_interval(mut self, interval: u32) -> Self {
        self.psi_interval = interval;
        self
    }

    /// Get the PCR PID (first track with is_pcr_pid set, or first video track).
    pub fn pcr_pid(&self) -> Option<u16> {
        self.tracks
            .iter()
            .find(|t| t.is_pcr_pid)
            .or_else(|| self.tracks.iter().find(|t| t.stream_type.is_video()))
            .map(|t| t.pid)
    }
}

// ============================================================================
// Statistics
// ============================================================================

/// Statistics for the TS muxer.
#[derive(Debug, Clone, Default)]
pub struct TsMuxStats {
    /// Total TS packets written.
    pub packets_written: u64,
    /// Total bytes written.
    pub bytes_written: u64,
    /// PES packets written.
    pub pes_packets: u64,
    /// PAT packets written.
    pub pat_packets: u64,
    /// PMT packets written.
    pub pmt_packets: u64,
    /// PCR count.
    pub pcr_count: u64,
}

// ============================================================================
// Track State
// ============================================================================

/// Runtime state for a track.
#[derive(Debug, Default)]
struct TrackState {
    /// Continuity counter (4-bit, 0-15).
    continuity_counter: u8,
    /// The next packet on this PID sets `discontinuity_indicator`: the
    /// first since [`TsMux::discontinuity`].
    discontinuity: bool,
}

// ============================================================================
// TS Muxer
// ============================================================================

/// MPEG Transport Stream multiplexer.
///
/// Combines elementary streams into MPEG-TS format.
pub struct TsMux {
    /// Configuration.
    config: TsMuxConfig,
    /// Track states (keyed by PID).
    track_states: HashMap<u16, TrackState>,
    /// PSI continuity counters.
    pat_cc: u8,
    pmt_cc: u8,
    /// Statistics.
    stats: TsMuxStats,
    /// Last PCR timestamp.
    last_pcr: Option<u64>,
    /// Packet counter for PSI interval.
    packet_counter: u32,
    /// Whether PSI has been written.
    psi_written: bool,
}

impl TsMux {
    /// Create a new TS muxer with the given configuration.
    pub fn new(config: TsMuxConfig) -> Self {
        let mut track_states = HashMap::new();
        for track in &config.tracks {
            track_states.insert(track.pid, TrackState::default());
        }

        Self {
            config,
            track_states,
            pat_cc: 0,
            pmt_cc: 0,
            stats: TsMuxStats::default(),
            last_pcr: None,
            packet_counter: 0,
            psi_written: false,
        }
    }

    /// Get current statistics.
    pub fn stats(&self) -> &TsMuxStats {
        &self.stats
    }

    /// Get the configuration.
    pub fn config(&self) -> &TsMuxConfig {
        &self.config
    }

    /// Generate PSI tables (PAT + PMT).
    pub fn write_psi(&mut self) -> Vec<u8> {
        let mut output = vec![0u8; PSI_BYTES];
        self.write_psi_into(&mut output);
        output
    }

    /// The tables, into the first [`PSI_BYTES`] of `out`.
    fn write_psi_into(&mut self, out: &mut [u8]) {
        out[..TS_PACKET_SIZE].copy_from_slice(&self.write_pat());
        out[TS_PACKET_SIZE..PSI_BYTES].copy_from_slice(&self.write_pmt());

        self.psi_written = true;
        // The interval counts packets *since the last PSI*. It used to be
        // zeroed only by `reset()`, so once it crossed `psi_interval` it stayed
        // there and PAT/PMT went in front of every PES for the rest of the
        // stream (#344).
        self.packet_counter = 0;
    }

    /// Generate PAT (Program Association Table).
    fn write_pat(&mut self) -> [u8; TS_PACKET_SIZE] {
        let mut packet = [0u8; TS_PACKET_SIZE];

        // TS header
        packet[0] = SYNC_BYTE;
        packet[1] = 0x40; // PUSI=1, PID high bits = 0
        packet[2] = 0x00; // PID low bits = 0 (PAT)
        packet[3] = 0x10 | (self.pat_cc & 0x0F); // Adaptation=01 (payload only), CC
        self.pat_cc = (self.pat_cc + 1) & 0x0F;

        // Pointer field (required for PSI)
        packet[4] = 0x00;

        // PAT section
        let mut section = Vec::new();
        section.push(0x00); // table_id = PAT

        // Section length placeholder (filled later)
        let section_length_pos = section.len();
        section.push(0x00);
        section.push(0x00);

        // Transport stream ID
        section.push((self.config.ts_id >> 8) as u8);
        section.push((self.config.ts_id & 0xFF) as u8);

        // Version (5 bits), current_next (1)
        section.push(0xC1); // version=0, current_next=1, reserved=11

        // Section number
        section.push(0x00);

        // Last section number
        section.push(0x00);

        // Program entries
        // Program number
        section.push((self.config.program_number >> 8) as u8);
        section.push((self.config.program_number & 0xFF) as u8);
        // PMT PID
        section.push(0xE0 | ((self.config.pmt_pid >> 8) as u8 & 0x1F));
        section.push((self.config.pmt_pid & 0xFF) as u8);

        // Fix section length (includes CRC)
        let section_length = section.len() - 3 + 4; // -3 for header before length, +4 for CRC
        section[section_length_pos] = 0xB0 | ((section_length >> 8) as u8 & 0x0F);
        section[section_length_pos + 1] = (section_length & 0xFF) as u8;

        // Calculate CRC32
        let crc = crc32_mpeg(&section);
        section.push((crc >> 24) as u8);
        section.push((crc >> 16) as u8);
        section.push((crc >> 8) as u8);
        section.push((crc & 0xFF) as u8);

        // Copy section to packet
        let payload_start = 5;
        let section_len = section.len().min(TS_PACKET_SIZE - payload_start);
        packet[payload_start..payload_start + section_len].copy_from_slice(&section[..section_len]);

        // Fill rest with stuffing
        packet[payload_start + section_len..TS_PACKET_SIZE].fill(0xFF);

        self.stats.pat_packets += 1;
        self.stats.packets_written += 1;
        self.stats.bytes_written += TS_PACKET_SIZE as u64;

        packet
    }

    /// Generate PMT (Program Map Table).
    fn write_pmt(&mut self) -> [u8; TS_PACKET_SIZE] {
        let mut packet = [0u8; TS_PACKET_SIZE];

        // TS header
        packet[0] = SYNC_BYTE;
        packet[1] = 0x40 | ((self.config.pmt_pid >> 8) as u8 & 0x1F);
        packet[2] = (self.config.pmt_pid & 0xFF) as u8;
        packet[3] = 0x10 | (self.pmt_cc & 0x0F);
        self.pmt_cc = (self.pmt_cc + 1) & 0x0F;

        // Pointer field
        packet[4] = 0x00;

        // PMT section
        let mut section = Vec::new();
        section.push(0x02); // table_id = PMT

        // Section length placeholder
        let section_length_pos = section.len();
        section.push(0x00);
        section.push(0x00);

        // Program number
        section.push((self.config.program_number >> 8) as u8);
        section.push((self.config.program_number & 0xFF) as u8);

        // Version, current_next
        section.push(0xC1);

        // Section number
        section.push(0x00);

        // Last section number
        section.push(0x00);

        // PCR PID
        let pcr_pid = self.config.pcr_pid().unwrap_or(0x1FFF);
        section.push(0xE0 | ((pcr_pid >> 8) as u8 & 0x1F));
        section.push((pcr_pid & 0xFF) as u8);

        // Program info length (no program descriptors)
        section.push(0xF0);
        section.push(0x00);

        // Elementary stream info
        for track in &self.config.tracks {
            // Stream type
            section.push(track.stream_type.stream_type_code());

            // Elementary PID
            section.push(0xE0 | ((track.pid >> 8) as u8 & 0x1F));
            section.push((track.pid & 0xFF) as u8);

            // ES info length
            let desc_len = track.descriptors.len();
            section.push(0xF0 | ((desc_len >> 8) as u8 & 0x0F));
            section.push((desc_len & 0xFF) as u8);

            // Descriptors
            section.extend_from_slice(&track.descriptors);
        }

        // Fix section length
        let section_length = section.len() - 3 + 4;
        section[section_length_pos] = 0xB0 | ((section_length >> 8) as u8 & 0x0F);
        section[section_length_pos + 1] = (section_length & 0xFF) as u8;

        // CRC32
        let crc = crc32_mpeg(&section);
        section.push((crc >> 24) as u8);
        section.push((crc >> 16) as u8);
        section.push((crc >> 8) as u8);
        section.push((crc & 0xFF) as u8);

        // Copy section to packet
        let payload_start = 5;
        let section_len = section.len().min(TS_PACKET_SIZE - payload_start);
        packet[payload_start..payload_start + section_len].copy_from_slice(&section[..section_len]);

        // Fill rest with stuffing
        packet[payload_start + section_len..TS_PACKET_SIZE].fill(0xFF);

        self.stats.pmt_packets += 1;
        self.stats.packets_written += 1;
        self.stats.bytes_written += TS_PACKET_SIZE as u64;

        packet
    }

    /// Write a PES packet for a given PID.
    ///
    /// Returns the TS packets containing the PES data.
    pub fn write_pes(
        &mut self,
        pid: u16,
        data: &[u8],
        pts: Option<ClockTime>,
        dts: Option<ClockTime>,
    ) -> Result<Vec<u8>> {
        self.write_pes_with(pid, data, pts, dts, PesOptions::default())
    }

    /// [`write_pes`](Self::write_pes), with the per-access-unit signalling a
    /// caller that knows its stream can add.
    ///
    /// `options.random_access` marks a decoder entry point. On a video track
    /// that does three things, all of them for a reader that starts *here*
    /// rather than at the head of the stream — an HLS segment, a seek, a
    /// late joiner (#344):
    ///
    /// - PAT and PMT are written immediately ahead of it, whatever
    ///   `psi_interval` says. Without them the reader cannot find the PES at
    ///   all, and with the default head-only PSI nothing ever repeats them.
    /// - The packet carries a PCR (on the PCR PID), so the reader has a clock
    ///   before it has a picture.
    /// - The adaptation field's `random_access_indicator` is set on the packet
    ///   that starts the PES.
    ///
    /// On an audio or data track only the indicator is written: every audio
    /// frame is an entry point, and repeating the tables at audio frame rate
    /// would cost more than the audio.
    pub fn write_pes_with(
        &mut self,
        pid: u16,
        data: &[u8],
        pts: Option<ClockTime>,
        dts: Option<ClockTime>,
        options: PesOptions,
    ) -> Result<Vec<u8>> {
        // The packets as a `Vec`: the muxer used by hand. An element gives
        // `write_pes_into` its arena slot instead, and no `Vec` exists.
        let mut output = vec![0u8; Self::pes_bound(data.len())];
        let written = self.write_pes_into(pid, data, pts, dts, options, &mut output)?;
        output.truncate(written);
        Ok(output)
    }

    /// The most bytes [`write_pes_into`](Self::write_pes_into) or
    /// [`write_unit_into`](Self::write_unit_into) can write for an access
    /// unit of `len` bytes: the tables, the PES header, an ADTS header the
    /// muxer may write ahead of an AAC unit, and the payload at its least
    /// dense — a first packet that also carries a PCR.
    pub fn pes_bound(len: usize) -> usize {
        let packets = (PES_HEADER_MAX + adts::HEADER_LEN + len).div_ceil(MAX_PAYLOAD_SIZE) + 1;
        PSI_BYTES + packets * TS_PACKET_SIZE
    }

    /// [`write_pes_with`](Self::write_pes_with), into memory of the
    /// caller's: the transport packets are written straight into `out` and
    /// their total length returned.
    ///
    /// This is the form a pipeline uses (#381). The access unit is read from
    /// where it lies and each packet is put together in place — it used to
    /// be copied into a PES, the PES into packets, the packets into a
    /// vector that was returned, and that vector into the caller's.
    ///
    /// `out` must hold [`pes_bound`](Self::pes_bound)`(data.len())` bytes.
    /// It is checked before anything is written or counted, so an error
    /// here leaves the stream's continuity as it was.
    ///
    /// `data` is the PES payload exactly as given — a partial ADTS frame,
    /// several frames, bytes that are not audio at all. That is what a
    /// test of a demuxer wants to write; a pipeline hands the muxer access
    /// units, and uses [`write_unit_into`](Self::write_unit_into).
    pub fn write_pes_into(
        &mut self,
        pid: u16,
        data: &[u8],
        pts: Option<ClockTime>,
        dts: Option<ClockTime>,
        options: PesOptions,
        out: &mut [u8],
    ) -> Result<usize> {
        self.write_into(pid, data, Framing::AsGiven, pts, dts, options, out)
    }

    /// [`write_pes_into`](Self::write_pes_into) for one **access unit** of
    /// the track's stream: what [`TsMuxElement`](super::TsMuxElement) and
    /// [`write_buffer`](Self::write_buffer) write.
    ///
    /// The difference is the stream's framing. On an
    /// [`AacAdts`](TsMuxStreamType::AacAdts) track the unit must come out as
    /// ADTS (#361): one or more whole ADTS frames are written as they are;
    /// a raw access unit is given its header from the track's
    /// [`aac_config`](TsMuxTrack::with_aac_config); and a raw unit on a
    /// track that has none is an error, before anything is written — muxed
    /// as given it is a stream whose audio nothing can decode.
    pub fn write_unit_into(
        &mut self,
        pid: u16,
        data: &[u8],
        pts: Option<ClockTime>,
        dts: Option<ClockTime>,
        options: PesOptions,
        out: &mut [u8],
    ) -> Result<usize> {
        self.write_into(pid, data, Framing::Unit, pts, dts, options, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_into(
        &mut self,
        pid: u16,
        data: &[u8],
        framing: Framing,
        pts: Option<ClockTime>,
        dts: Option<ClockTime>,
        options: PesOptions,
        out: &mut [u8],
    ) -> Result<usize> {
        // Find track. Three facts are wanted from it; cloning it for them
        // copied its descriptors, per access unit.
        let track = self
            .config
            .tracks
            .iter()
            .find(|t| t.pid == pid)
            .ok_or_else(|| Error::Element(format!("Unknown PID: {}", pid)))?;
        let (stream_id, is_video, is_pcr_pid) = (
            track.stream_id,
            track.stream_type.is_video(),
            track.is_pcr_pid,
        );
        let adts_header = match framing {
            Framing::AsGiven => None,
            Framing::Unit => adts_header(track, data)?,
        };
        if out.len() < Self::pes_bound(data.len()) {
            return Err(Error::Element(format!(
                "TsMux: {} bytes of output for an access unit of {} — it may need {}",
                out.len(),
                data.len(),
                Self::pes_bound(data.len())
            )));
        }

        // Ensure track state exists
        self.track_states.entry(pid).or_default();

        let mut written = 0;
        let entry_point = options.random_access && is_video;

        // Check if we should write PSI
        if self.config.include_psi && (!self.psi_written || self.should_write_psi() || entry_point)
        {
            self.write_psi_into(out);
            written = PSI_BYTES;
        }

        // The PES header, on the stack, and behind it the unit's ADTS
        // header when the muxer writes one; the payload stays where it is.
        let prefix_len = adts_header.map_or(0, |h| h.len());
        let (pes, pes_len) = pes_header(stream_id, is_video, prefix_len + data.len(), pts, dts);
        let mut header = [0u8; PES_HEADER_MAX + adts::HEADER_LEN];
        header[..pes_len].copy_from_slice(&pes[..pes_len]);
        if let Some(adts_header) = adts_header {
            header[pes_len..pes_len + prefix_len].copy_from_slice(&adts_header);
        }
        let header_len = pes_len + prefix_len;

        // The PCR is a *decode*-time clock: with reordering the PTS runs ahead
        // of the DTS, and a PCR taken from it would tell the receiver the
        // access unit is already late.
        let clock = dts.or(pts);
        let pcr = (is_pcr_pid && (entry_point || self.should_write_pcr(clock)))
            .then_some(clock)
            .flatten();

        // Split the PES — header, then payload — into TS packets
        written += self.packetize_pes(
            pid,
            &header[..header_len],
            data,
            pcr,
            options.random_access,
            &mut out[written..],
        );

        self.stats.pes_packets += 1;
        Ok(written)
    }

    /// Split a PES packet into TS packets, written into `out`. Returns the
    /// bytes written.
    ///
    /// The PES is `header` followed by `payload`: two slices, read in turn,
    /// so that the access unit is never copied to be put after its header.
    ///
    /// The first packet carries the adaptation-field signalling (`pcr`,
    /// `random_access`); the last carries whatever stuffing the PES needs to
    /// end on a packet boundary. They can be the same packet, and the stuffing
    /// always goes **inside the adaptation field** — bytes after the payload
    /// are payload, so padding a short PES there appended `0xFF` to the access
    /// unit itself whenever its first packet also held a PCR (#344).
    fn packetize_pes(
        &mut self,
        pid: u16,
        header: &[u8],
        payload: &[u8],
        pcr: Option<ClockTime>,
        random_access: bool,
        out: &mut [u8],
    ) -> usize {
        let total = header.len() + payload.len();
        let mut written = 0;
        let mut offset = 0;
        let mut first_packet = true;

        while offset < total {
            let packet = &mut out[written..written + TS_PACKET_SIZE];
            packet.fill(0xFF);

            // Get continuity counter
            let state = self.track_states.get_mut(&pid).unwrap();
            let cc = state.continuity_counter;
            state.continuity_counter = (state.continuity_counter + 1) & 0x0F;
            let discontinuity = first_packet && std::mem::take(&mut state.discontinuity);

            // TS header
            packet[0] = SYNC_BYTE;
            let pusi = if first_packet { 0x40 } else { 0x00 };
            packet[1] = pusi | ((pid >> 8) as u8 & 0x1F);
            packet[2] = (pid & 0xFF) as u8;

            // What the adaptation field has to say, before any stuffing.
            let pcr = if first_packet { pcr } else { None };
            let mut flags = 0u8;
            if pcr.is_some() {
                flags |= 0x10;
            }
            if first_packet && random_access {
                flags |= 0x40;
            }
            if discontinuity {
                flags |= 0x80;
            }
            // Bytes after the length byte: the flags byte, then the PCR.
            let signalled = match (flags, pcr) {
                (0, _) => 0,
                (_, Some(_)) => 1 + 6,
                (_, None) => 1,
            };

            let remaining = total - offset;
            let unpadded = if signalled > 0 { 1 + signalled } else { 0 };
            let shortfall = (MAX_PAYLOAD_SIZE - unpadded).saturating_sub(remaining);
            // The whole field, length byte included. A lone byte of stuffing
            // is a field of length zero, which has no flags byte at all.
            let field = unpadded + shortfall;

            if field == 0 {
                packet[3] = 0x10 | (cc & 0x0F); // payload only
            } else {
                packet[3] = 0x30 | (cc & 0x0F); // adaptation field + payload
                packet[4] = (field - 1) as u8;
                if field > 1 {
                    packet[5] = flags;
                }
                if let Some(pcr) = pcr {
                    let ticks = pcr.nanos() as u128 * CLOCK_27MHZ as u128 / 1_000_000_000;
                    // 33 bits of 90 kHz base, 6 reserved, 9 of 27 MHz extension.
                    let pcr_base = (ticks / 300) as u64 & 0x1_FFFF_FFFF;
                    let pcr_ext = (ticks % 300) as u16;
                    packet[6] = (pcr_base >> 25) as u8;
                    packet[7] = (pcr_base >> 17) as u8;
                    packet[8] = (pcr_base >> 9) as u8;
                    packet[9] = (pcr_base >> 1) as u8;
                    packet[10] =
                        ((pcr_base & 0x01) << 7) as u8 | 0x7E | ((pcr_ext >> 8) as u8 & 0x01);
                    packet[11] = (pcr_ext & 0xFF) as u8;

                    self.stats.pcr_count += 1;
                    self.last_pcr = Some(pcr.nanos());
                }
                // Everything between the signalled bytes and the payload is
                // stuffing, and the packet was initialised to 0xFF.
            }

            let payload_start = 4 + field;
            let copy_len = remaining.min(TS_PACKET_SIZE - payload_start);
            // From the header while there is header left, then the payload.
            let mut at = payload_start;
            let mut from = offset;
            if from < header.len() {
                let part = (header.len() - from).min(copy_len);
                packet[at..at + part].copy_from_slice(&header[from..from + part]);
                at += part;
                from += part;
            }
            let rest = payload_start + copy_len - at;
            if rest > 0 {
                let start = from - header.len();
                packet[at..at + rest].copy_from_slice(&payload[start..start + rest]);
            }
            debug_assert_eq!(payload_start + copy_len, TS_PACKET_SIZE);

            written += TS_PACKET_SIZE;
            offset += copy_len;
            first_packet = false;

            self.stats.packets_written += 1;
            self.stats.bytes_written += TS_PACKET_SIZE as u64;
            self.packet_counter += 1;
        }

        written
    }

    /// The stream's timeline breaks here (#379): what is written next is on
    /// a new time base.
    ///
    /// The transport stream says so the way ISO/IEC 13818-1 has it say so.
    /// The first packet of every PID from here on sets the adaptation
    /// field's `discontinuity_indicator`. On the PCR PID that packet carries
    /// a fresh PCR, the first sample of the new clock: the PCR schedule is
    /// restarted, because it measured the interval from the old clock's
    /// last sample, and after a backward jump it wrote no PCR at all until
    /// the new timeline caught up with the old one. PAT and PMT are written
    /// again ahead of the next PES, because a reader that starts at the
    /// break (an HLS segment cut there) needs them. The continuity counters
    /// carry on: the packets are continuous, only the clock is not.
    pub fn discontinuity(&mut self) {
        for state in self.track_states.values_mut() {
            state.discontinuity = true;
        }
        self.last_pcr = None;
        self.psi_written = false;
    }

    /// Check if we should write PCR based on interval.
    fn should_write_pcr(&self, pts: Option<ClockTime>) -> bool {
        match (self.last_pcr, pts) {
            (Some(last), Some(current)) => {
                let elapsed_ns = current.nanos().saturating_sub(last);
                let interval_ns = self.config.pcr_interval_ms * 1_000_000;
                elapsed_ns >= interval_ns
            }
            (None, Some(_)) => true, // First PCR
            _ => false,
        }
    }

    /// Check if we should write PSI based on interval.
    fn should_write_psi(&self) -> bool {
        if self.config.psi_interval == 0 {
            return false;
        }
        self.packet_counter >= self.config.psi_interval
    }

    /// Reset the muxer state.
    pub fn reset(&mut self) {
        for state in self.track_states.values_mut() {
            state.continuity_counter = 0;
        }
        self.pat_cc = 0;
        self.pmt_cc = 0;
        self.stats = TsMuxStats::default();
        self.last_pcr = None;
        self.packet_counter = 0;
        self.psi_written = false;
    }

    /// Write a Buffer as PES data.
    ///
    /// PTS, DTS and the entry-point flag come from the buffer's metadata. On a
    /// video or audio track a PTS of zero is a time and only
    /// [`ClockTime::NONE`] means "no timestamp"; on a data track zero still
    /// reads as unstamped, which is what asynchronous KLV wants. A DTS is
    /// written only when it is set, non-zero and earlier than the PTS.
    ///
    /// The buffer is one access unit of the track's stream, written by
    /// [`write_unit_into`](Self::write_unit_into)'s rules.
    pub fn write_buffer(&mut self, pid: u16, buffer: &Buffer) -> Result<Vec<u8>> {
        let timed = self
            .config
            .tracks
            .iter()
            .find(|t| t.pid == pid)
            .is_some_and(|t| !t.stream_type.is_data());
        let (pts, dts) = pes_timestamps(buffer.metadata(), timed);
        let options = PesOptions {
            random_access: buffer.metadata().is_keyframe(),
        };
        let mut output = vec![0u8; Self::pes_bound(buffer.len())];
        let written =
            self.write_unit_into(pid, buffer.as_bytes(), pts, dts, options, &mut output)?;
        output.truncate(written);
        Ok(output)
    }
}

/// What [`TsMux::write_into`] may assume about the bytes it is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Framing {
    /// A PES payload, written as given.
    AsGiven,
    /// One access unit of the track's stream, which the muxer frames as the
    /// stream type says it must be.
    Unit,
}

/// The ADTS header to write ahead of `data` on `track`, if it needs one.
///
/// `None` for every track but [`AacAdts`](TsMuxStreamType::AacAdts), and on
/// that one for a unit that is already ADTS — whole frames, one or several,
/// nothing left over. A raw unit takes its header from the track's
/// configuration, or is refused: see [`TsMux::write_unit_into`].
fn adts_header(track: &TsMuxTrack, data: &[u8]) -> Result<Option<[u8; adts::HEADER_LEN]>> {
    if track.stream_type != TsMuxStreamType::AacAdts || is_adts(data) {
        return Ok(None);
    }
    let Some(config) = track.aac_config else {
        return Err(Error::Element(format!(
            "TsMux: PID {} is ADTS AAC (stream type 0x0F), and this {}-byte access unit \
             is not an ADTS frame. Give the track the stream's configuration \
             (TsMuxTrack::with_aac_config, e.g. from AacEncoder::adts_config) so the muxer \
             writes each header, or feed it ADTS frames (AacEncoder::adts)",
            track.pid,
            data.len()
        )));
    };
    config.header(data.len()).map(Some).ok_or_else(|| {
        Error::Element(format!(
            "TsMux: PID {}: an ADTS header cannot describe a {}-byte access unit of {config:?}",
            track.pid,
            data.len()
        ))
    })
}

/// Whether `data` is one or more whole ADTS frames and nothing else.
///
/// A raw access unit cannot pass for one by accident: it would have to open
/// with twelve set bits, a valid header after them, and its length would
/// have to come out at exactly the header's frame length.
fn is_adts(data: &[u8]) -> bool {
    let mut frames = adts::frames(data);
    let whole = frames.by_ref().count();
    whole > 0 && frames.remainder().is_empty()
}

/// Per-access-unit signalling for [`TsMux::write_pes_with`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PesOptions {
    /// This access unit is a decoder entry point: a video keyframe, or any
    /// audio frame.
    pub random_access: bool,
}

impl PesOptions {
    /// Options for an entry point.
    pub fn random_access() -> Self {
        Self {
            random_access: true,
        }
    }
}

/// The PES timestamps a buffer's metadata declares.
///
/// **On a video or audio track (`timed`), zero is a time.** Both this and the
/// element used to test `nanos() > 0`, so the first access unit of every
/// stream that starts at zero — which is every stream a test source or an
/// encoder produces — went out with no PTS and therefore no PCR, and a
/// receiver had neither a clock nor a presentation time until the second
/// frame (#344). Only [`ClockTime::NONE`] means "no timestamp" there.
///
/// A data track keeps the old reading, because for it the ambiguity is real:
/// `Metadata::default().pts` is zero, so an unstamped KLV buffer and one
/// stamped at zero are the same bytes, and a PES with no PTS — asynchronous
/// metadata — is a legitimate thing to want.
///
/// The DTS is written only when it says something the PTS does not: set,
/// and strictly earlier. The field exists for streams that reorder. Zero is
/// a decode time like any other — `Metadata::dts` defaults to `NONE` (#357),
/// so an encoder that states none leaves none, and a reordered stream whose
/// first frame decodes at zero keeps that frame's DTS and takes its first
/// PCR from it.
pub(crate) fn pes_timestamps(
    metadata: &crate::metadata::Metadata,
    timed: bool,
) -> (Option<ClockTime>, Option<ClockTime>) {
    let pts = metadata
        .pts
        .to_option()
        .filter(|pts| timed || *pts > ClockTime::ZERO);
    let dts = metadata
        .dts
        .to_option()
        .filter(|dts| pts.is_some_and(|pts| *dts < pts));
    (pts, dts)
}

// ============================================================================
// Helper Functions
// ============================================================================

/// A pipeline timestamp in 90 kHz PES ticks, **rounded to the nearest**.
///
/// A tick is 11 111.1 ns, so most tick counts are not a whole number of
/// nanoseconds, and a demuxer has to truncate when it converts one back. If
/// the muxer truncates as well, the two errors add instead of cancelling:
/// 1920 ticks reads back as 21 333 333 ns, which floors to 1919 on the way
/// out again. Every `tsdemux → tsmux` pass moved every timestamp one tick
/// earlier (#342). Rounding here makes the round trip exact.
///
/// Wraps at 33 bits, as the field does.
fn to_90khz(time: ClockTime) -> u64 {
    let ticks = (time.nanos() as u128 * CLOCK_90KHZ as u128 + 500_000_000) / 1_000_000_000;
    ticks as u64 & 0x1_FFFF_FFFF
}

/// The most bytes a PES header takes here: start code and stream id (4),
/// length (2), flags (2), header length (1), PTS (5), DTS (5).
const PES_HEADER_MAX: usize = 19;

/// The tables as written: one packet of PAT, one of PMT.
const PSI_BYTES: usize = 2 * TS_PACKET_SIZE;

/// A PES header for an access unit of `payload_len` bytes, and its length.
///
/// On the stack: the access unit follows it in the stream, not in memory.
fn pes_header(
    stream_id: u8,
    is_video: bool,
    payload_len: usize,
    pts: Option<ClockTime>,
    dts: Option<ClockTime>,
) -> ([u8; PES_HEADER_MAX], usize) {
    let mut pes = [0u8; PES_HEADER_MAX];
    // PES start code (00 00 01) then stream ID
    pes[2] = 0x01;
    pes[3] = stream_id;

    // Calculate header extension length
    let has_pts = pts.is_some();
    let has_dts = dts.is_some() && pts.is_some();
    let header_data_length = if has_pts && has_dts {
        10 // PTS + DTS
    } else if has_pts {
        5 // PTS only
    } else {
        0
    };

    // PES packet length (0 = unbounded for video)
    let pes_packet_length = if is_video {
        0 // Unbounded for video
    } else {
        // 3 (header) + header_data_length + data length
        let len = 3 + header_data_length + payload_len;
        if len > 65535 {
            0 // Too large, use unbounded
        } else {
            len as u16
        }
    };
    pes[4] = (pes_packet_length >> 8) as u8;
    pes[5] = (pes_packet_length & 0xFF) as u8;

    // PES header flags
    // Byte 1: '10' + scrambling(2) + priority(1) + alignment(1) + copyright(1) + original(1)
    pes[6] = 0x80; // '10' + no scrambling, etc.

    // Byte 2: PTS_DTS_flags(2) + ESCR(1) + ES_rate(1) + DSM_trick(1) + additional_copy(1) + CRC(1) + extension(1)
    pes[7] = if has_pts && has_dts {
        0xC0 // Both PTS and DTS
    } else if has_pts {
        0x80 // PTS only
    } else {
        0x00 // Neither
    };

    // PES header data length
    pes[8] = header_data_length as u8;
    let mut len = 9;

    // Write PTS
    if let Some(pts_time) = pts {
        let pts_90khz = to_90khz(pts_time);
        // PTS with DTS flag (0011), or PTS only (0010)
        let marker = if has_dts { 0x03 } else { 0x02 };
        pes[len..len + 5].copy_from_slice(&encode_timestamp(pts_90khz, marker));
        len += 5;
    }

    // Write DTS
    if let Some(dts_time) = dts
        && has_pts
    {
        let dts_90khz = to_90khz(dts_time);
        pes[len..len + 5].copy_from_slice(&encode_timestamp(dts_90khz, 0x01));
        len += 5;
    }

    (pes, len)
}

/// Encode a 33-bit timestamp for PES header.
fn encode_timestamp(ts: u64, marker: u8) -> [u8; 5] {
    let mut bytes = [0u8; 5];

    // Format: marker(4) + ts[32:30](3) + 1 + ts[29:15](15) + 1 + ts[14:0](15) + 1
    bytes[0] = (marker << 4) | (((ts >> 30) & 0x07) as u8) << 1 | 0x01;
    bytes[1] = ((ts >> 22) & 0xFF) as u8;
    bytes[2] = (((ts >> 15) & 0x7F) << 1) as u8 | 0x01;
    bytes[3] = ((ts >> 7) & 0xFF) as u8;
    bytes[4] = (((ts & 0x7F) << 1) | 0x01) as u8;

    bytes
}

/// CRC32 calculation for MPEG-TS PSI tables.
fn crc32_mpeg(data: &[u8]) -> u32 {
    const CRC_TABLE: [u32; 256] = [
        0x00000000, 0x04c11db7, 0x09823b6e, 0x0d4326d9, 0x130476dc, 0x17c56b6b, 0x1a864db2,
        0x1e475005, 0x2608edb8, 0x22c9f00f, 0x2f8ad6d6, 0x2b4bcb61, 0x350c9b64, 0x31cd86d3,
        0x3c8ea00a, 0x384fbdbd, 0x4c11db70, 0x48d0c6c7, 0x4593e01e, 0x4152fda9, 0x5f15adac,
        0x5bd4b01b, 0x569796c2, 0x52568b75, 0x6a1936c8, 0x6ed82b7f, 0x639b0da6, 0x675a1011,
        0x791d4014, 0x7ddc5da3, 0x709f7b7a, 0x745e66cd, 0x9823b6e0, 0x9ce2ab57, 0x91a18d8e,
        0x95609039, 0x8b27c03c, 0x8fe6dd8b, 0x82a5fb52, 0x8664e6e5, 0xbe2b5b58, 0xbaea46ef,
        0xb7a96036, 0xb3687d81, 0xad2f2d84, 0xa9ee3033, 0xa4ad16ea, 0xa06c0b5d, 0xd4326d90,
        0xd0f37027, 0xddb056fe, 0xd9714b49, 0xc7361b4c, 0xc3f706fb, 0xceb42022, 0xca753d95,
        0xf23a8028, 0xf6fb9d9f, 0xfbb8bb46, 0xff79a6f1, 0xe13ef6f4, 0xe5ffeb43, 0xe8bccd9a,
        0xec7dd02d, 0x34867077, 0x30476dc0, 0x3d044b19, 0x39c556ae, 0x278206ab, 0x23431b1c,
        0x2e003dc5, 0x2ac12072, 0x128e9dcf, 0x164f8078, 0x1b0ca6a1, 0x1fcdbb16, 0x018aeb13,
        0x054bf6a4, 0x0808d07d, 0x0cc9cdca, 0x7897ab07, 0x7c56b6b0, 0x71159069, 0x75d48dde,
        0x6b93dddb, 0x6f52c06c, 0x6211e6b5, 0x66d0fb02, 0x5e9f46bf, 0x5a5e5b08, 0x571d7dd1,
        0x53dc6066, 0x4d9b3063, 0x495a2dd4, 0x44190b0d, 0x40d816ba, 0xaca5c697, 0xa864db20,
        0xa527fdf9, 0xa1e6e04e, 0xbfa1b04b, 0xbb60adfc, 0xb6238b25, 0xb2e29692, 0x8aad2b2f,
        0x8e6c3698, 0x832f1041, 0x87ee0df6, 0x99a95df3, 0x9d684044, 0x902b669d, 0x94ea7b2a,
        0xe0b41de7, 0xe4750050, 0xe9362689, 0xedf73b3e, 0xf3b06b3b, 0xf771768c, 0xfa325055,
        0xfef34de2, 0xc6bcf05f, 0xc27dede8, 0xcf3ecb31, 0xcbffd686, 0xd5b88683, 0xd1799b34,
        0xdc3abded, 0xd8fba05a, 0x690ce0ee, 0x6dcdfd59, 0x608edb80, 0x644fc637, 0x7a089632,
        0x7ec98b85, 0x738aad5c, 0x774bb0eb, 0x4f040d56, 0x4bc510e1, 0x46863638, 0x42472b8f,
        0x5c007b8a, 0x58c1663d, 0x558240e4, 0x51435d53, 0x251d3b9e, 0x21dc2629, 0x2c9f00f0,
        0x285e1d47, 0x36194d42, 0x32d850f5, 0x3f9b762c, 0x3b5a6b9b, 0x0315d626, 0x07d4cb91,
        0x0a97ed48, 0x0e56f0ff, 0x1011a0fa, 0x14d0bd4d, 0x19939b94, 0x1d528623, 0xf12f560e,
        0xf5ee4bb9, 0xf8ad6d60, 0xfc6c70d7, 0xe22b20d2, 0xe6ea3d65, 0xeba91bbc, 0xef68060b,
        0xd727bbb6, 0xd3e6a601, 0xdea580d8, 0xda649d6f, 0xc423cd6a, 0xc0e2d0dd, 0xcda1f604,
        0xc960ebb3, 0xbd3e8d7e, 0xb9ff90c9, 0xb4bcb610, 0xb07daba7, 0xae3afba2, 0xaafbe615,
        0xa7b8c0cc, 0xa379dd7b, 0x9b3660c6, 0x9ff77d71, 0x92b45ba8, 0x9675461f, 0x8832161a,
        0x8cf30bad, 0x81b02d74, 0x857130c3, 0x5d8a9099, 0x594b8d2e, 0x5408abf7, 0x50c9b640,
        0x4e8ee645, 0x4a4ffbf2, 0x470cdd2b, 0x43cdc09c, 0x7b827d21, 0x7f436096, 0x7200464f,
        0x76c15bf8, 0x68860bfd, 0x6c47164a, 0x61043093, 0x65c52d24, 0x119b4be9, 0x155a565e,
        0x18197087, 0x1cd86d30, 0x029f3d35, 0x065e2082, 0x0b1d065b, 0x0fdc1bec, 0x3793a651,
        0x3352bbe6, 0x3e119d3f, 0x3ad08088, 0x2497d08d, 0x2056cd3a, 0x2d15ebe3, 0x29d4f654,
        0xc5a92679, 0xc1683bce, 0xcc2b1d17, 0xc8ea00a0, 0xd6ad50a5, 0xd26c4d12, 0xdf2f6bcb,
        0xdbee767c, 0xe3a1cbc1, 0xe760d676, 0xea23f0af, 0xeee2ed18, 0xf0a5bd1d, 0xf464a0aa,
        0xf9278673, 0xfde69bc4, 0x89b8fd09, 0x8d79e0be, 0x803ac667, 0x84fbdbd0, 0x9abc8bd5,
        0x9e7d9662, 0x933eb0bb, 0x97ffad0c, 0xafb010b1, 0xab710d06, 0xa6322bdf, 0xa2f33668,
        0xbcb4666d, 0xb8757bda, 0xb5365d03, 0xb1f740b4,
    ];

    let mut crc = 0xFFFFFFFFu32;
    for &byte in data {
        crc = CRC_TABLE[((crc >> 24) as u8 ^ byte) as usize] ^ (crc << 8);
    }
    crc
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ts_mux_creation() {
        let config =
            TsMuxConfig::new().add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video());
        let mux = TsMux::new(config);
        assert_eq!(mux.stats().packets_written, 0);
    }

    #[test]
    fn test_ts_stream_type_codes() {
        assert_eq!(TsMuxStreamType::H264.stream_type_code(), 0x1B);
        assert_eq!(TsMuxStreamType::H265.stream_type_code(), 0x24);
        assert_eq!(TsMuxStreamType::AacAdts.stream_type_code(), 0x0F);
        assert_eq!(TsMuxStreamType::Klv.stream_type_code(), 0x15);
        assert_eq!(TsMuxStreamType::PrivateData.stream_type_code(), 0x06);
    }

    #[test]
    fn test_ts_stream_type_classification() {
        assert!(TsMuxStreamType::H264.is_video());
        assert!(TsMuxStreamType::H265.is_video());
        assert!(!TsMuxStreamType::H264.is_audio());
        assert!(!TsMuxStreamType::H264.is_data());

        assert!(TsMuxStreamType::AacAdts.is_audio());
        assert!(!TsMuxStreamType::AacAdts.is_video());

        assert!(TsMuxStreamType::Klv.is_data());
        assert!(TsMuxStreamType::PrivateData.is_data());
    }

    #[test]
    fn test_ts_track_builder() {
        let track = TsMuxTrack::new(256, TsMuxStreamType::H264)
            .video()
            .with_pcr();

        assert_eq!(track.pid, 256);
        assert_eq!(track.stream_id, 0xE0);
        assert!(track.is_pcr_pid);
    }

    #[test]
    fn test_ts_mux_write_psi() {
        let config =
            TsMuxConfig::new().add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video());
        let mut mux = TsMux::new(config);

        let psi = mux.write_psi();

        // Should have PAT + PMT (2 packets × 188 bytes)
        assert_eq!(psi.len(), TS_PACKET_SIZE * 2);

        // Check sync bytes
        assert_eq!(psi[0], SYNC_BYTE);
        assert_eq!(psi[188], SYNC_BYTE);

        assert_eq!(mux.stats().pat_packets, 1);
        assert_eq!(mux.stats().pmt_packets, 1);
    }

    #[test]
    fn test_ts_mux_write_pes() {
        let config =
            TsMuxConfig::new().add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video());
        let mut mux = TsMux::new(config);

        let data = vec![0x00, 0x00, 0x00, 0x01, 0x67]; // NAL start + SPS
        let pts = ClockTime::from_millis(1000);

        let ts_data = mux.write_pes(256, &data, Some(pts), None).unwrap();

        // Should have at least PSI + 1 PES packet
        assert!(ts_data.len() >= TS_PACKET_SIZE * 3);

        // All packets should have sync byte
        for i in (0..ts_data.len()).step_by(TS_PACKET_SIZE) {
            assert_eq!(ts_data[i], SYNC_BYTE);
        }
    }

    #[test]
    fn test_ts_mux_multiple_tracks() {
        let config = TsMuxConfig::new()
            .add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video())
            .add_track(TsMuxTrack::new(257, TsMuxStreamType::Klv).private_data());

        let mut mux = TsMux::new(config);

        // Write video
        let video_data = vec![0x00, 0x00, 0x00, 0x01, 0x67];
        let _ = mux.write_pes(256, &video_data, Some(ClockTime::from_millis(0)), None);

        // Write KLV
        let klv_data = vec![0x06, 0x0E, 0x2B]; // KLV key start
        let _ = mux.write_pes(257, &klv_data, Some(ClockTime::from_millis(0)), None);

        assert_eq!(mux.stats().pes_packets, 2);
    }

    #[test]
    fn test_ts_mux_reset() {
        let config =
            TsMuxConfig::new().add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video());
        let mut mux = TsMux::new(config);

        // Write some data
        let _ = mux.write_pes(
            256,
            &[0x00, 0x00, 0x01],
            Some(ClockTime::from_millis(0)),
            None,
        );

        assert!(mux.stats().packets_written > 0);

        mux.reset();

        assert_eq!(mux.stats().packets_written, 0);
        assert_eq!(mux.stats().pes_packets, 0);
    }

    #[test]
    fn test_ts_mux_config_pcr_pid() {
        let config = TsMuxConfig::new()
            .add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video())
            .add_track(TsMuxTrack::new(257, TsMuxStreamType::AacAdts).audio());

        // Video track should be PCR PID by default
        assert_eq!(config.pcr_pid(), Some(256));
    }

    #[test]
    fn test_timestamp_encoding() {
        // Test encoding 90kHz timestamp
        let ts: u64 = 90_000; // 1 second at 90kHz
        let encoded = encode_timestamp(ts, 0x02); // PTS only marker

        // Verify marker bits
        assert_eq!(encoded[0] & 0xF0, 0x20);
        // Verify marker bits (0x01) at specific positions
        assert_eq!(encoded[0] & 0x01, 0x01);
        assert_eq!(encoded[2] & 0x01, 0x01);
        assert_eq!(encoded[4] & 0x01, 0x01);
    }

    #[test]
    fn test_crc32_mpeg() {
        // Known CRC test vector for PAT-like data
        let data = [
            0x00, 0xB0, 0x0D, 0x00, 0x01, 0xC1, 0x00, 0x00, 0x00, 0x01, 0xE0, 0x10,
        ];
        let crc = crc32_mpeg(&data);
        // CRC should be non-zero for non-trivial data
        assert_ne!(crc, 0);
    }

    #[test]
    fn test_ts_mux_large_pes() {
        let config =
            TsMuxConfig::new().add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video());
        let mut mux = TsMux::new(config);

        // Large frame that requires multiple TS packets
        let large_data = vec![0xAB; 1000];
        let ts_data = mux
            .write_pes(256, &large_data, Some(ClockTime::from_millis(0)), None)
            .unwrap();

        // Should produce multiple packets
        let packet_count = ts_data.len() / TS_PACKET_SIZE;
        assert!(packet_count > 5); // At least PSI + multiple PES packets
    }

    // ------------------------------------------------------------------
    // #344: what a reader that starts mid-stream needs
    // ------------------------------------------------------------------

    const VIDEO: u16 = 256;
    const AUDIO: u16 = 257;
    const KLV: u16 = 258;

    fn av_mux(psi_interval: u32) -> TsMux {
        TsMux::new(
            TsMuxConfig::new()
                .add_track(TsMuxTrack::new(VIDEO, TsMuxStreamType::H264).video())
                .add_track(TsMuxTrack::new(AUDIO, TsMuxStreamType::AacAdts).audio())
                .add_track(TsMuxTrack::new(KLV, TsMuxStreamType::Klv).private_data())
                .psi_interval(psi_interval),
        )
    }

    /// One parsed transport packet: just the fields these tests assert on.
    struct Packet<'a> {
        pid: u16,
        pusi: bool,
        /// The adaptation field's flags byte, when the field has one.
        flags: Option<u8>,
        payload: &'a [u8],
    }

    fn packets(ts: &[u8]) -> Vec<Packet<'_>> {
        assert_eq!(
            ts.len() % TS_PACKET_SIZE,
            0,
            "not a whole number of packets"
        );
        ts.as_chunks::<TS_PACKET_SIZE>()
            .0
            .iter()
            .map(|p| {
                assert_eq!(p[0], SYNC_BYTE);
                let has_field = p[3] & 0x20 != 0;
                let field = if has_field { 1 + p[4] as usize } else { 0 };
                Packet {
                    pid: (u16::from(p[1] & 0x1F) << 8) | u16::from(p[2]),
                    pusi: p[1] & 0x40 != 0,
                    flags: (has_field && p[4] > 0).then(|| p[5]),
                    payload: &p[4 + field..],
                }
            })
            .collect()
    }

    /// The elementary-stream bytes carried on `pid`: every payload joined,
    /// with each PES header removed.
    fn elementary(ts: &[u8], pid: u16) -> Vec<u8> {
        let mut out = Vec::new();
        for p in packets(ts).into_iter().filter(|p| p.pid == pid) {
            if p.pusi {
                let header = 9 + p.payload[8] as usize;
                out.extend_from_slice(&p.payload[header..]);
            } else {
                out.extend_from_slice(p.payload);
            }
        }
        out
    }

    fn pat_count(ts: &[u8]) -> usize {
        packets(ts).iter().filter(|p| p.pid == 0).count()
    }

    /// The interval is "packets since the last PSI". The counter was only ever
    /// zeroed by `reset()`, so past the first interval it stayed above the
    /// threshold and PAT/PMT preceded every single PES.
    #[test]
    fn the_psi_interval_counts_from_the_last_psi() {
        let mut mux = av_mux(20);
        let mut ts = Vec::new();
        // 100 one-packet PES on the audio PID: 100 packets, so 5 intervals.
        for i in 0..100u64 {
            let pts = ClockTime::from_millis(i * 20);
            ts.extend(mux.write_pes(AUDIO, &[0xAA; 100], Some(pts), None).unwrap());
        }
        let pats = pat_count(&ts);
        assert!(
            (5..=6).contains(&pats),
            "100 packets at an interval of 20 is five or six tables, not {pats}"
        );
    }

    /// A PES shorter than one packet, on a packet that also carries a PCR. The
    /// space left over must be adaptation-field stuffing: it used to be 0xFF
    /// written after the payload, which made it part of the access unit.
    #[test]
    fn a_short_pes_with_a_pcr_does_not_grow_a_tail() {
        let mut mux = av_mux(0);
        let au = [0, 0, 0, 1, 0x41, 0x9A, 0x00, 0x10];
        let ts = mux
            .write_pes(VIDEO, &au, Some(ClockTime::from_millis(40)), None)
            .unwrap();

        let video: Vec<_> = packets(&ts)
            .into_iter()
            .filter(|p| p.pid == VIDEO)
            .collect();
        assert_eq!(video.len(), 1);
        assert_eq!(video[0].flags.map(|f| f & 0x10), Some(0x10), "PCR flag");
        assert_eq!(
            elementary(&ts, VIDEO),
            au,
            "the access unit must come back byte for byte"
        );
    }

    /// Every stuffing length from none to a whole packet, with and without a
    /// PCR in the same packet: the elementary stream always round-trips.
    #[test]
    fn stuffing_never_reaches_the_payload_at_any_length() {
        for len in 1..=400usize {
            let mut mux = av_mux(0);
            let au: Vec<u8> = (0..len).map(|i| (i % 250) as u8).collect();
            // Video carries the PCR; audio never does.
            for pid in [VIDEO, AUDIO] {
                let ts = mux
                    .write_pes(pid, &au, Some(ClockTime::from_millis(40)), None)
                    .unwrap();
                assert_eq!(elementary(&ts, pid), au, "pid {pid}, {len} bytes");
            }
        }
    }

    /// Zero is a time. The first access unit of a stream that starts at zero
    /// used to go out with no PTS, and so with no PCR either.
    #[test]
    fn an_access_unit_at_zero_has_a_pts_and_a_pcr() {
        use crate::metadata::Metadata;

        let video = Metadata::from_pts(ClockTime::ZERO);
        assert_eq!(
            pes_timestamps(&video, true),
            (Some(ClockTime::ZERO), None),
            "a default DTS of zero is not a decode time"
        );

        let mut mux = av_mux(0);
        let ts = mux
            .write_pes(VIDEO, &[0, 0, 0, 1, 0x65], Some(ClockTime::ZERO), None)
            .unwrap();
        let first = packets(&ts).into_iter().find(|p| p.pid == VIDEO).unwrap();
        assert_eq!(first.flags.map(|f| f & 0x10), Some(0x10), "PCR at zero");
        assert_eq!(first.payload[7] & 0x80, 0x80, "PTS flag in the PES header");
        assert_eq!(mux.stats().pcr_count, 1);
    }

    /// A data track keeps "zero means unstamped" — asynchronous KLV is a PES
    /// with no PTS, and an unstamped buffer is indistinguishable from one at
    /// zero.
    #[test]
    fn an_unstamped_data_buffer_stays_asynchronous() {
        use crate::metadata::Metadata;

        assert_eq!(pes_timestamps(&Metadata::new(), false), (None, None));
        let stamped = Metadata::from_pts(ClockTime::from_millis(80));
        assert_eq!(
            pes_timestamps(&stamped, false),
            (Some(ClockTime::from_millis(80)), None)
        );
    }

    /// A DTS is written when the stream reorders, and only then.
    #[test]
    fn a_dts_is_written_only_when_it_differs() {
        use crate::metadata::Metadata;

        let pts = ClockTime::from_millis(120);
        let same = Metadata::from_pts(pts).with_dts(pts);
        assert_eq!(pes_timestamps(&same, true), (Some(pts), None));

        let earlier = ClockTime::from_millis(40);
        let reordered = Metadata::from_pts(pts).with_dts(earlier);
        assert_eq!(pes_timestamps(&reordered, true), (Some(pts), Some(earlier)));
    }

    /// Zero is a decode time, and "nothing said" is not zero (#357). The
    /// two used to be one value — `Metadata::dts` defaulted to zero — so a
    /// reordered stream lost the DTS of the one frame that decodes at zero,
    /// its first, and took its first PCR from that frame's PTS instead.
    #[test]
    fn a_decode_time_of_zero_is_written_and_none_is_not() {
        use crate::metadata::Metadata;

        let pts = ClockTime::from_millis(80);
        let first = Metadata::from_pts(pts).with_dts(ClockTime::ZERO);
        assert_eq!(
            pes_timestamps(&first, true),
            (Some(pts), Some(ClockTime::ZERO))
        );
        // What every encoder in the tree emits: a PTS and no word on
        // decode order.
        assert_eq!(
            pes_timestamps(&Metadata::from_pts(pts), true),
            (Some(pts), None)
        );
    }

    /// The whole point of #344 at this layer: with head-only PSI (the default)
    /// a video entry point still gets PAT, PMT and a PCR in front of it, and
    /// says so in its adaptation field.
    #[test]
    fn a_video_entry_point_is_led_by_the_tables_and_announced() {
        let mut mux = av_mux(0);
        let mut head = Vec::new();
        for i in 0..5u64 {
            let pts = ClockTime::from_millis(i * 10);
            head.extend(
                mux.write_pes(VIDEO, &[0, 0, 0, 1, 0x41], Some(pts), None)
                    .unwrap(),
            );
        }
        assert_eq!(pat_count(&head), 1, "head-only PSI: one table, at the head");
        let pcrs_before = mux.stats().pcr_count;

        // 10 ms after the last PCR: the 40 ms interval alone would not send one.
        let ts = mux
            .write_pes_with(
                VIDEO,
                &[0, 0, 0, 1, 0x65],
                Some(ClockTime::from_millis(50)),
                None,
                PesOptions::random_access(),
            )
            .unwrap();
        let p = packets(&ts);
        assert_eq!(p[0].pid, 0, "PAT first");
        assert_eq!(p[1].pid, PMT_PID_DEFAULT, "then PMT");
        assert_eq!(p[2].pid, VIDEO);
        assert!(p[2].pusi);
        let flags = p[2].flags.expect("an adaptation field with flags");
        assert_eq!(flags & 0x40, 0x40, "random_access_indicator");
        assert_eq!(flags & 0x10, 0x10, "a PCR, whatever the interval says");
        assert_eq!(mux.stats().pcr_count, pcrs_before + 1);
        assert_eq!(elementary(&ts, VIDEO), [0, 0, 0, 1, 0x65]);
    }

    /// Write `data` as one access unit, as a pipeline does.
    fn unit(mux: &mut TsMux, pid: u16, data: &[u8]) -> Result<Vec<u8>> {
        let mut out = vec![0u8; TsMux::pes_bound(data.len())];
        let written = mux.write_unit_into(
            pid,
            data,
            Some(ClockTime::ZERO),
            None,
            PesOptions::random_access(),
            &mut out,
        )?;
        out.truncate(written);
        Ok(out)
    }

    /// The opening bytes of an AAC-LC channel pair element: an access unit
    /// as an MP4 muxer stores it, with no header.
    const RAW_AAC: [u8; 8] = [0x21, 0x10, 0x05, 0x00, 0xA0, 0x19, 0x33, 0x87];

    /// A raw AAC unit on an ADTS track is a stream nothing can decode
    /// (#361): refused before anything is written, naming both fixes. The
    /// PES path still writes what it is given — a demuxer's tests need it.
    #[test]
    fn a_raw_aac_unit_needs_the_track_configuration() {
        let mut mux = av_mux(0);
        let error = unit(&mut mux, AUDIO, &RAW_AAC).unwrap_err().to_string();
        assert!(
            error.contains("with_aac_config") && error.contains("AacEncoder::adts"),
            "{error}"
        );
        assert_eq!(mux.stats().packets_written, 0, "nothing written");
        assert!(mux.write_pes(AUDIO, &RAW_AAC, None, None).is_ok());
    }

    /// With the configuration a raw unit is given its header, and the PES
    /// length counts it; ADTS frames, one or several, go as they come.
    #[test]
    fn a_raw_aac_unit_is_given_its_header_and_a_frame_is_not() {
        let config = AdtsConfig::lc(48_000, 2).unwrap();
        let mut mux = TsMux::new(
            TsMuxConfig::new().add_track(
                TsMuxTrack::new(AUDIO, TsMuxStreamType::AacAdts)
                    .audio()
                    .with_aac_config(config),
            ),
        );
        let framed = [&config.header(RAW_AAC.len()).unwrap()[..], &RAW_AAC].concat();

        let ts = unit(&mut mux, AUDIO, &RAW_AAC).unwrap();
        assert_eq!(elementary(&ts, AUDIO), framed);
        let pes = packets(&ts).into_iter().find(|p| p.pid == AUDIO).unwrap();
        let length = usize::from(u16::from_be_bytes([pes.payload[4], pes.payload[5]]));
        assert_eq!(length, 3 + 5 + framed.len(), "PES_packet_length");

        let ts = unit(&mut mux, AUDIO, &framed).unwrap();
        assert_eq!(elementary(&ts, AUDIO), framed, "not framed twice");
        let two = [&framed[..], &framed].concat();
        let ts = unit(&mut mux, AUDIO, &two).unwrap();
        assert_eq!(elementary(&ts, AUDIO), two);
    }

    /// After a break every PID's next packet says so, the PCR PID's carries
    /// a PCR on the new clock — though it went backwards — and the tables
    /// come first (#379). Packets after those carry no indicator, and the
    /// continuity counters run on.
    #[test]
    fn a_discontinuity_is_announced_on_every_pid_once() {
        let mut mux = av_mux(0);
        let au = [0, 0, 0, 1, 0x41, 0x9A];
        let at = |ms| Some(ClockTime::from_millis(ms));
        let mut before = Vec::new();
        before.extend(mux.write_pes(VIDEO, &au, at(10_000), None).unwrap());
        before.extend(mux.write_pes(AUDIO, &[0xAA; 32], at(10_000), None).unwrap());

        mux.discontinuity();
        let mut after = Vec::new();
        after.extend(mux.write_pes(AUDIO, &[0xAA; 32], at(500), None).unwrap());
        after.extend(mux.write_pes(VIDEO, &au, at(500), None).unwrap());
        after.extend(mux.write_pes(VIDEO, &au, at(540), None).unwrap());
        after.extend(mux.write_pes(AUDIO, &[0xAA; 32], at(520), None).unwrap());

        let flagged = |ts: &[u8], pid| {
            packets(ts)
                .iter()
                .filter(|p| p.pid == pid && p.flags.is_some_and(|f| f & 0x80 != 0))
                .count()
        };
        assert_eq!((flagged(&before, VIDEO), flagged(&before, AUDIO)), (0, 0));
        assert_eq!(flagged(&after, VIDEO), 1);
        assert_eq!(flagged(&after, AUDIO), 1);
        assert_eq!(pat_count(&after), 1, "the tables, once, ahead of the break");
        assert_eq!(packets(&after)[0].pid, 0, "and first");

        // The first video packet after the break: the indicator and a PCR on
        // the new clock, 500 ms — the old clock was at 10 s.
        let first = packets(&after)
            .into_iter()
            .find(|p| p.pid == VIDEO)
            .unwrap();
        assert_eq!(first.flags.map(|f| f & 0x90), Some(0x90), "indicator + PCR");
        let ts = &after[..];
        let raw = ts
            .as_chunks::<TS_PACKET_SIZE>()
            .0
            .iter()
            .find(|p| ((u16::from(p[1] & 0x1F) << 8) | u16::from(p[2])) == VIDEO)
            .unwrap();
        let base = (u64::from(raw[6]) << 25)
            | (u64::from(raw[7]) << 17)
            | (u64::from(raw[8]) << 9)
            | (u64::from(raw[9]) << 1)
            | (u64::from(raw[10]) >> 7);
        assert_eq!(base, 500 * 90, "the PCR is the new clock's");

        // Continuity counters run on across the break.
        let all = [before, after].concat();
        let counters: Vec<u8> = all
            .as_chunks::<TS_PACKET_SIZE>()
            .0
            .iter()
            .filter(|p| ((u16::from(p[1] & 0x1F) << 8) | u16::from(p[2])) == VIDEO)
            .map(|p| p[3] & 0x0F)
            .collect();
        assert!(
            counters.windows(2).all(|w| w[1] == (w[0] + 1) & 0x0F),
            "{counters:?}"
        );
    }

    /// Audio entry points are announced but do not drag the tables along —
    /// every audio frame is one.
    #[test]
    fn an_audio_entry_point_does_not_repeat_the_tables() {
        let mut mux = av_mux(0);
        let mut ts = Vec::new();
        for i in 0..10u64 {
            let pts = ClockTime::from_millis(i * 21);
            ts.extend(
                mux.write_pes_with(
                    AUDIO,
                    &[0xFF; 64],
                    Some(pts),
                    None,
                    PesOptions::random_access(),
                )
                .unwrap(),
            );
        }
        assert_eq!(pat_count(&ts), 1);
        for p in packets(&ts).into_iter().filter(|p| p.pid == AUDIO) {
            assert_eq!(p.flags.map(|f| f & 0x40), Some(0x40));
        }
        assert_eq!(elementary(&ts, AUDIO), [0xFF; 640]);
    }

    /// A timestamp that came out of a TS goes back in as the same tick.
    #[test]
    fn pes_timestamps_round_trip_through_nanoseconds() {
        for ticks in [0u64, 1, 1919, 1920, 90_000, 123_456_789, (1 << 33) - 1] {
            // What a demuxer hands on: ticks → ns, truncated.
            let ns = (ticks as u128 * 1_000_000_000 / 90_000) as u64;
            assert_eq!(to_90khz(ClockTime::from_nanos(ns)), ticks);
        }
    }

    /// The PCR follows the decode clock. With reordering the PTS leads the
    /// DTS, and a PCR taken from it tells the receiver the frame is late.
    #[test]
    fn the_pcr_is_the_decode_time() {
        let mut mux = av_mux(0);
        let ts = mux
            .write_pes(
                VIDEO,
                &[0, 0, 0, 1, 0x41],
                Some(ClockTime::from_millis(200)),
                Some(ClockTime::from_millis(100)),
            )
            .unwrap();
        let p = ts
            .as_chunks::<TS_PACKET_SIZE>()
            .0
            .iter()
            .find(|p| (u16::from(p[1] & 0x1F) << 8 | u16::from(p[2])) == VIDEO)
            .unwrap();
        let base = (u64::from(p[6]) << 25)
            | (u64::from(p[7]) << 17)
            | (u64::from(p[8]) << 9)
            | (u64::from(p[9]) << 1)
            | (u64::from(p[10]) >> 7);
        assert_eq!(base, 100 * 90, "100 ms in 90 kHz ticks");
    }

    /// FNV-1a, enough to say "these are the same bytes".
    fn fingerprint(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }

    /// A stream with everything in it that changes what a packet looks
    /// like: access units that end short of, on and past a packet boundary,
    /// with and without a PCR in the first packet; reordered video (a DTS);
    /// audio with a bounded PES length; a data PES with no timestamp; the
    /// tables at the head, at entry points and — in the second muxer — on a
    /// packet-count interval.
    fn corpus(mux: &mut TsMux) -> Vec<u8> {
        const VIDEO: u16 = 256;
        const AUDIO: u16 = 257;
        const DATA: u16 = 258;
        let mut out = Vec::new();
        let payload = |len: usize, seed: usize| -> Vec<u8> {
            (0..len).map(|i| (i * 7 + seed * 13) as u8).collect()
        };
        let sizes = [
            1usize, 2, 150, 163, 164, 165, 170, 171, 175, 176, 177, 183, 184, 185, 367, 368, 369,
            1_000, 6_000, 40_000,
        ];
        for (n, len) in sizes.iter().enumerate() {
            let pts = ClockTime::from_millis(1_000 + n as u64 * 40);
            let dts = (n % 3 == 1).then(|| ClockTime::from_millis(960 + n as u64 * 40));
            let options = PesOptions {
                random_access: n % 5 == 0,
            };
            out.extend(
                mux.write_pes_with(VIDEO, &payload(*len, n), Some(pts), dts, options)
                    .unwrap(),
            );
            out.extend(
                mux.write_pes_with(
                    AUDIO,
                    &payload(len % 700 + 1, n + 100),
                    Some(pts),
                    None,
                    PesOptions::random_access(),
                )
                .unwrap(),
            );
            if n % 4 == 0 {
                out.extend(
                    mux.write_pes(DATA, &payload(len % 300 + 1, n + 200), None, None)
                        .unwrap(),
                );
            }
        }
        out
    }

    fn corpus_mux(psi_interval: u32) -> TsMux {
        TsMux::new(
            TsMuxConfig::new()
                .add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video())
                .add_track(TsMuxTrack::new(257, TsMuxStreamType::AacAdts).audio())
                .add_track(TsMuxTrack::new(258, TsMuxStreamType::Klv).private_data())
                .psi_interval(psi_interval),
        )
    }

    /// The muxer's output, pinned. It was taken from the muxer as it stood
    /// before packets were written straight into the caller's memory (#381)
    /// — a rewrite of every line that places a byte — and it is what says
    /// that rewrite changed where the bytes are put and not what they are.
    #[test]
    fn the_stream_is_byte_for_byte_what_it_was() {
        let head_only = corpus(&mut corpus_mux(0));
        let repeated = corpus(&mut corpus_mux(40));
        assert_eq!(
            (head_only.len(), fingerprint(&head_only)),
            (64_296, 0x29f8_b565_7ec7_4f7d)
        );
        assert_eq!(
            (repeated.len(), fingerprint(&repeated)),
            (65_048, 0x645b_3988_9191_4b09)
        );
    }
}
