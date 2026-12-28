//! Annex-B bitstream helpers: NAL units, parameter sets, and AVCC conversion.
//!
//! H.264 (and H.265) elementary streams are Annex-B: a sequence of NAL units,
//! each prefixed by a `00 00 01` or `00 00 00 01` start code. Every part of a
//! pipeline that touches an encoded stream ends up needing the same three
//! things — *is there an IDR in here*, *what are the SPS/PPS*, and *convert
//! between start codes and MP4's length prefixes* (both directions). They were reimplemented three
//! separate times in this crate and exported zero times, with the two most
//! useful ones stranded on an MP4 *file sink* behind the `mp4-demux` feature.
//!
//! This module is compiled unconditionally: it is byte-slice arithmetic, it
//! depends on no codec library, and a downstream crate must not have to enable
//! `h264` to ask whether a packet it received is a keyframe.
//!
//! # Example
//!
//! ```rust
//! use parallax_core::codec::annexb;
//!
//! // start code, SPS (nal type 7), start code, IDR (nal type 5)
//! let stream = [0, 0, 0, 1, 0x67, 0x42, 0, 0, 1, 0x65, 0xAA];
//!
//! assert!(annexb::has_idr(&stream));
//! assert_eq!(annexb::nal_units(&stream).count(), 2);
//!
//! let (sps, pps) = annexb::extract_param_sets(&stream);
//! assert_eq!(sps.as_deref(), Some(&[0x67, 0x42][..]));
//! assert!(pps.is_none());
//! ```

/// NAL unit type for a coded slice of an IDR picture (H.264).
pub const NAL_IDR: u8 = 5;
/// NAL unit type for a sequence parameter set (H.264).
pub const NAL_SPS: u8 = 7;
/// NAL unit type for a picture parameter set (H.264).
pub const NAL_PPS: u8 = 8;

/// One NAL unit found in an Annex-B stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NalUnit<'a> {
    /// The NAL payload, **without** the start code. Never empty.
    pub data: &'a [u8],
}

impl NalUnit<'_> {
    /// The H.264 NAL unit type (the low 5 bits of the first byte).
    pub fn nal_type(&self) -> u8 {
        self.data[0] & 0x1F
    }

    /// Whether this is a coded slice of an IDR picture.
    pub fn is_idr(&self) -> bool {
        self.nal_type() == NAL_IDR
    }
}

/// Length of the start code at `data[i..]`, if one begins there.
fn start_code_len(data: &[u8], i: usize) -> Option<usize> {
    if data[i..].starts_with(&[0, 0, 0, 1]) {
        Some(4)
    } else if data[i..].starts_with(&[0, 0, 1]) {
        Some(3)
    } else {
        None
    }
}

/// Iterate the NAL units of an Annex-B stream.
///
/// Bytes before the first start code, and empty NAL units, are skipped. This is
/// the one scanner the rest of the module is built on — the copies it replaces
/// each had their own subtly different loop.
pub fn nal_units(data: &[u8]) -> impl Iterator<Item = NalUnit<'_>> {
    let mut cursor = 0usize;

    std::iter::from_fn(move || {
        // Find the next start code.
        while cursor < data.len() {
            let Some(len) = start_code_len(data, cursor) else {
                cursor += 1;
                continue;
            };

            let start = cursor + len;
            if start >= data.len() {
                cursor = data.len();
                return None;
            }

            // The NAL runs to the next start code, or to the end.
            let mut end = data.len();
            let mut j = start + 1;
            while j < data.len() {
                if start_code_len(data, j).is_some() {
                    end = j;
                    break;
                }
                j += 1;
            }

            cursor = end;
            return Some(NalUnit {
                data: &data[start..end],
            });
        }
        None
    })
}

/// Whether the stream contains a coded slice of an IDR picture — i.e. whether a
/// decoder joining here can start decoding.
pub fn has_idr(data: &[u8]) -> bool {
    nal_units(data).any(|nal| nal.is_idr())
}

/// The last SPS and PPS in the stream, without start codes.
///
/// Returns `(None, None)` when the stream carries no parameter sets, which is
/// normal for a delta frame.
pub fn extract_param_sets(data: &[u8]) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
    let mut sps = None;
    let mut pps = None;

    for nal in nal_units(data) {
        match nal.nal_type() {
            NAL_SPS => sps = Some(nal.data.to_vec()),
            NAL_PPS => pps = Some(nal.data.to_vec()),
            _ => {}
        }
    }

    (sps, pps)
}

/// Which codec's NAL header layout to read (#233).
///
/// H.264 has a one-byte header with the type in the low 5 bits; H.265 has a
/// two-byte header with the type in bits 1..6 of the first. Everything that
/// asks "is this a keyframe" or "are the parameter sets here" needs to know
/// which — [`NalUnit::nal_type`] answers for H.264 only, and returns
/// meaningless numbers for HEVC.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NalCodec {
    /// H.264 / AVC.
    H264,
    /// H.265 / HEVC.
    H265,
}

/// H.265 NAL unit type for a video parameter set.
pub const NAL_VPS_H265: u8 = 32;
/// H.265 NAL unit type for a sequence parameter set.
pub const NAL_SPS_H265: u8 = 33;
/// H.265 NAL unit type for a picture parameter set.
pub const NAL_PPS_H265: u8 = 34;

impl NalCodec {
    /// The NAL unit type of a NAL payload (start code already stripped).
    fn nal_type(self, nal: &[u8]) -> u8 {
        match self {
            Self::H264 => nal[0] & 0x1F,
            // Two-byte header; the type is bits 1..6 of the first byte.
            Self::H265 => (nal[0] >> 1) & 0x3F,
        }
    }

    /// Whether this NAL type is a parameter set for this codec.
    fn is_param_set(self, nal_type: u8) -> bool {
        match self {
            Self::H264 => matches!(nal_type, NAL_SPS | NAL_PPS),
            Self::H265 => matches!(nal_type, NAL_VPS_H265 | NAL_SPS_H265 | NAL_PPS_H265),
        }
    }

    /// Whether a NAL unit, its header first and no start code or length
    /// before it, is a decoder entry point: an IDR slice (H.264), or one of
    /// the IRAP set (H.265: BLA, IDR and CRA, types 16 to 23). An empty one
    /// is not.
    ///
    /// Only the header is read, so a NAL unit cut short still answers. For
    /// a stream that is not Annex B, whose NAL units the caller walks itself;
    /// [`is_entry_point`] walks an Annex-B access unit.
    pub fn nal_is_entry_point(self, nal: &[u8]) -> bool {
        if nal.is_empty() {
            return false;
        }
        let nal_type = self.nal_type(nal);
        match self {
            Self::H264 => nal_type == NAL_IDR,
            Self::H265 => matches!(nal_type, 16..=23),
        }
    }
}

/// Whether this access unit is a decoder entry point — an IDR (H.264) or an
/// IRAP picture (H.265).
///
/// The codec-aware counterpart of [`has_idr`], and the check a publisher owes
/// its subscribers: a sample advertised as a keyframe must be one *in the
/// bytes*, not merely in whatever metadata the upstream element attached.
pub fn is_entry_point(data: &[u8], codec: NalCodec) -> bool {
    nal_units(data).any(|nal| codec.nal_is_entry_point(nal.data))
}

/// Whether this access unit carries its own parameter sets.
///
/// H.264 wants an SPS *and* a PPS; H.265 wants VPS, SPS and PPS. A keyframe
/// that answers `false` here cannot start a fresh decoder on its own — see
/// [`ParamSetCache`].
pub fn has_param_sets(data: &[u8], codec: NalCodec) -> bool {
    let (mut sps, mut pps, mut vps) = (false, false, false);
    for nal in nal_units(data) {
        match (codec, codec.nal_type(nal.data)) {
            (NalCodec::H264, NAL_SPS) => sps = true,
            (NalCodec::H264, NAL_PPS) => pps = true,
            (NalCodec::H265, NAL_VPS_H265) => vps = true,
            (NalCodec::H265, NAL_SPS_H265) => sps = true,
            (NalCodec::H265, NAL_PPS_H265) => pps = true,
            _ => {}
        }
    }
    match codec {
        NalCodec::H264 => sps && pps,
        NalCodec::H265 => vps && sps && pps,
    }
}

/// Every parameter set in this access unit, **with their start codes, in
/// stream order**, concatenated.
///
/// This is the form you cache once and memcpy in front of a bare keyframe.
/// [`extract_param_sets`] returns the sets stripped and split, which cannot
/// express a second PPS, loses the original start-code lengths, and cannot
/// represent a PPS-only refresh — so a caller that wants to *replay* the sets
/// verbatim wants this instead.
///
/// Returns `None` when the access unit carries no parameter sets at all.
pub fn param_set_blob(data: &[u8], codec: NalCodec) -> Option<Vec<u8>> {
    let mut out: Vec<u8> = Vec::new();
    let mut cursor = 0usize;

    while cursor < data.len() {
        let Some(sc) = start_code_len(data, cursor) else {
            cursor += 1;
            continue;
        };
        let start = cursor + sc;
        if start >= data.len() {
            break;
        }
        let mut end = data.len();
        let mut j = start + 1;
        while j < data.len() {
            if start_code_len(data, j).is_some() {
                end = j;
                break;
            }
            j += 1;
        }
        if codec.is_param_set(codec.nal_type(&data[start..end])) {
            // Copy the start code too, exactly as it appeared.
            out.extend_from_slice(&data[cursor..end]);
        }
        cursor = end;
    }

    (!out.is_empty()).then_some(out)
}

/// Remembers a stream's parameter sets so every keyframe can be made a
/// self-contained decoder entry point (#233).
///
/// The `@media` plane requires the keyframe flag to be a *byte-level promise*:
/// a fresh decoder must be able to start at any sample flagged as a keyframe.
/// Cameras do not always cooperate — an RTSP source may announce SPS/PPS only
/// in the SDP and never repeat them in band — so a publisher caches what it
/// has seen and repairs a bare keyframe on its way out.
///
/// ```
/// use parallax_core::codec::annexb::{NalCodec, ParamSetCache};
///
/// let mut cache = ParamSetCache::new(NalCodec::H264);
///
/// // A keyframe with its parameter sets: cached, and passed through untouched.
/// let good = [0, 0, 0, 1, 0x67, 0x42, 0, 0, 0, 1, 0x68, 0xCE, 0, 0, 0, 1, 0x65, 0xAA];
/// assert!(matches!(cache.prepare(&good), std::borrow::Cow::Borrowed(_)));
///
/// // A later keyframe without them is repaired from the cache.
/// let bare = [0, 0, 0, 1, 0x65, 0xBB];
/// let repaired = cache.prepare(&bare);
/// assert!(matches!(repaired, std::borrow::Cow::Owned(_)));
/// assert!(parallax_core::codec::annexb::has_param_sets(&repaired, NalCodec::H264));
/// ```
#[derive(Clone, Debug)]
pub struct ParamSetCache {
    codec: NalCodec,
    sets: Option<Vec<u8>>,
}

impl ParamSetCache {
    /// A cache for a stream of `codec`.
    pub fn new(codec: NalCodec) -> Self {
        Self { codec, sets: None }
    }

    /// Observe an access unit, caching any parameter sets it carries, and
    /// return what should actually be published.
    ///
    /// Borrowed in the overwhelmingly common case — every delta frame, and
    /// every keyframe that already carries its sets — so a zero-copy publish
    /// path stays zero-copy. Owned only when a keyframe had to be repaired.
    pub fn prepare<'a>(&mut self, au: &'a [u8]) -> std::borrow::Cow<'a, [u8]> {
        if let Some(fresh) = param_set_blob(au, self.codec) {
            self.sets = Some(fresh);
            return std::borrow::Cow::Borrowed(au);
        }

        // No sets in this AU. Only a keyframe needs them.
        if !is_entry_point(au, self.codec) {
            return std::borrow::Cow::Borrowed(au);
        }

        match &self.sets {
            Some(cached) => {
                let mut out = Vec::with_capacity(cached.len() + au.len());
                out.extend_from_slice(cached);
                out.extend_from_slice(au);
                std::borrow::Cow::Owned(out)
            }
            // Nothing cached yet: pass it through and let the caller's
            // keyframe verdict (which reads the prepared bytes) say no.
            None => std::borrow::Cow::Borrowed(au),
        }
    }

    /// Which codec this cache reads NAL headers for.
    pub fn codec(&self) -> NalCodec {
        self.codec
    }

    /// The cached parameter sets, if any have been seen.
    pub fn param_sets(&self) -> Option<&[u8]> {
        self.sets.as_deref()
    }

    /// Forget the cached sets — call on a discontinuity or a stream restart,
    /// where replaying stale sets would be worse than not repairing at all.
    pub fn reset(&mut self) {
        self.sets = None;
    }
}

/// The `profile-level-id` of the first SPS in an H.264 access unit (#215).
///
/// The three bytes after the SPS NAL header *are* the profile-level-id:
/// `profile_idc`, the constraint-set flags, and `level_idc`, in that order and
/// at fixed positions — they precede every exp-Golomb field, so no bit reader
/// and no `h264-reader` dependency is needed. Returned packed as
/// `profile_idc << 16 | constraint_flags << 8 | level_idc`.
///
/// The same six hex digits are what a WebCodecs client needs
/// (`VideoDecoder.configure({ codec: "avc1.<6 hex>" })`) and what an SDP
/// answer's `fmtp` line carries. Nothing on the `@media` wire transports it —
/// `FrameMeta` deliberately does not — so a consumer derives it from the first
/// keyframe, which is only possible because of the parameter-set promise
/// [`ParamSetCache`] keeps.
///
/// ```
/// use parallax_core::codec::annexb;
///
/// // SPS: profile_idc 0x64 (High), constraints 0x0c, level_idc 0x14 (2.0)
/// let au = [0, 0, 0, 1, 0x67, 0x64, 0x0c, 0x14, 0xAC];
/// assert_eq!(annexb::h264_profile_level_id(&au), Some(0x640C14));
/// ```
pub fn h264_profile_level_id(data: &[u8]) -> Option<u32> {
    let sps = nal_units(data).find(|nal| nal.nal_type() == NAL_SPS)?;
    // [0] is the NAL header; [1..4] is the profile-level-id.
    if sps.data.len() < 4 {
        return None;
    }
    Some((u32::from(sps.data[1]) << 16) | (u32::from(sps.data[2]) << 8) | u32::from(sps.data[3]))
}

/// Why a stream's H.264 profile is unusable in a browser (#215).
///
/// There is no re-encode on a passthrough path, so a camera's profile is the
/// consumer's problem. A profile that lands here will negotiate and then fail
/// to decode, which is worth saying out loud rather than rendering black.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum H264Incompatibility {
    /// A high-bit-depth or non-4:2:0 profile: High 10 (110), High 4:2:2 (122),
    /// High 4:4:4 predictive (244). No browser decodes these.
    UnsupportedProfile(u8),
}

impl std::fmt::Display for H264Incompatibility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedProfile(idc) => write!(
                f,
                "H.264 profile_idc {idc} (high-bit-depth or non-4:2:0) is not decodable \
                 in any browser; Baseline (66), Main (77) and High (100) are"
            ),
        }
    }
}

/// Judge an H.264 profile-level-id for browser playback.
///
/// `Ok(())` means the profile is universally safe. This is deliberately narrow:
/// it reads only the profile byte, which is the part that is categorically
/// undecodable rather than merely uncommon.
pub fn h264_browser_compatible(profile_level_id: u32) -> Result<(), H264Incompatibility> {
    let profile_idc = ((profile_level_id >> 16) & 0xFF) as u8;
    match profile_idc {
        110 | 122 | 244 => Err(H264Incompatibility::UnsupportedProfile(profile_idc)),
        _ => Ok(()),
    }
}

/// Prepend `sps` and `pps` (raw, no start codes) to an Annex-B access unit.
///
/// Use this to make a keyframe self-contained for a late joiner when the encoder
/// only emits parameter sets once.
pub fn prepend_param_sets(sps: &[u8], pps: &[u8], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(sps.len() + pps.len() + data.len() + 8);
    out.extend_from_slice(&[0, 0, 0, 1]);
    out.extend_from_slice(sps);
    out.extend_from_slice(&[0, 0, 0, 1]);
    out.extend_from_slice(pps);
    out.extend_from_slice(data);
    out
}

/// Convert an Annex-B stream to AVCC (length-prefixed) form, as MP4 requires.
///
/// Each start code is replaced by a 4-byte big-endian length.
pub fn annex_b_to_avcc(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());

    for nal in nal_units(data) {
        out.extend_from_slice(&(nal.data.len() as u32).to_be_bytes());
        out.extend_from_slice(nal.data);
    }

    out
}

/// Convert an AVCC (length-prefixed) sample to Annex-B start-code form —
/// the reverse of [`annex_b_to_avcc`], for feeding demuxed MP4 samples to a
/// decoder.
///
/// `length_size` is `lengthSizeMinusOne + 1` from the avcC box and must be
/// 1, 2 or 4 (ISO/IEC 14496-15 forbids 3). Zero-length NALs are skipped;
/// a truncated length prefix or a NAL length overrunning the sample is an
/// error — silently emitting a torn NAL would corrupt the stream downstream.
pub fn avcc_to_annex_b(data: &[u8], length_size: u8) -> crate::error::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len() + 16);
    avcc_to_annex_b_into(data, length_size, &mut out)?;
    Ok(out)
}

/// The exact Annex-B size [`avcc_to_annex_b`] would produce.
///
/// A cheap pre-pass over the length prefixes only — lets a caller size an
/// arena slot exactly and convert into it with
/// [`avcc_to_annex_b_into_slice`], skipping the intermediate `Vec`.
pub fn annex_b_len(data: &[u8], length_size: u8) -> crate::error::Result<usize> {
    let mut total = 0usize;
    walk_avcc(data, length_size, |nal| {
        total += 4 + nal.len();
        Ok(())
    })?;
    Ok(total)
}

/// [`avcc_to_annex_b`], appending onto a caller-provided `Vec`.
pub fn avcc_to_annex_b_into(
    data: &[u8],
    length_size: u8,
    out: &mut Vec<u8>,
) -> crate::error::Result<()> {
    walk_avcc(data, length_size, |nal| {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
        Ok(())
    })
}

/// [`avcc_to_annex_b`], writing into a caller-provided slice (e.g. an arena
/// slot sized with [`annex_b_len`]). Returns the bytes written.
pub fn avcc_to_annex_b_into_slice(
    data: &[u8],
    length_size: u8,
    out: &mut [u8],
) -> crate::error::Result<usize> {
    let mut pos = 0usize;
    walk_avcc(data, length_size, |nal| {
        let end = pos + 4 + nal.len();
        let Some(dst) = out.get_mut(pos..end) else {
            return Err(crate::error::Error::Config(
                "Annex-B output slice too small".into(),
            ));
        };
        dst[..4].copy_from_slice(&[0, 0, 0, 1]);
        dst[4..].copy_from_slice(nal);
        pos = end;
        Ok(())
    })?;
    Ok(pos)
}

/// [`avcc_to_annex_b`] where the sample lies, for the usual 4-byte length
/// prefix: a start code is four bytes too, so each prefix is overwritten
/// with one and nothing moves. Returns the Annex-B length — the sample's
/// own, less four bytes for every zero-length NAL unit, which the
/// conversion drops (what follows one is moved down over it).
///
/// This is what lets a demuxer read a sample from a file straight into the
/// buffer it leaves in (#389). The sample is checked whole before a byte
/// is written: on `Err` — the errors [`avcc_to_annex_b`] gives — `data` is
/// as it was.
pub fn avcc4_to_annex_b_in_place(data: &mut [u8]) -> crate::error::Result<usize> {
    annex_b_len(data, 4)?;
    let (mut read, mut write) = (0usize, 0usize);
    while read < data.len() {
        let len = u32::from_be_bytes([data[read], data[read + 1], data[read + 2], data[read + 3]])
            as usize;
        read += 4;
        if len > 0 {
            data[write..write + 4].copy_from_slice(&[0, 0, 0, 1]);
            // Only once a zero-length unit has been dropped is there
            // anything to move, and then always towards the front.
            if write + 4 != read {
                data.copy_within(read..read + len, write + 4);
            }
            write += 4 + len;
        }
        read += len;
    }
    Ok(write)
}

/// Walk the length-prefixed NALs of an AVCC sample, calling `emit` for each
/// non-empty one. Shared validation for every conversion flavour above.
fn walk_avcc(
    data: &[u8],
    length_size: u8,
    mut emit: impl FnMut(&[u8]) -> crate::error::Result<()>,
) -> crate::error::Result<()> {
    if !matches!(length_size, 1 | 2 | 4) {
        return Err(crate::error::Error::Config(format!(
            "invalid AVCC length_size {length_size} (must be 1, 2 or 4)"
        )));
    }
    let length_size = length_size as usize;

    let mut i = 0usize;
    while i < data.len() {
        if i + length_size > data.len() {
            return Err(crate::error::Error::Config(format!(
                "truncated AVCC NAL length prefix at offset {i}"
            )));
        }
        let mut len = 0usize;
        for &byte in &data[i..i + length_size] {
            len = (len << 8) | byte as usize;
        }
        i += length_size;

        if len > data.len() - i {
            return Err(crate::error::Error::Config(format!(
                "AVCC NAL length {len} overruns sample ({} bytes left)",
                data.len() - i
            )));
        }
        if len > 0 {
            emit(&data[i..i + len])?;
        }
        i += len;
    }

    Ok(())
}

/// A track's length-prefixed NAL configuration.
///
/// H.264 and HEVC store their bitstream the same way in a container — NAL
/// units behind a fixed-width length prefix, with the parameter sets kept out
/// of band — and want the same treatment on the way out: start codes, with
/// the parameter sets prepended to every keyframe so a decoder joining
/// mid-stream or after a seek can start. Only the record that carries them
/// differs, so only its parser is per-codec.
pub struct NalConfig {
    /// NAL length prefix size in bytes (1, 2 or 4).
    pub length_size: u8,
    /// Parameter-set NALs to prepend to a keyframe, in the order the record
    /// listed them: SPS then PPS for H.264, VPS then SPS then PPS for HEVC.
    pub params: Vec<Vec<u8>>,
}

/// Parse an AVCDecoderConfigurationRecord (ISO 14496-15 §5.3.3.1).
pub fn parse_avcc(data: &[u8]) -> crate::error::Result<NalConfig> {
    let err = || crate::error::Error::Config("truncated avcC record in CodecPrivate".into());
    if data.len() < 7 || data[0] != 1 {
        return Err(crate::error::Error::Config(format!(
            "CodecPrivate is not an avcC record (len {}, version {})",
            data.len(),
            data.first().copied().unwrap_or(0)
        )));
    }
    let length_size = (data[4] & 0x03) + 1;
    let mut pos = 5usize;
    let read_sets = |pos: &mut usize, count: usize| -> crate::error::Result<Vec<Vec<u8>>> {
        let mut sets = Vec::with_capacity(count);
        for _ in 0..count {
            let len = data
                .get(*pos..*pos + 2)
                .map(|b| u16::from_be_bytes([b[0], b[1]]) as usize)
                .ok_or_else(err)?;
            *pos += 2;
            sets.push(data.get(*pos..*pos + len).ok_or_else(err)?.to_vec());
            *pos += len;
        }
        Ok(sets)
    };
    let num_sps = (*data.get(pos).ok_or_else(err)? & 0x1f) as usize;
    pos += 1;
    let sps = read_sets(&mut pos, num_sps)?;
    let num_pps = *data.get(pos).ok_or_else(err)? as usize;
    pos += 1;
    let pps = read_sets(&mut pos, num_pps)?;
    Ok(NalConfig {
        length_size,
        params: sps.into_iter().chain(pps).collect(),
    })
}

/// Parse an HEVCDecoderConfigurationRecord (ISO 14496-15 §8.3.3.1).
///
/// Only two of its 22 fixed header bytes matter here — the version and the
/// length-prefix width — because everything else (profile, tier, chroma
/// format, bit depth) is repeated in the SPS the decoder is about to be
/// handed anyway. The arrays that follow hold the VPS, SPS and PPS, and are
/// taken in file order: a decoder needs them in dependency order, and every
/// muxer writes them that way because the spec's own array order is.
pub fn parse_hvcc(data: &[u8]) -> crate::error::Result<NalConfig> {
    let err = || crate::error::Error::Config("truncated hvcC record in CodecPrivate".into());
    if data.len() < 23 || data[0] != 1 {
        return Err(crate::error::Error::Config(format!(
            "CodecPrivate is not an hvcC record (len {}, version {})",
            data.len(),
            data.first().copied().unwrap_or(0)
        )));
    }
    let length_size = (data[21] & 0x03) + 1;
    let num_arrays = data[22] as usize;
    let mut pos = 23usize;
    let mut params = Vec::new();
    for _ in 0..num_arrays {
        // array_completeness(1) | reserved(1) | NAL_unit_type(6)
        pos += 1;
        let count = data
            .get(pos..pos + 2)
            .map(|b| u16::from_be_bytes([b[0], b[1]]) as usize)
            .ok_or_else(err)?;
        pos += 2;
        for _ in 0..count {
            let len = data
                .get(pos..pos + 2)
                .map(|b| u16::from_be_bytes([b[0], b[1]]) as usize)
                .ok_or_else(err)?;
            pos += 2;
            params.push(data.get(pos..pos + len).ok_or_else(err)?.to_vec());
            pos += len;
        }
    }
    Ok(NalConfig {
        length_size,
        params,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SPS (7), PPS (8), IDR (5): a complete keyframe access unit.
    fn keyframe() -> Vec<u8> {
        let mut data = Vec::new();
        data.extend_from_slice(&[0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1E]); // SPS
        data.extend_from_slice(&[0, 0, 0, 1, 0x68, 0xCE, 0x38, 0x80]); // PPS
        data.extend_from_slice(&[0, 0, 1, 0x65, 0xAA, 0xBB]); // IDR, 3-byte start code
        data
    }

    /// A non-IDR slice (type 1).
    fn delta_frame() -> Vec<u8> {
        vec![0, 0, 0, 1, 0x41, 0x9A, 0x02]
    }

    #[test]
    fn nal_units_handles_both_start_code_lengths() {
        let keyframe = keyframe();
        let nals: Vec<_> = nal_units(&keyframe).collect();
        assert_eq!(nals.len(), 3);
        assert_eq!(nals[0].nal_type(), NAL_SPS);
        assert_eq!(nals[1].nal_type(), NAL_PPS);
        assert_eq!(nals[2].nal_type(), NAL_IDR);
        assert_eq!(nals[2].data, &[0x65, 0xAA, 0xBB]);
    }

    #[test]
    fn has_idr_distinguishes_keyframes_from_delta_frames() {
        assert!(has_idr(&keyframe()));

        assert!(!has_idr(&delta_frame()));
        assert!(!has_idr(&[]));
        assert!(!has_idr(&[0, 0, 0, 1]), "a start code with no NAL after it");
    }

    #[test]
    fn extract_param_sets_returns_the_raw_sets() {
        let (sps, pps) = extract_param_sets(&keyframe());
        assert_eq!(sps.unwrap(), vec![0x67, 0x42, 0x00, 0x1E]);
        assert_eq!(pps.unwrap(), vec![0x68, 0xCE, 0x38, 0x80]);

        let (sps, pps) = extract_param_sets(&delta_frame());
        assert!(sps.is_none() && pps.is_none());
    }

    #[test]
    fn prepend_param_sets_makes_a_frame_self_contained() {
        let (sps, pps) = extract_param_sets(&keyframe());
        let bare_idr = vec![0, 0, 0, 1, 0x65, 0xAA];

        let complete = prepend_param_sets(&sps.unwrap(), &pps.unwrap(), &bare_idr);

        let types: Vec<_> = nal_units(&complete).map(|n| n.nal_type()).collect();
        assert_eq!(types, vec![NAL_SPS, NAL_PPS, NAL_IDR]);
    }

    /// H.265: VPS (32), SPS (33), PPS (34), IDR_W_RADL (19). Two-byte headers.
    fn hevc_keyframe() -> Vec<u8> {
        let mut v = Vec::new();
        for (ty, payload) in [(32u8, 0xAAu8), (33, 0xBB), (34, 0xCC), (19, 0xDD)] {
            v.extend_from_slice(&[0, 0, 0, 1]);
            v.push(ty << 1);
            v.push(0x01);
            v.push(payload);
        }
        v
    }

    #[test]
    fn profile_level_id_reads_the_real_fixture() {
        // The one raw H.264 fixture in the tree. Its SPS is
        // `67 64 0c 14 ...` => High profile, constraints 0x0c, level 2.0.
        let stream = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/tiny_64x64.h264"
        ))
        .expect("fixture");

        assert_eq!(h264_profile_level_id(&stream), Some(0x640C14));
        // High profile is fine everywhere.
        assert!(h264_browser_compatible(0x640C14).is_ok());
    }

    #[test]
    fn profile_level_id_needs_an_sps() {
        assert_eq!(h264_profile_level_id(&delta_frame()), None);
        assert_eq!(h264_profile_level_id(&[]), None);
        // A truncated SPS must not panic or read past the end.
        assert_eq!(h264_profile_level_id(&[0, 0, 0, 1, 0x67, 0x64]), None);
    }

    #[test]
    fn the_undecodable_profiles_are_named() {
        for idc in [110u32, 122, 244] {
            let plid = idc << 16;
            assert_eq!(
                h264_browser_compatible(plid),
                Err(H264Incompatibility::UnsupportedProfile(idc as u8)),
                "profile_idc {idc} must be rejected"
            );
        }
        // Baseline, Main, High.
        for idc in [66u32, 77, 100] {
            assert!(h264_browser_compatible(idc << 16).is_ok());
        }
    }

    /// One NAL unit is judged by its header alone (#820): H.264's IDR
    /// slice, H.265's types 16 to 23 and not their neighbours, whatever the
    /// bits of the header around the type say.
    #[test]
    fn one_nal_unit_is_an_entry_point_by_its_header() {
        for nal_type in 0..32u8 {
            // `nal_ref_idc` above the type.
            for header in [nal_type, 0x60 | nal_type] {
                assert_eq!(
                    NalCodec::H264.nal_is_entry_point(&[header]),
                    nal_type == 5,
                    "H.264 {header:#04x}"
                );
            }
        }
        for nal_type in 0..64u8 {
            // The layer id's first bit below the type.
            for header in [nal_type << 1, nal_type << 1 | 1] {
                assert_eq!(
                    NalCodec::H265.nal_is_entry_point(&[header, 0x01]),
                    (16..=23).contains(&nal_type),
                    "H.265 {header:#04x}"
                );
            }
        }
        assert!(!NalCodec::H264.nal_is_entry_point(&[]));
        assert!(!NalCodec::H265.nal_is_entry_point(&[]));
    }

    #[test]
    fn entry_points_are_codec_aware() {
        assert!(is_entry_point(&keyframe(), NalCodec::H264));
        assert!(!is_entry_point(&delta_frame(), NalCodec::H264));

        // The whole point: an H.265 IRAP is invisible to the H.264 reading,
        // and an H.264 IDR is invisible to the H.265 one.
        assert!(is_entry_point(&hevc_keyframe(), NalCodec::H265));
        assert!(!is_entry_point(&hevc_keyframe(), NalCodec::H264));
        assert!(!is_entry_point(&keyframe(), NalCodec::H265));
    }

    #[test]
    fn param_sets_are_codec_aware() {
        assert!(has_param_sets(&keyframe(), NalCodec::H264));
        assert!(!has_param_sets(&delta_frame(), NalCodec::H264));

        // H.265 needs all three; H.264's SPS+PPS do not satisfy it.
        assert!(has_param_sets(&hevc_keyframe(), NalCodec::H265));
        assert!(!has_param_sets(&keyframe(), NalCodec::H265));
    }

    #[test]
    fn param_set_blob_preserves_start_codes_and_order() {
        // A 3-byte start code on the PPS: the blob must not normalise it,
        // because the point is to replay the producer's bytes verbatim.
        let au = [
            0, 0, 0, 1, 0x67, 0x42, // SPS, 4-byte SC
            0, 0, 1, 0x68, 0xCE, // PPS, 3-byte SC
            0, 0, 0, 1, 0x65, 0xAA, // IDR
        ];
        let blob = param_set_blob(&au, NalCodec::H264).expect("sets present");
        assert_eq!(blob, [0, 0, 0, 1, 0x67, 0x42, 0, 0, 1, 0x68, 0xCE]);

        assert!(param_set_blob(&delta_frame(), NalCodec::H264).is_none());
    }

    #[test]
    fn param_set_blob_keeps_every_set_not_just_the_last() {
        // Two PPSs — `extract_param_sets` can only return one of them.
        let au = [
            0, 0, 0, 1, 0x67, 0x42, // SPS
            0, 0, 0, 1, 0x68, 0x01, // PPS #1
            0, 0, 0, 1, 0x68, 0x02, // PPS #2
            0, 0, 0, 1, 0x65, 0xAA, // IDR
        ];
        let blob = param_set_blob(&au, NalCodec::H264).expect("sets present");
        let types: Vec<u8> = nal_units(&blob).map(|n| n.nal_type()).collect();
        assert_eq!(types, vec![NAL_SPS, NAL_PPS, NAL_PPS]);
    }

    #[test]
    fn the_cache_repairs_a_bare_keyframe_and_borrows_otherwise() {
        use std::borrow::Cow;

        let mut cache = ParamSetCache::new(NalCodec::H264);

        // Self-contained keyframe: cached, passed through by reference.
        let good = keyframe();
        assert!(matches!(cache.prepare(&good), Cow::Borrowed(_)));
        assert!(cache.param_sets().is_some());

        // Delta frames never get repaired, even though they lack sets.
        let delta = delta_frame();
        assert!(matches!(cache.prepare(&delta), Cow::Borrowed(_)));

        // A bare keyframe is made self-contained.
        let bare = [0, 0, 0, 1, 0x65, 0xBB];
        let repaired = cache.prepare(&bare);
        assert!(matches!(repaired, Cow::Owned(_)));
        assert!(has_param_sets(&repaired, NalCodec::H264));
        assert!(is_entry_point(&repaired, NalCodec::H264));
    }

    #[test]
    fn the_cache_cannot_invent_sets_it_has_never_seen() {
        use std::borrow::Cow;

        let mut cache = ParamSetCache::new(NalCodec::H264);
        let bare = [0, 0, 0, 1, 0x65, 0xBB];
        // Nothing cached: pass through untouched so the caller's keyframe
        // verdict reads the real bytes and says no.
        assert!(matches!(cache.prepare(&bare), Cow::Borrowed(_)));

        // And a reset makes it forget, rather than replaying stale sets.
        let good = keyframe();
        cache.prepare(&good);
        assert!(cache.param_sets().is_some());
        cache.reset();
        assert!(cache.param_sets().is_none());
        assert!(matches!(cache.prepare(&bare), Cow::Borrowed(_)));
    }

    #[test]
    fn annex_b_to_avcc_replaces_start_codes_with_lengths() {
        let avcc = annex_b_to_avcc(&delta_frame());
        assert_eq!(avcc, vec![0, 0, 0, 3, 0x41, 0x9A, 0x02]);

        // Round-trip the lengths of a multi-NAL access unit.
        let avcc = annex_b_to_avcc(&keyframe());
        let mut lengths = Vec::new();
        let mut i = 0;
        while i + 4 <= avcc.len() {
            let len = u32::from_be_bytes(avcc[i..i + 4].try_into().unwrap()) as usize;
            lengths.push(len);
            i += 4 + len;
        }
        assert_eq!(lengths, vec![4, 4, 3]);
        assert_eq!(i, avcc.len(), "no trailing bytes");
    }

    #[test]
    fn leading_garbage_before_the_first_start_code_is_skipped() {
        let mut data = vec![0xDE, 0xAD, 0xBE, 0xEF];
        data.extend_from_slice(&delta_frame());

        let nals: Vec<_> = nal_units(&data).collect();
        assert_eq!(nals.len(), 1);
        assert_eq!(nals[0].nal_type(), 1);
    }

    #[test]
    fn avcc_round_trips_with_annex_b_to_avcc() {
        let avcc = annex_b_to_avcc(&keyframe());
        let back = avcc_to_annex_b(&avcc, 4).unwrap();

        let orig: Vec<_> = nal_units(&keyframe()).map(|n| n.data.to_vec()).collect();
        let round: Vec<_> = nal_units(&back).map(|n| n.data.to_vec()).collect();
        assert_eq!(round, orig, "payloads survive the round trip");
        let types: Vec<_> = nal_units(&back).map(|n| n.nal_type()).collect();
        assert_eq!(types, vec![NAL_SPS, NAL_PPS, NAL_IDR]);
    }

    /// Converted where it lies, a sample is what the conversion into a new
    /// buffer makes of it — zero-length units dropped, and a torn sample
    /// refused with the same words and left as it was.
    #[test]
    fn avcc_converts_in_place_to_what_it_converts_to_elsewhere() {
        let unit = |len: usize, seed: u8| -> Vec<u8> {
            let mut unit = (len as u32).to_be_bytes().to_vec();
            unit.extend((0..len).map(|i| seed.wrapping_add(i as u8) | 0x80));
            unit
        };
        let samples: Vec<Vec<u8>> = vec![
            vec![],
            unit(1, 1),
            unit(300, 2),
            [unit(5, 3), unit(70_000, 4), unit(1, 5)].concat(),
            // Zero-length units: at the front, in the middle, twice
            // running, at the end, and nothing else.
            [unit(0, 0), unit(9, 6)].concat(),
            [unit(9, 7), unit(0, 0), unit(4, 8)].concat(),
            [unit(2, 9), unit(0, 0), unit(0, 0), unit(3, 10), unit(0, 0)].concat(),
            unit(0, 0),
            [unit(0, 0), unit(0, 0)].concat(),
        ];
        for sample in samples {
            let expected = avcc_to_annex_b(&sample, 4).unwrap();
            let mut place = sample.clone();
            let len = avcc4_to_annex_b_in_place(&mut place).unwrap();
            assert_eq!(&place[..len], &expected[..], "{} bytes in", sample.len());
        }

        let torn: Vec<Vec<u8>> = vec![
            vec![0, 0, 0],                        // half a prefix
            vec![0, 0, 0, 9, 1, 2, 3],            // a unit longer than the sample
            [unit(4, 1), vec![0, 0]].concat(),    // a good unit, then half a prefix
            [unit(4, 1), vec![0xff; 4]].concat(), // then a length of four gigabytes
        ];
        for sample in torn {
            let expected = avcc_to_annex_b(&sample, 4).unwrap_err().to_string();
            let mut place = sample.clone();
            let error = avcc4_to_annex_b_in_place(&mut place)
                .unwrap_err()
                .to_string();
            assert_eq!(error, expected);
            assert_eq!(place, sample, "untouched");
        }
    }

    #[test]
    fn avcc_to_annex_b_handles_short_length_prefixes() {
        // length_size 2: one 3-byte NAL.
        let out = avcc_to_annex_b(&[0, 3, 0x41, 0x9A, 0x02], 2).unwrap();
        assert_eq!(out, vec![0, 0, 0, 1, 0x41, 0x9A, 0x02]);

        // length_size 1: two NALs back to back.
        let out = avcc_to_annex_b(&[2, 0x41, 0x9A, 1, 0x65], 1).unwrap();
        let types: Vec<_> = nal_units(&out).map(|n| n.nal_type()).collect();
        assert_eq!(types, vec![1, NAL_IDR]);
    }

    #[test]
    fn avcc_to_annex_b_rejects_truncation() {
        // Length claims 9 bytes, only 2 remain.
        assert!(avcc_to_annex_b(&[0, 0, 0, 9, 0x41, 0x9A], 4).is_err());
        // A 3-byte tail where a 4-byte prefix should be.
        assert!(avcc_to_annex_b(&[0, 0, 0, 2, 0x41, 0x9A, 0, 0, 0], 4).is_err());
    }

    #[test]
    fn avcc_to_annex_b_rejects_bad_length_sizes() {
        assert!(avcc_to_annex_b(&[0, 0, 1, 0x41], 3).is_err());
        assert!(avcc_to_annex_b(&[0x41], 0).is_err());
    }

    #[test]
    fn avcc_to_annex_b_skips_zero_length_nals() {
        let out = avcc_to_annex_b(&[0, 0, 0, 0, 0, 0, 0, 1, 0x65], 4).unwrap();
        assert_eq!(out, vec![0, 0, 0, 1, 0x65]);
    }
}
