//! H.264 over RTP (RFC 6184), read from and written into memory that is
//! already there.
//!
//! # Why this exists
//!
//! `rtp` 0.17 packetizes and depacketizes on the heap: a payloader is given
//! a `Bytes` and returns a `Vec<Bytes>`, with every fragment of a
//! fragmented NAL unit in a `BytesMut` of its own; a depacketizer grows a
//! `BytesMut` fragment by fragment and then copies it into another to put
//! the start code in front. Around that, the elements copied each input
//! into a `Bytes` to have one to give, and each output into an arena slot
//! to have a buffer. Measured (#381): 2.5 bytes asked of the heap for every
//! byte `RtpH264Pay` emitted, 5.3 for `RtpH264Depay`, eighteen allocations
//! per access unit.
//!
//! None of it is needed. A packet is a few header bytes and a run of the
//! access unit; a NAL unit is a start code and the runs of some packets.
//! Both are written here straight into the arena slot they leave in.
//!
//! # Scope
//!
//! Non-interleaved mode (`packetization-mode=1`), which is what every
//! sender and receiver this tree talks to negotiates: single NAL unit
//! packets, **STAP-A** (type 24) and **FU-A** (type 28). STAP-B, MTAP and
//! FU-B belong to interleaved mode and are refused, not mis-parsed.
//!
//! The packetizer is, byte for byte, the one it replaces — a test holds it
//! to that over a corpus. The depacketizer differs from the one it replaces
//! where that one was wrong; see [`H264Depacketizer`].

use crate::error::{Error, Result};
use crate::memory::{OutputArena, SharedSlotRef};

/// Annex-B start code. Four bytes, matching what the demuxers in this tree
/// emit, so a consumer sees one framing whatever the source.
const START_CODE: [u8; 4] = [0, 0, 0, 1];

const NAL_TYPE_MASK: u8 = 0x1F;
const NAL_REF_IDC_MASK: u8 = 0x60;
const NAL_SPS: u8 = 7;
const NAL_PPS: u8 = 8;
const NAL_AUD: u8 = 9;
const NAL_FILLER: u8 = 12;
/// Single-time aggregation packet (RFC 6184 §5.7.1).
const NAL_STAP_A: u8 = 24;
/// Fragmentation unit (RFC 6184 §5.8).
const NAL_FU_A: u8 = 28;

/// FU indicator and FU header.
const FU_HEADER_LEN: usize = 2;
/// What a STAP-A made here opens with: type 24, `nal_ref_idc` 3.
const STAP_A_HEADER: u8 = 0x78;
const FU_START: u8 = 0x80;
const FU_END: u8 = 0x40;

// ============================================================================
// Output in a slot
// ============================================================================

/// Output being put together in an arena slot — across calls, when it takes
/// several packets to make.
///
/// The slot is taken when the first bytes arrive and is the one the
/// finished output leaves in: what is written here is written once. A NAL
/// unit that outgrows its slot is moved to a larger one, which with slots of
/// [`VIDEO_ENCODED_SLOT_SIZE`](crate::memory::defaults::VIDEO_ENCODED_SLOT_SIZE)
/// is a keyframe of a size the stream has not sent before, and happens once.
#[derive(Default)]
pub(crate) struct Assembly {
    slot: Option<SharedSlotRef>,
    len: usize,
}

impl Assembly {
    /// How many bytes are in it.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// What is in it.
    pub(crate) fn bytes(&self) -> &[u8] {
        match &self.slot {
            Some(slot) => &slot.data()[..self.len],
            None => &[],
        }
    }

    /// Start over. The slot is kept for what comes next.
    pub(crate) fn clear(&mut self) {
        self.len = 0;
    }

    /// Add `bytes`.
    ///
    /// On an error — no slot to be had — nothing was added, and what was
    /// there is still there; whether it is still worth anything without
    /// these bytes is the caller's to say.
    pub(crate) fn extend(
        &mut self,
        arena: &mut OutputArena,
        element: &str,
        bytes: &[u8],
    ) -> Result<()> {
        let needed = self.len + bytes.len();
        let room = self.slot.as_ref().map_or(0, |slot| slot.data().len());
        if needed > room {
            // Twice what is needed when growing, so that a long unit does
            // not come back here with every packet.
            let want = if self.slot.is_some() {
                needed.saturating_mul(2)
            } else {
                needed
            };
            let mut larger = arena.acquire(want, element)?;
            if let Some(slot) = &self.slot {
                larger.data_mut()[..self.len].copy_from_slice(&slot.data()[..self.len]);
            }
            self.slot = Some(larger);
        }
        let Some(slot) = self.slot.as_mut() else {
            return Err(Error::Element(format!("{element}: no slot to write into")));
        };
        slot.data_mut()[self.len..needed].copy_from_slice(bytes);
        self.len = needed;
        Ok(())
    }

    /// Overwrite four bytes already written with `value`, big-endian: a
    /// length that is only known once what it measures has been written.
    fn set_u32(&mut self, at: usize, value: u32) {
        if let Some(slot) = self.slot.as_mut()
            && at + 4 <= self.len
        {
            slot.data_mut()[at..at + 4].copy_from_slice(&value.to_be_bytes());
        }
    }

    /// Hand the finished output over: its slot, and how much of it is used.
    pub(crate) fn take(&mut self) -> Option<(SharedSlotRef, usize)> {
        let len = std::mem::take(&mut self.len);
        self.slot.take().filter(|_| len > 0).map(|slot| (slot, len))
    }
}

// ============================================================================
// Depacketizer
// ============================================================================

/// Why a packet produced nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Discard {
    /// Truncated, or a length that runs past the payload.
    Malformed,
    /// A fragment arrived with no start fragment before it — the start was
    /// lost, so the NAL unit cannot be put back together.
    OrphanFragment,
    /// A packet shape this does not decode (interleaved mode, reserved).
    Unsupported,
}

/// What one packet came to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pushed {
    /// The assembly holds one or more whole NAL units: take it.
    Complete,
    /// A fragment of a NAL unit that is not finished yet.
    Partial,
    /// Nothing; the packet is counted and forgotten.
    Dropped(Discard),
}

/// Reassembles RFC 6184 payloads into NAL units — Annex B, or
/// length-prefixed with [`avc`](Self::avc).
///
/// # Where this differs from `rtp` 0.17
///
/// - **Loss is not an error.** A malformed packet is dropped and counted,
///   as its H.265 sibling does. That one returned `Err`, and an `Err` out of
///   an element ends the run (#191): one corrupt datagram stopped a camera.
/// - **A fragment belongs to the unit it started in.** That one appended
///   every FU-A payload to whatever it was holding, so when the last
///   fragment of a unit was lost the next unit was glued to its remains and
///   emitted as one; and a unit whose first fragment was lost came out
///   without its head. A start fragment opens a unit, discarding what was
///   unfinished, and a fragment with no start before it is dropped.
/// - **One-byte NAL units pass.** End of sequence and end of stream are a
///   header and nothing else; that one refused any packet under three
///   bytes that was not an access unit delimiter.
/// - The `F` bit of a fragmented unit is kept in the rebuilt header rather
///   than cleared.
#[derive(Debug, Default)]
pub(crate) struct H264Depacketizer {
    /// Four-byte big-endian lengths in place of start codes.
    avc: bool,
    /// A start fragment has been seen and its unit is not finished.
    in_fragment: bool,
}

impl H264Depacketizer {
    /// Emit length-prefixed NAL units rather than Annex B.
    pub(crate) fn avc(&mut self, avc: bool) {
        self.avc = avc;
    }

    /// Drop any unit half put together — after a flush or a seek, and when
    /// a packet says the rest of it is not coming.
    pub(crate) fn reset(&mut self, out: &mut Assembly) {
        self.in_fragment = false;
        out.clear();
    }

    /// What goes in front of a NAL unit of `len` bytes.
    fn prefix(&self, len: usize) -> [u8; 4] {
        if self.avc {
            (len as u32).to_be_bytes()
        } else {
            START_CODE
        }
    }

    /// Depacketize one RTP payload into `out`.
    ///
    /// `Err` is the arena's — no slot — and nothing else; what the packet
    /// was building is abandoned with it, since it now has a hole in it.
    pub(crate) fn push(
        &mut self,
        payload: &[u8],
        out: &mut Assembly,
        arena: &mut OutputArena,
        element: &str,
    ) -> Result<Pushed> {
        let Some(&indicator) = payload.first() else {
            return Ok(Pushed::Dropped(Discard::Malformed));
        };
        let pushed = match indicator & NAL_TYPE_MASK {
            NAL_FU_A => self.fragment(payload, out, arena, element),
            NAL_STAP_A => {
                // A fragment cannot span an aggregation packet, so anything
                // half put together was lost.
                self.reset(out);
                self.aggregate(payload, out, arena, element)
            }
            // The payload is the NAL unit, header and all.
            1..=23 => {
                self.reset(out);
                out.extend(arena, element, &self.prefix(payload.len()))
                    .and_then(|()| out.extend(arena, element, payload))
                    .map(|()| Pushed::Complete)
            }
            // 0 and 30–31 are reserved; STAP-B, MTAP16, MTAP24 and FU-B
            // are interleaved mode.
            _ => {
                self.reset(out);
                Ok(Pushed::Dropped(Discard::Unsupported))
            }
        };
        if pushed.is_err() {
            self.reset(out);
        }
        pushed
    }

    /// RFC 6184 §5.7.1: after the one-byte header, NAL units back to back,
    /// each behind a 16-bit size.
    fn aggregate(
        &mut self,
        payload: &[u8],
        out: &mut Assembly,
        arena: &mut OutputArena,
        element: &str,
    ) -> Result<Pushed> {
        // Read through once before writing anything: a packet whose last
        // length runs off the end is dropped whole, not emitted in part.
        let units = |visit: &mut dyn FnMut(&[u8]) -> Result<()>| -> Result<Option<usize>> {
            let mut at = 1;
            let mut count = 0;
            while at < payload.len() {
                let Some(size) = payload.get(at..at + 2) else {
                    return Ok(None);
                };
                let size = u16::from_be_bytes([size[0], size[1]]) as usize;
                at += 2;
                let Some(unit) = payload.get(at..at + size) else {
                    return Ok(None);
                };
                at += size;
                // A zero-length unit is padding some senders write.
                if !unit.is_empty() {
                    visit(unit)?;
                    count += 1;
                }
            }
            Ok(Some(count))
        };

        match units(&mut |_| Ok(()))? {
            None | Some(0) => return Ok(Pushed::Dropped(Discard::Malformed)),
            Some(_) => {}
        }
        let avc = self.avc;
        units(&mut |unit| {
            let prefix = if avc {
                (unit.len() as u32).to_be_bytes()
            } else {
                START_CODE
            };
            out.extend(arena, element, &prefix)?;
            out.extend(arena, element, unit)
        })?;
        Ok(Pushed::Complete)
    }

    /// RFC 6184 §5.8. The FU header's `S`/`E` bits bracket the NAL unit and
    /// its five-bit type is the unit's own — the indicator says 28, which
    /// is not a NAL unit type.
    fn fragment(
        &mut self,
        payload: &[u8],
        out: &mut Assembly,
        arena: &mut OutputArena,
        element: &str,
    ) -> Result<Pushed> {
        if payload.len() < FU_HEADER_LEN {
            self.reset(out);
            return Ok(Pushed::Dropped(Discard::Malformed));
        }
        let (indicator, header) = (payload[0], payload[1]);

        if header & FU_START != 0 {
            // A start in the middle of a unit means that unit's end was
            // lost. Half a NAL unit is not decodable, and emitting it
            // corrupts everything up to the next keyframe.
            out.clear();
            // In AVC framing the length goes here once it is known.
            out.extend(arena, element, &self.prefix(0))?;
            // The unit's own header: `F` and `nal_ref_idc` from the
            // indicator, the type from the FU header.
            let nal_header = (indicator & !NAL_TYPE_MASK) | (header & NAL_TYPE_MASK);
            out.extend(arena, element, &[nal_header])?;
            self.in_fragment = true;
        } else if !self.in_fragment {
            return Ok(Pushed::Dropped(Discard::OrphanFragment));
        }

        out.extend(arena, element, &payload[FU_HEADER_LEN..])?;

        if header & FU_END == 0 {
            return Ok(Pushed::Partial);
        }
        self.in_fragment = false;
        if self.avc {
            out.set_u32(0, (out.len() - START_CODE.len()) as u32);
        }
        Ok(Pushed::Complete)
    }
}

// ============================================================================
// Packetizer
// ============================================================================

/// Splits an access unit into RFC 6184 payloads, written back to back into
/// memory of the caller's.
///
/// Packet for packet what `rtp` 0.17's `H264Payloader` makes, including the
/// things it chooses to do: access unit delimiters and filler are not sent;
/// SPS and PPS are held back and sent as one STAP-A ahead of the next NAL
/// unit that is neither (and not at all if that does not fit the MTU); a
/// NAL unit over the MTU goes as FU-A.
#[derive(Debug, Default)]
pub(crate) struct H264Packetizer {
    /// The parameter sets waiting for the NAL unit they go ahead of. Kept
    /// as buffers that are emptied, not dropped: a keyframe's worth of
    /// parameter sets is no reason to ask the heap for anything twice.
    sps: Vec<u8>,
    pps: Vec<u8>,
    has_sps: bool,
    has_pps: bool,
}

impl H264Packetizer {
    /// The most bytes the packets of an access unit of `len` bytes can come
    /// to at this MTU.
    ///
    /// The access unit itself; two bytes of FU header for every fragment,
    /// less the NAL header it replaces; and one STAP-A, which is sent only
    /// if it fits a packet. Parameter sets held from an earlier access unit
    /// are in that STAP-A and not in `len`.
    pub(crate) fn bound(len: usize, mtu: usize) -> usize {
        let fragment = mtu.saturating_sub(FU_HEADER_LEN).max(1);
        // A NAL unit of n bytes makes at most n / fragment + 1 fragments,
        // and no more NAL units are fragmented than fit at over an MTU each.
        let fragments = len / fragment + len / mtu.max(1) + 1;
        len + FU_HEADER_LEN * fragments + mtu
    }

    /// Where the next start code is at or after `from`: its first byte and
    /// its length. Any number of zeros before the `01` belong to it, so a
    /// NAL unit loses its trailing zero bytes, as the specification has it.
    fn next_start_code(data: &[u8], from: usize) -> Option<(usize, usize)> {
        let mut zeros = 0;
        for (i, &byte) in data[from..].iter().enumerate() {
            if byte == 0 {
                zeros += 1;
                continue;
            }
            if byte == 1 && zeros >= 2 {
                return Some((from + i - zeros, zeros + 1));
            }
            zeros = 0;
        }
        None
    }

    /// Packetize `access_unit` into `out`, one payload after another, and
    /// add each one's length to `lens`. Returns the bytes written.
    ///
    /// `out` must hold [`bound`](Self::bound) bytes. It is checked before
    /// anything is written or remembered, so an error leaves the parameter
    /// sets that were waiting still waiting.
    pub(crate) fn packetize(
        &mut self,
        mtu: usize,
        access_unit: &[u8],
        out: &mut [u8],
        lens: &mut Vec<usize>,
    ) -> Result<usize> {
        if access_unit.is_empty() || mtu == 0 {
            return Ok(0);
        }
        let bound = Self::bound(access_unit.len(), mtu);
        if out.len() < bound {
            return Err(Error::Element(format!(
                "rtph264pay: {} bytes of output for an access unit of {} — it may need {bound}",
                out.len(),
                access_unit.len()
            )));
        }

        let mut written = 0;
        match Self::next_start_code(access_unit, 0) {
            // No start code anywhere: the buffer is one NAL unit.
            None => self.unit(access_unit, mtu, out, &mut written, lens),
            Some((start, len)) => {
                let mut from = start + len;
                loop {
                    match Self::next_start_code(access_unit, from) {
                        Some((next, len)) => {
                            self.unit(&access_unit[from..next], mtu, out, &mut written, lens);
                            from = next + len;
                        }
                        None => {
                            self.unit(&access_unit[from..], mtu, out, &mut written, lens);
                            break;
                        }
                    }
                }
            }
        }
        Ok(written)
    }

    /// One payload: `parts`, back to back.
    fn packet(parts: &[&[u8]], out: &mut [u8], written: &mut usize, lens: &mut Vec<usize>) {
        let start = *written;
        for part in parts {
            out[*written..*written + part.len()].copy_from_slice(part);
            *written += part.len();
        }
        lens.push(*written - start);
    }

    /// The payloads of one NAL unit.
    fn unit(
        &mut self,
        nal: &[u8],
        mtu: usize,
        out: &mut [u8],
        written: &mut usize,
        lens: &mut Vec<usize>,
    ) {
        let Some(&header) = nal.first() else {
            return;
        };
        let nal_type = header & NAL_TYPE_MASK;
        match nal_type {
            NAL_AUD | NAL_FILLER => return,
            NAL_SPS => {
                self.sps.clear();
                self.sps.extend_from_slice(nal);
                self.has_sps = true;
                return;
            }
            NAL_PPS => {
                self.pps.clear();
                self.pps.extend_from_slice(nal);
                self.has_pps = true;
                return;
            }
            _ => {}
        }

        if self.has_sps && self.has_pps {
            let len = 1 + 2 + self.sps.len() + 2 + self.pps.len();
            if len <= mtu {
                Self::packet(
                    &[
                        &[STAP_A_HEADER],
                        &(self.sps.len() as u16).to_be_bytes(),
                        &self.sps,
                        &(self.pps.len() as u16).to_be_bytes(),
                        &self.pps,
                    ],
                    out,
                    written,
                    lens,
                );
            }
            self.has_sps = false;
            self.has_pps = false;
        }

        if nal.len() <= mtu {
            Self::packet(&[nal], out, written, lens);
            return;
        }

        // FU-A: the NAL header is carried by the indicator and the FU
        // header, and the rest of the unit goes out in runs.
        let Some(fragment) = mtu.checked_sub(FU_HEADER_LEN).filter(|size| *size > 0) else {
            return;
        };
        let indicator = NAL_FU_A | (header & NAL_REF_IDC_MASK);
        let body = &nal[1..];
        let last = body.len().div_ceil(fragment) - 1;
        for (n, run) in body.chunks(fragment).enumerate() {
            let mut fu = nal_type;
            if n == 0 {
                fu |= FU_START;
            } else if n == last {
                fu |= FU_END;
            }
            Self::packet(&[&[indicator, fu], run], out, written, lens);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use rtp::codecs::h264::{H264Packet, H264Payloader};
    use rtp::packetizer::{Depacketizer, Payloader};

    fn arena() -> OutputArena {
        OutputArena::new(8).with_min_slot_size(4096).grow_to_fit()
    }

    /// A NAL unit of `len` bytes: `header`, then bytes that are never a
    /// start code.
    fn nal(header: u8, len: usize, seed: usize) -> Vec<u8> {
        let mut unit = vec![header];
        unit.extend((1..len).map(|i| 0x80 | ((i * 7 + seed) as u8 & 0x7f)));
        unit
    }

    /// Access units with everything in them that changes what is sent:
    /// parameter sets, delimiters, filler, units under, at and over the MTU
    /// and over it many times, three- and four-byte start codes, trailing
    /// zeros, and a buffer with no start code at all.
    fn corpus() -> Vec<Vec<u8>> {
        let join = |units: &[&[u8]], code: &[u8]| -> Vec<u8> {
            units
                .iter()
                .flat_map(|unit| code.iter().chain(unit.iter()).copied())
                .collect()
        };
        let (aud, sps, pps) = (nal(0x09, 2, 0), nal(0x67, 24, 1), nal(0x68, 6, 2));
        let filler = nal(0x0c, 30, 3);
        let mut units = vec![
            join(&[&aud, &sps, &pps, &nal(0x65, 5_000, 4)], &[0, 0, 0, 1]),
            join(&[&nal(0x41, 300, 5)], &[0, 0, 1]),
            join(&[&aud, &nal(0x41, 99, 6), &filler], &[0, 0, 0, 1]),
            join(&[&nal(0x41, 100, 7)], &[0, 0, 0, 1]),
            join(&[&nal(0x41, 101, 8)], &[0, 0, 0, 0, 1]),
            // Parameter sets in one access unit, the picture in the next.
            join(&[&sps, &pps], &[0, 0, 0, 1]),
            join(&[&nal(0x65, 197, 9), &nal(0x61, 198, 10)], &[0, 0, 1]),
            // An SPS alone is held, and replaced by the one after it.
            join(&[&sps], &[0, 0, 0, 1]),
            join(
                &[&nal(0x67, 30, 11), &pps, &nal(0x25, 99, 12)],
                &[0, 0, 0, 1],
            ),
            // No start code: the buffer is the NAL unit.
            nal(0x41, 250, 13),
            nal(0x06, 12, 14),
        ];
        // Trailing zeros before a start code are not the unit's.
        let mut padded = join(&[&nal(0x41, 50, 15)], &[0, 0, 1]);
        padded.extend([0, 0, 0, 0, 0, 1]);
        padded.extend(nal(0x41, 400, 16));
        units.push(padded);
        units
    }

    /// The packetizer was written to put packets where they leave from, not
    /// to make different ones: over the corpus, at an MTU that fragments
    /// and one that does not, it makes exactly the payloads `rtp` 0.17 does
    /// — the same parameter sets held, the same units dropped.
    #[test]
    fn the_payloads_are_the_ones_the_rtp_crate_makes() {
        for mtu in [100, 1400, 3] {
            let mut theirs = H264Payloader::default();
            let mut ours = H264Packetizer::default();
            let mut lens = Vec::new();
            for (n, access_unit) in corpus().into_iter().enumerate() {
                let expected: Vec<Vec<u8>> = theirs
                    .payload(mtu, &Bytes::from(access_unit.clone()))
                    .unwrap()
                    .into_iter()
                    .map(|payload| payload.to_vec())
                    .collect();

                let mut out = vec![0u8; H264Packetizer::bound(access_unit.len(), mtu)];
                lens.clear();
                let written = ours
                    .packetize(mtu, &access_unit, &mut out, &mut lens)
                    .unwrap();
                assert_eq!(written, lens.iter().sum::<usize>());
                let mut at = 0;
                let got: Vec<Vec<u8>> = lens
                    .iter()
                    .map(|len| {
                        at += len;
                        out[at - len..at].to_vec()
                    })
                    .collect();
                assert!(got == expected, "access unit {n} at an MTU of {mtu}");
            }
        }
    }

    /// The room asked for is enough for the worst an access unit can do:
    /// nothing but NAL units one byte over the MTU, each two fragments.
    #[test]
    fn the_bound_holds_for_the_least_dense_access_unit() {
        for mtu in [3usize, 4, 9, 100, 1400] {
            // A body of `mtu` bytes in runs of `mtu - 2`.
            let fragments = mtu.div_ceil(mtu - 2);
            let unit = nal(0x41, mtu + 1, 0);
            let access_unit: Vec<u8> = (0..40)
                .flat_map(|_| [0, 0, 1].into_iter().chain(unit.iter().copied()))
                .collect();
            let mut out = vec![0u8; H264Packetizer::bound(access_unit.len(), mtu)];
            let mut lens = Vec::new();
            let written = H264Packetizer::default()
                .packetize(mtu, &access_unit, &mut out, &mut lens)
                .unwrap();
            assert_eq!(lens.len(), 40 * fragments, "MTU {mtu}");
            assert!(written <= out.len());
        }
        // And too little room is an error before anything is remembered.
        let mut packetizer = H264Packetizer::default();
        let sps = nal(0x67, 24, 1);
        let mut small = [0u8; 8];
        assert!(
            packetizer
                .packetize(1400, &sps, &mut small, &mut Vec::new())
                .is_err()
        );
        assert!(!packetizer.has_sps);
    }

    /// Push `payloads` through a depacketizer and collect what completes.
    fn depacketize(avc: bool, payloads: &[Vec<u8>]) -> (Vec<Vec<u8>>, Vec<Discard>) {
        let mut arena = arena();
        let mut depacketizer = H264Depacketizer::default();
        depacketizer.avc(avc);
        let mut out = Assembly::default();
        let (mut units, mut dropped) = (Vec::new(), Vec::new());
        for payload in payloads {
            match depacketizer
                .push(payload, &mut out, &mut arena, "test")
                .unwrap()
            {
                Pushed::Complete => {
                    units.push(out.bytes().to_vec());
                    assert!(out.take().is_some());
                }
                Pushed::Partial => {}
                Pushed::Dropped(reason) => dropped.push(reason),
            }
        }
        (units, dropped)
    }

    /// What our packetizer makes of an access unit.
    fn packets(access_unit: &[u8], mtu: usize) -> Vec<Vec<u8>> {
        let mut out = vec![0u8; H264Packetizer::bound(access_unit.len(), mtu)];
        let mut lens = Vec::new();
        H264Packetizer::default()
            .packetize(mtu, access_unit, &mut out, &mut lens)
            .unwrap();
        let mut at = 0;
        lens.iter()
            .map(|len| {
                at += len;
                out[at - len..at].to_vec()
            })
            .collect()
    }

    /// On a stream with nothing lost, the depacketizer gives what `rtp`
    /// 0.17's does, in both framings: single units, the STAP-A, and units
    /// put back together from fragments.
    #[test]
    fn an_intact_stream_depacketizes_as_the_rtp_crate_does() {
        let payloads: Vec<Vec<u8>> = corpus()
            .iter()
            .flat_map(|access_unit| {
                let mut theirs = H264Payloader::default();
                theirs
                    .payload(100, &Bytes::from(access_unit.clone()))
                    .unwrap()
            })
            .map(|payload| payload.to_vec())
            .collect();
        assert!(payloads.len() > 60);

        for avc in [false, true] {
            let mut theirs = H264Packet::default();
            theirs.is_avc = avc;
            let expected: Vec<Vec<u8>> = payloads
                .iter()
                .map(|payload| theirs.depacketize(&Bytes::from(payload.clone())).unwrap())
                .filter(|unit| !unit.is_empty())
                .map(|unit| unit.to_vec())
                .collect();
            let (units, dropped) = depacketize(avc, &payloads);
            assert!(dropped.is_empty(), "{dropped:?}");
            assert!(units == expected, "avc: {avc}");
        }
    }

    /// A unit whose last fragment is lost is not glued to the next one, and
    /// a unit whose first fragment is lost does not come out headless.
    #[test]
    fn a_lost_fragment_costs_its_own_unit_and_no_other() {
        let first = [&[0, 0, 1][..], &nal(0x65, 450, 1)].concat();
        let second = [&[0, 0, 1][..], &nal(0x41, 450, 2)].concat();
        let (a, b) = (packets(&first, 100), packets(&second, 100));
        assert_eq!((a.len(), b.len()), (5, 5));

        // The end of the first is lost.
        let stream: Vec<Vec<u8>> = a[..4].iter().chain(b.iter()).cloned().collect();
        let (units, dropped) = depacketize(false, &stream);
        assert_eq!(units, [[&START_CODE[..], &nal(0x41, 450, 2)].concat()]);
        assert!(dropped.is_empty());

        // The start of the second is lost: its other fragments are orphans.
        let stream: Vec<Vec<u8>> = a.iter().chain(b[1..].iter()).cloned().collect();
        let (units, dropped) = depacketize(false, &stream);
        assert_eq!(units, [[&START_CODE[..], &nal(0x65, 450, 1)].concat()]);
        assert_eq!(dropped, [Discard::OrphanFragment; 4]);

        // A single unit in the middle of a fragmented one ends it.
        let single = nal(0x41, 20, 3);
        let stream = vec![a[0].clone(), a[1].clone(), single.clone(), a[2].clone()];
        let (units, dropped) = depacketize(false, &stream);
        assert_eq!(units, [[&START_CODE[..], &single].concat()]);
        assert_eq!(dropped, [Discard::OrphanFragment]);
    }

    /// Nothing a network can deliver is an error: it is dropped, and the
    /// stream goes on.
    #[test]
    fn damage_is_dropped_and_the_stream_goes_on() {
        let good = nal(0x41, 20, 1);
        let stream = vec![
            vec![],
            // A STAP-A whose second length runs off the end.
            vec![0x78, 0, 2, 0x67, 0x42, 0, 9, 0x68],
            // A STAP-A with nothing in it, and one cut inside a length.
            vec![0x78],
            vec![0x78, 0, 1, 0x67, 0],
            // FU-A with no FU header.
            vec![0x7c],
            // Interleaved mode, and a reserved type.
            vec![0x79, 1, 2, 3],
            vec![0x1f, 1, 2, 3],
            good.clone(),
            // End of sequence: a header and nothing else.
            vec![0x0a],
        ];
        let (units, dropped) = depacketize(false, &stream);
        assert_eq!(
            units,
            [
                [&START_CODE[..], &good].concat(),
                [&START_CODE[..], &[0x0a]].concat()
            ]
        );
        assert_eq!(
            dropped,
            [
                Discard::Malformed,
                Discard::Malformed,
                Discard::Malformed,
                Discard::Malformed,
                Discard::Malformed,
                Discard::Unsupported,
                Discard::Unsupported,
            ]
        );
    }

    /// A unit that outgrows the slot it started in is moved to a larger
    /// one and comes out whole; and its length prefix, in AVC framing, is
    /// the length it came to.
    #[test]
    fn a_unit_larger_than_its_slot_is_moved_and_not_cut() {
        let unit = nal(0x65, 40_000, 1);
        let access_unit = [&[0, 0, 0, 1][..], &unit].concat();
        let payloads = packets(&access_unit, 1400);
        assert!(payloads.len() > 25);

        let (units, _) = depacketize(false, &payloads);
        assert_eq!(units, [[&START_CODE[..], &unit].concat()]);

        let (units, _) = depacketize(true, &payloads);
        assert_eq!(
            units,
            [[&(unit.len() as u32).to_be_bytes()[..], &unit].concat()]
        );
    }

    /// With no slot to be had the packet is refused and its unit with it:
    /// the fragments that follow find nothing to join.
    #[test]
    fn without_a_slot_the_unit_is_given_up_whole() {
        let mut arena = OutputArena::new(1).with_min_slot_size(256);
        arena.set_slots(1);
        let mut depacketizer = H264Depacketizer::default();
        let mut out = Assembly::default();
        let access_unit = [&[0, 0, 1][..], &nal(0x65, 450, 1)].concat();
        let payloads = packets(&access_unit, 100);

        // Someone downstream holds the only slot.
        let held = arena.acquire(16, "test").unwrap();
        assert!(matches!(
            depacketizer.push(&payloads[0], &mut out, &mut arena, "test"),
            Err(Error::PoolExhausted)
        ));
        drop(held);
        if let Some(arena) = arena.arena() {
            arena.reclaim();
        }
        for payload in &payloads[1..] {
            assert_eq!(
                depacketizer
                    .push(payload, &mut out, &mut arena, "test")
                    .unwrap(),
                Pushed::Dropped(Discard::OrphanFragment)
            );
        }
        assert_eq!(out.len(), 0);
    }
}
