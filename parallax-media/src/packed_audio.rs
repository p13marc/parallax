//! Packed audio: an HLS audio segment that is the elementary stream itself
//! (#360).
//!
//! RFC 8216 §3.4 lets a segment of audio skip the container: the ADTS frames
//! are written one after another, and the only thing in front of them is an
//! ID3 tag whose `PRIV` frame says when the first one plays — the timestamp
//! a transport stream would have put in a PES header, on the same 90 kHz
//! clock as the video it goes with. YouTube serves every audio rendition this
//! way, behind playlists that call the segments `seg.ts`.
//!
//! [`PackedAudio`] turns such bytes into one buffer per ADTS frame, stamped
//! from the tag and a sample count, and hands them out as [`TsFrame`]s — so
//! that the engine's `TsDemuxElement`, which reads an HLS presentation's video, can read
//! its audio rendition beside it and order the two by time.
//!
//! AAC in ADTS is the only payload read. Packed audio may also be AC-3,
//! E-AC-3 or MP3; those are refused by name, once, and dropped.

use crate::clock::ClockTime;
use crate::codec::adts::{self, AdtsClock, AdtsHeader};
use crate::codec::id3::{self, TagStart};
use crate::error::{Error, Result};
use crate::format::{AudioCodec, MediaFormat};
use crate::metadata::{BufferFlags, Metadata};
use crate::output::{UnitStore, VecStore};
use crate::ts::{TsFrame, TsStreamType, Unwrap33, ticks_to_ns};

/// Reads packed audio segments into ADTS access units. See the module docs.
pub struct PackedAudio<S: UnitStore = VecStore> {
    /// Bytes not yet turned into frames: the head of a tag or of a frame
    /// that a call boundary cut in two.
    carry: Vec<u8>,
    /// Frame timestamps, counted from the last tag that carried one.
    clock: AdtsClock,
    /// The tags' timestamps, unwrapped across their 33-bit rollover.
    unwrap: Unwrap33,
    /// The frames one call found, before they have a slot. Kept between
    /// calls so that finding them allocates nothing.
    found: Vec<Found>,
    store: S,
    /// The next frame is the first after a break, and says so.
    discont_next: bool,
    /// Rate-limits the lost-sync warning.
    resyncs: u64,
}

/// One frame [`PackedAudio::scan`] found, as offsets into what it scanned.
struct Found {
    start: usize,
    len: usize,
    pts: Option<u64>,
    duration: u64,
}

impl<S: UnitStore + Default> PackedAudio<S> {
    /// What the frames give as their PID. Packed audio has none; this is
    /// outside the 13-bit range, so it is never a transport stream's.
    pub const PID: u16 = 0x2000;

    /// A tag this large is not the head of an audio segment, whatever its
    /// header says: it would be held, waiting for the rest, for ever.
    const MAX_TAG: usize = 1 << 20;

    /// A new reader, at the start of a stream.
    pub fn new() -> Self {
        Self {
            carry: Vec::new(),
            clock: AdtsClock::default(),
            unwrap: Unwrap33::default(),
            found: Vec::new(),
            store: S::default(),
            discont_next: false,
            resyncs: 0,
        }
    }

    /// Whether `data` reads as the start of packed audio: an ID3 tag, or an
    /// ADTS header.
    pub fn looks_like(data: &[u8]) -> bool {
        matches!(id3::tag_start(data), TagStart::Tag(_)) || AdtsHeader::parse(data).is_some()
    }

    /// The store frames are written to — the engine sizes its arena
    /// through this.
    pub fn store_mut(&mut self) -> &mut S {
        &mut self.store
    }

    /// Read `data`, the next bytes of the stream, and append the frames it
    /// completes to `out`.
    ///
    /// Every frame of one call shares one run of the store, as `TsDemux`'s
    /// do. With none free nothing is lost: the bytes wait, and come out of a
    /// later call.
    ///
    /// # Errors
    ///
    /// The store's refusal of a run — asking again cannot help, so the
    /// frames that run held are dropped and nothing of `data` is kept.
    pub fn push_into(&mut self, data: &[u8], out: &mut Vec<TsFrame<S::Unit>>) -> Result<()> {
        if self.carry.is_empty() {
            let consumed = self.take(data, out)?;
            self.carry.extend_from_slice(&data[consumed..]);
        } else {
            self.carry.extend_from_slice(data);
            let mut carry = std::mem::take(&mut self.carry);
            // On a refusal `carry` is dropped here, with the frames in it.
            let consumed = self.take(&carry, out)?;
            carry.drain(..consumed);
            self.carry = carry;
        }
        // What is carried is the head of one tag or one frame. Past what
        // either can be, it is neither — and held, it would only grow.
        if self.carry.len() > Self::MAX_TAG + adts::HEADER_LEN {
            tracing::warn!(
                "packed audio: {} bytes that are neither a tag nor a frame — dropped",
                self.carry.len()
            );
            self.carry.clear();
            self.clock.lose_time();
        }
        Ok(())
    }

    /// The stream ends: whatever is complete comes out, the rest is lost.
    pub fn flush_into(&mut self, out: &mut Vec<TsFrame<S::Unit>>) {
        let mut carry = std::mem::take(&mut self.carry);
        if let Err(e) = self.take(&carry, out) {
            tracing::warn!("{e}");
        }
        carry.clear();
        self.carry = carry;
    }

    /// What follows does not continue what came before — a segment was
    /// skipped, or the playlist says the timeline breaks here. The partial
    /// frame is dropped, the time is forgotten until the next tag, and the
    /// next frame is flagged `DISCONT`.
    pub fn discontinuity(&mut self) {
        self.carry.clear();
        self.clock.lose_time();
        self.unwrap.restart();
        self.discont_next = true;
    }

    /// Forget the stream position, as a flushing seek does. Unlike a
    /// [`discontinuity`](Self::discontinuity), the timestamps that follow
    /// are unwrapped against the ones before: a seek moves through the
    /// timeline, it does not start another.
    pub fn reset(&mut self) {
        self.carry.clear();
        self.clock.lose_time();
        self.discont_next = false;
    }

    /// Turn the frames `bytes` completes into buffers. Returns how many
    /// bytes were used; the rest is the caller's to keep.
    ///
    /// `Err` is the store refusing the run: the frames found are dropped and
    /// the clock no longer knows where it is.
    fn take(&mut self, bytes: &[u8], out: &mut Vec<TsFrame<S::Unit>>) -> Result<usize> {
        let before = self.clock;
        let consumed = self.scan(bytes);
        if self.found.is_empty() {
            return Ok(consumed);
        }
        let total: usize = self.found.iter().map(|f| f.len).sum();
        let mut slot = match self.store.acquire(total) {
            Ok(Some(slot)) => slot,
            Ok(None) => {
                // Nothing taken: the next call reads the same bytes again,
                // from the same clock.
                tracing::debug!("packed audio: no output slot free; waiting");
                self.clock = before;
                self.found.clear();
                return Ok(0);
            }
            Err(e) => {
                let lost = self.found.len();
                self.found.clear();
                self.clock.lose_time();
                return Err(Error::Element(format!(
                    "packed audio: the store refused a run of {total} bytes ({e}); \
                     {lost} frame(s) dropped"
                )));
            }
        };
        let data = S::bytes(&mut slot);
        let mut at = 0;
        for found in &self.found {
            data[at..at + found.len].copy_from_slice(&bytes[found.start..found.start + found.len]);
            at += found.len;
        }
        let run = self.store.seal(slot, at);
        let mut offset = 0;
        for found in self.found.drain(..) {
            let pts = found.pts.map(ClockTime::from_nanos);
            let mut metadata = Metadata::new();
            metadata.stream_id = u32::from(Self::PID);
            // No timestamp is `NONE`, not zero: zero is a time.
            metadata.pts = pts.unwrap_or(ClockTime::NONE);
            if let Some(pts) = pts {
                metadata.dts = pts;
            }
            metadata.duration = ClockTime::from_nanos(found.duration);
            metadata.format = Some(MediaFormat::Audio(AudioCodec::Aac));
            if std::mem::take(&mut self.discont_next) {
                metadata.flags |= BufferFlags::DISCONT;
            }
            out.push(TsFrame {
                buffer: self.store.unit(&run, offset, found.len, metadata),
                pid: Self::PID,
                stream_type: TsStreamType::AacAdts,
                pts,
                dts: pts,
            });
            offset += found.len;
        }
        Ok(consumed)
    }

    /// Find the frames in `bytes`, reading tags on the way, into
    /// `self.found`. Returns where reading stopped: at the end, or at the
    /// head of a tag or frame whose rest is not here yet.
    fn scan(&mut self, bytes: &[u8]) -> usize {
        let mut at = 0;
        while at < bytes.len() {
            let rest = &bytes[at..];
            match id3::tag_start(rest) {
                TagStart::NeedMore => break,
                TagStart::Tag(len) if len <= Self::MAX_TAG => {
                    if rest.len() < len {
                        break;
                    }
                    // A tag without the timestamp — timed metadata — leaves
                    // the count running.
                    if let Some(ticks) = id3::transport_stream_timestamp(&rest[..len]) {
                        let ticks = self.unwrap.unwrap(ticks);
                        self.clock.reanchor(Some(ticks_to_ns(ticks)));
                    }
                    at += len;
                    continue;
                }
                TagStart::Tag(_) | TagStart::No => {}
            }
            match AdtsHeader::parse(rest) {
                Some(header) if rest.len() >= header.frame_len => {
                    let pts = self.clock.stamp(&header);
                    self.found.push(Found {
                        start: at,
                        len: header.frame_len,
                        pts,
                        duration: header.duration_ns(),
                    });
                    at += header.frame_len;
                }
                // The head of a frame whose rest is still to come.
                Some(_) => break,
                None if rest.len() < adts::HEADER_LEN && rest[0] == 0xFF => break,
                None => {
                    self.lost_sync(rest);
                    // The count no longer says where in time the stream is;
                    // the next tag will.
                    self.clock.lose_time();
                    match Self::resync(&rest[1..]) {
                        Some(skip) => at += 1 + skip,
                        // Nothing to read here. The last few bytes could be
                        // the head of a header, so they stay.
                        None => {
                            at = bytes.len().saturating_sub(adts::HEADER_LEN - 1).max(at + 1);
                        }
                    }
                }
            }
        }
        at
    }

    /// Where reading can take up again in `data`: the next ADTS frame that
    /// leads somewhere, or the next tag.
    fn resync(data: &[u8]) -> Option<usize> {
        let tag = data
            .windows(3)
            .position(|w| w == b"ID3")
            .filter(|&at| matches!(id3::tag_start(&data[at..]), TagStart::Tag(_)));
        let frame = adts::find_sync(data);
        match (tag, frame) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    fn lost_sync(&mut self, rest: &[u8]) {
        self.resyncs += 1;
        let resyncs = self.resyncs;
        if resyncs != 1 && !resyncs.is_power_of_two() {
            return;
        }
        let what = if adts::is_loas(rest) {
            "this looks like LATM/LOAS framing, which is not read"
        } else if rest.len() >= 2 && rest[0] == 0x0B && rest[1] == 0x77 {
            "this looks like AC-3 or E-AC-3, which packed audio may carry and this does not read"
        } else if rest.len() >= 2 && rest[0] == 0xFF && rest[1] & 0xE0 == 0xE0 {
            "this looks like MPEG audio (MP3), which packed audio may carry and this does not read"
        } else {
            "resynchronising"
        };
        tracing::warn!("packed audio: not an ADTS frame ({resyncs} time(s)); {what}");
    }
}

impl<S: UnitStore + Default> Default for PackedAudio<S> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::adts::AdtsConfig;

    type PackedAudio = super::PackedAudio<VecStore>;
    type TsFrame = crate::ts::TsFrame<crate::output::SharedUnit>;

    /// AAC-LC, 48 kHz, stereo: a frame is 1024 samples, 21.333… ms.
    const CONFIG: AdtsConfig = AdtsConfig {
        object_type: 2,
        frequency_index: 3,
        channel_configuration: 2,
    };

    fn frame(fill: u8, payload: usize) -> Vec<u8> {
        let mut frame = CONFIG.header(payload).unwrap().to_vec();
        frame.extend(std::iter::repeat_n(fill, payload));
        frame
    }

    /// A segment as a packager writes it: the tag, then `count` frames.
    fn segment(ticks: u64, first: u8, count: u8) -> Vec<u8> {
        let mut bytes = id3::timestamp_tag(ticks);
        for i in 0..count {
            bytes.extend(frame(first + i, 20 + usize::from(i)));
        }
        bytes
    }

    fn read(packed: &mut PackedAudio, chunks: &[&[u8]]) -> Vec<TsFrame> {
        let mut out = Vec::new();
        for chunk in chunks {
            packed.push_into(chunk, &mut out).unwrap();
        }
        out
    }

    fn told(frames: &[TsFrame]) -> Vec<(Option<u64>, Vec<u8>, bool)> {
        frames
            .iter()
            .map(|f| {
                (
                    f.pts.map(|p| p.nanos()),
                    f.buffer.as_bytes().to_vec(),
                    f.buffer.metadata().is_discont(),
                )
            })
            .collect()
    }

    const FRAME_NS: u64 = 1024 * 1_000_000_000 / 48_000;

    #[test]
    fn frames_are_stamped_from_the_tag_by_counting_samples() {
        let mut packed = PackedAudio::new();
        let frames = read(&mut packed, &[&segment(90_000, 1, 3)]);
        assert_eq!(frames.len(), 3);
        for (i, f) in frames.iter().enumerate() {
            let pts = 1_000_000_000 + i as u64 * 1024 * 1_000_000_000 / 48_000;
            assert_eq!(f.pts, Some(ClockTime::from_nanos(pts)));
            assert_eq!(f.dts, f.pts);
            let meta = f.buffer.metadata();
            assert_eq!(meta.duration, ClockTime::from_nanos(FRAME_NS));
            assert_eq!(meta.format, Some(MediaFormat::Audio(AudioCodec::Aac)));
            assert_eq!(meta.stream_id, u32::from(PackedAudio::PID));
            assert_eq!(f.stream_type, TsStreamType::AacAdts);
            // The header stays on, as it does out of a transport stream.
            assert!(AdtsHeader::parse(f.buffer.as_bytes()).is_some());
        }
    }

    #[test]
    fn however_the_stream_is_cut_the_frames_are_the_same() {
        let mut stream = segment(9_000, 1, 4);
        stream.extend(segment(9_000 + 4 * 1920, 10, 3));
        let whole = told(&read(&mut PackedAudio::new(), &[&stream]));
        assert_eq!(whole.len(), 7);
        for cut in 1..stream.len() {
            let (a, b) = stream.split_at(cut);
            assert_eq!(
                told(&read(&mut PackedAudio::new(), &[a, b])),
                whole,
                "cut at {cut}"
            );
        }
        let bytes: Vec<&[u8]> = stream.chunks(1).collect();
        assert_eq!(told(&read(&mut PackedAudio::new(), &bytes)), whole);
    }

    #[test]
    fn each_tag_restarts_the_count() {
        // The second segment's tag says 1 s, whatever the count says.
        let mut stream = segment(0, 1, 2);
        stream.extend(segment(90_000, 5, 1));
        let frames = read(&mut PackedAudio::new(), &[&stream]);
        assert_eq!(frames[2].pts, Some(ClockTime::from_secs(1)));
    }

    #[test]
    fn a_tag_without_a_timestamp_leaves_the_count_running() {
        let mut stream = segment(0, 1, 1);
        // Timed metadata: an ID3 tag with no PRIV frame, between frames.
        stream.extend(b"ID3\x04\x00\x00\x00\x00\x00\x04\x00\x00\x00\x00");
        stream.extend(frame(9, 20));
        let frames = read(&mut PackedAudio::new(), &[&stream]);
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[1].pts, Some(ClockTime::from_nanos(FRAME_NS)));
    }

    #[test]
    fn a_discontinuity_flags_the_next_frame_and_forgets_the_time() {
        let mut packed = PackedAudio::new();
        let first = read(&mut packed, &[&segment(0, 1, 2)]);
        assert!(first.iter().all(|f| !f.buffer.metadata().is_discont()));
        // A partial frame is in hand when the break comes.
        packed
            .push_into(&frame(1, 20)[..10], &mut Vec::new())
            .unwrap();
        packed.discontinuity();
        assert!(packed.carry.is_empty());
        let after = read(&mut packed, &[&segment(450_000, 7, 2)]);
        assert_eq!(after.len(), 2);
        assert!(after[0].buffer.metadata().is_discont());
        assert!(!after[1].buffer.metadata().is_discont());
        assert_eq!(after[0].pts, Some(ClockTime::from_secs(5)));
    }

    #[test]
    fn frames_before_any_timestamp_are_unstamped_not_zero() {
        let mut stream = frame(1, 20);
        stream.extend(segment(90_000, 2, 1));
        let frames = read(&mut PackedAudio::new(), &[&stream]);
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].pts, None);
        assert_eq!(frames[0].buffer.metadata().pts, ClockTime::NONE);
        assert_eq!(frames[1].pts, Some(ClockTime::from_secs(1)));
    }

    #[test]
    fn junk_is_skipped_and_the_time_waits_for_the_next_tag() {
        let mut stream = segment(0, 1, 1);
        stream.extend([0x12, 0x34, 0x56, 0x78, 0x9A]);
        // Two frames: a header is believed when another follows it.
        stream.extend(frame(2, 20));
        stream.extend(frame(3, 20));
        stream.extend(segment(180_000, 4, 1));
        let frames = read(&mut PackedAudio::new(), &[&stream]);
        assert_eq!(frames.len(), 4);
        assert_eq!(frames[0].pts, Some(ClockTime::ZERO));
        // After the gap, nothing says where the frames are.
        assert_eq!(frames[1].pts, None);
        assert_eq!(frames[2].pts, None);
        assert_eq!(frames[3].pts, Some(ClockTime::from_secs(2)));
    }

    #[test]
    fn the_partial_tail_at_the_end_is_lost_and_the_rest_comes_out() {
        let mut packed = PackedAudio::new();
        let mut stream = segment(0, 1, 2);
        stream.truncate(stream.len() - 3);
        let frames = read(&mut packed, &[&stream]);
        assert_eq!(frames.len(), 1);
        let mut out = Vec::new();
        packed.flush_into(&mut out);
        assert!(out.is_empty());
        assert!(packed.carry.is_empty());
    }

    #[test]
    fn a_rollover_between_segments_keeps_time_moving_forwards() {
        let wrap = 1u64 << 33;
        let mut stream = segment(wrap - 90_000, 1, 1);
        stream.extend(segment(0, 2, 1));
        let frames = read(&mut PackedAudio::new(), &[&stream]);
        let (a, b) = (frames[0].pts.unwrap(), frames[1].pts.unwrap());
        assert_eq!(b.nanos() - a.nanos(), 1_000_000_000);
    }

    #[test]
    fn what_reads_as_packed_audio() {
        assert!(PackedAudio::looks_like(&segment(0, 1, 1)));
        assert!(PackedAudio::looks_like(&frame(1, 20)));
        assert!(!PackedAudio::looks_like(&[0x47, 0x40, 0x00, 0x10]));
    }

    /// A heap store that answers what it is told to.
    #[derive(Default)]
    struct Moody {
        inner: VecStore,
        /// `None`: give. `Some(false)`: none free. `Some(true)`: never.
        refuse: Option<bool>,
    }

    impl UnitStore for Moody {
        type Slot = Vec<u8>;
        type Run = std::sync::Arc<[u8]>;
        type Unit = crate::output::SharedUnit;

        fn acquire(&mut self, len: usize) -> Result<Option<Vec<u8>>> {
            match self.refuse {
                None => self.inner.acquire(len),
                Some(false) => Ok(None),
                Some(true) => Err(Error::AllocationFailed("too large".into())),
            }
        }

        fn bytes(slot: &mut Vec<u8>) -> &mut [u8] {
            slot
        }

        fn seal(&mut self, slot: Vec<u8>, len: usize) -> Self::Run {
            self.inner.seal(slot, len)
        }

        fn unit(&mut self, run: &Self::Run, start: usize, len: usize, m: Metadata) -> Self::Unit {
            self.inner.unit(run, start, len, m)
        }
    }

    /// "None free" keeps the bytes for the next call; "never" is an error,
    /// and the frames of that run are not offered again.
    #[test]
    fn a_store_with_none_free_waits_and_one_that_refuses_errors() {
        let bytes = segment(90_000, 1, 3);

        let mut packed = super::PackedAudio::<Moody>::new();
        packed.store_mut().refuse = Some(false);
        let mut out = Vec::new();
        packed.push_into(&bytes, &mut out).unwrap();
        assert!(out.is_empty());
        packed.store_mut().refuse = None;
        packed.push_into(&[], &mut out).unwrap();
        assert_eq!(out.len(), 3, "nothing lost while waiting");

        let mut packed = super::PackedAudio::<Moody>::new();
        packed.store_mut().refuse = Some(true);
        let mut out = Vec::new();
        let err = packed.push_into(&bytes, &mut out).unwrap_err().to_string();
        assert!(
            err.contains("refused") && err.contains("too large"),
            "{err}"
        );
        packed.store_mut().refuse = None;
        packed.push_into(&[], &mut out).unwrap();
        assert!(out.is_empty(), "the refused run is gone, not retried");
    }
}
