//! ID3v2 tags, as far as HLS needs them: where one ends, and the timestamp a
//! packed audio segment carries in one.
//!
//! An HLS audio rendition is often not a transport stream at all but
//! **packed audio** (RFC 8216 §3.4): the elementary stream — ADTS frames, for
//! AAC — written straight into the segment, with nothing around it. What a
//! transport stream says in its PES headers, when each frame plays, packed
//! audio says once per segment, in an ID3 tag at its head: a `PRIV` frame
//! owned by `com.apple.streaming.transportStreamTimestamp` holding the
//! 33-bit MPEG-2 timestamp of the segment's first sample, on the same 90 kHz
//! clock as the video it goes with. That number is the whole reason this
//! module exists; every other frame in a tag is skipped.
//!
//! Like [`adts`](super::adts), it is byte arithmetic and needs no codec, so
//! it is always compiled.

/// Length of an ID3v2 tag header (and of its footer, when it has one).
pub const HEADER_LEN: usize = 10;

/// The `PRIV` owner whose data is a packed audio segment's timestamp.
pub const TRANSPORT_STREAM_TIMESTAMP: &[u8] = b"com.apple.streaming.transportStreamTimestamp";

/// What the bytes at the start of a run are, read as an ID3v2 tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TagStart {
    /// Not the start of a tag.
    No,
    /// Could be, but too few bytes are held to say: wait for more.
    NeedMore,
    /// A tag of this many bytes in all — header, body and footer.
    Tag(usize),
}

/// Whether `data` begins with an ID3v2 tag, and how long it is.
///
/// A tag is `ID3`, a major version of 2–4, a revision that is not `0xFF`,
/// and a size of four bytes with the top bit of each clear (the
/// "synchsafe" integer every ID3v2 version uses for the tag size). The
/// checks are what keep a run of audio that happens to begin with `ID3`
/// from being skipped as a tag.
pub fn tag_start(data: &[u8]) -> TagStart {
    let magic = b"ID3";
    let head = &data[..data.len().min(magic.len())];
    if head != &magic[..head.len()] {
        return TagStart::No;
    }
    if data.len() < HEADER_LEN {
        return TagStart::NeedMore;
    }
    let (major, revision, flags) = (data[3], data[4], data[5]);
    if !(2..=4).contains(&major) || revision == 0xFF || data[6..10].iter().any(|b| b & 0x80 != 0) {
        return TagStart::No;
    }
    let body = synchsafe(&data[6..10]);
    // Only version 4 has a footer; the flag means something else before it.
    let footer = if major == 4 && flags & 0x10 != 0 {
        HEADER_LEN
    } else {
        0
    };
    TagStart::Tag(HEADER_LEN + body + footer)
}

/// The packed audio timestamp in a complete tag: the 33-bit, 90 kHz value of
/// the `PRIV` frame owned by [`TRANSPORT_STREAM_TIMESTAMP`]. `None` when the
/// tag holds no such frame, or when it cannot be read without guessing.
///
/// Versions 3 and 4 are read. Version 2 has three-letter frame names and no
/// `PRIV` frame, and a tag written with **unsynchronisation** has had a zero
/// byte inserted after every `0xFF` — the sizes then count bytes that are
/// not there, so such a tag is not read at all. Neither is what an HLS
/// packager writes.
pub fn transport_stream_timestamp(tag: &[u8]) -> Option<u64> {
    let TagStart::Tag(len) = tag_start(tag) else {
        return None;
    };
    let tag = tag.get(..len)?;
    let (major, flags) = (tag[3], tag[5]);
    if major < 3 || flags & 0x80 != 0 {
        return None;
    }
    // The frames run to the end of the body; a footer is not one.
    let end = HEADER_LEN + synchsafe(&tag[6..10]);
    let mut at = HEADER_LEN;
    if flags & 0x40 != 0 {
        // An extended header, to step over. Version 3 counts its size
        // without the four bytes that hold it; version 4 counts them, and
        // writes the size synchsafe.
        let size = tag.get(at..at + 4)?;
        at += if major == 3 {
            4 + u32::from_be_bytes(size.try_into().ok()?) as usize
        } else {
            synchsafe(size)
        };
    }
    while at + HEADER_LEN <= end {
        let frame = &tag[at..end];
        let id = &frame[..4];
        // Padding: zeros to the end of the tag.
        if id[0] == 0 {
            return None;
        }
        let size = if major == 3 {
            u32::from_be_bytes(frame[4..8].try_into().ok()?) as usize
        } else {
            synchsafe(&frame[4..8])
        };
        let body = frame.get(HEADER_LEN..HEADER_LEN.checked_add(size)?)?;
        if id == b"PRIV"
            && let Some(owner_end) = body.iter().position(|b| *b == 0)
            && &body[..owner_end] == TRANSPORT_STREAM_TIMESTAMP
        {
            let data = body.get(owner_end + 1..owner_end + 9)?;
            let value = u64::from_be_bytes(data.try_into().ok()?);
            // The field is eight bytes and the timestamp is the low 33 bits
            // of it; the rest is reserved.
            return Some(value & ((1 << 33) - 1));
        }
        at += HEADER_LEN + size;
    }
    None
}

/// A 28-bit integer written seven bits to a byte, top bit clear.
fn synchsafe(bytes: &[u8]) -> usize {
    bytes.iter().fold(0usize, |value, byte| {
        (value << 7) | usize::from(byte & 0x7F)
    })
}

/// A tag holding just a packed audio timestamp, as an HLS packager writes it:
/// version 4, one `PRIV` frame. For tests and fixtures.
pub fn timestamp_tag(ticks: u64) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(TRANSPORT_STREAM_TIMESTAMP);
    body.push(0);
    body.extend_from_slice(&(ticks & ((1 << 33) - 1)).to_be_bytes());

    let mut frame = Vec::with_capacity(HEADER_LEN + body.len());
    frame.extend_from_slice(b"PRIV");
    frame.extend_from_slice(&to_synchsafe(body.len()));
    frame.extend_from_slice(&[0, 0]);
    frame.extend_from_slice(&body);

    let mut tag = Vec::with_capacity(HEADER_LEN + frame.len());
    tag.extend_from_slice(b"ID3");
    tag.extend_from_slice(&[4, 0, 0]);
    tag.extend_from_slice(&to_synchsafe(frame.len()));
    tag.extend_from_slice(&frame);
    tag
}

fn to_synchsafe(value: usize) -> [u8; 4] {
    [
        ((value >> 21) & 0x7F) as u8,
        ((value >> 14) & 0x7F) as u8,
        ((value >> 7) & 0x7F) as u8,
        (value & 0x7F) as u8,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_written_timestamp_is_read_back() {
        for ticks in [0, 1500, 90_000 * 62_105, (1 << 33) - 1] {
            let tag = timestamp_tag(ticks);
            assert_eq!(tag_start(&tag), TagStart::Tag(tag.len()));
            assert_eq!(transport_stream_timestamp(&tag), Some(ticks));
        }
    }

    /// The tag YouTube served on 2026-12-05, byte for byte but for the
    /// timestamp (it was zero): version 3, one `PRIV` frame.
    #[test]
    fn a_version_3_tag_as_served_is_read() {
        let mut tag = b"ID3\x03\x00\x00\x00\x00\x00\x3f".to_vec();
        tag.extend_from_slice(b"PRIV\x00\x00\x00\x35\x00\x00");
        tag.extend_from_slice(TRANSPORT_STREAM_TIMESTAMP);
        tag.push(0);
        tag.extend_from_slice(&5_589_538_134u64.to_be_bytes());
        assert_eq!(tag.len(), 73);
        assert_eq!(tag_start(&tag), TagStart::Tag(73));
        assert_eq!(transport_stream_timestamp(&tag), Some(5_589_538_134));
        // Followed by audio, the tag still ends where it says.
        tag.extend_from_slice(&[0xFF, 0xF1, 0x50, 0x80]);
        assert_eq!(tag_start(&tag), TagStart::Tag(73));
    }

    #[test]
    fn the_reserved_bits_are_not_part_of_the_timestamp() {
        let mut tag = timestamp_tag(42);
        let at = tag.len() - 8;
        tag[at] = 0xFF;
        assert_eq!(transport_stream_timestamp(&tag), Some(42));
    }

    #[test]
    fn a_short_run_that_could_be_a_tag_asks_for_more() {
        assert_eq!(tag_start(b""), TagStart::NeedMore);
        assert_eq!(tag_start(b"I"), TagStart::NeedMore);
        assert_eq!(tag_start(b"ID3\x04\x00"), TagStart::NeedMore);
        assert_eq!(tag_start(b"IX"), TagStart::No);
        assert_eq!(tag_start(&[0xFF, 0xF1]), TagStart::No);
    }

    #[test]
    fn a_header_that_is_not_one_is_not_a_tag() {
        // A size byte with its top bit set is not synchsafe.
        assert_eq!(tag_start(b"ID3\x04\x00\x00\x00\x00\x00\x80"), TagStart::No);
        assert_eq!(tag_start(b"ID3\x09\x00\x00\x00\x00\x00\x01"), TagStart::No);
        assert_eq!(tag_start(b"ID3\x04\xFF\x00\x00\x00\x00\x01"), TagStart::No);
    }

    #[test]
    fn a_version_4_footer_counts_in_the_length() {
        let mut tag = timestamp_tag(7);
        tag[5] |= 0x10;
        let len = tag.len();
        assert_eq!(tag_start(&tag), TagStart::Tag(len + HEADER_LEN));
    }

    #[test]
    fn other_frames_and_owners_are_stepped_over() {
        // A TXXX frame, a PRIV frame of someone else's, then the timestamp.
        let mut frames = Vec::new();
        for (id, body) in [
            (&b"TXXX"[..], &b"\x03note\x00hello"[..]),
            (&b"PRIV"[..], &b"com.example\x00\x01\x02"[..]),
        ] {
            frames.extend_from_slice(id);
            frames.extend_from_slice(&to_synchsafe(body.len()));
            frames.extend_from_slice(&[0, 0]);
            frames.extend_from_slice(body);
        }
        let stamp = timestamp_tag(9_000);
        frames.extend_from_slice(&stamp[HEADER_LEN..]);
        frames.extend_from_slice(&[0; 16]); // padding
        let mut tag = b"ID3\x04\x00\x00".to_vec();
        tag.extend_from_slice(&to_synchsafe(frames.len()));
        tag.extend_from_slice(&frames);
        assert_eq!(transport_stream_timestamp(&tag), Some(9_000));
    }

    #[test]
    fn what_cannot_be_read_without_guessing_is_not() {
        let mut unsynchronised = timestamp_tag(9_000);
        unsynchronised[5] |= 0x80;
        assert_eq!(transport_stream_timestamp(&unsynchronised), None);

        let mut version_2 = timestamp_tag(9_000);
        version_2[3] = 2;
        assert_eq!(transport_stream_timestamp(&version_2), None);

        // A frame that claims to run past the tag.
        let mut truncated = timestamp_tag(9_000);
        let frame_size = HEADER_LEN + 4;
        truncated[frame_size..frame_size + 4].copy_from_slice(&to_synchsafe(1000));
        assert_eq!(transport_stream_timestamp(&truncated), None);

        // No timestamp at all.
        let mut other = b"ID3\x04\x00\x00".to_vec();
        other.extend_from_slice(&to_synchsafe(16));
        other.extend_from_slice(&[0; 16]);
        assert_eq!(transport_stream_timestamp(&other), None);
    }
}
