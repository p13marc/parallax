//! A `tx3g` sample's text (3GPP TS 26.245), as UTF-8 in the slot it leaves in.
//!
//! A sample is a 16-bit length, that many bytes of text, then style boxes
//! this tree does not read. The text is UTF-8, or UTF-16 announced by its
//! byte-order mark; a UTF-8 text may open with a mark too (#327). Both
//! readers — a sample held in memory and one still in the file — go
//! through here, so they cannot disagree on what a mark means.
//!
//! The text is converted where it lands: [`Tx3gText::room`] is what the slot
//! needs, the raw text goes at [`Tx3gText::at`], and [`Tx3gText::convert`]
//! writes the UTF-8 from the slot's start. No heap is asked for.

/// How a sample's text is written, and where its body starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tx3gText {
    encoding: Encoding,
    /// The bytes the mark takes, which are not text.
    mark: usize,
    /// The bytes of text after the mark.
    body: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Encoding {
    Utf8,
    Utf16 { big_endian: bool },
}

/// A sample's text bytes, after the length prefix and before the style
/// boxes. `None` for a sample with no text: how the format clears the
/// screen, which a cue's own duration already does here.
pub fn tx3g_payload(sample: &[u8]) -> Option<&[u8]> {
    let (prefix, rest) = sample.split_first_chunk::<2>()?;
    let len = usize::from(u16::from_be_bytes(*prefix)).min(rest.len());
    let text = &rest[..len];
    (!text.is_empty()).then_some(text)
}

impl Tx3gText {
    /// What a text of `len` bytes that begins with `head` (its first three
    /// bytes, or all of it if shorter) is. `None` when nothing but a mark
    /// is there — and when `head` is longer than the text it is said to
    /// begin, which no text is.
    pub fn of(head: &[u8], len: usize) -> Option<Self> {
        if head.len() > len {
            return None;
        }
        let (encoding, mark) = match head {
            [0xEF, 0xBB, 0xBF, ..] => (Encoding::Utf8, 3),
            [0xFE, 0xFF, ..] => (Encoding::Utf16 { big_endian: true }, 2),
            [0xFF, 0xFE, ..] => (Encoding::Utf16 { big_endian: false }, 2),
            _ => (Encoding::Utf8, 0),
        };
        // `head.len() <= len` and a mark is matched only within `head`.
        let rest = len - mark;
        let body = match encoding {
            Encoding::Utf8 => rest,
            // A trailing odd byte is half a unit, and not text.
            Encoding::Utf16 { .. } => rest & !1,
        };
        (body > 0).then_some(Self {
            encoding,
            mark,
            body,
        })
    }

    /// The bytes before the body: skip this many of the text.
    pub fn mark(&self) -> usize {
        self.mark
    }

    /// The body's length in bytes, as written in the file.
    pub fn body(&self) -> usize {
        self.body
    }

    /// The slot size the converted text needs at most.
    ///
    /// A UTF-16 unit becomes at most three bytes of UTF-8 (a surrogate
    /// pair, two units, becomes four), so half again the body.
    pub fn room(&self) -> usize {
        match self.encoding {
            Encoding::Utf8 => self.body,
            Encoding::Utf16 { .. } => self.body / 2 * 3,
        }
    }

    /// Where in the slot the body goes before [`convert`](Self::convert).
    ///
    /// For UTF-16 it is the slot's tail: the UTF-8 written from the start
    /// never catches the unit being read, because after `k` units it has
    /// written at most `3k` bytes and the next unit starts at `at + 2k`,
    /// with `at` the number of units.
    pub fn at(&self) -> usize {
        match self.encoding {
            Encoding::Utf8 => 0,
            Encoding::Utf16 { .. } => self.body / 2,
        }
    }

    /// Turn the body, placed at [`at`](Self::at) in `slot` (at least
    /// [`room`](Self::room) long), into UTF-8 from the slot's start, and
    /// say how long it is. An unpaired surrogate becomes U+FFFD.
    pub fn convert(&self, slot: &mut [u8]) -> usize {
        let Encoding::Utf16 { big_endian } = self.encoding else {
            return self.body;
        };
        let at = self.at();
        let units = self.body / 2;
        let unit = |slot: &[u8], i: usize| {
            let bytes = [slot[at + 2 * i], slot[at + 2 * i + 1]];
            if big_endian {
                u16::from_be_bytes(bytes)
            } else {
                u16::from_le_bytes(bytes)
            }
        };
        let mut written = 0;
        let mut i = 0;
        while i < units {
            let first = unit(slot, i);
            i += 1;
            let c = match first {
                0xD800..=0xDBFF if i < units => {
                    let second = unit(slot, i);
                    if (0xDC00..=0xDFFF).contains(&second) {
                        i += 1;
                        let c = 0x10000
                            + ((u32::from(first) - 0xD800) << 10)
                            + (u32::from(second) - 0xDC00);
                        char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER)
                    } else {
                        char::REPLACEMENT_CHARACTER
                    }
                }
                _ => char::from_u32(u32::from(first)).unwrap_or(char::REPLACEMENT_CHARACTER),
            };
            let mut encoded = [0u8; 4];
            let encoded = c.encode_utf8(&mut encoded).as_bytes();
            slot[written..written + encoded.len()].copy_from_slice(encoded);
            written += encoded.len();
        }
        written
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sample's text as it leaves: through the slot, as both readers do.
    fn text(sample: &[u8]) -> Option<String> {
        let payload = tx3g_payload(sample)?;
        let text = Tx3gText::of(&payload[..payload.len().min(3)], payload.len())?;
        let mut slot = vec![0xAA; text.room()];
        let body = &payload[text.mark()..text.mark() + text.body()];
        slot[text.at()..text.at() + body.len()].copy_from_slice(body);
        let len = text.convert(&mut slot);
        Some(String::from_utf8(slot[..len].to_vec()).expect("UTF-8"))
    }

    fn sample(text: &[u8]) -> Vec<u8> {
        let mut out = (text.len() as u16).to_be_bytes().to_vec();
        out.extend_from_slice(text);
        // A style box after the text, which is not text.
        out.extend_from_slice(&[0, 0, 0, 12, b's', b't', b'y', b'l', 0, 0, 0, 0]);
        out
    }

    #[test]
    fn a_tx3g_sample_is_its_text() {
        assert_eq!(text(&sample(b"Hello")).as_deref(), Some("Hello"));
        // An empty sample clears the screen; it is not a cue.
        assert_eq!(text(&[0x00, 0x00]), None);
        assert_eq!(text(&[]), None);
        assert_eq!(text(&[0x00]), None);
        // A length that runs past the sample takes what is there.
        assert_eq!(text(&[0x00, 0x09, b'a', b'b']).as_deref(), Some("ab"));
    }

    #[test]
    fn a_utf8_mark_is_not_text() {
        let mut marked = vec![0xEF, 0xBB, 0xBF];
        marked.extend_from_slice("Où est-il ?".as_bytes());
        assert_eq!(text(&sample(&marked)).as_deref(), Some("Où est-il ?"));
        // A mark and nothing after it is no cue.
        assert_eq!(text(&sample(&[0xEF, 0xBB, 0xBF])), None);
    }

    /// A head longer than the text it is said to begin is no text — not an
    /// underflow (review of #528).
    #[test]
    fn a_head_longer_than_its_text_is_none() {
        assert!(Tx3gText::of(&[0xEF, 0xBB, 0xBF], 1).is_none());
        assert!(Tx3gText::of(&[0xEF, 0xBB, 0xBF], 2).is_none());
        assert!(Tx3gText::of(&[0xFE, 0xFF], 1).is_none());
        assert!(Tx3gText::of(&[0xFE, 0xFF], 2).is_none());
        assert_eq!(Tx3gText::of(b"ab", 2).map(|t| t.body()), Some(2));
    }

    #[test]
    fn utf16_by_its_mark_is_converted_either_way_round() {
        let words = "Hé — 字幕 🎬";
        let mut be = vec![0xFE, 0xFF];
        let mut le = vec![0xFF, 0xFE];
        for unit in words.encode_utf16() {
            be.extend_from_slice(&unit.to_be_bytes());
            le.extend_from_slice(&unit.to_le_bytes());
        }
        assert_eq!(text(&sample(&be)).as_deref(), Some(words));
        assert_eq!(text(&sample(&le)).as_deref(), Some(words));
        // An odd byte at the end is half a unit, and dropped.
        be.push(0x00);
        assert_eq!(text(&sample(&be)).as_deref(), Some(words));
        // A mark and nothing after it (or half a unit) is no cue.
        assert_eq!(text(&sample(&[0xFE, 0xFF])), None);
        assert_eq!(text(&sample(&[0xFE, 0xFF, 0x00])), None);
    }

    #[test]
    fn a_lone_surrogate_is_a_replacement_character() {
        // A high surrogate with no low one after it, then one at the end.
        let units: [u16; 3] = [0xD83C, u16::from(b'a'), 0xD83C];
        let mut be = vec![0xFE, 0xFF];
        for unit in units {
            be.extend_from_slice(&unit.to_be_bytes());
        }
        assert_eq!(text(&sample(&be)).as_deref(), Some("\u{FFFD}a\u{FFFD}"));
    }

    /// The worst case for room: every unit three bytes of UTF-8.
    #[test]
    fn the_room_is_enough_and_the_write_never_overtakes_the_read() {
        let words: String = std::iter::repeat_n('字', 300).collect();
        let mut be = vec![0xFE, 0xFF];
        for unit in words.encode_utf16() {
            be.extend_from_slice(&unit.to_be_bytes());
        }
        assert_eq!(text(&sample(&be)), Some(words));
    }
}
