//! Edit lists, written: the one box both MP4 writers add to the `mp4`
//! crate's `moov`.
//!
//! The crate builds a `moov` with no way to give a track an edit list, and
//! its `edts`/`elst` types cannot be named outside it. The engine's
//! `Mp4Mux` (a whole file) and [`FMp4Writer`](crate::fmp4_mux::FMp4Writer)
//! (an init segment) both write tracks whose media timeline starts before
//! their first frame is shown — B-frames decode ahead of it — and start the
//! presentation at that frame with an edit: [`with_edit_lists`] splices one
//! into the crate's bytes.

/// One track's edit, for [`with_edit_lists`]: its media from `media_time`
/// on, for `span`, both in the track's `timescale`.
///
/// A `span` of zero is an edit to the end of the media, however long the
/// fragments that follow make it: what a fragmented file's init segment,
/// whose `moov` holds no samples and knows no duration, carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackEdit {
    /// Where the presentation starts on the track's media timeline.
    pub media_time: u64,
    /// How long it lasts.
    pub span: u64,
    /// What both count in: the track's `mdhd` timescale.
    pub timescale: u32,
}

/// `moov` as the `mp4` crate writes it, each track with a [`TrackEdit`] (in
/// track order) given an edit list of one edit: its media from the edit's
/// `media_time` on, for the edit's span. The `edts` goes after the `tkhd`,
/// where the crate would put one, and the sizes of the `trak` and the
/// `moov` grow by it. A track's duration is then its edit's, so the `tkhd`
/// says the span, and the `mvhd` the longest track. `None` if the bytes are
/// not such a moov.
pub fn with_edit_lists(moov: &[u8], edits: &[Option<TrackEdit>]) -> Option<Vec<u8>> {
    fn header(bytes: &[u8], at: usize) -> Option<(usize, [u8; 4])> {
        let size = u32::from_be_bytes(bytes.get(at..at + 4)?.try_into().ok()?) as usize;
        let kind: [u8; 4] = bytes.get(at + 4..at + 8)?.try_into().ok()?;
        // 0 (to the end) and 1 (a 64-bit size) are not what the crate
        // writes for a moov's children.
        (size >= 8 && at + size <= bytes.len()).then_some((size, kind))
    }
    /// Where a field of a full box is, and how wide: `v0` in a version 0
    /// box, `v1` in a version 1 box, which widens its times.
    fn field(boxed: &[u8], v0: (usize, usize), v1: (usize, usize)) -> Option<(usize, usize)> {
        match boxed.get(8)? {
            0 => Some(v0),
            1 => Some(v1),
            _ => None,
        }
    }
    // mvhd: version and flags, two times, the timescale, the duration.
    // tkhd: version and flags, two times, the track id, a reserved word,
    // the duration.
    fn mvhd_timescale(b: &[u8]) -> Option<(usize, usize)> {
        field(b, (20, 4), (28, 4))
    }
    fn mvhd_duration(b: &[u8]) -> Option<(usize, usize)> {
        field(b, (24, 4), (32, 8))
    }
    fn tkhd_duration(b: &[u8]) -> Option<(usize, usize)> {
        field(b, (28, 4), (36, 8))
    }
    fn read(bytes: &[u8], (at, width): (usize, usize)) -> Option<u64> {
        let field = bytes.get(at..at + width)?;
        Some(match width {
            4 => u64::from(u32::from_be_bytes(field.try_into().ok()?)),
            _ => u64::from_be_bytes(field.try_into().ok()?),
        })
    }
    fn write(bytes: &mut [u8], (at, width): (usize, usize), value: u64) -> Option<()> {
        match width {
            4 => bytes[at..at + 4].copy_from_slice(&u32::try_from(value).ok()?.to_be_bytes()),
            _ => bytes[at..at + 8].copy_from_slice(&value.to_be_bytes()),
        }
        Some(())
    }

    let (size, kind) = header(moov, 0)?;
    if &kind != b"moov" || size != moov.len() {
        return None;
    }
    let (mvhd_size, mvhd) = header(moov, 8)?;
    if &mvhd != b"mvhd" {
        return None;
    }
    let mvhd_box = &moov[8..8 + mvhd_size];
    let movie_timescale = read(mvhd_box, mvhd_timescale(mvhd_box)?)?.max(1);
    let mvhd_duration_at = mvhd_duration(mvhd_box)?;

    let mut out = moov[..8].to_vec();
    let mut longest = 0u64;
    let mut track = 0;
    let mut at = 8;
    while at < moov.len() {
        let (size, kind) = header(moov, at)?;
        let child = &moov[at..at + size];
        let edit = if &kind == b"trak" {
            track += 1;
            edits.get(track - 1).copied().flatten()
        } else {
            None
        };
        if &kind == b"trak" && edit.is_none() {
            let (_, tkhd) = header(child, 8)?;
            if &tkhd != b"tkhd" {
                return None;
            }
            let duration = read(&child[8..], tkhd_duration(&child[8..])?)?;
            longest = longest.max(duration);
        }
        let Some(edit) = edit else {
            out.extend_from_slice(child);
            at += size;
            continue;
        };
        let (tkhd_size, tkhd) = header(child, 8)?;
        if &tkhd != b"tkhd" || header(child, 8 + tkhd_size).is_some_and(|(_, k)| &k == b"edts") {
            return None;
        }
        let segment = (u128::from(edit.span) * u128::from(movie_timescale)
            + u128::from(edit.timescale) / 2)
            / u128::from(edit.timescale.max(1));
        let segment = u64::try_from(segment).ok()?;
        longest = longest.max(segment);
        let start = edit.media_time;
        let long = segment > u64::from(u32::MAX) || start > i32::MAX as u64;
        let entry = if long { 20 } else { 12 };
        let elst = 16 + entry;
        let mut edts = Vec::with_capacity(8 + elst);
        edts.extend_from_slice(&(8 + elst as u32).to_be_bytes());
        edts.extend_from_slice(b"edts");
        edts.extend_from_slice(&(elst as u32).to_be_bytes());
        edts.extend_from_slice(b"elst");
        edts.extend_from_slice(&[u8::from(long), 0, 0, 0]);
        edts.extend_from_slice(&1u32.to_be_bytes());
        if long {
            edts.extend_from_slice(&segment.to_be_bytes());
            edts.extend_from_slice(&start.to_be_bytes());
        } else {
            edts.extend_from_slice(&(segment as u32).to_be_bytes());
            edts.extend_from_slice(&(start as u32).to_be_bytes());
        }
        // Played at rate 1.0 (16.16).
        edts.extend_from_slice(&[0, 1, 0, 0]);
        let grown = u32::try_from(size + edts.len()).ok()?;
        out.extend_from_slice(&grown.to_be_bytes());
        let tkhd_at = out.len() + 4;
        out.extend_from_slice(&child[4..8 + tkhd_size]);
        let at_duration = tkhd_duration(&out[tkhd_at..])?;
        write(&mut out[tkhd_at..], at_duration, segment)?;
        out.extend_from_slice(&edts);
        out.extend_from_slice(&child[8 + tkhd_size..]);
        at += size;
    }
    write(&mut out[8..8 + mvhd_size], mvhd_duration_at, longest)?;
    let total = u32::try_from(out.len()).ok()?;
    out[..4].copy_from_slice(&total.to_be_bytes());
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The splice refuses what is not the crate's moov, and leaves the
    /// caller to say what then.
    #[test]
    fn an_edit_list_goes_only_into_a_moov_it_understands() {
        let edit = [Some(TrackEdit {
            media_time: 1,
            span: 1,
            timescale: 1,
        })];
        assert_eq!(with_edit_lists(b"not a box", &edit), None);
        let mut free = 8u32.to_be_bytes().to_vec();
        free.extend_from_slice(b"free");
        assert_eq!(with_edit_lists(&free, &edit), None, "not a moov");
        let mut short = 16u32.to_be_bytes().to_vec();
        short.extend_from_slice(b"moov");
        assert_eq!(with_edit_lists(&short, &edit), None, "a size past the end");
    }
}
