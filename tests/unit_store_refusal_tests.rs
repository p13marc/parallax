//! What `TsDemux` does with each of a store's three answers.
//!
//! `UnitStore::acquire` says "here", "none free now" or "never". The second
//! loses nothing — the access units stay staged and come out of a later call.
//! The third is an error the caller sees, and what was staged goes with it:
//! held, it would be offered again on every push, larger each time.

#![cfg(feature = "mpeg-ts")]

use parallax::error::{Error, Result};
use parallax::metadata::Metadata;
use parallax_media::output::{SharedUnit, UnitStore, VecStore};
use parallax_media::ts::TsDemux;
use std::sync::Arc;

const TS: &[u8] = include_bytes!("fixtures/tiny_h264_aac.ts");

#[derive(Default, Clone, Copy, PartialEq)]
enum Answer {
    #[default]
    Give,
    NoneFree,
    Never,
}

/// A heap store that can be told what to say.
#[derive(Default)]
struct Moody {
    inner: VecStore,
    answer: Answer,
}

impl UnitStore for Moody {
    type Slot = Vec<u8>;
    type Run = Arc<[u8]>;
    type Unit = SharedUnit;

    fn acquire(&mut self, len: usize) -> Result<Option<Vec<u8>>> {
        match self.answer {
            Answer::Give => self.inner.acquire(len),
            Answer::NoneFree => Ok(None),
            Answer::Never => Err(Error::AllocationFailed("too large".into())),
        }
    }

    fn bytes(slot: &mut Vec<u8>) -> &mut [u8] {
        slot
    }

    fn seal(&mut self, slot: Vec<u8>, len: usize) -> Arc<[u8]> {
        self.inner.seal(slot, len)
    }

    fn unit(&mut self, run: &Arc<[u8]>, start: usize, len: usize, m: Metadata) -> SharedUnit {
        self.inner.unit(run, start, len, m)
    }
}

fn whole_stream() -> usize {
    let mut demux = TsDemux::<Moody>::new();
    let mut frames = demux.push(TS).unwrap();
    frames.extend(demux.flush());
    assert!(frames.len() > 10, "the fixture holds a stream");
    frames.len()
}

#[test]
fn none_free_holds_the_access_units_and_loses_none() {
    let all = whole_stream();
    let (first, rest) = TS.split_at(TS.len() / 2 / 188 * 188);

    let mut demux = TsDemux::<Moody>::new();
    demux.store_mut().answer = Answer::NoneFree;
    assert!(demux.push(first).unwrap().is_empty());
    assert!(demux.has_staged_frames());

    demux.store_mut().answer = Answer::Give;
    let mut frames = demux.push(rest).unwrap();
    frames.extend(demux.flush());
    assert_eq!(frames.len(), all);
}

#[test]
fn a_refusal_is_an_error_and_the_demuxer_carries_on_without_the_run() {
    let all = whole_stream();
    let (first, rest) = TS.split_at(TS.len() / 2 / 188 * 188);

    let mut demux = TsDemux::<Moody>::new();
    demux.store_mut().answer = Answer::Never;
    let err = demux.push(first).unwrap_err().to_string();
    assert!(
        err.contains("refused") && err.contains("too large"),
        "{err}"
    );
    // Not offered again: the next acquisition is for the next run only.
    assert!(!demux.has_staged_frames());

    demux.store_mut().answer = Answer::Give;
    let mut frames = demux.push(rest).unwrap();
    frames.extend(demux.flush());
    assert!(
        !frames.is_empty() && frames.len() < all,
        "{} of {all}",
        frames.len()
    );
}
