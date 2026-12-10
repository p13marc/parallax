//! Where a parser's output bytes go.
//!
//! A demuxer here produces **runs**: one contiguous block of bytes holding
//! every access unit a call completed, and one unit per access unit, each a
//! slice of the run with its metadata. Which memory that is, is not this
//! crate's business — the engine writes a run into one slot of a
//! shared-memory arena and hands out `Buffer`s slicing it; a browser, or a
//! test, uses [`VecStore`].
//!
//! The shape is the engine's allocation rule made a trait: one acquisition
//! per call however many access units it brings, and an answer for "none
//! free" that loses nothing — the parser keeps what it staged and offers it
//! again on the next call. A reader that produces one sample per call (the
//! MP4 one) acquires a run per sample; the trait is the same.

use crate::error::Result;
use crate::metadata::Metadata;
use std::sync::Arc;

/// Storage for the access units a parser emits.
pub trait UnitStore {
    /// Writable memory for one run, not yet shared.
    type Slot;
    /// A finished run, from which units are sliced.
    type Run;
    /// One access unit: bytes and metadata.
    type Unit;

    /// Memory for a run of `len` bytes.
    ///
    /// `Ok(None)` when none is free **now** — the caller keeps its data and
    /// asks again later. `Err` when asking again cannot help (a run larger
    /// than the store can ever hold).
    fn acquire(&mut self, len: usize) -> Result<Option<Self::Slot>>;

    /// Memory for a run that cannot be offered again: [`acquire`], and when
    /// that has none free, whatever else the store can do. A writer asks
    /// this for what would otherwise be lost — the last fragment of a
    /// stream, a header nothing can start without. The engine's store takes
    /// an arena of its own; one that cannot answers
    /// [`Error::PoolExhausted`](crate::error::Error::PoolExhausted).
    ///
    /// [`acquire`]: Self::acquire
    fn acquire_now(&mut self, len: usize) -> Result<Self::Slot> {
        self.acquire(len)?.ok_or(crate::error::Error::PoolExhausted)
    }

    /// The slot's bytes, at least the `len` it was acquired for.
    fn bytes(slot: &mut Self::Slot) -> &mut [u8];

    /// Finish a slot of which `len` bytes were written.
    fn seal(&mut self, slot: Self::Slot, len: usize) -> Self::Run;

    /// The unit at `start..start + len` of `run`.
    fn unit(&mut self, run: &Self::Run, start: usize, len: usize, metadata: Metadata)
    -> Self::Unit;
}

/// A [`UnitStore`] on the heap: a run is one shared allocation, a unit a
/// range of it. Never out of room.
#[derive(Debug, Default, Clone, Copy)]
pub struct VecStore;

/// An access unit out of a [`VecStore`].
#[derive(Debug, Clone)]
pub struct SharedUnit {
    run: Arc<[u8]>,
    start: usize,
    len: usize,
    metadata: Metadata,
}

impl SharedUnit {
    /// The access unit's bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.run[self.start..self.start + self.len]
    }

    /// Its length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Its metadata: timestamps, flags, format.
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }
}

impl UnitStore for VecStore {
    type Slot = Vec<u8>;
    type Run = Arc<[u8]>;
    type Unit = SharedUnit;

    fn acquire(&mut self, len: usize) -> Result<Option<Vec<u8>>> {
        Ok(Some(vec![0; len]))
    }

    fn bytes(slot: &mut Vec<u8>) -> &mut [u8] {
        slot
    }

    fn seal(&mut self, mut slot: Vec<u8>, len: usize) -> Arc<[u8]> {
        slot.truncate(len);
        slot.into()
    }

    fn unit(
        &mut self,
        run: &Arc<[u8]>,
        start: usize,
        len: usize,
        metadata: Metadata,
    ) -> SharedUnit {
        SharedUnit {
            run: Arc::clone(run),
            start,
            len,
            metadata,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_slice_one_shared_run() {
        let mut store = VecStore;
        let mut slot = store.acquire(8).unwrap().unwrap();
        VecStore::bytes(&mut slot)[..6].copy_from_slice(b"abcdef");
        let run = store.seal(slot, 6);
        let a = store.unit(&run, 0, 2, Metadata::new());
        let b = store.unit(&run, 2, 4, Metadata::new());
        assert_eq!(a.as_bytes(), b"ab");
        assert_eq!(b.as_bytes(), b"cdef");
        assert_eq!((a.len(), b.is_empty()), (2, false));
        // One allocation behind both, as the engine's slices share a slot.
        assert_eq!(Arc::strong_count(&run), 3);
    }
}

/// A store for the tests of what a parser does with each answer.
#[cfg(all(test, any(feature = "mpeg-ts", feature = "mp4")))]
pub(crate) mod testing {
    use super::*;
    use crate::error::Error;

    /// A heap store that answers what it is told to.
    #[derive(Default)]
    pub(crate) struct Moody {
        inner: VecStore,
        /// `None`: give. `Some(false)`: none free. `Some(true)`: never.
        pub(crate) refuse: Option<bool>,
    }

    impl UnitStore for Moody {
        type Slot = Vec<u8>;
        type Run = Arc<[u8]>;
        type Unit = SharedUnit;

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

        fn seal(&mut self, slot: Vec<u8>, len: usize) -> Arc<[u8]> {
            self.inner.seal(slot, len)
        }

        fn unit(&mut self, run: &Arc<[u8]>, start: usize, len: usize, m: Metadata) -> SharedUnit {
            self.inner.unit(run, start, len, m)
        }
    }
}
