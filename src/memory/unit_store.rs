//! The engine's [`UnitStore`]: demuxed access units in arena slots.
//!
//! The parsers in `parallax-media` do not know where their output goes; they
//! ask a [`UnitStore`] for one run of bytes per call and slice it into
//! units. Here a run is one [`OutputArena`] slot and a unit is a [`Buffer`]
//! slicing it — the allocation rule of this crate (one acquisition per call,
//! nothing on the heap that grows with the payload), reached through a trait
//! instead of being written into each demuxer.

use std::marker::PhantomData;

use parallax_media::output::UnitStore;

use super::{OutputArena, OutputBudget, SharedSlotRef, defaults};
use crate::buffer::{Buffer, MemoryHandle};
use crate::error::Result;
use crate::metadata::Metadata;

/// How a demuxer's arena is sized before the executor has budgeted it, and
/// what it is called in errors.
pub trait ArenaProfile {
    /// The element name an exhausted arena reports.
    const NAME: &'static str;
    /// Slots a standalone demuxer gets (no executor, no budget).
    const SLOTS: usize;
    /// The smallest slot the arena is built with; it grows past it to fit.
    const MIN_SLOT_SIZE: usize = defaults::DEMUX_MIN_SLOT_SIZE;
}

/// The MPEG-TS demuxer's sizing.
#[derive(Debug, Clone, Copy, Default)]
pub struct TsProfile;

impl ArenaProfile for TsProfile {
    const NAME: &'static str = "tsdemux";
    const SLOTS: usize = defaults::TS_DEMUX_SLOT_COUNT;
}

/// The packed-audio reader's: the transport stream's sizing under its own
/// name, so an arena error says which of the two it came from.
#[derive(Debug, Clone, Copy, Default)]
pub struct PackedAudioProfile;

impl ArenaProfile for PackedAudioProfile {
    const NAME: &'static str = "packed audio";
    const SLOTS: usize = defaults::TS_DEMUX_SLOT_COUNT;
}

/// Sizing for small metadata packets (KLV): what `KlvEncoder::write_to`
/// wants of a store.
#[derive(Debug, Clone, Copy, Default)]
pub struct KlvProfile;

impl ArenaProfile for KlvProfile {
    const NAME: &'static str = "klvencoder";
    const SLOTS: usize = defaults::METADATA_SLOT_COUNT;
    const MIN_SLOT_SIZE: usize = defaults::METADATA_SLOT_SIZE;
}

/// Demuxed access units in an [`OutputArena`]: one slot per run, each unit a
/// [`Buffer`] slicing it.
///
/// Per demuxer instance since #95 — the arenas used to be process-wide
/// statics every demuxer of a kind drew from.
pub struct ArenaStore<P: ArenaProfile = TsProfile> {
    arena: OutputArena,
    profile: PhantomData<P>,
}

impl<P: ArenaProfile> ArenaStore<P> {
    /// Size the arena from the graph below the element. Without it the arena
    /// has the profile's standalone slot count.
    pub fn set_budget(&mut self, budget: OutputBudget) {
        self.arena.set_budget(budget);
    }
}

impl<P: ArenaProfile> Default for ArenaStore<P> {
    fn default() -> Self {
        Self {
            arena: OutputArena::new(P::SLOTS)
                .with_min_slot_size(P::MIN_SLOT_SIZE)
                .grow_to_fit(),
            profile: PhantomData,
        }
    }
}

impl<P: ArenaProfile> UnitStore for ArenaStore<P> {
    type Slot = SharedSlotRef;
    type Run = MemoryHandle;
    type Unit = Buffer;

    fn acquire(&mut self, len: usize) -> Result<Option<SharedSlotRef>> {
        self.arena.try_acquire(len, P::NAME)
    }

    fn bytes(slot: &mut SharedSlotRef) -> &mut [u8] {
        slot.data_mut()
    }

    fn seal(&mut self, slot: SharedSlotRef, len: usize) -> MemoryHandle {
        MemoryHandle::with_len(slot, len)
    }

    fn unit(&mut self, run: &MemoryHandle, start: usize, len: usize, metadata: Metadata) -> Buffer {
        Buffer::new(run.slice(start, len), metadata)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Units of one run share one slot, and the store's "none free" is an
    /// answer, not an error.
    #[test]
    fn a_run_is_one_slot_and_a_full_arena_says_none() {
        let mut store = ArenaStore::<TsProfile>::default();
        store.set_budget(OutputBudget::new(1, 0));

        let mut slot = store.acquire(6).unwrap().expect("a slot");
        ArenaStore::<TsProfile>::bytes(&mut slot)[..6].copy_from_slice(b"abcdef");
        let run = store.seal(slot, 6);
        let a = store.unit(&run, 0, 2, Metadata::new());
        let b = store.unit(&run, 2, 4, Metadata::new());
        assert_eq!((a.as_bytes(), b.as_bytes()), (&b"ab"[..], &b"cdef"[..]));

        drop(run);
        assert!(
            store.acquire(6).unwrap().is_none(),
            "both units pin the one slot"
        );
        drop((a, b));
        assert!(store.acquire(6).unwrap().is_some());
    }

    /// A KLV packet as a `Buffer`, and one past the slot size: the arena
    /// grows to fit instead of panicking on the copy, as the process-wide
    /// arena this replaced did (#95).
    #[test]
    fn a_klv_packet_becomes_a_buffer_whatever_its_size() {
        use parallax_media::klv::{KlvEncoder, KlvTag, Uls};
        let mut store = ArenaStore::<KlvProfile>::default();
        let mut encoder = KlvEncoder::new();
        let small = encoder
            .write_to(Uls::MisbSt0601, &mut store)
            .unwrap()
            .unwrap();
        assert_eq!(small.as_bytes(), encoder.encode_st0601());

        encoder.add_tag(KlvTag::Custom(90), vec![0xAB; 100_000]);
        let large = encoder
            .write_to(Uls::MisbSt0601, &mut store)
            .unwrap()
            .unwrap();
        assert!(large.len() > 100_000);
    }
}
