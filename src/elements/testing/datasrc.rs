//! DataSrc element for generating buffers from inline data.
//!
//! Similar to GStreamer's dataurisrc, but accepts raw bytes directly.

use crate::buffer::{Buffer, MemoryHandle};
use crate::element::{ProduceContext, ProduceResult, Source};
use crate::error::Result;
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::Metadata;

/// A source that produces buffers from inline data.
///
/// Useful for testing and embedding small amounts of data directly in code.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::DataSrc;
///
/// // From bytes
/// let src = DataSrc::from_bytes(b"hello world");
///
/// // From string
/// let src = DataSrc::from_string("hello world");
///
/// // From vec with chunking
/// let src = DataSrc::from_vec(data).with_chunk_size(1024);
/// ```
pub struct DataSrc {
    name: String,
    data: Vec<u8>,
    position: usize,
    chunk_size: Option<usize>,
    sequence: u64,
    repeat: bool,
    repeat_count: Option<usize>,
    repeats_done: usize,
    /// Slots for a source the pipeline gave no arena, or one that is full.
    output: OutputArena,
}

impl DataSrc {
    /// Create a DataSrc from a byte slice.
    pub fn from_bytes(data: &[u8]) -> Self {
        Self::from_vec(data.to_vec())
    }

    /// Create a DataSrc from a `Vec<u8>`.
    pub fn from_vec(data: Vec<u8>) -> Self {
        Self {
            name: "datasrc".to_string(),
            data,
            position: 0,
            chunk_size: None,
            sequence: 0,
            repeat: false,
            repeat_count: None,
            repeats_done: 0,
            output: OutputArena::new(defaults::SOURCE_SLOT_COUNT),
        }
    }

    /// Create a DataSrc from a string.
    pub fn from_string(data: &str) -> Self {
        Self::from_bytes(data.as_bytes())
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Set the chunk size for splitting data into multiple buffers.
    ///
    /// If not set, all data is returned in a single buffer. 0 counts as 1: an
    /// empty chunk would never get to the end of the data.
    pub fn with_chunk_size(mut self, size: usize) -> Self {
        self.chunk_size = Some(size.max(1));
        self
    }

    /// Enable infinite repeat.
    pub fn repeat(mut self) -> Self {
        self.repeat = true;
        self.repeat_count = None;
        self
    }

    /// Repeat a specific number of times.
    pub fn repeat_n(mut self, count: usize) -> Self {
        self.repeat = true;
        self.repeat_count = Some(count);
        self
    }

    /// Get the total data size.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Check if the data is empty.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Get the current position.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Get the number of buffers produced.
    pub fn buffers_produced(&self) -> u64 {
        self.sequence
    }

    /// Reset to the beginning.
    pub fn reset(&mut self) {
        self.position = 0;
        self.sequence = 0;
        self.repeats_done = 0;
    }
}

impl Source for DataSrc {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn produce(&mut self, ctx: &mut ProduceContext) -> Result<ProduceResult> {
        if self.data.is_empty() {
            return Ok(ProduceResult::Eos);
        }

        // At the end of the data: start again if a repeat is owed.
        let again = self.position >= self.data.len();
        if again
            && (!self.repeat
                || self
                    .repeat_count
                    .is_some_and(|max_repeats| self.repeats_done >= max_repeats))
        {
            return Ok(ProduceResult::Eos);
        }

        let own_slot = if ctx.has_buffer() {
            None
        } else {
            // Before anything moves on, so a wait for a slot loses no chunk.
            // Sized for a full chunk: the first one asked for may be the
            // short last one.
            let full = self
                .chunk_size
                .map_or(self.data.len(), |size| size.min(self.data.len()));
            match self.output.try_acquire(full, "datasrc")? {
                Some(slot) => Some(slot),
                None => return Ok(ProduceResult::WouldBlock),
            }
        };

        if again {
            self.position = 0;
            self.repeats_done += 1;
        }

        // Determine chunk to return
        let end = match self.chunk_size {
            Some(size) => (self.position + size).min(self.data.len()),
            None => self.data.len(),
        };

        let chunk = &self.data[self.position..end];
        let chunk_len = chunk.len();

        let result = match own_slot {
            Some(mut slot) => {
                slot.data_mut()[..chunk_len].copy_from_slice(chunk);
                ProduceResult::OwnBuffer(Buffer::new(
                    MemoryHandle::with_len(slot, chunk_len),
                    Metadata::from_sequence(self.sequence),
                ))
            }
            None => {
                ctx.output()[..chunk_len].copy_from_slice(chunk);
                ctx.set_sequence(self.sequence);
                ProduceResult::Produced(chunk_len)
            }
        };

        self.position = end;
        self.sequence += 1;

        Ok(result)
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn preferred_buffer_size(&self) -> Option<usize> {
        // Return the chunk size if set, otherwise the full data size
        Some(match self.chunk_size {
            Some(size) => size,
            None => self.data.len().max(1), // At least 1 byte
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{OutputBudget, SharedArena};
    use std::sync::OnceLock;

    fn test_arena() -> &'static SharedArena {
        static ARENA: OnceLock<SharedArena> = OnceLock::new();
        ARENA.get_or_init(|| SharedArena::new(1024, 64).unwrap())
    }

    fn produce_with_arena(src: &mut DataSrc) -> Result<Option<crate::buffer::Buffer>> {
        let arena = test_arena();
        let slot = arena.acquire().expect("arena slot available");
        let mut ctx = ProduceContext::new(slot);
        match src.produce(&mut ctx)? {
            ProduceResult::Produced(n) => Ok(Some(ctx.finalize(n))),
            ProduceResult::Eos => Ok(None),
            ProduceResult::OwnBuffer(buf) => Ok(Some(buf)),
            ProduceResult::WouldBlock => Ok(None),
        }
    }

    #[test]
    fn test_datasrc_from_bytes() {
        let mut src = DataSrc::from_bytes(b"hello");

        let buf = produce_with_arena(&mut src).unwrap().unwrap();
        assert_eq!(buf.as_bytes(), b"hello");

        // Should be EOS
        let buf = produce_with_arena(&mut src).unwrap();
        assert!(buf.is_none());
    }

    #[test]
    fn test_datasrc_from_string() {
        let mut src = DataSrc::from_string("hello world");

        let buf = produce_with_arena(&mut src).unwrap().unwrap();
        assert_eq!(buf.as_bytes(), b"hello world");
    }

    #[test]
    fn test_datasrc_chunked() {
        let mut src = DataSrc::from_bytes(b"hello world").with_chunk_size(5);

        let buf = produce_with_arena(&mut src).unwrap().unwrap();
        assert_eq!(buf.as_bytes(), b"hello");

        let buf = produce_with_arena(&mut src).unwrap().unwrap();
        assert_eq!(buf.as_bytes(), b" worl");

        let buf = produce_with_arena(&mut src).unwrap().unwrap();
        assert_eq!(buf.as_bytes(), b"d");

        // Should be EOS
        let buf = produce_with_arena(&mut src).unwrap();
        assert!(buf.is_none());
    }

    #[test]
    fn test_datasrc_repeat() {
        let mut src = DataSrc::from_bytes(b"ab").repeat_n(2);

        // First iteration
        let buf = produce_with_arena(&mut src).unwrap().unwrap();
        assert_eq!(buf.as_bytes(), b"ab");

        // Second iteration (repeat 1)
        let buf = produce_with_arena(&mut src).unwrap().unwrap();
        assert_eq!(buf.as_bytes(), b"ab");

        // Third iteration (repeat 2)
        let buf = produce_with_arena(&mut src).unwrap().unwrap();
        assert_eq!(buf.as_bytes(), b"ab");

        // Should be EOS (repeated 2 times = 3 total)
        let buf = produce_with_arena(&mut src).unwrap();
        assert!(buf.is_none());
    }

    #[test]
    fn test_datasrc_empty() {
        let mut src = DataSrc::from_bytes(b"");

        let buf = produce_with_arena(&mut src).unwrap();
        assert!(buf.is_none());
    }

    #[test]
    fn test_datasrc_reset() {
        let mut src = DataSrc::from_bytes(b"hello");

        let _ = produce_with_arena(&mut src).unwrap();
        assert!(produce_with_arena(&mut src).unwrap().is_none());

        src.reset();

        let buf = produce_with_arena(&mut src).unwrap().unwrap();
        assert_eq!(buf.as_bytes(), b"hello");
    }

    #[test]
    fn test_datasrc_sequence() {
        let mut src = DataSrc::from_bytes(b"hello world").with_chunk_size(5);

        let buf = produce_with_arena(&mut src).unwrap().unwrap();
        assert_eq!(buf.metadata().sequence, 0);

        let buf = produce_with_arena(&mut src).unwrap().unwrap();
        assert_eq!(buf.metadata().sequence, 1);

        let buf = produce_with_arena(&mut src).unwrap().unwrap();
        assert_eq!(buf.metadata().sequence, 2);
    }

    #[test]
    fn test_datasrc_with_name() {
        let src = DataSrc::from_bytes(b"test").with_name("my-data");
        assert_eq!(src.name(), "my-data");
    }

    #[test]
    fn test_datasrc_preferred_buffer_size() {
        // Without chunk size - uses full data length
        let src = DataSrc::from_bytes(b"hello world");
        assert_eq!(src.preferred_buffer_size(), Some(11));

        // With chunk size - uses chunk size
        let src = DataSrc::from_bytes(b"hello world").with_chunk_size(5);
        assert_eq!(src.preferred_buffer_size(), Some(5));

        // Empty data - returns at least 1
        let src = DataSrc::from_bytes(b"");
        assert_eq!(src.preferred_buffer_size(), Some(1));
    }

    /// With no slot from an arena, as `Pipeline::parse` builds it, the source
    /// writes into its own (#827). The short last chunk comes first here, by
    /// position, so the slots must be sized for a full one.
    #[test]
    fn test_datasrc_without_a_context_buffer() {
        let mut src = DataSrc::from_bytes(b"hello").with_chunk_size(2).repeat_n(1);
        src.position = 4;

        let mut chunks = Vec::new();
        loop {
            match src.produce(&mut ProduceContext::without_buffer()).unwrap() {
                ProduceResult::OwnBuffer(buffer) => {
                    assert_eq!(buffer.metadata().sequence, chunks.len() as u64);
                    chunks.push(buffer.as_bytes().to_vec());
                }
                ProduceResult::Eos => break,
                other => panic!("expected the source's own buffer, got {other:?}"),
            }
        }
        assert_eq!(chunks, [&b"o"[..], b"he", b"ll", b"o"]);
    }

    #[test]
    fn test_datasrc_chunk_size_of_zero_ends() {
        let mut src = DataSrc::from_bytes(b"ab").with_chunk_size(0);
        for chunk in [b"a", b"b"] {
            let buffer = produce_with_arena(&mut src).unwrap().unwrap();
            assert_eq!(buffer.as_bytes(), chunk);
        }
        assert!(produce_with_arena(&mut src).unwrap().is_none());
    }

    /// Every slot still held downstream: the source waits without counting
    /// the chunk, or the repeat, it could not place.
    #[test]
    fn test_datasrc_waits_for_a_slot_of_its_own() {
        let mut src = DataSrc::from_bytes(b"ab").repeat_n(1);
        src.set_output_budget(OutputBudget::new(1, 0));

        let ProduceResult::OwnBuffer(held) =
            src.produce(&mut ProduceContext::without_buffer()).unwrap()
        else {
            panic!("expected the source's own buffer");
        };
        for _ in 0..3 {
            assert!(matches!(
                src.produce(&mut ProduceContext::without_buffer()).unwrap(),
                ProduceResult::WouldBlock
            ));
        }
        assert_eq!(src.buffers_produced(), 1);

        drop(held);
        let ProduceResult::OwnBuffer(again) =
            src.produce(&mut ProduceContext::without_buffer()).unwrap()
        else {
            panic!("the repeat must still be owed");
        };
        assert_eq!(again.as_bytes(), b"ab");
        assert_eq!(again.metadata().sequence, 1);
    }
}
