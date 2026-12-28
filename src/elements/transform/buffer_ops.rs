//! Buffer manipulation elements.
//!
//! Elements for slicing, trimming, and manipulating buffer contents.

use crate::buffer::{Buffer, MemoryHandle};
use crate::element::{Output, Transform};
use crate::error::Result;
use crate::memory::{OutputArena, OutputBudget, defaults};
use std::sync::atomic::{AtomicU64, Ordering};

/// Trims buffers to a maximum size.
///
/// Buffers larger than the maximum are truncated. Smaller buffers pass through unchanged.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::BufferTrim;
///
/// // Limit buffers to 1KB
/// let trim = BufferTrim::new(1024);
/// ```
pub struct BufferTrim {
    name: String,
    max_size: usize,
    count: AtomicU64,
    trimmed_count: AtomicU64,
    bytes_trimmed: AtomicU64,
    output: OutputArena,
}

impl BufferTrim {
    /// Create a new buffer trim element.
    pub fn new(max_size: usize) -> Self {
        Self {
            name: "buffer-trim".to_string(),
            max_size,
            count: AtomicU64::new(0),
            trimmed_count: AtomicU64::new(0),
            bytes_trimmed: AtomicU64::new(0),
            output: OutputArena::new(defaults::TRANSFORM_SLOT_COUNT),
        }
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Get the max size.
    pub fn max_size(&self) -> usize {
        self.max_size
    }

    /// Set a new max size.
    pub fn set_max_size(&mut self, max_size: usize) {
        self.max_size = max_size;
    }

    /// Get statistics.
    pub fn stats(&self) -> BufferTrimStats {
        BufferTrimStats {
            buffer_count: self.count.load(Ordering::Relaxed),
            trimmed_count: self.trimmed_count.load(Ordering::Relaxed),
            bytes_trimmed: self.bytes_trimmed.load(Ordering::Relaxed),
        }
    }
}

impl Transform for BufferTrim {
    // #189: may forward the input buffer — the upstream producer's arena
    // budget accumulates through this element.
    fn passthrough(&self) -> bool {
        true
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        self.count.fetch_add(1, Ordering::Relaxed);

        if buffer.len() <= self.max_size {
            return Ok(Output::single(buffer));
        }

        // Need to trim - create a new buffer with truncated data
        let bytes_removed = buffer.len() - self.max_size;
        self.trimmed_count.fetch_add(1, Ordering::Relaxed);
        self.bytes_trimmed
            .fetch_add(bytes_removed as u64, Ordering::Relaxed);

        self.output.set_min_slot_size(self.max_size);
        let mut slot = self.output.acquire(self.max_size, "buffertrim")?;

        let src_data = buffer.as_bytes();
        slot.data_mut()[..self.max_size].copy_from_slice(&src_data[..self.max_size]);

        let handle = MemoryHandle::with_len(slot, self.max_size);
        let new_buffer = Buffer::new(handle, buffer.metadata().clone());

        Ok(Output::single(new_buffer))
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Statistics for BufferTrim.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct BufferTrimStats {
    /// Total buffers processed.
    pub buffer_count: u64,
    /// Buffers that were trimmed.
    pub trimmed_count: u64,
    /// Total bytes removed by trimming.
    pub bytes_trimmed: u64,
}

/// Extracts a slice from each buffer.
///
/// Creates a new buffer containing only the specified range of bytes.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::BufferSlice;
///
/// // Extract bytes 10-20 from each buffer
/// let slice = BufferSlice::new(10, 10);
///
/// // Extract from offset to end
/// let slice = BufferSlice::from_offset(10);
/// ```
pub struct BufferSlice {
    name: String,
    offset: usize,
    length: Option<usize>,
    count: AtomicU64,
    skip_short: bool,
    output: OutputArena,
}

impl BufferSlice {
    /// Create a new buffer slice element.
    ///
    /// # Arguments
    /// * `offset` - Starting offset in the buffer
    /// * `length` - Number of bytes to extract
    pub fn new(offset: usize, length: usize) -> Self {
        Self {
            name: "buffer-slice".to_string(),
            offset,
            length: Some(length),
            count: AtomicU64::new(0),
            skip_short: false,
            output: OutputArena::new(defaults::TRANSFORM_SLOT_COUNT).grow_to_fit(),
        }
    }

    /// Create a slice that takes from offset to end.
    pub fn from_offset(offset: usize) -> Self {
        Self {
            name: "buffer-slice".to_string(),
            offset,
            length: None,
            count: AtomicU64::new(0),
            skip_short: false,
            output: OutputArena::new(defaults::TRANSFORM_SLOT_COUNT).grow_to_fit(),
        }
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Skip buffers that are too short (instead of producing empty/partial).
    pub fn skip_short(mut self, skip: bool) -> Self {
        self.skip_short = skip;
        self
    }

    /// Get the offset.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Get the length (if fixed).
    pub fn length(&self) -> Option<usize> {
        self.length
    }

    /// Get buffer count.
    pub fn buffer_count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }
}

impl Transform for BufferSlice {
    // #189: may forward the input buffer — the upstream producer's arena
    // budget accumulates through this element.
    fn passthrough(&self) -> bool {
        true
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        self.count.fetch_add(1, Ordering::Relaxed);

        let buf_len = buffer.len();

        // Handle offset beyond buffer length
        if self.offset >= buf_len {
            if self.skip_short {
                return Ok(Output::none());
            }
            // Return empty buffer (allocate minimum 1 byte)
            let slot = self.output.acquire(0, "bufferslice")?;
            let handle = MemoryHandle::with_len(slot, 0);
            return Ok(Output::single(Buffer::new(
                handle,
                buffer.metadata().clone(),
            )));
        }

        let available = buf_len - self.offset;
        let slice_len = match self.length {
            Some(len) => {
                if self.skip_short && available < len {
                    return Ok(Output::none());
                }
                len.min(available)
            }
            None => available,
        };

        if slice_len == 0 {
            let slot = self.output.acquire(0, "bufferslice")?;
            let handle = MemoryHandle::with_len(slot, 0);
            return Ok(Output::single(Buffer::new(
                handle,
                buffer.metadata().clone(),
            )));
        }

        let mut slot = self.output.acquire(slice_len, "bufferslice")?;

        let src_data = buffer.as_bytes();
        slot.data_mut()[..slice_len]
            .copy_from_slice(&src_data[self.offset..self.offset + slice_len]);

        let handle = MemoryHandle::with_len(slot, slice_len);
        let mut metadata = buffer.metadata().clone();

        // Update offset metadata if present
        if let Some(off) = metadata.offset {
            metadata.offset = Some(off + self.offset as u64);
        }

        Ok(Output::single(Buffer::new(handle, metadata)))
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Pads buffers to a minimum size.
///
/// Buffers smaller than the minimum are padded with a fill byte.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::BufferPad;
///
/// // Pad to at least 1KB with zeros
/// let pad = BufferPad::new(1024, 0);
/// ```
pub struct BufferPad {
    name: String,
    min_size: usize,
    fill_byte: u8,
    count: AtomicU64,
    padded_count: AtomicU64,
    output: OutputArena,
}

impl BufferPad {
    /// Create a new buffer pad element.
    pub fn new(min_size: usize, fill_byte: u8) -> Self {
        Self {
            name: "buffer-pad".to_string(),
            min_size,
            fill_byte,
            count: AtomicU64::new(0),
            padded_count: AtomicU64::new(0),
            output: OutputArena::new(defaults::TRANSFORM_SLOT_COUNT),
        }
    }

    /// Create with zero fill byte.
    pub fn with_zeros(min_size: usize) -> Self {
        Self::new(min_size, 0)
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Get the minimum size.
    pub fn min_size(&self) -> usize {
        self.min_size
    }

    /// Get statistics.
    pub fn stats(&self) -> BufferPadStats {
        BufferPadStats {
            buffer_count: self.count.load(Ordering::Relaxed),
            padded_count: self.padded_count.load(Ordering::Relaxed),
        }
    }
}

impl Transform for BufferPad {
    // #189: may forward the input buffer — the upstream producer's arena
    // budget accumulates through this element.
    fn passthrough(&self) -> bool {
        true
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        self.count.fetch_add(1, Ordering::Relaxed);

        if buffer.len() >= self.min_size {
            return Ok(Output::single(buffer));
        }

        self.padded_count.fetch_add(1, Ordering::Relaxed);

        self.output.set_min_slot_size(self.min_size);
        let mut slot = self.output.acquire(self.min_size, "bufferpad")?;

        let src_data = buffer.as_bytes();
        let data = slot.data_mut();
        // Copy original data
        data[..src_data.len()].copy_from_slice(src_data);
        // Fill padding
        for byte in &mut data[src_data.len()..self.min_size] {
            *byte = self.fill_byte;
        }

        let handle = MemoryHandle::with_len(slot, self.min_size);
        Ok(Output::single(Buffer::new(
            handle,
            buffer.metadata().clone(),
        )))
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Statistics for BufferPad.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct BufferPadStats {
    /// Total buffers processed.
    pub buffer_count: u64,
    /// Buffers that were padded.
    pub padded_count: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::SharedArena;
    use crate::metadata::Metadata;
    use std::sync::OnceLock;

    fn test_arena() -> &'static SharedArena {
        static ARENA: OnceLock<SharedArena> = OnceLock::new();
        ARENA.get_or_init(|| SharedArena::new(256, 64).unwrap())
    }

    fn create_test_buffer(data: &[u8], seq: u64) -> Buffer {
        let arena = test_arena();
        let mut slot = arena.acquire().unwrap();
        if !data.is_empty() {
            slot.data_mut()[..data.len()].copy_from_slice(data);
        }
        let handle = MemoryHandle::with_len(slot, data.len());
        Buffer::new(handle, Metadata::from_sequence(seq))
    }

    // BufferTrim tests

    #[test]
    fn test_buffer_trim_no_trim() {
        let mut trim = BufferTrim::new(100);
        let buffer = create_test_buffer(&[1, 2, 3, 4, 5], 0);

        let result = trim.transform(buffer).unwrap().into_single().unwrap();
        assert_eq!(result.len(), 5);
        assert_eq!(result.as_bytes(), &[1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_buffer_trim_trims() {
        let mut trim = BufferTrim::new(3);
        let buffer = create_test_buffer(&[1, 2, 3, 4, 5], 0);

        let result = trim.transform(buffer).unwrap().into_single().unwrap();
        assert_eq!(result.len(), 3);
        assert_eq!(result.as_bytes(), &[1, 2, 3]);
    }

    #[test]
    fn test_buffer_trim_stats() {
        let mut trim = BufferTrim::new(2);

        trim.transform(create_test_buffer(&[1, 2, 3, 4], 0))
            .unwrap()
            .into_single();
        trim.transform(create_test_buffer(&[1], 1))
            .unwrap()
            .into_single();
        trim.transform(create_test_buffer(&[1, 2, 3], 2))
            .unwrap()
            .into_single();

        let stats = trim.stats();
        assert_eq!(stats.buffer_count, 3);
        assert_eq!(stats.trimmed_count, 2);
        assert_eq!(stats.bytes_trimmed, 3); // 2 from first, 1 from third
    }

    // BufferSlice tests

    #[test]
    fn test_buffer_slice_basic() {
        let mut slice = BufferSlice::new(1, 3);
        let buffer = create_test_buffer(&[1, 2, 3, 4, 5], 0);

        let result = slice.transform(buffer).unwrap().into_single().unwrap();
        assert_eq!(result.len(), 3);
        assert_eq!(result.as_bytes(), &[2, 3, 4]);
    }

    #[test]
    fn test_buffer_slice_from_offset() {
        let mut slice = BufferSlice::from_offset(2);
        let buffer = create_test_buffer(&[1, 2, 3, 4, 5], 0);

        let result = slice.transform(buffer).unwrap().into_single().unwrap();
        assert_eq!(result.len(), 3);
        assert_eq!(result.as_bytes(), &[3, 4, 5]);
    }

    #[test]
    fn test_buffer_slice_beyond_length() {
        let mut slice = BufferSlice::new(3, 10);
        let buffer = create_test_buffer(&[1, 2, 3, 4, 5], 0);

        let result = slice.transform(buffer).unwrap().into_single().unwrap();
        assert_eq!(result.len(), 2); // Only 2 bytes available
        assert_eq!(result.as_bytes(), &[4, 5]);
    }

    #[test]
    fn test_buffer_slice_skip_short() {
        let mut slice = BufferSlice::new(0, 10).skip_short(true);
        let buffer = create_test_buffer(&[1, 2, 3], 0);

        let result = slice.transform(buffer).unwrap().into_single();
        assert!(result.is_none());
    }

    #[test]
    fn test_buffer_slice_offset_beyond() {
        let mut slice = BufferSlice::new(100, 5);
        let buffer = create_test_buffer(&[1, 2, 3], 0);

        let result = slice.transform(buffer).unwrap().into_single().unwrap();
        assert_eq!(result.len(), 0);
    }

    // BufferPad tests

    #[test]
    fn test_buffer_pad_no_pad() {
        let mut pad = BufferPad::with_zeros(3);
        let buffer = create_test_buffer(&[1, 2, 3, 4, 5], 0);

        let result = pad.transform(buffer).unwrap().into_single().unwrap();
        assert_eq!(result.len(), 5);
        assert_eq!(result.as_bytes(), &[1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_buffer_pad_pads() {
        let mut pad = BufferPad::with_zeros(5);
        let buffer = create_test_buffer(&[1, 2, 3], 0);

        let result = pad.transform(buffer).unwrap().into_single().unwrap();
        assert_eq!(result.len(), 5);
        assert_eq!(result.as_bytes(), &[1, 2, 3, 0, 0]);
    }

    #[test]
    fn test_buffer_pad_fill_byte() {
        let mut pad = BufferPad::new(5, 0xFF);
        let buffer = create_test_buffer(&[1, 2], 0);

        let result = pad.transform(buffer).unwrap().into_single().unwrap();
        assert_eq!(result.as_bytes(), &[1, 2, 0xFF, 0xFF, 0xFF]);
    }

    #[test]
    fn test_buffer_pad_stats() {
        let mut pad = BufferPad::with_zeros(3);

        pad.transform(create_test_buffer(&[1, 2], 0))
            .unwrap()
            .into_single();
        pad.transform(create_test_buffer(&[1, 2, 3, 4], 1))
            .unwrap()
            .into_single();

        let stats = pad.stats();
        assert_eq!(stats.buffer_count, 2);
        assert_eq!(stats.padded_count, 1);
    }
}
