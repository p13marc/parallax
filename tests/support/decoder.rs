//! A decoder that decodes nothing, for graphs whose sink has to be one of
//! pictures.

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::element::{Output, Transform};
use parallax::error::{Error, Result};
use parallax::format::PixelFormat;
use parallax::memory::SharedArena;
use parallax::metadata::Metadata;

/// Stands in for a decoder: a picture for every buffer, stamped as it was.
pub struct StubDecoder(SharedArena);

impl StubDecoder {
    pub fn new() -> Self {
        Self(SharedArena::new(16 * 16 * 4, 64).unwrap())
    }
}

impl Transform for StubDecoder {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        self.0.reclaim();
        let slot = self.0.acquire().ok_or(Error::PoolExhausted)?;
        let mut metadata = Metadata::new();
        metadata.pts = buffer.metadata().pts;
        metadata.set_video_dims(16, 16, PixelFormat::Rgba);
        let memory = MemoryHandle::with_len(slot, 16 * 16 * 4);
        Ok(Buffer::new(memory, metadata).into())
    }
}
