//! File descriptor source and sink elements.
//!
//! Read from and write to raw file descriptors.

use crate::buffer::{Buffer, MemoryHandle};
use crate::element::{AsyncSink, ConsumeContext, ProduceContext, ProduceResult, Source};
use crate::error::{Error, Result};
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::Metadata;
use rustix::fd::{AsFd, BorrowedFd, OwnedFd};
use std::os::unix::io::{AsRawFd, FromRawFd, RawFd};
use tokio::io::Interest;
use tokio::io::unix::AsyncFd;

/// A source that reads from a file descriptor.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::FdSrc;
/// use std::os::unix::io::AsRawFd;
///
/// // Read from stdin
/// let src = FdSrc::new(std::io::stdin().as_raw_fd());
///
/// // Or take ownership of an fd
/// let src = FdSrc::from_owned(owned_fd);
/// ```
pub struct FdSrc {
    name: String,
    fd: FdHolder,
    bytes_read: u64,
    sequence: u64,
    chunk_size: usize,
    /// Where a read goes when the source was added without memory of its own
    /// to write into (`add_source`, and the factory's `fdsrc`): the read used
    /// to ask the context for a buffer it did not have, and panicked (#558).
    output: OutputArena,
}

/// A sink that writes to a file descriptor.
///
/// An [`AsyncSink`] (#172): pollable fds (pipes, sockets, ttys) register with
/// the tokio reactor, so a full pipe pends the element's future instead of
/// parking a tokio worker in a blocking `write`. Fds epoll refuses (regular
/// files) fall back to direct writes, which the page cache bounds.
/// Register with `add_async_sink`.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::FdSink;
/// use std::os::unix::io::AsRawFd;
///
/// // Write to stdout
/// let sink = FdSink::new(std::io::stdout().as_raw_fd());
///
/// // Or take ownership of an fd
/// let sink = FdSink::from_owned(owned_fd);
/// ```
pub struct FdSink {
    name: String,
    fd: FdHolder,
    bytes_written: u64,
    mode: WriteMode,
}

/// How the sink waits for the fd, decided at the first `consume`.
enum WriteMode {
    /// Not yet probed against the reactor.
    Unprobed,
    /// Readiness-driven: await `writable()` before each write attempt.
    ///
    /// The registration owns a **duplicate** of the sink's fd, not the fd
    /// itself. tokio's contract for `AsyncFd` is that the descriptor stays
    /// open, and stays the same one, until the `AsyncFd` is dropped — and the
    /// sink cannot promise that for a number it merely borrowed
    /// (`FdSink::new`), nor for an owned one that its own field order would
    /// close first. A duplicate names the same open file description, so
    /// readiness and writes are the original's, and it lives exactly as long
    /// as the registration does.
    Poll(AsyncFd<OwnedFd>),
    /// Not pollable (regular file): write directly.
    Direct,
}

enum FdHolder {
    Borrowed(RawFd),
    Owned(OwnedFd),
}

impl FdHolder {
    fn as_raw_fd(&self) -> RawFd {
        match self {
            FdHolder::Borrowed(fd) => *fd,
            FdHolder::Owned(fd) => fd.as_raw_fd(),
        }
    }
}

impl AsFd for FdHolder {
    fn as_fd(&self) -> BorrowedFd<'_> {
        unsafe { BorrowedFd::borrow_raw(self.as_raw_fd()) }
    }
}

impl FdSrc {
    /// The most one read takes when the source has its own memory (64 KiB).
    pub const DEFAULT_CHUNK_SIZE: usize = 64 * 1024;

    fn with_holder(name: String, fd: FdHolder) -> Self {
        Self {
            name,
            fd,
            bytes_read: 0,
            sequence: 0,
            chunk_size: Self::DEFAULT_CHUNK_SIZE,
            output: OutputArena::new(defaults::SOURCE_SLOT_COUNT),
        }
    }

    /// Create a new FdSrc from a raw file descriptor.
    ///
    /// The fd is borrowed - the caller retains ownership.
    pub fn new(fd: RawFd) -> Self {
        Self::with_holder(format!("fdsrc-{}", fd), FdHolder::Borrowed(fd))
    }

    /// Create a new FdSrc that takes ownership of the file descriptor.
    pub fn from_owned(fd: OwnedFd) -> Self {
        let raw = fd.as_raw_fd();
        Self::with_holder(format!("fdsrc-{}", raw), FdHolder::Owned(fd))
    }

    /// The most one read into the source's own memory takes (default
    /// [`Self::DEFAULT_CHUNK_SIZE`]). Memory handed in by the pipeline
    /// (`add_source_with_arena`, a pool) is filled as far as one read goes,
    /// as before.
    pub fn with_chunk_size(mut self, size: usize) -> Self {
        self.chunk_size = size.max(1);
        self
    }

    /// Create a new FdSrc from a raw fd, taking ownership.
    ///
    /// # Safety
    /// The fd must be valid and not used elsewhere.
    pub unsafe fn from_raw_fd(fd: RawFd) -> Self {
        Self::from_owned(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Get the raw file descriptor.
    pub fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    /// Get the number of bytes read.
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// Get the number of buffers produced.
    pub fn buffers_produced(&self) -> u64 {
        self.sequence
    }
}

impl Source for FdSrc {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn produce(&mut self, ctx: &mut ProduceContext) -> Result<ProduceResult> {
        if ctx.has_buffer() {
            return match rustix::io::read(&self.fd, ctx.output()) {
                Ok(0) => Ok(ProduceResult::Eos),
                Ok(n) => {
                    self.bytes_read += n as u64;
                    ctx.set_sequence(self.sequence);
                    self.sequence += 1;
                    Ok(ProduceResult::Produced(n))
                }
                Err(e) => Err(Error::Io(e.into())),
            };
        }

        let Some(mut slot) = self.output.try_acquire(self.chunk_size, "fdsrc")? else {
            return Ok(ProduceResult::WouldBlock);
        };
        match rustix::io::read(&self.fd, &mut slot.data_mut()[..self.chunk_size]) {
            Ok(0) => Ok(ProduceResult::Eos),
            Ok(n) => {
                self.bytes_read += n as u64;
                let metadata = Metadata::from_sequence(self.sequence);
                self.sequence += 1;
                let handle = MemoryHandle::with_len(slot, n);
                Ok(ProduceResult::OwnBuffer(Buffer::new(handle, metadata)))
            }
            Err(e) => Err(Error::Io(e.into())),
        }
    }

    fn name(&self) -> &str {
        &self.name
    }
}

impl FdSink {
    /// Create a new FdSink from a raw file descriptor.
    ///
    /// The fd is borrowed - the caller retains ownership.
    pub fn new(fd: RawFd) -> Self {
        Self {
            name: format!("fdsink-{}", fd),
            fd: FdHolder::Borrowed(fd),
            bytes_written: 0,
            mode: WriteMode::Unprobed,
        }
    }

    /// Create a new FdSink that takes ownership of the file descriptor.
    pub fn from_owned(fd: OwnedFd) -> Self {
        let raw = fd.as_raw_fd();
        Self {
            name: format!("fdsink-{}", raw),
            fd: FdHolder::Owned(fd),
            bytes_written: 0,
            mode: WriteMode::Unprobed,
        }
    }

    /// Create a new FdSink from a raw fd, taking ownership.
    ///
    /// # Safety
    /// The fd must be valid and not used elsewhere.
    pub unsafe fn from_raw_fd(fd: RawFd) -> Self {
        Self::from_owned(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Get the raw file descriptor.
    pub fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    /// Get the number of bytes written.
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }
}

impl AsyncSink for FdSink {
    async fn consume(&mut self, ctx: &ConsumeContext<'_>) -> Result<()> {
        // Probe on first use, not at construction: `AsyncFd` needs a reactor,
        // and elements are built before the pipeline starts.
        if matches!(self.mode, WriteMode::Unprobed) {
            self.mode = match self.fd.as_fd().try_clone_to_owned() {
                // SAFETY: the `AsyncFd` owns `dup` — an open descriptor that
                // nothing else can close or replace, for as long as the
                // registration exists. See `WriteMode::Poll`.
                Ok(dup) => {
                    match unsafe { AsyncFd::register_with_interest(dup, Interest::WRITABLE) } {
                        Ok(afd) => WriteMode::Poll(afd),
                        // epoll refuses regular files — their writes cannot pend
                        // indefinitely anyway, only as long as a page-cache
                        // flush. (The duplicate comes back inside the error and
                        // closes here.)
                        Err(_) => WriteMode::Direct,
                    }
                }
                // No descriptor to spare: write without waiting for one.
                Err(_) => WriteMode::Direct,
            };
        }

        let data = ctx.input();
        let mut written = 0;

        while written < data.len() {
            if let WriteMode::Poll(afd) = &self.mode {
                let mut guard = afd
                    .writable()
                    .await
                    .map_err(|e| Error::Io(std::io::Error::other(e.to_string())))?;
                match guard.try_io(|inner| {
                    rustix::io::write(inner.get_ref(), &data[written..])
                        .map_err(std::io::Error::from)
                }) {
                    Ok(Ok(n)) => written += n,
                    Ok(Err(e)) => return Err(Error::Io(e)),
                    // Spurious readiness: cleared, wait again.
                    Err(_would_block) => continue,
                }
            } else {
                match rustix::io::write(&self.fd, &data[written..]) {
                    Ok(n) => written += n,
                    Err(e) => return Err(Error::Io(e.into())),
                }
            }
        }

        self.bytes_written += data.len() as u64;
        Ok(())
    }

    fn name(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::SharedArena;
    use std::sync::OnceLock;

    fn test_arena() -> &'static SharedArena {
        static ARENA: OnceLock<SharedArena> = OnceLock::new();
        ARENA.get_or_init(|| SharedArena::new(1024, 64).unwrap())
    }

    /// #558: the factory adds `fdsrc` with no memory to write into, and the
    /// first read asked the context for a buffer it did not have: a panic.
    #[tokio::test]
    async fn fdsrc_from_the_factory_reads_into_its_own_memory() {
        use crate::pipeline::Pipeline;
        use std::io::Write;

        let (read_fd, write_fd) = rustix::pipe::pipe().unwrap();
        // More than a pipe holds, and more than one read: written from a
        // thread of its own while the pipeline reads.
        let writer = std::thread::spawn(move || {
            let mut writer = std::fs::File::from(write_fd);
            writer.write_all(&[7u8; 200_000]).unwrap();
        });

        let out = tempfile::NamedTempFile::new().unwrap();
        let mut pipeline = Pipeline::parse(&format!(
            "fdsrc fd={} ! filesink location={}",
            read_fd.as_raw_fd(),
            out.path().display()
        ))
        .unwrap();
        pipeline.run().await.unwrap();
        let written = std::fs::read(out.path()).unwrap();
        writer.join().unwrap();
        assert_eq!(written.len(), 200_000);
        assert!(written.iter().all(|&b| b == 7));
        drop(read_fd);
    }

    #[test]
    fn test_fdsrc_from_pipe() {
        // Create a pipe using rustix
        let (read_fd, write_fd) = rustix::pipe::pipe().unwrap();

        // Write some data
        rustix::io::write(&write_fd, b"hello from pipe").unwrap();
        drop(write_fd);

        // Create source
        let mut src = FdSrc::from_owned(read_fd);

        // Acquire slot and create context
        let slot = test_arena().acquire().unwrap();
        let mut ctx = ProduceContext::new(slot);

        // Produce buffer
        let result = src.produce(&mut ctx).unwrap();
        match result {
            ProduceResult::Produced(n) => {
                assert_eq!(n, 15);
                let buf = ctx.finalize(n);
                assert_eq!(buf.as_bytes(), b"hello from pipe");
            }
            _ => panic!("Expected Produced result"),
        }

        // Should be EOF on next read
        let slot = test_arena().acquire().unwrap();
        let mut ctx = ProduceContext::new(slot);
        let result = src.produce(&mut ctx).unwrap();
        assert!(matches!(result, ProduceResult::Eos));

        assert_eq!(src.bytes_read(), 15);
    }

    #[tokio::test]
    async fn test_fdsink_to_pipe() {
        // Create a pipe using rustix
        let (read_fd, write_fd) = rustix::pipe::pipe().unwrap();

        // Create sink
        let mut sink = FdSink::from_owned(write_fd);

        // Create buffer using arena
        let slot = test_arena().acquire().unwrap();
        let mut ctx = ProduceContext::new(slot);
        let output = ctx.output();
        output[..11].copy_from_slice(b"hello world");
        let buffer = ctx.finalize(11);

        // Consume buffer
        let consume_ctx = ConsumeContext::new(&buffer);
        sink.consume(&consume_ctx).await.unwrap();
        drop(sink);

        // Read and verify using rustix
        let mut output = [0u8; 64];
        let n = rustix::io::read(&read_fd, &mut output).unwrap();
        assert_eq!(&output[..n], b"hello world");
    }

    #[test]
    fn test_fdsrc_with_name() {
        let (read_fd, _write_fd) = rustix::pipe::pipe().unwrap();
        let src = FdSrc::from_owned(read_fd).with_name("my-fdsrc");
        assert_eq!(src.name(), "my-fdsrc");
    }

    #[test]
    fn test_fdsink_with_name() {
        let (_read_fd, write_fd) = rustix::pipe::pipe().unwrap();
        let sink = FdSink::from_owned(write_fd).with_name("my-fdsink");
        assert_eq!(sink.name(), "my-fdsink");
    }

    #[test]
    fn test_fdsrc_multiple_reads() {
        // Create a pipe using rustix
        let (read_fd, write_fd) = rustix::pipe::pipe().unwrap();

        // Write multiple chunks
        rustix::io::write(&write_fd, b"chunk1").unwrap();
        rustix::io::write(&write_fd, b"chunk2").unwrap();
        drop(write_fd);

        // Create source
        let mut src = FdSrc::from_owned(read_fd);

        // Read first chunk
        let slot = test_arena().acquire().unwrap();
        let mut ctx = ProduceContext::new(slot);
        let result = src.produce(&mut ctx).unwrap();
        match result {
            ProduceResult::Produced(n) => {
                let buf = ctx.finalize(n);
                // Might read both chunks at once or separately
                assert!(!buf.is_empty());
            }
            _ => panic!("Expected Produced result"),
        }

        assert_eq!(src.buffers_produced(), 1);
    }

    #[tokio::test]
    async fn test_fdsink_bytes_written() {
        let (_read_fd, write_fd) = rustix::pipe::pipe().unwrap();

        let mut sink = FdSink::from_owned(write_fd);

        // Write first buffer
        let slot = test_arena().acquire().unwrap();
        let mut ctx = ProduceContext::new(slot);
        ctx.output()[..5].copy_from_slice(b"hello");
        let buffer = ctx.finalize(5);
        let consume_ctx = ConsumeContext::new(&buffer);
        sink.consume(&consume_ctx).await.unwrap();

        assert_eq!(sink.bytes_written(), 5);

        // Write second buffer
        let slot = test_arena().acquire().unwrap();
        let mut ctx = ProduceContext::new(slot);
        ctx.output()[..5].copy_from_slice(b"world");
        let buffer = ctx.finalize(5);
        let consume_ctx = ConsumeContext::new(&buffer);
        sink.consume(&consume_ctx).await.unwrap();

        assert_eq!(sink.bytes_written(), 10);
    }
}
