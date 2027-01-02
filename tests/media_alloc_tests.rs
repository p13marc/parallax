//! Per-frame allocation budgets on the media hot path (#137).
//!
//! Own integration binary because `#[global_allocator]` is per-binary
//! (same pattern as `tests/rt_integration.rs`). The budgets are ceilings
//! that later perf PRs ratchet down; each assertion prints the measured
//! value so regressions and improvements are visible in test output.

use std::alloc::{GlobalAlloc, Layout, System};

struct TrackingAllocator;

std::thread_local! {
    static ALLOC_TRACKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ALLOC_COUNT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static ALLOC_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_TRACKING.with(|tracking| {
            if tracking.get() {
                ALLOC_COUNT.with(|count| count.set(count.get() + 1));
                // A growing `Vec` comes through here again at its new size
                // (the default `realloc` is alloc + copy + dealloc), so this
                // counts bytes *requested*, which for a buffer that grows is
                // more than it ends up holding. It errs towards noticing.
                ALLOC_BYTES.with(|bytes| bytes.set(bytes.get() + layout.size() as u64));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: TrackingAllocator = TrackingAllocator;

fn tracked<R>(f: impl FnOnce() -> R) -> (R, u64) {
    let start = ALLOC_COUNT.with(|c| c.get());
    ALLOC_TRACKING.with(|t| t.set(true));
    let r = f();
    ALLOC_TRACKING.with(|t| t.set(false));
    (r, ALLOC_COUNT.with(|c| c.get()) - start)
}

/// What a stretch of work asked of the heap: how many times, and for how
/// many bytes.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(dead_code)] // each measurement is behind a feature; with none on, none reads it
struct Heap {
    allocs: u64,
    bytes: u64,
}

#[allow(dead_code)]
fn heap_of<R>(f: impl FnOnce() -> R) -> (R, Heap) {
    let bytes = ALLOC_BYTES.with(|b| b.get());
    let (r, allocs) = tracked(f);
    let bytes = ALLOC_BYTES.with(|b| b.get()) - bytes;
    (r, Heap { allocs, bytes })
}

// ============================================================================
// Metadata clone budget (always compiled)
// ============================================================================

/// `Metadata::clone` is paid per frame per hop. Since #138 the custom map
/// stores small scalars inline in a SmallVec, so cloning after
/// `set_video_dims` must not touch the heap at all.
#[test]
fn metadata_clone_budget() {
    use parallax::metadata::Metadata;

    let mut m = Metadata::new();
    m.set_video_dims(1280, 720, parallax::format::PixelFormat::I420);

    // Warm any lazy state.
    let _ = m.clone();

    let mut keep = Vec::with_capacity(8);
    let (_c, allocs) = tracked(|| {
        for _ in 0..8 {
            keep.push(m.clone());
        }
    });
    drop(keep);
    let per_clone = allocs as f64 / 8.0;
    println!("metadata_clone_budget: {per_clone:.1} allocs per clone");
    assert!(
        per_clone <= 0.0,
        "Metadata::clone after set_video_dims: {per_clone:.1} allocs (budget 0)"
    );
}

/// An empty Metadata must clone allocation-free (this already holds; pin it).
#[test]
fn empty_metadata_clone_is_alloc_free() {
    use parallax::metadata::Metadata;

    let m = Metadata::new();
    let _ = m.clone();
    let mut keep = Vec::with_capacity(8);
    let (_c, allocs) = tracked(|| {
        for _ in 0..8 {
            keep.push(m.clone());
        }
    });
    drop(keep);
    println!("empty_metadata_clone: {allocs} allocs for 8 clones");
    assert_eq!(allocs, 0, "empty Metadata clone must not allocate");
}

// ============================================================================
// Decode + convert steady-state budget (feature-gated)
// ============================================================================

#[cfg(feature = "h264")]
mod decode_convert {
    use super::tracked;
    use parallax::buffer::{Buffer, MemoryHandle};
    use parallax::converters::PixelFormat;
    use parallax::element::Transform;
    use parallax::elements::transform::VideoConvertElement;
    use parallax::elements::{H264Decoder, H264Encoder, H264EncoderConfig};
    use parallax::memory::SharedArena;
    use parallax::metadata::Metadata;

    const WIDTH: u32 = 1280;
    const HEIGHT: u32 = 720;
    const FRAME_SIZE: usize = (WIDTH as usize * HEIGHT as usize * 3) / 2;

    fn encoded_aus(n: usize) -> Vec<Vec<u8>> {
        let arena = SharedArena::new(FRAME_SIZE, 4).unwrap();
        let mut enc = H264Encoder::new(H264EncoderConfig::new()).unwrap();
        let mut aus = Vec::new();
        for i in 0..n {
            arena.reclaim();
            let mut slot = arena.acquire().unwrap();
            let data = slot.data_mut();
            let y = (WIDTH * HEIGHT) as usize;
            for (p, b) in data[..y].iter_mut().enumerate() {
                *b = ((p + i * 7) % 256) as u8;
            }
            for b in data[y..FRAME_SIZE].iter_mut() {
                *b = 128;
            }
            let mut metadata = Metadata::new();
            metadata.set_video_dims(WIDTH, HEIGHT, parallax::format::PixelFormat::I420);
            metadata.pts = parallax::clock::ClockTime::from_millis(i as u64 * 42);
            let buf = Buffer::new(MemoryHandle::with_len(slot, FRAME_SIZE), metadata);
            if let Some(out) = enc.transform(buf).unwrap().into_single() {
                aus.push(out.as_bytes().to_vec());
            }
        }
        for out in enc.flush().unwrap() {
            aus.push(out.as_bytes().to_vec());
        }
        aus
    }

    fn au_buffer(arena: &SharedArena, au: &[u8], i: usize) -> Buffer {
        arena.reclaim();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..au.len()].copy_from_slice(au);
        let mut metadata = Metadata::new();
        metadata.pts = parallax::clock::ClockTime::from_millis(i as u64 * 42);
        Buffer::new(MemoryHandle::with_len(slot, au.len()), metadata)
    }

    /// Steady-state heap allocations per frame through decode + convert.
    ///
    /// Baseline was 12.0; #138 (inline metadata) brought it to 4.0 — the
    /// remaining allocs are H264Decoder's per-frame payload Vecs, which
    /// #139/#140 ratchet toward <= 2.
    #[test]
    fn decode_convert_steady_state_budget() {
        let aus = encoded_aus(24);
        assert!(aus.len() >= 20, "need enough AUs, got {}", aus.len());
        let max = aus.iter().map(Vec::len).max().unwrap();
        let arena = SharedArena::new(max, 30).unwrap();

        let mut dec = H264Decoder::new().unwrap();
        let mut convert = VideoConvertElement::new()
            .with_input_format(PixelFormat::I420)
            .with_output_format(PixelFormat::Rgba)
            .with_size(WIDTH, HEIGHT);

        // Warm-up: arenas built, converter cached, decoder primed.
        for (i, au) in aus.iter().take(10).enumerate() {
            if let Some(d) = dec
                .transform(au_buffer(&arena, au, i))
                .unwrap()
                .into_single()
            {
                let _ = convert.transform(d).unwrap().into_single();
            }
        }

        // Pre-build the tracked-region inputs so input construction isn't
        // counted (the executor hands elements ready-made Buffers).
        let tracked_aus: Vec<Buffer> = aus
            .iter()
            .enumerate()
            .skip(10)
            .take(10)
            .map(|(i, au)| au_buffer(&arena, au, i))
            .collect();
        let n = tracked_aus.len() as f64;

        let (frames, allocs) = tracked(|| {
            let mut frames = 0u32;
            for buf in tracked_aus {
                if let Some(d) = dec.transform(buf).unwrap().into_single()
                    && let Some(rgba) = convert.transform(d).unwrap().into_single()
                {
                    frames += 1;
                    std::hint::black_box(rgba.as_bytes().len());
                }
            }
            frames
        });
        assert!(frames >= 8, "decoded {frames} of 10 tracked frames");

        let per_frame = allocs as f64 / n;
        println!("decode_convert_steady_state: {per_frame:.1} allocs per frame");
        assert!(
            per_frame <= 8.0,
            "decode+convert steady state: {per_frame:.1} allocs/frame (budget 8)"
        );
    }
}

// ============================================================================
// Executor per-buffer budget (always compiled)
// ============================================================================

/// What one extra element hop costs per buffer, on the executor's own path.
///
/// This exists because the alloc ratchet above only ever watched *element*
/// code, so a regression inside the executor was invisible: #163 phase A
/// added a `Box::pin`ned receive future per buffer (the `PendingRecv`
/// workaround for kanal's cancel-unsafe recv) and nothing failed. Removing
/// kanal took that box away again; this test is what keeps it away.
///
/// Measured `per_hop`: **2.0 → 1.0** across the kanal removal, **1.0 → 0.0**
/// with #175's inline fast path — sync elements dispatch through
/// `process_inline` instead of dynosaur's per-call `Box::pin`. A hop through
/// a sync element now allocates nothing; a reintroduced per-buffer box in
/// the executor or the dispatch layer fails the budget below.
mod executor_steady_state {
    use super::tracked;
    use parallax::elements::{NullSink, NullSource, PassThrough};
    use parallax::pipeline::{Executor, Pipeline};

    /// Total allocations for one linear pipeline run to EOS.
    ///
    /// Current-thread runtime on purpose: the tracking allocator counts in a
    /// thread-local, so a multi-thread runtime would attribute the element
    /// tasks' allocations to worker threads and measure almost nothing.
    fn run(hops: usize, buffers: u64) -> u64 {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let (_, allocs) = tracked(|| {
            rt.block_on(async {
                let mut p = Pipeline::new();
                let src = p.add_source("src", NullSource::new(buffers));
                let mut prev = src;
                for i in 0..hops {
                    let f = p.add_transform(format!("f{i}"), PassThrough::new());
                    p.link(prev, f).expect("link");
                    prev = f;
                }
                let snk = p.add_sink("sink", NullSink::new());
                p.link(prev, snk).expect("link");
                Executor::new().run(&mut p).await.expect("run");
            })
        });
        allocs
    }

    const LO: u64 = 100;
    const HI: u64 = 1_100;

    /// Allocations per buffer at `hops` transforms, as a two-point slope so
    /// that everything paid once per run — graph construction, task spawn,
    /// arena setup, teardown — cancels out instead of hiding a per-buffer
    /// regression inside startup noise.
    fn slope(hops: usize) -> f64 {
        let lo = run(hops, LO);
        let hi = run(hops, HI);
        assert!(hi >= lo, "allocation counter went backwards: {hi} < {lo}");
        (hi - lo) as f64 / (HI - LO) as f64
    }

    /// Budget for one hop's per-buffer allocations. Measured at 0.0 (#175);
    /// the headroom is deliberately under one allocation, or the ratchet
    /// could not catch a single reintroduced box.
    const BUDGET: f64 = 0.5;

    /// Budget for the hop-independent per-buffer intercept — what the
    /// source+sink pair costs per buffer regardless of pipeline length.
    /// Measured at 1.0 after #175 removed `SourceResult::Buffer`'s
    /// `Box<Buffer>` and the source/sink boxed futures (2.0+ before);
    /// under-one headroom so a single reintroduced per-buffer box trips it.
    /// The per-hop slope cannot see any of this — it cancels in the
    /// subtraction — which is why the intercept is pinned separately.
    const INTERCEPT_BUDGET: f64 = 1.5;

    #[test]
    fn executor_per_hop_alloc_budget() {
        let _ = run(1, 32); // warm lazy globals
        let one = slope(1);
        let three = slope(3);
        let per_hop = (three - one) / 2.0;
        println!(
            "executor: {one:.2} allocs/buffer at 1 hop, {three:.2} at 3 hops \
             => {per_hop:.2} per buffer per hop"
        );
        assert!(
            per_hop <= BUDGET,
            "executor per-hop steady state: {per_hop:.2} allocs/buffer/hop (budget {BUDGET})"
        );
        assert!(
            one <= INTERCEPT_BUDGET,
            "executor per-buffer intercept: {one:.2} allocs/buffer (budget {INTERCEPT_BUDGET})"
        );
    }
}

/// The muxer loop's per-buffer allocations (#181).
///
/// The old loop re-armed a `recv_one` future into a `FuturesUnordered` per
/// received message — one `Arc<Task>` allocation per buffer per input
/// branch, the last per-buffer allocation on the executor's data path. The
/// rotating fair poll (`MuxInputs`) allocates nothing in steady state; this
/// ratchet keeps it that way.
mod muxer_steady_state {
    use super::tracked;
    use parallax::elements::{NullSink, NullSource};
    use parallax::pipeline::{Executor, Pipeline};

    /// A minimal N-to-1 muxer that forwards whatever it is handed.
    struct PassThroughMuxer {
        inputs: Vec<(parallax::element::PadId, parallax::format::Caps)>,
    }

    impl parallax::element::Muxer for PassThroughMuxer {
        fn mux(
            &mut self,
            input: parallax::element::MuxerInput,
        ) -> parallax::error::Result<Option<parallax::buffer::Buffer>> {
            Ok(Some(input.buffer))
        }

        fn name(&self) -> &str {
            "passthrough_muxer"
        }

        fn inputs(&self) -> &[(parallax::element::PadId, parallax::format::Caps)] {
            &self.inputs
        }

        fn on_pad_added(&mut self, _callback: parallax::element::PadAddedCallback) {}
    }

    /// Total allocations for `sources` NullSources feeding one muxer into a
    /// NullSink, run to EOS. Current-thread runtime for the same reason as
    /// `executor_steady_state`: the tracking allocator counts thread-locally.
    fn run(sources: usize, buffers: u64) -> u64 {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let (_, allocs) = tracked(|| {
            rt.block_on(async {
                let mut p = Pipeline::new();
                let mux = p.add_muxer("mux", PassThroughMuxer { inputs: Vec::new() });
                for i in 0..sources {
                    let src = p.add_source(format!("src{i}"), NullSource::new(buffers));
                    p.link(src, mux).expect("link");
                }
                let snk = p.add_sink("sink", NullSink::new());
                p.link(mux, snk).expect("link");
                Executor::new().run(&mut p).await.expect("run");
            })
        });
        allocs
    }

    const LO: u64 = 100;
    const HI: u64 = 1_100;

    fn slope(sources: usize) -> f64 {
        let lo = run(sources, LO);
        let hi = run(sources, HI);
        assert!(hi >= lo, "allocation counter went backwards: {hi} < {lo}");
        (hi - lo) as f64 / (HI - LO) as f64
    }

    /// Per-branch per-buffer budget. Each extra branch brings a whole extra
    /// *source*, whose per-buffer intercept is 1.0 (pinned separately by
    /// `executor_steady_state`) — that cost cannot cancel here, so the
    /// branch slope floor is 1.0 with the muxer contributing 0.0 on top.
    /// The re-armed `FuturesUnordered` added another 1.0 (measured 2.0
    /// before #181); under-one headroom above the floor means a single
    /// reintroduced per-message allocation in the muxer loop trips this.
    const PER_BRANCH_BUDGET: f64 = 1.5;

    #[test]
    fn muxer_per_branch_alloc_budget() {
        let _ = run(1, 32); // warm lazy globals
        let one = slope(1);
        let three = slope(3);
        // Subtracting the 1-source slope cancels the sink and muxer-output
        // per-buffer costs; what remains is one source intercept plus the
        // muxer's own per-branch per-message cost.
        let per_branch = (three - one) / 2.0;
        println!(
            "muxer: {one:.2} allocs/buffer at 1 source, {three:.2} at 3 sources \
             => {per_branch:.2} per buffer per branch"
        );
        assert!(
            per_branch <= PER_BRANCH_BUDGET,
            "muxer per-branch steady state: {per_branch:.2} allocs/buffer/branch \
             (budget {PER_BRANCH_BUDGET})"
        );
    }
}

// ============================================================================
// Payload on the heap: per-element budgets in BYTES
// ============================================================================
//
// The budgets above count allocations, which is the right unit for the
// executor — a box per buffer per hop — and the wrong one for an element. An
// element that copies its whole payload into a `Vec` on the way to the arena
// makes *one* allocation, and passes any ceiling that was set by counting.
//
// Parallax's claim is that a payload is produced into pipeline memory — an
// arena slot — and from there on only handles move. What that leaves the heap
// to hold, per buffer, is nothing that grows with the payload. So the unit
// here is heap bytes per buffer against the size of what was produced:
// `heap share` is the first divided by the second, and for an element that
// keeps the claim it is ~0 whatever the bitrate or the resolution.
//
// Each element below is driven directly, on this thread, in steady state —
// after its arenas exist and its codec is primed — because the counters are
// thread-local and a pipeline's tasks are not on this thread.
//
// A budget above zero is a debt with an issue number on it. It is the
// measured value plus headroom, so that it cannot grow unnoticed while the
// debt is open; paying the debt means setting it to `PAYLOAD_FREE`.

/// The share of its output an element may put through the heap when it
/// keeps the claim: bookkeeping, not payload. A few hundred bytes of
/// `SmallVec` spill or a boxed event against kilobytes of media.
#[allow(dead_code)]
const PAYLOAD_FREE: f64 = 0.05;

/// One element's steady-state cost per buffer.
#[allow(dead_code)]
struct Measured {
    name: &'static str,
    /// Buffers that came out during the measured stretch.
    buffers: u64,
    /// Bytes in them.
    payload: u64,
    heap: Heap,
}

#[allow(dead_code)]
impl Measured {
    fn share(&self) -> f64 {
        self.heap.bytes as f64 / self.payload.max(1) as f64
    }

    /// Hold an element that returns several buffers per call to what that
    /// costs and nothing more: the list they are returned in.
    ///
    /// `Output::Multiple` is a `Vec<Buffer>`, so a payloader that makes
    /// forty packets of a keyframe asks the heap for forty handles' room.
    /// That is bookkeeping per *buffer*, not payload — but against packets
    /// of a kilobyte it is no small share, and `PAYLOAD_FREE` would call it
    /// a copy. So the claim is made exactly: not one byte more than a handle
    /// for each buffer that came out.
    fn handles_only(&self) {
        let handle = std::mem::size_of::<parallax::buffer::Buffer>() as u64;
        let mean = (self.payload / self.buffers.max(1)).max(1);
        self.row(
            handle as f64 / mean as f64,
            "(one handle per buffer: the list they are returned in)",
        );
        assert!(
            self.buffers > 0,
            "{}: nothing came out to measure",
            self.name
        );
        assert!(
            self.heap.bytes <= self.buffers * handle,
            "{}: {} heap bytes for {} buffers — more than the {} a list of their handles takes; \
             something of the payload is going through the heap",
            self.name,
            self.heap.bytes,
            self.buffers,
            self.buffers * handle
        );
    }

    /// Print the row, and hold it to `budget` (a heap share).
    fn within(&self, budget: f64, debt: &str) {
        self.row(budget, debt);
        self.hold(budget);
    }

    /// Print the row. Apart from [`hold`](Self::hold) so that a test which
    /// measures two elements can show both before either can fail it.
    fn row(&self, budget: f64, debt: &str) {
        let n = self.buffers.max(1) as f64;
        println!(
            "heap-per-buffer | {:<34} | {:>5.1} allocs | {:>9.0} heap B | {:>9.0} payload B | share {:>5.2} | budget {budget:.2} {debt}",
            self.name,
            self.heap.allocs as f64 / n,
            self.heap.bytes as f64 / n,
            self.payload as f64 / n,
            self.share(),
        );
    }

    /// Hold the element to `budget` (a heap share).
    fn hold(&self, budget: f64) {
        assert!(
            self.buffers > 0,
            "{}: nothing came out to measure",
            self.name
        );
        assert!(
            self.share() <= budget,
            "{}: {:.2} of every payload byte goes through the heap (budget {budget:.2}) — \
             {} bytes of heap for {} bytes produced",
            self.name,
            self.share(),
            self.heap.bytes,
            self.payload,
        );
    }
}

#[allow(dead_code)] // which helpers are used depends on the features that are on
mod heap_share {
    use super::{Measured, heap_of};
    use parallax::buffer::{Buffer, MemoryHandle};
    use parallax::clock::ClockTime;
    use parallax::memory::SharedArena;
    use parallax::metadata::Metadata;

    /// Run `step` over `input`: the first `warm` for nothing, the rest
    /// measured. `step` says what one input produced — how many buffers and
    /// how many bytes — and lets go of them, as a pipeline's next hop would:
    /// held here they would pin the element's arena, and collecting them
    /// would be this harness's allocation in the element's count.
    pub(super) fn steady(
        name: &'static str,
        input: Vec<Buffer>,
        warm: usize,
        mut step: impl FnMut(Buffer) -> (u64, u64),
    ) -> Measured {
        let mut input = input.into_iter();
        for buffer in input.by_ref().take(warm) {
            step(buffer);
        }
        // Built before the measured stretch, as the executor hands an
        // element buffers that already exist.
        let rest: Vec<Buffer> = input.collect();
        let ((buffers, payload), heap) = heap_of(|| {
            let mut out = (0, 0);
            for buffer in rest {
                let (buffers, bytes) = step(buffer);
                out = (out.0 + buffers, out.1 + bytes);
            }
            out
        });
        Measured {
            name,
            buffers,
            payload,
            heap,
        }
    }

    /// [`steady`] for an element nothing is fed to — a source, or a
    /// demuxer that owns its reader: `warm` calls for nothing, then `calls`
    /// measured.
    pub(super) fn steady_calls(
        name: &'static str,
        warm: usize,
        calls: usize,
        mut step: impl FnMut() -> (u64, u64),
    ) -> Measured {
        for _ in 0..warm {
            step();
        }
        let ((buffers, payload), heap) = heap_of(|| {
            let mut out = (0, 0);
            for _ in 0..calls {
                let (buffers, bytes) = step();
                out = (out.0 + buffers, out.1 + bytes);
            }
            out
        });
        Measured {
            name,
            buffers,
            payload,
            heap,
        }
    }

    /// What a demuxer routed to its pads.
    pub(super) fn routed(out: &parallax::element::RoutedOutput) -> (u64, u64) {
        (
            out.0.len() as u64,
            out.0.iter().map(|(_, buffer)| buffer.len() as u64).sum(),
        )
    }

    /// What came out of a 1-in/≤1-out element.
    pub(super) fn one(out: Option<Buffer>) -> (u64, u64) {
        out.map_or((0, 0), |buffer| (1, buffer.len() as u64))
    }

    /// `count` buffers, 40 ms apart, each in a slot of `slot` bytes that
    /// `make` fills: it is given the buffer's number and the slot, and
    /// returns how much of the slot the buffer is, and its metadata.
    pub(super) fn buffers(
        count: usize,
        slot: usize,
        mut make: impl FnMut(usize, &mut [u8]) -> (usize, Metadata),
    ) -> Vec<Buffer> {
        let arena = SharedArena::new(slot, count).unwrap();
        (0..count)
            .map(|n| {
                let mut slot = arena.acquire().unwrap();
                let (len, metadata) = make(n, slot.data_mut());
                Buffer::new(
                    MemoryHandle::with_len(slot, len),
                    metadata
                        .with_sequence(n as u64)
                        .with_pts(ClockTime::from_millis(1_000 + n as u64 * 40)),
                )
            })
            .collect()
    }

    // A C codec allocates with the C library's `malloc`, which this
    // allocator never sees: what is counted around openh264 is exactly the
    // Rust on our side of it. A codec written in Rust is the opposite —
    // rav1e asks this allocator for megabytes of its own working memory per
    // frame — so the wrappers around such codecs are measured with a
    // stand-in that allocates nothing, and what is left is the wrapper.

    const WIDTH: u32 = 640;
    const HEIGHT: u32 = 360;

    /// What an element with several outputs per input produced.
    pub(super) fn many(out: parallax::element::Output) -> (u64, u64) {
        use parallax::element::Output;
        match out {
            Output::None => (0, 0),
            Output::Single(buffer) => (1, buffer.len() as u64),
            Output::Multiple(buffers) => (
                buffers.len() as u64,
                buffers.iter().map(|b| b.len() as u64).sum(),
            ),
        }
    }

    /// Copies of `payloads` as pipeline buffers, stamped by `stamp`.
    fn replay(payloads: &[Vec<u8>], stamp: impl Fn(usize, Metadata) -> Metadata) -> Vec<Buffer> {
        let largest = payloads.iter().map(Vec::len).max().unwrap_or(1);
        buffers(payloads.len(), largest, |n, data| {
            data[..payloads[n].len()].copy_from_slice(&payloads[n]);
            (payloads[n].len(), stamp(n, Metadata::new()))
        })
    }

    /// I420 frames with enough in them that a packet is kilobytes.
    fn frames(count: usize) -> Vec<Buffer> {
        let size = (WIDTH * HEIGHT) as usize * 3 / 2;
        let mut seed = 0x2545_F491u32;
        buffers(count, size, |n, data| {
            for (i, byte) in data[..size].iter_mut().enumerate() {
                // Texture that moves: xorshift noise over a drifting ramp.
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                *byte = ((i + n * 7) as u8 & 0x7f) | (seed as u8 & 0x3f);
            }
            let mut metadata = Metadata::new();
            metadata.set_video_dims(WIDTH, HEIGHT, parallax::format::PixelFormat::I420);
            (size, metadata)
        })
    }

    #[cfg(feature = "h264")]
    #[test]
    fn h264_encoder_heap_share() {
        use parallax::element::Transform;
        use parallax::elements::{H264Encoder, H264EncoderConfig};

        let mut encoder = H264Encoder::new(H264EncoderConfig::new()).unwrap();
        let measured = steady("H264Encoder", frames(40), 10, |frame| {
            one(encoder.transform(frame).unwrap().into_single())
        });
        // openh264's bitstream is copied once, into the slot. It used to go
        // by way of a `Vec` (1.02 of every byte, #376).
        measured.within(super::PAYLOAD_FREE, "");
    }

    /// A stand-in encoder: hands back the same bytes for every frame and
    /// allocates nothing doing it, so that what the heap is asked for is
    /// the wrapper's own doing.
    #[cfg(feature = "h264")]
    struct Canned(&'static [u8]);

    #[cfg(feature = "h264")]
    impl parallax::elements::codec::VideoEncoder for Canned {
        fn codec(&self) -> parallax::format::VideoCodec {
            parallax::format::VideoCodec::H264
        }

        fn encode(
            &mut self,
            _frame: parallax::elements::codec::VideoFrameRef<'_>,
            id: parallax::elements::codec::FrameId,
            out: &mut dyn parallax::elements::codec::PacketSink,
        ) -> parallax::error::Result<()> {
            let of = parallax::elements::codec::PacketOf {
                frame: id,
                keyframe: Some(false),
            };
            out.copy(self.0, of)
        }

        fn flush(
            &mut self,
            _out: &mut dyn parallax::elements::codec::PacketSink,
        ) -> parallax::error::Result<()> {
            Ok(())
        }

        fn reset(&mut self) {}
    }

    #[cfg(feature = "h264")]
    #[test]
    fn encoder_element_heap_share() {
        use parallax::element::Transform;
        use parallax::elements::codec::EncoderElement;

        static PACKET: [u8; 24_000] = [0x5a; 24_000];
        let mut element = EncoderElement::new(Canned(&PACKET));
        let measured = steady("EncoderElement<stand-in>", frames(30), 10, |frame| {
            many(element.transform(frame).unwrap())
        });
        // The encoder is handed the slot. The wrapper used to copy every
        // packet into a `Vec` of its own first (1.02 of every byte, #376) —
        // after the encoder had made one to return it in.
        measured.within(super::PAYLOAD_FREE, "");
    }

    /// Annex-B access units the size of real ones: a 40 kB keyframe every
    /// 25th, 6 kB between.
    fn access_units(count: usize) -> Vec<Buffer> {
        buffers(count, 48 * 1024, |n, data| {
            let key = n % 25 == 0;
            let len = if key { 40_000 } else { 6_000 };
            let head: &[u8] = if key {
                &[
                    0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1f, 0, 0, 0, 1, 0x68, 0xce, 0, 0, 0, 1, 0x65,
                ]
            } else {
                &[0, 0, 0, 1, 0x41]
            };
            data[..head.len()].copy_from_slice(head);
            for (i, byte) in data[head.len()..len].iter_mut().enumerate() {
                // Never a start code.
                *byte = 0x80 | (i as u8 & 0x3f);
            }
            let metadata = Metadata::new();
            (len, if key { metadata.keyframe() } else { metadata })
        })
    }

    #[cfg(feature = "mpeg-ts")]
    fn ts_mux() -> (
        parallax::elements::mux::TsMuxElement,
        parallax::element::PadId,
    ) {
        use parallax::elements::mux::{TsMuxConfig, TsMuxElement, TsMuxStreamType, TsMuxTrack};
        let config =
            TsMuxConfig::new().add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video());
        let mux = TsMuxElement::new(config).unwrap();
        let pad = mux.pad_for_pid(256).unwrap();
        (mux, pad)
    }

    #[cfg(feature = "mpeg-ts")]
    #[test]
    fn ts_mux_heap_share() {
        use parallax::element::{Muxer, MuxerInput};

        let (mut mux, pad) = ts_mux();
        let measured = steady("TsMuxElement", access_units(150), 50, |unit| {
            one(mux.mux(MuxerInput::new(pad, unit)).unwrap())
        });
        measured.within(super::PAYLOAD_FREE, "");
    }

    /// A fragment is copied into its slot from staging buffers that keep
    /// their capacity, and a moof built in a kept `Vec`: in steady state the
    /// muxer asks the heap for nothing per fragment (#353).
    #[cfg(feature = "mp4-demux")]
    #[test]
    fn fmp4_mux_heap_share() {
        use parallax::element::{Muxer, MuxerInput, PadId};
        use parallax::elements::FMp4Mux;
        use parallax::format::VideoCodec;

        let mut units = access_units(200);
        for unit in &mut units {
            unit.metadata_mut()
                .set_coded_video_dims(VideoCodec::H264, 640, 360);
        }
        let mut mux = FMp4Mux::new().with_video();
        // Two fragments to warm: the init segment, and the staging buffers
        // grown to a fragment's size.
        let measured = steady("FMp4Mux", units, 60, |unit| {
            one(mux.mux(MuxerInput::new(PadId(0), unit)).unwrap())
        });
        assert!(measured.buffers >= 5, "{} fragments", measured.buffers);
        measured.within(super::PAYLOAD_FREE, "");
    }

    #[cfg(feature = "mpeg-ts")]
    #[test]
    fn ts_demux_heap_share() {
        use parallax::element::{Demuxer, Muxer, MuxerInput};
        use parallax::elements::TsDemuxElement;

        // A transport stream to feed it, in chunks of this harness's own:
        // the muxer's buffers would pin its arena while they wait here.
        let (mut mux, pad) = ts_mux();
        let mut chunks: Vec<Vec<u8>> = Vec::new();
        for unit in access_units(150) {
            if let Some(chunk) = mux.mux(MuxerInput::new(pad, unit)).unwrap() {
                chunks.push(chunk.as_bytes().to_vec());
            }
        }
        assert!(chunks.len() > 60, "{} chunks to demux", chunks.len());
        let largest = chunks.iter().map(Vec::len).max().unwrap();
        let stream = buffers(chunks.len(), largest, |n, data| {
            data[..chunks[n].len()].copy_from_slice(&chunks[n]);
            (chunks[n].len(), Metadata::new())
        });

        // The same stream as a socket delivers it: in pieces that end where
        // the network says, which is never where a packet does. Every piece
        // leaves a packet cut in two for the next to finish — the ordinary
        // case, and the one that used to copy the whole input to handle.
        let bytes: Vec<u8> = chunks.concat();
        const DATAGRAM: usize = 4096;
        let pieces: Vec<&[u8]> = bytes.chunks(DATAGRAM).collect();
        let network = buffers(pieces.len(), DATAGRAM, |n, data| {
            data[..pieces[n].len()].copy_from_slice(pieces[n]);
            (pieces[n].len(), Metadata::new())
        });

        // And beside it an audio rendition (#360), as `HlsSrc` sends one:
        // packed audio — a timestamp tag, then ADTS frames — covering the
        // same six seconds, in pieces that go ahead of the picture's, each
        // waiting in the demuxer until the picture has passed it.
        let config = parallax::codec::adts::AdtsConfig {
            object_type: 2,
            frequency_index: 3,
            channel_configuration: 2,
        };
        let mut packed = parallax::codec::id3::timestamp_tag(1_000 * 90);
        for _ in 0..(6 * 48_000 / 1024) {
            packed.extend_from_slice(&config.header(200).unwrap());
            packed.extend(std::iter::repeat_n(0x11, 200));
        }
        let piece = packed.len().div_ceil(chunks.len());
        let sound: Vec<&[u8]> = packed.chunks(piece).collect();
        let mut both: Vec<(u32, &[u8])> = Vec::new();
        for (n, chunk) in chunks.iter().enumerate() {
            if let Some(sound) = sound.get(n) {
                both.push((1, sound));
            }
            both.push((0, chunk));
        }
        let largest = both.iter().map(|(_, bytes)| bytes.len()).max().unwrap();
        let mut first = [true, true];
        let rendition = buffers(both.len(), largest, |n, data| {
            let (stream, bytes) = both[n];
            data[..bytes.len()].copy_from_slice(bytes);
            let mut metadata = Metadata::new();
            metadata.stream_id = stream;
            if std::mem::take(&mut first[stream as usize]) {
                metadata.set(
                    parallax::elements::streaming::m3u8::DISCONTINUITY_SEQUENCE,
                    0u64,
                );
            }
            (bytes.len(), metadata)
        });

        for (name, stream) in [
            ("TsDemuxElement", stream),
            ("TsDemuxElement (network chunks)", network),
        ] {
            let mut demux = TsDemuxElement::new();
            let measured = steady(name, stream, 20, |chunk| {
                routed(&Demuxer::demux(&mut demux, chunk).unwrap())
            });
            measured.within(super::PAYLOAD_FREE, "");
        }

        // A picture leaves with the sound it let through, so one call
        // routes a dozen frames of two hundred bytes: the list they leave
        // in is a dozen handles long, and against frames that small that is
        // no small share. Held to exactly that.
        let mut demux = TsDemuxElement::new();
        let measured = steady(
            "TsDemuxElement (with an audio rendition)",
            rendition,
            20,
            |chunk| routed(&Demuxer::demux(&mut demux, chunk).unwrap()),
        );
        measured.handles_only();
    }

    /// Raw video in, raw video out, both in arenas: nothing of a frame has
    /// any business on the heap.
    #[test]
    fn video_convert_heap_share() {
        use parallax::converters::PixelFormat;
        use parallax::element::Transform;
        use parallax::elements::transform::VideoConvertElement;

        let mut convert = VideoConvertElement::new()
            .with_input_format(PixelFormat::I420)
            .with_output_format(PixelFormat::Rgba)
            .with_size(WIDTH, HEIGHT);
        let measured = steady("VideoConvertElement", frames(24), 8, |frame| {
            one(convert.transform(frame).unwrap().into_single())
        });
        measured.within(super::PAYLOAD_FREE, "");
    }

    #[cfg(feature = "h264")]
    #[test]
    fn h264_decoder_heap_share() {
        use parallax::element::Transform;
        use parallax::elements::{H264Decoder, H264Encoder, H264EncoderConfig};

        let mut encoder = H264Encoder::new(H264EncoderConfig::new()).unwrap();
        let packets: Vec<Vec<u8>> = frames(40)
            .into_iter()
            .filter_map(|frame| encoder.transform(frame).unwrap().into_single())
            .map(|packet| packet.as_bytes().to_vec())
            .collect();
        let mut decoder = H264Decoder::new().unwrap();
        let measured = steady("H264Decoder", replay(&packets, |_, m| m), 10, |packet| {
            one(decoder.transform(packet).unwrap().into_single())
        });
        measured.within(super::PAYLOAD_FREE, "");
    }

    /// 20 ms buffers of 48 kHz stereo S16: a tone, not silence.
    #[cfg(feature = "opus")]
    fn tone(count: usize) -> Vec<Buffer> {
        const SAMPLES: usize = 960 * 2;
        buffers(count, SAMPLES * 2, |n, data| {
            for i in 0..SAMPLES {
                let sample = (((i / 2 + n * 960) as f32 * 0.05).sin() * 12_000.0) as i16;
                data[i * 2..i * 2 + 2].copy_from_slice(&sample.to_le_bytes());
            }
            (SAMPLES * 2, Metadata::new())
        })
    }

    #[cfg(feature = "opus")]
    #[test]
    fn opus_elements_heap_share() {
        use parallax::element::{Output, Transform};
        use parallax::elements::codec::{
            AudioDecoderElement, AudioEncoderElement, OpusApplication, OpusDecoder, OpusEncoder,
        };

        let element = || {
            let encoder = OpusEncoder::new(48_000, 2, 128_000, OpusApplication::Audio).unwrap();
            AudioEncoderElement::new_s16(encoder, 48_000, 2).unwrap()
        };
        let mut encode = element();
        let encoded = steady("AudioEncoderElement<Opus>", tone(120), 20, |samples| {
            many(encode.transform(samples).unwrap())
        });

        // The same again, unmeasured, for something to decode.
        let mut again = element();
        let mut packets: Vec<Vec<u8>> = Vec::new();
        for samples in tone(120) {
            match again.transform(samples).unwrap() {
                Output::Single(b) => packets.push(b.as_bytes().to_vec()),
                Output::Multiple(bs) => packets.extend(bs.iter().map(|b| b.as_bytes().to_vec())),
                Output::None => {}
            }
        }
        let mut decode = AudioDecoderElement::new(OpusDecoder::new(48_000, 2).unwrap());
        let decoded = steady(
            "AudioDecoderElement<Opus>",
            replay(&packets, |_, m| m),
            20,
            |packet| many(decode.transform(packet).unwrap()),
        );

        // Opus encodes into the slot it is handed. The element used to ask
        // the heap for twelve kilobytes to make a three-hundred-byte packet
        // (39 bytes of heap per byte produced, #381).
        encoded.row(super::PAYLOAD_FREE, "");
        decoded.row(super::PAYLOAD_FREE, "");
        encoded.hold(super::PAYLOAD_FREE);
        decoded.hold(super::PAYLOAD_FREE);
    }

    /// The packets of `units` as `pay` makes them, in buffers of this
    /// harness's own: the payloader's would pin its arena while they wait.
    #[cfg(feature = "rtp")]
    fn packets_of(pay: &mut dyn parallax::element::Transform, units: Vec<Buffer>) -> Vec<Buffer> {
        use parallax::element::Output;

        let mut packets: Vec<(Vec<u8>, Metadata)> = Vec::new();
        for unit in units {
            let out = match pay.transform(unit).unwrap() {
                Output::None => Vec::new(),
                Output::Single(buffer) => vec![buffer],
                Output::Multiple(buffers) => buffers,
            };
            for buffer in out {
                packets.push((buffer.as_bytes().to_vec(), buffer.metadata().clone()));
            }
        }
        let largest = packets.iter().map(|(p, _)| p.len()).max().unwrap();
        let arena = SharedArena::new(largest, packets.len()).unwrap();
        packets
            .into_iter()
            .map(|(packet, metadata)| {
                let mut slot = arena.acquire().unwrap();
                slot.data_mut()[..packet.len()].copy_from_slice(&packet);
                Buffer::new(MemoryHandle::with_len(slot, packet.len()), metadata)
            })
            .collect()
    }

    /// RTP, both ways. A packet is a few header bytes and a run of the
    /// access unit, and a NAL unit is a start code and the runs of some
    /// packets: there is nothing here to build anywhere but in the slot it
    /// leaves in. Through the `rtp` crate every fragment was a `BytesMut` of
    /// its own, around a copy of the input to have a `Bytes` to give it —
    /// 2.5 heap bytes per byte packetized, 5.3 per byte put back together.
    #[cfg(feature = "rtp")]
    #[test]
    fn rtp_h264_heap_share() {
        use parallax::element::Transform;
        use parallax::elements::rtp::{RtpH264Depay, RtpH264Pay};

        let mut pay = RtpH264Pay::new();
        let paid = steady("RtpH264Pay", access_units(100), 30, |unit| {
            many(pay.transform(unit).unwrap())
        });

        let input = packets_of(&mut RtpH264Pay::new(), access_units(100));
        let mut depay = RtpH264Depay::new();
        let warm = input.len() / 3;
        let depaid = steady("RtpH264Depay", input, warm, |packet| {
            one(depay.transform(packet).unwrap().into_single())
        });

        // H.265, whose depacketizer writes into the slot the same way.
        // Its packets are made here: fragmentation units (RFC 7798 §4.4.3)
        // of a slice, in runs of an MTU.
        let units = access_units(100);
        let runs: Vec<(Vec<u8>, Metadata)> = units
            .iter()
            .flat_map(|unit| {
                let body = unit.as_bytes();
                let last = body.len().div_ceil(1200) - 1;
                body.chunks(1200)
                    .enumerate()
                    .map(|(n, run)| {
                        let (start, end) = ((n == 0) as u8, (n == last) as u8);
                        // Payload header: type 49 (FU). FU header: S, E, and
                        // the unit's own type — 1, a trailing picture.
                        let mut packet = vec![49 << 1, 1, start << 7 | end << 6 | 1];
                        packet.extend_from_slice(run);
                        (packet, unit.metadata().clone())
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let input = buffers(runs.len(), 1203, |n, data| {
            data[..runs[n].0.len()].copy_from_slice(&runs[n].0);
            (runs[n].0.len(), runs[n].1.clone())
        });
        drop(units);
        let mut depay = parallax::elements::rtp::RtpH265Depay::new();
        let warm = input.len() / 3;
        let depaid_265 = steady("RtpH265Depay", input, warm, |packet| {
            one(depay.transform(packet).unwrap().into_single())
        });

        paid.handles_only();
        depaid.row(super::PAYLOAD_FREE, "");
        depaid_265.row(super::PAYLOAD_FREE, "");
        depaid.hold(super::PAYLOAD_FREE);
        depaid_265.hold(super::PAYLOAD_FREE);
    }

    // ---- the containers ---------------------------------------------------
    //
    // The fixtures are a second of 64×64 video: a sample is a few hundred
    // bytes, so what a demuxer keeps per sample that is *not* payload — a
    // boxed event, a `SmallVec` spilling — weighs more against it here than
    // it would against real media. A payload copied through the heap still
    // reads as a share of one or more, and that is what these rows are for.

    /// One call of a demuxer that owns its reader.
    #[cfg(any(feature = "mp4-demux", feature = "mkv-demux"))]
    fn produce(demux: &mut impl parallax::element::Demuxer) -> (u64, u64) {
        use parallax::element::DemuxerProduce;
        match demux.produce().unwrap() {
            DemuxerProduce::Routed(out) => routed(&out),
            DemuxerProduce::WouldBlock | DemuxerProduce::Eos => (0, 0),
        }
    }

    #[cfg(feature = "mp4-demux")]
    #[test]
    fn mp4_demux_heap_share() {
        use parallax::elements::demux::{Mp4Demux, Mp4DemuxSource};

        const FILE: &[u8] = include_bytes!("fixtures/tiny_h264_ac3.mp4");
        let demux = Mp4Demux::new(std::io::Cursor::new(FILE.to_vec()), FILE.len() as u64).unwrap();
        let mut source = Mp4DemuxSource::new(demux).with_loop(true);
        let measured = steady_calls("Mp4DemuxSource", 40, 400, || produce(&mut source));
        measured.within(super::PAYLOAD_FREE, "");
    }

    #[cfg(feature = "mkv-demux")]
    #[test]
    fn mkv_demux_heap_share() {
        use parallax::elements::demux::MkvDemux;

        const FILE: &[u8] = include_bytes!("fixtures/tiny_h264_aac.mkv");
        let mut demux = MkvDemux::new(std::io::Cursor::new(FILE.to_vec()))
            .unwrap()
            .with_loop(true);
        let measured = steady_calls("MkvDemux", 40, 400, || produce(&mut demux));
        measured.within(super::PAYLOAD_FREE, "");
    }

    #[cfg(feature = "mp4-demux")]
    #[test]
    fn fmp4_demux_heap_share() {
        use parallax::element::Demuxer;
        use parallax::elements::demux::FMp4Demux;

        const INIT: &[u8] = include_bytes!("fixtures/fmp4/h264/init.mp4");
        const SEGMENTS: [&[u8]; 2] = [
            include_bytes!("fixtures/fmp4/h264/seg0.m4s"),
            include_bytes!("fixtures/fmp4/h264/seg1.m4s"),
        ];
        // The init segment and then the two media segments over and over,
        // cut as a download cuts them: at a segment's start and wherever
        // the network likes after it.
        const PIECE: usize = 1400;
        let mut pieces: Vec<&[u8]> = vec![INIT];
        for lap in 0..40 {
            pieces.extend(SEGMENTS[lap % 2].chunks(PIECE));
        }
        let stream = buffers(pieces.len(), PIECE.max(INIT.len()), |n, data| {
            data[..pieces[n].len()].copy_from_slice(pieces[n]);
            (pieces[n].len(), Metadata::new())
        });

        let mut demux = FMp4Demux::new();
        let measured = steady("FMp4Demux", stream, 30, |piece| {
            routed(&demux.demux(piece).unwrap())
        });
        // A fragment's samples leave as one list of handles, and the list
        // is all that is asked of the heap: a `(PadId, Buffer)` per sample,
        // asked for once at its size. Against this fixture's hundred-byte
        // samples that is five times the payload, so the claim is made
        // exactly rather than by a share: not a byte beyond the list.
        let entry = std::mem::size_of::<(parallax::element::PadId, Buffer)>() as u64;
        measured.row(
            entry as f64 * measured.buffers as f64 / measured.payload as f64,
            "(the handle list)",
        );
        assert!(measured.buffers > 500, "{} samples", measured.buffers);
        assert!(
            measured.heap.bytes <= measured.buffers * entry,
            "FMp4Demux: {} bytes of heap for {} samples — more than the {} their handles take",
            measured.heap.bytes,
            measured.buffers,
            measured.buffers * entry,
        );
    }

    #[cfg(all(feature = "mkv-demux", feature = "audio-aac"))]
    #[test]
    fn aac_decoder_heap_share() {
        use parallax::element::{Demuxer, DemuxerProduce, Transform};
        use parallax::elements::AacDecoder;
        use parallax::elements::codec::AudioDecoderElement;
        use parallax::elements::demux::MkvDemux;

        const FILE: &[u8] = include_bytes!("fixtures/tiny_h264_aac.mkv");
        let mut demux = MkvDemux::new(std::io::Cursor::new(FILE.to_vec())).unwrap();
        let asc = demux
            .audio_track()
            .and_then(|track| track.audio_info.as_ref())
            .and_then(|info| info.codec_private.clone())
            .expect("the fixture's AAC track has its configuration");
        let audio = (0u32..).find(|pad| demux.pad_name(parallax::element::PadId(*pad)) == "audio");
        let audio = parallax::element::PadId(audio.unwrap());

        // The file's access units, three times over: a decoder does not
        // mind hearing the same second again.
        let mut units: Vec<Vec<u8>> = Vec::new();
        while let DemuxerProduce::Routed(out) = demux.produce().unwrap() {
            for (pad, buffer) in &out.0 {
                if *pad == audio {
                    units.push(buffer.as_bytes().to_vec());
                }
            }
        }
        assert!(units.len() > 20, "{} AAC access units", units.len());
        let units: Vec<Vec<u8>> = units
            .iter()
            .cycle()
            .take(units.len() * 3)
            .cloned()
            .collect();

        let mut decode = AudioDecoderElement::new(AacDecoder::from_asc(&asc).unwrap());
        let measured = steady(
            "AudioDecoderElement<Aac>",
            replay(&units, |_, m| m),
            20,
            |unit| many(decode.transform(unit).unwrap()),
        );
        measured.within(super::PAYLOAD_FREE, "");
    }

    /// One audio track's blocks out of an MKV fixture, three times over.
    #[cfg(all(
        feature = "mkv-demux",
        any(feature = "audio-mp3", feature = "audio-flac")
    ))]
    fn mkv_audio_blocks(file: &[u8]) -> (Option<Vec<u8>>, Vec<Vec<u8>>) {
        use parallax::element::{Demuxer, DemuxerProduce};
        use parallax::elements::demux::MkvDemux;

        let mut demux = MkvDemux::new(std::io::Cursor::new(file.to_vec())).unwrap();
        let private = demux
            .audio_track()
            .and_then(|track| track.audio_info.as_ref())
            .and_then(|info| info.codec_private.clone());
        let audio = (0u32..).find(|pad| demux.pad_name(parallax::element::PadId(*pad)) == "audio");
        let audio = parallax::element::PadId(audio.unwrap());
        let mut blocks: Vec<Vec<u8>> = Vec::new();
        while let DemuxerProduce::Routed(out) = demux.produce().unwrap() {
            for (pad, buffer) in &out.0 {
                if *pad == audio {
                    blocks.push(buffer.as_bytes().to_vec());
                }
            }
        }
        assert!(blocks.len() > 20, "{} blocks", blocks.len());
        let n = blocks.len() * 3;
        (private, blocks.iter().cycle().take(n).cloned().collect())
    }

    /// MPEG audio decoded from whole frames, and from the same stream cut
    /// anywhere: the frame a cut leaves behind waits in a carry whose
    /// capacity is kept (#323).
    #[cfg(all(feature = "mkv-demux", feature = "audio-mp3"))]
    #[test]
    fn mp3_decoder_heap_share() {
        use parallax::element::Transform;
        use parallax::elements::Mp3Decoder;
        use parallax::elements::codec::AudioDecoderElement;

        let (_, frames) = mkv_audio_blocks(include_bytes!("fixtures/tiny_mp3.mkv"));
        let mut decode = AudioDecoderElement::new(Mp3Decoder::new());
        let measured = steady(
            "AudioDecoderElement<Mp3>",
            replay(&frames, |_, m| m),
            20,
            |unit| many(decode.transform(unit).unwrap()),
        );
        measured.within(super::PAYLOAD_FREE, "");

        let stream = frames.concat();
        let cut: Vec<Vec<u8>> = stream.chunks(333).map(<[u8]>::to_vec).collect();
        let mut decode = AudioDecoderElement::new(Mp3Decoder::new());
        let measured = steady(
            "AudioDecoderElement<Mp3>, cut",
            replay(&cut, |_, m| m),
            40,
            |unit| many(decode.transform(unit).unwrap()),
        );
        measured.within(super::PAYLOAD_FREE, "");
    }

    #[cfg(all(feature = "mkv-demux", feature = "audio-flac"))]
    #[test]
    fn flac_decoder_heap_share() {
        use parallax::element::Transform;
        use parallax::elements::FlacDecoder;
        use parallax::elements::codec::AudioDecoderElement;

        let (private, frames) = mkv_audio_blocks(include_bytes!("fixtures/tiny_flac.mkv"));
        let decoder = FlacDecoder::from_codec_private(&private.expect("STREAMINFO")).unwrap();
        let mut decode = AudioDecoderElement::new(decoder);
        let measured = steady(
            "AudioDecoderElement<Flac>",
            replay(&frames, |_, m| m),
            20,
            |unit| many(decode.transform(unit).unwrap()),
        );
        measured.within(super::PAYLOAD_FREE, "");
    }

    // ---- sinks that write files ------------------------------------------
    //
    // A sink emits nothing, so its share is of what it was given: heap
    // bytes asked for per byte consumed.

    #[cfg(feature = "mp4-demux")]
    #[test]
    fn mp4_file_sink_heap_share() {
        use parallax::element::{ConsumeContext, Sink};
        use parallax::elements::mux::{Mp4FileSink, Mp4FileSinkConfig};

        let dir = tempfile::tempdir().unwrap();
        let mut sink =
            Mp4FileSink::new(dir.path().join("out.mp4"), Mp4FileSinkConfig::new()).unwrap();
        // The sink takes its size and its timing from the stream (#554, #590).
        let mut units = access_units(150);
        for (n, unit) in units.iter_mut().enumerate() {
            let meta = unit.metadata_mut();
            meta.pts = parallax::clock::ClockTime::from_millis(n as u64 * 40);
            meta.set_coded_video_dims(parallax::format::VideoCodec::H264, 640, 360);
        }
        let measured = steady("Mp4FileSink", units, 30, |unit| {
            let len = unit.len() as u64;
            sink.consume(&ConsumeContext::new(&unit)).unwrap();
            (1, len)
        });
        measured.within(super::PAYLOAD_FREE, "");
    }

    #[test]
    fn hls_sink_heap_share() {
        use parallax::element::{ConsumeContext, Sink};
        use parallax::elements::{HlsConfig, HlsSink};

        let dir = tempfile::tempdir().unwrap();
        let mut sink = HlsSink::new(HlsConfig {
            output_dir: dir.path().to_path_buf(),
            segment_duration: 1.0,
            ..HlsConfig::default()
        })
        .unwrap();
        // Six seconds of it, a keyframe a second: segments are cut and the
        // playlist rewritten inside the measured stretch, as they are in a
        // stream that lasts.
        let measured = steady("HlsSink", access_units(150), 30, |unit| {
            let len = unit.len() as u64;
            sink.consume(&ConsumeContext::new(&unit)).unwrap();
            (1, len)
        });
        measured.within(super::PAYLOAD_FREE, "");
    }

    /// Payloads of `len` bytes, for a sink that hands each to a library.
    ///
    /// What such a sink asks of the heap has two parts: what the library
    /// needs to send anything at all — a request's headers, a frame's — and
    /// whatever of the payload goes with it. The first is the same for a
    /// kilobyte and a megabyte; the second is the copy. So these sinks are
    /// measured at two sizes, and the larger must cost no more than the
    /// smaller.
    #[cfg(any(feature = "http", feature = "websocket"))]
    fn payloads(count: usize, len: usize) -> Vec<Buffer> {
        buffers(count, len, |n, data| {
            for (i, byte) in data.iter_mut().enumerate() {
                *byte = b'a' + ((i + n) % 26) as u8;
            }
            (len, Metadata::new())
        })
    }

    /// The cost of a payload must not follow its size: `large` buffers are
    /// held to what `small` ones cost, with room for the difference in the
    /// digits of a length.
    #[cfg(any(feature = "http", feature = "websocket"))]
    fn same_at_any_size(small: &Measured, large: &Measured) {
        small.row(
            small.share(),
            "(what the library asks per message, whatever its size)",
        );
        large.row(super::PAYLOAD_FREE, "");
        let per = |m: &Measured| m.heap.bytes / m.buffers.max(1);
        assert!(
            per(large) <= per(small) + 256,
            "{}: {} heap bytes per buffer against {} for {}: it grows with the payload",
            large.name,
            per(large),
            per(small),
            small.name
        );
        large.hold(super::PAYLOAD_FREE);
    }

    /// `HttpSink` against a server that reads what it is sent and answers
    /// 200. The server is on a thread of its own, which this allocator
    /// does not count; the client — `reqwest`, and the connection it
    /// drives — runs on this one, so what is counted is everything our side
    /// of the socket does to post a buffer.
    #[cfg(feature = "http")]
    #[test]
    fn http_sink_heap_share() {
        use parallax::element::{AsyncSink, ConsumeContext};
        use parallax::elements::{HttpMethod, HttpSink};
        use std::io::{Read, Write};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/upload", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { return };
                std::thread::spawn(move || {
                    let mut seen = Vec::new();
                    let mut chunk = [0u8; 64 * 1024];
                    loop {
                        // One request: its head, then as many bytes as the
                        // head says the body has.
                        let head = loop {
                            if let Some(at) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
                                break at + 4;
                            }
                            match stream.read(&mut chunk) {
                                Ok(n) if n > 0 => seen.extend_from_slice(&chunk[..n]),
                                _ => return,
                            }
                        };
                        let text = String::from_utf8_lossy(&seen[..head]).to_ascii_lowercase();
                        let body: usize = text
                            .lines()
                            .find_map(|line| line.strip_prefix("content-length:"))
                            .map(|n| n.trim().parse().unwrap())
                            .unwrap_or(0);
                        while seen.len() < head + body {
                            match stream.read(&mut chunk) {
                                Ok(n) if n > 0 => seen.extend_from_slice(&chunk[..n]),
                                _ => return,
                            }
                        }
                        seen.drain(..head + body);
                        if stream
                            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
                            .is_err()
                        {
                            return;
                        }
                    }
                });
            }
        });

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut sink = HttpSink::new(url.as_str(), HttpMethod::Post).unwrap();
        let mut post = |name, len| {
            steady(name, payloads(60, len), 20, |unit| {
                let len = unit.len() as u64;
                runtime
                    .block_on(sink.consume(&ConsumeContext::new(&unit)))
                    .unwrap();
                (1, len)
            })
        };
        let small = post("HttpSink (8 kB)", 8 * 1024);
        let large = post("HttpSink (512 kB)", 512 * 1024);
        same_at_any_size(&small, &large);
    }

    /// `WebSocketSink` against a server that reads every message. The
    /// socket write is on tokio's blocking pool — another thread, not
    /// counted — so what is counted is what the element does to have a
    /// message to send: it used to be a copy of the payload.
    #[cfg(feature = "websocket")]
    #[test]
    fn websocket_sink_heap_share() {
        use parallax::element::{AsyncSink, ConsumeContext};
        use parallax::elements::WebSocketSink;

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("ws://{}/", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { return };
                std::thread::spawn(move || {
                    let Ok(mut socket) = tungstenite::accept(stream) else {
                        return;
                    };
                    while socket.read().is_ok() {}
                });
            }
        });

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut sink = WebSocketSink::new(url.as_str()).unwrap();
        let mut send = |name, len| {
            steady(name, payloads(60, len), 20, |unit| {
                let len = unit.len() as u64;
                runtime
                    .block_on(sink.consume(&ConsumeContext::new(&unit)))
                    .unwrap();
                (1, len)
            })
        };
        let small = send("WebSocketSink (8 kB)", 8 * 1024);
        let large = send("WebSocketSink (512 kB)", 512 * 1024);
        same_at_any_size(&small, &large);
    }

    /// `PipeWireSink` playing into a PipeWire sink (#702): the whole
    /// per-buffer path on this thread — `consume`, the gap fill, `enqueue`,
    /// the push into the ring under its lock, the wait for room. The ring is
    /// reserved when the stream is configured (#605), so in steady state a
    /// buffer costs the one copy into it and nothing from the heap. Each
    /// buffer used to be copied into a `Vec` of its own size, and each gap
    /// into a `Vec` of silence: a share of 1 or more. The unit test beside
    /// the ring (`a_stream_plays_through_the_ring_it_started_with`) holds the
    /// ring alone, and would pass an allocation next to it.
    ///
    /// The process callback runs on PipeWire's thread, which this allocator
    /// does not count; the records it reads are reserved with the ring, and
    /// a unit test holds that (`a_reported_delay_does_not_size_the_ring`).
    ///
    /// Needs a PipeWire daemon and a sink it may play to, named by
    /// `PARALLAX_PIPEWIRE_SINK`: a null sink, never a speaker, made as
    /// `tests/pipewire_clock_tests.rs` says. CI's `libcamera` job runs it
    /// against a daemon and a null sink of its own (#766); asked for with
    /// `--ignored` and no variable, it fails saying so. A stream that stops
    /// playing fails it too, not a run that waits for ever: the warm-up and
    /// the measured stretch each have a deadline (#767).
    ///
    /// ```text
    /// PARALLAX_PIPEWIRE_SINK=parallax-smoke cargo test --features pipewire \
    ///   --test media_alloc_tests pipewire_sink_heap_share -- --ignored --nocapture
    /// ```
    #[cfg(feature = "pipewire")]
    #[test]
    #[ignore = "needs PARALLAX_PIPEWIRE_SINK: a PipeWire sink to play to"]
    fn pipewire_sink_heap_share() {
        use parallax::element::{AsyncSink, ConsumeContext};
        use parallax::elements::PipeWireSink;
        use parallax::event::{Event, SegmentEvent};
        use parallax::format::{AudioFormat, MediaFormat, SampleFormat};
        use parallax::pipeline::EndReason;
        use std::io::Write;
        use std::sync::mpsc::{self, RecvTimeoutError};
        use std::time::Duration;

        // 40 ms of 48 kHz stereo F32 a buffer, the spacing `buffers` stamps.
        // Every fifth is 10 ms of it, so the next one starts 30 ms after it
        // ends: a gap longer than a quantum, which the sink fills with
        // silence.
        const FRAME: usize = 2 * 4;
        const FULL: usize = 1_920 * FRAME;
        const SHORT: usize = 480 * FRAME;
        // The first configures the stream; past a few more the queue is at
        // its limit, and every buffer waits for the device to take one.
        const WARM: usize = 20;
        // The 60 measured buffers play for 2.4 s; this is the time they and
        // the queue ahead of them get before the run is called stalled.
        const MEASURED_WITHIN: Duration = Duration::from_secs(20);

        let target = std::env::var("PARALLAX_PIPEWIRE_SINK")
            .ok()
            .filter(|name| !name.is_empty())
            .expect("PARALLAX_PIPEWIRE_SINK must name a sink to play to (a null sink)");
        let format = MediaFormat::AudioRaw(AudioFormat::new(48_000, 2, SampleFormat::F32Le));
        let input = buffers(80, FULL, |n, data| {
            // Silence, in case the sink is not the null one it should be.
            data.fill(0);
            let mut metadata = Metadata::new();
            metadata.format = Some(format.clone());
            (if n % 5 == 4 { SHORT } else { FULL }, metadata)
        });

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut sink = PipeWireSink::audio(Some(&target)).expect("the PipeWire daemon");
        // A Time segment, so the buffers have a running time and a gap is
        // one.
        sink.handle_downstream_event(Event::Segment(SegmentEvent::new_time(
            ClockTime::ZERO,
            None,
        )));

        // Under a deadline: a stream that is not linked takes nothing, and
        // the sink would wait for room for ever.
        let mut input = input.into_iter();
        let warm: Vec<Buffer> = input.by_ref().take(WARM).collect();
        runtime.block_on(async {
            tokio::time::timeout(Duration::from_secs(10), async {
                for unit in &warm {
                    sink.consume(&ConsumeContext::new(unit)).await.unwrap();
                }
            })
            .await
            .expect("the warm-up played within 10 s: is the stream linked to the sink?");
        });
        drop(warm);

        // The measured stretch is under a deadline too, for the same reason:
        // a stream that stops playing after the warm-up would leave the sink
        // waiting for room for ever (#767). Not a timeout around each
        // buffer, which would put a timer of its own in the path measured:
        // a watchdog on another thread, which the counter does not see, and
        // made here, outside the stretch. A stall ends the process, so it
        // writes to stderr itself, past the harness's capture of `eprintln!`,
        // which the exit would lose.
        let (finished, watched) = mpsc::channel::<()>();
        let watchdog = std::thread::spawn(move || {
            if watched.recv_timeout(MEASURED_WITHIN) == Err(RecvTimeoutError::Timeout) {
                let _ = writeln!(
                    std::io::stderr(),
                    "pipewire_sink_heap_share: the measured stretch did not finish within \
                     {MEASURED_WITHIN:?}: playback stalled after the warm-up (is the sink \
                     suspended, or the stream unlinked?)"
                );
                std::process::exit(1);
            }
        });
        let measured = steady("PipeWireSink (40 ms of F32)", input.collect(), 0, |unit| {
            let len = unit.len() as u64;
            runtime
                .block_on(sink.consume(&ConsumeContext::new(&unit)))
                .unwrap();
            (1, len)
        });
        // Drop what is queued rather than wait for it to play.
        runtime.block_on(sink.finish(EndReason::Aborted)).unwrap();
        drop(finished);
        watchdog.join().unwrap();
        measured.within(super::PAYLOAD_FREE, "");
    }
}
