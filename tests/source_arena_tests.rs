//! A source given an arena can produce more buffers than the arena has slots.
//!
//! `SourceAdapter::with_arena` (what `Pipeline::add_source_with_arena` builds)
//! took a slot with `SharedArena::acquire`, and `acquire` only hands out slots
//! that are *free*. A slot a consumer has dropped is merely *released* — it
//! sits in the arena's release queue until the owner calls `reclaim`, and the
//! adapter never did. So the source produced exactly `slot_count` buffers and
//! then saw an exhausted arena forever: a `WouldBlock` loop for a source that
//! checks `ctx.has_buffer()`, a panic in `ctx.output()` for one that does not.
//!
//! Every in-tree user either produced fewer buffers than it had slots or
//! brought its own memory (`OwnBuffer`), so nothing ran long enough to see it.

use std::time::Duration;

use parallax::element::{ProduceContext, ProduceResult, Source};
use parallax::elements::NullSink;
use parallax::error::Result;
use parallax::memory::SharedArena;
use parallax::pipeline::{Executor, Pipeline};

const LIMIT: Duration = Duration::from_secs(10);

/// Writes into the buffer the context hands it, the documented way.
struct ContextSource {
    produced: u64,
    count: u64,
}

impl Source for ContextSource {
    fn produce(&mut self, ctx: &mut ProduceContext) -> Result<ProduceResult> {
        if self.produced >= self.count {
            return Ok(ProduceResult::Eos);
        }
        if !ctx.has_buffer() {
            return Ok(ProduceResult::WouldBlock);
        }
        ctx.output()[..8].copy_from_slice(&self.produced.to_le_bytes());
        self.produced += 1;
        Ok(ProduceResult::Produced(8))
    }
}

/// 500 buffers through a 4-slot arena.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_source_outlives_its_arena_slot_count() {
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source_with_arena(
        "src",
        ContextSource {
            produced: 0,
            count: 500,
        },
        SharedArena::new(64, 4).unwrap(),
    );
    let sink = pipeline.add_sink("sink", NullSink::new());
    pipeline.link(src, sink).unwrap();

    let handle = Executor::new().start(&mut pipeline).unwrap();
    tokio::time::timeout(LIMIT, handle.wait())
        .await
        .expect("the source must not starve once its slots have been used once")
        .expect("a clean EOS");
}
