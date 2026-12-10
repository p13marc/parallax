//! Hot-path dispatch (#175): the sync `*_inline` call or the boxed async one.
//!
//! An element whose adapter wraps a sync author trait declares
//! `dispatches_inline()`, and the task calls the `*_inline` form — same
//! body, no boxed future, zero allocations. Genuinely async elements take
//! the erased `async` path, whose future dynosaur boxes per call. Each task
//! samples the flag once, before its loop.
//!
//! These helpers are plain `async fn`s so `guard`'s catch_unwind wraps the
//! inline body exactly like the async one — a panic inside either surfaces
//! as `Error::Panic` naming the element. Nothing here crosses the RT bridge:
//! that is `rt_scheduler.rs` and `rt_bridge.rs`.

use super::*;

pub(super) async fn hybrid_process(
    mut element: &mut DynAsyncElement<'static>,
    inline: bool,
    input: Option<Buffer>,
) -> Result<Option<Buffer>> {
    if inline {
        element.process_inline(input)
    } else {
        element.process(input).await
    }
}

/// One muxer input, on the pad its link resolved to; `None` is the pad-less
/// path for a muxer that declared no pads.
pub(super) async fn hybrid_process_mux(
    mut element: &mut DynAsyncElement<'static>,
    inline: bool,
    pad: Option<usize>,
    input: Buffer,
) -> Result<Option<Buffer>> {
    match (pad, inline) {
        (Some(pad), true) => element.process_mux_inline(pad, input),
        (Some(pad), false) => element.process_mux(pad, input).await,
        (None, _) => hybrid_process(element, inline, Some(input)).await,
    }
}

pub(super) async fn hybrid_process_source(
    mut element: &mut DynAsyncElement<'static>,
    inline: bool,
) -> Result<crate::element::SourceResult> {
    if inline {
        element.process_source_inline()
    } else {
        element.process_source().await
    }
}

pub(super) async fn hybrid_process_demux(
    mut element: &mut DynAsyncElement<'static>,
    inline: bool,
    input: Option<Buffer>,
) -> Result<crate::element::DemuxResult> {
    if inline {
        element.process_demux_inline(input)
    } else {
        element.process_demux(input).await
    }
}
