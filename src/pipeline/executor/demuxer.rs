//! The demuxer task: one input (or none), routed outputs, pads that appear.

use super::*;

#[allow(clippy::too_many_arguments)]
/// Deliver one routed demuxer buffer to its pad's links — and only those.
///
/// This is the #76 fix: buffers used to be broadcast to *every* pad, so a
/// two-branch A/V demuxer sent audio down the video branch and vice versa.
/// A buffer routed to a pad with no links is dropped (rate-limited warn); an
/// empty pad name is the legacy escape hatch and broadcasts to all pads.
pub(super) async fn route_demux_buffer(
    name: &str,
    pad: &str,
    buffer: Buffer,
    epoch: u64,
    outputs_by_pad: &HashMap<String, Vec<OutputBranch>>,
    tracers: &TracerRegistry,
    unrouted: &mut u64,
    segment_pads: &mut HashSet<String>,
    node_origin: &mut Option<SegmentEvent>,
    reanchor: Option<&PadReanchor>,
    stream_origin: Option<i64>,
    src_pad: &crate::pipeline::probe::PadRef,
    probes: &ProbeRegistry,
) -> (Option<SegmentEvent>, bool) {
    let mut anchored = None;
    // #191: whether the routed pad still has a live receiver. The source
    // task has always stopped on all-receivers-gone; demuxer nodes used to
    // discard this and read the whole file into closed channels.
    let mut connected = true;
    match outputs_by_pad.get(pad) {
        Some(branches) => {
            // Lazy initial segment, anchored once for the whole node and
            // emitted to each pad as it first produces (#165, #265). Pads
            // used to anchor independently, which erased the offset between
            // the streams — see `anchor_segment_for`.
            if segment_pads.insert(pad.to_string()) {
                let seg = node_origin
                    .get_or_insert_with(|| anchor_segment_for(&buffer, reanchor, stream_origin))
                    .clone();
                emit_event(branches, src_pad, probes, Event::Segment(seg.clone())).await;
                anchored = Some(seg);
            }
            connected = broadcast(branches, buffer, epoch, tracers).await;
        }
        None if pad.is_empty() => {
            // Legacy broadcast pad: one shared segment for every branch.
            if segment_pads.insert(String::new()) {
                let seg = node_origin
                    .get_or_insert_with(|| anchor_segment_for(&buffer, reanchor, stream_origin))
                    .clone();
                for branches in outputs_by_pad.values() {
                    emit_event(branches, src_pad, probes, Event::Segment(seg.clone())).await;
                }
                anchored = Some(seg);
            }
            connected = false;
            for branches in outputs_by_pad.values() {
                connected |= broadcast(branches, buffer.clone(), epoch, tracers).await;
            }
            connected |= outputs_by_pad.is_empty();
        }
        None => {
            tracers.notify_drop(name);
            *unrouted += 1;
            if is_power_of_ten(*unrouted) {
                tracing::warn!(
                    "demuxer '{name}': no links on pad '{pad}', dropping its buffers \
                     ({unrouted} so far) — link it with link_pads(demux, \"{pad}\", ..)"
                );
            }
        }
    }
    (anchored, connected)
}

/// Emit a downstream event a demuxer staged for itself (`with_loop`'s silent
/// rewind, #265) on every pad, before the buffers of the call that staged it.
///
/// A Time `Segment` is completed here rather than by the element: the running
/// time already consumed under the outgoing segment lives in the node's
/// [`SegmentTracker`], not in the demuxer, and it is what keeps running time
/// monotonic across the rewind. A demuxer stages `base = 0` and gets the
/// accumulated base filled in — the same rule a non-flushing seek's successor
/// segment follows.
pub(super) async fn emit_staged_downstream(
    event: Event,
    outputs_by_pad: &HashMap<String, Vec<OutputBranch>>,
    src_pad: &crate::pipeline::probe::PadRef,
    probes: &ProbeRegistry,
    tracker: &mut SegmentTracker,
    segment_pads: &mut HashSet<String>,
) {
    let event = match event {
        Event::Segment(mut seg) if seg.format == crate::event::SegmentFormat::Time => {
            if seg.base == 0 {
                seg.base = tracker.accumulated_base();
            }
            Event::Segment(seg)
        }
        other => other,
    };
    // The src-pad probe sees it once, not once per pad — it is one event —
    // and before the bookkeeping, so a probe that drops it does not leave
    // the tracker believing a segment went out that never did.
    match probes.invoke_event(src_pad, &event, true) {
        ProbeReturn::Drop | ProbeReturn::Handled => return,
        _ => {}
    }
    if let Event::Segment(seg) = &event {
        tracker.installed(seg);
        // The segment covers every pad, so no pad may re-anchor on its own
        // afterwards.
        segment_pads.extend(outputs_by_pad.keys().cloned());
    }
    // Every pad at once, for the reason `broadcast_control` fans out that
    // way: a pad whose link is full must not hold up the pad next to it —
    // the one that would drain it.
    futures::future::join_all(
        outputs_by_pad
            .values()
            .map(|branches| broadcast_event(branches, &event)),
    )
    .await;
}

/// [`emit_staged_downstream`] for a **fed** demuxer (#343).
///
/// A fed demuxer stages a segment when its input's timeline breaks under it —
/// an HLS discontinuity, a spliced file, a clock that jumps. It is the same
/// hand-off as `with_loop`'s rewind, with two things only this branch has:
///
/// - `pad_reanchor`, the shape a translated seek left on the output timeline.
///   Its *rate* is sticky by design (see [`PadReanchor`]) and survives the
///   break; its `stop` does not — a stop is a position on the old timeline.
/// - `tracker_needs_install`, which says the next pad to anchor should install
///   the node's tracker segment. The staged segment just did, for every pad.
///
/// Called after `process_demux` and **before that call's buffers are routed**,
/// which is the contract the element orders its output around.
#[allow(clippy::too_many_arguments)]
pub(super) async fn emit_staged_downstream_fed(
    mut element: &mut DynAsyncElement<'static>,
    outputs_by_pad: &HashMap<String, Vec<OutputBranch>>,
    src_pad: &crate::pipeline::probe::PadRef,
    probes: &ProbeRegistry,
    tracker: &mut SegmentTracker,
    segment_pads: &mut HashSet<String>,
    pad_reanchor: Option<&PadReanchor>,
    tracker_needs_install: &mut bool,
    stream_mapped: bool,
) {
    let Some(event) = element.take_downstream_event() else {
        return;
    };
    let event = match event {
        Event::Segment(seg) if seg.format == crate::event::SegmentFormat::Time => {
            *tracker_needs_install = false;
            // #346: where the node's position is the content's and not the
            // timestamps', a break in the timestamps is not a break in the
            // content. The new timeline takes up where the old one stopped.
            let seg = match tracker.stream_position() {
                Some(position) if stream_mapped => seg.with_stream_time(position),
                _ => seg,
            };
            Event::Segment(match pad_reanchor {
                Some(r) => seg.with_rate(r.rate),
                None => seg,
            })
        }
        other => other,
    };
    emit_staged_downstream(
        event,
        outputs_by_pad,
        src_pad,
        probes,
        tracker,
        segment_pads,
    )
    .await;
}

#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_demuxer_task(
    name: String,
    node_id: NodeId,
    mut element: Box<DynAsyncElement<'static>>,
    inputs: Vec<InputBranch>,
    outputs_by_pad: HashMap<String, Vec<OutputBranch>>,
    events: EventSender,
    probe_registry: ProbeRegistry,
    tracers: TracerRegistry,
    stop: Arc<AtomicBool>,
    mut upstream: Option<UpstreamHop>,
    own_epoch: Arc<AtomicU64>,
    pause_rx: watch::Receiver<bool>,
    bus: BusHandle,
    warn_unhandled_seek: bool,
    share: TaskGuard,
) -> JoinHandle<Result<()>> {
    tokio::spawn(reporting(share, async move {
        let inline_dispatch = element.dispatches_inline();
        tracing::debug!("demuxer '{}' started", name);
        events.send_node_started(&name);

        let sink_pad = crate::pipeline::probe::PadRef::sink(node_id);
        let src_pad = crate::pipeline::probe::PadRef::src(node_id);
        let mut count: u64 = 0;
        let mut unrouted: u64 = 0;
        // Control events (seek) broadcast their flush sequence to every pad.
        let all_branches: Vec<OutputBranch> = outputs_by_pad.values().flatten().cloned().collect();

        // #165: this node OWNS its pads' StreamStart/Segment — eager
        // per-pad StreamStart now, the node's one lazy Segment at each pad's
        // first
        // buffer. Upstream StreamStart/Segment (a fed demuxer's byte-domain
        // input) is offered to the element and swallowed below.
        for (pad, branches) in &outputs_by_pad {
            emit_event(
                branches,
                &src_pad,
                &probe_registry,
                Event::StreamStart(StreamStartEvent::new(format!("{name}/{pad}"))),
            )
            .await;
        }
        let mut segment_pads: HashSet<String> = HashSet::new();
        // One Time segment for the node, emitted to each pad as it first
        // produces (#265): streams demuxed from one container share a
        // timeline, so they must share an origin or the offset between them
        // is lost. Cleared wherever `segment_pads` is.
        let mut node_origin: Option<SegmentEvent> = None;
        // #191: pads whose every receiver is gone. When all linked pads are
        // dead there is nobody left to feed — stop instead of reading the
        // whole stream into closed channels.
        let mut dead_pads: HashSet<String> = HashSet::new();
        // #165: source-style demuxers accumulate non-flushing-seek base like
        // sources. One tracker for the node (max PTS across pads -- the seek
        // segment is broadcast to all pads anyway); ~one frame of A/V skew
        // in base is a documented approximation.
        let mut segment_tracker = SegmentTracker::default();
        // Fed branch only (#165): the translated seek's segment shape for
        // pad re-anchors, and whether the next pad anchor should (re)install
        // into the tracker — true at start and after every un-anchor, so
        // "one node, one base" survives re-anchor cycles.
        let mut pad_reanchor: Option<PadReanchor> = None;
        let mut tracker_needs_install = true;
        let mut segment_seek: Option<ActiveSegmentSeek> = None;
        let mut last_seek_epoch: u64 = 0;
        // #163 phase B: set when this element converts a seek into another
        // format and forwards it upstream; cleared when the completion is
        // reported in the format the application asked in.
        let mut pending_translation: Option<PendingTranslation> = None;
        // #346: where in the content the input resumes, when the source
        // says — its last Time segment's start. `None` behind a source that
        // counts in bytes, where the timestamps are all the position there
        // is. See `stream_anchor`.
        let mut stream_origin: Option<i64> = None;

        if let Some(mut rx) = inputs.into_iter().next() {
            // Same input-epoch rule as spawn_transform_task: outputs carry the
            // epoch of the input they came from.
            let mut in_epoch: u64 = 0;
            let (mut up_rx, up_parents, up_marker) = match upstream {
                Some(hop) => (Some(hop.rx), hop.parents, hop.marker),
                None => (None, Vec::new(), None),
            };
            // #391: what reopened a stream that had ended, to go round again.
            let mut replay: Option<Message> = None;
            loop {
                // Upstream events from downstream take priority (#163):
                // handle or forward them between data messages.
                let data = if let Some(msg) = replay.take() {
                    Some(msg)
                } else if up_rx.is_some() {
                    // `biased` polls the inbox first so control outruns queued
                    // data; both receives are cancel-safe, so the losing
                    // branch simply resumes next iteration.
                    let incoming = {
                        let rx_up = up_rx.as_mut().expect("checked above");
                        tokio::select! {
                            biased;
                            ev = rx_up.recv() => Incoming::Upstream(ev),
                            msg = rx.recv() => Incoming::Data(msg),
                        }
                    };
                    match incoming {
                        Incoming::Upstream(Some(event)) => {
                            let _ = handle_upstream_hop(
                                &name,
                                &mut element,
                                &event,
                                &all_branches,
                                &src_pad,
                                &probe_registry,
                                &own_epoch,
                                &bus,
                                &up_parents,
                                up_marker.as_ref(),
                                &mut last_seek_epoch,
                                warn_unhandled_seek,
                                &mut pending_translation,
                                Some(&mut segment_tracker),
                            )
                            .await;
                            continue;
                        }
                        Incoming::Upstream(None) => {
                            // Inbox closed (handle dropped): stop selecting.
                            up_rx = None;
                            continue;
                        }
                        Incoming::Data(msg) => msg,
                    }
                } else {
                    rx.recv().await
                };
                match data {
                    Some(Message::Buffer(buffer, epoch)) => {
                        count += 1;

                        // Pre-seek data — shed at receive speed (#157).
                        if rx.is_stale(epoch, &own_epoch) {
                            tracers.notify_drop(&name);
                            continue;
                        }
                        // Outputs must stamp >= our own cell: a mid-graph
                        // seek handler (Queue2) bumps it while upstream
                        // never does (#163 phase C).
                        in_epoch = epoch.max(own_epoch.load(Ordering::Acquire));

                        // #346: the source's Time segment places the
                        // *content* only when its buffers place nothing —
                        // `HlsSrc`'s bytes are unstamped, and its segment is
                        // all it says about where they are. A source that
                        // stamps its buffers (a transport stream off a
                        // socket, stamped at arrival) has a Time segment
                        // too, and that one is about its own stamps: no
                        // position in any content, and nothing to map onto.
                        if buffer.metadata().pts != ClockTime::NONE {
                            stream_origin = None;
                        }

                        match probe_registry.invoke_buffer(&sink_pad, &buffer) {
                            ProbeReturn::Drop | ProbeReturn::Handled => continue,
                            _ => {}
                        }

                        // Same ordering rule as spawn_transform_task: the
                        // processed notification must land before the
                        // broadcast, or downstream back-pressure is billed as
                        // demux time.
                        tracers.notify_buffer(&name, &buffer);
                        let result = guard(
                            &name,
                            hybrid_process_demux(&mut element, inline_dispatch, Some(buffer)),
                        )
                        .await;
                        tracers.notify_buffer_processed(&name);

                        // ACCURATE refinement (#173): the element saw the
                        // first post-flush PTS inside `process_demux` and may
                        // have staged a corrected seek. Collect it BEFORE the
                        // routing loop — a pending correction means this
                        // batch is the mis-landed round, whose SeekDone must
                        // be held (the next round re-arms the same
                        // `pending_translation`).
                        let refining = match element.take_upstream_event() {
                            Some(event) if !up_parents.is_empty() => {
                                tracing::debug!(
                                    "demuxer '{}': forwarding refined {} upstream",
                                    name,
                                    event.name()
                                );
                                // In the ledger before it leaves (#391): the
                                // round is a seek no sink sent, and a sink
                                // holding its end must know a flush may
                                // still come of it.
                                if let (Some(marker), Event::Seek(seek)) =
                                    (up_marker.as_ref(), &event)
                                    && seek.flags.contains(crate::event::SeekFlags::FLUSH)
                                {
                                    marker.record(seek.epoch(), Did::Forwarded(seek.epoch()));
                                }
                                forward_to_parents(&up_parents, &event, &bus);
                                true
                            }
                            Some(event) => {
                                bus.post_warning(
                                    format!(
                                        "'{name}' staged an upstream {} but has no \
                                         upstream peer — dropped",
                                        event.name()
                                    ),
                                    None,
                                );
                                false
                            }
                            None => false,
                        };

                        // #343: the element crossed a discontinuity and
                        // staged the segment that re-anchors its pads on the
                        // new timeline. Ahead of this call's buffers — they
                        // are the new timeline's first.
                        emit_staged_downstream_fed(
                            &mut element,
                            &outputs_by_pad,
                            &src_pad,
                            &probe_registry,
                            &mut segment_tracker,
                            &mut segment_pads,
                            pad_reanchor.as_ref(),
                            &mut tracker_needs_install,
                            stream_origin.is_some(),
                        )
                        .await;

                        match result {
                            Ok(DemuxResult::Routed(routed)) => {
                                for (pad, out) in routed {
                                    match probe_registry.invoke_buffer(&src_pad, &out) {
                                        ProbeReturn::Drop | ProbeReturn::Handled => continue,
                                        _ => {}
                                    }
                                    let pts = out.metadata().pts;
                                    let (anchored, connected) = route_demux_buffer(
                                        &name,
                                        &pad,
                                        out,
                                        in_epoch,
                                        &outputs_by_pad,
                                        &tracers,
                                        &mut unrouted,
                                        &mut segment_pads,
                                        &mut node_origin,
                                        pad_reanchor.as_ref(),
                                        stream_origin,
                                        &src_pad,
                                        &probe_registry,
                                    )
                                    .await;
                                    if !connected {
                                        dead_pads.insert(pad.clone());
                                    }
                                    // Same "one node, one base" rule as the
                                    // source-style branch: the first pad
                                    // anchoring after an un-anchor installs
                                    // the node's tracker segment (#165).
                                    if let Some(seg) = &anchored
                                        && tracker_needs_install
                                    {
                                        segment_tracker.installed(seg);
                                        tracker_needs_install = false;
                                    }
                                    segment_tracker.observe(pts);
                                    // #163 phase B: a seek this demuxer
                                    // translated completes here, not at the
                                    // source. The source answered in BYTES,
                                    // which is not the question the
                                    // application asked; the first post-flush
                                    // buffer's PTS is the honest landing in
                                    // the format it did ask in. A seek still
                                    // being refined does not complete (#173).
                                    // Not before the seek's own flush has
                                    // come down either: a buffer that
                                    // anchors ahead of it is the timeline
                                    // being left.
                                    if anchored.is_some()
                                        && !refining
                                        && pending_translation
                                            .as_ref()
                                            .is_some_and(PendingTranslation::answered)
                                        && let Some(pt) = pending_translation.take()
                                        && pt.announce
                                    {
                                        bus.post(crate::pipeline::bus::MessageKind::SeekDone {
                                            seqnum: pt.seqnum,
                                            source: name.clone(),
                                            format: pt.format,
                                            position: pts.to_option().map(|p| p.nanos()),
                                        });
                                    }
                                }
                            }
                            // Input-driven demuxers do not signal these; treat
                            // them as "nothing to emit" rather than inventing
                            // an early end of stream.
                            Ok(DemuxResult::WouldBlock | DemuxResult::Eos) => {}
                            // #191: cooperative shutdown, not a failure.
                            Err(Error::Shutdown) => {
                                tracing::info!("demuxer '{name}': element requested shutdown");
                                for branches in outputs_by_pad.values() {
                                    broadcast_eos(branches).await;
                                }
                                return Ok(());
                            }
                            Err(e) => {
                                events.send_error(e.to_string(), Some(name.clone()));
                                // Used to return without telling any of the
                                // output pads, so every branch below hung.
                                let err = StreamError::new(&name, e.to_string());
                                for branches in outputs_by_pad.values() {
                                    broadcast_error(branches, &err).await;
                                }
                                return Err(e);
                            }
                        }
                        // #191: every linked pad lost its receivers — stop
                        // feeding closed channels. Exiting drops our input
                        // rx, which is what lets the producer above stop.
                        if !dead_pads.is_empty()
                            && outputs_by_pad.keys().all(|p| dead_pads.contains(p))
                        {
                            tracing::info!(
                                "demuxer '{name}': all downstream receivers gone, stopping"
                            );
                            return Ok(());
                        }
                    }
                    Some(Message::Event(event)) => {
                        match probe_registry.invoke_event(&sink_pad, &event, true) {
                            ProbeReturn::Drop | ProbeReturn::Handled => continue,
                            _ => {}
                        }
                        if let Event::FlushStart = &event {
                            // Discard buffered state; stale inputs ahead of
                            // this event were already epoch-dropped.
                            if let Err(e) = guard(&name, element.flush_demux()).await {
                                tracing::warn!("flush error in '{}': {}", name, e);
                            }
                        }
                        // #165: an in-band Segment from upstream marks the
                        // exact boundary where the input timeline changed.
                        // While a translated seek is pending, that boundary
                        // is where the pads re-anchor with the original
                        // seek's shape — rate, stop, and (for a NON-flushing
                        // seek, whose only boundary marker this is: no
                        // FlushStop ever comes back) the base accumulated
                        // through the queued drain, taken here so running
                        // time stays monotonic across the FIFO boundary.
                        if let Event::Segment(seg) = &event {
                            stream_origin = (seg.format == crate::event::SegmentFormat::Time)
                                .then_some(seg.start.max(0));
                        }
                        // A translation is pending until the source answers
                        // it — and a segment in some other format is not the
                        // answer. A demuxer that does not yet know what its
                        // source counts in passes a TIME seek on as it is
                        // (#346); behind a byte source nobody takes it, and
                        // the next segment down is the stream's own opening
                        // one. Re-anchoring the pads around the target of a
                        // seek that never happened would clip the head off
                        // the stream.
                        if let Event::Segment(seg) = &event
                            && pending_translation
                                .as_ref()
                                .is_some_and(|pt| pt.forwarded != seg.format)
                        {
                            pending_translation = None;
                        }
                        if let Event::FlushStop(stop) = &event
                            && let Some(pt) = &mut pending_translation
                            && stop.epoch >= pt.epoch
                        {
                            pt.flushed = true;
                        }
                        if let Event::Segment(_) = &event
                            && let Some(pt) = &pending_translation
                            && pt.answered()
                        {
                            pad_reanchor = Some(PadReanchor {
                                rate: pt.rate,
                                base: if pt.flushing {
                                    0
                                } else {
                                    segment_tracker.accumulated_base()
                                },
                                stop: pt.stop.map(ClockTime::from_nanos),
                                start: pt.target.map(ClockTime::from_nanos),
                            });
                            segment_pads.clear();
                            node_origin = None;
                            tracker_needs_install = true;
                        }
                        // Events go to every output pad, like EOS does.
                        if let Some(fwd) = element.handle_downstream_event(event) {
                            match &fwd {
                                // This node owns its pads' stream identity:
                                // the input-side StreamStart/Segment describe
                                // the upstream (byte) domain, and forwarding
                                // them would mislabel the elementary streams.
                                // The element saw them above — that is the
                                // hook a TIME→BYTES-translating demuxer will
                                // use (#163 phase B). Swallowed before the
                                // src-pad probes: they never reach the wire.
                                Event::StreamStart(_) | Event::Segment(_) => {
                                    tracing::debug!(
                                        "demuxer '{name}': swallowing upstream {}",
                                        fwd.name()
                                    );
                                    continue;
                                }
                                // After an upstream flush (e.g. a byte seek on
                                // the source below a fed demuxer), the node
                                // re-anchors with a fresh Time segment — one
                                // origin, told to each pad as it produces
                                // (#265).
                                Event::FlushStop(_) => {
                                    segment_pads.clear();
                                    node_origin = None;
                                    tracker_needs_install = true;
                                }
                                _ => {}
                            }
                            match probe_registry.invoke_event(&src_pad, &fwd, true) {
                                ProbeReturn::Drop | ProbeReturn::Handled => continue,
                                _ => {}
                            }
                            for branches in outputs_by_pad.values() {
                                broadcast_event(branches, &fwd).await;
                            }
                        }
                    }
                    Some(Message::Error(err)) => {
                        tracing::error!("demuxer '{}': upstream failed: {}", name, err);
                        for branches in outputs_by_pad.values() {
                            broadcast_error(branches, &err).await;
                        }
                        break;
                    }
                    ended @ (Some(Message::Eos) | None) => {
                        // Drain the demuxer through the routed path
                        // (process_demux(None) → Demuxer::produce), so a
                        // trailing partial frame keeps its pad — the old
                        // flush() broadcast sent it down every branch.
                        loop {
                            let drained = guard(
                                &name,
                                hybrid_process_demux(&mut element, inline_dispatch, None),
                            )
                            .await;
                            // A stream that ends right after a discontinuity
                            // still owes its last buffers their segment.
                            emit_staged_downstream_fed(
                                &mut element,
                                &outputs_by_pad,
                                &src_pad,
                                &probe_registry,
                                &mut segment_tracker,
                                &mut segment_pads,
                                pad_reanchor.as_ref(),
                                &mut tracker_needs_install,
                                stream_origin.is_some(),
                            )
                            .await;
                            match drained {
                                Ok(DemuxResult::Routed(routed)) if !routed.is_empty() => {
                                    for (pad, out) in routed {
                                        let _ = route_demux_buffer(
                                            &name,
                                            &pad,
                                            out,
                                            in_epoch,
                                            &outputs_by_pad,
                                            &tracers,
                                            &mut unrouted,
                                            &mut segment_pads,
                                            &mut node_origin,
                                            pad_reanchor.as_ref(),
                                            stream_origin,
                                            &src_pad,
                                            &probe_registry,
                                        )
                                        .await;
                                    }
                                }
                                Ok(_) => break,
                                Err(e) => {
                                    tracing::warn!("EOS drain error in '{}': {}", name, e);
                                    break;
                                }
                            }
                        }
                        // A *fed* demuxer's `produce` is never called, so the
                        // loop above drained nothing; whatever its parser was
                        // still assembling comes out here, on its own pad.
                        match guard(&name, element.flush_demux()).await {
                            Ok(routed) => {
                                for (pad, out) in routed {
                                    let _ = route_demux_buffer(
                                        &name,
                                        &pad,
                                        out,
                                        in_epoch,
                                        &outputs_by_pad,
                                        &tracers,
                                        &mut unrouted,
                                        &mut segment_pads,
                                        &mut node_origin,
                                        pad_reanchor.as_ref(),
                                        stream_origin,
                                        &src_pad,
                                        &probe_registry,
                                    )
                                    .await;
                                }
                            }
                            Err(e) => tracing::warn!("EOS flush error in '{}': {}", name, e),
                        }
                        for branches in outputs_by_pad.values() {
                            broadcast_eos(branches).await;
                        }
                        // #391: see spawn_source_task's end. (A closed input
                        // is not an end anyone can seek back from.)
                        if ended.is_none() || up_marker.is_none() {
                            break;
                        }
                        let resumed = loop {
                            tokio::select! {
                                biased;
                                event = next_upstream(&mut up_rx) => match event {
                                    Some(event) => {
                                        let _ = handle_upstream_hop(
                                            &name,
                                            &mut element,
                                            &event,
                                            &all_branches,
                                            &src_pad,
                                            &probe_registry,
                                            &own_epoch,
                                            &bus,
                                            &up_parents,
                                            up_marker.as_ref(),
                                            &mut last_seek_epoch,
                                            warn_unhandled_seek,
                                            &mut pending_translation,
                                            Some(&mut segment_tracker),
                                        )
                                        .await;
                                    }
                                    None => up_rx = None,
                                },
                                msg = rx.recv() => match msg {
                                    Some(Message::Eos) => {}
                                    other => break other,
                                },
                                () = downstream_gone(&all_branches) => break None,
                            }
                        };
                        match resumed {
                            Some(msg) => {
                                replay = Some(msg);
                                continue;
                            }
                            None => break,
                        }
                    }
                }
            }
        } else {
            // Source-style demuxer: no input links, the element owns its
            // reader (Demuxer::produce). Drive it like a source, routing
            // each produced buffer to its pad's links.
            loop {
                // Cooperative stop, exactly like spawn_source_task.
                if stop.load(Ordering::Acquire) {
                    tracing::info!("demuxer '{}': stopped after {} buffers", name, count);
                    for branches in outputs_by_pad.values() {
                        broadcast_eos(branches).await;
                    }
                    break;
                }

                // Runtime control (seek), drained between produce calls —
                // same polling contract as spawn_source_task.
                if let Some(hop) = upstream.as_mut() {
                    while let Ok(event) = hop.rx.try_recv() {
                        let outcome = handle_upstream_hop(
                            &name,
                            &mut element,
                            &event,
                            &all_branches,
                            &src_pad,
                            &probe_registry,
                            &own_epoch,
                            &bus,
                            &hop.parents,
                            hop.marker.as_ref(),
                            &mut last_seek_epoch,
                            warn_unhandled_seek,
                            &mut pending_translation,
                            Some(&mut segment_tracker),
                        )
                        .await;
                        if outcome.segment_emitted {
                            // The seek's segment went to every pad.
                            segment_pads.extend(outputs_by_pad.keys().cloned());
                            node_origin = None;
                        }
                        track_segment_seek(&outcome, &mut segment_seek);
                    }
                }

                // Runtime pause: a source-style demuxer is the pipeline's
                // producer, so it takes the same gate as spawn_source_task —
                // #156's root cause was that it didn't, leaving pause with
                // nothing to gate in demuxer-rooted pipelines. Control events
                // still drain so a seek can land while paused. (The fed
                // branch above is deliberately ungated, like transforms: it
                // must keep moving for a flush to propagate, and backpressure
                // parks it once the producer stops.)
                while *pause_rx.borrow() && !stop.load(Ordering::Acquire) {
                    if let Some(hop) = upstream.as_mut() {
                        while let Ok(event) = hop.rx.try_recv() {
                            let outcome = handle_upstream_hop(
                                &name,
                                &mut element,
                                &event,
                                &all_branches,
                                &src_pad,
                                &probe_registry,
                                &own_epoch,
                                &bus,
                                &hop.parents,
                                hop.marker.as_ref(),
                                &mut last_seek_epoch,
                                warn_unhandled_seek,
                                &mut pending_translation,
                                Some(&mut segment_tracker),
                            )
                            .await;
                            if outcome.segment_emitted {
                                segment_pads.extend(outputs_by_pad.keys().cloned());
                                node_origin = None;
                            }
                            track_segment_seek(&outcome, &mut segment_seek);
                        }
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }

                match guard(
                    &name,
                    hybrid_process_demux(&mut element, inline_dispatch, None),
                )
                .await
                {
                    Ok(DemuxResult::Routed(routed)) => {
                        // A silent reposition (`with_loop`) stages its own
                        // Segment; it must reach the pads ahead of the
                        // buffers from the call that staged it.
                        if let Some(event) = element.take_downstream_event() {
                            emit_staged_downstream(
                                event,
                                &outputs_by_pad,
                                &src_pad,
                                &probe_registry,
                                &mut segment_tracker,
                                &mut segment_pads,
                            )
                            .await;
                        }
                        // Same stamp-at-send rule as spawn_source_task: a seek
                        // handled in this iteration's control drain already
                        // bumped the epoch.
                        let epoch = own_epoch.load(Ordering::Acquire);
                        for (pad, out) in routed {
                            count += 1;
                            match probe_registry.invoke_buffer(&src_pad, &out) {
                                ProbeReturn::Drop | ProbeReturn::Handled => continue,
                                _ => {}
                            }
                            tracers.notify_buffer(&name, &out);
                            let pts = out.metadata().pts;
                            let (anchored, connected) = route_demux_buffer(
                                &name,
                                &pad,
                                out,
                                epoch,
                                &outputs_by_pad,
                                &tracers,
                                &mut unrouted,
                                &mut segment_pads,
                                &mut node_origin,
                                None,
                                None,
                                &src_pad,
                                &probe_registry,
                            )
                            .await;
                            if !connected {
                                dead_pads.insert(pad.clone());
                            }
                            // The first pad's lazy segment is the node's
                            // running-time anchor (#165); later pads anchor
                            // on the wire but not in the tracker -- one
                            // node, one base.
                            if let Some(seg) = &anchored
                                && segment_tracker.current.is_none()
                            {
                                segment_tracker.installed(seg);
                            }
                            segment_tracker.observe(pts);
                        }
                        // #191: same rule as spawn_source_task — with every
                        // linked pad's receivers gone there is nobody left
                        // to produce for.
                        if !dead_pads.is_empty()
                            && outputs_by_pad.keys().all(|p| dead_pads.contains(p))
                        {
                            tracing::info!(
                                "demuxer '{name}': all downstream receivers gone, stopping"
                            );
                            break;
                        }
                    }
                    Ok(DemuxResult::WouldBlock) => {
                        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                    }
                    // Arena exhaustion is flow control here exactly as it is
                    // for transforms: downstream still holds every slot. A
                    // source-style demuxer has nothing to shed but time.
                    Err(Error::PoolExhausted) => {
                        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                    }
                    Ok(DemuxResult::Eos) => {
                        // SEGMENT seek (#165): post SegmentDone once and idle
                        // awaiting the follow-up seek — same discipline as
                        // spawn_source_task's Eos arm.
                        if let Some(ss) = segment_seek.as_mut() {
                            if !ss.done_posted {
                                ss.done_posted = true;
                                bus.post(crate::pipeline::bus::MessageKind::SegmentDone {
                                    seqnum: ss.seqnum,
                                    source: name.clone(),
                                    format: ss.format,
                                    position: ss.stop,
                                });
                                tracing::info!(
                                    "demuxer '{}': segment done (seek {})",
                                    name,
                                    ss.seqnum
                                );
                            }
                            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                            continue;
                        }
                        tracing::info!("demuxer '{}': EOS after {} buffers", name, count);
                        for branches in outputs_by_pad.values() {
                            broadcast_eos(branches).await;
                        }
                        // #391: see spawn_source_task's end.
                        let Some(hop) = upstream.as_mut().filter(|hop| hop.marker.is_some()) else {
                            break;
                        };
                        let reopened = loop {
                            let event = tokio::select! {
                                biased;
                                event = hop.rx.recv() => event,
                                () = downstream_gone(&all_branches) => break false,
                            };
                            let Some(event) = event else {
                                downstream_gone(&all_branches).await;
                                break false;
                            };
                            let stopping = stop.load(Ordering::Acquire);
                            if stopping || !reopens(&event) {
                                refuse_after_end(
                                    &name,
                                    &event,
                                    hop.marker.as_ref(),
                                    &mut last_seek_epoch,
                                    &bus,
                                    stopping,
                                );
                                continue;
                            }
                            let outcome = handle_upstream_hop(
                                &name,
                                &mut element,
                                &event,
                                &all_branches,
                                &src_pad,
                                &probe_registry,
                                &own_epoch,
                                &bus,
                                &hop.parents,
                                hop.marker.as_ref(),
                                &mut last_seek_epoch,
                                warn_unhandled_seek,
                                &mut pending_translation,
                                Some(&mut segment_tracker),
                            )
                            .await;
                            if outcome.segment_emitted {
                                segment_pads.extend(outputs_by_pad.keys().cloned());
                                node_origin = None;
                            }
                            track_segment_seek(&outcome, &mut segment_seek);
                            if outcome.handled_seek.is_some() {
                                break true;
                            }
                        };
                        if reopened {
                            tracing::info!("demuxer '{name}': a seek after the end restarts it");
                            continue;
                        }
                        break;
                    }
                    // #191: cooperative shutdown ends the stream cleanly.
                    Err(Error::Shutdown) => {
                        tracing::info!("demuxer '{name}': element requested shutdown");
                        for branches in outputs_by_pad.values() {
                            broadcast_eos(branches).await;
                        }
                        break;
                    }
                    Err(e) => {
                        tracing::error!("demuxer '{}': error: {}", name, e);
                        events.send_error(e.to_string(), Some(name.clone()));
                        let err = StreamError::new(&name, e.to_string());
                        for branches in outputs_by_pad.values() {
                            broadcast_error(branches, &err).await;
                        }
                        return Err(e);
                    }
                }
            }
        }

        events.send_node_finished(&name, count);
        Ok(())
    }))
}
