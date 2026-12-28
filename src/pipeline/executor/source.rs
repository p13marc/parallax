//! The source task: produce, pace, stop, drain.

use super::*;

/// A `produce` that took this long was waiting for something — a device, a
/// clock — rather than computing. See the `yield_now` in the source loop.
///
/// A proxy, with both of a proxy's errors. A `produce` that computes for a
/// millisecond yields too, which costs it a reschedule and nothing else. And
/// a source that blocks for *less* each time — a fast device at a high rate —
/// is still delivered a link-full at a time. What would remove the question
/// is not running a blocking `produce` on a runtime worker at all.
pub(super) const PACED_PRODUCE: std::time::Duration = std::time::Duration::from_millis(1);

#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_source_task(
    name: String,
    node_id: NodeId,
    mut element: Box<DynAsyncElement<'static>>,
    outputs: Vec<OutputBranch>,
    output_bridges: Vec<Arc<AsyncRtBridge>>,
    events: EventSender,
    probe_registry: ProbeRegistry,
    tracers: TracerRegistry,
    stop: Arc<AtomicBool>,
    upstream: UpstreamHop,
    pause_rx: watch::Receiver<bool>,
    // Whether a sink below waits for a seek's picture while paused (#950).
    mut preroll: PrerollWatch,
    own_epoch: Arc<AtomicU64>,
    bus: BusHandle,
    // Whether this source claimed seekability at start — an unhandled seek
    // only warns then.
    warn_unhandled_seek: bool,
    share: TaskGuard,
) -> JoinHandle<Result<()>> {
    tokio::spawn(reporting(share, async move {
        let inline_dispatch = element.dispatches_inline();
        tracing::debug!("source '{}' started", name);
        events.send_node_started(&name);

        let src_pad = crate::pipeline::probe::PadRef::src(node_id);
        // StreamStart precedes everything on the wire — including a seek's
        // flush trio, when one lands before the first buffer (#165).
        emit_event(
            &outputs,
            &src_pad,
            &probe_registry,
            Event::StreamStart(StreamStartEvent::new(&name)),
        )
        .await;
        // The initial Segment is lazy: it anchors at the FIRST buffer's PTS,
        // which is only known once produced. A pre-first-buffer seek emits
        // the segment instead and suppresses this one. Byte-oriented sources
        // (FileSrc, HttpSrc — they answer duration queries in Bytes) get a
        // Bytes segment instead: their buffers carry a meaningless PTS of
        // zero, not a timeline (`Metadata::default()` is ZERO, not NONE).
        // The total rides along as the segment's `stop`: a fed demuxer
        // translating a TIME seek into a BYTES one has no other way to learn
        // the stream size, and without it no byte estimate can be clamped.
        let byte_total = element
            .source_query_duration()
            .filter(|q| q.format == crate::event::SegmentFormat::Bytes)
            .map(|q| q.duration);
        let bytes_native = byte_total.is_some();
        let byte_total = byte_total.flatten();
        // The mirror image (#346): a source that counts in **time** and
        // stamps nothing — `HlsSrc` on a finished presentation, whose
        // buffers are transport-stream bytes — opens a Time segment from
        // zero. An unstamped buffer would otherwise get "bytes from zero",
        // and a fed demuxer downstream reads the segment's format to learn
        // which kind of seek its source takes.
        let time_total = element
            .source_query_duration()
            .filter(|q| q.format == crate::event::SegmentFormat::Time)
            .and_then(|q| q.duration);
        let mut segment_sent = false;
        let mut segment_tracker = SegmentTracker::default();
        let mut segment_seek: Option<ActiveSegmentSeek> = None;
        let mut last_seek_epoch: u64 = 0;
        // #163 phase B: set when this element converts a seek into another
        // format and forwards it upstream; cleared when the completion is
        // reported in the format the application asked in.
        let mut pending_translation: Option<PendingTranslation> = None;
        let mut count: u64 = 0;
        let mut would_block_count: u64 = 0;
        let UpstreamHop {
            rx,
            parents: up_parents,
            marker: up_marker,
        } = upstream;
        let mut up_rx = Inbox::new(Some(rx));

        // Send through `Sending`, reading the inbox while it waits for room,
        // and handle what comes up it as the control drain below does
        // (#606): a seek reaches this source however full its link is. What
        // it made before a flushing seek it handles meanwhile (`$made`: the
        // epoch it was made in) is dropped. A queued seek stays in the inbox
        // for the control drain, behind the buffer in hand. Evaluates to
        // whether anything downstream still listens.
        macro_rules! send_through {
            ($sending:expr, $made:expr) => {{
                let mut sending = $sending;
                loop {
                    match sending.step(&mut up_rx, &tracers).await {
                        Step::Done(connected) => break connected,
                        Step::Upstream(event) => {
                            let outcome = handle_upstream_hop(
                                &name,
                                &mut element,
                                &event,
                                &outputs,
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
                                Some(&mut up_rx),
                                &tracers,
                            )
                            .await;
                            segment_sent |= outcome.segment_emitted;
                            track_segment_seek(&outcome, &mut segment_seek);
                            if own_epoch.load(Ordering::Acquire) > $made {
                                sending.superseded();
                            }
                        }
                    }
                }
            }};
        }

        loop {
            // Cooperative stop (PipelineHandle::stop/abort): end the loop
            // like a natural EOS so live sources release their device and
            // downstream drains cleanly.
            if stop.load(Ordering::Acquire) {
                tracing::info!("source '{}': stopped after {} buffers", name, count);
                broadcast_eos(&outputs).await;
                for bridge in &output_bridges {
                    bridge.signal_eos();
                }
                break;
            }

            // Drain control events (seek) between produce calls. Polled rather
            // than select!ed against `process_source`: cancelling a produce
            // future mid-await could lose the buffer it was about to return.
            // The cost is that a source blocked inside `process_source` sees
            // the event only when that call returns — same caveat as `stop`.
            while let Some(event) = up_rx.try_recv() {
                let outcome = handle_upstream_hop(
                    &name,
                    &mut element,
                    &event,
                    &outputs,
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
                    Some(&mut up_rx),
                    &tracers,
                )
                .await;
                segment_sent |= outcome.segment_emitted;
                track_segment_seek(&outcome, &mut segment_seek);
            }

            // Runtime pause (PipelineHandle::pause): stop producing until
            // resumed. Control events still drain so a seek can land while
            // paused, and stop still wins. A seek that has landed is the one
            // thing the gate opens for (#950): this source goes on, one
            // `produce` a round, until every picture sink below has the
            // picture of the new position. What it makes past that waits in
            // the links, in order, for the resume.
            while *pause_rx.borrow() && !stop.load(Ordering::Acquire) && !preroll.wanted() {
                while let Some(event) = up_rx.try_recv() {
                    let outcome = handle_upstream_hop(
                        &name,
                        &mut element,
                        &event,
                        &outputs,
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
                        Some(&mut up_rx),
                        &tracers,
                    )
                    .await;
                    segment_sent |= outcome.segment_emitted;
                    track_segment_seek(&outcome, &mut segment_seek);
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            tracing::trace!("source '{}': calling process_source", name);
            let asked = std::time::Instant::now();
            let produced = guard(&name, hybrid_process_source(&mut element, inline_dispatch)).await;
            let paced = asked.elapsed() >= PACED_PRODUCE;
            match produced {
                Ok(SourceResult::Buffer(buffer)) => {
                    count += 1;
                    would_block_count = 0; // Reset
                    // Stamped now: a seek handled in this iteration's control
                    // drain already bumped the epoch, so this buffer —
                    // produced after the reposition — carries the new one.
                    let epoch = own_epoch.load(Ordering::Acquire);

                    // Lazy initial segment, anchored at this first buffer's
                    // PTS (#165) — emitted before the buffer's own probes so
                    // pad logs see segment-then-buffer, matching the wire.
                    if !segment_sent {
                        segment_sent = true;
                        let segment = if bytes_native {
                            SegmentEvent::new_bytes(0, byte_total)
                        } else if let Some(total) = time_total
                            && buffer.metadata().pts == ClockTime::NONE
                        {
                            SegmentEvent::new_time(
                                ClockTime::ZERO,
                                Some(ClockTime::from_nanos(total)),
                            )
                        } else {
                            initial_segment_for(&buffer)
                        };
                        segment_tracker.installed(&segment);
                        if let Some(event) =
                            src_probed(&src_pad, &probe_registry, Event::Segment(segment))
                        {
                            send_through!(Sending::new(&outputs, Outbound::Event(event)), epoch);
                        }
                        // A flushing seek handled while the segment waited:
                        // this buffer is from before it (#606).
                        if own_epoch.load(Ordering::Acquire) > epoch {
                            continue;
                        }
                    }
                    segment_tracker.observe(buffer.metadata().pts);

                    // Invoke buffer probes
                    match probe_registry.invoke_buffer(&src_pad, &buffer) {
                        ProbeReturn::Drop | ProbeReturn::Handled => continue,
                        _ => {}
                    }

                    // Notify tracers
                    tracers.notify_buffer(&name, &buffer);

                    tracing::debug!(
                        "source '{}': produced buffer {} ({} bytes)",
                        name,
                        count,
                        buffer.len()
                    );
                    let sending = Sending::new(&outputs, Outbound::Buffer(buffer, epoch))
                        .bridges(&output_bridges);
                    if !send_through!(sending, epoch) {
                        // Every downstream receiver is gone (a sink failed, or
                        // the pipeline is being torn down). Producing further
                        // buffers would be a busy loop into a closed channel.
                        tracing::info!(
                            "source '{}': downstream is gone after {} buffers, stopping",
                            name,
                            count
                        );
                        break;
                    }
                    if paced {
                        // The send above woke the consumer into this worker's
                        // LIFO slot, which no other worker steals from — and
                        // a source that waits *inside* `produce` (a device
                        // read, a sleep to its frame rate) goes straight back
                        // into that wait without ever awaiting. The consumer
                        // then runs only when the link fills: frames made
                        // 33 ms apart arrived four at a time every 133 ms, a
                        // link's capacity of latency on every one. Stepping
                        // aside lets it run now.
                        tokio::task::yield_now().await;
                    }
                }
                Ok(SourceResult::WouldBlock) => {
                    would_block_count += 1;
                    if would_block_count == 1 || would_block_count.is_multiple_of(1000) {
                        tracing::debug!(
                            "source '{}': WouldBlock (count: {})",
                            name,
                            would_block_count
                        );
                    }
                    // No data available yet, sleep briefly and retry
                    tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                }
                Ok(SourceResult::Eos) => {
                    // SEGMENT seek (#165): the segment ran out, not the
                    // pipeline. Post SegmentDone once and idle awaiting the
                    // app's follow-up seek; stop still tears down above.
                    if let Some(ss) = segment_seek.as_mut() {
                        if !ss.done_posted {
                            ss.done_posted = true;
                            bus.post(crate::pipeline::bus::MessageKind::SegmentDone {
                                seqnum: ss.seqnum,
                                source: name.clone(),
                                format: ss.format,
                                position: ss.stop,
                            });
                            tracing::info!("source '{}': segment done (seek {})", name, ss.seqnum);
                        }
                        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                        continue;
                    }
                    tracing::info!("source '{}': EOS after {} buffers", name, count);
                    // The end waits for room as a buffer does, reading the
                    // inbox meanwhile (#606). A flushing seek this source
                    // handles before the end has gone restarts the stream:
                    // the end is not sent, and producing goes on from where
                    // the seek landed. A queued seek that comes while it
                    // waits stays in the inbox, and the wait below refuses
                    // it once the end has gone, as it does any seek after
                    // the end that cannot restart it.
                    let ended_at = own_epoch.load(Ordering::Acquire);
                    let mut sending = Sending::new(&outputs, Outbound::Eos);
                    let mut restarted = false;
                    while let Step::Upstream(event) = sending.step(&mut up_rx, &tracers).await {
                        let outcome = handle_upstream_hop(
                            &name,
                            &mut element,
                            &event,
                            &outputs,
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
                            Some(&mut up_rx),
                            &tracers,
                        )
                        .await;
                        segment_sent |= outcome.segment_emitted;
                        track_segment_seek(&outcome, &mut segment_seek);
                        if own_epoch.load(Ordering::Acquire) > ended_at {
                            sending.abandon();
                            restarted = true;
                        }
                    }
                    if restarted {
                        tracing::info!(
                            "source '{name}': a seek that came before the end was sent restarts the stream"
                        );
                        continue;
                    }
                    for bridge in &output_bridges {
                        bridge.signal_eos();
                    }
                    // #391: the end of the stream is not the end of the run.
                    // A seek asked for while the stream was still playing
                    // can reach this task after its end has left — the two
                    // pass each other on the way — and it has to land: so
                    // wait for one until everything downstream has finished.
                    // (Not across an RT bridge, which carries no events.)
                    if up_marker.is_none() || !output_bridges.is_empty() {
                        break;
                    }
                    let reopened = loop {
                        let event = tokio::select! {
                            biased;
                            event = up_rx.recv() => event,
                            () = downstream_gone(&outputs) => break false,
                        };
                        let Some(event) = event else {
                            downstream_gone(&outputs).await;
                            break false;
                        };
                        let stopping = stop.load(Ordering::Acquire);
                        if stopping || !reopens(&event) {
                            refuse_after_end(
                                &name,
                                &event,
                                up_marker.as_ref(),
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
                            &outputs,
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
                            Some(&mut up_rx),
                            &tracers,
                        )
                        .await;
                        segment_sent |= outcome.segment_emitted;
                        track_segment_seek(&outcome, &mut segment_seek);
                        if outcome.handled_seek.is_some() {
                            break true;
                        }
                    };
                    if reopened {
                        tracing::info!("source '{name}': a seek after the end restarts it");
                        continue;
                    }
                    break;
                }
                // #191: cooperative shutdown ends the stream cleanly.
                Err(Error::Shutdown) => {
                    tracing::info!("source '{name}': element requested shutdown");
                    broadcast_eos(&outputs).await;
                    for bridge in &output_bridges {
                        bridge.signal_eos();
                    }
                    break;
                }
                Err(e) => {
                    tracing::error!("source '{}': error: {}", name, e);
                    events.send_error(e.to_string(), Some(name.clone()));
                    // A failed source will never produce again. Downstream gets
                    // the reason: this used to send a plain EOS, which a sink
                    // could not tell apart from the stream simply ending.
                    let err = StreamError::new(&name, e.to_string());
                    broadcast_error(&outputs, &err).await;
                    for bridge in &output_bridges {
                        bridge.signal_error(err.clone());
                    }
                    return Err(e);
                }
            }
        }

        events.send_node_finished(&name, count);
        Ok(())
    }))
}
