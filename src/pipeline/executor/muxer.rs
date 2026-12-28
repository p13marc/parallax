//! The muxer task: several inputs kept per pad, one output.

use super::*;

/// One output buffer on its way, behind the lazy segment when it is the
/// first since the start or since a flush: the output re-anchors at it.
fn muxed<'a>(
    outputs: &'a [OutputBranch],
    out: Buffer,
    epoch: u64,
    segment_sent: &mut bool,
    src_pad: &crate::pipeline::probe::PadRef,
    probes: &ProbeRegistry,
) -> Sending<'a> {
    let segment = if *segment_sent {
        None
    } else {
        *segment_sent = true;
        src_probed(src_pad, probes, Event::Segment(initial_segment_for(&out)))
    };
    let sending = Sending::new(outputs, Outbound::Buffer(out, epoch));
    match segment {
        Some(segment) => sending.preceded_by(segment),
        None => sending,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_muxer_task(
    name: String,
    node_id: NodeId,
    mut element: Box<DynAsyncElement<'static>>,
    mut inputs: MuxInputs,
    outputs: Vec<OutputBranch>,
    events: EventSender,
    probe_registry: ProbeRegistry,
    tracers: TracerRegistry,
    own_epoch: Arc<AtomicU64>,
    upstream: Option<UpstreamHop>,
    bus: BusHandle,
    share: TaskGuard,
) -> JoinHandle<Result<()>> {
    tokio::spawn(reporting(share, async move {
        let inline_dispatch = element.dispatches_inline();
        tracing::debug!("muxer '{}' started", name);
        events.send_node_started(&name);

        // A muxer has several sink pads, but probes are registered per node
        // rather than per named pad here, so all inputs share one PadRef —
        // consistent with how a transform's single sink pad is handled.
        let sink_pad = crate::pipeline::probe::PadRef::sink(node_id);
        let src_pad = crate::pipeline::probe::PadRef::src(node_id);
        let mut count: u64 = 0;

        // #165: the muxed output is a new stream — this node owns its
        // StreamStart/Segment, and the per-input ones are swallowed below
        // (forwarding N inputs' segments would mislabel the one output).
        emit_event(
            &outputs,
            &src_pad,
            &probe_registry,
            Event::StreamStart(StreamStartEvent::new(&name)),
        )
        .await;
        let mut segment_sent = false;

        // All input branches behind one rotating fair poll (#181). Its
        // predecessor re-armed a `recv_one` future into a `FuturesUnordered`
        // per received message — one `Arc<Task>` allocation per buffer per
        // branch, the last per-buffer allocation on the data path.
        let total = inputs.len();
        let mut eos_count = 0;
        // Flushes are counted across inputs like EOS: FlushStart forwards on
        // the first arrival, FlushStop once every started flush has stopped —
        // forwarding each input's pair verbatim would flush the output twice.
        let mut active_flushes: usize = 0;
        // Outputs carry the newest epoch seen across inputs — a muxer's output
        // interleaves all of them.
        let mut in_epoch: u64 = 0;

        let (mut up_rx, up_parents, up_marker) = match upstream {
            Some(hop) => (Inbox::new(Some(hop.rx)), hop.parents, hop.marker),
            None => (Inbox::default(), Vec::new(), None),
        };
        let mut last_seek_epoch: u64 = 0;
        // #163 phase B: set when this element converts a seek into another
        // format and forwards it upstream; cleared when the completion is
        // reported in the format the application asked in.
        let mut pending_translation: Option<PendingTranslation> = None;
        // Send through `Sending`, reading the inbox while it waits for room,
        // and handle what comes up it as the loop below does (#606). What
        // this muxer made before a flushing seek it handles meanwhile
        // (`$made`: the epoch it was made in) is dropped. A queued seek
        // stays in the inbox until the loop head.
        macro_rules! send_through {
            ($sending:expr, $made:expr) => {{
                let mut sending = $sending;
                loop {
                    match sending.step(&mut up_rx, &tracers).await {
                        Step::Done(connected) => break connected,
                        Step::Upstream(event) => {
                            let _ = handle_upstream_hop(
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
                                false,
                                &mut pending_translation,
                                None,
                                Some(&mut up_rx),
                                &tracers,
                            )
                            .await;
                            if own_epoch.load(Ordering::Acquire) > $made {
                                sending.superseded();
                            }
                        }
                    }
                }
            }};
        }
        loop {
            // Upstream events (#163) take priority over data; a muxer that
            // does not handle one forwards it to every input branch's
            // parent. The inbox is tokio mpsc (cancel-safe), and
            // `MuxInputs::next_msg` consumes a message only in the poll
            // that returns it, with the receivers owned outside the future
            // — both branches are safe to lose.
            let item = if up_rx.is_open() {
                tokio::select! {
                    biased;
                    ev = up_rx.recv() => Err(ev),
                    item = inputs.next_msg() => Ok(item),
                }
            } else {
                Ok(inputs.next_msg().await)
            };
            let item = match item {
                Err(Some(event)) => {
                    let _ = handle_upstream_hop(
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
                        false,
                        &mut pending_translation,
                        None,
                        Some(&mut up_rx),
                        &tracers,
                    )
                    .await;
                    continue;
                }
                // Inbox closed (handle dropped): no longer selected.
                Err(None) => continue,
                Ok(i) => i,
            };
            let Some((idx, msg)) = item else {
                // Every branch retired: same terminal condition as the
                // drained FuturesUnordered before it.
                break;
            };
            // Read before the branch can retire: `idx` names it only until then.
            let pad = inputs.pad(idx);
            // A branch that just ended (EOS, error, closed) stops being
            // polled; live branches simply stay in the set.
            if !matches!(msg, Some(Message::Buffer(..) | Message::Event(_))) {
                inputs.retire(idx);
            }
            match msg {
                Some(Message::Buffer(buffer, epoch)) => {
                    count += 1;

                    // Pre-seek data — shed at receive speed (#157).
                    if inputs.is_stale(idx, epoch, &own_epoch) {
                        tracers.notify_drop(&name);
                        continue;
                    }
                    in_epoch = in_epoch.max(epoch).max(own_epoch.load(Ordering::Acquire));

                    match probe_registry.invoke_buffer(&sink_pad, &buffer) {
                        ProbeReturn::Drop | ProbeReturn::Handled => continue,
                        _ => {}
                    }

                    // Muxers buffer and interleave, so most inputs produce no
                    // output — LatencyTracer sees the pair regardless, which is
                    // what makes "how long is this muxer taking" answerable at
                    // all. It previously had no instrumentation whatsoever.
                    tracers.notify_buffer(&name, &buffer);
                    let result = guard(
                        &name,
                        hybrid_process_mux(&mut element, inline_dispatch, pad, buffer),
                    )
                    .await;
                    tracers.notify_buffer_processed(&name);

                    match result {
                        Ok(Some(out)) => {
                            match probe_registry.invoke_buffer(&src_pad, &out) {
                                ProbeReturn::Drop | ProbeReturn::Handled => continue,
                                _ => {}
                            }
                            let sending = muxed(
                                &outputs,
                                out,
                                in_epoch,
                                &mut segment_sent,
                                &src_pad,
                                &probe_registry,
                            );
                            send_through!(sending, in_epoch);
                        }
                        Ok(None) => {}
                        Err(e) => {
                            events.send_error(e.to_string(), Some(name.clone()));
                            // Used to return without telling the output, so the
                            // sink below hung.
                            let err = StreamError::new(&name, e.to_string());
                            broadcast_error(&outputs, &err).await;
                            return Err(e);
                        }
                    }
                }
                Some(Message::Event(event)) => {
                    match probe_registry.invoke_event(&sink_pad, &event, true) {
                        ProbeReturn::Drop | ProbeReturn::Handled => continue,
                        _ => {}
                    }
                    let forward = match &event {
                        Event::FlushStart => {
                            active_flushes += 1;
                            active_flushes == 1
                        }
                        Event::FlushStop(_) => {
                            active_flushes = active_flushes.saturating_sub(1);
                            active_flushes == 0
                        }
                        _ => true,
                    };
                    match element.handle_downstream_event(event) {
                        Some(fwd) if forward => {
                            match &fwd {
                                // The muxed output has its own stream
                                // identity; per-input StreamStart/Segment
                                // describe the input tracks (#165), swallowed
                                // before the src-pad probes.
                                Event::StreamStart(_) | Event::Segment(_) => continue,
                                // Post-flush, the output re-anchors at its
                                // first fresh buffer.
                                Event::FlushStop(_) => segment_sent = false,
                                _ => {}
                            }
                            match probe_registry.invoke_event(&src_pad, &fwd, true) {
                                ProbeReturn::Drop | ProbeReturn::Handled => continue,
                                _ => {}
                            }
                            let made = own_epoch.load(Ordering::Acquire);
                            send_through!(Sending::new(&outputs, Outbound::Event(fwd)), made);
                        }
                        _ => {}
                    }
                }
                Some(Message::Error(err)) => {
                    // One failed input dooms the muxed stream: the output would
                    // be missing a track from here on. Pass the reason on
                    // immediately rather than waiting for the other inputs.
                    tracing::error!("muxer '{}': an input failed: {}", name, err);
                    broadcast_error(&outputs, &err).await;
                    break;
                }
                Some(Message::Eos) | None => {
                    // The muxer hears about each pad as it ends, not only
                    // about the last one: one that waits on a required pad
                    // would otherwise sit on its other inputs until the whole
                    // run was over (#351).
                    if let Some(pad) = pad {
                        element.mux_pad_ended(pad);
                    }
                    eos_count += 1;
                    if eos_count >= total {
                        // Flush any remaining data from final processing
                        let refused =
                            match guard(&name, hybrid_process(&mut element, inline_dispatch, None))
                                .await
                            {
                                Ok(Some(out)) => {
                                    let sending = muxed(
                                        &outputs,
                                        out,
                                        in_epoch,
                                        &mut segment_sent,
                                        &src_pad,
                                        &probe_registry,
                                    );
                                    send_through!(sending, in_epoch);
                                    None
                                }
                                // No output slot: nothing is lost by that yet,
                                // the flush below asks again.
                                Ok(None) | Err(Error::PoolExhausted) => None,
                                Err(e) => Some(e),
                            };
                        // Flush any buffered data before propagating EOS
                        let flushed = guard(&name, element.flush()).await;
                        // Said once, though both may have failed: the second
                        // is most often the first again.
                        if let Some(e) = refused.as_ref().or(flushed.as_ref().err()) {
                            lost_tail(&name, &bus, e);
                        }
                        if let Ok(output) = flushed {
                            let buffers = match output {
                                Output::None => vec![],
                                Output::Single(b) => vec![b],
                                Output::Multiple(v) => v,
                            };
                            for buffer in buffers {
                                // From before a flush this muxer
                                // handled meanwhile (#606).
                                if own_epoch.load(Ordering::Acquire) > in_epoch {
                                    break;
                                }
                                let sending = muxed(
                                    &outputs,
                                    buffer,
                                    in_epoch,
                                    &mut segment_sent,
                                    &src_pad,
                                    &probe_registry,
                                );
                                send_through!(sending, in_epoch);
                            }
                        }
                        // A muxer does not restart on a flush it handles, so
                        // its end still goes (`superseded` keeps it).
                        send_through!(Sending::new(&outputs, Outbound::Eos), in_epoch);
                        break;
                    }
                }
            }
        }

        events.send_node_finished(&name, count);
        Ok(())
    }))
}
