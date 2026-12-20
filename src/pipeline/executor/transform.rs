//! The transform task: one input, one output, events both ways.

use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_transform_task(
    name: String,
    node_id: NodeId,
    mut element: Box<DynAsyncElement<'static>>,
    inputs: Vec<InputBranch>,
    outputs: Vec<OutputBranch>,
    input_bridges: Vec<Arc<AsyncRtBridge>>,
    output_bridges: Vec<Arc<AsyncRtBridge>>,
    events: EventSender,
    probe_registry: ProbeRegistry,
    tracers: TracerRegistry,
    mut shed: ShedTracker,
    own_epoch: Arc<AtomicU64>,
    upstream: Option<UpstreamHop>,
    bus: BusHandle,
    share: TaskGuard,
) -> JoinHandle<Result<()>> {
    tokio::spawn(reporting(share, async move {
        let inline_dispatch = element.dispatches_inline();
        tracing::debug!("transform '{}' started", name);
        events.send_node_started(&name);

        let sink_pad = crate::pipeline::probe::PadRef::sink(node_id);
        let src_pad = crate::pipeline::probe::PadRef::src(node_id);
        let mut count: u64 = 0;

        /// Helper to send EOS to all downstream channels and bridges.
        async fn send_eos(outputs: &[OutputBranch], output_bridges: &[Arc<AsyncRtBridge>]) {
            broadcast_eos(outputs).await;
            for bridge in output_bridges {
                bridge.signal_eos();
            }
        }

        /// Helper to send a terminal error downstream, in place of EOS.
        async fn send_error(
            outputs: &[OutputBranch],
            output_bridges: &[Arc<AsyncRtBridge>],
            error: &StreamError,
        ) {
            broadcast_error(outputs, error).await;
            for bridge in output_bridges {
                bridge.signal_error(error.clone());
            }
        }

        /// The task ends in error: the run hears it, and downstream gets the
        /// reason in place of EOS, which it would read as a clean end of
        /// stream. Every fatal exit goes this way, the shed limit
        /// (`ExecutorConfig::shed_fatal_after`) included (#535): it used to
        /// return with neither, so the sink below saw its links close and
        /// was told `Aborted`.
        async fn fail(
            name: &str,
            e: Error,
            events: &EventSender,
            outputs: &[OutputBranch],
            output_bridges: &[Arc<AsyncRtBridge>],
        ) -> Error {
            tracing::error!("transform '{name}': error: {e}");
            events.send_error(e.to_string(), Some(name.to_string()));
            send_error(
                outputs,
                output_bridges,
                &StreamError::new(name, e.to_string()),
            )
            .await;
            e
        }

        if let Some(mut rx) = inputs.into_iter().next() {
            // Epoch of the last accepted input. Outputs are stamped with this,
            // NOT with the global counter at send time: if a flush lands while
            // `process()` is running, its output came from pre-seek input and
            // must test stale downstream — a send-time global stamp would
            // launder it fresh.
            let mut in_epoch: u64 = 0;
            // Split the hop: tokio recv needs `&mut rx` while the parents
            // list stays shared with the handler calls.
            let (mut up_rx, up_parents, up_marker) = match upstream {
                Some(hop) => (Inbox::new(Some(hop.rx)), hop.parents, hop.marker),
                None => (Inbox::default(), Vec::new(), None),
            };
            let mut last_seek_epoch: u64 = 0;
            // #163 phase B: set when this element converts a seek into another
            // format and forwards it upstream; cleared when the completion is
            // reported in the format the application asked in.
            let mut pending_translation: Option<PendingTranslation> = None;
            // #391: what reopened a stream that had ended, to go round again.
            let mut replay: Option<Message> = None;
            // Send through `Sending`, reading the inbox while it waits for
            // room, and handle what comes up it as the loop below does
            // (#606): a seek reaches this task, and goes on, however full
            // its link is. What this element made before a flushing seek it
            // handles meanwhile (`$made`: the epoch it was made in) is
            // dropped; the caller drops the rest. A queued seek stays in the
            // inbox until the loop head, behind every output of the input in
            // hand. Evaluates to whether anything downstream still listens.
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
            // Standard path: read from the link channel
            loop {
                tracing::trace!("transform '{}': waiting for input", name);
                // Upstream events (seek and friends, #163) take priority:
                // this element may handle them (running the flush trio from
                // its own loop, preserving the epoch discipline) or forward
                // them toward the sources.
                let data = if let Some(msg) = replay.take() {
                    Some(msg)
                } else if up_rx.is_open() {
                    // `biased` polls the inbox first so control outruns queued
                    // data; both receives are cancel-safe, so the losing
                    // branch simply resumes next iteration.
                    let incoming = tokio::select! {
                        biased;
                        ev = up_rx.recv() => Incoming::Upstream(ev),
                        msg = rx.recv() => Incoming::Data(msg),
                    };
                    match incoming {
                        Incoming::Upstream(Some(event)) => {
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
                        Incoming::Upstream(None) => continue,
                        Incoming::Data(msg) => msg,
                    }
                } else {
                    rx.recv().await
                };
                match data {
                    Some(Message::Buffer(buffer, epoch)) => {
                        count += 1;
                        tracing::debug!(
                            "transform '{}': received buffer {} ({} bytes)",
                            name,
                            count,
                            buffer.len()
                        );

                        // Pre-seek data — shed at receive speed (#157).
                        if rx.is_stale(epoch, &own_epoch) {
                            tracers.notify_drop(&name);
                            continue;
                        }
                        // Outputs must stamp >= our own cell: a mid-graph
                        // seek handler (Queue2) bumps it while upstream
                        // never does (#163 phase C).
                        in_epoch = epoch.max(own_epoch.load(Ordering::Acquire));

                        // Sink-pad probes see the input before the element does.
                        match probe_registry.invoke_buffer(&sink_pad, &buffer) {
                            ProbeReturn::Drop | ProbeReturn::Handled => continue,
                            _ => {}
                        }

                        // LatencyTracer pairs notify_buffer with
                        // notify_buffer_processed, so the second call must land
                        // BEFORE send_output — otherwise a downstream
                        // send().await sits between them and back-pressure gets
                        // billed as this element's processing time.
                        tracers.notify_buffer(&name, &buffer);
                        let result = guard(
                            &name,
                            hybrid_process(&mut element, inline_dispatch, Some(buffer)),
                        )
                        .await;
                        tracers.notify_buffer_processed(&name);

                        match result {
                            Ok(Some(first)) => {
                                // One input may have made several buffers:
                                // all of them leave before the next input
                                // is offered.
                                let mut next = Some(first);
                                while let Some(out) = next {
                                    next = element.take_pending();
                                    tracing::debug!(
                                        "transform '{}': produced output ({} bytes)",
                                        name,
                                        out.len()
                                    );
                                    match probe_registry.invoke_buffer(&src_pad, &out) {
                                        ProbeReturn::Drop | ProbeReturn::Handled => continue,
                                        _ => {}
                                    }
                                    shed.reset();
                                    let sending =
                                        Sending::new(&outputs, Outbound::Buffer(out, in_epoch))
                                            .bridges(&output_bridges);
                                    if !send_through!(sending, in_epoch) {
                                        // #191: nobody downstream is listening;
                                        // exiting drops our input rx so the
                                        // producer above stops too.
                                        tracing::info!(
                                            "transform '{name}': all downstream receivers \
                                             gone, stopping"
                                        );
                                        return Ok(());
                                    }
                                    // #606: this element handled a flushing
                                    // seek while it waited. The rest of what
                                    // this input made is from before it.
                                    if own_epoch.load(Ordering::Acquire) > in_epoch {
                                        if next.take().is_some() {
                                            while element.take_pending().is_some() {}
                                        }
                                        break;
                                    }
                                }
                            }
                            Ok(None) => {
                                tracing::debug!(
                                    "transform '{}': no output for buffer {}",
                                    name,
                                    count
                                );
                                shed.reset();
                            }
                            // Arena exhaustion is flow control, not failure: the
                            // element had nowhere to put this buffer because
                            // downstream is still holding the last ones. Shed it
                            // and keep the pipeline alive.
                            Err(Error::PoolExhausted) => {
                                if let Err(e) = shed.record(&name, &tracers) {
                                    return Err(
                                        fail(&name, e, &events, &outputs, &output_bridges).await
                                    );
                                }
                            }
                            // #191: cooperative shutdown, not a failure.
                            Err(Error::Shutdown) => {
                                tracing::info!("transform '{name}': element requested shutdown");
                                broadcast_eos(&outputs).await;
                                for bridge in &output_bridges {
                                    bridge.signal_eos();
                                }
                                return Ok(());
                            }
                            Err(e) => {
                                return Err(
                                    fail(&name, e, &events, &outputs, &output_bridges).await
                                );
                            }
                        }
                    }
                    Some(Message::Event(event)) => {
                        match probe_registry.invoke_event(&sink_pad, &event, true) {
                            ProbeReturn::Drop | ProbeReturn::Handled => continue,
                            _ => {}
                        }
                        if let Event::FlushStart = &event {
                            // Drain the element's internal state and *discard*
                            // it: pending reordered frames from before the
                            // seek must not surface after it. The stale
                            // backlog ahead of this event was epoch-dropped,
                            // so this runs before any fresh data arrives.
                            if let Err(e) = guard(&name, element.flush()).await {
                                tracing::warn!("flush error in '{}': {}", name, e);
                            }
                            shed.reset();
                        }
                        // The element sees every event and decides what goes
                        // on: `Some` forwards (the default), `None` consumes.
                        if let Some(fwd) = element.handle_downstream_event(event) {
                            match probe_registry.invoke_event(&src_pad, &fwd, true) {
                                ProbeReturn::Drop | ProbeReturn::Handled => continue,
                                _ => {}
                            }
                            let made = own_epoch.load(Ordering::Acquire);
                            send_through!(Sending::new(&outputs, Outbound::Event(fwd)), made);
                        }
                    }
                    Some(Message::Error(err)) => {
                        // Terminal: pass the reason on rather than flushing and
                        // reporting a clean end.
                        tracing::error!("transform '{}': upstream failed: {}", name, err);
                        send_error(&outputs, &output_bridges, &err).await;
                        break;
                    }
                    Some(Message::Eos) => {
                        tracing::info!(
                            "transform '{}': received EOS after {} buffers, flushing",
                            name,
                            count
                        );
                        // Flush any buffered data before propagating EOS
                        match guard(&name, element.flush()).await {
                            Ok(output) => {
                                let buffers = match output {
                                    Output::None => vec![],
                                    Output::Single(b) => vec![b],
                                    Output::Multiple(v) => v,
                                };
                                tracing::info!(
                                    "transform '{}': flush produced {} buffers",
                                    name,
                                    buffers.len()
                                );
                                for buffer in buffers {
                                    // From before a flush this element
                                    // handled meanwhile (#606).
                                    if own_epoch.load(Ordering::Acquire) > in_epoch {
                                        break;
                                    }
                                    let sending =
                                        Sending::new(&outputs, Outbound::Buffer(buffer, in_epoch))
                                            .bridges(&output_bridges);
                                    send_through!(sending, in_epoch);
                                }
                            }
                            Err(e) => {
                                tracing::warn!("flush error in '{}': {}", name, e);
                            }
                        }
                        // The end of this element's input: a flush it
                        // handles meanwhile does not restart that, so it
                        // still goes (`superseded` keeps it).
                        send_through!(Sending::new(&outputs, Outbound::Eos), in_epoch);
                        for bridge in &output_bridges {
                            bridge.signal_eos();
                        }
                        // #391: see spawn_source_task's end. A seek can
                        // still come up through here and a flush back down.
                        if up_marker.is_none() || !output_bridges.is_empty() {
                            break;
                        }
                        let resumed = loop {
                            tokio::select! {
                                biased;
                                // A closed inbox gives `None` once, which sits this
                                // round out, and waits forever after.
                                Some(event) = up_rx.recv() => {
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
                                }
                                msg = rx.recv() => match msg {
                                    Some(Message::Eos) => {}
                                    other => break other,
                                },
                                () = downstream_gone(&outputs) => break None,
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
                    None => {
                        send_eos(&outputs, &output_bridges).await;
                        break;
                    }
                }
            }
        } else if let Some(bridge) = input_bridges.into_iter().next() {
            // Bridge path: read from RT→Async bridge.
            //
            // Observability here mirrors the channel path above, including the
            // notify_buffer_processed-before-send_output ordering. It used to
            // be absent entirely, so putting an element on an RT thread — the
            // elements most worth measuring — made it invisible to probes and
            // to LatencyTracer.
            //
            // Flush/pause do not cross bridges: the RT path carries no events,
            // so bridge buffers have no epoch of their own. Outputs are
            // stamped with the current global — RT-fed subtrees cannot seek,
            // so nothing they emit is ever pre-seek.
            loop {
                while let Some(buffer) = bridge.try_pop() {
                    count += 1;

                    match probe_registry.invoke_buffer(&sink_pad, &buffer) {
                        ProbeReturn::Drop | ProbeReturn::Handled => continue,
                        _ => {}
                    }

                    tracers.notify_buffer(&name, &buffer);
                    let result = guard(
                        &name,
                        hybrid_process(&mut element, inline_dispatch, Some(buffer)),
                    )
                    .await;
                    tracers.notify_buffer_processed(&name);

                    match result {
                        Ok(Some(first)) => {
                            // Every buffer of this input, before the next.
                            let mut next = Some(first);
                            while let Some(out) = next {
                                next = element.take_pending();
                                match probe_registry.invoke_buffer(&src_pad, &out) {
                                    ProbeReturn::Drop | ProbeReturn::Handled => continue,
                                    _ => {}
                                }
                                shed.reset();
                                let epoch = own_epoch.load(Ordering::Acquire);
                                let sending = Sending::new(&outputs, Outbound::Buffer(out, epoch))
                                    .bridges(&output_bridges);
                                if !sending.complete(&tracers).await {
                                    // #191: see the channel path.
                                    tracing::info!(
                                        "transform '{name}': all downstream receivers gone, \
                                         stopping"
                                    );
                                    return Ok(());
                                }
                            }
                        }
                        Ok(None) => shed.reset(),
                        // Shed rather than die — see the channel path above.
                        Err(Error::PoolExhausted) => {
                            if let Err(e) = shed.record(&name, &tracers) {
                                return Err(
                                    fail(&name, e, &events, &outputs, &output_bridges).await
                                );
                            }
                        }
                        // #191: see the channel path.
                        Err(Error::Shutdown) => {
                            tracing::info!("transform '{name}': element requested shutdown");
                            broadcast_eos(&outputs).await;
                            for bridge in &output_bridges {
                                bridge.signal_eos();
                            }
                            return Ok(());
                        }
                        Err(e) => {
                            return Err(fail(&name, e, &events, &outputs, &output_bridges).await);
                        }
                    }
                }
                if bridge.is_done() {
                    // Flush
                    match guard(&name, element.flush()).await {
                        Ok(output) => {
                            let buffers = match output {
                                Output::None => vec![],
                                Output::Single(b) => vec![b],
                                Output::Multiple(v) => v,
                            };
                            for buffer in buffers {
                                let epoch = own_epoch.load(Ordering::Acquire);
                                Sending::new(&outputs, Outbound::Buffer(buffer, epoch))
                                    .bridges(&output_bridges)
                                    .complete(&tracers)
                                    .await;
                            }
                        }
                        Err(e) => {
                            tracing::warn!("flush error in '{}': {}", name, e);
                        }
                    }
                    match bridge.take_error() {
                        Some(err) => send_error(&outputs, &output_bridges, &err).await,
                        None => send_eos(&outputs, &output_bridges).await,
                    }
                    break;
                }
                match bridge.data_eventfd().wait_async().await {
                    Ok(()) => {}
                    Err(e) => {
                        tracing::error!("transform '{}': bridge eventfd error: {}", name, e);
                        break;
                    }
                }
            }
        }

        events.send_node_finished(&name, count);
        Ok(())
    }))
}
