//! The sink task: consume, pace against the clock, linger at the end, finish.

use super::*;

/// How a sink task turns a presented timestamp into the pipeline's
/// position, from the Time segment it last saw.
#[derive(Clone, Copy, Default)]
pub(super) struct PositionMap {
    /// Reverse playback (#165): timestamps legitimately decrease.
    pub(super) reverse: bool,
    /// [`SegmentEvent::stream_shift`] of that segment.
    pub(super) shift: i64,
}

/// How long a sink holding for a pause waits before it looks again at what
/// can end the hold. The channel path's drain polls everything this way:
/// the gate, the stop flag, its upstream inbox and its link. The bridge
/// path wakes for the gate and the bridge, and looks only for the stop
/// flag, which wakes nothing (#746).
const HOLD_POLL: Duration = Duration::from_millis(5);

/// Whether a sink holds for the pause: the gate is closed and the run is
/// not winding down. The stop flag outranks the gate (#746), as it does in
/// the sources' loops: a held sink used to leave its hold only when the
/// gate opened, so a run whose flag went up without the un-pause never
/// ended (`Shutdown::is_stopping`).
fn holds_for_pause(pause_rx: &watch::Receiver<bool>, wind_down: &Shutdown) -> bool {
    *pause_rx.borrow() && !wind_down.is_stopping()
}

/// What a sink task knows of the flush generation it is in.
struct Generation {
    /// The newest seek epoch whose flush has arrived (#391), or 0.
    answered: u64,
    /// A flush has arrived and nothing from inside its segment has played
    /// since. While it lasts a held sink sheds what comes before the start
    /// (#950), and keeps the end of the stream for the resume: the viewer
    /// is looking at a picture, not at the end of a run.
    opened: bool,
    /// The Time segment in force, once one has followed the flush.
    segment: Option<SegmentEvent>,
    /// The picture this sink asks the producers for while paused.
    owed: PictureOwed,
}

impl Generation {
    /// A flush of `epoch` arrived. `hop_by_hop` is false in a hybrid run,
    /// where a held sink does as it did before #950.
    fn open(&mut self, epoch: u64, hop_by_hop: bool) {
        self.answered = self.answered.max(epoch);
        self.opened = hop_by_hop;
        self.segment = None;
        self.owed.ask(epoch);
    }

    /// Whether `buffer` ends before the segment starts: what a seek sends
    /// ahead of its target, from the keyframe a decoder needs or the packet
    /// boundary the sound was cut at. Raw media only, which nothing but the
    /// sink is left to use. An encoded packet from there is one a decoder or
    /// a file still needs.
    fn is_lead_in(&self, buffer: &Buffer) -> bool {
        let metadata = buffer.metadata();
        let (Some(segment), Some(pts)) = (&self.segment, metadata.pts.to_option()) else {
            return false;
        };
        // In reverse, a timestamp below the start is the end of the walk.
        if segment.rate <= 0.0 || pts.nanos() as i128 >= segment.start as i128 {
            return false;
        }
        match &metadata.format {
            Some(MediaFormat::VideoRaw(_)) => true,
            // The sinks' own arithmetic: a buffer they would play one sample
            // of is not lead-in.
            Some(MediaFormat::AudioRaw(format)) => match format.bytes_per_frame() {
                0 => false,
                size => {
                    clip_to_segment(segment, pts, buffer.len() / size, format.sample_rate).1 == 0
                }
            },
            Some(MediaFormat::Text(_)) => metadata.duration.to_option().is_some_and(|duration| {
                let end = pts.nanos().saturating_add(duration.nanos());
                duration > ClockTime::ZERO && end as i128 <= segment.start as i128
            }),
            _ => false,
        }
    }
}

/// Whether `buffer` is a raw picture, by its own word.
fn is_picture(buffer: &Buffer) -> bool {
    matches!(buffer.metadata().format, Some(MediaFormat::VideoRaw(_)))
}

/// Tell a held element that the hold is over, once.
///
/// Before anything else it hears or is given, and before its goodbye: a sink
/// that fails, or asks to quit, over the picture it was given while paused is
/// still held then.
fn resume_held(element: &mut Box<DynAsyncElement<'static>>, held: &mut bool) {
    if std::mem::take(held) {
        let _ = element.handle_downstream_event(Event::Resume);
    }
}

/// A sink's run ends in error: its goodbye says why, then the run hears it.
/// Every fatal exit goes this way, the shed limit
/// (`ExecutorConfig::shed_fatal_after`) included (#535): that exit used to
/// return straight away, so an `Mp4FileSink` wrote no `moov`.
async fn fail_sink(
    element: &mut Box<DynAsyncElement<'static>>,
    name: &str,
    e: Error,
    finish_timeout: Duration,
    bus: &BusHandle,
    events: &EventSender,
) -> Error {
    let reason = EndReason::Error(StreamError::new(name.to_string(), e.to_string()));
    finish_sink(element, name, reason, finish_timeout, bus).await;
    events.send_error(e.to_string(), Some(name.to_string()));
    e
}

#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_sink_task(
    name: String,
    node_id: NodeId,
    mut element: Box<DynAsyncElement<'static>>,
    inputs: Vec<InputBranch>,
    input_bridges: Vec<Arc<AsyncRtBridge>>,
    events: EventSender,
    probe_registry: ProbeRegistry,
    tracers: TracerRegistry,
    position: Arc<AtomicU64>,
    own_epoch: Arc<AtomicU64>,
    pause_rx: watch::Receiver<bool>,
    owed: PictureOwed,
    mut ends: EndWatch,
    sync: Option<crate::pipeline::SyncHandle>,
    upstream: Option<UpstreamHop>,
    bus: BusHandle,
    mut shed: ShedTracker,
    finish_timeout: Duration,
    share: TaskGuard,
) -> JoinHandle<Result<()>> {
    // Advance the shared last-presented-PTS cell. `max` keeps it monotonic
    // against decoder reordering; the FlushStop reset is what lets a backwards
    // seek move it backwards.
    //
    // The cell holds **stream time** (#346): the timestamp plus the current
    // segment's shift, which is zero wherever timestamps are positions in
    // the content and is not behind an HLS source.
    fn present(position: &AtomicU64, pts: ClockTime, map: PositionMap) {
        let Some(pts) = pts.to_option() else { return };
        let pts =
            ClockTime::from_nanos((pts.nanos() as i64).saturating_add(map.shift).max(0) as u64);
        if map.reverse {
            // Reverse playback (#165): PTS legitimately decrease; max-only
            // would freeze the reported position at the first frame.
            position.store(pts.nanos(), Ordering::Release);
            return;
        }
        let _ = position.try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            (cur == u64::MAX || pts.nanos() > cur).then_some(pts.nanos())
        });
    }

    /// Deliver one in-band event to the sink element, with the probe and
    /// position bookkeeping the event arms rely on. Shared by the running
    /// loop and the paused drain, so a flushing seek acts identically in
    /// both states.
    ///
    /// No `flush()` call here: a sink's flush *commits* buffered output (an
    /// Mp4FileSink finalizes the file) — the element decides what a
    /// flush-seek means for it.
    fn deliver_sink_event(
        element: &mut Box<DynAsyncElement<'static>>,
        event: Event,
        probe_registry: &ProbeRegistry,
        sink_pad: &crate::pipeline::probe::PadRef,
        position: &AtomicU64,
        map: &mut PositionMap,
        generation: &mut Generation,
        hop_by_hop: bool,
    ) {
        // The newest seek whose flush has reached this sink (#391), before
        // any probe can swallow the event: the ledger asks about the flush
        // having *arrived*, not about the element having seen it.
        if let Event::FlushStop(stop) = &event {
            generation.open(stop.epoch, hop_by_hop);
        }
        match probe_registry.invoke_event(sink_pad, &event, true) {
            ProbeReturn::Drop | ProbeReturn::Handled => return,
            _ => {}
        }
        match &event {
            Event::FlushStop(_) => {
                // Forget the pre-seek position; the Segment that follows
                // re-anchors it, and `present`'s max() starts fresh there.
                position.store(u64::MAX, Ordering::Release);
            }
            Event::Segment(seg) if seg.format == crate::event::SegmentFormat::Time => {
                // Reverse playback (#165) starts at the range's top.
                map.reverse = seg.rate < 0.0;
                map.shift = seg.stream_shift();
                let anchor = if map.reverse && seg.stop >= 0 {
                    seg.stop
                } else {
                    seg.start.max(0)
                };
                let anchor = anchor.saturating_add(map.shift).max(0) as u64;
                position.store(anchor, Ordering::Release);
                generation.segment = Some(seg.clone());
            }
            _ => {}
        }
        let _ = element.handle_downstream_event(event);
    }

    let wind_down = share.wind_down();
    tokio::spawn(reporting(share, async move {
        let inline_dispatch = element.dispatches_inline();
        tracing::debug!("sink '{}' started", name);
        events.send_node_started(&name);

        let sink_pad = crate::pipeline::probe::PadRef::sink(node_id);
        let mut count: u64 = 0;
        // #221: which of the seven exits this task took. The two `return`
        // paths say goodbye where they stand; every `break` records it here
        // and the tail below does it once.
        let mut end_reason: Option<EndReason> = None;

        let n_inputs = inputs.len();
        tracing::debug!("sink '{}': {} inputs", name, n_inputs);
        if let Some(mut rx) = inputs.into_iter().next() {
            // Split the hop: tokio recv needs `&mut rx` while the parents
            // list stays shared with the handler calls.
            let (mut up_rx, up_parents, up_marker) = match upstream {
                Some(hop) => (Some(hop.rx), hop.parents, hop.marker),
                None => (None, Vec::new(), None),
            };
            let mut last_seek_epoch: u64 = 0;
            // Reverse playback (#165) and the stream-time shift (#346), from
            // the current segment.
            let mut position_map = PositionMap::default();
            // #163 phase B: set when this element converts a seek into another
            // format and forwards it upstream; cleared when the completion is
            // reported in the format the application asked in.
            let mut pending_translation: Option<PendingTranslation> = None;
            let mut generation = Generation {
                answered: 0,
                opened: false,
                segment: None,
                owed,
            };
            // #391: a message taken while holding the end, to go round again.
            let mut replay: Option<Message> = None;
            // Whether the element was told `Pause` and not yet `Resume`. A
            // picture taken while paused goes through the buffer arm below
            // with this set, so the two are told once per transition.
            let mut held = false;
            // The pause gate, which a parked sink also waits on (#615); shut
            // when the executor drops its end, so it never wakes in a loop.
            //
            // The loop head and the paused drain read the gate with
            // `borrow()`, which does not mark the value seen (#706). So after
            // a pause noticed at the head, or a resume seen by the drain, the
            // next `changed()` returns at once and the loop goes round one
            // extra time before it parks. That is expected and harmless: the
            // round reads the gate again and finds nothing new.
            // `borrow_and_update()` would save the round (a send after the
            // mark still wakes `changed()`), but nothing here depends on it:
            // every round reads the gate afresh, whatever woke it.
            let mut pause_rx = pause_rx;
            let mut pause_open = true;
            // Standard path: read from the link channel
            loop {
                wind_down.hold_if_cut().await;
                // Runtime pause (#156). Gating only the producers leaves the
                // queued stream ahead of this sink playing out (~2.6 s of
                // audio on a real pipeline), so the sink holds too: tell the
                // element once (AlsaSink silences its device), then drain
                // until resume. Stale-epoch buffers drop (a seek can land
                // while paused), events act immediately (its FlushStart must
                // silence the device now, not at resume), and the first
                // fresh buffer is *stashed*, because pause is not flush: it
                // replays right after resume. Eos/Error end the hold: a run
                // that has ended stays ended, paused or not. An Eos does so
                // once every sink of the graph has its own: until then a
                // seek can bring this one back (`ends.rs`).
                //
                // A flush changes what is held for (#950). A sink of raw
                // video then owes its viewer the picture of the new
                // position: it asks for one (`PictureOwed`, which the
                // producers above read), takes the first from inside the
                // segment out of the hold and consumes it as any other, and
                // holds again. What comes before the segment is shed as it
                // arrives, in every sink: held, it would fill the links, and
                // a demuxer that feeds the sound and the pictures from one
                // task would never get to the picture. And the end of the
                // stream waits for the resume, so that a step to the last
                // picture does not end the run in front of its viewer.
                //
                // The stop flag ends the hold (#746), as in the producer
                // loops: a run winding down is not held, gate open or not.
                // With a buffer stashed the drain reads nothing behind it,
                // so the end of the stream the sources send on seeing the
                // flag would wait behind the stash for a gate that may not
                // open (an RT element that quits raises the flag and opens
                // none). The flag is read at the loop head as well: otherwise
                // a gate left closed would bring the loop back into the
                // drain every round, telling the element `Pause` and
                // `Resume` with nothing in between.
                //
                // A sink parked on an idle channel wakes for the gate as well
                // (#615). It used to see the gate only with the next message,
                // which it consumed first.
                if !holds_for_pause(&pause_rx, &wind_down) {
                    resume_held(&mut element, &mut held);
                }
                let msg = if let Some(msg) = replay.take() {
                    Some(msg)
                } else if holds_for_pause(&pause_rx, &wind_down) {
                    if !held {
                        held = true;
                        let _ = element.handle_downstream_event(Event::Pause);
                    }
                    let mut stashed: Option<Message> = None;
                    let mut picture: Option<Message> = None;
                    let mut closed = false;
                    while holds_for_pause(&pause_rx, &wind_down) {
                        // Upstream events must keep moving while paused — a
                        // seek lands during pause by design (#71), and since
                        // #163 its path runs through this sink.
                        if let Some(rx_up) = up_rx.as_mut() {
                            while let Ok(event) = rx_up.try_recv() {
                                let _ = handle_upstream_hop(
                                    &name,
                                    &mut element,
                                    &event,
                                    &[],
                                    &sink_pad,
                                    &probe_registry,
                                    &own_epoch,
                                    &bus,
                                    &up_parents,
                                    up_marker.as_ref(),
                                    &mut last_seek_epoch,
                                    false,
                                    &mut pending_translation,
                                    None,
                                    None,
                                    &tracers,
                                )
                                .await;
                            }
                        }
                        // A flush on its way here (#531): a node above has
                        // handled a seek with one, for a seek this sink sent
                        // on or one that began above it, and the seek ledger
                        // says so. Until it arrives, every buffer here was
                        // sent ahead of it, and the flush would discard it,
                        // so it is discarded now: held, it would keep the
                        // links full, and the flush would queue behind it
                        // until the resume. So is the end of the stream the
                        // seek goes back from. A seek that has not been
                        // answered yet discards nothing (#606): a task
                        // parked on a full link reads its inbox while it
                        // waits (`Sending`), so the seek gets where it is
                        // answered without room being made for it, and if
                        // it is refused, or passed on as one that does not
                        // flush, nothing was lost (see
                        // `a_seek_refused_while_paused_loses_nothing`). A
                        // second seek sent before the first flush came is
                        // the ledger's to answer, not this loop's.
                        let flush_coming = up_marker.as_ref().is_some_and(|marker| {
                            marker.flush_under_way(generation.answered).is_some()
                        });
                        // A run that has ended stays ended, paused or not,
                        // unless a seek's viewer is still looking, or
                        // another sink is not at its end. An end that waits
                        // for the resume, or that a flush is about to take
                        // back, is not counted as one: the others would
                        // leave on the strength of it.
                        match stashed {
                            Some(Message::Error(_)) => break,
                            Some(Message::Eos) if !generation.opened => {
                                if !flush_coming {
                                    ends.reached();
                                }
                                if !ends.others_playing() {
                                    break;
                                }
                            }
                            _ => {}
                        }
                        if flush_coming {
                            if matches!(stashed, Some(Message::Buffer(..))) {
                                count += 1;
                                tracers.notify_drop(&name);
                            }
                            stashed = None;
                            ends.reopened();
                        }
                        // Holding a fresh buffer: stop draining (its
                        // successors keep FIFO order in the channel) and
                        // just wait for resume, or the stop flag.
                        if stashed.is_some() {
                            tokio::time::sleep(HOLD_POLL).await;
                            continue;
                        }
                        // Woken by what arrives, not only by the poll: the
                        // run up to a seek's target can be hundreds of
                        // buffers through a link of a few.
                        let Ok(message) = tokio::time::timeout(HOLD_POLL, rx.recv()).await else {
                            continue;
                        };
                        match message {
                            Some(Message::Buffer(buffer, epoch)) => {
                                if flush_coming || rx.is_stale(epoch, &own_epoch) {
                                    count += 1;
                                    tracers.notify_drop(&name);
                                } else if generation.opened && generation.is_lead_in(&buffer) {
                                    // Clipped, as the element would: not a
                                    // drop.
                                    count += 1;
                                } else if generation.owed.is_asked() && is_picture(&buffer) {
                                    picture = Some(Message::Buffer(buffer, epoch));
                                    break;
                                } else {
                                    generation.owed.settle();
                                    stashed = Some(Message::Buffer(buffer, epoch));
                                }
                            }
                            Some(Message::Event(event)) => {
                                deliver_sink_event(
                                    &mut element,
                                    event,
                                    &probe_registry,
                                    &sink_pad,
                                    &position,
                                    &mut position_map,
                                    &mut generation,
                                    up_marker.is_some(),
                                );
                            }
                            Some(terminal) => {
                                // No picture is coming any more, only a seek.
                                generation.owed.settle();
                                stashed = Some(terminal);
                            }
                            // Every sender is gone, and the queue is empty.
                            None => {
                                closed = true;
                                break;
                            }
                        }
                    }
                    if let Some(picture) = picture {
                        // Consumed while held, and the hold goes on after.
                        wind_down.hold_if_cut().await;
                        Some(picture)
                    } else {
                        resume_held(&mut element, &mut held);
                        match stashed {
                            // An abort un-pauses before it cancels the tasks,
                            // so the drain can end under a cut: the held
                            // message waits for the cancel like any other
                            // (#400).
                            Some(m) => {
                                wind_down.hold_if_cut().await;
                                Some(m)
                            }
                            // Closed: `None`, for the teardown arm.
                            None if closed => None,
                            // Nothing held: round again, to the wait that
                            // also reads the upstream inbox and the gate. A
                            // bare `recv()` here left a seek sent after the
                            // resume waiting for data that would come only
                            // after it.
                            None => continue,
                        }
                    }
                } else if up_rx.is_some() {
                    // Upstream events enter the graph here (#163): the sink
                    // is the dispatch point, offering each event to its
                    // element and forwarding unhandled ones toward the
                    // sources. `biased` polls the inbox first so control
                    // outruns queued data; both receives are cancel-safe, so
                    // the losing branch simply resumes next iteration.
                    // The gate's arm answers `None`: round again, to the
                    // paused drain above if the gate closed.
                    let incoming = {
                        let rx_up = up_rx.as_mut().expect("checked above");
                        tokio::select! {
                            biased;
                            ev = rx_up.recv() => Some(Incoming::Upstream(ev)),
                            changed = pause_rx.changed(), if pause_open => {
                                pause_open = changed.is_ok();
                                None
                            }
                            msg = rx.recv() => Some(Incoming::Data(msg)),
                        }
                    };
                    let Some(incoming) = incoming else {
                        continue;
                    };
                    match incoming {
                        Incoming::Upstream(Some(event)) => {
                            let _ = handle_upstream_hop(
                                &name,
                                &mut element,
                                &event,
                                &[],
                                &sink_pad,
                                &probe_registry,
                                &own_epoch,
                                &bus,
                                &up_parents,
                                up_marker.as_ref(),
                                &mut last_seek_epoch,
                                false,
                                &mut pending_translation,
                                None,
                                None,
                                &tracers,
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
                } else if pause_open {
                    let msg = tokio::select! {
                        biased;
                        changed = pause_rx.changed() => {
                            pause_open = changed.is_ok();
                            None
                        }
                        msg = rx.recv() => Some(msg),
                    };
                    let Some(msg) = msg else {
                        continue;
                    };
                    msg
                } else {
                    rx.recv().await
                };
                match msg {
                    Some(Message::Buffer(buffer, epoch)) => {
                        count += 1;
                        tracing::debug!("sink '{}': received buffer {}", name, count);
                        // Pre-seek data: queued ahead of the flush trio, shed
                        // at receive speed instead of presented (#157).
                        if rx.is_stale(epoch, &own_epoch) {
                            tracers.notify_drop(&name);
                            continue;
                        }
                        // So is this (#956), and the producer next to this
                        // sink does not know yet: a decoder parked on the
                        // full link here has not taken the flush, and its
                        // old pictures would each be held until their time,
                        // with the flush behind them. Judged by the epoch
                        // the buffer was made in, and not by a flush being
                        // on its way: one that gets lost must not cost the
                        // rest of the run.
                        //
                        // `flushed` first, a plain load: the walk up the
                        // graph is for the moments after a seek.
                        if let (Some(sync), Some(marker)) = (&sync, &up_marker)
                            && sync.flushed() > generation.answered
                            && marker
                                .flush_under_way(generation.answered)
                                .is_some_and(|flush| epoch < flush)
                        {
                            tracers.notify_drop(&name);
                            continue;
                        }
                        // The element clips it, and goes on waiting for the
                        // seek's first buffer.
                        let lead_in = generation.is_lead_in(&buffer);
                        if !lead_in && !held {
                            generation.opened = false;
                        }
                        match probe_registry.invoke_buffer(&sink_pad, &buffer) {
                            ProbeReturn::Drop | ProbeReturn::Handled => {
                                if !lead_in {
                                    generation.owed.settle();
                                }
                                continue;
                            }
                            _ => {}
                        }
                        tracers.notify_buffer(&name, &buffer);
                        let pts = buffer.metadata().pts;
                        match guard(
                            &name,
                            hybrid_process(&mut element, inline_dispatch, Some(buffer)),
                        )
                        .await
                        {
                            Ok(_) => {
                                shed.reset();
                                tracers.notify_buffer_processed(&name);
                                present(&position, pts, position_map);
                                if !lead_in {
                                    generation.owed.settle();
                                }
                            }
                            // Same rule as the transform arm (gotcha 13): a sink
                            // that allocates — an encoder-backed sink, a sink
                            // with its own output arena — sheds the frame
                            // instead of killing a live pipeline. A
                            // picture still owed is asked for again.
                            Err(Error::PoolExhausted) => {
                                if let Err(e) = shed.record(&name, &tracers) {
                                    resume_held(&mut element, &mut held);
                                    return Err(fail_sink(
                                        &mut element,
                                        &name,
                                        e,
                                        finish_timeout,
                                        &bus,
                                        &events,
                                    )
                                    .await);
                                }
                            }
                            // #191: a cooperative shutdown request (the user
                            // closed the display window) is not a failure —
                            // wind the whole run down and exit clean; the run
                            // ends EndReason::Eos once the cascade drains.
                            Err(Error::Shutdown) => {
                                tracing::info!("sink '{name}': element requested shutdown");
                                resume_held(&mut element, &mut held);
                                // A cooperative shutdown ends the run as Eos
                                // (#191), so that is what the goodbye says.
                                finish_sink(
                                    &mut element,
                                    &name,
                                    EndReason::Eos,
                                    finish_timeout,
                                    &bus,
                                )
                                .await;
                                wind_down.begin();
                                return Ok(());
                            }
                            Err(e) => {
                                resume_held(&mut element, &mut held);
                                return Err(fail_sink(
                                    &mut element,
                                    &name,
                                    e,
                                    finish_timeout,
                                    &bus,
                                    &events,
                                )
                                .await);
                            }
                        }
                        // #184: a sink is the natural QoS origin — poll for
                        // an event it wants to send upstream. Routed toward
                        // the sources on the #163 transport; QoS is also
                        // mirrored onto the bus here, the single point where
                        // sink-originated traffic surfaces.
                        while let Some(event) = element.take_upstream_event() {
                            if let Event::Qos(qos) = &event {
                                bus.post_qos(qos);
                            }
                            if up_parents.is_empty() {
                                tracing::debug!(
                                    "sink '{name}': originated {} with no upstream peer",
                                    event.name()
                                );
                            } else {
                                forward_to_parents(&up_parents, &event, &bus);
                            }
                        }
                    }
                    Some(Message::Event(event)) => {
                        deliver_sink_event(
                            &mut element,
                            event,
                            &probe_registry,
                            &sink_pad,
                            &position,
                            &mut position_map,
                            &mut generation,
                            up_marker.is_some(),
                        );
                    }
                    Some(Message::Eos) => {
                        // #391: a flushing seek this sink sent upstream may
                        // still come back as a flush — the seek and the end
                        // passed each other on the way, and the source
                        // that took the seek is restarting. Until the
                        // ledger says it will not, this end is not the end.
                        //
                        // And when it is, the element hears so, but the sink
                        // stays while another sink of the graph plays (#950,
                        // #953, `ends.rs`): a seek is still possible then,
                        // and its flush has to find this one.
                        //
                        // A pause while it waits here is not told to the
                        // element. It has nothing left to hold back, and a
                        // sound sink has let its clock go: freezing that one
                        // and unfreezing it would move it on by the length
                        // of the pause, which `PausableClock` takes out of
                        // the pipeline's time already.
                        let backstop = tokio::time::sleep(HOLD_BACKSTOP);
                        tokio::pin!(backstop);
                        let mut holding = false;
                        let mut unanswered = false;
                        let mut told = false;
                        let reopened = loop {
                            let ledger = up_marker.as_ref().map(SeekMarker::changed);
                            let awaited = up_marker
                                .as_ref()
                                .is_some_and(|marker| marker.awaits_flush(generation.answered));
                            unanswered &= awaited;
                            let awaited = awaited && !unanswered;
                            // One a seek is to take back is not an end the
                            // others may leave on.
                            if awaited {
                                ends.reopened();
                            } else {
                                ends.reached();
                            }
                            let sinks = ends.changed();
                            if awaited {
                                if !std::mem::replace(&mut holding, true) {
                                    tracing::debug!(
                                        "sink '{name}': holding the end of the stream for a seek"
                                    );
                                    // From now: this sink may have been here
                                    // for longer than that already.
                                    backstop
                                        .as_mut()
                                        .reset(tokio::time::Instant::now() + HOLD_BACKSTOP);
                                }
                            } else {
                                holding = false;
                                if !std::mem::replace(&mut told, true) {
                                    tracing::debug!("sink '{}': EOS after {}", name, count);
                                    // Deliver EOS to the element so sinks with
                                    // external consumers (AppSink) can unblock
                                    // them.
                                    let _ =
                                        element.handle_downstream_event(crate::event::Event::Eos);
                                }
                                if !ends.others_playing() {
                                    break None;
                                }
                            }
                            tokio::select! {
                                biased;
                                event = next_upstream(&mut up_rx) => match event {
                                    Some(event) => {
                                        let _ = handle_upstream_hop(
                                            &name,
                                            &mut element,
                                            &event,
                                            &[],
                                            &sink_pad,
                                            &probe_registry,
                                            &own_epoch,
                                            &bus,
                                            &up_parents,
                                            up_marker.as_ref(),
                                            &mut last_seek_epoch,
                                            false,
                                            &mut pending_translation,
                                            None,
                                            None,
                                            &tracers,
                                        )
                                        .await;
                                    }
                                    None => up_rx = None,
                                },
                                msg = rx.recv() => match msg {
                                    Some(Message::Eos) => {}
                                    // The flush, as a rule: whatever it
                                    // is, the run goes on with it.
                                    other => break other,
                                },
                                () = async {
                                    match ledger {
                                        Some(changed) => changed.await,
                                        None => std::future::pending().await,
                                    }
                                } => {}
                                () = sinks => {}
                                () = &mut backstop, if awaited => {
                                    bus.post_warning(
                                        format!(
                                            "sink '{name}': a seek sent before the end \
                                             of the stream was not answered in {}s; ending",
                                            HOLD_BACKSTOP.as_secs()
                                        ),
                                        None,
                                    );
                                    unanswered = true;
                                }
                            }
                        };
                        if let Some(msg) = reopened {
                            ends.reopened();
                            replay = Some(msg);
                            continue;
                        }
                        end_reason = Some(EndReason::Eos);
                        break;
                    }
                    Some(Message::Error(err)) => {
                        // The whole point of #85: the consumer learns the
                        // pipeline *failed*, not that the stream ended.
                        tracing::error!("sink '{}': upstream failed: {}", name, err);
                        end_reason = Some(EndReason::Error(err.clone()));
                        let _ = element.handle_downstream_event(crate::event::Event::Error(err));
                        break;
                    }
                    None => {
                        // Upstream now sends a terminal message before dropping
                        // its sender, so a bare close means the pipeline was
                        // aborted rather than that it ended.
                        tracing::debug!("sink '{}': channel closed after {}", name, count);
                        // The in-band event stays `Eos` — `Event` has no
                        // aborted variant and an AppSink consumer must still
                        // be released — but `finish()` is told the truth
                        // (#221), because that is the reason the executor
                        // itself will record.
                        let _ = element.handle_downstream_event(crate::event::Event::Eos);
                        end_reason = Some(EndReason::Aborted);
                        break;
                    }
                }
            }
        } else if let Some(bridge) = input_bridges.into_iter().next() {
            // Bridge path: read from RT→Async bridge. Observability mirrors the
            // channel path above; it used to be missing here entirely.
            //
            // Runtime pause holds this path too (#658): it had no gate, so
            // what was queued in the bridge played out after `pause()`. The
            // element is told `Pause` and `Resume` once per transition, as on
            // the channel path, and nothing is popped in between: what
            // arrives waits in the bridge, in order, and a full bridge holds
            // the RT thread's transforms back (`RtNodes::blocked`), so there
            // is no stash and nothing is dropped — at the end of the stream
            // too, where the thread's wait for room does not count paused
            // time (`RtConfig::end_of_stream_drain`). A bridge carries no
            // events and no epochs, so there is no seek here to discard for
            // either.
            // The end of the stream ends the hold, as on the channel path:
            // an RT thread that has finished and an empty bridge end the run,
            // paused or not; buffers still in the bridge wait for the resume.
            // The stop flag ends it too (#746), as on the channel path: a run
            // winding down is not held, gate open or not. Raising the flag
            // wakes neither the gate nor the bridge, so a held sink also
            // looks every `HOLD_POLL`: with the bridge full and the RT
            // thread's transforms held back by it, nothing else would come.
            //
            // A sink parked on an empty bridge wakes for the gate as well
            // (#615's case on this path). The gate is read with `borrow()`,
            // as on the channel path: the first `changed()` after a
            // transition returns at once, and the loop goes round once more
            // (#706).
            let mut pause_rx = pause_rx;
            let mut pause_open = true;
            // Whether the element was told `Pause` and not yet `Resume`.
            let mut held = false;
            loop {
                let paused = holds_for_pause(&pause_rx, &wind_down);
                if paused != held {
                    held = paused;
                    let event = if held { Event::Pause } else { Event::Resume };
                    let _ = element.handle_downstream_event(event);
                }
                // An abort un-pauses before it cancels the tasks, so a resume
                // can come under a cut: what is in the bridge waits for the
                // cancel like anything else (#400).
                wind_down.hold_if_cut().await;
                // Drain what is there: not while the element is held, and
                // not past a pause that lands meanwhile. `held` as well as
                // the gate, because a resume landing after the read above
                // has not been told to the element yet.
                while !held
                    && !holds_for_pause(&pause_rx, &wind_down)
                    && let Some(buffer) = bridge.try_pop()
                {
                    // The drain never waits, so a cut lands only here.
                    wind_down.hold_if_cut().await;
                    count += 1;
                    match probe_registry.invoke_buffer(&sink_pad, &buffer) {
                        ProbeReturn::Drop | ProbeReturn::Handled => continue,
                        _ => {}
                    }
                    tracers.notify_buffer(&name, &buffer);
                    let pts = buffer.metadata().pts;
                    let result = guard(
                        &name,
                        hybrid_process(&mut element, inline_dispatch, Some(buffer)),
                    )
                    .await;
                    tracers.notify_buffer_processed(&name);
                    match result {
                        Ok(_) => {
                            shed.reset();
                            // RT bridges carry no events, so no segment can
                            // flip this path into reverse.
                            present(&position, pts, PositionMap::default());
                        }
                        // Mirrors the channel path: arena exhaustion is flow
                        // control, not failure.
                        Err(Error::PoolExhausted) => {
                            if let Err(e) = shed.record(&name, &tracers) {
                                return Err(fail_sink(
                                    &mut element,
                                    &name,
                                    e,
                                    finish_timeout,
                                    &bus,
                                    &events,
                                )
                                .await);
                            }
                        }
                        // #191: see the channel path.
                        Err(Error::Shutdown) => {
                            tracing::info!("sink '{name}': element requested shutdown");
                            // See the channel path.
                            finish_sink(&mut element, &name, EndReason::Eos, finish_timeout, &bus)
                                .await;
                            wind_down.begin();
                            return Ok(());
                        }
                        Err(e) => {
                            return Err(fail_sink(
                                &mut element,
                                &name,
                                e,
                                finish_timeout,
                                &bus,
                                &events,
                            )
                            .await);
                        }
                    }
                }
                // Check if we're done (EOS + empty)
                if bridge.is_done() {
                    // The end ends a hold, and the element hears the resume
                    // first, as a paused channel sink's does.
                    if held {
                        let _ = element.handle_downstream_event(Event::Resume);
                    }
                    // Same distinction as the channel path: an RT producer that
                    // failed left a reason on the bridge, and reporting a clean
                    // EOS instead would re-hide it for hybrid pipelines.
                    let event = match bridge.take_error() {
                        Some(err) => {
                            tracing::error!("sink '{}': upstream RT failed: {}", name, err);
                            crate::event::Event::Error(err)
                        }
                        None => {
                            tracing::info!("sink '{}': bridge EOS after {} buffers", name, count);
                            crate::event::Event::Eos
                        }
                    };
                    end_reason = Some(match &event {
                        crate::event::Event::Error(err) => EndReason::Error(err.clone()),
                        _ => EndReason::Eos,
                    });
                    let _ = element.handle_downstream_event(event);
                    break;
                }
                // Wait for more data, the end of the stream, or the gate, and
                // while held for the stop flag too. The waits are cancel-safe:
                // the eventfd is read only once it is readable, and the losing
                // ones resume next round.
                let woke = tokio::select! {
                    biased;
                    changed = pause_rx.changed(), if pause_open => {
                        pause_open = changed.is_ok();
                        Ok(())
                    }
                    woke = bridge.data_eventfd().wait_async() => woke,
                    () = tokio::time::sleep(HOLD_POLL), if held => Ok(()),
                };
                if let Err(e) = woke {
                    tracing::error!("sink '{}': bridge eventfd error: {}", name, e);
                    end_reason = Some(EndReason::Error(StreamError::new(
                        name.clone(),
                        format!("bridge eventfd error: {e}"),
                    )));
                    break;
                }
            }
        }

        if let Some(reason) = end_reason {
            finish_sink(&mut element, &name, reason, finish_timeout, &bus).await;
        }

        events.send_node_finished(&name, count);
        Ok(())
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{AudioFormat, PixelFormat, SampleFormat, TextCodec, VideoCodec};
    use crate::memory::SharedArena;
    use crate::metadata::Metadata;

    fn ms(n: u64) -> ClockTime {
        ClockTime::from_millis(n)
    }

    /// A buffer of `len` bytes.
    fn buffer(len: usize, metadata: Metadata) -> Buffer {
        let arena = SharedArena::new(len, 1).unwrap();
        let slot = arena.acquire().unwrap();
        Buffer::new(crate::buffer::MemoryHandle::with_len(slot, len), metadata)
    }

    fn at(pts: ClockTime, format: Option<MediaFormat>) -> Metadata {
        let mut metadata = Metadata::new();
        metadata.pts = pts;
        metadata.format = format;
        metadata
    }

    fn picture(pts: ClockTime) -> Buffer {
        let mut metadata = at(pts, None);
        metadata.set_video_dims(16, 16, PixelFormat::Rgba);
        buffer(16 * 16 * 4, metadata)
    }

    /// 10 ms of sound.
    fn sound(pts: ClockTime) -> Buffer {
        let format = AudioFormat::new(48_000, 2, SampleFormat::S16Le);
        buffer(480 * 4, at(pts, Some(MediaFormat::AudioRaw(format))))
    }

    fn text(pts: ClockTime, duration: ClockTime) -> Buffer {
        let mut metadata = at(pts, Some(MediaFormat::Text(TextCodec::Utf8)));
        metadata.duration = duration;
        buffer(8, metadata)
    }

    fn from(start: u64, rate: f64) -> Generation {
        let mut segment = SegmentEvent::new_time(ms(start), None);
        segment.rate = rate;
        Generation {
            answered: 16,
            opened: true,
            segment: Some(segment),
            owed: PictureOwed::new(None),
        }
    }

    #[test]
    fn a_picture_before_the_start_is_lead_in() {
        let generation = from(1_000, 1.0);
        assert!(generation.is_lead_in(&picture(ms(960))));
        assert!(!generation.is_lead_in(&picture(ms(1_000))));
        assert!(!generation.is_lead_in(&picture(ms(1_040))));
        assert!(!generation.is_lead_in(&picture(ClockTime::NONE)));
    }

    /// One sample inside the segment is one the sink plays.
    #[test]
    fn sound_is_lead_in_only_when_none_of_it_plays() {
        let generation = from(1_000, 1.0);
        assert!(generation.is_lead_in(&sound(ms(980))));
        assert!(generation.is_lead_in(&sound(ms(990))), "ends at the start");
        assert!(!generation.is_lead_in(&sound(ms(991))), "straddles it");
        assert!(!generation.is_lead_in(&sound(ms(1_000))));
    }

    #[test]
    fn a_subtitle_is_lead_in_only_when_it_is_known_to_be_over() {
        let generation = from(1_000, 1.0);
        assert!(generation.is_lead_in(&text(ms(500), ms(500))));
        assert!(!generation.is_lead_in(&text(ms(500), ms(600))));
        for unknown in [ClockTime::ZERO, ClockTime::NONE] {
            assert!(!generation.is_lead_in(&text(ms(500), unknown)));
        }
    }

    #[test]
    fn what_is_not_raw_or_has_no_start_is_never_lead_in() {
        let packet = buffer(8, at(ms(0), Some(MediaFormat::Video(VideoCodec::H264))));
        assert!(!from(1_000, 1.0).is_lead_in(&packet));
        assert!(!from(1_000, 1.0).is_lead_in(&buffer(8, at(ms(0), None))));
        assert!(!from(1_000, -1.0).is_lead_in(&picture(ms(960))), "reverse");
        let mut unanchored = from(1_000, 1.0);
        unanchored.segment = None;
        assert!(!unanchored.is_lead_in(&picture(ms(960))));
    }
}
