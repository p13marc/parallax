//! Events travelling upstream: a seek's hop from task to task, its translation
//! mid-graph, and what a hop reports back.

use super::*;

/// What one [`handle_upstream_hop`] call did, for the caller's bookkeeping.
pub(super) struct HopOutcome {
    /// A Segment was emitted — the caller suppresses its lazy initial one.
    pub(super) segment_emitted: bool,
    /// This task ran a seek to completion (the `Handled` arm).
    pub(super) handled_seek: Option<HandledSeek>,
}

impl HopOutcome {
    pub(super) const NONE: Self = Self {
        segment_emitted: false,
        handled_seek: None,
    };
}

/// The facts of a seek this task just handled, kept for segment bookkeeping.
pub(super) struct HandledSeek {
    pub(super) seqnum: u64,
    pub(super) format: crate::event::SegmentFormat,
    pub(super) flags: crate::event::SeekFlags,
    pub(super) stop: Option<u64>,
}

/// A SEGMENT-flagged seek this producing task is playing out (#165).
///
/// When produce() reaches Eos while one is active, the task posts
/// [`MessageKind::SegmentDone`](crate::pipeline::bus::MessageKind::SegmentDone)
/// once instead of broadcasting EOS, then idles (control still drains) so
/// the application's follow-up seek — non-flushing SEGMENT back to the
/// start for a gapless loop — finds a live producer. `PipelineHandle::stop`
/// still tears down cleanly via the loop's stop check.
pub(super) struct ActiveSegmentSeek {
    pub(super) seqnum: u64,
    pub(super) format: crate::event::SegmentFormat,
    pub(super) stop: Option<u64>,
    pub(super) done_posted: bool,
}

/// Fold a hop's outcome into the task's active-SEGMENT-seek state: any
/// newly handled seek replaces the previous one (SEGMENT keeps the segment
/// discipline armed, a plain seek disarms it).
pub(super) fn track_segment_seek(outcome: &HopOutcome, active: &mut Option<ActiveSegmentSeek>) {
    if let Some(hs) = &outcome.handled_seek {
        *active = hs
            .flags
            .contains(crate::event::SeekFlags::SEGMENT)
            .then_some(ActiveSegmentSeek {
                seqnum: hs.seqnum,
                format: hs.format,
                stop: hs.stop,
                done_posted: false,
            });
    }
}

/// Probe-then-broadcast for an event emitted on a src pad: src-pad probes see
/// each emitted event, and Drop/Handled suppresses the emission.
pub(super) async fn emit_event(
    outputs: &[OutputBranch],
    src_pad: &crate::pipeline::probe::PadRef,
    probes: &ProbeRegistry,
    event: Event,
) {
    if let Some(event) = src_probed(src_pad, probes, event) {
        broadcast_event(outputs, &event).await;
    }
}

/// An event about to be emitted on a src pad, past that pad's probes: `None`
/// when one drops or handles it. For an emission that goes through a
/// [`Sending`] rather than [`emit_event`].
pub(super) fn src_probed(
    src_pad: &crate::pipeline::probe::PadRef,
    probes: &ProbeRegistry,
    event: Event,
) -> Option<Event> {
    match probes.invoke_event(src_pad, &event, true) {
        ProbeReturn::Drop | ProbeReturn::Handled => None,
        _ => Some(event),
    }
}

/// One node's upstream-event connectivity (#163): the receiving end of its
/// unbounded inbox plus its parents' inbox senders. Upstream events enter
/// the graph at the sinks and travel hop-by-hop toward the sources; a node
/// that does not handle an event forwards it to every parent.
///
/// The inboxes are **unbounded** as a correctness choice, not convenience:
/// an upstream send from task A to its parent B can coincide with B being
/// parked waiting for room in A's full data channel. A bounded upstream
/// inbox would close that cycle into a deadlock; unbounded sends never
/// await, so the cycle cannot form. Control events are rare and small. A
/// task parked that way reads its inbox meanwhile ([`Sending`], #606), and
/// so does the segment that answers a queued seek (#892), but the flush trio
/// it sends from inside [`handle_upstream_hop`] waits plainly.
pub(super) struct UpstreamHop {
    pub(super) rx: tokio::sync::mpsc::UnboundedReceiver<Event>,
    /// `(parent name, parent inbox)` — the async-spawned upstream peers.
    pub(super) parents: Vec<(String, tokio::sync::mpsc::UnboundedSender<Event>)>,
    /// This node's line in the pipeline's [`SeekLedger`] (#391): what it
    /// did with each seek, for a sink deciding whether the end of the
    /// stream it holds is the end. Dropped with the task, which tells the
    /// ledger the node has finished. `None` off the hop-by-hop route.
    pub(super) marker: Option<SeekMarker>,
}

/// A seek this task converted into another format and forwarded upstream
/// (#163 phase B), held until the upstream flush comes back down so the
/// completion can be reported in the format the application asked in.
pub(super) struct PendingTranslation {
    pub(super) seqnum: u64,
    /// The format the application seeked in (the outward one).
    pub(super) format: SegmentFormat,
    /// The original seek's rate — the fed demuxer's re-anchored pad
    /// segments must carry it or trick play dies at the translation (#165).
    pub(super) rate: f64,
    /// Whether the original seek flushes. A non-flushing translation gets
    /// no FlushStop back from the source, so the fed demuxer clears its
    /// pad-anchor set itself and accumulates `base` (#165).
    pub(super) flushing: bool,
    /// The original seek's absolute stop, when it set one.
    pub(super) stop: Option<u64>,
    /// The original seek's absolute target, when it had one (#265). It is
    /// what the demuxer's pads re-anchor around: one origin for the node,
    /// so the offset *between* its streams survives the translation.
    pub(super) target: Option<u64>,
    /// Whether this task owes the application a `SeekDone`.
    ///
    /// It does when it changed the seek's format: the source then completes
    /// in a format nobody asked in. It does not when the replacement is in
    /// the same format (#346 — a seek passed on with its flags changed):
    /// the source's completion already answers the question, and a second
    /// one under the same seqnum and format could not be told from it.
    pub(super) announce: bool,
    /// The format the replacement went upstream in. A source that handles
    /// it answers with a segment in that format; a segment in another one
    /// is not that answer.
    pub(super) forwarded: SegmentFormat,
    /// The epoch of the seek that went upstream, and whether its flush has
    /// come back down. A flushing seek's answer is the segment *behind* its
    /// `FlushStop`; one that arrives ahead of it was already on its way —
    /// the source's opening segment, when the seek overtook it — and is
    /// the old timeline's, not the answer.
    pub(super) epoch: u64,
    pub(super) flushed: bool,
}

impl PendingTranslation {
    /// Whether what comes down now is the seek's doing: at once for a
    /// queued seek, which sends no flush, and behind the flush otherwise.
    pub(super) fn answered(&self) -> bool {
        !self.flushing || self.flushed
    }
}

/// Which side of a consuming task's data-vs-upstream select fired.
///
/// Returning the winner instead of acting inside the `select!` arm is what
/// keeps the `&mut up_rx` borrow scoped to the select itself, so the
/// inbox-closed arm can reassign it and the handler arms can borrow
/// `up_parents` freely.
// Not boxed on purpose: this is a per-iteration stack value that exists only
// to carry the select's winner out to the arms. `Message` is already moved by
// value through the channel itself, so the enum costs nothing extra — whereas
// boxing would put an allocation back on the per-buffer path, which is the
// thing this migration removes.
#[allow(clippy::large_enum_variant)]
pub(super) enum Incoming {
    Upstream(Option<Event>),
    Data(Option<Message>),
}

/// How long a sink holds the end of the stream for a seek that has not
/// been answered (#391). The ledger says when to stop holding; this is only
/// the guard against a seek nobody will ever answer for a reason the ledger
/// cannot see — a run should end late rather than never.
pub(super) const HOLD_BACKSTOP: Duration = Duration::from_secs(10);

/// Forward an event to every parent inbox (unbounded: never blocks).
///
/// A parent that has finished has dropped its inbox. For a seek that is
/// news the application must get (#391): it was accepted, and part of the
/// pipeline it was meant for is no longer there to perform it.
pub(super) fn forward_to_parents(
    parents: &[(String, tokio::sync::mpsc::UnboundedSender<Event>)],
    event: &Event,
    bus: &BusHandle,
) {
    for (parent, tx) in parents {
        if tx.send(event.clone()).is_err() {
            match event {
                Event::Seek(seek) => bus.post_warning(
                    format!(
                        "seek {} did not reach '{parent}': it has finished",
                        seek.seqnum()
                    ),
                    None,
                ),
                _ => tracing::debug!(
                    "parent '{parent}' is gone; upstream {} dropped",
                    event.name()
                ),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
/// Handle one upstream event delivered to a node's inbox (#163).
///
/// For a handled flushing seek this bumps **this node's own** flush-epoch
/// cell (per-node since phase C — the shed's scope equals the flush trio's
/// scope) and runs the flush sequence in-band on every
/// output branch — FlushStart → FlushStop → Segment, the order downstream
/// elements rely on to discard stale data and re-anchor their timeline — and
/// posts [`MessageKind::SeekDone`](crate::pipeline::bus::MessageKind::SeekDone) on the bus. The segment is synthesized here
/// from the seek's target and reported landing.
///
/// Returns `true` when a Segment was emitted, so the caller can suppress its
/// lazy initial segment (#165) — a seek that lands before the first buffer
/// already established the mapping.
///
/// This is one hop of the upstream route (#163): the same function runs in
/// a source's control drain (empty `parents` — the route ends here) and in
/// mid-graph tasks (transform/demuxer/muxer), where `NotHandled` forwards
/// the event to every parent inbox. A handling task runs the flush trio
/// from its own loop, between its process calls, so the epoch discipline
/// holds wherever the seek terminates. `last_seek_epoch` dedups multi-path
/// delivery (a diamond delivers the same seek along every branch); a seek
/// with a seqnum at or below the last seen one is dropped — newer wins.
///
/// `tracker` is the producing task's [`SegmentTracker`] (#165): a handled
/// non-flushing Time seek's segment gets `base = accumulated running time`
/// from it, and every emitted Time segment is installed back into it.
/// Mid-graph tasks that emit no producer segments pass `None` — behavior is
/// then exactly the pre-tracker one (base 0).
///
/// `inbox` is the task's own (`None` for a sink, which sends nothing). The
/// `Segment` that answers a seek that does not flush is sent through a
/// [`Sending`] that reads it while it waits for room, and what comes up
/// meanwhile is handled here, by this function, before the segment goes on
/// (#892): a flushing seek behind the queued one used to wait for room that,
/// while paused, only its own flush makes — the paused sink discards once a
/// node has answered a seek with a flush. A flush handled meanwhile drops
/// the segment, which it supersedes. The flush trio a flushing seek sends
/// still waits plainly: the flush is in the ledger by then, so a paused sink
/// discards to make room for it.
pub(super) async fn handle_upstream_hop(
    name: &str,
    element: &mut Box<DynAsyncElement<'static>>,
    event: &Event,
    outputs: &[OutputBranch],
    src_pad: &crate::pipeline::probe::PadRef,
    probe_registry: &ProbeRegistry,
    own_epoch: &AtomicU64,
    bus: &BusHandle,
    parents: &[(String, tokio::sync::mpsc::UnboundedSender<Event>)],
    marker: Option<&SeekMarker>,
    last_seek_epoch: &mut u64,
    warn_unhandled_seek: bool,
    pending_translation: &mut Option<PendingTranslation>,
    mut tracker: Option<&mut SegmentTracker>,
    inbox: Option<&mut Inbox>,
    tracers: &TracerRegistry,
) -> HopOutcome {
    // What this node did with a seek, for the ledger (#391) — said before
    // the seek goes on, so no parent has seen what this node has not said
    // it sent.
    let record = |did: Did| {
        if let (Event::Seek(seek), Some(marker)) = (event, marker) {
            marker.record(seek.epoch(), did);
        }
    };
    if let Event::Seek(seek) = event {
        // Ordered by epoch, not seqnum (#173): a refinement round shares its
        // seek's seqnum but must pass this guard, while a diamond's duplicate
        // delivery of the same round must not.
        if seek.epoch() <= *last_seek_epoch {
            tracing::debug!(
                "'{name}': seek {} already seen (multi-path delivery), dropped",
                seek.seqnum()
            );
            return HopOutcome::NONE;
        }
        *last_seek_epoch = seek.epoch();
    }

    match probe_registry.invoke_event(src_pad, event, false) {
        ProbeReturn::Drop | ProbeReturn::Handled => {
            record(Did::Ended);
            return HopOutcome::NONE;
        }
        _ => {}
    }

    let result = element.handle_upstream_event(event);
    let Event::Seek(seek) = event else {
        match &result {
            EventResult::NotHandled => forward_to_parents(parents, event, bus),
            EventResult::Forward(translated) => forward_to_parents(parents, translated, bus),
            _ => {}
        }
        return HopOutcome::NONE;
    };
    let flushing = |seek: &SeekEvent| seek.flags.contains(crate::event::SeekFlags::FLUSH);

    // Instant rate change (#165): sink-terminated. The element either
    // applied the new rate to its own mapping (Handled) or has no pacing to
    // apply it to — either way the seek travels no further: no flush trio,
    // no Segment (a segment would reposition the timeline), no upstream
    // forwarding (a demuxer must not reposition or re-filter data flow).
    // Every sink already received its own copy via the sink-inbox fan-out.
    if seek
        .flags
        .contains(crate::event::SeekFlags::INSTANT_RATE_CHANGE)
    {
        record(Did::Ended);
        match result {
            EventResult::Handled { .. } => {
                bus.post(crate::pipeline::bus::MessageKind::SeekDone {
                    seqnum: seek.seqnum(),
                    source: name.to_string(),
                    format: seek.format,
                    // Nothing repositioned; there is no landing to report.
                    position: None,
                });
                tracing::info!("'{name}': instant rate change to {} applied", seek.rate);
            }
            _ => {
                tracing::debug!("'{name}': instant rate change not applicable here; dropped");
            }
        }
        return HopOutcome::NONE;
    }

    match result {
        EventResult::Handled { position: landing } => {
            record(if flushing(seek) {
                Did::Flushed
            } else {
                Did::Ended
            });
            // Src-pad probes see each emitted event, mirroring how buffers are
            // probed on the pad that emits them; Drop/Handled suppresses it.
            let emit = |event: Event| match probe_registry.invoke_event(src_pad, &event, true) {
                ProbeReturn::Drop | ProbeReturn::Handled => None,
                _ => Some(event),
            };
            if seek.flags.contains(crate::event::SeekFlags::FLUSH) {
                // The element repositioned in `handle_upstream_event` above and
                // this runs inside the producer's own task, between produce
                // calls — so every buffer already stamped is pre-seek and every
                // buffer stamped after this line is post-seek, with no cross-
                // task handshake. Transitioning *before* FlushStart means
                // consumers drain the stale backlog at receive speed and the
                // flush trio arrives promptly instead of queueing behind
                // seconds of data.
                //
                // The epoch BECOMES the seek's epoch ordinal — seqnum and
                // refinement round folded into one monotonic value (#173);
                // for an ordinary seek that is just the seqnum scaled.
                // fetch_max is what makes a multi-source seek transition
                // exactly once: every handling source calls it with the SAME
                // value (Clone shares it), the second call is a no-op, and
                // each caller's own AcqRel RMW guarantees its later loads see
                // ≥ it — so no source's post-seek buffers can be stamped
                // stale by a sibling handling the same seek.
                own_epoch.fetch_max(seek.epoch(), Ordering::AcqRel);
                if let Some(ev) = emit(Event::FlushStart) {
                    broadcast_event(outputs, &ev).await;
                }
                if let Some(ev) = emit(Event::FlushStop(
                    FlushStopEvent::new(true).with_epoch(seek.epoch()),
                )) {
                    broadcast_event(outputs, &ev).await;
                }
            }

            // Segment start: the element's actual landing position when it
            // reported one (a keyframe-snapping demuxer lands off-target),
            // else the requested position. Current/End-relative requests
            // have no absolute target — only the element knows where they
            // ended up (FileSrc reports it). The seek's rate and stop are
            // carried so the segment's shape is right for trick play.
            // A flushing seek restarts running time (`base` 0); a
            // non-flushing seek accumulates the running time consumed under
            // the outgoing segment into `base` (#165) so downstream running
            // time stays monotonic across the queued boundary.
            // `applied_rate` stays 1.0 until server-side trick modes exist.
            let requested = match seek.start.seek_type {
                SeekType::Set => Some(seek.start.position.max(0)),
                _ => None,
            };
            let reverse = seek.rate < 0.0;
            // Reverse (#165): the segment covers [start, stop] and playback
            // begins at the TOP — the element's reported landing is where
            // decoding starts (near stop), NOT the segment's start. Forward
            // keeps the landing-as-start rule (keyframe snap) — except under
            // ACCURATE, where the segment starts at the REQUESTED time even
            // though data starts at the snapped keyframe: everything between
            // is out-of-segment, which is exactly what decoder/sink clipping
            // keys on so the first shown frame is the request itself (#165).
            // ACCURATE outranks the always-on KEY_UNIT here, or it would be
            // unreachable. SeekDone still reports the honest landing.
            let accurate = seek.flags.contains(crate::event::SeekFlags::ACCURATE);
            let start = if reverse {
                requested.or(Some(0))
            } else if accurate {
                requested.or_else(|| landing.map(|p| p.max(0)))
            } else {
                landing.map(|p| p.max(0)).or(requested)
            };
            let segment_start = start.unwrap_or_else(|| {
                tracing::warn!(
                    "source '{name}': relative seek with no reported landing; \
                     segment restarts at 0"
                );
                0
            });
            let stop = match seek.stop.seek_type {
                SeekType::Set => Some(seek.stop.position.max(0) as u64),
                // No explicit stop: fall back to the element's total in the
                // seek's own format. A fed demuxer translating TIME→BYTES
                // has no other way to learn the file size, and without it
                // its byte estimate cannot be clamped to the last byte.
                // For a reverse seek the element's landing IS the top of
                // the range, and beats a possibly-unknown duration.
                _ => {
                    let duration = element
                        .source_query_duration()
                        .filter(|d| d.format == seek.format)
                        .and_then(|d| d.duration);
                    if reverse {
                        landing.map(|p| p.max(0) as u64).or(duration)
                    } else {
                        duration
                    }
                }
            };
            if reverse && stop.is_none() {
                // An unmappable reverse segment would make every PTS
                // out-of-segment; better to say so once than to emit it.
                bus.post_warning(
                    format!(
                        "'{name}': reverse seek {} has no resolvable stop; \
                         segment will be unmappable",
                        seek.seqnum()
                    ),
                    None,
                );
            }
            let flushing = seek.flags.contains(crate::event::SeekFlags::FLUSH);
            let base = match (&tracker, flushing) {
                (Some(t), false) => t.accumulated_base(),
                _ => 0,
            };
            let segment = match seek.format {
                crate::event::SegmentFormat::Bytes => {
                    SegmentEvent::new_bytes(segment_start as u64, stop)
                }
                _ => SegmentEvent::new_time(
                    ClockTime::from_nanos(segment_start as u64),
                    stop.map(ClockTime::from_nanos),
                ),
            }
            .with_rate(seek.rate)
            .with_base(base);
            if let Some(t) = tracker.as_deref_mut() {
                t.installed(&segment);
            }
            let seek_done = || {
                bus.post(crate::pipeline::bus::MessageKind::SeekDone {
                    seqnum: seek.seqnum(),
                    source: name.to_string(),
                    format: seek.format,
                    // Reverse playback starts at the range's top; forward
                    // reports the element's landing (== segment start except
                    // under ACCURATE, whose segment starts at the request).
                    position: if reverse {
                        stop
                    } else {
                        landing.map(|p| p.max(0) as u64).or(start.map(|p| p as u64))
                    },
                });
            };
            // A seek this one's segment waited behind, handled meanwhile:
            // the newest, which the caller's bookkeeping follows.
            let mut later: Option<HandledSeek> = None;
            let mut done_posted = false;
            let segment_emitted = match (emit(Event::Segment(segment)), inbox) {
                // A queued seek's answer waits for room reading the inbox
                // (#892): see the function's doc.
                (Some(ev), Some(inbox)) if !flushing => {
                    let made = own_epoch.load(Ordering::Acquire);
                    let mut sending = Sending::new(outputs, Outbound::Event(ev));
                    while let Step::Upstream(next) = sending.step(inbox, tracers).await {
                        // This seek has landed; the bus hears so before it
                        // hears of anything handled after it.
                        if !done_posted {
                            done_posted = true;
                            seek_done();
                        }
                        let outcome = handle_upstream_hop_boxed(
                            name,
                            &mut *element,
                            &next,
                            outputs,
                            src_pad,
                            probe_registry,
                            own_epoch,
                            bus,
                            parents,
                            marker,
                            &mut *last_seek_epoch,
                            warn_unhandled_seek,
                            &mut *pending_translation,
                            tracker.as_deref_mut(),
                            Some(&mut *inbox),
                            tracers,
                        )
                        .await;
                        if outcome.handled_seek.is_some() {
                            later = outcome.handled_seek;
                        }
                        if own_epoch.load(Ordering::Acquire) > made {
                            sending.superseded();
                        }
                    }
                    true
                }
                (Some(ev), _) => {
                    broadcast_event(outputs, &ev).await;
                    true
                }
                (None, _) => false,
            };

            if !done_posted {
                seek_done();
            }
            tracing::info!(
                "source '{name}': seek {} handled, segment starts at {segment_start}",
                seek.seqnum()
            );
            HopOutcome {
                segment_emitted,
                handled_seek: later.or(Some(HandledSeek {
                    seqnum: seek.seqnum(),
                    format: seek.format,
                    flags: seek.flags,
                    stop,
                })),
            }
        }
        EventResult::Forward(translated) => {
            if parents.is_empty() {
                record(Did::Ended);
                bus.post_warning(
                    format!("'{name}' translated a seek but has no upstream peer"),
                    None,
                );
                return HopOutcome::NONE;
            }
            // The invariant `SeekEvent::derive` exists to preserve. A
            // replacement that renamed the seek would break flush-epoch
            // idempotence and SeekDone correlation, so it is a bug in the
            // element rather than a policy to honour.
            match &*translated {
                Event::Seek(t) if t.seqnum() == seek.seqnum() => {
                    record(if flushing(t) {
                        Did::Forwarded(t.epoch())
                    } else {
                        Did::Ended
                    });
                }
                other => {
                    record(Did::Ended);
                    bus.post_warning(
                        format!(
                            "'{name}' replaced seek {} with an unrelated {} — dropped",
                            seek.seqnum(),
                            other.name()
                        ),
                        None,
                    );
                    return HopOutcome::NONE;
                }
            }
            *pending_translation = Some(PendingTranslation {
                seqnum: seek.seqnum(),
                format: seek.format,
                rate: seek.rate,
                flushing: seek.flags.contains(crate::event::SeekFlags::FLUSH),
                stop: match seek.stop.seek_type {
                    SeekType::Set => Some(seek.stop.position.max(0) as u64),
                    _ => None,
                },
                target: match seek.start.seek_type {
                    SeekType::Set => Some(seek.start.position.max(0) as u64),
                    _ => None,
                },
                announce: !matches!(&*translated, Event::Seek(t) if t.format == seek.format),
                forwarded: match &*translated {
                    Event::Seek(t) => t.format,
                    _ => seek.format,
                },
                epoch: seek.epoch(),
                flushed: false,
            });
            tracing::debug!(
                "'{name}': translated seek {} to {:?}, forwarding upstream",
                seek.seqnum(),
                translated.name()
            );
            // No epoch bump, no flush trio, no SeekDone here: the upstream
            // source runs all of that when it handles the derived seek, and
            // because `derive` kept the seqnum, `fetch_max` reaches exactly
            // the same value it otherwise would.
            forward_to_parents(parents, &translated, bus);
            HopOutcome::NONE
        }
        EventResult::NotHandled if !parents.is_empty() => {
            // A seek this task translated earlier and never saw answered is
            // over once a newer one goes by: whoever answers now answers the
            // newer one. Kept, it would wait for the next flush to come
            // down — this seek's — and take the segment behind it for its
            // own answer, re-anchoring the pads around a target nobody went
            // to. A live `HlsSrc` is where that happens: it refuses a seek
            // to a time, which the demuxer had passed on, and takes a later
            // one to its live edge, which the demuxer leaves alone.
            if pending_translation
                .as_ref()
                .is_some_and(|pt| pt.epoch < seek.epoch())
            {
                *pending_translation = None;
            }
            record(if flushing(seek) {
                Did::Forwarded(seek.epoch())
            } else {
                Did::Ended
            });
            // Not ours — keep it travelling toward the sources.
            forward_to_parents(parents, event, bus);
            HopOutcome::NONE
        }
        EventResult::NotHandled => {
            record(Did::Ended);
            // End of the route. Only warn when this element claimed
            // seekability at start — an unseekable source in a mixed graph
            // legitimately declines.
            if warn_unhandled_seek {
                bus.post_warning(
                    format!(
                        "source '{name}' cannot seek; seek {} ignored",
                        seek.seqnum()
                    ),
                    None,
                );
            } else {
                tracing::debug!("'{name}': seek {} reached an unseekable end", seek.seqnum());
            }
            HopOutcome::NONE
        }
        EventResult::Error => {
            record(Did::Ended);
            bus.post_warning(
                format!("source '{name}': seek {} failed", seek.seqnum()),
                None,
            );
            HopOutcome::NONE
        }
    }
}

/// [`handle_upstream_hop`], boxed, for the call it makes of itself while a
/// queued seek's `Segment` waits for room. The boxed future's type is named
/// here, so the recursion needs no look inside it to be `Send`.
#[allow(clippy::too_many_arguments)]
fn handle_upstream_hop_boxed<'a>(
    name: &'a str,
    element: &'a mut Box<DynAsyncElement<'static>>,
    event: &'a Event,
    outputs: &'a [OutputBranch],
    src_pad: &'a crate::pipeline::probe::PadRef,
    probe_registry: &'a ProbeRegistry,
    own_epoch: &'a AtomicU64,
    bus: &'a BusHandle,
    parents: &'a [(String, tokio::sync::mpsc::UnboundedSender<Event>)],
    marker: Option<&'a SeekMarker>,
    last_seek_epoch: &'a mut u64,
    warn_unhandled_seek: bool,
    pending_translation: &'a mut Option<PendingTranslation>,
    tracker: Option<&'a mut SegmentTracker>,
    inbox: Option<&'a mut Inbox>,
    tracers: &'a TracerRegistry,
) -> Pin<Box<dyn Future<Output = HopOutcome> + Send + 'a>> {
    Box::pin(handle_upstream_hop(
        name,
        element,
        event,
        outputs,
        src_pad,
        probe_registry,
        own_epoch,
        bus,
        parents,
        marker,
        last_seek_epoch,
        warn_unhandled_seek,
        pending_translation,
        tracker,
        inbox,
        tracers,
    ))
}
