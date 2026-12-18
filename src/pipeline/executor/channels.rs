//! The links between tasks: what travels on them, the per-edge branches, fan-
//! out, and the channel network the executor builds from the graph.

use super::*;

/// Bookkeeping for buffers shed because an element's output arena was full.
///
/// [`Error::PoolExhausted`] is the one error the executor does not treat as
/// fatal. An arena runs dry when downstream is holding more buffers than the
/// budget anticipated — an application sitting on everything it pulled, a deep
/// queue — and for a live pipeline the right answer is to drop a buffer and keep
/// going, not to tear the graph down. Frames are recoverable; a dead capture
/// session is not.
///
/// It still has to be *visible*, or a pipeline silently delivering half its
/// frames looks healthy. Every shed increments the drop tracer and the
/// `parallax_buffers_dropped` metric; the log is rate-limited to the 1st, 10th,
/// 100th... consecutive shed, because the failure mode is high-frequency by
/// nature and a per-frame warning would bury everything else.
pub(super) struct ShedTracker {
    pub(super) consecutive: u64,
    pub(super) total: u64,
    pub(super) fatal_after: Option<u64>,
}

impl ShedTracker {
    pub(super) fn new(fatal_after: Option<u64>) -> Self {
        Self {
            consecutive: 0,
            total: 0,
            fatal_after,
        }
    }

    /// Record one shed buffer. `Err` means the configured limit was reached and
    /// the caller should fail the task after all.
    pub(super) fn record(&mut self, name: &str, tracers: &TracerRegistry) -> Result<()> {
        self.consecutive += 1;
        self.total += 1;

        tracers.notify_drop(name);
        crate::observability::record_buffer_dropped("pipeline", name);

        if is_power_of_ten(self.consecutive) {
            tracing::warn!(
                "{name}: output arena exhausted, shedding buffers ({} in a row, {} total) — \
                 downstream is holding more than the link capacity accounts for",
                self.consecutive,
                self.total,
            );
        }

        match self.fatal_after {
            Some(limit) if self.consecutive >= limit => Err(Error::Element(format!(
                "{name}: shed {} buffers in a row (shed_fatal_after = {limit})",
                self.consecutive
            ))),
            _ => Ok(()),
        }
    }

    /// A buffer got through: the burst is over.
    pub(super) fn reset(&mut self) {
        self.consecutive = 0;
    }
}

/// `1, 10, 100, ...` — the rate-limit ladder for shed warnings.
pub(super) fn is_power_of_ten(mut n: u64) -> bool {
    if n == 0 {
        return false;
    }
    while n.is_multiple_of(10) {
        n /= 10;
    }
    n == 1
}

#[derive(Debug)]
#[allow(clippy::large_enum_variant)] // Intentional: avoid heap allocation on hot path
pub(super) enum Message {
    /// A buffer, stamped with its producer's flush epoch at production time.
    ///
    /// The epoch is what makes a flushing seek actually flush (#157): after
    /// the element repositions, the seek handler raises **its own node's**
    /// epoch cell to the seek's epoch (`fetch_max` — idempotent across the
    /// sources handling one seek, #162; per-node since #163 phase C), so
    /// every buffer that producer stamped before the seek tests stale.
    /// Consumers judge staleness against the cell of the branch the buffer
    /// arrived on and fold the observed epoch into their own cell
    /// ([`InputBranch::is_stale`]), so the shed propagates hop-by-hop at
    /// receive speed strictly along the seek's path — the queued backlog
    /// that used to play out as ~2.5 s of pre-seek audio drains in
    /// microseconds, while an innocent sibling chain's in-flight buffers
    /// are left alone. FIFO ordering between buffers and events is
    /// untouched.
    Buffer(Buffer, u64),
    Eos,
    /// An upstream element failed. Terminal, and never accompanied by an `Eos`
    /// — sending both invites the receiver to record whichever arrives second
    /// as the reason the stream ended.
    Error(StreamError),
    /// A non-terminal in-band event (FlushStart/FlushStop/Segment/...).
    ///
    /// `Eos` and `Error` keep their own variants — they are terminal and every
    /// receive loop exits on them, which an `Event` arm must never do. Events
    /// occupy channel slots between buffers, so their ordering relative to
    /// buffers on a link is FIFO-exact.
    Event(Event),
}

pub(super) type ChannelKey = (NodeId, String, NodeId, String);

/// The sending half of a link channel: tokio mpsc for `Block`/`DropNewest`
/// links, the drop-oldest [`leaky`] channel for `DropOldest` ones (tokio's
/// `Sender` cannot evict a queued message, so that policy needs its own
/// primitive). Paired with [`BranchRx`] by construction in `build_channels`.
#[derive(Clone)]
pub(super) enum BranchTx {
    Mpsc(MsgSender<Message>),
    Leaky(crate::pipeline::leaky::LeakySender<Message>),
}

/// The receiving half matching [`BranchTx`].
pub(super) enum BranchRx {
    Mpsc(MsgReceiver<Message>),
    Leaky(crate::pipeline::leaky::LeakyReceiver<Message>),
}

impl BranchRx {
    /// Queued messages, for flow-monitor sampling.
    pub(super) fn len(&self) -> usize {
        match self {
            BranchRx::Mpsc(rx) => rx.len(),
            BranchRx::Leaky(rx) => rx.len(),
        }
    }
}

/// One downstream branch of a src-pad, with the policy of the link that made it.
///
/// The old code flattened a pad's outputs to a bare `Vec<AsyncSender>`, which
/// threw away *which branch is which* — and with it any chance of treating a
/// slow branch differently from a fast one.
#[derive(Clone)]
pub(super) struct OutputBranch {
    pub(super) tx: BranchTx,
    pub(super) policy: LinkPolicy,
    /// Name of the element on the far end, for drop reporting.
    pub(super) sink_name: String,
    /// Flow monitor for this link (`Pipeline::monitor_link`), fed the
    /// channel occupancy after every send. The receive side samples too —
    /// a gated source stops sending, so sender-only sampling would never
    /// observe the drain that flips the signal back to Ready.
    pub(super) flow: Option<Arc<LinkFlowMonitor>>,
}

impl OutputBranch {
    /// Queued messages on this link.
    ///
    /// tokio's `Sender` has no `len()`; `max_capacity - capacity` is exact
    /// here because nothing in the executor calls `reserve()`, and it can never
    /// exceed the capacity. The leaky sender tracks its length directly.
    #[inline]
    pub(super) fn occupancy(&self) -> usize {
        match &self.tx {
            BranchTx::Mpsc(tx) => tx.max_capacity() - tx.capacity(),
            BranchTx::Leaky(tx) => tx.len(),
        }
    }

    /// Send a buffer, honouring the link policy.
    ///
    /// Returns `false` once the branch's receiver is gone, which is what lets
    /// a producer stop instead of spinning: a source feeding a sink that had
    /// died used to run at 100% CPU into a closed channel (#85,
    /// `tests/no_hang_on_error.rs`). A **full** channel is not that — under
    /// the lossy policies the buffer (incoming or oldest-queued) is shed and
    /// the branch stays live.
    ///
    /// NOTE: `send().await` must never appear as a `select!` branch. tokio
    /// guarantees the message was not *sent* if the future is cancelled, but
    /// the message is *dropped*. Nothing here sends inside a select; keep it
    /// that way.
    pub(super) async fn send_buffer(
        &self,
        buffer: Buffer,
        epoch: u64,
        tracers: &TracerRegistry,
    ) -> bool {
        let msg = Message::Buffer(buffer, epoch);
        let sent = match (&self.tx, self.policy) {
            (BranchTx::Mpsc(tx), LinkPolicy::Block) => tx.send(msg).await.is_ok(),
            (BranchTx::Mpsc(tx), LinkPolicy::DropNewest) => match tx.try_send(msg) {
                Ok(()) => true,
                Err(TrySendError::Full(_)) => {
                    self.record_drop(tracers);
                    true
                }
                Err(TrySendError::Closed(_)) => false,
            },
            (BranchTx::Leaky(tx), _) => {
                use crate::pipeline::leaky::LossyPush;
                match tx.send_lossy(msg) {
                    LossyPush::Sent => true,
                    LossyPush::SentEvictedOldest(_old) => {
                        self.record_drop(tracers);
                        true
                    }
                    LossyPush::Closed(_) => false,
                }
            }
            (BranchTx::Mpsc(_), LinkPolicy::DropOldest) => {
                unreachable!("build_channels pairs DropOldest links with a leaky channel")
            }
        };
        if let Some(flow) = &self.flow {
            flow.update(|| self.occupancy());
        }
        // The lossy paths never suspend: try_send and send_lossy are
        // synchronous, so a producer whose buffers are always accepted (or
        // shed) would never yield — and a consumer task woken by these sends
        // lands in this worker's non-stealable LIFO slot, where a
        // never-yielding producer starves it forever (the AppSink lesson,
        // gotcha 15). Block links get this for free: tokio's mpsc send
        // participates in the coop budget even when it returns Ready.
        // `consume_budget` charges the same budget here, forcing a yield
        // every ~128 sends instead of every send.
        if self.policy != LinkPolicy::Block {
            tokio::task::coop::consume_budget().await;
        }
        sent
    }

    /// Report one shed buffer on this link.
    ///
    /// Policy drops are expected steady-state behaviour of a deliberately
    /// lossy branch — a tracer notification and a metric, not a warning
    /// ladder like the arena-exhaustion sheds.
    pub(super) fn record_drop(&self, tracers: &TracerRegistry) {
        tracers.notify_drop(&self.sink_name);
        crate::observability::record_buffer_dropped("pipeline", &self.sink_name);
    }

    /// Send a control message (EOS / in-band event / terminal error),
    /// **always delivered** whatever the link policy.
    ///
    /// Mpsc links block for room; the leaky channel enqueues past capacity
    /// without blocking (control is rare and bounded). Either way a lossy
    /// policy never sheds control — a dropped FlushStop or EOS wedges the
    /// subtree below it forever.
    pub(super) async fn send_control(&self, msg: Message) -> bool {
        match &self.tx {
            BranchTx::Mpsc(tx) => tx.send(msg).await.is_ok(),
            BranchTx::Leaky(tx) => tx.send_control(msg),
        }
    }
}

/// One upstream branch of a sink-pad: the receiving end of a link's channel,
/// plus that link's flow monitor. `recv`/`try_recv` sample occupancy after
/// every receive, which is the half of the monitoring that observes drains.
pub(super) struct InputBranch {
    pub(super) rx: BranchRx,
    pub(super) flow: Option<Arc<LinkFlowMonitor>>,
    /// The producing node's flush-epoch cell (#163 phase C): staleness is
    /// judged against the producer that stamped the buffer, not a
    /// pipeline-wide counter — a seek on one chain cannot shed an innocent
    /// sibling chain's in-flight buffers.
    pub(super) producer_epoch: Arc<AtomicU64>,
    /// Where this link falls in the order the pipeline's links were made
    /// ([`Link::order`]). The channel network is built by walking the graph
    /// from the sources, so the order of a node's branches is the order its
    /// *parents were visited* — which says nothing about which link the
    /// application made first. A muxer's positional inputs are assigned by
    /// this instead (#351).
    pub(super) link_order: u64,
}

impl InputBranch {
    /// Whether a buffer stamped `stamp` predates its producer's current
    /// flush epoch (#157, scoped per branch by #163 phase C).
    ///
    /// Folds the producer's epoch into the consumer's own cell (`own`), so
    /// a mid-stream bump propagates downstream edge-by-edge at receive
    /// speed — that is what sheds the *next* hop's backlog before the
    /// in-band flush trio can get there. `Acquire` pairs with the seek
    /// handler's `fetch_max(AcqRel)`.
    pub(super) fn is_stale(&self, stamp: u64, own: &AtomicU64) -> bool {
        let current = self.producer_epoch.load(Ordering::Acquire);
        if current > own.load(Ordering::Relaxed) {
            own.fetch_max(current, Ordering::AcqRel);
        }
        stamp < current
    }

    /// Poll for one message; `Ready(None)` once every sender is gone.
    ///
    /// **Cancel-safe, and it must stay that way.** Both channel kinds
    /// guarantee that an abandoned poll consumed no message (tokio documents
    /// `poll_recv`; the leaky receiver pops synchronously in the returning
    /// poll), which is what lets the consuming task loops race this against
    /// their upstream inbox in a plain `select!`, and the muxer drive many
    /// branches through one fair-poll future (#181). Anything stashed across
    /// polls would be lost when a select loser is dropped.
    ///
    /// Samples the flow monitor on every `Ready`, the receive-side half of
    /// link monitoring (the half that observes drains).
    pub(super) fn poll_recv(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Message>> {
        let msg = match &mut self.rx {
            BranchRx::Mpsc(rx) => std::task::ready!(rx.poll_recv(cx)),
            BranchRx::Leaky(rx) => std::task::ready!(rx.poll_recv(cx)),
        };
        if let Some(flow) = &self.flow {
            flow.update(|| self.rx.len());
        }
        std::task::Poll::Ready(msg)
    }

    /// Receive one message; `None` once every sender is gone. Cancel-safe:
    /// see [`poll_recv`](Self::poll_recv), which this wraps.
    pub(super) async fn recv(&mut self) -> Option<Message> {
        std::future::poll_fn(|cx| self.poll_recv(cx)).await
    }

    /// Non-blocking receive, for the sink's paused drain.
    pub(super) fn try_recv(&mut self) -> std::result::Result<Message, TryRecvError> {
        let msg = match &mut self.rx {
            BranchRx::Mpsc(rx) => rx.try_recv(),
            BranchRx::Leaky(rx) => rx.try_recv(),
        };
        if let Some(flow) = &self.flow {
            flow.update(|| self.rx.len());
        }
        msg
    }
}

/// The muxer's input set: a rotating fair poll over every input branch.
///
/// Replaces the `FuturesUnordered` + re-armed `recv_one` scheme, whose
/// re-push allocated one `Arc<Task>` per received message per branch — the
/// last per-buffer heap allocation on the executor's data path (#181).
/// `next_msg` polls the branches round-robin starting one past the last
/// winner (so a chatty input cannot starve the others) and allocates
/// nothing in steady state.
///
/// Cancel-safe as a `select!` branch: a message is consumed only in the
/// poll that returns it, and the receivers live *here* — owned by the loop,
/// not the dropped future — so losing the select loses nothing. A waker
/// left registered by an abandoned poll can only re-wake this same task.
pub(super) struct MuxInputs {
    /// Live branches, each with the muxer pad its link resolved to (`None`
    /// for a muxer that declares no pads). Retired (swap_remove) on
    /// EOS/error/close; order across branches carries no guarantee, only
    /// per-branch FIFO does.
    pub(super) branches: Vec<(Option<usize>, InputBranch)>,
    /// Fairness cursor: polling starts here.
    pub(super) next: usize,
}

impl MuxInputs {
    /// Resolve every input link of a muxer to one of the pads it declared
    /// (#351).
    ///
    /// - A link whose sink pad **names** a declared pad goes to it.
    /// - Links on the default `"sink"` pad — what a plain
    ///   `pipeline.link(src, mux)` creates — take the pads no link named, in
    ///   link order.
    /// - Anything else is an error, here, at `start()`: a pad name the muxer
    ///   does not have, or more positional links than pads left. Both used to
    ///   surface as a failure on some later buffer, if at all.
    ///
    /// `pads` empty means the muxer does not tell its inputs apart; every
    /// branch resolves to `None` and is driven through plain `process`.
    pub(super) fn resolve(
        node: &str,
        pads: &[String],
        inputs_by_pad: HashMap<String, Vec<InputBranch>>,
    ) -> Result<Self> {
        Self::check(
            node,
            pads,
            inputs_by_pad
                .iter()
                .map(|(pad, rxs)| (pad.as_str(), rxs.len())),
        )?;

        if pads.is_empty() {
            let branches = inputs_by_pad
                .into_values()
                .flatten()
                .map(|rx| (None, rx))
                .collect();
            return Ok(Self { branches, next: 0 });
        }

        let mut claimed = vec![false; pads.len()];
        let mut branches = Vec::new();
        let mut positional = Vec::new();
        for (name, rxs) in inputs_by_pad {
            match pads.iter().position(|p| *p == name) {
                Some(index) => {
                    claimed[index] = true;
                    branches.extend(rxs.into_iter().map(|rx| (Some(index), rx)));
                }
                // `check` refused every other name: these are the links on
                // the default pad.
                None => positional = rxs,
            }
        }

        // The order the links were *made*, not the order the graph walk
        // happened to reach their sources in.
        positional.sort_by_key(|rx| rx.link_order);
        let mut free = (0..pads.len()).filter(|i| !claimed[*i]);
        for rx in positional {
            let index = free
                .next()
                .expect("`check` counted a free pad for every positional link");
            branches.push((Some(index), rx));
        }

        Ok(Self { branches, next: 0 })
    }

    /// The checks [`resolve`](Self::resolve) makes, on how many links reach
    /// each sink pad (`(pad, links)`) and nothing else. `start()` makes them
    /// for every muxer before it spawns a single task (#536): failing part
    /// way through the spawns left the sources already spawned running, and
    /// their elements gone from the pipeline, behind a `start()` that had
    /// returned an error.
    pub(super) fn check<'a>(
        node: &str,
        pads: &[String],
        links: impl IntoIterator<Item = (&'a str, usize)>,
    ) -> Result<()> {
        const DEFAULT_PAD: &str = "sink";

        if pads.is_empty() {
            return Ok(());
        }
        let pad_list = pads.join(", ");
        let (mut named, mut positional) = (0usize, 0usize);
        for (name, count) in links {
            match pads.iter().position(|p| p == name) {
                // One pad, one stream. Two links into the same named pad
                // would interleave two elementary streams on one track, and
                // the first to end would close the pad on the other.
                Some(_) if count > 1 => {
                    return Err(Error::Pipeline(format!(
                        "muxer '{node}': {count} inputs are linked to its sink pad '{name}' — \
                         a pad takes one (its pads: {pad_list})"
                    )));
                }
                Some(_) => named += 1,
                None if name == DEFAULT_PAD => positional += count,
                // `link_pads` refuses a pad the node does not have, so this
                // is unreachable through the public API today; it is the
                // backstop for a pad list that changed after the link.
                None => {
                    return Err(Error::Pipeline(format!(
                        "muxer '{node}' has no sink pad '{name}' (its pads: {pad_list})"
                    )));
                }
            }
        }
        if positional > pads.len() - named {
            return Err(Error::Pipeline(format!(
                "muxer '{node}' has {} sink pad(s) ({pad_list}) but {} inputs \
                 are linked to it",
                pads.len(),
                named + positional
            )));
        }
        Ok(())
    }

    pub(super) fn len(&self) -> usize {
        self.branches.len()
    }

    /// The muxer pad branch `idx` feeds. Valid until that branch retires.
    pub(super) fn pad(&self, idx: usize) -> Option<usize> {
        self.branches[idx].0
    }

    /// `Ready(Some((idx, msg)))` for one branch's message (`msg == None` =
    /// that branch closed); `Ready(None)` once every branch is retired.
    pub(super) fn poll_next(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<(usize, Option<Message>)>> {
        if self.branches.is_empty() {
            return std::task::Poll::Ready(None);
        }
        let n = self.branches.len();
        for i in 0..n {
            let idx = (self.next + i) % n;
            if let std::task::Poll::Ready(msg) = self.branches[idx].1.poll_recv(cx) {
                self.next = (idx + 1) % n;
                return std::task::Poll::Ready(Some((idx, msg)));
            }
        }
        std::task::Poll::Pending
    }

    /// Per-branch staleness (#163 phase C): each input branch carries its
    /// own producer's epoch cell, so one input's seek cannot shed a quiet
    /// sibling's buffers. `idx` is valid at check time — only terminal
    /// messages retire a branch, never buffers.
    pub(super) fn is_stale(&self, idx: usize, stamp: u64, own: &AtomicU64) -> bool {
        self.branches[idx].1.is_stale(stamp, own)
    }

    pub(super) async fn next_msg(&mut self) -> Option<(usize, Option<Message>)> {
        std::future::poll_fn(|cx| self.poll_next(cx)).await
    }

    /// Retire a branch that ended (EOS, error, or closed channel).
    pub(super) fn retire(&mut self, idx: usize) {
        self.branches.swap_remove(idx);
        if self.next >= self.branches.len() {
            self.next = 0;
        }
    }
}

/// Broadcast one buffer to every branch of a pad.
///
/// Blocking branches are awaited **concurrently**, not one after another: a
/// sequential loop makes each branch wait for the ones before it, which shows up
/// as latency skew between equal-speed branches. The single-output case — the
/// overwhelmingly common one — takes a direct await and allocates nothing.
/// Returns `false` when every branch's receiver has gone away, so the producer
/// can stop rather than spin. A pad with no branches at all counts as live.
pub(super) async fn broadcast(
    branches: &[OutputBranch],
    buffer: Buffer,
    epoch: u64,
    tracers: &TracerRegistry,
) -> bool {
    match branches {
        [] => true,
        [only] => only.send_buffer(buffer, epoch, tracers).await,
        many => futures::future::join_all(
            many.iter()
                .map(|branch| branch.send_buffer(buffer.clone(), epoch, tracers)),
        )
        .await
        .into_iter()
        .any(|connected| connected),
    }
}

/// Hand `buffer` to every place an async node's output goes: each channel
/// branch and each bridge to the RT thread. The last of them is given the
/// buffer itself and the others a clone, so a lone consumer costs no clone
/// (#142) and holds its slot alone, which it may write (#541). A source
/// used to keep its own copy until after the push: an RT element behind it
/// found its slot shared whenever it ran first, and could not write it.
///
/// Returns whether anything downstream still listens (#191): `false` only
/// when every channel receiver is gone and there is no bridge — RT segments
/// do not die this way.
pub(super) async fn deliver(
    buffer: Buffer,
    epoch: u64,
    outputs: &[OutputBranch],
    bridges: &[Arc<AsyncRtBridge>],
    tracers: &TracerRegistry,
) -> bool {
    let Some((last, rest)) = bridges.split_last() else {
        return broadcast(outputs, buffer, epoch, tracers).await;
    };
    broadcast(outputs, buffer.clone(), epoch, tracers).await;
    for bridge in rest {
        let _ = bridge.push_async(buffer.clone()).await;
    }
    let _ = last.push_async(buffer).await;
    true
}

/// Send EOS to every branch, **always delivered** and **concurrently**.
///
/// A dropped EOS would leave the branch's sink waiting forever, so the lossy
/// policies do not apply to it. Only buffers are ever dropped.
///
/// Concurrently for the same reason [`broadcast`] fans buffers out that way,
/// and one sharper one: a sequential loop lets a branch that cannot accept
/// the message hold up a sibling that could. In an A/V graph that deadlocks
/// on teardown — the video sink waits on a clock the audio device provides,
/// its link fills, and the audio sink's EOS (the thing that would release
/// that clock) queues behind a send that can never complete. Each branch is
/// its own FIFO, so nothing is ordered across them anyway.
pub(super) async fn broadcast_eos(branches: &[OutputBranch]) {
    broadcast_control(branches, || Message::Eos).await;
}

/// Send an in-band event to every branch, **always delivered**.
///
/// Events are control flow, not payload: a dropped FlushStop would leave the
/// branch's subtree discarding buffers forever, so the lossy policies do not
/// apply — same reasoning as [`broadcast_eos`], including why the fan-out is
/// concurrent. For the flush trio that also keeps the two branches of an A/V
/// graph from restarting at measurably different instants.
pub(super) async fn broadcast_event(branches: &[OutputBranch], event: &Event) {
    broadcast_control(branches, || Message::Event(event.clone())).await;
}

impl OutputBranch {
    /// Complete once the consumer on this link has finished — dropped its
    /// receiver (#391).
    pub(super) async fn closed(&self) {
        match &self.tx {
            BranchTx::Mpsc(tx) => tx.closed().await,
            BranchTx::Leaky(tx) => tx.closed().await,
        }
    }
}

/// Complete once every consumer on `branches` has finished.
///
/// What a task that has passed the end of the stream on waits for (#391):
/// until then a seek can still come up through it and a flush back down.
/// The sinks finish first, and each task that sees its consumers gone
/// finishes in turn, so the run winds down from the sinks up.
pub(super) async fn downstream_gone(branches: &[OutputBranch]) {
    futures::future::join_all(branches.iter().map(OutputBranch::closed)).await;
}

/// The next upstream event, or never when there is no inbox. `None` when
/// the inbox closed: the caller stops listening to it.
pub(super) async fn next_upstream(
    rx: &mut Option<tokio::sync::mpsc::UnboundedReceiver<Event>>,
) -> Option<Event> {
    match rx {
        Some(rx) => rx.recv().await,
        None => std::future::pending().await,
    }
}

/// Whether `event` can restart a producer that has reached its end (#391):
/// a flushing seek. Without a flush the end already sent downstream would
/// stand in front of whatever came next.
pub(super) fn reopens(event: &Event) -> bool {
    matches!(event, Event::Seek(seek)
        if seek.flags.contains(crate::event::SeekFlags::FLUSH)
            && !seek.flags.contains(crate::event::SeekFlags::INSTANT_RATE_CHANGE))
}

/// A seek that reaches a producer after its end and cannot restart it: not
/// flushing, or the pipeline is stopping (#391). Answered in the ledger, so
/// no sink waits for it, and said on the bus, so nobody else does either.
pub(super) fn refuse_after_end(
    name: &str,
    event: &Event,
    marker: Option<&SeekMarker>,
    last_seek_epoch: &mut u64,
    bus: &BusHandle,
    stopping: bool,
) {
    let Event::Seek(seek) = event else {
        return;
    };
    // A diamond delivers the same seek once per path; it is refused once.
    if seek.epoch() <= *last_seek_epoch {
        return;
    }
    *last_seek_epoch = seek.epoch();
    if let Some(marker) = marker {
        marker.record(seek.epoch(), Did::Ended);
    }
    let why = if stopping {
        "the pipeline is stopping"
    } else {
        "only a flushing seek restarts it"
    };
    bus.post_warning(
        format!(
            "'{name}' has reached the end of the stream; seek {} ignored: {why}",
            seek.seqnum()
        ),
        None,
    );
}

/// The shared fan-out behind [`broadcast_eos`] and [`broadcast_event`].
///
/// `message` is a factory rather than a value because `Message` is not
/// `Clone` — it carries a `Buffer` on the hot path and cloning it there would
/// be a refcount bump nobody asked for.
pub(super) async fn broadcast_control(branches: &[OutputBranch], message: impl Fn() -> Message) {
    match branches {
        [] => {}
        [only] => {
            let _ = only.send_control(message()).await;
        }
        many => {
            futures::future::join_all(many.iter().map(|branch| branch.send_control(message())))
                .await;
        }
    }
}

/// Run an element call, converting a panic into an ordinary element error.
///
/// A panicking task used to be invisible: it never reached its own error arm,
/// so it never told anything downstream, and every sink below it waited
/// forever. Turning the panic into an `Err` at the call site means the arms
/// that already know how to report and propagate a failure handle it — the
/// pipeline reports `Error::Panic` naming the element, and consumers see
/// `EndReason::Error` like any other failure.
///
/// `AssertUnwindSafe` is required because the element is `&mut`-borrowed across
/// await points, and is sound here for a specific reason: every caller treats
/// the `Err` as terminal, so the element is dropped rather than re-entered. The
/// hazard `UnwindSafe` guards against — observing state left half-updated — is
/// structurally excluded.
///
/// The default panic hook still runs, so the backtrace is printed as usual.
pub(super) async fn guard<T>(
    node: &str,
    call: impl std::future::Future<Output = Result<T>>,
) -> Result<T> {
    match AssertUnwindSafe(call).catch_unwind().await {
        Ok(result) => result,
        Err(payload) => Err(Error::Panic {
            node: node.to_owned(),
            message: crate::error::panic_message(payload.as_ref()),
        }),
    }
}

/// Run a sink's terminal goodbye (#221), bounded and never fatal.
///
/// Called once, from every path a sink task can leave by — and there are
/// seven: EOS, an upstream error, a bare channel close, the RT bridge's two
/// terminations, a cooperative shutdown, and a fatal error out of `consume`.
/// A hook that only ran on the happy one would be worse than none, because
/// the cases where a sink most needs to commit are exactly the unhappy ones.
///
/// Three properties, all deliberate:
/// - **Bounded.** The work is I/O; I/O wedges. `finish_timeout` expiring
///   posts a warning naming the element rather than hanging teardown.
/// - **Never fatal.** The run's outcome is already decided by the time this
///   runs, and re-deciding it here would let a sink turn a clean EOS into a
///   failure after every consumer already saw the EOS.
/// - **Guarded.** A panic inside surfaces as `Error::Panic` naming the
///   element, like any other element call (#85) — reported, not unwound into
///   the task.
pub(super) async fn finish_sink(
    element: &mut Box<DynAsyncElement<'static>>,
    name: &str,
    reason: EndReason,
    timeout: Duration,
    bus: &BusHandle,
) {
    let call = guard(name, element.finish(reason));
    match tokio::time::timeout(timeout, call).await {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            tracing::warn!("sink '{name}': finish() failed: {e}");
            bus.post_warning(
                format!("sink '{name}': finish() failed: {e}"),
                Some(name.to_owned()),
            );
        }
        Err(_) => {
            tracing::warn!("sink '{name}': finish() timed out after {timeout:?}");
            bus.post_warning(
                format!("sink '{name}': finish() did not complete within {timeout:?}"),
                Some(name.to_owned()),
            );
        }
    }
}

/// Send a terminal error to every branch, **always delivered**.
///
/// Same reasoning as [`broadcast_eos`]: a dropped terminal message wedges the
/// branch's sink. This is what makes a failed pipeline distinguishable from a
/// finished one at the app boundary — the sink used to receive a plain EOS and
/// report a clean end of stream.
pub(super) async fn broadcast_error(branches: &[OutputBranch], error: &StreamError) {
    for branch in branches {
        let _ = branch.send_control(Message::Error(error.clone())).await;
    }
}

/// Name of a node, for drop reporting on the link that feeds it.
pub(super) fn node_name(pipeline: &Pipeline, node_id: NodeId) -> String {
    pipeline
        .get_node(node_id)
        .map(|n| n.name().to_string())
        .unwrap_or_default()
}

pub(super) struct ChannelNetwork {
    /// Dedup key set for `has_channel` — one channel per graph edge.
    ///
    /// This used to hold a clone of both halves. tokio's receiver is not
    /// `Clone`, and keeping either half here would defer closed-detection
    /// until `spawn_tasks` returned; the key alone is all `has_channel`
    /// ever read.
    pub(super) channels: HashSet<ChannelKey>,
    pub(super) outputs: HashMap<(NodeId, String), Vec<OutputBranch>>,
    pub(super) inputs: HashMap<(NodeId, String), Vec<InputBranch>>,
    /// One flush-epoch cell per node (#163 phase C). A consumer judges a
    /// buffer's staleness against the cell of the node that *produced* it
    /// (paired into `InputBranch` here), and each task receives its own
    /// cell at spawn — a seek handler bumps only that, which scopes the
    /// shed to the seek's actual path instead of the whole pipeline.
    pub(super) epochs: HashMap<NodeId, Arc<AtomicU64>>,
}

impl ChannelNetwork {
    pub(super) fn new() -> Self {
        Self {
            channels: HashSet::new(),
            outputs: HashMap::new(),
            inputs: HashMap::new(),
            epochs: HashMap::new(),
        }
    }

    /// The node's flush-epoch cell, created on first use.
    pub(super) fn epoch_cell(&mut self, node: NodeId) -> Arc<AtomicU64> {
        self.epochs.entry(node).or_default().clone()
    }

    pub(super) fn has_channel(
        &self,
        src: NodeId,
        src_pad: &str,
        sink: NodeId,
        sink_pad: &str,
    ) -> bool {
        self.channels
            .contains(&(src, src_pad.to_string(), sink, sink_pad.to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn add_channel(
        &mut self,
        src: NodeId,
        src_pad: String,
        sink: NodeId,
        sink_pad: String,
        tx: BranchTx,
        rx: BranchRx,
        policy: LinkPolicy,
        sink_name: String,
        flow: Option<Arc<LinkFlowMonitor>>,
        link_order: u64,
    ) {
        self.channels
            .insert((src, src_pad.clone(), sink, sink_pad.clone()));
        let producer_epoch = self.epoch_cell(src);
        self.outputs
            .entry((src, src_pad))
            .or_default()
            .push(OutputBranch {
                tx,
                policy,
                sink_name,
                flow: flow.clone(),
            });
        self.inputs
            .entry((sink, sink_pad))
            .or_default()
            .push(InputBranch {
                rx,
                flow,
                producer_epoch,
                link_order,
            });
    }

    pub(super) fn take_outputs_by_pad(
        &mut self,
        node: NodeId,
    ) -> HashMap<String, Vec<OutputBranch>> {
        let mut result = HashMap::new();
        let keys: Vec<_> = self
            .outputs
            .keys()
            .filter(|(n, _)| *n == node)
            .cloned()
            .collect();
        for (n, pad) in keys {
            if let Some(senders) = self.outputs.remove(&(n, pad.clone())) {
                result.insert(pad, senders);
            }
        }
        result
    }

    /// How many input links reach each sink pad of `node`, taking nothing.
    pub(super) fn input_links(&self, node: NodeId) -> impl Iterator<Item = (&str, usize)> {
        self.inputs
            .iter()
            .filter(move |((n, _), _)| *n == node)
            .map(|((_, pad), rxs)| (pad.as_str(), rxs.len()))
    }

    pub(super) fn take_inputs_by_pad(&mut self, node: NodeId) -> HashMap<String, Vec<InputBranch>> {
        let mut result = HashMap::new();
        let keys: Vec<_> = self
            .inputs
            .keys()
            .filter(|(n, _)| *n == node)
            .cloned()
            .collect();
        for (n, pad) in keys {
            if let Some(receivers) = self.inputs.remove(&(n, pad.clone())) {
                result.insert(pad, receivers);
            }
        }
        result
    }

    pub(super) fn take_outputs(&mut self, node: NodeId) -> Vec<OutputBranch> {
        self.take_outputs_by_pad(node)
            .into_values()
            .flatten()
            .collect()
    }

    pub(super) fn take_inputs(&mut self, node: NodeId) -> Vec<InputBranch> {
        self.take_inputs_by_pad(node)
            .into_values()
            .flatten()
            .collect()
    }
}
