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
/// links, the drop-oldest [`leaky`](crate::pipeline::leaky) channel for
/// `DropOldest` ones (tokio's `Sender` cannot evict a queued message, so that
/// policy needs its own primitive). Paired with [`BranchRx`] by construction in
/// `build_channels`.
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
    /// tokio's `Sender` has no `len()`; `max_capacity - capacity` counts the
    /// queued messages plus any permit taken and not yet used. The executor
    /// takes a permit only in [`Sending`], which uses it in the poll that
    /// took it (#606), so outside that poll the count is exact; it can never
    /// exceed the capacity. The leaky sender tracks its length directly.
    #[inline]
    pub(super) fn occupancy(&self) -> usize {
        match &self.tx {
            BranchTx::Mpsc(tx) => tx.max_capacity() - tx.capacity(),
            BranchTx::Leaky(tx) => tx.len(),
        }
    }

    /// Hand this branch one message, honouring the link policy, and say
    /// whether the branch is still connected.
    ///
    /// `make` builds the message, and is called only once the branch has
    /// room for it. That is what makes this cancel-safe on a `Block` link,
    /// and on an mpsc link for control: the wait is `Sender::reserve()`, and
    /// a wait abandoned before the permit came sends nothing and leaves the
    /// message unbuilt, with the caller. (A bare `send().await` cancelled in
    /// a `select!` drops its message: it must never be a `select!` branch.)
    /// The lossy policies never wait: under them a full channel sheds the
    /// buffer (incoming or oldest-queued) and the branch stays live.
    /// Control — the end of the stream and in-band events (`control`) — is
    /// never shed: mpsc links wait for room for it, and the leaky channel
    /// enqueues it past its capacity (control is rare and bounded).
    ///
    /// `false` once the branch's receiver is gone, which is what lets a
    /// producer stop instead of spinning: a source feeding a sink that had
    /// died used to run at 100% CPU into a closed channel (#85,
    /// `tests/no_hang_on_error.rs`).
    async fn offer(
        &self,
        control: bool,
        make: impl FnOnce() -> Message,
        tracers: &TracerRegistry,
    ) -> bool {
        let connected = match (&self.tx, self.policy, control) {
            (BranchTx::Mpsc(tx), LinkPolicy::Block, _) | (BranchTx::Mpsc(tx), _, true) => {
                match tx.reserve().await {
                    Ok(permit) => {
                        permit.send(make());
                        true
                    }
                    Err(_) => false,
                }
            }
            (BranchTx::Mpsc(tx), LinkPolicy::DropNewest, false) => match tx.try_send(make()) {
                Ok(()) => true,
                Err(TrySendError::Full(_)) => {
                    self.record_drop(tracers);
                    true
                }
                Err(TrySendError::Closed(_)) => false,
            },
            (BranchTx::Leaky(tx), _, true) => tx.send_control(make()),
            (BranchTx::Leaky(tx), _, false) => {
                use crate::pipeline::leaky::LossyPush;
                match tx.send_lossy(make()) {
                    LossyPush::Sent => true,
                    LossyPush::SentEvictedOldest(_old) => {
                        self.record_drop(tracers);
                        true
                    }
                    LossyPush::Closed(_) => false,
                }
            }
            (BranchTx::Mpsc(_), LinkPolicy::DropOldest, false) => {
                unreachable!("build_channels pairs DropOldest links with a leaky channel")
            }
        };
        if let Some(flow) = &self.flow {
            flow.update(|| self.occupancy());
        }
        connected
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
    /// **always delivered** whatever the link policy, reading nothing else
    /// meanwhile: for the sends that must not be interrupted — the flush a
    /// seek handler sends, a terminal error, the end a stopping run sends.
    /// What a task's loop sends goes through [`Sending`] instead.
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
    /// ([`Link::order`](crate::pipeline::Link::order)). The channel network is
    /// built by walking the graph from the sources, so the order of a node's
    /// branches is the order its *parents were visited* — which says nothing
    /// about which link the application made first. A muxer's positional
    /// inputs are assigned by this instead (#351).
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

/// What a [`Sending`] carries to the branches of a pad.
#[allow(clippy::large_enum_variant)] // As `Message`: no heap allocation per buffer
pub(super) enum Outbound {
    /// A buffer, stamped with its producer's flush epoch.
    Buffer(Buffer, u64),
    /// A non-terminal in-band event.
    Event(Event),
    /// The end of the stream.
    Eos,
}

impl Outbound {
    /// Whether the lossy link policies must deliver it anyway.
    fn is_control(&self) -> bool {
        !matches!(self, Outbound::Buffer(..))
    }

    /// Whether a flushing seek handled by the node sending it makes it
    /// obsolete: a buffer, and a `Segment` (the flush brings its own).
    fn is_superseded_by_flush(&self) -> bool {
        matches!(
            self,
            Outbound::Buffer(..) | Outbound::Event(Event::Segment(_))
        )
    }

    fn to_message(&self) -> Message {
        match self {
            Outbound::Buffer(buffer, epoch) => Message::Buffer(buffer.clone(), *epoch),
            Outbound::Event(event) => Message::Event(event.clone()),
            Outbound::Eos => Message::Eos,
        }
    }

    fn into_message(self) -> Message {
        match self {
            Outbound::Buffer(buffer, epoch) => Message::Buffer(buffer, epoch),
            Outbound::Event(event) => Message::Event(event),
            Outbound::Eos => Message::Eos,
        }
    }
}

/// What [`Sending::step`] came back with.
pub(super) enum Step {
    /// Everything has gone, or was dropped: `false` when no branch is
    /// listening any more (#191), so the producer can stop rather than spin.
    Done(bool),
    /// An upstream event, to handle before the next `step`. Nothing is
    /// waiting for room meanwhile, so handling it may send.
    Upstream(Event),
}

/// A seek that does not flush: queued behind the data. Its node takes it
/// only once everything the input in hand made has gone, as it did when
/// the seek waited in the inbox before #606 ([`Inbox`]). Handled sooner, a
/// seek its node answers would put its `Segment` ahead of data made before
/// it — the rest of a transform's `take_pending` chain, a demuxer's routed
/// batch, the buffer behind a source's lazy `Segment`. Nothing discards for
/// it while paused either, so reading it early would gain nothing — unless
/// a flushing seek comes up behind it (#892, [`Inbox`]).
fn is_queued_seek(event: &Event) -> bool {
    matches!(event, Event::Seek(seek) if !seek.flags.contains(crate::event::SeekFlags::FLUSH))
}

/// A seek that flushes: what lets the events held behind a queued seek go.
fn is_flushing_seek(event: &Event) -> bool {
    matches!(event, Event::Seek(seek) if seek.flags.contains(crate::event::SeekFlags::FLUSH))
}

/// A task's upstream inbox, as a task that sends through [`Sending`] reads
/// it (#606).
///
/// A queued seek ([`is_queued_seek`]) that a send reads while it waits for
/// room is not handed over. It is held, ahead of what is still in the
/// channel, and what the send reads behind it is held behind it, in the
/// order it came (`held`), with nothing handed over: the task reads them
/// first, in that order, back at its loop, once it has sent everything the
/// input in hand made — every output of one `process`, `produce` or EOS
/// drain. That is the inbox as it was before #606, from the queued seek on.
///
/// Until a flushing seek comes up behind it (#892). The send then hands
/// over everything held, one event per [`Sending::step`], in order — the
/// queued seek, what came between, the flushing seek — while its message
/// still waits. Held to the end of the input, the flushing seek waited for
/// room that only its own flush makes while paused: the paused sink
/// discards once a node has answered a seek with a flush, and no node got
/// to answer it. Handed over early, a queued seek that its node answers
/// puts its `Segment` ahead of what the node made before it (the message
/// still waiting, the rest of the input). That is harmless when the node
/// answers the flushing seek too: it drops that data before it leaves
/// ([`Sending::superseded`]). A node that answers only some seeks (`Queue2`
/// absorbs a near forward byte seek and passes the rest on, `HlsSrc` answers
/// by target) may answer the queued one and pass the flushing one on; then
/// that data follows the new segment until the flush from upstream reaches
/// the node and goes on down, and a paused sink discards it meanwhile. The
/// segment itself waits for room reading the inbox, so it does not keep the
/// node from the flushing seek ([`handle_upstream_hop`]).
#[derive(Default)]
pub(super) struct Inbox {
    rx: Option<tokio::sync::mpsc::UnboundedReceiver<Event>>,
    /// What a send read and did not hand over, in the order it came: a
    /// queued seek and what came up behind it.
    held: std::collections::VecDeque<Event>,
}

impl Inbox {
    pub(super) fn new(rx: Option<tokio::sync::mpsc::UnboundedReceiver<Event>>) -> Self {
        Self {
            rx,
            held: std::collections::VecDeque::new(),
        }
    }

    /// Whether it may still give an event: `false` once the handle has
    /// dropped its end and nothing is held.
    pub(super) fn is_open(&self) -> bool {
        !self.held.is_empty() || self.rx.is_some()
    }

    /// The next event, what is held first. `None` once, when the inbox
    /// closes (the handle was dropped); it waits forever after that.
    ///
    /// Cancel-safe, as `Receiver::recv` is: a held event is taken in the
    /// poll that returns it.
    pub(super) async fn recv(&mut self) -> Option<Event> {
        if let Some(event) = self.held.pop_front() {
            return Some(event);
        }
        let Some(rx) = self.rx.as_mut() else {
            return std::future::pending().await;
        };
        let event = rx.recv().await;
        if event.is_none() {
            self.rx = None;
        }
        event
    }

    /// The next event if one is waiting, what is held first.
    pub(super) fn try_recv(&mut self) -> Option<Event> {
        if let Some(event) = self.held.pop_front() {
            return Some(event);
        }
        self.rx.as_mut()?.try_recv().ok()
    }

    /// The held event a send hands over now: the first, unless a queued seek
    /// leads what is held with no flushing seek behind it — then everything
    /// held waits for the task's loop.
    fn release(&mut self) -> Option<Event> {
        let waits = self.held.front().is_some_and(is_queued_seek)
            && !self.held.iter().any(is_flushing_seek);
        if waits { None } else { self.held.pop_front() }
    }

    /// Whether `event`, just read by a send, is held rather than handed
    /// over: a queued seek, or anything behind one.
    fn holds(&self, event: &Event) -> bool {
        !self.held.is_empty() || is_queued_seek(event)
    }
}

/// One message on its way to every branch of a pad, and to the RT bridges an
/// async node feeds, sent so that the task reads its upstream inbox while it
/// waits for room (#606).
///
/// A task parked on a full link used to wait in a bare `send().await`, and
/// read nothing else until it had room: an upstream event — a seek above all
/// — waited for everything downstream of it to drain. Here each branch waits
/// in `Sender::reserve()`, raced in a biased `select!` against the inbox,
/// the send polled first, so the inbox is read only while a branch waits —
/// a message with room is sent before anything that came up meanwhile; a
/// branch that gets a permit is sent the message in the same poll, and an
/// upstream event that comes while a branch waits is handed to the caller
/// ([`Step::Upstream`]) with nothing sent to the branches still waiting. The
/// caller handles it as its loop would between messages, holding no permit,
/// then calls [`step`](Self::step) again, which sends only to the branches
/// that have not taken the message yet. A send that is never interrupted
/// does what the bare `send().await` did, one permit at a time. `reserve()`
/// in a `select!` is the allowed form; a bare `send().await` stays forbidden
/// there, because cancelling it drops its message.
///
/// Branches are sent to **concurrently**, not one after another: a
/// sequential loop makes each branch wait for the ones before it, which shows
/// up as latency skew between equal-speed branches. A lone branch — the
/// common case — is given the message itself and allocates nothing; with
/// several, each is given a clone. The bridges come last, once every branch
/// has the buffer, and the last of them is given the buffer itself, so a
/// lone consumer costs no clone (#142) and holds its slot alone, which it
/// may write (#541).
///
/// The bridges are not raced against the inbox: no event crosses one, and
/// they are waited on plainly (`push_async`). That has a cost: a task
/// waiting for room in a full bridge reads no upstream inbox until it has
/// it. In a hybrid graph a seek goes straight to the async sources, so a
/// source parked in front of an RT thread whose sink holds for a pause
/// takes the seek only after the resume. A known limit (#883).
///
/// A queued (non-flushing) seek is not handed over while the message waits:
/// it is held in the [`Inbox`], with whatever the send reads behind it, for
/// the task to take once the whole input has gone ([`is_queued_seek`]) —
/// until a flushing seek comes up behind it, when the send hands over what
/// is held, in order, one event per `step` (#892).
///
/// A node that handles a flushing seek while it passes on a `FlushStart`
/// to several branches, one of them full, sends its own flush to every
/// branch while the full one still waits for the forwarded `FlushStart`:
/// that branch sees the two flushes the other way round from its siblings.
/// Harmless: each branch gets every flush event once and a flush event is
/// never dropped; on the full branch the node's own `Segment` (after its
/// `FlushStop`) lands before the forwarded `FlushStart`, but the upstream
/// flush's `FlushStop` and `Segment` follow on every branch, so all end in
/// the same state, and the starts and stops a muxer counts still balance.
pub(super) struct Sending<'a> {
    branches: &'a [OutputBranch],
    bridges: &'a [Arc<AsyncRtBridge>],
    /// Sent ahead of `item`, on the same branches: a lazy `Segment`.
    head: Option<Outbound>,
    /// What is still to go: `None` once it has gone, or was dropped.
    item: Option<Outbound>,
    /// Per branch, for the message going out (`head`, then `item`): `None`
    /// while it is owed, then whether that branch is still connected. Empty
    /// for a lone branch, which takes its message whole or not at all.
    sent: Vec<Option<bool>>,
    connected: bool,
}

impl<'a> Sending<'a> {
    pub(super) fn new(branches: &'a [OutputBranch], item: Outbound) -> Self {
        Self {
            branches,
            bridges: &[],
            head: None,
            item: Some(item),
            sent: if branches.len() > 1 {
                vec![None; branches.len()]
            } else {
                Vec::new()
            },
            // A pad with no branches at all counts as live.
            connected: branches.is_empty(),
        }
    }

    /// Hand a buffer on to these RT bridges too, once every branch has it.
    pub(super) fn bridges(mut self, bridges: &'a [Arc<AsyncRtBridge>]) -> Self {
        self.bridges = bridges;
        self
    }

    /// Send `event` ahead of the item, on the same branches.
    pub(super) fn preceded_by(mut self, event: Event) -> Self {
        self.head = Some(Outbound::Event(event));
        self
    }

    /// Whether something has still to go.
    #[cfg(test)]
    pub(super) fn holds(&self) -> bool {
        self.head.is_some() || self.item.is_some()
    }

    /// The node sending this has just handled a flushing seek: drop what
    /// the flush makes obsolete — a buffer, and a `Segment` (the flush
    /// brings its own) — and keep sending anything else. A buffer it made
    /// before the flush is stamped with an older epoch than its node's, so a
    /// consumer would shed it anyway; it is not sent after the flush to be.
    /// A `FlushStart` or `FlushStop` it was passing on pairs with one it has
    /// sent or will pass on; dropping either would unbalance a muxer's count.
    pub(super) fn superseded(&mut self) {
        if self
            .head
            .as_ref()
            .is_some_and(Outbound::is_superseded_by_flush)
        {
            self.head = None;
            // `sent` was the head's; the item starts afresh.
            self.sent.fill(None);
        }
        if self
            .item
            .as_ref()
            .is_some_and(Outbound::is_superseded_by_flush)
        {
            self.item = None;
            self.connected = true;
        }
    }

    /// Drop whatever is still to go, whatever it is: a producer's end of
    /// the stream, once a flushing seek has restarted the stream it ended.
    pub(super) fn abandon(&mut self) {
        self.head = None;
        self.item = None;
        self.connected = true;
    }

    /// Send on until everything has gone ([`Step::Done`]), or until an
    /// upstream event comes through `inbox` first ([`Step::Upstream`]).
    /// A queued seek is held in `inbox` instead, and so is what this send
    /// or the next reads behind it, until the task has taken them — or
    /// until a flushing seek is among them: then each call hands over the
    /// next one held, in order, before it sends anything ([`Inbox`]).
    ///
    /// Call it again after an `Upstream` to go on. Not to be raced in a
    /// `select!` itself: a branch's permit is used in the poll that took
    /// it, but the bridges are waited on plainly.
    pub(super) async fn step(&mut self, inbox: &mut Inbox, tracers: &TracerRegistry) -> Step {
        enum Woke {
            Upstream(Option<Event>),
            Delivered(bool),
        }
        loop {
            // A flushing seek came up behind a queued one: what is held
            // goes over first, in order, one event per call (#892).
            if let Some(event) = inbox.release() {
                return Step::Upstream(event);
            }
            let on_item = self.head.is_none();
            let message = if on_item {
                &mut self.item
            } else {
                &mut self.head
            };
            let Some(current) = message.as_ref() else {
                return Step::Done(self.connected);
            };
            let buffer = matches!(current, Outbound::Buffer(..));
            // A buffer the bridges get next stays here until they have.
            let keep = on_item && buffer && !self.bridges.is_empty();
            let woke = {
                let upstream = async {
                    match inbox.rx.as_mut() {
                        Some(rx) => rx.recv().await,
                        None => std::future::pending().await,
                    }
                };
                let delivered = deliver_to(self.branches, message, &mut self.sent, keep, tracers);
                // The send first: the inbox is read only while it waits. A
                // message with room goes before whatever came up meanwhile,
                // as the bare `send().await` sent it, and the task takes that
                // event at its loop, after it — a flushing seek that came up
                // while a produced buffer was in hand finds it sent, as
                // before #606, instead of handled ahead of it.
                tokio::select! {
                    biased;
                    connected = delivered => Woke::Delivered(connected),
                    event = upstream => Woke::Upstream(event),
                }
            };
            match woke {
                Woke::Delivered(connected) => {
                    self.sent.fill(None);
                    if !on_item {
                        continue;
                    }
                    self.connected |= connected;
                    if let Some(Outbound::Buffer(buffer, _)) = self.item.take()
                        && let Some((last, rest)) = self.bridges.split_last()
                    {
                        for bridge in rest {
                            let _ = bridge.push_async(buffer.clone()).await;
                        }
                        let _ = last.push_async(buffer).await;
                        // RT segments do not die this way.
                        self.connected = true;
                    }
                    // The lossy policies never suspend: `try_send` and
                    // `send_lossy` are synchronous, so a producer whose
                    // buffers are always accepted (or shed) would never
                    // yield — and a consumer task woken by these sends lands
                    // in this worker's non-stealable LIFO slot, where a
                    // never-yielding producer starves it forever (the AppSink
                    // lesson, gotcha 15). `reserve()` takes part in the coop
                    // budget even when it is ready at once; `consume_budget`
                    // charges the same budget here, forcing a yield every
                    // ~128 sends instead of every send.
                    if buffer && self.branches.iter().any(|b| b.policy != LinkPolicy::Block) {
                        tokio::task::coop::consume_budget().await;
                    }
                }
                // The inbox closed (the handle was dropped): stop reading it.
                Woke::Upstream(None) => inbox.rx = None,
                // Held, in order: a queued seek, and what comes behind one.
                // A flushing seek held goes over at the top of the loop,
                // after what is held ahead of it.
                Woke::Upstream(Some(event)) if inbox.holds(&event) => {
                    inbox.held.push_back(event);
                }
                Woke::Upstream(Some(event)) => return Step::Upstream(event),
            }
        }
    }

    /// Send it all, with no inbox to read: for a node no seek reaches (one
    /// fed by an RT bridge).
    pub(super) async fn complete(mut self, tracers: &TracerRegistry) -> bool {
        // With no inbox, nothing comes up.
        let mut none = Inbox::default();
        loop {
            if let Step::Done(connected) = self.step(&mut none, tracers).await {
                return connected;
            }
        }
    }
}

/// Send `message` to every branch still owed it (`sent`), and say whether any
/// branch is connected. Leaves `message` with the caller when `keep`, else
/// takes it.
///
/// Cancel-safe, which is what lets [`Sending::step`] race it against the
/// inbox: a branch is sent the message in the poll its permit arrives in,
/// and marked in `sent` in that same poll, so an abandoned call has sent
/// exactly what `sent` says, and a lone branch either took the message or
/// left it in `message`.
async fn deliver_to(
    branches: &[OutputBranch],
    message: &mut Option<Outbound>,
    sent: &mut [Option<bool>],
    keep: bool,
    tracers: &TracerRegistry,
) -> bool {
    let Some(control) = message.as_ref().map(Outbound::is_control) else {
        return true;
    };
    let connected = match branches {
        [] => true,
        [only] if keep => {
            let current = message.as_ref();
            only.offer(
                control,
                || current.expect("checked above").to_message(),
                tracers,
            )
            .await
        }
        [only] => {
            only.offer(
                control,
                || message.take().expect("checked above").into_message(),
                tracers,
            )
            .await
        }
        many => {
            let current = message.as_ref().expect("checked above");
            futures::future::join_all(many.iter().zip(sent.iter_mut()).filter_map(
                |(branch, sent)| {
                    sent.is_none().then_some(async move {
                        *sent = Some(
                            branch
                                .offer(control, || current.to_message(), tracers)
                                .await,
                        );
                    })
                },
            ))
            .await;
            sent.contains(&Some(true))
        }
    };
    if !keep {
        *message = None;
    }
    connected
}

/// Send EOS to every branch, **always delivered** and **concurrently**.
///
/// A dropped EOS would leave the branch's sink waiting forever, so the lossy
/// policies do not apply to it. Only buffers are ever dropped.
///
/// Concurrently for the same reason [`Sending`] fans buffers out that way,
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

/// Report a flush that failed at the end of the stream (#890).
///
/// The run still ends as `Eos`, so the bus has to say that what the element
/// was holding never came out. A flush for a seek is not reported this way:
/// what it drains is thrown away in any case.
pub(super) fn lost_tail(name: &str, bus: &BusHandle, e: &Error) {
    tracing::warn!("flush error in '{name}': {e}");
    bus.post_warning(
        format!("flush failed: {e}; what the element still held is lost"),
        None,
    );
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
