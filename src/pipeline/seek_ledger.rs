//! What each node did with the seeks that reached it (#391).
//!
//! A seek enters at the sinks and travels upstream; the end of the stream
//! leaves the sources and travels down. The two pass each other, and the
//! one place that has to know how a seek turned out is the sink holding the
//! end of the stream: it may only end the run once it is sure no flush is
//! on its way back to it. Otherwise a seek asked for while the stream was
//! still playing is lost: the source found it, repositioned, and nobody was
//! left downstream to play what it sent.
//!
//! Every node records three numbers, each the newest seek epoch
//! ([`SeekEvent::epoch`](crate::event::SeekEvent::epoch)) of its kind:
//! `seen` (processed in any way), `flushed` (handled with a flush) and
//! `forwarded` (a flushing seek sent on to its parents, in the epoch it was
//! sent in, which a translation may raise). A sink holding its end walks its
//! ancestors with them: a node that has not yet seen what was sent to it is
//! still to answer; a node that flushed is a flush on its way down; a node
//! that forwarded is answered by its own parents; anything else ended that
//! path. Nodes that have finished count as having seen everything, and as
//! having forwarded nothing: a flush above a finished node cannot come
//! through it.
//!
//! The walk does not start from what the sink itself sent. A seek can begin
//! between it and the source: a fed demuxer's ACCURATE refinement round
//! (#173) is a newer seek the sink never asked for, and a flush it brings
//! is as much on its way as one the sink's own seek did.
//!
//! Only flushing seeks reopen an ended stream, so only they are forwarded
//! here: a non-flushing seek that reaches an ended source is refused.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use tokio::sync::Notify;
use tokio::sync::futures::Notified;

/// The pipeline's record, one mark per node that has an upstream inbox.
pub(crate) struct SeekLedger {
    marks: Box<[Mark]>,
    /// Each node's parents, by index into `marks`.
    parents: Box<[Box<[usize]>]>,
    changed: Notify,
}

#[derive(Default)]
struct Mark {
    seen: AtomicU64,
    flushed: AtomicU64,
    forwarded: AtomicU64,
}

/// What a node did with one seek.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Did {
    /// Sent it on to its parents, in this epoch (a flushing seek).
    Forwarded(u64),
    /// Handled it with a flush, which travels down from here.
    Flushed,
    /// Anything else: refused it, handled it without a flush, dropped it.
    /// The path ends here.
    Ended,
}

impl SeekLedger {
    /// A ledger for nodes `0..parents.len()`, `parents[n]` being node `n`'s.
    pub(crate) fn new(parents: Vec<Vec<usize>>) -> Arc<Self> {
        Arc::new(Self {
            marks: parents.iter().map(|_| Mark::default()).collect(),
            parents: parents.into_iter().map(Vec::into_boxed_slice).collect(),
            changed: Notify::new(),
        })
    }

    /// The marker node `me` records through. One per node: dropping it says
    /// the node has finished.
    pub(crate) fn marker(self: &Arc<Self>, me: usize) -> SeekMarker {
        SeekMarker {
            ledger: Arc::clone(self),
            me,
        }
    }

    /// Whether anything upstream of the edge into `node` still owes an
    /// answer to the seek sent along it at epoch `sent`, or has a flush on
    /// its way; `answered` is the newest flush the asker has seen.
    ///
    /// Every live ancestor is visited, not only those the asker's own seek
    /// went through: a node in between may have begun a newer one. A
    /// finished node ends the walk — nothing above it comes through.
    ///
    /// There is no visited set, on purpose. A node reached by two paths is
    /// asked two different questions — `sent` is what the node *below it on
    /// that path* forwarded — so "visited" would have to be keyed by the
    /// pair, and the answer to one does not settle the other. The cost is
    /// one visit per path. Only a muxer has more than one parent (#183), so
    /// paths multiply only where a fan-out rejoins at a muxer: two branches
    /// of one source into one muxer walk that source twice, and it takes
    /// diamonds stacked on diamonds to make that grow. And it runs only when
    /// a sink reaches its end, then again at each ledger change while it
    /// holds it — a seek or a task finishing, never per buffer.
    fn open(&self, node: usize, sent: u64, answered: u64) -> bool {
        let mark = &self.marks[node];
        let seen = mark.seen.load(Ordering::Acquire);
        if sent > answered && seen < sent {
            return true;
        }
        if mark.flushed.load(Ordering::Acquire) > answered {
            return true;
        }
        if seen == FINISHED {
            return false;
        }
        let onward = mark.forwarded.load(Ordering::Acquire);
        self.parents[node]
            .iter()
            .any(|&parent| self.open(parent, onward, answered))
    }

    /// Whether `node` or a live ancestor of it has handled a seek with a
    /// flush newer than `answered`: the half of [`open`](Self::open) that
    /// says a flush *is* on its way, without the half that says a seek may
    /// still bring one. A finished node ends the walk, as there; its own
    /// flush, sent before it finished, still counts.
    fn flushing(&self, node: usize, answered: u64) -> bool {
        let mark = &self.marks[node];
        if mark.flushed.load(Ordering::Acquire) > answered {
            return true;
        }
        if mark.seen.load(Ordering::Acquire) == FINISHED {
            return false;
        }
        self.parents[node]
            .iter()
            .any(|&parent| self.flushing(parent, answered))
    }
}

/// One node's handle on the ledger.
pub(crate) struct SeekMarker {
    ledger: Arc<SeekLedger>,
    me: usize,
}

impl SeekMarker {
    /// Record what this node did with the seek of `epoch`.
    ///
    /// Called *before* the node passes the seek on, so a parent can never
    /// have seen what this node has not yet said it sent.
    pub(crate) fn record(&self, epoch: u64, did: Did) {
        let mark = &self.ledger.marks[self.me];
        match did {
            Did::Forwarded(sent) => {
                mark.forwarded.fetch_max(sent, Ordering::AcqRel);
            }
            Did::Flushed => {
                mark.flushed.fetch_max(epoch, Ordering::AcqRel);
            }
            Did::Ended => {}
        }
        // Last: whoever reads `seen` (Acquire) sees the outcome with it.
        mark.seen.fetch_max(epoch, Ordering::AcqRel);
        self.ledger.changed.notify_waiters();
    }

    /// Whether a flush newer than the one this node last saw (`answered`, a
    /// `FlushStop` epoch) may still reach it: one its own seek brings back,
    /// or one a seek that began above it does.
    pub(crate) fn awaits_flush(&self, answered: u64) -> bool {
        let sent = self.ledger.marks[self.me].forwarded.load(Ordering::Acquire);
        self.ledger.parents[self.me]
            .iter()
            .any(|&parent| self.ledger.open(parent, sent, answered))
    }

    /// Whether a flush newer than the one this node last saw (`answered`)
    /// is on its way to it: a node above it has handled a seek with one
    /// (#606). Unlike [`awaits_flush`](Self::awaits_flush), a seek that has
    /// not been answered yet does not count: it may still be refused, or
    /// passed on as one that does not flush, and then no flush comes. A
    /// node records the flush before it sends it, so once this answers
    /// `true`, whatever reaches this node until that flush arrives was sent
    /// ahead of it.
    pub(crate) fn flush_under_way(&self, answered: u64) -> bool {
        self.ledger.parents[self.me]
            .iter()
            .any(|&parent| self.ledger.flushing(parent, answered))
    }

    /// A future that completes at the next change anywhere in the ledger.
    ///
    /// Enabled before it is returned, so a change between taking it and
    /// awaiting it is not missed: take it, then check, then await.
    pub(crate) fn changed(&self) -> std::pin::Pin<Box<Notified<'_>>> {
        let mut notified = Box::pin(self.ledger.changed.notified());
        notified.as_mut().enable();
        notified
    }
}

impl Drop for SeekMarker {
    /// A finished node answers every seek: none reaches it any more. And it
    /// carries nothing down, which is why the walk stops at it: what it
    /// forwarded may still be answered by a lingering parent with a flush,
    /// which then goes into a channel nobody reads. A muxer does that — it
    /// forwards, then finishes at its own end — and a walk that went on past
    /// it held its sink to the backstop (#398's review). A flush it made
    /// itself was sent before it finished, and still arrives: `flushed`
    /// stays, and is still read.
    fn drop(&mut self) {
        self.ledger.marks[self.me]
            .seen
            .store(FINISHED, Ordering::Release);
        self.ledger.changed.notify_waiters();
    }
}

/// `seen` of a node that has finished.
const FINISHED: u64 = u64::MAX;

#[cfg(test)]
mod tests {
    use super::*;

    /// source(0) → demux(1) → decoder(2) → sink(3)
    fn chain() -> (Arc<SeekLedger>, Vec<SeekMarker>) {
        let ledger = SeekLedger::new(vec![vec![], vec![0], vec![1], vec![2]]);
        let marks = (0..4).map(|n| ledger.marker(n)).collect();
        (ledger, marks)
    }

    #[test]
    fn nothing_sent_nothing_awaited() {
        let (_ledger, marks) = chain();
        assert!(!marks[3].awaits_flush(0));
    }

    #[test]
    fn a_seek_on_its_way_is_awaited_until_a_source_answers() {
        let (_ledger, marks) = chain();
        marks[3].record(16, Did::Forwarded(16));
        assert!(marks[3].awaits_flush(0), "the decoder has not seen it");
        marks[2].record(16, Did::Forwarded(16));
        marks[1].record(16, Did::Forwarded(16));
        assert!(marks[3].awaits_flush(0), "the source has not seen it");
        marks[0].record(16, Did::Flushed);
        assert!(marks[3].awaits_flush(0), "its flush is on the way");
        assert!(!marks[3].awaits_flush(16), "and once seen, it is answered");
    }

    #[test]
    fn a_refusal_anywhere_on_the_path_settles_it() {
        let (_ledger, marks) = chain();
        marks[3].record(16, Did::Forwarded(16));
        marks[2].record(16, Did::Forwarded(16));
        marks[1].record(16, Did::Forwarded(16));
        marks[0].record(16, Did::Ended);
        assert!(!marks[3].awaits_flush(0));
    }

    #[test]
    fn a_translation_is_followed_in_the_epoch_it_was_sent_in() {
        let (_ledger, marks) = chain();
        marks[3].record(16, Did::Forwarded(16));
        marks[2].record(16, Did::Forwarded(16));
        // The demuxer sends a refinement round on: a newer epoch.
        marks[1].record(16, Did::Forwarded(17));
        marks[0].record(16, Did::Ended);
        assert!(marks[3].awaits_flush(0), "the source owes round 17");
        marks[0].record(17, Did::Ended);
        assert!(!marks[3].awaits_flush(0));
    }

    #[test]
    fn a_finished_node_answers_for_everything_above_it() {
        let (_ledger, marks) = chain();
        let [source, demux, decoder, sink] = <[SeekMarker; 4]>::try_from(marks).ok().unwrap();
        sink.record(16, Did::Forwarded(16));
        decoder.record(16, Did::Forwarded(16));
        assert!(sink.awaits_flush(0));
        // The demuxer is gone before the seek reached it: nothing above it
        // can answer through it.
        drop(demux);
        assert!(!sink.awaits_flush(0));
        drop(source);
    }

    /// A seek that began above the sink: a fed demuxer's refinement round,
    /// sent after the sink's own seek was answered. Its flush is coming all
    /// the same (#398's review: the walk used to stop at once, because the
    /// sink's own seek was answered).
    #[test]
    fn a_seek_begun_above_the_sink_is_awaited_too() {
        let (_ledger, marks) = chain();
        marks[3].record(16, Did::Forwarded(16));
        marks[2].record(16, Did::Forwarded(16));
        marks[1].record(16, Did::Forwarded(16));
        marks[0].record(16, Did::Flushed);
        assert!(!marks[3].awaits_flush(16), "round 16, answered");

        // The demuxer judges the landing and sends round 17.
        marks[1].record(17, Did::Forwarded(17));
        assert!(marks[3].awaits_flush(16), "the source has not seen 17");
        marks[0].record(17, Did::Flushed);
        assert!(marks[3].awaits_flush(16), "its flush is on the way");
        assert!(!marks[3].awaits_flush(17));
    }

    /// A node that forwarded and then finished — a muxer at its own end —
    /// carries no flush down any more: the sink does not wait on the
    /// lingering source above it (#398's review).
    #[test]
    fn a_node_that_forwarded_and_finished_carries_nothing_down() {
        let (_ledger, marks) = chain();
        let [source, mux, decoder, sink] = <[SeekMarker; 4]>::try_from(marks).ok().unwrap();
        sink.record(16, Did::Forwarded(16));
        decoder.record(16, Did::Forwarded(16));
        mux.record(16, Did::Forwarded(16));
        drop(mux);
        source.record(16, Did::Flushed);
        assert!(!sink.awaits_flush(0), "the flush has nowhere to come down");
    }

    /// A node that flushed and then finished: its flush was sent first, and
    /// is still awaited.
    #[test]
    fn a_flush_sent_before_finishing_is_still_awaited() {
        let (_ledger, marks) = chain();
        let [_source, demux, decoder, sink] = <[SeekMarker; 4]>::try_from(marks).ok().unwrap();
        sink.record(16, Did::Forwarded(16));
        decoder.record(16, Did::Forwarded(16));
        demux.record(16, Did::Flushed);
        drop(demux);
        assert!(sink.awaits_flush(0));
        assert!(!sink.awaits_flush(16));
    }

    /// Two sources into one sink: a flush from either is a flush.
    #[test]
    fn in_a_diamond_any_flushing_branch_keeps_it_open() {
        // a(0), b(1) → mix(2) → sink(3)
        let ledger = SeekLedger::new(vec![vec![], vec![], vec![0, 1], vec![2]]);
        let marks: Vec<_> = (0..4).map(|n| ledger.marker(n)).collect();
        marks[3].record(32, Did::Forwarded(32));
        marks[2].record(32, Did::Forwarded(32));
        marks[0].record(32, Did::Ended);
        assert!(marks[3].awaits_flush(0), "b has not answered");
        marks[1].record(32, Did::Flushed);
        assert!(marks[3].awaits_flush(0), "b's flush is coming");
        assert!(!marks[3].awaits_flush(32));
    }

    /// #606: a seek on its way is not a flush on its way. Only a node that
    /// handled it with one puts a flush under way, until it arrives.
    #[test]
    fn a_flush_is_under_way_only_once_a_node_has_flushed() {
        let (_ledger, marks) = chain();
        marks[3].record(16, Did::Forwarded(16));
        marks[2].record(16, Did::Forwarded(16));
        marks[1].record(16, Did::Forwarded(16));
        assert!(marks[3].awaits_flush(0), "the source has not answered");
        assert!(!marks[3].flush_under_way(0), "and has flushed nothing");
        marks[0].record(16, Did::Flushed);
        assert!(marks[3].flush_under_way(0), "its flush is on the way");
        assert!(!marks[3].flush_under_way(16), "and once seen, it has come");
    }

    /// #606: a refusal never starts a flush, wherever it happens.
    #[test]
    fn a_refused_seek_puts_no_flush_under_way() {
        let (_ledger, marks) = chain();
        marks[3].record(16, Did::Forwarded(16));
        marks[2].record(16, Did::Ended);
        assert!(!marks[3].flush_under_way(0));
        assert!(!marks[3].awaits_flush(0));
    }

    /// A flush made by a node that then finished still comes down; one made
    /// above a finished node cannot come through it.
    #[test]
    fn a_finished_node_carries_its_own_flush_and_no_other() {
        let (_ledger, marks) = chain();
        let [source, demux, decoder, sink] = <[SeekMarker; 4]>::try_from(marks).ok().unwrap();
        source.record(16, Did::Flushed);
        assert!(sink.flush_under_way(0), "the source's flush is on its way");
        decoder.record(32, Did::Flushed);
        drop(decoder);
        assert!(
            sink.flush_under_way(16),
            "the decoder's flush was sent before it finished"
        );
        source.record(48, Did::Flushed);
        assert!(
            !sink.flush_under_way(32),
            "a flush above the finished decoder cannot get past it"
        );
        drop((source, demux));
    }

    #[tokio::test]
    async fn a_record_wakes_whoever_waits_on_the_ledger() {
        let (_ledger, marks) = chain();
        let changed = marks[3].changed();
        marks[0].record(16, Did::Ended);
        tokio::time::timeout(std::time::Duration::from_secs(1), changed)
            .await
            .expect("woken by a change made after the future was taken");
    }
}
