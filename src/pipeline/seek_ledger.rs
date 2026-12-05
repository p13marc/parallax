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
//! path. Nodes that have finished count as having seen everything.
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
    fn open(&self, node: usize, sent: u64, answered: u64) -> bool {
        let mark = &self.marks[node];
        if mark.seen.load(Ordering::Acquire) < sent {
            return true;
        }
        if mark.flushed.load(Ordering::Acquire) > answered {
            return true;
        }
        let onward = mark.forwarded.load(Ordering::Acquire);
        onward > answered
            && self.parents[node]
                .iter()
                .any(|&parent| self.open(parent, onward, answered))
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

    /// Whether a flushing seek this node sent upstream, newer than the
    /// flush it last saw (`answered`, a `FlushStop` epoch), may still come
    /// back to it as a flush.
    pub(crate) fn awaits_flush(&self, answered: u64) -> bool {
        let sent = self.ledger.marks[self.me].forwarded.load(Ordering::Acquire);
        sent > answered
            && self.ledger.parents[self.me]
                .iter()
                .any(|&parent| self.ledger.open(parent, sent, answered))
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
    /// A finished node answers every seek: none reaches it any more.
    fn drop(&mut self) {
        self.ledger.marks[self.me]
            .seen
            .store(u64::MAX, Ordering::Release);
        self.ledger.changed.notify_waiters();
    }
}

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
