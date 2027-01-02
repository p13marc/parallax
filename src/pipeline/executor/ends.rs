//! Which sinks still have something to play, once one of them does not (#950,
//! #953).
//!
//! The sinks end the run, each at its own end of the stream, and they do not
//! get there together: the last pictures of a film are in the window's queue
//! while the sound still has a while to go, or the sound stops first. A sink
//! that left then was missed by the next seek: the film played on from the
//! new place without its picture, its sound or its subtitles.
//!
//! So a sink at its end stays while another sink of the same graph plays, and
//! a flush finds it there. Its element has heard `Event::Eos`, and what it
//! does for the end of its own stream it does then: its `finish` comes when
//! the last sink is at its end, which with a branch that never ends is when
//! the run is stopped. "The same graph" is what a seek can reach: nodes
//! linked to each other in any direction, with a source among them that can
//! seek. In a graph that cannot, and in a hybrid run, which tells its sinks
//! of no flush, every sink ends when its stream does.

use super::*;

use tokio::sync::Notify;
use tokio::sync::futures::Notified;

/// The sinks of one graph that are not at their end.
pub(super) struct Ends {
    playing: AtomicUsize,
    changed: Notify,
}

impl Ends {
    pub(super) fn new(sinks: usize) -> Arc<Self> {
        Arc::new(Self {
            playing: AtomicUsize::new(sinks),
            changed: Notify::new(),
        })
    }
}

/// One sink's part in it. `None` where no sink waits for another.
pub(super) struct EndWatch {
    ends: Option<Arc<Ends>>,
    at_end: bool,
}

impl EndWatch {
    pub(super) fn new(ends: Option<Arc<Ends>>) -> Self {
        Self {
            ends,
            at_end: false,
        }
    }

    /// This sink holds the end of its stream.
    pub(super) fn reached(&mut self) {
        if !std::mem::replace(&mut self.at_end, true)
            && let Some(ends) = &self.ends
        {
            ends.playing.fetch_sub(1, Ordering::AcqRel);
            ends.changed.notify_waiters();
        }
    }

    /// A seek took this sink back from it.
    pub(super) fn reopened(&mut self) {
        if std::mem::replace(&mut self.at_end, false)
            && let Some(ends) = &self.ends
        {
            ends.playing.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Whether another sink of the graph still plays.
    pub(super) fn others_playing(&self) -> bool {
        self.ends
            .as_ref()
            .is_some_and(|ends| ends.playing.load(Ordering::Acquire) > usize::from(!self.at_end))
    }

    /// Completes when the next sink reaches its end. Registered before it is
    /// returned: take it, then check, then await.
    pub(super) fn changed(&self) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
        match &self.ends {
            Some(ends) => {
                let mut notified: Pin<Box<Notified<'_>>> = Box::pin(ends.changed.notified());
                notified.as_mut().enable();
                notified
            }
            None => Box::pin(std::future::pending()),
        }
    }
}

impl Drop for EndWatch {
    /// The sink is gone, however it went.
    fn drop(&mut self) {
        self.reached();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sink_waits_for_those_still_playing_and_not_for_itself() {
        let ends = Ends::new(2);
        let [mut window, mut speaker] = [(); 2].map(|()| EndWatch::new(Some(Arc::clone(&ends))));
        assert!(window.others_playing());
        window.reached();
        window.reached();
        assert!(window.others_playing() && !speaker.others_playing());
        window.reopened();
        assert!(speaker.others_playing());
        window.reached();
        speaker.reached();
        assert!(!window.others_playing());
    }

    /// A sink that failed, or was cancelled, is not waited for.
    #[tokio::test]
    async fn a_sink_that_is_gone_is_at_its_end() {
        let ends = Ends::new(2);
        let [mut window, speaker] = [(); 2].map(|()| EndWatch::new(Some(Arc::clone(&ends))));
        window.reached();
        let changed = window.changed();
        drop(speaker);
        changed.await;
        assert!(!window.others_playing());
    }

    #[test]
    fn a_sink_on_its_own_waits_for_nobody() {
        let mut alone = EndWatch::new(None);
        assert!(!alone.others_playing());
        alone.reached();
        assert!(!alone.others_playing());
    }
}
