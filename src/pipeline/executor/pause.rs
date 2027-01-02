//! The pause state, and the one way to change it (#668, #747).
//!
//! In a module of its own so that the compiler holds the rule: the gate,
//! the clock wrapper and `SyncBase` are private fields here, and the handle
//! and the wind-down reach them only through these methods, so neither can
//! freeze the clock or flip the paused bit except through
//! [`PauseControl::set`].

use crate::clock::{Clock, ClockTime, PausableClock};
use crate::pipeline::bus::{BusHandle, WeakBusHandle};
use crate::pipeline::events::WeakEventSender;
use crate::pipeline::{EventSender, PipelineState, SyncBase};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::watch;

/// The pause state, and the one way to change it (#668).
///
/// A pause is in three places: the gate the producer and sink loops hold
/// on, the [`PausableClock`] the paced sinks wait against, and the paused
/// bit of [`SyncBase`], which tells a paced sink that a motionless clock is
/// meant. They used to be written one at a time, and two transitions on two
/// threads interleaved: a `pause()` inside a `resume()` found the gate
/// open, paused a clock that was still frozen (which does nothing), and
/// closed the gate, and the resume then started the clock. The sinks were
/// held while the clock ran, and the next resume released them late by the
/// whole span.
///
/// So [`set`](Self::set) changes all three under the gate's own lock, which
/// [`watch::Sender::send_if_modified`] holds around its closure, and posts
/// the transition's `StateChanged` in the same step. It is the only writer
/// of any of them: `pause()`, `resume()` and the wind-down's un-pause all go
/// through it, so every transition is posted, the wind-down's too (#745).
/// This is also the only holder of the clock and `SyncBase` the handle
/// reaches (#747): the handle reads them through
/// [`running_time`](Self::running_time) and
/// [`note_flush`](Self::note_flush), and keeps no copy to write through.
pub(super) struct PauseControl {
    /// Watched by the producer and sink loops; `true` while paused.
    gate: watch::Sender<bool>,
    /// The shared clock wrapper, when the pipeline has a started clock.
    clock: Option<Arc<PausableClock>>,
    /// The shared running-time base, when the pipeline has a clock.
    sync: Option<Arc<SyncBase>>,
    /// The wind-down's flag (`Shutdown::stop`): a run winding down is not
    /// paused. `begin()` un-pauses so that nothing on the way down waits
    /// against a frozen clock (#191), and a pause after it would freeze the
    /// clock again.
    stopping: Arc<AtomicBool>,
    /// The handle's event channel, where a transition is announced.
    ///
    /// Both channels are held weakly, because a `Stopper` and an `Ended`
    /// reach this and may outlive the run: a strong sender here kept a
    /// channel open for as long as either lived, and an `EventReceiver`
    /// looping on `recv()`, or a `Bus` on `next()`, did not end with the
    /// run. While the run lasts the handle and the tasks hold strong ones,
    /// so a transition is posted; with none left, nobody is there to hear
    /// it.
    events: WeakEventSender,
    /// The pipeline's bus, where it is announced too.
    bus: WeakBusHandle,
}

impl PauseControl {
    /// The pause state of a run that starts unpaused, behind `gate`.
    pub(super) fn new(
        gate: watch::Sender<bool>,
        clock: Option<Arc<PausableClock>>,
        sync: Option<Arc<SyncBase>>,
        stopping: Arc<AtomicBool>,
        events: EventSender,
        bus: BusHandle,
    ) -> Self {
        Self {
            gate,
            clock,
            sync,
            stopping,
            events: events.downgrade(),
            bus: bus.downgrade(),
        }
    }

    /// Pause or resume, unless it already is, or it is a pause and the run
    /// is winding down. A transition posts `StateChanged{Running → Idle}`
    /// or `{Idle → Running}` on the event channel and on the bus; a call
    /// that changes nothing posts nothing.
    ///
    /// The clock, then `SyncBase`, then the gate, then the posts. A pause
    /// freezes the clock first: from then on nothing is presented, so the
    /// few buffers a source not yet gated still produces just queue. A
    /// resume starts it first, so a sink the gate wakes paces against
    /// running time at once. The posts are inside the transition too, so
    /// the `StateChanged` messages come in the order the transitions did.
    /// Nothing in here may read the gate, whose lock it holds, or wait.
    ///
    /// So a reader of the gate (a sink's `borrow()`, the RT data thread's
    /// `borrow_and_update()`) is held up for one transition at most, and
    /// that is short and bounded: the clock's freeze or start is one
    /// reading of the inner clock under `PausableClock`'s mutex (an inner
    /// clock must not wait, and every clock in the tree is atomics), then
    /// an atomic store in `SyncBase`, then, for each channel, an upgrade of
    /// its weak sender and a send — a broadcast on the event channel and a
    /// push on the bus's unbounded queue, neither of which waits for a
    /// receiver (review 1107).
    pub(super) fn set(&self, paused: bool) {
        let (from, to) = if paused {
            (PipelineState::Running, PipelineState::Idle)
        } else {
            (PipelineState::Idle, PipelineState::Running)
        };
        self.gate.send_if_modified(|gate| {
            if *gate == paused || (paused && self.stopping.load(Ordering::Acquire)) {
                return false;
            }
            if let Some(clock) = &self.clock {
                if paused {
                    clock.pause();
                } else {
                    clock.resume();
                }
            }
            // Tell the paced sinks the freeze is deliberate: a sink that
            // gives up on a motionless clock (#265, `StallWatch`) must not
            // give up on this one — stalling is the whole point of a pause.
            if let Some(sync) = &self.sync {
                sync.set_paused(paused);
            }
            *gate = paused;
            if let Some(events) = self.events.upgrade() {
                events.send_state_changed(from, to);
            }
            if let Some(bus) = self.bus.upgrade() {
                bus.post_state_changed(from, to);
            }
            true
        });
    }

    /// Whether the pipeline is paused.
    pub(super) fn is_paused(&self) -> bool {
        *self.gate.borrow()
    }

    /// A watcher of the gate, for a wait that must not count paused time
    /// (`RtConfig::tail` in `PipelineHandle::wait`, #722). It reads the pause state
    /// and cannot change it.
    pub(super) fn watch_gate(&self) -> watch::Receiver<bool> {
        self.gate.subscribe()
    }

    /// Let the clock run at wall rate from here, whatever its inner clock
    /// does (`PausableClock::detach`). The wind-down calls it after its
    /// un-pause; it changes no pause state.
    pub(super) fn detach_clock(&self) {
        if let Some(clock) = &self.clock {
            clock.detach();
        }
    }

    /// The running time now, frozen while paused; `NONE` when the pipeline
    /// has no clock.
    pub(super) fn running_time(&self) -> ClockTime {
        match (&self.clock, &self.sync) {
            (Some(clock), Some(sync)) => sync.running_time(clock.now()),
            _ => ClockTime::NONE,
        }
    }

    /// Tell the paced sinks that a flushing seek of `epoch` is on its way
    /// (#265, `SyncBase::note_flush`). It changes no pause state.
    pub(super) fn note_flush(&self, epoch: u64) {
        if let Some(sync) = &self.sync {
            sync.note_flush(epoch);
        }
    }
}

/// What the executor's tests read to check that the three agree.
#[cfg(test)]
impl PauseControl {
    /// Whether the clock is frozen; `None` without a clock.
    pub(super) fn clock_is_paused(&self) -> Option<bool> {
        self.clock.as_ref().map(|clock| clock.is_paused())
    }

    /// Whether `SyncBase`'s paused bit is set; `None` without a clock.
    pub(super) fn sync_is_paused(&self) -> Option<bool> {
        self.sync.as_ref().map(|sync| sync.is_paused())
    }
}
