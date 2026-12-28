//! The picture a paused seek owes (#950): how a sink asks for it, and how a
//! producer hears.
//!
//! A flushing seek that lands while paused leaves every sink with nothing
//! from the new position, and the producers held. A viewer who steps a frame
//! has to see it, so each sink that takes raw video asks for one picture when
//! a flush reaches it, and is answered when it has consumed one, or when it
//! holds something that says none is coming before the resume. A producer
//! above a sink that is asking is let through its pause gate, one `produce`
//! at a time, until nobody asks.
//!
//! One cell per sink, written by that sink's task alone, so an ask and its
//! answer cannot be taken in the wrong order. It is asked for when the flush
//! *arrives*, wherever it began: a source, a demuxer in the middle of the
//! graph, a refinement round nobody downstream sent. And it is taken back
//! when the task ends, whatever ended it.
//!
//! Fully async graphs only: no event crosses an RT bridge, so a sink behind
//! one never sees a flush, and a hybrid run gets no cells at all.

use super::*;

/// How long a producer goes on for one flush. A picture is a decoder's
/// restart away, and a long 4K group of pictures in software can take
/// seconds, but a source that loops over a stream its decoder makes nothing
/// of would never stop.
pub(super) const PREROLL_LIMIT: Duration = Duration::from_secs(30);

/// How often a producer still goes round for the other sinks once one of
/// them has its picture. They are fed from the same place, so theirs is a
/// decoder's delay away. One that can get none (a closed valve in front of
/// it) must not have the source run on: where every link on the way sheds,
/// nothing else would stop it, and the film would be somewhere else at the
/// resume.
pub(super) const PREROLL_TAIL: u32 = 64;

/// The cell a sink asks through.
#[derive(Debug, Default)]
pub(super) struct Picture {
    /// The epoch of the flush that wants a picture, or 0.
    asked: AtomicU64,
    /// The epoch of the last one that got it, or 0.
    answered: AtomicU64,
}

pub(super) type PictureCell = Arc<Picture>;

/// The sink's side. `None` for a sink that takes no raw video, which never
/// asks.
pub(super) struct PictureOwed(Option<PictureCell>);

impl PictureOwed {
    pub(super) fn new(cell: Option<PictureCell>) -> Self {
        Self(cell)
    }

    /// A flush of `epoch` arrived: a picture is owed.
    pub(super) fn ask(&self, epoch: u64) {
        if let Some(cell) = &self.0 {
            cell.answered.store(0, Ordering::Release);
            cell.asked.store(epoch.max(1), Ordering::Release);
        }
    }

    /// The picture was taken, or none is coming before the resume.
    pub(super) fn settle(&self) {
        if let Some(cell) = &self.0 {
            let epoch = cell.asked.load(Ordering::Acquire);
            if epoch != 0 {
                cell.answered.store(epoch, Ordering::Release);
                cell.asked.store(0, Ordering::Release);
            }
        }
    }

    /// Whether this is a sink of pictures.
    pub(super) fn takes_pictures(&self) -> bool {
        self.0.is_some()
    }

    pub(super) fn is_asked(&self) -> bool {
        self.0
            .as_ref()
            .is_some_and(|cell| cell.asked.load(Ordering::Acquire) != 0)
    }
}

impl Drop for PictureOwed {
    /// The sink is gone, and nobody waits for its picture.
    fn drop(&mut self) {
        if let Some(cell) = &self.0 {
            cell.asked.store(0, Ordering::Release);
        }
    }
}

/// A producer's side: the cells of the sinks below it.
pub(super) struct PrerollWatch {
    /// The producer, for the log.
    name: String,
    cells: Vec<PictureCell>,
    answering: Option<Answering>,
}

/// The flush a producer is making a picture for.
struct Answering {
    epoch: u64,
    /// When this producer first heard of it.
    since: tokio::time::Instant,
    /// Rounds gone since another sink had its picture ([`PREROLL_TAIL`]).
    tail: u32,
    /// [`PREROLL_LIMIT`] or the tail ran out.
    given_up: bool,
}

impl PrerollWatch {
    pub(super) fn new(name: &str, cells: Vec<PictureCell>) -> Self {
        Self {
            name: name.to_string(),
            cells,
            answering: None,
        }
    }

    /// Whether a sink below still waits for a picture that producing may
    /// bring. Asked while paused, before each `produce`.
    pub(super) fn wanted(&mut self) -> bool {
        let epoch = self
            .cells
            .iter()
            .map(|cell| cell.asked.load(Ordering::Acquire))
            .max()
            .unwrap_or(0);
        if epoch == 0 {
            self.answering = None;
            return false;
        }
        let now = tokio::time::Instant::now();
        if self.answering.as_ref().is_none_or(|a| a.epoch != epoch) {
            self.answering = Some(Answering {
                epoch,
                since: now,
                tail: 0,
                given_up: false,
            });
        }
        let Some(answering) = &mut self.answering else {
            return false;
        };
        if !answering.given_up && now - answering.since >= PREROLL_LIMIT {
            answering.given_up = true;
            tracing::warn!(
                "'{}': no picture for the seek in {PREROLL_LIMIT:?} while paused; \
                 waiting for the resume",
                self.name
            );
        }
        if !answering.given_up
            && self
                .cells
                .iter()
                .any(|cell| cell.answered.load(Ordering::Acquire) == epoch)
        {
            answering.tail += 1;
            answering.given_up = answering.tail > PREROLL_TAIL;
        }
        !answering.given_up
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell() -> PictureCell {
        PictureCell::default()
    }

    #[test]
    fn a_picture_is_owed_from_the_flush_until_it_is_settled_or_the_sink_ends() {
        let cell = cell();
        let owed = PictureOwed::new(Some(Arc::clone(&cell)));
        let mut watch = PrerollWatch::new("src", vec![cell]);
        assert!(!owed.is_asked() && !watch.wanted());
        // A flush that names no epoch asks as well.
        owed.ask(0);
        assert!(owed.is_asked() && watch.wanted());
        owed.settle();
        assert!(!owed.is_asked() && !watch.wanted());
        owed.ask(16);
        assert!(watch.wanted());
        drop(owed);
        assert!(!watch.wanted(), "nobody is there to take it");
    }

    #[test]
    fn a_sink_that_takes_no_pictures_never_asks() {
        let owed = PictureOwed::new(None);
        owed.ask(16);
        assert!(!owed.is_asked());
        assert!(!PrerollWatch::new("src", Vec::new()).wanted());
    }

    #[test]
    fn every_sink_below_is_waited_for() {
        let cells = [cell(), cell()];
        let owed = cells.clone().map(|cell| PictureOwed::new(Some(cell)));
        let mut watch = PrerollWatch::new("src", cells.to_vec());
        owed.iter().for_each(|owed| owed.ask(16));
        owed[0].settle();
        assert!(watch.wanted());
        owed[1].settle();
        assert!(!watch.wanted());
    }

    /// One that gets none while another has its picture is not waited for
    /// long, and a newer flush gets the whole tail again.
    #[test]
    fn a_sink_that_gets_no_picture_is_left_behind_by_one_that_did() {
        let cells = [cell(), cell()];
        let owed = cells.clone().map(|cell| PictureOwed::new(Some(cell)));
        let mut watch = PrerollWatch::new("src", cells.to_vec());
        for epoch in [16, 32] {
            owed.iter().for_each(|owed| owed.ask(epoch));
            assert!((0..200).all(|_| watch.wanted()), "neither has one yet");
            owed[0].settle();
            assert_eq!((0..200).filter(|_| watch.wanted()).count(), 64);
        }
    }

    /// A producer nobody below can satisfy gives up, and a newer flush gets
    /// the whole time again.
    #[tokio::test(start_paused = true)]
    async fn producing_for_a_picture_that_never_comes_ends() {
        let cell = cell();
        let owed = PictureOwed::new(Some(Arc::clone(&cell)));
        let mut watch = PrerollWatch::new("src", vec![cell]);
        owed.ask(16);
        assert!(watch.wanted());
        tokio::time::advance(PREROLL_LIMIT - Duration::from_millis(1)).await;
        assert!(watch.wanted());
        tokio::time::advance(Duration::from_millis(1)).await;
        assert!(!watch.wanted());
        assert!(owed.is_asked(), "the sink would still take one");
        owed.ask(32);
        assert!(watch.wanted());
        tokio::time::advance(PREROLL_LIMIT).await;
        assert!(!watch.wanted());
    }
}
