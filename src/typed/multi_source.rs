//! Multi-source operators for combining streams.
//!
//! This module provides operators that combine multiple input streams:
//!
//! - [`merge`]: Interleaves items from multiple sources
//! - [`zip`]: Pairs items from two sources one-to-one
//! - [`join`]: Joins items based on a key function
//! - [`temporal_join`]: Joins items based on timestamps
//!
//! # Examples
//!
//! ```rust,ignore
//! use parallax::typed::{from_iter, merge, zip, pipeline};
//!
//! // Merge two sources
//! let source1 = from_iter(vec![1, 2, 3]);
//! let source2 = from_iter(vec![4, 5, 6]);
//! let merged = merge(source1, source2);
//!
//! // Zip two sources
//! let left = from_iter(vec!["a", "b", "c"]);
//! let right = from_iter(vec![1, 2, 3]);
//! let zipped = zip(left, right); // yields ("a", 1), ("b", 2), ("c", 3)
//! ```

use super::element::TypedSource;
use crate::error::Result;
use crate::temporal::{AlignmentStrategy, JoinWindow, TemporalJoin, Timestamp};
use std::time::Duration;

/// A source that merges two sources by alternating their outputs.
pub struct Merge<A, B>
where
    A: TypedSource,
    B: TypedSource<Output = A::Output>,
{
    left: A,
    right: B,
    use_left: bool,
    left_done: bool,
    right_done: bool,
}

impl<A, B> Merge<A, B>
where
    A: TypedSource,
    B: TypedSource<Output = A::Output>,
{
    /// Create a new merge source.
    pub fn new(left: A, right: B) -> Self {
        Self {
            left,
            right,
            use_left: true,
            left_done: false,
            right_done: false,
        }
    }
}

impl<A, B> TypedSource for Merge<A, B>
where
    A: TypedSource,
    B: TypedSource<Output = A::Output>,
{
    type Output = A::Output;

    fn produce(&mut self) -> Result<Option<Self::Output>> {
        loop {
            if self.left_done && self.right_done {
                return Ok(None);
            }

            if self.use_left && !self.left_done {
                match self.left.produce()? {
                    Some(item) => {
                        self.use_left = false;
                        return Ok(Some(item));
                    }
                    None => {
                        self.left_done = true;
                    }
                }
            }

            if !self.use_left && !self.right_done {
                match self.right.produce()? {
                    Some(item) => {
                        self.use_left = true;
                        return Ok(Some(item));
                    }
                    None => {
                        self.right_done = true;
                    }
                }
            }

            // If one side is done, keep pulling from the other
            if self.left_done && !self.right_done {
                self.use_left = false;
            } else if self.right_done && !self.left_done {
                self.use_left = true;
            }
        }
    }
}

/// Create a merge source from two sources.
pub fn merge<A, B>(left: A, right: B) -> Merge<A, B>
where
    A: TypedSource,
    B: TypedSource<Output = A::Output>,
{
    Merge::new(left, right)
}

/// A source that zips two sources together, producing pairs.
pub struct Zip<A, B>
where
    A: TypedSource,
    B: TypedSource,
{
    left: A,
    right: B,
}

impl<A, B> Zip<A, B>
where
    A: TypedSource,
    B: TypedSource,
{
    /// Create a new zip source.
    pub fn new(left: A, right: B) -> Self {
        Self { left, right }
    }
}

impl<A, B> TypedSource for Zip<A, B>
where
    A: TypedSource,
    B: TypedSource,
{
    type Output = (A::Output, B::Output);

    fn produce(&mut self) -> Result<Option<Self::Output>> {
        match (self.left.produce()?, self.right.produce()?) {
            (Some(a), Some(b)) => Ok(Some((a, b))),
            _ => Ok(None),
        }
    }
}

/// Create a zip source from two sources.
pub fn zip<A, B>(left: A, right: B) -> Zip<A, B>
where
    A: TypedSource,
    B: TypedSource,
{
    Zip::new(left, right)
}

/// A source that joins two sources based on a key function.
pub struct Join<A, B, K, FA, FB>
where
    A: TypedSource,
    B: TypedSource,
    K: Eq + std::hash::Hash,
    FA: Fn(&A::Output) -> K,
    FB: Fn(&B::Output) -> K,
{
    left: A,
    right: B,
    left_key: FA,
    right_key: FB,
    /// What waits for a partner, by key, in arrival order: an item with a key
    /// already waiting queues behind it. One item per key used to be kept,
    /// and a second replaced the first, which was never emitted (#546).
    left_buffer: std::collections::HashMap<K, std::collections::VecDeque<A::Output>>,
    right_buffer: std::collections::HashMap<K, std::collections::VecDeque<B::Output>>,
    left_done: bool,
    right_done: bool,
}

impl<A, B, K, FA, FB> Join<A, B, K, FA, FB>
where
    A: TypedSource,
    B: TypedSource,
    K: Eq + std::hash::Hash + Clone,
    A::Output: Clone,
    B::Output: Clone,
    FA: Fn(&A::Output) -> K,
    FB: Fn(&B::Output) -> K,
{
    /// Create a new join source.
    pub fn new(left: A, right: B, left_key: FA, right_key: FB) -> Self {
        Self {
            left,
            right,
            left_key,
            right_key,
            left_buffer: std::collections::HashMap::new(),
            right_buffer: std::collections::HashMap::new(),
            left_done: false,
            right_done: false,
        }
    }
}

impl<A, B, K, FA, FB> TypedSource for Join<A, B, K, FA, FB>
where
    A: TypedSource,
    B: TypedSource,
    K: Eq + std::hash::Hash + Clone + Send + 'static,
    A::Output: Clone + Send + 'static,
    B::Output: Clone + Send + 'static,
    FA: Fn(&A::Output) -> K + Send,
    FB: Fn(&B::Output) -> K + Send,
{
    type Output = (A::Output, B::Output);

    fn produce(&mut self) -> Result<Option<Self::Output>> {
        loop {
            // Try to find a match in buffers
            let matching_key = self
                .left_buffer
                .keys()
                .find(|k| self.right_buffer.contains_key(*k))
                .cloned();

            if let Some(key) = matching_key {
                let left_val = take_waiting(&mut self.left_buffer, &key).expect("found above");
                let right_val = take_waiting(&mut self.right_buffer, &key).expect("found above");
                return Ok(Some((left_val, right_val)));
            }

            // Both done and no matches
            if self.left_done && self.right_done {
                return Ok(None);
            }

            // Pull from left
            if !self.left_done {
                match self.left.produce()? {
                    Some(item) => {
                        let key = (self.left_key)(&item);
                        if let Some(right_val) = take_waiting(&mut self.right_buffer, &key) {
                            return Ok(Some((item, right_val)));
                        }
                        self.left_buffer.entry(key).or_default().push_back(item);
                    }
                    None => self.left_done = true,
                }
            }

            // Pull from right
            if !self.right_done {
                match self.right.produce()? {
                    Some(item) => {
                        let key = (self.right_key)(&item);
                        if let Some(left_val) = take_waiting(&mut self.left_buffer, &key) {
                            return Ok(Some((left_val, item)));
                        }
                        self.right_buffer.entry(key).or_default().push_back(item);
                    }
                    None => self.right_done = true,
                }
            }
        }
    }
}

/// The oldest item waiting under `key`, if any; a key with nothing left
/// waiting is removed.
fn take_waiting<K, T>(
    waiting: &mut std::collections::HashMap<K, std::collections::VecDeque<T>>,
    key: &K,
) -> Option<T>
where
    K: Eq + std::hash::Hash,
{
    let queue = waiting.get_mut(key)?;
    let item = queue.pop_front();
    if queue.is_empty() {
        waiting.remove(key);
    }
    item
}

/// Create a join source that joins two sources based on key functions.
///
/// Items pair one to one by key, each side in the order it arrived: a second
/// left item with a key pairs with the second right item with that key. What
/// has no partner when both sources end is dropped.
pub fn join<A, B, K, FA, FB>(
    left: A,
    right: B,
    left_key: FA,
    right_key: FB,
) -> Join<A, B, K, FA, FB>
where
    A: TypedSource,
    B: TypedSource,
    K: Eq + std::hash::Hash + Clone,
    A::Output: Clone,
    B::Output: Clone,
    FA: Fn(&A::Output) -> K,
    FB: Fn(&B::Output) -> K,
{
    Join::new(left, right, left_key, right_key)
}

/// A timestamped value for temporal operations.
#[derive(Debug, Clone)]
pub struct Timestamped<T> {
    /// The timestamp.
    pub timestamp: Timestamp,
    /// The value.
    pub value: T,
}

impl<T> Timestamped<T> {
    /// Create a new timestamped value.
    pub fn new(timestamp: Timestamp, value: T) -> Self {
        Self { timestamp, value }
    }

    /// Create a timestamped value from milliseconds.
    pub fn from_millis(millis: u64, value: T) -> Self {
        Self::new(Timestamp::from_millis(millis), value)
    }
}

/// A source that performs temporal joining of two timestamped sources.
///
/// It matches with [`TemporalJoin::try_emit`], and at the end of its inputs
/// with [`TemporalJoin::finish`], so it pairs nothing under
/// [`AlignmentStrategy::Interpolate`](crate::temporal::AlignmentStrategy::Interpolate):
/// that strategy needs a right side that can be interpolated, and
/// [`TemporalJoin::try_emit_interpolated`].
pub struct TemporalJoinSource<A, B>
where
    A: TypedSource,
    B: TypedSource,
    A::Output: Clone,
    B::Output: Clone,
{
    left: A,
    right: B,
    joiner: TemporalJoin<A::Output, B::Output>,
    left_done: bool,
    right_done: bool,
    get_left_ts: Box<dyn Fn(&A::Output) -> Timestamp + Send>,
    get_right_ts: Box<dyn Fn(&B::Output) -> Timestamp + Send>,
}

impl<A, B> TemporalJoinSource<A, B>
where
    A: TypedSource,
    B: TypedSource,
    A::Output: Clone,
    B::Output: Clone,
{
    /// Create a new temporal join source.
    pub fn new<FL, FR>(
        left: A,
        right: B,
        window: JoinWindow,
        get_left_ts: FL,
        get_right_ts: FR,
    ) -> Self
    where
        FL: Fn(&A::Output) -> Timestamp + Send + 'static,
        FR: Fn(&B::Output) -> Timestamp + Send + 'static,
    {
        Self {
            left,
            right,
            joiner: TemporalJoin::with_config(window),
            left_done: false,
            right_done: false,
            get_left_ts: Box::new(get_left_ts),
            get_right_ts: Box::new(get_right_ts),
        }
    }
}

impl<A, B> TypedSource for TemporalJoinSource<A, B>
where
    A: TypedSource,
    B: TypedSource,
    A::Output: Clone + Send + 'static,
    B::Output: Clone + Send + 'static,
{
    type Output = (A::Output, B::Output);

    fn produce(&mut self) -> Result<Option<Self::Output>> {
        use crate::temporal::JoinResult;

        loop {
            // Once both inputs have ended nothing more will arrive, so the
            // join gives up what it cannot match instead of waiting for it.
            // `try_emit` alone waited for ever there, and this loop spun at
            // 100% without answering the end of the stream (#544).
            let exhausted = self.left_done && self.right_done;
            let next = if exhausted {
                self.joiner.finish()
            } else {
                self.joiner.try_emit()
            };
            match next {
                Some(JoinResult::Matched(a, b)) => return Ok(Some((a, b))),
                // An item no partner reached, or one too old: skipped, and
                // the join asked again.
                Some(JoinResult::LeftOnly(_) | JoinResult::RightOnly(_) | JoinResult::Dropped) => {
                    continue;
                }
                Some(JoinResult::Pending) | None => {}
            }
            if exhausted {
                // `finish` answers `None` only once the join is empty.
                return Ok(None);
            }

            // Pull from left
            if !self.left_done {
                match self.left.produce()? {
                    Some(item) => {
                        let ts = (self.get_left_ts)(&item);
                        self.joiner.push_left(ts, item);
                    }
                    None => self.left_done = true,
                }
            }

            // Pull from right
            if !self.right_done {
                match self.right.produce()? {
                    Some(item) => {
                        let ts = (self.get_right_ts)(&item);
                        self.joiner.push_right(ts, item);
                    }
                    None => self.right_done = true,
                }
            }
        }
    }
}

/// Create a temporal join source with tolerance-based alignment.
pub fn temporal_join<A, B, FL, FR>(
    left: A,
    right: B,
    tolerance: Duration,
    get_left_ts: FL,
    get_right_ts: FR,
) -> TemporalJoinSource<A, B>
where
    A: TypedSource,
    B: TypedSource,
    A::Output: Clone,
    B::Output: Clone,
    FL: Fn(&A::Output) -> Timestamp + Send + 'static,
    FR: Fn(&B::Output) -> Timestamp + Send + 'static,
{
    let window = JoinWindow::default().with_strategy(AlignmentStrategy::Tolerance(tolerance));
    TemporalJoinSource::new(left, right, window, get_left_ts, get_right_ts)
}

/// Create a temporal join source with custom window configuration.
pub fn temporal_join_with_window<A, B, FL, FR>(
    left: A,
    right: B,
    window: JoinWindow,
    get_left_ts: FL,
    get_right_ts: FR,
) -> TemporalJoinSource<A, B>
where
    A: TypedSource,
    B: TypedSource,
    A::Output: Clone,
    B::Output: Clone,
    FL: Fn(&A::Output) -> Timestamp + Send + 'static,
    FR: Fn(&B::Output) -> Timestamp + Send + 'static,
{
    TemporalJoinSource::new(left, right, window, get_left_ts, get_right_ts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::typed::from_iter;

    #[test]
    fn test_merge_two_sources() {
        let left = from_iter(vec![1, 3, 5]);
        let right = from_iter(vec![2, 4, 6]);
        let mut merged = merge(left, right);

        let mut results = Vec::new();
        while let Ok(Some(item)) = merged.produce() {
            results.push(item);
        }

        // Should alternate
        assert_eq!(results, vec![1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn test_merge_unequal_lengths() {
        let left = from_iter(vec![1, 2]);
        let right = from_iter(vec![3, 4, 5, 6]);
        let mut merged = merge(left, right);

        let mut results = Vec::new();
        while let Ok(Some(item)) = merged.produce() {
            results.push(item);
        }

        assert_eq!(results.len(), 6);
        assert!(results.contains(&1));
        assert!(results.contains(&6));
    }

    #[test]
    fn test_zip_two_sources() {
        let left = from_iter(vec!["a", "b", "c"]);
        let right = from_iter(vec![1, 2, 3]);
        let mut zipped = zip(left, right);

        let mut results = Vec::new();
        while let Ok(Some(item)) = zipped.produce() {
            results.push(item);
        }

        assert_eq!(results, vec![("a", 1), ("b", 2), ("c", 3)]);
    }

    #[test]
    fn test_zip_unequal_lengths() {
        let left = from_iter(vec![1, 2, 3, 4, 5]);
        let right = from_iter(vec![10, 20]);
        let mut zipped = zip(left, right);

        let mut results = Vec::new();
        while let Ok(Some(item)) = zipped.produce() {
            results.push(item);
        }

        // Stops at shorter length
        assert_eq!(results, vec![(1, 10), (2, 20)]);
    }

    #[test]
    fn test_join_by_key() {
        #[derive(Clone, Debug, PartialEq)]
        struct Left {
            id: i32,
            name: String,
        }
        #[derive(Clone, Debug, PartialEq)]
        struct Right {
            id: i32,
            value: i32,
        }

        let left = from_iter(vec![
            Left {
                id: 1,
                name: "one".to_string(),
            },
            Left {
                id: 2,
                name: "two".to_string(),
            },
            Left {
                id: 3,
                name: "three".to_string(),
            },
        ]);
        let right = from_iter(vec![
            Right { id: 2, value: 200 },
            Right { id: 1, value: 100 },
            Right { id: 4, value: 400 }, // No match
        ]);

        let mut joined = join(left, right, |l| l.id, |r| r.id);

        let mut results = Vec::new();
        while let Ok(Some(item)) = joined.produce() {
            results.push(item);
        }

        assert_eq!(results.len(), 2);
        // Should have matched id=1 and id=2
        assert!(results.iter().any(|(l, r)| l.id == 1 && r.value == 100));
        assert!(results.iter().any(|(l, r)| l.id == 2 && r.value == 200));
    }

    #[test]
    fn test_timestamped() {
        let ts = Timestamped::from_millis(100, "data");
        assert_eq!(ts.timestamp.as_millis(), 100);
        assert_eq!(ts.value, "data");
    }

    /// Run `produce` to the end of the stream on a thread of its own, so a
    /// source that never ends fails the test instead of hanging it.
    fn drain<S>(mut source: S) -> Vec<S::Output>
    where
        S: TypedSource + 'static,
        S::Output: Send,
    {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut out = Vec::new();
            while let Ok(Some(item)) = source.produce() {
                out.push(item);
            }
            let _ = tx.send(out);
        });
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .expect("the join never answered the end of its inputs")
    }

    /// #544: with items still unmatched when both inputs end, the source
    /// span for ever instead of answering the end of the stream.
    #[test]
    fn a_temporal_join_ends_with_items_left_unmatched() {
        let left = from_iter(vec![
            Timestamped::from_millis(0, "a"),
            Timestamped::from_millis(100, "b"),
        ]);
        let right = from_iter(vec![Timestamped::from_millis(0, 1)]);
        let joined = temporal_join(
            left,
            right,
            Duration::from_millis(5),
            |l| l.timestamp,
            |r| r.timestamp,
        );
        let pairs: Vec<_> = drain(joined)
            .into_iter()
            .map(|(l, r)| (l.value, r.value))
            .collect();
        assert_eq!(pairs, vec![("a", 1)]);
    }

    /// At the end, an item that matches nothing gives way to the items
    /// behind it: 50 has no partner, and 60 pairs with 61.
    #[test]
    fn a_temporal_join_at_its_end_matches_behind_an_unmatched_item() {
        let left = from_iter(vec![
            Timestamped::from_millis(50, "a"),
            Timestamped::from_millis(60, "b"),
        ]);
        let right = from_iter(vec![
            Timestamped::from_millis(10, 1),
            Timestamped::from_millis(61, 2),
        ]);
        let joined = temporal_join(
            left,
            right,
            Duration::from_millis(5),
            |l| l.timestamp,
            |r| r.timestamp,
        );
        let pairs: Vec<_> = drain(joined)
            .into_iter()
            .map(|(l, r)| (l.value, r.value))
            .collect();
        assert_eq!(pairs, vec![("b", 2)]);
    }

    /// #546: two items with one key on each side pair in the order they
    /// arrived. The second used to replace the first, which was lost.
    #[test]
    fn join_pairs_items_that_share_a_key_in_order() {
        let left = from_iter(vec![(1, "a"), (1, "b"), (2, "c")]);
        let right = from_iter(vec![(1, 10), (2, 30), (1, 20)]);
        let pairs: Vec<_> = drain(join(left, right, |l| l.0, |r| r.0))
            .into_iter()
            .map(|(l, r)| (l.1, r.1))
            .collect();
        assert_eq!(pairs.len(), 3, "{pairs:?}");
        assert!(pairs.contains(&("a", 10)), "{pairs:?}");
        assert!(pairs.contains(&("b", 20)), "{pairs:?}");
        assert!(pairs.contains(&("c", 30)), "{pairs:?}");
    }

    #[test]
    fn test_temporal_join_exact() {
        let left = from_iter(vec![
            Timestamped::from_millis(100, "a"),
            Timestamped::from_millis(200, "b"),
            Timestamped::from_millis(300, "c"),
        ]);
        let right = from_iter(vec![
            Timestamped::from_millis(100, 1),
            Timestamped::from_millis(200, 2),
            Timestamped::from_millis(300, 3),
        ]);

        let mut joined = temporal_join(
            left,
            right,
            Duration::from_millis(10),
            |l| l.timestamp,
            |r| r.timestamp,
        );

        let mut results = Vec::new();
        while let Ok(Some((l, r))) = joined.produce() {
            results.push((l.value, r.value));
        }

        assert_eq!(results.len(), 3);
        assert!(results.contains(&("a", 1)));
        assert!(results.contains(&("b", 2)));
        assert!(results.contains(&("c", 3)));
    }

    #[test]
    fn test_temporal_join_with_tolerance() {
        let left = from_iter(vec![
            Timestamped::from_millis(100, "a"),
            Timestamped::from_millis(200, "b"),
        ]);
        let right = from_iter(vec![
            Timestamped::from_millis(95, 1),  // Within 10ms of 100
            Timestamped::from_millis(205, 2), // Within 10ms of 200
        ]);

        let mut joined = temporal_join(
            left,
            right,
            Duration::from_millis(10),
            |l| l.timestamp,
            |r| r.timestamp,
        );

        let mut results = Vec::new();
        while let Ok(Some((l, r))) = joined.produce() {
            results.push((l.value, r.value));
        }

        assert_eq!(results.len(), 2);
    }
}
