//! Fetching: the follower that walks a media playlist and the forwarder that
//! hands its segments on.

use super::*;

/// The fetch task: two halves, run side by side.
///
/// The **follower** owns the playlist. It starts each segment's download as
/// the playlist lists it and hands the download — already running — to the
/// forwarder, through a queue that holds
/// [`segments_ahead`](HlsSrcConfig::with_segments_ahead) (one by default).
/// The **forwarder** streams each download's bytes to the source, in order,
/// at whatever pace the pipeline takes them.
///
/// So while the pipeline is still being fed one segment the next are already
/// arriving: their requests do not wait behind the first one's last byte,
/// and a segment that is going to fail fails early. It is bounded at that —
/// one being forwarded, the queue's worth ahead — because a download does
/// not slow down for the pipeline, and "ahead" with no limit is the whole
/// stream in memory.
///
/// Joined, not spawned apart: aborting the one task that runs both, which is
/// what dropping the source does, drops every download with it. With an
/// audio rendition (#360) there are two such pairs, one per lane, and the
/// one task runs all four.
pub(super) async fn fetch(lanes: Vec<(Follower, Forwarder)>) {
    futures::future::join_all(lanes.into_iter().map(|(follower, forwarder)| async move {
        tokio::join!(follower.run(), forwarder.run());
    }))
    .await;
}

/// The consumer went away: stop quietly.
pub(super) struct Gone;

/// What the follower hands the forwarder.
pub(super) enum Step {
    /// A segment, its download under way.
    Segment(Download),
    /// Nothing follows: the item that ends the stream.
    End(Item),
}

/// A segment being downloaded by a task of its own.
pub(super) struct Download {
    pub(super) place: Place,
    /// Not continuous with the segment before it: the playlist said so, or
    /// the follower skipped to get here.
    pub(super) discont: bool,
    /// The initialization segment this one is read with, for a
    /// fragmented-MP4 presentation. Carried by every download and sent by
    /// the forwarder only where it is needed — the forwarder is the one
    /// that knows what the consumer last saw.
    pub(super) init: Option<(MapKey, Bytes)>,
    /// The body as it arrives. Unbounded, which means bounded by the
    /// segment: the download runs at the network's pace, not the pipeline's.
    pub(super) parts: mpsc::UnboundedReceiver<Part>,
    /// How much of it has arrived and been handed on, for the buffer level.
    pub(super) pending: Arc<Pending>,
    pub(super) _task: Option<AbortOnDrop>,
}

/// Which initialization segment: its resolved address and its byte range.
pub(super) type MapKey = (String, Option<(u64, u64)>);

/// An initialization segment is a header. One that claims to be larger
/// than this is not one.
pub(super) const MAX_INIT_SEGMENT: usize = 16 * 1024 * 1024;

/// How far into an answer a segment's byte range is looked for when the
/// server sent the whole resource instead of the range. Past this the
/// segment fails: every segment would cost the file up to it.
pub(super) const MAX_RANGE_SKIP: u64 = 32 * 1024 * 1024;

pub(super) enum Part {
    Data(Bytes),
    /// The segment arrived whole.
    Done,
    /// It did not: why. Before any `Data`, nothing of it was received.
    Failed(String),
}

/// Aborts the task when dropped, so that a download nobody is waiting for
/// stops.
pub(super) struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Download one segment into `parts`.
pub(super) struct SegmentJob {
    pub(super) loader: Loader,
    pub(super) url: String,
    pub(super) byte_range: Option<m3u8::PartRange>,
    pub(super) retries: u32,
    pub(super) timeout: Duration,
    pub(super) counters: Arc<HlsCounters>,
    /// What to call the segment in a message.
    pub(super) what: String,
    pub(super) pending: Arc<Pending>,
    /// A part of a segment (LL-HLS), which is not counted as a segment
    /// fetched.
    pub(super) part: bool,
}

/// Marks a download over when the job ends, whichever way it does —
/// returned, or aborted with the task.
struct MarkDone(Arc<Pending>);

impl Drop for MarkDone {
    fn drop(&mut self) {
        self.0.done.store(true, Ordering::Release);
    }
}

impl SegmentJob {
    fn fetched(&self) {
        if !self.part {
            self.counters
                .segments_fetched
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) async fn run(self, parts: mpsc::UnboundedSender<Part>) {
        let _done = MarkDone(self.pending.clone());
        let what = &self.what;
        let mut attempt = 0;
        // An open-ended range (a preload hint with no length) is the rest of
        // a resource still being written, read to its end, and the follower
        // does not ask for the parts it covers. One that stops part way is
        // asked for again from where it stopped (#347): that is the only
        // way the rest arrives, and nothing is sent twice. Stopping part
        // way is a stall, or a clean end short of the total a 206 states
        // (a proxy that closed, a server that sends only the hinted part).
        // A 206 that states no total is asked once more from where it
        // ended, and a 416 to that is the end. `attempt` counts the answers
        // that brought nothing, so a resource sent in pieces is not cut off
        // by the retry limit.
        let open_ended = self.byte_range.is_some_and(|range| range.length.is_none());
        // Bytes handed on, from the range's start.
        let mut handed = 0u64;
        let mut forwarded = false;
        // The last answer ended cleanly, with no total to say it was short:
        // the next request only asks whether there is more.
        let mut confirming = false;
        'request: loop {
            let confirm = std::mem::take(&mut confirming);
            // `handed` moves only an open-ended range: it is the only kind
            // asked for again once begun.
            let byte_range = self.byte_range.map(|range| m3u8::PartRange {
                offset: range.offset + handed,
                length: range.length,
            });
            let mut response = loop {
                let mut request = self.loader.get(&self.url);
                if let Some(range) = byte_range {
                    let offset = range.offset;
                    let header = match range.length {
                        // A preload hint may not know where its part ends.
                        None => format!("bytes={offset}-"),
                        Some(len) => {
                            // The parser refuses an empty or overflowing
                            // range; checked again here because a `Segment`
                            // can also be built by hand.
                            let Some(last) =
                                offset.checked_add(len).and_then(|end| end.checked_sub(1))
                            else {
                                let _ = parts.send(Part::Failed(format!(
                                    "{what}: a byte range of {len} bytes at {offset} names nothing"
                                )));
                                return;
                            };
                            format!("bytes={offset}-{last}")
                        }
                    };
                    request = request.header("Range", header);
                }
                // An open-ended request asks for everything from a byte,
                // and its answer's status is read here, not by the client.
                // A 416 to a resume says the resource ends where the last
                // answer did. To the first request it is a refusal: a
                // server that does not hold a hinted request may answer it
                // before the part exists. Taken as the end, it would leave
                // the parts the hint covers to nobody, since the follower
                // passes over them as on their way. Retried, it fails the
                // part when the retries run out, and the next segment is
                // marked discontinuous.
                if open_ended {
                    request = request.accept_any_status();
                }
                // A 206 must carry the bytes from where they were asked for,
                // and say so (`partial_start`, #753): one that starts
                // elsewhere, or past byte zero does not say where it starts,
                // would be forwarded as the range, the stream shifted with
                // nothing said. It is refused before a byte of it is read,
                // and retried as a failed request is: nothing is sent twice,
                // since an answer that resumes is asked for from where the
                // last one ended. A confirmation is held to it too: refused,
                // it is retried, then ends the segment where the answer
                // before it was cut, as a failed resume does.
                let requested = byte_range.map_or(0, |range| range.offset);
                let sent = request
                    .send()
                    .await
                    .and_then(|response| match response.status() {
                        status @ 200..=299 => {
                            partial_start(status, response.header("Content-Range"), requested)
                                .map(|_| response)
                        }
                        416 if handed > 0 => Ok(response),
                        status => Err(Error::Element(format!("answered {status}"))),
                    });
                match sent {
                    Ok(response) if response.status() == 416 => {
                        self.fetched();
                        let _ = parts.send(Part::Done);
                        return;
                    }
                    // Asked whether there is more, and answered with the
                    // whole resource: a cache, or a server that stopped
                    // honouring ranges. Everything up to here was forwarded,
                    // and nothing says more is coming, so this is the end,
                    // not a resource read again from its top to be skipped.
                    Ok(response) if confirm && response.status() != 206 => {
                        self.fetched();
                        let _ = parts.send(Part::Done);
                        return;
                    }
                    Ok(response) => break response,
                    Err(e) if attempt < self.retries => {
                        attempt += 1;
                        self.counters
                            .segments_retried
                            .fetch_add(1, Ordering::Relaxed);
                        tracing::debug!("hlssrc: {what}: {e}, retry {attempt}");
                        tokio::time::sleep(full_jitter(
                            Duration::from_millis(200),
                            Duration::from_secs(2),
                            attempt,
                        ))
                        .await;
                    }
                    Err(e) => {
                        let _ = parts.send(Part::Failed(format!("{what}: {e}")));
                        return;
                    }
                }
            };
            // A range is a request (#371). A server, or a cache in front of
            // one, may answer with the whole resource instead — 200, not 206
            // — and forwarded as it came that is the whole file once per
            // segment that names a piece of it. So the range is cut out of
            // whatever the answer is: `skip` bytes are let go by, and at most
            // `left` are forwarded, which also holds a 206 to the length that
            // was asked for. Where a 206 starts was checked as it arrived.
            // What the whole resource comes to, when a 206 says: an
            // open-ended answer that ends before it was cut, not finished.
            let partial = response.status() == 206;
            let total = partial
                .then(|| {
                    response
                        .header("Content-Range")
                        .and_then(parse_content_range_total)
                })
                .flatten();
            let answer_began = handed;
            let (mut skip, mut left) = match byte_range {
                Some(range) if response.status() != 206 => (range.offset, range.length),
                Some(range) => (0, range.length),
                None => (0, None),
            };
            // What the segment will come to, for the buffer level: a range
            // is its length, a whole answer what it says it is (less what is
            // cut from its head), and an answer that resumes one what came
            // before it besides.
            if let Some(size) = left.or_else(|| {
                response
                    .content_length()
                    .map(|length| length.saturating_sub(skip))
            }) {
                self.pending
                    .expected
                    .store(handed + size, Ordering::Relaxed);
            }
            if skip > MAX_RANGE_SKIP {
                // Reading up to each segment from the top of the file is the
                // file downloaded once per segment.
                let _ = parts.send(Part::Failed(format!(
                    "{what}: its byte range was not honoured (status {}), and it starts \
                     {skip} bytes in",
                    response.status()
                )));
                return;
            }
            // From here on the segment has begun, and may already be on its
            // way downstream, so a failure cannot be retried from the first
            // byte without sending those bytes twice. It ends the segment
            // where it is, and the forwarder starts the next one
            // discontinuous; an open-ended range is asked for again from
            // where it stopped instead, while its retries last.
            loop {
                let part = match body_chunk(&mut response, self.timeout).await {
                    Ok(Some(mut bytes)) => {
                        self.counters.bytes.add(bytes.len() as u64);
                        if skip > 0 {
                            let gone = skip.min(bytes.len() as u64);
                            let _ = bytes.split_to(gone as usize);
                            skip -= gone;
                        }
                        if let Some(left) = &mut left {
                            bytes.truncate((*left).min(bytes.len() as u64) as usize);
                            *left -= bytes.len() as u64;
                        }
                        if bytes.is_empty() && left != Some(0) {
                            continue;
                        }
                        forwarded |= !bytes.is_empty();
                        handed += bytes.len() as u64;
                        if !bytes.is_empty() {
                            attempt = 0;
                        }
                        self.pending
                            .received
                            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
                        Part::Data(bytes)
                    }
                    // The body ended before the range began: the resource is
                    // shorter than the playlist says, and there is nothing of
                    // this segment to play. (One that ends part way through
                    // the range is a short segment, as a short 206 is.)
                    Ok(None) if !forwarded && left.is_some_and(|left| left > 0) => {
                        Part::Failed(format!(
                            "{what}: its byte range starts past the end of what the server sent"
                        ))
                    }
                    Ok(None) if open_ended && partial => {
                        let reached =
                            byte_range.map_or(0, |range| range.offset) + (handed - answer_began);
                        let brought = handed > answer_began;
                        match total {
                            // Cut short of what it said it comes to.
                            Some(total) if reached < total => {
                                if !brought {
                                    attempt += 1;
                                }
                                if attempt > self.retries {
                                    Part::Failed(format!(
                                        "{what}: ended at byte {reached} of {total}"
                                    ))
                                } else {
                                    self.counters
                                        .segments_retried
                                        .fetch_add(1, Ordering::Relaxed);
                                    tracing::debug!(
                                        "hlssrc: {what}: ended at byte {reached} of {total}; \
                                         asking for the rest"
                                    );
                                    if !brought {
                                        tokio::time::sleep(full_jitter(
                                            Duration::from_millis(200),
                                            Duration::from_secs(2),
                                            attempt,
                                        ))
                                        .await;
                                    }
                                    continue 'request;
                                }
                            }
                            // No total to go by: asked once more, unless
                            // this answer brought nothing either.
                            None if brought => {
                                confirming = true;
                                continue 'request;
                            }
                            _ => {
                                self.fetched();
                                Part::Done
                            }
                        }
                    }
                    Ok(None) => {
                        self.fetched();
                        Part::Done
                    }
                    Err(e) if open_ended && attempt < self.retries => {
                        attempt += 1;
                        self.counters
                            .segments_retried
                            .fetch_add(1, Ordering::Relaxed);
                        tracing::debug!(
                            "hlssrc: {what}: {e} after {handed} bytes; asking for the rest, \
                             retry {attempt}"
                        );
                        tokio::time::sleep(full_jitter(
                            Duration::from_millis(200),
                            Duration::from_secs(2),
                            attempt,
                        ))
                        .await;
                        continue 'request;
                    }
                    Err(e) => Part::Failed(format!("{what}: {e}")),
                };
                let last = !matches!(part, Part::Data(_));
                if parts.send(part).is_err() || last {
                    return;
                }
                if left == Some(0) {
                    // All of the range: the rest of the answer, if there is
                    // any, is not this segment's and is not read.
                    self.fetched();
                    let _ = parts.send(Part::Done);
                    return;
                }
            }
        }
    }
}

/// The forwarding half of [`fetch()`].
pub(super) struct Forwarder {
    pub(super) downloads: mpsc::Receiver<Step>,
    pub(super) tx: mpsc::Sender<Item>,
    pub(super) counters: Arc<HlsCounters>,
    /// A live presentation skips what it cannot get; an on-demand one fails.
    pub(super) live: bool,
    /// The next segment forwarded is not continuous with the last one that
    /// was: something between them was skipped or cut short.
    pub(super) pending_discont: bool,
    /// The initialization segment the consumer was last sent.
    pub(super) sent_init: Option<MapKey>,
    /// Say where each segment ends ([`Item::Done`]). Only a source with two
    /// lanes needs to hear it — with one, the next segment's beginning says
    /// the same — and it costs a place in a channel counted in chunks.
    pub(super) ends: bool,
}

impl Forwarder {
    pub(super) async fn run(mut self) {
        if let Ok(end) = self.forward().await {
            let _ = self.tx.send(end).await;
        }
    }

    /// Forward downloads until there are no more. Returns the item that
    /// ends the stream.
    pub(super) async fn forward(&mut self) -> std::result::Result<Item, Gone> {
        loop {
            let download = match self.downloads.recv().await {
                Some(Step::Segment(download)) => download,
                Some(Step::End(end)) => return Ok(end),
                // The follower left without a word: it was dropped.
                None => return Err(Gone),
            };
            if let Err(reason) = self.segment(download).await? {
                // On demand a hole is a wrong file: stop and say so.
                if !self.live {
                    return Ok(Item::Failed(reason));
                }
                self.counters
                    .segments_skipped
                    .fetch_add(1, Ordering::Relaxed);
                self.pending_discont = true;
                let warning = format!("{reason} — skipped");
                tracing::warn!("hlssrc: {warning}");
                let message = MessageKind::Warning {
                    warning,
                    debug: None,
                };
                self.tx
                    .send(Item::Message(message))
                    .await
                    .map_err(|_| Gone)?;
            }
        }
    }

    /// Forward one segment as it arrives. The outer result is "the consumer
    /// is gone"; the inner one is the segment's own failure, as a reason.
    pub(super) async fn segment(
        &mut self,
        mut download: Download,
    ) -> std::result::Result<std::result::Result<(), String>, Gone> {
        let mut begun = false;
        loop {
            let part = download
                .parts
                .recv()
                .await
                .unwrap_or_else(|| Part::Failed("the download stopped".into()));
            // Announced with its first byte, not before: a segment that
            // never answers is skipped without a trace downstream.
            if !begun && !matches!(part, Part::Failed(_)) {
                begun = true;
                let discont = download.discont || std::mem::take(&mut self.pending_discont);
                if discont {
                    self.counters
                        .discontinuities
                        .fetch_add(1, Ordering::Relaxed);
                }
                let item = Item::Segment {
                    place: download.place,
                    discont,
                };
                self.tx.send(item).await.map_err(|_| Gone)?;
                // The initialization segment goes ahead of the first media
                // segment, of the first one after it changes, and of any
                // that does not continue the one before — a demuxer that
                // has just been told to forget what it was reading is told
                // again what it is reading (#348).
                if let Some((key, init)) = download.init.take()
                    && (discont || self.sent_init.as_ref() != Some(&key))
                {
                    self.tx.send(Item::Data(init)).await.map_err(|_| Gone)?;
                    self.sent_init = Some(key);
                }
            }
            match part {
                Part::Data(bytes) => {
                    let len = bytes.len() as u64;
                    self.tx.send(Item::Data(bytes)).await.map_err(|_| Gone)?;
                    let forwarded =
                        download.pending.forwarded.fetch_add(len, Ordering::Relaxed) + len;
                    let size = download.pending.expected.load(Ordering::Relaxed);
                    if size > 0 {
                        let fraction = forwarded as f64 / size as f64;
                        self.counters.handed_on(&download.place, fraction);
                    }
                }
                Part::Done => {
                    self.counters.handed_on(&download.place, 1.0);
                    self.counters.retired(&download.pending);
                    if self.ends {
                        self.tx.send(Item::Done).await.map_err(|_| Gone)?;
                    }
                    return Ok(Ok(()));
                }
                Part::Failed(reason) => {
                    self.counters.retired(&download.pending);
                    // A segment that never began was never announced, and
                    // has nothing to end.
                    if begun && self.ends {
                        self.tx.send(Item::Done).await.map_err(|_| Gone)?;
                    }
                    return Ok(Err(reason));
                }
            }
        }
    }
}

/// The playlist half of [`fetch()`].
pub(super) struct Follower {
    pub(super) loader: Loader,
    pub(super) config: HlsSrcConfig,
    pub(super) media_url: String,
    pub(super) playlist: MediaPlaylist,
    /// The next segment to start downloading — or to start the next part
    /// of, when playing parts.
    pub(super) next_sequence: u64,
    /// Playing parts (LL-HLS): the index of the next part of
    /// `next_sequence` to start. `None` plays whole segments.
    pub(super) part: Option<usize>,
    /// The last part started, by its resource and where in it: how the
    /// position is found again in the next playlist, where a hinted part
    /// may turn out to open the next segment rather than continue this one.
    pub(super) last_part: Option<PartKey>,
    /// The resource an open-ended preload hint is reading to its end
    /// (`BYTERANGE-START` and no length): its later parts arrive with it,
    /// and are not asked for again.
    pub(super) streaming: Option<String>,
    /// Nothing is started from the playlist in hand: the next one loaded
    /// says where the live edge is, and that is where reading begins
    /// ([`Start::LiveEdge`]).
    pub(super) to_edge: bool,
    /// The next segment started is not continuous with the last.
    pub(super) pending_discont: bool,
    pub(super) counters: Arc<HlsCounters>,
    /// The fetch task's generation, which its segments are counted under
    /// ([`HlsCounters::restart`]).
    pub(super) generation: u64,
    /// For bus messages; the media goes through `downloads`.
    pub(super) tx: mpsc::Sender<Item>,
    pub(super) downloads: mpsc::Sender<Step>,
    /// When the playlist in hand was loaded: reloads are timed from here,
    /// not from when its segments finished downloading.
    pub(super) loaded_at: Instant,
    /// Date ranges already posted, by `ID`, with what they said.
    pub(super) date_ranges: std::collections::HashMap<String, String>,
    /// Something to say on the bus before the first segment.
    pub(super) notice: Option<String>,
    /// How far any playlist so far has *listed*, hints aside
    /// ([`MediaPlaylist::listed_end_sequence`]).
    pub(super) listed: u64,
    /// The initialization segment last fetched: one request per map, not
    /// one per segment.
    pub(super) init: Option<(MapKey, Bytes)>,
    /// Which playlist of the presentation this is.
    pub(super) role: Role,
    /// Where its segments sit, counted from the first it started.
    pub(super) positions: Positions,
}

/// A part, as a playlist names it: its URI, and where in that resource
/// it starts.
pub(super) type PartKey = (String, Option<u64>);

fn part_key(part: &m3u8::PartialSegment) -> PartKey {
    (part.uri.clone(), part.byte_range.map(|range| range.offset))
}

/// What one download asks for: `range` of `uri`, named `what` in messages,
/// and whether it is a part (#608: `begin` took these as four of its
/// arguments, two of them `bool`s side by side).
struct Fetch<'a> {
    uri: &'a str,
    range: Option<m3u8::PartRange>,
    what: String,
    part: bool,
}

/// What the follower starts next.
pub(super) enum Unit {
    /// A whole segment.
    Segment(Segment),
    /// Part `index` of `segment`, which is listed or being written.
    Part { segment: Segment, index: usize },
}

impl Follower {
    /// What to start next from the playlist in hand, if anything. Call
    /// [`settle`](Self::settle) first.
    pub(super) fn peek(&self) -> Option<Unit> {
        let Some(index) = self.part else {
            return self
                .playlist
                .segment(self.next_sequence)
                .cloned()
                .map(Unit::Segment);
        };
        let segment = self.playlist.segment_or_in_progress(self.next_sequence)?;
        if index < segment.parts.len() {
            return Some(Unit::Part {
                segment: segment.clone(),
                index,
            });
        }
        // Listed whole and without parts — an origin lists them for the
        // newest segments only, and a follower that fell behind finds
        // none: it is taken whole, as without parts at all.
        let listed = self.playlist.segment(self.next_sequence).is_some();
        (listed && segment.parts.is_empty() && index == 0).then(|| Unit::Segment(segment.clone()))
    }

    /// Move past segments whose parts have all been started. A segment
    /// whose parts are no longer listed, part way through, is given up
    /// on: the rest of it cannot be asked for by part, and asking for it
    /// whole would send again what was sent.
    ///
    /// Playing whole segments with low latency asked for, a follower that
    /// has started every segment listed whole plays the one being written
    /// by its parts, from its first: whole segments up to the edge, parts
    /// at it, and no byte twice.
    pub(super) fn settle(&mut self) {
        if self.part.is_none()
            && self.config.low_latency
            && self.next_sequence == self.playlist.end_sequence()
            && self.playlist.in_progress.is_some()
        {
            self.part = Some(0);
        }
        while let Some(index) = self.part {
            let Some(segment) = self.playlist.segment_or_in_progress(self.next_sequence) else {
                return;
            };
            if let Some(part) = segment.parts.get(index) {
                if part.gap {
                    // Nothing to ask for (#347): the server has nothing for
                    // it, or its tag could not be read. What follows it does
                    // not continue what came before. `last_part` stays: a
                    // gap's key may not be unique, and found again it would
                    // put the position somewhere else.
                    tracing::debug!(
                        "hlssrc: part {index} of segment {} is a gap",
                        self.next_sequence
                    );
                    self.pending_discont = true;
                    self.part = Some(index + 1);
                    continue;
                }
                if part.byte_range.is_some() && self.streaming.as_deref() == Some(&part.uri) {
                    // On its way already, with the hinted part before it.
                    // Matched by the resource, not the segment: where every
                    // segment is a byte range of one growing file, the one
                    // open-ended answer reads on through the later
                    // segments too, and their parts asked for again would
                    // arrive twice. Its bytes then go down under the hinted
                    // segment's place, which only the buffer level and a
                    // second lane's alignment read.
                    self.last_part = Some(part_key(part));
                    self.part = Some(index + 1);
                    continue;
                }
                self.streaming = None;
                return;
            }
            let parts = segment.parts.len();
            // Being written: its next part is not listed yet. Listed whole
            // and without parts: taken whole, by `peek`.
            if self.playlist.segment(self.next_sequence).is_none() || (parts == 0 && index == 0) {
                return;
            }
            if parts == 0 {
                tracing::warn!(
                    "hlssrc: the parts of segment {} are no longer listed; the rest of it is \
                     skipped",
                    self.next_sequence
                );
                self.counters
                    .segments_skipped
                    .fetch_add(1, Ordering::Relaxed);
                self.pending_discont = true;
                self.last_part = None;
                self.streaming = None;
            }
            self.next_sequence += 1;
            self.part = Some(0);
        }
    }

    /// Take `unit` as started.
    fn advance(&mut self, unit: &Unit) {
        match unit {
            Unit::Segment(_) => {
                self.next_sequence += 1;
                if self.part.is_some() {
                    self.part = Some(0);
                }
                // Found again in the next playlist, it would put the
                // position back before this segment.
                self.last_part = None;
                self.streaming = None;
            }
            Unit::Part { segment, index } => {
                let part = &segment.parts[*index];
                self.part = Some(index + 1);
                self.last_part = Some(part_key(part));
                if part.byte_range.is_some_and(|range| range.length.is_none()) {
                    // It stands until the follower moves past the resource,
                    // even if the download fails: the parts it covers can
                    // only arrive in order through it, and a part asked for
                    // after it failed would be forwarded after the next
                    // segment's (`SegmentJob::run` resumes it instead).
                    self.streaming = Some(part.uri.clone());
                }
            }
        }
    }

    /// Find the part last started in the playlist in hand, and continue
    /// after it. A hinted part is listed in a later playlist where it
    /// really is: as the next part of the segment it was hinted in, or as
    /// the first of the next one. Not found, the position stands.
    fn relocate(&mut self) {
        let (Some(_), Some(key)) = (self.part, &self.last_part) else {
            return;
        };
        let found = self
            .playlist
            .segments
            .iter()
            .chain(self.playlist.in_progress.as_deref())
            .find_map(|segment| {
                let at = segment
                    .parts
                    .iter()
                    .position(|part| part_key(part) == *key)?;
                Some((segment.sequence, at + 1))
            });
        if let Some((sequence, next)) = found {
            self.next_sequence = sequence;
            self.part = Some(next);
        }
    }

    /// Join the playlist in hand at its live edge: by parts when playing
    /// them and it has them, `live_edge` segments back otherwise.
    fn join_live_edge(&mut self) -> u64 {
        self.last_part = None;
        self.streaming = None;
        if self.config.low_latency
            && let Some((sequence, part)) = self.playlist.part_edge()
        {
            self.part = Some(part);
            return sequence;
        }
        self.part = None;
        live_edge(&self.playlist, self.config.live_edge)
    }

    /// Where part `index` of `segment` sits: in its segment's place, a
    /// part's length on from the parts before it.
    pub(super) fn part_place(&mut self, segment: &Segment, index: usize) -> Place {
        let playlist = &self.playlist;
        let before: f64 = segment.parts[..index]
            .iter()
            .map(|p| p.duration.max(0.0))
            .sum();
        Place {
            timeline: playlist
                .discontinuity_sequence_of(segment.sequence)
                .unwrap_or(playlist.discontinuity_sequence),
            sequence: segment.sequence,
            count: self.positions.of(segment.sequence),
            date: segment
                .program_date_time
                .map(|date| date.saturating_add((before * 1e9) as u64)),
            // Parts are a live playlist's, whose time has no fixed top.
            at: None,
            duration: segment.parts[index].duration,
            part: true,
        }
    }

    /// Where `segment`, listed in the playlist in hand, sits.
    ///
    /// Counts it ([`Positions`]): call it once per segment started, in the
    /// order they are started — never to look ahead. ([`part_place`]
    /// calls it once per part, which answers the same count for the parts
    /// of one segment.)
    ///
    /// [`part_place`]: Self::part_place
    pub(super) fn place(&mut self, segment: &Segment) -> Place {
        let playlist = &self.playlist;
        Place {
            timeline: playlist
                .discontinuity_sequence_of(segment.sequence)
                .unwrap_or(playlist.discontinuity_sequence),
            sequence: segment.sequence,
            count: self.positions.of(segment.sequence),
            date: segment.program_date_time,
            // A live playlist's time is counted from a top that moves.
            at: if playlist.end_list {
                playlist.start_of(segment.sequence)
            } else {
                None
            },
            duration: segment.duration,
            part: false,
        }
    }

    pub(super) async fn run(mut self) {
        if let Ok(end) = self.follow().await {
            let _ = self.downloads.send(Step::End(end)).await;
        }
    }

    pub(super) async fn send(&self, item: Item) -> std::result::Result<(), Gone> {
        self.tx.send(item).await.map_err(|_| Gone)
    }

    pub(super) async fn warn(&self, message: String) -> std::result::Result<(), Gone> {
        tracing::warn!("hlssrc: {message}");
        self.send(Item::Message(MessageKind::Warning {
            warning: message,
            debug: None,
        }))
        .await
    }

    /// Start downloads until the presentation ends. Returns the item that
    /// ends it.
    pub(super) async fn follow(&mut self) -> std::result::Result<Item, Gone> {
        if let Some(notice) = self.notice.take() {
            self.warn(notice).await?;
        }
        if self.to_edge {
            // The playlist in hand is only good for its address.
            if let Some(end) = self.reload().await? {
                return Ok(end);
            }
        } else {
            self.announce_date_ranges().await?;
        }
        let downloads = self.downloads.clone();
        loop {
            // Everything the playlist lists that has not been started.
            self.settle();
            while let Some(unit) = self.peek() {
                // A place in the queue first, the request second: while the
                // queue is full, the segment after next is not asked for.
                let place = downloads.reserve().await.map_err(|_| Gone)?;
                // That wait is as long as the pipeline makes it — a paused
                // one makes it minutes. A live playlist read that long ago
                // lists segments the origin has since thrown away, and
                // asking for them one by one is a 404, two retries and a
                // warning each. Read it again first: if the window has moved
                // on, the reload says so once and takes up where it should.
                if self.is_stale() {
                    break;
                }
                self.advance(&unit);
                let download = match unit {
                    Unit::Segment(segment) => match self.init_for(&segment).await {
                        Ok(init) => self.start(&segment, init),
                        // Without it the segment is unreadable: it fails as a
                        // segment that could not be fetched does — skipped on
                        // a live stream, the end of an on-demand one.
                        Err(reason) => self.failed(&segment, reason),
                    },
                    Unit::Part { segment, index } => match self.init_for(&segment).await {
                        Ok(init) => self.start_part(&segment, index, init),
                        Err(reason) => {
                            let place = self.part_place(&segment, index);
                            let discont = index == 0 && segment.discontinuity;
                            self.failed_at(place, discont, reason)
                        }
                    },
                };
                place.send(Step::Segment(download));
                self.settle();
            }
            if self.playlist.end_list {
                self.counters.all_started(self.generation);
                return Ok(Item::End);
            }
            if let Some(end) = self.reload().await? {
                return Ok(end);
            }
        }
    }

    /// Whether to reload by asking for what comes next and having the
    /// server hold the request until it exists (`CAN-BLOCK-RELOAD`, LL-HLS)
    /// rather than on a timer. Only when playing low latency: a blocking
    /// request asks for the next part, which a client playing segments
    /// three back has no use for that soon.
    pub(super) fn blocking(&self) -> bool {
        self.config.low_latency
            && self.playlist.server_control.can_block_reload
            && !self.playlist.end_list
            && !self.to_edge
    }

    /// Whether the playlist in hand is too old to act on: a live one, read
    /// longer ago than everything it lists lasts — so that its oldest entry,
    /// at least, has been pushed out of the window since.
    pub(super) fn is_stale(&self) -> bool {
        if self.playlist.end_list {
            return false;
        }
        let window = span(self.playlist.duration());
        let floor = reload_delay(&self.playlist, self.config.reload_interval, true);
        self.loaded_at.elapsed() > window.max(floor)
    }

    /// The initialization segment `segment` is read with, fetched once and
    /// kept: `None` for MPEG-TS, which has none.
    pub(super) async fn init_for(
        &mut self,
        segment: &Segment,
    ) -> std::result::Result<Option<(MapKey, Bytes)>, String> {
        let Some(uri) = &segment.map_uri else {
            return Ok(None);
        };
        let url = join(&self.media_url, uri).map_err(|e| e.to_string())?;
        let key: MapKey = (url, segment.map_byte_range);
        if let Some((have, bytes)) = &self.init
            && *have == key
        {
            return Ok(Some((key, bytes.clone())));
        }

        let what = format!("initialization segment ({})", redact(&key.0));
        let mut attempt = 0;
        let bytes = loop {
            match self.fetch_init(&key).await {
                Ok(bytes) => break bytes,
                Err(e) if attempt < self.config.segment_retries => {
                    attempt += 1;
                    tracing::debug!("hlssrc: {what}: {e}, retry {attempt}");
                    tokio::time::sleep(full_jitter(
                        Duration::from_millis(200),
                        Duration::from_secs(2),
                        attempt,
                    ))
                    .await;
                }
                Err(e) => return Err(format!("{what}: {e}")),
            }
        };
        self.init = Some((key.clone(), bytes.clone()));
        Ok(Some((key, bytes)))
    }

    pub(super) async fn fetch_init(&self, (url, range): &MapKey) -> Result<Bytes> {
        let mut request = self.loader.get(url);
        if let Some((len, offset)) = range {
            let last = offset
                .checked_add(*len)
                .and_then(|end| end.checked_sub(1))
                .ok_or_else(|| Error::Element("its byte range names nothing".into()))?;
            request = request.header("Range", format!("bytes={offset}-{last}"));
        }
        // Anything but success is an error from `send` itself: an error
        // page never gets as far as being read for an init segment.
        let mut response = request.send().await?;
        // A 206 must be the range from where it was asked for, and say so
        // (`partial_start`, #753); sent ahead of the fragments, one that
        // starts elsewhere is not the init segment. The caller retries it.
        partial_start(
            response.status(),
            response.header("Content-Range"),
            range.map_or(0, |(_, offset)| offset),
        )?;

        // A range is a request, and a server — or a cache in front of one —
        // is free to answer with the whole resource instead (200, not 206).
        // Taken as it came, that would be a film's worth of fragments sent
        // ahead of every segment in the name of an init segment. So when
        // the answer is not the range, the range is cut out of it here; and
        // when it is, it is still no longer than was asked for.
        let (skip, want) = match range {
            Some((len, offset)) if response.status() != 206 => (*offset, Some(*len)),
            Some((len, _)) => (0, Some(*len)),
            None => (0, None),
        };
        let needed = want.map(|len| skip.saturating_add(len));
        if needed.is_some_and(|needed| needed > MAX_INIT_SEGMENT as u64) {
            return Err(Error::Element(format!(
                "its byte range was not honoured, and it lies beyond the first \
                 {MAX_INIT_SEGMENT} bytes"
            )));
        }
        let mut body = Vec::new();
        while let Some(chunk) = body_chunk(&mut response, self.config.timeout).await? {
            if body.len() + chunk.len() > MAX_INIT_SEGMENT {
                // Enough to cut the range from is enough; with no range, an
                // init segment this size is not one.
                if needed.is_some() {
                    body.extend_from_slice(&chunk);
                    break;
                }
                return Err(Error::Element(format!(
                    "it is larger than {MAX_INIT_SEGMENT} bytes"
                )));
            }
            body.extend_from_slice(&chunk);
            if needed.is_some_and(|needed| body.len() as u64 >= needed) {
                break;
            }
        }
        let Some(len) = want else {
            return Ok(Bytes::from(body));
        };
        let start = skip as usize;
        match body.get(start..).and_then(|rest| rest.get(..len as usize)) {
            Some(range) => Ok(Bytes::copy_from_slice(range)),
            None => Err(Error::Element(format!(
                "its byte range ({len} bytes at {}) runs past the {} the server sent",
                range.map_or(0, |(_, offset)| offset),
                body.len()
            ))),
        }
    }

    /// A download that has already failed, for `reason`.
    pub(super) fn failed(&mut self, segment: &Segment, reason: String) -> Download {
        let place = self.place(segment);
        self.failed_at(place, segment.discontinuity, reason)
    }

    /// A download at `place` that has already failed, for `reason`.
    fn failed_at(&mut self, place: Place, discont: bool, reason: String) -> Download {
        let (tx, parts) = mpsc::unbounded_channel();
        let _ = tx.send(Part::Failed(reason));
        let pending = self.counters.started(self.generation, place.duration);
        pending.done.store(true, Ordering::Release);
        Download {
            place,
            discont: discont || std::mem::take(&mut self.pending_discont),
            init: None,
            parts,
            pending,
            _task: None,
        }
    }

    pub(super) fn start(&mut self, segment: &Segment, init: Option<(MapKey, Bytes)>) -> Download {
        if segment.prefetch {
            self.counters
                .segments_prefetched
                .fetch_add(1, Ordering::Relaxed);
        }
        let place = self.place(segment);
        let range = segment.byte_range.map(|(length, offset)| m3u8::PartRange {
            offset,
            length: Some(length),
        });
        let fetch = Fetch {
            uri: &segment.uri,
            range,
            what: format!("segment {}", segment.sequence),
            part: false,
        };
        self.begin(fetch, place, segment.discontinuity, init)
    }

    /// Start part `index` of `segment`.
    pub(super) fn start_part(
        &mut self,
        segment: &Segment,
        index: usize,
        init: Option<(MapKey, Bytes)>,
    ) -> Download {
        self.counters.parts_started.fetch_add(1, Ordering::Relaxed);
        let place = self.part_place(segment, index);
        let part = &segment.parts[index];
        let fetch = Fetch {
            uri: &part.uri,
            range: part.byte_range,
            what: format!("part {} of segment {}", index, segment.sequence),
            part: true,
        };
        // The segment's discontinuity is before its first part.
        self.begin(fetch, place, index == 0 && segment.discontinuity, init)
    }

    /// Start `fetch` as the download at `place`.
    fn begin(
        &mut self,
        fetch: Fetch<'_>,
        place: Place,
        discont: bool,
        init: Option<(MapKey, Bytes)>,
    ) -> Download {
        let (tx, parts) = mpsc::unbounded_channel();
        let pending = self.counters.started(self.generation, place.duration);
        let task = match join(&self.media_url, fetch.uri) {
            Ok(url) => {
                let job = SegmentJob {
                    what: format!("{} ({})", fetch.what, redact(&url)),
                    loader: self.loader.clone(),
                    url,
                    byte_range: fetch.range,
                    retries: self.config.segment_retries,
                    timeout: self.config.timeout,
                    counters: self.counters.clone(),
                    pending: pending.clone(),
                    part: fetch.part,
                };
                Some(AbortOnDrop(tokio::spawn(job.run(tx))))
            }
            Err(e) => {
                let _ = tx.send(Part::Failed(e.to_string()));
                pending.done.store(true, Ordering::Release);
                None
            }
        };
        Download {
            place,
            discont: discont || std::mem::take(&mut self.pending_discont),
            init,
            parts,
            pending,
            _task: task,
        }
    }

    pub(super) async fn reload(&mut self) -> std::result::Result<Option<Item>, Gone> {
        /// Reloads in a row that may list less than was already played
        /// before that is believed.
        const STALE_LIMIT: u32 = 3;

        let forced = self.config.reload_interval;
        // Timed from when the load began, not from now: the playlist in
        // hand brought segments, and downloading them has already used some
        // of the wait. Counting from here instead adds a download time to
        // every cycle, and the source drifts back from the live edge until
        // a reload brings two segments at once.
        let mut due = if self.to_edge || self.blocking() {
            // Asked for now, and the playlist in hand times nothing — or
            // the server holds the request until there is something new.
            Instant::now()
        } else {
            self.loaded_at + reload_delay(&self.playlist, forced, true)
        };
        // The stream timeout counts time spent *here*, asking and being
        // told nothing new — not time since a segment last went by, which
        // a paused pipeline stretches without the origin having stopped.
        let waiting_since = Instant::now();
        let mut failures = 0u32;
        let mut stale = 0u32;
        loop {
            tokio::time::sleep(due.saturating_duration_since(Instant::now())).await;
            if let Some(limit) = self.config.stream_timeout
                && waiting_since.elapsed() >= limit
            {
                self.warn(format!(
                    "no new segment for {:?} — ending the stream",
                    waiting_since.elapsed()
                ))
                .await?;
                return Ok(Some(Item::End));
            }

            let began = Instant::now();
            // Where the playlist in hand ends, to tell whether the next one
            // moved on.
            let before = (
                self.playlist.listed_end_sequence(),
                self.playlist.next_part(),
            );
            let blocking = self.blocking();
            let loaded = if blocking {
                // The draft gives the server three target durations to
                // answer in; past that the request has failed.
                let hold =
                    span(3.0 * self.playlist.target_duration.max(0.5)) + Duration::from_secs(1);
                let url = match self.part {
                    Some(_) => {
                        let (msn, part) = self.playlist.next_part();
                        with_directives(&self.media_url, msn, Some(part))
                    }
                    None => {
                        with_directives(&self.media_url, self.playlist.listed_end_sequence(), None)
                    }
                };
                self.counters
                    .blocking_reloads
                    .fetch_add(1, Ordering::Relaxed);
                self.loader
                    .playlist_within(&url, self.config.timeout.max(hold))
                    .await
            } else {
                self.loader.playlist(&self.media_url).await
            };
            let playlist = match loaded {
                Ok((url, Playlist::Media(playlist))) => {
                    self.media_url = url;
                    playlist
                }
                Ok((_, Playlist::Master(_))) => {
                    return Ok(Some(Item::Failed(
                        "HLS: the media playlist turned into a master playlist".into(),
                    )));
                }
                Err(e) => {
                    failures += 1;
                    let wait = full_jitter(
                        Duration::from_millis(500),
                        Duration::from_secs(30),
                        failures,
                    )
                    .max(Duration::from_millis(100));
                    // A signed URL that has expired is refused, and no
                    // amount of retrying the same URL will change that: ask
                    // for a fresh one. The first time, at once, and it is
                    // tried at once. But a fresh address that is refused in
                    // its turn is no fresher than the last, and asking for
                    // another on every refusal would hammer the origin and
                    // whoever hands the addresses out as fast as the network
                    // goes — so from the second refusal on, the wait comes
                    // first.
                    let mut waited = false;
                    if e.refused && self.config.url_refresher.is_some() {
                        if failures > 1 {
                            tokio::time::sleep(wait).await;
                            waited = true;
                        }
                        if self.refresh().await? {
                            due = Instant::now();
                            continue;
                        }
                    }
                    if failures == 1 || failures.is_power_of_two() {
                        self.warn(format!("playlist reload failed ({failures}): {}", e.error))
                            .await?;
                    }
                    due = Instant::now() + if waited { Duration::ZERO } else { wait };
                    continue;
                }
            };
            failures = 0;
            self.loaded_at = began;
            self.counters.reloads.fetch_add(1, Ordering::Relaxed);
            if let Some(obstacle) = playlist.unsupported() {
                return Ok(Some(Item::Failed(format!(
                    "HLS: the playlist changed to something unplayable: {obstacle}"
                ))));
            }

            // "Less than has been played" has to mean less than has been
            // *listed*. With hints (#347), what has been started runs ahead
            // of the listing — and an origin stops hinting whenever it
            // likes: Twitch sends none during a stitched advertisement. A
            // playlist that merely has no hints ends before `next_sequence`
            // without having gone back at all; taken for a restart, the
            // window would be played again from its top.
            if std::mem::take(&mut self.to_edge) {
                // Asked to go to the edge of whatever this is: nothing in
                // it is "less than was played", and nothing was skipped.
                self.listed = playlist.listed_end_sequence();
                self.playlist = playlist;
                self.next_sequence = self.join_live_edge();
            } else if playlist.end_sequence() < self.next_sequence
                && playlist.listed_end_sequence() < self.listed
            {
                // It lists less than has already been played. Almost always
                // that is one cache serving a copy a moment older than the
                // last one's — not a stream that started over — and taking
                // it at its word would play the last few segments again.
                // Believed only once it has said so several times running.
                stale += 1;
                if stale < STALE_LIMIT {
                    due = self.loaded_at + reload_delay(&self.playlist, forced, false);
                    continue;
                }
                self.playlist = playlist;
                self.next_sequence = self.playlist.media_sequence;
                self.part = self.part.map(|_| 0);
                self.last_part = None;
                self.streaming = None;
                self.listed = self.playlist.listed_end_sequence();
                self.pending_discont = true;
                self.warn("the playlist's media sequence restarted".to_string())
                    .await?;
            } else {
                self.playlist = playlist;
                self.listed = self.listed.max(self.playlist.listed_end_sequence());
                self.relocate();
            }
            stale = 0;
            self.announce_date_ranges().await?;

            if self.next_sequence < self.playlist.media_sequence {
                // The window slid past where we were reading: those
                // segments are gone. Take up where the policy says.
                let (resume, at) = match self.config.rejoin {
                    HlsRejoin::Oldest => {
                        self.part = self.part.map(|_| 0);
                        self.last_part = None;
                        self.streaming = None;
                        (
                            self.playlist.media_sequence,
                            "the oldest segment still listed",
                        )
                    }
                    HlsRejoin::LiveEdge => (self.join_live_edge(), "the live edge"),
                };
                let lost = resume - self.next_sequence;
                self.counters
                    .segments_skipped
                    .fetch_add(lost, Ordering::Relaxed);
                self.next_sequence = resume;
                self.pending_discont = true;
                self.warn(format!(
                    "fell behind the live window: {lost} segment(s) skipped, resuming at {at}"
                ))
                .await?;
            }

            self.settle();
            let changed = self.peek().is_some();
            if changed || self.playlist.end_list {
                return Ok(None);
            }
            // A blocking reload that brought what it asked for, and nothing
            // to start — parts an open-ended hint is already reading — asks
            // for the next at once: the server holds it until it exists.
            // One that brought nothing waits, or a server that answers at
            // once would be asked as fast as it answers.
            let moved = (
                self.playlist.listed_end_sequence(),
                self.playlist.next_part(),
            ) != before;
            due = if blocking && moved {
                Instant::now()
            } else {
                self.loaded_at + reload_delay(&self.playlist, forced, false)
            };
        }
    }

    /// Ask for a fresh playlist URL. `Ok(true)` if there is now a new one
    /// to try.
    pub(super) async fn refresh(&mut self) -> std::result::Result<bool, Gone> {
        let Some(refresher) = self.config.url_refresher.clone() else {
            return Ok(false);
        };
        let fresh = match refresher().await {
            Ok(url) => url,
            Err(e) => {
                self.warn(format!("refreshing the playlist URL failed: {e}"))
                    .await?;
                return Ok(false);
            }
        };
        // The fresh URL stands in for the one the application gave. If that
        // was a master playlist, the variant has to be found in it again.
        let role = self.role;
        let resolved = match self.loader.playlist(&fresh).await {
            // A media playlist is the variant's; the rendition has no
            // other address to go to.
            Ok((url, Playlist::Media(_))) if role == Role::Variant => Ok(url),
            Ok((_, Playlist::Media(_))) => Err(Error::Element(
                "the refreshed URL is a media playlist, with no audio rendition in it".into(),
            )),
            Ok((url, Playlist::Master(master))) => {
                choose(&master, &self.config).and_then(|(chosen, _)| {
                    let variant = &master.variants[chosen];
                    let uri = match role {
                        Role::Variant => Some(variant.uri.as_str()),
                        Role::Audio => audio_rendition(&master, variant, &self.config.audio)
                            .0
                            .and_then(|r| r.uri.as_deref()),
                    };
                    let uri = uri.ok_or_else(|| {
                        Error::Element(
                            "the refreshed master playlist has no audio rendition for the \
                             variant"
                                .into(),
                        )
                    })?;
                    join(&url, uri)
                })
            }
            Err(e) => Err(e.error),
        };
        match resolved {
            Ok(url) => {
                tracing::info!("hlssrc: playlist URL refreshed");
                self.media_url = url;
                Ok(true)
            }
            Err(e) => {
                self.warn(format!("the refreshed playlist URL does not work: {e}"))
                    .await?;
                Ok(false)
            }
        }
    }

    /// Post the playlist's date ranges that have not been posted — or that
    /// say something new: a range is repeated under its `ID` as attributes
    /// are added to it (an end date, once the break is over). What one
    /// means — an ad break, a programme boundary — is the application's to
    /// say.
    pub(super) async fn announce_date_ranges(&mut self) -> std::result::Result<(), Gone> {
        let mut current = std::collections::HashMap::new();
        for range in &self.playlist.date_ranges {
            let said: String = range.iter().map(|(k, v)| format!("{k}={v};")).collect();
            let id = range
                .iter()
                .find(|(key, _)| key == "ID")
                .map_or_else(|| said.clone(), |(_, id)| id.clone());
            if self.date_ranges.get(&id) != Some(&said) {
                let mut list = TagList::new();
                for (key, value) in range {
                    list.set(
                        format!("hls-daterange/{key}"),
                        TagValue::String(value.clone()),
                    );
                }
                self.send(Item::Message(MessageKind::Tag { tags: list }))
                    .await?;
            }
            current.insert(id, said);
        }
        // Only what the playlist still lists is remembered, so this cannot
        // grow with the length of the stream.
        self.date_ranges = current;
        Ok(())
    }
}

/// The next piece of a segment's body; `None` at its end. A body that goes
/// quiet for `limit` is an error.
pub(super) async fn body_chunk(
    response: &mut HttpResponse,
    limit: Duration,
) -> Result<Option<Bytes>> {
    match response.chunk_within(limit).await? {
        Some(BodyChunk::Data(bytes)) => Ok(Some(bytes)),
        Some(BodyChunk::End) => Ok(None),
        None => Err(Error::Element(format!("sent nothing for {limit:?}"))),
    }
}
