//! A transform hands on everything it made (#465).
//!
//! These elements were written when a transform could answer one buffer per
//! call. Some kept the rest in a queue and paid it out against later inputs
//! — dropping an input each time, or never emptying — and some held a tail
//! that only an inherent `flush` nobody called would give up. Each is run
//! in a pipeline here and what reaches the sink is counted: the trait is
//! what the executor calls, so the trait is what has to be right.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::element::{ConsumeContext, ProduceContext, ProduceResult, Sink, Source, Transform};
use parallax::elements::{
    Batch, BufferConcat, BufferJoin, BufferSplit, Chunk, Debounce, FlatMap, Unbatch,
};
use parallax::error::Result;
use parallax::memory::SharedArena;
use parallax::metadata::Metadata;
use parallax::pipeline::Pipeline;

/// Hands out the given payloads, one buffer each, then ends.
struct Feed {
    arena: SharedArena,
    payloads: std::vec::IntoIter<Vec<u8>>,
    sequence: u64,
    /// The metadata of the buffer with this sequence number.
    stamp: fn(u64) -> Metadata,
}

impl Feed {
    fn new(payloads: &[&[u8]]) -> Self {
        Self {
            arena: SharedArena::new(256, 64).unwrap(),
            payloads: payloads
                .iter()
                .map(|p| p.to_vec())
                .collect::<Vec<_>>()
                .into_iter(),
            sequence: 0,
            stamp: Metadata::from_sequence,
        }
    }
}

impl Source for Feed {
    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        let Some(payload) = self.payloads.next() else {
            return Ok(ProduceResult::Eos);
        };
        self.arena.reclaim();
        let mut slot = self.arena.acquire().expect("the feed's arena has a slot");
        slot.data_mut()[..payload.len()].copy_from_slice(&payload);
        let metadata = (self.stamp)(self.sequence);
        self.sequence += 1;
        Ok(ProduceResult::OwnBuffer(Buffer::new(
            MemoryHandle::with_len(slot, payload.len()),
            metadata,
        )))
    }
}

struct Collect(Arc<Mutex<Vec<Vec<u8>>>>);

impl Sink for Collect {
    fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
        self.0
            .lock()
            .unwrap()
            .push(ctx.buffer().as_bytes().to_vec());
        Ok(())
    }
}

/// What comes out of `feed ! transform ! sink`.
async fn through<T: Transform + Send + 'static>(payloads: &[&[u8]], transform: T) -> Vec<Vec<u8>> {
    through_from(Feed::new(payloads), transform).await
}

async fn through_from<T: Transform + Send + 'static>(feed: Feed, transform: T) -> Vec<Vec<u8>> {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("feed", feed);
    let mid = pipeline.add_transform("transform", transform);
    let sink = pipeline.add_sink("sink", Collect(seen.clone()));
    pipeline.link(src, mid).unwrap();
    pipeline.link(mid, sink).unwrap();
    tokio::time::timeout(Duration::from_secs(10), pipeline.run())
        .await
        .expect("the pipeline ends")
        .unwrap();
    let seen = seen.lock().unwrap();
    seen.clone()
}

fn bytes(chunks: &[&[u8]]) -> Vec<Vec<u8>> {
    chunks.iter().map(|c| c.to_vec()).collect()
}

/// Every chunk of an input, and the short one left at the end. It used to
/// hand on the first chunk of each input and nothing else.
#[tokio::test]
async fn chunk_hands_on_every_chunk_and_the_remainder() {
    let out = through(&[b"abcdefg", b"hij"], Chunk::new(2)).await;
    assert_eq!(out, bytes(&[b"ab", b"cd", b"ef", b"gh", b"ij"]));

    let out = through(&[b"abcde"], Chunk::new(2)).await;
    assert_eq!(
        out,
        bytes(&[b"ab", b"cd", b"e"]),
        "the remainder leaves at the end"
    );
}

/// Every output of every input. While outputs of one input waited, the next
/// input was dropped unread.
#[tokio::test]
async fn flatmap_hands_on_every_output_of_every_input() {
    let twice = FlatMap::new(|data: &[u8]| vec![data.to_vec(), data.to_vec()]);
    let out = through(&[b"a", b"b", b"c"], twice).await;
    assert_eq!(out, bytes(&[b"a", b"a", b"b", b"b", b"c", b"c"]));
}

/// Every piece of every input. One piece left per input, so a buffer cut in
/// three left two behind for good.
#[tokio::test]
async fn unbatch_hands_on_every_piece() {
    let out = through(&[b"abcdef", b"gh"], Unbatch::new(2)).await;
    assert_eq!(out, bytes(&[b"ab", b"cd", b"ef", b"gh"]));
}

/// Every part of every input; the input after a split one is read, not
/// spent on fetching a waiting part.
#[tokio::test]
async fn buffersplit_hands_on_every_part_and_reads_every_input() {
    let out = through(&[b"a,b,c", b"d,e"], BufferSplit::new(",")).await;
    assert_eq!(out, bytes(&[b"a", b"b", b"c", b"d", b"e"]));

    // An empty part — two delimiters in a row, or one at the end — is not a
    // buffer, as before.
    let out = through(&[b"a,,b,", b",c"], BufferSplit::new(",")).await;
    assert_eq!(out, bytes(&[b"a", b"b", b"c"]));
}

/// The buffers that never filled a batch leave as a short one at the end.
#[tokio::test]
async fn batch_gives_up_its_last_short_batch() {
    let out = through(&[b"a", b"b", b"c", b"d", b"e"], Batch::by_count(2)).await;
    assert_eq!(out, bytes(&[b"ab", b"cd", b"e"]));
}

/// What was still waiting to be joined is joined at the end.
#[tokio::test]
async fn bufferjoin_gives_up_what_it_holds() {
    let out = through(&[b"a", b"b", b"c"], BufferJoin::new(",").with_count(2)).await;
    assert_eq!(out, bytes(&[b"a,b", b"c"]));

    let out = through(&[b"a", b"b", b"c"], BufferJoin::new(",")).await;
    assert_eq!(
        out,
        bytes(&[b"a,b,c"]),
        "with no count, everything at the end"
    );
}

/// What was still waiting to be concatenated leaves at the end.
#[tokio::test]
async fn bufferconcat_gives_up_what_it_holds() {
    let out = through(&[b"a", b"b", b"c"], BufferConcat::new().with_max_count(2)).await;
    assert_eq!(out, bytes(&[b"ab", b"c"]));
}

/// The buffer held for its quiet period leaves when the stream ends:
/// nothing can supersede it any more.
#[tokio::test]
async fn debounce_gives_up_the_buffer_it_holds() {
    let out = through(
        &[b"a", b"b", b"c"],
        Debounce::new(Duration::from_secs(3600)),
    )
    .await;
    assert_eq!(out, bytes(&[b"c"]));
}

/// The packets still held back when the stream ends leave in sequence order.
/// Packets arrive here as 0 1 3 2 5 4 6 7; all eight reach the sink, sorted.
#[cfg(feature = "rtp")]
#[tokio::test]
async fn rtpjitterbuffer_gives_back_every_packet_in_order() {
    use parallax::elements::RtpJitterBuffer;
    use parallax::metadata::RtpMeta;

    const ORDER: [u8; 8] = [0, 1, 3, 2, 5, 4, 6, 7];
    let payloads: Vec<&[u8]> = ORDER.iter().map(std::slice::from_ref).collect();
    let mut feed = Feed::new(&payloads);
    feed.stamp = |n| {
        let seq = u16::from(ORDER[n as usize]);
        Metadata::new().with_rtp(RtpMeta {
            seq,
            ts: u32::from(seq) * 3000,
            ssrc: 0x1234_5678,
            pt: 96,
            marker: false,
        })
    };

    let out = through_from(feed, RtpJitterBuffer::new()).await;
    let expected: Vec<Vec<u8>> = (0..8u8).map(|n| vec![n]).collect();
    assert_eq!(out, expected);
}
