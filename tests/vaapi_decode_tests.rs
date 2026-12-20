//! VA-API hardware decode integration tests (#193).
//!
//! Every test here green-skips where there is no hardware: the reference
//! device is one machine, CI's runner has no GPU, and which codecs a driver
//! offers depends on the *package* as much as the silicon (a patent-free
//! build such as Fedora's `libva-intel-media-driver` omits H.264 and HEVC on
//! a chip that has the engines).

#![cfg(all(feature = "vaapi", feature = "mkv-demux"))]

use parallax::buffer::Buffer;
use parallax::element::{Demuxer, DemuxerProduce, Output, Transform};
use parallax::elements::VaapiDecoder;
use parallax::elements::demux::MkvDemux;
use parallax::format::PixelFormat;
use parallax::memory::{MemoryType, OutputBudget};
use std::collections::VecDeque;
use std::io::Cursor;

const VP9_OPUS_WEBM: &[u8] = include_bytes!("fixtures/tiny_vp9_opus.webm");
/// Ten frames of one flat colour, 10-bit 4:2:0 lossless (VP9 Profile 2),
/// 64x64 like `VP9_OPUS_WEBM` (`fixtures/make_vp9_10bit.sh`).
const VP9_10BIT_WEBM: &[u8] = include_bytes!("fixtures/tiny_vp9_10bit.webm");
/// Three 196x118 frames of a pattern, 10-bit lossless: every sample is
/// [`pattern`]'s, so the decode can be checked without a second decoder.
const VP9_10BIT_PATTERN_WEBM: &[u8] = include_bytes!("fixtures/tiny_vp9_10bit_pattern.webm");
#[cfg(feature = "h264")]
const H264_AAC_MKV: &[u8] = include_bytes!("fixtures/tiny_h264_aac.mkv");
/// Twenty 64x64 frames of H.264 with B-frames and an IDR every fifth frame
/// (`fixtures/make_h264_gop5_bframes.sh`): the decoder holds frames back for
/// reorder and gives up those still waiting at each IDR, together.
const H264_GOP5_BFRAMES_MKV: &[u8] = include_bytes!("fixtures/tiny_h264_gop5_bframes.mkv");
#[cfg(feature = "vpx")]
const VP8_VORBIS_WEBM: &[u8] = include_bytes!("fixtures/tiny_vp8_vorbis.webm");
#[cfg(feature = "mp4-demux")]
const HEVC_MKV: &[u8] = include_bytes!("fixtures/tiny_hevc.mkv");
#[cfg(feature = "mp4-demux")]
const HEVC_MP4: &[u8] = include_bytes!("fixtures/tiny_hevc.mp4");

/// One decoded frame, as the pipeline would see it.
struct Frame {
    pts_ms: u64,
    dims: (u32, u32),
    format: PixelFormat,
    bytes: Vec<u8>,
}

/// Drive a decoder over the whole fixture, including the EOS drain.
///
/// Every buffer of each call's output is taken: a decoder may hand over
/// several frames for one access unit (VA-API does after a stall, #664), and
/// whatever it still holds at the end comes out of `flush`, all at once.
fn drive(dec: impl Transform, webm: &[u8]) -> Vec<Frame> {
    drive_all(dec, &[webm])
}

/// [`drive`] over several files fed to one decoder back to back, as one
/// stream whose format changes at each file's first keyframe.
fn drive_all(mut dec: impl Transform, files: &[&[u8]]) -> Vec<Frame> {
    let mut frames = Vec::new();
    let push = |out: Buffer, frames: &mut Vec<Frame>| {
        let (w, h) = out.metadata().video_dims().unwrap();
        let format = out.metadata().video_pixel_format().unwrap();
        frames.push(Frame {
            pts_ms: out.metadata().pts.nanos() / 1_000_000,
            dims: (w, h),
            format,
            bytes: out.as_bytes().to_vec(),
        });
    };
    for webm in files {
        let mut demux = MkvDemux::new(Cursor::new(webm.to_vec()))
            .expect("fixture parses")
            .video_only();
        loop {
            match demux.produce().expect("demux") {
                DemuxerProduce::Routed(routed) => {
                    for (_, buf) in routed {
                        for out in dec.transform(buf).expect("decode") {
                            push(out, &mut frames);
                        }
                    }
                }
                DemuxerProduce::Eos => break,
                other => panic!("unexpected {other:?}"),
            }
        }
    }
    for out in dec.flush().expect("flush") {
        push(out, &mut frames);
    }
    frames
}

/// Skip-or-decoder: the constructor's `Err` is the documented "use software
/// instead" answer, not a failure.
fn vp9_hw() -> Option<VaapiDecoder> {
    match VaapiDecoder::vp9() {
        Ok(dec) => Some(dec),
        Err(e) => {
            eprintln!("skipping: no VA-API VP9 decoder here — {e}");
            None
        }
    }
}

/// [`vp9_hw`] for H.264, which a patent-free driver build leaves out.
fn h264_hw() -> Option<VaapiDecoder> {
    match VaapiDecoder::h264() {
        Ok(dec) => Some(dec),
        Err(e) => {
            eprintln!("skipping: no VA-API H.264 decoder here — {e}");
            None
        }
    }
}

/// A VA-API VP9 decoder that decodes 10 bits (Profile 2), or a skip: many
/// GPUs decode VP9 Profile 0 alone.
fn vp9_ten_bit_hw() -> Option<VaapiDecoder> {
    let dec = vp9_hw()?;
    if !dec.decodes_bit_depth(10) {
        eprintln!("skipping: this GPU decodes VP9 Profile 0 but not Profile 2");
        return None;
    }
    Some(dec)
}

#[test]
fn vp9_decodes_the_whole_fixture_on_hardware() {
    let Some(dec) = vp9_hw() else { return };
    let frames = drive(dec, VP9_OPUS_WEBM);

    assert_eq!(frames.len(), 10, "all 10 frames decoded");
    for f in &frames {
        assert_eq!(f.dims, (64, 64), "geometry travels in metadata");
        assert_eq!(f.bytes.len(), 64 * 64 * 3 / 2, "packed NV12 payload");
    }
    let pts: Vec<u64> = frames.iter().map(|f| f.pts_ms).collect();
    assert!(
        pts.windows(2).all(|w| w[0] < w[1]),
        "monotonic PTS: {pts:?}"
    );
    assert_eq!(pts[0], 0);
}

/// Decoders built, run and dropped on several threads at once, with the
/// availability probe between them, all decode the whole fixture (#733).
///
/// Every decoder, and every `vaapi_available()`, used to open a VA display
/// of its own, and the last user of each terminated it. One thread's
/// `vaTerminate` then ran while another was inside `vaCreateConfig`, and
/// iHD took the process down: now and then under `cargo test`, which runs
/// this file's tests on parallel threads of one process, and in nearly half
/// the runs once this test was added. This is that interleaving, many times
/// over; the process now has one display, which nothing terminates.
#[test]
fn decoders_built_and_dropped_in_parallel() {
    const THREADS: usize = 8;
    const ROUNDS: usize = 16;
    if vp9_hw().is_none() {
        return;
    }
    std::thread::scope(|s| {
        for _ in 0..THREADS {
            s.spawn(|| {
                for _ in 0..ROUNDS {
                    assert!(parallax::gpu::vaapi_available());
                    let dec = VaapiDecoder::vp9().expect("VP9 opened here a moment ago");
                    assert_eq!(drive(dec, VP9_OPUS_WEBM).len(), 10, "all 10 frames");
                }
            });
        }
    });
}

/// What [`hold_newest`] saw.
struct Held {
    /// Frames that came out.
    emitted: usize,
    /// The most frames one call handed over.
    most_at_once: usize,
    /// The pool the decoder reserved at the stream's first keyframe.
    sized: usize,
    /// What ended the run early, if anything did.
    error: Option<parallax::Error>,
    /// Frames whose pixels changed while the consumer held them: a surface
    /// the pool decoded into again, or one a growth rebuilt (review 1110).
    overwritten: usize,
}

/// A frame's pixels, to tell whether they changed while it was held.
fn digest(frame: &Buffer) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    frame.as_bytes().hash(&mut hasher);
    hasher.finish()
}

/// Keep the newest `keep` of `held` after taking every buffer of `out`
/// (#696: a frame left in an `Output` of several is a frame lost); how many
/// `out` held. A frame let go is checked first: its pixels must be the ones
/// it came out with.
fn keep_newest(
    held: &mut VecDeque<(Buffer, u64)>,
    keep: usize,
    out: Output,
    overwritten: &mut usize,
) -> usize {
    let mut taken = 0;
    for frame in out {
        taken += 1;
        let came_out_as = digest(&frame);
        held.push_back((frame, came_out_as));
        if held.len() > keep
            && let Some((oldest, came_out_as)) = held.pop_front()
            && digest(&oldest) != came_out_as
        {
            *overwritten += 1;
        }
    }
    taken
}

/// Decode the VP9 fixture `passes` times over, on a dma-buf link with
/// `budget`, into a consumer that keeps the newest `keep(sized)` frames —
/// `sized` being the pool the decoder reserved at the first keyframe — and
/// then flush.
fn hold_newest(
    dec: &mut VaapiDecoder,
    budget: OutputBudget,
    passes: usize,
    keep: impl Fn(usize) -> usize,
) -> Held {
    dec.set_negotiated_memory(MemoryType::DmaBuf);
    dec.set_output_budget(budget);
    let mut held = VecDeque::new();
    let mut run = Held {
        emitted: 0,
        most_at_once: 0,
        sized: 0,
        error: None,
        overwritten: 0,
    };
    for _ in 0..passes {
        let mut demux = MkvDemux::new(Cursor::new(VP9_OPUS_WEBM.to_vec()))
            .expect("fixture parses")
            .video_only();
        loop {
            match demux.produce().expect("demux") {
                DemuxerProduce::Routed(routed) => {
                    for (_, buf) in routed {
                        let out = match dec.transform(buf) {
                            Ok(out) => out,
                            Err(e) => {
                                run.error = Some(e);
                                return run;
                            }
                        };
                        if run.sized == 0 {
                            run.sized = dec.pool_size();
                        }
                        let taken =
                            keep_newest(&mut held, keep(run.sized), out, &mut run.overwritten);
                        run.emitted += taken;
                        run.most_at_once = run.most_at_once.max(taken);
                    }
                }
                DemuxerProduce::Eos => break,
                other => panic!("unexpected {other:?}"),
            }
        }
    }
    match dec.flush() {
        Ok(out) => {
            run.emitted += keep_newest(&mut held, keep(run.sized), out, &mut run.overwritten);
        }
        Err(e) => run.error = Some(e),
    }
    run.overwritten += held
        .iter()
        .filter(|(frame, came_out_as)| digest(frame) != *came_out_as)
        .count();
    run
}

/// On a dma-buf link the decoded surfaces travel, and the pool follows the
/// executor's budget (#575). It held the references plus six whatever the
/// graph could hold, so a link of 16 ran it dry: the decoder stalled with
/// frames to emit and nowhere to put them, its input queue filled, and the
/// run ended with "the frame pool … is too small".
#[test]
fn travelling_frames_are_reserved_by_the_budget() {
    let Some(mut dec) = vp9_hw() else { return };
    let budget = OutputBudget::new(16, 3);
    // What a full link and its margin hold: the newest `budget.slots()`.
    let run = hold_newest(&mut dec, budget, 3, |_| budget.slots());

    assert!(
        run.error.is_none(),
        "a frame pool as deep as the graph: {:?}",
        run.error
    );
    assert_eq!(run.emitted, 30, "every frame of three passes");
    // The budget sized it. A dry pool now grows (#664), which would hide a
    // pool sized short of the graph again, so this says it never had to.
    assert_eq!(dec.pool_size(), run.sized, "the pool did not have to grow");
}

/// The budget is a floor, not a guarantee (#664): a consumer that keeps more
/// decoded frames than it declares runs the pool dry. The decoder cannot
/// decline its input, so its queue filled and the run ended with "the frame
/// pool … is too small". The pool grows past the budget instead, up to
/// twice what the budget sized.
#[test]
fn a_consumer_holding_more_than_it_declares_grows_the_pool() {
    let Some(mut dec) = vp9_hw() else { return };
    // The smallest budget: the pool is the references plus six. The consumer
    // keeps six more frames than that whole pool, which leaves the
    // references room under twice it.
    let run = hold_newest(&mut dec, OutputBudget::new(1, 1), 3, |sized| sized + 6);

    assert!(
        run.error.is_none(),
        "a dry pool grows rather than ending the run: {:?}",
        run.error
    );
    assert_eq!(run.emitted, 30, "every frame of three passes");
    // The frames held while the pool grew are the ones it grew around:
    // growing adds surfaces and leaves those alone (review 1110).
    assert_eq!(
        run.overwritten, 0,
        "a frame changed while downstream held it"
    );
    let grown = dec.pool_size();
    assert!(
        grown > run.sized && grown <= 2 * run.sized,
        "the pool grew from {} to {grown}, at most twice",
        run.sized
    );
    // The access units queued while the pool was dry decode together once
    // it grows, and their frames leave together: handed over one a call,
    // they stayed in the decoder that many frames late, holding surfaces.
    assert!(
        run.most_at_once > 1,
        "the frames decoded after the stall left one a call"
    );
}

/// The growth has a cap (#664): a consumer that never lets a frame go must
/// not grow the pool until memory runs out. At twice what the budget sized,
/// the run ends, and the error names the cause.
#[test]
fn a_consumer_that_never_lets_go_ends_the_run_at_the_cap() {
    let Some(mut dec) = vp9_hw() else { return };
    let run = hold_newest(&mut dec, OutputBudget::new(1, 1), 6, |_| usize::MAX);

    let error = run
        .error
        .expect("a pool that may not grow without bound ends the run");
    assert!(
        error.to_string().contains("retained_buffers"),
        "the error says a consumer keeps more than it declares: {error}"
    );
    assert_eq!(
        dec.pool_size(),
        2 * run.sized,
        "the pool grew to its cap and no further"
    );
    assert!(run.emitted < 60, "{} frames came out of 60", run.emitted);
}

/// A queue that filled while the consumer held every frame resumes once it
/// lets go (#664). The decoder is offered its queue again before a full one
/// is judged; it was judged first, so the call after the consumer let go
/// ended the run with "the frame pool … is too small", every frame of the
/// pool free.
#[test]
fn a_full_queue_resumes_once_the_consumer_lets_go() {
    // The decoder queues this many access units before it calls the queue
    // full (`MAX_PENDING_INPUT`).
    const QUEUE: usize = 8;
    let Some(mut dec) = vp9_hw() else { return };
    dec.set_negotiated_memory(MemoryType::DmaBuf);
    dec.set_output_budget(OutputBudget::new(1, 1));
    let mut held = Vec::new();
    let (mut emitted, mut empty_calls, mut sized, mut let_go) = (0, 0, 0, false);
    for _ in 0..4 {
        let mut demux = MkvDemux::new(Cursor::new(VP9_OPUS_WEBM.to_vec()))
            .expect("fixture parses")
            .video_only();
        loop {
            match demux.produce().expect("demux") {
                DemuxerProduce::Routed(routed) => {
                    for (_, buf) in routed {
                        let out = dec
                            .transform(buf)
                            .expect("a queue the decoder can drain does not end the run");
                        if sized == 0 {
                            sized = dec.pool_size();
                        }
                        empty_calls = if out.is_empty() { empty_calls + 1 } else { 0 };
                        emitted += out.len();
                        // Every frame is held until the pool has run dry and
                        // the queue has filled behind it; then all of them go,
                        // and every frame after is let go at once.
                        if !let_go {
                            held.extend(out);
                        }
                        if !let_go && empty_calls == QUEUE {
                            held.clear();
                            let_go = true;
                        }
                    }
                }
                DemuxerProduce::Eos => break,
                other => panic!("unexpected {other:?}"),
            }
        }
    }
    emitted += dec.flush().expect("flush").len();

    assert!(let_go, "the pool ran dry and the queue filled behind it");
    assert_eq!(emitted, 40, "every frame of four passes");
    assert_eq!(dec.pool_size(), sized, "the pool did not have to grow");
}

/// Access units queued behind a dry pool at the end of the stream reach the
/// decoder before its drain (#728). The flush offered them once, found the
/// pool still dry, and ended: in a flush nothing lets a frame go, since the
/// drain keeps every frame it hands over until it returns, so the queue never
/// moved and its frames were lost without a word. Fewer units than fill the
/// queue never made the pool grow mid-stream either. The flush grows a dry
/// pool of travelling frames as a full queue does, to the same cap.
#[test]
fn units_queued_behind_a_dry_pool_are_decoded_by_the_flush() {
    // Fewer than the decoder queues before it calls the queue full
    // (`MAX_PENDING_INPUT`, 8), so nothing grows the pool mid-stream.
    const QUEUED: usize = 3;
    let Some(mut dec) = vp9_hw() else { return };
    dec.set_negotiated_memory(MemoryType::DmaBuf);
    dec.set_output_budget(OutputBudget::new(1, 1));
    // Every frame is held, through the flush too, as a link still holds the
    // frames in it when the end of the stream arrives.
    let mut held = Vec::new();
    let (mut fed, mut empty_calls, mut sized) = (0, 0, 0);
    'feed: for _ in 0..4 {
        let mut demux = MkvDemux::new(Cursor::new(VP9_OPUS_WEBM.to_vec()))
            .expect("fixture parses")
            .video_only();
        loop {
            match demux.produce().expect("demux") {
                DemuxerProduce::Routed(routed) => {
                    for (_, buf) in routed {
                        let out = dec
                            .transform(buf)
                            .expect("a queue short of its bound is a stall, not an error");
                        fed += 1;
                        if sized == 0 {
                            sized = dec.pool_size();
                        }
                        empty_calls = if out.is_empty() { empty_calls + 1 } else { 0 };
                        held.extend(out);
                        // VP9 hands each frame over with its own access unit,
                        // so a call that hands over nothing queued its unit.
                        if empty_calls == QUEUED {
                            break 'feed;
                        }
                    }
                }
                DemuxerProduce::Eos => break,
                other => panic!("unexpected {other:?}"),
            }
        }
    }
    assert_eq!(
        empty_calls, QUEUED,
        "the pool ran dry and units queued behind it"
    );

    let flushed = dec.flush().expect("flush");
    assert_eq!(
        held.len() + flushed.len(),
        fed,
        "every access unit fed came out as a frame"
    );
    let grown = dec.pool_size();
    assert!(
        grown > sized && grown <= 2 * sized,
        "the pool grew from {sized} to {grown}, at most twice"
    );
}

/// Decode `file` on a link that takes the readback copy, its arena sized by
/// `budget` (the floor without one), into a consumer that keeps the newest
/// `keep` frames, and flush while it still holds them, as a link still holds
/// the frames in it when the end of the stream arrives (#731). The PTS of
/// every frame that came out, in milliseconds and in order, and the most
/// frames one call handed over.
fn read_back(
    dec: &mut VaapiDecoder,
    budget: Option<OutputBudget>,
    keep: usize,
    file: &[u8],
) -> (Vec<u64>, usize) {
    dec.set_negotiated_memory(MemoryType::Cpu);
    if let Some(budget) = budget {
        dec.set_output_budget(budget);
    }
    let mut held = VecDeque::new();
    let (mut pts, mut most_at_once) = (Vec::new(), 0);
    let mut demux = MkvDemux::new(Cursor::new(file.to_vec()))
        .expect("fixture parses")
        .video_only();
    loop {
        match demux.produce().expect("demux") {
            DemuxerProduce::Routed(routed) => {
                for (_, buf) in routed {
                    let out = dec.transform(buf).expect("decode");
                    most_at_once = most_at_once.max(out.len());
                    for frame in out {
                        pts.push(frame.metadata().pts.nanos() / 1_000_000);
                        held.push_back(frame);
                        if held.len() > keep {
                            held.pop_front();
                        }
                    }
                }
            }
            DemuxerProduce::Eos => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    for frame in dec.flush().expect("flush") {
        pts.push(frame.metadata().pts.nanos() / 1_000_000);
    }
    drop(held);
    (pts, most_at_once)
}

/// A frame that finds no readback slot waits for the next call (#664,
/// review). The decoder hands over every frame it has finished, and an
/// H.264 decoder finishes several at an IDR, which gives up the frames
/// waiting for reorder: VA-API's holds back a whole group of pictures, five
/// frames here. With one slot free, each call let one frame leave and
/// dropped the next, and nothing recorded it, since the executor saw no
/// `PoolExhausted` to shed: four frames of twenty were lost. Handed over one
/// a call, as before #664, the rest waited in the decoder; they wait there
/// again now.
#[test]
fn a_burst_larger_than_the_free_readback_slots_loses_no_frame() {
    let every_frame: Vec<u64> = (0..20).map(|n| n * 100).collect();
    {
        let Some(mut dec) = h264_hw() else { return };
        // With room for everything, the frames an IDR gives up leave together.
        let (pts, most_at_once) = read_back(&mut dec, None, 0, H264_GOP5_BFRAMES_MKV);
        assert_eq!(pts, every_frame, "every frame, in order");
        assert!(
            most_at_once > 1,
            "the frames an IDR gives up left one a call"
        );
    }
    let Some(mut dec) = h264_hw() else { return };
    // Five slots; once the consumer holds four, one is free at each call.
    let budget = OutputBudget::new(4, 1);
    let (pts, _) = read_back(
        &mut dec,
        Some(budget),
        budget.slots() - 1,
        H264_GOP5_BFRAMES_MKV,
    );
    assert_eq!(pts, every_frame, "every frame, in order");
}

/// A flush on a readback link hands over every frame the decoder holds,
/// though the frames still downstream keep the arena's slots (#731). The
/// drain keeps every frame until it returns, so each one needs a slot of its
/// own at once, and the H.264 decoder gives up its last group of pictures
/// only at the end of the stream. The frame that found no slot failed the
/// flush, which took every frame drained before it along: the end of the
/// stream was cut, with a warning in the log and nothing else. A frame that
/// finds no slot in a flush takes one from an arena the flush keeps for it.
#[test]
fn a_flush_with_frames_still_downstream_loses_none() {
    let Some(mut dec) = h264_hw() else { return };
    // Two slots, and a consumer that holds one of them to the end: the flush
    // has one slot for the last group of pictures and anything still waiting
    // in the decoder for a slot.
    let budget = OutputBudget::new(1, 1);
    let (pts, _) = read_back(
        &mut dec,
        Some(budget),
        budget.slots() - 1,
        H264_GOP5_BFRAMES_MKV,
    );
    let every_frame: Vec<u64> = (0..20).map(|n| n * 100).collect();
    assert_eq!(pts, every_frame, "every frame, in order");
}

/// The frame is not merely the right size — it is the right *picture*.
///
/// VP9 decoding is normative: the spec's integer transforms leave no room
/// for a hardware decoder and a software one to disagree, so a bit-exact
/// comparison is available and is worth far more than eyeballing a dump. It
/// is also the only test that distinguishes the three ways this can go
/// wrong: a stride mistake shears the image, a plane-offset mistake shifts
/// the chroma, and a modifier mistake checkerboards everything.
/// Compare hardware NV12 against software I420, frame by frame.
#[cfg(any(feature = "vpx", feature = "h264"))]
fn assert_bit_exact(hw: &[Frame], sw: &[Frame]) {
    assert!(!hw.is_empty(), "hardware decoded nothing");
    assert_eq!(hw.len(), sw.len(), "same frame count");

    for (i, (h, s)) in hw.iter().zip(sw).enumerate() {
        let (w, ht) = h.dims;
        let (w, ht) = (w as usize, ht as usize);
        let (cw, ch) = (w.div_ceil(2), ht.div_ceil(2));

        // Luma is laid out identically in NV12 and I420.
        assert_eq!(
            &h.bytes[..w * ht],
            &s.bytes[..w * ht],
            "frame {i}: luma differs between hardware and software"
        );

        // NV12 interleaves chroma; I420 keeps the planes apart.
        let hw_uv = &h.bytes[w * ht..];
        let sw_u = &s.bytes[w * ht..w * ht + cw * ch];
        let sw_v = &s.bytes[w * ht + cw * ch..];
        for row in 0..ch {
            for col in 0..cw {
                assert_eq!(
                    hw_uv[row * cw * 2 + col * 2],
                    sw_u[row * cw + col],
                    "frame {i}: U differs at ({col},{row})"
                );
                assert_eq!(
                    hw_uv[row * cw * 2 + col * 2 + 1],
                    sw_v[row * cw + col],
                    "frame {i}: V differs at ({col},{row})"
                );
            }
        }
    }
}

#[cfg(feature = "vpx")]
#[test]
fn hardware_decode_is_bit_exact_with_software() {
    let Some(hw_dec) = vp9_hw() else { return };
    let hw = drive(hw_dec, VP9_OPUS_WEBM);
    let sw = drive(
        parallax::elements::VpxDecoder::vp9().expect("software VP9"),
        VP9_OPUS_WEBM,
    );
    assert_bit_exact(&hw, &sw);
}

/// The sample `make_vp9_10bit.sh` wrote at `(x, y)` of `plane` (0 luma,
/// 1 U, 2 V) in frame `n` of `VP9_10BIT_PATTERN_WEBM`.
fn pattern(n: usize, plane: usize, x: usize, y: usize) -> u16 {
    let v = match plane {
        0 => x * 5 + y * 3 + n * 64,
        1 => x * 11 + y * 2 + n * 32 + 100,
        _ => x * 3 + y * 13 + n * 16 + 900,
    };
    (v % 1024) as u16
}

/// A 10-bit VP9 stream (Profile 2) decodes on the video engine into P010
/// frames (#201): the element reads the depth from the keyframe, since the
/// decoder reports `NV12` for every stream, and hands the driver surfaces
/// that hold ten bits.
///
/// Every sample is checked against the lossless source, at a size off every
/// grid (coded 200x120, four tiles across a P010 row), so a pitch, a
/// de-tiling, a crop or a chroma-interleave mistake moves samples and shows.
/// No software reference is needed, which matters: CI has no GPU, and a
/// libvpx without high bit depth (this machine's) cannot decode the file.
#[test]
fn ten_bit_vp9_decodes_to_p010_on_hardware() {
    let Some(dec) = vp9_ten_bit_hw() else { return };
    let frames = drive(dec, VP9_10BIT_PATTERN_WEBM);

    let (w, h) = (196, 118);
    let (cw, ch) = (w / 2, h / 2);
    assert_eq!(frames.len(), 3, "all 3 frames decoded");
    for (n, f) in frames.iter().enumerate() {
        assert_eq!(f.dims, (w as u32, h as u32));
        assert_eq!(f.format, PixelFormat::P010, "frame {n}");
        assert_eq!(f.bytes.len(), (w * h + cw * ch * 2) * 2, "packed P010");
        // P010 keeps the ten bits at the top of each little-endian u16.
        let samples: Vec<u16> = f
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| u16::from_le_bytes(b))
            .collect();
        let (luma, chroma) = samples.split_at(w * h);
        for y in 0..h {
            for x in 0..w {
                assert_eq!(
                    luma[y * w + x],
                    pattern(n, 0, x, y) << 6,
                    "frame {n}: Y({x},{y})"
                );
            }
        }
        for y in 0..ch {
            for x in 0..cw {
                let at = (y * cw + x) * 2;
                assert_eq!(
                    chroma[at],
                    pattern(n, 1, x, y) << 6,
                    "frame {n}: U({x},{y})"
                );
                assert_eq!(
                    chroma[at + 1],
                    pattern(n, 2, x, y) << 6,
                    "frame {n}: V({x},{y})"
                );
            }
        }
    }
}

/// P010 leaves through the readback only, so the caps offer it to CPU memory
/// alone, and only where the GPU decodes VP9 Profile 2: a consumer that takes
/// P010 as a dma-buf never negotiates with the decoder, one that takes it in
/// CPU memory does exactly when the decoder can produce it, and NV12 is still
/// offered as a dma-buf.
#[test]
fn p010_is_offered_to_cpu_memory_only() {
    use parallax::format::{
        CapsValue, ElementMediaCaps, FormatCaps, FormatMemoryCap, MemoryCaps, MemoryLayout,
        VideoFormatCaps,
    };
    let Some(dec) = vp9_hw() else { return };
    let wants = |pixel_format, memory| {
        ElementMediaCaps::new(vec![FormatMemoryCap::new(
            FormatCaps::VideoRaw(VideoFormatCaps {
                width: CapsValue::Any,
                height: CapsValue::Any,
                pixel_format: CapsValue::Fixed(pixel_format),
                framerate: CapsValue::Any,
                layout: MemoryLayout::NONE,
            }),
            memory,
        )])
    };
    let caps = dec.output_media_caps();
    assert!(!caps.intersects(&wants(PixelFormat::P010, MemoryCaps::dmabuf_only())));
    assert_eq!(
        caps.intersects(&wants(PixelFormat::P010, MemoryCaps::cpu_only())),
        dec.decodes_bit_depth(10)
    );
    assert!(caps.intersects(&wants(PixelFormat::Nv12, MemoryCaps::dmabuf_only())));
}

/// The depth may change mid-stream at a keyframe, at the same size: the
/// frames that follow are allocated, and read back, at the new depth.
#[test]
fn the_depth_follows_the_keyframe() {
    let Some(dec) = vp9_ten_bit_hw() else { return };
    let frames = drive_all(dec, &[VP9_OPUS_WEBM, VP9_10BIT_WEBM, VP9_OPUS_WEBM]);

    let formats: Vec<PixelFormat> = frames.iter().map(|f| f.format).collect();
    let expected: Vec<PixelFormat> = [PixelFormat::Nv12; 10]
        .into_iter()
        .chain([PixelFormat::P010; 10])
        .chain([PixelFormat::Nv12; 10])
        .collect();
    assert_eq!(formats, expected);
    for f in &frames {
        let bytes = match f.format {
            PixelFormat::P010 => 64 * 64 * 3,
            _ => 64 * 64 * 3 / 2,
        };
        assert_eq!(f.bytes.len(), bytes);
    }
}

/// VP8, the third codec this driver decodes.
#[cfg(feature = "vpx")]
#[test]
fn vp8_hardware_decode_is_bit_exact_with_software() {
    let hw_dec = match VaapiDecoder::vp8() {
        Ok(dec) => dec,
        Err(e) => {
            eprintln!("skipping: no VA-API VP8 decoder here — {e}");
            return;
        }
    };
    let hw = drive(hw_dec, VP8_VORBIS_WEBM);
    let sw = drive(
        parallax::elements::VpxDecoder::vp8().expect("software VP8"),
        VP8_VORBIS_WEBM,
    );
    assert_bit_exact(&hw, &sw);
}

/// The same proof for H.264, which is where the corpus really lives.
///
/// H.264 is absent from patent-free driver builds even on hardware that has
/// the engine, so this green-skips more often than the VP9 one — but where
/// it runs, it runs against `openh264` and must agree byte for byte.
#[cfg(feature = "h264")]
#[test]
fn h264_hardware_decode_is_bit_exact_with_software() {
    let Some(hw_dec) = h264_hw() else { return };
    let hw = drive(hw_dec, H264_AAC_MKV);
    let sw = drive(
        parallax::elements::H264Decoder::new().expect("software H.264"),
        H264_AAC_MKV,
    );
    assert_bit_exact(&hw, &sw);
}

/// HEVC hardware decode is not built (see `VaapiDecoder::with_display`), but
/// the container work #193 added for it is, and it is worth keeping honest:
/// Matroska carries `hvcC` in CodecPrivate and MP4 in the sample entry, both
/// parsed by the same `annexb::parse_hvcc`, and both must reconstruct the
/// same elementary stream.
///
/// Comparing the two demuxers against each other is the whole point — with no
/// decoder to check against, agreement between two independent parameter-set
/// paths is the strongest available statement that either is right. This
/// needs no GPU, so unlike its neighbours it never skips.
#[cfg(feature = "mp4-demux")]
#[test]
fn hevc_reaches_the_same_elementary_stream_from_both_containers() {
    fn from_mkv(data: &[u8]) -> Vec<Vec<u8>> {
        let mut demux = MkvDemux::new(Cursor::new(data.to_vec()))
            .expect("fixture parses")
            .video_only();
        let mut aus = Vec::new();
        loop {
            match demux.produce().expect("demux") {
                DemuxerProduce::Routed(routed) => {
                    aus.extend(routed.into_iter().map(|(_, b)| b.as_bytes().to_vec()));
                }
                DemuxerProduce::Eos => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        aus
    }

    fn from_mp4(data: &[u8]) -> Vec<Vec<u8>> {
        use parallax::elements::demux::{Mp4Demux, Mp4DemuxSource};
        let mut demux = Mp4DemuxSource::new(
            Mp4Demux::new(Cursor::new(data.to_vec()), data.len() as u64).expect("fixture parses"),
        );
        let mut aus = Vec::new();
        loop {
            match demux.produce().expect("demux") {
                DemuxerProduce::Routed(routed) => {
                    aus.extend(routed.into_iter().map(|(_, b)| b.as_bytes().to_vec()));
                }
                DemuxerProduce::Eos => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        aus
    }

    let mkv = from_mkv(HEVC_MKV);
    let mp4: Vec<Vec<u8>> = from_mp4(HEVC_MP4)
        .into_iter()
        .filter(|au| !au.is_empty())
        .collect();

    assert_eq!(
        mkv.len(),
        10,
        "all fixture access units came out of Matroska"
    );
    assert_eq!(mp4.len(), mkv.len(), "same access-unit count from MP4");

    // The first access unit carries the parameter sets both containers store
    // out of band, so if either `hvcC` path is wrong this is where it shows.
    assert!(
        mkv[0].windows(4).any(|w| w == [0, 0, 0, 1]),
        "Matroska path emits Annex-B start codes"
    );
    for (i, (m, p)) in mkv.iter().zip(&mp4).enumerate() {
        assert_eq!(
            m, p,
            "access unit {i} differs between the Matroska and MP4 paths"
        );
    }
}
