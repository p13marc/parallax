//! AAC out of MPEG-TS (#342).
//!
//! A transport stream carries AAC as ADTS: every frame behind its own 7-byte
//! header, several frames to a PES packet, one timestamp per PES. `TsDemux`
//! used to hand that PES on whole, and `AacDecoder` needed an
//! `AudioSpecificConfig` at construction and bare access units — so
//! `TsDemuxElement → AudioDecoderElement(AacDecoder)` could not be built, and
//! a `.ts` file's audio could not be decoded by anything in the tree.
//!
//! There is no TS fixture in `tests/fixtures`; every stream here is muxed by
//! the test.
#![cfg(feature = "mpeg-ts")]

use parallax::clock::ClockTime;
use parallax::codec::adts::{self, AdtsConfig};
use parallax::elements::mux::{TsMux, TsMuxConfig, TsMuxStreamType, TsMuxTrack};
use parallax::elements::{TsDemux, TsFrame, TsStreamType};
use parallax::format::{AudioCodec, MediaFormat};

const AUDIO_PID: u16 = 257;

/// A silent AAC-LC mono access unit: an SCE whose fields are all zero, then
/// the END element. Decodes to 1024 zero samples at any sampling frequency.
const SILENT_MONO: [u8; 4] = [0x00, 0x00, 0x00, 0x07];

fn mono(frequency_index: u8) -> AdtsConfig {
    AdtsConfig {
        object_type: 2,
        frequency_index,
        channel_configuration: 1,
    }
}

/// One ADTS frame: `config`'s header, the silent access unit, then `pad`
/// bytes of fill so frames can be told apart and made to straddle packets.
/// (Fill after the END element is ignored by a decoder.)
fn frame(config: AdtsConfig, pad: usize, tag: u8) -> Vec<u8> {
    let mut out = config.header(SILENT_MONO.len() + pad).unwrap().to_vec();
    out.extend_from_slice(&SILENT_MONO);
    out.resize(out.len() + pad, tag);
    out
}

fn audio_mux() -> TsMux {
    TsMux::new(
        TsMuxConfig::new().add_track(TsMuxTrack::new(AUDIO_PID, TsMuxStreamType::AacAdts).audio()),
    )
}

/// Demux a whole stream, end of stream included.
fn demux_all(ts: &[u8]) -> Vec<TsFrame> {
    let mut demux = TsDemux::new();
    // Uneven chunks: packet boundaries must not matter.
    let mut frames = Vec::new();
    for chunk in ts.chunks(1000) {
        frames.extend(demux.push(chunk).unwrap());
    }
    frames.extend(demux.flush());
    frames
}

/// The shape every real ADTS stream has: several frames per PES, one PES
/// timestamp. Out comes one buffer per frame, each with its header still on,
/// and timestamps spaced by exactly 1024 samples.
#[test]
fn a_pes_of_several_frames_becomes_one_buffer_per_frame() {
    const FRAMES_PER_PES: u64 = 4;
    const PES: u64 = 25;
    let config = mono(4); // 44.1 kHz: the rate whose frame is not a whole ns
    let base = ClockTime::from_millis(1_000);

    let mut mux = audio_mux();
    let mut ts = Vec::new();
    let mut sent = Vec::new();
    for p in 0..PES {
        let mut pes = Vec::new();
        for f in 0..FRAMES_PER_PES {
            let one = frame(
                config,
                40 + (f as usize * 13),
                (p * FRAMES_PER_PES + f) as u8,
            );
            pes.extend_from_slice(&one);
            sent.push(one);
        }
        // The PES timestamp is the first frame's.
        let samples = p * FRAMES_PER_PES * 1024;
        let pts = ClockTime::from_nanos(base.nanos() + samples * 1_000_000_000 / 44_100);
        ts.extend(mux.write_pes(AUDIO_PID, &pes, Some(pts), None).unwrap());
    }

    let frames = demux_all(&ts);
    assert_eq!(
        frames.len(),
        sent.len(),
        "one buffer per ADTS frame — the last PES's included"
    );

    for (i, (got, want)) in frames.iter().zip(&sent).enumerate() {
        assert_eq!(got.pid, AUDIO_PID);
        assert_eq!(got.stream_type, TsStreamType::AacAdts);
        assert_eq!(got.buffer.as_bytes(), want, "frame {i}: bytes, header on");
        let meta = got.buffer.metadata();
        assert_eq!(meta.format, Some(MediaFormat::Audio(AudioCodec::Aac)));

        // Exactly i × 1024 samples after the first — derived from the count,
        // not from adding up a rounded 23.219954 ms a hundred times. The PES
        // timestamps themselves are 90 kHz ticks, so allow one tick of slack
        // against the true time.
        let want_ns = base.nanos() + i as u64 * 1024 * 1_000_000_000 / 44_100;
        let got_ns = meta.pts.nanos();
        assert!(
            got_ns.abs_diff(want_ns) <= 1_000_000_000 / 90_000 + 1,
            "frame {i}: pts {got_ns} ns, want {want_ns} ns"
        );
        assert_eq!(meta.dts, meta.pts);
        assert_eq!(meta.duration.nanos(), 1024 * 1_000_000_000 / 44_100);
        assert_eq!(got.pts, Some(meta.pts));
    }

    // Within a PES the spacing is exact: nothing but the sample count is in it.
    for pair in frames.chunks(FRAMES_PER_PES as usize) {
        let first = pair[0].buffer.metadata().pts.nanos();
        for (k, f) in pair.iter().enumerate() {
            assert_eq!(
                f.buffer.metadata().pts.nanos() - first,
                k as u64 * 1024 * 1_000_000_000 / 44_100
            );
        }
    }
}

/// A frame may start in one PES and end in the next — rare, legal. Its tail
/// is carried over, it is stamped from the PES it *started* in, and the next
/// PES's timestamp belongs to the first frame that starts there.
#[test]
fn a_frame_split_across_two_pes_packets_is_carried_over() {
    let config = mono(3); // 48 kHz
    let frames_sent: Vec<_> = (0..6u8).map(|i| frame(config, 100, i)).collect();
    let frame_ns = 1024 * 1_000_000_000 / 48_000u64;

    // PES 1 holds frames 0, 1 and the first 30 bytes of 2; PES 2 holds the
    // rest of 2, then 3, 4, 5. PES 2's timestamp is frame 3's.
    let split = 30;
    let mut first = [
        &frames_sent[0][..],
        &frames_sent[1][..],
        &frames_sent[2][..split],
    ]
    .concat();
    let second = [
        &frames_sent[2][split..],
        &frames_sent[3][..],
        &frames_sent[4][..],
        &frames_sent[5][..],
    ]
    .concat();
    // A third PES so the second is closed by something other than the flush.
    let third = frame(config, 100, 6);

    let mut mux = audio_mux();
    let mut ts = Vec::new();
    let t0 = ClockTime::from_millis(500);
    ts.extend(mux.write_pes(AUDIO_PID, &first, Some(t0), None).unwrap());
    let t3 = ClockTime::from_nanos(t0.nanos() + 3 * frame_ns);
    ts.extend(mux.write_pes(AUDIO_PID, &second, Some(t3), None).unwrap());
    let t6 = ClockTime::from_nanos(t0.nanos() + 6 * frame_ns);
    ts.extend(mux.write_pes(AUDIO_PID, &third, Some(t6), None).unwrap());
    first.clear();

    let frames = demux_all(&ts);
    assert_eq!(frames.len(), 7, "the straddling frame is whole, once");
    for (i, got) in frames.iter().take(6).enumerate() {
        assert_eq!(got.buffer.as_bytes(), frames_sent[i], "frame {i}");
        let want = t0.nanos() + i as u64 * frame_ns;
        assert!(
            got.buffer.metadata().pts.nanos().abs_diff(want) <= 1_000_000_000 / 90_000 + 1,
            "frame {i} at {} ns, want {want}",
            got.buffer.metadata().pts.nanos()
        );
    }
}

/// Bytes that are not a frame boundary — a stream that lost packets, or one
/// mislabelled as ADTS — do not come out as audio. The demuxer finds the
/// next header that leads somewhere and carries on.
#[test]
fn lost_sync_is_skipped_not_emitted() {
    let config = mono(3);
    let good: Vec<_> = (0..3u8).map(|i| frame(config, 50, i)).collect();
    let mut pes = vec![0x41u8; 37]; // garbage ahead of the first frame
    for f in &good {
        pes.extend_from_slice(f);
    }

    let mut mux = audio_mux();
    let pts = Some(ClockTime::from_millis(200));
    let ts = mux.write_pes(AUDIO_PID, &pes, pts, None).unwrap();

    let frames = demux_all(&ts);
    assert_eq!(frames.len(), 3);
    for (got, want) in frames.iter().zip(&good) {
        assert_eq!(got.buffer.as_bytes(), want);
    }
}

/// One input can hold far more access units than the demuxer's arena has
/// slots — 64 KiB of 128 kbit/s audio is four seconds, some 190 frames — and all
/// of them are alive at once before the caller has seen the first.
///
/// With a slot per frame the arena ran dry mid-call and the demuxer **dropped
/// the rest without a word**. Frames from one call share one slot now.
#[test]
fn one_call_returns_more_frames_than_the_arena_has_slots() {
    const FRAMES: usize = 500; // the standalone arena has 64 slots
    let config = mono(3);
    let frame_ns = 1024 * 1_000_000_000 / 48_000u64;

    let mut mux = audio_mux();
    let mut ts = Vec::new();
    for i in 0..FRAMES {
        let pts = ClockTime::from_nanos(i as u64 * frame_ns);
        let one = frame(config, 30, i as u8);
        ts.extend(mux.write_pes(AUDIO_PID, &one, Some(pts), None).unwrap());
    }

    // The whole stream in a single push, every frame held until the end.
    let mut demux = TsDemux::new();
    let mut frames = demux.push(&ts).unwrap();
    frames.extend(demux.flush());

    assert_eq!(frames.len(), FRAMES, "none dropped");
    for (i, f) in frames.iter().enumerate() {
        assert_eq!(f.buffer.as_bytes(), frame(config, 30, i as u8), "frame {i}");
    }
    assert_eq!(demux.stats().audio_frames, FRAMES as u64);
    assert!(!demux.has_staged_frames());
}

/// `tsdemux → tsmux` remuxes AAC without re-wrapping: the header stays on
/// the buffer, and it is what the muxer's AacAdts track takes.
#[test]
fn demuxed_frames_remux_byte_for_byte() {
    let config = mono(3);
    let sent: Vec<_> = (0..12u8).map(|i| frame(config, 60, i)).collect();
    let frame_ns = 1024 * 1_000_000_000 / 48_000u64;

    let mut mux = audio_mux();
    let mut ts = Vec::new();
    for (i, f) in sent.iter().enumerate() {
        let pts = ClockTime::from_nanos(i as u64 * frame_ns);
        ts.extend(mux.write_pes(AUDIO_PID, f, Some(pts), None).unwrap());
    }

    let once = demux_all(&ts);
    let mut remux = audio_mux();
    let mut ts2 = Vec::new();
    for f in &once {
        ts2.extend(
            remux
                .write_unit(AUDIO_PID, f.buffer.as_bytes(), f.buffer.metadata())
                .unwrap(),
        );
    }
    let twice = demux_all(&ts2);

    assert_eq!(once.len(), sent.len());
    assert_eq!(twice.len(), sent.len());
    for ((a, b), want) in once.iter().zip(&twice).zip(&sent) {
        assert_eq!(a.buffer.as_bytes(), want);
        assert_eq!(b.buffer.as_bytes(), want);
        assert_eq!(a.buffer.metadata().pts, b.buffer.metadata().pts);
    }
    // A frame the splitter emits is a frame the parser accepts whole.
    for f in &once {
        let mut it = adts::frames(f.buffer.as_bytes());
        assert!(it.next().is_some());
        assert!(it.next().is_none() && it.remainder().is_empty());
    }
}

/// The whole path the issue is about: muxed ADTS → `TsDemux` → `AacDecoder`.
/// The PES timestamp belongs to the first frame that *starts* in the PES.
/// A frame found while resynchronising among the bytes carried over from
/// the previous PES started there, not here — it must not be given this
/// PES's timestamp, and the frame that does start here must.
#[test]
fn a_frame_recovered_from_the_carried_bytes_does_not_take_the_next_timestamp() {
    let config = mono(3); // 48 kHz
    let frames: Vec<Vec<u8>> = (0..4).map(|n| frame(config, 60, n)).collect();
    let pts = |ms: u64| Some(ClockTime::from_millis(ms));

    // PES A ends on a stray 0xFF and the first four bytes of frame 1; PES B
    // opens with the rest of it. The stray byte makes the carried bytes not
    // a header, so sync is lost *in the carry* and found again one byte on —
    // still inside it.
    let mut a = frames[0].clone();
    a.push(0xFF);
    a.extend_from_slice(&frames[1][..4]);
    let mut b = frames[1][4..].to_vec();
    b.extend_from_slice(&frames[2]);

    let mut mux = audio_mux();
    let mut ts = Vec::new();
    ts.extend(mux.write_pes(AUDIO_PID, &a, pts(1_000), None).unwrap());
    ts.extend(mux.write_pes(AUDIO_PID, &b, pts(2_000), None).unwrap());
    ts.extend(
        mux.write_pes(AUDIO_PID, &frames[3], pts(3_000), None)
            .unwrap(),
    );

    let out = demux_all(&ts);
    let bytes: Vec<&[u8]> = out.iter().map(|f| f.buffer.as_bytes()).collect();
    assert_eq!(bytes, frames.iter().map(Vec::as_slice).collect::<Vec<_>>());

    let stamps: Vec<ClockTime> = out.iter().map(|f| f.buffer.metadata().pts).collect();
    assert_eq!(stamps[0], ClockTime::from_millis(1_000));
    // Frame 1 started in PES A, after a byte that broke the count: where it
    // falls in time is not known, and it says so rather than borrowing.
    assert_eq!(stamps[1], ClockTime::NONE, "not PES B's timestamp");
    // Frame 2 is the first to start in PES B.
    assert_eq!(stamps[2], ClockTime::from_millis(2_000));
    assert_eq!(stamps[3], ClockTime::from_millis(3_000));
}

/// MPEG-2 CRC-32, as PSI sections carry it.
fn crc32_mpeg(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for byte in data {
        crc ^= u32::from(*byte) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// Give every PMT in `ts` the version number `version`.
fn set_pmt_version(ts: &mut [u8], pmt_pid: u16, version: u8) {
    for packet in ts.chunks_mut(188) {
        let pid = (u16::from(packet[1] & 0x1F) << 8) | u16::from(packet[2]);
        if pid != pmt_pid || packet[1] & 0x40 == 0 {
            continue;
        }
        // No adaptation field on a PSI packet from this muxer: the pointer
        // field, then the section.
        let section = 5 + packet[4] as usize;
        let length =
            (usize::from(packet[section + 1] & 0x0F) << 8) | usize::from(packet[section + 2]);
        let end = section + 3 + length;
        packet[section + 5] = 0xC1 | (version << 1);
        let crc = crc32_mpeg(&packet[section..end - 4]);
        packet[end - 4..end].copy_from_slice(&crc.to_be_bytes());
    }
}

/// A new PMT version makes the parser build a new filter for every stream
/// and drop the old one mid-PES. The unit the old one was assembling is the
/// last of the old programme: it comes out there, in order — not at the end
/// of the stream, after everything that followed it, out of a collector
/// nobody was feeding any more.
#[test]
fn a_new_pmt_version_emits_the_old_streams_last_unit_in_order() {
    const PMT_PID: u16 = 4096;
    let config = mono(3);
    let stream = |version: u8, tags: std::ops::Range<u8>| {
        let mut mux = TsMux::new(
            TsMuxConfig::new()
                .pmt_pid(PMT_PID)
                .add_track(TsMuxTrack::new(AUDIO_PID, TsMuxStreamType::AacAdts).audio()),
        );
        let mut ts = Vec::new();
        for tag in tags {
            let pts = Some(ClockTime::from_millis(1_000 + u64::from(tag) * 20));
            let one = frame(config, 60, tag);
            ts.extend(mux.write_pes(AUDIO_PID, &one, pts, None).unwrap());
        }
        set_pmt_version(&mut ts, PMT_PID, version);
        ts
    };

    // Three programmes back to back, each announcing itself with a PMT one
    // version on from the last.
    let ts = [stream(0, 0..5), stream(1, 5..10), stream(2, 10..15)].concat();
    let out = demux_all(&ts);
    let tags: Vec<u8> = out
        .iter()
        .map(|f| *f.buffer.as_bytes().last().unwrap())
        .collect();
    assert_eq!(
        tags,
        (0..15).collect::<Vec<u8>>(),
        "every unit, once, in order"
    );
}

#[cfg(feature = "audio-aac")]
mod decode {
    use super::*;
    use parallax::elements::codec::{AacDecoder, AudioDecoder};

    /// One buffer per frame in, 1024 samples out for each, at the sampling
    /// frequency the *header* names — the decoder was told nothing.
    /// A frame that says it holds two raw data blocks is not one access
    /// unit. It is refused by name, not decoded as its first block.
    #[test]
    fn a_frame_of_several_raw_data_blocks_is_refused() {
        let mut two = frame(mono(3), 20, 0);
        two[6] |= 0x01; // number_of_raw_data_blocks_in_frame = 1: two blocks
        let error = AacDecoder::adts().decode(&two).unwrap_err().to_string();
        assert!(error.contains("2 raw data blocks"), "{error}");

        // The ordinary frame beside it decodes.
        let one = frame(mono(3), 20, 0);
        assert_eq!(
            AacDecoder::adts().decode(&one).unwrap().samples_per_channel,
            1024
        );
    }

    #[test]
    fn ts_audio_decodes_with_no_configuration_handed_over() {
        let config = mono(4);
        let mut mux = audio_mux();
        let mut ts = Vec::new();
        for p in 0..10u64 {
            let pes: Vec<u8> = (0..3)
                .flat_map(|f| frame(config, 20, (p * 3 + f) as u8))
                .collect();
            let pts = ClockTime::from_nanos(p * 3 * 1024 * 1_000_000_000 / 44_100);
            ts.extend(mux.write_pes(AUDIO_PID, &pes, Some(pts), None).unwrap());
        }

        let mut decoder = AacDecoder::adts();
        let frames = demux_all(&ts);
        assert_eq!(frames.len(), 30);
        for f in &frames {
            let pcm = decoder.decode(f.buffer.as_bytes()).unwrap();
            assert_eq!(pcm.sample_rate, 44_100, "from the ADTS header");
            assert_eq!(pcm.channels, 1);
            assert_eq!(pcm.samples_per_channel, 1024);
        }
        assert_eq!(decoder.packets_in(), 30);
    }

    /// Two configurations back to back — an ad break, a programme change.
    /// The demuxer's timestamps follow each frame's own rate across the
    /// splice, and the decoder re-initialises on the first frame after it.
    #[test]
    fn a_configuration_change_mid_stream_is_followed() {
        let mut mux = audio_mux();
        let mut ts = Vec::new();
        let mut t = 0u64;
        let mut expected = Vec::new();
        for (frequency_index, rate) in [(3u8, 48_000u64), (4, 44_100), (3, 48_000)] {
            for p in 0..5u64 {
                let pes: Vec<u8> = (0..2)
                    .flat_map(|f| frame(mono(frequency_index), 20, (p * 2 + f) as u8))
                    .collect();
                ts.extend(
                    mux.write_pes(AUDIO_PID, &pes, Some(ClockTime::from_nanos(t)), None)
                        .unwrap(),
                );
                for f in 0..2u64 {
                    expected.push((t + f * 1024 * 1_000_000_000 / rate, rate as u32));
                }
                t += 2 * 1024 * 1_000_000_000 / rate;
            }
        }

        let frames = demux_all(&ts);
        assert_eq!(frames.len(), expected.len());

        let mut decoder = AacDecoder::adts();
        let mut rates = Vec::new();
        for (f, (want_ns, want_rate)) in frames.iter().zip(&expected) {
            let got = f.buffer.metadata().pts.nanos();
            assert!(
                got.abs_diff(*want_ns) <= 1_000_000_000 / 90_000 + 1,
                "pts {got} ns, want {want_ns}"
            );
            let pcm = decoder.decode(f.buffer.as_bytes()).unwrap();
            assert_eq!(pcm.sample_rate, *want_rate);
            assert_eq!(pcm.samples_per_channel, 1024);
            rates.push(pcm.sample_rate);
        }
        rates.dedup();
        assert_eq!(
            rates,
            [48_000, 44_100, 48_000],
            "the output format changed twice"
        );
    }

    /// The graph that could not be built: `TsDemuxElement`'s audio pad into
    /// `AudioDecoderElement(AacDecoder)`, in a running pipeline.
    ///
    /// The decoder is constructed with nothing — there is no configuration to
    /// give it until the stream arrives. Across a mid-stream change of
    /// sampling frequency the PCM that comes out is stamped with the new
    /// `AudioRaw` format on the first buffer after the change, which is what
    /// a downstream `audioresample` or sink configures itself from, and the
    /// timestamps run on without a gap.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ts_audio_plays_through_a_pipeline_across_a_format_change() {
        use parallax::buffer::{Buffer, MemoryHandle};
        use parallax::elements::TsDemuxElement;
        use parallax::elements::app::{AppSink, AppSrc, Pulled};
        use parallax::elements::codec::AudioDecoderElement;
        use parallax::format::SampleFormat;
        use parallax::memory::SharedArena;
        use parallax::metadata::Metadata;
        use parallax::pipeline::{Executor, Pipeline};

        // 20 frames at 48 kHz, then 20 at 44.1 kHz, three to a PES.
        let mut mux = audio_mux();
        let mut ts = Vec::new();
        let mut t = 0u64;
        for (frequency_index, rate) in [(3u8, 48_000u64), (4, 44_100)] {
            let mut left = 20u64;
            while left > 0 {
                let n = left.min(3);
                let pes: Vec<u8> = (0..n)
                    .flat_map(|f| frame(mono(frequency_index), 10, f as u8))
                    .collect();
                let pts = Some(ClockTime::from_nanos(t));
                ts.extend(mux.write_pes(AUDIO_PID, &pes, pts, None).unwrap());
                t += n * 1024 * 1_000_000_000 / rate;
                left -= n;
            }
        }

        let mut pipeline = Pipeline::new();
        let appsrc = AppSrc::with_max_buffers(64);
        let feed = appsrc.handle();
        let sink = AppSink::with_max_buffers(64);
        let pulled = sink.handle();

        let src = pipeline.add_source("src", appsrc);
        let demux = pipeline.add_demuxer("tsdemux", TsDemuxElement::new());
        let decoder =
            pipeline.add_transform("aacdec", AudioDecoderElement::new(AacDecoder::adts()));
        let out = pipeline.add_async_sink("sink", sink);
        pipeline.link(src, demux).unwrap();
        pipeline.link_pads(demux, "audio", decoder, "sink").unwrap();
        pipeline.link(decoder, out).unwrap();

        let handle = Executor::new().start(&mut pipeline).unwrap();

        let arena = SharedArena::new(2048, 64).unwrap();
        for chunk in ts.chunks(1500) {
            arena.reclaim();
            let mut slot = arena.acquire().unwrap();
            slot.data_mut()[..chunk.len()].copy_from_slice(chunk);
            let buffer = Buffer::new(MemoryHandle::with_len(slot, chunk.len()), Metadata::new());
            feed.push_buffer(buffer).await.unwrap();
        }
        feed.end_stream();

        let mut pcm = Vec::new();
        while let Pulled::Buffer(b) = pulled.pull_buffer().await {
            let meta = b.metadata();
            let Some(MediaFormat::AudioRaw(format)) = meta.format else {
                panic!("decoded audio must describe itself: {:?}", meta.format);
            };
            assert_eq!(format.sample_format, SampleFormat::F32Le);
            assert_eq!(format.channels, 1);
            assert_eq!(b.len(), 1024 * 4, "one frame of mono f32");
            pcm.push((meta.pts.nanos(), format.sample_rate));
        }
        handle.wait().await.unwrap();

        assert_eq!(pcm.len(), 40, "every frame decoded, the last one included");
        let rates: Vec<_> = pcm.iter().map(|(_, rate)| *rate).collect();
        assert_eq!(rates[..20], [48_000; 20]);
        assert_eq!(rates[20..], [44_100; 20], "the format follows the stream");

        // One continuous timeline: each frame starts where the last ended, to
        // within a 90 kHz tick, straight through the change of rate.
        let mut expect = 0u64;
        for (i, (pts, rate)) in pcm.iter().enumerate() {
            assert!(
                pts.abs_diff(expect) <= 2 * 1_000_000_000 / 90_000,
                "frame {i} at {pts} ns, expected about {expect}"
            );
            expect += 1024 * 1_000_000_000 / u64::from(*rate);
        }
    }
}

/// An encoder's AAC through the transport stream and out of a decoder
/// (#361). `AacEncoder::new` emits raw access units, as MP4 wants them,
/// and stream type 0x0F promises ADTS: muxed as given, the stream had a
/// header nowhere and its audio decoded nowhere. Both ways that now work
/// are run, and the third is refused.
#[cfg(all(feature = "aac-encode", feature = "audio-aac"))]
mod encoded {
    use super::*;
    use parallax::buffer::{Buffer, MemoryHandle};
    use parallax::element::{Muxer, MuxerInput};
    use parallax::elements::codec::{
        AacDecoder, AacEncoder, AudioDecoder, AudioEncoder, AudioSamples, OwnedAudioPackets,
    };
    use parallax::elements::mux::TsMuxElement;
    use parallax::memory::SharedArena;
    use parallax::metadata::Metadata;
    use std::f32::consts::TAU;

    const RATE: u32 = 48_000;
    const TONE: f32 = 1_000.0;
    const AMPLITUDE: f32 = 0.25;

    /// Two seconds of a 1 kHz tone, stereo, encoded: one packet per frame.
    fn encode(encoder: &mut AacEncoder) -> Vec<Vec<u8>> {
        let pcm: Vec<i16> = (0..2 * RATE as usize)
            .flat_map(|n| {
                let v = (n as f32 * TONE * TAU / RATE as f32).sin() * AMPLITUDE;
                let v = (v * f32::from(i16::MAX)) as i16;
                [v, v]
            })
            .collect();
        let mut out = OwnedAudioPackets::default();
        for chunk in pcm.chunks(1024 * 2) {
            let samples = AudioSamples::from_s16(chunk, 2, RATE);
            encoder.encode(samples.as_view(), &mut out).unwrap();
        }
        encoder.flush(&mut out).unwrap();
        out.into_bytes()
    }

    /// The packets through a `TsMuxElement` with `track`, a packet a buffer,
    /// as a pipeline would hand them over: the transport stream, or the
    /// first error.
    fn mux(track: TsMuxTrack, packets: &[Vec<u8>]) -> parallax::error::Result<Vec<u8>> {
        let mut mux = TsMuxElement::new(TsMuxConfig::new().add_track(track))?;
        let pad = mux.inputs()[0].0;
        let arena = SharedArena::new(2048, 256).unwrap();
        let mut ts = Vec::new();
        for (n, packet) in packets.iter().enumerate() {
            arena.reclaim();
            let mut slot = arena.acquire().unwrap();
            slot.data_mut()[..packet.len()].copy_from_slice(packet);
            let pts = ClockTime::from_nanos(n as u64 * 1024 * 1_000_000_000 / u64::from(RATE));
            let buffer = Buffer::new(
                MemoryHandle::with_len(slot, packet.len()),
                Metadata::from_pts(pts).keyframe(),
            );
            if let Some(out) = mux.mux(MuxerInput::new(pad, buffer))? {
                ts.extend_from_slice(out.as_bytes());
            }
        }
        while let Some(out) = Muxer::flush(&mut mux)? {
            ts.extend_from_slice(out.as_bytes());
        }
        Ok(ts)
    }

    /// The share of `x`'s energy at `freq`: 1.0 for a pure tone there and
    /// nothing else, over a whole number of its periods.
    fn tone_share(x: &[f32], freq: f32) -> f64 {
        let coeff = 2.0 * f64::from(freq * TAU / RATE as f32).cos();
        let (mut s1, mut s2) = (0.0f64, 0.0f64);
        for &v in x {
            let s = f64::from(v) + coeff * s1 - s2;
            s2 = s1;
            s1 = s;
        }
        let power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
        let energy: f64 = x.iter().map(|v| f64::from(*v).powi(2)).sum();
        2.0 * power / (x.len() as f64 * energy)
    }

    /// Demux the stream, decode every frame with a decoder told nothing, and
    /// check that the tone came out: every packet a frame, every frame
    /// 1024 samples of 48 kHz stereo, and in the middle of the stream a
    /// 1 kHz tone at the level it went in.
    fn decodes_to_the_tone(ts: &[u8], packets: usize) {
        let frames = demux_all(ts);
        assert_eq!(frames.len(), packets, "a frame per packet, none lost");

        let mut decoder = AacDecoder::adts();
        let mut left = Vec::new();
        for f in &frames {
            let pcm = decoder.decode(f.buffer.as_bytes()).unwrap();
            assert_eq!((pcm.sample_rate, pcm.channels), (RATE, 2));
            assert_eq!(pcm.samples_per_channel, 1024);
            left.extend(pcm.as_f32().unwrap().iter().step_by(2));
        }

        // A whole number of periods (48 samples), clear of the encoder's
        // priming at the start and its padding at the end.
        let middle = &left[RATE as usize / 2..][..48 * 400];
        let share = tone_share(middle, TONE);
        assert!(share > 0.95, "{:.3} of the energy at 1 kHz", share);
        let rms = (middle.iter().map(|v| v * v).sum::<f32>() / middle.len() as f32).sqrt();
        let want = AMPLITUDE / 2f32.sqrt();
        assert!(
            (rms - want).abs() < want * 0.1,
            "level {rms:.3}, went in at {want:.3}"
        );
    }

    #[test]
    fn raw_units_are_framed_from_the_track_configuration() {
        let mut encoder = AacEncoder::new(RATE, 2, 128_000).unwrap();
        let packets = encode(&mut encoder);
        let track = TsMuxTrack::new(AUDIO_PID, TsMuxStreamType::AacAdts)
            .audio()
            .with_aac_config(encoder.adts_config().unwrap());
        decodes_to_the_tone(&mux(track, &packets).unwrap(), packets.len());
    }

    #[test]
    fn an_adts_encoder_needs_no_configuration() {
        let mut encoder = AacEncoder::adts(RATE, 2, 128_000).unwrap();
        let packets = encode(&mut encoder);
        let track = TsMuxTrack::new(AUDIO_PID, TsMuxStreamType::AacAdts).audio();
        decodes_to_the_tone(&mux(track, &packets).unwrap(), packets.len());
    }

    /// The configuration given and the frames already framed: written as
    /// they come, not framed twice.
    #[test]
    fn adts_frames_are_not_framed_twice() {
        let mut encoder = AacEncoder::adts(RATE, 2, 128_000).unwrap();
        let packets = encode(&mut encoder);
        let track = TsMuxTrack::new(AUDIO_PID, TsMuxStreamType::AacAdts)
            .audio()
            .with_aac_config(encoder.adts_config().unwrap());
        decodes_to_the_tone(&mux(track, &packets).unwrap(), packets.len());
    }

    /// What used to make a file that played silent is an error, and the
    /// error says what to do.
    #[test]
    fn raw_units_with_no_configuration_are_refused() {
        let mut encoder = AacEncoder::new(RATE, 2, 128_000).unwrap();
        let packets = encode(&mut encoder);
        let track = TsMuxTrack::new(AUDIO_PID, TsMuxStreamType::AacAdts).audio();
        let error = mux(track, &packets).unwrap_err().to_string();
        assert!(
            error.contains("with_aac_config") && error.contains("AacEncoder::adts"),
            "{error}"
        );
    }
}
