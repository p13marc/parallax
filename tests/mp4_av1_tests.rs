//! AV1 + Opus in MP4 (#125): the stsd side-scan recovers what the mp4
//! crate drops, and samples pass through as plain OBUs / Opus packets.

#![cfg(feature = "mp4-demux")]

use parallax::elements::demux::{Mp4Codec, Mp4Demux};
use std::io::Cursor;

const AV1_OPUS_MP4: &[u8] = include_bytes!("fixtures/tiny_av1_opus.mp4");

fn open() -> Mp4Demux<Cursor<Vec<u8>>> {
    Mp4Demux::new(
        Cursor::new(AV1_OPUS_MP4.to_vec()),
        AV1_OPUS_MP4.len() as u64,
    )
    .unwrap()
}

#[test]
fn av1_and_opus_tracks_are_recognized() {
    let demux = open();

    let video_id = demux.video_track_id().expect("video track");
    let video = demux.track(video_id).unwrap();
    assert_eq!(video.codec, Mp4Codec::Av1);
    assert!(video.codec.is_video());
    let vinfo = video.video_info.as_ref().unwrap();
    assert_eq!((vinfo.width, vinfo.height), (64, 64));

    let audio_id = demux.audio_track_id().expect("audio track");
    let audio = demux.track(audio_id).unwrap();
    assert_eq!(audio.codec, Mp4Codec::Opus);
    assert!(audio.codec.is_audio());
    let ainfo = audio.audio_info.as_ref().unwrap();
    assert_eq!(ainfo.sample_rate, 48_000, "Opus decode rate");
    assert_eq!(ainfo.channels, 1, "mono sine fixture");
    let dops = ainfo.codec_private.as_ref().expect("dOps payload");
    assert!(dops.len() >= 11, "dOps has the fixed fields");
    assert_eq!(dops[1], 1, "dOps channel count");
}

/// AV1 samples come out untouched (OBUs, no length-prefix conversion) and
/// keyframes carry the sync flag from stss.
#[test]
fn av1_samples_pass_through_with_sync_flags() {
    let mut demux = open();
    let video_id = demux.video_track_id().unwrap();

    let mut keyframes = 0;
    let mut total = 0;
    let mut last_pts = None;
    while let Some(sample) = demux.read_sample(video_id).unwrap() {
        total += 1;
        if sample.is_keyframe {
            keyframes += 1;
        }
        // OBU stream: first byte's forbidden bit (0x80) must be clear.
        let first = sample.buffer.as_bytes()[0];
        assert_eq!(first & 0x80, 0, "OBU header forbidden bit clear");
        if let Some(last) = last_pts {
            assert!(sample.pts_ns > last, "monotonic PTS");
        }
        last_pts = Some(sample.pts_ns);
    }
    assert_eq!(total, 10, "all fixture frames");
    assert!(keyframes >= 1, "at least the leading keyframe is flagged");
}

/// The recovered Opus track decodes end-to-end when the codec feature is on.
#[cfg(feature = "opus")]
#[test]
fn opus_track_decodes() {
    use parallax::elements::OpusDecoder;
    use parallax::elements::codec::AudioDecoder;

    let mut demux = open();
    let audio_id = demux.audio_track_id().unwrap();
    let info = demux.track(audio_id).unwrap().audio_info.clone().unwrap();
    let mut dec = OpusDecoder::new(info.sample_rate, info.channels as u32).unwrap();

    let mut samples_out = 0usize;
    while let Some(sample) = demux.read_sample(audio_id).unwrap() {
        let decoded = dec.decode(sample.buffer.as_bytes()).unwrap();
        samples_out += decoded.samples_per_channel;
    }
    // ~1 s of audio at 48 kHz (minus priming).
    assert!(
        samples_out > 40_000,
        "decoded ~1s of PCM, got {samples_out} samples/ch"
    );
}

/// The recovered AV1 track decodes end-to-end when the codec feature is on:
/// OBUs straight into dav1d, display-ordered output with carried PTS and
/// packed I420 geometry in metadata.
#[cfg(feature = "av1-decode")]
#[test]
fn av1_track_decodes() {
    use parallax::element::Transform;
    use parallax::elements::Dav1dDecoder;

    let mut demux = open();
    let video_id = demux.video_track_id().unwrap();
    let mut dec = Dav1dDecoder::new().unwrap();

    let mut out = Vec::new();
    while let Some(sample) = demux.read_sample(video_id).unwrap() {
        if let Some(buf) = dec.transform(sample.buffer).unwrap().into_single() {
            out.push(buf);
        }
    }
    for buf in dec.flush().unwrap() {
        out.push(buf);
    }

    assert_eq!(out.len(), 10, "all fixture frames decoded");
    let mut last = None;
    for buf in &out {
        let dims = buf.metadata().video_dims().unwrap();
        assert_eq!((dims.0, dims.1), (64, 64));
        assert_eq!(buf.as_bytes().len(), 64 * 64 * 3 / 2, "packed I420");
        let pts = buf.metadata().pts.nanos();
        if let Some(last) = last {
            assert!(pts > last, "display-ordered carried PTS");
        }
        last = Some(pts);
    }
}

/// A seek drops the pictures dav1d holds and the metadata waiting for them
/// (#832): the end of the stream after it gives the pictures decoded since,
/// described by the packets sent since.
#[cfg(feature = "av1-decode")]
#[test]
fn a_seek_drops_what_dav1d_holds() {
    use parallax::element::Transform;
    use parallax::elements::Dav1dDecoder;
    use parallax::event::Event;

    // Frame threading is what makes dav1d hold pictures back.
    let mut dec = Dav1dDecoder::new()
        .and_then(|dec| dec.with_threads(4))
        .and_then(|dec| dec.with_max_frame_delay(4))
        .unwrap();
    // The fixture from its start, each packet marked as `stream_id`.
    let feed = |dec: &mut Dav1dDecoder, stream_id: u32| {
        let mut demux = open();
        let video_id = demux.video_track_id().unwrap();
        let mut out = Vec::new();
        while let Some(mut sample) = demux.read_sample(video_id).unwrap() {
            sample.buffer.metadata_mut().stream_id = stream_id;
            out.extend(dec.transform(sample.buffer).unwrap());
        }
        out
    };

    let before = feed(&mut dec, 1).len();
    assert!(before < 10, "the decoder holds none of its pictures back");
    assert!(dec.handle_downstream_event(Event::FlushStart).is_some());
    assert!(
        dec.flush().unwrap().is_empty(),
        "nothing from before the seek"
    );

    dec.handle_downstream_event(Event::FlushStart);
    let mut out = feed(&mut dec, 2);
    out.extend(dec.flush().unwrap());
    assert_eq!(out.len(), 10);
    assert!(out.iter().all(|b| b.metadata().stream_id == 2));
}

/// #194: with External negotiated, the decoder emits its dav1d Pictures
/// zero-copy — strided planes declared in metadata — and layout-directed
/// reads reconstruct EXACTLY the frames the packed Cpu path copies out.
#[cfg(feature = "av1-decode")]
#[test]
fn dav1d_external_emission_matches_packed_path() {
    use parallax::element::Transform;
    use parallax::elements::Dav1dDecoder;
    use parallax::memory::MemoryType;

    let decode_all = |external: bool| -> Vec<parallax::buffer::Buffer> {
        let mut demux = open();
        let video_id = demux.video_track_id().unwrap();
        let mut dec = Dav1dDecoder::new().unwrap();
        if external {
            dec.set_negotiated_memory(MemoryType::External);
        }
        let mut out = Vec::new();
        while let Some(sample) = demux.read_sample(video_id).unwrap() {
            if let Some(buf) = dec.transform(sample.buffer).unwrap().into_single() {
                out.push(buf);
            }
        }
        for buf in dec.flush().unwrap() {
            out.push(buf);
        }
        out
    };

    let packed = decode_all(false);
    let external = decode_all(true);
    assert_eq!(packed.len(), 10);
    assert_eq!(external.len(), 10);

    for (p, e) in packed.iter().zip(&external) {
        assert_eq!(e.memory_type(), MemoryType::External, "zero-copy emit");
        assert_eq!(p.memory_type(), MemoryType::Cpu);
        assert_eq!(p.metadata().pts, e.metadata().pts);

        let meta = e.metadata();
        let (w, h) = meta.video_dims().unwrap();
        let fmt = meta.video_pixel_format().unwrap();
        let layout = meta.plane_layout().expect("external frames declare planes");
        let mut repacked = vec![0u8; layout.required_len(fmt, w, h)];
        let n = layout
            .repack_into(e.as_bytes(), fmt, w, h, &mut repacked)
            .unwrap();
        repacked.truncate(n);
        assert_eq!(
            repacked,
            p.as_bytes(),
            "layout-directed read matches the packed path byte-exactly"
        );
    }

    // The Pictures outlive the decoder: `external` still readable here
    // (decoder dropped inside decode_all).
    assert!(external.iter().all(|b| !b.as_bytes().is_empty()));
}

/// #195: `send_data` holds the input `Buffer` zero-copy (no `to_vec`),
/// releasing it from dav1d's data-release callback. Dropping the decoder
/// joins dav1d's threads synchronously, so afterwards every input slot's
/// refcount must be back to exactly the clone this test kept.
#[cfg(feature = "av1-decode")]
#[test]
fn dav1d_releases_zero_copy_input_buffers() {
    use parallax::element::Transform;
    use parallax::elements::Dav1dDecoder;

    let mut demux = open();
    let video_id = demux.video_track_id().unwrap();
    let mut dec = Dav1dDecoder::new().unwrap();

    let mut held = Vec::new();
    while let Some(sample) = demux.read_sample(video_id).unwrap() {
        held.push(sample.buffer.clone());
        let _ = dec.transform(sample.buffer).unwrap().into_single();
    }
    dec.flush().unwrap();
    drop(dec);

    for (i, buf) in held.iter().enumerate() {
        assert_eq!(
            buf.memory().refcount(),
            1,
            "input slot {i} still pinned after decoder drop"
        );
    }
}
