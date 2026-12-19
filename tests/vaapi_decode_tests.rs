//! VA-API hardware decode integration tests (#193).
//!
//! Every test here green-skips where there is no hardware: the reference
//! device is one machine, CI's runner has no GPU, and which codecs a driver
//! offers depends on the *package* as much as the silicon (a patent-free
//! build such as Fedora's `libva-intel-media-driver` omits H.264 and HEVC on
//! a chip that has the engines).

#![cfg(all(feature = "vaapi", feature = "mkv-demux"))]

use parallax::element::{Demuxer, DemuxerProduce, Transform};
use parallax::elements::VaapiDecoder;
use parallax::elements::demux::MkvDemux;
use parallax::format::PixelFormat;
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
#[cfg(feature = "vpx")]
const VP8_VORBIS_WEBM: &[u8] = include_bytes!("fixtures/tiny_vp8_vorbis.webm");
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
/// The decoder hands over at most one buffer per call, so one that has
/// several frames ready gives them up across later calls — and whatever is
/// still held at the end comes out of `flush`, all at once.
fn drive(dec: impl Transform, webm: &[u8]) -> Vec<Frame> {
    drive_all(dec, &[webm])
}

/// [`drive`] over several files fed to one decoder back to back, as one
/// stream whose format changes at each file's first keyframe.
fn drive_all(mut dec: impl Transform, files: &[&[u8]]) -> Vec<Frame> {
    let mut frames = Vec::new();
    let push = |out: parallax::buffer::Buffer, frames: &mut Vec<Frame>| {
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
                        if let Some(out) = dec.transform(buf).expect("decode").into_single() {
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

/// On a dma-buf link the decoded surfaces travel, and the pool follows the
/// executor's budget (#575). It held the references plus six whatever the
/// graph could hold, so a link of 16 ran it dry: the decoder stalled with
/// frames to emit and nowhere to put them, its input queue filled, and the
/// run ended with "the frame pool … is too small".
#[test]
fn travelling_frames_are_reserved_by_the_budget() {
    use parallax::memory::{MemoryType, OutputBudget};

    let Some(mut dec) = vp9_hw() else { return };
    dec.set_negotiated_memory(MemoryType::DmaBuf);
    let budget = OutputBudget::new(16, 3);
    dec.set_output_budget(budget);

    // What a full link and its margin hold: the newest `budget.slots()`.
    let mut held = std::collections::VecDeque::new();
    let mut emitted = 0;
    let mut hold = |out: parallax::buffer::Buffer| {
        emitted += 1;
        held.push_back(out);
        if held.len() > budget.slots() {
            held.pop_front();
        }
    };
    for _ in 0..3 {
        let mut demux = MkvDemux::new(Cursor::new(VP9_OPUS_WEBM.to_vec()))
            .expect("fixture parses")
            .video_only();
        loop {
            match demux.produce().expect("demux") {
                DemuxerProduce::Routed(routed) => {
                    for (_, buf) in routed {
                        let out = dec
                            .transform(buf)
                            .expect("a frame pool as deep as the graph");
                        if let Some(out) = out.into_single() {
                            hold(out);
                        }
                    }
                }
                DemuxerProduce::Eos => break,
                other => panic!("unexpected {other:?}"),
            }
        }
    }
    for out in dec.flush().expect("flush") {
        hold(out);
    }
    assert_eq!(emitted, 30, "every frame of three passes");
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
    let hw_dec = match VaapiDecoder::h264() {
        Ok(dec) => dec,
        Err(e) => {
            eprintln!("skipping: no VA-API H.264 decoder here — {e}");
            return;
        }
    };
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
