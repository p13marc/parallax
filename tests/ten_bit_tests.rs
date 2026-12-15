//! 10-bit video plays (#324): the containers say how deep a stream is, and a
//! 10-bit picture is brought to 8 bits by the converter, exactly.
//!
//! The fixtures (`make_av1_10bit.sh`) are one flat colour — Y=325, U=361,
//! V=961 — encoded **losslessly**, so the decoder hands back those very
//! samples and the converter's answer can be checked to the byte: a
//! rounded division by four is 81, 90, 240.

#![cfg(any(feature = "mp4-demux", feature = "mkv-demux"))]

#[cfg(feature = "mp4-demux")]
mod mp4 {
    use parallax::elements::demux::Mp4Demux;
    use std::io::Cursor;

    fn bit_depth(bytes: &[u8]) -> Option<u8> {
        let demux = Mp4Demux::new(Cursor::new(bytes.to_vec()), bytes.len() as u64).unwrap();
        let id = demux.video_track_id().unwrap();
        demux
            .track(id)
            .unwrap()
            .video_info
            .as_ref()
            .unwrap()
            .bit_depth
    }

    #[test]
    fn the_av1c_box_says_how_deep_the_stream_is() {
        assert_eq!(
            bit_depth(include_bytes!("fixtures/tiny_av1_10bit.mp4")),
            Some(10)
        );
        assert_eq!(
            bit_depth(include_bytes!("fixtures/tiny_av1_opus.mp4")),
            Some(8)
        );
        // H.264 has no record this reads; nothing is guessed.
        assert_eq!(
            bit_depth(include_bytes!("fixtures/tiny_h264_ac3.mp4")),
            None
        );
    }

    /// A `vp09` entry must carry a `vpcC`, and it states the depth.
    #[test]
    fn the_vpcc_box_says_how_deep_the_stream_is() {
        assert_eq!(
            bit_depth(include_bytes!("fixtures/tiny_vp9_10bit.mp4")),
            Some(10)
        );
    }
}

#[cfg(feature = "mkv-demux")]
mod mkv {
    use parallax::elements::demux::MkvDemux;
    use std::io::Cursor;

    fn bit_depth(bytes: &[u8]) -> Option<u8> {
        let demux = MkvDemux::new(Cursor::new(bytes.to_vec())).unwrap();
        demux
            .video_track()
            .unwrap()
            .video_info
            .as_ref()
            .unwrap()
            .bit_depth
    }

    #[test]
    fn the_codec_private_says_how_deep_the_stream_is() {
        assert_eq!(
            bit_depth(include_bytes!("fixtures/tiny_av1_10bit.mkv")),
            Some(10)
        );
        assert_eq!(
            bit_depth(include_bytes!("fixtures/tiny_h264_aac.mkv")),
            None
        );
    }

    /// WebM's VP9 states its depth nowhere but in its keyframes — ffmpeg
    /// writes no `CodecPrivate` and no `BitsPerChannel` — so the first
    /// frame's header is read for it, and an 8-bit stream says 8 (#324).
    #[test]
    fn a_vp9_keyframe_says_how_deep_the_stream_is() {
        assert_eq!(
            bit_depth(include_bytes!("fixtures/tiny_vp9_10bit.webm")),
            Some(10)
        );
        assert_eq!(
            bit_depth(include_bytes!("fixtures/tiny_vp9_opus.webm")),
            Some(8)
        );
    }
}

#[cfg(all(feature = "mp4-demux", feature = "av1-decode"))]
mod decode {
    use parallax::buffer::Buffer;
    use parallax::element::Transform;
    use parallax::elements::Dav1dDecoder;
    use parallax::elements::demux::Mp4Demux;
    use parallax::elements::transform::VideoConvertElement;
    use parallax::format::{ColorMatrix, ColorRange, PixelFormat};
    use parallax::memory::MemoryType;
    use std::io::Cursor;

    const FIXTURE: &[u8] = include_bytes!("fixtures/tiny_av1_10bit.mp4");
    const SAMPLES: (u16, u16, u16) = (325, 361, 961);

    /// Every decoded frame, from dav1d's own pictures (`external`) or copied
    /// out packed.
    fn decoded(external: bool) -> Vec<Buffer> {
        let mut demux = Mp4Demux::new(Cursor::new(FIXTURE.to_vec()), FIXTURE.len() as u64).unwrap();
        let id = demux.video_track_id().unwrap();
        let mut dec = Dav1dDecoder::new().unwrap();
        if external {
            dec.set_negotiated_memory(MemoryType::External);
        }
        let mut out = Vec::new();
        while let Some(sample) = demux.read_sample(id).unwrap() {
            out.extend(dec.transform(sample.buffer).unwrap().into_single());
        }
        for buf in dec.flush().unwrap() {
            out.push(buf);
        }
        assert_eq!(out.len(), 10, "every frame of the fixture");
        out
    }

    fn convert(frame: Buffer, to: PixelFormat) -> Buffer {
        VideoConvertElement::new()
            .with_output_format(to)
            .transform(frame)
            .unwrap()
            .into_single()
            .expect("a converted frame")
    }

    #[test]
    fn a_ten_bit_picture_downshifts_to_the_byte() {
        for external in [false, true] {
            for frame in decoded(external) {
                assert_eq!(
                    frame.metadata().video_pixel_format(),
                    Some(PixelFormat::I420_10Le),
                    "dav1d says what it decoded"
                );
                let eight = convert(frame, PixelFormat::I420);
                assert_eq!(
                    eight.metadata().video_pixel_format(),
                    Some(PixelFormat::I420)
                );
                let bytes = eight.as_bytes();
                let (luma, chroma) = (64 * 64, 32 * 32);
                assert_eq!(bytes.len(), luma + 2 * chroma, "packed I420");
                let (y, rest) = bytes.split_at(luma);
                let (u, v) = rest.split_at(chroma);
                assert!(
                    y.iter().all(|&s| s == 81),
                    "Y (325+2)/4, external={external}"
                );
                assert!(
                    u.iter().all(|&s| s == 90),
                    "U (361+2)/4, external={external}"
                );
                assert!(
                    v.iter().all(|&s| s == 240),
                    "V (961+2)/4, external={external}"
                );
            }
        }
    }

    /// Straight to RGB, the colour is the reference's for the samples the
    /// stream holds — in the matrix and range the stream declared.
    #[test]
    fn a_ten_bit_picture_converts_to_the_reference_colour() {
        let frame = decoded(true).remove(0);
        let color = frame
            .metadata()
            .color_info()
            .expect("the stream states its colour");
        assert_eq!(color.matrix, ColorMatrix::Bt709);
        assert_eq!(color.range, ColorRange::Limited);
        let expect = parallax::video::color::yuv_to_rgb_at(
            SAMPLES.0,
            SAMPLES.1,
            SAMPLES.2,
            10,
            ColorMatrix::Bt709,
            ColorRange::Limited,
        );
        let rgb = convert(frame, PixelFormat::Rgb24);
        for px in rgb.as_bytes().as_chunks::<3>().0 {
            for c in 0..3 {
                assert!(
                    px[c].abs_diff(expect[c]) <= 2,
                    "got {px:?}, reference {expect:?}"
                );
            }
        }
    }
}

/// VP9 Profile 2 (#324): the AV1 fixture's samples, decoded by libvpx — where
/// this system's libvpx is built with high bit depth; elsewhere the refusal
/// is what is checked, in words that say why.
#[cfg(all(feature = "mkv-demux", feature = "vpx"))]
mod vp9 {
    use parallax::buffer::Buffer;
    use parallax::element::{Demuxer, DemuxerProduce, Transform};
    use parallax::elements::VpxDecoder;
    use parallax::elements::demux::MkvDemux;
    use parallax::elements::transform::VideoConvertElement;
    use parallax::format::{ColorMatrix, ColorRange, PixelFormat};
    use parallax::memory::MemoryType;
    use std::io::Cursor;

    const FIXTURE: &[u8] = include_bytes!("fixtures/tiny_vp9_10bit.webm");
    const SAMPLES: (u16, u16, u16) = (325, 361, 961);

    /// Every decoded frame, from libvpx's own frame buffers (`external`) or
    /// copied out packed; the first error otherwise.
    fn decoded(external: bool) -> parallax::Result<Vec<Buffer>> {
        let mut demux = MkvDemux::new(Cursor::new(FIXTURE.to_vec()))
            .expect("fixture parses")
            .video_only();
        let mut dec = VpxDecoder::vp9().unwrap();
        if external {
            dec.set_negotiated_memory(MemoryType::External);
        }
        let mut out = Vec::new();
        loop {
            match demux.produce().unwrap() {
                DemuxerProduce::Routed(routed) => {
                    for (_, buf) in routed {
                        out.extend(dec.transform(buf)?.into_single());
                    }
                }
                DemuxerProduce::Eos => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(out.len(), 10, "every frame of the fixture");
        Ok(out)
    }

    fn convert(frame: Buffer, to: PixelFormat) -> Buffer {
        VideoConvertElement::new()
            .with_output_format(to)
            .transform(frame)
            .unwrap()
            .into_single()
            .expect("a converted frame")
    }

    /// `None` when this libvpx cannot decode the fixture — after checking that
    /// it says so in words that name the reason.
    fn decoded_here(external: bool) -> Option<Vec<Buffer>> {
        if VpxDecoder::decodes_high_bit_depth() {
            return Some(decoded(external).expect("a 10-bit stream decodes"));
        }
        let refused = decoded(external).expect_err("this libvpx has no high bit depth");
        let text = refused.to_string();
        assert!(
            text.contains("10-bit") && text.contains("without high bit depth"),
            "the refusal says why: {text}"
        );
        eprintln!("libvpx here is built without high bit depth; checked the refusal only");
        None
    }

    #[test]
    fn a_ten_bit_vp9_picture_downshifts_to_the_byte() {
        for external in [false, true] {
            // A libvpx without high bit depth: each path's refusal is
            // checked, and nothing more.
            let Some(frames) = decoded_here(external) else {
                continue;
            };
            for frame in frames {
                assert_eq!(
                    frame.metadata().video_pixel_format(),
                    Some(PixelFormat::I420_10Le),
                    "libvpx says what it decoded"
                );
                assert_eq!(
                    frame.memory_type() == MemoryType::External,
                    external,
                    "the path asked for is the path taken"
                );
                let eight = convert(frame, PixelFormat::I420);
                let bytes = eight.as_bytes();
                let (luma, chroma) = (64 * 64, 32 * 32);
                assert_eq!(bytes.len(), luma + 2 * chroma, "packed I420");
                let (y, rest) = bytes.split_at(luma);
                let (u, v) = rest.split_at(chroma);
                assert!(
                    y.iter().all(|&s| s == 81),
                    "Y (325+2)/4, external={external}"
                );
                assert!(
                    u.iter().all(|&s| s == 90),
                    "U (361+2)/4, external={external}"
                );
                assert!(
                    v.iter().all(|&s| s == 240),
                    "V (961+2)/4, external={external}"
                );
            }
        }
    }

    /// Straight to RGB, the colour is the reference's for the samples the
    /// stream holds, in the matrix and range the stream declared — from
    /// either path (the zero-copy one used to leave the colour off).
    #[test]
    fn a_ten_bit_vp9_picture_converts_to_the_reference_colour() {
        for external in [false, true] {
            let Some(mut frames) = decoded_here(external) else {
                continue;
            };
            let frame = frames.remove(0);
            let color = frame
                .metadata()
                .color_info()
                .expect("the stream states its colour");
            assert_eq!(color.matrix, ColorMatrix::Bt709, "external={external}");
            assert_eq!(color.range, ColorRange::Limited, "external={external}");
            let expect = parallax::video::color::yuv_to_rgb_at(
                SAMPLES.0,
                SAMPLES.1,
                SAMPLES.2,
                10,
                ColorMatrix::Bt709,
                ColorRange::Limited,
            );
            let rgb = convert(frame, PixelFormat::Rgb24);
            for px in rgb.as_bytes().as_chunks::<3>().0 {
                for c in 0..3 {
                    assert!(
                        px[c].abs_diff(expect[c]) <= 2,
                        "got {px:?}, reference {expect:?}, external={external}"
                    );
                }
            }
        }
    }
}
