//! Integration tests for media codec elements.
//!
//! These tests verify the codec elements work correctly with the pipeline system.

use parallax::buffer::{Buffer, MemoryHandle};
use parallax::memory::SharedArena;
use parallax::metadata::Metadata;

/// Shared arena for test buffer allocation
fn test_arena() -> SharedArena {
    // Use thread_local to avoid creating too many arenas
    thread_local! {
        static ARENA: SharedArena = SharedArena::new(1024 * 1024, 64)
            .expect("failed to create test arena");
    }
    ARENA.with(|a| a.clone())
}

/// Test helper to create a buffer with given data
#[allow(dead_code)]
fn create_test_buffer(data: &[u8]) -> Buffer {
    let arena = test_arena();
    let mut slot = arena.acquire().expect("failed to acquire slot from arena");
    slot.data_mut()[..data.len()].copy_from_slice(data);
    let handle = MemoryHandle::with_len(slot, data.len());
    Buffer::new(handle, Metadata::from_sequence(0))
}

/// A raw-video buffer that describes its own geometry, the way every source and
/// decoder now does. Image encoders read their size and pixel layout from here.
#[allow(dead_code)]
fn create_video_buffer(
    data: &[u8],
    width: u32,
    height: u32,
    pixel_format: parallax::format::PixelFormat,
) -> Buffer {
    let arena = test_arena();
    let mut slot = arena.acquire().expect("failed to acquire slot from arena");
    slot.data_mut()[..data.len()].copy_from_slice(data);
    let handle = MemoryHandle::with_len(slot, data.len());

    let mut metadata = Metadata::from_sequence(0);
    metadata.set_video_dims(width, height, pixel_format);
    Buffer::new(handle, metadata)
}

// ============================================================================
// PNG Codec Tests
// ============================================================================

#[cfg(feature = "image-png")]
mod png_tests {
    use super::*;
    use parallax::element::Transform;
    use parallax::elements::codec::{PngDecoder, PngEncoder};

    /// Create a simple 2x2 RGB test image
    fn create_rgb_image(width: u32, height: u32) -> Vec<u8> {
        let mut data = Vec::with_capacity((width * height * 3) as usize);
        for y in 0..height {
            for x in 0..width {
                // Create a simple gradient pattern
                data.push((x * 255 / width.max(1)) as u8); // R
                data.push((y * 255 / height.max(1)) as u8); // G
                data.push(128); // B
            }
        }
        data
    }

    /// Create a simple grayscale test image
    fn create_gray_image(width: u32, height: u32) -> Vec<u8> {
        let mut data = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                data.push(((x + y) * 255 / (width + height).max(1)) as u8);
            }
        }
        data
    }

    #[test]
    fn test_png_roundtrip_rgb() {
        // Create a test RGB image
        let width = 16;
        let height = 16;
        let raw_image = create_rgb_image(width, height);

        // Encode to PNG
        let mut encoder = PngEncoder::new();
        let input_buffer = create_video_buffer(
            &raw_image,
            width,
            height,
            parallax::format::PixelFormat::Rgb24,
        );
        let encoded = encoder
            .transform(input_buffer)
            .unwrap()
            .into_single()
            .unwrap();

        // Verify PNG signature
        let encoded_data = encoded.as_bytes();
        assert!(encoded_data.len() > 8, "PNG should have at least header");
        assert_eq!(
            &encoded_data[..8],
            &[137, 80, 78, 71, 13, 10, 26, 10],
            "Invalid PNG signature"
        );

        // Decode the PNG
        let mut decoder = PngDecoder::new();
        let decoded = decoder.transform(encoded).unwrap().into_single().unwrap();

        // Verify the decoded image matches original
        let decoded_data = decoded.as_bytes();
        assert_eq!(decoded_data.len(), raw_image.len(), "Decoded size mismatch");
        assert_eq!(decoded_data, raw_image.as_slice(), "Decoded data mismatch");
    }

    #[test]
    fn test_png_roundtrip_grayscale() {
        let width = 8;
        let height = 8;
        let raw_image = create_gray_image(width, height);

        // Encode to PNG
        let mut encoder = PngEncoder::new();
        let input_buffer = create_video_buffer(
            &raw_image,
            width,
            height,
            parallax::format::PixelFormat::Gray8,
        );
        let encoded = encoder
            .transform(input_buffer)
            .unwrap()
            .into_single()
            .unwrap();

        // Decode the PNG
        let mut decoder = PngDecoder::new();
        let decoded = decoder.transform(encoded).unwrap().into_single().unwrap();

        // Verify the decoded image matches original
        assert_eq!(decoded.as_bytes().len(), raw_image.len());
        assert_eq!(decoded.as_bytes(), raw_image.as_slice());
    }

    #[test]
    fn test_png_roundtrip_rgba() {
        let width = 4;
        let height = 4;
        let mut raw_image = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                raw_image.push((x * 64) as u8); // R
                raw_image.push((y * 64) as u8); // G
                raw_image.push(128); // B
                raw_image.push(255); // A (fully opaque)
            }
        }

        // Encode to PNG
        let mut encoder = PngEncoder::new();
        let input_buffer = create_video_buffer(
            &raw_image,
            width,
            height,
            parallax::format::PixelFormat::Rgba,
        );
        let encoded = encoder
            .transform(input_buffer)
            .unwrap()
            .into_single()
            .unwrap();

        // Decode the PNG
        let mut decoder = PngDecoder::new();
        let decoded = decoder.transform(encoded).unwrap().into_single().unwrap();

        assert_eq!(decoded.as_bytes().len(), raw_image.len());
        assert_eq!(decoded.as_bytes(), raw_image.as_slice());
    }

    #[test]
    fn test_png_encoder_compression() {
        // Create a larger image to test compression
        let width = 64;
        let height = 64;
        let raw_image = create_rgb_image(width, height);
        let raw_size = raw_image.len();

        // Encode to PNG
        let mut encoder = PngEncoder::new();
        let input_buffer = create_video_buffer(
            &raw_image,
            width,
            height,
            parallax::format::PixelFormat::Rgb24,
        );
        let encoded = encoder
            .transform(input_buffer)
            .unwrap()
            .into_single()
            .unwrap();

        // PNG should provide some compression for this pattern
        let compressed_size = encoded.as_bytes().len();

        // Note: compression ratio varies by content, but PNG should not be much larger
        // than raw for simple patterns
        assert!(
            compressed_size < raw_size * 2,
            "PNG encoding should not dramatically increase size: raw={}, compressed={}",
            raw_size,
            compressed_size
        );
    }

    #[test]
    fn test_png_decoder_invalid_data() {
        let mut decoder = PngDecoder::new();
        let invalid_buffer = create_test_buffer(b"not a valid png file");

        // Should return an error for invalid PNG data
        let result = decoder.transform(invalid_buffer);
        assert!(result.is_err(), "Should fail on invalid PNG data");
    }

    #[test]
    fn test_png_multiple_frames() {
        let width = 8;
        let height = 8;

        let mut encoder = PngEncoder::new();
        let mut decoder = PngDecoder::new();

        // Process multiple frames
        for i in 0..5 {
            let mut raw_image = vec![0u8; (width * height * 3) as usize];
            // Fill with pattern based on frame number
            for pixel in raw_image.chunks_mut(3) {
                pixel[0] = (i * 50) as u8;
                pixel[1] = (i * 40) as u8;
                pixel[2] = (i * 30) as u8;
            }

            let input_buffer = create_video_buffer(
                &raw_image,
                width,
                height,
                parallax::format::PixelFormat::Rgb24,
            );
            let encoded = encoder
                .transform(input_buffer)
                .unwrap()
                .into_single()
                .unwrap();
            let decoded = decoder.transform(encoded).unwrap().into_single().unwrap();

            assert_eq!(
                decoded.as_bytes(),
                raw_image.as_slice(),
                "Frame {} mismatch",
                i
            );
        }
    }
}

// ============================================================================
// JPEG Codec Tests
// ============================================================================

#[cfg(feature = "image-jpeg")]
mod jpeg_tests {
    use super::*;
    use parallax::element::Transform;
    use parallax::elements::codec::JpegDecoder;

    #[test]
    fn test_jpeg_decoder_creation() {
        let decoder = JpegDecoder::new();
        assert_eq!(decoder.frame_count(), 0);
    }

    #[test]
    fn test_jpeg_decoder_invalid() {
        let mut decoder = JpegDecoder::new();
        let input = create_test_buffer(b"not a jpeg file");

        let result = decoder.transform(input);
        assert!(result.is_err(), "Should fail on invalid JPEG");
    }

    #[test]
    fn test_jpeg_decoder_truncated() {
        let mut decoder = JpegDecoder::new();
        // Just a JPEG marker, truncated
        let input = create_test_buffer(&[0xFF, 0xD8, 0xFF, 0xE0]);

        let result = decoder.transform(input);
        assert!(result.is_err(), "Should fail on truncated JPEG");
    }

    #[test]
    fn test_jpeg_decoder_empty() {
        let mut decoder = JpegDecoder::new();
        let input = create_test_buffer(&[0u8; 10]);

        let result = decoder.transform(input);
        assert!(result.is_err(), "Should fail on empty/invalid data");
    }
}

// ============================================================================
// Audio Codec Tests
// ============================================================================

#[cfg(any(
    feature = "audio-flac",
    feature = "audio-mp3",
    feature = "audio-aac",
    feature = "audio-vorbis"
))]
mod audio_tests {
    use parallax::elements::codec::SymphoniaDecoder;

    #[test]
    fn test_symphonia_decoder_creation() {
        // Test creating decoder with auto-detection
        let decoder_auto = SymphoniaDecoder::new();
        assert!(decoder_auto.is_ok(), "Should create auto-detect decoder");
    }

    #[test]
    fn test_symphonia_decoder_invalid_data() {
        let mut decoder = SymphoniaDecoder::new().expect("Should create decoder");

        // The decoder buffers data and returns Ok(None) for small/unrecognized
        // inputs — it waits for more data rather than erroring.
        let result = decoder.decode_chunk(b"not audio data - this is garbage");
        assert!(result.is_ok(), "Should not error on small invalid data");
        assert!(
            result.unwrap().is_none(),
            "Should return None when data is insufficient"
        );
    }

    /// Real decode: a 0.3s 440 Hz mono MP3 generated with ffmpeg. Exercises
    /// the full probe -> track select -> decode -> interleave path of the
    /// one-shot convenience API (SymphoniaDecoder left the element system
    /// in #160 — streaming decoders are the pipeline route).
    #[cfg(feature = "audio-mp3")]
    #[test]
    fn test_symphonia_decoder_real_mp3() {
        let mut decoder =
            SymphoniaDecoder::for_format(parallax::elements::codec::SymphoniaFormat::Mp3)
                .expect("Should create decoder");
        let data = include_bytes!("fixtures/sine.mp3");

        let output = decoder.decode_chunk(data).expect("decode should not error");
        let (samples, info) = output.expect("a full MP3 file must yield decoded samples");
        assert!(!samples.is_empty(), "decoded PCM must be non-empty");
        assert_eq!(info.channels, 1, "sine fixture is mono");
    }

    #[test]
    fn test_symphonia_decoder_small_data() {
        let mut decoder = SymphoniaDecoder::new().expect("Should create decoder");

        // Below the 1024-byte probe threshold: buffered, not decoded.
        let result = decoder.decode_chunk(&[0u8; 100]);
        assert!(result.is_ok(), "Should handle small input gracefully");
        assert!(
            result.unwrap().is_none(),
            "Should return None for small input"
        );
    }
}

// ============================================================================
// AV1 Encoder Tests (requires av1-encode feature)
// ============================================================================

#[cfg(feature = "av1-encode")]
mod av1_encode_tests {
    use super::*;
    use parallax::element::Transform;
    use parallax::elements::codec::{Rav1eConfig, Rav1eEncoder};

    fn create_yuv420_frame(width: usize, height: usize) -> Vec<u8> {
        let y_size = width * height;
        let uv_size = (width / 2) * (height / 2);
        let total_size = y_size + uv_size * 2;

        let mut data = vec![0u8; total_size];

        // Fill Y plane with gradient
        for y in 0..height {
            for x in 0..width {
                data[y * width + x] = ((x + y) * 255 / (width + height)) as u8;
            }
        }

        // Fill U plane (neutral)
        for i in 0..uv_size {
            data[y_size + i] = 128;
        }

        // Fill V plane (neutral)
        for i in 0..uv_size {
            data[y_size + uv_size + i] = 128;
        }

        data
    }

    #[test]
    fn test_rav1e_encoder_creation() {
        let config = Rav1eConfig::default().speed(10).quantizer(100);

        let encoder = Rav1eEncoder::new(config);
        assert!(encoder.is_ok(), "Should create encoder");
    }

    /// #38: zero dimensions are now rejected when the *frame* declares them,
    /// because that is the only place they exist. The config carries none.
    #[test]
    fn test_rav1e_encoder_invalid_dimensions() {
        let config = Rav1eConfig::default().speed(10).quantizer(100);
        let mut encoder = Rav1eEncoder::new(config).expect("Should create encoder");

        let frame_data = create_yuv420_frame(64, 64);
        let input = create_video_buffer(&frame_data, 0, 0, parallax::format::PixelFormat::I420);

        assert!(
            encoder.transform(input).is_err(),
            "Should fail with zero dimensions"
        );
    }

    /// A frame that declares no geometry is an error, not a guess.
    #[test]
    fn test_rav1e_requires_in_band_geometry() {
        let config = Rav1eConfig::default().speed(10).quantizer(100);
        let mut encoder = Rav1eEncoder::new(config).expect("Should create encoder");

        let frame_data = create_yuv420_frame(64, 64);
        let err = encoder
            .transform(create_test_buffer(&frame_data))
            .expect_err("a frame without dimensions must be rejected");
        assert!(
            err.to_string().contains("no video dimensions"),
            "expected a geometry complaint, got: {err}"
        );
    }

    #[test]
    fn test_rav1e_encode_frame() {
        let width = 64;
        let height = 64;

        let config = Rav1eConfig::default().speed(10).quantizer(100);

        let mut encoder = Rav1eEncoder::new(config).expect("Should create encoder");

        // Create a YUV420 frame that describes its own geometry.
        let frame_data = create_yuv420_frame(width, height);
        let input = create_video_buffer(
            &frame_data,
            width as u32,
            height as u32,
            parallax::format::PixelFormat::I420,
        );

        // First frame may not produce immediate output (encoder buffering)
        let result = encoder.transform(input);
        assert!(result.is_ok(), "Should process frame without error");
    }
}

// ============================================================================
// Codec Integration Tests
// ============================================================================

#[cfg(feature = "image-png")]
mod integration_tests {
    use super::*;
    use parallax::element::Transform;
    use parallax::elements::codec::{PngDecoder, PngEncoder};

    #[test]
    fn test_encoder_decoder_pipeline() {
        // Simulate a pipeline: raw image -> PNG encode -> PNG decode -> verify
        let width = 32;
        let height = 32;

        // Create raw image data
        let mut raw_data = Vec::with_capacity((width * height * 3) as usize);
        for y in 0..height {
            for x in 0..width {
                raw_data.push((x * 8) as u8);
                raw_data.push((y * 8) as u8);
                raw_data.push(((x + y) * 4) as u8);
            }
        }

        let mut encoder = PngEncoder::new();
        let mut decoder = PngDecoder::new();

        // Process through encoder
        let input = create_video_buffer(
            &raw_data,
            width,
            height,
            parallax::format::PixelFormat::Rgb24,
        );
        let encoded = encoder.transform(input).unwrap().into_single().unwrap();

        // Process through decoder
        let decoded = decoder.transform(encoded).unwrap().into_single().unwrap();

        // Verify round-trip
        assert_eq!(decoded.as_bytes(), raw_data.as_slice());
    }

    #[test]
    fn test_streaming_encode_decode() {
        // Test streaming multiple frames through codec pipeline
        let width = 16;
        let height = 16;
        let frame_count = 10;

        let mut encoder = PngEncoder::new();
        let mut decoder = PngDecoder::new();

        for frame_idx in 0..frame_count {
            // Generate unique frame data
            let mut raw_data = vec![0u8; (width * height * 3) as usize];
            for (i, byte) in raw_data.iter_mut().enumerate() {
                *byte = ((i + frame_idx * 100) % 256) as u8;
            }

            let input = create_video_buffer(
                &raw_data,
                width,
                height,
                parallax::format::PixelFormat::Rgb24,
            );
            let encoded = encoder.transform(input).unwrap().into_single().unwrap();
            let decoded = decoder.transform(encoded).unwrap().into_single().unwrap();

            assert_eq!(
                decoded.as_bytes(),
                raw_data.as_slice(),
                "Frame {} round-trip failed",
                frame_idx
            );
        }
    }
}

// ============================================================================
// Geometry travels in-band (#38)
// ============================================================================

/// The invariant these tests pin down:
///
/// > **Geometry travels in-band, in `Metadata`. No element takes dimensions at
/// > construction. An element that cannot determine its geometry from metadata
/// > errors — it never falls back to a stale constructor value.**
///
/// Before this, elements disagreed about where geometry lived, and that
/// disagreement *was* a bug class: put a scaler upstream of an image encoder
/// constructed at the source size and it either threw "Input buffer too small"
/// when the frame shrank, or silently encoded the top-left corner of a larger
/// one.
#[cfg(feature = "image-jpeg")]
mod geometry_in_metadata {
    use super::*;
    use parallax::element::Transform;
    use parallax::elements::codec::{JpegDecoder, JpegEncoder};
    use parallax::elements::transform::VideoScale;
    use parallax::format::PixelFormat;

    fn rgb_gradient(width: u32, height: u32) -> Vec<u8> {
        let mut data = Vec::with_capacity((width * height * 3) as usize);
        for y in 0..height {
            for x in 0..width {
                data.push((x * 255 / width.max(1)) as u8);
                data.push((y * 255 / height.max(1)) as u8);
                data.push(64);
            }
        }
        data
    }

    /// The zensight preview branch, and the thing 0.2.0 could not express at all:
    /// decode a JPEG, scale it down, re-encode it. Previews were being encoded at
    /// *full source size* — a 1080p camera's thumbnail was a 1080p JPEG rendered
    /// into a 320x180 tile — because the scaler corrupted RGB (#36/#37) and the
    /// encoder's geometry was frozen at construction (#38). Neither fix alone is
    /// enough; this needs both.
    ///
    /// Note what is *not* here: no dimensions are passed to any constructor. Every
    /// element learns the geometry from the buffer it is handed.
    #[test]
    fn jpeg_decode_scale_encode_rgb_chain() {
        const SRC_W: u32 = 32;
        const SRC_H: u32 = 16;

        // A source JPEG at 32x16.
        let mut jpeg_encoder = JpegEncoder::new().with_quality(95);
        let source = create_video_buffer(
            &rgb_gradient(SRC_W, SRC_H),
            SRC_W,
            SRC_H,
            PixelFormat::Rgb24,
        );
        let jpeg = jpeg_encoder
            .transform(source)
            .unwrap()
            .into_single()
            .unwrap();

        // Decode -> the decoder stamps 32x16 Rgb24.
        let mut decoder = JpegDecoder::new();
        let decoded = decoder.transform(jpeg).unwrap().into_single().unwrap();
        assert_eq!(decoded.metadata().video_dims(), Some((SRC_W, SRC_H)));
        assert_eq!(
            decoded.metadata().video_pixel_format(),
            Some(PixelFormat::Rgb24),
            "the scaler needs to know this is RGB, not planar YUV"
        );

        // Scale to half size, in RGB, with no colourspace round-trip.
        let mut scaler = VideoScale::new();
        scaler.control().set_target(SRC_W / 2, SRC_H / 2);
        let scaled = scaler.transform(decoded).unwrap().into_single().unwrap();

        assert_eq!(scaled.metadata().video_dims(), Some((16, 8)));
        assert_eq!(
            scaled.metadata().video_pixel_format(),
            Some(PixelFormat::Rgb24),
            "scaling preserves the pixel format"
        );
        assert_eq!(scaled.len(), 16 * 8 * 3);

        // Re-encode. The encoder takes 16x8 from the buffer — it was never told a
        // size, so it cannot be encoding a stale one.
        let mut preview_encoder = JpegEncoder::new().with_quality(75);
        let preview = preview_encoder
            .transform(scaled)
            .unwrap()
            .into_single()
            .unwrap();

        let mut check = JpegDecoder::new();
        let final_frame = check.transform(preview).unwrap().into_single().unwrap();
        assert_eq!(
            final_frame.metadata().video_dims(),
            Some((16, 8)),
            "the preview must be a *small* JPEG, not a full-size one"
        );

        // And it must still look like the gradient: left darker than right.
        let px = final_frame.as_bytes();
        let left_red = px[0] as i32;
        let right_red = px[15 * 3] as i32;
        assert!(
            right_red > left_red + 40,
            "the horizontal gradient did not survive the chain \
             (left R={left_red}, right R={right_red})"
        );
    }

    /// An image encoder follows the buffer, frame by frame. Constructed once, fed
    /// two different sizes, it must encode each at its own size — where before it
    /// would have cropped the larger one to the corner or errored on the smaller.
    #[test]
    fn image_encoder_geometry_follows_the_buffer() {
        let mut encoder = JpegEncoder::new();
        let mut decoder = JpegDecoder::new();

        for (w, h) in [(32u32, 16u32), (16, 8), (48, 24)] {
            let raw = create_video_buffer(&rgb_gradient(w, h), w, h, PixelFormat::Rgb24);
            let jpeg = encoder.transform(raw).unwrap().into_single().unwrap();
            let decoded = decoder.transform(jpeg).unwrap().into_single().unwrap();

            assert_eq!(
                decoded.metadata().video_dims(),
                Some((w, h)),
                "encoder did not follow the buffer to {w}x{h}"
            );
        }
    }

    /// A YUV frame handed to an image encoder means someone forgot a
    /// VideoConvertElement. It used to be encoded as if its planes were
    /// interleaved RGB — garbage, silently. Say so instead.
    #[test]
    fn an_image_encoder_rejects_yuv_input() {
        let yuv = create_video_buffer(&vec![128u8; 16 * 16 * 3 / 2], 16, 16, PixelFormat::I420);

        let err = JpegEncoder::new().transform(yuv).unwrap_err().to_string();
        assert!(
            err.contains("I420"),
            "the error must name the format: {err}"
        );
        assert!(
            err.contains("VideoConvertElement"),
            "the error must say how to fix it: {err}"
        );
    }

    /// No geometry, no encode. There is no constructor value left to fall back to,
    /// and inventing one produces sheared or truncated pictures.
    #[test]
    fn an_image_encoder_without_geometry_errors() {
        let bare = create_test_buffer(&[0u8; 768]);

        let err = JpegEncoder::new().transform(bare).unwrap_err().to_string();
        assert!(
            err.contains("no video dimensions"),
            "unhelpful error: {err}"
        );
        assert!(err.contains("set_video_dims"), "unhelpful error: {err}");
    }
}

// ============================================================================
// Streaming Vorbis decoder (#126)
// ============================================================================

#[cfg(all(feature = "audio-vorbis", feature = "mkv-demux"))]
mod vorbis_streaming_tests {
    use parallax::element::{Demuxer, DemuxerProduce};
    use parallax::elements::VorbisDecoder;
    use parallax::elements::codec::AudioDecoder;
    use parallax::elements::demux::MkvDemux;
    use std::io::Cursor;

    const VP8_VORBIS_WEBM: &[u8] = include_bytes!("fixtures/tiny_vp8_vorbis.webm");

    /// Decode the Vorbis track demuxed from the WebM fixture: headers from
    /// CodecPrivate, packets straight from the container.
    #[test]
    fn decodes_demuxed_vorbis_track() {
        let mut demux = MkvDemux::new(Cursor::new(VP8_VORBIS_WEBM.to_vec())).unwrap();
        let track = demux.audio_track().unwrap();
        let private = track
            .audio_info
            .as_ref()
            .unwrap()
            .codec_private
            .clone()
            .expect("Xiph-laced CodecPrivate");
        let declared_rate = track.audio_info.as_ref().unwrap().sample_rate;

        let mut dec = VorbisDecoder::from_codec_private(&private).unwrap();
        assert_eq!(dec.output_sample_rate(), declared_rate);
        assert_eq!(dec.output_channels(), 1, "mono sine fixture");

        let mut samples_out = 0usize;
        loop {
            match demux.produce().unwrap() {
                DemuxerProduce::Routed(routed) => {
                    for (pad, buf) in routed {
                        if pad.0 != 1 {
                            continue; // audio pad only
                        }
                        let out = dec.decode(buf.as_bytes()).unwrap();
                        samples_out += out.samples_per_channel;
                        if out.samples_per_channel > 0 {
                            assert_eq!(out.sample_rate, declared_rate);
                            assert_eq!(
                                out.data.len(),
                                out.samples_per_channel * out.channels as usize * 4,
                                "interleaved f32 bytes"
                            );
                        }
                    }
                }
                DemuxerProduce::Eos => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        // ~1 s of audio at 44.1 kHz.
        assert!(
            samples_out > 30_000,
            "decoded ~1s of PCM, got {samples_out} samples/ch"
        );
    }
}

// ============================================================================
// Streaming MPEG audio and FLAC decoders (#323)
// ============================================================================

/// How much of `samples` (one channel) is the tone at `hz`, by Goertzel
/// against the total energy: near 1 for a clean tone.
#[cfg(any(
    all(feature = "audio-mp3", feature = "mkv-demux"),
    all(feature = "audio-mp3", feature = "mpeg-ts"),
    all(feature = "audio-flac", feature = "mkv-demux")
))]
fn tone_share(samples: &[f32], rate: u32, hz: f64) -> f64 {
    let w = 2.0 * std::f64::consts::PI * hz / f64::from(rate);
    let (mut s1, mut s2) = (0.0f64, 0.0f64);
    for &x in samples {
        let s0 = f64::from(x) + 2.0 * w.cos() * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    let power = s1 * s1 + s2 * s2 - 2.0 * w.cos() * s1 * s2;
    let energy: f64 = samples.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    2.0 * power / (samples.len() as f64 * energy)
}

/// One channel of interleaved little-endian f32 bytes.
#[cfg(any(
    all(feature = "audio-mp3", feature = "mkv-demux"),
    all(feature = "audio-mp3", feature = "mpeg-ts"),
    all(feature = "audio-flac", feature = "mkv-demux")
))]
fn channel(bytes: &[u8], channels: usize, which: usize) -> Vec<f32> {
    bytes
        .chunks_exact(4 * channels)
        .map(|frame| f32::from_le_bytes(frame[4 * which..4 * which + 4].try_into().unwrap()))
        .collect()
}

#[cfg(all(feature = "audio-mp3", feature = "mkv-demux"))]
mod mp3_streaming_tests {
    use super::{channel, tone_share};
    use parallax::element::{Demuxer, DemuxerProduce};
    use parallax::elements::Mp3Decoder;
    use parallax::elements::codec::AudioDecoder;
    use parallax::elements::demux::{MkvCodec, MkvDemux};
    use std::io::Cursor;

    /// 1 s of a 1 kHz tone, 44.1 kHz stereo, LAME at 96 kbit/s, beside ten
    /// 64×64 H.264 pictures (the player needs one to play the file).
    const MP3_MKV: &[u8] = include_bytes!("fixtures/tiny_mp3.mkv");

    /// The track's blocks, as the demuxer hands them over.
    fn blocks() -> Vec<Vec<u8>> {
        let mut demux = MkvDemux::new(Cursor::new(MP3_MKV.to_vec())).unwrap();
        assert_eq!(demux.audio_track().unwrap().codec, MkvCodec::Mp3);
        let mut blocks = Vec::new();
        loop {
            match demux.produce().unwrap() {
                DemuxerProduce::Routed(routed) => blocks.extend(
                    routed
                        .into_iter()
                        .filter(|(pad, _)| pad.0 == 1)
                        .map(|(_, buffer)| buffer.as_bytes().to_vec()),
                ),
                DemuxerProduce::Eos => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        blocks
    }

    fn decode_all(decoder: &mut Mp3Decoder, input: impl IntoIterator<Item = Vec<u8>>) -> Vec<u8> {
        let mut pcm = Vec::new();
        for chunk in input {
            let out = decoder.decode(&chunk).unwrap();
            if out.samples_per_channel > 0 {
                assert_eq!((out.sample_rate, out.channels), (44_100, 2));
            }
            pcm.extend_from_slice(&out.data);
        }
        while let Some(out) = decoder.flush().unwrap() {
            pcm.extend_from_slice(&out.data);
        }
        pcm
    }

    /// A demuxed MP3 track decodes with nothing handed over: every frame's
    /// header says what it is.
    #[test]
    fn a_demuxed_mp3_track_decodes_to_its_tone() {
        let mut decoder = Mp3Decoder::new();
        let pcm = decode_all(&mut decoder, blocks());
        assert_eq!(decoder.output_sample_rate(), 44_100);
        assert_eq!(decoder.frames_dropped(), 0);
        let left = channel(&pcm, 2, 0);
        // A second, plus the encoder's delay and padding.
        assert!(
            (44_100..44_100 + 3 * 1152).contains(&left.len()),
            "{} samples",
            left.len()
        );
        // Past the encoder's priming.
        let share = tone_share(&left[4096..40_000], 44_100, 1000.0);
        assert!(share > 0.95, "1 kHz is {share:.3} of the signal");
    }

    /// The same bytes cut anywhere — a PES boundary falls where it falls —
    /// decode to the same samples: a cut frame waits for the rest.
    #[test]
    fn frames_cut_across_buffers_decode_the_same() {
        let whole = decode_all(&mut Mp3Decoder::new(), blocks());
        let stream = blocks().concat();
        for size in [1, 7, 333, 4096] {
            let chunks = stream.chunks(size).map(<[u8]>::to_vec);
            let cut = decode_all(&mut Mp3Decoder::new(), chunks);
            assert!(cut == whole, "cut every {size} bytes, the samples differ");
        }
    }

    /// `mp3dec` is a pipeline-string name: an elementary MP3 file, read in
    /// whatever chunks `filesrc` reads, decodes through it.
    #[tokio::test]
    async fn mp3dec_decodes_an_elementary_stream_named_in_a_pipeline_string() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("tone.mp3");
        let output = dir.path().join("tone.f32");
        std::fs::write(&input, blocks().concat()).unwrap();

        let mut pipeline = parallax::pipeline::Pipeline::parse(&format!(
            "filesrc location={} ! mp3dec ! filesink location={}",
            input.display(),
            output.display()
        ))
        .unwrap();
        pipeline.run().await.unwrap();

        let pcm = std::fs::read(&output).unwrap();
        assert_eq!(pcm, decode_all(&mut Mp3Decoder::new(), blocks()));
        let share = tone_share(&channel(&pcm, 2, 1)[4096..40_000], 44_100, 1000.0);
        assert!(share > 0.95, "1 kHz is {share:.3} of the signal");
    }

    /// Bytes ahead of the first frame — an ID3 tag, the end of a frame the
    /// stream was joined after — are skipped, not decoded.
    #[test]
    fn what_precedes_the_first_frame_is_skipped() {
        let mut decoder = Mp3Decoder::new();
        let mut input = b"ID3\x04\x00\x00\x00\x00\x00\x0a0123456789".to_vec();
        input.extend(blocks().concat());
        let pcm = decode_all(&mut decoder, [input]);
        assert_eq!(decoder.bytes_skipped(), 20);
        assert_eq!(pcm, decode_all(&mut Mp3Decoder::new(), blocks()));
    }
}

#[cfg(all(feature = "audio-mp3", feature = "mpeg-ts"))]
mod mp2_in_ts_tests {
    use super::{channel, tone_share};
    use parallax::elements::codec::AudioDecoder;
    use parallax::elements::{Mp3Decoder, TsDemux, TsStreamType};

    /// 1 s of a 1 kHz tone, MPEG-1 Layer II, 48 kHz stereo, in a transport
    /// stream beside ten H.264 pictures — the broadcast case.
    const MP2_TS: &[u8] = include_bytes!("fixtures/tiny_mp2.ts");

    /// Every audio frame of the fixture, demuxed: one buffer each.
    fn frames() -> Vec<parallax::elements::TsFrame> {
        let mut demux = TsDemux::new();
        let mut units = demux.push(MP2_TS).unwrap();
        units.extend(demux.flush());
        units.retain(|unit| unit.stream_type == TsStreamType::MpegAudio);
        units
    }

    /// A PES carries several frames and may end inside one; out comes one
    /// buffer per frame, header on, stamped by counting samples from the PES
    /// timestamp — which belongs to the first frame that *starts* in the
    /// packet, so a frame finished out of the carried bytes keeps the time
    /// it started at.
    #[test]
    fn frames_cut_across_pes_packets_leave_one_buffer_each_at_their_own_time() {
        use parallax::clock::ClockTime;
        use parallax::codec::mpa::MpaHeader;
        use parallax::elements::mux::{TsMux, TsMuxConfig, TsMuxStreamType, TsMuxTrack};
        use parallax::format::{AudioCodec, MediaFormat};

        let sent: Vec<Vec<u8>> = frames()
            .iter()
            .map(|f| f.buffer.as_bytes().to_vec())
            .take(20)
            .collect();
        for frame in &sent {
            let header = MpaHeader::parse(frame).expect("one buffer, one frame");
            assert_eq!(header.frame_len, frame.len());
        }
        let frame_ns = 1152 * 1_000_000_000 / 48_000u64;
        let stream = sent.concat();
        let starts: Vec<usize> = sent
            .iter()
            .scan(0, |at, f| {
                let here = *at;
                *at += f.len();
                Some(here)
            })
            .collect();

        const PID: u16 = 258;
        let mut mux = TsMux::new(
            TsMuxConfig::new().add_track(TsMuxTrack::new(PID, TsMuxStreamType::MpegAudio).audio()),
        );
        let t0 = 900_000_000u64;
        let mut ts = Vec::new();
        // Packets of 1000 bytes: never on a frame boundary (576-byte frames).
        for (n, pes) in stream.chunks(1000).enumerate() {
            let begin = n * 1000;
            let first = starts.iter().position(|&s| s >= begin);
            let pts = first.map(|i| ClockTime::from_nanos(t0 + i as u64 * frame_ns));
            ts.extend(mux.write_pes(PID, pes, pts, None).unwrap());
        }

        let mut demux = TsDemux::new();
        let mut got = Vec::new();
        for chunk in ts.chunks(777) {
            got.extend(demux.push(chunk).unwrap());
        }
        got.extend(demux.flush());
        got.retain(|unit| unit.stream_type == TsStreamType::MpegAudio);

        assert_eq!(got.len(), sent.len(), "each frame whole, once");
        for (i, frame) in got.iter().enumerate() {
            assert_eq!(frame.buffer.as_bytes(), sent[i], "frame {i}");
            let meta = frame.buffer.metadata();
            assert_eq!(meta.format, Some(MediaFormat::Audio(AudioCodec::Mp3)));
            assert_eq!(meta.duration.nanos(), frame_ns);
            let want = t0 + i as u64 * frame_ns;
            assert!(
                meta.pts.nanos().abs_diff(want) <= 1_000_000_000 / 90_000 + 1,
                "frame {i} at {} ns, want {want}",
                meta.pts.nanos()
            );
        }
    }

    #[test]
    fn layer_two_from_a_transport_stream_decodes_to_its_tone() {
        let units = frames();
        assert!(!units.is_empty());

        let mut decoder = Mp3Decoder::new();
        let mut pcm = Vec::new();
        for unit in &units {
            pcm.extend(decoder.decode(unit.buffer.as_bytes()).unwrap().data);
        }
        while let Some(out) = decoder.flush().unwrap() {
            pcm.extend(out.data);
        }
        assert_eq!(
            (decoder.output_sample_rate(), decoder.output_channels()),
            (48_000, 2)
        );
        let right = channel(&pcm, 2, 1);
        assert!(
            (47_000..50_000).contains(&right.len()),
            "{} samples",
            right.len()
        );
        let share = tone_share(&right[2048..46_000], 48_000, 1000.0);
        assert!(share > 0.95, "1 kHz is {share:.3} of the signal");
    }
}

#[cfg(all(feature = "audio-flac", feature = "mkv-demux"))]
mod flac_streaming_tests {
    use super::{channel, tone_share};
    use parallax::element::{Demuxer, DemuxerProduce};
    use parallax::elements::FlacDecoder;
    use parallax::elements::codec::AudioDecoder;
    use parallax::elements::demux::{MkvCodec, MkvDemux};
    use std::io::Cursor;

    /// 1 s of a 1 kHz tone, 48 kHz mono, 16-bit FLAC, beside ten pictures.
    const FLAC_MKV: &[u8] = include_bytes!("fixtures/tiny_flac.mkv");

    #[test]
    fn a_demuxed_flac_track_decodes_to_every_sample_of_its_tone() {
        let mut demux = MkvDemux::new(Cursor::new(FLAC_MKV.to_vec())).unwrap();
        let track = demux.audio_track().unwrap();
        assert_eq!(track.codec, MkvCodec::Flac);
        let private = track
            .audio_info
            .as_ref()
            .unwrap()
            .codec_private
            .clone()
            .expect("A_FLAC carries its metadata in CodecPrivate");
        let mut decoder = FlacDecoder::from_codec_private(&private).unwrap();
        assert_eq!(
            (decoder.output_sample_rate(), decoder.output_channels()),
            (48_000, 1)
        );

        let mut pcm = Vec::new();
        loop {
            match demux.produce().unwrap() {
                DemuxerProduce::Routed(routed) => {
                    for (pad, buffer) in routed {
                        if pad.0 == 1 {
                            pcm.extend(decoder.decode(buffer.as_bytes()).unwrap().data);
                        }
                    }
                }
                DemuxerProduce::Eos => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        let samples = channel(&pcm, 1, 0);
        // Lossless, and no priming: exactly the second that was encoded.
        assert_eq!(samples.len(), 48_000);
        let share = tone_share(&samples, 48_000, 1000.0);
        assert!(share > 0.999, "1 kHz is {share:.4} of the signal");
        // ffmpeg's sine source is at 1/8 of full scale.
        let peak = samples.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!((peak - 0.125).abs() < 0.002, "peak {peak}");
    }
}
