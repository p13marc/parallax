//! Media-path benchmarks: demux → decode → convert, the player's hot path.
//!
//! Baseline harness for the perf pass (#137) — every media-path perf PR
//! reports before/after numbers from here.
//!
//! Run with:
//!   just bench-media
//!   # the camera gateway's stages alone: just bench-gateway
//!   # or: cargo bench --features h264,mkv-demux --bench media_path
//!
//! The codec-dependent groups are feature-gated inside the file (the bench
//! target itself carries no `required-features`, like `colorspace`).

use criterion::{Criterion, criterion_group, criterion_main};

#[cfg(feature = "h264")]
mod encoded_fixture {
    use parallax::buffer::{Buffer, MemoryHandle};
    use parallax::element::Transform;
    use parallax::elements::{H264Encoder, H264EncoderConfig};
    use parallax::memory::SharedArena;
    use parallax::metadata::Metadata;

    pub const WIDTH: u32 = 1280;
    pub const HEIGHT: u32 = 720;
    pub const FRAME_SIZE: usize = (WIDTH as usize * HEIGHT as usize * 3) / 2;
    pub const FRAMES: usize = 24;

    /// A raw I420 buffer with in-band geometry, frame `i` of a moving
    /// gradient (so inter frames have real motion to encode).
    pub fn raw_frame(arena: &SharedArena, i: usize) -> Buffer {
        arena.reclaim();
        let mut slot = arena.acquire().expect("bench arena slot");
        let data = slot.data_mut();
        let y_size = (WIDTH * HEIGHT) as usize;
        for (p, byte) in data[..y_size].iter_mut().enumerate() {
            *byte = ((p + i * 7) % 256) as u8;
        }
        for byte in data[y_size..FRAME_SIZE].iter_mut() {
            *byte = 128;
        }
        let mut metadata = Metadata::new();
        metadata.set_video_dims(WIDTH, HEIGHT, parallax::format::PixelFormat::I420);
        metadata.pts = parallax::clock::ClockTime::from_millis(i as u64 * 42);
        Buffer::new(MemoryHandle::with_len(slot, FRAME_SIZE), metadata)
    }

    /// Encode `FRAMES` frames of 720p test content to Annex-B access units.
    pub fn encoded_aus() -> Vec<Vec<u8>> {
        let arena = SharedArena::new(FRAME_SIZE, 4).expect("bench arena");
        let mut enc = H264Encoder::new(H264EncoderConfig::new()).expect("encoder");
        let mut aus = Vec::with_capacity(FRAMES);
        for i in 0..FRAMES {
            if let Some(out) = enc
                .transform(raw_frame(&arena, i))
                .expect("encode")
                .into_single()
            {
                aus.push(out.as_bytes().to_vec());
            }
        }
        for out in enc.flush().expect("encoder flush") {
            aus.push(out.as_bytes().to_vec());
        }
        assert!(!aus.is_empty(), "encoder produced access units");
        aus
    }

    /// Wrap an AU in a Buffer (arena-backed, empty metadata + pts).
    pub fn au_buffers(aus: &[Vec<u8>]) -> Vec<Buffer> {
        let max = aus.iter().map(Vec::len).max().unwrap_or(1);
        let arena = SharedArena::new(max, aus.len() + 2).expect("au arena");
        aus.iter()
            .enumerate()
            .map(|(i, au)| {
                arena.reclaim();
                let mut slot = arena.acquire().expect("au slot");
                slot.data_mut()[..au.len()].copy_from_slice(au);
                let mut metadata = Metadata::new();
                metadata.pts = parallax::clock::ClockTime::from_millis(i as u64 * 42);
                Buffer::new(MemoryHandle::with_len(slot, au.len()), metadata)
            })
            .collect()
    }
}

/// Demux the checked-in H.264+AAC MKV fixture to EOS.
#[cfg(feature = "mkv-demux")]
fn bench_demux_mkv(c: &mut Criterion) {
    use criterion::{BatchSize, Throughput};
    use parallax::element::{Demuxer, DemuxerProduce};
    use parallax::elements::demux::MkvDemux;
    use std::io::Cursor;

    const FIXTURE: &[u8] = include_bytes!("../tests/fixtures/tiny_h264_aac.mkv");

    let mut group = c.benchmark_group("media_path/demux_mkv");
    group.throughput(Throughput::Bytes(FIXTURE.len() as u64));
    group.bench_function("h264_aac_to_eos", |b| {
        b.iter_batched(
            || MkvDemux::new(Cursor::new(FIXTURE.to_vec())).expect("fixture parses"),
            |mut demux| {
                let mut buffers = 0u32;
                loop {
                    match demux.produce().expect("produce") {
                        DemuxerProduce::Routed(routed) => {
                            for (_, buf) in routed {
                                buffers += 1;
                                std::hint::black_box(buf.as_bytes().len());
                            }
                        }
                        DemuxerProduce::Eos => break,
                        other => panic!("unexpected {other:?}"),
                    }
                }
                std::hint::black_box(buffers)
            },
            BatchSize::SmallInput,
        );
    });
    group.finish();
}

/// Decode 24 encoded 720p AUs with a fresh decoder per iteration.
#[cfg(feature = "h264")]
fn bench_decode_720p(c: &mut Criterion) {
    use criterion::{BatchSize, Throughput};
    use encoded_fixture as fx;
    use parallax::element::Transform;
    use parallax::elements::H264Decoder;

    let aus = fx::encoded_aus();
    let decoded_bytes = (aus.len() * fx::FRAME_SIZE) as u64;

    let mut group = c.benchmark_group("media_path/decode_h264_720p");
    group.throughput(Throughput::Bytes(decoded_bytes));
    group.sample_size(20);
    group.bench_function("24_frames", |b| {
        b.iter_batched(
            || (H264Decoder::new().expect("decoder"), fx::au_buffers(&aus)),
            |(mut dec, buffers)| {
                let mut frames = 0u32;
                for buf in buffers {
                    if let Some(out) = dec.transform(buf).expect("decode").into_single() {
                        frames += 1;
                        std::hint::black_box(out.as_bytes().len());
                    }
                }
                for out in Transform::flush(&mut dec).expect("flush") {
                    frames += 1;
                    std::hint::black_box(out.as_bytes().len());
                }
                std::hint::black_box(frames)
            },
            BatchSize::PerIteration,
        );
    });
    group.finish();
}

/// Decode + I420→RGBA convert — the player's whole video transform chain.
#[cfg(feature = "h264")]
fn bench_decode_convert_720p(c: &mut Criterion) {
    use criterion::{BatchSize, Throughput};
    use encoded_fixture as fx;
    use parallax::converters::PixelFormat;
    use parallax::element::Transform;
    use parallax::elements::H264Decoder;
    use parallax::elements::transform::VideoConvertElement;

    let aus = fx::encoded_aus();
    let decoded_bytes = (aus.len() * fx::FRAME_SIZE) as u64;

    let mut group = c.benchmark_group("media_path/decode_convert_720p");
    group.throughput(Throughput::Bytes(decoded_bytes));
    group.sample_size(20);
    group.bench_function("24_frames_to_rgba", |b| {
        b.iter_batched(
            || {
                let convert = VideoConvertElement::new()
                    .with_input_format(PixelFormat::I420)
                    .with_output_format(PixelFormat::Rgba)
                    .with_size(fx::WIDTH, fx::HEIGHT);
                (
                    H264Decoder::new().expect("decoder"),
                    convert,
                    fx::au_buffers(&aus),
                )
            },
            |(mut dec, mut convert, buffers)| {
                let mut frames = 0u32;
                for buf in buffers {
                    if let Some(decoded) = dec.transform(buf).expect("decode").into_single()
                        && let Some(rgba) =
                            convert.transform(decoded).expect("convert").into_single()
                    {
                        frames += 1;
                        std::hint::black_box(rgba.as_bytes().len());
                    }
                }
                std::hint::black_box(frames)
            },
            BatchSize::PerIteration,
        );
    });
    group.finish();
}

/// The camera gateway's branch — decode, scale, encode — a stage at a time
/// and then together, on one thread.
///
/// A gateway watching a 1080p60 camera has 16.7 ms a frame. These say how
/// much of it each stage takes, which the pipeline cannot: there the stages
/// run on separate tasks and share cores with everything else. Throughput is
/// in frames (criterion prints `elem/s`), so every row reads against 60.
#[cfg(feature = "h264")]
mod gateway {
    use parallax::buffer::{Buffer, MemoryHandle};
    use parallax::element::Transform;
    use parallax::elements::{H264Encoder, H264EncoderConfig};
    use parallax::memory::SharedArena;
    use parallax::metadata::Metadata;

    pub const FRAMES: usize = 30;
    pub const FPS: f32 = 60.0;

    pub fn frame_size(width: u32, height: u32) -> usize {
        width as usize * height as usize * 3 / 2
    }

    /// Frame `i` of something an encoder has to work for: a textured
    /// background that pans, and a block that crosses it.
    pub fn raw_frame(arena: &SharedArena, width: u32, height: u32, i: usize) -> Buffer {
        arena.reclaim();
        let (w, h) = (width as usize, height as usize);
        let mut slot = arena.acquire().expect("bench arena slot");
        let data = slot.data_mut();
        let (luma, chroma) = data[..frame_size(width, height)].split_at_mut(w * h);
        let block = (i * 12) % w.saturating_sub(160).max(1);
        for (y, row) in luma.chunks_exact_mut(w).enumerate() {
            for (x, value) in row.iter_mut().enumerate() {
                let texture = ((x + i * 3) / 8 + y / 8) * 37 % 64;
                let inside = (block..block + 160).contains(&x) && (h / 3..h / 3 + 160).contains(&y);
                *value = if inside { 220 } else { 64 + texture as u8 };
            }
        }
        for (n, value) in chroma.iter_mut().enumerate() {
            *value = 96 + (n / (w / 2).max(1) % 64) as u8;
        }
        let mut metadata = Metadata::new();
        metadata.set_video_dims(width, height, parallax::format::PixelFormat::I420);
        metadata.pts =
            parallax::clock::ClockTime::from_nanos(i as u64 * 1_000_000_000 / FPS as u64);
        Buffer::new(
            MemoryHandle::with_len(slot, frame_size(width, height)),
            metadata,
        )
    }

    pub fn raw_frames(width: u32, height: u32) -> (SharedArena, Vec<Buffer>) {
        let arena = SharedArena::new(frame_size(width, height), FRAMES + 2).expect("bench arena");
        let frames = (0..FRAMES)
            .map(|i| raw_frame(&arena, width, height, i))
            .collect();
        (arena, frames)
    }

    /// The encoder as `examples/66_camera_gateway.rs` builds it.
    pub fn encoder(threads: u32) -> H264Encoder {
        H264Encoder::new(
            H264EncoderConfig::low_latency()
                .frame_rate(FPS)
                .bitrate(4_000_000)
                .keyframe_interval(120)
                .threads(threads),
        )
        .expect("encoder")
    }

    pub fn encoded(width: u32, height: u32) -> Vec<Vec<u8>> {
        let (_arena, frames) = raw_frames(width, height);
        let mut enc = encoder(0);
        let mut aus = Vec::new();
        for frame in frames {
            if let Some(out) = enc.transform(frame).expect("encode").into_single() {
                aus.push(out.as_bytes().to_vec());
            }
        }
        for out in enc.flush().expect("encoder flush") {
            aus.push(out.as_bytes().to_vec());
        }
        aus
    }
}

#[cfg(feature = "h264")]
fn bench_gateway(c: &mut Criterion) {
    use criterion::{BatchSize, Throughput};
    use gateway as gw;
    use parallax::converters::{PixelFormat, ScaleEngine, ScaleMode};
    use parallax::element::Transform;
    use parallax::elements::H264Decoder;
    use parallax::elements::transform::VideoScale;

    const SOURCE: (u32, u32) = (1920, 1080);
    const TARGETS: [(&str, u32, u32); 3] =
        [("720p", 1280, 720), ("540p", 960, 540), ("360p", 640, 360)];
    let frames = Throughput::Elements(gw::FRAMES as u64);

    let mut group = c.benchmark_group("gateway/decode_h264");
    group.throughput(frames.clone());
    group.sample_size(10);
    let aus = gw::encoded(SOURCE.0, SOURCE.1);
    group.bench_function("1080p", |b| {
        b.iter_batched(
            || {
                (
                    H264Decoder::new().expect("decoder"),
                    encoded_fixture::au_buffers(&aus),
                )
            },
            |(mut dec, buffers)| {
                for buf in buffers {
                    std::hint::black_box(dec.transform(buf).expect("decode").into_single());
                }
                for out in Transform::flush(&mut dec).expect("flush") {
                    std::hint::black_box(out);
                }
            },
            BatchSize::PerIteration,
        );
    });
    group.finish();

    let mut group = c.benchmark_group("gateway/scale_1080p");
    group.throughput(frames.clone());
    group.sample_size(10);
    let (_arena, source) = gw::raw_frames(SOURCE.0, SOURCE.1);
    for (name, width, height) in TARGETS {
        for (mode_name, mode) in [
            ("bilinear", ScaleMode::Bilinear),
            ("nearest", ScaleMode::NearestNeighbor),
        ] {
            let engine = ScaleEngine::new(SOURCE.0, SOURCE.1, width, height, PixelFormat::I420)
                .expect("scaler")
                .with_mode(mode);
            let mut output = vec![0u8; engine.output_size()];
            group.bench_function(format!("to_{name}_{mode_name}"), |b| {
                b.iter(|| {
                    for frame in &source {
                        engine
                            .scale(frame.as_bytes(), engine.packed_input_layout(), &mut output)
                            .expect("scale");
                    }
                    std::hint::black_box(output[0])
                });
            });
        }
    }
    // The formats a camera or a display hands over instead: NV12 (its chroma
    // is one interleaved plane) and RGBA.
    for (name, format) in [("nv12", PixelFormat::Nv12), ("rgba", PixelFormat::Rgba)] {
        let engine = ScaleEngine::new(SOURCE.0, SOURCE.1, 1280, 720, format).expect("scaler");
        let input: Vec<u8> = (0..format.buffer_size(SOURCE.0, SOURCE.1))
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        let mut output = vec![0u8; engine.output_size()];
        group.bench_function(format!("{name}_to_720p_bilinear"), |b| {
            b.iter(|| {
                for _ in 0..gw::FRAMES {
                    engine
                        .scale(&input, engine.packed_input_layout(), &mut output)
                        .expect("scale");
                }
                std::hint::black_box(output[0])
            });
        });
    }
    group.finish();

    let mut group = c.benchmark_group("gateway/encode_h264");
    group.throughput(frames.clone());
    group.sample_size(10);
    for (name, width, height, threads) in [
        ("1080p", 1920, 1080, 1),
        ("1080p_2_threads", 1920, 1080, 2),
        ("1080p_4_threads", 1920, 1080, 4),
        ("720p", 1280, 720, 1),
        ("720p_2_threads", 1280, 720, 2),
        ("540p", 960, 540, 1),
        ("360p", 640, 360, 1),
    ] {
        let (_arena, raw) = gw::raw_frames(width, height);
        group.bench_function(name, |b| {
            b.iter_batched(
                || {
                    // Running, not starting: the first frame brings the
                    // encoder (and its threads) up, and is not what a
                    // stream spends its time on.
                    let mut enc = gw::encoder(threads);
                    enc.transform(raw[0].clone()).expect("encode").into_single();
                    (enc, raw.clone())
                },
                |(mut enc, raw)| {
                    for frame in raw {
                        std::hint::black_box(enc.transform(frame).expect("encode").into_single());
                    }
                },
                BatchSize::PerIteration,
            );
        });
    }
    group.finish();

    // The whole branch as the elements run it: what one watched camera costs.
    let mut group = c.benchmark_group("gateway/branch_1080p");
    group.throughput(frames);
    group.sample_size(10);
    for (name, _, height) in TARGETS {
        group.bench_function(format!("to_{name}"), |b| {
            b.iter_batched(
                || {
                    let scale = VideoScale::new();
                    scale.control().set_max_height(height);
                    (
                        H264Decoder::new().expect("decoder"),
                        scale,
                        gw::encoder(1),
                        encoded_fixture::au_buffers(&aus),
                    )
                },
                |(mut dec, mut scale, mut enc, buffers)| {
                    for buf in buffers {
                        if let Some(decoded) = dec.transform(buf).expect("decode").into_single()
                            && let Some(scaled) =
                                scale.transform(decoded).expect("scale").into_single()
                        {
                            std::hint::black_box(
                                enc.transform(scaled).expect("encode").into_single(),
                            );
                        }
                    }
                },
                BatchSize::PerIteration,
            );
        });
    }
    group.finish();
}

fn all(c: &mut Criterion) {
    #[cfg(feature = "mkv-demux")]
    bench_demux_mkv(c);
    #[cfg(feature = "h264")]
    bench_decode_720p(c);
    #[cfg(feature = "h264")]
    bench_decode_convert_720p(c);
    #[cfg(feature = "h264")]
    bench_gateway(c);
    #[cfg(not(any(feature = "mkv-demux", feature = "h264")))]
    {
        let _ = c;
        eprintln!("media_path: enable --features h264,mkv-demux for the full suite");
    }
}

criterion_group!(benches, all);
criterion_main!(benches);
