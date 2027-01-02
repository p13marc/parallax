# Formats, Caps & Negotiation

How elements describe what they can produce/consume, how the pipeline picks formats and memory types per link, and how conversion works.

## The caps model

Caps ("capabilities") are *constraints*, resolved to concrete formats during `prepare()`.

### Constraint values

```rust
use parallax::format::CapsValue;

CapsValue::Fixed(1920u32)                 // exactly this
CapsValue::Range { min: 320, max: 3840 }  // anything in range
CapsValue::List(vec![30, 60])             // one of these (preference-ordered)
CapsValue::Any                            // unconstrained (default)
```

`intersect()` combines two constraints (Range∩Range → overlap, Fixed∩List → membership, …); `fixate()` collapses to a concrete value (Fixed → itself, Range → min, List → first).

### Format constraints

```rust
use parallax::format::{CapsValue, PixelFormat, VideoFormatCaps};

let caps = VideoFormatCaps {
    width: CapsValue::Fixed(640),
    height: CapsValue::Fixed(480),
    pixel_format: CapsValue::List(vec![PixelFormat::Yuyv, PixelFormat::Rgb24]),
    framerate: CapsValue::Any,
    ..VideoFormatCaps::any()
};
```

- `VideoFormatCaps` — width/height/pixel_format/framerate constraints + `MemoryLayout` (SIMD alignment request: `NONE`/`SSE`/`AVX`/`AVX512`).
- `AudioFormatCaps` — sample_rate/channels/sample_format constraints.
- `FormatCaps` — the union: `VideoRaw(VideoFormatCaps)`, `Video(VideoCodec)`, `AudioRaw(AudioFormatCaps)`, `Audio(AudioCodec)`, `Rtp(..)`, `MpegTs`, `Bytes`, `Any`.

Concrete counterparts (post-fixation): `VideoFormat`, `AudioFormat`, `MediaFormat`, with `PixelFormat` (I420, NV12, P010, YUYV, RGB24, RGBA, BGRA, Gray8, …), `VideoCodec` (H264/H265/VP8/VP9/AV1), `AudioCodec` (Opus/Aac/Mp3/Pcmu/Pcma), `Framerate` (rational, with `FPS_30`-style consts).

### Memory constraints

Formats are coupled with acceptable memory types — this is how zero-copy device paths are negotiated:

```rust
use parallax::format::MemoryCaps;

MemoryCaps::cpu_only()          // plain arena memory
MemoryCaps::dmabuf_only()       // DMA-BUF fds only
MemoryCaps::dmabuf_preferred()  // DMA-BUF if possible, CPU fallback
MemoryCaps::any()
```

### Element capabilities

An element advertises a **preference-ordered list** of format+memory pairs. This is the only declaration a pad has: there is no separate format-only one (the `input_caps`/`output_caps` methods and `MediaCaps` were removed in #474).

```rust
use parallax::format::{ElementMediaCaps, FormatMemoryCap, MemoryCaps};

impl Source for MyCamera {
    fn output_media_caps(&self) -> ElementMediaCaps {
        ElementMediaCaps::new(vec![
            FormatMemoryCap::new(yuyv_caps.into(), MemoryCaps::dmabuf_only()), // preferred
            FormatMemoryCap::new(yuyv_caps.into(), MemoryCaps::cpu_only()),    // fallback
            FormatMemoryCap::new(rgb_caps.into(),  MemoryCaps::cpu_only()),
        ])
    }
}
// Sinks implement input_media_caps() the same way.
```

This mirrors GStreamer's caps-with-features: multiple structures, ordered by preference.

## Negotiation

During `pipeline.prepare()`, the solver (`negotiation::NegotiationSolver`) walks each link:

1. Fetch the source pad's and sink pad's `ElementMediaCaps`.
2. Try `intersect()` — pairwise, in preference order; **first match wins**.
3. On success, `fixate` the intersection into a concrete `MediaFormat` + `MemoryType` and record it on the link (visible via `pipeline.link_format(..)` / `link_memory_type(..)`).
4. On failure, consult the `ConverterPolicy`.

Notes on scope: negotiation is **per-link** — there is no cross-link constraint propagation.

### Which axes disagree

When two elements do not intersect, the solver works out *which axes* they disagree on rather than reaching for one converter and hoping:

| Axis | Meaning | Fixed by |
|------|---------|----------|
| `FORMAT` | pixel format; sample format + channels | `videoconvert`, `audioconvert` |
| `GEOMETRY` | width, height | `videoscale` |
| `RATE` | framerate; sample rate | `audioresample` |
| `MEMORY` | CPU / GPU / DMA-BUF | `memorycopy` |

`ConvertAxes` is a bitflag set; `diff_caps(source, sink)` reports the conflict. `Any` never conflicts, and `Fixed(1920)` against `Range { 1280..=1920 }` does not either — it fixates to 1920. An audio channel count is stricter, in the direct match too: an element is never told the count a link settles on, so a source that declares several (`List([1, 6])`, a range) may deliver any of them, and the sink has to take every one or the link is a `FORMAT` conflict (#812). `Any` names no count and is checked per buffer.

`ConverterRegistry::plan()` then covers those axes with the **cheapest chain** of converters. A 1080p RGB camera into a 720p I420 encoder disagrees on two axes and gets two elements — `videoscale ! videoconvert`, in that order, because scaling down first means converting fewer pixels (an upscale converts first instead, and so does a downscale from a 10-bit format, which the scaler does not take).

If the registry cannot cover **every** conflicting axis, negotiation **fails**. It never emits a partial chain: that would leave a pipeline running and quietly wrong.

Each converter is handed a `ConversionRequest` describing both ends of the link, so it configures itself for the actual target (a sink that wants I420 gets an I420 converter, and one that lists P010 and I420 gets I420, which the converter can write). A pixel format conflict is planned only when `videoconvert` has code from one of the source's formats to one of the sink's (`VideoConvert::converts`; see [`PixelFormat` names more than can be converted](#pitfalls)): a sink that takes only P010 (#807), or only YUYV from an RGB source (#943), fails `prepare()` with an error naming what each end takes. An audio channel conflict is mixed by `audioconvert`, mono ↔ stereo, and is planned only when every count the source declares is mono or stereo and the sink takes mono or stereo (#778): any other (5.1 into stereo, or a source declaring 1 or 6 channels into a stereo sink) fails `prepare()`, since `audiodownmix`, which folds surround into stereo, is never inserted. The converter is told to read a buffer that states no format with the one channel count the source declares, or the sink's when the source leaves it open (#742); with neither, `audioconvert` refuses such a buffer if it has to mix it, and `audioresample` always, so a source that lists several counts stamps `Metadata.format` (#812). It reads it in the sample format the link delivers, unless the source declares only others (#811). Between ends that leave the sample format open, that `audioconvert` only mixes: the stream keeps its sample format (#741).

The graph is negotiated again with the chains in it, and a converter can disagree with its own neighbour: a 10-bit P010 source into a smaller sink that takes any pixel format disagrees on the size alone, so it gets a `videoscale`, and the scaler takes no 10-bit format. `prepare()` inserts what each pass finds (here a `videoconvert` in front of the scaler) until a pass finds nothing, so a prepared pipeline has no `pending_converters()`; a graph that still needs converters after four rounds fails `prepare()` naming the links (#739), and fails it again, with nothing more inserted, until it is edited (#860).

**Honest limitation**: auto-insertion only fires when the *source* side pins the property in question. `AppSrc` and most transforms declare `Any`, and `Any ∩ Fixed = Fixed` never conflicts — so no converter is needed and none is inserted. It fires for `V4l2Src`/`ScreenCaptureSrc`-rooted graphs and for `EncoderElement`, which pin geometry.

### Converter policy

```rust
use parallax::pipeline::ConverterPolicy;

// Default: Deny — prepare() fails with an error listing every attempted
// format combination and suggesting explicit converters.
pipeline.prepare()?;

// One-shot auto-insertion (logs what it inserts):
pipeline.prepare_with_auto_converters()?;

// Or change the policy:
pipeline.set_converter_policy(ConverterPolicy::Allow);
pipeline.prepare()?;
```

`Deny` is the default on purpose (the GStreamer lesson: silent auto-plugging makes pipelines hard to reason about). Explicit is better:

```rust
let p = Pipeline::parse("videotestsrc ! videoconvert ! autovideosink")?;
```

The `ConverterRegistry` (see `negotiation::builtin_registry()`) holds converter factories keyed by (format type, memory type) — **several per key**, distinguished by the axes they fix and ordered by cost: `audioconvert` (3), `videoconvert` (5), `audioresample` (8), `videoscale` (10), `memorycopy` (20). `identity` fixes no axis, so it can never be auto-inserted to "resolve" a conflict.

### DMA-BUF example

```rust
use parallax::elements::device::{V4l2Config, V4l2Src};

let config = V4l2Config { dmabuf_export: true, ..Default::default() };
let camera = V4l2Src::with_config("/dev/video0", config)?;
// camera's output_media_caps now prefer MemoryType::DmaBuf.
// If the sink accepts DmaBuf → zero-copy fd path is negotiated;
// if the sink is CPU-only → mmap+copy fallback.
```

See `examples/45_dmabuf_negotiation.rs` and `examples/17_multi_format_caps.rs`.

### External (strided) memory and plane layout (#194, #196)

`MemoryType::External` is producer-owned memory (a decoder's refcounted picture) pinned into the pipeline via `ExternalSlot`. Unlike Cpu/DmaBuf, its byte layout is producer-defined — strided planes, described per buffer:

- `Metadata::set_video_planes(w, h, fmt, PlaneLayout)` declares a strided frame; `set_video_dims` clears the layout (packed).
- `Metadata::plane_layout()` is the ONE read path: the explicit layout, else the packed one derived from `VideoRaw`. Consumers must never re-derive strides from width.
- `PlaneLayout::packed(fmt, w, h)` / `required_len` / `full_span_len` / `repack_into` / `resolved()` are the geometry toolkit (`parallax::format`).

`required_len` is the minimum a row-by-row reader needs (`offset + stride × (rows−1) + row_bytes`). **`full_span_len` is what a strided producer should actually allocate**: `offset + stride × rows`, i.e. whole rows for every plane. The SIMD colorspace backend walks planes with `chunks_exact(stride)` and silently drops a partial trailing chunk, so a frame ending tight against its last row would lose that row. Real producers already allocate this way — dav1d aligns plane heights to 128 rows, V4L2 hands out `bytesperline × height` — and a consumer that gets a short one repacks it (correct, just not zero-copy).

Negotiation treats External as **opt-in** (`MemoryType::requires_explicit_optin`): the solver fixates it only when the sink's caps name it (`MemoryCaps::external_or_cpu()`); `Caps::any()` consumers get Cpu, an `[External, Cpu]` producer packs itself for a cpu-only sink (Direct link, no converter), and an External-ONLY producer gets a `memorycopy` repack inserted, which names External on its input so that the pass negotiating the graph with it in place does not ask for another (#739). Since #196 the raw-video transforms and the software encoders **read** strided input instead of refusing it: `VideoConvertElement` and `VideoScale` declare `external_or_cpu()` on their input (packed `cpu_only()` on their output — they always write into an arena slot), and `EncoderElement` does too whenever its wrapped encoder answers `VideoEncoder::accepts_strided_input()`. Strided layouts never cross IPC.

Producers today: `Dav1dDecoder` (emits External when negotiated), `ExternalTestSrc` (`elements::testing`). Consumers: `AutoVideoSink` with the wgpu backend (uploads with real `bytes_per_row`) and with the CPU backend (converts in place), `VideoConvertElement`, `VideoScale`, and `EncoderElement` around openh264/rav1e/v4l2-m2m.

### Colorimetry and display geometry (#265, #266)

Two more things travel per buffer, next to the plane layout and for the same reason — `MediaFormat::compatible` compares `VideoRaw` by whole-struct equality, so anything added there becomes a negotiation axis:

- `Metadata::set_color_info(ColorInfo)` / `color_info()` — matrix, range, primaries and transfer, each an enum whose discriminants **are** the H.273 / ISO 23091-4 codes. So a container's number, the wire code and the Rust value are one number.
- `Metadata::set_display_geometry(DisplayGeometry)` / `display_geometry()` — pixel aspect ratio and rotation.

Every axis has an `Unspecified` variant meaning *nothing was said*, which is not the same as *assume the default*: `video::color::matrix_for_height` is still the fallback a consumer applies (≥720 lines → BT.709), and `ColorInfo::matrix_or` is how a declaration outranks it.

**Where it comes from.** MKV's `Colour` element and `DisplayWidth`/`DisplayHeight`; MP4's `colr` and `pasp` boxes (read for every visual sample entry, not just the two codecs whose configuration record the demuxer already wanted — H.264's VUI is parsed nowhere in this tree, so `avc1`'s container boxes are the only source it has) and the `tkhd` display matrix; dav1d's sequence header; libvpx's `vpx_image_t.cs`/`.range`. Container-side values ride the **encoded** buffer, and every decoder inherits its input's `Metadata`, so they reach the raw frame for free. A decoder that reads its own bitstream merges **per axis** (`ColorInfo::or`) rather than replacing wholesale: AV1 routinely signals a matrix and nothing else, and whole-struct precedence would erase the container's answer for the rest.

**One thing it deliberately does not cover.** H.264's VUI — openh264 exposes nothing about colour, so reading it means a net-new SPS parser, and H.264 arrives in MP4 or MKV.

**MKV rotation** is the track's `Projection` roll. `matroska-demuxer` does not model that element, so `MkvDemux` reads it off the raw file beside the cues (`mkv_cues::scan_rotations`): a roll within half a degree of a right angle is a `Rotation` — counter-clockwise in the file, clockwise in the type — and anything else is not one. It agrees with the MP4 reader on what ffmpeg writes for the same display matrix.

**Where it is applied.** `video::fit::display_rect` is the one function every presenter calls: it applies the aspect ratio and the rotation's axis swap, then letterboxes. `video::color` owns the conversion numbers, and the GPU shader, the SIMD converter arm and the scalar converter arm are each pinned to it by test rather than to each other. The softbuffer fallback honours the aspect ratio but draws rotated content upright, with one warning per run — a per-pixel software rotate is not worth writing for a path the GPU already covers.

## Converters

The real conversion engines live in `parallax::converters` (the pipeline elements `VideoConvertElement`/`AudioConvertElement`/`AudioResampleElement` wrap them):

### VideoConvert (colorspace)

```rust
use parallax::converters::{PixelFormat, VideoConvert};

let conv = VideoConvert::new(PixelFormat::I420, PixelFormat::Rgba, 1920, 1080)?;
conv.convert(&yuv_in, &mut rgba_out)?;
```

Supported directions: I420/NV12/YUYV/UYVY → RGB24/RGBA/BGR24/BGRA (UYVY: RGB24/RGBA only); RGB24/RGBA/BGR24/BGRA → I420/NV12; **YUYV/UYVY → I420/NV12** (the path a webcam takes to an encoder); **I420 ↔ NV12**; RGB↔BGR swizzles; alpha add/remove; Gray8 → RGB24/RGBA. Nothing is converted *to* YUYV, UYVY or Gray8. `VideoConvert::converts(input, output)` answers for a pair, and `VideoConvert::new` refuses the pairs it says no to (#943).

**10-bit is read, not written** (#324): `I420_10Le` (dav1d's 10-bit output — ten bits in the low bits of each little-endian word) and `P010` (ten bits in the high bits) → I420 or NV12, either layout from either, a rounded division by four with no colour maths (limited range's 64..=940 is 16..=235 exactly); and both → RGB24/RGBA/BGR24/BGRA through the depth-general reference `video::color::yuv_to_rgb_at`. Nothing writes 10-bit, and `ScaleEngine` refuses it at construction — convert first. `PixelFormat::CONVERTIBLE` stays the nine 8-bit formats the converter reads and the scaler resizes; `HIGH_BIT_DEPTH` names the two read-only ones and `eight_bit()` maps each to its 8-bit layout. This is a downshift, not HDR: a PQ or HLG stream plays with its transfer function unapplied.

Colour matrices: BT.601, BT.709 and BT.2020 non-constant luminance, in limited or full range — taken from `VideoConvert::with_color_info` when the stream declared it, else guessed from the height. Before #265 the SIMD arm assumed BT.601 limited and the scalar arm assumed BT.601 *full*, so the same crate converted the same frame two different ways depending on one non-default feature flag.

The YUV→YUV directions carry no colour-space maths — they de-interleave and subsample chroma (4:2:2 → 4:2:0 averages the two source rows) — so they are both cheaper and more accurate than routing through RGB.

**SIMD**: with feature `simd-colorspace`, conversions route through the `yuv` crate (runtime-detected AVX-512/AVX2/SSE4.1/NEON — ~0.9 ms for 1080p I420→RGBA). Without it, a scalar fallback is used. Request aligned buffers via `MemoryLayout::AVX` in caps (arena constructors `SharedArena::new_avx`/`new_avx512`).

```bash
cargo bench --features simd-colorspace --bench colorspace   # SIMD
cargo bench --bench colorspace                              # scalar comparison
```

### Audio

- `AudioConvert` — sample-format conversion (U8/S16/S32/F32/F64, both endiannesses) with `AudioChannelMix`/`ChannelLayout` (mono, stereo, 2.1, 5.1, 7.1).
- `AudioResample` — rate conversion (`ResampleQuality::Fast` = linear, `Medium` = cubic). Pure Rust.

### ScaleEngine

Nearest-neighbor or bilinear resize of raw frames, in any of I420, NV12, RGB24, BGR24, RGBA, BGRA, Gray8, YUYV, UYVY. The `VideoScale` element wraps this engine: it reads the pixel format and geometry from each buffer's metadata and rebuilds its engine when either changes; a target equal to the source is a zero-copy passthrough.

(The YUYV/UYVY paths are low-quality by the engine's own admission — assert structure and size on them, not pixel fidelity.)

## Pitfalls

- **Geometry travels in-band, in `Metadata`.** No element takes dimensions at construction; one that cannot determine its geometry from the buffer **errors** rather than falling back to a stale constructor value. Producers stamp it with `Metadata::set_video_dims(w, h, pixel_format)`, which is the ONE representation since #160 — the old `"width"`/`"height"` custom keys carry no geometry any more. Touching `Metadata.format` directly instead loses the framerate the source negotiated.
- **`PixelFormat` names more than can be converted.** There is one enum, `format::PixelFormat` (15 variants; `converters::PixelFormat` is the same type, re-exported). The converters have code for 11 of them: `PixelFormat::CONVERTIBLE` is the nine an element should advertise on its input (the converter writes six of them: not YUYV, UYVY or Gray8), `PixelFormat::HIGH_BIT_DEPTH` the two 10-bit formats that are input-only, and `is_convertible()` says whether a format is either. `VideoConvert::new` and `ScaleEngine::new` refuse anything else with an error naming the format. `SampleFormat` is one enum as well: nine variants with the byte order in the name (`U8`, `S16Le`/`S16Be`, `S32Le`/`S32Be`, `F32Le`/`F32Be`, `F64Le`/`F64Be`); `converters::SampleFormat` is the same type, re-exported.
- After changing element caps at runtime, call `pipeline.invalidate_negotiation()` (or check `needs_renegotiation()`).
