//! Video format conversion element.
//!
//! Converts between pixel formats (e.g., YUYV -> RGBA for display).

use crate::buffer::{Buffer, MemoryHandle};
use crate::converters::{ColorInfo, PixelFormat, VideoConvert};
use crate::element::{Output, Transform};
use crate::error::{Error, Result};
use crate::format::PlaneLayout;
use crate::memory::MemoryType;
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::Metadata;

/// Video format conversion element.
///
/// This element converts video frames between pixel formats. It's commonly
/// used to convert camera output (YUYV) to display format (RGBA).
///
/// # Auto-detection
///
/// If input format is not specified, the element will try to auto-detect
/// based on buffer size and common V4L2 formats.
///
/// # Example
///
/// ```rust,ignore
/// // Convert YUYV (640x480) to RGBA
/// let element = VideoConvertElement::new()
///     .with_input_format(PixelFormat::Yuyv)
///     .with_output_format(PixelFormat::Rgba)
///     .with_size(640, 480);
/// ```
pub struct VideoConvertElement {
    /// Input pixel format (None = auto-detect)
    input_format: Option<PixelFormat>,
    /// Output pixel format
    output_format: PixelFormat,
    /// Frame width (0 = auto-detect)
    width: u32,
    /// Frame height (0 = auto-detect)
    height: u32,
    /// Cached converter (rebuilt whenever [`Self::converter_key`] changes)
    converter: Option<VideoConvert>,
    /// The (input format, output format, width, height) the cached converter
    /// was built for. A converter is only valid for one of these — caching it
    /// unconditionally is what made mid-stream format changes impossible.
    converter_key: Option<(PixelFormat, PixelFormat, u32, u32, ColorInfo)>,
    /// Element name
    name: String,
    /// Staging for a strided frame the engine cannot address by whole
    /// rows (#196) — see [`PlaneLayout::full_span_len`]. Stays empty for
    /// every producer that allocates whole rows, which is all of them.
    repack_scratch: Vec<u8>,
    /// Arena for output buffers
    output: OutputArena,
}

impl VideoConvertElement {
    /// Create a new video convert element with default settings.
    ///
    /// Defaults to RGBA output (most common for display).
    pub fn new() -> Self {
        Self {
            input_format: None,
            output_format: PixelFormat::Rgba,
            width: 0,
            height: 0,
            converter: None,
            converter_key: None,
            name: "videoconvert".to_string(),
            repack_scratch: Vec::new(),
            // `SharedArena::new` aligns every slot to a cache line, which is
            // stronger than the 32 bytes the AVX paths need — this used to ask
            // for `new_avx` and got *less* alignment than it does now.
            output: OutputArena::new(defaults::TRANSFORM_SLOT_COUNT).grow_to_fit(),
        }
    }

    /// Set the input pixel format, for a format written in source.
    ///
    /// # Panics
    ///
    /// If there is no conversion code for `format`
    /// ([`PixelFormat::is_convertible`]). For a format that arrives at run
    /// time — out of `Metadata`, caps, a configuration file — use
    /// [`try_with_input_format`](Self::try_with_input_format).
    pub fn with_input_format(self, format: PixelFormat) -> Self {
        self.try_with_input_format(format)
            .unwrap_or_else(|e| panic!("videoconvert input: {e}"))
    }

    /// Set the output pixel format, for a format written in source.
    ///
    /// # Panics
    ///
    /// As [`with_input_format`](Self::with_input_format); the fallible form
    /// is [`try_with_output_format`](Self::try_with_output_format).
    pub fn with_output_format(self, format: PixelFormat) -> Self {
        self.try_with_output_format(format)
            .unwrap_or_else(|e| panic!("videoconvert output: {e}"))
    }

    /// Set the input pixel format, or say why not.
    ///
    /// `PixelFormat` names more than the converters handle (`I422`, `I444`,
    /// `Argb`, `Gray16Le` have no conversion code). An element built on one
    /// of those would advertise it, negotiate, and fail on its first frame,
    /// so it is refused here with
    /// [`UnsupportedPixelFormat`](crate::converters::UnsupportedPixelFormat).
    pub fn try_with_input_format(mut self, format: PixelFormat) -> Result<Self> {
        if !format.is_convertible() {
            return Err(crate::converters::UnsupportedPixelFormat(format).into());
        }
        self.input_format = Some(format);
        Ok(self)
    }

    /// Set the output pixel format, or say why not.
    ///
    /// Refused for the same formats as
    /// [`try_with_input_format`](Self::try_with_input_format). YUYV, UYVY,
    /// Gray8 and the high-bit-depth formats are accepted: the converter
    /// writes them for an input of the same format and no other, which only
    /// the first frame can tell
    /// ([`VideoConvert::converts`](crate::converters::VideoConvert::converts)).
    pub fn try_with_output_format(mut self, format: PixelFormat) -> Result<Self> {
        if !format.is_convertible() {
            return Err(crate::converters::UnsupportedPixelFormat(format).into());
        }
        self.output_format = format;
        Ok(self)
    }

    /// Set the frame dimensions.
    pub fn with_size(mut self, width: u32, height: u32) -> Self {
        self.width = width;
        self.height = height;
        self
    }

    /// Try to detect input format from buffer size.
    fn detect_format(&self, buffer_size: usize) -> Option<(PixelFormat, u32, u32)> {
        // Common resolutions to try
        let resolutions = [
            (640, 480),
            (1280, 720),
            (1920, 1080),
            (320, 240),
            (800, 600),
            (1024, 768),
            (1280, 960),
            (352, 288),
            (176, 144),
        ];

        // Try YUYV first (most common V4L2 format)
        for (w, h) in resolutions {
            if PixelFormat::Yuyv.buffer_size(w, h) == buffer_size {
                return Some((PixelFormat::Yuyv, w, h));
            }
        }

        // Try RGB24
        for (w, h) in resolutions {
            if PixelFormat::Rgb24.buffer_size(w, h) == buffer_size {
                return Some((PixelFormat::Rgb24, w, h));
            }
        }

        // Try RGBA
        for (w, h) in resolutions {
            if PixelFormat::Rgba.buffer_size(w, h) == buffer_size {
                return Some((PixelFormat::Rgba, w, h));
            }
        }

        None
    }

    /// Resolve the input format and dimensions for a buffer.
    ///
    /// Buffer metadata wins (a decoder or scaler upstream knows what it just
    /// produced), then the constructor-configured values. Size-based
    /// auto-detection is for a buffer that declares nothing and an element
    /// told nothing: a stated format is never second-guessed (#567). One the
    /// converter cannot read is refused, and one stated without dimensions
    /// is an error, because a guess from the size would take I422 at 640×480
    /// for YUYV and I444 for RGB24, and convert the wrong picture.
    fn resolve_input(
        &self,
        metadata: &Metadata,
        input_size: usize,
    ) -> Result<(PixelFormat, u32, u32)> {
        let declared = metadata.video_pixel_format();
        if let Some(format) = declared
            && !format.is_convertible()
        {
            return Err(crate::converters::UnsupportedPixelFormat(format).into());
        }
        let format = declared.or(self.input_format);
        let dims = metadata
            .video_dims()
            .or((self.width > 0 && self.height > 0).then_some((self.width, self.height)));

        match (format, dims) {
            (Some(format), Some((width, height))) => Ok((format, width, height)),
            (Some(format), None) => Err(Error::Element(format!(
                "VideoConvert: a {format:?} frame that states no dimensions \
                 (Metadata::set_video_dims, or with_size)"
            ))),
            (None, _) => self.detect_format(input_size).ok_or_else(|| {
                Error::Element(format!(
                    "Cannot auto-detect video format for buffer size {input_size}"
                ))
            }),
        }
    }

    /// Build the converter for this input, reusing the cached one when the
    /// format and dimensions are unchanged (the common case, once per frame).
    fn ensure_converter(
        &mut self,
        input_format: PixelFormat,
        width: u32,
        height: u32,
        color: ColorInfo,
    ) -> Result<()> {
        // Colour is part of the key (#265): a stream that changes matrix or
        // range mid-flight — a spliced source, a new segment — must not keep
        // being converted with the previous one's numbers.
        let key = (input_format, self.output_format, width, height, color);
        if self.converter_key == Some(key) {
            return Ok(());
        }

        let converter = VideoConvert::new(input_format, self.output_format, width, height)?
            .with_color_info(color);

        tracing::info!(
            "VideoConvert: {:?} {}x{} -> {:?} {}x{}{}",
            input_format,
            width,
            height,
            self.output_format,
            width,
            height,
            if self.converter_key.is_some() {
                " (renegotiated)"
            } else {
                ""
            }
        );

        self.width = width;
        self.height = height;
        self.input_format = Some(input_format);
        self.converter = Some(converter);
        self.converter_key = Some(key);

        Ok(())
    }
}

impl Default for VideoConvertElement {
    fn default() -> Self {
        Self::new()
    }
}

impl Transform for VideoConvertElement {
    // #189: the no-op arm forwards the input buffer, so unless both formats
    // are pinned unequal the upstream budget must accumulate through here.
    fn passthrough(&self) -> bool {
        match self.input_format {
            Some(input) => input == self.output_format,
            None => true,
        }
    }

    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        let input_data = buffer.as_bytes();

        tracing::debug!(
            "VideoConvert: received buffer with {} bytes",
            input_data.len()
        );

        // Resolve per buffer, not once: an upstream scaler or a renegotiating
        // camera can change the format mid-stream, and the converter must
        // follow it rather than keep converting at the first frame's geometry.
        let (input_format, width, height) =
            self.resolve_input(buffer.metadata(), input_data.len())?;
        // What the stream said about its colour, or nothing — in which case
        // the converter falls back to the same height heuristic the
        // presentation path uses, so the two agree (#265).
        let color = buffer.metadata().color_info().unwrap_or_default();

        // Plane geometry comes from the buffer and only from the buffer
        // (#194): `plane_layout()` answers the packed layout for an ordinary
        // frame and the producer's real strides for a codec-owned one. The
        // `unwrap_or_else` covers the auto-detected case, where `resolve_input`
        // recovered geometry the metadata never declared.
        let layout = buffer
            .metadata()
            .plane_layout()
            .unwrap_or_else(|| PlaneLayout::packed(input_format, width, height));

        // No-op conversion: forward the input untouched (the VideoScale /
        // AudioDownmix passthrough precedent) — zero copies, zero slots.
        //
        // Only when the input is already what our *output* caps promise,
        // though. Since #196 the input side accepts External and strided
        // frames, and the output side is still packed CPU: forwarding one
        // across a link negotiated `Cpu` would hand the consumer a layout it
        // never agreed to read.
        if input_format == self.output_format {
            if buffer.memory_type() == MemoryType::Cpu && !buffer.metadata().has_strided_planes() {
                return Ok(Output::single(buffer));
            }
            let packed_len = PlaneLayout::packed(input_format, width, height).required_len(
                input_format,
                width,
                height,
            );
            let mut slot = self.output.acquire(packed_len, "videoconvert")?;
            layout
                .repack_into(
                    input_data,
                    input_format,
                    width,
                    height,
                    &mut slot.data_mut()[..packed_len],
                )
                .map_err(Error::Element)?;
            let mut metadata = buffer.metadata().clone();
            metadata.set_video_dims(width, height, input_format);
            return Ok(Output::single(Buffer::new(
                MemoryHandle::with_len(slot, packed_len),
                metadata,
            )));
        }

        self.ensure_converter(input_format, width, height, color)?;

        // Convert straight into the arena slot — every converter arm writes
        // into the caller's `&mut [u8]`, so a scratch staging buffer would
        // only add a redundant full-frame memcpy (#140). Acquiring before
        // converting is correct for a stateless transform: on PoolExhausted
        // the executor sheds this input either way, so failing first just
        // skips the wasted work.
        let output_size = self.output_format.buffer_size(width, height);
        let mut slot = self.output.acquire(output_size, "videoconvert")?;

        // Every conversion arm addresses planes by stride, so a strided
        // frame converts in place — provided each plane is addressable for
        // its whole `stride * rows` (#196). One that ends tight against its
        // last row is repacked first; real strided producers allocate past
        // it, so this stays cold.
        let (data, layout) = if layout.is_packed(input_format, width, height)
            || input_data.len() >= layout.full_span_len(input_format, width, height)
        {
            (input_data, layout)
        } else {
            let packed = PlaneLayout::packed(input_format, width, height);
            let packed_len = packed.required_len(input_format, width, height);
            self.repack_scratch.resize(packed_len, 0);
            layout
                .repack_into(
                    input_data,
                    input_format,
                    width,
                    height,
                    &mut self.repack_scratch,
                )
                .map_err(Error::Element)?;
            (&self.repack_scratch[..], packed)
        };

        let converter = self.converter.as_ref().expect("installed above");
        converter.convert(data, layout, &mut slot.data_mut()[..output_size])?;

        // Size the handle by the converted data, not by the arena slot: the
        // slot is reused across geometry changes and is only ever >= the frame.
        let handle = MemoryHandle::with_len(slot, output_size);
        let mut metadata = buffer.metadata().clone();
        // Describe what we actually produced. Conversion preserves geometry, so
        // only the pixel format changes — but the input's dimension metadata
        // must be carried forward in both representations, or a downstream
        // encoder and AutoVideoSink can disagree about the frame size.
        metadata.set_video_dims(width, height, self.output_format);
        let output = Buffer::new(handle, metadata);

        Ok(Output::single(output))
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn input_media_caps(&self) -> crate::format::ElementMediaCaps {
        // Accept any raw video format - truly any dimensions and pixel format.
        //
        // #196: also accept External (producer-owned, strided) memory. The
        // contract `external_or_cpu` carries is "reads geometry via
        // Metadata::plane_layout", which `process` now does — so a decoder
        // hands its own pictures straight over instead of de-striding them
        // into an arena first.
        //
        // No `MemoryLayout::AVX` request on the input any more: alignment is
        // something an arena can promise and a codec's own frame cannot. It
        // was never enforced (caps intersection *merges* layouts rather than
        // intersecting them), so this only stops advertising a guarantee we
        // do not get; the output side still asks for it.
        use crate::format::{
            CapsValue, ElementMediaCaps, FormatCaps, FormatMemoryCap, MemoryCaps, MemoryLayout,
            VideoFormatCaps,
        };

        let format = VideoFormatCaps {
            width: CapsValue::Any,
            height: CapsValue::Any,
            pixel_format: CapsValue::Any,
            framerate: CapsValue::Any,
            layout: MemoryLayout::NONE,
        };

        ElementMediaCaps::new(vec![FormatMemoryCap::new(
            FormatCaps::VideoRaw(format),
            MemoryCaps::external_or_cpu(),
        )])
    }

    fn output_media_caps(&self) -> crate::format::ElementMediaCaps {
        // Output is the configured output format with any dimensions
        // Produce AVX-aligned output for downstream SIMD elements
        use crate::format::{
            CapsValue, ElementMediaCaps, FormatCaps, FormatMemoryCap, MemoryCaps, MemoryLayout,
            VideoFormatCaps,
        };

        let format = VideoFormatCaps {
            width: CapsValue::Any,
            height: CapsValue::Any,
            pixel_format: CapsValue::Fixed(self.output_format),
            framerate: CapsValue::Any,
            layout: MemoryLayout::AVX, // Produce aligned output
        };

        ElementMediaCaps::new(vec![FormatMemoryCap::new(
            FormatCaps::VideoRaw(format),
            MemoryCaps::cpu_only(),
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::SharedArena;

    /// `PixelFormat` names formats the converters have no code for. An
    /// element configured with one would advertise it, negotiate, and fail
    /// on the first frame; the builders refuse instead — as an error for a
    /// format that arrives at run time, as a panic for one written in source.
    #[test]
    fn every_format_the_builders_take_is_one_the_converter_handles() {
        for format in [
            PixelFormat::I422,
            PixelFormat::I444,
            PixelFormat::Argb,
            PixelFormat::Gray16Le,
        ] {
            assert!(!format.is_convertible());
            for refusal in [
                VideoConvertElement::new().try_with_input_format(format),
                VideoConvertElement::new().try_with_output_format(format),
            ] {
                let error = refusal.err().expect("refused").to_string();
                assert!(error.contains(&format!("{format:?}")), "{error}");
            }
        }
        for format in PixelFormat::CONVERTIBLE
            .into_iter()
            .chain(PixelFormat::HIGH_BIT_DEPTH)
        {
            VideoConvertElement::new()
                .try_with_input_format(format)
                .and_then(|element| element.try_with_output_format(format))
                .unwrap_or_else(|e| panic!("{format:?}: {e}"));
        }

        let panics = |f: fn() -> VideoConvertElement| std::panic::catch_unwind(f).is_err();
        assert!(panics(
            || VideoConvertElement::new().with_output_format(PixelFormat::I444)
        ));
        assert!(panics(
            || VideoConvertElement::new().with_input_format(PixelFormat::I422)
        ));
    }

    #[test]
    fn test_detect_yuyv_640x480() {
        let element = VideoConvertElement::new();
        let size = PixelFormat::Yuyv.buffer_size(640, 480);
        let detected = element.detect_format(size);
        assert_eq!(detected, Some((PixelFormat::Yuyv, 640, 480)));
    }

    #[test]
    fn test_detect_yuyv_1280x720() {
        let element = VideoConvertElement::new();
        let size = PixelFormat::Yuyv.buffer_size(1280, 720);
        let detected = element.detect_format(size);
        assert_eq!(detected, Some((PixelFormat::Yuyv, 1280, 720)));
    }

    /// A raw frame of `format` at `w`x`h`, carrying its geometry in metadata.
    fn frame(format: crate::format::PixelFormat, w: u32, h: u32) -> Buffer {
        let size = format.buffer_size(w, h);
        let arena = SharedArena::new(size, 4).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..size].fill(0x40);

        let mut metadata = Metadata::new();
        metadata.set_video_dims(w, h, format);
        Buffer::new(MemoryHandle::with_len(slot, size), metadata)
    }

    /// A strided frame whose buffer ends tight against its last row still
    /// converts correctly: the engine refuses it (its arms address whole
    /// rows), so the element repacks first.
    ///
    /// The engine's fast path is the common case — real strided producers
    /// allocate whole rows — but "uncommon" must not mean "wrong".
    #[test]
    fn a_tight_trailing_row_falls_back_to_the_repack_and_stays_correct() {
        use crate::converters::testutil::strided_twin;
        use crate::format::PixelFormat;
        const W: u32 = 32;
        const H: u32 = 24;

        let packed: Vec<u8> = (0..PixelFormat::I420.buffer_size(W, H))
            .map(|i| (i % 251) as u8)
            .collect();
        let (strided, layout) = strided_twin(&packed, PixelFormat::I420, W, H, 11);
        let tight = layout.required_len(PixelFormat::I420, W, H);
        assert!(
            tight < strided.len(),
            "test premise: the twin has a padded tail"
        );

        // The same frame, minus that tail.
        let arena = SharedArena::new(tight, 2).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..tight].copy_from_slice(&strided[..tight]);
        let mut metadata = Metadata::new();
        metadata.set_video_planes(W, H, PixelFormat::I420, layout);
        let buffer = Buffer::new(MemoryHandle::with_len(slot, tight), metadata);

        let mut element = VideoConvertElement::new().with_output_format(PixelFormat::Bgra);
        let out = element
            .transform(buffer)
            .unwrap()
            .into_single()
            .expect("a converted frame");

        let reference = VideoConvert::new(PixelFormat::I420, PixelFormat::Bgra, W, H).unwrap();
        let mut want = vec![0u8; reference.output_size()];
        reference
            .convert(&packed, reference.packed_input_layout(), &mut want)
            .unwrap();
        assert_eq!(out.as_bytes(), want.as_slice());
    }

    fn rgb_to_i420() -> VideoConvertElement {
        VideoConvertElement::new().with_output_format(PixelFormat::I420)
    }

    /// The regression: the converter used to be cached on the first frame and
    /// never rebuilt, so a resolution change mid-stream was either mis-converted
    /// or rejected on a length check.
    #[test]
    fn resolution_change_mid_stream_rebuilds_the_converter() {
        let mut element = rgb_to_i420();
        use crate::format::PixelFormat;

        let big = element
            .transform(frame(PixelFormat::Rgb24, 640, 480))
            .unwrap()
            .into_single()
            .expect("640x480 converts");
        assert_eq!(
            big.as_bytes().len(),
            PixelFormat::I420.buffer_size(640, 480)
        );

        let small = element
            .transform(frame(PixelFormat::Rgb24, 320, 240))
            .unwrap()
            .into_single()
            .expect("320x240 must convert too, not reuse the 640x480 converter");
        assert_eq!(
            small.as_bytes().len(),
            PixelFormat::I420.buffer_size(320, 240)
        );
        assert_eq!(small.metadata().video_dims(), Some((320, 240)));
    }

    #[test]
    fn pixel_format_change_mid_stream_rebuilds_the_converter() {
        let mut element = rgb_to_i420();
        use crate::format::PixelFormat;

        element
            .transform(frame(PixelFormat::Rgb24, 640, 480))
            .unwrap()
            .into_single();
        let out = element
            .transform(frame(PixelFormat::Rgba, 640, 480))
            .unwrap()
            .into_single()
            .expect("a format change must rebuild the converter");
        assert_eq!(
            out.as_bytes().len(),
            PixelFormat::I420.buffer_size(640, 480)
        );
        assert_eq!(
            element.converter_key,
            Some((
                PixelFormat::Rgba,
                PixelFormat::I420,
                640,
                480,
                ColorInfo::default()
            ))
        );
    }

    #[test]
    fn unchanged_geometry_reuses_the_cached_converter() {
        // The hot path: same format and size every frame must not rebuild.
        let mut element = rgb_to_i420();
        use crate::format::PixelFormat;

        element
            .transform(frame(PixelFormat::Rgb24, 640, 480))
            .unwrap()
            .into_single();
        let key = element.converter_key;
        element
            .transform(frame(PixelFormat::Rgb24, 640, 480))
            .unwrap()
            .into_single();

        assert_eq!(element.converter_key, key, "converter must be reused");
        assert_eq!(
            key,
            Some((
                PixelFormat::Rgb24,
                PixelFormat::I420,
                640,
                480,
                ColorInfo::default()
            ))
        );
    }

    #[test]
    fn output_describes_what_was_produced() {
        let mut element = rgb_to_i420();
        let out = element
            .transform(frame(crate::format::PixelFormat::Rgb24, 640, 480))
            .unwrap()
            .into_single()
            .unwrap();

        assert_eq!(
            out.metadata().video_pixel_format(),
            Some(crate::format::PixelFormat::I420),
            "output metadata must carry the OUTPUT format, not the input's"
        );
        assert_eq!(out.metadata().video_dims(), Some((640, 480)));
    }

    /// The exact element the zensight sensor builds for a YUYV camera
    /// (`pipeline.rs:333`). It used to fail on the first buffer with
    /// "Unsupported conversion: Yuyv -> I420", so no non-MJPG webcam worked.
    #[test]
    fn yuyv_camera_can_feed_an_i420_encoder() {
        let mut element = VideoConvertElement::new()
            .with_input_format(PixelFormat::Yuyv)
            .with_output_format(PixelFormat::I420)
            .with_size(640, 480);

        let out = element
            .transform(frame(crate::format::PixelFormat::Yuyv, 640, 480))
            .unwrap()
            .into_single()
            .expect("a YUYV webcam must be able to reach the encoder");

        assert_eq!(
            out.as_bytes().len(),
            PixelFormat::I420.buffer_size(640, 480)
        );
        assert_eq!(
            out.metadata().video_pixel_format(),
            Some(crate::format::PixelFormat::I420)
        );
    }

    /// A stated format is not second-guessed from the size (#567). I422 at
    /// 640×480 is YUYV's size, and was converted as YUYV; I444 at the same
    /// size passed for RGB24. A format the converter cannot read is refused,
    /// and a stated one without dimensions is an error, not a guess.
    #[test]
    fn a_stated_format_is_not_guessed_from_the_size() {
        for format in [PixelFormat::I422, PixelFormat::I444] {
            let mut element = VideoConvertElement::new().with_output_format(PixelFormat::Rgb24);
            let err = element
                .transform(frame(format, 640, 480))
                .expect_err("a format the converter cannot read is refused");
            assert!(
                err.to_string().contains(&format!("{format:?}")),
                "{format:?}: {err}"
            );
        }

        // YUYV stated with no dimensions, at the size of 640x480 YUYV.
        let mut element = VideoConvertElement::new()
            .with_input_format(PixelFormat::Yuyv)
            .with_output_format(PixelFormat::Rgb24);
        let size = PixelFormat::Yuyv.buffer_size(640, 480);
        let arena = SharedArena::new(size, 1).unwrap();
        let buffer = Buffer::new(
            MemoryHandle::with_len(arena.acquire().unwrap(), size),
            Metadata::new(),
        );
        let err = element
            .transform(buffer)
            .expect_err("no dimensions, no guess");
        assert!(err.to_string().contains("no dimensions"), "{err}");
    }

    #[test]
    fn buffers_without_metadata_still_auto_detect() {
        // Sources that stamp no format at all keep working (unchanged behaviour).
        // Auto-detection guesses YUYV for this size, which only converts to RGB.
        let mut element = VideoConvertElement::new().with_output_format(PixelFormat::Rgb24);
        let size = PixelFormat::Yuyv.buffer_size(640, 480);
        let arena = SharedArena::new(size, 4).unwrap();
        let mut slot = arena.acquire().unwrap();
        slot.data_mut()[..size].fill(0x40);
        let buffer = Buffer::new(MemoryHandle::with_len(slot, size), Metadata::new());

        let out = element
            .transform(buffer)
            .unwrap()
            .into_single()
            .expect("auto-detected");
        assert_eq!(
            out.as_bytes().len(),
            PixelFormat::Rgb24.buffer_size(640, 480)
        );
    }
}
