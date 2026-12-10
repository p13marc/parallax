//! VideoTestSrc element for generating video test patterns.
//!
//! Generates various video test patterns for pipeline testing, debugging, and
//! verification. Supports multiple patterns including SMPTE color bars,
//! checkerboard, solid color, and animated patterns.

use crate::clock::ClockTime;
use crate::element::{ProduceContext, ProduceResult, Source};
use crate::error::Result;
use crate::memory::{OutputArena, OutputBudget, defaults};
use std::time::{Duration, Instant};

impl VideoPattern {
    /// Whether every frame of this pattern is the same picture.
    ///
    /// Every pattern is named: one added later has to say which it is,
    /// rather than be frozen by default.
    fn is_still(self) -> bool {
        match self {
            VideoPattern::MovingBall | VideoPattern::Snow => false,
            VideoPattern::SmpteColorBars
            | VideoPattern::Checkerboard
            | VideoPattern::SolidColor
            | VideoPattern::Gradient
            | VideoPattern::Black
            | VideoPattern::White
            | VideoPattern::Red
            | VideoPattern::Green
            | VideoPattern::Blue
            | VideoPattern::Circular => true,
        }
    }
}

/// What a still pattern's picture depends on: pattern, pixel format, size,
/// the solid colour and the checker size.
type StillKey = (VideoPattern, TestFormat, (u32, u32), (u8, u8, u8), u32);

/// The drawn frame of a pattern that is the same every frame.
///
/// Drawing is a function call per pixel — and for the gradient a hue
/// conversion in `f32` per pixel — which at 1080p came to between 10 and 70
/// frames a second depending on the pattern: a stand-in camera that could not
/// reach a camera's rate. Still patterns are drawn once and copied.
#[derive(Default)]
struct Still {
    key: Option<StillKey>,
    frame: Vec<u8>,
}

/// Video test pattern types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VideoPattern {
    /// SMPTE color bars (standard TV test pattern).
    #[default]
    SmpteColorBars,
    /// Checkerboard pattern (configurable square size).
    Checkerboard,
    /// Solid color fill.
    SolidColor,
    /// Moving ball animation.
    MovingBall,
    /// Horizontal color gradient.
    Gradient,
    /// Black screen.
    Black,
    /// White screen.
    White,
    /// Red screen.
    Red,
    /// Green screen.
    Green,
    /// Blue screen.
    Blue,
    /// Circular pattern (concentric rings).
    Circular,
    /// Snow/static noise.
    Snow,
}

/// The packed RGB layouts the test patterns are drawn in — the subset of
/// [`format::PixelFormat`](crate::format::PixelFormat) this source can write.
///
/// Private: the builders take the caps-level type. This used to be public and
/// exported as a bare `elements::PixelFormat`, a third pixel-format enum beside
/// `format::` and `converters::` with its own spelling (`Rgba32`) of the same
/// formats (#322).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum TestFormat {
    /// RGB with 8 bits per channel (24 bits per pixel).
    #[default]
    Rgb24,
    /// RGBA with 8 bits per channel (32 bits per pixel).
    Rgba32,
    /// BGR with 8 bits per channel (24 bits per pixel).
    Bgr24,
    /// BGRA with 8 bits per channel (32 bits per pixel).
    Bgra32,
}

impl From<TestFormat> for crate::format::PixelFormat {
    fn from(pf: TestFormat) -> Self {
        match pf {
            TestFormat::Rgb24 => crate::format::PixelFormat::Rgb24,
            TestFormat::Rgba32 => crate::format::PixelFormat::Rgba,
            TestFormat::Bgr24 => crate::format::PixelFormat::Bgr24,
            TestFormat::Bgra32 => crate::format::PixelFormat::Bgra,
        }
    }
}

impl TryFrom<crate::format::PixelFormat> for TestFormat {
    type Error = crate::error::Error;

    fn try_from(format: crate::format::PixelFormat) -> crate::error::Result<Self> {
        use crate::format::PixelFormat;
        Ok(match format {
            PixelFormat::Rgb24 => Self::Rgb24,
            PixelFormat::Rgba => Self::Rgba32,
            PixelFormat::Bgr24 => Self::Bgr24,
            PixelFormat::Bgra => Self::Bgra32,
            other => {
                return Err(crate::error::Error::InvalidCaps(format!(
                    "the video test source draws Rgb24, Rgba, Bgr24 or Bgra, not {other:?}"
                )));
            }
        })
    }
}

impl TestFormat {
    /// Get the number of bytes per pixel.
    pub fn bytes_per_pixel(&self) -> usize {
        match self {
            TestFormat::Rgb24 | TestFormat::Bgr24 => 3,
            TestFormat::Rgba32 | TestFormat::Bgra32 => 4,
        }
    }

    /// Write a color (r, g, b, a) to the given buffer position.
    fn write_pixel(&self, buf: &mut [u8], r: u8, g: u8, b: u8, a: u8) {
        match self {
            TestFormat::Rgb24 => {
                buf[0] = r;
                buf[1] = g;
                buf[2] = b;
            }
            TestFormat::Rgba32 => {
                buf[0] = r;
                buf[1] = g;
                buf[2] = b;
                buf[3] = a;
            }
            TestFormat::Bgr24 => {
                buf[0] = b;
                buf[1] = g;
                buf[2] = r;
            }
            TestFormat::Bgra32 => {
                buf[0] = b;
                buf[1] = g;
                buf[2] = r;
                buf[3] = a;
            }
        }
    }
}

/// A source that generates video test pattern frames.
///
/// Useful for testing video pipelines, display elements, and debugging.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::{VideoTestSrc, VideoPattern};
///
/// // Generate SMPTE color bars at 1920x1080 @ 30fps
/// let src = VideoTestSrc::new()
///     .with_pattern(VideoPattern::SmpteColorBars)
///     .with_resolution(1920, 1080)
///     .with_framerate(30, 1);
///
/// // Generate 100 frames of a moving ball
/// let src = VideoTestSrc::new()
///     .with_pattern(VideoPattern::MovingBall)
///     .with_resolution(640, 480)
///     .with_num_frames(100);
/// ```
pub struct VideoTestSrc {
    name: String,
    pattern: VideoPattern,
    pixel_format: TestFormat,
    width: u32,
    height: u32,
    framerate_num: u32,
    framerate_den: u32,
    num_frames: Option<u64>,
    sequence: u64,
    frames_produced: u64,
    last_produce: Option<Instant>,
    /// Whether to apply framerate limiting (sleep between frames).
    /// Disable this when using in a pipeline where flow is controlled externally.
    live: bool,
    // Pattern-specific state
    solid_color: (u8, u8, u8),
    checker_size: u32,
    ball_x: f32,
    ball_y: f32,
    ball_vx: f32,
    ball_vy: f32,
    ball_radius: f32,
    rng_state: u64,
    /// The picture of a pattern that does not move, drawn once.
    still: Still,
    /// Arena for allocating buffers when no ProduceContext buffer is available.
    output: OutputArena,
}

impl VideoTestSrc {
    /// Create a new video test source with default settings.
    ///
    /// Defaults to SMPTE color bars at 640x480 @ 30fps, non-live (no framerate limiting).
    pub fn new() -> Self {
        Self {
            name: "videotestsrc".to_string(),
            pattern: VideoPattern::default(),
            pixel_format: TestFormat::default(),
            width: 640,
            height: 480,
            framerate_num: 30,
            framerate_den: 1,
            num_frames: None,
            sequence: 0,
            frames_produced: 0,
            last_produce: None,
            live: false,
            solid_color: (128, 128, 128),
            checker_size: 32,
            ball_x: 100.0,
            ball_y: 100.0,
            ball_vx: 3.0,
            ball_vy: 2.0,
            ball_radius: 30.0,
            rng_state: 0x853c49e6748fea9b,
            still: Still::default(),
            output: OutputArena::new(defaults::VIDEO_CAPTURE_SLOT_COUNT),
        }
    }

    /// Set the test pattern.
    pub fn with_pattern(mut self, pattern: VideoPattern) -> Self {
        self.pattern = pattern;
        self
    }

    /// Set the pixel format: `Rgb24`, `Rgba`, `Bgr24` or `Bgra`; anything else
    /// is an `InvalidCaps` error, since the patterns are drawn in packed RGB.
    pub fn with_pixel_format(mut self, format: crate::format::PixelFormat) -> Result<Self> {
        self.pixel_format = format.try_into()?;
        Ok(self)
    }

    /// Set the video resolution.
    pub fn with_resolution(mut self, width: u32, height: u32) -> Self {
        self.width = width;
        self.height = height;
        // Recenter the ball
        self.ball_x = width as f32 / 4.0;
        self.ball_y = height as f32 / 4.0;
        self
    }

    /// Set the framerate as numerator/denominator.
    ///
    /// Common values:
    /// - 30/1 = 30fps
    /// - 60/1 = 60fps
    /// - 24000/1001 ≈ 23.976fps (NTSC film)
    /// - 30000/1001 ≈ 29.97fps (NTSC video)
    pub fn with_framerate(mut self, num: u32, den: u32) -> Self {
        self.framerate_num = num;
        self.framerate_den = den;
        self
    }

    /// Set the number of frames to produce (None = infinite).
    pub fn with_num_frames(mut self, count: u64) -> Self {
        self.num_frames = Some(count);
        self
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Set the solid color (for SolidColor pattern).
    pub fn with_solid_color(mut self, r: u8, g: u8, b: u8) -> Self {
        self.solid_color = (r, g, b);
        self
    }

    /// Set the checkerboard square size (for Checkerboard pattern).
    pub fn with_checker_size(mut self, size: u32) -> Self {
        self.checker_size = size;
        self
    }

    /// Set the ball radius (for MovingBall pattern).
    pub fn with_ball_radius(mut self, radius: f32) -> Self {
        self.ball_radius = radius;
        self
    }

    /// Set the ball velocity (for MovingBall pattern).
    pub fn with_ball_velocity(mut self, vx: f32, vy: f32) -> Self {
        self.ball_vx = vx;
        self.ball_vy = vy;
        self
    }

    /// Set the random seed (for Snow pattern).
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.rng_state = seed;
        self
    }

    /// Enable live mode (real-time framerate limiting).
    ///
    /// When enabled, the source will sleep between frames to maintain the
    /// configured framerate. This is useful for standalone use but should
    /// be disabled when using in a pipeline where flow is controlled by
    /// backpressure or an external clock.
    ///
    /// Default: `false` (no framerate limiting)
    pub fn live(mut self, enabled: bool) -> Self {
        self.live = enabled;
        self
    }

    /// Get the number of frames produced.
    pub fn frames_produced(&self) -> u64 {
        self.frames_produced
    }

    /// Get the frame size in bytes.
    pub fn frame_size(&self) -> usize {
        self.width as usize * self.height as usize * self.pixel_format.bytes_per_pixel()
    }

    /// Get the frame duration.
    pub fn frame_duration(&self) -> ClockTime {
        if self.framerate_num == 0 {
            return ClockTime::NONE;
        }
        ClockTime::from_nanos(
            (self.framerate_den as u64 * 1_000_000_000) / self.framerate_num as u64,
        )
    }

    /// Describe the frames this source produces, in-band on the buffer.
    ///
    /// A source *originates* geometry — downstream elements must never have to
    /// infer it from the buffer size.
    fn stamp_geometry(&self, metadata: &mut crate::metadata::Metadata) {
        metadata.set_video_dims(self.width, self.height, self.pixel_format.into());
        metadata.set_framerate(crate::format::Framerate::new(
            self.framerate_num,
            self.framerate_den,
        ));
    }

    /// Reset the source.
    pub fn reset(&mut self) {
        self.sequence = 0;
        self.frames_produced = 0;
        self.last_produce = None;
        self.ball_x = self.width as f32 / 4.0;
        self.ball_y = self.height as f32 / 4.0;
        self.output.reset();
    }

    // Simple xorshift64 PRNG
    fn next_random(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        x
    }

    /// Wait until it's time to produce the next frame (for live mode).
    /// Uses a hybrid approach: sleep for coarse waiting, spin for precision.
    fn wait_for_next_frame(&mut self) {
        // Non-live mode produces immediately
        if !self.live {
            return;
        }

        let frame_duration = self.frame_duration();
        if frame_duration.is_none() {
            return;
        }

        let expected_duration = Duration::from_nanos(frame_duration.nanos());

        let target_time = match self.last_produce {
            None => {
                // First frame - start the timer now
                let now = Instant::now();
                self.last_produce = Some(now);
                return; // Produce first frame immediately
            }
            Some(last) => last + expected_duration,
        };

        let now = Instant::now();
        if now >= target_time {
            // Already past target time, update and produce immediately
            self.last_produce = Some(target_time);
            return;
        }

        let remaining = target_time - now;

        // For waits longer than 2ms, sleep for most of it (leave 1ms for spin)
        if remaining > Duration::from_millis(2) {
            let sleep_duration = remaining - Duration::from_millis(1);
            std::thread::sleep(sleep_duration);
        }

        // Spin-wait for the remaining time for precision
        while Instant::now() < target_time {
            std::hint::spin_loop();
        }

        // Update last_produce to target to avoid drift
        self.last_produce = Some(target_time);
    }

    /// One frame into `data`: drawn if the pattern moves, copied from the
    /// one drawing of it if it does not.
    fn fill_frame(&mut self, data: &mut [u8]) {
        if !self.pattern.is_still() {
            return self.render(data);
        }
        let key = (
            self.pattern,
            self.pixel_format,
            (self.width, self.height),
            self.solid_color,
            self.checker_size,
        );
        if self.still.key != Some(key) {
            let mut frame = std::mem::take(&mut self.still.frame);
            frame.clear();
            frame.resize(self.frame_size(), 0);
            self.render(&mut frame);
            self.still = Still {
                key: Some(key),
                frame,
            };
        }
        let len = data.len().min(self.still.frame.len());
        data[..len].copy_from_slice(&self.still.frame[..len]);
    }

    /// Draw the pattern, a pixel at a time.
    fn render(&mut self, data: &mut [u8]) {
        match self.pattern {
            VideoPattern::SmpteColorBars => self.fill_smpte_bars(data),
            VideoPattern::Checkerboard => self.fill_checkerboard(data),
            VideoPattern::SolidColor => self.fill_solid_color(data),
            VideoPattern::MovingBall => self.fill_moving_ball(data),
            VideoPattern::Gradient => self.fill_gradient(data),
            VideoPattern::Black => self.fill_solid(data, 0, 0, 0),
            VideoPattern::White => self.fill_solid(data, 255, 255, 255),
            VideoPattern::Red => self.fill_solid(data, 255, 0, 0),
            VideoPattern::Green => self.fill_solid(data, 0, 255, 0),
            VideoPattern::Blue => self.fill_solid(data, 0, 0, 255),
            VideoPattern::Circular => self.fill_circular(data),
            VideoPattern::Snow => self.fill_snow(data),
        }
    }

    fn fill_solid(&self, data: &mut [u8], r: u8, g: u8, b: u8) {
        let bpp = self.pixel_format.bytes_per_pixel();
        let mut pixel = [0u8; 4];
        self.pixel_format
            .write_pixel(&mut pixel[..bpp], r, g, b, 255);
        // The moving ball clears its frame with this, every frame.
        for out in data[..self.frame_size()].chunks_exact_mut(bpp) {
            out.copy_from_slice(&pixel[..bpp]);
        }
    }

    fn fill_solid_color(&self, data: &mut [u8]) {
        let (r, g, b) = self.solid_color;
        self.fill_solid(data, r, g, b);
    }

    fn fill_smpte_bars(&self, data: &mut [u8]) {
        // SMPTE EG 1-1990 color bars
        // Top 2/3: 7 vertical bars (white, yellow, cyan, green, magenta, red, blue)
        // Bottom 1/3: Additional reference patterns

        // 75% amplitude colors (standard SMPTE)
        let bars: [(u8, u8, u8); 7] = [
            (191, 191, 191), // 75% White
            (191, 191, 0),   // 75% Yellow
            (0, 191, 191),   // 75% Cyan
            (0, 191, 0),     // 75% Green
            (191, 0, 191),   // 75% Magenta
            (191, 0, 0),     // 75% Red
            (0, 0, 191),     // 75% Blue
        ];

        let bpp = self.pixel_format.bytes_per_pixel();
        let top_section_height = (self.height * 2) / 3;
        let bar_width = self.width / 7;

        for y in 0..self.height {
            for x in 0..self.width {
                let offset = ((y * self.width + x) as usize) * bpp;

                let (r, g, b) = if y < top_section_height {
                    // Top 2/3: color bars
                    let bar_idx = (x / bar_width).min(6) as usize;
                    bars[bar_idx]
                } else {
                    // Bottom 1/3: -I, white, +Q, black, PLUGE pattern
                    let section = (x * 7) / self.width;
                    match section {
                        0 => (0, 33, 76),     // -I (Blue-ish)
                        1 => (255, 255, 255), // 100% White
                        2 => (50, 0, 106),    // +Q (Purple-ish)
                        3 => (0, 0, 0),       // Black
                        4 => {
                            // PLUGE: 3.5% below black
                            if (x % 20) < 10 { (0, 0, 0) } else { (9, 9, 9) }
                        }
                        5 => (0, 0, 0),    // Black
                        6 => (19, 19, 19), // 7.5% above black
                        _ => (0, 0, 0),
                    }
                };

                self.pixel_format
                    .write_pixel(&mut data[offset..offset + bpp], r, g, b, 255);
            }
        }
    }

    fn fill_checkerboard(&self, data: &mut [u8]) {
        let bpp = self.pixel_format.bytes_per_pixel();
        let size = self.checker_size.max(1);

        for y in 0..self.height {
            for x in 0..self.width {
                let offset = ((y * self.width + x) as usize) * bpp;
                let checker_x = x / size;
                let checker_y = y / size;
                let is_white = (checker_x + checker_y).is_multiple_of(2);

                let (r, g, b) = if is_white { (255, 255, 255) } else { (0, 0, 0) };

                self.pixel_format
                    .write_pixel(&mut data[offset..offset + bpp], r, g, b, 255);
            }
        }
    }

    fn fill_moving_ball(&mut self, data: &mut [u8]) {
        // First fill with black background
        self.fill_solid(data, 0, 0, 0);

        let bpp = self.pixel_format.bytes_per_pixel();
        let radius = self.ball_radius;
        let radius_sq = radius * radius;

        // Draw the ball (simple filled circle)
        let min_x = ((self.ball_x - radius).max(0.0)) as u32;
        let max_x = ((self.ball_x + radius).min(self.width as f32 - 1.0)) as u32;
        let min_y = ((self.ball_y - radius).max(0.0)) as u32;
        let max_y = ((self.ball_y + radius).min(self.height as f32 - 1.0)) as u32;

        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let dx = x as f32 - self.ball_x;
                let dy = y as f32 - self.ball_y;
                if dx * dx + dy * dy <= radius_sq {
                    let offset = ((y * self.width + x) as usize) * bpp;
                    // Color the ball based on frame number for visual interest
                    let hue = (self.sequence * 5) % 360;
                    let (r, g, b) = hsv_to_rgb(hue as f32, 1.0, 1.0);
                    self.pixel_format
                        .write_pixel(&mut data[offset..offset + bpp], r, g, b, 255);
                }
            }
        }

        // Update ball position for next frame
        self.ball_x += self.ball_vx;
        self.ball_y += self.ball_vy;

        // Bounce off walls
        if self.ball_x - radius < 0.0 || self.ball_x + radius >= self.width as f32 {
            self.ball_vx = -self.ball_vx;
            self.ball_x = self.ball_x.clamp(radius, self.width as f32 - radius - 1.0);
        }
        if self.ball_y - radius < 0.0 || self.ball_y + radius >= self.height as f32 {
            self.ball_vy = -self.ball_vy;
            self.ball_y = self.ball_y.clamp(radius, self.height as f32 - radius - 1.0);
        }
    }

    fn fill_gradient(&self, data: &mut [u8]) {
        let bpp = self.pixel_format.bytes_per_pixel();

        for y in 0..self.height {
            for x in 0..self.width {
                let offset = ((y * self.width + x) as usize) * bpp;
                // Horizontal gradient through hue spectrum
                let hue = (x as f32 / self.width as f32) * 360.0;
                let (r, g, b) = hsv_to_rgb(hue, 1.0, 1.0);
                self.pixel_format
                    .write_pixel(&mut data[offset..offset + bpp], r, g, b, 255);
            }
        }
    }

    fn fill_circular(&self, data: &mut [u8]) {
        let bpp = self.pixel_format.bytes_per_pixel();
        let cx = self.width as f32 / 2.0;
        let cy = self.height as f32 / 2.0;
        let max_dist = (cx * cx + cy * cy).sqrt();

        for y in 0..self.height {
            for x in 0..self.width {
                let offset = ((y * self.width + x) as usize) * bpp;
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let dist = (dx * dx + dy * dy).sqrt();
                let normalized = dist / max_dist;

                // Create concentric rings
                let ring = ((normalized * 10.0) as u32) % 2;
                let intensity = if ring == 0 { 255 } else { 0 };

                self.pixel_format.write_pixel(
                    &mut data[offset..offset + bpp],
                    intensity,
                    intensity,
                    intensity,
                    255,
                );
            }
        }
    }

    fn fill_snow(&mut self, data: &mut [u8]) {
        let bpp = self.pixel_format.bytes_per_pixel();

        for y in 0..self.height {
            for x in 0..self.width {
                let offset = ((y * self.width + x) as usize) * bpp;
                let intensity = (self.next_random() & 0xFF) as u8;
                self.pixel_format.write_pixel(
                    &mut data[offset..offset + bpp],
                    intensity,
                    intensity,
                    intensity,
                    255,
                );
            }
        }
    }
}

impl Default for VideoTestSrc {
    fn default() -> Self {
        Self::new()
    }
}

impl Source for VideoTestSrc {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.output.set_budget(budget);
    }

    fn produce(&mut self, ctx: &mut ProduceContext) -> Result<ProduceResult> {
        use crate::buffer::{Buffer, MemoryHandle};
        use crate::metadata::Metadata;

        // Check frame limit
        if let Some(max) = self.num_frames
            && self.sequence >= max
        {
            return Ok(ProduceResult::Eos);
        }

        // Wait for next frame time (only in live mode)
        self.wait_for_next_frame();

        let frame_size = self.frame_size();

        // Calculate PTS based on frame number and framerate
        let pts = ClockTime::from_nanos(
            (self.sequence * self.framerate_den as u64 * 1_000_000_000) / self.framerate_num as u64,
        );

        let seq = self.sequence;

        // Check if context has a buffer, otherwise allocate our own
        if ctx.has_buffer() {
            self.sequence += 1;
            self.frames_produced += 1;

            let output = ctx.output();
            let write_size = output.len().min(frame_size);
            self.fill_frame(&mut output[..write_size]);

            ctx.set_sequence(seq);
            ctx.set_pts(pts);
            ctx.metadata_mut().duration = self.frame_duration();
            ctx.set_keyframe();
            self.stamp_geometry(ctx.metadata_mut());

            Ok(ProduceResult::Produced(write_size))
        } else {
            // The slot comes first, and the counters advance only once it is
            // secured. Incrementing before a WouldBlock would leave a permanent
            // hole in the sequence for a frame that was never emitted.
            let Some(mut slot) = self.output.try_acquire(frame_size, "videotestsrc")? else {
                return Ok(ProduceResult::WouldBlock);
            };
            self.sequence += 1;
            self.frames_produced += 1;

            // Fill the frame data
            self.fill_frame(slot.data_mut());

            let handle = MemoryHandle::with_len(slot, frame_size);
            let mut metadata = Metadata::default()
                .with_sequence(seq)
                .with_pts(pts)
                .with_duration(self.frame_duration())
                .keyframe();
            self.stamp_geometry(&mut metadata);

            Ok(ProduceResult::OwnBuffer(Buffer::new(handle, metadata)))
        }
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn preferred_buffer_size(&self) -> Option<usize> {
        Some(self.frame_size())
    }
}

/// Convert HSV to RGB color.
///
/// H: 0-360, S: 0-1, V: 0-1
fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (u8, u8, u8) {
    let h = h % 360.0;
    let c = v * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = v - c;

    let (r, g, b) = if h < 60.0 {
        (c, x, 0.0)
    } else if h < 120.0 {
        (x, c, 0.0)
    } else if h < 180.0 {
        (0.0, c, x)
    } else if h < 240.0 {
        (0.0, x, c)
    } else if h < 300.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };

    (
        ((r + m) * 255.0) as u8,
        ((g + m) * 255.0) as u8,
        ((b + m) * 255.0) as u8,
    )
}

/// An async video test source that uses tokio timers for precise framerate control.
///
/// This is the async version of [`VideoTestSrc`] that uses `tokio::time::Interval`
/// for precise, non-blocking framerate limiting. This is ideal for use in async
/// pipelines where blocking the executor is undesirable.
///
/// # Example
///
/// ```rust,ignore
/// use parallax::elements::{AsyncVideoTestSrc, VideoPattern};
///
/// // Generate SMPTE color bars at 30fps in live mode
/// let mut src = AsyncVideoTestSrc::new()
///     .with_pattern(VideoPattern::SmpteColorBars)
///     .with_resolution(1920, 1080)
///     .with_framerate(30, 1)
///     .live(true);
///
/// // In an async context
/// while let Some(buffer) = src.produce().await? {
///     // Process frame...
/// }
/// ```
pub struct AsyncVideoTestSrc {
    name: String,
    pattern: VideoPattern,
    pixel_format: TestFormat,
    width: u32,
    height: u32,
    framerate_num: u32,
    framerate_den: u32,
    num_frames: Option<u64>,
    sequence: u64,
    frames_produced: u64,
    /// Whether to apply framerate limiting using tokio timer.
    live: bool,
    /// Tokio interval for framerate timing (lazily initialized).
    interval: Option<tokio::time::Interval>,
    // Pattern-specific state
    solid_color: (u8, u8, u8),
    checker_size: u32,
    ball_x: f32,
    ball_y: f32,
    ball_vx: f32,
    ball_vy: f32,
    ball_radius: f32,
    rng_state: u64,
    /// The picture of a pattern that does not move, drawn once.
    still: Still,
}

impl AsyncVideoTestSrc {
    /// Create a new async video test source with default settings.
    ///
    /// Defaults to SMPTE color bars at 640x480 @ 30fps, non-live (no framerate limiting).
    pub fn new() -> Self {
        Self {
            name: "async-videotestsrc".to_string(),
            pattern: VideoPattern::default(),
            pixel_format: TestFormat::default(),
            width: 640,
            height: 480,
            framerate_num: 30,
            framerate_den: 1,
            num_frames: None,
            sequence: 0,
            frames_produced: 0,
            live: false,
            interval: None,
            solid_color: (128, 128, 128),
            checker_size: 32,
            ball_x: 100.0,
            ball_y: 100.0,
            ball_vx: 3.0,
            ball_vy: 2.0,
            ball_radius: 30.0,
            rng_state: 0x853c49e6748fea9b,
            still: Still::default(),
        }
    }

    /// Set the test pattern.
    pub fn with_pattern(mut self, pattern: VideoPattern) -> Self {
        self.pattern = pattern;
        self
    }

    /// Set the pixel format: `Rgb24`, `Rgba`, `Bgr24` or `Bgra`; anything else
    /// is an `InvalidCaps` error, since the patterns are drawn in packed RGB.
    pub fn with_pixel_format(mut self, format: crate::format::PixelFormat) -> Result<Self> {
        self.pixel_format = format.try_into()?;
        Ok(self)
    }

    /// Set the video resolution.
    pub fn with_resolution(mut self, width: u32, height: u32) -> Self {
        self.width = width;
        self.height = height;
        self.ball_x = width as f32 / 4.0;
        self.ball_y = height as f32 / 4.0;
        self
    }

    /// Set the framerate as numerator/denominator.
    ///
    /// Common values:
    /// - 30/1 = 30fps
    /// - 60/1 = 60fps
    /// - 24000/1001 ≈ 23.976fps (NTSC film)
    /// - 30000/1001 ≈ 29.97fps (NTSC video)
    pub fn with_framerate(mut self, num: u32, den: u32) -> Self {
        self.framerate_num = num;
        self.framerate_den = den;
        // Reset interval so it gets recreated with new framerate
        self.interval = None;
        self
    }

    /// Set the number of frames to produce (None = infinite).
    pub fn with_num_frames(mut self, count: u64) -> Self {
        self.num_frames = Some(count);
        self
    }

    /// Set a custom name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Set the solid color (for SolidColor pattern).
    pub fn with_solid_color(mut self, r: u8, g: u8, b: u8) -> Self {
        self.solid_color = (r, g, b);
        self
    }

    /// Set the checkerboard square size (for Checkerboard pattern).
    pub fn with_checker_size(mut self, size: u32) -> Self {
        self.checker_size = size;
        self
    }

    /// Set the ball radius (for MovingBall pattern).
    pub fn with_ball_radius(mut self, radius: f32) -> Self {
        self.ball_radius = radius;
        self
    }

    /// Set the ball velocity (for MovingBall pattern).
    pub fn with_ball_velocity(mut self, vx: f32, vy: f32) -> Self {
        self.ball_vx = vx;
        self.ball_vy = vy;
        self
    }

    /// Set the random seed (for Snow pattern).
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.rng_state = seed;
        self
    }

    /// Enable live mode (real-time framerate limiting using tokio timer).
    ///
    /// When enabled, the source will use `tokio::time::Interval` to maintain
    /// the configured framerate. This provides precise, non-blocking timing
    /// that works well in async pipelines.
    ///
    /// Default: `false` (no framerate limiting)
    pub fn live(mut self, enabled: bool) -> Self {
        self.live = enabled;
        self
    }

    /// Get the number of frames produced.
    pub fn frames_produced(&self) -> u64 {
        self.frames_produced
    }

    /// Get the frame size in bytes.
    pub fn frame_size(&self) -> usize {
        self.width as usize * self.height as usize * self.pixel_format.bytes_per_pixel()
    }

    /// Get the frame duration.
    pub fn frame_duration(&self) -> ClockTime {
        if self.framerate_num == 0 {
            return ClockTime::NONE;
        }
        ClockTime::from_nanos(
            (self.framerate_den as u64 * 1_000_000_000) / self.framerate_num as u64,
        )
    }

    /// Reset the source.
    pub fn reset(&mut self) {
        self.sequence = 0;
        self.frames_produced = 0;
        self.interval = None;
        self.ball_x = self.width as f32 / 4.0;
        self.ball_y = self.height as f32 / 4.0;
    }

    // Simple xorshift64 PRNG
    fn next_random(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        x
    }

    /// Ensure the interval is initialized for live mode.
    fn ensure_interval(&mut self) {
        if self.live && self.interval.is_none() {
            let frame_duration = self.frame_duration();
            if !frame_duration.is_none() {
                let duration = Duration::from_nanos(frame_duration.nanos());
                let mut interval = tokio::time::interval(duration);
                // Use MissedTickBehavior::Skip to avoid catching up if we fall behind
                interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                self.interval = Some(interval);
            }
        }
    }

    /// One frame into `data`: drawn if the pattern moves, copied from the
    /// one drawing of it if it does not.
    fn fill_frame(&mut self, data: &mut [u8]) {
        if !self.pattern.is_still() {
            return self.render(data);
        }
        let key = (
            self.pattern,
            self.pixel_format,
            (self.width, self.height),
            self.solid_color,
            self.checker_size,
        );
        if self.still.key != Some(key) {
            let mut frame = std::mem::take(&mut self.still.frame);
            frame.clear();
            frame.resize(self.frame_size(), 0);
            self.render(&mut frame);
            self.still = Still {
                key: Some(key),
                frame,
            };
        }
        let len = data.len().min(self.still.frame.len());
        data[..len].copy_from_slice(&self.still.frame[..len]);
    }

    /// Draw the pattern, a pixel at a time.
    fn render(&mut self, data: &mut [u8]) {
        match self.pattern {
            VideoPattern::SmpteColorBars => self.fill_smpte_bars(data),
            VideoPattern::Checkerboard => self.fill_checkerboard(data),
            VideoPattern::SolidColor => self.fill_solid_color(data),
            VideoPattern::MovingBall => self.fill_moving_ball(data),
            VideoPattern::Gradient => self.fill_gradient(data),
            VideoPattern::Black => self.fill_solid(data, 0, 0, 0),
            VideoPattern::White => self.fill_solid(data, 255, 255, 255),
            VideoPattern::Red => self.fill_solid(data, 255, 0, 0),
            VideoPattern::Green => self.fill_solid(data, 0, 255, 0),
            VideoPattern::Blue => self.fill_solid(data, 0, 0, 255),
            VideoPattern::Circular => self.fill_circular(data),
            VideoPattern::Snow => self.fill_snow(data),
        }
    }

    fn fill_solid(&self, data: &mut [u8], r: u8, g: u8, b: u8) {
        let bpp = self.pixel_format.bytes_per_pixel();
        let mut pixel = [0u8; 4];
        self.pixel_format
            .write_pixel(&mut pixel[..bpp], r, g, b, 255);
        // The moving ball clears its frame with this, every frame.
        for out in data[..self.frame_size()].chunks_exact_mut(bpp) {
            out.copy_from_slice(&pixel[..bpp]);
        }
    }

    fn fill_solid_color(&self, data: &mut [u8]) {
        let (r, g, b) = self.solid_color;
        self.fill_solid(data, r, g, b);
    }

    fn fill_smpte_bars(&self, data: &mut [u8]) {
        let bars: [(u8, u8, u8); 7] = [
            (191, 191, 191),
            (191, 191, 0),
            (0, 191, 191),
            (0, 191, 0),
            (191, 0, 191),
            (191, 0, 0),
            (0, 0, 191),
        ];

        let bpp = self.pixel_format.bytes_per_pixel();
        let top_section_height = (self.height * 2) / 3;
        let bar_width = self.width / 7;

        for y in 0..self.height {
            for x in 0..self.width {
                let offset = ((y * self.width + x) as usize) * bpp;

                let (r, g, b) = if y < top_section_height {
                    let bar_idx = (x / bar_width).min(6) as usize;
                    bars[bar_idx]
                } else {
                    let section = (x * 7) / self.width;
                    match section {
                        0 => (0, 33, 76),
                        1 => (255, 255, 255),
                        2 => (50, 0, 106),
                        3 => (0, 0, 0),
                        4 => {
                            if (x % 20) < 10 {
                                (0, 0, 0)
                            } else {
                                (9, 9, 9)
                            }
                        }
                        5 => (0, 0, 0),
                        6 => (19, 19, 19),
                        _ => (0, 0, 0),
                    }
                };

                self.pixel_format
                    .write_pixel(&mut data[offset..offset + bpp], r, g, b, 255);
            }
        }
    }

    fn fill_checkerboard(&self, data: &mut [u8]) {
        let bpp = self.pixel_format.bytes_per_pixel();
        let size = self.checker_size.max(1);

        for y in 0..self.height {
            for x in 0..self.width {
                let offset = ((y * self.width + x) as usize) * bpp;
                let checker_x = x / size;
                let checker_y = y / size;
                let is_white = (checker_x + checker_y).is_multiple_of(2);

                let (r, g, b) = if is_white { (255, 255, 255) } else { (0, 0, 0) };

                self.pixel_format
                    .write_pixel(&mut data[offset..offset + bpp], r, g, b, 255);
            }
        }
    }

    fn fill_moving_ball(&mut self, data: &mut [u8]) {
        self.fill_solid(data, 0, 0, 0);

        let bpp = self.pixel_format.bytes_per_pixel();
        let radius = self.ball_radius;
        let radius_sq = radius * radius;

        let min_x = ((self.ball_x - radius).max(0.0)) as u32;
        let max_x = ((self.ball_x + radius).min(self.width as f32 - 1.0)) as u32;
        let min_y = ((self.ball_y - radius).max(0.0)) as u32;
        let max_y = ((self.ball_y + radius).min(self.height as f32 - 1.0)) as u32;

        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let dx = x as f32 - self.ball_x;
                let dy = y as f32 - self.ball_y;
                if dx * dx + dy * dy <= radius_sq {
                    let offset = ((y * self.width + x) as usize) * bpp;
                    let hue = (self.sequence * 5) % 360;
                    let (r, g, b) = hsv_to_rgb(hue as f32, 1.0, 1.0);
                    self.pixel_format
                        .write_pixel(&mut data[offset..offset + bpp], r, g, b, 255);
                }
            }
        }

        self.ball_x += self.ball_vx;
        self.ball_y += self.ball_vy;

        if self.ball_x - radius < 0.0 || self.ball_x + radius >= self.width as f32 {
            self.ball_vx = -self.ball_vx;
            self.ball_x = self.ball_x.clamp(radius, self.width as f32 - radius - 1.0);
        }
        if self.ball_y - radius < 0.0 || self.ball_y + radius >= self.height as f32 {
            self.ball_vy = -self.ball_vy;
            self.ball_y = self.ball_y.clamp(radius, self.height as f32 - radius - 1.0);
        }
    }

    fn fill_gradient(&self, data: &mut [u8]) {
        let bpp = self.pixel_format.bytes_per_pixel();

        for y in 0..self.height {
            for x in 0..self.width {
                let offset = ((y * self.width + x) as usize) * bpp;
                let hue = (x as f32 / self.width as f32) * 360.0;
                let (r, g, b) = hsv_to_rgb(hue, 1.0, 1.0);
                self.pixel_format
                    .write_pixel(&mut data[offset..offset + bpp], r, g, b, 255);
            }
        }
    }

    fn fill_circular(&self, data: &mut [u8]) {
        let bpp = self.pixel_format.bytes_per_pixel();
        let cx = self.width as f32 / 2.0;
        let cy = self.height as f32 / 2.0;
        let max_dist = (cx * cx + cy * cy).sqrt();

        for y in 0..self.height {
            for x in 0..self.width {
                let offset = ((y * self.width + x) as usize) * bpp;
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let dist = (dx * dx + dy * dy).sqrt();
                let normalized = dist / max_dist;

                let ring = ((normalized * 10.0) as u32) % 2;
                let intensity = if ring == 0 { 255 } else { 0 };

                self.pixel_format.write_pixel(
                    &mut data[offset..offset + bpp],
                    intensity,
                    intensity,
                    intensity,
                    255,
                );
            }
        }
    }

    fn fill_snow(&mut self, data: &mut [u8]) {
        let bpp = self.pixel_format.bytes_per_pixel();

        for y in 0..self.height {
            for x in 0..self.width {
                let offset = ((y * self.width + x) as usize) * bpp;
                let intensity = (self.next_random() & 0xFF) as u8;
                self.pixel_format.write_pixel(
                    &mut data[offset..offset + bpp],
                    intensity,
                    intensity,
                    intensity,
                    255,
                );
            }
        }
    }
}

impl Default for AsyncVideoTestSrc {
    fn default() -> Self {
        Self::new()
    }
}

impl crate::element::AsyncSource for AsyncVideoTestSrc {
    async fn produce(&mut self, ctx: &mut ProduceContext<'_>) -> Result<ProduceResult> {
        // Check frame limit
        if let Some(max) = self.num_frames
            && self.sequence >= max
        {
            return Ok(ProduceResult::Eos);
        }

        // Wait for next frame time using tokio interval (only in live mode)
        if self.live {
            self.ensure_interval();
            if let Some(ref mut interval) = self.interval {
                interval.tick().await;
            }
        }

        // Get the output buffer from context
        let frame_size = self.frame_size();
        let output = ctx.output();

        // Ensure we have enough space
        let write_size = output.len().min(frame_size);
        self.fill_frame(&mut output[..write_size]);

        // Calculate PTS based on frame number and framerate
        let pts = ClockTime::from_nanos(
            (self.sequence * self.framerate_den as u64 * 1_000_000_000) / self.framerate_num as u64,
        );

        // Set metadata
        ctx.set_sequence(self.sequence);
        ctx.set_pts(pts);
        ctx.metadata_mut().duration = self.frame_duration();
        ctx.set_keyframe(); // Video test patterns are always keyframes
        // Geometry travels in-band: say what these bytes are.
        ctx.metadata_mut()
            .set_video_dims(self.width, self.height, self.pixel_format.into());
        ctx.metadata_mut()
            .set_framerate(crate::format::Framerate::new(
                self.framerate_num,
                self.framerate_den,
            ));

        self.sequence += 1;
        self.frames_produced += 1;

        Ok(ProduceResult::Produced(write_size))
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn preferred_buffer_size(&self) -> Option<usize> {
        Some(self.frame_size())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A still pattern is drawn once and copied: every frame is the drawing,
    /// and a source told something else afterwards draws again.
    #[test]
    fn a_still_pattern_is_the_same_picture_however_it_gets_there() {
        for pattern in [
            VideoPattern::SmpteColorBars,
            VideoPattern::Checkerboard,
            VideoPattern::Gradient,
            VideoPattern::Circular,
            VideoPattern::SolidColor,
            VideoPattern::Red,
        ] {
            let mut src = VideoTestSrc::new()
                .with_pattern(pattern)
                .with_resolution(64, 48)
                .with_solid_color(10, 20, 30);
            let mut drawn = vec![0u8; src.frame_size()];
            src.render(&mut drawn);
            for _ in 0..3 {
                // As `produce` would between frames: a pattern that read any
                // of this would differ from its first drawing.
                src.sequence += 1;
                src.frames_produced += 1;
                src.next_random();
                let mut frame = vec![0u8; src.frame_size()];
                let mut again = vec![0u8; src.frame_size()];
                src.render(&mut again);
                assert_eq!(again, drawn, "{pattern:?} drawn again");
                src.fill_frame(&mut frame);
                assert_eq!(frame, drawn, "{pattern:?}");
            }

            // The same source, reconfigured: not the picture it kept.
            let mut src = src
                .with_resolution(32, 32)
                .with_pattern(VideoPattern::White);
            let mut frame = vec![0u8; src.frame_size()];
            src.fill_frame(&mut frame);
            assert!(frame.iter().all(|&b| b == 255), "{pattern:?} then white");
        }

        // One thing changed at a time, each of them part of the picture.
        let mut src = VideoTestSrc::new()
            .with_pattern(VideoPattern::SolidColor)
            .with_resolution(16, 16)
            .with_solid_color(1, 2, 3);
        let picture = |src: &mut VideoTestSrc| {
            let mut frame = vec![0u8; src.frame_size()];
            src.fill_frame(&mut frame);
            frame
        };
        let first = picture(&mut src);
        let mut src = src.with_solid_color(200, 2, 3);
        let recoloured = picture(&mut src);
        assert_ne!(recoloured[..4], first[..4], "the colour");

        let mut src = VideoTestSrc::new()
            .with_pattern(VideoPattern::Checkerboard)
            .with_resolution(32, 32)
            .with_checker_size(4);
        let fine = picture(&mut src);
        let mut src = src.with_checker_size(16);
        assert_ne!(picture(&mut src), fine, "the checker size");
        // A narrower frame of the same squares is other rows, not the first
        // bytes of the wide one.
        let coarse = picture(&mut src);
        let mut src = src.with_resolution(24, 32);
        let mut drawn = vec![0u8; src.frame_size()];
        src.render(&mut drawn);
        assert_ne!(drawn[..], coarse[..drawn.len()]);
        assert_eq!(picture(&mut src), drawn, "the size");

        // The async source keeps a picture the same way.
        let mut src = AsyncVideoTestSrc::new()
            .with_pattern(VideoPattern::Gradient)
            .with_resolution(64, 48);
        let mut drawn = vec![0u8; src.frame_size()];
        src.render(&mut drawn);
        for _ in 0..2 {
            let mut frame = vec![0u8; src.frame_size()];
            src.fill_frame(&mut frame);
            assert_eq!(frame, drawn);
        }

        // A pattern that moves is drawn every time.
        let mut src = VideoTestSrc::new()
            .with_pattern(VideoPattern::MovingBall)
            .with_ball_radius(8.0)
            .with_resolution(64, 48);
        let (mut first, mut second) = (vec![0u8; src.frame_size()], vec![0u8; src.frame_size()]);
        src.fill_frame(&mut first);
        src.fill_frame(&mut second);
        assert_ne!(first, second);
    }
    use crate::buffer::Buffer;
    use crate::element::Source;
    use crate::format::PixelFormat;
    use crate::memory::SharedArena;
    use std::sync::OnceLock;

    fn test_arena() -> &'static SharedArena {
        static ARENA: OnceLock<SharedArena> = OnceLock::new();
        // Use 256 slots to handle parallel test execution
        ARENA.get_or_init(|| SharedArena::new(100 * 100 * 4, 256).unwrap())
    }

    // Helper to produce a buffer using SharedArena
    fn produce_buffer(src: &mut VideoTestSrc) -> Option<Buffer> {
        let arena = test_arena();
        arena.reclaim(); // Reclaim any released slots
        let slot = arena.acquire().unwrap();
        let mut ctx = ProduceContext::new(slot);
        match src.produce(&mut ctx).unwrap() {
            ProduceResult::Produced(n) => Some(ctx.finalize(n)),
            ProduceResult::Eos => None,
            _ => None,
        }
    }

    // Helper to check if produce returns Eos
    fn is_eos(src: &mut VideoTestSrc) -> bool {
        let arena = test_arena();
        arena.reclaim(); // Reclaim any released slots
        let slot = arena.acquire().unwrap();
        let mut ctx = ProduceContext::new(slot);
        matches!(src.produce(&mut ctx).unwrap(), ProduceResult::Eos)
    }

    #[test]
    fn test_videotestsrc_default() {
        let src = VideoTestSrc::new();
        assert_eq!(src.width, 640);
        assert_eq!(src.height, 480);
        assert_eq!(src.framerate_num, 30);
        assert_eq!(src.framerate_den, 1);
        assert_eq!(src.pattern, VideoPattern::SmpteColorBars);
    }

    #[test]
    fn test_videotestsrc_frame_size() {
        let src = VideoTestSrc::new()
            .with_resolution(100, 100)
            .with_pixel_format(PixelFormat::Rgb24)
            .unwrap();
        assert_eq!(src.frame_size(), 100 * 100 * 3);

        let src = VideoTestSrc::new()
            .with_resolution(100, 100)
            .with_pixel_format(PixelFormat::Rgba)
            .unwrap();
        assert_eq!(src.frame_size(), 100 * 100 * 4);
    }

    #[test]
    fn test_videotestsrc_frame_duration() {
        let src = VideoTestSrc::new().with_framerate(30, 1);
        let duration = src.frame_duration();
        assert_eq!(duration.millis(), 33); // ~33.3ms

        let src = VideoTestSrc::new().with_framerate(60, 1);
        let duration = src.frame_duration();
        assert_eq!(duration.millis(), 16); // ~16.6ms
    }

    #[test]
    fn test_videotestsrc_produce_smpte() {
        let mut src = VideoTestSrc::new()
            .with_pattern(VideoPattern::SmpteColorBars)
            .with_resolution(100, 100)
            .with_num_frames(1);

        let buf = produce_buffer(&mut src).unwrap();
        assert_eq!(buf.len(), 100 * 100 * 3);
        assert!(buf.metadata().is_keyframe());
    }

    #[test]
    fn test_videotestsrc_produce_checkerboard() {
        let mut src = VideoTestSrc::new()
            .with_pattern(VideoPattern::Checkerboard)
            .with_checker_size(10)
            .with_resolution(100, 100)
            .with_num_frames(1);

        let buf = produce_buffer(&mut src).unwrap();
        let data = buf.as_bytes();

        // First pixel should be white (255, 255, 255)
        assert_eq!(data[0], 255);
        assert_eq!(data[1], 255);
        assert_eq!(data[2], 255);

        // Pixel at (10, 0) should be black (0, 0, 0)
        let offset = 10 * 3;
        assert_eq!(data[offset], 0);
        assert_eq!(data[offset + 1], 0);
        assert_eq!(data[offset + 2], 0);
    }

    #[test]
    fn test_videotestsrc_produce_solid_color() {
        let mut src = VideoTestSrc::new()
            .with_pattern(VideoPattern::SolidColor)
            .with_solid_color(128, 64, 32)
            .with_resolution(10, 10)
            .with_num_frames(1);

        let buf = produce_buffer(&mut src).unwrap();
        let data = buf.as_bytes();

        // Every pixel should be (128, 64, 32)
        for i in 0..10 * 10 {
            assert_eq!(data[i * 3], 128);
            assert_eq!(data[i * 3 + 1], 64);
            assert_eq!(data[i * 3 + 2], 32);
        }
    }

    #[test]
    fn test_videotestsrc_produce_black() {
        let mut src = VideoTestSrc::new()
            .with_pattern(VideoPattern::Black)
            .with_resolution(10, 10)
            .with_num_frames(1);

        let buf = produce_buffer(&mut src).unwrap();
        let data = buf.as_bytes();

        assert!(data.iter().all(|&b| b == 0));
    }

    #[test]
    fn test_videotestsrc_produce_white() {
        let mut src = VideoTestSrc::new()
            .with_pattern(VideoPattern::White)
            .with_resolution(10, 10)
            .with_num_frames(1);

        let buf = produce_buffer(&mut src).unwrap();
        let data = buf.as_bytes();

        assert!(data.iter().all(|&b| b == 255));
    }

    #[test]
    fn test_videotestsrc_moving_ball() {
        let mut src = VideoTestSrc::new()
            .with_pattern(VideoPattern::MovingBall)
            .with_resolution(100, 100)
            .with_ball_radius(10.0)
            .with_num_frames(10);

        // Produce multiple frames to test ball movement
        for _ in 0..10 {
            let buf = produce_buffer(&mut src);
            assert!(buf.is_some());
        }

        // Should return Eos after 10 frames
        assert!(is_eos(&mut src));
    }

    #[test]
    fn test_videotestsrc_num_frames() {
        let mut src = VideoTestSrc::new()
            .with_resolution(10, 10)
            .with_num_frames(3);

        assert!(produce_buffer(&mut src).is_some());
        assert!(produce_buffer(&mut src).is_some());
        assert!(produce_buffer(&mut src).is_some());
        assert!(is_eos(&mut src));

        assert_eq!(src.frames_produced(), 3);
    }

    #[test]
    fn test_videotestsrc_sequence_and_pts() {
        let mut src = VideoTestSrc::new()
            .with_resolution(10, 10)
            .with_framerate(30, 1)
            .with_num_frames(3);

        let buf = produce_buffer(&mut src).unwrap();
        assert_eq!(buf.metadata().sequence, 0);
        assert_eq!(buf.metadata().pts.nanos(), 0);

        let buf = produce_buffer(&mut src).unwrap();
        assert_eq!(buf.metadata().sequence, 1);
        // At 30fps, frame 1 is at ~33.3ms
        assert!(buf.metadata().pts.millis() >= 33 && buf.metadata().pts.millis() <= 34);

        let buf = produce_buffer(&mut src).unwrap();
        assert_eq!(buf.metadata().sequence, 2);
        assert!(buf.metadata().pts.millis() >= 66 && buf.metadata().pts.millis() <= 67);
    }

    #[test]
    fn test_videotestsrc_reset() {
        let mut src = VideoTestSrc::new()
            .with_resolution(10, 10)
            .with_num_frames(2);

        produce_buffer(&mut src);
        produce_buffer(&mut src);
        assert!(is_eos(&mut src));

        src.reset();

        assert!(produce_buffer(&mut src).is_some());
        assert_eq!(src.frames_produced(), 1);
    }

    #[test]
    fn test_videotestsrc_rgba_format() {
        let mut src = VideoTestSrc::new()
            .with_pattern(VideoPattern::Red)
            .with_pixel_format(PixelFormat::Rgba)
            .unwrap()
            .with_resolution(10, 10)
            .with_num_frames(1);

        let buf = produce_buffer(&mut src).unwrap();
        let data = buf.as_bytes();

        // RGBA: red should be (255, 0, 0, 255)
        assert_eq!(data[0], 255); // R
        assert_eq!(data[1], 0); // G
        assert_eq!(data[2], 0); // B
        assert_eq!(data[3], 255); // A
    }

    #[test]
    fn test_videotestsrc_bgr_format() {
        let mut src = VideoTestSrc::new()
            .with_pattern(VideoPattern::Red)
            .with_pixel_format(PixelFormat::Bgr24)
            .unwrap()
            .with_resolution(10, 10)
            .with_num_frames(1);

        let buf = produce_buffer(&mut src).unwrap();
        let data = buf.as_bytes();

        // BGR: red should be (0, 0, 255)
        assert_eq!(data[0], 0); // B
        assert_eq!(data[1], 0); // G
        assert_eq!(data[2], 255); // R
    }

    #[test]
    fn test_videotestsrc_snow_reproducible() {
        let mut src1 = VideoTestSrc::new()
            .with_pattern(VideoPattern::Snow)
            .with_resolution(10, 10)
            .with_seed(12345)
            .with_num_frames(1);

        let mut src2 = VideoTestSrc::new()
            .with_pattern(VideoPattern::Snow)
            .with_resolution(10, 10)
            .with_seed(12345)
            .with_num_frames(1);

        let buf1 = produce_buffer(&mut src1).unwrap();
        let buf2 = produce_buffer(&mut src2).unwrap();

        assert_eq!(buf1.as_bytes(), buf2.as_bytes());
    }

    #[test]
    fn test_videotestsrc_gradient() {
        let mut src = VideoTestSrc::new()
            .with_pattern(VideoPattern::Gradient)
            .with_resolution(360, 1)
            .with_num_frames(1);

        let buf = produce_buffer(&mut src).unwrap();
        let data = buf.as_bytes();

        // First pixel should be red-ish (hue = 0)
        assert!(data[0] > 200); // R high
        assert!(data[1] < 50); // G low
        assert!(data[2] < 50); // B low

        // Pixel at x=60 should be yellow-ish (hue = 60)
        let offset = 60 * 3;
        assert!(data[offset] > 200); // R high
        assert!(data[offset + 1] > 200); // G high
        assert!(data[offset + 2] < 50); // B low
    }

    #[test]
    fn test_videotestsrc_with_name() {
        let src = VideoTestSrc::new().with_name("my-video-test");
        assert_eq!(src.name(), "my-video-test");
    }

    #[test]
    fn test_videotestsrc_preferred_buffer_size() {
        let src = VideoTestSrc::new()
            .with_resolution(100, 100)
            .with_pixel_format(PixelFormat::Rgb24)
            .unwrap();
        assert_eq!(src.preferred_buffer_size(), Some(100 * 100 * 3));
    }

    #[test]
    fn test_hsv_to_rgb() {
        // Red
        let (r, g, b) = hsv_to_rgb(0.0, 1.0, 1.0);
        assert_eq!((r, g, b), (255, 0, 0));

        // Green
        let (r, g, b) = hsv_to_rgb(120.0, 1.0, 1.0);
        assert_eq!((r, g, b), (0, 255, 0));

        // Blue
        let (r, g, b) = hsv_to_rgb(240.0, 1.0, 1.0);
        assert_eq!((r, g, b), (0, 0, 255));

        // White
        let (r, g, b) = hsv_to_rgb(0.0, 0.0, 1.0);
        assert_eq!((r, g, b), (255, 255, 255));

        // Black
        let (r, g, b) = hsv_to_rgb(0.0, 0.0, 0.0);
        assert_eq!((r, g, b), (0, 0, 0));
    }

    // =========================================================================
    // AsyncVideoTestSrc tests
    // =========================================================================

    // Helper to produce a buffer using SharedArena for async sources
    async fn async_produce_buffer(src: &mut AsyncVideoTestSrc) -> Option<Buffer> {
        use crate::element::AsyncSource;
        let slot = test_arena().acquire().unwrap();
        let mut ctx = ProduceContext::new(slot);
        match src.produce(&mut ctx).await.unwrap() {
            ProduceResult::Produced(n) => Some(ctx.finalize(n)),
            ProduceResult::Eos => None,
            _ => None,
        }
    }

    // Helper to check if async produce returns Eos
    async fn async_is_eos(src: &mut AsyncVideoTestSrc) -> bool {
        use crate::element::AsyncSource;
        let slot = test_arena().acquire().unwrap();
        let mut ctx = ProduceContext::new(slot);
        matches!(src.produce(&mut ctx).await.unwrap(), ProduceResult::Eos)
    }

    #[test]
    fn test_async_videotestsrc_default() {
        let src = AsyncVideoTestSrc::new();
        assert_eq!(src.width, 640);
        assert_eq!(src.height, 480);
        assert_eq!(src.framerate_num, 30);
        assert_eq!(src.framerate_den, 1);
        assert_eq!(src.pattern, VideoPattern::SmpteColorBars);
        assert!(!src.live);
    }

    #[test]
    fn test_async_videotestsrc_frame_size() {
        let src = AsyncVideoTestSrc::new()
            .with_resolution(100, 100)
            .with_pixel_format(PixelFormat::Rgb24)
            .unwrap();
        assert_eq!(src.frame_size(), 100 * 100 * 3);

        let src = AsyncVideoTestSrc::new()
            .with_resolution(100, 100)
            .with_pixel_format(PixelFormat::Rgba)
            .unwrap();
        assert_eq!(src.frame_size(), 100 * 100 * 4);
    }

    #[tokio::test]
    async fn test_async_videotestsrc_produce_smpte() {
        let mut src = AsyncVideoTestSrc::new()
            .with_pattern(VideoPattern::SmpteColorBars)
            .with_resolution(100, 100)
            .with_num_frames(1);

        let buf = async_produce_buffer(&mut src).await.unwrap();
        assert_eq!(buf.len(), 100 * 100 * 3);
        assert!(buf.metadata().is_keyframe());
    }

    #[tokio::test]
    async fn test_async_videotestsrc_produce_checkerboard() {
        let mut src = AsyncVideoTestSrc::new()
            .with_pattern(VideoPattern::Checkerboard)
            .with_checker_size(10)
            .with_resolution(100, 100)
            .with_num_frames(1);

        let buf = async_produce_buffer(&mut src).await.unwrap();
        let data = buf.as_bytes();

        // First pixel should be white (255, 255, 255)
        assert_eq!(data[0], 255);
        assert_eq!(data[1], 255);
        assert_eq!(data[2], 255);

        // Pixel at (10, 0) should be black (0, 0, 0)
        let offset = 10 * 3;
        assert_eq!(data[offset], 0);
        assert_eq!(data[offset + 1], 0);
        assert_eq!(data[offset + 2], 0);
    }

    #[tokio::test]
    async fn test_async_videotestsrc_num_frames() {
        let mut src = AsyncVideoTestSrc::new()
            .with_resolution(10, 10)
            .with_num_frames(3);

        assert!(async_produce_buffer(&mut src).await.is_some());
        assert!(async_produce_buffer(&mut src).await.is_some());
        assert!(async_produce_buffer(&mut src).await.is_some());
        assert!(async_is_eos(&mut src).await);

        assert_eq!(src.frames_produced(), 3);
    }

    #[tokio::test]
    async fn test_async_videotestsrc_sequence_and_pts() {
        let mut src = AsyncVideoTestSrc::new()
            .with_resolution(10, 10)
            .with_framerate(30, 1)
            .with_num_frames(3);

        let buf = async_produce_buffer(&mut src).await.unwrap();
        assert_eq!(buf.metadata().sequence, 0);
        assert_eq!(buf.metadata().pts.nanos(), 0);

        let buf = async_produce_buffer(&mut src).await.unwrap();
        assert_eq!(buf.metadata().sequence, 1);
        assert!(buf.metadata().pts.millis() >= 33 && buf.metadata().pts.millis() <= 34);

        let buf = async_produce_buffer(&mut src).await.unwrap();
        assert_eq!(buf.metadata().sequence, 2);
        assert!(buf.metadata().pts.millis() >= 66 && buf.metadata().pts.millis() <= 67);
    }

    #[tokio::test]
    async fn test_async_videotestsrc_reset() {
        let mut src = AsyncVideoTestSrc::new()
            .with_resolution(10, 10)
            .with_num_frames(2);

        async_produce_buffer(&mut src).await;
        async_produce_buffer(&mut src).await;
        assert!(async_is_eos(&mut src).await);

        src.reset();

        assert!(async_produce_buffer(&mut src).await.is_some());
        assert_eq!(src.frames_produced(), 1);
    }

    #[tokio::test]
    async fn test_async_videotestsrc_live_mode_timing() {
        use std::time::Instant;

        // Test that live mode respects framerate timing
        let mut src = AsyncVideoTestSrc::new()
            .with_resolution(10, 10)
            .with_framerate(60, 1) // 60fps = ~16.6ms per frame
            .with_num_frames(3)
            .live(true);

        let start = Instant::now();

        // Produce 3 frames
        async_produce_buffer(&mut src).await;
        async_produce_buffer(&mut src).await;
        async_produce_buffer(&mut src).await;

        let elapsed = start.elapsed();

        // Should take at least 2 frame intervals (~33ms for 60fps)
        // Using a generous lower bound to account for timing variations
        assert!(
            elapsed >= Duration::from_millis(25),
            "Expected at least 25ms for 3 frames at 60fps, got {:?}",
            elapsed
        );
    }

    #[tokio::test]
    async fn test_async_videotestsrc_non_live_mode_fast() {
        use std::time::Instant;

        // Test that non-live mode produces frames as fast as possible
        let mut src = AsyncVideoTestSrc::new()
            .with_resolution(10, 10)
            .with_framerate(1, 1) // 1fps = 1000ms per frame (but we're not live)
            .with_num_frames(10)
            .live(false);

        let start = Instant::now();

        // Produce 10 frames
        for _ in 0..10 {
            async_produce_buffer(&mut src).await;
        }

        let elapsed = start.elapsed();

        // Non-live mode should produce frames very quickly (< 100ms total)
        assert!(
            elapsed < Duration::from_millis(100),
            "Non-live mode should be fast, took {:?}",
            elapsed
        );
    }

    #[tokio::test]
    async fn test_async_videotestsrc_moving_ball() {
        let mut src = AsyncVideoTestSrc::new()
            .with_pattern(VideoPattern::MovingBall)
            .with_resolution(100, 100)
            .with_ball_radius(10.0)
            .with_num_frames(10);

        // Produce multiple frames to test ball movement
        for _ in 0..10 {
            let buf = async_produce_buffer(&mut src).await;
            assert!(buf.is_some());
        }

        // Should return Eos after 10 frames
        assert!(async_is_eos(&mut src).await);
    }

    #[tokio::test]
    async fn test_async_videotestsrc_snow_reproducible() {
        let mut src1 = AsyncVideoTestSrc::new()
            .with_pattern(VideoPattern::Snow)
            .with_resolution(10, 10)
            .with_seed(12345)
            .with_num_frames(1);

        let mut src2 = AsyncVideoTestSrc::new()
            .with_pattern(VideoPattern::Snow)
            .with_resolution(10, 10)
            .with_seed(12345)
            .with_num_frames(1);

        let buf1 = async_produce_buffer(&mut src1).await.unwrap();
        let buf2 = async_produce_buffer(&mut src2).await.unwrap();

        assert_eq!(buf1.as_bytes(), buf2.as_bytes());
    }

    #[test]
    fn test_async_videotestsrc_with_name() {
        let src = AsyncVideoTestSrc::new().with_name("my-async-video-test");
        assert_eq!(src.name, "my-async-video-test");
    }

    #[test]
    fn test_async_videotestsrc_preferred_buffer_size() {
        use crate::element::AsyncSource;
        let src = AsyncVideoTestSrc::new()
            .with_resolution(100, 100)
            .with_pixel_format(PixelFormat::Rgb24)
            .unwrap();
        assert_eq!(src.preferred_buffer_size(), Some(100 * 100 * 3));
    }

    /// A source *originates* geometry. If it does not stamp it, every element
    /// downstream is left inferring the pixel layout from the buffer size —
    /// which is ambiguous (I420 and NV12 are both w*h*3/2) and is the bug class
    /// the in-band-geometry invariant exists to kill.
    #[test]
    fn produced_buffers_describe_their_own_geometry() {
        for format in [
            PixelFormat::Rgb24,
            PixelFormat::Rgba,
            PixelFormat::Bgr24,
            PixelFormat::Bgra,
        ] {
            let mut src = VideoTestSrc::new()
                .with_resolution(64, 32)
                .with_pixel_format(format)
                .unwrap()
                .with_framerate(10, 1);
            let buffer = produce_buffer(&mut src).expect("a frame");
            let meta = buffer.metadata();

            assert_eq!(meta.video_dims(), Some((64, 32)), "{format:?}");
            assert_eq!(
                meta.video_pixel_format(),
                Some(format),
                "{format:?} must be named, not guessed"
            );
        }
    }

    /// A source that limits its rate must not let `set_video_dims`' 30fps
    /// default stand in for the rate it is actually producing.
    #[test]
    fn produced_buffers_carry_the_real_framerate_not_the_default() {
        let mut src = VideoTestSrc::new()
            .with_resolution(64, 32)
            .with_framerate(10, 1);
        let buffer = produce_buffer(&mut src).expect("a frame");

        let Some(crate::format::MediaFormat::VideoRaw(vf)) = buffer.metadata().format else {
            panic!("expected a raw-video format");
        };
        assert_eq!(vf.framerate, crate::format::Framerate::new(10, 1));
    }

    #[test]
    fn test_async_videotestsrc_builder_methods() {
        let src = AsyncVideoTestSrc::new()
            .with_pattern(VideoPattern::Gradient)
            .with_pixel_format(PixelFormat::Rgba)
            .unwrap()
            .with_resolution(1920, 1080)
            .with_framerate(60, 1)
            .with_num_frames(100)
            .with_solid_color(255, 128, 64)
            .with_checker_size(16)
            .with_ball_radius(50.0)
            .with_ball_velocity(5.0, 3.0)
            .with_seed(999)
            .live(true);

        assert_eq!(src.pattern, VideoPattern::Gradient);
        assert_eq!(src.pixel_format, TestFormat::Rgba32);
        assert_eq!(src.width, 1920);
        assert_eq!(src.height, 1080);
        assert_eq!(src.framerate_num, 60);
        assert_eq!(src.framerate_den, 1);
        assert_eq!(src.num_frames, Some(100));
        assert_eq!(src.solid_color, (255, 128, 64));
        assert_eq!(src.checker_size, 16);
        assert_eq!(src.ball_radius, 50.0);
        assert_eq!(src.ball_vx, 5.0);
        assert_eq!(src.ball_vy, 3.0);
        assert_eq!(src.rng_state, 999);
        assert!(src.live);
    }
}
