//! Generic audio encoder element wrapper.
//!
//! This module provides [`AudioEncoderElement`], a wrapper that adapts any
//! [`AudioEncoder`] to work as a pipeline element.
//!
//! # What it does for the encoder
//!
//! - hands it each buffer as a borrowed view of samples, and a place to put
//!   packets that *is* the pipeline's memory ([`AudioPacketSink`]): Opus and
//!   FDK encode straight into an arena slot, so a packet is never copied
//!   and never visits the heap (#381);
//! - keeps the stream's **sample clock**: a packet's timestamp is the time
//!   of its first sample, counted from where the stream was last anchored.
//!   An encoder frames its input as it pleases — 960 samples for Opus, 1024
//!   for AAC, whatever the buffers hold — so "the timestamp of the buffer
//!   that was going in" is right for no packet in particular, and that is
//!   what every packet used to be given;
//! - says what a packet is: the codec, not the `AudioRaw` of the samples
//!   that went in;
//! - drains the encoder at end of stream.
//!
//! # Example
//!
//! ```rust,ignore
//! use parallax::elements::codec::{AudioEncoderElement, OpusEncoder, OpusApplication};
//!
//! let encoder = OpusEncoder::new(48000, 2, 128000, OpusApplication::Audio)?;
//! let element = AudioEncoderElement::new_s16(encoder, 48000, 2)?;
//! pipeline.add_transform("encoder", element);
//! ```

use super::audio_traits::{AudioEncoder, AudioPacketSink, AudioSamplesRef};
use crate::buffer::{Buffer, MemoryHandle};
use crate::clock::ClockTime;
use crate::element::{ExecutionHints, Output, Transform};
use crate::error::{Error, Result};
use crate::format::MediaFormat;
use crate::format::SampleFormat;
use crate::memory::{OutputArena, OutputBudget, defaults};
use crate::metadata::{BufferFlags, Metadata};

/// How far an input buffer's timestamp may be from where the sample count
/// puts it before the stream is taken to have jumped.
///
/// Timestamps on captured audio wobble — they are stamped when a period
/// arrives, not when it was sampled — and following every wobble would put
/// it into the packets. Past this it is not wobble: something was dropped,
/// or the source restarted.
const RESYNC_TOLERANCE_NS: u64 = 40_000_000;

/// Wraps an [`AudioEncoder`] to work as a pipeline [`Transform`] element.
///
/// See the module docs for what it takes off the encoder's hands.
pub struct AudioEncoderElement<E: AudioEncoder> {
    /// The underlying encoder.
    encoder: E,
    /// Where the encoder's packets go, and the clock they are stamped from.
    packets: AudioPackets,
    /// Whether flush is complete.
    flushed: bool,
    /// Input sample rate.
    sample_rate: u32,
    /// Input channels.
    channels: u32,
    /// Input sample format.
    format: SampleFormat,
    /// Statistics: frames received.
    frames_in: u64,
    /// Statistics: packets produced.
    packets_out: u64,
}

/// The [`AudioPacketSink`] an encoder is handed: packets become pipeline
/// buffers here, in one step, stamped from the sample clock.
struct AudioPackets {
    /// Arena for output buffer allocation.
    arena: OutputArena,
    /// What the packets are.
    codec: crate::format::AudioCodec,
    /// Samples per second, per channel.
    rate: u32,
    /// The time of the first sample counted in `taken` and `given`.
    anchor: Option<u64>,
    /// Samples (per channel) handed to the encoder since the anchor.
    taken: u64,
    /// Samples (per channel) in the packets it has made since the anchor.
    given: u64,
    /// What the buffer being encoded said about itself: a packet starts
    /// from it, and is then told its own time and what it is.
    template: Metadata,
    /// The next packet is the first after a break in the stream.
    discont: bool,
    /// What this call produced. One packet is the ordinary case and takes
    /// no allocation to hold.
    first: Option<Buffer>,
    more: Vec<Buffer>,
}

impl AudioPackets {
    /// `count` samples per channel, as a duration.
    fn span(&self, count: u64) -> u64 {
        (u128::from(count) * 1_000_000_000 / u128::from(self.rate.max(1))) as u64
    }

    /// A buffer of `samples` per channel is about to be encoded.
    ///
    /// Its timestamp is where the sample count says it should be, or the
    /// stream has jumped — and then the count starts again from it, less
    /// what the encoder still holds of the samples before the jump, which
    /// come out first.
    fn begin(&mut self, metadata: &Metadata, samples: usize) {
        self.template = metadata.clone();
        // Zero is a time only on the first buffer. After it, zero is what a
        // source that stamps nothing leaves on every buffer
        // (`Metadata::default().pts`), and read as a time it would be a jump
        // back to the start, every buffer.
        let stamped = metadata
            .pts
            .to_option()
            .map(|pts| pts.nanos())
            .filter(|at| *at > 0 || self.anchor.is_none());
        let expected = self.anchor.map(|anchor| anchor + self.span(self.taken));
        let continuous = match (stamped, expected) {
            (Some(at), Some(expected)) => {
                !metadata.is_discont() && at.abs_diff(expected) <= RESYNC_TOLERANCE_NS
            }
            // Nothing to compare: the first buffer, or an unstamped one.
            (None, _) => !metadata.is_discont(),
            (Some(_), None) => false,
        };
        if !continuous {
            let inside = self.taken.saturating_sub(self.given);
            let at = stamped.or(expected).unwrap_or(0);
            self.anchor = Some(at.saturating_sub(self.span(inside)));
            self.taken = inside;
            self.given = 0;
            // The very first buffer is not a break in anything.
            self.discont = expected.is_some() || metadata.is_discont();
        } else if self.anchor.is_none() {
            // An unstamped stream counts from zero.
            self.anchor = Some(0);
        }
        self.taken += samples as u64;
    }

    /// The stream starts again: nothing counted, nothing waiting to leave.
    /// The next buffer's timestamp is where the count begins — zero
    /// included, which after a seek to the start is a time like any other.
    fn restart(&mut self) {
        self.anchor = None;
        self.taken = 0;
        self.given = 0;
        self.discont = false;
        self.first = None;
        self.more.clear();
    }

    /// What was produced since the last call, as an element's output.
    fn take(&mut self) -> (usize, Output) {
        let more = std::mem::take(&mut self.more);
        match (self.first.take(), more.is_empty()) {
            (None, _) => (0, Output::None),
            (Some(only), true) => (1, Output::Single(only)),
            (Some(first), false) => {
                let mut all = Vec::with_capacity(1 + more.len());
                all.push(first);
                all.extend(more);
                (all.len(), Output::Multiple(all))
            }
        }
    }
}

impl AudioPacketSink for AudioPackets {
    fn write(
        &mut self,
        capacity: usize,
        samples: usize,
        fill: &mut dyn FnMut(&mut [u8]) -> Result<usize>,
    ) -> Result<()> {
        let mut slot = self.arena.acquire(capacity, "audioencoderelement")?;
        let len = fill(&mut slot.data_mut()[..capacity])?;
        if len > capacity {
            return Err(Error::Element(format!(
                "AudioEncoderElement: the encoder reports a {len}-byte packet in {capacity} bytes"
            )));
        }
        if len == 0 {
            // The encoder took the frame and gave nothing back: priming.
            return Ok(());
        }

        let mut metadata = self.template.clone();
        // Its own time: that of its first sample, by count.
        let anchor = self.anchor.unwrap_or(0);
        metadata.pts = ClockTime::from_nanos(anchor + self.span(self.given));
        metadata.dts = ClockTime::NONE;
        metadata.duration =
            ClockTime::from_nanos(self.span(self.given + samples as u64) - self.span(self.given));
        self.given += samples as u64;
        // What it is: a packet of this codec, where its input was samples.
        metadata.format = Some(MediaFormat::Audio(self.codec));
        metadata.planes = None;
        // Any audio packet is somewhere a decoder can start.
        metadata.flags = metadata.flags.insert(BufferFlags::SYNC_POINT);
        metadata.flags = if std::mem::take(&mut self.discont) {
            metadata.flags.insert(BufferFlags::DISCONT)
        } else {
            metadata.flags.remove(BufferFlags::DISCONT)
        };

        let buffer = Buffer::new(MemoryHandle::with_len(slot, len), metadata);
        match self.first {
            None => self.first = Some(buffer),
            Some(_) => self.more.push(buffer),
        }
        Ok(())
    }
}

impl<E: AudioEncoder> AudioEncoderElement<E> {
    /// Create a new audio encoder element wrapper.
    ///
    /// # Arguments
    ///
    /// * `encoder` - The audio encoder to wrap
    /// * `sample_rate` - Expected input sample rate
    /// * `channels` - Expected input channels
    /// * `format` - Expected input sample format
    ///
    /// `Err` for a sample format the encoders do not take — anything but
    /// `S16Le`, `S32Le` and `F32Le`: said here, not at the first buffer.
    pub fn new(encoder: E, sample_rate: u32, channels: u32, format: SampleFormat) -> Result<Self> {
        if !matches!(
            format,
            SampleFormat::S16Le | SampleFormat::S32Le | SampleFormat::F32Le
        ) {
            return Err(crate::error::Error::Config(format!(
                "audio encoder: {format:?} samples are not taken; convert to S16Le, S32Le or \
                 F32Le first (audioconvert)"
            )));
        }
        // Sized by the executor from link capacity; the slot floor is a
        // generous ceiling for a compressed audio packet (Opus tops out near
        // 4000 bytes).
        let arena = OutputArena::new(defaults::AUDIO_SLOT_COUNT).with_min_slot_size(8192);

        Ok(Self {
            packets: AudioPackets {
                arena,
                codec: encoder.codec(),
                rate: sample_rate,
                anchor: None,
                taken: 0,
                given: 0,
                template: Metadata::default(),
                discont: false,
                first: None,
                more: Vec::new(),
            },
            encoder,
            flushed: false,
            sample_rate,
            channels,
            format,
            frames_in: 0,
            packets_out: 0,
        })
    }

    /// Create with default S16 format.
    pub fn new_s16(encoder: E, sample_rate: u32, channels: u32) -> Result<Self> {
        Self::new(encoder, sample_rate, channels, SampleFormat::S16Le)
    }

    /// Get the number of frames received.
    pub fn frames_in(&self) -> u64 {
        self.frames_in
    }

    /// Get the number of packets produced.
    pub fn packets_out(&self) -> u64 {
        self.packets_out
    }

    /// Get a reference to the inner encoder.
    pub fn encoder(&self) -> &E {
        &self.encoder
    }

    /// Get a mutable reference to the inner encoder.
    pub fn encoder_mut(&mut self) -> &mut E {
        &mut self.encoder
    }

    /// View the input buffer as audio samples (no copy).
    ///
    /// The lifetime is named on purpose: the returned view borrows `buffer`,
    /// not `self`, so the caller can go on to `self.encoder.encode(samples)`
    /// while the view is live.
    fn buffer_to_samples<'a>(&self, buffer: &'a Buffer) -> AudioSamplesRef<'a> {
        let data = buffer.as_bytes();
        let pts = buffer.metadata().pts.nanos() as i64;

        let bytes_per_sample = self.format.bytes_per_sample();
        let total_samples = data.len() / bytes_per_sample;
        let samples_per_channel = total_samples / self.channels.max(1) as usize;

        AudioSamplesRef {
            data,
            format: self.format,
            channels: self.channels,
            sample_rate: self.sample_rate,
            samples_per_channel,
            pts,
        }
    }
}

impl<E: AudioEncoder + 'static> Transform for AudioEncoderElement<E> {
    fn set_output_budget(&mut self, budget: OutputBudget) {
        self.packets.arena.set_budget(budget);
    }

    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        let samples = self.buffer_to_samples(&buffer);
        self.frames_in += 1;

        self.packets.codec = self.encoder.codec();
        self.packets
            .begin(buffer.metadata(), samples.samples_per_channel);
        // Nothing comes out while a frame is still filling; several packets
        // do when the buffer held more than one frame.
        //
        // On an error the packets this call had already made stay where
        // they are and leave with the next call's. They are stamped — the
        // clock has counted them — and the frame that failed is still in
        // the encoder (`S16Frames::each_frame` keeps what was refused), so
        // with no room in the arena just now nothing is lost and nothing
        // is out of order. Dropping them here would lose audio to spare a
        // buffer's worth of delay.
        self.encoder.encode(samples, &mut self.packets)?;

        let (count, output) = self.packets.take();
        self.packets_out += count as u64;
        Ok(output)
    }

    /// Everything the encoder still holds, in one output: at the end of
    /// the stream this is called once, and what it does not return is
    /// lost.
    ///
    /// It is also called on every flushing seek, where the answer is
    /// thrown away; `handle_downstream_event` is what makes it answer
    /// again afterwards.
    fn flush(&mut self) -> Result<Output> {
        if self.flushed {
            return Ok(Output::None);
        }
        self.flushed = true;
        self.encoder.flush(&mut self.packets)?;
        let (count, output) = self.packets.take();
        self.packets_out += count as u64;
        Ok(output)
    }

    /// A flush ends one stream position and begins another, and three
    /// things here belong to the one being left:
    ///
    /// - the sample clock. Kept, it would count on from the old position
    ///   whenever the new one cannot be told from "unstamped" — and after
    ///   a seek to the start it cannot: the buffers are stamped zero;
    /// - the `flushed` latch. The executor calls `flush()` on every
    ///   `FlushStart` and discards the answer, so the first seek of a run
    ///   used the drain up and the real end of stream lost its tail —
    ///   what `AudioDecoderElement` had until #265;
    /// - what the encoder holds. That discarded `flush()` has normally
    ///   drained it, but not if it failed, and not the codec's own state.
    fn handle_downstream_event(
        &mut self,
        event: crate::event::Event,
    ) -> Option<crate::event::Event> {
        if matches!(event, crate::event::Event::FlushStart) {
            self.encoder.reset();
            self.packets.restart();
            self.flushed = false;
        }
        Some(event)
    }

    fn name(&self) -> &str {
        "AudioEncoderElement"
    }

    fn execution_hints(&self) -> ExecutionHints {
        ExecutionHints::cpu_intensive()
    }
}

impl<E: AudioEncoder> std::fmt::Debug for AudioEncoderElement<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioEncoderElement")
            .field("sample_rate", &self.sample_rate)
            .field("channels", &self.channels)
            .field("format", &self.format)
            .field("frames_in", &self.frames_in)
            .field("packets_out", &self.packets_out)
            .field("flushed", &self.flushed)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::super::audio_traits::S16Frames;
    use super::*;
    use crate::format::AudioCodec;
    use crate::memory::SharedArena;

    const RATE: u32 = 48_000;
    /// Samples per channel in a frame: 20 ms.
    const FRAME: usize = 960;

    /// A stand-in codec: frames its input like Opus does and makes a
    /// two-byte packet of each frame, numbered. It allocates nothing, so
    /// what the heap is asked for around it is the element's doing.
    struct Framer {
        frames: S16Frames,
        made: u16,
        /// Fail, once, in place of making this packet: no room for it.
        refuse: Option<u16>,
        resets: u32,
    }

    impl Framer {
        fn new() -> Self {
            Self {
                frames: S16Frames::new(FRAME * 2),
                made: 0,
                refuse: None,
                resets: 0,
            }
        }

        fn emit(&mut self, out: &mut dyn AudioPacketSink) -> Result<()> {
            let Self {
                frames,
                made,
                refuse,
                ..
            } = self;
            frames.each_frame(|_| {
                if refuse.is_some_and(|at| at == *made) {
                    *refuse = None;
                    return Err(crate::error::Error::PoolExhausted);
                }
                out.copy(&made.to_le_bytes(), FRAME)?;
                *made += 1;
                Ok(())
            })
        }
    }

    impl AudioEncoder for Framer {
        fn codec(&self) -> AudioCodec {
            AudioCodec::Opus
        }
        fn encode(
            &mut self,
            samples: AudioSamplesRef<'_>,
            out: &mut dyn AudioPacketSink,
        ) -> Result<()> {
            self.frames.push(samples)?;
            self.emit(out)
        }
        fn flush(&mut self, out: &mut dyn AudioPacketSink) -> Result<()> {
            if self.frames.pad() {
                self.emit(out)?;
            }
            Ok(())
        }
        fn reset(&mut self) {
            self.frames.clear();
            self.resets += 1;
        }
        fn output_sample_rate(&self) -> u32 {
            RATE
        }
        fn output_channels(&self) -> u32 {
            2
        }
    }

    /// What the executor does to a transform on a flushing seek: the
    /// drain, thrown away, and then the event.
    fn seek(element: &mut AudioEncoderElement<Framer>) {
        let _ = element.flush();
        let event = element.handle_downstream_event(crate::event::Event::FlushStart);
        assert!(event.is_some(), "the flush goes on downstream");
    }

    /// `samples` per channel of stereo S16, stamped by `stamp`.
    fn pcm(samples: usize, stamp: impl FnOnce(Metadata) -> Metadata) -> Buffer {
        let len = samples * 4;
        let arena = SharedArena::new(len, 1).unwrap();
        let slot = arena.acquire().unwrap();
        let mut metadata = Metadata::new();
        // What a raw audio buffer says it is, and no packet may repeat.
        metadata.format = Some(MediaFormat::AudioRaw(Default::default()));
        Buffer::new(MemoryHandle::with_len(slot, len), stamp(metadata))
    }

    /// What came out: (packet number, pts ms, duration ms, DISCONT).
    fn read(output: Output) -> Vec<(u16, u64, u64, bool)> {
        let buffers = match output {
            Output::None => Vec::new(),
            Output::Single(buffer) => vec![buffer],
            Output::Multiple(buffers) => buffers,
        };
        buffers
            .iter()
            .map(|buffer| {
                let meta = buffer.metadata();
                assert_eq!(meta.format, Some(MediaFormat::Audio(AudioCodec::Opus)));
                assert!(meta.is_keyframe(), "any audio packet is an entry point");
                assert!(meta.dts.is_none());
                let bytes = buffer.as_bytes();
                (
                    u16::from_le_bytes([bytes[0], bytes[1]]),
                    meta.pts.millis(),
                    meta.duration.millis(),
                    meta.is_discont(),
                )
            })
            .collect()
    }

    fn at(ms: u64) -> impl FnOnce(Metadata) -> Metadata {
        move |metadata| metadata.with_pts(ClockTime::from_millis(ms))
    }

    /// A packet's time is the time of its first sample. The source hands
    /// over 1024 samples at a time and the codec frames them by 960, so a
    /// buffer makes one packet, or two, or — its samples still filling a
    /// frame — none; each packet used to be stamped with the timestamp of
    /// the buffer that was going in, which is nobody's time in particular.
    #[test]
    fn a_packet_is_stamped_from_the_sample_count() {
        let mut element = AudioEncoderElement::new_s16(Framer::new(), RATE, 2).unwrap();
        let mut out = Vec::new();
        // 1024 samples every 21.333 ms, starting at one second.
        for n in 0..15u64 {
            let pts = ClockTime::from_nanos(1_000_000_000 + n * 1024 * 1_000_000_000 / 48_000);
            out.extend(read(
                element.transform(pcm(1024, |m| m.with_pts(pts))).unwrap(),
            ));
        }
        // 15 × 1024 = 15360 samples: sixteen whole frames.
        assert_eq!(out.len(), 16);
        for (n, packet) in out.iter().enumerate() {
            assert_eq!(
                *packet,
                (n as u16, 1_000 + n as u64 * 20, 20, false),
                "#{n}"
            );
        }
        // The end of the stream: nothing is left over this time.
        assert!(read(element.flush().unwrap()).is_empty());
        assert_eq!(element.packets_out(), 16);
    }

    /// The tail — less than a frame — is filled out and leaves at the end,
    /// in the one answer `flush` gets to give, stamped like any other.
    #[test]
    fn the_tail_leaves_at_the_end_with_its_own_time() {
        let mut element = AudioEncoderElement::new_s16(Framer::new(), RATE, 2).unwrap();
        // Two frames and a bit, in one buffer: two packets now.
        assert_eq!(
            read(element.transform(pcm(2000, at(0))).unwrap()),
            [(0, 0, 20, false), (1, 20, 20, false)]
        );
        assert_eq!(read(element.flush().unwrap()), [(2, 40, 20, false)]);
        assert!(read(element.flush().unwrap()).is_empty());
    }

    /// A jump in the input's timestamps is a jump in the packets' — after
    /// the samples the encoder still held from before it, which keep their
    /// place — and is flagged. Wobble is not a jump.
    #[test]
    fn a_jump_moves_the_clock_and_wobble_does_not() {
        let mut element = AudioEncoderElement::new_s16(Framer::new(), RATE, 2).unwrap();
        // A frame and a half: one packet out, half a frame inside.
        assert_eq!(
            read(element.transform(pcm(1440, at(500))).unwrap()),
            [(0, 500, 20, false)]
        );
        // On time by the count (530 ms), stamped 12 ms off: wobble.
        assert_eq!(
            read(element.transform(pcm(480, at(542))).unwrap()),
            [(1, 520, 20, false)]
        );
        // Half a frame more, to have something inside when the jump comes.
        assert!(read(element.transform(pcm(480, at(540))).unwrap()).is_empty());
        // Ten seconds on. The half frame from before leads the next packet,
        // so that packet starts 10 ms before the jump's own timestamp.
        assert_eq!(
            read(element.transform(pcm(960, at(10_000))).unwrap()),
            [(2, 9_990, 20, true)]
        );
        assert_eq!(
            read(element.transform(pcm(960, at(10_020))).unwrap()),
            [(3, 10_010, 20, false)]
        );
    }

    /// After a seek the count starts from the first buffer of the new
    /// position — also when that is zero, which mid-stream reads as
    /// "unstamped" and would be counted on from where the stream was.
    #[test]
    fn a_seek_restarts_the_clock_even_at_zero() {
        let mut element = AudioEncoderElement::new_s16(Framer::new(), RATE, 2).unwrap();
        // Thirty seconds in, with half a frame left inside.
        assert_eq!(
            read(element.transform(pcm(1440, at(30_000))).unwrap()),
            [(0, 30_000, 20, false)]
        );
        seek(&mut element);
        assert_eq!(element.encoder.resets, 1);

        // Back to the start. Nothing of the old position leads the first
        // packet, and it is not a break: everything downstream was flushed
        // too.
        assert_eq!(
            read(element.transform(pcm(960, at(0))).unwrap()),
            [(2, 0, 20, false)]
        );
        assert_eq!(
            read(element.transform(pcm(960, at(20))).unwrap()),
            [(3, 20, 20, false)]
        );
    }

    /// The executor drains a transform on every flushing seek and throws
    /// the answer away. The end of the stream still gets its own.
    #[test]
    fn a_seek_does_not_eat_the_end_of_stream_drain() {
        let mut element = AudioEncoderElement::new_s16(Framer::new(), RATE, 2).unwrap();
        let _ = element.transform(pcm(100, at(0))).unwrap();
        seek(&mut element);
        seek(&mut element);

        assert!(read(element.transform(pcm(100, at(5_000))).unwrap()).is_empty());
        assert_eq!(read(element.flush().unwrap()).len(), 1, "the tail");
        assert!(read(element.flush().unwrap()).is_empty());
    }

    /// With no room for a packet the call fails, and the executor sheds
    /// the buffer and carries on. Nothing was lost by it: the packet the
    /// call had already made, the frame that found no room and the
    /// samples behind it all leave with the next call, in order and at
    /// their own times.
    #[test]
    fn a_packet_made_before_an_error_leaves_with_the_next_call() {
        let mut framer = Framer::new();
        framer.refuse = Some(1);
        let mut element = AudioEncoderElement::new_s16(framer, RATE, 2).unwrap();
        // Two frames and a bit: the first is made, the second refused.
        let error = element.transform(pcm(2000, at(0))).unwrap_err();
        assert!(matches!(error, crate::error::Error::PoolExhausted));
        // The rest of the third frame.
        assert_eq!(
            read(element.transform(pcm(880, at(41))).unwrap()),
            [(0, 0, 20, false), (1, 20, 20, false), (2, 40, 20, false)]
        );
    }

    /// A source that stamps nothing leaves zero on every buffer. That is
    /// not "back to the start" each time: the stream counts on from zero.
    #[test]
    fn an_unstamped_stream_counts_from_zero() {
        let mut element = AudioEncoderElement::new_s16(Framer::new(), RATE, 2).unwrap();
        let mut out = Vec::new();
        for _ in 0..6 {
            out.extend(read(element.transform(pcm(960, |m| m)).unwrap()));
        }
        let times: Vec<_> = out
            .iter()
            .map(|(_, pts, _, discont)| (*pts, *discont))
            .collect();
        assert_eq!(
            times,
            [
                (0, false),
                (20, false),
                (40, false),
                (60, false),
                (80, false),
                (100, false)
            ]
        );
    }
}
