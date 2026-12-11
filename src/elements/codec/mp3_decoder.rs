//! Streaming MPEG audio decoder: MP3, and MP2/MP1 (symphonia, pure Rust;
//! #323).
//!
//! Takes MPEG-1/2 audio frames as a demuxer hands them over: a transport
//! stream's PES payloads (stream types 0x03/0x04), which hold several frames
//! and may end inside one, or Matroska's `A_MPEG/L1`..`L3` blocks. Unlike
//! [`SymphoniaDecoder`], which probes a whole file as a container on every
//! call, this decodes an elementary stream as it arrives.
//!
//! [`SymphoniaDecoder`]: crate::elements::codec::SymphoniaDecoder

use super::audio_traits::{AudioDecoder, AudioSamples};
use crate::codec::mpa::{self, MpaHeader, MpaLayer};
use crate::error::{Error, Result};
use crate::format::SampleFormat;

use symphonia::core::codecs::audio::well_known::{CODEC_ID_MP1, CODEC_ID_MP2, CODEC_ID_MP3};
use symphonia::core::codecs::audio::{
    AudioCodecParameters, AudioDecoder as SymphoniaAudioDecoder, AudioDecoderOptions,
};
use symphonia::core::packet::PacketRef;
use symphonia::core::units::{Duration, Timestamp};

/// Frames in a row that may fail to decode before the stream is taken for
/// something that is not MPEG audio.
const MAX_CONSECUTIVE_FAILURES: u32 = 64;

/// Streaming MPEG audio decoder implementing [`AudioDecoder`].
///
/// Needs no configuration: every frame's header says what it is. The
/// decoder is built from the first one and **rebuilt when the layer, rate
/// or channel count changes** (symphonia's refuses a frame of another shape
/// than the first) — until then [`output_sample_rate`] answers 0.
///
/// Input is cut into frames here: a frame split across two buffers waits for
/// the rest, bytes before the first frame (an ID3 tag, a cut) are skipped,
/// and a buffer holding frames of two shapes is decoded up to the change,
/// the rest on the next call. A frame that does not decode is skipped with a
/// rate-limited warning — one damaged frame on a broadcast stream must not
/// end the run — and only 64 in a row are an error. Output is interleaved f32, all of one call's frames in one
/// [`AudioSamples`]:
///
/// ```rust,ignore
/// pipeline.add_transform("mp3dec", AudioDecoderElement::new(Mp3Decoder::new()));
/// ```
///
/// Layers I and II are decoded too — broadcast transport streams carry MP2.
///
/// [`output_sample_rate`]: AudioDecoder::output_sample_rate
pub struct Mp3Decoder {
    inner: Option<(MpaHeader, Box<dyn SymphoniaAudioDecoder>)>,
    /// Bytes of a frame the last buffer ended inside, or frames left
    /// undecoded at a change of shape.
    carry: Vec<u8>,
    sample_rate: u32,
    channels: u32,
    /// Scratch for one frame's interleaved samples.
    frame: Vec<f32>,
    /// Spent output Vec handed back by the element wrapper (#143).
    recycled: Vec<u8>,
    frames_in: u64,
    skipped: u64,
    dropped: u64,
    failing: u32,
}

impl Default for Mp3Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Mp3Decoder {
    /// A decoder that configures itself from the first frame.
    pub fn new() -> Self {
        Self {
            inner: None,
            carry: Vec::new(),
            sample_rate: 0,
            channels: 0,
            frame: Vec::new(),
            recycled: Vec::new(),
            frames_in: 0,
            skipped: 0,
            dropped: 0,
            failing: 0,
        }
    }

    /// Frames decoded so far.
    pub fn frames_in(&self) -> u64 {
        self.frames_in
    }

    /// Bytes skipped looking for a frame (an ID3 tag, lost sync).
    pub fn bytes_skipped(&self) -> u64 {
        self.skipped
    }

    /// Frames that did not decode, and were skipped.
    pub fn frames_dropped(&self) -> u64 {
        self.dropped
    }

    /// Make sure the decoder in hand is for `header`'s stream: the one there
    /// if it is of the same shape, else a new one.
    fn ensure_decoder(&mut self, header: &MpaHeader) -> Result<()> {
        if !self
            .inner
            .as_ref()
            .is_some_and(|(h, _)| h.same_stream(header))
        {
            let mut params = AudioCodecParameters::new();
            params.codec = match header.layer {
                MpaLayer::Layer1 => CODEC_ID_MP1,
                MpaLayer::Layer2 => CODEC_ID_MP2,
                MpaLayer::Layer3 => CODEC_ID_MP3,
            };
            let decoder = symphonia::default::get_codecs()
                .make_audio_decoder(&params, &AudioDecoderOptions::default())
                .map_err(|e| Error::Config(format!("MPEG audio decoder init failed: {e}")))?;
            self.inner = Some((*header, decoder));
        }
        Ok(())
    }

    /// Decode every whole frame of `data` of the first frame's shape into
    /// `out`. Returns how many bytes were used (decoded or skipped) and the
    /// shape decoded, if any frame was.
    fn decode_run(&mut self, data: &[u8], out: &mut Vec<u8>) -> Result<(usize, Option<MpaHeader>)> {
        let mut used = 0;
        let mut shape: Option<MpaHeader> = None;
        loop {
            let rest = &data[used..];
            if MpaHeader::parse(rest).is_none() {
                // Not a header here, so the next one is past this byte.
                match rest.get(1..).and_then(mpa::find_sync).map(|at| at + 1) {
                    Some(at) => {
                        self.skipped += at as u64;
                        used += at;
                        continue;
                    }
                    // Keep the last three bytes: a header may begin there.
                    None => {
                        let keep = rest.len().min(mpa::HEADER_LEN - 1);
                        self.skipped += (rest.len() - keep) as u64;
                        used = data.len() - keep;
                        break;
                    }
                }
            }
            let mut frames = mpa::frames(&data[used..]);
            let Some(frame) = frames.next() else {
                // A frame the data ends inside: wait for the rest.
                break;
            };
            if shape.is_some_and(|s| !s.same_stream(&frame.header)) {
                // Another shape: one call's samples are of one shape.
                break;
            }
            shape = Some(frame.header);
            self.decode_frame(&frame.header, frame.data, out)?;
            used += frame.data.len();
        }
        Ok((used, shape))
    }

    fn decode_frame(&mut self, header: &MpaHeader, frame: &[u8], out: &mut Vec<u8>) -> Result<()> {
        let packet = PacketRef::new(0, Timestamp::ZERO, Duration::ZERO, frame);
        self.ensure_decoder(header)?;
        let decoder = &mut self.inner.as_mut().expect("just ensured").1;
        let decoded = match decoder.decode_ref(&packet) {
            Ok(decoded) => decoded,
            Err(e) => {
                self.dropped += 1;
                self.failing += 1;
                if self.failing >= MAX_CONSECUTIVE_FAILURES {
                    return Err(Error::Element(format!(
                        "MPEG audio: {} frames in a row did not decode (last: {e})",
                        self.failing
                    )));
                }
                if matches!(self.dropped, 1 | 10 | 100) || self.dropped.is_multiple_of(1000) {
                    tracing::warn!(
                        "mp3dec: a frame did not decode and is skipped ({e}); {} so far",
                        self.dropped
                    );
                }
                return Ok(());
            }
        };
        self.failing = 0;
        decoded.copy_to_vec_interleaved(&mut self.frame);
        out.reserve(self.frame.len() * 4);
        for sample in &self.frame {
            out.extend_from_slice(&sample.to_le_bytes());
        }
        self.frames_in += 1;
        Ok(())
    }

    fn samples_from(&mut self, data: Vec<u8>, shape: Option<MpaHeader>) -> AudioSamples {
        if let Some(header) = shape {
            self.sample_rate = header.sample_rate;
            self.channels = header.channels;
        }
        let frame_bytes = (self.channels.max(1) as usize) * 4;
        AudioSamples {
            samples_per_channel: data.len() / frame_bytes,
            data,
            format: SampleFormat::F32Le,
            channels: self.channels,
            sample_rate: self.sample_rate,
            pts: 0, // Set by the element wrapper.
        }
    }

    fn take_output(&mut self) -> Vec<u8> {
        let mut data = std::mem::take(&mut self.recycled);
        data.clear();
        data
    }
}

impl AudioDecoder for Mp3Decoder {
    fn codec(&self) -> crate::format::AudioCodec {
        crate::format::AudioCodec::Mp3
    }

    fn decode(&mut self, packet: &[u8]) -> Result<AudioSamples> {
        let mut out = self.take_output();
        let shape = if self.carry.is_empty() {
            // The usual case, read where it lies: only a tail is kept.
            let (used, shape) = self.decode_run(packet, &mut out)?;
            self.carry.extend_from_slice(&packet[used..]);
            shape
        } else {
            // The carry's own Vec, so its capacity is reused.
            let mut held = std::mem::take(&mut self.carry);
            held.extend_from_slice(packet);
            let (used, shape) = self.decode_run(&held, &mut out)?;
            held.drain(..used);
            self.carry = held;
            shape
        };
        Ok(self.samples_from(out, shape))
    }

    /// At the end, the frames a change of shape left undecoded: one run of
    /// one shape per call, until nothing is left. A frame the stream ended
    /// inside is dropped.
    fn flush(&mut self) -> Result<Option<AudioSamples>> {
        let mut held = std::mem::take(&mut self.carry);
        let mut out = self.take_output();
        let (used, shape) = self.decode_run(&held, &mut out)?;
        held.drain(..used);
        if shape.is_none() {
            held.clear();
        }
        self.carry = held;
        if shape.is_none() {
            self.recycled = out;
            return Ok(None);
        }
        Ok(Some(self.samples_from(out, shape)))
    }

    fn reset(&mut self) {
        self.carry.clear();
        // The frames that failed belonged to the position being left.
        self.failing = 0;
        if let Some((_, decoder)) = self.inner.as_mut() {
            decoder.reset();
        }
    }

    fn output_sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn output_channels(&self) -> u32 {
        self.channels
    }

    fn output_format(&self) -> SampleFormat {
        SampleFormat::F32Le
    }

    fn recycle(&mut self, mut data: Vec<u8>) {
        data.clear();
        self.recycled = data;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_known_before_the_first_frame() {
        let mut decoder = Mp3Decoder::new();
        assert_eq!(decoder.output_sample_rate(), 0);
        let out = decoder.decode(&[0x00; 16]).unwrap();
        assert_eq!(out.samples_per_channel, 0);
        assert!(decoder.flush().unwrap().is_none());
    }

    /// The run of failed frames that ends a stream is a run at one
    /// position: a seek starts the count again.
    #[test]
    fn a_reset_forgets_the_frames_that_failed() {
        let mut decoder = Mp3Decoder::new();
        decoder.failing = MAX_CONSECUTIVE_FAILURES - 1;
        decoder.reset();
        assert_eq!(decoder.failing, 0);
    }
}
