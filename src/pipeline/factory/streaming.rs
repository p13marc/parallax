//! Factory registrations: adaptive streaming — the HLS and DASH sinks, and
//! the HLS client source.

use super::{ElementFactory, Props};
use crate::element::{DynAsyncElement, SinkAdapter};
use crate::elements::streaming::{DashConfig, DashSink, HlsConfig, HlsSink};
use crate::error::Result;

pub(super) fn register(f: &mut ElementFactory) {
    f.register("hlssink", create_hlssink);
    f.register("dashsink", create_dashsink);
    // Opening an HLS source fetches its playlists: `Pipeline::parse_async`.
    #[cfg(feature = "hls")]
    f.register_async("hlssrc", |p| Box::pin(create_hlssrc(p)));
}

/// `hlssrc location=https://…/master.m3u8 variant=best`
///
/// `variant` is read by `VariantSelect`'s `FromStr`: `best` (default),
/// `lowest`, a height (`720` or `720p`), a bandwidth with its unit (`3000k`,
/// `3m`), or a variant's name. The source emits one
/// MPEG-TS byte stream; the demuxer behind it has pads, which a pipeline
/// string cannot express, so this is mostly for `hlssrc ! filesink` and for
/// applications that build the rest of the graph themselves.
///
/// `audio` picks a separate audio rendition (#360), read by `AudioSelect`'s
/// `FromStr`: `off` (the default, as programmatically), `auto`, languages
/// best first (`en`, or `fr,en`) or a rendition's name. Off by default
/// because a rendition's bytes come out beside the variant's as a second
/// stream that only
/// `TsDemuxElement` reads, and written down by `filesink` they would be
/// interleaved into the transport stream.
#[cfg(feature = "hls")]
async fn create_hlssrc(props: Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::element::AsyncSourceAdapter;
    use crate::elements::streaming::{AudioSelect, HlsSrc, HlsSrcConfig, HlsStart, VariantSelect};

    let location = props.req_str("location")?;
    let mut config = HlsSrcConfig::default();
    if let Some(audio) = props.get_str("audio") {
        let Ok(select) = audio.parse::<AudioSelect>();
        config = config.with_audio(select);
    }
    if let Some(variant) = props.get_str("variant") {
        let Ok(select) = variant.parse::<VariantSelect>();
        config = config.with_variant(select);
    }
    match props.get_str("start").as_deref() {
        None | Some("auto") => {}
        Some("beginning") => config = config.with_start(HlsStart::Beginning),
        Some(other) => {
            return Err(crate::error::Error::Parse(format!(
                "hlssrc: start={other:?} — expected auto or beginning"
            )));
        }
    }
    // Before `live-edge`: low latency moves the join point, and an explicit
    // one outranks it.
    if props.get_bool("low-latency")?.unwrap_or(false) {
        config = config.with_low_latency(true);
    }
    if let Some(edge) = props.get_usize("live-edge")? {
        config = config.with_live_edge(edge);
    }
    if let Some(segments) = props.get_usize("segments-ahead")? {
        config = config.with_segments_ahead(segments);
    }
    if let Some(t) = props.get_ms("timeout-ms")? {
        config = config.with_timeout(t);
    }
    if let Some(t) = props.get_ms("stream-timeout-ms")? {
        config = config.with_stream_timeout(t);
    }
    if let Some(size) = props.get_usize("chunk-size")? {
        config = config.with_chunk_size(size);
    }
    Ok(DynAsyncElement::new_box(AsyncSourceAdapter::new(
        HlsSrc::open(location, config).await?,
    )))
}

fn create_hlssink(props: &Props) -> Result<Box<DynAsyncElement<'static>>> {
    let mut config = HlsConfig::default();
    if let Some(dir) = props.get_str("location") {
        config.output_dir = dir.into();
    }
    if let Some(d) = props.get_f64("target-duration")? {
        config.segment_duration = d;
    }
    if let Some(n) = props.get_u32("playlist-length")? {
        config.playlist_length = n;
    }
    if let Some(name) = props.get_str("playlist-name") {
        config.playlist_name = name;
    }
    if let Some(prefix) = props.get_str("segment-prefix") {
        config.segment_prefix = prefix;
    }
    if let Some(vod) = props.get_bool("vod")? {
        config.is_vod = vod;
    }
    if let Some(on) = props.get_bool("discontinuity")? {
        config.enable_discontinuity = on;
    }
    if let Some(on) = props.get_bool("program-date-time")? {
        config.program_date_time = on;
    }
    let sink = HlsSink::new(config)?;
    Ok(DynAsyncElement::new_box(SinkAdapter::new(sink)))
}

fn create_dashsink(props: &Props) -> Result<Box<DynAsyncElement<'static>>> {
    let mut config = DashConfig::default();
    if let Some(dir) = props.get_str("location") {
        config.output_dir = dir.into();
    }
    if let Some(d) = props.get_f64("segment-duration")? {
        config.segment_duration = d;
    }
    if let Some(n) = props.get_u32("segment-window")? {
        config.segment_window = n;
    }
    if let Some(name) = props.get_str("manifest-name") {
        config.manifest_name = name;
    }
    if let Some(prefix) = props.get_str("segment-prefix") {
        config.segment_prefix = prefix;
    }
    if let Some(live) = props.get_bool("live")? {
        config.is_live = live;
    }
    let sink = DashSink::new(config)?;
    Ok(DynAsyncElement::new_box(SinkAdapter::new(sink)))
}
