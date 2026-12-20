//! Factory registrations: RTP elements (feature `rtp`).

use super::ElementFactory;
#[cfg(feature = "rtp")]
use super::Props;
#[cfg(feature = "rtp")]
use crate::element::{DynAsyncElement, SinkAdapter, SourceAdapter, TransformAdapter};
#[cfg(feature = "rtp")]
use crate::error::Result;

pub(super) fn register(f: &mut ElementFactory) {
    #[cfg(feature = "rtp")]
    {
        #[cfg(feature = "rtsp")]
        f.register_async("rtspsrc", |p| Box::pin(create_rtspsrc(p)));
        f.register("rtpsrc", create_rtpsrc);
        f.register("rtpsink", create_rtpsink);
        f.register("rtpjitterbuffer", create_rtpjitterbuffer);
        f.register("rtph264pay", |p| pay(p, Pay::H264));
        f.register("rtph264depay", |p| depay(p, Depay::H264));
        f.register("rtph265pay", |p| pay(p, Pay::H265));
        f.register("rtph265depay", |p| depay(p, Depay::H265));
        f.register("rtpvp8pay", |p| pay(p, Pay::Vp8));
        f.register("rtpvp8depay", |p| depay(p, Depay::Vp8));
        f.register("rtpvp9pay", |p| pay(p, Pay::Vp9));
        f.register("rtpvp9depay", |p| depay(p, Depay::Vp9));
        f.register("rtpopuspay", |p| pay(p, Pay::Opus));
        f.register("rtpopusdepay", |p| depay(p, Depay::Opus));
        f.register("rtpav1pay", |p| pay(p, Pay::Av1));
    }
    let _ = f;
}

#[cfg(feature = "rtp")]
#[derive(Clone, Copy)]
enum Pay {
    H264,
    H265,
    Vp8,
    Vp9,
    Opus,
    Av1,
}

#[cfg(feature = "rtp")]
#[derive(Clone, Copy)]
enum Depay {
    H264,
    H265,
    Vp8,
    Vp9,
    Opus,
}

#[cfg(feature = "rtp")]
fn pay(props: &Props, kind: Pay) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::elements::rtp::{
        RtpAv1Pay, RtpH264Pay, RtpH265Pay, RtpOpusPay, RtpVp8Pay, RtpVp9Pay,
    };

    let mtu = props.get_usize("mtu")?;
    macro_rules! build {
        ($ty:ident) => {{
            let mut p = $ty::new();
            if let Some(mtu) = mtu {
                p = p.with_mtu(mtu);
            }
            // #218: the payloaders are `Transform`s — one buffer per packet.
            DynAsyncElement::new_box(TransformAdapter::new(p))
        }};
    }
    Ok(match kind {
        Pay::H264 => build!(RtpH264Pay),
        Pay::H265 => build!(RtpH265Pay),
        Pay::Vp8 => build!(RtpVp8Pay),
        Pay::Vp9 => build!(RtpVp9Pay),
        Pay::Opus => build!(RtpOpusPay),
        Pay::Av1 => build!(RtpAv1Pay),
    })
}

/// `rtph265depay [donl=<bool>]` — see [`RtpH265Depay::with_donl`]; the other
/// depayloaders take no properties.
///
/// [`RtpH265Depay::with_donl`]: crate::elements::rtp::RtpH265Depay::with_donl
#[cfg(feature = "rtp")]
fn depay(props: &Props, kind: Depay) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::elements::rtp::{
        RtpH264Depay, RtpH265Depay, RtpOpusDepay, RtpVp8Depay, RtpVp9Depay,
    };

    Ok(match kind {
        Depay::H264 => DynAsyncElement::new_box(TransformAdapter::new(RtpH264Depay::new())),
        Depay::H265 => {
            let mut d = RtpH265Depay::new();
            if let Some(donl) = props.get_bool("donl")? {
                d = d.with_donl(donl);
            }
            DynAsyncElement::new_box(TransformAdapter::new(d))
        }
        Depay::Vp8 => DynAsyncElement::new_box(TransformAdapter::new(RtpVp8Depay::new())),
        Depay::Vp9 => DynAsyncElement::new_box(TransformAdapter::new(RtpVp9Depay::new())),
        Depay::Opus => DynAsyncElement::new_box(TransformAdapter::new(RtpOpusDepay::new())),
    })
}

#[cfg(feature = "rtp")]
fn create_rtpsrc(props: &Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::elements::rtp::RtpSrc;

    let address = props.req_str("address")?;
    let mut src = RtpSrc::bind(address.as_str())?;
    if let Some(pt) = props.get_u8("payload-type")? {
        src = src.with_payload_type(pt);
    }
    if let Some(rate) = props.get_u32("clock-rate")? {
        src = src.with_clock_rate(rate);
    }
    if let Some(size) = props.get_usize("buffer-size")? {
        src = src.with_buffer_size(size);
    }
    Ok(DynAsyncElement::new_box(SourceAdapter::new(src)))
}

#[cfg(feature = "rtp")]
fn create_rtpsink(props: &Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::elements::rtp::RtpSink;

    let address = props.req_str("address")?;
    let mut sink = RtpSink::connect(address.as_str())?;
    if let Some(pt) = props.get_u8("payload-type")? {
        sink = sink.with_payload_type(pt);
    }
    if let Some(ssrc) = props.get_u32("ssrc")? {
        sink = sink.with_ssrc(ssrc);
    }
    if let Some(rate) = props.get_u32("clock-rate")? {
        sink = sink.with_clock_rate(rate);
    }
    Ok(DynAsyncElement::new_box(SinkAdapter::new(sink)))
}

#[cfg(feature = "rtp")]
fn create_rtpjitterbuffer(props: &Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::elements::rtp::RtpJitterBuffer;

    let mut jb = RtpJitterBuffer::new();
    if let Some(ms) = props.get_u64("latency-ms")? {
        jb = jb.with_latency_ms(ms);
    }
    if let Some(n) = props.get_usize("max-packets")? {
        jb = jb.with_max_packets(n);
    }
    match props.get_u32("clock-rate")? {
        // What the jitter estimate reads the timestamps at (#757).
        Some(0) => {
            return Err(crate::error::Error::Parse(
                "rtpjitterbuffer: 'clock-rate' must be positive".to_string(),
            ));
        }
        Some(rate) => jb = jb.with_clock_rate(rate),
        None => {}
    }
    Ok(DynAsyncElement::new_box(TransformAdapter::new(jb)))
}

// ============================================================================
// RTSP (async constructor — DESCRIBE/SETUP/PLAY happen here)
// ============================================================================

/// `rtspsrc location=<url> [transport=tcp|udp] [timeout-ms=<n>]
///         [video-only=<bool>] [audio-only=<bool>] [skip-until-keyframe=<bool>]
///         [reconnect=<bool>] [reconnect-max-retries=<n>]
///         [reconnect-initial-backoff-ms=<n>] [reconnect-max-backoff-ms=<n>]`
///
/// Credentials embedded in the URL (`rtsp://user:pass@host/...`) are lifted
/// into RTSP auth automatically. The connection is made here, so a bad URL or
/// an unreachable camera fails the parse rather than the run.
///
/// Reconnection is **on by default** (#206) and retries forever: a live camera
/// feed must survive a switch reboot. `reconnect=false` restores the
/// fail-the-run behaviour, which is what batch work wants.
#[cfg(feature = "rtsp")]
async fn create_rtspsrc(
    props: super::Props,
) -> crate::error::Result<Box<crate::element::DynAsyncElement<'static>>> {
    use crate::element::AsyncSourceAdapter;
    use crate::elements::{RtspSrc, RtspTransport};

    let location = props.req_str("location")?;
    let mut src = RtspSrc::new(location);

    if let Some(transport) = props.get_enum(
        "transport",
        &[
            ("tcp", RtspTransport::TcpInterleaved),
            ("udp", RtspTransport::Udp),
        ],
    )? {
        src = src.with_transport(transport);
    }
    if let Some(timeout) = props.get_ms("timeout-ms")? {
        src = src.with_timeout(timeout);
    }
    if props.get_bool("video-only")?.unwrap_or(false) {
        src = src.video_only();
    }
    if props.get_bool("audio-only")?.unwrap_or(false) {
        src = src.audio_only();
    }
    if let Some(skip) = props.get_bool("skip-until-keyframe")? {
        src = src.skip_until_keyframe(skip);
    }

    // #206. The individual knobs imply `reconnect=true`; `reconnect=false`
    // wins outright, because saying "do not reconnect" and then tuning the
    // backoff is a contradiction the parse should not silently resolve.
    let mut reconnect = crate::elements::RtspReconnect::default();
    let mut tuned = false;
    if let Some(max) = props.get_u32("reconnect-max-retries")? {
        reconnect.max_retries = Some(max);
        tuned = true;
    }
    if let Some(d) = props.get_ms("reconnect-initial-backoff-ms")? {
        reconnect.initial_backoff = d;
        tuned = true;
    }
    if let Some(d) = props.get_ms("reconnect-max-backoff-ms")? {
        reconnect.max_backoff = d;
        tuned = true;
    }
    match props.get_bool("reconnect")? {
        Some(false) => src = src.without_reconnect(),
        _ if tuned => src = src.with_reconnect(reconnect),
        _ => {}
    }

    let session = src.connect().await?;
    Ok(crate::element::DynAsyncElement::new_box(
        AsyncSourceAdapter::new(session),
    ))
}

#[cfg(all(test, feature = "rtp"))]
mod tests {
    use crate::pipeline::factory::ElementFactory;
    use crate::pipeline::parser::{ParsedElement, PropertyValue};

    /// A clock rate of zero reads no timestamp, so the jitter estimate it is
    /// for could not be made (#757): refused, not taken.
    #[test]
    fn rtpjitterbuffer_refuses_a_zero_clock_rate() {
        let factory = ElementFactory::new();
        let with_rate = |rate| ParsedElement {
            name: "rtpjitterbuffer".to_string(),
            properties: vec![("clock-rate".to_string(), PropertyValue::Integer(rate))],
        };
        assert!(factory.create(&with_rate(48_000)).is_ok());
        let err = match factory.create(&with_rate(0)) {
            Ok(_) => panic!("clock-rate=0 must be refused"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("clock-rate"), "{err}");
    }
}
