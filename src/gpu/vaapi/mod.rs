//! VA-API hardware video decode (#193).
//!
//! The hardware-decode backend that is actually validatable on commodity
//! Intel and AMD graphics, unlike Vulkan Video (`crate::gpu::vulkan`, #3,
//! which needs Gen12+ / RADV). Decode work runs on the GPU's fixed-function
//! video engine; the CPU cost of a decoded frame collapses to the readback.
//!
//! # What lives here
//!
//! [`VaDisplay`] is the capability layer: opening the process's one display,
//! asking which codecs the driver will actually decode, and answering
//! [`vaapi_available`](crate::gpu::vaapi_available). The decoder elements
//! themselves are in [`crate::elements::codec`], per the #160 codec-surface
//! rule (video decoders implement `Transform` directly).
//!
//! # Probe first, always
//!
//! Every entry point here is a *question*, not an assertion: whether a
//! display opens, whether a profile exists, whether an entrypoint is
//! supported. A VA-API decoder must answer all of them before it constructs
//! anything, and fall back to software when any answer is no. Two reasons
//! this is not optional:
//!
//! - Drivers ship different codec sets. Fedora's `libva-intel-media-driver`
//!   is built without H.264 and HEVC (patent-encumbered); the same hardware
//!   exposes them under RPM Fusion's `intel-media-driver-freeworld`. The
//!   same GPU therefore has different capabilities depending on packaging.
//! - A driver can advertise a profile it will not actually build a config
//!   for, so the only honest probe is to build one — see
//!   [`VaDisplay::decode_config_works`].
//! - The decoder library itself asks a question of its own before it asks
//!   ours: `cros-codecs` initialises every backend with a hardcoded H.264
//!   config and panics if the driver has none, whatever codec was requested.
//!   [`VaDisplay::supports_backend_init`] asks it first so the answer is a
//!   fallback `Err` rather than a dead process (#200, #202).

use std::sync::{Arc, Mutex, PoisonError};

use cros_codecs::libva;

mod frame;
pub use frame::{VaFrame, VaFrameDescriptor, VaFrameFormat, VaFramePool};

use super::Codec;

/// A handle to the process's VA-API display, plus what it can decode.
///
/// There is one display per process (#733), shared by every decoder on every
/// thread: [`open`](Self::open) initialises it on first use and hands every
/// later caller the same one. A clone is another handle to it (an `Arc`, as
/// `cros-codecs` takes `Arc<Display>`, and the driver's profile list).
#[derive(Clone)]
pub struct VaDisplay {
    display: Arc<libva::Display>,
    profiles: Vec<libva::VAProfile::Type>,
}

impl VaDisplay {
    /// The process's VA display, opened on first use and never closed.
    ///
    /// The first call opens one; every later call, from any thread, returns
    /// a handle to that same display, which stays initialised until the
    /// process exits. One display is not an economy but the fix for a crash
    /// (#733): when every decoder opened its own, the last one to drop
    /// terminated it, and that `vaTerminate` running while another thread
    /// was inside `vaCreateConfig` on its own display took the process down
    /// on iHD. With one display that is never terminated, there is no
    /// teardown to race.
    ///
    /// `None` where no display opens: no DRM render node, no driver, or a
    /// driver that will not list its profiles. A failure is not remembered;
    /// the next call tries again.
    pub fn open() -> Option<Self> {
        static SHARED: Mutex<Option<VaDisplay>> = Mutex::new(None);
        // Held through the first open, so two threads cannot both open one
        // and leave the loser to terminate its own while the winner uses
        // theirs. A failed open drops its display here too, while no other
        // display exists.
        let mut shared = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(display) = shared.as_ref() {
            return Some(display.clone());
        }
        let display = Self::open_new()?;
        *shared = Some(display.clone());
        Some(display)
    }

    /// Open and initialise a display: the default render node, falling back
    /// to whatever DRM device answers. Only [`open`](Self::open) calls it,
    /// under its lock.
    ///
    /// `/dev/dri/renderD128` first because it is the unprivileged node —
    /// it needs no session, no seat and no compositor, which is what makes
    /// hardware decode usable from a headless process. `Display::open`
    /// walks every DRM device and is the fallback for boxes that number
    /// their render nodes differently.
    fn open_new() -> Option<Self> {
        let display = libva::Display::open_drm_display("/dev/dri/renderD128")
            .ok()
            .or_else(libva::Display::open)?;
        let profiles = display.query_config_profiles().ok()?;
        Some(Self { display, profiles })
    }

    /// The underlying display, for handing to a decoder backend.
    pub fn handle(&self) -> Arc<libva::Display> {
        Arc::clone(&self.display)
    }

    /// The driver's self-reported name, e.g.
    /// `"Intel iHD driver for Intel(R) Gen Graphics - 26.2.4"`.
    pub fn vendor(&self) -> String {
        self.display
            .query_vendor_string()
            .unwrap_or_else(|_| "unknown".to_string())
    }

    /// Whether this display will decode `codec`.
    ///
    /// Both halves are checked: that the profile exists at all, and that it
    /// offers `VAEntrypointVLD` (decode). A driver can list a profile for
    /// encode only, and treating that as decode support is how you get a
    /// failure at the first frame instead of at construction.
    pub fn supports_decode(&self, codec: Codec) -> bool {
        self.decode_profiles(codec).next().is_some()
    }

    /// The profiles this display will decode `codec` with, in the order the
    /// driver reported them.
    pub fn decode_profiles(
        &self,
        codec: Codec,
    ) -> impl Iterator<Item = libva::VAProfile::Type> + '_ {
        let wanted = profiles_for(codec);
        self.profiles
            .iter()
            .copied()
            .filter(move |p| wanted.contains(p))
            .filter(|p| {
                self.display
                    .query_config_entrypoints(*p)
                    .is_ok_and(|e| e.contains(&libva::VAEntrypoint::VAEntrypointVLD))
            })
    }

    /// Whether a decode config for `codec` can actually be *created*, not
    /// merely advertised.
    ///
    /// [`supports_decode`](Self::supports_decode) reads the driver's own
    /// profile and entrypoint tables. This asks the driver to build the
    /// thing, which is a strictly stronger question: a profile can be listed
    /// with a VLD entrypoint and still refuse the config (an unsupported
    /// `RT_FORMAT`, a disabled engine, a driver that reports optimistically).
    /// Creating a config is cheap and destroying it is immediate, so asking
    /// costs nothing next to discovering it at the first frame.
    ///
    /// Returns true on the first profile that answers, so a driver offering
    /// only the 10-bit profile of a codec still reads as capable.
    pub fn decode_config_works(&self, codec: Codec) -> bool {
        self.decode_profiles(codec).any(|profile| {
            self.display
                .create_config(
                    vec![libva::VAConfigAttrib {
                        type_: libva::VAConfigAttribType::VAConfigAttribRTFormat,
                        value: libva::VA_RT_FORMAT_YUV420,
                    }],
                    profile,
                    libva::VAEntrypoint::VAEntrypointVLD,
                )
                .is_ok()
        })
    }

    /// Whether this display decodes a 10-bit stream of `codec` into 10-bit
    /// (`YUV420_10`, P010) surfaces.
    ///
    /// [`supports_decode`](Self::supports_decode) takes any of a codec's
    /// profiles, so a GPU that decodes VP9 Profile 0 alone says yes to VP9.
    /// A 10-bit stream needs a profile of its own (VP9 Profile 2, HEVC
    /// Main10; AV1 Main carries both depths), asked here by creating the
    /// 10-bit config, as [`decode_config_works`](Self::decode_config_works)
    /// does for 8 bits. H.264 and VP8 answer no.
    pub fn decodes_ten_bit(&self, codec: Codec) -> bool {
        use libva::VAProfile::*;
        let profile = match codec {
            Codec::Vp9 => VAProfileVP9Profile2,
            Codec::H265 => VAProfileHEVCMain10,
            Codec::Av1 => VAProfileAV1Profile0,
            Codec::H264 | Codec::Vp8 => return false,
        };
        let vld = libva::VAEntrypoint::VAEntrypointVLD;
        self.profiles.contains(&profile)
            && self
                .display
                .query_config_entrypoints(profile)
                .is_ok_and(|e| e.contains(&vld))
            && self
                .display
                .create_config(
                    vec![libva::VAConfigAttrib {
                        type_: libva::VAConfigAttribType::VAConfigAttribRTFormat,
                        value: libva::VA_RT_FORMAT_YUV420_10,
                    }],
                    profile,
                    vld,
                )
                .is_ok()
    }

    /// Whether `cros-codecs` can initialise a decoder backend on this display
    /// *at all*, whatever codec the caller actually wants.
    ///
    /// `VaapiBackend::new` builds a throwaway 16x16 init config from a
    /// hardcoded `VAProfileH264Main` + `VAEntrypointVLD` — regardless of the
    /// decoder's codec — and `.expect()`s the result. So on a driver without
    /// H.264 it takes the process down while decoding VP9, on hardware that
    /// decodes VP9 perfectly well. Patent-free driver packages are exactly
    /// that case: Fedora's `libva-intel-media-driver` omits H.264 and HEVC,
    /// and the same GPU gains them under RPM Fusion's
    /// `intel-media-driver-freeworld`.
    ///
    /// This asks [`decode_config_works`](Self::decode_config_works) rather
    /// than reading the profile table, because creating the config is the
    /// same question the backend is about to ask — a driver that advertises
    /// H.264/VLD and then refuses the config would panic just the same.
    ///
    /// The fix belongs upstream (#200), and until it lands this is the only
    /// thing standing between a crates.io consumer and an aborted process:
    /// `[patch.crates-io]` was workspace-local and never reached them (#202).
    /// Delete this once a released `cros-codecs` returns `Err`.
    pub fn supports_backend_init(&self) -> bool {
        self.decode_config_works(Codec::H264)
    }

    /// Every codec this display can decode — for diagnostics and for the
    /// `--hwdec` report.
    pub fn decodable(&self) -> Vec<Codec> {
        [Codec::H264, Codec::H265, Codec::Vp9, Codec::Vp8, Codec::Av1]
            .into_iter()
            .filter(|c| self.supports_decode(*c))
            .collect()
    }
}

impl std::fmt::Debug for VaDisplay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VaDisplay")
            .field("vendor", &self.vendor())
            .field("decodable", &self.decodable())
            .finish()
    }
}

/// The VA profiles that mean "this codec", per codec.
///
/// A profile list rather than one profile: hardware advertises the coding
/// profiles it implements (Main, High, …), and any of them decoding is
/// enough to say the codec is supported. Deliberately no `ConstrainedBaseline`
/// for H.264 — every decoder that has it also has `Main`, and listing it
/// alone would claim support for streams the hardware may refuse.
fn profiles_for(codec: Codec) -> &'static [libva::VAProfile::Type] {
    use libva::VAProfile::*;
    match codec {
        Codec::H264 => &[VAProfileH264Main, VAProfileH264High],
        Codec::H265 => &[VAProfileHEVCMain, VAProfileHEVCMain10],
        Codec::Vp9 => &[VAProfileVP9Profile0, VAProfileVP9Profile2],
        Codec::Av1 => &[VAProfileAV1Profile0],
        Codec::Vp8 => &[VAProfileVP8Version0_3],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The probe answers rather than panicking, on any machine.
    ///
    /// This is the whole contract of this module: on a box with no DRM
    /// device, no driver, or a driver without video support, `open()`
    /// returns `None` and every caller falls back to software.
    #[test]
    fn opening_a_display_never_panics() {
        match VaDisplay::open() {
            None => eprintln!("no VA display here — software fallback is the answer"),
            Some(d) => {
                eprintln!(
                    "VA-API: {} decodes {:?} (backend init: {})",
                    d.vendor(),
                    d.decodable(),
                    d.supports_backend_init()
                );
                // Whatever it reports, it must be self-consistent — and a
                // codec it advertises must survive the stronger probe, or the
                // decoder would construct and then fail at the first frame.
                for codec in d.decodable() {
                    assert!(d.supports_decode(codec));
                    assert!(
                        d.decode_config_works(codec),
                        "{} advertises {codec} but refuses a decode config for it",
                        d.vendor()
                    );
                }
            }
        }
    }

    /// Every open is the same display, whichever thread asks and however
    /// many ask at once (#733).
    ///
    /// Two displays in one process could tear each other down: one
    /// decoder's last `Drop` ran `vaTerminate` while another thread was
    /// inside `vaCreateConfig` on its own display, and iHD crashed the
    /// process. A second display is how that starts, so there must never
    /// be one.
    #[test]
    fn every_open_is_the_one_display() {
        const THREADS: usize = 4;
        let barrier = std::sync::Barrier::new(THREADS);
        let opened: Vec<Option<VaDisplay>> = std::thread::scope(|s| {
            let threads: Vec<_> = (0..THREADS)
                .map(|_| {
                    s.spawn(|| {
                        barrier.wait();
                        VaDisplay::open()
                    })
                })
                .collect();
            threads
                .into_iter()
                .map(|t| t.join().expect("opening a display never panics"))
                .collect()
        });
        if opened.iter().all(Option::is_none) {
            eprintln!("skipping: no VA display");
            return;
        }
        let mut displays: Vec<VaDisplay> = opened
            .into_iter()
            .map(|d| d.expect("one thread opened a display, so every thread does"))
            .collect();
        displays.push(VaDisplay::open().expect("a display that opened opens again"));
        let first = displays[0].handle();
        for other in &displays[1..] {
            assert!(
                Arc::ptr_eq(&first, &other.handle()),
                "two opens gave two VA displays, and one's vaTerminate can \
                 crash a thread using the other"
            );
        }
    }

    /// Every codec maps to at least one profile, so `supports_decode` can
    /// never be vacuously false because the table forgot an arm.
    #[test]
    fn every_codec_has_profiles() {
        for codec in [Codec::H264, Codec::H265, Codec::Vp9, Codec::Vp8, Codec::Av1] {
            assert!(!profiles_for(codec).is_empty(), "{codec} has no profiles");
        }
    }
}
