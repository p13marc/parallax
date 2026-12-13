//! The toolchain pin is written down three times; this is what keeps them
//! honest.
//!
//! `rust-toolchain.toml` is what rustup applies to every `cargo` invocation in
//! the repo, so it governs what a developer builds and lints with.
//! `.forgejo/images/rust.sh` is what the CI images are built with — every CI
//! job runs in one, and none installs a toolchain of its own — and
//! `publish-crates.yml` spells it out for `dtolnay/rust-toolchain`, which
//! requires an explicit `toolchain:` input and will not read the file.
//!
//! Several sources of truth for one fact is a drift waiting to happen — and the
//! drift it invites is exactly the one the pin exists to prevent: CI linting
//! with a different compiler than anyone can reproduce. So the two are
//! compared here, in the same spirit as `every_code_is_pinned` and
//! `test_plugin_abi_version`: a number that must not move quietly gets a test
//! that fails when it does.
//!
//! The MSRV is deliberately *not* this number. `Cargo.toml`'s `rust-version`
//! is the oldest compiler the crate promises to build on, enforced by the
//! `msrv` CI job; the pin is what development happens on. They move
//! independently, and the job overrides the file with `RUSTUP_TOOLCHAIN` so
//! that stays true. The images carry it beside the pin, and it is held to
//! `Cargo.toml` here too.

const TOOLCHAIN_TOML: &str = include_str!("../rust-toolchain.toml");
const CI_YML: &str = include_str!("../.forgejo/workflows/ci.yml");
const IMAGE_RUST: &str = include_str!("../.forgejo/images/rust.sh");
const PUBLISH_YML: &str = include_str!("../.forgejo/workflows/publish-crates.yml");
const CARGO_TOML: &str = include_str!("../Cargo.toml");

/// The value of `key = "value"` on the first uncommented line that sets it.
fn scalar(haystack: &str, key: &str) -> Option<String> {
    haystack.lines().find_map(|line| {
        let line = line.trim();
        if line.starts_with('#') {
            return None;
        }
        let rest = line.strip_prefix(key)?.trim_start();
        let rest = rest.strip_prefix(['=', ':'])?.trim();
        Some(rest.trim_matches(['"', '\'']).to_string())
    })
}

#[test]
fn the_pin_and_the_ci_images_name_the_same_toolchain() {
    let pinned = scalar(TOOLCHAIN_TOML, "channel").expect("rust-toolchain.toml has a channel");
    let ci = scalar(IMAGE_RUST, "RUST").expect(".forgejo/images/rust.sh sets RUST");

    assert_eq!(
        pinned, ci,
        "rust-toolchain.toml pins {pinned} but the CI images carry {ci}. \
         Whichever is right, both have to say it — a developer whose clippy is \
         not CI's clippy cannot reproduce a red build, which is the whole \
         reason the pin exists. (The images set RUSTUP_AUTO_INSTALL=0, so CI \
         fails rather than download the pin; a new version in rust.sh is a \
         new image tag: `scripts/ci_changes.py --retag`.)"
    );
}

/// The `msrv` job tests the MSRV only if the image has it, and only if the
/// job asks for that one: `RUSTUP_TOOLCHAIN` is what outranks the pin.
#[test]
fn the_ci_images_carry_the_msrv_the_msrv_job_asks_for() {
    let msrv = scalar(CARGO_TOML, "rust-version").expect("Cargo.toml has a rust-version");
    let carried = scalar(IMAGE_RUST, "MSRV").expect(".forgejo/images/rust.sh sets MSRV");
    let asked = scalar(CI_YML, "RUSTUP_TOOLCHAIN").expect("the msrv job sets RUSTUP_TOOLCHAIN");

    assert_eq!(
        msrv, carried,
        "Cargo.toml promises Rust {msrv}, the CI images carry {carried}"
    );
    assert_eq!(
        msrv, asked,
        "Cargo.toml promises Rust {msrv}, the msrv job asks for {asked}"
    );
}

/// What `rust-toolchain.toml` lists, the images must have installed: with
/// auto-install off, a missing component is a job that fails to start.
#[test]
fn the_ci_images_install_what_the_pin_asks_for() {
    let listed =
        scalar(TOOLCHAIN_TOML, "components").expect("rust-toolchain.toml lists components");
    let installed = IMAGE_RUST
        .lines()
        .find_map(|l| l.trim().strip_prefix("--component "))
        .expect("rust.sh installs components with `--component a,b`");
    for component in listed.trim_matches(['[', ']']).split(',') {
        let component = component.trim().trim_matches('"');
        assert!(
            installed.split([',', ' ']).any(|c| c == component),
            "rust-toolchain.toml lists {component}, which the CI images do not install ({installed})"
        );
    }
    // rust.sh adds a target only when asked (`wasm`, the Ubuntu image's), so a
    // target the pin names would be missing from some image — and with
    // RUSTUP_AUTO_INSTALL=0 a job there fails instead of fetching it.
    assert!(
        scalar(TOOLCHAIN_TOML, "targets").is_none(),
        "rust-toolchain.toml lists targets: install them in every CI image (rust.sh's \
         unconditional rustup-init line), then relax this check"
    );
}

/// The crates.io publish workflow builds and tests the crate it uploads, with
/// its own spelled-out toolchain — so a third copy of the number, and the one
/// whose drift costs most: a release verified on a compiler nobody develops on.
#[test]
fn the_publish_workflow_uses_the_pin() {
    let pinned = scalar(TOOLCHAIN_TOML, "channel").expect("rust-toolchain.toml has a channel");
    let publish = scalar(PUBLISH_YML, "toolchain").expect("publish-crates.yml names a toolchain");

    assert_eq!(
        pinned, publish,
        "rust-toolchain.toml pins {pinned} but publish-crates.yml installs {publish}"
    );
}

/// A pin older than the MSRV would mean the crate is developed on a compiler
/// it does not claim to support, and the `msrv` job would be testing something
/// *newer* than the pin — the check inverted.
#[test]
fn the_pin_is_not_older_than_the_msrv() {
    fn parts(v: &str) -> Vec<u32> {
        v.split('.').filter_map(|p| p.parse().ok()).collect()
    }

    let pinned = scalar(TOOLCHAIN_TOML, "channel").expect("a channel");
    let msrv = scalar(CARGO_TOML, "rust-version").expect("Cargo.toml has a rust-version");

    assert!(
        parts(&pinned) >= parts(&msrv),
        "the toolchain pin ({pinned}) is older than the MSRV ({msrv})"
    );
}

/// Whether a `uses:` line takes the toolchain action at one commit.
///
/// The action's branches are named for toolchains — `@stable` installs
/// whatever stable is today — and `@master`, which installs what `toolchain:`
/// says, is still a branch: the code that runs in every job changes when it
/// does. A full commit id is neither.
fn pinned_action(line: &str) -> bool {
    line.split("rust-toolchain@")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .is_some_and(|r| r.len() == 40 && r.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// CI's toolchain is the images'. A job that installed one of its own would
/// be a second path to the compiler — the one the pin cannot see.
#[test]
fn no_ci_job_installs_a_toolchain() {
    let installing: Vec<&str> = CI_YML
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .filter(|l| {
            l.contains("rust-toolchain@")
                || l.contains("rustup toolchain install")
                || l.contains("rustup-init")
        })
        .collect();

    assert!(
        installing.is_empty(),
        "these CI steps install a toolchain; the images carry it (.forgejo/images/rust.sh): {installing:#?}"
    );
}

/// The publish lane installs a toolchain too, and builds what is released.
#[test]
fn the_publish_lane_takes_the_action_at_one_commit() {
    let floating: Vec<&str> = PUBLISH_YML
        .lines()
        .filter(|l| l.contains("rust-toolchain@") && !l.trim_start().starts_with('#'))
        .filter(|l| !pinned_action(l))
        .collect();

    assert!(floating.is_empty(), "{floating:#?}");
}

/// The action ref is only half the line. A commit id pins the *action*;
/// `toolchain:` picks the *compiler*, and `toolchain: stable` floats exactly
/// as badly as `rust-toolchain@stable` would — while sailing through the
/// check above. The publish lane's `toolchain:` is held to the pin by
/// `the_publish_workflow_uses_the_pin`; this keeps it to one such input.
#[test]
fn the_publish_lane_selects_one_toolchain() {
    let inputs = PUBLISH_YML
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("toolchain:"))
        .count();
    assert_eq!(
        inputs, 1,
        "publish-crates.yml selects {inputs} toolchains; the pin is one"
    );
}
