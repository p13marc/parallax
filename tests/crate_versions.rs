//! The crates that are released together carry one version, and every pin
//! on them says that version.
//!
//! The engine's manifest pins the core and the media crate by version (a
//! `path` alone cannot be published), the media crate pins the core, and so
//! do the browser bindings. A release bumps all of them by hand; a pin left
//! behind publishes an engine that asks crates.io for a version that does
//! not exist, or — worse — for the previous one, which does.

use std::path::Path;

/// The crates versioned with the engine, as directories under the root.
const TOGETHER: [&str; 5] = [
    ".",
    "parallax-core",
    "parallax-media",
    "parallax-player",
    "parallax-iced",
];

/// Every manifest that may pin one of them.
const MANIFESTS: [&str; 6] = [
    "Cargo.toml",
    "parallax-core/Cargo.toml",
    "parallax-media/Cargo.toml",
    "parallax-web/Cargo.toml",
    "parallax-player/Cargo.toml",
    "parallax-iced/Cargo.toml",
];

/// The packages a pin may name.
const PINNED: [&str; 3] = [
    "parallax-pipeline",
    "parallax-pipeline-core",
    "parallax-pipeline-media",
];

fn read(path: &str) -> String {
    let full = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    std::fs::read_to_string(&full).unwrap_or_else(|e| panic!("{}: {e}", full.display()))
}

/// The value of `key = "…"` on a line, if the line has one.
///
/// A pin is read from **one line**: `x = { package = "…", version = "…" }`.
/// One written as a `[dependencies.x]` table, or split across lines, is not
/// seen — keep them inline, as every one in the tree is.
fn quoted<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let at = line.find(key)?;
    let rest = line[at + key.len()..].trim_start().strip_prefix('=')?;
    let rest = rest.trim_start().strip_prefix('"')?;
    rest.split('"').next()
}

/// A manifest's own `[package]` version.
fn package_version(manifest: &str) -> String {
    let mut in_package = false;
    for line in manifest.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            in_package = line == "[package]";
        } else if in_package && line.starts_with("version") {
            return quoted(line, "version")
                .expect("a quoted version")
                .to_string();
        }
    }
    panic!("no [package] version");
}

#[test]
fn the_crates_released_together_have_one_version() {
    let engine = package_version(&read("Cargo.toml"));
    for dir in TOGETHER {
        let version = package_version(&read(&format!("{dir}/Cargo.toml")));
        assert_eq!(
            version, engine,
            "{dir}/Cargo.toml is not at the engine's version"
        );
    }
}

#[test]
fn every_pin_on_them_names_that_version() {
    let engine = package_version(&read("Cargo.toml"));
    let mut pins = 0;
    for path in MANIFESTS {
        for (n, line) in read(path).lines().enumerate() {
            if line.trim_start().starts_with('#') {
                continue;
            }
            let Some(package) = quoted(line, "package") else {
                continue;
            };
            if !PINNED.contains(&package) {
                continue;
            }
            // A pin without a version is a path-only dependency of a crate
            // that is not published; nothing to hold it to.
            let Some(version) = quoted(line, "version") else {
                continue;
            };
            assert_eq!(
                version,
                engine,
                "{path}:{}: {package} is pinned at {version}, the release is {engine}",
                n + 1
            );
            pins += 1;
        }
    }
    // The engine's two on the media crate, its one on the core, the media
    // crate's on the core and the bindings' on the core. Fewer means the
    // scan stopped seeing them.
    assert!(pins >= 5, "only {pins} pins found");
}

#[test]
fn the_scan_reads_a_dependency_line() {
    let line = r#"x = { package = "parallax-pipeline-core", version = "1.2.3", path = "x" }"#;
    assert_eq!(quoted(line, "package"), Some("parallax-pipeline-core"));
    assert_eq!(quoted(line, "version"), Some("1.2.3"));
    assert_eq!(quoted("version.workspace = true", "version"), None);
}
