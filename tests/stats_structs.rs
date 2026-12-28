//! Every public stats struct can grow a field, and can be built outside the
//! crate (#893, #894).
//!
//! `#[non_exhaustive]` is what lets a counter be added without breaking
//! whoever builds or destructures the struct. It also takes the literal away
//! from other crates, so a consumer's test that wants a value needs a
//! `Default` to start from. Nothing but this reminds the author of the next
//! one.

use std::path::{Path, PathBuf};

const ROOTS: &[&str] = &["src", "parallax-core/src", "parallax-media/src"];

/// Structs of the same kind under another name. Not every `*Report` or
/// `*Metrics` is one, so these are named.
const ALSO: &[&str] = &["RtReport", "ArenaMetrics", "EncodeLatency"];

/// No sensible default: `RtReport` holds callbacks, and is built with
/// `RtReport::detached()`.
const NO_DEFAULT: &[&str] = &["RtReport"];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// The name of the stats struct this line declares.
fn declared(line: &str) -> Option<&str> {
    let rest = line.trim_start().strip_prefix("pub struct ")?;
    let end = rest
        .find(|c: char| !c.is_alphanumeric() && c != '_')
        .unwrap_or(rest.len());
    let name = &rest[..end];
    (name.ends_with("Stats") || ALSO.contains(&name)).then_some(name)
}

/// The attributes above line `at`, doc comments left out, as one string: a
/// `derive` may be spread over several lines.
fn attributes(lines: &[&str], at: usize) -> String {
    let mut found = Vec::new();
    for line in lines[..at].iter().rev().map(|l| l.trim()) {
        if line.starts_with("//") {
            continue;
        }
        // The item before this one, or the gap after it.
        if line.is_empty() || line.ends_with(['}', ';', '{']) {
            break;
        }
        found.push(line);
    }
    found.reverse();
    found.concat()
}

#[test]
fn every_public_stats_struct_is_non_exhaustive_and_has_a_default() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for dir in ROOTS {
        rust_files(&root.join(dir), &mut files);
    }

    let mut seen = Vec::new();
    let mut hits = Vec::new();
    for file in files {
        let text = std::fs::read_to_string(&file)
            .unwrap_or_else(|e| panic!("{} cannot be read: {e}", file.display()));
        let lines: Vec<&str> = text.lines().collect();
        for (n, line) in lines.iter().enumerate() {
            let Some(name) = declared(line) else { continue };
            seen.push(name.to_string());
            let attributes = attributes(&lines, n);
            let shown = file.strip_prefix(root).unwrap_or(&file).display();
            if !attributes.contains("#[non_exhaustive]") {
                hits.push(format!("{shown}:{}: {name}: #[non_exhaustive]", n + 1));
            }
            let has_default = attributes.contains("Default")
                || text.contains(&format!("impl Default for {name} "));
            if !has_default && !NO_DEFAULT.contains(&name) {
                hits.push(format!("{shown}:{}: {name}: Default", n + 1));
            }
        }
    }

    assert!(seen.len() >= 50, "the walk found only {}", seen.len());
    for name in ALSO {
        assert!(seen.iter().any(|s| s == name), "{name} is gone: drop it");
    }
    hits.sort();
    assert!(
        hits.is_empty(),
        "these public stats structs lack what follows their name:\n{}",
        hits.join("\n")
    );
}
