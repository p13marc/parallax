//! The tree keeps one way of doing a thing (#454).
//!
//! When something is replaced, what it replaced is deleted in the same
//! change, and the break is written in the CHANGELOG. A comment that calls
//! code in the tree by the word below is describing a second path that was
//! kept — so the word is the tripwire, with the phrases and the attribute
//! that go with it: none may appear in any source file of the workspace's
//! crates. History belongs in the CHANGELOG and in
//! `docs/research/`, which this does not read.

use std::path::{Path, PathBuf};

const ROOTS: &[&str] = &[
    "src",
    "parallax-core/src",
    "parallax-media/src",
    "parallax-macros/src",
    "parallax-web/src",
    "parallax-player/src",
    "parallax-iced/src",
    "examples",
    "benches",
];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn no_source_file_calls_its_own_code_by_that_word() {
    // Spelled in halves so this file would pass its own rule. The word
    // itself, the two phrases a kept path is usually excused with, and the
    // attribute that marks one. ("deprecated" and "compatibility" alone are
    // ordinary words here: `#[allow(deprecated)]` on another crate's API,
    // "compared for compatibility" of two formats.)
    let banned = [
        ["leg", "acy"].concat(),
        ["backward ", "compat"].concat(),
        ["backward-", "compat"].concat(),
        ["backwards ", "compat"].concat(),
        ["backwards-", "compat"].concat(),
        ["#[depre", "cated"].concat(),
    ];
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for dir in ROOTS {
        // A root that moved would otherwise drop out of the walk unnoticed.
        assert!(root.join(dir).is_dir(), "{dir} is not a directory any more");
        rust_files(&root.join(dir), &mut files);
    }
    assert!(files.len() > 100, "the walk found the tree");

    let mut hits = Vec::new();
    for file in files {
        // A file that cannot be read is a file that was not checked.
        let text = std::fs::read_to_string(&file)
            .unwrap_or_else(|e| panic!("{} cannot be read: {e}", file.display()));
        for (n, line) in text.lines().enumerate() {
            let lower = line.to_lowercase();
            if banned.iter().any(|b| lower.contains(b.as_str())) {
                let shown = file.strip_prefix(root).unwrap_or(&file).display();
                hits.push(format!("{shown}:{}: {}", n + 1, line.trim()));
            }
        }
    }
    assert!(
        hits.is_empty(),
        "these lines describe a second path that was kept; remove the path, \
         or say what the code is for:\n{}",
        hits.join("\n")
    );
}
