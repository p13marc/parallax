#!/usr/bin/env python3
"""Which CI jobs a change needs, from the files it touches — and which
integration tests a feature combination's test run needs.

    scripts/ci_changes.py --base origin/master     the jobs, as `job=true|false`,
                                                   and `select_tests=…` (stdout),
                                                   and which file asked for
                                                   which (stderr)
    scripts/ci_changes.py --files a.rs b.md        classify a list (no git)
    scripts/ci_changes.py --tests "f1,f2"          `--lib --bins --test …` for
                                                   that combination (stdout),
                                                   why each test (stderr);
                                                   `--filter EXPR` for a run
                                                   that filters by name
    scripts/ci_changes.py --test-plan              what each test run in
                                                   ci.yml builds
    scripts/ci_changes.py --self-test

`ci.yml` starts with a `changes` job that runs this and exposes each line
as an output; every other job but `audits` is skipped when its output is
`false`, and only then (a `changes` job that fails skips nothing). Every
pull request used to run all eighteen jobs, about 52 runner-minutes on a
lane that runs three at a time: twenty minutes of wall time for a change to
the player, which one job reads.

The rules err one way. A file no rule knows runs everything, and so does
anything that defines CI (all of `.forgejo/`, this script) or the build (a
manifest, the lockfile, the toolchain, `.cargo/`, `.config/`) — every job,
and every test in every test run (`select_tests=false`, `FULL_MATRIX`, which
also lists the build scripts). Without `--base`, or when the diff cannot be
computed, everything runs: that is the scheduled and the manual run, which
are also the backstop for a hole in the test selection.
`audits` is not listed because it always runs: it is `cargo fmt` and the
tests that read the repository rather than the code
(`no_second_paths`, `readme_features`, `toolchain_pin`, `crate_versions`,
`stats_structs`) — which is why a change to the player's source can skip
`test`, though `no_second_paths` reads that source.

What a rule may leave out is decided by what the job reads:

  ENGINE          the root crate, its library: every job that builds it with
                  a feature set of its own, and `docs`
  ENGINE_TARGETS  the root crate's own tests, examples and benches: ENGINE
                  less `docs`, which documents the library only
  iced            the player and parallax-iced, which depend on the root
                  crate's library, and the files the Flatpak ships
  workspace_members  the macros crate and the example plugin (which `test`
                  also builds and runs: tests/plugin_load.rs loads it)
  web             parallax-core, parallax-media and parallax-web, none of
                  which depends on the root crate
  deny            manifests, the lockfile, deny.toml

A file Rust source reads runs, on top of its rule, the jobs that run that
source (`read_by_source`): the classifier scans every string literal in
Rust source for a tracked path — `include_bytes!`, a path off
`CARGO_MANIFEST_DIR`, `read_to_string` — so a test that starts reading
`docs/elements.md` makes that file run the test's jobs with no rule
written. Markdown that `include_str!` compiles runs the including file's
rule. What the audit tests read needs neither: `README.md` is compiled by
`tests/readme_features.rs`, which `audits` runs on every change — and
which a path filter on the trigger used to skip.

Inside the engine the rules are finer, because its source says what each
feature combination compiles, and ci.yml says which combinations each job
builds: every cargo line of every job is read (`ci_combos`), with
`$SENSOR_FEATURES` and the like expanded from its `env:`, so the two cannot
drift, and a line the script cannot read fails the self-test.

  src/            a file's gate is the `#[cfg]`s on every `mod` declaration
                  from src/lib.rs to it (`walk`), or its binary's
                  `required-features`; it runs the jobs with a combination
                  for which that gate is not definitely false — Kleene's
                  three values, every predicate but `feature` and `test`
                  unknown (`cfg_value`). `src/elements/codec/vaapi.rs` runs
                  `vaapi-check`, `feature-union` and the player, which enables
                  vaapi; a `cfg(test)` file skips `docs` and the crates that
                  depend on the engine; a file the walk does not reach runs
                  what every src/ file did.
  tests/ examples/ benches/
                  a target (with what it includes: `tests/support/`) runs the
                  jobs that compile it with no features, those whose features
                  it names (`feature = "…"`, or its `required-features`), and
                  those whose test run selects it (`target_jobs`).

In a pull request's run, a feature combination's test run builds `--lib
--bins` and only the integration tests that combination can change
(`--tests`, `select_tests`): those that name one of its features or whose
`required-features` it meets, and those that reach code a feature changes
without naming it — the factory, which registers elements per feature (a
test that parses a gated name, or lists them), and `TEST_RULES` — less, in
a run that filters by name (`-E`), those with no name it can match. The
self-test finds every place a feature changes code a default build compiles
(`scan_rust`'s switches: written so that what it does not recognise counts
as one) and fails on one no rule covers (`FEATURE_SWITCHES`). Every test
still runs in the default-feature run, which selects nothing; every
combination's clippy or check still compiles every target. A test that
cannot change under a feature runs once instead of in each of ten
combinations.
"""
import argparse
import functools
import hashlib
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import textwrap
import tomllib
from typing import NamedTuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
JOBS = [
    "test", "iced", "feature_gates", "libcamera", "codec_libs", "clippy",
    "display_check", "msrv", "vaapi_check", "feature_union", "zenoh_degraded",
    "simd_check", "docs", "vulkan_check", "workspace_members", "web", "deny",
]
ALL = frozenset(JOBS)
NONE = frozenset()
# Every job that builds the root crate's library with features of its own.
ENGINE = frozenset({
    "test", "feature_gates", "libcamera", "codec_libs", "clippy", "display_check",
    "msrv", "vaapi_check", "feature_union", "zenoh_degraded", "simd_check", "docs",
    "vulkan_check",
})
# Those that also build its tests, examples and benches (`--all-targets`,
# `nextest`).
ENGINE_TARGETS = ENGINE - {"docs"}
# What depends on the root crate's library from outside it (`test` builds
# the example plugin, for tests/plugin_load.rs).
DEPENDENTS = frozenset({"iced", "test", "workspace_members"})
# The tests `audits` runs on every change: what they read needs no rule.
AUDIT_TESTS = frozenset({
    "tests/no_second_paths.rs", "tests/readme_features.rs",
    "tests/toolchain_pin.rs", "tests/crate_versions.rs", "tests/stats_structs.rs",
})
# Which jobs build and run each part's own tests: a file that source reads
# (`include_bytes!`, a path off `CARGO_MANIFEST_DIR`, `read_to_string`)
# must, when it changes, run the jobs that run the source reading it. The
# self-test holds every rule to that.
RUNNERS = [
    ("parallax-core/", frozenset({"web"})),
    ("parallax-media/", frozenset({"web"})),
    ("parallax-web/", frozenset({"web"})),
    ("parallax-iced/", frozenset({"iced"})),
    ("parallax-player/", frozenset({"iced"})),
    ("parallax-macros/", frozenset({"feature_gates", "workspace_members"})),
    # tests/plugin_load.rs builds the plugin and runs it in `test`'s
    # default-feature run.
    ("examples/example-plugin/", frozenset({"workspace_members", "test"})),
    ("src/", ENGINE_TARGETS),
    ("tests/", ENGINE_TARGETS),
    ("benches/", ENGINE_TARGETS),
    ("examples/", ENGINE_TARGETS),
]

# First match wins. A pattern's `*` does not cross a `/`; `**` does.
RULES = [
    # CI itself, and what every build reads.
    (".forgejo/**", ALL),
    ("scripts/ci_changes.py", ALL),
    ("Cargo.toml", ALL),
    ("Cargo.lock", ALL),
    ("**/Cargo.toml", ALL),
    ("rust-toolchain.toml", ALL),
    (".cargo/**", ALL),
    (".config/nextest.toml", ALL),
    ("deny.toml", frozenset({"deny"})),
    # Prose. The Markdown that is compiled is matched before this, in
    # `jobs_for`.
    ("**/*.md", NONE),
    # The OS-free crates: the engine re-exports both, and the web crate
    # binds them.
    ("parallax-core/**", ALL),
    ("parallax-media/**", ALL),
    ("parallax-web/**", frozenset({"web"})),
    # Optional (`macros`), so only what enables it and what clippies it.
    ("parallax-macros/**", frozenset({"feature_gates", "workspace_members"})),
    # Clippied by `workspace_members`; built, loaded and run by
    # tests/plugin_load.rs, which names no feature: of a pull request's test
    # runs, `test`'s default-feature one is the one that runs it.
    ("examples/example-plugin/**", frozenset({"workspace_members", "test"})),
    # The engine. Its Rust files are narrowed, by what compiles each one,
    # in `refine`; these are the answers when it cannot say.
    ("src/**", ENGINE | DEPENDENTS),
    ("build.rs", ENGINE | DEPENDENTS),
    ("benches/**", ENGINE_TARGETS),
    ("examples/**", ENGINE_TARGETS),
    # Read by the player's tests and its CI step, and by core's and media's
    # tests, which run in `web` (the self-test's reads check keeps it so).
    ("tests/fixtures/**", ENGINE_TARGETS | {"iced", "web"}),
    ("tests/**", ENGINE_TARGETS),
    # The player, its widget, and what the Flatpak ships (the iced job
    # validates the desktop file and the metainfo).
    ("parallax-iced/**", frozenset({"iced"})),
    ("parallax-player/**", frozenset({"iced"})),
    ("flatpak/**", frozenset({"iced"})),
    # No job runs these; the generic rule is checked by the self-test.
    ("scripts/**", NONE),
    ("docs/**", NONE),
    ("plans/**", NONE),
    ("justfile", NONE),
    ("LICENSE*", NONE),
    (".gitignore", NONE),
    ("renovate.json", NONE),
]


def matches(path, pattern):
    """`*` stays inside one path component; `**` spans them."""
    regex = ""
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            regex += "(?:.*/)?"
            i += 3
        elif pattern.startswith("**", i):
            regex += ".*"
            i += 2
        elif pattern[i] == "*":
            regex += "[^/]*"
            i += 1
        else:
            regex += re.escape(pattern[i])
            i += 1
    return re.fullmatch(regex, path) is not None


NO_RULE = "no rule: everything"


def rule_for(path):
    for pattern, jobs in RULES:
        if matches(path, pattern):
            return jobs, pattern
    return ALL, NO_RULE


# The rules whose files make every test run build every test, not only what
# its features can change (`--tests`): what defines CI or the build. A
# manifest or lockfile change can turn a third-party crate's feature on in a
# default build — cargo unifies them — which nothing here can see; a change
# to ci.yml or this script changes the selection itself; a build script can
# set a cfg or an environment variable the reader cannot see; and a file no rule
# knows, nobody has thought about. With no diff (the scheduled and the
# manual run), nothing selects either: they are the backstop for a hole in
# the selection.
FULL_MATRIX = frozenset({
    ".forgejo/**", "scripts/ci_changes.py", "Cargo.toml", "Cargo.lock", "**/Cargo.toml",
    "build.rs", "**/build.rs", "rust-toolchain.toml", ".cargo/**", ".config/**", NO_RULE,
})


def selects_tests(paths):
    """Whether this change's test runs may select (`--tests`): there is a
    diff, and nothing in it defines CI or the build (`FULL_MATRIX`). Each
    path is matched against those patterns themselves, not by the rule that
    decides its jobs, so a narrower rule placed ahead of one in `RULES`
    cannot take a manifest out of the full matrix (review 1113)."""
    patterns = FULL_MATRIX - {NO_RULE}
    return paths is not None and not any(
        rule_for(path)[1] == NO_RULE or any(matches(path, pattern) for pattern in patterns)
        for path in paths)


def jobs_for(path, known):
    """(jobs, the rule that decided) for one changed file: its rule's —
    narrowed, for Rust in the engine, by what compiles it (`refine`) — and
    those of any source that reads it (`read_by_source`)."""
    jobs, rule = rule_for(path)
    try:
        finer = refine(path, rule)
    except (OSError, ValueError, KeyError, IndexError, StopIteration) as error:
        # The rule's answer is the wider one: err toward running.
        finer = None
        rule = f"{rule} (cannot narrow it: {error})"
    if finer is not None:
        jobs, rule = finer
    extra = known.get(path, NONE) - jobs
    if extra:
        return jobs | extra, f"{rule} + read by source"
    return jobs, rule


def classify(paths, known):
    needed, why = set(), []
    for path in paths:
        jobs, rule = jobs_for(path, known)
        needed |= jobs
        why.append((path, rule, jobs))
    return needed, why


def tracked():
    """The repository's files, as git lists them (the filesystem, less
    target/, without git)."""
    listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, text=True)
    if listed.returncode == 0 and listed.stdout:
        return {path for path in listed.stdout.split("\0") if path}
    return {
        p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
        if p.is_file() and "target" not in p.relative_to(ROOT).parts and ".git" not in p.relative_to(ROOT).parts
    }


def runners(source):
    for prefix, jobs in RUNNERS:
        if source.startswith(prefix):
            return jobs
    return ALL


def directories(files):
    return {"/".join(f.split("/")[:i]) + "/" for f in files for i in range(1, f.count("/") + 1)}


def names_in(source, text, files, dirs):
    """The tracked files and directories that string literals in `text`
    (the Rust file `source`) name — relative to the source, to its crate,
    or to the root. A `{placeholder}` ends a name, so `"…/fixtures/{name}"`
    is the directory; a name that starts with `/` (or with a `{}` that
    `format!` fills) is one joined to `env!("CARGO_MANIFEST_DIR")`, so
    `"/README.md"` counts though it has no other slash."""
    here = pathlib.PurePosixPath(source).parent
    crate = pathlib.PurePosixPath(next((p for p, _ in RUNNERS if source.startswith(p) and p != "src/"), ""))
    found = set()
    for literal in re.findall(r'"((?:[^"\\\n]|\\.)*)"', text):
        # A leading `{}` is the directory `format!` joins on (the crate's,
        # in practice): `"{}/../tests/fixtures/{name}"`.
        head = re.sub(r"^\{[^}]*\}", "", literal).split("{", 1)[0]
        name = head.lstrip("/")
        if len(name) < 4 or ("/" not in name and not head.startswith("/")):
            continue
        for base in (here, crate, pathlib.PurePosixPath(".")):
            parts = []
            for part in (base / name).parts:
                if part == "..":
                    if not parts:
                        break
                    parts.pop()
                elif part != ".":
                    parts.append(part)
            else:
                path = "/".join(parts)
                if path in files:
                    found.add(path)
                    break
                if head.endswith("/") and path + "/" in dirs:
                    found.add(path + "/")
                    break
    return found


def reads(files):
    """(source, path) for every tracked file or directory that Rust source
    names (`names_in`). The audit tests are left out: they always run."""
    dirs = directories(files)
    found = set()
    for source in sorted(f for f in files if f.endswith(".rs") and f not in AUDIT_TESTS):
        text = (ROOT / source).read_text(errors="replace")
        found |= {(source, path) for path in names_in(source, text, files, dirs)}
    return found


def read_by_source(files=None):
    """Tracked files that Rust source reads: path -> the jobs to run when it
    changes, on top of its rule's.

    Markdown that `include_str!` compiles is part of the including file, so
    it runs that file's rule. The audit tests are left out: README.md is
    compiled only by tests/readme_features.rs, which `audits` runs on every
    change, so a README edit runs nothing more. Anything else source names
    (`reads`) runs the
    jobs that run the reading source's tests (`RUNNERS`): a fixture, the
    metainfo the player's test checks, an icon directory. A name that
    merely looks like a path runs a job more, which is the safe side.
    """
    files = tracked() if files is None else files
    known = {}
    for source in sorted(f for f in files if f.endswith(".rs") and f not in AUDIT_TESTS):
        text = (ROOT / source).read_text(errors="replace")
        for include in re.findall(r'include_str!\(\s*"([^"]+\.md)"\s*\)', text):
            try:
                path = ((ROOT / source).parent / include).resolve().relative_to(ROOT).as_posix()
            except ValueError:
                continue
            known[path] = known.get(path, NONE) | rule_for(source)[0]
    for source, path in reads(files):
        for target in ([f for f in files if f.startswith(path)] if path.endswith("/") else [path]):
            known[target] = known.get(target, NONE) | runners(source)
    return known


IMAGES = ROOT / ".forgejo/images"
IMAGE_REPO = "git.marcpardo.eu/marcpardo/parallax-ci"
IMAGE_REF = re.compile(r"^      image: " + re.escape(IMAGE_REPO) + r":([a-z]+)-([0-9a-f]+)\s*$", re.M)


def image_tag():
    """A hash of everything the CI images are built from: a change there is
    a new tag, so a new image, never a rebuilt one under an old name. The
    files git tracks, as CI's checkout has them — an editor's backup in a
    developer's tree would otherwise make a tag CI never computes."""
    digest = hashlib.sha256()
    prefix = IMAGES.relative_to(ROOT).as_posix() + "/"
    for relative in sorted(p for p in tracked() if p.startswith(prefix)):
        digest.update(relative.encode() + b"\0" + (ROOT / relative).read_bytes() + b"\0")
    return digest.hexdigest()[:12]


class StaleTag(Exception):
    """ci.yml names a tag the files under .forgejo/images/ no longer hash to."""


def missing_images(registry):
    """The flavours whose image, as ci.yml names it, the registry answers
    404 for. Anything else it answers (a timeout, a 401, a 5xx) raises: only
    a definite "no such tag" is a reason to build one."""
    import urllib.error
    import urllib.request

    repository = IMAGE_REPO.split("/", 1)[1]
    named = sorted(set(IMAGE_REF.findall((ROOT / ".forgejo/workflows/ci.yml").read_text())))
    # The image job builds `image_tag()`: checking another would build
    # nothing, or push a tag no job pulls.
    tag = image_tag()
    stale = sorted({written for _, written in named if written != tag})
    if stale:
        raise StaleTag(f"ci.yml names parallax-ci:*-{', '.join(stale)}, but .forgejo/images/ "
                       f"hashes to {tag}: run `python3 scripts/ci_changes.py --retag`")
    with urllib.request.urlopen(f"{registry}/v2/token?scope=repository:{repository}:pull", timeout=20) as answer:
        token = json.load(answer)["token"]
    missing = []
    for flavour, tag in named:
        request = urllib.request.Request(
            f"{registry}/v2/{repository}/manifests/{flavour}-{tag}", method="HEAD",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": ", ".join([
                    "application/vnd.oci.image.index.v1+json",
                    "application/vnd.oci.image.manifest.v1+json",
                    "application/vnd.docker.distribution.manifest.v2+json",
                    "application/vnd.docker.distribution.manifest.list.v2+json",
                ]),
            })
        try:
            urllib.request.urlopen(request, timeout=20).close()
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            print(f"ci_changes: the registry has no parallax-ci:{flavour}-{tag}", file=sys.stderr)
            missing.append(flavour)
    return missing


def images_missing(registry):
    """Whether the image job has a tag to build. A registry that cannot say
    is taken to have them: the jobs' pulls then fail, loudly, where a guess
    the other way would rebuild — and replace — a tag that may well exist."""
    try:
        missing = missing_images(registry)
    except StaleTag as error:
        # The image job then fails saying so (`--missing-images`), and
        # `audits` with it.
        print(f"::error::ci_changes: {error}", file=sys.stderr)
        return True
    except (OSError, ValueError, KeyError) as error:
        print(f"::warning::ci_changes: cannot ask {registry} for the CI images ({error}): "
              "taking them to be there; a job's pull will say if they are not", file=sys.stderr)
        return False
    if not missing:
        print("ci_changes: the registry has every CI image ci.yml names", file=sys.stderr)
    return bool(missing)


def retag():
    """Point ci.yml's jobs at the images `.forgejo/images/` builds now."""
    workflow = ROOT / ".forgejo/workflows/ci.yml"
    tag = image_tag()
    text, count = IMAGE_REF.subn(lambda m: f"      image: {IMAGE_REPO}:{m.group(1)}-{tag}", workflow.read_text())
    workflow.write_text(text)
    print(f"ci_changes: {count} jobs now name parallax-ci:*-{tag}")


def job_blocks(text):
    """Each job of ci.yml: name -> its lines, from its name to the next."""
    blocks, name = {}, None
    for line in text.split("\njobs:\n", 1)[1].splitlines():
        head = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
        if head:
            name = head.group(1)
            blocks[name] = []
        elif name and line.strip() and not line.lstrip().startswith("#"):
            blocks[name].append(line)
    return blocks


def unlisted_python(blocks, containerfile):
    """The jobs that run python3 in a CI image whose Containerfile does not
    install it, as failures; `containerfile(flavour)` is that file's text.
    A job's `$(python3 scripts/ci_changes.py --tests …)` that finds no
    interpreter expands to nothing, and the run builds every test: slower,
    and nothing says so (#775). So an image does not leave python3 to come
    with another package, or with its base, and names the package itself:
    `python3-pip` is not `python3`."""
    failed = []
    for name, block in blocks.items():
        if name in ("changes", "image") or not any(re.search(r"\bpython3\b", line) for line in block):
            continue
        for flavour, _ in IMAGE_REF.findall("\n".join(block)):
            installed = [line for line in containerfile(flavour).splitlines() if not line.lstrip().startswith("#")]
            if not any(re.search(r"(?<![\w-])python3(?![\w-])", line) for line in installed):
                failed.append(f"ci.yml: job `{name}` runs python3 in the {flavour} image, and "
                              f"{flavour}.Containerfile does not install it")
    return failed


def changed(base):
    """The files the commits since the merge base touch, or None."""
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)

    if git("rev-parse", "--verify", "--quiet", base).returncode != 0:
        remote, _, branch = base.partition("/")
        git("fetch", "--quiet", remote, f"+refs/heads/{branch}:refs/remotes/{remote}/{branch}")
    diff = git("diff", "--name-only", "--no-renames", f"{base}...HEAD")
    if diff.returncode != 0:
        print(f"ci_changes: cannot diff against {base}: {diff.stderr.strip()}", file=sys.stderr)
        return None
    return [line for line in diff.stdout.splitlines() if line]


# --- Rust, read just far enough -------------------------------------------
#
# What the finer rules need from the source is small: the `mod` declarations
# and the attributes on them, the factory's `register("name", …)` calls, and
# where a feature `cfg` sits. A tokenizer that drops comments and keeps
# strings whole is enough for all of it; anything it cannot read raises, and
# a rule that cannot read the source runs what it ran before.

TOKEN = re.compile(r"""
    (?:\s+|//[^\n]*)+
  | (?P<block>/\*)
  | (?P<raw>[bc]?r(?P<hashes>\#*)"(?P<rawbody>[\s\S]*?)"(?P=hashes))
  | (?P<str>[bc]?"(?P<body>(?:[^"\\]|\\.)*)")
  | (?P<other>b?'(?:\\(?:u\{[0-9a-fA-F]{1,6}\}|x[0-9a-fA-F]{2}|.)|[^\\'\n])'
             |'[A-Za-z_][A-Za-z0-9_]*|[0-9][0-9A-Za-z_]*)
  | (?P<ident>(?:r\#)?[A-Za-z_][A-Za-z0-9_]*)
  | (?P<punct>.)
""", re.X | re.S)
FEATURE = re.compile(r'feature\s*=\s*"([^"]+)"')


def rust_tokens(text):
    """(kind, value) tokens, comments and whitespace dropped: "ident",
    "str" (the contents, escapes as written), "punct" (one character) or
    "other" (numbers, characters, lifetimes)."""
    out, i, n = [], 0, len(text)
    while i < n:
        m = TOKEN.match(text, i)
        kind, i = m.lastgroup, m.end()
        if kind is None:
            continue
        if kind == "block":
            # Block comments nest, which no regex here can count.
            depth = 1
            while depth:
                close, opener = text.find("*/", i), text.find("/*", i)
                if close < 0:
                    raise ValueError("an unterminated block comment")
                if 0 <= opener < close:
                    depth, i = depth + 1, opener + 2
                else:
                    depth, i = depth - 1, close + 2
        elif kind == "raw":
            out.append(("str", m.group("rawbody")))
        elif kind == "str":
            out.append(("str", m.group("body")))
        elif kind == "ident":
            out.append(("ident", m.group(0).removeprefix("r#")))
        else:
            out.append((kind, m.group(0)))
    return out


def closing(toks, start):
    """The index of the delimiter that closes the one at `start`."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    opener, depth = toks[start][1], 0
    for i in range(start, len(toks)):
        if toks[i] == ("punct", opener):
            depth += 1
        elif toks[i] == ("punct", pairs[opener]):
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"unbalanced {opener}")


def parse_cfg(toks):
    """A cfg predicate's tokens as a tree: ("all"|"any", [...]), ("not", x),
    ("feature", name) or ("pred", "test" | 'target_os="linux"' | …)."""
    pos = 0

    def predicate():
        nonlocal pos
        kind, name = toks[pos]
        if kind != "ident":
            raise ValueError(f"cfg: a predicate cannot start with {name!r}")
        pos += 1
        if toks[pos:pos + 1] == [("punct", "=")]:
            if toks[pos + 1][0] != "str":
                raise ValueError(f"cfg: {name} = takes a string")
            value = toks[pos + 1][1]
            pos += 2
            return ("feature", value) if name == "feature" else ("pred", f'{name}="{value}"')
        if toks[pos:pos + 1] == [("punct", "(")]:
            pos += 1
            args = []
            while toks[pos] != ("punct", ")"):
                args.append(predicate())
                if toks[pos] == ("punct", ","):
                    pos += 1
            pos += 1
            if name in ("all", "any"):
                return (name, args)
            if name == "not" and len(args) == 1:
                return ("not", args[0])
            raise ValueError(f"cfg: no operator {name}")
        return ("pred", name)

    tree = predicate()
    if pos != len(toks):
        raise ValueError("cfg: tokens after the predicate")
    return tree


def cfg_value(tree, features, test=None):
    """True, False or None — cannot say — by Kleene's rules. `features` is
    the build's feature set (None: unknown); `cfg(test)` is `test`; every
    other predicate (target_*, unix, docsrs, debug_assertions…) is unknown,
    so a gate on one alone is never taken to be false."""
    kind = tree[0]
    if kind == "feature":
        return None if features is None else tree[1] in features
    if kind == "pred":
        return test if tree[1] == "test" else None
    if kind == "not":
        value = cfg_value(tree[1], features, test)
        return None if value is None else not value
    values = [cfg_value(arg, features, test) for arg in tree[1]]
    if kind == "all":
        return False if False in values else (True if all(v is True for v in values) else None)
    return True if True in values else (False if all(v is False for v in values) else None)


def gate_value(conjunctions, features, test=None):
    """A file's gate, a list of the ways it is reached (each a list of
    cfgs): not False if any way can be compiled."""
    values = [cfg_value(("all", list(conj)), features, test) for conj in conjunctions]
    return True if True in values else (False if all(v is False for v in values) else None)


def cfg_text(tree):
    kind = tree[0]
    if kind == "feature":
        return f'feature = "{tree[1]}"'
    if kind == "pred":
        return tree[1]
    if kind == "not":
        return f"not({cfg_text(tree[1])})"
    return f"{kind}({', '.join(cfg_text(arg) for arg in tree[1])})"


def features_in(tree):
    if tree[0] == "feature":
        return {tree[1]}
    if tree[0] in ("all", "any"):
        return set().union(*(features_in(arg) for arg in tree[1])) if tree[1] else set()
    return features_in(tree[1]) if tree[0] == "not" else set()


def negates_a_feature(tree, negated=False):
    if tree[0] == "feature":
        return negated
    if tree[0] in ("all", "any"):
        return any(negates_a_feature(arg, negated) for arg in tree[1])
    return negates_a_feature(tree[1], not negated) if tree[0] == "not" else False


class Scan(NamedTuple):
    mods: list    # (name, cfgs, #[path] or None, the inline modules it sits in as (name, path))
    inner: list   # the file's own #![cfg(...)]
    calls: list   # (element name, cfgs) for each `register("name", …)` / `register_async`
    switches: list  # (features, the cfg, whether it gates a `register` call): where a feature
                    # changes code that builds without it


# What a `cfg_attr` may apply without changing what the code does: lints, docs,
# and derives (a trait impl a build without the feature cannot call).
INERT_ATTRS = frozenset({"allow", "warn", "deny", "forbid", "expect", "doc", "derive"})


def split_top(toks):
    """A delimited list's tokens split at its top-level commas."""
    parts, current, depth = [], [], 0
    for tok in toks:
        if tok[0] == "punct" and tok[1] in "([{":
            depth += 1
        elif tok[0] == "punct" and tok[1] in ")]}":
            depth -= 1
        if tok == ("punct", ",") and depth == 0:
            parts.append(current)
            current = []
        else:
            current.append(tok)
    if current:
        parts.append(current)
    return parts


def scan_rust(text):
    """What the rules read from one file (`Scan`).

    A switch is a feature `cfg` that changes code compiled without that
    feature, or how it compiles. The rule is written the other way round, so
    what it does not know counts as one: a `cfg` is a switch unless it sits
    on an item at a module's top level, where it only adds that item — and
    what a test cannot name, it cannot reach. So everything else is one: a
    `cfg` in a function body, a static's initializer, a struct literal, an
    array, a macro's body, a struct's fields (derives read them), an enum's
    variants (a `match` must), anything in a trait definition (a required
    method its implementors must write) or in an `impl` block (an override
    of a trait's default method, an inherent method that shadows a trait's);
    a `cfg!()`; a `not(feature = …)` anywhere. At the top level too: a
    gated `impl Drop`, a gated inherent `impl` block, a gated glob import,
    any gated item in a module with a glob import (an item shadows what a
    glob brings in), and a `cfg_attr` that applies anything but lints, docs
    or derives. What stays out: a gated trait impl other than `Drop` (with
    no specialization, code built without it cannot call it) and a gated
    name that shadows the prelude's. Code only `cfg(test)` compiles is the
    crate's own unit tests, which every combination runs (`--lib`)."""
    toks = rust_tokens(text)
    mods, inner, calls = [], [], []
    noted = []      # [features, the cfg text, the tree, gates a register call]
    delims = []     # open delimiters: ("(" | "[" | "{", kind, cfgs, name, path)
    stmts = {}      # depth -> cfgs on the item or statement being read there
    pending = []    # outer attributes not yet attached: (tokens, cfg tree or None, item-level)
    header = None   # what the next `{` at this level opens: fn, impl, trait_impl, trait, extern, struct
    header_depth = 0
    scopes = [[False, []]]  # each module open here: [has a glob import, its gated items' cfgs]

    def active():
        return [c for d in delims for c in d[2]] + [c for depth in sorted(stmts) for c in stmts[depth]]

    def test_only(cfgs):
        return cfg_value(("all", cfgs), None, False) is False

    def context():
        return delims[-1][1] if delims else "mod"

    def note(tree):
        noted.append([frozenset(features_in(tree)), cfg_text(tree), tree, False])

    def item_kind(start):
        """The keyword an item starts with, past its qualifiers (`unsafe
        impl`, `extern "C" fn`), and its index. Only `impl` and `use` matter."""
        j = start
        while j < len(toks) and (toks[j][0] == "str" or toks[j][0] == "ident" and toks[j][1] in (
                "unsafe", "safe", "async", "default", "extern", "const")):
            j += 1
        return (toks[j][1] if j < len(toks) and toks[j][0] == "ident" else None), j

    def until(start, stop):
        """The tokens from `start` to the first `stop` punct outside delimiters."""
        depth = 0
        for j in range(start, len(toks)):
            if toks[j][0] == "punct" and toks[j][1] in "([":
                depth += 1
            elif toks[j][0] == "punct" and toks[j][1] in ")]":
                depth -= 1
            elif depth == 0 and toks[j][0] == "punct" and toks[j][1] in stop:
                return toks[start:j]
        return toks[start:]

    def attach(i):
        """Attach the pending attributes to the item or statement at `i`,
        deciding the top-level cfgs by what the item is."""
        nonlocal pending
        trees = [tree for _, tree, _ in pending if tree is not None]
        top = [tree for _, tree, top_level in pending if tree is not None and top_level]
        pending = []
        if top:
            word, j = item_kind(i)
            if word == "impl":
                head = until(j, "{;")
                trait_impl = any(head[k] == ("ident", "for") and head[k + 1:k + 2] != [("punct", "<")]
                                 for k in range(len(head)))
                drop = any(head[k] == ("ident", "Drop") and head[k + 1:k + 2] == [("ident", "for")]
                           for k in range(len(head)))
                if drop or not trait_impl:
                    for tree in top:
                        note(tree)
            elif word == "use" and ("punct", "*") in until(j, ";"):
                for tree in top:
                    note(tree)
            else:
                scopes[-1][1].extend(top)
        return trees

    i = 0
    while i < len(toks):
        kind, value = toks[i]
        if (kind, value) == ("punct", "#"):
            j = i + 1
            bang = toks[j:j + 1] == [("punct", "!")]
            j += bang
            if toks[j:j + 1] == [("punct", "[")]:
                end = closing(toks, j)
                body = toks[j + 1:end]
                tree, top_level = None, False
                if body[:2] == [("ident", "cfg"), ("punct", "(")]:
                    tree = parse_cfg(body[2:-1])
                    if bang and not delims:
                        inner.append(tree)
                    elif not bang and features_in(tree) and not test_only(active() + [tree]):
                        if negates_a_feature(tree) or context() != "mod":
                            note(tree)
                        else:
                            top_level = True
                elif body[:2] == [("ident", "cfg_attr"), ("punct", "(")]:
                    args = split_top(body[2:-1])
                    condition = parse_cfg(args[0]) if args else ("all", [])
                    applied = [a[0][1] for a in args[1:] if a and a[0][0] == "ident"]
                    if "path" in applied:
                        raise ValueError("a cfg_attr(…, path = …): which file the module is depends on a cfg")
                    if features_in(condition) and not test_only(active() + [condition]) \
                            and not set(applied) <= INERT_ATTRS:
                        note(condition)
                if not bang:
                    pending.append((body, tree, top_level))
                i = end + 1
                continue
        if kind == "ident" and value == "pub":
            i += 1
            if toks[i:i + 1] == [("punct", "(")]:
                i = closing(toks, i) + 1
            continue
        if kind == "ident" and value == "mod" and i + 2 < len(toks) and toks[i + 1][0] == "ident" \
                and toks[i + 2] in (("punct", ";"), ("punct", "{")):
            name = toks[i + 1][1]
            cfgs = [tree for _, tree, _ in pending if tree is not None]
            scopes[-1][1].extend(tree for _, tree, top_level in pending if tree is not None and top_level)
            path = next((a[2][1] for a, _, _ in pending if len(a) == 3 and a[0] == ("ident", "path")
                         and a[1] == ("punct", "=") and a[2][0] == "str"), None)
            pending = []
            if toks[i + 2] == ("punct", ";"):
                parents = [(d[3], d[4]) for d in delims if d[1] == "mod"]
                mods.append((name, active() + cfgs, path, parents))
            else:
                delims.append(("{", "mod", cfgs, name, path))
                scopes.append([False, []])
            i += 3
            continue
        if pending:
            stmts[len(delims)] = stmts.get(len(delims), []) + attach(i)
        if kind == "ident" and value == "use" and context() == "mod" and ("punct", "*") in until(i, ";") \
                and not test_only(active()):
            scopes[-1][0] = True
        if kind == "punct" and value in "([{":
            body_kind = "other"
            if value == "{":
                body_kind = header or "other"
                header = None
            delims.append((value, body_kind, [], None, None))
        elif kind == "punct" and value in ")]}":
            while delims:
                opener = delims.pop()
                if opener[1] == "mod":
                    glob, items = scopes.pop()
                    if glob:
                        for tree in items:
                            note(tree)
                if {"(": ")", "[": "]", "{": "}"}[opener[0]] == value:
                    break
            # What was opened inside is over; a `}` also ends the item or
            # statement it closes (`fn f() { … }`), a `)` does not (`fn f()`).
            for depth in [d for d in stmts if d > len(delims) or (d == len(delims) and value == "}")]:
                del stmts[depth]
        elif (kind, value) == ("punct", ";"):
            stmts.pop(len(delims), None)
            # Not the `;` of `-> [u8; 4]`: only one at statement level ends
            # a signature that has no body.
            if not delims or delims[-1][0] == "{":
                header = None
        elif kind == "ident" and value == "fn" and i + 1 < len(toks) and toks[i + 1][0] == "ident":
            header = "fn"
        elif kind == "ident" and value == "impl" and header is None:
            header, header_depth = "impl", len(delims)
        elif kind == "ident" and value == "for" and header == "impl" and len(delims) == header_depth \
                and toks[i + 1:i + 2] != [("punct", "<")]:
            header = "trait_impl"
        elif kind == "ident" and value == "trait" and header is None and toks[i + 1:i + 2] \
                and toks[i + 1][0] == "ident":
            header = "trait"
        elif kind == "ident" and value in ("struct", "enum", "union") and header is None \
                and toks[i + 1:i + 2] and toks[i + 1][0] == "ident":
            header = "struct"
        elif kind == "ident" and value == "extern" and header is None and (
                toks[i + 1:i + 2] == [("punct", "{")]
                or (toks[i + 1:i + 2] and toks[i + 1][0] == "str" and toks[i + 2:i + 3] == [("punct", "{")])):
            header = "extern"
        elif kind == "ident" and value in ("register", "register_async") and toks[i + 1:i + 2] == [("punct", "(")]:
            # `f.register("name", …)`, or a registrar's `codec::register(f)`,
            # whose names `registrations()` reads in its own file.
            cfgs = active()
            if i + 2 < len(toks) and toks[i + 2][0] == "str":
                calls.append((toks[i + 2][1], cfgs))
            for entry in noted:
                if any(entry[2] is c for c in cfgs):
                    entry[3] = True
        elif kind == "ident" and value == "cfg" and toks[i + 1:i + 3] == [("punct", "!"), ("punct", "(")]:
            end = closing(toks, i + 2)
            tree = parse_cfg(toks[i + 3:end])
            if features_in(tree) and not test_only(active() + [tree]):
                note(tree)
            i = end + 1
            continue
        i += 1
    glob, items = scopes[0]
    if glob:
        for tree in items:
            note(tree)
    return Scan(mods, inner, calls, [(features, text, registers) for features, text, _, registers in noted])


@functools.lru_cache(maxsize=None)
def source(path):
    return (ROOT / path).read_text(errors="replace")


def negated_features(path):
    """The features this file's code negates anywhere: each `feature = "…"`
    inside a `not(…)`, in a cfg, a `cfg!` or a `cfg_attr` alike."""
    toks = rust_tokens(source(path))
    found = set()
    for i, token in enumerate(toks):
        if token == ("ident", "not") and toks[i + 1:i + 2] == [("punct", "(")]:
            inside = toks[i + 2:closing(toks, i + 1)]
            for k in range(len(inside) - 2):
                if (inside[k] == ("ident", "feature") and inside[k + 1] == ("punct", "=")
                        and inside[k + 2][0] == "str"):
                    found.add(inside[k + 2][1])
    return found


@functools.lru_cache(maxsize=None)
def scan_file(path):
    return scan_rust(source(path))


# A file that declares no file module and has no `#![cfg]` adds nothing to
# a walk: most files, which a walk then need not tokenize. A match in a
# comment or a string only costs a full scan.
DECLARES = re.compile(r"\bmod\s+(?:r#)?[A-Za-z_][A-Za-z0-9_]*\s*;|#!\s*\[\s*cfg\b")


def module_scan(path):
    return scan_file(path) if DECLARES.search(source(path)) else Scan([], [], [], [])


def walk(root_file, base=()):
    """Every file a crate root reaches through `mod` declarations: path ->
    the ways it is reached, each the list of cfgs on the way (the module
    declarations' `#[cfg]`s and each file's `#![cfg]`). Raises on a `mod`
    with no file."""
    gates = {}
    todo = [(root_file, list(base), True)]
    while todo:
        path, cfgs, mod_rs = todo.pop()
        scan = module_scan(path)
        cfgs = cfgs + scan.inner
        gates.setdefault(path, []).append(cfgs)
        here = pathlib.PurePosixPath(path).parent
        # A crate root's or a mod.rs's modules are beside it; foo.rs's are in foo/.
        directory = here if mod_rs else here / pathlib.PurePosixPath(path).stem
        for name, declared, attr_path, parents in scan.mods:
            if attr_path and not parents:
                # `#[path]` outside an inline module is relative to the file's
                # own directory, and the file it names owns its directory.
                candidates = [(here / attr_path, True)]
            else:
                base_dir = directory.joinpath(*[p or n for n, p in parents])
                candidates = [(base_dir / attr_path, True)] if attr_path else [
                    (base_dir / f"{name}.rs", False), (base_dir / name / "mod.rs", True)]
            for candidate, owns in candidates:
                if (ROOT / candidate).is_file():
                    todo.append((candidate.as_posix(), cfgs + declared, owns))
                    break
            else:
                raise ValueError(f"{path}: `mod {name};` names no file")
    return gates


# --- The manifest ---------------------------------------------------------

@functools.lru_cache(maxsize=None)
def manifest(directory="."):
    return tomllib.loads((ROOT / directory / "Cargo.toml").read_text())


@functools.lru_cache(maxsize=None)
def feature_table(directory="."):
    """[features], plus the implicit feature of each optional dependency
    no `dep:` names."""
    m = manifest(directory)
    table = {name: list(entries) for name, entries in m.get("features", {}).items()}
    named = {e[4:] for entries in table.values() for e in entries if e.startswith("dep:")}
    for section in ("dependencies", "build-dependencies"):
        for name, spec in m.get(section, {}).items():
            if isinstance(spec, dict) and spec.get("optional") and name not in named:
                table.setdefault(name, [])
    return table


def closure(features, directory="."):
    """Every feature `features` turns on: a plain name that is a feature,
    and `name/feat` where `name` is one (`name?/feat` does not turn `name`
    on; `dep:x` and another crate's features are not ours). Raises on a
    name that is not a feature."""
    table = feature_table(directory)
    out, todo = set(), [f for f in features if f]
    while todo:
        feature = todo.pop()
        if feature in out:
            continue
        if feature not in table:
            raise ValueError(f"{directory}/Cargo.toml has no feature {feature!r}")
        out.add(feature)
        for entry in table[feature]:
            name, slash, _ = entry.partition("/")
            if entry.startswith("dep:") or name.endswith("?"):
                continue
            if name in table:
                todo.append(name)
    return frozenset(out)


def split_features(value):
    return [f for f in re.split(r"[\s,]+", value.strip()) if f]


class Target(NamedTuple):
    kind: str          # "test", "example", "bench" or "bin"
    name: str
    path: str
    required: frozenset


@functools.lru_cache(maxsize=None)
def root_targets():
    """The root crate's targets as cargo finds them: the [[test]]/[[example]]/
    [[bench]]/[[bin]] entries, and the files auto-discovery adds."""
    m = manifest()
    out = []
    for kind, directory in [("test", "tests"), ("example", "examples"), ("bench", "benches"), ("bin", "src/bin")]:
        listed = {}
        for entry in m.get(kind, []):
            name = entry["name"]
            path = entry.get("path") or next(
                (p for p in (f"{directory}/{name}.rs", f"{directory}/{name}/main.rs") if (ROOT / p).is_file()),
                f"{directory}/{name}.rs")
            listed[name] = Target(kind, name, path, frozenset(entry.get("required-features", [])))
        if m["package"].get(f"auto{kind}s" if kind != "bench" else "autobenches", True):
            found = sorted((ROOT / directory).glob("*.rs")) + sorted((ROOT / directory).glob("*/main.rs"))
            paths = {t.path for t in listed.values()}
            for file in found:
                relative = file.relative_to(ROOT).as_posix()
                name = file.stem if file.name != "main.rs" else file.parent.name
                if name not in listed and relative not in paths:
                    listed[name] = Target(kind, name, relative, frozenset())
        if kind == "bin" and m["package"].get("autobins", True) and (ROOT / "src/main.rs").is_file():
            listed.setdefault(m["package"]["name"], Target(kind, m["package"]["name"], "src/main.rs", frozenset()))
        out.extend(listed[name] for name in sorted(listed))
    return tuple(out)


def workspace_packages():
    """Package name -> its directory, for every workspace member."""
    members = manifest()["workspace"]["members"]
    return {manifest(d)["package"]["name"]: d for d in members}


def root_features_through(directory, enabled, with_dev, seen=()):
    """The root crate's features a build of the workspace member in
    `directory` turns on, with its own features `enabled` (default included
    unless the caller says otherwise): None if it does not depend on the
    root crate. Follows path dependencies through the workspace."""
    m = manifest(directory)
    table = feature_table(directory)
    on = set()
    todo = list(enabled)
    while todo:
        feature = todo.pop()
        if feature in on or feature not in table:
            continue
        on.add(feature)
        todo.extend(e for e in table[feature] if e in table)
    sections = ["dependencies", "build-dependencies"] + (["dev-dependencies"] if with_dev else [])
    reached, found = False, set()
    for section in sections:
        for key, spec in m.get(section, {}).items():
            if not isinstance(spec, dict) or "path" not in spec:
                continue
            target = (pathlib.PurePosixPath(directory) / spec["path"]).as_posix()
            target = pathlib.Path(ROOT / target).resolve().relative_to(ROOT).as_posix() or "."
            if spec.get("optional") and key not in on and f"dep:{key}" not in {e for f in on for e in table[f]}:
                continue
            wanted = set(spec.get("features", []))
            for feature in on:
                for entry in table[feature]:
                    name, slash, sub = entry.partition("/")
                    if slash and name.rstrip("?") == key:
                        wanted.add(sub)
            if spec.get("default-features", True):
                wanted.add("default")
            if target == ".":
                reached, found = True, found | wanted
            elif target not in seen:
                sub = root_features_through(target, wanted, False, seen + (directory,))
                if sub is not None:
                    reached, found = True, found | sub
    return found if reached else None


# --- The workflow's builds --------------------------------------------------
#
# What each job compiles, read from ci.yml's own cargo lines: the feature
# combinations the gate test and the test rules use cannot drift from the
# jobs. A line the parser cannot read is an error: the self-test fails on it,
# and the rules that need it run what they did before.

class Combo(NamedTuple):
    job: str
    features: frozenset   # the root crate's, closed over Cargo.toml
    kind: str             # "test" (nextest/test), "doc" (test --doc), "targets" (--all-targets), "lib"
    selected: bool        # runs only `--tests`' selection
    dependent: bool       # builds the root crate as another member's dependency
    line: str
    filter: object = None  # the selection's `--filter`: nextest's `-E`, which it narrows by

    def test_cfg(self):
        """`cfg(test)` as this build sees the root crate's source: both ways
        when it builds the crate's own tests, never when it documents it or
        another crate depends on it."""
        return None if not self.dependent and self.kind in ("test", "targets") else False

    def compiles(self, gates):
        return gate_value(gates, self.features, self.test_cfg()) is not False


VALUED = {"--target", "--profile", "-j", "--jobs", "--color", "--message-format", "--config", "-Z",
          "--target-dir", "--out-dir", "--partition", "--run-ignored", "--test-threads"}
FILTERS = {"-E", "--filterset", "--filter-expr"}
BUILDS = {"build", "check", "clippy", "doc", "test", "nextest", "run", "rustc"}
# The variable each job sets from `changes`: `--tests` selects only when it
# says `true` (`selects_tests`), and builds every test otherwise.
SELECT_ENV = "CI_SELECT_TESTS"
SELECT_VALUE = "${{ needs.changes.outputs.select_tests }}"


def workflow_env(text):
    """The workflow's top-level `env:`."""
    block = re.search(r"^env:\n((?:(?:  .*|\s*#.*|\s*)\n)*)", text, re.M)
    return {k: v.strip().strip('"') for k, v in re.findall(r"^  ([A-Za-z_][A-Za-z0-9_]*): (.*)$",
                                                          block.group(1) if block else "", re.M)}


def scalar(value):
    """A YAML flow scalar's value: quotes taken off as YAML takes them."""
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == "'":
        return value[1:-1].replace("''", "'")
    if len(value) >= 2 and value[0] == value[-1] == '"':
        try:
            return json.loads(value)
        except ValueError:
            return value[1:-1]
    return value


def fold(text):
    """A folded (`>`) block's value: lines joined by a space, but around a
    more-indented one, which YAML keeps on its own line."""
    out = ""
    previous = None
    for line in text.split("\n"):
        indented = line[:1] in (" ", "\t")
        if previous is None:
            out = line
        elif indented or previous:
            out += "\n" + line
        else:
            out += " " + line
        previous = indented
    return out


def job_commands(lines):
    """(env, [(shell script, working directory or None)]) of one job: its
    `env:` maps (job and step), each step's `run:` value — a literal or
    folded block, or a plain or quoted scalar — and the step's (or the
    job's default) `working-directory`."""
    env, steps, i = {}, [], 0
    job_dir, column, in_steps = None, None, False
    current = None   # [script, directory] of the step being read
    while i < len(lines):
        line = lines[i]
        if re.match(r"^\s*steps:\s*$", line):
            in_steps = True
            i += 1
            continue
        item = re.match(r"^(\s*)- ", line)
        if in_steps and item and (column is None or len(item.group(1)) == column):
            column = len(item.group(1))
            current = [None, None]
            steps.append(current)
        run = re.match(r"^(\s*)(- )?run:\s*(.*)$", line)
        envs = re.match(r"^(\s*)(- )?env:\s*$", line)
        directory = re.match(r"^\s*(- )?working-directory:\s*(.*)$", line)
        if run:
            column_run = len(run.group(1)) + (2 if run.group(2) else 0)
            if re.fullmatch(r"[|>][+-]?[0-9]?[+-]?", run.group(3)):
                body, i = [], i + 1
                while i < len(lines) and len(lines[i]) - len(lines[i].lstrip()) > column_run:
                    body.append(lines[i])
                    i += 1
                script = textwrap.dedent("\n".join(body))
                if current is not None:
                    current[0] = fold(script) if run.group(3).startswith(">") else script
                continue
            if current is not None:
                current[0] = scalar(run.group(3))
        elif envs:
            column_env, i = len(envs.group(1)) + (2 if envs.group(2) else 0), i + 1
            while i < len(lines) and len(lines[i]) - len(lines[i].lstrip()) > column_env:
                entry = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$", lines[i])
                if entry:
                    env[entry.group(1)] = scalar(entry.group(2))
                i += 1
            continue
        elif directory:
            if current is None:
                job_dir = scalar(directory.group(2))
            else:
                current[1] = scalar(directory.group(2))
        i += 1
    return env, [(script, directory or job_dir) for script, directory in steps if script is not None]


def expand(value, env):
    def lookup(m):
        if m.group(1) not in env:
            raise ValueError(f"${m.group(1)} is set by no `env:` this script reads")
        return env[m.group(1)]
    return re.sub(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", lookup, value)


SELECTION = re.compile(r'^python3 scripts/ci_changes\.py --tests (?:"([^"]*)"|(\S+))'
                       r'(?: --filter (?:"([^"]*)"|(\S+)))?$')


def cargo_combo(job, words, env, substitutions, line, quoted=frozenset()):
    """The Combo one cargo command builds, and its selection (features,
    filter) or None, or (None, None) if it builds no part of the root crate
    (fmt, deny, tree, another crate). Raises on what it cannot read."""
    if words and words[0].startswith("+"):
        words = words[1:]
    if not words or words[0] not in BUILDS:
        return None, None
    sub, rest = words[0], words[1:]
    if sub == "nextest":
        if rest[:1] != ["run"]:
            return None, None
        rest = rest[1:]
    features, named, all_targets, doc, all_features, selection = [], [], False, False, False, None
    no_default, nextest_filter = False, None
    it = iter(rest)
    for word in it:
        if word in ("--features", "-F"):
            features += split_features(expand(next(it), env))
        elif word.startswith("--features="):
            features += split_features(expand(word.split("=", 1)[1], env))
        elif word in ("-p", "--package"):
            named.append(next(it))
        elif word.startswith("--package="):
            named.append(word.split("=", 1)[1])
        elif word in ("--all-targets", "--tests"):
            all_targets = True
        elif word == "--doc":
            doc = True
        elif word == "--all-features":
            all_features = True
        elif word == "--":
            break
        elif word in FILTERS:
            nextest_filter = expand(next(it), env)
        elif word in VALUED:
            next(it)
        elif word in substitutions:
            m = SELECTION.match(substitutions[word])
            if not m:
                raise ValueError(f"a $(...) this script cannot read: {substitutions[word]}")
            if word in quoted:
                raise ValueError("a quoted $(… --tests …) reaches cargo as one argument: leave it unquoted")
            chosen = m.group(1) if m.group(1) is not None else m.group(2)
            narrowed = m.group(3) if m.group(3) is not None else m.group(4)
            selection = (split_features(expand(chosen, env)),
                         None if narrowed is None else expand(narrowed, env))
        elif word == "--no-default-features":
            no_default = True
        elif word in ("--workspace", "--all", "--manifest-path", "--lib", "--bins", "--bin", "--test",
                      "--examples", "--example", "--benches", "--bench") or word.startswith("--manifest-path="):
            raise ValueError(f"`{word}`: teach scripts/ci_changes.py what it builds (a test run "
                             "selects its targets with `--tests`)")
        elif "$" in word:
            raise ValueError(f"an argument this script cannot expand: {word}")
    if selection is not None and selection[1] is not None and selection[1] != nextest_filter:
        raise ValueError(f"the selection narrows by `{selection[1]}`, nextest filters by `{nextest_filter}`: "
                         "pass --filter the line's own -E")
    kind = {"test": "doc" if doc else "test", "nextest": "test"}.get(sub) or (
        "targets" if all_targets and sub in ("check", "clippy") else "lib")
    packages = workspace_packages()
    root = manifest()["package"]["name"]
    if len(named) > 1:
        raise ValueError("several -p in one line: teach scripts/ci_changes.py to unify them")
    defaults = [] if no_default else ["default"]
    if not named or named[0] == root:
        wanted = list(feature_table()) if all_features else features + defaults
        on = closure(f for f in wanted if f != "default" or "default" in feature_table())
        return Combo(job, on - {"default"}, kind, selection is not None, False, line,
                     None if selection is None else selection[1]), selection
    if named[0] not in packages:
        raise ValueError(f"-p {named[0]}: not a workspace member")
    through = root_features_through(packages[named[0]], set(features + defaults), kind in ("test", "targets"))
    if through is None:
        return None, None
    on = closure(f for f in through if f != "default" or "default" in feature_table())
    return Combo(job, on - {"default"}, kind, False, True, line), None


def shell_commands(script):
    """A shell script's simple commands: split at newlines, `;`, `&&`,
    `||` and `|` outside quotes (an `-E` filter holds a `|`)."""
    commands, current, quote, i = [], [], None, 0
    while i < len(script):
        c = script[i]
        if quote:
            quote = None if c == quote else quote
        elif c in "'\"":
            quote = c
        elif c == "\\" and script[i + 1:i + 2] == "\n":
            current.append(" ")
            i += 2
            continue
        elif c in "\n;|&":
            if c == "&" and script[i + 1:i + 2] != "&":
                current.append(c)
                i += 1
                continue
            commands.append("".join(current))
            current = []
            i += 2 if script[i:i + 2] in ("&&", "||") else 1
            continue
        current.append(c)
        i += 1
    commands.append("".join(current))
    return [c for c in commands if c.strip()]


def read_job(name, lines, top):
    """(combos, [(line, selection or None, line features, filter)], errors)
    for one job of ci.yml: what each of its cargo lines builds."""
    combos, selections, errors = [], [], []
    own, steps = job_commands(lines)
    env = {**top, **own}
    for script, directory in steps:
        substitutions = {}

        def hold(m):
            key = f"__subst{len(substitutions)}__"
            substitutions[key] = m.group(1).strip()
            return key
        script = re.sub(r"\$\(([^()]*)\)", hold, script)
        for command in shell_commands(script):
            if not re.search(r"(^|\s|[\"'])cargo(\s|$)", command.split("#", 1)[0]):
                continue
            try:
                words = shlex.split(command, comments=True)
            except ValueError as error:
                errors.append(f"{name}: cannot split `{command.strip()}`: {error}")
                continue
            while words and (words[0] in ("!", "then", "do", "else", "time", "exec")
                             or re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0])):
                words = words[1:]
            written = re.sub(r"__subst\d+__", lambda m: f"$({substitutions[m.group(0)]})", command.strip())
            if not words or words[0] != "cargo":
                if any(w == "cargo" or w.startswith("cargo ") for w in words):
                    errors.append(f"{name}: `{written}`: cargo behind `{words[0]}`: call it directly, or "
                                  "teach scripts/ci_changes.py the wrapper")
                continue
            if directory not in (None, "", ".", "./"):
                errors.append(f"{name}: `{written}`: cargo under working-directory {directory}: teach "
                              "scripts/ci_changes.py what it builds there")
                continue
            quoted = frozenset(re.findall(r"__subst\d+__", "".join(re.findall(r'"[^"]*"', command))))
            try:
                combo, selection = cargo_combo(name, words[1:], env, substitutions, written, quoted)
            except (ValueError, StopIteration, KeyError) as error:
                errors.append(f"{name}: `{written}`: {error or 'an option without its value'}")
                continue
            if combo:
                combos.append(combo)
                if combo.kind == "test" and not combo.dependent:
                    selections.append((combo.line, None if selection is None else closure(selection[0]),
                                       combo.features, combo.filter))
    return combos, selections, errors


@functools.lru_cache(maxsize=None)
def ci_combos():
    """(job -> [Combo], [(job, line, selection features, line features,
    filter)], errors) for every job this script gates."""
    text = (ROOT / ".forgejo/workflows/ci.yml").read_text()
    top = workflow_env(text)
    combos, selections, errors = {}, [], []
    for job, lines in job_blocks(text).items():
        name = job.replace("-", "_")
        if name not in JOBS:
            continue
        built, selected, failed = read_job(name, lines, top)
        if built:
            combos[name] = built
        selections += [(name, *entry) for entry in selected]
        errors += failed
    return combos, selections, errors


# --- What the engine compiles where -----------------------------------------

@functools.lru_cache(maxsize=None)
def engine_gates():
    """src file -> the ways it is reached (`walk`), from src/lib.rs and each
    binary, which is gated by its `required-features`."""
    gates = walk("src/lib.rs")
    for target in root_targets():
        if target.kind == "bin":
            for path, ways in walk(target.path, [("feature", f) for f in sorted(target.required)]).items():
                gates.setdefault(path, []).extend(ways)
    return gates


def gate_text(conjunctions):
    ways = []
    for conj in conjunctions:
        parts = [cfg_text(c) for c in conj]
        ways.append(" & ".join(parts) if parts else "always")
    text = " | ".join(ways)
    return text if len(text) <= 90 else text[:87] + "…"


@functools.lru_cache(maxsize=None)
def registrations():
    """(element name, its gate) for each name the pipeline factory registers
    behind a cfg: a parse of that name, or a list of the factory's names,
    changes with the gate's features."""
    gates = engine_gates()
    out = []
    for path in sorted(p for p in gates if p.startswith("src/pipeline/factory/")):
        for name, cfgs in scan_file(path).calls:
            ways = [conj + cfgs for conj in gates[path]]
            if any(features_in(c) for way in ways for c in way):
                out.append((name, ways))
    return tuple(out)


# Features that change what code with no cfg of its own does, so a test that
# never names the feature still changes with it. Each is (feature, a pattern
# over a target's source — the target and what it includes — that matches the
# tests reaching that code, why). Found by reading the code, and held to it by
# the self-test's `FEATURE_SWITCHES` check: a new switch fails it until it is
# covered here or said to need nothing. Patterns, not file lists, so a new
# test that reaches the code is picked up with no edit here.
TEST_RULES = [
    # The SIMD arm of every conversion `VideoConvert` does (the `yuv` crate,
    # parallax-media/src/converters/colorspace.rs), the scalar arm's twin.
    # The engine reaches it through `VideoConvertElement` — by type, by the
    # factory name `videoconvert`, or inserted by negotiation (a
    # `ConverterPolicy` that allows it, `prepare_with_auto_converters`) — and
    # through `parallax::converters` directly. `ScaleEngine` has one arm.
    ("simd-colorspace",
     re.compile(r"VideoConvert|videoconvert|converters::|Converter(?:Policy|Registry)|auto_converters"),
     "reaches VideoConvert, whose arm the feature picks"),
    # `gpu::vaapi_available()` and `vulkan_video_available()` answer false
    # without their feature, whatever the machine has.
    ("vaapi", re.compile(r"\bvaapi_available\b"), "asks gpu::vaapi_available()"),
    ("vulkan-video", re.compile(r"\bvulkan_video_available\b"), "asks gpu::vulkan_video_available()"),
]
# A test that lists the factory's elements, rather than naming one, changes
# with every feature that registers one.
LISTING = re.compile(r"\blist_elements\b|\bunavailable_elements\b|--list-elements")

# Every switch (`scan_rust`) in code a default build compiles — the engine,
# parallax-media and parallax-core — and what covers it: path -> {root
# feature: (how many places switch on it, why)}. The self-test reads the
# switches from the source and fails on one this does not list, on a count
# that moved, and on an entry no switch is left for: a feature that starts
# changing code feature-free tests run must get a `TEST_RULES` pattern, or a
# reason here that it needs none. Two things rest on each reason: a test that
# does not name the feature runs the same with it — so a run with it need
# not select the test — and compiles the same — so a change to the test need
# not run the jobs with it (`target_jobs`). A count of None takes any number,
# for a file a TEST_RULES pattern reaches whole.
FEATURE_SWITCHES = {
    # The SIMD arm of every conversion: `VideoConvert` reaches the module
    # whole, so a new arm needs no edit here.
    "parallax-media/src/converters/colorspace.rs": {"simd-colorspace": (None, "TEST_RULES")},
    # `vaapi_available()` and `vulkan_video_available()`, a pair each; the
    # rest are the gated modules and re-exports, switches only because the
    # file glob-imports `traits::*`, which has no name they could shadow.
    "src/gpu/mod.rs": {"vaapi": (4, "TEST_RULES"), "vulkan-video": (4, "TEST_RULES")},
    # The variant itself, and arms that match only it: what every build
    # has does what it did, and the enum is pub(crate), so no test matches it.
    "src/gpu/traits.rs": {"vulkan-video": (3, "the variant the feature adds, and the arms that match it")},
    # `impl StreamReport`, a type only the same cfg declares.
    "src/elements/demux/mod.rs": {
        "mkv-demux": (1, "an impl of a type only the same cfg declares"),
        "mp4-demux": (1, "an impl of a type only the same cfg declares"),
    },
    # `Queue2RangesHandle::from_shared`, pub(crate): no test can call it, and
    # no trait has a method of that name for it to shadow.
    "src/elements/flow/queue2.rs": {"http": (1, "a pub(crate) constructor no trait names")},
    # `FrameMeta::{to_cbor, from_cbor}` (core's `cbor`, which `zenoh` turns
    # on): inherent methods no trait declares, so nothing resolves elsewhere
    # without them.
    "parallax-core/src/wire/frame_meta.rs": {"zenoh": (2, "inherent methods no trait declares")},
}
# The factory registers elements per feature: `registrations()` covers a
# switch there that gates a `register` call. Any other switch in its files
# (a cfg in an ungated constructor) needs an entry like any file's.
FACTORY = "src/pipeline/factory/"


# Root features that turn on a feature of a third-party crate the build
# always compiles. Cargo unifies it into every build that has the root
# feature, so ungated engine code that calls the crate can act differently
# with no cfg for `feature_switches` to see (review 1115). Each needs a
# TEST_RULES pattern or a reason, as a cfg switch does. A crate that is an
# optional dependency needs neither: code that uses it compiles only under
# a cfg on a feature that turns it on, and a path to that code from a
# default build is a switch `feature_switches` counts.
DEPENDENCY_SWITCHES = {}


def dependency_switches(m=None):
    """root feature -> {the always-compiled third-party crates whose features
    it turns on} for a manifest (the root's by default)."""
    m = manifest() if m is None else m
    members = set()
    for name, spec in m.get("dependencies", {}).items():
        if isinstance(spec, dict) and "path" in spec:
            members.add(name)
    tables = [m.get("dependencies", {})] + [t.get("dependencies", {}) for t in m.get("target", {}).values()]
    always = {name for table in tables for name, spec in table.items()
              if not (isinstance(spec, dict) and spec.get("optional")) and name not in members}
    found = {}
    for feature, entries in m.get("features", {}).items():
        for entry in entries:
            if "/" not in entry or entry.startswith("dep:"):
                continue
            crate = entry.split("/", 1)[0].rstrip("?")
            if crate in always:
                found.setdefault(feature, set()).add(crate)
    return found


@functools.lru_cache(maxsize=None)
def member_features(directory):
    """For a workspace member the root crate depends on: (its features every
    root build with tests turns on — the dependency's own `features`, its
    default, and the dev-dependency's — and root feature -> the member's
    features that root feature names directly, closed over the member's
    table)."""
    root = manifest()
    keys = set()
    always = set()
    for section in ("dependencies", "dev-dependencies"):
        for key, spec in root.get(section, {}).items():
            if not isinstance(spec, dict) or "path" not in spec:
                continue
            if pathlib.Path(ROOT / spec["path"]).resolve() != (ROOT / directory).resolve():
                continue
            keys.add(key)
            if not spec.get("optional"):
                always |= set(spec.get("features", []))
                if spec.get("default-features", True) and "default" in feature_table(directory):
                    always.add("default")
    if not keys:
        raise ValueError(f"the root crate does not depend on {directory}")
    per = {}
    for feature, entries in feature_table().items():
        named = {sub for entry in entries for name, slash, sub in [entry.partition("/")]
                 if slash and name.rstrip("?") in keys}
        if named:
            per[feature] = closure(named, directory)
    return closure(always, directory), per


def root_features_for(directory, feature):
    """The root features that turn on the member's `feature`: none when
    every root test build has it on, or none does — either way it is the
    same in every build."""
    always, per = member_features(directory)
    if feature in always:
        return set()
    return {root for root, on in per.items() if feature in on}


def feature_switches():
    """path -> {root feature: [the cfg of each place]} for every switch (`scan_rust`) in a
    file a default build of the engine, parallax-media or parallax-core
    compiles outside its own tests, but the factory's `register` gates. A
    switch in parallax-media or parallax-core is on that crate's feature, and
    is listed under the root features that turn it on (media's `mp4` is
    `mp4-demux`, core's `cbor` is `zenoh`), which are what a test run's
    features are; one the root turns on in every build (`test-util`, from
    its dev-dependencies) or in none switches nothing a test run can see."""
    found = {}
    for directory, gates in ((".", engine_gates()), ("parallax-media", walk("parallax-media/src/lib.rs")),
                             ("parallax-core", walk("parallax-core/src/lib.rs"))):
        for path, ways in sorted(gates.items()):
            if gate_value(ways, frozenset(), False) is False:
                continue
            for features, text, registers in scan_file(path).switches:
                if registers and path.startswith(FACTORY):
                    continue
                for feature in sorted(features):
                    for name in ([feature] if directory == "." else sorted(root_features_for(directory, feature))):
                        found.setdefault(path, {}).setdefault(name, []).append(text)
    return found


@functools.lru_cache(maxsize=None)
def target_sources():
    """(name, kind) -> (Target, the files it is made of, their text, the
    features it names or requires, the words in that text)."""
    out = {}
    for target in root_targets():
        files = sorted(walk(target.path))
        text = "\n".join(source(f) for f in files)
        words = frozenset(re.findall(r"[A-Za-z0-9_-]+", text))
        mentions = set(FEATURE.findall(text)) | target.required
        out[target.name, target.kind] = (target, files, text, frozenset(mentions), words)
    return out


@functools.lru_cache(maxsize=None)
def filter_pieces(expression):
    """What a test's name must contain to match a nextest filterset, as the
    alternatives of a disjunction, each the pieces a name holds in order:
    `test(libcamera) | test(/device::monitor/)` is [["libcamera"], ["device",
    "monitor"]]. None when the expression is anything but `test(…)` matchers
    joined by `|` or `or`, each a word, `=word` or a /regex/ of words, `::`
    and `|`: then it narrows nothing."""
    matchers, rest = [], expression.strip()
    while True:
        m = re.match(r"test\(([^()]*)\)\s*", rest)
        if not m:
            return None
        matchers.append(m.group(1).strip())
        rest = rest[m.end():]
        if not rest:
            break
        m = re.match(r"(?:\||or\b)\s*", rest)
        if not m:
            return None
        rest = rest[m.end():]
    alternatives = []
    for matcher in matchers:
        if len(matcher) > 1 and matcher[0] == matcher[-1] == "/":
            literals = matcher[1:-1].split("|")
        else:
            literals = [matcher.removeprefix("=").removeprefix("~")]
        for literal in literals:
            if not re.fullmatch(r"[A-Za-z0-9_]+(?:::[A-Za-z0-9_]+)*", literal):
                return None
            alternatives.append(literal.split("::"))
    return tuple(tuple(pieces) for pieces in alternatives)


def why_selected(key, features, narrowing=None):
    """Why the test run of a combination with `features` (a closure) must
    run this test target, or None: it can be built there, the build differs
    from the default one in a way the test can see, and — when the run
    filters by name (`narrowing`, its `-E`) — it holds a name the filter can
    match. A test's name is made of its source's identifiers, so a target
    whose source lacks a piece of every alternative has no test to run."""
    target, files, text, mentions, words = target_sources()[key]
    if not target.required <= features:
        return None
    pieces = None if narrowing is None else filter_pieces(narrowing)
    if pieces is not None and not names_may_match(text, pieces):
        return None
    named = mentions & features
    if named:
        return "names " + ", ".join(sorted(named))
    for feature, pattern, why in TEST_RULES:
        if feature in features and pattern.search(text):
            return f"{why} ({feature})"
    available = registered_under(features)
    # In a string literal, where a pipeline string names an element: a
    # comment that names one is not a parse. Most tests name none anywhere,
    # and are not tokenized.
    named = words & available and words & available & set().union(*(literal_words(f) for f in files))
    if named:
        return "parses " + ", ".join(sorted(named))
    if available and LISTING.search(text):
        return "lists the factory's elements"
    return None


# What makes a test name the source does not spell out: identifiers pasted
# together, or a macro that writes the tests (review 1115).
GENERATED_NAMES = re.compile(r"\bpaste!|\bconcat_idents!|#\[\s*(?:rstest|test_case|test_matrix|"
                             r"test_casing|parameterized)\b|\bmacro_rules!")


def names_may_match(text, pieces):
    """Whether a target with this source can hold a test name a filter with
    these pieces matches. nextest's `test()` reads the whole path inside the
    binary, modules included, and every piece of it is an identifier the
    source writes, unless a macro makes names: then any can."""
    if GENERATED_NAMES.search(text):
        return True
    return any(all(piece in text for piece in alternative) for alternative in pieces)


@functools.lru_cache(maxsize=None)
def literal_words(path):
    return frozenset(word for kind, value in rust_tokens(source(path)) if kind == "str"
                     for word in re.findall(r"[A-Za-z0-9_-]+", value))


@functools.lru_cache(maxsize=None)
def registered_under(features):
    """The gated element names a build with `features` registers."""
    return frozenset(name for name, ways in registrations() if gate_value(ways, features, False) is not False)


def select_tests(features, narrowing=None):
    """[(test target name, why)] for a combination's closed feature set (and
    its run's name filter)."""
    return [(key[0], why) for key in sorted(target_sources()) if key[1] == "test"
            for why in [why_selected(key, features, narrowing)] if why]


def selection_args(features, narrowing=None):
    return ["--lib", "--bins"] + [arg for name, _ in select_tests(features, narrowing) for arg in ("--test", name)]


def buildable(features):
    """How many integration tests a build with `features` can compile: those
    whose `required-features` it has."""
    return sum(1 for t in root_targets() if t.kind == "test" and t.required <= features)


def target_jobs(key):
    """The jobs a change to this test, example or bench target needs: those
    that compile it with no features at all, those whose features it names
    (its `required-features` among them), and those whose test run selects
    it — each among the builds that compile it."""
    target, _, _, mentions, _ = target_sources()[key]
    combos, _, _ = ci_combos()
    jobs = set()
    for job, builds in combos.items():
        for combo in builds:
            if combo.dependent or not target.required <= combo.features:
                continue
            if target.kind == "test":
                picked = combo.kind == "test" and (
                    not combo.selected or why_selected(key, combo.features, combo.filter))
                compiled = combo.kind == "targets" or picked
            elif target.kind == "example":
                compiled = combo.kind == "targets" or (combo.kind == "test" and not combo.selected)
            else:
                compiled = combo.kind == "targets"
            if compiled and (not combo.features or mentions & combo.features or
                             (combo.kind == "test" and target.kind == "test" and picked)):
                jobs.add(job)
    return jobs


def refine(path, rule):
    """The finer answer for a Rust file in src/, tests/, examples/ or
    benches/ — (jobs, why) — or None to keep the rule's. Raises when it
    cannot read what it needs."""
    if not path.endswith(".rs"):
        return None
    combos, _, errors = ci_combos()
    if errors:
        raise ValueError(f"ci.yml: {errors[0]}")
    if rule == "src/**":
        gates = engine_gates().get(path)
        if gates is None:
            return None
        jobs = {job for job, builds in combos.items() if any(c.compiles(gates) for c in builds)}
        return frozenset(jobs), f"src/** compiled where: {gate_text(gates)}"
    if rule in ("tests/**", "examples/**", "benches/**"):
        kind = {"tests/**": "test", "examples/**": "example", "benches/**": "bench"}[rule]
        owners = [key for key, (_, files, _, _, _) in target_sources().items()
                  if key[1] == kind and path in files]
        if not owners:
            return None
        jobs = set().union(*(target_jobs(key) for key in owners))
        names = ", ".join(sorted(key[0] for key in owners))
        return frozenset(jobs), f"{rule} the {kind} target{'s' if len(owners) > 1 else ''} {names}"
    return None


SELF_TEST = [
    # (files, the jobs that must run; audits always does)
    (["CLAUDE.md", "CHANGELOG.md", "docs/elements.md", "src/pipeline/CLAUDE.md"], NONE),
    (["parallax-player/CLAUDE.md", "parallax-player/README.md", "flatpak/README.md"], NONE),
    (["scripts/decode_matrix.py", "justfile", "plans/README.md", "renovate.json"], NONE),
    (["README.md"], NONE),
    (["deny.toml"], {"deny"}),
    (["parallax-player/src/main.rs"], {"iced"}),
    (["parallax-player/tests/fixtures/youtube/vod.json"], {"iced"}),
    (["parallax-iced/src/lib.rs"], {"iced"}),
    (["flatpak/com.github.p13marc.ParallaxPlayer.metainfo.xml"], {"iced"}),
    (["parallax-web/src/lib.rs", "parallax-web/viewer/main.js"], {"web"}),
    (["parallax-macros/src/lib.rs"], {"feature_gates", "workspace_members"}),
    (["examples/example-plugin/src/lib.rs"], {"workspace_members", "test"}),
    # The engine, by what compiles each file (`refine`). Ungated: everything
    # that builds the root crate, as every src/ file used to.
    (["src/pipeline/mod.rs"], ENGINE | DEPENDENTS),
    (["src/pipeline/executor/mod.rs"], ENGINE | DEPENDENTS),
    # Ungated, though it declares gated modules (vaapi, vulkan).
    (["src/gpu/mod.rs"], ENGINE | DEPENDENTS),
    # `cfg(feature = "vaapi")` under the codec gate: the jobs with vaapi —
    # and the player, which enables it — not display, SIMD, Vulkan or test.
    (["src/elements/codec/vaapi.rs"], {"vaapi_check", "feature_union", "iced"}),
    (["src/elements/device/pipewire.rs"], {"libcamera"}),
    (["src/elements/app/present/dmabuf_import.rs"], {"display_check", "feature_union"}),
    # `cfg(test)`: what builds the crate's own tests; not `docs`, and not a
    # crate that depends on it.
    (["src/pipeline/executor/tests.rs"], ENGINE_TARGETS),
    (["src/elements/streaming/hls_src/tests.rs"], {"test", "codec_libs", "clippy"}),
    # A binary is gated by its `required-features`.
    (["src/bin/parallax_launch.rs"], {"feature_gates"}),
    # A test that names no feature: the builds with none.
    (["tests/bus_integration.rs"], {"test", "clippy", "msrv"}),
    (["tests/vaapi_decode_tests.rs"], {"test", "codec_libs", "clippy", "msrv", "vaapi_check", "feature_union"}),
    # `required-features`: only where they are met.
    (["tests/launch_cli.rs"], {"feature_gates"}),
    (["tests/pipewire_clock_tests.rs"], {"libcamera"}),
    # It lists the factory's elements: every test run whose features register
    # one. Not feature-union (it runs no tests), SIMD (registers nothing) or
    # libcamera, whose runs filter by names it has none of (`--filter`).
    (["tests/pipeline_integration.rs"], ENGINE_TARGETS - {"feature_union", "simd_check", "libcamera"}),
    (["tests/fixtures/tiny_h264_aac.mkv"], ENGINE_TARGETS | {"iced", "web"}),
    (["examples/01_hello.rs"], {"test", "clippy", "msrv"}),
    # Only `--all-targets` builds a bench.
    (["benches/throughput.rs"], {"clippy", "msrv"}),
    (["parallax-core/src/lib.rs"], ALL),
    (["parallax-media/src/lib.rs"], ALL),
    (["parallax-player/Cargo.toml"], ALL),
    (["Cargo.lock"], ALL),
    (["rust-toolchain.toml"], ALL),
    ([".config/nextest.toml"], ALL),
    ([".forgejo/workflows/ci.yml"], ALL),
    ([".forgejo/workflows/flatpak.yml"], ALL),
    (["scripts/ci_changes.py"], ALL),
    (["some/new/thing.bin"], ALL),
    # A union: the widest file decides.
    (["CLAUDE.md", "parallax-player/src/main.rs", "deny.toml"], {"iced", "deny"}),
    ([], NONE),
]


# The reader, on source written to exercise it: a stack of attributes with
# doc comments and a line comment between them, `pub(crate)`, `#[path]`,
# modules inside inline ones, a `mod` in a string and in a comment, the
# factory's calls in and out of cfg blocks and a registrar's call, and each
# kind of switch (`scan_rust`) beside each kind of cfg that is not one.
READER_SAMPLE = """
//! A module.
#![cfg(not(docsrs))]
/// Doc, between the attributes.
#[cfg(any(
    feature = "a", // a comment
    feature = "b"))]
/// More doc.
#[allow(dead_code)]
pub(crate) mod gated;
#[path = "elsewhere/x.rs"]
mod moved;
#[cfg(test)]
mod tests { mod inner; }
mod plain { #[cfg(feature = "c")] pub mod deep; }
const S: &str = "mod fake;"; /* mod fake2; /* nested */ */
const T: &[u8] = &[#[cfg(feature = "e")] 1, 2];
fn register_all(f: &mut F) -> [u8; 4] {
    #[cfg(feature = "h264")]
    f.register("h264enc", ctor);
    #[cfg(feature = "rtp")]
    {
        #[cfg(feature = "rtsp")]
        f.register_async("rtspsrc", |p| Box::pin(rtsp(p)));
        f.register("rtpsrc", ctor);
    }
    f.register("nullsink", ctor);
    #[cfg(feature = "i")]
    codec::register(f);
    if cfg!(feature = "d") { let _c = 'x'; let _l: &'static str = r#"}"#; }
    [0; 4]
}
#[cfg(feature = "f")]
pub fn added() {}
#[cfg(not(feature = "g"))]
pub fn fallback() {}
#[cfg(test)]
fn only_tested() { #[cfg(feature = "h")] let _ = 1; }
impl Tr for X { #[cfg(feature = "j")] fn rt_safe(&self) -> bool { true } }
#[cfg(feature = "k")]
unsafe impl Drop for X { fn drop(&mut self) {} }
#[cfg(feature = "l")]
impl std::fmt::Display for X { fn fmt(&self, f: &mut Formatter) -> Result { Ok(()) } }
#[cfg(feature = "m")]
impl X { fn extra(&self) {} }
static TABLE: LazyLock<Vec<u8>> = LazyLock::new(|| { let mut v = vec![]; #[cfg(feature = "n")] v.push(1); v });
const CFG: Cfg = Cfg { #[cfg(feature = "o")] level: 4, ..Cfg::DEFAULT };
macro_rules! gen { ($n:ident) => { fn $n() { #[cfg(feature = "p")] g(); } }; }
struct S2 { #[cfg(feature = "q")] field: u8 }
mod globbed { use super::*; #[cfg(feature = "r")] fn helper() {} }
#[cfg_attr(feature = "s", repr(C))]
struct R;
#[cfg_attr(feature = "t", allow(dead_code))]
struct U;
trait Tr { #[cfg(feature = "u")] fn more(&self) {} }
#[cfg(feature = "w")]
impl<F> Tr for W<F> where F: for<'a> Fn(&'a u8) {}
#[cfg(feature = "x")]
impl<F> W<F> where F: for<'a> Fn(&'a u8) {}
mod gl { #[cfg(feature = "y")] use std::fmt::*; }
"""


def self_test_engine(files):
    """The checks on what the finer rules read: the Rust reader, the
    manifest, ci.yml's builds and their test selection, the walk's reach,
    and the switches every rule must cover. Returns the failures."""
    failed = []
    fail = failed.append

    scan = scan_rust(READER_SAMPLE)
    mods = {name: ([cfg_text(c) for c in cfgs], path, parents) for name, cfgs, path, parents in scan.mods}
    wanted = {
        "gated": (['any(feature = "a", feature = "b")'], None, []),
        "moved": ([], "elsewhere/x.rs", []),
        "inner": (["test"], None, [("tests", None)]),
        "deep": (['feature = "c"'], None, [("plain", None)]),
    }
    if mods != wanted:
        fail(f"scan_rust(): modules {mods}, expected {wanted}")
    if [cfg_text(c) for c in scan.inner] != ["not(docsrs)"]:
        fail(f"scan_rust(): inner cfgs {[cfg_text(c) for c in scan.inner]}")
    calls = {name: sorted(cfg_text(c) for c in cfgs) for name, cfgs in scan.calls}
    if calls != {"h264enc": ['feature = "h264"'], "rtspsrc": ['feature = "rtp"', 'feature = "rtsp"'],
                 "rtpsrc": ['feature = "rtp"'], "nullsink": []}:
        fail(f"scan_rust(): factory calls {calls}")
    switched = set().union(*(features for features, _, _ in scan.switches))
    wanted = {"d", "e", "g", "h264", "i", "j", "k", "m", "n", "o", "p", "q", "r", "rtp", "rtsp", "s", "u",
              "x", "y"}
    if switched != wanted:
        fail(f"scan_rust(): switches on {sorted(switched)}, expected {sorted(wanted)} (not a, b, c: they "
             "gate modules; not f: it adds an item; not h: tests only; not l, w: a trait impl a build "
             "without the feature cannot call; not t: a lint)")
    registering = set().union(*(features for features, _, registers in scan.switches if registers))
    if registering != {"h264", "i", "rtp", "rtsp"}:
        fail(f"scan_rust(): the switches that gate a register call are on {sorted(registering)}, "
             "expected h264, i, rtp, rtsp")
    try:
        scan_rust('#[cfg_attr(feature = "a", path = "a.rs")]\nmod m;')
        fail("scan_rust(): a cfg_attr(…, path = …) on a module read as if the file were known")
    except ValueError:
        pass
    for tree, features, test, value in [
        (("all", [("feature", "a"), ("pred", "test")]), {"a"}, None, None),
        (("all", [("feature", "a"), ("pred", "test")]), {"a"}, False, False),
        (("any", [("feature", "a"), ("pred", "unix")]), {"a"}, None, True),
        (("any", [("feature", "b"), ("pred", "unix")]), {"a"}, None, None),
        (("not", ("feature", "b")), {"a"}, None, True),
        (("not", ("pred", 'target_os="linux"')), set(), None, None),
        (("all", []), set(), None, True),
        (("any", []), set(), None, False),
    ]:
        if cfg_value(tree, features, test) is not value:
            fail(f"cfg_value({cfg_text(tree)}, {sorted(features)}, test={test}) is not {value}")

    for features, inside, outside in [
        (["hls"], {"hls", "http", "mpeg-ts"}, set()),
        (["zenoh-unstable"], {"zenoh", "zenoh-unstable"}, set()),
        (["simd-colorspace"], {"simd-colorspace"}, {"parallax-media"}),
        (["macros"], {"macros", "parallax-macros"}, set()),
    ]:
        got = closure(features)
        if not inside <= got or got & outside:
            fail(f"closure({features}) is {sorted(got)}")

    combos, selections, errors = ci_combos()
    for error in errors:
        fail(f"ci.yml: {error}")
    # What the rules take each job to build must be what the constants say
    # the jobs are: a job that builds the root crate and that the script
    # cannot see would never be asked for.
    own = {job for job, builds in combos.items() if any(not c.dependent for c in builds)}
    through = {job for job, builds in combos.items() if any(c.dependent for c in builds)}
    targets = {job for job, builds in combos.items()
               if any(not c.dependent and c.kind in ("test", "targets") for c in builds)}
    for name, got, constant in [("ENGINE", own, ENGINE), ("DEPENDENTS", through, DEPENDENTS),
                                ("ENGINE_TARGETS", targets, ENGINE_TARGETS)]:
        if got != constant:
            fail(f"ci.yml's builds make {name} {sorted(got)}, the script says {sorted(constant)}")
    # Every test run with features selects its tests, for its own features;
    # one with none runs them all, and there must be one.
    if not any(sel is None and not feats for _, _, sel, feats, _ in selections):
        fail("ci.yml: no test run builds every test: the default-feature `cargo nextest run` must not select")
    test_names = {t.name for t in root_targets() if t.kind == "test"}
    text = (ROOT / ".forgejo/workflows/ci.yml").read_text()
    blocks = job_blocks(text)
    for job, line, sel, feats, narrowing in selections:
        if feats and sel is None:
            fail(f"ci.yml: {job}: `{line}` runs every test again: add "
                 "$(python3 scripts/ci_changes.py --tests <its features>)")
        elif sel is not None and sel != feats:
            fail(f"ci.yml: {job}: `{line}` selects for {sorted(sel)}, builds {sorted(feats)}")
        elif sel is not None and not feats:
            fail(f"ci.yml: {job}: `{line}` selects with no features, which runs no integration test")
        elif sel is not None:
            args = selection_args(feats, narrowing)
            if args[:2] != ["--lib", "--bins"] or not set(args[3::2]) <= test_names:
                fail(f"--tests {','.join(sorted(feats))} prints {args}")
            # An explicit `--test X` whose `required-features` the build
            # lacks is an error, where discovery would skip it (review 1112).
            required = {t.name: t.required for t in root_targets() if t.kind == "test"}
            unmet = [name for name in args[3::2] if not required.get(name, frozenset()) <= feats]
            if unmet:
                fail(f"ci.yml: {job}: `--tests` names {unmet}, whose required-features "
                     f"{sorted(set().union(*(required[n] for n in unmet)) - feats)} it does not build")
            if narrowing is not None and filter_pieces(narrowing) is None:
                fail(f"ci.yml: {job}: `{line}` narrows by `{narrowing}`, which filter_pieces() cannot read")
            # A full run — no diff, or one that changes CI or the build —
            # must reach `--tests` as such, or it would select too.
            env = job_commands(blocks[next(b for b in blocks if b.replace("-", "_") == job)])[0]
            if env.get(SELECT_ENV) != SELECT_VALUE:
                fail(f"ci.yml: {job} selects tests but does not set `{SELECT_ENV}: {SELECT_VALUE}` "
                     "in its env: a scheduled or manual run, or a lockfile change, would select too")
    # tests/plugin_load.rs skips without PARALLAX_TEST_PLUGIN (#735): `test`
    # must build the example plugin and name its library, or the one run
    # that loads it would pass having loaded nothing.
    env, steps = job_commands(blocks["test"])
    if "cargo build -p example-plugin" not in [script.strip() for script, _ in steps] \
            or env.get("PARALLAX_TEST_PLUGIN") != "target/debug/libexample_plugin.so":
        fail("ci.yml: test no longer builds the example plugin (`cargo build -p example-plugin`) and "
             "names it (`PARALLAX_TEST_PLUGIN: target/debug/libexample_plugin.so`): "
             "tests/plugin_load.rs would skip")
    # The reader, on lines written to exercise it: a folded block, a quoted
    # scalar, a wrapped cargo, a working directory, a quoted selection.
    for lines, wanted in [
        (["    steps:", "      - run: >-", "          cargo clippy --all-targets",
          "          --features vaapi -- -D warnings"], "vaapi"),
        (["    steps:", '      - run: "cargo check --all-targets --features vulkan-video"'], "vulkan-video"),
        (["    steps:", "      - run: timeout 900 cargo clippy --all-targets"], "error"),
        (["    steps:", "      - run: bash -c 'cargo clippy --all-targets'"], "error"),
        (["    steps:", "      - working-directory: parallax-player", "        run: cargo clippy --all-targets"],
         "error"),
        (["    defaults:", "      run:", "        working-directory: parallax-player", "    steps:",
          "      - run: cargo clippy --all-targets"], "error"),
        (["    steps:", '      - run: cargo nextest run --features zenoh "$(python3 scripts/ci_changes.py '
          '--tests zenoh)"'], "error"),
        (["    env:", '      F: "test(zenoh)"', '      G: "test(other)"', "    steps:",
          '      - run: cargo nextest run --features zenoh $(python3 scripts/ci_changes.py --tests zenoh '
          '--filter "$G") -E "$F"'], "error"),
        (["    env:", '      F: "test(zenoh)"', "    steps:",
          '      - run: cargo nextest run --features zenoh $(python3 scripts/ci_changes.py --tests zenoh '
          '--filter "$F") -E "$F"'], "zenoh"),
    ]:
        built, _, refused = read_job("sample", lines, {})
        got = "error" if refused else ",".join(sorted(f for c in built for f in c.features))
        if got != wanted:
            fail(f"read_job({lines}) reads {got!r} ({refused}), expected {wanted!r}")
    # A filter narrows only targets whose names the source spells out.
    for snippet, wanted in [("mod device { mod monitor { #[test] fn hotplug() {} } }", True),
                         ("#[test] fn decodes() {}", False),
                         ("macro_rules! case { ($n:ident) => { #[test] fn $n() {} } }", True),
                         ("#[rstest] fn decodes(#[case] n: u32) {}", True),
                         ("paste::paste! { #[test] fn [<x _ y>]() {} }", True)]:
        if names_may_match(snippet, (("device", "monitor"),)) is not wanted:
            fail(f"names_may_match({snippet!r}) is not {wanted}")
    # Whether a run selects: not without a diff, nor when one changes CI
    # or the build.
    for paths, wanted in [(["src/lib.rs", "parallax-media/src/lib.rs", "CLAUDE.md"], True), (None, False),
                          (["src/lib.rs", "Cargo.lock"], False), ([".forgejo/workflows/ci.yml"], False),
                          (["scripts/ci_changes.py"], False), (["some/new/thing.bin"], False),
                          (["src/lib.rs", ".cargo/config.toml"], False), (["build.rs"], False),
                          (["parallax-core/build.rs"], False)] + [
                          # Every manifest in the tree, whatever rule decides its jobs.
                          ([path], False) for path in sorted(tracked()) if path.endswith("Cargo.toml")]:
        if selects_tests(paths) is not wanted:
            fail(f"selects_tests({paths}) is not {wanted}")
    # A cache a pull request saves is read only by that pull request's later
    # runs, and costs every job 10–19 s to write.
    lines = (ROOT / ".forgejo/workflows/ci.yml").read_text().splitlines()
    for number, line in enumerate(lines):
        if "rust-cache@" not in line or line.lstrip().startswith("#"):
            continue
        column = len(line) - len(line.lstrip(" -"))
        step = []
        for following in lines[number + 1:]:
            if len(following) - len(following.lstrip(" ")) < column or following.lstrip().startswith("- "):
                break
            step.append(following.strip())
        if "save-if: ${{ github.event_name != 'pull_request' }}" not in step:
            fail(f"ci.yml:{number + 1}: a rust-cache step without "
                 "`save-if: ${{ github.event_name != 'pull_request' }}`")

    # The walk reaches every engine source file, and every test, example and
    # bench file belongs to a target: a file neither does is answered by the
    # wide rule, silently.
    try:
        missed = sorted(f for f in files if f.startswith("src/") and f.endswith(".rs")
                        and f not in engine_gates())
        for path in missed:
            fail(f"engine_gates(): no `mod` path from src/lib.rs or a binary reaches {path}")
        owned = set().union(*(set(sources[1]) for sources in target_sources().values()))
        for path in sorted(files):
            if (path.endswith(".rs") and path.split("/")[0] in ("tests", "examples", "benches")
                    and not path.startswith(("tests/fixtures/", "examples/example-plugin/"))
                    and path not in owned):
                fail(f"target_sources(): {path} is part of no target")
        # The factory's table of gated names is what its `register` calls say.
        table = (ROOT / FACTORY / "mod.rs").read_text().split("pub const GATED_ELEMENTS", 1)[1].split("];", 1)[0]
        registered = {name: set().union(*(features_in(c) for way in ways for c in way))
                      for name, ways in registrations()}
        for name, feature in re.findall(r'\("([a-z0-9]+)",\s*"([a-z0-9-]+)"\)', table):
            if feature not in registered.get(name, set()):
                fail(f"registrations(): GATED_ELEMENTS gates {name} on {feature}, the register calls "
                     f"read gate it on {sorted(registered.get(name, []))}")
        # `test` runs no `cargo check --all-targets` on the sensor features:
        # `clippy`'s `$SENSOR_FEATURES,image-codecs` builds every target it
        # would, as long as nothing compiles only without what image-codecs
        # adds (review 1112). A `not(feature = …)` on one of those features
        # would make the two builds differ.
        sensor_set = closure(split_features(workflow_env(text)["SENSOR_FEATURES"]))
        added = closure(sensor_set | {"image-codecs"}) - sensor_set
        for path in sorted(files):
            if path.endswith(".rs") and path.split("/", 1)[0] in ("src", "tests", "examples", "benches"):
                hidden = negated_features(path) & added
                if hidden:
                    fail(f"{path} compiles code only without {sorted(hidden)}: `clippy`'s sensor "
                         "line no longer covers the sensor `cargo check` that `test` dropped; "
                         "restore it in ci.yml")
        # Selection on the real tree.
        sensor = select_tests(sensor_set)
        picked = {name for name, _ in sensor}
        if "zenoh_roundtrip" not in picked or "bus_integration" in picked:
            fail(f"select_tests(SENSOR_FEATURES) picks {sorted(picked)}")
        if "negotiation_tests" not in {name for name, _ in select_tests(closure(["simd-colorspace"]))}:
            fail("select_tests(simd-colorspace) leaves out negotiation_tests, which auto-inserts converters")
        # Every switch is covered, and every entry still names one.
        found = feature_switches()
        rules = {feature for feature, _, _ in TEST_RULES}
        for path, switches in found.items():
            for feature, texts in switches.items():
                entry = FEATURE_SWITCHES.get(path, {}).get(feature)
                if entry is None:
                    fail(f"{path}: `{texts[0]}` changes code a default build compiles, so a test that "
                         f"reaches it without naming {feature} changes with it: give it a TEST_RULES "
                         "pattern, or say in FEATURE_SWITCHES why it needs none")
                elif entry[0] is not None and entry[0] != len(texts):
                    fail(f"FEATURE_SWITCHES: {path} switches on {feature} in {len(texts)} places, the "
                         f"entry says {entry[0]}: check the new one is covered too, then the count")
        for path, switches in FEATURE_SWITCHES.items():
            for feature, (_, why) in switches.items():
                if feature not in found.get(path, {}):
                    fail(f"FEATURE_SWITCHES: {path} no longer switches on {feature}")
                if why == "TEST_RULES" and feature not in rules:
                    fail(f"FEATURE_SWITCHES: {path}: {feature} has no TEST_RULES pattern")
        # A root feature that turns on a feature of a crate every build
        # compiles changes ungated code with no cfg (review 1115).
        crates = dependency_switches()
        for feature, names in sorted(crates.items()):
            why = DEPENDENCY_SWITCHES.get(feature)
            if why is None:
                fail(f"Cargo.toml: {feature} turns on features of {sorted(names)}, which every build "
                     "compiles, so ungated code that calls them changes with it: give it a TEST_RULES "
                     "pattern, or say in DEPENDENCY_SWITCHES why it needs none")
            elif why == "TEST_RULES" and feature not in rules:
                fail(f"DEPENDENCY_SWITCHES: {feature} has no TEST_RULES pattern")
        for feature in DEPENDENCY_SWITCHES:
            if feature not in crates:
                fail(f"DEPENDENCY_SWITCHES: {feature} no longer turns on an always-compiled crate's feature")
        sample = {"dependencies": {"image": {"version": "1"}, "sym": {"version": "1", "optional": True},
                                   "parallax-core": {"path": "parallax-core"}},
                  "target": {"cfg(unix)": {"dependencies": {"rustix": "1"}}},
                  "features": {"png": ["image/png"], "weak": ["image?/gif"], "flac": ["dep:sym", "sym/flac"],
                               "cbor": ["parallax-core/cbor"], "fs": ["rustix/fs"]}}
        if dependency_switches(sample) != {"png": {"image"}, "weak": {"image"}, "fs": {"rustix"}}:
            fail(f"dependency_switches(sample) reads {dependency_switches(sample)}")
        # A rule on a name no test run's features can hold never fires: a
        # member's feature goes by the root feature that turns it on.
        for feature in sorted(rules | {f for switches in FEATURE_SWITCHES.values() for f in switches}):
            if feature not in feature_table():
                fail(f"TEST_RULES/FEATURE_SWITCHES name {feature!r}, which is not a feature of the root "
                     "crate: name the root feature that turns it on")
    except (OSError, ValueError, KeyError, IndexError, StopIteration) as error:
        fail(f"the engine's source cannot be read: {error}")
    return failed


def self_test():
    failed = 0
    known = {}
    for files, expected in SELF_TEST:
        got, _ = classify(files, known)
        if got != set(expected):
            failed += 1
            print(f"FAIL {files}: got {sorted(got)}, expected {sorted(expected)}")
    # The real map comes from the real tree.
    files = tracked()
    named = reads(files)
    real = read_by_source(files)
    for path, wanted in [
        # Read by media's tests, which run in `web`.
        ("tests/fixtures/fmp4/h264/init.mp4", {"web"}),
        # Read by the player's tests: a directory icons.rs names.
        ("parallax-player/assets/icons/README.md", {"iced"}),
        ("flatpak/com.github.p13marc.ParallaxPlayer.metainfo.xml", {"iced"}),
    ]:
        got = jobs_for(path, real)[0]
        if not set(wanted) <= got:
            failed += 1
            print(f"FAIL read_by_source(): {path} runs {sorted(got)}, not {sorted(wanted)}")
    # What a literal names, on synthetic source: a crate README joined to
    # CARGO_MANIFEST_DIR, a run-time read, a directory with a placeholder.
    sample = {"parallax-core/README.md", "parallax-core/src/lib.rs", "docs/elements.md",
              "tests/fixtures/codec/a.obu", "tests/x.rs"}
    for source, text, wanted in [
        ("parallax-core/src/lib.rs",
         '#![doc = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/README.md"))]',
         {"parallax-core/README.md"}),
        ("tests/x.rs", 'let t = std::fs::read_to_string("docs/elements.md");', {"docs/elements.md"}),
        ("parallax-core/src/lib.rs", 'format!("{}/../tests/fixtures/codec/{name}", d)', {"tests/fixtures/codec/"}),
        ("tests/x.rs", '"a/b" "/dev/null" "src" "ok/"', set()),
    ]:
        got = names_in(source, text, sample, directories(sample))
        if got != wanted:
            failed += 1
            print(f"FAIL names_in({source}, {text!r}): got {sorted(got)}, expected {sorted(wanted)}")
    if not any(path.startswith("tests/fixtures/") for _, path in named):
        failed += 1
        print("FAIL reads(): found no reader of tests/fixtures, which core, media and the player have")
    workflow = ROOT / ".forgejo/workflows/ci.yml"
    text = workflow.read_text()
    lines = text.splitlines()
    # A job gated on an output nobody sets never runs: `'' != 'false'` is
    # true, so it would run always — and one this script prints but no job
    # reads is a job that was renamed or lost its gate.
    used = set(re.findall(r"needs\.changes\.outputs\.([A-Za-z_]+)", text)) - {"image", "select_tests"}
    declared = set(re.findall(r"^      ([a-z_]+): \$\{\{ steps\.classify\.outputs\.([a-z_]+) \}\}", text, re.M))
    if "      image: ${{ steps.images.outputs.image }}" not in text or "--images-missing" not in text:
        failed += 1
        print("FAIL ci.yml: `changes` does not say whether the CI images are built (`--images-missing`)")
    if "      select_tests: ${{ steps.classify.outputs.select_tests }}" not in text:
        failed += 1
        print("FAIL ci.yml: `changes` does not pass on whether test runs select (`select_tests`)")
    for name in sorted(used):
        if name not in JOBS:
            failed += 1
            print(f"FAIL ci.yml reads output `{name}`, which this script does not print")
        if (name, name) not in declared:
            failed += 1
            print(f"FAIL ci.yml reads output `{name}`, which its `changes` job does not declare")
    for name, source in sorted(declared - {("select_tests", "select_tests")}):
        if name != source or name not in JOBS:
            failed += 1
            print(f"FAIL ci.yml: `changes` declares `{name}` from `{source}`")
    for job in JOBS:
        if job not in used:
            failed += 1
            print(f"FAIL: ci.yml reads no output `{job}`")
    # Every job but `changes` and `audits` is gated, on its own output: a
    # job with no gate runs on every change, and one gated on another's
    # output runs when the wrong files change.
    job, gates = None, {}
    for line in lines:
        head = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
        if head:
            job = head.group(1)
        gate = re.match(r"^    if: .*needs\.changes\.outputs\.([a-z_]+)", line)
        if job and gate:
            gates[job] = gate.group(1)
    jobs_in_file = [m for m in re.findall(r"^  ([A-Za-z0-9_-]+):\s*$", text.split("\njobs:\n", 1)[1], re.M)]
    for name in jobs_in_file:
        if name in ("changes", "audits"):
            continue
        if gates.get(name) != name.replace("-", "_"):
            failed += 1
            print(f"FAIL ci.yml: job `{name}` is gated on `{gates.get(name)}`, not `{name.replace('-', '_')}`")
    # A job is skipped only on an explicit `false`: a gate written
    # `== 'true'` skips, green, when the `changes` job fails.
    for number, line in enumerate(lines, 1):
        if line.lstrip().startswith("#") or "needs.changes.outputs." not in line:
            continue
        if line.strip() == f"{SELECT_ENV}: {SELECT_VALUE}":
            continue
        if "== 'true'" in line or "!= 'false'" not in line:
            failed += 1
            print(f"FAIL ci.yml:{number}: gate on `!= 'false'`, not `== 'true'`")
        if line.startswith("    if:") and "always()" not in line:
            failed += 1
            print(f"FAIL ci.yml:{number}: a job's gate needs `always() &&`, or a failed `changes` skips it")
    # Every job but `changes` and `image` runs in a CI image, the one
    # `.forgejo/images/` builds now, and waits for `image`, which builds it
    # when the registry lacks it: a job that started first would pull a tag
    # that is not there yet.
    tag = image_tag()
    flavours = {p.name.removesuffix(".Containerfile") for p in IMAGES.glob("*.Containerfile")}
    for name, block in job_blocks(text).items():
        if name in ("changes", "image"):
            continue
        body = "\n".join(block)
        refs = IMAGE_REF.findall(body)
        if not refs:
            failed += 1
            print(f"FAIL ci.yml: job `{name}` does not run in a CI image ({IMAGE_REPO})")
        for flavour, written in refs:
            if flavour not in flavours:
                failed += 1
                print(f"FAIL ci.yml: job `{name}` names parallax-ci:{flavour}-…, and .forgejo/images/ has no {flavour}.Containerfile")
            if written != tag:
                failed += 1
                print(f"FAIL ci.yml: job `{name}` names parallax-ci:{flavour}-{written}, but .forgejo/images/ "
                      f"is {tag} now: run `scripts/ci_changes.py --retag`")
        needs = re.search(r"^    needs: (.*)$", body, re.M)
        if not needs or "image" not in re.findall(r"[a-z_-]+", needs.group(1)):
            failed += 1
            print(f"FAIL ci.yml: job `{name}` does not wait for `image`")
        gate = re.search(r"^    if: (.*)$", body, re.M)
        wanted = "needs.image.result != 'cancelled'"
        if not gate or wanted not in gate.group(1) or "always()" not in gate.group(1):
            failed += 1
            print(f"FAIL ci.yml: job `{name}` needs `always() && … {wanted}`: a failed image job "
                  "must fail it (at its pull), not skip it — a skip reports success")
        if re.search(r"\bapt(-get)? install|\b(dnf|microdnf|yum) install|rust-toolchain@|"
                     r"install-action@", body):
            failed += 1
            print(f"FAIL ci.yml: job `{name}` installs what its image carries: add it to .forgejo/images/ instead")
    # The interpreter this script runs on is one of the things an image
    # carries: listed in its Containerfile, not left to another package.
    def containerfile(flavour):
        path = IMAGES / f"{flavour}.Containerfile"
        return path.read_text() if path.exists() else ""
    for message in unlisted_python(job_blocks(text), containerfile):
        failed += 1
        print(f"FAIL {message}")
    job_sample = {"sample": ["    container:", f"      image: {IMAGE_REPO}:fedora-0123456789ab", "    steps:",
                             "      - run: cargo nextest run $(python3 scripts/ci_changes.py --tests pipewire)"]}
    for written, wanted in [("# python3 comes with clang-devel\nRUN dnf install -y clang-devel\n", 1),
                            ("RUN dnf install -y clang-devel python3-pip\n", 1),
                            ("RUN dnf install -y clang-devel \\\n      python3\n", 0)]:
        got = unlisted_python(job_sample, lambda _, written=written: written)
        if len(got) != wanted:
            failed += 1
            print(f"FAIL unlisted_python() on {written!r}: {got}, expected {wanted} failure(s)")
    # A script a gated job runs must send its changes to that job. The
    # generic `scripts/**` rule is for what no job runs.
    job = None
    for line in lines:
        head = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
        if head:
            job = head.group(1)
        if job in (None, "audits", "changes") or line.lstrip().startswith("#"):
            continue
        for script in re.findall(r"\bscripts/[A-Za-z0-9_./-]+", line):
            if rule_for(script)[1] == "scripts/**":
                failed += 1
                print(f"FAIL ci.yml: job `{job}` runs {script}, which has no rule of its own")
        # The justfile runs nothing, which holds while no gated job runs a
        # recipe: one that did would skip on a justfile-only change.
        if re.search(r"(^|[\s;&|(])just\s+[a-z]", line.split("#", 1)[0]) and job.replace("-", "_") not in rule_for("justfile")[0]:
            failed += 1
            print(f"FAIL ci.yml: job `{job}` runs a `just` recipe, and a justfile change does not run it")
    engine = self_test_engine(files)
    for message in engine:
        print(f"FAIL {message}")
    failed += len(engine)
    if failed:
        sys.exit(f"ci_changes self-test: {failed} failed")
    combos, selections, _ = ci_combos()
    print(f"ci_changes self-test: {len(SELF_TEST) + 1} cases passed; {len(named)} files source reads are "
          f"covered; {len(used)} gated outputs and {len(jobs_in_file)} jobs in ci.yml agree; "
          f"{sum(map(len, combos.values()))} builds read from ci.yml, {len(selections)} test runs, "
          f"{len(engine_gates())} engine files gated")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", help="the pull request's base, e.g. origin/master")
    parser.add_argument("--files", nargs="*", help="classify these paths instead of a diff")
    parser.add_argument("--tests", metavar="FEATURES",
                        help="print the cargo target arguments a test run with these features needs "
                             "(--lib --bins --test …), and why each test on stderr; prints nothing — the "
                             f"run then builds every test — when ${SELECT_ENV} is set to anything but "
                             "true, and fails when it cannot say")
    parser.add_argument("--filter", metavar="EXPR",
                        help="with --tests: the run's nextest -E, to leave out the tests it cannot match")
    parser.add_argument("--test-plan", action="store_true",
                        help="for each test run in ci.yml, the integration tests it builds")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--image-tag", action="store_true", help="print the tag .forgejo/images/ builds")
    parser.add_argument("--retag", action="store_true", help="point ci.yml's jobs at that tag")
    parser.add_argument("--missing-images", metavar="REGISTRY",
                        help="print the flavours whose image the registry lacks, one a line; "
                             "fail if it cannot say")
    parser.add_argument("--images-missing", metavar="REGISTRY",
                        help="print image=true if REGISTRY lacks an image ci.yml names; a registry "
                             "that cannot say is taken to have them")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.tests is not None:
        mode = os.environ.get(SELECT_ENV)
        if mode is not None and mode != "true":
            # `changes` said this run is a full one (`selects_tests`), or
            # failed: nothing on stdout, so every test runs.
            print(f"ci_changes: {SELECT_ENV}={mode!r}: a full run, every test runs", file=sys.stderr)
            return
        try:
            features = closure(split_features(args.tests))
            picked = select_tests(features, args.filter)
            arguments = selection_args(features, args.filter)
            total = buildable(features)
        except Exception as error:  # noqa: BLE001 — any failure is a full run, said loudly
            # Nothing on stdout: `$(…)` is then empty, and the run builds
            # every test, as it did before there was a selection. Said in a
            # line of its own, so a broken selector shows in the job log
            # rather than as a run that is merely slow (review 1112).
            sys.exit(f"ci_changes: SELECTION FAILED for --features {args.tests!r} "
                     f"({type(error).__name__}: {error}): every test runs")
        narrowed = f", named by {args.filter}" if args.filter and filter_pieces(args.filter) else ""
        print(f"ci_changes: --features {args.tests}: {len(picked)} of the {total} integration tests it "
              f"can build{narrowed} (and every unit test):", file=sys.stderr)
        for name, why in picked:
            print(f"  {name}  ({why})", file=sys.stderr)
        print(" ".join(arguments))
        return
    if args.test_plan:
        combos, selections, errors = ci_combos()
        for error in errors:
            print(f"ci_changes: ci.yml: {error}", file=sys.stderr)
        print("A pull request's runs; a scheduled or manual run, or one whose change defines CI or the "
              "build, builds every test in every run.")
        for job, line, selection, features, narrowing in selections:
            total = buildable(features)
            if selection is None:
                print(f"{job}  {line}\n    all {total} it can build")
                continue
            picked = select_tests(features, narrowing)
            named = f" named by {narrowing}" if narrowing else ""
            print(f"{job}  --features {','.join(sorted(features))}{named}\n    {len(picked)} of {total}: "
                  + (", ".join(name for name, _ in picked) or "none"))
        return
    if args.image_tag:
        print(image_tag())
        return
    if args.missing_images:
        try:
            print("\n".join(missing_images(args.missing_images)))
        except StaleTag as error:
            sys.exit(f"ci_changes: {error}")
        except (OSError, ValueError, KeyError) as error:
            sys.exit(f"ci_changes: cannot ask {args.missing_images} for the CI images: {error}")
        return
    if args.retag:
        retag()
        return
    if args.images_missing:
        print(f"image={'true' if images_missing(args.images_missing) else 'false'}")
        return

    if args.files is not None:
        paths = args.files
    elif args.base:
        paths = changed(args.base)
    else:
        paths = None

    select = selects_tests(paths)
    if paths is None:
        needed, why = set(ALL), []
        print("ci_changes: no base to compare with: every job runs, every test in every run", file=sys.stderr)
    else:
        needed, why = classify(paths, read_by_source())
        for path, rule, jobs in why:
            label = "everything" if jobs == ALL else (", ".join(j for j in JOBS if j in jobs) or "audits only")
            print(f"  {path}  [{rule}]  ->  {label}", file=sys.stderr)
        skipped = [job for job in JOBS if job not in needed]
        print(f"ci_changes: runs {len(needed)} of {len(JOBS)} jobs; skips: {', '.join(skipped) or 'none'}", file=sys.stderr)
        print("ci_changes: " + ("each test run builds what its features can change" if select else
                                "it changes CI or the build: every test run builds every test"), file=sys.stderr)
    for job in JOBS:
        print(f"{job}={'true' if job in needed else 'false'}")
    print(f"select_tests={'true' if select else 'false'}")


if __name__ == "__main__":
    main()
