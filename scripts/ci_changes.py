#!/usr/bin/env python3
"""Which CI jobs a change needs, from the files it touches.

    scripts/ci_changes.py --base origin/master     the jobs, as `job=true|false`
                                                   (stdout), and which file
                                                   asked for which (stderr)
    scripts/ci_changes.py --files a.rs b.md        classify a list (no git)
    scripts/ci_changes.py --self-test

`ci.yml` starts with a `changes` job that runs this and exposes each line
as an output; every other job but `audits` is skipped when its output is
`false`, and only then (a `changes` job that fails skips nothing). Every
pull request used to run all eighteen jobs, about 52 runner-minutes on a
lane that runs three at a time: twenty minutes of wall time for a change to
the player, which one job reads.

The rules err one way. A file no rule knows runs everything, and so does
anything that defines CI (the workflows, this script) or the build (a
manifest, the lockfile, the toolchain). Without `--base`, or when the diff
cannot be computed, everything runs: that is the scheduled and the manual
run. `audits` is not listed because it always runs: it is `cargo fmt` and
the tests that read the repository rather than the code
(`no_second_paths`, `readme_features`, `toolchain_pin`, `crate_versions`)
— which is why a change to the player's source can skip `test`, though
`no_second_paths` reads that source.

What a rule may leave out is decided by what the job reads:

  ENGINE          the root crate, its library: every job that builds it with
                  a feature set of its own, and `docs`
  ENGINE_TARGETS  the root crate's own tests, examples and benches: ENGINE
                  less `docs`, which documents the library only
  iced            the player and parallax-iced, which depend on the root
                  crate's library, and the files the Flatpak ships
  workspace_members  the macros crate and the example plugin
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
"""
import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys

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
# What depends on the root crate's library from outside it.
DEPENDENTS = frozenset({"iced", "workspace_members"})
# The tests `audits` runs on every change: what they read needs no rule.
AUDIT_TESTS = frozenset({
    "tests/no_second_paths.rs", "tests/readme_features.rs",
    "tests/toolchain_pin.rs", "tests/crate_versions.rs",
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
    ("examples/example-plugin/", frozenset({"workspace_members"})),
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
    ("examples/example-plugin/**", frozenset({"workspace_members"})),
    # The engine.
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


def rule_for(path):
    for pattern, jobs in RULES:
        if matches(path, pattern):
            return jobs, pattern
    return ALL, "no rule: everything"


def jobs_for(path, known):
    """(jobs, the rule that decided) for one changed file: its rule's, and
    those of any source that reads it (`read_by_source`)."""
    jobs, rule = rule_for(path)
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
    (["examples/example-plugin/src/lib.rs"], {"workspace_members"}),
    (["src/pipeline/mod.rs"], ENGINE | DEPENDENTS),
    (["tests/pipeline_integration.rs"], ENGINE_TARGETS),
    (["tests/fixtures/tiny_h264_aac.mkv"], ENGINE_TARGETS | {"iced", "web"}),
    (["examples/01_hello.rs", "benches/throughput.rs"], ENGINE_TARGETS),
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
    used = set(re.findall(r"needs\.changes\.outputs\.([A-Za-z_]+)", text)) - {"image"}
    declared = set(re.findall(r"^      ([a-z_]+): \$\{\{ steps\.classify\.outputs\.([a-z_]+) \}\}", text, re.M))
    if "      image: ${{ steps.images.outputs.image }}" not in text or "--images-missing" not in text:
        failed += 1
        print("FAIL ci.yml: `changes` does not say whether the CI images are built (`--images-missing`)")
    for name in sorted(used):
        if name not in JOBS:
            failed += 1
            print(f"FAIL ci.yml reads output `{name}`, which this script does not print")
        if (name, name) not in declared:
            failed += 1
            print(f"FAIL ci.yml reads output `{name}`, which its `changes` job does not declare")
    for name, source in sorted(declared):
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
    if failed:
        sys.exit(f"ci_changes self-test: {failed} failed")
    print(f"ci_changes self-test: {len(SELF_TEST) + 1} cases passed; {len(named)} files source reads are "
          f"covered; {len(used)} gated outputs and {len(jobs_in_file)} jobs in ci.yml agree")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", help="the pull request's base, e.g. origin/master")
    parser.add_argument("--files", nargs="*", help="classify these paths instead of a diff")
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

    if paths is None:
        needed, why = set(ALL), []
        print("ci_changes: no base to compare with: every job runs", file=sys.stderr)
    else:
        needed, why = classify(paths, read_by_source())
        for path, rule, jobs in why:
            label = "everything" if jobs == ALL else (", ".join(j for j in JOBS if j in jobs) or "audits only")
            print(f"  {path}  [{rule}]  ->  {label}", file=sys.stderr)
        skipped = [job for job in JOBS if job not in needed]
        print(f"ci_changes: runs {len(needed)} of {len(JOBS)} jobs; skips: {', '.join(skipped) or 'none'}", file=sys.stderr)
    for job in JOBS:
        print(f"{job}={'true' if job in needed else 'false'}")


if __name__ == "__main__":
    main()
