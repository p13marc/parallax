#!/usr/bin/env python3
"""End to end: a parallax publisher, a zenoh router, and the viewer in a real browser.

    router (zenohd + remote-api plugin)
      ▲ tcp                      ▲ websocket
    parallax-launch            headless Firefox: parallax-web/viewer
      videotestsrc ! h264enc ! zenohsink profile=media

It passes when the page has *drawn* frames — not when samples arrived, not when
the decoder was configured: the tile's `shown` count in `window.parallaxViewer`,
read out of the page. Everything listens on loopback, scouting is off, and the browser runs
on a throwaway profile.

Needs, already built (`just web-e2e` does both):
  - parallax-web/viewer/{pkg,dist}        (just build-web)
  - target/debug/parallax-launch          (--features cli,zenoh,zenoh-unstable,h264)
and on the machine:
  - zenohd and libzenoh_plugin_remote_api.so, same version as the `zenoh` crate.
    Looked for in $ZENOH_HOME, then on PATH (zenohd) + /usr/lib (the plugin).
    Release archives: github.com/eclipse-zenoh/{zenoh,zenoh-ts}/releases,
    the `…-x86_64-unknown-linux-gnu-standalone.zip` of each.
  - firefox

`--streams N` publishes N test patterns and asks every tile to draw; `--stop-one`
then stops one publisher, whose tile must say so while the others go on.

Exit: 0 passed, 1 failed, 77 skipped (something above is missing).
"""

import argparse
import http.server
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIEWER = ROOT / "parallax-web" / "viewer"
PATTERNS = ["ball", "smpte", "checkerboard", "gradient", "circular", "snow"]


def key_of(n, codec="h264"):
    return f"e2e/v1/local/@media/test/pattern{n}/video/{codec}/main"


SKIP = 77

HARNESS = """<!doctype html><meta charset="utf-8"><title>e2e</title>
<iframe id="v" style="width:800px;height:500px;border:0"></iframe>
<script>
const q = new URLSearchParams(location.search);
const v = document.getElementById("v");
v.src = "/index.html?" + q.toString();
// Errors in the viewer itself are reported by a script the server puts at
// the top of its page (see LISTENER); this window only watches its own.
const failed = (what) => fetch("/report?error=" + encodeURIComponent(String(what)));
addEventListener("error", (e) => failed(e.message));
addEventListener("unhandledrejection", (e) => failed(e.reason?.message ?? e.reason));
setInterval(() => {
  const d = v.contentDocument;
  const tiles = (v.contentWindow?.parallaxViewer ?? []).map((tile) => ({ ...tile }));
  // What is on each canvas: the letterbox fill is opaque black, so a tile
  // that counted frames and drew none of them is one colour. Count the
  // distinct colours on a coarse grid instead.
  const canvases = [...(d?.querySelectorAll("#wall canvas") ?? [])];
  tiles.forEach((tile, n) => {
    try {
      const c = canvases[n];
      const image = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
      const colours = new Set();
      for (let y = 0; y < c.height; y += 8)
        for (let x = 0; x < c.width; x += 8) {
          const i = 4 * (y * c.width + x);
          colours.add((image[i] << 16) | (image[i + 1] << 8) | image[i + 2]);
        }
      tile.colours = colours.size;
    } catch (e) { tile.colours = "unreadable: " + e.message; }
  });
  fetch("/report?" + new URLSearchParams({
    status: d?.getElementById("status")?.textContent ?? "",
    tiles: JSON.stringify(tiles),
  }));
}, 500);
</script>
"""


# Put first in the viewer's own page as it is served, so that it is listening
# before any of the page's scripts — modules included — has run. Attached from
# the harness it would arrive on the frame's `load`, after they had.
LISTENER = """<script>
(() => {
  const failed = (what) => fetch("/report?error=" + encodeURIComponent(String(what)));
  addEventListener("error", (e) => failed(e.message || e.target?.src || "a resource failed to load"), true);
  addEventListener("unhandledrejection", (e) => failed(e.reason?.message ?? e.reason));
})();
</script>
"""


def quiet_kill(process, sig):
    """Signal a process group that may already be gone."""
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def free_ports(count):
    """`count` ports nobody is listening on, held together until all are picked:
    asked for one at a time, the kernel may hand back the one just released."""
    held = [socket.socket() for _ in range(count)]
    try:
        for s in held:
            s.bind(("127.0.0.1", 0))
        return [s.getsockname()[1] for s in held]
    finally:
        for s in held:
            s.close()


def find_zenoh():
    """(zenohd, directory holding the remote-api plugin) or a reason it is missing."""
    home = os.environ.get("ZENOH_HOME")
    dirs = [Path(home)] if home else []
    zenohd = next((d / "zenohd" for d in dirs if (d / "zenohd").exists()), None) or shutil.which("zenohd")
    if not zenohd:
        return None, None, "zenohd not found (set ZENOH_HOME or put it on PATH)"
    for d in dirs + [Path(zenohd).parent, Path("/usr/lib"), Path("/usr/local/lib")]:
        if (d / "libzenoh_plugin_remote_api.so").exists():
            return str(zenohd), str(d), None
    return None, None, "libzenoh_plugin_remote_api.so not found beside zenohd, in $ZENOH_HOME or /usr/lib"


class Reports:
    def __init__(self):
        self.lock = threading.Lock()
        self.last = {}
        self.errors = []

    def take(self, query):
        with self.lock:
            if "error" in query:
                self.errors.append(query["error"])
            else:
                self.last = query

    def tiles(self):
        """What the page last said about each tile, by key."""
        with self.lock:
            raw = self.last.get("tiles", "[]")
        try:
            return {tile["key"]: tile for tile in json.loads(raw)}
        except (ValueError, KeyError, TypeError):
            return {}


def serve(reports, port):
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(VIEWER), **kw)

        def log_message(self, *a):
            pass

        def do_GET(self):
            url = urllib.parse.urlsplit(self.path)
            if url.path == "/report":
                reports.take(dict(urllib.parse.parse_qsl(url.query)))
                self.send_response(204)
                self.end_headers()
            elif url.path == "/e2e.html":
                body = HARNESS.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif url.path == "/index.html":
                page = (VIEWER / "index.html").read_text()
                head = page.find("<head>")
                at = head + len("<head>") if head >= 0 else 0
                body = (page[:at] + LISTENER + page[at:]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                super().do_GET()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def wait_port(port, seconds):
    deadline = time.time() + seconds
    while time.time() < deadline:
        with socket.socket() as s:
            s.settimeout(0.2)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.1)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frames", type=int, default=30, help="frames every tile must draw to pass")
    ap.add_argument("--streams", type=int, default=1, help="publishers, and tiles on the wall")
    ap.add_argument("--size", default="320x240", help="picture size of every stream")
    ap.add_argument("--codec", choices=["h264", "av1"], default="h264",
                    help="what the publishers encode (av1 needs a launcher built with av1-encode)")
    ap.add_argument("--fps", type=int, default=30, help="frame rate of every stream")
    ap.add_argument("--bitrate", type=int, default=0, help="encoder bitrate in bits/s (0: its default)")
    ap.add_argument("--measure", type=float, default=0.0, metavar="SECONDS",
                    help="then measure for this long: frames received and drawn per second, publisher CPU")
    ap.add_argument("--stop-one", action="store_true",
                    help="then stop the last publisher: its tile must say so, the others must go on")
    ap.add_argument("--timeout", type=float, default=45.0, help="seconds to wait for them")
    target = Path(os.environ.get("CARGO_TARGET_DIR") or ROOT / "target")
    ap.add_argument("--launch", default=str(target / "debug" / "parallax-launch"))
    ap.add_argument("--keep-logs", action="store_true", help="print every process's log, pass or fail")
    args = ap.parse_args()
    # Said as usage, not found out as a traceback half-way through a run.
    if args.streams < 1:
        ap.error("--streams must be at least 1")
    if not re.fullmatch(r"[1-9]\d*x[1-9]\d*", args.size):
        ap.error(f"--size is WIDTHxHEIGHT, as in 1280x720 (got {args.size!r})")
    if args.fps < 1:
        ap.error("--fps must be at least 1")

    missing = []
    zenohd, plugin_dir, why = find_zenoh()
    if why:
        missing.append(why)
    firefox = shutil.which("firefox")
    if not firefox:
        missing.append("firefox not found")
    if not Path(args.launch).exists():
        missing.append(f"{args.launch} not built (cargo build --features cli,zenoh,zenoh-unstable,h264 --bin parallax-launch)")
    for part in ("pkg/parallax_web_bg.wasm", "dist/viewer.js"):
        if not (VIEWER / part).exists():
            missing.append(f"parallax-web/viewer/{part} not built (just build-web)")
    if missing:
        print("web-e2e: SKIPPED\n  " + "\n  ".join(missing))
        return SKIP

    tmp = Path(tempfile.mkdtemp(prefix="parallax-web-e2e-"))
    zenoh_port, ws_port, http_port = free_ports(3)
    procs = []
    logs = {}

    def spawn(name, argv, env=None):
        log = open(tmp / f"{name}.log", "w+")
        logs[name] = log
        p = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        procs.append(p)
        return p

    def dump():
        for name, log in logs.items():
            log.flush()
            log.seek(0)
            tail = log.read()[-3000:]
            print(f"----- {name} -----\n{tail}")

    def fail(why):
        print(f"web-e2e: FAILED — {why}")
        dump()
        return 1

    try:
        (tmp / "router.json5").write_text(json.dumps({
            "mode": "router",
            "listen": {"endpoints": [f"tcp/127.0.0.1:{zenoh_port}"]},
            "scouting": {"multicast": {"enabled": False}},
            "plugins_loading": {"enabled": True, "search_dirs": [plugin_dir]},
            "plugins": {"remote_api": {"websocket_port": f"127.0.0.1:{ws_port}"}},
        }))
        (tmp / "publisher.json5").write_text(json.dumps({
            "mode": "client",
            "connect": {"endpoints": [f"tcp/127.0.0.1:{zenoh_port}"]},
            "scouting": {"multicast": {"enabled": False}},
        }))

        # A router of another version than the `zenoh` crate fails in ways that
        # read as the viewer's: say which one this is.
        said = subprocess.run([zenohd, "--version"], capture_output=True, text=True)
        version = re.search(r"zenohd v([0-9]+\.[0-9]+)[0-9A-Za-z.+-]*", said.stdout + said.stderr)
        print(f"router: {version.group(0) if version else 'version unknown'}")
        crate = re.search(r'name = "zenoh"\nversion = "([0-9]+\.[0-9]+)[^"]*"', (ROOT / "Cargo.lock").read_text())
        if version and crate and version.group(1) != crate.group(1):
            # Not a pass and not a viewer bug: nothing was checked.
            print(f"web-e2e: SKIPPED — the router is {version.group(1)} and the `zenoh` crate "
                  f"is {crate.group(1)}; they have to match")
            return SKIP
        spawn("zenohd", [zenohd, "-c", str(tmp / "router.json5")])
        if not (wait_port(zenoh_port, 10) and wait_port(ws_port, 10)):
            print("web-e2e: FAILED — the router did not open its ports")
            dump()
            return 1

        env = dict(os.environ, PARALLAX_ZENOH_CONFIG=str(tmp / "publisher.json5"))
        keys = [key_of(n, args.codec) for n in range(args.streams)]
        width, height = args.size.split("x")
        bitrate = [f"bitrate={args.bitrate}"] if args.bitrate else []
        encoder = {
            "h264": ["h264enc", f"keyframe-interval={args.fps}", f"fps={args.fps}", *bitrate],
            # rav1e at its fastest: this is a check of the path, not of the codec.
            "av1": ["av1enc", "speed=10", "low-latency=true", f"keyframe-interval={args.fps}", *bitrate],
        }[args.codec]
        publishers = [spawn(f"publisher{n}", [
            args.launch,
            "videotestsrc", "is-live=true", f"pattern={PATTERNS[n % len(PATTERNS)]}",
            f"width={width}", f"height={height}", f"framerate={args.fps}", "!",
            "videoconvert", "out-format=i420", "!",
            # A short GOP: the viewer joins mid-stream and waits for a keyframe,
            # and a later joiner gets none on demand (only the first viewer does).
            *encoder, "!",
            "zenohsink", f"key={key}", "profile=media",
        ], env=env) for n, key in enumerate(keys)]

        reports = Reports()
        server = serve(reports, http_port)

        profile = tmp / "firefox-profile"
        profile.mkdir()
        query = urllib.parse.urlencode([("router", f"ws://127.0.0.1:{ws_port}")] + [("key", k) for k in keys])
        browser = spawn("firefox", [firefox, "--headless", "--no-remote", "--profile", str(profile),
                          f"http://127.0.0.1:{http_port}/e2e.html?{query}"])

        def drawn(tile):
            colours = tile.get("colours")
            return tile.get("shown", 0) >= args.frames and isinstance(colours, int) and colours > 1

        deadline = time.time() + args.timeout
        ok = False
        while time.time() < deadline and not ok:
            tiles = reports.tiles()
            ok = len(tiles) == len(keys) and all(drawn(t) for t in tiles.values())
            dead = [n for n, p in enumerate(publishers) if p.poll() is not None]
            if dead:
                print(f"web-e2e: FAILED — publisher {dead[0]} exited ({publishers[dead[0]].returncode})")
                dump()
                return 1
            if browser.poll() is not None and not ok:
                # Not the viewer's doing: waiting the timeout out would say it was.
                print(f"web-e2e: FAILED — firefox exited ({browser.returncode}) before the page drew")
                dump()
                return 1
            time.sleep(0.25)

        def show(tiles):
            for key in keys:
                tile = tiles.get(key, {})
                print(f"  {key.split('/')[5]}: {tile.get('state')}, {tile.get('shown')} shown, "
                      f"{tile.get('samples')} received, {tile.get('gaps')} gaps, "
                      f"{tile.get('colours')} colours")

        tiles = reports.tiles()
        print(f"page: {reports.last.get('status')!r}")
        show(tiles)
        seen_errors = len(reports.errors)
        if reports.errors:
            # A page that drew its frames and threw on the way is not a pass.
            print("web-e2e: FAILED — the page reported errors:", reports.errors)
            ok = False
        elif ok:
            print(f"web-e2e: ok ({len(keys)} tile(s), each drew {args.frames} frames or more)")
        else:
            print(f"web-e2e: FAILED — not every tile drew {args.frames} frames within {args.timeout:.0f}s")

        if ok and args.measure > 0:
            # Rates over a window, from the page's own counters, and what the
            # publishers cost: user + system time from /proc, in cores.
            # `None` for a publisher that has exited: its /proc entry went
            # with it, and that is a result to print, not a reason to stop.
            def cpu(p):
                try:
                    fields = Path(f"/proc/{p.pid}/stat").read_text().rsplit(")", 1)[1].split()
                    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
                except (OSError, IndexError, ValueError):
                    return None

            before, cpu0, t0 = reports.tiles(), [cpu(p) for p in publishers], time.time()
            time.sleep(args.measure)
            after, cpu1, span = reports.tiles(), [cpu(p) for p in publishers], time.time() - t0
            print(f"measured over {span:.1f}s at {args.size} {args.fps} fps:")
            for n, key in enumerate(keys):
                a, b = before.get(key, {}), after.get(key, {})
                d = lambda field: (b.get(field) or 0) - (a.get(field) or 0)
                if cpu0[n] is None or cpu1[n] is None or publishers[n].poll() is not None:
                    cost = "publisher exited during the measurement"
                    ok = False
                else:
                    cost = f"publisher {(cpu1[n] - cpu0[n]) / span:.2f} cores"
                print(f"  {key.split('/')[5]}: {d('samples') / span:.1f} received/s, "
                      f"{d('shown') / span:.1f} drawn/s, {d('gaps')} gaps, "
                      f"{d('heldForKeyframe')} held; {cost}")
            if not ok:
                print("web-e2e: FAILED — a publisher did not last the measurement")

        if ok and args.stop_one:
            # One publisher goes away: its token is withdrawn, and its tile has
            # to say so while the others keep drawing.
            before = reports.tiles()
            gone = keys[-1]
            # SIGINT is the launcher's "stop": the pipeline ends, the sink says
            # goodbye and undeclares its token. (SIGTERM it does not handle, so
            # the token would go by the connection dropping instead.) A stop
            # that needs killing is a failure of the thing under test.
            os.killpg(publishers[-1].pid, signal.SIGINT)
            try:
                code = publishers[-1].wait(timeout=10)
            except subprocess.TimeoutExpired:
                quiet_kill(publishers[-1], signal.SIGKILL)
                return fail("the publisher did not stop on SIGINT within 10 s")
            if code not in (0, 130):
                return fail(f"the stopped publisher exited {code}")
            deadline = time.time() + 15
            ok = False
            while time.time() < deadline and not ok:
                tiles = reports.tiles()
                others = [k for k in keys if k != gone]
                # "gone", not "stalled": a publisher that was told to stop
                # withdraws its token, and the tile has to have heard that.
                ok = tiles.get(gone, {}).get("state") == "gone" and all(
                    tiles.get(k, {}).get("state") == "live"
                    and tiles[k].get("shown", 0) >= before.get(k, {}).get("shown", 0) + args.frames
                    for k in others
                )
                time.sleep(0.25)
            print("after stopping the last publisher:")
            show(reports.tiles())
            print("web-e2e: ok (its tile says so, the others went on)" if ok
                  else "web-e2e: FAILED — the wall did not tell the stopped stream from the live ones")

        if ok and len(reports.errors) > seen_errors:
            # Thrown while measuring, or while a publisher was being stopped.
            print("web-e2e: FAILED — the page reported errors afterwards:", reports.errors[seen_errors:])
            ok = False

        server.shutdown()
        if not ok or args.keep_logs:
            dump()
        return 0 if ok else 1
    finally:
        for p in reversed(procs):
            if p.poll() is None:
                quiet_kill(p, signal.SIGTERM)
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                quiet_kill(p, signal.SIGKILL)
        for log in logs.values():
            log.close()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
