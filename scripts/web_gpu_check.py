#!/usr/bin/env python3
"""The viewer's WebGPU painter drawing real pixels, read back (#450).

Headless Firefox with WebGPU switched on in a private profile loads
`parallax-web/viewer/gpu.js` and the wasm module `just build-web` put in
`viewer/pkg`, paints a known picture into an offscreen texture through the
same `paint` a tile calls, and reads the texture back:

  * the picture lands in the rectangle `letterbox` gave, on black;
  * the reticle is drawn where it was asked for, and only when asked;
  * a picture the browser will not take (`VideoFrame`, in Firefox) is
    answered `false` and nothing is drawn — the tile's cue to use 2D.

No router, no network beyond loopback. Exit 77 when firefox, the built
module or a WebGPU adapter is missing; 1 when a check fails.
"""

import functools
import http.server
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading
import time

VIEWER = pathlib.Path(__file__).resolve().parent.parent / "parallax-web" / "viewer"

PAGE = b"""<!doctype html><script type=module>
const out = { checks: {} };
const report = () => fetch('/report', { method: 'POST', body: JSON.stringify(out) });
try {
  const px = await import('/pkg/parallax_web.js');
  await px.default({ module_or_path: '/pkg/parallax_web_bg.wasm' });
  const { Gpu, PICTURE_CENTRE } = await import('/gpu.js');
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) { out.missing = 'no WebGPU adapter'; await report(); throw new Error('stop'); }
  const device = await adapter.requestDevice();
  const errors = [];
  device.addEventListener('uncapturederror', (e) => errors.push(e.error.message));
  const gpu = new Gpu(px, device, 'rgba8unorm');

  // A 16:8 picture: left half red, right half blue.
  const source = new OffscreenCanvas(16, 8);
  const c2d = source.getContext('2d');
  c2d.fillStyle = 'rgb(255,0,0)'; c2d.fillRect(0, 0, 8, 8);
  c2d.fillStyle = 'rgb(0,0,255)'; c2d.fillRect(8, 0, 8, 8);

  const W = 64, H = 64;
  const target = device.createTexture({ size: [W, H], format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const read = async () => {
    const buffer = device.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: W * 4 }, [W, H]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8Array(buffer.getMappedRange()).slice();
    buffer.unmap();
    return (x, y) => Array.from(bytes.slice((y * W + x) * 4, (y * W + x) * 4 + 3));
  };
  const near = (a, b) => a.every((v, i) => Math.abs(v - b[i]) <= 12);
  const RED = [255, 0, 0], BLUE = [0, 0, 255], BLACK = [0, 0, 0], MARK = [255, 217, 26];

  const rect = [...px.letterbox(16, 8, W, H)];
  out.rect = rect;
  const painter = gpu.painter();
  const draw = async (mark) => {
    const picture = await createImageBitmap(source);
    const painted = painter.paint(target.createView(), [W, H], picture, [16, 8], rect, mark);
    gpu.flush();
    return painted;
  };

  out.checks.painted = await draw(undefined);
  out.kind = painter.kind;
  let at = await read();
  out.checks.rect = rect.join() === '0,16,64,32';
  out.checks.leftIsRed = near(at(8, 32), RED);
  out.checks.rightIsBlue = near(at(56, 32), BLUE);
  out.checks.aboveIsBlack = near(at(32, 4), BLACK);
  out.checks.belowIsBlack = near(at(32, 60), BLACK);
  out.checks.topEdgeInside = near(at(8, 17), RED) && near(at(8, 14), BLACK);
  out.checks.noMarkUnasked = !near(at(42, 32), MARK) && !near(at(32, 22), MARK);

  out.checks.paintedMarked = await draw(PICTURE_CENTRE);
  at = await read();
  // Arms run 5..16 px from the centre (32, 32), one pixel either side.
  out.checks.armRight = near(at(42, 32), MARK);
  out.checks.armLeft = near(at(22, 32), MARK);
  out.checks.armUp = near(at(32, 22), MARK);
  out.checks.armDown = near(at(32, 42), MARK);
  out.checks.gapIsPicture = !near(at(34, 32), MARK);
  out.checks.pastTheArm = near(at(52, 32), BLUE);
  out.checks.offTheArm = near(at(42, 36), BLUE);

  // A picture this browser's WebGPU does not take is refused, not thrown.
  if (typeof VideoFrame !== 'undefined') {
    const frame = new VideoFrame(source, { timestamp: 0 });
    const other = gpu.painter();
    let answered;
    try { answered = other.paint(target.createView(), [W, H], frame, [16, 8], rect, undefined); }
    catch (e) { answered = 'threw: ' + e; }
    gpu.flush();
    out.frame = { answered, kind: other.kind };
    out.checks.frameAnswered = answered === true || answered === false;
    if (answered === false) frame.close();
    else { at = await read(); out.checks.frameDrawn = near(at(8, 32), RED) && near(at(56, 32), BLUE); }
  }
  await device.queue.onSubmittedWorkDone();
  out.gpuErrors = errors;
  out.checks.noGpuErrors = errors.length === 0;
  out.checks.stillGpu = gpu.lost === false;

  // What the GPU refuses later (here a buffer made with no usage) retires
  // the device: the next picture is not drawn with it, so the tile falls
  // back instead of staying black under a caption that says "gpu".
  device.createBuffer({ size: 4, usage: 0 });
  await device.queue.onSubmittedWorkDone();
  for (let i = 0; i < 50 && !gpu.lost; i++) await new Promise((r) => setTimeout(r, 20));
  out.checks.anErrorRetiresTheDevice = gpu.lost === true;
  const after = await createImageBitmap(source);
  out.checks.thenNothingIsPainted = painter.paint(target.createView(), [W, H], after, [16, 8], rect, undefined) === false;
  after.close();
} catch (e) { if (e.message !== 'stop') out.error = String(e.stack ?? e); }
await report();
</script>"""


def main() -> int:
    firefox = shutil.which("firefox")
    if not firefox:
        print("skip: no firefox")
        return 77
    if not (VIEWER / "pkg" / "parallax_web_bg.wasm").exists():
        print("skip: viewer/pkg is not built (just build-web)")
        return 77

    got = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/check":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(PAGE)
                return
            super().do_GET()

        def do_POST(self):
            got.append(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(204)
            self.end_headers()

    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Handler, directory=str(VIEWER))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()

    with tempfile.TemporaryDirectory(prefix="parallax-gpu-") as profile:
        # Firefox ships WebGPU off on Linux and blocklists headless adapters.
        pathlib.Path(profile, "user.js").write_text(
            'user_pref("dom.webgpu.enabled", true);\n'
            'user_pref("gfx.webgpu.ignore-blocklist", true);\n'
        )
        browser = subprocess.Popen(
            [firefox, "--headless", "--no-remote", "--profile", profile,
             f"http://127.0.0.1:{server.server_address[1]}/check"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.time() + 60
        while time.time() < deadline and not got:
            time.sleep(0.2)
        browser.terminate()
        try:
            browser.wait(10)
        except subprocess.TimeoutExpired:
            browser.kill()

    if not got:
        print("fail: the page never reported")
        return 1
    result = json.loads(got[0])
    if "missing" in result:
        print(f"skip: {result['missing']}")
        return 77
    if "error" in result:
        print(f"fail: {result['error']}")
        return 1
    failed = [name for name, ok in result["checks"].items() if not ok]
    print(f"picture: {result.get('kind')}; VideoFrame: {result.get('frame')}")
    if failed:
        print(f"fail: {', '.join(failed)}; gpu errors: {result.get('gpuErrors')}")
        return 1
    print(f"ok: {len(result['checks'])} checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
