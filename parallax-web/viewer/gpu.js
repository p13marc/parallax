// Drawing tiles with WebGPU (#450).
//
// One device for the whole wall, one command buffer a repaint. A picture
// reaches the GPU the cheapest way the browser offers:
//
//   imported  `importExternalTexture` — the decoder's own frame, no copy
//   copied    `copyExternalImageToTexture` — one copy, on the GPU side
//
// and when a browser offers neither for the picture at hand (Firefox takes
// an `ImageBitmap` but not a `VideoFrame`), `paint` answers `false` and the
// tile draws with its 2D canvas, as it did before this file existed. The
// geometry is the tree's own: the rectangle comes from `letterbox`, the
// shader from `tileShader` — both from the core, both what the native
// player uses.
//
// No DOM in here beyond what a picture is, and no canvas: `paint` draws
// into any texture view, which is how `scripts/web_gpu_check.py` reads back
// what it drew.

/** Where a reticle goes when one is asked for: the middle of the picture,
 * which is where a sensor's "frame centre" is by definition. */
export const PICTURE_CENTRE = [0.5, 0.5];

/**
 * A device, if this browser will give one.
 *
 * @param px  the parallax-web module (`tileShader`, `tileParams`)
 * @returns {Promise<Gpu | undefined>}
 */
export async function openGpu(px, gpu = globalThis.navigator?.gpu) {
  if (!gpu) return undefined;
  try {
    const adapter = await gpu.requestAdapter();
    if (!adapter) return undefined;
    const device = await adapter.requestDevice();
    return new Gpu(px, device, gpu.getPreferredCanvasFormat());
  } catch (e) {
    console.warn("WebGPU is here and would not start", e);
    return undefined;
  }
}

export class Gpu {
  /** @param format  the format of the targets `paint` will be given */
  constructor(px, device, format) {
    this.px = px;
    this.device = device;
    this.format = format;
    /** Set when the device is gone, or said something drawn with it was
     * invalid: every tile draws in 2D from then on. */
    this.lost = false;
    device.lost.then((info) => {
      this.lost = true;
      console.warn(`WebGPU device lost: ${info.message}`);
    });
    // WebGPU reports nearly everything later and elsewhere: a shader that
    // does not compile, a bind group of the wrong kind and a bad pass all
    // leave `paint` answering `true` over a black canvas. Nothing here says
    // which tile it was, and a wall that is partly wrong is worse than one
    // drawn the slower way, so one such report retires the device.
    device.addEventListener?.("uncapturederror", (event) => {
      this.lost = true;
      console.warn(`WebGPU refused what was drawn; drawing in 2D: ${event.error?.message}`);
    });
    this.sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
    this.pipelines = {};
    this.encoder = undefined;
    /** Pictures whose frames the GPU reads until the commands are sent. */
    this.held = [];
  }

  /** The pipeline for one kind of picture, built the first time it is needed. */
  pipeline(kind) {
    if (!this.pipelines[kind]) {
      const module = this.device.createShaderModule({ code: this.px.tileShader(kind === "imported") });
      this.pipelines[kind] = this.device.createRenderPipeline({
        layout: "auto",
        vertex: { module, entryPoint: "vs" },
        fragment: { module, entryPoint: "fs", targets: [{ format: this.format }] },
        primitive: { topology: "triangle-strip" },
      });
    }
    return this.pipelines[kind];
  }

  /** What one tile keeps between repaints. */
  painter() {
    return new Painter(this);
  }

  /**
   * Send what the tiles drew since the last call, and let go of their
   * pictures: an imported frame is the decoder's memory, and has to outlive
   * the commands that read it — not the repaint after.
   */
  flush() {
    if (this.encoder) {
      this.device.queue.submit([this.encoder.finish()]);
      this.encoder = undefined;
    }
    for (const picture of this.held) picture.close?.();
    this.held = [];
  }
}

class Painter {
  constructor(gpu) {
    this.gpu = gpu;
    this.params = gpu.device.createBuffer({
      // The block's size is the core's to say: as many floats as it writes.
      size: gpu.px.tileParams(0, 0, 1, 1, 1, 1, -1, -1).length * 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.texture = undefined;
    /** How the last picture got to the GPU: "imported" or "copied". */
    this.kind = undefined;
    /** Once a kind of picture was refused, it is not offered again. */
    this.refused = new Set();
  }

  /** The picture as something to sample, or `undefined` when this browser
   * will not take it. */
  bind(picture, width, height) {
    const { device } = this.gpu;
    const isFrame = typeof VideoFrame !== "undefined" && picture instanceof VideoFrame;

    if (isFrame && typeof device.importExternalTexture === "function" && !this.refused.has("imported")) {
      try {
        return { kind: "imported", resource: device.importExternalTexture({ source: picture }) };
      } catch (e) {
        this.refused.add("imported");
        console.warn("this frame cannot be imported; copying instead", e);
      }
    }

    const source = isFrame ? "frame" : "bitmap";
    if (this.refused.has(source)) return undefined;
    if (!this.texture || this.texture.width !== width || this.texture.height !== height) {
      this.texture?.destroy();
      this.texture = device.createTexture({
        size: [width, height],
        format: "rgba8unorm",
        // The copy is a draw on the browser's side, hence the attachment.
        usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
      });
    }
    try {
      device.queue.copyExternalImageToTexture({ source: picture }, { texture: this.texture }, [width, height]);
    } catch (e) {
      // A `TypeError` here is the browser saying this is not a source it
      // knows — for good, so it is asked once.
      this.refused.add(source);
      return undefined;
    }
    return { kind: "copied", resource: this.texture.createView() };
  }

  /**
   * Draw `picture` into `rect` of the target behind `view`, on black.
   *
   * @param view     a texture view of the format the `Gpu` was opened for
   * @param target   `[width, height]` of that target, in pixels
   * @param picture  a `VideoFrame` or an `ImageBitmap`; closed by `flush`
   * @param size     `[width, height]` of the picture
   * @param rect     `[x, y, width, height]`: where it goes, from `letterbox`
   * @param mark     `[u, v]` to draw the reticle at, or `undefined`
   * @returns {boolean}  `false` — nothing drawn, the picture is still the
   *                     caller's — when this browser cannot take it
   */
  paint(view, target, picture, size, rect, mark) {
    const { gpu } = this;
    if (gpu.lost) return false;
    const bound = this.bind(picture, size[0], size[1]);
    if (!bound) return false;
    this.kind = bound.kind;

    const [mx, my] = mark ?? [-1, -1];
    const block = gpu.px.tileParams(rect[0], rect[1], rect[2], rect[3], target[0], target[1], mx, my);
    gpu.device.queue.writeBuffer(this.params, 0, new Float32Array(block));

    const pipeline = gpu.pipeline(bound.kind);
    const group = gpu.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.params } },
        { binding: 1, resource: gpu.sampler },
        { binding: 2, resource: bound.resource },
      ],
    });

    gpu.encoder ??= gpu.device.createCommandEncoder();
    const pass = gpu.encoder.beginRenderPass({
      colorAttachments: [{ view, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: "clear", storeOp: "store" }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.draw(4);
    pass.end();
    gpu.held.push(picture);
    return true;
  }

  destroy() {
    this.texture?.destroy();
    this.texture = undefined;
    this.params.destroy();
  }
}
