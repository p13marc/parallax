// A picture that is already RGB, drawn into its rectangle of a target.
//
// What a browser's WebGPU needs to put a decoded frame on a canvas: the
// browser has done the colour conversion (a `VideoFrame` or an
// `ImageBitmap` samples as RGB), so this is geometry and nothing else. The
// rectangle comes from `video::fit` — the same letterboxing every other
// renderer in the tree uses — in target pixels, origin top left.
//
// The picture's own binding is not here: it is `texture_2d<f32>` for a
// picture copied into a texture and `texture_external` for one imported
// from the decoder, and a module that names a type the browser does not
// have does not compile. `video::tile_shader` appends the one asked for.

struct Params {
    // x, y, width, height of the picture in the target, in pixels.
    rect: vec4f,
    // The target's size, in pixels.
    target_size: vec2f,
    // Where to draw the reticle, in the picture's own 0..1 space.
    // A negative x draws none.
    mark: vec2f,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var picture_sampler: sampler;

struct Corner {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

// Four vertices of a triangle strip: (0,0) (1,0) (0,1) (1,1).
@vertex
fn vs(@builtin(vertex_index) index: u32) -> Corner {
    let corner = vec2f(f32(index & 1u), f32(index >> 1u));
    let pixel = params.rect.xy + corner * params.rect.zw;
    let ndc = pixel / params.target_size * 2.0 - 1.0;
    var out: Corner;
    // Pixels count down the target, clip space counts up it.
    out.position = vec4f(ndc.x, -ndc.y, 0.0, 1.0);
    out.uv = corner;
    return out;
}

// The reticle over `colour`: four short arms around `params.mark`, sized in
// target pixels so it is the same on a small tile and a large one.
fn marked(colour: vec4f, uv: vec2f) -> vec4f {
    if (params.mark.x < 0.0) {
        return colour;
    }
    let from_mark = abs(uv - params.mark) * params.rect.zw;
    let gap = 5.0;
    let arm = 16.0;
    let half_width = 1.0;
    let across = from_mark.y <= half_width && from_mark.x >= gap && from_mark.x <= arm;
    let along = from_mark.x <= half_width && from_mark.y >= gap && from_mark.y <= arm;
    if (across || along) {
        return vec4f(1.0, 0.85, 0.1, 1.0);
    }
    return colour;
}
