// present.wgsl — full-screen presentation pass. Reads the accumulated path
// tracer image (a storage buffer) and tone-maps it directly to the window
// surface, mirroring the headless exporter so on-screen == to PNG.

struct PParams {
    view_res: vec2<u32>,   // 0
    samples: u32,          // 8
    _pad: u32,             // 12
};

@group(0) @binding(0) var<uniform> params: PParams;
@group(0) @binding(1) var<storage, read> img: array<vec4<f32>>;

fn aces(x_in: f32) -> f32 {
    let x = max(x_in, 0.0);
    return (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14) * min(x, 1.0);
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VsOut {
    var p = vec2<f32>(0.0);
    if (vi == 0u) { p = vec2<f32>(-1.0, -1.0); }
    if (vi == 1u) { p = vec2<f32>( 3.0, -1.0); }
    if (vi == 2u) { p = vec2<f32>(-1.0,  3.0); }
    return VsOut(vec4<f32>(p, 0.0, 1.0));
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let x = u32(pos.x);
    let y = u32(pos.y);
    let W = params.view_res.x;
    let H = params.view_res.y;
    if (x >= W || y >= H) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let idx = y * W + x;
    let rad = img[idx].xyz / f32(max(params.samples, 1u));
    // mirror of export::accumulate_to_png
    let scale = 1.0 + 0.06 * abs(1.0 - (0.3127 / 0.3127));
    let tr = aces(rad.x * scale);
    let tg = aces(rad.y * scale);
    let tb = aces(rad.z * scale);
    let pr = 1.0 - exp(-tr * 4.0);
    let pg = 1.0 - exp(-tg * 4.0);
    let pb = 1.0 - exp(-tb * 4.0);
    return vec4<f32>(pr, pg, pb, 1.0);
}
