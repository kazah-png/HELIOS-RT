// fluid_project.wgsl — incompressibility projection.
//
// The host dispatches this shader repeatedly in one command-buffer so the
// storage buffers remain coherent between invocations:
//   mode 0: compute div(u) into `div`, zero the pressure buffer.
//   mode 1: one Jacobi smoothing step (7-point) on pressure.
//   mode 2: subtract grad(p) from velocity.
//
// vel[cell] = vec4(ux, uy, uz, temperature)

struct Params {
    size: vec4<u32>,
    dt: f32,
    spacing: f32,
    mode: u32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> vel: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> pressure: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> div: array<vec4<f32>>;

fn gi(x: i32, y: i32, z: i32) -> u32 {
    let n = i32(params.size.x);
    let X = clamp(x, 0, n - 1);
    let Y = clamp(y, 0, n - 1);
    let Z = clamp(z, 0, n - 1);
    return u32((Z * n + Y) * n + X);
}

fn pread(x: i32, y: i32, z: i32) -> f32 {
    return pressure[gi(x, y, z)].x;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (any(g >= params.size.xyz)) { return; }
    let i = vec3<i32>(g);
    let x = i.x;
    let y = i.y;
    let z = i.z;
    let gi0 = gi(x, y, z);

    if (params.mode == 0u) {
        let h = params.spacing;
        let dux = (vel[gi(x + 1, y, z)].x - vel[gi(x - 1, y, z)].x) / (2.0 * h);
        let duy = (vel[gi(x, y + 1, z)].y - vel[gi(x, y - 1, z)].y) / (2.0 * h);
        let duz = (vel[gi(x, y, z + 1)].z - vel[gi(x, y, z - 1)].z) / (2.0 * h);
        div[gi0] = vec4<f32>(dux + duy + duz, 0.0, 0.0, 0.0);
        pressure[gi0] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    } else if (params.mode == 1u) {
        let lap = pread(x + 1, y, z) + pread(x - 1, y, z)
                + pread(x, y + 1, z) + pread(x, y - 1, z)
                + pread(x, y, z + 1) + pread(x, y, z - 1);
        let b = div[gi0].x;
        let h = params.spacing;
        pressure[gi0].x = (lap - h * h * b) * (1.0 / 6.0);
    } else if (params.mode == 2u) {
        let h = params.spacing;
        let gx = (pread(x + 1, y, z) - pread(x - 1, y, z)) / (2.0 * h);
        let gy = (pread(x, y + 1, z) - pread(x, y - 1, z)) / (2.0 * h);
        let gz = (pread(x, y, z + 1) - pread(x, y, z - 1)) / (2.0 * h);
        var v = vel[gi0];
        v.x -= gx;
        v.y -= gy;
        v.z -= gz;
        vel[gi0] = v;
    }
}
