// fluid_advect.wgsl — semi-Lagrangian (MacCormack-corrected) advection of the
// velocity, smoke density and temperature fields on a 3D grid.
//
// Data layout (N^3 cells, y-up):
//   vel[cell] = vec4(ux, uy, uz, pressure)
//   field[cell] = vec4(density, temperature, fuel, 0)
// Ping-pong: this pass reads `in` and writes `out`; the host swaps bindings.

struct Params {
    size: vec4<u32>,
    dt: f32,
    spacing: f32,
    mac: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> vel_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> field_in: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> field_out: array<vec4<f32>>;

fn gidx(x: i32, y: i32, z: i32) -> u32 {
    let n = i32(params.size.x);
    return u32((clamp(z, 0, n - 1) * n + clamp(y, 0, n - 1)) * n + clamp(x, 0, n - 1));
}

fn sample_field(p: vec3<f32>) -> vec4<f32> {
    let c = p - 0.5;
    let i0 = vec3<i32>(floor(c));
    var acc = vec4<f32>(0.0);
    for (var dz: u32 = 0; dz < 2; dz = dz + 1u) {
        for (var dy: u32 = 0; dy < 2; dy = dy + 1u) {
            for (var dx: u32 = 0; dx < 2; dx = dx + 1u) {
                let o = vec3<i32>(i32(dx), i32(dy), i32(dz));
                let fx = select(1.0 - (c.x - f32(i0.x)), c.x - f32(i0.x), dx == 1);
                let fy = select(1.0 - (c.y - f32(i0.y)), c.y - f32(i0.y), dy == 1);
                let fz = select(1.0 - (c.z - f32(i0.z)), c.z - f32(i0.z), dz == 1);
                let w = fx * fy * fz;
                acc += w * field_in[gidx(i0.x + o.x, i0.y + o.y, i0.z + o.z)];
            }
        }
    }
    return acc;
}

fn sample_vel(p: vec3<f32>) -> vec3<f32> {
    let c = p - 0.5;
    let i0 = vec3<i32>(floor(c));
    var acc = vec3<f32>(0.0);
    for (var dz: u32 = 0; dz < 2; dz = dz + 1u) {
        for (var dy: u32 = 0; dy < 2; dy = dy + 1u) {
            for (var dx: u32 = 0; dx < 2; dx = dx + 1u) {
                let o = vec3<i32>(i32(dx), i32(dy), i32(dz));
                let fx = select(1.0 - (c.x - f32(i0.x)), c.x - f32(i0.x), dx == 1);
                let fy = select(1.0 - (c.y - f32(i0.y)), c.y - f32(i0.y), dy == 1);
                let fz = select(1.0 - (c.z - f32(i0.z)), c.z - f32(i0.z), dz == 1);
                let w = fx * fy * fz;
                let v = vel_in[gidx(i0.x + o.x, i0.y + o.y, i0.z + o.z)];
                acc += w * v.xyz;
            }
        }
    }
    return acc;
}

fn backtrace(p: vec3<f32>, dt: f32) -> vec3<f32> {
    var pos = p;
    for (var i: u32 = 0; i < 2; i = i + 1u) {
        pos = p - sample_vel(pos) * dt;
    }
    return clamp(pos, vec3<f32>(0.6), vec3<f32>(params.size.xyz) - 0.6);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (any(g >= params.size.xyz)) { return; }
    let p = vec3<f32>(g) + 0.5;
    let src = backtrace(p, params.dt);

    // advect scalars
    var field_prev = sample_field(src);
    // MacCormack corrective: advect the sampled value forward and clamp
    let fwd = src + sample_vel(src) * params.dt;
    var field_fwd = sample_field(fwd);
    var out_scalar = field_prev + params.mac * (field_prev - field_fwd);
    out_scalar.x = clamp(out_scalar.x, 0.0, 1.5);
    out_scalar.y = max(out_scalar.y, 0.0);
    out_scalar.z = clamp(out_scalar.z, 0.0, 2.0);

    // self-advect velocity
    let v_new = sample_vel(src);

    let gi = gidx(i32(g.x), i32(g.y), i32(g.z));
    vel_out[gi] = vec4<f32>(v_new, out_scalar.x);
    field_out[gi] = vec4<f32>(out_scalar.x, out_scalar.y, out_scalar.z, 0.0);
}
