// fluid_forces.wgsl — buoyancy, vorticity confinement and combustion heat source.
// Reads the advected field and velocity, applies body forces, writes velocity.

struct Params {
    size: vec4<u32>,
    dt: f32,
    spacing: f32,
    _pad: f32,
    buoy_alpha: f32,
    buoy_beta: f32,
    vort_eps: f32,
    fuel_burn: f32,
    temp_amb: f32,
    temp_flame: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> vel_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> field_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> vel_out: array<vec4<f32>>;

fn gi(x: i32, y: i32, z: i32) -> u32 {
    let n = i32(params.size.x);
    let X = clamp(x, 0, n - 1);
    let Y = clamp(y, 0, n - 1);
    let Z = clamp(z, 0, n - 1);
    return u32((Z * n + Y) * n + X);
}

fn velAt(x: i32, y: i32, z: i32) -> vec3<f32> {
    return vel_in[gi(x, y, z)].xyz;
}

fn fieldAt(x: i32, y: i32, z: i32) -> vec4<f32> {
    return field_in[gi(x, y, z)];
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (any(g >= params.size.xyz)) { return; }
    let i = vec3<i32>(g);
    let x = i.x;
    let y = i.y;
    let z = i.z;

    var v = vel_in[gi(x, y, z)].xyz;
    let f = field_in[gi(x, y, z)];

    // curl = grad x v
    // dvy/dx - dvx/dy, etc.
    let cx = (velAt(x, y + 1, z).z - velAt(x, y - 1, z).z)
           - (velAt(x, y, z + 1).y - velAt(x, y, z - 1).y);
    let cy = (velAt(x, y, z + 1).x - velAt(x, y, z - 1).x)
           - (velAt(x + 1, y, z).z - velAt(x - 1, y, z).z);
    let cz = (velAt(x + 1, y, z).y - velAt(x - 1, y, z).y)
           - (velAt(x, y + 1, z).x - velAt(x, y - 1, z).x);
    let curl = vec3<f32>(cx, cy, cz);

    // vorticity confinement (simplified): F = eps * (x_hat x curl)
    let conf = params.vort_eps * cross(vec3<f32>(1.0, 0.0, 0.0), curl);

    // buoyancy: alpha*T - beta*density, applied along +y
    var force = vec3<f32>(0.0, params.buoy_alpha * f.y - params.buoy_beta * f.x, 0.0);
    force += conf;

    // combustion: where fuel>0 and hot, raise temperature
    let heat = params.fuel_burn * f.z * step(900.0, f.y);

    v += force * params.dt;

    vel_out[gi(x, y, z)] = vec4<f32>(v, 0.0);
    // write back heated field into vel_out.w (host reads this channel to update field)
    vel_out[gi(x, y, z)].w = f.y + heat * params.dt;
}
