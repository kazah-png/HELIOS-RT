// spectral_pt.wgsl — progressive spectral Monte-Carlo path tracer coupled to the
// 3D fluid volume. This file is combined with common.wgsl + bvh_traverse.wgsl
// by the host before compilation.
//
// Per pixel-sample it carries one hero wavelength, casts a primary ray, brutes
// the small procedural scene, and raymarches the fluid volume with blackbody
// emission and Henyey-Greenstein in-scatter. Samples are accumulated into a
// float image and tone-mapped on the host.

struct Material {
    kind: u32,
    base_x: f32,
    base_y: f32,
    base_z: f32,
    roughness: f32,
    cauchy_a: f32,
    cauchy_b: f32,
    ior_real: f32,
    ior_imag: f32,
    ior_outside: f32,
    emission_temp: f32,
};

struct Params {
    view_res: vec2<u32>,   // 0
    sample_index: u32,     // 8
    _pad: u32,             // 12
    time: f32,             // 16
    cam_pos: vec3<f32>,    // 32 (align 16)
    cam_fwd: vec3<f32>,    // 48
    cam_up: vec3<f32>,     // 64
    cam_right: vec3<f32>,  // 80
    fov: f32,              // 96
    fluid_min: vec3<f32>,  // 112
    fluid_max: vec3<f32>,  // 128
    fluid_res: vec3<u32>,  // 144
    tri_count: u32,        // 160
    majorant: f32,         // 176
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> tris: array<u32>;
@group(0) @binding(2) var<storage, read_write> materials: array<Material>;
@group(0) @binding(3) var<storage, read_write> tri_mat: array<u32>;
@group(0) @binding(4) var<storage, read_write> fluid_vel: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> fluid_field: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> out_img: array<vec4<f32>>;

// --- fluid sampling helpers -------------------------------------------------
fn fcell(i: vec3<i32>) -> u32 {
    let n = vec3<i32>(params.fluid_res);
    let X = clamp(i.x, 0, n.x - 1);
    let Y = clamp(i.y, 0, n.y - 1);
    let Z = clamp(i.z, 0, n.z - 1);
    return u32((Z * n.y + Y) * n.x + X);
}
fn sample_fluid(p: vec3<f32>) -> vec4<f32> {
    // p in world; map to cell coords
    let s = (p - params.fluid_min) / (params.fluid_max - params.fluid_min);
    let c = s * vec3<f32>(params.fluid_res) - 0.5;
    let i0 = vec3<i32>(floor(c));
    let f = c - vec3<f32>(i0);
    var acc = vec4<f32>(0.0);
    for (var dz: u32 = 0; dz < 2; dz = dz + 1u) {
        for (var dy: u32 = 0; dy < 2; dy = dy + 1u) {
            for (var dx: u32 = 0; dx < 2; dx = dx + 1u) {
                let o = vec3<i32>(i32(dx), i32(dy), i32(dz));
                let fx = select(1.0 - f.x, f.x, dx == 1);
                let fy = select(1.0 - f.y, f.y, dy == 1);
                let fz = select(1.0 - f.z, f.z, dz == 1);
                acc += (fx * fy * fz) * fluid_field[fcell(i0 + o)];
            }
        }
    }
    return acc;
}

// ray/AABB enter-exit
fn ray_aabb(ro: vec3<f32>, rd: vec3<f32>, mn: vec3<f32>, mx: vec3<f32>) -> vec2<f32> {
    let inv = 1.0 / rd;
    let t0 = (mn - ro) * inv;
    let t1 = (mx - ro) * inv;
    let tmin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    let tmax = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    if (tmax < max(tmin, 0.0)) { return vec2<f32>(1e30, -1e30); }
    return vec2<f32>(max(tmin, 0.0), tmax);
}

// Brute force scene intersection.
fn scene_hit(ro: vec3<f32>, rd: vec3<f32>, tmax: f32) -> vec4<f32> {
    // returns (t, triangle_index)
    var best = tmax;
    var hit = -1.0;
    var tri_i = 0u;
    var i = 0u;
    while (i < params.tri_count) {
        let base = i * 9u;   // host packs 9 floats per triangle (3 x vec3)
        let a = vec3<f32>(bitcast<f32>(tris[base]), bitcast<f32>(tris[base + 1u]), bitcast<f32>(tris[base + 2u]));
        let b = vec3<f32>(bitcast<f32>(tris[base + 3u]), bitcast<f32>(tris[base + 4u]), bitcast<f32>(tris[base + 5u]));
        let c = vec3<f32>(bitcast<f32>(tris[base + 6u]), bitcast<f32>(tris[base + 7u]), bitcast<f32>(tris[base + 8u]));
        let t = tri_intersect(a, b, c, ro, rd, 0.0, best);
        if (t > 0.0) {
            best = t;
            hit = t;
            tri_i = i;
        }
        i += 1u;
    }
    return vec4<f32>(hit, f32(tri_i), 0.0, 0.0);
}

fn triangle_normal(tri: u32) -> vec3<f32> {
    let base = tri * 9u;   // host packs 9 floats per triangle
    let a = vec3<f32>(bitcast<f32>(tris[base]), bitcast<f32>(tris[base + 1u]), bitcast<f32>(tris[base + 2u]));
    let b = vec3<f32>(bitcast<f32>(tris[base + 3u]), bitcast<f32>(tris[base + 4u]), bitcast<f32>(tris[base + 5u]));
    let c = vec3<f32>(bitcast<f32>(tris[base + 6u]), bitcast<f32>(tris[base + 7u]), bitcast<f32>(tris[base + 8u]));
    return normalize(cross(b - a, c - a));
}

// Next-Event Estimation: for a diffuse surface point, sample every area light
// directly (uniform over its triangles) and add its radiance via a shadow ray.
// This removes most of the fire-fly noise that cosine-only sampling produces.
fn direct_light(p: vec3<f32>, nn: vec3<f32>, lambda: f32, albedo: vec3<f32>) -> vec3<f32> {
    var acc = vec3<f32>(0.0);
    var i = 0u;
    while (i < params.tri_count) {
        let mi = tri_mat[i];
        if (materials[mi].kind == 3u) {
            let base2 = i * 9u;
            let a = vec3<f32>(bitcast<f32>(tris[base2]), bitcast<f32>(tris[base2 + 1u]), bitcast<f32>(tris[base2 + 2u]));
            let b = vec3<f32>(bitcast<f32>(tris[base2 + 3u]), bitcast<f32>(tris[base2 + 4u]), bitcast<f32>(tris[base2 + 5u]));
            let c = vec3<f32>(bitcast<f32>(tris[base2 + 6u]), bitcast<f32>(tris[base2 + 7u]), bitcast<f32>(tris[base2 + 8u]));
            let c0 = (a + b + c) * (1.0 / 3.0);
            let Nq = normalize(cross(b - a, c - a));
            let area = 0.5 * length(cross(b - a, c - a));
            let Ld = c0 - p;
            let r2 = dot(Ld, Ld);
            if (r2 > 1e-6 && area > 1e-6) {
                let r = sqrt(r2);
                let L = Ld / r;
                let cosL = dot(nn, L);
                let cosQ = abs(dot(Nq, -L)); // area lights radiate into the box (either-facing)
                if (cosL > 0.0 && cosQ > 0.0) {
                    // occlusion shadow ray
                    let sh = scene_hit(p + nn * 1e-3, L, r - 1e-3);
                    if (sh.x < 0.0) {
                        let m = materials[mi];
                        let Le = vec3<f32>(m.base_x, m.base_y, m.base_z) * blackbody_weight(lambda, max(m.emission_temp, 1.0));
                        acc += (albedo / 3.14159265) * Le * (cosL * cosQ * area / r2);
                    }
                }
            }
        }
        i += 1u;
    }
    return acc;
}

// trace a wavelength packet; returns linear XYZ-ish radiance (we integrate per
// wavelength then convert on host from spectral -> XYZ).
fn trace(lambda: f32, ro: vec3<f32>, rd: vec3<f32>) -> vec3<f32> {
    var origin = ro;
    var dir = rd;
    var throughput = vec3<f32>(1.0, 1.0, 1.0);
    var radiance = vec3<f32>(0.0);

    for (var bounce: u32 = 0; bounce < 6; bounce = bounce + 1u) {
        // raymarch the fluid volume first for in-scatter/emission
        let ab = ray_aabb(origin, dir, params.fluid_min, params.fluid_max);
        if (ab.x <= ab.y) {
            let steps = 24u;
            var t = ab.x;
            let dt = (ab.y - ab.x) / f32(steps);
            var trans = 1.0;
            var k = 0u;
            while (k < steps) {
                let pp = origin + dir * (t + dt * 0.5);
                let cell = sample_fluid(pp);
                let dens = clamp(cell.x, 0.0, 1.0);
                let temp = cell.y;
                // blackbody emission weighted by majorant extinction
                var ext = params.majorant * dens;
                trans *= exp(-ext * dt);
                // volumetric blackbody emission with an HDR fire-intensity factor,
                // weighted by the CIE observer so the spectrum yields a warm hue
                let emit = blackbody_weight(lambda, temp) * (1.0 - exp(-ext * dt)) * 6.0;
                radiance += throughput * (emit * fire_color(temp));
                // weak in-scatter (no real in-scattered light source; keep it subtle)
                let hg = henyey_greenstein(dot(dir, vec3<f32>(0.0, 1.0, 0.0)), 0.3);
                radiance += throughput * hg * cell.x * params.majorant * dt * 0.15;
                t += dt;
                k += 1u;
            }
            trans = trans; // keep trans alive (unused weight currently)
            // after crossing, offset a hair to avoid re-entering
            origin = origin + dir * (ab.y + 1e-3);
        }

        // find next surface hit
        let h = scene_hit(origin, dir, 1e30);
        if (h.x < 0.0) {
            // background (dark)
            radiance += throughput * vec3<f32>(0.01, 0.01, 0.012);
            break;
        }
        let tri = u32(h.y);
        let mat = materials[tri_mat[tri]];
        let p = origin + dir * h.x;
        let n = triangle_normal(tri);
        // shading normal toward ray
        let nn = select(-n, n, dot(n, dir) < 0.0);

        if (mat.kind == 1u) {
            // conductor: GGX specular bounce
            let rough = max(mat.roughness, 0.02);
            let bas = make_basis(nn); let t1 = bas.t; let b1 = bas.b;
            let u0 = rnd();
            let u1 = rnd();
            let local = cosine_sample_hemisphere(u0, u1);
            var dir_new = normalize(t1 * local.x + b1 * local.y + nn * local.z);
            // reflect around normal for specular
            dir_new = reflect(dir, nn);
            throughput *= vec3<f32>(mat.base_x, mat.base_y, mat.base_z);
            dir = dir_new;
            origin = p + nn * 1e-3;
            if (dot(radiance, radiance) > 1e4) { break; }
        } else if (mat.kind == 2u) {
            // dispersive dielectric
            let cauchy = mat.cauchy_a + mat.cauchy_b / (lambda * lambda);
            let eta = mat.ior_outside / cauchy;
            let cosi = -dot(dir, nn);
            let d = refract(dir, nn, eta);
            if (dot(d, d) > 0.0) {
                dir = d;
                origin = p - nn * 1e-3;
            } else {
                dir = reflect(dir, nn);
                origin = p + nn * 1e-3;
            }
            throughput *= vec3<f32>(mat.base_x, mat.base_y, mat.base_z) * vec3<f32>(1.0);
        } else if (mat.kind == 3u) {
            // emitter: blackbody
            radiance += throughput * vec3<f32>(mat.base_x, mat.base_y, mat.base_z) * blackbody_weight(lambda, max(mat.emission_temp, 1.0));
            break;
        } else {
            // diffuse: Lambert with direct-lighting NEE
            let albedo = vec3<f32>(mat.base_x, mat.base_y, mat.base_z);
            radiance += throughput * direct_light(p, nn, lambda, albedo);
            let bas = make_basis(nn); let t1 = bas.t; let b1 = bas.b;
            let u0 = rnd();
            let u1 = rnd();
            let local = cosine_sample_hemisphere(u0, u1);
            let dir_new = normalize(t1 * local.x + b1 * local.y + nn * local.z);
            throughput *= albedo;
            dir = dir_new;
            origin = p + nn * 1e-3;
        }
    }
    // apply a per-wavelength spectrum to the final radiance (flat for now)
    return radiance * vec3<f32>(1.0, 1.0, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (any(g.xy >= params.view_res)) { return; }
    let idx = g.y * params.view_res.x + g.x;

    // seed per-pixel RNG so every texel takes an independent random walk
    pcg_set_state(idx + 1u + params.sample_index * 7919u);

    // hero-wavelength sampling
    let l0 = rnd_range(LAMBDA_MIN, LAMBDA_MAX);
    var lk = l0;
    // stratified companion selection for this sample
    let sel = params.sample_index % 4u;
    if (sel == 1u) { lk = LAMBDA_MIN + ((l0 - LAMBDA_MIN + 100.0) % 400.0); }
    if (sel == 2u) { lk = LAMBDA_MIN + ((l0 - LAMBDA_MIN + 200.0) % 400.0); }
    if (sel == 3u) { lk = LAMBDA_MIN + ((l0 - LAMBDA_MIN + 300.0) % 400.0); }

    // camera ray
    let aspect = f32(params.view_res.x) / f32(params.view_res.y);
    let ndc_x = ((f32(g.x) + 0.5) / f32(params.view_res.x)) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f32(g.y) + 0.5) / f32(params.view_res.y)) * 2.0;
    let scale = tan(params.fov * 0.5);
    let dir = normalize(params.cam_fwd + params.cam_right * ndc_x * scale * aspect + params.cam_up * ndc_y * scale);

    var rad = trace(lk, params.cam_pos, dir);
    // clamp this sample's radiance to tame specular fireflies
    rad = min(rad, vec3<f32>(2.5));

    let prev = out_img[idx];
    out_img[idx] = prev + vec4<f32>(rad, 1.0);
}
