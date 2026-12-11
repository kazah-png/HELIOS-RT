// common.wgsl — shared RNG, orthonormal bases and spectral helpers for HELIOS-RT.
// PCG32 xsh rng (O'Neill), Duff et al. basis, and Wyman et al. CIE 1931 fits.

// ---------------------------------------------------------------------------
// PCG32 random number generator.
// ---------------------------------------------------------------------------
var<private> pcg_state: u32 = 0x853c49e6u;
var<private> pcg_inc: u32 = 0xda3e39cbu;
var<private> pcg_seq: u32 = 0u;

fn pcg_init(seed: u32) {
    pcg_state = 0u;
    pcg_inc = (seed << 1u) | 1u;
    pcg_seq = seed;
    pcg_next();
    pcg_state += seed;
    pcg_next();
}

// advance to a per-pixel/per-sample state
fn pcg_set_state(s: u32) {
    pcg_seq = s;
    pcg_state = s * 747796405u + 2891336453u;
    pcg_inc = 2891336453u;
}

fn pcg_next() -> u32 {
    let state = pcg_state;
    pcg_state = state * 747796405u + pcg_inc;
    var word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    word = (word >> 22u) ^ word;
    return word;
}

fn rnd() -> f32 {
    return f32(pcg_next() >> 8u) * (1.0 / 16777216.0);
}

fn rnd_range(a: f32, b: f32) -> f32 {
    return a + (b - a) * rnd();
}

// ---------------------------------------------------------------------------
// Constants and spectral helpers shared with the host.
// ---------------------------------------------------------------------------
const LAMBDA_MIN: f32 = 380.0;
const LAMBDA_MAX: f32 = 780.0;

// CIE 1931 2-deg gaussian fits (Wyman et al. 2013). Coeffs: (mag, center, sigma).
fn cie1931(lambda: f32) -> vec3<f32> {
    var x = 0.0;
    var y = 0.0;
    var z = 0.0;

    // x bar: 4 gaussians
    x += 1.056 * exp(-0.5 * pow2(lambda - 599.8) / (37.9 * 37.9));
    x += 0.362 * exp(-0.5 * pow2(lambda - 442.0) / (16.0 * 16.0));
    x += -0.065 * exp(-0.5 * pow2(lambda - 501.1) / (20.4 * 20.4));
    x += 0.821 * exp(-0.5 * pow2(lambda - 568.9) / (46.9 * 46.9));
    // y bar
    y += 0.286 * exp(-0.5 * pow2(lambda - 530.9) / (28.6 * 28.6));
    y += -0.056 * exp(-0.5 * pow2(lambda - 502.3) / (18.0 * 18.0));
    // z bar
    z += 1.217 * exp(-0.5 * pow2(lambda - 437.0) / (11.8 * 11.8));
    z += -0.025 * exp(-0.5 * pow2(lambda - 595.8) / (33.0 * 33.0));
    return vec3<f32>(max(x, 0.0), max(y, 0.0), max(z, 0.0));
}

fn pow2(v: f32) -> f32 { return v * v; }

// Planck: radiance per unit wavelength for blackbody at T.
fn blackbody(lambda_nm: f32, t: f32) -> f32 {
    const H: f32 = 6.62607015e-34;
    const C: f32 = 2.99792458e8;
    const KB: f32 = 1.380649e-23;
    let l = lambda_nm * 1e-9;
    if (l <= 0.0 || t <= 0.0) { return 0.0; }
    let arg = H * C / (l * KB * t);
    if (arg > 700.0) { return 0.0; }
    let a = 2.0 * H * C * C / (l * l * l * l * l);
    return a / (exp(arg) - 1.0);
}

// normalised approx blackbody weight in [0,1] over the visible band
fn blackbody_weight(lambda_nm: f32, t: f32) -> f32 {
    // Recalibrated so flame-core temperatures (2000-4000 K) produce visible
    // thermal emission; the 5600 K area light still clamps to 1.0.
    const SCALE: f32 = 1.0 / 2.4e12;
    return clamp(blackbody(lambda_nm, t) * SCALE, 0.0, 1.0);
}

// Approximate fire color ramp for a glowing soot plume: dark red -> orange ->
// yellow -> warm white as T rises. Keeps volumetric flame visible and warm.
fn fire_color(t: f32) -> vec3<f32> {
    let rt = clamp((t - 900.0) / 800.0, 0.0, 1.0);   // 900..1700 K
    let ot = clamp((t - 1700.0) / 900.0, 0.0, 1.0);  // 1700..2600 K
    let yt = clamp((t - 2600.0) / 1300.0, 0.0, 1.0); // 2600..3900 K
    let r = 0.5 + 0.5 * rt + 0.5 * ot + 0.3 * yt;
    let g = 0.15 * rt + 0.75 * ot + 0.85 * yt;
    let b = 0.05 * ot + 0.5 * yt;
    return vec3<f32>(r, g, b);
}

// Cauchy dispersion index: n(lambda) = A + B / lambda^2 (nm)
fn cauchy_index(a: f32, b: f32, lambda_nm: f32) -> f32 {
    return max(a + b / (lambda_nm * lambda_nm), 1.0);
}

// ---------------------------------------------------------------------------
// Orthonormal basis (Duff et al. 2017) from a normal.
// ---------------------------------------------------------------------------
struct Basis {
    t: vec3<f32>,
    b: vec3<f32>,
    n: vec3<f32>,
};
fn make_basis(n: vec3<f32>) -> Basis {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.999);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return Basis(t, b, n);
}

fn cosine_sample_hemisphere(u0: f32, u1: f32) -> vec3<f32> {
    let r = sqrt(u0);
    let phi = 6.2831853 * u1;
    return vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(1.0 - u0, 0.0)));
}

// Henyey-Greenstein phase function.
fn henyey_greenstein(mu: f32, g: f32) -> f32 {
    let denom = 1.0 + g * g - 2.0 * g * mu;
    if (denom <= 0.0) { return 0.0; }
    return (1.0 - g * g) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

// Schlick Fresnel for dielectrics.
fn fresnel_schlick(cos_theta: f32, r0: f32) -> f32 {
    let c = 1.0 - clamp(cos_theta, 0.0, 1.0);
    return r0 + (1.0 - r0) * c * c * c * c * c;
}

fn reflect(d: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    return d - 2.0 * dot(d, n) * n;
}

// Möller–Trumbore triangle intersection; returns t in (tmin,tmax] or -1.
fn tri_intersect(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, ro: vec3<f32>, rd: vec3<f32>, tmin: f32, tmax: f32) -> f32 {
    let e1 = b - a;
    let e2 = c - a;
    let p = cross(rd, e2);
    let det = dot(e1, p);
    if (abs(det) < 1e-9) { return -1.0; }
    let inv_det = 1.0 / det;
    let tv = ro - a;
    let u = dot(tv, p) * inv_det;
    if (u < 0.0 || u > 1.0) { return -1.0; }
    let q = cross(tv, e1);
    let v = dot(rd, q) * inv_det;
    if (v < 0.0 || u + v > 1.0) { return -1.0; }
    let t = dot(e2, q) * inv_det;
    if (t > tmin && t < tmax) { return t; }
    return -1.0;
}

fn refract(uv: vec3<f32>, n: vec3<f32>, eta: f32) -> vec3<f32> {
    var neg = n;
    var e = eta;
    var w = dot(uv, n);
    if (w < 0.0) {
        e = 1.0 / eta;
        neg = -n;
        w = -w;
    }
    let k = 1.0 - e * e * (1.0 - w * w);
    if (k < 0.0) { return vec3<f32>(0.0, 0.0, 0.0); }
    return e * uv - (e * w + sqrt(k)) * neg;
}
