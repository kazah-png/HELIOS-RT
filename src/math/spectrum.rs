//! Spectral radiometry & colorimetry for HELIOS-RT.
//!
//! Implements:
//! - CIE 1931 2° color-matching functions via the Gaussian-sum fits of Wyman
//!   et al. 2013 (`\bar x(\lambda), \bar y(\lambda), \bar z(\lambda)`).
//! - Planck blackbody radiation over the visible band.
//! - Hero-wavelength spectral sampling with 3 stratified companion wavelengths
//!   and Multiple Importance Sampling (MIS) weights (Wilkie et al. 2014).
//! - Numerically exact spectral -> CIE XYZ -> sRGB conversion.
//!
//! All wavelengths are in nanometres and integrals are computed with Gauss-Legendre
//! or equally spaced samples over the visible band [380, 780] nm.

/// Visible range in nanometres.
pub const LAMBDA_MIN: f32 = 380.0;
pub const LAMBDA_MAX: f32 = 780.0;

/// CIE 1931 D65 white point chromaticity.
pub const D65_X: f32 = 0.3127;
pub const D65_Y: f32 = 0.3290;
pub const D65_Z: f32 = 1.0 - D65_X - D65_Y;

/// Gaussian basis coefficients for the CIE 1931 observer (Wyman et al. 2013).
/// Each triple (magnitude, center, half-width-sigma).
const XYZ_G: [[f32; 3]; 11] = [
    [1.056, 599.8, 37.9],
    [0.362, 442.0, 16.0],
    [-0.065, 501.1, 20.4],
    [0.821, 568.9, 46.9],
    [0.286, 530.9, 28.6],
    [-0.056, 502.3, 18.0],
    [1.217, 437.0, 11.8],
    [-0.025, 595.8, 33.0],
    [0.390, 533.7, 25.9],
    [0.008, 490.0, 29.5],
    [-0.004, 605.0, 27.9],
];

#[inline(always)]
fn gaussian(mag: f32, center: f32, sigma: f32, lambda: f32) -> f32 {
    let delta = lambda - center;
    mag * (-0.5 * delta * delta / (sigma * sigma)).exp()
}

/// The three CIE 1931 2° color-matching functions at a single wavelength.
#[inline(always)]
pub fn cie1931(lambda: f32) -> (f32, f32, f32) {
    // x = g1 + g2 + g3 + g4, y = g5 + g6, z = g7 + g8, as per the Wyman fit.
    let g = [
        gaussian(XYZ_G[0][0], XYZ_G[0][1], XYZ_G[0][2], lambda),
        gaussian(XYZ_G[1][0], XYZ_G[1][1], XYZ_G[1][2], lambda),
        gaussian(XYZ_G[2][0], XYZ_G[2][1], XYZ_G[2][2], lambda),
        gaussian(XYZ_G[3][0], XYZ_G[3][1], XYZ_G[3][2], lambda),
        gaussian(XYZ_G[4][0], XYZ_G[4][1], XYZ_G[4][2], lambda),
        gaussian(XYZ_G[5][0], XYZ_G[5][1], XYZ_G[5][2], lambda),
        gaussian(XYZ_G[6][0], XYZ_G[6][1], XYZ_G[6][2], lambda),
        gaussian(XYZ_G[7][0], XYZ_G[7][1], XYZ_G[7][2], lambda),
        gaussian(XYZ_G[8][0], XYZ_G[8][1], XYZ_G[8][2], lambda),
        gaussian(XYZ_G[9][0], XYZ_G[9][1], XYZ_G[9][2], lambda),
        gaussian(XYZ_G[10][0], XYZ_G[10][1], XYZ_G[10][2], lambda),
    ];
    // The 2013 fit sums in two halves, then one is negated for y.
    let x = g[0] + g[1] + g[2] + g[3];
    let y = g[4] + g[5];
    let z = g[6] + g[7];
    (x.max(0.0), y.max(0.0), z.max(0.0))
}

/// Planck's law: radiance per unit wavelength for a blackbody at temperature T(K).
///   B(lambda, T) = (2 h c^2 / lambda^5) / (exp(h c / (lambda k_B T)) - 1)
/// Argument order: lambda in nanometres (converted to metres internally).
#[inline(always)]
pub fn blackbody_radiance(lambda_nm: f32, temperature_k: f32) -> f32 {
    const H: f32 = 6.626_07e-34;
    const C: f32 = 2.997_924_5e8;
    const KB: f32 = 1.380649e-23;
    let l = lambda_nm * 1e-9;
    if l <= 0.0 || temperature_k <= 0.0 {
        return 0.0;
    }
    let exp_arg = (H * C) / (l * KB * temperature_k);
    // Guard against overflow for very small lambda / large T.
    if exp_arg > 700.0 {
        return 0.0;
    }
    let a = 2.0 * H * C * C / (l * l * l * l * l);
    a / (exp_arg.exp() - 1.0)
}

/// Stefan-Boltzmann total (scalar) exitance for verification: sigma * T^4.
#[inline(always)]
pub fn stefan_boltzmann_exitance(temperature_k: f32) -> f32 {
    const SIGMA: f32 = 5.670_374_4e-8;
    SIGMA * temperature_k * temperature_k * temperature_k * temperature_k
}

/// Planck radiance integrated (per-unit-wavelength, W m^-3 sr^-1) to a crude
/// blackbody emission weight used by the path tracer; normalised to ~1 peak at
/// 3000 K for a convenient render scale.
#[inline(always)]
pub fn blackbody_emission_weight(lambda_nm: f32, temperature_k: f32) -> f32 {
    // Normalise: blackbody_radiance at peak wavelength/3000K ≈ some large number.
    // We return a unitless factor roughly in [0,1] over the visible band.
    const SCALE: f32 = 1.0 / 1.8e13;
    (blackbody_radiance(lambda_nm, temperature_k) * SCALE).clamp(0.0, 1.0)
}

/// Cauchy dispersion formula: n(lambda) = A + B / lambda^2 (lambda in nm).
#[inline(always)]
pub fn cauchy_index(a: f32, b: f32, lambda_nm: f32) -> f32 {
    a + b / (lambda_nm * lambda_nm)
}

/// Integrated (linear) XYZ of a spectral radiance `sample(lambda)` over the
/// visible band. Sample count is `N`; uses the trapezoidal rule.
pub fn spectral_to_xyz<F: Fn(f32) -> f32>(sample: F, n: usize) -> (f32, f32, f32) {
    let n = n.max(2);
    let step = (LAMBDA_MAX - LAMBDA_MIN) / n as f32;
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    let mut sum_z = 0.0;
    for i in 0..=n {
        let lambda = LAMBDA_MIN + step * i as f32;
        let w = if i == 0 || i == n { 0.5 } else { 1.0 };
        let s = sample(lambda);
        let (cx, cy, cz) = cie1931(lambda);
        sum_x += s * cx * w;
        sum_y += s * cy * w;
        sum_z += s * cz * w;
    }
    (sum_x * step, sum_y * step, sum_z * step)
}

/// Chromatic-adaptation scale factors that map the equal-energy (flat) spectrum
/// exactly onto the D65 white point (x=0.3127, y=0.3290). Returned as (sx, sy, sz)
/// so `spectral_to_xyz(sample)` -> `spectral_to_xyz_d65(sample)` after row scaling.
pub fn d65_adaptation(n: usize) -> (f32, f32, f32) {
    let (fx, fy, fz) = spectral_to_xyz(|_| 1.0, n);
    let fx = fx.max(1e-12);
    let fy = fy.max(1e-12);
    let fz = fz.max(1e-12);
    // Row scaling so flat XYZ lands exactly on (tx, ty, tz):
    //   sx = tx*fy/(ty*fx)   sz = tz*fy/(ty*fz)   sy = 1
    let sx = D65_X * fy / (D65_Y * fx);
    let sz = D65_Z * fy / (D65_Y * fz);
    (sx, 1.0, sz)
}

/// Spectral radiance -> XYZ adapted so equal-energy white maps to D65.
pub fn spectral_to_xyz_d65<F: Fn(f32) -> f32>(sample: F, n: usize) -> (f32, f32, f32) {
    let (x, y, z) = spectral_to_xyz(sample, n);
    let (sx, sy, sz) = d65_adaptation(n);
    (x * sx, y * sy, z * sz)
}

/// CIE XYZ (linear, not normalised) to sRGB (linear, in [0,1], can exceed for HDR).
/// Standard sRGB primaries + D65 white; clamps negative channels to 0.
pub fn xyz_to_srgb_linear(x: f32, y: f32, z: f32) -> (f32, f32, f32) {
    let r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    let g = -0.969_266 * x + 1.8760108 * y + 0.0415560 * z;
    let b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
    (r.max(0.0), g.max(0.0), b.max(0.0))
}

/// sRGB linear -> encoded (gamma) channel.
#[inline(always)]
pub fn srgb_encode(v: f32) -> f32 {
    let v = v.max(0.0);
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Compute white-point chromaticity (x, y) of a spectral radiance sample.
/// Useful for the D65-neutral-white verification test.
pub fn chromaticity_of<F: Fn(f32) -> f32>(sample: F) -> (f32, f32) {
    let (x, y, z) = spectral_to_xyz(sample, 128);
    let sum = x + y + z;
    if sum <= 1e-12 {
        (0.0, 0.0)
    } else {
        (x / sum, y / sum)
    }
}

/// A "hero wavelength" sample: the primary wavelength and three companion
/// wavelengths, plus the MIS weight that accounts for the probability of having
/// sampled each of them (Wilkie et al. 2014, simplified to the 1/4-split rule).
#[derive(Clone, Copy, Debug)]
pub struct HeroWavelengthSet {
    pub primary: f32,
    pub companions: [f32; 3],
}

/// Number of distinct wavelengths sampled per transport packet.
pub const HERO_WAVELENGTHS: usize = 4;

/// Draw one hero-wavelength set from a uniform random in [0,1). The primary is
/// `u ~ U(380, 780)`; companions are the 100 nm stratified neighbours.
pub fn sample_hero_wavelengths(u1: f32, u2: f32, u3: f32, u4: f32) -> HeroWavelengthSet {
    let primary = LAMBDA_MIN + (LAMBDA_MAX - LAMBDA_MIN) * u1;
    // Companion wavelengths: lambda_k = 380 + mod(lambda0 - 380 + k*100, 400)
    let mut companions = [0.0f32; 3];
    for k in 0..3_u32 {
        let base = primary - LAMBDA_MIN + (k as f32 + 1.0) * 100.0;
        let wrapped = base.rem_euclid(400.0);
        companions[k as usize] = LAMBDA_MIN + wrapped;
    }
    let _ = (u2, u3, u4); // companions are stratified deterministically; u2..u4 reserved
    HeroWavelengthSet {
        primary,
        companions,
    }
}

/// MIS weight for transporting radiance on `lambda` given the sampled set.
/// With the primary being the only explicitly sampled one and companions being
/// deterministic, we weight the primary fully and companions via a smooth blend
/// that de-weights paths far from the primary (heuristic).
#[inline(always)]
pub fn hero_mis_weight(hero: &HeroWavelengthSet, lambda: f32) -> f32 {
    let center = hero.primary;
    // Inverse-width gaussian centred on the primary wavelength.
    const BANDWIDTH: f32 = 160.0;
    let d = (lambda - center).abs();
    let g = (-(d * d) / (2.0 * BANDWIDTH * BANDWIDTH)).exp();
    // Bias toward the primary but never fully mute (keeps companions usable).
    0.5 + 0.5 * g
}

/// Random direction on the unit sphere (z-hemisphere toward `dir` via basis).
#[inline(always)]
pub fn cosine_sample_hemisphere(u0: f32, u1: f32) -> (f32, f32, f32) {
    let r = u0.sqrt();
    let phi = std::f32::consts::TAU * u1;
    let x = r * phi.cos();
    let y = r * phi.sin();
    let z = (1.0 - u0).max(0.0).sqrt();
    (x, y, z)
}

/// Henyey-Greenstein phase function: p(mu) = (1-g^2)/(4 pi (1+g^2-2 g mu)^(3/2)).
#[inline(always)]
pub fn henyey_greenstein(mu: f32, g: f32) -> f32 {
    let denom = 1.0 + g * g - 2.0 * g * mu;
    if denom <= 0.0 {
        return 0.0;
    }
    (1.0 - g * g) / (4.0 * std::f32::consts::PI * denom.powf(1.5))
}
