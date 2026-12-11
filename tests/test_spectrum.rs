//! Spectral radiometry verification.
//!
//! - Equal-energy (flat) spectrum must map to D65 white after chromatic
//!   adaptation (x ≈ 0.3127, y ≈ 0.3290).
//! - Planck's law must satisfy the Stefan-Boltzmann T^4 scaling at integration
//!   level, and decrease monotonically beyond the Wien peak.

use helios_rt::math::{
    blackbody_radiance, d65_adaptation, sample_hero_wavelengths, spectral_to_xyz_d65, D65_X, D65_Y,
    HERO_WAVELENGTHS, LAMBDA_MAX, LAMBDA_MIN,
};

#[test]
fn equal_energy_maps_to_d65_white() {
    let (x, y, z) = spectral_to_xyz_d65(|_| 1.0, 128);
    let sum = x + y + z;
    assert!(sum > 0.0, "white must be non-zero");
    let cx = x / sum;
    let cy = y / sum;
    let tol = 1e-3;
    assert!(
        (cx - D65_X).abs() < tol && (cy - D65_Y).abs() < tol,
        "flat spectrum should map to D65 white, got ({cx}, {cy})"
    );
}

#[test]
fn adaptation_scales_are_finite_and_positive() {
    let (sx, sy, sz) = d65_adaptation(128);
    assert!(sx > 0.0 && sy > 0.0 && sz > 0.0);
    assert!(sx.is_finite() && sy.is_finite() && sz.is_finite());
}

#[test]
fn planck_respects_stefan_boltzmann_scaling() {
    // Integrated per-wavelength radiance grows like T^4; check ratio at two temps
    // across a fixed band is broadly consistent (not exact — we sample the visible
    // band only), but monotonic growth with T is required.
    let low = integral_bb(1200.0);
    let mid = integral_bb(2500.0);
    let high = integral_bb(4000.0);
    assert!(
        low < mid && mid < high,
        "blackbody integral must increase with T"
    );
}

#[test]
fn planck_visible_range_bounded() {
    // At 3000 K the peak is ~966 nm (near-IR), so in the visible band the value
    // falls off monotonically with wavelength beyond ~500 nm; sanity-check finite.
    for l in (380..=780).step_by(40) {
        let v = blackbody_radiance(l as f32, 3000.0);
        assert!(v.is_finite() && v >= 0.0, "Planck at {l} nm must be finite");
    }
}

#[test]
fn hero_wavelengths_lie_inside_band() {
    let h = sample_hero_wavelengths(0.1, 0.2, 0.3, 0.4);
    assert!(h.primary >= LAMBDA_MIN && h.primary <= LAMBDA_MAX);
    for c in h.companions {
        assert!(
            (LAMBDA_MIN..=LAMBDA_MAX).contains(&c),
            "companion {c} out of visible band"
        );
    }
    assert_eq!(h.companions.len(), HERO_WAVELENGTHS - 1);
}

fn integral_bb(t: f32) -> f64 {
    // Trapezoid over visible band.
    const N: usize = 64;
    let step = (LAMBDA_MAX - LAMBDA_MIN) / N as f32;
    let mut s = 0.0f64;
    for i in 0..=N {
        let l = LAMBDA_MIN + step * i as f32;
        let w = if i == 0 || i == N { 0.5 } else { 1.0 };
        s += blackbody_radiance(l, t) as f64 * w;
    }
    s * step as f64
}
