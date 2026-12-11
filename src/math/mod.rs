//! Math utilities for HELIOS-RT: linear algebra and spectral radiometry.

pub mod spectrum;
pub mod vec;

pub use spectrum::{
    blackbody_emission_weight, blackbody_radiance, cauchy_index, cie1931,
    cosine_sample_hemisphere, d65_adaptation, henyey_greenstein, hero_mis_weight,
    sample_hero_wavelengths, spectral_to_xyz, spectral_to_xyz_d65, srgb_encode,
    stefan_boltzmann_exitance, xyz_to_srgb_linear, HeroWavelengthSet, D65_X, D65_Y,
    HERO_WAVELENGTHS, LAMBDA_MAX, LAMBDA_MIN,
};
pub use vec::{AABB, Mat4, Ray, Vec3, Vec4};
