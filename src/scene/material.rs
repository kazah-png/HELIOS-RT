//! Physically based materials for HELIOS-RT.
//!
//! Material types are emitted as flat data into GPU storage buffers and also used
//! on the CPU side for computing shading constants. We model:
//! - Diffuse (Lambert).
//! - Microfacet conductor (GGX) using complex Fresnel reflection.
//! - Cauchy-dispersive dielectric (glass/prism) where the index n(lambda) varies.
//! - Pure emitter (e.g., area lights and the fluid blackbody surface).
//!
//! Frequencies are handled spectrally: shading is evaluated at the ray-carried
//! wavelength `lambda_nm`, so dispersion falls out naturally.

/// Material index constant (matches the GPU storage layout).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Material {
    /// Packed type tag: 0 diffuse, 1 conductor, 2 dielectric, 3 emitter.
    pub kind: u32,
    /// RGB-ish base color packed into 3 floats (used by diffuse/emitter).
    pub base_x: f32,
    pub base_y: f32,
    pub base_z: f32,
    /// GGX alpha (roughness) for specular surfaces.
    pub roughness: f32,
    /// Cauchy dispersion terms A and B (index = A + B/lambda^2, lambda in nm).
    pub cauchy_a: f32,
    pub cauchy_b: f32,
    /// Complex index-of-refraction (real, imag) for conductors.
    pub ior_real: f32,
    pub ior_imag: f32,
    /// Index of refraction outside the medium (e.g., 1.0 air).
    pub ior_outside: f32,
    /// Emission temperature (K) for emitter materials that model blackbodies.
    pub emission_temp: f32,
}

#[derive(Clone, Copy, Debug)]
pub enum MaterialKind {
    Diffuse,
    Conductor,
    Dielectric,
    Emitter,
}

impl Material {
    pub fn diffuse(x: f32, y: f32, z: f32) -> Self {
        Self {
            kind: 0,
            base_x: x,
            base_y: y,
            base_z: z,
            roughness: 1.0,
            ..Default::default()
        }
    }
    pub fn conductor(base_x: f32, base_y: f32, base_z: f32, rough: f32, n: f32, k: f32) -> Self {
        Self {
            kind: 1,
            base_x,
            base_y,
            base_z,
            roughness: rough.max(0.02),
            ior_real: n,
            ior_imag: k,
            ..Default::default()
        }
    }
    pub fn cauchy_glass(a: f32, b: f32, ior_outside: f32) -> Self {
        Self {
            kind: 2,
            base_x: 1.0,
            base_y: 1.0,
            base_z: 1.0,
            cauchy_a: a,
            cauchy_b: b,
            roughness: 0.0,
            ior_outside,
            ..Default::default()
        }
    }
    pub fn emitter(x: f32, y: f32, z: f32, temp: f32) -> Self {
        Self {
            kind: 3,
            base_x: x,
            base_y: y,
            base_z: z,
            emission_temp: temp.max(1.0),
            ..Default::default()
        }
    }
    pub fn kind(&self) -> MaterialKind {
        match self.kind {
            1 => MaterialKind::Conductor,
            2 => MaterialKind::Dielectric,
            3 => MaterialKind::Emitter,
            _ => MaterialKind::Diffuse,
        }
    }
    /// Cauchy refractive index at a wavelength in nanometres.
    #[inline(always)]
    pub fn refractive_index(&self, lambda_nm: f32) -> f32 {
        let n = self.cauchy_a + self.cauchy_b / (lambda_nm * lambda_nm);
        n.max(1.0)
    }
}

/// GGX normal distribution function: D(h) = alpha^2 / (pi * ((n.h)^2 (a^2-1)+1)^2).
#[inline(always)]
pub fn ggx_d(nh: f32, alpha: f32) -> f32 {
    let a = alpha * alpha;
    let denom = nh * nh * (a - 1.0) + 1.0;
    a / (std::f32::consts::PI * denom * denom)
}

/// Smith height-correlated masking-shadowing for GGX (Schlick-GGX form).
#[inline(always)]
pub fn ggx_smith(nv: f32, nl: f32, alpha: f32) -> f32 {
    let ggx = |x: f32| -> f32 {
        let a = alpha * alpha;
        let x2 = x * x;
        (2.0 * x) / (x + (a + (1.0 - a) * x2).sqrt())
    };
    ggx(nv) * ggx(nl)
}

/// Fresnel reflection factor with a real IOR (Schlick).
#[inline(always)]
pub fn fresnel_schlick(cos_theta: f32, ior_from: f32, ior_to: f32) -> f32 {
    let f0 = ((ior_from - ior_to) / (ior_from + ior_to)).powi(2);
    let c = (1.0 - cos_theta).clamp(0.0, 1.0);
    f0 + (1.0 - f0) * c * c * c * c * c
}
