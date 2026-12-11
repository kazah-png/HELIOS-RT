//! Scene construction and material models.

pub mod cornell_fluid;
pub mod material;

pub use cornell_fluid::Scene;
pub use material::{
    fresnel_schlick, ggx_d, ggx_smith, Material, MaterialKind,
};
