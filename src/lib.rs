//! HELIOS-RT library: spectral path tracing and 3D fluid dynamics in Rust + WGSL.
//!
//! Modules are layered so the CPU-side math, acceleration structure and scene
//! logic are independently testable without a GPU; the GPU passes orchestrate
//! WGSL compute shaders.

pub mod accel;
pub mod export;
pub mod math;
pub mod scene;
