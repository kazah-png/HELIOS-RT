//! Thin orchestration helpers for the 3D Navier-Stokes compute passes.
//! The heavy bind-group construction lives in `main.rs` (the binary holds the
//! buffers); these helpers keep the per-step dispatch concise.

use wgpu::ComputePipeline;
use crate::gpu::context::GpuContext;

/// Grid dispatch size derived from the requested grid dims.
pub fn dispatch_for(size: u32, wg: u32) -> u32 {
    (size + wg - 1) / wg
}

/// Run the advection pass at grid resolution `size`.
pub fn dispatch_advect(
    ctx: &GpuContext,
    pipeline: &ComputePipeline,
    bg: &wgpu::BindGroup,
    size: u32,
) {
    let wg = 4;
    let d = dispatch_for(size, wg);
    crate::gpu::context::run_dispatch(ctx, pipeline, bg, d, d, d);
}

/// Run the forces pass.
pub fn dispatch_forces(
    ctx: &GpuContext,
    pipeline: &ComputePipeline,
    bg: &wgpu::BindGroup,
    size: u32,
) {
    let d = dispatch_for(size, 4);
    crate::gpu::context::run_dispatch(ctx, pipeline, bg, d, d, d);
}

/// Run one projection mode (0=init,1=jacobi,2=subtract) at grid size.
pub fn dispatch_project(
    ctx: &GpuContext,
    pipeline: &ComputePipeline,
    bg: &wgpu::BindGroup,
    size: u32,
) {
    let d = dispatch_for(size, 4);
    crate::gpu::context::run_dispatch(ctx, pipeline, bg, d, d, d);
}
