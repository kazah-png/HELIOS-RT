//! Spectral path tracer pass orchestration helper.

use crate::gpu::context::GpuContext;

/// Dispatch a full-screen pass for `width x height`, one workgroup per 8x8 tile.
pub fn dispatch_pathtrace(
    ctx: &GpuContext,
    pipeline: &wgpu::ComputePipeline,
    bg: &wgpu::BindGroup,
    width: u32,
    height: u32,
) {
    let wg = 8;
    let x = width.div_ceil(wg);
    let y = height.div_ceil(wg);
    crate::gpu::context::run_dispatch(ctx, pipeline, bg, x, y, 1);
}
