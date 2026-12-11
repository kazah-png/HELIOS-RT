//! WGPU context: adapter/device creation and small helpers for building compute
//! pipelines, bind-group layouts, buffers and running dispatches.

use wgpu::{Backends, Instance, InstanceDescriptor};

pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter: wgpu::Adapter,
    pub adapter_info: wgpu::AdapterInfo,
}

/// Create a WGPU instance (headless or windowed).
pub fn create_instance() -> Instance {
    Instance::new(&InstanceDescriptor {
        backends: Backends::all(),
        ..Default::default()
    })
}

/// Adapter/device for headless compute (no output surface).
pub fn init() -> Result<GpuContext, String> {
    init_for(&create_instance(), None)
}

/// Choose a backend (Vulkan/DX12, or the best available), pick a discrete GPU
/// when present, and create a device with the limits we need for 3D compute.
/// When `surface` is supplied, the adapter is required to be compatible with it.
pub fn init_for(
    instance: &Instance,
    surface: Option<&wgpu::Surface>,
) -> Result<GpuContext, String> {
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: surface,
        force_fallback_adapter: false,
    }))
    .ok_or_else(|| "no compatible GPU adapter (Vulkan/DX12/Metal) found".to_string())?;
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("helios-rt"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
        },
        None,
    ))
    .map_err(|e| format!("device request failed: {e}"))?;
    let adapter_info = adapter.get_info();
    Ok(GpuContext {
        device,
        queue,
        adapter,
        adapter_info,
    })
}

/// Combine several WGSL sources in order (used by the path tracer pipeline).
pub fn shader_combine(names: &[&str]) -> Result<String, String> {
    let mut out = String::new();
    for n in names {
        out.push_str(
            &std::fs::read_to_string(std::path::Path::new("shaders").join(*n))
                .map_err(|e| format!("read {n}: {e}"))?,
        );
        out.push('\n');
    }
    Ok(out)
}

pub fn create_compute_pipeline(
    ctx: &GpuContext,
    label: &str,
    source: &str,
    layout: Option<&wgpu::PipelineLayout>,
    entry: &str,
) -> Result<wgpu::ComputePipeline, String> {
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: Default::default(),
        });
    Ok(pipeline)
}

/// Build a bind-group layout with a uniform at binding 0 and `n` storage buffers.
pub fn make_storage_layout(
    ctx: &GpuContext,
    label: &str,
    uniform: bool,
    n: u32,
) -> wgpu::BindGroupLayout {
    let mut entries: Vec<wgpu::BindGroupLayoutEntry> = Vec::new();
    if uniform {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }
    let base = u32::from(uniform);
    for i in 0..n {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: base + i,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }
    ctx.device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &entries,
        })
}

pub fn make_pipeline_layout(
    ctx: &GpuContext,
    label: &str,
    bg: &wgpu::BindGroupLayout,
) -> wgpu::PipelineLayout {
    ctx.device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[bg],
            push_constant_ranges: &[],
        })
}

pub fn make_storage_buffer(ctx: &GpuContext, label: &str, size: u64) -> wgpu::Buffer {
    ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

/// Reads a storage buffer back to the CPU (blocking).
pub fn read_buffer_blocking(ctx: &GpuContext, buf: &wgpu::Buffer, size: u64) -> Vec<u8> {
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(buf, 0, &staging, 0, size);
    ctx.queue.submit(Some(encoder.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().map_err(|_| ()).ok();
    let data = slice.get_mapped_range().to_vec();
    staging.unmap();
    data
}

pub fn run_dispatch(
    ctx: &GpuContext,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    x: u32,
    y: u32,
    z: u32,
) {
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(x, y, z);
    }
    ctx.queue.submit(Some(encoder.finish()));
}

#[allow(dead_code)]
pub fn adapter_name(info: &wgpu::AdapterInfo) -> &str {
    &info.name
}
