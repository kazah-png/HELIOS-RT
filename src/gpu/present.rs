//! Full-screen presentation pass for the windowed viewer.
//!
//! Reads the accumulated path-tracer image (a RGBA32F storage buffer) and
//! tone-maps it straight onto the swapchain texture, so what you see in the
//! window matches exactly what the headless PNG exporter writes.

use super::context::GpuContext;

pub struct Presenter {
    pub pipeline: wgpu::RenderPipeline,
    params: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

impl Presenter {
    /// Build the present pipeline, its bind group (uniform params + image) and
    /// upload the view/sample metadata.
    pub fn new(
        ctx: &GpuContext,
        out_img: &wgpu::Buffer,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Result<Presenter, String> {
        let src = super::context::shader_combine(&["present.wgsl"])?;
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("present"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });

        let layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("present_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("present_pl"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });

        let pipeline = ctx
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("present_pipe"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: Default::default(),
            });

        // uniform params (view_res + sample count) + image storage
        let params = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present_params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("present_bg"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &params,
                        offset: 0,
                        size: None,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: out_img,
                        offset: 0,
                        size: None,
                    }),
                },
            ],
        });

        let p = Presenter {
            pipeline,
            params,
            bg,
        };
        p.update(ctx, width, height, 1);
        Ok(p)
    }

    /// Upload the current view size and accumulated sample count.
    pub fn update(&self, ctx: &GpuContext, width: u32, height: u32, samples: u32) {
        let mut d = [0u8; 16];
        d[0..4].copy_from_slice(&width.to_le_bytes());
        d[4..8].copy_from_slice(&height.to_le_bytes());
        d[8..12].copy_from_slice(&samples.to_le_bytes());
        ctx.queue.write_buffer(&self.params, 0, &d);
    }

    /// Draw the tone-mapped image into a swapchain texture view.
    pub fn draw(&self, ctx: &GpuContext, target_view: &wgpu::TextureView, clear: bool) {
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("present_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: if clear {
                        wgpu::LoadOp::Clear(wgpu::Color::BLACK)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        rp.set_pipeline(&self.pipeline);
        rp.set_bind_group(0, &self.bg, &[]);
        rp.draw(0..3, 0..1);
        drop(rp);
        ctx.queue.submit(Some(enc.finish()));
    }
}

#[allow(dead_code)]
pub fn _keep(_: &wgpu::BindGroupLayout) {}
