//! HELIOS-RT binary. Primary mode is a headless render/benchmark CLI:
//!   helios-rt --headless --width 384 --height 384 --samples 128 --frames 4
//!            --grid 32 --out render.png
//! A winit windowed viewer is planned; the headless path is the verified one.

mod export;
mod gpu;

use wgpu::util::DeviceExt;

use helios_rt::scene::Scene;

#[derive(Clone)]
struct Opts {
    headless: bool,
    width: u32,
    height: u32,
    samples: u32,
    frames: u32,
    grid: u32,
    out: String,
}
impl Default for Opts {
    fn default() -> Self {
        Self { headless: false, width: 384, height: 384, samples: 32, frames: 4, grid: 24, out: "output.png".into() }
    }
}
fn parse_args() -> Opts {
    let mut o = Opts::default();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--headless" => o.headless = true,
            "--width" => if let Some(v) = it.next() { o.width = v.parse().unwrap_or(o.width) },
            "--height" => if let Some(v) = it.next() { o.height = v.parse().unwrap_or(o.height) },
            "--samples" => if let Some(v) = it.next() { o.samples = v.parse().unwrap_or(o.samples) },
            "--frames" => if let Some(v) = it.next() { o.frames = v.parse().unwrap_or(o.frames) },
            "--grid" => if let Some(v) = it.next() { o.grid = v.parse().unwrap_or(o.grid) },
            "--out" => if let Some(v) = it.next() { o.out = v },
            _ => {}
        }
    }
    o
}

fn main() {
    let opts = parse_args();
    if !opts.headless {
        println!("HELIOS-RT v0.1\nWindowed viewer is planned; run with --headless for the verified render path.");
        println!("  helios-rt --headless --samples 128 --frames 4 --out render.png");
        std::process::exit(0);
    }
    match run_headless(opts.clone()) {
        Ok(()) => println!("HELIOS-RT: render written to {}", opts.out),
        Err(e) => {
            eprintln!("HELIOS-RT error: {e}");
            std::process::exit(1);
        }
    }
}

type Ctx = gpu::context::GpuContext;

fn run_headless(opts: Opts) -> Result<(), String> {
    let ctx = gpu::context::init()?;
    println!("HELIOS-RT: adapter {}", ctx.adapter_info.name);

    let scene = Scene::cornell_fluid();
    let w = opts.width.max(2);
    let h = opts.height.max(2);
    let n = opts.grid.max(2);
    let cells = n as u64 * n as u64 * n as u64;
    let gbytes = cells * 16;

    // ---- fluid buffers -----------------------------------------------------
    let vel_a = gpu::context::make_storage_buffer(&ctx, "vel_a", gbytes);
    let vel_b = gpu::context::make_storage_buffer(&ctx, "vel_b", gbytes);
    let field_a = gpu::context::make_storage_buffer(&ctx, "field_a", gbytes);
    let field_b = gpu::context::make_storage_buffer(&ctx, "field_b", gbytes);
    let pressure = gpu::context::make_storage_buffer(&ctx, "pressure", gbytes);
    let divbuf = gpu::context::make_storage_buffer(&ctx, "div", gbytes);

    let mut field_init = vec![0.0f32; (cells * 4) as usize];
    let mut vel_init = vec![0.0f32; (cells * 4) as usize];
    let ci = n / 2;
    let r2 = n as f32 / 6.0;
    for z in 1..n - 1 {
        for y in 1..n - 1 {
            for x in 1..n - 1 {
                let d2 = ((x as f32 - ci as f32).powi(2) + (y as f32 - ci as f32).powi(2)
                    + (z as f32 - ci as f32).powi(2)).sqrt();
                let off = ((z as usize * n as usize + y as usize) * n as usize + x as usize) * 4;
                if d2 < r2 {
                    field_init[off] = 0.6;
                    field_init[off + 1] = 1300.0;
                    field_init[off + 2] = 1.0;
                    vel_init[off + 1] = 0.05;
                }
            }
        }
    }
    let vel0 = vec![0.0f32; (cells * 4) as usize];
    ctx.queue.write_buffer(&vel_a, 0, bytemuck::cast_slice(&vel_init));
    ctx.queue.write_buffer(&field_a, 0, bytemuck::cast_slice(&field_init));
    ctx.queue.write_buffer(&vel_b, 0, bytemuck::cast_slice(&vel0));
    ctx.queue.write_buffer(&field_b, 0, bytemuck::cast_slice(&vel0));

    // fluid params uniform
    let fbuf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fluid_params"),
        contents: &[0u8; 64],
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });

    // fluid pipelines + layouts
    let (la, _pa) = fluid_layouts(&ctx, 4);
    let (lf, _pf) = fluid_layouts(&ctx, 3);
    let (lp, _pp) = fluid_layouts(&ctx, 3);
    let p_a = gpu::context::create_compute_pipeline(&ctx, "advect",
        &gpu::context::shader_combine(&["fluid_advect.wgsl"])?, Some(&_pa), "main")?;
    let p_f = gpu::context::create_compute_pipeline(&ctx, "forces",
        &gpu::context::shader_combine(&["fluid_forces.wgsl"])?, Some(&_pf), "main")?;
    let p_p = gpu::context::create_compute_pipeline(&ctx, "project",
        &gpu::context::shader_combine(&["fluid_project.wgsl"])?, Some(&_pp), "main")?;

    // scene buffers
    let mut tri_flat: Vec<f32> = Vec::new();
    for t in &scene.triangles {
        tri_flat.push(t.a.x); tri_flat.push(t.a.y); tri_flat.push(t.a.z);
        tri_flat.push(t.b.x); tri_flat.push(t.b.y); tri_flat.push(t.b.z);
        tri_flat.push(t.c.x); tri_flat.push(t.c.y); tri_flat.push(t.c.z);
    }
    let tris = gpu::context::make_storage_buffer(&ctx, "tris", (tri_flat.len() * 4) as u64);
    ctx.queue.write_buffer(&tris, 0, bytemuck::cast_slice(&tri_flat));
    let mat_b = gpu::context::make_storage_buffer(&ctx, "materials", (scene.materials.len() * 48) as u64);
    ctx.queue.write_buffer(&mat_b, 0, bytemuck::cast_slice(&scene.materials));
    let tri_mat_b = gpu::context::make_storage_buffer(&ctx, "tri_mat", (scene.tri_material.len() * 4) as u64);
    ctx.queue.write_buffer(&tri_mat_b, 0, bytemuck::cast_slice(&scene.tri_material));

    // output image
    let out_bytes = (w as u64) * (h as u64) * 4 * 4;
    let out_img = gpu::context::make_storage_buffer(&ctx, "out_img", out_bytes);

    // PT params + pipeline + layout
    let pt_params = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pt_params"),
        contents: &[0u8; 256],
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let pt_src = gpu::context::shader_combine(&["common.wgsl", "spectral_pt.wgsl"])?;
    let (lpt, ppt) = fluid_layouts(&ctx, 6);
    let p_pt = gpu::context::create_compute_pipeline(&ctx, "pt", &pt_src, Some(&ppt), "main")?;

    println!(
        "HELIOS-RT: scene {} tris, fluid {}^3, image {}x{}, samples {}",
        scene.triangles.len(), n, w, h, opts.samples
    );

    let spacing = 2.0 / n as f32;
    run_fluid(&ctx, &opts, n, spacing, &fbuf, &la, &lf, &lp, &p_a, &p_f, &p_p, &vel_a, &vel_b, &field_a, &field_b, &pressure, &divbuf)?;

    // PT bind group
    let pt_bg = build_pt_bind_group(&ctx, &lpt, &tris, &mat_b, &tri_mat_b, &vel_a, &field_a, &out_img, &pt_params);
    let dx = (w + 7) / 8;
    let dy = (h + 7) / 8;
    for s in 0..opts.samples {
        write_pt_params(&ctx, &pt_params, w, h, s, &scene, n, opts.samples);
        gpu::pathtrace_pass::dispatch_pathtrace(&ctx, &p_pt, &pt_bg, w, h);
        let _ = (dx, dy);
    }

    let data = gpu::context::read_buffer_blocking(&ctx, &out_img, out_bytes);
    let accum: &[f32] = bytemuck::cast_slice(&data);
    export::accumulate_to_png(accum, w, h, opts.samples, &opts.out)?;
    Ok(())
}

fn fluid_layouts(ctx: &Ctx, storages: u32) -> (wgpu::BindGroupLayout, wgpu::PipelineLayout) {
    let l = gpu::context::make_storage_layout(ctx, "bg", true, storages);
    let pl = gpu::context::make_pipeline_layout(ctx, "pl", &l);
    (l, pl)
}

fn run_fluid(
    ctx: &Ctx,
    opts: &Opts,
    n: u32,
    spacing: f32,
    fbuf: &wgpu::Buffer,
    la: &wgpu::BindGroupLayout,
    lf: &wgpu::BindGroupLayout,
    lp: &wgpu::BindGroupLayout,
    p_a: &wgpu::ComputePipeline,
    p_f: &wgpu::ComputePipeline,
    p_p: &wgpu::ComputePipeline,
    vel_a: &wgpu::Buffer,
    vel_b: &wgpu::Buffer,
    field_a: &wgpu::Buffer,
    field_b: &wgpu::Buffer,
    pressure: &wgpu::Buffer,
    divbuf: &wgpu::Buffer,
) -> Result<(), String> {
    // Ping-pong flag toggles which pair is "current".
    let mut even = true;
    for _ in 0..opts.frames {
        let (vcurrent, vnext, fcurrent, fnext) = if even {
            (vel_a, vel_b, field_a, field_b)
        } else {
            (vel_b, vel_a, field_b, field_a)
        };
        write_fluid_params(ctx, fbuf, n, spacing, 0.05, 0.75);
        let abg = advect_bind_group(ctx, la, fbuf, vcurrent, vnext, fcurrent, fnext);
        gpu::fluid_pass::dispatch_advect(ctx, p_a, &abg, n);

        write_fluid_params_forces(ctx, fbuf, n, spacing, 0.05);
        let fbg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("forces_bg"),
            layout: lf,
            entries: &[bind_buf(fbuf, 0), storage_buf(vcurrent, 1), storage_buf(fcurrent, 2), storage_buf(vnext, 3)],
        });
        gpu::fluid_pass::dispatch_forces(ctx, p_f, &fbg, n);

        project_pass(ctx, p_p, lp, fbuf, n, spacing, vnext, pressure, divbuf, 40)?;
        even = !even;
    }
    // final copy if odd count so PT reads a fully-updated buffer
    if !even {
        copy_buffer(ctx, vel_b, vel_a, (n as u64).pow(3) * 16);
        copy_buffer(ctx, field_b, field_a, (n as u64).pow(3) * 16);
    }
    Ok(())
}

fn advect_bind_group(
    ctx: &Ctx,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    vin: &wgpu::Buffer,
    vout: &wgpu::Buffer,
    fin: &wgpu::Buffer,
    fout: &wgpu::Buffer,
) -> wgpu::BindGroup {
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("advect_bg"),
        layout,
        entries: &[
            bind_buf(params, 0),
            storage_buf(vin, 1),
            storage_buf(vout, 2),
            storage_buf(fin, 3),
            storage_buf(fout, 4),
        ],
    })
}

fn project_pass(
    ctx: &Ctx,
    pip: &wgpu::ComputePipeline,
    lp: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    n: u32,
    spacing: f32,
    vel: &wgpu::Buffer,
    pressure: &wgpu::Buffer,
    divbuf: &wgpu::Buffer,
    iters: u32,
) -> Result<(), String> {
    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("proj_bg"),
        layout: lp,
        entries: &[bind_buf(params, 0), storage_buf(vel, 1), storage_buf(pressure, 2), storage_buf(divbuf, 3)],
    });
    write_project_mode(ctx, params, n, spacing, 0);
    gpu::fluid_pass::dispatch_project(ctx, pip, &bg, n);
    for _ in 0..iters {
        write_project_mode(ctx, params, n, spacing, 1);
        gpu::fluid_pass::dispatch_project(ctx, pip, &bg, n);
    }
    write_project_mode(ctx, params, n, spacing, 2);
    gpu::fluid_pass::dispatch_project(ctx, pip, &bg, n);
    Ok(())
}

fn copy_buffer(ctx: &Ctx, src: &wgpu::Buffer, dst: &wgpu::Buffer, size: u64) {
    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_buffer_to_buffer(src, 0, dst, 0, size);
    ctx.queue.submit(Some(enc.finish()));
}

pub fn bind_buf(buf: &wgpu::Buffer, binding: u32) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: buf,
            offset: 0,
            size: None,
        }),
    }
}
pub fn storage_buf(buf: &wgpu::Buffer, binding: u32) -> wgpu::BindGroupEntry<'_> {
    bind_buf(buf, binding)
}

fn write_fluid_params(ctx: &Ctx, buf: &wgpu::Buffer, n: u32, spacing: f32, dt: f32, mac: f32) {
    let mut d = [0u8; 64];
    for (idx, v) in [n, n, n, 0u32].iter().enumerate() {
        d[idx * 4..idx * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    d[16..20].copy_from_slice(&dt.to_le_bytes());
    d[20..24].copy_from_slice(&spacing.to_le_bytes());
    d[24..28].copy_from_slice(&mac.to_le_bytes());
    ctx.queue.write_buffer(buf, 0, &d);
}

fn write_fluid_params_forces(ctx: &Ctx, buf: &wgpu::Buffer, n: u32, spacing: f32, dt: f32) {
    let mut d = [0u8; 64];
    for (idx, v) in [n, n, n, 0u32].iter().enumerate() {
        d[idx * 4..idx * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    d[16..20].copy_from_slice(&dt.to_le_bytes());
    d[20..24].copy_from_slice(&spacing.to_le_bytes());
    d[28..32].copy_from_slice(&0.02f32.to_le_bytes());
    d[32..36].copy_from_slice(&0.4f32.to_le_bytes());
    d[36..40].copy_from_slice(&0.5f32.to_le_bytes());
    d[40..44].copy_from_slice(&1.2f32.to_le_bytes());
    d[44..48].copy_from_slice(&300.0f32.to_le_bytes());
    d[48..52].copy_from_slice(&1500.0f32.to_le_bytes());
    ctx.queue.write_buffer(buf, 0, &d);
}

fn write_project_mode(ctx: &Ctx, buf: &wgpu::Buffer, n: u32, spacing: f32, mode: u32) {
    let mut d = [0u8; 64];
    for (idx, v) in [n, n, n, 0u32].iter().enumerate() {
        d[idx * 4..idx * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    d[16..20].copy_from_slice(&0.0f32.to_le_bytes());
    d[20..24].copy_from_slice(&spacing.to_le_bytes());
    d[24..28].copy_from_slice(&mode.to_le_bytes());
    ctx.queue.write_buffer(buf, 0, &d);
}

fn write_pt_params(ctx: &Ctx, buf: &wgpu::Buffer, w: u32, h: u32, sample: u32, scene: &Scene, n: u32, samples: u32) {
    use helios_rt::math::Vec3;
    let mut d = [0u8; 256];
    wu(&mut d, 0, w);
    wu(&mut d, 4, h);
    wu(&mut d, 8, sample);       // global sample index (RNG seed; hero companion sel = %4 in shader)
    wf(&mut d, 16, sample as f32 / samples.max(1) as f32);
    let eye = Vec3::new(0.0, 0.2, 3.2);
    wf(&mut d, 32, eye.x); wf(&mut d, 36, eye.y); wf(&mut d, 40, eye.z);
    let fwd = Vec3::new(0.0, -0.15, -1.0).normalized();
    wf(&mut d, 48, fwd.x); wf(&mut d, 52, fwd.y); wf(&mut d, 56, fwd.z);
    wf(&mut d, 64, 0.0); wf(&mut d, 68, 1.0); wf(&mut d, 72, 0.0);
    let right = fwd.cross(Vec3::new(0.0, 1.0, 0.0)).normalized();
    wf(&mut d, 80, right.x); wf(&mut d, 84, right.y); wf(&mut d, 88, right.z);
    // WGSL true layout: vec3 members are size 12 / align 16, so the following
    // fields sit at these offsets (not the naive 16-spaced ones).
    wf(&mut d, 92, (55.0f32).to_radians());
    wf(&mut d, 96, scene.fluid_domain.min.x); wf(&mut d, 100, scene.fluid_domain.min.y); wf(&mut d, 104, scene.fluid_domain.min.z);
    wf(&mut d, 112, scene.fluid_domain.max.x); wf(&mut d, 116, scene.fluid_domain.max.y); wf(&mut d, 120, scene.fluid_domain.max.z);
    wu(&mut d, 128, n); wu(&mut d, 132, n); wu(&mut d, 136, n); wu(&mut d, 140, 0);
    wu(&mut d, 140, scene.triangles.len() as u32);
    wf(&mut d, 144, 0.9);
    ctx.queue.write_buffer(buf, 0, &d);
}

fn build_pt_bind_group(
    ctx: &Ctx,
    l: &wgpu::BindGroupLayout,
    tris: &wgpu::Buffer,
    materials: &wgpu::Buffer,
    tri_mat: &wgpu::Buffer,
    vel: &wgpu::Buffer,
    field: &wgpu::Buffer,
    out_img: &wgpu::Buffer,
    params: &wgpu::Buffer,
) -> wgpu::BindGroup {
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pt_bg"),
        layout: l,
        entries: &[
            bind_buf(params, 0),
            bind_buf(tris, 1),
            bind_buf(materials, 2),
            bind_buf(tri_mat, 3),
            bind_buf(vel, 4),
            bind_buf(field, 5),
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: out_img, offset: 0, size: None }),
            },
        ],
    })
}

fn wu(out: &mut [u8], off: usize, v: u32) {
    out[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn wf(out: &mut [u8], off: usize, v: f32) {
    out[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
