//! HELIOS-RT binary. Two modes:
//!   helios-rt --headless --width 384 --height 384 --samples 128 --frames 4
//!            --grid 32 --out render.png      -> write a PNG, no window
//!   helios-rt --width 512 --height 512        -> interactive real-time viewer
//!
//! The headless path is the CI-verified one; the windowed viewer animates the
//! fluid live: every redraw advances the Navier-Stokes solver one step, resets
//! the accumulator and re-traces a fresh batch of spectral samples.
//!
mod gpu;

use wgpu::util::DeviceExt;

use helios_rt::export;
use helios_rt::math::Vec3;
use helios_rt::scene::Scene;

type Ctx = gpu::context::GpuContext;

/// Orbit camera: the trace basis is derived from `(yaw, pitch)` around a fixed
/// look-at `target` at distance `dist`, so the viewer can fly around the flame.
#[derive(Clone, Copy)]
struct Camera {
    yaw: f32,
    pitch: f32,
    dist: f32,
    target: Vec3,
}
impl Default for Camera {
    fn default() -> Self {
        Camera {
            yaw: 0.0,
            pitch: 0.05,
            dist: 3.0,
            target: Vec3::new(0.0, 0.05, 0.15),
        }
    }
}
impl Camera {
    fn eye(&self) -> Vec3 {
        // yaw rotates in the XZ plane (0 yaw = camera on +Z axis facing -Z), so
        // the scene's front (open) face is what the default view looks into.
        let cp = self.pitch.cos();
        let dir = Vec3::new(cp * self.yaw.sin(), self.pitch.sin(), cp * self.yaw.cos());
        Vec3::new(
            self.target.x + dir.x * self.dist,
            self.target.y + dir.y * self.dist,
            self.target.z + dir.z * self.dist,
        )
    }
    fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let eye = self.eye();
        let fwd = (self.target - eye).normalized();
        let right = fwd.cross(Vec3::new(0.0, 1.0, 0.0)).normalized();
        let up = right.cross(fwd);
        (fwd, up, right)
    }
    fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw = (self.yaw - dx).rem_euclid(std::f32::consts::TAU);
        self.pitch = (self.pitch + dy).clamp(-1.5, 1.5);
    }
    fn zoom(&mut self, factor: f32) {
        self.dist = (self.dist * factor).clamp(1.2, 10.0);
    }
}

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
        Self {
            headless: false,
            width: 512,
            height: 512,
            samples: 64,
            frames: 4,
            grid: 24,
            out: "output.png".into(),
        }
    }
}
fn parse_args() -> Opts {
    let mut o = Opts::default();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--headless" => o.headless = true,
            "--width" => {
                if let Some(v) = it.next() {
                    o.width = v.parse().unwrap_or(o.width)
                }
            }
            "--height" => {
                if let Some(v) = it.next() {
                    o.height = v.parse().unwrap_or(o.height)
                }
            }
            "--samples" => {
                if let Some(v) = it.next() {
                    o.samples = v.parse().unwrap_or(o.samples)
                }
            }
            "--frames" => {
                if let Some(v) = it.next() {
                    o.frames = v.parse().unwrap_or(o.frames)
                }
            }
            "--grid" => {
                if let Some(v) = it.next() {
                    o.grid = v.parse().unwrap_or(o.grid)
                }
            }
            "--out" => {
                if let Some(v) = it.next() {
                    o.out = v
                }
            }
            _ => {}
        }
    }
    o
}

fn main() {
    let opts = parse_args();
    let result = if opts.headless {
        run_headless(opts.clone())
    } else {
        run_windowed(opts.clone())
    };
    if let Err(e) = result {
        eprintln!("HELIOS-RT error: {e}");
        std::process::exit(1);
    }
    if opts.headless {
        println!("HELIOS-RT: render written to {}", opts.out);
    }
}

// ---------------------------------------------------------------------------
// Fluid solver (owns grid state, ping-pongs and pressure buffers)
// ---------------------------------------------------------------------------

struct FluidSolver {
    vel_a: wgpu::Buffer,
    vel_b: wgpu::Buffer,
    field_a: wgpu::Buffer,
    field_b: wgpu::Buffer,
    pressure: wgpu::Buffer,
    divbuf: wgpu::Buffer,
    fbuf: wgpu::Buffer,
    la: wgpu::BindGroupLayout,
    lf: wgpu::BindGroupLayout,
    lp: wgpu::BindGroupLayout,
    p_a: wgpu::ComputePipeline,
    p_f: wgpu::ComputePipeline,
    p_p: wgpu::ComputePipeline,
    n: u32,
    spacing: f32,
    even: bool,
}

impl FluidSolver {
    /// Allocate the grid, seed a hot smoke ball, build pipelines and run
    /// `warmup` solver steps so the field is alive before tracing starts.
    fn new(ctx: &Ctx, n: u32, warmup: u32) -> Result<FluidSolver, String> {
        let n = n.max(2);
        let cells = n as u64 * n as u64 * n as u64;
        let gbytes = cells * 16;

        let vel_a = gpu::context::make_storage_buffer(ctx, "vel_a", gbytes);
        let vel_b = gpu::context::make_storage_buffer(ctx, "vel_b", gbytes);
        let field_a = gpu::context::make_storage_buffer(ctx, "field_a", gbytes);
        let field_b = gpu::context::make_storage_buffer(ctx, "field_b", gbytes);
        let pressure = gpu::context::make_storage_buffer(ctx, "pressure", gbytes);
        let divbuf = gpu::context::make_storage_buffer(ctx, "div", gbytes);

        // seed volume: a hot smoke ball at mid-height
        let mut field_init = vec![0.0f32; (cells * 4) as usize];
        let mut vel_init = vec![0.0f32; (cells * 4) as usize];
        let ci = n / 2;
        let r2 = n as f32 / 6.0;
        for z in 1..n - 1 {
            for y in 1..n - 1 {
                for x in 1..n - 1 {
                    let d2 = ((x as f32 - ci as f32).powi(2)
                        + (y as f32 - ci as f32).powi(2)
                        + (z as f32 - ci as f32).powi(2))
                    .sqrt();
                    let off =
                        ((z as usize * n as usize + y as usize) * n as usize + x as usize) * 4;
                    if d2 < r2 {
                        field_init[off] = 0.7; // smoke density
                        field_init[off + 1] = 3500.0; // temperature K (fire-like, glows visibly)
                        field_init[off + 2] = 1.0; // fuel
                        vel_init[off + 1] = 0.08;
                    }
                }
            }
        }
        let vel0 = vec![0.0f32; (cells * 4) as usize];
        ctx.queue
            .write_buffer(&vel_a, 0, bytemuck::cast_slice(&vel_init));
        ctx.queue
            .write_buffer(&field_a, 0, bytemuck::cast_slice(&field_init));
        ctx.queue
            .write_buffer(&vel_b, 0, bytemuck::cast_slice(&vel0));
        ctx.queue
            .write_buffer(&field_b, 0, bytemuck::cast_slice(&vel0));

        let fbuf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("fluid_params"),
                contents: &[0u8; 64],
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });

        let (la, _pa) = fluid_layouts(ctx, 4);
        let (lf, _pf) = fluid_layouts(ctx, 3);
        let (lp, _pp) = fluid_layouts(ctx, 3);
        let p_a = gpu::context::create_compute_pipeline(
            ctx,
            "advect",
            &gpu::context::shader_combine(&["fluid_advect.wgsl"])?,
            Some(&_pa),
            "main",
        )?;
        let p_f = gpu::context::create_compute_pipeline(
            ctx,
            "forces",
            &gpu::context::shader_combine(&["fluid_forces.wgsl"])?,
            Some(&_pf),
            "main",
        )?;
        let p_p = gpu::context::create_compute_pipeline(
            ctx,
            "project",
            &gpu::context::shader_combine(&["fluid_project.wgsl"])?,
            Some(&_pp),
            "main",
        )?;

        let mut s = FluidSolver {
            vel_a,
            vel_b,
            field_a,
            field_b,
            pressure,
            divbuf,
            fbuf,
            la,
            lf,
            lp,
            p_a,
            p_f,
            p_p,
            n,
            spacing: 2.0 / n as f32,
            even: true,
        };
        for _ in 0..warmup {
            s.step(ctx);
        }
        Ok(s)
    }

    /// Advance the solver one full step (advect → forces → projection).
    fn step(&mut self, ctx: &Ctx) {
        let (vcur, vnext, fcur, fnext) = if self.even {
            (&self.vel_a, &self.vel_b, &self.field_a, &self.field_b)
        } else {
            (&self.vel_b, &self.vel_a, &self.field_b, &self.field_a)
        };
        let n = self.n;
        let spacing = self.spacing;

        write_fluid_params(ctx, &self.fbuf, n, spacing, 0.05, 0.75);
        let abg = advect_bind_group(ctx, &self.la, &self.fbuf, vcur, vnext, fcur, fnext);
        gpu::fluid_pass::dispatch_advect(ctx, &self.p_a, &abg, n);

        write_fluid_params_forces(ctx, &self.fbuf, n, spacing, 0.05);
        let fbg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("forces_bg"),
            layout: &self.lf,
            entries: &[
                bind_buf(&self.fbuf, 0),
                storage_buf(vcur, 1),
                storage_buf(fcur, 2),
                storage_buf(vnext, 3),
            ],
        });
        gpu::fluid_pass::dispatch_forces(ctx, &self.p_f, &fbg, n);

        project_pass(
            ctx,
            &self.p_p,
            &self.lp,
            &self.fbuf,
            n,
            spacing,
            vnext,
            &self.pressure,
            &self.divbuf,
            40,
        )
        .ok();
        self.even = !self.even;
    }

    /// Make sure the live field ends up in the "A" pair (what the tracer reads).
    fn sync_to_a(&self, ctx: &Ctx) {
        if !self.even {
            let size = (self.n as u64).pow(3) * 16;
            copy_buffer(ctx, &self.vel_b, &self.vel_a, size);
            copy_buffer(ctx, &self.field_b, &self.field_a, size);
        }
    }
}

// ---------------------------------------------------------------------------
// Shared render rig
// ---------------------------------------------------------------------------

/// Everything the spectral path tracer needs to dispatch samples: the geometry,
/// material / fluid buffers and the target image. Owned by the caller.
struct RenderRig {
    out_img: wgpu::Buffer,
    zero: wgpu::Buffer,
    pt_params: wgpu::Buffer,
    p_pt: wgpu::ComputePipeline,
    pt_bg: wgpu::BindGroup,
    tri_count: u32,
    fmin: Vec3,
    fmax: Vec3,
    n: u32,
    w: u32,
    h: u32,
}

impl RenderRig {
    /// Trace one spectral sample for the given global sample index (over a run
    /// of `total` samples). Repeated calls accumulate in `out_img`.
    fn step(&self, ctx: &Ctx, cam: &Camera, sample_global: u32, total: u32) {
        write_pt_params(
            ctx,
            &self.pt_params,
            self.w,
            self.h,
            sample_global,
            self.tri_count,
            self.fmin,
            self.fmax,
            self.n,
            total,
            cam,
        );
        gpu::pathtrace_pass::dispatch_pathtrace(ctx, &self.p_pt, &self.pt_bg, self.w, self.h);
    }

    /// Clear the accumulated image to zero (used when the fluid moves on).
    fn reset(&self, ctx: &Ctx) {
        let size = (self.w as u64) * (self.h as u64) * 16;
        copy_buffer(ctx, &self.zero, &self.out_img, size);
    }
}

/// Build the fluid solver (run to the desired start frame), the scene geometry
/// buffers, and the path-tracer rig. Returns `(rig, solver)`; the solver can be
/// advanced on later frames to animate the smoke/fire.
fn setup_render(ctx: &Ctx, scene: &Scene, opts: &Opts) -> Result<(RenderRig, FluidSolver), String> {
    let w = opts.width.max(2);
    let h = opts.height.max(2);
    let n = opts.grid.max(2);

    let solver = FluidSolver::new(ctx, n, opts.frames)?;

    let mut tri_flat: Vec<f32> = Vec::new();
    for t in &scene.triangles {
        tri_flat.push(t.a.x);
        tri_flat.push(t.a.y);
        tri_flat.push(t.a.z);
        tri_flat.push(t.b.x);
        tri_flat.push(t.b.y);
        tri_flat.push(t.b.z);
        tri_flat.push(t.c.x);
        tri_flat.push(t.c.y);
        tri_flat.push(t.c.z);
    }
    let tris = gpu::context::make_storage_buffer(ctx, "tris", (tri_flat.len() * 4) as u64);
    ctx.queue
        .write_buffer(&tris, 0, bytemuck::cast_slice(&tri_flat));
    let mat_b =
        gpu::context::make_storage_buffer(ctx, "materials", (scene.materials.len() * 48) as u64);
    ctx.queue
        .write_buffer(&mat_b, 0, bytemuck::cast_slice(&scene.materials));
    let tri_mat_b =
        gpu::context::make_storage_buffer(ctx, "tri_mat", (scene.tri_material.len() * 4) as u64);
    ctx.queue
        .write_buffer(&tri_mat_b, 0, bytemuck::cast_slice(&scene.tri_material));

    let out_bytes = (w as u64) * (h as u64) * 4 * 4;
    let out_img = gpu::context::make_storage_buffer(ctx, "out_img", out_bytes);
    let zero = gpu::context::make_storage_buffer(ctx, "zero", out_bytes);

    let pt_params = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pt_params"),
            contents: &[0u8; 256],
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
    let pt_src = gpu::context::shader_combine(&["common.wgsl", "spectral_pt.wgsl"])?;
    let (lpt, ppt) = fluid_layouts(ctx, 6);
    let p_pt = gpu::context::create_compute_pipeline(ctx, "pt", &pt_src, Some(&ppt), "main")?;

    println!(
        "HELIOS-RT: scene {} tris, fluid {}^3, image {}x{}, samples {}",
        scene.triangles.len(),
        n,
        w,
        h,
        opts.samples
    );

    let pt_bg = build_pt_bind_group(
        ctx,
        &lpt,
        &tris,
        &mat_b,
        &tri_mat_b,
        &solver.vel_a,
        &solver.field_a,
        &out_img,
        &pt_params,
    );

    let rig = RenderRig {
        out_img,
        zero,
        pt_params,
        p_pt,
        pt_bg,
        tri_count: scene.triangles.len() as u32,
        fmin: scene.fluid_domain.min,
        fmax: scene.fluid_domain.max,
        n,
        w,
        h,
    };
    Ok((rig, solver))
}

// ---------------------------------------------------------------------------
// Headless mode
// ---------------------------------------------------------------------------

fn run_headless(opts: Opts) -> Result<(), String> {
    let ctx = gpu::context::init()?;
    println!("HELIOS-RT: adapter {}", ctx.adapter_info.name);

    let scene = Scene::cornell_fluid();
    let (rig, solver) = setup_render(&ctx, &scene, &opts)?;
    solver.sync_to_a(&ctx);

    let cam = Camera::default();
    for s in 0..opts.samples {
        rig.step(&ctx, &cam, s, opts.samples);
    }

    let out_bytes = (rig.w as u64) * (rig.h as u64) * 4 * 4;
    let data = gpu::context::read_buffer_blocking(&ctx, &rig.out_img, out_bytes);
    let accum: &[f32] = bytemuck::cast_slice(&data);
    export::accumulate_to_png(accum, rig.w, rig.h, opts.samples, &opts.out)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Windowed interactive viewer
// ---------------------------------------------------------------------------

fn run_windowed(opts: Opts) -> Result<(), String> {
    use winit::application::ApplicationHandler;
    use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
    use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
    use winit::keyboard::Key;
    use winit::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
    use winit::window::{Window, WindowId};

    struct App {
        opts: Opts,
        instance: Option<wgpu::Instance>,
        ctx: Option<Ctx>,
        rig: Option<RenderRig>,
        solver: Option<FluidSolver>,
        presenter: Option<gpu::present::Presenter>,
        surface: Option<wgpu::Surface<'static>>,
        config: Option<wgpu::SurfaceConfiguration>,
        window: Option<Window>,
        camera: Camera,
        cursor_down: bool,
        last_cur: Option<(f32, f32)>,
        paused: bool,
        acc_total: u32,
        running: bool,
    }

    impl ApplicationHandler for App {
        fn resumed(&mut self, el: &ActiveEventLoop) {
            if self.running {
                return;
            }
            let window = el
                .create_window(
                    Window::default_attributes()
                        .with_title("HELIOS-RT — real-time spectral path tracer + CFD"),
                )
                .expect("window");

            let instance = gpu::context::create_instance();
            let wh = window.window_handle().expect("window handle");
            let dh = window.display_handle().expect("display handle");
            let surface = unsafe {
                instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                    raw_display_handle: dh.as_raw(),
                    raw_window_handle: wh.as_raw(),
                })
            }
            .expect("surface");

            let w = self.opts.width.max(2);
            let h = self.opts.height.max(2);
            let ctx = gpu::context::init_for(&instance, Some(&surface)).expect("context");
            let scene = Scene::cornell_fluid();
            let (rig, solver) = setup_render(&ctx, &scene, &self.opts).expect("rig");
            solver.sync_to_a(&ctx);

            let format = surface.get_capabilities(&ctx.adapter).formats[0];
            let caps = surface.get_capabilities(&ctx.adapter);
            let config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                width: w,
                height: h,
                present_mode: wgpu::PresentMode::Fifo,
                alpha_mode: caps.alpha_modes[0],
                view_formats: vec![],
                desired_maximum_frame_latency: 1,
            };
            surface.configure(&ctx.device, &config);

            let presenter =
                gpu::present::Presenter::new(&ctx, &rig.out_img, w, h, format).expect("presenter");

            println!(
                "HELIOS-RT: adapter {} — interactive viewer, {}x{}, fluid animating",
                ctx.adapter_info.name, w, h
            );
            println!(
                "  controls: drag = orbit | wheel = zoom | P = pause/refine | R = capture PNG"
            );
            self.instance = Some(instance);
            self.ctx = Some(ctx);
            self.rig = Some(rig);
            self.solver = Some(solver);
            self.presenter = Some(presenter);
            self.surface = Some(surface);
            self.config = Some(config);
            self.window = Some(window);
            self.running = true;
        }

        fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
            match event {
                WindowEvent::CloseRequested => el.exit(),
                WindowEvent::Resized(size) => {
                    if let Some(surface) = &self.surface {
                        if let Some(ctx) = &self.ctx {
                            if let Some(config) = &mut self.config {
                                config.width = size.width.max(1);
                                config.height = size.height.max(1);
                                surface.configure(&ctx.device, config);
                            }
                        }
                    }
                    if let Some(w) = &self.window {
                        w.request_redraw();
                    }
                }
                WindowEvent::CursorMoved { position, .. } => {
                    if self.cursor_down {
                        let (nx, ny) = (position.x as f32, position.y as f32);
                        if let Some((lx, ly)) = self.last_cur {
                            self.camera.orbit((nx - lx) * 0.005, (ny - ly) * 0.005);
                        }
                        self.last_cur = Some((nx, ny));
                    }
                    if let Some(w) = &self.window {
                        w.request_redraw();
                    }
                }
                WindowEvent::MouseWheel { delta, .. } => {
                    let y = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.2,
                    };
                    self.camera.zoom((1.0 - y * 0.06).max(0.4));
                    if let Some(w) = &self.window {
                        w.request_redraw();
                    }
                }
                WindowEvent::KeyboardInput { event, .. } => {
                    if event.state == ElementState::Pressed {
                        if let Key::Character(c) = &event.logical_key {
                            match c.to_ascii_lowercase().as_str() {
                                "p" => {
                                    self.paused = !self.paused;
                                    println!(
                                        "HELIOS-RT: {}",
                                        if self.paused {
                                            "paused — accumulating samples (P to resume)"
                                        } else {
                                            "resumed — fluid animating"
                                        }
                                    );
                                }
                                "r" => self.capture(),
                                _ => {}
                            }
                        }
                    }
                }
                WindowEvent::MouseInput {
                    state,
                    button: MouseButton::Left,
                    ..
                } => {
                    self.cursor_down = state == ElementState::Pressed;
                    if !self.cursor_down {
                        self.last_cur = None;
                    }
                }
                _ => {}
            }
        }

        fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
            if let Some(w) = &self.window {
                w.request_redraw();
            }
        }
    }

    impl App {
        fn render(&mut self, el: &ActiveEventLoop) {
            let ctx = match &self.ctx {
                Some(c) => c,
                None => return,
            };
            let rig = match &self.rig {
                Some(r) => r,
                None => return,
            };
            let presenter = match &self.presenter {
                Some(p) => p,
                None => return,
            };
            let surface = match &self.surface {
                Some(s) => s,
                None => return,
            };
            let solver = match &mut self.solver {
                Some(s) => s,
                None => return,
            };

            let batch = 6u32;
            let cam = self.camera;
            if self.paused {
                // frozen fluid; keep accumulating samples so the image refines
                for k in 0..batch {
                    rig.step(ctx, &cam, self.acc_total + k, self.acc_total + batch);
                }
                self.acc_total += batch;
            } else {
                // advance the fluid a few steps so the smoke/fire visibly evolves
                let advance = 3u32;
                for _ in 0..advance {
                    solver.step(ctx);
                }
                solver.sync_to_a(ctx);
                // reset the accumulator and re-trace a fresh batch for this frame
                rig.reset(ctx);
                for k in 0..batch {
                    rig.step(ctx, &cam, k, batch);
                }
                self.acc_total = batch;
            }

            presenter.update(
                ctx,
                rig.w,
                rig.h,
                if self.paused { self.acc_total } else { batch },
            );

            let frame = match surface.get_current_texture() {
                Ok(f) => f,
                Err(_) => {
                    el.exit();
                    return;
                }
            };
            let view = frame
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            presenter.draw(ctx, &view, true);
            frame.present();
        }

        /// Read the accumulated image back and write it as a tone-mapped PNG.
        fn capture(&self) {
            if let (Some(ctx), Some(rig)) = (&self.ctx, &self.rig) {
                let out_bytes = (rig.w as u64) * (rig.h as u64) * 4 * 4;
                let data = gpu::context::read_buffer_blocking(ctx, &rig.out_img, out_bytes);
                let accum: &[f32] = bytemuck::cast_slice(&data);
                let path = format!("helios_capture_{}.png", self.acc_total);
                match export::accumulate_to_png(accum, rig.w, rig.h, self.acc_total.max(1), &path) {
                    Ok(()) => println!("HELIOS-RT: saved {path} ({})", self.acc_total),
                    Err(e) => eprintln!("HELIOS-RT: capture failed: {e}"),
                }
            }
        }
    }

    let mut app = App {
        opts,
        instance: None,
        ctx: None,
        rig: None,
        solver: None,
        presenter: None,
        surface: None,
        config: None,
        window: None,
        camera: Camera::default(),
        cursor_down: false,
        last_cur: None,
        paused: false,
        acc_total: 0,
        running: false,
    };
    let event_loop = EventLoop::new().map_err(|e| e.to_string())?;
    event_loop.set_control_flow(ControlFlow::Poll);
    event_loop.run_app(&mut app).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// Fluid solver helper functions
// ---------------------------------------------------------------------------

fn fluid_layouts(ctx: &Ctx, storages: u32) -> (wgpu::BindGroupLayout, wgpu::PipelineLayout) {
    let l = gpu::context::make_storage_layout(ctx, "bg", true, storages);
    let pl = gpu::context::make_pipeline_layout(ctx, "pl", &l);
    (l, pl)
}

#[allow(clippy::too_many_arguments)]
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
        entries: &[
            bind_buf(params, 0),
            storage_buf(vel, 1),
            storage_buf(pressure, 2),
            storage_buf(divbuf, 3),
        ],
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

fn copy_buffer(ctx: &Ctx, src: &wgpu::Buffer, dst: &wgpu::Buffer, size: u64) {
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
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

#[allow(clippy::too_many_arguments)]
fn write_pt_params(
    ctx: &Ctx,
    buf: &wgpu::Buffer,
    w: u32,
    h: u32,
    sample: u32,
    tri_count: u32,
    fmin: Vec3,
    fmax: Vec3,
    n: u32,
    samples: u32,
    cam: &Camera,
) {
    let mut d = [0u8; 256];
    wu(&mut d, 0, w);
    wu(&mut d, 4, h);
    wu(&mut d, 8, sample);
    wf(&mut d, 16, sample as f32 / samples.max(1) as f32);
    let eye = cam.eye();
    let (fwd, up, right) = cam.basis();
    wf(&mut d, 32, eye.x);
    wf(&mut d, 36, eye.y);
    wf(&mut d, 40, eye.z);
    wf(&mut d, 48, fwd.x);
    wf(&mut d, 52, fwd.y);
    wf(&mut d, 56, fwd.z);
    wf(&mut d, 64, up.x);
    wf(&mut d, 68, up.y);
    wf(&mut d, 72, up.z);
    wf(&mut d, 80, right.x);
    wf(&mut d, 84, right.y);
    wf(&mut d, 88, right.z);
    // WGSL true layout: vec3 members are 12 bytes at 16-byte alignment.
    wf(&mut d, 92, (55.0f32).to_radians());
    wf(&mut d, 96, fmin.x);
    wf(&mut d, 100, fmin.y);
    wf(&mut d, 104, fmin.z);
    wf(&mut d, 112, fmax.x);
    wf(&mut d, 116, fmax.y);
    wf(&mut d, 120, fmax.z);
    wu(&mut d, 128, n);
    wu(&mut d, 132, n);
    wu(&mut d, 136, n);
    wu(&mut d, 140, tri_count);
    wf(&mut d, 144, 6.0); // majorant extinction (opaque smoke -> flame hue dominates)
    ctx.queue.write_buffer(buf, 0, &d);
}

#[allow(clippy::too_many_arguments)]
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
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: out_img,
                    offset: 0,
                    size: None,
                }),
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
