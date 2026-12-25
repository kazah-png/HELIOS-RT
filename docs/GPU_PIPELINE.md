# GPU Pipeline

This document describes how HELIOS-RT maps its kernels, buffers and bind groups
onto WGPU/WGSL. It is written to be useful both as engineering documentation and
as a starting point for contributing new compute passes.

---

## 1. Device setup

`src/gpu/context.rs::init()`

- Instantiates WGPU over `Backends::all()`, picking a **high-performance**
  adapter when one is present (e.g. a discrete GPU).
- Requests a device with default limits. The compute payload is modest (a few
  storage buffers in the tens of MB range), so no custom limits are required.
- Exposes the `GpuContext { device, queue, adapter_info }`.

Three lightweight helpers build the compute side of every pass:

| Helper | Purpose |
|--------|---------|
| `make_storage_layout(ctx, label, uniform, n)` | Bind-group layout: optional uniform at binding 0, then `n` `read_write` storage buffers. |
| `make_storage_buffer(ctx, label, size)` | A `STORAGE | COPY_DST | COPY_SRC` buffer. |
| `run_dispatch(ctx, pipeline, bg, x, y, z)` | Encodes one compute pass and submits it. |

---

## 2. Kernel passes

All shaders live in `shaders/` and are combined on the host at pipeline creation
time (`shader_combine`). Nothing is precompiled; WGPU validates and compiles
WGSL once per unique source at startup.

### 2.1 Fluid solver

Three kernels advance the `N³` field as a ping-pong pair over `--frames` steps.
Bind group layout (per pass): uniform params at binding 0, `read_write` storage
buffers for the ping-pong pairs.

| Shader | Stage | Notes |
|--------|-------|-------|
| `fluid_advect.wgsl` | Advection | MacCormack semi-Lagrangian on velocity, density, temperature. One workgroup per 3D tile (`dispatch(x,y,z)` over `N³`). |
| `fluid_forces.wgsl` | Forces | Buoyancy + vorticity confinement + combustion heat source. |
| `fluid_project.wgsl` | Projection | Three sub-passes (divergence, Jacobi relax, gradient subtract) switched by a `mode` field in the uniform params. |

The field is a packed `vec4<f32>` per cell: `(u_x, u_y, u_z, ρ)` velocity plus a
separate `(p, T, …)` field; pressure lives in its own buffer. After an odd frame
count the host copies the "B" buffers back to "A" so the tracer always reads the
fully projected field.

### 2.2 Presentation pass (windowed viewer)

`present.wgsl` + `gpu/present.rs` render the accumulated image onto the
swapchain without any buffer→texture copies. A full-screen triangle vertex
shader feeds a fragment shader that reads `out_img` (a `read` storage buffer)
indexed by `@builtin(position)` and reapplies the same ACES tone map and
`1 - exp(-4x)` curve as `export/exr_png.rs`, so on-screen matches the PNG.

Bind-group layout:

```
binding 0  uniform  params   // view_res (uv32), samples (uv32)
binding 1  storage img       // read-only accumulated RGBA32F image
```

The view is drawn with `load: Load` except on the very first frame (black
clear), relying on the fact that the accumulated image keeps growing as samples
are added, giving progressive refinement.

### 2.3 Spectral path tracer

`spectral_pt.wgsl` dispatches one **8×8** workgroup per image tile
(`dispatch_pathtrace`), so a `W×H` image needs `⌈W/8⌉ × ⌈H/8⌉` workgroups.

Bind group layout:

```
binding 0  uniform Params        // view size, camera basis, FOV, fluid AABB+res, tri count, majorant
binding 1  storage tris          // packed triangle array (9 f32 per triangle)
binding 2  storage materials     // Material table (repr(C))
binding 3  storage tri_mat       // per-triangle material index (u32)
binding 4  storage fluid_vel     // velocity field
binding 5  storage fluid_field   // density / temperature / pressure field
binding 6  storage out_img       // accumulated RGBA float image
```

The tracer combines `common.wgsl` (RNG, CIE/Planck helpers, orthonormal basis,
`tri_intersect`) with `spectral_pt.wgsl` (camera, `trace`, `direct_light`, and
the `main` kernel). Accumulation is **progressive**: each consecutive dispatch
adds one weighted spectral sample; the host averages by `--samples` when writing
the PNG.

---

## 3. Host↔shader data layout

### Uniform `Params` (`spectral_pt.wgsl`)

WGSL uniform rules push a `vec3` to 16-byte alignment and 12-byte size, which
differs from a naive 16-spaced `struct`. The host (`write_pt_params` in
`src/main.rs`) writes every field at the **WGSL-computed** offsets:

```
view_res     vec2<u32>   @ 0     cam_right   vec3<f32>  @ 80
sample_index u32         @ 8     fov         f32        @ 92
_pad         u32         @ 12    fluid_min   vec3<f32>  @ 96
time         f32         @ 16    fluid_max   vec3<f32>  @ 112
cam_pos      vec3<f32>   @ 32    fluid_res   vec3<u32>  @ 128
cam_fwd      vec3<f32>   @ 48    tri_count   u32        @ 140
cam_up       vec3<f32>   @ 64    majorant    f32        @ 144
```

> **Gotcha:** `vec3<f32>` members are 12 bytes at 16-byte alignment, so the
> following scalar fields land at 92/140/144, **not** 96/160/176. The host
> comments this explicitly to prevent a subtle all-black render.

### Triangle packing

Each triangle is 9 `f32`: `a.xyz b.xyz c.xyz`. The shader indexes with
`base = tri * 9`. A previous stride of 12 produced corrupted intersection and an
all-background (blue/black) image — keep stride and packing in lock-step.

### Materials

`Material` is `#[repr(C)]` and stored flat:

```
kind:u32, base_x: f32, base_y, base_z, roughness, cauchy_a, cauchy_b,
ior_real, ior_imag, ior_outside, emission_temp
```

kind tag: `0` diffuse, `1` conductor, `2` dielectric (Cauchy), `3` emitter.

---

## 4. Dispatch topology summary

| Pass | Workgroups | Per-invocation |
|------|-----------|----------------|
| fluid advect / forces | `N×N×N` tiles | one cell |
| fluid project | `N×N×N` tiles | one cell (mode-switched) |
| spectral path tracer | `⌈W/8⌉ × ⌈H/8⌉` | one pixel-sample (8×8 group) |

---

## 5. Export

`src/export/exr_png.rs::accumulate_to_png`:

1. divides the accumulator by `samples`,
2. applies a monotonic **ACES-inspired** filmic tone curve,
3. maps through the D65 adaptation factor,
4. writes an 8-bit sRGB PNG, using the existing `png` codec directly
   to report errors from the closing chunk and final flush.

The fast compression and adaptive filter settings match the previous
`image` encoder. Invalid accumulation data is rejected before the file
is opened. An I/O error after opening may leave an incomplete capture;
there is no atomic replacement or disk-durability guarantee.

A float EXR/PPM writer and a `winit` interactive viewer are planned follow-ups.
