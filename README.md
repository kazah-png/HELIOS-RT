# HELIOS-RT

**HELIOS-RT** is a physically based, wavelength-resolved *spectral Monte Carlo
path tracer* coupled in real time to a *3D Eulerian Navier-Stokes fluid solver*,
built from scratch in **Rust** and **WGSL compute shaders**. No game engines, no
third-party rendering frameworks — the whole tracing and simulation stack lives
in this repo.

<p align="center">
  <img src="assets/logo.png" width="140" alt="HELIOS-RT logo"/>
</p>

<p align="center">
  <img src="examples/preview_v0.6.png" width="480"
       alt="HELIOS-RT 0.6 preview: cleaned spectral Cornell box"/>
  <br/>
  <em>v0.6 — spectral Cornell box with damped specular fireflies.</em>
</p>

<p align="center">
  <img src="examples/preview_v0.1.png" width="360"
       alt="HELIOS-RT 0.1 render of the Cornell box"/>
  <br/>
  <em>v0.1 — spectral Cornell box with area light and dispersive prism.</em>
</p>

Most renderers approximate light with three RGB channels. HELIOS-RT instead
carries light across continuous wavelengths λ ∈ [380 nm, 780 nm] using **Hero
Wavelength spectral sampling**, so effects like **dispersion** (a glass prism
splitting white light) and **blackbody thermal radiation** (a smoky flame core
glowing red→white as it heats up) emerge from the physics rather than from
hand-tuned color values.

---

## Highlights

- **Spectral Monte Carlo integrator** — Hero Wavelength sampling (Wilkie et al.)
  with CIE 1931 spectral integration, not RGB.
- **Coupled 3D CFD** — semi-Lagrangian **MacCormack advection**, buoyancy +
  **vorticity confinement**, and a red-black **Jacobi pressure-projection**
  solver running in WGSL compute.
- **Volumetric light** — the fluid density/temperature field is raymarched with a
  Woodcock-style **majorant tracking** scheme, Henyey-Greenstein scattering and
  **Planck blackbody emission**.
- **Dispersive materials** — Cauchy-index glass, GGX microfacet conductors and
  Lambertian diffuse surfaces.
- **Next-Event Estimation** for area lights with shadow rays (low-noise direct
  lighting).
- **GPU compute first** — every heavy stage is a WGSL compute shader; the Rust
  side is thin orchestration and geometry baking.
- **Headless CLI** produces a tone-mapped PNG end-to-end.

---

## Build

```bash
# Rust toolchain (edition 2021). Requires a Vulkan/Metal/DX12 adapter.
rustup default stable

cargo build --release
```

WGPU picks the best available backend automatically; on discrete GPUs it prefers
the high-performance adapter.

## Run

### Interactive viewer (real time)

```bash
cargo run --release -- --width 512 --height 512
```

Opens a window and refines the spectral image progressively on the swapchain
(8 samples per redraw). The image resets and re-accumulates every redraw as the
fluid animates. Close the window to exit.

**Controls:** drag with the left button to orbit, scroll the wheel to zoom,
**P** to pause the fluid and keep refining samples, **R** to save a capture PNG.

### Headless render (verified path)

```bash
# Minimum viable render
cargo run --release -- --headless --out render.png

# Higher quality
cargo run --release -- --headless \
    --width 512 --height 512 --samples 3000 --frames 1 --grid 32 --out preview.png
```

The CPU-side PNG writer checks the exact RGBA accumulation size and
finite RGB sums before opening the output. Invalid image buffers return
an error without replacing an existing capture. The encoder explicitly
finishes the PNG and checks the final flush in a uniquely created sibling
staging file, then renames it over the destination. Encoding failures
leave the previous capture untouched (or no capture if none existed);
nonregular and read-only destinations are rejected. Publication also
rejects detected changes while encoding: an appearing or disappearing
destination, a different file identity on Unix, or changed length or
available modification time. Successful replacement
creates a new filesystem entry rather than preserving the previous file's
identity. On Unix an existing capture is staged with owner-only access,
then the last observed ordinary permission bits are applied to the open
staging file before replacing it. New captures retain the normal creation
mode and umask. Ownership, special mode bits, ACLs and other metadata are
not copied. Before publication the staged pathname is checked against
the still-open file and its original identity (Unix device/inode,
otherwise available creation time as a weaker indicator), length and
available modification time. Cleanup skips a detected substituted or
nonregular staging entry. The parent directory is resolved before staging
and its resolution and identity are rechecked before publication. Stable
directory aliases work normally; if an alias is retargeted or removed,
the operation aborts and cleans its own stage in the originally resolved
directory when still reachable. A moved original directory may leave a
stage behind; an unrelated replacement is not removed. Stage, parent and
destination comparisons are best-effort; there is no atomic path lease,
no guarantee against every concurrent change, and no power-loss durability
guarantee.
PNG regression tests decode actual output files and run without a GPU;
they do not validate the GPU rendering pipeline.

The CPU exporter is also available from the library as
`helios_rt::export::accumulate_to_png_writer`, for callers who already
have an RGBA accumulation and need PNG bytes without an intermediate file:

```rust
use helios_rt::export::accumulate_to_png_writer;

let rgba = [0.0, 0.5, 2.0, 0.0]; // one pixel, two accumulated samples
let mut png = Vec::new();
accumulate_to_png_writer(&rgba, 1, 1, 2, &mut png).unwrap();
```

The writer produces the same PNG bytes as the staged file exporter for
the same input, checking dimensions, buffer length and finite RGB
before writing anything. It reports closing-chunk and flush failures;
an I/O failure may leave partial bytes in a caller-supplied writer.
For safe replacement of an existing capture on disk, keep using
`helios_rt::export::accumulate_to_png`. Neither API runs the GPU or
fluid simulation.


### CLI options

| Flag | Default | Description |
|------|---------|-------------|
| `--headless` | off | Run the render pipeline without a window. |
| `--width`, `--height` | `384` | Output image size in pixels. |
| `--samples` | `32` | Spectral samples per pixel (accumulation passes). |
| `--frames` | `4` | Fluid solver steps to advance before tracing. |
| `--grid` | `24` | Fluid grid resolution `N³` (e.g. `32` → `32×32×32`). |
| `--out` | `output.png` | Output path; the encoding is PNG regardless of filename suffix. |

Running without `--headless` launches the `winit` interactive viewer.

---

## Repository layout

```text
helios-rt/
├── src/
│   ├── main.rs            # CLI + host orchestration (fluid + tracer pipeline)
│   ├── math/              # Vec3/Mat4/Ray/AABB + CIE 1931, Planck, hero-sampling
│   ├── accel/             # Brute-force scene intersection + SAH BVH builder
│   ├── scene/             # Procedural Cornell scene, materials (GGX/Cauchy)
│   ├── gpu/               # wgpu context, fluid + pathtrace dispatch helpers
│   └── export/            # ACES tone map + spectral→sRGB PNG writer
├── shaders/               # WGSL: advect/forces/project + spectral path tracer
├── tests/                 # Numerical verification suites (no GPU required)
├── docs/
│   ├── PHYSICS.md         # RTE, Hero wavelength MIS, Navier-Stokes discretization
│   └── GPU_PIPELINE.md    # bind groups, buffer packing, dispatch topology
└── examples/              # Rendered output
```

---

## How it works, in one paragraph

For each pixel-sample, HELIOS-RT picks a hero wavelength, fires a camera ray into
a procedural Cornell box, and integrates a recursive light path. When a ray
enters the fluid bounding box it is tracked through the heterogeneous volume,
accumulating volumetric blackbody emission and Henyey-Greenstein in-scatter;
surface hits use brute-force ray/triangle intersection with per-triangle material
tables. A 3D Eulerian solver advances velocity/density/temperature on a ping-pong
grid every frame with a fractional-step projection, and the tracer reads the
latest field straight back from GPU storage. See [`docs/PHYSICS.md`](docs/PHYSICS.md)
for the equations and [`docs/GPU_PIPELINE.md`](docs/GPU_PIPELINE.md) for the
compute layout.

---

## Tests

The numerical core is verified independently of any GPU:

```bash
cargo test --release
```

| Suite | Verifies |
|-------|----------|
| `test_spectrum.rs` | CIE 1931 white-point, Planck / Stefan-Boltzmann scaling. |
| `test_bvh.rs` | BVH ray-hits match brute force over 10 000 randomized rays. |
| `test_fluid_math.rs` | Pressure projection reduces discrete divergence (>90%). |

---

## Roadmap (sketch)

- `v0.3` — balanced multiple-importance sampling + spectral-to-sRGB integration.
- `v0.4` — fluid emission → visible flame coupling tuned for fire renders.
- `v0.5` — camera orbit controls in the interactive viewer.

## License

[MIT](LICENSE)
