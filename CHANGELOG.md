# Changelog

All notable changes to HELIOS-RT are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Expose the checked CPU-side PNG exporter through the library, including
  a generic writer endpoint for in-memory capture bytes or other caller-owned
  streams. Share exactly the same validation, RGB conversion and PNG
  encoding with the staged file endpoint; validation does not touch the
  writer and late encoding/flush failures are propagated. Three writer
  regressions and an external public-API test cover byte equivalence and
  failure boundaries without a GPU or a window.

### Fixed
- Stage PNG writes in the initially resolved parent directory and recheck
  the supplied parent resolution and directory identity before publication.
  Stable directory aliases still work. If an alias changes or disappears,
  reject publication and clean the original stage when reachable. Three
  CPU-only Unix regressions cover stable aliases, retarget/removal on
  successful and failed encoding, and same-path parent replacement.
  This remains best-effort; a moved original directory may retain a stage.
- Check that the closed-on-publish PNG staging name still refers to the
  file created for encoding, comparing the original entry and the live
  descriptor before rename. Skip cleanup of detected substituted entries.
  Unix uses device/inode; other platforms have a weaker creation-time
  check. Three CPU-only Unix regressions cover removed and replaced
  stages, same-length/same-time replacements, symlinks, and late errors.
  This is best-effort rather than an atomic path lease.
- Reject detected PNG destination changes during encoding instead of
  replacing a newly appeared, removed or modified capture. Compare
  existence, length, available modification time and Unix device/inode
  identity before publishing; ordinary permission changes still use
  the final checked mode. Three GPU-free fault-injection tests cover
  these observations and staging cleanup. This remains a best-effort
  check, not an atomic path lease.
- Retain the last observed ordinary Unix permission bits when replacing
  a PNG capture, without exposing incomplete replacements to group or
  other users under the staging name. A permission-setting failure aborts
  publication; new capture creation modes remain unchanged. CPU-only
  tests cover private staging, permission preservation, late errors,
  special-bit exclusion and a mode change before publication. Ownership
  and ACLs are not copied.
- Stage PNG encoding in a uniquely created sibling file and publish only
  after successful finish and flush. Failed encoding no longer truncates
  an existing capture or creates a partial new one; failed publication
  cleans up its own staging file where possible. Regular writable file
  destinations remain replaceable, while nonregular/read-only destinations
  are rejected. GPU-free tests verify actual replacement, late failure,
  destination changes and symlink rejection on Unix.
- Finish PNG encoding explicitly instead of relying on the encoder
  destructor for the closing chunk and buffered writes. Late I/O errors
  now reach the caller. Fault-injection tests cover the closing chunk and
  final flush, and deterministic captures match the previous encoder.
- Write PNG explicitly rather than inferring the format from the output
  suffix. Extensionless captures and temporary filenames now work; a GPU-free
  regression verifies the PNG signature, decoded pixels and identical bytes
  across four filename forms.
- Validate CPU PNG export before writing: zero dimensions, an overflowing
  or mismatched RGBA buffer length, and nonfinite RGB sums now return
  descriptive errors instead of panicking or silently emitting bad pixels.
  Finite extreme HDR samples use the existing filmic curve's asymptote
  rather than overflowing its quadratic terms. Ordinary RGB transfer,
  averaging and ignored alpha are unchanged. Five GPU-free tests reopen
  actual PNGs to check pixels and preserve existing captures on invalid input.
- Restore the strict Clippy check for the CPU-side fluid test fixtures by
  iterating over mutable cells with their original coordinates. The visited
  cells, expressions, boundary ranges, tolerances and assertions are unchanged;
  the renderer, shaders and solver implementation are untouched.

## [0.7.0] - 2026-12-14

### Added
- Viewer hotkeys: **P** pauses the fluid so the image keeps accumulating (refines
  with no reset), **R** reads the accumulated float image back and writes a
  tone-mapped PNG (`helios_capture_<samples>.png`) — a real-time path to a clean
  still straight from the window.

## [0.6.0] - 2026-12-14

### Changed
- Lowered the per-sample radiance clamp (6 → 2.5): the prism's specular caustics
  on the floor produced persistent fireflies; clamping them makes flat surfaces
  (floor and back wall) converge to a clean look.
- Example render updated (`examples/preview_v0.6.png`).

## [0.5.0] - 2026-12-14

### Added
- Flame now reads as a warm orange emitter: emission driven by a fire-color
  ramp (dark red → orange → yellow → white) instead of flat weighting, an HDR
  intensity factor, higher smoke opacity, and a heavily reduced grey-ish
  in-scatter term so the flame keeps its hue instead of washing out.

### Changed
- Example render updated (`examples/preview_v0.5.png`); live flame stays visible
  and warm in the animated viewer (a fixed still is subtle by design).

## [0.4.0] - 2026-12-14

### Added
- **Orbit camera** for the interactive viewer: drag with the left button to
  yaw/pitch around the flame, scroll to zoom. The trace basis (eye/forward/up/
  right) is now derived from a `Camera` state shared by headless and windowed
  modes, so the headless CLI inherits the orbit framing too.

### Fixed
- Orbit camera yaw now rotates in the world **XZ plane** (0 = camera on +Z,
  looking into the Cornell box's open front). It previously rotated about the
  wrong axis, framing a single wall.

## [0.3.0] - 2026-12-11

### Added
- **Live fluid in the viewer**: every redraw advances the Navier-Stokes solver
  (several steps), resets the image accumulator and re-traces a fresh batch, so
  smoke/fire evolves in real time on the swapchain.
- Refactored the fluid into a persistent `FluidSolver` (owns grid, ping-pong and
  pressure buffers) that both headless and windowed modes share; headless can
  warm up N frames, the viewer steps it every frame.
- **Volumetric flame**: the tracer now weights volumetric blackbody emission by a
  fire-color temperature ramp (dark red → orange → yellow → warm white) and a
  high-dynamic-range intensity factor, so the hot smoke visibly glows instead of
  rendering as a flat medium.
- Fluid bounding box moved to hover in the open air of the Cornell box for clearly
  visible, separated volumetric flame.
- `blackbody_weight` recalibrated for flame temperatures (2000–4000 K) while the
  5600 K area light still clamps to full intensity.

## [0.2.0] - 2026-12-11

### Added
- Interactive `winit` real-time viewer: opens a window and progressively
  refines the spectral path-traced image on the swapchain (8 samples/redraw),
  using a dedicated full-screen presentation pass that tone-maps the
  accumulated image in-shader (`shaders/present.wgsl`).
- `GpuContext` now also retains the `adapter` (needed for surface config) and
  exposes `create_instance` / `init_for` for surface-compatible device setup.

### Changed
- Renderer setup refactored into a shared `RenderRig` used by both headless and
  windowed modes.

## [0.1.0] - 2026-12-11

### Added
- Spectral Monte Carlo path tracer core:
  - CIE 1931 2° observer via analytical Gaussian fits (Wyman et al. 2013).
  - Hero-wavelength spectral sampling with 3 stratified companion wavelengths
    and MIS weights (Wilkie et al. 2014).
  - Planck blackbody emission coupled to the fluid temperature field.
  - Cauchy dispersive dielectric (glass prism) and GGX microfacet conductors.
- 3D Eulerian Navier-Stokes solve in WGSL compute:
  - MacCormack semi-Lagrangian advection (density, temperature, velocity).
  - Thermal buoyancy + vorticity confinement forces.
  - Jacobi pressure projection with divergence subtraction.
- Volumetric coupling: Woodcock / Delta tracking in the heterogeneous fluid
  volume with Henyey-Greenstein phase scattering and blackbody emission.
- Surface Area Heuristic BVH builder flattened to GPU-friendly 32-byte nodes.
- Headless CLI benchmark/render path (`--headless`) and windowed viewer.
- Numerical verification suites for spectral integration, BVH correctness and
  divergence-free projection.

### Changed
- First working end-to-end render: Cornell box with area light is produced to
  a tone-mapped PNG (see `examples/`). Direct lighting now uses **next-event
  estimation** with shadow rays, and the area-light emitter uses HDR radiance
  for a well-exposed image.

### Fixed
- Triangle buffer stride corrected to 9 floats/triangle (`base = tri * 9`), so
  brute-force scene intersection no longer reads corrupted geometry.
- Uniform `Params` layout aligned with real WGSL offsets (a `vec3<f32>` is 12
  bytes at 16-byte alignment, moving `fov`/`tri_count`/`majorant` to 92/140/144)
  — previously produced a consistently all-black render.
- Per-pixel RNG is now seeded so every texel/sample takes an independent random
  walk instead of sharing one `var<private>` stream.
- Dispersive glass base transmission set to 1.0 so the prism is transparent.
