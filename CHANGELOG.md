# Changelog

All notable changes to HELIOS-RT are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and adheres to
[Semantic Versioning](https://semver.org/).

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
