# Physics Notes

This document collects the mathematical model behind HELIOS-RT: how light is
carried across wavelengths, how the volumetric fluid is advanced, and how the
tracer and the solver talk to each other.

All quantities are in SI units unless noted; wavelengths are expressed in
nanometres in shader code but converted to metres for the physical laws.

---

## 1. Light as spectra, not RGB

Standard renderers map light through three color channels. HELIOS-RT routes a
single wavelength `λ` through each light path and integrates over the observer
last. This is what makes dispersion and thermal emission physical rather than
faked.

### Radiative Transfer Equation

For a radiance field `L` along a direction `ω`, the equation is

```
ω·∇L(x,ω) = -σ_t(x) L(x,ω) + σ_s(x) ∫ p(ω,ω') L(x,ω') dω'
            + σ_a(x) B(λ, T(x))
```

where `σ_s`, `σ_a`, `σ_t = σ_s + σ_a` are the scattering, absorption and
extinction coefficients, `p` is the phase function, and `B(λ,T)` is the
blackbody emission of the participating medium.

### CIE 1931 observer

We convert a per-pixel spectral radiance to a displayable color with the CIE
1931 `2°` standard observer, approximated with the analytic Gaussian fits of
Wyman et al. (2013). Integration over `λ ∈ [380, 780] nm` produces XYZ tristimulus
values which are then mapped to sRGB (D65 white point).

### Hero Wavelength sampling

Instead of tracing a full continuous spectrum per ray, we apply the technique of
Wilkie et al. (2014): sample a primary *hero* wavelength `λ₀` uniformly, and a
small set of stratified companion wavelengths `λₖ = 380 + mod(λ₀-380 + 100k, 400)`.
Multiple-importance-sampling weights combine the companions for dispersive paths.
The host currently drives most samples through `λ₀`, with companions being
introduced on successive accumulation passes.

### Cauchy dispersion

A dielectric index of refraction is wavelength dependent:

```
n(λ) = A + B/λ²        (λ in nm)
```

Each refraction event in the shader evaluates `n(λ)` at the ray's own wavelength,
so a white beam entering a prism exits spread across a continuous rainbow.

---

## 2. Planck blackbody emission

A hot emitter radiates per unit wavelength with Planck's law:

```
B(λ,T) = (2 h c² / λ⁵) · 1 / (exp(h c / (λ k_B T)) - 1)
```

In the shaders this appears as `blackbody(lambda_nm, temp)`, normalized to a
`[0,1]` band weight by `blackbody_weight` for a stable fire / light look. At
`T ≈ 5600 K` the weight is near unity across the visible band (a warm-white
area light); a flame core at `1000–3500 K` glows deep red then shifts to
yellow-white as temperature rises.

---

## 3. Eulerian incompressible Navier-Stokes

The fluid lives on a `N³` staggered-equivalent grid stored as packed
`vec4<f32>` fields (velocity `u`, pressure `p`, smoke density `ρ`, temperature
`T`). Each timestep is a fractional-step projection:

```
1. Advection:     ∂q/∂t + (u·∇) q = 0        (MacCormack, 2nd order)
2. Forces:        f_buoy = (α T - β ρ) ĵ,     vorticity confinement (N × ω)
3. Projection:    ∇² p = (ρ₀/Δt) ∇·u          (Jacobi, red-black)
                  u ← u - Δt/ρ₀ ∇p            →  ∇·u = 0
```

### Advection

Semi-Lagrangian **MacCormack** advection traces backward along the velocity field
to sample the previous timestep, then applies a forward correction with a
flux-limiter clamp that prevents overshoot (energy/spurious-oscillation control
on coarse grids).

### Vorticity confinement

```
ω = ∇×u
N = ∇|ω| / |∇|ω||                (normalized gradient of vorticity magnitude)
f_vort = ε h (N × ω)
```

This re-injects the fine-scale turbulence that low resolutions tend to diffuse
away, keeping smoke curls alive with a controllable strength `ε`.

### Incompressibility projection

The discrete velocity divergence `∇·u` is computed, a pressure Poisson problem

```
∇² p = (ρ₀ / Δt) ∇·u
```

is relaxed over a fixed number of **Jacobi** iterations (using a red-black
sweep to avoid write conflicts), and the pressure gradient is subtracted:

```
u ← u - (Δt / ρ₀) ∇p
```

so the new field is (approximately) divergence-free. `tests/test_fluid_math.rs`
checks that a single projection reduces the discrete divergence by over 90%.

---

## 4. Coupling tracer ↔ solver

The fluid is not a separate visualization: it is the same storage buffer the
path tracer samples. When a ray crosses the fluid bounding box, the tracer
steps along the segment and, at each step:

- reads `(density ρ, temperature T, velocity u)` from the fluid field,
- accumulates **volumetric emission** `(1 - exp(-σ_maj ρ Δt)) · B(λ, T)`,
- adds Henyey-Greenstein **in-scatter** toward the viewer,
- attenuates throughput by `exp(-σ_maj ρ Δt)` (a Woodcock/majorant-style majorant
  extinction `σ_maj` keeps the medium absorption-bounded).

Because the fluid field is updated by the projection solver on the GPU right
before tracing, the tracer always sees the latest simulation state.

---

## 5. Surface rendering

- **Lambertian** surfaces multiply throughput by albedo/π and sample a cosine
  hemisphere. Direct light is added with **next-event estimation**: each area
  light is sampled directly over its triangles and tested with a shadow ray.
- **GGX conductors** reflect with a cosine hemisphere oriented by the normal and
  modulate by base color (roughness-dependent lobe).
- **Cauchy dielectrics** refract via Snell's law computed at the ray's wavelength,
  falling back to reflection on total internal reflection.
