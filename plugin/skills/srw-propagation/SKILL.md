---
name: SRW Propagation
description: SRW propagation parameters, mesh resizing, coordinate conventions, and drift modes.
---

How SRW propagates a wavefront through an element: the per-element propagation
parameter list, mesh resizing, output-frame control, and the drift propagator
modes. Derived from the SRW docs (propagation parameters, coordinate conventions,
drift). Create a drift with `SRWLOptD(_L, _treat)` and pair it with its parameter
list inside `SRWLOptC`.

## Propagation parameters (positional list, per element)

Supplied as a list for each element in `SRWLOptC`. Entries are positional:

| idx | meaning |
|----|---------|
| 0 | auto-resize **before** (0 off, 1 on, 2 iterative where supported) |
| 1 | auto-resize **after** |
| 2 | relative precision for auto-resize (1.0 nominal; larger = tighter) |
| 3 | propagator-specific mode/phase treatment (element-specific) |
| 4 | resize on Fourier side (1) vs coordinate side (0) |
| 5 | horizontal **range** factor |
| 6 | horizontal **resolution** factor |
| 7 | vertical range factor |
| 8 | vertical resolution factor |
| 9 | resize-center selection bits (1 x, 2 y, 3 both) |
| 10 | horizontal resize-center coordinate [m] |
| 11 | vertical resize-center coordinate [m] |
| 12–14 | output optical-axis vector (x,y,z) in the incident-beam frame |
| 15–16 | output horizontal-base vector (x,y) |
| 17 | horizontal wavefront radius Rx [m] (explicit-mesh resizing) |
| 18 | horizontal phase-center xc [m] (with non-zero Rx) |
| 19 | vertical radius Rz [m] |
| 20 | vertical phase-center zc [m] (with non-zero Rz) |

**Factors vs explicit mesh:** entries 5–11 normally specify factor-based resizing.
If entry 5 is ≤ 0, entries 6–11 instead give an explicit output mesh
(x start, x end, n_x, y start, y end, n_y; metres).

**Mode selector (entry 3)** is element-specific; for a drift it selects the drift
mode below. **Frame locking (12–16):** zero output-axis → element auto frame;
non-zero → manual output frame. **Curvature (17–20):** non-zero Rx/Rz applies
quadratic-phase handling during explicit resize with a ~1% radius-error estimate;
a center applies only with its non-zero radius. Vertical is `Rz`/`zc` in C++
(axis called `y` in the Python mesh).

## Coordinate conventions

- **Incident-beam frame:** `x` horizontal, `y` vertical, `z` along the beam;
  right-handed. Output-frame vectors (12–16) are expressed here.
- **Mirror local frame:** tangent `t`, normal `n`, sagittal `s = t × n`. Set via
  normal/tangent vectors or `SRWLOptMir.set_orient_ang` (radians; pitch about `s`,
  then yaw about the updated normal, then roll about the updated tangent).
- **Output wavefront frame:** propagation entries 12–14 give the output axis;
  15–16 the horizontal base; the third basis is derived by cross product. Keep
  them mutually perpendicular.

## Drift modes (entry 3)

- **0** — standard Fourier/angle propagation; truncated Taylor phase (4 terms).
  General purpose; accurate for small `|λ q⊥|`. `_treat=1` includes the on-axis
  `kL` phase.
- **1** — factor out leading quadratic phase; radii from wavefront moments. Use
  when the quadratic phase varies fast across the sampled field.
- **2** — same factoring, radii from stored curvature + uncertainty. Simpler;
  relies on stored radii.
- **3** — propagation from the waist (single FFT + input/output quadratic phases).
- **4** — propagation to the waist (curvature cancels the input phase factor).
- **5** — propagation to the waist beyond paraxial (square-root phase). Waist
  assumption retained; no evanescent components.

Output sampling `Δx_out ≈ λL/(N Δx_in)`: extending the input grid with zeros
(mode 3/4) densifies output samples without adding information.

## Pitfalls

- The library may **modify the mesh**; `deepcopy` before propagating.
- Auto-resize does not guarantee features are resolved — check the output mesh
  and repeat with finer sampling.
- Mode 3/4 assume the input/output is at the waist; use mode 0 for arbitrary planes.
- Getting the parameter list length/order wrong is a common bug (entries are
  positional).
- A "resolution factor" multiplies sampling **density**, not spacing.
- Entry `5 ≤ 0` silently reinterprets entries `6`–`11` as an explicit mesh.
- A requested resize center outside the incoming mesh is silently ignored.
- `SRWLOptD(_treat=0)` (the default) omits the on-axis `kL` phase — use `_treat=1`
  when absolute phase matters.
- The explicit-resize radius-error estimate is fixed at 1% of `|radius|`
  internally (not user-settable).
