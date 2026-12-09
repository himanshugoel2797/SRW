---
name: SRW Tuning
description: How to choose and validate SRW propagation parameters — mode selection, range/resolution heuristics, diagnostics, idealization, convergence, and analytic cross-checks.
---

Practical guidance for making SRW wavefront propagation **accurate and
efficient**: pick sane parameters, recognize bad ones, and prove convergence.
Pairs with `srw-propagation` (the parameter list and drift modes).

## The loop

1. Reason about the optical system first (sources, apertures, focus, distances).
2. Set initial parameters from the heuristics below.
3. Run; inspect the final wavefront **and** per-element meshes.
4. Diagnose; change **one parameter at a time** and re-run.
5. Validate: analytical cross-check + idealization test + convergence test.
6. Keep the parameter set that is both physical and cheap.

Analytical estimates are for **validation, not parameter selection**.

## Parameter mental model

For each element you control a **mode** (propagation-parameter entry `3`) and four
mesh factors: horizontal/vertical **range** (entries `5`,`7`) and
horizontal/vertical **resolution** (entries `6`,`8`).

- **range** widens the window (more points, same pitch).
- **resolution** densifies sampling (smaller pitch, same window).
- Both are factors; `1.0` is nominal. Shrinking is riskier than growing.

## Choosing initial parameters

- **Default drift mode: the quadratic-phase mode** (`1`) — it factors out the
  dominant quadratic phase before the FFT and is far more robust to
  undersampling than the standard Fourier mode (`0`).
- Use mode `0` only for a genuinely flat wavefront near a confirmed-converging
  waist. Use from-waist (`3`) / to-waist (`4`) only when the plane really is the
  waist; otherwise use `0`.
- Set window ≥ **3× the expected beam FWHM**; keep the outer ~10% of the mesh
  near zero intensity.
- Start resolution at `1.0`; `> 2–3` is rarely needed.
- **A large grid needed at a drift is a wrong-mode smell** — fix the mode before
  enlarging the grid.
- After a focusing element, increase range `2–4×`; a long far drift may allow
  lower resolution.
- **Minimize resizes**: prefer one generous upstream range/resolution; avoid
  shrink-then-expand and cascading growth.
- Do **not** change the source `nx,ny` for propagation — add points via
  resolution at the first optic (source *range* changes are fine).

## Diagnostics (check in this order: edge, aliasing, flux, convergence)

| Symptom | Response |
|---|---|
| mesh edge intensity ratio > 0.01 | beam on the edge — increase range; **never** acceptable for a Gaussian |
| > 0.05 | critical: flux loss + wavefront corruption |
| 0.001–0.01 | OK only for hard-edged aperture (sinc/Airy) diffraction |
| FWHM well below the diffraction limit | aliasing → raise resolution or change mode |
| FWHM ≫ estimate | clipping (range too small) or wrong mode near focus |
| x fine, y not (or vice versa) | astigmatism → per-axis params, or higher point count |
| flux lost with no aperture | range too small |
| FWHM oscillates with resolution | not converged |

Grid budget: `new_n ≈ old_n × range × resolution`; hard minimum **100 points/axis**,
target **150+**; the pitch must resolve ≥ 10–20 points across the FWHM.

## Idealization test

After initial tuning, replace focusing optics with ideal thin-lens + aperture
(same focal length: ellipse `f = p·q/(p+q)`, cylinder `f = R·sin θ / 2`), run, and
compare. **< 5% FWHM difference ⇒ parameters are adequate.** If it differs, test
one element at a time to separate numerical from physical effects. Restore after.

## Convergence test

Scale resolution (modes 0–2) or range (modes 3/4) by `0.5, 1.0, 1.5, 2.0`.
Converged when FWHM changes **< 10%** under a 0.5× change and edge ratio < 0.01.

## Analytical cross-check

Estimate expected size with ABCD/Gaussian math: `FWHM = 2.355 σ`,
diffraction limit `≈ 0.44 λ/NA`, Fresnel number `w²/(λ d)`,
`expected_fwhm = max(demag, diffraction_limit)`. Compare simulated FWHM and flux
to the estimate; **10–20% deviation is often acceptable**. Estimates are a
reference, not a hard bound, and are unreliable near Fresnel ≈ 1 or for heavily
clipped beams. Track flux conservation (`final/source`); crystal monochromators
legitimately lose flux.

## Pitfalls

- Changing several parameters at once hides the cause.
- `range`/`resolution` confusion: resolution multiplies **density**, not spacing.
- Trusting a single run — always convergence-test before declaring success.
- Auto-resize is an estimate; it does not guarantee every feature is resolved.
