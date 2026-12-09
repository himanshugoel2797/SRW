---
name: Validation
description: How to make results convincing to a domain expert (SRW / physical optics).
---

A passing run is not proof. Validate in this order, strongest first:

1. **Analytic ground truth** — compare to closed forms: Gaussian–Schell eigenpairs,
   propagated Gaussian RMS envelope, Airy pattern for a circular aperture,
   undulator resonance / critical energy.
2. **Exact-vs-approximate** — for numerical methods, compare against an exact
   reference on small cases (relative eigenvalue error, subspace angle,
   reconstruction error), across multiple seeds (mean ± std).
3. **Convergence** — refine mesh/rank/samples and show the observable converges.
4. **Invariants** — energy/norm conservation, orthonormality, non-negativity.
5. **Parity** — CPU vs GPU, single vs double precision, and cross-code
   (SRW / FOCUS / COMSYL).
6. **Cost** — wall-clock and peak memory vs a baseline, with hardware stated.

Report error-vs-rank and error-vs-time curves, not single numbers. State the
tolerance and why it is acceptable.
