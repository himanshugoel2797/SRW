---
name: SRW Scripting
description: How to write idiomatic SRW Python scripts (srwpy) — API usage, ordering, units, precision, and pitfalls.
---

Derived from the SRW examples and `srwlib.py`. Follow this when writing scripts
that *use* SRW. Full detail with file:line refs is in `reference.md` beside this
skill.

## Two styles

- **Low-level** (`examples/SRWLIB_Example01–19`): build `SRWL*` structures and
  call `srwl.*` functions directly.
- **High-level virtual beamline** (`Example20/21`): `srwl_bl.SRWLBeamline` with
  `set_optics` + `varParam` + `calc_all`. Prefer this for beamline studies.

## Import (guarded, as the examples do)

```python
try:
    from srwlib import *
    from uti_plot import *
except:
    from srwpy.srwlib import *
    from srwpy.uti_plot import *
```
`from srwpy.srwlib import *` also exposes `array`, `deepcopy`, `sqrt`, `log`, and
binds the C extension as `srwl`.

## Canonical skeleton (order matters)

1. Magnetic field: `SRWLMagFldU([SRWLMagFldH(...)], undPer, numPer)` → `SRWLMagFldC([und], array('d',[xc]), ...)`.
2. Electron beam: `SRWLPartBeam()`; set `Iavg`, `partStatMom1.{x,y,z,xp,yp,gamma}`.
3. Precision: `arPrecPar = [meth, relPrec, zStartInteg, zEndInteg, npTraj, useTermin, sampFact]`.
4. Wavefront+mesh: `SRWLWfr().allocate(ne,nx,ny)`; set `mesh.*`; `wfr.partBeam = elecBeam`.
5. Radiation: `srwl.CalcElecFieldSR(wfr, 0, magFldCnt, arPrecPar)` (or `srwl.CalcElecFieldGaussian`).
6. Intensity: `srwl.CalcIntFromElecField(arI, wfr, pol, intType, depType, e, x, y)`.
7. Save/plot: `srwl_uti_save_intens_ascii` / `uti_plot`.

With optics: build `SRWLOpt*`, wrap in `SRWLOptC([opts],[propPar])`, then
`srwl.PropagElecField(wfr, optBL)`.

## Units

SI: m, rad, T, A, s; photon energy in **eV**; `gamma = E[GeV]/0.51099890221e-03`.

## Key names

Classes `SRWLParticle/PartBeam`, `SRWLMagFld*`, `SRWLGsnBm`, `SRWLPtSrc`,
`SRWLRadMesh`, `SRWLStokes`, `SRWLWfr`, `SRWLOpt*`, `SRWLOptC`, `SRWLDet`.
Functions `srwl.CalcElecFieldSR/Gaussian`, `srwl.PropagElecField`,
`srwl.CalcIntFromElecField`, `srwl.CalcPowDenSR`, `srwl.CalcStokesUR`.
Helpers `srwl_opt_setup_*`, `srwl_uti_*`, `srwl_wfr_emit_prop_multi_e`.

## Pitfalls

- The library **may modify the mesh**: `deepcopy` before propagating.
- Intensity arrays are `array('f', ...)`; **phase must be `'d'`**.
- Extraction `depType` codes: 0=energy, 1=x, 2=y, 3=x&y (see examples).
- Set `arPrecPar` method/precision deliberately; they change results.
- Free memory (`del wfr`, `wfr.delE()`); resize to cut ranges.
- Only single-precision fields are supported on the main path.

## High-level beamline

```python
from srwpy import srwl_bl
v = srwl_bl.srwl_uti_parse_options(srwl_bl.srwl_uti_ext_options(varParam), use_sys_argv=True)
op = set_optics(v)
srwl_bl.SRWLBeamline(_name=v.name).calc_all(v, op)
```

See `reference.md` for the full, referenced guide.
