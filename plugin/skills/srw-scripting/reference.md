# SRW Python Scripting & API Usage — Style Guide

Extracted strictly from the SRW sources at `/tmp/opencode/srw_repo/env/python/srwpy/`
(examples + `srwlib.py`, `srwl_bl.py`, helper modules). Every claim below is
backed by a `file:line` reference. Anything uncertain is flagged **[UNCERTAIN]**.

Convention for references: `E##` = `examples/SRWLIB_Example##.py`; `srwlib.py`,
`srwl_bl.py`, `uti_plot.py`, `uti_math.py` are the top-level modules in
`env/python/srwpy/`.

---

## 0. The two scripting styles

There are exactly two idiomatic styles in the repo:

1. **Low-level `srwl.*` style** (Examples 01–19): import `srwlib`, build
   `SRWL*` structures by hand, call `srwl.CalcElecFieldSR`,
   `srwl.PropagElecField`, `srwl.CalcIntFromElecField`, etc. directly.
2. **High-level virtual-beamline style** (Examples 20, 21): import `srwl_bl`,
   define a `set_optics(v)` function and a `varParam` option list, then call
   `srwl_bl.SRWLBeamline(_name=...).calc_all(v, op)`. See §9.

Use style 1 when you need full control; use style 2 for beamline/Sirepo-style
parameter sweeps and MPI runs.

---

## 1. Import conventions

Every low-level example uses the same guarded import so it works both from the
source tree and as an installed `srwpy` package (`E01:9-16`, `E03:8-15`,
`E04:9-16`, `E06:10-17`, `E15:13-22`, `E16:13-22`):

```python
try: #OC15112022
    import sys
    sys.path.append('../')
    from srwlib import *
    from uti_plot import *
except:
    from srwpy.srwlib import *
    from srwpy.uti_plot import *
```

`from srwlib import *` pulls in far more than the SRWL classes. `srwlib.py`
itself does (`srwlib.py:12-14`):

```python
from array import *      # -> array(...)
from math import *       # -> sqrt, log, cos, sin, pi, ...
from copy import *       # -> deepcopy, copy
```

and binds the compiled C extension as `srwl` (`srwlib.py:8`:
`from . import srwlpy as srwl`). So `array`, `deepcopy`, `sqrt`, `log` are
available **without** an explicit import — examples rely on this
(`E03:94` uses bare `array`, `E04:123` uses bare `deepcopy`).

**What to import for what:**

| Need | Module / symbol | Example ref |
|---|---|---|
| Core classes + `srwl.*` C API | `from srwpy.srwlib import *` | `E03:14` |
| Plotting (`uti_plot1d/2d/2d1d/1d_m`, `uti_plot_show`) | `from srwpy.uti_plot import *` | `E03:15` |
| Math helpers (`matr_prod`, `fwhm`, `interp_*`) | `from srwpy.uti_math import ...` | `E15:17,21`, `E16:17,21` |
| Sample/scattering optics setup | `from srwpy.srwl_uti_smp import *` | `E17:15,19` |
| Random 3D object samples | `from srwpy import srwl_uti_smp_rnd_obj3d` | `E19:15,20` |
| Virtual beamline API | `from srwpy import srwl_bl`, `from srwpy import srwlib` | `E20:26-27`, `E21:25-26` |
| Low-level IO helpers | `uti_io`, `uti_plot_com` (used internally) | `uti_io.py` |

MPI master gating uses `srwl_uti_proc_is_master()` (`srwlib.py:7010`), e.g.
`E11:254`.

---

## 2. Canonical low-level script skeleton

Real ordering, quoted from `E03` (a minimal undulator → spectrum + intensity
script). This is the representative sequence:

1. **Undulator magnetic field** (`E03:42-43`):
```python
und = SRWLMagFldU([SRWLMagFldH(1, 'v', By, phBy, sBy, 1), SRWLMagFldH(1, 'h', Bx, phBx, sBx, 1)], undPer, numPer)
magFldCnt = SRWLMagFldC([und], array('d', [xcID]), array('d', [ycID]), array('d', [zcID]))
```

2. **Electron beam** (`E03:46-53`):
```python
elecBeam = SRWLPartBeam()
elecBeam.Iavg = 0.5
elecBeam.partStatMom1.x = 0.; elecBeam.partStatMom1.y = 0.
elecBeam.partStatMom1.z = -0.5*undPer*(numPer + 4)
elecBeam.partStatMom1.xp = 0; elecBeam.partStatMom1.yp = 0
elecBeam.partStatMom1.gamma = 3./0.51099890221e-03
```

3. **Precision parameters** (`E03:56-63`) — see §5.

4. **Wavefront + mesh** (`E03:66-87`): one `SRWLWfr` for a spectrum vs photon
   energy, one for a fixed-energy 2D wavefront. `wfr.partBeam = elecBeam`.

5. **Radiation calculation** (`E03:91,98`):
```python
srwl.CalcElecFieldSR(wfr1, 0, magFldCnt, arPrecPar)   # 2nd arg: precalc trajectory or 0
```

6. **Intensity extraction** (`E03:94-95,101-102`):
```python
arI1 = array('f', [0]*wfr1.mesh.ne)
srwl.CalcIntFromElecField(arI1, wfr1, 6, 0, 0, wfr1.mesh.eStart, wfr1.mesh.xStart, wfr1.mesh.yStart)
arI2 = array('f', [0]*wfr2.mesh.nx*wfr2.mesh.ny)
srwl.CalcIntFromElecField(arI2, wfr2, 6, 0, 3, wfr2.mesh.eStart, 0, 0)
```

7. **Save / plot** (`E03:107-114`) — `srwl_uti_save_intens_ascii` + `uti_plot*`.

With **optics and propagation** (`E04:80-98,120-136`): build
`SRWLOptL`/`SRWLOptD`, wrap in `SRWLOptC([opts],[propPar...])`, then
`srwl.PropagElecField(wfr, optBL)`. Full sequence:

```
electron beam -> magFldCnt -> wfr(+mesh) -> CalcElecFieldSR
   -> CalcIntFromElecField (before)
   -> SRWLOptC(...) -> PropagElecField
   -> CalcIntFromElecField (after)
```

For a **Gaussian source** replace step 4-5 with `SRWLGsnBm` +
`srwl.CalcElecFieldGaussian(wfr, GsnBm, arPrecPar)` (`E15:88-102,153`;
`E16:46-89`). `CalcElecFieldGaussian` takes `arPrecPar = [sampFactNxNyForProp]`
(one element, `E15:119-120`).

---

## 3. Key classes and functions

### Classes (constructor refs in `srwlib.py`)
- `SRWLParticle(_x,_y,_z,_xp,_yp,_gamma,_relE0,_nq)` — `srwlib.py:68`. `relE0=1`
  electron, `nq=-1` electron charge (`E01:35-42`).
- `SRWLPartBeam(_Iavg,_nPart,_partStatMom1,_arStatMom2)` — `srwlib.py:110`.
  `arStatMom2` is a 21-element `array('d')`; index meanings documented at
  `srwlib.py:119-139` (e.g. `[0]=<(x-x0)^2>`, `[10]=<(E-E0)^2>/E0^2`). Helpers
  `from_Twiss(...)` (`:146`), `from_RMS(...)` (`:173`), `drift(_dist)` (`:196`).
- `SRWLMagFldH(_n,_h_or_v,_B,_ph,_s,_a)` — `srwlib.py:308` (undulator harmonic).
- `SRWLMagFldU(_arHarm,_per,_nPer)` — `srwlib.py:327`; `.set_sin(...)`
  (`:347`), `.get_K()` (`:366`), `.K_2_B()` (`:377`), `.get_E1()` (`:383`).
- `SRWLMagFldM(_G,_m,_n_or_s,_Leff,_Ledge,_R)` — `srwlib.py:277` (multipole).
- `SRWLMagFldS(_B,_Leff)` — `srwlib.py:297` (solenoid).
- `SRWLMagFld3D(...)` — `srwlib.py:213` (tabulated 3D field, `E01:84`).
- `SRWLMagFldC(_arMagFld,_arXc,_arYc,_arZc,...)` — `srwlib.py:412`; `.allocate(n)`,
  `.add(...)`, `.combine(...)`.
- `SRWLGsnBm(...)` — `srwlib.py:745` (coherent Gaussian beam params).
- `SRWLPtSrc(...)` — `srwlib.py:785` (point source).
- `SRWLRadMesh(...)` — `srwlib.py:805`.
- `SRWLStokes(_arS,_typeStokes,...)` — `srwlib.py:928`; `.allocate(ne,nx,ny,...)`
  (`:988`); `.add_stokes`, `.to_int`, `.to_deg_coh`, `.extr_save_pol_comp`.
- `SRWLWfr(...)` — `srwlib.py:2205`; `.allocate(ne,nx,ny,_EXNeeded,_EYNeeded,_typeE,_backupNeeded)`
  (`:2290`); `.delE`, `.addE`, `.calc_stokes`, `.sim_src_offset`.
- Optical elements: `SRWLOptD(_L)` `:2913`, `SRWLOptA(_shape,_ap_or_ob,_Dx,_Dy,_x,_y)`
  `:2924`, `SRWLOptL(_Fx,_Fy,_x,_y)` `:2943`, `SRWLOptAng` `:2958`,
  `SRWLOptShift` `:2969`, `SRWLOptZP` `:2980`, `SRWLOptWG` `:3035`,
  `SRWLOptT` `:3052`, `SRWLOptMirPl/El/Hyp/Par/Sph/Tor` `:3514-3822`,
  `SRWLOptG` (grating) `:3881`, `SRWLOptCryst` `:4082`, `SRWLOptC` (container)
  `:4419`, `SRWLOptI` (interferometer) `:4556`.
- `SRWLDet(...)` — `srwlib.py:6782`; `.treat_int(_stk,_mesh)` (`:6821`),
  `.get_mesh()` (`:6876`).
- `SRWLPrtTrj` — `srwlib.py:625` (trajectory storage).
- `SRWLKickM` — `srwlib.py:713`.

### C-API functions (bound as `srwl.*`; signatures from embedded help `srwlib.py:12093-12405`)
- `srwl.CalcElecFieldSR(_wfr,_inPrtTrj,_inMagFldC,_inPrec)` — help `:12133`.
  `_inPrtTrj=0` → compute SR from `_inMagFldC`.
- `srwl.CalcElecFieldGaussian(_wfr,_inGsnBm,_inPrec)` — help `:12161`.
- `srwl.CalcElecFieldPointSrc(_wfr,_inPtSrc,_inPrec)` — help `:12170`.
- `srwl.CalcIntFromElecField(_arI,_inWfr,_inPol,_inIntType,_inDepType,_inE,_inX,_inY[, _Meth, _FldTrj, _Dev])`
  — help `:12212`. Extra optional args confirmed in C (`cpp/.../srwlpy.cpp:5007`,
  format `"OOOOOOOO|OOO"`); examples pass `None, None, tryUsingGPU`
  (`E15:155`). Code meanings: `_inPol` `:12216-12223`, `_inIntType`
  `:12224-12234`, `_inDepType` `:12235-12242`.
- `srwl.PropagElecField(_wfr,_inOptC[, _Int, _Dev])` — help `:12299`; optional
  GPU/dev args confirmed `srwlpy.cpp:5352`; examples `srwl.PropagElecField(wfr, opBL, None, tryUsingGPU)` (`E15:174`).
- `srwl.CalcStokesUR(_stk,_inElBeam,_inUnd,_inPrec)` — help `:12179`.
- `srwl.CalcPowDenSR(_stk,_inElBeam,_inPrtTrj,_inMagFldC,_inPrec)` — help `:12194`.
- `srwl.CalcPartTraj(_prtTrj,_inMagFldC,_inPrec)` — help `:12104`.
- `srwl.CalcMagnField(_outMagFld3DC,_inMagFldC,_inPrec)` — help `:12093`.
- `srwl.ResizeElecField(_wfr,_inType,_inPar)` — help `:12255` (used `E14:303`).
- `srwl.SetRepresElecField(_wfr,_inRepr)` — help `:12293` (`E14:308,352`).
- `srwl.UtiFFT`, `srwl.UtiConvWithGaussian`, `srwl.UtiIntInf`, `srwl.UtiIntProc`
  — helps `:12306-12394`.

### Python-level helpers (in `srwlib.py`)
- `srwl_uti_save_intens_ascii(...)` `:7032`; `srwl_uti_read_intens_ascii` `:7112`.
- `srwl_uti_save_intens_hdf5(...)` `:7144`; `srwl_uti_read_intens_hdf5` `:7259`.
- `srwl_uti_save_intens(..., _form='ascii')` dispatcher `:7358`.
- `srwl_uti_save_intens_hdf5_exp(...)` (XPCS detector frames) `:7377`.
- `srwl_uti_save_wfr_hdf5` `:7744`; `srwl_uti_save_wfr_cm_hdf5` `:7484`.
- `srwl_opt_setup_CRL(...)` `:4590`; `srwl_opt_setup_surf_height_1d(...)` `:5795`;
  `srwl_opt_setup_transm_*` in `srwl_uti_smp.py` (`:251,455,808`).
- `srwl_wfr_emit_prop_multi_e(...)` `:8734` (multi-electron / partial coherence).

---

## 4. Unit conventions (all SI + eV, as written in code)

| Quantity | Unit | Code evidence |
|---|---|---|
| Positions, sizes, wavelengths, drift lengths | **metres [m]** | `wfr.mesh.xStart = -0.001` `E03:83`; `SRWLOptD(20.)` `E04:81` |
| Angles / divergences | **radians [rad]** | `part.xp = 0` `E01:38`; `_ang_graz=1.8e-3` `E09:110` |
| Magnetic field | **tesla [T]** | `By = 0.57 #Peak Vertical field [T]` `E03:33` |
| Photon energy | **electron-volt [eV]** | `wfr.mesh.eStart = 10. #Initial Photon Energy [eV]` `E03:70` |
| Time | **seconds [s]** (traj. uses `c*t` in [m]) | `GsnBm.sigT = 10e-12 #Pulse duration [fs]` `E15:100`; `ctStart`/`ctEnd` in `E01:116-118` |
| Current | **ampere [A]** | `elecBeam.Iavg = 0.5` `E03:47` |
| Energy (beam) | **GeV** in helper APIs | `_en_elec` in `SRWLMagFldU.get_E1` `:385` |
| Attenuation length | **[m]** | `matAttenLen = 2.48644e-06` `E17:113` |
| Phase | **[rad]** | phase output saved with units `'rad'` `E07:87` |

`part.gamma` is set from energy via `E[GeV]/0.51099890221e-03` (electron rest
mass in GeV), e.g. `3./0.51099890221e-03` (`E03:53`). Conversion helper
`srwl_uti_ph_en_conv(_x,_in_u,_out_u)` (`srwlib.py:6893`) handles eV↔nm etc.

---

## 5. Precision / representation parameters

`arPrecPar` for SR calculations is a 7-element list, documented at
`E03:56-63` and authoritatively at `srwlib.py:12147-12159`:

```python
meth = 1          # SR calculation method: 0-"manual", 1-"auto-undulator", 2-"auto-wiggler"
relPrec = 0.01    # relative precision (or step size for meth=0)
zStartInteg = 0   # longitudinal position to start integration (effective if < zEndInteg)
zEndInteg = 0     # longitudinal position to finish integration (effective if > zStartInteg)
npTraj = 20000    # number of points for trajectory calculation
useTermin = 1     # terminating terms: 0=none, 1=both, 2=upstream only, 3=downstream only
sampFactNxNyForProp = 0   # sampling factor for adjusting nx, ny (effective if > 0)
arPrecPar = [meth, relPrec, zStartInteg, zEndInteg, npTraj, useTermin, sampFactNxNyForProp]
```
(`E03:56-63`; the `useTermin` 0/1/2/3 enumeration is in `srwlib.py:12154-12158`.)

- `meth=2` ("auto-wiggler") is used for Gaussian/BM cases (`E16:79`).
- For `CalcPartTraj`, precision is a different list: `arPrecPar=[1]` where `[0]`
  is the R-K integration method (1 or 2) (`E01:47-53`, `E02:41-47`).
- For `CalcElecFieldGaussian`/`CalcElecFieldPointSrc`, `_inPrec` is
  `[sampFactNxNyForProp]` (`E15:120`, `srwlib.py:12167-12168`).
- `CalcStokesUR` `_inPrec` = `[harm_init, harm_fin, long_prec, azim_prec, flux_or_int]`
  (`E06:66-71`, `srwlib.py:12188-12192`).
- `CalcPowDenSR` `_inPrec` = `[prec, near_or_far, z_start, z_fin, npTraj]`
  (`E06:73-78`, `srwlib.py:12206-12210`).
- `srwl_wfr_emit_prop_multi_e` `_sr_rel_prec` may be one float **or** a 5-list
  `[rel_prec, zStart, zEnd, npTraj, useTermin]` (`srwlib.py:8818-8826`).

**Representation parameters** are attributes, not precision args:
- `SRWLWfr.numTypeElFld` = `'f'` or `'d'` (`srwlib.py:2219,2260`); help notes
  "double is not yet supported" for the E-field (`srwlib.py:2297`), so examples
  use `'f'` and `wfr.allocate(...)` defaults (`E03:68`). `arEx`/`arEy` are
  complex float pairs; `numTypeElFld` is stored/round-tripped through HDF5
  (`srwlib.py:7237,7312-7319`).
- `SRWLWfr.presCA` (0=coords,1=angles) and `presFT` (0=frequency,1=time)
  (`srwlib.py:2270-2271`); time-domain example sets `wfr.presFT = 1` and puts
  times in `mesh.eStart/eFin` (`E14:170-172`).
- `SRWLWfr.unitElFld` (0=arb.,1=sqrt(Phot/s/.1%bw/mm^2),2=sqrt(J/eV/mm^2) or
  sqrt(W/mm^2)) (`srwlib.py:2272`); set e.g. `E09:70`, `E17:75`.

---

## 6. Mesh / sampling setup

`SRWLRadMesh` fields (constructor `srwlib.py:805-845`): `eStart,eFin,ne`
(photon energy/time), `xStart,xFin,nx` (horizontal pos/angle), `yStart,yFin,ny`
(vertical), `zStart` (longitudinal), plus `nvx/nvy/nvz`, `hvx/hvy/hvz`, `arSurf`.

Typical setup — allocate order is always `(ne, nx, ny)`:

```python
wfr = SRWLWfr()
wfr.allocate(1, 100, 100)                 # ne=1 fixed energy, 100x100 transverse
wfr.mesh.zStart = 20.                     # observation distance [m]
wfr.mesh.eStart = 1095.; wfr.mesh.eFin = 1095.
wfr.mesh.xStart = -0.001; wfr.mesh.xFin = 0.001
wfr.mesh.yStart = -0.001; wfr.mesh.yFin = 0.001
wfr.partBeam = elecBeam
```
(`E04:66-75`.)

- Fixed-energy 2D: `allocate(1, Nx, Ny)`; spectrum vs energy: `allocate(Ne, 1, 1)`
  (`E03:68,79`).
- `SRWLStokes.allocate(ne,nx,ny)` same order (`E06:82,92`).
- Transverse ranges are chosen around the expected beam size, e.g. 8×RMS
  divergence × source distance (`E09:75`), or a few 10s of µm (`E17:78`).
- `sampFactNxNyForProp` (0/1/3/5 in examples) auto-scales `nx,ny` for
  propagation; comment: "may be modified by the library!" (`E04:67`).
- `mesh.get_dep_type()` (`srwlib.py:913`) maps `(ne,nx,ny)` to a dependency
  code 0-6, matching `_inDepType` of `CalcIntFromElecField`.

---

## 7. Idiomatic patterns

**Flat typed arrays via `array`** (imported from `array` inside `srwlib`):
- Intensity buffers are single-precision `'f'`, length `ne*nx*ny` (or `nx`/`ny`
  for 1D cuts) and C-aligned (inner loop = energy, outer = y):
  `arI = array('f', [0]*wfr.mesh.nx*wfr.mesh.ny)` (`E04:124`).
- **Phase buffers must be `'d'`**: `array('d', [0]*nx*ny) #note it should be 'd'`
  (`E07:85,232,271`; `E09:228`).
- 1D cuts: `array('f', [0]*wfr.mesh.nx)` with `depType=1`, and
  `[0]*wfr.mesh.ny` with `depType=2` (`E03:116-121`).

**Extraction**: always `srwl.CalcIntFromElecField(buf, wfr, pol, intType, depType, e, x, y)`.
Common codes used by examples: `(6,0,3,...)` = total polarization, single-e
intensity, vs x&y (`E03:102`); `(6,0,0,...)` = vs energy (`E03:95`);
`(0,4,3,...)` = horizontal-pol radiation phase (`E07:86`); `(6,2,0,...)` =
single-e flux vs energy (`E14:62`); `(6,7,3,...)` = fluence (`E14:83`).

**Saving**: `srwl_uti_save_intens_ascii(arI, mesh, path, 0, _arLabels=[...], _arUnits=[...])`
(`E03:107`, `E09:218-219`). HDF5: `srwl_uti_save_intens_hdf5` (`:7144`) or the
`_form='hdf5'` dispatcher (`:7358`); detector-frame HDF5 via
`srwl_uti_save_intens_hdf5_exp(..., _exp_type='XPCS', _dt=..., _dist_smp=...)`
(`E19:271`). Whole-wavefront HDF5: `srwl_uti_save_wfr_hdf5` (`:7744`).

**Reading data**: `srwl_uti_read_data_cols(path, _str_sep='\t', _i_col_start=0, _i_col_end=1)`
(`E09:121`); `srwl_uti_read_intens_ascii` (`:7112`); image via `uti_io.read_image`.

**Plotting**: `uti_plot1d`, `uti_plot2d`, `uti_plot2d1d`, `uti_plot1d_m`,
`uti_plot_show()` (`uti_plot.py:75-234`). They accept an optional `units` tuple
for axis rescaling. Examples call `uti_plot_show()` once at the end (blocks).

**Deep-copy before propagation** to preserve the pre-propagation wavefront/mesh:
`mesh0 = deepcopy(wfr.mesh)` then propagate (`E04:123,139`).

---

## 8. Pitfalls visible in the code/comments

- **Mesh may be modified by the library** during `CalcElecFieldSR` /
  `PropagElecField`. Always snapshot with `deepcopy` before propagating
  (`E04:67` "may be modified by the library!", `E04:123`).
- **Phase arrays must be `'d'`** (double), while intensity arrays are `'f'`
  (`E07:85`).
- **Method selection matters**: `meth=0` needs a step size in `_inPrec[1]`;
  `meth=1/2` need a relative precision; `E16` uses `meth=2` for a Gaussian/BM
  context (`E16:79`).
- **Propagation parameter tuning is non-trivial**: "The optimal values of
  propagation parameters may depend on photon energy and optical layout"
  (`E09:201`). `arProp[i][3]` values 2/3/4 trigger special quadratic-phase /
  strict-RxRy / FFT-resize treatments (`E12:241` `#[3]=2 Ensures manipulation
  with strict values of Rx, Ry`).
- **Memory**: large `array('f',[0]*nTot)` allocations, explicit `del wfr1`,
  `delE()` (`srwlib.py:2342`), and resizing to cut ranges/memory (`E14:311-313`)
  are common. Multi-e loops are flagged "takes a lot of time" (`E11:310`).
- **GPU**: the last optional arg of `CalcIntFromElecField` and `PropagElecField`
  is a device flag; examples guard it with `tryUsingGPU` and pass `None, None,
  tryUsingGPU` / `None, tryUsingGPU` (`E15:155,174`; `E09:216,237`). For
  multi-e, `srwl_wfr_emit_prop_multi_e(_gpu_f=...)` is the fraction of
  wavefronts on GPU, `0<=_gpu_f<=1` (`srwlib.py:8750,8805`; handled
  `:10368-10434`).
- **Numerical/energy conversion constant**: `E12:130` notes "in C part of SRW
  '1.239842' is used" — keep the same constant to match the C core.
- **Complex E-field type**: only `'f'` is supported in practice for `arEx/arEy`
  (`srwlib.py:2207` comment "only 'f' (float) is supported for the moment (Jan. 2011)").
- **Detector processing is not supported for mutual intensity** except for
  `_char` 6/61/7 (`srwlib.py:8814`).
- **Far-field vs near-field**: `CalcPowDenSR` `_inPrec[1]` selects 1-"near
  field" / 2-"far field" (`srwlib.py:12207`).

---

## 9. High-level `srwl_bl.SRWLBeamline` API (alternative style)

Class `SRWLBeamline` (`srwl_bl.py:58`), constructor
`__init__(_name='', _e_beam=None, _mag_approx=None, _mag=None, _gsn_beam=None, _op=None)`
(`:69`). Key methods:

- `set_e_beam(_e_beam_name='', _e_beam=None, _i=-1, _ens=-1, _emx=-1, _emy=-1,
  _dr=0, _x=0, ..., _e=None, ..., _betax=None, ..., _sigx=None, ...)` — `:158`.
  Accepts a beam **name** (looked up via `srwl_uti_src_e_beam`, `srwl_uti_src.py:49`),
  an `SRWLPartBeam`, or Twiss/RMS parameters (`from_Twiss`/`from_RMS`).
- `set_und_sin(_per=0.02, _len=1, _bx=0, _by=0, _phx=0, _phy=0, _sx=1, _sy=1, _zc=0, _add=0)`
  — `:308`; builds `self.mag_approx`.
- `set_mag_multipole(...)` `:344`, `set_mag_kick(...)` `:394`,
  `set_und_tab(_gap, ...)` `:531`, `set_gsn_beam(...)` `:741`, `set_pt_src(...)` `:780`.
- `set_optics(_op, _v=None)` — `:797`; can call `_v.op_func(_v)` to build optics.
- `set_detector(...)` `:828` → returns an `SRWLDet`.
- Calculation methods: `calc_sr_se(_mesh, _samp_fact, _meth, _rel_prec, _pol, ...)`
  `:1037`, `calc_rad_gsn(...)` `:1168`, `calc_rad_pt_src(...)` `:1284`,
  `calc_ur_spec_me(...)` `:1473`, `calc_arb_spec_me(...)` `:1554`,
  `calc_pow_den(...)` `:1643`, `calc_wfr_prop(_wfr, _pres_ang, _pol, _int_type,
  _dep_type, _fname, _det, _rad_view, _try_gpu)` `:1939`,
  `calc_wfr_emit_prop_me(...)` `:2077`.
- `calc_all(_v, _op=None)` — `:2763`: sets up beam, field, and runs all
  calculations selected by flags in `_v` (the `varParam` object).

Canonical driver (from `E20:512-521`, `E21:493-507`):

```python
def main():
    if srwlib.srwl_uti_proc_is_master(): print(help_str)
    v = srwl_bl.srwl_uti_parse_options(srwl_bl.srwl_uti_ext_options(varParam), use_sys_argv=True)
    op = set_optics(v)
    srwl_bl.SRWLBeamline(_name=v.name).calc_all(v, op)
main()
```

`varParam` is a list of `[name, type, default, help, ('store_true'|'store_false')]`
rows (`E20:237-509`, `E21:200-490`); options are parsed with
`srwl_uti_parse_options` (`srwl_bl.py:4652`). `set_optics(v)` returns an
`SRWLOptC` whose elements/`arProp` come from `v.op_*` fields
(`E20:88-234`, `E21:60-195`). MPI runs use `mpiexec` and `--wm*` options
(`E20:41-52`).

---

## 10. Multi-electron / partial-coherence entry point

`srwl_wfr_emit_prop_multi_e(_e_beam, _mag, _mesh, _sr_meth, _sr_rel_prec,
_n_part_tot, _n_part_avg_proc=1, _n_save_per=100, _file_path=None,
_sr_samp_fact=-1, _opt_bl=None, ..., _char=0, ..., _n_cm=1000, _ms=0,
_del_aux_files=False, _gpu_f=0)` — `srwlib.py:8734-8750`; full docstring
`:8751-8806`. `_mag` may be `SRWLMagFldC`, `SRWLGsnBm`, `SRWLPtSrc`, or a list
of coherent-mode `SRWLWfr`s (`:8754`). `_char` selects intensity/Stokes/mutual
intensity/CSD/coherent modes (`:8771-8785`). Usage:

```python
radStokesProp = srwl_wfr_emit_prop_multi_e(eBeam, magFldCnt, auxMeshP,
    srCalcMeth, srCalcPrec, nMacroElec, nMacroElecAvgOneProc, nMacroElecSavePer,
    os.path.join(os.getcwd(), strDataFolderName, strMultiElPropIntOutFileName),
    sampFactNxNyForProp, opBL)
```
(`E11:318-319`; Gaussian variant `E11:321-322`; energy-integrated variant with
`_e_ph_integ=1` in `E12:366-380`.)

---

## Uncertain / to verify

- The exact meaning of optional `_Meth` and `_FldTrj` in
  `CalcIntFromElecField` is not documented in the help string (`srwlib.py:12212`);
  examples only ever pass `None, None, tryUsingGPU`. **[UNCERTAIN]**
- `PropagElecField`'s optional args are unnamed in the help; C format is
  `"OO|OO"` with the 4th passed as a device/GPU flag (`srwlpy.cpp:5352`). **[UNCERTAIN]**
- `set_mag_multipole`/`set_und_tab` require magnetic measurement data files not
  present in the tree; their full runtime behavior was not exercised here.
- Some examples are explicitly marked "!!!!!Under testing!!!!!" (`E10:19`,
  `E14:27`, `E20:36`) — treat those layouts as less settled.
