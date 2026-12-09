---
name: SRW Conventions
description: Coding conventions of the SRW codebase (C++/CUDA/Python) — follow these when editing SRW.
---

Observed from the SRW repo (`cpp/`, `env/python/srwpy/`). Match these when
changing SRW itself.

## Naming

- Core C++ classes: `srT` + CamelCase (`srTGenOptElem`, `srTDriftSpace`).
  Auxiliary classes: `C` prefix (`CErrWarn`, `CAuxGPU`).
- Public C ABI: `struct SRWLStructX` + `typedef ... SRWLX;` and `EXP int CALL
  srwl…` functions (`srwlCalcElecFieldSR`). Never break these names.
- Macros: `SCREAMING_SNAKE` (`MEMORY_ALLOCATION_FAILURE`, `_OFFLOAD_GPU`,
  `GPU_PORTABLE`). CUDA files: `<base>_gpu.cu`, kernels `<Name>_Kernel`.
- Python: classes `SRWL` + CamelCase (mirror the C struct); functions
  `srwl_` / `srwl_uti_` + lower_snake; utility modules `srwl_uti_*.py` / `uti_*.py`.
- Args: `p` pointer, `ar` array; Python private `_x`.

## Layout & formatting

- Core lives in `cpp/src/core`, public API `cpp/src/lib`, bindings
  `cpp/src/clients/python/srwlpy.cpp`, Python `env/python/srwpy/`.
- **A new source file must be added to every build system**: CMake lists,
  `cpp/gcc/Makefile` `OBJ`/`CUDA_OBJ`, and the VS `.vcxproj`. New public
  functions need a `PyMethodDef` row in `srwlpy_methods[]`.
- Hard tabs in C/C++; Allman braces; keep the file banner; Doxygen function
  banners; annotate changes inline as `//XX<date>` (e.g. `//HG01122023`).
- Python: 4 spaces; Sphinx `:param:`/`:return:` docstrings on public API.

## Numerics

- `double` for geometry/phase; `float` for stored field samples
  (`numTypeElFld` 'f'/'d'; FFTW is single-precision via `-DFFTW_ENABLE_FLOAT`).
- Precision is passed as `arPrecPar`/`double* precPar` arrays, dispatched inside.
- GPU code is compile-time gated: whole `.cu` files under `#ifdef _OFFLOAD_GPU`;
  device-callable methods marked `GPU_PORTABLE`; runtime via `GPU_COND` /
  `srwlUtiGPUProc`.

## Errors

- Return/`throw` **integer codes**: positives = errors (`+ FIRST_XOP_ERR`),
  negatives = warnings (`+ SRW_WARNINGS_OFFSET`). Add the code in `srercode.h`
  **and** its text in `srerror.cpp` (same order).
- The C-API entry catches and returns; the Python binding converts to
  `RuntimeError`/`Warning`. Python layer raises generic `Exception`.

## Adding an optical element (touch all of these)

1. Python `SRWLOptX(SRWLOpt)` in `srwlib.py` (attributes are the C contract).
2. `SRWLStructOpticsX` + `typedef SRWLOptX` in `srwlib.h`.
3. Core `srTX : public srTGenOptElem` in `cpp/src/core/sropt*.{h,cpp}`.
4. Binding `ParseSructSRWLOptX` + `strEr_BadOptX`; dispatch in `ParseSructSRWLOptC`
   and the factory in `sroptcnt.cpp`.
5. A numbered example, a `tests/test_exampleNN.py`, and docs.

## Build toggles

`USE_OPENMP`, `USE_CUDA`, `BUILD_CLIENT_*` (default OFF); Makefile `MODE=0|omp|cuda`.
CUDA adds `-D_OFFLOAD_GPU -DUSE_CUDA`, `.cu` files, `CUDA_SEPARABLE_COMPILATION`.
Adding a GPU element: new `<base>_gpu.cu` under `#ifdef _OFFLOAD_GPU`,
`GPUImplFeatures()` returns 1, register in all builds.

## Cross-cutting rules

1. Preserve the `SRWLStruct*`/`srwl*` C ABI.
2. Mirror Python `SRWLX` ↔ struct ↔ `srTX` ↔ `ParseSructSRWLX` ↔ factory string.
3. Register files in all build systems; functions in `srwlpy_methods[]`.
4. Integer error codes with matching text; let Python convert.
5. `double` geometry, `float` fields; gate GPU code.
6. Banner, tabs, Allman, `//XX<date>`; Sphinx docstrings.

*Known inconsistencies to not copy blindly:* `srwl_` vs `srw_` prefixes,
mixed date formats in annotations, and incomplete CUDA pip-build wiring.
