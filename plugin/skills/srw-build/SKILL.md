---
name: SRW Build
description: How to build and test SRW (Synchrotron Radiation Workshop) safely from this harness.
---

SRW (github.com/ochubar/SRW) is C++/CUDA with hand-written CPython C-API bindings
(`srwlpy`). Gotchas that matter:

- **PyPI wheels are CPU-only.** GPU needs a source build.
- `USE_OPENMP` and `USE_CUDA` are **mutually exclusive**, and `MODE` is
  single-valued → keep **separate build dirs** for `cpu`, `omp`, `cuda`.
- For a CUDA build, pass `CMAKE_ARGS="-DUSE_CUDA=ON"` (the `setup.py` does not map
  `MODE=cuda`).
- `make all` rebuilds FFTW from bundled tarballs; use plain `make` (targets
  `core pylib`) once FFTW exists.
- `make clean` deletes the built `srwlpy*.so`.
- Pure-Python edits (`srwlib.py`, `srwl_*`) need **no rebuild**.

Build with `run` (argv): e.g. `run { command: "cmake", args: ["--build","build-cuda","-j","8"] }`.
Test with `run_tests` (cached). Prefer a narrow rebuild of the `srwlpy` target.
