============
Installation
============

SRW supports both GNU Make and CMake build workflows. CMake can build the C
client, while the repository's Make workflow builds the C++ core and Python
binding.

Prerequisites
=============

- A C and C++ compiler
- FFTW; ``make all`` builds the bundled FFTW sources, while the default Make
  target links against system FFTW libraries. CMake can also build its bundled
  FFTW sources when no suitable system library is available.
- GNU Make for the Make workflow
- CMake 3.12 or newer for the CMake workflow

The Python binding requires Python development headers and the runtime
dependencies listed in ``env/python/requirements.txt``. The Make workflow also
uses setuptools; the pip installation instructions below require pip.

This repository does not currently declare a supported Python version range in
its package metadata. Check that the Python version you use is compatible with
the runtime dependencies and build tools available on your platform.

GNU Make
========

From the repository root, build the C++ core and Python binding, including the
bundled FFTW libraries, with::

  make all

For an OpenMP build, use::

  make all MODE=omp

The default ``make`` target builds the core and Python binding but expects
compatible FFTW libraries to be available on the system. The Make workflow
places the Python extension in ``env/python/srwpy``; install the Python runtime
dependencies before using the package. Building the C client is supported by
the CMake workflow below.

C++ library and C client
========================

From the repository root, configure and build the library and C client with
CMake::

  cmake -S . -B build -DBUILD_CLIENT_C=ON -DUSE_CUDA=OFF
  cmake --build build --parallel

For an OpenMP build, also add ``-DUSE_OPENMP=ON``. These commands build the
CPU version; GPU acceleration requires a configured CUDA toolkit. CMake options
are defined in the top-level ``CMakeLists.txt``.

Python client
=============

From the repository root, install the Python client and its dependencies with::

  CMAKE_ARGS="-DUSE_CUDA=OFF" python -m pip install ./env/python

The package build compiles the native SRW extension. To build with OpenMP on
Linux or macOS, set ``MODE=omp`` for the installation command::

  MODE=omp CMAKE_ARGS="-DUSE_CUDA=OFF" python -m pip install ./env/python

On Windows Command Prompt, install the CPU version with::

  set CMAKE_ARGS=-DUSE_CUDA=OFF
  python -m pip install .\env\python

To enable OpenMP on Windows, also set ``MODE=omp`` before running the install
command.

Igor Pro
========

The Igor Pro client has platform- and SDK-specific setup and is not covered by
these CMake or Python installation steps. The repository's legacy Igor Pro
release materials and startup notes are under ``env/release/srw_igor``.
