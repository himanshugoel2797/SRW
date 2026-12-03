============================
Documentation for developers
============================

The documentation is built with Sphinx. The C++ API pages also require
Doxygen, which Breathe reads as XML during the Sphinx build.

Install the Python dependencies from the repository root::

  python -m pip install -r env/python/requirements.txt
  python -m pip install -r env/python/requirements-docs.txt

Install Doxygen using the package manager for your operating system, then build
the HTML documentation from the repository root::

  make -C docs html

The generated site is written to ``docs/build/html``. To remove the generated
files, run::

  make -C docs clean

The Python API documentation imports the tracked package sources directly from
``env/python``. Sphinx mocks the compiled ``srwlpy`` extension and selected
optional dependencies, so building the docs does not require installing the
Python package itself.

The examples gallery is included only when
``docs/source/_cookbook/GALLERY_HEADER.rst`` is present. When enabled, Sphinx
Gallery executes the Python scripts in that source directory during the build.

The CI build currently reports, but does not fail on, Sphinx warnings. The
existing API docstrings and duplicate C++ declarations need cleanup before
warnings can be treated as errors.
