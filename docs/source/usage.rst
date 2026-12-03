=====
Usage
=====


Python
^^^^^^

Import the Python interface modules you need. For example, the ``srwlib`` module
contains the core Python data structures and operations::

  import srwpy.srwlib

The ``srwl_bl`` module provides beamline helpers. The generated
:doc:`Python API reference <api/index>` documents the modules included in this
guide; runnable scripts are also available in ``env/python/srwpy/examples`` in
the source repository.


Igor Pro
^^^^^^^^

The Igor Pro client is not covered by this usage guide. See the legacy Igor Pro
release materials under ``env/release/srw_igor``.


C
^

The C client is built with ``-DBUILD_CLIENT_C=ON`` as described in
:doc:`installation`. Its interface is declared in ``cpp/src/lib/srinterf.h``;
this guide does not yet include a C usage example.