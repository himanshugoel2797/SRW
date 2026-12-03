======================
Propagation Parameters
======================

Propagation parameters control how SRW propagates and resizes the wavefront at
each optical element. In Python, they are supplied as a list for each element
in :class:`srwpy.srwlib.SRWLOptC`.

The entries are positional. The table describes entries ``0`` through ``20``. Entries ``17`` to
``20`` are optional curvature inputs used when resizing to an explicitly
specified mesh.

.. list-table::
   :header-rows: 1
   :widths: 8 34 58

   * - Index
     - Meaning
     - Notes
   * - 0
     - Auto-resize before propagation
     - ``0`` disables it and ``1`` requests it. ``2`` selects an iterative
       tuning mode in resize paths that support it.
   * - 1
     - Auto-resize after propagation
     - Same controls as entry ``0``, applied after propagation.
   * - 2
     - Relative precision for auto-resizing
     - ``1.0`` is nominal. Larger values request tighter resize tolerance;
       smaller values relax it.
   * - 3
     - Propagator-specific phase-treatment or propagation mode
     - Integer selector; meanings depend on the element. See
       :doc:`Drift <../optical_elements/drift>` for drift-space modes.
   * - 4
     - Resize on the Fourier side
     - ``1`` requests resize in the Fourier/transform representation;
       ``0`` requests resize in the coordinate representation. Support is
       propagator-dependent.
   * - 5
     - Horizontal range factor during resizing
     - Multiplies the horizontal mesh range.
   * - 6
     - Horizontal resolution factor during resizing
     - Multiplies horizontal sampling density.
   * - 7
     - Vertical range factor during resizing
     - Multiplies the vertical mesh range.
   * - 8
     - Vertical resolution factor during resizing
     - Multiplies vertical sampling density.
   * - 9
     - Resize-center selection
     - Bit flags: ``1`` horizontal, ``2`` vertical, ``3`` both.
   * - 10
     - Horizontal resize-center coordinate
     - Metres; selected by bit ``1`` in entry ``9``.
   * - 11
     - Vertical resize-center coordinate
     - Metres; selected by bit ``2`` in entry ``9``.
   * - 12--14
     - Output optical-axis vector components ``(x, y, z)``
     - Expressed in the incident-beam frame.
   * - 15--16
     - Output horizontal-base vector components ``(x, y)``
     - Expressed in the incident-beam frame.
   * - 17
     - Horizontal wavefront radius of curvature ``Rx``
     - Metres; used in explicit-mesh resizing when non-zero.
   * - 18
     - Horizontal wavefront phase-center coordinate ``xc``
     - Metres; used with a non-zero ``Rx``.
   * - 19
     - Vertical wavefront radius of curvature ``Rz``
     - Metres; used in explicit-mesh resizing when non-zero.
   * - 20
     - Vertical wavefront phase-center coordinate ``zc``
     - Metres; used with a non-zero ``Rz``.

Entries ``5`` through ``11`` normally specify factor-based resizing. If entry
``5`` is zero or negative, SRW instead uses an explicit output mesh: entries
``6`` through ``11`` specify horizontal start, horizontal end, horizontal
point count, vertical start, vertical end, and vertical point count,
respectively. Coordinates are in metres. See
`Curvature inputs for explicit-mesh resizing`_ below.

Mode selector
-------------

Entry ``3`` selects a propagation method or phase treatment supported by the
optical element. Its values are element-specific. For example, grating and
focusing-element paths use value ``1`` for analytical treatment of linear
phase terms, while the drift propagator uses it to select a drift mode.

The drift-specific modes are documented on the
:doc:`Drift <../optical_elements/drift>` page.

Resizing the wavefront mesh
---------------------------

The wavefront mesh is a sampled grid: its **range** is the physical interval
covered, its **resolution** is the spacing between samples, and its point
count is the number of samples. Range and resolution are separate controls.

Entries ``5`` and ``6`` independently control horizontal range and sampling;
entries ``7`` and ``8`` do the same vertically. A factor of ``1.0`` leaves
that quantity at its nominal value. For example, a horizontal range factor of
``2.0`` with resolution factor ``1.0`` asks for twice the span at about the
same sample spacing. A resolution factor of ``2.0`` with range factor
``1.0`` asks for about twice the sampling density across the same span. In
either case, the resulting number of points changes; the implementation may
adjust it to meet FFT-size requirements.

Entries ``9``--``11`` select the center of the resized grid. Entry ``9`` is a
bit field: ``1`` selects the horizontal center from entry ``10``, ``2``
selects the vertical center from entry ``11``, and ``3`` selects both. A
requested center is used when it lies within the incoming mesh; otherwise SRW
uses the default centered grid. This changes where the output samples lie, not
the physical position of the wavefront.

Automatic resizing estimates suitable mesh changes around propagation. Entry
``0`` applies that estimate before the element, and entry ``1`` applies it
afterward. The optional range and resolution factors modify the corresponding
resize. These controls do not guarantee that a mesh resolves every feature:
check the resulting wavefront mesh and repeat calculations with finer
sampling when accuracy is important.

Entry ``2`` scales the resize tolerance: increasing it tightens the tolerance,
which can lead to more conservative or more extensive resizing. Entry ``4``
selects which representation is resized where that choice is implemented.
Entry ``3`` selects the propagator's phase treatment or mode; entry ``4``
selects the representation used for resizing.

Frame locking
-------------

Entries ``12`` through ``16`` define the output wavefront frame. When the
output-axis vector (entries ``12``--``14``) is zero, supported optical
elements determine their output frame automatically. A non-zero vector
requests a manually specified output frame. The horizontal base vector
(entries ``15`` and ``16``) completes that frame; see
:doc:`Coordinate Conventions <coordinate_conventions>`.

The output-frame behavior depends on the optical element. Refer to the
corresponding element documentation for its handling of these settings.

Curvature inputs for explicit-mesh resizing
-------------------------------------------

Entries ``17``--``20`` provide wavefront curvature information for explicit-
mesh resizing.

``Rx`` and ``Rz`` are the horizontal and vertical wavefront radii of
curvature, in metres. When either value is non-zero, SRW uses it as the
corresponding radius while applying quadratic-phase handling during the mesh
resize. The code also assigns a radius-error estimate of one percent of the
absolute radius for this treatment. The values are signed; use SRW's wavefront
radius sign convention.

``xc`` and ``zc`` are the horizontal and vertical coordinates, in metres, of
the corresponding quadratic-phase center. Each center is applied together
with its non-zero radius. If a radius is zero, that radius is not overridden
and its associated center is not independently applied. In the C++ wavefront
structure the vertical quantities are named ``Rz`` and ``zc``; they refer to
the vertical axis (called ``y`` in the Python wavefront mesh).

Entries ``0``--``11`` control propagation and resizing, entries ``12``--``16``
specify the output frame, and entries ``17``--``20`` provide curvature inputs
for explicit-mesh resizing.
