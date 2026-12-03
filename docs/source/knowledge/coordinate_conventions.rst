======================
Coordinate Conventions
======================

SRW uses separate coordinate frames for the incoming wavefront, each optical
element's local geometry, and the propagated output wavefront. The output
frame is specified independently of an element's local orientation.

Incident-beam frame
-------------------

The incident-beam frame is the reference for incoming wavefront coordinates
and for the optional output-frame vectors in propagation parameters:

* ``x`` is horizontal.
* ``y`` is vertical.
* ``z`` is longitudinal, along the beam axis.

These axes are right-handed (``x`` cross ``y`` points along ``z``). The
diagram shows the transverse axes and the beam axis at one point:

.. image:: ../_static/coordinate_conventions/incident_beam.svg
   :alt: Right-handed incident-beam frame with horizontal x, vertical y, and longitudinal z
   :width: 520px
   :align: center

The wavefront is sampled over its two transverse coordinates. In Python's
wavefront mesh these are exposed as horizontal ``x`` and vertical ``y``;
internal routines may use a different letter for the vertical coordinate.
The physical directions, rather than an implementation variable name, define
the frame.

Mirror local frame
------------------

Mirror geometry uses three directions:

* ``t``: tangent to the mirror surface in the central tangential direction.
* ``n``: the surface normal.
* ``s = t x n``: the sagittal direction.

The orientation diagram depicts this cross-product convention:

.. image:: ../_static/coordinate_conventions/mirror_frame.svg
   :alt: Mirror tangent t, normal n, and sagittal direction s equal to t cross n
   :width: 520px
   :align: center

The mirror orientation can be set directly with normal and tangential vectors,
or with ``SRWLOptMir.set_orient_ang``. Its angles are in radians and are active
rotations about moving mirror axes, applied in this order:

1. Pitch about the sagittal axis ``s = t x n``.
2. Yaw about the updated normal.
3. Roll about the updated tangent.

The ``_dim`` argument selects the zero-angle reference frame. ``None`` uses
normal ``(0, 0, -1)`` and tangent ``(1, 0, 0)``. ``'x'`` and ``'y'`` select
horizontal or vertical deflection-plane references; for those choices, zero
angles describe a mirror parallel to the incident beam. The angle setter
constructs orientation from this reference frame; repeated calls do not
accumulate rotations on the current orientation.

Output wavefront frame
----------------------

The output frame describes the propagated wavefront after an optical element.
Propagation parameters ``12``--``14`` specify its longitudinal axis in the
incident-beam frame. Entries ``15`` and ``16`` specify the horizontal base
vector's horizontal and vertical components. SRW derives the remaining basis
direction by a cross product. For an orthonormal output frame, specify
mutually perpendicular longitudinal and horizontal directions. A zero
longitudinal vector leaves the output frame to the element's automatic
handling.

The output-frame vectors and mirror-local vectors describe separate frames.
See :doc:`Propagation Parameters <propagation_parameters>` for entry
positions and constraints.

Each optical element applies output-frame settings according to its
propagation behavior.
