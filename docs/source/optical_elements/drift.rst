=====
Drift
=====

A drift represents free-space propagation over a length ``_L`` in metres. In
Python, create one with ``SRWLOptD`` and pair it with its propagation
parameters in an ``SRWLOptC`` container.

Common theory
-------------

Free-space propagation can be expressed by the Rayleigh--Sommerfeld (first
kind) diffraction integral. For a scalar field ``U`` on the input plane and a
parallel output plane a distance ``L`` away, let ``R`` be the distance from
input point ``r'`` to output point ``r`` and ``theta`` the angle from the input
plane normal:

.. math::

   U_L(\mathbf{r}) =
   \frac{1}{i\lambda}
   \iint U_0(\mathbf{r}')
   \frac{\cos\theta}{R} e^{ikR}\,d^2\mathbf{r}',
   \qquad
   R = \sqrt{L^2 + |\mathbf{r}-\mathbf{r}'|^2},
   \qquad
   \cos\theta = \frac{L}{R}.

This is the scalar diffraction starting point for free-space propagation. In
the small-angle limit, the Helmholtz--Kirchhoff formulation reduces to the
Huygens--Fresnel integral. For parallel planes, its kernel depends only on the
transverse separation, making propagation a convolution that can be evaluated
with Fourier transforms. For background on scalar diffraction and Fourier
optics, see references [1] and [2]; the SRW formulation and implementation are
discussed in references [3]--[5].

Here ``k = 2 pi / lambda``. In the paraxial limit, where the transverse
separation is small compared with ``L``, expand ``R`` as
``L + |r-r'|^2/(2 L)`` and approximate ``cos(theta)/R`` by ``1/L``. This gives
the Fresnel diffraction integral:

.. math::

   U_L(\mathbf{r}) \approx
   \frac{e^{ikL}}{i\lambda L}
   \iint U_0(\mathbf{r}')
   \exp\!\left(
       \frac{ik}{2L}|\mathbf{r}-\mathbf{r}'|^2
   \right)\,d^2\mathbf{r}'.

This Rayleigh--Sommerfeld/Huygens--Fresnel background is common to the drift
methods below; each method handles the phase and its numerical representation
differently.

Input and output mesh
---------------------

Propagation changes both the field and the grid on which it is sampled. Let
``N`` be the number of samples in one transverse direction and ``dx`` the
input sample spacing. In the single-FFT Fresnel formulation, the transformed
grid gives approximately

.. math::

   \Delta x_\mathrm{out} \simeq \frac{\lambda |L|}{N\,\Delta x_\mathrm{in}},
   \qquad
   N\Delta x_\mathrm{out} \simeq
   \frac{\lambda |L|}{\Delta x_\mathrm{in}}.

Exact starts and endpoints depend on FFT centering and the selected mesh.
Automatic resizing may also change the point count before or after the drift;
see :doc:`Propagation Parameters
<../knowledge/propagation_parameters>`.

The mesh behavior depends on the selected drift mode:

* **Mode 0** returns to the coordinate mesh it had on entry to the simple
  propagation step. Automatic resizing before or after the drift can change
  that mesh.
* **Modes 1 and 2** retain the sample count in the simple path and scale the
  coordinate spacing and range according to the effective wavefront radius.
  In each direction the scale is approximately
  :math:`m=(R_\mathrm{eff}+L)/R_\mathrm{eff}`. Thus the output mesh can
  magnify or demagnify with the wavefront; resizing controls can change the
  sample count as well.
* **Modes 3 and 4** map the single-FFT grid to output coordinates using
  :math:`\lambda L`. With the same input spacing, increasing ``N`` by
  extending the input grid with zero-valued samples makes the output samples
  more closely spaced while keeping approximately the same output span. This
  is zero-padding: it makes the sampled output denser, but does not add
  information absent from the input field. At fixed ``N``, increasing the
  input range increases ``dx`` and therefore decreases the output spacing and
  output span.
* **Mode 5** also obtains its output grid through an FFT, but first scales the
  coordinates using the input wavefront curvature. Its output sampling
  therefore depends on that curvature as well as wavelength, drift length,
  input spacing, and point count. Automatic resizing can change those inputs.

Drift propagators
-----------------

For a drift, propagation-parameter entry ``3`` selects one of the methods
below. See :doc:`Propagation Parameters
<../knowledge/propagation_parameters>` for the parameter-list layout.

Mode 0: Standard Fourier/angle propagation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Theory
""""""

SRW transforms the field to its Fourier/angle representation, applies a
propagation phase to each transverse component, and transforms back. For
transverse spatial frequencies ``q_x`` and ``q_z``, define
``q_\perp^2 = q_x^2 + q_z^2``. The longitudinal wave number and phase are

.. math::

   k_z = \sqrt{k^2 - (2\pi q_x)^2 - (2\pi q_z)^2}
       = k\sqrt{1 - (\lambda q_\perp)^2},
   \qquad
   \phi = k_z L.

Set :math:`x = -(\lambda q_\perp)^2`. The Taylor expansion
:math:`\sqrt{1+x} = 1 + x/2 - x^2/8 + x^3/16 + O(x^4)` gives the phase
approximation used here. Mode 0 keeps four terms of the square-root expansion
(the constant plus terms through :math:`x^3`):

.. math::

   \Delta\phi = \phi-kL \approx
   -\pi\lambda L q_\perp^2
   \left(
       1 + \frac{(\lambda q_\perp)^2}{4}
         + \frac{(\lambda q_\perp)^4}{8}
   \right).

The constant term ``kL`` is the on-axis phase. It is included when
``SRWLOptD`` is constructed with ``_treat=1``; the default ``_treat=0`` omits
it.

Use cases and limitations
"""""""""""""""""""""""""

Use mode 0 as the general-purpose drift propagator. Its phase is a truncated
Taylor approximation, so it is most reliable when
:math:`|\lambda q_\perp|` is
small; it is not the exact square-root phase at large propagation angles.

Mode 1: Quadratic phase with moment-based radii
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Theory
""""""

This mode factors the leading quadratic wavefront phase out of the field,
propagates the remaining variation, then restores the output quadratic phase.
It estimates effective horizontal and vertical radii from wavefront
statistical moments rather than using the stored radii directly.

Use cases and limitations
"""""""""""""""""""""""""

Use it when the dominant quadratic phase changes rapidly across the sampled
wavefront and resolving that phase directly would require finer sampling.
Because the radii are inferred from statistical moments, the estimate depends
on the moments being meaningful for the sampled field; strong non-quadratic
phase structure is not removed by this treatment.

Mode 2: Quadratic phase with a simpler radius estimate
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Theory
""""""

This uses the same quadratic-phase factoring as mode 1, but estimates the
effective radii from the wavefront's stored radii and their uncertainties,
without calculating statistical moments. Near a zero-radius singularity at
the input or output plane, the estimator adjusts the effective radius using
the reported radius error.

Use cases and limitations
"""""""""""""""""""""""""

Choose it when this simpler estimate is suitable for the input wavefront.
Unlike mode 1, it does not use moment-derived beam divergence to estimate the
radii, so its result relies more directly on the stored curvature data.

Mode 3: Propagation from the waist
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Theory
""""""

Expanding the squared separation in the common Fresnel integral separates it
into quadratic phase factors and a Fourier transform. With the convention

.. math::

   \mathcal{F}\{f\}(q_x,q_z) =
   \iint f(x',z')
   e^{-2\pi i(q_x x' + q_z z')}\,dx'\,dz',

the propagated field is given by one scaled 2D FFT:

.. math::

   U_L(x,z) =
   \frac{e^{ikL}}{i\lambda L}
   e^{\frac{i\pi}{\lambda L}(x^2+z^2)}
   \mathcal{F}\!\left\{
      U_0(x',z')
      e^{\frac{i\pi}{\lambda L}(x'^2+z'^2)}
   \right\}\!
   \left(
      \frac{x}{\lambda L},
      \frac{z}{\lambda L}
   \right).

Thus one 2D FFT (or a 1D FFT for a one-dimensional wavefront), input and
output quadratic phase factors, and the coordinate scaling
:math:`(x, z) = (\lambda L q_x, \lambda L q_z)` implement the Fresnel
integral.

Mode 3 uses this formulation with the input wavefront referenced to its waist
plane: it applies the input quadratic phase factor before the FFT, then the
output phase factor and coordinate scale after it.

Use cases and limitations
"""""""""""""""""""""""""

This method assumes that the input wavefront is at its waist and that the
drift propagates away from that plane. Place the input wavefront at the waist
to use this method.

Mode 4: Propagation to the waist
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Theory
""""""

This uses the same single-FFT Fresnel formula, with the input quadratic
curvature combined with the formula's input phase factor. For a wavefront
converging to a waist at the output plane, that curvature cancels the input
quadratic factor:

.. math::

   e^{-\frac{i\pi}{\lambda L}(x'^2+z'^2)}
   e^{+\frac{i\pi}{\lambda L}(x'^2+z'^2)} = 1.

The remaining Fourier transform forms the field at the waist plane.

Use cases and limitations
"""""""""""""""""""""""""

Use it when the destination plane is the known waist. For an arbitrary output
plane, use a method that supports propagation to a general plane, such as
mode 0.
For multi-energy wavefronts, inspect the output mesh: the waist paths can
change the sampling mesh.

Mode 5: Propagation to the waist beyond the paraxial approximation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Theory
""""""

This is the non-paraxial version of mode 4. Its phase includes the
square-root dependence on transverse frequency rather than only the
paraxial quadratic phase. To avoid cancellation near zero, the implementation
uses the square root directly when ``|x| > 0.01`` and evaluates
``sqrt(1 + x) - 1`` with a Taylor series through ``x^7`` when ``|x|`` is
smaller, where :math:`x = -(\lambda q_\perp)^2`.

Use cases and limitations
"""""""""""""""""""""""""

Use it when non-paraxial corrections matter and the desired output is still
the waist plane. The square root is real only for propagating components
(:math:`|\lambda q_\perp| \leq 1`); this method does not handle evanescent
components. It also retains the waist-plane assumption of mode 4.

Propagation parameters ``12``--``16`` separately describe an optional output
wavefront frame. See :doc:`Coordinate Conventions
<../knowledge/coordinate_conventions>` for the coordinate conventions.

References
----------

1. J. W. Goodman, *Introduction to Fourier Optics*, 2nd ed., McGraw-Hill,
   1996.
2. M. Born and E. Wolf, *Principles of Optics*, 4th ed., Pergamon Press,
   1970.
3. O. Chubar and P. Elleaume, "Accurate and Efficient Computation of
   Synchrotron Radiation in the Near Field Region," *Proceedings of EPAC'98*,
   1998, p. 1177.
   :download:`PDF </_static/literature/srw_pubs/EPAC98_THP01G.pdf>`.
4. O. Chubar, "Wavefront Calculations," *Proceedings of SPIE* 4143, 2000.
   :download:`PDF </_static/literature/srw_pubs/SPIE2000_wavefr_calc.pdf>`.
5. O. Chubar, P. Elleaume, S. Kuznetsov, and A. Snigirev, "Physical Optics
   Computer Code Optimized for Synchrotron Radiation," *Proceedings of SPIE*
   4769, 2002.
   :download:`PDF </_static/literature/srw_pubs/SPIE2002_4769_16.pdf>`.

The SRW papers are also listed on the :doc:`Literature <../literature>` page.
