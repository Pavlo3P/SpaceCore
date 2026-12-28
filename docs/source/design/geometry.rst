Geometry and Riesz maps
=======================

A space owns its ``geometry``. The ``InnerProduct`` object defines the inner
product and the Riesz maps. Algorithms access both through the space.

* To change the metric, construct another space and build the operators and
  functionals on it. Solvers, operators and functionals take their geometry from
  their spaces.
* In ``cg(A, b, preconditioner=K)``, ``K`` maps ``A.domain`` into itself and
  approximates the inverse of ``A``. It must be self-adjoint and positive definite
  in ``A.domain``.
* Solve ``K x = lambda M x`` by applying ``lanczos_smallest`` to ``M^{-1} K``
  in the space with metric ``M``. The operator is self-adjoint in this metric.
* ``cg``, ``lsqr``, ``power_iteration`` and ``lanczos_smallest`` measure products
  and norms with ``domain.inner`` and ``domain.norm``, or ``codomain.norm`` for
  codomain residuals. Interpret Hermitian symmetry and positive definiteness
  in these inner products.

Elements, covectors and gradients
---------------------------------

For a dense space ``X``, build ``x = X.element(data)`` from a backend array.
The element records its space and exposes the array as ``x.value``.
``X.riesz(x)`` returns a raw covector with the same shape as ``x.value``.
``X.riesz_inverse(xi)`` takes that covector and returns an element of ``X``.

For ``F = InnerProductFunctional(c, X)``, supply the Riesz representer
``c`` as an element of ``X``. Both ``F.representer`` and ``F.grad(x)``
are elements of ``X``. For ``F.vgrad(xs)`` or ``X.vpair(xi, xs)``, build
the batch with ``xs = X.stacked(N).element(data)``.

==========================  ===================================================
call                        returns
==========================  ===================================================
``X.inner(x, y)``           :math:`\langle x, y\rangle_X = \langle R x, y\rangle`
``X.riesz(x)``              the covector :math:`R x`
``X.riesz_inverse(xi)``     the element :math:`R^{-1}\xi`
``X.pair(xi, x)``           :math:`\operatorname{Re}\,\mathrm{vdot}(\xi, x)`, metric-free
``X.vpair(xi, xs)``         ``pair(xi, x)`` for each ``x`` in a batch
``X.dual_norm(xi)``         :math:`\|\xi\|_* = \sup_{\|x\|_X\le 1}\langle\xi,x\rangle = \|R^{-1}\xi\|_X`
``F.grad(x)``               the Riesz gradient, an element of ``F.domain``
``F.differential(x)``       the covector :math:`df(x)`, by default ``X.riesz(F.grad(x))``
==========================  ===================================================

``X.real_inner(x, y)`` equals ``X.pair(X.riesz(x), y)``. Evaluating the
differential on a direction gives the same result as pairing the Riesz
gradient with that direction in the space's real inner product.

.. math::

   \operatorname{Re}\langle \nabla f(x), v\rangle_X = Df(x)[v]
   = \langle df(x), v\rangle.

Beck gives the real-coordinate formula in *First-Order Methods in
Optimization*, Remark 3.32. For complex coordinates, expand ``Re(g^H R v)``.

Frank-Wolfe steps, mirror maps, quasi-Newton curvature pairs and Sinkhorn
can work directly with ``pair`` and ``differential``.

Adjoints
--------

``A.H`` and ``A.rapply`` expose the metric adjoint :math:`A^\sharp`, which satisfies
:math:`\langle A x, y\rangle_Y = \langle x, A^\sharp y\rangle_X`.
``A.H.apply(y)`` and ``A.rapply(y)`` give the same element of ``X`` for ``y`` in ``Y``.

* ``DenseLinOp``, ``SparseLinOp`` and ``DiagonalLinOp`` compute
  :math:`A^\sharp = R_X^{-1} A^\dagger R_Y` from the coordinate adjoint
  :math:`A^\dagger` (Trefethen & Bau, *Numerical Linear Algebra*, Lecture 2).
  Their constructors raise ``TypeError`` if a non-Euclidean space lacks the
  necessary Riesz maps.
* A custom ``LinOp`` implements ``_rapply_core`` for the declared inner products
  or ``_euclidean_rapply_core`` for a coordinate adjoint. The latter gets the
  same Riesz maps as a matrix-backed operator. The corresponding batch hooks
  are ``_rvapply_core`` and ``_euclidean_rvapply_core``.
* ``MatrixFreeLinOp(apply, rapply, X, Y)`` takes a metric adjoint.
  ``MatrixFreeLinOp(apply, None, X, Y, euclidean_rapply=reverse)`` takes a
  coordinate adjoint. All callbacks act on payloads. Supply a batch callback
  as ``rvapply`` or ``euclidean_rvapply``. Each action accepts only one form.
  Without a batch callback, SpaceCore maps the resolved scalar adjoint over rows.

For example, the same coordinate map can have different endpoint weights.
Here the identity in coordinates has a nontrivial metric adjoint.

.. code-block:: python

    import numpy as np
    import spacecore as sc

    ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    X = sc.DenseCoordinateSpace((2,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([2., 4.])))
    Y = sc.DenseCoordinateSpace((2,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([6., 2.])))
    A = sc.MatrixFreeLinOp(lambda x: x, None, X, Y, euclidean_rapply=lambda y: y)
    y = Y.element(ctx.asarray([1., 2.]))
    np.testing.assert_allclose(A.rapply(y).value, [3., 1.])

Existing calls with ``euclidean_adjoint=True`` or ``from_coordinate_adjoint``
still accept coordinate adjoints. On weighted coordinate spaces, confirm a
metric callback with ``euclidean_adjoint=False`` to silence the advisory.
The ``strict`` level probes the scalar adjoint identity when available.
Conversion and pytree reconstruction keep the original callbacks and use
the rebuilt operator's spaces.

Built-in geometries
-------------------

* ``EuclideanInnerProduct()``: the default, :math:`R = I`.
* ``WeightedInnerProduct(weights)``: :math:`R = \operatorname{diag}(w)`, with
  real, finite, positive ``weights`` broadcasting to the space shape.
* ``OperatorInnerProduct(M, M_inverse=None)``: :math:`R = M` for a self-adjoint
  positive-definite ``LinOp`` ``M`` on the Euclidean coordinate space of the same
  shape, backend and dtype. ``M_inverse`` applies :math:`R^{-1}` and may be
  inexact (for example a ``MatrixFreeLinOp`` running ``cg`` on ``M``); without it
  ``riesz_inverse`` raises ``CapabilityError``. From ``standard`` checks a known
  non-self-adjoint ``M`` or non-positive curvature on a probe vector is rejected;
  ``strict`` also requires a positive Lanczos estimate of the smallest eigenvalue
  and that ``M_inverse`` inverts ``M`` on a probe. ``cg`` on such a space is
  preconditioned CG: for ``A = M^{-1} B`` with ``B`` symmetric positive definite,
  ``cg(A, M^{-1} b)`` solves ``B x = b``.

.. code-block:: python

   import numpy as np
   import spacecore as sc

   ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
   a = ctx.asarray([1.0, 2.0, 3.0])
   b = ctx.asarray([4.0, 5.0, 6.0])

   W = sc.DenseCoordinateSpace((3,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([2.0, 5.0, 11.0])))
   x, y = W.element(a), W.element(b)
   F = sc.InnerProductFunctional(x, W)
   xi = F.differential(y)
   np.testing.assert_allclose(xi, W.riesz(x))
   np.testing.assert_allclose(F(y), W.pair(xi, y))
   np.testing.assert_allclose(F.grad(y).value, F.representer.value)

   E = sc.DenseCoordinateSpace((3,), ctx)
   M_matrix = ctx.asarray([[4.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 2.0]])
   M = sc.DenseLinOp(M_matrix, E, E, ctx)
   M_inverse = sc.DenseLinOp(np.linalg.inv(M_matrix), E, E, ctx)
   X = sc.DenseCoordinateSpace((3,), ctx, geometry=sc.OperatorInnerProduct(M, M_inverse))
   u = X.element(a)
   np.testing.assert_allclose(X.riesz_inverse(X.riesz(u)).value, a)

Custom geometry
---------------

Implement ``inner(ops, x, y)``, ``riesz(ops, x)`` and ``riesz_inverse(ops, x)``
on an ``InnerProduct`` subclass. The space unwraps element arguments before
calling the geometry. Its ``riesz`` implementation takes a payload and returns
a raw covector. Its ``riesz_inverse`` returns a payload.

* The Riesz maps must broadcast over leading batch axes: for ``x`` of shape
  ``(N,) + space.shape``, ``riesz(ops, x)`` returns ``N`` covectors.
* ``is_euclidean`` defaults to ``False``; set it ``True`` only for the coordinate
  inner product.
* Define ``__eq__``: equal spaces need equal geometries, and the default is
  identity.
* ``convert(ctx)`` returns ``self`` by default; override it when the geometry
  stores arrays. ``validate_for(space)`` is an optional hook that raises when the
  geometry does not fit ``space``.
* Without ``riesz``/``riesz_inverse``, matrix-backed operators refuse the space;
  use ``MatrixFreeLinOp`` with an explicit metric adjoint instead.

.. code-block:: python

   class Scaled(sc.InnerProduct):
       """<x, y> = c * vdot(x, y)."""

       def __init__(self, c):
           self.c = c

       def inner(self, ops, x, y):
           return self.c * ops.vdot(x, y)

       def riesz(self, ops, x):
           return self.c * x

       def riesz_inverse(self, ops, x):
           return x / self.c

   S = sc.DenseCoordinateSpace((3,), ctx, geometry=Scaled(4.0))
   A = sc.DenseLinOp(ctx.asarray(np.arange(9.0).reshape(3, 3)), S, S, ctx)
   x, y = S.element(a), S.element(b)
   np.testing.assert_allclose(S.inner(A.apply(x), y), S.inner(x, A.H.apply(y)))

For a geometry that stores weights, defines equality and conversion, and
implements ``validate_for`` on a space with a custom membership check, see
:doc:`extending`.