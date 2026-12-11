Metric proximal operations
==========================

``f.prox(x, step)`` evaluates the closed-form proximal map in the domain's
metric. If a rule is unavailable, it raises ``CapabilityError``. Evaluating a
prox never calls an iterative solver or converts the input to dense form.

.. math::

   \operatorname{prox}^{X}_{t f}(x)
   = \operatorname*{arg\,min}_z \left\{ f(z) + \frac{\|z-x\|_X^2}{2t} \right\}, \qquad t>0.

Built-in rules
--------------

=======================================  ============================================================
Functional                               Prox
=======================================  ============================================================
``SquaredL2NormFunctional(X)``           ``X.scale(1 / (1 + step), x)``; any geometry, any element
``L1NormFunctional(X)``                  soft threshold at ``step / weights``; Euclidean or
(= ``LpNormFunctional(X, 1)``)           ``WeightedInnerProduct`` only; complex entries shrink radially
``c * f`` with real ``c > 0``            ``f.prox(x, c * step)``
``f + const`` (finite real constant)     ``f.prox(x, step)``
``IndicatorFunctional(C)``               ``C.project(x)``
=======================================  ============================================================

The other sums and products have no registered prox. Neither does a general
composition ``f @ A``.

Steps and scaling coefficients must be finite real scalars ``> 0``.
SpaceCore always checks Python scalars. With ``check_level="none"``, the
caller supplies a valid backend scalar. During tracing SpaceCore can inspect
its shape and dtype, and leaves its value to the caller.

Register a prox only for a proper, lower-semicontinuous, convex real
objective. On a complex space, use the real inner product for the pairing.

Conjugate prox
--------------

``f.conjugate_prox(p, step)`` satisfies the Moreau identity in the domain's
metric. The argument ``p`` represents the dual element through the Riesz map.
The scaled identity is Beck, *First-Order Methods in Optimization* (2017),
Theorem 6.45, p. 160, applied to the real Hilbert space of the objective.

.. math::

   f_X^*(p) &= \sup_z \operatorname{Re}\langle p,z\rangle_X - f(z),\\
   \operatorname{prox}^{X}_{t f_X^*}(p)
     &= p-t\operatorname{prox}^{X}_{f/t}(p/t).

With diagonal metric ``W`` and ``f(x) = lam * ||x||_1``, the conjugate is the
indicator of ``|W p| <= lam``. Its prox clips to these bounds. The built-in
squared norm, finite constants and nonnegative orthant also use direct dual
formulas. Positive scalings and finite additive shifts retain them. A zero
weight gives the identity primal prox and the zero conjugate prox. This avoids
subtracting two large, nearly equal vectors to recover a small dual result.

A custom primal-only rule uses the displayed Moreau formula and needs its
reciprocal step and scaled input to be representable in the backend dtype.

Sets and indicators
-------------------

A ``Set`` belongs to an ``ambient`` space and exposes ``contains(x)`` for
membership and ``project(x)`` for projection.

* A custom set supplies ``_project_core`` and optionally ``_contains_core``.
  The public methods check ambient membership according to the set's check level.
  Existing public overrides receive the same checks. With the default cores,
  ``contains`` returns ``None`` and ``project`` raises ``CapabilityError``.
* Set ``is_convex = True`` to allow ``IndicatorFunctional(C)``; otherwise its
  constructor raises ``CapabilityError``.
* ``IndicatorFunctional(C)`` is ``0`` on ``C`` and ``inf`` outside. Its value raises
  ``CapabilityError`` when ``contains`` returns ``None``; its prox (any step) is
  ``C.project(x)``.
* Declare ``_fields``: a set without it cannot be constructed; it also gives
  conversion and pytree support (:doc:`extending`).
* ``NonnegativeOrthant(X)``: real ``DenseCoordinateSpace`` with Euclidean or
  diagonal geometry only; projection is ``max(x, 0)``.

Intersection-projection solvers and manifold structures fall outside the set
interface.

.. code-block:: python

   import numpy as np
   import spacecore as sc

   ctx = sc.Context(sc.NumpyOps(), np.float64)
   X = sc.DenseCoordinateSpace((2,), ctx,
       geometry=sc.WeightedInnerProduct(ctx.asarray([2., 5.])))
   x = ctx.asarray([-1., 2.])

   f = 0.3 * sc.L1NormFunctional(X)
   f.prox(x, 0.5)                                                  # [-0.925, 1.97]
   sc.IndicatorFunctional(sc.NonnegativeOrthant(X)).prox(x, 0.5)   # [0., 2.]


   class UnitBall(sc.Set):
       """Closed unit ball of the ambient norm; radial projection is metric in any geometry."""

       _fields = ("ambient", "check_level")
       is_convex = True

       def _contains_core(self, x):
           return self.ambient.norm(x) <= 1

       def _project_core(self, x):
           radius = self.ambient.norm(x)
           return self.ambient.scale(1 / self.ops.maximum(radius, self.ops.ones_like(radius)), x)


   sc.IndicatorFunctional(UnitBall(X)).prox(x, 0.5)

Adding a prox rule
------------------

Use ``spacecore.mapping.register`` to register
``rule(functional, geometry, x, step)``. Return a native element of the domain.

.. code-block:: python

   import numpy as np
   import spacecore as sc
   from spacecore.mapping import register

   class HalfSquaredNorm(sc.Functional):
       _fields = ("dom", "ctx")

       def __init__(self, dom, ctx=None, check_level=None):
           super().__init__(dom, ctx, check_level=check_level)

       def _value_core(self, x):
           return 0.5 * self.domain.real_inner(x, x)

       def _grad_core(self, x):
           return x

   # The prox of ||x||_X^2 / 2 is x / (1 + step) in every geometry, so key on object.
   register("prox", HalfSquaredNorm, object,
            lambda f, geometry, x, step: f.domain.scale(1 / (1 + step), x))

   ctx = sc.Context(sc.NumpyOps(), np.float64)
   X = sc.DenseCoordinateSpace((2,), ctx)
   HalfSquaredNorm(X).prox(ctx.asarray([2., 4.]), 1.0)     # [1., 2.]

* Lookup selects the unique most-specific registration across both the functional
  and geometry types. Incomparable matches raise an ambiguity error. A rule
  for their intersection resolves it.
* Use ``object`` for a rule that applies to every geometry supported by the
  functional, including a native space without a geometry object.
* A subclass inherits its parent's rule. Register its own rule if it changes
  the objective.
* Register rules before tracing. Existing compiled functions retain the rules
  used to compile them.