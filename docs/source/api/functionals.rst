Functionals API
===============

A functional maps its domain to real scalars, :math:`f : X \to R`. Its gradient
belongs to ``X``. At a differentiable point, an implemented ``grad(x)`` satisfies
:math:`\operatorname{Re}\langle \nabla f(x), v \rangle_X = D f(x)[v]` in
the domain geometry (Beck, *First-Order Methods in Optimization*, Remark
3.32). For the real inner product on a complex domain, see :doc:`../design/geometry`.

Differentials
-------------

Call ``f.derivative_at(x)`` to get a ``LinearFunctional`` on directions.
Its value ``df(h)`` is :math:`Df(x)[h]`. When you need the value as well,
``f.value_and_derivative(x)`` returns both. For a gradient-based functional it
reuses the fused ``value_and_grad`` implementation when available.

.. code-block:: python

   import numpy as np
   import spacecore as sc

   ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
   X = sc.DenseCoordinateSpace((2,), ctx,
       geometry=sc.WeightedInnerProduct(ctx.asarray([2., 5.])))
   f = sc.SquaredL2NormFunctional(X)
   value, df = f.value_and_derivative(ctx.asarray([1., 2.]))
   slope = df(ctx.asarray([3., 4.]))  # 46.0
   gradient = df.representer         # [1., 2.], in X's metric

An existing implementation of ``grad`` still works. A new functional can
implement ``derivative_at`` directly. The default ``grad`` then asks the
differential for its ``representer``. A callable-only differential raises
``NotImplementedError`` because it cannot supply a dense gradient. Implement
both fused methods to share a native evaluation through either interface.

Sums, scalar multiples and pullbacks of linear functionals yield
``LinearFunctional`` objects. Products of objectives obey the product rule.
A callable differential needs only the forward action of ``A`` for a pullback,
:math:`D(f\circ A)(x)[h]=Df(Ax)[Ah]`. Obtaining a gradient can also require a
representer and the metric adjoint.

Even on a complex domain, the codomain is ``RealField``. A complex output
dtype, coefficient or offset raises ``TypeError`` at ``cheap`` or higher,
including when its imaginary part is zero. The same check covers batched
and fused evaluations and subclass overrides. Indicators can take
extended-real values.

The domain supplies the real pairing ``real_inner(x, y)``
:math:`=\operatorname{Re}\langle x,y\rangle_X`. ``InnerProductFunctional``
evaluates ``real_inner(c, h)``. A ``LinOpQuadraticForm(Q, linear, a)`` evaluates
``real_inner(x, Q(x)) / 2 + linear(x) + a``. The linear term and constant
default to zero. A matrix-free callable must return a real value.

Use the differential interface at points where the objective is
differentiable. Selecting a subgradient at a nonsmooth point does not
supply a Fréchet derivative.

Functionals compose with existing linear operators. Linearizing general
nonlinear maps or working in manifold tangent spaces requires a separate
extension.

Base and composition
--------------------

Optional proximal methods
~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``Functional.prox(x, step)`` for a registered closed-form proximal map
in the domain metric. ``conjugate_prox`` uses a direct dual rule when one is
available. A custom primal rule also supplies a dual step through Moreau's
identity. ``IndicatorFunctional`` uses the projection of a closed convex set. For conventions, supported rules, compiled
execution and custom representations, see :doc:`../design/proximal_contract`.

.. autosummary::
   :nosignatures:

   spacecore.IndicatorFunctional
   spacecore.Set
   spacecore.NonnegativeOrthant

Scalar maps
~~~~~~~~~~~

.. autosummary::
   :nosignatures:

   spacecore.functional.Functional
   spacecore.functional.ComposedFunctional
   spacecore.functional.make_functional_composed

Algebra
-------

The overloads on ``Functional`` build lazy expressions. For ``a * F``,
``F + G``, ``F - G``, ``-F`` and ``F * G``, the ``make_*`` factories
simplify the local expression using only the types of its nodes.

.. autosummary::
   :nosignatures:

   spacecore.functional.ScaledFunctional
   spacecore.functional.SumFunctional
   spacecore.functional.ZeroFunctional
   spacecore.functional.ConstantFunctional
   spacecore.functional.ProductFunctional
   spacecore.functional.make_scaled_functional
   spacecore.functional.make_functional_sum
   spacecore.functional.make_shifted_functional
   spacecore.functional.make_constant_functional
   spacecore.functional.make_functional_product

``ConstantFunctional`` embeds a scalar as the constant map ``x -> c``.
For ``c = 0``, ``make_constant_functional`` returns ``ZeroFunctional``.

``ProductFunctional`` represents ``F(x) * G(x)``. Its Riesz gradient is
:math:`G(x)\, \nabla F(x) + F(x)\, \nabla G(x)`. Multiplication by a constant
is scalar scaling, so ``make_functional_product`` turns a ``ConstantFunctional``
factor into a ``ScaledFunctional``. A ``ZeroFunctional`` factor gives zero.

The real pairing turns ``D(FG)[h] = G DF[h] + F DG[h]`` into the gradient
formula above. Functional values and scaling coefficients are real.

Mapping
-------

.. autosummary::
   :nosignatures:

   spacecore.Mapping

Linear functionals
------------------

.. autosummary::
   :nosignatures:

   spacecore.functional.LinearFunctional
   spacecore.functional.InnerProductFunctional
   spacecore.functional.MatrixFreeLinearFunctional

``MatrixFreeLinearFunctional`` evaluates a callable. Supply a stored gradient
separately if needed. The class cannot infer it from the callable.

Quadratic functionals
---------------------

.. autosummary::
   :nosignatures:

   spacecore.functional.QuadraticForm
   spacecore.functional.LinOpQuadraticForm

Norm functionals
----------------

The squared space norm and the coordinate 1-norm have closed-form proximal
rules. Other finite coordinate norms expose their metric gradients.

.. autosummary::
   :nosignatures:

   spacecore.functional.SquaredL2NormFunctional
   spacecore.functional.LpNormFunctional
   spacecore.functional.L1NormFunctional

Import the norms from :mod:`spacecore.functional.tools`,
:mod:`spacecore.functional` or the top-level ``spacecore`` namespace.
For least squares, entropy, Huber, spectral lifts, the realified view
(``RealifiedFunctional``, ``realify``) and shrinkage helpers, see
`spacecore-optimize <https://github.com/Pavlo3P/spacecore-optimize>`_.

Autodoc
-------

.. autoclass:: spacecore.functional.Functional
   :members:
   :inherited-members:

.. autoclass:: spacecore.functional.LinearFunctional
   :members:
   :inherited-members:

.. autoclass:: spacecore.functional.InnerProductFunctional
   :members:
   :inherited-members:

.. autoclass:: spacecore.functional.MatrixFreeLinearFunctional
   :members:
   :inherited-members:

.. autoclass:: spacecore.functional.QuadraticForm
   :members:
   :inherited-members:

.. autoclass:: spacecore.functional.LinOpQuadraticForm
   :members:
   :inherited-members:

.. autoclass:: spacecore.functional.ComposedFunctional
   :members:
   :inherited-members:

.. autofunction:: spacecore.functional.make_functional_composed

.. autoclass:: spacecore.functional.SquaredL2NormFunctional
   :members:

.. autoclass:: spacecore.functional.LpNormFunctional
   :members:

.. autofunction:: spacecore.functional.L1NormFunctional

