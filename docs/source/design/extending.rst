Extending SpaceCore
===================

Implement the check-free cores and declare ``_fields`` for each new operator,
functional or space. Write hooks for any state those fields cannot rebuild.
A ``Set`` implements ``_project_core`` and optionally ``_contains_core``
(:doc:`proximal_contract`).

Public methods and cores
------------------------

Build an element with ``x = X.element(data)``. With checks enabled, a public
method verifies that ``x.space`` matches the expected space. It passes
``x.payload`` to the core and wraps a vector result in its output space.
For a dense element the payload is an array. A tree keeps its structure,
and a factored Hermitian element passes its ``Factors`` directly.

Inside a core, call other cores on these payloads. Return a payload for a
vector result. Scalar values and covectors pass through without a wrapper.

==========================  ==============================================  ===========================================
Base class                  Public (checked, inherited)                     Core (you write)
==========================  ==============================================  ===========================================
``LinOp``                   ``apply``, ``rapply``                           ``_apply_core``, ``_rapply_core``
                            ``vapply``, ``rvapply``                         ``_vapply_core``, ``_rvapply_core``
``Functional``              ``value``, ``grad``                             ``_value_core``, ``_grad_core``
                            ``value_and_grad``                              ``_value_and_grad_core``
                            ``differential``, ``derivative_at``             ``_differential_core``, ``_derivative_core``
                            ``value_and_derivative``                        ``_value_and_derivative_core``
                            ``vvalue``, ``vgrad``                           ``_vvalue_core``, ``_vgrad_core``
``VectorSpace``             ``add``, ``scale``, ``axpy``                    ``_add_core``, ``_scale_core``, ``_axpy_core``
``InnerProductSpace``       ``inner``, ``real_inner``, ``norm``             ``_inner_core``, ``_real_inner_core``, ``_norm_core``
                            ``riesz``, ``riesz_inverse``                    ``_riesz_core``, ``_riesz_inverse_core``
==========================  ==============================================  ===========================================

A ``VectorSpace`` implements ``_zeros_core``. Supply ``_ones_core`` if
the space has an all-ones element. A Jordan algebra supplies ``_unit_core``
for its multiplicative identity. The public methods ``zeros()``, ``ones()``
and ``unit()`` bind the result to the space.

To preserve a custom representation across contexts, implement
``_convert_payload(self, payload, target)``. Return the data for the target
space. The public method ``convert_element`` wraps that data. The default
converts the array leaves of a registered pytree to the target context.

A functional implements ``_value_core`` and, when differentiable,
``_grad_core``. The default ``_value_and_grad_core`` calls both. The
differential and derivative cores use ``_grad_core``. A ``LinOp`` implements
``_apply_core``. Supply ``_rapply_core`` for a metric adjoint or
``_euclidean_rapply_core`` for a coordinate adjoint. The same choice applies
to ``_rvapply_core`` and ``_euclidean_rvapply_core``. The base class adapts a
coordinate adjoint to the current endpoint spaces. Providing both forms of
one action, even through inheritance, raises ``TypeError``. A forward-only
operator raises ``NotImplementedError`` on scalar adjoint use.

For a batch of ``N``
inputs use ``X.stacked(N).element(data)``. The default ``_vapply_core``
and ``_vvalue_core`` map their single-input cores over the leading axis.
Override them when you have a batched implementation. The default
``InnerProductSpace`` cores delegate to the space's geometry.

``_grad_core`` returns the payload of the Riesz gradient in the domain's
geometry. For a coordinate derivative ``xi``, return
``self.domain._riesz_inverse_core(xi)``. In a Euclidean space this is
the identity.

Composites, tree operators and ``linalg`` solvers call the cores of their
constituents directly. The outer method validates once. A core can assume
valid inputs.

Implement the core by name; never override the public method. A subclass that
defines a public checked method such as ``value`` raises ``TypeError`` when the
class is created, and the message names the core to implement. An override
would be seen only by direct calls, while batching, sums, scaling and
composition call the core. To extend an inherited core, call
``super()._value_core(x)`` inside ``_value_core``. Calling an operation with
neither a core nor a default raises ``NotImplementedError``.

Enforce capability requirements in the core so they hold at every check
level. For example, an adjoint requires inner products. A ``LinOp`` can call
``self._require(capability, name)`` as ``MatrixFreeLinOp._rapply_core`` does.

Fields
------

List the constructor keywords needed to recreate the object.

.. code-block:: python

   _fields = ("A", "dom", "cod", "ctx")   # "param:attr" when the attribute is named differently
   _dynamic = ("A",)                       # the pytree children; the rest is static aux

The base classes use this declaration for pytree traversal, conversion and
equality.

* ``tree_flatten`` returns the ``_dynamic`` fields as children and the remaining
  fields as ``(field, value)`` pairs. ``tree_unflatten`` calls the original
  class's constructor, so rebuilding a traced object also runs its invariants.
* ``convert(new_ctx)`` replaces ``ctx``, recursively converts fields that expose
  ``convert`` (including spaces, geometries, operators and tuples of these),
  and moves dense arrays with ``new_ctx.asarray``. Other values pass through.
  Classes whose ``__new__`` selects a subtype rebuild through that factory.
  This applies to ``StackedSpace``, ``TreeSpace`` and ``ElementwiseJordanSpace``,
  so a real Euclidean space can become the general space on conversion to complex.
* Operators and functionals compare mathematical context, type and fields.
  Arrays must have the same shape and compare equal under ``allclose`` with zero
  tolerance and matching NaNs. Callables compare by identity. Other fields use
  ``scalar_eq``. The field comparison skips ``ctx`` and ``check_level``.

A ``PyTreeNode`` must declare ``_fields`` or implement ``tree_flatten`` to allow
construction. This keeps ``Functional`` and ``QuadraticForm`` abstract.

When to write the hooks yourself
--------------------------------

Supply your own ``tree_flatten`` and ``tree_unflatten``, ``_convert`` or ``__eq__``
when reconstruction from fields loses information.

* Recompute caches, factorizations and execution modes in ``__init__``.
  Keeping derived values outside ``_fields`` prevents traced reconstruction
  from restoring stale state.
* Some arrays need conversion beyond ``asarray``. ``SparseLinOp`` converts its
  matrix with ``assparse`` and a dtype cast.
* ``BlockMatrixLinOp`` and ``BlockDiagonalLinOp`` flatten the blocks and store
  the tree definitions as auxiliary data because the tree description is not
  a constructor argument.

Custom space, checks and geometry
---------------------------------

Put membership conditions in the space as ``SpaceCheck`` objects. Define its
geometry separately with ``InnerProduct``.

* **A check** subclasses the frozen dataclass ``sc.SpaceCheck``: ``is_valid(space, x)``
  returns a bool, ``error_message(space, x)`` the diagnostic, and the class attribute
  ``minimum_level`` (``"cheap"``, ``"standard"`` or ``"strict"``) picks the levels it
  runs at. ``X.element(data)`` runs the enabled membership checks on the payload.
  Subsequent calls such as ``X.inner(x, y)`` check ownership without repeating
  the membership checks on those inputs.
* **A space** attaches checks with a class attribute ``checks = (...)`` or, when they
  depend on instance state, a ``_local_checks(self)`` method. Each class in the MRO
  contributes its own, so a subclass adds to its parent's checks rather than
  replacing them. List the constructor keywords in ``_fields`` and extend
  ``_eq_algebra`` when a new field changes the space.
* **A geometry** subclasses ``sc.InnerProduct`` and implements ``inner``, ``riesz``
  (vector to covector) and ``riesz_inverse``, all taking ``ops`` first and
  broadcasting over leading batch axes. The space passes raw payloads
  and covectors to the geometry. Give it ``__eq__`` (spaces compare their
  geometries), ``convert`` when it stores arrays, and optionally
  ``validate_for(space)``. See :doc:`geometry`.

These zero-mean vectors in R^3 form a subspace with a weighted inner product.

.. code-block:: python

   from dataclasses import dataclass
   import numpy as np
   import spacecore as sc


   @dataclass(frozen=True)
   class ZeroMeanCheck(sc.SpaceCheck):
       """Membership: the entries sum to zero within atol."""

       name: str = "zero-mean"
       atol: float = 1e-12
       minimum_level = "standard"          # runs at "standard" and "strict"

       def is_valid(self, space, x):
           return bool(abs(space.ops.sum(x)) <= self.atol)

       def error_message(self, space, x):
           return f"entries must sum to 0 (|sum| <= {self.atol})"


   class ZeroMeanSpace(sc.DenseCoordinateSpace):
       """Vectors in R^n whose entries sum to zero: a subspace, so add/scale stay inside."""

       _fields = ("shape", "atol", "ctx", "geometry")

       def __init__(self, shape, ctx=None, geometry=None, atol=1e-12, check_level=None):
           self.atol = atol                 # before super(): checks may be built during init
           super().__init__(shape, ctx, geometry=geometry, check_level=check_level)

       def _local_checks(self):             # added to DenseCoordinateSpace's shape/dtype checks
           return (ZeroMeanCheck(atol=self.atol),)

       def _eq_algebra(self, other):        # equal spaces: equal shape, geometry and atol
           return super()._eq_algebra(other) and self.atol == other.atol


   class Weighted(sc.InnerProduct):
       """<x, y> = sum_i w_i x_i y_i with positive weights w."""

       def __init__(self, w):
           self.w = w

       def inner(self, ops, x, y):
           return ops.sum(self.w * x * y)

       def riesz(self, ops, x):             # vector -> covector; broadcasts over batch axes
           return self.w * x

       def riesz_inverse(self, ops, x):     # covector -> vector
           return x / self.w

       def validate_for(self, space):
           if tuple(np.shape(self.w)) != space.shape:
               raise ValueError("weights must have the space's shape")

       def __eq__(self, other):             # spaces compare their geometries
           return isinstance(other, Weighted) and np.array_equal(self.w, other.w)

       __hash__ = None

       def convert(self, ctx):              # move the stored array with the space
           return Weighted(ctx.asarray(self.w))


   ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
   w = ctx.asarray([1.0, 2.0, 4.0])
   Z = ZeroMeanSpace((3,), ctx, geometry=Weighted(w), check_level="standard")

   x = Z.element(ctx.asarray([1.0, -2.0, 1.0]))
   try:
       Z.element(ctx.asarray([1.0, 0.0, 0.0]))       # the entries must sum to zero
   except sc.SpaceValidationError as err:
       print(err)

   cheap = ZeroMeanSpace((3,), ctx, check_level="cheap")
   cheap.element(ctx.asarray([1.0, 0.0, 0.0]))       # "cheap" skips the standard-level check

   print(Z.inner(x, x), Z.riesz(x))                  # 1 + 8 + 4 = 13, w * x
   g = sc.SquaredL2NormFunctional(Z).grad(x)
   assert g.space == Z
   np.testing.assert_allclose(g.value, x.value)
   Z2 = Z.convert(sc.Context(sc.NumpyOps(), dtype=np.float32))
   assert isinstance(Z2, ZeroMeanSpace) and Z2.atol == Z.atol
   assert Z == ZeroMeanSpace((3,), ctx, geometry=Weighted(w))
   assert Z != ZeroMeanSpace((3,), ctx, geometry=Weighted(w), atol=1e-6)

From ``"standard"`` upward, ``DenseCoordinateSpace`` checks the backend, shape,
field and dtype before testing the zero-mean condition. The gradient of
the half squared norm is ``x`` in the space's own geometry.

Example: operator and functional
--------------------------------

.. code-block:: python

   import numpy as np
   import spacecore as sc

   class ScalarLinOp(sc.LinOp):
       """x -> c x on one space, for a real scalar c."""

       _fields = ("c", "space:domain", "ctx")

       def __init__(self, c, space, ctx=None, check_level=None):
           super().__init__(space, space, ctx, check_level=check_level)
           self.c = c

       def _apply_core(self, x):
           return self.domain._scale_core(self.c, x)

       def _rapply_core(self, y):
           return self.domain._scale_core(self.c, y)   # c is real


   class HalfSquaredNorm(sc.Functional):
       """f(x) = <x, x> / 2, whose gradient in the space's own geometry is x."""

       _fields = ("dom", "ctx")

       def __init__(self, dom, ctx=None, check_level=None):
           super().__init__(dom, ctx, check_level=check_level)

       def _value_core(self, x):
           return 0.5 * self.domain._real_inner_core(x, x)

       def _grad_core(self, x):
           return x                    # Riesz gradient of <x, x>/2 in any geometry


   ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
   X = sc.DenseCoordinateSpace((3,), ctx)
   A = ScalarLinOp(2.0, X)
   f = HalfSquaredNorm(X)
   x = X.element(ctx.asarray([1.0, -2.0, 0.5]))

   np.testing.assert_allclose(A(x).value, 2 * x.value)
   np.testing.assert_allclose(A.H(x).value, A(x).value)
   np.testing.assert_allclose(f.grad(x).value, x.value)
   np.testing.assert_allclose((f @ A).grad(x).value, 4 * x.value)
   assert A == ScalarLinOp(2.0, X)
   A.convert(sc.Context(sc.JaxOps(), dtype=np.float32))   # rebuilt from the fields

``jax.jit`` accepts both classes as pytrees with these declarations.

For an extension that introduces an array library, follow *Adding a backend*
in :doc:`backend_conformance`.

For context conversion, validation levels and tracing, see
:doc:`context_dtype_conversion`, :doc:`checking_policy` and :doc:`performance_and_jit`.