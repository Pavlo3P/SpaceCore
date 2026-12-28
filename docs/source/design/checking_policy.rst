Checking policy
===============

Each space, operator and functional owns its ``check_level``. The literal
type ``spacecore.CheckLevel`` admits ``"none"``, ``"cheap"``, ``"standard"``
and ``"strict"``. A :class:`~spacecore.Context` stores only backend
operations and dtype. Passing ``check_level=`` to it raises ``TypeError``.

.. code-block:: python

   import spacecore as sc

   ctx = sc.Context(sc.NumpyOps(), dtype="float64")
   X = sc.DenseCoordinateSpace((3,), ctx=ctx, check_level="standard")
   x = X.element(ctx.asarray([1.0, 2.0, 3.0]))
   assert x.space == X
   assert X.check_level == "standard"

Validation leaves inputs untouched and raises on failure.

Levels
------

Each level includes the checks from all lower levels.

============  ==================================================================
Level         Adds
============  ==================================================================
``none``      Nothing optional. Constructor invariants that keep internal
              storage coherent (operator layout, squareness) still run.
``cheap``     Element ownership, backend representation, shape, scalar
              field, exact dtype, tree structure and per-leaf checks.
``standard``  Dense Hermitian membership, scalar
              output shape, positive weights of ``WeightedInnerProduct``, the
              Hermitian requirement of ``cg``, ``lanczos_smallest`` and
              ``expm_multiply``. The default.
``strict``    Numerical probes: matrix-free adjoint dot-test and declared
              Hermitian test, ``cg`` positive-curvature probe, spectral probes
              of ``OperatorInnerProduct``.
============  ==================================================================

Use ``"strict"`` while debugging, ``"standard"`` in user-facing code, and
``"cheap"`` or ``"none"`` in trusted hot loops.

Setting the level
-----------------

* Set ``check_level=`` when constructing an object and read the result
  from ``obj.check_level``.
* For objects constructed without a level, :func:`spacecore.set_check_level`
  sets the process-wide default. Use :func:`spacecore.use_check_level` for
  a ``with`` block in the current thread or async task. Read the active
  default with :func:`spacecore.get_check_level`.
* A sum, composition or ``TreeSpace`` built without an explicit level
  inherits the least strict level of its parts. Combining ``"strict"`` with
  ``"cheap"`` gives ``"cheap"``.

.. code-block:: python

   with sc.use_check_level("strict"):
       Y = sc.DenseCoordinateSpace((3,), ctx=ctx)
   assert Y.check_level == "strict"

Under tracing
-------------

During ``jax.jit``, ``jax.vmap`` and ``torch.compile``, a check uses the
lower of the object's level and :func:`spacecore.get_traced_check_level`.
The cap defaults to ``"none"``. To check shape and dtype once at trace time,
set it to ``"cheap"`` with :func:`spacecore.set_traced_check_level`.
At ``"standard"`` and above, some checks need values that a tracer cannot
supply.

Where checks run
----------------

Build the input once with ``x = X.element(data)``. The factory checks its
payload. A public call such as ``A.apply(x)`` checks the owner against
``A.domain`` and passes the stored payload to ``_apply_core``. The wrapper
checks the result and binds it to ``A.codomain``. A composite calls its
parts' cores directly.

For a factored Hermitian member ``H.element((U, d))``, the space checks the
factors themselves, even at ``"strict"``. The columns of ``U`` may be
nonorthogonal and the real weights in ``d`` may have either sign.

Use the following hooks when adding a check.

* Decorate a method with ``@checked_method`` to check input and output membership.
* Declare ``minimum_level`` on a ``SpaceCheck`` subclass. A space runs that
  check at the declared level and above.
* Guard other checks, such as scalar output shapes or numerical probes, with
  ``self._checks_at_least(level)`` to respect the tracing cap.