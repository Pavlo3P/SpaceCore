Release notes
=============

Version 0.6.2
-------------

This patch release fixes two bugs found while porting SDPLab and
spacecore-optimize to 0.6.1. Code written for 0.6.1 runs unchanged.

Fixed
~~~~~

* ``resolve_context_priority(None, x)`` returns the context of the space that
  owns the element ``x``. An element carried no context of its own before, so
  the call returned the ambient default. An element of a ``float32`` space
  resolved to the default ``float64`` context. A context passed explicitly
  still takes priority.
* ``NumpyOps.assparse`` accepts a sparse matrix held by JAX or Torch and
  returns SciPy storage with the same entries. ``SparseLinOp.convert`` to a
  NumPy context uses the same call and now works for both. No dense array is
  formed on the way.

Added
~~~~~

* ``Element.ctx`` is a read-only property that returns the context of the
  element's space.

.. code-block:: python

    X = sc.DenseCoordinateSpace((2,), sc.Context("numpy", dtype="float32"))
    x = X.zeros()
    assert x.ctx is X.ctx
    assert sc.resolve_context_priority(None, x) == X.ctx

A CuPy sparse matrix passed to ``NumpyOps.assparse`` is not covered by this
release.

Version 0.6.1
-------------

This patch release gives every operator one adjoint policy. A subclass
implements ``_rapply_core``, the adjoint in the declared inner products, or
``_euclidean_rapply_core``, the coordinate adjoint, and the operator applies
the Riesz maps of its endpoints. A class that defines both raises
``TypeError`` when it is created.

``MatrixFreeLinOp`` follows the same rule through its callbacks. Pass ``None``
in the ``rapply`` position to give the coordinate adjoint by name:

.. code-block:: python

    A = sc.MatrixFreeLinOp(apply, None, X, Y, euclidean_rapply=reverse)

``MatrixFreeLinOp(apply, None, X, Y)`` is a forward-only operator. Calls with
``euclidean_adjoint=True`` and ``from_coordinate_adjoint`` work unchanged.

Fixed
~~~~~

* A matrix-free operator built from a coordinate adjoint keeps its callbacks
  as supplied and uses the Riesz maps of its current endpoints. In 0.6.0 the
  adjoint was wrapped around the spaces the operator was built with, so
  ``rapply`` on a non-Euclidean space raised ``TypeError`` after ``convert`` to
  another backend.
* Rebuilding a matrix-free operator, by ``convert`` or a pytree round trip, no
  longer repeats the construction warning.

Version 0.6.0
-------------

This release changes how you pass vectors, matrices and structured data.
Build an ``Element`` with its space and read the result through ``.value``.
The cores that subclasses implement still work on backend data.

.. code-block:: python

    import numpy as np
    import spacecore as sc

    ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    X = sc.DenseCoordinateSpace((2,), ctx)
    A = sc.DiagonalLinOp(ctx.asarray([2., 3.]), X, ctx)
    x = X.element(ctx.asarray([3., 4.]))
    y = A.apply(x)
    assert y.space == A.codomain
    np.testing.assert_array_equal(y.value, [6., 12.])

Migrating
~~~~~~~~~

* Wrap data with ``X.element(data)`` and read it with ``x.value``. With checks on,
  a raw array passed to a public method raises ``SpaceValidationError``. Scalars,
  flat coordinates, covectors and members of ``RealField`` stay backend values.
* Use a scalar multiplier for ``scale`` and ``axpy``. With checks enabled,
  SpaceCore rejects a result whose dtype has changed. For example, on
  NumPy a ``float64`` scalar can promote a ``float32`` vector. Use a
  Python float or a scalar of the matching precision.
* ``DenseElement``, ``LowRankElement`` and ``TreeElement`` are removed. ``Element``
  is the only element class. An element of a ``TreeSpace`` holds the tree you
  passed, so ``t["point"]`` reads a leaf.
* Use ``H.element((U, d))`` for a factored Hermitian member. Give ``U``
  the dtype of ``H`` and ``d`` the corresponding real dtype. An operator core
  receives the factors. Call ``H.densify(x)`` before flattening, applying
  spectral operations or taking a Jordan product.
* A sum of factored members stays factored. Adding a dense member gives
  a dense result. Inner products may use dense temporaries for wide factors.
  See :doc:`api/spaces` for the threshold.
* A batch is an element of ``X.stacked(N)``. ``vapply``, ``vvalue``, ``vgrad`` and
  the ``*_batch`` methods take one, and all batched arguments of a call belong to
  the same stack. A batch of real scalars stays a backend array of shape
  ``(N,)``.
* ``TreeSpace`` takes the leaf spaces in the structure the elements have, for
  example ``TreeSpace({"point": X, "weight": S})``. The former two-argument call
  is ``TreeSpace.from_template(template, leaf_spaces)``.
* A space subclass implements ``_zeros_core``, and ``_ones_core`` and
  ``_unit_core`` where it has them. ``zeros()``, ``ones()`` and ``unit()`` return
  elements.
* Solver results hold elements: ``sc.cg(A, b).x`` belongs to ``A.domain``.

Other changes
~~~~~~~~~~~~~

* Every space owns a ``SpaceTree``, the tree of its leaf spaces. An atomic space
  is a tree with one leaf.
* ``X.convert_element(x, ctx)`` exists on every space. A factored member stays
  factored, also as a leaf of a tree.

Version 0.5.1
-------------

LOBPCG computes a block of extreme eigenpairs of a self-adjoint operator.
It uses the domain's inner product and the operator's batched action. The
returned block, eigenvalues and residual norms have the same ordering.

Migrating
~~~~~~~~~

* Pass the context as ``HermitianSpace(n, ctx)``. Tolerances are keyword-only,
  for example ``HermitianSpace(n, ctx, atol=1e-7, rtol=1e-6)``.
* Each ``stacked`` call adds a leading copy axis. For a coordinate space ``X``,
  ``X.stacked(m).stacked(k)`` has shape ``(k, m) + X.shape`` and outer
  ``count == k``. Use ``X.stacked(m * k)`` for one flat axis.
* For an operator from ``X`` to ``Y``, ``vapply`` maps a member of ``X.stacked(k)``
  into ``Y.stacked(k)``. The metric adjoint ``rvapply`` reverses those endpoints.
  Each native or tree array leaf carries the same leading count. For LOBPCG,
  pass dense starting vectors as rows of ``X0``. If a matrix stores those vectors
  as columns, pass its transpose. For a tree, ``result.x`` retains the binding of
  a bound starting block. See :doc:`design/batching`.

Numerical and backend changes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* CG scales the correction using the starting residual. LOBPCG reapplies the
  operator to its current Ritz vectors so the reported residuals match the
  returned vectors. Exponential action measures its stopping indicator for
  the time-scaled operator.
* A Hermitian space can compute the trace, norm and pairings of a
  ``LowRankElement`` from its factors. Weighting before contraction handles
  large columns with small weights. First derivatives of the squared norm
  are defined even for repeated columns.
* With traced checks enabled, JAX distinguishes nested policies on SpaceCore
  arguments. Checked tree batches reject inconsistent leading copy counts.
  Pickling a Torch-backed space preserves its check level after array operations.
* Construct a Torch ``SparseLinOp`` before compiling the callable that uses it.
  Its forward and adjoint accept vectors and blocks in full-graph mode.

Known limitation
~~~~~~~~~~~~~~~~

* With Torch older than 2.14, ``torch.compile(fullgraph=True)`` rejects the
  syntax ``A @ e`` between SpaceCore objects. Apply an operator to a raw dense
  member with ``A.apply(x)``; for a bound element ``e``, ``A.__matmul__(e)``
  keeps the element dispatch in a full graph.

Version 0.5.0
-------------

Every functional now takes values in ``RealField``. This breaking change removes
the ``cod`` and ``real_linear`` arguments. At ``cheap`` and higher check levels,
a complex output, coefficient or offset raises an error. A functional on a complex
domain uses the real inner-product pairing.

SpaceCore 0.5.0 adds proximal operations for first-order methods. Each public
operation runs its checks and calls an unchecked core. The removals listed
below preserve the division into backends, spaces, mappings (``LinOp`` and
``Functional``) and elements. See ``CHANGELOG.md`` for the full list.

Migrating
~~~~~~~~~

* A custom space, operator or functional implements cores (``_add_core``,
  ``_flatten_core``, ``_star_core``, ``_jordan_core``, ``_apply_core``,
  ``_grad_core``, ...). If you override a public method without a decorator,
  SpaceCore uses that method as the class's core.
* ``cg``, ``lsqr``, ``power_iteration``, ``lanczos_smallest`` and
  ``expm_multiply`` return one ``LinalgResult``. Read the former ``eigenvector``
  and ``result`` fields as ``x``, ``krylov_dim`` as ``num_iters``, and
  ``residual_estimate`` as ``residual_norm``.
* Scaling a space over the reals by a non-real number raises
  ``SpaceValidationError``.
* Inside ``jax.jit`` / ``torch.compile`` checks are off by default.
  Use ``set_traced_check_level("cheap")`` to keep shape and dtype checks.

Added
~~~~~

* Optional ``Functional.prox`` rules, Hilbert-space ``conjugate_prox``, and the
  ``Set`` / ``NonnegativeOrthant`` / ``IndicatorFunctional`` projection surface
  (:doc:`design/proximal_contract`).
* An ``Element`` is a member bound to a space and its context. ``Mapping`` is the
  common parent of ``LinOp`` and ``Functional``. Functionals take values in
  ``RealField``.
* An extension class lists its constructor ``_fields`` once. SpaceCore uses
  them for pytree flattening, ``convert`` and, for maps, equality
  (:doc:`design/extending`).
* ``set_traced_check_level`` and ``get_traced_check_level`` set and read the cap
  on checks during tracing. The default is ``"none"``.
* Hashable spaces, operators and functionals (consistent with ``==``) and a
  notebook ``_repr_html_``.

Changed
~~~~~~~

* ``LinOp``, ``Functional`` and every space capability own their checked public
  methods. Subclasses implement the check-free cores (``_apply_core``,
  ``_grad_core``, ``_riesz_core``, ``_flatten_core``, ``_star_core``,
  ``_jordan_core``, ...). Composites call cores, so each checks once.
* Spaces over the reals reject non-real multipliers in ``scale``, ``axpy`` and
  ``scale_batch`` (breaking).
* A one-column or one-row ``BlockMatrixLinOp`` now unwraps the corresponding
  one-leaf ``TreeSpace`` to its plain endpoint. Row containers determine the
  endpoint trees.
* Coordinate functionals that compared by identity now compare by their fields.
* The pytree ``aux`` of field-declared classes is a tuple of ``(field, value)``
  pairs.

Removed
~~~~~~~

* ``StackedLinOp`` and ``SumToSingleLinOp`` (breaking): use
  ``BlockMatrixLinOp.stack(parts)`` and ``BlockMatrixLinOp.from_operators(parts)``.
* SpaceCore removed ``spacecore.opfamily`` and the unused ``Functional * LinOp``
  rule. This breaks code using ``F * A``, which now raises ``TypeError``.
* The ``spacecore.kernels`` package: the ADR-016 dispatch specs (mostly slower on
  eager NumPy, never used under ``jax.jit``) and the core-function layer, whose
  cores are now methods of their classes.
* ``spacecore.optimize`` (breaking): the optimizer adapters live in the separate
  ``spacecore-optimize`` package.
* The legacy ``BlockDiagonalLinOp(dom, cod, parts, ctx)`` form, the
  ``enable_checks`` shim, ``ShiftedFunctional`` and other deprecated surfaces
  (breaking).
* Notebooks, tutorial notebooks, examples and the benchmark suite left the
  package repository. The rendered tutorials stay in these docs.

Version 0.4.3
-------------

Released 2026-09-12. SpaceCore 0.4.3 moves validation policy off the context and
onto the bound object, makes pytree registration backend-neutral, and extends the
functional algebra with products, constants, and the operator-family type that
``Functional * LinOp`` needs.

Removed
~~~~~~~

* ``jax_pytree_class`` is removed from the public API (breaking). Register
  pytrees across backends with the ``PyTreeNode`` mixin.
* ``SpectralLpNormFunctional`` is removed (breaking). ``spectralize`` lifts any
  coordinate functional to the spectrum of a Jordan-algebra space, which
  subsumes the per-formula spectral class.

Added
~~~~~

* Backend-neutral pytree registration. ``PyTreeNode`` carries the capability,
  and ``TorchOps.install_pytree_protocol`` makes Torch a transform-capable
  backend alongside JAX.
* ``SpectralFunctional``, ``spectralize``, and ``eigenvalue_space`` lift any
  coordinate functional onto a spectrum. ``RealifiedFunctional`` and ``realify``
  express a complex-domain functional in real coordinates. Optimizers that
  require real vectors can use it without a manual Wirtinger conversion.
* ``ProductFunctional`` / ``make_functional_product`` and ``ConstantFunctional``
  / ``make_constant_functional`` complete the functional algebra with a
  pointwise product carrying the product-rule Riesz gradient, and with the
  embedding of a scalar as a functional.
* ``spacecore.opfamily``: ``OperatorFamily`` and ``FunctionalScaledOperator``
  represent ``F * A``, the functional-weighted map ``m(x) = F(x) A x``. Its
  dependence on the input is generally nonlinear. To obtain a ``LinOp``, use
  ``m.at(x)`` to freeze a member or ``m.linearize_at(x)`` for the derivative
  used in Newton-type steps.
* ``Space.scalar_field`` / ``declared_scalar_field`` / ``check_scalar`` declare
  the field a space is closed under rather than inferring it from the dtype, and
  ``checked_method`` gains ``out_scalar`` / ``out_batched_scalar`` so a
  functional's scalar codomain is checked by the same decorator that guards
  every ``LinOp`` output.
* ``OpsRegistry`` extracts the backend registry out of ``Contextual``, and
  ``BackendOps.complex_dtype`` completes the pair with ``real_dtype``.

Changed
~~~~~~~

* Each bound object now owns its ``check_level``. This breaks code that set
  the level on ``Context``. The ``Context(ops, dtype=..., check_level=...)`` form
  and the deprecated ``enable_checks=`` argument are gone. A ``Context`` is now
  ``(ops, dtype)``. Pass ``check_level=`` to a space, operator, or functional, or
  move the ambient default with ``set_check_level`` / ``use_check_level``. See
  :doc:`design/checking_policy`.
* ``spacecore._contextual`` is now the public ``spacecore.contextual``
  (breaking).
* Ambient context and check level are scoped with ``contextvars``, so an
  override applies locally to the current thread and async task.
* ``Functional.__mul__`` / ``__rmul__`` dispatch on the operand type, and
  functional outputs are checked as scalars at ``standard`` and above.
* ``available_ops()`` is memoized and returns a tuple.

Fixed
~~~~~

* ``ComposedFunctional`` now has a gradient: ``F.compose(A).grad(x)`` previously
  raised.
* If an installed optional backend fails during discovery, ``import spacecore``
  succeeds and SpaceCore warns once for that backend.
* ``scalar_eq`` catches only ``TypeError``. Other exceptions from ``__eq__``
  reach the caller.

Version 0.4.2
-------------

Released 2026-07-01. SpaceCore 0.4.2 adds the Jordan spectral primitives, a lazy
functional algebra, and a compiled convergence-aware optimizer driver.

Added
~~~~~

* Jordan spectral primitives on every Jordan-algebra space: ``trace``,
  ``determinant``, and ``unit``, with ``TraceFunctional`` over them.
* ``Functional.value_and_grad`` evaluates a functional and its Riesz gradient in
  one pass.
* Structure-preserving tree spectra, so a ``TreeSpace`` spectral decomposition
  keeps the tree shape.
* ``minimize_optax``, a compiled convergence-aware driver for the Optax
  optimizers.

Version 0.4.1
-------------

Released 2026-06-28. SpaceCore 0.4.1 adds optional kernel dispatch, explicit
fusion of lazy operators, a cache for the arrays used in batched folds, and a
benchmark submodule. Dispatch defaults to off and the default calls return
the same results as before.

Added
~~~~~

* ADR-016 kernel dispatch is off by default. ``KernelSpec`` gains
  ``dispatch_key``, ``priority`` and a shape-only ``KernelCost``. The registry
  indexes eligible specs (``rtol == atol == 0``) by key. The dispatcher
  ``spacecore.kernels.dispatch`` runs the first applicable spec within budget
  or calls the inline ``generic`` fallback. Set ``dispatch_mode``
  (``off`` / ``on`` / ``verify``) for the process or a local scope.
  ``BackendOps.free_memory_bytes()`` limits which arrays the dispatcher can
  materialize. With dispatch off, each call returns its previous inline result.
* Eight dispatch-eligible kernels (exact, ``rtol = atol = 0``): composed
  zero-annihilation and identity-elision, and the uniform flat-dense
  block-diagonal / stacked / sum-to-single batched-``matmul`` folds across the
  apply / adjoint / batched directions. Each carries a correctness reference and
  a ``python -m bench`` probe. They run only under
  ``dispatch_mode("on"/"verify")``.
* ADR-021 lazy-operator-algebra ``LinOp.fuse(*, materialize=False)``: collapses
  each maximal dense subtree into one ``DenseLinOp`` (composition becomes a matrix
  product, with scalar / sum / adjoint / block folds), mathematically equal up to
  rounding and adjoint-consistent on any geometry. A matrix-free operand is never
  densified unless ``materialize=True``.
* ADR-022 caches the stacked block-matrix array for uniform batched folds.
  The array is independent of the input. Each ``CachedStackParts`` accessor
  builds it once. Operator identity and pytree state omit the cache.
  Matrix-free operators skip it, and the dispatcher holds no state.
* ``NumpyOps.free_memory_bytes()`` via ``psutil`` (now a required core
  dependency), so the dispatcher's memory gate can size materializing fast paths
  on the CPU backend.
* The ``bench`` submodule (``python -m bench``) measures per-call overhead for
  ``space``, ``linop`` and ``functional`` factories against hand-optimized array
  code. It compares dispatch and cache settings on uniform and ragged blocks.
  All backends use float64. Both JAX implementations run under JIT, with
  compilation time reported separately. You can filter the results in the
  interactive HTML dashboard. The ``spacecore`` package runs without importing
  ``bench``.

Fixed
~~~~~

* Corrected stale ``correctness_ref`` node ids on two shipped ``KernelSpec``
  objects (``composed-chain-apply``, ``block-diagonal-dense-apply``) that named
  non-existent module-level test nodes instead of the real ``Class::method`` ids.

Version 0.4.0
-------------

Released 2026-06-24. Version 0.4.0 defines a public validation policy and
implements Stage 1 of ADR-015 for dtypes and scalar fields. ``TreeSpace``
represents direct products and supports block operators. This release also
adds functionals and proximal maps, adapters for external optimizers,
reusable test generators, and a backend conformance matrix with a catalog of
deviations.

Added
~~~~~

* ADR-018 external optimizer adapters in the new ``spacecore.optimize``
  subpackage. ``minimize_scipy`` and ``line_search_scipy`` drive
  ``scipy.optimize``. ``minimize_optax`` runs the Optax update loop
  with pytree pass-through. Each adapter evaluates ``F.value`` and converts the
  metric (Riesz) gradient ``F.grad`` to the coordinate gradient external
  optimizers expect with ``X.riesz(F.grad(x))``. This map is the identity on a
  Euclidean space and supplies the required metric weights on a weighted space. The external optimizer owns iteration,
  line search, and convergence. ``minimize_optax`` requires a JAX-backed domain
  and the optional ``optax`` extra. See the optimizer adapter docs (now in ``spacecore-optimize``).
* ADR-019 adds functionals and proximal maps in the
  ``spacecore.functional.tools`` subpackage. ``least_squares(A, b, *,
  weights=None, scale=0.5)`` returns a ``LinOpQuadraticForm`` for the (optionally
  weighted) least-squares objective. The functions
  ``SquaredL2NormFunctional``, ``LpNormFunctional``, ``L1NormFunctional``,
  ``NegativeEntropyFunctional``, ``KLDivergenceFunctional``, and
  ``HuberFunctional`` are coordinate objectives whose gradients are the metric
  (Riesz) gradient under the domain geometry. ``SpectralLpNormFunctional`` (with
  the ``NuclearNormFunctional`` wrapper) computes the
  Schatten-``p`` norm from a Jordan spectrum, such as ``HermitianSpace``
  eigenvalues. It reconstructs its gradient with ``from_spectrum``. The
  closed-form ``generalized_shrinkage`` proximal primitive (with ``prox_l1``,
  ``prox_l2sq``, and ``project_nonneg``) folds the metric into the threshold and
  raises on a non-diagonal metric. See :doc:`api/functionals`.
* Public ``check_level`` policy with literal values ``"none"``, ``"cheap"``,
  ``"standard"``, and ``"strict"``, plus the ``CHECK_LEVELS`` ordering and the
  ``_checks_at_least`` dispatch used by spaces, LinOps, functionals, and
  solver preconditions. See :doc:`design/checking_policy`.
* ``Space.field`` exposing a ``Literal["real", "complex"]`` mathematical
  contract derived from the context dtype, distinct from
  ``Context.dtype`` (representation default).
* ``TreeSpace`` finite direct-product coordinate space organized by an
  ``optree`` definition, and ``TreeElement`` optional ordered-leaf binding.
* ``BlockDiagonalLinOp`` and block-matrix ``LinOp`` support on ``TreeSpace``
  domains and codomains, including metric-adjoint behavior.
* Reusable test generators for spaces, LinOps, functionals, and linalg
  references under ``tests/generators/``. See the contributor guide at
  ``docs/dev/contributing/linop_generators.md``.
* ``spacecore.kernels`` subpackage with the optimized-kernel
  registration policy. Two demonstration kernels ship in ``0.4.0``:
  ``composed-chain-apply`` (skips per-link ``@checked_method`` on a flat
  LinOp chain) and ``block-diagonal-dense-apply`` (tight ``ops.matmul``
  loop over dense block leaves). Each kernel has a correctness reference
  in ``tests/kernels/``. In ``0.4.0`` the ADR-016 dispatcher defaults to off.
  Production code uses neither dispatch nor fusion in that release.
  Version 0.5.0a removed the kernel policy page with the spec layer.

Breaking changes
~~~~~~~~~~~~~~~~

* ``ProductSpace`` was removed. ``TreeSpace`` is now the single structured
  finite direct-product abstraction.
* Tuple-style products now use ``TreeSpace.from_leaf_spaces((X1, X2, ...))``.
  Nested tuple, list, dictionary, named-tuple, and registered optree structures
  use ``TreeSpace(template, leaf_spaces)`` or ``TreeSpace.from_template``.
* ``ProductLinOp`` was renamed to ``TreeLinOp``. ``BlockDiagonalLinOp``,
  ``StackedLinOp``, and ``SumToSingleLinOp`` now validate ``TreeSpace`` domains
  and codomains directly.
* Product structure adapters and product-specific checks were removed. Tree
  structure and leaf validation are owned by ``TreeSpace``.
* Conversion (``ctx.asarray`` and construction helpers) refuses silent
  complex-to-real narrowing. Pass an explicit dtype to convert across fields.

Deprecations
~~~~~~~~~~~~

* ``enable_checks`` is deprecated in favor of ``check_level``:

  * ``enable_checks=True`` maps to ``check_level="standard"``;
  * ``enable_checks=False`` maps to ``check_level="none"``;
  * passing both keywords raises ``TypeError``.

  See :doc:`design/checking_policy` "Migration from ``enable_checks``" for
  the full mapping and examples. ``enable_checks`` continues to work in
  ``0.4.0`` but will be removed in a future release.

Stage 1 dtype and scalar-field contract
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``Context.dtype`` is the array representation default. ``Space.field`` is
  the mathematical real-or-complex contract derived from it.
* Capability guards (Jordan-algebra eligibility, Lanczos/exponential
  diagnostics, Hermitian guards) now consult ``Space.field`` instead of
  inspecting the precision-bearing context dtype.
* ADR-015 leaves the constructor-level ``field`` fixed in ``0.4.0``. Stage 2 (operand-dtype-preserving
  ``ctx.asarray``, opt-in exact dtype membership, operand-dtype solver
  workspaces) is deferred to ``0.5.0``.
